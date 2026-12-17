#include "memory/shuttle_pager.hpp"
#include "memory/shuttle/shuttle_io_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace loom::memory {

/* ============================================================================
 * 2. ShuttlePaging 3-Tier Lazy-Exclusive L1+L2+L3 O_DIRECT MoE Expert Pager
 * ============================================================================ */

bool ShuttlePager::init_expert_pager(const blocks::SafetensorsLoader& loader,
                                     uint32_t num_layers,
                                     uint32_t experts_per_layer,
                                     uint64_t l2_expert_budget_bytes) {
  loader_ = &loader;
  num_moe_layers_ = num_layers;
  experts_per_layer_ = experts_per_layer;
  l3_expert_mode_ = loader.is_experts_l3_tiered();
  stats_.experts_l3_tiered = l3_expert_mode_;
  stats_.exclusive_l1_l2 = hw_.exclusive_l1_l2;
  stats_.lazy_exclusive = hw_.exclusive_l1_l2 && hw_.lazy_exclusive;

  if (!l3_expert_mode_) {
    stats_.experts_l2_capacity = static_cast<uint32_t>(loader.packed_experts().size());
    stats_.experts_l2_used = stats_.experts_l2_capacity;
    stats_.experts_l2_bytes = loader.expert_slab_bytes();
    stats_.experts_l2_pinned_bytes = loader.expert_slab_pinned_bytes();
    return true;
  }

  calibrate_nvme_bus(loader);

  const uint64_t raw_slot_b = loader.l3_expert_slot_bytes();
  if (raw_slot_b == 0 || num_layers == 0 || experts_per_layer == 0) return false;
  /* For large discrete-GPU experts (e.g., 17.93 MiB MXFP4), align each L2 frame to 4 KiB + 24 KiB slack
   * so coalesced O_DIRECT spans DMA straight into pinned hugepage frames with 0 bounce memcpy! */
  direct_dma_enabled_ = !hw_.unified_memory && (raw_slot_b >= (8ULL << 20));
  expert_frame_stride_ = direct_dma_enabled_
                             ? align_up_u64(raw_slot_b + 6ULL * kAlign4K, kAlign4K)
                             : align_up_u64(raw_slot_b, kAlign256);

  const uint64_t total_experts = static_cast<uint64_t>(num_layers) * experts_per_layer;
  const uint32_t min_frames = static_cast<uint32_t>(
      std::min<uint64_t>(total_experts, std::max<uint64_t>(experts_per_layer, 512ULL)));
  uint64_t target_frames = (l2_expert_budget_bytes > 0)
                               ? (l2_expert_budget_bytes / expert_frame_stride_)
                               : static_cast<uint64_t>(min_frames);
  target_frames = std::clamp<uint64_t>(target_frames, static_cast<uint64_t>(min_frames), total_experts);

  l2_frames_per_chunk_ = static_cast<uint32_t>(std::max<uint64_t>(1ULL, kL2ChunkBytes / expert_frame_stride_));
  uint32_t rem_frames = static_cast<uint32_t>(target_frames);
  uint32_t cursor_frame = 0;

  /* On Unified Memory (Apple Silicon Metal UMA), allocate the entire hot expert pool as ONE single
   * contiguous MTLBuffer-registered slab so GPU MoE kernels index every resident frame via 1 buffer handle! */
  if (hw_.unified_memory && rem_frames > l2_frames_per_chunk_) {
    const uint64_t c_bytes = align_up_u64(static_cast<uint64_t>(rem_frames) * expert_frame_stride_, kHugePageBytes);
    void* mem = pal::alloc_hugepages_2mb(static_cast<size_t>(c_bytes));
    if (mem) {
      if (loom_cuda_host_register(mem, static_cast<size_t>(c_bytes)) == 0) {
        l2_frames_per_chunk_ = rem_frames;
        l2_chunks_.push_back({mem, c_bytes, true, 0u, rem_frames});
        stats_.experts_l2_bytes += c_bytes;
        stats_.experts_l2_pinned_bytes += c_bytes;
        cursor_frame = rem_frames;
        rem_frames = 0;
      } else {
        pal::free_hugepages_2mb(mem, static_cast<size_t>(c_bytes));
      }
    }
  }

  while (rem_frames > 0) {
    const uint32_t cf = std::min(rem_frames, l2_frames_per_chunk_);
    const uint64_t c_bytes = align_up_u64(static_cast<uint64_t>(cf) * expert_frame_stride_, kHugePageBytes);
    void* mem = pal::alloc_hugepages_2mb(static_cast<size_t>(c_bytes));
    if (!mem) {
      if (cursor_frame >= min_frames) break;
      return false;
    }
    const bool pinned = (loom_cuda_host_register(mem, static_cast<size_t>(c_bytes)) == 0);
    l2_chunks_.push_back({mem, c_bytes, pinned, cursor_frame, cf});
    stats_.experts_l2_bytes += c_bytes;
    if (pinned) stats_.experts_l2_pinned_bytes += c_bytes;
    cursor_frame += cf;
    rem_frames -= cf;
  }

  l2_total_frames_ = cursor_frame;
  stats_.experts_l2_capacity = l2_total_frames_;
  stats_.experts_l2_used = 0;
  stats_.experts_l2_shadow_count = 0;

  expert_meta_.assign(static_cast<size_t>(total_experts), ExpertL2Meta{});
  frame_to_gid_.assign(l2_total_frames_, -1);
  frame_direct_layout_.assign(l2_total_frames_, DirectFrameLayout{});
  frame_pin_mask_.assign(l2_total_frames_, 0u);
  frame_in_l1_shadow_.assign(l2_total_frames_, 0u);
  frame_is_rejected_.assign(l2_total_frames_, 0u);
  frame_is_transient_.assign(l2_total_frames_, 0u);
  free_l2_frames_.clear();
  free_l2_frames_.reserve(l2_total_frames_);
  for (int32_t f = static_cast<int32_t>(l2_total_frames_) - 1; f >= 0; --f) {
    free_l2_frames_.push_back(f);
  }
  transient_l2_frames_.clear();
  transient_l2_frames_.reserve(std::max<size_t>(512u, l2_total_frames_));
  rejected_l2_frames_.clear();
  rejected_l2_frames_.reserve(1024);
  shadow_l2_frames_.clear();
  shadow_l2_frames_.reserve(std::max<size_t>(4096u, l2_total_frames_));
  step_l2_victims_.clear();
  step_l2_victims_.reserve(1024);
  step_l2_vic_cursor_ = 0;
  alloc_frame_scratch_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  fallback_vic_scratch_.reserve(l2_total_frames_);
  shadow_ready_scratch_.reserve(l2_total_frames_);
  shadow_pinned_scratch_.reserve(l2_total_frames_);
  dma_layouts_scratch_.reserve(64u);
  dma_counts_scratch_.reserve(64u);

  layer_pinned_frames_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer) * 2u));
  layer_transient_l2_frames_.clear();
  layer_transient_l2_frames_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  promote_pinned_frames_.reserve(std::max<size_t>(1024u, l2_total_frames_));
  lookahead_pinned_frames_.reserve(std::max<size_t>(64u, l2_total_frames_));
  l3_prefetch_pinned_frames_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  io_jobs_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  l3_newly_ready_scratch_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  adopted_gid_miss_scratch_.reserve(std::max<size_t>(64u, static_cast<size_t>(experts_per_layer)));
  for (int i = 0; i < kDualBusDmaRingSlots; ++i) {
    dualbus_dma_pinned_frames_[i].reserve(std::max<size_t>(64u, l2_total_frames_));
  }

  /* When Zero-Copy Direct-to-Frame O_DIRECT is active, bounce buffer is fallback-only (saves ~224 MiB Host RAM!). */
  if (direct_dma_enabled_) {
    io_bounce_cap_ = 4608ULL * 1024ULL;
  } else {
    const size_t min_bounce = static_cast<size_t>(align_up_u64(expert_frame_stride_ + (128ULL * 1024ULL), 65536ULL));
    io_bounce_cap_ = std::max<size_t>(4608ULL * 1024ULL, std::min<size_t>(min_bounce, 24ULL * 1024ULL * 1024ULL));
  }

  start_io_workers(hw_.l3_io_threads);
  return true;
}

bool ShuttlePager::is_expert_in_l2(uint32_t layer_id, uint32_t expert_id) const {
  if (!l3_expert_mode_) return true;
  if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) return false;
  const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
  return expert_meta_[gid].l2_frame >= 0;
}

void ShuttlePager::evict_unprotected_l2_frames(const std::vector<uint8_t>* keep_gids) {
  if (!l3_expert_mode_ || l2_total_frames_ == 0) return;
  /* Drain any in-flight async L3->L2 prefetch BEFORE touching or releasing L2 frames so two
   * experts can never race on or alias the same L2 frame! */
  drain_l3_prefetch();
  unpin_layer_experts();
  free_l2_frames_.clear();
  transient_l2_frames_.clear();
  rejected_l2_frames_.clear();
  shadow_l2_frames_.clear();
  step_l2_victims_.clear();
  step_l2_vic_cursor_ = 0;
  stats_.experts_l2_used = 0;
  stats_.experts_l2_shadow_count = 0;

  int32_t last_kept_unprotected = -1;
  for (int32_t f = static_cast<int32_t>(l2_total_frames_) - 1; f >= 0; --f) {
    const size_t idx = static_cast<size_t>(f);
    const int64_t gid = frame_to_gid_[idx];
    const bool is_pinned = (frame_pin_mask_[idx] != 0u);
    bool is_protected = false;
    bool keep = is_pinned;
    if (gid >= 0 && experts_per_layer_ > 0) {
      const uint32_t lid = static_cast<uint32_t>(static_cast<uint64_t>(gid) / experts_per_layer_);
      if (lid >= l2_protect_layer_begin_) {
        is_protected = true;
        keep = true;
      } else if (!is_pinned && keep_gids && static_cast<size_t>(gid) < keep_gids->size() &&
                 (*keep_gids)[static_cast<size_t>(gid)] != 0u) {
        keep = true;
        last_kept_unprotected = f;
      }
    }
    if (keep) {
      ++stats_.experts_l2_used;
      /* Preserve active non-layer pins (e.g. kPinPromote / kPinLookahead) on kept frames! */
      frame_in_l1_shadow_[idx] = 0u;
      frame_is_rejected_[idx] = 0u;
      frame_is_transient_[idx] = 0u;
      if (!is_protected && gid >= 0 && static_cast<size_t>(gid) < expert_meta_.size()) {
        expert_meta_[static_cast<size_t>(gid)].tier_queue = 0u;
      }
    } else {
      if (gid >= 0 && static_cast<size_t>(gid) < expert_meta_.size()) {
        expert_meta_[static_cast<size_t>(gid)].l2_frame = -1;
        expert_meta_[static_cast<size_t>(gid)].tier_queue = 0u;
      }
      frame_to_gid_[idx] = -1;
      frame_direct_layout_[idx] = DirectFrameLayout{};
      frame_pin_mask_[idx] = 0u;
      frame_in_l1_shadow_[idx] = 0u;
      frame_is_rejected_[idx] = 0u;
      frame_is_transient_[idx] = 0u;
      free_l2_frames_.push_back(f);
    }
  }
  /* Guarantee at least one free staging frame if any unpinned unprotected frame was kept (safe for tiny pools). */
  if (free_l2_frames_.empty() && last_kept_unprotected >= 0 &&
      frame_pin_mask_[static_cast<size_t>(last_kept_unprotected)] == 0u) {
    const size_t idx = static_cast<size_t>(last_kept_unprotected);
    const int64_t gid = frame_to_gid_[idx];
    if (gid >= 0 && static_cast<size_t>(gid) < expert_meta_.size()) {
      expert_meta_[static_cast<size_t>(gid)].l2_frame = -1;
      expert_meta_[static_cast<size_t>(gid)].tier_queue = 0u;
    }
    frame_to_gid_[idx] = -1;
    frame_direct_layout_[idx] = DirectFrameLayout{};
    if (stats_.experts_l2_used > 0) --stats_.experts_l2_used;
    free_l2_frames_.push_back(last_kept_unprotected);
  }
}

uint32_t ShuttlePager::unprotected_l2_capacity() const {
  if (!l3_expert_mode_ || l2_total_frames_ == 0) return 0u;
  uint32_t prot = 0u;
  if (l2_protect_layer_begin_ < num_moe_layers_ && experts_per_layer_ > 0) {
    for (uint32_t f = 0; f < l2_total_frames_; ++f) {
      const int64_t gid = frame_to_gid_[f];
      if (gid >= 0) {
        const uint32_t lid = static_cast<uint32_t>(static_cast<uint64_t>(gid) / experts_per_layer_);
        if (lid >= l2_protect_layer_begin_) ++prot;
      }
    }
  }
  return (l2_total_frames_ > prot) ? (l2_total_frames_ - prot) : 0u;
}

void ShuttlePager::mark_frame_shadow(int32_t fid) {
  if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) return;
  const size_t idx = static_cast<size_t>(fid);
  if (frame_to_gid_[idx] < 0) return;
  if (frame_in_l1_shadow_[idx] == 0u) {
    /* Reclaim stale unmarked entries in-place before growing so shadow_l2_frames_ stays bounded
     * to l2_total_frames_ and mark_frame_shadow NEVER throws inside post-DMA L1 install callbacks! */
    if (shadow_l2_frames_.size() == shadow_l2_frames_.capacity()) {
      size_t keep = 0u;
      for (size_t i = 0u; i < shadow_l2_frames_.size(); ++i) {
        const int32_t sf = shadow_l2_frames_[i];
        if (sf >= 0 && static_cast<uint32_t>(sf) < l2_total_frames_) {
          const size_t sidx = static_cast<size_t>(sf);
          if (frame_in_l1_shadow_[sidx] == 1u) {
            frame_in_l1_shadow_[sidx] = 2u; /* Deduplicate rescued & re-shadowed frame IDs in-place. */
            shadow_l2_frames_[keep++] = sf;
          }
        }
      }
      shadow_l2_frames_.resize(keep);
      for (size_t i = 0u; i < keep; ++i) {
        frame_in_l1_shadow_[static_cast<size_t>(shadow_l2_frames_[i])] = 1u;
      }
    }
    try {
      shadow_l2_frames_.push_back(fid);
    } catch (...) {
      return;
    }
    frame_in_l1_shadow_[idx] = 1u;
    frame_is_transient_[idx] = 0u;
    ++stats_.experts_l2_shadow_count;
  }
}

void ShuttlePager::unmark_frame_shadow(int32_t fid) {
  if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) return;
  const size_t idx = static_cast<size_t>(fid);
  if (frame_in_l1_shadow_[idx] != 0u) {
    frame_in_l1_shadow_[idx] = 0u;
    if (stats_.experts_l2_shadow_count > 0) --stats_.experts_l2_shadow_count;
  }
}

void ShuttlePager::notify_expert_installed_in_l1(uint32_t layer_id, uint32_t expert_id) {
  if (!l3_expert_mode_ || !hw_.exclusive_l1_l2) return;
  if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) return;
  /* Never mark L2-protected layers (e.g. DSpark MTP drafter) as reclaimable L1 shadows:
   * keeping their L2 backing intact guarantees 0 cold L3 NVMe stalls if L1 ever evicts them. */
  if (l2_protect_layer_begin_ < num_moe_layers_ && layer_id >= l2_protect_layer_begin_) return;
  const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
  const int32_t fid = expert_meta_[gid].l2_frame;
  if (fid >= 0 && hw_.lazy_exclusive) {
    mark_frame_shadow(fid);
  }
}

void ShuttlePager::notify_expert_evicted_from_l1(uint32_t layer_id,
                                                 uint32_t expert_id,
                                                 float evicted_l1_score) {
  if (!l3_expert_mode_) return;
  if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) return;
  const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
  ExpertL2Meta& m = expert_meta_[gid];
  if (m.l2_frame >= 0) {
    const int32_t fid = m.l2_frame;
    if (frame_in_l1_shadow_[static_cast<size_t>(fid)] != 0u) {
      unmark_frame_shadow(fid);
      ++stats_.expert_shadow_rescues;
    }
    frame_is_transient_[static_cast<size_t>(fid)] = 0u;
    frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
    /* Preserve recent L1 warmth and S3-FIFO protected queue status so rescued expert isn't evicted! */
    if (std::isfinite(evicted_l1_score) && evicted_l1_score > m.score) {
      m.score = evicted_l1_score;
    }
    m.tier_queue = 1u;
    m.last_step = expert_step_;
  }
}

void ShuttlePager::demote_rejected_l2_experts(
    const std::vector<std::pair<uint32_t, uint32_t>>& layer_expert_pairs) {
  if (!l3_expert_mode_ || layer_expert_pairs.empty()) return;
  for (const auto& [layer_id, expert_id] : layer_expert_pairs) {
    if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) continue;
    const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
    ExpertL2Meta& m = expert_meta_[gid];
    const int32_t fid = m.l2_frame;
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
    const size_t idx = static_cast<size_t>(fid);
    if (frame_to_gid_[idx] != static_cast<int32_t>(gid)) continue;
    if (frame_in_l1_shadow_[idx] != 0u) continue;
    m.score = 0.0f;
    m.last_step = 0u;
    frame_is_transient_[idx] = 0u;
    if (frame_is_rejected_[idx] == 0u) {
      frame_is_rejected_[idx] = 1u;
      rejected_l2_frames_.push_back(fid);
      ++stats_.expert_spec_demotions;
    }
  }
}


uint8_t* ShuttlePager::l2_frame_ptr(int32_t frame_id,
                                    const uint8_t*& out_chunk_base,
                                    uint64_t& out_local_off) const {
  if (frame_id < 0 || static_cast<uint32_t>(frame_id) >= l2_total_frames_ || l2_frames_per_chunk_ == 0) {
    out_chunk_base = nullptr;
    out_local_off = 0;
    return nullptr;
  }
  const uint32_t cid = static_cast<uint32_t>(frame_id) / l2_frames_per_chunk_;
  const uint32_t local = static_cast<uint32_t>(frame_id) % l2_frames_per_chunk_;
  if (cid >= l2_chunks_.size() || local >= l2_chunks_[cid].frame_count) {
    out_chunk_base = nullptr;
    out_local_off = 0;
    return nullptr;
  }
  auto* base = static_cast<uint8_t*>(l2_chunks_[cid].base);
  out_chunk_base = base;
  out_local_off = static_cast<uint64_t>(local) * expert_frame_stride_;
  return base + out_local_off;
}

L2ExpertHandle ShuttlePager::build_l2_handle(int32_t frame_id,
                                             const blocks::ExpertL3Source& src,
                                             bool from_l3) const {
  L2ExpertHandle h{};
  const uint8_t* chunk_base = nullptr;
  uint64_t local_off = 0;
  if (!l2_frame_ptr(frame_id, chunk_base, local_off)) return h;

  h.slab_base = chunk_base;
  h.l2_frame_id = frame_id;
  h.from_l3 = from_l3;

  blocks::PackedExpertSlot& s = h.slot_desc;
  s.layer_id = src.layer_id;
  s.expert_id = src.expert_id;
  s.slab_offset = local_off;
  s.total_bytes = src.total_bytes;
  s.quant_format = src.quant_format;

  auto fill_proj = [&](const blocks::ExpertProjL3& p, blocks::PackedProjView& dst) {
    dst.present = p.present;
    if (!p.present) return;
    dst.weight_offset = local_off + p.rel_weight_offset;
    dst.weight_bytes = p.w_bytes;
    dst.scale_offset = local_off + p.rel_scale_offset;
    dst.scale_bytes = (p.s_slab_bytes > 0) ? p.s_slab_bytes : p.s_bytes;
    dst.weight_scale_2 = p.weight_scale_2;
    dst.input_scale = p.input_scale;
    dst.out_features = p.out_features;
    dst.in_features = p.in_features;
    dst.scale_block_m = p.scale_block_m;
    dst.scale_block_k = p.scale_block_k;
    dst.quant_format = p.quant_format;
  };
  fill_proj(src.gate_proj, s.gate_proj);
  fill_proj(src.up_proj, s.up_proj);
  fill_proj(src.down_proj, s.down_proj);
  if (direct_dma_enabled_ && frame_id >= 0 &&
      static_cast<size_t>(frame_id) < frame_direct_layout_.size() &&
      frame_direct_layout_[static_cast<size_t>(frame_id)].active) {
    const DirectFrameLayout& dl = frame_direct_layout_[static_cast<size_t>(frame_id)];
    if (s.gate_proj.present) {
      s.gate_proj.weight_offset = local_off + dl.rel_w[0];
      s.gate_proj.scale_offset = local_off + dl.rel_s[0];
    }
    if (s.up_proj.present) {
      s.up_proj.weight_offset = local_off + dl.rel_w[1];
      s.up_proj.scale_offset = local_off + dl.rel_s[1];
    }
    if (s.down_proj.present) {
      s.down_proj.weight_offset = local_off + dl.rel_w[2];
      s.down_proj.scale_offset = local_off + dl.rel_s[2];
    }
    s.total_bytes = expert_frame_stride_;
  }
  return h;
}


void ShuttlePager::begin_expert_step(uint32_t skip_decay_layer_begin) {
  drain_l3_prefetch();
  ++expert_step_;
  if (!l3_expert_mode_) return;

  const size_t decay_end =
      (skip_decay_layer_begin < num_moe_layers_)
          ? static_cast<size_t>(skip_decay_layer_begin) * static_cast<size_t>(experts_per_layer_)
          : expert_meta_.size();
  const size_t n_decay = std::min(decay_end, expert_meta_.size());
  for (size_t i = 0; i < n_decay; ++i) {
    expert_meta_[i].score *= 0.94f;
    /* Gently fade boot HotSet prior (half-life ~86 steps) so never-touched boot frames yield cleanly
     * to the active prompt's live working set after topic shifts while keeping cold-start priors strong. */
    expert_meta_[i].base_heat *= 0.992f;
    expert_meta_[i].prefetched_flag = 0u;
  }
  for (size_t i = n_decay; i < expert_meta_.size(); ++i) {
    expert_meta_[i].prefetched_flag = 0u;
  }

  /* Build O(1)-amortized per-step L2 cold-victim pool ONCE per forward step (instead of 41x per step!). */
  step_l2_victims_.clear();
  step_l2_vic_cursor_ = 0;
  const size_t protect_gid_begin =
      (l2_protect_layer_begin_ < num_moe_layers_)
          ? static_cast<size_t>(l2_protect_layer_begin_) * static_cast<size_t>(experts_per_layer_)
          : SIZE_MAX;
  if (free_l2_frames_.size() + stats_.experts_l2_shadow_count < 256u) {
    fallback_vic_scratch_.clear();
    for (uint32_t f = 0; f < l2_total_frames_; ++f) {
      if (frame_pin_mask_[f] != 0u || frame_in_l1_shadow_[f] != 0u ||
          frame_is_rejected_[f] != 0u || frame_is_transient_[f] != 0u) continue;
      const int32_t og = frame_to_gid_[f];
      if (og < 0 || static_cast<size_t>(og) >= protect_gid_begin) continue;
      const auto& om = expert_meta_[static_cast<size_t>(og)];
      float recency_bonus = 0.0f;
      if (om.last_step > 0u && expert_step_ >= om.last_step) {
        const uint64_t age = expert_step_ - om.last_step;
        if (age <= 48u) {
          recency_bonus = 0.30f + 0.40f * (1.0f - static_cast<float>(age) / 48.0f);
        }
      }
      const float eff_score = om.score + 0.25f * om.base_heat + (om.tier_queue != 0u ? 0.50f : 0.0f) + recency_bonus;
      fallback_vic_scratch_.push_back({0u, eff_score, om.last_step, static_cast<int32_t>(f)});
    }
    const size_t keep = std::min<size_t>(fallback_vic_scratch_.size(), 512u);
    if (keep > 0) {
      auto cmp = [](const L2VictimCand& a, const L2VictimCand& b) {
        if (a.tier_queue != b.tier_queue) return a.tier_queue < b.tier_queue;
        if (a.score != b.score) return a.score < b.score;
        if (a.last_step != b.last_step) return a.last_step < b.last_step;
        return a.frame < b.frame;
      };
      if (keep < fallback_vic_scratch_.size()) {
        std::partial_sort(fallback_vic_scratch_.begin(), fallback_vic_scratch_.begin() + keep,
                          fallback_vic_scratch_.end(), cmp);
      } else {
        std::sort(fallback_vic_scratch_.begin(), fallback_vic_scratch_.end(), cmp);
      }
      step_l2_victims_.assign(fallback_vic_scratch_.begin(), fallback_vic_scratch_.begin() + keep);
    }
  }
}

bool ShuttlePager::allocate_l2_frames(size_t count, std::vector<int32_t>& out_frames) {
  out_frames.clear();
  if (count == 0) return true;
  out_frames.reserve(count);

  /* RAII rollback guard: if multi-frame allocation fails partway through, return EVERY already-popped
   * frame back to free_l2_frames_ and restore experts_l2_used so L2 frames can NEVER leak permanently! */
  bool committed = false;
  struct FrameRollbackGuard {
    ShuttlePager* self;
    std::vector<int32_t>& frames;
    bool& committed;
    ~FrameRollbackGuard() {
      if (committed) return;
      for (int32_t fid : frames) {
        if (fid < 0 || static_cast<uint32_t>(fid) >= self->l2_total_frames_) continue;
        const size_t idx = static_cast<size_t>(fid);
        self->frame_to_gid_[idx] = -1;
        self->frame_is_rejected_[idx] = 0u;
        self->frame_is_transient_[idx] = 0u;
        self->unmark_frame_shadow(fid);
        if (idx < self->frame_direct_layout_.size()) {
          self->frame_direct_layout_[idx].active = false;
        }
        self->free_l2_frames_.push_back(fid);
        if (self->stats_.experts_l2_used > 0) --self->stats_.experts_l2_used;
      }
      frames.clear();
    }
  } rollback_guard{this, out_frames, committed};

  /* Priority 1A: O(1) pop from free frame list. */
  while (out_frames.size() < count && !free_l2_frames_.empty()) {
    const int32_t fid = free_l2_frames_.back();
    free_l2_frames_.pop_back();
    frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
    frame_is_transient_[static_cast<size_t>(fid)] = 0u;
    if (static_cast<size_t>(fid) < frame_direct_layout_.size()) {
      frame_direct_layout_[static_cast<size_t>(fid)].active = false;
    }
    ++stats_.experts_l2_used;
    out_frames.push_back(fid);
  }
  if (out_frames.size() == count) { committed = true; return true; }

  /* Priority 1B (Addendum #1 Prefill-vs-Decode Isolation): recycle unpinned Path B prefill-only
   * transient L3 frames BEFORE touching ANY L1 shadow or warm decode L2 working-set frame!
   * In-place reverse scan performs ZERO heap allocations so pinned transient frames can never
   * lose queue membership on std::bad_alloc! */
  for (size_t i = transient_l2_frames_.size(); out_frames.size() < count && i-- > 0;) {
    const int32_t fid = transient_l2_frames_[i];
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) {
      transient_l2_frames_[i] = transient_l2_frames_.back();
      transient_l2_frames_.pop_back();
      continue;
    }
    const size_t idx = static_cast<size_t>(fid);
    if (frame_is_transient_[idx] == 0u || frame_in_l1_shadow_[idx] != 0u) {
      transient_l2_frames_[i] = transient_l2_frames_.back();
      transient_l2_frames_.pop_back();
      continue;
    }
    if (frame_pin_mask_[idx] != 0u) {
      continue; /* Keep pinned transient frame in place (0 allocs!). */
    }
    transient_l2_frames_[i] = transient_l2_frames_.back();
    transient_l2_frames_.pop_back();
    const int32_t old_gid = frame_to_gid_[idx];
    if (old_gid >= 0) {
      expert_meta_[static_cast<size_t>(old_gid)].l2_frame = -1;
      expert_meta_[static_cast<size_t>(old_gid)].prefetched_flag = 0u;
    }
    frame_to_gid_[idx] = -1;
    frame_is_transient_[idx] = 0u;
    frame_is_rejected_[idx] = 0u;
    if (idx < frame_direct_layout_.size()) frame_direct_layout_[idx].active = false;
    ++stats_.expert_l2_evictions;
    out_frames.push_back(fid);
  }
  if (out_frames.size() == count) { committed = true; return true; }

  /*
   * Priority 2A (Lazy-Exclusive Clean Shadow Reclamation):
   *   Reclaim unpinned L1-shadow frames BEFORE evicting ANY L2-only expert (0 data lost,
   *   since the expert is already resident in L1 VRAM!).
   *   Sort shadows by DESCENDING L1 score so stable L1-core experts release their L2 copy first,
   *   keeping churning L1-edge experts' shadows alive in L2 for 0-cost rescue!
   */
  if (!shadow_l2_frames_.empty()) {
    const size_t shadow_protect_gid_begin =
        (l2_protect_layer_begin_ < num_moe_layers_)
            ? static_cast<size_t>(l2_protect_layer_begin_) * static_cast<size_t>(experts_per_layer_)
            : SIZE_MAX;
    /* Restore temporary state-2u dedup markers back to 1u on exception unwind (e.g. std::bad_alloc)
     * so shadow frames are never permanently stranded in state 2u! */
    bool shadow_pass_done = false;
    struct ShadowMarkRestoreGuard {
      ShuttlePager* self;
      bool& done;
      ~ShadowMarkRestoreGuard() noexcept {
        if (done) return;
        for (uint8_t& st : self->frame_in_l1_shadow_) {
          if (st == 2u) st = 1u;
        }
      }
    } shadow_restore{this, shadow_pass_done};
    /* Compact valid shadow entries and score them using pre-reserved member scratch (0 heap allocs!). */
    auto& ready_shadows = shadow_ready_scratch_;
    auto& keep_pinned_shadows = shadow_pinned_scratch_;
    ready_shadows.clear();
    keep_pinned_shadows.clear();
    if (ready_shadows.capacity() < shadow_l2_frames_.size()) {
      ready_shadows.reserve(shadow_l2_frames_.size());
    }
    if (keep_pinned_shadows.capacity() < shadow_l2_frames_.size()) {
      keep_pinned_shadows.reserve(shadow_l2_frames_.size());
    }
    for (int32_t fid : shadow_l2_frames_) {
      if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
      /* Use state 2u as visited marker to deduplicate frames rescued & re-shadowed before compaction! */
      if (frame_in_l1_shadow_[static_cast<size_t>(fid)] != 1u) continue;
      frame_in_l1_shadow_[static_cast<size_t>(fid)] = 2u;
      const int32_t og = frame_to_gid_[static_cast<size_t>(fid)];
      if (og < 0) {
        unmark_frame_shadow(fid);
        continue;
      }
      if (static_cast<size_t>(og) >= shadow_protect_gid_begin) {
        unmark_frame_shadow(fid);
        continue;
      }
      if (frame_pin_mask_[static_cast<size_t>(fid)] != 0u) {
        keep_pinned_shadows.push_back(fid);
        continue;
      }
      float sc = expert_meta_[static_cast<size_t>(og)].score;
      if (l1_score_fn_ && experts_per_layer_ > 0) {
        const uint32_t lid = static_cast<uint32_t>(og) / experts_per_layer_;
        const uint32_t eid = static_cast<uint32_t>(og) % experts_per_layer_;
        sc = l1_score_fn_(lid, eid);
      }
      ready_shadows.push_back({sc, fid});
    }

    const size_t need = count - out_frames.size();
    const size_t take = std::min(need, ready_shadows.size());
    const size_t final_shadows = keep_pinned_shadows.size() + (ready_shadows.size() - take);
    /* Preserve shadow_l2_frames_'s pre-reserved capacity (>= l2_total_frames_) BEFORE mutating state so
     * in-place rebuild cannot throw AND subsequent mark_frame_shadow() performs 0 heap allocations! */
    if (shadow_l2_frames_.capacity() < final_shadows) {
      shadow_l2_frames_.reserve(std::max<size_t>(final_shadows, static_cast<size_t>(l2_total_frames_)));
    }
    if (take > 0) {
      auto desc = [](const ShadowCand& a, const ShadowCand& b) {
        if (a.l1_score != b.l1_score) return a.l1_score > b.l1_score;
        return a.frame < b.frame;
      };
      if (take < ready_shadows.size()) {
        std::nth_element(ready_shadows.begin(), ready_shadows.begin() + take, ready_shadows.end(), desc);
      }
      for (size_t i = 0; i < take; ++i) {
        const int32_t fid = ready_shadows[i].frame;
        const int32_t old_gid = frame_to_gid_[static_cast<size_t>(fid)];
        if (old_gid >= 0) {
          expert_meta_[static_cast<size_t>(old_gid)].l2_frame = -1;
          expert_meta_[static_cast<size_t>(old_gid)].prefetched_flag = 0u;
        }
        frame_to_gid_[static_cast<size_t>(fid)] = -1;
        frame_is_transient_[static_cast<size_t>(fid)] = 0u;
        frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
        if (static_cast<size_t>(fid) < frame_direct_layout_.size()) {
          frame_direct_layout_[static_cast<size_t>(fid)].active = false;
        }
        unmark_frame_shadow(fid);
        ++stats_.expert_exclusive_releases;
        out_frames.push_back(fid);
      }
    }
    /* Rebuild shadow_l2_frames_ in-place (deduplicated via state 2u -> 1u) keeping capacity intact! */
    shadow_l2_frames_.clear();
    for (int32_t fid : keep_pinned_shadows) {
      frame_in_l1_shadow_[static_cast<size_t>(fid)] = 1u;
      shadow_l2_frames_.push_back(fid);
    }
    for (size_t i = take; i < ready_shadows.size(); ++i) {
      const int32_t fid = ready_shadows[i].frame;
      frame_in_l1_shadow_[static_cast<size_t>(fid)] = 1u;
      shadow_l2_frames_.push_back(fid);
    }
    shadow_pass_done = true;
  }
  if (out_frames.size() == count) { committed = true; return true; }

  /* Priority 2B (Speculative Cache Isolation): reclaim unpinned L2 frames loaded exclusively
   * for rejected draft tokens AFTER redundant L1 shadows are released, and strictly BEFORE
   * evicting any warm accepted L2 working-set expert! */
  while (out_frames.size() < count && !rejected_l2_frames_.empty()) {
    const int32_t fid = rejected_l2_frames_.back();
    rejected_l2_frames_.pop_back();
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
    const size_t idx = static_cast<size_t>(fid);
    if (frame_is_rejected_[idx] == 0u || frame_pin_mask_[idx] != 0u || frame_in_l1_shadow_[idx] != 0u) {
      continue;
    }
    const int32_t old_gid = frame_to_gid_[idx];
    if (old_gid >= 0) {
      expert_meta_[static_cast<size_t>(old_gid)].l2_frame = -1;
      expert_meta_[static_cast<size_t>(old_gid)].prefetched_flag = 0u;
    }
    frame_to_gid_[idx] = -1;
    frame_is_rejected_[idx] = 0u;
    frame_is_transient_[idx] = 0u;
    if (idx < frame_direct_layout_.size()) frame_direct_layout_[idx].active = false;
    ++stats_.expert_l2_evictions;
    out_frames.push_back(fid);
  }
  if (out_frames.size() == count) { committed = true; return true; }

  /* Priority 3A: O(1) pop from pre-sorted per-step L2 cold-victim pool! */
  while (out_frames.size() < count && step_l2_vic_cursor_ < step_l2_victims_.size()) {
    const int32_t fid = step_l2_victims_[step_l2_vic_cursor_++].frame;
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
    if (frame_pin_mask_[static_cast<size_t>(fid)] != 0u ||
        frame_in_l1_shadow_[static_cast<size_t>(fid)] != 0u) {
      continue;
    }
    const int32_t old_gid = frame_to_gid_[static_cast<size_t>(fid)];
    if (old_gid < 0) continue;
    if (expert_meta_[static_cast<size_t>(old_gid)].last_step == expert_step_) continue;
    expert_meta_[static_cast<size_t>(old_gid)].l2_frame = -1;
    expert_meta_[static_cast<size_t>(old_gid)].prefetched_flag = 0u;
    frame_to_gid_[static_cast<size_t>(fid)] = -1;
    frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
    frame_is_transient_[static_cast<size_t>(fid)] = 0u;
    if (static_cast<size_t>(fid) < frame_direct_layout_.size()) {
      frame_direct_layout_[static_cast<size_t>(fid)].active = false;
    }
    ++stats_.expert_l2_evictions;
    out_frames.push_back(fid);
  }
  if (out_frames.size() == count) { committed = true; return true; }

  /* Priority 3B: Reused-buffer fallback scan (prefer unprotected frames; fall back to all unpinned if needed). */
  const size_t need = count - out_frames.size();
  const size_t protect_gid_begin =
      (l2_protect_layer_begin_ < num_moe_layers_)
          ? static_cast<size_t>(l2_protect_layer_begin_) * static_cast<size_t>(experts_per_layer_)
          : SIZE_MAX;
  fallback_vic_scratch_.clear();
  for (int pass = 0; pass < 2; ++pass) {
    for (uint32_t f = 0; f < l2_total_frames_; ++f) {
      if (frame_pin_mask_[f] != 0u) continue;
      const int32_t og = frame_to_gid_[f];
      if (og < 0) continue;
      const bool is_prot = (static_cast<size_t>(og) >= protect_gid_begin);
      if ((pass == 0 && is_prot) || (pass == 1 && !is_prot)) continue;
      const auto& om = expert_meta_[static_cast<size_t>(og)];
      float recency_bonus = 0.0f;
      if (om.last_step > 0u && expert_step_ >= om.last_step) {
        const uint64_t age = expert_step_ - om.last_step;
        if (age <= 48u) {
          recency_bonus = 0.30f + 0.40f * (1.0f - static_cast<float>(age) / 48.0f);
        }
      }
      const float eff_score = om.score + 0.25f * om.base_heat + (om.tier_queue != 0u ? 0.50f : 0.0f) + recency_bonus;
      const uint8_t tq = is_prot ? 1u : 0u;
      fallback_vic_scratch_.push_back({tq, is_prot ? (eff_score + 1e9f) : eff_score, om.last_step, static_cast<int32_t>(f)});
    }
    if (fallback_vic_scratch_.size() >= need) break;
  }
  if (fallback_vic_scratch_.size() < need) {
    std::fprintf(stderr, "[Loom][Shuttle] ERROR: Insufficient unpinned L2 frames (%zu < %zu)\n",
                 fallback_vic_scratch_.size(), need);
    return false;
  }
  auto cmp = [](const L2VictimCand& a, const L2VictimCand& b) {
    if (a.tier_queue != b.tier_queue) return a.tier_queue < b.tier_queue;
    if (a.score != b.score) return a.score < b.score;
    if (a.last_step != b.last_step) return a.last_step < b.last_step;
    return a.frame < b.frame;
  };
  if (need < fallback_vic_scratch_.size()) {
    std::nth_element(fallback_vic_scratch_.begin(), fallback_vic_scratch_.begin() + need,
                     fallback_vic_scratch_.end(), cmp);
  }
  for (size_t i = 0; i < need; ++i) {
    const int32_t fid = fallback_vic_scratch_[i].frame;
    const int32_t old_gid = frame_to_gid_[static_cast<size_t>(fid)];
    if (old_gid >= 0) {
      expert_meta_[static_cast<size_t>(old_gid)].l2_frame = -1;
      expert_meta_[static_cast<size_t>(old_gid)].prefetched_flag = 0u;
    }
    unmark_frame_shadow(fid);
    frame_to_gid_[static_cast<size_t>(fid)] = -1;
    frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
    frame_is_transient_[static_cast<size_t>(fid)] = 0u;
    if (static_cast<size_t>(fid) < frame_direct_layout_.size()) {
      frame_direct_layout_[static_cast<size_t>(fid)].active = false;
    }
    ++stats_.expert_l2_evictions;
    out_frames.push_back(fid);
  }
  committed = true;
  return true;
}


bool ShuttlePager::pin_expert_for_l1_promote(uint32_t layer_id,
                                             uint32_t expert_id,
                                             const uint8_t*& out_slab_base,
                                             blocks::PackedExpertSlot& out_slot) {
  out_slab_base = nullptr;
  if (!loader_) return false;
  if (!l3_expert_mode_) {
    const uint8_t* slab = loader_->expert_slab_base();
    const auto* ps = slab ? loader_->find_packed_expert(layer_id, expert_id) : nullptr;
    if (!ps) return false;
    out_slab_base = slab;
    out_slot = *ps;
    return true;
  }

  if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) return false;
  const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
  const int32_t fid = expert_meta_[gid].l2_frame;
  if (fid < 0) return false;
  if ((frame_pin_mask_[static_cast<size_t>(fid)] & kPinL3Prefetch) != 0u) return false;
  const auto* l3src = loader_->find_expert_l3_source(layer_id, expert_id);
  if (!l3src) return false;

  if ((frame_pin_mask_[static_cast<size_t>(fid)] & kPinPromote) == 0) {
    /* Strong exception safety: push BEFORE setting pin bit (capacity is already >= l2_total_frames_). */
    promote_pinned_frames_.push_back(fid);
    frame_pin_mask_[static_cast<size_t>(fid)] |= kPinPromote;
  }
  const L2ExpertHandle h = build_l2_handle(fid, *l3src, /*from_l3=*/false);
  out_slab_base = h.slab_base;
  out_slot = h.slot_desc;
  return h.valid();
}

void ShuttlePager::finish_l1_promote_batch() {
  if (!l3_expert_mode_) {
    promote_pinned_frames_.clear();
    return;
  }
  const size_t protect_gid_begin =
      (l2_protect_layer_begin_ < num_moe_layers_)
          ? static_cast<size_t>(l2_protect_layer_begin_) * static_cast<size_t>(experts_per_layer_)
          : SIZE_MAX;
  for (int32_t fid : promote_pinned_frames_) {
    const size_t idx = static_cast<size_t>(fid);
    frame_pin_mask_[idx] &= static_cast<uint8_t>(~kPinPromote);
    frame_is_transient_[idx] = 0u;
    const int32_t gid = frame_to_gid_[idx];
    if (gid >= 0 && static_cast<size_t>(gid) >= protect_gid_begin) continue;
    if (hw_.exclusive_l1_l2 && frame_pin_mask_[idx] == 0u) {
      if (hw_.lazy_exclusive) {
        /* Lazy-Exclusive: keep zero-cost Clean Shadow in L2 until L2 actually needs a frame! */
        mark_frame_shadow(fid);
      } else {
        if (gid >= 0) {
          expert_meta_[static_cast<size_t>(gid)].l2_frame = -1;
          expert_meta_[static_cast<size_t>(gid)].prefetched_flag = 0u;
          frame_to_gid_[idx] = -1;
          frame_is_rejected_[idx] = 0u;
          if (idx < frame_direct_layout_.size()) {
            frame_direct_layout_[idx].active = false;
          }
          unmark_frame_shadow(fid);
          free_l2_frames_.push_back(fid);
          if (stats_.experts_l2_used > 0) --stats_.experts_l2_used;
          ++stats_.expert_exclusive_releases;
        }
      }
    }
  }
  promote_pinned_frames_.clear();
}

bool ShuttlePager::pin_expert_for_lookahead(uint32_t layer_id,
                                            uint32_t expert_id,
                                            const uint8_t*& out_slab_base,
                                            blocks::PackedExpertSlot& out_slot) {
  out_slab_base = nullptr;
  if (!loader_) return false;
  if (!l3_expert_mode_) {
    const uint8_t* slab = loader_->expert_slab_base();
    const auto* ps = slab ? loader_->find_packed_expert(layer_id, expert_id) : nullptr;
    if (!ps) return false;
    out_slab_base = slab;
    out_slot = *ps;
    return true;
  }
  if (layer_id >= num_moe_layers_ || expert_id >= experts_per_layer_) return false;
  const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + expert_id;
  const int32_t fid = expert_meta_[gid].l2_frame;
  if (fid < 0) return false;
  /* Never DMA a frame whose background L3->L2 O_DIRECT read is still in flight! */
  if ((frame_pin_mask_[static_cast<size_t>(fid)] & kPinL3Prefetch) != 0u) return false;
  const auto* l3src = loader_->find_expert_l3_source(layer_id, expert_id);
  if (!l3src) return false;
  if ((frame_pin_mask_[static_cast<size_t>(fid)] & kPinLookahead) == 0) {
    /* Strong exception safety: push BEFORE setting pin bit (capacity is already >= l2_total_frames_). */
    lookahead_pinned_frames_.push_back(fid);
    frame_pin_mask_[static_cast<size_t>(fid)] |= kPinLookahead;
  }
  const L2ExpertHandle h = build_l2_handle(fid, *l3src, /*from_l3=*/false);
  out_slab_base = h.slab_base;
  out_slot = h.slot_desc;
  return h.valid();
}

void ShuttlePager::finish_lookahead_batch() {
  if (!l3_expert_mode_) {
    lookahead_pinned_frames_.clear();
    return;
  }
  for (int32_t fid : lookahead_pinned_frames_) {
    frame_pin_mask_[static_cast<size_t>(fid)] &= static_cast<uint8_t>(~kPinLookahead);
  }
  lookahead_pinned_frames_.clear();
}

void ShuttlePager::pin_frames_for_dualbus_dma(int slot, const std::vector<L2ExpertHandle>& handles) {
  if (!l3_expert_mode_ || slot < 0 || slot >= kDualBusDmaRingSlots) return;
  const uint8_t bit = static_cast<uint8_t>(kPinDualBusDmaBase << slot);
  auto& vec = dualbus_dma_pinned_frames_[slot];
  for (const auto& h : handles) {
    const int32_t fid = h.l2_frame_id;
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
    const size_t idx = static_cast<size_t>(fid);
    if ((frame_pin_mask_[idx] & bit) == 0u) {
      vec.push_back(fid);
      frame_pin_mask_[idx] |= bit;
    }
  }
}

void ShuttlePager::finish_dualbus_dma_batch(int slot) {
  if (slot < 0 || slot >= kDualBusDmaRingSlots) return;
  auto& vec = dualbus_dma_pinned_frames_[slot];
  if (!l3_expert_mode_) {
    vec.clear();
    return;
  }
  const uint8_t bit = static_cast<uint8_t>(kPinDualBusDmaBase << slot);
  for (int32_t fid : vec) {
    if (fid >= 0 && static_cast<uint32_t>(fid) < l2_total_frames_) {
      frame_pin_mask_[static_cast<size_t>(fid)] &= static_cast<uint8_t>(~bit);
    }
  }
  vec.clear();
}



}  // namespace loom::memory
