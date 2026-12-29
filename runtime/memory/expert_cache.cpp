#include "memory/expert_cache.hpp"
#include "memory/cache_paths.hpp"
#include "memory/pal.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>

namespace loom::blocks {

bool GpuExpertCache::ensure_promote_tmp() {
  if (!needs_swizzle()) return true; /* MXFP4 and INT4 scales stay linear. */
  if (d_promote_tmp_) return true;
  const uint64_t max_lin_sf = std::max({gate_lin_sf_bytes_, up_lin_sf_bytes_, down_lin_sf_bytes_});
  const uint64_t tmp_bytes = direct_h2d_layout_ ? align_up(max_lin_sf, 256ULL) : slot_bytes_;
  if (loom_cuda_malloc(&d_promote_tmp_, static_cast<size_t>(tmp_bytes)) != 0 || !d_promote_tmp_) {
    d_promote_tmp_ = nullptr;
    return false;
  }
  promote_tmp_bytes_ = tmp_bytes;
  if (vram_tracker_) *vram_tracker_ += promote_tmp_bytes_;
  return true;
}

void* GpuExpertCache::slot_dev_ptr(int32_t slot_id) const {
  if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= capacity_slots_ || chunks_.empty()) return nullptr;
  const uint32_t c = static_cast<uint32_t>(slot_id) / slots_per_chunk_;
  const uint32_t local = static_cast<uint32_t>(slot_id) % slots_per_chunk_;
  if (c >= chunks_.size() || local >= chunks_[c].slots) return nullptr;
  return static_cast<uint8_t*>(chunks_[c].dev_ptr) + static_cast<uint64_t>(local) * slot_bytes_;
}

bool GpuExpertCache::init(uint32_t num_layers,
                          uint32_t experts_per_layer,
                          int32_t hidden_dim,
                          int32_t inter_dim,
                          size_t total_packed_experts,
                          uint64_t* vram_tracker,
                          int32_t explicit_slots,
                          uint64_t headroom_bytes,
                          bool is_mxfp4) {
  return init(num_layers, experts_per_layer, hidden_dim, inter_dim, total_packed_experts, vram_tracker,
              explicit_slots, headroom_bytes, is_mxfp4 ? ExpertQuantFormat::kMxfp4 : ExpertQuantFormat::kNvfp4);
}

namespace {

struct ExpertSlotLayout {
  uint64_t gate_w_bytes = 0, gate_lin_sf_bytes = 0, gate_swiz_sf_bytes = 0;
  uint64_t down_w_bytes = 0, down_lin_sf_bytes = 0, down_swiz_sf_bytes = 0;
  uint64_t gate_w_off = 0, gate_sf_off = 0, up_w_off = 0, up_sf_off = 0, down_w_off = 0, down_sf_off = 0;
  uint64_t slot_bytes = 0;
};

bool build_expert_slot_layout(int32_t hidden_dim, int32_t inter_dim, ExpertQuantFormat quant_format,
                              ExpertSlotLayout& out) {
  if (hidden_dim <= 0 || inter_dim <= 0) return false;
  const bool int4 = quant_format == ExpertQuantFormat::kInt4G128;
  if (!int4 && quant_format != ExpertQuantFormat::kNvfp4 && quant_format != ExpertQuantFormat::kMxfp4) return false;
  if (int4 && (hidden_dim % 128 != 0 || inter_dim % 128 != 0)) return false;

  const bool needs_swiz = (quant_format == ExpertQuantFormat::kNvfp4) && !loom_device_nvfp4_scales_are_linear();
  const uint64_t scale_grp = int4 ? 128 : (quant_format == ExpertQuantFormat::kMxfp4 ? 32 : 16);
  const uint64_t scale_bytes = int4 ? sizeof(uint16_t) : 1;

  out.gate_w_bytes = static_cast<uint64_t>(inter_dim) * static_cast<uint64_t>(hidden_dim / 2);
  out.gate_lin_sf_bytes = static_cast<uint64_t>(inter_dim) * (static_cast<uint64_t>(hidden_dim) / scale_grp) * scale_bytes;
  out.gate_swiz_sf_bytes = !needs_swiz ? out.gate_lin_sf_bytes : loom_cuda_nvfp4_sf_bytes(inter_dim, hidden_dim);

  out.down_w_bytes = static_cast<uint64_t>(hidden_dim) * static_cast<uint64_t>(inter_dim / 2);
  out.down_lin_sf_bytes = static_cast<uint64_t>(hidden_dim) * (static_cast<uint64_t>(inter_dim) / scale_grp) * scale_bytes;
  out.down_swiz_sf_bytes = !needs_swiz ? out.down_lin_sf_bytes : loom_cuda_nvfp4_sf_bytes(hidden_dim, inter_dim);

  execution::WorkspaceLedger slot_ledger;
  if (!slot_ledger.reserve(out.gate_w_bytes, 256ULL, &out.gate_w_off) ||
      !slot_ledger.reserve(out.gate_swiz_sf_bytes, 256ULL, &out.gate_sf_off) ||
      !slot_ledger.reserve(out.gate_w_bytes, 256ULL, &out.up_w_off) ||
      !slot_ledger.reserve(out.gate_swiz_sf_bytes, 256ULL, &out.up_sf_off) ||
      !slot_ledger.reserve(out.down_w_bytes, 256ULL, &out.down_w_off) ||
      !slot_ledger.reserve(out.down_swiz_sf_bytes, 256ULL, &out.down_sf_off)) {
    return false;
  }
  return execution::try_align_up(slot_ledger.used_bytes(), 256ULL, out.slot_bytes);
}

}  // namespace

uint64_t GpuExpertCache::compute_slot_bytes(int32_t hidden_dim, int32_t inter_dim, ExpertQuantFormat quant_format) {
  ExpertSlotLayout layout{};
  return build_expert_slot_layout(hidden_dim, inter_dim, quant_format, layout) ? layout.slot_bytes : 0ULL;
}

bool GpuExpertCache::init(uint32_t num_layers,
                          uint32_t experts_per_layer,
                          int32_t hidden_dim,
                          int32_t inter_dim,
                          size_t total_packed_experts,
                          uint64_t* vram_tracker,
                          int32_t explicit_slots,
                          uint64_t headroom_bytes,
                          ExpertQuantFormat quant_format) {
  reset();
  if (num_layers == 0 || experts_per_layer == 0) {
    return false;
  }

  ExpertSlotLayout layout{};
  if (!build_expert_slot_layout(hidden_dim, inter_dim, quant_format, layout)) return false;

  num_layers_ = num_layers;
  experts_per_layer_ = experts_per_layer;
  hidden_dim_ = hidden_dim;
  inter_dim_ = inter_dim;
  vram_tracker_ = vram_tracker;
  quant_format_ = quant_format;

  gate_w_bytes_ = layout.gate_w_bytes;
  gate_lin_sf_bytes_ = layout.gate_lin_sf_bytes;
  gate_swiz_sf_bytes_ = layout.gate_swiz_sf_bytes;

  up_w_bytes_ = layout.gate_w_bytes;
  up_lin_sf_bytes_ = layout.gate_lin_sf_bytes;
  up_swiz_sf_bytes_ = layout.gate_swiz_sf_bytes;

  down_w_bytes_ = layout.down_w_bytes;
  down_lin_sf_bytes_ = layout.down_lin_sf_bytes;
  down_swiz_sf_bytes_ = layout.down_swiz_sf_bytes;

  gate_w_off_ = layout.gate_w_off;
  gate_sf_off_ = layout.gate_sf_off;
  up_w_off_ = layout.up_w_off;
  up_sf_off_ = layout.up_sf_off;
  down_w_off_ = layout.down_w_off;
  down_sf_off_ = layout.down_sf_off;
  slot_bytes_ = layout.slot_bytes;
  slots_per_chunk_ = slots_per_chunk_for_bytes(slot_bytes_);

  direct_h2d_layout_ = (gate_swiz_sf_bytes_ == gate_lin_sf_bytes_) &&
                       (up_swiz_sf_bytes_ == up_lin_sf_bytes_) &&
                       (down_swiz_sf_bytes_ == down_lin_sf_bytes_);

  const size_t total_gids = static_cast<size_t>(num_layers_) * experts_per_layer_;
  meta_.assign(total_gids, ExpertMeta{});

  const auto tc = runtime::current_tuning_config();
  int32_t target_slots = 0;
  if (explicit_slots >= 0) {
    target_slots = explicit_slots;
  } else {
    uint64_t free_vram = 0, total_vram = 0;
    const bool have_mem = (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0);

    if (tc.vram_expert_cache_slots.has_value()) {
      target_slots = *tc.vram_expert_cache_slots;
    } else if (tc.vram_expert_cache_gib.has_value()) {
      const double gib = *tc.vram_expert_cache_gib;
      if (gib <= 0.0) {
        target_slots = 0;
      } else {
        uint64_t req = static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
        if (have_mem) {
          constexpr uint64_t kMinSafety = 1ULL * 1024 * 1024 * 1024;
          const uint64_t max_safe = (free_vram > kMinSafety) ? (free_vram - kMinSafety) : 0ULL;
          req = std::min(req, max_safe);
        }
        target_slots = static_cast<int32_t>(req / slot_bytes_);
      }
    } else if (have_mem) {
      const uint64_t avail = (free_vram > headroom_bytes) ? (free_vram - headroom_bytes) : 0ULL;
      target_slots = static_cast<int32_t>(avail / slot_bytes_);
    }

    if (total_packed_experts > 0 && static_cast<size_t>(target_slots) > total_packed_experts) {
      target_slots = static_cast<int32_t>(total_packed_experts);
    }
  }

  default_promote_steady_ = 64;
  custom_promote_steady_ = false;
  default_promote_fill_ = 256;
  default_prefill_swap_ = 512;
  custom_prefill_swap_ = false;
  decay_interval_ = 1;
  decay_factor_ = 0.95f;
  custom_decay_ = false;
  hysteresis_margin_ = 0.05f;
  no_l2_evict_penalty_ = 6.0f;

  if (tc.cache_promote_k.has_value()) {
    default_promote_steady_ = *tc.cache_promote_k;
    custom_promote_steady_ = true;
  }
  if (tc.cache_promote_fill.has_value()) {
    default_promote_fill_ = *tc.cache_promote_fill;
  }
  if (tc.cache_prefill_swap.has_value()) {
    default_prefill_swap_ = *tc.cache_prefill_swap;
    custom_prefill_swap_ = true;
  }
  if (tc.cache_decay.has_value()) {
    decay_factor_ = *tc.cache_decay;
    custom_decay_ = true;
  }
  if (tc.cache_hysteresis.has_value()) {
    hysteresis_margin_ = *tc.cache_hysteresis;
  }
  if (tc.cache_no_l2_penalty.has_value()) {
    no_l2_evict_penalty_ = *tc.cache_no_l2_penalty;
  }

  if (target_slots <= 0) return true;
  if (!ensure_promote_tmp()) return false;

  int32_t rem = target_slots;
  while (rem > 0) {
    const uint32_t c_slots = (explicit_slots >= 0)
                                 ? std::min<uint32_t>(static_cast<uint32_t>(rem), slots_per_chunk_)
                                 : (static_cast<uint32_t>(rem) >= slots_per_chunk_ ? slots_per_chunk_ : 0u);
    if (c_slots == 0u) break;
    const uint64_t c_bytes = static_cast<uint64_t>(c_slots) * slot_bytes_;
    void* p = nullptr;
    if (loom_cuda_malloc(&p, static_cast<size_t>(c_bytes)) != 0 || !p) {
      if (explicit_slots >= 0) {
        reset();
        return false;
      }
      break;
    }
    chunks_.push_back({p, c_slots, c_bytes});
    capacity_slots_ += c_slots;
    slab_bytes_ += c_bytes;
    if (vram_tracker_) *vram_tracker_ += c_bytes;
    rem -= static_cast<int32_t>(c_slots);
  }

  if (capacity_slots_ == 0) {
    if (d_promote_tmp_) {
      loom_cuda_free(d_promote_tmp_);
      if (vram_tracker_ && *vram_tracker_ >= promote_tmp_bytes_) *vram_tracker_ -= promote_tmp_bytes_;
      d_promote_tmp_ = nullptr;
      promote_tmp_bytes_ = 0;
    }
    return true;
  }

  slot_to_gid_.assign(capacity_slots_, -1);
  slot_views_.resize(capacity_slots_);
  step_missed_gids_.reserve(1024);
  victim_scratch_.reserve(capacity_slots_);
  return true;
}

uint64_t GpuExpertCache::shrink_by_bytes(uint64_t need_bytes, void* stream) {
  if (need_bytes == 0 || chunks_.empty() || slot_bytes_ == 0) return 0;

  /* Self-drain any in-flight async L2->L1 promotion / lookahead DMA and deferred scale swizzles
   * BEFORE compacting or freeing L1 chunks — never rely on callers remembering to drain first! */
  if (pre_shrink_drain_fn_) {
    pre_shrink_drain_fn_();
  }
  if (async_promote_pending_) {
    if (last_async_promote_event_) {
      (void)loom_cuda_event_sync(last_async_promote_event_);
    } else if (last_async_copy_stream_) {
      (void)loom_cuda_stream_sync(last_async_copy_stream_);
    }
    async_promote_pending_ = false;
    last_async_promote_event_ = nullptr;
    last_async_copy_stream_ = nullptr;
  }
  if (stream) {
    if (!pending_swizzles_.empty()) {
      (void)flush_swizzle_list(stream, pending_swizzles_);
    }
    if (!lookahead_swizzles_.empty()) {
      (void)flush_swizzle_list(stream, lookahead_swizzles_);
    }
    (void)loom_cuda_stream_sync(stream);
  } else {
    pending_swizzles_.clear();
    lookahead_swizzles_.clear();
  }

  uint64_t planned_free = 0;
  size_t pop_count = 0;
  uint32_t new_cap = capacity_slots_;
  while (pop_count < chunks_.size() && planned_free < need_bytes) {
    const auto& ck = chunks_[chunks_.size() - 1 - pop_count];
    planned_free += ck.bytes;
    new_cap -= ck.slots;
    ++pop_count;
  }
  if (pop_count == 0) return 0;

  bool issued_d2d = false;
  if (used_slots_ > new_cap) {
    if (new_cap == 0) {
      for (uint32_t s = 0; s < used_slots_; ++s) {
        const int32_t gid = slot_to_gid_[s];
        if (gid >= 0) {
          const float old_sc = meta_[static_cast<size_t>(gid)].score;
          meta_[static_cast<size_t>(gid)].slot = -1;
          ++total_evictions_;
          notify_evicted(gid, old_sc);
        }
      }
      used_slots_ = 0;
    } else {
      struct SlotRank {
        float score;
        uint64_t last_step;
        int32_t slot;
      };
      std::vector<SlotRank> tail_occ;
      tail_occ.reserve(used_slots_ - new_cap);
      for (uint32_t s = new_cap; s < used_slots_; ++s) {
        const int32_t gid = slot_to_gid_[s];
        if (gid >= 0) {
          const auto& m = meta_[static_cast<size_t>(gid)];
          tail_occ.push_back({m.score, m.last_step, static_cast<int32_t>(s)});
        }
      }
      std::sort(tail_occ.begin(), tail_occ.end(), [](const SlotRank& a, const SlotRank& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.last_step > b.last_step;
      });

      std::vector<SlotRank> head_cands;
      head_cands.reserve(new_cap);
      for (uint32_t s = 0; s < new_cap; ++s) {
        const int32_t gid = slot_to_gid_[s];
        if (gid >= 0) {
          const auto& m = meta_[static_cast<size_t>(gid)];
          head_cands.push_back({m.score, m.last_step, static_cast<int32_t>(s)});
        }
      }
      const size_t max_reloc = std::min(tail_occ.size(), head_cands.size());
      if (max_reloc > 0) {
        auto asc = [](const SlotRank& a, const SlotRank& b) {
          if (a.score != b.score) return a.score < b.score;
          return a.last_step < b.last_step;
        };
        if (max_reloc < head_cands.size()) {
          std::partial_sort(head_cands.begin(), head_cands.begin() + max_reloc, head_cands.end(), asc);
        } else {
          std::sort(head_cands.begin(), head_cands.end(), asc);
        }
      }

      size_t reloc_idx = 0;
      for (const auto& t : tail_occ) {
        const int32_t t_gid = slot_to_gid_[static_cast<size_t>(t.slot)];
        if (t_gid < 0) continue;
        if (reloc_idx < max_reloc && t.score > head_cands[reloc_idx].score) {
          const int32_t h_slot = head_cands[reloc_idx++].slot;
          const int32_t h_old_gid = slot_to_gid_[static_cast<size_t>(h_slot)];
          uint8_t* dst_ptr = static_cast<uint8_t*>(slot_dev_ptr(h_slot));
          const void* src_ptr = slot_dev_ptr(t.slot);
          if (dst_ptr && src_ptr &&
              loom_cuda_memcpy_d2d(stream, dst_ptr, src_ptr, static_cast<size_t>(slot_bytes_)) == 0) {
            issued_d2d = true;
            if (h_old_gid >= 0) {
              const float old_sc = meta_[static_cast<size_t>(h_old_gid)].score;
              meta_[static_cast<size_t>(h_old_gid)].slot = -1;
              ++total_evictions_;
              notify_evicted(h_old_gid, old_sc);
            }
            const auto* src_base = static_cast<const uint8_t*>(src_ptr);
            GpuExpertView nv = slot_views_[static_cast<size_t>(t.slot)];
            nv.gate_w = dst_ptr + (static_cast<const uint8_t*>(nv.gate_w) - src_base);
            nv.gate_sf = dst_ptr + (static_cast<const uint8_t*>(nv.gate_sf) - src_base);
            nv.up_w = dst_ptr + (static_cast<const uint8_t*>(nv.up_w) - src_base);
            nv.up_sf = dst_ptr + (static_cast<const uint8_t*>(nv.up_sf) - src_base);
            nv.down_w = dst_ptr + (static_cast<const uint8_t*>(nv.down_w) - src_base);
            nv.down_sf = dst_ptr + (static_cast<const uint8_t*>(nv.down_sf) - src_base);
            nv.slot_id = h_slot;
            slot_views_[static_cast<size_t>(h_slot)] = nv;
            slot_to_gid_[static_cast<size_t>(h_slot)] = t_gid;
            meta_[static_cast<size_t>(t_gid)].slot = h_slot;
            slot_to_gid_[static_cast<size_t>(t.slot)] = -1;
            continue;
          }
        }
        const float t_old_sc = meta_[static_cast<size_t>(t_gid)].score;
        meta_[static_cast<size_t>(t_gid)].slot = -1;
        slot_to_gid_[static_cast<size_t>(t.slot)] = -1;
        ++total_evictions_;
        notify_evicted(t_gid, t_old_sc);
      }
      used_slots_ = new_cap;
    }
  }

  if (issued_d2d) {
    loom_cuda_stream_sync(stream);
  }

  uint64_t freed = 0;
  for (size_t i = 0; i < pop_count; ++i) {
    const auto ck = chunks_.back();
    chunks_.pop_back();
    if (ck.dev_ptr) loom_cuda_free(ck.dev_ptr);
    freed += ck.bytes;
    if (slab_bytes_ >= ck.bytes) slab_bytes_ -= ck.bytes;
    if (vram_tracker_ && *vram_tracker_ >= ck.bytes) *vram_tracker_ -= ck.bytes;
  }
  capacity_slots_ = new_cap;
  slot_to_gid_.resize(capacity_slots_, -1);
  slot_views_.resize(capacity_slots_);
  step_cold_victims_.clear();
  step_cold_vic_cursor_ = 0;
  ++elastic_shrink_ops_;
  elastic_reclaimed_bytes_ += freed;
  return freed;
}

uint32_t GpuExpertCache::grow_by_bytes(uint64_t avail_bytes, uint32_t max_total_slots) {
  if (slot_bytes_ == 0 || num_layers_ == 0 || experts_per_layer_ == 0) return 0;
  if (!chunks_.empty() && chunks_.back().slots != slots_per_chunk_) return 0;

  const uint32_t total_model_slots = num_layers_ * experts_per_layer_;
  const uint32_t hard_cap = (max_total_slots > 0)
                                ? std::min(max_total_slots, total_model_slots)
                                : total_model_slots;
  if (capacity_slots_ >= hard_cap) return 0;
  const uint32_t first_slots = std::min(hard_cap - capacity_slots_, slots_per_chunk_);
  if (avail_bytes < static_cast<uint64_t>(first_slots) * slot_bytes_) return 0;
  if (!ensure_promote_tmp()) return 0;

  uint32_t added_slots = 0;
  uint64_t rem = avail_bytes;
  while (capacity_slots_ < hard_cap) {
    /* Only emit a partial tail chunk when finishing the exact hard_cap ceiling so every
     * preceding chunk remains full (preserving slot_dev_ptr's fixed slots_per_chunk_ stride). */
    const uint32_t want_slots = std::min(hard_cap - capacity_slots_, slots_per_chunk_);
    const uint64_t want_bytes = static_cast<uint64_t>(want_slots) * slot_bytes_;
    if (rem < want_bytes) break;
    void* p = nullptr;
    if (loom_cuda_malloc(&p, static_cast<size_t>(want_bytes)) != 0 || !p) break;
    chunks_.push_back({p, want_slots, want_bytes});
    capacity_slots_ += want_slots;
    slab_bytes_ += want_bytes;
    if (vram_tracker_) *vram_tracker_ += want_bytes;
    added_slots += want_slots;
    rem -= want_bytes;
  }
  if (added_slots > 0) {
    slot_to_gid_.resize(capacity_slots_, -1);
    slot_views_.resize(capacity_slots_);
    victim_scratch_.reserve(capacity_slots_);
    ++elastic_grow_ops_;
  }
  return added_slots;
}

bool GpuExpertCache::alloc_dual_scratch(void* (&bufs)[2], uint32_t& half_cap, uint64_t& total_bytes,
                                        uint32_t want_cap, bool allow_halve) {
  free_dual_scratch(bufs, half_cap, total_bytes);
  if (slot_bytes_ == 0 || want_cap == 0) return false;
  uint32_t cap = want_cap;
  while (cap >= (allow_halve ? 4u : want_cap)) {
    const uint64_t half_bytes = static_cast<uint64_t>(cap) * slot_bytes_;
    void* p0 = nullptr, *p1 = nullptr;
    if (loom_cuda_malloc(&p0, static_cast<size_t>(half_bytes)) == 0 &&
        loom_cuda_malloc(&p1, static_cast<size_t>(half_bytes)) == 0) {
      if (!ensure_promote_tmp()) {
        loom_cuda_free(p0); loom_cuda_free(p1); return false;
      }
      bufs[0] = p0; bufs[1] = p1;
      half_cap = cap;
      total_bytes = 2ULL * half_bytes;
      if (vram_tracker_) *vram_tracker_ += total_bytes;
      return true;
    }
    if (p0) loom_cuda_free(p0);
    if (p1) loom_cuda_free(p1);
    if (!allow_halve) break;
    cap /= 2u;
  }
  return false;
}

void GpuExpertCache::free_dual_scratch(void* (&bufs)[2], uint32_t& half_cap, uint64_t& total_bytes) {
  for (int i = 0; i < 2; ++i) {
    if (bufs[i]) { loom_cuda_free(bufs[i]); bufs[i] = nullptr; }
  }
  if (vram_tracker_ && *vram_tracker_ >= total_bytes) *vram_tracker_ -= total_bytes;
  total_bytes = 0;
  half_cap = 0;
}

float GpuExpertCache::evict_slot_meta(int32_t slot) {
  const int32_t old_gid = slot_to_gid_[static_cast<size_t>(slot)];
  if (old_gid < 0) return 0.0f;
  const float old_sc = meta_[static_cast<size_t>(old_gid)].score;
  meta_[static_cast<size_t>(old_gid)].slot = -1;
  slot_to_gid_[static_cast<size_t>(slot)] = -1;
  ++total_evictions_;
  notify_evicted(old_gid, old_sc);
  return old_sc;
}

void GpuExpertCache::install_slot_meta(int32_t slot, int32_t gid, const GpuExpertView& view,
                                       bool mark_read, bool notify) {
  slot_to_gid_[static_cast<size_t>(slot)] = gid;
  slot_views_[static_cast<size_t>(slot)] = view;
  ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
  cm.slot = slot;
  if (mark_read) cm.last_read_step = current_step_;
  ++total_promotions_;
  if (notify) notify_installed(gid);
}

void GpuExpertCache::collect_cold_victims(std::vector<VictimEntry>& out, bool skip_prev_read_step,
                                          bool skip_curr_last_step, size_t max_keep) const {
  out.clear();
  out.reserve(capacity_slots_);
  for (uint32_t s = 0; s < capacity_slots_; ++s) {
    const int32_t og = slot_to_gid_[s];
    if (og < 0) continue;
    const ExpertMeta& om = meta_[static_cast<size_t>(og)];
    if (om.last_read_step == current_step_) continue;
    if (skip_curr_last_step && om.last_step == current_step_) continue;
    if (skip_prev_read_step && current_step_ > 1 && om.last_read_step + 1 >= current_step_) continue;
    float eff_score = om.score;
    if (has_l2_copy_fn_ && no_l2_evict_penalty_ > 1.0f && experts_per_layer_ > 0) {
      if (!has_l2_copy_fn_(static_cast<uint32_t>(og) / experts_per_layer_,
                           static_cast<uint32_t>(og) % experts_per_layer_)) {
        eff_score *= no_l2_evict_penalty_;
      }
    }
    out.push_back({eff_score, om.last_step, static_cast<int32_t>(s)});
  }
  const size_t keep = std::min<size_t>(out.size(), max_keep);
  if (keep == 0) return;
  auto vcmp = [](const VictimEntry& a, const VictimEntry& b) {
    if (a.score != b.score) return a.score < b.score;
    if (a.last_step != b.last_step) return a.last_step < b.last_step;
    return a.slot < b.slot;
  };
  if (keep < out.size()) {
    std::partial_sort(out.begin(), out.begin() + keep, out.end(), vcmp);
    out.resize(keep);
  } else {
    std::sort(out.begin(), out.end(), vcmp);
  }
}

bool GpuExpertCache::swizzle_expert_inplace(void* stream, uint8_t* dst, int32_t gn, int32_t gk,
                                            int32_t un, int32_t uk, int32_t dn, int32_t dk) const {
  auto one = [&](uint64_t sf_off, uint64_t lin_b, int32_t n, int32_t k) {
    return loom_cuda_memcpy_d2d(stream, d_promote_tmp_, dst + sf_off, static_cast<size_t>(lin_b)) == 0 &&
           loom_cuda_swizzle_e4m3_scales(stream, d_promote_tmp_, dst + sf_off, n, k) == 0;
  };
  return one(gate_sf_off_, gate_lin_sf_bytes_, gn, gk) &&
         one(up_sf_off_, up_lin_sf_bytes_, un, uk) &&
         one(down_sf_off_, down_lin_sf_bytes_, dn, dk);
}

GpuExpertCache::ExpertResolverFn GpuExpertCache::make_loader_resolver(const SafetensorsLoader& loader) {
  return [&loader](uint32_t lid, uint32_t eid, const uint8_t*& base, PackedExpertSlot& out) -> bool {
    base = loader.expert_slab_base();
    const PackedExpertSlot* ps = base ? loader.find_packed_expert(lid, eid) : nullptr;
    if (!ps) return false;
    out = *ps;
    return true;
  };
}

bool GpuExpertCache::ensure_prefill_staging(uint32_t experts_per_half) {
  if (staging_half_cap_ >= experts_per_half && d_staging_[0] && d_staging_[1]) return true;
  return alloc_dual_scratch(d_staging_, staging_half_cap_, staging_total_bytes_, experts_per_half, true);
}

void GpuExpertCache::release_prefill_staging() {
  free_dual_scratch(d_staging_, staging_half_cap_, staging_total_bytes_);
}

bool GpuExpertCache::ensure_lookahead_scratch(uint32_t experts_per_half, uint64_t min_free_vram_bytes) {
  if (lookahead_half_cap_ >= experts_per_half && d_lookahead_[0] && d_lookahead_[1]) return true;
  if (slot_bytes_ == 0 || experts_per_half == 0) return false;
  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0 &&
      free_vram < min_free_vram_bytes + 2ULL * static_cast<uint64_t>(experts_per_half) * slot_bytes_) {
    return false;
  }
  if (!alloc_dual_scratch(d_lookahead_, lookahead_half_cap_, lookahead_total_bytes_, experts_per_half, false)) {
    return false;
  }
  lookahead_swizzles_.reserve(std::max<size_t>(lookahead_swizzles_.capacity(), static_cast<size_t>(experts_per_half)));
  return true;
}

void GpuExpertCache::release_lookahead_scratch() {
  free_dual_scratch(d_lookahead_, lookahead_half_cap_, lookahead_total_bytes_);
}

void GpuExpertCache::reset() {
  release_prefill_staging();
  release_lookahead_scratch();
  for (auto& ck : chunks_) {
    if (ck.dev_ptr) loom_cuda_free(ck.dev_ptr);
  }
  chunks_.clear();
  if (vram_tracker_ && *vram_tracker_ >= slab_bytes_) *vram_tracker_ -= slab_bytes_;
  if (d_promote_tmp_) {
    loom_cuda_free(d_promote_tmp_);
    if (vram_tracker_ && *vram_tracker_ >= promote_tmp_bytes_) *vram_tracker_ -= promote_tmp_bytes_;
    d_promote_tmp_ = nullptr;
  }
  slab_bytes_ = 0;
  promote_tmp_bytes_ = 0;
  capacity_slots_ = 0;
  used_slots_ = 0;
  current_step_ = 0;
  total_hits_ = 0;
  total_misses_ = 0;
  step_hits_total_ = 0;
  step_misses_total_ = 0;
  total_promotions_ = 0;
  total_evictions_ = 0;
  elastic_shrink_ops_ = 0;
  elastic_grow_ops_ = 0;
  elastic_reclaimed_bytes_ = 0;
  meta_.clear();
  slot_to_gid_.clear();
  slot_views_.clear();
  step_missed_gids_.clear();
  victim_scratch_.clear();
  step_cold_victims_.clear();
  step_cold_vic_cursor_ = 0;
  pending_swizzles_.clear();
  lookahead_swizzles_.clear();
  async_promote_pending_ = false;
  last_async_promote_event_ = nullptr;
  last_async_copy_stream_ = nullptr;
  total_lookahead_prefetches_ = 0;
  total_lookahead_l1_promotes_ = 0;
  total_lookahead_transient_ = 0;
  total_lookahead_hits_ = 0;
}

void GpuExpertCache::begin_step(bool prepare_lookahead_victims, uint32_t max_cold_victims) {
  ++current_step_;
  step_hits_total_ = 0;
  step_misses_total_ = 0;
  for (int32_t gid : step_missed_gids_) {
    meta_[static_cast<size_t>(gid)].in_miss_list = false;
    meta_[static_cast<size_t>(gid)].step_hits = 0;
  }
  step_missed_gids_.clear();
  step_cold_victims_.clear();
  step_cold_vic_cursor_ = 0;
  step_dualbus_promotes_ = 0;
  if (prepare_lookahead_victims && capacity_slots_ > 0 && used_slots_ == capacity_slots_) {
    collect_cold_victims(step_cold_victims_, /*skip_prev_read_step=*/(lookahead_half_cap_ > 0),
                         /*skip_curr_last_step=*/false, max_cold_victims);
  }
}

bool GpuExpertCache::lookup_and_touch(uint32_t layer_id,
                                      uint32_t expert_id,
                                      GpuExpertView* out_view,
                                      bool record_stats,
                                      float touch_weight) {
  if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return false;
  const int32_t gid = make_gid(layer_id, expert_id);
  ExpertMeta& m = meta_[static_cast<size_t>(gid)];
  m.score += touch_weight;
  m.last_step = current_step_;
  m.last_read_step = current_step_;
  ++m.step_hits;

  if (m.slot >= 0) {
    if (record_stats) {
      ++total_hits_;
      ++step_hits_total_;
    }
    if (out_view) *out_view = slot_views_[static_cast<size_t>(m.slot)];
    return true;
  }

  if (record_stats) {
    ++total_misses_;
    ++step_misses_total_;
  }
  if (capacity_slots_ > 0 && !m.in_miss_list) {
    m.in_miss_list = true;
    step_missed_gids_.push_back(gid);
  }
  return false;
}

bool GpuExpertCache::lookup_readonly(uint32_t layer_id,
                                     uint32_t expert_id,
                                     GpuExpertView* out_view,
                                     bool record_stats) {
  if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return false;
  const int32_t gid = make_gid(layer_id, expert_id);
  ExpertMeta& m = meta_[static_cast<size_t>(gid)];
  if (m.slot >= 0) {
    m.last_read_step = current_step_;
    if (record_stats) {
      ++total_hits_;
      ++step_hits_total_;
    }
    if (out_view) *out_view = slot_views_[static_cast<size_t>(m.slot)];
    return true;
  }
  if (record_stats) {
    ++total_misses_;
    ++step_misses_total_;
  }
  return false;
}

void GpuExpertCache::commit_touch(uint32_t layer_id, uint32_t expert_id, float touch_weight) {
  if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return;
  const int32_t gid = make_gid(layer_id, expert_id);
  ExpertMeta& m = meta_[static_cast<size_t>(gid)];
  m.score += touch_weight;
  m.last_step = current_step_;
  m.last_read_step = current_step_;
  ++m.step_hits;
  if (m.slot < 0 && capacity_slots_ > 0 && !m.in_miss_list) {
    m.in_miss_list = true;
    step_missed_gids_.push_back(gid);
  }
}

bool GpuExpertCache::upload_expert_to_dev_ptr(const uint8_t* host_slab,
                                              const PackedExpertSlot& host_slot,
                                              void* dst_dev_slot,
                                              int32_t slot_id,
                                              void* stream,
                                              GpuExpertView& out_view,
                                              std::vector<PendingSwizzle>* pending_swizzles,
                                              uint64_t dst_cap_bytes) const {
  if (!host_slab || !dst_dev_slot || (needs_swizzle() && !d_promote_tmp_)) return false;
  auto* dst = static_cast<uint8_t*>(dst_dev_slot);
  const uint64_t eff_cap = (dst_cap_bytes > 0) ? dst_cap_bytes : slot_bytes_;

  const bool fast_exact =
      direct_h2d_layout_ &&
      (host_slot.gate_proj.weight_offset - host_slot.slab_offset == gate_w_off_) &&
      (host_slot.gate_proj.scale_offset - host_slot.slab_offset == gate_sf_off_) &&
      (host_slot.up_proj.weight_offset - host_slot.slab_offset == up_w_off_) &&
      (host_slot.up_proj.scale_offset - host_slot.slab_offset == up_sf_off_) &&
      (host_slot.down_proj.weight_offset - host_slot.slab_offset == down_w_off_) &&
      (host_slot.down_proj.scale_offset - host_slot.slab_offset == down_sf_off_) &&
      (host_slot.total_bytes <= eff_cap);

  /* INT4 slabs and Shuttle frames share the canonical aligned layout. Never swizzle BF16. */
  if (host_slot.quant_format == ExpertQuantFormat::kInt4G128 || quant_format_ == ExpertQuantFormat::kInt4G128) {
    if (host_slot.quant_format != quant_format_ || !fast_exact || host_slot.total_bytes != slot_bytes_) return false;
  }
  if (fast_exact) {
    /* Pre-reserve pending_swizzles BEFORE any H2D DMA overwrites dst so push_back can NEVER throw post-DMA! */
    if (needs_swizzle() && pending_swizzles && pending_swizzles->size() == pending_swizzles->capacity()) {
      pending_swizzles->reserve(pending_swizzles->size() + 1u);
    }
    if (loom_cuda_memcpy_h2d(stream, dst, host_slab + host_slot.slab_offset,
                             static_cast<size_t>(host_slot.total_bytes)) != 0) {
      return false;
    }
    if (needs_swizzle()) {
      if (pending_swizzles) {
        pending_swizzles->push_back({dst,
                                     host_slot.gate_proj.out_features, host_slot.gate_proj.in_features,
                                     host_slot.up_proj.out_features, host_slot.up_proj.in_features,
                                     host_slot.down_proj.out_features, host_slot.down_proj.in_features});
      } else if (!swizzle_expert_inplace(stream, dst, host_slot.gate_proj.out_features, host_slot.gate_proj.in_features,
                                         host_slot.up_proj.out_features, host_slot.up_proj.in_features,
                                         host_slot.down_proj.out_features, host_slot.down_proj.in_features)) {
        return false;
      }
    }
  } else if (quant_format_ == ExpertQuantFormat::kMxfp4) {
    /* Coalesce Direct-DMA MXFP4 L2 frames from 6 separate H2Ds down to 1 single H2D (when full span
     * fits in eff_cap, e.g. Dual-Bus split buffers) or 2 coalesced H2Ds (weights run + scales run)! */
    struct Piece {
      uint64_t src_off;
      uint64_t bytes;
      int id; /* 0=gw, 1=gs, 2=uw, 3=us, 4=dw, 5=ds */
    };
    Piece pieces[6] = {
        {host_slot.gate_proj.weight_offset, host_slot.gate_proj.weight_bytes, 0},
        {host_slot.gate_proj.scale_offset, host_slot.gate_proj.scale_bytes, 1},
        {host_slot.up_proj.weight_offset, host_slot.up_proj.weight_bytes, 2},
        {host_slot.up_proj.scale_offset, host_slot.up_proj.scale_bytes, 3},
        {host_slot.down_proj.weight_offset, host_slot.down_proj.weight_bytes, 4},
        {host_slot.down_proj.scale_offset, host_slot.down_proj.scale_bytes, 5},
    };
    for (int a = 1; a < 6; ++a) {
      const Piece key = pieces[a];
      int b = a;
      while (b > 0 && key.src_off < pieces[b - 1].src_off) {
        pieces[b] = pieces[b - 1];
        --b;
      }
      pieces[b] = key;
    }
    const uint64_t min_off = pieces[0].src_off;
    uint64_t max_end = 0;
    bool single_aligned = true;
    for (int i = 0; i < 6; ++i) {
      max_end = std::max(max_end, pieces[i].src_off + pieces[i].bytes);
      if (((pieces[i].src_off - min_off) & 15ULL) != 0ULL) single_aligned = false;
    }

    void* ptrs[6] = {};
    if (single_aligned && max_end > min_off && (max_end - min_off) <= eff_cap) {
      /* 1 single contiguous H2D copy for the entire Direct-DMA MXFP4 expert! */
      if (loom_cuda_memcpy_h2d(stream, dst, host_slab + min_off, static_cast<size_t>(max_end - min_off)) != 0) {
        return false;
      }
      for (int i = 0; i < 6; ++i) {
        ptrs[pieces[i].id] = dst + (pieces[i].src_off - min_off);
      }
    } else {
      /* Coalesce exact-contiguous 16B-aligned runs (typically 2 H2Ds: all weights + all scales -> 0 extra VRAM!). */
      uint64_t dst_cur = 0;
      int i = 0;
      while (i < 6) {
        const uint64_t run_beg = pieces[i].src_off;
        uint64_t run_end = run_beg + pieces[i].bytes;
        int j = i + 1;
        while (j < 6 && pieces[j].src_off == run_end && ((pieces[j].src_off - run_beg) & 15ULL) == 0ULL) {
          run_end += pieces[j].bytes;
          ++j;
        }
        const uint64_t run_bytes = run_end - run_beg;
        if (dst_cur + run_bytes > eff_cap) return false;
        if (loom_cuda_memcpy_h2d(stream, dst + dst_cur, host_slab + run_beg, static_cast<size_t>(run_bytes)) != 0) {
          return false;
        }
        for (int k = i; k < j; ++k) {
          ptrs[pieces[k].id] = dst + dst_cur + (pieces[k].src_off - run_beg);
        }
        dst_cur = align_up(dst_cur + run_bytes, 16ULL);
        i = j;
      }
    }
    out_view.gate_w = ptrs[0];
    out_view.gate_sf = ptrs[1];
    out_view.gate_scale_2 = host_slot.gate_proj.weight_scale_2;
    out_view.gate_input_scale = host_slot.gate_proj.input_scale;
    out_view.up_w = ptrs[2];
    out_view.up_sf = ptrs[3];
    out_view.up_scale_2 = host_slot.up_proj.weight_scale_2;
    out_view.up_input_scale = host_slot.up_proj.input_scale;
    out_view.down_w = ptrs[4];
    out_view.down_sf = ptrs[5];
    out_view.down_scale_2 = host_slot.down_proj.weight_scale_2;
    out_view.down_input_scale = host_slot.down_proj.input_scale;
    out_view.slot_id = slot_id;
    return true;
  } else {
    auto upload_proj = [&](const PackedProjView& p, uint64_t w_off, uint64_t sf_off) -> bool {
      if (loom_cuda_memcpy_h2d(stream, dst + w_off, host_slab + p.weight_offset,
                               static_cast<size_t>(p.weight_bytes)) != 0) {
        return false;
      }
      if (loom_cuda_memcpy_h2d(stream, d_promote_tmp_, host_slab + p.scale_offset,
                               static_cast<size_t>(p.scale_bytes)) != 0) {
        return false;
      }
      return loom_cuda_swizzle_e4m3_scales(stream, d_promote_tmp_, dst + sf_off,
                                           p.out_features, p.in_features) == 0;
    };
    if (!upload_proj(host_slot.gate_proj, gate_w_off_, gate_sf_off_) ||
        !upload_proj(host_slot.up_proj, up_w_off_, up_sf_off_) ||
        !upload_proj(host_slot.down_proj, down_w_off_, down_sf_off_)) {
      return false;
    }
  }

  out_view.gate_w = dst + gate_w_off_;
  out_view.gate_sf = dst + gate_sf_off_;
  out_view.gate_scale_2 = host_slot.gate_proj.weight_scale_2;
  out_view.gate_input_scale = host_slot.gate_proj.input_scale;

  out_view.up_w = dst + up_w_off_;
  out_view.up_sf = dst + up_sf_off_;
  out_view.up_scale_2 = host_slot.up_proj.weight_scale_2;
  out_view.up_input_scale = host_slot.up_proj.input_scale;

  out_view.down_w = dst + down_w_off_;
  out_view.down_sf = dst + down_sf_off_;
  out_view.down_scale_2 = host_slot.down_proj.weight_scale_2;
  out_view.down_input_scale = host_slot.down_proj.input_scale;

  out_view.slot_id = slot_id;
  return true;
}

bool GpuExpertCache::stage_prefill_expert(int half,
                                          uint32_t slot_in_half,
                                          const uint8_t* host_slab,
                                          const PackedExpertSlot& host_slot,
                                          void* stream,
                                          GpuExpertView& out_view,
                                          std::vector<PendingSwizzle>* deferred_swizzles) const {
  if (half < 0 || half > 1 || slot_in_half >= staging_half_cap_ || !d_staging_[half]) return false;
  void* dst = static_cast<uint8_t*>(d_staging_[half]) + static_cast<uint64_t>(slot_in_half) * slot_bytes_;
  return upload_expert_to_dev_ptr(host_slab, host_slot, dst, static_cast<int32_t>(slot_in_half),
                                  stream, out_view, deferred_swizzles);
}

bool GpuExpertCache::promote_explicit(uint32_t layer_id,
                                      uint32_t expert_id,
                                      const SafetensorsLoader& loader,
                                      void* stream) {
  if (capacity_slots_ == 0 || layer_id >= num_layers_ || expert_id >= experts_per_layer_) return false;
  const int32_t gid = make_gid(layer_id, expert_id);
  if (meta_[static_cast<size_t>(gid)].slot >= 0) return true;
  const PackedExpertSlot* ps = loader.find_packed_expert(layer_id, expert_id);
  if (!ps || !loader.expert_slab_base()) return false;

  int32_t dst_slot = -1;
  if (used_slots_ < capacity_slots_) {
    dst_slot = static_cast<int32_t>(used_slots_++);
  } else {
    float min_sc = 1e30f;
    uint64_t min_step = UINT64_MAX;
    for (uint32_t s = 0; s < capacity_slots_; ++s) {
      const int32_t og = slot_to_gid_[s];
      const ExpertMeta& om = meta_[static_cast<size_t>(og)];
      if (om.score < min_sc || (om.score == min_sc && om.last_step < min_step)) {
        min_sc = om.score;
        min_step = om.last_step;
        dst_slot = static_cast<int32_t>(s);
      }
    }
    if (dst_slot < 0) return false;
    evict_slot_meta(dst_slot);
  }

  void* dst_dev = slot_dev_ptr(dst_slot);
  GpuExpertView view{};
  if (!upload_expert_to_dev_ptr(loader.expert_slab_base(), *ps, dst_dev, dst_slot, stream, view)) return false;
  install_slot_meta(dst_slot, gid, view, /*mark_read=*/false);
  return true;
}

bool GpuExpertCache::try_promote_dualbus_inplace(uint32_t layer_id,
                                                 uint32_t expert_id,
                                                 float projected_bonus,
                                                 const uint8_t* host_slab,
                                                 const PackedExpertSlot& host_slot,
                                                 void* copy_stream,
                                                 GpuExpertView& out_view,
                                                 uint32_t protect_layer_begin,
                                                 std::vector<PendingSwizzle>* deferred_swizzles) {
  if (capacity_slots_ == 0 || chunks_.empty() || !host_slab ||
      layer_id >= num_layers_ || expert_id >= experts_per_layer_) {
    return false;
  }
  const int32_t gid = make_gid(layer_id, expert_id);
  ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
  if (cm.slot >= 0) return false;

  if (used_slots_ < capacity_slots_) {
    const int32_t dst_slot = static_cast<int32_t>(used_slots_);
    void* dst_dev = slot_dev_ptr(dst_slot);
    if (!dst_dev || (needs_swizzle() && !d_promote_tmp_)) return false;
    if (needs_swizzle() && direct_h2d_layout_ && deferred_swizzles &&
        deferred_swizzles->size() == deferred_swizzles->capacity()) {
      try {
        deferred_swizzles->reserve(deferred_swizzles->size() + 1u);
      } catch (const std::bad_alloc&) {
        return false;
      }
    }
    GpuExpertView view{};
    if (!upload_expert_to_dev_ptr(host_slab, host_slot, dst_dev, dst_slot, copy_stream, view, deferred_swizzles)) {
      return false;
    }
    ++used_slots_;
    install_slot_meta(dst_slot, gid, view, /*mark_read=*/true);
    ++step_dualbus_promotes_;
    out_view = view;
    return true;
  }

  /* Case 2: L1 full -> O(1) check against coldest eligible shadow-aware victim from begin_step! */
  const float cand_score = cm.score + std::max(projected_bonus, 0.0f);
  while (step_cold_vic_cursor_ < step_cold_victims_.size()) {
    const VictimEntry& vic = step_cold_victims_[step_cold_vic_cursor_];
    const int32_t s = vic.slot;
    if (s < 0 || static_cast<uint32_t>(s) >= capacity_slots_) {
      ++step_cold_vic_cursor_;
      continue;
    }
    const int32_t old_gid = slot_to_gid_[static_cast<size_t>(s)];
    if (old_gid < 0) {
      ++step_cold_vic_cursor_;
      continue;
    }
    const uint32_t old_lid = static_cast<uint32_t>(old_gid) / experts_per_layer_;
    const uint32_t old_eid = static_cast<uint32_t>(old_gid) % experts_per_layer_;
    if (old_lid >= protect_layer_begin) {
      ++step_cold_vic_cursor_;
      continue;
    }
    const ExpertMeta& om = meta_[static_cast<size_t>(old_gid)];
    if (om.slot != s || om.last_read_step == current_step_ || om.last_step == current_step_) {
      ++step_cold_vic_cursor_;
      continue;
    }
    /* Prefer L1 victims that still have an L2 shadow copy; allow evicting L1-only victims ONLY when
     * they are genuinely cold/untouched (never used in this session OR idle >= 12 steps), while
     * vic.score ALREADY incorporates no_l2_evict_penalty_ (2.5x) from collect_cold_victims! */
    if (has_l2_copy_fn_ && !has_l2_copy_fn_(old_lid, old_eid)) {
      const bool stale_l1_only =
          (om.last_step == 0u) || (current_step_ > om.last_step && (current_step_ - om.last_step) >= 12u);
      if (!stale_l1_only) {
        ++step_cold_vic_cursor_;
        continue;
      }
    }
    /* step_cold_victims_ is sorted ascending by shadow-aware eff_score: stop O(1) if not hotter! */
    if (cand_score <= vic.score + hysteresis_margin_) {
      return false;
    }

    void* dst_dev = slot_dev_ptr(s);
    if (!dst_dev || (needs_swizzle() && !d_promote_tmp_)) return false;
    if (needs_swizzle() && direct_h2d_layout_ && deferred_swizzles &&
        deferred_swizzles->size() == deferred_swizzles->capacity()) {
      try {
        deferred_swizzles->reserve(deferred_swizzles->size() + 1u);
      } catch (const std::bad_alloc&) {
        return false;
      }
    }
    /* Revoke old resident mapping atomically with slot claim BEFORE H2D DMA overwrites dst_dev! */
    ++step_cold_vic_cursor_;
    evict_slot_meta(s);
    GpuExpertView view{};
    if (!upload_expert_to_dev_ptr(host_slab, host_slot, dst_dev, s, copy_stream, view, deferred_swizzles)) {
      return false;
    }
    install_slot_meta(s, gid, view, /*mark_read=*/true);
    ++step_dualbus_promotes_;
    out_view = view;
    return true;
  }
  return false;
}

uint32_t GpuExpertCache::end_step_promote_async(const SafetensorsLoader& loader, void* copy_stream,
                                                void* done_event, bool is_prefill, uint32_t max_promote_steady,
                                                uint32_t max_promote_fill, bool defer_swizzle) {
  return end_step_promote_async_with_resolver(make_loader_resolver(loader), copy_stream, done_event, is_prefill,
                                              max_promote_steady, max_promote_fill, defer_swizzle);
}

uint32_t GpuExpertCache::end_step_promote_async_with_resolver(const ExpertResolverFn& resolver,
                                                              void* copy_stream,
                                                              void* done_event,
                                                              bool is_prefill,
                                                              uint32_t max_promote_steady,
                                                              uint32_t max_promote_fill,
                                                              bool defer_swizzle) {
  const uint32_t promoted =
      promote_core(resolver, copy_stream, is_prefill, max_promote_steady, max_promote_fill, defer_swizzle);
  if (done_event) {
    loom_cuda_event_record(done_event, copy_stream);
  }
  if (promoted > 0) {
    async_promote_pending_ = true;
    last_async_promote_event_ = done_event;
    last_async_copy_stream_ = copy_stream;
    loom_cuda_stream_query(copy_stream);
  }
  return promoted;
}

uint32_t GpuExpertCache::prefetch_layer_lookahead_async(
    uint32_t layer_id,
    const int32_t* cand_eids,
    uint32_t num_cands,
    const ExpertResolverFn& resolver,
    void* copy_stream,
    void* done_event,
    int transient_half,
    float cold_victim_max_score,
    std::vector<std::pair<int32_t, GpuExpertView>>& out_transient_views,
    bool* out_used_transient,
    bool* out_installed_l1) {
  out_transient_views.clear();
  if (out_used_transient) *out_used_transient = false;
  if (out_installed_l1) *out_installed_l1 = false;
  if (!cand_eids || num_cands == 0 || !resolver || layer_id >= num_layers_ || capacity_slots_ == 0 || chunks_.empty()) {
    return 0;
  }

  /* Pre-reserve ALL output/swizzle tracking vectors BEFORE any resolver pin or H2D DMA! */
  try {
    if (needs_swizzle() && direct_h2d_layout_) {
      lookahead_swizzles_.reserve(lookahead_swizzles_.size() + num_cands);
    }
    if (transient_half >= 0 && transient_half <= 1 && d_lookahead_[transient_half] && lookahead_half_cap_ > 0) {
      out_transient_views.reserve(std::min<size_t>(num_cands, lookahead_half_cap_));
    }
  } catch (const std::bad_alloc&) {
    return 0;
  }

  uint32_t uploaded = 0;
  uint32_t trans_used = 0;
  for (uint32_t i = 0; i < num_cands; ++i) {
    const int32_t eid = cand_eids[i];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts_per_layer_) continue;
    const int32_t gid = make_gid(layer_id, static_cast<uint32_t>(eid));
    ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
    if (cm.slot >= 0) continue;

    const uint8_t* host_slab = nullptr;
    PackedExpertSlot ps{};
    bool resolved = false;
    try {
      resolved = resolver(layer_id, static_cast<uint32_t>(eid), host_slab, ps) && (host_slab != nullptr);
    } catch (...) {
      /* Stop cleanly so any already-submitted DMAs still record done_event and async_promote_pending_. */
      break;
    }
    if (!resolved) continue;

    bool placed_in_l1 = false;
    if (used_slots_ < capacity_slots_) {
      const int32_t dst_slot = static_cast<int32_t>(used_slots_);
      GpuExpertView view{};
      if (upload_expert_to_dev_ptr(host_slab, ps, slot_dev_ptr(dst_slot), dst_slot, copy_stream, view,
                                   direct_h2d_layout_ ? &lookahead_swizzles_ : nullptr)) {
        ++used_slots_;
        install_slot_meta(dst_slot, gid, view, /*mark_read=*/true);
        ++uploaded; ++total_lookahead_prefetches_; ++total_lookahead_l1_promotes_;
        placed_in_l1 = true;
        if (out_installed_l1) *out_installed_l1 = true;
      }
    } else if (cold_victim_max_score > 0.0f) {
      while (step_cold_vic_cursor_ < step_cold_victims_.size()) {
        const int32_t dst_slot = step_cold_victims_[step_cold_vic_cursor_].slot;
        if (dst_slot < 0 || static_cast<uint32_t>(dst_slot) >= capacity_slots_) { ++step_cold_vic_cursor_; continue; }
        const int32_t old_gid = slot_to_gid_[static_cast<size_t>(dst_slot)];
        if (old_gid < 0 || meta_[static_cast<size_t>(old_gid)].last_read_step == current_step_) {
          ++step_cold_vic_cursor_; continue;
        }
        if (meta_[static_cast<size_t>(old_gid)].score >= cold_victim_max_score) break;
        void* dst_dev = slot_dev_ptr(dst_slot);
        if (!dst_dev || (needs_swizzle() && !d_promote_tmp_)) break;
        ++step_cold_vic_cursor_;
        /* Revoke old resident mapping atomically with slot claim BEFORE H2D DMA overwrites dst_dev! */
        const float evicted_sc = evict_slot_meta(dst_slot);
        GpuExpertView view{};
        if (upload_expert_to_dev_ptr(host_slab, ps, dst_dev, dst_slot, copy_stream, view,
                                     direct_h2d_layout_ ? &lookahead_swizzles_ : nullptr)) {
          install_slot_meta(dst_slot, gid, view, /*mark_read=*/true);
          if (cm.score < evicted_sc + 0.25f) cm.score = evicted_sc + 0.25f;
          ++uploaded; ++total_lookahead_prefetches_; ++total_lookahead_l1_promotes_;
          placed_in_l1 = true;
          if (out_installed_l1) *out_installed_l1 = true;
        }
        break;
      }
    }

    if (!placed_in_l1 && transient_half >= 0 && transient_half <= 1 &&
        d_lookahead_[transient_half] && trans_used < lookahead_half_cap_) {
      void* dst_dev = static_cast<uint8_t*>(d_lookahead_[transient_half]) +
                      static_cast<uint64_t>(trans_used) * slot_bytes_;
      GpuExpertView view{};
      if (upload_expert_to_dev_ptr(host_slab, ps, dst_dev, -2 - static_cast<int32_t>(trans_used),
                                   copy_stream, view,
                                   direct_h2d_layout_ ? &lookahead_swizzles_ : nullptr)) {
        out_transient_views.push_back({eid, view});
        ++trans_used;
        ++uploaded;
        ++total_lookahead_prefetches_;
        ++total_lookahead_transient_;
        if (out_used_transient) *out_used_transient = true;
      }
    }
  }

  if (uploaded > 0) {
    if (done_event) loom_cuda_event_record(done_event, copy_stream);
    async_promote_pending_ = true;
    last_async_promote_event_ = done_event;
    last_async_copy_stream_ = copy_stream;
    loom_cuda_stream_query(copy_stream);
  }
  return uploaded;
}

bool GpuExpertCache::flush_swizzle_list(void* compute_stream, std::vector<PendingSwizzle>& list) const {
  if (!needs_swizzle() || list.empty()) {
    list.clear();
    return true;
  }

  const auto& p0 = list[0];
  const bool gu_aligned = (p0.gate_n > 0 && p0.gate_k > 0 &&
                           p0.gate_n == p0.up_n && p0.gate_k == p0.up_k &&
                           (p0.gate_n % 128) == 0 && (p0.gate_k % 64) == 0);
  const bool dn_aligned = (p0.down_n > 0 && p0.down_k > 0 &&
                           (p0.down_n % 128) == 0 && (p0.down_k % 64) == 0);
  bool all_uniform = gu_aligned && dn_aligned;
  if (all_uniform) {
    for (size_t i = 1; i < list.size(); ++i) {
      const auto& pi = list[i];
      if (pi.gate_n != p0.gate_n || pi.gate_k != p0.gate_k ||
          pi.up_n != p0.up_n || pi.up_k != p0.up_k ||
          pi.down_n != p0.down_n || pi.down_k != p0.down_k) {
        all_uniform = false;
        break;
      }
    }
  }

  if (all_uniform) {
    /* Zero-heap-allocation chunked stack batching: flush_swizzle_list can NEVER throw std::bad_alloc! */
    constexpr size_t kStackMax = 64;
    if (p0.gate_n == p0.down_n && p0.gate_k == p0.down_k) {
      void* stack_ptrs[kStackMax * 3];
      bool ok = true;
      for (size_t off = 0; off < list.size() && ok; off += kStackMax) {
        const size_t cnt = std::min<size_t>(kStackMax, list.size() - off);
        size_t n = 0;
        for (size_t i = 0; i < cnt; ++i) {
          const auto& ps = list[off + i];
          stack_ptrs[n++] = ps.dst + gate_sf_off_;
          stack_ptrs[n++] = ps.dst + up_sf_off_;
          stack_ptrs[n++] = ps.dst + down_sf_off_;
        }
        if (loom_cuda_swizzle_e4m3_scales_inplace_batch(
                compute_stream, stack_ptrs, static_cast<int32_t>(n), p0.gate_n, p0.gate_k) != 0) {
          ok = false;
        }
      }
      list.clear();
      return ok;
    }
    void* stack_gu[kStackMax * 2];
    void* stack_dn[kStackMax];
    bool ok = true;
    for (size_t off = 0; off < list.size() && ok; off += kStackMax) {
      const size_t cnt = std::min<size_t>(kStackMax, list.size() - off);
      size_t ngu = 0, ndn = 0;
      for (size_t i = 0; i < cnt; ++i) {
        const auto& ps = list[off + i];
        stack_gu[ngu++] = ps.dst + gate_sf_off_;
        stack_gu[ngu++] = ps.dst + up_sf_off_;
        stack_dn[ndn++] = ps.dst + down_sf_off_;
      }
      if (loom_cuda_swizzle_e4m3_scales_inplace_batch(
              compute_stream, stack_gu, static_cast<int32_t>(ngu), p0.gate_n, p0.gate_k) != 0 ||
          loom_cuda_swizzle_e4m3_scales_inplace_batch(
              compute_stream, stack_dn, static_cast<int32_t>(ndn), p0.down_n, p0.down_k) != 0) {
        ok = false;
      }
    }
    list.clear();
    return ok;
  }

  if (!d_promote_tmp_) { list.clear(); return false; }
  bool ok = true;
  for (const auto& ps : list) {
    if (!swizzle_expert_inplace(compute_stream, ps.dst, ps.gate_n, ps.gate_k, ps.up_n, ps.up_k, ps.down_n, ps.down_k)) {
      ok = false;
      break;
    }
  }
  list.clear();
  return ok;
}

uint32_t GpuExpertCache::end_step_promote(const SafetensorsLoader& loader, void* stream,
                                          uint32_t max_promote_steady, uint32_t max_promote_fill, bool is_prefill) {
  const uint32_t promoted = promote_core(make_loader_resolver(loader), stream, is_prefill, max_promote_steady, max_promote_fill);
  if (promoted > 0) loom_cuda_stream_sync(stream);
  return promoted;
}

bool GpuExpertCache::save_hotness_profile(const std::string& path) const {
  if (path.empty() || meta_.empty() || num_layers_ == 0 || experts_per_layer_ == 0) return false;

  struct RankedEntry {
    uint32_t layer_id;
    uint32_t expert_id;
    float score;
    bool resident;
  };
  std::vector<RankedEntry> ranked;
  ranked.reserve(std::min<size_t>(meta_.size(), 4096));

  for (uint32_t l = 0; l < num_layers_; ++l) {
    const size_t base = static_cast<size_t>(l) * experts_per_layer_;
    for (uint32_t e = 0; e < experts_per_layer_; ++e) {
      const ExpertMeta& m = meta_[base + e];
      if (m.score > 0.0f || m.slot >= 0) {
        ranked.push_back({l, e, std::isfinite(m.score) ? m.score : 0.0f, m.slot >= 0});
      }
    }
  }

  std::sort(ranked.begin(), ranked.end(), [](const RankedEntry& a, const RankedEntry& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.resident != b.resident) return a.resident;
    if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
    return a.expert_id < b.expert_id;
  });

  HotnessProfileHeader hdr{};
  hdr.magic = kHotnessProfileMagic;
  hdr.version = kHotnessProfileVersion;
  hdr.num_layers = num_layers_;
  hdr.experts_per_layer = experts_per_layer_;
  hdr.num_entries = static_cast<uint32_t>(ranked.size());
  hdr.reserved = 0;

  std::vector<uint8_t> buf(sizeof(hdr) + ranked.size() * sizeof(HotnessProfileEntry));
  std::memcpy(buf.data(), &hdr, sizeof(hdr));
  for (size_t i = 0; i < ranked.size(); ++i) {
    HotnessProfileEntry pe{ranked[i].layer_id, ranked[i].expert_id, ranked[i].score};
    std::memcpy(buf.data() + sizeof(hdr) + i * sizeof(HotnessProfileEntry), &pe, sizeof(pe));
  }
  return memory::atomic_write_cache_file(path, buf.data(), buf.size());
}

bool GpuExpertCache::read_hotness_profile_entries(const std::string& path,
                                                  std::vector<HotnessEntry>& out_entries) const {
  out_entries.clear();
  if (path.empty() || num_layers_ == 0 || experts_per_layer_ == 0 || meta_.empty()) return false;
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamoff fsz_off = ifs.tellg();
  if (fsz_off < static_cast<std::streamoff>(sizeof(HotnessProfileHeader))) return false;
  const uint64_t fsz = static_cast<uint64_t>(fsz_off);
  ifs.seekg(0, std::ios::beg);

  HotnessProfileHeader hdr{};
  if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
  if (hdr.magic != kHotnessProfileMagic || hdr.version != kHotnessProfileVersion ||
      hdr.experts_per_layer != experts_per_layer_ || hdr.num_layers == 0 || hdr.num_entries == 0) {
    return false;
  }
  const uint64_t max_possible =
      static_cast<uint64_t>(hdr.num_layers) * static_cast<uint64_t>(hdr.experts_per_layer);
  if (hdr.num_entries > max_possible || hdr.num_entries > 16777216u) return false;
  const uint64_t expected_bytes =
      sizeof(HotnessProfileHeader) + static_cast<uint64_t>(hdr.num_entries) * sizeof(HotnessProfileEntry);
  if (fsz != expected_bytes) return false;

  std::vector<HotnessProfileEntry> raw(hdr.num_entries);
  if (!ifs.read(reinterpret_cast<char*>(raw.data()),
                static_cast<std::streamsize>(raw.size() * sizeof(HotnessProfileEntry)))) {
    return false;
  }

  std::vector<int32_t> gid_to_idx(meta_.size(), -1);
  out_entries.reserve(raw.size());
  for (const auto& e : raw) {
    if (e.layer_id >= num_layers_ || e.expert_id >= experts_per_layer_) continue;
    if (!std::isfinite(e.score) || e.score < 0.0f) continue;
    const size_t gid = static_cast<size_t>(make_gid(e.layer_id, e.expert_id));
    if (gid_to_idx[gid] >= 0) {
      auto& prev = out_entries[static_cast<size_t>(gid_to_idx[gid])];
      if (e.score > prev.score) prev.score = e.score;
      continue;
    }
    gid_to_idx[gid] = static_cast<int32_t>(out_entries.size());
    out_entries.push_back({e.layer_id, e.expert_id, e.score});
  }

  std::sort(out_entries.begin(), out_entries.end(), [](const HotnessEntry& a, const HotnessEntry& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
    return a.expert_id < b.expert_id;
  });
  return !out_entries.empty();
}

bool GpuExpertCache::preload_expert_from_host(uint32_t layer_id,
                                              uint32_t expert_id,
                                              float score,
                                              const uint8_t* host_slab,
                                              const PackedExpertSlot& host_slot,
                                              void* stream,
                                              std::vector<PendingSwizzle>* batch_swizzles) {
  if (capacity_slots_ == 0 || used_slots_ >= capacity_slots_ || chunks_.empty() || !host_slab ||
      layer_id >= num_layers_ || expert_id >= experts_per_layer_) {
    return false;
  }
  const int32_t gid = make_gid(layer_id, expert_id);
  ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
  if (std::isfinite(score) && score >= 0.0f) cm.score = score;
  if (cm.slot >= 0) return true;

  const int32_t dst_slot = static_cast<int32_t>(used_slots_);
  void* dst_dev = slot_dev_ptr(dst_slot);
  GpuExpertView view{};
  if (!upload_expert_to_dev_ptr(host_slab, host_slot, dst_dev, dst_slot, stream, view,
                                (direct_h2d_layout_ && batch_swizzles) ? batch_swizzles : nullptr)) {
    return false;
  }
  ++used_slots_;
  slot_to_gid_[static_cast<size_t>(dst_slot)] = gid;
  slot_views_[static_cast<size_t>(dst_slot)] = view;
  cm.slot = dst_slot;
  ++total_promotions_;
  return true;
}

uint32_t GpuExpertCache::preload_hotness_profile(const std::string& path,
                                                 const SafetensorsLoader& loader,
                                                 void* stream) {
  if (path.empty() || capacity_slots_ == 0 || chunks_.empty() || !loader.expert_slab_base()) {
    return 0;
  }
  std::vector<HotnessEntry> valid;
  if (!read_hotness_profile_entries(path, valid)) return 0;
  for (const auto& e : valid) {
    meta_[static_cast<size_t>(make_gid(e.layer_id, e.expert_id))].score = e.score;
  }

  const uint8_t* host_slab = loader.expert_slab_base();
  uint32_t loaded = 0;
  std::vector<PendingSwizzle> batch_swizzles;
  batch_swizzles.reserve(capacity_slots_);
  for (const auto& e : valid) {
    if (used_slots_ >= capacity_slots_) break;
    const PackedExpertSlot* ps = loader.find_packed_expert(e.layer_id, e.expert_id);
    if (!ps) continue;
    if (preload_expert_from_host(e.layer_id, e.expert_id, e.score, host_slab, *ps, stream, &batch_swizzles)) {
      ++loaded;
    }
  }

  if (!batch_swizzles.empty()) {
    flush_swizzle_list(stream, batch_swizzles);
  }
  if (loaded > 0) {
    loom_cuda_stream_sync(stream);
  }
  return loaded;
}

uint32_t GpuExpertCache::resident_count_for_layer(uint32_t layer_id) const {
  if (layer_id >= num_layers_) return 0;
  uint32_t cnt = 0;
  const size_t base = static_cast<size_t>(layer_id) * experts_per_layer_;
  for (uint32_t e = 0; e < experts_per_layer_; ++e) {
    if (meta_[base + e].slot >= 0) ++cnt;
  }
  return cnt;
}

void GpuExpertCache::apply_topic_decay(float factor) {
  if (!std::isfinite(factor) || factor <= 0.0f || factor >= 1.0f) return;
  for (auto& m : meta_) m.score *= factor;
}

uint32_t GpuExpertCache::promote_core(const ExpertResolverFn& resolver,
                                      void* stream,
                                      bool is_prefill,
                                      uint32_t max_promote_steady,
                                      uint32_t max_promote_fill,
                                      bool defer_swizzle) {
  last_promoted_layer_mask_ = 0ULL;
  if (capacity_slots_ == 0 || chunks_.empty() || !resolver || step_missed_gids_.empty()) {
    maybe_decay_scores();
    return 0;
  }

  const double cur_hit = step_hit_rate();
  const uint64_t slot_b = std::max<uint64_t>(slot_bytes_, 1ULL);
  uint32_t decode_k = default_promote_steady_;
  if (!is_prefill && !custom_promote_steady_ && used_slots_ == capacity_slots_) {
    /* Draft-window-calibrated async steady promotion budget:
     * - Large MXFP4 experts (>=12 MiB/slot, e.g. DSV4.1 17.6 MiB): keep async copy_stream_ promotes
     *   strictly inside DSpark's ~3.0 ms draft window (126 / 90 / 72 / 54 MiB = 7 / 5 / 4 / 3 experts =
     *   1.2-2.9 ms on PCIe 5.0) so DSpark never stalls +8-10 ms on ev_promote_done_ and Layer 0 starts
     *   with copy_stream_ idle for Dual-Bus Split-L2!
     * - Compact NVFP4 experts (<12 MiB/slot, e.g. Hy4 3.8 MiB): preserve exact 432 / 180 / 144 / 108 MiB
     *   budgets (48 / 32 / 24 / 16 experts) tuned for DFly2! */
    const bool large_mxfp4 = (slot_b >= (12ULL << 20));
    const uint64_t cold_mb = large_mxfp4 ? 252ULL : 432ULL;
    const uint64_t lo_mb = large_mxfp4 ? 126ULL : 180ULL;
    const uint64_t mid_mb = large_mxfp4 ? 90ULL : 144ULL;
    const uint64_t hi_mb = large_mxfp4 ? 72ULL : 108ULL;
    const uint32_t cap_cold = std::clamp<uint32_t>(static_cast<uint32_t>((cold_mb << 20) / slot_b), 4u, 48u);
    const uint32_t cap_lo = std::clamp<uint32_t>(static_cast<uint32_t>((lo_mb << 20) / slot_b), 4u, 32u);
    const uint32_t cap_mid = std::clamp<uint32_t>(static_cast<uint32_t>((mid_mb << 20) / slot_b), 3u, 24u);
    const uint32_t cap_hi = std::clamp<uint32_t>(static_cast<uint32_t>((hi_mb << 20) / slot_b), 2u, 16u);
    if (cur_hit < 0.60) {
      decode_k = std::min<uint32_t>(default_promote_steady_, cap_cold);
    } else if (cur_hit < 0.72) {
      decode_k = std::min<uint32_t>(default_promote_steady_, cap_lo);
    } else if (cur_hit < 0.82) {
      decode_k = std::min<uint32_t>(default_promote_steady_, cap_mid);
    } else {
      decode_k = std::min<uint32_t>(default_promote_steady_, cap_hi);
    }
    /* When Zero-Copy Dual-Bus In-Place Promotion already upgraded hot backbone experts during the
     * step (0 extra PCIe bytes!), trim end-of-step async promote to a tiny tail budget (54 MiB = 3
     * MXFP4 experts = 1.2 ms; 72 MiB = 8 NVFP4 experts) so MTP misses promote with 0 draft stall! */
    if (step_dualbus_promotes_ > 0u) {
      const uint64_t tail_mb = large_mxfp4 ? 54ULL : 72ULL;
      const uint32_t cap_tail = std::clamp<uint32_t>(static_cast<uint32_t>((tail_mb << 20) / slot_b), 2u, 8u);
      decode_k = std::min<uint32_t>(decode_k, cap_tail);
    }
  }
  /* Byte-calibrate prefill eviction swap budget when L1 is already full so a 1-shot short prefill
   * never evicts 512 hot decode experts (9.2 GiB on MXFP4!) straight out of L1 into L3 NVMe! */
  const uint32_t prefill_swap_eff =
      custom_prefill_swap_
          ? default_prefill_swap_
          : std::min<uint32_t>(default_prefill_swap_,
                               std::clamp<uint32_t>(static_cast<uint32_t>((512ULL << 20) / slot_b), 8u, 512u));
  const uint32_t k_steady = (max_promote_steady > 0)
                                ? max_promote_steady
                                : (is_prefill ? prefill_swap_eff : decode_k);
  uint32_t k_fill = (max_promote_fill > 0)
                        ? max_promote_fill
                        : (is_prefill ? capacity_slots_ : default_promote_fill_);
  /* When Dual-Bus already filled empty L1 slots in-place during decode, cap tail fill so copy_stream_
   * finishes inside the draft window instead of queueing 256 DMAs (~1 GiB) that stall WDDM! */
  if (!is_prefill && step_dualbus_promotes_ > 0u) {
    const uint32_t fill_cap = std::clamp<uint32_t>(static_cast<uint32_t>((128ULL << 20) / slot_b), 8u, 32u);
    k_fill = std::min<uint32_t>(k_fill, fill_cap);
  }

  /* Pre-reserve ALL vectors that can grow across the entire promotion batch BEFORE ANY resolver pin,
   * slot eviction, or H2D DMA copy! If host allocation fails before DMA starts, skip the batch cleanly
   * with 0 mutated slots, 0 leaked pins, and all prior resident mappings + pending swizzles intact. */
  const size_t empty_slots =
      (used_slots_ < capacity_slots_) ? static_cast<size_t>(capacity_slots_ - used_slots_) : 0u;
  const size_t max_p1 = std::min<size_t>({empty_slots, static_cast<size_t>(k_fill), step_missed_gids_.size()});
  const size_t max_promotions = std::min<size_t>(
      step_missed_gids_.size(), std::max<size_t>(max_p1, static_cast<size_t>(k_steady)));
  try {
    if (max_promotions > 0u) {
      if (defer_swizzle && needs_swizzle() && direct_h2d_layout_) {
        pending_swizzles_.reserve(pending_swizzles_.size() + max_promotions);
      }
      if ((used_slots_ + max_p1) == capacity_slots_ && victim_scratch_.capacity() < capacity_slots_) {
        victim_scratch_.reserve(capacity_slots_);
      }
    }
  } catch (const std::bad_alloc&) {
    return 0u;
  }

  std::sort(step_missed_gids_.begin(), step_missed_gids_.end(), [&](int32_t a, int32_t b) {
    const ExpertMeta& ma = meta_[static_cast<size_t>(a)];
    const ExpertMeta& mb = meta_[static_cast<size_t>(b)];
    if (ma.score != mb.score) return ma.score > mb.score;
    if (ma.step_hits != mb.step_hits) return ma.step_hits > mb.step_hits;
    return a < b;
  });

  uint32_t promoted = 0;
  size_t cand_idx = 0;
  bool resolver_failed = false;

  /* Phase 1: Rapidly fill empty VRAM slots. */
  while (cand_idx < step_missed_gids_.size() && used_slots_ < capacity_slots_ && promoted < k_fill) {
    const int32_t gid = step_missed_gids_[cand_idx++];
    ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
    if (cm.slot >= 0) continue;
    const uint32_t lid = static_cast<uint32_t>(gid) / experts_per_layer_;
    const uint32_t eid = static_cast<uint32_t>(gid) % experts_per_layer_;
    const uint8_t* host_slab = nullptr;
    PackedExpertSlot ps{};
    bool resolved = false;
    try {
      resolved = resolver(lid, eid, host_slab, ps) && (host_slab != nullptr);
    } catch (...) {
      /* Stop cleanly without unwinding so already-submitted DMAs still record done_event & stay pinned! */
      resolver_failed = true;
      break;
    }
    if (!resolved) continue;

    const int32_t dst_slot = static_cast<int32_t>(used_slots_);
    void* dst_dev = slot_dev_ptr(dst_slot);
    if (!dst_dev || (needs_swizzle() && !d_promote_tmp_)) continue;
    GpuExpertView view{};
    if (!upload_expert_to_dev_ptr(host_slab, ps, dst_dev, dst_slot, stream, view,
                                  defer_swizzle ? &pending_swizzles_ : nullptr)) {
      std::fprintf(stderr, "[Loom][ExpertCache] WARNING: H2D promote skipped for L%u E%u (off=%llu)\n",
                   lid, eid, static_cast<unsigned long long>(ps.slab_offset));
      continue;
    }
    ++used_slots_;
    install_slot_meta(dst_slot, gid, view, /*mark_read=*/false);
    if (lid < 64u) last_promoted_layer_mask_ |= (1ULL << lid);
    ++promoted;
  }

  /* Phase 2: Global marginal-gain Recency-LFU replacement across ALL layers once cache is full. */
  if (!resolver_failed && used_slots_ == capacity_slots_ && cand_idx < step_missed_gids_.size() && promoted < k_steady) {
    const size_t want_evict = std::min<size_t>(k_steady - promoted, step_missed_gids_.size() - cand_idx);
    collect_cold_victims(victim_scratch_, /*skip_prev_read_step=*/false, /*skip_curr_last_step=*/true, want_evict);
    for (size_t v = 0; v < victim_scratch_.size() && cand_idx < step_missed_gids_.size(); ++v) {
      const int32_t gid = step_missed_gids_[cand_idx++];
      ExpertMeta& cm = meta_[static_cast<size_t>(gid)];
      if (cm.slot >= 0) continue;
      const VictimEntry& vic = victim_scratch_[v];
      if (cm.score <= vic.score + hysteresis_margin_) break;

      const uint32_t lid = static_cast<uint32_t>(gid) / experts_per_layer_;
      const uint32_t eid = static_cast<uint32_t>(gid) % experts_per_layer_;
      const uint8_t* host_slab = nullptr;
      PackedExpertSlot ps{};
      bool resolved = false;
      try {
        resolved = resolver(lid, eid, host_slab, ps) && (host_slab != nullptr);
      } catch (...) {
        break;
      }
      if (!resolved) continue;

      const int32_t dst_slot = vic.slot;
      void* dst_dev = slot_dev_ptr(dst_slot);
      if (!dst_dev || (needs_swizzle() && !d_promote_tmp_)) continue;
      /* Revoke old resident mapping atomically with slot claim BEFORE H2D DMA overwrites dst_dev!
       * Because pending_swizzles_ was pre-reserved above, upload + push_back + install cannot throw bad_alloc. */
      evict_slot_meta(dst_slot);
      GpuExpertView view{};
      if (!upload_expert_to_dev_ptr(host_slab, ps, dst_dev, dst_slot, stream, view,
                                    defer_swizzle ? &pending_swizzles_ : nullptr)) {
        std::fprintf(stderr, "[Loom][ExpertCache] WARNING: H2D evict-promote failed for L%u E%u (off=%llu); slot unmapped\n",
                     lid, eid, static_cast<unsigned long long>(ps.slab_offset));
        continue;
      }
      install_slot_meta(dst_slot, gid, view, /*mark_read=*/false);
      if (lid < 64u) last_promoted_layer_mask_ |= (1ULL << lid);
      ++promoted;
    }
  }

  for (int32_t gid : step_missed_gids_) {
    meta_[static_cast<size_t>(gid)].in_miss_list = false;
    meta_[static_cast<size_t>(gid)].step_hits = 0;
  }
  step_missed_gids_.clear();

  /* Post-prefill gentle score discount (0.45x): prefill-loaded experts remain resident in L1 for free
   * hits when reused by decode, while prompt-only experts drop below hysteresis so active decode experts
   * (score >= 1.0) immediately evict them on step 1 instead of stalling behind 0.95 + 0.05 hysteresis! */
  const float dec = is_prefill
                        ? 0.45f
                        : (custom_decay_
                               ? decay_factor_
                               : ((cur_hit < 0.70) ? 0.88f
                                  : ((cur_hit < 0.80) ? 0.91f
                                  : ((cur_hit < 0.86) ? 0.94f : decay_factor_))));
  maybe_decay_scores(dec);
  return promoted;
}

void GpuExpertCache::maybe_decay_scores(float override_factor) {
  if (decay_interval_ > 0 && current_step_ > 0 && (current_step_ % decay_interval_) == 0) {
    const float f = (override_factor > 0.0f) ? override_factor : decay_factor_;
    const size_t limit_gids =
        (decay_skip_layer_begin_ < num_layers_)
            ? static_cast<size_t>(decay_skip_layer_begin_) * static_cast<size_t>(experts_per_layer_)
            : meta_.size();
    const size_t n = std::min(limit_gids, meta_.size());
    for (size_t i = 0; i < n; ++i) meta_[i].score *= f;
  }
}

void GpuExpertCache::notify_installed(int32_t gid) const {
  if (!on_l1_install_ || gid < 0 || experts_per_layer_ == 0) return;
  const uint32_t lid = static_cast<uint32_t>(gid) / experts_per_layer_;
  const uint32_t eid = static_cast<uint32_t>(gid) % experts_per_layer_;
  try {
    on_l1_install_(lid, eid);
  } catch (...) {
  }
}

void GpuExpertCache::notify_evicted(int32_t gid, float old_score) const {
  if (!on_l1_evict_ || gid < 0 || experts_per_layer_ == 0) return;
  const uint32_t lid = static_cast<uint32_t>(gid) / experts_per_layer_;
  const uint32_t eid = static_cast<uint32_t>(gid) % experts_per_layer_;
  try {
    on_l1_evict_(lid, eid, old_score);
  } catch (...) {
  }
}

}  // namespace loom::blocks
