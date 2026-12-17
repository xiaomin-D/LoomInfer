#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace loom {

namespace {

constexpr uint32_t kDsv41PrefixStageBlocks = 64u;

inline bool d2h_window_rings(void* stream, const std::vector<DevBuf>& rings, uint32_t n_layers,
                             size_t ring_bytes, std::vector<uint8_t>& stage) {
  stage.resize(static_cast<size_t>(n_layers) * ring_bytes);
  for (uint32_t l = 0; l < n_layers; ++l) {
    if (loom_cuda_memcpy_d2h(stream, stage.data() + static_cast<size_t>(l) * ring_bytes,
                             rings[l].ptr, ring_bytes) != 0) {
      return false;
    }
  }
  return true;
}

inline bool h2d_window_ring_blk(void* stream, const std::vector<uint8_t>& payload, uint32_t n_layers,
                                int32_t r0, int32_t part1, int32_t part2, size_t row_bytes,
                                size_t blk_bytes, const std::vector<DevBuf>& dst_rings) {
  for (uint32_t l = 0; l < n_layers; ++l) {
    const uint8_t* src = payload.data() + static_cast<size_t>(l) * blk_bytes;
    auto* dst = static_cast<uint8_t*>(dst_rings[l].ptr);
    if (loom_cuda_memcpy_h2d(stream, dst + static_cast<size_t>(r0) * row_bytes,
                             src, static_cast<size_t>(part1) * row_bytes) != 0) {
      return false;
    }
    if (part2 > 0 && loom_cuda_memcpy_h2d(stream, dst, src + static_cast<size_t>(part1) * row_bytes,
                                          static_cast<size_t>(part2) * row_bytes) != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

void Dsv41FlashModel::evict_prefix_blocks_to_fit(size_t need_bytes) {
  if (prefix_cache_budget_bytes_ == 0 || need_bytes > prefix_cache_budget_bytes_) return;
  while (prefix_cache_used_bytes_ + need_bytes > prefix_cache_budget_bytes_ && !prefix_blocks_.empty()) {
    uint64_t vic_hash = 0;
    uint64_t best_tick = UINT64_MAX;
    bool found = false;
    for (const auto& kv : prefix_blocks_) {
      if (kv.second.children_count == 0u && kv.second.last_access_tick < best_tick) {
        best_tick = kv.second.last_access_tick;
        vic_hash = kv.first;
        found = true;
      }
    }
    if (!found) break;
    auto it = prefix_blocks_.find(vic_hash);
    if (it == prefix_blocks_.end()) break;
    const uint64_t ph = it->second.parent_hash;
    const size_t mb = it->second.mem_bytes();
    prefix_cache_used_bytes_ = (prefix_cache_used_bytes_ >= mb) ? (prefix_cache_used_bytes_ - mb) : 0ULL;
    prefix_blocks_.erase(it);
    if (ph != 0ULL) {
      auto pit = prefix_blocks_.find(ph);
      if (pit != prefix_blocks_.end() && pit->second.children_count > 0u) {
        --pit->second.children_count;
      }
    }
  }
}

void Dsv41FlashModel::publish_seq_prefix_blocks(Dsv41SequenceState& seq) {
  (void)memory::publish_prefix_best_effort(seq.corrupt, /*suppressed=*/false, [&]() {
  if (prefix_cache_budget_bytes_ == 0 || seq.seq_len < static_cast<int32_t>(kPrefixBlockTokens)) return;
  if (static_cast<int32_t>(seq.token_history.size()) < seq.seq_len) return;
  const uint32_t total_full_blocks = static_cast<uint32_t>(seq.seq_len) / kPrefixBlockTokens;
  if (total_full_blocks == 0u) return;

  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t ID = static_cast<int32_t>(cfg_.index_head_dim);
  const int32_t win_live_start = std::max<int32_t>(0, seq.seq_len - W);
  const uint32_t win_start_blk =
      static_cast<uint32_t>((win_live_start + static_cast<int32_t>(kPrefixBlockTokens) - 1) /
                            static_cast<int32_t>(kPrefixBlockTokens));
  const uint32_t start_blk = std::min<uint32_t>(seq.cached_prefix_blocks, win_start_blk);
  if (start_blk >= total_full_blocks) return;

  const size_t win_row_bytes = loom_dsv41_mxfp8_kv_row_bytes(HD);
  const size_t ckv_row_bytes = loom_dsv41_nvfp4_kv_row_bytes(HD);
  const size_t ik_row_bytes = loom_dsv41_mxfp4_kv_row_bytes(ID);

  /* Verify all ratios divide kPrefixBlockTokens (16 is divisible by 1 and 2 -> 0 partial compressor state!). */
  size_t comp_blk_bytes = 0;
  for (const auto& ks : seq.kv_sources) {
    const uint32_t ratio = std::max<uint32_t>(ks.compress_ratio, 1u);
    if ((kPrefixBlockTokens % ratio) != 0u) return;
    const uint32_t slots_per_blk = kPrefixBlockTokens / ratio;
    comp_blk_bytes += static_cast<size_t>(slots_per_blk) * (ckv_row_bytes + ik_row_bytes);
  }
  const size_t layer_win_blk_bytes = static_cast<size_t>(kPrefixBlockTokens) * win_row_bytes;
  const size_t full_win_blk_bytes = static_cast<size_t>(active_num_layers_) * layer_win_blk_bytes;
  const size_t full_mtp_win_blk_bytes = static_cast<size_t>(active_mtp_layers_) * layer_win_blk_bytes;
  const int32_t mtp_seeded_end =
      (active_mtp_layers_ > 0u && seq.mtp_window_kv.size() == active_mtp_layers_)
          ? ((seq.dspark_ready && seq.dspark_main_pos == seq.seq_len - 1) ? (seq.seq_len - 1) : seq.seq_len)
          : 0;

  const auto hashes = blocks::KvPrefixCache::compute_block_hashes(
      seq.token_history.data(), static_cast<size_t>(total_full_blocks) * kPrefixBlockTokens);
  if (hashes.size() < total_full_blocks) return;

  if (compute_stream_ && loom_cuda_stream_sync(compute_stream_) != 0) return;

  /* Publish in bounded chunks of <= 64 blocks to keep temporary host staging small even at 1M context! */
  const size_t n_ks = seq.kv_sources.size();
  std::vector<std::vector<uint8_t>> stage_ckv(n_ks);
  std::vector<std::vector<uint8_t>> stage_ik(n_ks);
  std::vector<uint8_t> stage_win;
  std::vector<uint8_t> stage_mtp_win;

  uint32_t b_cur = start_blk;
  while (b_cur < total_full_blocks) {
    const uint32_t b_cnt = std::min<uint32_t>(kDsv41PrefixStageBlocks, total_full_blocks - b_cur);
    const uint32_t b_end = b_cur + b_cnt;

    /* Check if any block in [b_cur .. b_end) needs inserting or upgrading with window_kv / mtp_window_kv. */
    bool need_comp_d2h = false;
    bool need_win_d2h = false;
    bool need_mtp_win_d2h = false;
    for (uint32_t b = b_cur; b < b_end; ++b) {
      const bool win_live = (static_cast<int32_t>(b * kPrefixBlockTokens) >= win_live_start);
      const bool mtp_live =
          win_live && (full_mtp_win_blk_bytes > 0u) &&
          (static_cast<int32_t>((b + 1u) * kPrefixBlockTokens) <= mtp_seeded_end);
      auto it = prefix_blocks_.find(hashes[b]);
      if (it == prefix_blocks_.end()) {
        need_comp_d2h = true;
        if (win_live) need_win_d2h = true;
        if (mtp_live) need_mtp_win_d2h = true;
      } else {
        if (win_live && !it->second.has_window_kv) need_win_d2h = true;
        if (mtp_live && !it->second.has_mtp_window_kv) need_mtp_win_d2h = true;
      }
    }
    if (!need_comp_d2h && !need_win_d2h && !need_mtp_win_d2h) {
      b_cur = b_end;
      continue;
    }

    if (need_comp_d2h) {
      for (size_t ki = 0; ki < n_ks; ++ki) {
        const auto& ks = seq.kv_sources[ki];
        const uint32_t ratio = std::max<uint32_t>(ks.compress_ratio, 1u);
        const size_t spb = static_cast<size_t>(kPrefixBlockTokens / ratio);
        const size_t slot0 = static_cast<size_t>(b_cur) * spb;
        const size_t nslots = static_cast<size_t>(b_cnt) * spb;
        const size_t ckv_b = nslots * ckv_row_bytes;
        const size_t ik_b = nslots * ik_row_bytes;
        stage_ckv[ki].resize(ckv_b);
        stage_ik[ki].resize(ik_b);
        if (loom_cuda_memcpy_d2h(compute_stream_, stage_ckv[ki].data(),
                                 static_cast<const uint8_t*>(ks.compress_kv.ptr) + slot0 * ckv_row_bytes,
                                 ckv_b) != 0 ||
            loom_cuda_memcpy_d2h(compute_stream_, stage_ik[ki].data(),
                                 static_cast<const uint8_t*>(ks.index_k.ptr) + slot0 * ik_row_bytes,
                                 ik_b) != 0) {
          (void)loom_cuda_stream_sync(compute_stream_);
          return;
        }
      }
    }

    const size_t ring_bytes = static_cast<size_t>(W) * win_row_bytes;
    if ((need_win_d2h && !d2h_window_rings(compute_stream_, seq.window_kv, active_num_layers_, ring_bytes, stage_win)) ||
        (need_mtp_win_d2h && !d2h_window_rings(compute_stream_, seq.mtp_window_kv, active_mtp_layers_, ring_bytes, stage_mtp_win))) {
      (void)loom_cuda_stream_sync(compute_stream_);
      return;
    }

    if (loom_cuda_stream_sync(compute_stream_) != 0) return;

    const size_t row_bytes = win_row_bytes;
    auto fill_win_payload_layers = [&](uint32_t b, const std::vector<uint8_t>& src_stage, uint32_t n_layers,
                                       std::vector<uint8_t>& dst) {
      dst.resize(static_cast<size_t>(n_layers) * layer_win_blk_bytes);
      const int32_t tok0 = static_cast<int32_t>(b * kPrefixBlockTokens);
      const int32_t r0 = tok0 % W;
      const int32_t part1 = std::min<int32_t>(static_cast<int32_t>(kPrefixBlockTokens), W - r0);
      const int32_t part2 = static_cast<int32_t>(kPrefixBlockTokens) - part1;
      for (uint32_t l = 0; l < n_layers; ++l) {
        const uint8_t* lring = src_stage.data() + static_cast<size_t>(l) * ring_bytes;
        uint8_t* ldst = dst.data() + static_cast<size_t>(l) * layer_win_blk_bytes;
        std::memcpy(ldst, lring + static_cast<size_t>(r0) * row_bytes, static_cast<size_t>(part1) * row_bytes);
        if (part2 > 0) {
          std::memcpy(ldst + static_cast<size_t>(part1) * row_bytes, lring, static_cast<size_t>(part2) * row_bytes);
        }
      }
    };

    for (uint32_t b = b_cur; b < b_end; ++b) {
      const uint64_t h = hashes[b];
      const uint64_t ph = (b == 0u) ? 0ULL : hashes[b - 1u];
      const bool win_live = (static_cast<int32_t>(b * kPrefixBlockTokens) >= win_live_start);
      const bool mtp_live =
          win_live && (full_mtp_win_blk_bytes > 0u) &&
          (static_cast<int32_t>((b + 1u) * kPrefixBlockTokens) <= mtp_seeded_end);
      auto it = prefix_blocks_.find(h);
      if (it != prefix_blocks_.end()) {
        it->second.last_access_tick = ++prefix_access_tick_;
        if (win_live && !it->second.has_window_kv) {
          if (full_win_blk_bytes <= prefix_cache_budget_bytes_) {
            evict_prefix_blocks_to_fit(full_win_blk_bytes);
            it = prefix_blocks_.find(h);
            if (it != prefix_blocks_.end() &&
                prefix_cache_used_bytes_ + full_win_blk_bytes <= prefix_cache_budget_bytes_) {
              fill_win_payload_layers(b, stage_win, active_num_layers_, it->second.win_kv_payload);
              it->second.has_window_kv = true;
              prefix_cache_used_bytes_ += full_win_blk_bytes;
            }
          }
        }
        if (mtp_live && it != prefix_blocks_.end() && !it->second.has_mtp_window_kv) {
          if (full_mtp_win_blk_bytes <= prefix_cache_budget_bytes_) {
            evict_prefix_blocks_to_fit(full_mtp_win_blk_bytes);
            it = prefix_blocks_.find(h);
            if (it != prefix_blocks_.end() &&
                prefix_cache_used_bytes_ + full_mtp_win_blk_bytes <= prefix_cache_budget_bytes_) {
              fill_win_payload_layers(b, stage_mtp_win, active_mtp_layers_, it->second.mtp_win_kv_payload);
              it->second.has_mtp_window_kv = true;
              prefix_cache_used_bytes_ += full_mtp_win_blk_bytes;
            }
          }
        }
        continue;
      }

      if (ph != 0ULL && prefix_blocks_.find(ph) == prefix_blocks_.end()) {
        /* Parent was evicted under tight budget: keep radix tree strictly rooted. */
        continue;
      }
      const size_t new_bytes = sizeof(Dsv41PrefixBlock) + comp_blk_bytes +
                               (win_live ? full_win_blk_bytes : 0ULL) +
                               (mtp_live ? full_mtp_win_blk_bytes : 0ULL);
      if (new_bytes > prefix_cache_budget_bytes_) continue;

      /* Protect ancestor chain from eviction by touching parent before evicting leaves. */
      if (ph != 0ULL) {
        auto pit = prefix_blocks_.find(ph);
        if (pit != prefix_blocks_.end()) pit->second.last_access_tick = ++prefix_access_tick_;
      }
      evict_prefix_blocks_to_fit(new_bytes);
      if (prefix_cache_used_bytes_ + new_bytes > prefix_cache_budget_bytes_) continue;
      if (ph != 0ULL && prefix_blocks_.find(ph) == prefix_blocks_.end()) continue;

      Dsv41PrefixBlock blk{};
      blk.hash = h;
      blk.parent_hash = ph;
      blk.depth = b;
      blk.children_count = 0u;
      blk.last_access_tick = ++prefix_access_tick_;
      std::memcpy(blk.tokens, seq.token_history.data() + static_cast<size_t>(b) * kPrefixBlockTokens,
                  sizeof(blk.tokens));
      blk.comp_kv_payload.resize(comp_blk_bytes);
      size_t off = 0;
      const uint32_t rel_b = b - b_cur;
      for (size_t ki = 0; ki < n_ks; ++ki) {
        const auto& ks = seq.kv_sources[ki];
        const uint32_t ratio = std::max<uint32_t>(ks.compress_ratio, 1u);
        const size_t spb = static_cast<size_t>(kPrefixBlockTokens / ratio);
        const size_t ckv_one = spb * ckv_row_bytes;
        const size_t ik_one = spb * ik_row_bytes;
        std::memcpy(blk.comp_kv_payload.data() + off, stage_ckv[ki].data() + static_cast<size_t>(rel_b) * ckv_one,
                    ckv_one);
        off += ckv_one;
        std::memcpy(blk.comp_kv_payload.data() + off, stage_ik[ki].data() + static_cast<size_t>(rel_b) * ik_one,
                    ik_one);
        off += ik_one;
      }
      if (win_live) {
        fill_win_payload_layers(b, stage_win, active_num_layers_, blk.win_kv_payload);
        blk.has_window_kv = true;
      }
      if (mtp_live) {
        fill_win_payload_layers(b, stage_mtp_win, active_mtp_layers_, blk.mtp_win_kv_payload);
        blk.has_mtp_window_kv = true;
      }
      if (ph != 0ULL) {
        ++prefix_blocks_[ph].children_count;
      }
      prefix_cache_used_bytes_ += blk.mem_bytes();
      prefix_blocks_.emplace(h, std::move(blk));
    }

    b_cur = b_end;
  }
  seq.cached_prefix_blocks = total_full_blocks;
  });
}

LoomStatus Dsv41FlashModel::create_sequence(uint64_t seq_id,
                                            const uint64_t* prefix_block_hashes,
                                            uint32_t num_prefix_blocks,
                                            uint32_t* out_matched_prefix_tokens) {
  if (out_matched_prefix_tokens) *out_matched_prefix_tokens = 0;
  if (!loaded_) return LOOM_ERR_INVALID_ARG;
  if (seqs_.find(seq_id) != seqs_.end()) return LOOM_ERR_INVALID_ARG;

  auto st_ptr = std::make_unique<Dsv41SequenceState>();
  st_ptr->seq_id = seq_id;
  st_ptr->rng_seed = sampling::make_seq_seed(seq_id);
  LoomStatus st = init_sequence_kv(*st_ptr);
  if (st != LOOM_OK) return st;

  /* Cross-Session Radix Prefix Cache Lookup & 0-ULP Exact Restore! */
  if (prefix_cache_budget_bytes_ > 0 && prefix_block_hashes && num_prefix_blocks > 0) {
    std::vector<Dsv41PrefixBlock*> matched;
    matched.reserve(num_prefix_blocks);
    uint64_t prev = 0ULL;
    for (uint32_t b = 0; b < num_prefix_blocks; ++b) {
      auto it = prefix_blocks_.find(prefix_block_hashes[b]);
      if (it == prefix_blocks_.end() || it->second.parent_hash != prev || it->second.depth != b) {
        break;
      }
      matched.push_back(&it->second);
      prev = prefix_block_hashes[b];
    }

    const uint32_t win_blks =
        std::max<uint32_t>(1u, (cfg_.sliding_window + kPrefixBlockTokens - 1u) / kPrefixBlockTokens);
    uint32_t usable = static_cast<uint32_t>(matched.size());
    while (usable > 0u) {
      const uint32_t tail_beg = (usable > win_blks) ? (usable - win_blks) : 0u;
      bool tail_ok = true;
      for (uint32_t b = tail_beg; b < usable; ++b) {
        if (!matched[b]->has_window_kv) {
          tail_ok = false;
          break;
        }
      }
      if (tail_ok) break;
      --usable;
    }

    if (usable == 0u) {
      ++prefix_cache_misses_;
    } else {
      const int32_t matched_tokens = static_cast<int32_t>(usable * kPrefixBlockTokens);
      if (matched_tokens <= max_seq_len_ &&
          ensure_rope_tables(matched_tokens) == LOOM_OK &&
          ensure_seq_kv(*st_ptr, matched_tokens) == LOOM_OK) {
        const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
        const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
        const int32_t ID = static_cast<int32_t>(cfg_.index_head_dim);
        const size_t n_ks = st_ptr->kv_sources.size();
        const size_t row_bytes = loom_dsv41_mxfp8_kv_row_bytes(HD);
        const size_t ckv_row_bytes = loom_dsv41_nvfp4_kv_row_bytes(HD);
        const size_t ik_row_bytes = loom_dsv41_mxfp4_kv_row_bytes(ID);
        const size_t layer_win_blk_bytes = static_cast<size_t>(kPrefixBlockTokens) * row_bytes;

        st_ptr->token_history.reserve(static_cast<size_t>(matched_tokens));
        for (uint32_t b = 0; b < usable; ++b) {
          matched[b]->last_access_tick = ++prefix_access_tick_;
          st_ptr->token_history.insert(st_ptr->token_history.end(),
                                       matched[b]->tokens, matched[b]->tokens + kPrefixBlockTokens);
        }

        /* 1. Restore compressed KV & indexer K in bounded 64-block chunks (<= 1 MiB host staging!). */
        bool restore_ok = true;
        std::vector<std::vector<uint8_t>> stage_ckv(n_ks);
        std::vector<std::vector<uint8_t>> stage_ik(n_ks);
        for (uint32_t b0 = 0; b0 < usable && restore_ok; b0 += kDsv41PrefixStageBlocks) {
          const uint32_t cnt = std::min<uint32_t>(kDsv41PrefixStageBlocks, usable - b0);
          for (size_t ki = 0; ki < n_ks; ++ki) {
            const uint32_t ratio = std::max<uint32_t>(st_ptr->kv_sources[ki].compress_ratio, 1u);
            const size_t spb = static_cast<size_t>(kPrefixBlockTokens / ratio);
            stage_ckv[ki].resize(static_cast<size_t>(cnt) * spb * ckv_row_bytes);
            stage_ik[ki].resize(static_cast<size_t>(cnt) * spb * ik_row_bytes);
          }
          for (uint32_t j = 0; j < cnt; ++j) {
            const auto& blk = *matched[b0 + j];
            size_t off = 0;
            for (size_t ki = 0; ki < n_ks; ++ki) {
              const uint32_t ratio = std::max<uint32_t>(st_ptr->kv_sources[ki].compress_ratio, 1u);
              const size_t spb = static_cast<size_t>(kPrefixBlockTokens / ratio);
              const size_t ckv_one = spb * ckv_row_bytes;
              const size_t ik_one = spb * ik_row_bytes;
              std::memcpy(stage_ckv[ki].data() + static_cast<size_t>(j) * ckv_one,
                          blk.comp_kv_payload.data() + off, ckv_one);
              off += ckv_one;
              std::memcpy(stage_ik[ki].data() + static_cast<size_t>(j) * ik_one,
                          blk.comp_kv_payload.data() + off, ik_one);
              off += ik_one;
            }
          }
          for (size_t ki = 0; ki < n_ks && restore_ok; ++ki) {
            auto& ks = st_ptr->kv_sources[ki];
            const uint32_t ratio = std::max<uint32_t>(ks.compress_ratio, 1u);
            const size_t spb = static_cast<size_t>(kPrefixBlockTokens / ratio);
            const size_t slot0 = static_cast<size_t>(b0) * spb;
            if (loom_cuda_memcpy_h2d(compute_stream_,
                                     static_cast<uint8_t*>(ks.compress_kv.ptr) + slot0 * ckv_row_bytes,
                                     stage_ckv[ki].data(), stage_ckv[ki].size()) != 0 ||
                loom_cuda_memcpy_h2d(compute_stream_,
                                     static_cast<uint8_t*>(ks.index_k.ptr) + slot0 * ik_row_bytes,
                                     stage_ik[ki].data(), stage_ik[ki].size()) != 0) {
              restore_ok = false;
            }
          }
          if (restore_ok && loom_cuda_stream_sync(compute_stream_) != 0) restore_ok = false;
        }

        /* 2. Restore active sliding-window ring tail (last min(usable, 8) blocks = up to 128 tokens). */
        const uint32_t tail_beg = (usable > win_blks) ? (usable - win_blks) : 0u;
        for (uint32_t b = tail_beg; b < usable && restore_ok; ++b) {
          const auto& blk = *matched[b];
          const int32_t tok0 = static_cast<int32_t>(b * kPrefixBlockTokens);
          const int32_t r0 = tok0 % W;
          const int32_t part1 = std::min<int32_t>(static_cast<int32_t>(kPrefixBlockTokens), W - r0);
          const int32_t part2 = static_cast<int32_t>(kPrefixBlockTokens) - part1;
          if (!h2d_window_ring_blk(compute_stream_, blk.win_kv_payload, active_num_layers_,
                                   r0, part1, part2, row_bytes, layer_win_blk_bytes, st_ptr->window_kv)) {
            restore_ok = false;
          }
          if (restore_ok && blk.has_mtp_window_kv && active_mtp_layers_ > 0u &&
              st_ptr->mtp_window_kv.size() == active_mtp_layers_ &&
              blk.mtp_win_kv_payload.size() == static_cast<size_t>(active_mtp_layers_) * layer_win_blk_bytes &&
              !h2d_window_ring_blk(compute_stream_, blk.mtp_win_kv_payload, active_mtp_layers_,
                                   r0, part1, part2, row_bytes, layer_win_blk_bytes, st_ptr->mtp_window_kv)) {
            restore_ok = false;
          }
        }
        if (restore_ok && loom_cuda_stream_sync(compute_stream_) != 0) restore_ok = false;

        if (restore_ok) {
          for (auto& ks : st_ptr->kv_sources) {
            const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
            ks.valid_slots = matched_tokens / ratio;
          }
          st_ptr->seq_len = matched_tokens;
          st_ptr->cached_prefix_blocks = usable;
          st_ptr->dspark_ready = false;
          ++prefix_cache_hits_;
          prefix_cache_tokens_saved_ += static_cast<uint64_t>(matched_tokens);
          if (out_matched_prefix_tokens) *out_matched_prefix_tokens = static_cast<uint32_t>(matched_tokens);
        } else {
          st_ptr->token_history.clear();
          st_ptr->seq_len = 0;
          ++prefix_cache_misses_;
        }
      } else {
        ++prefix_cache_misses_;
      }
    }
  }

  seqs_[seq_id] = std::move(st_ptr);
  return LOOM_OK;
}

void Dsv41FlashModel::release_sequence(uint64_t seq_id, bool keep_as_prefix) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return;
  bool sync_ok = true;
  if (compute_stream_ && loom_cuda_stream_sync(compute_stream_) != 0) sync_ok = false;
  if (keep_as_prefix && sync_ok && it->second && !it->second->corrupt) {
    publish_seq_prefix_blocks(*it->second);
  }
  auto free_vec = [&](std::vector<DevBuf>& vec) {
    for (auto& b : vec) b.reset();
    vec.clear();
  };
  invalidate_seq_graphs(*it->second);
  free_vec(it->second->window_kv);
  free_vec(it->second->mtp_window_kv);
  free_vec(it->second->verify_staged_win_kv);
  free_vec(it->second->verify_staged_comp_kv);
  free_vec(it->second->verify_staged_comp_gate);
  free_vec(it->second->verify_tmp_comp_state_kv);
  free_vec(it->second->verify_tmp_comp_state_sc);
  for (auto& ks : it->second->kv_sources) {
    ks.compress_kv.reset();
    ks.index_k.reset();
    ks.comp_state_kv.reset();
    ks.comp_state_sc.reset();
  }
  it->second->dspark_last_main_hidden.reset();
  seqs_.erase(it);
  if (seqs_.empty()) {
    if (hotset_.enabled() && hotset_.dirty() && hotset_.tokens_since_save() >= 16u) {
      (void)hotset_.save();
    }
    if (expert_cache_.capacity_slots() > 0) {
      drain_pending_dualbus_dma();
      drain_pending_la();
      drain_pending_promote();
      const uint32_t max_exp =
          (active_num_layers_ + active_mtp_layers_) * cfg_.n_routed_experts;
      shuttle_.reclaim_idle_l1_to_experts(expert_cache_, vram_used_bytes_, max_exp);
    }
  }
}

}  // namespace loom
