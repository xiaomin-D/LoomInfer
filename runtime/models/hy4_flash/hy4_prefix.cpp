#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>

namespace loom {

LoomStatus Hy4FlashModel::create_sequence(uint64_t seq_id,
                           const uint64_t* prefix_block_hashes,
                           uint32_t num_prefix_blocks,
                           uint32_t* out_matched_prefix_tokens) {
  if (!out_matched_prefix_tokens) return LOOM_ERR_INVALID_ARG;
  *out_matched_prefix_tokens = 0;
  if (seqs_.find(seq_id) != seqs_.end()) return LOOM_ERR_INVALID_ARG;
  if (dummy_weights_) {
    SeqState& seq = seqs_[seq_id];
    seq.token_history.clear();
    seq.kv_len = 0;
    seq.cached_prefix_blocks = 0;
    seq.corrupt = false;
    if (prefix_block_hashes && num_prefix_blocks > 0) {
      uint32_t matched_blks = 0;
      uint64_t prev = 0;
      for (uint32_t b = 0; b < num_prefix_blocks; ++b) {
        auto it = dummy_prefix_cache_.find(prefix_block_hashes[b]);
        if (it == dummy_prefix_cache_.end() || it->second.first != prev || it->second.second != b) break;
        ++matched_blks;
        prev = prefix_block_hashes[b];
      }
      if (matched_blks > 0) {
        ++dummy_prefix_hits_;
        const uint32_t mtok = matched_blks * blocks::KvPrefixCache::kBlockTokens;
        dummy_prefix_tokens_saved_ += mtok;
        seq.kv_len = static_cast<int32_t>(mtok);
        seq.token_history.assign(mtok, 0);
        seq.cached_prefix_blocks = matched_blks;
        *out_matched_prefix_tokens = mtok;
      } else {
        ++dummy_prefix_misses_;
      }
    }
    return LOOM_OK;
  }

  drain_pending_promote();
  SeqState& seq = seqs_[seq_id];
  struct EraseSeqOnFail {
    std::unordered_map<uint64_t, SeqState>& map;
    uint64_t id;
    bool armed = true;
    ~EraseSeqOnFail() {
      if (armed) map.erase(id);
    }
  } erase_guard{seqs_, seq_id, true};
  adopt_recycled_swa_ring(seq);
  seq.rng_seed = 0ULL;
  seq.token_history.clear();
  seq.kv_len = 0;
  seq.has_last_target_hidden = false;
  seq.dfly_hist_topk_valid = false;
  seq.dyn_draft_k = 0;
  seq.last_req_k = 0;
  seq.ema_accept_len = 0.0f;
  seq.cached_prefix_blocks = 0;
  seq.swa_valid_from_block = 0;
  seq.corrupt = false;
  for (auto& hp : seq.hisparse) {
    if (hp.initialized()) hp.reset_sequence_state(compute_stream_);
  }

  if (!prefix_cache_.initialized() || !prefix_block_hashes || num_prefix_blocks == 0) {
    erase_guard.armed = false;
    return LOOM_OK;
  }

  const auto matched = prefix_cache_.match_prefix(prefix_block_hashes, num_prefix_blocks);
  if (matched.empty()) {
    erase_guard.armed = false;
    return LOOM_OK;
  }

  const int32_t blk_toks = static_cast<int32_t>(blocks::KvPrefixCache::kBlockTokens);
  const int32_t n_blks = static_cast<int32_t>(matched.size());
  const int32_t matched_tokens = n_blks * blk_toks;
  LoomStatus st = ensure_seq_kv(seq, matched_tokens + blk_toks);
  if (st != LOOM_OK) {
    /* Gracefully fall back to cold prefill if VRAM headroom is tight. */
    erase_guard.armed = false;
    return LOOM_OK;
  }

  const auto& lay = prefix_cache_.layout();
  /* 1. Restore exact token history for Engram N-gram lookback. */
  seq.token_history.reserve(static_cast<size_t>(matched_tokens));
  for (const auto* blk : matched) {
    seq.token_history.insert(seq.token_history.end(), blk->tokens, blk->tokens + blk_toks);
  }

  /* 2. Restore ONLY the active sliding window tail [max(0, L - window) .. L) for all 30 SWA layers
   * with ONE single stream sync across all 30 layers (<1.0 ms over PCIe 5.0!). */
  const int32_t swa_win = (cfg_.sliding_window > 0) ? cfg_.sliding_window : matched_tokens;
  const int32_t swa_start_tok = std::max(0, matched_tokens - swa_win);
  const int32_t swa_start_blk = swa_start_tok / blk_toks;
  const int32_t swa_copy_blks = n_blks - swa_start_blk;
  const size_t n_swa = swa_layer_ids_.size();
  const size_t dst_tok0 = static_cast<size_t>(swa_start_blk) * static_cast<size_t>(blk_toks);

  if (use_lowbit_kv_) {
    const size_t row_b = lay.swa_row_bytes;
    const size_t swa_tot = static_cast<size_t>(swa_copy_blks) * lay.swa_kvc_blk_bytes;
    const int32_t copy_toks = swa_copy_blks * blk_toks;
    std::vector<uint8_t> swa_stage(n_swa * swa_tot);
    const int32_t rcap = seq.swa_ring_cap;
    for (uint32_t si = 0; si < n_swa; ++si) {
      const uint32_t l = swa_layer_ids_[si];
      uint8_t* layer_buf = swa_stage.data() + static_cast<size_t>(si) * swa_tot;
      for (int32_t j = 0; j < swa_copy_blks; ++j) {
        const auto* blk = matched[static_cast<size_t>(swa_start_blk + j)];
        std::memcpy(layer_buf + static_cast<size_t>(j) * lay.swa_kvc_blk_bytes,
                    lay.swa_mxfp8_ptr(*blk, si), lay.swa_kvc_blk_bytes);
      }
      if (rcap > 0) {
        const int32_t slot0 = static_cast<int32_t>(dst_tok0) % rcap;
        const int32_t span1 = std::min(copy_toks, rcap - slot0);
        const int32_t span2 = copy_toks - span1;
        if (loom_cuda_memcpy_h2d(compute_stream_,
                                 static_cast<uint8_t*>(seq.swa_kv_mxfp8[l].ptr) + static_cast<size_t>(slot0) * row_b,
                                 layer_buf, static_cast<size_t>(span1) * row_b) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (span2 > 0) {
          if (loom_cuda_memcpy_h2d(compute_stream_, seq.swa_kv_mxfp8[l].ptr,
                                   layer_buf + static_cast<size_t>(span1) * row_b,
                                   static_cast<size_t>(span2) * row_b) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      } else {
        if (loom_cuda_memcpy_h2d(compute_stream_,
                                 static_cast<uint8_t*>(seq.swa_kv_mxfp8[l].ptr) + dst_tok0 * row_b,
                                 layer_buf, swa_tot) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;

    /* 3. Restore all 12 DSA layers (OCP MXFP8 Host Pinned KV + MXFP4 Group Keys + Warm MXFP8 Hot KV). */
    std::vector<const uint8_t*> dsa_mx_ptrs(static_cast<size_t>(n_blks));
    std::vector<const uint8_t*> dsa_fp4_ptrs(static_cast<size_t>(n_blks));
    std::vector<const uint8_t*> dsa_ue_ptrs(static_cast<size_t>(n_blks));
    for (uint32_t di = 0; di < dsa_layer_ids_.size(); ++di) {
      const uint32_t l = dsa_layer_ids_[di];
      for (int32_t b = 0; b < n_blks; ++b) {
        const auto* blk = matched[static_cast<size_t>(b)];
        dsa_mx_ptrs[static_cast<size_t>(b)] = lay.dsa_mxfp8_ptr(*blk, di);
        dsa_fp4_ptrs[static_cast<size_t>(b)] = lay.dsa_gk_fp4_ptr(*blk, di);
        dsa_ue_ptrs[static_cast<size_t>(b)] = lay.dsa_gk_ue_ptr(*blk, di);
      }
      if (!seq.hisparse[l].restore_prefix_blocks_lowbit(compute_stream_, dsa_mx_ptrs, dsa_fp4_ptrs, dsa_ue_ptrs,
                                                        blk_toks)) {
        return LOOM_ERR_CUDA;
      }
    }
  } else {
    const size_t kvc_row = static_cast<size_t>(cfg_.kv_lora_rank) * 2ULL;
    const size_t kpe_row = static_cast<size_t>(cfg_.qk_rope_head_dim) * 2ULL;
    const size_t swa_kvc_tot = static_cast<size_t>(swa_copy_blks) * lay.swa_kvc_blk_bytes;
    const size_t swa_kpe_tot = static_cast<size_t>(swa_copy_blks) * lay.swa_kpe_blk_bytes;
    std::vector<uint8_t> swa_kvc_stage(n_swa * swa_kvc_tot);
    std::vector<uint8_t> swa_kpe_stage(n_swa * swa_kpe_tot);

    for (uint32_t si = 0; si < n_swa; ++si) {
      const uint32_t l = swa_layer_ids_[si];
      uint8_t* layer_kvc = swa_kvc_stage.data() + static_cast<size_t>(si) * swa_kvc_tot;
      uint8_t* layer_kpe = swa_kpe_stage.data() + static_cast<size_t>(si) * swa_kpe_tot;
      for (int32_t j = 0; j < swa_copy_blks; ++j) {
        const auto* blk = matched[static_cast<size_t>(swa_start_blk + j)];
        std::memcpy(layer_kvc + static_cast<size_t>(j) * lay.swa_kvc_blk_bytes,
                    lay.swa_kvc_ptr(*blk, si), lay.swa_kvc_blk_bytes);
        std::memcpy(layer_kpe + static_cast<size_t>(j) * lay.swa_kpe_blk_bytes,
                    lay.swa_kpe_ptr(*blk, si), lay.swa_kpe_blk_bytes);
      }
      if (loom_cuda_memcpy_h2d(compute_stream_,
                               static_cast<uint8_t*>(seq.swa_kv_c[l].ptr) + dst_tok0 * kvc_row,
                               layer_kvc, swa_kvc_tot) != 0 ||
          loom_cuda_memcpy_h2d(compute_stream_,
                               static_cast<uint8_t*>(seq.swa_k_pe[l].ptr) + dst_tok0 * kpe_row,
                               layer_kpe, swa_kpe_tot) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;

    /* 3. Restore all 12 DSA layers (Authoritative Host Pinned KV + GPU Group Keys + Warm GPU Hot KV). */
    std::vector<const uint8_t*> dsa_kvc_ptrs(static_cast<size_t>(n_blks));
    std::vector<const uint8_t*> dsa_kpe_ptrs(static_cast<size_t>(n_blks));
    std::vector<const uint8_t*> dsa_gk_ptrs(static_cast<size_t>(n_blks));
    for (uint32_t di = 0; di < dsa_layer_ids_.size(); ++di) {
      const uint32_t l = dsa_layer_ids_[di];
      for (int32_t b = 0; b < n_blks; ++b) {
        const auto* blk = matched[static_cast<size_t>(b)];
        dsa_kvc_ptrs[static_cast<size_t>(b)] = lay.dsa_kvc_ptr(*blk, di);
        dsa_kpe_ptrs[static_cast<size_t>(b)] = lay.dsa_kpe_ptr(*blk, di);
        dsa_gk_ptrs[static_cast<size_t>(b)] = lay.dsa_gk_ptr(*blk, di);
      }
      if (!seq.hisparse[l].restore_prefix_blocks(compute_stream_, dsa_kvc_ptrs, dsa_kpe_ptrs, dsa_gk_ptrs, blk_toks)) {
        return LOOM_ERR_CUDA;
      }
    }
  }

  seq.kv_len = matched_tokens;
  seq.cached_prefix_blocks = static_cast<uint32_t>(n_blks);
  seq.swa_valid_from_block = static_cast<uint32_t>(swa_start_blk);
  *out_matched_prefix_tokens = static_cast<uint32_t>(matched_tokens);
  erase_guard.armed = false;
  std::fprintf(stderr, "[Loom][PrefixCache] seq=%llu HIT %d tokens (%d blocks, cache=%.1f MiB / %.1f MiB)\n",
               static_cast<unsigned long long>(seq_id), matched_tokens, n_blks,
               static_cast<double>(prefix_cache_.used_bytes()) / (1024.0 * 1024.0),
               static_cast<double>(prefix_cache_.budget_bytes()) / (1024.0 * 1024.0));
  return LOOM_OK;
}

void Hy4FlashModel::release_sequence(uint64_t seq_id, bool keep_as_prefix) {
  if (!dummy_weights_) drain_pending_promote();
  auto it = seqs_.find(seq_id);
  if (it != seqs_.end()) {
    bool sync_ok = true;
    if (!dummy_weights_ && compute_stream_) {
      if (loom_cuda_stream_sync(compute_stream_) != 0) sync_ok = false;
    }
    if (keep_as_prefix && sync_ok && !it->second.corrupt) {
      publish_seq_prefix_blocks(it->second);
    }
    if (!dummy_weights_ && use_lowbit_kv_ && cfg_.sliding_window > 0 &&
        shuttle_.hw().l1_budget_bytes > (12ULL << 30) &&
        recycled_swa_kv_mxfp8_.empty() && it->second.swa_ring_cap > 0 &&
        it->second.swa_kv_mxfp8.size() == active_num_layers_) {
      recycled_swa_kv_mxfp8_ = std::move(it->second.swa_kv_mxfp8);
      it->second.swa_kv_mxfp8.clear();
      recycled_swa_ring_cap_ = it->second.swa_ring_cap;
      for (int t = 0; t < 9; ++t) {
        recycled_swa_graphs_[t] = std::move(it->second.layer_graphs[t]);
        it->second.layer_graphs[t].clear();
      }
    }
    seqs_.erase(it);
    /* HorizonVM Elastic L1 Expansion: return freed KV VRAM back to Hot MoE Expert chunks when idle! */
    if (!dummy_weights_ && seqs_.empty()) {
      const auto& ls = loader_.stats();
      const uint32_t max_exp = static_cast<uint32_t>(
          ls.experts_l3_tiered ? ls.l3_tiered_experts_count : ls.packed_experts_count);
      shuttle_.reclaim_idle_l1_to_experts(expert_cache_, vram_used_bytes_, max_exp);
    }
  }
}

void Hy4FlashModel::publish_seq_prefix_blocks(SeqState& seq) {
  (void)memory::publish_prefix_best_effort(seq.corrupt, /*suppressed=*/false, [&]() {
  if (dummy_weights_) {
    if (runtime::env_string("LOOM_TEST_FAULT_INJECT") == "prefix_publish_throw_bad_alloc") {
      throw std::bad_alloc();
    }
  }
  constexpr uint32_t kBlk = blocks::KvPrefixCache::kBlockTokens;
  const uint32_t avail_toks = static_cast<uint32_t>(
      std::min<size_t>(static_cast<size_t>(std::max(0, seq.kv_len)), seq.token_history.size()));
  const uint32_t total_blks = avail_toks / kBlk;
  if (total_blks <= seq.cached_prefix_blocks) return;

  const auto hashes = blocks::KvPrefixCache::compute_block_hashes(seq.token_history.data(),
                                                                  static_cast<size_t>(total_blks) * kBlk);
  if (hashes.size() < total_blks) return;

  if (dummy_weights_) {
    uint64_t prev = (seq.cached_prefix_blocks > 0) ? hashes[seq.cached_prefix_blocks - 1] : 0ULL;
    for (uint32_t b = seq.cached_prefix_blocks; b < total_blks; ++b) {
      dummy_prefix_cache_.emplace(hashes[b], std::make_pair(prev, b));
      prev = hashes[b];
    }
    seq.cached_prefix_blocks = total_blks;
    return;
  }

  if (!prefix_cache_.initialized()) return;
  const bool swa_ready = use_lowbit_kv_ ? (seq.swa_kv_mxfp8.size() == active_num_layers_)
                                        : (seq.swa_kv_c.size() == active_num_layers_);
  if (!swa_ready || seq.hisparse.size() != active_num_layers_) return;

  /* Find the first missing block depth in the rooted Radix chain (all b >= first_miss are contiguous misses!). */
  uint32_t first_miss = 0;
  uint64_t prev_h = 0;
  while (first_miss < total_blks && prefix_cache_.has_block(hashes[first_miss], prev_h, first_miss)) {
    prev_h = hashes[first_miss];
    ++first_miss;
  }
  if (first_miss >= total_blks) {
    seq.cached_prefix_blocks = total_blks;
    return;
  }
  /* Never read unmaterialized or overwritten ring-buffer SWA rows! */
  uint32_t valid_from_blk = seq.swa_valid_from_block;
  if (use_lowbit_kv_ && seq.swa_ring_cap > 0 && avail_toks > static_cast<uint32_t>(seq.swa_ring_cap)) {
    const uint32_t ring_min_blk = (avail_toks - static_cast<uint32_t>(seq.swa_ring_cap) + kBlk - 1u) / kBlk;
    valid_from_blk = std::max(valid_from_blk, ring_min_blk);
  }
  if (first_miss < valid_from_blk) {
    return;
  }

  const auto& lay = prefix_cache_.layout();
  const size_t n_swa = swa_layer_ids_.size();
  const size_t n_dsa = dsa_layer_ids_.size();

  uint32_t inserted = 0;
  uint64_t cur_parent = prev_h;
  constexpr uint32_t kStageBlocks = 64u; /* Bounds temporary host staging to <= 40 MiB even at 1M context! */

  if (use_lowbit_kv_) {
    const size_t row_b = lay.swa_row_bytes;
    const int32_t rcap = seq.swa_ring_cap;
    std::vector<uint8_t> swa_stage;
    std::vector<uint8_t> gk_fp4_stage;
    std::vector<uint8_t> gk_ue_stage;

    uint32_t cur_blk = first_miss;
    bool stop_insert = false;
    while (cur_blk < total_blks && !stop_insert) {
      const uint32_t chunk_blks = std::min<uint32_t>(kStageBlocks, total_blks - cur_blk);
      const size_t chunk_tok0 = static_cast<size_t>(cur_blk) * kBlk;
      const int32_t chunk_toks = static_cast<int32_t>(chunk_blks * kBlk);
      const size_t swa_span = static_cast<size_t>(chunk_blks) * lay.swa_kvc_blk_bytes;
      const size_t gk_fp4_span = static_cast<size_t>(chunk_blks) * lay.dsa_gk_blk_bytes;
      const size_t gk_ue_span = static_cast<size_t>(chunk_blks) * lay.dsa_gk_ue_blk_bytes;

      swa_stage.resize(n_swa * swa_span);
      gk_fp4_stage.resize(n_dsa * gk_fp4_span);
      gk_ue_stage.resize(n_dsa * gk_ue_span);

      for (uint32_t si = 0; si < n_swa; ++si) {
        const uint32_t l = swa_layer_ids_[si];
        if (!seq.swa_kv_mxfp8[l].ptr) return;
        uint8_t* dst = swa_stage.data() + static_cast<size_t>(si) * swa_span;
        if (rcap > 0) {
          const int32_t slot0 = static_cast<int32_t>(chunk_tok0 % static_cast<size_t>(rcap));
          const int32_t span1 = std::min(chunk_toks, rcap - slot0);
          const int32_t span2 = chunk_toks - span1;
          if (loom_cuda_memcpy_d2h(compute_stream_, dst,
                                   static_cast<const uint8_t*>(seq.swa_kv_mxfp8[l].ptr) +
                                       static_cast<size_t>(slot0) * row_b,
                                   static_cast<size_t>(span1) * row_b) != 0) {
            return;
          }
          if (span2 > 0) {
            if (loom_cuda_memcpy_d2h(compute_stream_, dst + static_cast<size_t>(span1) * row_b,
                                     seq.swa_kv_mxfp8[l].ptr,
                                     static_cast<size_t>(span2) * row_b) != 0) {
              return;
            }
          }
        } else {
          if (loom_cuda_memcpy_d2h(compute_stream_, dst,
                                   static_cast<const uint8_t*>(seq.swa_kv_mxfp8[l].ptr) + chunk_tok0 * row_b,
                                   swa_span) != 0) {
            return;
          }
        }
      }
      for (uint32_t di = 0; di < n_dsa; ++di) {
        const uint32_t l = dsa_layer_ids_[di];
        if (!seq.hisparse[l].capture_prefix_range_lowbit(
                compute_stream_, static_cast<int32_t>(cur_blk), static_cast<int32_t>(chunk_blks),
                static_cast<int32_t>(kBlk),
                gk_fp4_stage.data() + static_cast<size_t>(di) * gk_fp4_span,
                gk_ue_stage.data() + static_cast<size_t>(di) * gk_ue_span)) {
          return;
        }
      }
      if (loom_cuda_stream_sync(compute_stream_) != 0) return;

      for (uint32_t j = 0; j < chunk_blks; ++j) {
        const uint32_t b = cur_blk + j;
        auto blk = std::make_unique<blocks::KvPrefixCache::Block>();
        blk->hash = hashes[b];
        blk->parent_hash = cur_parent;
        blk->depth = b;
        std::memcpy(blk->tokens, seq.token_history.data() + static_cast<size_t>(b) * kBlk,
                    static_cast<size_t>(kBlk) * sizeof(int32_t));
        blk->payload.resize(lay.total_payload_bytes);

        for (uint32_t si = 0; si < n_swa; ++si) {
          std::memcpy(lay.swa_mxfp8_mut(*blk, si),
                      swa_stage.data() + static_cast<size_t>(si) * swa_span +
                          static_cast<size_t>(j) * lay.swa_kvc_blk_bytes,
                      lay.swa_kvc_blk_bytes);
        }
        for (uint32_t di = 0; di < n_dsa; ++di) {
          const uint32_t l = dsa_layer_ids_[di];
          seq.hisparse[l].copy_host_kv_block_mxfp8(static_cast<int32_t>(b), static_cast<int32_t>(kBlk),
                                                   lay.dsa_mxfp8_mut(*blk, di));
          std::memcpy(lay.dsa_gk_fp4_mut(*blk, di),
                      gk_fp4_stage.data() + static_cast<size_t>(di) * gk_fp4_span +
                          static_cast<size_t>(j) * lay.dsa_gk_blk_bytes,
                      lay.dsa_gk_blk_bytes);
          std::memcpy(lay.dsa_gk_ue_mut(*blk, di),
                      gk_ue_stage.data() + static_cast<size_t>(di) * gk_ue_span +
                          static_cast<size_t>(j) * lay.dsa_gk_ue_blk_bytes,
                      lay.dsa_gk_ue_blk_bytes);
        }
        cur_parent = hashes[b];
        if (prefix_cache_.insert_block(std::move(blk))) {
          ++inserted;
        } else {
          stop_insert = true;
          break;
        }
      }
      cur_blk += chunk_blks;
    }
  } else {
    const size_t kvc_row = static_cast<size_t>(cfg_.kv_lora_rank) * 2ULL;
    const size_t kpe_row = static_cast<size_t>(cfg_.qk_rope_head_dim) * 2ULL;
    std::vector<uint8_t> swa_kvc_stage;
    std::vector<uint8_t> swa_kpe_stage;
    std::vector<uint8_t> dsa_gk_stage;

    uint32_t cur_blk = first_miss;
    bool stop_insert = false;
    while (cur_blk < total_blks && !stop_insert) {
      const uint32_t chunk_blks = std::min<uint32_t>(kStageBlocks, total_blks - cur_blk);
      const size_t chunk_tok0 = static_cast<size_t>(cur_blk) * kBlk;
      const size_t swa_kvc_span = static_cast<size_t>(chunk_blks) * lay.swa_kvc_blk_bytes;
      const size_t swa_kpe_span = static_cast<size_t>(chunk_blks) * lay.swa_kpe_blk_bytes;
      const size_t dsa_gk_span = static_cast<size_t>(chunk_blks) * lay.dsa_gk_blk_bytes;

      swa_kvc_stage.resize(n_swa * swa_kvc_span);
      swa_kpe_stage.resize(n_swa * swa_kpe_span);
      dsa_gk_stage.resize(n_dsa * dsa_gk_span);

      for (uint32_t si = 0; si < n_swa; ++si) {
        const uint32_t l = swa_layer_ids_[si];
        if (!seq.swa_kv_c[l].ptr || !seq.swa_k_pe[l].ptr) return;
        if (loom_cuda_memcpy_d2h(compute_stream_,
                                 swa_kvc_stage.data() + static_cast<size_t>(si) * swa_kvc_span,
                                 static_cast<const uint8_t*>(seq.swa_kv_c[l].ptr) + chunk_tok0 * kvc_row,
                                 swa_kvc_span) != 0 ||
            loom_cuda_memcpy_d2h(compute_stream_,
                                 swa_kpe_stage.data() + static_cast<size_t>(si) * swa_kpe_span,
                                 static_cast<const uint8_t*>(seq.swa_k_pe[l].ptr) + chunk_tok0 * kpe_row,
                                 swa_kpe_span) != 0) {
          return;
        }
      }
      for (uint32_t di = 0; di < n_dsa; ++di) {
        const uint32_t l = dsa_layer_ids_[di];
        if (!seq.hisparse[l].capture_prefix_range(compute_stream_, static_cast<int32_t>(cur_blk),
                                                  static_cast<int32_t>(chunk_blks), static_cast<int32_t>(kBlk),
                                                  dsa_gk_stage.data() + static_cast<size_t>(di) * dsa_gk_span)) {
          return;
        }
      }
      if (loom_cuda_stream_sync(compute_stream_) != 0) return;

      for (uint32_t j = 0; j < chunk_blks; ++j) {
        const uint32_t b = cur_blk + j;
        auto blk = std::make_unique<blocks::KvPrefixCache::Block>();
        blk->hash = hashes[b];
        blk->parent_hash = cur_parent;
        blk->depth = b;
        std::memcpy(blk->tokens, seq.token_history.data() + static_cast<size_t>(b) * kBlk,
                    static_cast<size_t>(kBlk) * sizeof(int32_t));
        blk->payload.resize(lay.total_payload_bytes);

        for (uint32_t si = 0; si < n_swa; ++si) {
          std::memcpy(lay.swa_kvc_mut(*blk, si),
                      swa_kvc_stage.data() + static_cast<size_t>(si) * swa_kvc_span +
                          static_cast<size_t>(j) * lay.swa_kvc_blk_bytes,
                      lay.swa_kvc_blk_bytes);
          std::memcpy(lay.swa_kpe_mut(*blk, si),
                      swa_kpe_stage.data() + static_cast<size_t>(si) * swa_kpe_span +
                          static_cast<size_t>(j) * lay.swa_kpe_blk_bytes,
                      lay.swa_kpe_blk_bytes);
        }
        for (uint32_t di = 0; di < n_dsa; ++di) {
          const uint32_t l = dsa_layer_ids_[di];
          seq.hisparse[l].copy_host_kv_block(static_cast<int32_t>(b), static_cast<int32_t>(kBlk),
                                             lay.dsa_kvc_mut(*blk, di), lay.dsa_kpe_mut(*blk, di));
          std::memcpy(lay.dsa_gk_mut(*blk, di),
                      dsa_gk_stage.data() + static_cast<size_t>(di) * dsa_gk_span +
                          static_cast<size_t>(j) * lay.dsa_gk_blk_bytes,
                      lay.dsa_gk_blk_bytes);
        }
        cur_parent = hashes[b];
        if (prefix_cache_.insert_block(std::move(blk))) {
          ++inserted;
        } else {
          stop_insert = true;
          break;
        }
      }
      cur_blk += chunk_blks;
    }
  }
  seq.cached_prefix_blocks = total_blks;
  if (inserted > 0 && prefix_cache_.l3_enabled()) {
    prefix_cache_.flush_l3();
  }
  if (inserted > 0 && profile_enabled_) {
    std::fprintf(stderr, "[Loom][PrefixCache] Published +%u blocks (total=%zu blks, %.1f / %.1f MiB)\n",
                 inserted, prefix_cache_.num_blocks(),
                 static_cast<double>(prefix_cache_.used_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(prefix_cache_.budget_bytes()) / (1024.0 * 1024.0));
  }
  });
}


}  // namespace loom
