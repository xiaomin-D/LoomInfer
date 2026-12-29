#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

namespace {

struct StreamDrainGuard {
  void* s = nullptr;
  bool armed = true;
  ~StreamDrainGuard() { if (armed && s) (void)loom_cuda_stream_sync(s); }
};

inline int32_t dev_host_xfer(void* stream, void* dev_ptr, void* host_ptr, size_t bytes, bool is_save) {
  return is_save ? loom_cuda_memcpy_d2h(stream, host_ptr, dev_ptr, bytes)
                 : loom_cuda_memcpy_h2d(stream, dev_ptr, host_ptr, bytes);
}

template <typename SliceT>
LoomStatus transfer_qsa_contig_prefix(void* stream, Qwen4QsaSeqCache& c, int32_t len, int32_t R,
                                      bool use_fp8, size_t kv_stride, size_t sf_stride, size_t idx_stride,
                                      SliceT& s, bool is_save) {
  if (is_save) {
    const int32_t ng = len / R;
    s.num_compressed_groups = ng;
    s.raw_tail_start = ng * R;
    s.raw_tail_count = len - s.raw_tail_start;
    s.k.resize(static_cast<size_t>(len) * kv_stride);
    s.v.resize(static_cast<size_t>(len) * kv_stride);
    if (use_fp8 && sf_stride > 0) {
      s.k_sf.resize(static_cast<size_t>(len) * sf_stride);
      s.v_sf.resize(static_cast<size_t>(len) * sf_stride);
    }
    if (ng > 0) s.idx_k_grp.resize(static_cast<size_t>(ng) * idx_stride);
    if (s.raw_tail_count > 0) s.idx_k_raw_tail.resize(static_cast<size_t>(s.raw_tail_count) * idx_stride);
  }
  if (!s.k.empty() &&
      (dev_host_xfer(stream, c.k_cache.ptr, s.k.data(), s.k.size(), is_save) != 0 ||
       dev_host_xfer(stream, c.v_cache.ptr, s.v.data(), s.v.size(), is_save) != 0)) {
    return LOOM_ERR_CUDA;
  }
  if (use_fp8 && !s.k_sf.empty() &&
      (dev_host_xfer(stream, c.k_sf_cache.ptr, s.k_sf.data(), s.k_sf.size(), is_save) != 0 ||
       dev_host_xfer(stream, c.v_sf_cache.ptr, s.v_sf.data(), s.v_sf.size(), is_save) != 0)) {
    return LOOM_ERR_CUDA;
  }
  if (!s.idx_k_grp.empty() &&
      dev_host_xfer(stream, c.idx_k_grp.ptr, s.idx_k_grp.data(), s.idx_k_grp.size(), is_save) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (s.raw_tail_count > 0 && !s.idx_k_raw_tail.empty()) {
    const int32_t raw_pos = (c.idx_raw_ring_cap > 0) ? (s.raw_tail_start % c.idx_raw_ring_cap) : s.raw_tail_start;
    void* dev_tail = static_cast<uint8_t*>(c.idx_k_raw.ptr) + static_cast<size_t>(raw_pos) * idx_stride;
    if (dev_host_xfer(stream, dev_tail, s.idx_k_raw_tail.data(), s.idx_k_raw_tail.size(), is_save) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (!is_save) c.num_compressed_groups = s.num_compressed_groups;
  return LOOM_OK;
}

template <typename SliceT>
LoomStatus transfer_qsa_v2_prefix(void* stream, const memory::ShuttleKvPool& kv_pool, int32_t req_slot,
                                  uint32_t num_full_layers, int32_t N, int32_t R, bool use_fp8,
                                  size_t kv_stride, size_t sf_stride, size_t idx_stride,
                                  std::vector<SliceT>& layers, bool is_save) {
  const int32_t ps = kv_pool.page_size();
  const int32_t gpp = ps / R;
  const int32_t num_p = (N + ps - 1) / ps;
  const int32_t l1_pages = kv_pool.num_pages();
  for (uint32_t i = 0; i < num_full_layers; ++i) {
    auto& s = layers[i];
    if (is_save) {
      const int32_t ng = N / R;
      s.num_compressed_groups = ng;
      s.raw_tail_start = ng * R;
      s.raw_tail_count = N - s.raw_tail_start;
      s.k.resize(static_cast<size_t>(N) * kv_stride);
      s.v.resize(static_cast<size_t>(N) * kv_stride);
      if (use_fp8 && sf_stride > 0) {
        s.k_sf.resize(static_cast<size_t>(N) * sf_stride);
        s.v_sf.resize(static_cast<size_t>(N) * sf_stride);
      }
      if (ng > 0) s.idx_k_grp.resize(static_cast<size_t>(ng) * idx_stride);
      if (s.raw_tail_count > 0) s.idx_k_raw_tail.resize(static_cast<size_t>(s.raw_tail_count) * idx_stride);
    }
    for (int32_t p = 0; p < num_p; ++p) {
      const int32_t phys_p = kv_pool.logical_to_phys_page(req_slot, p);
      if (phys_p <= 0) return LOOM_ERR_CUDA;
      const bool in_l2 = (phys_p >= l1_pages);
      const size_t tok_off = static_cast<size_t>(in_l2 ? (phys_p - l1_pages) : phys_p) * static_cast<size_t>(ps);
      const int32_t tok0 = p * ps;
      const int32_t ntok = std::min<int32_t>(ps, N - tok0);
      auto* kb = static_cast<uint8_t*>(in_l2 ? kv_pool.k_pool_l2_ptr(i) : kv_pool.k_pool_ptr(i));
      auto* vb = static_cast<uint8_t*>(in_l2 ? kv_pool.v_pool_l2_ptr(i) : kv_pool.v_pool_ptr(i));
      if (!s.k.empty() &&
          (dev_host_xfer(stream, kb + tok_off * kv_stride, s.k.data() + static_cast<size_t>(tok0) * kv_stride,
                         static_cast<size_t>(ntok) * kv_stride, is_save) != 0 ||
           dev_host_xfer(stream, vb + tok_off * kv_stride, s.v.data() + static_cast<size_t>(tok0) * kv_stride,
                         static_cast<size_t>(ntok) * kv_stride, is_save) != 0)) {
        return LOOM_ERR_CUDA;
      }
      if (use_fp8 && sf_stride > 0 && !s.k_sf.empty()) {
        auto* ksfb = static_cast<uint8_t*>(in_l2 ? kv_pool.k_sf_pool_l2_ptr(i) : kv_pool.k_sf_pool_ptr(i));
        auto* vsfb = static_cast<uint8_t*>(in_l2 ? kv_pool.v_sf_pool_l2_ptr(i) : kv_pool.v_sf_pool_ptr(i));
        if (dev_host_xfer(stream, ksfb + tok_off * sf_stride, s.k_sf.data() + static_cast<size_t>(tok0) * sf_stride,
                          static_cast<size_t>(ntok) * sf_stride, is_save) != 0 ||
            dev_host_xfer(stream, vsfb + tok_off * sf_stride, s.v_sf.data() + static_cast<size_t>(tok0) * sf_stride,
                          static_cast<size_t>(ntok) * sf_stride, is_save) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      const int32_t grp0 = p * gpp;
      const int32_t ngrp = std::min<int32_t>(gpp, std::max<int32_t>(0, s.num_compressed_groups - grp0));
      if (ngrp > 0 && !s.idx_k_grp.empty()) {
        auto* gb = static_cast<uint8_t*>(kv_pool.idx_k_grp_pool_ptr(i)) +
                   static_cast<size_t>(phys_p) * static_cast<size_t>(gpp) * idx_stride;
        if (dev_host_xfer(stream, gb, s.idx_k_grp.data() + static_cast<size_t>(grp0) * idx_stride,
                          static_cast<size_t>(ngrp) * idx_stride, is_save) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    if (s.raw_tail_count > 0 && !s.idx_k_raw_tail.empty()) {
      const int32_t phys_p = kv_pool.logical_to_phys_page(req_slot, s.raw_tail_start / ps);
      if (phys_p <= 0) return LOOM_ERR_CUDA;
      const size_t off = (static_cast<size_t>(phys_p) * static_cast<size_t>(ps) +
                          static_cast<size_t>(s.raw_tail_start % ps)) * idx_stride;
      if (dev_host_xfer(stream, static_cast<uint8_t*>(kv_pool.idx_k_raw_pool_ptr(i)) + off,
                        s.idx_k_raw_tail.data(), s.idx_k_raw_tail.size(), is_save) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  return LOOM_OK;
}

inline LoomStatus zero_seq_recurrent(void* stream, Qwen4SeqState& seq, uint32_t num_linear,
                                     size_t delta_bytes, size_t conv_bytes, size_t ple_conv_bytes) {
  for (uint32_t i = 0; i < num_linear; ++i) {
    if (loom_cuda_memset(stream, seq.delta_states[i].ptr, 0, delta_bytes) != 0 ||
        loom_cuda_memset(stream, seq.delta_conv_states[i].ptr, 0, conv_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (ple_conv_bytes > 0 && loom_cuda_memset(stream, seq.ple_conv_state.ptr, 0, ple_conv_bytes) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

inline void release_seq_rpool_slot(memory::RecurrentStatePool& rpool, Qwen4SeqState& seq) {
  if (seq.state_slot <= 0 || !rpool.ready()) return;
  for (auto& b : seq.delta_states) if (b.borrowed) b.reset();
  for (auto& b : seq.delta_conv_states) if (b.borrowed) b.reset();
  if (seq.ple_conv_state.borrowed) seq.ple_conv_state.reset();
  rpool.free_slot(seq.state_slot);
  seq.state_slot = -1;
}

}  // namespace

void Qwen4FlashModel::evict_prefix_cache_to_fit(size_t extra_bytes) {
  while (!prefix_cache_.empty() &&
         prefix_cache_used_bytes_ + extra_bytes > prefix_cache_budget_bytes_) {
    auto victim = prefix_cache_.end();
    uint64_t oldest_tick = UINT64_MAX;
    for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
      if (it->second->last_access_tick < oldest_tick) {
        oldest_tick = it->second->last_access_tick;
        victim = it;
      }
    }
    if (victim == prefix_cache_.end()) break;
    if (prefix_cache_used_bytes_ >= victim->second->bytes) {
      prefix_cache_used_bytes_ -= victim->second->bytes;
    } else {
      prefix_cache_used_bytes_ = 0;
    }
    prefix_cache_.erase(victim);
  }
}

LoomStatus Qwen4FlashModel::save_prefix_snapshot(Qwen4SeqState& seq, bool radix_only_checkpoint) {
  if (seq.has_vision()) return LOOM_OK;
  return memory::publish_prefix_status_best_effort(seq.corrupt, /*suppressed=*/false, [&]() -> LoomStatus {
  constexpr int32_t kBlk = static_cast<int32_t>(blocks::KvPrefixCache::kBlockTokens);
  if (prefix_cache_budget_bytes_ == 0 || seq.seq_len < kBlk || (seq.seq_len % kBlk) != 0) {
    return LOOM_OK;
  }
  if (static_cast<int32_t>(seq.token_history.size()) != seq.seq_len) return LOOM_OK;

  const auto hashes = blocks::KvPrefixCache::compute_block_hashes(
      seq.token_history.data(), static_cast<size_t>(seq.seq_len));
  if (hashes.empty()) return LOOM_OK;

  /* Immediately register committed immutable pages into ShuttleKvPool L1/L2 Radix so concurrent
   * or subsequent requests can zero-copy share them even while this sequence is still active! */
  const bool is_v2 = (seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0);
  if (is_v2) {
    kv_pool_.register_committed_pages(seq.kv_req_slot, hashes.data(), static_cast<int32_t>(hashes.size()));
  }
  const bool skip_qsa_dump = radix_only_checkpoint && is_v2;

  const uint64_t key = hashes.back();
  auto existing = prefix_cache_.find(key);
  if (existing != prefix_cache_.end() && existing->second->num_tokens == seq.seq_len &&
      existing->second->tokens == seq.token_history &&
      (!existing->second->v2_radix_only || skip_qsa_dump)) {
    existing->second->last_access_tick = ++prefix_cache_tick_;
    return LOOM_OK;
  }

  LoomStatus st = wait_rollback_on_main_stream();
  if (st != LOOM_OK) return st;
  st = wait_dflash2_commit_on_main_stream();
  if (st != LOOM_OK) return st;
  st = flush_batch_spec_sync(seq);
  if (st != LOOM_OK) return st;

  /* Ensure all compressed indexer group keys [0..seq_len/R-1] are materialized on GPU before snapshotting
   * (essential when seq_len <= indexer_budget so restored prefixes that later grow >2048 stay 0-ULP exact!).
   * For V2 paged sequences, groups are already compressed eagerly by qsa_compress_groups_paged_bf16. */
  if (!seq.uses_v2_kv) {
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (layers_[l].is_full_attn && layers_[l].full_idx >= 0) {
        st = compress_pending_qsa_groups(layers_[l], seq.qsa_caches[static_cast<size_t>(layers_[l].full_idx)],
                                         seq.seq_len, /*rope_pos_offset=*/0);
        if (st != LOOM_OK) return st;
      }
    }
  }
  if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.mtp_seq_len > 0) {
    st = compress_pending_qsa_groups(mtp_.layer, seq.mtp_qsa_cache, seq.mtp_seq_len, mtp_pos_offset_);
    if (st != LOOM_OK) return st;
  }
  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;

  const int32_t N = seq.seq_len;
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const bool use_fp8 = seq.uses_v2_kv ? kv_pool_.config().fp8_kv : (!seq.qsa_caches.empty() && seq.qsa_caches[0].fp8_kv);
  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
  const size_t ple_conv_bytes = cfg_.ple_layer_ids.empty()
                                    ? 0ULL
                                    : (static_cast<size_t>(cfg_.hc_hidden_size()) *
                                       cfg_.ple_conv_state_len() * sizeof(uint16_t));
  const size_t kv_stride = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (use_fp8 ? 1ULL : 2ULL);
  const size_t sf_stride = use_fp8 ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;
  const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;
  const size_t dflash2_stride = dflash2_.enabled
                                    ? (static_cast<size_t>(dflash2_.num_key_value_heads) * dflash2_.head_dim * 2ULL)
                                    : 0ULL;

  /* Quick byte budget check before allocating host snapshot buffers. */
  size_t est_bytes = static_cast<size_t>(num_linear_layers_) * (delta_bytes + conv_bytes) + ple_conv_bytes +
                     static_cast<size_t>(N) * sizeof(int32_t);
  if (!skip_qsa_dump) {
    est_bytes += static_cast<size_t>(num_full_layers_) *
                 (static_cast<size_t>(N) * (2ULL * kv_stride + 2ULL * sf_stride) +
                  static_cast<size_t>(N / R) * idx_stride);
  }
  /* Save native 1L MTP QSA KV cache when active so Radix hits preserve speculative decoding! */
  const bool save_mtp_qsa = mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.mtp_seq_len > 0;
  if (save_mtp_qsa) {
    est_bytes += static_cast<size_t>(cfg_.hc_hidden_size()) * 2ULL +
                 static_cast<size_t>(seq.mtp_seq_len) * (2ULL * kv_stride + 2ULL * sf_stride) +
                 static_cast<size_t>(seq.mtp_seq_len / R + R) * idx_stride;
  }
  const bool save_dflash2_kv = dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx &&
                               seq.dflash2_ctx_len == N && seq.dflash2_kv_caches.size() == dflash2_.num_layers;
  if (save_dflash2_kv) {
    for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
      const auto& kv = seq.dflash2_kv_caches[dl];
      const int32_t save_len = (kv.ring_cap > 0) ? std::min<int32_t>(seq.dflash2_ctx_len, kv.ring_cap) : seq.dflash2_ctx_len;
      est_bytes += static_cast<size_t>(save_len) * 2ULL * dflash2_stride;
    }
  }
  if (est_bytes > prefix_cache_budget_bytes_) return LOOM_OK;
  evict_prefix_cache_to_fit(est_bytes);

  auto entry = std::make_unique<Qwen4PrefixEntry>();
  entry->hash = key;
  entry->num_tokens = N;
  entry->mtp_seq_len = save_mtp_qsa ? seq.mtp_seq_len : 0;
  entry->dflash2_ctx_len = save_dflash2_kv ? seq.dflash2_ctx_len : 0;
  entry->last_access_tick = ++prefix_cache_tick_;
  entry->fp8_kv = use_fp8;
  entry->has_last_backbone_h = seq.has_last_backbone_h;
  entry->v2_radix_only = skip_qsa_dump;
  entry->tokens = seq.token_history;
  /* Reconstruct exact PLE rolling history from token_history tail (0-ULP safe even mid-chunk prefill!). */
  if (!cfg_.ple_layer_ids.empty() && cfg_.ngram_size > 1u) {
    const size_t nprev = static_cast<size_t>(cfg_.ngram_size - 1u);
    entry->ple_prev_tokens.assign(nprev, cfg_.eos_token_id);
    const size_t copy_n = std::min<size_t>(nprev, seq.token_history.size());
    for (size_t k = 0; k < copy_n; ++k) {
      entry->ple_prev_tokens[nprev - copy_n + k] = seq.token_history[seq.token_history.size() - copy_n + k];
    }
  } else {
    entry->ple_prev_tokens = seq.ple_prev_tokens;
  }

  /* Guard: any early error after queueing async D2H into `entry` MUST drain stream_ before `entry` is freed! */
  StreamDrainGuard d2h_guard{stream_, true};

  entry->delta_states_buf.resize(static_cast<size_t>(num_linear_layers_) * delta_bytes);
  entry->delta_conv_buf.resize(static_cast<size_t>(num_linear_layers_) * conv_bytes);
  for (uint32_t i = 0; i < num_linear_layers_; ++i) {
    if (loom_cuda_memcpy_d2h(stream_, entry->delta_states_buf.data() + static_cast<size_t>(i) * delta_bytes,
                             seq.delta_states[i].ptr, delta_bytes) != 0 ||
        loom_cuda_memcpy_d2h(stream_, entry->delta_conv_buf.data() + static_cast<size_t>(i) * conv_bytes,
                             seq.delta_conv_states[i].ptr, conv_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (ple_conv_bytes > 0) {
    entry->ple_conv_buf.resize(ple_conv_bytes);
    if (loom_cuda_memcpy_d2h(stream_, entry->ple_conv_buf.data(), seq.ple_conv_state.ptr, ple_conv_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (mtp_.enabled && seq.has_last_backbone_h) {
    const size_t lh_bytes = static_cast<size_t>(cfg_.hc_hidden_size()) * 2ULL;
    entry->last_backbone_h_buf.resize(lh_bytes);
    if (loom_cuda_memcpy_d2h(stream_, entry->last_backbone_h_buf.data(), seq.last_backbone_h.ptr, lh_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  if (!skip_qsa_dump) {
    entry->qsa_layers.resize(num_full_layers_);
    if (is_v2) {
      st = transfer_qsa_v2_prefix(stream_, kv_pool_, seq.kv_req_slot, num_full_layers_, N, R, use_fp8,
                                  kv_stride, sf_stride, idx_stride, entry->qsa_layers, /*is_save=*/true);
      if (st != LOOM_OK) return st;
    } else {
      for (uint32_t i = 0; i < num_full_layers_; ++i) {
        st = transfer_qsa_contig_prefix(stream_, seq.qsa_caches[i], N, R, use_fp8, kv_stride, sf_stride,
                                        idx_stride, entry->qsa_layers[i], /*is_save=*/true);
        if (st != LOOM_OK) return st;
      }
    }
  }
  if (save_mtp_qsa) {
    entry->has_mtp_qsa = true;
    st = transfer_qsa_contig_prefix(stream_, seq.mtp_qsa_cache, seq.mtp_seq_len, R, use_fp8, kv_stride, sf_stride,
                                    idx_stride, entry->mtp_qsa, /*is_save=*/true);
    if (st != LOOM_OK) return st;
  }
  if (entry->dflash2_ctx_len > 0) {
    entry->dflash2_layers.resize(dflash2_.num_layers);
    for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
      const auto& kv = seq.dflash2_kv_caches[dl];
      auto& ds = entry->dflash2_layers[dl];
      ds.ring_cap = kv.ring_cap;
      ds.len = (kv.ring_cap > 0) ? std::min<int32_t>(entry->dflash2_ctx_len, kv.ring_cap) : entry->dflash2_ctx_len;
      const size_t db = static_cast<size_t>(ds.len) * dflash2_stride;
      ds.k.resize(db);
      ds.v.resize(db);
      if (loom_cuda_memcpy_d2h(stream_, ds.k.data(), kv.k_cache.ptr, db) != 0 ||
          loom_cuda_memcpy_d2h(stream_, ds.v.data(), kv.v_cache.ptr, db) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  d2h_guard.armed = false;
  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;

  size_t actual_bytes = entry->delta_states_buf.size() + entry->delta_conv_buf.size() +
                        entry->ple_conv_buf.size() + entry->last_backbone_h_buf.size() +
                        entry->tokens.size() * sizeof(int32_t);
  auto sum_qsa = [](const Qwen4PrefixQsaSlice& s) -> size_t {
    return s.k.size() + s.v.size() + s.k_sf.size() + s.v_sf.size() +
           s.idx_k_grp.size() + s.idx_k_raw_tail.size();
  };
  for (const auto& qs : entry->qsa_layers) actual_bytes += sum_qsa(qs);
  if (entry->has_mtp_qsa) actual_bytes += sum_qsa(entry->mtp_qsa);
  for (const auto& ds : entry->dflash2_layers) actual_bytes += ds.k.size() + ds.v.size();
  entry->bytes = actual_bytes;

  auto old_it = prefix_cache_.find(key);
  if (old_it != prefix_cache_.end()) {
    if (prefix_cache_used_bytes_ >= old_it->second->bytes) {
      prefix_cache_used_bytes_ -= old_it->second->bytes;
    } else {
      prefix_cache_used_bytes_ = 0;
    }
  }
  prefix_cache_used_bytes_ += actual_bytes;
  prefix_cache_[key] = std::move(entry);
  return LOOM_OK;
  });
}

LoomStatus Qwen4FlashModel::restore_prefix_snapshot(Qwen4SeqState& seq, const Qwen4PrefixEntry& entry,
                                                    bool v2_kv_already_matched) {
  const int32_t N = entry.num_tokens;
  LoomStatus st = ensure_seq_qsa_capacity(seq, N);
  if (st != LOOM_OK) return st;
  if (mtp_.enabled && entry.mtp_seq_len > 0) {
    const bool mtp_host_kv = (!seq.qsa_caches.empty() && seq.qsa_caches[0].kv_host_mapped);
    st = ensure_qsa_cache_capacity(seq.mtp_qsa_cache, 0, entry.mtp_seq_len, mtp_host_kv);
    if (st != LOOM_OK) return st;
  }
  if (dflash2_.enabled && entry.dflash2_ctx_len > 0) {
    st = ensure_dflash2_kv_capacity(seq, entry.dflash2_ctx_len + dflash2_.block_size);
    if (st != LOOM_OK) return st;
  }

  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
  const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;

  StreamDrainGuard h2d_guard{stream_, true};

  for (uint32_t i = 0; i < num_linear_layers_; ++i) {
    if (loom_cuda_memcpy_h2d(stream_, seq.delta_states[i].ptr,
                             entry.delta_states_buf.data() + static_cast<size_t>(i) * delta_bytes, delta_bytes) != 0 ||
        loom_cuda_memcpy_h2d(stream_, seq.delta_conv_states[i].ptr,
                             entry.delta_conv_buf.data() + static_cast<size_t>(i) * conv_bytes, conv_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (!entry.ple_conv_buf.empty()) {
    if (loom_cuda_memcpy_h2d(stream_, seq.ple_conv_state.ptr, entry.ple_conv_buf.data(),
                             entry.ple_conv_buf.size()) != 0) {
      return LOOM_ERR_CUDA;
    }
    seq.ple_prev_tokens = entry.ple_prev_tokens;
  }
  if (mtp_.enabled && entry.has_last_backbone_h && !entry.last_backbone_h_buf.empty()) {
    if (loom_cuda_memcpy_h2d(stream_, seq.last_backbone_h.ptr, entry.last_backbone_h_buf.data(),
                             entry.last_backbone_h_buf.size()) != 0) {
      return LOOM_ERR_CUDA;
    }
    seq.has_last_backbone_h = true;
  } else {
    seq.has_last_backbone_h = false;
  }

  if (v2_kv_already_matched && seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0) {
    /* Zero-Copy L1/L2 ShuttleKvPool Radix Hit: all KV + Indexer pages already pinned! */
  } else if (seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0) {
    if (entry.qsa_layers.size() != num_full_layers_) return LOOM_ERR_INVALID_ARG;
    const bool use_fp8 = kv_pool_.config().fp8_kv;
    const size_t kv_stride = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (use_fp8 ? 1ULL : 2ULL);
    const size_t sf_stride = use_fp8 ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;
    auto& qsa_mut = const_cast<std::vector<Qwen4PrefixQsaSlice>&>(entry.qsa_layers);
    st = transfer_qsa_v2_prefix(stream_, kv_pool_, seq.kv_req_slot, num_full_layers_, N,
                                static_cast<int32_t>(cfg_.indexer_compress_ratio), use_fp8,
                                kv_stride, sf_stride, idx_stride, qsa_mut, /*is_save=*/false);
    if (st != LOOM_OK) return st;
  } else {
    if (entry.qsa_layers.size() != num_full_layers_) return LOOM_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < num_full_layers_; ++i) {
      auto& src_mut = const_cast<Qwen4PrefixQsaSlice&>(entry.qsa_layers[i]);
      st = transfer_qsa_contig_prefix(stream_, seq.qsa_caches[i], N,
                                      static_cast<int32_t>(cfg_.indexer_compress_ratio),
                                      seq.qsa_caches[i].fp8_kv, 0, 0, idx_stride, src_mut, /*is_save=*/false);
      if (st != LOOM_OK) return st;
    }
  }
  if (mtp_.enabled && entry.has_mtp_qsa) {
    auto& mtp_mut = const_cast<Qwen4PrefixQsaSlice&>(entry.mtp_qsa);
    st = transfer_qsa_contig_prefix(stream_, seq.mtp_qsa_cache, entry.mtp_seq_len,
                                    static_cast<int32_t>(cfg_.indexer_compress_ratio),
                                    seq.mtp_qsa_cache.fp8_kv, 0, 0, idx_stride, mtp_mut, /*is_save=*/false);
    if (st != LOOM_OK) return st;
    seq.mtp_seq_len = entry.mtp_seq_len;
  } else {
    seq.mtp_seq_len = 0;
  }
  if (dflash2_.enabled && entry.dflash2_ctx_len > 0 && entry.dflash2_layers.size() == dflash2_.num_layers) {
    for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
      const auto& ds = entry.dflash2_layers[dl];
      auto& kv = seq.dflash2_kv_caches[dl];
      if (!ds.k.empty() &&
          (loom_cuda_memcpy_h2d(stream_, kv.k_cache.ptr, ds.k.data(), ds.k.size()) != 0 ||
           loom_cuda_memcpy_h2d(stream_, kv.v_cache.ptr, ds.v.data(), ds.v.size()) != 0)) {
        return LOOM_ERR_CUDA;
      }
    }
    seq.dflash2_ctx_len = entry.dflash2_ctx_len;
  } else {
    seq.dflash2_ctx_len = 0;
  }
  seq.seq_len = N;
  seq.token_history = entry.tokens;
  seq.mtp_has_prefetched_t1 = false;
  h2d_guard.armed = false;
  return (loom_cuda_stream_sync(stream_) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

void Qwen4FlashModel::sync_seq_state_views(Qwen4SeqState& seq) {
  if (seq.state_slot <= 0 || !rpool_.ready()) return;
  if (seq.delta_states.size() != num_linear_layers_) seq.delta_states.resize(num_linear_layers_);
  if (seq.delta_conv_states.size() != num_linear_layers_) seq.delta_conv_states.resize(num_linear_layers_);
  for (uint32_t i = 0; i < num_linear_layers_; ++i) {
    seq.delta_states[i].bind_borrowed(rpool_.delta_slot_ptr(i, seq.state_slot), 0, rpool_.delta_slot_bytes());
    seq.delta_conv_states[i].bind_borrowed(rpool_.conv_slot_ptr(i, seq.state_slot), 0, rpool_.conv_slot_bytes());
  }
  if (!cfg_.ple_layer_ids.empty()) {
    seq.ple_conv_state.bind_borrowed(rpool_.ple_conv_slot_ptr(seq.state_slot), 0, rpool_.ple_conv_slot_bytes());
  }
}

void Qwen4FlashModel::reclaim_kv_pool_for_long_ctx() {
  graph_runner_.clear_graphs();
  kv_pool_.reset();
  kv_pool_reclaimed_ = true;
  std::fprintf(stderr, "[Loom][Qwen4][V2Pools] Reclaimed ShuttleKvPool for long-context sequence\n");
  if (unified_memory_) {
    /* On UMA, host prefix snapshots and recycled seq buffers share the exact same physical RAM pool
     * as Metal GPU allocations: drop them so 1M decode stays comfortably below the GPU working-set cliff. */
    prefix_cache_.clear();
    prefix_cache_used_bytes_ = 0;
    recycled_seqs_.clear();
    return;
  }
  /* Prune stale v2_radix_only prefix entries whose V2 pages were just released. */
  for (auto it = prefix_cache_.begin(); it != prefix_cache_.end();) {
    if (it->second && it->second->v2_radix_only) {
      if (prefix_cache_used_bytes_ >= it->second->bytes) {
        prefix_cache_used_bytes_ -= it->second->bytes;
      } else {
        prefix_cache_used_bytes_ = 0;
      }
      it = prefix_cache_.erase(it);
    } else {
      ++it;
    }
  }
}

LoomStatus Qwen4FlashModel::shrink_rpool_for_long_ctx_uma(Qwen4SeqState& seq) {
  if (!unified_memory_ || !v2_pools_active_ || !rpool_.ready() || rpool_shrunk_for_long_ctx_ ||
      saved_rpool_slots_ <= 4 || seqs_.size() != 1u || seq.state_slot <= 0) {
    return LOOM_OK;
  }
  const bool preserve_state = (seq.seq_len > 0);
  if (preserve_state && loom_cuda_stream_sync(stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  const uint64_t vram_before = vram_used_bytes_;
  constexpr int32_t kLongCtxUmaSlots = 4; /* sink + verify_scratch + 2 active slots */

  /* Allocate and populate replacement pool BEFORE freeing/resetting rpool_ so any
   * allocation or copy failure leaves the live pool & seq views 100% intact (zero UAF/null views!). */
  memory::RecurrentStatePool new_pool;
  if (!new_pool.init(stream_, num_linear_layers_, saved_rpool_delta_bytes_, saved_rpool_conv_bytes_,
                     saved_rpool_ple_conv_bytes_, kLongCtxUmaSlots, &vram_used_bytes_)) {
    std::fprintf(stderr,
                 "[Loom][Qwen4][V2Pools] WARN: Skipped UMA RecurrentPool shrink (old pool kept intact)\n");
    return LOOM_OK;
  }
  const int32_t new_verify_slot = new_pool.alloc_slot(stream_, /*zero_init=*/true);
  const int32_t new_seq_slot = new_pool.alloc_slot(stream_, /*zero_init=*/!preserve_state);
  if (new_verify_slot <= 0 || new_seq_slot <= 0) {
    (void)loom_cuda_stream_sync(stream_);
    new_pool.reset();
    return LOOM_OK;
  }
  if (preserve_state) {
    for (uint32_t i = 0; i < num_linear_layers_; ++i) {
      if (loom_cuda_memcpy_d2d(stream_, new_pool.delta_slot_ptr(i, new_seq_slot),
                               rpool_.delta_slot_ptr(i, seq.state_slot), saved_rpool_delta_bytes_) != 0 ||
          loom_cuda_memcpy_d2d(stream_, new_pool.conv_slot_ptr(i, new_seq_slot),
                               rpool_.conv_slot_ptr(i, seq.state_slot), saved_rpool_conv_bytes_) != 0) {
        (void)loom_cuda_stream_sync(stream_);
        new_pool.reset();
        return LOOM_ERR_CUDA;
      }
    }
    if (saved_rpool_ple_conv_bytes_ > 0) {
      if (loom_cuda_memcpy_d2d(stream_, new_pool.ple_conv_slot_ptr(new_seq_slot),
                               rpool_.ple_conv_slot_ptr(seq.state_slot), saved_rpool_ple_conv_bytes_) != 0) {
        (void)loom_cuda_stream_sync(stream_);
        new_pool.reset();
        return LOOM_ERR_CUDA;
      }
    }
  }
  if (loom_cuda_stream_sync(stream_) != 0) {
    new_pool.reset();
    return LOOM_ERR_CUDA;
  }

  /* Replacement pool is initialized, populated, and synced -> atomically swap and free old pool! */
  rb_graph_runner_.clear_graphs();
  rollback_.rb_multi_ready = false;
  release_seq_rpool_slot(rpool_, seq);
  rpool_.swap(new_pool);
  new_pool.reset();
  verify_scratch_slot_ = new_verify_slot;
  seq.state_slot = new_seq_slot;
  sync_seq_state_views(seq);
  rpool_shrunk_for_long_ctx_ = true;
  const double saved_gib =
      (vram_before > vram_used_bytes_)
          ? static_cast<double>(vram_before - vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0)
          : 0.0;
  std::fprintf(stderr,
               "[Loom][Qwen4][V2Pools] Trimmed UMA RecurrentPool (%d -> %d slots, -%.2f GiB) for long-context sequence\n",
               saved_rpool_slots_, kLongCtxUmaSlots, saved_gib);
  return LOOM_OK;
}

void Qwen4FlashModel::release_seq_dflash2_kv(Qwen4SeqState& seq) {
  seq.dflash2_disabled_for_long_ctx = true;
  seq.dflash2_ctx_len = 0;
  bool any_alloc = false;
  for (const auto& kv : seq.dflash2_kv_caches) {
    if (kv.cap > 0 || kv.k_cache.ptr || kv.v_cache.ptr) {
      any_alloc = true;
      break;
    }
  }
  if (!any_alloc) {
    seq.dflash2_kv_caches.clear();
    return;
  }
  (void)wait_dflash2_commit_on_main_stream();
  if (stream_) (void)loom_cuda_stream_sync(stream_);
  seq.destroy_dflash2_graphs();
  seq.dflash2_kv_caches.clear();
}

void Qwen4FlashModel::disable_seq_mtp_for_long_ctx(Qwen4SeqState& seq) {
  seq.mtp_disabled_for_long_ctx = true;
  seq.mtp_seq_len = 0;
  seq.mtp_has_prefetched_t1 = false;
  if (seq.mtp_qsa_cache.cap > 0 || seq.mtp_qsa_cache.k_cache.ptr || seq.mtp_qsa_cache.idx_k_grp.ptr) {
    if (stream_) (void)loom_cuda_stream_sync(stream_);
    seq.destroy_mtp_graphs();
    seq.mtp_qsa_cache = Qwen4QsaSeqCache{};
  }
  std::fprintf(stderr,
               "[Loom][Qwen4][UMA] Disabled per-sequence 1L MTP KV cache to stay safely below UMA GPU working-set ceiling\n");
}

void Qwen4FlashModel::restore_reclaimed_kv_pool() {
  /* Release transient 1M Chunk-Union L1 staging VRAM (~142 MiB) first so ShuttleKvPool gets full L1 headroom! */
  release_qsa_l1_stage();
  if (!v2_pools_active_ || !seqs_.empty()) {
    return;
  }
  if (rpool_shrunk_for_long_ctx_ && saved_rpool_slots_ > 4) {
    if (stream_) (void)loom_cuda_stream_sync(stream_);
    rb_graph_runner_.clear_graphs();
    rollback_.rb_multi_ready = false;
    rpool_.reset();
    verify_scratch_slot_ = -1;
    const bool rok_full =
        rpool_.init(stream_, num_linear_layers_, saved_rpool_delta_bytes_, saved_rpool_conv_bytes_,
                    saved_rpool_ple_conv_bytes_, saved_rpool_slots_, &vram_used_bytes_);
    const bool rok =
        rok_full || rpool_.init(stream_, num_linear_layers_, saved_rpool_delta_bytes_, saved_rpool_conv_bytes_,
                                saved_rpool_ple_conv_bytes_, 4, &vram_used_bytes_);
    if (rok) {
      verify_scratch_slot_ = rpool_.alloc_slot(stream_, /*zero_init=*/true);
      (void)loom_cuda_stream_sync(stream_);
      if (rok_full) {
        rpool_shrunk_for_long_ctx_ = false;
      }
    } else {
      v2_pools_active_ = false;
      return;
    }
  }
  if (!kv_pool_reclaimed_ || kv_pool_.ready() || saved_kv_pool_cfg_.num_pages <= 0) {
    return;
  }
  auto kcfg = saved_kv_pool_cfg_;
  bool ok = kv_pool_.init(stream_, kcfg, &vram_used_bytes_, &host_pinned_bytes_);
  if (!ok && host_reaper_pending_bytes_.load(std::memory_order_relaxed) > 0) {
    /* On tight-RAM consumer PCs, finish draining any async 14 GiB host-mapped KV teardown and retry full L1+L2! */
    drain_async_host_reaper();
    ok = kv_pool_.init(stream_, kcfg, &vram_used_bytes_, &host_pinned_bytes_);
  }
  if (!ok && kcfg.l2_num_pages > 0) {
    kcfg.l2_num_pages = 0;
    kcfg.max_pages_per_seq = std::min<int32_t>(4096, kcfg.num_pages - 1);
    ok = kv_pool_.init(stream_, kcfg, &vram_used_bytes_, &host_pinned_bytes_);
  }
  if (ok) {
    (void)loom_cuda_stream_sync(stream_);
    kv_pool_reclaimed_ = false;
    std::fprintf(stderr,
                 "[Loom][Qwen4][V2Pools] Restored ShuttleKvPool (L1:%d + L2:%d pages, max_seq=%d)\n",
                 kcfg.num_pages, kcfg.l2_num_pages, kcfg.max_pages_per_seq * kcfg.page_size);
  }
}

LoomStatus Qwen4FlashModel::migrate_seq_kv_to_contiguous(Qwen4SeqState& seq, int32_t needed_len) {
  if (!seq.uses_v2_kv || seq.kv_req_slot <= 0 || !kv_pool_.ready()) return LOOM_OK;
  if (LoomStatus wst = wait_rollback_on_main_stream(); wst != LOOM_OK) return wst;
  const int32_t old_req_slot = seq.kv_req_slot;
  /* Keep old_req_slot intact until contiguous alloc + gather + stream sync ALL succeed (never destroy live KV on OOM!). */
  bool old_slot_freed = false;
  const int32_t cur_len = seq.seq_len;
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const bool use_fp8 = kv_pool_.config().fp8_kv;

  bool other_seq_uses_v2_kv = false;
  for (const auto& kv : seqs_) {
    if (kv.second && kv.second.get() != &seq && kv.second->uses_v2_kv && kv.second->kv_req_slot > 0) {
      other_seq_uses_v2_kv = true;
      break;
    }
  }
  const bool reclaim_kv_pool = !other_seq_uses_v2_kv;

  /* When migrating an empty sequence past V2 ShuttleKvPool capacity (e.g. long prompts on UMA or discrete GPU),
   * release the unused paged pool BEFORE allocating contiguous 1M KV so UMA / L1 idx_k_grp gets full memory headroom;
   * restore_reclaimed_kv_pool() cleanly brings V2 pools back once the long-context sequence finishes! */
  if (reclaim_kv_pool && cur_len == 0) {
    kv_pool_.free_req_slot(stream_, old_req_slot, false);
    old_slot_freed = true;
    seq.uses_v2_kv = false;
    seq.kv_req_slot = -1;
    if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
    reclaim_kv_pool_for_long_ctx();
    if (LoomStatus sr_st = shrink_rpool_for_long_ctx_uma(seq); sr_st != LOOM_OK) {
      return sr_st;
    }
  }

  /* Temporarily detach V2 flags for ensure_seq_qsa_capacity; on failure when !old_slot_freed, restore V2 KV intact! */
  struct RestoreV2OnFail {
    Qwen4SeqState& s;
    void* stream;
    int32_t saved_slot;
    bool armed;
    ~RestoreV2OnFail() {
      if (armed) {
        (void)loom_cuda_stream_sync(stream);
        s.qsa_caches.clear();
        s.uses_v2_kv = true;
        s.kv_req_slot = saved_slot;
      }
    }
  } restore_v2_guard{seq, stream_, old_req_slot, !old_slot_freed};

  seq.uses_v2_kv = false;
  seq.kv_req_slot = -1;
  seq.qsa_caches.clear();
  seq.qsa_caches.resize(num_full_layers_);
  LoomStatus st = ensure_seq_qsa_capacity(seq, std::max<int32_t>(needed_len, std::max<int32_t>(2048, cur_len)));
  if (st != LOOM_OK) {
    return st;
  }
  if (cur_len > 0) {
    const int32_t ng = cur_len / R;
    const int32_t tail_pos0 = ng * R;
    const int32_t tail_cnt = cur_len - tail_pos0;
    const int32_t ps = kv_pool_.page_size();
    const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;
    for (uint32_t i = 0; i < num_full_layers_; ++i) {
      auto& c = seq.qsa_caches[i];
      const LoomKvShuttleView sv = kv_pool_.shuttle_view(i);
      if (loom::runtime::call_desc(qwen4_ops_->gather_kv_pages_to_contiguous_shuttle, stream_, LoomKvShuttleGatherDesc{.shuttle = &sv, .idx_k_grp_pool_bf16 = kv_pool_.idx_k_grp_pool_ptr(i), .idx_k_raw_pool_bf16 = (c.idx_raw_ring_cap > 0) ? nullptr : kv_pool_.idx_k_raw_pool_ptr(i), .req_page_table_dev = kv_pool_.d_req_page_table(), .req_slot = old_req_slot, .max_pages_per_seq = kv_pool_.max_pages_per_seq(), .num_tokens = cur_len, .num_kv_heads = static_cast<int32_t>(cfg_.num_key_value_heads), .head_dim = static_cast<int32_t>(cfg_.head_dim), .idx_head_dim = static_cast<int32_t>(cfg_.indexer_head_dim), .idx_compress_ratio = R, .fp8_kv = use_fp8 ? 1 : 0, .dst_k = c.k_cache.ptr, .dst_k_sf = use_fp8 ? c.k_sf_cache.ptr : nullptr, .dst_v = c.v_cache.ptr, .dst_v_sf = use_fp8 ? c.v_sf_cache.ptr : nullptr, .dst_idx_k_raw = (c.idx_raw_ring_cap > 0) ? nullptr : c.idx_k_raw.ptr, .dst_idx_k_grp = c.idx_k_grp.ptr}) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (c.idx_raw_ring_cap > 0 && tail_cnt > 0) {
        const int32_t phys_p = kv_pool_.logical_to_phys_page(old_req_slot, tail_pos0 / ps);
        if (phys_p <= 0) return LOOM_ERR_CUDA;
        const size_t src_off = (static_cast<size_t>(phys_p) * static_cast<size_t>(ps) +
                                static_cast<size_t>(tail_pos0 % ps)) * idx_stride;
        const size_t dst_off = static_cast<size_t>(tail_pos0 % c.idx_raw_ring_cap) * idx_stride;
        if (loom_cuda_memcpy_d2d(stream_, static_cast<uint8_t*>(c.idx_k_raw.ptr) + dst_off,
                                 static_cast<const uint8_t*>(kv_pool_.idx_k_raw_pool_ptr(i)) + src_off,
                                 static_cast<size_t>(tail_cnt) * idx_stride) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      c.num_compressed_groups = ng;
    }
    if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  }
  /* Contiguous KV is now complete & synced -> disarm rollback guard and release old V2 slot! */
  restore_v2_guard.armed = false;
  if (!old_slot_freed) {
    kv_pool_.free_req_slot(stream_, old_req_slot, false);
    old_slot_freed = true;
    if (cur_len > 0 && reclaim_kv_pool) {
      reclaim_kv_pool_for_long_ctx();
      if (LoomStatus sr_st = shrink_rpool_for_long_ctx_uma(seq); sr_st != LOOM_OK) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::create_sequence(uint64_t seq_id,
                                            const uint64_t* prefix_block_hashes,
                                            uint32_t num_prefix_blocks,
                                            uint32_t* out_matched_prefix_tokens) {
  if (out_matched_prefix_tokens) *out_matched_prefix_tokens = 0;
  if (!loaded_) return LOOM_ERR_INVALID_ARG;
  if (seqs_.find(seq_id) != seqs_.end()) return LOOM_ERR_INVALID_ARG;
  if (seqs_.empty() && (kv_pool_reclaimed_ || rpool_shrunk_for_long_ctx_)) {
    restore_reclaimed_kv_pool();
  }

  /* Collect candidate cached prefix checkpoints in descending block-16 length order.
   * For V2 ShuttleKvPool sequences, we prioritize zero-copy L1/L2 Radix KV sharing (0 KV bytes H2D!),
   * including lightweight periodic GDN+Conv+PLE checkpoints (v2_radix_only) for mid-prefix branch hits! */
  std::vector<Qwen4PrefixEntry*> candidate_entries;
  if (prefix_cache_budget_bytes_ > 0 && prefix_block_hashes && num_prefix_blocks > 0) {
    for (int64_t b = static_cast<int64_t>(num_prefix_blocks) - 1; b >= 0; --b) {
      auto it = prefix_cache_.find(prefix_block_hashes[b]);
      if (it != prefix_cache_.end() &&
          it->second->num_tokens == static_cast<int32_t>((b + 1) * blocks::KvPrefixCache::kBlockTokens) &&
          it->second->fp8_kv == qsa_kv_fp8_) {
        candidate_entries.push_back(it->second.get());
      }
    }
  }
  Qwen4PrefixEntry* matched_entry = nullptr;
  for (Qwen4PrefixEntry* cand : candidate_entries) {
    if (!cand->v2_radix_only) {
      matched_entry = cand;
      break;
    }
  }
  const bool has_any_prefix_cand = !candidate_entries.empty();
  bool v2_kv_radix_matched = false;

  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);

  std::unique_ptr<Qwen4SeqState> seq;
  struct SeqPoolRollbackGuard {
    Qwen4FlashModel* self;
    std::unique_ptr<Qwen4SeqState>* seq_ptr;
    bool armed = true;
    ~SeqPoolRollbackGuard() {
      if (!armed || !self || !seq_ptr || !*seq_ptr) return;
      auto& s = **seq_ptr;
      if (s.uses_v2_kv && s.kv_req_slot > 0 && self->kv_pool_.ready()) {
        self->kv_pool_.free_req_slot(self->stream_, s.kv_req_slot, false);
        s.kv_req_slot = -1;
        s.uses_v2_kv = false;
      }
      release_seq_rpool_slot(self->rpool_, s);
    }
  } pool_guard{this, &seq, true};
  const size_t ple_conv_bytes = cfg_.ple_layer_ids.empty()
                                    ? 0ULL
                                    : (static_cast<size_t>(cfg_.hc_hidden_size()) *
                                       cfg_.ple_conv_state_len() * sizeof(uint16_t));
  /* Fast-path: recycle an idle sequence slot with pre-allocated buffers & pre-captured CUDA Graphs
   * (used for legacy contiguous sequences; V2 pooled sequences allocate O(1) fixed pool slots with 0 graphs!). */
  if (!v2_pools_active_ && !recycled_seqs_.empty()) {
    seq = std::move(recycled_seqs_.back());
    recycled_seqs_.pop_back();
    seq->seq_id = seq_id;
    seq->rng_seed = sampling::make_seq_seed(seq_id);
    seq->seq_len = 0;
    seq->corrupt = false;
    seq->token_history.clear();
    seq->mtp_seq_len = 0;
    seq->dflash2_ctx_len = 0;
    seq->has_last_backbone_h = false;
    seq->mtp_has_prefetched_t1 = false;
    seq->mtp_prefetched_anchor = -1;
    seq->mtp_disabled_for_long_ctx = false;
    seq->dflash2_disabled_for_long_ctx = false;
    seq->batch_mtp_toks.clear();
    seq->batch_mtp_start_pos = 0;
    seq->batch_dflash2_count = 0;
    seq->batch_dflash2_start_pos = 0;
    seq->vision_spans.clear();
    seq->mrope_position_delta = 0;
    if (!matched_entry) {
      for (auto& c : seq->qsa_caches) c.num_compressed_groups = 0;
      seq->mtp_qsa_cache.num_compressed_groups = 0;
      if (!cfg_.ple_layer_ids.empty()) seq->ple_prev_tokens.assign(cfg_.ngram_size - 1u, cfg_.eos_token_id);
      LoomStatus zst = zero_seq_recurrent(stream_, *seq, num_linear_layers_, delta_bytes, conv_bytes, ple_conv_bytes);
      if (zst != LOOM_OK) return zst;
    }
  } else {
    seq = std::make_unique<Qwen4SeqState>();
    seq->seq_id = seq_id;
    seq->rng_seed = sampling::make_seq_seed(seq_id);
    seq->seq_len = 0;

    /* Allocate 30 Gated DeltaNet recurrent states [Hv, Dk, Dv] FP32 + conv states [conv_dim, K-1] BF16.
     * V2 Fast Path: borrow a fixed-address slot from RecurrentStatePool (0 cudaMalloc, O(1) Ping-Pong swap!). */
    const bool state_zeroed_at_alloc = !matched_entry;
    const int32_t init_cap = matched_entry ? std::max<int32_t>(2048, matched_entry->num_tokens) : 2048;
    if (v2_pools_active_ && rpool_.ready()) {
      seq->state_slot = rpool_.alloc_slot(stream_, /*zero_init=*/state_zeroed_at_alloc);
    }
    if (seq->state_slot > 0) {
      sync_seq_state_views(*seq);
      if (!cfg_.ple_layer_ids.empty()) seq->ple_prev_tokens.assign(cfg_.ngram_size - 1u, cfg_.eos_token_id);
    } else {
      seq->delta_states.resize(num_linear_layers_);
      seq->delta_conv_states.resize(num_linear_layers_);
      for (uint32_t i = 0; i < num_linear_layers_; ++i) {
        if (!seq->delta_states[i].alloc(delta_bytes, &vram_used_bytes_) ||
            !seq->delta_conv_states[i].alloc(conv_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
      if (!cfg_.ple_layer_ids.empty()) {
        seq->ple_prev_tokens.assign(cfg_.ngram_size - 1u, cfg_.eos_token_id);
        if (!seq->ple_conv_state.alloc(ple_conv_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
      }
      if (!matched_entry) {
        LoomStatus zst = zero_seq_recurrent(stream_, *seq, num_linear_layers_, delta_bytes, conv_bytes, ple_conv_bytes);
        if (zst != LOOM_OK) return zst;
      }
    }

    /* Allocate QSA KV & Indexer caches: V2 Fixed-Address ShuttleKvPool when available, else contiguous fallback. */
    LoomStatus st = LOOM_OK;
    if (v2_pools_active_ && kv_pool_.ready() && seq->state_slot > 0) {
      const int32_t rslot = kv_pool_.alloc_req_slot();
      if (rslot > 0) {
        seq->kv_req_slot = rslot;
        seq->uses_v2_kv = true;
        /* First attempt zero-copy L1/L2 Radix match across candidate prefix checkpoints (longest first!). */
        if (has_any_prefix_cand && prefix_block_hashes && num_prefix_blocks > 0) {
          const int32_t ps = kv_pool_.page_size();
          const int32_t max_rad_blks = std::min<int32_t>(static_cast<int32_t>(num_prefix_blocks),
                                                         kv_pool_.max_pages_per_seq());
          const int32_t radix_matched_pages =
              kv_pool_.match_prefix_l1(stream_, seq->kv_req_slot, prefix_block_hashes, max_rad_blks);
          for (Qwen4PrefixEntry* cand : candidate_entries) {
            const int32_t cand_pages = cand->num_tokens / ps;
            if (cand_pages <= radix_matched_pages) {
              /* Trim any extra matched pages beyond the GDN recurrent checkpoint boundary! */
              if (radix_matched_pages > cand_pages) {
                kv_pool_.release_pages_from(stream_, seq->kv_req_slot, cand_pages, /*retain_radix_pages=*/true);
              }
              matched_entry = cand;
              v2_kv_radix_matched = true;
              break;
            }
          }
          if (!v2_kv_radix_matched && radix_matched_pages > 0) {
            kv_pool_.release_pages_from(stream_, seq->kv_req_slot, 0, /*retain_radix_pages=*/true);
          }
        }
        const int32_t init_need = matched_entry ? std::max<int32_t>(16, matched_entry->num_tokens) : 16;
        const int32_t need_pages = (init_need + kv_pool_.page_size() - 1) / kv_pool_.page_size();
        if (v2_kv_radix_matched) {
          st = ensure_seq_qsa_capacity(*seq, init_need);
          if (st != LOOM_OK) {
            kv_pool_.free_req_slot(stream_, seq->kv_req_slot, true);
            seq->kv_req_slot = -1;
            seq->uses_v2_kv = false;
            v2_kv_radix_matched = false;
            if (matched_entry && matched_entry->v2_radix_only) matched_entry = nullptr;
          }
        } else if (need_pages <= kv_pool_.max_pages_per_seq() &&
                   kv_pool_.ensure_pages(stream_, seq->kv_req_slot, std::max<int32_t>(1, need_pages))) {
          st = ensure_seq_qsa_capacity(*seq, init_need);
          if (st != LOOM_OK) {
            kv_pool_.free_req_slot(stream_, seq->kv_req_slot, false);
            seq->kv_req_slot = -1;
            seq->uses_v2_kv = false;
          }
        } else {
          /* ShuttleKvPool pages temporarily exhausted or >max_pages_per_seq: fall back cleanly to contiguous/1M ShuttleKV! */
          kv_pool_.free_req_slot(stream_, seq->kv_req_slot, false);
          seq->kv_req_slot = -1;
          seq->uses_v2_kv = false;
        }
      }
    }
    if (!seq->uses_v2_kv) {
      if (matched_entry && matched_entry->v2_radix_only) {
        matched_entry = nullptr;
        for (Qwen4PrefixEntry* cand : candidate_entries) {
          if (!cand->v2_radix_only) {
            matched_entry = cand;
            break;
          }
        }
      }
      seq->qsa_caches.resize(num_full_layers_);
      st = ensure_seq_qsa_capacity(*seq, matched_entry ? std::max<int32_t>(2048, matched_entry->num_tokens) : init_cap);
      if (st != LOOM_OK) {
        return st;
      }
    }
    /* If a candidate radix-only prefix match fell back to cold start, ensure recurrent states are zeroed! */
    if (!matched_entry && !state_zeroed_at_alloc) {
      LoomStatus zst = zero_seq_recurrent(stream_, *seq, num_linear_layers_, delta_bytes, conv_bytes, ple_conv_bytes);
      if (zst != LOOM_OK) return zst;
    }

    /* Allocate per-sequence MTP QSA cache & last backbone hidden state when MTP drafter is enabled. */
    if (mtp_.enabled) {
      const size_t last_h_bytes = static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(uint16_t);
      if (!seq->last_backbone_h.alloc(last_h_bytes, &vram_used_bytes_) ||
          !seq->mtp_prefetched_h.alloc(last_h_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      const bool mtp_host_kv = (!seq->qsa_caches.empty() && seq->qsa_caches[0].kv_host_mapped);
      st = ensure_qsa_cache_capacity(seq->mtp_qsa_cache, 0, init_cap, mtp_host_kv);
      if (st != LOOM_OK) return st;
    }
    if (dflash2_.enabled) {
      st = ensure_dflash2_kv_capacity(*seq, std::min<int32_t>(init_cap + dflash2_.block_size, dflash2_max_ctx_len_));
      if (st != LOOM_OK) return st;
    }
  }

  if (prefix_cache_budget_bytes_ > 0 && prefix_block_hashes && num_prefix_blocks > 0) {
    if (matched_entry) {
      matched_entry->last_access_tick = ++prefix_cache_tick_;
      ++prefix_cache_hits_;
      prefix_cache_tokens_saved_ += static_cast<uint64_t>(matched_entry->num_tokens);
    } else {
      ++prefix_cache_misses_;
    }
  }
  if (matched_entry) {
    LoomStatus rst = restore_prefix_snapshot(*seq, *matched_entry, v2_kv_radix_matched);
    if (rst != LOOM_OK) return rst;
    if (out_matched_prefix_tokens) {
      *out_matched_prefix_tokens = static_cast<uint32_t>(matched_entry->num_tokens);
    }
  } else {
    if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  }
  pool_guard.armed = false;
  seqs_[seq_id] = std::move(seq);
  return LOOM_OK;
}

void Qwen4FlashModel::release_sequence(uint64_t seq_id, bool keep_as_prefix) {
  /* Drain any queued async GPU ops referencing this sequence's KV/state/prefetch buffers before freeing/recycling!
   * Track sync_ok strictly so a failed drain/sync NEVER snapshots potentially corrupted state into prefix cache! */
  bool sync_ok = true;
  if (rollback_inflight_ && rollback_stream_) {
    if (loom_cuda_stream_sync(rollback_stream_) != 0) sync_ok = false;
    rollback_inflight_ = false;
  }
  if (dflash2_commit_inflight_ && aux_stream_) {
    if (loom_cuda_stream_sync(aux_stream_) != 0) sync_ok = false;
    dflash2_commit_inflight_ = false;
  }
  if (l1_promote_inflight_ && h2d_stream_) {
    if (loom_cuda_stream_sync(h2d_stream_) != 0) sync_ok = false;
    l1_promote_inflight_ = false;
  }
  if (stream_) {
    if (loom_cuda_stream_sync(stream_) != 0) sync_ok = false;
  }
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return;
  const bool allow_prefix = keep_as_prefix && sync_ok && it->second && !it->second->corrupt &&
                            !it->second->has_vision();
  if (allow_prefix && prefix_cache_budget_bytes_ > 0) {
    (void)save_prefix_snapshot(*it->second);
  }
  if (it->second && it->second->uses_v2_kv && it->second->kv_req_slot > 0 && kv_pool_.ready()) {
    if (allow_prefix && it->second->seq_len >= kv_pool_.page_size() &&
        static_cast<int32_t>(it->second->token_history.size()) >= it->second->seq_len) {
      const int32_t nblk = it->second->seq_len / kv_pool_.page_size();
      const auto hashes = blocks::KvPrefixCache::compute_block_hashes(
          it->second->token_history.data(), static_cast<size_t>(nblk * kv_pool_.page_size()));
      if (!hashes.empty()) {
        kv_pool_.register_committed_pages(it->second->kv_req_slot, hashes.data(),
                                          static_cast<int32_t>(hashes.size()));
      }
    }
    kv_pool_.free_req_slot(stream_, it->second->kv_req_slot, /*retain_radix_pages=*/allow_prefix);
    it->second->kv_req_slot = -1;
    it->second->uses_v2_kv = false;
  }
  if (it->second) release_seq_rpool_slot(rpool_, *it->second);
  if (!v2_pools_active_ && !unified_memory_ && cuda_graph_enabled_ && recycled_seqs_.size() < 4u &&
      it->second && sync_ok && !it->second->corrupt && !it->second->qsa_caches.empty() &&
      it->second->qsa_caches[0].cap <= 8192 && !it->second->qsa_caches[0].kv_host_mapped) {
    it->second->vision_spans.clear();
    it->second->vision_spans.shrink_to_fit();
    it->second->mrope_position_delta = 0;
    recycled_seqs_.push_back(std::move(it->second));
  } else if (it->second && !unified_memory_) {
    /* Offload large contiguous host-mapped KV teardown (>= 256 MiB, e.g. 14 GiB at 1M ctx) to the
     * background reaper thread so release_sequence() returns in <2 ms with zero cudaFreeHost tail stall! */
    auto sum_host_cache = [](const Qwen4QsaSeqCache& c) -> uint64_t {
      uint64_t tot = 0;
      for (const DevBuf* b : {&c.k_cache, &c.v_cache, &c.k_sf_cache, &c.v_sf_cache, &c.idx_k_raw, &c.idx_k_grp}) {
        if (b->ptr && !b->borrowed && b->host_mapped) tot += b->bytes;
      }
      return tot;
    };
    uint64_t total_host_kv = sum_host_cache(it->second->mtp_qsa_cache);
    for (const auto& c : it->second->qsa_caches) total_host_kv += sum_host_cache(c);
    if (total_host_kv >= 256ULL * 1024ULL * 1024ULL) {
      std::vector<runtime::DevBuf::DetachedHostBuf> reap_batch;
      reap_batch.reserve(it->second->qsa_caches.size() * 4u + 6u);
      auto detach_cache = [&](Qwen4QsaSeqCache& c) {
        for (DevBuf* b : {&c.k_cache, &c.v_cache, &c.k_sf_cache, &c.v_sf_cache, &c.idx_k_raw, &c.idx_k_grp}) {
          if (b->ptr && !b->borrowed && b->host_mapped) {
            auto d = b->detach_host_mapped();
            if (d.host_ptr) reap_batch.push_back(d);
          }
        }
      };
      detach_cache(it->second->mtp_qsa_cache);
      for (auto& c : it->second->qsa_caches) detach_cache(c);
      enqueue_async_host_free(std::move(reap_batch));
    }
  }
  seqs_.erase(it);
  if (seqs_.empty()) {
    if (kv_pool_reclaimed_ || rpool_shrunk_for_long_ctx_) {
      restore_reclaimed_kv_pool();
    } else {
      release_qsa_l1_stage();
    }
  }
}

}  // namespace loom
