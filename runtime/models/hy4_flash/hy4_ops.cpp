#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace loom {

LoomStatus Hy4FlashModel::run_dense_linear(void* stream,
                            const void* a_bf16,
                            const DenseLinearWeight& w,
                            const void* bias_opt,
                            int32_t m,
                            int32_t n,
                            int32_t k,
                            float alpha,
                            float beta,
                            void* d_bf16) {
  if (w.is_fp8_block128()) {
    void* dequant_scratch = nullptr;
    /* Keep m <= 16 on exact small-M block-128 tiled arithmetic (preserves 0-ULP parity across mixed batches). */
    if (m > 16) {
      const size_t need_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
      if (scratch_.d_fp8_dequant.bytes < need_bytes) {
        if (!scratch_.d_fp8_dequant.alloc(need_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
      dequant_scratch = scratch_.d_fp8_dequant.ptr;
    }
    if (hy4_ops_->gemm_fp8_block128_bf16(stream, a_bf16, w.fp8.ptr, w.fp8_scales.ptr, bias_opt,
                                          m, n, k, alpha, beta, d_bf16, dequant_scratch) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (w.is_fp8()) {
    void* dequant_scratch = nullptr;
    if (m > 8) {
      const size_t need_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
      if (scratch_.d_fp8_dequant.bytes < need_bytes) {
        if (!scratch_.d_fp8_dequant.alloc(need_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
      dequant_scratch = scratch_.d_fp8_dequant.ptr;
    }
    if (hy4_ops_->gemm_fp8_w8a16_bf16(stream, a_bf16, w.fp8.ptr, static_cast<const float*>(w.fp8_scales.ptr), bias_opt, m, n, k, alpha, beta, d_bf16, dequant_scratch) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (loom_cuda_gemm_bf16(stream, a_bf16, w.bf16.ptr, bias_opt, m, n, k, alpha, beta, d_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_dual_q_kv_a_proj(void* stream,
                                const void* d_normed,
                                const Hy4LayerGpu& lg,
                                int32_t T,
                                int32_t q_rank,
                                int32_t kv_dim,
                                int32_t D,
                                void* d_q_a,
                                void* d_kv_a) {
  if (T >= 1 && T <= 32 && lg.q_a_proj.is_fp8() && lg.kv_a_proj.is_fp8()) {
    if (use_mxfp8_decode_ && (D & 127) == 0 &&
        scratch_.d_mxfp8_norm_fp8.ptr && scratch_.d_mxfp8_norm_ue.ptr &&
        static_cast<size_t>(T) * static_cast<size_t>(D) <= scratch_.d_mxfp8_norm_fp8.bytes) {
      if (hy4_ops_->quantize_bf16_to_mxfp8(stream, d_normed, T, D, scratch_.d_mxfp8_norm_fp8.ptr, scratch_.d_mxfp8_norm_ue.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (T <= 8) {
        if (hy4_ops_->gemm_mxfp8_decode_dual_bf16(stream, scratch_.d_mxfp8_norm_fp8.ptr, scratch_.d_mxfp8_norm_ue.ptr, lg.q_a_proj.fp8.ptr, static_cast<const float*>(lg.q_a_proj.fp8_scales.ptr), q_rank, d_q_a, lg.kv_a_proj.fp8.ptr, static_cast<const float*>(lg.kv_a_proj.fp8_scales.ptr), kv_dim, d_kv_a, T, D) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else {
        if (hy4_ops_->gemm_mxfp8_decode_bf16(stream, scratch_.d_mxfp8_norm_fp8.ptr, scratch_.d_mxfp8_norm_ue.ptr, lg.q_a_proj.fp8.ptr, static_cast<const float*>(lg.q_a_proj.fp8_scales.ptr), nullptr, T, q_rank, D, 1.0f, 0.0f, d_q_a) != 0 ||
            hy4_ops_->gemm_mxfp8_decode_bf16(stream, scratch_.d_mxfp8_norm_fp8.ptr, scratch_.d_mxfp8_norm_ue.ptr, lg.kv_a_proj.fp8.ptr, static_cast<const float*>(lg.kv_a_proj.fp8_scales.ptr), nullptr, T, kv_dim, D, 1.0f, 0.0f, d_kv_a) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      return LOOM_OK;
    }
    if (T <= 8) {
      if (hy4_ops_->gemm_fp8_w8a16_dual_bf16(stream, d_normed, lg.q_a_proj.fp8.ptr, static_cast<const float*>(lg.q_a_proj.fp8_scales.ptr), q_rank, d_q_a, lg.kv_a_proj.fp8.ptr, static_cast<const float*>(lg.kv_a_proj.fp8_scales.ptr), kv_dim, d_kv_a, T, D) != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    }
  }
  if (run_dense_linear(stream, d_normed, lg.q_a_proj, nullptr, T, q_rank, D, 1.0f, 0.0f, d_q_a) != LOOM_OK ||
      run_dense_linear(stream, d_normed, lg.kv_a_proj, nullptr, T, kv_dim, D, 1.0f, 0.0f, d_kv_a) != LOOM_OK) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_kv_b_q_abs(void* stream,
                          const void* d_q_ptr,
                          const Hy4LayerGpu& lg,
                          int32_t T,
                          void* d_q_abs_ptr) {
  const int32_t H = lg.num_heads;
  const int32_t NOPE = lg.qk_nope_dim;
  const int32_t QK = NOPE + lg.qk_rope_dim;
  const int32_t VDIM = lg.v_head_dim;
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  if (lg.kv_b_proj.is_fp8()) {
    void* dequant_scratch = nullptr;
    if (T > 8) {
      const size_t need_bytes = static_cast<size_t>(H) * KV_RANK * NOPE * sizeof(uint16_t);
      if (scratch_.d_fp8_dequant.bytes < need_bytes) {
        if (!scratch_.d_fp8_dequant.alloc(need_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
      }
      dequant_scratch = scratch_.d_fp8_dequant.ptr;
    }
    if (hy4_ops_->gemm_strided_batched_fp8_w8a16_bf16(stream, d_q_ptr, static_cast<int64_t>(H) * QK, QK, lg.kv_b_proj.w_uk_t_fp8.ptr, static_cast<const float*>(lg.kv_b_proj.w_uk_t_scales.ptr), T, KV_RANK, NOPE, H, d_q_abs_ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, dequant_scratch) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (hy4_ops_->gemm_strided_batched_bf16(stream, d_q_ptr, static_cast<int64_t>(H) * QK, QK, lg.kv_b_proj.bf16.ptr, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, false, T, KV_RANK, NOPE, H, d_q_abs_ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_kv_b_v_exp(void* stream,
                          const void* d_out_lat_ptr,
                          const Hy4LayerGpu& lg,
                          int32_t T,
                          void* d_attn_out_ptr) {
  const int32_t H = lg.num_heads;
  const int32_t NOPE = lg.qk_nope_dim;
  const int32_t VDIM = lg.v_head_dim;
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  if (lg.kv_b_proj.is_fp8()) {
    void* dequant_scratch = nullptr;
    if (T > 8) {
      const size_t need_bytes = static_cast<size_t>(H) * VDIM * KV_RANK * sizeof(uint16_t);
      if (scratch_.d_fp8_dequant.bytes < need_bytes) {
        if (!scratch_.d_fp8_dequant.alloc(need_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
      }
      dequant_scratch = scratch_.d_fp8_dequant.ptr;
    }
    if (hy4_ops_->gemm_strided_batched_fp8_w8a16_bf16(stream, d_out_lat_ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, lg.kv_b_proj.w_uv_fp8.ptr, static_cast<const float*>(lg.kv_b_proj.w_uv_scales.ptr), T, VDIM, KV_RANK, H, d_attn_out_ptr, static_cast<int64_t>(H) * VDIM, VDIM, dequant_scratch) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  const void* w_uv_ptr = static_cast<const uint8_t*>(lg.kv_b_proj.bf16.ptr) + static_cast<size_t>(NOPE) * KV_RANK * 2;
  if (hy4_ops_->gemm_strided_batched_bf16(stream, d_out_lat_ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, w_uv_ptr, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, true, T, VDIM, KV_RANK, H, d_attn_out_ptr, static_cast<int64_t>(H) * VDIM, VDIM) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::ensure_seq_kv(SeqState& seq, int32_t needed_len, int32_t chunk_t) {
  adopt_recycled_swa_ring(seq);
  /* Loom Shuttle Elastic L1 Check: proactively reclaim VRAM BOTH on initial HiSparse creation AND when
   * growing MXFP4 group keys + logical_to_slot up to 1M tokens (~262 MiB across 12 DSA layers)! */
  const bool need_new_hisparse = (seq.hisparse.size() != active_num_layers_);
  const bool need_new_swa = use_lowbit_kv_
                                ? (seq.swa_kv_mxfp8.size() != active_num_layers_ ||
                                   (cfg_.sliding_window > 0
                                        ? (seq.swa_ring_cap < ((cfg_.sliding_window + std::max<int32_t>(1024, chunk_t) + 15) & ~15))
                                        : (seq.swa_kv_cap < needed_len)))
                                : (seq.swa_kv_c.size() != active_num_layers_ || seq.swa_kv_cap < needed_len);

  uint64_t hisparse_grow_vram = 0;
  const int32_t ratio = std::max<int32_t>(1, cfg_.compressed_indexer_compress_ratio);
  const int32_t need_groups = std::max<int32_t>(0, needed_len) / ratio;
  uint64_t max_single_layer_grow = 0;
  if (needed_len > 0) {
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (layers_[l].is_swa) continue;
      const int32_t cur_hcap = (!need_new_hisparse && seq.hisparse[l].initialized()) ? seq.hisparse[l].host_cap() : 0;
      const int32_t cur_gcap = (!need_new_hisparse && seq.hisparse[l].initialized()) ? seq.hisparse[l].group_cap() : 0;
      uint64_t layer_delta = 0;
      if (needed_len > cur_hcap && use_lowbit_kv_) {
        const int32_t next_h = blocks::HiSparseKvPool::next_token_cap(cur_hcap, needed_len);
        layer_delta += static_cast<uint64_t>(next_h - cur_hcap) * sizeof(int32_t);
        max_single_layer_grow = std::max(max_single_layer_grow, static_cast<uint64_t>(next_h) * sizeof(int32_t));
      }
      if (need_groups > cur_gcap) {
        const int32_t next_g = blocks::HiSparseKvPool::next_group_cap(cur_gcap, need_groups);
        const uint64_t per_g = use_lowbit_kv_ ? (LOOM_IDX_MXFP4_DATA_BYTES + LOOM_IDX_MXFP4_SCALE_BYTES) : 256ULL;
        layer_delta += static_cast<uint64_t>(next_g - cur_gcap) * per_g;
        max_single_layer_grow = std::max(max_single_layer_grow, static_cast<uint64_t>(next_g) * per_g);
      }
      hisparse_grow_vram += layer_delta;
    }
    if (hisparse_grow_vram > 0) hisparse_grow_vram += max_single_layer_grow; /* transient copy headroom */
  }

  if (need_new_hisparse || need_new_swa || hisparse_grow_vram > 0) {
    drain_pending_promote();
    if (hisparse_grow_vram >= (32ULL << 20) && !recycled_swa_kv_mxfp8_.empty()) {
      if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
      release_recycled_swa_ring();
    }
    uint64_t est_kv_vram = hisparse_grow_vram;
    if (need_new_hisparse) {
      uint64_t n_dsa = 0;
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        if (!layers_[l].is_swa) ++n_dsa;
      }
      const uint64_t row_b = use_lowbit_kv_
                                 ? static_cast<uint64_t>(loom_mxfp8_kv_row_bytes(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim))
                                 : static_cast<uint64_t>(cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * 2ULL;
      const uint64_t miss_rows = static_cast<uint64_t>(std::min<int32_t>(hisparse_hot_capacity_, 4096));
      const uint64_t pref_rows = use_lowbit_kv_ ? 1024ULL : 0ULL;
      const uint64_t per_dsa =
          (static_cast<uint64_t>(hisparse_hot_capacity_) + miss_rows + pref_rows) * row_b + (2ULL * 1024 * 1024);
      est_kv_vram += std::max<uint64_t>(64ULL * 1024 * 1024, n_dsa * per_dsa);
    }
    if (need_new_swa) est_kv_vram += 64ULL * 1024 * 1024;
    shuttle_.ensure_l1_capacity(est_kv_vram, memory::ObjectClass::kKvBlock,
                                   expert_cache_, compute_stream_, &vram_used_bytes_);
  }

  /* 1. Initialize & pre-reserve HiSparse Long-Context KV Pools for DSA layers (O(1) GPU Hot KV + Host Pinned KV). */
  if (seq.hisparse.size() != active_num_layers_) {
    seq.hisparse.resize(active_num_layers_);
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (!layers_[l].is_swa) {
        if (!seq.hisparse[l].init(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                  hisparse_hot_capacity_, hisparse_threshold_,
                                  cfg_.compressed_indexer_compress_ratio, hisparse_group_budget_,
                                  &vram_used_bytes_, &host_kv_used_bytes_, use_lowbit_kv_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
    }
  }
  if (needed_len > 0) {
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (layers_[l].is_swa || !seq.hisparse[l].initialized()) continue;
      if (needed_len > seq.hisparse[l].host_cap() || need_groups > seq.hisparse[l].group_cap()) {
        if (!seq.hisparse[l].ensure_capacity(compute_stream_, needed_len)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
    }
    /* Note: SWA layer_graphs and model-level DSA pre/post graphs never capture HiSparse pointers. */
  }

  if (use_lowbit_kv_) {
    /* 2a. M9 OCP MXFP8 SWA Ring Buffer (fixed O(1) VRAM forever: window + 1024 = 2048 slots -> 35.6 MiB/seq!). */
    const size_t row_bytes = loom_mxfp8_kv_row_bytes(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim);
    if (cfg_.sliding_window > 0) {
      const int32_t need_ring = ((cfg_.sliding_window + std::max<int32_t>(1024, chunk_t) + 15) & ~15);
      if (seq.swa_ring_cap >= need_ring && seq.swa_kv_mxfp8.size() == active_num_layers_) {
        return LOOM_OK;
      }
      std::vector<DevBuf> new_ring(active_num_layers_);
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        if (!layers_[l].is_swa) continue;
        if (!new_ring[l].alloc(static_cast<size_t>(need_ring) * row_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
      /* Re-map live tail if an oversized chunk ever grows an active ring buffer (rare; default 1536 is fixed!). */
      if (seq.kv_len > 0 && seq.swa_ring_cap > 0 && seq.swa_kv_mxfp8.size() == active_num_layers_) {
        const int32_t live_n = std::min(seq.kv_len, seq.swa_ring_cap);
        const int32_t live_start = seq.kv_len - live_n;
        std::vector<uint8_t> tmp(static_cast<size_t>(live_n) * row_bytes);
        for (uint32_t l = 0; l < active_num_layers_; ++l) {
          if (!layers_[l].is_swa || !seq.swa_kv_mxfp8[l].ptr) continue;
          const int32_t old_slot0 = live_start % seq.swa_ring_cap;
          const int32_t os1 = std::min(live_n, seq.swa_ring_cap - old_slot0);
          const int32_t os2 = live_n - os1;
          bool d2h_ok = (loom_cuda_memcpy_d2h(compute_stream_, tmp.data(),
                                              static_cast<const uint8_t*>(seq.swa_kv_mxfp8[l].ptr) +
                                                  static_cast<size_t>(old_slot0) * row_bytes,
                                              static_cast<size_t>(os1) * row_bytes) == 0);
          if (d2h_ok && os2 > 0) {
            d2h_ok = (loom_cuda_memcpy_d2h(compute_stream_, tmp.data() + static_cast<size_t>(os1) * row_bytes,
                                           seq.swa_kv_mxfp8[l].ptr,
                                           static_cast<size_t>(os2) * row_bytes) == 0);
          }
          if (loom_cuda_stream_sync(compute_stream_) != 0 || !d2h_ok) {
            return LOOM_ERR_CUDA;
          }
          const int32_t new_slot0 = live_start % need_ring;
          const int32_t ns1 = std::min(live_n, need_ring - new_slot0);
          const int32_t ns2 = live_n - ns1;
          bool h2d_ok = (loom_cuda_memcpy_h2d(compute_stream_,
                                              static_cast<uint8_t*>(new_ring[l].ptr) +
                                                  static_cast<size_t>(new_slot0) * row_bytes,
                                              tmp.data(), static_cast<size_t>(ns1) * row_bytes) == 0);
          if (h2d_ok && ns2 > 0) {
            h2d_ok = (loom_cuda_memcpy_h2d(compute_stream_, new_ring[l].ptr,
                                           tmp.data() + static_cast<size_t>(ns1) * row_bytes,
                                           static_cast<size_t>(ns2) * row_bytes) == 0);
          }
          if (loom_cuda_stream_sync(compute_stream_) != 0 || !h2d_ok) {
            return LOOM_ERR_CUDA;
          }
        }
      } else if (seq.swa_ring_cap > 0 && compute_stream_) {
        (void)loom_cuda_stream_sync(compute_stream_);
      }
      seq.clear_graphs();
      seq.swa_kv_mxfp8 = std::move(new_ring);
      seq.swa_ring_cap = need_ring;
      seq.swa_kv_cap = need_ring;
      return LOOM_OK;
    }

    /* Non-sliding fallback (sliding_window == 0): linear MXFP8 buffer. */
    if (seq.swa_kv_cap >= needed_len && seq.swa_kv_mxfp8.size() == active_num_layers_) return LOOM_OK;
    const int32_t new_cap = (needed_len <= 2048)
                                ? std::max<int32_t>(needed_len, std::max<int32_t>(512, seq.swa_kv_cap * 2))
                                : ((needed_len + 255) & ~255);
    std::vector<DevBuf> new_mx(active_num_layers_);
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (!layers_[l].is_swa) continue;
      if (!new_mx[l].alloc(static_cast<size_t>(new_cap) * row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      if (seq.kv_len > 0 && l < seq.swa_kv_mxfp8.size() && seq.swa_kv_mxfp8[l].ptr) {
        if (loom_cuda_memcpy_d2d(compute_stream_, new_mx[l].ptr, seq.swa_kv_mxfp8[l].ptr,
                                 static_cast<size_t>(seq.kv_len) * row_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    if ((seq.kv_len > 0 || seq.swa_kv_cap > 0) && compute_stream_ &&
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    seq.clear_graphs();
    seq.swa_kv_mxfp8 = std::move(new_mx);
    seq.swa_ring_cap = 0;
    seq.swa_kv_cap = new_cap;
    return LOOM_OK;
  }

  /* 2b. BF16 SWA GPU KV buffers (when low-bit MXFP8 KV is disabled via overrides). */
  if (seq.swa_kv_cap >= needed_len && seq.swa_kv_c.size() == active_num_layers_) return LOOM_OK;
  const int32_t new_cap = (needed_len <= 2048)
                              ? std::max<int32_t>(needed_len, std::max<int32_t>(512, seq.swa_kv_cap * 2))
                              : ((needed_len + 255) & ~255);
  const size_t kvc_row_bytes = static_cast<size_t>(cfg_.kv_lora_rank) * 2;
  const size_t kpe_row_bytes = static_cast<size_t>(cfg_.qk_rope_head_dim) * 2;

  std::vector<DevBuf> new_kvc(active_num_layers_);
  std::vector<DevBuf> new_kpe(active_num_layers_);
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (!layers_[l].is_swa) continue;
    if (!new_kvc[l].alloc(static_cast<size_t>(new_cap) * kvc_row_bytes, &vram_used_bytes_) ||
        !new_kpe[l].alloc(static_cast<size_t>(new_cap) * kpe_row_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (seq.kv_len > 0 && l < seq.swa_kv_c.size() && seq.swa_kv_c[l].ptr) {
      if (loom_cuda_memcpy_d2d(compute_stream_, new_kvc[l].ptr, seq.swa_kv_c[l].ptr,
                               static_cast<size_t>(seq.kv_len) * kvc_row_bytes) != 0 ||
          loom_cuda_memcpy_d2d(compute_stream_, new_kpe[l].ptr, seq.swa_k_pe[l].ptr,
                               static_cast<size_t>(seq.kv_len) * kpe_row_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  if ((seq.kv_len > 0 || seq.swa_kv_cap > 0) && compute_stream_ &&
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  seq.clear_graphs();
  seq.swa_kv_c = std::move(new_kvc);
  seq.swa_k_pe = std::move(new_kpe);
  seq.swa_ring_cap = 0;
  seq.swa_kv_cap = new_cap;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::ensure_moe_gpu_scratch(int32_t rows, size_t need_sf_bytes) {
  auto& s = scratch_;
  const int32_t L_DIM = cfg_.routed_expert_hidden_size;
  const int32_t I_DIM = cfg_.moe_intermediate_size;
  const int32_t max_k = std::max(L_DIM, I_DIM);
  if (rows > s.moe_cap_rows) {
    if (s.moe_cap_rows > 0 && loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    const int32_t cap = std::max<int32_t>(rows, std::max<int32_t>(64, s.moe_cap_rows * 2));
    auto ok = [&](DevBuf& b, size_t n) { return b.alloc(n, &vram_used_bytes_); };
    if (!ok(s.d_moe_row_to_tok[0], static_cast<size_t>(cap) * 4) ||
        !ok(s.d_moe_row_to_tok[1], static_cast<size_t>(cap) * 4) ||
        !ok(s.d_moe_row_weights[0], static_cast<size_t>(cap) * 4) ||
        !ok(s.d_moe_row_weights[1], static_cast<size_t>(cap) * 4) ||
        !ok(s.d_moe_x, static_cast<size_t>(cap) * L_DIM * 2) ||
        !ok(s.d_moe_g, static_cast<size_t>(cap) * I_DIM * 2) ||
        !ok(s.d_moe_u, static_cast<size_t>(cap) * I_DIM * 2) ||
        !ok(s.d_moe_mid, static_cast<size_t>(cap) * I_DIM * 2) ||
        !ok(s.d_moe_down, static_cast<size_t>(cap) * L_DIM * 2) ||
        !ok(s.d_moe_q, static_cast<size_t>(cap) * (max_k / 2)) ||
        !ok(s.d_moe_x_scales, static_cast<size_t>(cap) * sizeof(float)) ||
        !ok(s.d_moe_mid_scales, static_cast<size_t>(cap) * sizeof(float))) {
      return LOOM_ERR_OOM_VRAM;
    }
    s.h_gpu_row_to_tok[0].ensure(static_cast<size_t>(cap) * 4);
    s.h_gpu_row_to_tok[1].ensure(static_cast<size_t>(cap) * 4);
    s.h_gpu_row_weights[0].ensure(static_cast<size_t>(cap) * 4);
    s.h_gpu_row_weights[1].ensure(static_cast<size_t>(cap) * 4);
    s.moe_cap_rows = cap;
  }
  if (need_sf_bytes > s.moe_cap_sf_bytes) {
    if (s.moe_cap_sf_bytes > 0 && loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    const size_t cap_sf = std::max<size_t>(need_sf_bytes, std::max<size_t>(262144ULL, s.moe_cap_sf_bytes * 2));
    if (!s.d_moe_sf.alloc(cap_sf, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    s.moe_cap_sf_bytes = cap_sf;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::ensure_head_scratch(int32_t M_head) {
  if (scratch_.head_cap_t >= M_head) return LOOM_OK;
  if (scratch_.head_cap_t > 0 && compute_stream_) {
    (void)loom_cuda_stream_sync(compute_stream_);
  }
  const int32_t cap = std::max<int32_t>(M_head, std::max<int32_t>(8, scratch_.head_cap_t * 2));
  const int32_t D = cfg_.hidden_size;
  auto& s = scratch_;
  auto ok = [&](DevBuf& b, size_t n) { return b.alloc(n, &vram_used_bytes_); };
  if (!ok(s.d_head_out, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_final_norm, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_logits, static_cast<size_t>(cap) * cfg_.vocab_size * sizeof(float)) ||
      !ok(s.d_next_tok, std::max<size_t>(static_cast<size_t>(cap) * sizeof(int32_t), 64ULL)) ||
      !ok(s.d_sample_topk_ids, static_cast<size_t>(cap) * 64ULL * sizeof(int32_t)) ||
      !ok(s.d_sample_topk_vals, static_cast<size_t>(cap) * 64ULL * sizeof(float))) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (!s.d_head_flag_mapped.ptr && !shuttle_.hw().unified_memory &&
      loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
    if (s.d_next_tok_mapped.alloc_host_mapped(64ULL, nullptr) &&
        s.d_head_flag_mapped.alloc_host_mapped(64ULL, nullptr)) {
      std::memset(s.d_head_flag_mapped.host_ptr, 0, 64ULL);
      head_signal_seq_ = 0u;
    } else {
      s.d_next_tok_mapped.reset();
      s.d_head_flag_mapped.reset();
    }
  }
  s.h_next_tok.ensure(static_cast<size_t>(cap) * sizeof(int32_t));
  s.h_logits.ensure(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
  s.h_sample_topk_ids.ensure(static_cast<size_t>(cap) * 64ULL * sizeof(int32_t));
  s.h_sample_topk_vals.ensure(static_cast<size_t>(cap) * 64ULL * sizeof(float));
  s.head_cap_t = cap;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::ensure_scratch(int32_t T) {
  if (scratch_.cap_t >= T) return LOOM_OK;
  /* Audit Round 14: drain compute_stream_ & invalidate all per-seq piecewise CUDA Graphs BEFORE
   * reallocating scratch_ GPU buffers (prevents ABA pointer-reuse UAF across all 50 scratch buffers!). */
  if (scratch_.cap_t > 0) {
    if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
    if (aux_stream_) (void)loom_cuda_stream_sync(aux_stream_);
    invalidate_all_seq_graphs();
  }
  const int32_t cap = std::max<int32_t>(T, std::max<int32_t>(64, scratch_.cap_t * 2));
  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  const int32_t max_h = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads);
  const int32_t qk_dim = cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim;
  const int32_t v_dim = std::max(cfg_.v_head_dim, cfg_.swa_v_head_dim);
  const int32_t max_inter = std::max(cfg_.intermediate_size, cfg_.moe_intermediate_size);
  const int32_t max_k = std::max(D, max_inter);
  const int32_t eng_cols = engram_hasher_.initialized() ? engram_hasher_.num_hash_cols() : 16;
  const int32_t eng_hd = cfg_.engram_n_embed_per_ngram / std::max(1, cfg_.engram_n_head_per_ngram);
  const bool is_bf16_engram = std::any_of(layers_.begin(), layers_.end(), [](const Hy4LayerGpu& layer) {
    return layer.engram.present && layer.engram.host_view->weight_dtype == blocks::SafetensorDType::kBF16;
  });
  const size_t max_sf = std::max(loom_cuda_nvfp4_sf_bytes(cap, D), loom_cuda_nvfp4_sf_bytes(cap, max_inter));
  const int32_t idx_h = cfg_.compressed_indexer_num_attention_heads;
  const int32_t idx_topk_w = (hisparse_group_budget_ + 1) * std::max(1, cfg_.compressed_indexer_compress_ratio);
  const bool alloc_vision_scratch = vision_scratch_activated_;

  auto& s = scratch_;
  /* Invalidate cap_t BEFORE destructive reallocation so a mid-growth OOM can never leave a stale capacity! */
  s.cap_t = 0;
  auto ok = [&](DevBuf& b, size_t n) { return b.alloc(n, &vram_used_bytes_); };
  if (!ok(s.d_token_ids, static_cast<size_t>(cap) * 4) ||
      !ok(s.d_positions, static_cast<size_t>(cap) * 4) ||
      (alloc_vision_scratch && !alloc_vision_scratch_buffers(cap)) ||
      !ok(s.d_step_pos_kvlen, 4 * sizeof(int32_t)) ||
      !ok(s.d_residual, static_cast<size_t>(cap) * HC * D * 2) ||
      !ok(s.d_residual_tmp, static_cast<size_t>(cap) * HC * D * 2) ||
      !ok(s.d_hidden, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_normed, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_post_gates, static_cast<size_t>(cap) * HC * 4) ||
      !ok(s.d_eng_fp8, static_cast<size_t>(cap) * eng_cols * eng_hd * (is_bf16_engram ? 2u : 1u)) ||
      !ok(s.d_eng_scale, static_cast<size_t>(cap) * eng_cols * 2) ||
      !ok(s.d_eng_lmask, static_cast<size_t>(cap) * eng_cols) ||
      !ok(s.d_eng_tlive, static_cast<size_t>(cap)) ||
      !ok(s.d_eng_norm, static_cast<size_t>(cap) * eng_cols * eng_hd * 2) ||
      !ok(s.d_eng_proj, static_cast<size_t>(cap) * (HC + 1) * D * 2) ||
      !ok(s.d_q_a, static_cast<size_t>(cap) * cfg_.q_lora_rank * 2) ||
      !ok(s.d_q_c, static_cast<size_t>(cap) * cfg_.q_lora_rank * 2) ||
      !ok(s.d_q, static_cast<size_t>(cap) * max_h * qk_dim * 2) ||
      !ok(s.d_kv_a, static_cast<size_t>(cap) * (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * 2) ||
      !ok(s.d_new_kv_c, static_cast<size_t>(cap) * cfg_.kv_lora_rank * 2) ||
      !ok(s.d_new_k_pe, static_cast<size_t>(cap) * cfg_.qk_rope_head_dim * 2) ||
      !ok(s.d_new_kv_mxfp8,
          static_cast<size_t>(cap) * loom_mxfp8_kv_row_bytes(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim)) ||
      !ok(s.d_q_abs, static_cast<size_t>(cap) * max_h * cfg_.kv_lora_rank * 2) ||
      !ok(s.d_out_lat, static_cast<size_t>(cap) * max_h * cfg_.kv_lora_rank * 2) ||
      !ok(s.d_attn_out, static_cast<size_t>(cap) * max_h * v_dim * 2) ||
      !ok(s.d_attn_gate, static_cast<size_t>(cap) * max_h * v_dim * 2) ||
      !ok(s.d_o_out, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_idx_tok_k, static_cast<size_t>(cap) * 128 * 2) ||
      !ok(s.d_idx_tok_k_norm, static_cast<size_t>(cap) * 128 * 2) ||
      !ok(s.d_idx_raw_groups, static_cast<size_t>(cap + 16) * 128 * 2) ||
      (!alloc_vision_scratch && !ok(s.d_idx_grp_pos, static_cast<size_t>(cap + 4) * 4ULL)) ||
      !ok(s.d_idx_q, static_cast<size_t>(cap) * idx_h * 128 * 2) ||
      !ok(s.d_idx_hw, static_cast<size_t>(cap) * idx_h * 4) ||
      !ok(s.d_idx_topk_log, static_cast<size_t>(cap) * idx_topk_w * 4) ||
      !ok(s.d_mlp_g, static_cast<size_t>(cap) * max_inter * 2) ||
      !ok(s.d_mlp_u, static_cast<size_t>(cap) * max_inter * 2) ||
      !ok(s.d_mlp_mid, static_cast<size_t>(cap) * max_inter * 2) ||
      !ok(s.d_nvfp4_q, static_cast<size_t>(cap) * (max_k / 2)) ||
      !ok(s.d_nvfp4_sf, max_sf) ||
      !ok(s.d_router_logits, static_cast<size_t>(cap) * cfg_.n_routed_experts * 4) ||
      !ok(s.d_topk_ids, static_cast<size_t>(cap) * cfg_.num_experts_per_tok * 4) ||
      !ok(s.d_topk_weights, static_cast<size_t>(cap) * cfg_.num_experts_per_tok * 4) ||
      !ok(s.d_x_lat, static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * 2) ||
      !ok(s.d_routed_lat_f32, static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * 4) ||
      !ok(s.d_routed_lat_f64, static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * 8) ||
      !ok(s.d_cpu_lat_f64, static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * 8) ||
      !ok(s.d_routed_lat_bf16, static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * 2) ||
      !ok(s.d_shared_out, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_mlp_out, static_cast<size_t>(cap) * D * 2) ||
      !ok(s.d_mxfp8_norm_fp8, 32ULL * static_cast<size_t>(D)) ||
      !ok(s.d_mxfp8_norm_ue, 32ULL * static_cast<size_t>((D + 31) / 32)) ||
      !ok(s.d_mxfp8_tmp_fp8, 32ULL * static_cast<size_t>(std::max(max_k, max_h * v_dim))) ||
      !ok(s.d_mxfp8_tmp_ue, 32ULL * static_cast<size_t>((std::max(max_k, max_h * v_dim) + 31) / 32))) {
    return LOOM_ERR_OOM_VRAM;
  }

  s.h_x_lat.ensure(static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * sizeof(uint16_t));
  s.h_topk_ids.ensure(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(int32_t));
  s.h_topk_weights.ensure(static_cast<size_t>(cap) * cfg_.num_experts_per_tok * sizeof(float));
  s.h_routed_lat_f32.ensure(static_cast<size_t>(cap) * cfg_.routed_expert_hidden_size * sizeof(double));
  s.h_step_tokens.ensure(static_cast<size_t>(cap) * sizeof(int32_t));
  s.h_step_positions.ensure(static_cast<size_t>(cap) * sizeof(int32_t));
  s.h_step_pos_kvlen.ensure(4 * sizeof(int32_t));
  if (s.d_tree_idx_tok_k.size() != active_num_layers_) {
    s.d_tree_idx_tok_k.resize(active_num_layers_);
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (l < layers_.size() && !layers_[l].is_swa) {
        if (!ok(s.d_tree_idx_tok_k[l], 8ULL * 128ULL * 2ULL)) return LOOM_ERR_OOM_VRAM;
      }
    }
  }
  if (!s.d_dec_router_pkt.ptr) {
    auto align256 = [](size_t v) { return (v + 255ULL) & ~255ULL; };
    const size_t ids_bytes = align256(8ULL * static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(int32_t));
    const size_t wts_bytes = align256(8ULL * static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(float));
    const size_t next_ids_bytes = align256(8ULL * static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(int32_t));
    const size_t xlat_bytes = align256(8ULL * static_cast<size_t>(cfg_.routed_expert_hidden_size) * 2ULL);
    s.dec_pkt_wts_off = ids_bytes;
    s.dec_pkt_next_ids_off = ids_bytes + wts_bytes;
    s.dec_pkt_xlat_off = ids_bytes + wts_bytes + next_ids_bytes;
    const size_t pkt_total = s.dec_pkt_xlat_off + xlat_bytes;
    if (!ok(s.d_dec_router_pkt, pkt_total)) return LOOM_ERR_OOM_VRAM;
    s.h_dec_router_pkt.ensure(pkt_total);
    if (!s.d_router_flag_mapped.ptr && !shuttle_.hw().unified_memory &&
        loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
      if (s.d_dec_router_pkt_mapped.alloc_host_mapped(pkt_total, nullptr) &&
          s.d_router_flag_mapped.alloc_host_mapped(64ULL, nullptr)) {
        std::memset(s.d_router_flag_mapped.host_ptr, 0, 64ULL);
        router_signal_seq_ = 0u;
      } else {
        s.d_dec_router_pkt_mapped.reset();
        s.d_router_flag_mapped.reset();
      }
    }
  }
  const int32_t kv_pred_w = (hisparse_group_budget_ + 1) * std::max(1, cfg_.compressed_indexer_compress_ratio);
  s.h_kv_pred_topk.ensure(8ULL * static_cast<size_t>(kv_pred_w) * sizeof(int32_t));
  s.cap_t = cap;
  return ensure_head_scratch(std::max<int32_t>(8, static_cast<int32_t>(caps_.max_draft_k) + 1));
}

uint64_t Hy4FlashModel::vision_scratch_vram_bytes(int32_t cap) const {
  if (cap <= 0) return 0ULL;
  const uint64_t c = static_cast<uint64_t>(cap);
  return c * 4ULL + c * 12ULL + (c + 4ULL) * 12ULL;
}

bool Hy4FlashModel::alloc_vision_scratch_buffers(int32_t cap) {
  auto& s = scratch_;
  auto ok = [&](DevBuf& b, size_t n) { return b.alloc(n, &vram_used_bytes_); };
  if (!ok(s.d_rope_positions, static_cast<size_t>(cap) * 4ULL) ||
      !ok(s.d_mrope_positions, static_cast<size_t>(cap) * 3ULL * 4ULL) ||
      !ok(s.d_idx_grp_pos, static_cast<size_t>(cap + 4) * 3ULL * 4ULL)) {
    return false;
  }
  s.h_step_rope_positions.ensure(static_cast<size_t>(cap) * sizeof(int32_t));
  s.h_step_mrope_positions.ensure(static_cast<size_t>(cap) * 3ULL * sizeof(int32_t));
  return true;
}

LoomStatus Hy4FlashModel::ensure_vision_scratch() {
  if (vision_scratch_activated_) return LOOM_OK;
  if (scratch_.cap_t > 0) {
    if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
    if (aux_stream_) (void)loom_cuda_stream_sync(aux_stream_);
    invalidate_all_seq_graphs();
    const int32_t cap = scratch_.cap_t;
    if (!alloc_vision_scratch_buffers(cap)) {
      scratch_.d_rope_positions.reset();
      scratch_.d_mrope_positions.reset();
      scratch_.d_idx_grp_pos.reset();
      scratch_.cap_t = 0;
      set_last_error_detail("insufficient GPU VRAM for multimodal MRoPE position scratch");
      return LOOM_ERR_OOM_VRAM;
    }
  }
  vision_scratch_activated_ = true;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::save_seq_dfly_state(SeqState& seq, int32_t source_head_row, int32_t source_topk_row) {
  if (!dfly_drafter_.loaded()) return LOOM_OK;
  const int32_t D = cfg_.hidden_size;
  const size_t hidden_bytes = static_cast<size_t>(D) * 2;
  if (!seq.last_target_hidden.alloc(hidden_bytes, &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  const void* src_h = static_cast<const uint8_t*>(scratch_.d_final_norm.ptr) +
                      static_cast<size_t>(source_head_row) * hidden_bytes;
  if (loom_cuda_memcpy_d2d(compute_stream_, seq.last_target_hidden.ptr, src_h, hidden_bytes) != 0) {
    return LOOM_ERR_CUDA;
  }
  seq.has_last_target_hidden = true;

  const int32_t n_dfly = dfly_drafter_.num_layers();
  if (source_topk_row < 0) {
    seq.dfly_hist_topk_valid = false;
    return LOOM_OK;
  }
  if (n_dfly > 0 && static_cast<int32_t>(scratch_.dfly_step_topk_captured.size()) == n_dfly) {
    bool all_captured = true;
    for (int32_t di = 0; di < n_dfly; ++di) {
      if (!scratch_.dfly_step_topk_captured[static_cast<size_t>(di)]) {
        all_captured = false;
        break;
      }
    }
    if (all_captured && source_topk_row >= 0 && source_topk_row < scratch_.dfly_step_topk_rows) {
      const int32_t R = std::max(1, cfg_.compressed_indexer_compress_ratio);
      const int32_t topk_w = (hisparse_group_budget_ + 1) * R;
      const size_t row_bytes = static_cast<size_t>(topk_w) * sizeof(int32_t);
      if (static_cast<int32_t>(seq.dfly_hist_topk.size()) != n_dfly) {
        seq.dfly_hist_topk.resize(static_cast<size_t>(n_dfly));
      }
      for (int32_t di = 0; di < n_dfly; ++di) {
        if (!seq.dfly_hist_topk[static_cast<size_t>(di)].alloc(row_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
        const void* src_tk = static_cast<const uint8_t*>(scratch_.d_dfly_step_topk[static_cast<size_t>(di)].ptr) +
                             static_cast<size_t>(source_topk_row) * row_bytes;
        if (loom_cuda_memcpy_d2d(compute_stream_, seq.dfly_hist_topk[static_cast<size_t>(di)].ptr,
                                 src_tk, row_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      seq.dfly_hist_topk_valid = true;
    }
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_nvfp4_linear_gpu(void* stream,
                                const void* x_bf16,
                                int32_t m,
                                const Nvfp4GpuWeight& w,
                                void* out_bf16) {
  if (hy4_ops_->quantize_bf16_to_nvfp4(stream, x_bf16, m, w.in_k, w.input_scale, scratch_.d_nvfp4_q.ptr, scratch_.d_nvfp4_sf.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  const float alpha = w.input_scale * w.weight_scale_2;
  if (hy4_ops_->nvfp4_gemm(stream, scratch_.d_nvfp4_q.ptr, scratch_.d_nvfp4_sf.ptr, w.weight.ptr, w.scale_swizzled.ptr, m, w.out_n, w.in_k, alpha, out_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_nvfp4_mlp_gpu(void* stream,
                             const void* x_bf16,
                             int32_t m,
                             const Nvfp4GpuWeight& gate_w,
                             const Nvfp4GpuWeight& up_w,
                             const Nvfp4GpuWeight& down_w,
                             float swiglu_limit,
                             void* out_bf16) {
  auto& s = scratch_;
  const int32_t D = gate_w.in_k;
  const int32_t I = gate_w.out_n;
  const size_t x_bytes = static_cast<size_t>(m) * static_cast<size_t>(D) * sizeof(uint16_t);
  if (use_decode_nvfp4_moe_ && m >= 1 && m <= 8 &&
      ((D & 15) == 0) && ((I & 15) == 0) &&
      s.d_mlp_g.bytes >= x_bytes && s.d_mlp_u.bytes >= x_bytes) {
    if (loom::runtime::call_desc(hy4_ops_->nvfp4_mlp_small_m, stream, LoomNvfp4MlpSmallMDesc{.x_bf16 = x_bf16, .m = m, .hidden_dim = D, .inter_dim = I, .gate_w = gate_w.weight.ptr, .gate_sf = gate_w.scale_swizzled.ptr, .gate_input_scale = gate_w.input_scale, .gate_alpha = gate_w.input_scale * gate_w.weight_scale_2, .up_w = up_w.weight.ptr, .up_sf = up_w.scale_swizzled.ptr, .up_input_scale = up_w.input_scale, .up_alpha = up_w.input_scale * up_w.weight_scale_2, .down_w = down_w.weight.ptr, .down_sf = down_w.scale_swizzled.ptr, .down_input_scale = down_w.input_scale, .down_alpha = down_w.input_scale * down_w.weight_scale_2, .swiglu_limit = swiglu_limit, .scratch_x_q_bf16 = s.d_mlp_g.ptr, .scratch_x_q_up_bf16 = s.d_mlp_u.ptr, .scratch_mid_bf16 = s.d_mlp_mid.ptr, .out_bf16 = out_bf16}) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  LoomStatus sst = run_nvfp4_linear_gpu(stream, x_bf16, m, gate_w, s.d_mlp_g.ptr);
  if (sst != LOOM_OK) return sst;
  sst = run_nvfp4_linear_gpu(stream, x_bf16, m, up_w, s.d_mlp_u.ptr);
  if (sst != LOOM_OK) return sst;
  if (loom_cuda_swiglu_bf16(stream, s.d_mlp_g.ptr, s.d_mlp_u.ptr,
                            static_cast<int64_t>(m) * I, swiglu_limit, s.d_mlp_mid.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  return run_nvfp4_linear_gpu(stream, s.d_mlp_mid.ptr, m, down_w, out_bf16);
}

LoomStatus Hy4FlashModel::run_mlp_gpu(void* stream,
                                      const void* x_bf16,
                                      int32_t m,
                                      const Nvfp4GpuWeight& gate_nv,
                                      const Nvfp4GpuWeight& up_nv,
                                      const Nvfp4GpuWeight& down_nv,
                                      const DenseLinearWeight& gate_lin,
                                      const DenseLinearWeight& up_lin,
                                      const DenseLinearWeight& down_lin,
                                      float swiglu_limit,
                                      void* out_bf16) {
  const bool nvfp4 = gate_nv.weight.ptr != nullptr;
  if ((up_nv.weight.ptr != nullptr) != nvfp4 || (down_nv.weight.ptr != nullptr) != nvfp4) {
    return LOOM_ERR_INVALID_ARG;
  }
  if (nvfp4) {
    if (gate_nv.in_k <= 0 || gate_nv.out_n <= 0 ||
        up_nv.in_k != gate_nv.in_k || up_nv.out_n != gate_nv.out_n ||
        down_nv.in_k != gate_nv.out_n || down_nv.out_n != gate_nv.in_k) return LOOM_ERR_INVALID_ARG;
    return run_nvfp4_mlp_gpu(stream, x_bf16, m, gate_nv, up_nv, down_nv, swiglu_limit, out_bf16);
  }
  auto& s = scratch_;
  const int32_t D = gate_lin.in_k;
  const int32_t I = gate_lin.out_n;
  if (D <= 0 || I <= 0 || up_lin.in_k != D || up_lin.out_n != I ||
      down_lin.in_k != I || down_lin.out_n != D) {
    return LOOM_ERR_INVALID_ARG;
  }
  LoomStatus sst = run_dense_linear(stream, x_bf16, gate_lin, nullptr, m, I, D, 1.0f, 0.0f, s.d_mlp_g.ptr);
  if (sst != LOOM_OK) return sst;
  sst = run_dense_linear(stream, x_bf16, up_lin, nullptr, m, I, D, 1.0f, 0.0f, s.d_mlp_u.ptr);
  if (sst != LOOM_OK) return sst;
  if (loom_cuda_swiglu_bf16(stream, s.d_mlp_g.ptr, s.d_mlp_u.ptr,
                            static_cast<int64_t>(m) * I, swiglu_limit, s.d_mlp_mid.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  return run_dense_linear(stream, s.d_mlp_mid.ptr, down_lin, nullptr, m, D, I, 1.0f, 0.0f, out_bf16);
}

LoomStatus Hy4FlashModel::ensure_sparse_prefill_kv_buf(int32_t new_kv, const blocks::HiSparseKvPool& hpool) {
  auto& s = scratch_;
  if (new_kv <= s.sparse_prefill_kv_cap) return LOOM_OK;
  const int32_t ncap = std::min<int32_t>(32768, std::max<int32_t>(new_kv, s.sparse_prefill_kv_cap * 2));
  if (s.sparse_prefill_kv_cap > 0) loom_cuda_stream_sync(compute_stream_);
  bool alloc_ok = false;
  if (use_lowbit_kv_) {
    alloc_ok = s.d_sparse_prefill_kv_mxfp8.alloc(
        static_cast<size_t>(ncap) * hpool.mxfp8_row_bytes(), &vram_used_bytes_);
  } else {
    alloc_ok = s.d_sparse_prefill_kv_c.alloc(static_cast<size_t>(ncap) * cfg_.kv_lora_rank * 2, &vram_used_bytes_) &&
               s.d_sparse_prefill_k_pe.alloc(static_cast<size_t>(ncap) * cfg_.qk_rope_head_dim * 2, &vram_used_bytes_);
  }
  if (alloc_ok) {
    s.sparse_prefill_kv_cap = ncap;
  }
  return LOOM_OK;
}

LoomVisionConfig Hy4FlashModel::vision_config() const {
  LoomVisionConfig out{};
  out.struct_size = LOOM_VISION_CONFIG_V1_SIZE;
  out.image_start_token_id = -1;
  out.image_end_token_id = -1;
  out.image_token_id = -1;
  if (!vision_encoder_.loaded()) {
    out.enabled = 0u;
    return out;
  }
  const auto& vc = vision_encoder_.config();
  out.enabled = 1u;
  out.patch_size = static_cast<uint32_t>(vc.patch_size);
  out.merge_size = static_cast<uint32_t>(vc.spatial_merge_size);
  out.min_pixels = static_cast<uint32_t>(vc.min_pixels);
  out.max_pixels = static_cast<uint32_t>(vc.max_pixels);
  out.use_image_newline = vc.use_image_newline_token ? 1u : 0u;
  out.image_start_token_id = vc.image_start_token_id;
  out.image_end_token_id = vc.image_end_token_id;
  out.image_token_id = vc.image_token_id;
  return out;
}

LoomStatus Hy4FlashModel::set_sequence_images(uint64_t seq_id,
                                              const LoomImageInput* images,
                                              uint32_t num_images) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
  SeqState& seq = it->second;
  if (seq.corrupt) return LOOM_ERR_SEQ_CORRUPT;
  if (!sequence_is_at_start(seq_id)) return LOOM_ERR_INVALID_ARG;

  if (num_images == 0u) {
    seq.vision_spans.clear();
    seq.mrope_position_delta = 0;
    return LOOM_OK;
  }
  if (!images) return LOOM_ERR_INVALID_ARG;
  if (!vision_encoder_.loaded()) return LOOM_ERR_UNSUPPORTED_MODEL;

  const auto& vcfg = vision_encoder_.config();
  uint64_t prev_end = 0;
  uint64_t max_vit_vram = 0;
  std::vector<vision::Hy4VisionImageGeometry> geoms(num_images);
  for (uint32_t i = 0; i < num_images; ++i) {
    const auto& img = images[i];
    if (!img.rgb_bytes || img.width == 0u || img.height == 0u || img.num_tokens == 0u) {
      return LOOM_ERR_INVALID_ARG;
    }
    const uint64_t span_begin = img.token_offset;
    const uint64_t span_end = span_begin + static_cast<uint64_t>(img.num_tokens);
    if (i > 0u && span_begin < prev_end) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (span_end > static_cast<uint64_t>(caps_.max_context_len) ||
        span_end > static_cast<uint64_t>(INT32_MAX)) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (!vision::Hy4VisionEncoder::compute_image_geometry(img.width, img.height, vcfg, geoms[i]) ||
        geoms[i].num_tokens != static_cast<int32_t>(img.num_tokens)) {
      return LOOM_ERR_INVALID_ARG;
    }
    max_vit_vram = std::max(max_vit_vram, vision_encoder_.estimate_transient_vram_bytes(geoms[i]));
    prev_end = span_end;
  }

  const uint64_t scratch_growth_vram =
      (!vision_scratch_activated_ && scratch_.cap_t > 0) ? vision_scratch_vram_bytes(scratch_.cap_t) : 0ULL;
  const uint64_t need_vram = max_vit_vram + scratch_growth_vram;

  drain_pending_promote();
  if (need_vram > 0u) {
    shuttle_.ensure_l1_capacity(need_vram, memory::ObjectClass::kScratch,
                                expert_cache_, compute_stream_, &vram_used_bytes_);
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0 && total_vram > 0u && free_vram < need_vram) {
      set_last_error_detail("insufficient free GPU VRAM for transient vision encoder workspace");
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (LoomStatus vs = ensure_vision_scratch(); vs != LOOM_OK) {
    return vs;
  }

  std::vector<SeqState::VisionSpan> new_spans;
  new_spans.reserve(num_images);
  int32_t delta = 0;
  for (uint32_t i = 0; i < num_images; ++i) {
    const auto& img = images[i];
    SeqState::VisionSpan sp{};
    sp.token_offset = static_cast<int32_t>(img.token_offset);
    sp.num_tokens = static_cast<int32_t>(img.num_tokens);
    vision::Hy4VisionImageGeometry geom{};
    const LoomStatus est = vision_encoder_.encode_image(
        compute_stream_, img.rgb_bytes, img.width, img.height, hy4_ops_, sp.embeddings_bf16, geom);
    if (est != LOOM_OK) return est;
    if (geom.num_tokens != sp.num_tokens ||
        sp.embeddings_bf16.size() != static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(cfg_.hidden_size)) {
      return LOOM_ERR_INTERNAL;
    }
    sp.grid_rows = geom.token_rows;
    sp.grid_cols = geom.token_cols;
    delta += std::max(sp.grid_rows, sp.grid_cols) - sp.num_tokens;
    new_spans.push_back(std::move(sp));
  }

  seq.vision_spans = std::move(new_spans);
  seq.mrope_position_delta = delta;
  return LOOM_OK;
}

void Hy4FlashModel::prepare_step_mrope_positions(const SeqState& seq,
                                                 const int32_t* h_pos,
                                                 int32_t T,
                                                 int32_t out_off,
                                                 bool& out_use_mrope) {
  auto* h_rope = scratch_.h_step_rope_positions.as<int32_t>() + out_off;
  auto* h_mrope = scratch_.h_step_mrope_positions.as<int32_t>() + static_cast<size_t>(out_off) * 3ULL;
  if (seq.has_vision()) {
    for (int32_t t = 0; t < T; ++t) {
      int32_t p3[3];
      seq.mrope_pos_for(h_pos[t], p3);
      h_rope[t] = p3[0];
      h_mrope[static_cast<size_t>(t) * 3ULL + 0] = p3[0];
      h_mrope[static_cast<size_t>(t) * 3ULL + 1] = p3[1];
      h_mrope[static_cast<size_t>(t) * 3ULL + 2] = p3[2];
      if (p3[0] != p3[1] || p3[0] != p3[2]) out_use_mrope = true;
    }
  } else {
    for (int32_t t = 0; t < T; ++t) {
      const int32_t lpos = h_pos[t];
      h_rope[t] = lpos;
      h_mrope[static_cast<size_t>(t) * 3ULL + 0] = lpos;
      h_mrope[static_cast<size_t>(t) * 3ULL + 1] = lpos;
      h_mrope[static_cast<size_t>(t) * 3ULL + 2] = lpos;
    }
  }
}

LoomStatus Hy4FlashModel::validate_vision_chunk(const SeqState& seq,
                                                const int32_t* toks,
                                                int32_t pos0,
                                                int32_t T,
                                                bool is_prefill,
                                                bool emit_next) const {
  if (!seq.has_vision()) return LOOM_OK;
  const int32_t img_tok = cfg_.vision_cfg.image_token_id;
  const int32_t chunk_end = pos0 + T;
  for (const auto& sp : seq.vision_spans) {
    const int32_t sp_end = sp.token_offset + sp.num_tokens;
    if (!is_prefill) {
      if (sp_end > pos0) {
        return LOOM_ERR_INVALID_ARG;
      }
      continue;
    }
    const int32_t ov_beg = std::max(pos0, sp.token_offset);
    const int32_t ov_end = std::min(chunk_end, sp_end);
    for (int32_t p = ov_beg; p < ov_end; ++p) {
      if (!toks || toks[p - pos0] != img_tok) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
    if (emit_next && sp_end > chunk_end) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::inject_vision_embeddings(void* stream,
                                                   const SeqState& seq,
                                                   int32_t pos0,
                                                   int32_t T,
                                                   int32_t local_tok_off) {
  if (!seq.has_vision() || T <= 0) return LOOM_OK;
  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  const int32_t chunk_end = pos0 + T;
  for (const auto& sp : seq.vision_spans) {
    if (sp.embeddings_bf16.empty()) continue;
    const int32_t sp_end = sp.token_offset + sp.num_tokens;
    const int32_t ov_beg = std::max(pos0, sp.token_offset);
    const int32_t ov_end = std::min(chunk_end, sp_end);
    if (ov_beg >= ov_end) continue;
    const int32_t ov_n = ov_end - ov_beg;
    const int32_t src_row = ov_beg - sp.token_offset;
    const int32_t dst_row = local_tok_off + (ov_beg - pos0);
    const size_t copy_bytes = static_cast<size_t>(ov_n) * static_cast<size_t>(D) * sizeof(uint16_t);
    const uint16_t* src_ptr = sp.embeddings_bf16.data() + static_cast<size_t>(src_row) * static_cast<size_t>(D);
    uint8_t* dst_res = static_cast<uint8_t*>(scratch_.d_residual.ptr) +
                       static_cast<size_t>(dst_row) * static_cast<size_t>(HC) * static_cast<size_t>(D) * sizeof(uint16_t);
    if (loom_cuda_memcpy_h2d(stream, scratch_.d_hidden.ptr, src_ptr, copy_bytes) != 0 ||
        loom_cuda_broadcast_rows_ihc(stream, scratch_.d_hidden.ptr, ov_n, D, HC, dst_res) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return LOOM_OK;
}

bool Hy4FlashModel::build_indexer_group_mrope(const SeqState& seq,
                                              int32_t pos0,
                                              int32_t num_tokens,
                                              int32_t compress_ratio,
                                              std::vector<int32_t>& out_pos3) const {
  if (!seq.has_vision() || compress_ratio <= 0 || num_tokens <= 0) return false;
  const int32_t old_groups = pos0 / compress_ratio;
  const int32_t new_groups = (pos0 + num_tokens) / compress_ratio;
  const int32_t n_new = new_groups - old_groups;
  if (n_new <= 0) return false;
  out_pos3.resize(static_cast<size_t>(n_new) * 3ULL);
  for (int32_t i = 0; i < n_new; ++i) {
    seq.mrope_pos_for((old_groups + i) * compress_ratio, out_pos3.data() + static_cast<size_t>(i) * 3ULL);
  }
  return true;
}

LoomStatus Hy4FlashModel::run_mla_q_path(void* stream, const Hy4LayerGpu& lg, int32_t T,
                                         const int32_t* d_rope_pos,
                                         const int32_t* d_mrope_pos3) {
  auto& s = scratch_;
  const int32_t H = lg.num_heads;
  const int32_t NOPE = lg.qk_nope_dim;
  const int32_t ROPE = lg.qk_rope_dim;
  const int32_t QK = NOPE + ROPE;
  if (loom_cuda_rmsnorm_bf16(stream, s.d_q_a.ptr, lg.q_a_layernorm.ptr,
                             T, cfg_.q_lora_rank, cfg_.rms_norm_eps, s.d_q_c.ptr) != 0 ||
      run_dense_linear(stream, s.d_q_c.ptr, lg.q_b_proj, nullptr,
                       T, H * QK, cfg_.q_lora_rank, 1.0f, 0.0f, s.d_q.ptr) != LOOM_OK) {
    return LOOM_ERR_CUDA;
  }
  const int32_t rope_rc = d_mrope_pos3
      ? hy4_ops_->rope_mrope_interleaved_bf16(
            stream, s.d_q.ptr, d_mrope_pos3, T, H, QK, H * QK, NOPE, ROPE,
            cfg_.mrope_section[1], cfg_.mrope_section[2], lg.rope_theta)
      : hy4_ops_->rope_interleaved_bf16(
            stream, s.d_q.ptr, d_rope_pos ? d_rope_pos : static_cast<const int32_t*>(s.d_positions.ptr),
            T, H, QK, H * QK, NOPE, ROPE, lg.rope_theta);
  if (rope_rc != 0 || run_kv_b_q_abs(stream, s.d_q.ptr, lg, T, s.d_q_abs.ptr) != LOOM_OK) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_mla_pre_proj(void* stream, const Hy4LayerGpu& lg, int32_t T, bool use_dual_qkv,
                                           const int32_t* d_rope_pos,
                                           const int32_t* d_mrope_pos3) {
  auto& s = scratch_;
  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  const int32_t ROPE = lg.qk_rope_dim;
  const int32_t KV_RANK = cfg_.kv_lora_rank;

  if (hy4_ops_->ihc_pre_rmsnorm(stream, s.d_residual.ptr, static_cast<const float*>(lg.hc_attn.hc_fn.ptr), static_cast<const float*>(lg.hc_attn.hc_scale.ptr), static_cast<const float*>(lg.hc_attn.hc_base.ptr), lg.input_layernorm.ptr, T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps, nullptr, s.d_normed.ptr, static_cast<float*>(s.d_post_gates.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (use_dual_qkv) {
    if (run_dual_q_kv_a_proj(stream, s.d_normed.ptr, lg, T, cfg_.q_lora_rank, KV_RANK + ROPE, D,
                             s.d_q_a.ptr, s.d_kv_a.ptr) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (run_dense_linear(stream, s.d_normed.ptr, lg.q_a_proj, nullptr,
                         T, cfg_.q_lora_rank, D, 1.0f, 0.0f, s.d_q_a.ptr) != LOOM_OK ||
        run_dense_linear(stream, s.d_normed.ptr, lg.kv_a_proj, nullptr,
                         T, KV_RANK + ROPE, D, 1.0f, 0.0f, s.d_kv_a.ptr) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
  }
  return run_mla_q_path(stream, lg, T, d_rope_pos, d_mrope_pos3);
}

LoomStatus Hy4FlashModel::run_linear_gate(void* stream,
                                          const Hy4LayerGpu& lg,
                                          int32_t T,
                                          bool allow_mxfp8_reuse) {
  auto& s = scratch_;
  const int32_t D = cfg_.hidden_size;
  const int32_t H = lg.num_heads;
  const int32_t VDIM = lg.v_head_dim;
  const bool reuse_norm_mxfp8 =
      allow_mxfp8_reuse && use_mxfp8_decode_ && T >= 1 && T <= 32 && (D & 127) == 0 &&
      lg.linear_gate.is_fp8() && lg.q_a_proj.is_fp8() && lg.kv_a_proj.is_fp8() &&
      s.d_mxfp8_norm_fp8.ptr && s.d_mxfp8_norm_ue.ptr &&
      static_cast<size_t>(T) * static_cast<size_t>(D) <= s.d_mxfp8_norm_fp8.bytes;
  if (reuse_norm_mxfp8) {
    return (hy4_ops_->gemm_mxfp8_decode_bf16(stream, s.d_mxfp8_norm_fp8.ptr, s.d_mxfp8_norm_ue.ptr, lg.linear_gate.fp8.ptr, static_cast<const float*>(lg.linear_gate.fp8_scales.ptr), nullptr, T, H * VDIM, D, 1.0f, 0.0f, s.d_attn_gate.ptr) == 0)
               ? LOOM_OK
               : LOOM_ERR_CUDA;
  }
  return run_dense_linear(stream, s.d_normed.ptr, lg.linear_gate, nullptr,
                          T, H * VDIM, D, 1.0f, 0.0f, s.d_attn_gate.ptr);
}

LoomStatus Hy4FlashModel::run_post_attn_to_mlp_norm(void* stream,
                                                    const Hy4LayerGpu& lg,
                                                    int32_t T,
                                                    bool allow_mxfp8_reuse,
                                                    bool linear_gate_already_done,
                                                    void* aux_stream) {
  auto& s = scratch_;
  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  const int32_t H = lg.num_heads;
  const int32_t VDIM = lg.v_head_dim;

  if (!linear_gate_already_done && aux_stream != nullptr &&
      ev_graph_fork_[0] != nullptr && ev_graph_join_[0] != nullptr &&
      T >= 1 && T <= 8 && (lg.kv_b_proj.is_fp8() || lg.kv_b_proj.bf16.ptr)) {
    /* Overlap linear_gate (3072->4096 MXFP8/FP8) on aux_stream against kv_b_v_exp on main stream! */
    if (loom_cuda_event_record(ev_graph_fork_[0], stream) != 0 ||
        loom_cuda_stream_wait_event(aux_stream, ev_graph_fork_[0]) != 0) {
      return LOOM_ERR_CUDA;
    }
    AuxGraphJoinGuard jg{aux_stream, stream, ev_graph_join_[0], true};
    if (run_linear_gate(aux_stream, lg, T, allow_mxfp8_reuse) != LOOM_OK ||
        run_kv_b_v_exp(stream, s.d_out_lat.ptr, lg, T, s.d_attn_out.ptr) != LOOM_OK ||
        jg.join() != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (run_kv_b_v_exp(stream, s.d_out_lat.ptr, lg, T, s.d_attn_out.ptr) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
    if (!linear_gate_already_done && run_linear_gate(stream, lg, T, allow_mxfp8_reuse) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
  }

  const bool fuse_o_mxfp8 =
      allow_mxfp8_reuse && use_mxfp8_decode_ && T >= 1 && T <= 32 && lg.o_proj.is_fp8() &&
      ((H * VDIM) & 127) == 0 && s.d_mxfp8_tmp_fp8.ptr && s.d_mxfp8_tmp_ue.ptr &&
      static_cast<size_t>(T) * static_cast<size_t>(H * VDIM) <= s.d_mxfp8_tmp_fp8.bytes;
  if (fuse_o_mxfp8) {
    if (hy4_ops_->sigmoid_gate_mul_mxfp8(stream, s.d_attn_out.ptr, s.d_attn_gate.ptr, T, H * VDIM, s.d_mxfp8_tmp_fp8.ptr, s.d_mxfp8_tmp_ue.ptr) != 0 ||
        hy4_ops_->gemm_mxfp8_decode_bf16(stream, s.d_mxfp8_tmp_fp8.ptr, s.d_mxfp8_tmp_ue.ptr, lg.o_proj.fp8.ptr, static_cast<const float*>(lg.o_proj.fp8_scales.ptr), nullptr, T, D, H * VDIM, 1.0f, 0.0f, s.d_o_out.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_cuda_sigmoid_gate_mul_bf16(stream, s.d_attn_out.ptr, s.d_attn_gate.ptr,
                                        static_cast<int64_t>(T) * H * VDIM) != 0 ||
        run_dense_linear(stream, s.d_attn_out.ptr, lg.o_proj, nullptr,
                         T, D, H * VDIM, 1.0f, 0.0f, s.d_o_out.ptr) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
  }

  void* attn_final = s.d_o_out.ptr;
  if (lg.post_proj_norm.ptr) {
    if (loom_cuda_rmsnorm_bf16(stream, s.d_o_out.ptr, lg.post_proj_norm.ptr,
                               T, D, cfg_.rms_norm_eps, s.d_hidden.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    attn_final = s.d_hidden.ptr;
  }
  if (hy4_ops_->ihc_post(stream, attn_final, static_cast<const float*>(s.d_post_gates.ptr), T, HC, D, s.d_residual.ptr) != 0 ||
      hy4_ops_->ihc_pre_rmsnorm(stream, s.d_residual.ptr, static_cast<const float*>(lg.hc_mlp.hc_fn.ptr), static_cast<const float*>(lg.hc_mlp.hc_scale.ptr), static_cast<const float*>(lg.hc_mlp.hc_base.ptr), lg.post_attention_layernorm.ptr, T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps, nullptr, s.d_normed.ptr, static_cast<float*>(s.d_post_gates.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_dense_mlp_block(void* stream,
                                              const Hy4LayerGpu& lg,
                                              int32_t T,
                                              void*& out_mlp_final) {
  auto& s = scratch_;
  LoomStatus st = run_mlp_gpu(stream, s.d_normed.ptr, T,
                              lg.dense_gate, lg.dense_up, lg.dense_down,
                              lg.dense_gate_lin, lg.dense_up_lin, lg.dense_down_lin,
                              0.0f, s.d_mlp_out.ptr);
  if (st != LOOM_OK) return st;
  out_mlp_final = s.d_mlp_out.ptr;
  if (lg.post_fc2_norm.ptr) {
    if (loom_cuda_rmsnorm_bf16(stream, s.d_mlp_out.ptr, lg.post_fc2_norm.ptr,
                               T, cfg_.hidden_size, cfg_.rms_norm_eps, s.d_hidden.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    out_mlp_final = s.d_hidden.ptr;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_kv_norm_rope_write(void* stream,
                                                 const Hy4LayerGpu& lg,
                                                 const void* d_kv_a,
                                                 const int32_t* d_pos,
                                                 const int32_t* d_pos0,
                                                 int32_t T,
                                                 int32_t ring_cap,
                                                 void* dst_mxfp8,
                                                 void* dst_kvc,
                                                 void* dst_kpe,
                                                 const int32_t* d_mrope_pos3) {
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  const int32_t ROPE = lg.qk_rope_dim;
  int32_t rc = 0;
  if (d_mrope_pos3) {
    rc = use_lowbit_kv_
        ? hy4_ops_->kv_norm_mrope_write_mxfp8_devpos(
              stream, d_kv_a, lg.kv_a_layernorm.ptr, d_mrope_pos3, d_pos0, T, KV_RANK, ROPE, ring_cap,
              cfg_.mrope_section[1], cfg_.mrope_section[2], cfg_.rms_norm_eps, lg.rope_theta, dst_mxfp8)
        : hy4_ops_->kv_norm_mrope_write_devpos(
              stream, d_kv_a, lg.kv_a_layernorm.ptr, d_mrope_pos3, d_pos0, T, KV_RANK, ROPE,
              cfg_.mrope_section[1], cfg_.mrope_section[2], cfg_.rms_norm_eps, lg.rope_theta, dst_kvc, dst_kpe);
  } else {
    rc = use_lowbit_kv_
        ? hy4_ops_->kv_norm_rope_write_mxfp8_devpos(stream, d_kv_a, lg.kv_a_layernorm.ptr, d_pos, d_pos0, T, KV_RANK, ROPE, ring_cap, cfg_.rms_norm_eps, lg.rope_theta, dst_mxfp8)
        : hy4_ops_->kv_norm_rope_write_devpos(stream, d_kv_a, lg.kv_a_layernorm.ptr, d_pos, d_pos0, T, KV_RANK, ROPE, cfg_.rms_norm_eps, lg.rope_theta, dst_kvc, dst_kpe);
  }
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Hy4FlashModel::run_mla_dense_attn(void* stream,
                                             const Hy4LayerGpu& lg,
                                             const void* d_q_abs,
                                             const void* q_pe,
                                             const int32_t* d_pos,
                                             int32_t T,
                                             const int32_t* d_kv_len,
                                             int32_t kv_len,
                                             int32_t ring_cap,
                                             int32_t swa_window,
                                             const uint64_t* d_tree_mask,
                                             const void* kv_mxfp8,
                                             const void* kv_c,
                                             const void* k_pe,
                                             void* d_out_lat) {
  const int32_t H = lg.num_heads;
  const int32_t NOPE = lg.qk_nope_dim;
  const int32_t ROPE = lg.qk_rope_dim;
  const int32_t QK = NOPE + ROPE;
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  const float scale = 1.0f / std::sqrt(static_cast<float>(QK));
  const auto* sink = static_cast<const float*>(lg.learnable_sink.ptr);
  int32_t rc = 0;
  if (use_lowbit_kv_) {
    rc = loom::runtime::call_desc(hy4_ops_->mla_absorbed_attn_mxfp8_tree, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs, .q_pe_bf16 = q_pe, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = kv_mxfp8, .q_positions_dev = d_pos, .kv_len_dev = d_kv_len, .sinks_f32 = sink, .tree_mask_dev = d_tree_mask, .num_q_tokens = T, .kv_len = kv_len, .capacity = ring_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_window, .attn_scale = scale, .out_latent_bf16 = d_out_lat});
  } else if (d_kv_len) {
    rc = loom::runtime::call_desc(hy4_ops_->mla_absorbed_attn_bf16_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs, .q_pe_bf16 = q_pe, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = kv_c, .k_pe_cache = k_pe, .q_positions_dev = d_pos, .kv_len_dev = d_kv_len, .sinks_f32 = sink, .num_q_tokens = T, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_window, .attn_scale = scale, .out_latent_bf16 = d_out_lat});
  } else {
    rc = loom::runtime::call_desc(hy4_ops_->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs, .q_pe_bf16 = q_pe, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = kv_c, .k_pe_cache = k_pe, .q_positions_dev = d_pos, .sinks_f32 = sink, .num_q_tokens = T, .kv_len = kv_len, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_window, .attn_scale = scale, .out_latent_bf16 = d_out_lat});
  }
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Hy4FlashModel::run_dsa_sparse_attend(void* stream,
                                                uint32_t layer_idx,
                                                const Hy4LayerGpu& lg,
                                                blocks::HiSparseKvPool& hpool,
                                                const void* d_q_abs,
                                                const void* q_pe,
                                                const void* d_q_c,
                                                const void* d_normed,
                                                const int32_t* d_pos,
                                                int32_t pos0,
                                                int32_t T,
                                                int32_t new_kv,
                                                const void* d_new_mx,
                                                const void* d_new_kvc,
                                                const void* d_new_kpe,
                                                void* d_out_lat,
                                                bool allow_gpu_fastpath,
                                                bool warm_seed_last,
                                                int32_t dfly_src_row0,
                                                int32_t dfly_cnt,
                                                int32_t dfly_dst_row,
                                                int32_t dfly_alloc_rows,
                                                bool* out_dfly_captured,
                                                const int32_t* d_rope_pos,
                                                const int32_t* d_mrope_pos3) {
  auto& s = scratch_;
  LoomStatus st = run_indexer_score_topk(stream, lg, hpool, d_q_c, d_normed, d_pos, T,
                                         /*allow_elastic_shrink=*/true, d_rope_pos, d_mrope_pos3);
  if (st != LOOM_OK) return st;

  if (dfly_cnt > 0 && dfly_drafter_.loaded() &&
      layer_idx < dfly_target_layer_slot_.size() && dfly_target_layer_slot_[layer_idx] >= 0) {
    const int32_t di = dfly_target_layer_slot_[layer_idx];
    const size_t row_bytes = static_cast<size_t>(hpool.topk_width()) * sizeof(int32_t);
    if (dfly_alloc_rows > 0) {
      const int32_t n_dfly = dfly_drafter_.num_layers();
      if (static_cast<int32_t>(s.d_dfly_step_topk.size()) != n_dfly) {
        s.d_dfly_step_topk.resize(static_cast<size_t>(n_dfly));
      }
      if (!s.d_dfly_step_topk[static_cast<size_t>(di)].alloc(
              static_cast<size_t>(dfly_alloc_rows) * row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
    const void* src_ptr = static_cast<const uint8_t*>(s.d_idx_topk_log.ptr) +
                          static_cast<size_t>(dfly_src_row0) * row_bytes;
    void* dst_ptr = static_cast<uint8_t*>(s.d_dfly_step_topk[static_cast<size_t>(di)].ptr) +
                    static_cast<size_t>(dfly_dst_row) * row_bytes;
    if (loom_cuda_memcpy_d2d(stream, dst_ptr, src_ptr, static_cast<size_t>(dfly_cnt) * row_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    s.dfly_step_topk_captured[static_cast<size_t>(di)] = 1u;
    if (out_dfly_captured) *out_dfly_captured = true;
  }

  const int32_t H = lg.num_heads;
  const int32_t QK = lg.qk_nope_dim + lg.qk_rope_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(QK));
  const auto* topk_ptr = static_cast<const int32_t*>(s.d_idx_topk_log.ptr);
  const auto* sink_ptr = static_cast<const float*>(lg.learnable_sink.ptr);

  bool used_full = false;
  if (!hpool.is_identity_resident() && T >= 16 && new_kv <= 32768) {
    ensure_sparse_prefill_kv_buf(new_kv, hpool);
    if (new_kv <= s.sparse_prefill_kv_cap) {
      const bool s_ok = use_lowbit_kv_
          ? hpool.attend_sparse_full_streaming_mxfp8(stream, pos0, T, d_new_mx,
                                                     s.d_sparse_prefill_kv_mxfp8.ptr, d_q_abs, q_pe, QK, H * QK,
                                                     topk_ptr, sink_ptr, H, attn_scale, d_out_lat)
          : hpool.attend_sparse_full_streaming(stream, pos0, T, d_new_kvc, d_new_kpe,
                                               s.d_sparse_prefill_kv_c.ptr, s.d_sparse_prefill_k_pe.ptr,
                                               d_q_abs, q_pe, QK, H * QK, topk_ptr, sink_ptr, H, attn_scale, d_out_lat);
      if (!s_ok) return LOOM_ERR_CUDA;
      if (warm_seed_last && use_lowbit_kv_ && T > 0) {
        hpool.warm_seed_from_topk_dev(stream, topk_ptr + static_cast<size_t>(T - 1) * static_cast<size_t>(hpool.topk_width()));
      }
      used_full = true;
    }
  }
  if (!used_full) {
    uint64_t layer_lookups = 0, layer_hits = 0;
    if (!hpool.resolve_and_attend_sparse(stream, d_q_abs, q_pe, QK, H * QK, topk_ptr, sink_ptr,
                                         T, H, attn_scale, d_out_lat, &layer_lookups, &layer_hits,
                                         allow_gpu_fastpath)) {
      return LOOM_ERR_CUDA;
    }
    hisparse_total_lookups_ += layer_lookups;
    hisparse_total_hits_ += layer_hits;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_router_topk(void* stream,
                                          const void* d_in_bf16,
                                          const Hy4LayerGpu& lg,
                                          int32_t T,
                                          void* d_ids,
                                          void* d_wts) {
  auto& s = scratch_;
  if (loom_cuda_gemm_bf16_f32out(stream, d_in_bf16, lg.router_weight.ptr,
                                 T, cfg_.n_routed_experts, cfg_.hidden_size, 1.0f, 0.0f,
                                 static_cast<float*>(s.d_router_logits.ptr)) != 0 ||
      hy4_ops_->moe_router_sigmoid_topk(stream, static_cast<const float*>(s.d_router_logits.ptr), static_cast<const float*>(lg.router_bias.ptr), T, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.norm_topk_prob, cfg_.routed_scaling_factor, static_cast<int32_t*>(d_ids), static_cast<float*>(d_wts)) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_router_and_down(void* stream,
                                              const Hy4LayerGpu& lg,
                                              int32_t T,
                                              void* d_ids,
                                              void* d_wts,
                                              void* d_xlat) {
  LoomStatus st = run_router_topk(stream, scratch_.d_normed.ptr, lg, T, d_ids, d_wts);
  if (st != LOOM_OK) return st;
  return run_dense_linear(stream, scratch_.d_normed.ptr, lg.routed_down_proj, nullptr,
                          T, cfg_.routed_expert_hidden_size, cfg_.hidden_size, 1.0f, 0.0f, d_xlat);
}

LoomStatus Hy4FlashModel::run_combine_norm_and_ihc_post(void* stream,
                                                        const Hy4LayerGpu& lg,
                                                        int32_t T,
                                                        void* mlp_in) {
  auto& s = scratch_;
  void* mlp_final = mlp_in;
  if (!lg.is_dense_mlp && lg.combine_output_norm.ptr) {
    if (loom_cuda_rmsnorm_bf16(stream, mlp_in, lg.combine_output_norm.ptr,
                               T, cfg_.hidden_size, cfg_.rms_norm_eps, s.d_mlp_out.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    mlp_final = s.d_mlp_out.ptr;
  }
  return (hy4_ops_->ihc_post(stream, mlp_final, static_cast<const float*>(s.d_post_gates.ptr), T, cfg_.hc_mult, cfg_.hidden_size, s.d_residual.ptr) == 0)
             ? LOOM_OK
             : LOOM_ERR_CUDA;
}

LoomStatus Hy4FlashModel::run_final_head_argmax(void* stream, const void* head_res, int32_t M_head) {
  auto& s = scratch_;
  const int32_t D = cfg_.hidden_size;
  if (hy4_ops_->ihc_head(stream, head_res, static_cast<const float*>(hc_head_fn_.ptr), static_cast<const float*>(hc_head_scale_.ptr), static_cast<const float*>(hc_head_base_.ptr), M_head, cfg_.hc_mult, D, cfg_.hc_eps, cfg_.rms_norm_eps, s.d_head_out.ptr) != 0 ||
      loom_cuda_rmsnorm_bf16(stream, s.d_head_out.ptr, final_norm_.ptr,
                             M_head, D, cfg_.rms_norm_eps, s.d_final_norm.ptr) != 0 ||
      run_lm_head_logits(stream, s.d_final_norm.ptr, M_head, s.d_logits.ptr) != LOOM_OK ||
      loom_cuda_argmax_f32(stream, static_cast<const float*>(s.d_logits.ptr),
                           M_head, cfg_.vocab_size, static_cast<int32_t*>(s.d_next_tok.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

void Hy4FlashModel::fill_engram_lookback(const SeqState& seq, int32_t pos0, int32_t* out_lb, int32_t lb_n) const {
  const int64_t hsz = static_cast<int64_t>(seq.token_history.size());
  for (int32_t k = 0; k < lb_n; ++k) {
    const int64_t idx = static_cast<int64_t>(pos0) - 1 - k;
    out_lb[k] = (idx >= 0 && idx < hsz) ? seq.token_history[static_cast<size_t>(idx)] : -1;
  }
}

void Hy4FlashModel::reset_seq_state(SeqState& seq, bool apply_topic_decay) {
  seq.token_history.clear();
  seq.kv_len = 0;
  seq.has_last_target_hidden = false;
  seq.dfly_hist_topk_valid = false;
  seq.dyn_draft_k = 0;
  seq.last_req_k = 0;
  seq.ema_accept_len = 0.0f;
  seq.cached_prefix_blocks = 0;
  seq.swa_valid_from_block = 0;
  seq.vision_spans.clear();
  seq.mrope_position_delta = 0;
  if (apply_topic_decay) {
    if (expert_cache_.used_slots() > 0 && expert_cache_.used_slots() == expert_cache_.capacity_slots()) {
      expert_cache_.apply_topic_decay(0.50f);
    }
    ema_decode_hit_ = std::min(ema_decode_hit_, 0.78);
  }
  for (auto& hp : seq.hisparse) {
    if (hp.initialized()) hp.reset_sequence_state(compute_stream_);
  }
}

void Hy4FlashModel::reset_step_lookahead_state(SeqState* kv_seq, int32_t kv_len) {
  pending_lookahead_layer_ = 0;
  pending_lookahead_eids_.clear();
  pending_l3_lookahead_layer_ = 0;
  pending_l3_lookahead_eids_.clear();
  lookahead_transient_views_.clear();
  lookahead_in_flight_ = false;
  lookahead_l1_installed_ = false;
  lookahead_copy_pending_ = false;
  lookahead_used_transient_ = false;
  lookahead_transient_in_flight_[0] = false;
  lookahead_transient_in_flight_[1] = false;
  kv_prefetch_in_flight_ = false;
  kv_prefetch_target_layer_ = 0;
  cur_seq_for_kv_prefetch_ = kv_seq;
  cur_new_kv_len_for_kv_prefetch_ = kv_len;
}

void Hy4FlashModel::update_legacy_adaptive_k(SeqState& seq, int32_t K, int32_t K_max, uint32_t accepted) const {
  const float acc_f = static_cast<float>(accepted);
  seq.ema_accept_len = (seq.ema_accept_len <= 0.0f) ? acc_f : (0.65f * seq.ema_accept_len + 0.35f * acc_f);
  if (static_cast<int32_t>(accepted) == K + 1) {
    seq.dyn_draft_k = std::min(K + 2, K_max);
  } else if (accepted <= 2u && seq.ema_accept_len < 2.5f) {
    seq.dyn_draft_k = std::max(2, K - 1);
  } else if (static_cast<int32_t>(accepted) >= K) {
    seq.dyn_draft_k = std::min(K + 1, K_max);
  }
}

LoomStatus Hy4FlashModel::run_indexer_score_topk(void* stream,
                                                 const Hy4LayerGpu& lg,
                                                 const blocks::HiSparseKvPool& hpool,
                                                 const void* d_q_c,
                                                 const void* d_normed,
                                                 const int32_t* d_positions,
                                                 int32_t T,
                                                 bool allow_elastic_shrink,
                                                 const int32_t* d_rope_pos,
                                                 const int32_t* d_mrope_pos3) {
  auto& s = scratch_;
  const auto iv = lg.indexer.view();
  const int32_t n_groups = hpool.num_complete_groups();
  const size_t need_scores = static_cast<size_t>(T) * static_cast<size_t>(std::max(1, n_groups));
  if (need_scores > s.idx_scores_cap) {
    /* Bounded geometric growth: double up to 32 MiB (8M floats), then step by +16 MiB so 1M context
     * never overshoots into multi-GiB scratch; yield elastic L1 chunks before large growths! */
    const size_t grown = (s.idx_scores_cap >= 8388608ULL)
                             ? (s.idx_scores_cap + 4194304ULL)
                             : std::max<size_t>(allow_elastic_shrink ? 4096ULL : 1024ULL, s.idx_scores_cap * 2ULL);
    const size_t ncap = std::max<size_t>(need_scores, grown);
    const uint64_t new_bytes = static_cast<uint64_t>(ncap) * sizeof(float);
    const uint64_t old_bytes = s.d_idx_scores.bytes;
    if (allow_elastic_shrink && new_bytes > old_bytes && (new_bytes - old_bytes) >= (16ULL << 20) &&
        expert_cache_.capacity_slots() > 0) {
      drain_pending_promote();
      shuttle_.ensure_l1_capacity(new_bytes - old_bytes, memory::ObjectClass::kScratch,
                                  expert_cache_, stream, &vram_used_bytes_);
    }
    if (s.d_idx_scores.ptr && stream) (void)loom_cuda_stream_sync(stream);
    /* SWA layer_graphs and model-level DSA pre/post graphs never capture s.d_idx_scores (indexer runs
     * eagerly between graphs); NEVER invalidate/clear those vectors mid-step while forward_seq_multi's
     * layer loop holds indices into them! */
    s.idx_scores_cap = 0;
    s.d_idx_scores.reset();
    if (!s.d_idx_scores.alloc(static_cast<size_t>(new_bytes), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    s.idx_scores_cap = ncap;
  }
  if (loom_cuda_gemm_bf16(stream, d_q_c, iv.query_proj, nullptr,
                          T, iv.num_heads * 128, cfg_.q_lora_rank, 1.0f, 0.0f, s.d_idx_q.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  const int32_t q_rope_rc = d_mrope_pos3
      ? hy4_ops_->rope_mrope_interleaved_bf16(
            stream, s.d_idx_q.ptr, d_mrope_pos3, T, iv.num_heads, 128, iv.num_heads * 128, 64, 64,
            cfg_.mrope_section[1], cfg_.mrope_section[2], lg.rope_theta)
      : hy4_ops_->rope_interleaved_bf16(
            stream, s.d_idx_q.ptr, d_rope_pos ? d_rope_pos : d_positions,
            T, iv.num_heads, 128, iv.num_heads * 128, 64, 64, lg.rope_theta);
  if (q_rope_rc != 0 ||
      loom_cuda_gemm_bf16_f32out(stream, d_normed, iv.head_weight_proj,
                                 T, iv.num_heads, cfg_.hidden_size, 1.0f, 0.0f,
                                 static_cast<float*>(s.d_idx_hw.ptr)) != 0 ||
      (use_lowbit_kv_
           ? hy4_ops_->indexer_score_topk_mxfp4(stream, s.d_idx_q.ptr, static_cast<const float*>(s.d_idx_hw.ptr), hpool.group_keys_fp4_dev(), hpool.group_keys_ue8m0_dev(), d_positions, T, iv.num_heads, n_groups, hpool.compress_ratio(), hpool.group_budget(), static_cast<float*>(s.d_idx_scores.ptr), static_cast<int32_t*>(s.d_idx_topk_log.ptr))
           : hy4_ops_->indexer_score_topk(stream, s.d_idx_q.ptr, static_cast<const float*>(s.d_idx_hw.ptr), hpool.group_keys_dev(), d_positions, T, iv.num_heads, n_groups, hpool.compress_ratio(), hpool.group_budget(), static_cast<float*>(s.d_idx_scores.ptr), static_cast<int32_t*>(s.d_idx_topk_log.ptr))) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_lm_head_logits(void* stream,
                                             const void* d_final_norm,
                                             int32_t M_head,
                                             void* d_logits) {
  const int32_t D = cfg_.hidden_size;
  const int32_t rc = lm_head_fp8_.is_fp8()
      ? hy4_ops_->gemm_fp8_w8a16_f32out(stream, d_final_norm, lm_head_fp8_.fp8.ptr, static_cast<const float*>(lm_head_fp8_.fp8_scales.ptr), M_head, cfg_.vocab_size, D, 1.0f, 0.0f, static_cast<float*>(d_logits), nullptr)
      : (lm_head_bf16_.ptr
             ? loom_cuda_gemm_bf16_f32out(stream, d_final_norm, lm_head_bf16_.ptr,
                                          M_head, cfg_.vocab_size, D, 1.0f, 0.0f,
                                          static_cast<float*>(d_logits))
             : hy4_ops_->gemm_bf16_f32w_f32out(stream, d_final_norm, static_cast<const float*>(lm_head_.ptr), M_head, cfg_.vocab_size, D, static_cast<float*>(d_logits)));
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Hy4FlashModel::run_engram_gpu_update(const Hy4LayerGpu& lg,
                                                int32_t T,
                                                const void* data_src,
                                                size_t data_bytes,
                                                const void* scale_src,
                                                size_t scale_bytes,
                                                const void* lmask_src,
                                                size_t lmask_bytes,
                                                const void* tlive_src,
                                                size_t tlive_bytes,
                                                bool is_bf16) {
  const int32_t cols = engram_hasher_.num_hash_cols();
  const int32_t hd = static_cast<int32_t>(lg.engram.host_view->embed_dim);
  auto& s = scratch_;

  const bool need_scale = !is_bf16 && (scale_src != nullptr) && (scale_bytes > 0u);
  const void* data_dev = s.d_eng_fp8.ptr;
  const void* scale_dev = s.d_eng_scale.ptr;
  const void* lmask_dev = s.d_eng_lmask.ptr;
  const void* tlive_dev = s.d_eng_tlive.ptr;
  bool used_mapped = false;
  uint32_t used_eng_slot = 0u;
  if (T <= 8) {
    const uint32_t eng_slot = (eng_ring_cursor_++) & 3u;
    /* Sync prior GPU consumer BEFORE reallocating or overwriting this UVA slot (fixes UAF + slot collision!). */
    if (eng_mapped_in_flight_[eng_slot] && ev_eng_done_[eng_slot]) {
      if (loom_cuda_event_sync(ev_eng_done_[eng_slot]) != 0) return LOOM_ERR_CUDA;
      eng_mapped_in_flight_[eng_slot] = false;
    }
    if (s.d_eng_fp8_mapped[eng_slot].alloc_host_mapped(std::max<size_t>(data_bytes, 64ULL), nullptr) &&
        (!need_scale || s.d_eng_scale_mapped[eng_slot].alloc_host_mapped(std::max<size_t>(scale_bytes, 64ULL), nullptr)) &&
        s.d_eng_lmask_mapped[eng_slot].alloc_host_mapped(std::max<size_t>(lmask_bytes, 64ULL), nullptr) &&
        s.d_eng_tlive_mapped[eng_slot].alloc_host_mapped(std::max<size_t>(tlive_bytes, 64ULL), nullptr)) {
      if (data_bytes > 0u) std::memcpy(s.d_eng_fp8_mapped[eng_slot].host_ptr, data_src, data_bytes);
      if (need_scale) std::memcpy(s.d_eng_scale_mapped[eng_slot].host_ptr, scale_src, scale_bytes);
      if (lmask_bytes > 0u) std::memcpy(s.d_eng_lmask_mapped[eng_slot].host_ptr, lmask_src, lmask_bytes);
      if (tlive_bytes > 0u) std::memcpy(s.d_eng_tlive_mapped[eng_slot].host_ptr, tlive_src, tlive_bytes);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      data_dev = s.d_eng_fp8_mapped[eng_slot].ptr;
      scale_dev = need_scale ? s.d_eng_scale_mapped[eng_slot].ptr : nullptr;
      lmask_dev = s.d_eng_lmask_mapped[eng_slot].ptr;
      tlive_dev = s.d_eng_tlive_mapped[eng_slot].ptr;
      used_mapped = true;
      used_eng_slot = eng_slot;
    }
  }
  if (!used_mapped) {
    if (loom_cuda_memcpy_h2d(compute_stream_, s.d_eng_fp8.ptr, data_src, data_bytes) != 0 ||
        (need_scale && loom_cuda_memcpy_h2d(compute_stream_, s.d_eng_scale.ptr, scale_src, scale_bytes) != 0) ||
        loom_cuda_memcpy_h2d(compute_stream_, s.d_eng_lmask.ptr, lmask_src, lmask_bytes) != 0 ||
        loom_cuda_memcpy_h2d(compute_stream_, s.d_eng_tlive.ptr, tlive_src, tlive_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (is_bf16) {
    if (hy4_ops_->engram_lookup_norm_bf16(compute_stream_, data_dev, static_cast<const uint8_t*>(lmask_dev),
                                           lg.engram.lookup_norm.ptr, T, cols, hd, s.d_eng_norm.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (hy4_ops_->engram_lookup_norm(compute_stream_, data_dev, scale_dev, static_cast<const uint8_t*>(lmask_dev), lg.engram.lookup_norm.ptr, T, cols, hd, s.d_eng_norm.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  const int32_t total_width = cols * hd;
  const int32_t out_proj = (cfg_.hc_mult + 1) * cfg_.hidden_size;
  if (run_dense_linear(compute_stream_, s.d_eng_norm.ptr, lg.engram.proj_weight, lg.engram.proj_bias.ptr,
                       T, out_proj, total_width, 1.0f, 0.0f, s.d_eng_proj.ptr) != LOOM_OK ||
      hy4_ops_->engram_gated_update(compute_stream_, s.d_residual.ptr, s.d_eng_proj.ptr, static_cast<const uint8_t*>(tlive_dev), lg.engram.key_norm.ptr, lg.engram.query_norm.ptr, lg.engram.pre_gamma.ptr, lg.engram.hc_scales.ptr, T, cfg_.hc_mult, cfg_.hidden_size, s.d_residual_tmp.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (used_mapped && ev_eng_done_[used_eng_slot]) {
    loom_cuda_event_record(ev_eng_done_[used_eng_slot], compute_stream_);
    eng_mapped_in_flight_[used_eng_slot] = true;
  }
  std::swap(s.d_residual, s.d_residual_tmp);
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_engram_layer(const Hy4LayerGpu& lg,
                                           const SeqState& seq,
                                           const int32_t* token_ids,
                                           int32_t T,
                                           int32_t pos0,
                                           const int32_t* tree_parents,
                                           bool allow_prefetcher) {
  blocks::EngramPrefetchedData pf{};
  if (allow_prefetcher && engram_prefetcher_.active() && engram_prefetcher_.wait_layer(lg.layer_idx, pf)) {
    if (pf.io_error) return LOOM_ERR_IO;
    return run_engram_gpu_update(lg, T, pf.is_bf16 ? static_cast<const void*>(pf.bf16) : pf.fp8,
                                 pf.is_bf16 ? pf.bf16_bytes : pf.fp8_bytes,
                                 pf.scale_bf16, pf.scale_bytes,
                                 pf.live_head_mask, pf.live_mask_bytes,
                                 pf.token_live, pf.token_live_bytes, pf.is_bf16);
  }
  const int32_t lb_depth = cfg_.engram_max_ngram_size - 1;
  std::vector<int32_t> lookback(static_cast<size_t>(std::max(1, lb_depth)), -1);
  fill_engram_lookback(seq, pos0, lookback.data(), lb_depth);
  if (!allow_prefetcher && engram_prefetcher_.active() &&
      engram_prefetcher_.gather_single_layer(lg.layer_idx, token_ids, T, pos0, lookback.data(), lb_depth,
                                             tree_parents, pf)) {
    if (pf.io_error) return LOOM_ERR_IO;
    return run_engram_gpu_update(lg, T, pf.is_bf16 ? static_cast<const void*>(pf.bf16) : pf.fp8,
                                 pf.is_bf16 ? pf.bf16_bytes : pf.fp8_bytes,
                                 pf.scale_bf16, pf.scale_bytes,
                                 pf.live_head_mask, pf.live_mask_bytes,
                                 pf.token_live, pf.token_live_bytes, pf.is_bf16);
  }
  const int32_t cols = engram_hasher_.num_hash_cols();
  const int32_t hd = static_cast<int32_t>(lg.engram.host_view->embed_dim);
  const bool is_bf16 = (lg.engram.host_view->weight_dtype == blocks::SafetensorDType::kBF16);
  auto& s = scratch_;
  s.h_buckets.resize(static_cast<size_t>(T) * cols);
  s.h_eng_lmask.resize(static_cast<size_t>(T) * cols);
  s.h_eng_tlive.resize(static_cast<size_t>(T));
  engram_hasher_.compute_hashes(*lg.engram.hash_cfg, token_ids, T, pos0,
                                lookback.data(), lb_depth, s.h_buckets.data(), tree_parents);
  if (is_bf16) {
    s.h_eng_bf16.resize(static_cast<size_t>(T) * cols * hd);
    if (!blocks::EngramHasher::gather_bf16_rows_pread(*lg.engram.host_view, s.h_buckets.data(), T, cols,
                                                      s.h_eng_bf16.data(), s.h_eng_lmask.data(), s.h_eng_tlive.data())) {
      return LOOM_ERR_IO;
    }
    return run_engram_gpu_update(lg, T, s.h_eng_bf16.data(), s.h_eng_bf16.size() * sizeof(uint16_t),
                                 nullptr, 0u,
                                 s.h_eng_lmask.data(), s.h_eng_lmask.size(),
                                 s.h_eng_tlive.data(), s.h_eng_tlive.size(), /*is_bf16=*/true);
  }
  s.h_eng_fp8.resize(static_cast<size_t>(T) * cols * hd);
  s.h_eng_scale.resize(static_cast<size_t>(T) * cols);
  blocks::EngramHasher::gather_fp8_rows_pread(*lg.engram.host_view, s.h_buckets.data(), T, cols,
                                              s.h_eng_fp8.data(), s.h_eng_scale.data(),
                                              s.h_eng_lmask.data(), s.h_eng_tlive.data());
  return run_engram_gpu_update(lg, T, s.h_eng_fp8.data(), s.h_eng_fp8.size(),
                               s.h_eng_scale.data(), s.h_eng_scale.size() * 2,
                               s.h_eng_lmask.data(), s.h_eng_lmask.size(),
                               s.h_eng_tlive.data(), s.h_eng_tlive.size(), /*is_bf16=*/false);
}

LoomStatus Hy4FlashModel::run_engram_layer_unified(const Hy4LayerGpu& lg,
                                                   const std::vector<UnifiedForwardSlice>& slices,
                                                   const int32_t* flat_tokens,
                                                   int32_t T_total) {
  blocks::EngramPrefetchedData pf{};
  if (engram_prefetcher_.active() && engram_prefetcher_.wait_layer(lg.layer_idx, pf)) {
    if (pf.io_error) return LOOM_ERR_IO;
    return run_engram_gpu_update(lg, T_total, pf.is_bf16 ? static_cast<const void*>(pf.bf16) : pf.fp8,
                                 pf.is_bf16 ? pf.bf16_bytes : pf.fp8_bytes,
                                 pf.scale_bf16, pf.scale_bytes,
                                 pf.live_head_mask, pf.live_mask_bytes,
                                 pf.token_live, pf.token_live_bytes, pf.is_bf16);
  }
  const int32_t cols = engram_hasher_.num_hash_cols();
  const int32_t hd = static_cast<int32_t>(lg.engram.host_view->embed_dim);
  const bool is_bf16 = (lg.engram.host_view->weight_dtype == blocks::SafetensorDType::kBF16);
  const int32_t lb_depth = cfg_.engram_max_ngram_size - 1;
  auto& s = scratch_;
  s.h_buckets.resize(static_cast<size_t>(T_total) * cols);
  s.h_eng_lmask.resize(static_cast<size_t>(T_total) * cols);
  s.h_eng_tlive.resize(static_cast<size_t>(T_total));
  std::vector<int32_t> lookback(static_cast<size_t>(std::max(1, lb_depth)), -1);
  for (const auto& sl : slices) {
    fill_engram_lookback(*sl.seq, sl.pos0, lookback.data(), lb_depth);
    engram_hasher_.compute_hashes(*lg.engram.hash_cfg, flat_tokens + sl.tok_off, sl.num_toks, sl.pos0,
                                  lookback.data(), lb_depth,
                                  s.h_buckets.data() + static_cast<size_t>(sl.tok_off) * cols);
  }
  if (is_bf16) {
    s.h_eng_bf16.resize(static_cast<size_t>(T_total) * cols * hd);
    if (!blocks::EngramHasher::gather_bf16_rows_pread(*lg.engram.host_view, s.h_buckets.data(), T_total, cols,
                                                      s.h_eng_bf16.data(), s.h_eng_lmask.data(), s.h_eng_tlive.data())) {
      return LOOM_ERR_IO;
    }
    return run_engram_gpu_update(lg, T_total, s.h_eng_bf16.data(), s.h_eng_bf16.size() * sizeof(uint16_t),
                                 nullptr, 0u,
                                 s.h_eng_lmask.data(), s.h_eng_lmask.size(),
                                 s.h_eng_tlive.data(), s.h_eng_tlive.size(), /*is_bf16=*/true);
  }
  s.h_eng_fp8.resize(static_cast<size_t>(T_total) * cols * hd);
  s.h_eng_scale.resize(static_cast<size_t>(T_total) * cols);
  blocks::EngramHasher::gather_fp8_rows_pread(*lg.engram.host_view, s.h_buckets.data(), T_total, cols,
                                              s.h_eng_fp8.data(), s.h_eng_scale.data(),
                                              s.h_eng_lmask.data(), s.h_eng_tlive.data());
  return run_engram_gpu_update(lg, T_total, s.h_eng_fp8.data(), s.h_eng_fp8.size(),
                               s.h_eng_scale.data(), s.h_eng_scale.size() * 2,
                               s.h_eng_lmask.data(), s.h_eng_lmask.size(),
                               s.h_eng_tlive.data(), s.h_eng_tlive.size(), /*is_bf16=*/false);
}


}  // namespace loom
