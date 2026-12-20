#include "models/muse_glimmer/muse_glimmer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace loom {

namespace {

int32_t scatter_df_kv_rows(const LoomExtQwen4Ops* qwen4_ops,
                           void* stream,
                           const void* src,
                           int32_t src_stride,
                           int32_t src_off,
                           void* dst,
                           size_t linear_off_bytes,
                           const int32_t* d_pos,
                           int32_t count,
                           int32_t kv_dim,
                           int32_t ring_cap,
                           bool graph_mode) {
  if (ring_cap > 0) {
    return qwen4_ops->scatter_rows_ring_bf16(stream, src, src_stride, src_off,
                                             dst, kv_dim, d_pos, count, kv_dim, ring_cap);
  }
  if (graph_mode) {
    return loom_dev_scatter_rows_bf16(stream, src, src_stride, src_off, dst, kv_dim, d_pos, count, kv_dim);
  }
  return loom_cuda_copy_strided_bf16(stream, src, src_stride, src_off,
                                     static_cast<uint8_t*>(dst) + linear_off_bytes, kv_dim, 0, count, kv_dim);
}

}  // namespace

LoomStatus MuseGlimmerModel::copy_dflash2_aux_if_target(uint32_t layer_idx,
                                                        const void* src_bf16,
                                                        int32_t T) {
  if (!dflash2_.enabled) return LOOM_OK;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t aux_stride = static_cast<int32_t>(dflash2_.target_layer_ids.size()) * D;
  for (size_t s = 0; s < dflash2_.target_layer_ids.size(); ++s) {
    if (dflash2_.target_layer_ids[s] == layer_idx) {
      if (loom_cuda_copy_strided_bf16(stream_, src_bf16, D, 0,
                                      scratch_.dflash2_aux_h.ptr, aux_stride,
                                      static_cast<int32_t>(s) * D, T, D) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::dflash2_commit_context_kv(MuseSeqState& seq,
                                                       int32_t start_pos,
                                                       int32_t count,
                                                       bool use_pinned_pos) {
  if (!dflash2_.enabled || count <= 0) return LOOM_OK;
  LoomStatus st = ensure_scratch(count);
  if (st != LOOM_OK) return st;
  st = ensure_dflash2_kv_capacity(seq, start_pos + count + dflash2_.block_size);
  if (st != LOOM_OK) return st;

  const int32_t D = static_cast<int32_t>(dflash2_.hidden_size);
  const int32_t Hq = static_cast<int32_t>(dflash2_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(dflash2_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(dflash2_.head_dim);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;

  const int32_t* pos_src = nullptr;
  if (use_pinned_pos && count <= kPinMetaCap && h_meta_pin_.data() != nullptr) {
    int32_t* pp = pin_commit_pos();
    for (int32_t i = 0; i < count; ++i) pp[i] = start_pos + i;
    pos_src = pp;
  } else {
    host_positions_.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) host_positions_[static_cast<size_t>(i)] = start_pos + i;
    pos_src = host_positions_.data();
  }
  if (loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, pos_src,
                           static_cast<size_t>(count) * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }
  const auto* d_pos = static_cast<const int32_t*>(scratch_.positions.ptr);

  /* 1. Project concatenated target hidden states + 5L context KV scatter (CUDA-Graphed for count <= block_size!). */
  const size_t kv_dst_off = static_cast<size_t>(start_pos) * static_cast<size_t>(KV_DIM) * 2u;
  auto run_commit_body = [&](bool graph_mode) -> LoomStatus {
    LoomStatus lst = run_nvfp4_linear_bf16(dflash2_.fc, scratch_.dflash2_aux_h.ptr, count, scratch_.dflash2_ctx.ptr);
    if (lst != LOOM_OK) return lst;
    const int32_t hn_rc = dflash2_.use_gemma_norm
        ? qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.dflash2_ctx.ptr, dflash2_.hidden_norm.ptr,
                                         count, D, 1, dflash2_.rms_norm_eps, scratch_.dflash2_ctx.ptr)
        : loom_cuda_rmsnorm_bf16(stream_, scratch_.dflash2_ctx.ptr, dflash2_.hidden_norm.ptr,
                                 count, D, dflash2_.rms_norm_eps, scratch_.dflash2_ctx.ptr);
    if (hn_rc != 0) return LOOM_ERR_CUDA;

    for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
      const auto& dl = dflash2_.layers[i];
      auto& kv = seq.dflash2_kv_caches[i];
      void* k_buf = scratch_.dflash2_ctx_k.ptr;
      const void* v_src = scratch_.dflash2_ctx_v.ptr;
      int32_t k_src_stride = KV_DIM;
      int32_t v_src_stride = KV_DIM;
      int32_t v_src_off = 0;
      if (dl.qkv_fused) {
        if (count <= dflash2_.block_size) {
          /* Single fused K+V projection ([Q_DIM .. Q_DIM + 2*KV_DIM]) cuts 10 tiny GEMMs down to 5! */
          lst = run_nvfp4_slice_bf16(dl.qkv_proj, Q_DIM, 2 * KV_DIM,
                                     scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_qkv.ptr);
          if (lst != LOOM_OK) return lst;
          v_src = scratch_.dflash2_qkv.ptr;
          v_src_stride = 2 * KV_DIM;
          v_src_off = KV_DIM;
          if (count == 1) {
            k_buf = scratch_.dflash2_qkv.ptr;
            k_src_stride = 2 * KV_DIM;
          } else {
            if (loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_qkv.ptr, 2 * KV_DIM, 0,
                                            scratch_.dflash2_ctx_k.ptr, KV_DIM, 0, count, KV_DIM) != 0) {
              return LOOM_ERR_CUDA;
            }
          }
        } else {
          if ((lst = run_nvfp4_slice_bf16(dl.qkv_proj, Q_DIM, KV_DIM,
                                          scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_ctx_k.ptr)) != LOOM_OK ||
              (lst = run_nvfp4_slice_bf16(dl.qkv_proj, Q_DIM + KV_DIM, KV_DIM,
                                          scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_ctx_v.ptr)) != LOOM_OK) {
            return lst;
          }
        }
      } else {
        if ((lst = run_nvfp4_linear_bf16(dl.k_proj, scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_ctx_k.ptr)) != LOOM_OK ||
            (lst = run_nvfp4_linear_bf16(dl.v_proj, scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_ctx_v.ptr)) != LOOM_OK) {
          return lst;
        }
      }

      const int32_t kn_rc = dflash2_.use_gemma_norm
          ? qwen4_ops_->rmsnorm_plus1_bf16(stream_, k_buf, dl.k_norm.ptr,
                                           count * Hkv, HD, 1, dflash2_.rms_norm_eps, k_buf)
          : loom_cuda_rmsnorm_bf16(stream_, k_buf, dl.k_norm.ptr,
                                   count * Hkv, HD, dflash2_.rms_norm_eps, k_buf);
      if (kn_rc != 0 ||
          qwen4_ops_->rope_neox_partial_bf16(stream_, k_buf, d_pos,
                                             count, Hkv, HD, HD, dflash2_.rope_theta) != 0 ||
          scatter_df_kv_rows(qwen4_ops_, stream_, k_buf, k_src_stride, 0,
                             kv.k_cache.ptr, kv_dst_off, d_pos, count, KV_DIM, kv.ring_cap, graph_mode) != 0 ||
          scatter_df_kv_rows(qwen4_ops_, stream_, v_src, v_src_stride, v_src_off,
                             kv.v_cache.ptr, kv_dst_off, d_pos, count, KV_DIM, kv.ring_cap, graph_mode) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };

  if (cuda_graph_enabled_ && !unified_memory_ && count <= dflash2_.block_size) {
    const uint64_t kv_sig = seq.dflash2_kv_sig();
    const void* aux_ptr = scratch_.dflash2_aux_h.ptr;
    for (const auto& g : seq.dflash2_commit_graphs) {
      if (g.graph && g.count == count && g.kv_sig == kv_sig && g.aux_ptr == aux_ptr) {
        if (loom_cuda_graph_launch(g.graph.exec, stream_) != 0) return LOOM_ERR_CUDA;
        seq.dflash2_ctx_len = start_pos + count;
        return LOOM_OK;
      }
    }
    GraphExec captured;
    if (runtime::capture_graph_guarded(stream_, [&]() { return run_commit_body(true); }, captured)) {
      if (loom_cuda_graph_launch(captured.exec, stream_) != 0) return LOOM_ERR_CUDA;
      seq.dflash2_commit_graphs.push_back({std::move(captured), count, kv_sig, aux_ptr});
      seq.dflash2_ctx_len = start_pos + count;
      return LOOM_OK;
    }
  }

  st = run_commit_body(/*graph_mode=*/false);
  if (st != LOOM_OK) return st;

  seq.dflash2_ctx_len = start_pos + count;
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::decode_verify_dflash2(MuseSeqState& seq,
                                                   int32_t last_token,
                                                   uint32_t draft_k,
                                                   const LoomSamplingParams& sampling,
                                                   uint32_t* out_accepted_count,
                                                   int32_t* out_accepted_tokens,
                                                   LoomTokenLogprob* out_logprobs) {
  const int32_t start_pos = seq.seq_len;
  const int32_t max_ctx = static_cast<int32_t>(max_context_len_);
  if (start_pos < 0 || start_pos + 1 > max_ctx) return LOOM_ERR_INVALID_ARG;

  const uint32_t K = clamp_draft_k_to_context(
      draft_k, static_cast<uint32_t>(dflash2_.num_proposals),
      static_cast<uint32_t>(start_pos), max_context_len_);
  const int32_t B = dflash2_.block_size;        /* 16 */
  const int32_t PROPS = dflash2_.num_proposals; /* 15 */
  const int32_t TOPK = dflash2_.selector_top_k; /* 16 */
  const int32_t RANK = dflash2_.selector_rank;  /* 256 */

  if (K == 0u || !dflash2_.enabled || seq.dflash2_ctx_len != start_pos ||
      start_pos + static_cast<int32_t>(K) + 1 + B > max_ctx || has_sequence_logit_mask(seq.seq_id)) {
    int32_t next_tok = cfg_.eos_token_id;
    /* Keep DFlash-2 context KV synchronized across temporary draft_k==0 (e.g. concurrent batches,
     * AdaptiveDraftController backoff/probe) and logit-masked steps so speculative decoding can
     * immediately recover when draft_k > 0 resumes. */
    const bool keep_dflash_ctx = dflash2_.enabled && (seq.dflash2_ctx_len == start_pos);
    LoomStatus st = forward_tokens_commit(seq, &last_token, 1, /*emit_next_token=*/true,
                                          sampling, &next_tok, out_logprobs, keep_dflash_ctx);
    if (st != LOOM_OK) return st;
    *out_accepted_count = 1u;
    out_accepted_tokens[0] = next_tok;
    return LOOM_OK;
  }

  const int32_t actual_k = static_cast<int32_t>(K);
  const int32_t actual_T = actual_k + 1;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t Hq = static_cast<int32_t>(dflash2_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(dflash2_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(dflash2_.head_dim);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t QKV_DIM = Q_DIM + 2 * KV_DIM;
  const int32_t I_df = static_cast<int32_t>(dflash2_.intermediate_size);
  const int32_t CONV_N = 2 * dflash2_.conv_taps * (D / dflash2_.conv_group_size);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int32_t norm_plus1 = dflash2_.use_gemma_norm ? 1 : 0;
  const int32_t causal_flag = dflash2_.is_causal ? 1 : 0;

  LoomStatus st = ensure_scratch(std::max<int32_t>(B, actual_T));
  if (st != LOOM_OK) return st;
  st = ensure_seq_kv_capacity(seq, start_pos + actual_T);
  if (st != LOOM_OK) return st;
  /* Reserve full post-commit capacity (start_pos + max_acc + B) before any sequence mutation
   * so OOM remains cleanly retryable rather than tripping LOOM_ERR_SEQ_CORRUPT during commit. */
  st = ensure_dflash2_kv_capacity(seq, start_pos + actual_T + B);
  if (st != LOOM_OK) return st;
  reserve_token_history(seq.token_history, static_cast<size_t>(actual_T));

  /* 1. Prepare 16-token DFlash-2 draft block: [last_token, mask_token_id * 15] in pinned host memory. */
  int32_t* block_ids = pin_draft_tok();
  int32_t* block_pos = pin_draft_pos();
  block_ids[0] = last_token;
  for (int32_t i = 1; i < B; ++i) block_ids[i] = dflash2_.mask_token_id;
  for (int32_t i = 0; i < B; ++i) block_pos[i] = start_pos + i;

  if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, block_ids, static_cast<size_t>(B) * sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, block_pos, static_cast<size_t>(B) * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }

  const auto* d_tok = static_cast<const int32_t*>(scratch_.token_ids.ptr);
  const auto* d_pos = static_cast<const int32_t*>(scratch_.positions.ptr);
  const void* scored_h = static_cast<const uint8_t*>(scratch_.dflash2_draft_h.ptr) + static_cast<size_t>(D) * 2u;
  auto* topk_ids_dev = static_cast<int32_t*>(scratch_.dflash2_sel_pkt.ptr);
  auto* topk_vals_dev = reinterpret_cast<float*>(
      static_cast<uint8_t*>(scratch_.dflash2_sel_pkt.ptr) + scratch_.dflash2_sel_vals_off);
  void* sel_proj_dev = static_cast<uint8_t*>(scratch_.dflash2_sel_pkt.ptr) + scratch_.dflash2_sel_proj_off;

  auto run_df_norm = [&](const void* src, const void* w, int32_t rows, int32_t dim, void* dst) -> int32_t {
    return dflash2_.use_gemma_norm
        ? qwen4_ops_->rmsnorm_plus1_bf16(stream_, src, w, rows, dim, 1, dflash2_.rms_norm_eps, dst)
        : loom_cuda_rmsnorm_bf16(stream_, src, w, rows, dim, dflash2_.rms_norm_eps, dst);
  };

  auto run_df_conv_proj = [&](const void* a, const void* w, void* out) -> int32_t {
    if (muse_ops_->bf16_gemm_m16_sk_bf16 && B <= 16 && (D & 63) == 0 && D >= 64) {
      int32_t sk = 8;
      while (sk > 1 &&
             (static_cast<size_t>(sk) * static_cast<size_t>(B) * static_cast<size_t>(CONV_N) > scratch_.gemm_split_ws_elems ||
              !scratch_.gemm_split_ws.ptr)) {
        sk /= 2;
      }
      return muse_ops_->bf16_gemm_m16_sk_bf16(
          stream_, a, w, B, CONV_N, D, sk,
          (sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr, out);
    }
    return loom_cuda_gemm_bf16(stream_, a, w, nullptr, B, CONV_N, D, 1.0f, 0.0f, out);
  };

  auto run_dflash2_body = [&](bool graph_mode) -> LoomStatus {
    /* CRITICAL: DFlash-2 embeds tokens WITHOUT MuseGlimmer's embed_norm (modeling_muse_glimmer.py:417)! */
    if (muse_ops_->nvfp4_embed_lookup_bf16(stream_, embed_tokens_.weight.ptr, embed_tokens_.scale_linear.ptr,
                                           embed_tokens_.scale2, d_tok, B, V, D,
                                           /*apply_rmsnorm=*/0, cfg_.rms_norm_eps,
                                           scratch_.dflash2_h.ptr, nullptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
      const auto& dl = dflash2_.layers[i];
      auto& kv = seq.dflash2_kv_caches[i];
      const int32_t swa_eff = (dl.swa_window > 0) ? (dl.swa_window - 1) : 0;

      /* 1a. Attention sublayer */
      if (run_df_norm(scratch_.dflash2_h.ptr, dl.input_layernorm.ptr, B, D, scratch_.dflash2_norm.ptr) != 0 ||
          run_df_conv_proj(scratch_.dflash2_norm.ptr, dl.attn_conv.kernel_projection.ptr, scratch_.dflash2_conv_delta.ptr) != 0 ||
          qwen4_ops_->dflash_grouped_conv_bf16(stream_, scratch_.dflash2_norm.ptr, scratch_.dflash2_conv_delta.ptr,
                                               dl.attn_conv.base_kernel.ptr, B, D, B,
                                               dflash2_.conv_taps, dflash2_.conv_group_size,
                                               /*side=*/0, scratch_.dflash2_conv_in.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      if (dl.qkv_fused) {
        LoomStatus lst = run_nvfp4_linear_bf16(dl.qkv_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_qkv.ptr);
        if (lst != LOOM_OK) return lst;
      } else {
        LoomStatus lst = run_nvfp4_linear_bf16(dl.q_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_q.ptr);
        if (lst != LOOM_OK) return lst;
        if (loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_q.ptr, Q_DIM, 0,
                                        scratch_.dflash2_qkv.ptr, QKV_DIM, 0, B, Q_DIM) != 0) {
          return LOOM_ERR_CUDA;
        }
        lst = run_nvfp4_linear_bf16(dl.k_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_ctx_k.ptr);
        if (lst != LOOM_OK) return lst;
        if (loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_ctx_k.ptr, KV_DIM, 0,
                                        scratch_.dflash2_qkv.ptr, QKV_DIM, Q_DIM, B, KV_DIM) != 0) {
          return LOOM_ERR_CUDA;
        }
        lst = run_nvfp4_linear_bf16(dl.v_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_ctx_v.ptr);
        if (lst != LOOM_OK) return lst;
        if (loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_ctx_v.ptr, KV_DIM, 0,
                                        scratch_.dflash2_qkv.ptr, QKV_DIM, Q_DIM + KV_DIM, B, KV_DIM) != 0) {
          return LOOM_ERR_CUDA;
        }
      }

      const LoomQkvPrepDesc qkv_prep{
          .fused_bf16 = scratch_.dflash2_qkv.ptr,
          .q_norm_w_bf16 = dl.q_norm.ptr,
          .k_norm_w_bf16 = dl.k_norm.ptr,
          .pos_dev = d_pos,
          .slot_map_opt = nullptr,
          .num_tokens = B,
          .num_q_heads = Hq,
          .num_kv_heads = Hkv,
          .head_dim = HD,
          .rotary_dim = HD,
          .idx_q_dim = 0,
          .idx_d = 0,
          .ring_cap = kv.ring_cap,
          .norm_plus_one = norm_plus1,
          .rope_theta = dflash2_.rope_theta,
          .eps = dflash2_.rms_norm_eps,
          .q_out_bf16 = scratch_.dflash2_q.ptr,
          .gate_out_bf16 = nullptr,
          .k_out_bf16 = kv.k_cache.ptr,
          .v_out_bf16 = kv.v_cache.ptr,
          .idx_qk_out_opt = nullptr,
          .idx_k_raw_dst_opt = nullptr,
      };
      if (loom::runtime::call_desc(qwen4_ops_->dflash_qkv_prep_ring_bf16, stream_, qkv_prep) != 0) {
        return LOOM_ERR_CUDA;
      }

      if (muse_ops_->gqa_attn_d128_splitk_bf16) {
        const int32_t df_sk =
            (B <= 16 && scratch_.attn_split_ws.ptr &&
             16u * static_cast<size_t>(Hq) * 4u * 130u <= scratch_.attn_split_ws_elems)
                ? 4
                : 1;
        const LoomMuseGqaAttnDesc df_attn{
            .q_bf16 = scratch_.dflash2_q.ptr,
            .k_cache_bf16 = kv.k_cache.ptr,
            .v_cache_bf16 = kv.v_cache.ptr,
            .q_positions_dev = d_pos,
            .num_q_tokens = B,
            .kv_len = graph_mode ? 0 : (start_pos + B),
            .kv_ring_cap = kv.ring_cap,
            .swa_window = swa_eff,
            .is_causal = causal_flag, /* 0 (bidirectional) for Muse Glimmer 1.5 DFlash-2! */
            .num_q_heads = Hq,
            .num_kv_heads = Hkv,
            .head_dim = HD,
            .attn_scale = attn_scale,
            .split_k = df_sk,
            .split_workspace_f32 = (df_sk > 1) ? static_cast<float*>(scratch_.attn_split_ws.ptr) : nullptr,
            .out_bf16 = scratch_.dflash2_attn_out.ptr,
        };
        if (muse_ops_->gqa_attn_d128_splitk_bf16(stream_, &df_attn) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else {
        const LoomGqaAttnDesc df_attn{
            .q_bf16 = scratch_.dflash2_q.ptr,
            .k_cache = kv.k_cache.ptr,
            .k_sf_cache = nullptr,
            .v_cache = kv.v_cache.ptr,
            .v_sf_cache = nullptr,
            .q_positions_dev = d_pos,
            .topk_indices_opt = nullptr,
            .topk_width = 0,
            .num_q_tokens = B,
            .kv_len = graph_mode ? 0 : (start_pos + B),
            .kv_ring_cap = kv.ring_cap,
            .swa_window = swa_eff,
            .is_causal = causal_flag, /* 0 (bidirectional) for Muse Glimmer 1.5 DFlash-2! */
            .num_q_heads = Hq,
            .num_kv_heads = Hkv,
            .head_dim = HD,
            .attn_scale = attn_scale,
            .split_k = 0,
            .split_workspace_f32 = nullptr,
            .out_bf16 = scratch_.dflash2_attn_out.ptr,
        };
        if (loom::runtime::call_desc(qwen4_ops_->gqa_attn_dflash_ring_ex_bf16, stream_, df_attn) != 0) {
          return LOOM_ERR_CUDA;
        }
      }

      LoomStatus lst = run_nvfp4_linear_bf16(dl.o_proj, scratch_.dflash2_attn_out.ptr, B, scratch_.dflash2_conv_in.ptr);
      if (lst != LOOM_OK) return lst;
      if (qwen4_ops_->dflash_grouped_conv_add_bf16(stream_, scratch_.dflash2_conv_in.ptr,
                                                   scratch_.dflash2_conv_delta.ptr, dl.attn_conv.base_kernel.ptr,
                                                   B, D, B, dflash2_.conv_taps, dflash2_.conv_group_size,
                                                   /*side=*/1, scratch_.dflash2_h.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* 1b. MLP sublayer */
      if (run_df_norm(scratch_.dflash2_h.ptr, dl.post_attention_layernorm.ptr, B, D, scratch_.dflash2_norm.ptr) != 0 ||
          run_df_conv_proj(scratch_.dflash2_norm.ptr, dl.mlp_conv.kernel_projection.ptr, scratch_.dflash2_conv_delta.ptr) != 0 ||
          qwen4_ops_->dflash_grouped_conv_bf16(stream_, scratch_.dflash2_norm.ptr, scratch_.dflash2_conv_delta.ptr,
                                               dl.mlp_conv.base_kernel.ptr, B, D, B,
                                               dflash2_.conv_taps, dflash2_.conv_group_size,
                                               /*side=*/0, scratch_.dflash2_conv_in.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      if (dl.gate_up_fused) {
        lst = run_nvfp4_linear_bf16(dl.gate_up_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_mlp_gu.ptr);
        if (lst != LOOM_OK) return lst;
        if (qwen4_ops_->swiglu_split_bf16(stream_, scratch_.dflash2_mlp_gu.ptr, B, I_df, scratch_.dflash2_mlp_mid.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else {
        auto* g_buf = scratch_.dflash2_mlp_gu.ptr;
        auto* u_buf = static_cast<uint8_t*>(scratch_.dflash2_mlp_gu.ptr) +
                      static_cast<size_t>(B) * static_cast<size_t>(I_df) * 2u;
        if ((lst = run_nvfp4_linear_bf16(dl.gate_proj, scratch_.dflash2_conv_in.ptr, B, g_buf)) != LOOM_OK ||
            (lst = run_nvfp4_linear_bf16(dl.up_proj, scratch_.dflash2_conv_in.ptr, B, u_buf)) != LOOM_OK) {
          return lst;
        }
        if (loom_cuda_swiglu_bf16(stream_, g_buf, u_buf,
                                  static_cast<int64_t>(B) * static_cast<int64_t>(I_df), 0.0f,
                                  scratch_.dflash2_mlp_mid.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      }

      lst = run_nvfp4_linear_bf16(dl.down_proj, scratch_.dflash2_mlp_mid.ptr, B, scratch_.dflash2_conv_in.ptr);
      if (lst != LOOM_OK) return lst;
      if (qwen4_ops_->dflash_grouped_conv_add_bf16(stream_, scratch_.dflash2_conv_in.ptr,
                                                   scratch_.dflash2_conv_delta.ptr, dl.mlp_conv.base_kernel.ptr,
                                                   B, D, B, dflash2_.conv_taps, dflash2_.conv_group_size,
                                                   /*side=*/1, scratch_.dflash2_h.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 1c. Final draft norm -> target NVFP4 lm_head + output_multiplier + tanh softcap -> Top-16 + hidden_proj. */
    if (run_df_norm(scratch_.dflash2_h.ptr, dflash2_.final_norm.ptr, B, D, scratch_.dflash2_draft_h.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    LoomStatus lst = run_nvfp4_linear_f32out(lm_head_, scored_h, PROPS, static_cast<float*>(scratch_.logits_f32.ptr));
    if (lst != LOOM_OK) return lst;
    if (muse_ops_->logit_scale_softcap_f32(stream_, static_cast<float*>(scratch_.logits_f32.ptr),
                                           PROPS, V, cfg_.output_multiplier,
                                           cfg_.final_logit_softcapping) != 0 ||
        loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                          PROPS, V, TOPK, topk_ids_dev, topk_vals_dev) != 0 ||
        loom_cuda_gemm_bf16(stream_, scored_h, dflash2_.sel_hidden_proj.ptr, nullptr,
                            PROPS, RANK, D, 1.0f, 0.0f, sel_proj_dev) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (!unified_memory_ &&
        loom_cuda_memcpy_d2h(stream_, h_dflash2_sel_pin_.data(), scratch_.dflash2_sel_pkt.ptr,
                             scratch_.dflash2_sel_pkt_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };

  if (cuda_graph_enabled_ && !unified_memory_) {
    const uint64_t kv_sig = seq.dflash2_kv_sig();
    if (seq.dflash2_draft_graph && seq.dflash2_graph_kv_sig == kv_sig &&
        seq.dflash2_graph_h_ptr == scratch_.dflash2_h.ptr) {
      if (loom_cuda_graph_launch(seq.dflash2_draft_graph.exec, stream_) != 0) return LOOM_ERR_CUDA;
    } else if (!seq.dflash2_graph_warm) {
      st = run_dflash2_body(/*graph_mode=*/true);
      if (st != LOOM_OK) return st;
      seq.dflash2_graph_warm = true;
    } else {
      GraphExec captured;
      if (runtime::capture_graph_guarded(stream_, [&]() { return run_dflash2_body(true); }, captured)) {
        if (loom_cuda_graph_launch(captured.exec, stream_) != 0) return LOOM_ERR_CUDA;
        seq.dflash2_draft_graph = std::move(captured);
        seq.dflash2_graph_kv_sig = kv_sig;
        seq.dflash2_graph_h_ptr = scratch_.dflash2_h.ptr;
      } else {
        st = run_dflash2_body(/*graph_mode=*/false);
        if (st != LOOM_OK) return st;
      }
    }
  } else {
    st = run_dflash2_body(/*graph_mode=*/false);
    if (st != LOOM_OK) return st;
  }

  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  const auto* h_sel_base = unified_memory_
      ? static_cast<const uint8_t*>(scratch_.dflash2_sel_pkt.ptr)
      : h_dflash2_sel_pin_.data();
  const auto* h_cand_ids = reinterpret_cast<const int32_t*>(h_sel_base);
  const auto* h_unary = reinterpret_cast<const float*>(h_sel_base + scratch_.dflash2_sel_vals_off);
  const auto* h_proj_bf16 = reinterpret_cast<const uint16_t*>(h_sel_base + scratch_.dflash2_sel_proj_off);

  /* 2. Greedy left-to-right Rank-256 Top-16 CandidateSelector walk (~15 us on CPU). */
  int32_t verify_toks[MuseSeqState::kMaxDraftK + 1];
  verify_toks[0] = last_token;
  {
    int32_t pred = last_token;
    float qvec[512];
    for (int32_t e = 0; e < actual_k; ++e) {
      const uint16_t* pred_row = (pred >= 0 && pred < V)
          ? (dflash2_.pred_codebook_bf16 + static_cast<size_t>(pred) * static_cast<size_t>(RANK))
          : nullptr;
      const uint16_t* ph_row = h_proj_bf16 + static_cast<size_t>(e) * static_cast<size_t>(RANK);
      if (pred_row) {
        for (int32_t r = 0; r < RANK; ++r) {
          qvec[r] = runtime::bf16_to_f32_host(pred_row[r]) * runtime::bf16_to_f32_host(ph_row[r]);
        }
      } else {
        std::memset(qvec, 0, static_cast<size_t>(RANK) * sizeof(float));
      }

      int32_t best_tok = h_cand_ids[e * TOPK];
      float best_score = -std::numeric_limits<float>::infinity();
      for (int32_t c = 0; c < TOPK; ++c) {
        const int32_t cid = h_cand_ids[e * TOPK + c];
        if (cid < 0 || cid >= V) continue;
        const uint16_t* succ_row = dflash2_.succ_codebook_bf16 + static_cast<size_t>(cid) * static_cast<size_t>(RANK);
        float dot = 0.0f;
        for (int32_t r = 0; r < RANK; ++r) {
          dot += qvec[r] * runtime::bf16_to_f32_host(succ_row[r]);
        }
        const float sc = h_unary[e * TOPK + c] + dot;
        if (sc > best_score) {
          best_score = sc;
          best_tok = cid;
        }
      }
      verify_toks[1 + e] = best_tok;
      pred = best_tok;
    }
  }

  /* 3. Target Verification over [last_token, T1..T_k] (pure attention: 0-cost KV rollback!). */
  bool mutated = true;
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };
  return run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    const bool has_penalties = sampling::has_logit_penalties(sampling);
    const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sampling);
    const bool fast_greedy = (sampling.temperature <= 0.0f) && !has_penalties && !need_lp;

    st = run_target_step(seq, verify_toks, start_pos, actual_T,
                         /*emit_logits=*/true, /*emit_argmax=*/fast_greedy, /*capture_aux=*/true);
    if (st != LOOM_OK) return fail_corrupt();

    uint32_t acc = 1u;
    int32_t local_acc[MuseSeqState::kMaxDraftK + 1] = {};
    if (fast_greedy) {
      if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
      const int32_t* argmax_host = unified_memory_
          ? static_cast<const int32_t*>(scratch_.argmax_id.ptr)
          : pin_argmax();
      acc = 0u;
      for (int32_t i = 0; i < actual_k; ++i) {
        const int32_t t_tok = argmax_host[i];
        local_acc[acc++] = t_tok;
        if (t_tok != verify_toks[i + 1]) break;
      }
      if (acc == static_cast<uint32_t>(actual_k) &&
          local_acc[actual_k - 1] == verify_toks[actual_k]) {
        local_acc[acc++] = argmax_host[actual_k];
      }
    } else {
      auto* h_logits = h_logits_pin_.as<float>();
      if (loom_cuda_memcpy_d2h(stream_, h_logits, scratch_.logits_f32.ptr,
                               static_cast<size_t>(actual_T) * static_cast<size_t>(V) * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(stream_) != 0) {
        return fail_corrupt();
      }
      acc = sampling::verify_spec_rows(
          h_logits, nullptr, nullptr, 0, V, sampling, seq.rng_seed, start_pos,
          actual_k, verify_toks, seq.token_history.data(), seq.token_history.size(),
          local_acc, sampler_ws_, out_logprobs);
    }

    /* 4. Commit accepted `acc` target context rows into DFlash-2 KV cache & advance sequence state. */
    st = dflash2_commit_context_kv(seq, start_pos, static_cast<int32_t>(acc), /*use_pinned_pos=*/true);
    if (st != LOOM_OK) return fail_corrupt();

    for (uint32_t i = 0; i < acc; ++i) {
      seq.token_history.push_back(verify_toks[i]);
      out_accepted_tokens[i] = local_acc[i];
    }
    seq.seq_len = start_pos + static_cast<int32_t>(acc);
    *out_accepted_count = acc;
    ++total_spec_verify_steps_;
    total_spec_accepted_ += acc;
    return LOOM_OK;
  });
}

}  // namespace loom
