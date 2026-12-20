#include "models/muse_glimmer/muse_glimmer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace loom {

int32_t MuseGlimmerModel::choose_w4a16_sk(int32_t n, int32_t k) const {
  int32_t sk = 1;
  if (n > 65536) {
    sk = 1;
  } else if (n <= 10240 && k >= 16384) {
    sk = 8;
  } else if (n <= 2048 && k >= 4096) {
    sk = unified_memory_ ? 4 : 8;
  } else if (!unified_memory_ && n <= 10240 && k >= 6656) {
    /* On CUDA SM120a, TK=256 W4A16 achieves higher DRAM efficiency on qkvg at sk=2 and halves reduce traffic. */
    sk = 2;
  } else if (n <= 10240 && k >= 4096) {
    sk = 4;
  } else if (unified_memory_ && n >= 16384 && k >= 4096) {
    sk = 2;
  }
  /* Capacity bound uses fixed M=16 so sk depends ONLY on (n, k) for 0-ULP M=1..16 parity. */
  while (sk > 1 &&
         (static_cast<size_t>(sk) * 16u * static_cast<size_t>(n) > scratch_.gemm_split_ws_elems ||
          !scratch_.gemm_split_ws.ptr)) {
    sk /= 2;
  }
  return sk;
}

LoomStatus MuseGlimmerModel::run_nvfp4_linear_bf16(const MuseNvfp4Mat& w,
                                                   const void* a_bf16,
                                                   int32_t m,
                                                   void* out_bf16) {
  /* 1. Large-M prefill (m > 16): CUTLASS SM120 W4A4 TensorCore GEMM when swizzled scales exist. */
  if (m > 16 && w.use_w4a4 && hy4_ops_ && scratch_.nvfp4_act_q.ptr && scratch_.nvfp4_act_sf.ptr) {
    if (hy4_ops_->quantize_bf16_to_nvfp4(stream_, a_bf16, m, w.cols, w.input_scale,
                                         scratch_.nvfp4_act_q.ptr, scratch_.nvfp4_act_sf.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    const float alpha = w.input_scale * w.scale2;
    if (hy4_ops_->nvfp4_gemm(stream_, scratch_.nvfp4_act_q.ptr, scratch_.nvfp4_act_sf.ptr,
                             w.weight.ptr, w.scale_swizzled.ptr, m, w.rows, w.cols, alpha, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  /* 2. Decode & DFlash-2 verify (m <= 16) on calibrated NVFP4 MLP tensors: native SM120 W4A4 MMA
   *    (1,500+ GB/s cold DRAM, linear scales, deterministic Split-K, 0-ULP M=1..16 parity). */
  if (m <= 16 && w.allow_w4a4_decode && w.input_scale > 0.0f &&
      muse_ops_->nvfp4_w4a4_linear_sk_bf16 && scratch_.nvfp4_act_q_lin.ptr &&
      scratch_.nvfp4_act_sf_lin.ptr && w.cols >= 256 && ((w.cols & 255) == 0) &&
      w.cols <= scratch_.nvfp4_act_lin_max_k) {
    int32_t sk = (w.rows <= 10240 && w.cols >= 16384) ? 6 : 1;
    if (sk > 1 &&
        (static_cast<size_t>(sk) * 16u * static_cast<size_t>(w.rows) > scratch_.gemm_split_ws_elems ||
         !scratch_.gemm_split_ws.ptr)) {
      sk = 1;
    }
    if (muse_ops_->nvfp4_w4a4_linear_sk_bf16(
            stream_, a_bf16, w.input_scale, w.weight.ptr, w.scale_linear.ptr, w.scale2,
            m, w.rows, w.cols, sk, scratch_.nvfp4_act_q_lin.ptr, scratch_.nvfp4_act_sf_lin.ptr,
            (sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  /* 3. Decode & DFlash-2 verify (m <= 16) on W4A16_NVFP4 projections (and all Apple Metal 4 layers):
   *    bank-free Split-K W4A16 TC (CUDA) / bit-trick Split-K 16x16x128 MPP (Metal 4). */
  if (m <= 16 && muse_ops_->nvfp4_w4a16_linear_sk) {
    const int32_t sk = choose_w4a16_sk(w.rows, w.cols);
    if (muse_ops_->nvfp4_w4a16_linear_sk(
            stream_, a_bf16, w.weight.ptr, w.scale_linear.ptr, w.scale2,
            m, w.rows, w.cols, sk, /*f32_out=*/0,
            (sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (qwen4_ops_->nvfp4_linear_bf16(stream_, a_bf16, w.weight.ptr, w.scale_linear.ptr,
                                    w.scale2, m, w.rows, w.cols, out_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::run_nvfp4_slice_bf16(const MuseNvfp4Mat& w,
                                                  int32_t row_off,
                                                  int32_t num_rows,
                                                  const void* a_bf16,
                                                  int32_t m,
                                                  void* out_bf16) {
  const auto* w_ptr = static_cast<const uint8_t*>(w.weight.ptr) +
                      static_cast<size_t>(row_off) * static_cast<size_t>(w.cols / 2);
  const auto* sf_ptr = static_cast<const uint8_t*>(w.scale_linear.ptr) +
                       static_cast<size_t>(row_off) * static_cast<size_t>(w.cols / 16);
  if (m <= 16 && muse_ops_->nvfp4_w4a16_linear_sk) {
    const int32_t sk = choose_w4a16_sk(num_rows, w.cols);
    if (muse_ops_->nvfp4_w4a16_linear_sk(
            stream_, a_bf16, w_ptr, sf_ptr, w.scale2, m, num_rows, w.cols, sk, /*f32_out=*/0,
            (sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (qwen4_ops_->nvfp4_linear_bf16(stream_, a_bf16, w_ptr, sf_ptr, w.scale2, m, num_rows, w.cols, out_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::run_nvfp4_linear_f32out(const MuseNvfp4Mat& w,
                                                     const void* a_bf16,
                                                     int32_t m,
                                                     float* out_f32) {
  if (m <= 16 && muse_ops_->nvfp4_w4a16_linear_sk) {
    const int32_t sk = choose_w4a16_sk(w.rows, w.cols);
    if (muse_ops_->nvfp4_w4a16_linear_sk(
            stream_, a_bf16, w.weight.ptr, w.scale_linear.ptr, w.scale2,
            m, w.rows, w.cols, sk, /*f32_out=*/1,
            (sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr, out_f32) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (qwen4_ops_->nvfp4_linear_f32out(stream_, a_bf16, w.weight.ptr, w.scale_linear.ptr,
                                      w.scale2, m, w.rows, w.cols, out_f32) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::run_target_layers(MuseSeqState& seq,
                                               int32_t T,
                                               bool capture_aux,
                                               bool graph_mode) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t I = static_cast<int32_t>(cfg_.intermediate_size);
  const int32_t Hq = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(cfg_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t Q_DIM = static_cast<int32_t>(cfg_.q_dim());
  const int32_t KV_DIM = static_cast<int32_t>(cfg_.kv_dim());
  const int32_t QKVG_DIM = static_cast<int32_t>(cfg_.qkvg_dim());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int32_t swa_window_eff = (cfg_.sliding_window > 0u) ? static_cast<int32_t>(cfg_.sliding_window - 1u) : 0;
  const auto* d_tok = static_cast<const int32_t*>(scratch_.token_ids.ptr);
  const auto* d_pos = static_cast<const int32_t*>(scratch_.positions.ptr);

  /* 1. MuseGlimmerTextNormedEmbedding: NVFP4 dequant + weightless RMSNorm(eps=1e-5). */
  if (muse_ops_->nvfp4_embed_lookup_bf16(stream_, embed_tokens_.weight.ptr, embed_tokens_.scale_linear.ptr,
                                         embed_tokens_.scale2, d_tok, T, V, D,
                                         /*apply_rmsnorm=*/1, cfg_.rms_norm_eps,
                                         scratch_.h.ptr, nullptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const bool use_fused_norm = (muse_ops_->rmsnorm_plus1_add_prenorm_bf16 != nullptr);
  const int32_t want_attn_sk = unified_memory_ ? 4 : 8;
  const int32_t attn_sk =
      (T <= 16 && scratch_.attn_split_ws.ptr &&
       16u * static_cast<size_t>(Hq) * static_cast<size_t>(want_attn_sk) * 130u <= scratch_.attn_split_ws_elems)
          ? want_attn_sk
          : 1;

  /* 2. 52 Decoder Layers: [Local(SWA-2048, RoPE) x 3, Global(NoPE)] x 13. */
  if (active_num_layers_ > 0u && use_fused_norm) {
    if (qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.h.ptr, layers_[0].input_layernorm.ptr,
                                       T, D, 1, cfg_.rms_norm_eps, scratch_.h_norm.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto& lg = layers_[l];
    auto& kv = seq.kv_caches[l];

    /* 2a. Pre-attention centered RMSNorm (only unfused when fused post+res+pre norm is absent). */
    if (!use_fused_norm) {
      if (qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.h.ptr, lg.input_layernorm.ptr,
                                         T, D, 1, cfg_.rms_norm_eps, scratch_.h_norm.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 2b. Q/K/V/Gate projection (single fused NVFP4 linear in standard ModelOpt checkpoints). */
    if (lg.qkvg_fused) {
      LoomStatus st = run_nvfp4_linear_bf16(lg.qkvg_proj, scratch_.h_norm.ptr, T, scratch_.qkvg.ptr);
      if (st != LOOM_OK) return st;
    } else {
      /* Separate projections -> pack into scratch_.qkvg [T, QKVG_DIM] via strided copy. */
      LoomStatus st = run_nvfp4_linear_bf16(lg.q_proj, scratch_.h_norm.ptr, T, scratch_.attn_q.ptr);
      if (st != LOOM_OK) return st;
      if (loom_cuda_copy_strided_bf16(stream_, scratch_.attn_q.ptr, Q_DIM, 0,
                                      scratch_.qkvg.ptr, QKVG_DIM, 0, T, Q_DIM) != 0) {
        return LOOM_ERR_CUDA;
      }
      st = run_nvfp4_linear_bf16(lg.k_proj, scratch_.h_norm.ptr, T, scratch_.attn_out.ptr);
      if (st != LOOM_OK) return st;
      if (loom_cuda_copy_strided_bf16(stream_, scratch_.attn_out.ptr, KV_DIM, 0,
                                      scratch_.qkvg.ptr, QKVG_DIM, Q_DIM, T, KV_DIM) != 0) {
        return LOOM_ERR_CUDA;
      }
      st = run_nvfp4_linear_bf16(lg.v_proj, scratch_.h_norm.ptr, T, scratch_.attn_out.ptr);
      if (st != LOOM_OK) return st;
      if (loom_cuda_copy_strided_bf16(stream_, scratch_.attn_out.ptr, KV_DIM, 0,
                                      scratch_.qkvg.ptr, QKVG_DIM, Q_DIM + KV_DIM, T, KV_DIM) != 0) {
        return LOOM_ERR_CUDA;
      }
      st = run_nvfp4_linear_bf16(lg.gate_proj, scratch_.h_norm.ptr, T, scratch_.attn_gate.ptr);
      if (st != LOOM_OK) return st;
      if (loom_cuda_copy_strided_bf16(stream_, scratch_.attn_gate.ptr, Q_DIM, 0,
                                      scratch_.qkvg.ptr, QKVG_DIM, Q_DIM + 2 * KV_DIM, T, Q_DIM) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 2c. Fused split + weightless QK RMSNorm + Q*3.87 + Local RoPE / Global NoPE + KV cache scatter. */
    const LoomMuseQkvgPrepDesc prep_desc{
        .fused_qkvg_bf16 = scratch_.qkvg.ptr,
        .pos_dev = d_pos,
        .num_tokens = T,
        .num_q_heads = Hq,
        .num_kv_heads = Hkv,
        .head_dim = HD,
        .ring_cap = kv.ring_cap,
        .rope_theta = lg.rope_theta,
        .qk_scale_factor = cfg_.qk_scale_factor,
        .eps = cfg_.rms_norm_eps,
        .q_out_bf16 = scratch_.attn_q.ptr,
        .gate_out_bf16 = scratch_.attn_gate.ptr,
        .k_cache_bf16 = kv.k_cache.ptr,
        .v_cache_bf16 = kv.v_cache.ptr,
    };
    if (muse_ops_->muse_qkvg_prep_bf16(stream_, &prep_desc) != 0) {
      return LOOM_ERR_CUDA;
    }

    /* 2d. Causal GQA-16 Attention (SM120 TC Split-K / Metal 4 Direct-KV MPP Split-K; 0-ULP T=1==T=16). */
    if (muse_ops_->gqa_attn_d128_splitk_bf16) {
      const LoomMuseGqaAttnDesc attn_desc{
          .q_bf16 = scratch_.attn_q.ptr,
          .k_cache_bf16 = kv.k_cache.ptr,
          .v_cache_bf16 = kv.v_cache.ptr,
          .q_positions_dev = d_pos,
          .num_q_tokens = T,
          .kv_len = graph_mode ? 0 : (seq.seq_len + T),
          .kv_ring_cap = kv.ring_cap,
          .swa_window = lg.is_local ? swa_window_eff : 0,
          .is_causal = 1,
          .num_q_heads = Hq,
          .num_kv_heads = Hkv,
          .head_dim = HD,
          .attn_scale = attn_scale,
          .split_k = attn_sk,
          .split_workspace_f32 = (attn_sk > 1) ? static_cast<float*>(scratch_.attn_split_ws.ptr) : nullptr,
          .out_bf16 = scratch_.attn_out.ptr,
      };
      if (muse_ops_->gqa_attn_d128_splitk_bf16(stream_, &attn_desc) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      const LoomGqaAttnDesc attn_desc{
          .q_bf16 = scratch_.attn_q.ptr,
          .k_cache = kv.k_cache.ptr,
          .k_sf_cache = nullptr,
          .v_cache = kv.v_cache.ptr,
          .v_sf_cache = nullptr,
          .q_positions_dev = d_pos,
          .topk_indices_opt = nullptr,
          .topk_width = 0,
          .num_q_tokens = T,
          .kv_len = graph_mode ? 0 : (seq.seq_len + T),
          .kv_ring_cap = kv.ring_cap,
          .swa_window = lg.is_local ? swa_window_eff : 0,
          .is_causal = 1,
          .num_q_heads = Hq,
          .num_kv_heads = Hkv,
          .head_dim = HD,
          .attn_scale = attn_scale,
          .split_k = 0,
          .split_workspace_f32 = nullptr,
          .out_bf16 = scratch_.attn_out.ptr,
      };
      if (loom::runtime::call_desc(qwen4_ops_->gqa_attn_dflash_ring_ex_bf16, stream_, attn_desc) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 2e-f. Gated attention -> o_proj -> fused post_attention_layernorm + residual + pre_feedforward_layernorm. */
    if (loom_cuda_sigmoid_gate_mul_bf16(stream_, scratch_.attn_out.ptr, scratch_.attn_gate.ptr,
                                        static_cast<int64_t>(T) * static_cast<int64_t>(Q_DIM)) != 0) {
      return LOOM_ERR_CUDA;
    }
    LoomStatus st = run_nvfp4_linear_bf16(lg.o_proj, scratch_.attn_out.ptr, T, scratch_.sub_out.ptr);
    if (st != LOOM_OK) return st;
    if (use_fused_norm) {
      if (muse_ops_->rmsnorm_plus1_add_prenorm_bf16(
              stream_, scratch_.sub_out.ptr, lg.post_attention_layernorm.ptr, cfg_.post_norm_eps,
              scratch_.h.ptr, lg.pre_feedforward_layernorm.ptr, cfg_.rms_norm_eps,
              T, D, scratch_.h_norm.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (muse_ops_->rmsnorm_plus1_add_bf16(stream_, scratch_.sub_out.ptr, lg.post_attention_layernorm.ptr,
                                            T, D, cfg_.post_norm_eps, scratch_.h.ptr) != 0 ||
          qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.h.ptr, lg.pre_feedforward_layernorm.ptr,
                                         T, D, 1, cfg_.rms_norm_eps, scratch_.h_norm.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 2g. SwiGLU MLP (SM120 W4A4 + fused SwiGLU-quant on Blackwell CUDA; bit-trick Split-K MPP on Metal 4). */
    const bool fused_swiglu_w4a4 =
        (T <= 16) && lg.gate_up_fused && lg.mlp_down_proj.allow_w4a4_decode &&
        (lg.mlp_down_proj.input_scale > 0.0f) &&
        (muse_ops_->swiglu_split_quant_nvfp4_bf16 != nullptr) &&
        (muse_ops_->nvfp4_w4a4_linear_sk_bf16 != nullptr) &&
        (scratch_.nvfp4_act_q_lin.ptr != nullptr) &&
        (scratch_.nvfp4_act_sf_lin.ptr != nullptr) &&
        (I >= 256) && ((I & 255) == 0) && (I <= scratch_.nvfp4_act_lin_max_k);
    if (fused_swiglu_w4a4) {
      st = run_nvfp4_linear_bf16(lg.gate_up_proj, scratch_.h_norm.ptr, T, scratch_.mlp_gu.ptr);
      if (st != LOOM_OK) return st;
      int32_t down_sk = (D <= 10240 && I >= 16384) ? 6 : 1;
      if (down_sk > 1 &&
          (static_cast<size_t>(down_sk) * 16u * static_cast<size_t>(D) > scratch_.gemm_split_ws_elems ||
           !scratch_.gemm_split_ws.ptr)) {
        down_sk = 1;
      }
      if (muse_ops_->swiglu_split_quant_nvfp4_bf16(
              stream_, scratch_.mlp_gu.ptr, T, I, lg.mlp_down_proj.input_scale,
              scratch_.nvfp4_act_q_lin.ptr, scratch_.nvfp4_act_sf_lin.ptr) != 0 ||
          muse_ops_->nvfp4_w4a4_linear_sk_bf16(
              stream_, /*a_bf16_opt=*/nullptr, lg.mlp_down_proj.input_scale,
              lg.mlp_down_proj.weight.ptr, lg.mlp_down_proj.scale_linear.ptr, lg.mlp_down_proj.scale2,
              T, D, I, down_sk, scratch_.nvfp4_act_q_lin.ptr, scratch_.nvfp4_act_sf_lin.ptr,
              (down_sk > 1) ? static_cast<float*>(scratch_.gemm_split_ws.ptr) : nullptr,
              scratch_.sub_out.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (lg.gate_up_fused) {
        st = run_nvfp4_linear_bf16(lg.gate_up_proj, scratch_.h_norm.ptr, T, scratch_.mlp_gu.ptr);
        if (st != LOOM_OK) return st;
        if (qwen4_ops_->swiglu_split_bf16(stream_, scratch_.mlp_gu.ptr, T, I, scratch_.mlp_mid.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else {
        auto* gate_buf = scratch_.mlp_gu.ptr;
        auto* up_buf = static_cast<uint8_t*>(scratch_.mlp_gu.ptr) + static_cast<size_t>(T) * static_cast<size_t>(I) * 2u;
        if ((st = run_nvfp4_linear_bf16(lg.mlp_gate_proj, scratch_.h_norm.ptr, T, gate_buf)) != LOOM_OK ||
            (st = run_nvfp4_linear_bf16(lg.mlp_up_proj, scratch_.h_norm.ptr, T, up_buf)) != LOOM_OK) {
          return st;
        }
        if (loom_cuda_swiglu_bf16(stream_, gate_buf, up_buf,
                                  static_cast<int64_t>(T) * static_cast<int64_t>(I), 0.0f, scratch_.mlp_mid.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      st = run_nvfp4_linear_bf16(lg.mlp_down_proj, scratch_.mlp_mid.ptr, T, scratch_.sub_out.ptr);
      if (st != LOOM_OK) return st;
    }

    /* 2h. Post-FFN centered RMSNorm + residual (fused with next layer's input_layernorm for l < L-1). */
    if (use_fused_norm && (l + 1u < active_num_layers_)) {
      if (muse_ops_->rmsnorm_plus1_add_prenorm_bf16(
              stream_, scratch_.sub_out.ptr, lg.post_feedforward_layernorm.ptr, cfg_.post_norm_eps,
              scratch_.h.ptr, layers_[l + 1u].input_layernorm.ptr, cfg_.rms_norm_eps,
              T, D, scratch_.h_norm.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (muse_ops_->rmsnorm_plus1_add_bf16(stream_, scratch_.sub_out.ptr, lg.post_feedforward_layernorm.ptr,
                                            T, D, cfg_.post_norm_eps, scratch_.h.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 2i. DFlash-2 target layer output capture (0-based layer output indices, e.g. [1, 13, 25, 37, 49]). */
    if (capture_aux) {
      st = copy_dflash2_aux_if_target(l, scratch_.h.ptr, T);
      if (st != LOOM_OK) return st;
    }
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::run_target_step(MuseSeqState& seq,
                                             const int32_t* host_token_ids,
                                             int32_t start_pos,
                                             int32_t T,
                                             bool emit_logits,
                                             bool emit_argmax,
                                             bool capture_aux) {
  LoomStatus st = ensure_scratch(T);
  if (st != LOOM_OK) return st;
  st = ensure_seq_kv_capacity(seq, start_pos + T);
  if (st != LOOM_OK) return st;

  const bool use_pinned_h2d = emit_logits && (T <= kPinMetaCap) && (h_meta_pin_.data() != nullptr);
  const int32_t* tok_src = host_token_ids;
  const int32_t* pos_src = nullptr;
  if (use_pinned_h2d) {
    int32_t* pt = pin_tgt_tok();
    int32_t* pp = pin_tgt_pos();
    std::memcpy(pt, host_token_ids, static_cast<size_t>(T) * sizeof(int32_t));
    for (int32_t i = 0; i < T; ++i) pp[i] = start_pos + i;
    tok_src = pt;
    pos_src = pp;
  } else {
    host_positions_.resize(static_cast<size_t>(T));
    for (int32_t i = 0; i < T; ++i) host_positions_[static_cast<size_t>(i)] = start_pos + i;
    pos_src = host_positions_.data();
  }

  if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, tok_src,
                           static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, pos_src,
                           static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t max_verify = dflash2_.enabled ? dflash2_.block_size : 1;
  const int32_t logit_rows = emit_logits ? ((T <= max_verify) ? T : 1) : 0;
  const bool do_argmax = emit_logits && emit_argmax && (logit_rows > 0) && (logit_rows <= kPinMetaCap);

  auto run_body = [&](bool graph_mode) -> LoomStatus {
    LoomStatus lst = run_target_layers(seq, T, capture_aux, graph_mode);
    if (lst != LOOM_OK) return lst;
    if (!emit_logits) return LOOM_OK;

    const void* final_in = (logit_rows == T)
                               ? scratch_.h.ptr
                               : (static_cast<const uint8_t*>(scratch_.h.ptr) +
                                  static_cast<size_t>(T - 1) * static_cast<size_t>(D) * 2u);
    /* Final norm is standard non-centered MuseGlimmerRMSNorm (weight is direct scale, NOT 1+w!). */
    if (loom_cuda_rmsnorm_bf16(stream_, final_in, final_norm_.ptr,
                               logit_rows, D, cfg_.rms_norm_eps, scratch_.h_norm.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    lst = run_nvfp4_linear_f32out(lm_head_, scratch_.h_norm.ptr, logit_rows,
                                  static_cast<float*>(scratch_.logits_f32.ptr));
    if (lst != LOOM_OK) return lst;
    if (muse_ops_->logit_scale_softcap_f32(stream_, static_cast<float*>(scratch_.logits_f32.ptr),
                                           logit_rows, V, cfg_.output_multiplier,
                                           cfg_.final_logit_softcapping) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (do_argmax) {
      if (loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                               logit_rows, V, static_cast<int32_t*>(scratch_.argmax_id.ptr)) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (!unified_memory_ &&
          loom_cuda_memcpy_d2h(stream_, pin_argmax(), scratch_.argmax_id.ptr,
                               static_cast<size_t>(logit_rows) * sizeof(int32_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };

  /* CUDA Graph capture for steady-state decode (T=1) and DFlash-2 verify (T=block_size). */
  const bool can_graph = cuda_graph_enabled_ && !unified_memory_ && emit_logits && (T <= max_verify);
  if (can_graph) {
    const uint64_t kv_sig = seq.target_kv_sig();
    const void* h_ptr = scratch_.h.ptr;
    for (const auto& g : seq.target_graphs) {
      if (g.graph && g.T == T && g.emit_logits == emit_logits && g.emit_argmax == do_argmax &&
          g.capture_aux == capture_aux && g.kv_sig == kv_sig && g.h_ptr == h_ptr) {
        return (loom_cuda_graph_launch(g.graph.exec, stream_) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
      }
    }
    GraphExec captured;
    if (runtime::capture_graph_guarded(stream_, [&]() { return run_body(/*graph_mode=*/true); }, captured)) {
      if (loom_cuda_graph_launch(captured.exec, stream_) != 0) return LOOM_ERR_CUDA;
      seq.target_graphs.push_back({std::move(captured), T, emit_logits, do_argmax, capture_aux, kv_sig, h_ptr});
      return LOOM_OK;
    }
  }

  return run_body(/*graph_mode=*/false);
}

LoomStatus MuseGlimmerModel::forward_tokens_commit(MuseSeqState& seq,
                                                   const int32_t* host_token_ids,
                                                   int32_t count,
                                                   bool emit_next_token,
                                                   const LoomSamplingParams& sampling,
                                                   int32_t* out_next_token,
                                                   LoomTokenLogprob* out_logprob,
                                                   bool update_dflash2_ctx) {
  if (count <= 0) return LOOM_ERR_INVALID_ARG;
  if (seq.seq_len + count > static_cast<int32_t>(max_context_len_)) return LOOM_ERR_INVALID_ARG;
  reserve_token_history(seq.token_history, static_cast<size_t>(count));

  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  constexpr int32_t kMaxTile = 64;
  const bool do_dflash_ctx = dflash2_.enabled && update_dflash2_ctx;

  /* Pre-allocate scratch and KV capacity for the full slice before mutating sequence state,
   * so OOM before the first tile leaves the sequence uncorrupted and retryable. */
  LoomStatus pre_st = ensure_scratch(std::min<int32_t>(kMaxTile, count));
  if (pre_st != LOOM_OK) return pre_st;
  pre_st = ensure_seq_kv_capacity(seq, seq.seq_len + count);
  if (pre_st != LOOM_OK) return pre_st;
  if (do_dflash_ctx) {
    pre_st = ensure_dflash2_kv_capacity(seq, seq.seq_len + count + dflash2_.block_size);
    if (pre_st != LOOM_OK) return pre_st;
  }

  int32_t done = 0;
  bool mutated = false;
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };

  return run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    while (done < count) {
      const int32_t tile = std::min<int32_t>(kMaxTile, count - done);
      const bool is_last_tile = (done + tile == count);
      const bool want_logits = is_last_tile && emit_next_token && (out_next_token != nullptr);
      const int32_t cur_pos = seq.seq_len;

      const bool fast_greedy =
          want_logits && (sampling.temperature <= 0.0f) && !sampling::has_logit_penalties(sampling) &&
          !(out_logprob && sampling::want_logprobs(sampling)) && !has_sequence_logit_mask(seq.seq_id);

      mutated = true;
      LoomStatus st = run_target_step(seq, host_token_ids + done, cur_pos, tile,
                                      want_logits, /*emit_argmax=*/fast_greedy, /*capture_aux=*/do_dflash_ctx);
      if (st != LOOM_OK) return fail_corrupt();

      if (do_dflash_ctx) {
        st = dflash2_commit_context_kv(seq, cur_pos, tile, /*use_pinned_pos=*/false);
        if (st != LOOM_OK) return fail_corrupt();
      }

      if (want_logits) {
        const int32_t max_verify = dflash2_.enabled ? dflash2_.block_size : 1;
        const int32_t last_row = (tile <= max_verify) ? (tile - 1) : 0;
        const float* row_dev = static_cast<const float*>(scratch_.logits_f32.ptr) +
                               static_cast<size_t>(last_row) * static_cast<size_t>(V);

        int32_t sampled = cfg_.eos_token_id;
        if (fast_greedy) {
          if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
          const int32_t* argmax_host = unified_memory_
              ? static_cast<const int32_t*>(scratch_.argmax_id.ptr)
              : pin_argmax();
          sampled = argmax_host[last_row];
        } else {
          auto* h_logits = h_logits_pin_.as<float>();
          if (loom_cuda_memcpy_d2h(stream_, h_logits, row_dev, static_cast<size_t>(V) * sizeof(float)) != 0 ||
              loom_cuda_stream_sync(stream_) != 0) {
            return fail_corrupt();
          }
          size_t mask_words = 0;
          const uint64_t* mask_ptr = get_sequence_logit_mask(seq.seq_id, &mask_words);
          const uint64_t step_seed = sampling::derive_step_seed(
              sampling, seq.rng_seed, static_cast<uint64_t>(cur_pos + tile));
          bool all_masked = false;
          sampled = sampling::sample_from_logits_row(
              h_logits, V, sampling, step_seed,
              seq.token_history.data(), seq.token_history.size(),
              host_token_ids + done, static_cast<size_t>(tile),
              sampler_ws_, mask_ptr, mask_words, out_logprob, &all_masked);
          if (all_masked) {
            set_last_error_detail("sequence logit mask eliminated all candidate tokens");
            return fail_corrupt();
          }
        }
        *out_next_token = sampled;
      }

      for (int32_t i = 0; i < tile; ++i) seq.token_history.push_back(host_token_ids[done + i]);
      seq.seq_len += tile;
      done += tile;
    }

    return LOOM_OK;
  });
}

}  // namespace loom
