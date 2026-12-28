#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

namespace {

LoomStatus qsa_prep_qkv_and_rope(const LoomExtQwen4Ops* qwen4_ops_, void* stream,
                                 const Qwen4Config& cfg, const Qwen4LayerGpu& lg,
                                 Qwen4Scratch& sc, bool unified_memory, const int32_t* d_rope_pos,
                                 const int32_t* slot_map, void* idx_raw_dst, bool want_idx_qk, int32_t T,
                                 void*& k_ptr, const void*& v_ptr, const void*& idx_qk_ptr,
                                 bool& idx_k_raw_scattered, const int32_t* d_mrope_pos3 = nullptr) {
  const int32_t Hq = static_cast<int32_t>(cfg.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(cfg.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(cfg.head_dim);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t ROT = static_cast<int32_t>(cfg.rotary_dim);
  const int32_t IDX_Q_DIM = static_cast<int32_t>(cfg.indexer_n_heads * cfg.indexer_head_dim);
  const int32_t IDX_D = static_cast<int32_t>(cfg.indexer_head_dim);
  const int32_t IDX_QK_DIM = IDX_Q_DIM + IDX_D;
  (void)unified_memory;
  idx_k_raw_scattered = false;
  if (ROT <= 256 && (ROT & 1) == 0 && ROT <= HD) {
    const int32_t rc =
        d_mrope_pos3
            ? loom::runtime::call_desc(
                  qwen4_ops_->qsa_qkv_prep_mrope_bf16, stream,
                  LoomQkvPrepMropeDesc{
                      .fused_bf16 = sc.fused_proj.ptr,
                      .q_norm_w_bf16 = lg.q_norm.ptr,
                      .k_norm_w_bf16 = lg.k_norm.ptr,
                      .mrope_pos3_dev = d_mrope_pos3,
                      .slot_map_opt = slot_map,
                      .num_tokens = T,
                      .num_q_heads = Hq,
                      .num_kv_heads = Hkv,
                      .head_dim = HD,
                      .rotary_dim = ROT,
                      .mrope_s1 = cfg.mrope_section[1],
                      .mrope_s2 = cfg.mrope_section[2],
                      .idx_q_dim = IDX_Q_DIM,
                      .idx_d = IDX_D,
                      .rope_theta = cfg.rope_theta,
                      .eps = cfg.rms_norm_eps,
                      .q_out_bf16 = sc.attn_q.ptr,
                      .gate_out_bf16 = sc.z_or_gate.ptr,
                      .k_out_bf16 = sc.attn_k.ptr,
                      .v_out_bf16 = sc.attn_v.ptr,
                      .idx_qk_out_opt = want_idx_qk ? sc.idx_qk.ptr : nullptr,
                      .idx_k_raw_dst_opt = idx_raw_dst})
            : loom::runtime::call_desc(
                  qwen4_ops_->qsa_qkv_prep_bf16, stream,
                  LoomQkvPrepDesc{
                      .fused_bf16 = sc.fused_proj.ptr,
                      .q_norm_w_bf16 = lg.q_norm.ptr,
                      .k_norm_w_bf16 = lg.k_norm.ptr,
                      .pos_dev = d_rope_pos,
                      .slot_map_opt = slot_map,
                      .num_tokens = T,
                      .num_q_heads = Hq,
                      .num_kv_heads = Hkv,
                      .head_dim = HD,
                      .rotary_dim = ROT,
                      .idx_q_dim = IDX_Q_DIM,
                      .idx_d = IDX_D,
                      .rope_theta = cfg.rope_theta,
                      .eps = cfg.rms_norm_eps,
                      .q_out_bf16 = sc.attn_q.ptr,
                      .gate_out_bf16 = sc.z_or_gate.ptr,
                      .k_out_bf16 = sc.attn_k.ptr,
                      .v_out_bf16 = sc.attn_v.ptr,
                      .idx_qk_out_opt = want_idx_qk ? sc.idx_qk.ptr : nullptr,
                      .idx_k_raw_dst_opt = idx_raw_dst});
    if (rc != 0) {
      return LOOM_ERR_CUDA;
    }
    k_ptr = sc.attn_k.ptr;
    v_ptr = sc.attn_v.ptr;
    idx_qk_ptr = sc.idx_qk.ptr;
    idx_k_raw_scattered = (idx_raw_dst != nullptr);
    return LOOM_OK;
  }
  const void* qg_ptr = nullptr;
  bool q_already_split = false;
  if (T == 1) {
    auto* base = static_cast<uint8_t*>(sc.fused_proj.ptr);
    qg_ptr = base;
    k_ptr = base + static_cast<size_t>(Q_DIM * 2) * 2;
    v_ptr = base + static_cast<size_t>(Q_DIM * 2 + KV_DIM) * 2;
    idx_qk_ptr = base + static_cast<size_t>(Q_DIM * 2 + KV_DIM * 2) * 2;
  } else {
    if (qwen4_ops_->split_qsa_in_bf16(stream, sc.fused_proj.ptr, T, Hq, Hkv, HD, IDX_QK_DIM, sc.attn_q.ptr, sc.z_or_gate.ptr, sc.attn_k.ptr, sc.attn_v.ptr, sc.idx_qk.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    k_ptr = sc.attn_k.ptr;
    v_ptr = sc.attn_v.ptr;
    idx_qk_ptr = sc.idx_qk.ptr;
    q_already_split = true;
  }
  if ((!q_already_split && qwen4_ops_->split_q_gate_bf16(stream, qg_ptr, T, Hq, HD, sc.attn_q.ptr, sc.z_or_gate.ptr) != 0) ||
      qwen4_ops_->rmsnorm_plus1_bf16(stream, sc.attn_q.ptr, lg.q_norm.ptr, T * Hq, HD, 1, cfg.rms_norm_eps, sc.attn_q.ptr) != 0 ||
      qwen4_ops_->rmsnorm_plus1_bf16(stream, k_ptr, lg.k_norm.ptr, T * Hkv, HD, 1, cfg.rms_norm_eps, k_ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  const int32_t q_rope_rc =
      d_mrope_pos3
          ? qwen4_ops_->rope_neox_partial_mrope_bf16(stream, sc.attn_q.ptr, d_mrope_pos3, T, Hq, HD, ROT,
                                                     cfg.mrope_section[1], cfg.mrope_section[2], cfg.rope_theta)
          : qwen4_ops_->rope_neox_partial_bf16(stream, sc.attn_q.ptr, d_rope_pos, T, Hq, HD, ROT, cfg.rope_theta);
  const int32_t k_rope_rc =
      (q_rope_rc != 0)
          ? -1
          : (d_mrope_pos3
                 ? qwen4_ops_->rope_neox_partial_mrope_bf16(stream, k_ptr, d_mrope_pos3, T, Hkv, HD, ROT,
                                                            cfg.mrope_section[1], cfg.mrope_section[2], cfg.rope_theta)
                 : qwen4_ops_->rope_neox_partial_bf16(stream, k_ptr, d_rope_pos, T, Hkv, HD, ROT, cfg.rope_theta));
  if (q_rope_rc != 0 || k_rope_rc != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

inline LoomStatus qsa_prep_idx_q(const LoomExtQwen4Ops* qwen4_ops_, void* stream,
                                 const Qwen4Config& cfg, const Qwen4LayerGpu& lg,
                                 Qwen4Scratch& sc, const void* idx_qk_ptr, const int32_t* d_rope_pos,
                                 int32_t T, const int32_t* d_mrope_pos3 = nullptr) {
  const int32_t IH = static_cast<int32_t>(cfg.indexer_n_heads);
  const int32_t ID = static_cast<int32_t>(cfg.indexer_head_dim);
  const int32_t IQ = IH * ID;
  if (loom_cuda_copy_strided_bf16(stream, idx_qk_ptr, IQ + ID, 0, sc.idx_q.ptr, IQ, 0, T, IQ) != 0 ||
      qwen4_ops_->rmsnorm_plus1_bf16(stream, sc.idx_q.ptr, lg.indexer_q_norm.ptr, T * IH, ID, 1, cfg.rms_norm_eps, sc.idx_q.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  const int32_t rc =
      d_mrope_pos3
          ? qwen4_ops_->rope_neox_partial_mrope_bf16(stream, sc.idx_q.ptr, d_mrope_pos3, T, IH, ID,
                                                     static_cast<int32_t>(cfg.rotary_dim),
                                                     cfg.mrope_section[1], cfg.mrope_section[2], cfg.rope_theta)
          : qwen4_ops_->rope_neox_partial_bf16(stream, sc.idx_q.ptr, d_rope_pos, T, IH, ID,
                                               static_cast<int32_t>(cfg.rotary_dim), cfg.rope_theta);
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

}  // namespace

LoomStatus Qwen4FlashModel::run_dense_linear_slice_on(void* exec_stream, const Qwen4DenseMat& w,
                                                      int32_t row_offset, int32_t num_rows, const void* a_bf16,
                                                      int32_t m, void* out_bf16, float beta, bool mxfp8_preq,
                                                      void* mxfp8_fp8, void* mxfp8_sc) {
  if (row_offset < 0 || num_rows <= 0 || row_offset + num_rows > w.rows) return LOOM_ERR_INVALID_ARG;
  const size_t r0 = static_cast<size_t>(row_offset), K = static_cast<size_t>(w.cols);
  int32_t rc = -1;
  switch (w.quant) {
    case Qwen4DenseQuant::kBF16:
      rc = loom_cuda_gemm_bf16(exec_stream, a_bf16, static_cast<const uint8_t*>(w.data.ptr) + r0 * K * 2ULL,
                               nullptr, m, num_rows, w.cols, 1.0f, beta, out_bf16);
      break;
    case Qwen4DenseQuant::kFP8:
      rc = qwen4_ops_->fp8_g32_linear_bf16(exec_stream, a_bf16, static_cast<const uint8_t*>(w.data.ptr) + r0 * K, static_cast<const uint8_t*>(w.scales.ptr) + r0 * (K / 32ULL) * 2ULL, m, num_rows, w.cols, beta, out_bf16);
      break;
    case Qwen4DenseQuant::kRowFP8: {
      const void* wp = static_cast<const uint8_t*>(w.data.ptr) + r0 * K;
      const float* sp = static_cast<const float*>(w.scales.ptr) + r0;
      void* fp8_buf = mxfp8_fp8 ? mxfp8_fp8 : scratch_.mxfp8_act_fp8.ptr;
      void* sc_buf = mxfp8_sc ? mxfp8_sc : scratch_.mxfp8_act_sc.ptr;
      const int32_t max_mxfp8_m = (exec_stream == stream_) ? 32 : 8;
      if (m <= max_mxfp8_m && (w.cols & 127) == 0 && fp8_buf && sc_buf) {
        rc = mxfp8_preq ? 0 : (qwen4_ops_->quantize_bf16_to_mxfp8 ? qwen4_ops_->quantize_bf16_to_mxfp8(exec_stream, a_bf16, m, w.cols, fp8_buf, sc_buf) : -1);
        if (rc == 0) {
          rc = (qwen4_ops_->gemm_mxfp8_decode_bf16 ? qwen4_ops_->gemm_mxfp8_decode_bf16(exec_stream, fp8_buf, sc_buf, wp, sp, nullptr, m, num_rows, w.cols, 1.0f, beta, out_bf16) : -1);
        }
      } else {
        rc = (qwen4_ops_->gemm_fp8_w8a16_bf16 ? qwen4_ops_->gemm_fp8_w8a16_bf16(exec_stream, a_bf16, wp, sp, nullptr, m, num_rows, w.cols, 1.0f, beta, out_bf16, scratch_.fp8_dequant_scratch.ptr) : -1);
      }
      break;
    }
  }
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Qwen4FlashModel::run_dense_linear_bf16(const Qwen4DenseMat& w, const void* a_bf16, int32_t m,
                                                  void* out_bf16, float beta, bool mxfp8_act_prequantized) {
  return run_dense_linear_slice_on(stream_, w, 0, w.rows, a_bf16, m, out_bf16, beta, mxfp8_act_prequantized);
}

LoomStatus Qwen4FlashModel::run_dense_linear_bf16_slice(const Qwen4DenseMat& w, int32_t row_offset,
                                                        int32_t num_rows, const void* a_bf16, int32_t m,
                                                        void* out_bf16) {
  return run_dense_linear_slice_on(stream_, w, row_offset, num_rows, a_bf16, m, out_bf16);
}

LoomStatus Qwen4FlashModel::run_gated_attn_out_proj(const Qwen4DenseMat& proj, const void* z_ptr,
                                                    const void* gdn_norm_w, int32_t T,
                                                    int32_t n_heads, int32_t head_dim, bool is_gdn) {
  const int32_t total_dim = n_heads * head_dim;
  if (proj.quant == Qwen4DenseQuant::kRowFP8 && T <= 32 && (!is_gdn || head_dim == 128) &&
      (proj.cols & 127) == 0 && scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr) {
    const int32_t g_rc =
        is_gdn ? (qwen4_ops_->rmsnorm_gated_mxfp8_bf16 ? qwen4_ops_->rmsnorm_gated_mxfp8_bf16(stream_, scratch_.attn_out.ptr, z_ptr, gdn_norm_w, T * n_heads, head_dim, cfg_.rms_norm_eps, 0, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr) : -1)
               : (qwen4_ops_->sigmoid_gate_mul_mxfp8 ? qwen4_ops_->sigmoid_gate_mul_mxfp8(stream_, scratch_.attn_out.ptr, z_ptr, T, total_dim, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr) : -1);
    if (g_rc != 0 ||
        (qwen4_ops_->gemm_mxfp8_decode_bf16 ? qwen4_ops_->gemm_mxfp8_decode_bf16(stream_, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr, proj.data.ptr, static_cast<const float*>(proj.scales.ptr), nullptr, T, proj.rows, proj.cols, 1.0f, 0.0f, scratch_.sub_out.ptr) : -1) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  const int32_t g_rc =
      is_gdn ? qwen4_ops_->rmsnorm_gated_bf16(stream_, scratch_.attn_out.ptr, z_ptr, gdn_norm_w, T * n_heads, head_dim, cfg_.rms_norm_eps, 0, scratch_.attn_out.ptr)
             : loom_cuda_sigmoid_gate_mul_bf16(stream_, scratch_.attn_out.ptr, z_ptr, static_cast<int64_t>(T) * total_dim);
  return (g_rc == 0) ? run_dense_linear_bf16(proj, scratch_.attn_out.ptr, T, scratch_.sub_out.ptr) : LOOM_ERR_CUDA;
}

LoomStatus Qwen4FlashModel::run_dense_linear_f32out(const Qwen4DenseMat& w,
                                                    const void* a_bf16,
                                                    int32_t m,
                                                    float* out_f32) {
  int32_t rc = -1;
  switch (w.quant) {
    case Qwen4DenseQuant::kBF16:
      rc = loom_cuda_gemm_bf16_f32out(stream_, a_bf16, w.data.ptr, m, w.rows, w.cols, 1.0f, 0.0f, out_f32);
      break;
    case Qwen4DenseQuant::kFP8:
      rc = qwen4_ops_->fp8_g32_linear_f32out(stream_, a_bf16, w.data.ptr, w.scales.ptr, m, w.rows, w.cols, out_f32);
      break;
    case Qwen4DenseQuant::kRowFP8:
      rc = (qwen4_ops_->gemm_fp8_w8a16_f32out ? qwen4_ops_->gemm_fp8_w8a16_f32out(stream_, a_bf16, w.data.ptr, static_cast<const float*>(w.scales.ptr), m, w.rows, w.cols, 1.0f, 0.0f, out_f32, scratch_.fp8_dequant_scratch.ptr) : -1);
      break;
  }
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Qwen4FlashModel::run_hc_pre(const Qwen4HcWeights& hc,
                                       const void* d_h,
                                       int32_t T,
                                       void* d_out_mixed,
                                       void* d_out_hn,
                                       void** out_raw_inj_ptr,
                                       int32_t* out_inj_stride,
                                       bool skip_norm_quant,
                                       void* out_mxfp8_fp8,
                                       void* out_mxfp8_sc,
                                       bool* out_mxfp8_emitted) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);
  const int32_t LR = static_cast<int32_t>(cfg_.hc_lowrank);
  const int32_t fused_n = hc.has_inject ? (LR + HC) : LR;
  if (out_inj_stride) *out_inj_stride = HC;
  if (out_mxfp8_emitted) *out_mxfp8_emitted = false;

  const bool fused_norm_mxfp8 =
      (hc.down_and_inj.quant == Qwen4DenseQuant::kRowFP8 && T <= 32 && D == 2048 &&
       (hc.down_and_inj.cols & 127) == 0 && scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr);
  if (!skip_norm_quant) {
    if (fused_norm_mxfp8) {
      if ((qwen4_ops_->rmsnorm_plus1_mxfp8_bf16 ? qwen4_ops_->rmsnorm_plus1_mxfp8_bf16(stream_, d_h, hc.hc_norm.ptr, T * HC, D, HC, cfg_.rms_norm_eps, d_out_hn, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr) : -1) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else if (qwen4_ops_->rmsnorm_plus1_bf16(stream_, d_h, hc.hc_norm.ptr, T * HC, D, HC, cfg_.rms_norm_eps, d_out_hn) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* SM120 fused 16-way split-K HC down + up_mix (T=1 single-launch; T=2..32 2-stage prequant + 8-CTA/SM regdirect
   * replacing grid_splitk_reduce + redundant 128x silu+quant with 0 extra launches & 2.36x faster up_mix at T=8!). */
  if (fused_norm_mxfp8 && sm120_mxfp8_active_ && T >= 1 && T <= 32 && hc.up.quant == Qwen4DenseQuant::kFP8 &&
      HC == 4 && LR == 256 && hc.down_and_inj.cols >= 4096 && hc.down_and_inj.rows <= 512 &&
      scratch_.hc_splitk16_partial.ptr != nullptr &&
      (T == 1 || (scratch_.hc_down.ptr != nullptr && scratch_.hc_down.bytes >= static_cast<size_t>(T) * 288ULL))) {
    if ((qwen4_ops_->gemm_mxfp8_decode_grid_splitk16_partial ? qwen4_ops_->gemm_mxfp8_decode_grid_splitk16_partial(stream_, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr, hc.down_and_inj.data.ptr, T, hc.down_and_inj.rows, hc.down_and_inj.cols, static_cast<float*>(scratch_.hc_splitk16_partial.ptr)) : -1) != 0) {
      return LOOM_ERR_CUDA;
    }
    void* inj_out = (hc.has_inject && out_raw_inj_ptr) ? scratch_.hc_inj.ptr : nullptr;
    int32_t rc = -1;
    if (T == 1) {
      rc = (qwen4_ops_->hc_up_mix_fp8_splitk16_bf16 ? qwen4_ops_->hc_up_mix_fp8_splitk16_bf16(stream_, d_out_hn, static_cast<const float*>(scratch_.hc_splitk16_partial.ptr), static_cast<const float*>(hc.down_and_inj.scales.ptr), hc.down_and_inj.rows, hc.up.data.ptr, hc.up.scales.ptr, T, HC, D, LR, d_out_mixed, inj_out) : -1);
    } else if (out_mxfp8_fp8 && out_mxfp8_sc && (D & 31) == 0 &&
               loom::runtime::call_desc(qwen4_ops_->hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16, stream_, LoomHcUpMixSplitkDesc{.h_norm_bf16 = d_out_hn, .splitk16_partial_f32 = static_cast<const float*>(scratch_.hc_splitk16_partial.ptr), .down_row_scales_f32 = static_cast<const float*>(hc.down_and_inj.scales.ptr), .down_stride = hc.down_and_inj.rows, .up_fp8 = hc.up.data.ptr, .up_sf_f16 = hc.up.scales.ptr, .num_tokens = T, .hc_count = HC, .hidden_dim = D, .lowrank_dim = LR, .tmp_ds_scratch = scratch_.hc_down.ptr, .out_bf16 = d_out_mixed, .out_inj_bf16_opt = inj_out, .out_mxfp8_fp8_u8 = out_mxfp8_fp8, .out_mxfp8_sc_u8 = out_mxfp8_sc}) == 0) {
      rc = 0;
      if (out_mxfp8_emitted) *out_mxfp8_emitted = true;
    } else {
      rc = (qwen4_ops_->hc_up_mix_fp8_splitk16_prequant_bf16 ? qwen4_ops_->hc_up_mix_fp8_splitk16_prequant_bf16(stream_, d_out_hn, static_cast<const float*>(scratch_.hc_splitk16_partial.ptr), static_cast<const float*>(hc.down_and_inj.scales.ptr), hc.down_and_inj.rows, hc.up.data.ptr, hc.up.scales.ptr, T, HC, D, LR, scratch_.hc_down.ptr, d_out_mixed, inj_out) : -1);
    }
    if (rc != 0) return LOOM_ERR_CUDA;
    if (out_raw_inj_ptr) *out_raw_inj_ptr = inj_out;
    return LOOM_OK;
  }

  /* SM80+/SM120 Native BF16 TC fused 16-way split-K HC down + Register-Direct up_mix (0-ULP T=1..32!). */
  const size_t sk16_need_bytes =
      16ULL * static_cast<size_t>(T) * static_cast<size_t>(hc.down_and_inj.rows) * sizeof(float);
  if (!unified_memory_ && !fused_norm_mxfp8 && T >= 1 && T <= 32 &&
      hc.down_and_inj.quant == Qwen4DenseQuant::kBF16 && hc.up.quant == Qwen4DenseQuant::kBF16 &&
      HC == 4 && LR == 256 && hc.down_and_inj.cols >= 4096 && hc.down_and_inj.rows <= (LR + HC) &&
      scratch_.hc_splitk16_partial.ptr != nullptr && scratch_.hc_splitk16_partial.bytes >= sk16_need_bytes &&
      scratch_.hc_down.ptr != nullptr &&
      (qwen4_ops_->gemm_bf16_grid_splitk16_partial ? qwen4_ops_->gemm_bf16_grid_splitk16_partial(stream_, d_out_hn, hc.down_and_inj.data.ptr, T, hc.down_and_inj.rows, hc.down_and_inj.cols, static_cast<float*>(scratch_.hc_splitk16_partial.ptr)) : -1) == 0) {
    void* inj_out = (hc.has_inject && out_raw_inj_ptr) ? scratch_.hc_inj.ptr : nullptr;
    if ((qwen4_ops_->hc_up_mix_bf16_splitk16 ? qwen4_ops_->hc_up_mix_bf16_splitk16(stream_, d_out_hn, static_cast<const float*>(scratch_.hc_splitk16_partial.ptr), hc.down_and_inj.rows, hc.up.data.ptr, T, HC, D, LR, scratch_.hc_down.ptr, d_out_mixed, inj_out) : -1) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (out_raw_inj_ptr) *out_raw_inj_ptr = inj_out;
    return LOOM_OK;
  }

  void* down_ptr = hc.has_inject ? scratch_.hc_down_inj.ptr : scratch_.hc_down.ptr;
  int32_t down_stride = hc.has_inject ? fused_n : LR;
  LoomStatus dst_st = run_dense_linear_bf16(hc.down_and_inj, d_out_hn, T, down_ptr, 0.0f, fused_norm_mxfp8);
  if (dst_st != LOOM_OK) return dst_st;
  if (hc.has_inject) {
    if (out_raw_inj_ptr) {
      if (T == 1 || out_inj_stride) {
        *out_raw_inj_ptr = static_cast<uint8_t*>(scratch_.hc_down_inj.ptr) + static_cast<size_t>(LR) * 2;
        if (T != 1 && out_inj_stride) *out_inj_stride = fused_n;
      } else {
        if (loom_cuda_copy_strided_bf16(stream_, scratch_.hc_down_inj.ptr, fused_n, LR,
                                        scratch_.hc_inj.ptr, HC, 0, T, HC) != 0) {
          return LOOM_ERR_CUDA;
        }
        *out_raw_inj_ptr = scratch_.hc_inj.ptr;
      }
    }
  } else if (out_raw_inj_ptr) {
    *out_raw_inj_ptr = nullptr;
  }

  /* Fused silu_scale + hc.up GEMM + hc_mix: 1 dispatch instead of 3, 0 DRAM traffic for hc_up! */
  int32_t up_rc = -1;
  switch (hc.up.quant) {
    case Qwen4DenseQuant::kFP8:
      up_rc = qwen4_ops_->hc_up_mix_fp8_bf16(stream_, d_out_hn, down_ptr, down_stride, hc.up.data.ptr, hc.up.scales.ptr, T, HC, D, LR, d_out_mixed);
      break;
    case Qwen4DenseQuant::kBF16:
      up_rc = qwen4_ops_->hc_up_mix_bf16(stream_, d_out_hn, down_ptr, down_stride, hc.up.data.ptr, T, HC, D, LR, d_out_mixed);
      break;
    case Qwen4DenseQuant::kRowFP8:
      return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  if (up_rc != 0) return LOOM_ERR_CUDA;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_deltanet_layer(const Qwen4LayerGpu& lg,
                                               Qwen4SeqState& seq,
                                               int32_t T,
                                               bool save_verify_inputs) {
  const int32_t CD = static_cast<int32_t>(cfg_.linear_conv_dim());
  const int32_t VD = static_cast<int32_t>(cfg_.linear_val_dim());
  const int32_t Hk = static_cast<int32_t>(cfg_.linear_num_key_heads);
  const int32_t Hv = static_cast<int32_t>(cfg_.linear_num_value_heads);
  const int32_t Dk = static_cast<int32_t>(cfg_.linear_key_head_dim);
  const int32_t Dv = static_cast<int32_t>(cfg_.linear_value_head_dim);
  const int32_t K = static_cast<int32_t>(cfg_.linear_conv_kernel_dim);
  const size_t lin = static_cast<size_t>(lg.linear_idx);

  /* Single fused projection for qkv + z + b + a (eliminates 3 dispatches & 3 redundant reads of sub_in!). */
  LoomStatus st = run_dense_linear_bf16(lg.in_proj_all, scratch_.sub_in.ptr, T, scratch_.fused_proj.ptr);
  if (st != LOOM_OK) return st;

  const void* qkv_ptr = nullptr;
  const void* z_ptr = nullptr;
  const void* b_ptr = nullptr;
  const void* a_ptr = nullptr;
  bool conv1d_done = false;
  if (T == 1 && !save_verify_inputs) {
    const auto* base = static_cast<const uint8_t*>(scratch_.fused_proj.ptr);
    qkv_ptr = base;
    z_ptr = base + static_cast<size_t>(CD) * 2;
    b_ptr = base + static_cast<size_t>(CD + VD) * 2;
    a_ptr = base + static_cast<size_t>(CD + VD + Hv) * 2;
  } else if (qwen4_ops_->split_gdn_conv1d_k4_bf16 && K == 4) {
    /* 1-launch fused split_gdn_in + causal_conv1d(K=4, dil=1, SiLU): -30 launches/step & 0 intermediate qkv reads! */
    void* qkv_save = (save_verify_inputs && rollback_.ready) ? rollback_.verify_qkv_save[lin].ptr : nullptr;
    void* b_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_b_save[lin].ptr : scratch_.gdn_b.ptr;
    void* a_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_a_save[lin].ptr : scratch_.gdn_a.ptr;
    if (loom::runtime::call_desc(qwen4_ops_->split_gdn_conv1d_k4_bf16, stream_, LoomSplitGdnConvDesc{.fused_bf16 = scratch_.fused_proj.ptr, .conv_weight_bf16 = lg.conv1d_w.ptr, .conv_state_bf16 = seq.delta_conv_states[lin].ptr, .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = Hv, .apply_silu = /*apply_silu=*/1, .qkv_save_opt = qkv_save, .qkv_conv_out_bf16 = scratch_.qkv_conv.ptr, .z_out_bf16 = scratch_.z_or_gate.ptr, .b_out_bf16 = b_dst, .a_out_bf16 = a_dst}) != 0) {
      return LOOM_ERR_CUDA;
    }
    z_ptr = scratch_.z_or_gate.ptr;
    b_ptr = b_dst;
    a_ptr = a_dst;
    conv1d_done = true;
  } else {
    void* qkv_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_qkv_save[lin].ptr : scratch_.qkv.ptr;
    void* b_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_b_save[lin].ptr : scratch_.gdn_b.ptr;
    void* a_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_a_save[lin].ptr : scratch_.gdn_a.ptr;
    if (qwen4_ops_->split_gdn_in_bf16(stream_, scratch_.fused_proj.ptr, T, CD, VD, Hv, qkv_dst, scratch_.z_or_gate.ptr, b_dst, a_dst) != 0) {
      return LOOM_ERR_CUDA;
    }
    qkv_ptr = qkv_dst;
    z_ptr = scratch_.z_or_gate.ptr;
    b_ptr = b_dst;
    a_ptr = a_dst;
  }

  const float* state_in_ptr = static_cast<const float*>(seq.delta_states[lin].ptr);
  /* Out-of-place DeltaNet write during speculative verify: preserves seq.delta_states[lin] untouched at start_pos,
   * eliminating the 63 MB pre-verify backup copy (O(1) swap on full accept, direct replay on partial reject)! */
  float* state_out_ptr = (save_verify_inputs && rollback_.ready)
                             ? static_cast<float*>(rollback_.delta_backup[lin].ptr)
                             : static_cast<float*>(seq.delta_states[lin].ptr);
  if ((!conv1d_done &&
       qwen4_ops_->causal_conv1d_bf16(stream_, qkv_ptr, lg.conv1d_w.ptr, seq.delta_conv_states[lin].ptr, T, CD, K, /*dilation=*/1, /*apply_silu=*/1, scratch_.qkv_conv.ptr) != 0) ||
      loom::runtime::call_desc(qwen4_ops_->gated_delta_rule_out_bf16, stream_, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = scratch_.qkv_conv.ptr, .a_bf16 = a_ptr, .b_bf16 = b_ptr, .a_log_bf16 = lg.a_log.ptr, .dt_bias_bf16 = lg.dt_bias.ptr, .state_in_f32 = state_in_ptr, .state_f32 = state_out_ptr, .num_tokens_or_seqs = T, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = cfg_.rms_norm_eps, .out_bf16 = scratch_.attn_out.ptr}) != 0) {
    return LOOM_ERR_CUDA;
  }
  return run_gated_attn_out_proj(lg.out_proj, z_ptr, lg.gdn_norm.ptr, T, Hv, Dv, /*is_gdn=*/true);
}

LoomStatus Qwen4FlashModel::compress_pending_qsa_groups(const Qwen4LayerGpu& lg,
                                                        Qwen4QsaSeqCache& cache,
                                                        int32_t total_kv_len,
                                                        int32_t rope_pos_offset,
                                                        const Qwen4SeqState* mrope_seq) {
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t D_idx = static_cast<int32_t>(cfg_.indexer_head_dim);
  const int32_t target_groups = total_kv_len / R;
  if (target_groups <= cache.num_compressed_groups) return LOOM_OK;

  const int32_t g0 = cache.num_compressed_groups;
  const int32_t ng = target_groups - g0;

  if (mrope_seq && mrope_seq->has_vision() && g0 * R < mrope_seq->last_vision_end()) {
    LoomStatus mst = ensure_vision_mrope_scratch(1, ng);
    if (mst != LOOM_OK) return mst;
    const int32_t base_extra = rope_pos_offset - mrope_seq->mrope_position_delta;
    host_grp_mrope_positions_.resize(static_cast<size_t>(ng) * 3ULL);
    for (int32_t i = 0; i < ng; ++i) {
      int32_t p3[3];
      mrope_seq->mrope_pos_for((g0 + i) * R, p3);
      host_grp_mrope_positions_[static_cast<size_t>(i) * 3ULL + 0] = p3[0] + base_extra;
      host_grp_mrope_positions_[static_cast<size_t>(i) * 3ULL + 1] = p3[1] + base_extra;
      host_grp_mrope_positions_[static_cast<size_t>(i) * 3ULL + 2] = p3[2] + base_extra;
    }
    if (loom_cuda_memcpy_h2d(stream_, scratch_.idx_grp_mrope_pos.ptr, host_grp_mrope_positions_.data(),
                             host_grp_mrope_positions_.size() * sizeof(int32_t)) != 0 ||
        qwen4_ops_->qsa_compress_groups_mrope_bf16(
            stream_, cache.idx_k_raw.ptr, lg.indexer_k_norm.ptr,
            static_cast<const int32_t*>(scratch_.idx_grp_mrope_pos.ptr), g0, ng, R, D_idx,
            static_cast<int32_t>(cfg_.rotary_dim), cfg_.mrope_section[1], cfg_.mrope_section[2],
            cfg_.rope_theta, cfg_.rms_norm_eps, cache.idx_raw_ring_cap, cache.idx_k_grp.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    /* 100% GPU-resident mean-pool + RMSNorm(+1) + NeoX partial RoPE (ZERO D2H, ZERO stream_sync, ZERO H2D!). */
    if (qwen4_ops_->qsa_compress_groups_ring_bf16(stream_, cache.idx_k_raw.ptr, lg.indexer_k_norm.ptr, g0, ng, R, D_idx, static_cast<int32_t>(cfg_.rotary_dim), cfg_.rope_theta, rope_pos_offset, cfg_.rms_norm_eps, cache.idx_raw_ring_cap, cache.idx_k_grp.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  cache.num_compressed_groups = target_groups;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_qsa_layer(const Qwen4LayerGpu& lg,
                                          Qwen4QsaSeqCache& cache,
                                          int32_t start_pos,
                                          int32_t T,
                                          int32_t rope_pos_offset,
                                          bool graph_mode,
                                          const int32_t* d_mrope_pos3,
                                          const Qwen4SeqState* mrope_seq) {
  const int32_t Hq = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(cfg_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t KV_DIM = Hkv * HD;
  const int32_t ROT = static_cast<int32_t>(cfg_.rotary_dim);
  const int32_t IDX_H = static_cast<int32_t>(cfg_.indexer_n_heads);
  const int32_t IDX_D = static_cast<int32_t>(cfg_.indexer_head_dim);
  const int32_t IDX_Q_DIM = IDX_H * IDX_D;
  const int32_t IDX_QK_DIM = IDX_Q_DIM + IDX_D;
  const int32_t total_kv_len = start_pos + T;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  const int32_t* d_pos = static_cast<const int32_t*>(scratch_.positions.ptr);
  const int32_t* d_rope_pos = d_pos;
  if (!d_mrope_pos3 && rope_pos_offset != 0) {
    if (!graph_mode) {
      host_rope_positions_.resize(static_cast<size_t>(T));
      for (int32_t i = 0; i < T; ++i) host_rope_positions_[static_cast<size_t>(i)] = start_pos + i + rope_pos_offset;
      if (loom_cuda_memcpy_h2d(stream_, scratch_.shifted_rope_pos.ptr, host_rope_positions_.data(),
                               static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    d_rope_pos = static_cast<const int32_t*>(scratch_.shifted_rope_pos.ptr);
  }

  /* 1. Single fused Q+gate, K, V, Indexer QK projection (eliminates 3 dispatches per QSA layer!). */
  LoomStatus st_qkv = run_dense_linear_bf16(lg.qkv_idx_proj, scratch_.sub_in.ptr, T, scratch_.fused_proj.ptr);
  if (st_qkv != LOOM_OK) return st_qkv;

  void* k_ptr = nullptr;
  const void* v_ptr = nullptr;
  const void* idx_qk_ptr = nullptr;
  bool idx_k_raw_scattered = false;
  const bool use_raw_ring = (cache.idx_raw_ring_cap > 0);
  LoomStatus st_prep = qsa_prep_qkv_and_rope(qwen4_ops_, stream_, cfg_, lg, scratch_, unified_memory_, d_rope_pos,
                                             (graph_mode && !use_raw_ring) ? d_pos : nullptr,
                                             (graph_mode && !use_raw_ring) ? cache.idx_k_raw.ptr : nullptr,
                                             /*want_idx_qk=*/true, T, k_ptr, v_ptr, idx_qk_ptr, idx_k_raw_scattered,
                                             d_mrope_pos3);
  if (st_prep != LOOM_OK) return st_prep;

  /* 2. Append K, V & raw indexer keys to contiguous KV cache (Group-32 FP8 or BF16; CUDA-Graph safe!). */
  auto write_idx_raw = [&]() -> bool {
    if (idx_k_raw_scattered) return true;
    if (use_raw_ring) {
      return qwen4_ops_->scatter_rows_ring_bf16(stream_, idx_qk_ptr, IDX_QK_DIM, IDX_Q_DIM, cache.idx_k_raw.ptr, IDX_D, d_pos, T, IDX_D, cache.idx_raw_ring_cap) == 0;
    }
    if (graph_mode) {
      return loom_dev_scatter_rows_bf16(stream_, idx_qk_ptr, IDX_QK_DIM, IDX_Q_DIM,
                                        cache.idx_k_raw.ptr, IDX_D, d_pos, T, IDX_D) == 0;
    }
    void* dst = static_cast<uint8_t*>(cache.idx_k_raw.ptr) +
                static_cast<size_t>(start_pos) * static_cast<size_t>(IDX_D) * 2;
    return loom_cuda_copy_strided_bf16(stream_, idx_qk_ptr, IDX_QK_DIM, IDX_Q_DIM, dst, IDX_D, 0, T, IDX_D) == 0;
  };
  bool kv_ok = false;
  if (cache.fp8_kv) {
    kv_ok = qwen4_ops_->quantize_scatter_kv_fp8(stream_, k_ptr, v_ptr, d_pos, T, Hkv, HD, cache.k_cache.ptr, cache.k_sf_cache.ptr, cache.v_cache.ptr, cache.v_sf_cache.ptr) == 0;
  } else if (graph_mode) {
    kv_ok = loom_dev_scatter_rows_bf16(stream_, k_ptr, KV_DIM, 0, cache.k_cache.ptr, KV_DIM, d_pos, T, KV_DIM) == 0 &&
            loom_dev_scatter_rows_bf16(stream_, v_ptr, KV_DIM, 0, cache.v_cache.ptr, KV_DIM, d_pos, T, KV_DIM) == 0;
  } else {
    const size_t kv_off = static_cast<size_t>(start_pos) * static_cast<size_t>(KV_DIM) * 2;
    kv_ok = loom_cuda_copy_strided_bf16(stream_, k_ptr, KV_DIM, 0,
                                        static_cast<uint8_t*>(cache.k_cache.ptr) + kv_off, KV_DIM, 0, T, KV_DIM) == 0 &&
            loom_cuda_copy_strided_bf16(stream_, v_ptr, KV_DIM, 0,
                                        static_cast<uint8_t*>(cache.v_cache.ptr) + kv_off, KV_DIM, 0, T, KV_DIM) == 0;
  }
  if (!kv_ok || !write_idx_raw()) return LOOM_ERR_CUDA;

  /* 4. Exact dense causal GQA when total_kv_len <= indexer_budget, else compressed QSA top-k GQA!
   *    Both dense & sparse QSA paths are 100% GPU-resident and CUDA-Graph capturable! */
  const int32_t* topk_ptr = nullptr;
  int32_t topk_w = 0;
  const bool sparse_qsa = (total_kv_len > static_cast<int32_t>(cfg_.indexer_budget));
  /* When idx_k_raw is ring-buffered (4096 rows), compress completed R-token groups eagerly on EVERY step
   * so raw keys are always consumed into idx_k_grp long before the ring wraps (even while <= budget)! */
  if (sparse_qsa || use_raw_ring) {
    if (graph_mode) {
      if (qwen4_ops_->qsa_compress_tail_groups_ring_bf16(stream_, cache.idx_k_raw.ptr, lg.indexer_k_norm.ptr, d_pos, T, static_cast<int32_t>(cfg_.indexer_compress_ratio), IDX_D, ROT, cfg_.rope_theta, rope_pos_offset, cfg_.rms_norm_eps, cache.idx_raw_ring_cap, cache.idx_k_grp.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      LoomStatus st = compress_pending_qsa_groups(lg, cache, total_kv_len, rope_pos_offset, mrope_seq);
      if (st != LOOM_OK) return st;
    }
  }
  if (sparse_qsa) {
    const int32_t idx_num_groups = graph_mode ? 0 : cache.num_compressed_groups;
    const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
    const int32_t smem_max_groups = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 512 : 6144;
    const int32_t cap_groups = cache.cap / R;
    const bool use_global_idx = (cap_groups > smem_max_groups || (total_kv_len / R) > smem_max_groups);
    if (LoomStatus iqst = qsa_prep_idx_q(qwen4_ops_, stream_, cfg_, lg, scratch_, idx_qk_ptr, d_rope_pos, T, d_mrope_pos3); iqst != LOOM_OK) {
      return iqst;
    }
    if (!use_global_idx) {
      if (qwen4_ops_->qsa_indexer_score_topk(stream_, scratch_.idx_q.ptr, cache.idx_k_grp.ptr, d_pos, T, idx_num_groups, IDX_H, IDX_D, R, static_cast<int32_t>(cfg_.indexer_budget), static_cast<int32_t*>(scratch_.idx_topk.ptr)) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      const int32_t max_g = graph_mode ? cap_groups : std::max<int32_t>(1, idx_num_groups);
      if (!graph_mode) {
        /* Grow up to 192 MiB on discrete GPUs (48M u32s -> ct_gemm=32 [M=128 exact TC tile!] + ct_keys=64 CTAs
         * at 1M, cutting idx_k_grp DRAM reads 3.25x!) or 64 MiB on UMA, stepping down cleanly if VRAM is tight. */
        const size_t cap_u32 = unified_memory_ ? 16777216ULL : ((T >= 64 && max_g >= 65536) ? 50331648ULL : 33554432ULL);
        const size_t want_u32 = std::min<size_t>(
            static_cast<size_t>(T) * static_cast<size_t>(IDX_H + 1) * static_cast<size_t>(max_g), cap_u32);
        LoomStatus ist = ensure_idx_keys_global(std::max<size_t>(static_cast<size_t>(max_g), want_u32));
        if (ist != LOOM_OK && want_u32 > 33554432ULL) {
          ist = ensure_idx_keys_global(std::max<size_t>(static_cast<size_t>(max_g), 33554432ULL));
        }
        if (ist != LOOM_OK && want_u32 > 16777216ULL) {
          ist = ensure_idx_keys_global(std::max<size_t>(static_cast<size_t>(max_g), 16777216ULL));
        }
        if (ist != LOOM_OK) ist = ensure_idx_keys_global(static_cast<size_t>(max_g));
        if (ist != LOOM_OK) return ist;
      }
      if (!scratch_.idx_keys_global.ptr || scratch_.idx_keys_global_elems < static_cast<size_t>(max_g)) {
        return LOOM_ERR_OOM_VRAM;
      }
      const int32_t out_w = static_cast<int32_t>(cfg_.indexer_budget + cfg_.indexer_compress_ratio - 1u);
      /* Fast TensorCore/MPP GEMM Prefill & Long-Ctx Decode path: decouples TC-aligned GEMM dot chunks
       * (dots_f32, M=128 exact SM120 tile at 1M!) from full-occupancy radix-select batches (keys_u32). */
      const size_t gemm_per_tok = static_cast<size_t>(IDX_H + 1) * static_cast<size_t>(max_g);
      const bool allow_gemm_t = (T >= 16);
      const bool use_gemm_prefill =
          !graph_mode && allow_gemm_t && idx_num_groups > 0 && max_g == idx_num_groups &&
          scratch_.idx_keys_global_elems >= gemm_per_tok * 4ULL;
      if (use_gemm_prefill) {
        const size_t total_u32 = scratch_.idx_keys_global_elems;
        const size_t h_x_g = static_cast<size_t>(IDX_H) * static_cast<size_t>(max_g);
        const int32_t target_gemm_t = (!unified_memory_ && T >= 64) ? 32 : ((T >= 64) ? 16 : std::min<int32_t>(T, 16));
        const size_t dots_cap =
            (total_u32 >= 32ULL * h_x_g + 64ULL * static_cast<size_t>(max_g))
                ? (32ULL * h_x_g)
                : ((total_u32 >= 16ULL * h_x_g + 64ULL * static_cast<size_t>(max_g))
                       ? (16ULL * h_x_g)
                       : (total_u32 / 3ULL));
        int32_t ct_gemm = std::max<int32_t>(
            1, std::min<int32_t>(target_gemm_t, static_cast<int32_t>(dots_cap / h_x_g)));
        if (ct_gemm < 1) ct_gemm = 1;
        const size_t dots_elems = static_cast<size_t>(ct_gemm) * h_x_g;
        const size_t keys_avail = (total_u32 > dots_elems) ? (total_u32 - dots_elems) : 0ULL;
        const int32_t ct_keys_max = std::max<int32_t>(1, static_cast<int32_t>(keys_avail / static_cast<size_t>(max_g)));
        if (ct_gemm > ct_keys_max) ct_gemm = ct_keys_max;
        float* dots_f32 = static_cast<float*>(scratch_.idx_keys_global.ptr);
        uint32_t* keys_base = static_cast<uint32_t*>(scratch_.idx_keys_global.ptr) + dots_elems;
        for (int32_t tb = 0; tb < T; tb += ct_keys_max) {
          const int32_t nb = std::min<int32_t>(ct_keys_max, T - tb);
          for (int32_t off = 0; off < nb; off += ct_gemm) {
            const int32_t cg = std::min<int32_t>(ct_gemm, nb - off);
            const void* q_slice = static_cast<const uint8_t*>(scratch_.idx_q.ptr) +
                                  static_cast<size_t>(tb + off) * static_cast<size_t>(IDX_Q_DIM) * 2ULL;
            uint32_t* k_slice = keys_base + static_cast<size_t>(off) * static_cast<size_t>(max_g);
            if (loom_cuda_gemm_bf16_f32out(stream_, q_slice, cache.idx_k_grp.ptr,
                                           cg * IDX_H, max_g, IDX_D, 1.0f, 0.0f, dots_f32) != 0 ||
                qwen4_ops_->qsa_indexer_relu_sum_global(stream_, dots_f32, d_pos + tb + off, cg, idx_num_groups, max_g, IDX_H, IDX_D, R, static_cast<int32_t>(cfg_.indexer_budget), k_slice) != 0) {
              return LOOM_ERR_CUDA;
            }
          }
          int32_t* out_slice = static_cast<int32_t*>(scratch_.idx_topk.ptr) +
                               static_cast<size_t>(tb) * static_cast<size_t>(out_w);
          if (qwen4_ops_->qsa_indexer_radix_select_global(stream_, keys_base, d_pos + tb, nb, idx_num_groups, max_g, R, static_cast<int32_t>(cfg_.indexer_budget), out_slice) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      } else {
        const int32_t max_chunk_t = std::max<int32_t>(
            1, static_cast<int32_t>(scratch_.idx_keys_global_elems / static_cast<size_t>(max_g)));
        for (int32_t t0 = 0; t0 < T; t0 += max_chunk_t) {
          const int32_t ct = std::min<int32_t>(max_chunk_t, T - t0);
          const void* q_slice = static_cast<const uint8_t*>(scratch_.idx_q.ptr) +
                                static_cast<size_t>(t0) * static_cast<size_t>(IDX_Q_DIM) * 2ULL;
          const int32_t* pos_slice = d_pos + t0;
          int32_t* out_slice = static_cast<int32_t*>(scratch_.idx_topk.ptr) +
                               static_cast<size_t>(t0) * static_cast<size_t>(out_w);
          if (qwen4_ops_->qsa_indexer_score_topk_global(stream_, q_slice, cache.idx_k_grp.ptr, pos_slice, ct, idx_num_groups, max_g, IDX_H, IDX_D, R, static_cast<int32_t>(cfg_.indexer_budget), static_cast<uint32_t*>(scratch_.idx_keys_global.ptr), out_slice) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      }
    }
    topk_ptr = static_cast<const int32_t*>(scratch_.idx_topk.ptr);
    topk_w = static_cast<int32_t>(cfg_.indexer_budget + cfg_.indexer_compress_ratio - 1u);
  }

  const int32_t gqa_kv_len = graph_mode ? 0 : total_kv_len;
  int32_t attn_rc = -1;
  int32_t stage_sub_t = 0;
  const int32_t stage_max_groups = (total_kv_len + 3) / 4;
  if (!unified_memory_ && !graph_mode && sparse_qsa && cache.kv_host_mapped && cache.fp8_kv &&
      T >= 16 && Hq == Hkv * 8 && HD == 256 && topk_ptr != nullptr &&
      ensure_qsa_l1_stage(stage_max_groups, topk_w, /*fp8_kv=*/true, &stage_sub_t)) {
    /* 0-ULP Chunk-Union L1 Staging Cache: gathers each unique 4-token group ONCE from L2 Host-Mapped
     * into L1 VRAM (zero-overflow sub_t guaranteed!), then executes GDDR7-speed L1 sparse GQA! */
    attn_rc = 0;
    for (int32_t t0 = 0; t0 < T && attn_rc == 0; t0 += stage_sub_t) {
      const int32_t ct = std::min<int32_t>(stage_sub_t, T - t0);
      const uint32_t next_epoch = scratch_.qsa_stage_epoch + 1u;
      if (next_epoch >= 65535u) {
        if (loom_cuda_memset(stream_, scratch_.qsa_stage_remap.ptr, 0,
                             static_cast<size_t>(scratch_.qsa_stage_remap_cap) * sizeof(uint32_t)) != 0) {
          return LOOM_ERR_CUDA;
        }
        scratch_.qsa_stage_epoch = 1u;
      } else {
        scratch_.qsa_stage_epoch = next_epoch;
      }
      const void* q_slice = static_cast<const uint8_t*>(scratch_.attn_q.ptr) +
                            static_cast<size_t>(t0) * static_cast<size_t>(Hq) * static_cast<size_t>(HD) * 2ULL;
      void* out_slice = static_cast<uint8_t*>(scratch_.attn_out.ptr) +
                        static_cast<size_t>(t0) * static_cast<size_t>(Hq) * static_cast<size_t>(HD) * 2ULL;
      const int32_t* tk_slice = topk_ptr + static_cast<size_t>(t0) * static_cast<size_t>(topk_w);
      attn_rc = loom::runtime::call_desc(qwen4_ops_->gqa_attn_staged_l2, stream_, LoomGqaStagedL2Desc{.q_bf16 = q_slice, .l2_k = cache.k_cache.ptr, .l2_k_sf_opt = cache.k_sf_cache.ptr, .l2_v = cache.v_cache.ptr, .l2_v_sf_opt = cache.v_sf_cache.ptr, .q_positions_dev = d_pos + t0, .topk_indices_dev = tk_slice, .topk_width = topk_w, .num_q_tokens = ct, .kv_len = gqa_kv_len, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .fp8_kv = /*fp8_kv=*/1, .stage_k_l1 = scratch_.qsa_stage_k.ptr, .stage_k_sf_l1_opt = scratch_.qsa_stage_k_sf.ptr, .stage_v_l1 = scratch_.qsa_stage_v.ptr, .stage_v_sf_l1_opt = scratch_.qsa_stage_v_sf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(scratch_.qsa_stage_remap.ptr), .stage_remap_cap = scratch_.qsa_stage_remap_cap, .stage_uniq_groups = static_cast<int32_t*>(scratch_.qsa_stage_uniq.ptr), .max_stage_groups = scratch_.qsa_stage_cap_groups, .stage_meta_u32 = static_cast<uint32_t*>(scratch_.qsa_stage_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(scratch_.qsa_stage_topk.ptr), .epoch_tag = scratch_.qsa_stage_epoch, .out_bf16 = out_slice});
    }
  } else if (!unified_memory_ && sparse_qsa && Hq == Hkv * 8 && HD == 256 &&
             scratch_.attn_split_ws.ptr && (T <= 16 || cache.kv_host_mapped)) {
    LoomKvShuttleView sv{};
    sv.k_l1 = cache.k_cache.ptr;
    sv.k_sf_l1 = cache.fp8_kv ? cache.k_sf_cache.ptr : nullptr;
    sv.v_l1 = cache.v_cache.ptr;
    sv.v_sf_l1 = cache.fp8_kv ? cache.v_sf_cache.ptr : nullptr;
    const bool mixed_sparse_qsa = sparse_qsa && (start_pos + 1 <= static_cast<int32_t>(cfg_.indexer_budget));
    attn_rc = 0;
    for (int32_t t0 = 0; t0 < T && attn_rc == 0; t0 += 16) {
      const int32_t ct = std::min<int32_t>(16, T - t0);
      const void* q_slice = static_cast<const uint8_t*>(scratch_.attn_q.ptr) +
                            static_cast<size_t>(t0) * static_cast<size_t>(Hq) * static_cast<size_t>(HD) * 2ULL;
      void* out_slice = static_cast<uint8_t*>(scratch_.attn_out.ptr) +
                        static_cast<size_t>(t0) * static_cast<size_t>(Hq) * static_cast<size_t>(HD) * 2ULL;
      const int32_t* tk_slice = topk_ptr ? (topk_ptr + static_cast<size_t>(t0) * static_cast<size_t>(topk_w)) : nullptr;
      const bool chunk_mixed =
          mixed_sparse_qsa && (start_pos + t0 + 1 <= static_cast<int32_t>(cfg_.indexer_budget));
      attn_rc = chunk_mixed
                    ? loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_mixed_splitk_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = q_slice, .shuttle = &sv, .req_page_table = nullptr, .req_slots = nullptr, .token_to_seq = nullptr, .q_positions_dev = d_pos + t0, .topk_indices_opt = tk_slice, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = 0, .num_q_tokens = ct, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .fp8_kv = cache.fp8_kv ? 1 : 0, .split_k = /*split_k=*/16, .split_workspace_f32 = static_cast<float*>(scratch_.attn_split_ws.ptr), .out_bf16 = out_slice})
                    : loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_splitk_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = q_slice, .shuttle = &sv, .req_page_table = nullptr, .req_slots = nullptr, .token_to_seq = nullptr, .q_positions_dev = d_pos + t0, .topk_indices_opt = tk_slice, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = 0, .num_q_tokens = ct, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .fp8_kv = cache.fp8_kv ? 1 : 0, .split_k = /*split_k=*/16, .split_workspace_f32 = static_cast<float*>(scratch_.attn_split_ws.ptr), .out_bf16 = out_slice});
    }
  } else {
    attn_rc = cache.fp8_kv
                  ? loom::runtime::call_desc(qwen4_ops_->gqa_attn_fp8, stream_, LoomGqaAttnDesc{.q_bf16 = scratch_.attn_q.ptr, .k_cache = cache.k_cache.ptr, .k_sf_cache = cache.k_sf_cache.ptr, .v_cache = cache.v_cache.ptr, .v_sf_cache = cache.v_sf_cache.ptr, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .num_q_tokens = T, .kv_len = gqa_kv_len, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .out_bf16 = scratch_.attn_out.ptr})
                  : loom::runtime::call_desc(qwen4_ops_->gqa_attn_bf16, stream_, LoomGqaAttnDesc{.q_bf16 = scratch_.attn_q.ptr, .k_cache = cache.k_cache.ptr, .v_cache = cache.v_cache.ptr, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .num_q_tokens = T, .kv_len = gqa_kv_len, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .out_bf16 = scratch_.attn_out.ptr});
  }
  if (attn_rc != 0) return LOOM_ERR_CUDA;
  return run_gated_attn_out_proj(lg.o_proj, scratch_.z_or_gate.ptr, nullptr, T, Hq, HD, /*is_gdn=*/false);
}

LoomStatus Qwen4FlashModel::run_qsa_layer_v2_paged(const Qwen4LayerGpu& lg,
                                                   int32_t T,
                                                   const int32_t* d_pos,
                                                   const int32_t* d_slot_mapping,
                                                   const int32_t* d_req_slots,
                                                   const int32_t* d_tok_to_seq,
                                                   bool sparse_qsa,
                                                   bool use_global_idx,
                                                   bool sub_in_mxfp8_ready,
                                                   bool mixed_sparse_qsa,
                                                   const int32_t* d_rope_pos,
                                                   int32_t rope_pos_offset,
                                                   const int32_t* d_mrope_pos3,
                                                   int32_t mrope_grp_g0,
                                                   int32_t mrope_grp_ng,
                                                   const int32_t* d_grp_mrope_pos3) {
  const int32_t Hq = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(cfg_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t ROT = static_cast<int32_t>(cfg_.rotary_dim);
  const int32_t IDX_H = static_cast<int32_t>(cfg_.indexer_n_heads);
  const int32_t IDX_D = static_cast<int32_t>(cfg_.indexer_head_dim);
  const int32_t IDX_Q_DIM = IDX_H * IDX_D;
  const int32_t IDX_QK_DIM = IDX_Q_DIM + IDX_D;
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const uint32_t fi = static_cast<uint32_t>(lg.full_idx);
  const int32_t ps = kv_pool_.page_size();
  const int32_t max_pps = kv_pool_.max_pages_per_seq();
  const int32_t* eff_rope_pos = d_rope_pos ? d_rope_pos : d_pos;

  /* 1. Fused Q+gate, K, V, Indexer QK projection. */
  LoomStatus st_qkv = run_dense_linear_bf16(lg.qkv_idx_proj, scratch_.sub_in.ptr, T, scratch_.fused_proj.ptr,
                                            0.0f, sub_in_mxfp8_ready);
  if (st_qkv != LOOM_OK) return st_qkv;

  void* k_ptr = nullptr;
  const void* v_ptr = nullptr;
  const void* idx_qk_ptr = nullptr;
  bool idx_k_raw_scattered = false;
  LoomStatus st_prep = qsa_prep_qkv_and_rope(qwen4_ops_, stream_, cfg_, lg, scratch_, unified_memory_, eff_rope_pos,
                                             d_slot_mapping, kv_pool_.idx_k_raw_pool_ptr(fi), sparse_qsa, T,
                                             k_ptr, v_ptr, idx_qk_ptr, idx_k_raw_scattered, d_mrope_pos3);
  if (st_prep != LOOM_OK) return st_prep;

  /* 2. Scatter K, V & raw indexer keys into fixed-address Two-Tier ShuttleKvPool (<0 -> padded no-op!). */
  const LoomKvShuttleView shuttle = kv_pool_.shuttle_view(fi);
  if (kv_pool_.config().fp8_kv) {
    if (qwen4_ops_->quantize_scatter_kv_fp8_shuttle(stream_, k_ptr, v_ptr, d_slot_mapping, T, Hkv, HD, &shuttle) != 0 ||
        (!idx_k_raw_scattered &&
         loom_dev_scatter_rows_bf16(stream_, idx_qk_ptr, IDX_QK_DIM, IDX_Q_DIM,
                                    kv_pool_.idx_k_raw_pool_ptr(fi), IDX_D, d_slot_mapping, T, IDX_D) != 0)) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (qwen4_ops_->scatter_kv_bf16_shuttle(stream_, k_ptr, v_ptr, d_slot_mapping, T, Hkv, HD, &shuttle) != 0 ||
        (!idx_k_raw_scattered &&
         loom_dev_scatter_rows_bf16(stream_, idx_qk_ptr, IDX_QK_DIM, IDX_Q_DIM,
                                    kv_pool_.idx_k_raw_pool_ptr(fi), IDX_D, d_slot_mapping, T, IDX_D) != 0)) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 3. Always compress completed 4-token indexer groups eagerly on GPU (100% CUDA-Graph & batched safe!). */
  if (d_grp_mrope_pos3 != nullptr) {
    if (mrope_grp_ng > 0 &&
        loom::runtime::call_desc(
            qwen4_ops_->qsa_compress_groups_paged_mrope_bf16, stream_,
            LoomQsaCompressPagedMropeDesc{
                .idx_k_raw_pool = kv_pool_.idx_k_raw_pool_ptr(fi),
                .k_norm_w_bf16 = lg.indexer_k_norm.ptr,
                .req_page_table = kv_pool_.d_req_page_table(),
                .req_slots = d_req_slots,
                .grp_mrope_pos3_dev = d_grp_mrope_pos3,
                .g0 = mrope_grp_g0,
                .num_groups = mrope_grp_ng,
                .max_pages_per_seq = max_pps,
                .page_size = ps,
                .compress_ratio = R,
                .head_dim = IDX_D,
                .rotary_dim = ROT,
                .mrope_s1 = cfg_.mrope_section[1],
                .mrope_s2 = cfg_.mrope_section[2],
                .rope_theta = cfg_.rope_theta,
                .eps = cfg_.rms_norm_eps,
                .idx_k_grp_pool = kv_pool_.idx_k_grp_pool_ptr(fi)}) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else if (loom::runtime::call_desc(
                 qwen4_ops_->qsa_compress_groups_paged_bf16, stream_,
                 LoomQsaCompressPagedDesc{
                     .idx_k_raw_pool = kv_pool_.idx_k_raw_pool_ptr(fi),
                     .k_norm_w_bf16 = lg.indexer_k_norm.ptr,
                     .req_page_table = kv_pool_.d_req_page_table(),
                     .req_slots = d_req_slots,
                     .token_to_seq = d_tok_to_seq,
                     .positions_dev = d_pos,
                     .g0 = /*g0=*/0,
                     .num_groups_or_tokens = T,
                     .max_pages_per_seq = max_pps,
                     .page_size = ps,
                     .compress_ratio = R,
                     .head_dim = IDX_D,
                     .rotary_dim = ROT,
                     .rope_theta = cfg_.rope_theta,
                     .rope_pos_offset = rope_pos_offset,
                     .eps = cfg_.rms_norm_eps,
                     .idx_k_grp_pool = kv_pool_.idx_k_grp_pool_ptr(fi)}) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 4. Optional sparse QSA top-k indexer selection (mixed dense+sparse batches handled natively per token!). */
  const int32_t* topk_ptr = nullptr;
  int32_t topk_w = 0;
  if (sparse_qsa) {
    if (LoomStatus iqst = qsa_prep_idx_q(qwen4_ops_, stream_, cfg_, lg, scratch_, idx_qk_ptr, eff_rope_pos, T, d_mrope_pos3); iqst != LOOM_OK) {
      return iqst;
    }
    const int32_t max_g = max_pps * (ps / R);
    uint32_t* keys_sc = nullptr;
    int32_t g_cap = 0;
    if (use_global_idx) {
      if (!scratch_.idx_keys_global.ptr || scratch_.idx_keys_global_elems < static_cast<size_t>(max_g)) {
        return LOOM_ERR_OOM_VRAM;
      }
      keys_sc = static_cast<uint32_t*>(scratch_.idx_keys_global.ptr);
      g_cap = max_g;
    }
    const int32_t out_w = static_cast<int32_t>(cfg_.indexer_budget + cfg_.indexer_compress_ratio - 1u);
    const int32_t max_chunk_t =
        use_global_idx ? std::max<int32_t>(1, static_cast<int32_t>(scratch_.idx_keys_global_elems / static_cast<size_t>(max_g)))
                       : T;
    for (int32_t t0 = 0; t0 < T; t0 += max_chunk_t) {
      const int32_t ct = std::min<int32_t>(max_chunk_t, T - t0);
      const void* q_slice = static_cast<const uint8_t*>(scratch_.idx_q.ptr) +
                            static_cast<size_t>(t0) * static_cast<size_t>(IDX_Q_DIM) * 2ULL;
      int32_t* out_slice = static_cast<int32_t*>(scratch_.idx_topk.ptr) +
                           static_cast<size_t>(t0) * static_cast<size_t>(out_w);
      if (loom::runtime::call_desc(qwen4_ops_->qsa_indexer_score_topk_paged, stream_, LoomQsaIndexerPagedDesc{.q_idx_bf16 = q_slice, .k_grp_pool_bf16 = kv_pool_.idx_k_grp_pool_ptr(fi), .req_page_table = kv_pool_.d_req_page_table(), .req_slots = d_req_slots, .token_to_seq = d_tok_to_seq + t0, .q_positions_dev = d_pos + t0, .max_pages_per_seq = max_pps, .page_size = ps, .num_q_tokens = ct, .max_groups_cap = g_cap, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = static_cast<int32_t>(cfg_.indexer_budget), .keys_scratch_dev = keys_sc, .out_topk_indices = out_slice}) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    topk_ptr = static_cast<const int32_t*>(scratch_.idx_topk.ptr);
    topk_w = out_w;
  }

  /* 5. Global Paged Two-Tier Causal GQA Attention (L1 VRAM + L2 Host-Mapped; mixed dense+sparse!).
   *    For CUDA sparse decode/verify (T<=16, GQA-8, D=256), use fixed Split-K=16 GQA-8 for 8x less KV
   *    & page-table traffic + full SM saturation while keeping 0-ULP M=1 == M=2..8 SPEC-EXACT! */
  int32_t attn_rc = -1;
  if (!unified_memory_ && sparse_qsa && T <= 16 && Hq == Hkv * 8 && HD == 256 &&
      scratch_.attn_split_ws.ptr) {
    attn_rc = mixed_sparse_qsa
                  ? loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_mixed_splitk_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = scratch_.attn_q.ptr, .shuttle = &shuttle, .req_page_table = kv_pool_.d_req_page_table(), .req_slots = d_req_slots, .token_to_seq = d_tok_to_seq, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = max_pps, .num_q_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .fp8_kv = kv_pool_.config().fp8_kv ? 1 : 0, .split_k = /*split_k=*/16, .split_workspace_f32 = static_cast<float*>(scratch_.attn_split_ws.ptr), .out_bf16 = scratch_.attn_out.ptr})
                  : loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_splitk_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = scratch_.attn_q.ptr, .shuttle = &shuttle, .req_page_table = kv_pool_.d_req_page_table(), .req_slots = d_req_slots, .token_to_seq = d_tok_to_seq, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = max_pps, .num_q_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .fp8_kv = kv_pool_.config().fp8_kv ? 1 : 0, .split_k = /*split_k=*/16, .split_workspace_f32 = static_cast<float*>(scratch_.attn_split_ws.ptr), .out_bf16 = scratch_.attn_out.ptr});
  } else {
    attn_rc =
        kv_pool_.config().fp8_kv
            ? loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_fp8_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = scratch_.attn_q.ptr, .shuttle = &shuttle, .req_page_table = kv_pool_.d_req_page_table(), .req_slots = d_req_slots, .token_to_seq = d_tok_to_seq, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = max_pps, .num_q_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .out_bf16 = scratch_.attn_out.ptr})
            : loom::runtime::call_desc(qwen4_ops_->gqa_attn_paged_bf16_shuttle, stream_, LoomGqaPagedDesc{.q_bf16 = scratch_.attn_q.ptr, .shuttle = &shuttle, .req_page_table = kv_pool_.d_req_page_table(), .req_slots = d_req_slots, .token_to_seq = d_tok_to_seq, .q_positions_dev = d_pos, .topk_indices_opt = topk_ptr, .topk_width = topk_w, .sparse_budget = static_cast<int32_t>(cfg_.indexer_budget), .max_pages_per_seq = max_pps, .num_q_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = scale, .out_bf16 = scratch_.attn_out.ptr});
  }
  if (attn_rc != 0) return LOOM_ERR_CUDA;
  /* 6. Output sigmoid gate + o_proj (SM120 fused MXFP8 for decode T<=32!). */
  return run_gated_attn_out_proj(lg.o_proj, scratch_.z_or_gate.ptr, nullptr, T, Hq, HD, /*is_gdn=*/false);
}

LoomStatus Qwen4FlashModel::embed_lookup_tokens(const int32_t* host_token_ids,
                                                int32_t T,
                                                int32_t hc_mult,
                                                void* dst_dev) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  if (!embed_l3_ondemand_) {
    if (loom_cuda_embed_lookup_ihc(stream_, embed_tokens_.ptr,
                                   static_cast<const int32_t*>(scratch_.token_ids.ptr),
                                   T, V, D, hc_mult, dst_dev) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }

  const size_t row_elems = static_cast<size_t>(D);
  const size_t row_bytes = row_elems * sizeof(uint16_t);
  host_embed_rows_.resize(static_cast<size_t>(T) * row_elems);
  const pal::FileHandle dfd = loader_.shard_direct_fd(embed_shard_id_);
  const pal::FileHandle bfd = loader_.shard_fd(embed_shard_id_);

  for (int32_t t = 0; t < T; ++t) {
    const int32_t tok = host_token_ids[t];
    uint16_t* dst_row = host_embed_rows_.data() + static_cast<size_t>(t) * row_elems;
    if (tok < 0 || tok >= V) {
      std::memset(dst_row, 0, row_bytes);
      continue;
    }
    const size_t slot = static_cast<size_t>(tok) & (kEmbedCacheSlots - 1u);
    uint16_t* c_row = embed_cache_data_.data() + slot * row_elems;
    if (embed_cache_tags_[slot] != tok) {
      const uint64_t off = embed_file_offset_ + static_cast<uint64_t>(tok) * row_bytes;
      if (!pal::pread_direct_unaligned(dfd, bfd, c_row, row_bytes, off, embed_bounce_4k_, 65536)) {
        return LOOM_ERR_IO;
      }
      embed_cache_tags_[slot] = tok;
    }
    std::memcpy(dst_row, c_row, row_bytes);
  }

  if (hc_mult == 1) {
    if (loom_cuda_memcpy_h2d(stream_, dst_dev, host_embed_rows_.data(),
                             static_cast<size_t>(T) * row_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_cuda_memcpy_h2d(stream_, scratch_.embed_tmp.ptr, host_embed_rows_.data(),
                             static_cast<size_t>(T) * row_bytes) != 0 ||
        loom_cuda_broadcast_rows_ihc(stream_, scratch_.embed_tmp.ptr, T, D, hc_mult, dst_dev) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return LOOM_OK;
}

}  // namespace loom
