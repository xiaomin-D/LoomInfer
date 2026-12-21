#ifndef LOOM_EXT_MUSE_H
#define LOOM_EXT_MUSE_H

#include "loom_device_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Optional Extension: Muse Glimmer (Dense NVFP4 + SWA/NoPE + DFlash2)
 *
 * Queried via loom_dev_get_ext_muse(). Populated on CUDA SM120 and Apple
 * Silicon Metal 4; returns NULL on CPU-only stub builds.
 * Strict compile firewall: pure C11 header (zero CUDA/Metal/C++ headers).
 * ============================================================================ */

typedef struct LoomMuseQkvgPrepDesc {
  const void* fused_qkvg_bf16; /* [num_tokens, 2*Hq*HD + 2*Hkv*HD] = [Q, K, V, Gate] */
  const int32_t* pos_dev;      /* [num_tokens] logical positions */
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;            /* Must be 128; BF16 pointers must be 8-byte aligned */
  int32_t ring_cap;            /* >0 for SWA ring cache, 0 for linear global cache */
  float rope_theta;            /* >0 for local RoPE layers, <=0 for global NoPE layers */
  float qk_scale_factor;       /* Multiplied onto weightless-RMSNorm'd Q (e.g. 3.87f) */
  float eps;                   /* Weightless QK RMSNorm epsilon (e.g. 1e-5f) */
  void* q_out_bf16;            /* [num_tokens, Hq * HD] */
  void* gate_out_bf16;         /* [num_tokens, Hq * HD] */
  void* k_cache_bf16;          /* [cap, Hkv * HD] */
  void* v_cache_bf16;          /* [cap, Hkv * HD] */
} LoomMuseQkvgPrepDesc;

typedef struct LoomMuseGqaAttnDesc {
  const void* q_bf16;           /* [num_q_tokens, num_q_heads * head_dim] */
  const void* k_cache_bf16;     /* [cap, num_kv_heads * head_dim] */
  const void* v_cache_bf16;     /* [cap, num_kv_heads * head_dim] */
  const int32_t* q_positions_dev; /* [num_q_tokens] logical positions */
  int32_t num_q_tokens;
  int32_t kv_len;               /* >0 explicit kv_len; 0 => infer q_positions_dev[T-1] + 1 (graph-safe) */
  int32_t kv_ring_cap;          /* >0 ring capacity (multiple of 32 for fast path), 0 linear */
  int32_t swa_window;           /* >0 sliding window span (window - 1); 0 full context */
  int32_t is_causal;            /* 1 causal, 0 bidirectional */
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;             /* Fast path requires head_dim == 128; other dims fall back */
  float attn_scale;
  int32_t split_k;              /* Fast path requires power-of-2 >= 1; when >1 requires split_workspace_f32 of T*Hq*split_k*130 floats */
  float* split_workspace_f32;   /* Caller-owned graph-safe FP32 workspace, or NULL for single-pass */
  void* out_bf16;               /* [num_q_tokens, num_q_heads * head_dim] */
} LoomMuseGqaAttnDesc;

typedef struct LoomExtMuseOps {
  uint32_t struct_size;
  uint32_t abi_version;

  /* Dequantize NVFP4 embedding table rows (linear FP8 E4M3 block-16 scales + scale2).
   * Preconditions: hidden_dim > 0 && (hidden_dim % 16) == 0; embed_nvfp4 8-byte aligned
   * (on Metal, out_bf16 and out_raw_bf16_opt must also be 8-byte aligned).
   * If apply_rmsnorm != 0, writes weightless RMSNorm(raw_bf16, eps) to out_bf16.
   * If out_raw_bf16_opt != NULL, also writes un-normed BF16 rows (for DFlash-2). */
  int32_t (*nvfp4_embed_lookup_bf16)(
      void* stream,
      const void* embed_nvfp4,
      const void* embed_sf_linear,
      float embed_scale2,
      const int32_t* token_ids_dev,
      int32_t num_tokens,
      int32_t vocab_size,
      int32_t hidden_dim,
      int32_t apply_rmsnorm,
      float eps,
      void* out_bf16,
      void* out_raw_bf16_opt);

  /* Fused [Q, K, V, Gate] split + weightless QK RMSNorm + qk_scale_factor + optional RoPE + KV scatter. */
  int32_t (*muse_qkvg_prep_bf16)(void* stream, const LoomMuseQkvgPrepDesc* desc);

  /* Fused centered RMSNorm (1 + weight) + residual add: inout_res += BF16(centered_rmsnorm(x, w, eps)). */
  int32_t (*rmsnorm_plus1_add_bf16)(
      void* stream,
      const void* x_bf16,
      const void* weight_bf16,
      int32_t rows,
      int32_t dim,
      float eps,
      void* inout_res_bf16);

  /* In-place FP32 logit scaling + Gemma/Muse tanh softcap:
   *   v = v * output_multiplier; if (softcap > 0) v = softcap * tanh(v / softcap). */
  int32_t (*logit_scale_softcap_f32)(
      void* stream,
      float* inout_logits_f32,
      int32_t rows,
      int32_t vocab_size,
      float output_multiplier,
      float softcap);

  /* Fused post-norm + residual add + next pre-norm (exact BF16 rounding preserved):
   *   inout_res = BF16(inout_res + BF16(centered_rmsnorm(x, post_w, post_eps)))
   *   out_prenorm = BF16(centered_rmsnorm(inout_res, pre_w, pre_eps)) */
  int32_t (*rmsnorm_plus1_add_prenorm_bf16)(
      void* stream,
      const void* x_bf16,
      const void* post_weight_bf16,
      float post_eps,
      void* inout_res_bf16,
      const void* pre_weight_bf16,
      float pre_eps,
      int32_t rows,
      int32_t dim,
      void* out_prenorm_bf16);

  /* High-throughput HD=128 GQA-16 (causal) / GQA-4 (bidirectional) TensorCore / Metal 4 MPP Split-K attention. */
  int32_t (*gqa_attn_d128_splitk_bf16)(void* stream, const LoomMuseGqaAttnDesc* desc);

  /* Bank-conflict-free / bit-trick Split-K W4A16 NVFP4 linear (M=1..16 0-ULP M-invariant).
   * When split_k > 1, split_ws_f32 must hold at least (size_t)split_k * m * n floats. */
  int32_t (*nvfp4_w4a16_linear_sk)(
      void* stream,
      const void* a_bf16,
      const void* b_nvfp4,
      const void* b_sf_linear,
      float b_scale2,
      int32_t m,
      int32_t n,
      int32_t k,
      int32_t split_k,
      int32_t f32_out,
      float* split_ws_f32,
      void* out_ptr);

  /* Native SM120 W4A4 NVFP4 MMA linear (optional, NULL on Metal).
   * Preconditions: active device is SM120+, 1 <= m <= 16, n > 0, k >= 256 && (k % 256) == 0,
   * b_nvfp4/b_sf_linear/act_q_ws/act_sf_ws all 16-byte aligned.
   * If a_bf16_opt != NULL, quantizes a_bf16_opt with a_input_scale into act_q_ws/act_sf_ws first;
   * if a_bf16_opt == NULL, consumes pre-quantized act_q_ws [m, k/2] and act_sf_ws [m, k/16] directly. */
  int32_t (*nvfp4_w4a4_linear_sk_bf16)(
      void* stream,
      const void* a_bf16_opt,
      float a_input_scale,
      const void* b_nvfp4,
      const void* b_sf_linear,
      float b_scale2,
      int32_t m,
      int32_t n,
      int32_t k,
      int32_t split_k,
      void* act_q_ws,
      void* act_sf_ws,
      float* split_ws_f32,
      void* out_bf16);

  /* Fused SwiGLU split + BF16-exact intermediate rounding + block-16 linear NVFP4 quantization (optional, NULL on Metal). */
  int32_t (*swiglu_split_quant_nvfp4_bf16)(
      void* stream,
      const void* gate_up_bf16,
      int32_t rows,
      int32_t inter_dim,
      float down_input_scale,
      void* out_mid_fp4,
      void* out_mid_sf);

  /* Multi-CTA Split-K BF16 TensorCore GEMM for M <= 16 (optional, NULL on Metal).
   * Computes out_bf16[M, N] = A[M, K] @ B[N, K]^T with 128B-coalesced cp.async and FP32 Split-K reduction.
   * Preconditions: 1 <= m <= 16, n > 0, k >= 64 && (k % 64) == 0, a/b 16-byte aligned;
   * when split_k > 1, split_ws_f32 must hold at least (size_t)split_k * m * n floats. */
  int32_t (*bf16_gemm_m16_sk_bf16)(
      void* stream,
      const void* a_bf16,
      const void* b_bf16,
      int32_t m,
      int32_t n,
      int32_t k,
      int32_t split_k,
      float* split_ws_f32,
      void* out_bf16);
} LoomExtMuseOps;

/* Returns static extension table on CUDA and Metal 4, or NULL on CPU-only stub. */
LOOM_DEVICE_API const LoomExtMuseOps* loom_dev_get_ext_muse(void);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EXT_MUSE_H */
