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
  int32_t head_dim;            /* Must be even and <= 256 (128 fast path) */
  int32_t ring_cap;            /* >0 for SWA ring cache, 0 for linear global cache */
  float rope_theta;            /* >0 for local RoPE layers, <=0 for global NoPE layers */
  float qk_scale_factor;       /* Multiplied onto weightless-RMSNorm'd Q (e.g. 3.87f) */
  float eps;                   /* Weightless QK RMSNorm epsilon (e.g. 1e-5f) */
  void* q_out_bf16;            /* [num_tokens, Hq * HD] */
  void* gate_out_bf16;         /* [num_tokens, Hq * HD] */
  void* k_cache_bf16;          /* [cap, Hkv * HD] */
  void* v_cache_bf16;          /* [cap, Hkv * HD] */
} LoomMuseQkvgPrepDesc;

typedef struct LoomExtMuseOps {
  uint32_t struct_size;
  uint32_t abi_version;

  /* Dequantize NVFP4 embedding table rows (linear FP8 E4M3 block-16 scales + scale2).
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
} LoomExtMuseOps;

/* Returns static extension table on CUDA and Metal 4, or NULL on CPU-only stub. */
LOOM_DEVICE_API const LoomExtMuseOps* loom_dev_get_ext_muse(void);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EXT_MUSE_H */
