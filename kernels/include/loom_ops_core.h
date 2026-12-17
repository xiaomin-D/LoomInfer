#ifndef LOOM_OPS_CORE_H
#define LOOM_OPS_CORE_H

#include "loom_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Layer 2: Orthogonal Pure-C11 Descriptor-Driven Compute ABI
 *
 * Unifies dense quantized GEMMs and routed MoE execution behind flat POD
 * descriptors so adding new models, quantization formats, or GPU backends
 * avoids combinatorial C function explosion.
 * ============================================================================ */

enum LoomQuantDtype {
  LOOM_DTYPE_BF16       = 0,
  LOOM_DTYPE_FP16       = 1,
  LOOM_DTYPE_FP32       = 2,
  LOOM_DTYPE_FP8_E4M3   = 3,
  LOOM_DTYPE_NVFP4_E2M1 = 4,
  LOOM_DTYPE_MXFP4_E2M1 = 5,
  LOOM_DTYPE_MXFP8_E4M3 = 6
};

enum LoomScaleLayout {
  LOOM_SCALE_NONE                = 0,
  LOOM_SCALE_PER_ROW_F32         = 1,
  LOOM_SCALE_GROUP32_F16         = 2,
  LOOM_SCALE_BLOCK16_E4M3_SWIZ   = 3,
  LOOM_SCALE_BLOCK16_E4M3_LINEAR = 4,
  LOOM_SCALE_BLOCK32_UE8M0       = 5,
  LOOM_SCALE_BLOCK32X32_UE8M0    = 6
};

enum LoomActKind {
  LOOM_ACT_NONE           = 0,
  LOOM_ACT_SILU           = 1,
  LOOM_ACT_SIGMOID        = 2,
  LOOM_ACT_CLAMPED_SWIGLU = 3
};

typedef struct LoomQuantGemmDesc {
  const void* a_ptr;          /* [M, K] (or [M, num_groups * K] when grouped) */
  const void* a_scale_ptr;    /* Activation block scales (NULL if BF16/FP32) */
  int32_t a_dtype;            /* LoomQuantDtype */
  int32_t a_scale_layout;     /* LoomScaleLayout */
  int32_t a_row_stride;       /* Elements per row (0 -> default K * num_groups) */
  int32_t a_scale_stride;     /* Scale elements per row (0 -> default) */

  const void* b_ptr;          /* [N, K] row-major weight matrix */
  const void* b_scale_ptr;    /* Weight scales (NULL if BF16 or per-tensor F32) */
  int32_t b_dtype;            /* LoomQuantDtype */
  int32_t b_scale_layout;     /* LoomScaleLayout */
  float b_tensor_scale;       /* Per-tensor alpha / weight_scale_2 (default 1.0) */

  const void* bias_ptr;       /* Optional [N] bias (NULL if unused) */
  void* out_ptr;              /* [M, N] output buffer */
  int32_t out_dtype;          /* LoomQuantDtype (LOOM_DTYPE_BF16 or LOOM_DTYPE_FP32) */

  int32_t m;
  int32_t n;
  int32_t k;                  /* Per-group K dimension */
  int32_t num_groups;         /* 1 = standard GEMM; >1 = grouped GEMM (e.g., DSV4.1 wo_a) */
  float alpha;                /* Output multiplier (0.0 treated as 1.0 for convenience) */
  float beta;                 /* Residual accumulation multiplier (0.0 overwrite, 1.0 add) */
} LoomQuantGemmDesc;

/* Unified descriptor-driven Quantized GEMM dispatcher (BF16 / FP8-W8A16 / FP8-G32 / MXFP8-32x32 / NVFP4). */
LOOM_CUDA_API int32_t loom_op_quant_gemm(void* stream, const LoomQuantGemmDesc* desc);

enum LoomMoeFlags {
  LOOM_MOE_FLAG_NONE                  = 0u,
  LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP = (1u << 0) /* Force 0-ULP GPU==CPU cross-tier parity (Path C hybrid) */
};

typedef struct LoomRoutedMoeDesc {
  int32_t weight_dtype;       /* LOOM_DTYPE_MXFP4_E2M1 or LOOM_DTYPE_NVFP4_E2M1 */
  int32_t scale_layout;       /* LOOM_SCALE_BLOCK32_UE8M0 or LOOM_SCALE_BLOCK16_E4M3_* */
  int32_t act_kind;           /* LOOM_ACT_CLAMPED_SWIGLU or LOOM_ACT_SILU */
  uint32_t flags;             /* Bitmask of LoomMoeFlags */

  const void* act_ptr;        /* [T, hidden_dim] activations (MXFP8 or BF16 depending on weight_dtype) */
  const void* act_scale_ptr;  /* [T, hidden_dim/32] UE8M0 scales (MXFP4) or NULL */
  const void* expert_ptrs;    /* Array of LoomMxfp4ExpertPtrs[num_experts] (for MXFP4) */
  int32_t num_experts;

  const int32_t* assign_toks;    /* [num_assigns] token indices */
  const int32_t* assign_slots;   /* [num_assigns] output slot indices */
  const int32_t* assign_eids;    /* [num_assigns] expert IDs */
  const float* assign_weights;   /* [num_assigns] routing weights */
  int32_t num_assigns;

  int32_t hidden_dim;
  int32_t inter_dim;
  float swiglu_limit;

  void* mid_bf16;             /* Workspace [num_assigns, inter_dim] BF16 */
  void* mid_q;                /* Workspace [num_assigns, inter_dim] quantized intermediate */
  void* mid_scale;            /* Workspace [num_assigns, inter_dim/32] scales */
  void* out_slots_bf16;       /* Output [total_slots, hidden_dim] BF16 */
} LoomRoutedMoeDesc;

/* Unified descriptor-driven Routed MoE dispatcher (currently MXFP4 SM120; extensible to NVFP4/FP8). */
LOOM_CUDA_API int32_t loom_op_routed_moe(void* stream, const LoomRoutedMoeDesc* desc);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_OPS_CORE_H */
