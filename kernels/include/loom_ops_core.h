#ifndef LOOM_OPS_CORE_H
#define LOOM_OPS_CORE_H

#include "loom_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Layer 2: Descriptor-Driven Routed MoE ABI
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

enum LoomMoeFlags {
  LOOM_MOE_FLAG_NONE                  = 0u,
  LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP = (1u << 0)
};

typedef struct LoomRoutedMoeDesc {
  int32_t weight_dtype;       /* LOOM_DTYPE_MXFP4_E2M1 or LOOM_DTYPE_NVFP4_E2M1 */
  int32_t scale_layout;       /* LOOM_SCALE_BLOCK32_UE8M0 or LOOM_SCALE_BLOCK16_E4M3_* */
  int32_t act_kind;           /* LOOM_ACT_CLAMPED_SWIGLU or LOOM_ACT_SILU */
  uint32_t flags;             /* Bitmask of LoomMoeFlags */

  const void* act_ptr;        /* [T, hidden_dim] activations */
  const void* act_scale_ptr;  /* [T, hidden_dim/32] UE8M0 scales or NULL */
  const void* expert_ptrs;    /* Array of model-specific expert pointer structs */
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

/* Unified descriptor-driven Routed MoE dispatcher (routes through optional backend extension).
 * Returns 0 on success, -1 on invalid arguments, or LOOM_OP_UNSUPPORTED when the active backend
 * does not support the requested dtype/scale combination. */
#define LOOM_OP_UNSUPPORTED (-99)
LOOM_DEVICE_API int32_t loom_op_routed_moe(void* stream, const LoomRoutedMoeDesc* desc);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_OPS_CORE_H */
