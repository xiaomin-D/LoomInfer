#include "loom_device_ops.h"
#include "loom_ext_dsv41.h"

/*
 * Backend-agnostic Pure-C11 Descriptor Dispatcher for Loom Kernel Layer 2.
 * Compiled identically into CUDA SM120, Apple Metal 4, and CPU-stub libloom_device_ops.
 */

extern "C" {

int32_t loom_op_routed_moe(void* stream, const LoomRoutedMoeDesc* desc) {
  if (!desc || !desc->act_ptr || !desc->expert_ptrs || !desc->out_slots_bf16 ||
      desc->num_experts <= 0 || desc->hidden_dim <= 0 || desc->inter_dim <= 0) {
    return -1;
  }
  if (desc->num_assigns <= 0) return 0;

  if (desc->weight_dtype == LOOM_DTYPE_MXFP4_E2M1 &&
      desc->scale_layout == LOOM_SCALE_BLOCK32_UE8M0 &&
      desc->act_kind == LOOM_ACT_CLAMPED_SWIGLU) {
    const LoomExtDsv41Ops* dsv = loom_dev_get_ext_dsv41();
    if (!dsv || !dsv->mxfp4_moe_assigns_bf16) return LOOM_OP_UNSUPPORTED;
    return dsv->mxfp4_moe_assigns_bf16(stream, desc);
  }

  return LOOM_OP_UNSUPPORTED;
}

}  // extern "C"
