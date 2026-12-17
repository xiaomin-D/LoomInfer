#include "loom_device_ops.h"
#include "loom_ops_core.h"

/*
 * Backend-agnostic Pure-C11 Descriptor Dispatcher for Loom Kernel Layer 2.
 * Compiled identically into CUDA SM120, Apple Metal 4, and CPU-stub libloom_cuda_ops.
 */

extern "C" {

int32_t loom_op_quant_gemm(void* stream, const LoomQuantGemmDesc* desc) {
  if (!desc || !desc->a_ptr || !desc->b_ptr || !desc->out_ptr ||
      desc->m <= 0 || desc->n <= 0 || desc->k <= 0) {
    return -1;
  }
  const float alpha = (desc->alpha == 0.0f) ? 1.0f : desc->alpha;
  const int32_t groups = (desc->num_groups > 0) ? desc->num_groups : 1;

  /* 1. BF16 x BF16 -> BF16 / FP32 */
  if (desc->a_dtype == LOOM_DTYPE_BF16 && desc->b_dtype == LOOM_DTYPE_BF16 && groups == 1) {
    if (desc->out_dtype == LOOM_DTYPE_FP32) {
      return loom_cuda_gemm_bf16_f32out(stream, desc->a_ptr, desc->b_ptr,
                                        desc->m, desc->n, desc->k, alpha, desc->beta,
                                        static_cast<float*>(desc->out_ptr));
    }
    return loom_cuda_gemm_bf16(stream, desc->a_ptr, desc->b_ptr, desc->bias_ptr,
                               desc->m, desc->n, desc->k, alpha, desc->beta, desc->out_ptr);
  }

  /* 2. BF16 x FP32 -> FP32 (e.g., high-precision router / compressor projections) */
  if (desc->a_dtype == LOOM_DTYPE_BF16 && desc->b_dtype == LOOM_DTYPE_FP32 &&
      desc->out_dtype == LOOM_DTYPE_FP32 && groups == 1) {
    return loom_cuda_gemm_bf16_f32w_f32out(stream, desc->a_ptr,
                                           static_cast<const float*>(desc->b_ptr),
                                           desc->m, desc->n, desc->k,
                                           static_cast<float*>(desc->out_ptr));
  }

  /* 3. BF16 x FP8-G32 (Group-32 FP16 scale, Qwen4 optional dense quant) */
  if (desc->a_dtype == LOOM_DTYPE_BF16 && desc->b_dtype == LOOM_DTYPE_FP8_E4M3 &&
      desc->b_scale_layout == LOOM_SCALE_GROUP32_F16 && groups == 1) {
    if (desc->out_dtype == LOOM_DTYPE_FP32) {
      return loom_dev_fp8_g32_linear_f32out(stream, desc->a_ptr, desc->b_ptr, desc->b_scale_ptr,
                                            desc->m, desc->n, desc->k,
                                            static_cast<float*>(desc->out_ptr));
    }
    return loom_dev_fp8_g32_linear_bf16(stream, desc->a_ptr, desc->b_ptr, desc->b_scale_ptr,
                                        desc->m, desc->n, desc->k, desc->beta, desc->out_ptr);
  }

  /* 4. BF16 x FP8-W8A16 per-row FP32 scale (Hy4 dense weights) */
  if (desc->a_dtype == LOOM_DTYPE_BF16 && desc->b_dtype == LOOM_DTYPE_FP8_E4M3 &&
      desc->b_scale_layout == LOOM_SCALE_PER_ROW_F32 && groups == 1) {
    return loom_cuda_gemm_fp8_w8a16_bf16(stream, desc->a_ptr, desc->b_ptr,
                                         static_cast<const float*>(desc->b_scale_ptr),
                                         desc->bias_ptr, desc->m, desc->n, desc->k,
                                         alpha, desc->beta, desc->out_ptr, nullptr);
  }

  /* 5. MXFP8 (E4M3 + Block-32 UE8M0) x MXFP8 (32x32 UE8M0) -> BF16 (Standard & Grouped) */
  if (desc->a_dtype == LOOM_DTYPE_MXFP8_E4M3 && desc->b_dtype == LOOM_DTYPE_MXFP8_E4M3 &&
      desc->a_scale_layout == LOOM_SCALE_BLOCK32_UE8M0 &&
      desc->b_scale_layout == LOOM_SCALE_BLOCK32X32_UE8M0 &&
      desc->out_dtype == LOOM_DTYPE_BF16) {
    if (groups > 1) {
      return loom_dsv41_wo_a_grouped_mxfp8_bf16(stream, desc->a_ptr, desc->a_scale_ptr,
                                                desc->b_ptr, desc->b_scale_ptr,
                                                desc->m, groups, desc->n / groups, desc->k,
                                                desc->out_ptr);
    }
    return loom_dsv41_fp8_b32_gemm_bf16(stream, desc->a_ptr, desc->a_scale_ptr,
                                        desc->b_ptr, desc->b_scale_ptr,
                                        desc->m, desc->n, desc->k,
                                        desc->beta, desc->out_ptr);
  }

  /* 6. W4A4 NVFP4 (Swizzled Block-16 E4M3 scales -> CUTLASS SM120) */
  if (desc->a_dtype == LOOM_DTYPE_NVFP4_E2M1 && desc->b_dtype == LOOM_DTYPE_NVFP4_E2M1 &&
      desc->a_scale_layout == LOOM_SCALE_BLOCK16_E4M3_SWIZ &&
      desc->b_scale_layout == LOOM_SCALE_BLOCK16_E4M3_SWIZ &&
      desc->out_dtype == LOOM_DTYPE_BF16 && groups == 1) {
    return loom_cuda_nvfp4_gemm(stream, desc->a_ptr, desc->a_scale_ptr,
                                desc->b_ptr, desc->b_scale_ptr,
                                desc->m, desc->n, desc->k,
                                desc->b_tensor_scale, desc->out_ptr);
  }

  /* 7. BF16 x NVFP4 Linear (Linear Block-16 E4M3 scales -> Qwen4 / Metal 4) */
  if (desc->a_dtype == LOOM_DTYPE_BF16 && desc->b_dtype == LOOM_DTYPE_NVFP4_E2M1 &&
      desc->b_scale_layout == LOOM_SCALE_BLOCK16_E4M3_LINEAR && groups == 1) {
    if (desc->out_dtype == LOOM_DTYPE_FP32) {
      return loom_dev_nvfp4_linear_f32out(stream, desc->a_ptr, desc->b_ptr, desc->b_scale_ptr,
                                          desc->b_tensor_scale, desc->m, desc->n, desc->k,
                                          static_cast<float*>(desc->out_ptr));
    }
    return loom_dev_nvfp4_linear_bf16(stream, desc->a_ptr, desc->b_ptr, desc->b_scale_ptr,
                                      desc->b_tensor_scale, desc->m, desc->n, desc->k,
                                      desc->out_ptr);
  }

  return -99; /* Unsupported dtype/layout combination */
}

int32_t loom_op_routed_moe(void* stream, const LoomRoutedMoeDesc* desc) {
  if (!desc || !desc->act_ptr || !desc->expert_ptrs || !desc->out_slots_bf16 ||
      desc->num_experts <= 0 || desc->hidden_dim <= 0 || desc->inter_dim <= 0) {
    return -1;
  }
  if (desc->num_assigns <= 0) return 0;

  if (desc->weight_dtype == LOOM_DTYPE_MXFP4_E2M1 &&
      desc->scale_layout == LOOM_SCALE_BLOCK32_UE8M0) {
    return loom_dsv41_mxfp4_moe_assigns_bf16_ex(
        stream, desc->act_ptr, desc->act_scale_ptr,
        static_cast<const LoomMxfp4ExpertPtrs*>(desc->expert_ptrs),
        desc->num_experts, desc->assign_toks, desc->assign_slots,
        desc->assign_eids, desc->assign_weights, desc->num_assigns,
        desc->hidden_dim, desc->inter_dim, desc->swiglu_limit,
        desc->flags, desc->mid_bf16, desc->mid_q, desc->mid_scale, desc->out_slots_bf16);
  }

  return -99;
}

}  // extern "C"
