#include "loom_device_ops.h"

#include <cstdio>
#include <cstring>

#define LOOM_STUB(fn, ...) int32_t fn(__VA_ARGS__) { return -1; }

extern "C" {

int32_t loom_cuda_set_device(int32_t device_id) {
  return (device_id == 0) ? 0 : -1;
}
int32_t loom_cuda_get_device(int32_t* out_device_id) {
  if (!out_device_id) return -1;
  *out_device_id = 0;
  return 0;
}
int32_t loom_cuda_release_qwen4_scratch(void) { return 0; }
int32_t loom_cuda_release_scratch(void) { return 0; }

int32_t loom_cuda_probe_device(int32_t device_id, LoomCudaDeviceInfo* out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->device_id = device_id;
  std::snprintf(out_info->name, sizeof(out_info->name), "CPU-Stub (No CUDA Toolkit)");
  return 0;
}

LOOM_STUB(loom_cuda_host_register, void*, size_t)
int32_t loom_cuda_host_unregister(void*) { return 0; }
int32_t loom_cuda_host_get_device_ptr(const void*, void** out_dev_ptr) {
  if (out_dev_ptr) *out_dev_ptr = nullptr;
  return -1;
}
int32_t loom_cuda_host_alloc(void** out_ptr, size_t) {
  if (out_ptr) *out_ptr = nullptr;
  return -1;
}
int32_t loom_cuda_host_alloc_mapped(void** out_host_ptr, void** out_dev_ptr, size_t) {
  if (out_host_ptr) *out_host_ptr = nullptr;
  if (out_dev_ptr) *out_dev_ptr = nullptr;
  return -1;
}
int32_t loom_cuda_host_free(void*) { return 0; }
int32_t loom_cuda_mem_get_info(uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
  if (out_free_bytes) *out_free_bytes = 0;
  if (out_total_bytes) *out_total_bytes = 0;
  return -1;
}

int32_t loom_cuda_malloc(void** out_ptr, size_t) {
  if (out_ptr) *out_ptr = nullptr;
  return -1;
}
int32_t loom_cuda_free(void*) { return 0; }
LOOM_STUB(loom_cuda_memset, void*, void*, int32_t, size_t)
LOOM_STUB(loom_cuda_memcpy_h2d, void*, void*, const void*, size_t)
LOOM_STUB(loom_cuda_memcpy_d2h, void*, void*, const void*, size_t)
LOOM_STUB(loom_cuda_memcpy_d2d, void*, void*, const void*, size_t)
int32_t loom_cuda_device_sync(void) { return 0; }
int32_t loom_cuda_stream_create(void** out_stream) {
  if (out_stream) *out_stream = nullptr;
  return -1;
}
int32_t loom_cuda_stream_destroy(void*) { return 0; }
int32_t loom_cuda_stream_sync(void*) { return 0; }
int32_t loom_cuda_stream_query(void*) { return 0; }
int32_t loom_cuda_event_create(void** out_event) {
  if (out_event) *out_event = nullptr;
  return -1;
}
int32_t loom_cuda_event_destroy(void*) { return 0; }
LOOM_STUB(loom_cuda_event_record, void*, void*)
LOOM_STUB(loom_cuda_stream_wait_event, void*, void*)
int32_t loom_cuda_event_sync(void*) { return 0; }
int32_t loom_cuda_event_query(void*) { return 0; }

LOOM_STUB(loom_cuda_graph_begin_capture, void*)
int32_t loom_cuda_graph_end_capture(void*, void** out_graph_exec) {
  if (out_graph_exec) *out_graph_exec = nullptr;
  return -1;
}
LOOM_STUB(loom_cuda_graph_launch, void*, void*)
int32_t loom_cuda_graph_destroy(void*) { return 0; }

size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim) {
  if (rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) return 0;
  const size_t m_tiles = (static_cast<size_t>(rows) + 127ULL) / 128ULL;
  const size_t k_tiles = (static_cast<size_t>(k_dim / 16) + 3ULL) / 4ULL;
  return m_tiles * k_tiles * 512ULL;
}

LOOM_STUB(loom_cuda_swizzle_e4m3_scales, void*, const void*, void*, int32_t, int32_t)
LOOM_STUB(loom_cuda_swizzle_e4m3_scales_grouped, void*, const void*, void*, const int32_t*, int32_t, int32_t)
LOOM_STUB(loom_cuda_swizzle_e4m3_scales_inplace_batch, void*, void* const*, int32_t, int32_t, int32_t)
LOOM_STUB(loom_cuda_quantize_bf16_to_nvfp4, void*, const void*, int32_t, int32_t, float, void*, void*)
LOOM_STUB(loom_cuda_nvfp4_gemm, void*, const void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_nvfp4_grouped_gemm, void*, const void*, const void*, const void*, const void*, const float*, const int32_t*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_nvfp4_grouped_gemm_ptrs, void*, const void*, const void*, const void* const*, const void* const*, const float*, const int32_t*, int32_t, int32_t, int32_t, void*)

LOOM_STUB(loom_cuda_hisparse_resolve, void*, const int32_t*, int32_t, int32_t*, uint64_t*, int32_t*, int32_t, uint64_t, int32_t*, int32_t*, int32_t*, int32_t*)
LOOM_STUB(loom_cuda_engram_lookup_norm, void*, const void*, const void*, const uint8_t*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_engram_gated_update, void*, const void*, const void*, const uint8_t*, const void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, void*)

LOOM_STUB(loom_cuda_gemm_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float, float, void*)
LOOM_STUB(loom_cuda_gemm_bf16_f32out, void*, const void*, const void*, int32_t, int32_t, int32_t, float, float, float*)
LOOM_STUB(loom_cuda_gemm_bf16_f32w_f32out, void*, const void*, const float*, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_cuda_gemm_strided_batched_bf16, void*, const void*, int64_t, int64_t, const void*, int64_t, int64_t, bool, int32_t, int32_t, int32_t, int32_t, void*, int64_t, int64_t)

LOOM_STUB(loom_cuda_rmsnorm_bf16, void*, const void*, const void*, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_rmsnorm_strided_bf16, void*, const void*, int32_t, const void*, int32_t, int32_t, float, void*, int32_t)

LOOM_STUB(loom_cuda_ihc_pre, void*, const void*, const float*, const float*, const float*, int32_t, int32_t, int32_t, float, float, float, void*, float*)
LOOM_STUB(loom_cuda_ihc_post, void*, const void*, const float*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_ihc_head, void*, const void*, const float*, const float*, const float*, int32_t, int32_t, int32_t, float, float, void*)

LOOM_STUB(loom_cuda_rope_interleaved_bf16, void*, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float)
LOOM_STUB(loom_cuda_mla_absorbed_attn_bf16, void*, const void*, const void*, int32_t, int32_t, const void*, const void*, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)

LOOM_STUB(loom_cuda_sigmoid_gate_mul_bf16, void*, void*, const void*, int64_t)
LOOM_STUB(loom_cuda_swiglu_bf16, void*, const void*, const void*, int64_t, float, void*)
LOOM_STUB(loom_cuda_moe_router_sigmoid_topk, void*, const float*, const float*, int32_t, int32_t, int32_t, bool, float, int32_t*, float*)
LOOM_STUB(loom_cuda_embed_lookup_ihc, void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_add_bf16, void*, const void*, const void*, int64_t, void*)
LOOM_STUB(loom_cuda_argmax_f32, void*, const float*, int32_t, int32_t, int32_t*)
LOOM_STUB(loom_cuda_argmax_prob_f32, void*, const float*, int32_t, int32_t, int32_t*, float*)

LOOM_STUB(loom_cuda_copy_strided_bf16, void*, const void*, int32_t, int32_t, void*, int32_t, int32_t, int32_t, int32_t)
LOOM_STUB(loom_cuda_gather_rows_bf16, void*, const void*, const int32_t*, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_quantize_bf16_to_nvfp4_grouped, void*, const void*, const int32_t*, const float*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_cuda_scatter_weighted_add_bf16_to_f32, void*, const void*, const int32_t*, const float*, int32_t, int32_t, float*)
LOOM_STUB(loom_cuda_add_f32_to_bf16, void*, const float*, const float*, int64_t, void*)
LOOM_STUB(loom_cuda_hisparse_scatter_kv, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_cuda_mla_absorbed_sparse_attn_bf16, void*, const void*, const void*, int32_t, int32_t, const void*, const void*, const int32_t*, int32_t, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_indexer_pool_groups_bf16, void*, const void*, const float*, const float*, const float*, const void*, const int32_t*, int32_t, int32_t, float, float, void*)
LOOM_STUB(loom_cuda_indexer_score_topk, void*, const void*, const float*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float*, int32_t*)

LOOM_STUB(loom_cuda_gated_residual_add_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_mla_absorbed_dfly_attn_bf16, void*, const void*, const void*, int32_t, int32_t, const void*, const void*, const int32_t*, int32_t, int32_t, const void*, const void*, const float*, int32_t, int32_t, int32_t, int32_t, bool, float, void*)
LOOM_STUB(loom_cuda_scatter_weighted_add_bf16_to_f64, void*, const void*, const int32_t*, const float*, int32_t, int32_t, double*)
LOOM_STUB(loom_cuda_scatter_weighted_set_bf16_to_f64, void*, const void*, const int32_t*, const float*, int32_t, int32_t, int32_t, double*)
LOOM_STUB(loom_cuda_add_f64_to_bf16, void*, const double*, const double*, int64_t, void*)

LOOM_STUB(loom_cuda_ihc_pre_rmsnorm, void*, const void*, const float*, const float*, const float*, const void*, int32_t, int32_t, int32_t, float, float, float, void*, void*, float*)
LOOM_STUB(loom_cuda_kv_norm_rope_write_devpos, void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, float, float, void*, void*)
LOOM_STUB(loom_cuda_mla_absorbed_attn_bf16_devlen, void*, const void*, const void*, int32_t, int32_t, const void*, const void*, const int32_t*, const float*, int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_mla_absorbed_dfly_attn_bf16_devlen, void*, const void*, const void*, int32_t, int32_t, const void*, const void*, const int32_t*, const int32_t*, int32_t, const void*, const void*, const float*, int32_t, int32_t, int32_t, int32_t, bool, float, void*)

LOOM_STUB(loom_cuda_quantize_bf16_to_fp8_rowwise, void*, const void*, int32_t, int32_t, void*, float*)
LOOM_STUB(loom_cuda_dequant_fp8_rowwise_to_bf16, void*, const void*, const float*, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_gemm_fp8_w8a16_bf16, void*, const void*, const void*, const float*, const void*, int32_t, int32_t, int32_t, float, float, void*, void*)
LOOM_STUB(loom_cuda_gemm_fp8_w8a16_dual_bf16, void*, const void*, const void*, const float*, int32_t, void*, const void*, const float*, int32_t, void*, int32_t, int32_t)
LOOM_STUB(loom_cuda_gemm_fp8_w8a16_f32out, void*, const void*, const void*, const float*, int32_t, int32_t, int32_t, float, float, float*, void*)
LOOM_STUB(loom_cuda_gemm_strided_batched_fp8_w8a16_bf16, void*, const void*, int64_t, int64_t, const void*, const float*, int32_t, int32_t, int32_t, int32_t, void*, int64_t, int64_t, void*)
LOOM_STUB(loom_cuda_broadcast_rows_ihc, void*, const void*, int32_t, int32_t, int32_t, void*)

LOOM_STUB(loom_cuda_kv_norm_rope_write_mxfp8_devpos, void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, float, void*)
LOOM_STUB(loom_cuda_mla_absorbed_attn_mxfp8_devlen, void*, const void*, const void*, int32_t, int32_t, const void*, const int32_t*, const float*, int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_hisparse_scatter_kv_mxfp8, void*, const void*, const int32_t*, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_mla_absorbed_sparse_attn_mxfp8, void*, const void*, const void*, int32_t, int32_t, const void*, const int32_t*, int32_t, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_mla_absorbed_dfly_attn_mxfp8_devlen, void*, const void*, const void*, int32_t, int32_t, const void*, const int32_t*, const int32_t*, int32_t, int32_t, const void*, const float*, int32_t, int32_t, int32_t, int32_t, bool, float, void*)
LOOM_STUB(loom_cuda_indexer_pool_groups_mxfp4, void*, const void*, const float*, const float*, const float*, const void*, const int32_t*, int32_t, int32_t, float, float, void*, void*)
LOOM_STUB(loom_cuda_indexer_score_topk_mxfp4, void*, const void*, const float*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float*, int32_t*)
LOOM_STUB(loom_cuda_hisparse_map_slots_gpu, void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t*, int32_t*)
LOOM_STUB(loom_cuda_hisparse_update_slot_map_gpu, void*, int32_t*, const int32_t*, const int32_t*, int32_t, int32_t)

LOOM_STUB(loom_cuda_nvfp4_mlp_small_m, void*, const void*, int32_t, int32_t, int32_t, const void*, const void*, float, float, const void*, const void*, float, float, const void*, const void*, float, float, float, void*, void*, void*, void*)
LOOM_STUB(loom_cuda_nvfp4_decode_moe_f64, void*, const void*, const LoomNvfp4DecodeExpertDesc*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*, double*)
LOOM_STUB(loom_cuda_nvfp4_decode_moe_set_f64, void*, const void*, const LoomNvfp4DecodeExpertDesc*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, float, void*, void*, void*, void*, double*)
LOOM_STUB(loom_cuda_topk_prob_f32, void*, const float*, int32_t, int32_t, int32_t, int32_t*, float*)
LOOM_STUB(loom_cuda_mla_absorbed_attn_mxfp8_tree, void*, const void*, const void*, int32_t, int32_t, const void*, const int32_t*, const float*, int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, const uint64_t*, void*)
LOOM_STUB(loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled, void*, const void*, int32_t, int32_t, float, void*, void*)
LOOM_STUB(loom_cuda_nvfp4_gemv_f32out, void*, const void*, const void*, const void*, float, int32_t, int32_t, int32_t, float*, void*)
int32_t loom_cuda_has_sm120_mxfp8(void) {
  return 0;
}
LOOM_STUB(loom_cuda_quantize_bf16_to_mxfp8, void*, const void*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_cuda_sigmoid_gate_mul_mxfp8, void*, const void*, const void*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_cuda_gemm_mxfp8_decode_bf16, void*, const void*, const void*, const void*, const float*, const void*, int32_t, int32_t, int32_t, float, float, void*)
LOOM_STUB(loom_cuda_gemm_mxfp8_decode_dual_bf16, void*, const void*, const void*, const void*, const float*, int32_t, void*, const void*, const float*, int32_t, void*, int32_t, int32_t)

int32_t loom_device_backend_kind(void) { return LOOM_DEVICE_BACKEND_CPU_STUB; }
int32_t loom_device_is_unified_memory(void) { return 0; }
int32_t loom_device_nvfp4_scales_are_linear(void) { return 0; }

int32_t loom_device_query_caps(LoomBackendCaps* out_caps) {
  if (!out_caps) return -1;
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->backend_kind = LOOM_DEVICE_BACKEND_CPU_STUB;
  out_caps->abi_version = LOOM_KERNEL_ABI_VERSION;
  std::snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "CPU-Stub");
  return 0;
}

LOOM_STUB(loom_dev_rmsnorm_plus1_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_rmsnorm_gated_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, float, int32_t, void*)
LOOM_STUB(loom_dev_hc_up_mix_bf16, void*, const void*, const void*, int32_t, const void*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_hc_inject_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_shared_swiglu_mxfp8, void*, const void*, int32_t, int32_t, void*, void*, void*)
LOOM_STUB(loom_dev_hc_inject_shared_strided_bf16, void*, const void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_causal_conv1d_bf16, void*, const void*, const void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_gated_delta_rule_bf16, void*, const void*, const void*, const void*, const void*, const void*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gated_delta_rule_out_bf16, void*, const void*, const void*, const void*, const void*, const void*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_split_q_gate_bf16, void*, const void*, int32_t, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_dev_rope_neox_partial_bf16, void*, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, float)
LOOM_STUB(loom_dev_gqa_attn_bf16, void*, const void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_indexer_score_topk, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t*)
LOOM_STUB(loom_dev_qsa_indexer_score_topk_global, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t*, int32_t*)
LOOM_STUB(loom_dev_qsa_indexer_gemm_topk_global, void*, const float*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t*, int32_t*)
LOOM_STUB(loom_dev_qsa_indexer_relu_sum_global, void*, const float*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t*)
LOOM_STUB(loom_dev_qsa_indexer_radix_select_global, void*, const uint32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t*)
LOOM_STUB(loom_dev_gqa_attn_staged_l2, void*, const void*, const void*, const void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, void*, void*, void*, void*, uint32_t*, int32_t, int32_t*, int32_t, uint32_t*, int32_t*, uint32_t, void*)
LOOM_STUB(loom_dev_moe_router_softmax_topk, void*, const float*, int32_t, int32_t, int32_t, bool, int32_t*, float*)
LOOM_STUB(loom_dev_ple_dequant_fp8_bf16, void*, const void*, float, int64_t, void*)
LOOM_STUB(loom_dev_ple_gate_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_shared_gate_add_bf16, void*, const void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_nvfp4_moe_topk_bf16, void*, const void*, const LoomNvfp4ExpertPtrs*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_nvfp4_moe_topk_split_bf16, void*, const void*, const LoomNvfp4ExpertPtrs*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_fp8_moe_topk_bf16, void*, const void*, const LoomFp8ExpertPtrs*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_fp8_moe_topk_split_bf16, void*, const void*, const LoomFp8ExpertPtrs*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_bf16_moe_topk_bf16, void*, const void*, const void*, const void*, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_nvfp4_linear_bf16, void*, const void*, const void*, const void*, float, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_nvfp4_linear_f32out, void*, const void*, const void*, const void*, float, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_dev_fp8_g32_linear_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_fp8_g32_linear_f32out, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_dev_hc_up_mix_fp8_bf16, void*, const void*, const void*, int32_t, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_dflash_grouped_conv_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_gqa_attn_dflash_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_dflash_ring_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_dflash_ring_ex_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_clamp_bf16, void*, void*, int64_t, float, float)
LOOM_STUB(loom_dev_topk_f32, void*, const float*, int32_t, int32_t, int32_t, int32_t*, float*)
LOOM_STUB(loom_dev_scatter_rows_bf16, void*, const void*, int32_t, int32_t, void*, int32_t, const int32_t*, int32_t, int32_t)
LOOM_STUB(loom_dev_scatter_rows_ring_bf16, void*, const void*, int32_t, int32_t, void*, int32_t, const int32_t*, int32_t, int32_t, int32_t)
LOOM_STUB(loom_dev_split_gdn_in_bf16, void*, const void*, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*)
LOOM_STUB(loom_dev_split_qsa_in_bf16, void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*, void*)
LOOM_STUB(loom_dev_shared_swiglu_split_bf16, void*, const void*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_dev_hc_inject_strided_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_quantize_scatter_kv_fp8, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*, void*, void*, void*)
LOOM_STUB(loom_dev_gqa_attn_fp8, void*, const void*, const void*, const void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_compress_groups_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_compress_tail_groups_bf16, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_compress_groups_ring_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, float, int32_t, void*)
LOOM_STUB(loom_dev_qsa_compress_tail_groups_ring_bf16, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, int32_t, float, int32_t, void*)

LOOM_STUB(loom_dsv41_act_quant_mxfp8, void*, const void*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_dsv41_act_quant_inplace_bf16, void*, void*, int32_t, int32_t, int32_t)
LOOM_STUB(loom_dsv41_fp8_b32_gemm_bf16, void*, const void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dsv41_wo_a_grouped_mxfp8_bf16, void*, const void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_mxfp4_moe_assigns_bf16_ex, void*, const void*, const void*, const LoomMxfp4ExpertPtrs*, int32_t, const int32_t*, const int32_t*, const int32_t*, const float*, int32_t, int32_t, int32_t, float, uint32_t, void*, void*, void*, void*)
LOOM_STUB(loom_dsv41_mxfp4_moe_assigns_bf16, void*, const void*, const void*, const LoomMxfp4ExpertPtrs*, int32_t, const int32_t*, const int32_t*, const int32_t*, const float*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*)
LOOM_STUB(loom_dsv41_reduce_moe_slots_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_reduce_moe_hc_post_bf16, void*, const void*, const void*, const void*, const float*, const float*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_clamped_swiglu_bf16, void*, const void*, const void*, int64_t, float, void*)
LOOM_STUB(loom_dsv41_hc_mixes, void*, const void*, const float*, const float*, const float*, int32_t, int32_t, int32_t, float, int32_t, float, float*, float*, float*, float*)
LOOM_STUB(loom_dsv41_hc_pre_bf16, void*, const void*, const float*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_hc_pre_rmsnorm_bf16, void*, const void*, const float*, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*)
LOOM_STUB(loom_dsv41_hc_post_bf16, void*, const void*, const void*, const float*, const float*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_hc_mean_bf16, void*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_rope_tail_complex_bf16, void*, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, const float*, const float*, int32_t)
LOOM_STUB(loom_dsv41_gate_sqrtsoftplus_topk, void*, const float*, const float*, int32_t, int32_t, int32_t, float, float, int32_t*, float*)
LOOM_STUB(loom_dsv41_engram_dequant_mxfp8_bf16, void*, const void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_engram_gate_add_bf16, void*, void*, const void*, const float*, int32_t, int32_t, int32_t, float)
LOOM_STUB(loom_dsv41_compressor_ratio2_pool, void*, const float*, const float*, float*, float*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_indexer_score_topk, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*)
LOOM_STUB(loom_dsv41_sparse_attn_bf16, void*, const void*, const void*, int32_t, const void*, const void*, const float*, const int32_t*, int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dsv41_dspark_markov_step, void*, float*, const void*, const void*, const int32_t*, int32_t, int32_t, void*, int32_t*)
LOOM_STUB(loom_dsv41_build_win_idxs_devpos, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t*)
LOOM_STUB(loom_dsv41_compressor_ratio2_pool_devpos, void*, const float*, const float*, float*, float*, const int32_t*, int32_t, int32_t, int32_t, void*, int32_t*)
LOOM_STUB(loom_dsv41_dspark_confidence_probs, void*, const void*, const void*, const float*, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_dsv41_quant_pack_mxfp8_kv, void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_quant_pack_nvfp4_kv, void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_quant_pack_nvfp4_kv_devpos, void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_quant_pack_mxfp4_kv, void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_quant_pack_mxfp4_kv_devpos, void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_write_ring_kv_bytes_devpos, void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dsv41_commit_verify_kv_batch, void*, const void* const*, void* const*, int32_t, int32_t, int32_t, int32_t, int32_t, const void* const*, void* const*, int32_t, int32_t)
LOOM_STUB(loom_dsv41_indexer_score_topk_mxfp4, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*)
LOOM_STUB(loom_dsv41_indexer_score_topk_mxfp4_devpos, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*)
LOOM_STUB(loom_dsv41_sparse_attn_packed, void*, const void*, const void*, int32_t, const void*, const void*, const float*, const int32_t*, int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dsv41_publish_pkt_and_signal, void*, const void*, void*, size_t, uint32_t*)
int32_t loom_dev_wait_mapped_signal(void*, const uint32_t*, uint32_t, uint32_t) { return 0; }

LOOM_STUB(loom_dev_causal_conv1d_batched_bf16, void*, const void*, const void*, void*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_gated_delta_rule_batched_bf16, void*, const void*, const void*, const void*, const void*, const void*, float*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_paged_fp8, void*, const void*, const void*, const void*, const void*, const void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_paged_bf16, void*, const void*, const void*, const void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_compress_groups_paged_bf16, void*, const void*, const void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, float, void*)
LOOM_STUB(loom_dev_qsa_indexer_score_topk_paged, void*, const void*, const void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t*, int32_t*)
LOOM_STUB(loom_dev_rmsnorm_plus1_mxfp8_bf16, void*, const void*, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*)
LOOM_STUB(loom_dev_rmsnorm_gated_mxfp8_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, float, int32_t, void*, void*)
LOOM_STUB(loom_dev_fp8_moe_topk_devptrs_bf16, void*, const void*, const LoomFp8ExpertPtrs*, int32_t, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t*, void*)
LOOM_STUB(loom_dev_nvfp4_moe_topk_devptrs_bf16, void*, const void*, const LoomNvfp4ExpertPtrs*, int32_t, int32_t, float, const int32_t*, const float*, int32_t, int32_t, int32_t, int32_t, uint32_t*, void*)

LOOM_STUB(loom_dev_quantize_scatter_kv_fp8_shuttle, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, const LoomKvShuttleView*)
LOOM_STUB(loom_dev_scatter_kv_bf16_shuttle, void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, const LoomKvShuttleView*)
LOOM_STUB(loom_dev_gqa_attn_paged_fp8_shuttle, void*, const void*, const LoomKvShuttleView*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_paged_bf16_shuttle, void*, const void*, const LoomKvShuttleView*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*)
LOOM_STUB(loom_dev_gqa_attn_paged_splitk_shuttle, void*, const void*, const LoomKvShuttleView*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t, float*, void*)
LOOM_STUB(loom_dev_gqa_attn_paged_mixed_splitk_shuttle, void*, const void*, const LoomKvShuttleView*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t, float*, void*)
LOOM_STUB(loom_dev_gqa_attn_dflash_ring_tc_splitk_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, float*, void*)
LOOM_STUB(loom_dev_copy_kv_page_shuttle, void*, const LoomKvShuttleView*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t)
LOOM_STUB(loom_dev_gather_kv_pages_to_contiguous_shuttle, void*, const LoomKvShuttleView*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*, void*, void*)

LOOM_STUB(loom_cuda_gemm_mxfp8_decode_grid_splitk16_partial, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_cuda_gemm_bf16_grid_splitk16_partial, void*, const void*, const void*, int32_t, int32_t, int32_t, float*)
LOOM_STUB(loom_dev_hc_up_mix_bf16_splitk16, void*, const void*, const float*, int32_t, const void*, int32_t, int32_t, int32_t, int32_t, void*, void*, void*)
LOOM_STUB(loom_dev_hc_up_mix_fp8_splitk16_bf16, void*, const void*, const float*, const float*, int32_t, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16, void*, const void*, const float*, const float*, int32_t, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*, void*, void*)
LOOM_STUB(loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16, void*, const void*, const void*, int32_t, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*)
LOOM_STUB(loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, void*, const void*, const void*, const void*, const void*, int32_t, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*)
LOOM_STUB(loom_dev_swiglu_split_mxfp8, void*, const void*, int32_t, int32_t, void*, void*)
LOOM_STUB(loom_dev_swiglu_split_bf16, void*, const void*, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_dflash_grouped_conv_add_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_dev_qsa_qkv_prep_bf16, void*, const void*, const void*, const void*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void*, void*, void*, void*, void*, void*)
LOOM_STUB(loom_dev_dflash_qkvg_prep_ring_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void*, void*, void*, void*)
LOOM_STUB(loom_dev_dflash_qkv_prep_ring_bf16, void*, const void*, const void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void*, void*, void*)
LOOM_STUB(loom_dev_split_gdn_conv1d_k4_bf16, void*, const void*, const void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*, void*)
LOOM_STUB(loom_dev_split_gdn_conv1d_k4_pooled_bf16, void*, const void*, const void*, void*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*, void*)
LOOM_STUB(loom_cuda_qwen4_multilayer_gdn_rollback_bf16, void*, const LoomQwen4GdnRollbackLayerDesc*, int32_t, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float)
LOOM_STUB(loom_cuda_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16, void*, const void*, const float*, const float*, int32_t, const void*, const void*, int32_t, int32_t, int32_t, int32_t, void*, void*, void*, void*, void*)
LOOM_STUB(loom_cuda_nvfp4_moe_router_topk_bf16, void*, const void*, const float*, const LoomNvfp4ExpertPtrs*, int32_t, int32_t, int32_t*, float*, int32_t, int32_t, int32_t, int32_t, void*, const float**)
LOOM_STUB(loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, void*, const float*, const int32_t*, int32_t, const void*, const void*, const void*, int32_t, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*)
LOOM_STUB(loom_dev_spec_greedy_accept, void*, const int32_t*, const int32_t*, int32_t, int32_t, LoomSpecPipeState*)
LOOM_STUB(loom_metal_gate_begin, void*, int32_t*, uint32_t*, uint32_t)
LOOM_STUB(loom_metal_gate_release, void*, int32_t)
LOOM_STUB(loom_metal_gate_settle, void*)
int32_t loom_dev_concurrent_begin(void*) { return 0; }
int32_t loom_dev_concurrent_barrier(void*) { return 0; }
int32_t loom_dev_concurrent_end(void*) { return 0; }

}  // extern "C"

#undef LOOM_STUB
