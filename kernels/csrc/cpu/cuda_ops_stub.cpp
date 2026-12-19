#include "loom_device_ops.h"
#include "loom_ext_dsv41.h"
#include "loom_ext_hy4.h"
#include "loom_ext_qwen4.h"
#include "loom_ext_muse.h"

#include <cstdio>
#include <cstring>

#define LOOM_STUB(fn, ...) int32_t fn(__VA_ARGS__) { return -1; }

extern "C" {

/* Layer 1: Device runtime & capability stubs */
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

int32_t loom_cuda_set_device(int32_t device_id) {
  return (device_id == 0) ? 0 : -1;
}
int32_t loom_cuda_get_device(int32_t* out_device_id) {
  if (!out_device_id) return -1;
  *out_device_id = 0;
  return 0;
}
int32_t loom_cuda_release_scratch(void) { return 0; }

int32_t loom_cuda_probe_device(int32_t device_id, LoomCudaDeviceInfo* out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->device_id = device_id;
  std::snprintf(out_info->name, sizeof(out_info->name), "CPU-Stub (No Accelerator Backend)");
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

int32_t loom_dev_concurrent_begin(void*) { return 0; }
int32_t loom_dev_concurrent_barrier(void*) { return 0; }
int32_t loom_dev_concurrent_end(void*) { return 0; }
int32_t loom_dev_wait_mapped_signal(void*, const uint32_t*, uint32_t, uint32_t) { return 0; }
int32_t loom_dev_publish_pkt_and_signal(void*, const void*, void*, size_t, uint32_t*) { return -1; }

/* Layer 2: Backend-neutral core compute primitives */
size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim) {
  if (rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) return 0;
  const size_t m_tiles = (static_cast<size_t>(rows) + 127ULL) / 128ULL;
  const size_t k_tiles = (static_cast<size_t>(k_dim / 16) + 3ULL) / 4ULL;
  return m_tiles * k_tiles * 512ULL;
}
int32_t loom_cuda_has_sm120_mxfp8(void) { return 0; }

LOOM_STUB(loom_cuda_swizzle_e4m3_scales, void*, const void*, void*, int32_t, int32_t)
LOOM_STUB(loom_cuda_swizzle_e4m3_scales_grouped, void*, const void*, void*, const int32_t*, int32_t, int32_t)
LOOM_STUB(loom_cuda_swizzle_e4m3_scales_inplace_batch, void*, void* const*, int32_t, int32_t, int32_t)
LOOM_STUB(loom_cuda_gemm_bf16, void*, const void*, const void*, const void*, int32_t, int32_t, int32_t, float, float, void*)
LOOM_STUB(loom_cuda_gemm_bf16_f32out, void*, const void*, const void*, int32_t, int32_t, int32_t, float, float, float*)
LOOM_STUB(loom_cuda_rmsnorm_bf16, void*, const void*, const void*, int32_t, int32_t, float, void*)
LOOM_STUB(loom_cuda_sigmoid_gate_mul_bf16, void*, void*, const void*, int64_t)
LOOM_STUB(loom_cuda_swiglu_bf16, void*, const void*, const void*, int64_t, float, void*)
LOOM_STUB(loom_cuda_embed_lookup_ihc, void*, const void*, const int32_t*, int32_t, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_broadcast_rows_ihc, void*, const void*, int32_t, int32_t, int32_t, void*)
LOOM_STUB(loom_cuda_add_bf16, void*, const void*, const void*, int64_t, void*)
LOOM_STUB(loom_cuda_argmax_f32, void*, const float*, int32_t, int32_t, int32_t*)
LOOM_STUB(loom_cuda_argmax_prob_f32, void*, const float*, int32_t, int32_t, int32_t*, float*)
LOOM_STUB(loom_cuda_copy_strided_bf16, void*, const void*, int32_t, int32_t, void*, int32_t, int32_t, int32_t, int32_t)
LOOM_STUB(loom_dev_topk_f32, void*, const float*, int32_t, int32_t, int32_t, int32_t*, float*)
LOOM_STUB(loom_dev_scatter_rows_bf16, void*, const void*, int32_t, int32_t, void*, int32_t, const int32_t*, int32_t, int32_t)
LOOM_STUB(loom_dev_copy_kv_page_shuttle, void*, const LoomKvShuttleView*, void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t)

/* Optional model extension tables (unsupported on CPU-only stub). */
const LoomExtHy4Ops* loom_dev_get_ext_hy4(void) { return nullptr; }
const LoomExtDsv41Ops* loom_dev_get_ext_dsv41(void) { return nullptr; }
const LoomExtQwen4Ops* loom_dev_get_ext_qwen4(void) { return nullptr; }
const LoomExtMuseOps* loom_dev_get_ext_muse(void) { return nullptr; }

}  // extern "C"

#undef LOOM_STUB
