#ifndef LOOM_RUNTIME_H
#define LOOM_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LOOM_DEVICE_API
  #define LOOM_DEVICE_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * Loom Kernel Layer 1: Backend-Agnostic Pure-C11 Device Runtime ABI
 *
 * Strict compile firewall: ZERO CUDA, CUTLASS, Metal, ROCm, or ObjC headers.
 * Implemented identically across CUDA SM120, Apple Metal 4, and CPU-only Stub.
 * ============================================================================ */

#define LOOM_KERNEL_ABI_VERSION 2u

enum LoomDeviceBackendKind {
  LOOM_DEVICE_BACKEND_CPU_STUB = 0,
  LOOM_DEVICE_BACKEND_CUDA = 1,
  LOOM_DEVICE_BACKEND_METAL = 2,
  LOOM_DEVICE_BACKEND_ROCM = 3,
  LOOM_DEVICE_BACKEND_VULKAN = 4
};

enum LoomBackendCapBits {
  LOOM_CAP_UNIFIED_MEMORY      = (1u << 0),
  LOOM_CAP_CUDA_GRAPH          = (1u << 1),
  LOOM_CAP_CUTLASS_NVFP4       = (1u << 2),
  LOOM_CAP_SM120_MXFP8_TC      = (1u << 3),
  LOOM_CAP_SM120_MXFP4_TC      = (1u << 4),
  LOOM_CAP_FP8_KV_TC           = (1u << 5),
  LOOM_CAP_METAL4              = (1u << 6),
  LOOM_CAP_LINEAR_NVFP4_SCALES = (1u << 7)
};

typedef struct LoomBackendCaps {
  int32_t backend_kind;
  uint32_t abi_version;
  uint64_t cap_flags;
  int32_t sm_major;
  int32_t sm_minor;
  char backend_name[64];
} LoomBackendCaps;

typedef struct LoomCudaDeviceInfo {
  int32_t device_id;
  int32_t sm_major;
  int32_t sm_minor;
  uint64_t total_vram_bytes;
  bool can_use_stream_mem_ops;
  char name[128];
} LoomCudaDeviceInfo;

/* Engine-pushed kernel feature/ablation switches (avoids scattered getenv in kernels). */
typedef struct LoomKernelConfig {
  uint32_t struct_size;       /* Must equal sizeof(LoomKernelConfig) */
  int32_t dsv41_strict_tc;    /* 0=scalar, 1=TC+DoubleSingle, 2=TC+FP64 */
  bool bf16_tc_decode;
  bool bf16_tc_gsk;
  bool bf16_tc_lmhead;
  bool ihc_split;
  bool qwen4_fp8_moe_tc;
  bool qwen4_moe_w4a4;
  bool sm120_fp4_tc_decode;
  bool sm120_fp8_prefill_tc;
  bool sm120_mxfp8_decode;
  uint8_t reserved_pad[3];
} LoomKernelConfig;

/* Push kernel runtime configuration once at engine init (passing NULL resets to defaults).
 * Returns 0 on success, or -1 if cfg->struct_size does not match sizeof(LoomKernelConfig). */
LOOM_DEVICE_API int32_t loom_device_set_kernel_config(const LoomKernelConfig* cfg);

/* Query active accelerator backend kind (LoomDeviceBackendKind). */
LOOM_DEVICE_API int32_t loom_device_backend_kind(void);

/* Returns 1 on Unified Memory Architectures (e.g. Apple Silicon UMA), 0 on discrete GPUs. */
LOOM_DEVICE_API int32_t loom_device_is_unified_memory(void);

/* Returns 1 when NVFP4 scale tensors stay linear row-major [N, K/16], 0 when CUTLASS-swizzled. */
LOOM_DEVICE_API int32_t loom_device_nvfp4_scales_are_linear(void);

/* Query full structured backend capabilities (ISA flags, graph support, UMA, ABI version). */
LOOM_DEVICE_API int32_t loom_device_query_caps(LoomBackendCaps* out_caps);

/* Device probe, selection & runtime lifecycle (memory, streams, events, graph capture/replay). */
LOOM_DEVICE_API int32_t loom_cuda_set_device(int32_t device_id);
LOOM_DEVICE_API int32_t loom_cuda_get_device(int32_t* out_device_id);
LOOM_DEVICE_API int32_t loom_cuda_probe_device(int32_t device_id, LoomCudaDeviceInfo* out_info);
/* Release backend-internal global scratch pools (safe to re-allocate on next engine init). */
LOOM_DEVICE_API int32_t loom_cuda_release_scratch(void);
LOOM_DEVICE_API int32_t loom_cuda_host_register(void* ptr, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_host_unregister(void* ptr);
/* Resolve GPU-accessible device pointer for a host-registered/mapped pinned buffer. */
LOOM_DEVICE_API int32_t loom_cuda_host_get_device_ptr(const void* host_ptr, void** out_dev_ptr);
LOOM_DEVICE_API int32_t loom_cuda_host_alloc(void** out_ptr, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_host_alloc_mapped(void** out_host_ptr, void** out_dev_ptr, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_host_free(void* ptr);
LOOM_DEVICE_API int32_t loom_cuda_mem_get_info(uint64_t* out_free_bytes, uint64_t* out_total_bytes);
LOOM_DEVICE_API int32_t loom_cuda_malloc(void** out_ptr, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_free(void* ptr);
LOOM_DEVICE_API int32_t loom_cuda_memset(void* stream, void* ptr, int32_t value, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_memcpy_h2d(void* stream, void* dst, const void* src, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_memcpy_d2h(void* stream, void* dst, const void* src, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_memcpy_d2d(void* stream, void* dst, const void* src, size_t bytes);
LOOM_DEVICE_API int32_t loom_cuda_device_sync(void);
LOOM_DEVICE_API int32_t loom_cuda_stream_create(void** out_stream);
LOOM_DEVICE_API int32_t loom_cuda_stream_destroy(void* stream);
LOOM_DEVICE_API int32_t loom_cuda_stream_sync(void* stream);
/* Non-blocking stream query (returns 0 if idle, 1 if busy, <0 on error). */
LOOM_DEVICE_API int32_t loom_cuda_stream_query(void* stream);
LOOM_DEVICE_API int32_t loom_cuda_event_create(void** out_event);
LOOM_DEVICE_API int32_t loom_cuda_event_destroy(void* event);
LOOM_DEVICE_API int32_t loom_cuda_event_record(void* event, void* stream);
LOOM_DEVICE_API int32_t loom_cuda_stream_wait_event(void* stream, void* event);
LOOM_DEVICE_API int32_t loom_cuda_event_sync(void* event);
/* Non-blocking event query (returns 0 if complete, 1 if busy, <0 on error). */
LOOM_DEVICE_API int32_t loom_cuda_event_query(void* event);

/* Pure-C Graph capture & replay lifecycle. */
LOOM_DEVICE_API int32_t loom_cuda_graph_begin_capture(void* stream);
LOOM_DEVICE_API int32_t loom_cuda_graph_end_capture(void* stream, void** out_graph_exec);
LOOM_DEVICE_API int32_t loom_cuda_graph_launch(void* graph_exec, void* stream);
LOOM_DEVICE_API int32_t loom_cuda_graph_destroy(void* graph_exec);

/* Concurrent compute dispatch scope & barrier (active on Metal 4; no-op on CUDA/CPU). */
LOOM_DEVICE_API int32_t loom_dev_concurrent_begin(void* stream);
LOOM_DEVICE_API int32_t loom_dev_concurrent_barrier(void* stream);
LOOM_DEVICE_API int32_t loom_dev_concurrent_end(void* stream);

/* Host spin-wait until mapped GPU signal flag reaches target_seq.
 * Falls back to loom_cuda_stream_sync(stream) when timeout_ms elapses (or on backends
 * without mapped-signal spin-wait), returning 0 once synced or <0 on stream error. */
LOOM_DEVICE_API int32_t loom_dev_wait_mapped_signal(
    void* stream, const uint32_t* mapped_flag_host, uint32_t target_seq, uint32_t timeout_ms);

/* Device-side packet publish into mapped host memory + atomic release signal (0=OK, <0=unsupported/error). */
LOOM_DEVICE_API int32_t loom_dev_publish_pkt_and_signal(
    void* stream, const void* src_dev, void* dst_mapped_dev, size_t bytes, uint32_t* flag_mapped_dev);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_RUNTIME_H */
