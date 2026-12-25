#include "../common/cuda_utils.cuh"
#include <chrono>
#include <cstdio>

using namespace loom_kernel_cuda;

namespace {

inline void log_cuda_failure(const char* op, cudaError_t err) {
  std::fprintf(stderr, "[Loom][CUDA] %s failed: %d (%s)\n", op, static_cast<int>(err), cudaGetErrorString(err));
}


/* ============================================================================
 * 7. M3 Helper Kernels: Strided Copy, Row Gather, Grouped NVFP4 Quantize,
 *    Weighted Scatter-Add, HiSparse KV Scatter, Sparse MLA, Compressed Indexer
 * ============================================================================ */
__global__ void copy_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int32_t src_stride,
    int32_t src_col_offset,
    __nv_bfloat16* __restrict__ dst,
    int32_t dst_stride,
    int32_t dst_col_offset,
    int32_t rows,
    int32_t cols) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (idx >= total) return;
  const int32_t r = static_cast<int32_t>(idx / cols);
  const int32_t c = static_cast<int32_t>(idx % cols);
  dst[static_cast<size_t>(r) * dst_stride + dst_col_offset + c] =
      src[static_cast<size_t>(r) * src_stride + src_col_offset + c];
}


__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    int32_t num_out_rows,
    int32_t dim,
    __nv_bfloat16* __restrict__ dst) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_out_rows) * dim;
  if (idx >= total) return;
  const int32_t r = static_cast<int32_t>(idx / dim);
  const int32_t d = static_cast<int32_t>(idx % dim);
  const int32_t src_r = row_indices[r];
  dst[idx] = (src_r >= 0) ? src[static_cast<size_t>(src_r) * dim + d] : __float2bfloat16_rn(0.0f);
}

}  // namespace

extern "C" {

int32_t loom_device_backend_kind(void) { return LOOM_DEVICE_BACKEND_CUDA; }
int32_t loom_device_is_unified_memory(void) { return 0; }
int32_t loom_device_nvfp4_scales_are_linear(void) { return 1; }

int32_t loom_cuda_set_device(int32_t device_id) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0) {
    clear_cuda_err();
    return -1;
  }
  if (device_id < 0 || device_id >= count) {
    return -1;
  }
  err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}

int32_t loom_cuda_get_device(int32_t* out_device_id) {
  if (!out_device_id) return -1;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    clear_cuda_err();
    *out_device_id = 0;
    return -static_cast<int32_t>(err);
  }
  *out_device_id = static_cast<int32_t>(dev);
  return 0;
}

int32_t loom_cuda_release_scratch(void) {
  (void)loom_cuda_device_sync();
  (void)loom_internal_release_qwen4_scratch();
  loom_kernel_cuda::release_bf16_gemm_scratch();
  loom_kernel_cuda::release_fp8_prefill_cublaslt_scratch();
  loom_kernel_cuda::release_mxfp8_decode_gemm_scratch();
  loom_kernel_cuda::release_cutlass_nvfp4_scratch();
  loom_kernel_cuda::release_nvfp4_decode_moe_scratch();
  loom_kernel_cuda::release_router_combine_scratch();
  loom_kernel_cuda::release_lowbit_kv_scratch();
  loom_kernel_cuda::release_dsv41_quant_scratch();
  loom_kernel_cuda::release_int4_g128_moe_scratch();
  clear_cuda_err();
  return 0;
}

int32_t loom_device_query_caps(LoomBackendCaps* out_caps) {
  if (!out_caps) return -1;
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->backend_kind = LOOM_DEVICE_BACKEND_CUDA;
  out_caps->abi_version = LOOM_KERNEL_ABI_VERSION;
  int32_t dev_id = 0;
  (void)loom_cuda_get_device(&dev_id);
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(dev_id, &info) == 0) {
    out_caps->sm_major = info.sm_major;
    out_caps->sm_minor = info.sm_minor;
  }
  uint64_t flags = static_cast<uint64_t>(LOOM_CAP_CUDA_GRAPH) |
                   static_cast<uint64_t>(LOOM_CAP_LINEAR_NVFP4_SCALES);
#if defined(LOOM_HAS_CUTLASS_SM120)
  flags |= static_cast<uint64_t>(LOOM_CAP_CUTLASS_NVFP4);
#endif
  if (out_caps->sm_major >= 12) {
    flags |= static_cast<uint64_t>(LOOM_CAP_SM120_MXFP8_TC) |
             static_cast<uint64_t>(LOOM_CAP_SM120_MXFP4_TC) |
             static_cast<uint64_t>(LOOM_CAP_FP8_KV_TC);
  }
  out_caps->cap_flags = flags;
  std::snprintf(out_caps->backend_name, sizeof(out_caps->backend_name),
                "CUDA SM%d.%d", out_caps->sm_major, out_caps->sm_minor);
  return 0;
}

int32_t loom_cuda_host_alloc(void** out_ptr, size_t bytes) {
  if (!out_ptr) return -1;
  *out_ptr = nullptr;
  if (bytes == 0) return 0;
  cudaError_t err = cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_host_alloc_mapped(void** out_host_ptr, void** out_dev_ptr, size_t bytes) {
  if (!out_host_ptr || !out_dev_ptr) return -1;
  *out_host_ptr = nullptr;
  *out_dev_ptr = nullptr;
  if (bytes == 0) return 0;
  cudaError_t err = cudaHostAlloc(out_host_ptr, bytes, cudaHostAllocMapped);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  err = cudaHostGetDevicePointer(out_dev_ptr, *out_host_ptr, 0);
  if (err != cudaSuccess) {
    clear_cuda_err();
    cudaFreeHost(*out_host_ptr);
    *out_host_ptr = nullptr;
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_host_free(void* ptr) {
  if (!ptr) return 0;
  cudaError_t err = cudaFreeHost(ptr);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_mem_get_info(uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
  if (!out_free_bytes || !out_total_bytes) return -1;
  size_t free_b = 0, total_b = 0;
  cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  *out_free_bytes = static_cast<uint64_t>(free_b);
  *out_total_bytes = static_cast<uint64_t>(total_b);
  return 0;
}


int32_t loom_cuda_malloc(void** out_ptr, size_t bytes) {
  if (!out_ptr) return -1;
  *out_ptr = nullptr;
  if (bytes == 0) return 0;
  cudaError_t err = cudaMalloc(out_ptr, bytes);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_free(void* ptr) {
  if (!ptr) return 0;
  cudaError_t err = cudaFree(ptr);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_memset(void* stream, void* ptr, int32_t value, size_t bytes) {
  if (!ptr || bytes == 0) return 0;
  cudaError_t err = cudaMemsetAsync(ptr, value, bytes, static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_memcpy_h2d(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  if (!dst || !src) return -1;
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_memcpy_d2h(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  if (!dst || !src) return -1;
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_memcpy_d2d(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  if (!dst || !src) return -1;
  cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_device_sync(void) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_stream_create(void** out_stream) {
  if (!out_stream) return -1;
  *out_stream = nullptr;
  cudaStream_t s = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  *out_stream = static_cast<void*>(s);
  return 0;
}


int32_t loom_cuda_stream_destroy(void* stream) {
  if (!stream) return 0;
  cudaError_t err = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_stream_sync(void* stream) {
  cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    log_cuda_failure("stream_sync", err);
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_stream_query(void* stream) {
  cudaError_t err = cudaStreamQuery(static_cast<cudaStream_t>(stream));
  if (err == cudaSuccess) return 0;
  if (err == cudaErrorNotReady) return 1;
  clear_cuda_err();
  return -static_cast<int32_t>(err);
}

int32_t loom_dev_wait_mapped_signal(void* stream, const uint32_t* host_flag,
                                    uint32_t target_seq, uint32_t timeout_ms) {
  if (!host_flag) return loom_cuda_stream_sync(stream);
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  const cudaError_t qerr = cudaStreamQuery(cu);
  if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
    log_cuda_failure("wait_mapped_signal(query)", qerr);
    clear_cuda_err();
    return -static_cast<int32_t>(qerr);
  }
  uint32_t spins = 0u;
  const auto t0 = std::chrono::steady_clock::now();
  while (static_cast<int32_t>(__atomic_load_n(host_flag, __ATOMIC_ACQUIRE) - target_seq) < 0) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
    if ((++spins & 4095u) == 0u) {
      const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0).count();
      if (elapsed_ms >= static_cast<int64_t>(timeout_ms > 0u ? timeout_ms : 2000u)) {
        return loom_cuda_stream_sync(stream);
      }
    }
  }
  return 0;
}


int32_t loom_cuda_event_create(void** out_event) {
  if (!out_event) return -1;
  *out_event = nullptr;
  cudaEvent_t e = nullptr;
  cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  *out_event = static_cast<void*>(e);
  return 0;
}


int32_t loom_cuda_event_destroy(void* event) {
  if (!event) return 0;
  cudaError_t err = cudaEventDestroy(static_cast<cudaEvent_t>(event));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_event_record(void* event, void* stream) {
  if (!event) return -1;
  cudaError_t err = cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_stream_wait_event(void* stream, void* event) {
  if (!event) return -1;
  cudaError_t err = cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_event_sync(void* event) {
  if (!event) return -1;
  cudaError_t err = cudaEventSynchronize(static_cast<cudaEvent_t>(event));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}

int32_t loom_cuda_event_query(void* event) {
  if (!event) return -1;
  cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(event));
  if (err == cudaSuccess) return 0;
  if (err == cudaErrorNotReady) return 1;
  clear_cuda_err();
  return -static_cast<int32_t>(err);
}


int32_t loom_cuda_graph_begin_capture(void* stream) {
  if (!stream) return -1;
  cudaError_t err = cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal);
  if (err != cudaSuccess) {
    log_cuda_failure("graph_begin_capture", err);
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_graph_end_capture(void* stream, void** out_graph_exec) {
  if (out_graph_exec) *out_graph_exec = nullptr;
  if (!stream) return -1;
  cudaGraph_t graph = nullptr;
  cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
  if (err != cudaSuccess) {
    log_cuda_failure("graph_end_capture", err);
    clear_cuda_err();
    if (graph) cudaGraphDestroy(graph);
    return -static_cast<int32_t>(err);
  }
  if (!out_graph_exec) {
    if (graph) cudaGraphDestroy(graph);
    return -1;
  }
  cudaGraphExec_t exec = nullptr;
  err = cudaGraphInstantiate(&exec, graph, 0ULL);
  (void)cudaGraphDestroy(graph);
  if (err != cudaSuccess) {
    log_cuda_failure("graph_instantiate", err);
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  *out_graph_exec = static_cast<void*>(exec);
  return 0;
}


int32_t loom_cuda_graph_launch(void* graph_exec, void* stream) {
  if (!graph_exec) return -1;
  cudaError_t err = cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_exec), static_cast<cudaStream_t>(stream));
  if (err != cudaSuccess) {
    log_cuda_failure("graph_launch", err);
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_graph_destroy(void* graph_exec) {
  if (!graph_exec) return 0;
  cudaError_t err = cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec));
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_copy_strided_bf16(
    void* stream,
    const void* src_bf16,
    int32_t src_stride,
    int32_t src_col_offset,
    void* dst_bf16,
    int32_t dst_stride,
    int32_t dst_col_offset,
    int32_t rows,
    int32_t cols) {
  if (rows < 0 || cols < 0 || src_stride < src_col_offset + cols || dst_stride < dst_col_offset + cols) {
    return -1;
  }
  if (rows == 0 || cols == 0) return 0;
  if (!src_bf16 || !dst_bf16) return -1;
  const size_t total = static_cast<size_t>(rows) * cols;
  const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
  copy_strided_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), src_stride, src_col_offset,
      static_cast<__nv_bfloat16*>(dst_bf16), dst_stride, dst_col_offset, rows, cols);
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_gather_rows_bf16(
    void* stream,
    const void* src_bf16,
    const int32_t* row_indices_dev,
    int32_t num_out_rows,
    int32_t dim,
    void* dst_bf16) {
  if (num_out_rows < 0 || dim <= 0) return -1;
  if (num_out_rows == 0) return 0;
  if (!src_bf16 || !row_indices_dev || !dst_bf16) return -1;
  const size_t total = static_cast<size_t>(num_out_rows) * dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
  gather_rows_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), row_indices_dev, num_out_rows, dim,
      static_cast<__nv_bfloat16*>(dst_bf16));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // extern "C"
