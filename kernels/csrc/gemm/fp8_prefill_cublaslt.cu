#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include <atomic>
#include <cublasLt.h>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace loom_kernel_cuda {

namespace {

/* SM120 native cublasLt FP8 Tensor Core prefill context. */
struct CublasLtFp8Context {
  std::mutex mu;
  cublasLtHandle_t handle = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  float* d_one = nullptr;
  struct AlgoKey {
    int32_t m, n, k;
    bool operator==(const AlgoKey& o) const { return m == o.m && n == o.n && k == o.k; }
  };
  struct AlgoKeyHash {
    size_t operator()(const AlgoKey& x) const {
      return (static_cast<size_t>(x.m) * 1315423911ULL) ^
             (static_cast<size_t>(x.n) * 2654435761ULL) ^
             static_cast<size_t>(x.k);
    }
  };
  std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache;

  bool init_locked() {
    if (handle && ws && d_one) return true;
    if (!handle) {
      if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        handle = nullptr;
        return false;
      }
    }
    if (!ws) {
      const size_t want = 32ULL * 1024ULL * 1024ULL;
      if (cudaMalloc(&ws, want) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
      ws_bytes = want;
    }
    if (!d_one) {
      if (cudaMalloc(&d_one, sizeof(float)) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
      const float one = 1.0f;
      if (cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
    }
    return true;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    algo_cache.clear();
    if (d_one) cudaFree(d_one);
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
    d_one = nullptr;
    ws = nullptr;
    ws_bytes = 0;
    handle = nullptr;
    clear_cuda_err();
  }

  ~CublasLtFp8Context() {
    if (d_one) cudaFree(d_one);
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
    d_one = nullptr;
    ws = nullptr;
    handle = nullptr;
  }
};

CublasLtFp8Context& cublaslt_fp8_ctx() {
  static CublasLtFp8Context ctx;
  return ctx;
}

/* Vectorized epilogue: D[m, n] = bf16(bf16_to_f32(D[m, n]) * (alpha * a_sc[m] * b_sc[n]) + bias[n]). */
__launch_bounds__(256)
__global__ void apply_fp8_outer_scales_bf16_vec_kernel(
    __nv_bfloat16* __restrict__ d_bf16,
    const float* __restrict__ a_row_scales,
    const float* __restrict__ b_row_scales,
    const __nv_bfloat16* __restrict__ bias_bf16,
    int32_t m,
    int32_t n,
    float alpha) {
  const int32_t n_u4 = n >> 3; /* 8 BF16 elements per uint4 */
  const size_t total_u4 = static_cast<size_t>(m) * static_cast<size_t>(n_u4);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_u4) return;
  const int32_t row = static_cast<int32_t>(idx / static_cast<size_t>(n_u4));
  const int32_t col8 = static_cast<int32_t>(idx - static_cast<size_t>(row) * static_cast<size_t>(n_u4));
  const int32_t col = col8 << 3;

  const float asc = alpha * __ldg(a_row_scales + row);
  uint4* d_u4 = reinterpret_cast<uint4*>(d_bf16);
  const uint4 dv = d_u4[idx];
  const float4 bs0 = __ldg(reinterpret_cast<const float4*>(b_row_scales + col));
  const float4 bs1 = __ldg(reinterpret_cast<const float4*>(b_row_scales + col + 4));

  float2 v0 = unpack_bf16x2_u32(dv.x);
  float2 v1 = unpack_bf16x2_u32(dv.y);
  float2 v2 = unpack_bf16x2_u32(dv.z);
  float2 v3 = unpack_bf16x2_u32(dv.w);

  v0.x *= asc * bs0.x; v0.y *= asc * bs0.y;
  v1.x *= asc * bs0.z; v1.y *= asc * bs0.w;
  v2.x *= asc * bs1.x; v2.y *= asc * bs1.y;
  v3.x *= asc * bs1.z; v3.y *= asc * bs1.w;

  if (bias_bf16) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias_bf16 + col));
    const float2 b0 = unpack_bf16x2_u32(bv.x);
    const float2 b1 = unpack_bf16x2_u32(bv.y);
    const float2 b2 = unpack_bf16x2_u32(bv.z);
    const float2 b3 = unpack_bf16x2_u32(bv.w);
    v0.x += b0.x; v0.y += b0.y;
    v1.x += b1.x; v1.y += b1.y;
    v2.x += b2.x; v2.y += b2.y;
    v3.x += b3.x; v3.y += b3.y;
  }

  uint4 out;
  out.x = pack_float2_bf16x2_u32(v0.x, v0.y);
  out.y = pack_float2_bf16x2_u32(v1.x, v1.y);
  out.z = pack_float2_bf16x2_u32(v2.x, v2.y);
  out.w = pack_float2_bf16x2_u32(v3.x, v3.y);
  d_u4[idx] = out;
}

}  // namespace

bool sm120_fp8_prefill_tc_enabled() {
  if (!loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kSm120Fp8PrefillTc)) {
    return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    return false;
  }
  if (dev >= 32) {
    cudaDeviceProp prop{};
    return cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 9;
  }
  /* Per-device cache: 0 = unprobed, 1 = unsupported, 2 = supported (SM >= 9.0). */
  static std::atomic<int> hw_capable[32]{};
  int cap = hw_capable[dev].load(std::memory_order_relaxed);
  if (cap == 0) {
    cudaDeviceProp prop{};
    cap = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 9) ? 2 : 1;
    hw_capable[dev].store(cap, std::memory_order_relaxed);
  }
  return cap == 2;
}

bool try_gemm_fp8_prefill_cublaslt_bf16(
    cudaStream_t cu_stream,
    const void* a_bf16,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    const void* bias_bf16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    void* d_bf16,
    void* scratch_buf) {
  auto& ltctx = cublaslt_fp8_ctx();
  std::lock_guard<std::mutex> lk(ltctx.mu);
  if (!ltctx.init_locked()) return false;

  /* Carve a_fp8 [M, K] + a_scales [M] directly out of caller's dequant_scratch [N * K * 2 B] (0 extra VRAM!). */
  uint8_t* a_fp8 = static_cast<uint8_t*>(scratch_buf);
  const size_t a_bytes = static_cast<size_t>(m) * static_cast<size_t>(k);
  const size_t sc_off = (a_bytes + 63ULL) & ~63ULL;
  float* a_scales = reinterpret_cast<float*>(a_fp8 + sc_off);

  if (loom_cuda_quantize_bf16_to_fp8_rowwise(cu_stream, a_bf16, m, k, a_fp8, a_scales) != 0) {
    return false;
  }

  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_d = nullptr;
  auto cleanup = [&]() {
    if (lay_d) cublasLtMatrixLayoutDestroy(lay_d);
    if (lay_b) cublasLtMatrixLayoutDestroy(lay_b);
    if (lay_a) cublasLtMatrixLayoutDestroy(lay_a);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
  };

  if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }
  const cublasOperation_t trans_a = CUBLAS_OP_T;
  const cublasOperation_t trans_b = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
  if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ltctx.d_one, sizeof(ltctx.d_one)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ltctx.d_one, sizeof(ltctx.d_one)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lay_a, CUDA_R_8F_E4M3, k, n, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lay_b, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lay_d, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return false;
  }

  const CublasLtFp8Context::AlgoKey key{m, n, k};
  cublasLtMatmulAlgo_t algo{};
  auto it = ltctx.algo_cache.find(key);
  if (it != ltctx.algo_cache.end()) {
    algo = it->second;
  } else {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    bool ok = (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &ltctx.ws_bytes, sizeof(ltctx.ws_bytes)) == CUBLAS_STATUS_SUCCESS) &&
              (cublasLtMatmulAlgoGetHeuristic(ltctx.handle, op_desc, lay_a, lay_b, lay_d, lay_d,
                                              pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS) &&
              (returned > 0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) {
      cleanup();
      return false;
    }
    algo = heur.algo;
    ltctx.algo_cache.emplace(key, algo);
  }

  const float gemm_alpha = 1.0f;
  const float gemm_beta = 0.0f;
  const cublasStatus_t mst = cublasLtMatmul(
      ltctx.handle, op_desc, &gemm_alpha,
      b_fp8_u8, lay_a, a_fp8, lay_b,
      &gemm_beta, d_bf16, lay_d, d_bf16, lay_d,
      &algo, ltctx.ws, ltctx.ws_bytes, cu_stream);
  cleanup();
  if (mst != CUBLAS_STATUS_SUCCESS) return false;

  const size_t total_u4 = static_cast<size_t>(m) * static_cast<size_t>(n >> 3);
  const uint32_t blocks = static_cast<uint32_t>((total_u4 + 255ULL) / 256ULL);
  apply_fp8_outer_scales_bf16_vec_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<__nv_bfloat16*>(d_bf16), a_scales, b_row_scales_f32,
      static_cast<const __nv_bfloat16*>(bias_bf16_opt), m, n, alpha);
  return cudaGetLastError() == cudaSuccess;
}

void release_fp8_prefill_cublaslt_scratch() {
  cublaslt_fp8_ctx().release();
}

}  // namespace loom_kernel_cuda
