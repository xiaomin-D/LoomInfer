#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include <cublas_v2.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace loom_kernel_cuda;

namespace {

/* Lazy thread-safe cuBLAS handle + small F32 activation scratch for lm_head (zero runtime churn). */
struct CublasContext {
  std::mutex mu;
  cublasHandle_t handle = nullptr;
  float* lm_head_f32_buf = nullptr;
  size_t lm_head_f32_cap = 0;

  cublasHandle_t get() {
    if (!handle) {
      cublasCreate(&handle);
      if (handle) {
        cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
      }
    }
    return handle;
  }

  float* ensure_lm_head_buf(size_t elems) {
    if (lm_head_f32_cap >= elems && lm_head_f32_buf) return lm_head_f32_buf;
    if (lm_head_f32_buf) {
      cudaFree(lm_head_f32_buf);
      lm_head_f32_buf = nullptr;
      lm_head_f32_cap = 0;
    }
    const size_t alloc_elems = std::max<size_t>(elems, 32768);
    if (cudaMalloc(&lm_head_f32_buf, alloc_elems * sizeof(float)) != cudaSuccess) {
      clear_cuda_err();
      return nullptr;
    }
    lm_head_f32_cap = alloc_elems;
    return lm_head_f32_buf;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    if (lm_head_f32_buf) cudaFree(lm_head_f32_buf);
    if (handle) cublasDestroy(handle);
    lm_head_f32_buf = nullptr;
    lm_head_f32_cap = 0;
    handle = nullptr;
    clear_cuda_err();
  }

  ~CublasContext() {
    if (lm_head_f32_buf) cudaFree(lm_head_f32_buf);
    if (handle) cublasDestroy(handle);
    lm_head_f32_buf = nullptr;
    lm_head_f32_cap = 0;
    handle = nullptr;
  }
};


CublasContext& cublas_ctx() {
  static CublasContext ctx;
  return ctx;
}

/* Per-(device, stream) fixed-address FP32 partial scratch for BF16 TC Grid-Split-K.
 * Never steals or frees an active/captured stream's buffer (prevents CUDA-Graph UAF & multi-stream races),
 * and uses cudaStreamCaptureModeRelaxed for first-touch persistent allocation so first-capture graphs match
 * eager GSK kernel selection bit-for-bit (0-ULP graph == non-graph!). */
struct Bf16SplitkScratch {
  static constexpr size_t kDefaultElems = 98304ULL; /* 384 KiB: covers max M<=8, N<=2560 GSK need (81,920 floats). */
  struct Slot {
    int dev = 0;
    cudaStream_t stream = nullptr;
    float* d_buf = nullptr;
    size_t cap = 0;
  };
  std::mutex mu;
  std::vector<Slot> slots;
  std::vector<float*> retired;

  static float* alloc_relaxed(size_t elems) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    float* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, elems * sizeof(float));
    if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&mode);
    if (err != cudaSuccess) {
      clear_cuda_err();
      return nullptr;
    }
    return ptr;
  }

  float* ensure(cudaStream_t s, size_t elems) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    for (auto& sl : slots) {
      if (sl.dev == dev && sl.stream == s) {
        if (sl.d_buf && sl.cap >= elems) return sl.d_buf;
        const size_t alloc_e = std::max<size_t>(elems, kDefaultElems);
        float* ptr = alloc_relaxed(alloc_e);
        if (!ptr) return nullptr;
        if (sl.d_buf) retired.push_back(sl.d_buf); /* Never cudaFree while a CUDA Graph may reference it. */
        sl.d_buf = ptr;
        sl.cap = alloc_e;
        return ptr;
      }
    }
    const size_t alloc_e = std::max<size_t>(elems, kDefaultElems);
    float* ptr = alloc_relaxed(alloc_e);
    if (!ptr) return nullptr;
    slots.push_back(Slot{dev, s, ptr, alloc_e});
    return ptr;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    for (auto& sl : slots) {
      if (sl.d_buf) cudaFree(sl.d_buf);
    }
    slots.clear();
    for (float* p : retired) {
      if (p) cudaFree(p);
    }
    retired.clear();
    clear_cuda_err();
  }
};

Bf16SplitkScratch& bf16_splitk_scratch() {
  static Bf16SplitkScratch s;
  return s;
}

bool bf16_tc_env_enabled() {
  static const bool enabled = loom::kernels::kernel_env_enabled_unless_zero("LOOM_BF16_TC_DECODE");
  return enabled;
}

bool bf16_tc_lmhead_enabled() {
  static const bool enabled = loom::kernels::kernel_env_enabled_if_one("LOOM_BF16_TC_LMHEAD");
  return enabled;
}

bool bf16_tc_gsk_enabled() {
  static const bool enabled = loom::kernels::kernel_env_enabled_unless_zero("LOOM_BF16_TC_GSK");
  return enabled;
}

bool bf16_tc_decode_enabled() {
  if (!bf16_tc_env_enabled()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static std::atomic<uint8_t> cached[32]{}; /* 0=unknown, 1=disabled, 2=enabled */
  if (dev < 32) {
    const uint8_t c = cached[dev].load(std::memory_order_acquire);
    if (c != 0u) return c == 2u;
  }
  cudaDeviceProp prop{};
  const uint8_t res = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 8) ? 2u : 1u;
  if (dev < 32) cached[dev].store(res, std::memory_order_release);
  return res == 2u;
}

__device__ __forceinline__ uint4 bf16_ld_cs_u4(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void bf16_mma_m16n8k16_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

/* ============================================================================
 * SM80+/SM120 Native BF16 Tensor Core Small-M (1 <= M <= 8) Decode GEMMs
 *   - Register-Direct uint4 coalesced loads -> mma.sync.aligned.m16n8k16 (FP32 acc)
 *   - ZERO weight SMEM, ZERO cp.async, ZERO __syncwarp -> max SM120 occupancy (~1,680+ GB/s GDDR7!)
 *   - 100% 0-ULP M=1..8 bit-invariant (each token is an independent column of m16n8k16; K-loop
 *     bounds & reduction tree depend strictly on (k, warp, gz), never on m!)
 * ============================================================================ */
template <int kSplitK, bool kOutF32, bool kStreamB = false>
__launch_bounds__(kSplitK * 32, (kSplitK <= 2 ? 12 : (kSplitK <= 4 ? 8 : (kSplitK <= 8 ? 4 : 2))))
__global__ void gemm_bf16_tc_regdirect_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  if (n0 >= n) return;

  const int32_t r0 = n0 + groupID;
  const int32_t r1 = r0 + 8;
  const bool has_r0 = (r0 < n);
  const bool has_r1 = (r1 < n);
  const bool valid_tok = (groupID < m);

  const size_t k_u4 = static_cast<size_t>(k >> 3);
  const uint4* b_u4 = reinterpret_cast<const uint4*>(b);
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a);
  const uint4* b_r0 = b_u4 + static_cast<size_t>(has_r0 ? r0 : 0) * k_u4;
  const uint4* b_r1 = b_u4 + static_cast<size_t>(has_r1 ? r1 : 0) * k_u4;
  const uint4* a_row = a_u4 + static_cast<size_t>(valid_tok ? groupID : 0) * k_u4;

  const int32_t k_blocks = k >> 5; /* 32 BF16 = 4 uint4 = 64B per block across tid_g=0..3 */
  const int32_t c_per_w = (k_blocks + kSplitK - 1) / kSplitK;
  const int32_t c_beg = warp * c_per_w;
  const int32_t c_end = min(k_blocks, c_beg + c_per_w);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  auto load_b = [](const uint4* ptr) -> uint4 {
    if constexpr (kStreamB) {
      return bf16_ld_cs_u4(ptr);
    } else {
      return __ldg(ptr);
    }
  };
  int32_t c = c_beg;
  for (; c + 1 < c_end; c += 2) {
    const size_t off0 = (static_cast<size_t>(c) << 2) + tid_g;
    const size_t off1 = off0 + 4;
    const uint4 w0a = has_r0 ? load_b(b_r0 + off0) : z4;
    const uint4 w1a = has_r1 ? load_b(b_r1 + off0) : z4;
    const uint4 xa = valid_tok ? __ldg(a_row + off0) : z4;
    const uint4 w0b = has_r0 ? load_b(b_r0 + off1) : z4;
    const uint4 w1b = has_r1 ? load_b(b_r1 + off1) : z4;
    const uint4 xb = valid_tok ? __ldg(a_row + off1) : z4;
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, xb.x, xb.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, xb.z, xb.w);
  }
  if (c < c_end) {
    const size_t off0 = (static_cast<size_t>(c) << 2) + tid_g;
    const uint4 w0a = has_r0 ? load_b(b_r0 + off0) : z4;
    const uint4 w1a = has_r1 ? load_b(b_r1 + off0) : z4;
    const uint4 xa = valid_tok ? __ldg(a_row + off0) : z4;
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
  }

  __shared__ float red[kSplitK * 128];
  float* my_red = red + warp * 128;
  my_red[(tid_g * 2 + 0) * 16 + groupID] = d0;
  my_red[(tid_g * 2 + 1) * 16 + groupID] = d1;
  my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2;
  my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3;
  __syncthreads();

  const int32_t out_cnt = m * 16;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
    const int32_t t = idx >> 4;
    const int32_t r = idx & 15;
    const int32_t gr = n0 + r;
    if (gr < n) {
      float sum = 0.0f;
      if constexpr (kSplitK == 2) {
        sum = red[idx] + red[128 + idx];
      } else if constexpr (kSplitK == 4) {
        sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
      } else if constexpr (kSplitK == 8) {
        const float s0 = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
        const float s1 = (red[512 + idx] + red[640 + idx]) + (red[768 + idx] + red[896 + idx]);
        sum = s0 + s1;
      } else if constexpr (kSplitK == 16) {
        const float s0 = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
        const float s1 = (red[512 + idx] + red[640 + idx]) + (red[768 + idx] + red[896 + idx]);
        const float s2 = (red[1024 + idx] + red[1152 + idx]) + (red[1280 + idx] + red[1408 + idx]);
        const float s3 = (red[1536 + idx] + red[1664 + idx]) + (red[1792 + idx] + red[1920 + idx]);
        sum = (s0 + s1) + (s2 + s3);
      }
      const size_t out_idx = static_cast<size_t>(t) * n + gr;
      if constexpr (kOutF32) {
        float* df = static_cast<float*>(d_out);
        float val = alpha * sum;
        if (beta != 0.0f) val = fmaf(beta, df[out_idx], val);
        df[out_idx] = val;
      } else {
        __nv_bfloat16* db = static_cast<__nv_bfloat16*>(d_out);
        float val = alpha * sum;
        if (beta != 0.0f) val = fmaf(beta, __bfloat162float(db[out_idx]), val);
        if (bias != nullptr) {
          const __nv_bfloat16* bptr = bias;
          asm volatile("" : "+l"(bptr));
          val += __bfloat162float(__ldg(bptr + gr));
        }
        db[out_idx] = __float2bfloat16_rn(val);
      }
    }
  }
}

/* Multi-CTA Grid-Split-K Register-Direct Native BF16 TC GEMM (supports M=1..32 via blockIdx.z; 0 SMEM when kSplitK==1!). */
template <int kGridSplitK, int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK == 1 ? 16 : (kSplitK == 2 ? 12 : 8)))
__global__ void gemm_bf16_tc_grid_splitk_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int32_t m,
    int32_t n,
    int32_t k,
    float* __restrict__ partial_f32) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t gz = static_cast<int32_t>(blockIdx.y);
  const int32_t m0 = static_cast<int32_t>(blockIdx.z) * 8;
  if (n0 >= n || gz >= kGridSplitK || m0 >= m) return;

  const int32_t r0 = n0 + groupID;
  const int32_t r1 = r0 + 8;
  const bool has_r0 = (r0 < n);
  const bool has_r1 = (r1 < n);
  const int32_t tm = m0 + groupID;
  const bool valid_tok = (tm < m);
  const int32_t m_rem = min(8, m - m0);

  const size_t k_u4 = static_cast<size_t>(k >> 3);
  const uint4* b_u4 = reinterpret_cast<const uint4*>(b);
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a);
  const uint4* b_r0 = b_u4 + static_cast<size_t>(has_r0 ? r0 : 0) * k_u4;
  const uint4* b_r1 = b_u4 + static_cast<size_t>(has_r1 ? r1 : 0) * k_u4;
  const uint4* a_row = a_u4 + static_cast<size_t>(valid_tok ? tm : 0) * k_u4;

  const int32_t k_blocks = k >> 5;
  const int32_t total_warps = kGridSplitK * kSplitK;
  const int32_t global_w = gz * kSplitK + warp;
  const int32_t c_per_w = (k_blocks + total_warps - 1) / total_warps;
  const int32_t c_beg = global_w * c_per_w;
  const int32_t c_end = min(k_blocks, c_beg + c_per_w);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  auto load_b = [](const uint4* ptr) -> uint4 {
    if constexpr (kGridSplitK == 16) {
      return bf16_ld_cs_u4(ptr);
    } else {
      return __ldg(ptr);
    }
  };
  int32_t c = c_beg;
  for (; c + 1 < c_end; c += 2) {
    const size_t off0 = (static_cast<size_t>(c) << 2) + tid_g;
    const size_t off1 = off0 + 4;
    const uint4 w0a = has_r0 ? load_b(b_r0 + off0) : z4;
    const uint4 w1a = has_r1 ? load_b(b_r1 + off0) : z4;
    const uint4 xa = valid_tok ? __ldg(a_row + off0) : z4;
    const uint4 w0b = has_r0 ? load_b(b_r0 + off1) : z4;
    const uint4 w1b = has_r1 ? load_b(b_r1 + off1) : z4;
    const uint4 xb = valid_tok ? __ldg(a_row + off1) : z4;
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, xb.x, xb.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, xb.z, xb.w);
  }
  if (c < c_end) {
    const size_t off0 = (static_cast<size_t>(c) << 2) + tid_g;
    const uint4 w0a = has_r0 ? load_b(b_r0 + off0) : z4;
    const uint4 w1a = has_r1 ? load_b(b_r1 + off0) : z4;
    const uint4 xa = valid_tok ? __ldg(a_row + off0) : z4;
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
    bf16_mma_m16n8k16_acc(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
  }

  float* gz_base = partial_f32 + static_cast<size_t>(gz) * (static_cast<size_t>(m) * n);
  if constexpr (kSplitK == 1) {
    const int32_t t_a = tid_g * 2;
    const int32_t t_b = t_a + 1;
    if (has_r0) {
      if (t_a < m_rem) gz_base[static_cast<size_t>(m0 + t_a) * n + r0] = d0;
      if (t_b < m_rem) gz_base[static_cast<size_t>(m0 + t_b) * n + r0] = d1;
    }
    if (has_r1) {
      if (t_a < m_rem) gz_base[static_cast<size_t>(m0 + t_a) * n + r1] = d2;
      if (t_b < m_rem) gz_base[static_cast<size_t>(m0 + t_b) * n + r1] = d3;
    }
  } else {
    __shared__ float red[kSplitK * 128];
    float* my_red = red + warp * 128;
    my_red[(tid_g * 2 + 0) * 16 + groupID] = d0;
    my_red[(tid_g * 2 + 1) * 16 + groupID] = d1;
    my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2;
    my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3;
    __syncthreads();

    const int32_t out_cnt = m_rem * 16;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
      const int32_t t = idx >> 4;
      const int32_t r = idx & 15;
      const int32_t gr = n0 + r;
      if (gr < n) {
        float sum = 0.0f;
        if constexpr (kSplitK == 2) {
          sum = red[idx] + red[128 + idx];
        } else if constexpr (kSplitK == 4) {
          sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
        }
        gz_base[static_cast<size_t>(m0 + t) * n + gr] = sum;
      }
    }
  }
}

template <int kGridSplitK, bool kOutF32>
__launch_bounds__(256)
__global__ void gemm_bf16_tc_grid_splitk_reduce_kernel(
    const float* __restrict__ partial_f32,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t gr = static_cast<int32_t>(idx % static_cast<size_t>(n));
  float sum = 0.0f;
  if constexpr (kGridSplitK == 2) {
    sum = __ldg(partial_f32 + idx) + __ldg(partial_f32 + total + idx);
  } else if constexpr (kGridSplitK == 4) {
    const float s0 = __ldg(partial_f32 + 0 * total + idx) + __ldg(partial_f32 + 1 * total + idx);
    const float s1 = __ldg(partial_f32 + 2 * total + idx) + __ldg(partial_f32 + 3 * total + idx);
    sum = s0 + s1;
  } else if constexpr (kGridSplitK == 8) {
    const float s0 = __ldg(partial_f32 + 0 * total + idx) + __ldg(partial_f32 + 1 * total + idx);
    const float s1 = __ldg(partial_f32 + 2 * total + idx) + __ldg(partial_f32 + 3 * total + idx);
    const float s2 = __ldg(partial_f32 + 4 * total + idx) + __ldg(partial_f32 + 5 * total + idx);
    const float s3 = __ldg(partial_f32 + 6 * total + idx) + __ldg(partial_f32 + 7 * total + idx);
    sum = (s0 + s1) + (s2 + s3);
  } else if constexpr (kGridSplitK == 16) {
    const float s0 = __ldg(partial_f32 + 0 * total + idx) + __ldg(partial_f32 + 1 * total + idx);
    const float s1 = __ldg(partial_f32 + 2 * total + idx) + __ldg(partial_f32 + 3 * total + idx);
    const float s2 = __ldg(partial_f32 + 4 * total + idx) + __ldg(partial_f32 + 5 * total + idx);
    const float s3 = __ldg(partial_f32 + 6 * total + idx) + __ldg(partial_f32 + 7 * total + idx);
    const float s4 = __ldg(partial_f32 + 8 * total + idx) + __ldg(partial_f32 + 9 * total + idx);
    const float s5 = __ldg(partial_f32 + 10 * total + idx) + __ldg(partial_f32 + 11 * total + idx);
    const float s6 = __ldg(partial_f32 + 12 * total + idx) + __ldg(partial_f32 + 13 * total + idx);
    const float s7 = __ldg(partial_f32 + 14 * total + idx) + __ldg(partial_f32 + 15 * total + idx);
    sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
  }
  if constexpr (kOutF32) {
    float* df = static_cast<float*>(d_out);
    float val = alpha * sum;
    if (beta != 0.0f) val = fmaf(beta, df[idx], val);
    df[idx] = val;
  } else {
    __nv_bfloat16* db = static_cast<__nv_bfloat16*>(d_out);
    float val = alpha * sum;
    if (beta != 0.0f) val = fmaf(beta, __bfloat162float(db[idx]), val);
    if (bias != nullptr) {
      const __nv_bfloat16* bptr = bias;
      asm volatile("" : "+l"(bptr));
      val += __bfloat162float(__ldg(bptr + gr));
    }
    db[idx] = __float2bfloat16_rn(val);
  }
}


__global__ void add_bias_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(m) * n;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % n);
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}


__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, int64_t n, float* __restrict__ dst) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __bfloat162float(src[i]);
}


/* ============================================================================
 * 9. Batch-Invariant Small-M (1 <= M <= 8) GEMM Kernels
 *    Guarantees 0-ULP bit-for-bit identical output across M=1 decode and
 *    M=K+1 DFly2/MTP5/DFlash2 speculative verification by fixing K-reduction order
 *    and streaming weights ONCE across all M tokens in registers!
 * ============================================================================ */
template <int kM, bool kOutF32>
__launch_bounds__(128, (kM <= 6 ? 6 : 4))
__global__ void gemm_bf16_small_m_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ bias,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= n) return;
  const int32_t row1 = row0 + 1;
  const bool has_r1 = (row1 < n);

  float acc0[kM];
  float acc1[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }

  const int32_t k_vec = k >> 3; /* number of 8-BF16 (16-byte) chunks */
  const uint4* b_v0 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row0) * k);
  const uint4* b_v1 = has_r1 ? reinterpret_cast<const uint4*>(b + static_cast<size_t>(row1) * k) : b_v0;
  const uint4* a_v_base = reinterpret_cast<const uint4*>(a);
  /* Stream non-allocating L2 policy on wide BF16 projections (n >= 4096: in_proj_all, qkv_idx_proj, lm_head)
   * to achieve ~1,600-1,690 GB/s contiguous 512B GDDR7 bursts without evicting hot activations from L2 (0-ULP exact!). */
  const bool stream_b = (n >= 4096);

  for (int32_t kv = lane; kv < k_vec; kv += 32) {
    const uint4 bv0 = stream_b ? bf16_ld_cs_u4(b_v0 + kv) : __ldg(b_v0 + kv);
    const uint4 bv1 = has_r1 ? (stream_b ? bf16_ld_cs_u4(b_v1 + kv) : __ldg(b_v1 + kv))
                             : make_uint4(0u, 0u, 0u, 0u);
    const float2 r0_b0 = unpack_bf16x2_u32(bv0.x);
    const float2 r0_b1 = unpack_bf16x2_u32(bv0.y);
    const float2 r0_b2 = unpack_bf16x2_u32(bv0.z);
    const float2 r0_b3 = unpack_bf16x2_u32(bv0.w);
    const float2 r1_b0 = unpack_bf16x2_u32(bv1.x);
    const float2 r1_b1 = unpack_bf16x2_u32(bv1.y);
    const float2 r1_b2 = unpack_bf16x2_u32(bv1.z);
    const float2 r1_b3 = unpack_bf16x2_u32(bv1.w);

#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 av = __ldg(a_v_base + static_cast<size_t>(t) * k_vec + kv);
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      const float2 a2 = unpack_bf16x2_u32(av.z);
      const float2 a3 = unpack_bf16x2_u32(av.w);
      float s0 = acc0[t];
      float s1 = acc1[t];
      s0 = fmaf(a0.x, r0_b0.x, s0); s1 = fmaf(a0.x, r1_b0.x, s1);
      s0 = fmaf(a0.y, r0_b0.y, s0); s1 = fmaf(a0.y, r1_b0.y, s1);
      s0 = fmaf(a1.x, r0_b1.x, s0); s1 = fmaf(a1.x, r1_b1.x, s1);
      s0 = fmaf(a1.y, r0_b1.y, s0); s1 = fmaf(a1.y, r1_b1.y, s1);
      s0 = fmaf(a2.x, r0_b2.x, s0); s1 = fmaf(a2.x, r1_b2.x, s1);
      s0 = fmaf(a2.y, r0_b2.y, s0); s1 = fmaf(a2.y, r1_b2.y, s1);
      s0 = fmaf(a3.x, r0_b3.x, s0); s1 = fmaf(a3.x, r1_b3.x, s1);
      s0 = fmaf(a3.y, r0_b3.y, s0); s1 = fmaf(a3.y, r1_b3.y, s1);
      acc0[t] = s0;
      acc1[t] = s1;
    }
  }

  const float bias0 = (!kOutF32 && lane == 0 && bias) ? __bfloat162float(__ldg(bias + row0)) : 0.0f;
  const float bias1 = (!kOutF32 && lane == 0 && has_r1 && bias) ? __bfloat162float(__ldg(bias + row1)) : 0.0f;

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sum0 = warp_reduce_sum(acc0[t]);
    const float sum1 = warp_reduce_sum(acc1[t]);
    if (lane == 0) {
      const size_t idx0 = static_cast<size_t>(t) * n + row0;
      if constexpr (kOutF32) {
        float* df = static_cast<float*>(d_out);
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * df[idx0];
        df[idx0] = v0;
        if (has_r1) {
          float v1 = alpha * sum1;
          if (beta != 0.0f) v1 += beta * df[idx0 + 1];
          df[idx0 + 1] = v1;
        }
      } else {
        __nv_bfloat16* db = static_cast<__nv_bfloat16*>(d_out);
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * __bfloat162float(db[idx0]);
        v0 += bias0;
        db[idx0] = __float2bfloat16_rn(v0);
        if (has_r1) {
          float v1 = alpha * sum1;
          if (beta != 0.0f) v1 += beta * __bfloat162float(db[idx0 + 1]);
          v1 += bias1;
          db[idx0 + 1] = __float2bfloat16_rn(v1);
        }
      }
    }
  }
}


/*
 * 1-Row/CTA In-CTA Split-K=8 Small-N Large-K BF16 GEMM (e.g. 260x8192 HC down+inj,
 * 256x2048 MoE router, 32x2048 GDN a/b_proj): launches N CTAs x 256 threads to saturate
 * all 170 Blackwell SM120 SMs with deterministic tree sum -> 100% 0-ULP M=1..8 invariant!
 */
template <int kM, bool kOutF32>
__launch_bounds__(256)
__global__ void gemm_bf16_small_n_splitk_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ bias,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n) return;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  const int32_t k_vec = k >> 3;
  const uint4* b_v = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * k);

  for (int32_t kv = warp * 32 + lane; kv < k_vec; kv += 256) {
    const uint4 bv = __ldg(b_v + kv);
    const float2 b0 = unpack_bf16x2_u32(bv.x);
    const float2 b1 = unpack_bf16x2_u32(bv.y);
    const float2 b2 = unpack_bf16x2_u32(bv.z);
    const float2 b3 = unpack_bf16x2_u32(bv.w);

#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4* a_v = reinterpret_cast<const uint4*>(a + static_cast<size_t>(t) * k);
      const uint4 av = __ldg(a_v + kv);
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      const float2 a2 = unpack_bf16x2_u32(av.z);
      const float2 a3 = unpack_bf16x2_u32(av.w);
      float s = acc[t];
      s = fmaf(a0.x, b0.x, s);
      s = fmaf(a0.y, b0.y, s);
      s = fmaf(a1.x, b1.x, s);
      s = fmaf(a1.y, b1.y, s);
      s = fmaf(a2.x, b2.x, s);
      s = fmaf(a2.y, b2.y, s);
      s = fmaf(a3.x, b3.x, s);
      s = fmaf(a3.y, b3.y, s);
      acc[t] = s;
    }
  }

  __shared__ float smem[kM][8];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float wsum = warp_reduce_sum(acc[t]);
    if (lane == 0) smem[t][warp] = wsum;
  }
  __syncthreads();

  if (threadIdx.x < kM) {
    const int t = threadIdx.x;
    const float sum = ((smem[t][0] + smem[t][1]) + (smem[t][2] + smem[t][3])) +
                      ((smem[t][4] + smem[t][5]) + (smem[t][6] + smem[t][7]));
    const size_t idx = static_cast<size_t>(t) * n + row;
    if constexpr (kOutF32) {
      float* df = static_cast<float*>(d_out);
      float val = alpha * sum;
      if (beta != 0.0f) val += beta * df[idx];
      df[idx] = val;
    } else {
      __nv_bfloat16* db = static_cast<__nv_bfloat16*>(d_out);
      float val = alpha * sum;
      if (beta != 0.0f) val += beta * __bfloat162float(db[idx]);
      if (bias) val += __bfloat162float(bias[row]);
      db[idx] = __float2bfloat16_rn(val);
    }
  }
}


template <bool kOutF32>
inline cudaError_t launch_gemm_bf16_small_m(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const __nv_bfloat16* bias,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_out) {
  if ((k & 31) == 0 && bf16_tc_decode_enabled()) {
    /* For wide projections (n >= 4096: in_proj_all, qkv_idx_proj, lm_head), 32-lane 512B-contiguous small_m
     * saturates SM120 GDDR7 at 1,604-1,691 GB/s across M=1..8 vs 4-lane strided TC regdirect (~1,371 GB/s at M=8)! */
    const bool allow_tc = (n < 4096) || bf16_tc_lmhead_enabled();
    if (allow_tc) {
      const uint32_t n_tiles = static_cast<uint32_t>((n + 15) / 16);
      const bool allow_gsk = bf16_tc_gsk_enabled();
      if (allow_gsk && n <= 512 && k >= 4096) {
        const size_t need = 16ULL * static_cast<size_t>(m) * static_cast<size_t>(n);
        if (float* pbuf = bf16_splitk_scratch().ensure(stream, need)) {
          dim3 grid(n_tiles, 16u, 1u);
          gemm_bf16_tc_grid_splitk_kernel<16, 4><<<grid, 128, 0, stream>>>(a, b, m, n, k, pbuf);
          const uint32_t rblk = static_cast<uint32_t>((static_cast<size_t>(m) * n + 255) / 256);
          gemm_bf16_tc_grid_splitk_reduce_kernel<16, kOutF32><<<rblk, 256, 0, stream>>>(
              pbuf, bias, m, n, alpha, beta, d_out);
          return cudaGetLastError();
        }
      }
      /* 1-kernel high-MLP Register-Direct TC GEMMs (ZERO split-K scratch/reduce node, 0-ULP M=1..8!):
       *   - n <= 1280, k >= 1024 (router [256x2048], shared_gu [1025x2048]): 16 warps/CTA (512 thr)
       *   - n <= 2560, k >= 512  (out_proj [2048x4096], shared_dn [2048x512]): 8 warps/CTA (256 thr) */
      if (n <= 1280 && k >= 1024) {
        gemm_bf16_tc_regdirect_kernel<16, kOutF32, true><<<n_tiles, 512, 0, stream>>>(
            a, b, bias, m, n, k, alpha, beta, d_out);
      } else if (n <= 2560 && k >= 512) {
        gemm_bf16_tc_regdirect_kernel<8, kOutF32, true><<<n_tiles, 256, 0, stream>>>(
            a, b, bias, m, n, k, alpha, beta, d_out);
      } else if (k >= 256) {
        if (n >= 4096) {
          gemm_bf16_tc_regdirect_kernel<4, kOutF32, true><<<n_tiles, 128, 0, stream>>>(a, b, bias, m, n, k, alpha, beta, d_out);
        } else {
          gemm_bf16_tc_regdirect_kernel<4, kOutF32, false><<<n_tiles, 128, 0, stream>>>(a, b, bias, m, n, k, alpha, beta, d_out);
        }
      } else {
        gemm_bf16_tc_regdirect_kernel<2, kOutF32, false><<<n_tiles, 64, 0, stream>>>(a, b, bias, m, n, k, alpha, beta, d_out);
      }
      return cudaGetLastError();
    }
  }
  if (n <= 512 && k >= 1024) {
    const uint32_t blocks = static_cast<uint32_t>(n);
    switch (m) {
      case 1: gemm_bf16_small_n_splitk_kernel<1, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 2: gemm_bf16_small_n_splitk_kernel<2, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 3: gemm_bf16_small_n_splitk_kernel<3, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 4: gemm_bf16_small_n_splitk_kernel<4, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 5: gemm_bf16_small_n_splitk_kernel<5, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 6: gemm_bf16_small_n_splitk_kernel<6, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 7: gemm_bf16_small_n_splitk_kernel<7, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      case 8: gemm_bf16_small_n_splitk_kernel<8, kOutF32><<<blocks, 256, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
      default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
  }
  const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
  switch (m) {
    case 1: gemm_bf16_small_m_kernel<1, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 2: gemm_bf16_small_m_kernel<2, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 3: gemm_bf16_small_m_kernel<3, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 4: gemm_bf16_small_m_kernel<4, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 5: gemm_bf16_small_m_kernel<5, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 6: gemm_bf16_small_m_kernel<6, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 7: gemm_bf16_small_m_kernel<7, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    case 8: gemm_bf16_small_m_kernel<8, kOutF32><<<blocks, 128, 0, stream>>>(a, b, bias, n, k, alpha, beta, d_out); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}


template <int kM>
__global__ void gemm_bf16_f32w_f32out_small_m_kernel(
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ b,
    int32_t n,
    int32_t k,
    float* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= n) return;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  const float4* b_v = reinterpret_cast<const float4*>(b + static_cast<size_t>(row) * k);
  const int32_t k_vec = k >> 2;

  for (int32_t kv = lane; kv < k_vec; kv += 32) {
    const float4 bv = b_v[kv];
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint2* a_v = reinterpret_cast<const uint2*>(a + static_cast<size_t>(t) * k);
      const uint2 av = a_v[kv];
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      float s = acc[t];
      s = fmaf(a0.x, bv.x, s);
      s = fmaf(a0.y, bv.y, s);
      s = fmaf(a1.x, bv.z, s);
      s = fmaf(a1.y, bv.w, s);
      acc[t] = s;
    }
  }

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sum = warp_reduce_sum(acc[t]);
    if (lane == 0) {
      d_out[static_cast<size_t>(t) * n + row] = sum;
    }
  }
}


inline cudaError_t launch_gemm_bf16_f32w_small_m(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const float* b,
    int32_t m,
    int32_t n,
    int32_t k,
    float* d_out) {
  const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
  switch (m) {
    case 1: gemm_bf16_f32w_f32out_small_m_kernel<1><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 2: gemm_bf16_f32w_f32out_small_m_kernel<2><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 3: gemm_bf16_f32w_f32out_small_m_kernel<3><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 4: gemm_bf16_f32w_f32out_small_m_kernel<4><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 5: gemm_bf16_f32w_f32out_small_m_kernel<5><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 6: gemm_bf16_f32w_f32out_small_m_kernel<6><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 7: gemm_bf16_f32w_f32out_small_m_kernel<7><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    case 8: gemm_bf16_f32w_f32out_small_m_kernel<8><<<blocks, 256, 0, stream>>>(a, b, n, k, d_out); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}


template <int kM>
__launch_bounds__(128)
__global__ void gemm_strided_batched_bf16_small_m_transb_vec_kernel(
    const __nv_bfloat16* __restrict__ a,
    int64_t lda_u4,
    int64_t stride_a_u4,
    const __nv_bfloat16* __restrict__ b,
    int64_t ldb_u4,
    int64_t stride_b_u4,
    int32_t n,
    int32_t k_u4,
    __nv_bfloat16* __restrict__ d,
    int64_t ldd,
    int64_t stride_d) {
  const int32_t batch = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= n) return;

  const uint4* a_b = reinterpret_cast<const uint4*>(a) + static_cast<int64_t>(batch) * stride_a_u4;
  const uint4* b_row = reinterpret_cast<const uint4*>(b) + static_cast<int64_t>(batch) * stride_b_u4 +
                       static_cast<int64_t>(row) * ldb_u4;
  __nv_bfloat16* d_b = d + static_cast<int64_t>(batch) * stride_d;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  for (int32_t kv = lane; kv < k_u4; kv += 32) {
    const uint4 bv = __ldg(b_row + kv);
    const float2 b0 = unpack_bf16x2_u32(bv.x);
    const float2 b1 = unpack_bf16x2_u32(bv.y);
    const float2 b2 = unpack_bf16x2_u32(bv.z);
    const float2 b3 = unpack_bf16x2_u32(bv.w);
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 av = __ldg(a_b + static_cast<int64_t>(t) * lda_u4 + kv);
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      const float2 a2 = unpack_bf16x2_u32(av.z);
      const float2 a3 = unpack_bf16x2_u32(av.w);
      float s = acc[t];
      s = fmaf(a0.x, b0.x, s);
      s = fmaf(a0.y, b0.y, s);
      s = fmaf(a1.x, b1.x, s);
      s = fmaf(a1.y, b1.y, s);
      s = fmaf(a2.x, b2.x, s);
      s = fmaf(a2.y, b2.y, s);
      s = fmaf(a3.x, b3.x, s);
      s = fmaf(a3.y, b3.y, s);
      acc[t] = s;
    }
  }
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sum = warp_reduce_sum(acc[t]);
    if (lane == 0) {
      d_b[static_cast<int64_t>(t) * ldd + row] = __float2bfloat16_rn(sum);
    }
  }
}


template <int kM>
__global__ void gemm_strided_batched_bf16_small_m_transb_generic_kernel(
    const __nv_bfloat16* __restrict__ a,
    int64_t lda,
    int64_t stride_a,
    const __nv_bfloat16* __restrict__ b,
    int64_t ldb,
    int64_t stride_b,
    int32_t n,
    int32_t k,
    __nv_bfloat16* __restrict__ d,
    int64_t ldd,
    int64_t stride_d) {
  const int32_t batch = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= n) return;

  const __nv_bfloat16* a_b = a + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16* b_row = b + static_cast<int64_t>(batch) * stride_b + static_cast<int64_t>(row) * ldb;
  __nv_bfloat16* d_b = d + static_cast<int64_t>(batch) * stride_d;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  for (int32_t kk = lane; kk < k; kk += 32) {
    const float bv = __bfloat162float(__ldg(b_row + kk));
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      acc[t] = fmaf(__bfloat162float(__ldg(a_b + static_cast<int64_t>(t) * lda + kk)), bv, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sum = warp_reduce_sum(acc[t]);
    if (lane == 0) {
      d_b[static_cast<int64_t>(t) * ldd + row] = __float2bfloat16_rn(sum);
    }
  }
}


/*
 * Fast warp-shuffle + coalesced BF16x2 + 8x K-prefetch strided batched small-M (trans_b=false, e.g. W_uk [192, 512]):
 * 32 threads/block (1 warp = 64 output cols -> 256 blocks for H=32, 512 blocks for H=64 = full SM120 saturation!),
 * issues 8 independent 128B cache-line LDG.32 loads of B in flight per step to completely hide L2/DRAM latency,
 * preserving exact sequential k=0..k-1 FMA order -> 100% M=1..8 bit-invariant!
 */
template <int kM>
__launch_bounds__(32)
__global__ void gemm_strided_batched_bf16_small_m_notransb_vec2_kernel(
    const __nv_bfloat16* __restrict__ a,
    int64_t lda,
    int64_t stride_a,
    const __nv_bfloat16* __restrict__ b,
    int64_t ldb_u32,
    int64_t stride_b_u32,
    int32_t n_pairs,
    int32_t k,
    __nv_bfloat16* __restrict__ d,
    int64_t ldd_u32,
    int64_t stride_d_u32) {
  const int32_t batch = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = threadIdx.x;
  const int32_t col_pair = static_cast<int32_t>(blockIdx.x) * 32 + lane;
  const bool valid = (col_pair < n_pairs);

  const __nv_bfloat16* a_b = a + static_cast<int64_t>(batch) * stride_a;
  const uint32_t* b_b = reinterpret_cast<const uint32_t*>(b) + static_cast<int64_t>(batch) * stride_b_u32 + col_pair;
  uint32_t* d_b = reinterpret_cast<uint32_t*>(d) + static_cast<int64_t>(batch) * stride_d_u32;

  float acc0[kM];
  float acc1[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }

  for (int32_t k0 = 0; k0 < k; k0 += 32) {
    float a_lane[kM];
    const int32_t k_idx = k0 + lane;
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      a_lane[t] = (k_idx < k) ? __bfloat162float(__ldg(a_b + static_cast<int64_t>(t) * lda + k_idx)) : 0.0f;
    }
    const int32_t kend = min(32, k - k0);
    if (kend == 32) {
#pragma unroll
      for (int kb = 0; kb < 32; kb += 8) {
        const uint32_t* bp = b_b + static_cast<int64_t>(k0 + kb) * ldb_u32;
        const uint32_t bv0 = valid ? __ldg(bp + 0 * ldb_u32) : 0u;
        const uint32_t bv1 = valid ? __ldg(bp + 1 * ldb_u32) : 0u;
        const uint32_t bv2 = valid ? __ldg(bp + 2 * ldb_u32) : 0u;
        const uint32_t bv3 = valid ? __ldg(bp + 3 * ldb_u32) : 0u;
        const uint32_t bv4 = valid ? __ldg(bp + 4 * ldb_u32) : 0u;
        const uint32_t bv5 = valid ? __ldg(bp + 5 * ldb_u32) : 0u;
        const uint32_t bv6 = valid ? __ldg(bp + 6 * ldb_u32) : 0u;
        const uint32_t bv7 = valid ? __ldg(bp + 7 * ldb_u32) : 0u;
        const uint32_t bvs[8] = {bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 bf = unpack_bf16x2_u32(bvs[j]);
#pragma unroll
          for (int t = 0; t < kM; ++t) {
            const float av = __shfl_sync(0xFFFFFFFFu, a_lane[t], kb + j);
            acc0[t] = fmaf(av, bf.x, acc0[t]);
            acc1[t] = fmaf(av, bf.y, acc1[t]);
          }
        }
      }
    } else {
      for (int ki = 0; ki < kend; ++ki) {
        const uint32_t bv = valid ? __ldg(b_b + static_cast<int64_t>(k0 + ki) * ldb_u32) : 0u;
        const float2 bf = unpack_bf16x2_u32(bv);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const float av = __shfl_sync(0xFFFFFFFFu, a_lane[t], ki);
          acc0[t] = fmaf(av, bf.x, acc0[t]);
          acc1[t] = fmaf(av, bf.y, acc1[t]);
        }
      }
    }
  }

  if (valid) {
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      d_b[static_cast<int64_t>(t) * ldd_u32 + col_pair] = pack_float2_bf16x2_u32(acc0[t], acc1[t]);
    }
  }
}


template <int kM>
__global__ void gemm_strided_batched_bf16_small_m_notransb_generic_kernel(
    const __nv_bfloat16* __restrict__ a,
    int64_t lda,
    int64_t stride_a,
    const __nv_bfloat16* __restrict__ b,
    int64_t ldb,
    int64_t stride_b,
    int32_t n,
    int32_t k,
    __nv_bfloat16* __restrict__ d,
    int64_t ldd,
    int64_t stride_d) {
  const int32_t batch = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= n) return;

  const __nv_bfloat16* a_b = a + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16* b_b = b + static_cast<int64_t>(batch) * stride_b;
  __nv_bfloat16* d_b = d + static_cast<int64_t>(batch) * stride_d;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  for (int32_t kk = 0; kk < k; ++kk) {
    const float bv = __bfloat162float(__ldg(b_b + static_cast<int64_t>(kk) * ldb + col));
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      acc[t] = fmaf(__bfloat162float(__ldg(a_b + static_cast<int64_t>(t) * lda + kk)), bv, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    d_b[static_cast<int64_t>(t) * ldd + col] = __float2bfloat16_rn(acc[t]);
  }
}


template <int kM>
inline cudaError_t launch_gemm_strided_batched_small_m_case(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    int64_t lda,
    int64_t stride_a,
    const __nv_bfloat16* b,
    int64_t ldb,
    int64_t stride_b,
    bool trans_b,
    int32_t n,
    int32_t k,
    int32_t batch_count,
    __nv_bfloat16* d,
    int64_t ldd,
    int64_t stride_d) {
  if (trans_b) {
    dim3 grid(static_cast<uint32_t>((n + 3) / 4), static_cast<uint32_t>(batch_count), 1);
    const bool vec_ok =
        ((k & 7) == 0) && ((lda & 7) == 0) && ((stride_a & 7) == 0) &&
        ((ldb & 7) == 0) && ((stride_b & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0) &&
        ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0);
    if (vec_ok) {
      gemm_strided_batched_bf16_small_m_transb_vec_kernel<kM><<<grid, 128, 0, stream>>>(
          a, lda >> 3, stride_a >> 3, b, ldb >> 3, stride_b >> 3, n, k >> 3, d, ldd, stride_d);
    } else {
      gemm_strided_batched_bf16_small_m_transb_generic_kernel<kM><<<grid, 128, 0, stream>>>(
          a, lda, stride_a, b, ldb, stride_b, n, k, d, ldd, stride_d);
    }
  } else {
    const bool vec2_ok =
        ((n & 1) == 0) && ((ldb & 1) == 0) && ((stride_b & 1) == 0) &&
        ((ldd & 1) == 0) && ((stride_d & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(b) & 3ULL) == 0) &&
        ((reinterpret_cast<uintptr_t>(d) & 3ULL) == 0);
    if (vec2_ok) {
      const int32_t n_pairs = n >> 1;
      dim3 grid(static_cast<uint32_t>((n_pairs + 31) / 32), static_cast<uint32_t>(batch_count), 1);
      gemm_strided_batched_bf16_small_m_notransb_vec2_kernel<kM><<<grid, 32, 0, stream>>>(
          a, lda, stride_a, b, ldb >> 1, stride_b >> 1, n_pairs, k, d, ldd >> 1, stride_d >> 1);
    } else {
      dim3 grid(static_cast<uint32_t>((n + 127) / 128), static_cast<uint32_t>(batch_count), 1);
      gemm_strided_batched_bf16_small_m_notransb_generic_kernel<kM><<<grid, 128, 0, stream>>>(
          a, lda, stride_a, b, ldb, stride_b, n, k, d, ldd, stride_d);
    }
  }
  return cudaGetLastError();
}


inline cudaError_t launch_gemm_strided_batched_small_m(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    int64_t lda,
    int64_t stride_a,
    const __nv_bfloat16* b,
    int64_t ldb,
    int64_t stride_b,
    bool trans_b,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t batch_count,
    __nv_bfloat16* d,
    int64_t ldd,
    int64_t stride_d) {
  switch (m) {
    case 1: return launch_gemm_strided_batched_small_m_case<1>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 2: return launch_gemm_strided_batched_small_m_case<2>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 3: return launch_gemm_strided_batched_small_m_case<3>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 4: return launch_gemm_strided_batched_small_m_case<4>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 5: return launch_gemm_strided_batched_small_m_case<5>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 6: return launch_gemm_strided_batched_small_m_case<6>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 7: return launch_gemm_strided_batched_small_m_case<7>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    case 8: return launch_gemm_strided_batched_small_m_case<8>(stream, a, lda, stride_a, b, ldb, stride_b, trans_b, n, k, batch_count, d, ldd, stride_d);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace

extern "C" {

int32_t loom_cuda_gemm_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    const void* bias_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_bf16 || !d_bf16) return -1;

  if (m >= 1 && m <= 8 && (k % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15ULL) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_bf16) & 15ULL) == 0)) {
    cudaError_t err = launch_gemm_bf16_small_m<false>(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16),
        m, n, k, alpha, beta, d_bf16);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  auto& ctx = cublas_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  cublasHandle_t handle = ctx.get();
  if (!handle) return -10;
  cublasSetStream(handle, static_cast<cudaStream_t>(stream));

  /* Row-major D[M, N] = A[M, K] @ B[N, K]^T <=> Col-major D^T[N, M] = B^T[N, K] @ A^T[K, M]. */
  cublasStatus_t st = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      n, m, k,
      &alpha,
      b_bf16, CUDA_R_16BF, k,
      a_bf16, CUDA_R_16BF, k,
      &beta,
      d_bf16, CUDA_R_16BF, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) return -static_cast<int32_t>(st);

  if (bias_bf16) {
    const size_t total = static_cast<size_t>(m) * n;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    add_bias_rows_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(d_bf16), static_cast<const __nv_bfloat16*>(bias_bf16), m, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -static_cast<int32_t>(err);
  }
  return 0;
}


int32_t loom_cuda_gemm_bf16_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    float* d_f32) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_bf16 || !d_f32) return -1;

  if (m >= 1 && m <= 8 && (k % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15ULL) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_bf16) & 15ULL) == 0)) {
    cudaError_t err = launch_gemm_bf16_small_m<true>(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16),
        nullptr, m, n, k, alpha, beta, d_f32);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  auto& ctx = cublas_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  cublasHandle_t handle = ctx.get();
  if (!handle) return -10;
  cublasSetStream(handle, static_cast<cudaStream_t>(stream));

  cublasStatus_t st = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      n, m, k,
      &alpha,
      b_bf16, CUDA_R_16BF, k,
      a_bf16, CUDA_R_16BF, k,
      &beta,
      d_f32, CUDA_R_32F, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -static_cast<int32_t>(st);
}


int32_t loom_cuda_gemm_bf16_f32w_f32out(
    void* stream,
    const void* a_bf16,
    const float* b_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    float* d_f32) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_f32 || !d_f32) return -1;

  if (m >= 1 && m <= 8 && (k % 4) == 0 &&
      ((reinterpret_cast<uintptr_t>(a_bf16) & 7ULL) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_f32) & 15ULL) == 0)) {
    cudaError_t err = launch_gemm_bf16_f32w_small_m(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16), b_f32, m, n, k, d_f32);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  /* Convert BF16 activation [M, K] -> cached F32 scratch, then exact FP32 SGEMM for lm_head. */
  const size_t elems = static_cast<size_t>(m) * k;
  auto& ctx = cublas_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  cublasHandle_t handle = ctx.get();
  if (!handle) return -10;
  float* d_a_f32 = ctx.ensure_lm_head_buf(elems);
  if (!d_a_f32) return -11;

  const uint32_t blocks = static_cast<uint32_t>((elems + 255) / 256);
  bf16_to_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<int64_t>(elems), d_a_f32);

  const float alpha = 1.0f, beta = 0.0f;
  cublasSetStream(handle, static_cast<cudaStream_t>(stream));
  cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                  n, m, k, &alpha, b_f32, k, d_a_f32, k, &beta, d_f32, n);
  return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -static_cast<int32_t>(st);
}


int32_t loom_cuda_gemm_strided_batched_bf16(
    void* stream,
    const void* a_bf16,
    int64_t lda,
    int64_t stride_a,
    const void* b_bf16,
    int64_t ldb,
    int64_t stride_b,
    bool trans_b,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t batch_count,
    void* d_bf16,
    int64_t ldd,
    int64_t stride_d) {
  if (m < 0 || n <= 0 || k <= 0 || batch_count < 0) return -1;
  if (m == 0 || batch_count == 0) return 0;
  if (!a_bf16 || !b_bf16 || !d_bf16) return -1;

  if (m >= 1 && m <= 8) {
    cudaError_t err = launch_gemm_strided_batched_small_m(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16), lda, stride_a,
        static_cast<const __nv_bfloat16*>(b_bf16), ldb, stride_b,
        trans_b, m, n, k, batch_count,
        static_cast<__nv_bfloat16*>(d_bf16), ldd, stride_d);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  auto& ctx = cublas_ctx();
  std::lock_guard<std::mutex> lk(ctx.mu);
  cublasHandle_t handle = ctx.get();
  if (!handle) return -10;
  cublasSetStream(handle, static_cast<cudaStream_t>(stream));

  const float alpha = 1.0f, beta = 0.0f;
  /* Row-major D = A @ op(B) <=> Col-major D^T = op(B)^T @ A^T. */
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle,
      op_b, CUBLAS_OP_N,
      n, m, k,
      &alpha,
      b_bf16, CUDA_R_16BF, static_cast<int>(ldb), stride_b,
      a_bf16, CUDA_R_16BF, static_cast<int>(lda), stride_a,
      &beta,
      d_bf16, CUDA_R_16BF, static_cast<int>(ldd), stride_d,
      batch_count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -static_cast<int32_t>(st);
}

int32_t loom_cuda_gemm_bf16_grid_splitk16_partial(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_partial_f32) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_bf16 || !out_partial_f32 || m > 32 || (k & 31) != 0 ||
      !bf16_tc_decode_enabled() ||
      ((reinterpret_cast<uintptr_t>(a_bf16) | reinterpret_cast<uintptr_t>(b_bf16)) & 15ULL) != 0ULL) {
    return -1;
  }
  dim3 grid(static_cast<uint32_t>((n + 15) / 16), 16u, static_cast<uint32_t>((m + 7) / 8));
  if (k >= 4096) {
    gemm_bf16_tc_grid_splitk_kernel<16, 4><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
        m, n, k, out_partial_f32);
  } else {
    gemm_bf16_tc_grid_splitk_kernel<16, 1><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
        m, n, k, out_partial_f32);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // extern "C"

namespace loom_kernel_cuda {

void release_bf16_gemm_scratch() {
  cublas_ctx().release();
  bf16_splitk_scratch().release();
}

}  // namespace loom_kernel_cuda
