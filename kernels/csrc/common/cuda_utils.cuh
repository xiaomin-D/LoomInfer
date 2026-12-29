#ifndef LOOM_KERNEL_CUDA_UTILS_CUH
#define LOOM_KERNEL_CUDA_UTILS_CUH

#include "cuda_internal_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace loom_kernel_cuda {


inline void clear_cuda_err() {
  (void)cudaGetLastError();
}


__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}


__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}


__device__ __forceinline__ float2 unpack_fp8x2_e4m3_f32(uint16_t raw2) {
  const __half2_raw h2raw = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
  __half2 h2;
  memcpy(&h2, &h2raw, sizeof(h2));
  return __half22float2(h2);
}


__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4_e4m3(float f0, float f1, float f2, float f3) {
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}


__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
  if (isnan(v)) v = -FLT_MAX;
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}


__device__ __forceinline__ float2 unpack_bf16x2_u32(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}


__device__ __forceinline__ uint32_t pack_float2_bf16x2_u32(float a, float b) {
  __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  uint32_t u;
  memcpy(&u, &p, sizeof(u));
  return u;
}


__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float out = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) out = warp_reduce_sum(out);
  if (threadIdx.x == 0) smem[0] = out;
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}


__device__ __forceinline__ float decode_fp8_e4m3_signed(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}


__device__ __forceinline__ uint8_t encode_ue4m3_rn_dev(float val) {
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu;
  __nv_fp8_e4m3 f = __nv_fp8_e4m3(val);
  uint8_t bits = f.__x & 0x7Fu;
  return (bits == 0x7Fu) ? 0x7Eu : bits;
}


__device__ __forceinline__ float decode_ue4m3_dev(uint8_t bits) {
  __nv_fp8_e4m3 f;
  f.__x = bits & 0x7Fu;
  return static_cast<float>(f);
}


__device__ __forceinline__ uint8_t encode_e2m1_rn_dev(float val) {
  const uint8_t sign = (val < 0.0f) ? 8u : 0u;
  const float a = fabsf(val);
  uint8_t mag = 0u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  else mag = 7u;
  return static_cast<uint8_t>(sign | mag);
}


/* Precomputed exact IEEE-754 FP64 inv_freq[pair] = exp((-2*pair/64)*log(1e7)) in constant cache:
 * eliminates per-thread software FP64 log()+exp() across all Qwen4 QSA/MTP/DFlash2 RoPE kernels (0-ULP, 0 spills!). */
static __constant__ const double kRopeInvFreq10M_64[32] = {
    1.00000000000000000e+00, 6.04296390238132752e-01, 3.65174127254837666e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481588e-02, 4.86967525165863183e-02, 2.94272717620928173e-02,
    1.77827941003892258e-02, 1.07460782832131761e-02, 6.49381631576211038e-03, 3.92418975848453540e-03,
    2.37137370566165582e-03, 1.43301257023696225e-03, 8.65964323360065278e-04, 5.23299114681494409e-04,
    3.16227766016837831e-04, 1.91095297497044048e-04, 1.15478198468945849e-04, 6.97830584859865540e-05,
    4.21696503428581885e-05, 2.54829674797934506e-05, 1.53992652605949151e-05, 9.30572040929699043e-06,
    5.62341325190349290e-06, 3.39820832894255588e-06, 2.05352502645714437e-06, 1.24093776075171910e-06,
    7.49894209332455742e-07, 4.53158363760081899e-07, 2.73841963426435769e-07, 1.65481709994317977e-07,
};

/* Zero-spill FP64 RoPE sin/cos via 3-part Cody-Waite range reduction (exact to <=1 FP32 ULP up to 268M pos,
 * avoids libdevice Payne-Hanek STACK:40 local frame!). */
__device__ __forceinline__ void rope_sincos_f64_nospill(
    double pos, float rope_theta, int32_t pair, int32_t rope_dim, float* out_s, float* out_c) {
  const double inv_freq =
      (pair == 0)
          ? 1.0
          : ((rope_theta == 10000000.0f && rope_dim == 64 && pair > 0 && pair < 32)
                 ? kRopeInvFreq10M_64[pair]
                 : exp((-2.0 * static_cast<double>(pair) / static_cast<double>(rope_dim)) *
                       log(static_cast<double>(rope_theta))));
  const double x = pos * inv_freq;
  constexpr double kInvPiO2 = 0.6366197723675813430755350534900574;
  constexpr double kPiO2_0 = 1.57079632673412561417e+00;
  constexpr double kPiO2_1 = 6.07710050650619224932e-11;
  constexpr double kPiO2_2 = 2.02226624879595063154e-21;

  const double qd = rint(x * kInvPiO2);
  const int64_t qi = static_cast<int64_t>(qd);
  double r = fma(-qd, kPiO2_0, x);
  r = fma(-qd, kPiO2_1, r);
  r = fma(-qd, kPiO2_2, r);

  const double r2 = r * r;
  const double sv = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      1.0 / 6227020800.0, -1.0 / 39916800.0), 1.0 / 362880.0), -1.0 / 5040.0),
      1.0 / 120.0), -1.0 / 6.0), 1.0);
  const double cv = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      1.0 / 479001600.0, -1.0 / 3628800.0), 1.0 / 40320.0), -1.0 / 720.0),
      1.0 / 24.0), -0.5), 1.0);

  const int quad = static_cast<int>(qi & 3LL);
  const double sd = (quad & 1) ? ((quad & 2) ? -cv : cv) : ((quad & 2) ? -sv : sv);
  const double cd = (quad & 1) ? ((quad & 2) ? sv : -sv) : ((quad & 2) ? -cv : cv);
  *out_s = static_cast<float>(sd);
  *out_c = static_cast<float>(cd);
}

/* Interleaved 3D MRoPE axis selector matching Hy4 / Hy4.1-Flash (`mrope_section = [S0, S1, S2]`,
 * `mrope_interleaved = true`): pair % 3 == 1 && pair < 3*S1 -> p1; pair % 3 == 2 && pair < 3*S2 -> p2; else p0. */
__device__ __forceinline__ int32_t mrope_select_pos(
    int32_t p0, int32_t p1, int32_t p2, int32_t pair, int32_t s1, int32_t s2) {
  const int32_t rem = pair % 3;
  const int64_t pair64 = static_cast<int64_t>(pair);
  if (rem == 1 && pair64 < static_cast<int64_t>(s1) * 3LL) return p1;
  if (rem == 2 && pair64 < static_cast<int64_t>(s2) * 3LL) return p2;
  return p0;
}

/* Internal global scratch release hooks invoked by loom_cuda_release_scratch() on engine shutdown. */
void release_bf16_gemm_scratch();
void release_fp8_prefill_cublaslt_scratch();
void release_mxfp8_decode_gemm_scratch();
void release_cutlass_nvfp4_scratch();
void release_nvfp4_decode_moe_scratch();
void release_router_combine_scratch();
void release_lowbit_kv_scratch();
void release_dsv41_quant_scratch();
void release_int4_g128_moe_scratch();

}  // namespace loom_kernel_cuda

#endif /* LOOM_KERNEL_CUDA_UTILS_CUH */
