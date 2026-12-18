/*
 * DeepSeek-V4.1-Flash SM120 Blackwell CUDA Kernels:
 *   - Exact block-32 MXFP8 activation quantization (amax floor 1e-4, pow2-ceil UE8M0)
 *   - In-place quant-dequant (MXFP8 b32 UE8M0, FP4 b16 E4M3, FP4 b32 UE8M0)
 *   - Native SM120 mxf8f6f4.block_scale.m16n8k32 32x32-UE8M0 GEMM (0-ULP M-invariant!)
 *   - Grouped wo_a MXFP8 32x32 GEMM directly on checkpoint F8_E4M3 + F8_E8M0
 *   - Native MXFP4 (E2M1 + UE8M0 block-32) Routed MoE (weights-before-w2, clamped SwiGLU)
 */
#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include "loom_device_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

using namespace loom_kernel_cuda;

namespace {

/* Exact DeepSeek-V4.1 fast_log2_ceil(max(amax, floor_val) * inv_max) -> UE8M0 byte [1..254]. */
__device__ __forceinline__ uint8_t dsv41_ue8m0_ceil(float amax, float floor_val, float inv_max) {
  const float v = fmaxf(amax, floor_val) * inv_max;
  const uint32_t bits = __float_as_uint(v);
  const uint32_t exp_u = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  uint32_t e = exp_u + ((man != 0u) ? 1u : 0u);
  if (e < 1u) e = 1u;
  if (e > 254u) e = 254u;
  return static_cast<uint8_t>(e);
}

__device__ __forceinline__ float dsv41_ue8m0_to_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float dsv41_ue8m0_to_inv_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

__device__ __forceinline__ float dsv41_fp8_e4m3_to_f32(uint8_t u) {
  __nv_fp8_e4m3 f;
  f.__x = u;
  return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t dsv41_f32_to_fp8_e4m3(float v) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float dsv41_e2m1_round_f32(float v) {
  const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
  const float a = fabsf(v);
  float r = 0.0f;
  if (a <= 0.25f) r = 0.0f;
  else if (a < 0.75f) r = 0.5f;
  else if (a <= 1.25f) r = 1.0f;
  else if (a < 1.75f) r = 1.5f;
  else if (a <= 2.5f) r = 2.0f;
  else if (a < 3.5f) r = 3.0f;
  else if (a <= 5.0f) r = 4.0f;
  else r = 6.0f;
  return sgn * r;
}

__device__ __forceinline__ __half2 dsv41_fp4x2_to_h2(uint8_t byte) {
  return static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
}

__device__ __forceinline__ __half2 dsv41_fp8x2_to_h2(uint16_t u16) {
  return static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3));
}

__device__ __forceinline__ void dsv41_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
#else
  *static_cast<uint4*>(smem_dst) = __ldg(static_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void dsv41_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kPending>
__device__ __forceinline__ void dsv41_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending));
#endif
}

template <uint16_t kBidB>
__device__ __forceinline__ void dsv41_mxfp8_mma_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_bcast, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa_bcast), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(kBidB), "h"(static_cast<uint16_t>(0)));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa_bcast; (void)sfb;
#endif
}

/* SM120 MMA F8F6F4 expects 4-bit E2M1 values in bits [5:2] of each 8-bit container (0b00ABCD00). */
__device__ __forceinline__ uint32_t dsv41_unpack4_e2m1_mxf8f6f4(uint16_t p16) {
  const uint32_t u = static_cast<uint32_t>(p16);
  return ((u & 0x000Fu) << 2) |
         ((u & 0x00F0u) << 6) |
         ((u & 0x0F00u) << 10) |
         ((u & 0xF000u) << 14);
}

/* Native SM120 Blackwell MXFP4 (E2M1) x MXFP8 (E4M3) block-32 UE8M0 Tensor Core MMA (C=0 per K=32 block)!
 * A = 16 output rows x 32 K (E2M1 weight in 8-bit containers), per-row UE8M0 scale in sfa (tidA=0).
 * B = 8 tokens x 32 K (E4M3 activation), per-token UE8M0 scale in sfb (tidB=0). */
template <uint16_t kBid>
__device__ __forceinline__ void dsv41_mxfp4_mma_m16n8k32_c0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr float kZero = 0.0f;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(kZero), "f"(kZero), "f"(kZero), "f"(kZero),
        "r"(sfa), "h"(kBid), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(kBid), "h"(static_cast<uint16_t>(0)));
#else
  d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* ============================================================================
 * 1. Exact DeepSeek-V4.1 Activation Quantization Kernels
 * ============================================================================ */

/* Quarter-warp (8 threads/blk32) vectorized uint2->uint32_t MXFP8 quantizer: 4x wider loads & stores,
 * 4x fewer CTAs, 0-ULP bit-exact with dsv41_act_quant_mxfp8_kernel! */
__launch_bounds__(128)
__global__ void dsv41_act_quant_mxfp8_vec4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t rows,
    int32_t k,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
  const int32_t total = rows * (k >> 5);
  if (blk32 >= total) return;
  const int32_t ql = threadIdx.x & 7;
  const size_t base32 = static_cast<size_t>(blk32) * 32;
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(x_bf16 + base32) + ql);
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
  float am = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o, 8));
  }
  const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
  const float inv = dsv41_ue8m0_to_inv_float(e);
  const uint32_t b0 = dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.x * inv)));
  const uint32_t b1 = dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.y * inv)));
  const uint32_t b2 = dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.x * inv)));
  const uint32_t b3 = dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.y * inv)));
  reinterpret_cast<uint32_t*>(out_fp8 + base32)[ql] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  if (ql == 0) out_ue8m0[blk32] = e;
}

__launch_bounds__(128)
__global__ void dsv41_act_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t rows,
    int32_t k,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int32_t total = rows * (k >> 5);
  if (blk32 >= total) return;
  const int32_t lane = threadIdx.x & 31;
  const size_t idx = static_cast<size_t>(blk32) * 32 + lane;
  const float v = __bfloat162float(__ldg(x_bf16 + idx));
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  }
  const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
  const float inv = dsv41_ue8m0_to_inv_float(e);
  const float scaled = fmaxf(-448.0f, fminf(448.0f, v * inv));
  out_fp8[idx] = dsv41_f32_to_fp8_e4m3(scaled);
  if (lane == 0) out_ue8m0[blk32] = e;
}

/* Quarter-warp (8 threads/blk32) vectorized uint2 in-place MXFP8/FP4 block-32 quant-dequant:
 * 4x wider loads/stores & 4x fewer CTAs, 0-ULP bit-exact with dsv41_act_quant_inplace_b32_kernel! */
__launch_bounds__(128)
__global__ void dsv41_act_quant_inplace_b32_vec4_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    int32_t rows,
    int32_t k,
    int32_t mode) {
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
  const int32_t total = rows * (k >> 5);
  if (blk32 >= total) return;
  const int32_t ql = threadIdx.x & 7;
  uint2* ptr4 = reinterpret_cast<uint2*>(x_bf16 + static_cast<size_t>(blk32) * 32) + ql;
  const uint2 qv = *ptr4;
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
  float am = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o, 8));
  }
  float y0, y1, y2, y3;
  if (mode == 0) {
    const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
    const float s = dsv41_ue8m0_to_float(e);
    const float inv = dsv41_ue8m0_to_inv_float(e);
    y0 = dsv41_fp8_e4m3_to_f32(dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.x * inv)))) * s;
    y1 = dsv41_fp8_e4m3_to_f32(dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.y * inv)))) * s;
    y2 = dsv41_fp8_e4m3_to_f32(dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.x * inv)))) * s;
    y3 = dsv41_fp8_e4m3_to_f32(dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.y * inv)))) * s;
  } else {
    constexpr float kFp4Floor = 6.0f * 1.17549435e-38f;
    const uint8_t e = dsv41_ue8m0_ceil(am, kFp4Floor, 1.0f / 6.0f);
    const float s = dsv41_ue8m0_to_float(e);
    const float inv = dsv41_ue8m0_to_inv_float(e);
    y0 = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, f01.x * inv))) * s;
    y1 = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, f01.y * inv))) * s;
    y2 = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, f23.x * inv))) * s;
    y3 = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, f23.y * inv))) * s;
  }
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0, y1);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(y2, y3);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&b01);
  out.y = *reinterpret_cast<const uint32_t*>(&b23);
  *ptr4 = out;
}

__launch_bounds__(128)
__global__ void dsv41_act_quant_inplace_b32_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    int32_t rows,
    int32_t k,
    int32_t mode) {
  /* mode 0: MXFP8 block-32 UE8M0 (floor 1e-4); mode 2: FP4 block-32 UE8M0 (floor 6*2^-126) */
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int32_t total = rows * (k >> 5);
  if (blk32 >= total) return;
  const int32_t lane = threadIdx.x & 31;
  const size_t idx = static_cast<size_t>(blk32) * 32 + lane;
  const float v = __bfloat162float(x_bf16[idx]);
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  }
  if (mode == 0) {
    const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
    const float s = dsv41_ue8m0_to_float(e);
    const float inv = dsv41_ue8m0_to_inv_float(e);
    const uint8_t q = dsv41_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv)));
    x_bf16[idx] = __float2bfloat16_rn(dsv41_fp8_e4m3_to_f32(q) * s);
  } else {
    constexpr float kFp4Floor = 6.0f * 1.17549435e-38f; /* 6 * 2^-126 */
    const uint8_t e = dsv41_ue8m0_ceil(am, kFp4Floor, 1.0f / 6.0f);
    const float s = dsv41_ue8m0_to_float(e);
    const float inv = dsv41_ue8m0_to_inv_float(e);
    const float q = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, v * inv)));
    x_bf16[idx] = __float2bfloat16_rn(q * s);
  }
}

__launch_bounds__(128)
__global__ void dsv41_act_quant_inplace_fp4_b16_e4m3_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    int32_t rows,
    int32_t k) {
  /* mode 1: FP4 block-16 E4M3 scale (floor 6 * 2^-9 = 0.01171875f) for compressed KV cache */
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk16 = static_cast<int32_t>(blockIdx.x) * 8 + hw;
  const int32_t total = rows * (k >> 4);
  if (blk16 >= total) return;
  const size_t idx = static_cast<size_t>(blk16) * 16 + hlane;
  const float v = __bfloat162float(x_bf16[idx]);
  float am = fabsf(v);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  }
  constexpr float kFloor = 6.0f / 512.0f; /* 6 * 2^-9 */
  const uint8_t s_fp8 = dsv41_f32_to_fp8_e4m3(fmaxf(am, kFloor) * (1.0f / 6.0f));
  const float s = dsv41_fp8_e4m3_to_f32(s_fp8);
  const float q = dsv41_e2m1_round_f32(fmaxf(-6.0f, fminf(6.0f, v / s)));
  x_bf16[idx] = __float2bfloat16_rn(q * s);
}

/* ============================================================================
 * 2. SM120 Native MXFP8 32x32-UE8M0 GEMM (0-ULP M-invariant for ALL M >= 1!)
 *    Supports standard linear (o_groups == 1) AND grouped wo_a (o_groups > 1)!
 * ============================================================================ */

template <int kSplitK, bool kGrouped, int kMBlocks = 1>
__launch_bounds__(kSplitK * 32, (kSplitK <= 4 ? 4 : 2))
__global__ void dsv41_fp8_b32_gemm_sm120_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_ue8m0,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t a_row_stride,
    int32_t a_scale_stride,
    int32_t group_out_rows,
    float beta,
    __nv_bfloat16* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * (8 * kMBlocks);
  if (n0 >= n || m0 >= m) return;

  const int32_t grp = kGrouped ? (n0 / group_out_rows) : 0;
  const int32_t a_col_off = kGrouped ? (grp * k) : 0;
  const int32_t a_sc_off = kGrouped ? (grp * (k >> 5)) : 0;

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kSplitK * 2 * kStageBytes];
  uint8_t* my_sw0 = smem_w + warp * (2 * kStageBytes);

  const int32_t k_chunks = k >> 7;
  const int32_t c_per_w = (k_chunks + kSplitK - 1) / kSplitK;
  const int32_t c_beg = warp * c_per_w;
  const int32_t c_end = min(k_chunks, c_beg + c_per_w);
  const int32_t k_blk32 = k >> 5;
  const int32_t b_scale_row = n0 >> 5; /* All 16 rows n0..n0+15 belong to the same 32-row scale tile! */
  const uint8_t* b_sc_row = b_ue8m0 + static_cast<size_t>(b_scale_row) * k_blk32;

  float d0[kMBlocks], d1[kMBlocks], d2[kMBlocks], d3[kMBlocks];
  bool valid_tok[kMBlocks];
  const uint8_t* a_tok[kMBlocks];
  const uint8_t* a_sc[kMBlocks];
#pragma unroll
  for (int mb = 0; mb < kMBlocks; ++mb) {
    d0[mb] = 0.0f; d1[mb] = 0.0f; d2[mb] = 0.0f; d3[mb] = 0.0f;
    const int32_t tok = m0 + mb * 8 + groupID;
    valid_tok[mb] = (tok < m);
    a_tok[mb] = a_fp8 + static_cast<size_t>(valid_tok[mb] ? tok : 0) * a_row_stride + a_col_off + tid_g * 4;
    a_sc[mb] = a_ue8m0 + static_cast<size_t>(valid_tok[mb] ? tok : 0) * a_scale_stride + a_sc_off;
  }

  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_sw0 + stage * kStageBytes;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int32_t r = ri * 4 + load_r;
      const int32_t gr = n0 + r;
      if (gr < n) {
        dsv41_cp_async_cg_16(dst + r * kPadded + load_u4 * 16,
                             b_fp8 + static_cast<size_t>(gr) * k + k0 + load_u4 * 16);
      }
    }
    dsv41_cp_async_commit();
  };

  if (c_beg < c_end) issue_w(0, c_beg);
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int stage = (c - c_beg) & 1;
    const bool has_next = (c + 1 < c_end);
    if (has_next) issue_w(stage ^ 1, c + 1);

    const uint32_t b_sc4 = __ldg(reinterpret_cast<const uint32_t*>(b_sc_row + c * 4));
    const uint32_t sfa0 = (b_sc4 & 0xFFu) * 0x01010101u;
    const uint32_t sfa1 = ((b_sc4 >> 8) & 0xFFu) * 0x01010101u;
    const uint32_t sfa2 = ((b_sc4 >> 16) & 0xFFu) * 0x01010101u;
    const uint32_t sfa3 = ((b_sc4 >> 24) & 0xFFu) * 0x01010101u;

    if (has_next) dsv41_cp_async_wait<1>(); else dsv41_cp_async_wait<0>();
    __syncwarp();

    const uint8_t* sw = my_sw0 + stage * kStageBytes;
    const uint8_t* w0 = sw + groupID * kPadded + tid_g * 4;
    const uint8_t* w1 = sw + (groupID + 8) * kPadded + tid_g * 4;

    /* Load weight fragments once per K=32 sub-block and reuse across all kMBlocks (4x weight reuse in prefill!). */
    const uint32_t wa0_0 = *reinterpret_cast<const uint32_t*>(w0 + 0);
    const uint32_t wa1_0 = *reinterpret_cast<const uint32_t*>(w1 + 0);
    const uint32_t wa2_0 = *reinterpret_cast<const uint32_t*>(w0 + 16);
    const uint32_t wa3_0 = *reinterpret_cast<const uint32_t*>(w1 + 16);

    const uint32_t wa0_1 = *reinterpret_cast<const uint32_t*>(w0 + 32);
    const uint32_t wa1_1 = *reinterpret_cast<const uint32_t*>(w1 + 32);
    const uint32_t wa2_1 = *reinterpret_cast<const uint32_t*>(w0 + 48);
    const uint32_t wa3_1 = *reinterpret_cast<const uint32_t*>(w1 + 48);

    const uint32_t wa0_2 = *reinterpret_cast<const uint32_t*>(w0 + 64);
    const uint32_t wa1_2 = *reinterpret_cast<const uint32_t*>(w1 + 64);
    const uint32_t wa2_2 = *reinterpret_cast<const uint32_t*>(w0 + 80);
    const uint32_t wa3_2 = *reinterpret_cast<const uint32_t*>(w1 + 80);

    const uint32_t wa0_3 = *reinterpret_cast<const uint32_t*>(w0 + 96);
    const uint32_t wa1_3 = *reinterpret_cast<const uint32_t*>(w1 + 96);
    const uint32_t wa2_3 = *reinterpret_cast<const uint32_t*>(w0 + 112);
    const uint32_t wa3_3 = *reinterpret_cast<const uint32_t*>(w1 + 112);

#pragma unroll
    for (int mb = 0; mb < kMBlocks; ++mb) {
      const uint32_t sfb = (valid_tok[mb] && tid_g == 0)
                               ? __ldg(reinterpret_cast<const uint32_t*>(a_sc[mb] + c * 4))
                               : 0u;
      const uint8_t* ap = a_tok[mb] + (c << 7);
      const uint32_t b0_0 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 0)) : 0u;
      const uint32_t b1_0 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 16)) : 0u;
      const uint32_t b0_1 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 32)) : 0u;
      const uint32_t b1_1 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 48)) : 0u;
      const uint32_t b0_2 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 64)) : 0u;
      const uint32_t b1_2 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 80)) : 0u;
      const uint32_t b0_3 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 96)) : 0u;
      const uint32_t b1_3 = valid_tok[mb] ? __ldg(reinterpret_cast<const uint32_t*>(ap + 112)) : 0u;

      dsv41_mxfp8_mma_m16n8k32<0>(d0[mb], d1[mb], d2[mb], d3[mb],
          wa0_0, wa1_0, wa2_0, wa3_0, b0_0, b1_0, sfa0, sfb);
      dsv41_mxfp8_mma_m16n8k32<1>(d0[mb], d1[mb], d2[mb], d3[mb],
          wa0_1, wa1_1, wa2_1, wa3_1, b0_1, b1_1, sfa1, sfb);
      dsv41_mxfp8_mma_m16n8k32<2>(d0[mb], d1[mb], d2[mb], d3[mb],
          wa0_2, wa1_2, wa2_2, wa3_2, b0_2, b1_2, sfa2, sfb);
      dsv41_mxfp8_mma_m16n8k32<3>(d0[mb], d1[mb], d2[mb], d3[mb],
          wa0_3, wa1_3, wa2_3, wa3_3, b0_3, b1_3, sfa3, sfb);
    }
  }

  float* red = reinterpret_cast<float*>(smem_w);
  float* my_red = red + warp * 128;
#pragma unroll
  for (int mb = 0; mb < kMBlocks; ++mb) {
    __syncthreads();
    my_red[groupID * 8 + tid_g * 2 + 0] = d0[mb];
    my_red[groupID * 8 + tid_g * 2 + 1] = d1[mb];
    my_red[(groupID + 8) * 8 + tid_g * 2 + 0] = d2[mb];
    my_red[(groupID + 8) * 8 + tid_g * 2 + 1] = d3[mb];
    __syncthreads();

    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < 128; idx += kSplitK * 32) {
      const int32_t r = idx >> 3;
      const int32_t t = idx & 7;
      const int32_t gr = n0 + r;
      const int32_t gt = m0 + mb * 8 + t;
      if (gr < n && gt < m) {
        float sum = 0.0f;
        if constexpr (kSplitK == 2) {
          sum = red[idx] + red[128 + idx];
        } else if constexpr (kSplitK == 4) {
          sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
        } else if constexpr (kSplitK == 8) {
          const float s0 = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
          const float s1 = (red[512 + idx] + red[640 + idx]) + (red[768 + idx] + red[896 + idx]);
          sum = s0 + s1;
        }
        const size_t out_idx = static_cast<size_t>(gt) * n + gr;
        if (beta != 0.0f) sum = fmaf(beta, __bfloat162float(d_out[out_idx]), sum);
        d_out[out_idx] = __float2bfloat16_rn(sum);
      }
    }
  }
}

/* Fallback generic MXFP8 32x32 GEMM when k is multiple of 32 but not 128 (rare / synthetic tests). */
__launch_bounds__(128)
__global__ void dsv41_fp8_b32_gemm_generic_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_ue8m0,
    int32_t m,
    int32_t n,
    int32_t k,
    float beta,
    __nv_bfloat16* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (r >= n || t >= m) return;
  const int32_t k_blk32 = k >> 5;
  const uint8_t* a_row = a_fp8 + static_cast<size_t>(t) * k;
  const uint8_t* a_sc = a_ue8m0 + static_cast<size_t>(t) * k_blk32;
  const uint8_t* b_row = b_fp8 + static_cast<size_t>(r) * k;
  const uint8_t* b_sc = b_ue8m0 + static_cast<size_t>(r >> 5) * k_blk32;

  float acc = 0.0f;
  for (int32_t bk = 0; bk < k_blk32; ++bk) {
    const float prod = dsv41_fp8_e4m3_to_f32(__ldg(a_row + bk * 32 + lane)) *
                       dsv41_fp8_e4m3_to_f32(__ldg(b_row + bk * 32 + lane));
    float bsum = prod;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, o);
    if (lane == 0) {
      acc += bsum * dsv41_ue8m0_to_float(__ldg(a_sc + bk)) * dsv41_ue8m0_to_float(__ldg(b_sc + bk));
    }
  }
  if (lane == 0) {
    const size_t out_idx = static_cast<size_t>(t) * n + r;
    if (beta != 0.0f) acc = fmaf(beta, __bfloat162float(d_out[out_idx]), acc);
    d_out[out_idx] = __float2bfloat16_rn(acc);
  }
}

/* ============================================================================
 * 3. Native SM120 MXFP4 Routed MoE Kernels (E2M1 + UE8M0 block-32, weights before w2)
 * ============================================================================ */

struct Mxfp4GroupDesc {
  const uint8_t* w1_fp4;
  const uint8_t* w1_scale;
  const uint8_t* w3_fp4;
  const uint8_t* w3_scale;
  const uint8_t* w2_fp4;
  const uint8_t* w2_scale;
  int32_t assign_start;
  int32_t count;
};

struct Mxfp4RingSlot {
  uint8_t* d_blob = nullptr;
  uint8_t* d_mapped_blob = nullptr;
  uint8_t* h_blob = nullptr;
  size_t cap_bytes = 0;
};

struct Mxfp4Ring {
  static constexpr int kSlots = 512;
  Mxfp4RingSlot slots[kSlots];
  std::atomic<uint32_t> cursor{0};
  std::mutex mu;

  Mxfp4RingSlot* acquire(size_t need_bytes) {
    const uint32_t idx = cursor.fetch_add(1, std::memory_order_relaxed) % kSlots;
    Mxfp4RingSlot& s = slots[idx];
    if (s.cap_bytes < need_bytes) {
      std::lock_guard<std::mutex> lk(mu);
      if (s.cap_bytes < need_bytes) {
        if (s.d_blob) cudaFree(s.d_blob);
        if (s.h_blob) cudaFreeHost(s.h_blob);
        s.d_blob = nullptr;
        s.d_mapped_blob = nullptr;
        s.h_blob = nullptr;
        const size_t cap = std::max<size_t>((need_bytes + 4095u) & ~size_t(4095u), 16384u);
        /* Always use Pinned Host WC + Device VRAM (NEVER WSL2 uncached UVA mapped host memory: +50 us/kernel!).
         * Hot B=1 waves (ng<=48, assigns<=64) bypass Mxfp4Ring completely via __grid_constant__ inline const-mem! */
        if (cudaMalloc(&s.d_blob, cap) != cudaSuccess ||
            cudaHostAlloc(&s.h_blob, cap, cudaHostAllocWriteCombined) != cudaSuccess) {
          if (s.d_blob) { cudaFree(s.d_blob); s.d_blob = nullptr; }
          if (s.h_blob) { cudaFreeHost(s.h_blob); s.h_blob = nullptr; }
          s.cap_bytes = 0;
          return nullptr;
        }
        s.cap_bytes = cap;
      }
    }
    return &s;
  }

  void release_all() {
    std::lock_guard<std::mutex> lk(mu);
    for (auto& s : slots) {
      if (s.d_blob) cudaFree(s.d_blob);
      if (s.h_blob) cudaFreeHost(s.h_blob);
      s.d_blob = nullptr;
      s.d_mapped_blob = nullptr;
      s.h_blob = nullptr;
      s.cap_bytes = 0;
    }
    cursor.store(0, std::memory_order_relaxed);
    clear_cuda_err();
  }
};

Mxfp4Ring& mxfp4_ring() {
  static Mxfp4Ring ring;
  return ring;
}

}  // namespace

namespace loom_kernel_cuda {

void release_dsv41_quant_scratch() {
  mxfp4_ring().release_all();
}

}  // namespace loom_kernel_cuda

namespace {

/* Exact hardware-unpacked 32-element FP8(E4M3) x FP4(E2M1) dot product (100% 0-ULP bit-exact!):
 *   - Every finite FP8 E4M3 value (4b mantissa, e in [-9..+8]) and FP4 E2M1 value (2b mantissa,
 *     e in [-1..+2]) converts bit-exactly into FP16 via hardware cvt.rn.f16x2.{e4m3x2,e2m1x2}.
 *   - Every product a_i * w_i has 6 mantissa bits (<= 11b FP16) and exponent in [-10..+11] (normal
 *     FP16, max 2688 << 65504), so __hmul2(a_h2, w_h2) is 100% exact!
 *   - Every 4-element sum q = (p0 + p1) + (p2 + p3) has MSB <= 2^12 whenever any term has LSB 2^-10
 *     (3 * 2688 = 8064 < 2^13 => <= 23 bits <= 24b FP32), so q is exact in FP32 and q * 1024.0f is
 *     an exact integer in [-11010048, +11010048] (< 2^24) -> __float2int_rn(q * 1024.0f) is exact!
 *   - Summing 8 exact int32s yields the exact 32-element dot product in [-88M, +88M] (< 2^27),
 *     combined with power-of-2 scale 2^(sw+sa-264) in 1 single FP64 FMA per 32 elements! */
/* Zero-FP64 Double-Single (48-bit mantissa) exact accumulation on RTX 5090 (avoids 1/64-rate FP64 pipe!):
 *   - Every exact 32-element dot product |dg_i32| <= 88,080,384 (< 2^27) splits losslessly into
 *     lo_i = dg & 0xFF (8 bits) and hi_i = dg - lo_i (<= 19 significant bits), both 100% exact in FP32.
 *   - Scaling by exact power-of-2 2^(sw + sa - 264) only adjusts exponent bits (0 rounding).
 *   - Knuth TwoSum (__fadd_rn / __fsub_rn) maintains 48-bit mantissa precision at 64x FP64 pipe rate! */
__device__ __forceinline__ void ds_add_pair(float& hi, float& lo, float x_hi, float x_lo) {
  const float s = __fadd_rn(hi, x_hi);
  const float v = __fsub_rn(s, hi);
  const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x_hi, v));
  const float t = __fadd_rn(lo, __fadd_rn(e, x_lo));
  hi = __fadd_rn(s, t);
  lo = __fsub_rn(t, __fsub_rn(hi, s));
}

__device__ __forceinline__ void ds_accum_i32_pow2_m10(
    float& acc_hi, float& acc_lo, int32_t d_i32, uint8_t sw, uint8_t sa) {
  if (d_i32 == 0 || sw == 0u || sa == 0u || sw == 255u || sa == 255u) return;
  const int32_t lo_i = d_i32 & 0xFF;
  const int32_t hi_i = d_i32 - lo_i;
  float x_hi = __int2float_rn(hi_i);
  float x_lo = __int2float_rn(lo_i);
  const int32_t e_u = static_cast<int32_t>(sw) + static_cast<int32_t>(sa) - 137; /* biased by +127 for 2^(sw+sa-264) */
  if (e_u >= 1 && e_u <= 225) {
    const float sc = __uint_as_float(static_cast<uint32_t>(e_u) << 23);
    x_hi = __fmul_rn(x_hi, sc);
    x_lo = __fmul_rn(x_lo, sc);
  } else if (e_u < 1) {
    /* Subnormal scale (sw+sa-264 < -126): shift by 2^-126 first so hi_i * 2^e remains normal when possible. */
    const int32_t e2 = e_u + 126;
    if (e2 < -24) return;
    constexpr float kPowM126 = 1.1754943508222875e-38f;
    const float sc2 = (e2 >= 1) ? __uint_as_float(static_cast<uint32_t>(e2) << 23)
                                : __uint_as_float(1u << (23 + e2));
    x_hi = __fmul_rn(__fmul_rn(x_hi, kPowM126), sc2);
    x_lo = __fmul_rn(__fmul_rn(x_lo, kPowM126), sc2);
  } else {
    const int32_t e_lo = e_u - 127;
    constexpr float kPowP127 = 1.7014118346046923e+38f;
    const float sc2 = __uint_as_float(static_cast<uint32_t>(min(e_lo + 127, 254)) << 23);
    x_hi = __fmul_rn(__fmul_rn(x_hi, sc2), kPowP127);
    x_lo = __fmul_rn(__fmul_rn(x_lo, sc2), kPowP127);
  }
  ds_add_pair(acc_hi, acc_lo, x_hi, x_lo);
}

__device__ __forceinline__ int32_t dsv41_fp8_e4m3_to_i32_x512(uint8_t u) {
  const uint32_t abs_u = static_cast<uint32_t>(u & 0x7Fu);
  if (abs_u == 0x7Fu) return 0; /* OCP E4M3FN NaN -> 0 (matches CPU g_fp8_e4m3_lut) */
  const uint32_t e = abs_u >> 3;
  const uint32_t m = abs_u & 7u;
  const int32_t mag = (e == 0u) ? static_cast<int32_t>(m)
                                : static_cast<int32_t>((8u | m) << (e - 1u));
  return (u & 0x80u) ? -mag : mag;
}

/* Unpack 4 packed FP4 E2M1 nibbles (in p16) -> 4 signed int8_t values w*2 in [-12, +12], 0 carry on -0.0. */
__device__ __forceinline__ uint32_t dsv41_unpack4_e2m1_x2_s8(uint16_t p16) {
  const uint32_t sel_mag = static_cast<uint32_t>(p16 & 0x7777u);
  const uint32_t pos4 = __byte_perm(0x03020100u, 0x0C080604u, sel_mag);
  const uint32_t neg4 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel_mag);
  const uint32_t smask = __byte_perm(0x0000FF00u, 0u, static_cast<uint32_t>((p16 >> 3) & 0x1111u));
  return (pos4 & ~smask) | (neg4 & smask);
}

__device__ __forceinline__ int32_t dsv41_dp4a_u8_s8(uint32_t a_u8x4, uint32_t w_s8x4, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t res;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a_u8x4), "r"(w_s8x4), "r"(acc));
  return res;
#else
  int32_t res = acc;
  for (int i = 0; i < 4; ++i) {
    const int32_t ai = static_cast<int32_t>((a_u8x4 >> (i * 8)) & 0xFFu);
    const int32_t wi = static_cast<int32_t>(static_cast<int8_t>((w_s8x4 >> (i * 8)) & 0xFFu));
    res += ai * wi;
  }
  return res;
#endif
}

__device__ __forceinline__ int32_t dsv41_dp4a_s8_s8(uint32_t a_s8x4, uint32_t w_s8x4, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t res;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a_s8x4), "r"(w_s8x4), "r"(acc));
  return res;
#else
  int32_t res = acc;
  for (int i = 0; i < 4; ++i) {
    const int32_t ai = static_cast<int32_t>(static_cast<int8_t>((a_s8x4 >> (i * 8)) & 0xFFu));
    const int32_t wi = static_cast<int32_t>(static_cast<int8_t>((w_s8x4 >> (i * 8)) & 0xFFu));
    res += ai * wi;
  }
  return res;
#endif
}

__device__ __forceinline__ void dsv41_pack_a_fp8_quad_to_dp4a(
    uint32_t a4, uint32_t& lo4, uint32_t& mid4, uint32_t& hi4) {
  const uint32_t u0 = static_cast<uint32_t>(dsv41_fp8_e4m3_to_i32_x512(static_cast<uint8_t>(a4)));
  const uint32_t u1 = static_cast<uint32_t>(dsv41_fp8_e4m3_to_i32_x512(static_cast<uint8_t>(a4 >> 8)));
  const uint32_t u2 = static_cast<uint32_t>(dsv41_fp8_e4m3_to_i32_x512(static_cast<uint8_t>(a4 >> 16)));
  const uint32_t u3 = static_cast<uint32_t>(dsv41_fp8_e4m3_to_i32_x512(static_cast<uint8_t>(a4 >> 24)));
  lo4  = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24);
  mid4 = ((u0 >> 8) & 0xFFu) | (((u1 >> 8) & 0xFFu) << 8) | (((u2 >> 8) & 0xFFu) << 16) | (((u3 >> 8) & 0xFFu) << 24);
  hi4  = ((u0 >> 16) & 0xFFu) | (((u1 >> 16) & 0xFFu) << 8) | (((u2 >> 16) & 0xFFu) << 16) | (((u3 >> 16) & 0xFFu) << 24);
}

__device__ __forceinline__ void dsv41_unpack_w_u4_to_w4(uint4 w_u4, uint32_t w4[8]) {
  w4[0] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.x));
  w4[1] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.x >> 16));
  w4[2] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.y));
  w4[3] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.y >> 16));
  w4[4] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.z));
  w4[5] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.z >> 16));
  w4[6] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.w));
  w4[7] = dsv41_unpack4_e2m1_x2_s8(static_cast<uint16_t>(w_u4.w >> 16));
}

__device__ __forceinline__ int32_t dsv41_dot32_w4_dp4a(
    const uint32_t w4[8],
    const uint32_t* __restrict__ a_lo,
    const uint32_t* __restrict__ a_mid,
    const uint32_t* __restrict__ a_hi) {
  const uint4 lo0 = *reinterpret_cast<const uint4*>(a_lo + 0);
  const uint4 lo1 = *reinterpret_cast<const uint4*>(a_lo + 4);
  const uint4 md0 = *reinterpret_cast<const uint4*>(a_mid + 0);
  const uint4 md1 = *reinterpret_cast<const uint4*>(a_mid + 4);
  const uint4 hi0 = *reinterpret_cast<const uint4*>(a_hi + 0);
  const uint4 hi1 = *reinterpret_cast<const uint4*>(a_hi + 4);
  int32_t s_lo = 0, s_mid = 0, s_hi = 0;
  s_lo = dsv41_dp4a_u8_s8(lo0.x, w4[0], s_lo); s_mid = dsv41_dp4a_u8_s8(md0.x, w4[0], s_mid); s_hi = dsv41_dp4a_s8_s8(hi0.x, w4[0], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo0.y, w4[1], s_lo); s_mid = dsv41_dp4a_u8_s8(md0.y, w4[1], s_mid); s_hi = dsv41_dp4a_s8_s8(hi0.y, w4[1], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo0.z, w4[2], s_lo); s_mid = dsv41_dp4a_u8_s8(md0.z, w4[2], s_mid); s_hi = dsv41_dp4a_s8_s8(hi0.z, w4[2], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo0.w, w4[3], s_lo); s_mid = dsv41_dp4a_u8_s8(md0.w, w4[3], s_mid); s_hi = dsv41_dp4a_s8_s8(hi0.w, w4[3], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo1.x, w4[4], s_lo); s_mid = dsv41_dp4a_u8_s8(md1.x, w4[4], s_mid); s_hi = dsv41_dp4a_s8_s8(hi1.x, w4[4], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo1.y, w4[5], s_lo); s_mid = dsv41_dp4a_u8_s8(md1.y, w4[5], s_mid); s_hi = dsv41_dp4a_s8_s8(hi1.y, w4[5], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo1.z, w4[6], s_lo); s_mid = dsv41_dp4a_u8_s8(md1.z, w4[6], s_mid); s_hi = dsv41_dp4a_s8_s8(hi1.z, w4[6], s_hi);
  s_lo = dsv41_dp4a_u8_s8(lo1.w, w4[7], s_lo); s_mid = dsv41_dp4a_u8_s8(md1.w, w4[7], s_mid); s_hi = dsv41_dp4a_s8_s8(hi1.w, w4[7], s_hi);
  return static_cast<int32_t>(static_cast<uint32_t>(s_lo) +
                              (static_cast<uint32_t>(s_mid) << 8) +
                              (static_cast<uint32_t>(s_hi) << 16));
}

/* Branchless INT32 bit-construction of exact double(d_i32) * 2^(sw + sa - 264):
 *   - Eliminates BOTH I2F.F64 and DMUL from SM120's 1/64-rate FP64 pipe (leaving ONLY 1 DADD/block!).
 *   - Exact for all |d_i32| <= 88,080,384 (< 2^27) and sw, sa in [0..255] (0/255 -> +0.0).
 *   - Biased FP64 exponent = sw + sa + 790 - clz(|d|) in [761, 1293] (always normal IEEE-754 FP64). */
__device__ __forceinline__ double f64_term_i32_pow2_m10_fast(int32_t d_i32, uint8_t sw, uint8_t sa) {
  const uint32_t nonzero =
      static_cast<uint32_t>((d_i32 != 0) & (sw != 0u) & (sa != 0u) & (sw != 255u) & (sa != 255u));
  const uint32_t mask = 0u - nonzero;
  const uint32_t sign = static_cast<uint32_t>(d_i32) & 0x80000000u;
  const uint32_t mag = static_cast<uint32_t>(d_i32 < 0 ? -d_i32 : d_i32);
  const uint32_t lz = static_cast<uint32_t>(__clz(static_cast<int>(mag | 1u)));
  const uint32_t norm = mag << lz;
  const uint32_t exp = static_cast<uint32_t>(sw) + static_cast<uint32_t>(sa) + 790u - lz;
  const uint32_t hi = (sign | (exp << 20) | ((norm >> 11) & 0x000FFFFFu)) & mask;
  const uint32_t lo = (norm << 21) & mask;
  return __hiloint2double(static_cast<int>(hi), static_cast<int>(lo));
}

__device__ __forceinline__ float warp_sum_ds(float hi, float lo) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float o_hi = __shfl_down_sync(0xFFFFFFFFu, hi, o);
    const float o_lo = __shfl_down_sync(0xFFFFFFFFu, lo, o);
    ds_add_pair(hi, lo, o_hi, o_lo);
  }
  return __fadd_rn(hi, lo);
}

/* Exact low-register 32-element FP8(E4M3) x FP4(E2M1) dot product (100% 0-ULP bit-exact!):
 *   - Every FP4 E2M1 value w_i in {0, +-0.5..+-6} scales EXACTLY in FP16 by 1024 -> {0, +-512..+-6144}.
 *   - Every finite FP8 E4M3 value a_i is an exact multiple of 2^-9 (|a_i| <= 448), so each product
 *     a_i * (1024 * w_i) is an exact integer in [-2,752,512, +2,752,512].
 *   - Any 4-term FFMA sum stays in [-11,010,048, +11,010,048] (< 2^24), hence 100% exact in FP32!
 *   - Unpacks only 4 weights at a time (8 live floats vs 32 half2 regs) while reusing them across
 *     all kTileM tokens (up to 6 -> eliminates 2x GDDR7 weight reload on T=5..6 hot L1 experts!). */
__device__ __forceinline__ void unpack_fp4x4_x1024_f4(
    uint16_t p16, float& w0, float& w1, float& w2, float& w3) {
  const __half2 h1024 = __float2half2_rn(1024.0f);
  const float2 lo = __half22float2(__hmul2(dsv41_fp4x2_to_h2(static_cast<uint8_t>(p16)), h1024));
  const float2 hi = __half22float2(__hmul2(dsv41_fp4x2_to_h2(static_cast<uint8_t>(p16 >> 8)), h1024));
  w0 = lo.x;
  w1 = lo.y;
  w2 = hi.x;
  w3 = hi.y;
}

__device__ __forceinline__ void dot4_fp8_x_f4_dual_i32(
    uint32_t a_u32,
    float w0_0, float w0_1, float w0_2, float w0_3,
    float w1_0, float w1_1, float w1_2, float w1_3,
    int32_t& s0, int32_t& s1) {
  const float2 a01 = __half22float2(dsv41_fp8x2_to_h2(static_cast<uint16_t>(a_u32)));
  const float2 a23 = __half22float2(dsv41_fp8x2_to_h2(static_cast<uint16_t>(a_u32 >> 16)));
  const float q0 = fmaf(a23.y, w0_3, fmaf(a23.x, w0_2, fmaf(a01.y, w0_1, a01.x * w0_0)));
  const float q1 = fmaf(a23.y, w1_3, fmaf(a23.x, w1_2, fmaf(a01.y, w1_1, a01.x * w1_0)));
  s0 += __float2int_rn(q0);
  s1 += __float2int_rn(q1);
}

template <int kTileM>
__device__ __forceinline__ void dot32_u4_dual_mt_i32(
    uint4 w0_u4,
    uint4 w1_u4,
    const uint8_t* __restrict__ a_fp8,
    const int32_t row_ids[kTileM],
    int32_t row_stride,
    int32_t b,
    int32_t chunk,
    int32_t s0[kTileM],
    int32_t s1[kTileM]) {
  const uint32_t w0_words[4] = {w0_u4.x, w0_u4.y, w0_u4.z, w0_u4.w};
  const uint32_t w1_words[4] = {w1_u4.x, w1_u4.y, w1_u4.z, w1_u4.w};
  const size_t b_off = static_cast<size_t>(b) * 32;
#pragma unroll
  for (int t = 0; t < kTileM; ++t) {
    s0[t] = 0;
    s1[t] = 0;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3;
    uint32_t a_hi[kTileM];
    unpack_fp4x4_x1024_f4(static_cast<uint16_t>(w0_words[q]), w0_0, w0_1, w0_2, w0_3);
    unpack_fp4x4_x1024_f4(static_cast<uint16_t>(w1_words[q]), w1_0, w1_1, w1_2, w1_3);
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      if (t < chunk) {
        const uint2* ap = reinterpret_cast<const uint2*>(
            a_fp8 + static_cast<size_t>(row_ids[t]) * row_stride + b_off);
        const uint2 a8 = __ldg(ap + q);
        a_hi[t] = a8.y;
        dot4_fp8_x_f4_dual_i32(a8.x, w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3, s0[t], s1[t]);
      }
    }
    unpack_fp4x4_x1024_f4(static_cast<uint16_t>(w0_words[q] >> 16), w0_0, w0_1, w0_2, w0_3);
    unpack_fp4x4_x1024_f4(static_cast<uint16_t>(w1_words[q] >> 16), w1_0, w1_1, w1_2, w1_3);
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      if (t < chunk) {
        dot4_fp8_x_f4_dual_i32(a_hi[t], w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3, s0[t], s1[t]);
      }
    }
  }
}

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(limit, u));
  }
  const double gd = static_cast<double>(g);
  const double ud = static_cast<double>(u);
  return static_cast<float>((gd / (1.0 + exp(-gd))) * ud);
}

/* Fast non-strict Double-Single MXFP4 Gate (w1) + Up (w3) + Clamped SwiGLU * routing_weight (scalar fallback). */
template <int kTileM, int kMinBlocks>
__launch_bounds__(128, kMinBlocks)
__global__ void dsv41_mxfp4_gate_up_swiglu_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_tok,
    const float* __restrict__ assign_weight,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16) {
  const int32_t g = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= inter_dim) return;

  const Mxfp4GroupDesc desc = groups[g];
  const int32_t k_blks = hidden_dim >> 5;
  const uint4* w1_row = reinterpret_cast<const uint4*>(desc.w1_fp4 + static_cast<size_t>(row) * (hidden_dim >> 1));
  const uint8_t* s1_row = desc.w1_scale + static_cast<size_t>(row) * k_blks;
  const uint4* w3_row = reinterpret_cast<const uint4*>(desc.w3_fp4 + static_cast<size_t>(row) * (hidden_dim >> 1));
  const uint8_t* s3_row = desc.w3_scale + static_cast<size_t>(row) * k_blks;

  for (int32_t off = 0; off < desc.count; off += kTileM) {
    const int32_t chunk = (kTileM == 1) ? 1 : min(kTileM, desc.count - off);
    int32_t toks[kTileM];
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      toks[t] = (t < chunk) ? __ldg(assign_tok + desc.assign_start + off + t) : 0;
    }

    float acc_g_hi[kTileM], acc_g_lo[kTileM];
    float acc_u_hi[kTileM], acc_u_lo[kTileM];
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      acc_g_hi[t] = 0.0f;
      acc_g_lo[t] = 0.0f;
      acc_u_hi[t] = 0.0f;
      acc_u_lo[t] = 0.0f;
    }

    for (int32_t b = lane; b < k_blks; b += 32) {
      const uint4 gw = __ldg(w1_row + b);
      const uint4 uw = __ldg(w3_row + b);
      const uint8_t gs_u8 = __ldg(s1_row + b);
      const uint8_t us_u8 = __ldg(s3_row + b);
      int32_t dg_i32[kTileM], du_i32[kTileM];
      dot32_u4_dual_mt_i32<kTileM>(gw, uw, a_fp8, toks, hidden_dim, b, chunk, dg_i32, du_i32);
#pragma unroll
      for (int t = 0; t < kTileM; ++t) {
        if (t < chunk) {
          const uint8_t as_u8 = __ldg(a_ue8m0 + static_cast<size_t>(toks[t]) * k_blks + b);
          ds_accum_i32_pow2_m10(acc_g_hi[t], acc_g_lo[t], dg_i32[t], gs_u8, as_u8);
          ds_accum_i32_pow2_m10(acc_u_hi[t], acc_u_lo[t], du_i32[t], us_u8, as_u8);
        }
      }
    }

#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      if (t < chunk) {
        const float sg = warp_sum_ds(acc_g_hi[t], acc_g_lo[t]);
        const float su = warp_sum_ds(acc_u_hi[t], acc_u_lo[t]);
        if (lane == 0) {
          const int32_t aidx = desc.assign_start + off + t;
          const float g_bf = __bfloat162float(__float2bfloat16_rn(sg));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(su));
          const float w = __ldg(assign_weight + aidx);
          const float mid = clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w;
          out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + row] = __float2bfloat16_rn(mid);
        }
      }
    }
  }
}

/* Fast 7-op TwoSum accumulation + periodic 6-op TwoSum renormalization (once per K=128 = 4 blocks):
 * preserves full 48-bit Double-Single precision even across 2^30 catastrophic cancellation while
 * cutting inner-loop FP32 ALU instructions by 29%! */
__device__ __forceinline__ void ds_add_f32_fast(float& hi, float& lo, float x) {
  const float s = __fadd_rn(hi, x);
  const float v = __fsub_rn(s, hi);
  const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x, v));
  hi = s;
  lo = __fadd_rn(lo, e);
}

__device__ __forceinline__ void ds_renorm_f32(float& hi, float& lo) {
  const float h = __fadd_rn(hi, lo);
  const float v = __fsub_rn(h, hi);
  lo = __fadd_rn(__fsub_rn(hi, __fsub_rn(h, v)), __fsub_rn(lo, v));
  hi = h;
}

__device__ __forceinline__ void ds_add_pair_strict(float& hi, float& lo, float x_hi, float x_lo) {
  const float s = __fadd_rn(hi, x_hi);
  const float v = __fsub_rn(s, hi);
  const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x_hi, v));
  const float t = __fadd_rn(lo, __fadd_rn(e, x_lo));
  const float h = __fadd_rn(s, t);
  const float v2 = __fsub_rn(h, s);
  hi = h;
  lo = __fadd_rn(__fsub_rn(s, __fsub_rn(h, v2)), __fsub_rn(t, v2));
}

static constexpr int32_t kMaxInlineMxfp4Groups = 48;
static constexpr int32_t kMaxInlineMxfp4Assigns = 64;

struct Mxfp4InlineGuGroup {
  const uint8_t* w1_fp4;
  const uint8_t* w1_scale;
  const uint8_t* w3_fp4;
  const uint8_t* w3_scale;
  int16_t assign_start;
  int16_t count;
};

struct Mxfp4InlineGuMeta {
  Mxfp4InlineGuGroup g[kMaxInlineMxfp4Groups];
  int16_t tok[kMaxInlineMxfp4Assigns];
  float weight[kMaxInlineMxfp4Assigns];
};

struct Mxfp4InlineDnGroup {
  const uint8_t* w2_fp4;
  const uint8_t* w2_scale;
  int16_t assign_start;
  int16_t count;
};

struct Mxfp4InlineDnMeta {
  Mxfp4InlineDnGroup g[kMaxInlineMxfp4Groups];
  int16_t slot[kMaxInlineMxfp4Assigns];
};

template <int kSub>
__device__ __forceinline__ void dsv41_mxfp4_mma_step(
    const uint8_t* w_r0, const uint8_t* w_r1, int off,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb,
    float& t0, float& t1, float& t2, float& t3) {
  dsv41_mxfp4_mma_m16n8k32_c0<kSub>(
      t0, t1, t2, t3,
      dsv41_unpack4_e2m1_mxf8f6f4(*reinterpret_cast<const uint16_t*>(w_r0 + off)),
      dsv41_unpack4_e2m1_mxf8f6f4(*reinterpret_cast<const uint16_t*>(w_r1 + off)),
      dsv41_unpack4_e2m1_mxf8f6f4(*reinterpret_cast<const uint16_t*>(w_r0 + off + 8)),
      dsv41_unpack4_e2m1_mxf8f6f4(*reinterpret_cast<const uint16_t*>(w_r1 + off + 8)),
      b0, b1, sfa, sfb);
}

/* Native SM120 Blackwell K=256 (128B full cache-line cp.async) Strict Cross-K Exact MXFP4 Gate+Up+SwiGLU
 * with Fused In-SMEM Block-32 MXFP8 Quantization & __grid_constant__ Inline Const-Mem B=1 Hot Path!
 *   - 8 threads x 16B = 128B contiguous cache-line cp.async (2x L2 sector efficiency & 2x fewer waits).
 *   - kRowWarps=2 (32 contiguous rows = exact 1 MXFP8 block) fuses SwiGLU -> BF16 -> MXFP8+UE8M0 directly
 *     in SMEM, eliminating scratch_mid_bf16 DRAM traffic & loom_dsv41_act_quant_mxfp8 launch!
 *   - Inline const-mem eliminates WSL2 uncached UVA PCIe stalls with ZERO Copy Engine contention!
 *   - 100% 0-ULP bit-exact with Zen 5 CPU FP64 across standard & 2^30-scale adversarial inputs. */
template <bool kUseFp64, int kRowWarps, int kSplitK, bool kFuseQuant, bool kInline>
__device__ __forceinline__ void exec_dsv41_mxfp4_gate_up_swiglu_k256_strict(
    const Mxfp4GroupDesc& desc,
    const int32_t* __restrict__ assign_tok_ptr,
    const float* __restrict__ assign_weight_ptr,
    const int16_t* __restrict__ inline_tok,
    const float* __restrict__ inline_weight,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  static_assert(!kFuseQuant || kRowWarps == 2, "Fused MXFP8 quant requires 32 rows/CTA (kRowWarps==2)");
  constexpr int kTotalWarps = kRowWarps * kSplitK;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_warp = (kRowWarps == 1) ? 0 : (warp_id % kRowWarps);
  const int32_t k_warp = (kSplitK == 1) ? 0 : (warp_id / kRowWarps);
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t cta_row0 = static_cast<int32_t>(blockIdx.x) * (kRowWarps * 16);
  const int32_t row0 = cta_row0 + row_warp * 16;
  if (cta_row0 >= inter_dim) return;

  const int32_t k_chunks256 = hidden_dim >> 8;
  const int32_t k_blks = hidden_dim >> 5;
  const int32_t half_k = hidden_dim >> 1;

  const int32_t c_begin = (kSplitK == 1) ? 0 : ((k_chunks256 * k_warp) / kSplitK);
  const int32_t c_end = (kSplitK == 1) ? k_chunks256 : ((k_chunks256 * (k_warp + 1)) / kSplitK);

  constexpr int32_t kPadded = 144; /* 128B packed FP4 (256 K) + 16B pad -> bank-conflict-free 16B aligned */
  constexpr int32_t kStageBytes = 16 * kPadded; /* 2304 B */
  __shared__ alignas(16) uint8_t smem_w[kTotalWarps * 2 * 2 * kStageBytes];
  __shared__ __nv_bfloat16 smem_mid[kFuseQuant ? 8 : 1][kFuseQuant ? 32 : 1];
  uint8_t* my_w1 = smem_w + warp_id * (4 * kStageBytes);
  uint8_t* my_w3 = my_w1 + 2 * kStageBytes;

  const int32_t load_r = lane >> 3;  /* 0..3 */
  const int32_t load_u4 = lane & 7;  /* 0..7 -> 128B full cache line! */
  const int32_t sfa_row = row0 + groupID + ((lane & 1) << 3);
  const bool valid_sfa = (tid_g < 2 && sfa_row < inter_dim);
  const uint8_t* s1_ptr = valid_sfa ? (desc.w1_scale + static_cast<size_t>(sfa_row) * k_blks) : nullptr;
  const uint8_t* s3_ptr = valid_sfa ? (desc.w3_scale + static_cast<size_t>(sfa_row) * k_blks) : nullptr;

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* d1 = my_w1 + stage * kStageBytes;
    uint8_t* d3 = my_w3 + stage * kStageBytes;
    const size_t byte_off = static_cast<size_t>(c) * 128 + static_cast<size_t>(load_u4) * 16;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row0 + rr + load_r;
      if (r < inter_dim) {
        dsv41_cp_async_cg_16(d1 + (rr + load_r) * kPadded + load_u4 * 16,
                             desc.w1_fp4 + static_cast<size_t>(r) * half_k + byte_off);
        dsv41_cp_async_cg_16(d3 + (rr + load_r) * kPadded + load_u4 * 16,
                             desc.w3_fp4 + static_cast<size_t>(r) * half_k + byte_off);
      }
    }
    dsv41_cp_async_commit();
  };

  for (int32_t m_off = 0; m_off < desc.count; m_off += 8) {
    const int32_t chunk = min(8, desc.count - m_off);
    const bool multi_tok = (chunk > 1);
    const bool valid_t = (groupID < chunk);
    const int32_t tok_id =
        valid_t ? (kInline ? static_cast<int32_t>(inline_tok[desc.assign_start + m_off + groupID])
                           : __ldg(assign_tok_ptr + desc.assign_start + m_off + groupID))
                : 0;
    const uint8_t* a_tok = a_fp8 + static_cast<size_t>(tok_id) * hidden_dim + tid_g * 4;
    const uint8_t* a_sc = a_ue8m0 + static_cast<size_t>(tok_id) * k_blks;

    double gd0 = 0.0, gd1 = 0.0, gd2 = 0.0, gd3 = 0.0;
    double ud0 = 0.0, ud1 = 0.0, ud2 = 0.0, ud3 = 0.0;
    float gh0 = 0.0f, gl0 = 0.0f, gh1 = 0.0f, gl1 = 0.0f, gh2 = 0.0f, gl2 = 0.0f, gh3 = 0.0f, gl3 = 0.0f;
    float uh0 = 0.0f, ul0 = 0.0f, uh1 = 0.0f, ul1 = 0.0f, uh2 = 0.0f, ul2 = 0.0f, uh3 = 0.0f, ul3 = 0.0f;

    auto accum_g = [&](float t0, float t1, float t2, float t3) {
      if constexpr (kUseFp64) {
        gd0 += static_cast<double>(t0);
        gd2 += static_cast<double>(t2);
        if (multi_tok) {
          gd1 += static_cast<double>(t1);
          gd3 += static_cast<double>(t3);
        }
      } else {
        ds_add_f32_fast(gh0, gl0, t0);
        ds_add_f32_fast(gh2, gl2, t2);
        if (multi_tok) {
          ds_add_f32_fast(gh1, gl1, t1);
          ds_add_f32_fast(gh3, gl3, t3);
        }
      }
    };
    auto accum_u = [&](float t0, float t1, float t2, float t3) {
      if constexpr (kUseFp64) {
        ud0 += static_cast<double>(t0);
        ud2 += static_cast<double>(t2);
        if (multi_tok) {
          ud1 += static_cast<double>(t1);
          ud3 += static_cast<double>(t3);
        }
      } else {
        ds_add_f32_fast(uh0, ul0, t0);
        ds_add_f32_fast(uh2, ul2, t2);
        if (multi_tok) {
          ds_add_f32_fast(uh1, ul1, t1);
          ds_add_f32_fast(uh3, ul3, t3);
        }
      }
    };
    auto renorm_gu = [&]() {
      if constexpr (!kUseFp64) {
        ds_renorm_f32(gh0, gl0);
        ds_renorm_f32(gh2, gl2);
        ds_renorm_f32(uh0, ul0);
        ds_renorm_f32(uh2, ul2);
        if (multi_tok) {
          ds_renorm_f32(gh1, gl1);
          ds_renorm_f32(gh3, gl3);
          ds_renorm_f32(uh1, ul1);
          ds_renorm_f32(uh3, ul3);
        }
      }
    };

    if (c_begin < c_end) issue_w(0, c_begin);
    for (int32_t c = c_begin; c < c_end; ++c) {
      const int stage = (c - c_begin) & 1;
      const bool has_next = (c + 1 < c_end);
      if (has_next) issue_w(stage ^ 1, c + 1);

      const uint32_t sfa1_0 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s1_ptr + c * 8 + 0)) : 0u;
      const uint32_t sfa1_1 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s1_ptr + c * 8 + 4)) : 0u;
      const uint32_t sfa3_0 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s3_ptr + c * 8 + 0)) : 0u;
      const uint32_t sfa3_1 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s3_ptr + c * 8 + 4)) : 0u;
      const uint32_t sfb_0 = (valid_t && tid_g == 0)
                                 ? __ldg(reinterpret_cast<const uint32_t*>(a_sc + c * 8 + 0))
                                 : 0u;
      const uint32_t sfb_1 = (valid_t && tid_g == 0)
                                 ? __ldg(reinterpret_cast<const uint32_t*>(a_sc + c * 8 + 4))
                                 : 0u;

      const uint8_t* ap0 = a_tok + (c << 8);
      const uint32_t b0_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 0)) : 0u;
      const uint32_t b1_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 16)) : 0u;
      const uint32_t b0_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 32)) : 0u;
      const uint32_t b1_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 48)) : 0u;
      const uint32_t b0_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 64)) : 0u;
      const uint32_t b1_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 80)) : 0u;
      const uint32_t b0_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 96)) : 0u;
      const uint32_t b1_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 112)) : 0u;

      if (has_next) dsv41_cp_async_wait<1>(); else dsv41_cp_async_wait<0>();
      __syncwarp();

      const uint8_t* sw1 = my_w1 + stage * kStageBytes;
      const uint8_t* sw3 = my_w3 + stage * kStageBytes;
      const uint8_t* w1_r0 = sw1 + groupID * kPadded + tid_g * 2;
      const uint8_t* w1_r1 = sw1 + (groupID + 8) * kPadded + tid_g * 2;
      const uint8_t* w3_r0 = sw3 + groupID * kPadded + tid_g * 2;
      const uint8_t* w3_r1 = sw3 + (groupID + 8) * kPadded + tid_g * 2;

      auto run_gu_half = [&](const uint8_t* ap, int w_base, uint32_t sfa1, uint32_t sfa3, uint32_t sfb) {
        const uint32_t b0_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 0)) : 0u;
        const uint32_t b1_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 16)) : 0u;
        const uint32_t b0_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 32)) : 0u;
        const uint32_t b1_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 48)) : 0u;
        const uint32_t b0_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 64)) : 0u;
        const uint32_t b1_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 80)) : 0u;
        const uint32_t b0_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 96)) : 0u;
        const uint32_t b1_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(ap + 112)) : 0u;
        float t0, t1, t2, t3;
        dsv41_mxfp4_mma_step<0>(w1_r0, w1_r1, w_base + 0, b0_0, b1_0, sfa1, sfb, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<0>(w3_r0, w3_r1, w_base + 0, b0_0, b1_0, sfa3, sfb, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<1>(w1_r0, w1_r1, w_base + 16, b0_1, b1_1, sfa1, sfb, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<1>(w3_r0, w3_r1, w_base + 16, b0_1, b1_1, sfa3, sfb, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<2>(w1_r0, w1_r1, w_base + 32, b0_2, b1_2, sfa1, sfb, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<2>(w3_r0, w3_r1, w_base + 32, b0_2, b1_2, sfa3, sfb, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<3>(w1_r0, w1_r1, w_base + 48, b0_3, b1_3, sfa1, sfb, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
        dsv41_mxfp4_mma_step<3>(w3_r0, w3_r1, w_base + 48, b0_3, b1_3, sfa3, sfb, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
        renorm_gu();
      };
      float t0, t1, t2, t3;
      dsv41_mxfp4_mma_step<0>(w1_r0, w1_r1, 0, b0_0, b1_0, sfa1_0, sfb_0, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<0>(w3_r0, w3_r1, 0, b0_0, b1_0, sfa3_0, sfb_0, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<1>(w1_r0, w1_r1, 16, b0_1, b1_1, sfa1_0, sfb_0, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<1>(w3_r0, w3_r1, 16, b0_1, b1_1, sfa3_0, sfb_0, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<2>(w1_r0, w1_r1, 32, b0_2, b1_2, sfa1_0, sfb_0, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<2>(w3_r0, w3_r1, 32, b0_2, b1_2, sfa3_0, sfb_0, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<3>(w1_r0, w1_r1, 48, b0_3, b1_3, sfa1_0, sfb_0, t0, t1, t2, t3); accum_g(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<3>(w3_r0, w3_r1, 48, b0_3, b1_3, sfa3_0, sfb_0, t0, t1, t2, t3); accum_u(t0, t1, t2, t3);
      renorm_gu();
      run_gu_half(ap0 + 128, 64, sfa1_1, sfa3_1, sfb_1);
    }

    if constexpr (kSplitK > 1) {
      /* Reuse dead smem_w (size >= 36 KiB) for exact intra-CTA Split-K reduction! */
      __syncthreads();
      if constexpr (kUseFp64) {
        double* red = reinterpret_cast<double*>(smem_w);
        const int32_t base_w = ((row_warp * kSplitK + k_warp) * 32 + lane) * 8;
        red[base_w + 0] = gd0; red[base_w + 1] = gd1; red[base_w + 2] = gd2; red[base_w + 3] = gd3;
        red[base_w + 4] = ud0; red[base_w + 5] = ud1; red[base_w + 6] = ud2; red[base_w + 7] = ud3;
        __syncthreads();
        if (k_warp == 0) {
#pragma unroll
          for (int s = 1; s < kSplitK; ++s) {
            const int32_t bw = ((row_warp * kSplitK + s) * 32 + lane) * 8;
            gd0 += red[bw + 0]; gd2 += red[bw + 2];
            ud0 += red[bw + 4]; ud2 += red[bw + 6];
            if (multi_tok) {
              gd1 += red[bw + 1]; gd3 += red[bw + 3];
              ud1 += red[bw + 5]; ud3 += red[bw + 7];
            }
          }
        }
      } else {
        float* red = reinterpret_cast<float*>(smem_w);
        const int32_t base_w = ((row_warp * kSplitK + k_warp) * 32 + lane) * 16;
        red[base_w + 0] = gh0; red[base_w + 1] = gl0; red[base_w + 2] = gh1; red[base_w + 3] = gl1;
        red[base_w + 4] = gh2; red[base_w + 5] = gl2; red[base_w + 6] = gh3; red[base_w + 7] = gl3;
        red[base_w + 8] = uh0; red[base_w + 9] = ul0; red[base_w + 10] = uh1; red[base_w + 11] = ul1;
        red[base_w + 12] = uh2; red[base_w + 13] = ul2; red[base_w + 14] = uh3; red[base_w + 15] = ul3;
        __syncthreads();
        if (k_warp == 0) {
#pragma unroll
          for (int s = 1; s < kSplitK; ++s) {
            const int32_t bw = ((row_warp * kSplitK + s) * 32 + lane) * 16;
            ds_add_pair_strict(gh0, gl0, red[bw + 0], red[bw + 1]);
            ds_add_pair_strict(gh2, gl2, red[bw + 4], red[bw + 5]);
            ds_add_pair_strict(uh0, ul0, red[bw + 8], red[bw + 9]);
            ds_add_pair_strict(uh2, ul2, red[bw + 12], red[bw + 13]);
            if (multi_tok) {
              ds_add_pair_strict(gh1, gl1, red[bw + 2], red[bw + 3]);
              ds_add_pair_strict(gh3, gl3, red[bw + 6], red[bw + 7]);
              ds_add_pair_strict(uh1, ul1, red[bw + 10], red[bw + 11]);
              ds_add_pair_strict(uh3, ul3, red[bw + 14], red[bw + 15]);
            }
          }
        }
      }
    }

    if (k_warp == 0) {
      const float dg0 = kUseFp64 ? static_cast<float>(gd0) : __fadd_rn(gh0, gl0);
      const float dg1 = kUseFp64 ? static_cast<float>(gd1) : __fadd_rn(gh1, gl1);
      const float dg2 = kUseFp64 ? static_cast<float>(gd2) : __fadd_rn(gh2, gl2);
      const float dg3 = kUseFp64 ? static_cast<float>(gd3) : __fadd_rn(gh3, gl3);
      const float du0 = kUseFp64 ? static_cast<float>(ud0) : __fadd_rn(uh0, ul0);
      const float du1 = kUseFp64 ? static_cast<float>(ud1) : __fadd_rn(uh1, ul1);
      const float du2 = kUseFp64 ? static_cast<float>(ud2) : __fadd_rn(uh2, ul2);
      const float du3 = kUseFp64 ? static_cast<float>(ud3) : __fadd_rn(uh3, ul3);

      const int32_t t0 = tid_g * 2 + 0;
      const int32_t t1 = tid_g * 2 + 1;
      const int32_t r_loc_lo = row_warp * 16 + groupID;
      const int32_t r_loc_hi = r_loc_lo + 8;
      const int32_t r_lo = cta_row0 + r_loc_lo;
      const int32_t r_hi = cta_row0 + r_loc_hi;
      if (t0 < chunk) {
        const int32_t aidx = desc.assign_start + m_off + t0;
        const float w = kInline ? inline_weight[aidx] : __ldg(assign_weight_ptr + aidx);
        if (r_lo < inter_dim) {
          const float g_bf = __bfloat162float(__float2bfloat16_rn(dg0));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(du0));
          const __nv_bfloat16 mv = __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
          if constexpr (kFuseQuant) smem_mid[t0][r_loc_lo] = mv;
          else out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + r_lo] = mv;
        }
        if (r_hi < inter_dim) {
          const float g_bf = __bfloat162float(__float2bfloat16_rn(dg2));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(du2));
          const __nv_bfloat16 mv = __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
          if constexpr (kFuseQuant) smem_mid[t0][r_loc_hi] = mv;
          else out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + r_hi] = mv;
        }
      }
      if (t1 < chunk) {
        const int32_t aidx = desc.assign_start + m_off + t1;
        const float w = kInline ? inline_weight[aidx] : __ldg(assign_weight_ptr + aidx);
        if (r_lo < inter_dim) {
          const float g_bf = __bfloat162float(__float2bfloat16_rn(dg1));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(du1));
          const __nv_bfloat16 mv = __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
          if constexpr (kFuseQuant) smem_mid[t1][r_loc_lo] = mv;
          else out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + r_lo] = mv;
        }
        if (r_hi < inter_dim) {
          const float g_bf = __bfloat162float(__float2bfloat16_rn(dg3));
          const float u_bf = __bfloat162float(__float2bfloat16_rn(du3));
          const __nv_bfloat16 mv = __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
          if constexpr (kFuseQuant) smem_mid[t1][r_loc_hi] = mv;
          else out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + r_hi] = mv;
        }
      }
    }

    if constexpr (kFuseQuant) {
      __syncthreads();
      const int32_t mid_k_blks = inter_dim >> 5;
      const int32_t blk_col = cta_row0 >> 5;
      for (int32_t t = warp_id; t < chunk; t += kTotalWarps) {
        const int32_t aidx = desc.assign_start + m_off + t;
        const float v = __bfloat162float(smem_mid[t][lane]);
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        }
        const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
        const float inv = dsv41_ue8m0_to_inv_float(e);
        const float scaled = fmaxf(-448.0f, fminf(448.0f, v * inv));
        out_mid_fp8[static_cast<size_t>(aidx) * inter_dim + cta_row0 + lane] = dsv41_f32_to_fp8_e4m3(scaled);
        if (lane == 0) {
          out_mid_ue8m0[static_cast<size_t>(aidx) * mid_k_blks + blk_col] = e;
        }
      }
    }

    if (m_off + 8 < desc.count) {
      __syncthreads();
    }
  }
}

template <bool kUseFp64, int kRowWarps, int kSplitK, bool kFuseQuant>
__launch_bounds__(kRowWarps * kSplitK * 32, (kRowWarps * kSplitK <= 2 ? 4 : 2))
__global__ void dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_tok,
    const float* __restrict__ assign_weight,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  const Mxfp4GroupDesc desc = groups[static_cast<int32_t>(blockIdx.y)];
  exec_dsv41_mxfp4_gate_up_swiglu_k256_strict<kUseFp64, kRowWarps, kSplitK, kFuseQuant, false>(
      desc, assign_tok, assign_weight, nullptr, nullptr,
      a_fp8, a_ue8m0, hidden_dim, inter_dim, swiglu_limit, out_mid_bf16, out_mid_fp8, out_mid_ue8m0);
}

template <bool kUseFp64, int kRowWarps, int kSplitK, bool kFuseQuant>
__launch_bounds__(kRowWarps * kSplitK * 32, (kRowWarps * kSplitK <= 2 ? 4 : 2))
__global__ void dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_inline_kernel(
    const __grid_constant__ Mxfp4InlineGuMeta meta,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  const Mxfp4InlineGuGroup& mg = meta.g[static_cast<int32_t>(blockIdx.y)];
  Mxfp4GroupDesc desc{mg.w1_fp4, mg.w1_scale, mg.w3_fp4, mg.w3_scale, nullptr, nullptr,
                      static_cast<int32_t>(mg.assign_start), static_cast<int32_t>(mg.count)};
  exec_dsv41_mxfp4_gate_up_swiglu_k256_strict<kUseFp64, kRowWarps, kSplitK, kFuseQuant, true>(
      desc, nullptr, nullptr, meta.tok, meta.weight,
      a_fp8, a_ue8m0, hidden_dim, inter_dim, swiglu_limit, out_mid_bf16, out_mid_fp8, out_mid_ue8m0);
}

/* Native SM120 Blackwell K=256 (128B full cache-line cp.async) Strict Cross-K Exact MXFP4 Down (w2)! */
template <bool kUseFp64, int kRowWarps, int kSplitK, bool kInline>
__device__ __forceinline__ void exec_dsv41_mxfp4_down_k256_strict(
    const Mxfp4GroupDesc& desc,
    const int32_t* __restrict__ assign_slot_ptr,
    const int16_t* __restrict__ inline_slot,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  constexpr int kTotalWarps = kRowWarps * kSplitK;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_warp = (kRowWarps == 1) ? 0 : (warp_id % kRowWarps);
  const int32_t k_warp = (kSplitK == 1) ? 0 : (warp_id / kRowWarps);
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t cta_row0 = static_cast<int32_t>(blockIdx.x) * (kRowWarps * 16);
  const int32_t row0 = cta_row0 + row_warp * 16;
  if (cta_row0 >= hidden_dim) return;

  const int32_t k_chunks256 = inter_dim >> 8;
  const int32_t k_blks = inter_dim >> 5;
  const int32_t half_k = inter_dim >> 1;

  const int32_t c_begin = (kSplitK == 1) ? 0 : ((k_chunks256 * k_warp) / kSplitK);
  const int32_t c_end = (kSplitK == 1) ? k_chunks256 : ((k_chunks256 * (k_warp + 1)) / kSplitK);

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kTotalWarps * 2 * kStageBytes];
  uint8_t* my_w2 = smem_w + warp_id * (2 * kStageBytes);

  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;
  const int32_t sfa_row = row0 + groupID + ((lane & 1) << 3);
  const bool valid_sfa = (tid_g < 2 && sfa_row < hidden_dim);
  const uint8_t* s2_ptr = valid_sfa ? (desc.w2_scale + static_cast<size_t>(sfa_row) * k_blks) : nullptr;

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_w2 + stage * kStageBytes;
    const size_t byte_off = static_cast<size_t>(c) * 128 + static_cast<size_t>(load_u4) * 16;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row0 + rr + load_r;
      if (r < hidden_dim) {
        dsv41_cp_async_cg_16(dst + (rr + load_r) * kPadded + load_u4 * 16,
                             desc.w2_fp4 + static_cast<size_t>(r) * half_k + byte_off);
      }
    }
    dsv41_cp_async_commit();
  };

  for (int32_t m_off = 0; m_off < desc.count; m_off += 8) {
    const int32_t chunk = min(8, desc.count - m_off);
    const bool multi_tok = (chunk > 1);
    const bool valid_t = (groupID < chunk);
    const int32_t aidx_row = valid_t ? (desc.assign_start + m_off + groupID) : 0;
    const uint8_t* m_tok = mid_fp8 + static_cast<size_t>(aidx_row) * inter_dim + tid_g * 4;
    const uint8_t* m_sc = mid_ue8m0 + static_cast<size_t>(aidx_row) * k_blks;

    double dd0 = 0.0, dd1 = 0.0, dd2 = 0.0, dd3 = 0.0;
    float dh0 = 0.0f, dl0 = 0.0f, dh1 = 0.0f, dl1 = 0.0f, dh2 = 0.0f, dl2 = 0.0f, dh3 = 0.0f, dl3 = 0.0f;

    auto accum_d = [&](float t0, float t1, float t2, float t3) {
      if constexpr (kUseFp64) {
        dd0 += static_cast<double>(t0);
        dd2 += static_cast<double>(t2);
        if (multi_tok) {
          dd1 += static_cast<double>(t1);
          dd3 += static_cast<double>(t3);
        }
      } else {
        ds_add_f32_fast(dh0, dl0, t0);
        ds_add_f32_fast(dh2, dl2, t2);
        if (multi_tok) {
          ds_add_f32_fast(dh1, dl1, t1);
          ds_add_f32_fast(dh3, dl3, t3);
        }
      }
    };
    auto renorm_d = [&]() {
      if constexpr (!kUseFp64) {
        ds_renorm_f32(dh0, dl0);
        ds_renorm_f32(dh2, dl2);
        if (multi_tok) {
          ds_renorm_f32(dh1, dl1);
          ds_renorm_f32(dh3, dl3);
        }
      }
    };

    if (c_begin < c_end) issue_w(0, c_begin);
    for (int32_t c = c_begin; c < c_end; ++c) {
      const int stage = (c - c_begin) & 1;
      const bool has_next = (c + 1 < c_end);
      if (has_next) issue_w(stage ^ 1, c + 1);

      const uint32_t sfa_0 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s2_ptr + c * 8 + 0)) : 0u;
      const uint32_t sfa_1 = valid_sfa ? __ldg(reinterpret_cast<const uint32_t*>(s2_ptr + c * 8 + 4)) : 0u;
      const uint32_t sfb_0 = (valid_t && tid_g == 0)
                                 ? __ldg(reinterpret_cast<const uint32_t*>(m_sc + c * 8 + 0))
                                 : 0u;
      const uint32_t sfb_1 = (valid_t && tid_g == 0)
                                 ? __ldg(reinterpret_cast<const uint32_t*>(m_sc + c * 8 + 4))
                                 : 0u;

      const uint8_t* mp0 = m_tok + (c << 8);
      const uint32_t b0_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 0)) : 0u;
      const uint32_t b1_0 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 16)) : 0u;
      const uint32_t b0_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 32)) : 0u;
      const uint32_t b1_1 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 48)) : 0u;
      const uint32_t b0_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 64)) : 0u;
      const uint32_t b1_2 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 80)) : 0u;
      const uint32_t b0_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 96)) : 0u;
      const uint32_t b1_3 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp0 + 112)) : 0u;

      if (has_next) dsv41_cp_async_wait<1>(); else dsv41_cp_async_wait<0>();
      __syncwarp();

      const uint8_t* sw = my_w2 + stage * kStageBytes;
      const uint8_t* w_r0 = sw + groupID * kPadded + tid_g * 2;
      const uint8_t* w_r1 = sw + (groupID + 8) * kPadded + tid_g * 2;

      float t0, t1, t2, t3;
      dsv41_mxfp4_mma_step<0>(w_r0, w_r1, 0, b0_0, b1_0, sfa_0, sfb_0, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<1>(w_r0, w_r1, 16, b0_1, b1_1, sfa_0, sfb_0, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<2>(w_r0, w_r1, 32, b0_2, b1_2, sfa_0, sfb_0, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<3>(w_r0, w_r1, 48, b0_3, b1_3, sfa_0, sfb_0, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      renorm_d();

      const uint8_t* mp1 = mp0 + 128;
      const uint32_t b0_4 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 0)) : 0u;
      const uint32_t b1_4 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 16)) : 0u;
      const uint32_t b0_5 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 32)) : 0u;
      const uint32_t b1_5 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 48)) : 0u;
      const uint32_t b0_6 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 64)) : 0u;
      const uint32_t b1_6 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 80)) : 0u;
      const uint32_t b0_7 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 96)) : 0u;
      const uint32_t b1_7 = valid_t ? __ldg(reinterpret_cast<const uint32_t*>(mp1 + 112)) : 0u;

      dsv41_mxfp4_mma_step<0>(w_r0, w_r1, 64, b0_4, b1_4, sfa_1, sfb_1, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<1>(w_r0, w_r1, 80, b0_5, b1_5, sfa_1, sfb_1, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<2>(w_r0, w_r1, 96, b0_6, b1_6, sfa_1, sfb_1, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      dsv41_mxfp4_mma_step<3>(w_r0, w_r1, 112, b0_7, b1_7, sfa_1, sfb_1, t0, t1, t2, t3); accum_d(t0, t1, t2, t3);
      renorm_d();
    }

    if constexpr (kSplitK > 1) {
      __syncthreads();
      if constexpr (kUseFp64) {
        double* red = reinterpret_cast<double*>(smem_w);
        const int32_t base_w = ((row_warp * kSplitK + k_warp) * 32 + lane) * 4;
        red[base_w + 0] = dd0; red[base_w + 1] = dd1; red[base_w + 2] = dd2; red[base_w + 3] = dd3;
        __syncthreads();
        if (k_warp == 0) {
#pragma unroll
          for (int s = 1; s < kSplitK; ++s) {
            const int32_t bw = ((row_warp * kSplitK + s) * 32 + lane) * 4;
            dd0 += red[bw + 0]; dd2 += red[bw + 2];
            if (multi_tok) {
              dd1 += red[bw + 1]; dd3 += red[bw + 3];
            }
          }
        }
      } else {
        float* red = reinterpret_cast<float*>(smem_w);
        const int32_t base_w = ((row_warp * kSplitK + k_warp) * 32 + lane) * 8;
        red[base_w + 0] = dh0; red[base_w + 1] = dl0; red[base_w + 2] = dh1; red[base_w + 3] = dl1;
        red[base_w + 4] = dh2; red[base_w + 5] = dl2; red[base_w + 6] = dh3; red[base_w + 7] = dl3;
        __syncthreads();
        if (k_warp == 0) {
#pragma unroll
          for (int s = 1; s < kSplitK; ++s) {
            const int32_t bw = ((row_warp * kSplitK + s) * 32 + lane) * 8;
            ds_add_pair_strict(dh0, dl0, red[bw + 0], red[bw + 1]);
            ds_add_pair_strict(dh2, dl2, red[bw + 4], red[bw + 5]);
            if (multi_tok) {
              ds_add_pair_strict(dh1, dl1, red[bw + 2], red[bw + 3]);
              ds_add_pair_strict(dh3, dl3, red[bw + 6], red[bw + 7]);
            }
          }
        }
      }
    }

    if (k_warp == 0) {
      const float d0 = kUseFp64 ? static_cast<float>(dd0) : __fadd_rn(dh0, dl0);
      const float d1 = kUseFp64 ? static_cast<float>(dd1) : __fadd_rn(dh1, dl1);
      const float d2 = kUseFp64 ? static_cast<float>(dd2) : __fadd_rn(dh2, dl2);
      const float d3 = kUseFp64 ? static_cast<float>(dd3) : __fadd_rn(dh3, dl3);

      const int32_t t0 = tid_g * 2 + 0;
      const int32_t t1 = tid_g * 2 + 1;
      const int32_t r_lo = row0 + groupID;
      const int32_t r_hi = r_lo + 8;
      if (t0 < chunk) {
        const int32_t slot = kInline ? static_cast<int32_t>(inline_slot[desc.assign_start + m_off + t0])
                                     : __ldg(assign_slot_ptr + desc.assign_start + m_off + t0);
        const size_t base = static_cast<size_t>(slot) * hidden_dim;
        if (r_lo < hidden_dim) out_slots_bf16[base + r_lo] = __float2bfloat16_rn(d0);
        if (r_hi < hidden_dim) out_slots_bf16[base + r_hi] = __float2bfloat16_rn(d2);
      }
      if (t1 < chunk) {
        const int32_t slot = kInline ? static_cast<int32_t>(inline_slot[desc.assign_start + m_off + t1])
                                     : __ldg(assign_slot_ptr + desc.assign_start + m_off + t1);
        const size_t base = static_cast<size_t>(slot) * hidden_dim;
        if (r_lo < hidden_dim) out_slots_bf16[base + r_lo] = __float2bfloat16_rn(d1);
        if (r_hi < hidden_dim) out_slots_bf16[base + r_hi] = __float2bfloat16_rn(d3);
      }
    }

    if (m_off + 8 < desc.count) {
      __syncthreads();
    }
  }
}

template <bool kUseFp64, int kRowWarps, int kSplitK>
__launch_bounds__(kRowWarps * kSplitK * 32, (kRowWarps * kSplitK <= 4 ? 4 : 2))
__global__ void dsv41_mxfp4_down_k256_tc_sm120_strict_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_slot,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  const Mxfp4GroupDesc desc = groups[static_cast<int32_t>(blockIdx.y)];
  exec_dsv41_mxfp4_down_k256_strict<kUseFp64, kRowWarps, kSplitK, false>(
      desc, assign_slot, nullptr, mid_fp8, mid_ue8m0, hidden_dim, inter_dim, out_slots_bf16);
}

template <bool kUseFp64, int kRowWarps, int kSplitK>
__launch_bounds__(kRowWarps * kSplitK * 32, (kRowWarps * kSplitK <= 4 ? 4 : 2))
__global__ void dsv41_mxfp4_down_k256_tc_sm120_strict_inline_kernel(
    const __grid_constant__ Mxfp4InlineDnMeta meta,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  const Mxfp4InlineDnGroup& mg = meta.g[static_cast<int32_t>(blockIdx.y)];
  Mxfp4GroupDesc desc{nullptr, nullptr, nullptr, nullptr, mg.w2_fp4, mg.w2_scale,
                      static_cast<int32_t>(mg.assign_start), static_cast<int32_t>(mg.count)};
  exec_dsv41_mxfp4_down_k256_strict<kUseFp64, kRowWarps, kSplitK, true>(
      desc, nullptr, meta.slot, mid_fp8, mid_ue8m0, hidden_dim, inter_dim, out_slots_bf16);
}

/* ============================================================================
 * 32-Lane-Full Token-Parallel SMEM-Tiled Exact-Int32 (DP4A) + Ascending-Serial-FP64 Strict Kernels
 *   - 100% 0-ULP bit-exact with Zen 5 AVX-512 & scalar CPU across ALL intra-block (>24-bit)
 *     and cross-block (53-bit / 55-bit) cancellation vectors, for ALL legal 32-aligned H, I!
 *   - ALL 32 lanes of every warp own distinct (row, tok, matrix) outputs -> 100% FP64 lane utilization!
 *   - Multi-token waves (kTokWarps = 2 or 4) parallelize tokens across warps sharing ONE SMEM weight tile,
 *     saturating all 4 SM warp schedulers with 1 double accumulator per thread and low register count!
 *   - Branchless INT32 bit-construction of double(d_i32) * 2^(sw+sa-264) -> ONLY 1 DADD/block!
 *   - Fused in-register block-32 MXFP8 mid-quantization (0 scratch_mid_bf16 DRAM traffic!).
 * ============================================================================ */

template <int kTokWarps, int kTokPerWarp, bool kFuseQuant, bool kInline>
__device__ __forceinline__ void exec_dsv41_mxfp4_gate_up_exact_f64(
    const Mxfp4GroupDesc& desc,
    const int32_t* __restrict__ assign_tok_ptr,
    const float* __restrict__ assign_weight_ptr,
    const int16_t* __restrict__ inline_tok,
    const float* __restrict__ inline_weight,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  constexpr int kBTile = 8;
  constexpr int kPadded = 144; /* 128B (8 blocks * 16B = full GDDR7 cache line) + 16B pad -> 0 bank conflicts! */
  constexpr int kRowsPerCta = kFuseQuant ? 32 : 16;
  constexpr int kTotalWarps = kFuseQuant ? (2 * kTokWarps) : kTokWarps;
  constexpr int kTileM = kTokWarps * kTokPerWarp;
  constexpr int kMatStageBytes = kRowsPerCta * kPadded;

  const int32_t cta_row0 = static_cast<int32_t>(blockIdx.x) * kRowsPerCta;
  if (cta_row0 >= inter_dim) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tok_w = kFuseQuant ? (warp >> 1) : warp;
  const int32_t is_up = kFuseQuant ? (warp & 1) : (lane >> 4);
  const int32_t row_loc = kFuseQuant ? lane : (lane & 15);
  const int32_t row = cta_row0 + row_loc;

  const int32_t k_blks = hidden_dim >> 5;
  const int32_t half_k = hidden_dim >> 1;
  const int32_t num_tiles = (k_blks + kBTile - 1) / kBTile;

  __shared__ alignas(16) uint8_t smem_w[2][2][kMatStageBytes];
  __shared__ alignas(16) uint32_t smem_a_lo[2][kTileM][kBTile][8];
  __shared__ alignas(16) uint32_t smem_a_mid[2][kTileM][kBTile][8];
  __shared__ alignas(16) uint32_t smem_a_hi[2][kTileM][kBTile][8];
  __shared__ uint8_t smem_a_sc[2][kTileM][kBTile];

  const uint8_t* s_row = (is_up ? desc.w3_scale : desc.w1_scale) + static_cast<size_t>(row) * k_blks;
  const int32_t load_r = lane >> 3;  /* 0..3 */
  const int32_t load_u4 = lane & 7;  /* 0..7 (128B full cache line!) */

  auto issue_w = [&](int stage, int32_t b_base, int32_t b_cnt) {
    if (load_u4 < b_cnt) {
      const size_t byte_off = static_cast<size_t>(b_base + load_u4) * 16;
      if constexpr (kFuseQuant) {
        constexpr int kRowsPerW = 32 / kTokWarps;
        const int32_t r_start = tok_w * kRowsPerW;
        const uint8_t* w_base = (is_up ? desc.w3_fp4 : desc.w1_fp4);
        uint8_t* dst = smem_w[stage][is_up];
#pragma unroll
        for (int rr = 0; rr < kRowsPerW; rr += 4) {
          const int32_t r_loc = r_start + rr + load_r;
          dsv41_cp_async_cg_16(
              dst + r_loc * kPadded + load_u4 * 16,
              w_base + static_cast<size_t>(cta_row0 + r_loc) * half_k + byte_off);
        }
      } else {
        constexpr int kRowsPerW = 16 / kTokWarps;
        const int32_t r_start = tok_w * kRowsPerW;
        uint8_t* d1 = smem_w[stage][0];
        uint8_t* d3 = smem_w[stage][1];
#pragma unroll
        for (int rr = 0; rr < kRowsPerW; rr += 4) {
          const int32_t r_loc = r_start + rr + load_r;
          const size_t r_off = static_cast<size_t>(cta_row0 + r_loc) * half_k + byte_off;
          dsv41_cp_async_cg_16(d1 + r_loc * kPadded + load_u4 * 16, desc.w1_fp4 + r_off);
          dsv41_cp_async_cg_16(d3 + r_loc * kPadded + load_u4 * 16, desc.w3_fp4 + r_off);
        }
      }
    }
    dsv41_cp_async_commit();
  };

  auto sync_cta = [&]() {
    if constexpr (kTotalWarps > 1) __syncthreads();
    else __syncwarp();
  };

  for (int32_t m_off = 0; m_off < desc.count; m_off += kTileM) {
    const int32_t chunk = (kTileM == 1) ? 1 : min(kTileM, desc.count - m_off);
    int32_t my_aidx[kTokPerWarp];
    int32_t my_tok[kTokPerWarp];
    bool my_valid[kTokPerWarp];
#pragma unroll
    for (int tp = 0; tp < kTokPerWarp; ++tp) {
      const int32_t t_loc = tok_w * kTokPerWarp + tp;
      my_valid[tp] = (t_loc < chunk);
      my_aidx[tp] = my_valid[tp] ? (desc.assign_start + m_off + t_loc) : 0;
      my_tok[tp] = my_valid[tp]
                       ? (kInline ? static_cast<int32_t>(inline_tok[my_aidx[tp]])
                                  : __ldg(assign_tok_ptr + my_aidx[tp]))
                       : 0;
    }

    auto load_a = [&](int stage, int32_t b_base, int32_t b_cnt) {
      const int32_t total_q = b_cnt * 8;
#pragma unroll
      for (int tp = 0; tp < kTokPerWarp; ++tp) {
        if (!my_valid[tp]) continue;
        const int32_t t_loc = tok_w * kTokPerWarp + tp;
        const uint8_t* a_row = a_fp8 + static_cast<size_t>(my_tok[tp]) * hidden_dim;
        const uint8_t* a_sc_row = a_ue8m0 + static_cast<size_t>(my_tok[tp]) * k_blks;
        if constexpr (kFuseQuant) {
          const int32_t idx = (is_up << 5) | lane;
          if (idx < total_q) {
            const int32_t b_loc = idx >> 3;
            const int32_t q = idx & 7;
            const int32_t b_abs = b_base + b_loc;
            const uint32_t a4 = __ldg(reinterpret_cast<const uint32_t*>(a_row + static_cast<size_t>(b_abs) * 32) + q);
            uint32_t lo4, md4, hi4;
            dsv41_pack_a_fp8_quad_to_dp4a(a4, lo4, md4, hi4);
            smem_a_lo[stage][t_loc][b_loc][q] = lo4;
            smem_a_mid[stage][t_loc][b_loc][q] = md4;
            smem_a_hi[stage][t_loc][b_loc][q] = hi4;
            if (q == 0) smem_a_sc[stage][t_loc][b_loc] = __ldg(a_sc_row + b_abs);
          }
        } else {
          for (int32_t idx = lane; idx < total_q; idx += 32) {
            const int32_t b_loc = idx >> 3;
            const int32_t q = idx & 7;
            const int32_t b_abs = b_base + b_loc;
            const uint32_t a4 = __ldg(reinterpret_cast<const uint32_t*>(a_row + static_cast<size_t>(b_abs) * 32) + q);
            uint32_t lo4, md4, hi4;
            dsv41_pack_a_fp8_quad_to_dp4a(a4, lo4, md4, hi4);
            smem_a_lo[stage][t_loc][b_loc][q] = lo4;
            smem_a_mid[stage][t_loc][b_loc][q] = md4;
            smem_a_hi[stage][t_loc][b_loc][q] = hi4;
            if (q == 0) smem_a_sc[stage][t_loc][b_loc] = __ldg(a_sc_row + b_abs);
          }
        }
      }
    };

    double acc[kTokPerWarp];
#pragma unroll
    for (int tp = 0; tp < kTokPerWarp; ++tp) acc[tp] = 0.0;

    const int32_t b_cnt0 = min(kBTile, k_blks);
    issue_w(0, 0, b_cnt0);
    load_a(0, 0, b_cnt0);

    if constexpr (kTokWarps == 1) {
      /* Exclusive per-warp smem_w ownership: keep 2 cp.async groups in flight with wait<1>() & 0 prologue drain! */
      for (int32_t tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile & 1;
        const int next_stage = stage ^ 1;
        const int32_t b_base = tile * kBTile;
        const int32_t b_cnt = min(kBTile, k_blks - b_base);
        const bool has_next = (tile + 1 < num_tiles);
        const int32_t next_b = (tile + 1) * kBTile;
        const int32_t next_cnt = has_next ? min(kBTile, k_blks - next_b) : 0;

        if (has_next) {
          __syncwarp();
          issue_w(next_stage, next_b, next_cnt);
        }
        if (has_next) dsv41_cp_async_wait<1>(); else dsv41_cp_async_wait<0>();
        sync_cta();

        const uint8_t* my_w = smem_w[stage][is_up] + row_loc * kPadded;
        for (int32_t b_loc = 0; b_loc < b_cnt; ++b_loc) {
          const uint4 w_u4 = *reinterpret_cast<const uint4*>(my_w + b_loc * 16);
          const uint8_t ws = __ldg(s_row + b_base + b_loc);
          uint32_t w4[8];
          dsv41_unpack_w_u4_to_w4(w_u4, w4);
#pragma unroll
          for (int tp = 0; tp < kTokPerWarp; ++tp) {
            if (my_valid[tp]) {
              const int32_t d_i32 = dsv41_dot32_w4_dp4a(
                  w4, smem_a_lo[stage][tp][b_loc], smem_a_mid[stage][tp][b_loc], smem_a_hi[stage][tp][b_loc]);
              acc[tp] = __dadd_rn(acc[tp], f64_term_i32_pow2_m10_fast(d_i32, ws, smem_a_sc[stage][tp][b_loc]));
            }
          }
        }
        if (has_next) load_a(next_stage, next_b, next_cnt);
      }
    } else {
      dsv41_cp_async_wait<0>();
      sync_cta();
      for (int32_t tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile & 1;
        const int next_stage = stage ^ 1;
        const int32_t b_base = tile * kBTile;
        const int32_t b_cnt = min(kBTile, k_blks - b_base);
        const bool has_next = (tile + 1 < num_tiles);
        if (has_next) {
          const int32_t next_b = (tile + 1) * kBTile;
          const int32_t next_cnt = min(kBTile, k_blks - next_b);
          issue_w(next_stage, next_b, next_cnt);
          load_a(next_stage, next_b, next_cnt);
        }

        if (my_valid[0]) {
          const uint8_t* my_w = smem_w[stage][is_up] + row_loc * kPadded;
          for (int32_t b_loc = 0; b_loc < b_cnt; ++b_loc) {
            const uint4 w_u4 = *reinterpret_cast<const uint4*>(my_w + b_loc * 16);
            const uint8_t ws = __ldg(s_row + b_base + b_loc);
            uint32_t w4[8];
            dsv41_unpack_w_u4_to_w4(w_u4, w4);
#pragma unroll
            for (int tp = 0; tp < kTokPerWarp; ++tp) {
              if (my_valid[tp]) {
                const int32_t t_loc = tok_w * kTokPerWarp + tp;
                const int32_t d_i32 = dsv41_dot32_w4_dp4a(
                    w4, smem_a_lo[stage][t_loc][b_loc], smem_a_mid[stage][t_loc][b_loc], smem_a_hi[stage][t_loc][b_loc]);
                acc[tp] = __dadd_rn(acc[tp], f64_term_i32_pow2_m10_fast(d_i32, ws, smem_a_sc[stage][t_loc][b_loc]));
              }
            }
          }
        }
        if (has_next) {
          dsv41_cp_async_wait<0>();
          sync_cta();
        }
      }
    }

    if constexpr (kFuseQuant) {
      /* Reuse dead smem_w for Up -> Gate handoff + parallel in-register block-32 MXFP8 quant! */
      sync_cta();
      float* smem_u = reinterpret_cast<float*>(smem_w);
      if (is_up) {
#pragma unroll
        for (int tp = 0; tp < kTokPerWarp; ++tp) {
          if (my_valid[tp]) smem_u[(tok_w * kTokPerWarp + tp) * 32 + lane] = static_cast<float>(acc[tp]);
        }
      }
      sync_cta();
      if (!is_up) {
        const int32_t mid_k_blks = inter_dim >> 5;
        const int32_t blk_col = cta_row0 >> 5;
#pragma unroll
        for (int tp = 0; tp < kTokPerWarp; ++tp) {
          if (my_valid[tp]) {
            const int32_t t_loc = tok_w * kTokPerWarp + tp;
            const int32_t aidx = my_aidx[tp];
            const float g_bf = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc[tp])));
            const float u_bf = __bfloat162float(__float2bfloat16_rn(smem_u[t_loc * 32 + lane]));
            const float w = kInline ? inline_weight[aidx] : __ldg(assign_weight_ptr + aidx);
            const __nv_bfloat16 mv = __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
            const float v = __bfloat162float(mv);
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
              am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
            }
            const uint8_t e = dsv41_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
            const float inv = dsv41_ue8m0_to_inv_float(e);
            const float scaled = fmaxf(-448.0f, fminf(448.0f, v * inv));
            out_mid_fp8[static_cast<size_t>(aidx) * inter_dim + cta_row0 + lane] = dsv41_f32_to_fp8_e4m3(scaled);
            if (lane == 0) {
              out_mid_ue8m0[static_cast<size_t>(aidx) * mid_k_blks + blk_col] = e;
            }
          }
        }
      }
      if (m_off + kTileM < desc.count) sync_cta();
    } else {
#pragma unroll
      for (int tp = 0; tp < kTokPerWarp; ++tp) {
        if (my_valid[tp]) {
          const float val = static_cast<float>(acc[tp]);
          const float u_val = __shfl_down_sync(0xFFFFFFFFu, val, 16);
          if (!is_up) {
            const int32_t aidx = my_aidx[tp];
            const float g_bf = __bfloat162float(__float2bfloat16_rn(val));
            const float u_bf = __bfloat162float(__float2bfloat16_rn(u_val));
            const float w = kInline ? inline_weight[aidx] : __ldg(assign_weight_ptr + aidx);
            out_mid_bf16[static_cast<size_t>(aidx) * inter_dim + row] =
                __float2bfloat16_rn(clamped_swiglu_f32(g_bf, u_bf, swiglu_limit) * w);
          }
        }
      }
      if (m_off + kTileM < desc.count) sync_cta();
    }
  }
}

template <int kTokWarps, int kTokPerWarp, bool kFuseQuant>
__launch_bounds__((kFuseQuant ? 2 * kTokWarps : kTokWarps) * 32, (kFuseQuant && kTokWarps == 4) ? 3 : 4)
__global__ void dsv41_mxfp4_gate_up_exact_f64_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_tok,
    const float* __restrict__ assign_weight,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  const Mxfp4GroupDesc desc = groups[static_cast<int32_t>(blockIdx.y)];
  exec_dsv41_mxfp4_gate_up_exact_f64<kTokWarps, kTokPerWarp, kFuseQuant, false>(
      desc, assign_tok, assign_weight, nullptr, nullptr,
      a_fp8, a_ue8m0, hidden_dim, inter_dim, swiglu_limit, out_mid_bf16, out_mid_fp8, out_mid_ue8m0);
}

template <int kTokWarps, int kTokPerWarp, bool kFuseQuant>
__launch_bounds__((kFuseQuant ? 2 * kTokWarps : kTokWarps) * 32, (kFuseQuant && kTokWarps == 4) ? 3 : 4)
__global__ void dsv41_mxfp4_gate_up_exact_f64_inline_kernel(
    const __grid_constant__ Mxfp4InlineGuMeta meta,
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16,
    uint8_t* __restrict__ out_mid_fp8,
    uint8_t* __restrict__ out_mid_ue8m0) {
  const Mxfp4InlineGuGroup& mg = meta.g[static_cast<int32_t>(blockIdx.y)];
  Mxfp4GroupDesc desc{mg.w1_fp4, mg.w1_scale, mg.w3_fp4, mg.w3_scale, nullptr, nullptr,
                      static_cast<int32_t>(mg.assign_start), static_cast<int32_t>(mg.count)};
  exec_dsv41_mxfp4_gate_up_exact_f64<kTokWarps, kTokPerWarp, kFuseQuant, true>(
      desc, nullptr, nullptr, meta.tok, meta.weight,
      a_fp8, a_ue8m0, hidden_dim, inter_dim, swiglu_limit, out_mid_bf16, out_mid_fp8, out_mid_ue8m0);
}

template <int kRowWarps, int kTokWarps, int kTokPerWarp, bool kInline>
__device__ __forceinline__ void exec_dsv41_mxfp4_down_exact_f64(
    const Mxfp4GroupDesc& desc,
    const int32_t* __restrict__ assign_slot_ptr,
    const int16_t* __restrict__ inline_slot,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  constexpr int kBTile = 8;
  constexpr int kPadded = 144;
  constexpr int kTotalWarps = kRowWarps * kTokWarps;
  constexpr int kTileM = kTokWarps * kTokPerWarp;
  constexpr int kWarpStageBytes = 32 * kPadded;

  const int32_t cta_row0 = static_cast<int32_t>(blockIdx.x) * (kRowWarps * 32);
  if (cta_row0 >= hidden_dim) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_w = (kRowWarps == 1) ? 0 : (warp % kRowWarps);
  const int32_t tok_w = (kTokWarps == 1) ? 0 : (warp / kRowWarps);
  const int32_t row0 = cta_row0 + row_w * 32;
  const bool warp_valid = (row0 < hidden_dim); /* Warp-uniform since (hidden_dim & 31) == 0! */
  const int32_t row = row0 + lane;

  const int32_t k_blks = inter_dim >> 5;
  const int32_t half_k = inter_dim >> 1;
  const int32_t num_tiles = (k_blks + kBTile - 1) / kBTile;

  __shared__ alignas(16) uint8_t smem_w[2][kRowWarps][kWarpStageBytes];
  __shared__ alignas(16) uint32_t smem_a_lo[2][kTileM][kBTile][8];
  __shared__ alignas(16) uint32_t smem_a_mid[2][kTileM][kBTile][8];
  __shared__ alignas(16) uint32_t smem_a_hi[2][kTileM][kBTile][8];
  __shared__ uint8_t smem_a_sc[2][kTileM][kBTile];

  const uint8_t* s_row = warp_valid ? (desc.w2_scale + static_cast<size_t>(row) * k_blks) : nullptr;
  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;

  auto issue_w = [&](int stage, int32_t b_base, int32_t b_cnt) {
    if (warp_valid && load_u4 < b_cnt) {
      constexpr int kRowsPerW = 32 / kTokWarps;
      const int32_t r_start = tok_w * kRowsPerW;
      uint8_t* dst = smem_w[stage][row_w];
      const size_t byte_off = static_cast<size_t>(b_base + load_u4) * 16;
#pragma unroll
      for (int rr = 0; rr < kRowsPerW; rr += 4) {
        const int32_t r_loc = r_start + rr + load_r;
        dsv41_cp_async_cg_16(
            dst + r_loc * kPadded + load_u4 * 16,
            desc.w2_fp4 + static_cast<size_t>(row0 + r_loc) * half_k + byte_off);
      }
    }
    dsv41_cp_async_commit();
  };

  auto sync_cta = [&]() {
    if constexpr (kTotalWarps > 1) __syncthreads();
    else __syncwarp();
  };

  for (int32_t m_off = 0; m_off < desc.count; m_off += kTileM) {
    const int32_t chunk = (kTileM == 1) ? 1 : min(kTileM, desc.count - m_off);
    int32_t my_aidx[kTokPerWarp];
    bool my_valid[kTokPerWarp];
#pragma unroll
    for (int tp = 0; tp < kTokPerWarp; ++tp) {
      const int32_t t_loc = tok_w * kTokPerWarp + tp;
      my_valid[tp] = (t_loc < chunk);
      my_aidx[tp] = my_valid[tp] ? (desc.assign_start + m_off + t_loc) : 0;
    }

    auto load_a = [&](int stage, int32_t b_base, int32_t b_cnt) {
      const int32_t total_q = b_cnt * 8;
      constexpr int kThreadsPerTok = kRowWarps * 32;
#pragma unroll
      for (int tp = 0; tp < kTokPerWarp; ++tp) {
        if (!my_valid[tp]) continue;
        const int32_t t_loc = tok_w * kTokPerWarp + tp;
        const uint8_t* m_row = mid_fp8 + static_cast<size_t>(my_aidx[tp]) * inter_dim;
        const uint8_t* m_sc_row = mid_ue8m0 + static_cast<size_t>(my_aidx[tp]) * k_blks;
        for (int32_t idx = row_w * 32 + lane; idx < total_q; idx += kThreadsPerTok) {
          const int32_t b_loc = idx >> 3;
          const int32_t q = idx & 7;
          const int32_t b_abs = b_base + b_loc;
          const uint32_t a4 = __ldg(reinterpret_cast<const uint32_t*>(m_row + static_cast<size_t>(b_abs) * 32) + q);
          uint32_t lo4, md4, hi4;
          dsv41_pack_a_fp8_quad_to_dp4a(a4, lo4, md4, hi4);
          smem_a_lo[stage][t_loc][b_loc][q] = lo4;
          smem_a_mid[stage][t_loc][b_loc][q] = md4;
          smem_a_hi[stage][t_loc][b_loc][q] = hi4;
          if (q == 0) smem_a_sc[stage][t_loc][b_loc] = __ldg(m_sc_row + b_abs);
        }
      }
    };

    double acc[kTokPerWarp];
#pragma unroll
    for (int tp = 0; tp < kTokPerWarp; ++tp) acc[tp] = 0.0;

    const int32_t b_cnt0 = min(kBTile, k_blks);
    issue_w(0, 0, b_cnt0);
    load_a(0, 0, b_cnt0);

    if constexpr (kTokWarps == 1) {
      for (int32_t tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile & 1;
        const int next_stage = stage ^ 1;
        const int32_t b_base = tile * kBTile;
        const int32_t b_cnt = min(kBTile, k_blks - b_base);
        const bool has_next = (tile + 1 < num_tiles);
        const int32_t next_b = (tile + 1) * kBTile;
        const int32_t next_cnt = has_next ? min(kBTile, k_blks - next_b) : 0;

        if (has_next) {
          __syncwarp();
          issue_w(next_stage, next_b, next_cnt);
        }
        if (has_next) dsv41_cp_async_wait<1>(); else dsv41_cp_async_wait<0>();
        sync_cta();

        if (warp_valid) {
          const uint8_t* my_w = smem_w[stage][row_w] + lane * kPadded;
          for (int32_t b_loc = 0; b_loc < b_cnt; ++b_loc) {
            const uint4 w_u4 = *reinterpret_cast<const uint4*>(my_w + b_loc * 16);
            const uint8_t ws = __ldg(s_row + b_base + b_loc);
            uint32_t w4[8];
            dsv41_unpack_w_u4_to_w4(w_u4, w4);
#pragma unroll
            for (int tp = 0; tp < kTokPerWarp; ++tp) {
              if (my_valid[tp]) {
                const int32_t d_i32 = dsv41_dot32_w4_dp4a(
                    w4, smem_a_lo[stage][tp][b_loc], smem_a_mid[stage][tp][b_loc], smem_a_hi[stage][tp][b_loc]);
                acc[tp] = __dadd_rn(acc[tp], f64_term_i32_pow2_m10_fast(d_i32, ws, smem_a_sc[stage][tp][b_loc]));
              }
            }
          }
        }
        if (has_next) load_a(next_stage, next_b, next_cnt);
      }
    } else {
      dsv41_cp_async_wait<0>();
      sync_cta();
      for (int32_t tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile & 1;
        const int next_stage = stage ^ 1;
        const int32_t b_base = tile * kBTile;
        const int32_t b_cnt = min(kBTile, k_blks - b_base);
        const bool has_next = (tile + 1 < num_tiles);
        if (has_next) {
          const int32_t next_b = (tile + 1) * kBTile;
          const int32_t next_cnt = min(kBTile, k_blks - next_b);
          issue_w(next_stage, next_b, next_cnt);
          load_a(next_stage, next_b, next_cnt);
        }

        if (warp_valid && my_valid[0]) {
          const uint8_t* my_w = smem_w[stage][row_w] + lane * kPadded;
          for (int32_t b_loc = 0; b_loc < b_cnt; ++b_loc) {
            const uint4 w_u4 = *reinterpret_cast<const uint4*>(my_w + b_loc * 16);
            const uint8_t ws = __ldg(s_row + b_base + b_loc);
            uint32_t w4[8];
            dsv41_unpack_w_u4_to_w4(w_u4, w4);
#pragma unroll
            for (int tp = 0; tp < kTokPerWarp; ++tp) {
              if (my_valid[tp]) {
                const int32_t t_loc = tok_w * kTokPerWarp + tp;
                const int32_t d_i32 = dsv41_dot32_w4_dp4a(
                    w4, smem_a_lo[stage][t_loc][b_loc], smem_a_mid[stage][t_loc][b_loc], smem_a_hi[stage][t_loc][b_loc]);
                acc[tp] = __dadd_rn(acc[tp], f64_term_i32_pow2_m10_fast(d_i32, ws, smem_a_sc[stage][t_loc][b_loc]));
              }
            }
          }
        }
        if (has_next) {
          dsv41_cp_async_wait<0>();
          sync_cta();
        }
      }
    }

    if (warp_valid) {
#pragma unroll
      for (int tp = 0; tp < kTokPerWarp; ++tp) {
        if (my_valid[tp]) {
          const int32_t aidx = my_aidx[tp];
          const int32_t slot = kInline ? static_cast<int32_t>(inline_slot[aidx])
                                       : __ldg(assign_slot_ptr + aidx);
          out_slots_bf16[static_cast<size_t>(slot) * hidden_dim + row] =
              __float2bfloat16_rn(static_cast<float>(acc[tp]));
        }
      }
    }
    if (m_off + kTileM < desc.count) sync_cta();
  }
}

template <int kRowWarps, int kTokWarps, int kTokPerWarp>
__launch_bounds__(kRowWarps * kTokWarps * 32, (kRowWarps * kTokWarps <= 4 ? 4 : 3))
__global__ void dsv41_mxfp4_down_exact_f64_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_slot,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  const Mxfp4GroupDesc desc = groups[static_cast<int32_t>(blockIdx.y)];
  exec_dsv41_mxfp4_down_exact_f64<kRowWarps, kTokWarps, kTokPerWarp, false>(
      desc, assign_slot, nullptr, mid_fp8, mid_ue8m0, hidden_dim, inter_dim, out_slots_bf16);
}

template <int kRowWarps, int kTokWarps, int kTokPerWarp>
__launch_bounds__(kRowWarps * kTokWarps * 32, (kRowWarps * kTokWarps <= 4 ? 4 : 3))
__global__ void dsv41_mxfp4_down_exact_f64_inline_kernel(
    const __grid_constant__ Mxfp4InlineDnMeta meta,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  const Mxfp4InlineDnGroup& mg = meta.g[static_cast<int32_t>(blockIdx.y)];
  Mxfp4GroupDesc desc{nullptr, nullptr, nullptr, nullptr, mg.w2_fp4, mg.w2_scale,
                      static_cast<int32_t>(mg.assign_start), static_cast<int32_t>(mg.count)};
  exec_dsv41_mxfp4_down_exact_f64<kRowWarps, kTokWarps, kTokPerWarp, true>(
      desc, nullptr, meta.slot, mid_fp8, mid_ue8m0, hidden_dim, inter_dim, out_slots_bf16);
}

/* Fast non-strict Double-Single MXFP4 Down (w2) projection (scalar fallback). */
template <int kTileM, int kMinBlocks>
__launch_bounds__(128, kMinBlocks)
__global__ void dsv41_mxfp4_down_kernel(
    const Mxfp4GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ assign_slot,
    const uint8_t* __restrict__ mid_fp8,
    const uint8_t* __restrict__ mid_ue8m0,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_slots_bf16) {
  const int32_t g = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= hidden_dim) return;
  const int32_t row1 = row0 + 1;
  const bool has_r1 = (row1 < hidden_dim);

  const Mxfp4GroupDesc desc = groups[g];
  const int32_t k_blks = inter_dim >> 5;
  const uint4* w0_row = reinterpret_cast<const uint4*>(desc.w2_fp4 + static_cast<size_t>(row0) * (inter_dim >> 1));
  const uint8_t* s0_row = desc.w2_scale + static_cast<size_t>(row0) * k_blks;
  const uint4* w1_row = has_r1
                            ? reinterpret_cast<const uint4*>(desc.w2_fp4 + static_cast<size_t>(row1) * (inter_dim >> 1))
                            : w0_row;
  const uint8_t* s1_row = has_r1 ? (desc.w2_scale + static_cast<size_t>(row1) * k_blks) : s0_row;

  for (int32_t off = 0; off < desc.count; off += kTileM) {
    const int32_t chunk = (kTileM == 1) ? 1 : min(kTileM, desc.count - off);
    int32_t aidxs[kTileM];
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      aidxs[t] = (t < chunk) ? (desc.assign_start + off + t) : 0;
    }

    float acc0_hi[kTileM], acc0_lo[kTileM];
    float acc1_hi[kTileM], acc1_lo[kTileM];
#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      acc0_hi[t] = 0.0f;
      acc0_lo[t] = 0.0f;
      acc1_hi[t] = 0.0f;
      acc1_lo[t] = 0.0f;
    }

    for (int32_t b = lane; b < k_blks; b += 32) {
      const uint4 dw0 = __ldg(w0_row + b);
      const uint8_t ds0_u8 = __ldg(s0_row + b);
      const uint4 dw1 = has_r1 ? __ldg(w1_row + b) : make_uint4(0u, 0u, 0u, 0u);
      const uint8_t ds1_u8 = has_r1 ? __ldg(s1_row + b) : 0u;
      int32_t d0_i32[kTileM], d1_i32[kTileM];
      dot32_u4_dual_mt_i32<kTileM>(dw0, dw1, mid_fp8, aidxs, inter_dim, b, chunk, d0_i32, d1_i32);
#pragma unroll
      for (int t = 0; t < kTileM; ++t) {
        if (t < chunk) {
          const uint8_t as_u8 = __ldg(mid_ue8m0 + static_cast<size_t>(aidxs[t]) * k_blks + b);
          ds_accum_i32_pow2_m10(acc0_hi[t], acc0_lo[t], d0_i32[t], ds0_u8, as_u8);
          if (has_r1) {
            ds_accum_i32_pow2_m10(acc1_hi[t], acc1_lo[t], d1_i32[t], ds1_u8, as_u8);
          }
        }
      }
    }

#pragma unroll
    for (int t = 0; t < kTileM; ++t) {
      if (t < chunk) {
        const float v0 = warp_sum_ds(acc0_hi[t], acc0_lo[t]);
        const float v1 = has_r1 ? warp_sum_ds(acc1_hi[t], acc1_lo[t]) : 0.0f;
        if (lane == 0) {
          const int32_t slot = __ldg(assign_slot + aidxs[t]);
          const size_t base = static_cast<size_t>(slot) * hidden_dim + row0;
          out_slots_bf16[base] = __float2bfloat16_rn(v0);
          if (has_r1) out_slots_bf16[base + 1] = __float2bfloat16_rn(v1);
        }
      }
    }
  }
}

static inline int32_t dsv41_quant_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // namespace

extern "C" {

int32_t loom_dsv41_act_quant_mxfp8(
    void* stream, const void* x_bf16, int32_t rows, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8) {
  if (rows < 0 || k <= 0 || (k & 31) != 0) return -1;
  if (rows == 0) return 0;
  if (!x_bf16 || !out_fp8_u8 || !out_ue8m0_u8) return -1;
  const int32_t total = rows * (k >> 5);
  const bool aligned = ((reinterpret_cast<uintptr_t>(x_bf16) & 7u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(out_fp8_u8) & 3u) == 0u);
  if (aligned) {
    dsv41_act_quant_mxfp8_vec4_kernel<<<static_cast<uint32_t>((total + 15) / 16), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), rows, k,
        static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  } else {
    dsv41_act_quant_mxfp8_kernel<<<static_cast<uint32_t>((total + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), rows, k,
        static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  }
  return dsv41_quant_last_err();
}

int32_t loom_dsv41_act_quant_inplace_bf16(
    void* stream, void* inout_bf16, int32_t rows, int32_t k, int32_t mode) {
  if (rows < 0 || k <= 0 || !inout_bf16) return -1;
  if (rows == 0) return 0;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  if (mode == 1) {
    if ((k & 15) != 0) return -1;
    const int32_t total = rows * (k >> 4);
    dsv41_act_quant_inplace_fp4_b16_e4m3_kernel<<<static_cast<uint32_t>((total + 7) / 8), 128, 0, cu>>>(
        static_cast<__nv_bfloat16*>(inout_bf16), rows, k);
  } else if (mode == 0 || mode == 2) {
    if ((k & 31) != 0) return -1;
    const int32_t total = rows * (k >> 5);
    if ((reinterpret_cast<uintptr_t>(inout_bf16) & 7u) == 0u) {
      dsv41_act_quant_inplace_b32_vec4_kernel<<<static_cast<uint32_t>((total + 15) / 16), 128, 0, cu>>>(
          static_cast<__nv_bfloat16*>(inout_bf16), rows, k, mode);
    } else {
      dsv41_act_quant_inplace_b32_kernel<<<static_cast<uint32_t>((total + 3) / 4), 128, 0, cu>>>(
          static_cast<__nv_bfloat16*>(inout_bf16), rows, k, mode);
    }
  } else {
    return -1;
  }
  return dsv41_quant_last_err();
}

int32_t loom_dsv41_fp8_b32_gemm_bf16(
    void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b_fp8_u8,
    const void* b_ue8m0_32x32_u8, int32_t m, int32_t n, int32_t k, float beta, void* out_bf16) {
  if (m < 0 || n <= 0 || k <= 0 || (k & 31) != 0) return -1;
  if (m == 0) return 0;
  if (!a_fp8_u8 || !a_ue8m0_u8 || !b_fp8_u8 || !b_ue8m0_32x32_u8 || !out_bf16) return -1;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  if ((k & 127) == 0 && loom_cuda_has_sm120_mxfp8() != 0) {
    /* Keep kSplitK strictly independent of M so prefill (kMBlocks=4) and decode (kMBlocks=1) are 0-ULP bit-invariant! */
    const bool use_prefill_tile = (m > 8);
    const dim3 grid(static_cast<uint32_t>((n + 15) / 16),
                    static_cast<uint32_t>(use_prefill_tile ? ((m + 31) / 32) : ((m + 7) / 8)));
    auto launch_gemm = [&]<int kSK, int kMB>() {
      dsv41_fp8_b32_gemm_sm120_kernel<kSK, false, kMB><<<grid, kSK * 32, 0, cu>>>(
          static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
          static_cast<const uint8_t*>(b_fp8_u8), static_cast<const uint8_t*>(b_ue8m0_32x32_u8),
          m, n, k, k, k >> 5, n, beta, static_cast<__nv_bfloat16*>(out_bf16));
    };
    if (n >= 8192) {
      if (use_prefill_tile) launch_gemm.template operator()<2, 4>(); else launch_gemm.template operator()<2, 1>();
    } else if (n <= 2560 && k >= 2048) {
      if (use_prefill_tile) launch_gemm.template operator()<8, 4>(); else launch_gemm.template operator()<8, 1>();
    } else {
      if (use_prefill_tile) launch_gemm.template operator()<4, 4>(); else launch_gemm.template operator()<4, 1>();
    }
  } else {
    dsv41_fp8_b32_gemm_generic_kernel<<<dim3(static_cast<uint32_t>((n + 3) / 4), static_cast<uint32_t>(m)), 128, 0, cu>>>(
        static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
        static_cast<const uint8_t*>(b_fp8_u8), static_cast<const uint8_t*>(b_ue8m0_32x32_u8),
        m, n, k, beta, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return dsv41_quant_last_err();
}

int32_t loom_dsv41_wo_a_grouped_mxfp8_bf16(
    void* stream, const void* o_fp8_u8, const void* o_ue8m0_u8, const void* wo_a_fp8_u8,
    const void* wo_a_ue8m0_u8, int32_t num_tokens, int32_t o_groups, int32_t o_lora_rank,
    int32_t group_k, void* out_bf16) {
  if (num_tokens < 0 || o_groups <= 0 || o_lora_rank <= 0 || group_k <= 0) return -1;
  if (num_tokens == 0) return 0;
  if ((o_lora_rank & 31) != 0 || (group_k & 127) != 0) return -1;
  if (!o_fp8_u8 || !o_ue8m0_u8 || !wo_a_fp8_u8 || !wo_a_ue8m0_u8 || !out_bf16) return -1;
  const int32_t total_n = o_groups * o_lora_rank, a_stride = o_groups * group_k;
  const bool use_prefill_tile = (num_tokens > 8);
  const dim3 grid(static_cast<uint32_t>((total_n + 15) / 16),
                  static_cast<uint32_t>(use_prefill_tile ? ((num_tokens + 31) / 32) : ((num_tokens + 7) / 8)));
  auto launch = [&]<int kMB>() {
    dsv41_fp8_b32_gemm_sm120_kernel<2, true, kMB><<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(o_fp8_u8), static_cast<const uint8_t*>(o_ue8m0_u8),
        static_cast<const uint8_t*>(wo_a_fp8_u8), static_cast<const uint8_t*>(wo_a_ue8m0_u8),
        num_tokens, total_n, group_k, a_stride, a_stride >> 5, o_lora_rank, 0.0f,
        static_cast<__nv_bfloat16*>(out_bf16));
  };
  if (use_prefill_tile) launch.template operator()<4>(); else launch.template operator()<1>();
  return dsv41_quant_last_err();
}

int32_t loom_dsv41_mxfp4_moe_assigns_bf16_ex(
    void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const LoomMxfp4ExpertPtrs* experts_host,
    int32_t num_experts_total, const int32_t* assign_tok_host, const int32_t* assign_slot_host,
    const int32_t* assign_eid_host, const float* assign_weight_host, int32_t num_assigns,
    int32_t hidden_dim, int32_t inter_dim, float swiglu_limit, uint32_t flags,
    void* scratch_mid_bf16, void* scratch_mid_fp8, void* scratch_mid_ue8m0, void* out_slots_bf16) {
  if (num_assigns < 0 || hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim & 31) != 0 || (inter_dim & 31) != 0) return -1;
  if (num_assigns == 0) return 0;
  if (!a_fp8_u8 || !a_ue8m0_u8 || !experts_host || !assign_tok_host || !assign_slot_host ||
      !assign_eid_host || !assign_weight_host || !scratch_mid_bf16 || !scratch_mid_fp8 ||
      !scratch_mid_ue8m0 || !out_slots_bf16) return -1;

  int32_t order_stack[512];
  std::vector<int32_t> order_heap;
  int32_t* order_ptr = order_stack;
  if (num_assigns > 512) { order_heap.resize(static_cast<size_t>(num_assigns)); order_ptr = order_heap.data(); }
  for (int32_t i = 0; i < num_assigns; ++i) order_ptr[i] = i;
  std::sort(order_ptr, order_ptr + num_assigns, [&](int32_t a, int32_t b) {
    return (assign_eid_host[a] != assign_eid_host[b]) ? (assign_eid_host[a] < assign_eid_host[b])
                                                      : (assign_slot_host[a] < assign_slot_host[b]);
  });

  auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
  const size_t na_sz = static_cast<size_t>(num_assigns);
  size_t num_groups = 0;
  for (int32_t i = 0; i < num_assigns; ++i) {
    if (i == 0 || assign_eid_host[order_ptr[i]] != assign_eid_host[order_ptr[i - 1]]) ++num_groups;
  }
  const bool strict_0ulp = ((flags & LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP) != 0u);
  const int strict_tc_mode =
      loom::kernels::kernel_knob_int(loom::kernels::KernelKnob::kDsv41StrictTc); /* 0=scalar, 1=TC(fast flags==0), 2=FP64 */
  /* Under LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, ALWAYS use the 32-lane-full Exact-Int32 + Ascending-Serial-FP64
   * kernel (NEVER FP32 Tensor Core MMA!) across ALL legal 32-aligned H/I and ALL LOOM_DSV41_STRICT_TC values. */
  const bool use_exact_f64 = strict_0ulp || (strict_tc_mode == 2 &&
      !(((hidden_dim & 255) == 0) && ((inter_dim & 255) == 0) && (loom_cuda_has_sm120_mxfp8() != 0)));
  const bool use_sm120_fast_tc = (!use_exact_f64) && (strict_tc_mode > 0) &&
      ((hidden_dim & 255) == 0) && ((inter_dim & 255) == 0) && (loom_cuda_has_sm120_mxfp8() != 0);
  cudaStream_t cu = static_cast<cudaStream_t>(stream);

  auto launch_exact_pair = [&](int32_t max_g_cnt, auto&& launch_gu_fused, auto&& launch_gu_unfused,
                               auto&& launch_dn) -> int32_t {
    if (num_groups == 1) {
      /* ng=1: 16 rows/CTA (144 CTAs) x kTW parallel token warps fills 85% of 170 SMs; down 32 rows/CTA (160 CTAs)! */
      auto run_ng1 = [&]<int kTW>() -> int32_t {
        const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 15) / 16), 1u);
        launch_gu_unfused.template operator()<kTW, 1>(gu_grid, kTW * 32);
        const int32_t qrc = loom_dsv41_act_quant_mxfp8(stream, scratch_mid_bf16, num_assigns, inter_dim,
                                                       scratch_mid_fp8, scratch_mid_ue8m0);
        if (qrc != 0) return qrc;
        const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 31) / 32), 1u);
        launch_dn.template operator()<1, kTW, 1>(dn_grid, kTW * 32);
        return 0;
      };
      return (max_g_cnt <= 1) ? run_ng1.template operator()<1>()
           : (max_g_cnt <= 2) ? run_ng1.template operator()<2>()
                              : run_ng1.template operator()<4>();
    }
    /* ng>=2: 32 rows/CTA fused in-register MXFP8 mid-quant (0 mid_bf16 DRAM traffic)!
     * For max_g_cnt>=3, use kTokWarps=2 x kTokPerWarp=2 (128T/CTA -> 2x fewer weight unpacks & higher CTA occupancy!). */
    const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 31) / 32), static_cast<uint32_t>(num_groups));
    const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_groups));
    if (max_g_cnt <= 1) {
      launch_gu_fused.template operator()<1, 1>(gu_grid, 64);
      launch_dn.template operator()<2, 1, 1>(dn_grid, 64);
    } else if (max_g_cnt <= 2) {
      launch_gu_fused.template operator()<2, 1>(gu_grid, 128);
      launch_dn.template operator()<2, 2, 1>(dn_grid, 128);
    } else {
      launch_gu_fused.template operator()<2, 2>(gu_grid, 128);
      launch_dn.template operator()<2, 2, 2>(dn_grid, 128);
    }
    return 0;
  };

  auto launch_fast_tc_pair = [&](auto&& launch_gu_fused, auto&& launch_gu_unfused, auto&& launch_dn) -> int32_t {
    auto dispatch_fast = [&]<bool kFp64>() -> int32_t {
      const dim3 dn_grid(
          static_cast<uint32_t>((num_groups <= 2) ? ((hidden_dim + 15) / 16) : ((hidden_dim + 63) / 64)),
          static_cast<uint32_t>(num_groups));
      if (num_groups == 1) {
        /* 16 rows/CTA (144 CTAs) x 4-way Split-K (128T, 36.8 KB SMEM) saturates 170 SMs on ng=1 Dual-Bus waves! */
        const dim3 gu_grid_u(static_cast<uint32_t>((inter_dim + 15) / 16), 1u);
        launch_gu_unfused.template operator()<kFp64, 1, 4>(gu_grid_u, 128);
        const int32_t qrc = loom_dsv41_act_quant_mxfp8(stream, scratch_mid_bf16, num_assigns, inter_dim,
                                                       scratch_mid_fp8, scratch_mid_ue8m0);
        if (qrc != 0) return qrc;
      } else {
        const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 31) / 32), static_cast<uint32_t>(num_groups));
        if (num_groups <= 4) launch_gu_fused.template operator()<kFp64, 2>(gu_grid, 128);
        else launch_gu_fused.template operator()<kFp64, 1>(gu_grid, 64);
      }
      if (num_groups <= 2) launch_dn.template operator()<kFp64, 1, 3>(dn_grid, 96);
      else launch_dn.template operator()<kFp64, 4, 1>(dn_grid, 128);
      return 0;
    };
    return (strict_tc_mode == 2) ? dispatch_fast.template operator()<true>() : dispatch_fast.template operator()<false>();
  };

  /* Fast B=1 Hot Path: Inline Hardware Constant-Memory (__grid_constant__) — ZERO H2D, ZERO UVA stall! */
  if ((use_exact_f64 || use_sm120_fast_tc) &&
      num_groups <= static_cast<size_t>(kMaxInlineMxfp4Groups) &&
      num_assigns <= kMaxInlineMxfp4Assigns) {
    bool indices_i16 = true;
    for (int32_t i = 0; i < num_assigns; ++i) {
      const int32_t s = order_ptr[i];
      if (assign_tok_host[s] < 0 || assign_tok_host[s] > 32767 ||
          assign_slot_host[s] < 0 || assign_slot_host[s] > 32767) { indices_i16 = false; break; }
    }
    if (indices_i16) {
      Mxfp4InlineGuMeta gumeta{};
      Mxfp4InlineDnMeta dnmeta{};
      size_t g_idx = 0;
      int32_t max_group_count = 0;
      for (int32_t cur = 0; cur < num_assigns; ++g_idx) {
        const int32_t eid = assign_eid_host[order_ptr[cur]];
        if (eid < 0 || eid >= num_experts_total) return -1;
        const LoomMxfp4ExpertPtrs& ep = experts_host[eid];
        if (!ep.w1_fp4 || !ep.w1_scale || !ep.w3_fp4 || !ep.w3_scale || !ep.w2_fp4 || !ep.w2_scale) return -1;
        const int32_t start = cur;
        while (cur < num_assigns && assign_eid_host[order_ptr[cur]] == eid) {
          const int32_t src = order_ptr[cur];
          gumeta.tok[cur] = static_cast<int16_t>(assign_tok_host[src]);
          gumeta.weight[cur] = assign_weight_host[src];
          dnmeta.slot[cur] = static_cast<int16_t>(assign_slot_host[src]);
          ++cur;
        }
        const int32_t g_cnt = cur - start;
        if (g_cnt > max_group_count) max_group_count = g_cnt;
        const int16_t st16 = static_cast<int16_t>(start), cnt16 = static_cast<int16_t>(g_cnt);
        gumeta.g[g_idx] = {static_cast<const uint8_t*>(ep.w1_fp4), static_cast<const uint8_t*>(ep.w1_scale),
                           static_cast<const uint8_t*>(ep.w3_fp4), static_cast<const uint8_t*>(ep.w3_scale), st16, cnt16};
        dnmeta.g[g_idx] = {static_cast<const uint8_t*>(ep.w2_fp4), static_cast<const uint8_t*>(ep.w2_scale), st16, cnt16};
      }
      int32_t prc = 0;
      if (use_exact_f64) {
        prc = launch_exact_pair(
            max_group_count,
            [&]<int kTW, int kTP>(dim3 g, int thr) {
              dsv41_mxfp4_gate_up_exact_f64_inline_kernel<kTW, kTP, true><<<g, thr, 0, cu>>>(
                  gumeta, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
                  hidden_dim, inter_dim, swiglu_limit, nullptr,
                  static_cast<uint8_t*>(scratch_mid_fp8), static_cast<uint8_t*>(scratch_mid_ue8m0));
            },
            [&]<int kTW, int kTP>(dim3 g, int thr) {
              dsv41_mxfp4_gate_up_exact_f64_inline_kernel<kTW, kTP, false><<<g, thr, 0, cu>>>(
                  gumeta, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
                  hidden_dim, inter_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16),
                  nullptr, nullptr);
            },
            [&]<int kRW, int kTW, int kTP>(dim3 g, int thr) {
              dsv41_mxfp4_down_exact_f64_inline_kernel<kRW, kTW, kTP><<<g, thr, 0, cu>>>(
                  dnmeta, static_cast<const uint8_t*>(scratch_mid_fp8), static_cast<const uint8_t*>(scratch_mid_ue8m0),
                  hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_slots_bf16));
            });
      } else {
        prc = launch_fast_tc_pair(
            [&]<bool kFp64, int kSK>(dim3 g, int thr) {
              dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_inline_kernel<kFp64, 2, kSK, true><<<g, thr, 0, cu>>>(
                  gumeta, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
                  hidden_dim, inter_dim, swiglu_limit, nullptr,
                  static_cast<uint8_t*>(scratch_mid_fp8), static_cast<uint8_t*>(scratch_mid_ue8m0));
            },
            [&]<bool kFp64, int kRW, int kSK>(dim3 g, int thr) {
              dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_inline_kernel<kFp64, kRW, kSK, false><<<g, thr, 0, cu>>>(
                  gumeta, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
                  hidden_dim, inter_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16),
                  nullptr, nullptr);
            },
            [&]<bool kFp64, int kRW, int kSK>(dim3 g, int thr) {
              dsv41_mxfp4_down_k256_tc_sm120_strict_inline_kernel<kFp64, kRW, kSK><<<g, thr, 0, cu>>>(
                  dnmeta, static_cast<const uint8_t*>(scratch_mid_fp8), static_cast<const uint8_t*>(scratch_mid_ue8m0),
                  hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_slots_bf16));
            });
      }
      if (prc != 0) return prc;
      return dsv41_quant_last_err();
    }
  }

  const size_t off_tok = align64(num_groups * sizeof(Mxfp4GroupDesc));
  const size_t off_slot = align64(off_tok + na_sz * sizeof(int32_t));
  const size_t off_weight = align64(off_slot + na_sz * sizeof(int32_t));
  const size_t total_blob = off_weight + na_sz * sizeof(float);
  Mxfp4RingSlot* rs = mxfp4_ring().acquire(total_blob);
  if (!rs) return -2;

  auto* h_groups = reinterpret_cast<Mxfp4GroupDesc*>(rs->h_blob);
  auto* h_tok = reinterpret_cast<int32_t*>(rs->h_blob + off_tok);
  auto* h_slot = reinterpret_cast<int32_t*>(rs->h_blob + off_slot);
  auto* h_weight = reinterpret_cast<float*>(rs->h_blob + off_weight);

  size_t g_idx = 0;
  int32_t max_group_count = 0;
  for (int32_t cur = 0; cur < num_assigns; ) {
    const int32_t eid = assign_eid_host[order_ptr[cur]];
    if (eid < 0 || eid >= num_experts_total) return -1;
    const LoomMxfp4ExpertPtrs& ep = experts_host[eid];
    if (!ep.w1_fp4 || !ep.w1_scale || !ep.w3_fp4 || !ep.w3_scale || !ep.w2_fp4 || !ep.w2_scale) return -1;
    const int32_t start = cur;
    while (cur < num_assigns && assign_eid_host[order_ptr[cur]] == eid) {
      const int32_t src = order_ptr[cur];
      h_tok[cur] = assign_tok_host[src]; h_slot[cur] = assign_slot_host[src]; h_weight[cur] = assign_weight_host[src];
      ++cur;
    }
    const int32_t g_cnt = cur - start;
    if (g_cnt > max_group_count) max_group_count = g_cnt;
    h_groups[g_idx++] = {
        static_cast<const uint8_t*>(ep.w1_fp4), static_cast<const uint8_t*>(ep.w1_scale),
        static_cast<const uint8_t*>(ep.w3_fp4), static_cast<const uint8_t*>(ep.w3_scale),
        static_cast<const uint8_t*>(ep.w2_fp4), static_cast<const uint8_t*>(ep.w2_scale), start, g_cnt};
  }

  const uint8_t* dev_blob_base = rs->d_mapped_blob;
  if (dev_blob_base != nullptr) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
  } else {
    if (cudaMemcpyAsync(rs->d_blob, rs->h_blob, total_blob, cudaMemcpyHostToDevice, cu) != cudaSuccess) return -3;
    dev_blob_base = rs->d_blob;
  }
  const auto* d_groups = reinterpret_cast<const Mxfp4GroupDesc*>(dev_blob_base);
  const auto* d_tok = reinterpret_cast<const int32_t*>(dev_blob_base + off_tok);
  const auto* d_slot = reinterpret_cast<const int32_t*>(dev_blob_base + off_slot);
  const auto* d_weight = reinterpret_cast<const float*>(dev_blob_base + off_weight);

  if (use_exact_f64) {
    const int32_t prc = launch_exact_pair(
        max_group_count,
        [&]<int kTW, int kTP>(dim3 g, int thr) {
          dsv41_mxfp4_gate_up_exact_f64_kernel<kTW, kTP, true><<<g, thr, 0, cu>>>(
              d_groups, d_tok, d_weight, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
              hidden_dim, inter_dim, swiglu_limit, nullptr,
              static_cast<uint8_t*>(scratch_mid_fp8), static_cast<uint8_t*>(scratch_mid_ue8m0));
        },
        [&]<int kTW, int kTP>(dim3 g, int thr) {
          dsv41_mxfp4_gate_up_exact_f64_kernel<kTW, kTP, false><<<g, thr, 0, cu>>>(
              d_groups, d_tok, d_weight, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
              hidden_dim, inter_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16),
              nullptr, nullptr);
        },
        [&]<int kRW, int kTW, int kTP>(dim3 g, int thr) {
          dsv41_mxfp4_down_exact_f64_kernel<kRW, kTW, kTP><<<g, thr, 0, cu>>>(
              d_groups, d_slot, static_cast<const uint8_t*>(scratch_mid_fp8), static_cast<const uint8_t*>(scratch_mid_ue8m0),
              hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_slots_bf16));
        });
    if (prc != 0) return prc;
  } else if (use_sm120_fast_tc) {
    const int32_t prc = launch_fast_tc_pair(
        [&]<bool kFp64, int kSK>(dim3 g, int thr) {
          dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_kernel<kFp64, 2, kSK, true><<<g, thr, 0, cu>>>(
              d_groups, d_tok, d_weight, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
              hidden_dim, inter_dim, swiglu_limit, nullptr,
              static_cast<uint8_t*>(scratch_mid_fp8), static_cast<uint8_t*>(scratch_mid_ue8m0));
        },
        [&]<bool kFp64, int kRW, int kSK>(dim3 g, int thr) {
          dsv41_mxfp4_gate_up_swiglu_k256_tc_sm120_strict_kernel<kFp64, kRW, kSK, false><<<g, thr, 0, cu>>>(
              d_groups, d_tok, d_weight, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
              hidden_dim, inter_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16),
              nullptr, nullptr);
        },
        [&]<bool kFp64, int kRW, int kSK>(dim3 g, int thr) {
          dsv41_mxfp4_down_k256_tc_sm120_strict_kernel<kFp64, kRW, kSK><<<g, thr, 0, cu>>>(
              d_groups, d_slot, static_cast<const uint8_t*>(scratch_mid_fp8), static_cast<const uint8_t*>(scratch_mid_ue8m0),
              hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_slots_bf16));
        });
    if (prc != 0) return prc;
  } else {
    const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 3) / 4), static_cast<uint32_t>(num_groups));
    const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 7) / 8), static_cast<uint32_t>(num_groups));
    auto launch_scalar = [&]<int kTileM, int kMinBlk>() -> int32_t {
      dsv41_mxfp4_gate_up_swiglu_kernel<kTileM, kMinBlk><<<gu_grid, 128, 0, cu>>>(
          d_groups, d_tok, d_weight, static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
          hidden_dim, inter_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16));
      int32_t rc = loom_dsv41_act_quant_mxfp8(stream, scratch_mid_bf16, num_assigns, inter_dim,
                                              scratch_mid_fp8, scratch_mid_ue8m0);
      if (rc != 0) return rc;
      dsv41_mxfp4_down_kernel<kTileM, kMinBlk><<<dn_grid, 128, 0, cu>>>(
          d_groups, d_slot, static_cast<const uint8_t*>(scratch_mid_fp8), static_cast<const uint8_t*>(scratch_mid_ue8m0),
          hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_slots_bf16));
      return 0;
    };
    const int32_t rc = (max_group_count <= 1) ? launch_scalar.template operator()<1, 6>()
                     : (max_group_count <= 2) ? launch_scalar.template operator()<2, 4>()
                     : (max_group_count <= 4) ? launch_scalar.template operator()<4, 4>()
                                              : launch_scalar.template operator()<6, 4>();
    if (rc != 0) return rc;
  }
  return dsv41_quant_last_err();
}

int32_t loom_dsv41_mxfp4_moe_assigns_bf16(
    void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const LoomMxfp4ExpertPtrs* experts_host,
    int32_t num_experts_total, const int32_t* assign_tok_host, const int32_t* assign_slot_host,
    const int32_t* assign_eid_host, const float* assign_weight_host, int32_t num_assigns,
    int32_t hidden_dim, int32_t inter_dim, float swiglu_limit,
    void* scratch_mid_bf16, void* scratch_mid_fp8, void* scratch_mid_ue8m0, void* out_slots_bf16) {
  return loom_dsv41_mxfp4_moe_assigns_bf16_ex(
      stream, a_fp8_u8, a_ue8m0_u8, experts_host, num_experts_total,
      assign_tok_host, assign_slot_host, assign_eid_host, assign_weight_host,
      num_assigns, hidden_dim, inter_dim, swiglu_limit, LOOM_MOE_FLAG_NONE,
      scratch_mid_bf16, scratch_mid_fp8, scratch_mid_ue8m0, out_slots_bf16);
}

}  // extern "C"
