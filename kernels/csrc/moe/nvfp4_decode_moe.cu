/*
 * Loom Native SM120 Decode NVFP4 Fused MoE & Small-M Linear Kernels (1 <= M <= 8)
 *
 * Designed specifically for Decode / Speculative-Verify (M = 1..8) where CUTLASS
 * 128x128 block-scaled Grouped/Single GEMM wastes >95% of TensorCore M-tiles and
 * incurs 6-21 ms/step of host setup + WDDM API/ring-event overhead across 41 layers:
 *   - Uses native Blackwell SM120 hardware `cvt.rn.f16x2.e2m1x2` (`__nv_cvt_fp4x2_to_halfraw2`)
 *     with 100% coalesced 256 B/warp (uint2 x 32 lanes) GDDR7 weight streaming.
 *   - Reads CUTLASS-swizzled UE4M3 scale factors directly in-place (zero duplicate scales).
 *   - Fuses Gate + Up + Clamped SwiGLU in registers (eliminating intermediate HBM round-trips).
 *   - Exact W4A4 block-16 quantization + fixed K-reduction order guarantees 0-ULP M=1..8
 *     bit-invariance AND exact parity with CPU Zen 5 AVX-512 Path C (`emulate_w4a4=true`).
 *   - 128-slot ring buffer eliminates host ring contention and WDDM sync stalls.
 */
#include "../common/cuda_internal_ops.h"
#include "../common/kernel_env.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

inline void clear_cuda_err() { (void)cudaGetLastError(); }

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float2 unpack_bf16x2_u32(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ float2 unpack_fp4x2_e2m1_f32(uint8_t byte) {
  const __half2 h2 = static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  return __half22float2(h2);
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

__device__ __forceinline__ float decode_e2m1_nib_f32(uint8_t nib) {
  const float sign = (nib & 8u) ? -1.0f : 1.0f;
  const uint32_t mag = nib & 7u;
  /* Exact E2M1 table in registers (zero constant cache): {0, 0.5, 1, 1.5, 2, 3, 4, 6}. */
  float v = 0.0f;
  if (mag <= 3u) {
    v = static_cast<float>(mag) * 0.5f;
  } else if (mag == 4u) {
    v = 2.0f;
  } else if (mag == 5u) {
    v = 3.0f;
  } else if (mag == 6u) {
    v = 4.0f;
  } else {
    v = 6.0f;
  }
  return sign * v;
}

/* Read one UE4M3 block scale from CUTLASS Sm1xxBlkScaledConfig swizzled layout (zero extra memory!). */
__device__ __forceinline__ float load_swizzled_ue4m3(
    const uint32_t* __restrict__ sf_u32,
    int32_t row,
    int32_t blk16,
    int32_t k_tiles) {
  const uint32_t m_tile = static_cast<uint32_t>(row) >> 7;
  const uint32_t r1 = (static_cast<uint32_t>(row) >> 5) & 3u;
  const uint32_t r0 = static_cast<uint32_t>(row) & 31u;
  const uint32_t k_tile = static_cast<uint32_t>(blk16) >> 2;
  const uint32_t sub = static_cast<uint32_t>(blk16) & 3u;
  const uint32_t word_idx = ((m_tile * static_cast<uint32_t>(k_tiles) + k_tile) << 7) | (r0 << 2) | r1;
  const uint32_t word = __ldg(sf_u32 + word_idx);
  return decode_ue4m3_dev(static_cast<uint8_t>((word >> (sub << 3)) & 0xFFu));
}

__device__ __forceinline__ float clamped_swiglu_dev(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(limit, u));
  }
  return (g / (1.0f + expf(-g))) * u;
}

/* Quantize-dequantize one 16-element BF16 block -> exact BF16(e2m1 * ue4m3) WITHOUT folding input_scale!
 * Matches CPU `quantize_dequantize_bf16_w4a4` and CUTLASS NVFP4 block-scaled MMA to 0 ULP. */
__device__ __forceinline__ void quant_dequant_blk16_halfwarp(
    const __nv_bfloat16* __restrict__ src_blk,
    int32_t hlane,
    float input_scale,
    __nv_bfloat16* __restrict__ dst_blk) {
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in);
  const float v = __bfloat162float(__ldg(src_blk + hlane));
  float amax = fabsf(v);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const uint8_t sf_u8 = encode_ue4m3_rn_dev(amax * inv_6_in);
  const float sf_no_in = decode_ue4m3_dev(sf_u8);
  const float sf_full = sf_no_in * safe_in;
  const float inv_sf = (sf_full > 0.0f) ? (1.0f / sf_full) : 0.0f;
  const uint8_t nib = encode_e2m1_rn_dev(v * inv_sf);
  dst_blk[hlane] = __float2bfloat16_rn(decode_e2m1_nib_f32(nib) * sf_no_in);
}

/* ============================================================================
 * 1. Fast W4A4 Activation Quantize-Dequantize Kernels (16 threads per 16-elem block)
 * ============================================================================ */

/* Contiguous rows [m, k] -> W4A4 BF16 [m, k] (optionally also up_in_scale -> out_up_bf16). */
__launch_bounds__(256)
__global__ void quant_w4a4_contig_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t m,
    int32_t k,
    float gate_in_scale,
    float up_in_scale,
    bool diff_up,
    __nv_bfloat16* __restrict__ out_gate_bf16,
    __nv_bfloat16* __restrict__ out_up_bf16) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= m * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const size_t off = static_cast<size_t>(r) * k + static_cast<size_t>(b) * 16;
  quant_dequant_blk16_halfwarp(src_bf16 + off, hlane, gate_in_scale, out_gate_bf16 + off);
  if (diff_up && out_up_bf16) {
    quant_dequant_blk16_halfwarp(src_bf16 + off, hlane, up_in_scale, out_up_bf16 + off);
  }
}

/* Fused Gather + W4A4 Quantize-Dequantize for MoE input x_lat[row_to_tok[r]] -> x_q[r]. */
__launch_bounds__(256)
__global__ void gather_quant_w4a4_moe_kernel(
    const __nv_bfloat16* __restrict__ x_lat_bf16,
    const int32_t* __restrict__ row_to_tok,
    const float* __restrict__ row_gate_in,
    const float* __restrict__ row_up_in,
    int32_t total_rows,
    int32_t k,
    bool any_diff_up,
    __nv_bfloat16* __restrict__ out_gate_bf16,
    __nv_bfloat16* __restrict__ out_up_bf16) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= total_rows * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const int32_t tok = __ldg(row_to_tok + r);
  const size_t src_off = static_cast<size_t>(tok) * k + static_cast<size_t>(b) * 16;
  const size_t dst_off = static_cast<size_t>(r) * k + static_cast<size_t>(b) * 16;

  const float gin = __ldg(row_gate_in + r);
  quant_dequant_blk16_halfwarp(x_lat_bf16 + src_off, hlane, gin, out_gate_bf16 + dst_off);
  if (any_diff_up && out_up_bf16) {
    const float uin = __ldg(row_up_in + r);
    quant_dequant_blk16_halfwarp(x_lat_bf16 + src_off, hlane, uin, out_up_bf16 + dst_off);
  }
}

/* In-place per-row W4A4 Quantize-Dequantize of MoE intermediate `mid_bf16[total_rows, inter_dim]`. */
__launch_bounds__(256)
__global__ void quant_w4a4_mid_moe_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    const float* __restrict__ row_down_in,
    int32_t total_rows,
    int32_t k) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= total_rows * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const size_t off = static_cast<size_t>(r) * k + static_cast<size_t>(b) * 16;
  const float din = __ldg(row_down_in + r);
  quant_dequant_blk16_halfwarp(mid_bf16 + off, hlane, din, mid_bf16 + off);
}

/* ============================================================================
 * 2. Pure-Register SM120 NVFP4 Block-16 Dot Helpers (8+8 half split -> <=64 regs!)
 * ============================================================================ */

__device__ __forceinline__ float dot8_nvfp4_bf16(
    const float2 w0, const float2 w1, const float2 w2, const float2 w3,
    const uint4 x_u4,
    float init) {
  const float2 a0 = unpack_bf16x2_u32(x_u4.x);
  const float2 a1 = unpack_bf16x2_u32(x_u4.y);
  const float2 a2 = unpack_bf16x2_u32(x_u4.z);
  const float2 a3 = unpack_bf16x2_u32(x_u4.w);
  float d = init;
  d = fmaf(a0.x, w0.x, d); d = fmaf(a0.y, w0.y, d);
  d = fmaf(a1.x, w1.x, d); d = fmaf(a1.y, w1.y, d);
  d = fmaf(a2.x, w2.x, d); d = fmaf(a2.y, w2.y, d);
  d = fmaf(a3.x, w3.x, d); d = fmaf(a3.y, w3.y, d);
  return d;
}

template <int kM>
__device__ __forceinline__ void exec_gate_up_swiglu_warp(
    int32_t lane,
    int32_t row,
    int32_t inter_dim,
    int32_t k,
    const __nv_bfloat16* __restrict__ x_gate_base,
    const __nv_bfloat16* __restrict__ x_up_base,
    const uint8_t* __restrict__ gate_w,
    const uint32_t* __restrict__ gate_sf,
    float gate_alpha,
    const uint8_t* __restrict__ up_w,
    const uint32_t* __restrict__ up_sf,
    float up_alpha,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid_base) {
  float acc_g[kM];
  float acc_u[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc_g[t] = 0.0f;
    acc_u[t] = 0.0f;
  }

  const int32_t k_blks = k >> 4;
  const int32_t k_tiles = (k_blks + 3) >> 2;
  const int32_t x_stride_u4 = k >> 3;
  const uint2* gw_row = reinterpret_cast<const uint2*>(gate_w + static_cast<size_t>(row) * (k >> 1));
  const uint2* uw_row = reinterpret_cast<const uint2*>(up_w + static_cast<size_t>(row) * (k >> 1));
  const uint4* xg_u4 = reinterpret_cast<const uint4*>(x_gate_base);
  const uint4* xu_u4 = reinterpret_cast<const uint4*>(x_up_base);
  const bool same_x = (x_gate_base == x_up_base);

  for (int32_t b = lane; b < k_blks; b += 32) {
    const uint2 gv = __ldg(gw_row + b);
    const uint2 uv = __ldg(uw_row + b);
    const float gsf = load_swizzled_ue4m3(gate_sf, row, b, k_tiles);
    const float usf = load_swizzled_ue4m3(up_sf, row, b, k_tiles);
    const int32_t xk = b << 1;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t gw_u32 = half ? gv.y : gv.x;
      const uint32_t uw_u32 = half ? uv.y : uv.x;
      const float2 gw0 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(gw_u32));
      const float2 gw1 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(gw_u32 >> 8));
      const float2 gw2 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(gw_u32 >> 16));
      const float2 gw3 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(gw_u32 >> 24));
      const float2 uw0 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(uw_u32));
      const float2 uw1 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(uw_u32 >> 8));
      const float2 uw2 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(uw_u32 >> 16));
      const float2 uw3 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(uw_u32 >> 24));
#pragma unroll
      for (int t = 0; t < kM; ++t) {
        const uint4 xg = __ldg(xg_u4 + static_cast<size_t>(t) * x_stride_u4 + xk + half);
        acc_g[t] = fmaf(dot8_nvfp4_bf16(gw0, gw1, gw2, gw3, xg, 0.0f), gsf, acc_g[t]);
        if (same_x) {
          acc_u[t] = fmaf(dot8_nvfp4_bf16(uw0, uw1, uw2, uw3, xg, 0.0f), usf, acc_u[t]);
        } else {
          const uint4 xu = __ldg(xu_u4 + static_cast<size_t>(t) * x_stride_u4 + xk + half);
          acc_u[t] = fmaf(dot8_nvfp4_bf16(uw0, uw1, uw2, uw3, xu, 0.0f), usf, acc_u[t]);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sg = warp_reduce_sum_f32(acc_g[t]);
    const float su = warp_reduce_sum_f32(acc_u[t]);
    if (lane == 0) {
      /* Match BF16 intermediate rounding between Gate/Up GEMMs and SwiGLU! */
      const float g_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(sg, gate_alpha)));
      const float u_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(su, up_alpha)));
      out_mid_base[static_cast<size_t>(t) * inter_dim + row] =
          __float2bfloat16_rn(clamped_swiglu_dev(g_bf, u_bf, swiglu_limit));
    }
  }
}

template <int kM>
__device__ __forceinline__ void exec_down_2rows_warp(
    int32_t lane,
    int32_t row0,
    int32_t out_n,
    int32_t k,
    const __nv_bfloat16* __restrict__ x_mid_base,
    const uint8_t* __restrict__ down_w,
    const uint32_t* __restrict__ down_sf,
    float down_alpha,
    __nv_bfloat16* __restrict__ out_base) {
  const int32_t row1 = row0 + 1;
  const bool has_r1 = (row1 < out_n);

  float acc0[kM];
  float acc1[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }

  const int32_t k_blks = k >> 4;
  const int32_t k_tiles = (k_blks + 3) >> 2;
  const int32_t x_stride_u4 = k >> 3;
  const uint2* w0_row = reinterpret_cast<const uint2*>(down_w + static_cast<size_t>(row0) * (k >> 1));
  const uint2* w1_row = has_r1 ? reinterpret_cast<const uint2*>(down_w + static_cast<size_t>(row1) * (k >> 1)) : w0_row;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_mid_base);

  for (int32_t b = lane; b < k_blks; b += 32) {
    const uint2 v0 = __ldg(w0_row + b);
    const uint2 v1 = has_r1 ? __ldg(w1_row + b) : make_uint2(0u, 0u);
    const float sf0 = load_swizzled_ue4m3(down_sf, row0, b, k_tiles);
    const float sf1 = has_r1 ? load_swizzled_ue4m3(down_sf, row1, b, k_tiles) : 0.0f;
    const int32_t xk = b << 1;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t w0_u32 = half ? v0.y : v0.x;
      const uint32_t w1_u32 = half ? v1.y : v1.x;
      const float2 r0_w0 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w0_u32));
      const float2 r0_w1 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w0_u32 >> 8));
      const float2 r0_w2 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w0_u32 >> 16));
      const float2 r0_w3 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w0_u32 >> 24));
      const float2 r1_w0 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w1_u32));
      const float2 r1_w1 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w1_u32 >> 8));
      const float2 r1_w2 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w1_u32 >> 16));
      const float2 r1_w3 = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w1_u32 >> 24));
#pragma unroll
      for (int t = 0; t < kM; ++t) {
        const uint4 xh = __ldg(x_u4 + static_cast<size_t>(t) * x_stride_u4 + xk + half);
        acc0[t] = fmaf(dot8_nvfp4_bf16(r0_w0, r0_w1, r0_w2, r0_w3, xh, 0.0f), sf0, acc0[t]);
        if (has_r1) {
          acc1[t] = fmaf(dot8_nvfp4_bf16(r1_w0, r1_w1, r1_w2, r1_w3, xh, 0.0f), sf1, acc1[t]);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float s0 = warp_reduce_sum_f32(acc0[t]);
    const float s1 = has_r1 ? warp_reduce_sum_f32(acc1[t]) : 0.0f;
    if (lane == 0) {
      const size_t idx0 = static_cast<size_t>(t) * out_n + row0;
      out_base[idx0] = __float2bfloat16_rn(__fmul_rn(s0, down_alpha));
      if (has_r1) {
        out_base[idx0 + 1] = __float2bfloat16_rn(__fmul_rn(s1, down_alpha));
      }
    }
  }
}

/* ============================================================================
 * 3. Single-Expert / Shared-Expert / Dense-L0 Small-M Kernels (1 <= M <= 8)
 * ============================================================================ */

template <int kM>
__launch_bounds__(128, (kM <= 3 ? 6 : 4))
__global__ void nvfp4_single_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_gate,
    const __nv_bfloat16* __restrict__ x_up,
    const uint8_t* __restrict__ gate_w,
    const uint32_t* __restrict__ gate_sf,
    float gate_alpha,
    const uint8_t* __restrict__ up_w,
    const uint32_t* __restrict__ up_sf,
    float up_alpha,
    int32_t inter_dim,
    int32_t hidden_dim,
    float swiglu_limit,
    __nv_bfloat16* __restrict__ out_mid) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= inter_dim) return;
  exec_gate_up_swiglu_warp<kM>(lane, row, inter_dim, hidden_dim, x_gate, x_up,
                               gate_w, gate_sf, gate_alpha, up_w, up_sf, up_alpha,
                               swiglu_limit, out_mid);
}

template <int kM>
__launch_bounds__(128, (kM <= 3 ? 6 : 4))
__global__ void nvfp4_single_down_kernel(
    const __nv_bfloat16* __restrict__ x_mid,
    const uint8_t* __restrict__ down_w,
    const uint32_t* __restrict__ down_sf,
    float down_alpha,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= hidden_dim) return;
  exec_down_2rows_warp<kM>(lane, row0, hidden_dim, inter_dim, x_mid, down_w, down_sf, down_alpha, out_bf16);
}

/* ============================================================================
 * 4. Grouped Decode NVFP4 Routed MoE Kernels (Zero Divergence per Expert Block!)
 * ============================================================================ */

template <int kMaxM, typename Fn>
__device__ __forceinline__ void dispatch_me_dev(int32_t m_e, Fn&& fn) {
  if (m_e == 1) fn.template operator()<1>();
  else if constexpr (kMaxM >= 2) {
    if (m_e == 2) fn.template operator()<2>();
    else if constexpr (kMaxM >= 4) {
      if (m_e == 3) fn.template operator()<3>();
      else if (m_e == 4) fn.template operator()<4>();
      else if constexpr (kMaxM >= 6) {
        if (m_e == 5) fn.template operator()<5>();
        else if (m_e == 6) fn.template operator()<6>();
        else if constexpr (kMaxM >= 8) {
          if (m_e == 7) fn.template operator()<7>();
          else if (m_e == 8) fn.template operator()<8>();
        }
      }
    }
  }
}

template <int kMaxM>
__launch_bounds__(128, (kMaxM <= 4 ? 6 : 4))
__global__ void nvfp4_grouped_decode_gate_up_swiglu_kernel(
    const LoomNvfp4DecodeExpertDesc* __restrict__ experts,
    const __nv_bfloat16* __restrict__ x_gate_all, const __nv_bfloat16* __restrict__ x_up_all,
    int32_t hidden_dim, int32_t inter_dim, float swiglu_limit, __nv_bfloat16* __restrict__ out_mid_all) {
  const int32_t e = static_cast<int32_t>(blockIdx.y), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= inter_dim) return;
  const LoomNvfp4DecodeExpertDesc desc = experts[e];
  if (desc.m_e <= 0) return;
  const __nv_bfloat16* xg = x_gate_all + static_cast<size_t>(desc.row_start) * hidden_dim;
  const __nv_bfloat16* xu = (x_up_all && desc.up_input_scale != desc.gate_input_scale)
                                ? (x_up_all + static_cast<size_t>(desc.row_start) * hidden_dim) : xg;
  __nv_bfloat16* out_mid = out_mid_all + static_cast<size_t>(desc.row_start) * inter_dim;
  dispatch_me_dev<kMaxM>(desc.m_e, [&]<int M>() {
    exec_gate_up_swiglu_warp<M>(
        lane, row, inter_dim, hidden_dim, xg, xu, static_cast<const uint8_t*>(desc.gate_w),
        static_cast<const uint32_t*>(desc.gate_sf), desc.gate_alpha, static_cast<const uint8_t*>(desc.up_w),
        static_cast<const uint32_t*>(desc.up_sf), desc.up_alpha, swiglu_limit, out_mid);
  });
}

template <int kMaxM>
__launch_bounds__(128, (kMaxM <= 2 ? 6 : 4))
__global__ void nvfp4_grouped_decode_down_kernel(
    const LoomNvfp4DecodeExpertDesc* __restrict__ experts,
    const __nv_bfloat16* __restrict__ x_mid_all,
    int32_t hidden_dim, int32_t inter_dim, __nv_bfloat16* __restrict__ out_down_all) {
  const int32_t e = static_cast<int32_t>(blockIdx.y), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= hidden_dim) return;
  const LoomNvfp4DecodeExpertDesc desc = experts[e];
  if (desc.m_e <= 0) return;
  const __nv_bfloat16* xm = x_mid_all + static_cast<size_t>(desc.row_start) * inter_dim;
  __nv_bfloat16* out_d = out_down_all + static_cast<size_t>(desc.row_start) * hidden_dim;
  dispatch_me_dev<kMaxM>(desc.m_e, [&]<int M>() {
    exec_down_2rows_warp<M>(
        lane, row0, hidden_dim, inter_dim, xm, static_cast<const uint8_t*>(desc.down_w),
        static_cast<const uint32_t*>(desc.down_sf), desc.down_alpha, out_d);
  });
}

/* ============================================================================
 * 5. M15 Blackwell SM120 Native m16n8k64 NVFP4 Block-Scaled TensorCore Kernels
 *
 * Uses native SM120 hardware PTX:
 *   `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
 * combined with 128-byte coalesced warp-local SMEM staging (`8 KiB/block`, zero __syncthreads())
 * and in-register fused SwiGLU + block-16 NVFP4 quantization epilogue (eliminates mid-quant kernel!):
 *   - Sustains ~1,550 GB/s cold GDDR7 across ALL M=1..8 (eliminates 3.5x M=6..8 scalar ALU bottleneck!).
 *   - 100% 0-ULP bit-invariant across M=1..8 AND exact parity with CUTLASS SM120 FP4 TensorCore.
 * ============================================================================ */

__device__ __forceinline__ void mma_m16n8k64_nvfp4_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, "
      "{%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

/* Pack one 16-element BF16 block -> 8 packed E2M1 bytes + 1 UE4M3 scale byte (half-warp = 16 lanes). */
__device__ __forceinline__ void quant_pack_blk16_halfwarp(
    const __nv_bfloat16* __restrict__ src_blk,
    int32_t hlane,
    float input_scale,
    uint8_t* __restrict__ dst_fp4_8b,
    uint8_t* __restrict__ dst_sf_1b) {
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in);
  const float v = __bfloat162float(__ldg(src_blk + hlane));
  float amax = fabsf(v);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const uint8_t sf_u8 = encode_ue4m3_rn_dev(amax * inv_6_in);
  const float sf_full = decode_ue4m3_dev(sf_u8) * safe_in;
  const float inv_sf = (sf_full > 0.0f) ? (1.0f / sf_full) : 0.0f;
  const uint32_t nib = static_cast<uint32_t>(encode_e2m1_rn_dev(v * inv_sf));
  const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
  if ((hlane & 1) == 0) {
    dst_fp4_8b[hlane >> 1] = static_cast<uint8_t>((nib & 0x0Fu) | ((mate & 0x0Fu) << 4));
  }
  if (hlane == 0) {
    *dst_sf_1b = sf_u8;
  }
}

__launch_bounds__(256)
__global__ void quant_pack_nvfp4_contig_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t m,
    int32_t k,
    float gate_in_scale,
    float up_in_scale,
    bool diff_up,
    uint8_t* __restrict__ out_gate_fp4,
    uint8_t* __restrict__ out_gate_sf,
    uint8_t* __restrict__ out_up_fp4,
    uint8_t* __restrict__ out_up_sf) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= m * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const __nv_bfloat16* src = src_bf16 + static_cast<size_t>(r) * k + static_cast<size_t>(b) * 16;
  const size_t fp4_off = static_cast<size_t>(r) * (k >> 1) + static_cast<size_t>(b) * 8;
  const size_t sf_off = static_cast<size_t>(r) * k_blks + b;
  quant_pack_blk16_halfwarp(src, hlane, gate_in_scale, out_gate_fp4 + fp4_off, out_gate_sf + sf_off);
  if (diff_up && out_up_fp4 && out_up_sf) {
    quant_pack_blk16_halfwarp(src, hlane, up_in_scale, out_up_fp4 + fp4_off, out_up_sf + sf_off);
  }
}

__launch_bounds__(256)
__global__ void gather_quant_pack_nvfp4_moe_kernel(
    const __nv_bfloat16* __restrict__ x_lat_bf16,
    const int32_t* __restrict__ row_to_tok,
    const float* __restrict__ row_gate_in,
    const float* __restrict__ row_up_in,
    int32_t total_rows,
    int32_t k,
    bool any_diff_up,
    uint8_t* __restrict__ out_gate_fp4,
    uint8_t* __restrict__ out_gate_sf,
    uint8_t* __restrict__ out_up_fp4,
    uint8_t* __restrict__ out_up_sf) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= total_rows * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const int32_t tok = __ldg(row_to_tok + r);
  const __nv_bfloat16* src = x_lat_bf16 + static_cast<size_t>(tok) * k + static_cast<size_t>(b) * 16;
  const size_t fp4_off = static_cast<size_t>(r) * (k >> 1) + static_cast<size_t>(b) * 8;
  const size_t sf_off = static_cast<size_t>(r) * k_blks + b;
  const float gin = __ldg(row_gate_in + r);
  quant_pack_blk16_halfwarp(src, hlane, gin, out_gate_fp4 + fp4_off, out_gate_sf + sf_off);
  if (any_diff_up && out_up_fp4 && out_up_sf) {
    const float uin = __ldg(row_up_in + r);
    quant_pack_blk16_halfwarp(src, hlane, uin, out_up_fp4 + fp4_off, out_up_sf + sf_off);
  }
}

/* Warp-level fused epilogue: 16 output rows (row_base..row_base+15) across 1..8 tokens ->
 * BF16-rounded Gate/Up -> clamped SwiGLU -> BF16-rounded mid -> exact block-16 packed NVFP4 (e2m1 + ue4m3)! */
__device__ __forceinline__ void epilogue_swiglu_pack_nvfp4_warp(
    int32_t groupID,
    int32_t tid_g,
    int32_t row_base,
    int32_t inter_dim,
    int32_t row_start,
    int32_t m_e,
    float dg0, float dg1, float dg2, float dg3,
    float du0, float du1, float du2, float du3,
    float gate_alpha,
    float up_alpha,
    float down_in_scale,
    float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  const float safe_din = (down_in_scale > 0.0f) ? down_in_scale : 1.0f;
  const float inv_6_din = 1.0f / (6.0f * safe_din);
  const int32_t t0 = tid_g * 2;
  const int32_t t1 = t0 + 1;
  const int32_t blk16 = row_base >> 4;
  const int32_t fp4_stride = inter_dim >> 1;
  const int32_t sf_stride = inter_dim >> 4;

  auto emit_tok = [&](int32_t tok_local, float g_lo, float u_lo, float g_hi, float u_hi) {
    /* Always execute shfl across all 32 lanes unconditionally; gate only final global stores on tok_local < m_e! */
    const float g0_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g_lo, gate_alpha)));
    const float u0_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(u_lo, up_alpha)));
    const float g2_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g_hi, gate_alpha)));
    const float u2_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(u_hi, up_alpha)));
    const float m0 = __bfloat162float(__float2bfloat16_rn(clamped_swiglu_dev(g0_bf, u0_bf, swiglu_limit)));
    const float m2 = __bfloat162float(__float2bfloat16_rn(clamped_swiglu_dev(g2_bf, u2_bf, swiglu_limit)));

    float amax = fmaxf(fabsf(m0), fabsf(m2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));

    const uint8_t sf_u8 = encode_ue4m3_rn_dev(amax * inv_6_din);
    const float sf_full = decode_ue4m3_dev(sf_u8) * safe_din;
    const float inv_sf = (sf_full > 0.0f) ? (1.0f / sf_full) : 0.0f;

    const uint32_t nib0 = static_cast<uint32_t>(encode_e2m1_rn_dev(m0 * inv_sf));
    const uint32_t nib2 = static_cast<uint32_t>(encode_e2m1_rn_dev(m2 * inv_sf));
    const uint32_t mate0 = __shfl_xor_sync(0xFFFFFFFFu, nib0, 4); /* groupID ^ 1 */
    const uint32_t mate2 = __shfl_xor_sync(0xFFFFFFFFu, nib2, 4);

    /* Pack all 16 FP4 values (8 bytes) into a single aligned uint2 store by groupID == 0 (0-ULP identical!). */
    const uint32_t b0 = (nib0 & 0x0Fu) | ((mate0 & 0x0Fu) << 4);
    const uint32_t b2 = (nib2 & 0x0Fu) | ((mate2 & 0x0Fu) << 4);
    const uint32_t p0 = b0 | (__shfl_xor_sync(0xFFFFFFFFu, b0, 8) << 8);
    const uint32_t w0 = p0 | (__shfl_xor_sync(0xFFFFFFFFu, p0, 16) << 16);
    const uint32_t p2 = b2 | (__shfl_xor_sync(0xFFFFFFFFu, b2, 8) << 8);
    const uint32_t w2 = p2 | (__shfl_xor_sync(0xFFFFFFFFu, p2, 16) << 16);

    if (tok_local < m_e && groupID == 0) {
      const size_t r_abs = static_cast<size_t>(row_start + tok_local);
      *reinterpret_cast<uint2*>(out_mid_fp4 + r_abs * fp4_stride + (row_base >> 1)) = make_uint2(w0, w2);
      out_mid_sf[r_abs * sf_stride + blk16] = sf_u8;
    }
  };

  emit_tok(t0, dg0, du0, dg2, du2);
  emit_tok(t1, dg1, du1, dg3, du3);
}

/* Shared warp-local SMEM128 K-loop for Gate+Up (supports both full-K and Split-K=4). */
template <bool kAligned256>
__device__ __forceinline__ void exec_tc_gate_up_kloop_warp(
    uint32_t (&s_w)[16][32], int32_t lane, int32_t row_base, int32_t hidden_dim,
    int32_t row_start, int32_t m_e, int32_t kt_start, int32_t kt_step,
    const uint32_t* __restrict__ xg_fp4, const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4, const uint32_t* __restrict__ xu_sf,
    const uint4* __restrict__ gate_w_u4, const uint32_t* __restrict__ gate_sf,
    const uint4* __restrict__ up_w_u4, const uint32_t* __restrict__ up_sf,
    float& dg0, float& dg1, float& dg2, float& dg3,
    float& du0, float& du1, float& du2, float& du3) {
  const int32_t groupID = lane >> 2, tid_g = lane & 3;
  const int32_t load_subrow = lane >> 3, load_u4 = lane & 7;
  const int32_t k_u4 = hidden_dim >> 5, k_u32 = hidden_dim >> 3, k_tiles = hidden_dim >> 6;
  const int32_t sf_row = row_base + groupID + ((tid_g == 0) ? 0 : 8);
  const uint32_t sf_m_base = (static_cast<uint32_t>(sf_row) >> 7) * static_cast<uint32_t>(k_tiles);
  const uint32_t sf_sub = ((static_cast<uint32_t>(sf_row) & 31u) << 2) | ((static_cast<uint32_t>(sf_row) >> 5) & 3u);
  const bool load_sfa = (tid_g < 2), has_x = (groupID < m_e);
  const bool same_x = (xu_fp4 == nullptr || xu_fp4 == xg_fp4);
  const uint32_t* xgp = has_x ? (xg_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : xg_fp4;
  const uint32_t* xgsf = has_x ? (xg_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : xg_sf;
  const uint32_t* xup = (has_x && !same_x) ? (xu_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : xgp;
  const uint32_t* xusf = (has_x && !same_x) ? (xu_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : xgsf;
  dg0 = dg1 = dg2 = dg3 = du0 = du1 = du2 = du3 = 0.0f;
  for (int32_t kt0 = kt_start; kt0 < k_tiles; kt0 += kt_step) {
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_subrow, u4_idx = kt0 * 2 + load_u4;
      const uint4 v = (kAligned256 || u4_idx < k_u4) ? __ldg(gate_w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t* dst = &s_w[rr + load_subrow][load_u4 * 4];
      dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncwarp();
    uint32_t bg0[4], bg1[4], sfbg[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      if (kAligned256 || kt < k_tiles) {
        const uint32_t a0 = s_w[groupID][sub * 8 + tid_g], a2 = s_w[groupID][sub * 8 + 4 + tid_g];
        const uint32_t a1 = s_w[groupID + 8][sub * 8 + tid_g], a3 = s_w[groupID + 8][sub * 8 + 4 + tid_g];
        const uint32_t sfa = load_sfa ? __ldg(gate_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
        bg0[sub] = has_x ? __ldg(xgp + kt * 8 + tid_g) : 0u;
        bg1[sub] = has_x ? __ldg(xgp + kt * 8 + 4 + tid_g) : 0u;
        sfbg[sub] = (has_x && tid_g == 0) ? __ldg(xgsf + kt) : 0u;
        mma_m16n8k64_nvfp4_acc(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0[sub], bg1[sub], sfa, sfbg[sub]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_subrow, u4_idx = kt0 * 2 + load_u4;
      const uint4 v = (kAligned256 || u4_idx < k_u4) ? __ldg(up_w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t* dst = &s_w[rr + load_subrow][load_u4 * 4];
      dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncwarp();
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      if (kAligned256 || kt < k_tiles) {
        const uint32_t a0 = s_w[groupID][sub * 8 + tid_g], a2 = s_w[groupID][sub * 8 + 4 + tid_g];
        const uint32_t a1 = s_w[groupID + 8][sub * 8 + tid_g], a3 = s_w[groupID + 8][sub * 8 + 4 + tid_g];
        const uint32_t sfa = load_sfa ? __ldg(up_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
        const uint32_t bu0 = same_x ? bg0[sub] : (has_x ? __ldg(xup + kt * 8 + tid_g) : 0u);
        const uint32_t bu1 = same_x ? bg1[sub] : (has_x ? __ldg(xup + kt * 8 + 4 + tid_g) : 0u);
        const uint32_t sfbu = same_x ? sfbg[sub] : ((has_x && tid_g == 0) ? __ldg(xusf + kt) : 0u);
        mma_m16n8k64_nvfp4_acc(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1, sfa, sfbu);
      }
    }
    __syncwarp();
  }
}

/* Warp-local 128B-coalesced SMEM SM120 m16n8k64 core for Gate + Up + Fused SwiGLU + NVFP4 Quant. */
template <bool kAligned256>
__device__ __forceinline__ void exec_tc_gate_up_swiglu_pack_warp(
    uint32_t (&s_w)[16][32], int32_t lane, int32_t row_base, int32_t inter_dim, int32_t hidden_dim,
    int32_t row_start, int32_t m_e, const uint32_t* __restrict__ xg_fp4, const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4, const uint32_t* __restrict__ xu_sf,
    const uint4* __restrict__ gate_w_u4, const uint32_t* __restrict__ gate_sf, float gate_alpha,
    const uint4* __restrict__ up_w_u4, const uint32_t* __restrict__ up_sf, float up_alpha,
    float down_in_scale, float swiglu_limit, uint8_t* __restrict__ out_mid_fp4, uint8_t* __restrict__ out_mid_sf) {
  float dg0, dg1, dg2, dg3, du0, du1, du2, du3;
  exec_tc_gate_up_kloop_warp<kAligned256>(
      s_w, lane, row_base, hidden_dim, row_start, m_e, 0, 4,
      xg_fp4, xg_sf, xu_fp4, xu_sf, gate_w_u4, gate_sf, up_w_u4, up_sf,
      dg0, dg1, dg2, dg3, du0, du1, du2, du3);
  epilogue_swiglu_pack_nvfp4_warp(lane >> 2, lane & 3, row_base, inter_dim, row_start, m_e,
                                  dg0, dg1, dg2, dg3, du0, du1, du2, du3,
                                  gate_alpha, up_alpha, down_in_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
}

/* Shared warp-local SMEM128 K-loop for linear/Down (supports both full-K and Split-K=4). */
template <bool kAligned256>
__device__ __forceinline__ void exec_tc_linear_kloop_warp(
    uint32_t (&s_w)[16][32], int32_t lane, int32_t row_base, int32_t out_n, int32_t k,
    int32_t row_start, int32_t m_e, int32_t kt_start, int32_t kt_step,
    const uint32_t* __restrict__ x_fp4, const uint32_t* __restrict__ x_sf,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sf,
    float& d0, float& d1, float& d2, float& d3) {
  const int32_t groupID = lane >> 2, tid_g = lane & 3;
  const int32_t load_subrow = lane >> 3, load_u4 = lane & 7;
  const int32_t k_u4 = k >> 5, k_u32 = k >> 3, k_tiles = k >> 6;
  const int32_t r0 = row_base + groupID, r1 = r0 + 8;
  const int32_t sf_row = (tid_g == 0) ? min(r0, out_n - 1) : min(r1, out_n - 1);
  const uint32_t sf_m_base = (static_cast<uint32_t>(sf_row) >> 7) * static_cast<uint32_t>(k_tiles);
  const uint32_t sf_sub = ((static_cast<uint32_t>(sf_row) & 31u) << 2) | ((static_cast<uint32_t>(sf_row) >> 5) & 3u);
  const bool load_sfa = (tid_g < 2), has_x = (groupID < m_e);
  const uint32_t* xp = has_x ? (x_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : x_fp4;
  const uint32_t* xsfp = has_x ? (x_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : x_sf;
  d0 = d1 = d2 = d3 = 0.0f;
  for (int32_t kt0 = kt_start; kt0 < k_tiles; kt0 += kt_step) {
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_subrow, u4_idx = kt0 * 2 + load_u4;
      const uint4 v = (r < out_n && (kAligned256 || u4_idx < k_u4))
                          ? __ldg(w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t* dst = &s_w[rr + load_subrow][load_u4 * 4];
      dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncwarp();
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      if (kAligned256 || kt < k_tiles) {
        const uint32_t a0 = s_w[groupID][sub * 8 + tid_g], a2 = s_w[groupID][sub * 8 + 4 + tid_g];
        const uint32_t a1 = s_w[groupID + 8][sub * 8 + tid_g], a3 = s_w[groupID + 8][sub * 8 + 4 + tid_g];
        const uint32_t sfa = load_sfa ? __ldg(w_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
        const uint32_t b0 = has_x ? __ldg(xp + kt * 8 + tid_g) : 0u;
        const uint32_t b1 = has_x ? __ldg(xp + kt * 8 + 4 + tid_g) : 0u;
        const uint32_t sfb = (has_x && tid_g == 0) ? __ldg(xsfp + kt) : 0u;
        mma_m16n8k64_nvfp4_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncwarp();
  }
}

/* Warp-local 128B-coalesced SMEM SM120 m16n8k64 core for Down projection -> BF16 or F32 output. */
template <bool kAligned256, bool kOutF32>
__device__ __forceinline__ void exec_tc_linear_smem128_warp(
    uint32_t (&s_w)[16][32], int32_t lane, int32_t row_base, int32_t out_n, int32_t k,
    int32_t row_start, int32_t m_e, const uint32_t* __restrict__ x_fp4, const uint32_t* __restrict__ x_sf,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sf,
    float alpha, const float* __restrict__ token_scales_opt, void* __restrict__ out_ptr) {
  float d0, d1, d2, d3;
  exec_tc_linear_kloop_warp<kAligned256>(
      s_w, lane, row_base, out_n, k, row_start, m_e, 0, 4, x_fp4, x_sf, w_u4, w_sf, d0, d1, d2, d3);
  const int32_t r0 = row_base + (lane >> 2), r1 = r0 + 8, t0 = (lane & 3) * 2, t1 = t0 + 1;
  const float sc0 = token_scales_opt ? ((t0 < m_e) ? __fmul_rn(alpha, __ldg(token_scales_opt + t0)) : 0.0f) : alpha;
  const float sc1 = token_scales_opt ? ((t1 < m_e) ? __fmul_rn(alpha, __ldg(token_scales_opt + t1)) : 0.0f) : alpha;
  auto store = [&](int32_t t, int32_t r, float val) {
    if (t < m_e && r < out_n) {
      const size_t idx = static_cast<size_t>(row_start + t) * out_n + r;
      if constexpr (kOutF32) static_cast<float*>(out_ptr)[idx] = val;
      else static_cast<__nv_bfloat16*>(out_ptr)[idx] = __float2bfloat16_rn(val);
    }
  };
  store(t0, r0, __fmul_rn(d0, sc0)); store(t0, r1, __fmul_rn(d2, sc0));
  store(t1, r0, __fmul_rn(d1, sc1)); store(t1, r1, __fmul_rn(d3, sc1));
}

template <bool kAligned256>
__launch_bounds__(32, 16)
__global__ void nvfp4_tc_single_gate_up_swiglu_pack_kernel(
    const uint32_t* __restrict__ xg_fp4, const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4, const uint32_t* __restrict__ xu_sf,
    const uint4* __restrict__ gate_w_u4, const uint32_t* __restrict__ gate_sf, float gate_alpha,
    const uint4* __restrict__ up_w_u4, const uint32_t* __restrict__ up_sf, float up_alpha,
    float down_in_scale, int32_t m, int32_t inter_dim, int32_t hidden_dim, float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4, uint8_t* __restrict__ out_mid_sf) {
  __shared__ uint32_t s_w[16][32];
  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= inter_dim) return;
  exec_tc_gate_up_swiglu_pack_warp<kAligned256>(
      s_w, threadIdx.x & 31, row_base, inter_dim, hidden_dim, 0, m, xg_fp4, xg_sf, xu_fp4, xu_sf,
      gate_w_u4, gate_sf, gate_alpha, up_w_u4, up_sf, up_alpha, down_in_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
}

template <bool kAligned256>
__launch_bounds__(32, 16)
__global__ void nvfp4_tc_single_down_kernel(
    const uint32_t* __restrict__ mid_fp4, const uint32_t* __restrict__ mid_sf,
    const uint4* __restrict__ down_w_u4, const uint32_t* __restrict__ down_sf, float down_alpha,
    int32_t m, int32_t hidden_dim, int32_t inter_dim, __nv_bfloat16* __restrict__ out_bf16) {
  __shared__ uint32_t s_w[16][32];
  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= hidden_dim) return;
  exec_tc_linear_smem128_warp<kAligned256, false>(
      s_w, threadIdx.x & 31, row_base, hidden_dim, inter_dim, 0, m,
      mid_fp4, mid_sf, down_w_u4, down_sf, down_alpha, nullptr, out_bf16);
}

/* M16 In-CTA Split-K=4 SM120 Native m16n8k64 NVFP4 Single-Expert / SharedMLP Kernels (0-ULP M=1..8 invariant!). */
template <bool kAligned256>
__launch_bounds__(128, 6)
__global__ void nvfp4_tc_single_gate_up_swiglu_pack_splitk4_kernel(
    const uint32_t* __restrict__ xg_fp4, const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4, const uint32_t* __restrict__ xu_sf,
    const uint4* __restrict__ gate_w_u4, const uint32_t* __restrict__ gate_sf, float gate_alpha,
    const uint4* __restrict__ up_w_u4, const uint32_t* __restrict__ up_sf, float up_alpha,
    float down_in_scale, int32_t m, int32_t inter_dim, int32_t hidden_dim, float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4, uint8_t* __restrict__ out_mid_sf) {
  union SplitK4Smem { uint32_t s_w[4][16][32]; float s_red[4][8][32]; };
  __shared__ SplitK4Smem smem;
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= inter_dim) return;
  float dg0, dg1, dg2, dg3, du0, du1, du2, du3;
  exec_tc_gate_up_kloop_warp<kAligned256>(
      smem.s_w[warp], lane, row_base, hidden_dim, 0, m, warp * 4, 16,
      xg_fp4, xg_sf, xu_fp4, xu_sf, gate_w_u4, gate_sf, up_w_u4, up_sf,
      dg0, dg1, dg2, dg3, du0, du1, du2, du3);
  __syncthreads();
  if (warp > 0) {
    smem.s_red[warp][0][lane] = dg0; smem.s_red[warp][1][lane] = dg1;
    smem.s_red[warp][2][lane] = dg2; smem.s_red[warp][3][lane] = dg3;
    smem.s_red[warp][4][lane] = du0; smem.s_red[warp][5][lane] = du1;
    smem.s_red[warp][6][lane] = du2; smem.s_red[warp][7][lane] = du3;
  }
  __syncthreads();
  if (warp == 0) {
    auto red4 = [&](float v, int ch) { return (v + smem.s_red[1][ch][lane]) + (smem.s_red[2][ch][lane] + smem.s_red[3][ch][lane]); };
    epilogue_swiglu_pack_nvfp4_warp(
        lane >> 2, lane & 3, row_base, inter_dim, 0, m,
        red4(dg0, 0), red4(dg1, 1), red4(dg2, 2), red4(dg3, 3),
        red4(du0, 4), red4(du1, 5), red4(du2, 6), red4(du3, 7),
        gate_alpha, up_alpha, down_in_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
  }
}

template <bool kAligned256>
__launch_bounds__(128, 6)
__global__ void nvfp4_tc_single_down_splitk4_kernel(
    const uint32_t* __restrict__ mid_fp4, const uint32_t* __restrict__ mid_sf,
    const uint4* __restrict__ down_w_u4, const uint32_t* __restrict__ down_sf, float down_alpha,
    int32_t m, int32_t hidden_dim, int32_t inter_dim, __nv_bfloat16* __restrict__ out_bf16) {
  union SplitK4Smem { uint32_t s_w[4][16][32]; float s_red[4][4][32]; };
  __shared__ SplitK4Smem smem;
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= hidden_dim) return;
  float d0, d1, d2, d3;
  exec_tc_linear_kloop_warp<kAligned256>(
      smem.s_w[warp], lane, row_base, hidden_dim, inter_dim, 0, m, warp * 4, 16,
      mid_fp4, mid_sf, down_w_u4, down_sf, d0, d1, d2, d3);
  __syncthreads();
  if (warp > 0) {
    smem.s_red[warp][0][lane] = d0; smem.s_red[warp][1][lane] = d1;
    smem.s_red[warp][2][lane] = d2; smem.s_red[warp][3][lane] = d3;
  }
  __syncthreads();
  if (warp == 0) {
    auto red4 = [&](float v, int ch) { return (v + smem.s_red[1][ch][lane]) + (smem.s_red[2][ch][lane] + smem.s_red[3][ch][lane]); };
    const int32_t r0 = row_base + (lane >> 2), r1 = r0 + 8, t0 = (lane & 3) * 2, t1 = t0 + 1;
    auto st = [&](int32_t t, int32_t r, float v) {
      if (t < m && r < hidden_dim) out_bf16[static_cast<size_t>(t) * hidden_dim + r] = __float2bfloat16_rn(__fmul_rn(v, down_alpha));
    };
    st(t0, r0, red4(d0, 0)); st(t0, r1, red4(d2, 2));
    st(t1, r0, red4(d1, 1)); st(t1, r1, red4(d3, 3));
  }
}

/* ============================================================================
 * 5b. SM120 Zero-UVA Inline-ConstMem + 2-Stage cp.async.cg Grouped Decode MoE
 *
 * Eliminates the +50 us WSL2 WDDM uncached UVA PCIe stall (cudaHostAllocMapped)
 * with ZERO Copy Engine contention by passing <= 3.1 KiB descriptors inline in
 * hardware constant memory (`__grid_constant__`), plus 2-stage cp.async.cg
 * zero-bank-conflict SMEM (`kPadU32 = 36`), 1-warp (G<=3) / 2-warp (G>=4)
 * CTA granularity, and coalesced SMEM-transposed Down epilogue (0-ULP exact!).
 * ============================================================================ */

static constexpr int32_t kMaxInlineNvfp4Experts = 64;
static constexpr int32_t kMaxInlineNvfp4Rows = 128;

struct Nvfp4InlineGatherMeta {
  int16_t row_to_tok[kMaxInlineNvfp4Rows];
  float row_gin[kMaxInlineNvfp4Rows];
  float row_uin[kMaxInlineNvfp4Rows];
};

struct Nvfp4InlineGuEntry {
  const void* gate_w;
  const void* gate_sf;
  const void* up_w;
  const void* up_sf;
  float gate_alpha;
  float up_alpha;
  float down_in_scale;
  int16_t row_start;
  int8_t m_e;
  int8_t diff_up;
};

struct Nvfp4InlineGuMeta {
  Nvfp4InlineGuEntry e[kMaxInlineNvfp4Experts];
};

struct Nvfp4InlineDnEntry {
  const void* down_w;
  const void* down_sf;
  float down_alpha;
  int16_t row_start;
  int16_t m_e;
};

struct Nvfp4InlineDnMeta {
  Nvfp4InlineDnEntry e[kMaxInlineNvfp4Experts];
};

struct Nvfp4InlineScatterMeta {
  int16_t row_to_tok[kMaxInlineNvfp4Rows];
  float row_weights[kMaxInlineNvfp4Rows];
};

__launch_bounds__(256)
__global__ void gather_quant_pack_nvfp4_moe_inline_kernel(
    const __nv_bfloat16* __restrict__ x_lat_bf16,
    const __grid_constant__ Nvfp4InlineGatherMeta meta,
    int32_t total_rows,
    int32_t k,
    bool any_diff_up,
    uint8_t* __restrict__ out_gate_fp4,
    uint8_t* __restrict__ out_gate_sf,
    uint8_t* __restrict__ out_up_fp4,
    uint8_t* __restrict__ out_up_sf) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= total_rows * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const int32_t tok = static_cast<int32_t>(meta.row_to_tok[r]);
  const __nv_bfloat16* src = x_lat_bf16 + static_cast<size_t>(tok) * k + static_cast<size_t>(b) * 16;
  const size_t fp4_off = static_cast<size_t>(r) * (k >> 1) + static_cast<size_t>(b) * 8;
  const size_t sf_off = static_cast<size_t>(r) * k_blks + b;
  quant_pack_blk16_halfwarp(src, hlane, meta.row_gin[r], out_gate_fp4 + fp4_off, out_gate_sf + sf_off);
  if (any_diff_up && out_up_fp4 && out_up_sf) {
    quant_pack_blk16_halfwarp(src, hlane, meta.row_uin[r], out_up_fp4 + fp4_off, out_up_sf + sf_off);
  }
}

__device__ __forceinline__ void nvfp4_cp_async_cg_16_g(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
#else
  *static_cast<uint4*>(dst) = __ldg(static_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void nvfp4_cp_async_commit_g() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kPending>
__device__ __forceinline__ void nvfp4_cp_async_wait_g() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending));
#endif
}

/* 2-stage cp.async.cg zero-bank-conflict Gate+Up+SwiGLU+NVFP4 core (hidden_dim % 256 == 0, 0-ULP exact!).
 * Interleaves gate_w[it] (stage 0) & up_w[it] (stage 1) so GDDR7 weight fetches overlap 100% with MMA! */
__device__ __forceinline__ void exec_tc_gate_up_swiglu_cpasync256_warp(
    uint32_t (&s_w)[2][16][36],
    int32_t lane,
    int32_t row_base,
    int32_t inter_dim,
    int32_t hidden_dim,
    int32_t row_start,
    int32_t m_e,
    const uint32_t* __restrict__ xg_fp4,
    const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4,
    const uint32_t* __restrict__ xu_sf,
    const uint4* __restrict__ gate_w_u4,
    const uint32_t* __restrict__ gate_sf,
    float gate_alpha,
    const uint4* __restrict__ up_w_u4,
    const uint32_t* __restrict__ up_sf,
    float up_alpha,
    float down_in_scale,
    float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t load_subrow = lane >> 3;
  const int32_t load_u4 = lane & 7;

  const int32_t k_u4 = hidden_dim >> 5;
  const int32_t k_u32 = hidden_dim >> 3;
  const int32_t k_tiles = hidden_dim >> 6;
  const int32_t n_iters = k_tiles >> 2;

  const int32_t r0 = row_base + groupID;
  const int32_t r1 = r0 + 8;
  const int32_t sf_row = (tid_g == 0) ? r0 : r1;
  const uint32_t sf_m_base = (static_cast<uint32_t>(sf_row) >> 7) * static_cast<uint32_t>(k_tiles);
  const uint32_t sf_sub = ((static_cast<uint32_t>(sf_row) & 31u) << 2) | ((static_cast<uint32_t>(sf_row) >> 5) & 3u);
  const bool load_sfa = (tid_g < 2);

  const bool has_x = (groupID < m_e);
  const bool same_x = (xu_fp4 == nullptr || xu_fp4 == xg_fp4);
  const uint32_t* xgp = has_x ? (xg_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : xg_fp4;
  const uint32_t* xgsf = has_x ? (xg_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : xg_sf;
  const uint32_t* xup = (has_x && !same_x) ? (xu_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : xgp;
  const uint32_t* xusf = (has_x && !same_x) ? (xu_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : xgsf;

  auto issue_w = [&](const uint4* w_u4, int32_t it, int st) {
    const int32_t u4_idx = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_subrow;
      nvfp4_cp_async_cg_16_g(&s_w[st][rr + load_subrow][load_u4 * 4],
                             w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx);
    }
    nvfp4_cp_async_commit_g();
  };

  if (n_iters > 0) issue_w(gate_w_u4, 0, 0);

  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
  float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

  for (int32_t it = 0; it < n_iters; ++it) {
    issue_w(up_w_u4, it, 1);
    nvfp4_cp_async_wait_g<1>();
    __syncwarp();

    const int32_t kt0 = it << 2;
    uint32_t bg0[4], bg1[4], sfbg[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      const uint32_t* sw0 = &s_w[0][groupID][sub * 8];
      const uint32_t* sw1 = &s_w[0][groupID + 8][sub * 8];
      const uint32_t sfa = load_sfa ? __ldg(gate_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
      bg0[sub] = has_x ? __ldg(xgp + kt * 8 + tid_g) : 0u;
      bg1[sub] = has_x ? __ldg(xgp + kt * 8 + 4 + tid_g) : 0u;
      sfbg[sub] = (has_x && tid_g == 0) ? __ldg(xgsf + kt) : 0u;
      mma_m16n8k64_nvfp4_acc(dg0, dg1, dg2, dg3, sw0[tid_g], sw1[tid_g], sw0[4 + tid_g], sw1[4 + tid_g],
                             bg0[sub], bg1[sub], sfa, sfbg[sub]);
    }
    __syncwarp();

    if (it + 1 < n_iters) {
      issue_w(gate_w_u4, it + 1, 0);
      nvfp4_cp_async_wait_g<1>();
    } else {
      nvfp4_cp_async_wait_g<0>();
    }
    __syncwarp();

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      const uint32_t* sw0 = &s_w[1][groupID][sub * 8];
      const uint32_t* sw1 = &s_w[1][groupID + 8][sub * 8];
      const uint32_t sfa = load_sfa ? __ldg(up_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
      const uint32_t bu0 = same_x ? bg0[sub] : (has_x ? __ldg(xup + kt * 8 + tid_g) : 0u);
      const uint32_t bu1 = same_x ? bg1[sub] : (has_x ? __ldg(xup + kt * 8 + 4 + tid_g) : 0u);
      const uint32_t sfbu = same_x ? sfbg[sub] : ((has_x && tid_g == 0) ? __ldg(xusf + kt) : 0u);
      mma_m16n8k64_nvfp4_acc(du0, du1, du2, du3, sw0[tid_g], sw1[tid_g], sw0[4 + tid_g], sw1[4 + tid_g],
                             bu0, bu1, sfa, sfbu);
    }
    __syncwarp();
  }

  epilogue_swiglu_pack_nvfp4_warp(groupID, tid_g, row_base, inter_dim, row_start, m_e,
                                  dg0, dg1, dg2, dg3, du0, du1, du2, du3,
                                  gate_alpha, up_alpha, down_in_scale, swiglu_limit,
                                  out_mid_fp4, out_mid_sf);
}

/* 2-stage cp.async.cg zero-bank-conflict Down / Draft-LM-Head core + coalesced SMEM-transposed epilogue (0-ULP exact!). */
template <bool kOutF32 = false>
__device__ __forceinline__ void exec_tc_down_cpasync256_warp(
    uint32_t (&s_w)[2][16][36],
    int32_t lane,
    int32_t row_base,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t row_start,
    int32_t m_e,
    const uint32_t* __restrict__ mid_fp4,
    const uint32_t* __restrict__ mid_sf,
    const float* __restrict__ tok_in_scales,
    const uint4* __restrict__ down_w_u4,
    const uint32_t* __restrict__ down_sf,
    float down_alpha,
    void* __restrict__ out_ptr) {
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t load_subrow = lane >> 3;
  const int32_t load_u4 = lane & 7;

  const int32_t k_u4 = inter_dim >> 5;
  const int32_t k_u32 = inter_dim >> 3;
  const int32_t k_tiles = inter_dim >> 6;
  const int32_t n_iters = k_tiles >> 2;

  const int32_t r0 = row_base + groupID;
  const int32_t r1 = r0 + 8;
  const int32_t sf_row = (tid_g == 0) ? r0 : r1;
  const int32_t sf_row_clamped = kOutF32 ? sf_row : min(sf_row, hidden_dim - 1);
  const uint32_t sf_m_base = (static_cast<uint32_t>(sf_row_clamped) >> 7) * static_cast<uint32_t>(k_tiles);
  const uint32_t sf_sub =
      ((static_cast<uint32_t>(sf_row_clamped) & 31u) << 2) | ((static_cast<uint32_t>(sf_row_clamped) >> 5) & 3u);
  const bool load_sfa = (tid_g < 2) && (!kOutF32 || sf_row < hidden_dim);

  const bool has_x = (groupID < m_e);
  const uint32_t* xp = has_x ? (mid_fp4 + static_cast<size_t>(row_start + groupID) * k_u32) : mid_fp4;
  const uint32_t* xsfp = has_x ? (mid_sf + static_cast<size_t>(row_start + groupID) * k_tiles) : mid_sf;

  auto issue_stage = [&](int32_t it, int st) {
    const int32_t u4_idx = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_subrow;
      if (r < hidden_dim) {
        nvfp4_cp_async_cg_16_g(&s_w[st][rr + load_subrow][load_u4 * 4],
                               down_w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx);
      } else {
        uint32_t* dst = &s_w[st][rr + load_subrow][load_u4 * 4];
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
      }
    }
    nvfp4_cp_async_commit_g();
  };

  if (n_iters > 0) issue_stage(0, 0);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  for (int32_t it = 0; it < n_iters; ++it) {
    const int cur = it & 1;
    if (it + 1 < n_iters) {
      issue_stage(it + 1, cur ^ 1);
      nvfp4_cp_async_wait_g<1>();
    } else {
      nvfp4_cp_async_wait_g<0>();
    }
    __syncwarp();

    const int32_t kt0 = it << 2;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      const uint32_t* sw0 = &s_w[cur][groupID][sub * 8];
      const uint32_t* sw1 = &s_w[cur][groupID + 8][sub * 8];
      const uint32_t sfa = load_sfa ? __ldg(down_sf + (((sf_m_base + static_cast<uint32_t>(kt)) << 7) | sf_sub)) : 0u;
      const uint32_t b0 = has_x ? __ldg(xp + kt * 8 + tid_g) : 0u;
      const uint32_t b1 = has_x ? __ldg(xp + kt * 8 + 4 + tid_g) : 0u;
      const uint32_t sfb = (has_x && tid_g == 0) ? __ldg(xsfp + kt) : 0u;
      mma_m16n8k64_nvfp4_acc(d0, d1, d2, d3, sw0[tid_g], sw1[tid_g], sw0[4 + tid_g], sw1[4 + tid_g], b0, b1, sfa, sfb);
    }
    __syncwarp();
  }

  /* Coalesced SMEM-transposed epilogue: eliminates stride-N scattered writes for m_e=2..8! */
  using OutT = typename std::conditional<kOutF32, float, __nv_bfloat16>::type;
  auto* sm_o = reinterpret_cast<OutT*>(&s_w[0][0][0]);
  const int32_t t0 = tid_g * 2, t1 = t0 + 1;
  auto pack_o = [](float v) -> OutT {
    if constexpr (kOutF32) return v;
    else return __float2bfloat16_rn(v);
  };
  if (t0 < m_e) {
    const float sc0 = (kOutF32 && tok_in_scales) ? (down_alpha * __ldg(tok_in_scales + t0)) : down_alpha;
    sm_o[t0 * 16 + groupID] = pack_o(__fmul_rn(d0, sc0));
    sm_o[t0 * 16 + groupID + 8] = pack_o(__fmul_rn(d2, sc0));
  }
  if (t1 < m_e) {
    const float sc1 = (kOutF32 && tok_in_scales) ? (down_alpha * __ldg(tok_in_scales + t1)) : down_alpha;
    sm_o[t1 * 16 + groupID] = pack_o(__fmul_rn(d1, sc1));
    sm_o[t1 * 16 + groupID + 8] = pack_o(__fmul_rn(d3, sc1));
  }
  __syncwarp();
  const int32_t wr = lane & 15, gr = row_base + wr;
  if (gr < hidden_dim) {
    auto* out_t = static_cast<OutT*>(out_ptr);
    for (int32_t tb = lane >> 4; tb < m_e; tb += 2) {
      out_t[static_cast<size_t>(row_start + tb) * hidden_dim + gr] = sm_o[tb * 16 + wr];
    }
  }
}

template <int kWarps>
__launch_bounds__(kWarps * 32, (kWarps == 1 ? 16 : 8))
__global__ void nvfp4_tc_grouped_gate_up_swiglu_cpasync_inline_kernel(
    const __grid_constant__ Nvfp4InlineGuMeta meta,
    const uint32_t* __restrict__ xg_fp4,
    const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4,
    const uint32_t* __restrict__ xu_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  __shared__ alignas(16) uint32_t s_w[kWarps][2][16][36];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = (kWarps == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * 16;
  if (row_base >= inter_dim) return;
  const Nvfp4InlineGuEntry& d = meta.e[e];
  if (d.m_e <= 0) return;
  const bool diff_up = (xu_fp4 != nullptr && d.diff_up != 0);
  exec_tc_gate_up_swiglu_cpasync256_warp(
      s_w[warp], lane, row_base, inter_dim, hidden_dim,
      static_cast<int32_t>(d.row_start), static_cast<int32_t>(d.m_e),
      xg_fp4, xg_sf, diff_up ? xu_fp4 : nullptr, diff_up ? xu_sf : nullptr,
      static_cast<const uint4*>(d.gate_w), static_cast<const uint32_t*>(d.gate_sf), d.gate_alpha,
      static_cast<const uint4*>(d.up_w), static_cast<const uint32_t*>(d.up_sf), d.up_alpha,
      d.down_in_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
}

template <int kWarps>
__launch_bounds__(kWarps * 32, (kWarps == 1 ? 16 : 8))
__global__ void nvfp4_tc_grouped_down_cpasync_inline_kernel(
    const __grid_constant__ Nvfp4InlineDnMeta meta,
    const uint32_t* __restrict__ mid_fp4,
    const uint32_t* __restrict__ mid_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  __shared__ alignas(16) uint32_t s_w[kWarps][2][16][36];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = (kWarps == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * 16;
  if (row_base >= hidden_dim) return;
  const Nvfp4InlineDnEntry& d = meta.e[e];
  if (d.m_e <= 0) return;
  exec_tc_down_cpasync256_warp<false>(
      s_w[warp], lane, row_base, hidden_dim, inter_dim,
      static_cast<int32_t>(d.row_start), static_cast<int32_t>(d.m_e),
      mid_fp4, mid_sf, nullptr, static_cast<const uint4*>(d.down_w), static_cast<const uint32_t*>(d.down_sf),
      d.down_alpha, out_bf16);
}

/* Inline-ConstMem fallback for non-256-aligned (64-aligned) dims with G <= 64. */
__launch_bounds__(128, 4)
__global__ void nvfp4_tc_grouped_gate_up_swiglu_pack_inline_generic_kernel(
    const __grid_constant__ Nvfp4InlineGuMeta meta,
    const uint32_t* __restrict__ xg_fp4,
    const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4,
    const uint32_t* __restrict__ xu_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  __shared__ uint32_t s_w[4][16][32];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= inter_dim) return;
  const Nvfp4InlineGuEntry& d = meta.e[e];
  if (d.m_e <= 0) return;
  const bool diff_up = (xu_fp4 != nullptr && d.diff_up != 0);
  exec_tc_gate_up_swiglu_pack_warp<false>(
      s_w[warp], lane, row_base, inter_dim, hidden_dim,
      static_cast<int32_t>(d.row_start), static_cast<int32_t>(d.m_e),
      xg_fp4, xg_sf, diff_up ? xu_fp4 : nullptr, diff_up ? xu_sf : nullptr,
      static_cast<const uint4*>(d.gate_w), static_cast<const uint32_t*>(d.gate_sf), d.gate_alpha,
      static_cast<const uint4*>(d.up_w), static_cast<const uint32_t*>(d.up_sf), d.up_alpha,
      d.down_in_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
}

__launch_bounds__(128, 6)
__global__ void nvfp4_tc_grouped_down_inline_generic_kernel(
    const __grid_constant__ Nvfp4InlineDnMeta meta,
    const uint32_t* __restrict__ mid_fp4,
    const uint32_t* __restrict__ mid_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  __shared__ uint32_t s_w[4][16][32];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= hidden_dim) return;
  const Nvfp4InlineDnEntry& d = meta.e[e];
  if (d.m_e <= 0) return;
  exec_tc_linear_smem128_warp<false, false>(
      s_w[warp], lane, row_base, hidden_dim, inter_dim,
      static_cast<int32_t>(d.row_start), static_cast<int32_t>(d.m_e),
      mid_fp4, mid_sf, static_cast<const uint4*>(d.down_w), static_cast<const uint32_t*>(d.down_sf),
      d.down_alpha, nullptr, out_bf16);
}

/* Inline-ConstMem 0-ULP deterministic FP64 scatter-set / scatter-add (zero SMEM, zero UVA!).
 * Note: `#pragma unroll 1` works around a CUDA 12.9 ptxas SM120 codegen bug where 8x auto-unrolling
 * lowers `4*dim + cta_x*32` to 32-bit `ULEA UR24` without initializing `UR25`, then executes
 * `IADD.64 R6, R10, UR24` reading garbage high-32 bits from `UR25` -> cudaErrorIllegalAddress (700)! */
template <bool kZeroInit>
__launch_bounds__(32, 16)
__global__ void scatter_weighted_f64_inline_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const __grid_constant__ Nvfp4InlineScatterMeta meta,
    int32_t num_rows,
    int32_t dim,
    double* __restrict__ inout_acc_f64) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 32 + static_cast<int32_t>(threadIdx.x);
  if (d >= dim) return;
  const int32_t my_tok = static_cast<int32_t>(blockIdx.y);
  double acc = 0.0;
  bool any = false;
  const __nv_bfloat16* row_ptr = src_bf16 + d;
#pragma unroll 1
  for (int32_t r = 0; r < num_rows; ++r) {
    if (static_cast<int32_t>(meta.row_to_tok[r]) == my_tok) {
      const double w = static_cast<double>(meta.row_weights[r]);
      const double v = static_cast<double>(__bfloat162float(__ldg(row_ptr)));
      acc = fma(w, v, acc);
      any = true;
    }
    row_ptr += dim;
  }
  const size_t dst_idx = static_cast<size_t>(my_tok) * dim + d;
  if constexpr (kZeroInit) {
    inout_acc_f64[dst_idx] = acc;
  } else if (any) {
    inout_acc_f64[dst_idx] += acc;
  }
}

template <bool kAligned256>
__launch_bounds__(128, (kAligned256 ? 6 : 4))
__global__ void nvfp4_tc_grouped_gate_up_swiglu_pack_kernel(
    const LoomNvfp4DecodeExpertDesc* __restrict__ experts,
    const uint32_t* __restrict__ xg_fp4,
    const uint32_t* __restrict__ xg_sf,
    const uint32_t* __restrict__ xu_fp4,
    const uint32_t* __restrict__ xu_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  __shared__ uint32_t s_w[4][16][32];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= inter_dim) return;

  const LoomNvfp4DecodeExpertDesc desc = experts[e];
  if (desc.m_e <= 0) return;
  const bool diff_up = (xu_fp4 != nullptr && desc.up_input_scale != desc.gate_input_scale);
  exec_tc_gate_up_swiglu_pack_warp<kAligned256>(
      s_w[warp], lane, row_base, inter_dim, hidden_dim, desc.row_start, desc.m_e,
      xg_fp4, xg_sf, diff_up ? xu_fp4 : nullptr, diff_up ? xu_sf : nullptr,
      static_cast<const uint4*>(desc.gate_w), static_cast<const uint32_t*>(desc.gate_sf), desc.gate_alpha,
      static_cast<const uint4*>(desc.up_w), static_cast<const uint32_t*>(desc.up_sf), desc.up_alpha,
      desc.down_input_scale, swiglu_limit, out_mid_fp4, out_mid_sf);
}

template <bool kAligned256>
__launch_bounds__(128, 6)
__global__ void nvfp4_tc_grouped_down_kernel(
    const LoomNvfp4DecodeExpertDesc* __restrict__ experts,
    const uint32_t* __restrict__ mid_fp4,
    const uint32_t* __restrict__ mid_sf,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  __shared__ uint32_t s_w[4][16][32];
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= hidden_dim) return;

  const LoomNvfp4DecodeExpertDesc desc = experts[e];
  if (desc.m_e <= 0) return;
  exec_tc_linear_smem128_warp<kAligned256, false>(
      s_w[warp], lane, row_base, hidden_dim, inter_dim, desc.row_start, desc.m_e,
      mid_fp4, mid_sf, static_cast<const uint4*>(desc.down_w), static_cast<const uint32_t*>(desc.down_sf),
      desc.down_alpha, nullptr, out_bf16);
}

/* Per-token dynamic NVFP4 activation quantizer (1 block per token, 256 threads, zero host sync -> Graph-safe!). */
__launch_bounds__(256)
__global__ void quant_pack_nvfp4_dynamic_tokens_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    int32_t m,
    int32_t k,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ out_tok_in_scale) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= m) return;
  const __nv_bfloat16* row = a_bf16 + static_cast<size_t>(t) * k;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  float amax = 0.0f;
  for (int32_t d = tid; d < k; d += 256) {
    amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(row + d))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_wmax[8];
  __shared__ float s_in_scale;
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      /* Map token global amax onto UE4M3 range [0..256] * E2M1 [0..6] -> zero saturation & max precision! */
      const float in_sc = (v > 0.0f) ? (v / (6.0f * 256.0f)) : 1.0f;
      s_in_scale = in_sc;
      out_tok_in_scale[t] = in_sc;
    }
  }
  __syncthreads();

  const float in_sc = s_in_scale;
  const int32_t k_blks = k >> 4;
  const int32_t hw = tid >> 4;
  const int32_t hlane = tid & 15;
  uint8_t* dst_fp4 = out_fp4 + static_cast<size_t>(t) * (k >> 1);
  uint8_t* dst_sf = out_sf + static_cast<size_t>(t) * k_blks;
  for (int32_t b = hw; b < k_blks; b += 16) {
    quant_pack_blk16_halfwarp(row + static_cast<size_t>(b) * 16, hlane, in_sc,
                              dst_fp4 + static_cast<size_t>(b) * 8, dst_sf + b);
  }
}

/* Wave 3 2-Stage cp.async.cg Zero-Bank-Conflict SM120 NVFP4 Draft LM-Head GEMV (W=4 warps, S=2 stages, k%256==0):
 * 18 KiB SMEM/CTA (4 CTAs/SM = 72 KiB), halves grid blocks & doubles X reuse -> 0-ULP M=1..8 invariance! */
__launch_bounds__(128, 4)
__global__ void nvfp4_tc_gemv_cpasync_f32out_kernel(
    const uint32_t* __restrict__ x_fp4,
    const uint32_t* __restrict__ x_sf,
    const float* __restrict__ tok_in_scales,
    const uint4* __restrict__ w_u4,
    const uint32_t* __restrict__ w_sf,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    float* __restrict__ out_f32) {
  __shared__ alignas(16) uint32_t s_w[4][2][16][36];
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= n) return;
  exec_tc_down_cpasync256_warp<true>(
      s_w[warp], lane, row_base, n, k, 0, m,
      x_fp4, x_sf, tok_in_scales, w_u4, w_sf, b_scale2, out_f32);
}

template <bool kAligned256>
__launch_bounds__(128, 6)
__global__ void nvfp4_tc_gemv_f32out_kernel(
    const uint32_t* __restrict__ x_fp4,
    const uint32_t* __restrict__ x_sf,
    const float* __restrict__ tok_in_scales,
    const uint4* __restrict__ w_u4,
    const uint32_t* __restrict__ w_sf,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    float* __restrict__ out_f32) {
  __shared__ uint32_t s_w[4][16][32];
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 16;
  if (row_base >= n) return;
  exec_tc_linear_smem128_warp<kAligned256, true>(
      s_w[warp], lane, row_base, n, k, 0, m,
      x_fp4, x_sf, w_u4, w_sf, b_scale2, tok_in_scales, out_f32);
}

/* Quantize [N, K] BF16 weights directly into packed E2M1 [N, K/2] + CUTLASS Sm1xxBlkScaledConfig UE4M3 scales! */
__launch_bounds__(256)
__global__ void quantize_bf16_weights_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t n,
    int32_t k,
    float weight_scale2,
    uint8_t* __restrict__ out_nvfp4,
    uint32_t* __restrict__ out_sf_swizzled) {
  /* 1 warp (32 lanes) processes 1 row x 1 k_tile (64 elements = 4 block-16s = 1 swizzled u32 word!). */
  const int32_t k_tiles = k >> 6;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t work_id = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t n_padded = ((n + 127) / 128) * 128;
  if (work_id >= n_padded * k_tiles) return;

  const int32_t row = work_id / k_tiles;
  const int32_t kt = work_id - row * k_tiles;

  const uint32_t m_tile = static_cast<uint32_t>(row) >> 7;
  const uint32_t r1 = (static_cast<uint32_t>(row) >> 5) & 3u;
  const uint32_t r0 = static_cast<uint32_t>(row) & 31u;
  const uint32_t word_idx = ((m_tile * static_cast<uint32_t>(k_tiles) + static_cast<uint32_t>(kt)) << 7) | (r0 << 2) | r1;

  if (row >= n) {
    if (lane == 0) out_sf_swizzled[word_idx] = 0u;
    return;
  }

  const float safe_s2 = (weight_scale2 > 0.0f) ? weight_scale2 : 1.0f;
  const float inv_6_s2 = 1.0f / (6.0f * safe_s2);
  const __nv_bfloat16* row_ptr = src_bf16 + static_cast<size_t>(row) * k + static_cast<size_t>(kt) * 64;
  uint8_t* dst_fp4 = out_nvfp4 + static_cast<size_t>(row) * (k >> 1) + static_cast<size_t>(kt) * 32;

  /* Two passes of 2 half-warps = 4 sub-blocks of 16 elements! */
  const int32_t hw = lane >> 4;     /* 0 or 1 */
  const int32_t hlane = lane & 15;  /* 0..15 */
  uint32_t sf_packed = 0u;

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t sb = pass * 2 + hw; /* 0..3 */
    const float v = __bfloat162float(__ldg(row_ptr + sb * 16 + hlane));
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint8_t sf_u8 = encode_ue4m3_rn_dev(amax * inv_6_s2);
    const float sf_full = decode_ue4m3_dev(sf_u8) * safe_s2;
    const float inv_sf = (sf_full > 0.0f) ? (1.0f / sf_full) : 0.0f;
    const uint32_t nib = static_cast<uint32_t>(encode_e2m1_rn_dev(v * inv_sf));
    const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
    if ((hlane & 1) == 0) {
      dst_fp4[sb * 8 + (hlane >> 1)] = static_cast<uint8_t>((nib & 0x0Fu) | ((mate & 0x0Fu) << 4));
    }
    const uint32_t sf_sb0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sf_u8), 0);
    const uint32_t sf_sb1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sf_u8), 16);
    if (lane == 0) {
      sf_packed |= (sf_sb0 << (pass * 16)) | (sf_sb1 << (pass * 16 + 8));
    }
  }
  if (lane == 0) {
    out_sf_swizzled[word_idx] = sf_packed;
  }
}

/* Lazy persistent tiny device scratch (~24 KiB) for loom_cuda_nvfp4_gemv_f32out when caller passes NULL scratch. */
struct GemvActScratch {
  std::mutex mu;
  uint8_t* ptr = nullptr;
  size_t bytes = 0;

  uint8_t* ensure(size_t need) {
    if (bytes >= need && ptr) return ptr;
    std::lock_guard<std::mutex> lk(mu);
    if (bytes >= need && ptr) return ptr;
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
    const size_t alloc_sz = std::max<size_t>(need, 65536ULL);
    if (cudaMalloc(&ptr, alloc_sz) != cudaSuccess) {
      clear_cuda_err();
      return nullptr;
    }
    bytes = alloc_sz;
    return ptr;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
    clear_cuda_err();
  }

  ~GemvActScratch() {
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
  }
};

GemvActScratch& gemv_act_scratch() {
  static GemvActScratch s;
  return s;
}

inline bool sm120_fp4_tc_decode_enabled() {
  if (!loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kSm120Fp4TcDecode)) {
    return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static std::mutex mu;
  static int8_t cached[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                              -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (dev < 32 && cached[dev] >= 0) return cached[dev] != 0;
  cudaDeviceProp prop{};
  const int res = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 12) ? 1 : 0;
  if (dev < 32) {
    std::lock_guard<std::mutex> lk(mu);
    cached[dev] = static_cast<int8_t>(res);
  }
  return res != 0;
}

inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

/* ============================================================================
 * 6. Zero-Contention 128-Slot Pinned+Device Descriptor Ring Buffer
 *    (Single ~2-4 KB H2D upload per layer; 128 slots = 3+ full 42L steps!)
 * ============================================================================ */
struct DecodeMoeRingSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  uint8_t* h_buf = nullptr;
  uint8_t* d_buf = nullptr;
  bool is_mapped_uva = false;
  size_t cap_bytes = 0;

  bool ensure(size_t need_bytes) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
    }
    if (cap_bytes >= need_bytes) return true;
    const size_t alloc_sz = std::max<size_t>(need_bytes, 16384ULL);
    if (h_buf) cudaFreeHost(h_buf);
    if (d_buf && !is_mapped_uva) cudaFree(d_buf);
    h_buf = nullptr;
    d_buf = nullptr;
    is_mapped_uva = false;
    cap_bytes = 0;
    /* Always use Pinned Host WC + Device VRAM (NEVER WSL2 uncached UVA mapped host memory: +50 us/kernel!). */
    if (cudaHostAlloc(&h_buf, alloc_sz, cudaHostAllocWriteCombined) != cudaSuccess) {
      clear_cuda_err();
      if (cudaHostAlloc(&h_buf, alloc_sz, cudaHostAllocDefault) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
    }
    if (cudaMalloc(&d_buf, alloc_sz) != cudaSuccess) {
      clear_cuda_err();
      cudaFreeHost(h_buf);
      h_buf = nullptr;
      return false;
    }
    cap_bytes = alloc_sz;
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (h_buf) cudaFreeHost(h_buf);
    if (d_buf && !is_mapped_uva) cudaFree(d_buf);
    done_event = nullptr;
    event_recorded = false;
    h_buf = nullptr;
    d_buf = nullptr;
    is_mapped_uva = false;
    cap_bytes = 0;
  }
};

struct DecodeMoeRing {
  static constexpr uint32_t kSlots = 512u;
  DecodeMoeRingSlot slots[kSlots];
  std::atomic<uint32_t> cursor{0u};

  ~DecodeMoeRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    DecodeMoeRingSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire() {
    const uint32_t idx = cursor.fetch_add(1u, std::memory_order_relaxed) & (kSlots - 1u);
    DecodeMoeRingSlot& s = slots[idx];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      cudaError_t q = cudaEventQuery(s.done_event);
      if (q == cudaErrorNotReady) {
        q = cudaEventSynchronize(s.done_event);
      }
      if (q != cudaSuccess) clear_cuda_err();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};

DecodeMoeRing& decode_moe_ring() {
  static DecodeMoeRing ring;
  return ring;
}

template <typename Fn>
inline bool dispatch_m_1_8_host(int32_t m, Fn&& fn) {
  switch (m) {
    case 1: fn.template operator()<1>(); return true;
    case 2: fn.template operator()<2>(); return true;
    case 3: fn.template operator()<3>(); return true;
    case 4: fn.template operator()<4>(); return true;
    case 5: fn.template operator()<5>(); return true;
    case 6: fn.template operator()<6>(); return true;
    case 7: fn.template operator()<7>(); return true;
    case 8: fn.template operator()<8>(); return true;
    default: return false;
  }
}

template <typename Fn>
inline void dispatch_max_me_host(int32_t max_me, Fn&& fn) {
  if (max_me <= 1) fn.template operator()<1>();
  else if (max_me <= 2) fn.template operator()<2>();
  else if (max_me <= 4) fn.template operator()<4>();
  else if (max_me <= 6) fn.template operator()<6>();
  else fn.template operator()<8>();
}

struct Nvfp4ActSlices {
  uint8_t *xg_fp4, *xg_sf, *xu_fp4, *xu_sf, *mid_fp4, *mid_sf;
};

inline Nvfp4ActSlices slice_nvfp4_act_scratch(void* scratch_x_q, void* scratch_x_q_up, void* scratch_mid,
                                              int32_t rows, int32_t hidden_dim, int32_t inter_dim, bool diff_up) {
  Nvfp4ActSlices s{};
  const size_t x_sf_off = align64(static_cast<size_t>(rows) * static_cast<size_t>(hidden_dim >> 1));
  const size_t m_sf_off = align64(static_cast<size_t>(rows) * static_cast<size_t>(inter_dim >> 1));
  s.xg_fp4 = static_cast<uint8_t*>(scratch_x_q);
  s.xg_sf = s.xg_fp4 + x_sf_off;
  s.xu_fp4 = diff_up ? static_cast<uint8_t*>(scratch_x_q_up) : nullptr;
  s.xu_sf = diff_up ? (s.xu_fp4 + x_sf_off) : nullptr;
  s.mid_fp4 = static_cast<uint8_t*>(scratch_mid);
  s.mid_sf = s.mid_fp4 + m_sf_off;
  return s;
}

inline size_t align16(size_t v) { return (v + 15ULL) & ~15ULL; }

}  // namespace

namespace loom_kernel_cuda {

void release_nvfp4_decode_moe_scratch() {
  gemv_act_scratch().release();
  for (auto& s : decode_moe_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
  clear_cuda_err();
}

}  // namespace loom_kernel_cuda

extern "C" {

int32_t loom_cuda_nvfp4_mlp_small_m(
    void* stream,
    const void* x_bf16,
    int32_t m,
    int32_t hidden_dim,
    int32_t inter_dim,
    const void* gate_w,
    const void* gate_sf,
    float gate_input_scale,
    float gate_alpha,
    const void* up_w,
    const void* up_sf,
    float up_input_scale,
    float up_alpha,
    const void* down_w,
    const void* down_sf,
    float down_input_scale,
    float down_alpha,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* out_bf16) {
  if (m < 0 || hidden_dim <= 0 || inter_dim <= 0) return -1;
  if (m == 0) return 0;
  if (m > 8 || (hidden_dim & 15) != 0 || (inter_dim & 15) != 0) return -2;
  if (!x_bf16 || !gate_w || !gate_sf || !up_w || !up_sf || !down_w || !down_sf ||
      !scratch_x_q_bf16 || !scratch_mid_bf16 || !out_bf16) {
    return -1;
  }

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  const bool diff_up = (up_input_scale != gate_input_scale);
  if (diff_up && !scratch_x_q_up_bf16) return -1;

  /* M15 SM120 Native m16n8k64 NVFP4 TensorCore Fast Path (fused SwiGLU+NVFP4 quant, zero mid-quant kernel!). */
  if (sm120_fp4_tc_decode_enabled() && (hidden_dim & 63) == 0 && (inter_dim & 63) == 0) {
    const auto sl = slice_nvfp4_act_scratch(scratch_x_q_bf16, scratch_x_q_up_bf16, scratch_mid_bf16,
                                            m, hidden_dim, inter_dim, diff_up);
    const int32_t in_blks = m * (hidden_dim >> 4);
    quant_pack_nvfp4_contig_kernel<<<static_cast<uint32_t>((in_blks + 15) / 16), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), m, hidden_dim,
        gate_input_scale, up_input_scale, diff_up, sl.xg_fp4, sl.xg_sf, sl.xu_fp4, sl.xu_sf);

    const uint32_t gu_blocks = static_cast<uint32_t>((inter_dim + 15) / 16);
    auto launch_gu = [&]<bool kA256>() {
      if (hidden_dim >= 1024) {
        nvfp4_tc_single_gate_up_swiglu_pack_splitk4_kernel<kA256><<<gu_blocks, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
            reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
            static_cast<const uint4*>(gate_w), static_cast<const uint32_t*>(gate_sf), gate_alpha,
            static_cast<const uint4*>(up_w), static_cast<const uint32_t*>(up_sf), up_alpha,
            down_input_scale, m, inter_dim, hidden_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
      } else {
        nvfp4_tc_single_gate_up_swiglu_pack_kernel<kA256><<<gu_blocks, 32, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
            reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
            static_cast<const uint4*>(gate_w), static_cast<const uint32_t*>(gate_sf), gate_alpha,
            static_cast<const uint4*>(up_w), static_cast<const uint32_t*>(up_sf), up_alpha,
            down_input_scale, m, inter_dim, hidden_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
      }
    };
    if ((hidden_dim & 255) == 0) launch_gu.template operator()<true>();
    else launch_gu.template operator()<false>();

    const uint32_t dn_blocks = static_cast<uint32_t>((hidden_dim + 15) / 16);
    auto launch_dn = [&]<bool kA256>() {
      if (inter_dim >= 1024) {
        nvfp4_tc_single_down_splitk4_kernel<kA256><<<dn_blocks, 128, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
            static_cast<const uint4*>(down_w), static_cast<const uint32_t*>(down_sf), down_alpha,
            m, hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_bf16));
      } else {
        nvfp4_tc_single_down_kernel<kA256><<<dn_blocks, 32, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
            static_cast<const uint4*>(down_w), static_cast<const uint32_t*>(down_sf), down_alpha,
            m, hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(out_bf16));
      }
    };
    if ((inter_dim & 255) == 0) launch_dn.template operator()<true>();
    else launch_dn.template operator()<false>();

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  /* 1. W4A4 quantize-dequantize input x [m, hidden_dim] (fallback for non-SM120 / non-64 dims) */
  const int32_t in_blks = m * (hidden_dim >> 4);
  quant_w4a4_contig_kernel<<<static_cast<uint32_t>((in_blks + 15) / 16), 256, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), m, hidden_dim,
      gate_input_scale, up_input_scale, diff_up,
      static_cast<__nv_bfloat16*>(scratch_x_q_bf16), static_cast<__nv_bfloat16*>(scratch_x_q_up_bf16));

  /* 2. Fused Gate + Up + Clamped SwiGLU */
  const auto* xg = static_cast<const __nv_bfloat16*>(scratch_x_q_bf16);
  const auto* xu = diff_up ? static_cast<const __nv_bfloat16*>(scratch_x_q_up_bf16) : xg;
  const uint32_t g_blocks = static_cast<uint32_t>((inter_dim + 3) / 4);
  if (!dispatch_m_1_8_host(m, [&]<int M>() {
        nvfp4_single_gate_up_swiglu_kernel<M><<<g_blocks, 128, 0, cu_stream>>>(
            xg, xu, static_cast<const uint8_t*>(gate_w), static_cast<const uint32_t*>(gate_sf), gate_alpha,
            static_cast<const uint8_t*>(up_w), static_cast<const uint32_t*>(up_sf), up_alpha,
            inter_dim, hidden_dim, swiglu_limit, static_cast<__nv_bfloat16*>(scratch_mid_bf16));
      })) return -2;

  /* 3. In-place W4A4 quantize-dequantize mid [m, inter_dim] */
  const int32_t mid_blks = m * (inter_dim >> 4);
  quant_w4a4_contig_kernel<<<static_cast<uint32_t>((mid_blks + 15) / 16), 256, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(scratch_mid_bf16), m, inter_dim,
      down_input_scale, down_input_scale, false, static_cast<__nv_bfloat16*>(scratch_mid_bf16), nullptr);

  /* 4. Down projection [m, inter_dim] -> [m, hidden_dim] */
  const uint32_t d_blocks = static_cast<uint32_t>((hidden_dim + 7) / 8);
  if (!dispatch_m_1_8_host(m, [&]<int M>() {
        nvfp4_single_down_kernel<M><<<d_blocks, 128, 0, cu_stream>>>(
            static_cast<const __nv_bfloat16*>(scratch_mid_bf16), static_cast<const uint8_t*>(down_w),
            static_cast<const uint32_t*>(down_sf), down_alpha, hidden_dim, inter_dim,
            static_cast<__nv_bfloat16*>(out_bf16));
      })) return -2;

  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

static int32_t nvfp4_decode_moe_f64_impl(
    void* stream,
    const void* x_lat_bf16,
    const LoomNvfp4DecodeExpertDesc* h_experts,
    int32_t num_experts,
    const int32_t* h_row_to_tok,
    const float* h_row_weights,
    int32_t total_rows,
    int32_t zero_init_num_tokens,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* scratch_down_bf16,
    double* inout_acc_f64) {
  if (num_experts < 0 || total_rows < 0 || hidden_dim <= 0 || inter_dim <= 0) return -1;
  if (num_experts == 0 || total_rows == 0) return 0;
  if ((hidden_dim & 15) != 0 || (inter_dim & 15) != 0) return -2;
  if (!x_lat_bf16 || !h_experts || !h_row_to_tok || !h_row_weights ||
      !scratch_x_q_bf16 || !scratch_mid_bf16 || !scratch_down_bf16 || !inout_acc_f64) {
    return -1;
  }

  bool any_diff_up = false;
  int32_t max_me = 0;
  for (int32_t e = 0; e < num_experts; ++e) {
    if (h_experts[e].m_e < 0 || h_experts[e].m_e > 8) return -2;
    if (h_experts[e].m_e > max_me) max_me = h_experts[e].m_e;
    if (h_experts[e].up_input_scale != h_experts[e].gate_input_scale) any_diff_up = true;
  }
  if (any_diff_up && !scratch_x_q_up_bf16) return -1;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  const bool tc_ready = sm120_fp4_tc_decode_enabled() && ((hidden_dim & 63) == 0) && ((inter_dim & 63) == 0);

  /* Fast Path: Inline Hardware Constant-Memory (__grid_constant__) + 2-Stage cp.async.cg!
   * Zero Copy Engine traffic, zero uncached UVA PCIe stalls, zero ring mutex/event overhead, 0-ULP exact! */
  int32_t max_tok = -1;
  bool tok_in_i16 = true;
  for (int32_t r = 0; r < total_rows; ++r) {
    const int32_t tk = h_row_to_tok[r];
    if (tk > max_tok) max_tok = tk;
    if (tk < -32768 || tk > 32767) tok_in_i16 = false;
  }
  if (tc_ready && num_experts <= kMaxInlineNvfp4Experts && total_rows <= kMaxInlineNvfp4Rows &&
      tok_in_i16 && max_tok < 8 && zero_init_num_tokens <= 8) {
    Nvfp4InlineGatherMeta gmeta{};
    Nvfp4InlineGuMeta gumeta{};
    Nvfp4InlineDnMeta dnmeta{};
    Nvfp4InlineScatterMeta smeta{};
    for (int32_t r = 0; r < total_rows; ++r) {
      gmeta.row_to_tok[r] = static_cast<int16_t>(h_row_to_tok[r]);
      smeta.row_to_tok[r] = static_cast<int16_t>(h_row_to_tok[r]);
      smeta.row_weights[r] = h_row_weights[r];
    }
    for (int32_t e = 0; e < num_experts; ++e) {
      const auto& d = h_experts[e];
      gumeta.e[e] = {d.gate_w, d.gate_sf, d.up_w, d.up_sf,
                     d.gate_alpha, d.up_alpha, d.down_input_scale,
                     static_cast<int16_t>(d.row_start), static_cast<int8_t>(d.m_e),
                     static_cast<int8_t>(d.up_input_scale != d.gate_input_scale ? 1 : 0)};
      dnmeta.e[e] = {d.down_w, d.down_sf, d.down_alpha,
                     static_cast<int16_t>(d.row_start), static_cast<int16_t>(d.m_e)};
      for (int32_t j = 0; j < d.m_e; ++j) {
        const int32_t r = d.row_start + j;
        if (r >= 0 && r < total_rows) {
          gmeta.row_gin[r] = d.gate_input_scale;
          gmeta.row_uin[r] = d.up_input_scale;
        }
      }
    }

    const auto sl = slice_nvfp4_act_scratch(scratch_x_q_bf16, scratch_x_q_up_bf16, scratch_mid_bf16,
                                            total_rows, hidden_dim, inter_dim, any_diff_up);
    const int32_t in_blks = total_rows * (hidden_dim >> 4);
    gather_quant_pack_nvfp4_moe_inline_kernel<<<static_cast<uint32_t>((in_blks + 15) / 16), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_lat_bf16), gmeta, total_rows, hidden_dim, any_diff_up,
        sl.xg_fp4, sl.xg_sf, sl.xu_fp4, sl.xu_sf);

    if ((hidden_dim & 255) == 0) {
      if (num_experts <= 3) {
        const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 15) / 16), static_cast<uint32_t>(num_experts), 1);
        nvfp4_tc_grouped_gate_up_swiglu_cpasync_inline_kernel<1><<<gu_grid, 32, 0, cu_stream>>>(
            gumeta, reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
            reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
            hidden_dim, inter_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
      } else {
        const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 31) / 32), static_cast<uint32_t>(num_experts), 1);
        nvfp4_tc_grouped_gate_up_swiglu_cpasync_inline_kernel<2><<<gu_grid, 64, 0, cu_stream>>>(
            gumeta, reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
            reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
            hidden_dim, inter_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
      }
    } else {
      const dim3 gu_grid(static_cast<uint32_t>((inter_dim + 63) / 64), static_cast<uint32_t>(num_experts), 1);
      nvfp4_tc_grouped_gate_up_swiglu_pack_inline_generic_kernel<<<gu_grid, 128, 0, cu_stream>>>(
          gumeta, reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
          reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
          hidden_dim, inter_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
    }

    if ((inter_dim & 255) == 0) {
      if (num_experts <= 3) {
        const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 15) / 16), static_cast<uint32_t>(num_experts), 1);
        nvfp4_tc_grouped_down_cpasync_inline_kernel<1><<<dn_grid, 32, 0, cu_stream>>>(
            dnmeta, reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
            hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(scratch_down_bf16));
      } else {
        const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 31) / 32), static_cast<uint32_t>(num_experts), 1);
        nvfp4_tc_grouped_down_cpasync_inline_kernel<2><<<dn_grid, 64, 0, cu_stream>>>(
            dnmeta, reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
            hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(scratch_down_bf16));
      }
    } else {
      const dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_experts), 1);
      nvfp4_tc_grouped_down_inline_generic_kernel<<<dn_grid, 128, 0, cu_stream>>>(
          dnmeta, reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
          hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(scratch_down_bf16));
    }

    if (zero_init_num_tokens > 0) {
      const dim3 sc_grid(static_cast<uint32_t>((hidden_dim + 31) / 32), static_cast<uint32_t>(zero_init_num_tokens), 1);
      scatter_weighted_f64_inline_kernel<true><<<sc_grid, 32, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(scratch_down_bf16), smeta, total_rows, hidden_dim, inout_acc_f64);
    } else if (max_tok >= 0) {
      const dim3 sc_grid(static_cast<uint32_t>((hidden_dim + 31) / 32), static_cast<uint32_t>(max_tok + 1), 1);
      scatter_weighted_f64_inline_kernel<false><<<sc_grid, 32, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(scratch_down_bf16), smeta, total_rows, hidden_dim, inout_acc_f64);
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  /* Pack all small per-layer metadata into ONE contiguous pinned buffer -> ONE H2D copy! */
  const size_t off_experts = 0;
  const size_t off_row_to_tok = align16(off_experts + static_cast<size_t>(num_experts) * sizeof(LoomNvfp4DecodeExpertDesc));
  const size_t off_row_weights = align16(off_row_to_tok + static_cast<size_t>(total_rows) * sizeof(int32_t));
  const size_t off_row_gate_in = align16(off_row_weights + static_cast<size_t>(total_rows) * sizeof(float));
  const size_t off_row_up_in = align16(off_row_gate_in + static_cast<size_t>(total_rows) * sizeof(float));
  const size_t off_row_down_in = align16(off_row_up_in + static_cast<size_t>(total_rows) * sizeof(float));
  const size_t total_meta_bytes = align16(off_row_down_in + static_cast<size_t>(total_rows) * sizeof(float));

  DecodeMoeRing::Lease lease = decode_moe_ring().acquire();
  DecodeMoeRingSlot& slot = *lease.slot;
  if (!slot.ensure(total_meta_bytes)) return -11;

  std::memcpy(slot.h_buf + off_experts, h_experts,
              static_cast<size_t>(num_experts) * sizeof(LoomNvfp4DecodeExpertDesc));
  std::memcpy(slot.h_buf + off_row_to_tok, h_row_to_tok,
              static_cast<size_t>(total_rows) * sizeof(int32_t));
  std::memcpy(slot.h_buf + off_row_weights, h_row_weights,
              static_cast<size_t>(total_rows) * sizeof(float));

  auto* h_gin = reinterpret_cast<float*>(slot.h_buf + off_row_gate_in);
  auto* h_uin = reinterpret_cast<float*>(slot.h_buf + off_row_up_in);
  auto* h_din = reinterpret_cast<float*>(slot.h_buf + off_row_down_in);
  for (int32_t e = 0; e < num_experts; ++e) {
    const auto& d = h_experts[e];
    for (int32_t j = 0; j < d.m_e; ++j) {
      const int32_t r = d.row_start + j;
      if (r >= 0 && r < total_rows) {
        h_gin[r] = d.gate_input_scale;
        h_uin[r] = d.up_input_scale;
        h_din[r] = d.down_input_scale;
      }
    }
  }

  cudaError_t err = cudaSuccess;
  if (slot.is_mapped_uva) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
  } else {
    err = cudaMemcpyAsync(slot.d_buf, slot.h_buf, total_meta_bytes, cudaMemcpyHostToDevice, cu_stream);
    if (err != cudaSuccess) {
      clear_cuda_err();
      return -static_cast<int32_t>(err);
    }
  }

  const auto* d_experts = reinterpret_cast<const LoomNvfp4DecodeExpertDesc*>(slot.d_buf + off_experts);
  const auto* d_row_to_tok = reinterpret_cast<const int32_t*>(slot.d_buf + off_row_to_tok);
  const auto* d_row_weights = reinterpret_cast<const float*>(slot.d_buf + off_row_weights);
  const auto* d_row_gin = reinterpret_cast<const float*>(slot.d_buf + off_row_gate_in);
  const auto* d_row_uin = reinterpret_cast<const float*>(slot.d_buf + off_row_up_in);
  const auto* d_row_din = reinterpret_cast<const float*>(slot.d_buf + off_row_down_in);

  if (tc_ready) {
    /* M15 Blackwell SM120 Native m16n8k64 NVFP4 TensorCore Decode MoE. */
    const auto sl = slice_nvfp4_act_scratch(scratch_x_q_bf16, scratch_x_q_up_bf16, scratch_mid_bf16,
                                            total_rows, hidden_dim, inter_dim, any_diff_up);
    const int32_t in_blks = total_rows * (hidden_dim >> 4);
    gather_quant_pack_nvfp4_moe_kernel<<<static_cast<uint32_t>((in_blks + 15) / 16), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_lat_bf16), d_row_to_tok, d_row_gin, d_row_uin,
        total_rows, hidden_dim, any_diff_up, sl.xg_fp4, sl.xg_sf, sl.xu_fp4, sl.xu_sf);

    dim3 gu_grid(static_cast<uint32_t>((inter_dim + 63) / 64), static_cast<uint32_t>(num_experts), 1);
    auto launch_gu = [&]<bool kA256>() {
      nvfp4_tc_grouped_gate_up_swiglu_pack_kernel<kA256><<<gu_grid, 128, 0, cu_stream>>>(
          d_experts, reinterpret_cast<const uint32_t*>(sl.xg_fp4), reinterpret_cast<const uint32_t*>(sl.xg_sf),
          reinterpret_cast<const uint32_t*>(sl.xu_fp4), reinterpret_cast<const uint32_t*>(sl.xu_sf),
          hidden_dim, inter_dim, swiglu_limit, sl.mid_fp4, sl.mid_sf);
    };
    if ((hidden_dim & 255) == 0) launch_gu.template operator()<true>();
    else launch_gu.template operator()<false>();

    dim3 dn_grid(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_experts), 1);
    auto launch_dn = [&]<bool kA256>() {
      nvfp4_tc_grouped_down_kernel<kA256><<<dn_grid, 128, 0, cu_stream>>>(
          d_experts, reinterpret_cast<const uint32_t*>(sl.mid_fp4), reinterpret_cast<const uint32_t*>(sl.mid_sf),
          hidden_dim, inter_dim, static_cast<__nv_bfloat16*>(scratch_down_bf16));
    };
    if ((inter_dim & 255) == 0) launch_dn.template operator()<true>();
    else launch_dn.template operator()<false>();
  } else {
    /* Fallback scalar path (non-SM120 or non-64 dims) */
    const int32_t in_blks = total_rows * (hidden_dim >> 4);
    gather_quant_w4a4_moe_kernel<<<static_cast<uint32_t>((in_blks + 15) / 16), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_lat_bf16), d_row_to_tok, d_row_gin, d_row_uin,
        total_rows, hidden_dim, any_diff_up,
        static_cast<__nv_bfloat16*>(scratch_x_q_bf16), static_cast<__nv_bfloat16*>(scratch_x_q_up_bf16));

    dim3 gate_grid(static_cast<uint32_t>((inter_dim + 3) / 4), static_cast<uint32_t>(num_experts), 1);
    const auto* xg_ptr = static_cast<const __nv_bfloat16*>(scratch_x_q_bf16);
    const auto* xu_ptr = any_diff_up ? static_cast<const __nv_bfloat16*>(scratch_x_q_up_bf16) : nullptr;
    auto* mid_ptr = static_cast<__nv_bfloat16*>(scratch_mid_bf16);
    dispatch_max_me_host(max_me, [&]<int kMaxM>() {
      nvfp4_grouped_decode_gate_up_swiglu_kernel<kMaxM><<<gate_grid, 128, 0, cu_stream>>>(
          d_experts, xg_ptr, xu_ptr, hidden_dim, inter_dim, swiglu_limit, mid_ptr);
    });

    const int32_t mid_blks = total_rows * (inter_dim >> 4);
    quant_w4a4_mid_moe_kernel<<<static_cast<uint32_t>((mid_blks + 15) / 16), 256, 0, cu_stream>>>(
        mid_ptr, d_row_din, total_rows, inter_dim);

    dim3 down_grid(static_cast<uint32_t>((hidden_dim + 7) / 8), static_cast<uint32_t>(num_experts), 1);
    auto* down_ptr = static_cast<__nv_bfloat16*>(scratch_down_bf16);
    dispatch_max_me_host(max_me, [&]<int kMaxM>() {
      nvfp4_grouped_decode_down_kernel<kMaxM><<<down_grid, 128, 0, cu_stream>>>(
          d_experts, mid_ptr, hidden_dim, inter_dim, down_ptr);
    });
  }

  /* 5. Deterministic FP64 Scatter-Add or Zero-Init Scatter-Set (100% cache-partition invariant!) */
  const int32_t sc_rc = (zero_init_num_tokens > 0)
      ? loom_cuda_scatter_weighted_set_bf16_to_f64(
            stream, scratch_down_bf16, d_row_to_tok, d_row_weights, total_rows, zero_init_num_tokens,
            hidden_dim, inout_acc_f64)
      : loom_cuda_scatter_weighted_add_bf16_to_f64(
            stream, scratch_down_bf16, d_row_to_tok, d_row_weights, total_rows, hidden_dim, inout_acc_f64);

  err = cudaGetLastError();
  if (cudaEventRecord(slot.done_event, cu_stream) == cudaSuccess) {
    slot.event_recorded = true;
  } else {
    clear_cuda_err();
  }
  if (sc_rc != 0) return sc_rc;
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_nvfp4_decode_moe_f64(
    void* stream,
    const void* x_lat_bf16,
    const LoomNvfp4DecodeExpertDesc* h_experts,
    int32_t num_experts,
    const int32_t* h_row_to_tok,
    const float* h_row_weights,
    int32_t total_rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* scratch_down_bf16,
    double* inout_acc_f64) {
  return nvfp4_decode_moe_f64_impl(
      stream, x_lat_bf16, h_experts, num_experts, h_row_to_tok, h_row_weights, total_rows,
      /*zero_init_num_tokens=*/0, hidden_dim, inter_dim, swiglu_limit,
      scratch_x_q_bf16, scratch_x_q_up_bf16, scratch_mid_bf16, scratch_down_bf16, inout_acc_f64);
}

int32_t loom_cuda_nvfp4_decode_moe_set_f64(
    void* stream,
    const void* x_lat_bf16,
    const LoomNvfp4DecodeExpertDesc* h_experts,
    int32_t num_experts,
    const int32_t* h_row_to_tok,
    const float* h_row_weights,
    int32_t total_rows,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* scratch_down_bf16,
    double* out_acc_f64) {
  return nvfp4_decode_moe_f64_impl(
      stream, x_lat_bf16, h_experts, num_experts, h_row_to_tok, h_row_weights, total_rows,
      num_tokens, hidden_dim, inter_dim, swiglu_limit,
      scratch_x_q_bf16, scratch_x_q_up_bf16, scratch_mid_bf16, scratch_down_bf16, out_acc_f64);
}

int32_t loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled(
    void* stream,
    const void* src_bf16,
    int32_t n,
    int32_t k,
    float weight_scale2,
    void* out_nvfp4,
    void* out_sf_swizzled) {
  if (n <= 0 || k <= 0 || (k & 63) != 0) return -2;
  if (!src_bf16 || !out_nvfp4 || !out_sf_swizzled) return -1;
  const int32_t n_padded = ((n + 127) / 128) * 128;
  const int32_t total_warps = n_padded * (k >> 6);
  const uint32_t blocks = static_cast<uint32_t>((total_warps + 7) / 8);
  quantize_bf16_weights_nvfp4_swizzled_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), n, k, weight_scale2,
      static_cast<uint8_t*>(out_nvfp4), static_cast<uint32_t*>(out_sf_swizzled));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_nvfp4_gemv_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf_swizzled,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    float* d_f32,
    void* act_scratch_opt) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (m > 8 || (k & 63) != 0 || !sm120_fp4_tc_decode_enabled()) return -2;
  if (!a_bf16 || !b_nvfp4 || !b_sf_swizzled || !d_f32) return -1;

  const size_t fp4_bytes = align64(static_cast<size_t>(m) * static_cast<size_t>(k >> 1));
  const size_t sf_bytes = align64(static_cast<size_t>(m) * static_cast<size_t>(k >> 4));
  const size_t need_bytes = fp4_bytes + sf_bytes + 64ULL;
  uint8_t* scratch = act_scratch_opt ? static_cast<uint8_t*>(act_scratch_opt) : gemv_act_scratch().ensure(need_bytes);
  if (!scratch) return -11;

  uint8_t* a_fp4 = scratch;
  uint8_t* a_sf = scratch + fp4_bytes;
  float* a_tok_scales = reinterpret_cast<float*>(scratch + fp4_bytes + sf_bytes);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

  quant_pack_nvfp4_dynamic_tokens_kernel<<<static_cast<uint32_t>(m), 256, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), m, k, a_fp4, a_sf, a_tok_scales);

  if ((k & 255) == 0) {
    const uint32_t blocks = static_cast<uint32_t>((n + 63) / 64);
    nvfp4_tc_gemv_cpasync_f32out_kernel<<<blocks, 128, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(a_fp4), reinterpret_cast<const uint32_t*>(a_sf),
        a_tok_scales, static_cast<const uint4*>(b_nvfp4), static_cast<const uint32_t*>(b_sf_swizzled),
        b_scale2, m, n, k, d_f32);
  } else {
    const uint32_t blocks = static_cast<uint32_t>((n + 63) / 64);
    nvfp4_tc_gemv_f32out_kernel<false><<<blocks, 128, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(a_fp4), reinterpret_cast<const uint32_t*>(a_sf),
        a_tok_scales, static_cast<const uint4*>(b_nvfp4), static_cast<const uint32_t*>(b_sf_swizzled),
        b_scale2, m, n, k, d_f32);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // extern "C"
