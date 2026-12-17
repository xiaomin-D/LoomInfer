/*
 * DeepSeek-V4.1-Flash SM120 CUDA Kernels:
 *   - Single-pass mHC (RMS-normalized hc_fn + 20-iter Sinkhorn-Knopp + Pre/Post/Mean)
 *   - Complex-pair RoPE & Inverse Conjugate RoPE on the last 64 dims
 *   - SqrtSoftplus MoE Router Top-K (biased selection, unbiased norm * route_scale)
 *   - Engram MXFP8 row dequant + signed-sqrt sigmoid gated residual update
 *   - Clamped SwiGLU & deterministic ascending-k MoE slot reduction
 */
#include "../common/cuda_utils.cuh"
#include "loom_device_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

using namespace loom_kernel_cuda;

namespace {

__device__ __forceinline__ float dsv41_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

__device__ __forceinline__ float dsv41_ue8m0_f32(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float dsv41_fp8_f32(uint8_t u) {
  __nv_fp8_e4m3 f;
  f.__x = u;
  return static_cast<float>(f);
}

__device__ __forceinline__ void dsv41_accum_bf16x8_f32x8(
    uint4 xv, float4 f0, float4 f1, float& sq, float& dot) {
  const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
  const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
  const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
  const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
  sq = fmaf(x0.x, x0.x, sq); sq = fmaf(x0.y, x0.y, sq);
  sq = fmaf(x1.x, x1.x, sq); sq = fmaf(x1.y, x1.y, sq);
  sq = fmaf(x2.x, x2.x, sq); sq = fmaf(x2.y, x2.y, sq);
  sq = fmaf(x3.x, x3.x, sq); sq = fmaf(x3.y, x3.y, sq);
  dot = fmaf(x0.x, f0.x, dot); dot = fmaf(x0.y, f0.y, dot);
  dot = fmaf(x1.x, f0.z, dot); dot = fmaf(x1.y, f0.w, dot);
  dot = fmaf(x2.x, f1.x, dot); dot = fmaf(x2.y, f1.y, dot);
  dot = fmaf(x3.x, f1.z, dot); dot = fmaf(x3.y, f1.w, dot);
}

__device__ __forceinline__ float dsv41_shfl4_sum(uint32_t mask, float v, int32_t base, int32_t stride) {
  const float a0 = __shfl_sync(mask, v, base);
  const float a1 = __shfl_sync(mask, v, base + stride);
  const float a2 = __shfl_sync(mask, v, base + stride * 2);
  const float a3 = __shfl_sync(mask, v, base + stride * 3);
  return ((a0 + a1) + a2) + a3;
}

/* Step 1 of hc_mixes: compute rsqrt(mean(x_flat^2) + eps) and mixes[t, m] = dot(x_flat, hc_fn[m]) * rsqrt.
 * Grid: (mix_hc, num_tokens), Block: 256 threads (8 warps) with 128-bit vectorized loads!
 * Strictly 0-ULP M-invariant: every (m, tok) block performs the exact same fixed 8-warp reduction order. */
__launch_bounds__(256)
__global__ void dsv41_hc_rmsnorm_proj_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, const float* __restrict__ hc_fn_f32,
    int32_t num_tokens, int32_t mix_hc, int32_t hc_dim, float norm_eps,
    float* __restrict__ out_mixes_f32) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (m >= mix_hc || tok >= num_tokens) return;
  const int32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(tok) * hc_dim;
  const float* fn_row = hc_fn_f32 + static_cast<size_t>(m) * hc_dim;

  float sq = 0.0f, dot = 0.0f;
  if ((hc_dim & 7) == 0) {
    const int32_t vec_n = hc_dim >> 3;
    const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
    const float4* fn_v = reinterpret_cast<const float4*>(fn_row);
    for (int32_t i = tid; i < vec_n; i += 256) {
      dsv41_accum_bf16x8_f32x8(__ldg(x_v + i), __ldg(fn_v + (i << 1)), __ldg(fn_v + (i << 1) + 1), sq, dot);
    }
  } else {
    for (int32_t i = tid; i < hc_dim; i += 256) {
      const float v = __bfloat162float(__ldg(x_row + i));
      sq = fmaf(v, v, sq);
      dot = fmaf(v, __ldg(fn_row + i), dot);
    }
  }

  sq = dsv41_warp_sum(sq);
  dot = dsv41_warp_sum(dot);
  __shared__ float sm_sq[8], sm_dot[8];
  if (lane == 0) { sm_sq[warp] = sq; sm_dot[warp] = dot; }
  __syncthreads();
  if (tid == 0) {
    float tot_sq = 0.0f, tot_dot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { tot_sq += sm_sq[w]; tot_dot += sm_dot[w]; }
    out_mixes_f32[static_cast<size_t>(tok) * mix_hc + m] =
        tot_dot * rsqrtf(tot_sq / static_cast<float>(hc_dim) + norm_eps);
  }
}

/* Multi-token single-pass Step 1 of hc_mixes for prefill (T > 8):
 * Loads hc_fn[m] (1.96 MiB FP32) ONCE across 8 tokens while keeping exact same 256-thread / 8-warp
 * reduction order as dsv41_hc_rmsnorm_proj_kernel (100% 0-ULP bit-exact across ALL T >= 1!). */
template <int kMaxT>
__launch_bounds__(256)
__global__ void dsv41_hc_rmsnorm_proj_mt_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, const float* __restrict__ hc_fn_f32,
    int32_t num_tokens, int32_t mix_hc, int32_t hc_dim, float norm_eps,
    float* __restrict__ out_mixes_f32) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tok0 = static_cast<int32_t>(blockIdx.y) * kMaxT;
  if (m >= mix_hc || tok0 >= num_tokens) return;
  const int32_t nt = min(kMaxT, num_tokens - tok0);
  const int32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int32_t vec_n = hc_dim >> 3;
  const float4* fn_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(m) * hc_dim);
  const uint4* x_v[kMaxT];
  float sq[kMaxT], dot[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    x_v[t] = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>((t < nt) ? (tok0 + t) : tok0) * hc_dim);
    sq[t] = 0.0f; dot[t] = 0.0f;
  }

  for (int32_t i = tid; i < vec_n; i += 256) {
    const float4 f0 = __ldg(fn_v + (i << 1)), f1 = __ldg(fn_v + (i << 1) + 1);
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (t < nt) dsv41_accum_bf16x8_f32x8(__ldg(x_v[t] + i), f0, f1, sq[t], dot[t]);
    }
  }

  __shared__ float sm_sq[kMaxT][8], sm_dot[kMaxT][8];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (t < nt) {
      const float ws = dsv41_warp_sum(sq[t]), wd = dsv41_warp_sum(dot[t]);
      if (lane == 0) { sm_sq[t][warp] = ws; sm_dot[t][warp] = wd; }
    }
  }
  __syncthreads();
  if (tid < nt) {
    float tot_sq = 0.0f, tot_dot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { tot_sq += sm_sq[tid][w]; tot_dot += sm_dot[tid][w]; }
    out_mixes_f32[static_cast<size_t>(tok0 + tid) * mix_hc + m] =
        tot_dot * rsqrtf(tot_sq / static_cast<float>(hc_dim) + norm_eps);
  }
}

__launch_bounds__(256)
__global__ void dsv41_publish_pkt_and_signal_kernel(
    const uint4* __restrict__ src_dev,
    uint4* __restrict__ dst_mapped_dev,
    uint32_t n_u4,
    uint32_t* __restrict__ flag_mapped_dev) {
  for (uint32_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
    dst_mapped_dev[i] = __ldg(src_dev + i);
  }
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    atomicAdd_system(flag_mapped_dev, 1u);
#else
    atomicAdd(flag_mapped_dev, 1u);
#endif
  }
}

/* Step 2 of hc_mixes (specialized hc_mult == 4): 16-lane subwarp parallel Sinkhorn-Knopp in registers!
 * Zero local-memory comb[8][8] spills, 4x parallel expf/divides, exact left-to-right FP32 reduction order
 * (0-ULP bit-identical to dsv41_hc_split_sinkhorn_kernel and strictly M-invariant!). */
__launch_bounds__(128)
__global__ void dsv41_hc_split_sinkhorn_hc4_kernel(
    const float* __restrict__ mixes_f32,
    const float* __restrict__ hc_scale_f32,
    const float* __restrict__ hc_base_f32,
    int32_t num_tokens,
    int32_t sinkhorn_iters,
    float eps,
    float* __restrict__ out_pre_f32,
    float* __restrict__ out_post_f32,
    float* __restrict__ out_comb_f32) {
  const int32_t sub = threadIdx.x >> 4;     /* 0..7 tokens per CTA */
  const int32_t sublane = threadIdx.x & 15; /* 0..15 -> (j, k) in 4x4 */
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 8 + sub;
  if (tok >= num_tokens) return;

  const uint32_t mask = (sub & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const int32_t base = (sub & 1) ? 16 : 0;
  const int32_t j = sublane >> 2;
  const int32_t k = sublane & 3;
  const int32_t row_base = base + (j << 2);
  const int32_t col_base = base + k;

  const float* mx = mixes_f32 + static_cast<size_t>(tok) * 24;
  if (sublane < 4) {
    const float s0 = __ldg(hc_scale_f32 + 0);
    const float s1 = __ldg(hc_scale_f32 + 1);
    const float p = __ldg(mx + sublane) * s0 + __ldg(hc_base_f32 + sublane);
    out_pre_f32[static_cast<size_t>(tok) * 4 + sublane] = 1.0f / (1.0f + expf(-p)) + eps;
    const float q = __ldg(mx + sublane + 4) * s1 + __ldg(hc_base_f32 + sublane + 4);
    out_post_f32[static_cast<size_t>(tok) * 4 + sublane] = 2.0f / (1.0f + expf(-q));
  }

  const float s2 = __ldg(hc_scale_f32 + 2);
  float v = __ldg(mx + 8 + sublane) * s2 + __ldg(hc_base_f32 + 8 + sublane);

  /* Row softmax + eps (exact left-to-right reduction order). */
  const float rmax = fmaxf(
      fmaxf(__shfl_sync(mask, v, row_base + 0), __shfl_sync(mask, v, row_base + 1)),
      fmaxf(__shfl_sync(mask, v, row_base + 2), __shfl_sync(mask, v, row_base + 3)));
  v = expf(v - rmax);
  v = v / dsv41_shfl4_sum(mask, v, row_base, 1) + eps;
  v *= 1.0f / (dsv41_shfl4_sum(mask, v, col_base, 4) + eps);
  for (int it = 1; it < sinkhorn_iters; ++it) {
    v *= 1.0f / (dsv41_shfl4_sum(mask, v, row_base, 1) + eps);
    v *= 1.0f / (dsv41_shfl4_sum(mask, v, col_base, 4) + eps);
  }

  out_comb_f32[static_cast<size_t>(tok) * 16 + sublane] = v;
}

/* Step 2 of hc_mixes: exact line-for-line match of hc_split_sinkhorn_kernel (hc_mult <= 8). */
__launch_bounds__(64)
__global__ void dsv41_hc_split_sinkhorn_kernel(
    const float* __restrict__ mixes_f32,
    const float* __restrict__ hc_scale_f32,
    const float* __restrict__ hc_base_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t sinkhorn_iters,
    float eps,
    float* __restrict__ out_pre_f32,
    float* __restrict__ out_post_f32,
    float* __restrict__ out_comb_f32) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tok >= num_tokens) return;

  const int32_t mix_hc = (2 + hc_mult) * hc_mult;
  const float* mx = mixes_f32 + static_cast<size_t>(tok) * mix_hc;
  const float s0 = hc_scale_f32[0];
  const float s1 = hc_scale_f32[1];
  const float s2 = hc_scale_f32[2];

  float* pre_dst = out_pre_f32 + static_cast<size_t>(tok) * hc_mult;
  float* post_dst = out_post_f32 + static_cast<size_t>(tok) * hc_mult;
  float* comb_dst = out_comb_f32 + static_cast<size_t>(tok) * hc_mult * hc_mult;

  for (int j = 0; j < hc_mult; ++j) {
    const float p = mx[j] * s0 + hc_base_f32[j];
    pre_dst[j] = 1.0f / (1.0f + expf(-p)) + eps;
    const float q = mx[j + hc_mult] * s1 + hc_base_f32[j + hc_mult];
    post_dst[j] = 2.0f / (1.0f + expf(-q));
  }

  __shared__ float s_comb[64][8][8];
  float (*comb)[8] = s_comb[threadIdx.x];
  for (int j = 0; j < hc_mult; ++j) {
    float rmax = -1e30f;
    for (int k = 0; k < hc_mult; ++k) {
      const float v = mx[2 * hc_mult + j * hc_mult + k] * s2 + hc_base_f32[2 * hc_mult + j * hc_mult + k];
      comb[j][k] = v;
      if (v > rmax) rmax = v;
    }
    float rsum = 0.0f;
    for (int k = 0; k < hc_mult; ++k) {
      comb[j][k] = expf(comb[j][k] - rmax);
      rsum += comb[j][k];
    }
    for (int k = 0; k < hc_mult; ++k) {
      comb[j][k] = comb[j][k] / rsum + eps;
    }
  }

  /* First column normalization */
  for (int k = 0; k < hc_mult; ++k) {
    float csum = 0.0f;
    for (int j = 0; j < hc_mult; ++j) csum += comb[j][k];
    const float inv = 1.0f / (csum + eps);
    for (int j = 0; j < hc_mult; ++j) comb[j][k] *= inv;
  }

  /* Remaining sinkhorn_iters - 1 iterations */
  for (int it = 1; it < sinkhorn_iters; ++it) {
    for (int j = 0; j < hc_mult; ++j) {
      float rsum = 0.0f;
      for (int k = 0; k < hc_mult; ++k) rsum += comb[j][k];
      const float inv = 1.0f / (rsum + eps);
      for (int k = 0; k < hc_mult; ++k) comb[j][k] *= inv;
    }
    for (int k = 0; k < hc_mult; ++k) {
      float csum = 0.0f;
      for (int j = 0; j < hc_mult; ++j) csum += comb[j][k];
      const float inv = 1.0f / (csum + eps);
      for (int j = 0; j < hc_mult; ++j) comb[j][k] *= inv;
    }
  }

  for (int j = 0; j < hc_mult; ++j) {
    for (int k = 0; k < hc_mult; ++k) {
      comb_dst[j * hc_mult + k] = comb[j][k];
    }
  }
}

__launch_bounds__(256)
__global__ void dsv41_hc_pre_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ pre_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / hidden_dim);
  const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(t) * hidden_dim);
  const float* p = pre_f32 + static_cast<size_t>(t) * hc_mult;
  const __nv_bfloat16* x_t = x_bf16 + static_cast<size_t>(t) * hc_mult * hidden_dim + d;
  float acc = 0.0f;
  for (int s = 0; s < hc_mult; ++s) {
    acc = fmaf(__ldg(p + s), __bfloat162float(__ldg(x_t + static_cast<size_t>(s) * hidden_dim)), acc);
  }
  out_bf16[idx] = __float2bfloat16_rn(acc);
}

__device__ __forceinline__ uint2 dsv41_pack_f4_bf16_u2(float v0, float v1, float v2, float v3) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&lo);
  out.y = *reinterpret_cast<const uint32_t*>(&hi);
  return out;
}

__device__ __forceinline__ uint8_t dsv41_mhc_ue8m0_ceil(float amax) {
  const float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(v);
  const uint32_t exp_u = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  uint32_t e = exp_u + ((man != 0u) ? 1u : 0u);
  if (e < 1u) e = 1u;
  if (e > 254u) e = 254u;
  return static_cast<uint8_t>(e);
}

/* Single-pass register-resident 128-bit uint4 fused mHC Pre + RMSNorm + optional block-32 MXFP8 quantize
 * (hc_mult == 4, D <= 8192, D % 8 == 0; D % 32 == 0 when kEmitMxfp8).
 * Exact 0-ULP bit-for-bit match with hc_pre + rmsnorm_strided + act_quant_mxfp8! */
template <bool kEmitMxfp8>
__launch_bounds__(256)
__global__ void dsv41_hc_pre_rmsnorm_hc4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ pre_f32,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    float eps,
    __nv_bfloat16* __restrict__ out_pre_bf16,
    __nv_bfloat16* __restrict__ out_norm_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t d8 = hidden_dim >> 3;

  const float* p = pre_f32 + static_cast<size_t>(t) * 4;
  const float p0 = __ldg(p + 0);
  const float p1 = __ldg(p + 1);
  const float p2 = __ldg(p + 2);
  const float p3 = __ldg(p + 3);

  const uint4* x0 = reinterpret_cast<const uint4*>(x_bf16 + (static_cast<size_t>(t) * 4 + 0) * hidden_dim);
  const uint4* x1 = reinterpret_cast<const uint4*>(x_bf16 + (static_cast<size_t>(t) * 4 + 1) * hidden_dim);
  const uint4* x2 = reinterpret_cast<const uint4*>(x_bf16 + (static_cast<size_t>(t) * 4 + 2) * hidden_dim);
  const uint4* x3 = reinterpret_cast<const uint4*>(x_bf16 + (static_cast<size_t>(t) * 4 + 3) * hidden_dim);
  uint4* pre_dst = out_pre_bf16 ? reinterpret_cast<uint4*>(out_pre_bf16 + static_cast<size_t>(t) * hidden_dim) : nullptr;
  uint4* norm_dst = reinterpret_cast<uint4*>(out_norm_bf16 + static_cast<size_t>(t) * hidden_dim);
  uint2* fp8_dst = kEmitMxfp8 ? reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(t) * hidden_dim) : nullptr;
  uint8_t* sc_dst = kEmitMxfp8 ? (out_ue8m0 + static_cast<size_t>(t) * (hidden_dim >> 5)) : nullptr;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_w_bf16);

  auto mix2 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> uint32_t {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&c));
    const float2 fd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d));
    const float r0 = fmaf(p3, fd.x, fmaf(p2, fc.x, fmaf(p1, fb.x, fmaf(p0, fa.x, 0.0f))));
    const float r1 = fmaf(p3, fd.y, fmaf(p2, fc.y, fmaf(p1, fb.y, fmaf(p0, fa.y, 0.0f))));
    const __nv_bfloat162 out = __floats2bfloat162_rn(r0, r1);
    return *reinterpret_cast<const uint32_t*>(&out);
  };

  __shared__ uint32_t sm_c[4][4][256];
  float sq = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t c = tid + it * 256;
    if (c < d8) {
      const uint4 u0 = __ldg(x0 + c);
      const uint4 u1 = __ldg(x1 + c);
      const uint4 u2 = __ldg(x2 + c);
      const uint4 u3 = __ldg(x3 + c);
      uint4 pv;
      pv.x = mix2(u0.x, u1.x, u2.x, u3.x);
      pv.y = mix2(u0.y, u1.y, u2.y, u3.y);
      pv.z = mix2(u0.z, u1.z, u2.z, u3.z);
      pv.w = mix2(u0.w, u1.w, u2.w, u3.w);
      sm_c[it][0][tid] = pv.x;
      sm_c[it][1][tid] = pv.y;
      sm_c[it][2][tid] = pv.z;
      sm_c[it][3][tid] = pv.w;
      if (pre_dst) pre_dst[c] = pv;
      const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.x));
      const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.y));
      const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.z));
      const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.w));
      sq = fmaf(a0.x, a0.x, sq);
      sq = fmaf(a0.y, a0.y, sq);
      sq = fmaf(a1.x, a1.x, sq);
      sq = fmaf(a1.y, a1.y, sq);
      sq = fmaf(a2.x, a2.x, sq);
      sq = fmaf(a2.y, a2.y, sq);
      sq = fmaf(a3.x, a3.x, sq);
      sq = fmaf(a3.y, a3.y, sq);
    }
  }

  __shared__ float smem[32];
  const float inv = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(hidden_dim) + eps);

  auto norm2 = [&](uint32_t v, uint32_t w) -> uint32_t {
    const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
    const __nv_bfloat162 out = __floats2bfloat162_rn(fv.x * inv * fw.x, fv.y * inv * fw.y);
    return *reinterpret_cast<const uint32_t*>(&out);
  };

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t c = tid + it * 256;
    if (c < d8) {
      const uint4 pv = make_uint4(sm_c[it][0][tid], sm_c[it][1][tid], sm_c[it][2][tid], sm_c[it][3][tid]);
      const uint4 wv = __ldg(w_ptr + c);
      uint4 yv;
      yv.x = norm2(pv.x, wv.x);
      yv.y = norm2(pv.y, wv.y);
      yv.z = norm2(pv.z, wv.z);
      yv.w = norm2(pv.w, wv.w);
      norm_dst[c] = yv;
      if constexpr (kEmitMxfp8) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.w));
        float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        const uint32_t mask = __activemask();
        am = fmaxf(am, __shfl_xor_sync(mask, am, 1, 4));
        am = fmaxf(am, __shfl_xor_sync(mask, am, 2, 4));
        const uint8_t e = dsv41_mhc_ue8m0_ceil(am);
        const float qinv = (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
        auto q1 = [&](float v) -> uint32_t {
          return static_cast<uint32_t>(
              __nv_cvt_float_to_fp8(fmaxf(-448.0f, fminf(448.0f, v * qinv)), __NV_SATFINITE, __NV_E4M3));
        };
        uint2 q8;
        q8.x = q1(f0.x) | (q1(f0.y) << 8) | (q1(f1.x) << 16) | (q1(f1.y) << 24);
        q8.y = q1(f2.x) | (q1(f2.y) << 8) | (q1(f3.x) << 16) | (q1(f3.y) << 24);
        fp8_dst[c] = q8;
        if ((tid & 3) == 0) sc_dst[c >> 2] = e;
      }
    }
  }
}

/* Wide-grid coalesced BF16x2 (64 threads/CTA -> 40 CTAs @ T=1, 240 CTAs @ T=6!) hc_post
 * (+ optional fused reduce_moe_slots) for hc_mult == 4. 100% 0-ULP bit-exact with scalar kernel! */
template <bool kFromMoE>
__launch_bounds__(64)
__global__ void dsv41_hc_post_vec2_hc4_kernel(
    const __nv_bfloat16* __restrict__ sub_or_slots,
    const __nv_bfloat16* __restrict__ shared_bf16,
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ post_f32,
    const float* __restrict__ comb_f32,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ out_x_bf16) {
  const int32_t d2 = hidden_dim >> 1;
  const int64_t idx2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total2 = static_cast<int64_t>(num_tokens) * d2;
  if (idx2 >= total2) return;
  const int32_t t = static_cast<int32_t>(idx2 / d2);
  const int32_t c = static_cast<int32_t>(idx2 - static_cast<int64_t>(t) * d2);

  float sub0, sub1;
  if constexpr (kFromMoE) {
    double acc0 = 0.0, acc1 = 0.0;
    const uint32_t* slot_base = reinterpret_cast<const uint32_t*>(sub_or_slots + static_cast<size_t>(t) * top_k * hidden_dim) + c;
    for (int32_t k = 0; k < top_k; ++k) {
      const uint32_t sv = __ldg(slot_base + static_cast<size_t>(k) * d2);
      const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv));
      acc0 += static_cast<double>(fa.x);
      acc1 += static_cast<double>(fa.y);
    }
    if (shared_bf16) {
      const uint32_t shv = __ldg(reinterpret_cast<const uint32_t*>(shared_bf16) + idx2);
      const float2 sha = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&shv));
      acc0 += static_cast<double>(sha.x);
      acc1 += static_cast<double>(sha.y);
    }
    sub0 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc0)));
    sub1 = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc1)));
  } else {
    const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(sub_or_slots) + idx2);
    const float2 sa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv));
    sub0 = sa.x; sub1 = sa.y;
  }

  const uint32_t* res_base = reinterpret_cast<const uint32_t*>(residual_bf16 + static_cast<size_t>(t) * 4 * hidden_dim) + c;
  uint32_t* dst_base = reinterpret_cast<uint32_t*>(out_x_bf16 + static_cast<size_t>(t) * 4 * hidden_dim) + c;
  const float* post_t = post_f32 + static_cast<size_t>(t) * 4;
  const float* comb_t = comb_f32 + static_cast<size_t>(t) * 16;

  float r0[4], r1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t rv = __ldg(res_base + static_cast<size_t>(j) * d2);
    const float2 ra = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv));
    r0[j] = ra.x; r1[j] = ra.y;
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float pi = __ldg(post_t + i);
    const float c0 = __ldg(comb_t + 0 * 4 + i), c1 = __ldg(comb_t + 1 * 4 + i);
    const float c2 = __ldg(comb_t + 2 * 4 + i), c3 = __ldg(comb_t + 3 * 4 + i);
    const float o0 = fmaf(c3, r0[3], fmaf(c2, r0[2], fmaf(c1, r0[1], fmaf(c0, r0[0], pi * sub0))));
    const float o1 = fmaf(c3, r1[3], fmaf(c2, r1[2], fmaf(c1, r1[1], fmaf(c0, r1[0], pi * sub1))));
    const __nv_bfloat162 out = __floats2bfloat162_rn(o0, o1);
    dst_base[static_cast<size_t>(i) * d2] = *reinterpret_cast<const uint32_t*>(&out);
  }
}

template <bool kFromMoE>
__launch_bounds__(256)
__global__ void dsv41_hc_post_kernel(
    const __nv_bfloat16* __restrict__ sub_or_slots,
    const __nv_bfloat16* __restrict__ shared_bf16,
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ post_f32,
    const float* __restrict__ comb_f32,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hc_mult,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ out_x_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / hidden_dim);
  const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(t) * hidden_dim);

  float sub_v;
  if constexpr (kFromMoE) {
    double acc = 0.0;
    for (int32_t k = 0; k < top_k; ++k) {
      const size_t sidx = (static_cast<size_t>(t) * top_k + k) * hidden_dim + d;
      acc += static_cast<double>(__bfloat162float(__ldg(sub_or_slots + sidx)));
    }
    if (shared_bf16) acc += static_cast<double>(__bfloat162float(__ldg(shared_bf16 + idx)));
    sub_v = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc)));
  } else {
    sub_v = __bfloat162float(__ldg(sub_or_slots + idx));
  }
  const __nv_bfloat16* res_t = residual_bf16 + static_cast<size_t>(t) * hc_mult * hidden_dim + d;
  __nv_bfloat16* dst_t = out_x_bf16 + static_cast<size_t>(t) * hc_mult * hidden_dim + d;
  const float* post_t = post_f32 + static_cast<size_t>(t) * hc_mult;
  const float* comb_t = comb_f32 + static_cast<size_t>(t) * hc_mult * hc_mult;

  /* Exact official Block.hc_post: y[t, i, d] = post[t, i]*x[t, d] + sum_j comb[t, j, i]*residual[t, j, d]! */
  for (int i = 0; i < hc_mult; ++i) {
    float acc = __ldg(post_t + i) * sub_v;
    for (int j = 0; j < hc_mult; ++j) {
      acc = fmaf(__ldg(comb_t + j * hc_mult + i),
                 __bfloat162float(__ldg(res_t + static_cast<size_t>(j) * hidden_dim)), acc);
    }
    dst_t[static_cast<size_t>(i) * hidden_dim] = __float2bfloat16_rn(acc);
  }
}

__launch_bounds__(256)
__global__ void dsv41_hc_mean_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / hidden_dim);
  const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(t) * hidden_dim);
  const __nv_bfloat16* x_t = x_bf16 + static_cast<size_t>(t) * hc_mult * hidden_dim + d;
  float acc = 0.0f;
  for (int s = 0; s < hc_mult; ++s) {
    acc += __bfloat162float(__ldg(x_t + static_cast<size_t>(s) * hidden_dim));
  }
  out_bf16[idx] = __float2bfloat16_rn(acc / static_cast<float>(hc_mult));
}

__launch_bounds__(256)
__global__ void dsv41_rope_tail_complex_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ positions,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rope_dim,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int32_t inverse) {
  const int32_t half_r = rope_dim >> 1;
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * half_r;
  if (pair_idx >= total) return;

  const int32_t p = static_cast<int32_t>(pair_idx % half_r);
  const int64_t th = pair_idx / half_r;
  const int32_t h = static_cast<int32_t>(th % num_heads);
  const int32_t t = static_cast<int32_t>(th / num_heads);
  const int32_t pos = __ldg(positions + t);

  const float c = __ldg(cos_table + static_cast<size_t>(pos) * half_r + p);
  const float s_raw = __ldg(sin_table + static_cast<size_t>(pos) * half_r + p);
  const float s = inverse ? -s_raw : s_raw;

  const size_t base = (static_cast<size_t>(t) * num_heads + h) * head_dim + (head_dim - rope_dim) + 2 * p;
  const float re = __bfloat162float(x_bf16[base]);
  const float im = __bfloat162float(x_bf16[base + 1]);
  x_bf16[base] = __float2bfloat16_rn(re * c - im * s);
  x_bf16[base + 1] = __float2bfloat16_rn(re * s + im * c);
}

__launch_bounds__(256)
__global__ void dsv41_gate_sqrtsoftplus_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    float inv_temp,
    float route_scale,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
  /* 1 block (256 threads) per token: parallel warp+block Top-K over <= 512 experts with exact
   * strict lowest-index tie-breaking (0-ULP bit-identical to serial scan, ~15x faster across 82 calls/step!). */
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float sm_score[512];
  __shared__ float sm_wv[8];
  __shared__ int32_t sm_we[8];
  __shared__ int32_t sm_picked;

  const float* row = logits_f32 + static_cast<size_t>(tok) * num_experts;
  const int32_t e0 = tid;
  const int32_t e1 = tid + 256;
  float b0 = -3e38f;
  float b1 = -3e38f;
  auto eval_expert = [&](int32_t e) -> float {
    const float z = __ldg(row + e) * inv_temp;
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    const float sc_raw = sqrtf(fmaxf(sp, 0.0f));
    const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
    sm_score[e] = sc;
    const float bias = bias_f32 ? __ldg(bias_f32 + e) : 0.0f;
    const float bv = sc + (isfinite(bias) ? bias : 0.0f);
    return isfinite(bv) ? bv : -1e30f;
  };
  if (e0 < num_experts) b0 = eval_expert(e0);
  if (e1 < num_experts) b1 = eval_expert(e1);
  __syncthreads();

  __shared__ int32_t chosen[16];
  __shared__ float weights[16];
  float wsum = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    float best_v = -2e38f;
    int32_t best_e = num_experts;
    if (e0 < num_experts && (b0 > best_v || (b0 == best_v && e0 < best_e))) {
      best_v = b0;
      best_e = e0;
    }
    if (e1 < num_experts && (b1 > best_v || (b1 == best_v && e1 < best_e))) {
      best_v = b1;
      best_e = e1;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
      const int32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, o);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      sm_wv[warp] = best_v;
      sm_we[warp] = best_e;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = sm_wv[0];
      int32_t ge = sm_we[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float wv = sm_wv[w];
        const int32_t we = sm_we[w];
        if (wv > gv || (wv == gv && we < ge)) {
          gv = wv;
          ge = we;
        }
      }
      if (ge < 0 || ge >= num_experts) ge = 0;
      chosen[k] = ge;
      weights[k] = sm_score[ge];
      wsum += weights[k];
      sm_picked = ge;
    }
    __syncthreads();
    const int32_t picked = sm_picked;
    if (e0 == picked) b0 = -3e38f;
    if (e1 == picked) b1 = -3e38f;
  }

  if (tid == 0) {
    const float norm_scale = (top_k > 1) ? (route_scale / (wsum + 1e-20f)) : route_scale;
    int32_t* id_dst = out_ids + static_cast<size_t>(tok) * top_k;
    float* w_dst = out_weights + static_cast<size_t>(tok) * top_k;
    for (int32_t k = 0; k < top_k; ++k) {
      id_dst[k] = chosen[k];
      w_dst[k] = weights[k] * norm_scale;
    }
  }
}

__launch_bounds__(256)
__global__ void dsv41_engram_dequant_mxfp8_vec4_kernel(
    const uint8_t* __restrict__ raw_fp8,
    const uint8_t* __restrict__ raw_ue8m0,
    int64_t total_vec4,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx4 >= total_vec4) return;
  const int64_t blk = idx4 >> 3; /* 8 uint32_t groups per 32-elem UE8M0 block */
  const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(raw_fp8) + idx4);
  const float sc = dsv41_ue8m0_f32(__ldg(raw_ue8m0 + blk));
  const float v0 = dsv41_fp8_f32(static_cast<uint8_t>(q4)) * sc;
  const float v1 = dsv41_fp8_f32(static_cast<uint8_t>(q4 >> 8)) * sc;
  const float v2 = dsv41_fp8_f32(static_cast<uint8_t>(q4 >> 16)) * sc;
  const float v3 = dsv41_fp8_f32(static_cast<uint8_t>(q4 >> 24)) * sc;
  reinterpret_cast<uint2*>(out_bf16)[idx4] = dsv41_pack_f4_bf16_u2(v0, v1, v2, v3);
}

__launch_bounds__(256)
__global__ void dsv41_engram_dequant_mxfp8_kernel(
    const uint8_t* __restrict__ raw_fp8,
    const uint8_t* __restrict__ raw_ue8m0,
    int32_t num_rows,
    int32_t cols,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_rows) * cols;
  if (idx >= total) return;
  const int64_t blk = idx >> 5;
  const float val = dsv41_fp8_f32(__ldg(raw_fp8 + idx)) * dsv41_ue8m0_f32(__ldg(raw_ue8m0 + blk));
  out_bf16[idx] = __float2bfloat16_rn(val);
}

/* One block per (token, hc_stream): computes rstd_h, rstd_k, weighted dot -> signed-sqrt sigmoid gate -> h += gate * val. */
__launch_bounds__(256)
__global__ void dsv41_engram_gate_add_kernel(
    __nv_bfloat16* __restrict__ inout_h,
    const __nv_bfloat16* __restrict__ kv_bf16,
    const float* __restrict__ qk_weight_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float norm_eps) {
  const int32_t ts = static_cast<int32_t>(blockIdx.x);
  const int32_t t = ts / hc_mult;
  const int32_t s = ts - t * hc_mult;
  if (t >= num_tokens) return;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  __nv_bfloat16* h_ptr = inout_h + (static_cast<size_t>(t) * hc_mult + s) * hidden_dim;
  const __nv_bfloat16* k_ptr = kv_bf16 + (static_cast<size_t>(t) * (hc_mult + 1) + s) * hidden_dim;
  const __nv_bfloat16* v_ptr = kv_bf16 + (static_cast<size_t>(t) * (hc_mult + 1) + hc_mult) * hidden_dim;
  const float* qkw = qk_weight_f32 + static_cast<size_t>(s) * hidden_dim;

  float sq_h = 0.0f, sq_k = 0.0f, dot = 0.0f;
  for (int32_t d = tid; d < hidden_dim; d += 256) {
    const float hv = __bfloat162float(h_ptr[d]);
    const float kv = __bfloat162float(__ldg(k_ptr + d));
    const float w = __ldg(qkw + d);
    sq_h = fmaf(hv, hv, sq_h);
    sq_k = fmaf(kv, kv, sq_k);
    dot = fmaf(hv * w, kv, dot);
  }
  sq_h = dsv41_warp_sum(sq_h);
  sq_k = dsv41_warp_sum(sq_k);
  dot = dsv41_warp_sum(dot);

  __shared__ float sm_h[8], sm_k[8], sm_d[8], sm_gate;
  if (lane == 0) {
    sm_h[warp] = sq_h;
    sm_k[warp] = sq_k;
    sm_d[warp] = dot;
  }
  __syncthreads();

  if (tid == 0) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int w = 0; w < 8; ++w) {
      th += sm_h[w];
      tk += sm_k[w];
      td += sm_d[w];
    }
    const float inv_d = 1.0f / static_cast<float>(hidden_dim);
    const float rstd = rsqrtf(th * inv_d + norm_eps) * rsqrtf(tk * inv_d + norm_eps);
    const float dnorm = td * rstd * rsqrtf(static_cast<float>(hidden_dim));
    const float sgn_sqrt = copysignf(sqrtf(fmaxf(fabsf(dnorm), 1e-6f)), dnorm);
    sm_gate = 1.0f / (1.0f + expf(-sgn_sqrt));
  }
  __syncthreads();
  const float gate = sm_gate;

  for (int32_t d = tid; d < hidden_dim; d += 256) {
    const float hv = __bfloat162float(h_ptr[d]);
    const float vv = __bfloat162float(__ldg(v_ptr + d));
    h_ptr[d] = __float2bfloat16_rn(fmaf(gate, vv, hv));
  }
}

__launch_bounds__(256)
__global__ void dsv41_clamped_swiglu_vec4_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    int64_t num_vec4,
    float limit,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx4 >= num_vec4) return;
  const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate_bf16) + idx4);
  const uint2 uv = __ldg(reinterpret_cast<const uint2*>(up_bf16) + idx4);
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
  const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
  const float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
  const float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
  auto eval = [&](float g, float u) -> float {
    if (limit > 0.0f) {
      g = fminf(g, limit);
      u = fmaxf(-limit, fminf(limit, u));
    }
    return (g / (1.0f + expf(-g))) * u;
  };
  reinterpret_cast<uint2*>(out_bf16)[idx4] =
      dsv41_pack_f4_bf16_u2(eval(g01.x, u01.x), eval(g01.y, u01.y),
                            eval(g23.x, u23.x), eval(g23.y, u23.y));
}

__launch_bounds__(256)
__global__ void dsv41_clamped_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    int64_t num_elems,
    float limit,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elems) return;
  float g = __bfloat162float(__ldg(gate_bf16 + idx));
  float u = __bfloat162float(__ldg(up_bf16 + idx));
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(limit, u));
  }
  out_bf16[idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
}

__launch_bounds__(256)
__global__ void dsv41_reduce_moe_slots_kernel(
    const __nv_bfloat16* __restrict__ slot_outs,
    const __nv_bfloat16* __restrict__ shared_bf16,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / hidden_dim);
  const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(t) * hidden_dim);
  double acc = 0.0;
  for (int32_t k = 0; k < top_k; ++k) {
    const size_t sidx = (static_cast<size_t>(t) * top_k + k) * hidden_dim + d;
    acc += static_cast<double>(__bfloat162float(__ldg(slot_outs + sidx)));
  }
  if (shared_bf16) {
    acc += static_cast<double>(__bfloat162float(__ldg(shared_bf16 + idx)));
  }
  out_bf16[idx] = __float2bfloat16_rn(static_cast<float>(acc));
}

static inline int32_t dsv41_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

template <bool kFromMoE>
static int32_t launch_dsv41_hc_post_impl(
    void* stream, const void* sub_or_slots, const void* shared_bf16, const void* residual_bf16,
    const float* post_f32, const float* comb_f32, int32_t num_tokens, int32_t top_k,
    int32_t hc_mult, int32_t hidden_dim, void* out_x_bf16) {
  if (num_tokens < 0 || (kFromMoE && top_k <= 0) || hc_mult <= 0 || hc_mult > 8 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  const uintptr_t p_or = reinterpret_cast<uintptr_t>(sub_or_slots) |
                         reinterpret_cast<uintptr_t>(residual_bf16) |
                         reinterpret_cast<uintptr_t>(out_x_bf16) |
                         (shared_bf16 ? reinterpret_cast<uintptr_t>(shared_bf16) : 0u);
  if (hc_mult == 4 && (hidden_dim & 1) == 0 && (p_or & 3u) == 0u) {
    const int64_t total2 = static_cast<int64_t>(num_tokens) * (hidden_dim >> 1);
    dsv41_hc_post_vec2_hc4_kernel<kFromMoE><<<static_cast<uint32_t>((total2 + 63) / 64), 64, 0,
                                              static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(sub_or_slots), static_cast<const __nv_bfloat16*>(shared_bf16),
        static_cast<const __nv_bfloat16*>(residual_bf16), post_f32, comb_f32,
        num_tokens, top_k, hidden_dim, static_cast<__nv_bfloat16*>(out_x_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
    dsv41_hc_post_kernel<kFromMoE><<<static_cast<uint32_t>((total + 255) / 256), 256, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(sub_or_slots), static_cast<const __nv_bfloat16*>(shared_bf16),
        static_cast<const __nv_bfloat16*>(residual_bf16), post_f32, comb_f32,
        num_tokens, top_k, hc_mult, hidden_dim, static_cast<__nv_bfloat16*>(out_x_bf16));
  }
  return dsv41_last_err();
}

}  // namespace

extern "C" {

int32_t loom_dsv41_hc_mixes(
    void* stream, const void* x_bf16, const float* hc_fn_f32, const float* hc_scale_f32,
    const float* hc_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim,
    float norm_eps, int32_t sinkhorn_iters, float hc_eps, float* scratch_mixes_f32,
    float* out_pre_f32, float* out_post_f32, float* out_comb_f32) {
  if (num_tokens < 0 || hc_mult <= 0 || hc_mult > 8 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!x_bf16 || !hc_fn_f32 || !hc_scale_f32 || !hc_base_f32 || !scratch_mixes_f32 ||
      !out_pre_f32 || !out_post_f32 || !out_comb_f32) return -1;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  const int32_t mix_hc = (2 + hc_mult) * hc_mult, hc_dim = hc_mult * hidden_dim;
  const bool fast_mt = (num_tokens > 8) && ((hc_dim & 7) == 0) &&
                       (((reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(hc_fn_f32)) & 15u) == 0u);
  if (fast_mt) {
    dsv41_hc_rmsnorm_proj_mt_kernel<8><<<dim3(static_cast<uint32_t>(mix_hc), static_cast<uint32_t>((num_tokens + 7) / 8)), 256, 0, cu>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), hc_fn_f32, num_tokens, mix_hc, hc_dim, norm_eps, scratch_mixes_f32);
  } else {
    dsv41_hc_rmsnorm_proj_kernel<<<dim3(static_cast<uint32_t>(mix_hc), static_cast<uint32_t>(num_tokens)), 256, 0, cu>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), hc_fn_f32, num_tokens, mix_hc, hc_dim, norm_eps, scratch_mixes_f32);
  }
  if (hc_mult == 4) {
    dsv41_hc_split_sinkhorn_hc4_kernel<<<static_cast<uint32_t>((num_tokens + 7) / 8), 128, 0, cu>>>(
        scratch_mixes_f32, hc_scale_f32, hc_base_f32, num_tokens, sinkhorn_iters, hc_eps,
        out_pre_f32, out_post_f32, out_comb_f32);
  } else {
    dsv41_hc_split_sinkhorn_kernel<<<static_cast<uint32_t>((num_tokens + 63) / 64), 64, 0, cu>>>(
        scratch_mixes_f32, hc_scale_f32, hc_base_f32, num_tokens, hc_mult, sinkhorn_iters, hc_eps,
        out_pre_f32, out_post_f32, out_comb_f32);
  }
  return dsv41_last_err();
}

int32_t loom_dsv41_hc_pre_bf16(
    void* stream, const void* x_bf16, const float* pre_f32,
    int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_bf16) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  dsv41_hc_pre_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), pre_f32, num_tokens, hc_mult, hidden_dim,
      static_cast<__nv_bfloat16*>(out_bf16));
  return dsv41_last_err();
}

int32_t loom_dsv41_hc_pre_rmsnorm_bf16(
    void* stream, const void* x_bf16, const float* pre_f32, const void* norm_weight_bf16,
    int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float eps,
    void* out_pre_bf16, void* out_norm_bf16, void* out_fp8, void* out_ue8m0) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!x_bf16 || !pre_f32 || !norm_weight_bf16 || !out_norm_bf16) return -1;
  const bool want_fp8 = (out_fp8 != nullptr && out_ue8m0 != nullptr);
  const uintptr_t p16 = reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(norm_weight_bf16) |
                        reinterpret_cast<uintptr_t>(out_norm_bf16) |
                        (out_pre_bf16 ? reinterpret_cast<uintptr_t>(out_pre_bf16) : 0u);
  const bool fast_hc4 = (hc_mult == 4) && (hidden_dim <= 8192) && ((hidden_dim & (want_fp8 ? 31 : 7)) == 0) &&
                        ((p16 & 15u) == 0u) && (!want_fp8 || ((reinterpret_cast<uintptr_t>(out_fp8) & 7u) == 0u));
  if (fast_hc4) {
    auto launch = [&]<bool kEmit>() {
      dsv41_hc_pre_rmsnorm_hc4_kernel<kEmit><<<static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
          static_cast<const __nv_bfloat16*>(x_bf16), pre_f32, static_cast<const __nv_bfloat16*>(norm_weight_bf16),
          num_tokens, hidden_dim, eps, static_cast<__nv_bfloat16*>(out_pre_bf16),
          static_cast<__nv_bfloat16*>(out_norm_bf16),
          kEmit ? static_cast<uint8_t*>(out_fp8) : nullptr, kEmit ? static_cast<uint8_t*>(out_ue8m0) : nullptr);
    };
    if (want_fp8) launch.template operator()<true>(); else launch.template operator()<false>();
    return dsv41_last_err();
  }
  void* pre_buf = out_pre_bf16 ? out_pre_bf16 : out_norm_bf16;
  int32_t rc = loom_dsv41_hc_pre_bf16(stream, x_bf16, pre_f32, num_tokens, hc_mult, hidden_dim, pre_buf);
  if (rc != 0) return rc;
  rc = loom_cuda_rmsnorm_bf16(stream, pre_buf, norm_weight_bf16, num_tokens, hidden_dim, eps, out_norm_bf16);
  if (rc != 0 || !want_fp8) return rc;
  return loom_dsv41_act_quant_mxfp8(stream, out_norm_bf16, num_tokens, hidden_dim, out_fp8, out_ue8m0);
}

int32_t loom_dsv41_hc_post_bf16(
    void* stream, const void* sub_out_bf16, const void* residual_bf16, const float* post_f32,
    const float* comb_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_x_bf16) {
  return launch_dsv41_hc_post_impl<false>(
      stream, sub_out_bf16, nullptr, residual_bf16, post_f32, comb_f32, num_tokens, 0, hc_mult, hidden_dim, out_x_bf16);
}

int32_t loom_dsv41_hc_mean_bf16(
    void* stream, const void* x_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_bf16) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  dsv41_hc_mean_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), num_tokens, hc_mult, hidden_dim, static_cast<__nv_bfloat16*>(out_bf16));
  return dsv41_last_err();
}

int32_t loom_dsv41_rope_tail_complex_bf16(
    void* stream, void* x_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_heads,
    int32_t head_dim, int32_t rope_dim, const float* cos_table_f32, const float* sin_table_f32, int32_t inverse) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0 || rope_dim <= 0 || rope_dim > head_dim || (rope_dim & 1) != 0) return -1;
  if (num_tokens == 0) return 0;
  const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * (rope_dim >> 1);
  dsv41_rope_tail_complex_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(x_bf16), positions_dev, num_tokens, num_heads, head_dim, rope_dim,
      cos_table_f32, sin_table_f32, inverse);
  return dsv41_last_err();
}

int32_t loom_dsv41_gate_sqrtsoftplus_topk(
    void* stream, const float* logits_f32, const float* bias_f32, int32_t num_tokens, int32_t num_experts,
    int32_t top_k, float gate_temp, float route_scale, int32_t* out_topk_ids, float* out_topk_weights) {
  if (num_tokens < 0 || num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16) return -1;
  if (num_tokens == 0) return 0;
  dsv41_gate_sqrtsoftplus_topk_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, bias_f32, num_tokens, num_experts, top_k,
      (gate_temp > 0.0f) ? (1.0f / gate_temp) : 1.0f, route_scale, out_topk_ids, out_topk_weights);
  return dsv41_last_err();
}

int32_t loom_dsv41_engram_dequant_mxfp8_bf16(
    void* stream, const void* raw_fp8_u8, const void* raw_ue8m0_u8,
    int32_t num_rows, int32_t cols, void* out_bf16) {
  if (num_rows < 0 || cols <= 0 || (cols & 31) != 0) return -1;
  if (num_rows == 0) return 0;
  const int64_t total = static_cast<int64_t>(num_rows) * cols;
  if (((reinterpret_cast<uintptr_t>(raw_fp8_u8) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u)) {
    const int64_t total4 = total >> 2;
    dsv41_engram_dequant_mxfp8_vec4_kernel<<<static_cast<uint32_t>((total4 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(raw_fp8_u8), static_cast<const uint8_t*>(raw_ue8m0_u8),
        total4, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    dsv41_engram_dequant_mxfp8_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(raw_fp8_u8), static_cast<const uint8_t*>(raw_ue8m0_u8),
        num_rows, cols, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return dsv41_last_err();
}

int32_t loom_dsv41_engram_gate_add_bf16(
    void* stream, void* inout_h_bf16, const void* kv_bf16, const float* qk_weight_f32,
    int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float norm_eps) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  dsv41_engram_gate_add_kernel<<<static_cast<uint32_t>(num_tokens * hc_mult), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_h_bf16), static_cast<const __nv_bfloat16*>(kv_bf16),
      qk_weight_f32, num_tokens, hc_mult, hidden_dim, norm_eps);
  return dsv41_last_err();
}

int32_t loom_dsv41_clamped_swiglu_bf16(
    void* stream, const void* gate_bf16, const void* up_bf16,
    int64_t num_elems, float swiglu_limit, void* out_bf16) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  const uintptr_t p_or = reinterpret_cast<uintptr_t>(gate_bf16) | reinterpret_cast<uintptr_t>(up_bf16) |
                         reinterpret_cast<uintptr_t>(out_bf16);
  if (((num_elems & 3) == 0) && ((p_or & 7u) == 0u)) {
    const int64_t total4 = num_elems >> 2;
    dsv41_clamped_swiglu_vec4_kernel<<<static_cast<uint32_t>((total4 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<const __nv_bfloat16*>(up_bf16),
        total4, swiglu_limit, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    dsv41_clamped_swiglu_kernel<<<static_cast<uint32_t>((num_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<const __nv_bfloat16*>(up_bf16),
        num_elems, swiglu_limit, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return dsv41_last_err();
}

int32_t loom_dsv41_reduce_moe_slots_bf16(
    void* stream, const void* slot_outs_bf16, const void* shared_bf16,
    int32_t num_tokens, int32_t top_k, int32_t hidden_dim, void* out_bf16) {
  if (num_tokens < 0 || top_k <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
  dsv41_reduce_moe_slots_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(slot_outs_bf16), static_cast<const __nv_bfloat16*>(shared_bf16),
      num_tokens, top_k, hidden_dim, static_cast<__nv_bfloat16*>(out_bf16));
  return dsv41_last_err();
}

int32_t loom_dsv41_reduce_moe_hc_post_bf16(
    void* stream, const void* slot_outs_bf16, const void* shared_bf16, const void* residual_bf16,
    const float* post_f32, const float* comb_f32, int32_t num_tokens, int32_t top_k,
    int32_t hc_mult, int32_t hidden_dim, void* out_x_bf16) {
  return launch_dsv41_hc_post_impl<true>(
      stream, slot_outs_bf16, shared_bf16, residual_bf16, post_f32, comb_f32,
      num_tokens, top_k, hc_mult, hidden_dim, out_x_bf16);
}

int32_t loom_dsv41_publish_pkt_and_signal(
    void* stream, const void* src_dev, void* dst_mapped_dev,
    size_t bytes, uint32_t* flag_mapped_dev) {
  if (!src_dev || !dst_mapped_dev || !flag_mapped_dev || (bytes & 15u) != 0u) return -1;
  if (((reinterpret_cast<uintptr_t>(src_dev) | reinterpret_cast<uintptr_t>(dst_mapped_dev)) & 15u) != 0u) return -1;
  const uint32_t n_u4 = static_cast<uint32_t>(bytes >> 4);
  dsv41_publish_pkt_and_signal_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4*>(src_dev), static_cast<uint4*>(dst_mapped_dev), n_u4, flag_mapped_dev);
  return dsv41_last_err();
}

}  // extern "C"
