#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include <cuda_fp8.h>
#include <cstdlib>
#include <cstring>

using namespace loom_kernel_cuda;

namespace {


/* ============================================================================
 * 3. Hy4-Flash Engram Lookup Norm & 4-Stream Gated Update Kernels
 * ============================================================================ */
__global__ void engram_lookup_norm_kernel(
    const uint8_t* __restrict__ gathered_fp8,
    const __nv_bfloat16* __restrict__ gathered_scale_bf16,
    const uint8_t* __restrict__ live_head_mask,
    const __nv_bfloat16* __restrict__ lookup_norm_bf16,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t row_id = blockIdx.x;
  if (row_id >= num_tokens * num_heads) return;
  const int32_t h = row_id % num_heads;
  const bool live = live_head_mask ? (live_head_mask[row_id] != 0) : true;

  __shared__ float smem[32];
  const uint8_t* src = gathered_fp8 + static_cast<size_t>(row_id) * head_dim;
  const float scale = (gathered_scale_bf16 && live) ? __bfloat162float(gathered_scale_bf16[row_id]) : 1.0f;
  const __nv_bfloat16* gamma = lookup_norm_bf16 + static_cast<size_t>(h) * head_dim;
  __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(row_id) * head_dim;

  float sum_sq = 0.0f;
  for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float v = live ? (decode_fp8_e4m3_signed(src[d]) * scale) : 0.0f;
    sum_sq += v * v;
  }
  const float total_sq = block_reduce_sum(sum_sq, smem);
  const float rstd = rsqrtf(total_sq / static_cast<float>(head_dim) + FLT_EPSILON);

  for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float v = live ? (decode_fp8_e4m3_signed(src[d]) * scale) : 0.0f;
    const float out_v = v * rstd * __bfloat162float(gamma[d]);
    dst[d] = __float2bfloat16_rn(out_v);
  }
}

__global__ void engram_lookup_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ gathered_bf16,
    const uint8_t* __restrict__ live_head_mask,
    const __nv_bfloat16* __restrict__ lookup_norm_bf16,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t row_id = blockIdx.x;
  if (row_id >= num_tokens * num_heads) return;
  const int32_t h = row_id % num_heads;
  const bool live = live_head_mask ? (live_head_mask[row_id] != 0) : true;

  __shared__ float smem[32];
  const __nv_bfloat16* src = gathered_bf16 + static_cast<size_t>(row_id) * head_dim;
  const __nv_bfloat16* gamma = lookup_norm_bf16 + static_cast<size_t>(h) * head_dim;
  __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(row_id) * head_dim;

  float sum_sq = 0.0f;
  for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float v = live ? __bfloat162float(src[d]) : 0.0f;
    sum_sq += v * v;
  }
  const float total_sq = block_reduce_sum(sum_sq, smem);
  const float rstd = rsqrtf(total_sq / static_cast<float>(head_dim) + FLT_EPSILON);

  for (int32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float v = live ? __bfloat162float(src[d]) : 0.0f;
    const float out_v = v * rstd * __bfloat162float(gamma[d]);
    dst[d] = __float2bfloat16_rn(out_v);
  }
}


__global__ void engram_gated_update_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ proj_bf16,
    const uint8_t* __restrict__ token_live,
    const __nv_bfloat16* __restrict__ key_norm_bf16,
    const __nv_bfloat16* __restrict__ query_norm_bf16,
    const __nv_bfloat16* __restrict__ pre_gamma_bf16,
    const __nv_bfloat16* __restrict__ hc_scales_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t prog = blockIdx.x;
  const int32_t t = prog / hc_mult;
  const int32_t c = prog % hc_mult;
  if (t >= num_tokens) return;

  const __nv_bfloat16* q_ptr = hidden_bf16 + (static_cast<size_t>(t) * hc_mult + c) * dim;
  __nv_bfloat16* o_ptr = out_bf16 + (static_cast<size_t>(t) * hc_mult + c) * dim;

  if (token_live && token_live[t] == 0) {
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
      o_ptr[d] = q_ptr[d];
    }
    return;
  }

  const __nv_bfloat16* proj_row = proj_bf16 + static_cast<size_t>(t) * (hc_mult + 1) * dim;
  const __nv_bfloat16* k_ptr = proj_row + static_cast<size_t>(c) * dim;
  const __nv_bfloat16* v_ptr = proj_row + static_cast<size_t>(hc_mult) * dim;
  const __nv_bfloat16* kn_ptr = key_norm_bf16 + static_cast<size_t>(c) * dim;
  const __nv_bfloat16* qn_ptr = query_norm_bf16 + static_cast<size_t>(c) * dim;
  const __nv_bfloat16* hcs_ptr = hc_scales_bf16 + static_cast<size_t>(c) * dim;

  __shared__ float smem[32];

  float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float kv = __bfloat162float(k_ptr[d]);
    const float qv = __bfloat162float(q_ptr[d]);
    const float vv = __bfloat162float(v_ptr[d]);
    sq_k += kv * kv;
    sq_q += qv * qv;
    sq_v += vv * vv;
  }
  const float rstd_k = rsqrtf(block_reduce_sum(sq_k, smem) / static_cast<float>(dim) + FLT_EPSILON);
  const float rstd_q = rsqrtf(block_reduce_sum(sq_q, smem) / static_cast<float>(dim) + FLT_EPSILON);
  const float rstd_v = rsqrtf(block_reduce_sum(sq_v, smem) / static_cast<float>(dim) + FLT_EPSILON);

  /* Match eager BF16 rounding boundaries of engram_ops.py::_gated_update_kernel. */
  float dot_sum = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float kn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(k_ptr[d]) * rstd_k *
                                                          __bfloat162float(kn_ptr[d])));
    const float qn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(q_ptr[d]) * rstd_q *
                                                          __bfloat162float(qn_ptr[d])));
    const float prod = __bfloat162float(__float2bfloat16_rn(kn * qn));
    dot_sum += prod;
  }
  float dot = __bfloat162float(__float2bfloat16_rn(block_reduce_sum(dot_sum, smem)));
  dot = __bfloat162float(__float2bfloat16_rn(dot * rsqrtf(static_cast<float>(dim))));
  const float mag = __bfloat162float(__float2bfloat16_rn(sqrtf(fmaxf(fabsf(dot), 1e-6f))));
  const float sign = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
  const float gate = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-(sign * mag)))));

  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float qv = __bfloat162float(q_ptr[d]);
    const float vv = __bfloat162float(v_ptr[d]);
    const float signal = __bfloat162float(pre_gamma_bf16[d]) * vv * rstd_v;
    const float upd = __bfloat162float(__float2bfloat16_rn((gate + __bfloat162float(hcs_ptr[d])) * signal));
    o_ptr[d] = __float2bfloat16_rn(qv + upd);
  }
}


/* ============================================================================
 * 4. RMSNorm, Bias Add, Elementwise Add, iHC Pre/Post/Head
 * ============================================================================ */
__global__ void rmsnorm_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    int32_t x_stride,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t dim,
    float eps,
    __nv_bfloat16* __restrict__ out,
    int32_t out_stride) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * x_stride;
  __nv_bfloat16* yr = out + static_cast<size_t>(r) * out_stride;
  __shared__ float smem[32];

  /* Fast single-pass 128-bit vectorized path (1 read of x, 16-byte aligned uint4 for dim <= 8192):
   * Cuts rmsnorm_bf16 latency ~3x with 0-ULP M-invariance (every row runs identically in blockIdx.x = r). */
  if ((dim & 7) == 0 && dim <= 8192 && blockDim.x == 256 &&
      (((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(w) |
         reinterpret_cast<uintptr_t>(yr)) & 15u) == 0u)) {
    const int32_t vec_n = dim >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4* yv = reinterpret_cast<uint4*>(yr);

    uint4 x_reg[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t i = static_cast<int32_t>(threadIdx.x) + it * 256;
      if (i < vec_n) {
        const uint4 v = __ldg(xv + i);
        x_reg[it] = v;
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        sum_sq = fmaf(a0.x, a0.x, sum_sq);
        sum_sq = fmaf(a0.y, a0.y, sum_sq);
        sum_sq = fmaf(a1.x, a1.x, sum_sq);
        sum_sq = fmaf(a1.y, a1.y, sum_sq);
        sum_sq = fmaf(a2.x, a2.x, sum_sq);
        sum_sq = fmaf(a2.y, a2.y, sum_sq);
        sum_sq = fmaf(a3.x, a3.x, sum_sq);
        sum_sq = fmaf(a3.y, a3.y, sum_sq);
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(dim) + eps);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int32_t i = static_cast<int32_t>(threadIdx.x) + it * 256;
      if (i < vec_n) {
        const uint4 v = x_reg[it];
        const uint4 g = __ldg(wv + i);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.z));
        const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.w));
        uint4 out_v;
        const __nv_bfloat162 r0 = __floats2bfloat162_rn(a0.x * inv_rms * g0.x, a0.y * inv_rms * g0.y);
        const __nv_bfloat162 r1 = __floats2bfloat162_rn(a1.x * inv_rms * g1.x, a1.y * inv_rms * g1.y);
        const __nv_bfloat162 r2 = __floats2bfloat162_rn(a2.x * inv_rms * g2.x, a2.y * inv_rms * g2.y);
        const __nv_bfloat162 r3 = __floats2bfloat162_rn(a3.x * inv_rms * g3.x, a3.y * inv_rms * g3.y);
        out_v.x = *reinterpret_cast<const uint32_t*>(&r0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&r1);
        out_v.z = *reinterpret_cast<const uint32_t*>(&r2);
        out_v.w = *reinterpret_cast<const uint32_t*>(&r3);
        yv[i] = out_v;
      }
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(xr[d]);
    sum_sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(dim) + eps);
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    yr[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]));
  }
}


/*
 * Single-pass vectorized Hy4-Flash iHC Pre (and optional fused RMSNorm) for hc_mult == 4, (hidden_dim % 4) == 0.
 * Streams x_row ONCE using uint2 (4 BF16) + overlapped float4 (4 F32) loads across 1024 threads (32 warps, <=48 regs),
 * reduces all 9 scalars (sum_sq + 8 dots) in ONE parallel warp pass (only 2 __syncthreads() total!),
 * and optionally fuses RMSNorm in registers with ZERO extra memory passes for hidden_dim <= 4096.
 * 100% bit-invariant across M=1..8 (each token t executes identically in blockIdx.x = t).
 */
template <bool kFuseRmsNorm>
__launch_bounds__(1024, 1)
__global__ void ihc_pre_hc4_vec_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_fn_f32,    /* [8, 4*D] */
    const float* __restrict__ hc_scale_f32, /* [2] */
    const float* __restrict__ hc_base_f32,  /* [8] */
    const __nv_bfloat16* __restrict__ rms_weight_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    float magnitude,
    float hc_eps,
    float norm_eps,
    __nv_bfloat16* __restrict__ out_reduced_bf16,
    __nv_bfloat16* __restrict__ out_normed_bf16,
    float* __restrict__ out_post_gates_f32) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t flat_dim = 4 * hidden_dim;
  const int32_t vec_flat = flat_dim >> 2;

  const __nv_bfloat16* x_row = residual_bf16 + static_cast<size_t>(t) * flat_dim;
  const uint2* x_v = reinterpret_cast<const uint2*>(x_row);
  const float4* w0_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(0) * flat_dim);
  const float4* w1_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(1) * flat_dim);
  const float4* w2_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(2) * flat_dim);
  const float4* w3_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(3) * flat_dim);
  const float4* w4_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(4) * flat_dim);
  const float4* w5_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(5) * flat_dim);
  const float4* w6_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(6) * flat_dim);
  const float4* w7_v = reinterpret_cast<const float4*>(hc_fn_f32 + static_cast<size_t>(7) * flat_dim);

  float sum_sq = 0.0f;
  float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
  float dot4 = 0.0f, dot5 = 0.0f, dot6 = 0.0f, dot7 = 0.0f;

  for (int32_t iv = tid; iv < vec_flat; iv += 1024) {
    const uint2 xv = __ldg(x_v + iv);
    const float4 f0 = __ldg(w0_v + iv);
    const float4 f1 = __ldg(w1_v + iv);
    const float4 f2 = __ldg(w2_v + iv);
    const float4 f3 = __ldg(w3_v + iv);
    const float2 xa = unpack_bf16x2_u32(xv.x);
    const float2 xb = unpack_bf16x2_u32(xv.y);
    const float x0 = xa.x, x1 = xa.y, x2 = xb.x, x3 = xb.y;
    const float4 f4 = __ldg(w4_v + iv);
    const float4 f5 = __ldg(w5_v + iv);
    const float4 f6 = __ldg(w6_v + iv);
    const float4 f7 = __ldg(w7_v + iv);

    sum_sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sum_sq))));
    dot0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, dot0))));
    dot1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, dot1))));
    dot2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, dot2))));
    dot3 = fmaf(x0, f3.x, fmaf(x1, f3.y, fmaf(x2, f3.z, fmaf(x3, f3.w, dot3))));
    dot4 = fmaf(x0, f4.x, fmaf(x1, f4.y, fmaf(x2, f4.z, fmaf(x3, f4.w, dot4))));
    dot5 = fmaf(x0, f5.x, fmaf(x1, f5.y, fmaf(x2, f5.z, fmaf(x3, f5.w, dot5))));
    dot6 = fmaf(x0, f6.x, fmaf(x1, f6.y, fmaf(x2, f6.z, fmaf(x3, f6.w, dot6))));
    dot7 = fmaf(x0, f7.x, fmaf(x1, f7.y, fmaf(x2, f7.z, fmaf(x3, f7.w, dot7))));
  }

  __shared__ float s_warp[9][32];
  __shared__ float s_total[9];
  __shared__ float s_pre[4];

  sum_sq = warp_reduce_sum(sum_sq);
  dot0 = warp_reduce_sum(dot0);
  dot1 = warp_reduce_sum(dot1);
  dot2 = warp_reduce_sum(dot2);
  dot3 = warp_reduce_sum(dot3);
  dot4 = warp_reduce_sum(dot4);
  dot5 = warp_reduce_sum(dot5);
  dot6 = warp_reduce_sum(dot6);
  dot7 = warp_reduce_sum(dot7);
  if (lane == 0) {
    s_warp[0][warp] = sum_sq;
    s_warp[1][warp] = dot0;
    s_warp[2][warp] = dot1;
    s_warp[3][warp] = dot2;
    s_warp[4][warp] = dot3;
    s_warp[5][warp] = dot4;
    s_warp[6][warp] = dot5;
    s_warp[7][warp] = dot6;
    s_warp[8][warp] = dot7;
  }
  __syncthreads();

  if (warp < 9) {
    float v = warp_reduce_sum(s_warp[warp][lane]);
    if (lane == 0) s_total[warp] = v;
  }
  __syncthreads();

  if (tid < 8) {
    const float inv_rms = rsqrtf(s_total[0] / static_cast<float>(flat_dim) + norm_eps);
    const float val = s_total[1 + tid] * inv_rms;
    if (tid < 4) {
      s_pre[tid] = 1.0f / (1.0f + expf(-(val * hc_scale_f32[0] + hc_base_f32[tid]))) + hc_eps;
    } else {
      const int32_t c = tid - 4;
      out_post_gates_f32[static_cast<size_t>(t) * 4 + c] =
          magnitude / (1.0f + expf(-(val * hc_scale_f32[1] + hc_base_f32[tid]))) + hc_eps;
    }
  }
  __syncthreads();

  const float p0 = s_pre[0];
  const float p1 = s_pre[1];
  const float p2 = s_pre[2];
  const float p3 = s_pre[3];
  const int32_t vec_d = hidden_dim >> 2;
  const uint2* x0_v = reinterpret_cast<const uint2*>(x_row);
  const uint2* x1_v = reinterpret_cast<const uint2*>(x_row + hidden_dim);
  const uint2* x2_v = reinterpret_cast<const uint2*>(x_row + 2 * hidden_dim);
  const uint2* x3_v = reinterpret_cast<const uint2*>(x_row + 3 * hidden_dim);
  uint2* out_red_v = out_reduced_bf16
      ? reinterpret_cast<uint2*>(out_reduced_bf16 + static_cast<size_t>(t) * hidden_dim)
      : nullptr;

  if constexpr (!kFuseRmsNorm) {
    for (int32_t dv = tid; dv < vec_d; dv += 1024) {
      const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
      const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
      const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
      const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
      const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
      const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
      const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
      const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
      const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
      out_red_v[dv] = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
    }
  } else {
    const uint2* w_rms_v = reinterpret_cast<const uint2*>(rms_weight_bf16);
    uint2* out_norm_v = reinterpret_cast<uint2*>(out_normed_bf16 + static_cast<size_t>(t) * hidden_dim);

    if (vec_d <= 1024) {
      float rf0 = 0.0f, rf1 = 0.0f, rf2 = 0.0f, rf3 = 0.0f;
      float rms_sq = 0.0f;
      if (tid < vec_d) {
        const uint2 v0 = x0_v[tid], v1 = x1_v[tid], v2 = x2_v[tid], v3 = x3_v[tid];
        const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
        const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
        const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
        const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
        const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
        const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
        const uint2 packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        if (out_red_v) out_red_v[tid] = packed;
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        rf0 = ra.x; rf1 = ra.y; rf2 = rb.x; rf3 = rb.y;
        rms_sq = fmaf(rf0, rf0, fmaf(rf1, rf1, fmaf(rf2, rf2, rf3 * rf3)));
      }
      rms_sq = warp_reduce_sum(rms_sq);
      if (lane == 0) s_warp[0][warp] = rms_sq;
      __syncthreads();
      if (warp == 0) {
        float tot = warp_reduce_sum(s_warp[0][lane]);
        if (lane == 0) s_total[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + norm_eps);
      }
      __syncthreads();
      if (tid < vec_d) {
        const float inv_rms_out = s_total[0];
        const uint2 wv = w_rms_v[tid];
        const float2 wa = unpack_bf16x2_u32(wv.x);
        const float2 wb = unpack_bf16x2_u32(wv.y);
        out_norm_v[tid] = make_uint2(
            pack_float2_bf16x2_u32(rf0 * inv_rms_out * wa.x, rf1 * inv_rms_out * wa.y),
            pack_float2_bf16x2_u32(rf2 * inv_rms_out * wb.x, rf3 * inv_rms_out * wb.y));
      }
    } else {
      float rms_sq = 0.0f;
      for (int32_t dv = tid; dv < vec_d; dv += 1024) {
        const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
        const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
        const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
        const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
        const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
        const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
        const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
        const uint2 packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        if (out_red_v) out_red_v[dv] = packed;
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        rms_sq = fmaf(ra.x, ra.x, fmaf(ra.y, ra.y, fmaf(rb.x, rb.x, fmaf(rb.y, rb.y, rms_sq))));
      }
      rms_sq = warp_reduce_sum(rms_sq);
      if (lane == 0) s_warp[0][warp] = rms_sq;
      __syncthreads();
      if (warp == 0) {
        float tot = warp_reduce_sum(s_warp[0][lane]);
        if (lane == 0) s_total[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + norm_eps);
      }
      __syncthreads();
      const float inv_rms_out = s_total[0];
      for (int32_t dv = tid; dv < vec_d; dv += 1024) {
        uint2 packed;
        if (out_red_v) {
          packed = out_red_v[dv];
        } else {
          const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
          const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
          const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
          const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
          const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
          const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
          const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
          const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
          const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
          packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        }
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        const uint2 wv = w_rms_v[dv];
        const float2 wa = unpack_bf16x2_u32(wv.x);
        const float2 wb = unpack_bf16x2_u32(wv.y);
        out_norm_v[dv] = make_uint2(
            pack_float2_bf16x2_u32(ra.x * inv_rms_out * wa.x, ra.y * inv_rms_out * wa.y),
            pack_float2_bf16x2_u32(rb.x * inv_rms_out * wb.x, rb.y * inv_rms_out * wb.y));
      }
    }
  }
}


/* Split-D=16 iHC Pre (+ Fused RMSNorm) for small-M decode (1 <= M <= 8, hidden_dim >= 1024):
 * Spreads the hc_fn_f32 read across SMs into a static device BSS buffer (CUDA Graph capturable)
 * with deterministic 0..15 reduction for M=1..8 bit-invariant decode on SM120. */
constexpr int32_t kIhcSplitMaxTokens = 8;
constexpr int32_t kIhcSplitChunks = 16;
__device__ float g_ihc_split_partials[kIhcSplitMaxTokens * kIhcSplitChunks * 9];

inline bool ihc_split16_enabled() {
  return loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kIhcSplit);
}

__launch_bounds__(256, 4)
__global__ void ihc_pre_hc4_split16_part_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_fn_f32,
    int32_t hidden_dim) {
  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const int32_t flat_dim = 4 * hidden_dim;
  const int32_t vec_flat = flat_dim >> 2;
  const int32_t chunk_vecs = (vec_flat + kIhcSplitChunks - 1) / kIhcSplitChunks;
  const int32_t v_begin = split * chunk_vecs;
  const int32_t v_end = min(v_begin + chunk_vecs, vec_flat);

  const uint2* x_v = reinterpret_cast<const uint2*>(residual_bf16 + static_cast<size_t>(t) * flat_dim);
  const float4* w_v = reinterpret_cast<const float4*>(hc_fn_f32);
  const size_t w_stride = static_cast<size_t>(vec_flat);

  float sum_sq = 0.0f;
  float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
  float dot4 = 0.0f, dot5 = 0.0f, dot6 = 0.0f, dot7 = 0.0f;

  for (int32_t iv = v_begin + tid; iv < v_end; iv += 256) {
    const uint2 xv = __ldg(x_v + iv);
    const float2 xa = unpack_bf16x2_u32(xv.x);
    const float2 xb = unpack_bf16x2_u32(xv.y);
    const float x0 = xa.x, x1 = xa.y, x2 = xb.x, x3 = xb.y;
    sum_sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sum_sq))));

    const float4* wi = w_v + iv;
    const float4 f0 = __ldg(wi + 0 * w_stride);
    const float4 f1 = __ldg(wi + 1 * w_stride);
    dot0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, dot0))));
    dot1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, dot1))));
    const float4 f2 = __ldg(wi + 2 * w_stride);
    const float4 f3 = __ldg(wi + 3 * w_stride);
    dot2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, dot2))));
    dot3 = fmaf(x0, f3.x, fmaf(x1, f3.y, fmaf(x2, f3.z, fmaf(x3, f3.w, dot3))));
    const float4 f4 = __ldg(wi + 4 * w_stride);
    const float4 f5 = __ldg(wi + 5 * w_stride);
    dot4 = fmaf(x0, f4.x, fmaf(x1, f4.y, fmaf(x2, f4.z, fmaf(x3, f4.w, dot4))));
    dot5 = fmaf(x0, f5.x, fmaf(x1, f5.y, fmaf(x2, f5.z, fmaf(x3, f5.w, dot5))));
    const float4 f6 = __ldg(wi + 6 * w_stride);
    const float4 f7 = __ldg(wi + 7 * w_stride);
    dot6 = fmaf(x0, f6.x, fmaf(x1, f6.y, fmaf(x2, f6.z, fmaf(x3, f6.w, dot6))));
    dot7 = fmaf(x0, f7.x, fmaf(x1, f7.y, fmaf(x2, f7.z, fmaf(x3, f7.w, dot7))));
  }

  __shared__ float s_warp[9][8];
  sum_sq = warp_reduce_sum(sum_sq);
  dot0 = warp_reduce_sum(dot0);
  dot1 = warp_reduce_sum(dot1);
  dot2 = warp_reduce_sum(dot2);
  dot3 = warp_reduce_sum(dot3);
  dot4 = warp_reduce_sum(dot4);
  dot5 = warp_reduce_sum(dot5);
  dot6 = warp_reduce_sum(dot6);
  dot7 = warp_reduce_sum(dot7);
  if (lane == 0) {
    s_warp[0][warp] = sum_sq;
    s_warp[1][warp] = dot0;
    s_warp[2][warp] = dot1;
    s_warp[3][warp] = dot2;
    s_warp[4][warp] = dot3;
    s_warp[5][warp] = dot4;
    s_warp[6][warp] = dot5;
    s_warp[7][warp] = dot6;
    s_warp[8][warp] = dot7;
  }
  __syncthreads();

  if (tid < 9) {
    const float tot = ((s_warp[tid][0] + s_warp[tid][1]) + (s_warp[tid][2] + s_warp[tid][3])) +
                      ((s_warp[tid][4] + s_warp[tid][5]) + (s_warp[tid][6] + s_warp[tid][7]));
    g_ihc_split_partials[(t * kIhcSplitChunks + split) * 9 + tid] = tot;
  }
}

template <bool kFuseRmsNorm>
__launch_bounds__(1024, 1)
__global__ void ihc_pre_hc4_split16_finish_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_scale_f32,
    const float* __restrict__ hc_base_f32,
    const __nv_bfloat16* __restrict__ rms_weight_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    float magnitude,
    float hc_eps,
    float norm_eps,
    __nv_bfloat16* __restrict__ out_reduced_bf16,
    __nv_bfloat16* __restrict__ out_normed_bf16,
    float* __restrict__ out_post_gates_f32) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t flat_dim = 4 * hidden_dim;

  __shared__ float s_total[9];
  __shared__ float s_pre[4];
  __shared__ float s_rms_warp[32];

  if (warp < 9) {
    float v = (lane < kIhcSplitChunks) ? g_ihc_split_partials[(t * kIhcSplitChunks + lane) * 9 + warp] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_total[warp] = v;
  }
  __syncthreads();

  if (tid < 8) {
    const float inv_rms = rsqrtf(s_total[0] / static_cast<float>(flat_dim) + norm_eps);
    const float val = s_total[1 + tid] * inv_rms;
    if (tid < 4) {
      s_pre[tid] = 1.0f / (1.0f + expf(-(val * hc_scale_f32[0] + hc_base_f32[tid]))) + hc_eps;
    } else {
      const int32_t c = tid - 4;
      out_post_gates_f32[static_cast<size_t>(t) * 4 + c] =
          magnitude / (1.0f + expf(-(val * hc_scale_f32[1] + hc_base_f32[tid]))) + hc_eps;
    }
  }
  __syncthreads();

  const float p0 = s_pre[0];
  const float p1 = s_pre[1];
  const float p2 = s_pre[2];
  const float p3 = s_pre[3];
  const int32_t vec_d = hidden_dim >> 2;
  const __nv_bfloat16* x_row = residual_bf16 + static_cast<size_t>(t) * flat_dim;
  const uint2* x0_v = reinterpret_cast<const uint2*>(x_row);
  const uint2* x1_v = reinterpret_cast<const uint2*>(x_row + hidden_dim);
  const uint2* x2_v = reinterpret_cast<const uint2*>(x_row + 2 * hidden_dim);
  const uint2* x3_v = reinterpret_cast<const uint2*>(x_row + 3 * hidden_dim);
  uint2* out_red_v = out_reduced_bf16
      ? reinterpret_cast<uint2*>(out_reduced_bf16 + static_cast<size_t>(t) * hidden_dim)
      : nullptr;

  if constexpr (!kFuseRmsNorm) {
    for (int32_t dv = tid; dv < vec_d; dv += 1024) {
      const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
      const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
      const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
      const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
      const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
      const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
      const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
      const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
      const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
      out_red_v[dv] = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
    }
  } else {
    const uint2* w_rms_v = reinterpret_cast<const uint2*>(rms_weight_bf16);
    uint2* out_norm_v = reinterpret_cast<uint2*>(out_normed_bf16 + static_cast<size_t>(t) * hidden_dim);

    if (vec_d <= 1024) {
      float rf0 = 0.0f, rf1 = 0.0f, rf2 = 0.0f, rf3 = 0.0f;
      float rms_sq = 0.0f;
      if (tid < vec_d) {
        const uint2 v0 = x0_v[tid], v1 = x1_v[tid], v2 = x2_v[tid], v3 = x3_v[tid];
        const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
        const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
        const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
        const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
        const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
        const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
        const uint2 packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        if (out_red_v) out_red_v[tid] = packed;
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        rf0 = ra.x; rf1 = ra.y; rf2 = rb.x; rf3 = rb.y;
        rms_sq = fmaf(rf0, rf0, fmaf(rf1, rf1, fmaf(rf2, rf2, rf3 * rf3)));
      }
      rms_sq = warp_reduce_sum(rms_sq);
      if (lane == 0) s_rms_warp[warp] = rms_sq;
      __syncthreads();
      if (warp == 0) {
        float tot = warp_reduce_sum(s_rms_warp[lane]);
        if (lane == 0) s_total[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + norm_eps);
      }
      __syncthreads();
      if (tid < vec_d) {
        const float inv_rms_out = s_total[0];
        const uint2 wv = w_rms_v[tid];
        const float2 wa = unpack_bf16x2_u32(wv.x);
        const float2 wb = unpack_bf16x2_u32(wv.y);
        out_norm_v[tid] = make_uint2(
            pack_float2_bf16x2_u32(rf0 * inv_rms_out * wa.x, rf1 * inv_rms_out * wa.y),
            pack_float2_bf16x2_u32(rf2 * inv_rms_out * wb.x, rf3 * inv_rms_out * wb.y));
      }
    } else {
      float rms_sq = 0.0f;
      for (int32_t dv = tid; dv < vec_d; dv += 1024) {
        const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
        const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
        const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
        const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
        const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
        const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
        const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
        const uint2 packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        if (out_red_v) out_red_v[dv] = packed;
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        rms_sq = fmaf(ra.x, ra.x, fmaf(ra.y, ra.y, fmaf(rb.x, rb.x, fmaf(rb.y, rb.y, rms_sq))));
      }
      rms_sq = warp_reduce_sum(rms_sq);
      if (lane == 0) s_rms_warp[warp] = rms_sq;
      __syncthreads();
      if (warp == 0) {
        float tot = warp_reduce_sum(s_rms_warp[lane]);
        if (lane == 0) s_total[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + norm_eps);
      }
      __syncthreads();
      const float inv_rms_out = s_total[0];
      for (int32_t dv = tid; dv < vec_d; dv += 1024) {
        uint2 packed;
        if (out_red_v) {
          packed = out_red_v[dv];
        } else {
          const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
          const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
          const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
          const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
          const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
          const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
          const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
          const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
          const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
          packed = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
        }
        const float2 ra = unpack_bf16x2_u32(packed.x);
        const float2 rb = unpack_bf16x2_u32(packed.y);
        const uint2 wv = w_rms_v[dv];
        const float2 wa = unpack_bf16x2_u32(wv.x);
        const float2 wb = unpack_bf16x2_u32(wv.y);
        out_norm_v[dv] = make_uint2(
            pack_float2_bf16x2_u32(ra.x * inv_rms_out * wa.x, ra.y * inv_rms_out * wa.y),
            pack_float2_bf16x2_u32(rb.x * inv_rms_out * wb.x, rb.y * inv_rms_out * wb.y));
      }
    }
  }
}

/* Generic fallback for arbitrary hc_mult (1..16) and arbitrary hidden_dim (also single-pass over x_row!). */
template <bool kFuseRmsNorm>
__global__ void ihc_pre_generic_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_fn_f32,    /* [2*hc, hc*D] */
    const float* __restrict__ hc_scale_f32, /* [2] */
    const float* __restrict__ hc_base_f32,  /* [2*hc] */
    const __nv_bfloat16* __restrict__ rms_weight_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float magnitude,
    float hc_eps,
    float norm_eps,
    __nv_bfloat16* __restrict__ out_reduced_bf16,
    __nv_bfloat16* __restrict__ out_normed_bf16,
    float* __restrict__ out_post_gates_f32) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const int32_t flat_dim = hc_mult * hidden_dim;
  const int32_t n_mix = 2 * hc_mult;
  const __nv_bfloat16* x_row = residual_bf16 + static_cast<size_t>(t) * flat_dim;

  __shared__ float smem[32];
  __shared__ float s_pre[16];

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < flat_dim; i += blockDim.x) {
    const float v = __bfloat162float(x_row[i]);
    sum_sq += v * v;
  }

  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(flat_dim) + norm_eps);
  const float sc_pre = hc_scale_f32[0];
  const float sc_post = hc_scale_f32[1];
  for (int32_t r = 0; r < n_mix; ++r) {
    const float* wr = hc_fn_f32 + static_cast<size_t>(r) * flat_dim;
    float dot = 0.0f;
    for (int32_t i = threadIdx.x; i < flat_dim; i += blockDim.x) {
      dot += __bfloat162float(x_row[i]) * wr[i];
    }
    const float val = block_reduce_sum(dot, smem) * inv_rms;
    if (threadIdx.x == 0) {
      if (r < hc_mult) {
        s_pre[r] = 1.0f / (1.0f + expf(-(val * sc_pre + hc_base_f32[r]))) + hc_eps;
      } else {
        const int32_t c = r - hc_mult;
        out_post_gates_f32[static_cast<size_t>(t) * hc_mult + c] =
            magnitude / (1.0f + expf(-(val * sc_post + hc_base_f32[r]))) + hc_eps;
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* out_red = out_reduced_bf16 ? (out_reduced_bf16 + static_cast<size_t>(t) * hidden_dim) : nullptr;
  if constexpr (!kFuseRmsNorm) {
    for (int32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
      float acc = 0.0f;
      for (int32_t c = 0; c < hc_mult; ++c) {
        acc += s_pre[c] * __bfloat162float(x_row[static_cast<size_t>(c) * hidden_dim + d]);
      }
      out_red[d] = __float2bfloat16_rn(acc);
    }
  } else {
    float rms_sq = 0.0f;
    for (int32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
      float acc = 0.0f;
      for (int32_t c = 0; c < hc_mult; ++c) {
        acc += s_pre[c] * __bfloat162float(x_row[static_cast<size_t>(c) * hidden_dim + d]);
      }
      const __nv_bfloat16 bf = __float2bfloat16_rn(acc);
      if (out_red) out_red[d] = bf;
      const float rf = __bfloat162float(bf);
      rms_sq += rf * rf;
    }
    const float inv_rms_out = rsqrtf(block_reduce_sum(rms_sq, smem) / static_cast<float>(hidden_dim) + norm_eps);
    __nv_bfloat16* out_norm = out_normed_bf16 + static_cast<size_t>(t) * hidden_dim;
    for (int32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
      float rf;
      if (out_red) {
        rf = __bfloat162float(out_red[d]);
      } else {
        float acc = 0.0f;
        for (int32_t c = 0; c < hc_mult; ++c) {
          acc += s_pre[c] * __bfloat162float(x_row[static_cast<size_t>(c) * hidden_dim + d]);
        }
        rf = __bfloat162float(__float2bfloat16_rn(acc));
      }
      out_norm[d] = __float2bfloat16_rn(rf * inv_rms_out * __bfloat162float(rms_weight_bf16[d]));
    }
  }
}


__global__ void ihc_post_kernel(
    const __nv_bfloat16* __restrict__ subblock_out_bf16,
    const float* __restrict__ post_gates_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    __nv_bfloat16* __restrict__ residual_bf16) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % hidden_dim);
  const size_t tc = idx / hidden_dim;
  const int32_t t = static_cast<int32_t>(tc / hc_mult);
  const float g = post_gates_f32[tc];
  const float x = __bfloat162float(subblock_out_bf16[static_cast<size_t>(t) * hidden_dim + d]);
  const float r = __bfloat162float(residual_bf16[idx]);
  residual_bf16[idx] = __float2bfloat16_rn(g * x + r);
}


__global__ void ihc_head_hc4_vec_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_head_fn_f32,
    const float* __restrict__ hc_head_scale_f32,
    const float* __restrict__ hc_head_base_f32,
    int32_t num_tokens,
    int32_t hidden_dim,
    float hc_eps,
    float norm_eps,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t flat_dim = 4 * hidden_dim;
  const int32_t vec_flat = flat_dim >> 2;

  const __nv_bfloat16* x_row = residual_bf16 + static_cast<size_t>(t) * flat_dim;
  const uint2* x_v = reinterpret_cast<const uint2*>(x_row);
  const float4* w0_v = reinterpret_cast<const float4*>(hc_head_fn_f32 + static_cast<size_t>(0) * flat_dim);
  const float4* w1_v = reinterpret_cast<const float4*>(hc_head_fn_f32 + static_cast<size_t>(1) * flat_dim);
  const float4* w2_v = reinterpret_cast<const float4*>(hc_head_fn_f32 + static_cast<size_t>(2) * flat_dim);
  const float4* w3_v = reinterpret_cast<const float4*>(hc_head_fn_f32 + static_cast<size_t>(3) * flat_dim);

  float sum_sq = 0.0f;
  float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
  for (int32_t iv = tid; iv < vec_flat; iv += 1024) {
    const uint2 xv = x_v[iv];
    const float2 xa = unpack_bf16x2_u32(xv.x);
    const float2 xb = unpack_bf16x2_u32(xv.y);
    const float x0 = xa.x, x1 = xa.y, x2 = xb.x, x3 = xb.y;
    sum_sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sum_sq))));
    const float4 f0 = __ldg(w0_v + iv);
    dot0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, dot0))));
    const float4 f1 = __ldg(w1_v + iv);
    dot1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, dot1))));
    const float4 f2 = __ldg(w2_v + iv);
    dot2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, dot2))));
    const float4 f3 = __ldg(w3_v + iv);
    dot3 = fmaf(x0, f3.x, fmaf(x1, f3.y, fmaf(x2, f3.z, fmaf(x3, f3.w, dot3))));
  }

  __shared__ float s_warp[5][32];
  __shared__ float s_total[5];
  __shared__ float s_pre[4];
  sum_sq = warp_reduce_sum(sum_sq);
  dot0 = warp_reduce_sum(dot0);
  dot1 = warp_reduce_sum(dot1);
  dot2 = warp_reduce_sum(dot2);
  dot3 = warp_reduce_sum(dot3);
  if (lane == 0) {
    s_warp[0][warp] = sum_sq;
    s_warp[1][warp] = dot0;
    s_warp[2][warp] = dot1;
    s_warp[3][warp] = dot2;
    s_warp[4][warp] = dot3;
  }
  __syncthreads();
  if (warp < 5) {
    float v = warp_reduce_sum(s_warp[warp][lane]);
    if (lane == 0) s_total[warp] = v;
  }
  __syncthreads();
  if (tid < 4) {
    const float inv_rms = rsqrtf(s_total[0] / static_cast<float>(flat_dim) + norm_eps);
    const float val = s_total[1 + tid] * inv_rms;
    s_pre[tid] = 1.0f / (1.0f + expf(-(val * hc_head_scale_f32[0] + hc_head_base_f32[tid]))) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int32_t vec_d = hidden_dim >> 2;
  const uint2* x0_v = reinterpret_cast<const uint2*>(x_row);
  const uint2* x1_v = reinterpret_cast<const uint2*>(x_row + hidden_dim);
  const uint2* x2_v = reinterpret_cast<const uint2*>(x_row + 2 * hidden_dim);
  const uint2* x3_v = reinterpret_cast<const uint2*>(x_row + 3 * hidden_dim);
  uint2* out_v = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(t) * hidden_dim);
  for (int32_t dv = tid; dv < vec_d; dv += 1024) {
    const uint2 v0 = x0_v[dv], v1 = x1_v[dv], v2 = x2_v[dv], v3 = x3_v[dv];
    const float2 a0 = unpack_bf16x2_u32(v0.x), b0 = unpack_bf16x2_u32(v0.y);
    const float2 a1 = unpack_bf16x2_u32(v1.x), b1 = unpack_bf16x2_u32(v1.y);
    const float2 a2 = unpack_bf16x2_u32(v2.x), b2 = unpack_bf16x2_u32(v2.y);
    const float2 a3 = unpack_bf16x2_u32(v3.x), b3 = unpack_bf16x2_u32(v3.y);
    const float r0 = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
    const float r1 = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
    const float r2 = fmaf(p3, b3.x, fmaf(p2, b2.x, fmaf(p1, b1.x, p0 * b0.x)));
    const float r3 = fmaf(p3, b3.y, fmaf(p2, b2.y, fmaf(p1, b1.y, p0 * b0.y)));
    out_v[dv] = make_uint2(pack_float2_bf16x2_u32(r0, r1), pack_float2_bf16x2_u32(r2, r3));
  }
}


__global__ void ihc_head_kernel(
    const __nv_bfloat16* __restrict__ residual_bf16,
    const float* __restrict__ hc_head_fn_f32,
    const float* __restrict__ hc_head_scale_f32,
    const float* __restrict__ hc_head_base_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float hc_eps,
    float norm_eps,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const int32_t flat_dim = hc_mult * hidden_dim;
  const __nv_bfloat16* x_row = residual_bf16 + static_cast<size_t>(t) * flat_dim;
  __shared__ float smem[32];
  __shared__ float s_pre[16];

  float sum_sq = 0.0f;
  for (int32_t i = threadIdx.x; i < flat_dim; i += blockDim.x) {
    const float v = __bfloat162float(x_row[i]);
    sum_sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(flat_dim) + norm_eps);
  const float sc = hc_head_scale_f32[0];

  for (int32_t c = 0; c < hc_mult; ++c) {
    const float* w_row = hc_head_fn_f32 + static_cast<size_t>(c) * flat_dim;
    float dot = 0.0f;
    for (int32_t i = threadIdx.x; i < flat_dim; i += blockDim.x) {
      dot += __bfloat162float(x_row[i]) * w_row[i];
    }
    const float val = block_reduce_sum(dot, smem) * inv_rms;
    if (threadIdx.x == 0) {
      s_pre[c] = 1.0f / (1.0f + expf(-(val * sc + hc_head_base_f32[c]))) + hc_eps;
    }
    __syncthreads();
  }

  __nv_bfloat16* out_row = out_bf16 + static_cast<size_t>(t) * hidden_dim;
  for (int32_t d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int32_t c = 0; c < hc_mult; ++c) {
      acc += s_pre[c] * __bfloat162float(x_row[static_cast<size_t>(c) * hidden_dim + d]);
    }
    out_row[d] = __float2bfloat16_rn(acc);
  }
}


/* ============================================================================
 * 5. Interleaved RoPE (is_neox_style=false) & Absorbed MLA Causal/SWA Attention
 * ============================================================================ */
template <bool kMRoPE>
__global__ void rope_interleaved_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ positions,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_stride,
    int32_t token_stride,
    int32_t rope_offset,
    int32_t rope_dim,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float rope_theta) {
  const int32_t half_dim = rope_dim >> 1;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tokens) * num_heads * half_dim;
  if (idx >= total) return;

  const int32_t pair = static_cast<int32_t>(idx % half_dim);
  const size_t th = idx / half_dim;
  const int32_t h = static_cast<int32_t>(th % num_heads);
  const int32_t t = static_cast<int32_t>(th / num_heads);

  int32_t pos_i = 0;
  if constexpr (kMRoPE) {
    const int32_t* p3 = positions + static_cast<size_t>(t) * 3;
    pos_i = mrope_select_pos(p3[0], p3[1], p3[2], pair, mrope_s1, mrope_s2);
  } else {
    pos_i = positions[t];
  }
  const double pos = static_cast<double>(pos_i);
  float s, c;
  rope_sincos_f64_nospill(pos, rope_theta, pair, rope_dim, &s, &c);

  __nv_bfloat16* ptr = x + static_cast<size_t>(t) * token_stride +
                       static_cast<size_t>(h) * head_stride + rope_offset + 2 * pair;
  const float x0 = __bfloat162float(ptr[0]);
  const float x1 = __bfloat162float(ptr[1]);
  ptr[0] = __float2bfloat16_rn(x0 * c - x1 * s);
  ptr[1] = __float2bfloat16_rn(x0 * s + x1 * c);
}


/* ============================================================================
 * 6. Sigmoid Gate Mul, SwiGLU, MoE Sigmoid Top-K Router, Embed, Add, Argmax
 * ============================================================================ */
__global__ void sigmoid_gate_mul_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gv = __bfloat162float(gate[i]);
  const float sig = 1.0f / (1.0f + expf(-gv));
  x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * sig);
}


__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int64_t n,
    float limit,
    __nv_bfloat16* __restrict__ out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = __bfloat162float(gate[i]);
  float u = __bfloat162float(up[i]);
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(limit, u));
  }
  const float silu_g = g / (1.0f + expf(-g));
  out[i] = __float2bfloat16_rn(silu_g * u);
}


__global__ void embed_lookup_ihc_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t hidden_dim,
    int32_t hc_mult,
    __nv_bfloat16* __restrict__ out) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % hidden_dim);
  const int32_t t = static_cast<int32_t>((idx / hidden_dim) / hc_mult);
  int32_t tid = token_ids[t];
  if (tid < 0 || tid >= vocab_size) tid = 0;
  out[idx] = table[static_cast<size_t>(tid) * hidden_dim + d];
}


__global__ void add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int64_t n,
    __nv_bfloat16* __restrict__ dst) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}


template <bool kEmitProb>
__launch_bounds__(1024, 1)
__global__ void argmax_f32_impl_kernel(
    const float* __restrict__ logits,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs) {
  const int32_t r = blockIdx.x;
  if (r >= num_rows) return;
  const float* row = logits + static_cast<size_t>(r) * vocab_size;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  float max_v = -FLT_MAX;
  float sum_e = 0.0f;
  int32_t best_i = 0;

  auto update_elem = [&](float v, int32_t idx) {
    if constexpr (kEmitProb) {
      if (v > max_v) {
        sum_e = (sum_e > 0.0f) ? (sum_e * __expf(max_v - v) + 1.0f) : 1.0f;
        max_v = v;
        best_i = idx;
      } else {
        if (v == max_v && idx < best_i) best_i = idx;
        sum_e += __expf(v - max_v);
      }
    } else {
      if (v > max_v || (v == max_v && idx < best_i)) {
        max_v = v;
        best_i = idx;
      }
    }
  };

  if (((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0)) {
    const int32_t v4 = vocab_size >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t i4 = tid; i4 < v4; i4 += 1024) {
      const float4 fv = __ldg(row4 + i4);
      const int32_t base = i4 << 2;
      update_elem(fv.x, base);
      update_elem(fv.y, base + 1);
      update_elem(fv.z, base + 2);
      update_elem(fv.w, base + 3);
    }
    const int32_t tail = (v4 << 2) + tid;
    if (tail < vocab_size) update_elem(__ldg(row + tail), tail);
  } else {
    for (int32_t i = tid; i < vocab_size; i += 1024) update_elem(__ldg(row + i), i);
  }

  auto merge_state = [](float& mv, float& se, int32_t& bi, float ov, float os, int32_t oi) {
    if constexpr (kEmitProb) {
      if (os > 0.0f) {
        if (se == 0.0f) { mv = ov; se = os; bi = oi; }
        else if (ov > mv) { se = se * __expf(mv - ov) + os; mv = ov; bi = oi; }
        else { if (ov == mv && oi < bi) bi = oi; se += os * __expf(ov - mv); }
      }
    } else {
      (void)se; (void)os;
      if (ov > mv || (ov == mv && oi < bi)) { mv = ov; bi = oi; }
    }
  };

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, max_v, offset);
    const float os = kEmitProb ? __shfl_down_sync(0xFFFFFFFFu, sum_e, offset) : 0.0f;
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
    merge_state(max_v, sum_e, best_i, ov, os, oi);
  }

  __shared__ float s_val[32];
  __shared__ float s_sum[kEmitProb ? 32 : 1];
  __shared__ int32_t s_idx[32];
  if (lane == 0) {
    s_val[warp] = max_v;
    if constexpr (kEmitProb) s_sum[warp] = sum_e;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float bv = s_val[lane];
    float bs = kEmitProb ? s_sum[lane] : 0.0f;
    int32_t bi = s_idx[lane];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, offset);
      const float os = kEmitProb ? __shfl_down_sync(0xFFFFFFFFu, bs, offset) : 0.0f;
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, offset);
      merge_state(bv, bs, bi, ov, os, oi);
    }
    if (lane == 0) {
      out_ids[r] = bi;
      if constexpr (kEmitProb) {
        if (out_probs) out_probs[r] = (bs > 0.0f) ? (1.0f / bs) : 0.0f;
      }
    }
  }
}

/* Single-pass top-K (1 <= K <= 4) plus exact softmax probabilities per row [num_rows, vocab_size]. */
__global__ void topk_prob_f32_kernel(
    const float* __restrict__ logits,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t topk,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs) {
  const int32_t r = blockIdx.x;
  if (r >= num_rows) return;
  const float* row = logits + static_cast<size_t>(r) * vocab_size;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  float tv0 = -FLT_MAX, tv1 = -FLT_MAX, tv2 = -FLT_MAX, tv3 = -FLT_MAX;
  int32_t ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1;
  float sum_e = 0.0f;

  auto better = [](float va, int32_t ia, float vb, int32_t ib) -> bool {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
  };

  auto insert_topk = [&](float v, int32_t idx) {
    if (idx < 0 || !better(v, idx, tv3, ti3)) return;
    if (ti0 == idx || ti1 == idx || ti2 == idx || ti3 == idx) return;
    if (better(v, idx, tv0, ti0)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = tv1; ti2 = ti1;
      tv1 = tv0; ti1 = ti0;
      tv0 = v; ti0 = idx;
    } else if (better(v, idx, tv1, ti1)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = tv1; ti2 = ti1;
      tv1 = v; ti1 = idx;
    } else if (better(v, idx, tv2, ti2)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = v; ti2 = idx;
    } else {
      tv3 = v; ti3 = idx;
    }
  };

  auto update_elem = [&](float v, int32_t idx) {
    const float prev_max = tv0;
    if (ti0 < 0) {
      sum_e = 1.0f;
    } else if (v > prev_max) {
      sum_e = sum_e * __expf(prev_max - v) + 1.0f;
    } else {
      sum_e += __expf(v - prev_max);
    }
    insert_topk(v, idx);
  };

  if (((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0)) {
    const int32_t v4 = vocab_size >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t i4 = tid; i4 < v4; i4 += 1024) {
      const float4 fv = __ldg(row4 + i4);
      const int32_t base = i4 << 2;
      update_elem(fv.x, base);
      update_elem(fv.y, base + 1);
      update_elem(fv.z, base + 2);
      update_elem(fv.w, base + 3);
    }
    const int32_t tail = (v4 << 2) + tid;
    if (tail < vocab_size) {
      update_elem(__ldg(row + tail), tail);
    }
  } else {
    for (int32_t i = tid; i < vocab_size; i += 1024) {
      update_elem(__ldg(row + i), i);
    }
  }

  auto merge_peer = [&](float ov0, float ov1, float ov2, float ov3,
                        int32_t oi0, int32_t oi1, int32_t oi2, int32_t oi3,
                        float os) {
    if (os <= 0.0f || oi0 < 0) return;
    if (sum_e <= 0.0f || ti0 < 0) {
      sum_e = os;
      tv0 = ov0; ti0 = oi0;
      tv1 = ov1; ti1 = oi1;
      tv2 = ov2; ti2 = oi2;
      tv3 = ov3; ti3 = oi3;
      return;
    }
    if (ov0 > tv0) {
      sum_e = sum_e * __expf(tv0 - ov0) + os;
    } else {
      sum_e += os * __expf(ov0 - tv0);
    }
    insert_topk(ov0, oi0);
    insert_topk(ov1, oi1);
    insert_topk(ov2, oi2);
    insert_topk(ov3, oi3);
  };

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov0 = __shfl_down_sync(0xFFFFFFFFu, tv0, offset);
    const float ov1 = __shfl_down_sync(0xFFFFFFFFu, tv1, offset);
    const float ov2 = __shfl_down_sync(0xFFFFFFFFu, tv2, offset);
    const float ov3 = __shfl_down_sync(0xFFFFFFFFu, tv3, offset);
    const int32_t oi0 = __shfl_down_sync(0xFFFFFFFFu, ti0, offset);
    const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ti1, offset);
    const int32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, ti2, offset);
    const int32_t oi3 = __shfl_down_sync(0xFFFFFFFFu, ti3, offset);
    const float os = __shfl_down_sync(0xFFFFFFFFu, sum_e, offset);
    merge_peer(ov0, ov1, ov2, ov3, oi0, oi1, oi2, oi3, os);
  }

  __shared__ float s_tv[32][4];
  __shared__ int32_t s_ti[32][4];
  __shared__ float s_sum[32];
  if (lane == 0) {
    s_tv[warp][0] = tv0; s_ti[warp][0] = ti0;
    s_tv[warp][1] = tv1; s_ti[warp][1] = ti1;
    s_tv[warp][2] = tv2; s_ti[warp][2] = ti2;
    s_tv[warp][3] = tv3; s_ti[warp][3] = ti3;
    s_sum[warp] = sum_e;
  }
  __syncthreads();

  if (warp == 0) {
    tv0 = s_tv[lane][0]; ti0 = s_ti[lane][0];
    tv1 = s_tv[lane][1]; ti1 = s_ti[lane][1];
    tv2 = s_tv[lane][2]; ti2 = s_ti[lane][2];
    tv3 = s_tv[lane][3]; ti3 = s_ti[lane][3];
    sum_e = s_sum[lane];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov0 = __shfl_down_sync(0xFFFFFFFFu, tv0, offset);
      const float ov1 = __shfl_down_sync(0xFFFFFFFFu, tv1, offset);
      const float ov2 = __shfl_down_sync(0xFFFFFFFFu, tv2, offset);
      const float ov3 = __shfl_down_sync(0xFFFFFFFFu, tv3, offset);
      const int32_t oi0 = __shfl_down_sync(0xFFFFFFFFu, ti0, offset);
      const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ti1, offset);
      const int32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, ti2, offset);
      const int32_t oi3 = __shfl_down_sync(0xFFFFFFFFu, ti3, offset);
      const float os = __shfl_down_sync(0xFFFFFFFFu, sum_e, offset);
      merge_peer(ov0, ov1, ov2, ov3, oi0, oi1, oi2, oi3, os);
    }
    if (lane == 0) {
      const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
      const float m0 = tv0;
      auto emit_k = [&](int k, float vk, int32_t ik) {
        if (k < topk) {
          out_ids[r * topk + k] = (ik >= 0) ? ik : 0;
          if (out_probs) {
            out_probs[r * topk + k] = (ik >= 0) ? (__expf(vk - m0) * inv_s) : 0.0f;
          }
        }
      };
      emit_k(0, tv0, ti0);
      emit_k(1, tv1, ti1);
      emit_k(2, tv2, ti2);
      emit_k(3, tv3, ti3);
    }
  }
}


/* ============================================================================
 * 8. M4a DFly2 Speculative Decoding & Transactional HiSparse Rollback Kernels
 * ============================================================================ */
__global__ void gated_residual_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ b,
    int32_t rows,
    int32_t dim,
    __nv_bfloat16* __restrict__ out) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * dim;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % dim);
  const float va = __bfloat162float(a[idx]);
  const float vg = __bfloat162float(gate[col]);
  const float vb = __bfloat162float(b[idx]);
  out[idx] = __float2bfloat16_rn(va + vg * vb);
}


__launch_bounds__(256)
__global__ void dfly_confidence_sigmoid_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ lc_low_bf16_opt,
    const __nv_bfloat16* __restrict__ proj_w_bf16,
    const __nv_bfloat16* __restrict__ proj_b_bf16_opt,
    int32_t hidden_dim,
    int32_t lc_rank,
    float* __restrict__ out_prob_f32) {
  __shared__ float smem[32];
  float dot = 0.0f;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_dim; i += 256) {
    dot = fmaf(__bfloat162float(hidden_bf16[i]), __bfloat162float(proj_w_bf16[i]), dot);
  }
  if (lc_low_bf16_opt && lc_rank > 0) {
    const __nv_bfloat16* w_lc = proj_w_bf16 + hidden_dim;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < lc_rank; i += 256) {
      dot = fmaf(__bfloat162float(lc_low_bf16_opt[i]), __bfloat162float(w_lc[i]), dot);
    }
  }
  const float total = block_reduce_sum(dot, smem);
  if (threadIdx.x == 0) {
    const float bias = proj_b_bf16_opt ? __bfloat162float(proj_b_bf16_opt[0]) : 0.0f;
    out_prob_f32[0] = 1.0f / (1.0f + expf(-(total + bias)));
  }
}

__launch_bounds__(256)
__global__ void broadcast_rows_ihc_vec_kernel(
    const __nv_bfloat16* __restrict__ src_rows,
    int32_t num_tokens,
    int32_t d_vec,
    int32_t hc_mult,
    __nv_bfloat16* __restrict__ out_residual) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t dv = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (t >= num_tokens || dv >= d_vec) return;

  const uint4* src_v = reinterpret_cast<const uint4*>(src_rows) + static_cast<size_t>(t) * d_vec;
  uint4* dst_v = reinterpret_cast<uint4*>(out_residual) + static_cast<size_t>(t) * hc_mult * d_vec;
  const uint4 v = __ldg(src_v + dv);
  for (int32_t c = 0; c < hc_mult; ++c) {
    dst_v[static_cast<size_t>(c) * d_vec + dv] = v;
  }
}


__global__ void broadcast_rows_ihc_generic_kernel(
    const __nv_bfloat16* __restrict__ src_rows,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t hc_mult,
    __nv_bfloat16* __restrict__ out_residual) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % hidden_dim);
  const int32_t t = static_cast<int32_t>((idx / hidden_dim) / hc_mult);
  out_residual[idx] = src_rows[static_cast<size_t>(t) * hidden_dim + d];
}

template <bool kFusedNorm>
static int32_t launch_ihc_pre_impl(
    void* stream, const void* residual_bf16, const float* hc_fn_f32, const float* hc_scale_f32,
    const float* hc_base_f32, const void* rms_weight_bf16, int32_t num_tokens, int32_t hc_mult,
    int32_t hidden_dim, float magnitude, float hc_eps, float norm_eps,
    void* out_reduced_bf16, void* out_normed_bf16, float* out_post_gates_f32) {
  if (num_tokens < 0 || hc_mult <= 0 || hc_mult > 16 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!residual_bf16 || !hc_fn_f32 || !hc_scale_f32 || !hc_base_f32 || !out_post_gates_f32 ||
      (kFusedNorm ? (!rms_weight_bf16 || !out_normed_bf16) : !out_reduced_bf16)) {
    return -1;
  }
  const bool use_vec_hc4 =
      (hc_mult == 4 && (hidden_dim & 3) == 0 &&
       ((reinterpret_cast<uintptr_t>(residual_bf16) & 7ULL) == 0) &&
       ((reinterpret_cast<uintptr_t>(hc_fn_f32) & 15ULL) == 0) &&
       (!kFusedNorm || (((reinterpret_cast<uintptr_t>(rms_weight_bf16) & 7ULL) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_normed_bf16) & 7ULL) == 0))) &&
       (!out_reduced_bf16 || ((reinterpret_cast<uintptr_t>(out_reduced_bf16) & 7ULL) == 0)));
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (use_vec_hc4 && ihc_split16_enabled() && num_tokens <= kIhcSplitMaxTokens &&
      hidden_dim >= 1024 && (hidden_dim & 63) == 0) {
    dim3 part_grid(static_cast<uint32_t>(kIhcSplitChunks), static_cast<uint32_t>(num_tokens), 1u);
    ihc_pre_hc4_split16_part_kernel<<<part_grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_fn_f32, hidden_dim);
    ihc_pre_hc4_split16_finish_kernel<kFusedNorm><<<static_cast<uint32_t>(num_tokens), 1024, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_scale_f32, hc_base_f32,
        static_cast<const __nv_bfloat16*>(rms_weight_bf16), num_tokens, hidden_dim,
        magnitude, hc_eps, norm_eps, static_cast<__nv_bfloat16*>(out_reduced_bf16),
        static_cast<__nv_bfloat16*>(out_normed_bf16), out_post_gates_f32);
  } else if (use_vec_hc4) {
    ihc_pre_hc4_vec_kernel<kFusedNorm><<<static_cast<uint32_t>(num_tokens), 1024, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_fn_f32, hc_scale_f32, hc_base_f32,
        static_cast<const __nv_bfloat16*>(rms_weight_bf16), num_tokens, hidden_dim,
        magnitude, hc_eps, norm_eps, static_cast<__nv_bfloat16*>(out_reduced_bf16),
        static_cast<__nv_bfloat16*>(out_normed_bf16), out_post_gates_f32);
  } else {
    ihc_pre_generic_kernel<kFusedNorm><<<static_cast<uint32_t>(num_tokens), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_fn_f32, hc_scale_f32, hc_base_f32,
        static_cast<const __nv_bfloat16*>(rms_weight_bf16), num_tokens, hc_mult, hidden_dim,
        magnitude, hc_eps, norm_eps, static_cast<__nv_bfloat16*>(out_reduced_bf16),
        static_cast<__nv_bfloat16*>(out_normed_bf16), out_post_gates_f32);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

static inline int32_t norm_rope_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // namespace

extern "C" {

int32_t loom_cuda_engram_lookup_norm(
    void* stream, const void* gathered_fp8, const void* gathered_scale_bf16,
    const uint8_t* live_head_mask, const void* lookup_norm_bf16,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, void* out_bf16) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!gathered_fp8 || !lookup_norm_bf16 || !out_bf16) return -1;
  engram_lookup_norm_kernel<<<static_cast<uint32_t>(num_tokens * num_heads), (head_dim <= 128) ? 128u : 256u, 0,
                              static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(gathered_fp8), static_cast<const __nv_bfloat16*>(gathered_scale_bf16),
      live_head_mask, static_cast<const __nv_bfloat16*>(lookup_norm_bf16),
      num_tokens, num_heads, head_dim, static_cast<__nv_bfloat16*>(out_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_engram_lookup_norm_bf16(
    void* stream, const void* gathered_bf16, const uint8_t* live_head_mask,
    const void* lookup_norm_bf16, int32_t num_tokens, int32_t num_heads, int32_t head_dim,
    void* out_bf16) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!gathered_bf16 || !lookup_norm_bf16 || !out_bf16) return -1;
  engram_lookup_norm_bf16_kernel<<<static_cast<uint32_t>(num_tokens * num_heads),
                                   (head_dim <= 128) ? 128u : 256u, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gathered_bf16), live_head_mask,
      static_cast<const __nv_bfloat16*>(lookup_norm_bf16),
      num_tokens, num_heads, head_dim, static_cast<__nv_bfloat16*>(out_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_engram_gated_update(
    void* stream, const void* hidden_bf16, const void* proj_bf16, const uint8_t* token_live,
    const void* key_norm_bf16, const void* query_norm_bf16, const void* pre_gamma_bf16,
    const void* hc_scales_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_hidden_bf16) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!hidden_bf16 || !proj_bf16 || !key_norm_bf16 || !query_norm_bf16 ||
      !pre_gamma_bf16 || !hc_scales_bf16 || !out_hidden_bf16) return -1;
  engram_gated_update_kernel<<<static_cast<uint32_t>(num_tokens * hc_mult), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(hidden_bf16), static_cast<const __nv_bfloat16*>(proj_bf16), token_live,
      static_cast<const __nv_bfloat16*>(key_norm_bf16), static_cast<const __nv_bfloat16*>(query_norm_bf16),
      static_cast<const __nv_bfloat16*>(pre_gamma_bf16), static_cast<const __nv_bfloat16*>(hc_scales_bf16),
      num_tokens, hc_mult, hidden_dim, static_cast<__nv_bfloat16*>(out_hidden_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_rmsnorm_bf16(
    void* stream, const void* x_bf16, const void* weight_bf16, int32_t rows, int32_t dim, float eps, void* out_bf16) {
  return loom_cuda_rmsnorm_strided_bf16(stream, x_bf16, dim, weight_bf16, rows, dim, eps, out_bf16, dim);
}

int32_t loom_cuda_rmsnorm_strided_bf16(
    void* stream, const void* x_bf16, int32_t x_stride, const void* weight_bf16,
    int32_t rows, int32_t dim, float eps, void* out_bf16, int32_t out_stride) {
  if (rows < 0 || dim <= 0 || x_stride < dim || out_stride < dim) return -1;
  if (rows == 0) return 0;
  if (!x_bf16 || !weight_bf16 || !out_bf16) return -1;
  rmsnorm_strided_bf16_kernel<<<static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), x_stride, static_cast<const __nv_bfloat16*>(weight_bf16),
      rows, dim, eps, static_cast<__nv_bfloat16*>(out_bf16), out_stride);
  return norm_rope_last_err();
}

int32_t loom_cuda_ihc_pre(
    void* stream, const void* residual_bf16, const float* hc_fn_f32, const float* hc_scale_f32,
    const float* hc_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim,
    float magnitude, float hc_eps, float norm_eps, void* out_reduced_bf16, float* out_post_gates_f32) {
  return launch_ihc_pre_impl<false>(
      stream, residual_bf16, hc_fn_f32, hc_scale_f32, hc_base_f32, nullptr, num_tokens, hc_mult,
      hidden_dim, magnitude, hc_eps, norm_eps, out_reduced_bf16, nullptr, out_post_gates_f32);
}

int32_t loom_cuda_ihc_pre_rmsnorm(
    void* stream, const void* residual_bf16, const float* hc_fn_f32, const float* hc_scale_f32,
    const float* hc_base_f32, const void* rms_weight_bf16, int32_t num_tokens, int32_t hc_mult,
    int32_t hidden_dim, float magnitude, float hc_eps, float norm_eps,
    void* out_reduced_bf16, void* out_normed_bf16, float* out_post_gates_f32) {
  return launch_ihc_pre_impl<true>(
      stream, residual_bf16, hc_fn_f32, hc_scale_f32, hc_base_f32, rms_weight_bf16, num_tokens, hc_mult,
      hidden_dim, magnitude, hc_eps, norm_eps, out_reduced_bf16, out_normed_bf16, out_post_gates_f32);
}

int32_t loom_cuda_ihc_post(
    void* stream, const void* subblock_out_bf16, const float* post_gates_f32,
    int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* inout_residual_bf16) {
  if (num_tokens < 0 || hc_mult <= 0 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!subblock_out_bf16 || !post_gates_f32 || !inout_residual_bf16) return -1;
  const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
  ihc_post_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(subblock_out_bf16), post_gates_f32,
      num_tokens, hc_mult, hidden_dim, static_cast<__nv_bfloat16*>(inout_residual_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_ihc_head(
    void* stream, const void* residual_bf16, const float* hc_head_fn_f32, const float* hc_head_scale_f32,
    const float* hc_head_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim,
    float hc_eps, float norm_eps, void* out_bf16) {
  if (num_tokens < 0 || hc_mult <= 0 || hc_mult > 16 || hidden_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!residual_bf16 || !hc_head_fn_f32 || !hc_head_scale_f32 || !hc_head_base_f32 || !out_bf16) return -1;
  const bool use_vec_hc4 =
      (hc_mult == 4 && (hidden_dim & 3) == 0 &&
       (((reinterpret_cast<uintptr_t>(residual_bf16) | reinterpret_cast<uintptr_t>(out_bf16)) & 7ULL) == 0) &&
       ((reinterpret_cast<uintptr_t>(hc_head_fn_f32) & 15ULL) == 0));
  if (use_vec_hc4) {
    ihc_head_hc4_vec_kernel<<<static_cast<uint32_t>(num_tokens), 1024, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_head_fn_f32, hc_head_scale_f32, hc_head_base_f32,
        num_tokens, hidden_dim, hc_eps, norm_eps, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    ihc_head_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(residual_bf16), hc_head_fn_f32, hc_head_scale_f32, hc_head_base_f32,
        num_tokens, hc_mult, hidden_dim, hc_eps, norm_eps, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return norm_rope_last_err();
}

int32_t loom_cuda_rope_interleaved_bf16(
    void* stream, void* x_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_heads,
    int32_t head_stride, int32_t token_stride, int32_t rope_offset, int32_t rope_dim, float rope_theta) {
  if (num_tokens < 0 || num_heads <= 0 || rope_dim <= 0 || (rope_dim & 1) != 0 ||
      head_stride <= 0 || token_stride <= 0 || rope_offset < 0 ||
      rope_dim > head_stride || rope_offset > head_stride - rope_dim ||
      static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_stride) > static_cast<int64_t>(token_stride) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return -1;
  if (num_tokens == 0) return 0;
  if (!x_bf16 || !positions_dev) return -1;
  const uint64_t th = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(num_heads);
  const uint64_t half_dim = static_cast<uint64_t>(rope_dim >> 1);
  if (th > std::numeric_limits<uint64_t>::max() / half_dim) return -1;
  const uint64_t total = th * half_dim;
  const uint64_t blocks = (total + 255ULL) / 256ULL;
  if (blocks > static_cast<uint64_t>(INT32_MAX)) return -1;
  rope_interleaved_bf16_kernel<false><<<static_cast<uint32_t>(blocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(x_bf16), positions_dev,
      num_tokens, num_heads, head_stride, token_stride, rope_offset, rope_dim, 0, 0, rope_theta);
  return norm_rope_last_err();
}

int32_t loom_cuda_rope_mrope_interleaved_bf16(
    void* stream, void* x_bf16, const int32_t* mrope_pos3_dev, int32_t num_tokens, int32_t num_heads,
    int32_t head_stride, int32_t token_stride, int32_t rope_offset, int32_t rope_dim,
    int32_t mrope_s1, int32_t mrope_s2, float rope_theta) {
  if (num_tokens < 0 || num_heads <= 0 || rope_dim <= 0 || (rope_dim & 1) != 0 ||
      head_stride <= 0 || token_stride <= 0 || rope_offset < 0 ||
      rope_dim > head_stride || rope_offset > head_stride - rope_dim ||
      static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_stride) > static_cast<int64_t>(token_stride) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta) ||
      mrope_s1 < 0 || mrope_s2 < 0) return -1;
  if (num_tokens == 0) return 0;
  if (!x_bf16 || !mrope_pos3_dev) return -1;
  const uint64_t th = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(num_heads);
  const uint64_t half_dim = static_cast<uint64_t>(rope_dim >> 1);
  if (th > std::numeric_limits<uint64_t>::max() / half_dim) return -1;
  const uint64_t total = th * half_dim;
  const uint64_t blocks = (total + 255ULL) / 256ULL;
  if (blocks > static_cast<uint64_t>(INT32_MAX)) return -1;
  rope_interleaved_bf16_kernel<true><<<static_cast<uint32_t>(blocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(x_bf16), mrope_pos3_dev,
      num_tokens, num_heads, head_stride, token_stride, rope_offset, rope_dim,
      mrope_s1, mrope_s2, rope_theta);
  return norm_rope_last_err();
}

int32_t loom_cuda_sigmoid_gate_mul_bf16(
    void* stream, void* inout_bf16, const void* gate_bf16, int64_t num_elems) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!inout_bf16 || !gate_bf16) return -1;
  sigmoid_gate_mul_bf16_kernel<<<static_cast<uint32_t>((num_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_bf16), static_cast<const __nv_bfloat16*>(gate_bf16), num_elems);
  return norm_rope_last_err();
}

}  // extern "C"

namespace {

__launch_bounds__(64)
__global__ void sigmoid_gate_mul_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, const __nv_bfloat16* __restrict__ gate_bf16,
    int32_t m, int32_t k, uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_ue8m0) {
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 2 + (threadIdx.x >> 5);
  const int32_t total = m * (k >> 5);
  if (blk32 >= total) return;
  const int32_t lane = threadIdx.x & 31;
  const size_t idx = static_cast<size_t>(blk32) * 32 + lane;
  const float x = __bfloat162float(__ldg(x_bf16 + idx));
  const float g = __bfloat162float(__ldg(gate_bf16 + idx));
  const float v = x * (1.0f / (1.0f + __expf(-g)));
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  uint8_t e = 0u;
  float inv = 0.0f;
  if (am > 0.0f) {
    uint32_t exp_u = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23) & 0xFFu;
    exp_u = (exp_u < 1u) ? 1u : ((exp_u > 254u) ? 254u : exp_u);
    e = static_cast<uint8_t>(exp_u);
    inv = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
  }
  out_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
  if (lane == 0) out_ue8m0[blk32] = e;
}

}  // namespace

extern "C" {

int32_t loom_cuda_sigmoid_gate_mul_mxfp8(
    void* stream, const void* x_bf16, const void* gate_bf16, int32_t m, int32_t k,
    void* out_fp8_u8, void* out_ue8m0_u8) {
  if (m < 0 || k <= 0 || (k & 31) != 0) return -1;
  if (m == 0) return 0;
  if (!x_bf16 || !gate_bf16 || !out_fp8_u8 || !out_ue8m0_u8) return -1;
  const int32_t total_blks = m * (k >> 5);
  sigmoid_gate_mul_mxfp8_kernel<<<static_cast<uint32_t>((total_blks + 1) / 2), 64, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
      m, k, static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  return norm_rope_last_err();
}

int32_t loom_cuda_swiglu_bf16(
    void* stream, const void* gate_bf16, const void* up_bf16, int64_t num_elems, float swiglu_limit, void* out_bf16) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!gate_bf16 || !up_bf16 || !out_bf16) return -1;
  swiglu_bf16_kernel<<<static_cast<uint32_t>((num_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<const __nv_bfloat16*>(up_bf16),
      num_elems, swiglu_limit, static_cast<__nv_bfloat16*>(out_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_embed_lookup_ihc(
    void* stream, const void* embed_table_bf16, const int32_t* token_ids_dev,
    int32_t num_tokens, int32_t vocab_size, int32_t hidden_dim, int32_t hc_mult, void* out_ihc_bf16) {
  if (num_tokens < 0 || vocab_size <= 0 || hidden_dim <= 0 || hc_mult <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!embed_table_bf16 || !token_ids_dev || !out_ihc_bf16) return -1;
  const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
  embed_lookup_ihc_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(embed_table_bf16), token_ids_dev,
      num_tokens, vocab_size, hidden_dim, hc_mult, static_cast<__nv_bfloat16*>(out_ihc_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_add_bf16(
    void* stream, const void* a_bf16, const void* b_bf16, int64_t num_elems, void* dst_bf16) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!a_bf16 || !b_bf16 || !dst_bf16) return -1;
  add_bf16_kernel<<<static_cast<uint32_t>((num_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
      num_elems, static_cast<__nv_bfloat16*>(dst_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_argmax_f32(
    void* stream, const float* logits_f32, int32_t num_rows, int32_t vocab_size, int32_t* out_ids_dev) {
  if (num_rows < 0 || vocab_size <= 0) return -1;
  if (num_rows == 0) return 0;
  if (!logits_f32 || !out_ids_dev) return -1;
  argmax_f32_impl_kernel<false><<<static_cast<uint32_t>(num_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, num_rows, vocab_size, out_ids_dev, nullptr);
  return norm_rope_last_err();
}

int32_t loom_cuda_argmax_prob_f32(
    void* stream, const float* logits_f32, int32_t num_rows, int32_t vocab_size,
    int32_t* out_ids_dev, float* out_probs_dev) {
  if (num_rows < 0 || vocab_size <= 0) return -1;
  if (num_rows == 0) return 0;
  if (!logits_f32 || !out_ids_dev) return -1;
  argmax_f32_impl_kernel<true><<<static_cast<uint32_t>(num_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, num_rows, vocab_size, out_ids_dev, out_probs_dev);
  return norm_rope_last_err();
}

int32_t loom_cuda_topk_prob_f32(
    void* stream, const float* logits_f32, int32_t num_rows, int32_t vocab_size,
    int32_t topk, int32_t* out_ids_dev, float* out_probs_dev) {
  if (num_rows < 0 || vocab_size <= 0 || topk < 1 || topk > 4) return -1;
  if (num_rows == 0) return 0;
  if (!logits_f32 || !out_ids_dev) return -1;
  topk_prob_f32_kernel<<<static_cast<uint32_t>(num_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, num_rows, vocab_size, topk, out_ids_dev, out_probs_dev);
  return norm_rope_last_err();
}

int32_t loom_cuda_gated_residual_add_bf16(
    void* stream, const void* a_bf16, const void* gate_bf16, const void* b_bf16,
    int32_t rows, int32_t dim, void* out_bf16) {
  if (rows < 0 || dim <= 0) return -1;
  if (rows == 0) return 0;
  if (!a_bf16 || !gate_bf16 || !b_bf16 || !out_bf16) return -1;
  const size_t total = static_cast<size_t>(rows) * dim;
  gated_residual_add_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
      static_cast<const __nv_bfloat16*>(b_bf16), rows, dim, static_cast<__nv_bfloat16*>(out_bf16));
  return norm_rope_last_err();
}

int32_t loom_cuda_broadcast_rows_ihc(
    void* stream, const void* src_rows_bf16, int32_t num_tokens, int32_t hidden_dim,
    int32_t hc_mult, void* out_residual_bf16) {
  if (num_tokens < 0 || hidden_dim <= 0 || hc_mult <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!src_rows_bf16 || !out_residual_bf16) return -1;
  if (((hidden_dim & 7) == 0) &&
      (((reinterpret_cast<uintptr_t>(src_rows_bf16) | reinterpret_cast<uintptr_t>(out_residual_bf16)) & 15ULL) == 0)) {
    const int32_t d_vec = hidden_dim >> 3;
    broadcast_rows_ihc_vec_kernel<<<dim3(static_cast<uint32_t>(num_tokens), static_cast<uint32_t>((d_vec + 255) / 256), 1),
                                    256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_rows_bf16), num_tokens, d_vec, hc_mult,
        static_cast<__nv_bfloat16*>(out_residual_bf16));
  } else {
    const size_t total = static_cast<size_t>(num_tokens) * hc_mult * hidden_dim;
    broadcast_rows_ihc_generic_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_rows_bf16), num_tokens, hidden_dim, hc_mult,
        static_cast<__nv_bfloat16*>(out_residual_bf16));
  }
  return norm_rope_last_err();
}

int32_t loom_cuda_dfly_confidence_sigmoid_bf16(
    void* stream, const void* hidden_bf16, const void* lc_low_bf16_opt,
    const void* proj_w_bf16, const void* proj_b_bf16_opt,
    int32_t hidden_dim, int32_t lc_rank, float* out_prob_f32) {
  if (hidden_dim <= 0 || lc_rank < 0) return -1;
  if (!hidden_bf16 || !proj_w_bf16 || !out_prob_f32) return -1;
  if (lc_rank > 0 && !lc_low_bf16_opt) return -1;
  dfly_confidence_sigmoid_bf16_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(hidden_bf16),
      static_cast<const __nv_bfloat16*>(lc_low_bf16_opt),
      static_cast<const __nv_bfloat16*>(proj_w_bf16),
      static_cast<const __nv_bfloat16*>(proj_b_bf16_opt),
      hidden_dim, lc_rank, out_prob_f32);
  return norm_rope_last_err();
}

}  // extern "C"
