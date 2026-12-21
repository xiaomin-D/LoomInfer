#include "../qwen4/qwen4_common.cuh"
#include "../common/cuda_internal_ops.h"

#include <cfloat>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace loom_kernel_muse {

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

/* ============================================================================
 * 0. Local NVFP4 Quantization Helper (reuses common/cuda_utils.cuh & qwen4_common.cuh)
 * ============================================================================ */

__device__ __forceinline__ void muse_quant_pack_blk16_halfwarp(
    float v,
    int32_t hlane,
    float input_scale,
    uint8_t* __restrict__ dst_fp4_8b,
    uint8_t* __restrict__ dst_sf_1b) {
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in);
  const uint32_t hw_mask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
  float amax = fabsf(v);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off));
  }
  const uint8_t sf_u8 = encode_ue4m3_rn_dev(amax * inv_6_in);
  const float sf_full = decode_ue4m3_dev(sf_u8) * safe_in;
  const float inv_sf = (sf_full > 0.0f) ? (1.0f / sf_full) : 0.0f;
  const uint32_t nib = static_cast<uint32_t>(encode_e2m1_rn_dev(v * inv_sf));
  const uint32_t mate = __shfl_xor_sync(hw_mask, nib, 1);
  if ((hlane & 1) == 0) {
    dst_fp4_8b[hlane >> 1] = static_cast<uint8_t>((nib & 0x0Fu) | ((mate & 0x0Fu) << 4));
  }
  if (hlane == 0) {
    *dst_sf_1b = sf_u8;
  }
}

/* ============================================================================
 * 1. NVFP4 Embedding Lookup + Optional Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
 * ============================================================================ */

__launch_bounds__(256)
__global__ void nvfp4_embed_lookup_bf16_kernel(
    const uint8_t* __restrict__ embed_nvfp4,
    const uint8_t* __restrict__ embed_sf,
    float scale2,
    const int32_t* __restrict__ token_ids,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t hidden_dim,
    int32_t apply_rmsnorm,
    float eps,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_bfloat16* __restrict__ out_raw_bf16_opt) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tok = token_ids[t];
  const bool valid_tok = (tok >= 0 && tok < vocab_size);

  const int32_t k16 = hidden_dim >> 4;
  const uint2* w_row = valid_tok
      ? reinterpret_cast<const uint2*>(embed_nvfp4 + static_cast<size_t>(tok) * static_cast<size_t>(hidden_dim >> 1))
      : nullptr;
  const uint8_t* sf_row = valid_tok
      ? (embed_sf + static_cast<size_t>(tok) * static_cast<size_t>(k16))
      : nullptr;

  __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(hidden_dim);
  __nv_bfloat16* dst_raw = out_raw_bf16_opt
      ? (out_raw_bf16_opt + static_cast<size_t>(t) * static_cast<size_t>(hidden_dim))
      : nullptr;

  float sq_sum = 0.0f;
  for (int32_t blk = tid; blk < k16; blk += 256) {
    float2 wl[4], wh[4];
    float sc = 0.0f;
    if (valid_tok) {
      unpack_fp4x16_f32(__ldg(w_row + blk), wl, wh);
      sc = decode_e4m3_dev(__ldg(sf_row + blk)) * scale2;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wl[i] = make_float2(0.0f, 0.0f);
        wh[i] = make_float2(0.0f, 0.0f);
      }
    }
    const int32_t base = blk << 4;
    __nv_bfloat16 vals[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      vals[2 * i + 0] = __float2bfloat16_rn(wl[i].x * sc);
      vals[2 * i + 1] = __float2bfloat16_rn(wl[i].y * sc);
      vals[8 + 2 * i + 0] = __float2bfloat16_rn(wh[i].x * sc);
      vals[8 + 2 * i + 1] = __float2bfloat16_rn(wh[i].y * sc);
    }
    if (dst_raw) {
#pragma unroll
      for (int i = 0; i < 16; ++i) dst_raw[base + i] = vals[i];
    }
    if (apply_rmsnorm) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float vf = __bfloat162float(vals[i]);
        sq_sum = fmaf(vf, vf, sq_sum);
        dst[base + i] = vals[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) dst[base + i] = vals[i];
    }
  }

  if (!apply_rmsnorm) return;

  __shared__ float smem[8];
  const float total_sq = block_reduce_sum(sq_sum, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

  for (int32_t d = tid; d < hidden_dim; d += 256) {
    const float v = __bfloat162float(dst[d]);
    dst[d] = __float2bfloat16_rn(v * inv_rms);
  }
}

/* ============================================================================
 * 2. Fused [Q, K, V, Gate] Split + Weightless QK RMSNorm + qk_scale + RoPE/NoPE + KV Scatter
 * ============================================================================ */

__launch_bounds__(128)
__global__ void muse_qkvg_prep_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused_qkvg,
    const int32_t* __restrict__ pos_dev,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cap,
    float rope_theta,
    float qk_scale_factor,
    float eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache) {
  const int32_t total_units = 2 * num_q_heads + 2 * num_kv_heads;
  const int32_t unit = static_cast<int32_t>(blockIdx.x) * 4 + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (unit >= total_units || t >= num_tokens) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t q_dim = num_q_heads * 128;
  const int32_t kv_dim = num_kv_heads * 128;
  const size_t fused_stride = static_cast<size_t>(2 * q_dim + 2 * kv_dim);
  const __nv_bfloat16* row = fused_qkvg + static_cast<size_t>(t) * fused_stride;

  const int32_t pos = pos_dev[t];
  int32_t kv_slot = pos;
  if (ring_cap > 0) {
    kv_slot = ((ring_cap & (ring_cap - 1)) == 0) ? (pos & (ring_cap - 1)) : (pos % ring_cap);
  }

  if (unit < num_q_heads + num_kv_heads) {
    const bool is_q = (unit < num_q_heads);
    const int32_t h = is_q ? unit : (unit - num_q_heads);
    const __nv_bfloat16* src_h = is_q ? (row + static_cast<size_t>(h) * 128)
                                      : (row + static_cast<size_t>(q_dim) + static_cast<size_t>(h) * 128);
    __nv_bfloat16* dst_h = is_q
        ? (q_out + (static_cast<size_t>(t) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(h)) * 128)
        : (k_cache + (static_cast<size_t>(kv_slot) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(h)) * 128);

    const int32_t d0 = lane;
    const int32_t d1 = lane + 32;
    const float a0 = __bfloat162float(src_h[d0]);
    const float a1 = __bfloat162float(src_h[d1]);
    const float b0 = __bfloat162float(src_h[d0 + 64]);
    const float b1 = __bfloat162float(src_h[d1 + 64]);

    float sq = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1)));
    sq = warp_reduce_sum(sq);
    const float total_sq = __shfl_sync(0xFFFFFFFFu, sq, 0);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    const float q_mult = is_q ? qk_scale_factor : 1.0f;

    float n_a0 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(a0 * inv_rms)) * q_mult));
    float n_a1 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(a1 * inv_rms)) * q_mult));
    float n_b0 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(b0 * inv_rms)) * q_mult));
    float n_b1 = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(b1 * inv_rms)) * q_mult));

    if (rope_theta > 0.0f) {
      const float fpos = static_cast<float>(pos);
      const float inv_f0 = powf(rope_theta, -2.0f * static_cast<float>(d0) * (1.0f / 128.0f));
      const float inv_f1 = powf(rope_theta, -2.0f * static_cast<float>(d1) * (1.0f / 128.0f));
      float s0, c0, s1, c1;
      sincosf(fpos * inv_f0, &s0, &c0);
      sincosf(fpos * inv_f1, &s1, &c1);
      const float r_a0 = n_a0 * c0 - n_b0 * s0;
      const float r_b0 = n_b0 * c0 + n_a0 * s0;
      const float r_a1 = n_a1 * c1 - n_b1 * s1;
      const float r_b1 = n_b1 * c1 + n_a1 * s1;
      n_a0 = r_a0;
      n_b0 = r_b0;
      n_a1 = r_a1;
      n_b1 = r_b1;
    }

    dst_h[d0] = __float2bfloat16_rn(n_a0);
    dst_h[d1] = __float2bfloat16_rn(n_a1);
    dst_h[d0 + 64] = __float2bfloat16_rn(n_b0);
    dst_h[d1 + 64] = __float2bfloat16_rn(n_b1);
  } else if (unit < num_q_heads + 2 * num_kv_heads) {
    const int32_t h = unit - (num_q_heads + num_kv_heads);
    const uint2* src_v = reinterpret_cast<const uint2*>(
        row + static_cast<size_t>(q_dim + kv_dim) + static_cast<size_t>(h) * 128);
    uint2* dst_v = reinterpret_cast<uint2*>(
        v_cache + (static_cast<size_t>(kv_slot) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(h)) * 128);
    dst_v[lane] = src_v[lane];
  } else {
    const int32_t h = unit - (num_q_heads + 2 * num_kv_heads);
    const uint2* src_g = reinterpret_cast<const uint2*>(
        row + static_cast<size_t>(q_dim + 2 * kv_dim) + static_cast<size_t>(h) * 128);
    uint2* dst_g = reinterpret_cast<uint2*>(
        gate_out + (static_cast<size_t>(t) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(h)) * 128);
    dst_g[lane] = src_g[lane];
  }
}

/* ============================================================================
 * 3. Vectorized Centered RMSNorm (1 + w) + Residual Add & Fused Next Pre-Norm
 * ============================================================================ */

__launch_bounds__(256)
__global__ void rmsnorm_plus1_add_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t dim,
    float eps,
    __nv_bfloat16* __restrict__ inout_res) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t d8_n = dim >> 3;
  const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * static_cast<size_t>(dim));
  const uint4* wr4 = reinterpret_cast<const uint4*>(w);
  uint4* rr4 = reinterpret_cast<uint4*>(inout_res + static_cast<size_t>(row) * static_cast<size_t>(dim));

  float sq = 0.0f;
  for (int32_t i = tid; i < d8_n; i += 256) {
    const uint4 xv = __ldg(xr4 + i);
    const float2 a0 = unpack_bf16x2_u32(xv.x);
    const float2 a1 = unpack_bf16x2_u32(xv.y);
    const float2 a2 = unpack_bf16x2_u32(xv.z);
    const float2 a3 = unpack_bf16x2_u32(xv.w);
    sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, sq));
    sq = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, sq));
    sq = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, sq));
    sq = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, sq));
  }
  __shared__ float smem[8];
  const float total_sq = block_reduce_sum(sq, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

  auto apply_pair = [&](uint32_t xu, uint32_t wu, uint32_t ru) -> uint32_t {
    const float2 xf = unpack_bf16x2_u32(xu);
    const float2 wf = unpack_bf16x2_u32(wu);
    const float2 rf = unpack_bf16x2_u32(ru);
    const float n0 = __bfloat162float(__float2bfloat16_rn(xf.x * inv_rms * (1.0f + wf.x)));
    const float n1 = __bfloat162float(__float2bfloat16_rn(xf.y * inv_rms * (1.0f + wf.y)));
    return pack_float2_bf16x2_u32(rf.x + n0, rf.y + n1);
  };

  for (int32_t i = tid; i < d8_n; i += 256) {
    const uint4 xv = __ldg(xr4 + i);
    const uint4 wv = __ldg(wr4 + i);
    const uint4 rv = rr4[i];
    uint4 out_v;
    out_v.x = apply_pair(xv.x, wv.x, rv.x);
    out_v.y = apply_pair(xv.y, wv.y, rv.y);
    out_v.z = apply_pair(xv.z, wv.z, rv.z);
    out_v.w = apply_pair(xv.w, wv.w, rv.w);
    rr4[i] = out_v;
  }
}

__launch_bounds__(256)
__global__ void rmsnorm_plus1_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t dim,
    float eps,
    __nv_bfloat16* __restrict__ inout_res) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  __nv_bfloat16* rr = inout_res + static_cast<size_t>(row) * static_cast<size_t>(dim);

  float sq = 0.0f;
  for (int32_t d = tid; d < dim; d += 256) {
    const float v = __bfloat162float(xr[d]);
    sq = fmaf(v, v, sq);
  }
  __shared__ float smem[8];
  const float total_sq = block_reduce_sum(sq, smem);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

  for (int32_t d = tid; d < dim; d += 256) {
    const float v = __bfloat162float(xr[d]);
    const float wf = 1.0f + __bfloat162float(w[d]);
    const float normed_bf16 = __bfloat162float(__float2bfloat16_rn(v * inv_rms * wf));
    rr[d] = __float2bfloat16_rn(__bfloat162float(rr[d]) + normed_bf16);
  }
}

/* Fused post-norm + residual add + next pre-norm (exact BF16 rounding boundaries preserved). */
__launch_bounds__(256)
__global__ void rmsnorm_plus1_add_prenorm_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    float post_eps,
    __nv_bfloat16* __restrict__ inout_res,
    const __nv_bfloat16* __restrict__ pre_w,
    float pre_eps,
    int32_t rows,
    int32_t dim,
    __nv_bfloat16* __restrict__ out_prenorm) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t d8_n = dim >> 3;
  const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * static_cast<size_t>(dim));
  const uint4* pw4 = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw4 = reinterpret_cast<const uint4*>(pre_w);
  uint4* rr4 = reinterpret_cast<uint4*>(inout_res + static_cast<size_t>(row) * static_cast<size_t>(dim));
  uint4* oo4 = reinterpret_cast<uint4*>(out_prenorm + static_cast<size_t>(row) * static_cast<size_t>(dim));

  float sq_post = 0.0f;
  for (int32_t i = tid; i < d8_n; i += 256) {
    const uint4 xv = __ldg(xr4 + i);
    const float2 a0 = unpack_bf16x2_u32(xv.x);
    const float2 a1 = unpack_bf16x2_u32(xv.y);
    const float2 a2 = unpack_bf16x2_u32(xv.z);
    const float2 a3 = unpack_bf16x2_u32(xv.w);
    sq_post = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, sq_post));
    sq_post = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, sq_post));
    sq_post = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, sq_post));
    sq_post = fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, sq_post));
  }
  __shared__ float smem[8];
  const float inv_rms_post = rsqrtf(block_reduce_sum(sq_post, smem) / static_cast<float>(dim) + post_eps);

  float sq_pre = 0.0f;
  auto apply_pair = [&](uint32_t xu, uint32_t wu, uint32_t ru) -> uint32_t {
    const float2 xf = unpack_bf16x2_u32(xu);
    const float2 wf = unpack_bf16x2_u32(wu);
    const float2 rf = unpack_bf16x2_u32(ru);
    const float n0 = __bfloat162float(__float2bfloat16_rn(xf.x * inv_rms_post * (1.0f + wf.x)));
    const float n1 = __bfloat162float(__float2bfloat16_rn(xf.y * inv_rms_post * (1.0f + wf.y)));
    const uint32_t hu = pack_float2_bf16x2_u32(rf.x + n0, rf.y + n1);
    const float2 hf = unpack_bf16x2_u32(hu);
    sq_pre = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sq_pre));
    return hu;
  };

  for (int32_t i = tid; i < d8_n; i += 256) {
    const uint4 xv = __ldg(xr4 + i);
    const uint4 wv = __ldg(pw4 + i);
    const uint4 rv = rr4[i];
    uint4 hv;
    hv.x = apply_pair(xv.x, wv.x, rv.x);
    hv.y = apply_pair(xv.y, wv.y, rv.y);
    hv.z = apply_pair(xv.z, wv.z, rv.z);
    hv.w = apply_pair(xv.w, wv.w, rv.w);
    rr4[i] = hv;
  }

  const float inv_rms_pre = rsqrtf(block_reduce_sum(sq_pre, smem) / static_cast<float>(dim) + pre_eps);

  auto norm_pair = [&](uint32_t hu, uint32_t wu) -> uint32_t {
    const float2 hf = unpack_bf16x2_u32(hu);
    const float2 wf = unpack_bf16x2_u32(wu);
    return pack_float2_bf16x2_u32(hf.x * inv_rms_pre * (1.0f + wf.x),
                                  hf.y * inv_rms_pre * (1.0f + wf.y));
  };

  for (int32_t i = tid; i < d8_n; i += 256) {
    const uint4 hv = rr4[i];
    const uint4 wv = __ldg(nw4 + i);
    uint4 ov;
    ov.x = norm_pair(hv.x, wv.x);
    ov.y = norm_pair(hv.y, wv.y);
    ov.z = norm_pair(hv.z, wv.z);
    ov.w = norm_pair(hv.w, wv.w);
    oo4[i] = ov;
  }
}

__launch_bounds__(256)
__global__ void rmsnorm_plus1_add_prenorm_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    float post_eps,
    __nv_bfloat16* __restrict__ inout_res,
    const __nv_bfloat16* __restrict__ pre_w,
    float pre_eps,
    int32_t rows,
    int32_t dim,
    __nv_bfloat16* __restrict__ out_prenorm) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __nv_bfloat16* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
  __nv_bfloat16* rr = inout_res + static_cast<size_t>(row) * static_cast<size_t>(dim);
  __nv_bfloat16* oo = out_prenorm + static_cast<size_t>(row) * static_cast<size_t>(dim);

  float sq_post = 0.0f;
  for (int32_t d = tid; d < dim; d += 256) {
    const float v = __bfloat162float(xr[d]);
    sq_post = fmaf(v, v, sq_post);
  }
  __shared__ float smem[8];
  const float inv_rms_post = rsqrtf(block_reduce_sum(sq_post, smem) / static_cast<float>(dim) + post_eps);

  float sq_pre = 0.0f;
  for (int32_t d = tid; d < dim; d += 256) {
    const float n = __bfloat162float(__float2bfloat16_rn(__bfloat162float(xr[d]) * inv_rms_post * (1.0f + __bfloat162float(post_w[d]))));
    const __nv_bfloat16 hb = __float2bfloat16_rn(__bfloat162float(rr[d]) + n);
    rr[d] = hb;
    const float hf = __bfloat162float(hb);
    sq_pre = fmaf(hf, hf, sq_pre);
  }
  const float inv_rms_pre = rsqrtf(block_reduce_sum(sq_pre, smem) / static_cast<float>(dim) + pre_eps);

  for (int32_t d = tid; d < dim; d += 256) {
    oo[d] = __float2bfloat16_rn(__bfloat162float(rr[d]) * inv_rms_pre * (1.0f + __bfloat162float(pre_w[d])));
  }
}

/* ============================================================================
 * 4. In-Place FP32 Logit Multiplier + Tanh Softcapping
 * ============================================================================ */

__launch_bounds__(256)
__global__ void logit_scale_softcap_f32_kernel(
    float* __restrict__ inout_logits,
    int64_t total_elems,
    float output_multiplier,
    float softcap) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + static_cast<int64_t>(threadIdx.x);
  if (idx >= total_elems) return;
  float v = inout_logits[idx] * output_multiplier;
  if (softcap > 0.0f && !isnan(v)) {
    const float x = fmaxf(-20.0f, fminf(20.0f, v / softcap));
    v = softcap * tanhf(x);
  }
  inout_logits[idx] = v;
}

/* ============================================================================
 * 5. SM120 BF16 TensorCore HD=128 GQA-16 (Causal) / GQA-4 (Bidirectional) Split-K
 *    0-ULP T=1 == T=16 invariant via 32-aligned modulo-split KV blocks (blk & (sk-1) == sp),
 *    0 stack frame / 0 spills!
 * ============================================================================ */

template <int kGqa>
__launch_bounds__(128, 4)
__global__ void muse_gqa_d128_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t is_causal,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    int32_t split_k,
    float* __restrict__ split_ws,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t hkv = static_cast<int32_t>(blockIdx.x);
  const int32_t tb_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (hkv >= Hkv || sp >= split_k) return;

  constexpr int kTokPerCta = 16 / kGqa; /* 1 for GQA=16, 4 for GQA=4 */
  const int32_t t0 = tb_idx * kTokPerCta;
  if (t0 >= T) return;
  const int32_t hq_base = hkv * kGqa;
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (q_pos[T - 1] + 1);

  /* Scalar bounds per token-slot (avoids dynamic local-array indexing -> 0 bytes stack frame!). */
  const int32_t pos0 = q_pos[t0];
  const int32_t ks0 = (swa_window > 0 && pos0 > swa_window) ? (pos0 - swa_window) : 0;
  const int32_t ke0 = (is_causal != 0) ? min(eff_kv, pos0 + 1) : eff_kv;

  int32_t ks1 = 0, ke1 = 0, ks2 = 0, ke2 = 0, ks3 = 0, ke3 = 0;
  int32_t k_min = (ke0 > ks0) ? ks0 : eff_kv;
  int32_t k_max = (ke0 > ks0) ? ke0 : 0;
  if constexpr (kTokPerCta == 4) {
    if (t0 + 1 < T) {
      const int32_t p1 = q_pos[t0 + 1];
      ks1 = (swa_window > 0 && p1 > swa_window) ? (p1 - swa_window) : 0;
      ke1 = (is_causal != 0) ? min(eff_kv, p1 + 1) : eff_kv;
      if (ke1 > ks1) { k_min = min(k_min, ks1); k_max = max(k_max, ke1); }
    }
    if (t0 + 2 < T) {
      const int32_t p2 = q_pos[t0 + 2];
      ks2 = (swa_window > 0 && p2 > swa_window) ? (p2 - swa_window) : 0;
      ke2 = (is_causal != 0) ? min(eff_kv, p2 + 1) : eff_kv;
      if (ke2 > ks2) { k_min = min(k_min, ks2); k_max = max(k_max, ke2); }
    }
    if (t0 + 3 < T) {
      const int32_t p3 = q_pos[t0 + 3];
      ks3 = (swa_window > 0 && p3 > swa_window) ? (p3 - swa_window) : 0;
      ke3 = (is_causal != 0) ? min(eff_kv, p3 + 1) : eff_kv;
      if (ke3 > ks3) { k_min = min(k_min, ks3); k_max = max(k_max, ke3); }
    }
  }

  const int32_t blk_lo = (k_max > k_min) ? (k_min >> 5) : 0;
  const int32_t blk_hi = (k_max > k_min) ? ((k_max + 31) >> 5) : 0;
  const int32_t sk_mask = split_k - 1;
  const int32_t blk_first = (blk_lo < blk_hi) ? (blk_lo + ((sp - (blk_lo & sk_mask)) & sk_mask)) : blk_hi;
  const int tid = static_cast<int>(threadIdx.x);

  if (blk_first >= blk_hi) {
    if (split_k > 1) {
      if (tid < 16) {
        const int dt = (kGqa == 16) ? 0 : (tid >> 2);
        const int g = (kGqa == 16) ? tid : (tid & 3);
        const int t = t0 + dt;
        if (t < T) {
          const size_t s = (static_cast<size_t>(t) * Hq + (hq_base + g)) * split_k + sp;
          split_ws[s * 130 + 0] = -FLT_MAX;
          split_ws[s * 130 + 1] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int r = idx >> 4;
        const int d8 = idx & 15;
        const int dt = (kGqa == 16) ? 0 : (r >> 2);
        const int g = (kGqa == 16) ? r : (r & 3);
        const int t = t0 + dt;
        if (t < T) {
          reinterpret_cast<uint4*>(out_bf16 + (static_cast<size_t>(t) * Hq + (hq_base + g)) * 128)[d8] =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    return;
  }

  const bool ring_pow2 = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int32_t ring_mask = kv_ring_cap - 1;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  /* Per-warp scalar bounds for softmax (for kGqa==4, warp == dt; for kGqa==16, always dt==0!). */
  const int32_t w_ks = (kGqa == 16) ? ks0 : ((warp == 0) ? ks0 : (warp == 1) ? ks1 : (warp == 2) ? ks2 : ks3);
  const int32_t w_ke = (kGqa == 16) ? ke0 : ((warp == 0) ? ke0 : (warp == 1) ? ke1 : (warp == 2) ? ke2 : ke3);
  const bool w_tok_ok = (kGqa == 16) ? true : ((t0 + warp) < T);

  __shared__ __nv_bfloat16 Qs[16][136];
  __shared__ union {
    __nv_bfloat16 K[32][136];
    __nv_bfloat16 VT[128][36];
  } kvu;
  __shared__ float Ss[16][32];
  __shared__ __nv_bfloat16 Ps[16][36];
  __shared__ float m_row[16];
  __shared__ float l_row[16];
  __shared__ float a_row[16];

  for (int idx = tid; idx < 16 * 16; idx += 128) {
    const int r = idx >> 4;
    const int d8 = idx & 15;
    const int dt = (kGqa == 16) ? 0 : (r >> 2);
    const int g = (kGqa == 16) ? r : (r & 3);
    const int t = t0 + dt;
    uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
    if (t < T) {
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
          q + (static_cast<size_t>(t) * Hq + (hq_base + g)) * 128) + d8);
      const float2 f0 = unpack_bf16x2_u32(qv.x);
      const float2 f1 = unpack_bf16x2_u32(qv.y);
      const float2 f2 = unpack_bf16x2_u32(qv.z);
      const float2 f3 = unpack_bf16x2_u32(qv.w);
      out_u.x = pack_float2_bf16x2_u32(f0.x * scale, f0.y * scale);
      out_u.y = pack_float2_bf16x2_u32(f1.x * scale, f1.y * scale);
      out_u.z = pack_float2_bf16x2_u32(f2.x * scale, f2.y * scale);
      out_u.w = pack_float2_bf16x2_u32(f3.x * scale, f3.y * scale);
    }
    *reinterpret_cast<uint4*>(&Qs[r][d8 * 8]) = out_u;
  }
  if (tid < 16) {
    m_row[tid] = -FLT_MAX;
    l_row[tid] = 0.0f;
    a_row[tid] = 1.0f;
  }
  __syncthreads();

  float o_reg[4][4];
#pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    o_reg[tn][0] = 0.0f;
    o_reg[tn][1] = 0.0f;
    o_reg[tn][2] = 0.0f;
    o_reg[tn][3] = 0.0f;
  }

  for (int32_t blk = blk_first; blk < blk_hi; blk += split_k) {
    const int32_t k0 = blk << 5;
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int r = idx >> 4;
      const int d8 = idx & 15;
      const int32_t kp = k0 + r;
      uint4 kv_u = make_uint4(0u, 0u, 0u, 0u);
      if (kp < k_max) {
        const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
        kv_u = __ldg(reinterpret_cast<const uint4*>(
            k_cache + (static_cast<size_t>(kp_slot) * Hkv + hkv) * 128) + d8);
      }
      *reinterpret_cast<uint4*>(&kvu.K[r][d8 * 8]) = kv_u;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int n_k = warp * 8 + gid;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    Ss[gid][warp * 8 + t4 * 2] = s0;
    Ss[gid][warp * 8 + t4 * 2 + 1] = s1;
    Ss[gid + 8][warp * 8 + t4 * 2] = s2;
    Ss[gid + 8][warp * 8 + t4 * 2 + 1] = s3;
    __syncthreads();

    const int32_t kp_lane = k0 + lane;
    const bool valid_k = w_tok_ok && (kp_lane >= w_ks) && (kp_lane < w_ke);
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = warp * 4 + rr;
      const float sv = valid_k ? Ss[r][lane] : -FLT_MAX;
      const float m_tile = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(sv), 0);
      const float m_old = m_row[r];
      if (m_tile == -FLT_MAX) {
        Ps[r][lane] = __float2bfloat16_rn(0.0f);
        if (lane == 0) a_row[r] = 1.0f;
      } else {
        const float m_new = fmaxf(m_old, m_tile);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        const float pv = valid_k ? expf(sv - m_new) : 0.0f;
        const float l_tile = warp_reduce_sum(pv);
        Ps[r][lane] = __float2bfloat16_rn(pv);
        if (lane == 0) {
          m_row[r] = m_new;
          l_row[r] = fmaf(l_row[r], alpha, l_tile);
          a_row[r] = alpha;
        }
      }
    }
    __syncthreads();

    const float al0 = a_row[gid];
    const float al1 = a_row[gid + 8];
    if (al0 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        o_reg[tn][0] *= al0;
        o_reg[tn][1] *= al0;
      }
    }
    if (al1 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        o_reg[tn][2] *= al1;
        o_reg[tn][3] *= al1;
      }
    }

    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int r = idx >> 4;
      const int d8 = idx & 15;
      const int d0 = d8 * 8;
      const int32_t kp = k0 + r;
      if (kp < k_max) {
        const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(
            v_cache + (static_cast<size_t>(kp_slot) * Hkv + hkv) * 128) + d8);
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
        for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = vp[i];
      } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = z;
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2 + 8]);
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = warp * 32 + tn * 8 + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2 + 8]);
        mma_m16n8k16_bf16_acc(o_reg[tn][0], o_reg[tn][1], o_reg[tn][2], o_reg[tn][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int r0 = gid;
  const int r1 = gid + 8;
  const int dt0 = (kGqa == 16) ? 0 : (r0 >> 2);
  const int g0 = (kGqa == 16) ? r0 : (r0 & 3);
  const int tok0 = t0 + dt0;
  const int dt1 = (kGqa == 16) ? 0 : (r1 >> 2);
  const int g1 = (kGqa == 16) ? r1 : (r1 & 3);
  const int tok1 = t0 + dt1;

  if (split_k > 1) {
    float* w0 = (tok0 < T) ? (split_ws + ((static_cast<size_t>(tok0) * Hq + (hq_base + g0)) * split_k + sp) * 130) : nullptr;
    float* w1 = (tok1 < T) ? (split_ws + ((static_cast<size_t>(tok1) * Hq + (hq_base + g1)) * split_k + sp) * 130) : nullptr;
    if (warp == 0 && t4 == 0) {
      if (w0) { w0[0] = m_row[r0]; w0[1] = l_row[r0]; }
      if (w1) { w1[0] = m_row[r1]; w1[1] = l_row[r1]; }
    }
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int dc = warp * 32 + tn * 8 + t4 * 2;
      if (w0) { w0[2 + dc] = o_reg[tn][0]; w0[2 + dc + 1] = o_reg[tn][1]; }
      if (w1) { w1[2 + dc] = o_reg[tn][2]; w1[2 + dc + 1] = o_reg[tn][3]; }
    }
  } else {
    const float inv0 = (l_row[r0] > 0.0f) ? (1.0f / l_row[r0]) : 0.0f;
    const float inv1 = (l_row[r1] > 0.0f) ? (1.0f / l_row[r1]) : 0.0f;
    __nv_bfloat16* o0 = (tok0 < T) ? (out_bf16 + (static_cast<size_t>(tok0) * Hq + (hq_base + g0)) * 128) : nullptr;
    __nv_bfloat16* o1 = (tok1 < T) ? (out_bf16 + (static_cast<size_t>(tok1) * Hq + (hq_base + g1)) * 128) : nullptr;
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int dc = warp * 32 + tn * 8 + t4 * 2;
      if (o0) { o0[dc] = __float2bfloat16_rn(o_reg[tn][0] * inv0); o0[dc + 1] = __float2bfloat16_rn(o_reg[tn][1] * inv0); }
      if (o1) { o1[dc] = __float2bfloat16_rn(o_reg[tn][2] * inv1); o1[dc + 1] = __float2bfloat16_rn(o_reg[tn][3] * inv1); }
    }
  }
}

__launch_bounds__(128)
__global__ void muse_gqa_d128_splitk_reduce_kernel(
    const float* __restrict__ ws,
    int32_t T,
    int32_t Hq,
    int32_t split_k,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (hq >= Hq || t >= T || tid >= 128) return;
  const size_t base = (static_cast<size_t>(t) * Hq + hq) * split_k;
  float gm = -FLT_MAX;
  for (int sp = 0; sp < split_k; ++sp) {
    gm = fmaxf(gm, ws[(base + sp) * 130 + 0]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int sp = 0; sp < split_k; ++sp) {
    const size_t off = (base + sp) * 130;
    const float sl = ws[off + 1];
    if (sl > 0.0f) {
      const float w = expf(ws[off + 0] - gm);
      gl = fmaf(sl, w, gl);
      go = fmaf(ws[off + 2 + tid], w, go);
    }
  }
  out[(static_cast<size_t>(t) * Hq + hq) * 128 + tid] =
      __float2bfloat16_rn((gl > 0.0f) ? (go / gl) : 0.0f);
}

/* ============================================================================
 * 6. Bank-Free Split-K W4A16 TensorCore Linear (M=1..16, 0-ULP M-invariant)
 *    On SM120a: native 1-inst hw cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 +
 *    exact E2M1*E4M3 FP16 pre-scaling + FP16 MMA (75 regs, 0 spills, 1,143 GB/s!).
 * ============================================================================ */

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t muse_hw_e2m1x2_to_f16x2(uint32_t byte8) {
  uint32_t r;
  asm("{\n"
      "  .reg .b8 b;\n"
      "  cvt.u8.u32 b, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b;\n"
      "}\n"
      : "=r"(r)
      : "r"(byte8));
  return r;
}

__device__ __forceinline__ uint32_t muse_hw_e4m3x2_to_f16x2(uint16_t u16) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(u16));
  return r;
}

__device__ __forceinline__ void muse_mma_m16n8k16_f16_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

__device__ __forceinline__ uint32_t muse_bf16x2_to_f16x2_clamp(uint32_t u) {
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 f = __bfloat1622float2(b);
  if (!isnan(f.x)) f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  if (!isnan(f.y)) f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  const __half2 h = __float22half2_rn(f);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

template <bool kF32Out>
__launch_bounds__(128, 4)
__global__ void muse_w4a16_tk128_bankfree_sk_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_w,
    const uint8_t* __restrict__ b_sf,
    float scale2,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    float* __restrict__ ws_f32,
    void* __restrict__ out) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t sp = static_cast<int32_t>(blockIdx.y);
  if (n0 >= N || sp >= split_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int32_t K16 = K >> 4;
  const int32_t K2 = K >> 1;
  const int32_t num_tiles = K >> 7;
  const int32_t t_per_sp = (num_tiles + split_k - 1) / split_k;
  const int32_t tb = sp * t_per_sp;
  const int32_t te = min(num_tiles, tb + t_per_sp);
  const int row_lo = warp * 16 + gid;
  const int row_hi = row_lo + 8;
  const int32_t gn_lo = n0 + row_lo;
  const int32_t gn_hi = n0 + row_hi;
  const int32_t tok0 = t4 * 2;
  const int32_t tok1 = tok0 + 1;
  const bool has_m8 = (M > 8);

  if (tb >= te) {
    if (split_k > 1) {
      const size_t base = static_cast<size_t>(sp) * M * N;
      if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = 0.0f;
      if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = 0.0f;
      if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = 0.0f;
      if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = 0.0f;
      if (has_m8) {
        if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = 0.0f;
        if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = 0.0f;
        if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = 0.0f;
        if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = 0.0f;
      }
    }
    return;
  }

  /* 80B stride (= 20 banks): rows 0..7 hit 16 distinct banks -> 0-way uint2 SMEM bank conflicts! */
  __shared__ alignas(16) uint8_t Bs[2][64][80];
  __shared__ alignas(16) uint16_t As[2][16][136];
#if !defined(__CUDA_ARCH_FEAT_SM120_ALL)
  __shared__ alignas(8) uint8_t SFs[2][64][8];
#endif

  const int w_r0 = tid >> 2;
  const int w_r1 = w_r0 + 32;
  const int w_c16 = (tid & 3) << 4;
  const int a_r0 = tid >> 4;
  const int a_r1 = a_r0 + 8;
  const int a_c8 = (tid & 15) << 3;
  const bool w_ok0 = (n0 + w_r0) < N;
  const bool w_ok1 = (n0 + w_r1) < N;
  const bool a_ok0 = a_r0 < M;
  const bool a_ok1 = a_r1 < M;

  const uint8_t* w_ptr0 = w_ok0 ? (b_w + static_cast<size_t>(n0 + w_r0) * K2 + w_c16) : nullptr;
  const uint8_t* w_ptr1 = w_ok1 ? (b_w + static_cast<size_t>(n0 + w_r1) * K2 + w_c16) : nullptr;
  const __nv_bfloat16* a_ptr0 = a_ok0 ? (a + static_cast<size_t>(a_r0) * K + a_c8) : nullptr;
  const __nv_bfloat16* a_ptr1 = a_ok1 ? (a + static_cast<size_t>(a_r1) * K + a_c8) : nullptr;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  const uint8_t* sfp_lo = (gn_lo < N) ? (b_sf + static_cast<size_t>(gn_lo) * K16) : nullptr;
  const uint8_t* sfp_hi = (gn_hi < N) ? (b_sf + static_cast<size_t>(gn_hi) * K16) : nullptr;

  auto issue_stage = [&](int s, int32_t tile) {
    const int32_t w_off = tile << 6;
    if (w_ok0) q4_cp_async_cg_16(&Bs[s][w_r0][w_c16], w_ptr0 + w_off);
    else *reinterpret_cast<uint4*>(&Bs[s][w_r0][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    if (w_ok1) q4_cp_async_cg_16(&Bs[s][w_r1][w_c16], w_ptr1 + w_off);
    else *reinterpret_cast<uint4*>(&Bs[s][w_r1][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    q4_cp_async_commit();
    const int32_t k0 = tile << 7;
    if (a_ok0) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + k0));
      *reinterpret_cast<uint4*>(&As[s][a_r0][a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v.x), muse_bf16x2_to_f16x2_clamp(v.y),
          muse_bf16x2_to_f16x2_clamp(v.z), muse_bf16x2_to_f16x2_clamp(v.w));
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r0][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_ok1) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + k0));
      *reinterpret_cast<uint4*>(&As[s][a_r1][a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v.x), muse_bf16x2_to_f16x2_clamp(v.y),
          muse_bf16x2_to_f16x2_clamp(v.z), muse_bf16x2_to_f16x2_clamp(v.w));
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r1][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  };
#else
  const bool sf_ok = (tid < 64) && ((n0 + tid) < N);
  const uint8_t* sf_ptr = sf_ok ? (b_sf + static_cast<size_t>(n0 + tid) * K16) : nullptr;

  auto issue_stage = [&](int s, int32_t tile) {
    const int32_t w_off = tile << 6;
    if (w_ok0) q4_cp_async_cg_16(&Bs[s][w_r0][w_c16], w_ptr0 + w_off);
    else *reinterpret_cast<uint4*>(&Bs[s][w_r0][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    if (w_ok1) q4_cp_async_cg_16(&Bs[s][w_r1][w_c16], w_ptr1 + w_off);
    else *reinterpret_cast<uint4*>(&Bs[s][w_r1][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    const int32_t k0 = tile << 7;
    if (a_ok0) q4_cp_async_cg_16(&As[s][a_r0][a_c8], a_ptr0 + k0);
    else *reinterpret_cast<uint4*>(&As[s][a_r0][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    if (a_ok1) q4_cp_async_cg_16(&As[s][a_r1][a_c8], a_ptr1 + k0);
    else *reinterpret_cast<uint4*>(&As[s][a_r1][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 64) {
      *reinterpret_cast<uint2*>(&SFs[s][tid][0]) =
          sf_ok ? __ldg(reinterpret_cast<const uint2*>(sf_ptr + (tile << 3))) : make_uint2(0u, 0u);
    }
    q4_cp_async_commit();
  };
#endif

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  const int shift8 = t4 << 3;

  issue_stage(0, tb);

  for (int32_t tile = tb; tile < te; ++tile) {
    const int cur = (tile - tb) & 1;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint2 sf_lo = sfp_lo ? __ldg(reinterpret_cast<const uint2*>(sfp_lo + (tile << 3))) : make_uint2(0u, 0u);
    const uint2 sf_hi = sfp_hi ? __ldg(reinterpret_cast<const uint2*>(sfp_hi + (tile << 3))) : make_uint2(0u, 0u);
#endif
    if (tile + 1 < te) {
      issue_stage(cur ^ 1, tile + 1);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint16_t sf_lo16[4] = {
        static_cast<uint16_t>(sf_lo.x), static_cast<uint16_t>(sf_lo.x >> 16),
        static_cast<uint16_t>(sf_lo.y), static_cast<uint16_t>(sf_lo.y >> 16)};
    const uint16_t sf_hi16[4] = {
        static_cast<uint16_t>(sf_hi.x), static_cast<uint16_t>(sf_hi.x >> 16),
        static_cast<uint16_t>(sf_hi.y), static_cast<uint16_t>(sf_hi.y >> 16)};
#pragma unroll
    for (int gp = 0; gp < 4; ++gp) {
      const uint32_t scl2 = muse_hw_e4m3x2_to_f16x2(sf_lo16[gp]);
      const uint32_t sch2 = muse_hw_e4m3x2_to_f16x2(sf_hi16[gp]);
      const __half2 hlp = *reinterpret_cast<const __half2*>(&scl2);
      const __half2 hhp = *reinterpret_cast<const __half2*>(&sch2);
      const __half2 sls[2] = {__low2half2(hlp), __high2half2(hlp)};
      const __half2 shs[2] = {__low2half2(hhp), __high2half2(hhp)};
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int g = gp * 2 + sub;
        const uint2 w8_lo = *reinterpret_cast<const uint2*>(&Bs[cur][row_lo][g << 3]);
        const uint2 w8_hi = *reinterpret_cast<const uint2*>(&Bs[cur][row_hi][g << 3]);
        const uint32_t h0 = muse_hw_e2m1x2_to_f16x2((w8_lo.x >> shift8) & 0xFFu);
        const uint32_t h1 = muse_hw_e2m1x2_to_f16x2((w8_hi.x >> shift8) & 0xFFu);
        const uint32_t h2 = muse_hw_e2m1x2_to_f16x2((w8_lo.y >> shift8) & 0xFFu);
        const uint32_t h3 = muse_hw_e2m1x2_to_f16x2((w8_hi.y >> shift8) & 0xFFu);
        const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sls[sub]);
        const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), shs[sub]);
        const __half2 m2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sls[sub]);
        const __half2 m3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), shs[sub]);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&m0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&m1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&m2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&m3);
        const int kk = (g << 4) + (t4 << 1);
        {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + 8]);
          muse_mma_m16n8k16_f16_acc(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b0, b1);
        }
        if (has_m8) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk + 8]);
          muse_mma_m16n8k16_f16_acc(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b0, b1);
        }
      }
    }
#else
    const uint2 sf8_lo = *reinterpret_cast<const uint2*>(&SFs[cur][row_lo][0]);
    const uint2 sf8_hi = *reinterpret_cast<const uint2*>(&SFs[cur][row_hi][0]);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const uint32_t sfl_w = (g < 4) ? sf8_lo.x : sf8_lo.y;
      const uint32_t sfh_w = (g < 4) ? sf8_hi.x : sf8_hi.y;
      const int sh = (g & 3) << 3;
      const float sc_lo = decode_e4m3_dev(static_cast<uint8_t>((sfl_w >> sh) & 0xFFu));
      const float sc_hi = decode_e4m3_dev(static_cast<uint8_t>((sfh_w >> sh) & 0xFFu));
      const uint2 w8_lo = *reinterpret_cast<const uint2*>(&Bs[cur][row_lo][g << 3]);
      const uint2 w8_hi = *reinterpret_cast<const uint2*>(&Bs[cur][row_hi][g << 3]);
      const uint32_t a0 = e2m1x2_to_bf16x2_fast((w8_lo.x >> shift8) & 0xFFu);
      const uint32_t a1 = e2m1x2_to_bf16x2_fast((w8_hi.x >> shift8) & 0xFFu);
      const uint32_t a2 = e2m1x2_to_bf16x2_fast((w8_lo.y >> shift8) & 0xFFu);
      const uint32_t a3 = e2m1x2_to_bf16x2_fast((w8_hi.y >> shift8) & 0xFFu);
      const int kk = (g << 4) + (t4 << 1);
      {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + 8]);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        mma_m16n8k16_bf16_acc(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
        acc00 = fmaf(p0, sc_lo, acc00);
        acc01 = fmaf(p1, sc_lo, acc01);
        acc02 = fmaf(p2, sc_hi, acc02);
        acc03 = fmaf(p3, sc_hi, acc03);
      }
      if (has_m8) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk + 8]);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        mma_m16n8k16_bf16_acc(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
        acc10 = fmaf(p0, sc_lo, acc10);
        acc11 = fmaf(p1, sc_lo, acc11);
        acc12 = fmaf(p2, sc_hi, acc12);
        acc13 = fmaf(p3, sc_hi, acc13);
      }
    }
#endif
    if (tile + 1 < te) __syncthreads();
  }

  if (split_k > 1) {
    const size_t base = static_cast<size_t>(sp) * M * N;
    if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = acc00;
    if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = acc01;
    if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = acc02;
    if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = acc03;
    if (has_m8) {
      if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = acc10;
      if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = acc11;
      if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = acc12;
      if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = acc13;
    }
  } else {
    auto st = [&](int32_t tok, int32_t gn, float v) {
      if (tok < M && gn < N) {
        const size_t oidx = static_cast<size_t>(tok) * N + gn;
        if constexpr (kF32Out) static_cast<float*>(out)[oidx] = v;
        else static_cast<__nv_bfloat16*>(out)[oidx] = __float2bfloat16_rn(v);
      }
    };
    st(tok0, gn_lo, acc00 * scale2);
    st(tok1, gn_lo, acc01 * scale2);
    st(tok0, gn_hi, acc02 * scale2);
    st(tok1, gn_hi, acc03 * scale2);
    if (has_m8) {
      st(tok0 + 8, gn_lo, acc10 * scale2);
      st(tok1 + 8, gn_lo, acc11 * scale2);
      st(tok0 + 8, gn_hi, acc12 * scale2);
      st(tok1 + 8, gn_hi, acc13 * scale2);
    }
  }
}

/* SM120a TK=256 Bank-Free Split-K W4A16 Linear (M=1..16, 0-ULP M=1..16 invariant):
 * 8 threads/row = 128B full-cacheline coalesced weight cp.async + 16B scale cp.async ->
 * 1,540 GB/s on lm_head (+44%), 1,448 GB/s on draft gate_up (+55%), 1,337 GB/s on draft down.
 * Uses hardware E2M1/E4M3->F16 + FP16 MMA on SM120a, with full BF16 MMA fallback on other SM80+ builds. */
template <bool kF32Out>
__launch_bounds__(128, 2)
__global__ void muse_w4a16_tk256_bankfree_sk_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_w,
    const uint8_t* __restrict__ b_sf,
    float scale2,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    float* __restrict__ ws_f32,
    void* __restrict__ out) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t sp = static_cast<int32_t>(blockIdx.y);
  if (n0 >= N || sp >= split_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int32_t K16 = K >> 4;
  const int32_t K2 = K >> 1;
  const int32_t num_tiles = K >> 8;
  const int32_t t_per_sp = (num_tiles + split_k - 1) / split_k;
  const int32_t tb = sp * t_per_sp;
  const int32_t te = min(num_tiles, tb + t_per_sp);
  const int row_lo = warp * 16 + gid;
  const int row_hi = row_lo + 8;
  const int32_t gn_lo = n0 + row_lo;
  const int32_t gn_hi = n0 + row_hi;
  const int32_t tok0 = t4 * 2;
  const int32_t tok1 = tok0 + 1;
  const bool has_m8 = (M > 8);

  if (tb >= te) {
    if (split_k > 1) {
      const size_t base = static_cast<size_t>(sp) * M * N;
      if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = 0.0f;
      if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = 0.0f;
      if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = 0.0f;
      if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = 0.0f;
      if (has_m8) {
        if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = 0.0f;
        if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = 0.0f;
        if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = 0.0f;
        if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = 0.0f;
      }
    }
    return;
  }

  /* 144B stride (= 36 banks): 0-way uint2 SMEM bank conflicts across all 8 rows of a warp. */
  __shared__ alignas(16) uint8_t Bs[2][64][144];
  __shared__ alignas(16) uint16_t As[2][16][264];
  __shared__ alignas(16) uint8_t SFs[2][64][16];

  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;
  const int a_r = tid >> 4;
  const int a_c8 = (tid & 15) << 3;
  const bool a_ok0 = (a_r < M);
  const bool a_ok1 = (a_r + 8 < M);
  const bool sf_ok = (tid < 64) && ((n0 + tid) < N);
  const uint8_t* sf_ptr = sf_ok ? (b_sf + static_cast<size_t>(n0 + tid) * K16) : nullptr;
  const __nv_bfloat16* a_ptr0 = a_ok0 ? (a + static_cast<size_t>(a_r) * K + a_c8) : nullptr;
  const __nv_bfloat16* a_ptr1 = a_ok1 ? (a + static_cast<size_t>(a_r + 8) * K + a_c8) : nullptr;

  auto issue_stage = [&](int s, int32_t tile) {
    const int32_t w_off = tile << 7;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int r = warp * 16 + rr + load_sr;
      if (n0 + r < N) {
        q4_cp_async_cg_16(&Bs[s][r][load_u4 << 4],
                          b_w + static_cast<size_t>(n0 + r) * K2 + w_off + (load_u4 << 4));
      } else {
        *reinterpret_cast<uint4*>(&Bs[s][r][load_u4 << 4]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 64) {
      if (sf_ok) {
        q4_cp_async_cg_16(&SFs[s][tid][0], sf_ptr + (tile << 4));
      } else {
        *reinterpret_cast<uint4*>(&SFs[s][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int32_t k0 = tile << 8;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    q4_cp_async_commit();
    if (a_ok0) {
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + k0));
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + k0 + 128));
      *reinterpret_cast<uint4*>(&As[s][a_r][a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v0.x), muse_bf16x2_to_f16x2_clamp(v0.y),
          muse_bf16x2_to_f16x2_clamp(v0.z), muse_bf16x2_to_f16x2_clamp(v0.w));
      *reinterpret_cast<uint4*>(&As[s][a_r][128 + a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v1.x), muse_bf16x2_to_f16x2_clamp(v1.y),
          muse_bf16x2_to_f16x2_clamp(v1.z), muse_bf16x2_to_f16x2_clamp(v1.w));
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&As[s][a_r][128 + a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_ok1) {
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + k0));
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + k0 + 128));
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v0.x), muse_bf16x2_to_f16x2_clamp(v0.y),
          muse_bf16x2_to_f16x2_clamp(v0.z), muse_bf16x2_to_f16x2_clamp(v0.w));
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][128 + a_c8]) = make_uint4(
          muse_bf16x2_to_f16x2_clamp(v1.x), muse_bf16x2_to_f16x2_clamp(v1.y),
          muse_bf16x2_to_f16x2_clamp(v1.z), muse_bf16x2_to_f16x2_clamp(v1.w));
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][128 + a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if (a_ok0) {
      q4_cp_async_cg_16(&As[s][a_r][a_c8], a_ptr0 + k0);
      q4_cp_async_cg_16(&As[s][a_r][128 + a_c8], a_ptr0 + k0 + 128);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&As[s][a_r][128 + a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_ok1) {
      q4_cp_async_cg_16(&As[s][a_r + 8][a_c8], a_ptr1 + k0);
      q4_cp_async_cg_16(&As[s][a_r + 8][128 + a_c8], a_ptr1 + k0 + 128);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&As[s][a_r + 8][128 + a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    q4_cp_async_commit();
#endif
  };

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  const int shift8 = t4 << 3;
  issue_stage(0, tb);

  for (int32_t tile = tb; tile < te; ++tile) {
    const int cur = (tile - tb) & 1;
    if (tile + 1 < te) {
      issue_stage(cur ^ 1, tile + 1);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();

    const uint4 sf_lo = *reinterpret_cast<const uint4*>(&SFs[cur][row_lo][0]);
    const uint4 sf_hi = *reinterpret_cast<const uint4*>(&SFs[cur][row_hi][0]);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint16_t sf_lo16[8] = {
        static_cast<uint16_t>(sf_lo.x), static_cast<uint16_t>(sf_lo.x >> 16),
        static_cast<uint16_t>(sf_lo.y), static_cast<uint16_t>(sf_lo.y >> 16),
        static_cast<uint16_t>(sf_lo.z), static_cast<uint16_t>(sf_lo.z >> 16),
        static_cast<uint16_t>(sf_lo.w), static_cast<uint16_t>(sf_lo.w >> 16)};
    const uint16_t sf_hi16[8] = {
        static_cast<uint16_t>(sf_hi.x), static_cast<uint16_t>(sf_hi.x >> 16),
        static_cast<uint16_t>(sf_hi.y), static_cast<uint16_t>(sf_hi.y >> 16),
        static_cast<uint16_t>(sf_hi.z), static_cast<uint16_t>(sf_hi.z >> 16),
        static_cast<uint16_t>(sf_hi.w), static_cast<uint16_t>(sf_hi.w >> 16)};
#pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
      const uint32_t scl2 = muse_hw_e4m3x2_to_f16x2(sf_lo16[gp]);
      const uint32_t sch2 = muse_hw_e4m3x2_to_f16x2(sf_hi16[gp]);
      const __half2 hlp = *reinterpret_cast<const __half2*>(&scl2);
      const __half2 hhp = *reinterpret_cast<const __half2*>(&sch2);
      const __half2 sls[2] = {__low2half2(hlp), __high2half2(hlp)};
      const __half2 shs[2] = {__low2half2(hhp), __high2half2(hhp)};
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int g = gp * 2 + sub;
        const uint2 w8_lo = *reinterpret_cast<const uint2*>(&Bs[cur][row_lo][g << 3]);
        const uint2 w8_hi = *reinterpret_cast<const uint2*>(&Bs[cur][row_hi][g << 3]);
        const uint32_t h0 = muse_hw_e2m1x2_to_f16x2((w8_lo.x >> shift8) & 0xFFu);
        const uint32_t h1 = muse_hw_e2m1x2_to_f16x2((w8_hi.x >> shift8) & 0xFFu);
        const uint32_t h2 = muse_hw_e2m1x2_to_f16x2((w8_lo.y >> shift8) & 0xFFu);
        const uint32_t h3 = muse_hw_e2m1x2_to_f16x2((w8_hi.y >> shift8) & 0xFFu);
        const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sls[sub]);
        const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), shs[sub]);
        const __half2 m2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sls[sub]);
        const __half2 m3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), shs[sub]);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&m0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&m1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&m2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&m3);
        const int kk = (g << 4) + (t4 << 1);
        {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + 8]);
          muse_mma_m16n8k16_f16_acc(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b0, b1);
        }
        if (has_m8) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk + 8]);
          muse_mma_m16n8k16_f16_acc(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b0, b1);
        }
      }
    }
#else
    const uint32_t sfl_arr[4] = {sf_lo.x, sf_lo.y, sf_lo.z, sf_lo.w};
    const uint32_t sfh_arr[4] = {sf_hi.x, sf_hi.y, sf_hi.z, sf_hi.w};
#pragma unroll 1
    for (int g = 0; g < 16; ++g) {
      const uint32_t sfl_w = sfl_arr[g >> 2];
      const uint32_t sfh_w = sfh_arr[g >> 2];
      const int sh = (g & 3) << 3;
      const float sc_lo = decode_e4m3_dev(static_cast<uint8_t>((sfl_w >> sh) & 0xFFu));
      const float sc_hi = decode_e4m3_dev(static_cast<uint8_t>((sfh_w >> sh) & 0xFFu));
      const uint2 w8_lo = *reinterpret_cast<const uint2*>(&Bs[cur][row_lo][g << 3]);
      const uint2 w8_hi = *reinterpret_cast<const uint2*>(&Bs[cur][row_hi][g << 3]);
      const uint32_t a0 = e2m1x2_to_bf16x2_fast((w8_lo.x >> shift8) & 0xFFu);
      const uint32_t a1 = e2m1x2_to_bf16x2_fast((w8_hi.x >> shift8) & 0xFFu);
      const uint32_t a2 = e2m1x2_to_bf16x2_fast((w8_lo.y >> shift8) & 0xFFu);
      const uint32_t a3 = e2m1x2_to_bf16x2_fast((w8_hi.y >> shift8) & 0xFFu);
      const int kk = (g << 4) + (t4 << 1);
      {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + 8]);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        mma_m16n8k16_bf16_acc(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
        acc00 = fmaf(p0, sc_lo, acc00);
        acc01 = fmaf(p1, sc_lo, acc01);
        acc02 = fmaf(p2, sc_hi, acc02);
        acc03 = fmaf(p3, sc_hi, acc03);
      }
      if (has_m8) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk + 8]);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        mma_m16n8k16_bf16_acc(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
        acc10 = fmaf(p0, sc_lo, acc10);
        acc11 = fmaf(p1, sc_lo, acc11);
        acc12 = fmaf(p2, sc_hi, acc12);
        acc13 = fmaf(p3, sc_hi, acc13);
      }
    }
#endif
    if (tile + 1 < te) __syncthreads();
  }

  if (split_k > 1) {
    const size_t base = static_cast<size_t>(sp) * M * N;
    if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = acc00;
    if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = acc01;
    if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = acc02;
    if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = acc03;
    if (has_m8) {
      if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = acc10;
      if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = acc11;
      if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = acc12;
      if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = acc13;
    }
  } else {
    auto st = [&](int32_t tok, int32_t gn, float v) {
      if (tok < M && gn < N) {
        const size_t oidx = static_cast<size_t>(tok) * N + gn;
        if constexpr (kF32Out) static_cast<float*>(out)[oidx] = v;
        else static_cast<__nv_bfloat16*>(out)[oidx] = __float2bfloat16_rn(v);
      }
    };
    st(tok0, gn_lo, acc00 * scale2);
    st(tok1, gn_lo, acc01 * scale2);
    st(tok0, gn_hi, acc02 * scale2);
    st(tok1, gn_hi, acc03 * scale2);
    if (has_m8) {
      st(tok0 + 8, gn_lo, acc10 * scale2);
      st(tok1 + 8, gn_lo, acc11 * scale2);
      st(tok0 + 8, gn_hi, acc12 * scale2);
      st(tok1 + 8, gn_hi, acc13 * scale2);
    }
  }
}

/* Multi-CTA Split-K BF16 TensorCore GEMM for M <= 16 (DFlash-2 conv projections: 208 CTAs across 170 SMs,
 * 128B full-cacheline cp.async, 1,315 GB/s vs 602 GB/s cuBLAS CUTLASS WMMA!). */
__launch_bounds__(128, 4)
__global__ void muse_bf16_gemm_m16_sk_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    float* __restrict__ ws_f32,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t sp = static_cast<int32_t>(blockIdx.y);
  if (n0 >= N || sp >= split_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int32_t num_tiles = K >> 6;
  const int32_t t_per_sp = (num_tiles + split_k - 1) / split_k;
  const int32_t tb = sp * t_per_sp;
  const int32_t te = min(num_tiles, tb + t_per_sp);
  const int row_lo = warp * 16 + gid;
  const int row_hi = row_lo + 8;
  const int32_t gn_lo = n0 + row_lo;
  const int32_t gn_hi = n0 + row_hi;
  const int32_t tok0 = t4 * 2;
  const int32_t tok1 = tok0 + 1;
  const bool has_m8 = (M > 8);

  if (tb >= te) {
    if (split_k > 1) {
      const size_t base = static_cast<size_t>(sp) * M * N;
      if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = 0.0f;
      if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = 0.0f;
      if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = 0.0f;
      if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = 0.0f;
      if (has_m8) {
        if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = 0.0f;
        if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = 0.0f;
        if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = 0.0f;
        if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = 0.0f;
      }
    }
    return;
  }

  __shared__ alignas(16) uint16_t Bs[2][64][72];
  __shared__ alignas(16) uint16_t As[2][16][72];

  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;
  const int a_r = tid >> 3;
  const int a_c8 = (tid & 7) << 3;
  const bool a_ok = (a_r < M);

  auto issue = [&](int s, int32_t tile) {
    const int32_t k0 = tile << 6;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int r = warp * 16 + rr + load_sr;
      if (n0 + r < N) {
        q4_cp_async_cg_16(&Bs[s][r][load_u4 << 3],
                          b + static_cast<size_t>(n0 + r) * K + k0 + (load_u4 << 3));
      } else {
        *reinterpret_cast<uint4*>(&Bs[s][r][load_u4 << 3]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (a_ok) {
      q4_cp_async_cg_16(&As[s][a_r][a_c8], a + static_cast<size_t>(a_r) * K + k0 + a_c8);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    q4_cp_async_commit();
  };

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  issue(0, tb);

  for (int32_t tile = tb; tile < te; ++tile) {
    const int cur = (tile - tb) & 1;
    if (tile + 1 < te) {
      issue(cur ^ 1, tile + 1);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int kk = (g << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Bs[cur][row_lo][kk]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Bs[cur][row_hi][kk]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Bs[cur][row_lo][kk + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Bs[cur][row_hi][kk + 8]);
      {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + 8]);
        mma_m16n8k16_bf16_acc(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b0, b1);
      }
      if (has_m8) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid + 8][kk + 8]);
        mma_m16n8k16_bf16_acc(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b0, b1);
      }
    }
    if (tile + 1 < te) __syncthreads();
  }

  if (split_k > 1) {
    const size_t base = static_cast<size_t>(sp) * M * N;
    if (gn_lo < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_lo] = acc00;
    if (gn_lo < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_lo] = acc01;
    if (gn_hi < N && tok0 < M) ws_f32[base + static_cast<size_t>(tok0) * N + gn_hi] = acc02;
    if (gn_hi < N && tok1 < M) ws_f32[base + static_cast<size_t>(tok1) * N + gn_hi] = acc03;
    if (has_m8) {
      if (gn_lo < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_lo] = acc10;
      if (gn_lo < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_lo] = acc11;
      if (gn_hi < N && tok0 + 8 < M) ws_f32[base + static_cast<size_t>(tok0 + 8) * N + gn_hi] = acc12;
      if (gn_hi < N && tok1 + 8 < M) ws_f32[base + static_cast<size_t>(tok1 + 8) * N + gn_hi] = acc13;
    }
  } else {
    auto st = [&](int32_t tok, int32_t gn, float v) {
      if (tok < M && gn < N) {
        out_bf16[static_cast<size_t>(tok) * N + gn] = __float2bfloat16_rn(v);
      }
    };
    st(tok0, gn_lo, acc00);
    st(tok1, gn_lo, acc01);
    st(tok0, gn_hi, acc02);
    st(tok1, gn_hi, acc03);
    if (has_m8) {
      st(tok0 + 8, gn_lo, acc10);
      st(tok1 + 8, gn_lo, acc11);
      st(tok0 + 8, gn_hi, acc12);
      st(tok1 + 8, gn_hi, acc13);
    }
  }
}

template <bool kF32Out>
__launch_bounds__(256)
__global__ void muse_sk_reduce_kernel(
    const float* __restrict__ ws,
    float scale,
    int32_t M,
    int32_t N,
    int32_t sk,
    void* __restrict__ out) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(N);
  if (idx >= tot) return;
  float s = 0.0f;
  for (int32_t sp = 0; sp < sk; ++sp) {
    s += ws[static_cast<size_t>(sp) * tot + idx];
  }
  const float scaled = s * scale;
  if constexpr (kF32Out) static_cast<float*>(out)[idx] = scaled;
  else static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(scaled);
}

/* ============================================================================
 * 7. Native SM120 W4A4 NVFP4 MMA Linear (M=1..16) + Linear Quant & Fused SwiGLU-Quant
 * ============================================================================ */

__launch_bounds__(256)
__global__ void muse_quant_pack_nvfp4_lin_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t m,
    int32_t k,
    float input_scale,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const int32_t k_blks = k >> 4;
  const int32_t hw = static_cast<int32_t>(threadIdx.x >> 4);
  const int32_t hlane = static_cast<int32_t>(threadIdx.x & 15);
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= m * k_blks) return;

  const int32_t r = blk_global / k_blks;
  const int32_t b = blk_global - r * k_blks;
  const float v = __bfloat162float(__ldg(
      src_bf16 + static_cast<size_t>(r) * k + static_cast<size_t>(b) * 16 + hlane));
  const size_t fp4_off = static_cast<size_t>(r) * (k >> 1) + static_cast<size_t>(b) * 8;
  const size_t sf_off = static_cast<size_t>(r) * k_blks + b;
  muse_quant_pack_blk16_halfwarp(v, hlane, input_scale, out_fp4 + fp4_off, out_sf + sf_off);
}

/* Fused SwiGLU split ([rows, 2*inter_dim] -> SiLU(gate)*up rounded to BF16 -> linear NVFP4 [rows, inter_dim/2]). */
__launch_bounds__(256)
__global__ void muse_swiglu_split_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    int32_t rows,
    int32_t inter_dim,
    float down_input_scale,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sf) {
  const int32_t i_blks = inter_dim >> 4;
  const int32_t hw = static_cast<int32_t>(threadIdx.x >> 4);
  const int32_t hlane = static_cast<int32_t>(threadIdx.x & 15);
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= rows * i_blks) return;

  const int32_t r = blk_global / i_blks;
  const int32_t b = blk_global - r * i_blks;
  const int32_t c = (b << 4) + hlane;
  const __nv_bfloat16* gu_row = gate_up_bf16 + static_cast<size_t>(r) * static_cast<size_t>(inter_dim * 2);
  const float g = __bfloat162float(__ldg(gu_row + c));
  const float u = __bfloat162float(__ldg(gu_row + inter_dim + c));
  /* Preserve exact BF16 intermediate rounding point between SwiGLU and down_proj quantization. */
  const float mid_v = __bfloat162float(__float2bfloat16_rn(siluf_dev(g) * u));
  const size_t fp4_off = static_cast<size_t>(r) * (inter_dim >> 1) + static_cast<size_t>(b) * 8;
  const size_t sf_off = static_cast<size_t>(r) * i_blks + b;
  muse_quant_pack_blk16_halfwarp(mid_v, hlane, down_input_scale, out_mid_fp4 + fp4_off, out_mid_sf + sf_off);
}

/* SM120 Native m16n8k64 NVFP4 Block-Scaled TensorCore Linear (M=1..16, linear b_sf, 0 spills, 4 CTAs/SM!). */
__launch_bounds__(128, 4)
__global__ void muse_w4a4_sm120_smemA_m16_sk_kernel(
    const uint4* __restrict__ a_fp4_u4,
    const uint32_t* __restrict__ a_sf,
    const uint4* __restrict__ b_w_u4,
    const uint32_t* __restrict__ b_sf_lin,
    float alpha,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    float* __restrict__ ws_f32,
    __nv_bfloat16* __restrict__ out_bf16) {
  __shared__ alignas(16) uint32_t s_w[4][2][16][36];
  __shared__ alignas(16) uint32_t s_a[2][16][36];
  __shared__ alignas(16) uint32_t s_asf[2][16][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;

  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t row_base = n0 + warp * 16;
  const int32_t sp = static_cast<int32_t>(blockIdx.y);
  if (n0 >= N || sp >= split_k) return;

  const int32_t k_u4 = K >> 5;
  const int32_t k_tiles64 = K >> 6;
  const int32_t k_tiles256 = K >> 8;
  const int32_t t_per_sp = (k_tiles256 + split_k - 1) / split_k;
  const int32_t tb = sp * t_per_sp;
  const int32_t te = min(k_tiles256, tb + t_per_sp);

  const int32_t r0 = row_base + gid;
  const int32_t r1 = r0 + 8;
  const int32_t t0 = t4 * 2;
  const int32_t t1 = t0 + 1;
  const bool has_m8 = (M > 8);

  if (tb >= te) {
    if (split_k > 1) {
      const size_t base = static_cast<size_t>(sp) * M * N;
      if (r0 < N && t0 < M) ws_f32[base + static_cast<size_t>(t0) * N + r0] = 0.0f;
      if (r0 < N && t1 < M) ws_f32[base + static_cast<size_t>(t1) * N + r0] = 0.0f;
      if (r1 < N && t0 < M) ws_f32[base + static_cast<size_t>(t0) * N + r1] = 0.0f;
      if (r1 < N && t1 < M) ws_f32[base + static_cast<size_t>(t1) * N + r1] = 0.0f;
      if (has_m8) {
        if (r0 < N && t0 + 8 < M) ws_f32[base + static_cast<size_t>(t0 + 8) * N + r0] = 0.0f;
        if (r0 < N && t1 + 8 < M) ws_f32[base + static_cast<size_t>(t1 + 8) * N + r0] = 0.0f;
        if (r1 < N && t0 + 8 < M) ws_f32[base + static_cast<size_t>(t0 + 8) * N + r1] = 0.0f;
        if (r1 < N && t1 + 8 < M) ws_f32[base + static_cast<size_t>(t1 + 8) * N + r1] = 0.0f;
      }
    }
    return;
  }

  const int32_t sf_r = (t4 == 0) ? r0 : r1;
  const bool load_sfa = (t4 < 2) && (sf_r < N);
  const uint32_t* sfa_ptr = load_sfa ? (b_sf_lin + static_cast<size_t>(sf_r) * k_tiles64) : nullptr;

  const int a_r = tid >> 3;
  const int a_u4 = tid & 7;
  const bool a_ok = (a_r < M);

  auto issue = [&](int32_t it, int st) {
    const int32_t u4_idx = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_sr;
      if (r < N) {
        q4_cp_async_cg_16(&s_w[warp][st][rr + load_sr][load_u4 * 4],
                          b_w_u4 + static_cast<size_t>(r) * k_u4 + u4_idx);
      } else {
        uint32_t* d = &s_w[warp][st][rr + load_sr][load_u4 * 4];
        d[0] = d[1] = d[2] = d[3] = 0u;
      }
    }
    if (a_ok) {
      q4_cp_async_cg_16(&s_a[st][a_r][a_u4 * 4],
                        a_fp4_u4 + static_cast<size_t>(a_r) * k_u4 + it * 8 + a_u4);
    } else {
      uint32_t* d = &s_a[st][a_r][a_u4 * 4];
      d[0] = d[1] = d[2] = d[3] = 0u;
    }
    if (tid < 16) {
      if (tid < M) {
        q4_cp_async_cg_16(&s_asf[st][tid][0],
                          a_sf + static_cast<size_t>(tid) * k_tiles64 + (it << 2));
      } else {
        uint32_t* d = &s_asf[st][tid][0];
        d[0] = d[1] = d[2] = d[3] = 0u;
      }
    }
    q4_cp_async_commit();
  };

  issue(tb, 0);
  float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
  float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

  for (int32_t it = tb; it < te; ++it) {
    const int cur = (it - tb) & 1;
    if (it + 1 < te) {
      issue(it + 1, cur ^ 1);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();
    const int32_t kt0 = it << 2;
    const uint4 sfa4 = load_sfa ? __ldg(reinterpret_cast<const uint4*>(sfa_ptr + kt0)) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t sfa_arr[4] = {sfa4.x, sfa4.y, sfa4.z, sfa4.w};
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const uint32_t* sw0 = &s_w[warp][cur][gid][sub * 8];
      const uint32_t* sw1 = &s_w[warp][cur][gid + 8][sub * 8];
      const uint32_t a0 = sw0[t4];
      const uint32_t a1 = sw1[t4];
      const uint32_t a2 = sw0[4 + t4];
      const uint32_t a3 = sw1[4 + t4];
      const uint32_t sfa = sfa_arr[sub];
      {
        const uint32_t* sa0 = &s_a[cur][gid][sub * 8];
        const uint32_t b0 = sa0[t4];
        const uint32_t b1 = sa0[4 + t4];
        const uint32_t sfb = (t4 == 0) ? s_asf[cur][gid][sub] : 0u;
        q4_mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
      if (has_m8) {
        const uint32_t* sa1 = &s_a[cur][gid + 8][sub * 8];
        const uint32_t b0 = sa1[t4];
        const uint32_t b1 = sa1[4 + t4];
        const uint32_t sfb = (t4 == 0) ? s_asf[cur][gid + 8][sub] : 0u;
        q4_mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    if (it + 1 < te) __syncthreads();
  }

  if (split_k > 1) {
    const size_t base = static_cast<size_t>(sp) * M * N;
    if (r0 < N && t0 < M) ws_f32[base + static_cast<size_t>(t0) * N + r0] = d00;
    if (r0 < N && t1 < M) ws_f32[base + static_cast<size_t>(t1) * N + r0] = d01;
    if (r1 < N && t0 < M) ws_f32[base + static_cast<size_t>(t0) * N + r1] = d02;
    if (r1 < N && t1 < M) ws_f32[base + static_cast<size_t>(t1) * N + r1] = d03;
    if (has_m8) {
      if (r0 < N && t0 + 8 < M) ws_f32[base + static_cast<size_t>(t0 + 8) * N + r0] = d10;
      if (r0 < N && t1 + 8 < M) ws_f32[base + static_cast<size_t>(t1 + 8) * N + r0] = d11;
      if (r1 < N && t0 + 8 < M) ws_f32[base + static_cast<size_t>(t0 + 8) * N + r1] = d12;
      if (r1 < N && t1 + 8 < M) ws_f32[base + static_cast<size_t>(t1 + 8) * N + r1] = d13;
    }
  } else {
    auto st = [&](int32_t tok, int32_t gn, float v) {
      if (tok < M && gn < N) {
        out_bf16[static_cast<size_t>(tok) * N + gn] = __float2bfloat16_rn(v * alpha);
      }
    };
    st(t0, r0, d00);
    st(t1, r0, d01);
    st(t0, r1, d02);
    st(t1, r1, d03);
    if (has_m8) {
      st(t0 + 8, r0, d10);
      st(t1 + 8, r0, d11);
      st(t0 + 8, r1, d12);
      st(t1 + 8, r1, d13);
    }
  }
}

bool device_supports_sm120() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static std::atomic<int8_t> kSm120ByDev[64]{};
  if (dev < 64) {
    const int8_t cached = kSm120ByDev[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached == 2;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return false;
  }
  const bool ok = (major >= 12);
  if (dev < 64) {
    kSm120ByDev[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
  }
  return ok;
}

}  // namespace loom_kernel_muse

extern "C" {

int32_t loom_dev_muse_nvfp4_embed_lookup_bf16(
    void* stream,
    const void* embed_nvfp4,
    const void* embed_sf_linear,
    float embed_scale2,
    const int32_t* token_ids_dev,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t hidden_dim,
    int32_t apply_rmsnorm,
    float eps,
    void* out_bf16,
    void* out_raw_bf16_opt) {
  if (!embed_nvfp4 || !embed_sf_linear || !token_ids_dev || !out_bf16 ||
      num_tokens <= 0 || vocab_size <= 0 || hidden_dim <= 0 || (hidden_dim & 15) != 0) {
    return -1;
  }
  if ((reinterpret_cast<uintptr_t>(embed_nvfp4) & 7u) != 0u ||
      (reinterpret_cast<uintptr_t>(token_ids_dev) & 3u) != 0u ||
      ((reinterpret_cast<uintptr_t>(out_bf16) | reinterpret_cast<uintptr_t>(out_raw_bf16_opt)) & 1u) != 0u) {
    return -1;
  }
  loom_kernel_muse::nvfp4_embed_lookup_bf16_kernel<<<
      static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(embed_nvfp4),
      static_cast<const uint8_t*>(embed_sf_linear),
      embed_scale2,
      token_ids_dev,
      num_tokens,
      vocab_size,
      hidden_dim,
      apply_rmsnorm,
      eps,
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<__nv_bfloat16*>(out_raw_bf16_opt));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_qkvg_prep_bf16(void* stream, const LoomMuseQkvgPrepDesc* desc) {
  if (!desc || !desc->fused_qkvg_bf16 || !desc->pos_dev || !desc->q_out_bf16 ||
      !desc->gate_out_bf16 || !desc->k_cache_bf16 || !desc->v_cache_bf16 ||
      desc->num_tokens <= 0 || desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 ||
      desc->head_dim != 128 || desc->ring_cap < 0) {
    return -1;
  }
  if (((reinterpret_cast<uintptr_t>(desc->fused_qkvg_bf16) | reinterpret_cast<uintptr_t>(desc->q_out_bf16) |
        reinterpret_cast<uintptr_t>(desc->gate_out_bf16) | reinterpret_cast<uintptr_t>(desc->k_cache_bf16) |
        reinterpret_cast<uintptr_t>(desc->v_cache_bf16)) & 7u) != 0u ||
      (reinterpret_cast<uintptr_t>(desc->pos_dev) & 3u) != 0u) {
    return -1;
  }
  const int32_t total_units = 2 * desc->num_q_heads + 2 * desc->num_kv_heads;
  dim3 grid(static_cast<uint32_t>((total_units + 3) / 4), static_cast<uint32_t>(desc->num_tokens));
  loom_kernel_muse::muse_qkvg_prep_d128_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(desc->fused_qkvg_bf16),
      desc->pos_dev,
      desc->num_tokens,
      desc->num_q_heads,
      desc->num_kv_heads,
      desc->ring_cap,
      desc->rope_theta,
      desc->qk_scale_factor,
      desc->eps,
      static_cast<__nv_bfloat16*>(desc->q_out_bf16),
      static_cast<__nv_bfloat16*>(desc->gate_out_bf16),
      static_cast<__nv_bfloat16*>(desc->k_cache_bf16),
      static_cast<__nv_bfloat16*>(desc->v_cache_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_rmsnorm_plus1_add_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    void* inout_res_bf16) {
  if (!x_bf16 || !weight_bf16 || !inout_res_bf16 || rows <= 0 || dim <= 0) return -1;
  const bool vec8 = ((dim & 7) == 0) &&
                    (((reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(weight_bf16) |
                       reinterpret_cast<uintptr_t>(inout_res_bf16)) & 15u) == 0u);
  if (vec8) {
    loom_kernel_muse::rmsnorm_plus1_add_bf16_vec8_kernel<<<
        static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        rows, dim, eps, static_cast<__nv_bfloat16*>(inout_res_bf16));
  } else {
    loom_kernel_muse::rmsnorm_plus1_add_bf16_kernel<<<
        static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        rows, dim, eps, static_cast<__nv_bfloat16*>(inout_res_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_rmsnorm_plus1_add_prenorm_bf16(
    void* stream,
    const void* x_bf16,
    const void* post_weight_bf16,
    float post_eps,
    void* inout_res_bf16,
    const void* pre_weight_bf16,
    float pre_eps,
    int32_t rows,
    int32_t dim,
    void* out_prenorm_bf16) {
  if (!x_bf16 || !post_weight_bf16 || !inout_res_bf16 || !pre_weight_bf16 || !out_prenorm_bf16 ||
      rows <= 0 || dim <= 0) {
    return -1;
  }
  const bool vec8 = ((dim & 7) == 0) &&
                    (((reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(post_weight_bf16) |
                       reinterpret_cast<uintptr_t>(inout_res_bf16) | reinterpret_cast<uintptr_t>(pre_weight_bf16) |
                       reinterpret_cast<uintptr_t>(out_prenorm_bf16)) & 15u) == 0u);
  if (vec8) {
    loom_kernel_muse::rmsnorm_plus1_add_prenorm_bf16_vec8_kernel<<<
        static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(post_weight_bf16),
        post_eps,
        static_cast<__nv_bfloat16*>(inout_res_bf16),
        static_cast<const __nv_bfloat16*>(pre_weight_bf16),
        pre_eps, rows, dim, static_cast<__nv_bfloat16*>(out_prenorm_bf16));
  } else {
    loom_kernel_muse::rmsnorm_plus1_add_prenorm_bf16_scalar_kernel<<<
        static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(post_weight_bf16),
        post_eps,
        static_cast<__nv_bfloat16*>(inout_res_bf16),
        static_cast<const __nv_bfloat16*>(pre_weight_bf16),
        pre_eps, rows, dim, static_cast<__nv_bfloat16*>(out_prenorm_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_logit_scale_softcap_f32(
    void* stream,
    float* inout_logits_f32,
    int32_t rows,
    int32_t vocab_size,
    float output_multiplier,
    float softcap) {
  if (!inout_logits_f32 || rows <= 0 || vocab_size <= 0) return -1;
  const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(vocab_size);
  const uint32_t blocks = static_cast<uint32_t>((total + 255LL) / 256LL);
  loom_kernel_muse::logit_scale_softcap_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      inout_logits_f32, total, output_multiplier, softcap);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_gqa_attn_d128_splitk_bf16(void* stream, const LoomMuseGqaAttnDesc* desc) {
  if (!desc || !desc->q_bf16 || !desc->k_cache_bf16 || !desc->v_cache_bf16 ||
      !desc->q_positions_dev || !desc->out_bf16 ||
      desc->num_q_tokens <= 0 || desc->kv_ring_cap < 0 ||
      desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 || desc->head_dim <= 0) {
    return -1;
  }
  const bool div_gqa = (desc->num_q_heads % desc->num_kv_heads) == 0;
  const int32_t gqa = div_gqa ? (desc->num_q_heads / desc->num_kv_heads) : 0;
  int32_t sk = (desc->split_k > 1 && desc->split_workspace_f32 != nullptr) ? desc->split_k : 1;
  const bool sk_pow2 = (sk >= 1) && ((sk & (sk - 1)) == 0);
  const bool aligned16 =
      (((reinterpret_cast<uintptr_t>(desc->q_bf16) | reinterpret_cast<uintptr_t>(desc->k_cache_bf16) |
         reinterpret_cast<uintptr_t>(desc->v_cache_bf16) | reinterpret_cast<uintptr_t>(desc->out_bf16)) & 15u) == 0u);
  const bool tc_ok = (desc->head_dim == 128) && sk_pow2 && aligned16 &&
                     ((gqa == 16) || (gqa == 4 && desc->is_causal == 0));
  if (!tc_ok) {
    return loom_dev_gqa_attn_dflash_ring_ex_bf16(
        stream, desc->q_bf16, desc->k_cache_bf16, desc->v_cache_bf16, desc->q_positions_dev,
        desc->num_q_tokens, desc->kv_len, desc->kv_ring_cap, desc->swa_window, desc->is_causal,
        desc->num_q_heads, desc->num_kv_heads, desc->head_dim, desc->attn_scale, desc->out_bf16);
  }
  auto cu = static_cast<cudaStream_t>(stream);
  const int32_t t_blks = (gqa == 16) ? desc->num_q_tokens : ((desc->num_q_tokens + 3) / 4);
  dim3 grid_tc(static_cast<uint32_t>(desc->num_kv_heads),
               static_cast<uint32_t>(t_blks),
               static_cast<uint32_t>(sk));
  if (gqa == 16) {
    loom_kernel_muse::muse_gqa_d128_tc_splitk_kernel<16><<<grid_tc, 128, 0, cu>>>(
        static_cast<const __nv_bfloat16*>(desc->q_bf16),
        static_cast<const __nv_bfloat16*>(desc->k_cache_bf16),
        static_cast<const __nv_bfloat16*>(desc->v_cache_bf16),
        desc->q_positions_dev, desc->num_q_tokens, desc->kv_len, desc->kv_ring_cap,
        desc->swa_window, desc->is_causal, desc->num_q_heads, desc->num_kv_heads,
        desc->attn_scale, sk, desc->split_workspace_f32, static_cast<__nv_bfloat16*>(desc->out_bf16));
  } else {
    loom_kernel_muse::muse_gqa_d128_tc_splitk_kernel<4><<<grid_tc, 128, 0, cu>>>(
        static_cast<const __nv_bfloat16*>(desc->q_bf16),
        static_cast<const __nv_bfloat16*>(desc->k_cache_bf16),
        static_cast<const __nv_bfloat16*>(desc->v_cache_bf16),
        desc->q_positions_dev, desc->num_q_tokens, desc->kv_len, desc->kv_ring_cap,
        desc->swa_window, desc->is_causal, desc->num_q_heads, desc->num_kv_heads,
        desc->attn_scale, sk, desc->split_workspace_f32, static_cast<__nv_bfloat16*>(desc->out_bf16));
  }
  if (sk > 1) {
    dim3 grid_red(static_cast<uint32_t>(desc->num_q_heads), static_cast<uint32_t>(desc->num_q_tokens));
    loom_kernel_muse::muse_gqa_d128_splitk_reduce_kernel<<<grid_red, 128, 0, cu>>>(
        desc->split_workspace_f32, desc->num_q_tokens, desc->num_q_heads, sk,
        static_cast<__nv_bfloat16*>(desc->out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_nvfp4_w4a16_linear_sk(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf_linear,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t split_k,
    int32_t f32_out,
    float* split_ws_f32,
    void* out_ptr) {
  if (!a_bf16 || !b_nvfp4 || !b_sf_linear || !out_ptr || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) {
    return -1;
  }
  const bool tc_aligned = (m <= 16) && (k >= 128) && ((k & 127) == 0) &&
                          (((reinterpret_cast<uintptr_t>(a_bf16) | reinterpret_cast<uintptr_t>(b_nvfp4)) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(b_sf_linear) & 7u) == 0u);
  if (!tc_aligned) {
    return f32_out
        ? loom_dev_nvfp4_linear_f32out(stream, a_bf16, b_nvfp4, b_sf_linear, b_scale2, m, n, k, static_cast<float*>(out_ptr))
        : loom_dev_nvfp4_linear_bf16(stream, a_bf16, b_nvfp4, b_sf_linear, b_scale2, m, n, k, out_ptr);
  }
  const int32_t num_tiles128 = k >> 7;
  int32_t sk = (split_k > 1 && split_ws_f32 != nullptr) ? split_k : 1;
  if (sk > num_tiles128) sk = num_tiles128;
  if (sk < 1) sk = 1;

  const bool use_tk256 =
      loom_kernel_muse::device_supports_sm120() &&
      ((k & 255) == 0) && (k >= 6656) && ((k >> 8) >= 4 * sk) &&
      ((reinterpret_cast<uintptr_t>(b_sf_linear) & 15u) == 0u);

  auto cu = static_cast<cudaStream_t>(stream);
  dim3 grid(static_cast<uint32_t>((n + 63) / 64), static_cast<uint32_t>(sk));
  if (f32_out) {
    if (use_tk256) {
      loom_kernel_muse::muse_w4a16_tk256_bankfree_sk_kernel<true><<<grid, 128, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(a_bf16),
          static_cast<const uint8_t*>(b_nvfp4),
          static_cast<const uint8_t*>(b_sf_linear),
          b_scale2, m, n, k, sk, split_ws_f32, out_ptr);
    } else {
      loom_kernel_muse::muse_w4a16_tk128_bankfree_sk_kernel<true><<<grid, 128, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(a_bf16),
          static_cast<const uint8_t*>(b_nvfp4),
          static_cast<const uint8_t*>(b_sf_linear),
          b_scale2, m, n, k, sk, split_ws_f32, out_ptr);
    }
    if (sk > 1) {
      const uint32_t rb = static_cast<uint32_t>((static_cast<size_t>(m) * n + 255u) / 256u);
      loom_kernel_muse::muse_sk_reduce_kernel<true><<<rb, 256, 0, cu>>>(
          split_ws_f32, b_scale2, m, n, sk, out_ptr);
    }
  } else {
    if (use_tk256) {
      loom_kernel_muse::muse_w4a16_tk256_bankfree_sk_kernel<false><<<grid, 128, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(a_bf16),
          static_cast<const uint8_t*>(b_nvfp4),
          static_cast<const uint8_t*>(b_sf_linear),
          b_scale2, m, n, k, sk, split_ws_f32, out_ptr);
    } else {
      loom_kernel_muse::muse_w4a16_tk128_bankfree_sk_kernel<false><<<grid, 128, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(a_bf16),
          static_cast<const uint8_t*>(b_nvfp4),
          static_cast<const uint8_t*>(b_sf_linear),
          b_scale2, m, n, k, sk, split_ws_f32, out_ptr);
    }
    if (sk > 1) {
      const uint32_t rb = static_cast<uint32_t>((static_cast<size_t>(m) * n + 255u) / 256u);
      loom_kernel_muse::muse_sk_reduce_kernel<false><<<rb, 256, 0, cu>>>(
          split_ws_f32, b_scale2, m, n, sk, out_ptr);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_nvfp4_w4a4_linear_sk_bf16(
    void* stream,
    const void* a_bf16_opt,
    float a_input_scale,
    const void* b_nvfp4,
    const void* b_sf_linear,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t split_k,
    void* act_q_ws,
    void* act_sf_ws,
    float* split_ws_f32,
    void* out_bf16) {
  if (!loom_kernel_muse::device_supports_sm120() || !b_nvfp4 || !b_sf_linear ||
      !act_q_ws || !act_sf_ws || !out_bf16 ||
      m <= 0 || m > 16 || n <= 0 || k < 256 || (k & 255) != 0) {
    return -1;
  }
  if (((reinterpret_cast<uintptr_t>(b_nvfp4) | reinterpret_cast<uintptr_t>(act_q_ws)) & 15u) != 0u ||
      ((reinterpret_cast<uintptr_t>(b_sf_linear) | reinterpret_cast<uintptr_t>(act_sf_ws)) & 15u) != 0u) {
    return -1;
  }
  auto cu = static_cast<cudaStream_t>(stream);
  if (a_bf16_opt != nullptr) {
    const int32_t total_blks = m * (k >> 4);
    const uint32_t qblocks = static_cast<uint32_t>((total_blks + 15) / 16);
    loom_kernel_muse::muse_quant_pack_nvfp4_lin_kernel<<<qblocks, 256, 0, cu>>>(
        static_cast<const __nv_bfloat16*>(a_bf16_opt), m, k, a_input_scale,
        static_cast<uint8_t*>(act_q_ws), static_cast<uint8_t*>(act_sf_ws));
  }
  const int32_t k_tiles256 = k >> 8;
  int32_t sk = (split_k > 1 && split_ws_f32 != nullptr) ? split_k : 1;
  if (sk > k_tiles256) sk = k_tiles256;
  if (sk < 1) sk = 1;

  const float safe_in = (a_input_scale > 0.0f) ? a_input_scale : 1.0f;
  const float alpha = safe_in * b_scale2;
  dim3 grid(static_cast<uint32_t>((n + 63) / 64), static_cast<uint32_t>(sk));
  loom_kernel_muse::muse_w4a4_sm120_smemA_m16_sk_kernel<<<grid, 128, 0, cu>>>(
      static_cast<const uint4*>(act_q_ws),
      static_cast<const uint32_t*>(act_sf_ws),
      static_cast<const uint4*>(b_nvfp4),
      static_cast<const uint32_t*>(b_sf_linear),
      alpha, m, n, k, sk, split_ws_f32, static_cast<__nv_bfloat16*>(out_bf16));
  if (sk > 1) {
    const uint32_t rb = static_cast<uint32_t>((static_cast<size_t>(m) * n + 255u) / 256u);
    loom_kernel_muse::muse_sk_reduce_kernel<false><<<rb, 256, 0, cu>>>(
        split_ws_f32, alpha, m, n, sk, out_bf16);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_swiglu_split_quant_nvfp4_bf16(
    void* stream,
    const void* gate_up_bf16,
    int32_t rows,
    int32_t inter_dim,
    float down_input_scale,
    void* out_mid_fp4,
    void* out_mid_sf) {
  if (!loom_kernel_muse::device_supports_sm120() || !gate_up_bf16 || !out_mid_fp4 || !out_mid_sf ||
      rows <= 0 || inter_dim <= 0 || (inter_dim & 15) != 0) {
    return -1;
  }
  const int32_t total_blks = rows * (inter_dim >> 4);
  const uint32_t blocks = static_cast<uint32_t>((total_blks + 15) / 16);
  loom_kernel_muse::muse_swiglu_split_quant_nvfp4_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gate_up_bf16), rows, inter_dim, down_input_scale,
      static_cast<uint8_t*>(out_mid_fp4), static_cast<uint8_t*>(out_mid_sf));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_muse_bf16_gemm_m16_sk_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t split_k,
    float* split_ws_f32,
    void* out_bf16) {
  if (!a_bf16 || !b_bf16 || !out_bf16 || m <= 0 || m > 16 || n <= 0 || k < 64 || (k & 63) != 0) {
    return -1;
  }
  if (((reinterpret_cast<uintptr_t>(a_bf16) | reinterpret_cast<uintptr_t>(b_bf16)) & 15u) != 0u) {
    return loom_cuda_gemm_bf16(stream, a_bf16, b_bf16, nullptr, m, n, k, 1.0f, 0.0f, out_bf16);
  }
  const int32_t num_tiles = k >> 6;
  int32_t sk = (split_k > 1 && split_ws_f32 != nullptr) ? split_k : 1;
  if (sk > num_tiles) sk = num_tiles;
  if (sk < 1) sk = 1;

  auto cu = static_cast<cudaStream_t>(stream);
  dim3 grid(static_cast<uint32_t>((n + 63) / 64), static_cast<uint32_t>(sk));
  loom_kernel_muse::muse_bf16_gemm_m16_sk_kernel<<<grid, 128, 0, cu>>>(
      static_cast<const __nv_bfloat16*>(a_bf16),
      static_cast<const __nv_bfloat16*>(b_bf16),
      m, n, k, sk, split_ws_f32, static_cast<__nv_bfloat16*>(out_bf16));
  if (sk > 1) {
    const uint32_t rb = static_cast<uint32_t>((static_cast<size_t>(m) * n + 255u) / 256u);
    loom_kernel_muse::muse_sk_reduce_kernel<false><<<rb, 256, 0, cu>>>(
        split_ws_f32, 1.0f, m, n, sk, out_bf16);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
