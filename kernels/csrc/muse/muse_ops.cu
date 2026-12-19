#include "../qwen4/qwen4_common.cuh"
#include "../common/cuda_internal_ops.h"

namespace loom_kernel_muse {

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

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
  /* 4 warps per block; each warp handles one head across [Q(Hq), K(Hkv), V(Hkv), Gate(Hq)]. */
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

  /* Units [0 .. Hq): Q heads; [Hq .. Hq+Hkv): K heads; [Hq+Hkv .. Hq+2*Hkv): V heads; rest: Gate. */
  if (unit < num_q_heads + num_kv_heads) {
    const bool is_q = (unit < num_q_heads);
    const int32_t h = is_q ? unit : (unit - num_q_heads);
    const __nv_bfloat16* src_h = is_q ? (row + static_cast<size_t>(h) * 128)
                                      : (row + static_cast<size_t>(q_dim) + static_cast<size_t>(h) * 128);
    __nv_bfloat16* dst_h = is_q
        ? (q_out + (static_cast<size_t>(t) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(h)) * 128)
        : (k_cache + (static_cast<size_t>(kv_slot) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(h)) * 128);

    /* Each lane owns 2 half-split pairs: (lane, lane+64) and (lane+32, lane+96). */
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

    /* Match PyTorch: qk_norm returns BF16, then Q multiplies by qk_scale_factor (to BF16), then RoPE. */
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
 * 3. Fused Centered RMSNorm (1 + w) + Residual Add (BF16)
 * ============================================================================ */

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
  if (softcap > 0.0f) {
    const float x = fmaxf(-20.0f, fminf(20.0f, v / softcap));
    v = softcap * tanhf(x);
  }
  inout_logits[idx] = v;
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
  loom_kernel_muse::rmsnorm_plus1_add_bf16_kernel<<<
      static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(weight_bf16),
      rows,
      dim,
      eps,
      static_cast<__nv_bfloat16*>(inout_res_bf16));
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
  const uint32_t grid = static_cast<uint32_t>((total + 255LL) / 256LL);
  loom_kernel_muse::logit_scale_softcap_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      inout_logits_f32, total, output_multiplier, softcap);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
