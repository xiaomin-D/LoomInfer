/*
 * Qwen4 SM120 CUDA Kernels: Vision Tower (Qwen3VL/Qwen4 ViT) & 3D Interleaved MRoPE.
 *
 * - 0 register spills, 0 uninitialized uniform registers (cubin-audit clean).
 * - FP32/FP64 trigonometric precision matching LoomInfer's 1D Qwen4 RoPE (0-ULP parity when p0==p1==p2).
 */
#include "qwen4_common.cuh"

#include <cmath>
#include <limits>

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kSqrt2OverPi = 0.79788456080286535588f;

inline int32_t q4v_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

inline uint32_t q4v_capped_blocks(uint64_t total_elems, uint32_t threads) {
  const uint64_t blocks = (total_elems + static_cast<uint64_t>(threads) - 1ULL) / static_cast<uint64_t>(threads);
  return static_cast<uint32_t>(blocks > 65535ULL ? 65535ULL : blocks);
}

/* ============================================================================
 * 1. Qwen4 ViT Fast Bilinear Position Embedding Interpolation + Add
 *
 * Exact match to `Qwen3VLVisionModel.fast_pos_embed_interpolate`:
 *   h_idxs = linspace(0, S - 1, grid_h)
 *   w_idxs = linspace(0, S - 1, grid_w)
 * Patches are stored in `(merged_h, merged_w, merge_y, merge_x)` order.
 * ============================================================================ */
__global__ void vit_add_pos_embed_qwen4_bf16_kernel(
    __nv_bfloat16* __restrict__ inout_patches,
    const __nv_bfloat16* __restrict__ pos_table,
    int32_t num_grid_per_side,
    int32_t grid_h,
    int32_t grid_w,
    int32_t merge_size,
    int32_t hidden_dim) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int64_t num_rows = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (static_cast<int64_t>(row) >= num_rows) return;

  const int32_t mm = merge_size * merge_size;
  const int32_t merged_w = grid_w / merge_size;
  const int32_t blk = row / mm;
  const int32_t sub = row % mm;
  const int32_t mh = blk / merged_w;
  const int32_t mw = blk % merged_w;
  const int32_t sy = sub / merge_size;
  const int32_t sx = sub % merge_size;
  const int32_t r = mh * merge_size + sy;
  const int32_t c = mw * merge_size + sx;

  const double h_idx = (grid_h > 1)
                           ? (static_cast<double>(r) * static_cast<double>(num_grid_per_side - 1) /
                              static_cast<double>(grid_h - 1))
                           : 0.0;
  const double w_idx = (grid_w > 1)
                           ? (static_cast<double>(c) * static_cast<double>(num_grid_per_side - 1) /
                              static_cast<double>(grid_w - 1))
                           : 0.0;

  int32_t y0 = static_cast<int32_t>(floor(h_idx));
  if (y0 < 0) y0 = 0;
  if (y0 >= num_grid_per_side) y0 = num_grid_per_side - 1;
  const int32_t y1 = (y0 + 1 < num_grid_per_side) ? (y0 + 1) : (num_grid_per_side - 1);
  const float dh = static_cast<float>(h_idx - static_cast<double>(y0));

  int32_t x0 = static_cast<int32_t>(floor(w_idx));
  if (x0 < 0) x0 = 0;
  if (x0 >= num_grid_per_side) x0 = num_grid_per_side - 1;
  const int32_t x1 = (x0 + 1 < num_grid_per_side) ? (x0 + 1) : (num_grid_per_side - 1);
  const float dw = static_cast<float>(w_idx - static_cast<double>(x0));

  const float w00 = (1.0f - dh) * (1.0f - dw);
  const float w01 = (1.0f - dh) * dw;
  const float w10 = dh * (1.0f - dw);
  const float w11 = dh * dw;

  const __nv_bfloat16* p00 = pos_table + (static_cast<size_t>(y0) * num_grid_per_side + x0) * hidden_dim;
  const __nv_bfloat16* p01 = pos_table + (static_cast<size_t>(y0) * num_grid_per_side + x1) * hidden_dim;
  const __nv_bfloat16* p10 = pos_table + (static_cast<size_t>(y1) * num_grid_per_side + x0) * hidden_dim;
  const __nv_bfloat16* p11 = pos_table + (static_cast<size_t>(y1) * num_grid_per_side + x1) * hidden_dim;
  __nv_bfloat16* dst = inout_patches + static_cast<size_t>(row) * hidden_dim;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_dim; d += static_cast<int32_t>(blockDim.x)) {
    const float interp =
        fmaf(w00, __bfloat162float(p00[d]),
             fmaf(w01, __bfloat162float(p01[d]),
                  fmaf(w10, __bfloat162float(p10[d]), w11 * __bfloat162float(p11[d]))));
    const float pos_bf16 = __bfloat162float(__float2bfloat16_rn(interp));
    dst[d] = __float2bfloat16_rn(__bfloat162float(dst[d]) + pos_bf16);
  }
}

/* ============================================================================
 * 2. GELU In-Place (Exact erf OR gelu_pytorch_tanh)
 * ============================================================================ */
__global__ void vit_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ inout,
    int64_t num_elems,
    int32_t approx_tanh) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elems; idx += stride) {
    const float x = __bfloat162float(inout[idx]);
    float y = 0.0f;
    if (approx_tanh != 0) {
      const float inner = kSqrt2OverPi * fmaf(0.044715f * x * x, x, x);
      const float clamped = fminf(fmaxf(inner, -20.0f), 20.0f);
      y = 0.5f * x * (1.0f + tanhf(clamped));
    } else {
      const float z = x * kInvSqrt2;
      y = 0.5f * x * ((x < 0.0f) ? erfcf(-z) : (1.0f + erff(z)));
    }
    inout[idx] = __float2bfloat16_rn(y);
  }
}

/* ============================================================================
 * 3. Fused ViT QKV Unbind [N, 3, H, D] + 2D NeoX RoPE on Q and K
 * ============================================================================ */
__global__ void vit_qkv_split_rope2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
  const int32_t half = head_dim >> 1;
  const int64_t total = static_cast<int64_t>(seq_len) * static_cast<int64_t>(num_heads) * static_cast<int64_t>(half);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const size_t hd_stride = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t j = static_cast<int32_t>(idx % half);
    const int64_t nh = idx / half;
    const int32_t n = static_cast<int32_t>(nh / num_heads);
    const int32_t h = static_cast<int32_t>(nh % num_heads);

    const float c = cos_f32[static_cast<size_t>(n) * half + j];
    const float s = sin_f32[static_cast<size_t>(n) * half + j];

    const size_t src_base = static_cast<size_t>(n) * (3ULL * hd_stride);
    const size_t h_off = static_cast<size_t>(h) * head_dim;
    const size_t dst_off = static_cast<size_t>(n) * hd_stride + h_off;

    const __nv_bfloat16* q_in = qkv + src_base + h_off;
    const __nv_bfloat16* k_in = qkv + src_base + hd_stride + h_off;
    const __nv_bfloat16* v_in = qkv + src_base + 2ULL * hd_stride + h_off;

    const float q0 = __bfloat162float(q_in[j]);
    const float q1 = __bfloat162float(q_in[j + half]);
    q_out[dst_off + j] = __float2bfloat16_rn(q0 * c - q1 * s);
    q_out[dst_off + j + half] = __float2bfloat16_rn(q1 * c + q0 * s);

    const float k0 = __bfloat162float(k_in[j]);
    const float k1 = __bfloat162float(k_in[j + half]);
    k_out[dst_off + j] = __float2bfloat16_rn(k0 * c - k1 * s);
    k_out[dst_off + j + half] = __float2bfloat16_rn(k1 * c + k0 * s);

    v_out[dst_off + j] = v_in[j];
    v_out[dst_off + j + half] = v_in[j + half];
  }
}

/* ============================================================================
 * 4. Qwen4 Language-Model 3D Interleaved Partial NeoX RoPE
 * ============================================================================ */
__global__ void rope_neox_partial_mrope_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ mrope_pos3,
    int32_t T,
    int32_t H,
    int32_t D,
    int32_t rot,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float theta) {
  const int32_t half = rot >> 1;
  const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(H) * static_cast<int64_t>(half);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t i = static_cast<int32_t>(idx % half);
    const int64_t th = idx / half;
    const int64_t t = th / H;
    const int64_t h = th % H;
    const int32_t p0 = mrope_pos3[static_cast<size_t>(t) * 3ULL + 0];
    const int32_t p1 = mrope_pos3[static_cast<size_t>(t) * 3ULL + 1];
    const int32_t p2 = mrope_pos3[static_cast<size_t>(t) * 3ULL + 2];
    const int32_t pos = mrope_select_pos(p0, p1, p2, i, mrope_s1, mrope_s2);
    float s, c;
    rope_sincos_f64_nospill(static_cast<double>(pos), theta, i, rot, &s, &c);
    __nv_bfloat16* base = x + (static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                                  static_cast<size_t>(D);
    const float x0 = __bfloat162float(base[i]);
    const float x1 = __bfloat162float(base[i + half]);
    base[i] = __float2bfloat16_rn(x0 * c - x1 * s);
    base[i + half] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
}

/* ============================================================================
 * 5. Fused QSA QKV Prep + RMSNorm(+1) + 3D Interleaved Partial NeoX MRoPE
 * ============================================================================ */
__device__ __forceinline__ void qwen4_head_rmsnorm_plus1_mrope_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t HD,
    int32_t rot,
    int32_t p0,
    int32_t p1,
    int32_t p2,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float theta,
    float eps,
    __nv_bfloat16* __restrict__ dst,
    float* smem_f32,
    __nv_bfloat16* smem_bf) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float sum = 0.0f;
  for (int32_t d = tid; d < HD; d += 256) {
    const float v = __bfloat162float(src[d]);
    sum = fmaf(v, v, sum);
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) smem_f32[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem_f32[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_f32[0] = rsqrtf(v / static_cast<float>(HD) + eps);
  }
  __syncthreads();
  const float inv = smem_f32[0];
  for (int32_t d = tid; d < HD; d += 256) {
    const float w = 1.0f + __bfloat162float(norm_w[d]);
    const __nv_bfloat16 nb = __float2bfloat16_rn(__bfloat162float(src[d]) * inv * w);
    if (d < rot) {
      smem_bf[d] = nb;
    } else {
      dst[d] = nb;
    }
  }
  __syncthreads();
  const int32_t half = rot >> 1;
  if (tid < half) {
    const int32_t pos = mrope_select_pos(p0, p1, p2, tid, mrope_s1, mrope_s2);
    float s, c;
    rope_sincos_f64_nospill(static_cast<double>(pos), theta, tid, rot, &s, &c);
    const float x0 = __bfloat162float(smem_bf[tid]);
    const float x1 = __bfloat162float(smem_bf[tid + half]);
    dst[tid] = __float2bfloat16_rn(x0 * c - x1 * s);
    dst[tid + half] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
}

__launch_bounds__(256)
__global__ void qsa_qkv_prep_mrope_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ mrope_pos3_dev,
    const int32_t* __restrict__ slot_map_opt,
    int32_t Hq,
    int32_t Hkv,
    int32_t HD,
    int32_t rot,
    int32_t mrope_s1,
    int32_t mrope_s2,
    int32_t idx_q_dim,
    int32_t idx_d,
    float rope_theta,
    float eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ idx_qk_out_opt,
    __nv_bfloat16* __restrict__ idx_k_raw_dst_opt) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t Q_DIM = Hq * HD;
  const int32_t QG_DIM = 2 * Q_DIM;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t IDX_QK_DIM = idx_q_dim + idx_d;
  const int32_t ALL_QSA = QG_DIM + 2 * KV_DIM + IDX_QK_DIM;
  const __nv_bfloat16* row = fused + static_cast<size_t>(t) * ALL_QSA;

  __shared__ float smem_f32[8];
  __shared__ __nv_bfloat16 smem_bf[256];

  if (bid < Hq) {
    const int32_t h = bid;
    const __nv_bfloat16* q_src = row + static_cast<size_t>(h) * (2 * HD);
    const __nv_bfloat16* g_src = q_src + HD;
    __nv_bfloat16* g_dst = gate_out + (static_cast<size_t>(t) * Hq + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) g_dst[d] = g_src[d];
    __nv_bfloat16* q_dst = q_out + (static_cast<size_t>(t) * Hq + h) * HD;
    const int32_t p0 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 0];
    const int32_t p1 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 1];
    const int32_t p2 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 2];
    qwen4_head_rmsnorm_plus1_mrope_bf16(q_src, q_norm_w, HD, rot, p0, p1, p2, mrope_s1, mrope_s2,
                                        rope_theta, eps, q_dst, smem_f32, smem_bf);
  } else if (bid < Hq + Hkv) {
    const int32_t h = bid - Hq;
    const __nv_bfloat16* k_src = row + QG_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* k_dst = k_out + (static_cast<size_t>(t) * Hkv + h) * HD;
    const int32_t p0 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 0];
    const int32_t p1 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 1];
    const int32_t p2 = mrope_pos3_dev[static_cast<size_t>(t) * 3ULL + 2];
    qwen4_head_rmsnorm_plus1_mrope_bf16(k_src, k_norm_w, HD, rot, p0, p1, p2, mrope_s1, mrope_s2,
                                        rope_theta, eps, k_dst, smem_f32, smem_bf);
  } else if (bid < Hq + 2 * Hkv) {
    const int32_t h = bid - Hq - Hkv;
    const __nv_bfloat16* v_src = row + QG_DIM + KV_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* v_dst = v_out + (static_cast<size_t>(t) * Hkv + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) v_dst[d] = v_src[d];
  } else {
    const int32_t c = (bid - Hq - 2 * Hkv) * 256 + tid;
    if (c < IDX_QK_DIM) {
      const __nv_bfloat16 val = row[QG_DIM + 2 * KV_DIM + c];
      if (idx_qk_out_opt != nullptr) {
        idx_qk_out_opt[static_cast<size_t>(t) * IDX_QK_DIM + c] = val;
      }
      if (idx_k_raw_dst_opt != nullptr && slot_map_opt != nullptr && c >= idx_q_dim) {
        const int32_t slot = slot_map_opt[t];
        if (slot >= 0) {
          idx_k_raw_dst_opt[static_cast<size_t>(slot) * idx_d + (c - idx_q_dim)] = val;
        }
      }
    }
  }
}

/* ============================================================================
 * 6. QSA Indexer Group Compression (Contiguous & V2 Paged) with 3D MRoPE
 * ============================================================================ */
__device__ __forceinline__ void qsa_compress_group_mrope_body_dev(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int32_t raw_tok0,
    int32_t grp_slot,
    int32_t p0,
    int32_t p1,
    int32_t p2,
    int32_t R,
    int32_t D,
    int32_t rot,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float theta,
    float eps,
    __nv_bfloat16* __restrict__ idx_k_grp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float pooled = 0.0f;
  if (tid < D) {
    float sum = 0.0f;
    for (int32_t r = 0; r < R; ++r) {
      sum += __bfloat162float(idx_k_raw[static_cast<size_t>(raw_tok0 + r) * D + tid]);
    }
    pooled = __bfloat162float(__float2bfloat16_rn(sum / static_cast<float>(R)));
  }

  __shared__ float sm_sq[8];
  __shared__ float s_normed[256];
  const float wsq = warp_reduce_sum(pooled * pooled);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0 && warp < 8) sm_sq[warp] = wsq;
  __syncthreads();
  const int nwarps = (D + 31) >> 5;
  float tot_sq = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot_sq += sm_sq[w];
  float normed = 0.0f;
  if (tid < D) {
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);
    normed = __bfloat162float(__float2bfloat16_rn(pooled * inv * (1.0f + __bfloat162float(k_norm_w[tid]))));
    s_normed[tid] = normed;
  }
  __syncthreads();

  if (tid < D) {
    float out_v = normed;
    const int32_t half_r = rot >> 1;
    if (tid < rot) {
      const int32_t i = (tid < half_r) ? tid : (tid - half_r);
      const int32_t pos = mrope_select_pos(p0, p1, p2, i, mrope_s1, mrope_s2);
      float s, c;
      rope_sincos_f64_nospill(static_cast<double>(pos), theta, i, rot, &s, &c);
      const float x0 = s_normed[i];
      const float x1 = s_normed[i + half_r];
      out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    idx_k_grp[static_cast<size_t>(grp_slot) * D + tid] = __float2bfloat16_rn(out_v);
  }
}

__global__ void qsa_compress_groups_mrope_bf16_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ grp_mrope_pos3,
    int32_t g0,
    int32_t ng,
    int32_t R,
    int32_t D,
    int32_t rot,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float theta,
    float eps,
    int32_t raw_ring_cap,
    __nv_bfloat16* __restrict__ idx_k_grp) {
  const int32_t gi = static_cast<int32_t>(blockIdx.x);
  if (gi >= ng) return;
  const int32_t g = g0 + gi;
  const int32_t raw_tok0 = (raw_ring_cap > 0) ? ((g * R) % raw_ring_cap) : (g * R);
  const int32_t p0 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 0];
  const int32_t p1 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 1];
  const int32_t p2 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 2];
  qsa_compress_group_mrope_body_dev(idx_k_raw, k_norm_w, raw_tok0, g, p0, p1, p2,
                                    R, D, rot, mrope_s1, mrope_s2, theta, eps, idx_k_grp);
}

__launch_bounds__(256)
__global__ void qsa_compress_groups_paged_mrope_bf16_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw_pool,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ grp_mrope_pos3,
    int32_t g0,
    int32_t ng,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t R,
    int32_t D,
    int32_t rot,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float theta,
    float eps,
    __nv_bfloat16* __restrict__ idx_k_grp_pool) {
  const int32_t gi = static_cast<int32_t>(blockIdx.x);
  if (gi >= ng) return;
  const int32_t g = g0 + gi;
  const int32_t req = req_slots[0];
  const int32_t gpp = page_size / R;
  const int32_t* pt_row = req_page_table + static_cast<size_t>(req) * max_pages_per_seq;
  const int32_t phys_p = __ldg(pt_row + (g / gpp));
  const int32_t g_in_p = g % gpp;
  const int32_t p0 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 0];
  const int32_t p1 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 1];
  const int32_t p2 = grp_mrope_pos3[static_cast<size_t>(gi) * 3ULL + 2];
  qsa_compress_group_mrope_body_dev(idx_k_raw_pool, k_norm_w, phys_p * page_size + g_in_p * R,
                                    phys_p * gpp + g_in_p, p0, p1, p2,
                                    R, D, rot, mrope_s1, mrope_s2, theta, eps, idx_k_grp_pool);
}

}  // namespace

extern "C" {

int32_t loom_dev_vit_add_pos_embed_qwen4_bf16(
    void* stream, void* inout_patches_bf16, const void* pos_embed_table_bf16,
    int32_t num_grid_per_side, int32_t grid_h, int32_t grid_w, int32_t merge_size, int32_t hidden_dim) {
  if (!inout_patches_bf16 || !pos_embed_table_bf16 ||
      num_grid_per_side <= 0 || grid_h <= 0 || grid_w <= 0 || merge_size <= 0 ||
      (grid_h % merge_size) != 0 || (grid_w % merge_size) != 0 || hidden_dim <= 0) {
    return -1;
  }
  const uint64_t num_rows = static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
  if (num_rows > static_cast<uint64_t>(INT32_MAX)) return -1;
  vit_add_pos_embed_qwen4_bf16_kernel<<<static_cast<uint32_t>(num_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_patches_bf16),
      static_cast<const __nv_bfloat16*>(pos_embed_table_bf16),
      num_grid_per_side, grid_h, grid_w, merge_size, hidden_dim);
  return q4v_last_err();
}

int32_t loom_dev_vit_gelu_bf16(void* stream, void* inout_bf16, int64_t num_elems, int32_t approx_tanh) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!inout_bf16) return -1;
  const uint32_t blocks = q4v_capped_blocks(static_cast<uint64_t>(num_elems), 256u);
  vit_gelu_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_bf16), num_elems, approx_tanh);
  return q4v_last_err();
}

int32_t loom_dev_vit_qkv_split_rope2d_bf16(
    void* stream, const void* qkv_bf16, const float* cos_f32, const float* sin_f32,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    void* q_out_bf16, void* k_out_bf16, void* v_out_bf16) {
  if (seq_len < 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return -1;
  if (seq_len == 0) return 0;
  if (!qkv_bf16 || !cos_f32 || !sin_f32 || !q_out_bf16 || !k_out_bf16 || !v_out_bf16) return -1;
  const uint64_t total = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(num_heads) *
                         static_cast<uint64_t>(head_dim >> 1);
  const uint32_t blocks = q4v_capped_blocks(total, 256u);
  vit_qkv_split_rope2d_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), cos_f32, sin_f32,
      seq_len, num_heads, head_dim,
      static_cast<__nv_bfloat16*>(q_out_bf16),
      static_cast<__nv_bfloat16*>(k_out_bf16),
      static_cast<__nv_bfloat16*>(v_out_bf16));
  return q4v_last_err();
}

int32_t loom_dev_rope_neox_partial_mrope_bf16(
    void* stream, void* x_bf16, const int32_t* mrope_pos3_dev,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, int32_t rotary_dim,
    int32_t mrope_s1, int32_t mrope_s2, float rope_theta) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
      (rotary_dim & 1) != 0 || rotary_dim > head_dim || mrope_s1 < 0 || mrope_s2 < 0) {
    return -1;
  }
  if (num_tokens == 0) return 0;
  if (!x_bf16 || !mrope_pos3_dev) return -1;
  const uint64_t total = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(num_heads) *
                         static_cast<uint64_t>(rotary_dim >> 1);
  const uint32_t blocks = q4v_capped_blocks(total, 256u);
  rope_neox_partial_mrope_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(x_bf16), mrope_pos3_dev,
      num_tokens, num_heads, head_dim, rotary_dim, mrope_s1, mrope_s2, rope_theta);
  return q4v_last_err();
}

int32_t loom_dev_qsa_qkv_prep_mrope_bf16(void* stream, const LoomQkvPrepMropeDesc* d) {
  if (!d || !d->fused_bf16 || !d->q_norm_w_bf16 || !d->k_norm_w_bf16 || !d->mrope_pos3_dev ||
      !d->q_out_bf16 || !d->gate_out_bf16 || !d->k_out_bf16 || !d->v_out_bf16 ||
      d->num_tokens < 0 || d->num_tokens > 65535 || d->num_q_heads <= 0 || d->num_kv_heads <= 0 ||
      d->head_dim <= 0 || d->rotary_dim <= 0 || d->rotary_dim > 256 ||
      (d->rotary_dim & 1) != 0 || d->rotary_dim > d->head_dim ||
      d->mrope_s1 < 0 || d->mrope_s2 < 0 || d->idx_q_dim < 0 || d->idx_d < 0) {
    return -1;
  }
  const uint64_t idx_qk64 = static_cast<uint64_t>(d->idx_q_dim) + static_cast<uint64_t>(d->idx_d);
  const uint64_t qg_dim64 =
      2ULL * static_cast<uint64_t>(d->num_q_heads) * static_cast<uint64_t>(d->head_dim);
  const uint64_t kv2_dim64 =
      2ULL * static_cast<uint64_t>(d->num_kv_heads) * static_cast<uint64_t>(d->head_dim);
  if (idx_qk64 > static_cast<uint64_t>(INT32_MAX) ||
      qg_dim64 > static_cast<uint64_t>(INT32_MAX) ||
      kv2_dim64 > static_cast<uint64_t>(INT32_MAX) ||
      qg_dim64 + kv2_dim64 + idx_qk64 > static_cast<uint64_t>(INT32_MAX)) {
    return -1;
  }
  const uint64_t idx_blks64 = (idx_qk64 > 0) ? ((idx_qk64 + 255ULL) / 256ULL) : 0ULL;
  const uint64_t grid_x64 = static_cast<uint64_t>(d->num_q_heads) +
                            2ULL * static_cast<uint64_t>(d->num_kv_heads) + idx_blks64;
  if (grid_x64 == 0 || grid_x64 > static_cast<uint64_t>(INT32_MAX)) {
    return -1;
  }
  if (d->num_tokens == 0) return 0;
  const dim3 grid(static_cast<uint32_t>(grid_x64),
                  static_cast<uint32_t>(d->num_tokens), 1u);
  qsa_qkv_prep_mrope_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(d->fused_bf16),
      static_cast<const __nv_bfloat16*>(d->q_norm_w_bf16),
      static_cast<const __nv_bfloat16*>(d->k_norm_w_bf16),
      d->mrope_pos3_dev, d->slot_map_opt,
      d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
      d->mrope_s1, d->mrope_s2, d->idx_q_dim, d->idx_d, d->rope_theta, d->eps,
      static_cast<__nv_bfloat16*>(d->q_out_bf16),
      static_cast<__nv_bfloat16*>(d->gate_out_bf16),
      static_cast<__nv_bfloat16*>(d->k_out_bf16),
      static_cast<__nv_bfloat16*>(d->v_out_bf16),
      static_cast<__nv_bfloat16*>(d->idx_qk_out_opt),
      static_cast<__nv_bfloat16*>(d->idx_k_raw_dst_opt));
  return q4v_last_err();
}

int32_t loom_dev_qsa_compress_groups_mrope_bf16(
    void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
    const int32_t* grp_mrope_pos3_dev, int32_t g0, int32_t num_new_groups,
    int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim,
    int32_t mrope_s1, int32_t mrope_s2, float rope_theta, float eps,
    int32_t raw_ring_cap, void* idx_k_grp_bf16) {
  if (num_new_groups < 0 || compress_ratio <= 0 || head_dim <= 0 || head_dim > 256 ||
      rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim ||
      mrope_s1 < 0 || mrope_s2 < 0 || g0 < 0 || raw_ring_cap < 0 ||
      (raw_ring_cap > 0 && (raw_ring_cap % compress_ratio) != 0)) {
    return -1;
  }
  const int64_t g_end = static_cast<int64_t>(g0) + static_cast<int64_t>(num_new_groups);
  if (g_end > static_cast<int64_t>(INT32_MAX) ||
      g_end * static_cast<int64_t>(compress_ratio) > static_cast<int64_t>(INT32_MAX)) {
    return -1;
  }
  if (num_new_groups == 0) return 0;
  if (!idx_k_raw_bf16 || !k_norm_w_bf16 || !grp_mrope_pos3_dev || !idx_k_grp_bf16) return -1;
  const uint32_t threads = static_cast<uint32_t>(((head_dim + 31) / 32) * 32);
  qsa_compress_groups_mrope_bf16_kernel<<<static_cast<uint32_t>(num_new_groups), threads, 0,
                                          static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(idx_k_raw_bf16),
      static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
      grp_mrope_pos3_dev, g0, num_new_groups, compress_ratio, head_dim, rotary_dim,
      mrope_s1, mrope_s2, rope_theta, eps, raw_ring_cap,
      static_cast<__nv_bfloat16*>(idx_k_grp_bf16));
  return q4v_last_err();
}

int32_t loom_dev_qsa_compress_groups_paged_mrope_bf16(void* stream, const LoomQsaCompressPagedMropeDesc* d) {
  if (!d || d->num_groups < 0 || d->g0 < 0 || d->compress_ratio <= 0 || d->page_size <= 0 ||
      (d->page_size % d->compress_ratio) != 0 || d->max_pages_per_seq <= 0 ||
      d->head_dim <= 0 || d->head_dim > 256 || d->rotary_dim <= 0 ||
      (d->rotary_dim & 1) != 0 || d->rotary_dim > d->head_dim ||
      d->mrope_s1 < 0 || d->mrope_s2 < 0) {
    return -1;
  }
  const int64_t max_groups =
      static_cast<int64_t>(d->max_pages_per_seq) * static_cast<int64_t>(d->page_size / d->compress_ratio);
  const int64_t g_end = static_cast<int64_t>(d->g0) + static_cast<int64_t>(d->num_groups);
  if (g_end > max_groups || g_end > static_cast<int64_t>(INT32_MAX)) {
    return -1;
  }
  if (d->num_groups == 0) return 0;
  if (!d->idx_k_raw_pool || !d->k_norm_w_bf16 || !d->req_page_table || !d->req_slots ||
      !d->grp_mrope_pos3_dev || !d->idx_k_grp_pool) {
    return -1;
  }
  const uint32_t threads = static_cast<uint32_t>(((d->head_dim + 31) / 32) * 32);
  qsa_compress_groups_paged_mrope_bf16_kernel<<<static_cast<uint32_t>(d->num_groups), threads, 0,
                                                static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(d->idx_k_raw_pool),
      static_cast<const __nv_bfloat16*>(d->k_norm_w_bf16),
      d->req_page_table, d->req_slots, d->grp_mrope_pos3_dev,
      d->g0, d->num_groups, d->max_pages_per_seq, d->page_size,
      d->compress_ratio, d->head_dim, d->rotary_dim, d->mrope_s1, d->mrope_s2,
      d->rope_theta, d->eps, static_cast<__nv_bfloat16*>(d->idx_k_grp_pool));
  return q4v_last_err();
}

}  // extern "C"
