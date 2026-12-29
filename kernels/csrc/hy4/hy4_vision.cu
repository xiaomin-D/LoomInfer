#include "../common/cuda_utils.cuh"

using namespace loom_kernel_cuda;

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

__device__ __forceinline__ float warp_reduce_sum_xor(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

/* ============================================================================
 * 1. Bilinear Position Embedding Interpolation + Add (SigLIP2 / Hy4 ViT)
 *
 * Exact PyTorch `F.interpolate(weight[1:].float().permute(...),
 *   scale_factor=((grid_h + 0.1) / pos_edge, (grid_w + 0.1) / pos_edge),
 *   mode="bilinear", align_corners=False).to(bf16) + patches`.
 * ============================================================================ */
__global__ void vit_add_pos_embed_bilinear_bf16_kernel(
    __nv_bfloat16* __restrict__ inout_patches,
    const __nv_bfloat16* __restrict__ pos_table, /* [pos_edge * pos_edge, hidden_dim] */
    int32_t pos_edge,
    int32_t grid_h,
    int32_t grid_w,
    int32_t hidden_dim) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int64_t num_rows = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (static_cast<int64_t>(row) >= num_rows) return;

  __nv_bfloat16* dst = inout_patches + static_cast<size_t>(row) * hidden_dim;
  /* Exact PyTorch UpSampleBilinear2d identity fast path when grid matches native pos_edge x pos_edge. */
  if (grid_h == pos_edge && grid_w == pos_edge) {
    const __nv_bfloat16* src = pos_table + static_cast<size_t>(row) * hidden_dim;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_dim; d += static_cast<int32_t>(blockDim.x)) {
      dst[d] = __float2bfloat16_rn(__bfloat162float(dst[d]) + __bfloat162float(src[d]));
    }
    return;
  }

  const int32_t r = row / grid_w;
  const int32_t c = row % grid_w;

  const double real_scale_h = static_cast<double>(pos_edge) / (static_cast<double>(grid_h) + 0.1);
  const double real_scale_w = static_cast<double>(pos_edge) / (static_cast<double>(grid_w) + 0.1);
  double src_y = real_scale_h * (static_cast<double>(r) + 0.5) - 0.5;
  double src_x = real_scale_w * (static_cast<double>(c) + 0.5) - 0.5;
  if (src_y < 0.0) src_y = 0.0;
  if (src_x < 0.0) src_x = 0.0;

  int32_t y0 = static_cast<int32_t>(floor(src_y));
  int32_t y1 = y0 + 1;
  float wy = static_cast<float>(src_y - static_cast<double>(y0));
  if (y0 >= pos_edge - 1) {
    y0 = pos_edge - 1;
    y1 = pos_edge - 1;
    wy = 0.0f;
  }

  int32_t x0 = static_cast<int32_t>(floor(src_x));
  int32_t x1 = x0 + 1;
  float wx = static_cast<float>(src_x - static_cast<double>(x0));
  if (x0 >= pos_edge - 1) {
    x0 = pos_edge - 1;
    x1 = pos_edge - 1;
    wx = 0.0f;
  }

  const float one_m_wx = 1.0f - wx;
  const float one_m_wy = 1.0f - wy;

  const __nv_bfloat16* p00 = pos_table + (static_cast<size_t>(y0) * pos_edge + x0) * hidden_dim;
  const __nv_bfloat16* p01 = pos_table + (static_cast<size_t>(y0) * pos_edge + x1) * hidden_dim;
  const __nv_bfloat16* p10 = pos_table + (static_cast<size_t>(y1) * pos_edge + x0) * hidden_dim;
  const __nv_bfloat16* p11 = pos_table + (static_cast<size_t>(y1) * pos_edge + x1) * hidden_dim;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_dim; d += static_cast<int32_t>(blockDim.x)) {
    const float v00 = __bfloat162float(p00[d]);
    const float v01 = __bfloat162float(p01[d]);
    const float v10 = __bfloat162float(p10[d]);
    const float v11 = __bfloat162float(p11[d]);
    const float top = fmaf(wx, v01, one_m_wx * v00);
    const float bot = fmaf(wx, v11, one_m_wx * v10);
    const float interp = fmaf(wy, bot, one_m_wy * top);
    /* Match PyTorch `resized.to(bf16) + patches`. */
    const float pos_bf16 = __bfloat162float(__float2bfloat16_rn(interp));
    dst[d] = __float2bfloat16_rn(__bfloat162float(dst[d]) + pos_bf16);
  }
}

/* ============================================================================
 * 2. Full LayerNorm (Mean + Variance in FP32 -> BF16)
 * ============================================================================ */
__global__ void vit_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    int32_t rows,
    int32_t dim,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;

  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
  __shared__ float smem[32];

  float sum = 0.0f;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < dim; d += static_cast<int32_t>(blockDim.x)) {
    sum += __bfloat162float(xr[d]);
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float mean = block_reduce_sum(sum, smem) * inv_dim;

  float var_sum = 0.0f;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < dim; d += static_cast<int32_t>(blockDim.x)) {
    const float diff = __bfloat162float(xr[d]) - mean;
    var_sum = fmaf(diff, diff, var_sum);
  }
  const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) * inv_dim + eps);

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < dim; d += static_cast<int32_t>(blockDim.x)) {
    const float norm_v = (__bfloat162float(xr[d]) - mean) * inv_std;
    const float w = __bfloat162float(weight[d]);
    const float b = bias ? __bfloat162float(bias[d]) : 0.0f;
    yr[d] = __float2bfloat16_rn(fmaf(norm_v, w, b));
  }
}

/* ============================================================================
 * 3. Exact erf GELU In-Place (`0.5 * x * (1 + erf(x / sqrt(2)))`)
 * ============================================================================ */
__global__ void vit_gelu_exact_bf16_kernel(
    __nv_bfloat16* __restrict__ inout,
    int64_t num_elems) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elems; idx += stride) {
    const float x = __bfloat162float(inout[idx]);
    const float y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    inout[idx] = __float2bfloat16_rn(y);
  }
}

/* ============================================================================
 * 4. Tiled Online-Softmax Bidirectional Self-Attention (O(N) memory, 0 spills)
 *
 * Inputs & Output: [seq_len, num_heads, head_dim] contiguous BF16.
 * 8 warps (256 threads) per CTA, 1 warp per query token, 32-token K/V SMEM tiles.
 * ============================================================================ */
constexpr int32_t kVitAttnWarps = 8;
constexpr int32_t kVitAttnTileK = 32;

template <int32_t kRegs>
__launch_bounds__(kVitAttnWarps * 32, 2)
__global__ void vit_bidirectional_attn_fast_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t smem_stride,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t q_idx = static_cast<int32_t>(blockIdx.x) * kVitAttnWarps + warp_id;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (h >= num_heads) return;

  const size_t token_stride = static_cast<size_t>(num_heads) * head_dim;
  const size_t head_off = static_cast<size_t>(h) * head_dim;

  float q_reg[kRegs];
  float o_reg[kRegs];
#pragma unroll
  for (int i = 0; i < kRegs; ++i) {
    const int32_t d = lane + i * 32;
    q_reg[i] = (q_idx < seq_len && d < head_dim)
                   ? __bfloat162float(q[static_cast<size_t>(q_idx) * token_stride + head_off + d])
                   : 0.0f;
    o_reg[i] = 0.0f;
  }

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  extern __shared__ __nv_bfloat16 s_kv[];
  __nv_bfloat16* s_k = s_kv;
  __nv_bfloat16* s_v = s_kv + static_cast<size_t>(kVitAttnTileK) * smem_stride;

  const int32_t total_load_elems = kVitAttnTileK * head_dim;
  for (int32_t tile0 = 0; tile0 < seq_len; tile0 += kVitAttnTileK) {
    const int32_t tile_len = min(kVitAttnTileK, seq_len - tile0);
    for (int32_t idx = tid; idx < total_load_elems; idx += kVitAttnWarps * 32) {
      const int32_t kj = idx / head_dim;
      const int32_t kd = idx % head_dim;
      if (kj < tile_len) {
        const size_t src_off = static_cast<size_t>(tile0 + kj) * token_stride + head_off + kd;
        s_k[static_cast<size_t>(kj) * smem_stride + kd] = __ldg(k + src_off);
        s_v[static_cast<size_t>(kj) * smem_stride + kd] = __ldg(v + src_off);
      }
    }
    __syncthreads();

    if (q_idx < seq_len) {
      for (int32_t kj = 0; kj < tile_len; ++kj) {
        const __nv_bfloat16* sk_row = s_k + static_cast<size_t>(kj) * smem_stride;
        const __nv_bfloat16* sv_row = s_v + static_cast<size_t>(kj) * smem_stride;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          const int32_t d = lane + i * 32;
          if (d < head_dim) {
            dot = fmaf(q_reg[i], __bfloat162float(sk_row[d]), dot);
          }
        }
        const float score = warp_reduce_sum_xor(dot) * scale;
        if (score > m_max) {
          const float alpha = (m_max > -FLT_MAX * 0.5f) ? __expf(m_max - score) : 0.0f;
          m_max = score;
          l_sum = fmaf(l_sum, alpha, 1.0f);
#pragma unroll
          for (int i = 0; i < kRegs; ++i) {
            const int32_t d = lane + i * 32;
            const float vv = (d < head_dim) ? __bfloat162float(sv_row[d]) : 0.0f;
            o_reg[i] = fmaf(o_reg[i], alpha, vv);
          }
        } else {
          const float p = __expf(score - m_max);
          l_sum += p;
#pragma unroll
          for (int i = 0; i < kRegs; ++i) {
            const int32_t d = lane + i * 32;
            const float vv = (d < head_dim) ? __bfloat162float(sv_row[d]) : 0.0f;
            o_reg[i] = fmaf(p, vv, o_reg[i]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (q_idx < seq_len) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* dst = out + static_cast<size_t>(q_idx) * token_stride + head_off;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        dst[d] = __float2bfloat16_rn(o_reg[i] * inv_l);
      }
    }
  }
}

__global__ void vit_bidirectional_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t q_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (q_idx >= seq_len || h >= num_heads) return;

  const size_t token_stride = static_cast<size_t>(num_heads) * head_dim;
  const size_t head_off = static_cast<size_t>(h) * head_dim;
  const __nv_bfloat16* q_row = q + static_cast<size_t>(q_idx) * token_stride + head_off;

  extern __shared__ float s_buf[]; /* [head_dim (q) + head_dim (acc) + 32 (red)] */
  float* s_q = s_buf;
  float* s_acc = s_q + head_dim;
  float* s_red = s_acc + head_dim;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
    s_q[d] = __bfloat162float(q_row[d]);
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;
  for (int32_t kj = 0; kj < seq_len; ++kj) {
    const __nv_bfloat16* k_row = k + static_cast<size_t>(kj) * token_stride + head_off;
    const __nv_bfloat16* v_row = v + static_cast<size_t>(kj) * token_stride + head_off;
    float dot = 0.0f;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
      dot = fmaf(s_q[d], __bfloat162float(k_row[d]), dot);
    }
    const float score = block_reduce_sum(dot, s_red) * scale;
    const float new_m = fmaxf(m_max, score);
    const float alpha = (m_max > -FLT_MAX * 0.5f) ? __expf(m_max - new_m) : 0.0f;
    const float p = __expf(score - new_m);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = new_m;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
      s_acc[d] = fmaf(s_acc[d], alpha, p * __bfloat162float(v_row[d]));
    }
    __syncthreads();
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  __nv_bfloat16* dst = out + static_cast<size_t>(q_idx) * token_stride + head_off;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
    dst[d] = __float2bfloat16_rn(s_acc[d] * inv_l);
  }
}

/* ============================================================================
 * 5. Spatial Patch Merge (Rearrange [H, W, C] -> [H/m, W/m, C*m*m] in (c,ky,kx))
 * ============================================================================ */
__global__ void vit_patch_merge_2x2_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    int32_t grid_h,
    int32_t grid_w,
    int32_t hidden_dim,
    int32_t merge_size,
    __nv_bfloat16* __restrict__ out) {
  const int32_t merged_h = grid_h / merge_size;
  const int32_t merged_w = grid_w / merge_size;
  const int32_t mm = merge_size * merge_size;
  const int32_t out_dim = hidden_dim * mm;
  const size_t total = static_cast<size_t>(merged_h) * static_cast<size_t>(merged_w) * static_cast<size_t>(out_dim);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const size_t m_idx = idx / static_cast<size_t>(out_dim);
    const int32_t col = static_cast<int32_t>(idx % static_cast<size_t>(out_dim));
    const int32_t mh = static_cast<int32_t>(m_idx / static_cast<size_t>(merged_w));
    const int32_t mw = static_cast<int32_t>(m_idx % static_cast<size_t>(merged_w));

    const int32_t c = col / mm;
    const int32_t rem = col % mm;
    const int32_t ky = rem / merge_size;
    const int32_t kx = rem % merge_size;

    const int32_t in_r = mh * merge_size + ky;
    const int32_t in_c = mw * merge_size + kx;
    const size_t in_off = (static_cast<size_t>(in_r) * grid_w + in_c) * hidden_dim + c;
    out[idx] = in[in_off];
  }
}

/* ============================================================================
 * 6. Append Per-Row Image Newline Token ([mh, mw, D] -> [mh, mw + 1, D])
 * ============================================================================ */
__global__ void vit_append_image_newline_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ newline,
    int32_t merged_h,
    int32_t merged_w,
    int32_t out_dim,
    __nv_bfloat16* __restrict__ out) {
  const size_t out_cols = static_cast<size_t>(merged_w) + 1ULL;
  const size_t total = static_cast<size_t>(merged_h) * out_cols * static_cast<size_t>(out_dim);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const size_t tok = idx / static_cast<size_t>(out_dim);
    const int32_t d = static_cast<int32_t>(idx % static_cast<size_t>(out_dim));
    const size_t r = tok / out_cols;
    const size_t c = tok % out_cols;
    if (c < static_cast<size_t>(merged_w)) {
      out[idx] = in[(r * static_cast<size_t>(merged_w) + c) * static_cast<size_t>(out_dim) + d];
    } else {
      out[idx] = newline[d];
    }
  }
}

inline int32_t vit_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

inline uint32_t vit_capped_blocks(uint64_t total_elems, uint32_t threads) {
  const uint64_t blocks = (total_elems + static_cast<uint64_t>(threads) - 1ULL) / static_cast<uint64_t>(threads);
  return static_cast<uint32_t>(blocks > 65535ULL ? 65535ULL : blocks);
}

}  // namespace

extern "C" {

int32_t loom_cuda_vit_add_pos_embed_bilinear_bf16(
    void* stream, void* inout_patches_bf16, const void* pos_embed_table_bf16,
    int32_t pos_edge, int32_t grid_h, int32_t grid_w, int32_t hidden_dim) {
  if (pos_edge <= 0 || grid_h <= 0 || grid_w <= 0 || hidden_dim <= 0) return -1;
  if (!inout_patches_bf16 || !pos_embed_table_bf16) return -1;
  const uint64_t pos_rows = static_cast<uint64_t>(pos_edge) * static_cast<uint64_t>(pos_edge);
  const uint64_t num_rows = static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
  if (pos_rows > static_cast<uint64_t>(INT32_MAX) || num_rows > static_cast<uint64_t>(INT32_MAX)) return -1;
  vit_add_pos_embed_bilinear_bf16_kernel<<<static_cast<uint32_t>(num_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_patches_bf16),
      static_cast<const __nv_bfloat16*>(pos_embed_table_bf16),
      pos_edge, grid_h, grid_w, hidden_dim);
  return vit_last_err();
}

int32_t loom_cuda_vit_layernorm_bf16(
    void* stream, const void* x_bf16, const void* weight_bf16, const void* bias_bf16,
    int32_t rows, int32_t dim, float eps, void* out_bf16) {
  if (rows < 0 || dim <= 0 || !(eps > 0.0f) || !std::isfinite(eps)) return -1;
  if (rows == 0) return 0;
  if (!x_bf16 || !weight_bf16 || !out_bf16) return -1;
  vit_layernorm_bf16_kernel<<<static_cast<uint32_t>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(weight_bf16),
      static_cast<const __nv_bfloat16*>(bias_bf16),
      rows, dim, eps, static_cast<__nv_bfloat16*>(out_bf16));
  return vit_last_err();
}

int32_t loom_cuda_vit_gelu_exact_bf16(void* stream, void* inout_bf16, int64_t num_elems) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!inout_bf16) return -1;
  const uint32_t blocks = vit_capped_blocks(static_cast<uint64_t>(num_elems), 256u);
  vit_gelu_exact_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_bf16), num_elems);
  return vit_last_err();
}

int32_t loom_cuda_vit_bidirectional_attn_bf16(
    void* stream, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    int32_t seq_len, int32_t num_heads, int32_t head_dim, float scale, void* out_bf16) {
  if (seq_len < 0 || num_heads <= 0 || num_heads > 65535 ||
      head_dim <= 0 || head_dim > 256 || !std::isfinite(scale)) return -1;
  if (seq_len == 0) return 0;
  if (!q_bf16 || !k_bf16 || !v_bf16 || !out_bf16) return -1;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  const auto* q = static_cast<const __nv_bfloat16*>(q_bf16);
  const auto* k = static_cast<const __nv_bfloat16*>(k_bf16);
  const auto* v = static_cast<const __nv_bfloat16*>(v_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_bf16);

  if (head_dim <= 128) {
    const int32_t smem_stride = (head_dim + 7) & ~7;
    const size_t smem_bytes = 2ULL * kVitAttnTileK * static_cast<size_t>(smem_stride) * sizeof(__nv_bfloat16);
    const uint64_t blocks_x =
        (static_cast<uint64_t>(seq_len) + static_cast<uint64_t>(kVitAttnWarps) - 1ULL) /
        static_cast<uint64_t>(kVitAttnWarps);
    if (blocks_x > static_cast<uint64_t>(INT32_MAX)) return -1;
    const dim3 grid(static_cast<uint32_t>(blocks_x), static_cast<uint32_t>(num_heads), 1u);
    if (head_dim <= 64) {
      vit_bidirectional_attn_fast_kernel<2><<<grid, kVitAttnWarps * 32, smem_bytes, cu_stream>>>(
          q, k, v, seq_len, num_heads, head_dim, smem_stride, scale, out);
    } else if (head_dim <= 96) {
      vit_bidirectional_attn_fast_kernel<3><<<grid, kVitAttnWarps * 32, smem_bytes, cu_stream>>>(
          q, k, v, seq_len, num_heads, head_dim, smem_stride, scale, out);
    } else {
      vit_bidirectional_attn_fast_kernel<4><<<grid, kVitAttnWarps * 32, smem_bytes, cu_stream>>>(
          q, k, v, seq_len, num_heads, head_dim, smem_stride, scale, out);
    }
  } else {
    const dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads), 1u);
    const size_t smem_bytes = (2ULL * static_cast<size_t>(head_dim) + 32ULL) * sizeof(float);
    vit_bidirectional_attn_generic_kernel<<<grid, 256, smem_bytes, cu_stream>>>(
        q, k, v, seq_len, num_heads, head_dim, scale, out);
  }
  return vit_last_err();
}

int32_t loom_cuda_vit_patch_merge_2x2_bf16(
    void* stream, const void* in_bf16, int32_t grid_h, int32_t grid_w,
    int32_t hidden_dim, int32_t merge_size, void* out_bf16) {
  if (grid_h <= 0 || grid_w <= 0 || hidden_dim <= 0 || merge_size <= 0 || merge_size > 8 ||
      (grid_h % merge_size) != 0 || (grid_w % merge_size) != 0) return -1;
  if (!in_bf16 || !out_bf16) return -1;
  const uint64_t out_dim = static_cast<uint64_t>(hidden_dim) *
                           static_cast<uint64_t>(merge_size) *
                           static_cast<uint64_t>(merge_size);
  if (out_dim > static_cast<uint64_t>(INT32_MAX)) return -1;
  const uint64_t hw = static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
  if (hw > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(hidden_dim)) return -1;
  const uint64_t total = hw * static_cast<uint64_t>(hidden_dim);
  const uint32_t blocks = vit_capped_blocks(total, 256u);
  vit_patch_merge_2x2_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(in_bf16), grid_h, grid_w, hidden_dim, merge_size,
      static_cast<__nv_bfloat16*>(out_bf16));
  return vit_last_err();
}

int32_t loom_cuda_vit_append_image_newline_bf16(
    void* stream, const void* in_bf16, const void* newline_bf16,
    int32_t merged_h, int32_t merged_w, int32_t out_dim, void* out_bf16) {
  if (merged_h <= 0 || merged_w <= 0 || merged_w >= INT32_MAX || out_dim <= 0) return -1;
  if (!in_bf16 || !newline_bf16 || !out_bf16) return -1;
  const uint64_t toks = static_cast<uint64_t>(merged_h) * (static_cast<uint64_t>(merged_w) + 1ULL);
  if (toks > static_cast<uint64_t>(INT32_MAX)) return -1;
  if (toks > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(out_dim)) return -1;
  const uint64_t total = toks * static_cast<uint64_t>(out_dim);
  const uint32_t blocks = vit_capped_blocks(total, 256u);
  vit_append_image_newline_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(in_bf16),
      static_cast<const __nv_bfloat16*>(newline_bf16),
      merged_h, merged_w, out_dim, static_cast<__nv_bfloat16*>(out_bf16));
  return vit_last_err();
}

}  // extern "C"
