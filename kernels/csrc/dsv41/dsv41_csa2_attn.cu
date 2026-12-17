/*
 * DeepSeek-V4.1-Flash SM120 CUDA Kernels:
 *   - CSA2 Ratio-2 Softmax-Pooled Compressor (host & devpos)
 *   - CSA2 32-Head ReLU-Weighted Indexer (BF16 & §2.4.4 MXFP4) + Candidate Blocks + Sorted Top-512
 *   - Unified Sparse Multi-Head Attention (BF16 & §2.4.4 MXFP8-SWA + NVFP4-DSA + attn_sink)
 *   - DSpark Autoregressive Markov Head Step & Confidence Head
 *   - Device-Driven Zero-Recapture CUDA Graph Helpers & §2.4.4 Low-Bit KV Packers
 */
#include "../common/cuda_utils.cuh"
#include "loom_device_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

using namespace loom_kernel_cuda;

namespace {

__device__ __forceinline__ uint8_t csa_ue8m0_ceil(float amax, float floor_val, float inv_max) {
  const float v = fmaxf(amax, floor_val) * inv_max;
  const uint32_t bits = __float_as_uint(v);
  const uint32_t exp_u = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  uint32_t e = exp_u + ((man != 0u) ? 1u : 0u);
  if (e < 1u) e = 1u;
  if (e > 254u) e = 254u;
  return static_cast<uint8_t>(e);
}

__device__ __forceinline__ float csa_ue8m0_to_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float csa_ue8m0_to_inv_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

__device__ __forceinline__ uint8_t csa_f32_to_fp8_e4m3(float v) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float csa_fp8_e4m3_to_f32(uint8_t u) {
  __nv_fp8_e4m3 f;
  f.__x = u;
  return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t csa_f32_to_e2m1_nibble(float v) {
  const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  uint8_t mag = 0u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  else mag = 7u;
  return sgn | mag;
}

__device__ __forceinline__ float csa_e2m1_nibble_to_f32(uint8_t nib) {
  const float2 f2 = __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(nib & 0x0Fu), __NV_E2M1)));
  return f2.x;
}

__device__ __forceinline__ float2 csa_fp4x2_to_f2(uint8_t byte) {
  return __half22float2(static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1)));
}

__device__ __forceinline__ float2 csa_fp8x2_to_f2(uint16_t u16) {
  return __half22float2(static_cast<__half2>(
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3)));
}

__device__ __forceinline__ float csa_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

__device__ __forceinline__ double csa_warp_sum_f64(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

/* ============================================================================
 * 1. CSA2 Ratio-2 Softmax-Pooled Compressor (Host & Device-Driven)
 * ============================================================================ */

template <bool kDevPos>
__launch_bounds__(256)
__global__ void dsv41_compressor_ratio2_pool_kernel(
    const float* __restrict__ kv_f32,
    const float* __restrict__ gate_f32,
    float* __restrict__ state_kv_f32,
    float* __restrict__ state_score_f32,
    const int32_t* __restrict__ start_pos_dev,
    int32_t start_pos_host,
    int32_t num_tokens,
    int32_t head_dim,
    int32_t max_new,
    __nv_bfloat16* __restrict__ out_pooled_bf16,
    int32_t* __restrict__ out_comp_pos) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= head_dim) return;

  const int32_t start_pos = kDevPos ? __ldg(start_pos_dev) : start_pos_host;
  float st_kv = state_kv_f32[d];
  float st_sc = state_score_f32[d];
  int32_t out_idx = 0;

  for (int32_t t = 0; t < num_tokens; ++t) {
    const int32_t pos = start_pos + t;
    const size_t off = static_cast<size_t>(t) * head_dim + d;
    const float kv_v = __ldg(kv_f32 + off);
    const float sc_v = __ldg(gate_f32 + off);
    if ((pos & 1) == 0) {
      st_kv = kv_v;
      st_sc = sc_v;
    } else {
      const float m = fmaxf(st_sc, sc_v);
      const float w0 = expf(st_sc - m);
      const float w1 = expf(sc_v - m);
      const float pooled = (st_kv * w0 + kv_v * w1) / (w0 + w1);
      out_pooled_bf16[static_cast<size_t>(out_idx) * head_dim + d] = __float2bfloat16_rn(pooled);
      ++out_idx;
    }
  }
  if constexpr (kDevPos) {
    for (int32_t u = out_idx; u < max_new; ++u) {
      out_pooled_bf16[static_cast<size_t>(u) * head_dim + d] = __float2bfloat16_rn(0.0f);
    }
  }
  state_kv_f32[d] = st_kv;
  state_score_f32[d] = st_sc;
  if constexpr (kDevPos) {
    if (d == 0 && out_comp_pos) {
      const int32_t slot_start = start_pos >> 1;
      for (int32_t u = 0; u < max_new; ++u) {
        out_comp_pos[u] = (u < out_idx) ? ((slot_start + u) << 1) : 0;
      }
    }
  }
}

/* ============================================================================
 * 2. CSA2 32-Head ReLU-Weighted Indexer + Candidate Blocks + Exact Sorted Top-K
 *    Unified across BF16 / §2.4.4 MXFP4 (68B) and Host / DevPos modes (0-ULP!).
 * ============================================================================ */

template <bool kMxfp4, bool kDevPos>
__launch_bounds__(128)
__global__ void dsv41_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const void* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ weights_bf16,
    const int32_t* __restrict__ start_pos_dev,
    int32_t start_pos_host,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total_or_stride,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t uses_candidates,
    const uint8_t* __restrict__ candidates_mask_u8,
    float* __restrict__ out_scores_f32) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (t >= num_tokens) return;

  const int32_t start_pos = kDevPos ? __ldg(start_pos_dev) : start_pos_host;
  const int32_t compress_total = kDevPos ? ((start_pos + num_tokens) / compress_ratio) : compress_total_or_stride;
  const int32_t scores_stride = compress_total_or_stride;
  const int32_t j_base = static_cast<int32_t>(blockIdx.x) * 4;
  if (compress_total <= 0 || j_base >= compress_total) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t pos = start_pos + t;
  const int32_t comp_len = (pos + 1) / compress_ratio;
  const float w_scale = rsqrtf(static_cast<float>(index_head_dim)) * rsqrtf(static_cast<float>(index_n_heads));
  const __nv_bfloat16* q_tok = q_bf16 + static_cast<size_t>(t) * index_n_heads * index_head_dim;
  const __nv_bfloat16* w_tok = weights_bf16 + static_cast<size_t>(t) * index_n_heads;

  __shared__ uint2 s_q[32][32];
  __shared__ float s_w[32];
  const uintptr_t k_align_mask = kMxfp4 ? 3u : 7u;
  const bool fast_d128 = (index_head_dim == 128) && (index_n_heads <= 32) &&
                         ((reinterpret_cast<uintptr_t>(q_bf16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(k_cache) & k_align_mask) == 0u);
  if (fast_d128) {
    const uint2* q2 = reinterpret_cast<const uint2*>(q_tok);
    for (int32_t h = warp; h < index_n_heads; h += 4) {
      s_q[h][lane] = __ldg(q2 + static_cast<size_t>(h) * 32 + lane);
    }
    if (tid < index_n_heads) {
      s_w[tid] = __bfloat162float(__ldg(w_tok + tid)) * w_scale;
    }
    __syncthreads();
  }

  const int32_t j_stride = static_cast<int32_t>(gridDim.x) * 4;
  const size_t k_row_bytes =
      kMxfp4 ? (static_cast<size_t>(index_head_dim >> 1) + static_cast<size_t>(index_head_dim >> 5))
             : (static_cast<size_t>(index_head_dim) * sizeof(__nv_bfloat16));
  const int32_t half_dim = index_head_dim >> 1;

  for (int32_t j = j_base + warp; j < compress_total; j += j_stride) {
    const size_t out_idx = static_cast<size_t>(t) * scores_stride + j;
    if (j >= comp_len || (uses_candidates && candidates_mask_u8 && candidates_mask_u8[out_idx] == 0u)) {
      if (lane == 0) out_scores_f32[out_idx] = -INFINITY;
      continue;
    }

    const uint8_t* k_row_u8 = static_cast<const uint8_t*>(k_cache) + static_cast<size_t>(j) * k_row_bytes;
    float total_score = 0.0f;
    if (fast_d128) {
      float2 k01, k23;
      if constexpr (kMxfp4) {
        const uint16_t d16 = __ldg(reinterpret_cast<const uint16_t*>(k_row_u8) + lane);
        const float sc = csa_ue8m0_to_float(__ldg(k_row_u8 + 64 + (lane >> 3)));
        k01 = csa_fp4x2_to_f2(static_cast<uint8_t>(d16 & 0xFFu));
        k23 = csa_fp4x2_to_f2(static_cast<uint8_t>(d16 >> 8));
        k01.x *= sc; k01.y *= sc;
        k23.x *= sc; k23.y *= sc;
      } else {
        const uint2 kv_u2 = __ldg(reinterpret_cast<const uint2*>(k_row_u8) + lane);
        k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_u2.x));
        k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv_u2.y));
      }
      for (int32_t h = 0; h < index_n_heads; ++h) {
        const uint2 qv_u2 = s_q[h][lane];
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_u2.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv_u2.y));
        float dot = fmaf(q23.y, k23.y, fmaf(q23.x, k23.x, fmaf(q01.y, k01.y, q01.x * k01.x)));
        dot = csa_warp_sum(dot);
        if (lane == 0) {
          total_score = fmaf(fmaxf(dot, 0.0f), s_w[h], total_score);
        }
      }
    } else {
      const __nv_bfloat16* k_row_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_row_u8);
      for (int32_t h = 0; h < index_n_heads; ++h) {
        const __nv_bfloat16* q_h = q_tok + static_cast<size_t>(h) * index_head_dim;
        float dot = 0.0f;
        for (int32_t d = lane; d < index_head_dim; d += 32) {
          float kv;
          if constexpr (kMxfp4) {
            const uint8_t byte = __ldg(k_row_u8 + (d >> 1));
            const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
            kv = csa_e2m1_nibble_to_f32(nib) * csa_ue8m0_to_float(__ldg(k_row_u8 + half_dim + (d >> 5)));
          } else {
            kv = __bfloat162float(__ldg(k_row_bf16 + d));
          }
          dot = fmaf(__bfloat162float(__ldg(q_h + d)), kv, dot);
        }
        dot = csa_warp_sum(dot);
        if (lane == 0) {
          const float w = __bfloat162float(__ldg(w_tok + h)) * w_scale;
          total_score = fmaf(fmaxf(dot, 0.0f), w, total_score);
        }
      }
    }
    if (lane == 0) out_scores_f32[out_idx] = total_score;
  }
}

/* Exact select_candidate_blocks (layer 20): 4-pass 8-bit MSB radix threshold + deterministic ascending-b ties. */
template <bool kDevPos>
__launch_bounds__(256)
__global__ void dsv41_select_candidates_kernel(
    const float* __restrict__ scores_f32,
    const int32_t* __restrict__ start_pos_dev,
    int32_t start_pos_host,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total_or_stride,
    int32_t topk_blocks,
    int32_t block_size,
    uint8_t* __restrict__ out_mask_u8) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t start_pos = kDevPos ? __ldg(start_pos_dev) : start_pos_host;
  const int32_t compress_total = kDevPos ? ((start_pos + num_tokens) / compress_ratio) : compress_total_or_stride;
  if (compress_total <= 0) return;

  const int32_t tid = threadIdx.x;
  const int32_t pos = start_pos + t;
  const int32_t comp_len = (pos + 1) / compress_ratio;
  const int32_t num_blocks = (compress_total + block_size - 1) / block_size;
  const int32_t last_blk = (comp_len > 0) ? ((comp_len - 1) / block_size) : -1;

  const float* s_row = scores_f32 + static_cast<size_t>(t) * compress_total_or_stride;
  uint8_t* m_row = out_mask_u8 + static_cast<size_t>(t) * compress_total_or_stride;

  const int32_t reach_blocks = (comp_len + block_size - 1) / block_size;
  if (reach_blocks <= topk_blocks) {
    for (int32_t j = tid; j < compress_total; j += 256) {
      m_row[j] = (j < comp_len) ? 1u : 0u;
    }
    return;
  }

  __shared__ uint32_t sm_hist[256];
  __shared__ uint32_t sm_prefix;
  __shared__ uint32_t sm_rem;
  __shared__ uint32_t sm_ties;

  auto block_score = [&](int32_t b) -> float {
    if (b == last_blk) return INFINITY;
    const int32_t j0 = b * block_size;
    const int32_t j1 = min(j0 + block_size, compress_total);
    float mx = -INFINITY;
    for (int32_t j = j0; j < j1; ++j) {
      const float v = __ldg(s_row + j);
      if (v > mx) mx = v;
    }
    return mx;
  };

  if (tid == 0) {
    sm_prefix = 0u;
    sm_rem = static_cast<uint32_t>(topk_blocks);
  }
  __syncthreads();

  uint32_t prefix = 0u;
  uint32_t rem = static_cast<uint32_t>(topk_blocks);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
    sm_hist[tid] = 0u;
    __syncthreads();
    const int32_t lane = tid & 31;
    const int32_t nb_aligned = (num_blocks + 255) & ~255;
    for (int32_t base = 0; base < nb_aligned; base += 256) {
      const int32_t b = base + tid;
      bool match = false;
      uint32_t bucket = 0u;
      if (b < num_blocks) {
        const float sc = block_score(b);
        if (sc > -INFINITY) {
          const uint32_t key = float_to_sortable_u32(sc);
          if ((key & mask) == prefix) {
            match = true;
            bucket = (key >> shift) & 0xFFu;
          }
        }
      }
      const uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
      if (match) {
#if __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(active, bucket);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
          atomicAdd(&sm_hist[bucket], static_cast<uint32_t>(__popc(peers)));
        }
#else
        (void)active;
        atomicAdd(&sm_hist[bucket], 1u);
#endif
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0u, chosen_bin = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        const uint32_t cnt = sm_hist[bin];
        if (acc + cnt >= rem) {
          chosen_bin = static_cast<uint32_t>(bin);
          rem -= acc;
          break;
        }
        acc += cnt;
      }
      sm_prefix = prefix | (chosen_bin << shift);
      sm_rem = rem;
    }
    __syncthreads();
    prefix = sm_prefix;
    rem = sm_rem;
  }

  if (tid == 0) sm_ties = 0u;
  __syncthreads();
  for (int32_t base = 0; base < num_blocks; base += 256) {
    const int32_t b = base + tid;
    uint8_t keep = 0u;
    bool is_tie = false;
    if (b < num_blocks) {
      const float sc = block_score(b);
      if (sc > -INFINITY) {
        const uint32_t key = float_to_sortable_u32(sc);
        if (key > prefix) keep = 1u;
        else if (key == prefix) is_tie = true;
      }
    }
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_tie);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    if (lane == 0) sm_hist[warp] = static_cast<uint32_t>(__popc(wmask));
    __syncthreads();
    if (tid == 0) {
      uint32_t run = sm_ties;
      for (int w = 0; w < 8; ++w) {
        const uint32_t c = sm_hist[w];
        sm_hist[w] = run;
        run += c;
      }
      sm_ties = run;
    }
    __syncthreads();
    if (is_tie) {
      const uint32_t tie_rank = sm_hist[warp] + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
      if (tie_rank < rem) keep = 1u;
    }
    if (b < num_blocks) {
      const int32_t j0 = b * block_size;
      const int32_t j1 = min(j0 + block_size, compress_total);
      for (int32_t j = j0; j < j1; ++j) m_row[j] = keep;
    }
    __syncthreads();
  }
}

/* Exact top-K (K <= 1024) selection per token -> sorted ascending indices (-1 padded). */
template <bool kDevPos>
__launch_bounds__(256)
__global__ void dsv41_indexer_topk_sort_kernel(
    const float* __restrict__ scores_f32,
    const int32_t* __restrict__ start_pos_dev,
    int32_t start_pos_host,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total_or_stride,
    int32_t index_topk,
    int32_t* __restrict__ out_topk_idxs) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t tid = threadIdx.x;
  const int32_t start_pos = kDevPos ? __ldg(start_pos_dev) : start_pos_host;
  const int32_t compress_total = kDevPos ? ((start_pos + num_tokens) / compress_ratio) : compress_total_or_stride;
  int32_t* dst = out_topk_idxs + static_cast<size_t>(t) * index_topk;

  if (compress_total <= 0) {
    for (int32_t i = tid; i < index_topk; i += 256) dst[i] = -1;
    return;
  }

  const int32_t pos = start_pos + t;
  const int32_t comp_len = (pos + 1) / compress_ratio;
  const float* s_row = scores_f32 + static_cast<size_t>(t) * compress_total_or_stride;

  __shared__ uint32_t sm_cnt;
  __shared__ int32_t sm_idxs[1024];
  __shared__ uint32_t sm_hist[256];
  __shared__ uint32_t sm_prefix;
  __shared__ uint32_t sm_rem;

  if (tid == 0) sm_cnt = 0u;
  __syncthreads();

  if (comp_len <= index_topk) {
    for (int32_t j = tid; j < comp_len; j += 256) {
      if (__ldg(s_row + j) > -INFINITY) {
        const uint32_t slot = atomicAdd(&sm_cnt, 1u);
        if (slot < static_cast<uint32_t>(index_topk)) sm_idxs[slot] = j;
      }
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      sm_prefix = 0u;
      sm_rem = static_cast<uint32_t>(index_topk);
    }
    __syncthreads();

    uint32_t prefix = 0u;
    uint32_t rem = static_cast<uint32_t>(index_topk);
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - pass * 8;
      const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
      sm_hist[tid] = 0u;
      __syncthreads();
      const int32_t lane = tid & 31;
      const int32_t cl_aligned = (comp_len + 255) & ~255;
      for (int32_t base = 0; base < cl_aligned; base += 256) {
        const int32_t j = base + tid;
        bool match = false;
        uint32_t bucket = 0u;
        if (j < comp_len) {
          const float sc = __ldg(s_row + j);
          if (sc > -INFINITY) {
            const uint32_t key = float_to_sortable_u32(sc);
            if ((key & mask) == prefix) {
              match = true;
              bucket = (key >> shift) & 0xFFu;
            }
          }
        }
        const uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
        if (match) {
#if __CUDA_ARCH__ >= 700
          const uint32_t peers = __match_any_sync(active, bucket);
          if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
            atomicAdd(&sm_hist[bucket], static_cast<uint32_t>(__popc(peers)));
          }
#else
          (void)active;
          atomicAdd(&sm_hist[bucket], 1u);
#endif
        }
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u, chosen_bin = 0u;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
          const uint32_t cnt = sm_hist[bin];
          if (acc + cnt >= rem) {
            chosen_bin = static_cast<uint32_t>(bin);
            rem -= acc;
            found = true;
            break;
          }
          acc += cnt;
        }
        sm_prefix = found ? (prefix | (chosen_bin << shift)) : 0u;
        sm_rem = found ? rem : static_cast<uint32_t>(index_topk);
      }
      __syncthreads();
      prefix = sm_prefix;
      rem = sm_rem;
    }

    for (int32_t j = tid; j < comp_len; j += 256) {
      const float sc = __ldg(s_row + j);
      if (sc > -INFINITY && float_to_sortable_u32(sc) > prefix) {
        const uint32_t slot = atomicAdd(&sm_cnt, 1u);
        if (slot < static_cast<uint32_t>(index_topk)) sm_idxs[slot] = j;
      }
    }
    __syncthreads();
    for (int32_t base = 0; base < comp_len && sm_cnt < static_cast<uint32_t>(index_topk); base += 256) {
      const int32_t j = base + tid;
      bool match = false;
      if (j < comp_len) {
        const float sc = __ldg(s_row + j);
        match = (sc > -INFINITY) && (float_to_sortable_u32(sc) == prefix);
      }
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, match);
      const int32_t lane = tid & 31;
      const int32_t warp = tid >> 5;
      if (lane == 0) sm_hist[warp] = static_cast<uint32_t>(__popc(wmask));
      __syncthreads();
      if (tid == 0) {
        uint32_t run = sm_cnt;
        for (int w = 0; w < 8; ++w) {
          const uint32_t c = sm_hist[w];
          sm_hist[w] = run;
          run += c;
        }
        sm_cnt = run;
      }
      __syncthreads();
      if (match) {
        const uint32_t slot = sm_hist[warp] + static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
        if (slot < static_cast<uint32_t>(index_topk)) sm_idxs[slot] = j;
      }
      __syncthreads();
    }
  }

  const uint32_t valid_cnt = min(sm_cnt, static_cast<uint32_t>(index_topk));
  int32_t sort_n = 1;
  while (sort_n < index_topk) sort_n <<= 1;
  for (int32_t i = tid; i < sort_n; i += 256) {
    if (static_cast<uint32_t>(i) >= valid_cnt) sm_idxs[i] = 0x7FFFFFFF;
  }
  __syncthreads();

  for (int32_t k = 2; k <= sort_n; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < sort_n; i += 256) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = sm_idxs[i];
          const int32_t b = sm_idxs[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            sm_idxs[i] = b;
            sm_idxs[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int32_t i = tid; i < index_topk; i += 256) {
    const int32_t v = sm_idxs[i];
    dst[i] = (v == 0x7FFFFFFF) ? -1 : v;
  }
}

/* ============================================================================
 * 3. Unified Sparse Multi-Head Attention (BF16 & §2.4.4 MXFP8-SWA + NVFP4-DSA)
 *    0-ULP bit-exact across packed vs fake-quant BF16, 0 register spills, M-invariant!
 * ============================================================================ */

enum CsaKvFmt { kCsaBf16 = 0, kCsaMxfp8 = 1, kCsaNvfp4 = 2 };

template <CsaKvFmt kFmt>
__device__ __forceinline__ float4 csa_decode_kv4(const uint8_t* row, int32_t tid) {
  if constexpr (kFmt == kCsaBf16) {
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(row) + tid);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
    return make_float4(a.x, a.y, b.x, b.y);
  } else if constexpr (kFmt == kCsaMxfp8) {
    const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(row) + tid);
    const float sc = csa_ue8m0_to_float(__ldg(row + 512 + (tid >> 3)));
    const float2 a = csa_fp8x2_to_f2(static_cast<uint16_t>(pv & 0xFFFFu));
    const float2 b = csa_fp8x2_to_f2(static_cast<uint16_t>(pv >> 16));
    return make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
  } else {
    const uint16_t pv = __ldg(reinterpret_cast<const uint16_t*>(row) + tid);
    const float sc = csa_fp8_e4m3_to_f32(__ldg(row + 256 + (tid >> 2)));
    const float2 a = csa_fp4x2_to_f2(static_cast<uint8_t>(pv & 0xFFu));
    const float2 b = csa_fp4x2_to_f2(static_cast<uint8_t>(pv >> 8));
    return make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
  }
}

template <CsaKvFmt kFmt>
struct CsaBatch4Loader {
  uint32_t p0, p1, p2, p3, sc_pack;
  uint2 b0, b1, b2, b3;

  __device__ __forceinline__ void load(const uint8_t* r0, const uint8_t* r1,
                                       const uint8_t* r2, const uint8_t* r3, int32_t tid) {
    if constexpr (kFmt == kCsaBf16) {
      b0 = __ldg(reinterpret_cast<const uint2*>(r0) + tid);
      b1 = __ldg(reinterpret_cast<const uint2*>(r1) + tid);
      b2 = __ldg(reinterpret_cast<const uint2*>(r2) + tid);
      b3 = __ldg(reinterpret_cast<const uint2*>(r3) + tid);
    } else if constexpr (kFmt == kCsaMxfp8) {
      const int32_t b32 = tid >> 3;
      p0 = __ldg(reinterpret_cast<const uint32_t*>(r0) + tid);
      p1 = __ldg(reinterpret_cast<const uint32_t*>(r1) + tid);
      p2 = __ldg(reinterpret_cast<const uint32_t*>(r2) + tid);
      p3 = __ldg(reinterpret_cast<const uint32_t*>(r3) + tid);
      sc_pack = static_cast<uint32_t>(__ldg(r0 + 512 + b32)) |
                (static_cast<uint32_t>(__ldg(r1 + 512 + b32)) << 8) |
                (static_cast<uint32_t>(__ldg(r2 + 512 + b32)) << 16) |
                (static_cast<uint32_t>(__ldg(r3 + 512 + b32)) << 24);
    } else {
      const int32_t b16 = tid >> 2;
      p0 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r0) + tid)) |
           (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r1) + tid)) << 16);
      p1 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r2) + tid)) |
           (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r3) + tid)) << 16);
      sc_pack = static_cast<uint32_t>(__ldg(r0 + 256 + b16)) |
                (static_cast<uint32_t>(__ldg(r1 + 256 + b16)) << 8) |
                (static_cast<uint32_t>(__ldg(r2 + 256 + b16)) << 16) |
                (static_cast<uint32_t>(__ldg(r3 + 256 + b16)) << 24);
    }
  }

  template <int kIdx>
  __device__ __forceinline__ float4 decode() const {
    if constexpr (kFmt == kCsaBf16) {
      const uint2 kv = (kIdx == 0) ? b0 : ((kIdx == 1) ? b1 : ((kIdx == 2) ? b2 : b3));
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
      const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
      return make_float4(a.x, a.y, b.x, b.y);
    } else if constexpr (kFmt == kCsaMxfp8) {
      const uint32_t pv = (kIdx == 0) ? p0 : ((kIdx == 1) ? p1 : ((kIdx == 2) ? p2 : p3));
      const float sc = csa_ue8m0_to_float(static_cast<uint8_t>((sc_pack >> (kIdx * 8)) & 0xFFu));
      const float2 a = csa_fp8x2_to_f2(static_cast<uint16_t>(pv & 0xFFFFu));
      const float2 b = csa_fp8x2_to_f2(static_cast<uint16_t>(pv >> 16));
      return make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
    } else {
      const uint32_t pk = (kIdx < 2) ? p0 : p1;
      const uint32_t sh = (kIdx & 1) ? 16u : 0u;
      const float sc = csa_fp8_e4m3_to_f32(static_cast<uint8_t>((sc_pack >> (kIdx * 8)) & 0xFFu));
      const float2 a = csa_fp4x2_to_f2(static_cast<uint8_t>((pk >> sh) & 0xFFu));
      const float2 b = csa_fp4x2_to_f2(static_cast<uint8_t>((pk >> (sh + 8u)) & 0xFFu));
      return make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
    }
  }
};

template <bool kPacked>
__launch_bounds__(128)
__global__ void dsv41_sparse_attn_d512_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_win,
    int32_t win_len,
    const uint8_t* __restrict__ kv_new,
    const uint8_t* __restrict__ kv_comp,
    const float* __restrict__ attn_sink_f32,
    const int32_t* __restrict__ win_idxs,
    int32_t win_k,
    const int32_t* __restrict__ comp_idxs,
    int32_t comp_k,
    int32_t num_tokens,
    int32_t num_heads,
    float softmax_scale,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (h >= num_heads || t >= num_tokens) return;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __nv_bfloat16* q_ptr = q_bf16 + (static_cast<size_t>(t) * num_heads + h) * 512;
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr) + tid);
  const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
  const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
  const float q0 = qa.x, q1 = qa.y, q2 = qb.x, q3 = qb.y;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  __shared__ float sm_red[4][4];
  __shared__ float sm_dot[4];

  auto run_one = [&](float4 k) {
    const float p = csa_warp_sum(fmaf(q0, k.x, fmaf(q1, k.y, fmaf(q2, k.z, q3 * k.w))));
    if (lane == 0) sm_red[0][warp] = p;
    __syncthreads();
    if (tid == 0) {
      sm_dot[0] = ((sm_red[0][0] + sm_red[0][1]) + (sm_red[0][2] + sm_red[0][3])) * softmax_scale;
    }
    __syncthreads();
    const float s = sm_dot[0];
    const float m_new = fmaxf(m_max, s);
    const float alpha = expf(m_max - m_new);
    const float w = expf(s - m_new);
    l_sum = fmaf(l_sum, alpha, w);
    o0 = fmaf(o0, alpha, w * k.x);
    o1 = fmaf(o1, alpha, w * k.y);
    o2 = fmaf(o2, alpha, w * k.z);
    o3 = fmaf(o3, alpha, w * k.w);
    m_max = m_new;
  };

  auto run_batch4 = [&](auto& ld) {
    float p0, p1, p2, p3;
    { const float4 k = ld.template decode<0>(); p0 = csa_warp_sum(fmaf(q0, k.x, fmaf(q1, k.y, fmaf(q2, k.z, q3 * k.w)))); }
    { const float4 k = ld.template decode<1>(); p1 = csa_warp_sum(fmaf(q0, k.x, fmaf(q1, k.y, fmaf(q2, k.z, q3 * k.w)))); }
    { const float4 k = ld.template decode<2>(); p2 = csa_warp_sum(fmaf(q0, k.x, fmaf(q1, k.y, fmaf(q2, k.z, q3 * k.w)))); }
    { const float4 k = ld.template decode<3>(); p3 = csa_warp_sum(fmaf(q0, k.x, fmaf(q1, k.y, fmaf(q2, k.z, q3 * k.w)))); }
    if (lane == 0) {
      sm_red[0][warp] = p0; sm_red[1][warp] = p1; sm_red[2][warp] = p2; sm_red[3][warp] = p3;
    }
    __syncthreads();
    if (tid < 4) {
      sm_dot[tid] = ((sm_red[tid][0] + sm_red[tid][1]) + (sm_red[tid][2] + sm_red[tid][3])) * softmax_scale;
    }
    __syncthreads();

    const float s0 = sm_dot[0], s1 = sm_dot[1], s2 = sm_dot[2], s3 = sm_dot[3];
    const float m_new = fmaxf(m_max, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
    const float alpha = expf(m_max - m_new);
    const float w0 = expf(s0 - m_new), w1 = expf(s1 - m_new), w2 = expf(s2 - m_new), w3 = expf(s3 - m_new);
    l_sum = fmaf(l_sum, alpha, (w0 + w1) + (w2 + w3));

    const float4 k0 = ld.template decode<0>();
    const float4 k1 = ld.template decode<1>();
    const float4 k2 = ld.template decode<2>();
    const float4 k3 = ld.template decode<3>();
    o0 = fmaf(o0, alpha, fmaf(w0, k0.x, fmaf(w1, k1.x, fmaf(w2, k2.x, w3 * k3.x))));
    o1 = fmaf(o1, alpha, fmaf(w0, k0.y, fmaf(w1, k1.y, fmaf(w2, k2.y, w3 * k3.y))));
    o2 = fmaf(o2, alpha, fmaf(w0, k0.z, fmaf(w1, k1.z, fmaf(w2, k2.z, w3 * k3.z))));
    o3 = fmaf(o3, alpha, fmaf(w0, k0.w, fmaf(w1, k1.w, fmaf(w2, k2.w, w3 * k3.w))));
    m_max = m_new;
  };

  constexpr CsaKvFmt kWinFmt = kPacked ? kCsaMxfp8 : kCsaBf16;
  constexpr CsaKvFmt kCompFmt = kPacked ? kCsaNvfp4 : kCsaBf16;
  constexpr size_t kWinRowBytes = kPacked ? 528ULL : 1024ULL;
  constexpr size_t kCompRowBytes = kPacked ? 288ULL : 1024ULL;

  auto win_row_ptr = [&](int32_t idx) -> const uint8_t* {
    return (idx < win_len) ? (kv_win + static_cast<size_t>(idx) * kWinRowBytes)
                           : (kv_new + static_cast<size_t>(idx - win_len) * kWinRowBytes);
  };

  if (win_idxs && win_k > 0) {
    const int32_t* w_row = win_idxs + static_cast<size_t>(t) * win_k;
    int32_t i = 0;
    while (i < win_k) {
      const int32_t idx0 = __ldg(w_row + i);
      if (idx0 < 0) break;
      if (i + 3 < win_k) {
        const int32_t idx1 = __ldg(w_row + i + 1);
        const int32_t idx2 = __ldg(w_row + i + 2);
        const int32_t idx3 = __ldg(w_row + i + 3);
        if ((idx1 | idx2 | idx3) >= 0) {
          CsaBatch4Loader<kWinFmt> ld;
          ld.load(win_row_ptr(idx0), win_row_ptr(idx1), win_row_ptr(idx2), win_row_ptr(idx3), tid);
          run_batch4(ld);
          i += 4;
          continue;
        }
      }
      run_one(csa_decode_kv4<kWinFmt>(win_row_ptr(idx0), tid));
      ++i;
    }
  }

  if (kv_comp && comp_idxs && comp_k > 0) {
    const int32_t* c_row = comp_idxs + static_cast<size_t>(t) * comp_k;
    int32_t i = 0;
    while (i < comp_k) {
      const int32_t idx0 = __ldg(c_row + i);
      if (idx0 < 0) break;
      if (i + 3 < comp_k) {
        const int32_t idx1 = __ldg(c_row + i + 1);
        const int32_t idx2 = __ldg(c_row + i + 2);
        const int32_t idx3 = __ldg(c_row + i + 3);
        if ((idx1 | idx2 | idx3) >= 0) {
          CsaBatch4Loader<kCompFmt> ld;
          ld.load(kv_comp + static_cast<size_t>(idx0) * kCompRowBytes,
                  kv_comp + static_cast<size_t>(idx1) * kCompRowBytes,
                  kv_comp + static_cast<size_t>(idx2) * kCompRowBytes,
                  kv_comp + static_cast<size_t>(idx3) * kCompRowBytes, tid);
          run_batch4(ld);
          i += 4;
          continue;
        }
      }
      run_one(csa_decode_kv4<kCompFmt>(kv_comp + static_cast<size_t>(idx0) * kCompRowBytes, tid));
      ++i;
    }
  }

  const float sink = attn_sink_f32 ? __ldg(attn_sink_f32 + h) : -1e30f;
  const float denom = l_sum + expf(sink - m_max);
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  const __nv_bfloat162 r0 = __floats2bfloat162_rn(o0 * inv_denom, o1 * inv_denom);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(o2 * inv_denom, o3 * inv_denom);
  uint2 ov;
  ov.x = *reinterpret_cast<const uint32_t*>(&r0);
  ov.y = *reinterpret_cast<const uint32_t*>(&r1);
  __nv_bfloat16* out_ptr = out_bf16 + (static_cast<size_t>(t) * num_heads + h) * 512;
  reinterpret_cast<uint2*>(out_ptr)[tid] = ov;
}

template <bool kPacked>
__launch_bounds__(256)
__global__ void dsv41_sparse_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_win,
    int32_t win_len,
    const uint8_t* __restrict__ kv_new,
    const uint8_t* __restrict__ kv_comp,
    const float* __restrict__ attn_sink_f32,
    const int32_t* __restrict__ win_idxs,
    int32_t win_k,
    const int32_t* __restrict__ comp_idxs,
    int32_t comp_k,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (h >= num_heads || t >= num_tokens) return;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __nv_bfloat16* q_ptr = q_bf16 + (static_cast<size_t>(t) * num_heads + h) * head_dim;
  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;
  const bool v0 = (d0 < head_dim);
  const bool v1 = (d1 < head_dim);

  const float q0 = v0 ? __bfloat162float(__ldg(q_ptr + d0)) : 0.0f;
  const float q1 = v1 ? __bfloat162float(__ldg(q_ptr + d1)) : 0.0f;
  float o0 = 0.0f, o1 = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  __shared__ float sm_red[8];
  __shared__ float sm_dot;

  const size_t win_row_bytes =
      kPacked ? (static_cast<size_t>(head_dim) + static_cast<size_t>(head_dim >> 5))
              : (static_cast<size_t>(head_dim) * 2ULL);
  const size_t comp_row_bytes =
      kPacked ? (static_cast<size_t>(head_dim >> 1) + static_cast<size_t>(head_dim >> 4))
              : (static_cast<size_t>(head_dim) * 2ULL);

  auto step_softmax = [&](float k0, float k1) {
    const float p = csa_warp_sum(fmaf(q0, k0, q1 * k1));
    if (lane == 0) sm_red[warp] = p;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += sm_red[w];
      sm_dot = tot * softmax_scale;
    }
    __syncthreads();
    const float s = sm_dot;
    const float m_new = fmaxf(m_max, s);
    const float alpha = expf(m_max - m_new);
    const float w = expf(s - m_new);
    l_sum = fmaf(l_sum, alpha, w);
    o0 = fmaf(o0, alpha, w * k0);
    o1 = fmaf(o1, alpha, w * k1);
    m_max = m_new;
  };

  if (win_idxs && win_k > 0) {
    const int32_t* w_row = win_idxs + static_cast<size_t>(t) * win_k;
    for (int32_t i = 0; i < win_k; ++i) {
      const int32_t idx = __ldg(w_row + i);
      if (idx < 0) continue;
      const uint8_t* row = (idx < win_len) ? (kv_win + static_cast<size_t>(idx) * win_row_bytes)
                                           : (kv_new + static_cast<size_t>(idx - win_len) * win_row_bytes);
      float k0 = 0.0f, k1 = 0.0f;
      if constexpr (kPacked) {
        if (v0) k0 = csa_fp8_e4m3_to_f32(__ldg(row + d0)) * csa_ue8m0_to_float(__ldg(row + head_dim + (d0 >> 5)));
        if (v1) k1 = csa_fp8_e4m3_to_f32(__ldg(row + d1)) * csa_ue8m0_to_float(__ldg(row + head_dim + (d1 >> 5)));
      } else {
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(row);
        if (v0) k0 = __bfloat162float(__ldg(rb + d0));
        if (v1) k1 = __bfloat162float(__ldg(rb + d1));
      }
      step_softmax(k0, k1);
    }
  }

  if (kv_comp && comp_idxs && comp_k > 0) {
    const int32_t* c_row = comp_idxs + static_cast<size_t>(t) * comp_k;
    for (int32_t i = 0; i < comp_k; ++i) {
      const int32_t idx = __ldg(c_row + i);
      if (idx < 0) continue;
      const uint8_t* row = kv_comp + static_cast<size_t>(idx) * comp_row_bytes;
      float k0 = 0.0f, k1 = 0.0f;
      if constexpr (kPacked) {
        if (v0) {
          const uint8_t b = __ldg(row + (d0 >> 1));
          const uint8_t nib = (d0 & 1) ? (b >> 4) : (b & 0x0Fu);
          k0 = csa_e2m1_nibble_to_f32(nib) * csa_fp8_e4m3_to_f32(__ldg(row + (head_dim >> 1) + (d0 >> 4)));
        }
        if (v1) {
          const uint8_t b = __ldg(row + (d1 >> 1));
          const uint8_t nib = (d1 & 1) ? (b >> 4) : (b & 0x0Fu);
          k1 = csa_e2m1_nibble_to_f32(nib) * csa_fp8_e4m3_to_f32(__ldg(row + (head_dim >> 1) + (d1 >> 4)));
        }
      } else {
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(row);
        if (v0) k0 = __bfloat162float(__ldg(rb + d0));
        if (v1) k1 = __bfloat162float(__ldg(rb + d1));
      }
      step_softmax(k0, k1);
    }
  }

  const float sink = attn_sink_f32 ? __ldg(attn_sink_f32 + h) : -1e30f;
  const float denom = l_sum + expf(sink - m_max);
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  __nv_bfloat16* out_ptr = out_bf16 + (static_cast<size_t>(t) * num_heads + h) * head_dim;
  if (v0) out_ptr[d0] = __float2bfloat16_rn(o0 * inv_denom);
  if (v1) out_ptr[d1] = __float2bfloat16_rn(o1 * inv_denom);
}

/* ============================================================================
 * 4. DSpark Markov Head Step & Confidence Probs
 * ============================================================================ */

__launch_bounds__(256)
__global__ void dsv41_dspark_markov_copy_embed_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ prev_tok,
    int32_t rank,
    __nv_bfloat16* __restrict__ out_embed) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rank) return;
  const int32_t tok = __ldg(prev_tok);
  out_embed[i] = __ldg(embed_table + static_cast<size_t>(tok) * rank + i);
}

__launch_bounds__(256)
__global__ void dsv41_dspark_markov_add_r256_kernel(
    float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ markov_embed,
    const __nv_bfloat16* __restrict__ markov_head,
    int32_t vocab_size) {
  __shared__ float sm_emb[256];
  const int32_t tid = threadIdx.x;
  sm_emb[tid] = __bfloat162float(__ldg(markov_embed + tid));
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (v >= vocab_size) return;

  const uint4 hv = __ldg(reinterpret_cast<const uint4*>(markov_head + static_cast<size_t>(v) * 256) + lane);
  const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
  const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
  const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
  const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
  const int32_t r0 = lane * 8;
  float acc = h0.x * sm_emb[r0 + 0];
  acc = fmaf(h0.y, sm_emb[r0 + 1], acc);
  acc = fmaf(h1.x, sm_emb[r0 + 2], acc);
  acc = fmaf(h1.y, sm_emb[r0 + 3], acc);
  acc = fmaf(h2.x, sm_emb[r0 + 4], acc);
  acc = fmaf(h2.y, sm_emb[r0 + 5], acc);
  acc = fmaf(h3.x, sm_emb[r0 + 6], acc);
  acc = fmaf(h3.y, sm_emb[r0 + 7], acc);
  acc = csa_warp_sum(acc);
  if (lane == 0) logits_f32[v] += acc;
}

__launch_bounds__(256)
__global__ void dsv41_dspark_markov_add_kernel(
    float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ markov_embed,
    const __nv_bfloat16* __restrict__ markov_head,
    int32_t vocab_size,
    int32_t rank) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (v >= vocab_size) return;
  const __nv_bfloat16* h_row = markov_head + static_cast<size_t>(v) * rank;
  float acc = 0.0f;
  for (int32_t r = lane; r < rank; r += 32) {
    acc = fmaf(__bfloat162float(__ldg(h_row + r)), __bfloat162float(__ldg(markov_embed + r)), acc);
  }
  acc = csa_warp_sum(acc);
  if (lane == 0) logits_f32[v] += acc;
}

__launch_bounds__(256)
__global__ void dsv41_dspark_confidence_probs_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ markov_emb_bf16,
    const float* __restrict__ conf_proj_f32,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t markov_rank,
    float* __restrict__ out_probs_f32) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= block_size) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __nv_bfloat16* hr = hidden_bf16 + static_cast<size_t>(b) * hidden_dim;
  const __nv_bfloat16* mr = markov_emb_bf16 + static_cast<size_t>(b) * markov_rank;
  const float* w_h = conf_proj_f32;
  const float* w_m = conf_proj_f32 + hidden_dim;

  double acc = 0.0;
  for (int32_t d = tid; d < hidden_dim; d += 256) {
    acc += static_cast<double>(__bfloat162float(__ldg(hr + d))) * static_cast<double>(__ldg(w_h + d));
  }
  for (int32_t r = tid; r < markov_rank; r += 256) {
    acc += static_cast<double>(__bfloat162float(__ldg(mr + r))) * static_cast<double>(__ldg(w_m + r));
  }

  acc = csa_warp_sum_f64(acc);
  __shared__ double sm_acc[8];
  if (lane == 0) sm_acc[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_acc[w];
    out_probs_f32[b] = static_cast<float>(1.0 / (1.0 + exp(-tot)));
  }
}

/* ============================================================================
 * 5. Device-Driven Window Index & §2.4.4 True Packed Low-Bit KV Packers
 * ============================================================================ */

__launch_bounds__(256)
__global__ void dsv41_build_win_idxs_devpos_kernel(
    const int32_t* __restrict__ start_pos_dev,
    int32_t num_tokens,
    int32_t win_len,
    int32_t mode,
    int32_t* __restrict__ out_win_idxs) {
  const int32_t stride = (mode == 0) ? win_len : (win_len + num_tokens);
  const int32_t total = num_tokens * stride;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t t = idx / stride;
  const int32_t j = idx - t * stride;
  const int32_t start_pos = __ldg(start_pos_dev);

  if (mode == 0) {
    const int32_t q_pos = start_pos + t;
    const int32_t p0 = max(0, q_pos - win_len + 1);
    const int32_t p = p0 + j;
    if (p > q_pos) out_win_idxs[idx] = -1;
    else if (p < start_pos) out_win_idxs[idx] = p % win_len;
    else out_win_idxs[idx] = win_len + (p - start_pos);
  } else {
    const int32_t win_valid = min(win_len, start_pos + 1);
    const int32_t p0 = max(0, start_pos - win_len + 1);
    if (j < win_valid) out_win_idxs[idx] = (p0 + j) % win_len;
    else if (j < win_valid + num_tokens) out_win_idxs[idx] = win_len + (j - win_valid);
    else out_win_idxs[idx] = -1;
  }
}

__launch_bounds__(128)
__global__ void dsv41_quant_pack_mxfp8_kv_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t rows,
    int32_t dim,
    uint8_t* __restrict__ dst_mxfp8) {
  const int32_t n_b32 = dim >> 5;
  const int32_t total_b32 = rows * n_b32;
  const int32_t qw = threadIdx.x >> 3;
  const int32_t ql = threadIdx.x & 7;
  const int32_t g_b32 = static_cast<int32_t>(blockIdx.x) * 16 + qw;
  const bool active = (g_b32 < total_b32);

  float2 f01 = make_float2(0.0f, 0.0f);
  float2 f23 = make_float2(0.0f, 0.0f);
  int32_t row = 0, b32 = 0;
  if (active) {
    row = g_b32 / n_b32;
    b32 = g_b32 - row * n_b32;
    const __nv_bfloat16* sp = src_bf16 + static_cast<size_t>(row) * dim + b32 * 32 + ql * 4;
    const uint2 qv = *reinterpret_cast<const uint2*>(sp);
    f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
  }
  float am = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o, 8));
  if (!active) return;

  const uint8_t e = csa_ue8m0_ceil(am, 1e-4f, 1.0f / 448.0f);
  const float inv = csa_ue8m0_to_inv_float(e);
  const uint8_t b0 = csa_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.x * inv)));
  const uint8_t b1 = csa_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f01.y * inv)));
  const uint8_t b2 = csa_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.x * inv)));
  const uint8_t b3 = csa_f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f23.y * inv)));

  const size_t row_bytes = static_cast<size_t>(dim) + static_cast<size_t>(n_b32);
  uint8_t* dst_row = dst_mxfp8 + static_cast<size_t>(row) * row_bytes;
  uint8_t* out_p = dst_row + b32 * 32 + ql * 4;
  if ((row_bytes & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(out_p) = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
  } else {
    out_p[0] = b0; out_p[1] = b1; out_p[2] = b2; out_p[3] = b3;
  }
  if (ql == 0) dst_row[dim + b32] = e;
}

template <bool kDevPos>
__launch_bounds__(128)
__global__ void dsv41_quant_pack_nvfp4_kv_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ start_pos_dev,
    int32_t rows_or_tokens,
    int32_t compress_ratio,
    int32_t dim,
    uint8_t* __restrict__ dst_nvfp4) {
  int32_t slot_start = 0;
  int32_t rows = rows_or_tokens;
  if constexpr (kDevPos) {
    const int32_t start_pos = __ldg(start_pos_dev);
    slot_start = start_pos / compress_ratio;
    rows = (start_pos + rows_or_tokens) / compress_ratio - slot_start;
    if (rows <= 0) return;
  }

  const int32_t n_b16 = dim >> 4;
  const int32_t total_b16 = rows * n_b16;
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hl = threadIdx.x & 15;
  const int32_t g_b16 = static_cast<int32_t>(blockIdx.x) * 8 + hw;
  const bool active = (g_b16 < total_b16);

  float v = 0.0f;
  int32_t row = 0, b16 = 0;
  if (active) {
    row = g_b16 / n_b16;
    b16 = g_b16 - row * n_b16;
    v = __bfloat162float(__ldg(src_bf16 + static_cast<size_t>(row) * dim + b16 * 16 + hl));
  }
  float am = fabsf(v);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o, 16));
  constexpr float kFloor = 6.0f / 512.0f;
  const uint8_t s_fp8 = csa_f32_to_fp8_e4m3(fmaxf(am, kFloor) * (1.0f / 6.0f));
  const float s = csa_fp8_e4m3_to_f32(s_fp8);
  const uint32_t nib = active ? static_cast<uint32_t>(csa_f32_to_e2m1_nibble(fmaxf(-6.0f, fminf(6.0f, v / s)))) : 0u;
  const uint32_t odd_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1, 16);
  if (!active) return;

  const size_t row_bytes = static_cast<size_t>(dim >> 1) + static_cast<size_t>(n_b16);
  uint8_t* dst_row = dst_nvfp4 + static_cast<size_t>(slot_start + row) * row_bytes;
  if ((hl & 1) == 0) dst_row[b16 * 8 + (hl >> 1)] = static_cast<uint8_t>(nib | (odd_nib << 4));
  if (hl == 0) dst_row[(dim >> 1) + b16] = s_fp8;
}

template <bool kDevPos>
__launch_bounds__(128)
__global__ void dsv41_quant_pack_mxfp4_kv_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ start_pos_dev,
    int32_t rows_or_tokens,
    int32_t compress_ratio,
    int32_t dim,
    uint8_t* __restrict__ dst_mxfp4) {
  int32_t slot_start = 0;
  int32_t rows = rows_or_tokens;
  if constexpr (kDevPos) {
    const int32_t start_pos = __ldg(start_pos_dev);
    slot_start = start_pos / compress_ratio;
    rows = (start_pos + rows_or_tokens) / compress_ratio - slot_start;
    if (rows <= 0) return;
  }

  const int32_t n_b32 = dim >> 5;
  const int32_t total_b32 = rows * n_b32;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t g_b32 = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (g_b32 >= total_b32) return;

  const int32_t row = g_b32 / n_b32;
  const int32_t b32 = g_b32 - row * n_b32;
  const float v = __bfloat162float(__ldg(src_bf16 + static_cast<size_t>(row) * dim + b32 * 32 + lane));
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  constexpr float kFp4Floor = 6.0f * 1.17549435e-38f;
  const uint8_t e = csa_ue8m0_ceil(am, kFp4Floor, 1.0f / 6.0f);
  const float inv = csa_ue8m0_to_inv_float(e);
  const uint32_t nib = static_cast<uint32_t>(csa_f32_to_e2m1_nibble(fmaxf(-6.0f, fminf(6.0f, v * inv))));
  const uint32_t odd_nib = __shfl_down_sync(0xFFFFFFFFu, nib, 1);

  const size_t row_bytes = static_cast<size_t>(dim >> 1) + static_cast<size_t>(n_b32);
  uint8_t* dst_row = dst_mxfp4 + static_cast<size_t>(slot_start + row) * row_bytes;
  if ((lane & 1) == 0) dst_row[b32 * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (odd_nib << 4));
  if (lane == 0) dst_row[(dim >> 1) + b32] = e;
}

__launch_bounds__(256)
__global__ void dsv41_write_ring_kv_bytes_devpos_kernel(
    const uint8_t* __restrict__ src_rows,
    const int32_t* __restrict__ start_pos_dev,
    int32_t num_tokens,
    int32_t win_len,
    int32_t row_bytes,
    uint8_t* __restrict__ dst_ring_rows) {
  const int32_t keep = min(num_tokens, win_len);
  const int32_t src_off = num_tokens - keep;
  const int32_t start_pos = __ldg(start_pos_dev);
  if ((row_bytes & 15) == 0 &&
      (((reinterpret_cast<uintptr_t>(src_rows) | reinterpret_cast<uintptr_t>(dst_ring_rows)) & 15u) == 0u)) {
    const int32_t n_u4 = row_bytes >> 4;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= keep * n_u4) return;
    const int32_t k = idx / n_u4;
    const int32_t c = idx - k * n_u4;
    const int32_t ring_row = (start_pos + src_off + k) % win_len;
    const uint4* sv = reinterpret_cast<const uint4*>(src_rows + static_cast<size_t>(src_off + k) * row_bytes);
    uint4* dv = reinterpret_cast<uint4*>(dst_ring_rows + static_cast<size_t>(ring_row) * row_bytes);
    dv[c] = __ldg(sv + c);
  } else {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= keep * row_bytes) return;
    const int32_t k = idx / row_bytes;
    const int32_t b = idx - k * row_bytes;
    const int32_t ring_row = (start_pos + src_off + k) % win_len;
    dst_ring_rows[static_cast<size_t>(ring_row) * row_bytes + b] =
        __ldg(src_rows + static_cast<size_t>(src_off + k) * row_bytes + b);
  }
}

template <bool kMxfp4, bool kDevPos>
int32_t launch_dsv41_indexer_score_topk_impl(
    void* stream,
    const void* q_bf16,
    const void* k_cache,
    const void* weights_bf16,
    const int32_t* start_pos_dev,
    int32_t start_pos_host,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total_or_stride,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t index_topk,
    int32_t is_candidate_source,
    int32_t uses_candidates,
    int32_t candidate_topk_blocks,
    int32_t candidate_block_size,
    float* scratch_scores_f32,
    uint8_t* candidates_mask_u8,
    int32_t* out_topk_idxs) {
  if (num_tokens < 0 || compress_ratio <= 0 || index_n_heads <= 0 || index_head_dim <= 0 ||
      index_head_dim > 256 || index_topk <= 0 || index_topk > 1024 ||
      (kMxfp4 && (index_head_dim & 31) != 0) ||
      (kDevPos && (compress_total_or_stride <= 0 || !start_pos_dev))) {
    return -1;
  }
  if (num_tokens == 0) return 0;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  if (!kDevPos && compress_total_or_stride <= 0) {
    cudaMemsetAsync(out_topk_idxs, 0xFF, static_cast<size_t>(num_tokens) * index_topk * sizeof(int32_t), cu);
    return 0;
  }
  if (!q_bf16 || !k_cache || !weights_bf16 || !scratch_scores_f32 || !out_topk_idxs) return -1;

  const uint32_t gx = kDevPos ? 256u : std::min<uint32_t>(1024u, static_cast<uint32_t>((compress_total_or_stride + 3) / 4));
  const dim3 score_grid(gx, static_cast<uint32_t>(num_tokens));
  dsv41_indexer_score_kernel<kMxfp4, kDevPos><<<score_grid, 128, 0, cu>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), k_cache,
      static_cast<const __nv_bfloat16*>(weights_bf16), start_pos_dev, start_pos_host,
      num_tokens, compress_ratio, compress_total_or_stride, index_n_heads, index_head_dim,
      uses_candidates, candidates_mask_u8, scratch_scores_f32);

  if (is_candidate_source && candidates_mask_u8 && candidate_topk_blocks > 0 && candidate_block_size > 0) {
    dsv41_select_candidates_kernel<kDevPos><<<static_cast<uint32_t>(num_tokens), 256, 0, cu>>>(
        scratch_scores_f32, start_pos_dev, start_pos_host, num_tokens, compress_ratio,
        compress_total_or_stride, candidate_topk_blocks, candidate_block_size, candidates_mask_u8);
  }
  dsv41_indexer_topk_sort_kernel<kDevPos><<<static_cast<uint32_t>(num_tokens), 256, 0, cu>>>(
      scratch_scores_f32, start_pos_dev, start_pos_host, num_tokens, compress_ratio,
      compress_total_or_stride, index_topk, out_topk_idxs);

  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

template <bool kPacked>
int32_t launch_dsv41_sparse_attn_impl(
    void* stream,
    const void* q_bf16,
    const void* kv_win,
    int32_t win_len,
    const void* kv_new,
    const void* kv_comp,
    const float* attn_sink_f32,
    const int32_t* win_idxs_dev,
    int32_t win_k,
    const int32_t* comp_idxs_dev,
    int32_t comp_k,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale,
    void* out_bf16) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 512 ||
      (kPacked && (head_dim & 31) != 0)) {
    return -1;
  }
  if (num_tokens == 0) return 0;
  if (!q_bf16 || !kv_win || !out_bf16) return -1;
  const dim3 grid(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_tokens));
  const bool aligned =
      kPacked
          ? ((((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(out_bf16)) & 7u) == 0u) &&
             (((reinterpret_cast<uintptr_t>(kv_win) | reinterpret_cast<uintptr_t>(kv_new)) & 3u) == 0u) &&
             ((reinterpret_cast<uintptr_t>(kv_comp) & 1u) == 0u))
          : (((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(kv_win) |
               reinterpret_cast<uintptr_t>(kv_new) | reinterpret_cast<uintptr_t>(kv_comp) |
               reinterpret_cast<uintptr_t>(out_bf16)) & 7u) == 0u);
  if (head_dim == 512 && aligned) {
    dsv41_sparse_attn_d512_kernel<kPacked><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const uint8_t*>(kv_win), win_len,
        static_cast<const uint8_t*>(kv_new), static_cast<const uint8_t*>(kv_comp),
        attn_sink_f32, win_idxs_dev, win_k, comp_idxs_dev, comp_k,
        num_tokens, num_heads, softmax_scale, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    dsv41_sparse_attn_generic_kernel<kPacked><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const uint8_t*>(kv_win), win_len,
        static_cast<const uint8_t*>(kv_new), static_cast<const uint8_t*>(kv_comp),
        attn_sink_f32, win_idxs_dev, win_k, comp_idxs_dev, comp_k,
        num_tokens, num_heads, head_dim, softmax_scale, static_cast<__nv_bfloat16*>(out_bf16));
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

static constexpr int32_t kDsv41MaxCommitWin = 64;
static constexpr int32_t kDsv41MaxCommitComp = 64;

struct Dsv41CommitVerifyBatchMeta {
  const uint8_t* win_src[kDsv41MaxCommitWin];
  uint8_t* win_dst[kDsv41MaxCommitWin];
  const uint8_t* comp_src[kDsv41MaxCommitComp];
  uint8_t* comp_dst[kDsv41MaxCommitComp];
};

__launch_bounds__(256)
__global__ void dsv41_commit_verify_kv_batch_kernel(
    const __grid_constant__ Dsv41CommitVerifyBatchMeta meta,
    int32_t num_win_layers,
    int32_t accepted_count,
    int32_t start_pos,
    int32_t win_len,
    int32_t win_row_bytes,
    int32_t num_comp_copies,
    int32_t comp_row_bytes) {
  const int32_t job = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (job < num_win_layers) {
    const uint8_t* src = meta.win_src[job];
    uint8_t* dst = meta.win_dst[job];
    const int32_t keep = (accepted_count < win_len) ? accepted_count : win_len;
    const int32_t src_off = accepted_count - keep;
    const int32_t first_pos = start_pos + src_off;
    const bool vec16 = ((win_row_bytes & 15) == 0) &&
                       (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (vec16) {
      const int32_t row_w = win_row_bytes >> 4;
      const int32_t total = keep * row_w;
      if (tid >= total) return;
      const int32_t r = tid / row_w;
      const int32_t w = tid - r * row_w;
      const int32_t dst_slot = (first_pos + r) % win_len;
      const auto* s16 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_off + r) * win_row_bytes);
      auto* d16 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(dst_slot) * win_row_bytes);
      d16[w] = s16[w];
    } else {
      const int32_t total = keep * win_row_bytes;
      if (tid >= total) return;
      const int32_t r = tid / win_row_bytes;
      const int32_t b = tid - r * win_row_bytes;
      const int32_t dst_slot = (first_pos + r) % win_len;
      dst[static_cast<size_t>(dst_slot) * win_row_bytes + b] =
          src[static_cast<size_t>(src_off + r) * win_row_bytes + b];
    }
    return;
  }
  const int32_t c = job - num_win_layers;
  if (c >= num_comp_copies) return;
  const uint8_t* src = meta.comp_src[c];
  uint8_t* dst = meta.comp_dst[c];
  const bool vec16 = ((comp_row_bytes & 15) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
  if (vec16) {
    const int32_t total = comp_row_bytes >> 4;
    if (tid >= total) return;
    reinterpret_cast<uint4*>(dst)[tid] = reinterpret_cast<const uint4*>(src)[tid];
  } else {
    if (tid >= comp_row_bytes) return;
    dst[tid] = src[tid];
  }
}

static inline int32_t dsv41_csa_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

template <bool kMxfp4, bool kDevPos>
static int32_t launch_dsv41_quant_pack_fp4_kv(
    void* stream, const void* src_bf16, const int32_t* start_pos_dev,
    int32_t count, int32_t compress_ratio, int32_t dim, void* dst) {
  constexpr int32_t kMask = kMxfp4 ? 31 : 15;
  if (count < 0 || dim <= 0 || (dim & kMask) != 0 || (kDevPos && (compress_ratio <= 0 || !start_pos_dev))) return -1;
  if (count == 0) return 0;
  if (!src_bf16 || !dst) return -1;
  const int32_t max_rows = kDevPos ? ((count + compress_ratio - 1) / compress_ratio) : count;
  if constexpr (kMxfp4) {
    const int32_t total = max_rows * (dim >> 5);
    dsv41_quant_pack_mxfp4_kv_kernel<kDevPos><<<static_cast<uint32_t>((total + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), start_pos_dev, count, kDevPos ? compress_ratio : 1, dim,
        static_cast<uint8_t*>(dst));
  } else {
    const int32_t total = max_rows * (dim >> 4);
    dsv41_quant_pack_nvfp4_kv_kernel<kDevPos><<<static_cast<uint32_t>((total + 7) / 8), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), start_pos_dev, count, kDevPos ? compress_ratio : 1, dim,
        static_cast<uint8_t*>(dst));
  }
  return dsv41_csa_last_err();
}

}  // namespace

extern "C" {

int32_t loom_dsv41_compressor_ratio2_pool(
    void* stream, const float* kv_f32, const float* gate_f32, float* state_kv_f32, float* state_score_f32,
    int32_t start_pos, int32_t num_tokens, int32_t head_dim, void* out_pooled_bf16) {
  if (num_tokens < 0 || head_dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!kv_f32 || !gate_f32 || !state_kv_f32 || !state_score_f32) return -1;
  dsv41_compressor_ratio2_pool_kernel<false><<<static_cast<uint32_t>((head_dim + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      kv_f32, gate_f32, state_kv_f32, state_score_f32, nullptr, start_pos, num_tokens, head_dim, 0,
      static_cast<__nv_bfloat16*>(out_pooled_bf16), nullptr);
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_compressor_ratio2_pool_devpos(
    void* stream, const float* kv_f32, const float* gate_f32, float* state_kv_f32, float* state_score_f32,
    const int32_t* start_pos_dev, int32_t num_tokens, int32_t head_dim, int32_t max_new,
    void* out_pooled_bf16, int32_t* out_comp_pos) {
  if (num_tokens < 0 || head_dim <= 0 || max_new <= 0 || !kv_f32 || !gate_f32 ||
      !state_kv_f32 || !state_score_f32 || !start_pos_dev || !out_pooled_bf16) return -1;
  if (num_tokens == 0) return 0;
  dsv41_compressor_ratio2_pool_kernel<true><<<static_cast<uint32_t>((head_dim + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      kv_f32, gate_f32, state_kv_f32, state_score_f32, start_pos_dev, 0, num_tokens, head_dim, max_new,
      static_cast<__nv_bfloat16*>(out_pooled_bf16), out_comp_pos);
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_indexer_score_topk(
    void* stream, const void* q_bf16, const void* k_cache_bf16, const void* weights_bf16,
    int32_t start_pos, int32_t num_tokens, int32_t compress_ratio, int32_t compress_total,
    int32_t index_n_heads, int32_t index_head_dim, int32_t index_topk,
    int32_t is_candidate_source, int32_t uses_candidates,
    int32_t candidate_topk_blocks, int32_t candidate_block_size,
    float* scratch_scores_f32, uint8_t* candidates_mask_u8, int32_t* out_topk_idxs) {
  return launch_dsv41_indexer_score_topk_impl<false, false>(
      stream, q_bf16, k_cache_bf16, weights_bf16, nullptr, start_pos, num_tokens, compress_ratio,
      compress_total, index_n_heads, index_head_dim, index_topk, is_candidate_source, uses_candidates,
      candidate_topk_blocks, candidate_block_size, scratch_scores_f32, candidates_mask_u8, out_topk_idxs);
}

int32_t loom_dsv41_indexer_score_topk_mxfp4(
    void* stream, const void* q_bf16, const void* k_cache_mxfp4, const void* weights_bf16,
    int32_t start_pos, int32_t num_tokens, int32_t compress_ratio, int32_t compress_total,
    int32_t index_n_heads, int32_t index_head_dim, int32_t index_topk,
    int32_t is_candidate_source, int32_t uses_candidates,
    int32_t candidate_topk_blocks, int32_t candidate_block_size,
    float* scratch_scores_f32, uint8_t* candidates_mask_u8, int32_t* out_topk_idxs) {
  return launch_dsv41_indexer_score_topk_impl<true, false>(
      stream, q_bf16, k_cache_mxfp4, weights_bf16, nullptr, start_pos, num_tokens, compress_ratio,
      compress_total, index_n_heads, index_head_dim, index_topk, is_candidate_source, uses_candidates,
      candidate_topk_blocks, candidate_block_size, scratch_scores_f32, candidates_mask_u8, out_topk_idxs);
}

int32_t loom_dsv41_indexer_score_topk_mxfp4_devpos(
    void* stream, const void* q_bf16, const void* k_cache_mxfp4, const void* weights_bf16,
    const int32_t* start_pos_dev, int32_t num_tokens, int32_t compress_ratio, int32_t scores_stride,
    int32_t index_n_heads, int32_t index_head_dim, int32_t index_topk,
    int32_t is_candidate_source, int32_t uses_candidates,
    int32_t candidate_topk_blocks, int32_t candidate_block_size,
    float* scratch_scores_f32, uint8_t* candidates_mask_u8, int32_t* out_topk_idxs) {
  return launch_dsv41_indexer_score_topk_impl<true, true>(
      stream, q_bf16, k_cache_mxfp4, weights_bf16, start_pos_dev, 0, num_tokens, compress_ratio,
      scores_stride, index_n_heads, index_head_dim, index_topk, is_candidate_source, uses_candidates,
      candidate_topk_blocks, candidate_block_size, scratch_scores_f32, candidates_mask_u8, out_topk_idxs);
}

int32_t loom_dsv41_sparse_attn_bf16(
    void* stream, const void* q_bf16, const void* kv_win_bf16, int32_t win_len,
    const void* kv_new_bf16, const void* kv_comp_bf16, const float* attn_sink_f32,
    const int32_t* win_idxs_dev, int32_t win_k, const int32_t* comp_idxs_dev, int32_t comp_k,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float softmax_scale, void* out_bf16) {
  return launch_dsv41_sparse_attn_impl<false>(
      stream, q_bf16, kv_win_bf16, win_len, kv_new_bf16, kv_comp_bf16, attn_sink_f32,
      win_idxs_dev, win_k, comp_idxs_dev, comp_k, num_tokens, num_heads, head_dim, softmax_scale, out_bf16);
}

int32_t loom_dsv41_sparse_attn_packed(
    void* stream, const void* q_bf16, const void* kv_win_mxfp8, int32_t win_len,
    const void* kv_new_mxfp8, const void* kv_comp_nvfp4, const float* attn_sink_f32,
    const int32_t* win_idxs_dev, int32_t win_k, const int32_t* comp_idxs_dev, int32_t comp_k,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float softmax_scale, void* out_bf16) {
  return launch_dsv41_sparse_attn_impl<true>(
      stream, q_bf16, kv_win_mxfp8, win_len, kv_new_mxfp8, kv_comp_nvfp4, attn_sink_f32,
      win_idxs_dev, win_k, comp_idxs_dev, comp_k, num_tokens, num_heads, head_dim, softmax_scale, out_bf16);
}

int32_t loom_dsv41_dspark_markov_step(
    void* stream, float* inout_logits_f32, const void* markov_embed_table_bf16,
    const void* markov_head_bf16, const int32_t* prev_tok_dev,
    int32_t vocab_size, int32_t markov_rank, void* out_markov_embed_bf16, int32_t* out_next_tok_dev) {
  if (vocab_size <= 0 || markov_rank <= 0 || !inout_logits_f32 || !markov_embed_table_bf16 ||
      !markov_head_bf16 || !prev_tok_dev || !out_markov_embed_bf16 || !out_next_tok_dev) return -1;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  dsv41_dspark_markov_copy_embed_kernel<<<static_cast<uint32_t>((markov_rank + 255) / 256), 256, 0, cu>>>(
      static_cast<const __nv_bfloat16*>(markov_embed_table_bf16), prev_tok_dev, markov_rank,
      static_cast<__nv_bfloat16*>(out_markov_embed_bf16));
  const uint32_t add_grid = static_cast<uint32_t>((vocab_size + 7) / 8);
  if (markov_rank == 256 && ((reinterpret_cast<uintptr_t>(markov_head_bf16) & 15u) == 0u)) {
    dsv41_dspark_markov_add_r256_kernel<<<add_grid, 256, 0, cu>>>(
        inout_logits_f32, static_cast<const __nv_bfloat16*>(out_markov_embed_bf16),
        static_cast<const __nv_bfloat16*>(markov_head_bf16), vocab_size);
  } else {
    dsv41_dspark_markov_add_kernel<<<add_grid, 256, 0, cu>>>(
        inout_logits_f32, static_cast<const __nv_bfloat16*>(out_markov_embed_bf16),
        static_cast<const __nv_bfloat16*>(markov_head_bf16), vocab_size, markov_rank);
  }
  return loom_cuda_argmax_f32(stream, inout_logits_f32, 1, vocab_size, out_next_tok_dev);
}

int32_t loom_dsv41_build_win_idxs_devpos(
    void* stream, const int32_t* start_pos_dev, int32_t num_tokens, int32_t win_len,
    int32_t mode, int32_t* out_win_idxs) {
  if (num_tokens < 0 || win_len <= 0 || !start_pos_dev || !out_win_idxs) return -1;
  if (num_tokens == 0) return 0;
  const int32_t stride = (mode == 0) ? win_len : (win_len + num_tokens);
  dsv41_build_win_idxs_devpos_kernel<<<static_cast<uint32_t>((num_tokens * stride + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      start_pos_dev, num_tokens, win_len, mode, out_win_idxs);
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_dspark_confidence_probs(
    void* stream, const void* hidden_bf16, const void* markov_emb_bf16, const float* conf_proj_f32,
    int32_t block_size, int32_t hidden_dim, int32_t markov_rank, float* out_probs_f32) {
  if (block_size < 0 || hidden_dim <= 0 || markov_rank < 0 || !hidden_bf16 || !conf_proj_f32 || !out_probs_f32) return -1;
  if (block_size == 0) return 0;
  dsv41_dspark_confidence_probs_kernel<<<static_cast<uint32_t>(block_size), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(hidden_bf16), static_cast<const __nv_bfloat16*>(markov_emb_bf16),
      conf_proj_f32, block_size, hidden_dim, markov_rank, out_probs_f32);
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_quant_pack_mxfp8_kv(
    void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_mxfp8) {
  if (rows < 0 || dim <= 0 || (dim & 31) != 0) return -1;
  if (rows == 0) return 0;
  if (!src_bf16 || !dst_mxfp8) return -1;
  const int32_t total_b32 = rows * (dim >> 5);
  dsv41_quant_pack_mxfp8_kv_kernel<<<static_cast<uint32_t>((total_b32 + 15) / 16), 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), rows, dim, static_cast<uint8_t*>(dst_mxfp8));
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_quant_pack_nvfp4_kv(
    void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_nvfp4) {
  return launch_dsv41_quant_pack_fp4_kv<false, false>(stream, src_bf16, nullptr, rows, 1, dim, dst_nvfp4);
}

int32_t loom_dsv41_quant_pack_nvfp4_kv_devpos(
    void* stream, const void* src_bf16, const int32_t* start_pos_dev,
    int32_t num_tokens, int32_t compress_ratio, int32_t dim, void* dst_cache_nvfp4) {
  return launch_dsv41_quant_pack_fp4_kv<false, true>(stream, src_bf16, start_pos_dev, num_tokens, compress_ratio, dim, dst_cache_nvfp4);
}

int32_t loom_dsv41_quant_pack_mxfp4_kv(
    void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_mxfp4) {
  return launch_dsv41_quant_pack_fp4_kv<true, false>(stream, src_bf16, nullptr, rows, 1, dim, dst_mxfp4);
}

int32_t loom_dsv41_quant_pack_mxfp4_kv_devpos(
    void* stream, const void* src_bf16, const int32_t* start_pos_dev,
    int32_t num_tokens, int32_t compress_ratio, int32_t dim, void* dst_cache_mxfp4) {
  return launch_dsv41_quant_pack_fp4_kv<true, true>(stream, src_bf16, start_pos_dev, num_tokens, compress_ratio, dim, dst_cache_mxfp4);
}

int32_t loom_dsv41_write_ring_kv_bytes_devpos(
    void* stream, const void* src_rows, const int32_t* start_pos_dev,
    int32_t num_tokens, int32_t win_len, int32_t row_bytes, void* dst_ring_rows) {
  if (num_tokens < 0 || win_len <= 0 || row_bytes <= 0 || !src_rows || !start_pos_dev || !dst_ring_rows) return -1;
  if (num_tokens == 0) return 0;
  const int32_t keep = (num_tokens < win_len) ? num_tokens : win_len;
  const bool vec16 = ((row_bytes & 15) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src_rows) | reinterpret_cast<uintptr_t>(dst_ring_rows)) & 15u) == 0u);
  const int32_t total = vec16 ? (keep * (row_bytes >> 4)) : (keep * row_bytes);
  dsv41_write_ring_kv_bytes_devpos_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(src_rows), start_pos_dev, num_tokens, win_len, row_bytes,
      static_cast<uint8_t*>(dst_ring_rows));
  return dsv41_csa_last_err();
}

int32_t loom_dsv41_commit_verify_kv_batch(
    void* stream, const void* const* win_src_ptrs, void* const* win_dst_ptrs, int32_t num_win_layers,
    int32_t accepted_count, int32_t start_pos, int32_t win_len, int32_t win_row_bytes,
    const void* const* comp_src_ptrs, void* const* comp_dst_ptrs, int32_t num_comp_copies, int32_t comp_row_bytes) {
  if (num_win_layers < 0 || num_comp_copies < 0 || accepted_count < 0) return -1;
  if (num_win_layers == 0 && num_comp_copies == 0) return 0;
  if (num_win_layers > 0 && (!win_src_ptrs || !win_dst_ptrs || win_len <= 0 || win_row_bytes <= 0 || accepted_count == 0)) return -1;
  if (num_comp_copies > 0 && (!comp_src_ptrs || !comp_dst_ptrs || comp_row_bytes <= 0)) return -1;
  cudaStream_t cu = static_cast<cudaStream_t>(stream);
  auto fill_ptrs = [](const void* const* sp, void* const* dp, int32_t off, int32_t n, int32_t rb,
                      const uint8_t** ms, uint8_t** md, bool& vec16) -> bool {
    vec16 = (n > 0) && ((rb & 15) == 0);
    for (int32_t i = 0; i < n; ++i) {
      ms[i] = static_cast<const uint8_t*>(sp[off + i]);
      md[i] = static_cast<uint8_t*>(dp[off + i]);
      if (!ms[i] || !md[i]) return false;
      if (((reinterpret_cast<uintptr_t>(ms[i]) | reinterpret_cast<uintptr_t>(md[i])) & 15u) != 0u) vec16 = false;
    }
    return true;
  };
  for (int32_t win_done = 0, comp_done = 0; win_done < num_win_layers || comp_done < num_comp_copies; ) {
    const int32_t nw = std::min(kDsv41MaxCommitWin, num_win_layers - win_done);
    const int32_t nc = std::min(kDsv41MaxCommitComp, num_comp_copies - comp_done);
    Dsv41CommitVerifyBatchMeta meta{};
    bool all_win_vec16 = false, all_comp_vec16 = false;
    if (!fill_ptrs(win_src_ptrs, win_dst_ptrs, win_done, nw, win_row_bytes, meta.win_src, meta.win_dst, all_win_vec16) ||
        !fill_ptrs(comp_src_ptrs, comp_dst_ptrs, comp_done, nc, comp_row_bytes, meta.comp_src, meta.comp_dst, all_comp_vec16)) {
      return -1;
    }
    const int32_t keep = (nw > 0) ? ((accepted_count < win_len) ? accepted_count : win_len) : 0;
    const int32_t win_work = (nw > 0) ? (all_win_vec16 ? (keep * (win_row_bytes >> 4)) : (keep * win_row_bytes)) : 0;
    const int32_t comp_work = (nc > 0) ? (all_comp_vec16 ? (comp_row_bytes >> 4) : comp_row_bytes) : 0;
    const int32_t max_work = (win_work > comp_work) ? win_work : comp_work;
    if (max_work > 0) {
      dsv41_commit_verify_kv_batch_kernel<<<dim3(static_cast<uint32_t>((max_work + 255) / 256), static_cast<uint32_t>(nw + nc)), 256, 0, cu>>>(
          meta, nw, accepted_count, start_pos, win_len, win_row_bytes, nc, comp_row_bytes);
    }
    win_done += nw; comp_done += nc;
  }
  return dsv41_csa_last_err();
}

}  // extern "C"
