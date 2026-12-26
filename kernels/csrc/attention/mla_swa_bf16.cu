#include "../common/cuda_utils.cuh"

using namespace loom_kernel_cuda;

namespace {


/* ============================================================================
 * 2. Fused HiSparse Hit/Miss + Exact LRU Eviction Kernel (Single-Block GPU)
 * ============================================================================ */
__global__ void hisparse_resolve_kernel(
    const int32_t* __restrict__ topk_logical_pos,
    int32_t k_tokens,
    int32_t* __restrict__ logical_to_slot,
    uint64_t* __restrict__ slot_last_used,
    int32_t* __restrict__ slot_logical_pos,
    int32_t hot_capacity,
    uint64_t step_id,
    int32_t* __restrict__ out_gpu_slots,
    int32_t* __restrict__ out_miss_host_pos,
    int32_t* __restrict__ out_miss_gpu_slots,
    int32_t* __restrict__ out_miss_count) {
  extern __shared__ int32_t s_hisparse_smem[];
  int32_t* s_miss_count = s_hisparse_smem;
  int32_t* s_miss_idx = s_hisparse_smem + 1; /* [k_tokens] index in topk_logical_pos */

  if (threadIdx.x == 0) {
    *s_miss_count = 0;
  }
  __syncthreads();

  /* Pass 1: Parallel hit check, mark surviving hot slots with current step_id, collect misses. */
  for (int32_t i = threadIdx.x; i < k_tokens; i += blockDim.x) {
    const int32_t pos = topk_logical_pos[i];
    if (pos < 0) {
      out_gpu_slots[i] = -1;
      continue;
    }
    const int32_t slot = logical_to_slot[pos];
    if (slot >= 0 && slot < hot_capacity && slot_logical_pos[slot] == pos) {
      slot_last_used[slot] = step_id;
      out_gpu_slots[i] = slot;
    } else {
      const int32_t m_idx = atomicAdd(s_miss_count, 1);
      s_miss_idx[m_idx] = i;
      out_gpu_slots[i] = -1;
    }
  }
  __syncthreads();

  const int32_t miss_count = *s_miss_count;
  if (miss_count == 0) {
    if (threadIdx.x == 0) {
      *out_miss_count = 0;
    }
    return;
  }

  /*
   * Pass 2: Deterministic exact LRU victim selection (only non-protected slots: empty slots or
   * occupied slots with slot_last_used != step_id).
   * Empty slots (logical_pos < 0) always win before occupied slots; among occupied slots,
   * smallest slot_last_used wins (tie-broken by smallest slot index).
   */
  __shared__ uint8_t s_best_occ[256];
  __shared__ uint64_t s_best_ts[256];
  __shared__ int32_t s_best_slot[256];
  __shared__ int32_t s_unique_misses;
  __shared__ int32_t s_need_evict;
  const int32_t tid = threadIdx.x;
  if (tid == 0) {
    s_unique_misses = 0;
  }
  __syncthreads();

  for (int32_t m = 0; m < miss_count; ++m) {
    if (tid == 0) {
      const int32_t tok_i = s_miss_idx[m];
      const int32_t new_pos = topk_logical_pos[tok_i];
      /* Guard duplicate positions in the same topk_logical_pos list without scanning. */
      const int32_t existing = logical_to_slot[new_pos];
      if (existing >= 0 && existing < hot_capacity && slot_logical_pos[existing] == new_pos) {
        out_gpu_slots[tok_i] = existing;
        s_need_evict = 0;
      } else {
        s_need_evict = 1;
      }
    }
    __syncthreads();
    if (!s_need_evict) continue;

    uint8_t best_occ = 2u;
    uint64_t best_ts = UINT64_MAX;
    int32_t best_slot = -1;
    for (int32_t s = tid; s < hot_capacity; s += blockDim.x) {
      const bool occupied = (slot_logical_pos[s] >= 0);
      if (occupied && slot_last_used[s] == step_id) continue;
      const uint8_t occ = occupied ? 1u : 0u;
      const uint64_t ts = occupied ? slot_last_used[s] : 0ULL;
      const bool better = (best_slot < 0) || (occ < best_occ) ||
                          (occ == best_occ && (ts < best_ts || (ts == best_ts && s < best_slot)));
      if (better) {
        best_occ = occ;
        best_ts = ts;
        best_slot = s;
      }
    }
    s_best_occ[tid] = best_occ;
    s_best_ts[tid] = best_ts;
    s_best_slot[tid] = best_slot;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const int32_t os = s_best_slot[tid + stride];
        if (os >= 0) {
          const uint8_t oo = s_best_occ[tid + stride];
          const uint64_t ot = s_best_ts[tid + stride];
          const int32_t cs = s_best_slot[tid];
          const uint8_t co = s_best_occ[tid];
          const uint64_t ct = s_best_ts[tid];
          if (cs < 0 || oo < co || (oo == co && (ot < ct || (ot == ct && os < cs)))) {
            s_best_occ[tid] = oo;
            s_best_ts[tid] = ot;
            s_best_slot[tid] = os;
          }
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int32_t tok_i = s_miss_idx[m];
      const int32_t new_pos = topk_logical_pos[tok_i];
      const int32_t victim = s_best_slot[0];
      if (victim >= 0) {
        const int32_t old_pos = slot_logical_pos[victim];
        if (old_pos >= 0) {
          logical_to_slot[old_pos] = -1;
        }
        slot_logical_pos[victim] = new_pos;
        slot_last_used[victim] = step_id;
        logical_to_slot[new_pos] = victim;
        out_gpu_slots[tok_i] = victim;
        const int32_t u = s_unique_misses++;
        out_miss_host_pos[u] = new_pos;
        out_miss_gpu_slots[u] = victim;
      } else {
        out_gpu_slots[tok_i] = -1;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *out_miss_count = s_unique_misses;
  }
}


/*
 * Fused KV-A Split + kv_c RMSNorm + k_pe Interleaved RoPE + Device-Position Cache Write (1 launch vs 3).
 * Bit-exact with rmsnorm_strided_bf16 + copy_strided_bf16 + rope_interleaved_bf16!
 */
template <bool kMRoPE>
__global__ void kv_norm_rope_write_devpos_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ d_pos0,
    int32_t num_tokens,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float eps,
    float rope_theta,
    __nv_bfloat16* __restrict__ dst_kv_c,
    __nv_bfloat16* __restrict__ dst_k_pe) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  const int32_t pos0 = d_pos0 ? *d_pos0 : 0;
  if (pos0 < 0) return;

  const int64_t dst_row = static_cast<int64_t>(pos0) + static_cast<int64_t>(t);
  const size_t kv_stride = static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(qk_rope_dim);
  const __nv_bfloat16* src_row = kv_a + static_cast<size_t>(t) * kv_stride;
  __nv_bfloat16* d_kvc = dst_kv_c + static_cast<size_t>(dst_row) * static_cast<size_t>(kv_lora_rank);
  __nv_bfloat16* d_kpe = dst_k_pe + static_cast<size_t>(dst_row) * static_cast<size_t>(qk_rope_dim);

  __shared__ float smem[32];
  if (kv_lora_rank == 512) {
    const int32_t tid = threadIdx.x;
    const float v0 = __bfloat162float(src_row[tid]);
    const float v1 = __bfloat162float(src_row[tid + 256]);
    const float inv_rms = rsqrtf(block_reduce_sum(v0 * v0 + v1 * v1, smem) / 512.0f + eps);
    d_kvc[tid] = __float2bfloat16_rn(v0 * inv_rms * __bfloat162float(kv_norm_w[tid]));
    d_kvc[tid + 256] = __float2bfloat16_rn(v1 * inv_rms * __bfloat162float(kv_norm_w[tid + 256]));
  } else {
    float sum_sq = 0.0f;
    for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
      const float v = __bfloat162float(src_row[d]);
      sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(kv_lora_rank) + eps);
    for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
      d_kvc[d] = __float2bfloat16_rn(__bfloat162float(src_row[d]) * inv_rms * __bfloat162float(kv_norm_w[d]));
    }
  }

  const int32_t half_rope = qk_rope_dim >> 1;
  const int32_t p0 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 0] : positions[t];
  const int32_t p1 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 1] : p0;
  const int32_t p2 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 2] : p0;
  for (int32_t pair = threadIdx.x; pair < half_rope; pair += blockDim.x) {
    const int32_t pos_i = kMRoPE ? mrope_select_pos(p0, p1, p2, pair, mrope_s1, mrope_s2) : p0;
    float s, c;
    rope_sincos_f64_nospill(static_cast<double>(pos_i), rope_theta, pair, qk_rope_dim, &s, &c);
    const __nv_bfloat16* sp = src_row + kv_lora_rank + 2 * pair;
    const float x0 = __bfloat162float(sp[0]);
    const float x1 = __bfloat162float(sp[1]);
    d_kpe[2 * pair] = __float2bfloat16_rn(x0 * c - x1 * s);
    d_kpe[2 * pair + 1] = __float2bfloat16_rn(x0 * s + x1 * c);
  }
}


/*
 * FlashDecoding Software-Pipelined 16-Warp Split-KV Multi-Head Absorbed MLA (kv_lora_rank=512, qk_rope_dim=64).
 * 1 block (16 warps = 512 threads) processes 1 query token t and kH consecutive heads (kH=2 when H%2==0, else kH=1):
 *   - 16 warps/block = 4 warps/scheduler -> hides L2 latency AND cuts serial KV loop to KV/16 (64 tokens at KV=1024)!
 *   - kH=2 shares ONE coalesced load + unpack of kvc[j] & kpe[j] across 2 heads -> 2x less L2 traffic and
 *     96 CTAs for T=6, H=32 (1 single wave on >=96-SM GPUs) with zero register spills (<= 128 regs/thread).
 *   - 1-step software prefetch overlaps L2 fetch of token j+1 with FP32 dot/shuffle/exp/acc compute of token j!
 *   - Branch-predicted uniform online softmax (`if (score > m_max)`) cuts __expf & acc FP32 ops by 2x (0 divergence!).
 *   - ZERO __syncthreads() in the KV loop; 100% bit-invariant across M=1..8 (each token t is independent).
 */
constexpr int32_t kMlaSplitWarps = 16;


__device__ __forceinline__ void unpack_u4_to_f16(const uint4 c0, const uint4 c1, float out[16]) {
  const float2 f0 = unpack_bf16x2_u32(c0.x); out[0] = f0.x; out[1] = f0.y;
  const float2 f1 = unpack_bf16x2_u32(c0.y); out[2] = f1.x; out[3] = f1.y;
  const float2 f2 = unpack_bf16x2_u32(c0.z); out[4] = f2.x; out[5] = f2.y;
  const float2 f3 = unpack_bf16x2_u32(c0.w); out[6] = f3.x; out[7] = f3.y;
  const float2 f4 = unpack_bf16x2_u32(c1.x); out[8] = f4.x; out[9] = f4.y;
  const float2 f5 = unpack_bf16x2_u32(c1.y); out[10] = f5.x; out[11] = f5.y;
  const float2 f6 = unpack_bf16x2_u32(c1.z); out[12] = f6.x; out[13] = f6.y;
  const float2 f7 = unpack_bf16x2_u32(c1.w); out[14] = f7.x; out[15] = f7.y;
}


template <int kH>
__device__ __forceinline__ void warp_mla512_compute_kh(
    const float qa[kH][16],
    const float2 qp[kH],
    const uint4 c0,
    const uint4 c1,
    const uint32_t kp_u,
    float attn_scale,
    float m_max[kH],
    float l_sum[kH],
    float acc[kH][16]) {
  float kv[16];
  unpack_u4_to_f16(c0, c1, kv);
  const float2 kp = unpack_bf16x2_u32(kp_u);

  float partial[kH];
#pragma unroll
  for (int hi = 0; hi < kH; ++hi) {
    float p = fmaf(qp[hi].x, kp.x, qp[hi].y * kp.y);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      p = fmaf(qa[hi][i], kv[i], p);
    }
    partial[hi] = p;
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int hi = 0; hi < kH; ++hi) {
      partial[hi] += __shfl_xor_sync(0xFFFFFFFFu, partial[hi], offset);
    }
  }

#pragma unroll
  for (int hi = 0; hi < kH; ++hi) {
    const float score = partial[hi] * attn_scale;
    if (score > m_max[hi]) {
      const float alpha = (m_max[hi] > -FLT_MAX * 0.5f) ? __expf(m_max[hi] - score) : 0.0f;
      m_max[hi] = score;
      l_sum[hi] = fmaf(l_sum[hi], alpha, 1.0f);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[hi][i] = fmaf(acc[hi][i], alpha, kv[i]);
      }
    } else {
      const float p = __expf(score - m_max[hi]);
      l_sum[hi] += p;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[hi][i] = fmaf(p, kv[i], acc[hi][i]);
      }
    }
  }
}


template <int kH>
__device__ __forceinline__ void warp_mla512_step_kh(
    const float qa[kH][16],
    const float2 qp[kH],
    const __nv_bfloat16* kvc_j,
    const __nv_bfloat16* kpe_j,
    int32_t lane,
    float attn_scale,
    float m_max[kH],
    float l_sum[kH],
    float acc[kH][16]) {
  const uint4* kv_v = reinterpret_cast<const uint4*>(kvc_j);
  const uint4 c0 = __ldg(kv_v + lane);
  const uint4 c1 = __ldg(kv_v + lane + 32);
  const uint32_t kp_u = __ldg(reinterpret_cast<const uint32_t*>(kpe_j) + lane);
  warp_mla512_compute_kh<kH>(qa, qp, c0, c1, kp_u, attn_scale, m_max, l_sum, acc);
}


template <int kH>
__device__ __forceinline__ void mla512_split_merge_store_kh(
    int32_t tid,
    int32_t warp_id,
    int32_t lane,
    const float m_max[kH],
    const float l_sum[kH],
    const float acc[kH][16],
    __nv_bfloat16* out_base) {
  __shared__ float s_m[kH][kMlaSplitWarps];
  __shared__ float s_l[kH][kMlaSplitWarps];
  __shared__ float s_scale[kH][kMlaSplitWarps];
  __shared__ float s_acc[kMlaSplitWarps][512];

  if (lane == 0) {
#pragma unroll
    for (int hi = 0; hi < kH; ++hi) {
      s_m[hi][warp_id] = m_max[hi];
      s_l[hi][warp_id] = l_sum[hi];
    }
  }

  /* Head 0 store + parallel s_scale compute across warps 0..kH-1. */
  {
    float4* wa4 = reinterpret_cast<float4*>(s_acc[warp_id]);
    wa4[lane * 2 + 0] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    wa4[lane * 2 + 1] = make_float4(acc[0][4], acc[0][5], acc[0][6], acc[0][7]);
    wa4[(lane + 32) * 2 + 0] = make_float4(acc[0][8], acc[0][9], acc[0][10], acc[0][11]);
    wa4[(lane + 32) * 2 + 1] = make_float4(acc[0][12], acc[0][13], acc[0][14], acc[0][15]);
  }
  __syncthreads();

  if (warp_id < kH) {
    const float mw = (lane < kMlaSplitWarps) ? s_m[warp_id][lane] : -FLT_MAX;
    const float lw = (lane < kMlaSplitWarps) ? s_l[warp_id][lane] : 0.0f;
    float m_global = mw;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      m_global = fmaxf(m_global, __shfl_xor_sync(0xFFFFFFFFu, m_global, offset));
    }
    const float sw = (lane < kMlaSplitWarps && lw > 0.0f && mw > -FLT_MAX * 0.5f)
                         ? __expf(mw - m_global)
                         : 0.0f;
    float l_global = lw * sw;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      l_global += __shfl_xor_sync(0xFFFFFFFFu, l_global, offset);
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    if (lane < kMlaSplitWarps) {
      s_scale[warp_id][lane] = sw * inv_l;
    }
  }
  __syncthreads();

  /* 512 threads -> 512 BF16 elements (1 elem/thread, 0 bank conflicts, 100% coalesced). */
  {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kMlaSplitWarps; ++w) {
      v = fmaf(s_scale[0][w], s_acc[w][tid], v);
    }
    out_base[tid] = __float2bfloat16_rn(v);
  }

  /* Remaining heads (e.g. hi = 1 for kH = 2) reuse s_acc and precomputed s_scale[hi]. */
#pragma unroll
  for (int hi = 1; hi < kH; ++hi) {
    __syncthreads();
    float4* wa4 = reinterpret_cast<float4*>(s_acc[warp_id]);
    wa4[lane * 2 + 0] = make_float4(acc[hi][0], acc[hi][1], acc[hi][2], acc[hi][3]);
    wa4[lane * 2 + 1] = make_float4(acc[hi][4], acc[hi][5], acc[hi][6], acc[hi][7]);
    wa4[(lane + 32) * 2 + 0] = make_float4(acc[hi][8], acc[hi][9], acc[hi][10], acc[hi][11]);
    wa4[(lane + 32) * 2 + 1] = make_float4(acc[hi][12], acc[hi][13], acc[hi][14], acc[hi][15]);
    __syncthreads();
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kMlaSplitWarps; ++w) {
      v = fmaf(s_scale[hi][w], s_acc[w][tid], v);
    }
    out_base[static_cast<size_t>(hi) * 512 + tid] = __float2bfloat16_rn(v);
  }
}


template <int kH>
__device__ __forceinline__ void mla512_load_q_init_kh(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const float* __restrict__ sinks_f32,
    int32_t t, int32_t h0, int32_t num_heads, int32_t warp_id, int32_t lane,
    float qa[kH][16], float2 qp[kH], float acc[kH][16], float m_max[kH], float l_sum[kH]) {
  const size_t base_prog = static_cast<size_t>(t) * num_heads + h0;
#pragma unroll
  for (int hi = 0; hi < kH; ++hi) {
    const uint4* qa_v = reinterpret_cast<const uint4*>(q_absorbed + (base_prog + hi) * 512);
    unpack_u4_to_f16(__ldg(qa_v + lane), __ldg(qa_v + lane + 32), qa[hi]);
    const __nv_bfloat16* qp_ptr = q_pe + static_cast<size_t>(t) * q_pe_token_stride +
                                  static_cast<size_t>(h0 + hi) * q_pe_head_stride;
    qp[hi] = unpack_bf16x2_u32(__ldg(reinterpret_cast<const uint32_t*>(qp_ptr) + lane));
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[hi][i] = 0.0f;
    m_max[hi] = (warp_id == 0 && sinks_f32) ? sinks_f32[h0 + hi] : -FLT_MAX;
    l_sum[hi] = (warp_id == 0 && sinks_f32) ? 1.0f : 0.0f;
  }
}

template <int kH>
__device__ __forceinline__ void mla512_scan_contiguous_kh(
    const float qa[kH][16], const float2 qp[kH],
    const __nv_bfloat16* __restrict__ kv_c, const __nv_bfloat16* __restrict__ k_pe,
    int32_t k_start, int32_t k_end, int32_t warp_id, int32_t lane, float attn_scale,
    float m_max[kH], float l_sum[kH], float acc[kH][16]) {
  const int32_t total_kv = max(0, k_end - k_start);
  const int32_t chunk = (total_kv + kMlaSplitWarps - 1) / kMlaSplitWarps;
  const int32_t w_start = k_start + warp_id * chunk;
  const int32_t w_end = min(k_end, w_start + chunk);
  if (w_start >= w_end) return;
  const uint4* kv_v = reinterpret_cast<const uint4*>(kv_c + static_cast<size_t>(w_start) * 512);
  uint4 c0 = __ldg(kv_v + lane);
  uint4 c1 = __ldg(kv_v + lane + 32);
  uint32_t kp_u = __ldg(reinterpret_cast<const uint32_t*>(k_pe + static_cast<size_t>(w_start) * 64) + lane);
  for (int32_t j = w_start; j < w_end; ++j) {
    uint4 nc0, nc1;
    uint32_t nkp_u;
    if (j + 1 < w_end) {
      const uint4* nkv_v = reinterpret_cast<const uint4*>(kv_c + static_cast<size_t>(j + 1) * 512);
      nc0 = __ldg(nkv_v + lane);
      nc1 = __ldg(nkv_v + lane + 32);
      nkp_u = __ldg(reinterpret_cast<const uint32_t*>(k_pe + static_cast<size_t>(j + 1) * 64) + lane);
    }
    warp_mla512_compute_kh<kH>(qa, qp, c0, c1, kp_u, attn_scale, m_max, l_sum, acc);
    c0 = nc0; c1 = nc1; kp_u = nkp_u;
  }
}

__device__ __forceinline__ void mla_generic_step_bf16(
    const float* s_qa, const float* s_qp, float* s_acc, float* s_red,
    const __nv_bfloat16* kvc_j, const __nv_bfloat16* kpe_j,
    int32_t kv_lora_rank, int32_t qk_rope_dim, float attn_scale,
    float& m_max, float& l_sum) {
  float partial = 0.0f;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) partial += s_qa[d] * __bfloat162float(kvc_j[d]);
  for (int32_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) partial += s_qp[d] * __bfloat162float(kpe_j[d]);
  const float score = block_reduce_sum(partial, s_red) * attn_scale;
  const float new_max = fmaxf(m_max, score);
  const float alpha = (m_max > -FLT_MAX * 0.5f) ? expf(m_max - new_max) : 0.0f;
  const float p = expf(score - new_max);
  l_sum = l_sum * alpha + p;
  m_max = new_max;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
    s_acc[d] = s_acc[d] * alpha + p * __bfloat162float(kvc_j[d]);
  }
  __syncthreads();
}

/* Unified Multi-Head 16-warp Split-KV Absorbed MLA Attention (kv_lora_rank=512, qk_rope_dim=64).
 * kMode: 0 = Dense/SWA, 1 = Sparse HiSparse slots, 2 = DFly (Target History + Draft Block). */
template <int kH, int kMode>
__launch_bounds__(512, 1)
__global__ void mla_absorbed_unified_512_64_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const __nv_bfloat16* __restrict__ kv_c_cache,
    const __nv_bfloat16* __restrict__ k_pe_cache,
    const int32_t* __restrict__ aux_idx,   /* Mode 0: q_positions; Mode 1: active_gpu_slots; Mode 2: hist_slots */
    int32_t aux_stride_or_win,             /* Mode 0: sliding_window; Mode 1: slots_row_stride; Mode 2: hist_cap */
    const int32_t* __restrict__ d_len,
    int32_t len_val,                       /* Mode 0: kv_len; Mode 1: k_tokens; Mode 2: hist_len */
    int32_t cap_or_causal,                 /* Mode 1: hot_capacity; Mode 2: causal_draft */
    const __nv_bfloat16* __restrict__ draft_kv_c,
    const __nv_bfloat16* __restrict__ draft_k_pe,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens, int32_t num_heads, float attn_scale,
    __nv_bfloat16* __restrict__ out_latent) {
  const int32_t groups_per_tok = num_heads / kH;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  if (blk >= num_q_tokens * groups_per_tok) return;

  const int32_t tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int32_t t = blk / groups_per_tok, h0 = (blk % groups_per_tok) * kH;
  float qa[kH][16], acc[kH][16], m_max[kH], l_sum[kH];
  float2 qp[kH];
  mla512_load_q_init_kh<kH>(q_absorbed, q_pe, q_pe_head_stride, q_pe_token_stride,
                            sinks_f32, t, h0, num_heads, warp_id, lane, qa, qp, acc, m_max, l_sum);

  if constexpr (kMode == 0) {
    const int32_t kv_len = d_len ? *d_len : len_val;
    const int32_t q_pos = aux_idx[t];
    const int32_t k_end = min(kv_len, q_pos + 1);
    const int32_t k_start = (aux_stride_or_win > 0 && q_pos >= aux_stride_or_win)
                                ? (q_pos - aux_stride_or_win + 1) : 0;
    mla512_scan_contiguous_kh<kH>(qa, qp, kv_c_cache, k_pe_cache, k_start, k_end,
                                  warp_id, lane, attn_scale, m_max, l_sum, acc);
  } else if constexpr (kMode == 1) {
    const int32_t* slots_row = aux_idx + static_cast<size_t>(t) * aux_stride_or_win;
    const int32_t chunk = (len_val + kMlaSplitWarps - 1) / kMlaSplitWarps;
    const int32_t w_start = warp_id * chunk, w_end = min(len_val, w_start + chunk);
    int32_t i = w_start, cur_slot = -1;
    while (i < w_end) { const int32_t s = slots_row[i++]; if (s >= 0 && s < cap_or_causal) { cur_slot = s; break; } }
    if (cur_slot >= 0) {
      const uint4* kv_v = reinterpret_cast<const uint4*>(kv_c_cache + static_cast<size_t>(cur_slot) * 512);
      uint4 c0 = __ldg(kv_v + lane), c1 = __ldg(kv_v + lane + 32);
      uint32_t kp_u = __ldg(reinterpret_cast<const uint32_t*>(k_pe_cache + static_cast<size_t>(cur_slot) * 64) + lane);
      for (;;) {
        int32_t next_slot = -1;
        while (i < w_end) { const int32_t s = slots_row[i++]; if (s >= 0 && s < cap_or_causal) { next_slot = s; break; } }
        uint4 nc0, nc1; uint32_t nkp_u;
        if (next_slot >= 0) {
          const uint4* nkv_v = reinterpret_cast<const uint4*>(kv_c_cache + static_cast<size_t>(next_slot) * 512);
          nc0 = __ldg(nkv_v + lane); nc1 = __ldg(nkv_v + lane + 32);
          nkp_u = __ldg(reinterpret_cast<const uint32_t*>(k_pe_cache + static_cast<size_t>(next_slot) * 64) + lane);
        }
        warp_mla512_compute_kh<kH>(qa, qp, c0, c1, kp_u, attn_scale, m_max, l_sum, acc);
        if (next_slot < 0) break;
        c0 = nc0; c1 = nc1; kp_u = nkp_u;
      }
    }
  } else {
    int32_t hist_len = d_len ? *d_len : len_val;
    if (!kv_c_cache || !k_pe_cache || aux_stride_or_win <= 0 || hist_len < 0) hist_len = 0;
    if (!aux_idx) {
      mla512_scan_contiguous_kh<kH>(qa, qp, kv_c_cache, k_pe_cache, 0, min(hist_len, aux_stride_or_win),
                                    warp_id, lane, attn_scale, m_max, l_sum, acc);
    } else {
      const int32_t chunk = (hist_len + kMlaSplitWarps - 1) / kMlaSplitWarps;
      const int32_t w_start = warp_id * chunk, w_end = min(hist_len, w_start + chunk);
      for (int32_t j = w_start; j < w_end; ++j) {
        const int32_t slot = aux_idx[j];
        if (slot < 0 || slot >= aux_stride_or_win) continue;
        warp_mla512_step_kh<kH>(qa, qp, kv_c_cache + static_cast<size_t>(slot) * 512,
                                k_pe_cache + static_cast<size_t>(slot) * 64,
                                lane, attn_scale, m_max, l_sum, acc);
      }
    }
    const int32_t draft_end = cap_or_causal ? (t + 1) : num_q_tokens;
    for (int32_t j = warp_id; j < draft_end; j += kMlaSplitWarps) {
      warp_mla512_step_kh<kH>(qa, qp, draft_kv_c + static_cast<size_t>(j) * 512,
                              draft_k_pe + static_cast<size_t>(j) * 64,
                              lane, attn_scale, m_max, l_sum, acc);
    }
  }

  mla512_split_merge_store_kh<kH>(tid, warp_id, lane, m_max, l_sum, acc,
                                  out_latent + (static_cast<size_t>(t) * num_heads + h0) * 512);
}

/* Unified Generic Absorbed MLA Attention fallback for arbitrary (kv_lora_rank, qk_rope_dim). */
template <int kMode>
__global__ void mla_absorbed_unified_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const __nv_bfloat16* __restrict__ kv_c_cache,
    const __nv_bfloat16* __restrict__ k_pe_cache,
    const int32_t* __restrict__ aux_idx,
    int32_t aux_stride_or_win,
    const int32_t* __restrict__ d_len,
    int32_t len_val, int32_t cap_or_causal,
    const __nv_bfloat16* __restrict__ draft_kv_c,
    const __nv_bfloat16* __restrict__ draft_k_pe,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    float attn_scale, __nv_bfloat16* __restrict__ out_latent) {
  const int32_t prog = blockIdx.x, t = prog / num_heads, h = prog % num_heads;
  if (t >= num_q_tokens) return;

  extern __shared__ float s_mla_smem[];
  float* s_qa = s_mla_smem;
  float* s_qp = s_qa + kv_lora_rank;
  float* s_acc = s_qp + qk_rope_dim;
  float* s_red = s_acc + kv_lora_rank;

  const __nv_bfloat16* qa_ptr = q_absorbed + (static_cast<size_t>(t) * num_heads + h) * kv_lora_rank;
  const __nv_bfloat16* qp_ptr = q_pe + static_cast<size_t>(t) * q_pe_token_stride +
                                static_cast<size_t>(h) * q_pe_head_stride;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) { s_qa[d] = __bfloat162float(qa_ptr[d]); s_acc[d] = 0.0f; }
  for (int32_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) s_qp[d] = __bfloat162float(qp_ptr[d]);
  __syncthreads();

  float m_max = sinks_f32 ? sinks_f32[h] : -FLT_MAX;
  float l_sum = sinks_f32 ? 1.0f : 0.0f;

  if constexpr (kMode == 0) {
    const int32_t kv_len = d_len ? *d_len : len_val;
    const int32_t q_pos = aux_idx[t];
    const int32_t k_end = min(kv_len, q_pos + 1);
    const int32_t k_start = (aux_stride_or_win > 0 && q_pos >= aux_stride_or_win) ? (q_pos - aux_stride_or_win + 1) : 0;
    for (int32_t j = k_start; j < k_end; ++j) {
      mla_generic_step_bf16(s_qa, s_qp, s_acc, s_red,
                            kv_c_cache + static_cast<size_t>(j) * kv_lora_rank,
                            k_pe_cache + static_cast<size_t>(j) * qk_rope_dim,
                            kv_lora_rank, qk_rope_dim, attn_scale, m_max, l_sum);
    }
  } else if constexpr (kMode == 1) {
    const int32_t* slots_row = aux_idx + static_cast<size_t>(t) * aux_stride_or_win;
    for (int32_t i = 0; i < len_val; ++i) {
      const int32_t slot = slots_row[i];
      if (slot < 0 || slot >= cap_or_causal) continue;
      mla_generic_step_bf16(s_qa, s_qp, s_acc, s_red,
                            kv_c_cache + static_cast<size_t>(slot) * kv_lora_rank,
                            k_pe_cache + static_cast<size_t>(slot) * qk_rope_dim,
                            kv_lora_rank, qk_rope_dim, attn_scale, m_max, l_sum);
    }
  } else {
    int32_t hist_len = d_len ? *d_len : len_val;
    if (!kv_c_cache || !k_pe_cache || aux_stride_or_win <= 0 || hist_len < 0) hist_len = 0;
    for (int32_t j = 0; j < hist_len; ++j) {
      const int32_t slot = aux_idx ? aux_idx[j] : j;
      if (slot < 0 || slot >= aux_stride_or_win) continue;
      mla_generic_step_bf16(s_qa, s_qp, s_acc, s_red,
                            kv_c_cache + static_cast<size_t>(slot) * kv_lora_rank,
                            k_pe_cache + static_cast<size_t>(slot) * qk_rope_dim,
                            kv_lora_rank, qk_rope_dim, attn_scale, m_max, l_sum);
    }
    const int32_t draft_end = cap_or_causal ? (t + 1) : num_q_tokens;
    for (int32_t j = 0; j < draft_end; ++j) {
      mla_generic_step_bf16(s_qa, s_qp, s_acc, s_red,
                            draft_kv_c + static_cast<size_t>(j) * kv_lora_rank,
                            draft_k_pe + static_cast<size_t>(j) * qk_rope_dim,
                            kv_lora_rank, qk_rope_dim, attn_scale, m_max, l_sum);
    }
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  __nv_bfloat16* out_ptr = out_latent + (static_cast<size_t>(t) * num_heads + h) * kv_lora_rank;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) out_ptr[d] = __float2bfloat16_rn(s_acc[d] * inv_l);
}

__global__ void hisparse_scatter_kv_kernel(
    const __nv_bfloat16* __restrict__ src_kv_c,
    const __nv_bfloat16* __restrict__ src_k_pe,
    const int32_t* __restrict__ miss_gpu_slots,
    int32_t miss_count, int32_t kv_lora_rank, int32_t qk_rope_dim,
    __nv_bfloat16* __restrict__ dst_hot_kv_c,
    __nv_bfloat16* __restrict__ dst_hot_k_pe) {
  const int32_t m = blockIdx.x;
  if (m >= miss_count) return;
  const int32_t slot = miss_gpu_slots[m];
  if (slot < 0) return;
  const __nv_bfloat16* skvc = src_kv_c + static_cast<size_t>(m) * kv_lora_rank;
  __nv_bfloat16* dkvc = dst_hot_kv_c + static_cast<size_t>(slot) * kv_lora_rank;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) dkvc[d] = skvc[d];
  const __nv_bfloat16* skpe = src_k_pe + static_cast<size_t>(m) * qk_rope_dim;
  __nv_bfloat16* dkpe = dst_hot_k_pe + static_cast<size_t>(slot) * qk_rope_dim;
  for (int32_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) dkpe[d] = skpe[d];
}


/* Compressed Indexer Group Gated Pooling + Key RMSNorm + Interleaved RoPE (dim=128, rope=64). */
template <bool kMRoPE>
__global__ void indexer_pool_groups_bf16_kernel(
    const __nv_bfloat16* __restrict__ raw_token_keys,
    const float* __restrict__ key_val_proj_f32,
    const float* __restrict__ key_gate_proj_f32,
    const float* __restrict__ intra_group_ape_f32,
    const __nv_bfloat16* __restrict__ key_norm_bf16,
    const int32_t* __restrict__ group_positions,
    int32_t num_groups,
    int32_t ratio,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float eps,
    float rope_theta,
    __nv_bfloat16* __restrict__ out_group_keys) {
  const int32_t g = blockIdx.x;
  const int32_t d = threadIdx.x;
  if (g >= num_groups || d >= 128) return;

  __shared__ float s_raw[16 * 128];
  __shared__ float s_vals[16 * 128];
  __shared__ float s_gates[16 * 128];
  __shared__ float s_normed[128];
  __shared__ float s_red[32];

  const __nv_bfloat16* grp_in = raw_token_keys + static_cast<size_t>(g) * ratio * 128;
  for (int32_t r = 0; r < ratio; ++r) {
    s_raw[r * 128 + d] = __bfloat162float(grp_in[r * 128 + d]);
  }
  __syncthreads();

  const float* wv = key_val_proj_f32 + static_cast<size_t>(d) * 128;
  const float* wg = key_gate_proj_f32 + static_cast<size_t>(d) * 128;

  float max_gate = -FLT_MAX;
  for (int32_t r = 0; r < ratio; ++r) {
    const float* xr = s_raw + r * 128;
    float dv = 0.0f;
    float dg = 0.0f;
    for (int32_t k = 0; k < 128; ++k) {
      const float x = xr[k];
      dv += x * wv[k];
      dg += x * wg[k];
    }
    const float gt = dg + intra_group_ape_f32[r * 128 + d];
    s_vals[r * 128 + d] = dv;
    s_gates[r * 128 + d] = gt;
    max_gate = fmaxf(max_gate, gt);
  }

  float denom = 0.0f;
  for (int32_t r = 0; r < ratio; ++r) {
    const float w = expf(s_gates[r * 128 + d] - max_gate);
    s_gates[r * 128 + d] = w;
    denom += w;
  }
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  float pooled = 0.0f;
  for (int32_t r = 0; r < ratio; ++r) {
    pooled += s_vals[r * 128 + d] * (s_gates[r * 128 + d] * inv_denom);
  }

  const float sq = block_reduce_sum(pooled * pooled, s_red);
  const float rstd = rsqrtf(sq / 128.0f + eps);
  const float norm_val = __bfloat162float(__float2bfloat16_rn(pooled * rstd * __bfloat162float(key_norm_bf16[d])));
  s_normed[d] = norm_val;
  __syncthreads();

  __nv_bfloat16* out_row = out_group_keys + static_cast<size_t>(g) * 128;
  if (d < 64) {
    out_row[d] = __float2bfloat16_rn(s_normed[d]);
  } else {
    const int32_t rel = d - 64;
    const int32_t pair = rel >> 1;
    const int32_t is_odd = rel & 1;
    int32_t pos_i = 0;
    if constexpr (kMRoPE) {
      const int32_t* p3 = group_positions + static_cast<size_t>(g) * 3;
      pos_i = mrope_select_pos(p3[0], p3[1], p3[2], pair, mrope_s1, mrope_s2);
    } else {
      pos_i = group_positions[g];
    }
    float s, c;
    rope_sincos_f64_nospill(static_cast<double>(pos_i), rope_theta, pair, 64, &s, &c);
    const float x0 = s_normed[64 + 2 * pair];
    const float x1 = s_normed[64 + 2 * pair + 1];
    const float rot = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
    out_row[d] = __float2bfloat16_rn(rot);
  }
}


__global__ void indexer_score_groups_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const float* __restrict__ head_weights_f32,
    const __nv_bfloat16* __restrict__ group_keys_bf16,
    const int32_t* __restrict__ q_positions,
    int32_t num_q,
    int32_t num_heads,
    int32_t total_groups,
    int32_t ratio,
    float* __restrict__ scores_out) {
  const int32_t t = blockIdx.y;
  if (t >= num_q) return;

  const int32_t q_pos = q_positions[t];
  const int32_t upper = (q_pos >= 0) ? min(total_groups, q_pos / ratio) : 0;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t g = blockIdx.x * 8 + warp_id;

  extern __shared__ float s_idx_smem[];
  float* s_q = s_idx_smem;                             /* [num_heads * 128] */
  float* s_w = s_q + static_cast<size_t>(num_heads) * 128; /* [num_heads] */

  const __nv_bfloat16* qt = q_bf16 + static_cast<size_t>(t) * num_heads * 128;
  const int32_t q_elems = num_heads * 128;
  for (int32_t i = threadIdx.x; i < q_elems; i += blockDim.x) {
    s_q[i] = __bfloat162float(qt[i]);
  }
  const float w_scale = rsqrtf(static_cast<float>(num_heads) * 128.0f);
  for (int32_t h = threadIdx.x; h < num_heads; h += blockDim.x) {
    s_w[h] = head_weights_f32[static_cast<size_t>(t) * num_heads + h] * w_scale;
  }
  __syncthreads();

  if (g >= upper) return;

  const __nv_bfloat16* kg = group_keys_bf16 + static_cast<size_t>(g) * 128 + lane * 4;
  const float k0 = __bfloat162float(kg[0]);
  const float k1 = __bfloat162float(kg[1]);
  const float k2 = __bfloat162float(kg[2]);
  const float k3 = __bfloat162float(kg[3]);

  float total_score = 0.0f;
  for (int32_t h = 0; h < num_heads; ++h) {
    const float* qh = s_q + h * 128 + lane * 4;
    float dot = qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3;
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      total_score += s_w[h] * fmaxf(0.0f, dot);
    }
  }
  if (lane == 0) {
    scores_out[static_cast<size_t>(t) * total_groups + g] = total_score;
  }
}


__global__ void indexer_select_expand_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ q_positions,
    int32_t num_q,
    int32_t total_groups,
    int32_t ratio,
    int32_t group_budget,
    int32_t sort_p2,
    int32_t* __restrict__ out_topk_logical) {
  const int32_t t = blockIdx.x;
  if (t >= num_q) return;

  const int32_t out_width = (group_budget + 1) * ratio;
  int32_t* out_row = out_topk_logical + static_cast<size_t>(t) * out_width;
  const int32_t q_pos = q_positions[t];
  const int32_t tid = threadIdx.x;

  if (q_pos < 0) {
    for (int32_t i = tid; i < out_width; i += blockDim.x) out_row[i] = -1;
    return;
  }

  const int32_t upper = min(total_groups, q_pos / ratio);
  if (upper <= group_budget) {
    const int32_t history_end = upper * ratio;
    const int32_t tail_start = (q_pos / ratio) * ratio;
    const int32_t tail_n = q_pos - tail_start + 1;
    const int32_t filled = history_end + tail_n;
    for (int32_t i = tid; i < out_width; i += blockDim.x) {
      if (i < history_end) {
        out_row[i] = i;
      } else if (i < filled) {
        out_row[i] = tail_start + (i - history_end);
      } else {
        out_row[i] = -1;
      }
    }
    return;
  }

  extern __shared__ int32_t s_sel_smem[];
  int32_t* s_selected = s_sel_smem; /* [sort_p2] */

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int32_t s_rem_k;
  __shared__ int32_t s_count;

  const float* scores_row = scores + static_cast<size_t>(t) * total_groups;
  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  int32_t rem_k = group_budget;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t g = tid; g < upper; g += blockDim.x) {
      const uint32_t key = float_to_sortable_u32(scores_row[g]);
      if ((key & mask) == prefix) {
        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t chosen_bucket = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (rem_k <= static_cast<int32_t>(c)) {
          chosen_bucket = static_cast<uint32_t>(b);
          break;
        }
        rem_k -= static_cast<int32_t>(c);
      }
      s_prefix = prefix | (chosen_bucket << shift);
      s_rem_k = rem_k;
    }
    __syncthreads();
    prefix = s_prefix;
    rem_k = s_rem_k;
    mask |= (0xFFu << shift);
  }

  const uint32_t threshold_key = prefix;
  if (tid == 0) s_count = 0;
  __syncthreads();

  for (int32_t g = tid; g < upper; g += blockDim.x) {
    if (float_to_sortable_u32(scores_row[g]) > threshold_key) {
      const int32_t pos = atomicAdd(&s_count, 1);
      if (pos < group_budget) s_selected[pos] = g;
    }
  }
  __syncthreads();

  /* Deterministic ascending-g tie-breaking at threshold_key (ZERO warp-race atomicAdd!). */
  for (int32_t base = 0; base < upper && s_count < group_budget; base += 256) {
    const int32_t g = base + tid;
    const bool match = (g < upper) && (float_to_sortable_u32(scores_row[g]) == threshold_key);
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, match);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    if (lane == 0) s_hist[warp] = static_cast<uint32_t>(__popc(wmask));
    __syncthreads();
    if (tid == 0) {
      uint32_t run = static_cast<uint32_t>(s_count);
      for (int w = 0; w < 8; ++w) {
        const uint32_t c = s_hist[w];
        s_hist[w] = run;
        run += c;
      }
      s_count = static_cast<int32_t>(run);
    }
    __syncthreads();
    if (match) {
      const int32_t pos = static_cast<int32_t>(s_hist[warp]) + __popc(wmask & ((1u << lane) - 1u));
      if (pos < group_budget) s_selected[pos] = g;
    }
    __syncthreads();
  }

  for (int32_t i = group_budget + tid; i < sort_p2; i += blockDim.x) {
    s_selected[i] = 2147483647;
  }
  __syncthreads();

  /* Parallel bitonic sort ascending on s_selected[0 .. sort_p2 - 1]. */
  for (int32_t k = 2; k <= sort_p2; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < sort_p2; i += blockDim.x) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_selected[i];
          const int32_t b = s_selected[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            s_selected[i] = b;
            s_selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  const int32_t history_tokens = group_budget * ratio;
  for (int32_t i = tid; i < history_tokens; i += blockDim.x) {
    const int32_t g = s_selected[i / ratio];
    out_row[i] = (g >= 0 && g < upper) ? (g * ratio + (i % ratio)) : -1;
  }
  const int32_t tail_start = (q_pos / ratio) * ratio;
  const int32_t tail_n = q_pos - tail_start + 1;
  for (int32_t j = tid; j < ratio; j += blockDim.x) {
    out_row[history_tokens + j] = (j < tail_n) ? (tail_start + j) : -1;
  }
}


/* Fast Multi-Head 16-warp Software-Pipelined Split-KV DFly2 2-Segment Absorbed MLA Attention (512/64). */
template <int kMode>
static int32_t launch_mla_absorbed_unified(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const void* kv_c_bf16, const void* k_pe_bf16,
    const int32_t* aux_idx, int32_t aux_stride_or_win,
    const int32_t* d_len, int32_t len_val, int32_t cap_or_causal,
    const void* draft_kv_c_bf16, const void* draft_k_pe_bf16,
    const float* sinks_f32, int32_t num_q_tokens, int32_t num_heads,
    int32_t kv_lora_rank, int32_t qk_rope_dim, float attn_scale, void* out_latent_bf16) {
  const bool fast_512_64 =
      (kv_lora_rank == 512 && qk_rope_dim == 64 &&
       ((reinterpret_cast<uintptr_t>(q_absorbed_bf16) & 15ULL) == 0) &&
       (!kv_c_bf16 || ((reinterpret_cast<uintptr_t>(kv_c_bf16) & 15ULL) == 0)) &&
       (!draft_kv_c_bf16 || ((reinterpret_cast<uintptr_t>(draft_kv_c_bf16) & 15ULL) == 0)) &&
       ((reinterpret_cast<uintptr_t>(out_latent_bf16) & 15ULL) == 0) &&
       ((reinterpret_cast<uintptr_t>(q_pe_bf16) & 3ULL) == 0) &&
       (!k_pe_bf16 || ((reinterpret_cast<uintptr_t>(k_pe_bf16) & 3ULL) == 0)) &&
       (!draft_k_pe_bf16 || ((reinterpret_cast<uintptr_t>(draft_k_pe_bf16) & 3ULL) == 0)) &&
       ((q_pe_head_stride & 1) == 0) && ((q_pe_token_stride & 1) == 0));
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  const auto* qa = static_cast<const __nv_bfloat16*>(q_absorbed_bf16);
  const auto* qp = static_cast<const __nv_bfloat16*>(q_pe_bf16);
  const auto* kc = static_cast<const __nv_bfloat16*>(kv_c_bf16);
  const auto* kp = static_cast<const __nv_bfloat16*>(k_pe_bf16);
  const auto* dkc = static_cast<const __nv_bfloat16*>(draft_kv_c_bf16);
  const auto* dkp = static_cast<const __nv_bfloat16*>(draft_k_pe_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_latent_bf16);
  if (fast_512_64) {
    if ((num_heads & 1) == 0) {
      mla_absorbed_unified_512_64_kernel<2, kMode><<<static_cast<uint32_t>(num_q_tokens * (num_heads >> 1)),
          static_cast<uint32_t>(kMlaSplitWarps * 32), 0, cu_stream>>>(
          qa, qp, q_pe_head_stride, q_pe_token_stride, kc, kp, aux_idx, aux_stride_or_win,
          d_len, len_val, cap_or_causal, dkc, dkp, sinks_f32, num_q_tokens, num_heads, attn_scale, out);
    } else {
      mla_absorbed_unified_512_64_kernel<1, kMode><<<static_cast<uint32_t>(num_q_tokens * num_heads),
          static_cast<uint32_t>(kMlaSplitWarps * 32), 0, cu_stream>>>(
          qa, qp, q_pe_head_stride, q_pe_token_stride, kc, kp, aux_idx, aux_stride_or_win,
          d_len, len_val, cap_or_causal, dkc, dkp, sinks_f32, num_q_tokens, num_heads, attn_scale, out);
    }
  } else {
    const size_t smem_bytes = static_cast<size_t>(2 * kv_lora_rank + qk_rope_dim + 32) * sizeof(float);
    mla_absorbed_unified_generic_bf16_kernel<kMode><<<static_cast<uint32_t>(num_q_tokens * num_heads), 128, smem_bytes, cu_stream>>>(
        qa, qp, q_pe_head_stride, q_pe_token_stride, kc, kp, aux_idx, aux_stride_or_win,
        d_len, len_val, cap_or_causal, dkc, dkp, sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, attn_scale, out);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

static inline int32_t mla_last_err() {
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

static int32_t launch_mla_absorbed_attn_impl(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const void* kv_c_cache_bf16, const void* k_pe_cache_bf16,
    const int32_t* q_positions_dev, const float* sinks_f32,
    int32_t num_q_tokens, const int32_t* d_kv_len, int32_t kv_len_val,
    int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t sliding_window, float attn_scale, void* out_latent_bf16) {
  if (num_q_tokens < 0 || (!d_kv_len && kv_len_val <= 0) || num_heads <= 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0) return -1;
  if (num_q_tokens == 0) return 0;
  if (!q_absorbed_bf16 || !q_pe_bf16 || !kv_c_cache_bf16 || !k_pe_cache_bf16 || !q_positions_dev || !out_latent_bf16) return -1;
  return launch_mla_absorbed_unified<0>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride,
      kv_c_cache_bf16, k_pe_cache_bf16, q_positions_dev, sliding_window, d_kv_len, kv_len_val, 0,
      nullptr, nullptr, sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, attn_scale, out_latent_bf16);
}

static int32_t launch_mla_absorbed_dfly_attn_impl(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const void* hist_kv_c_bf16, const void* hist_k_pe_bf16,
    const int32_t* hist_slots_dev, const int32_t* d_hist_len, int32_t hist_len_val, int32_t hist_cap,
    const void* draft_kv_c_bf16, const void* draft_k_pe_bf16, const float* sinks_f32,
    int32_t num_q_tokens, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    bool causal_draft, float attn_scale, void* out_latent_bf16) {
  if (num_q_tokens < 0 || (!d_hist_len && hist_len_val < 0) || hist_cap < 0 ||
      num_heads <= 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0) return -1;
  if (num_q_tokens == 0) return 0;
  if (!q_absorbed_bf16 || !q_pe_bf16 || !draft_kv_c_bf16 || !draft_k_pe_bf16 || !out_latent_bf16) return -1;
  if (!d_hist_len && hist_len_val > 0 && (!hist_kv_c_bf16 || !hist_k_pe_bf16 || hist_cap <= 0)) return -1;
  return launch_mla_absorbed_unified<2>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride,
      hist_kv_c_bf16, hist_k_pe_bf16, hist_slots_dev, hist_cap, d_hist_len, hist_len_val, causal_draft ? 1 : 0,
      draft_kv_c_bf16, draft_k_pe_bf16, sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, attn_scale, out_latent_bf16);
}

}  // namespace

extern "C" {

int32_t loom_cuda_hisparse_resolve(
    void* stream, const int32_t* topk_logical_pos, int32_t k_tokens, int32_t* logical_to_slot,
    uint64_t* slot_last_used, int32_t* slot_logical_pos, int32_t hot_capacity, uint64_t step_id,
    int32_t* out_gpu_slots, int32_t* out_miss_host_pos, int32_t* out_miss_gpu_slots, int32_t* out_miss_count) {
  if (k_tokens < 0 || hot_capacity <= 0 || k_tokens > hot_capacity || !out_miss_count) return -1;
  if (k_tokens == 0) return loom_cuda_memset(stream, out_miss_count, 0, sizeof(int32_t));
  if (!topk_logical_pos || !logical_to_slot || !slot_last_used || !slot_logical_pos ||
      !out_gpu_slots || !out_miss_host_pos || !out_miss_gpu_slots) return -1;
  hisparse_resolve_kernel<<<1, 256, static_cast<size_t>(k_tokens + 1) * sizeof(int32_t), static_cast<cudaStream_t>(stream)>>>(
      topk_logical_pos, k_tokens, logical_to_slot, slot_last_used, slot_logical_pos,
      hot_capacity, step_id, out_gpu_slots, out_miss_host_pos, out_miss_gpu_slots, out_miss_count);
  return mla_last_err();
}

int32_t loom_cuda_kv_norm_rope_write_devpos(
    void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* positions_dev,
    const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim,
    float eps, float rope_theta, void* dst_kv_c_bf16, void* dst_k_pe_bf16) {
  if (num_tokens < 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0 || (qk_rope_dim & 1) != 0) return -1;
  if (num_tokens == 0) return 0;
  if (!kv_a_bf16 || !kv_norm_w_bf16 || !positions_dev || !dst_kv_c_bf16 || !dst_k_pe_bf16) return -1;
  kv_norm_rope_write_devpos_kernel<false><<<static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(kv_a_bf16), static_cast<const __nv_bfloat16*>(kv_norm_w_bf16),
      positions_dev, d_pos0, num_tokens, kv_lora_rank, qk_rope_dim, 0, 0, eps, rope_theta,
      static_cast<__nv_bfloat16*>(dst_kv_c_bf16), static_cast<__nv_bfloat16*>(dst_k_pe_bf16));
  return mla_last_err();
}

int32_t loom_cuda_kv_norm_mrope_write_devpos(
    void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* mrope_pos3_dev,
    const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta,
    void* dst_kv_c_bf16, void* dst_k_pe_bf16) {
  if (num_tokens < 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0 || (qk_rope_dim & 1) != 0 ||
      kv_lora_rank > 8192 || qk_rope_dim > 512 ||
      mrope_s1 < 0 || mrope_s2 < 0 ||
      !(eps > 0.0f) || !std::isfinite(eps) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return -1;
  if (num_tokens == 0) return 0;
  if (!kv_a_bf16 || !kv_norm_w_bf16 || !mrope_pos3_dev || !dst_kv_c_bf16 || !dst_k_pe_bf16) return -1;
  kv_norm_rope_write_devpos_kernel<true><<<static_cast<uint32_t>(num_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(kv_a_bf16), static_cast<const __nv_bfloat16*>(kv_norm_w_bf16),
      mrope_pos3_dev, d_pos0, num_tokens, kv_lora_rank, qk_rope_dim, mrope_s1, mrope_s2,
      eps, rope_theta,
      static_cast<__nv_bfloat16*>(dst_kv_c_bf16), static_cast<__nv_bfloat16*>(dst_k_pe_bf16));
  return mla_last_err();
}

int32_t loom_cuda_mla_absorbed_attn_bf16(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* kv_c_cache_bf16, const void* k_pe_cache_bf16,
    const int32_t* q_positions_dev, const float* sinks_f32, int32_t num_q_tokens, int32_t kv_len,
    int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim, int32_t sliding_window,
    float attn_scale, void* out_latent_bf16) {
  return launch_mla_absorbed_attn_impl(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, kv_c_cache_bf16,
      k_pe_cache_bf16, q_positions_dev, sinks_f32, num_q_tokens, nullptr, kv_len, num_heads,
      kv_lora_rank, qk_rope_dim, sliding_window, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_mla_absorbed_attn_bf16_devlen(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* kv_c_cache_bf16, const void* k_pe_cache_bf16,
    const int32_t* q_positions_dev, const float* sinks_f32, int32_t num_q_tokens,
    const int32_t* d_kv_len, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t sliding_window, float attn_scale, void* out_latent_bf16) {
  if (!d_kv_len) return -1;
  return launch_mla_absorbed_attn_impl(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, kv_c_cache_bf16,
      k_pe_cache_bf16, q_positions_dev, sinks_f32, num_q_tokens, d_kv_len, 0, num_heads,
      kv_lora_rank, qk_rope_dim, sliding_window, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_hisparse_scatter_kv(
    void* stream, const void* src_kv_c_bf16, const void* src_k_pe_bf16, const int32_t* miss_gpu_slots_dev,
    int32_t miss_count, int32_t kv_lora_rank, int32_t qk_rope_dim, void* dst_hot_kv_c_bf16, void* dst_hot_k_pe_bf16) {
  if (miss_count < 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0) return -1;
  if (miss_count == 0) return 0;
  if (!src_kv_c_bf16 || !src_k_pe_bf16 || !miss_gpu_slots_dev || !dst_hot_kv_c_bf16 || !dst_hot_k_pe_bf16) return -1;
  hisparse_scatter_kv_kernel<<<static_cast<uint32_t>(miss_count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_kv_c_bf16), static_cast<const __nv_bfloat16*>(src_k_pe_bf16),
      miss_gpu_slots_dev, miss_count, kv_lora_rank, qk_rope_dim,
      static_cast<__nv_bfloat16*>(dst_hot_kv_c_bf16), static_cast<__nv_bfloat16*>(dst_hot_k_pe_bf16));
  return mla_last_err();
}

int32_t loom_cuda_mla_absorbed_sparse_attn_bf16(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* gpu_hot_kv_c_bf16, const void* gpu_hot_k_pe_bf16,
    const int32_t* active_gpu_slots_dev, int32_t slots_row_stride, const float* sinks_f32,
    int32_t num_q_tokens, int32_t k_tokens, int32_t hot_capacity, int32_t num_heads,
    int32_t kv_lora_rank, int32_t qk_rope_dim, float attn_scale, void* out_latent_bf16) {
  if (num_q_tokens < 0 || k_tokens < 0 || hot_capacity <= 0 || num_heads <= 0 ||
      kv_lora_rank <= 0 || qk_rope_dim <= 0 || slots_row_stride < k_tokens) return -1;
  if (num_q_tokens == 0) return 0;
  if (!q_absorbed_bf16 || !q_pe_bf16 || !gpu_hot_kv_c_bf16 || !gpu_hot_k_pe_bf16 ||
      !active_gpu_slots_dev || !out_latent_bf16) return -1;
  return launch_mla_absorbed_unified<1>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, gpu_hot_kv_c_bf16,
      gpu_hot_k_pe_bf16, active_gpu_slots_dev, slots_row_stride, nullptr, k_tokens, hot_capacity,
      nullptr, nullptr, sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_indexer_pool_groups_bf16(
    void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32,
    const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16,
    const int32_t* group_positions_dev, int32_t num_groups, int32_t ratio, float eps,
    float rope_theta, void* out_group_keys_bf16) {
  if (num_groups < 0 || ratio <= 0 || ratio > 16) return -1;
  if (num_groups == 0) return 0;
  if (!raw_token_keys_bf16 || !key_val_proj_f32 || !key_gate_proj_f32 ||
      !intra_group_ape_f32 || !key_norm_bf16 || !group_positions_dev || !out_group_keys_bf16) return -1;
  indexer_pool_groups_bf16_kernel<false><<<static_cast<uint32_t>(num_groups), 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(raw_token_keys_bf16), key_val_proj_f32, key_gate_proj_f32,
      intra_group_ape_f32, static_cast<const __nv_bfloat16*>(key_norm_bf16), group_positions_dev,
      num_groups, ratio, 0, 0, eps, rope_theta, static_cast<__nv_bfloat16*>(out_group_keys_bf16));
  return mla_last_err();
}

int32_t loom_cuda_indexer_pool_groups_mrope_bf16(
    void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32,
    const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16,
    const int32_t* group_mrope_pos3_dev, int32_t num_groups, int32_t ratio,
    int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta, void* out_group_keys_bf16) {
  if (num_groups < 0 || ratio <= 0 || ratio > 16 || mrope_s1 < 0 || mrope_s2 < 0 ||
      !(eps > 0.0f) || !std::isfinite(eps) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return -1;
  if (num_groups == 0) return 0;
  if (!raw_token_keys_bf16 || !key_val_proj_f32 || !key_gate_proj_f32 ||
      !intra_group_ape_f32 || !key_norm_bf16 || !group_mrope_pos3_dev || !out_group_keys_bf16) return -1;
  indexer_pool_groups_bf16_kernel<true><<<static_cast<uint32_t>(num_groups), 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(raw_token_keys_bf16), key_val_proj_f32, key_gate_proj_f32,
      intra_group_ape_f32, static_cast<const __nv_bfloat16*>(key_norm_bf16), group_mrope_pos3_dev,
      num_groups, ratio, mrope_s1, mrope_s2, eps, rope_theta,
      static_cast<__nv_bfloat16*>(out_group_keys_bf16));
  return mla_last_err();
}

int32_t loom_cuda_indexer_score_topk(
    void* stream, const void* q_bf16, const float* head_weights_f32, const void* group_keys_bf16,
    const int32_t* q_positions_dev, int32_t num_q, int32_t num_heads, int32_t total_groups,
    int32_t ratio, int32_t group_budget, float* scores_scratch_f32, int32_t* out_topk_logical_dev) {
  if (num_q < 0 || num_heads <= 0 || num_heads > 64 || total_groups < 0 || ratio <= 0 || group_budget <= 0) return -1;
  if (num_q == 0) return 0;
  if (!q_bf16 || !head_weights_f32 || !q_positions_dev || !out_topk_logical_dev) return -1;
  if (total_groups > 0 && (!group_keys_bf16 || !scores_scratch_f32)) return -1;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (total_groups > group_budget) {
    const dim3 grid(static_cast<uint32_t>((total_groups + 7) / 8), static_cast<uint32_t>(num_q), 1);
    const size_t smem = static_cast<size_t>(num_heads * 129) * sizeof(float);
    indexer_score_groups_kernel<<<grid, 256, smem, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), head_weights_f32, static_cast<const __nv_bfloat16*>(group_keys_bf16),
        q_positions_dev, num_q, num_heads, total_groups, ratio, scores_scratch_f32);
    int32_t rc = mla_last_err();
    if (rc != 0) return rc;
  }
  int32_t sort_p2 = 1;
  while (sort_p2 < group_budget) sort_p2 <<= 1;
  if (sort_p2 > 4096) return -2;
  indexer_select_expand_kernel<<<static_cast<uint32_t>(num_q), 256, static_cast<size_t>(sort_p2) * sizeof(int32_t), cu_stream>>>(
      scores_scratch_f32, q_positions_dev, num_q, total_groups, ratio, group_budget, sort_p2, out_topk_logical_dev);
  return mla_last_err();
}

int32_t loom_cuda_mla_absorbed_dfly_attn_bf16(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* hist_kv_c_bf16, const void* hist_k_pe_bf16,
    const int32_t* hist_slots_dev, int32_t hist_len, int32_t hist_cap, const void* draft_kv_c_bf16,
    const void* draft_k_pe_bf16, const float* sinks_f32, int32_t num_q_tokens, int32_t num_heads,
    int32_t kv_lora_rank, int32_t qk_rope_dim, bool causal_draft, float attn_scale, void* out_latent_bf16) {
  return launch_mla_absorbed_dfly_attn_impl(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, hist_kv_c_bf16,
      hist_k_pe_bf16, hist_slots_dev, nullptr, hist_len, hist_cap, draft_kv_c_bf16, draft_k_pe_bf16,
      sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, causal_draft, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_mla_absorbed_dfly_attn_bf16_devlen(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* hist_kv_c_bf16, const void* hist_k_pe_bf16,
    const int32_t* hist_slots_dev, const int32_t* d_hist_len, int32_t hist_cap, const void* draft_kv_c_bf16,
    const void* draft_k_pe_bf16, const float* sinks_f32, int32_t num_q_tokens, int32_t num_heads,
    int32_t kv_lora_rank, int32_t qk_rope_dim, bool causal_draft, float attn_scale, void* out_latent_bf16) {
  if (!d_hist_len) return -1;
  return launch_mla_absorbed_dfly_attn_impl(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, hist_kv_c_bf16,
      hist_k_pe_bf16, hist_slots_dev, d_hist_len, 0, hist_cap, draft_kv_c_bf16, draft_k_pe_bf16,
      sinks_f32, num_q_tokens, num_heads, kv_lora_rank, qk_rope_dim, causal_draft, attn_scale, out_latent_bf16);
}

}  // extern "C"
