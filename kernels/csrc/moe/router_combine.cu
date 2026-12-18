#include "../common/cuda_utils.cuh"

using namespace loom_kernel_cuda;

namespace {


/* ============================================================================
 * 1. Fused GPU BF16 -> NVFP4 (E2M1 + Directly Swizzled Sm1xxBlkScaledConfig)
 * ============================================================================ */
__global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t m,
    int32_t k,
    float inv_6_input_scale,
    float input_scale,
    uint8_t* __restrict__ out_e2m1,
    uint8_t* __restrict__ out_sf_swizzled) {
  const int32_t k_sf = k / 16;
  const int32_t k_tiles = (k_sf + 3) / 4;
  const int32_t m_padded = ((m + 127) / 128) * 128;
  const int32_t k_sf_padded = k_tiles * 4;

  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(m_padded) * k_sf_padded;
  if (idx >= total) return;

  const int32_t row = static_cast<int32_t>(idx / k_sf_padded);
  const int32_t b = static_cast<int32_t>(idx % k_sf_padded);

  const int32_t m_tile = row >> 7;
  const int32_t m_rem = row & 127;
  const int32_t r0 = m_rem & 31;
  const int32_t r1 = m_rem >> 5;
  const int32_t k_tile = b >> 2;
  const int32_t k_in = b & 3;
  const size_t sf_off = (static_cast<size_t>(m_tile) * k_tiles + k_tile) * 512ULL +
                        static_cast<size_t>(r0) * 16ULL + static_cast<size_t>(r1) * 4ULL + k_in;

  if (row >= m || b >= k_sf) {
    out_sf_swizzled[sf_off] = 0u;
    return;
  }

  const __nv_bfloat16* x_blk = x_bf16 + static_cast<size_t>(row) * k + static_cast<size_t>(b) * 16;
  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vals[i] = __bfloat162float(x_blk[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const uint8_t sf_bits = encode_ue4m3_rn_dev(amax * inv_6_input_scale);
  out_sf_swizzled[sf_off] = sf_bits;

  const float sf = decode_ue4m3_dev(sf_bits) * input_scale;
  const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  uint8_t* q_blk = out_e2m1 + static_cast<size_t>(row) * (k / 2) + static_cast<size_t>(b) * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t lo = encode_e2m1_rn_dev(vals[2 * i] * inv_sf);
    const uint8_t hi = encode_e2m1_rn_dev(vals[2 * i + 1] * inv_sf);
    q_blk[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
}


/*
 * Hardware REDUX + Single-Barrier 2-Stage 256-thread MoE Sigmoid Top-K Router (E <= 512, K <= 32)!
 *   - Consecutive assignment e0 = 2*tid, e1 = 2*tid + 1 guarantees smaller lane ALWAYS has smaller e!
 *   - Hardware __reduce_max_sync (1 instruction on SM80+/SM120) + __ballot_sync + __ffs picks exact max
 *     with deterministic smallest-e tie-breaking in ~3 cycles (vs 15 shuffles)!
 *   - ONLY 1 __syncthreads() in the entire kernel; 100% BIT-EXACT with serial reference!
 */
__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __reduce_max_sync(0xFFFFFFFFu, v);
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
#endif
}


template <int kStage2Chunk>
__global__ void moe_router_sigmoid_topk_fast512_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float scaling_factor,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const float* row = logits_f32 + static_cast<size_t>(t) * num_experts;

  const int32_t e0 = tid << 1;
  const int32_t e1 = e0 + 1;
  float raw0 = 0.0f, raw1 = 0.0f;
  uint32_t u0 = 0u, u1 = 0u; /* 0u corresponds to -INFINITY / invalid */
  if (e0 < num_experts) {
    raw0 = 1.0f / (1.0f + expf(-row[e0]));
    u0 = float_to_sortable_u32(raw0 + (bias_f32 ? bias_f32[e0] : 0.0f));
  }
  if (e1 < num_experts) {
    raw1 = 1.0f / (1.0f + expf(-row[e1]));
    u1 = float_to_sortable_u32(raw1 + (bias_f32 ? bias_f32[e1] : 0.0f));
  }

  __shared__ uint32_t s_cand_u[256];
  __shared__ int32_t s_cand_e[256];
  __shared__ float s_cand_r[256];

  /* Stage 1: Each of the 8 warps extracts its exact top-K in parallel using hardware REDUX (0 barriers!). */
  for (int32_t k = 0; k < top_k; ++k) {
    const bool pick1 = (u1 > u0);
    const uint32_t lu = pick1 ? u1 : u0;
    const int32_t le = pick1 ? e1 : e0;
    const float lr = pick1 ? raw1 : raw0;

    const uint32_t max_u = warp_reduce_max_u32(lu);
    const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFu, lu == max_u);
    const int32_t win_lane = __ffs(tie_mask) - 1;
    if (lane == win_lane) {
      const int32_t idx = warp * top_k + k;
      s_cand_u[idx] = max_u;
      s_cand_e[idx] = le;
      s_cand_r[idx] = lr;
      if (pick1) u1 = 0u;
      else u0 = 0u;
    }
  }

  __syncthreads(); /* ONLY 1 BARRIER IN THE ENTIRE KERNEL! */

  if (warp != 0) return;

  /* Stage 2: Warp 0 loads contiguous chunks (preserving exact ascending-e tie order across lanes!). */
  const int32_t total_cands = 8 * top_k;
  uint32_t cu[kStage2Chunk];
  int32_t ce[kStage2Chunk];
  float cr[kStage2Chunk];
  const int32_t base_idx = lane * kStage2Chunk;
#pragma unroll
  for (int i = 0; i < kStage2Chunk; ++i) {
    const int32_t idx = base_idx + i;
    if (idx < total_cands) {
      cu[i] = s_cand_u[idx];
      ce[i] = s_cand_e[idx];
      cr[i] = s_cand_r[idx];
    } else {
      cu[i] = 0u;
      ce[i] = 0x7FFFFFFF;
      cr[i] = 0.0f;
    }
  }

  int32_t* dst_id = out_ids + static_cast<size_t>(t) * top_k;
  float* dst_w = out_weights + static_cast<size_t>(t) * top_k;
  float w_sum = 0.0f;
  int32_t my_id = 0;
  float my_w = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    uint32_t lu = cu[0];
    int32_t le = ce[0];
    float lr = cr[0];
    int32_t li = 0;
#pragma unroll
    for (int i = 1; i < kStage2Chunk; ++i) {
      if (cu[i] > lu) {
        lu = cu[i];
        le = ce[i];
        lr = cr[i];
        li = i;
      }
    }

    const uint32_t max_u = warp_reduce_max_u32(lu);
    const uint32_t tie_mask = __ballot_sync(0xFFFFFFFFu, lu == max_u);
    const int32_t win_lane = __ffs(tie_mask) - 1;
    const int32_t be = __shfl_sync(0xFFFFFFFFu, le, win_lane);
    const float br = __shfl_sync(0xFFFFFFFFu, lr, win_lane);

    w_sum += br;
    if (lane == k) {
      my_id = be;
      my_w = br;
    }
    if (lane == win_lane) {
#pragma unroll
      for (int i = 0; i < kStage2Chunk; ++i) {
        if (i == li) cu[i] = 0u;
      }
    }
  }

  const float norm = norm_topk_prob ? (scaling_factor / (w_sum + 1e-20f)) : scaling_factor;
  if (lane < top_k) {
    dst_id[lane] = my_id;
    dst_w[lane] = my_w * norm;
  }
}


/* Generic parallel 256-thread MoE Sigmoid Top-K Router for num_experts > 512. */
__global__ void moe_router_sigmoid_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float scaling_factor,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
  const int32_t t = blockIdx.x;
  if (t >= num_tokens) return;
  extern __shared__ float s_router_smem[];
  float* s_raw = s_router_smem;        /* [num_experts] raw sigmoid */
  float* s_sel = s_raw + num_experts;  /* [num_experts] sigmoid + bias */

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const float* row = logits_f32 + static_cast<size_t>(t) * num_experts;
  for (int32_t e = tid; e < num_experts; e += blockDim.x) {
    const float sig = 1.0f / (1.0f + expf(-row[e]));
    s_raw[e] = sig;
    s_sel[e] = sig + (bias_f32 ? bias_f32[e] : 0.0f);
  }
  __syncthreads();

  __shared__ float s_wv[8];
  __shared__ int32_t s_we[8];
  __shared__ float s_norm;

  int32_t* dst_id = out_ids + static_cast<size_t>(t) * top_k;
  float* dst_w = out_weights + static_cast<size_t>(t) * top_k;
  float w_sum = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    float v = -FLT_MAX;
    int32_t best_e = 0x7FFFFFFF;
    for (int32_t e = tid; e < num_experts; e += blockDim.x) {
      const float sv = s_sel[e];
      if (sv > v || (sv == v && e < best_e)) {
        v = sv;
        best_e = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
      const int32_t oe = __shfl_down_sync(0xFFFFFFFFu, best_e, offset);
      if (ov > v || (ov == v && oe < best_e)) {
        v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_wv[warp] = v;
      s_we[warp] = best_e;
    }
    __syncthreads();

    if (warp == 0) {
      float bv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
      int32_t be = (lane < 8) ? s_we[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, offset);
        const int32_t oe = __shfl_down_sync(0xFFFFFFFFu, be, offset);
        if (ov > bv || (ov == bv && oe < be)) {
          bv = ov;
          be = oe;
        }
      }
      if (lane == 0) {
        if (be >= num_experts) be = 0;
        dst_id[k] = be;
        const float rw = s_raw[be];
        dst_w[k] = rw;
        w_sum += rw;
        s_sel[be] = -FLT_MAX;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    s_norm = norm_topk_prob ? (scaling_factor / (w_sum + 1e-20f)) : scaling_factor;
  }
  __syncthreads();

  const float norm = s_norm;
  for (int32_t k = tid; k < top_k; k += blockDim.x) {
    dst_w[k] *= norm;
  }
}


struct GroupQuantDesc {
  int32_t row_start;
  int32_t m_e;
  uint32_t total_items;
  uint32_t pad;
  float input_scale;
  float inv_6_input_scale;
  uint64_t sf_byte_offset;
};


struct QuantGroupSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  GroupQuantDesc* host_buf = nullptr;
  GroupQuantDesc* dev_buf = nullptr;
  size_t cap = 0;
  std::vector<GroupQuantDesc> scratch_descs;

  bool ensure(size_t count) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_err();
        return false;
      }
    }
    if (cap >= count) return true;
    const size_t new_cap = std::max<size_t>(count, 64);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;
    if (cudaHostAlloc(&host_buf, new_cap * sizeof(GroupQuantDesc), cudaHostAllocDefault) != cudaSuccess) {
      clear_cuda_err();
      return false;
    }
    if (cudaMalloc(&dev_buf, new_cap * sizeof(GroupQuantDesc)) != cudaSuccess) {
      clear_cuda_err();
      cudaFreeHost(host_buf);
      host_buf = nullptr;
      return false;
    }
    cap = new_cap;
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    done_event = nullptr;
    event_recorded = false;
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;
  }
};


struct QuantGroupRing {
  static constexpr uint32_t kSlots = 64;
  QuantGroupSlot slots[kSlots];
  std::atomic<uint32_t> next_hint{0};

  ~QuantGroupRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    QuantGroupSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire() {
    /* MRU-first slot scan (0..kSlots-1) keeps active pinned GroupQuantDesc buffers hot in Core 0 L1/L2 cache! */
    for (int attempt = 0; attempt < 64; ++attempt) {
      for (uint32_t i = 0; i < kSlots; ++i) {
        QuantGroupSlot& s = slots[i];
        std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
        if (!lk.owns_lock()) continue;
        if (!s.event_recorded) return {&s, std::move(lk)};
        cudaError_t q = cudaEventQuery(s.done_event);
        if (q == cudaSuccess) {
          s.event_recorded = false;
          return {&s, std::move(lk)};
        }
        if (q != cudaErrorNotReady) clear_cuda_err();
      }
    }
    const uint32_t start = next_hint.fetch_add(1, std::memory_order_relaxed);
    QuantGroupSlot& s = slots[start & (kSlots - 1)];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      if (cudaEventSynchronize(s.done_event) != cudaSuccess) clear_cuda_err();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};


QuantGroupRing& quant_group_ring() {
  static QuantGroupRing ring;
  return ring;
}

}  // namespace

namespace loom_kernel_cuda {

void release_router_combine_scratch() {
  for (auto& s : quant_group_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
  clear_cuda_err();
}

}  // namespace loom_kernel_cuda

namespace {


inline size_t compute_sf_bytes_local(int32_t rows, int32_t k_dim) {
  if (rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) return 0;
  const size_t m_tiles = (static_cast<size_t>(rows) + 127ULL) / 128ULL;
  const size_t k_tiles = (static_cast<size_t>(k_dim / 16) + 3ULL) / 4ULL;
  return m_tiles * k_tiles * 512ULL;
}


__global__ void quantize_bf16_to_nvfp4_grouped_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const GroupQuantDesc* __restrict__ descs,
    int32_t k,
    uint8_t* __restrict__ out_e2m1,
    uint8_t* __restrict__ out_sf_swizzled) {
  const GroupQuantDesc desc = descs[blockIdx.y];
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= desc.total_items) return;

  const int32_t k_sf = k / 16;
  const int32_t k_tiles = (k_sf + 3) / 4;
  const int32_t k_sf_padded = k_tiles * 4;

  const int32_t local_row = static_cast<int32_t>(idx / static_cast<uint32_t>(k_sf_padded));
  const int32_t b = static_cast<int32_t>(idx % static_cast<uint32_t>(k_sf_padded));

  const int32_t m_tile = local_row >> 7;
  const int32_t m_rem = local_row & 127;
  const int32_t r0 = m_rem & 31;
  const int32_t r1 = m_rem >> 5;
  const int32_t k_tile = b >> 2;
  const int32_t k_in = b & 3;
  const size_t sf_off = static_cast<size_t>(desc.sf_byte_offset) +
                        (static_cast<size_t>(m_tile) * k_tiles + k_tile) * 512ULL +
                        static_cast<size_t>(r0) * 16ULL + static_cast<size_t>(r1) * 4ULL + k_in;

  if (local_row >= desc.m_e || b >= k_sf) {
    out_sf_swizzled[sf_off] = 0u;
    return;
  }

  const int32_t global_row = desc.row_start + local_row;
  const __nv_bfloat16* x_blk = x_bf16 + static_cast<size_t>(global_row) * k + static_cast<size_t>(b) * 16;
  float vals[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vals[i] = __bfloat162float(x_blk[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const uint8_t sf_bits = encode_ue4m3_rn_dev(amax * desc.inv_6_input_scale);
  out_sf_swizzled[sf_off] = sf_bits;

  const float sf = decode_ue4m3_dev(sf_bits) * desc.input_scale;
  const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  uint8_t* q_blk = out_e2m1 + static_cast<size_t>(global_row) * (k / 2) + static_cast<size_t>(b) * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t lo = encode_e2m1_rn_dev(vals[2 * i] * inv_sf);
    const uint8_t hi = encode_e2m1_rn_dev(vals[2 * i + 1] * inv_sf);
    q_blk[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
}


/*
 * Deterministic scatter-weighted-add (ZERO atomicAdd!) for BOTH small and large `num_rows`:
 * - num_rows <= 512: column-parallel SMEM metadata broadcast (100% bit-exact ascending-row order).
 * - num_rows > 512: 16-stripe token-partitioned warps (32 threads x 16 disjoint `(tok & 15)` stripes ->
 *   768 CTAs at dim=1536 across SM120 with zero atomicAdd and zero extra VRAM).
 */
__global__ void scatter_weighted_add_bf16_to_f32_det_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_to_token,
    const float* __restrict__ weights,
    int32_t num_rows,
    int32_t dim,
    bool use_smem,
    float* __restrict__ inout_acc_f32) {
  if (use_smem) {
    extern __shared__ char s_raw[];
    int32_t* s_tok = reinterpret_cast<int32_t*>(s_raw);
    float* s_wt = reinterpret_cast<float*>(s_tok + num_rows);
    for (int32_t r = threadIdx.x; r < num_rows; r += blockDim.x) {
      s_tok[r] = row_to_token[r];
      s_wt[r] = weights ? weights[r] : 1.0f;
    }
    __syncthreads();

    const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    for (int32_t r = 0; r < num_rows; ++r) {
      const int32_t tok = s_tok[r];
      if (tok < 0) continue;
      inout_acc_f32[static_cast<size_t>(tok) * dim + d] =
          fmaf(s_wt[r], __bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d)),
               inout_acc_f32[static_cast<size_t>(tok) * dim + d]);
    }
    return;
  }

  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  const int32_t my_stripe = static_cast<int32_t>(blockIdx.y);
  const int32_t stripe_mask = static_cast<int32_t>(gridDim.y) - 1;
  for (int32_t r = 0; r < num_rows; ++r) {
    const int32_t tok = __ldg(row_to_token + r);
    if (tok < 0 || (tok & stripe_mask) != my_stripe) continue;
    const float w = weights ? __ldg(weights + r) : 1.0f;
    const float v = __bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d));
    const size_t dst_idx = static_cast<size_t>(tok) * dim + d;
    inout_acc_f32[dst_idx] = fmaf(w, v, inout_acc_f32[dst_idx]);
  }
}


__global__ void add_f32_to_bf16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    int64_t n,
    __nv_bfloat16* __restrict__ dst) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float va = a ? a[i] : 0.0f;
  const float vb = b ? b[i] : 0.0f;
  dst[i] = __float2bfloat16_rn(va + vb);
}


/*
 * Order-invariant FP64 scatter-weighted-add (zero atomicAdd, 53-bit mantissa).
 * Two dispatch paths controlled by `use_smem`:
 *   - Fast path (`num_rows <= 512`, `use_smem=true`, `grid = ((dim+31)/32, 8)` or `num_tokens`):
 *     caches row indices and weights in shared memory; each warp scans rows for `tok == blockIdx.y`
 *     in ascending `r` order (falling back to `blockIdx.y == 0` over all rows if any `tok >= 8`).
 *   - Large-row path (`num_rows > 512`, `use_smem=false`, `grid = ((dim+31)/32, 16)`):
 *     each warp processes token stripe `(tok & (gridDim.y - 1)) == blockIdx.y` in ascending `r` order.
 */
__global__ void scatter_weighted_add_bf16_to_f64_det_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_to_token,
    const float* __restrict__ weights,
    int32_t num_rows,
    int32_t dim,
    bool use_smem,
    int32_t zero_init_tokens,
    double* __restrict__ inout_acc_f64) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (use_smem) {
    extern __shared__ char s_raw[];
    int32_t* s_rows = reinterpret_cast<int32_t*>(s_raw);
    float* s_wt = reinterpret_cast<float*>(s_rows + num_rows);
    __shared__ int32_t s_count;
    __shared__ int32_t s_overflow;
    const int32_t my_tok = static_cast<int32_t>(blockIdx.y);

    if (threadIdx.x == 0) {
      int32_t cnt = 0;
      int32_t ov = 0;
      for (int32_t r = 0; r < num_rows; ++r) {
        const int32_t tk = row_to_token[r];
        if (tk >= 8) {
          ov = 1;
        } else if (tk == my_tok) {
          s_rows[cnt] = r;
          s_wt[cnt] = weights ? weights[r] : 1.0f;
          ++cnt;
        }
      }
      s_count = cnt;
      s_overflow = ov;
    }
    __syncthreads();

    if (d >= dim) return;
    if (s_overflow == 0) {
      const int32_t cnt = s_count;
      if (zero_init_tokens > 0) {
        if (my_tok >= zero_init_tokens) return;
        double acc = 0.0;
        for (int32_t i = 0; i < cnt; ++i) {
          const int32_t r = s_rows[i];
          const double w = static_cast<double>(s_wt[i]);
          const double v = static_cast<double>(__bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d)));
          acc = fma(w, v, acc);
        }
        inout_acc_f64[static_cast<size_t>(my_tok) * dim + d] = acc;
        return;
      }
      if (cnt == 0) return;
      double acc = 0.0;
      for (int32_t i = 0; i < cnt; ++i) {
        const int32_t r = s_rows[i];
        const double w = static_cast<double>(s_wt[i]);
        const double v = static_cast<double>(__bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d)));
        acc = fma(w, v, acc);
      }
      inout_acc_f64[static_cast<size_t>(my_tok) * dim + d] += acc;
      return;
    }
    /* Rare fallback when any tok >= 8: only blockIdx.y == 0 executes all rows in order. */
    if (my_tok != 0) return;
    if (zero_init_tokens > 0) {
      for (int32_t t = 0; t < zero_init_tokens; ++t) {
        inout_acc_f64[static_cast<size_t>(t) * dim + d] = 0.0;
      }
    }
    for (int32_t r = 0; r < num_rows; ++r) {
      const int32_t tok = __ldg(row_to_token + r);
      if (tok < 0) continue;
      const double w = static_cast<double>(weights ? __ldg(weights + r) : 1.0f);
      const double v = static_cast<double>(__bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d)));
      const size_t dst_idx = static_cast<size_t>(tok) * dim + d;
      inout_acc_f64[dst_idx] = fma(w, v, inout_acc_f64[dst_idx]);
    }
    return;
  }

  if (d >= dim) return;
  const int32_t my_stripe = static_cast<int32_t>(blockIdx.y);
  const int32_t stripe_mask = static_cast<int32_t>(gridDim.y) - 1;
  for (int32_t r = 0; r < num_rows; ++r) {
    const int32_t tok = __ldg(row_to_token + r);
    if (tok < 0 || (tok & stripe_mask) != my_stripe) continue;
    const double w = static_cast<double>(weights ? __ldg(weights + r) : 1.0f);
    const double v = static_cast<double>(__bfloat162float(__ldg(src + static_cast<size_t>(r) * dim + d)));
    const size_t dst_idx = static_cast<size_t>(tok) * dim + d;
    inout_acc_f64[dst_idx] = fma(w, v, inout_acc_f64[dst_idx]);
  }
}


__global__ void add_f64_to_bf16_kernel(
    const double* __restrict__ a,
    const double* __restrict__ b,
    int64_t n,
    __nv_bfloat16* __restrict__ dst) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double va = a ? a[i] : 0.0;
  const double vb = b ? b[i] : 0.0;
  dst[i] = __float2bfloat16_rn(static_cast<float>(va + vb));
}

}  // namespace

extern "C" {


int32_t loom_cuda_quantize_bf16_to_nvfp4(
    void* stream,
    const void* x_bf16,
    int32_t m,
    int32_t k,
    float input_scale,
    void* out_e2m1,
    void* out_scales_swizzled) {
  if (m < 0 || k <= 0 || (k % 16) != 0) return -1;
  if (m == 0) return 0;
  if (!x_bf16 || !out_e2m1 || !out_scales_swizzled) return -1;
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const int32_t m_padded = ((m + 127) / 128) * 128;
  const int32_t k_sf_padded = (((k / 16) + 3) / 4) * 4;
  const size_t total = static_cast<size_t>(m_padded) * k_sf_padded;
  constexpr uint32_t kThreads = 256;
  const uint32_t blocks = static_cast<uint32_t>((total + kThreads - 1) / kThreads);
  quantize_bf16_to_nvfp4_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), m, k,
      1.0f / (6.0f * safe_in), safe_in,
      static_cast<uint8_t*>(out_e2m1),
      static_cast<uint8_t*>(out_scales_swizzled));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_moe_router_sigmoid_topk(
    void* stream,
    const float* logits_f32,
    const float* e_score_bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    int32_t* out_topk_ids,
    float* out_topk_weights) {
  if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) return -1;
  if (num_tokens == 0) return 0;
  if (!logits_f32 || !out_topk_ids || !out_topk_weights) return -1;
  if (num_experts <= 512 && top_k <= 16) {
    moe_router_sigmoid_topk_fast512_kernel<4><<<static_cast<uint32_t>(num_tokens), 256, 0,
                                                static_cast<cudaStream_t>(stream)>>>(
        logits_f32, e_score_bias_f32, num_tokens, num_experts, top_k,
        norm_topk_prob, routed_scaling_factor, out_topk_ids, out_topk_weights);
  } else if (num_experts <= 512 && top_k <= 32) {
    moe_router_sigmoid_topk_fast512_kernel<8><<<static_cast<uint32_t>(num_tokens), 256, 0,
                                                static_cast<cudaStream_t>(stream)>>>(
        logits_f32, e_score_bias_f32, num_tokens, num_experts, top_k,
        norm_topk_prob, routed_scaling_factor, out_topk_ids, out_topk_weights);
  } else {
    const size_t smem_bytes = static_cast<size_t>(2 * num_experts) * sizeof(float);
    moe_router_sigmoid_topk_kernel<<<static_cast<uint32_t>(num_tokens), 256, smem_bytes,
                                     static_cast<cudaStream_t>(stream)>>>(
        logits_f32, e_score_bias_f32, num_tokens, num_experts, top_k,
        norm_topk_prob, routed_scaling_factor, out_topk_ids, out_topk_weights);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_quantize_bf16_to_nvfp4_grouped(
    void* stream,
    const void* x_bf16,
    const int32_t* expert_offsets,
    const float* input_scales,
    int32_t num_experts,
    int32_t k,
    void* out_e2m1,
    void* out_scales_swizzled) {
  if (num_experts < 0 || k <= 0 || (k % 16) != 0) return -1;
  if (num_experts == 0) return 0;
  if (!x_bf16 || !expert_offsets || !out_e2m1 || !out_scales_swizzled) return -1;
  if (expert_offsets[0] != 0) return -1;

  const int32_t k_sf_padded = (((k / 16) + 3) / 4) * 4;
  QuantGroupRing::Lease lease = quant_group_ring().acquire();
  QuantGroupSlot& slot = *lease.slot;
  slot.scratch_descs.clear();

  uint64_t sf_cursor = 0;
  uint32_t max_items = 0;
  for (int32_t e = 0; e < num_experts; ++e) {
    const int32_t row_start = expert_offsets[e];
    const int32_t m_e = expert_offsets[e + 1] - row_start;
    if (m_e < 0) return -1;
    if (m_e == 0) continue;
    const int32_t m_padded = ((m_e + 127) / 128) * 128;
    const uint64_t items_64 = static_cast<uint64_t>(m_padded) * static_cast<uint64_t>(k_sf_padded);
    if (items_64 == 0 || items_64 > std::numeric_limits<uint32_t>::max()) return -2;
    const uint32_t items = static_cast<uint32_t>(items_64);
    const float raw_in = input_scales ? input_scales[e] : 1.0f;
    const float safe_in = (raw_in > 0.0f) ? raw_in : 1.0f;
    slot.scratch_descs.push_back({row_start, m_e, items, 0u, safe_in, 1.0f / (6.0f * safe_in), sf_cursor});
    sf_cursor += compute_sf_bytes_local(m_e, k);
    if (items > max_items) max_items = items;
  }

  if (slot.scratch_descs.empty()) return 0;
  if (slot.scratch_descs.size() > 65535u) return -2;
  if (!slot.ensure(slot.scratch_descs.size())) return -11;

  const size_t copy_bytes = slot.scratch_descs.size() * sizeof(GroupQuantDesc);
  std::memcpy(slot.host_buf, slot.scratch_descs.data(), copy_bytes);

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  cudaError_t err = cudaMemcpyAsync(slot.dev_buf, slot.host_buf, copy_bytes, cudaMemcpyHostToDevice, cu_stream);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }

  constexpr uint32_t kThreads = 256;
  dim3 grid((max_items + kThreads - 1u) / kThreads, static_cast<uint32_t>(slot.scratch_descs.size()), 1);
  quantize_bf16_to_nvfp4_grouped_kernel<<<grid, kThreads, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), slot.dev_buf, k,
      static_cast<uint8_t*>(out_e2m1), static_cast<uint8_t*>(out_scales_swizzled));

  err = cudaGetLastError();
  if (cudaEventRecord(slot.done_event, cu_stream) == cudaSuccess) {
    slot.event_recorded = true;
  } else {
    clear_cuda_err();
  }
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_scatter_weighted_add_bf16_to_f32(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t dim,
    float* inout_acc_f32) {
  if (num_rows < 0 || dim <= 0) return -1;
  if (num_rows == 0) return 0;
  if (!src_bf16 || !row_to_token_dev || !inout_acc_f32) return -1;
  if (num_rows <= 512) {
    const uint32_t blocks = static_cast<uint32_t>((dim + 255) / 256);
    const size_t smem_bytes = static_cast<size_t>(num_rows) * (sizeof(int32_t) + sizeof(float));
    scatter_weighted_add_bf16_to_f32_det_kernel<<<blocks, 256, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), row_to_token_dev, weights_dev,
        num_rows, dim, /*use_smem=*/true, inout_acc_f32);
  } else {
    const dim3 grid(static_cast<uint32_t>((dim + 31) / 32), 16u, 1u);
    scatter_weighted_add_bf16_to_f32_det_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), row_to_token_dev, weights_dev,
        num_rows, dim, /*use_smem=*/false, inout_acc_f32);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_add_f32_to_bf16(
    void* stream,
    const float* a_f32,
    const float* b_f32,
    int64_t num_elems,
    void* dst_bf16) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!dst_bf16) return -1;
  const uint32_t blocks = static_cast<uint32_t>((num_elems + 255) / 256);
  add_f32_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      a_f32, b_f32, num_elems, static_cast<__nv_bfloat16*>(dst_bf16));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_scatter_weighted_add_bf16_to_f64(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t dim,
    double* inout_acc_f64) {
  if (num_rows < 0 || dim <= 0) return -1;
  if (num_rows == 0) return 0;
  if (!src_bf16 || !row_to_token_dev || !inout_acc_f64) return -1;
  const bool use_smem = (num_rows <= 512);
  /* Always 32 threads/block (1 warp per 32 hidden cols) x 8/16 disjoint token stripes -> 384-768 CTAs
   * spreading work across SM120 with zero atomicAdd and deterministic ascending-row FP64 order. */
  const uint32_t threads = 32u;
  const dim3 grid(static_cast<uint32_t>((dim + 31) / 32), use_smem ? 8u : 16u, 1u);
  const size_t smem_bytes = use_smem ? (static_cast<size_t>(num_rows) * (sizeof(int32_t) + sizeof(float))) : 0ULL;
  scatter_weighted_add_bf16_to_f64_det_kernel<<<grid, threads, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), row_to_token_dev, weights_dev,
      num_rows, dim, use_smem, /*zero_init_tokens=*/0, inout_acc_f64);
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}


int32_t loom_cuda_scatter_weighted_set_bf16_to_f64(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t num_tokens,
    int32_t dim,
    double* out_acc_f64) {
  if (num_rows < 0 || num_tokens < 0 || dim <= 0) return -1;
  if (num_tokens == 0) return 0;
  if (!out_acc_f64) return -1;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (num_rows == 0) {
    cudaError_t err = cudaMemsetAsync(out_acc_f64, 0,
                                      static_cast<size_t>(num_tokens) * static_cast<size_t>(dim) * sizeof(double),
                                      cu_stream);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }
  if (!src_bf16 || !row_to_token_dev) return -1;
  if (num_rows <= 512 && num_tokens <= 8) {
    const uint32_t threads = 32u;
    const dim3 grid(static_cast<uint32_t>((dim + 31) / 32), static_cast<uint32_t>(num_tokens), 1u);
    const size_t smem_bytes = static_cast<size_t>(num_rows) * (sizeof(int32_t) + sizeof(float));
    scatter_weighted_add_bf16_to_f64_det_kernel<<<grid, threads, smem_bytes, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), row_to_token_dev, weights_dev,
        num_rows, dim, /*use_smem=*/true, num_tokens, out_acc_f64);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }
  cudaError_t merr = cudaMemsetAsync(out_acc_f64, 0,
                                     static_cast<size_t>(num_tokens) * static_cast<size_t>(dim) * sizeof(double),
                                     cu_stream);
  if (merr != cudaSuccess) return -static_cast<int32_t>(merr);
  return loom_cuda_scatter_weighted_add_bf16_to_f64(
      stream, src_bf16, row_to_token_dev, weights_dev, num_rows, dim, out_acc_f64);
}


int32_t loom_cuda_add_f64_to_bf16(
    void* stream,
    const double* a_f64,
    const double* b_f64,
    int64_t num_elems,
    void* dst_bf16) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  if (!dst_bf16) return -1;
  const uint32_t blocks = static_cast<uint32_t>((num_elems + 255) / 256);
  add_f64_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      a_f64, b_f64, num_elems, static_cast<__nv_bfloat16*>(dst_bf16));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // extern "C"
