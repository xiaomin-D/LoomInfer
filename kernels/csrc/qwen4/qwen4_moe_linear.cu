/*
 * Qwen4 SM120 CUDA Kernels: Router Top-K, FP8-G32 & NVFP4 Linears, and Top-K MoE (Full & Split).
 */
#include "qwen4_common.cuh"

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

namespace {

/* ============================================================================
 * 5. Warp-Parallel Softmax Top-K Router & PLE Kernels
 * ============================================================================ */

/* Shared zero-spill pure-register warp Softmax + Top-K (kPerLane=8 -> E<=256; kPerLane=16 -> E<=512). */
template <int kPerLane>
__device__ __forceinline__ void q4_warp_router_softmax_topk(
    const float* __restrict__ row, int32_t E, int32_t K, int32_t norm_prob, int lane,
    int32_t* __restrict__ out_ids_row, float* __restrict__ out_wts_row, int32_t* s_eid_row_opt) {
  float v[kPerLane];
  float mx = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int32_t idx = i * 32 + lane;
    if (idx < E) { const float lv = __ldg(row + idx); v[i] = lv; mx = fmaxf(mx, lv); }
    else { v[i] = -FLT_MAX; }
  }
  mx = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(mx), 0);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    if (i * 32 + lane < E) { v[i] = expf(v[i] - mx); sum += v[i]; }
    else { v[i] = -2.0f; }
  }
  sum = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(sum), 0);
  const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) { if (i * 32 + lane < E) v[i] *= inv; }

  float wsum = 0.0f;
  int32_t my_id = 0;
  float my_wt = 0.0f;
  for (int32_t k = 0; k < K; ++k) {
    float bv = -1.0f;
    int32_t bi = 0;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int32_t idx = i * 32 + lane;
      if (idx < E && (v[i] > bv || (v[i] == bv && idx < bi))) { bv = v[i]; bi = idx; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const float gv = __shfl_sync(0xFFFFFFFFu, bv, 0);
    const int32_t gi = __shfl_sync(0xFFFFFFFFu, bi, 0);
    if (K <= 32) {
      if (lane == k) { my_id = gi; my_wt = gv; }
      wsum += gv;
    } else if (lane == 0) {
      out_ids_row[k] = gi; out_wts_row[k] = gv; wsum += gv;
    }
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { if (i * 32 + lane == gi) v[i] = -2.0f; }
  }
  if (K <= 32) {
    if (lane < K) {
      out_ids_row[lane] = my_id;
      out_wts_row[lane] = (norm_prob && wsum > 0.0f) ? (my_wt * (1.0f / wsum)) : my_wt;
      if (s_eid_row_opt) s_eid_row_opt[lane] = (my_id >= 0 && my_id < E) ? my_id : -1;
    }
  } else if (lane == 0 && norm_prob && wsum > 0.0f) {
    const float inv_w = 1.0f / wsum;
    for (int32_t k = 0; k < K; ++k) out_wts_row[k] *= inv_w;
  }
}

template <int kPerLane>
__launch_bounds__(32)
__global__ void moe_router_softmax_topk_warp_kernel(
    const float* __restrict__ logits, int32_t T, int32_t E, int32_t K, int32_t norm_prob,
    int32_t* __restrict__ out_ids, float* __restrict__ out_wts) {
  const int32_t t = blockIdx.x;
  if (t >= T) return;
  q4_warp_router_softmax_topk<kPerLane>(
      logits + static_cast<size_t>(t) * E, E, K, norm_prob, threadIdx.x,
      out_ids + static_cast<size_t>(t) * K, out_wts + static_cast<size_t>(t) * K, nullptr);
}


/* ============================================================================
 * 6. SM120 0-ULP Group-32 FP8 W8A16 Linear (2 rows/warp Small-M + TC Prefill!)
 * ============================================================================ */

template <int TM, bool F32Out>
__launch_bounds__(128, (TM <= 6 ? 6 : 4))
__global__ void fp8_g32_linear_tm_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __half* __restrict__ b_sf_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    float beta,
    void* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * TM;
  if (row0 >= N || m0 >= M) return;
  const int32_t row1 = row0 + 1;
  const bool has_r1 = (row1 < N);

  const int32_t m_end = min(TM, M - m0);
  const int32_t K16 = K >> 4;
  const int32_t NG = K >> 5;
  const int32_t a_stride_u4 = K >> 3;
  const uint4* w0_v = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row0) * K);
  const uint4* w1_v = has_r1 ? reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row1) * K) : w0_v;
  const __half* sf0 = b_sf_f16 + static_cast<size_t>(row0) * NG;
  const __half* sf1 = has_r1 ? (b_sf_f16 + static_cast<size_t>(row1) * NG) : sf0;
  const uint4* a_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m0) * K);
  constexpr float kInv256 = 1.0f / 256.0f;

  float acc0[TM];
  float acc1[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  for (int32_t blk16 = lane; blk16 < K16; blk16 += 32) {
    const uint4 bv0 = __ldg(w0_v + blk16);
    const uint4 bv1 = has_r1 ? __ldg(w1_v + blk16) : make_uint4(0u, 0u, 0u, 0u);
    const int32_t g = blk16 >> 1;
    const float sc0 = __half2float(__ldg(sf0 + g)) * kInv256;
    const float sc1 = has_r1 ? (__half2float(__ldg(sf1 + g)) * kInv256) : 0.0f;
    const int32_t ak0 = blk16 << 1;

    /* Half 0: 8 FP8 weights per row, pre-scaled by group scale -> ZERO extra acc regs & 0-ULP M-invariant! */
    float2 r0[4], r1[4];
    unpack_fp8x8_f32(make_uint2(bv0.x, bv0.y), r0);
    unpack_fp8x8_f32(make_uint2(bv1.x, bv1.y), r1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r0[i].x *= sc0; r0[i].y *= sc0;
      r1[i].x *= sc1; r1[i].y *= sc1;
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < m_end) {
        const uint4 av = __ldg(a_base + static_cast<size_t>(m) * a_stride_u4 + ak0);
        const float2 a0 = unpack_bf16x2_u32(av.x);
        const float2 a1 = unpack_bf16x2_u32(av.y);
        const float2 a2 = unpack_bf16x2_u32(av.z);
        const float2 a3 = unpack_bf16x2_u32(av.w);
        float s0 = acc0[m];
        float s1 = acc1[m];
        s0 = fmaf(a0.x, r0[0].x, s0); s1 = fmaf(a0.x, r1[0].x, s1);
        s0 = fmaf(a0.y, r0[0].y, s0); s1 = fmaf(a0.y, r1[0].y, s1);
        s0 = fmaf(a1.x, r0[1].x, s0); s1 = fmaf(a1.x, r1[1].x, s1);
        s0 = fmaf(a1.y, r0[1].y, s0); s1 = fmaf(a1.y, r1[1].y, s1);
        s0 = fmaf(a2.x, r0[2].x, s0); s1 = fmaf(a2.x, r1[2].x, s1);
        s0 = fmaf(a2.y, r0[2].y, s0); s1 = fmaf(a2.y, r1[2].y, s1);
        s0 = fmaf(a3.x, r0[3].x, s0); s1 = fmaf(a3.x, r1[3].x, s1);
        s0 = fmaf(a3.y, r0[3].y, s0); s1 = fmaf(a3.y, r1[3].y, s1);
        acc0[m] = s0;
        acc1[m] = s1;
      }
    }

    /* Half 1: 8 FP8 weights per row (bv.z, bv.w) */
    unpack_fp8x8_f32(make_uint2(bv0.z, bv0.w), r0);
    unpack_fp8x8_f32(make_uint2(bv1.z, bv1.w), r1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r0[i].x *= sc0; r0[i].y *= sc0;
      r1[i].x *= sc1; r1[i].y *= sc1;
    }
    const int32_t ak1 = ak0 + 1;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < m_end) {
        const uint4 av = __ldg(a_base + static_cast<size_t>(m) * a_stride_u4 + ak1);
        const float2 a0 = unpack_bf16x2_u32(av.x);
        const float2 a1 = unpack_bf16x2_u32(av.y);
        const float2 a2 = unpack_bf16x2_u32(av.z);
        const float2 a3 = unpack_bf16x2_u32(av.w);
        float s0 = acc0[m];
        float s1 = acc1[m];
        s0 = fmaf(a0.x, r0[0].x, s0); s1 = fmaf(a0.x, r1[0].x, s1);
        s0 = fmaf(a0.y, r0[0].y, s0); s1 = fmaf(a0.y, r1[0].y, s1);
        s0 = fmaf(a1.x, r0[1].x, s0); s1 = fmaf(a1.x, r1[1].x, s1);
        s0 = fmaf(a1.y, r0[1].y, s0); s1 = fmaf(a1.y, r1[1].y, s1);
        s0 = fmaf(a2.x, r0[2].x, s0); s1 = fmaf(a2.x, r1[2].x, s1);
        s0 = fmaf(a2.y, r0[2].y, s0); s1 = fmaf(a2.y, r1[2].y, s1);
        s0 = fmaf(a3.x, r0[3].x, s0); s1 = fmaf(a3.x, r1[3].x, s1);
        s0 = fmaf(a3.y, r0[3].y, s0); s1 = fmaf(a3.y, r1[3].y, s1);
        acc0[m] = s0;
        acc1[m] = s1;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const float v0 = warp_reduce_sum(acc0[m]);
    const float v1 = warp_reduce_sum(acc1[m]);
    if (lane == 0 && m < m_end) {
      const size_t oidx0 = static_cast<size_t>(m0 + m) * N + row0;
      if constexpr (F32Out) {
        float* of = static_cast<float*>(out);
        of[oidx0] = v0;
        if (has_r1) of[oidx0 + 1] = v1;
      } else {
        auto* ob = static_cast<__nv_bfloat16*>(out);
        const float f0 = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[oidx0]), v0) : v0;
        ob[oidx0] = __float2bfloat16_rn(f0);
        if (has_r1) {
          const float f1 = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[oidx0 + 1]), v1) : v1;
          ob[oidx0 + 1] = __float2bfloat16_rn(f1);
        }
      }
    }
  }
}

/* 1-Row/CTA In-CTA Split-K=8 FP8-G32 Linear for Small-N Large-K (e.g. 260x8192 HC down+inj). */
template <int TM, bool F32Out>
__launch_bounds__(256, 3)
__global__ void fp8_g32_linear_small_n_splitk_tm_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __half* __restrict__ b_sf_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    float beta,
    void* __restrict__ out) {
  const int32_t n = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * TM;
  if (n >= N || m0 >= M) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t m_end = min(TM, M - m0);
  const int32_t K16 = K >> 4;
  const int32_t NG = K >> 5;
  const int32_t a_stride_u4 = K >> 3;
  const uint4* w16 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(n) * K);
  const __half* sf_row = b_sf_f16 + static_cast<size_t>(n) * NG;
  const uint4* a_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m0) * K);
  constexpr float kInv256 = 1.0f / 256.0f;

  float acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

  for (int32_t blk16 = warp * 32 + lane; blk16 < K16; blk16 += 256) {
    const uint4 wv = __ldg(w16 + blk16);
    const float sc = __half2float(__ldg(sf_row + (blk16 >> 1))) * kInv256;
    const int32_t k_u4 = blk16 << 1;

    float2 wf[4];
    unpack_fp8x8_f32(make_uint2(wv.x, wv.y), wf);
#pragma unroll
    for (int i = 0; i < 4; ++i) { wf[i].x *= sc; wf[i].y *= sc; }
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < m_end) {
        acc[m] += dot_bf16x8_f32x8(__ldg(a_base + static_cast<size_t>(m) * a_stride_u4 + k_u4), wf);
      }
    }

    unpack_fp8x8_f32(make_uint2(wv.z, wv.w), wf);
#pragma unroll
    for (int i = 0; i < 4; ++i) { wf[i].x *= sc; wf[i].y *= sc; }
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < m_end) {
        acc[m] += dot_bf16x8_f32x8(__ldg(a_base + static_cast<size_t>(m) * a_stride_u4 + k_u4 + 1), wf);
      }
    }
  }

  __shared__ float smem[TM][8];
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    const float wv = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][warp] = wv;
  }
  __syncthreads();

  if (threadIdx.x < m_end) {
    const int m = threadIdx.x;
    const float v = ((smem[m][0] + smem[m][1]) + (smem[m][2] + smem[m][3])) +
                    ((smem[m][4] + smem[m][5]) + (smem[m][6] + smem[m][7]));
    const size_t oidx = static_cast<size_t>(m0 + m) * N + n;
    if constexpr (F32Out) {
      static_cast<float*>(out)[oidx] = v;
    } else {
      auto* ob = static_cast<__nv_bfloat16*>(out);
      const float fin = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[oidx]), v) : v;
      ob[oidx] = __float2bfloat16_rn(fin);
    }
  }
}

/* SM120 Hardware BF16 Tensor Core Group-32 FP8 W8A16 Prefill GEMM (BM=32, BN=64, BK=32, Split-K capable!).
 * Only 7.5 KiB SMEM & 16 accumulators/thread -> 6 CTAs/SM, full SM saturation even for small N (e.g. 260x8192)! */
template <bool F32Out, bool SplitK>
__launch_bounds__(128, 6)
__global__ void fp8_g32_linear_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __half* __restrict__ b_sf_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    float beta,
    void* __restrict__ out,
    float* __restrict__ splitk_buf) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t kz = static_cast<int32_t>(blockIdx.z);
  if (n0 >= N || m0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1; /* 0..1 -> 16 M-rows = 1 x m16 */
  const int wn = warp & 1;  /* 0..1 -> 32 N-cols = 4 x n8 */
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int32_t NG = K >> 5;
  constexpr float kInv256 = 1.0f / 256.0f;

  const int32_t total_g = NG;
  const int32_t g_per_z = (total_g + split_k - 1) / split_k;
  const int32_t g0 = kz * g_per_z;
  const int32_t g1 = min(total_g, g0 + g_per_z);

  __shared__ __nv_bfloat16 As[32][40];
  __shared__ __nv_bfloat16 Bs[64][40];

  float c[4][4];
#pragma unroll
  for (int in = 0; in < 4; ++in) {
    c[in][0] = 0.0f; c[in][1] = 0.0f; c[in][2] = 0.0f; c[in][3] = 0.0f;
  }

  const int a_row = tid >> 2;  /* 0..31 */
  const int a_c8 = tid & 3;    /* 0..3 -> 8 BF16 */
  const int32_t gm_a = m0 + a_row;
  const __nv_bfloat16* a_row_ptr = (gm_a < M) ? (a + static_cast<size_t>(gm_a) * K) : nullptr;

  const int b_row = tid >> 1;  /* 0..63 */
  const int b_half = tid & 1;  /* 0..1 -> 16 FP8 */
  const int32_t gn_b = n0 + b_row;
  const uint8_t* b_row_ptr = (gn_b < N) ? (b_fp8 + static_cast<size_t>(gn_b) * K) : nullptr;
  const __half* b_sf_ptr = (gn_b < N) ? (b_sf_f16 + static_cast<size_t>(gn_b) * NG) : nullptr;

  for (int32_t g = g0; g < g1; ++g) {
    const int32_t k0 = g << 5;

    /* Load A[32, 32] BF16 (128 x uint4 = 1/thread!) */
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (a_row_ptr) {
      av = __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k0) + a_c8);
    }
    reinterpret_cast<uint4*>(&As[a_row][a_c8 * 8])[0] = av;

    /* Load & dequantize B[64, 32] FP8-G32 -> BF16 (128 x uint4 = 1/thread!) */
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
    if (b_row_ptr) {
      const float sc = __half2float(__ldg(b_sf_ptr + g)) * kInv256;
      const uint4 q = __ldg(reinterpret_cast<const uint4*>(b_row_ptr + k0) + b_half);
      float2 f0[4], f1[4];
      unpack_fp8x8_f32(make_uint2(q.x, q.y), f0);
      unpack_fp8x8_f32(make_uint2(q.z, q.w), f1);
      w0.x = pack_float2_bf16x2_u32(f0[0].x * sc, f0[0].y * sc);
      w0.y = pack_float2_bf16x2_u32(f0[1].x * sc, f0[1].y * sc);
      w0.z = pack_float2_bf16x2_u32(f0[2].x * sc, f0[2].y * sc);
      w0.w = pack_float2_bf16x2_u32(f0[3].x * sc, f0[3].y * sc);
      w1.x = pack_float2_bf16x2_u32(f1[0].x * sc, f1[0].y * sc);
      w1.y = pack_float2_bf16x2_u32(f1[1].x * sc, f1[1].y * sc);
      w1.z = pack_float2_bf16x2_u32(f1[2].x * sc, f1[2].y * sc);
      w1.w = pack_float2_bf16x2_u32(f1[3].x * sc, f1[3].y * sc);
    }
    reinterpret_cast<uint4*>(&Bs[b_row][b_half * 16])[0] = w0;
    reinterpret_cast<uint4*>(&Bs[b_row][b_half * 16 + 8])[0] = w1;
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const int mr = wm * 16 + gid;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[mr][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[mr + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[mr][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[mr + 8][kk + t4 * 2 + 8]);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        const int nr = wn * 32 + in * 8 + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[nr][kk + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[nr][kk + t4 * 2 + 8]);
        mma_m16n8k16_bf16_acc(c[in][0], c[in][1], c[in][2], c[in][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int gm0 = m0 + wm * 16 + gid;
  const int gm1 = gm0 + 8;
  const size_t z_off = static_cast<size_t>(kz) * M * N;
#pragma unroll
  for (int in = 0; in < 4; ++in) {
    const int gn0 = n0 + wn * 32 + in * 8 + t4 * 2;
    auto write_elem = [&](int gm, int gcol, float val) {
      if (gm < M && gcol < N) {
        const size_t oidx = static_cast<size_t>(gm) * N + gcol;
        if constexpr (SplitK) {
          splitk_buf[z_off + oidx] = val;
        } else if constexpr (F32Out) {
          static_cast<float*>(out)[oidx] = val;
        } else {
          auto* ob = static_cast<__nv_bfloat16*>(out);
          const float fin = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[oidx]), val) : val;
          ob[oidx] = __float2bfloat16_rn(fin);
        }
      }
    };
    write_elem(gm0, gn0, c[in][0]);
    write_elem(gm0, gn0 + 1, c[in][1]);
    write_elem(gm1, gn0, c[in][2]);
    write_elem(gm1, gn0 + 1, c[in][3]);
  }
}

template <bool F32Out>
__global__ void fp8_splitk_reduce_kernel(
    const float* __restrict__ splitk_buf,
    int32_t split_k,
    int64_t total,
    float beta,
    void* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int32_t z = 0; z < split_k; ++z) {
    sum += splitk_buf[static_cast<size_t>(z) * static_cast<size_t>(total) + static_cast<size_t>(idx)];
  }
  if constexpr (F32Out) {
    static_cast<float*>(out)[idx] = sum;
  } else {
    auto* ob = static_cast<__nv_bfloat16*>(out);
    const float fin = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[idx]), sum) : sum;
    ob[idx] = __float2bfloat16_rn(fin);
  }
}

/* SM120 2-Stage cp.async.cg + BF16 Tensor Core Group-32 FP8 W8A16 Small-M (M=1..8) Linear.
 * Exact E4M3 -> BF16 conversion + post-group FP32 scaling -> 100% 0-ULP M=1..8 invariant,
 * coalesced SMEM epilogue, and peak GDDR7 bandwidth on large-N projections (e.g. lm_head N=248320). */
template <bool F32Out>
__launch_bounds__(128, 4)
__global__ void fp8_g32_tc_cpasync_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __half* __restrict__ b_sf_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    float beta,
    void* __restrict__ out) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 32;
  if (n0 >= N || M <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp & 1;   /* 0..1 -> 16 rows/warp */
  const int wk = warp >> 1;  /* 0..1 -> 2 groups of 32 K/warp */
  const int gid = lane >> 2; /* 0..7 */
  const int t4 = lane & 3;   /* 0..3 */
  const int32_t NG = K >> 5;
  const int32_t num_tiles = K >> 7; /* K / 128 */
  constexpr float kInv256 = 1.0f / 256.0f;

  __shared__ alignas(16) uint8_t Bs[2][32][128];
  __shared__ alignas(16) __nv_bfloat16 As[2][8][136];
  __shared__ alignas(8) __half SFs[2][32][4];
  __shared__ float red[8][33];

  const int w_r = tid >> 3;         /* 0..15 */
  const int w_c16 = (tid & 7) << 4; /* 0,16,...,112 bytes */
  const int a_r = tid >> 4;         /* 0..7 */
  const int a_c8 = (tid & 15) << 3; /* 0,8,...,120 bf16 */
  const bool w_ok0 = (n0 + w_r) < N;
  const bool w_ok1 = (n0 + w_r + 16) < N;
  const bool a_ok = (a_r < M);
  const bool sf_ok = (tid < 32) && ((n0 + tid) < N);

  const uint8_t* w_ptr0 = w_ok0 ? (b_fp8 + static_cast<size_t>(n0 + w_r) * K + w_c16) : nullptr;
  const uint8_t* w_ptr1 = w_ok1 ? (b_fp8 + static_cast<size_t>(n0 + w_r + 16) * K + w_c16) : nullptr;
  const __nv_bfloat16* a_ptr = a_ok ? (a + static_cast<size_t>(a_r) * K + a_c8) : nullptr;
  const __half* sf_ptr = sf_ok ? (b_sf_f16 + static_cast<size_t>(n0 + tid) * NG) : nullptr;

  auto issue_stage = [&](int s, int32_t tile) {
    const int32_t k0 = tile << 7;
    if (w_ok0) {
      q4_cp_async_cg_16(&Bs[s][w_r][w_c16], w_ptr0 + k0);
    } else {
      *reinterpret_cast<uint4*>(&Bs[s][w_r][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (w_ok1) {
      q4_cp_async_cg_16(&Bs[s][w_r + 16][w_c16], w_ptr1 + k0);
    } else {
      *reinterpret_cast<uint4*>(&Bs[s][w_r + 16][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_ok) {
      q4_cp_async_cg_16(&As[s][a_r][a_c8], a_ptr + k0);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
      if (sf_ok) {
        *reinterpret_cast<uint2*>(&SFs[s][tid][0]) =
            __ldg(reinterpret_cast<const uint2*>(sf_ptr + (tile << 2)));
      } else {
        *reinterpret_cast<uint2*>(&SFs[s][tid][0]) = make_uint2(0u, 0u);
      }
    }
  };

  auto fp8x2_to_bf16x2 = [](uint16_t raw2) -> uint32_t {
    const float2 f = unpack_fp8x2_e4m3_f32(raw2);
    return pack_float2_bf16x2_u32(f.x, f.y);
  };

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int row_lo = wn * 16 + gid;
  const int row_hi = row_lo + 8;

  issue_stage(0, 0);
  q4_cp_async_commit();

  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if (tile + 1 < num_tiles) {
      issue_stage(nxt, tile + 1);
      q4_cp_async_commit();
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int dg = 0; dg < 2; ++dg) {
      const int g = wk * 2 + dg;
      const int kg = g << 5;
      const float sc_lo = __half2float(SFs[cur][row_lo][g]) * kInv256;
      const float sc_hi = __half2float(SFs[cur][row_hi][g]) * kInv256;
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kk = kg + (sub << 4);
        const uint16_t w0_lo = *reinterpret_cast<const uint16_t*>(&Bs[cur][row_lo][kk + t4 * 2]);
        const uint16_t w1_lo = *reinterpret_cast<const uint16_t*>(&Bs[cur][row_hi][kk + t4 * 2]);
        const uint16_t w0_hi = *reinterpret_cast<const uint16_t*>(&Bs[cur][row_lo][kk + t4 * 2 + 8]);
        const uint16_t w1_hi = *reinterpret_cast<const uint16_t*>(&Bs[cur][row_hi][kk + t4 * 2 + 8]);
        const uint32_t a0 = fp8x2_to_bf16x2(w0_lo);
        const uint32_t a1 = fp8x2_to_bf16x2(w1_lo);
        const uint32_t a2 = fp8x2_to_bf16x2(w0_hi);
        const uint32_t a3 = fp8x2_to_bf16x2(w1_hi);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&As[cur][gid][kk + t4 * 2 + 8]);
        mma_m16n8k16_bf16_acc(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
      }

      acc0 = fmaf(p0, sc_lo, acc0);
      acc1 = fmaf(p1, sc_lo, acc1);
      acc2 = fmaf(p2, sc_hi, acc2);
      acc3 = fmaf(p3, sc_hi, acc3);
    }

    if (tile + 1 < num_tiles) {
      __syncthreads();
    }
  }

  const int tok0 = t4 * 2;
  const int tok1 = tok0 + 1;
  if (wk == 1) {
    red[tok0][row_lo] = acc0;
    red[tok1][row_lo] = acc1;
    red[tok0][row_hi] = acc2;
    red[tok1][row_hi] = acc3;
  }
  __syncthreads();
  if (wk == 0) {
    red[tok0][row_lo] += acc0;
    red[tok1][row_lo] += acc1;
    red[tok0][row_hi] += acc2;
    red[tok1][row_hi] += acc3;
  }
  __syncthreads();

  const int32_t gn = n0 + lane;
  if (gn < N) {
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int tok = warp + rep * 4;
      if (tok < M) {
        const float v = red[tok][lane];
        const size_t oidx = static_cast<size_t>(tok) * N + gn;
        if constexpr (F32Out) {
          static_cast<float*>(out)[oidx] = v;
        } else {
          auto* ob = static_cast<__nv_bfloat16*>(out);
          const float fin = (beta != 0.0f) ? fmaf(beta, __bfloat162float(ob[oidx]), v) : v;
          ob[oidx] = __float2bfloat16_rn(fin);
        }
      }
    }
  }
}

template <bool F32Out>
cudaError_t launch_fp8_g32_linear(cudaStream_t stream,
                                  const __nv_bfloat16* a,
                                  const uint8_t* b_fp8,
                                  const __half* b_sf,
                                  int32_t m,
                                  int32_t n,
                                  int32_t k,
                                  float beta,
                                  void* out) {
  if (m > 8) {
    const uint32_t gx = static_cast<uint32_t>((n + 63) / 64);
    const uint32_t gy = static_cast<uint32_t>((m + 31) / 32);
    const uint32_t base_ctas = gx * gy;
    int32_t split_k = 1;
    if (base_ctas < 160 && k >= 1024) {
      int32_t want = static_cast<int32_t>((256u + base_ctas - 1u) / base_ctas);
      int32_t max_k = std::min<int32_t>(16, k / 512);
      split_k = std::max<int32_t>(1, std::min<int32_t>(want, max_k));
    }
    if (split_k > 1) {
      float* d_sk = nullptr;
      const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
      if (qwen4_scratch().ensure_fp8_splitk_scratch(static_cast<size_t>(split_k) * total, &d_sk)) {
        dim3 grid(gx, gy, static_cast<uint32_t>(split_k));
        fp8_g32_linear_prefill_tc_kernel<F32Out, true><<<grid, 128, 0, stream>>>(
            a, b_fp8, b_sf, m, n, k, split_k, beta, out, d_sk);
        fp8_splitk_reduce_kernel<F32Out><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, stream>>>(
            d_sk, split_k, static_cast<int64_t>(total), beta, out);
        return cudaGetLastError();
      }
    }
    dim3 grid(gx, gy, 1);
    fp8_g32_linear_prefill_tc_kernel<F32Out, false><<<grid, 128, 0, stream>>>(
        a, b_fp8, b_sf, m, n, k, 1, beta, out, nullptr);
    return cudaGetLastError();
  }
  if (n >= 4096 && k >= 128 && (k & 127) == 0) {
    const uint32_t gx = static_cast<uint32_t>((n + 31) / 32);
    fp8_g32_tc_cpasync_kernel<F32Out><<<dim3(gx, 1), 128, 0, stream>>>(a, b_fp8, b_sf, m, n, k, beta, out);
    return cudaGetLastError();
  }
  if (m < 1 || m > 8) return cudaErrorInvalidValue;
  if (n <= 512 && k >= 1024) {
    dim3 grid(static_cast<uint32_t>(n), 1);
    dispatch_tm_1_8(m, [&]<int TM>() {
      fp8_g32_linear_small_n_splitk_tm_kernel<TM, F32Out><<<grid, 256, 0, stream>>>(a, b_fp8, b_sf, m, n, k, beta, out);
    });
    return cudaGetLastError();
  }
  dim3 grid(static_cast<uint32_t>((n + 7) / 8), 1);
  dispatch_tm_1_8(m, [&]<int TM>() {
    fp8_g32_linear_tm_kernel<TM, F32Out><<<grid, 128, 0, stream>>>(a, b_fp8, b_sf, m, n, k, beta, out);
  });
  return cudaGetLastError();
}

/* ============================================================================
 * 7. SM120 0-ULP Linear-Scale NVFP4 W4A16 Linear (BF16 & FP32 Out, T=1..8!)
 * ============================================================================ */

template <int TM, bool F32Out, bool kSmallNSplitK>
__launch_bounds__(128, (kSmallNSplitK ? 4 : (TM <= 7 ? 6 : 4)))
__global__ void nvfp4_linear_tm_impl_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_w,
    const uint8_t* __restrict__ b_sf,
    float scale2,
    int32_t M,
    int32_t N,
    int32_t K,
    void* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = kSmallNSplitK ? static_cast<int32_t>(blockIdx.x)
                                  : (static_cast<int32_t>(blockIdx.x) * 4 + warp);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * TM;
  if (n >= N || m0 >= M) return;

  const int32_t m_end = min(TM, M - m0);
  const int32_t K16 = K >> 4;
  const int32_t a_stride_u4 = K >> 3;
  const uint4* a_base = reinterpret_cast<const uint4*>(a + static_cast<size_t>(m0) * K);
  const uint2* w_blk = reinterpret_cast<const uint2*>(b_w + static_cast<size_t>(n) * (K >> 1));
  const uint8_t* sf_row = b_sf + static_cast<size_t>(n) * K16;

  float acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

  const int32_t blk_start = kSmallNSplitK ? (warp * 32 + lane) : lane;
  const int32_t blk_step = kSmallNSplitK ? 128 : 32;
  for (int32_t blk = blk_start; blk < K16; blk += blk_step) {
    float2 wl[4], wh[4];
    unpack_fp4x16_f32(__ldg(w_blk + blk), wl, wh);
    const float sc = decode_e4m3_dev(__ldg(sf_row + blk)) * scale2;
    const int32_t k_u4 = blk << 1;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < m_end) {
        const uint4* ar4 = a_base + static_cast<size_t>(m) * a_stride_u4;
        acc[m] = fmaf(dot_bf16x16_f32x16(__ldg(ar4 + k_u4), __ldg(ar4 + k_u4 + 1), wl, wh), sc, acc[m]);
      }
    }
  }

  auto store_out = [&](int m, float v) {
    const size_t oidx = static_cast<size_t>(m0 + m) * N + n;
    if constexpr (F32Out) static_cast<float*>(out)[oidx] = v;
    else static_cast<__nv_bfloat16*>(out)[oidx] = __float2bfloat16_rn(v);
  };

  if constexpr (kSmallNSplitK) {
    __shared__ float smem[TM][4];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float wv = warp_reduce_sum(acc[m]);
      if (lane == 0) smem[m][warp] = wv;
    }
    __syncthreads();
    if (static_cast<int32_t>(threadIdx.x) < m_end) {
      const int m = static_cast<int>(threadIdx.x);
      store_out(m, (smem[m][0] + smem[m][1]) + (smem[m][2] + smem[m][3]));
    }
  } else {
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_end) store_out(m, v);
    }
  }
}

/* Branchless 0-ULP exact E2M1 nibble -> BF16 (low 16 bits) + packed pair -> uint32_t bf16x2. */
__device__ __forceinline__ uint32_t e2m1_nib_to_bf16_u32(uint32_t nib) {
  const uint32_t mag = nib & 7u;
  const uint32_t sign = (nib & 8u) << 12;
  const uint32_t body = (mag <= 1u) ? (mag * 0x3F00u) : (0x3F00u + (mag << 6));
  return sign | body;
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_fast(uint32_t byte) {
  return e2m1_nib_to_bf16_u32(byte & 0xFu) | (e2m1_nib_to_bf16_u32((byte >> 4) & 0xFu) << 16);
}

/* SM120 2-Stage cp.async.cg + BF16 Tensor Core Linear-Scale NVFP4 W4A16 GEMM (TM=16, TN=64, TK=128).
 * 4 warps each own 16 N-rows across ALL 16 M-tokens (2x m16n8k16 MMAs reusing dequantized weights a0..a3,
 * 2x less A/L2 traffic via TN=64, broadcast uint2 SMEM weight loads, bitwise E2M1->BF16, 0 SMEM epilogue, 0 spills!). */
template <bool F32Out>
__launch_bounds__(128, 4)
__global__ void nvfp4_tc_cpasync_m16_n64_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_w,
    const uint8_t* __restrict__ b_sf,
    float scale2,
    int32_t M,
    int32_t N,
    int32_t K,
    void* __restrict__ out) {
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  if (n0 >= N || m0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2; /* 0..7 */
  const int t4 = lane & 3;   /* 0..3 */
  const int32_t K16 = K >> 4;
  const int32_t K2 = K >> 1;
  const int32_t num_tiles = K >> 7; /* K / 128 */

  __shared__ alignas(16) uint8_t Bs[2][64][64];
  __shared__ alignas(16) __nv_bfloat16 As[2][16][136];
  __shared__ alignas(8) uint8_t SFs[2][64][8];

  const int w_r0 = tid >> 2;        /* 0..31 */
  const int w_r1 = w_r0 + 32;       /* 32..63 */
  const int w_c16 = (tid & 3) << 4; /* 0, 16, 32, 48 bytes */
  const int a_r0 = tid >> 4;        /* 0..7 */
  const int a_r1 = a_r0 + 8;        /* 8..15 */
  const int a_c8 = (tid & 15) << 3; /* 0, 8, ..., 120 bf16 */
  const bool w_ok0 = (n0 + w_r0) < N;
  const bool w_ok1 = (n0 + w_r1) < N;
  const bool a_ok0 = (m0 + a_r0) < M;
  const bool a_ok1 = (m0 + a_r1) < M;
  const bool sf_ok = (tid < 64) && ((n0 + tid) < N);

  const uint8_t* w_ptr0 = w_ok0 ? (b_w + static_cast<size_t>(n0 + w_r0) * K2 + w_c16) : nullptr;
  const uint8_t* w_ptr1 = w_ok1 ? (b_w + static_cast<size_t>(n0 + w_r1) * K2 + w_c16) : nullptr;
  const __nv_bfloat16* a_ptr0 = a_ok0 ? (a + static_cast<size_t>(m0 + a_r0) * K + a_c8) : nullptr;
  const __nv_bfloat16* a_ptr1 = a_ok1 ? (a + static_cast<size_t>(m0 + a_r1) * K + a_c8) : nullptr;
  const uint8_t* sf_ptr = sf_ok ? (b_sf + static_cast<size_t>(n0 + tid) * K16) : nullptr;

  auto issue_stage = [&](int s, int32_t tile) {
    const int32_t w_off = tile << 6;
    if (w_ok0) {
      q4_cp_async_cg_16(&Bs[s][w_r0][w_c16], w_ptr0 + w_off);
    } else {
      *reinterpret_cast<uint4*>(&Bs[s][w_r0][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (w_ok1) {
      q4_cp_async_cg_16(&Bs[s][w_r1][w_c16], w_ptr1 + w_off);
    } else {
      *reinterpret_cast<uint4*>(&Bs[s][w_r1][w_c16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    const int32_t k0 = tile << 7;
    if (a_ok0) {
      q4_cp_async_cg_16(&As[s][a_r0][a_c8], a_ptr0 + k0);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r0][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (a_ok1) {
      q4_cp_async_cg_16(&As[s][a_r1][a_c8], a_ptr1 + k0);
    } else {
      *reinterpret_cast<uint4*>(&As[s][a_r1][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64) {
      if (sf_ok) {
        *reinterpret_cast<uint2*>(&SFs[s][tid][0]) =
            __ldg(reinterpret_cast<const uint2*>(sf_ptr + (tile << 3)));
      } else {
        *reinterpret_cast<uint2*>(&SFs[s][tid][0]) = make_uint2(0u, 0u);
      }
    }
  };

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
  const int row_lo = warp * 16 + gid;
  const int row_hi = row_lo + 8;
  const int shift8 = t4 << 3;
  const bool has_m8 = (m0 + 8) < M;

  issue_stage(0, 0);
  q4_cp_async_commit();

  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if (tile + 1 < num_tiles) {
      issue_stage(nxt, tile + 1);
      q4_cp_async_commit();
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncthreads();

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

    if (tile + 1 < num_tiles) {
      __syncthreads();
    }
  }

  auto store_out = [&](int32_t tok, int32_t gn, float v) {
    if (tok < M && gn < N) {
      const size_t oidx = static_cast<size_t>(tok) * N + gn;
      if constexpr (F32Out) static_cast<float*>(out)[oidx] = v;
      else static_cast<__nv_bfloat16*>(out)[oidx] = __float2bfloat16_rn(v);
    }
  };
  const int32_t gn_lo = n0 + row_lo;
  const int32_t gn_hi = n0 + row_hi;
  const int32_t tok0 = m0 + t4 * 2;
  const int32_t tok1 = tok0 + 1;
  store_out(tok0, gn_lo, acc00 * scale2);
  store_out(tok1, gn_lo, acc01 * scale2);
  store_out(tok0, gn_hi, acc02 * scale2);
  store_out(tok1, gn_hi, acc03 * scale2);
  if (has_m8) {
    store_out(tok0 + 8, gn_lo, acc10 * scale2);
    store_out(tok1 + 8, gn_lo, acc11 * scale2);
    store_out(tok0 + 8, gn_hi, acc12 * scale2);
    store_out(tok1 + 8, gn_hi, acc13 * scale2);
  }
}

template <bool F32Out>
cudaError_t launch_nvfp4_linear(cudaStream_t stream,
                                const __nv_bfloat16* a,
                                const uint8_t* b_w,
                                const uint8_t* b_sf,
                                float scale2,
                                int32_t m,
                                int32_t n,
                                int32_t k,
                                void* out) {
  if (m <= 0) return cudaErrorInvalidValue;
  const bool tc_aligned = (k >= 128 && (k & 127) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b_w)) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(b_sf) & 7u) == 0u);
  /* Use 2-stage cp.async BF16 Tensor Core for M > 8 (all shapes) AND for large dense projections
   * (N>=4096, K>=4096, e.g. Muse Glimmer 30B) at M=1..8 so K=0 and K=15 share the exact 0-ULP MMA tree! */
  if (tc_aligned && (m > 8 || (n >= 4096 && k >= 4096))) {
    dim3 grid(static_cast<uint32_t>((n + 63) / 64), static_cast<uint32_t>((m + 15) / 16));
    nvfp4_tc_cpasync_m16_n64_kernel<F32Out><<<grid, 128, 0, stream>>>(a, b_w, b_sf, scale2, m, n, k, out);
    return cudaGetLastError();
  }
  const bool small_n = (n <= 512 && k >= 1024);
  const uint32_t gx = small_n ? static_cast<uint32_t>(n) : static_cast<uint32_t>((n + 3) / 4);
  dim3 grid(gx, (m <= 8) ? 1u : static_cast<uint32_t>((m + 7) / 8));
  dispatch_tm_1_8((m <= 8) ? m : 8, [&]<int TM>() {
    if (small_n) nvfp4_linear_tm_impl_kernel<TM, F32Out, true><<<grid, 128, 0, stream>>>(a, b_w, b_sf, scale2, m, n, k, out);
    else nvfp4_linear_tm_impl_kernel<TM, F32Out, false><<<grid, 128, 0, stream>>>(a, b_w, b_sf, scale2, m, n, k, out);
  });
  return cudaGetLastError();
}

/* ============================================================================
 * 8. SM120 NVFP4 & FP8 Top-K MoE (Full + Split Hit-First/Miss-Second, 0-ULP!)
 * ============================================================================ */

template <bool IsG32F16>
__device__ __forceinline__ float load_fp8_moe_scale(
    const void* __restrict__ sf_ptr, int32_t row, int32_t k_elem, int32_t K, int32_t bm, int32_t bk) {
  if constexpr (IsG32F16) {
    const __half h = __ldg(static_cast<const __half*>(sf_ptr) + static_cast<size_t>(row) * (K >> 5) + (k_elem >> 5));
    return __half2float(h) * (1.0f / 256.0f);
  } else {
    const int32_t scols = (bk == 128) ? ((K + 127) >> 7) : ((K + bk - 1) / bk);
    const int32_t sr = (bm == 128) ? (row >> 7) : (row / bm);
    const int32_t sc = (bk == 128) ? (k_elem >> 7) : (k_elem / bk);
    return __ldg(static_cast<const float*>(sf_ptr) + static_cast<size_t>(sr) * scols + sc);
  }
}

/* Unified 128-bit uint4 Gate+Up+SwiGLU (kFmt: 0=NVFP4 (D%32==0), 1=FP8-Blk, 2=FP8-G32). */
template <int kFmt>
__launch_bounds__(128)
__global__ void moe_gate_up_swiglu_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    int32_t bm,
    int32_t bk,
    __nv_bfloat16* __restrict__ mid) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t k_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  if (n >= I || k_idx >= top_k || t >= T) return;

  const int32_t eid = topk_ids[t * top_k + k_idx];
  if (eid < 0) return;

  const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * D);
  float ga = 0.0f, ua = 0.0f;
  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nv_experts[eid];
    const int32_t D32 = D >> 5;
    const uint4* gw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.gate_w) + static_cast<size_t>(n) * (D >> 1));
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.gate_sf) + static_cast<size_t>(n) * (D >> 4));
    const uint4* uw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.up_w) + static_cast<size_t>(n) * (D >> 1));
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.up_sf) + static_cast<size_t>(n) * (D >> 4));
    for (int32_t b2 = lane; b2 < D32; b2 += 32) {
      const uint4 g_u4 = __ldg(gw4 + b2), u_u4 = __ldg(uw4 + b2);
      const float2 gsf = unpack_fp8x2_e4m3_f32(__ldg(gs2 + b2));
      const float2 usf = unpack_fp8x2_e4m3_f32(__ldg(us2 + b2));
      const int32_t k4 = b2 << 2;
      const uint4 a0 = __ldg(xr4 + k4), a1 = __ldg(xr4 + k4 + 1);
      const uint4 a2 = __ldg(xr4 + k4 + 2), a3 = __ldg(xr4 + k4 + 3);
      ga = fmaf(dot_bf16x16_fp4x16(a0, a1, make_uint2(g_u4.x, g_u4.y)), gsf.x * ep.gate_scale2, ga);
      ga = fmaf(dot_bf16x16_fp4x16(a2, a3, make_uint2(g_u4.z, g_u4.w)), gsf.y * ep.gate_scale2, ga);
      ua = fmaf(dot_bf16x16_fp4x16(a0, a1, make_uint2(u_u4.x, u_u4.y)), usf.x * ep.up_scale2, ua);
      ua = fmaf(dot_bf16x16_fp4x16(a2, a3, make_uint2(u_u4.z, u_u4.w)), usf.y * ep.up_scale2, ua);
    }
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    const int32_t D16 = D >> 4;
    const uint4* gw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.gate_w) + static_cast<size_t>(n) * D);
    const uint4* uw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.up_w) + static_cast<size_t>(n) * D);
    for (int32_t blk16 = lane; blk16 < D16; blk16 += 32) {
      const uint4 gq = __ldg(gw4 + blk16), uq = __ldg(uw4 + blk16);
      const int32_t k_elem = blk16 << 4;
      const float gsc = load_fp8_moe_scale<kFmt == 2>(ep.gate_sf, n, k_elem, D, bm, bk);
      const float usc = load_fp8_moe_scale<kFmt == 2>(ep.up_sf, n, k_elem, D, bm, bk);
      const uint4 a_lo = __ldg(xr4 + (blk16 << 1)), a_hi = __ldg(xr4 + (blk16 << 1) + 1);
      float2 wl[4], wh[4];
      unpack_fp8x8_f32(make_uint2(gq.x, gq.y), wl);
      unpack_fp8x8_f32(make_uint2(gq.z, gq.w), wh);
      ga = fmaf(dot_bf16x16_f32x16(a_lo, a_hi, wl, wh), gsc, ga);
      unpack_fp8x8_f32(make_uint2(uq.x, uq.y), wl);
      unpack_fp8x8_f32(make_uint2(uq.z, uq.w), wh);
      ua = fmaf(dot_bf16x16_f32x16(a_lo, a_hi, wl, wh), usc, ua);
    }
  }
  const float gv = warp_reduce_sum(ga);
  const float uv = warp_reduce_sum(ua);
  if (lane == 0) {
    mid[(static_cast<size_t>(t) * top_k + k_idx) * I + n] = __float2bfloat16_rn(siluf_dev(gv) * uv);
  }
}

__global__ void nvfp4_moe_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    __nv_bfloat16* __restrict__ mid) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t k_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  if (n >= I || k_idx >= top_k || t >= T) return;
  const int32_t eid = topk_ids[t * top_k + k_idx];
  if (eid < 0) return;

  const LoomNvfp4ExpertPtrs ep = experts[eid];
  const int32_t D16 = D >> 4;
  const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * D);
  const uint2* gw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(ep.gate_w) + static_cast<size_t>(n) * (D >> 1));
  const uint8_t* gs = static_cast<const uint8_t*>(ep.gate_sf) + static_cast<size_t>(n) * D16;
  const uint2* uw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(ep.up_w) + static_cast<size_t>(n) * (D >> 1));
  const uint8_t* us = static_cast<const uint8_t*>(ep.up_sf) + static_cast<size_t>(n) * D16;

  float ga = 0.0f, ua = 0.0f;
  for (int32_t blk = lane; blk < D16; blk += 32) {
    const uint4 a_lo = __ldg(xr4 + (blk << 1)), a_hi = __ldg(xr4 + (blk << 1) + 1);
    ga = fmaf(dot_bf16x16_fp4x16(a_lo, a_hi, __ldg(gw + blk)), decode_e4m3_dev(__ldg(gs + blk)) * ep.gate_scale2, ga);
    ua = fmaf(dot_bf16x16_fp4x16(a_lo, a_hi, __ldg(uw + blk)), decode_e4m3_dev(__ldg(us + blk)) * ep.up_scale2, ua);
  }
  const float gv = warp_reduce_sum(ga), uv = warp_reduce_sum(ua);
  if (lane == 0) mid[(static_cast<size_t>(t) * top_k + k_idx) * I + n] = __float2bfloat16_rn(siluf_dev(gv) * uv);
}

/* Unified Half-Warp (16 threads/row, 8 rows/CTA) 128-bit uint4 Down-Proj (kFmt: 0=NVFP4, 1=FP8-Blk, 2=FP8-G32). */
template <int kFmt>
__launch_bounds__(128)
__global__ void moe_down_park_u4_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    int32_t bm,
    int32_t bk,
    int32_t zero_missing,
    float* __restrict__ partial_out) {
  const int hw = threadIdx.x >> 4;
  const int hlane = threadIdx.x & 15;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + hw;
  const int32_t k_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  if (n >= D || k_idx >= top_k || t >= T) return;

  const int32_t eid = topk_ids[t * top_k + k_idx];
  const size_t p_idx = (static_cast<size_t>(t) * top_k + k_idx) * D + n;
  if (eid < 0) { if (zero_missing && hlane == 0) partial_out[p_idx] = 0.0f; return; }
  const float wt = topk_wts[t * top_k + k_idx];
  if (wt == 0.0f) { if (hlane == 0) partial_out[p_idx] = 0.0f; return; }

  const uint4* mr4 = reinterpret_cast<const uint4*>(mid + (static_cast<size_t>(t) * top_k + k_idx) * I);
  float acc = 0.0f;
  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nv_experts[eid];
    const int32_t I32 = I >> 5;
    const uint4* dw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(n) * (I >> 1));
    const uint16_t* ds2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.down_sf) + static_cast<size_t>(n) * (I >> 4));
    for (int32_t b2 = hlane; b2 < I32; b2 += 16) {
      const uint4 d_u4 = __ldg(dw4 + b2);
      const float2 dsf = unpack_fp8x2_e4m3_f32(__ldg(ds2 + b2));
      const int32_t k4 = b2 << 2;
      acc = fmaf(dot_bf16x16_fp4x16(__ldg(mr4 + k4), __ldg(mr4 + k4 + 1), make_uint2(d_u4.x, d_u4.y)), dsf.x * ep.down_scale2, acc);
      acc = fmaf(dot_bf16x16_fp4x16(__ldg(mr4 + k4 + 2), __ldg(mr4 + k4 + 3), make_uint2(d_u4.z, d_u4.w)), dsf.y * ep.down_scale2, acc);
    }
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    const int32_t I16 = I >> 4;
    const uint4* dw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(n) * I);
    for (int32_t blk16 = hlane; blk16 < I16; blk16 += 16) {
      const uint4 dq = __ldg(dw4 + blk16);
      const float sc = load_fp8_moe_scale<kFmt == 2>(ep.down_sf, n, blk16 << 4, I, bm, bk);
      float2 wl[4], wh[4];
      unpack_fp8x8_f32(make_uint2(dq.x, dq.y), wl);
      unpack_fp8x8_f32(make_uint2(dq.z, dq.w), wh);
      acc = fmaf(dot_bf16x16_f32x16(__ldg(mr4 + (blk16 << 1)), __ldg(mr4 + (blk16 << 1) + 1), wl, wh), sc, acc);
    }
  }
  const unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(hmask, acc, off, 16);
  if (hlane == 0) partial_out[p_idx] = acc * wt;
}

__global__ void nvfp4_moe_down_park_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    int32_t zero_missing,
    float* __restrict__ partial_out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t k_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  if (n >= D || k_idx >= top_k || t >= T) return;

  const int32_t eid = topk_ids[t * top_k + k_idx];
  const size_t p_idx = (static_cast<size_t>(t) * top_k + k_idx) * D + n;
  if (eid < 0) {
    if (zero_missing && lane == 0) partial_out[p_idx] = 0.0f;
    return;
  }

  const float wt = topk_wts[t * top_k + k_idx];
  if (wt == 0.0f) {
    if (lane == 0) partial_out[p_idx] = 0.0f;
    return;
  }

  const LoomNvfp4ExpertPtrs ep = experts[eid];
  const int32_t I16 = I >> 4;
  const uint4* mr4 = reinterpret_cast<const uint4*>(
      mid + (static_cast<size_t>(t) * top_k + k_idx) * I);
  const uint2* dw = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(n) * (I >> 1));
  const uint8_t* ds = static_cast<const uint8_t*>(ep.down_sf) + static_cast<size_t>(n) * I16;

  float acc = 0.0f;
  for (int32_t blk = lane; blk < I16; blk += 32) {
    const float sc = decode_e4m3_dev(__ldg(ds + blk)) * ep.down_scale2;
    acc = fmaf(dot_bf16x16_fp4x16(__ldg(mr4 + (blk << 1)), __ldg(mr4 + (blk << 1) + 1), __ldg(dw + blk)), sc, acc);
  }
  const float dv = warp_reduce_sum(acc);
  if (lane == 0) {
    partial_out[p_idx] = dv * wt;
  }
}

/* Unified MoE partial reduction (vec4 float4->uint2 fast path + scalar fallback, optional masked topk_ids). */
template <bool kMasked, bool kVec4>
__launch_bounds__(256)
__global__ void moe_reduce_impl_kernel(
    const float* __restrict__ partial_out,
    const int32_t* __restrict__ topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t D_or_D4,
    __nv_bfloat16* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * D_or_D4;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / D_or_D4);
  const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(t) * D_or_D4);
  const int32_t* tids = kMasked ? (topk_ids + static_cast<size_t>(t) * top_k) : nullptr;
  if constexpr (kVec4) {
    const float4* p4 = reinterpret_cast<const float4*>(partial_out);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      if (!kMasked || tids[k] >= 0) {
        const float4 v = __ldg(p4 + (static_cast<size_t>(t) * top_k + k) * D_or_D4 + d);
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
      }
    }
    uint2 o;
    o.x = pack_float2_bf16x2_u32(s0, s1);
    o.y = pack_float2_bf16x2_u32(s2, s3);
    reinterpret_cast<uint2*>(out)[idx] = o;
  } else {
    float sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      if (!kMasked || tids[k] >= 0) {
        sum += partial_out[(static_cast<size_t>(t) * top_k + k) * D_or_D4 + d];
      }
    }
    out[idx] = __float2bfloat16_rn(sum);
  }
}

void launch_moe_reduce(cudaStream_t cu_stream,
                       const float* d_partial,
                       const int32_t* ids_sub,
                       int32_t tc,
                       int32_t top_k,
                       int32_t hidden_dim,
                       __nv_bfloat16* out_sub,
                       bool masked) {
  if ((hidden_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(out_sub) & 7u) == 0u) {
    const int32_t d4 = hidden_dim >> 2;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(tc) * d4 + 255) / 256);
    if (masked) {
      moe_reduce_impl_kernel<true, true><<<blocks, 256, 0, cu_stream>>>(d_partial, ids_sub, tc, top_k, d4, out_sub);
    } else {
      moe_reduce_impl_kernel<false, true><<<blocks, 256, 0, cu_stream>>>(d_partial, nullptr, tc, top_k, d4, out_sub);
    }
  } else {
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(tc) * hidden_dim + 255) / 256);
    if (masked) {
      moe_reduce_impl_kernel<true, false><<<blocks, 256, 0, cu_stream>>>(d_partial, ids_sub, tc, top_k, hidden_dim, out_sub);
    } else {
      moe_reduce_impl_kernel<false, false><<<blocks, 256, 0, cu_stream>>>(d_partial, nullptr, tc, top_k, hidden_dim, out_sub);
    }
  }
}

/* ============================================================================
 * 8a. 0-ULP Unique-Expert Batched MoE for Small-Batch Decode & SpecVerify (T=1..8)
 *   - 100% CUDA-Graph safe (static grid.y = T * top_k, idle CTAs exit in 1 cycle!)
 *   - Parallel 2-warp ballot dedup + prefix scan (~3 us vs 13 us serial thread-0!)
 *   - Native SM120a W4A4-NVFP4 (mma.mxf4nvf4.m16n8k64 + alternating 2-stage cp.async.cg,
 *     0 spills, ~1,358 GB/s GU + ~1,380 GB/s Down -> 46.7 us/L at T=8, 13.1 us/L at T=1!)
 *   - Identical SK=1 K-order for T=1..8 & full/split -> 100.000% 0-ULP BIT-EXACT!
 * ============================================================================ */

/* Shared 64-thread unique expert dedup + exclusive prefix scan from s_eid[0..63] (zero-spill, 0-ULP!). */
__device__ __forceinline__ void q4_unique_dedup_from_smem(
    const int32_t s_eid[64], int32_t total, int32_t top_k,
    int32_t* __restrict__ d_num_unique, int32_t* __restrict__ d_u_eids,
    int32_t* __restrict__ d_u_cnt, int32_t* __restrict__ d_u_off,
    uint32_t* __restrict__ d_u_pairs) {
  __shared__ int32_t s_first_to_u[64];
  __shared__ int32_t s_u_cnt[64];
  __shared__ int32_t s_u_off[64];
  __shared__ int32_t s_w0_nu;
  __shared__ int32_t s_w0_tot;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t my_eid = (tid < 64) ? s_eid[tid] : -1;
  const bool valid = (tid < 64) && (my_eid >= 0);
  int32_t first_idx = tid, rank_in_exp = 0, exp_cnt = 0;
  if (valid) {
    for (int32_t j = 0; j < total; ++j) {
      if (s_eid[j] == my_eid) {
        if (j < first_idx) first_idx = j;
        if (j < tid) ++rank_in_exp;
        ++exp_cnt;
      }
    }
  }
  const bool is_first = valid && (first_idx == tid);
  const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_first);
  const int32_t wcnt = __popc(wmask);
  const int32_t u_local = __popc(wmask & ((1u << lane) - 1u));
  if (tid == 0) s_w0_nu = wcnt;
  __syncthreads();
  const int32_t nu_w0 = s_w0_nu;
  if (tid == 32) *d_num_unique = nu_w0 + wcnt;
  const int32_t my_u = (warp == 0) ? u_local : (nu_w0 + u_local);
  if (is_first) {
    s_first_to_u[tid] = my_u;
    s_u_cnt[my_u] = exp_cnt;
    d_u_eids[my_u] = my_eid;
    d_u_cnt[my_u] = exp_cnt;
  }
  __syncthreads();
  const int32_t nu = *d_num_unique;
  const int32_t cnt_v = (tid < nu) ? s_u_cnt[tid] : 0;
  int32_t scan = cnt_v;
  if (warp < 2) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
      if (lane >= off) scan += prev;
    }
    if (tid == 31) s_w0_tot = scan;
  }
  __syncthreads();
  if (tid < nu) {
    const int32_t excl = (scan - cnt_v) + ((warp == 1) ? s_w0_tot : 0);
    s_u_off[tid] = excl;
    d_u_off[tid] = excl;
  }
  __syncthreads();
  if (valid) {
    const int32_t pos = s_u_off[s_first_to_u[first_idx]] + rank_in_exp;
    const uint32_t t = static_cast<uint32_t>(tid / top_k);
    const uint32_t k = static_cast<uint32_t>(tid - static_cast<int32_t>(t) * top_k);
    d_u_pairs[pos] = (t << 8) | (k & 0xFFu);
  }
}

/* Shared per-token BF16 -> NVFP4 (e2m1 + ue4m3 block-16) activation quantizer (16 threads/block). */
__device__ __forceinline__ void q4_quant_pack_nvfp4_block16(
    const __nv_bfloat16* __restrict__ x, int32_t T, int32_t D, float input_scale,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
  const int32_t d_blks = D >> 4;
  const int32_t hw = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t hlane = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t blk_global = static_cast<int32_t>(blockIdx.x) * 16 + hw;
  if (blk_global >= T * d_blks) return;
  const int32_t t = blk_global / d_blks;
  const int32_t b = blk_global - t * d_blks;
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in);
  const float v = __bfloat162float(__ldg(x + static_cast<size_t>(t) * D + static_cast<size_t>(b) * 16 + hlane));
  float am = fabsf(v);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off, 16));
  const uint8_t sfu = encode_ue4m3_rn_dev(am * inv_6_in);
  const float sff = decode_ue4m3_dev(sfu) * safe_in;
  const uint32_t nib = static_cast<uint32_t>(encode_e2m1_rn_dev(v * ((sff > 0.0f) ? (1.0f / sff) : 0.0f)));
  const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, nib, 1, 16);
  if ((hlane & 1) == 0) {
    out_fp4[static_cast<size_t>(t) * (D >> 1) + static_cast<size_t>(b) * 8 + (hlane >> 1)] =
        static_cast<uint8_t>((nib & 0xFu) | ((mate & 0xFu) << 4));
  }
  if (hlane == 0) out_sf[static_cast<size_t>(t) * d_blks + b] = sfu;
}

__launch_bounds__(64)
__global__ void moe_unique_group_sort_small_kernel(
    const int32_t* __restrict__ topk_ids, int32_t T, int32_t top_k, int32_t E,
    int32_t* __restrict__ d_num_unique, int32_t* __restrict__ d_u_eids,
    int32_t* __restrict__ d_u_cnt, int32_t* __restrict__ d_u_off, uint32_t* __restrict__ d_u_pairs) {
  __shared__ int32_t s_eid[64];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t total = T * top_k;
  int32_t my_eid = -1;
  if (tid < total) { const int32_t v = topk_ids[tid]; if (v >= 0 && v < E) my_eid = v; }
  s_eid[tid] = my_eid;
  __syncthreads();
  q4_unique_dedup_from_smem(s_eid, total, top_k, d_num_unique, d_u_eids, d_u_cnt, d_u_off, d_u_pairs);
}

__launch_bounds__(256)
__global__ void quant_pack_nvfp4_x_rows_kernel(
    const __nv_bfloat16* __restrict__ x, int32_t T, int32_t D, float input_scale,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
  q4_quant_pack_nvfp4_block16(x, T, D, input_scale, out_fp4, out_sf);
}

__launch_bounds__(256)
__global__ void quant_pack_nvfp4_and_unique_sort_kernel(
    const __nv_bfloat16* __restrict__ x, int32_t T, int32_t D, float input_scale,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf,
    const int32_t* __restrict__ topk_ids, int32_t top_k, int32_t E,
    int32_t* __restrict__ d_num_unique, int32_t* __restrict__ d_u_eids,
    int32_t* __restrict__ d_u_cnt, int32_t* __restrict__ d_u_off, uint32_t* __restrict__ d_u_pairs) {
  if (blockIdx.x + 1u == gridDim.x) {
    __shared__ int32_t s_eid[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t total = T * top_k;
    if (tid < 64) {
      int32_t my_eid = -1;
      if (tid < total) { const int32_t v = topk_ids[tid]; if (v >= 0 && v < E) my_eid = v; }
      s_eid[tid] = my_eid;
    }
    __syncthreads();
    q4_unique_dedup_from_smem(s_eid, total, top_k, d_num_unique, d_u_eids, d_u_cnt, d_u_off, d_u_pairs);
    return;
  }
  q4_quant_pack_nvfp4_block16(x, T, D, input_scale, out_fp4, out_sf);
}

__launch_bounds__(256)
__global__ void moe_router_softmax_topk_quant_unique_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ router_logits,
    int32_t T, int32_t D, float input_scale, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf,
    int32_t top_k, int32_t E, int32_t norm_prob, int32_t* __restrict__ out_ids, float* __restrict__ out_wts,
    int32_t* __restrict__ d_num_unique, int32_t* __restrict__ d_u_eids,
    int32_t* __restrict__ d_u_cnt, int32_t* __restrict__ d_u_off, uint32_t* __restrict__ d_u_pairs) {
  if (blockIdx.x + 1u == gridDim.x) {
    __shared__ int32_t s_eid[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (tid < 64) s_eid[tid] = -1;
    __syncthreads();
    if (warp < T) {
      q4_warp_router_softmax_topk<8>(
          router_logits + static_cast<size_t>(warp) * E, E, top_k, norm_prob, tid & 31,
          out_ids + static_cast<size_t>(warp) * top_k, out_wts + static_cast<size_t>(warp) * top_k,
          s_eid + warp * top_k);
    }
    __syncthreads();
    q4_unique_dedup_from_smem(s_eid, T * top_k, top_k, d_num_unique, d_u_eids, d_u_cnt, d_u_off, d_u_pairs);
    return;
  }
  q4_quant_pack_nvfp4_block16(x, T, D, input_scale, out_fp4, out_sf);
}

/* Wave 3 Zero-Spill SM120a Native W4A4-NVFP4 Alternating-Stage Gate+Up+SwiGLU->NVFP4 Pack (T=1..8, D%256==0, I%64==0):
 * Only 2 SMEM weight slots/warp (slot 0 = Gate, slot 1 = Up -> overlaps Up cp.async behind Gate MMA & next Gate behind Up!).
 * NW=2 (64 threads) for T=1 (9.58 us/L) and NW=4 (128 threads) for T=2..8 (31.28 us/L, 1,358 GB/s) — 0-ULP BIT-IDENTICAL! */
/* Wave 4 Zero-Spill SM120a Native W4A4-NVFP4 Split-K (kSplitK=1 or 4) Gate+Up+SwiGLU->NVFP4 Pack (T=1..8):
 * kSplitK=4 splits K across 4 warps/CTA for D>=1024; kSplitK=1 handles smaller D>=256 with 1 warp/CTA.
 * Deterministic tree reduction identical across ALL T=1..8 -> 100% 0-ULP T=1 == T=8 SPEC-EXACT! */
template <int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK == 1 ? 8 : 4))
__global__ void nvfp4_moe_w4a4_gu_splitk_kernel(
    const uint32_t* __restrict__ x_fp4,
    const uint32_t* __restrict__ x_sf,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs,
    int32_t top_k,
    int32_t D,
    int32_t I,
    uint8_t* __restrict__ mid_fp4,
    uint8_t* __restrict__ mid_sf) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= I) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = (kSplitK > 1) ? (tid >> 5) : 0;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;

  __shared__ int32_t s_t[8];
  __shared__ int32_t s_slot[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (tid < cnt) {
    const uint32_t pk = d_u_pairs[off + tid];
    const int32_t t = static_cast<int32_t>(pk >> 8);
    s_t[tid] = t;
    s_slot[tid] = t * top_k + static_cast<int32_t>(pk & 0xFFu);
  }
  if constexpr (kSplitK > 1) __syncthreads(); else __syncwarp();

  const LoomNvfp4ExpertPtrs ep = experts[d_u_eids[u]];
  const float x_scale = (ep.gate_input_scale > 0.0f) ? ep.gate_input_scale : 1.0f;
  const float gate_alpha = x_scale * ep.gate_scale2;
  const float up_alpha = x_scale * ep.up_scale2;
  const float din = (ep.down_input_scale > 0.0f) ? ep.down_input_scale : 1.0f;
  const float inv_6_din = 1.0f / (6.0f * din);

  const int32_t k_u4 = D >> 5;
  const int32_t k_u32 = D >> 3;
  const int32_t k_tiles = D >> 6;
  const int32_t n_iters = k_tiles >> 2;
  const int32_t it_per_w = (kSplitK > 1) ? ((n_iters + kSplitK - 1) / kSplitK) : n_iters;
  const int32_t it_beg = warp * it_per_w;
  const int32_t it_end = min(n_iters, it_beg + it_per_w);

  constexpr int kPadU32 = 36;
  __shared__ alignas(16) uint32_t s_w[kSplitK][2][16][kPadU32];

  const uint4* gw_u4 = reinterpret_cast<const uint4*>(ep.gate_w);
  const uint4* uw_u4 = reinterpret_cast<const uint4*>(ep.up_w);
  const uint32_t* gsf_u32 = reinterpret_cast<const uint32_t*>(ep.gate_sf);
  const uint32_t* usf_u32 = reinterpret_cast<const uint32_t*>(ep.up_sf);

  const int32_t sf_row = row_base + gid + ((t4 == 1) ? 8 : 0);
  const bool load_sfa = (t4 < 2) && (sf_row < I);
  const bool has_x = (gid < cnt);
  const int32_t tx = has_x ? s_t[gid] : 0;
  const uint32_t* xp = x_fp4 + static_cast<size_t>(tx) * k_u32;
  const uint32_t* xsfp = x_sf + static_cast<size_t>(tx) * k_tiles;

  auto issue_mat = [&](const uint4* base_w, int32_t it, int slot) {
    const int32_t u4i = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_sr;
      q4_cp_async_cg_16(&s_w[warp][slot][rr + load_sr][load_u4 * 4],
                        base_w + static_cast<size_t>(r) * k_u4 + u4i);
    }
    q4_cp_async_commit();
  };

  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
  float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

  if (it_beg < it_end) issue_mat(gw_u4, it_beg, 0);
  for (int32_t it = it_beg; it < it_end; ++it) {
    issue_mat(uw_u4, it, 1);
    q4_cp_async_wait<1>();
    __syncwarp();

    uint32_t bx0[4], bx1[4], sfb[4];
    const int32_t kt0 = it << 2;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      bx0[sub] = has_x ? __ldg(xp + kt * 8 + t4) : 0u;
      bx1[sub] = has_x ? __ldg(xp + kt * 8 + 4 + t4) : 0u;
      sfb[sub] = (has_x && t4 == 0) ? __ldg(xsfp + kt) : 0u;
      const uint32_t* sg0 = &s_w[warp][0][gid][sub * 8];
      const uint32_t* sg1 = &s_w[warp][0][gid + 8][sub * 8];
      const uint32_t sfag = load_sfa ? __ldg(gsf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
      q4_mma_nvfp4_m16n8k64(dg0, dg1, dg2, dg3,
                            sg0[t4], sg1[t4], sg0[4 + t4], sg1[4 + t4],
                            bx0[sub], bx1[sub], sfag, sfb[sub]);
    }
    __syncwarp();

    if (it + 1 < it_end) {
      issue_mat(gw_u4, it + 1, 0);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncwarp();

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      const uint32_t* su0 = &s_w[warp][1][gid][sub * 8];
      const uint32_t* su1 = &s_w[warp][1][gid + 8][sub * 8];
      const uint32_t sfau = load_sfa ? __ldg(usf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
      q4_mma_nvfp4_m16n8k64(du0, du1, du2, du3,
                            su0[t4], su1[t4], su0[4 + t4], su1[4 + t4],
                            bx0[sub], bx1[sub], sfau, sfb[sub]);
    }
    __syncwarp();
  }

  if constexpr (kSplitK > 1) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(s_w);
    float* my_r = red + warp * 256;
    const int i0 = gid * 8 + t4 * 2;
    const int i2 = (gid + 8) * 8 + t4 * 2;
    my_r[i0 + 0] = dg0; my_r[i0 + 1] = dg1; my_r[i2 + 0] = dg2; my_r[i2 + 1] = dg3;
    my_r[128 + i0 + 0] = du0; my_r[128 + i0 + 1] = du1; my_r[128 + i2 + 0] = du2; my_r[128 + i2 + 1] = du3;
    __syncthreads();
    if (warp != 0) return;
    auto sum_w = [&](int idx) -> float {
      if constexpr (kSplitK == 2) {
        return red[idx] + red[256 + idx];
      } else {
        return (red[idx] + red[256 + idx]) + (red[512 + idx] + red[768 + idx]);
      }
    };
    dg0 = sum_w(i0 + 0); dg1 = sum_w(i0 + 1); dg2 = sum_w(i2 + 0); dg3 = sum_w(i2 + 1);
    du0 = sum_w(128 + i0 + 0); du1 = sum_w(128 + i0 + 1); du2 = sum_w(128 + i2 + 0); du3 = sum_w(128 + i2 + 1);
  }

  const int32_t blk16 = row_base >> 4;
  const int32_t fp4_stride = I >> 1;
  const int32_t sf_stride = I >> 4;
  auto emit_tok = [&](int32_t tm, float glo, float ulo, float ghi, float uhi) {
    const float m0 = __bfloat162float(__float2bfloat16_rn(siluf_dev(glo * gate_alpha) * (ulo * up_alpha)));
    const float m2 = __bfloat162float(__float2bfloat16_rn(siluf_dev(ghi * gate_alpha) * (uhi * up_alpha)));
    float am = fmaxf(fabsf(m0), fabsf(m2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    const uint8_t sfu = encode_ue4m3_rn_dev(am * inv_6_din);
    const float sff = decode_ue4m3_dev(sfu) * din;
    const float inv_s = (sff > 0.0f) ? (1.0f / sff) : 0.0f;
    const uint32_t n0 = static_cast<uint32_t>(encode_e2m1_rn_dev(m0 * inv_s));
    const uint32_t n2 = static_cast<uint32_t>(encode_e2m1_rn_dev(m2 * inv_s));
    const uint32_t mt0 = __shfl_xor_sync(0xFFFFFFFFu, n0, 4);
    const uint32_t mt2 = __shfl_xor_sync(0xFFFFFFFFu, n2, 4);
    if (tm < cnt) {
      const size_t sl = static_cast<size_t>(s_slot[tm]);
      if ((gid & 1) == 0) {
        uint8_t* dst = mid_fp4 + sl * fp4_stride + (row_base >> 1);
        dst[gid >> 1] = static_cast<uint8_t>((n0 & 0xFu) | ((mt0 & 0xFu) << 4));
        dst[4 + (gid >> 1)] = static_cast<uint8_t>((n2 & 0xFu) | ((mt2 & 0xFu) << 4));
      }
      if (gid == 0) mid_sf[sl * sf_stride + blk16] = sfu;
    }
  };
  emit_tok(t4 * 2, dg0, du0, dg2, du2);
  emit_tok(t4 * 2 + 1, dg1, du1, dg3, du3);
}

/* Wave 3 Zero-Spill SM120a Native W4A4-NVFP4 2-Stage cp.async.cg Down-Proj (T=1..8, I%256==0, D%32==0):
 * 61 regs, 9.28 KiB SMEM, 0 spills -> 15.40 us/L (1,379 GB/s) at T=8 & 3.54 us/L (1,332 GB/s) at T=1! */
__launch_bounds__(64, 6)
__global__ void nvfp4_moe_w4a4_dn_kernel(
    const uint32_t* __restrict__ mid_fp4,
    const uint32_t* __restrict__ mid_sf,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs,
    const float* __restrict__ topk_wts,
    int32_t top_k,
    int32_t D,
    int32_t I,
    float* __restrict__ partial_out) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;

  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 2 + warp) * 16;
  if (row_base >= D) return;

  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (tid < cnt) {
    const uint32_t pk = d_u_pairs[off + tid];
    const int32_t sl = static_cast<int32_t>(pk >> 8) * top_k + static_cast<int32_t>(pk & 0xFFu);
    s_slot[tid] = sl;
    s_wt[tid] = topk_wts[sl];
  }
  __syncthreads();

  const LoomNvfp4ExpertPtrs ep = experts[d_u_eids[u]];
  const float din = (ep.down_input_scale > 0.0f) ? ep.down_input_scale : 1.0f;
  const float down_alpha = din * ep.down_scale2;

  const int32_t k_u4 = I >> 5;
  const int32_t k_u32 = I >> 3;
  const int32_t k_tiles = I >> 6;
  const int32_t n_iters = k_tiles >> 2;

  constexpr int kPadU32 = 36;
  __shared__ alignas(16) uint32_t s_w[2][2][16][kPadU32];

  const uint4* dw_u4 = reinterpret_cast<const uint4*>(ep.down_w);
  const uint32_t* dsf_u32 = reinterpret_cast<const uint32_t*>(ep.down_sf);
  const int32_t sf_row = row_base + gid + ((t4 == 1) ? 8 : 0);
  const bool load_sfa = (t4 < 2) && (sf_row < D);
  const bool has_x = (gid < cnt);
  const int32_t slx = has_x ? s_slot[gid] : 0;
  const uint32_t* xp = mid_fp4 + static_cast<size_t>(slx) * k_u32;
  const uint32_t* xsfp = mid_sf + static_cast<size_t>(slx) * k_tiles;

  auto issue_stage = [&](int32_t it, int st) {
    const int32_t u4i = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_sr;
      q4_cp_async_cg_16(&s_w[warp][st][rr + load_sr][load_u4 * 4],
                        dw_u4 + static_cast<size_t>(r) * k_u4 + u4i);
    }
    q4_cp_async_commit();
  };

  if (n_iters > 0) issue_stage(0, 0);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  for (int32_t it = 0; it < n_iters; ++it) {
    const int cur = it & 1;
    if (it + 1 < n_iters) {
      issue_stage(it + 1, cur ^ 1);
      q4_cp_async_wait<1>();
    } else {
      q4_cp_async_wait<0>();
    }
    __syncwarp();

    const int32_t kt0 = it << 2;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int32_t kt = kt0 + sub;
      const uint32_t bx0 = has_x ? __ldg(xp + kt * 8 + t4) : 0u;
      const uint32_t bx1 = has_x ? __ldg(xp + kt * 8 + 4 + t4) : 0u;
      const uint32_t sfb = (has_x && t4 == 0) ? __ldg(xsfp + kt) : 0u;
      const uint32_t* sd0 = &s_w[warp][cur][gid][sub * 8];
      const uint32_t* sd1 = &s_w[warp][cur][gid + 8][sub * 8];
      const uint32_t sfad = load_sfa ? __ldg(dsf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
      q4_mma_nvfp4_m16n8k64(d0, d1, d2, d3,
                            sd0[t4], sd1[t4], sd0[4 + t4], sd1[4 + t4],
                            bx0, bx1, sfad, sfb);
    }
    __syncwarp();
  }

  const int32_t tm0 = t4 * 2, tm1 = tm0 + 1;
  const int32_t r0 = row_base + gid, r1 = r0 + 8;
  if (tm0 < cnt) {
    const float sc = down_alpha * s_wt[tm0];
    const size_t base = static_cast<size_t>(s_slot[tm0]) * D;
    partial_out[base + r0] = d0 * sc;
    partial_out[base + r1] = d2 * sc;
  }
  if (tm1 < cnt) {
    const float sc = down_alpha * s_wt[tm1];
    const size_t base = static_cast<size_t>(s_slot[tm1]) * D;
    partial_out[base + r0] = d1 * sc;
    partial_out[base + r1] = d3 * sc;
  }
}

template <int kFmt, int kMaxM>
__device__ __forceinline__ void moe_unique_gu_body(
    const __nv_bfloat16* __restrict__ x,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    int32_t eid, int32_t n, int32_t D, int32_t I, int32_t bm, int32_t bk,
    int32_t top_k, int32_t cnt, const int32_t* s_t, const int32_t* s_k, int lane,
    __nv_bfloat16* __restrict__ mid) {
  float ga[kMaxM], ua[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nv_experts[eid];
    const int32_t D32 = D >> 5;
    const uint4* gw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.gate_w) + static_cast<size_t>(n) * (D >> 1));
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.gate_sf) + static_cast<size_t>(n) * (D >> 4));
    const uint4* uw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.up_w) + static_cast<size_t>(n) * (D >> 1));
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.up_sf) + static_cast<size_t>(n) * (D >> 4));
    for (int32_t b2 = lane; b2 < D32; b2 += 32) {
      const uint4 g_u4 = __ldg(gw4 + b2), u_u4 = __ldg(uw4 + b2);
      const float2 gsf = unpack_fp8x2_e4m3_f32(__ldg(gs2 + b2));
      const float2 usf = unpack_fp8x2_e4m3_f32(__ldg(us2 + b2));
      const float gs0 = gsf.x * ep.gate_scale2, gs1 = gsf.y * ep.gate_scale2;
      const float us0 = usf.x * ep.up_scale2, us1 = usf.y * ep.up_scale2;
      const int32_t k4 = b2 << 2;
      float2 lo0[4], hi0[4], lo1[4], hi1[4];
      unpack_fp4x16_f32(make_uint2(g_u4.x, g_u4.y), lo0, hi0);
      unpack_fp4x16_f32(make_uint2(g_u4.z, g_u4.w), lo1, hi1);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_t[m]) * D);
          ga[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + k4), __ldg(xr4 + k4 + 1), lo0, hi0), gs0, ga[m]);
          ga[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + k4 + 2), __ldg(xr4 + k4 + 3), lo1, hi1), gs1, ga[m]);
        }
      }
      unpack_fp4x16_f32(make_uint2(u_u4.x, u_u4.y), lo0, hi0);
      unpack_fp4x16_f32(make_uint2(u_u4.z, u_u4.w), lo1, hi1);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_t[m]) * D);
          ua[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + k4), __ldg(xr4 + k4 + 1), lo0, hi0), us0, ua[m]);
          ua[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + k4 + 2), __ldg(xr4 + k4 + 3), lo1, hi1), us1, ua[m]);
        }
      }
    }
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    const int32_t D16 = D >> 4;
    const uint4* gw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.gate_w) + static_cast<size_t>(n) * D);
    const uint4* uw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.up_w) + static_cast<size_t>(n) * D);
    for (int32_t blk16 = lane; blk16 < D16; blk16 += 32) {
      const uint4 gq = __ldg(gw4 + blk16), uq = __ldg(uw4 + blk16);
      const int32_t k_elem = blk16 << 4;
      const float gsc = load_fp8_moe_scale<kFmt == 2>(ep.gate_sf, n, k_elem, D, bm, bk);
      const float usc = load_fp8_moe_scale<kFmt == 2>(ep.up_sf, n, k_elem, D, bm, bk);
      float2 wl[4], wh[4];
      unpack_fp8x8_f32(make_uint2(gq.x, gq.y), wl);
      unpack_fp8x8_f32(make_uint2(gq.z, gq.w), wh);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_t[m]) * D);
          ga[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + (blk16 << 1)), __ldg(xr4 + (blk16 << 1) + 1), wl, wh), gsc, ga[m]);
        }
      }
      unpack_fp8x8_f32(make_uint2(uq.x, uq.y), wl);
      unpack_fp8x8_f32(make_uint2(uq.z, uq.w), wh);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_t[m]) * D);
          ua[m] = fmaf(dot_bf16x16_f32x16(__ldg(xr4 + (blk16 << 1)), __ldg(xr4 + (blk16 << 1) + 1), wl, wh), usc, ua[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kMaxM == 1 || m < cnt) {
      const float gv = warp_reduce_sum(ga[m]), uv = warp_reduce_sum(ua[m]);
      if (lane == 0) mid[(static_cast<size_t>(s_t[m]) * top_k + s_k[m]) * I + n] = __float2bfloat16_rn(siluf_dev(gv) * uv);
    }
  }
}

template <int kFmt>
__launch_bounds__(128)
__global__ void moe_unique_gate_up_swiglu_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ d_num_unique, const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt, const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs,
    int32_t top_k, int32_t D, int32_t I, int32_t bm, int32_t bk,
    __nv_bfloat16* __restrict__ mid) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;

  __shared__ int32_t s_t[8], s_k[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (static_cast<int32_t>(threadIdx.x) < cnt) {
    const uint32_t pk = d_u_pairs[off + threadIdx.x];
    s_t[threadIdx.x] = static_cast<int32_t>(pk >> 8);
    s_k[threadIdx.x] = static_cast<int32_t>(pk & 0xFFu);
  }
  __syncthreads();
  if (n >= I) return;

  const int32_t eid = d_u_eids[u];
  if (cnt == 1) moe_unique_gu_body<kFmt, 1>(x, nv_experts, fp8_experts, eid, n, D, I, bm, bk, top_k, 1, s_t, s_k, lane, mid);
  else if (cnt <= 4) moe_unique_gu_body<kFmt, 4>(x, nv_experts, fp8_experts, eid, n, D, I, bm, bk, top_k, cnt, s_t, s_k, lane, mid);
  else moe_unique_gu_body<kFmt, 8>(x, nv_experts, fp8_experts, eid, n, D, I, bm, bk, top_k, cnt, s_t, s_k, lane, mid);
}

template <int kFmt, int kMaxM>
__device__ __forceinline__ void moe_unique_down_body(
    const __nv_bfloat16* __restrict__ mid,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    int32_t eid, int32_t n, int32_t D, int32_t I, int32_t bm, int32_t bk,
    int32_t cnt, const int32_t* s_slot, const float* s_wt, int hlane, unsigned hmask,
    float* __restrict__ partial_out) {
  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nv_experts[eid];
    const int32_t I32 = I >> 5;
    const uint4* dw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(n) * (I >> 1));
    const uint16_t* ds2 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ep.down_sf) + static_cast<size_t>(n) * (I >> 4));
    for (int32_t b2 = hlane; b2 < I32; b2 += 16) {
      const uint4 d_u4 = __ldg(dw4 + b2);
      const float2 dsf = unpack_fp8x2_e4m3_f32(__ldg(ds2 + b2));
      const float ds0 = dsf.x * ep.down_scale2, ds1 = dsf.y * ep.down_scale2;
      const int32_t k4 = b2 << 2;
      float2 d_lo0[4], d_hi0[4], d_lo1[4], d_hi1[4];
      unpack_fp4x16_f32(make_uint2(d_u4.x, d_u4.y), d_lo0, d_hi0);
      unpack_fp4x16_f32(make_uint2(d_u4.z, d_u4.w), d_lo1, d_hi1);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* mr4 = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(s_slot[m]) * I);
          acc[m] = fmaf(dot_bf16x16_f32x16(__ldg(mr4 + k4), __ldg(mr4 + k4 + 1), d_lo0, d_hi0), ds0, acc[m]);
          acc[m] = fmaf(dot_bf16x16_f32x16(__ldg(mr4 + k4 + 2), __ldg(mr4 + k4 + 3), d_lo1, d_hi1), ds1, acc[m]);
        }
      }
    }
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    const int32_t I16 = I >> 4;
    const uint4* dw4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(n) * I);
    for (int32_t blk16 = hlane; blk16 < I16; blk16 += 16) {
      const uint4 dq = __ldg(dw4 + blk16);
      const float sc = load_fp8_moe_scale<kFmt == 2>(ep.down_sf, n, blk16 << 4, I, bm, bk);
      float2 wl[4], wh[4];
      unpack_fp8x8_f32(make_uint2(dq.x, dq.y), wl);
      unpack_fp8x8_f32(make_uint2(dq.z, dq.w), wh);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kMaxM == 1 || m < cnt) {
          const uint4* mr4 = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(s_slot[m]) * I);
          acc[m] = fmaf(dot_bf16x16_f32x16(__ldg(mr4 + (blk16 << 1)), __ldg(mr4 + (blk16 << 1) + 1), wl, wh), sc, acc[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kMaxM == 1 || m < cnt) {
      float v = acc[m];
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(hmask, v, off, 16);
      if (hlane == 0) partial_out[static_cast<size_t>(s_slot[m]) * D + n] = v * s_wt[m];
    }
  }
}

template <int kFmt>
__launch_bounds__(128)
__global__ void moe_unique_down_park_u4_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const LoomNvfp4ExpertPtrs* __restrict__ nv_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ d_num_unique, const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt, const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs, const float* __restrict__ topk_wts,
    int32_t top_k, int32_t D, int32_t I, int32_t bm, int32_t bk,
    float* __restrict__ partial_out) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int hw = threadIdx.x >> 4, hlane = threadIdx.x & 15;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + hw;

  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (static_cast<int32_t>(threadIdx.x) < cnt) {
    const uint32_t pk = d_u_pairs[off + threadIdx.x];
    const int32_t sl = static_cast<int32_t>(pk >> 8) * top_k + static_cast<int32_t>(pk & 0xFFu);
    s_slot[threadIdx.x] = sl;
    s_wt[threadIdx.x] = topk_wts[sl];
  }
  __syncthreads();
  if (n >= D) return;

  const int32_t eid = d_u_eids[u];
  const unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
  if (cnt == 1) moe_unique_down_body<kFmt, 1>(mid, nv_experts, fp8_experts, eid, n, D, I, bm, bk, 1, s_slot, s_wt, hlane, hmask, partial_out);
  else if (cnt <= 4) moe_unique_down_body<kFmt, 4>(mid, nv_experts, fp8_experts, eid, n, D, I, bm, bk, cnt, s_slot, s_wt, hlane, hmask, partial_out);
  else moe_unique_down_body<kFmt, 8>(mid, nv_experts, fp8_experts, eid, n, D, I, bm, bk, cnt, s_slot, s_wt, hlane, hmask, partial_out);
}

/* SM120 Native mxf4nvf4.m16n8k64 Grouped NVFP4 Prefill Gate+Up+SwiGLU->NVFP4 Pack (Pre-quantized x_fp4 + 2-stage alt cp.async!). */
__launch_bounds__(128, 4)
__global__ void q4_nvfp4_moe_gate_up_m16n8k64_kernel(
    const uint32_t* __restrict__ x_fp4,
    const uint32_t* __restrict__ x_sf,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_pairs,
    int32_t top_k,
    int32_t D,
    int32_t I,
    uint8_t* __restrict__ mid_fp4,
    uint8_t* __restrict__ mid_sf) {
  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t cnt = d_cnt[eid];
  if (cnt <= 0) return;

  const int32_t n_cta = static_cast<int32_t>(blockIdx.x) * 64;
  if (n_cta >= I) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;

  const int32_t row_base = n_cta + warp * 16;
  const LoomNvfp4ExpertPtrs ep = experts[eid];
  const int32_t off = d_off[eid];

  const float x_scale = (ep.gate_input_scale > 0.0f) ? ep.gate_input_scale : 1.0f;
  const float gate_alpha = x_scale * ep.gate_scale2;
  const float up_alpha = x_scale * ep.up_scale2;
  const float din = (ep.down_input_scale > 0.0f) ? ep.down_input_scale : 1.0f;
  const float inv_6_din = 1.0f / (6.0f * din);

  const int32_t k_u4 = D >> 5;
  const int32_t k_u32 = D >> 3;
  const int32_t k_tiles = D >> 6;
  const int32_t n_iters = k_tiles >> 2;

  constexpr int kPadU32 = 36;
  __shared__ alignas(16) uint32_t s_w[4][2][16][kPadU32];
  __shared__ int32_t s_t[8];
  __shared__ int32_t s_slot[8];

  const uint4* gw_u4 = reinterpret_cast<const uint4*>(ep.gate_w);
  const uint4* uw_u4 = reinterpret_cast<const uint4*>(ep.up_w);
  const uint32_t* gate_sf_u32 = reinterpret_cast<const uint32_t*>(ep.gate_sf);
  const uint32_t* up_sf_u32 = reinterpret_cast<const uint32_t*>(ep.up_sf);
  const int32_t sf_row = row_base + gid + ((t4 == 1) ? 8 : 0);
  const bool load_sfa = (t4 < 2) && (sf_row < I);

  auto issue_mat = [&](const uint4* base_w, int32_t it, int slot) {
    const int32_t u4i = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_sr;
      if (r < I && u4i < k_u4) {
        q4_cp_async_cg_16(&s_w[warp][slot][rr + load_sr][load_u4 * 4],
                          base_w + static_cast<size_t>(r) * k_u4 + u4i);
      }
    }
    q4_cp_async_commit();
  };

  for (int32_t p0 = 0; p0 < cnt; p0 += 8) {
    const int32_t mc = min(8, cnt - p0);
    if (tid < 8) {
      if (tid < mc) {
        const uint32_t pk = d_pairs[off + p0 + tid];
        const int32_t t = static_cast<int32_t>(pk >> 8);
        const int32_t k = static_cast<int32_t>(pk & 0xFFu);
        s_t[tid] = t;
        s_slot[tid] = t * top_k + k;
      } else {
        s_t[tid] = 0;
        s_slot[tid] = -1;
      }
    }
    __syncthreads();

    const bool has_x = (gid < mc);
    const int32_t tx = has_x ? s_t[gid] : 0;
    const uint32_t* xp = x_fp4 + static_cast<size_t>(tx) * k_u32;
    const uint32_t* xsfp = x_sf + static_cast<size_t>(tx) * k_tiles;

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

    if (n_iters > 0) issue_mat(gw_u4, 0, 0);
    for (int32_t it = 0; it < n_iters; ++it) {
      issue_mat(uw_u4, it, 1);
      q4_cp_async_wait<1>();
      __syncwarp();

      uint32_t bx0[4], bx1[4], sfbx[4];
      const int32_t kt0 = it << 2;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int32_t kt = kt0 + sub;
        bx0[sub] = has_x ? __ldg(xp + kt * 8 + t4) : 0u;
        bx1[sub] = has_x ? __ldg(xp + kt * 8 + 4 + t4) : 0u;
        sfbx[sub] = (has_x && t4 == 0) ? __ldg(xsfp + kt) : 0u;
        const uint32_t* sw0 = &s_w[warp][0][gid][sub * 8];
        const uint32_t* sw1 = &s_w[warp][0][gid + 8][sub * 8];
        const uint32_t sfa = load_sfa ? __ldg(gate_sf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
        q4_mma_nvfp4_m16n8k64(dg0, dg1, dg2, dg3,
                              sw0[t4], sw1[t4], sw0[4 + t4], sw1[4 + t4],
                              bx0[sub], bx1[sub], sfa, sfbx[sub]);
      }
      __syncwarp();

      if (it + 1 < n_iters) {
        issue_mat(gw_u4, it + 1, 0);
        q4_cp_async_wait<1>();
      } else {
        q4_cp_async_wait<0>();
      }
      __syncwarp();

#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int32_t kt = kt0 + sub;
        const uint32_t* sw0 = &s_w[warp][1][gid][sub * 8];
        const uint32_t* sw1 = &s_w[warp][1][gid + 8][sub * 8];
        const uint32_t sfa = load_sfa ? __ldg(up_sf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
        q4_mma_nvfp4_m16n8k64(du0, du1, du2, du3,
                              sw0[t4], sw1[t4], sw0[4 + t4], sw1[4 + t4],
                              bx0[sub], bx1[sub], sfa, sfbx[sub]);
      }
      __syncwarp();
    }

    const int32_t blk16 = row_base >> 4;
    const int32_t fp4_stride = I >> 1;
    const int32_t sf_stride = I >> 4;
    auto emit_tok = [&](int32_t tm, float glo, float ulo, float ghi, float uhi) {
      const float m0 = __bfloat162float(__float2bfloat16_rn(siluf_dev(glo * gate_alpha) * (ulo * up_alpha)));
      const float m2 = __bfloat162float(__float2bfloat16_rn(siluf_dev(ghi * gate_alpha) * (uhi * up_alpha)));
      float am = fmaxf(fabsf(m0), fabsf(m2));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
      const uint8_t sfu = encode_ue4m3_rn_dev(am * inv_6_din);
      const float sff = decode_ue4m3_dev(sfu) * din;
      const float inv_s = (sff > 0.0f) ? (1.0f / sff) : 0.0f;
      const uint32_t n0 = encode_e2m1_rn_dev(m0 * inv_s);
      const uint32_t n2 = encode_e2m1_rn_dev(m2 * inv_s);
      const uint32_t mt0 = __shfl_xor_sync(0xFFFFFFFFu, n0, 4);
      const uint32_t mt2 = __shfl_xor_sync(0xFFFFFFFFu, n2, 4);
      if (tm < mc) {
        const size_t sl = static_cast<size_t>(s_slot[tm]);
        if ((gid & 1) == 0) {
          uint8_t* dst = mid_fp4 + sl * fp4_stride + (row_base >> 1);
          dst[gid >> 1] = static_cast<uint8_t>((n0 & 0xFu) | ((mt0 & 0xFu) << 4));
          dst[4 + (gid >> 1)] = static_cast<uint8_t>((n2 & 0xFu) | ((mt2 & 0xFu) << 4));
        }
        if (gid == 0) mid_sf[sl * sf_stride + blk16] = sfu;
      }
    };
    emit_tok(t4 * 2, dg0, du0, dg2, du2);
    emit_tok(t4 * 2 + 1, dg1, du1, dg3, du3);
    __syncthreads();
  }
}

/* SM120 Native mxf4nvf4.m16n8k64 Grouped NVFP4 Prefill Down-Proj (LINEAR scales, ZERO barriers in K loop!). */
__launch_bounds__(128, 6)
__global__ void q4_nvfp4_moe_down_m16n8k64_kernel(
    const uint8_t* __restrict__ mid_fp4,
    const uint8_t* __restrict__ mid_sf,
    const LoomNvfp4ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_pairs,
    const float* __restrict__ topk_wts,
    int32_t top_k,
    int32_t D,
    int32_t I,
    float* __restrict__ partial_out) {
  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t cnt = d_cnt[eid];
  if (cnt <= 0) return;

  const int32_t n_cta = static_cast<int32_t>(blockIdx.x) * 64;
  if (n_cta >= D) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int load_sr = lane >> 3;
  const int load_u4 = lane & 7;

  const int32_t row_base = n_cta + warp * 16;
  const LoomNvfp4ExpertPtrs ep = experts[eid];
  const int32_t off = d_off[eid];
  const float din = (ep.down_input_scale > 0.0f) ? ep.down_input_scale : 1.0f;
  const float down_alpha = din * ep.down_scale2;

  const int32_t k_u4 = I >> 5;
  const int32_t k_u32 = I >> 3;
  const int32_t k_tiles = I >> 6;

  constexpr int32_t kWPadded = 144;
  __shared__ alignas(16) uint8_t s_w[4][2][16][kWPadded];
  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];

  const uint4* dw_u4 = reinterpret_cast<const uint4*>(ep.down_w);
  const uint32_t* down_sf_u32 = reinterpret_cast<const uint32_t*>(ep.down_sf);
  const int32_t sf_row = row_base + gid + ((t4 == 1) ? 8 : 0);
  const bool load_sfa = (t4 < 2) && (sf_row < D);
  const int32_t n_iters = k_tiles >> 2;

  auto issue_stage = [&](int32_t it, int st) {
    const int32_t u4i = it * 8 + load_u4;
#pragma unroll
    for (int rr = 0; rr < 16; rr += 4) {
      const int32_t r = row_base + rr + load_sr;
      if (r < D && u4i < k_u4) {
        q4_cp_async_cg_16(&s_w[warp][st][rr + load_sr][load_u4 * 16],
                          dw_u4 + static_cast<size_t>(r) * k_u4 + u4i);
      }
    }
    q4_cp_async_commit();
  };

  for (int32_t p0 = 0; p0 < cnt; p0 += 8) {
    const int32_t mc = min(8, cnt - p0);
    if (tid < 8) {
      if (tid < mc) {
        const uint32_t pk = d_pairs[off + p0 + tid];
        const int32_t sl = static_cast<int32_t>(pk >> 8) * top_k + static_cast<int32_t>(pk & 0xFFu);
        s_slot[tid] = sl;
        s_wt[tid] = topk_wts[sl];
      } else {
        s_slot[tid] = 0;
        s_wt[tid] = 0.0f;
      }
    }
    __syncthreads();

    const bool has_x = (gid < mc);
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(mid_fp4) + static_cast<size_t>(s_slot[has_x ? gid : 0]) * k_u32;
    const uint32_t* xsfp = reinterpret_cast<const uint32_t*>(mid_sf) + static_cast<size_t>(s_slot[has_x ? gid : 0]) * k_tiles;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (n_iters > 0) issue_stage(0, 0);
    for (int32_t it = 0; it < n_iters; ++it) {
      const int cur = it & 1;
      if (it + 1 < n_iters) {
        issue_stage(it + 1, cur ^ 1);
        q4_cp_async_wait<1>();
      } else {
        q4_cp_async_wait<0>();
      }
      __syncwarp();

      const int32_t kt0 = it << 2;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int32_t kt = kt0 + sub;
        const uint32_t* sw0 = reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid][sub * 32]);
        const uint32_t* sw1 = reinterpret_cast<const uint32_t*>(&s_w[warp][cur][gid + 8][sub * 32]);
        const uint32_t sfa = load_sfa ? __ldg(down_sf_u32 + static_cast<size_t>(sf_row) * k_tiles + kt) : 0u;
        const uint32_t b0 = has_x ? __ldg(xp + kt * 8 + t4) : 0u;
        const uint32_t b1 = has_x ? __ldg(xp + kt * 8 + 4 + t4) : 0u;
        const uint32_t sfb = (has_x && t4 == 0) ? __ldg(xsfp + kt) : 0u;
        q4_mma_nvfp4_m16n8k64(d0, d1, d2, d3,
                              sw0[t4], sw1[t4], sw0[4 + t4], sw1[4 + t4],
                              b0, b1, sfa, sfb);
      }
      __syncwarp();
    }

    const int32_t tm0 = t4 * 2, tm1 = tm0 + 1;
    const int32_t r0 = row_base + gid, r1 = r0 + 8;
    if (tm0 < mc) {
      const float sc = down_alpha * s_wt[tm0];
      const size_t base = static_cast<size_t>(s_slot[tm0]) * D;
      if (r0 < D) partial_out[base + r0] = d0 * sc;
      if (r1 < D) partial_out[base + r1] = d2 * sc;
    }
    if (tm1 < mc) {
      const float sc = down_alpha * s_wt[tm1];
      const size_t base = static_cast<size_t>(s_slot[tm1]) * D;
      if (r0 < D) partial_out[base + r0] = d1 * sc;
      if (r1 < D) partial_out[base + r1] = d3 * sc;
    }
    __syncthreads();
  }
}

/* 100% GPU-Resident Token-by-Expert Grouping for NVFP4 MoE Prefill (T >= 16, E <= 512):
 * Streams each active expert's weights ONCE across up to 4 (gate+up) / 8 (down) routed tokens! */
__launch_bounds__(256)
__global__ void nvfp4_moe_group_sort_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t E,
    int32_t* __restrict__ d_cnt,
    int32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_pairs) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  const int32_t total = T * top_k;
  for (int32_t i = tid; i < total; i += 256) {
    const int32_t eid = topk_ids[i];
    if (eid >= 0 && eid < E) atomicAdd(&s_cnt[eid], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int32_t e = 0; e < E; ++e) {
      const int32_t c = s_cnt[e];
      d_cnt[e] = c;
      d_off[e] = acc;
      s_cur[e] = acc;
      acc += c;
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < total; i += 256) {
    const int32_t eid = topk_ids[i];
    if (eid >= 0 && eid < E) {
      const int32_t pos = atomicAdd(&s_cur[eid], 1);
      const uint32_t t = static_cast<uint32_t>(i / top_k);
      const uint32_t k = static_cast<uint32_t>(i - static_cast<int32_t>(t) * top_k);
      d_pairs[pos] = (t << 8) | (k & 0xFFu);
    }
  }
}

__device__ __forceinline__ void pack_f2x8_bf16_scaled(
    const float2 wl[4], const float2 wh[4], float sc, uint4& o0, uint4& o1) {
  o0.x = pack_float2_bf16x2_u32(wl[0].x * sc, wl[0].y * sc);
  o0.y = pack_float2_bf16x2_u32(wl[1].x * sc, wl[1].y * sc);
  o0.z = pack_float2_bf16x2_u32(wl[2].x * sc, wl[2].y * sc);
  o0.w = pack_float2_bf16x2_u32(wl[3].x * sc, wl[3].y * sc);
  o1.x = pack_float2_bf16x2_u32(wh[0].x * sc, wh[0].y * sc);
  o1.y = pack_float2_bf16x2_u32(wh[1].x * sc, wh[1].y * sc);
  o1.z = pack_float2_bf16x2_u32(wh[2].x * sc, wh[2].y * sc);
  o1.w = pack_float2_bf16x2_u32(wh[3].x * sc, wh[3].y * sc);
}

template <int kFmt>
__device__ __forceinline__ void dequant_moe_w16_to_bf16(
    const uint8_t* w_row, const uint8_t* s_row, const void* sf_base,
    int32_t gn, int32_t blk16, int32_t K, int32_t bm, int32_t bk, float s2,
    uint4& o0, uint4& o1) {
  float2 wl[4], wh[4];
  float sc;
  if constexpr (kFmt == 0) {
    sc = decode_e4m3_dev(__ldg(s_row + blk16)) * s2;
    unpack_fp4x16_f32(__ldg(reinterpret_cast<const uint2*>(w_row) + blk16), wl, wh);
  } else {
    sc = load_fp8_moe_scale<kFmt == 2>(sf_base, gn, blk16 << 4, K, bm, bk);
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(w_row) + blk16);
    unpack_fp8x8_f32(make_uint2(q.x, q.y), wl);
    unpack_fp8x8_f32(make_uint2(q.z, q.w), wh);
  }
  pack_f2x8_bf16_scaled(wl, wh, sc, o0, o1);
}

/* Unified SM120 BF16 Tensor Core Grouped MoE Gate+Up+SwiGLU (kFmt: 0=NVFP4, 1=FP8-Blk, 2=FP8-G32).
 * ZERO transpose (mma.row.col reads row-major W[N,K]), ONLY 6.25 KiB SMEM -> 6 CTAs/SM! */
template <int kFmt>
__launch_bounds__(128, 6)
__global__ void moe_grouped_gate_up_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const LoomNvfp4ExpertPtrs* __restrict__ nvfp4_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ d_cnt, const int32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_pairs,
    int32_t top_k, int32_t D, int32_t I, int32_t bm, int32_t bk,
    __nv_bfloat16* __restrict__ mid) {
  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t cnt = d_cnt[eid], n0 = static_cast<int32_t>(blockIdx.x) * 32;
  if (cnt <= 0 || n0 >= I) return;

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  __shared__ __nv_bfloat16 Xs[16][40], Wg[32][40], Wu[32][40];
  __shared__ int32_t s_t[16], s_k[16];

  const int32_t off = d_off[eid];
  const bool is_up = (tid >= 64);
  const int t64 = tid & 63, wr = t64 >> 1, wb = t64 & 1;
  const int32_t gn = n0 + wr;
  const void* w_base = nullptr;
  const void* sf_base = nullptr;
  float s2_lane = 1.0f;
  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nvfp4_experts[eid];
    w_base = is_up ? ep.up_w : ep.gate_w; sf_base = is_up ? ep.up_sf : ep.gate_sf;
    s2_lane = is_up ? ep.up_scale2 : ep.gate_scale2;
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    w_base = is_up ? ep.up_w : ep.gate_w; sf_base = is_up ? ep.up_sf : ep.gate_sf;
  }
  const uint8_t* w_row = (gn < I) ? (static_cast<const uint8_t*>(w_base) + static_cast<size_t>(gn) * ((kFmt == 0) ? (D >> 1) : D)) : nullptr;
  const uint8_t* s_row = (kFmt == 0 && gn < I) ? (static_cast<const uint8_t*>(sf_base) + static_cast<size_t>(gn) * (D >> 4)) : nullptr;
  __nv_bfloat16 (*Wdst)[40] = is_up ? Wu : Wg;
  const int xr = tid >> 2, xc8 = tid & 3;

  for (int32_t p0 = 0; p0 < cnt; p0 += 16) {
    const int32_t mc = min(16, cnt - p0);
    if (tid < 16) {
      if (tid < mc) { const uint32_t pk = d_pairs[off + p0 + tid]; s_t[tid] = static_cast<int32_t>(pk >> 8); s_k[tid] = static_cast<int32_t>(pk & 0xFFu); }
      else { s_t[tid] = 0; s_k[tid] = 0; }
    }
    __syncthreads();
    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    for (int32_t k0 = 0; k0 < D; k0 += 32) {
      if (xr < 16) {
        reinterpret_cast<uint4*>(&Xs[xr][xc8 * 8])[0] = (xr < mc)
            ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(s_t[xr]) * D + k0) + xc8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = make_uint4(0u, 0u, 0u, 0u);
      if (w_row) dequant_moe_w16_to_bf16<kFmt>(w_row, s_row, sf_base, gn, (k0 >> 4) + wb, D, bm, bk, s2_lane, o0, o1);
      reinterpret_cast<uint4*>(&Wdst[wr][wb * 16])[0] = o0;
      reinterpret_cast<uint4*>(&Wdst[wr][wb * 16 + 8])[0] = o1;
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 32; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Xs[gid][kk + t4 * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Xs[gid + 8][kk + t4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Xs[gid][kk + t4 * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Xs[gid + 8][kk + t4 * 2 + 8]);
        const int nr = warp * 8 + gid;
        mma_m16n8k16_bf16_acc(cg0, cg1, cg2, cg3, a0, a1, a2, a3,
                              *reinterpret_cast<const uint32_t*>(&Wg[nr][kk + t4 * 2]),
                              *reinterpret_cast<const uint32_t*>(&Wg[nr][kk + t4 * 2 + 8]));
        mma_m16n8k16_bf16_acc(cu0, cu1, cu2, cu3, a0, a1, a2, a3,
                              *reinterpret_cast<const uint32_t*>(&Wu[nr][kk + t4 * 2]),
                              *reinterpret_cast<const uint32_t*>(&Wu[nr][kk + t4 * 2 + 8]));
      }
      __syncthreads();
    }

    const int nc = n0 + warp * 8 + t4 * 2;
    if (gid < mc) {
      const size_t row0 = (static_cast<size_t>(s_t[gid]) * top_k + s_k[gid]) * I;
      if (nc < I) mid[row0 + nc] = __float2bfloat16_rn(siluf_dev(cg0) * cu0);
      if (nc + 1 < I) mid[row0 + nc + 1] = __float2bfloat16_rn(siluf_dev(cg1) * cu1);
    }
    if (gid + 8 < mc) {
      const size_t row1 = (static_cast<size_t>(s_t[gid + 8]) * top_k + s_k[gid + 8]) * I;
      if (nc < I) mid[row1 + nc] = __float2bfloat16_rn(siluf_dev(cg2) * cu2);
      if (nc + 1 < I) mid[row1 + nc + 1] = __float2bfloat16_rn(siluf_dev(cg3) * cu3);
    }
    __syncthreads();
  }
}

/* Unified SM120 BF16 Tensor Core Grouped MoE Down-Proj (kFmt: 0=NVFP4, 1=FP8-Blk, 2=FP8-G32). */
template <int kFmt>
__launch_bounds__(128, 6)
__global__ void moe_grouped_down_tc_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const LoomNvfp4ExpertPtrs* __restrict__ nvfp4_experts,
    const LoomFp8ExpertPtrs* __restrict__ fp8_experts,
    const int32_t* __restrict__ d_cnt, const int32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_pairs, const float* __restrict__ topk_wts,
    int32_t top_k, int32_t D, int32_t I, int32_t bm, int32_t bk,
    float* __restrict__ partial_out) {
  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t cnt = d_cnt[eid], n0 = static_cast<int32_t>(blockIdx.x) * 64;
  if (cnt <= 0 || n0 >= D) return;

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  __shared__ __nv_bfloat16 Ms[16][40], Wd[64][40];
  __shared__ int32_t s_slot[16];
  __shared__ float s_wt[16];

  const int32_t off = d_off[eid], wr = tid >> 1, wb = tid & 1, gn = n0 + wr;
  const void* w_base = nullptr;
  const void* sf_base = nullptr;
  float s2 = 1.0f;
  if constexpr (kFmt == 0) {
    const LoomNvfp4ExpertPtrs ep = nvfp4_experts[eid];
    w_base = ep.down_w; sf_base = ep.down_sf; s2 = ep.down_scale2;
  } else {
    const LoomFp8ExpertPtrs ep = fp8_experts[eid];
    w_base = ep.down_w; sf_base = ep.down_sf;
  }
  const uint8_t* d_row = (gn < D) ? (static_cast<const uint8_t*>(w_base) + static_cast<size_t>(gn) * ((kFmt == 0) ? (I >> 1) : I)) : nullptr;
  const uint8_t* ds_row = (kFmt == 0 && gn < D) ? (static_cast<const uint8_t*>(sf_base) + static_cast<size_t>(gn) * (I >> 4)) : nullptr;
  const int mr = tid >> 2, mc8 = tid & 3;

  for (int32_t p0 = 0; p0 < cnt; p0 += 16) {
    const int32_t mc = min(16, cnt - p0);
    if (tid < 16) {
      if (tid < mc) {
        const uint32_t pk = d_pairs[off + p0 + tid];
        const int32_t sl = static_cast<int32_t>(pk >> 8) * top_k + static_cast<int32_t>(pk & 0xFFu);
        s_slot[tid] = sl; s_wt[tid] = topk_wts[sl];
      } else { s_slot[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int32_t k0 = 0; k0 < I; k0 += 32) {
      if (mr < 16) {
        reinterpret_cast<uint4*>(&Ms[mr][mc8 * 8])[0] = (mr < mc)
            ? __ldg(reinterpret_cast<const uint4*>(mid + static_cast<size_t>(s_slot[mr]) * I + k0) + mc8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = make_uint4(0u, 0u, 0u, 0u);
      if (d_row) dequant_moe_w16_to_bf16<kFmt>(d_row, ds_row, sf_base, gn, (k0 >> 4) + wb, I, bm, bk, s2, o0, o1);
      reinterpret_cast<uint4*>(&Wd[wr][wb * 16])[0] = o0;
      reinterpret_cast<uint4*>(&Wd[wr][wb * 16 + 8])[0] = o1;
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 32; kk += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ms[gid][kk + t4 * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ms[gid + 8][kk + t4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ms[gid][kk + t4 * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ms[gid + 8][kk + t4 * 2 + 8]);
        const int nr0 = warp * 16 + gid, nr1 = nr0 + 8;
        mma_m16n8k16_bf16_acc(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3,
                              *reinterpret_cast<const uint32_t*>(&Wd[nr0][kk + t4 * 2]),
                              *reinterpret_cast<const uint32_t*>(&Wd[nr0][kk + t4 * 2 + 8]));
        mma_m16n8k16_bf16_acc(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3,
                              *reinterpret_cast<const uint32_t*>(&Wd[nr1][kk + t4 * 2]),
                              *reinterpret_cast<const uint32_t*>(&Wd[nr1][kk + t4 * 2 + 8]));
      }
      __syncthreads();
    }

    const int nc0 = n0 + warp * 16 + t4 * 2, nc1 = nc0 + 8;
    auto store_row = [&](int r_off, float v0, float v1, float v2, float v3) {
      if (gid + r_off < mc) {
        const size_t row = static_cast<size_t>(s_slot[gid + r_off]) * D;
        const float w = s_wt[gid + r_off];
        if (nc0 < D) partial_out[row + nc0] = v0 * w;
        if (nc0 + 1 < D) partial_out[row + nc0 + 1] = v1 * w;
        if (nc1 < D) partial_out[row + nc1] = v2 * w;
        if (nc1 + 1 < D) partial_out[row + nc1 + 1] = v3 * w;
      }
    };
    store_row(0, c0[0], c0[1], c1[0], c1[1]);
    store_row(8, c0[2], c0[3], c1[2], c1[3]);
    __syncthreads();
  }
}

/* Stacked BF16 MoE (for optional BF16 MTP fallback). */
__global__ void bf16_moe_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_up,
    const int32_t* __restrict__ topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    __nv_bfloat16* __restrict__ mid) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t k_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  if (n >= I || k_idx >= top_k || t >= T) return;

  const int32_t eid = topk_ids[t * top_k + k_idx];
  const size_t mid_idx = (static_cast<size_t>(t) * top_k + k_idx) * I + n;
  if (eid < 0) {
    if (lane == 0) mid[mid_idx] = __float2bfloat16_rn(0.0f);
    return;
  }

  const size_t exp_stride = static_cast<size_t>(2 * I) * D;
  const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * D);
  const uint4* gr4 = reinterpret_cast<const uint4*>(gate_up + static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(n) * D);
  const uint4* ur4 = reinterpret_cast<const uint4*>(gate_up + static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(I + n) * D);
  const int32_t D8 = D >> 3;
  float ga = 0.0f, ua = 0.0f;
  for (int32_t j = lane; j < D8; j += 32) {
    const uint4 xv = xr4[j];
    ga += dot_bf16x8_bf16x8(xv, gr4[j]);
    ua += dot_bf16x8_bf16x8(xv, ur4[j]);
  }
  const float gv = warp_reduce_sum(ga);
  const float uv = warp_reduce_sum(ua);
  if (lane == 0) mid[mid_idx] = __float2bfloat16_rn(siluf_dev(gv) * uv);
}

__global__ void bf16_moe_down_accum_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const __nv_bfloat16* __restrict__ down,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t T,
    int32_t top_k,
    int32_t D,
    int32_t I,
    __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (n >= D || t >= T) return;

  const size_t exp_stride = static_cast<size_t>(D) * I;
  const int32_t I8 = I >> 3;
  float total = 0.0f;
  for (int32_t k_idx = 0; k_idx < top_k; ++k_idx) {
    const int32_t eid = topk_ids[t * top_k + k_idx];
    const float wt = topk_wts[t * top_k + k_idx];
    if (eid < 0 || wt == 0.0f) continue;
    const uint4* mr4 = reinterpret_cast<const uint4*>(mid + (static_cast<size_t>(t) * top_k + k_idx) * I);
    const uint4* dr4 = reinterpret_cast<const uint4*>(down + static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(n) * I);
    float acc = 0.0f;
    for (int32_t j = lane; j < I8; j += 32) {
      acc += dot_bf16x8_bf16x8(mr4[j], dr4[j]);
    }
    total = fmaf(warp_reduce_sum(acc), wt, total);
  }
  if (lane == 0) out[static_cast<size_t>(t) * D + n] = __float2bfloat16_rn(total);
}


__launch_bounds__(64)
__global__ void moe_count_expert_hits_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t count,
    int32_t num_experts,
    uint32_t* __restrict__ hits) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= count) return;
  const int32_t eid = topk_ids[i];
  if (eid >= 0 && eid < num_experts) {
    atomicAdd(&hits[eid], 1u);
  }
}

static inline void launch_nvfp4_w4a4_gu_dn(
    cudaStream_t cu_stream, const uint8_t* d_x_fp4, const uint8_t* d_x_sf,
    const LoomNvfp4ExpertPtrs* d_experts, const int32_t* d_u_num, const int32_t* d_u_eids,
    const int32_t* d_u_cnt, const int32_t* d_u_off, const uint32_t* d_u_pairs,
    const float* wts, uint32_t max_u, int32_t top_k, int32_t hidden_dim, int32_t inter_dim,
    uint8_t* d_mid_fp4, uint8_t* d_mid_sf, float* d_partial) {
  dim3 g_gu(static_cast<uint32_t>((inter_dim + 15) / 16), max_u);
  if ((hidden_dim >> 8) >= 4) {
    nvfp4_moe_w4a4_gu_splitk_kernel<4><<<g_gu, 128, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(d_x_fp4), reinterpret_cast<const uint32_t*>(d_x_sf),
        d_experts, d_u_num, d_u_eids, d_u_cnt, d_u_off, d_u_pairs, top_k, hidden_dim, inter_dim,
        d_mid_fp4, d_mid_sf);
  } else {
    nvfp4_moe_w4a4_gu_splitk_kernel<1><<<g_gu, 32, 0, cu_stream>>>(
        reinterpret_cast<const uint32_t*>(d_x_fp4), reinterpret_cast<const uint32_t*>(d_x_sf),
        d_experts, d_u_num, d_u_eids, d_u_cnt, d_u_off, d_u_pairs, top_k, hidden_dim, inter_dim,
        d_mid_fp4, d_mid_sf);
  }
  dim3 g_dn(static_cast<uint32_t>((hidden_dim + 31) / 32), max_u);
  nvfp4_moe_w4a4_dn_kernel<<<g_dn, 64, 0, cu_stream>>>(
      reinterpret_cast<const uint32_t*>(d_mid_fp4), reinterpret_cast<const uint32_t*>(d_mid_sf),
      d_experts, d_u_num, d_u_eids, d_u_cnt, d_u_off, d_u_pairs, wts, top_k, hidden_dim, inter_dim, d_partial);
}

struct MoeCommonScratch {
  __nv_bfloat16* d_mid = nullptr;
  float* d_partial = nullptr;
  int32_t *d_grp_cnt = nullptr, *d_grp_off = nullptr;
  uint32_t* d_grp_pairs = nullptr;
  int32_t *d_u_num = nullptr, *d_u_eids = nullptr, *d_u_cnt = nullptr, *d_u_off = nullptr;
  uint32_t* d_u_pairs = nullptr;
};

static inline bool qwen4_allow_moe_w4a4() {
  return loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kQwen4MoeW4A4);
}

static inline bool prepare_moe_common_scratch(
    Qwen4CudaScratch& sc, bool is_decode_small, int32_t chunk_t, int32_t top_k,
    int32_t hidden_dim, int32_t inter_dim, bool need_grp, bool need_unique, MoeCommonScratch& out) {
  const size_t mid_elems = static_cast<size_t>(chunk_t) * top_k * inter_dim;
  const size_t partial_elems = static_cast<size_t>(chunk_t) * top_k * hidden_dim;
  const bool ok = is_decode_small
      ? sc.ensure_decode_moe_scratch(mid_elems, partial_elems, &out.d_mid, &out.d_partial)
      : sc.ensure_moe_scratch(mid_elems, partial_elems, &out.d_mid, &out.d_partial);
  if (!ok) return false;
  if (need_grp) {
    const bool grp_ok = is_decode_small
        ? sc.ensure_decode_grp_moe_scratch(static_cast<size_t>(chunk_t) * top_k, &out.d_grp_cnt, &out.d_grp_off, &out.d_grp_pairs)
        : sc.ensure_grp_moe_scratch(static_cast<size_t>(chunk_t) * top_k, &out.d_grp_cnt, &out.d_grp_off, &out.d_grp_pairs);
    if (!grp_ok) return false;
  }
  if (need_unique && !sc.ensure_unique_moe_scratch(&out.d_u_num, &out.d_u_eids, &out.d_u_cnt, &out.d_u_off, &out.d_u_pairs)) {
    return false;
  }
  return true;
}

static inline void maybe_count_expert_hits(
    cudaStream_t cu_stream, const int32_t* topk_ids_dev, int32_t num_tokens, int32_t top_k,
    int32_t num_experts_total, uint32_t* expert_hits_dev) {
  if (expert_hits_dev) {
    const int32_t cnt = num_tokens * top_k;
    moe_count_expert_hits_kernel<<<static_cast<uint32_t>((cnt + 63) / 64), 64, 0, cu_stream>>>(
        topk_ids_dev, cnt, num_experts_total, expert_hits_dev);
  }
}

int32_t run_nvfp4_moe_dev_impl(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* d_experts,
                               int32_t num_experts_total, bool w4a4_uniform, float uniform_gate_in_scale,
                               const int32_t* topk_ids_dev, const float* topk_weights_dev,
                               int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim,
                               int32_t phase, uint32_t* expert_hits_dev, void* out_bf16) {
  if (!x_bf16 || !d_experts || !topk_ids_dev || !topk_weights_dev || !out_bf16 ||
      num_tokens <= 0 || num_experts_total <= 0 || top_k <= 0 || (hidden_dim & 15) != 0 || (inter_dim & 15) != 0 ||
      phase < 0 || phase > 2 || (phase != 0 && (num_tokens > 8 || top_k > 8))) return -1;

  auto cu_stream = static_cast<cudaStream_t>(stream);
  auto& sc = qwen4_scratch();
  maybe_count_expert_hits(cu_stream, topk_ids_dev, num_tokens, top_k, num_experts_total, expert_hits_dev);

  const bool can_sm120_w4a4 = (qwen4_allow_moe_w4a4() && w4a4_uniform && loom_cuda_has_sm120_mxfp8() != 0 &&
                               (hidden_dim & 255) == 0 && (inter_dim & 255) == 0);
  const bool use_grouped = (phase == 0 && num_tokens >= 16 && num_experts_total <= 512 &&
                            top_k <= 255 && (hidden_dim & 31) == 0 && (inter_dim & 31) == 0);
  const bool use_sm120_prefill_w4a4 = (can_sm120_w4a4 && use_grouped);
  const bool use_w4a4_small = (can_sm120_w4a4 && num_tokens <= 8 && top_k <= 8);
  const bool use_unique_small = (!use_w4a4_small && phase == 0 && num_tokens >= 2 && num_tokens <= 8 &&
                                 top_k <= 8 && num_experts_total <= 512 && (hidden_dim & 31) == 0 && (inter_dim & 31) == 0);
  const bool is_decode_small = (num_tokens <= 32 && top_k <= 8);
  const int32_t max_chunk = (phase == 0) ? (use_grouped ? 512 : 64) : num_tokens;
  const int32_t chunk_t = std::min(num_tokens, max_chunk);
  MoeCommonScratch ms{};
  if (!prepare_moe_common_scratch(sc, is_decode_small, chunk_t, top_k, hidden_dim, inter_dim,
                                  use_grouped, use_w4a4_small || use_unique_small, ms)) return -1;

  uint8_t *d_x_fp4 = nullptr, *d_x_sf = nullptr, *d_mid_fp4 = nullptr, *d_mid_sf = nullptr;
  const size_t x_fp4_b = static_cast<size_t>(chunk_t) * (hidden_dim >> 1);
  const size_t x_sf_b = static_cast<size_t>(chunk_t) * (hidden_dim >> 4);
  const size_t mid_fp4_b = static_cast<size_t>(chunk_t) * top_k * (inter_dim >> 1);
  const size_t mid_sf_b = static_cast<size_t>(chunk_t) * top_k * (inter_dim >> 4);
  if (use_w4a4_small || (use_sm120_prefill_w4a4 && is_decode_small)) {
    if (!sc.ensure_decode_nvfp4_scratch(x_fp4_b, x_sf_b, mid_fp4_b, mid_sf_b, &d_x_fp4, &d_x_sf, &d_mid_fp4, &d_mid_sf)) return -1;
  } else if (use_sm120_prefill_w4a4) {
    if (!sc.ensure_nvfp4_x_scratch(x_fp4_b, x_sf_b, &d_x_fp4, &d_x_sf) ||
        !sc.ensure_nvfp4_mid_scratch(mid_fp4_b, mid_sf_b, &d_mid_fp4, &d_mid_sf)) return -1;
  }

  for (int32_t t0 = 0; t0 < num_tokens; t0 += max_chunk) {
    const int32_t tc = std::min(max_chunk, num_tokens - t0);
    const auto* x_sub = static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(t0) * hidden_dim;
    const int32_t* ids_sub = topk_ids_dev + static_cast<size_t>(t0) * top_k;
    const float* wts_sub = topk_weights_dev + static_cast<size_t>(t0) * top_k;
    auto* out_sub = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<size_t>(t0) * hidden_dim;

    if (use_grouped && tc >= 16) {
      nvfp4_moe_group_sort_kernel<<<1, 256, 0, cu_stream>>>(
          ids_sub, tc, top_k, num_experts_total, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs);
      if (use_sm120_prefill_w4a4) {
        const int32_t x_blks = tc * (hidden_dim >> 4);
        quant_pack_nvfp4_x_rows_kernel<<<static_cast<uint32_t>((x_blks + 15) / 16), 256, 0, cu_stream>>>(
            x_sub, tc, hidden_dim, uniform_gate_in_scale, d_x_fp4, d_x_sf);
        q4_nvfp4_moe_gate_up_m16n8k64_kernel<<<dim3(static_cast<uint32_t>((inter_dim + 63) / 64), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            reinterpret_cast<const uint32_t*>(d_x_fp4), reinterpret_cast<const uint32_t*>(d_x_sf),
            d_experts, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, top_k, hidden_dim, inter_dim, d_mid_fp4, d_mid_sf);
        q4_nvfp4_moe_down_m16n8k64_kernel<<<dim3(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            d_mid_fp4, d_mid_sf, d_experts, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, wts_sub, top_k, hidden_dim, inter_dim, ms.d_partial);
      } else {
        moe_grouped_gate_up_tc_kernel<0><<<dim3(static_cast<uint32_t>((inter_dim + 31) / 32), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            x_sub, d_experts, nullptr, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, top_k, hidden_dim, inter_dim, 0, 0, ms.d_mid);
        moe_grouped_down_tc_kernel<0><<<dim3(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            ms.d_mid, d_experts, nullptr, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, wts_sub, top_k, hidden_dim, inter_dim, 0, 0, ms.d_partial);
      }
      launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/true);
      continue;
    }

    if (use_w4a4_small) {
      const uint32_t max_u = static_cast<uint32_t>(tc * top_k);
      const uint32_t q_blocks = static_cast<uint32_t>((tc * (hidden_dim >> 4) + 15) / 16) + 1u;
      quant_pack_nvfp4_and_unique_sort_kernel<<<q_blocks, 256, 0, cu_stream>>>(
          x_sub, tc, hidden_dim, uniform_gate_in_scale, d_x_fp4, d_x_sf,
          ids_sub, top_k, num_experts_total, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs);
      launch_nvfp4_w4a4_gu_dn(cu_stream, d_x_fp4, d_x_sf, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt,
                              ms.d_u_off, ms.d_u_pairs, wts_sub, max_u, top_k, hidden_dim, inter_dim,
                              d_mid_fp4, d_mid_sf, ms.d_partial);
      if (phase == 0 || phase == 2) launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, phase == 0);
      continue;
    }

    if (use_unique_small && tc >= 2 && tc <= 8) {
      const uint32_t max_u = static_cast<uint32_t>(tc * top_k);
      moe_unique_group_sort_small_kernel<<<1, 64, 0, cu_stream>>>(
          ids_sub, tc, top_k, num_experts_total, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs);
      moe_unique_gate_up_swiglu_u4_kernel<0><<<dim3(static_cast<uint32_t>((inter_dim + 3) / 4), max_u), 128, 0, cu_stream>>>(
          x_sub, d_experts, nullptr, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, top_k, hidden_dim, inter_dim, 0, 0, ms.d_mid);
      moe_unique_down_park_u4_kernel<0><<<dim3(static_cast<uint32_t>((hidden_dim + 7) / 8), max_u), 128, 0, cu_stream>>>(
          ms.d_mid, d_experts, nullptr, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, wts_sub, top_k, hidden_dim, inter_dim, 0, 0, ms.d_partial);
      launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/true);
      continue;
    }

    dim3 g_gu(static_cast<uint32_t>((inter_dim + 3) / 4), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc));
    if ((hidden_dim & 31) == 0) {
      moe_gate_up_swiglu_u4_kernel<0><<<g_gu, 128, 0, cu_stream>>>(
          x_sub, d_experts, nullptr, ids_sub, tc, top_k, hidden_dim, inter_dim, 0, 0, ms.d_mid);
    } else {
      nvfp4_moe_gate_up_swiglu_kernel<<<g_gu, 128, 0, cu_stream>>>(
          x_sub, d_experts, ids_sub, tc, top_k, hidden_dim, inter_dim, ms.d_mid);
    }
    if ((inter_dim & 31) == 0) {
      moe_down_park_u4_kernel<0><<<dim3(static_cast<uint32_t>((hidden_dim + 7) / 8), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc)), 128, 0, cu_stream>>>(
          ms.d_mid, d_experts, nullptr, ids_sub, wts_sub, tc, top_k, hidden_dim, inter_dim, 0, 0, (phase == 0) ? 1 : 0, ms.d_partial);
    } else {
      nvfp4_moe_down_park_kernel<<<dim3(static_cast<uint32_t>((hidden_dim + 3) / 4), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc)), 128, 0, cu_stream>>>(
          ms.d_mid, d_experts, ids_sub, wts_sub, tc, top_k, hidden_dim, inter_dim, (phase == 0) ? 1 : 0, ms.d_partial);
    }
    if (phase == 0 || phase == 2) launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/false);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

/* ============================================================================
 * 8b. SM120 Native FP8 E4M3 Top-K MoE (Block-128x128 F32 & Group-32 F16x256!)
 *   - Decode T=1..8 + Split phase=1/2: 128-bit uint4 (16 FP8/iter), 0-ULP SPEC-EXACT!
 *   - Prefill T >= 16: Unified SM120 BF16 Tensor Core Grouped MoE above!
 * ============================================================================ */

__device__ __forceinline__ uint32_t fp8x2_e4m3_to_bf16x2_u32(uint16_t raw2) {
  const float2 f2 = unpack_fp8x2_e4m3_f32(raw2);
  return pack_float2_bf16x2_u32(f2.x, f2.y);
}

/* SM120 Zero-Spill BF16 Tensor-Core (mma.sync.aligned.m16n8k16) Unique-Expert FP8 Block-128x128 Gate+Up+SwiGLU:
 *   - Handles T=1..8 & phase=0/1/2 identically (100% 0-ULP T=1 == T=2..8 == split, exact FP8->BF16 lossless cast!).
 *   - Uses __ldg 128-bit coalesced loads (100% safe for BOTH L1 VRAM and L2 Host-Mapped ShuttleGPU-LRU pointers!).
 *   - Pipelined Gate/Up prefetch + 0-bank-conflict broadcast SMEM (9 KiB/CTA for kSplitK=4 -> 6 CTAs/SM!). */
template <int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK == 1 ? 8 : 6))
__global__ void fp8_moe_unique_gate_up_bf16tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const LoomFp8ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs,
    int32_t top_k,
    int32_t D,
    int32_t I,
    __nv_bfloat16* __restrict__ mid) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 16;
  if (row_base >= I) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = (kSplitK > 1) ? (tid >> 5) : 0;
  const int lane = tid & 31;
  const int gid = lane >> 2;     /* 0..7 */
  const int t4 = lane & 3;       /* 0..3 */
  const int load_sr = lane >> 3; /* 0..3 -> 4 rows/step */
  const int load_u4 = lane & 7;  /* 0..7 -> 128B full cache line */

  __shared__ int32_t s_t[8];
  __shared__ int32_t s_slot[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (tid < cnt) {
    const uint32_t pk = d_u_pairs[off + tid];
    const int32_t t = static_cast<int32_t>(pk >> 8);
    s_t[tid] = t;
    s_slot[tid] = t * top_k + static_cast<int32_t>(pk & 0xFFu);
  }
  if constexpr (kSplitK > 1) __syncthreads(); else __syncwarp();

  const LoomFp8ExpertPtrs ep = experts[d_u_eids[u]];
  const int32_t D16 = D >> 4;
  const int32_t n_kb = D >> 7;
  const int32_t kb_per_w = (kSplitK > 1) ? ((n_kb + kSplitK - 1) / kSplitK) : n_kb;
  const int32_t kb_beg = warp * kb_per_w;
  const int32_t kb_end = min(n_kb, kb_beg + kb_per_w);

  const uint4* gw_u4 = reinterpret_cast<const uint4*>(ep.gate_w);
  const uint4* uw_u4 = reinterpret_cast<const uint4*>(ep.up_w);
  const float* g_sf = static_cast<const float*>(ep.gate_sf) + static_cast<size_t>(row_base >> 7) * n_kb;
  const float* u_sf = static_cast<const float*>(ep.up_sf) + static_cast<size_t>(row_base >> 7) * n_kb;

  const bool has_x = (gid < cnt);
  const int32_t tx = has_x ? s_t[gid] : 0;
  const uint32_t* xp_u32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(tx) * D);

  /* 16 rows x 128B FP8 (32 u32) + 16B pad (36 u32 = 144B) -> 0 SMEM bank conflicts on broadcast reads! */
  constexpr int kPadU32 = 36;
  __shared__ alignas(16) uint32_t s_fp8[kSplitK][16][kPadU32];

  auto load_mat_regs = [&](const uint4* base_w, int32_t kb, uint4 out_q[4]) {
    const int32_t u4i = (kb << 3) + load_u4;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int32_t r = row_base + rr * 4 + load_sr;
      out_q[rr] = __ldg(base_w + static_cast<size_t>(r) * D16 + u4i);
    }
  };
  auto store_regs_smem = [&](const uint4 q[4]) {
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      *reinterpret_cast<uint4*>(&s_fp8[warp][rr * 4 + load_sr][load_u4 * 4]) = q[rr];
    }
  };

  float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
  float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

  uint4 wq[4];
  if (kb_beg < kb_end) load_mat_regs(gw_u4, kb_beg, wq);

  const int w_idx_lo = t4 >> 1;      /* 0,0,1,1 -> 32-bit broadcast (0 bank conflicts!) */
  const int w_idx_hi = 2 + w_idx_lo; /* 2,2,3,3 */
  const int sh = (t4 & 1) << 4;

  for (int32_t kb = kb_beg; kb < kb_end; ++kb) {
    store_regs_smem(wq);
    __syncwarp();

    /* Prefetch Up weights into registers while Tensor Cores compute Gate MMAs! */
    load_mat_regs(uw_u4, kb, wq);
    const float gsc = __ldg(g_sf + kb);
    const float usc = __ldg(u_sf + kb);

    float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f;
    uint32_t bx0[8], bx1[8];
    const int32_t k0_u32 = kb << 6; /* 128 BF16 = 64 uint32 */
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int32_t ku = k0_u32 + (sub << 3);
      bx0[sub] = has_x ? __ldg(xp_u32 + ku + t4) : 0u;
      bx1[sub] = has_x ? __ldg(xp_u32 + ku + 4 + t4) : 0u;
      const uint32_t* sw0 = &s_fp8[warp][gid][sub * 4];
      const uint32_t* sw1 = &s_fp8[warp][gid + 8][sub * 4];
      const uint32_t a0 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_lo] >> sh));
      const uint32_t a1 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_lo] >> sh));
      const uint32_t a2 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_hi] >> sh));
      const uint32_t a3 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_hi] >> sh));
      mma_m16n8k16_bf16_acc(bg0, bg1, bg2, bg3, a0, a1, a2, a3, bx0[sub], bx1[sub]);
    }
    dg0 = fmaf(bg0, gsc, dg0);
    dg1 = fmaf(bg1, gsc, dg1);
    dg2 = fmaf(bg2, gsc, dg2);
    dg3 = fmaf(bg3, gsc, dg3);
    __syncwarp();

    store_regs_smem(wq);
    __syncwarp();

    /* Prefetch next K-block's Gate weights while Tensor Cores compute Up MMAs! */
    if (kb + 1 < kb_end) load_mat_regs(gw_u4, kb + 1, wq);

    float bu0 = 0.0f, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f;
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const uint32_t* sw0 = &s_fp8[warp][gid][sub * 4];
      const uint32_t* sw1 = &s_fp8[warp][gid + 8][sub * 4];
      const uint32_t a0 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_lo] >> sh));
      const uint32_t a1 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_lo] >> sh));
      const uint32_t a2 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_hi] >> sh));
      const uint32_t a3 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_hi] >> sh));
      mma_m16n8k16_bf16_acc(bu0, bu1, bu2, bu3, a0, a1, a2, a3, bx0[sub], bx1[sub]);
    }
    du0 = fmaf(bu0, usc, du0);
    du1 = fmaf(bu1, usc, du1);
    du2 = fmaf(bu2, usc, du2);
    du3 = fmaf(bu3, usc, du3);
    __syncwarp();
  }

  if constexpr (kSplitK > 1) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(s_fp8);
    float* my_r = red + warp * 256;
    const int i0 = gid * 8 + t4 * 2;
    const int i2 = (gid + 8) * 8 + t4 * 2;
    my_r[i0 + 0] = dg0; my_r[i0 + 1] = dg1; my_r[i2 + 0] = dg2; my_r[i2 + 1] = dg3;
    my_r[128 + i0 + 0] = du0; my_r[128 + i0 + 1] = du1; my_r[128 + i2 + 0] = du2; my_r[128 + i2 + 1] = du3;
    __syncthreads();
    if (warp != 0) return;
    auto sum_w = [&](int idx) -> float {
      if constexpr (kSplitK == 2) {
        return red[idx] + red[256 + idx];
      } else {
        return (red[idx] + red[256 + idx]) + (red[512 + idx] + red[768 + idx]);
      }
    };
    dg0 = sum_w(i0 + 0); dg1 = sum_w(i0 + 1); dg2 = sum_w(i2 + 0); dg3 = sum_w(i2 + 1);
    du0 = sum_w(128 + i0 + 0); du1 = sum_w(128 + i0 + 1); du2 = sum_w(128 + i2 + 0); du3 = sum_w(128 + i2 + 1);
  }

  const int32_t tm0 = t4 * 2;
  const int32_t tm1 = tm0 + 1;
  const int32_t r0 = row_base + gid;
  const int32_t r1 = r0 + 8;
  if (tm0 < cnt) {
    const size_t base = static_cast<size_t>(s_slot[tm0]) * I;
    mid[base + r0] = __float2bfloat16_rn(siluf_dev(dg0) * du0);
    mid[base + r1] = __float2bfloat16_rn(siluf_dev(dg2) * du2);
  }
  if (tm1 < cnt) {
    const size_t base = static_cast<size_t>(s_slot[tm1]) * I;
    mid[base + r0] = __float2bfloat16_rn(siluf_dev(dg1) * du1);
    mid[base + r1] = __float2bfloat16_rn(siluf_dev(dg3) * du3);
  }
}

/* SM120 Zero-Spill BF16 Tensor-Core (mma.sync.aligned.m16n8k16) Unique-Expert FP8 Block-128x128 Down-Proj:
 *   - 2 warps/CTA = 32 output rows/CTA, 0 cross-warp reduction, 4.6 KiB SMEM -> 8 CTAs/SM & 0 spills!
 *   - Identical K-block accumulation order across T=1..8 and split phases -> 100% 0-ULP T=1 == T=8 SPEC-EXACT!
 *   - Uses __ldg 128-bit coalesced loads (100% safe for BOTH L1 VRAM and L2 Host-Mapped ShuttleGPU-LRU!). */
__launch_bounds__(64, 8)
__global__ void fp8_moe_unique_down_bf16tc_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const LoomFp8ExpertPtrs* __restrict__ experts,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_eids,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_off,
    const uint32_t* __restrict__ d_u_pairs,
    const float* __restrict__ topk_wts,
    int32_t top_k,
    int32_t D,
    int32_t I,
    float* __restrict__ partial_out) {
  const int32_t u = static_cast<int32_t>(blockIdx.y);
  if (u >= *d_num_unique) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t row_base = (static_cast<int32_t>(blockIdx.x) * 2 + warp) * 16;
  if (row_base >= D) return;

  const int gid = lane >> 2;     /* 0..7 */
  const int t4 = lane & 3;       /* 0..3 */
  const int load_sr = lane >> 3; /* 0..3 -> 4 rows/step */
  const int load_u4 = lane & 7;  /* 0..7 -> 128B full cache line */

  __shared__ int32_t s_slot[8];
  __shared__ float s_wt[8];
  const int32_t cnt = min(8, d_u_cnt[u]);
  const int32_t off = d_u_off[u];
  if (tid < cnt) {
    const uint32_t pk = d_u_pairs[off + tid];
    const int32_t sl = static_cast<int32_t>(pk >> 8) * top_k + static_cast<int32_t>(pk & 0xFFu);
    s_slot[tid] = sl;
    s_wt[tid] = topk_wts[sl];
  }
  __syncthreads();

  const LoomFp8ExpertPtrs ep = experts[d_u_eids[u]];
  const int32_t I16 = I >> 4;
  const int32_t n_kb = I >> 7;
  const uint4* dw_u4 = reinterpret_cast<const uint4*>(ep.down_w);
  const float* d_sf = static_cast<const float*>(ep.down_sf) + static_cast<size_t>(row_base >> 7) * n_kb;

  const bool has_x = (gid < cnt);
  const int32_t slx = has_x ? s_slot[gid] : 0;
  const uint32_t* mp_u32 = reinterpret_cast<const uint32_t*>(mid + static_cast<size_t>(slx) * I);

  /* 2 warps x 16 rows x 36 u32 (144B padded) = 4,608 B SMEM -> 0 bank conflicts & 8 CTAs/SM! */
  constexpr int kPadU32 = 36;
  __shared__ alignas(16) uint32_t s_fp8[2][16][kPadU32];

  auto load_down_regs = [&](int32_t kb, uint4 out_q[4]) {
    const int32_t u4i = (kb << 3) + load_u4;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int32_t r = row_base + rr * 4 + load_sr;
      out_q[rr] = __ldg(dw_u4 + static_cast<size_t>(r) * I16 + u4i);
    }
  };
  auto store_down_smem = [&](const uint4 q[4]) {
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      *reinterpret_cast<uint4*>(&s_fp8[warp][rr * 4 + load_sr][load_u4 * 4]) = q[rr];
    }
  };

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  uint4 wq[4] = {};
  if (n_kb > 0) load_down_regs(0, wq);

  const int w_idx_lo = t4 >> 1;
  const int w_idx_hi = 2 + w_idx_lo;
  const int sh = (t4 & 1) << 4;

  for (int32_t kb = 0; kb < n_kb; ++kb) {
    store_down_smem(wq);
    __syncwarp();
    if (kb + 1 < n_kb) load_down_regs(kb + 1, wq);

    const float dsc = __ldg(d_sf + kb);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const int32_t k0_u32 = kb << 6;
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int32_t ku = k0_u32 + (sub << 3);
      const uint32_t bx0 = has_x ? __ldg(mp_u32 + ku + t4) : 0u;
      const uint32_t bx1 = has_x ? __ldg(mp_u32 + ku + 4 + t4) : 0u;
      const uint32_t* sw0 = &s_fp8[warp][gid][sub * 4];
      const uint32_t* sw1 = &s_fp8[warp][gid + 8][sub * 4];
      const uint32_t a0 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_lo] >> sh));
      const uint32_t a1 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_lo] >> sh));
      const uint32_t a2 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw0[w_idx_hi] >> sh));
      const uint32_t a3 = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(sw1[w_idx_hi] >> sh));
      mma_m16n8k16_bf16_acc(b0, b1, b2, b3, a0, a1, a2, a3, bx0, bx1);
    }
    d0 = fmaf(b0, dsc, d0);
    d1 = fmaf(b1, dsc, d1);
    d2 = fmaf(b2, dsc, d2);
    d3 = fmaf(b3, dsc, d3);
    __syncwarp();
  }

  const int32_t tm0 = t4 * 2;
  const int32_t tm1 = tm0 + 1;
  const int32_t r0 = row_base + gid;
  const int32_t r1 = r0 + 8;
  if (tm0 < cnt) {
    const float wt = s_wt[tm0];
    const size_t base = static_cast<size_t>(s_slot[tm0]) * D;
    partial_out[base + r0] = d0 * wt;
    partial_out[base + r1] = d2 * wt;
  }
  if (tm1 < cnt) {
    const float wt = s_wt[tm1];
    const size_t base = static_cast<size_t>(s_slot[tm1]) * D;
    partial_out[base + r0] = d1 * wt;
    partial_out[base + r1] = d3 * wt;
  }
}

int32_t run_fp8_moe_dev_impl(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* d_experts,
                             int32_t num_experts_total, const int32_t* topk_ids_dev,
                             const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                             int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                             int32_t scale_block_k, int32_t scale_is_f16_x256, int32_t phase,
                             uint32_t* expert_hits_dev, void* out_bf16) {
  if (!x_bf16 || !d_experts || !topk_ids_dev || !topk_weights_dev || !out_bf16 ||
      num_tokens <= 0 || num_experts_total <= 0 || top_k <= 0 || (hidden_dim & 15) != 0 || (inter_dim & 15) != 0 ||
      phase < 0 || phase > 2 || (phase != 0 && (num_tokens > 8 || top_k > 8))) return -1;
  const bool is_g32 = (scale_is_f16_x256 != 0);
  if (is_g32 ? (scale_block_m != 1 || scale_block_k != 32 || (hidden_dim & 31) != 0 || (inter_dim & 31) != 0)
             : (scale_block_m <= 0 || scale_block_k < 16 || (scale_block_k & 15) != 0)) return -1;

  auto cu_stream = static_cast<cudaStream_t>(stream);
  auto& sc = qwen4_scratch();
  maybe_count_expert_hits(cu_stream, topk_ids_dev, num_tokens, top_k, num_experts_total, expert_hits_dev);

  const bool allow_fp8_moe_bf16tc = loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kQwen4Fp8MoeTc);
  const bool use_fp8_bf16tc_small =
      (allow_fp8_moe_bf16tc && !is_g32 && scale_block_m == 128 && scale_block_k == 128 &&
       num_tokens <= 8 && top_k <= 8 && num_experts_total <= 512 &&
       (hidden_dim & 127) == 0 && (inter_dim & 127) == 0 && loom_cuda_has_sm120_mxfp8() != 0);
  const bool use_grouped = (phase == 0 && num_tokens >= 16 && num_experts_total <= 512 &&
                            top_k <= 255 && (hidden_dim & 31) == 0 && (inter_dim & 31) == 0);
  const bool use_unique_small = (!use_fp8_bf16tc_small && phase == 0 && num_tokens >= 2 && num_tokens <= 8 &&
                                 top_k <= 8 && num_experts_total <= 512 && (hidden_dim & 31) == 0 && (inter_dim & 31) == 0);
  const int32_t max_chunk = (phase == 0) ? (use_grouped ? 512 : 64) : num_tokens;
  MoeCommonScratch ms{};
  if (!prepare_moe_common_scratch(sc, num_tokens <= 32 && top_k <= 8, std::min(num_tokens, max_chunk), top_k,
                                  hidden_dim, inter_dim, use_grouped, use_fp8_bf16tc_small || use_unique_small, ms)) return -1;

  auto run_fp8_chunks = [&]<bool IsG32>() {
    constexpr int kFmt = IsG32 ? 2 : 1;
    for (int32_t t0 = 0; t0 < num_tokens; t0 += max_chunk) {
      const int32_t tc = std::min(max_chunk, num_tokens - t0);
      const auto* x_sub = static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(t0) * hidden_dim;
      const int32_t* ids_sub = topk_ids_dev + static_cast<size_t>(t0) * top_k;
      const float* wts_sub = topk_weights_dev + static_cast<size_t>(t0) * top_k;
      auto* out_sub = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<size_t>(t0) * hidden_dim;

      if (use_grouped && tc >= 16) {
        nvfp4_moe_group_sort_kernel<<<1, 256, 0, cu_stream>>>(
            ids_sub, tc, top_k, num_experts_total, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs);
        moe_grouped_gate_up_tc_kernel<kFmt><<<dim3(static_cast<uint32_t>((inter_dim + 31) / 32), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            x_sub, nullptr, d_experts, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, ms.d_mid);
        moe_grouped_down_tc_kernel<kFmt><<<dim3(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>(num_experts_total)), 128, 0, cu_stream>>>(
            ms.d_mid, nullptr, d_experts, ms.d_grp_cnt, ms.d_grp_off, ms.d_grp_pairs, wts_sub, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, ms.d_partial);
        launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/true);
        continue;
      }

      if constexpr (!IsG32) {
        if (use_fp8_bf16tc_small && tc <= 8) {
          const uint32_t max_u = static_cast<uint32_t>(tc * top_k);
          moe_unique_group_sort_small_kernel<<<1, 64, 0, cu_stream>>>(
              ids_sub, tc, top_k, num_experts_total, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs);
          dim3 g_gu(static_cast<uint32_t>(inter_dim >> 4), max_u);
          if ((hidden_dim >> 7) >= 4) {
            fp8_moe_unique_gate_up_bf16tc_kernel<4><<<g_gu, 128, 0, cu_stream>>>(
                x_sub, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, top_k, hidden_dim, inter_dim, ms.d_mid);
          } else {
            fp8_moe_unique_gate_up_bf16tc_kernel<1><<<g_gu, 32, 0, cu_stream>>>(
                x_sub, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, top_k, hidden_dim, inter_dim, ms.d_mid);
          }
          fp8_moe_unique_down_bf16tc_kernel<<<dim3(static_cast<uint32_t>(hidden_dim >> 5), max_u), 64, 0, cu_stream>>>(
              ms.d_mid, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, wts_sub,
              top_k, hidden_dim, inter_dim, ms.d_partial);
          if (phase == 0 || phase == 2) launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, phase == 0);
          continue;
        }
      }

      if (use_unique_small && tc >= 2 && tc <= 8) {
        const uint32_t max_u = static_cast<uint32_t>(tc * top_k);
        moe_unique_group_sort_small_kernel<<<1, 64, 0, cu_stream>>>(
            ids_sub, tc, top_k, num_experts_total, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs);
        moe_unique_gate_up_swiglu_u4_kernel<kFmt><<<dim3(static_cast<uint32_t>((inter_dim + 3) / 4), max_u), 128, 0, cu_stream>>>(
            x_sub, nullptr, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, ms.d_mid);
        moe_unique_down_park_u4_kernel<kFmt><<<dim3(static_cast<uint32_t>((hidden_dim + 7) / 8), max_u), 128, 0, cu_stream>>>(
            ms.d_mid, nullptr, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs, wts_sub, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, ms.d_partial);
        launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/true);
        continue;
      }

      moe_gate_up_swiglu_u4_kernel<kFmt><<<dim3(static_cast<uint32_t>((inter_dim + 3) / 4), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc)), 128, 0, cu_stream>>>(
          x_sub, nullptr, d_experts, ids_sub, tc, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, ms.d_mid);
      moe_down_park_u4_kernel<kFmt><<<dim3(static_cast<uint32_t>((hidden_dim + 7) / 8), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc)), 128, 0, cu_stream>>>(
          ms.d_mid, nullptr, d_experts, ids_sub, wts_sub, tc, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k, (phase == 0) ? 1 : 0, ms.d_partial);
      if (phase == 0 || phase == 2) launch_moe_reduce(cu_stream, ms.d_partial, ids_sub, tc, top_k, hidden_dim, out_sub, /*masked=*/false);
    }
  };
  if (is_g32) run_fp8_chunks.template operator()<true>();
  else run_fp8_chunks.template operator()<false>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t run_nvfp4_moe_impl(void* stream,
                           const void* x_bf16,
                           const LoomNvfp4ExpertPtrs* experts_host,
                           int32_t num_experts_total,
                           const int32_t* topk_ids_dev,
                           const float* topk_weights_dev,
                           int32_t num_tokens,
                           int32_t top_k,
                           int32_t hidden_dim,
                           int32_t inter_dim,
                           int32_t phase,
                           void* out_bf16) {
  if (!experts_host || num_experts_total <= 0) return -1;
  bool w4a4_uniform = false;
  float uniform_gate_in_scale = 0.0f;
  LoomNvfp4ExpertPtrs* d_experts = qwen4_scratch().resolve_experts_dev(
      static_cast<cudaStream_t>(stream), experts_host, num_experts_total,
      &w4a4_uniform, &uniform_gate_in_scale);
  if (!d_experts) return -1;
  return run_nvfp4_moe_dev_impl(stream, x_bf16, d_experts, num_experts_total,
                                w4a4_uniform, uniform_gate_in_scale, topk_ids_dev, topk_weights_dev,
                                num_tokens, top_k, hidden_dim, inter_dim, phase, nullptr, out_bf16);
}

int32_t run_fp8_moe_impl(void* stream,
                         const void* x_bf16,
                         const LoomFp8ExpertPtrs* experts_host,
                         int32_t num_experts_total,
                         const int32_t* topk_ids_dev,
                         const float* topk_weights_dev,
                         int32_t num_tokens,
                         int32_t top_k,
                         int32_t hidden_dim,
                         int32_t inter_dim,
                         int32_t scale_block_m,
                         int32_t scale_block_k,
                         int32_t scale_is_f16_x256,
                         int32_t phase,
                         void* out_bf16) {
  if (!experts_host || num_experts_total <= 0) return -1;
  LoomFp8ExpertPtrs* d_experts = qwen4_scratch().resolve_fp8_experts_dev(
      static_cast<cudaStream_t>(stream), experts_host, num_experts_total);
  if (!d_experts) return -1;
  return run_fp8_moe_dev_impl(stream, x_bf16, d_experts, num_experts_total, topk_ids_dev, topk_weights_dev,
                              num_tokens, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k,
                              scale_is_f16_x256, phase, nullptr, out_bf16);
}

}  // namespace

extern "C" {

int32_t loom_dev_moe_router_softmax_topk(void* stream, const float* logits_f32, int32_t num_tokens,
                                         int32_t num_experts, int32_t top_k, bool norm_topk_prob,
                                         int32_t* out_topk_ids, float* out_topk_weights) {
  if (!logits_f32 || !out_topk_ids || !out_topk_weights || num_tokens <= 0 ||
      num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > num_experts) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (num_experts <= 256) {
    moe_router_softmax_topk_warp_kernel<8><<<num_tokens, 32, 0, cu_stream>>>(
        logits_f32, num_tokens, num_experts, top_k, norm_topk_prob ? 1 : 0, out_topk_ids, out_topk_weights);
  } else {
    moe_router_softmax_topk_warp_kernel<16><<<num_tokens, 32, 0, cu_stream>>>(
        logits_f32, num_tokens, num_experts, top_k, norm_topk_prob ? 1 : 0, out_topk_ids, out_topk_weights);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_nvfp4_linear_bf16(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf,
                                   float b_scale2, int32_t m, int32_t n, int32_t k, void* out_bf16) {
  if (!a_bf16 || !b_nvfp4 || !b_sf || !out_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) return -1;
  return (launch_nvfp4_linear<false>(static_cast<cudaStream_t>(stream),
                                     static_cast<const __nv_bfloat16*>(a_bf16),
                                     static_cast<const uint8_t*>(b_nvfp4),
                                     static_cast<const uint8_t*>(b_sf),
                                     b_scale2, m, n, k, out_bf16) == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_nvfp4_linear_f32out(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf,
                                     float b_scale2, int32_t m, int32_t n, int32_t k, float* out_f32) {
  if (!a_bf16 || !b_nvfp4 || !b_sf || !out_f32 || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) return -1;
  return (launch_nvfp4_linear<true>(static_cast<cudaStream_t>(stream),
                                    static_cast<const __nv_bfloat16*>(a_bf16),
                                    static_cast<const uint8_t*>(b_nvfp4),
                                    static_cast<const uint8_t*>(b_sf),
                                    b_scale2, m, n, k, out_f32) == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_fp8_g32_linear_bf16(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16,
                                     int32_t m, int32_t n, int32_t k, float beta, void* out_bf16) {
  if (!a_bf16 || !b_fp8 || !b_sf_f16 || !out_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 31) != 0) return -1;
  return (launch_fp8_g32_linear<false>(static_cast<cudaStream_t>(stream),
                                       static_cast<const __nv_bfloat16*>(a_bf16),
                                       static_cast<const uint8_t*>(b_fp8),
                                       static_cast<const __half*>(b_sf_f16),
                                       m, n, k, beta, out_bf16) == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_fp8_g32_linear_f32out(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16,
                                       int32_t m, int32_t n, int32_t k, float* out_f32) {
  if (!a_bf16 || !b_fp8 || !b_sf_f16 || !out_f32 || m <= 0 || n <= 0 || k <= 0 || (k & 31) != 0) return -1;
  return (launch_fp8_g32_linear<true>(static_cast<cudaStream_t>(stream),
                                      static_cast<const __nv_bfloat16*>(a_bf16),
                                      static_cast<const uint8_t*>(b_fp8),
                                      static_cast<const __half*>(b_sf_f16),
                                      m, n, k, 0.0f, out_f32) == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_nvfp4_moe_topk_bf16(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host,
                                     int32_t num_experts_total, const int32_t* topk_ids_dev,
                                     const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                     int32_t hidden_dim, int32_t inter_dim, void* out_bf16) {
  return run_nvfp4_moe_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                            topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim, 0, out_bf16);
}

int32_t loom_dev_nvfp4_moe_topk_split_bf16(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host,
                                           int32_t num_experts_total, const int32_t* topk_ids_dev,
                                           const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                           int32_t hidden_dim, int32_t inter_dim, int32_t phase, void* out_bf16) {
  if (phase != 1 && phase != 2) return -1;
  return run_nvfp4_moe_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                            topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim, phase, out_bf16);
}

int32_t loom_dev_fp8_moe_topk_bf16(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host,
                                   int32_t num_experts_total, const int32_t* topk_ids_dev,
                                   const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                   int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                   int32_t scale_block_k, int32_t scale_is_f16_x256, void* out_bf16) {
  return run_fp8_moe_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                          topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim,
                          scale_block_m, scale_block_k, scale_is_f16_x256, 0, out_bf16);
}

int32_t loom_dev_fp8_moe_topk_split_bf16(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host,
                                         int32_t num_experts_total, const int32_t* topk_ids_dev,
                                         const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                         int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                         int32_t scale_block_k, int32_t scale_is_f16_x256, int32_t phase,
                                         void* out_bf16) {
  if (phase != 1 && phase != 2) return -1;
  return run_fp8_moe_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                          topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim,
                          scale_block_m, scale_block_k, scale_is_f16_x256, phase, out_bf16);
}

int32_t loom_dev_fp8_moe_topk_devptrs_bf16(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_dev,
                                           int32_t num_experts_total, const int32_t* topk_ids_dev,
                                           const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                           int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                           int32_t scale_block_k, int32_t scale_is_f16_x256,
                                           uint32_t* expert_hits_dev, void* out_bf16) {
  return run_fp8_moe_dev_impl(stream, x_bf16, experts_dev, num_experts_total, topk_ids_dev,
                              topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim,
                              scale_block_m, scale_block_k, scale_is_f16_x256, 0, expert_hits_dev, out_bf16);
}

int32_t loom_dev_nvfp4_moe_topk_devptrs_bf16(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_dev,
                                             int32_t num_experts_total, int32_t w4a4_uniform,
                                             float uniform_gate_in_scale, const int32_t* topk_ids_dev,
                                             const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                             int32_t hidden_dim, int32_t inter_dim,
                                             uint32_t* expert_hits_dev, void* out_bf16) {
  return run_nvfp4_moe_dev_impl(stream, x_bf16, experts_dev, num_experts_total,
                                w4a4_uniform != 0, uniform_gate_in_scale, topk_ids_dev, topk_weights_dev,
                                num_tokens, top_k, hidden_dim, inter_dim, 0, expert_hits_dev, out_bf16);
}

int32_t loom_dev_bf16_moe_topk_bf16(void* stream, const void* x_bf16, const void* gate_up_bf16, const void* down_bf16,
                                    const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens,
                                    int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16) {
  if (!x_bf16 || !gate_up_bf16 || !down_bf16 || !topk_ids_dev || !topk_weights_dev || !out_bf16) return -1;
  if (num_tokens <= 0 || top_k <= 0 || (hidden_dim & 7) != 0 || (inter_dim & 7) != 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  auto& sc = qwen4_scratch();
  const int32_t max_chunk = 64;
  const int32_t chunk_t = std::min(num_tokens, max_chunk);
  __nv_bfloat16* d_mid = nullptr;
  float* d_unused = nullptr;
  if (!sc.ensure_moe_scratch(static_cast<size_t>(chunk_t) * top_k * inter_dim, 1, &d_mid, &d_unused)) return -1;

  for (int32_t t0 = 0; t0 < num_tokens; t0 += max_chunk) {
    const int32_t tc = std::min(max_chunk, num_tokens - t0);
    const auto* x_sub = static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(t0) * hidden_dim;
    const int32_t* ids_sub = topk_ids_dev + static_cast<size_t>(t0) * top_k;
    const float* wts_sub = topk_weights_dev + static_cast<size_t>(t0) * top_k;
    auto* out_sub = static_cast<__nv_bfloat16*>(out_bf16) + static_cast<size_t>(t0) * hidden_dim;

    dim3 g_gu(static_cast<uint32_t>((inter_dim + 3) / 4), static_cast<uint32_t>(top_k), static_cast<uint32_t>(tc));
    bf16_moe_gate_up_swiglu_kernel<<<g_gu, 128, 0, cu_stream>>>(
        x_sub, static_cast<const __nv_bfloat16*>(gate_up_bf16), ids_sub, tc, top_k, hidden_dim, inter_dim, d_mid);

    dim3 g_dn(static_cast<uint32_t>((hidden_dim + 3) / 4), static_cast<uint32_t>(tc));
    bf16_moe_down_accum_kernel<<<g_dn, 128, 0, cu_stream>>>(
        d_mid, static_cast<const __nv_bfloat16*>(down_bf16), ids_sub, wts_sub, tc, top_k, hidden_dim, inter_dim, out_sub);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_cuda_nvfp4_moe_router_topk_bf16(
    void* stream, const void* x_bf16, const float* router_logits_f32, const LoomNvfp4ExpertPtrs* experts_host,
    int32_t num_experts_total, int32_t norm_prob, int32_t* topk_ids_dev, float* topk_weights_dev,
    int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16,
    const float** out_partial_dev_opt) {
  if (!x_bf16 || !router_logits_f32 || !experts_host || !topk_ids_dev || !topk_weights_dev ||
      (!out_bf16 && !out_partial_dev_opt) ||
      num_tokens <= 0 || num_tokens > 8 || top_k <= 0 || top_k > 8 ||
      num_experts_total <= 0 || num_experts_total > 256 ||
      (hidden_dim & 255) != 0 || (inter_dim & 255) != 0 || loom_cuda_has_sm120_mxfp8() == 0) {
    return -1;
  }
  if (!qwen4_allow_moe_w4a4()) return -1;

  auto cu_stream = static_cast<cudaStream_t>(stream);
  auto& sc = qwen4_scratch();
  bool w4a4_uniform = false;
  float uniform_gate_in_scale = 0.0f;
  LoomNvfp4ExpertPtrs* d_experts = sc.resolve_experts_dev(
      cu_stream, experts_host, num_experts_total, &w4a4_uniform, &uniform_gate_in_scale);
  if (!d_experts || !w4a4_uniform) return -1;

  MoeCommonScratch ms{};
  uint8_t *d_x_fp4 = nullptr, *d_x_sf = nullptr, *d_mid_fp4 = nullptr, *d_mid_sf = nullptr;
  if (!prepare_moe_common_scratch(sc, true, num_tokens, top_k, hidden_dim, inter_dim, false, true, ms) ||
      !sc.ensure_decode_nvfp4_scratch(static_cast<size_t>(num_tokens) * (hidden_dim >> 1),
                                      static_cast<size_t>(num_tokens) * (hidden_dim >> 4),
                                      static_cast<size_t>(num_tokens) * top_k * (inter_dim >> 1),
                                      static_cast<size_t>(num_tokens) * top_k * (inter_dim >> 4),
                                      &d_x_fp4, &d_x_sf, &d_mid_fp4, &d_mid_sf)) return -1;

  const uint32_t max_u = static_cast<uint32_t>(num_tokens * top_k);
  const uint32_t q_blocks = static_cast<uint32_t>((num_tokens * (hidden_dim >> 4) + 15) / 16) + 1u;
  moe_router_softmax_topk_quant_unique_kernel<<<q_blocks, 256, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), router_logits_f32, num_tokens, hidden_dim,
      uniform_gate_in_scale, d_x_fp4, d_x_sf, top_k, num_experts_total, norm_prob,
      topk_ids_dev, topk_weights_dev, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt, ms.d_u_off, ms.d_u_pairs);
  launch_nvfp4_w4a4_gu_dn(cu_stream, d_x_fp4, d_x_sf, d_experts, ms.d_u_num, ms.d_u_eids, ms.d_u_cnt,
                          ms.d_u_off, ms.d_u_pairs, topk_weights_dev, max_u, top_k, hidden_dim, inter_dim,
                          d_mid_fp4, d_mid_sf, ms.d_partial);
  if (out_partial_dev_opt) {
    *out_partial_dev_opt = ms.d_partial;
  } else {
    launch_moe_reduce(cu_stream, ms.d_partial, topk_ids_dev, num_tokens, top_k, hidden_dim,
                      static_cast<__nv_bfloat16*>(out_bf16), /*masked=*/true);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
