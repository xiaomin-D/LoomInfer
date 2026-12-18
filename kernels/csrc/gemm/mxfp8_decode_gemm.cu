#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include <cstdlib>
#include <cstring>

using namespace loom_kernel_cuda;

/* ============================================================================
 * M17 Blackwell SM120 Native MXFP8 (mxf8f6f4.m16n8k32) Decode GEMM (W8A8)
 *   - 0-ULP M=1..8 bit-exact (per-token block-32 MXFP8 quant + deterministic Split-K)
 *   - 0 extra weight VRAM (consumes existing row-wise FP8 weights + row scales)
 *   - 2-stage cp.async.cg.shared.global double-buffering (~1,515 GB/s in CUDA Graph)
 * ============================================================================ */

namespace {

__device__ __forceinline__ uint8_t mxfp8_ue8m0_from_amax(float amax) {
  if (!(amax > 0.0f)) return 0u;
  uint32_t exp_u = ((__float_as_uint(amax * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23) & 0xFFu;
  if (exp_u < 1u) exp_u = 1u;
  if (exp_u > 254u) exp_u = 254u;
  return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float mxfp8_ue8m0_to_inv_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

__device__ __forceinline__ void mxfp8_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
#else
  *static_cast<uint4*>(smem_dst) = __ldg(static_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void mxfp8_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kPending>
__device__ __forceinline__ void mxfp8_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending));
#endif
}

template <uint16_t kBid>
__device__ __forceinline__ void mxfp8_mma_m16n8k32_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(kBid), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(kBid), "h"(static_cast<uint16_t>(0)));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__launch_bounds__(256)
__global__ void quantize_bf16_to_mxfp8_vec8_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    int32_t m,
    int32_t k,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  /* 4 consecutive threads x 8 BF16 (uint4) = 32 elements = 1 MXFP8 block! 64 blocks/CTA! */
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 64 + (tid >> 2);
  const int32_t total = m * (k >> 5);
  if (blk32 >= total) return;
  const int32_t sub = tid & 3;
  const size_t u4_idx = static_cast<size_t>(blk32) * 4 + sub;
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(a_bf16) + u4_idx);
  const float2 f0 = unpack_bf16x2_u32(xv.x);
  const float2 f1 = unpack_bf16x2_u32(xv.y);
  const float2 f2 = unpack_bf16x2_u32(xv.z);
  const float2 f3 = unpack_bf16x2_u32(xv.w);
  float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 4));
  const uint8_t e = mxfp8_ue8m0_from_amax(am);
  const float inv = mxfp8_ue8m0_to_inv_float(e);
  uint2 q;
  q.x = pack_f32x4_to_fp8x4_e4m3(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
  q.y = pack_f32x4_to_fp8x4_e4m3(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
  reinterpret_cast<uint2*>(out_fp8)[u4_idx] = q;
  if (sub == 0) out_ue8m0[blk32] = e;
}

__launch_bounds__(64)
__global__ void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    int32_t m,
    int32_t k,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 2 + (threadIdx.x >> 5);
  const int32_t total = m * (k >> 5);
  if (blk32 >= total) return;
  const int32_t lane = threadIdx.x & 31;
  const size_t idx = static_cast<size_t>(blk32) * 32 + lane;
  const float v = __bfloat162float(__ldg(a_bf16 + idx));
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  }
  const uint8_t e = mxfp8_ue8m0_from_amax(am);
  const float inv = mxfp8_ue8m0_to_inv_float(e);
  out_fp8[idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
  if (lane == 0) out_ue8m0[blk32] = e;
}

template <int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK <= 2 ? 6 : 4))
__global__ void gemm_mxfp8_decode_cpasync_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b_fp8,
    const float* __restrict__ b_row_scales,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    __nv_bfloat16* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  if (n0 >= n) return;

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kSplitK * 2 * kStageBytes];
  __shared__ alignas(16) uint32_t smem_a[kSplitK][8][32];
  uint8_t* my_sw0 = smem_w + warp * (2 * kStageBytes);
  uint32_t (*my_sa)[32] = smem_a[warp];

  const int32_t k_chunks = k >> 7;
  const int32_t c_per_w = (k_chunks + kSplitK - 1) / kSplitK;
  const int32_t c_beg = warp * c_per_w;
  const int32_t c_end = min(k_chunks, c_beg + c_per_w);
  const int32_t k_blk32 = k >> 5;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const bool valid_tok = (groupID < m);
  const uint8_t* a_sc = a_ue8m0 + static_cast<size_t>(valid_tok ? groupID : 0) * k_blk32;
  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_sw0 + stage * kStageBytes;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int32_t r = ri * 4 + load_r;
      const int32_t gr = n0 + r;
      if (gr < n) {
        mxfp8_cp_async_cg_16(dst + r * kPadded + load_u4 * 16,
                             b_fp8 + static_cast<size_t>(gr) * k + k0 + load_u4 * 16);
      }
    }
    mxfp8_cp_async_commit();
  };

  if (c_beg < c_end) issue_w(0, c_beg);
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int stage = (c - c_beg) & 1;
    const bool has_next = (c + 1 < c_end);
    if (has_next) issue_w(stage ^ 1, c + 1);

    const uint32_t sfb = (valid_tok && tid_g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(a_sc + c * 4)) : 0u;
    const int32_t k0 = c << 7;
    if (load_r < m) {
      reinterpret_cast<uint4*>(my_sa[load_r])[load_u4] =
          __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(load_r) * k + k0) + load_u4);
    }
    if (load_r + 4 < m) {
      reinterpret_cast<uint4*>(my_sa[load_r + 4])[load_u4] =
          __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(load_r + 4) * k + k0) + load_u4);
    }

    if (has_next) mxfp8_cp_async_wait<1>(); else mxfp8_cp_async_wait<0>();
    __syncwarp();

    const uint8_t* sw = my_sw0 + stage * kStageBytes;
    const uint8_t* w0 = sw + groupID * kPadded + tid_g * 4;
    const uint8_t* w1 = sw + (groupID + 8) * kPadded + tid_g * 4;
    const uint32_t* ap = my_sa[valid_tok ? groupID : 0];
    const uint32_t b0_0 = valid_tok ? ap[tid_g] : 0u;
    const uint32_t b1_0 = valid_tok ? ap[4 + tid_g] : 0u;
    const uint32_t b0_1 = valid_tok ? ap[8 + tid_g] : 0u;
    const uint32_t b1_1 = valid_tok ? ap[12 + tid_g] : 0u;
    const uint32_t b0_2 = valid_tok ? ap[16 + tid_g] : 0u;
    const uint32_t b1_2 = valid_tok ? ap[20 + tid_g] : 0u;
    const uint32_t b0_3 = valid_tok ? ap[24 + tid_g] : 0u;
    const uint32_t b1_3 = valid_tok ? ap[28 + tid_g] : 0u;
    constexpr uint32_t sfa = 0x7F7F7F7Fu;
    mxfp8_mma_m16n8k32_acc<0>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 0), *reinterpret_cast<const uint32_t*>(w1 + 0),
        *reinterpret_cast<const uint32_t*>(w0 + 16), *reinterpret_cast<const uint32_t*>(w1 + 16),
        b0_0, b1_0, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<1>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 32), *reinterpret_cast<const uint32_t*>(w1 + 32),
        *reinterpret_cast<const uint32_t*>(w0 + 48), *reinterpret_cast<const uint32_t*>(w1 + 48),
        b0_1, b1_1, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<2>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 64), *reinterpret_cast<const uint32_t*>(w1 + 64),
        *reinterpret_cast<const uint32_t*>(w0 + 80), *reinterpret_cast<const uint32_t*>(w1 + 80),
        b0_2, b1_2, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<3>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 96), *reinterpret_cast<const uint32_t*>(w1 + 96),
        *reinterpret_cast<const uint32_t*>(w0 + 112), *reinterpret_cast<const uint32_t*>(w1 + 112),
        b0_3, b1_3, sfa, sfb);
  }

  __syncthreads();
  /* Transposed SMEM layout [warp][t][r] -> 100% coalesced 32-byte BF16 stores across r=0..15! */
  float* red = reinterpret_cast<float*>(smem_w);
  float* my_red = red + warp * 128;
  my_red[(tid_g * 2 + 0) * 16 + groupID] = d0;
  my_red[(tid_g * 2 + 1) * 16 + groupID] = d1;
  my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2;
  my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3;
  __syncthreads();

  const int32_t out_cnt = m * 16;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
    const int32_t t = idx >> 4;
    const int32_t r = idx & 15;
    const int32_t gr = n0 + r;
    if (gr < n) {
      float sum = 0.0f;
      if constexpr (kSplitK == 2) {
        sum = red[idx] + red[128 + idx];
      } else if constexpr (kSplitK == 4) {
        sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
      }
      const float eff_s = __fmul_rn(alpha, __ldg(b_row_scales + gr));
      float val = __fmul_rn(eff_s, sum);
      const size_t out_idx = static_cast<size_t>(t) * n + gr;
      if (beta != 0.0f) val = fmaf(beta, __bfloat162float(d_out[out_idx]), val);
      if (bias != nullptr) {
        const __nv_bfloat16* bptr = bias;
        asm volatile("" : "+l"(bptr));
        val += __bfloat162float(__ldg(bptr + gr));
      }
      d_out[out_idx] = __float2bfloat16_rn(val);
    }
  }
}

/* SM120 Native MXFP8 Batched Decode GEMM for 9 <= m <= 32 (2x M-tiles per CTA sharing 1 SMEM weight load!).
 * Reads B weights ONCE per 16 tokens -> 2x effective weight bandwidth vs running M=8 twice, 0-ULP bit-identical! */
template <int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK <= 2 ? 6 : 3))
__global__ void gemm_mxfp8_decode_m16_cpasync_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b_fp8,
    const float* __restrict__ b_row_scales,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    __nv_bfloat16* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  if (n0 >= n || m0 >= m) return;

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kSplitK * 2 * kStageBytes];
  __shared__ alignas(16) uint32_t smem_a[kSplitK][16][32];
  uint8_t* my_sw0 = smem_w + warp * (2 * kStageBytes);
  uint32_t (*my_sa)[32] = smem_a[warp];

  const int32_t k_chunks = k >> 7;
  const int32_t c_per_w = (k_chunks + kSplitK - 1) / kSplitK;
  const int32_t c_beg = warp * c_per_w;
  const int32_t c_end = min(k_chunks, c_beg + c_per_w);
  const int32_t k_blk32 = k >> 5;

  float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
  float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
  const int32_t tm0 = m0 + groupID;
  const int32_t tm1 = m0 + 8 + groupID;
  const bool valid0 = (tm0 < m);
  const bool valid1 = (tm1 < m);
  const uint8_t* a_sc0 = a_ue8m0 + static_cast<size_t>(valid0 ? tm0 : 0) * k_blk32;
  const uint8_t* a_sc1 = a_ue8m0 + static_cast<size_t>(valid1 ? tm1 : 0) * k_blk32;
  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;
  const int32_t m_rem = min(16, m - m0);

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_sw0 + stage * kStageBytes;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int32_t r = ri * 4 + load_r;
      const int32_t gr = n0 + r;
      if (gr < n) {
        mxfp8_cp_async_cg_16(dst + r * kPadded + load_u4 * 16,
                             b_fp8 + static_cast<size_t>(gr) * k + k0 + load_u4 * 16);
      }
    }
    mxfp8_cp_async_commit();
  };

  if (c_beg < c_end) issue_w(0, c_beg);
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int stage = (c - c_beg) & 1;
    const bool has_next = (c + 1 < c_end);
    if (has_next) issue_w(stage ^ 1, c + 1);

    const uint32_t sfb0 = (valid0 && tid_g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(a_sc0 + c * 4)) : 0u;
    const uint32_t sfb1 = (valid1 && tid_g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(a_sc1 + c * 4)) : 0u;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += 4) {
      if (r0 + load_r < m_rem) {
        reinterpret_cast<uint4*>(my_sa[r0 + load_r])[load_u4] =
            __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(m0 + r0 + load_r) * k + k0) + load_u4);
      }
    }

    if (has_next) mxfp8_cp_async_wait<1>(); else mxfp8_cp_async_wait<0>();
    __syncwarp();

    const uint8_t* sw = my_sw0 + stage * kStageBytes;
    const uint8_t* w0 = sw + groupID * kPadded + tid_g * 4;
    const uint8_t* w1 = sw + (groupID + 8) * kPadded + tid_g * 4;
    const uint32_t* ap0 = my_sa[valid0 ? groupID : 0];
    const uint32_t* ap1 = my_sa[valid1 ? (8 + groupID) : 0];
    constexpr uint32_t sfa = 0x7F7F7F7Fu;

    {
      const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(w0 + 0);
      const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(w1 + 0);
      const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(w0 + 16);
      const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(w1 + 16);
      mxfp8_mma_m16n8k32_acc<0>(d0_0, d1_0, d2_0, d3_0, wa0, wa1, wa2, wa3,
          valid0 ? ap0[tid_g] : 0u, valid0 ? ap0[4 + tid_g] : 0u, sfa, sfb0);
      mxfp8_mma_m16n8k32_acc<0>(d0_1, d1_1, d2_1, d3_1, wa0, wa1, wa2, wa3,
          valid1 ? ap1[tid_g] : 0u, valid1 ? ap1[4 + tid_g] : 0u, sfa, sfb1);
    }
    {
      const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(w0 + 32);
      const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(w1 + 32);
      const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(w0 + 48);
      const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(w1 + 48);
      mxfp8_mma_m16n8k32_acc<1>(d0_0, d1_0, d2_0, d3_0, wa0, wa1, wa2, wa3,
          valid0 ? ap0[8 + tid_g] : 0u, valid0 ? ap0[12 + tid_g] : 0u, sfa, sfb0);
      mxfp8_mma_m16n8k32_acc<1>(d0_1, d1_1, d2_1, d3_1, wa0, wa1, wa2, wa3,
          valid1 ? ap1[8 + tid_g] : 0u, valid1 ? ap1[12 + tid_g] : 0u, sfa, sfb1);
    }
    {
      const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(w0 + 64);
      const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(w1 + 64);
      const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(w0 + 80);
      const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(w1 + 80);
      mxfp8_mma_m16n8k32_acc<2>(d0_0, d1_0, d2_0, d3_0, wa0, wa1, wa2, wa3,
          valid0 ? ap0[16 + tid_g] : 0u, valid0 ? ap0[20 + tid_g] : 0u, sfa, sfb0);
      mxfp8_mma_m16n8k32_acc<2>(d0_1, d1_1, d2_1, d3_1, wa0, wa1, wa2, wa3,
          valid1 ? ap1[16 + tid_g] : 0u, valid1 ? ap1[20 + tid_g] : 0u, sfa, sfb1);
    }
    {
      const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(w0 + 96);
      const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(w1 + 96);
      const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(w0 + 112);
      const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(w1 + 112);
      mxfp8_mma_m16n8k32_acc<3>(d0_0, d1_0, d2_0, d3_0, wa0, wa1, wa2, wa3,
          valid0 ? ap0[24 + tid_g] : 0u, valid0 ? ap0[28 + tid_g] : 0u, sfa, sfb0);
      mxfp8_mma_m16n8k32_acc<3>(d0_1, d1_1, d2_1, d3_1, wa0, wa1, wa2, wa3,
          valid1 ? ap1[24 + tid_g] : 0u, valid1 ? ap1[28 + tid_g] : 0u, sfa, sfb1);
    }
  }

  __syncthreads();
  /* Transposed SMEM layout [warp][t][r] -> 100% coalesced 32-byte BF16 stores across r=0..15! */
  float* red = reinterpret_cast<float*>(smem_w);
  float* my_red = red + warp * 256;
  my_red[(tid_g * 2 + 0) * 16 + groupID] = d0_0;
  my_red[(tid_g * 2 + 1) * 16 + groupID] = d1_0;
  my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2_0;
  my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3_0;
  my_red[(8 + tid_g * 2 + 0) * 16 + groupID] = d0_1;
  my_red[(8 + tid_g * 2 + 1) * 16 + groupID] = d1_1;
  my_red[(8 + tid_g * 2 + 0) * 16 + groupID + 8] = d2_1;
  my_red[(8 + tid_g * 2 + 1) * 16 + groupID + 8] = d3_1;
  __syncthreads();

  const int32_t out_cnt = m_rem * 16;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
    const int32_t t = idx >> 4;
    const int32_t r = idx & 15;
    const int32_t gr = n0 + r;
    const int32_t gm = m0 + t;
    if (gr < n) {
      float sum = 0.0f;
      if constexpr (kSplitK == 2) {
        sum = red[idx] + red[256 + idx];
      } else if constexpr (kSplitK == 4) {
        sum = (red[idx] + red[256 + idx]) + (red[512 + idx] + red[768 + idx]);
      }
      const float eff_s = __fmul_rn(alpha, __ldg(b_row_scales + gr));
      float val = __fmul_rn(eff_s, sum);
      const size_t out_idx = static_cast<size_t>(gm) * n + gr;
      if (beta != 0.0f) val = fmaf(beta, __bfloat162float(d_out[out_idx]), val);
      if (bias != nullptr) {
        const __nv_bfloat16* bptr = bias;
        asm volatile("" : "+l"(bptr));
        val += __bfloat162float(__ldg(bptr + gr));
      }
      d_out[out_idx] = __float2bfloat16_rn(val);
    }
  }
}

template <int kSplitK>
__launch_bounds__(kSplitK * 32, 4)
__global__ void gemm_mxfp8_decode_dual_cpasync_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b1_fp8,
    const float* __restrict__ b1_scales,
    int32_t n1,
    int32_t blocks1,
    __nv_bfloat16* __restrict__ d1_out,
    const uint8_t* __restrict__ b2_fp8,
    const float* __restrict__ b2_scales,
    int32_t n2,
    __nv_bfloat16* __restrict__ d2_out,
    int32_t m,
    int32_t k) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const bool is_second = (bx >= blocks1);
  const int32_t blk_local = is_second ? (bx - blocks1) : bx;
  const uint8_t* b_fp8 = is_second ? b2_fp8 : b1_fp8;
  const float* b_row_scales = is_second ? b2_scales : b1_scales;
  const int32_t n = is_second ? n2 : n1;
  __nv_bfloat16* d_out = is_second ? d2_out : d1_out;

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = blk_local * 16;
  if (n0 >= n) return;

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kSplitK * 2 * kStageBytes];
  uint8_t* my_sw0 = smem_w + warp * (2 * kStageBytes);

  const int32_t k_chunks = k >> 7;
  const int32_t c_per_w = (k_chunks + kSplitK - 1) / kSplitK;
  const int32_t c_beg = warp * c_per_w;
  const int32_t c_end = min(k_chunks, c_beg + c_per_w);
  const int32_t k_blk32 = k >> 5;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const bool valid_tok = (groupID < m);
  const uint8_t* a_tok = a_fp8 + static_cast<size_t>(valid_tok ? groupID : 0) * k + tid_g * 4;
  const uint8_t* a_sc = a_ue8m0 + static_cast<size_t>(valid_tok ? groupID : 0) * k_blk32;
  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_sw0 + stage * kStageBytes;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int32_t r = ri * 4 + load_r;
      const int32_t gr = n0 + r;
      if (gr < n) {
        mxfp8_cp_async_cg_16(dst + r * kPadded + load_u4 * 16,
                             b_fp8 + static_cast<size_t>(gr) * k + k0 + load_u4 * 16);
      }
    }
    mxfp8_cp_async_commit();
  };

  if (c_beg < c_end) issue_w(0, c_beg);
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int stage = (c - c_beg) & 1;
    const bool has_next = (c + 1 < c_end);
    if (has_next) issue_w(stage ^ 1, c + 1);

    const uint32_t sfb = (valid_tok && tid_g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(a_sc + c * 4)) : 0u;
    const uint8_t* ap = a_tok + (c << 7);
    const uint32_t b0_0 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 0)) : 0u;
    const uint32_t b1_0 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 16)) : 0u;
    const uint32_t b0_1 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 32)) : 0u;
    const uint32_t b1_1 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 48)) : 0u;
    const uint32_t b0_2 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 64)) : 0u;
    const uint32_t b1_2 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 80)) : 0u;
    const uint32_t b0_3 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 96)) : 0u;
    const uint32_t b1_3 = valid_tok ? __ldg(reinterpret_cast<const uint32_t*>(ap + 112)) : 0u;

    if (has_next) mxfp8_cp_async_wait<1>(); else mxfp8_cp_async_wait<0>();
    __syncwarp();

    const uint8_t* sw = my_sw0 + stage * kStageBytes;
    const uint8_t* w0 = sw + groupID * kPadded + tid_g * 4;
    const uint8_t* w1 = sw + (groupID + 8) * kPadded + tid_g * 4;
    constexpr uint32_t sfa = 0x7F7F7F7Fu;
    mxfp8_mma_m16n8k32_acc<0>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 0), *reinterpret_cast<const uint32_t*>(w1 + 0),
        *reinterpret_cast<const uint32_t*>(w0 + 16), *reinterpret_cast<const uint32_t*>(w1 + 16),
        b0_0, b1_0, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<1>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 32), *reinterpret_cast<const uint32_t*>(w1 + 32),
        *reinterpret_cast<const uint32_t*>(w0 + 48), *reinterpret_cast<const uint32_t*>(w1 + 48),
        b0_1, b1_1, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<2>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 64), *reinterpret_cast<const uint32_t*>(w1 + 64),
        *reinterpret_cast<const uint32_t*>(w0 + 80), *reinterpret_cast<const uint32_t*>(w1 + 80),
        b0_2, b1_2, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<3>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 96), *reinterpret_cast<const uint32_t*>(w1 + 96),
        *reinterpret_cast<const uint32_t*>(w0 + 112), *reinterpret_cast<const uint32_t*>(w1 + 112),
        b0_3, b1_3, sfa, sfb);
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(smem_w);
  float* my_red = red + warp * 128;
  my_red[(tid_g * 2 + 0) * 16 + groupID] = d0;
  my_red[(tid_g * 2 + 1) * 16 + groupID] = d1;
  my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2;
  my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3;
  __syncthreads();

  const int32_t out_cnt = m * 16;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
    const int32_t t = idx >> 4;
    const int32_t r = idx & 15;
    const int32_t gr = n0 + r;
    if (gr < n) {
      float sum = 0.0f;
      if constexpr (kSplitK == 2) {
        sum = red[idx] + red[128 + idx];
      } else if constexpr (kSplitK == 4) {
        sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
      }
      d_out[static_cast<size_t>(t) * n + gr] = __float2bfloat16_rn(__fmul_rn(__ldg(b_row_scales + gr), sum));
    }
  }
}

/* Multi-CTA Grid-Split-K MXFP8 Decode GEMM for Small-N Large-K (e.g. HC down+inj [260, 8192] x 81/step!).
 * kGridSplitK=16, kSplitK=1 launches 17 x 16 = 272 single-warp CTAs (0 __syncthreads(), 100% SM120 saturation!). */
template <int kGridSplitK, int kSplitK>
__launch_bounds__(kSplitK * 32, (kSplitK == 1 ? 8 : 4))
__global__ void gemm_mxfp8_decode_grid_splitk_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_ue8m0,
    const uint8_t* __restrict__ b_fp8,
    int32_t m,
    int32_t n,
    int32_t k,
    float* __restrict__ partial_f32) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t gz = static_cast<int32_t>(blockIdx.y);
  const int32_t m0 = static_cast<int32_t>(blockIdx.z) * 8;
  if (n0 >= n || gz >= kGridSplitK || m0 >= m) return;

  constexpr int32_t kPadded = 144;
  constexpr int32_t kStageBytes = 16 * kPadded;
  __shared__ alignas(16) uint8_t smem_w[kSplitK * 2 * kStageBytes];
  __shared__ alignas(16) uint32_t smem_a[kSplitK][8][32];
  uint8_t* my_sw0 = smem_w + warp * (2 * kStageBytes);
  uint32_t (*my_sa)[32] = smem_a[warp];

  const int32_t k_chunks = k >> 7;
  const int32_t total_warps = kGridSplitK * kSplitK;
  const int32_t global_w = gz * kSplitK + warp;
  const int32_t c_per_w = (k_chunks + total_warps - 1) / total_warps;
  const int32_t c_beg = global_w * c_per_w;
  const int32_t c_end = min(k_chunks, c_beg + c_per_w);
  const int32_t k_blk32 = k >> 5;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int32_t tm = m0 + groupID;
  const bool valid_tok = (tm < m);
  const uint8_t* a_sc = a_ue8m0 + static_cast<size_t>(valid_tok ? tm : 0) * k_blk32;
  const int32_t load_r = lane >> 3;
  const int32_t load_u4 = lane & 7;
  const int32_t m_rem = min(8, m - m0);

  auto issue_w = [&](int stage, int32_t c) {
    uint8_t* dst = my_sw0 + stage * kStageBytes;
    const int32_t k0 = c << 7;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int32_t r = ri * 4 + load_r;
      const int32_t gr = n0 + r;
      if (gr < n) {
        mxfp8_cp_async_cg_16(dst + r * kPadded + load_u4 * 16,
                             b_fp8 + static_cast<size_t>(gr) * k + k0 + load_u4 * 16);
      }
    }
    mxfp8_cp_async_commit();
  };

  if (c_beg < c_end) issue_w(0, c_beg);
  for (int32_t c = c_beg; c < c_end; ++c) {
    const int stage = (c - c_beg) & 1;
    const bool has_next = (c + 1 < c_end);
    if (has_next) issue_w(stage ^ 1, c + 1);

    const uint32_t sfb = (valid_tok && tid_g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(a_sc + c * 4)) : 0u;
    const int32_t k0 = c << 7;
    if (load_r < m_rem) {
      reinterpret_cast<uint4*>(my_sa[load_r])[load_u4] =
          __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(m0 + load_r) * k + k0) + load_u4);
    }
    if (load_r + 4 < m_rem) {
      reinterpret_cast<uint4*>(my_sa[load_r + 4])[load_u4] =
          __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(m0 + load_r + 4) * k + k0) + load_u4);
    }

    if (has_next) mxfp8_cp_async_wait<1>(); else mxfp8_cp_async_wait<0>();
    __syncwarp();

    const uint8_t* sw = my_sw0 + stage * kStageBytes;
    const uint8_t* w0 = sw + groupID * kPadded + tid_g * 4;
    const uint8_t* w1 = sw + (groupID + 8) * kPadded + tid_g * 4;
    const uint32_t* ap = my_sa[valid_tok ? groupID : 0];
    constexpr uint32_t sfa = 0x7F7F7F7Fu;
    mxfp8_mma_m16n8k32_acc<0>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 0), *reinterpret_cast<const uint32_t*>(w1 + 0),
        *reinterpret_cast<const uint32_t*>(w0 + 16), *reinterpret_cast<const uint32_t*>(w1 + 16),
        valid_tok ? ap[tid_g] : 0u, valid_tok ? ap[4 + tid_g] : 0u, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<1>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 32), *reinterpret_cast<const uint32_t*>(w1 + 32),
        *reinterpret_cast<const uint32_t*>(w0 + 48), *reinterpret_cast<const uint32_t*>(w1 + 48),
        valid_tok ? ap[8 + tid_g] : 0u, valid_tok ? ap[12 + tid_g] : 0u, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<2>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 64), *reinterpret_cast<const uint32_t*>(w1 + 64),
        *reinterpret_cast<const uint32_t*>(w0 + 80), *reinterpret_cast<const uint32_t*>(w1 + 80),
        valid_tok ? ap[16 + tid_g] : 0u, valid_tok ? ap[20 + tid_g] : 0u, sfa, sfb);
    mxfp8_mma_m16n8k32_acc<3>(d0, d1, d2, d3,
        *reinterpret_cast<const uint32_t*>(w0 + 96), *reinterpret_cast<const uint32_t*>(w1 + 96),
        *reinterpret_cast<const uint32_t*>(w0 + 112), *reinterpret_cast<const uint32_t*>(w1 + 112),
        valid_tok ? ap[24 + tid_g] : 0u, valid_tok ? ap[28 + tid_g] : 0u, sfa, sfb);
  }

  if constexpr (kSplitK > 1) __syncthreads(); else __syncwarp();
  float* red = reinterpret_cast<float*>(smem_w);
  float* my_red = red + warp * 128;
  my_red[(tid_g * 2 + 0) * 16 + groupID] = d0;
  my_red[(tid_g * 2 + 1) * 16 + groupID] = d1;
  my_red[(tid_g * 2 + 0) * 16 + groupID + 8] = d2;
  my_red[(tid_g * 2 + 1) * 16 + groupID + 8] = d3;
  if constexpr (kSplitK > 1) __syncthreads(); else __syncwarp();

  const size_t z_off = static_cast<size_t>(gz) * m * n;
  const int32_t out_cnt = m_rem * 16;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < out_cnt; idx += kSplitK * 32) {
    const int32_t t = idx >> 4;
    const int32_t r = idx & 15;
    const int32_t gr = n0 + r;
    const int32_t gm = m0 + t;
    if (gr < n) {
      float sum = red[idx];
      if constexpr (kSplitK == 2) {
        sum = red[idx] + red[128 + idx];
      } else if constexpr (kSplitK == 4) {
        sum = (red[idx] + red[128 + idx]) + (red[256 + idx] + red[384 + idx]);
      }
      partial_f32[z_off + static_cast<size_t>(gm) * n + gr] = sum;
    }
  }
}

template <int kGridSplitK>
__launch_bounds__(256)
__global__ void gemm_mxfp8_decode_grid_splitk_reduce_kernel(
    const float* __restrict__ partial_f32,
    const float* __restrict__ b_row_scales,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    float alpha,
    float beta,
    __nv_bfloat16* __restrict__ d_out) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t total = m * n;
  if (idx >= total) return;
  const int32_t gr = idx % n;
  float s0 = partial_f32[idx] + partial_f32[total + idx];
  float s1 = partial_f32[2 * total + idx] + partial_f32[3 * total + idx];
  float sum = s0 + s1;
  if constexpr (kGridSplitK >= 8) {
    float s2 = partial_f32[4 * total + idx] + partial_f32[5 * total + idx];
    float s3 = partial_f32[6 * total + idx] + partial_f32[7 * total + idx];
    sum += (s2 + s3);
  }
  if constexpr (kGridSplitK == 16) {
    float s4 = partial_f32[8 * total + idx] + partial_f32[9 * total + idx];
    float s5 = partial_f32[10 * total + idx] + partial_f32[11 * total + idx];
    float s6 = partial_f32[12 * total + idx] + partial_f32[13 * total + idx];
    float s7 = partial_f32[14 * total + idx] + partial_f32[15 * total + idx];
    sum += ((s4 + s5) + (s6 + s7));
  }
  const float eff_s = __fmul_rn(alpha, __ldg(b_row_scales + gr));
  float val = __fmul_rn(eff_s, sum);
  if (beta != 0.0f) val = fmaf(beta, __bfloat162float(d_out[idx]), val);
  if (bias != nullptr) {
    const __nv_bfloat16* bptr = bias;
    asm volatile("" : "+l"(bptr));
    val += __bfloat162float(__ldg(bptr + gr));
  }
  d_out[idx] = __float2bfloat16_rn(val);
}

struct Mxfp8SplitkScratch {
  std::mutex mu;
  float* d_buf = nullptr;
  size_t cap = 0;

  float* ensure(size_t elems) {
    std::lock_guard<std::mutex> lk(mu);
    if (elems > cap) {
      if (d_buf) cudaFree(d_buf);
      d_buf = nullptr;
      const size_t alloc_e = std::max<size_t>(elems, 16u * 32u * 512u);
      if (cudaMalloc(&d_buf, alloc_e * sizeof(float)) != cudaSuccess) {
        cap = 0;
        clear_cuda_err();
        return nullptr;
      }
      cap = alloc_e;
    }
    return d_buf;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    if (d_buf) cudaFree(d_buf);
    d_buf = nullptr;
    cap = 0;
    clear_cuda_err();
  }
};

Mxfp8SplitkScratch& mxfp8_splitk_scratch() {
  static Mxfp8SplitkScratch s;
  return s;
}

float* ensure_mxfp8_grid_splitk_buf(size_t elems) {
  return mxfp8_splitk_scratch().ensure(elems);
}

}  // namespace

namespace loom_kernel_cuda {

void release_mxfp8_decode_gemm_scratch() {
  mxfp8_splitk_scratch().release();
}

}  // namespace loom_kernel_cuda

extern "C" {

int32_t loom_cuda_has_sm120_mxfp8(void) {
  if (!loom::kernels::kernel_knob_bool(loom::kernels::KernelKnob::kSm120Mxfp8Decode)) {
    return 0;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  static std::mutex mu;
  static int8_t cached[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                              -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (dev < 32 && cached[dev] >= 0) return cached[dev];
  cudaDeviceProp prop{};
  const int res = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 12) ? 1 : 0;
  if (dev < 32) {
    std::lock_guard<std::mutex> lk(mu);
    cached[dev] = static_cast<int8_t>(res);
  }
  return res;
}

int32_t loom_cuda_quantize_bf16_to_mxfp8(
    void* stream,
    const void* a_bf16,
    int32_t m,
    int32_t k,
    void* out_fp8_u8,
    void* out_ue8m0_u8) {
  if (m < 0 || k <= 0 || (k & 31) != 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !out_fp8_u8 || !out_ue8m0_u8) return -1;
  const int32_t total_blks = m * (k >> 5);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(out_fp8_u8) & 7u) == 0u) {
    const uint32_t grid = static_cast<uint32_t>((total_blks + 63) / 64);
    quantize_bf16_to_mxfp8_vec8_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16), m, k,
        static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  } else {
    const uint32_t grid = static_cast<uint32_t>((total_blks + 1) / 2);
    quantize_bf16_to_mxfp8_kernel<<<grid, 64, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16), m, k,
        static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_gemm_mxfp8_decode_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    const void* bias_bf16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (m > 32 || (k & 127) != 0 || !a_fp8_u8 || !a_ue8m0_u8 || !b_fp8_u8 || !b_row_scales_f32 || !d_bf16) {
    return -1;
  }
  const uint32_t blocks = static_cast<uint32_t>((n + 15) / 16);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (n <= 512 && k >= 4096) {
    float* d_part = ensure_mxfp8_grid_splitk_buf(static_cast<size_t>(16) * m * n);
    if (d_part) {
      dim3 grid(blocks, 16u, static_cast<uint32_t>((m + 7) / 8));
      gemm_mxfp8_decode_grid_splitk_kernel<16, 1><<<grid, 32, 0, cu_stream>>>(
          static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
          static_cast<const uint8_t*>(b_fp8_u8), m, n, k, d_part);
      const uint32_t rblocks = static_cast<uint32_t>((m * n + 255) / 256);
      gemm_mxfp8_decode_grid_splitk_reduce_kernel<16><<<rblocks, 256, 0, cu_stream>>>(
          d_part, b_row_scales_f32, static_cast<const __nv_bfloat16*>(bias_bf16_opt),
          m, n, alpha, beta, static_cast<__nv_bfloat16*>(d_bf16));
      cudaError_t err = cudaGetLastError();
      return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
    }
  }
  if (m > 8) {
    dim3 grid(blocks, static_cast<uint32_t>((m + 15) / 16));
    if (n > 2048 || k < 512) {
      gemm_mxfp8_decode_m16_cpasync_kernel<2><<<grid, 64, 0, cu_stream>>>(
          static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
          static_cast<const uint8_t*>(b_fp8_u8), b_row_scales_f32,
          static_cast<const __nv_bfloat16*>(bias_bf16_opt),
          m, n, k, alpha, beta, static_cast<__nv_bfloat16*>(d_bf16));
    } else {
      gemm_mxfp8_decode_m16_cpasync_kernel<4><<<grid, 128, 0, cu_stream>>>(
          static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
          static_cast<const uint8_t*>(b_fp8_u8), b_row_scales_f32,
          static_cast<const __nv_bfloat16*>(bias_bf16_opt),
          m, n, k, alpha, beta, static_cast<__nv_bfloat16*>(d_bf16));
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }
  if (n > 2048 || k < 512) {
    gemm_mxfp8_decode_cpasync_kernel<2><<<blocks, 64, 0, cu_stream>>>(
        static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
        static_cast<const uint8_t*>(b_fp8_u8), b_row_scales_f32,
        static_cast<const __nv_bfloat16*>(bias_bf16_opt),
        m, n, k, alpha, beta, static_cast<__nv_bfloat16*>(d_bf16));
  } else {
    gemm_mxfp8_decode_cpasync_kernel<4><<<blocks, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
        static_cast<const uint8_t*>(b_fp8_u8), b_row_scales_f32,
        static_cast<const __nv_bfloat16*>(bias_bf16_opt),
        m, n, k, alpha, beta, static_cast<__nv_bfloat16*>(d_bf16));
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_gemm_mxfp8_decode_dual_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b1_fp8_u8,
    const float* b1_row_scales_f32,
    int32_t n1,
    void* d1_bf16,
    const void* b2_fp8_u8,
    const float* b2_row_scales_f32,
    int32_t n2,
    void* d2_bf16,
    int32_t m,
    int32_t k) {
  if (m < 0 || n1 <= 0 || n2 <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (m > 8 || (k & 127) != 0 || !a_fp8_u8 || !a_ue8m0_u8 ||
      !b1_fp8_u8 || !b1_row_scales_f32 || !d1_bf16 ||
      !b2_fp8_u8 || !b2_row_scales_f32 || !d2_bf16) {
    return -1;
  }
  const int32_t blocks1 = (n1 + 15) / 16;
  const int32_t blocks2 = (n2 + 15) / 16;
  const uint32_t total_blocks = static_cast<uint32_t>(blocks1 + blocks2);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (total_blocks >= 160u) {
    gemm_mxfp8_decode_dual_cpasync_kernel<2><<<total_blocks, 64, 0, cu_stream>>>(
        static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
        static_cast<const uint8_t*>(b1_fp8_u8), b1_row_scales_f32, n1, blocks1,
        static_cast<__nv_bfloat16*>(d1_bf16),
        static_cast<const uint8_t*>(b2_fp8_u8), b2_row_scales_f32, n2,
        static_cast<__nv_bfloat16*>(d2_bf16), m, k);
  } else {
    gemm_mxfp8_decode_dual_cpasync_kernel<4><<<total_blocks, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
        static_cast<const uint8_t*>(b1_fp8_u8), b1_row_scales_f32, n1, blocks1,
        static_cast<__nv_bfloat16*>(d1_bf16),
        static_cast<const uint8_t*>(b2_fp8_u8), b2_row_scales_f32, n2,
        static_cast<__nv_bfloat16*>(d2_bf16), m, k);
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_gemm_mxfp8_decode_grid_splitk16_partial(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b_fp8_u8,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_partial_f32) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (m > 32 || (k & 127) != 0 || !a_fp8_u8 || !a_ue8m0_u8 || !b_fp8_u8 || !out_partial_f32) {
    return -1;
  }
  const uint32_t blocks = static_cast<uint32_t>((n + 15) / 16);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  dim3 grid(blocks, 16u, static_cast<uint32_t>((m + 7) / 8));
  gemm_mxfp8_decode_grid_splitk_kernel<16, 1><<<grid, 32, 0, cu_stream>>>(
      static_cast<const uint8_t*>(a_fp8_u8), static_cast<const uint8_t*>(a_ue8m0_u8),
      static_cast<const uint8_t*>(b_fp8_u8), m, n, k, out_partial_f32);
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // extern "C"
