/*
 * Loom Native SM120/SM89 Block-Wise (128x128) FP8 E4M3 GEMM Kernels
 *
 * Supports native compressed-tensors `float-quantized` 128x128 block-scaled weights:
 *   - B: uint8_t (F8_E4M3FN) [N, K] row-major
 *   - B_scales: BF16 [ceil(N/128), ceil(K/128)] row-major (multiplicative: w = fp8 * scale)
 *   - A: BF16 [M, K] row-major
 *   - D: BF16 or FP32 [M, N] row-major
 *
 * Design invariants:
 *   - 1 <= M <= 8: 128 threads/block, 2 adjacent rows/warp, including long-K output projections.
 *     The first row is even, so both rows share the same 128-row scale block (bn = row0 >> 7),
 *     and each uint4 load (16 FP8 weights) ALWAYS lies inside a single 128-col scale block (bk = kv >> 3).
 *   - Identical K-reduction, FMA order, and epilogue across M=1..8 -> 100% 0-ULP M-invariant!
 *   - No scratch or host synchronization during CUDA Graph capture.
 *   - M > 8: fast vectorized dequant to BF16 + cuBLAS BF16 TensorCore GEMM when scratch is provided,
 *     or scratch-free M-chunk-8 fallback using the exact small-M kernel.
 */
#include "../common/cuda_utils.cuh"

using namespace loom_kernel_cuda;

namespace {

__launch_bounds__(256)
__global__ void dequant_fp8_block128_to_bf16_vec_kernel(
    const uint8_t* __restrict__ src_fp8,
    const __nv_bfloat16* __restrict__ block_scales_bf16,
    int32_t n,
    int32_t k,
    int32_t scale_k_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= n) return;

  const __nv_bfloat16* s_row = block_scales_bf16 + static_cast<size_t>(row >> 7) * scale_k_dim;
  const int32_t k_vec = k >> 4; /* 16 FP8 -> 16 BF16 */
  const uint4* src_v = reinterpret_cast<const uint4*>(src_fp8 + static_cast<size_t>(row) * k);
  uint4* dst_v = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * k);

#pragma unroll 2
  for (int32_t kv = lane; kv < k_vec; kv += 32) {
    const float scale = __bfloat162float(__ldg(s_row + (kv >> 3)));
    const uint4 q = __ldg(src_v + kv);
    const float2 p0 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.x));
    const float2 p1 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.x >> 16));
    const float2 p2 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.y));
    const float2 p3 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.y >> 16));
    const float2 p4 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.z));
    const float2 p5 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.z >> 16));
    const float2 p6 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.w));
    const float2 p7 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q.w >> 16));

    uint4 o0, o1;
    o0.x = pack_float2_bf16x2_u32(p0.x * scale, p0.y * scale);
    o0.y = pack_float2_bf16x2_u32(p1.x * scale, p1.y * scale);
    o0.z = pack_float2_bf16x2_u32(p2.x * scale, p2.y * scale);
    o0.w = pack_float2_bf16x2_u32(p3.x * scale, p3.y * scale);
    o1.x = pack_float2_bf16x2_u32(p4.x * scale, p4.y * scale);
    o1.y = pack_float2_bf16x2_u32(p5.x * scale, p5.y * scale);
    o1.z = pack_float2_bf16x2_u32(p6.x * scale, p6.y * scale);
    o1.w = pack_float2_bf16x2_u32(p7.x * scale, p7.y * scale);
    dst_v[kv * 2] = o0;
    dst_v[kv * 2 + 1] = o1;
  }
}

__global__ void dequant_fp8_block128_to_bf16_generic_kernel(
    const uint8_t* __restrict__ src_fp8,
    const __nv_bfloat16* __restrict__ block_scales_bf16,
    int32_t n,
    int32_t k,
    int32_t scale_k_dim,
    __nv_bfloat16* __restrict__ out_bf16) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(n) * k;
  if (idx >= total) return;
  const int32_t row = static_cast<int32_t>(idx / k);
  const int32_t col = static_cast<int32_t>(idx - static_cast<size_t>(row) * k);
  const float scale = __bfloat162float(block_scales_bf16[static_cast<size_t>(row >> 7) * scale_k_dim + (col >> 7)]);
  out_bf16[idx] = __float2bfloat16_rn(decode_fp8_e4m3_signed(src_fp8[idx]) * scale);
}

template <int kM, bool kOutF32>
__launch_bounds__(128, (kM <= 5 ? 6 : 4))
__global__ void gemm_fp8_block128_small_m_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __nv_bfloat16* __restrict__ b_block_scales,
    const __nv_bfloat16* __restrict__ bias,
    int32_t n,
    int32_t k,
    int32_t scale_k_dim,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= n) return;
  const int32_t row1 = row0 + 1;
  const bool has_r1 = row1 < n;

  float acc0[kM];
  float acc1[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }

  const int32_t k_vec = k >> 4;       /* 16 FP8 weights per uint4 */
  const int32_t a_stride_u4 = k >> 3; /* 8 BF16 activations per uint4 */
  const uint4* b_v0 = reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row0) * k);
  const uint4* b_v1 = has_r1 ? reinterpret_cast<const uint4*>(b_fp8 + static_cast<size_t>(row1) * k) : b_v0;
  const uint4* a_v_base = reinterpret_cast<const uint4*>(a);
  /* Paired rows always share a scale block. */
  const __nv_bfloat16* s_row = b_block_scales + static_cast<size_t>(row0 >> 7) * scale_k_dim;

  for (int32_t kv = lane; kv < k_vec; kv += 32) {
    const uint4 bv0 = __ldg(b_v0 + kv);
    const uint4 bv1 = __ldg(b_v1 + kv);  // alias row 0 for an odd tail, outside the hot-loop predicate
    const float bs = __bfloat162float(__ldg(s_row + (kv >> 3)));
    const int32_t ak0 = kv << 1;

    /* Half 0: 8 FP8 weights per row */
    const float2 r0_b0 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.x));
    const float2 r0_b1 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.x >> 16));
    const float2 r0_b2 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.y));
    const float2 r0_b3 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.y >> 16));
    const float2 r1_b0 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.x));
    const float2 r1_b1 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.x >> 16));
    const float2 r1_b2 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.y));
    const float2 r1_b3 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.y >> 16));
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 av = __ldg(a_v_base + static_cast<size_t>(t) * a_stride_u4 + ak0);
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      const float2 a2 = unpack_bf16x2_u32(av.z);
      const float2 a3 = unpack_bf16x2_u32(av.w);
      float p0 = 0.0f;
      float p1 = 0.0f;
      p0 = fmaf(a0.x, r0_b0.x, p0); p1 = fmaf(a0.x, r1_b0.x, p1);
      p0 = fmaf(a0.y, r0_b0.y, p0); p1 = fmaf(a0.y, r1_b0.y, p1);
      p0 = fmaf(a1.x, r0_b1.x, p0); p1 = fmaf(a1.x, r1_b1.x, p1);
      p0 = fmaf(a1.y, r0_b1.y, p0); p1 = fmaf(a1.y, r1_b1.y, p1);
      p0 = fmaf(a2.x, r0_b2.x, p0); p1 = fmaf(a2.x, r1_b2.x, p1);
      p0 = fmaf(a2.y, r0_b2.y, p0); p1 = fmaf(a2.y, r1_b2.y, p1);
      p0 = fmaf(a3.x, r0_b3.x, p0); p1 = fmaf(a3.x, r1_b3.x, p1);
      p0 = fmaf(a3.y, r0_b3.y, p0); p1 = fmaf(a3.y, r1_b3.y, p1);
      acc0[t] = fmaf(p0, bs, acc0[t]);
      acc1[t] = fmaf(p1, bs, acc1[t]);
    }

    /* Half 1: 8 FP8 weights per row */
    const float2 r0_b4 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.z));
    const float2 r0_b5 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.z >> 16));
    const float2 r0_b6 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.w));
    const float2 r0_b7 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv0.w >> 16));
    const float2 r1_b4 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.z));
    const float2 r1_b5 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.z >> 16));
    const float2 r1_b6 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.w));
    const float2 r1_b7 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(bv1.w >> 16));
    const int32_t ak1 = ak0 + 1;
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 av = __ldg(a_v_base + static_cast<size_t>(t) * a_stride_u4 + ak1);
      const float2 a0 = unpack_bf16x2_u32(av.x);
      const float2 a1 = unpack_bf16x2_u32(av.y);
      const float2 a2 = unpack_bf16x2_u32(av.z);
      const float2 a3 = unpack_bf16x2_u32(av.w);
      float p0 = 0.0f;
      float p1 = 0.0f;
      p0 = fmaf(a0.x, r0_b4.x, p0); p1 = fmaf(a0.x, r1_b4.x, p1);
      p0 = fmaf(a0.y, r0_b4.y, p0); p1 = fmaf(a0.y, r1_b4.y, p1);
      p0 = fmaf(a1.x, r0_b5.x, p0); p1 = fmaf(a1.x, r1_b5.x, p1);
      p0 = fmaf(a1.y, r0_b5.y, p0); p1 = fmaf(a1.y, r1_b5.y, p1);
      p0 = fmaf(a2.x, r0_b6.x, p0); p1 = fmaf(a2.x, r1_b6.x, p1);
      p0 = fmaf(a2.y, r0_b6.y, p0); p1 = fmaf(a2.y, r1_b6.y, p1);
      p0 = fmaf(a3.x, r0_b7.x, p0); p1 = fmaf(a3.x, r1_b7.x, p1);
      p0 = fmaf(a3.y, r0_b7.y, p0); p1 = fmaf(a3.y, r1_b7.y, p1);
      acc0[t] = fmaf(p0, bs, acc0[t]);
      acc1[t] = fmaf(p1, bs, acc1[t]);
    }
  }

  const float b0 = (lane == 0 && bias != nullptr) ? __bfloat162float(__ldg(bias + row0)) : 0.0f;
  const float b1 = (lane == 0 && bias != nullptr && has_r1) ? __bfloat162float(__ldg(bias + row1)) : 0.0f;

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float s0 = warp_reduce_sum(acc0[t]);
    const float s1 = has_r1 ? warp_reduce_sum(acc1[t]) : 0.0f;
    if (lane == 0) {
      const size_t idx0 = static_cast<size_t>(t) * n + row0;
      if constexpr (kOutF32) {
        auto* dst = static_cast<float*>(d_out);
        float v0 = __fmul_rn(alpha, s0) + b0;
        if (beta != 0.0f) v0 = fmaf(beta, dst[idx0], v0);
        dst[idx0] = v0;
        if (has_r1) {
          float v1 = __fmul_rn(alpha, s1) + b1;
          if (beta != 0.0f) v1 = fmaf(beta, dst[idx0 + 1], v1);
          dst[idx0 + 1] = v1;
        }
      } else {
        auto* dst = static_cast<__nv_bfloat16*>(d_out);
        float v0 = __fmul_rn(alpha, s0) + b0;
        if (beta != 0.0f) v0 = fmaf(beta, __bfloat162float(dst[idx0]), v0);
        dst[idx0] = __float2bfloat16_rn(v0);
        if (has_r1) {
          float v1 = __fmul_rn(alpha, s1) + b1;
          if (beta != 0.0f) v1 = fmaf(beta, __bfloat162float(dst[idx0 + 1]), v1);
          dst[idx0 + 1] = __float2bfloat16_rn(v1);
        }
      }
    }
  }
}

template <bool kOutF32>
__global__ void gemm_fp8_block128_generic_kernel(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b_fp8,
    const __nv_bfloat16* __restrict__ b_block_scales,
    const __nv_bfloat16* __restrict__ bias,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t scale_k_dim,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (row >= n || tok >= m) return;

  const __nv_bfloat16* ar = a + static_cast<size_t>(tok) * k;
  const uint8_t* br = b_fp8 + static_cast<size_t>(row) * k;
  const __nv_bfloat16* sr = b_block_scales + static_cast<size_t>(row >> 7) * scale_k_dim;
  float acc = 0.0f;
  for (int32_t bk = 0; bk < scale_k_dim; ++bk) {
    const float bs = __bfloat162float(sr[bk]);
    const int32_t k0 = bk << 7;
    const int32_t k1 = (k0 + 128 < k) ? (k0 + 128) : k;
    float p = 0.0f;
    for (int32_t j = k0; j < k1; ++j) {
      p = fmaf(__bfloat162float(ar[j]), decode_fp8_e4m3_signed(br[j]), p);
    }
    acc = fmaf(p, bs, acc);
  }
  const float bval = bias ? __bfloat162float(bias[row]) : 0.0f;
  const size_t idx = static_cast<size_t>(tok) * n + row;
  if constexpr (kOutF32) {
    auto* dst = static_cast<float*>(d_out);
    float v = __fmul_rn(alpha, acc) + bval;
    if (beta != 0.0f) v = fmaf(beta, dst[idx], v);
    dst[idx] = v;
  } else {
    auto* dst = static_cast<__nv_bfloat16*>(d_out);
    float v = __fmul_rn(alpha, acc) + bval;
    if (beta != 0.0f) v = fmaf(beta, __bfloat162float(dst[idx]), v);
    dst[idx] = __float2bfloat16_rn(v);
  }
}

template <bool kOutF32>
cudaError_t launch_gemm_fp8_block128_small_m(
    cudaStream_t cu_stream,
    const __nv_bfloat16* a,
    const uint8_t* b_fp8,
    const __nv_bfloat16* b_scales,
    const __nv_bfloat16* bias,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_out) {
  const int32_t scale_k_dim = (k + 127) >> 7;
  const bool vec_ok =
      ((k & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_fp8) & 15ULL) == 0);
  if (!vec_ok) {
    dim3 grid(static_cast<uint32_t>((n + 255) / 256), static_cast<uint32_t>(m), 1);
    gemm_fp8_block128_generic_kernel<kOutF32><<<grid, 256, 0, cu_stream>>>(
        a, b_fp8, b_scales, bias, m, n, k, scale_k_dim, alpha, beta, d_out);
    return cudaGetLastError();
  }
  // Reuse each activation load across both rows even for long-K o_proj.
  const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
  switch (m) {
    case 1: gemm_fp8_block128_small_m_kernel<1, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 2: gemm_fp8_block128_small_m_kernel<2, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 3: gemm_fp8_block128_small_m_kernel<3, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 4: gemm_fp8_block128_small_m_kernel<4, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 5: gemm_fp8_block128_small_m_kernel<5, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 6: gemm_fp8_block128_small_m_kernel<6, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 7: gemm_fp8_block128_small_m_kernel<7, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    case 8: gemm_fp8_block128_small_m_kernel<8, kOutF32><<<blocks, 128, 0, cu_stream>>>(a, b_fp8, b_scales, bias, n, k, scale_k_dim, alpha, beta, d_out); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace

extern "C" {

int32_t loom_cuda_dequant_fp8_block128_to_bf16(
    void* stream,
    const void* src_fp8_u8,
    const void* block_scales_bf16,
    int32_t n,
    int32_t k,
    void* out_bf16) {
  if (n < 0 || k <= 0) return -1;
  if (n == 0) return 0;
  if (!src_fp8_u8 || !block_scales_bf16 || !out_bf16) return -1;

  const int32_t scale_k_dim = (k + 127) >> 7;
  const bool vec_ok =
      ((k & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(src_fp8_u8) & 15ULL) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0);
  if (vec_ok) {
    const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
    dequant_fp8_block128_to_bf16_vec_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src_fp8_u8),
        static_cast<const __nv_bfloat16*>(block_scales_bf16),
        n, k, scale_k_dim, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    const size_t total = static_cast<size_t>(n) * k;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    dequant_fp8_block128_to_bf16_generic_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src_fp8_u8),
        static_cast<const __nv_bfloat16*>(block_scales_bf16),
        n, k, scale_k_dim, static_cast<__nv_bfloat16*>(out_bf16));
  }
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_gemm_fp8_block128_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_fp8_u8,
    const void* b_block_scales_bf16,
    const void* bias_bf16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16,
    void* dequant_scratch_bf16_opt) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_fp8_u8 || !b_block_scales_bf16 || !d_bf16) return -1;

  if (m <= 8) {
    cudaError_t err = launch_gemm_fp8_block128_small_m<false>(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const uint8_t*>(b_fp8_u8),
        static_cast<const __nv_bfloat16*>(b_block_scales_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16_opt),
        m, n, k, alpha, beta, d_bf16);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  if (dequant_scratch_bf16_opt) {
    const int32_t dq_rc = loom_cuda_dequant_fp8_block128_to_bf16(
        stream, b_fp8_u8, b_block_scales_bf16, n, k, dequant_scratch_bf16_opt);
    if (dq_rc != 0) return dq_rc;
    return loom_cuda_gemm_bf16(
        stream, a_bf16, dequant_scratch_bf16_opt, bias_bf16_opt, m, n, k, alpha, beta, d_bf16);
  }

  /* Scratch-free fallback: tile M in chunks of 8. */
  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16);
  auto* d_ptr = static_cast<__nv_bfloat16*>(d_bf16);
  for (int32_t m0 = 0; m0 < m; m0 += 8) {
    const int32_t chunk = (m - m0 < 8) ? (m - m0) : 8;
    cudaError_t err = launch_gemm_fp8_block128_small_m<false>(
        static_cast<cudaStream_t>(stream),
        a_ptr + static_cast<size_t>(m0) * k,
        static_cast<const uint8_t*>(b_fp8_u8),
        static_cast<const __nv_bfloat16*>(b_block_scales_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16_opt),
        chunk, n, k, alpha, beta, d_ptr + static_cast<size_t>(m0) * n);
    if (err != cudaSuccess) return -static_cast<int32_t>(err);
  }
  return 0;
}

int32_t loom_cuda_gemm_fp8_block128_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_fp8_u8,
    const void* b_block_scales_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    float* d_f32,
    void* dequant_scratch_bf16_opt) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!a_bf16 || !b_fp8_u8 || !b_block_scales_bf16 || !d_f32) return -1;

  if (m <= 8) {
    cudaError_t err = launch_gemm_fp8_block128_small_m<true>(
        static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const uint8_t*>(b_fp8_u8),
        static_cast<const __nv_bfloat16*>(b_block_scales_bf16),
        nullptr, m, n, k, alpha, beta, d_f32);
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  if (dequant_scratch_bf16_opt) {
    const int32_t dq_rc = loom_cuda_dequant_fp8_block128_to_bf16(
        stream, b_fp8_u8, b_block_scales_bf16, n, k, dequant_scratch_bf16_opt);
    if (dq_rc != 0) return dq_rc;
    return loom_cuda_gemm_bf16_f32out(
        stream, a_bf16, dequant_scratch_bf16_opt, m, n, k, alpha, beta, d_f32);
  }

  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16);
  for (int32_t m0 = 0; m0 < m; m0 += 8) {
    const int32_t chunk = (m - m0 < 8) ? (m - m0) : 8;
    cudaError_t err = launch_gemm_fp8_block128_small_m<true>(
        static_cast<cudaStream_t>(stream),
        a_ptr + static_cast<size_t>(m0) * k,
        static_cast<const uint8_t*>(b_fp8_u8),
        static_cast<const __nv_bfloat16*>(b_block_scales_bf16),
        nullptr, chunk, n, k, alpha, beta, d_f32 + static_cast<size_t>(m0) * n);
    if (err != cudaSuccess) return -static_cast<int32_t>(err);
  }
  return 0;
}

}  // extern "C"
