/*
 * Loom Native Packed uint4b8 INT4 Group-128 MoE & Linear Kernels (Hy4.1-Flash W4A8)
 *
 * Weight layout (compressed-tensors `pack-quantized`, symmetric group_size=128):
 *   - W: uint32_t [N, K / 8] packed uint4b8 (8 nibbles along K: q = ((word >> (4*j)) & 0xF) - 8 in [-8, +7])
 *   - S: BF16     [N, K / 128] group-128 multiplicative scales (w_real = q * S[row, k/128])
 *
 * Activation quantization (`emulate_w4a8 = true`):
 *   - Dynamic symmetric per-token FP8 E4M3FN: scale = (amax > 1e-30f) ? (amax / 448.0f) : 1.0f;
 *     quantized E4M3 values (losslessly representable in BF16!) stored unscaled in [-448, +448],
 *     and multiplied by per-token FP32 `scale` at the end of the dot product -> zero subnormal loss
 *     and strict parity with CPU AVX-512-BF16 (`loom_cpu_run_int4_routed_moe_experts`)!
 *
 * Design invariants:
 *   - Portable SM80..SM120 Marlin-style branchless uint4b8 -> half2 (`0x64006400u` - `0x64086408u`) unpack.
 *   - Layer W4A8 distributes tokens over lanes. Independent calls use bounded microtiles.
 *   - Exact identical K-reduction and FMA order across M=1..8 -> 100% 0-ULP speculative verify parity.
 *   - Fast inline __grid_constant__ path for num_experts <= 96 & total_rows <= 128 (zero H2D metadata copy),
 *     with automatic 64-slot pinned-ring fallback for larger batches.
 */
#include "../common/cuda_utils.cuh"
#include <cuda/atomic>

using namespace loom_kernel_cuda;

namespace {

constexpr size_t align16(size_t n) { return (n + 15ULL) & ~15ULL; }
constexpr size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

constexpr int32_t kMaxInlineInt4Experts = LOOM_HY4_INT4_COMPLETION_COUNT;
constexpr int32_t kMaxInlineInt4Rows = 128;

// Keep the common T=1 and small DualBus launches below 1 KiB of
// parameters per kernel. The larger tier still fits the 4 KiB ABI.
template <int E, int R>
struct Int4InlineGuMeta {
  const void* gate_w[E];
  const void* gate_s[E];
  const void* up_w[E];
  const void* up_s[E];
  int16_t row_start[E];
  int16_t m_e[E];
  int16_t row_to_tok[R];
};

template <int E>
struct Int4InlineDnMeta {
  const void* down_w[E];
  const void* down_s[E];
  int16_t row_start[E];
  int16_t m_e[E];
};

template <int R>
struct Int4InlineScatterMeta {
  int16_t offsets[9];  // stable per-token ranges, including empty tokens
  int16_t split[8];    // start of optional second FP64 partial
  int16_t rows[R];
  float row_weights[R];
};

static_assert(sizeof(Int4InlineGuMeta<kMaxInlineInt4Experts, kMaxInlineInt4Rows>) + 128 <= 4096);
static_assert(sizeof(Int4InlineDnMeta<kMaxInlineInt4Experts>) + 128 <= 4096);
static_assert(sizeof(Int4InlineScatterMeta<kMaxInlineInt4Rows>) + 128 <= 4096);

__device__ __forceinline__ float2 unpack_int4b8_pair_f32(uint32_t masked_0_4) {
  const uint32_t raw = masked_0_4 | 0x64006400u;
  __half2 h;
  memcpy(&h, &raw, sizeof(h));
  const __half2 bias = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
  return __half22float2(__hsub2(h, bias));
}

__device__ __forceinline__ float2 dot8_int4b8_bf16_split4(
    float2 v04, float2 v15, float2 v26, float2 v37, uint4 x_u4) {
  const float2 a0 = unpack_bf16x2_u32(x_u4.x);
  const float2 a1 = unpack_bf16x2_u32(x_u4.y);
  const float2 a2 = unpack_bf16x2_u32(x_u4.z);
  const float2 a3 = unpack_bf16x2_u32(x_u4.w);
  float d0 = 0.0f;
  d0 = fmaf(a0.x, v04.x, d0);
  d0 = fmaf(a0.y, v15.x, d0);
  d0 = fmaf(a1.x, v26.x, d0);
  d0 = fmaf(a1.y, v37.x, d0);
  float d1 = 0.0f;
  d1 = fmaf(a2.x, v04.y, d1);
  d1 = fmaf(a2.y, v15.y, d1);
  d1 = fmaf(a3.x, v26.y, d1);
  d1 = fmaf(a3.y, v37.y, d1);
  return make_float2(d0, d1);
}

__device__ __forceinline__ float dot8_int4b8_bf16(
    float2 v04, float2 v15, float2 v26, float2 v37, uint4 x_u4, float init) {
  const float2 a0 = unpack_bf16x2_u32(x_u4.x);
  const float2 a1 = unpack_bf16x2_u32(x_u4.y);
  const float2 a2 = unpack_bf16x2_u32(x_u4.z);
  const float2 a3 = unpack_bf16x2_u32(x_u4.w);
  float d = init;
  d = fmaf(a0.x, v04.x, d);
  d = fmaf(a0.y, v15.x, d);
  d = fmaf(a1.x, v26.x, d);
  d = fmaf(a1.y, v37.x, d);
  d = fmaf(a2.x, v04.y, d);
  d = fmaf(a2.y, v15.y, d);
  d = fmaf(a3.x, v26.y, d);
  d = fmaf(a3.y, v37.y, d);
  return d;
}

__device__ __forceinline__ int32_t dot8_unpacked_w4a8_i32_x512(
    float2 v04, float2 v15, float2 v26, float2 v37,
    float2 a0, float2 a1, float2 a2, float2 a3) {
  /* 8 terms of (FP8 E4M3FN in [-448,448], quantum 2^-9) * (INT4 in [-8,7]):
   * |sum * 512| <= 8 * 448 * 8 * 512 = 14,680,064 < 2^24 -> 100% lossless exact in FP32! */
  float d = 0.0f;
  d = fmaf(a0.x, v04.x, d);
  d = fmaf(a0.y, v15.x, d);
  d = fmaf(a1.x, v26.x, d);
  d = fmaf(a1.y, v37.x, d);
  d = fmaf(a2.x, v04.y, d);
  d = fmaf(a2.y, v15.y, d);
  d = fmaf(a3.x, v26.y, d);
  d = fmaf(a3.y, v37.y, d);
  return __float2int_rn(d * 512.0f);
}

__device__ __forceinline__ double shfl_down_f64_w8(double v, int delta) {
  int lo = __double2loint(v);
  int hi = __double2hiint(v);
  lo = __shfl_down_sync(0xFFFFFFFFu, lo, delta, 8);
  hi = __shfl_down_sync(0xFFFFFFFFu, hi, delta, 8);
  return __hiloint2double(hi, lo);
}

/* Zero-FP64-exp exact BF16->FP64 SiLU LUT lookup (100% bit-identical to CPU std::exp for all 65,536 BF16 values). */
__device__ __forceinline__ float clamped_swiglu_lut_dev(
    __nv_bfloat16 g_bf, float u_f, float limit,
    const double* __restrict__ silu_f64_lut, double silu_at_limit) {
  const float g_f = __bfloat162float(g_bf);
  if (limit > 0.0f) {
    if (u_f > limit) u_f = limit;
    if (u_f < -limit) u_f = -limit;
    if (g_f > limit) {
      return static_cast<float>(silu_at_limit * static_cast<double>(u_f));
    }
  }
  const uint16_t g_bits = __bfloat16_as_ushort(g_bf);
  return static_cast<float>(__ldg(silu_f64_lut + g_bits) * static_cast<double>(u_f));
}

__device__ __forceinline__ float finite_or_zero_f32(float v) {
  return isfinite(v) ? v : 0.0f;
}

__device__ __forceinline__ float quant_scale_clamp_f32(float v, float inv_scale) {
  const float vf = finite_or_zero_f32(v);
  const float p = finite_or_zero_f32(__fmul_rn(vf, inv_scale));
  return fmaxf(-448.0f, fminf(448.0f, p));
}

/* ============================================================================
 * 1. Dynamic Per-Token FP8 E4M3FN Quantization (BF16 lossless unscaled + FP32 scale)
 * ============================================================================ */

template <bool kFoldScale>
__launch_bounds__(256)
__global__ void quant_rows_per_token_fp8_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int32_t num_rows,
    int32_t k,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_scales_f32,
    uint32_t* completion_counts = nullptr) {
  if (completion_counts && blockIdx.x == 0 && threadIdx.x < LOOM_HY4_INT4_COMPLETION_COUNT) {
    completion_counts[threadIdx.x] = 0;
  }
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t k_vec = k >> 3; /* 8 BF16 per uint4 */

  const uint4* src_v = reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(row) * k);
  uint4* dst_v = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * k);

  float amax = 0.0f;
  for (int32_t kv = tid; kv < k_vec; kv += 256) {
    const uint4 xv = __ldg(src_v + kv);
    const float2 p0 = unpack_bf16x2_u32(xv.x);
    const float2 p1 = unpack_bf16x2_u32(xv.y);
    const float2 p2 = unpack_bf16x2_u32(xv.z);
    const float2 p3 = unpack_bf16x2_u32(xv.w);
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p0.x)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p0.y)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p1.x)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p1.y)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p2.x)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p2.y)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p3.x)));
    amax = fmaxf(amax, fabsf(finite_or_zero_f32(p3.y)));
  }

  __shared__ float s_warp_max[8];
  __shared__ float s_scale;
  __shared__ float s_inv_scale;
  amax = warp_reduce_max_f32(amax);
  if (lane == 0) s_warp_max[warp] = amax;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_warp_max[lane] : 0.0f;
    v = warp_reduce_max_f32(v);
    if (lane == 0) {
      const bool nz = (v > 1e-30f);
      const float sc = nz ? __fdiv_rn(v, 448.0f) : 1.0f;
      s_scale = sc;
      s_inv_scale = nz ? __fdiv_rn(448.0f, v) : 0.0f;
      if (out_scales_f32) out_scales_f32[row] = sc;
    }
  }
  __syncthreads();

  const float inv_scale = s_inv_scale;
  const float mul_back = kFoldScale ? s_scale : 1.0f;
  for (int32_t kv = tid; kv < k_vec; kv += 256) {
    const uint4 xv = __ldg(src_v + kv);
    const float2 p0 = unpack_bf16x2_u32(xv.x);
    const float2 p1 = unpack_bf16x2_u32(xv.y);
    const float2 p2 = unpack_bf16x2_u32(xv.z);
    const float2 p3 = unpack_bf16x2_u32(xv.w);

    const uint32_t q01 = pack_f32x4_to_fp8x4_e4m3(
        quant_scale_clamp_f32(p0.x, inv_scale), quant_scale_clamp_f32(p0.y, inv_scale),
        quant_scale_clamp_f32(p1.x, inv_scale), quant_scale_clamp_f32(p1.y, inv_scale));
    const uint32_t q23 = pack_f32x4_to_fp8x4_e4m3(
        quant_scale_clamp_f32(p2.x, inv_scale), quant_scale_clamp_f32(p2.y, inv_scale),
        quant_scale_clamp_f32(p3.x, inv_scale), quant_scale_clamp_f32(p3.y, inv_scale));
    const float2 d0 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q01));
    const float2 d1 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q01 >> 16));
    const float2 d2 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q23));
    const float2 d3 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q23 >> 16));

    uint4 ov;
    if constexpr (kFoldScale) {
      ov.x = pack_float2_bf16x2_u32(d0.x * mul_back, d0.y * mul_back);
      ov.y = pack_float2_bf16x2_u32(d1.x * mul_back, d1.y * mul_back);
      ov.z = pack_float2_bf16x2_u32(d2.x * mul_back, d2.y * mul_back);
      ov.w = pack_float2_bf16x2_u32(d3.x * mul_back, d3.y * mul_back);
    } else {
      ov.x = pack_float2_bf16x2_u32(d0.x, d0.y);
      ov.y = pack_float2_bf16x2_u32(d1.x, d1.y);
      ov.z = pack_float2_bf16x2_u32(d2.x, d2.y);
      ov.w = pack_float2_bf16x2_u32(d3.x, d3.y);
    }
    dst_v[kv] = ov;
  }
}

__device__ __forceinline__ float absmax_bf16x8(uint4 xv) {
  float amax = 0.0f;
  const float2 p0 = unpack_bf16x2_u32(xv.x);
  const float2 p1 = unpack_bf16x2_u32(xv.y);
  const float2 p2 = unpack_bf16x2_u32(xv.z);
  const float2 p3 = unpack_bf16x2_u32(xv.w);
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p0.x)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p0.y)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p1.x)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p1.y)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p2.x)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p2.y)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p3.x)));
  amax = fmaxf(amax, fabsf(finite_or_zero_f32(p3.y)));
  return amax;
}

__device__ __forceinline__ uint4 quant_w4a8_bf16x8(uint4 xv, float inv_scale) {
  const float2 p0 = unpack_bf16x2_u32(xv.x);
  const float2 p1 = unpack_bf16x2_u32(xv.y);
  const float2 p2 = unpack_bf16x2_u32(xv.z);
  const float2 p3 = unpack_bf16x2_u32(xv.w);

  const uint32_t q01 = pack_f32x4_to_fp8x4_e4m3(
      quant_scale_clamp_f32(p0.x, inv_scale), quant_scale_clamp_f32(p0.y, inv_scale),
      quant_scale_clamp_f32(p1.x, inv_scale), quant_scale_clamp_f32(p1.y, inv_scale));
  const uint32_t q23 = pack_f32x4_to_fp8x4_e4m3(
      quant_scale_clamp_f32(p2.x, inv_scale), quant_scale_clamp_f32(p2.y, inv_scale),
      quant_scale_clamp_f32(p3.x, inv_scale), quant_scale_clamp_f32(p3.y, inv_scale));
  const float2 d0 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q01));
  const float2 d1 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q01 >> 16));
  const float2 d2 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q23));
  const float2 d3 = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(q23 >> 16));

  uint4 ov;
  ov.x = pack_float2_bf16x2_u32(d0.x, d0.y);
  ov.y = pack_float2_bf16x2_u32(d1.x, d1.y);
  ov.z = pack_float2_bf16x2_u32(d2.x, d2.y);
  ov.w = pack_float2_bf16x2_u32(d3.x, d3.y);
  return ov;
}

/* Explicit in-place specialization (single read/write pointer, no __restrict__ aliasing violation, no __ldg). */
__launch_bounds__(256)
__global__ void quant_rows_per_token_fp8_bf16_inplace_kernel(
    __nv_bfloat16* io_bf16,
    int32_t num_rows,
    int32_t k,
    float* __restrict__ out_scales_f32) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;

  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t k_vec = k >> 3;

  uint4* io_v = reinterpret_cast<uint4*>(io_bf16 + static_cast<size_t>(row) * k);

  float amax = 0.0f;
  for (int32_t kv = tid; kv < k_vec; kv += 256) {
    const uint4 xv = io_v[kv];
    amax = fmaxf(amax, absmax_bf16x8(xv));
  }

  __shared__ float s_warp_max[8];
  __shared__ float s_inv_scale;
  amax = warp_reduce_max_f32(amax);
  if (lane == 0) s_warp_max[warp] = amax;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_warp_max[lane] : 0.0f;
    v = warp_reduce_max_f32(v);
    if (lane == 0) {
      const bool nz = (v > 1e-30f);
      const float sc = nz ? __fdiv_rn(v, 448.0f) : 1.0f;
      s_inv_scale = nz ? __fdiv_rn(448.0f, v) : 0.0f;
      if (out_scales_f32) out_scales_f32[row] = sc;
    }
  }
  __syncthreads();

  const float inv_scale = s_inv_scale;
  for (int32_t kv = tid; kv < k_vec; kv += 256) {
    const uint4 xv = io_v[kv];
    io_v[kv] = quant_w4a8_bf16x8(xv, inv_scale);
  }
}

/* ============================================================================
 * 2. Vectorized Dequantize uint4b8 INT4-g128 -> BF16 (for large-M cuBLAS prefill)
 * ============================================================================ */

__launch_bounds__(256)
__global__ void dequant_int4_g128_to_bf16_kernel(
    const uint32_t* __restrict__ src_packed,
    const __nv_bfloat16* __restrict__ group_scales_bf16,
    int32_t n,
    int32_t k,
    __nv_bfloat16* __restrict__ out_bf16) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= n) return;

  const int32_t k_words = k >> 3;
  const int32_t k_groups = k >> 7;
  const uint32_t* w_row = src_packed + static_cast<size_t>(row) * k_words;
  const __nv_bfloat16* s_row = group_scales_bf16 + static_cast<size_t>(row) * k_groups;
  uint4* dst_v = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * k);

  for (int32_t w = lane; w < k_words; w += 32) {
    const uint32_t word = __ldg(w_row + w);
    const float sc = __bfloat162float(__ldg(s_row + (w >> 4)));
    const float2 v04 = unpack_int4b8_pair_f32(word & 0x000F000Fu);
    const float2 v15 = unpack_int4b8_pair_f32((word >> 4) & 0x000F000Fu);
    const float2 v26 = unpack_int4b8_pair_f32((word >> 8) & 0x000F000Fu);
    const float2 v37 = unpack_int4b8_pair_f32((word >> 12) & 0x000F000Fu);
    uint4 ov;
    ov.x = pack_float2_bf16x2_u32(v04.x * sc, v15.x * sc);
    ov.y = pack_float2_bf16x2_u32(v26.x * sc, v37.x * sc);
    ov.z = pack_float2_bf16x2_u32(v04.y * sc, v15.y * sc);
    ov.w = pack_float2_bf16x2_u32(v26.y * sc, v37.y * sc);
    dst_v[w] = ov;
  }
}

/* ============================================================================
 * 3. Single-Matrix Small-M INT4-g128 GEMM (M=1..8, including K=128 fast path!)
 * ============================================================================ */

/* Specialized K=128 (DFly2.1 logit_correction.out_proj [120832, 128]):
 * 16 threads per row (2 rows per warp, 8 rows per 128-thread block), 100% lane utilization! */
template <int kM, bool kOutF32>
__launch_bounds__(128)
__global__ void int4_g128_gemm_k128_small_m_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    const float* __restrict__ a_scales_f32, /* NULL => 1.0f */
    const uint32_t* __restrict__ b_packed,
    const __nv_bfloat16* __restrict__ b_scales,
    int32_t n,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t hw = threadIdx.x >> 4;
  const int32_t hlane = threadIdx.x & 15;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + hw;
  if (row >= n) return;

  const uint32_t word = __ldg(b_packed + static_cast<size_t>(row) * 16 + hlane);
  const float2 v04 = unpack_int4b8_pair_f32(word & 0x000F000Fu);
  const float2 v15 = unpack_int4b8_pair_f32((word >> 4) & 0x000F000Fu);
  const float2 v26 = unpack_int4b8_pair_f32((word >> 8) & 0x000F000Fu);
  const float2 v37 = unpack_int4b8_pair_f32((word >> 12) & 0x000F000Fu);
  const float w_scale = (hlane == 0) ? __bfloat162float(__ldg(b_scales + row)) : 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_bf16);

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const uint4 xv = __ldg(a_u4 + static_cast<size_t>(t) * 16 + hlane);
    float acc = dot8_int4b8_bf16(v04, v15, v26, v37, xv, 0.0f);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (hlane == 0) {
      const float x_sc = a_scales_f32 ? __ldg(a_scales_f32 + t) : 1.0f;
      const float val = __fmul_rn(alpha, __fmul_rn(__fmul_rn(acc, w_scale), x_sc));
      const size_t idx = static_cast<size_t>(t) * n + row;
      if constexpr (kOutF32) {
        auto* dst = static_cast<float*>(d_out);
        dst[idx] = (beta != 0.0f) ? fmaf(beta, dst[idx], val) : val;
      } else {
        auto* dst = static_cast<__nv_bfloat16*>(d_out);
        const float out_v = (beta != 0.0f) ? fmaf(beta, __bfloat162float(dst[idx]), val) : val;
        dst[idx] = __float2bfloat16_rn(out_v);
      }
    }
  }
}

/* General K >= 256 (multiple of 128): 1 warp per output row (4 rows per 128-thread block).
 * Each lane loads uint2 = 16 INT4 weights (256B/warp coalesced, all 16 weights in 1 group g = b >> 3). */
template <int kM, bool kOutF32>
__launch_bounds__(128)
__global__ void int4_g128_gemm_small_m_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    const float* __restrict__ a_scales_f32, /* NULL => 1.0f */
    const uint32_t* __restrict__ b_packed,
    const __nv_bfloat16* __restrict__ b_scales,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* __restrict__ d_out) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= n) return;

  float acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0f;

  const int32_t k_u2 = k >> 4;        /* 16 INT4 weights per uint2 */
  const int32_t k_groups = k >> 7;
  const int32_t a_stride_u4 = k >> 3; /* 8 BF16 per uint4 */
  const uint2* b_row = reinterpret_cast<const uint2*>(b_packed + static_cast<size_t>(row) * (k >> 3));
  const __nv_bfloat16* s_row = b_scales + static_cast<size_t>(row) * k_groups;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_bf16);

  for (int32_t b = lane; b < k_u2; b += 32) {
    const uint2 bv = __ldg(b_row + b);
    const float ws = __bfloat162float(__ldg(s_row + (b >> 3)));
    const int32_t ak = b << 1;

    const float2 lo04 = unpack_int4b8_pair_f32(bv.x & 0x000F000Fu);
    const float2 lo15 = unpack_int4b8_pair_f32((bv.x >> 4) & 0x000F000Fu);
    const float2 lo26 = unpack_int4b8_pair_f32((bv.x >> 8) & 0x000F000Fu);
    const float2 lo37 = unpack_int4b8_pair_f32((bv.x >> 12) & 0x000F000Fu);
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 xv = __ldg(a_u4 + static_cast<size_t>(t) * a_stride_u4 + ak);
      acc[t] = fmaf(dot8_int4b8_bf16(lo04, lo15, lo26, lo37, xv, 0.0f), ws, acc[t]);
    }

    const float2 hi04 = unpack_int4b8_pair_f32(bv.y & 0x000F000Fu);
    const float2 hi15 = unpack_int4b8_pair_f32((bv.y >> 4) & 0x000F000Fu);
    const float2 hi26 = unpack_int4b8_pair_f32((bv.y >> 8) & 0x000F000Fu);
    const float2 hi37 = unpack_int4b8_pair_f32((bv.y >> 12) & 0x000F000Fu);
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const uint4 xv = __ldg(a_u4 + static_cast<size_t>(t) * a_stride_u4 + ak + 1);
      acc[t] = fmaf(dot8_int4b8_bf16(hi04, hi15, hi26, hi37, xv, 0.0f), ws, acc[t]);
    }
  }

#pragma unroll
  for (int t = 0; t < kM; ++t) {
    const float sum = warp_reduce_sum(acc[t]);
    if (lane == 0) {
      const float x_sc = a_scales_f32 ? __ldg(a_scales_f32 + t) : 1.0f;
      const float val = __fmul_rn(alpha, __fmul_rn(sum, x_sc));
      const size_t idx = static_cast<size_t>(t) * n + row;
      if constexpr (kOutF32) {
        auto* dst = static_cast<float*>(d_out);
        dst[idx] = (beta != 0.0f) ? fmaf(beta, dst[idx], val) : val;
      } else {
        auto* dst = static_cast<__nv_bfloat16*>(d_out);
        const float out_v = (beta != 0.0f) ? fmaf(beta, __bfloat162float(dst[idx]), val) : val;
        dst[idx] = __float2bfloat16_rn(out_v);
      }
    }
  }
}

/* ============================================================================
 * 4. Fused Grouped INT4-g128 Decode MoE (Gate+Up+SwiGLU, Down, FP64 Scatter)
 * ============================================================================ */

template <int kM, bool kW4A8>
__device__ __forceinline__ void exec_int4_gate_up_swiglu_subwarp(
    int32_t slane,
    int32_t row,
    int32_t row_start,
    int32_t hidden_dim,
    int32_t inter_dim,
    const __nv_bfloat16* __restrict__ x_q_bf16,
    const float* __restrict__ x_scales_f32, /* NULL => 1.0f */
    const int32_t (&tok_ids)[kM],
    const uint32_t* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ gate_s,
    const uint32_t* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ up_s,
    float swiglu_limit,
    const double* __restrict__ silu_f64_lut,
    double silu_at_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16) {
  double acc_g[kM];
  double acc_u[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) {
    acc_g[t] = 0.0;
    acc_u[t] = 0.0;
  }

  const int32_t k_groups = hidden_dim >> 7;
  const int32_t x_stride_u4 = hidden_dim >> 3;
  const uint2* gw_row = reinterpret_cast<const uint2*>(gate_w + static_cast<size_t>(row) * (hidden_dim >> 3));
  const uint2* uw_row = reinterpret_cast<const uint2*>(up_w + static_cast<size_t>(row) * (hidden_dim >> 3));
  const __nv_bfloat16* gs_row = gate_s + static_cast<size_t>(row) * k_groups;
  const __nv_bfloat16* us_row = up_s + static_cast<size_t>(row) * k_groups;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_q_bf16);

  /* Unified 0-ULP Exact Group-128 Ascending FP64 Reduction (8-lane sub-warp per output row):
   * - 4 rows/warp (16 rows/CTA): all 4 sub-warps broadcast-share the identical L1 activation cache line!
   * - 8 lanes load 8x uint2 = 64B contiguous (1 exact 128-element group) -> 0 shfl_idx, 3 shfl_down!
   * - Fused Gate+Up decodes BF16 activations ONCE for both projections; slane==0 runs 4 rows/warp in parallel! */
  for (int32_t g = 0; g < k_groups; ++g) {
    const int32_t b = (g << 3) + slane;
    const int32_t xk = b << 1;
    const uint2 gv = __ldg(gw_row + b);
    const uint2 uv = __ldg(uw_row + b);

    if constexpr (kW4A8) {
      int32_t sg[kM];
      int32_t su[kM];
      {
        const float2 g04 = unpack_int4b8_pair_f32(gv.x & 0x000F000Fu);
        const float2 g15 = unpack_int4b8_pair_f32((gv.x >> 4) & 0x000F000Fu);
        const float2 g26 = unpack_int4b8_pair_f32((gv.x >> 8) & 0x000F000Fu);
        const float2 g37 = unpack_int4b8_pair_f32((gv.x >> 12) & 0x000F000Fu);
        const float2 u04 = unpack_int4b8_pair_f32(uv.x & 0x000F000Fu);
        const float2 u15 = unpack_int4b8_pair_f32((uv.x >> 4) & 0x000F000Fu);
        const float2 u26 = unpack_int4b8_pair_f32((uv.x >> 8) & 0x000F000Fu);
        const float2 u37 = unpack_int4b8_pair_f32((uv.x >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk);
          const float2 a0 = unpack_bf16x2_u32(xv.x);
          const float2 a1 = unpack_bf16x2_u32(xv.y);
          const float2 a2 = unpack_bf16x2_u32(xv.z);
          const float2 a3 = unpack_bf16x2_u32(xv.w);
          sg[t] = dot8_unpacked_w4a8_i32_x512(g04, g15, g26, g37, a0, a1, a2, a3);
          su[t] = dot8_unpacked_w4a8_i32_x512(u04, u15, u26, u37, a0, a1, a2, a3);
        }
      }
      {
        const float2 g04 = unpack_int4b8_pair_f32(gv.y & 0x000F000Fu);
        const float2 g15 = unpack_int4b8_pair_f32((gv.y >> 4) & 0x000F000Fu);
        const float2 g26 = unpack_int4b8_pair_f32((gv.y >> 8) & 0x000F000Fu);
        const float2 g37 = unpack_int4b8_pair_f32((gv.y >> 12) & 0x000F000Fu);
        const float2 u04 = unpack_int4b8_pair_f32(uv.y & 0x000F000Fu);
        const float2 u15 = unpack_int4b8_pair_f32((uv.y >> 4) & 0x000F000Fu);
        const float2 u26 = unpack_int4b8_pair_f32((uv.y >> 8) & 0x000F000Fu);
        const float2 u37 = unpack_int4b8_pair_f32((uv.y >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk + 1);
          const float2 a0 = unpack_bf16x2_u32(xv.x);
          const float2 a1 = unpack_bf16x2_u32(xv.y);
          const float2 a2 = unpack_bf16x2_u32(xv.z);
          const float2 a3 = unpack_bf16x2_u32(xv.w);
          sg[t] += dot8_unpacked_w4a8_i32_x512(g04, g15, g26, g37, a0, a1, a2, a3);
          su[t] += dot8_unpacked_w4a8_i32_x512(u04, u15, u26, u37, a0, a1, a2, a3);
        }
      }
      const double gsd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(gs_row + g))) : 0.0;
      const double usd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(us_row + g))) : 0.0;
#pragma unroll
      for (int t = 0; t < kM; ++t) {
        int32_t vg = sg[t];
        int32_t vu = su[t];
        vg += __shfl_down_sync(0xFFFFFFFFu, vg, 4, 8);
        vu += __shfl_down_sync(0xFFFFFFFFu, vu, 4, 8);
        vg += __shfl_down_sync(0xFFFFFFFFu, vg, 2, 8);
        vu += __shfl_down_sync(0xFFFFFFFFu, vu, 2, 8);
        vg += __shfl_down_sync(0xFFFFFFFFu, vg, 1, 8);
        vu += __shfl_down_sync(0xFFFFFFFFu, vu, 1, 8);
        if (slane == 0) {
          constexpr double kInv512 = 1.0 / 512.0;
          acc_g[t] = fma(static_cast<double>(vg) * kInv512, gsd, acc_g[t]);
          acc_u[t] = fma(static_cast<double>(vu) * kInv512, usd, acc_u[t]);
        }
      }
    } else {
      /* W4A16 BF16 fallback: compute Gate then Up sequentially to minimize FP64 temp registers. */
      {
        double d16[kM];
        {
          const float2 g04 = unpack_int4b8_pair_f32(gv.x & 0x000F000Fu);
          const float2 g15 = unpack_int4b8_pair_f32((gv.x >> 4) & 0x000F000Fu);
          const float2 g26 = unpack_int4b8_pair_f32((gv.x >> 8) & 0x000F000Fu);
          const float2 g37 = unpack_int4b8_pair_f32((gv.x >> 12) & 0x000F000Fu);
#pragma unroll
          for (int t = 0; t < kM; ++t) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk);
            const float2 p = dot8_int4b8_bf16_split4(g04, g15, g26, g37, xv);
            d16[t] = static_cast<double>(p.x) + static_cast<double>(p.y);
          }
        }
        {
          const float2 g04 = unpack_int4b8_pair_f32(gv.y & 0x000F000Fu);
          const float2 g15 = unpack_int4b8_pair_f32((gv.y >> 4) & 0x000F000Fu);
          const float2 g26 = unpack_int4b8_pair_f32((gv.y >> 8) & 0x000F000Fu);
          const float2 g37 = unpack_int4b8_pair_f32((gv.y >> 12) & 0x000F000Fu);
#pragma unroll
          for (int t = 0; t < kM; ++t) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk + 1);
            const float2 p = dot8_int4b8_bf16_split4(g04, g15, g26, g37, xv);
            d16[t] += static_cast<double>(p.x) + static_cast<double>(p.y);
          }
        }
        const double gsd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(gs_row + g))) : 0.0;
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          double v = d16[t];
          v += shfl_down_f64_w8(v, 4);
          v += shfl_down_f64_w8(v, 2);
          v += shfl_down_f64_w8(v, 1);
          if (slane == 0) acc_g[t] = fma(v, gsd, acc_g[t]);
        }
      }
      {
        double d16[kM];
        {
          const float2 u04 = unpack_int4b8_pair_f32(uv.x & 0x000F000Fu);
          const float2 u15 = unpack_int4b8_pair_f32((uv.x >> 4) & 0x000F000Fu);
          const float2 u26 = unpack_int4b8_pair_f32((uv.x >> 8) & 0x000F000Fu);
          const float2 u37 = unpack_int4b8_pair_f32((uv.x >> 12) & 0x000F000Fu);
#pragma unroll
          for (int t = 0; t < kM; ++t) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk);
            const float2 p = dot8_int4b8_bf16_split4(u04, u15, u26, u37, xv);
            d16[t] = static_cast<double>(p.x) + static_cast<double>(p.y);
          }
        }
        {
          const float2 u04 = unpack_int4b8_pair_f32(uv.y & 0x000F000Fu);
          const float2 u15 = unpack_int4b8_pair_f32((uv.y >> 4) & 0x000F000Fu);
          const float2 u26 = unpack_int4b8_pair_f32((uv.y >> 8) & 0x000F000Fu);
          const float2 u37 = unpack_int4b8_pair_f32((uv.y >> 12) & 0x000F000Fu);
#pragma unroll
          for (int t = 0; t < kM; ++t) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(tok_ids[t]) * x_stride_u4 + xk + 1);
            const float2 p = dot8_int4b8_bf16_split4(u04, u15, u26, u37, xv);
            d16[t] += static_cast<double>(p.x) + static_cast<double>(p.y);
          }
        }
        const double usd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(us_row + g))) : 0.0;
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          double v = d16[t];
          v += shfl_down_f64_w8(v, 4);
          v += shfl_down_f64_w8(v, 2);
          v += shfl_down_f64_w8(v, 1);
          if (slane == 0) acc_u[t] = fma(v, usd, acc_u[t]);
        }
      }
    }
  }

  if (slane == 0) {
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const double x_sc = kW4A8 ? static_cast<double>(__ldg(x_scales_f32 + tok_ids[t])) : 1.0;
      const __nv_bfloat16 g_bf = __float2bfloat16_rn(static_cast<float>(acc_g[t] * x_sc));
      const float u_bf = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc_u[t] * x_sc)));
      const float y = clamped_swiglu_lut_dev(g_bf, u_bf, swiglu_limit, silu_f64_lut, silu_at_limit);
      out_mid_bf16[static_cast<size_t>(row_start + t) * inter_dim + row] = __float2bfloat16_rn(y);
    }
  }
}

template <int kM, bool kW4A8>
__device__ __forceinline__ void exec_int4_down_subwarp(
    int32_t slane,
    int32_t row,
    int32_t row_start,
    int32_t hidden_dim,
    int32_t inter_dim,
    const __nv_bfloat16* __restrict__ mid_q_bf16,
    const float* __restrict__ mid_scales_f32, /* NULL => 1.0f */
    const uint32_t* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ down_s,
    __nv_bfloat16* __restrict__ out_down_bf16) {
  double acc[kM];
#pragma unroll
  for (int t = 0; t < kM; ++t) acc[t] = 0.0;

  const int32_t k_groups = inter_dim >> 7;
  const int32_t m_stride_u4 = inter_dim >> 3;
  const uint2* dw_row = reinterpret_cast<const uint2*>(down_w + static_cast<size_t>(row) * (inter_dim >> 3));
  const __nv_bfloat16* ds_row = down_s + static_cast<size_t>(row) * k_groups;
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_q_bf16 + static_cast<size_t>(row_start) * inter_dim);

  for (int32_t g = 0; g < k_groups; ++g) {
    const int32_t b = (g << 3) + slane;
    const int32_t mk = b << 1;
    const uint2 dv = __ldg(dw_row + b);

    if constexpr (kW4A8) {
      int32_t s16[kM];
      {
        const float2 lo04 = unpack_int4b8_pair_f32(dv.x & 0x000F000Fu);
        const float2 lo15 = unpack_int4b8_pair_f32((dv.x >> 4) & 0x000F000Fu);
        const float2 lo26 = unpack_int4b8_pair_f32((dv.x >> 8) & 0x000F000Fu);
        const float2 lo37 = unpack_int4b8_pair_f32((dv.x >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 mv = __ldg(mid_u4 + static_cast<size_t>(t) * m_stride_u4 + mk);
          const float2 a0 = unpack_bf16x2_u32(mv.x);
          const float2 a1 = unpack_bf16x2_u32(mv.y);
          const float2 a2 = unpack_bf16x2_u32(mv.z);
          const float2 a3 = unpack_bf16x2_u32(mv.w);
          s16[t] = dot8_unpacked_w4a8_i32_x512(lo04, lo15, lo26, lo37, a0, a1, a2, a3);
        }
      }
      {
        const float2 hi04 = unpack_int4b8_pair_f32(dv.y & 0x000F000Fu);
        const float2 hi15 = unpack_int4b8_pair_f32((dv.y >> 4) & 0x000F000Fu);
        const float2 hi26 = unpack_int4b8_pair_f32((dv.y >> 8) & 0x000F000Fu);
        const float2 hi37 = unpack_int4b8_pair_f32((dv.y >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 mv = __ldg(mid_u4 + static_cast<size_t>(t) * m_stride_u4 + mk + 1);
          const float2 a0 = unpack_bf16x2_u32(mv.x);
          const float2 a1 = unpack_bf16x2_u32(mv.y);
          const float2 a2 = unpack_bf16x2_u32(mv.z);
          const float2 a3 = unpack_bf16x2_u32(mv.w);
          s16[t] += dot8_unpacked_w4a8_i32_x512(hi04, hi15, hi26, hi37, a0, a1, a2, a3);
        }
      }
      const double dsd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(ds_row + g))) : 0.0;
#pragma unroll
      for (int t = 0; t < kM; ++t) {
        int32_t v = s16[t];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
        if (slane == 0) {
          constexpr double kInv512 = 1.0 / 512.0;
          acc[t] = fma(static_cast<double>(v) * kInv512, dsd, acc[t]);
        }
      }
    } else {
      double d16[kM];
      {
        const float2 lo04 = unpack_int4b8_pair_f32(dv.x & 0x000F000Fu);
        const float2 lo15 = unpack_int4b8_pair_f32((dv.x >> 4) & 0x000F000Fu);
        const float2 lo26 = unpack_int4b8_pair_f32((dv.x >> 8) & 0x000F000Fu);
        const float2 lo37 = unpack_int4b8_pair_f32((dv.x >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 mv = __ldg(mid_u4 + static_cast<size_t>(t) * m_stride_u4 + mk);
          const float2 p = dot8_int4b8_bf16_split4(lo04, lo15, lo26, lo37, mv);
          d16[t] = static_cast<double>(p.x) + static_cast<double>(p.y);
        }
      }
      {
        const float2 hi04 = unpack_int4b8_pair_f32(dv.y & 0x000F000Fu);
        const float2 hi15 = unpack_int4b8_pair_f32((dv.y >> 4) & 0x000F000Fu);
        const float2 hi26 = unpack_int4b8_pair_f32((dv.y >> 8) & 0x000F000Fu);
        const float2 hi37 = unpack_int4b8_pair_f32((dv.y >> 12) & 0x000F000Fu);
#pragma unroll
        for (int t = 0; t < kM; ++t) {
          const uint4 mv = __ldg(mid_u4 + static_cast<size_t>(t) * m_stride_u4 + mk + 1);
          const float2 p = dot8_int4b8_bf16_split4(hi04, hi15, hi26, hi37, mv);
          d16[t] += static_cast<double>(p.x) + static_cast<double>(p.y);
        }
      }
      const double dsd = (slane == 0) ? static_cast<double>(__bfloat162float(__ldg(ds_row + g))) : 0.0;
#pragma unroll
      for (int t = 0; t < kM; ++t) {
        double v = d16[t];
        v += shfl_down_f64_w8(v, 4);
        v += shfl_down_f64_w8(v, 2);
        v += shfl_down_f64_w8(v, 1);
        if (slane == 0) acc[t] = fma(v, dsd, acc[t]);
      }
    }
  }

  if (slane == 0) {
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      const double m_sc = kW4A8 ? static_cast<double>(__ldg(mid_scales_f32 + row_start + t)) : 1.0;
      out_down_bf16[static_cast<size_t>(row_start + t) * hidden_dim + row] =
          __float2bfloat16_rn(static_cast<float>(acc[t] * m_sc));
    }
  }
}

template <int kMaxM, typename Fn>
__device__ __forceinline__ void dispatch_int4_me_chunk(int32_t m_e, Fn&& fn) {
  if constexpr (kMaxM == 1) {
    fn.template operator()<1>(0);
  } else if constexpr (kMaxM == 2) {
    if (m_e == 1) fn.template operator()<1>(0);
    else fn.template operator()<2>(0);
  } else if constexpr (kMaxM == 4) {
    if (m_e == 1) fn.template operator()<1>(0);
    else if (m_e == 2) fn.template operator()<2>(0);
    else if (m_e == 3) fn.template operator()<3>(0);
    else fn.template operator()<4>(0);
  } else {
    // One call site per microtile size. Duplicating the 4-row body can
    // outline a lambda with a local-memory closure on the M=8 path.
#pragma unroll 1
    for (int32_t off = 0; off < m_e; off += 4) {
      const int32_t rem = m_e - off;
      if (rem == 1) fn.template operator()<1>(off);
      else if (rem == 2) fn.template operator()<2>(off);
      else if (rem == 3) fn.template operator()<3>(off);
      else fn.template operator()<4>(off);
    }
  }
}

template <int kMaxM, bool kW4A8, int E, int R>
__launch_bounds__(128, (kMaxM <= 2 ? 6 : 4))
__global__ void int4_grouped_gate_up_swiglu_inline_kernel(
    const __grid_constant__ Int4InlineGuMeta<E, R> meta,
    const __nv_bfloat16* __restrict__ x_q_bf16,
    const float* __restrict__ x_scales_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    const double* __restrict__ silu_f64_lut,
    double silu_at_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16) {
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t m_e = static_cast<int32_t>(meta.m_e[e]);
  if (m_e <= 0) return;
  const int32_t sub = threadIdx.x >> 3;
  const int32_t slane = threadIdx.x & 7;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 + sub;
  if (row >= inter_dim) return;

  const int32_t row_start = static_cast<int32_t>(meta.row_start[e]);
  dispatch_int4_me_chunk<kMaxM>(m_e, [&]<int kM>(int32_t t_off) {
    int32_t tok_ids[kM];
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      tok_ids[t] = static_cast<int32_t>(meta.row_to_tok[row_start + t_off + t]);
    }
    exec_int4_gate_up_swiglu_subwarp<kM, kW4A8>(
        slane, row, row_start + t_off, hidden_dim, inter_dim,
        x_q_bf16, x_scales_f32, tok_ids,
        static_cast<const uint32_t*>(meta.gate_w[e]),
        static_cast<const __nv_bfloat16*>(meta.gate_s[e]),
        static_cast<const uint32_t*>(meta.up_w[e]),
        static_cast<const __nv_bfloat16*>(meta.up_s[e]),
        swiglu_limit, silu_f64_lut, silu_at_limit, out_mid_bf16);
  });
}

template <int kMaxM, bool kW4A8, int E>
__launch_bounds__(128, (kMaxM <= 2 ? 6 : 4))
__global__ void int4_grouped_down_inline_kernel(
    const __grid_constant__ Int4InlineDnMeta<E> meta,
    const __nv_bfloat16* __restrict__ mid_q_bf16,
    const float* __restrict__ mid_scales_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_down_bf16) {
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const int32_t m_e = static_cast<int32_t>(meta.m_e[e]);
  if (m_e <= 0) return;
  const int32_t sub = threadIdx.x >> 3;
  const int32_t slane = threadIdx.x & 7;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 + sub;
  if (row >= hidden_dim) return;

  const int32_t row_start = static_cast<int32_t>(meta.row_start[e]);
  dispatch_int4_me_chunk<kMaxM>(m_e, [&]<int kM>(int32_t t_off) {
    exec_int4_down_subwarp<kM, kW4A8>(
        slane, row, row_start + t_off, hidden_dim, inter_dim,
        mid_q_bf16, mid_scales_f32,
        static_cast<const uint32_t*>(meta.down_w[e]),
        static_cast<const __nv_bfloat16*>(meta.down_s[e]),
        out_down_bf16);
  });
}

template <int kMaxM, bool kW4A8>
__launch_bounds__(128, (kMaxM <= 2 ? 6 : 4))
__global__ void int4_grouped_gate_up_swiglu_ring_kernel(
    const LoomInt4DecodeExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ row_to_tok,
    const __nv_bfloat16* __restrict__ x_q_bf16,
    const float* __restrict__ x_scales_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    const double* __restrict__ silu_f64_lut,
    double silu_at_limit,
    __nv_bfloat16* __restrict__ out_mid_bf16) {
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const LoomInt4DecodeExpertDesc d = experts[e];
  if (d.m_e <= 0) return;
  const int32_t sub = threadIdx.x >> 3;
  const int32_t slane = threadIdx.x & 7;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 + sub;
  if (row >= inter_dim) return;

  dispatch_int4_me_chunk<kMaxM>(d.m_e, [&]<int kM>(int32_t t_off) {
    int32_t tok_ids[kM];
#pragma unroll
    for (int t = 0; t < kM; ++t) {
      tok_ids[t] = __ldg(row_to_tok + d.row_start + t_off + t);
    }
    exec_int4_gate_up_swiglu_subwarp<kM, kW4A8>(
        slane, row, d.row_start + t_off, hidden_dim, inter_dim,
        x_q_bf16, x_scales_f32, tok_ids,
        static_cast<const uint32_t*>(d.gate_w),
        static_cast<const __nv_bfloat16*>(d.gate_s),
        static_cast<const uint32_t*>(d.up_w),
        static_cast<const __nv_bfloat16*>(d.up_s),
        swiglu_limit, silu_f64_lut, silu_at_limit, out_mid_bf16);
  });
}

template <int kMaxM, bool kW4A8>
__launch_bounds__(128, (kMaxM <= 2 ? 6 : 4))
__global__ void int4_grouped_down_ring_kernel(
    const LoomInt4DecodeExpertDesc* __restrict__ experts,
    const __nv_bfloat16* __restrict__ mid_q_bf16,
    const float* __restrict__ mid_scales_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    __nv_bfloat16* __restrict__ out_down_bf16) {
  const int32_t e = static_cast<int32_t>(blockIdx.y);
  const LoomInt4DecodeExpertDesc d = experts[e];
  if (d.m_e <= 0) return;
  const int32_t sub = threadIdx.x >> 3;
  const int32_t slane = threadIdx.x & 7;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 16 + sub;
  if (row >= hidden_dim) return;

  dispatch_int4_me_chunk<kMaxM>(d.m_e, [&]<int kM>(int32_t t_off) {
    exec_int4_down_subwarp<kM, kW4A8>(
        slane, row, d.row_start + t_off, hidden_dim, inter_dim,
        mid_q_bf16, mid_scales_f32,
        static_cast<const uint32_t*>(d.down_w),
        static_cast<const __nv_bfloat16*>(d.down_s),
        out_down_bf16);
  });
}

// Each expert has gridDim.x independent producers. The last CTA quantizes
// complete BF16 rows once, with no inter-block spin or extra stream op.
// The two barriers publish all stores to the releasing thread and pass
// the acquired writes to the four consumer warps, respectively.
__device__ __forceinline__ void finish_int4_mid(
    uint32_t* counts, __nv_bfloat16* mid, float* scales, int start, int me, int width) {
  __shared__ int last;
  __syncthreads();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> count(counts[blockIdx.y]);
    last = count.fetch_add(1u, cuda::memory_order_acq_rel) == gridDim.x - 1;
    if (last) count.store(0u, cuda::memory_order_relaxed);
  }
  __syncthreads();
  if (!last) return;

  const int lane = threadIdx.x & 31;
  for (int t = threadIdx.x >> 5; t < me; t += 4) {
    const int r = start + t;
    auto* values = reinterpret_cast<uint4*>(mid + static_cast<size_t>(r) * width);
    float amax = 0.0f;
    for (int i = lane; i < width / 8; i += 32) {
      amax = fmaxf(amax, absmax_bf16x8(values[i]));
    }
    amax = warp_reduce_max_f32(amax);
    float inv = 0.0f;
    if (lane == 0) {
      scales[r] = amax > 1e-30f ? __fdiv_rn(amax, 448.0f) : 1.0f;
      if (amax > 1e-30f) inv = __fdiv_rn(448.0f, amax);
    }
    inv = __shfl_sync(0xffffffffu, inv, 0);
    for (int i = lane; i < width / 8; i += 32) {
      values[i] = quant_w4a8_bf16x8(values[i], inv);
    }
  }
}

// E4M3 stored unscaled in BF16 is an integer multiple of 2^-9.
// Even the full group fits int32: 128 * 8 * 448 * 512 < 2^28.
__device__ __forceinline__ int dot4_int4_x512(uint32_t w, int4 x) {
  const uint32_t v = w ^ 0x8888u;  // offset binary -> signed nibbles
  return (static_cast<int>(v << 28) >> 28) * x.x +
         (static_cast<int>(v << 24) >> 28) * x.y +
         (static_cast<int>(v << 20) >> 28) * x.z +
         (static_cast<int>(v << 16) >> 28) * x.w;
}

__device__ __forceinline__ int dot16_int4_x512(uint2 w, int4 a, int4 b, int4 c, int4 d) {
  int v = dot4_int4_x512(w.x, a) + dot4_int4_x512(w.x >> 16, b) +
          dot4_int4_x512(w.y, c) + dot4_int4_x512(w.y >> 16, d);
#pragma unroll
  for (int off = 4; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
  return v;
}

// Dedicated M=1 fused W4A8 kernel with zero 8 KiB tile shared-memory footprint
// so T=1 decode and single-token DualBus waves achieve full SM120 occupancy.
template <bool kGate, typename Meta>
__launch_bounds__(128, 6)
__global__ void int4_w4a8_m1_kernel(
    const __grid_constant__ Meta meta, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ scales, int k, int n, __nv_bfloat16* out,
    float limit, const double* __restrict__ lut, double silu_limit,
    uint32_t* counts, float* mid_scales) {
  const int e = blockIdx.y;
  if (meta.m_e[e] == 0) return;
  const int start = meta.row_start[e];
  const int tid = threadIdx.x;
  const int lane = tid & 7;
  const int row = blockIdx.x * 16 + tid / 8;
  if constexpr (kGate) {
    const int32_t tok[] = {meta.row_to_tok[start]};
    exec_int4_gate_up_swiglu_subwarp<1, true>(
        lane, row, start, k, n, x, scales, tok,
        static_cast<const uint32_t*>(meta.gate_w[e]),
        static_cast<const __nv_bfloat16*>(meta.gate_s[e]),
        static_cast<const uint32_t*>(meta.up_w[e]),
        static_cast<const __nv_bfloat16*>(meta.up_s[e]),
        limit, lut, silu_limit, out);
    finish_int4_mid(counts, out, mid_scales, start, 1, n);
  } else {
    exec_int4_down_subwarp<1, true>(
        lane, row, start, n, k, x, scales,
        static_cast<const uint32_t*>(meta.down_w[e]),
        static_cast<const __nv_bfloat16*>(meta.down_s[e]), out);
  }
}

// One CTA handles 16 output rows. Cooperatively expand one group of up
// to eight tokens (4 KiB) and broadcast it to all 16 subwarps. Lane t
// owns token t's FP64 chain, so M=5..8 needs neither a second weight pass
// nor eight live doubles per projection per thread.
template <bool kGate, typename Meta>
__launch_bounds__(128, 6)
__global__ void int4_w4a8_layer_kernel(
    const __grid_constant__ Meta meta, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ scales, int k, int n, __nv_bfloat16* out,
    float limit, const double* __restrict__ lut, double silu_limit,
    uint32_t* counts, float* mid_scales) {
  const int e = blockIdx.y;
  const int me = meta.m_e[e];
  if (me == 0) return;
  const int start = meta.row_start[e];
  const int tid = threadIdx.x;
  const int lane = tid & 7;
  const int row = blockIdx.x * 16 + tid / 8;  // n is a multiple of 128
  const int groups = k / 128;
  const uint2* w;
  const __nv_bfloat16* s;
  const uint2* up = nullptr;
  const __nv_bfloat16* us = nullptr;
  if constexpr (kGate) {
    w = static_cast<const uint2*>(meta.gate_w[e]);
    s = static_cast<const __nv_bfloat16*>(meta.gate_s[e]);
    up = static_cast<const uint2*>(meta.up_w[e]);
    us = static_cast<const __nv_bfloat16*>(meta.up_s[e]);
  } else {
    w = static_cast<const uint2*>(meta.down_w[e]);
    s = static_cast<const __nv_bfloat16*>(meta.down_s[e]);
  }

  // A single token has no weight reuse across tokens. Keep the direct
  // subwarp path and avoid a CTA barrier per K group for these experts.
  if (me == 1) {
    if constexpr (kGate) {
      const int32_t tok[] = {meta.row_to_tok[start]};
      exec_int4_gate_up_swiglu_subwarp<1, true>(
          lane, row, start, k, n, x, scales, tok, reinterpret_cast<const uint32_t*>(w), s,
          reinterpret_cast<const uint32_t*>(up), us, limit, lut, silu_limit, out);
      finish_int4_mid(counts, out, mid_scales, start, me, n);
    } else {
      exec_int4_down_subwarp<1, true>(
          lane, row, start, n, k, x, scales, reinterpret_cast<const uint32_t*>(w), s, out);
    }
    return;
  }

  // Alternating tiles let producers start g+1 while peers still read g.
  // The barrier before reading g+1 also protects reuse of g for g+2.
  __shared__ int4 tiles[2][8][4][8];
  double acc = 0.0, acc_up = 0.0;
#pragma unroll 1
  for (int g = 0; g < groups; ++g) {
    const size_t si = static_cast<size_t>(row) * groups + g;
    const size_t wi = si * 8 + lane;
    const uint2 word = __ldg(w + wi);
    uint2 uw{};
    if constexpr (kGate) uw = __ldg(up + wi);
    auto& tile = tiles[g & 1];
    // A warp loads a contiguous BF16 row. Transpose the four quarters
    // of each lane's 16 elements for conflict-free int4 reads.
#pragma unroll 1
    for (int t = tid / 32; t < me; t += 4) {
      int token = start + t;
      if constexpr (kGate) token = meta.row_to_tok[token];
      const auto* src = reinterpret_cast<const uint2*>(x + static_cast<size_t>(token) * k + g * 128);
      const uint2 v = __ldg(src + (tid & 31));
      const float2 a = unpack_bf16x2_u32(v.x);
      const float2 b = unpack_bf16x2_u32(v.y);
      tile[t][tid & 3][(tid & 31) >> 2] = make_int4(
          __float2int_rn(a.x * 512.f), __float2int_rn(a.y * 512.f),
          __float2int_rn(b.x * 512.f), __float2int_rn(b.y * 512.f));
    }
    __syncthreads();
    int dot = 0, dot_up = 0;
#pragma unroll 1
    for (int t = 0; t < me; ++t) {
      const int4 a = tile[t][0][lane], b = tile[t][1][lane];
      const int4 c = tile[t][2][lane], d = tile[t][3][lane];
      const int v = dot16_int4_x512(word, a, b, c, d);
      if (lane == t) dot = v;
      if constexpr (kGate) {
        const int u = dot16_int4_x512(uw, a, b, c, d);
        if (lane == t) dot_up = u;
      }
    }
    acc = fma(dot * (1.0 / 512.0), static_cast<double>(__bfloat162float(__ldg(s + si))), acc);
    if constexpr (kGate) {
      acc_up = fma(dot_up * (1.0 / 512.0), static_cast<double>(__bfloat162float(__ldg(us + si))), acc_up);
    }
  }
  if (lane < me) {
    int token = start + lane;
    if constexpr (kGate) token = meta.row_to_tok[token];
    const double scale = __ldg(scales + token);
    __nv_bfloat16 y = __float2bfloat16_rn(static_cast<float>(acc * scale));
    if constexpr (kGate) {
      const float u = __bfloat162float(__float2bfloat16_rn(static_cast<float>(acc_up * scale)));
      y = __float2bfloat16_rn(clamped_swiglu_lut_dev(y, u, limit, lut, silu_limit));
    }
    out[static_cast<size_t>(start + lane) * n + row] = y;
  }
  if constexpr (kGate) finish_int4_mid(counts, out, mid_scales, start, me, n);
}

/* Visit only this token's rows, preserving the original ascending FP64
 * FMA order. Keep the loop rolled for CUDA 12.9 SM120 uniform registers. */
template <bool kZeroInit, int R>
__launch_bounds__(32, 16)
__global__ void int4_scatter_weighted_f64_inline_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const __grid_constant__ Int4InlineScatterMeta<R> meta,
    int32_t hidden_dim,
    double* __restrict__ inout_acc_f64) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 32 + static_cast<int32_t>(threadIdx.x);
  if (d >= hidden_dim) return;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t begin = meta.offsets[tok];
  const int32_t end = meta.offsets[tok + 1];
  const int32_t split = meta.split[tok];
  const size_t dst_idx = static_cast<size_t>(tok) * hidden_dim + d;
  if (!kZeroInit && begin == end) return;
  double acc = kZeroInit ? 0.0 : inout_acc_f64[dst_idx];
  // Keep the two original four-expert sums separate, including empty
  // ranges, so coalescing waves cannot change FP64 parenthesization.
#pragma unroll 1
  for (int part = 0; part < (split < end ? 2 : 1); ++part) {
    const int lo = part ? split : begin;
    const int hi = part ? end : split;
    if (lo == hi) continue;
    double sum = 0.0;
#pragma unroll 1
    for (int i = lo; i < hi; ++i) {
      const size_t idx = static_cast<size_t>(meta.rows[i]) * hidden_dim + d;
      const double v = static_cast<double>(__bfloat162float(__ldg(src_bf16 + idx)));
      sum = fma(static_cast<double>(meta.row_weights[i]), v, sum);
    }
    acc = kZeroInit && part == 0 ? sum : acc + sum;
  }
  inout_acc_f64[dst_idx] = acc;
}

/* ============================================================================
 * 5. Scratch & Ring Buffer Pools (Cleanly Released by loom_cuda_release_scratch)
 * ============================================================================ */

/* Per-(device, stream) activation scratch: zero cross-stream races AND fixed capture-safe small-M buffer. */
struct Int4ActScratch {
  static constexpr size_t kSmallCap = 256ULL * 1024ULL;
  struct Entry {
    int device = 0;
    cudaStream_t stream = nullptr;
    uint8_t* d_small_buf = nullptr;
    uint8_t* d_buf = nullptr;
    size_t cap = 0;
  };
  std::mutex mu;
  std::vector<Entry> entries;

  static bool is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
  }

  static int current_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      clear_cuda_err();
      return 0;
    }
    return dev;
  }

  Entry& find_or_create_unlocked(int dev, cudaStream_t stream) {
    for (auto& e : entries) {
      if (e.device == dev && e.stream == stream) return e;
    }
    entries.push_back({dev, stream, nullptr, nullptr, 0});
    return entries.back();
  }

  uint8_t* ensure_small(size_t need, cudaStream_t stream) {
    if (need <= kSmallCap) {
      std::lock_guard<std::mutex> lk(mu);
      const int dev = current_device();
      Entry& e = find_or_create_unlocked(dev, stream);
      if (e.d_small_buf) return e.d_small_buf;
      if (is_capturing(stream)) return nullptr;
      if (cudaMalloc(&e.d_small_buf, kSmallCap) != cudaSuccess) {
        clear_cuda_err();
        e.d_small_buf = nullptr;
        return nullptr;
      }
      return e.d_small_buf;
    }
    return ensure(need, stream);
  }

  uint8_t* ensure(size_t need, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(mu);
    const int dev = current_device();
    Entry& e = find_or_create_unlocked(dev, stream);
    if (e.cap >= need && e.d_buf) return e.d_buf;
    if (is_capturing(stream)) return nullptr;
    if (e.d_buf) {
      (void)cudaStreamSynchronize(stream);
      (void)cudaFree(e.d_buf);
      e.d_buf = nullptr;
      e.cap = 0;
    }
    const size_t alloc_bytes = (need < 65536ULL) ? 65536ULL : align64(need);
    if (cudaMalloc(&e.d_buf, alloc_bytes) != cudaSuccess) {
      clear_cuda_err();
      e.d_buf = nullptr;
      e.cap = 0;
      return nullptr;
    }
    e.cap = alloc_bytes;
    return e.d_buf;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    int saved_dev = -1;
    (void)cudaGetDevice(&saved_dev);
    for (auto& e : entries) {
      if (e.device >= 0 && e.device != saved_dev) (void)cudaSetDevice(e.device);
      if (e.d_small_buf) (void)cudaFree(e.d_small_buf);
      if (e.d_buf) (void)cudaFree(e.d_buf);
    }
    if (saved_dev >= 0) (void)cudaSetDevice(saved_dev);
    entries.clear();
  }
};

struct Int4MetaRingSlot {
  uint8_t* h_buf = nullptr;
  uint8_t* d_buf = nullptr;
  size_t cap = 0;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  bool faulted = false;

  bool ensure(size_t need) {
    if (faulted) return false;
    if (event_recorded && done_event) {
      if (cudaEventSynchronize(done_event) != cudaSuccess) {
        clear_cuda_err();
        faulted = true;
        return false;
      }
      event_recorded = false;
    }
    if (cap >= need && h_buf && d_buf && done_event) return true;
    release();
    const size_t alloc_bytes = (need < 16384ULL) ? 16384ULL : align64(need);
    if (cudaHostAlloc(&h_buf, alloc_bytes, cudaHostAllocDefault) != cudaSuccess) {
      clear_cuda_err();
      release();
      return false;
    }
    if (cudaMalloc(&d_buf, alloc_bytes) != cudaSuccess) {
      clear_cuda_err();
      release();
      return false;
    }
    if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
      clear_cuda_err();
      release();
      return false;
    }
    cap = alloc_bytes;
    return true;
  }

  void release() {
    if (done_event) {
      (void)cudaEventDestroy(done_event);
      done_event = nullptr;
    }
    if (d_buf) {
      (void)cudaFree(d_buf);
      d_buf = nullptr;
    }
    if (h_buf) {
      (void)cudaFreeHost(h_buf);
      h_buf = nullptr;
    }
    cap = 0;
    event_recorded = false;
    faulted = false;
  }
};

struct Int4MetaRing {
  static constexpr int kSlots = 64;
  std::mutex mu;
  Int4MetaRingSlot slots[kSlots];
  int next_idx = 0;

  Int4MetaRingSlot* acquire(std::unique_lock<std::mutex>& lk) {
    lk = std::unique_lock<std::mutex>(mu);
    for (int tries = 0; tries < kSlots; ++tries) {
      Int4MetaRingSlot* s = &slots[next_idx];
      next_idx = (next_idx + 1) % kSlots;
      if (!s->faulted) return s;
    }
    return nullptr;
  }

  void release_all() {
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < kSlots; ++i) slots[i].release();
    next_idx = 0;
  }
};

/* Thread-safe & non-blocking-stream-safe per-device BF16->FP64 SiLU LUT. */
struct Int4SiluF64Lut {
  static constexpr int kMaxDevices = 16;
  std::mutex mu;
  std::atomic<double*> d_lut[kMaxDevices] = {};

  const double* ensure(cudaStream_t stream) {
    const int dev = Int4ActScratch::current_device();
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    double* cur = d_lut[dev].load(std::memory_order_acquire);
    if (cur) return cur;

    std::lock_guard<std::mutex> lk(mu);
    cur = d_lut[dev].load(std::memory_order_relaxed);
    if (cur) return cur;
    if (Int4ActScratch::is_capturing(stream)) return nullptr;

    constexpr size_t kEntries = 65536ULL;
    std::vector<double> h_lut(kEntries);
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
      const uint32_t fbits = bits << 16;
      float gf = 0.0f;
      std::memcpy(&gf, &fbits, sizeof(gf));
      const double gd = static_cast<double>(gf);
      h_lut[bits] = gd / (1.0 + std::exp(-gd));
    }
    double* ptr = nullptr;
    if (cudaMalloc(&ptr, kEntries * sizeof(double)) != cudaSuccess) {
      clear_cuda_err();
      return nullptr;
    }
    /* Upload on caller's stream AND synchronize before publishing so ANY non-blocking stream sees finished LUT! */
    if (cudaMemcpyAsync(ptr, h_lut.data(), kEntries * sizeof(double), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      clear_cuda_err();
      (void)cudaFree(ptr);
      return nullptr;
    }
    d_lut[dev].store(ptr, std::memory_order_release);
    return ptr;
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    int saved_dev = -1;
    (void)cudaGetDevice(&saved_dev);
    for (int d = 0; d < kMaxDevices; ++d) {
      double* p = d_lut[d].exchange(nullptr, std::memory_order_acq_rel);
      if (p) {
        if (d != saved_dev) (void)cudaSetDevice(d);
        (void)cudaFree(p);
      }
    }
    if (saved_dev >= 0) (void)cudaSetDevice(saved_dev);
  }
};

Int4ActScratch& int4_act_scratch() {
  static Int4ActScratch s;
  return s;
}

Int4MetaRing& int4_meta_ring() {
  static Int4MetaRing r;
  return r;
}

Int4SiluF64Lut& int4_silu_f64_lut() {
  static Int4SiluF64Lut l;
  return l;
}

template <typename Fn>
void dispatch_max_me_int4(int32_t max_me, Fn&& fn) {
  if (max_me <= 1) fn.template operator()<1>();
  else if (max_me <= 2) fn.template operator()<2>();
  else if (max_me <= 4) fn.template operator()<4>();
  else fn.template operator()<8>();
}

template <bool kOutF32>
int32_t int4_g128_gemm_impl(
    void* stream,
    const void* a_bf16,
    const void* b_i32_packed,
    const void* b_group_scales_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    bool emulate_w4a8,
    float alpha,
    float beta,
    void* d_out,
    void* dequant_scratch_bf16_opt) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (m == 0) {
    if (emulate_w4a8 && !int4_act_scratch().ensure_small(64ULL, cu_stream)) return -11;
    return 0;
  }
  if ((k & 127) != 0) return -2;
  if (!a_bf16 || !b_i32_packed || !b_group_scales_bf16 || !d_out) return -1;

  auto run_small_m = [&](const __nv_bfloat16* a_ptr, int32_t chunk_m, void* out_ptr) -> int32_t {
    const __nv_bfloat16* a_eff = a_ptr;
    const float* a_scales = nullptr;
    if (emulate_w4a8) {
      const size_t xq_bytes = align64(static_cast<size_t>(chunk_m) * k * sizeof(uint16_t));
      const size_t sc_bytes = align64(static_cast<size_t>(chunk_m) * sizeof(float));
      uint8_t* scratch = int4_act_scratch().ensure_small(xq_bytes + sc_bytes, cu_stream);
      if (!scratch) return -11;
      auto* xq = reinterpret_cast<__nv_bfloat16*>(scratch);
      auto* sc = reinterpret_cast<float*>(scratch + xq_bytes);
      quant_rows_per_token_fp8_bf16_vec_kernel<false><<<static_cast<uint32_t>(chunk_m), 256, 0, cu_stream>>>(
          a_ptr, chunk_m, k, xq, sc);
      a_eff = xq;
      a_scales = sc;
    }

    const auto* bp = static_cast<const uint32_t*>(b_i32_packed);
    const auto* bs = static_cast<const __nv_bfloat16*>(b_group_scales_bf16);
    if (k == 128) {
      const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
      switch (chunk_m) {
        case 1: int4_g128_gemm_k128_small_m_kernel<1, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 2: int4_g128_gemm_k128_small_m_kernel<2, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 3: int4_g128_gemm_k128_small_m_kernel<3, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 4: int4_g128_gemm_k128_small_m_kernel<4, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 5: int4_g128_gemm_k128_small_m_kernel<5, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 6: int4_g128_gemm_k128_small_m_kernel<6, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 7: int4_g128_gemm_k128_small_m_kernel<7, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        case 8: int4_g128_gemm_k128_small_m_kernel<8, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, alpha, beta, out_ptr); break;
        default: return -2;
      }
    } else {
      const uint32_t blocks = static_cast<uint32_t>((n + 3) / 4);
      switch (chunk_m) {
        case 1: int4_g128_gemm_small_m_kernel<1, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 2: int4_g128_gemm_small_m_kernel<2, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 3: int4_g128_gemm_small_m_kernel<3, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 4: int4_g128_gemm_small_m_kernel<4, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 5: int4_g128_gemm_small_m_kernel<5, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 6: int4_g128_gemm_small_m_kernel<6, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 7: int4_g128_gemm_small_m_kernel<7, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        case 8: int4_g128_gemm_small_m_kernel<8, kOutF32><<<blocks, 128, 0, cu_stream>>>(a_eff, a_scales, bp, bs, n, k, alpha, beta, out_ptr); break;
        default: return -2;
      }
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  };

  if (m <= 8) {
    return run_small_m(static_cast<const __nv_bfloat16*>(a_bf16), m, d_out);
  }

  if (dequant_scratch_bf16_opt) {
    const int32_t dq_rc = loom_cuda_dequant_int4_g128_to_bf16(
        stream, b_i32_packed, b_group_scales_bf16, n, k, dequant_scratch_bf16_opt);
    if (dq_rc != 0) return dq_rc;
    const void* a_eff = a_bf16;
    if (emulate_w4a8) {
      const size_t xq_bytes = align64(static_cast<size_t>(m) * k * sizeof(uint16_t));
      uint8_t* scratch = int4_act_scratch().ensure(xq_bytes, cu_stream);
      if (!scratch) return -11;
      auto* xq = reinterpret_cast<__nv_bfloat16*>(scratch);
      quant_rows_per_token_fp8_bf16_vec_kernel<true><<<static_cast<uint32_t>(m), 256, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(a_bf16), m, k, xq, nullptr);
      a_eff = xq;
    }
    if constexpr (kOutF32) {
      return loom_cuda_gemm_bf16_f32out(
          stream, a_eff, dequant_scratch_bf16_opt, m, n, k, alpha, beta, static_cast<float*>(d_out));
    } else {
      return loom_cuda_gemm_bf16(
          stream, a_eff, dequant_scratch_bf16_opt, nullptr, m, n, k, alpha, beta, d_out);
    }
  }

  /* Scratch-free fallback: tile M in chunks of 8. */
  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a_bf16);
  const size_t elem_sz = kOutF32 ? sizeof(float) : sizeof(uint16_t);
  auto* d_bytes = static_cast<uint8_t*>(d_out);
  for (int32_t m0 = 0; m0 < m; m0 += 8) {
    const int32_t chunk = (m - m0 < 8) ? (m - m0) : 8;
    const int32_t rc = run_small_m(
        a_ptr + static_cast<size_t>(m0) * k, chunk, d_bytes + static_cast<size_t>(m0) * n * elem_sz);
    if (rc != 0) return rc;
  }
  return 0;
}

int32_t int4_g128_decode_moe_f64_impl(
    void* stream,
    const LoomInt4DecodeMoeDesc* desc,
    bool zero_init,
    uint32_t* completion_counts = nullptr,
    int32_t split_row = 0) {
  if (!desc) return -1;
  if (desc->num_experts < 0 || desc->total_rows < 0 || desc->num_tokens < 0 ||
      desc->hidden_dim <= 0 || desc->inter_dim <= 0) {
    return -1;
  }
  if (desc->num_experts == 0 && desc->total_rows == 0) {
    if (zero_init && desc->num_tokens > 0) {
      if (!desc->out_acc_f64) return -1;
      cudaError_t err = cudaMemsetAsync(
          desc->out_acc_f64, 0,
          static_cast<size_t>(desc->num_tokens) * desc->hidden_dim * sizeof(double),
          static_cast<cudaStream_t>(stream));
      return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
    }
    return 0;
  }
  if (desc->num_experts == 0 || desc->total_rows == 0) return -2;
  if ((desc->hidden_dim & 127) != 0 || (desc->inter_dim & 127) != 0) return -2;
  if (!desc->x_lat_bf16 || !desc->h_experts || !desc->h_row_to_tok || !desc->h_row_weights ||
      !desc->scratch_mid_bf16 || !desc->scratch_down_bf16 || !desc->out_acc_f64) {
    return -1;
  }
  if (desc->emulate_w4a8 &&
      (!desc->scratch_x_bf16 || !desc->scratch_x_scales_f32 || !desc->scratch_mid_scales_f32)) {
    return -1;
  }

  /* Strictly validate every expert interval forms a non-overlapping exact partition of [0, total_rows). */
  int32_t max_me = 0;
  int32_t expected_row = 0;
  int64_t total_me = 0;
  bool contiguous_partition = true;
  for (int32_t e = 0; e < desc->num_experts; ++e) {
    const auto& ex = desc->h_experts[e];
    if (ex.m_e < 0 || ex.m_e > 8) return -2;
    if (ex.m_e == 0) continue;
    if (!ex.gate_w || !ex.gate_s || !ex.up_w || !ex.up_s || !ex.down_w || !ex.down_s) {
      return -1;
    }
    if (ex.row_start < 0 || ex.row_start > desc->total_rows || ex.m_e > desc->total_rows - ex.row_start) {
      return -2;
    }
    if (ex.row_start == expected_row) {
      expected_row += ex.m_e;
    } else {
      contiguous_partition = false;
    }
    total_me += ex.m_e;
    if (ex.m_e > max_me) max_me = ex.m_e;
  }
  if (total_me != static_cast<int64_t>(desc->total_rows)) return -2;
  if (!contiguous_partition) {
    uint8_t inline_covered[kMaxInlineInt4Rows] = {};
    uint8_t* covered = inline_covered;
    std::vector<uint8_t> large_covered;
    if (desc->total_rows > kMaxInlineInt4Rows) {
      if (Int4ActScratch::is_capturing(static_cast<cudaStream_t>(stream))) return -12;
      large_covered.resize(static_cast<size_t>(desc->total_rows));
      covered = large_covered.data();
    }
    for (int32_t e = 0; e < desc->num_experts; ++e) {
      const auto& ex = desc->h_experts[e];
      for (int32_t r = 0; r < ex.m_e; ++r) {
        const size_t idx = static_cast<size_t>(ex.row_start + r);
        if (covered[idx] != 0u) return -2; /* Overlapping expert row range! */
        covered[idx] = 1u;
      }
    }
  }

  int32_t max_tok = -1;
  bool tok_in_i16 = true;
  for (int32_t r = 0; r < desc->total_rows; ++r) {
    const int32_t tk = desc->h_row_to_tok[r];
    if (tk < 0 || tk == std::numeric_limits<int32_t>::max()) return -2;
    if (desc->num_tokens > 0 && tk >= desc->num_tokens) return -2;
    if (tk > max_tok) max_tok = tk;
    if (tk > 32767) tok_in_i16 = false;
  }
  const int32_t active_tokens = (max_tok >= 0) ? (max_tok + 1) : 0;
  const int32_t zero_init_num_tokens = zero_init ? desc->num_tokens : 0;
  if (zero_init && desc->num_tokens < active_tokens) return -2;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

  /* 1. Optional dynamic per-token FP8 E4M3 quantization of x_lat[0..active_tokens-1]. */
  const auto* x_eff = static_cast<const __nv_bfloat16*>(desc->x_lat_bf16);
  const float* x_scales = nullptr;
  if (desc->emulate_w4a8 && active_tokens > 0) {
    if (!completion_counts || zero_init) {
      // Later groups can reference tokens absent from the first group.
      const int rows = completion_counts ? desc->num_tokens : active_tokens;
      quant_rows_per_token_fp8_bf16_vec_kernel<false><<<rows, 256, 0, cu_stream>>>(
          x_eff, rows, desc->hidden_dim, static_cast<__nv_bfloat16*>(desc->scratch_x_bf16),
          desc->scratch_x_scales_f32, completion_counts);
    }
    x_eff = static_cast<const __nv_bfloat16*>(desc->scratch_x_bf16);
    x_scales = desc->scratch_x_scales_f32;
  }

  auto* mid_ptr = static_cast<__nv_bfloat16*>(desc->scratch_mid_bf16);
  auto* down_ptr = static_cast<__nv_bfloat16*>(desc->scratch_down_bf16);
  const double* silu_lut = int4_silu_f64_lut().ensure(cu_stream);
  if (!silu_lut) return -11;
  const double silu_at_limit =
      (desc->swiglu_limit > 0.0f)
          ? (static_cast<double>(desc->swiglu_limit) / (1.0 + std::exp(-static_cast<double>(desc->swiglu_limit))))
          : 0.0;
  const dim3 gu_grid(static_cast<uint32_t>((desc->inter_dim + 15) / 16),
                     static_cast<uint32_t>(desc->num_experts), 1);
  const dim3 dn_grid(static_cast<uint32_t>((desc->hidden_dim + 15) / 16),
                     static_cast<uint32_t>(desc->num_experts), 1);

  auto launch_inline = [&]<int E, int R>() -> int32_t {
    Int4InlineGuMeta<E, R> gumeta{};
    Int4InlineDnMeta<E> dnmeta{};
    Int4InlineScatterMeta<R> smeta{};
    for (int32_t r = 0; r < desc->total_rows; ++r) {
      const int32_t tok = desc->h_row_to_tok[r];
      gumeta.row_to_tok[r] = static_cast<int16_t>(tok);
      ++smeta.offsets[tok + 1];
    }
    int32_t cursor[8];
    for (int t = 0; t < 8; ++t) {
      cursor[t] = smeta.offsets[t];
      smeta.offsets[t + 1] += smeta.offsets[t];
      smeta.split[t] = split_row ? smeta.offsets[t] : smeta.offsets[t + 1];
    }
    for (int32_t r = 0; r < desc->total_rows; ++r) {
      const int tok = gumeta.row_to_tok[r];
      if (r < split_row) ++smeta.split[tok];
      const int32_t i = cursor[tok]++;
      smeta.rows[i] = static_cast<int16_t>(r);
      smeta.row_weights[i] = desc->h_row_weights[r];
    }
    for (int32_t e = 0; e < desc->num_experts; ++e) {
      const auto& d = desc->h_experts[e];
      gumeta.gate_w[e] = d.gate_w;
      gumeta.gate_s[e] = d.gate_s;
      gumeta.up_w[e] = d.up_w;
      gumeta.up_s[e] = d.up_s;
      gumeta.row_start[e] = static_cast<int16_t>(d.row_start);
      gumeta.m_e[e] = static_cast<int16_t>(d.m_e);
      dnmeta.down_w[e] = d.down_w;
      dnmeta.down_s[e] = d.down_s;
      dnmeta.row_start[e] = static_cast<int16_t>(d.row_start);
      dnmeta.m_e[e] = static_cast<int16_t>(d.m_e);
    }

    if (completion_counts) {
      if (max_me == 1) {
        int4_w4a8_m1_kernel<true><<<gu_grid, 128, 0, cu_stream>>>(
            gumeta, x_eff, x_scales, desc->hidden_dim, desc->inter_dim, mid_ptr,
            desc->swiglu_limit, silu_lut, silu_at_limit, completion_counts, desc->scratch_mid_scales_f32);
        int4_w4a8_m1_kernel<false><<<dn_grid, 128, 0, cu_stream>>>(
            dnmeta, mid_ptr, desc->scratch_mid_scales_f32, desc->inter_dim, desc->hidden_dim,
            down_ptr, 0.f, nullptr, 0.0, nullptr, nullptr);
      } else {
        int4_w4a8_layer_kernel<true><<<gu_grid, 128, 0, cu_stream>>>(
            gumeta, x_eff, x_scales, desc->hidden_dim, desc->inter_dim, mid_ptr,
            desc->swiglu_limit, silu_lut, silu_at_limit, completion_counts, desc->scratch_mid_scales_f32);
        int4_w4a8_layer_kernel<false><<<dn_grid, 128, 0, cu_stream>>>(
            dnmeta, mid_ptr, desc->scratch_mid_scales_f32, desc->inter_dim, desc->hidden_dim,
            down_ptr, 0.f, nullptr, 0.0, nullptr, nullptr);
      }
    } else {
      dispatch_max_me_int4(max_me, [&]<int kMaxM>() {
        if (desc->emulate_w4a8) {
          int4_grouped_gate_up_swiglu_inline_kernel<kMaxM, true><<<gu_grid, 128, 0, cu_stream>>>(
              gumeta, x_eff, x_scales, desc->hidden_dim, desc->inter_dim, desc->swiglu_limit,
              silu_lut, silu_at_limit, mid_ptr);
        } else {
          int4_grouped_gate_up_swiglu_inline_kernel<kMaxM, false><<<gu_grid, 128, 0, cu_stream>>>(
              gumeta, x_eff, x_scales, desc->hidden_dim, desc->inter_dim, desc->swiglu_limit,
              silu_lut, silu_at_limit, mid_ptr);
        }
      });

      const float* mid_scales = nullptr;
      if (desc->emulate_w4a8) {
        quant_rows_per_token_fp8_bf16_inplace_kernel<<<static_cast<uint32_t>(desc->total_rows), 256, 0, cu_stream>>>(
            mid_ptr, desc->total_rows, desc->inter_dim, desc->scratch_mid_scales_f32);
        mid_scales = desc->scratch_mid_scales_f32;
      }

      dispatch_max_me_int4(max_me, [&]<int kMaxM>() {
        if (desc->emulate_w4a8) {
          int4_grouped_down_inline_kernel<kMaxM, true><<<dn_grid, 128, 0, cu_stream>>>(
              dnmeta, mid_ptr, mid_scales, desc->hidden_dim, desc->inter_dim, down_ptr);
        } else {
          int4_grouped_down_inline_kernel<kMaxM, false><<<dn_grid, 128, 0, cu_stream>>>(
              dnmeta, mid_ptr, mid_scales, desc->hidden_dim, desc->inter_dim, down_ptr);
        }
      });

    }

    if (zero_init) {
      if (zero_init_num_tokens > 0) {
        const dim3 sc_grid(static_cast<uint32_t>((desc->hidden_dim + 31) / 32),
                           static_cast<uint32_t>(zero_init_num_tokens), 1);
        int4_scatter_weighted_f64_inline_kernel<true><<<sc_grid, 32, 0, cu_stream>>>(
            down_ptr, smeta, desc->hidden_dim, desc->out_acc_f64);
      }
    } else if (active_tokens > 0) {
      const dim3 sc_grid(static_cast<uint32_t>((desc->hidden_dim + 31) / 32),
                         static_cast<uint32_t>(active_tokens), 1);
      int4_scatter_weighted_f64_inline_kernel<false><<<sc_grid, 32, 0, cu_stream>>>(
          down_ptr, smeta, desc->hidden_dim, desc->out_acc_f64);
    }

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  };
  if (tok_in_i16 && active_tokens <= 8 && zero_init_num_tokens <= 8) {
    if (desc->num_experts <= 16 && desc->total_rows <= 32) {
      return launch_inline.template operator()<16, 32>();
    }
    if (desc->num_experts <= 48 && desc->total_rows <= 96) {
      return launch_inline.template operator()<48, 96>();
    }
    if (desc->num_experts <= kMaxInlineInt4Experts && desc->total_rows <= kMaxInlineInt4Rows) {
      return launch_inline.template operator()<kMaxInlineInt4Experts, kMaxInlineInt4Rows>();
    }
  }

  /* Ring Fallback Path (arbitrary num_experts / total_rows) — forbidden during CUDA Graph capture. */
  if (Int4ActScratch::is_capturing(cu_stream)) return -12;
  const size_t off_experts = 0;
  const size_t off_row_to_tok = align16(off_experts + static_cast<size_t>(desc->num_experts) * sizeof(LoomInt4DecodeExpertDesc));
  const size_t off_row_weights = align16(off_row_to_tok + static_cast<size_t>(desc->total_rows) * sizeof(int32_t));
  const size_t total_meta_bytes = align16(off_row_weights + static_cast<size_t>(desc->total_rows) * sizeof(float));

  std::unique_lock<std::mutex> ring_lk;
  Int4MetaRingSlot* slot = int4_meta_ring().acquire(ring_lk);
  if (!slot || !slot->ensure(total_meta_bytes)) return -11;

  std::memcpy(slot->h_buf + off_experts, desc->h_experts,
              static_cast<size_t>(desc->num_experts) * sizeof(LoomInt4DecodeExpertDesc));
  std::memcpy(slot->h_buf + off_row_to_tok, desc->h_row_to_tok,
              static_cast<size_t>(desc->total_rows) * sizeof(int32_t));
  std::memcpy(slot->h_buf + off_row_weights, desc->h_row_weights,
              static_cast<size_t>(desc->total_rows) * sizeof(float));

  cudaError_t err = cudaMemcpyAsync(slot->d_buf, slot->h_buf, total_meta_bytes, cudaMemcpyHostToDevice, cu_stream);
  if (err != cudaSuccess) {
    clear_cuda_err();
    return -static_cast<int32_t>(err);
  }

  const auto* d_experts = reinterpret_cast<const LoomInt4DecodeExpertDesc*>(slot->d_buf + off_experts);
  const auto* d_row_to_tok = reinterpret_cast<const int32_t*>(slot->d_buf + off_row_to_tok);
  const auto* d_row_weights = reinterpret_cast<const float*>(slot->d_buf + off_row_weights);

  dispatch_max_me_int4(max_me, [&]<int kMaxM>() {
    if (desc->emulate_w4a8) {
      int4_grouped_gate_up_swiglu_ring_kernel<kMaxM, true><<<gu_grid, 128, 0, cu_stream>>>(
          d_experts, d_row_to_tok, x_eff, x_scales, desc->hidden_dim, desc->inter_dim,
          desc->swiglu_limit, silu_lut, silu_at_limit, mid_ptr);
    } else {
      int4_grouped_gate_up_swiglu_ring_kernel<kMaxM, false><<<gu_grid, 128, 0, cu_stream>>>(
          d_experts, d_row_to_tok, x_eff, x_scales, desc->hidden_dim, desc->inter_dim,
          desc->swiglu_limit, silu_lut, silu_at_limit, mid_ptr);
    }
  });

  const float* mid_scales = nullptr;
  if (desc->emulate_w4a8) {
    quant_rows_per_token_fp8_bf16_inplace_kernel<<<static_cast<uint32_t>(desc->total_rows), 256, 0, cu_stream>>>(
        mid_ptr, desc->total_rows, desc->inter_dim, desc->scratch_mid_scales_f32);
    mid_scales = desc->scratch_mid_scales_f32;
  }

  dispatch_max_me_int4(max_me, [&]<int kMaxM>() {
    if (desc->emulate_w4a8) {
      int4_grouped_down_ring_kernel<kMaxM, true><<<dn_grid, 128, 0, cu_stream>>>(
          d_experts, mid_ptr, mid_scales, desc->hidden_dim, desc->inter_dim, down_ptr);
    } else {
      int4_grouped_down_ring_kernel<kMaxM, false><<<dn_grid, 128, 0, cu_stream>>>(
          d_experts, mid_ptr, mid_scales, desc->hidden_dim, desc->inter_dim, down_ptr);
    }
  });

  const int32_t sc_rc = zero_init
      ? loom_cuda_scatter_weighted_set_bf16_to_f64(
            stream, down_ptr, d_row_to_tok, d_row_weights, desc->total_rows,
            zero_init_num_tokens, desc->hidden_dim, desc->out_acc_f64)
      : loom_cuda_scatter_weighted_add_bf16_to_f64(
            stream, down_ptr, d_row_to_tok, d_row_weights, desc->total_rows,
            desc->hidden_dim, desc->out_acc_f64);

  err = cudaGetLastError();
  cudaError_t ev_err = cudaEventRecord(slot->done_event, cu_stream);
  if (ev_err == cudaSuccess) {
    slot->event_recorded = true;
  } else {
    clear_cuda_err();
    slot->faulted = true;
    return -static_cast<int32_t>(ev_err);
  }
  if (sc_rc != 0) return sc_rc;
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

}  // namespace

namespace loom_kernel_cuda {

void release_int4_g128_moe_scratch() {
  int4_act_scratch().release();
  int4_meta_ring().release_all();
  int4_silu_f64_lut().release();
}

}  // namespace loom_kernel_cuda

extern "C" {

int32_t loom_cuda_dequant_int4_g128_to_bf16(
    void* stream,
    const void* src_i32_packed,
    const void* group_scales_bf16,
    int32_t n,
    int32_t k,
    void* out_bf16) {
  if (n < 0 || k <= 0) return -1;
  if (n == 0) return 0;
  if ((k & 127) != 0) return -2;
  if (!src_i32_packed || !group_scales_bf16 || !out_bf16) return -1;

  const uint32_t blocks = static_cast<uint32_t>((n + 7) / 8);
  dequant_int4_g128_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(src_i32_packed),
      static_cast<const __nv_bfloat16*>(group_scales_bf16),
      n, k, static_cast<__nv_bfloat16*>(out_bf16));
  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_int4_g128_gemm_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_i32_packed,
    const void* b_group_scales_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    bool emulate_w4a8,
    float alpha,
    float beta,
    void* d_bf16,
    void* dequant_scratch_bf16_opt) {
  return int4_g128_gemm_impl<false>(
      stream, a_bf16, b_i32_packed, b_group_scales_bf16,
      m, n, k, emulate_w4a8, alpha, beta, d_bf16, dequant_scratch_bf16_opt);
}

int32_t loom_cuda_int4_g128_gemm_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_i32_packed,
    const void* b_group_scales_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    bool emulate_w4a8,
    float alpha,
    float beta,
    float* d_f32,
    void* dequant_scratch_bf16_opt) {
  return int4_g128_gemm_impl<true>(
      stream, a_bf16, b_i32_packed, b_group_scales_bf16,
      m, n, k, emulate_w4a8, alpha, beta, d_f32, dequant_scratch_bf16_opt);
}

int32_t loom_cuda_int4_g128_decode_layer_f64(
    void* stream, const LoomInt4DecodeMoeDesc* desc, bool first_group,
    uint32_t* completion_counts, int32_t split_row) {
  if (!desc || !desc->emulate_w4a8 || !completion_counts || desc->num_tokens <= 0 ||
      desc->num_tokens > 8 || desc->total_rows <= 0 || split_row < 0 || split_row >= desc->total_rows ||
      (split_row && (desc->num_experts > kMaxInlineInt4Experts || desc->total_rows > kMaxInlineInt4Rows))) {
    return -1;
  }
  return int4_g128_decode_moe_f64_impl(stream, desc, first_group, completion_counts, split_row);
}

int32_t loom_cuda_int4_g128_decode_moe_f64(void* stream, const LoomInt4DecodeMoeDesc* desc) {
  return int4_g128_decode_moe_f64_impl(stream, desc, /*zero_init=*/false);
}

int32_t loom_cuda_int4_g128_decode_moe_set_f64(void* stream, const LoomInt4DecodeMoeDesc* desc) {
  return int4_g128_decode_moe_f64_impl(stream, desc, /*zero_init=*/true);
}

}  // extern "C"
