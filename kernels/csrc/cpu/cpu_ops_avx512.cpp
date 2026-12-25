/*
 * Isolated x86_64 AVX-512-BF16 leaf compute kernels (runtime CPUID-dispatched).
 *
 * Compiled ONLY with explicit ISA flags (-mavx2 -mfma -mf16c -mavx512f -mavx512bw
 * -mavx512vl -mavx512vbmi -mavx512bf16, never -march=native) and strictly ZERO STL
 * containers or global constructors so no COMDAT or .init_array instruction can ever
 * leak AVX-512 instructions into portable baseline code on non-AVX512 CPUs.
 */
#include "cpu_ops_avx512.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

namespace loom_cpu_avx512 {

namespace {

constexpr int32_t kReduceColTile = 64;

inline int32_t min_i32(int32_t a, int32_t b) { return (a < b) ? a : b; }

alignas(64) constexpr float kE2M1LutF32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

alignas(64) constexpr uint16_t kE2M1LutBF16[16] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
};

/* Exact uint4b8 (nibble - 8 in [-8, +7]) 16-entry BF16 LUT for vdpbf16ps. */
alignas(64) constexpr uint16_t kInt4B8LutBF16[16] = {
    0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
    0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
};

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline uint8_t encode_ue4m3_rn(float val) {
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu;
  if (val < 0.015625f) {
    const float rounded = val + 16384.0f;
    uint32_t rbits;
    std::memcpy(&rbits, &rounded, sizeof(rbits));
    return static_cast<uint8_t>(rbits - 0x46800000u);
  }
  uint32_t bits;
  std::memcpy(&bits, &val, sizeof(bits));
  bits += 0x0007FFFFu + ((bits >> 20) & 1u);
  return static_cast<uint8_t>((bits >> 20) - 0x3C0u);
}

inline uint8_t encode_ue8m0_ceil_f32(float amax, float floor_val, float inv_max) {
  const float v = std::fmax(amax, floor_val) * inv_max;
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t exp_u = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  uint32_t e = exp_u + ((man != 0u) ? 1u : 0u);
  if (e < 1u) e = 1u;
  if (e > 254u) e = 254u;
  return static_cast<uint8_t>(e);
}

inline float dsv41_clamped_swiglu_f64(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  const double gd = static_cast<double>(g);
  const double ud = static_cast<double>(u);
  return static_cast<float>((gd / (1.0 + std::exp(-gd))) * ud);
}

struct Fp8ToBf16Luts {
  __m512i t0;
  __m512i t1;
  __m512i t2;
  __m512i t3;
  __m512i c_0x40;
  __m512i c_0x80;
  __m512i c_0xFF;
  __m512i c_sgn16;
};

static inline __m512bh cast_si512_bh(__m512i v) {
  __m512bh r;
  std::memcpy(&r, &v, sizeof(r));
  return r;
}

static inline __m256i cast_bh256_si256(__m256bh v) {
  __m256i r;
  std::memcpy(&r, &v, sizeof(r));
  return r;
}

static inline Fp8ToBf16Luts load_fp8_to_bf16_luts(const uint16_t* lut) {
  Fp8ToBf16Luts l{};
  l.t0 = _mm512_load_si512(reinterpret_cast<const void*>(lut + 0));
  l.t1 = _mm512_load_si512(reinterpret_cast<const void*>(lut + 32));
  l.t2 = _mm512_load_si512(reinterpret_cast<const void*>(lut + 64));
  l.t3 = _mm512_load_si512(reinterpret_cast<const void*>(lut + 96));
  l.c_0x40 = _mm512_set1_epi16(0x0040);
  l.c_0x80 = _mm512_set1_epi16(0x0080);
  l.c_0xFF = _mm512_set1_epi16(0x00FF);
  l.c_sgn16 = _mm512_set1_epi16(static_cast<short>(0x8000u));
  return l;
}

static inline __m512i fp8_32_u16_to_bf16(__m512i q16, const Fp8ToBf16Luts& l) {
  const __m512i lo = _mm512_permutex2var_epi16(l.t0, q16, l.t1);
  const __m512i hi = _mm512_permutex2var_epi16(l.t2, q16, l.t3);
  const __mmask32 m_hi = _mm512_test_epi16_mask(q16, l.c_0x40);
  const __m512i mag = _mm512_mask_mov_epi16(lo, m_hi, hi);
  const __mmask32 m_sgn = static_cast<__mmask32>(
      _mm512_test_epi16_mask(q16, l.c_0x80) & _mm512_cmpneq_epi16_mask(q16, l.c_0xFF));
  return _mm512_or_si512(mag, _mm512_maskz_mov_epi16(m_sgn, l.c_sgn16));
}

static inline __m256i f32x16_to_bf16_rn_exact(__m512 x) {
  const __m512i bits = _mm512_castps_si512(x);
  const __m512i abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFFFF));
  const __mmask16 m_nan = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_set1_epi32(0x7F800000));
  const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
  const __m512i rounded = _mm512_srli_epi32(
      _mm512_add_epi32(_mm512_add_epi32(bits, _mm512_set1_epi32(0x7FFF)), lsb), 16);
  const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(0x0040));
  return _mm512_cvtepi32_epi16(_mm512_mask_mov_epi32(rounded, m_nan, nan_val));
}

static inline __m512d avx512_exp_pd(__m512d x) {
  const __m512d c_lo = _mm512_set1_pd(-745.0);
  const __m512d c_hi = _mm512_set1_pd(710.0);
  const __m512d xc = _mm512_max_pd(c_lo, _mm512_min_pd(c_hi, x));
  const __m512d c_inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
  const __m512d c_ln2_hi = _mm512_set1_pd(0x1.62e42fefa3800p-1);
  const __m512d c_ln2_lo = _mm512_set1_pd(0x1.ef35793c76730p-45);
  const __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(xc, c_inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512d r = _mm512_fnmadd_pd(k, c_ln2_lo, _mm512_fnmadd_pd(k, c_ln2_hi, xc));
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d r8 = _mm512_mul_pd(r4, r4);

  const __m512d c1 = _mm512_set1_pd(1.0);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(1.0 / 6.0);
  const __m512d c4 = _mm512_set1_pd(1.0 / 24.0);
  const __m512d c5 = _mm512_set1_pd(1.0 / 120.0);
  const __m512d c6 = _mm512_set1_pd(1.0 / 720.0);
  const __m512d c7 = _mm512_set1_pd(1.0 / 5040.0);
  const __m512d c8 = _mm512_set1_pd(1.0 / 40320.0);
  const __m512d c9 = _mm512_set1_pd(1.0 / 362880.0);
  const __m512d c10 = _mm512_set1_pd(1.0 / 3628800.0);
  const __m512d c11 = _mm512_set1_pd(1.0 / 39916800.0);
  const __m512d c12 = _mm512_set1_pd(1.0 / 479001600.0);
  const __m512d c13 = _mm512_set1_pd(1.0 / 6227020800.0);

  const __m512d p01 = _mm512_fmadd_pd(r, c1, c1);
  const __m512d p23 = _mm512_fmadd_pd(r, c3, c2);
  const __m512d p45 = _mm512_fmadd_pd(r, c5, c4);
  const __m512d p67 = _mm512_fmadd_pd(r, c7, c6);
  const __m512d p89 = _mm512_fmadd_pd(r, c9, c8);
  const __m512d p1011 = _mm512_fmadd_pd(r, c11, c10);
  const __m512d p1213 = _mm512_fmadd_pd(r, c13, c12);

  const __m512d p03 = _mm512_fmadd_pd(r2, p23, p01);
  const __m512d p47 = _mm512_fmadd_pd(r2, p67, p45);
  const __m512d p811 = _mm512_fmadd_pd(r2, p1011, p89);
  const __m512d p07 = _mm512_fmadd_pd(r4, p47, p03);
  const __m512d p813 = _mm512_fmadd_pd(r4, p1213, p811);
  const __m512d poly = _mm512_fmadd_pd(r8, p813, p07);
  return _mm512_scalef_pd(poly, k);
}

static inline __m512i unpack_e2m1_32_to_bf16(const uint8_t* w16, const __m512i lut_zmm) {
  const __m128i packed16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w16));
  const __m256i p16 = _mm256_cvtepu8_epi16(packed16);
  const __m256i lo_m = _mm256_and_si256(p16, _mm256_set1_epi16(0x000F));
  const __m256i hi_m = _mm256_and_si256(_mm256_slli_epi16(p16, 4), _mm256_set1_epi16(0x0F00));
  const __m256i idx32_8 = _mm256_or_si256(lo_m, hi_m);
  const __m512i idx32_16 = _mm512_cvtepu8_epi16(idx32_8);
  return _mm512_permutexvar_epi16(idx32_16, lut_zmm);
}

static inline __m512 broadcast_pair_scales(float s0, float s1) {
  const __m256 lo = _mm256_set1_ps(s0);
  const __m256 hi = _mm256_set1_ps(s1);
  return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

template <typename Fn>
inline void dispatch_mc_1_8(int32_t mc, Fn&& fn) {
  switch (mc) {
    case 1: fn(std::integral_constant<int, 1>{}); break;
    case 2: fn(std::integral_constant<int, 2>{}); break;
    case 3: fn(std::integral_constant<int, 3>{}); break;
    case 4: fn(std::integral_constant<int, 4>{}); break;
    case 5: fn(std::integral_constant<int, 5>{}); break;
    case 6: fn(std::integral_constant<int, 6>{}); break;
    case 7: fn(std::integral_constant<int, 7>{}); break;
    default: fn(std::integral_constant<int, 8>{}); break;
  }
}

template <int kM>
static void compute_nvfp4_rows_mtiled(
    const uint8_t* w_nvfp4,
    const uint8_t* s_e4m3,
    float tensor_scale,
    const uint16_t* x_bf16,
    float* y_fp32,
    int32_t m_start,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end,
    const float* ue4m3_lut) {
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_blocks = k_dim / 16;
  const __m256i lut_bf16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE2M1LutBF16));
  const __m512i lut_zmm = _mm512_broadcast_i64x4(lut_bf16);
  const __m512 zero_ps = _mm512_setzero_ps();

  const uint16_t* x_ptrs[kM];
  for (int m = 0; m < kM; ++m) {
    x_ptrs[m] = x_bf16 + static_cast<size_t>(m_start + m) * k_dim;
  }

  int32_t n = row_begin;
  if constexpr (kM == 1) {
    const uint16_t* xp0 = x_ptrs[0];
    for (; n + 3 < row_end; n += 4) {
      const uint8_t* w0 = w_nvfp4 + static_cast<size_t>(n) * k_bytes;
      const uint8_t* w1 = w0 + k_bytes;
      const uint8_t* w2 = w1 + k_bytes;
      const uint8_t* w3 = w2 + k_bytes;
      const uint8_t* s0 = s_e4m3 + static_cast<size_t>(n) * k_blocks;
      const uint8_t* s1 = s0 + k_blocks;
      const uint8_t* s2 = s1 + k_blocks;
      const uint8_t* s3 = s2 + k_blocks;
      if (n + 7 < row_end) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w2 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w3 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
      }
      __m512 a0 = zero_ps, a1 = zero_ps, a2 = zero_ps, a3 = zero_ps;
      int32_t b = 0;
      for (; b + 1 < k_blocks; b += 2) {
        if ((b & 7) == 0 && b + 24 < k_blocks) {
          _mm_prefetch(reinterpret_cast<const char*>(w0 + (b + 24) * 8), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w1 + (b + 24) * 8), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w2 + (b + 24) * 8), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w3 + (b + 24) * 8), _MM_HINT_T0);
        }
        const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(xp0 + b * 16));
        const __m512i wb0 = unpack_e2m1_32_to_bf16(w0 + b * 8, lut_zmm);
        const __m512i wb1 = unpack_e2m1_32_to_bf16(w1 + b * 8, lut_zmm);
        const __m512i wb2 = unpack_e2m1_32_to_bf16(w2 + b * 8, lut_zmm);
        const __m512i wb3 = unpack_e2m1_32_to_bf16(w3 + b * 8, lut_zmm);
        const __m512 sc0 = broadcast_pair_scales(ue4m3_lut[s0[b]], ue4m3_lut[s0[b + 1]]);
        const __m512 sc1 = broadcast_pair_scales(ue4m3_lut[s1[b]], ue4m3_lut[s1[b + 1]]);
        const __m512 sc2 = broadcast_pair_scales(ue4m3_lut[s2[b]], ue4m3_lut[s2[b + 1]]);
        const __m512 sc3 = broadcast_pair_scales(ue4m3_lut[s3[b]], ue4m3_lut[s3[b + 1]]);
        a0 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb0)), sc0, a0);
        a1 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb1)), sc1, a1);
        a2 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb2)), sc2, a2);
        a3 = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb3)), sc3, a3);
      }
      float sum0 = _mm512_reduce_add_ps(a0), sum1 = _mm512_reduce_add_ps(a1);
      float sum2 = _mm512_reduce_add_ps(a2), sum3 = _mm512_reduce_add_ps(a3);
      for (int32_t bb = b; bb < k_blocks; ++bb) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int32_t i = 0; i < 16; i += 2) {
          const float xv0 = bf16_to_f32(xp0[bb * 16 + i]), xv1 = bf16_to_f32(xp0[bb * 16 + i + 1]);
          const uint8_t b0 = w0[bb * 8 + i / 2], b1 = w1[bb * 8 + i / 2];
          const uint8_t b2 = w2[bb * 8 + i / 2], b3 = w3[bb * 8 + i / 2];
          t0 += xv0 * kE2M1LutF32[b0 & 0xF] + xv1 * kE2M1LutF32[(b0 >> 4) & 0xF];
          t1 += xv0 * kE2M1LutF32[b1 & 0xF] + xv1 * kE2M1LutF32[(b1 >> 4) & 0xF];
          t2 += xv0 * kE2M1LutF32[b2 & 0xF] + xv1 * kE2M1LutF32[(b2 >> 4) & 0xF];
          t3 += xv0 * kE2M1LutF32[b3 & 0xF] + xv1 * kE2M1LutF32[(b3 >> 4) & 0xF];
        }
        sum0 += t0 * ue4m3_lut[s0[bb]]; sum1 += t1 * ue4m3_lut[s1[bb]];
        sum2 += t2 * ue4m3_lut[s2[bb]]; sum3 += t3 * ue4m3_lut[s3[bb]];
      }
      float* ym = y_fp32 + static_cast<size_t>(m_start) * n_dim;
      ym[n] = sum0 * tensor_scale; ym[n + 1] = sum1 * tensor_scale;
      ym[n + 2] = sum2 * tensor_scale; ym[n + 3] = sum3 * tensor_scale;
    }
  }
  for (; n + 1 < row_end; n += 2) {
    const uint8_t* w0 = w_nvfp4 + static_cast<size_t>(n) * k_bytes;
    const uint8_t* w1 = w0 + k_bytes;
    const uint8_t* s0 = s_e4m3 + static_cast<size_t>(n) * k_blocks;
    const uint8_t* s1 = s0 + k_blocks;
    if (n + 3 < row_end) {
      _mm_prefetch(reinterpret_cast<const char*>(w0 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(w1 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(s0 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
    }

    __m512 acc0[kM];
    __m512 acc1[kM];
    for (int m = 0; m < kM; ++m) {
      acc0[m] = zero_ps;
      acc1[m] = zero_ps;
    }

    int32_t b = 0;
    for (; b + 1 < k_blocks; b += 2) {
      if ((b & 7) == 0 && b + 24 < k_blocks) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + (b + 24) * 8), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + (b + 24) * 8), _MM_HINT_T0);
      }
      const __m512i wb0 = unpack_e2m1_32_to_bf16(w0 + b * 8, lut_zmm);
      const __m512i wb1 = unpack_e2m1_32_to_bf16(w1 + b * 8, lut_zmm);
      const __m512 sc0 = broadcast_pair_scales(ue4m3_lut[s0[b]], ue4m3_lut[s0[b + 1]]);
      const __m512 sc1 = broadcast_pair_scales(ue4m3_lut[s1[b]], ue4m3_lut[s1[b + 1]]);

      for (int m = 0; m < kM; ++m) {
        const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + b * 16));
        const __m512 p0 = _mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb0));
        const __m512 p1 = _mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb1));
        acc0[m] = _mm512_fmadd_ps(p0, sc0, acc0[m]);
        acc1[m] = _mm512_fmadd_ps(p1, sc1, acc1[m]);
      }
    }

    for (int m = 0; m < kM; ++m) {
      float sum0 = _mm512_reduce_add_ps(acc0[m]);
      float sum1 = _mm512_reduce_add_ps(acc1[m]);
      const uint16_t* xr = x_ptrs[m];
      for (int32_t bb = b; bb < k_blocks; ++bb) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int32_t i = 0; i < 16; i += 2) {
          const float xv0 = bf16_to_f32(xr[bb * 16 + i]);
          const float xv1 = bf16_to_f32(xr[bb * 16 + i + 1]);
          const uint8_t b0 = w0[bb * 8 + i / 2];
          const uint8_t b1 = w1[bb * 8 + i / 2];
          t0 += xv0 * kE2M1LutF32[b0 & 0xF] + xv1 * kE2M1LutF32[(b0 >> 4) & 0xF];
          t1 += xv0 * kE2M1LutF32[b1 & 0xF] + xv1 * kE2M1LutF32[(b1 >> 4) & 0xF];
        }
        sum0 += t0 * ue4m3_lut[s0[bb]];
        sum1 += t1 * ue4m3_lut[s1[bb]];
      }
      float* ym = y_fp32 + static_cast<size_t>(m_start + m) * n_dim;
      ym[n] = sum0 * tensor_scale;
      ym[n + 1] = sum1 * tensor_scale;
    }
  }

  for (; n < row_end; ++n) {
    const uint8_t* w0 = w_nvfp4 + static_cast<size_t>(n) * k_bytes;
    const uint8_t* s0 = s_e4m3 + static_cast<size_t>(n) * k_blocks;
    __m512 acc0[kM];
    for (int m = 0; m < kM; ++m) acc0[m] = zero_ps;

    int32_t b = 0;
    for (; b + 1 < k_blocks; b += 2) {
      if (b + 16 < k_blocks) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + (b + 16) * 8), _MM_HINT_T0);
      }
      const __m512i wb0 = unpack_e2m1_32_to_bf16(w0 + b * 8, lut_zmm);
      const __m512 sc0 = broadcast_pair_scales(ue4m3_lut[s0[b]], ue4m3_lut[s0[b + 1]]);
      for (int m = 0; m < kM; ++m) {
        const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + b * 16));
        const __m512 p0 = _mm512_dpbf16_ps(zero_ps, cast_si512_bh(xv), cast_si512_bh(wb0));
        acc0[m] = _mm512_fmadd_ps(p0, sc0, acc0[m]);
      }
    }

    for (int m = 0; m < kM; ++m) {
      float sum0 = _mm512_reduce_add_ps(acc0[m]);
      const uint16_t* xr = x_ptrs[m];
      for (int32_t bb = b; bb < k_blocks; ++bb) {
        float t0 = 0.0f;
        for (int32_t i = 0; i < 16; i += 2) {
          const uint8_t byte = w0[bb * 8 + i / 2];
          t0 += bf16_to_f32(xr[bb * 16 + i]) * kE2M1LutF32[byte & 0xF] +
                bf16_to_f32(xr[bb * 16 + i + 1]) * kE2M1LutF32[(byte >> 4) & 0xF];
        }
        sum0 += t0 * ue4m3_lut[s0[bb]];
      }
      y_fp32[static_cast<size_t>(m_start + m) * n_dim + n] = sum0 * tensor_scale;
    }
  }
}

static inline __m512d mxfp4_dp32_to_8pd(__m512i wv, __m512i xv, __m512 zero_ps) {
  const __m512 d = _mm512_dpbf16_ps(zero_ps, cast_si512_bh(wv), cast_si512_bh(xv));
  const __m256 d8 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm512_extractf32x8_ps(d, 1));
  return _mm512_cvtps_pd(d8);
}

static inline __m256d mxfp4_hsum4_8pd(__m512d p0, __m512d p1, __m512d p2, __m512d p3) {
  const __m512d t01 = _mm512_add_pd(_mm512_unpacklo_pd(p0, p1), _mm512_unpackhi_pd(p0, p1));
  const __m512d t23 = _mm512_add_pd(_mm512_unpacklo_pd(p2, p3), _mm512_unpackhi_pd(p2, p3));
  const __m256d q01 = _mm256_add_pd(_mm512_castpd512_pd256(t01), _mm512_extractf64x4_pd(t01, 1));
  const __m256d q23 = _mm256_add_pd(_mm512_castpd512_pd256(t23), _mm512_extractf64x4_pd(t23, 1));
  return _mm256_add_pd(_mm256_permute2f128_pd(q01, q23, 0x20), _mm256_permute2f128_pd(q01, q23, 0x31));
}

static inline __m128d mxfp4_hsum2_8pd(__m512d p0, __m512d p1) {
  const __m512d t01 = _mm512_add_pd(_mm512_unpacklo_pd(p0, p1), _mm512_unpackhi_pd(p0, p1));
  const __m256d q01 = _mm256_add_pd(_mm512_castpd512_pd256(t01), _mm512_extractf64x4_pd(t01, 1));
  return _mm_add_pd(_mm256_castpd256_pd128(q01), _mm256_extractf128_pd(q01, 1));
}

static inline double mxfp4_hsum1_8pd(__m512d p0) {
  const __m256d s4 = _mm256_add_pd(_mm512_castpd512_pd256(p0), _mm512_extractf64x4_pd(p0, 1));
  const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
}

template <int MC>
static void compute_mxfp4_rows_mc(
    const uint8_t* w_fp4,
    const uint8_t* w_ue8m0,
    const uint16_t* x_q_bf16,
    const uint8_t* x_ue8m0,
    float* y_fp32,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end,
    const double* ue8m0_f64_lut) {
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_blocks = k_dim / 32;
  const __m512i lut_zmm = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(kE2M1LutBF16)));
  const __m512 zero_ps = _mm512_setzero_ps();

  double x_sc_local[MC][256];
  const bool use_local_xsc = (k_blocks <= 256);
  if (use_local_xsc) {
    for (int t = 0; t < MC; ++t) {
      const uint8_t* xs_row = x_ue8m0 + static_cast<size_t>(t) * k_blocks;
      for (int32_t b = 0; b < k_blocks; ++b) x_sc_local[t][b] = ue8m0_f64_lut[xs_row[b]];
    }
  }
  const uint16_t* x_ptrs[MC];
  for (int t = 0; t < MC; ++t) x_ptrs[t] = x_q_bf16 + static_cast<size_t>(t) * k_dim;

  auto run_body = [&](auto local_tag) {
    constexpr bool kLocal = decltype(local_tag)::value;
    int32_t n = row_begin;
    if constexpr (MC <= 8) {
      for (; n + 3 < row_end; n += 4) {
        const uint8_t* w0 = w_fp4 + static_cast<size_t>(n) * k_bytes;
        const uint8_t* w1 = w0 + k_bytes;
        const uint8_t* w2 = w1 + k_bytes;
        const uint8_t* w3 = w2 + k_bytes;
        const uint8_t* s0 = w_ue8m0 + static_cast<size_t>(n) * k_blocks;
        const uint8_t* s1 = s0 + k_blocks;
        const uint8_t* s2 = s1 + k_blocks;
        const uint8_t* s3 = s2 + k_blocks;
        if (n + 7 < row_end) {
          _mm_prefetch(reinterpret_cast<const char*>(w0 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w1 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w2 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w3 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(s0 + static_cast<size_t>(4) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(s1 + static_cast<size_t>(4) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(s2 + static_cast<size_t>(4) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(s3 + static_cast<size_t>(4) * k_blocks), _MM_HINT_T0);
        }
        __m256d acc4[MC];
        for (int t = 0; t < MC; ++t) acc4[t] = _mm256_setzero_pd();
        for (int32_t b = 0; b < k_blocks; ++b) {
          if ((b & 3) == 0 && b + 24 < k_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + (b + 24) * 16), _MM_HINT_T0);
          }
          const __m512i wv0 = unpack_e2m1_32_to_bf16(w0 + b * 16, lut_zmm);
          const __m512i wv1 = unpack_e2m1_32_to_bf16(w1 + b * 16, lut_zmm);
          const __m512i wv2 = unpack_e2m1_32_to_bf16(w2 + b * 16, lut_zmm);
          const __m512i wv3 = unpack_e2m1_32_to_bf16(w3 + b * 16, lut_zmm);
          const __m256d ws4 = _mm256_set_pd(
              ue8m0_f64_lut[s3[b]], ue8m0_f64_lut[s2[b]], ue8m0_f64_lut[s1[b]], ue8m0_f64_lut[s0[b]]);
          for (int t = 0; t < MC; ++t) {
            const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[t] + b * 32));
            const double xs = kLocal ? x_sc_local[t][b] : ue8m0_f64_lut[x_ue8m0[static_cast<size_t>(t) * k_blocks + b]];
            const __m256d bsum4 = mxfp4_hsum4_8pd(
                mxfp4_dp32_to_8pd(wv0, xv, zero_ps),
                mxfp4_dp32_to_8pd(wv1, xv, zero_ps),
                mxfp4_dp32_to_8pd(wv2, xv, zero_ps),
                mxfp4_dp32_to_8pd(wv3, xv, zero_ps));
            acc4[t] = _mm256_fmadd_pd(bsum4, _mm256_mul_pd(_mm256_set1_pd(xs), ws4), acc4[t]);
          }
        }
        for (int t = 0; t < MC; ++t) {
          _mm_storeu_ps(y_fp32 + static_cast<size_t>(t) * n_dim + n, _mm256_cvtpd_ps(acc4[t]));
        }
      }
    }

    for (; n < row_end; ++n) {
      const uint8_t* w0 = w_fp4 + static_cast<size_t>(n) * k_bytes;
      const uint8_t* s0 = w_ue8m0 + static_cast<size_t>(n) * k_blocks;
      if (n + 2 < row_end) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(s0 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
      }
      double acc[MC];
      for (int t = 0; t < MC; ++t) acc[t] = 0.0;
      for (int32_t b = 0; b < k_blocks; ++b) {
        if ((b & 3) == 0 && b + 24 < k_blocks) _mm_prefetch(reinterpret_cast<const char*>(w0 + (b + 24) * 16), _MM_HINT_T0);
        const __m512i wv = unpack_e2m1_32_to_bf16(w0 + b * 16, lut_zmm);
        const double ws = ue8m0_f64_lut[s0[b]];
        for (int t = 0; t < MC; ++t) {
          const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[t] + b * 32));
          const double xs = kLocal ? x_sc_local[t][b] : ue8m0_f64_lut[x_ue8m0[static_cast<size_t>(t) * k_blocks + b]];
          const double bsum = mxfp4_hsum1_8pd(mxfp4_dp32_to_8pd(wv, xv, zero_ps));
          acc[t] += bsum * (ws * xs);
        }
      }
      for (int t = 0; t < MC; ++t) y_fp32[static_cast<size_t>(t) * n_dim + n] = static_cast<float>(acc[t]);
    }
  };
  if (use_local_xsc) run_body(std::true_type{});
  else run_body(std::false_type{});
}

template <int MC>
static void compute_mxfp4_gate_up_mc(
    const uint8_t* w1_fp4,
    const uint8_t* w1_ue8m0,
    const uint8_t* w3_fp4,
    const uint8_t* w3_ue8m0,
    const uint16_t* x_q_bf16,
    const uint8_t* x_ue8m0,
    float* g_fp32,
    float* u_fp32,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end,
    const double* ue8m0_f64_lut) {
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_blocks = k_dim / 32;
  const __m512i lut_zmm = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(kE2M1LutBF16)));
  const __m512 zero_ps = _mm512_setzero_ps();

  double x_sc_local[MC][256];
  const bool use_local_xsc = (k_blocks <= 256);
  if (use_local_xsc) {
    for (int t = 0; t < MC; ++t) {
      const uint8_t* xs_row = x_ue8m0 + static_cast<size_t>(t) * k_blocks;
      for (int32_t b = 0; b < k_blocks; ++b) x_sc_local[t][b] = ue8m0_f64_lut[xs_row[b]];
    }
  }
  const uint16_t* x_ptrs[MC];
  for (int t = 0; t < MC; ++t) x_ptrs[t] = x_q_bf16 + static_cast<size_t>(t) * k_dim;

  auto run_body = [&](auto local_tag) {
    constexpr bool kLocal = decltype(local_tag)::value;
    int32_t n = row_begin;
    if constexpr (MC <= 8) {
      for (; n + 1 < row_end; n += 2) {
        const uint8_t* wg0 = w1_fp4 + static_cast<size_t>(n) * k_bytes;
        const uint8_t* wg1 = wg0 + k_bytes;
        const uint8_t* wu0 = w3_fp4 + static_cast<size_t>(n) * k_bytes;
        const uint8_t* wu1 = wu0 + k_bytes;
        const uint8_t* sg0 = w1_ue8m0 + static_cast<size_t>(n) * k_blocks;
        const uint8_t* sg1 = sg0 + k_blocks;
        const uint8_t* su0 = w3_ue8m0 + static_cast<size_t>(n) * k_blocks;
        const uint8_t* su1 = su0 + k_blocks;
        if (n + 3 < row_end) {
          _mm_prefetch(reinterpret_cast<const char*>(wg0 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wg1 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wu0 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wu1 + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(sg0 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(sg1 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(su0 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(su1 + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
        }
        __m256d acc4[MC];
        for (int t = 0; t < MC; ++t) acc4[t] = _mm256_setzero_pd();
        for (int32_t b = 0; b < k_blocks; ++b) {
          if ((b & 3) == 0 && b + 24 < k_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(wg0 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wg1 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wu0 + (b + 24) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wu1 + (b + 24) * 16), _MM_HINT_T0);
          }
          const __m512i wvg0 = unpack_e2m1_32_to_bf16(wg0 + b * 16, lut_zmm);
          const __m512i wvg1 = unpack_e2m1_32_to_bf16(wg1 + b * 16, lut_zmm);
          const __m512i wvu0 = unpack_e2m1_32_to_bf16(wu0 + b * 16, lut_zmm);
          const __m512i wvu1 = unpack_e2m1_32_to_bf16(wu1 + b * 16, lut_zmm);
          const __m256d ws4 = _mm256_set_pd(
              ue8m0_f64_lut[su1[b]], ue8m0_f64_lut[su0[b]], ue8m0_f64_lut[sg1[b]], ue8m0_f64_lut[sg0[b]]);
          for (int t = 0; t < MC; ++t) {
            const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[t] + b * 32));
            const double xs = kLocal ? x_sc_local[t][b] : ue8m0_f64_lut[x_ue8m0[static_cast<size_t>(t) * k_blocks + b]];
            const __m256d bsum4 = mxfp4_hsum4_8pd(
                mxfp4_dp32_to_8pd(wvg0, xv, zero_ps),
                mxfp4_dp32_to_8pd(wvg1, xv, zero_ps),
                mxfp4_dp32_to_8pd(wvu0, xv, zero_ps),
                mxfp4_dp32_to_8pd(wvu1, xv, zero_ps));
            acc4[t] = _mm256_fmadd_pd(bsum4, _mm256_mul_pd(_mm256_set1_pd(xs), ws4), acc4[t]);
          }
        }
        for (int t = 0; t < MC; ++t) {
          alignas(32) double out4[4];
          _mm256_store_pd(out4, acc4[t]);
          g_fp32[static_cast<size_t>(t) * n_dim + n] = static_cast<float>(out4[0]);
          g_fp32[static_cast<size_t>(t) * n_dim + n + 1] = static_cast<float>(out4[1]);
          u_fp32[static_cast<size_t>(t) * n_dim + n] = static_cast<float>(out4[2]);
          u_fp32[static_cast<size_t>(t) * n_dim + n + 1] = static_cast<float>(out4[3]);
        }
      }
    }

    for (; n < row_end; ++n) {
      const uint8_t* wg = w1_fp4 + static_cast<size_t>(n) * k_bytes;
      const uint8_t* wu = w3_fp4 + static_cast<size_t>(n) * k_bytes;
      const uint8_t* sg = w1_ue8m0 + static_cast<size_t>(n) * k_blocks;
      const uint8_t* su = w3_ue8m0 + static_cast<size_t>(n) * k_blocks;
      if (n + 2 < row_end) {
        _mm_prefetch(reinterpret_cast<const char*>(wg + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wu + static_cast<size_t>(2) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(sg + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(su + static_cast<size_t>(2) * k_blocks), _MM_HINT_T0);
      }
      __m128d acc2[MC];
      for (int t = 0; t < MC; ++t) acc2[t] = _mm_setzero_pd();
      for (int32_t b = 0; b < k_blocks; ++b) {
        if ((b & 3) == 0 && b + 24 < k_blocks) {
          _mm_prefetch(reinterpret_cast<const char*>(wg + (b + 24) * 16), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wu + (b + 24) * 16), _MM_HINT_T0);
        }
        const __m512i wvg = unpack_e2m1_32_to_bf16(wg + b * 16, lut_zmm);
        const __m512i wvu = unpack_e2m1_32_to_bf16(wu + b * 16, lut_zmm);
        const __m128d ws2 = _mm_set_pd(ue8m0_f64_lut[su[b]], ue8m0_f64_lut[sg[b]]);
        for (int t = 0; t < MC; ++t) {
          const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[t] + b * 32));
          const double xs = kLocal ? x_sc_local[t][b] : ue8m0_f64_lut[x_ue8m0[static_cast<size_t>(t) * k_blocks + b]];
          const __m128d bsum2 = mxfp4_hsum2_8pd(
              mxfp4_dp32_to_8pd(wvg, xv, zero_ps),
              mxfp4_dp32_to_8pd(wvu, xv, zero_ps));
          acc2[t] = _mm_fmadd_pd(bsum2, _mm_mul_pd(_mm_set1_pd(xs), ws2), acc2[t]);
        }
      }
      for (int t = 0; t < MC; ++t) {
        alignas(16) double out2[2];
        _mm_store_pd(out2, acc2[t]);
        g_fp32[static_cast<size_t>(t) * n_dim + n] = static_cast<float>(out2[0]);
        u_fp32[static_cast<size_t>(t) * n_dim + n] = static_cast<float>(out2[1]);
      }
    }
  };
  if (use_local_xsc) run_body(std::true_type{});
  else run_body(std::false_type{});
}

}  // namespace

void convert_fp8_to_bf16(const uint8_t* src,
                         uint16_t* dst,
                         size_t cnt,
                         const uint16_t* fp8_to_bf16_lut) {
  const Fp8ToBf16Luts luts = load_fp8_to_bf16_luts(fp8_to_bf16_lut);
  size_t i = 0;
  for (; i + 31 < cnt; i += 32) {
    const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m512i q16 = _mm512_cvtepu8_epi16(q8);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), fp8_32_u16_to_bf16(q16, luts));
  }
  for (; i < cnt; ++i) dst[i] = fp8_to_bf16_lut[src[i]];
}

void quantize_bf16_to_mxfp8_and_bf16(const uint16_t* src_bf16,
                                     int32_t k_dim,
                                     uint16_t* out_q_bf16,
                                     uint8_t* out_ue8m0,
                                     uint8_t* out_fp8_opt,
                                     const uint16_t* fp8_to_bf16_lut) {
  const int32_t k_blks = k_dim / 32;
  const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512 zero_ps = _mm512_setzero_ps();
  const __m512 c_pos448 = _mm512_set1_ps(448.0f);
  const __m512 c_neg448 = _mm512_set1_ps(-448.0f);
  const __m512 c_sub_lim = _mm512_set1_ps(0.015625f);
  const __m512 c_16384 = _mm512_set1_ps(16384.0f);
  const __m512i c_sgn80 = _mm512_set1_epi32(0x80);
  const __m512i c_sat7e = _mm512_set1_epi32(0x7E);
  const __m512i c_sub_base = _mm512_set1_epi32(0x46800000);
  const __m512i c_rn_half = _mm512_set1_epi32(0x0007FFFF);
  const __m512i c_one = _mm512_set1_epi32(1);
  const __m512i c_3c0 = _mm512_set1_epi32(0x3C0);
  const Fp8ToBf16Luts bf_luts = out_q_bf16 ? load_fp8_to_bf16_luts(fp8_to_bf16_lut) : Fp8ToBf16Luts{};

  auto encode16_fp8 = [&](__m512 sc) -> __m512i {
    const __m512i sc_i = _mm512_castps_si512(sc);
    const __m512i sgn = _mm512_and_si512(_mm512_srli_epi32(sc_i, 24), c_sgn80);
    const __m512i a_i = _mm512_and_si512(sc_i, abs_mask);
    const __m512 a = _mm512_castsi512_ps(a_i);

    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(a_i, 20), c_one);
    const __m512i rn = _mm512_add_epi32(a_i, _mm512_add_epi32(c_rn_half, lsb));
    __m512i mag = _mm512_sub_epi32(_mm512_srli_epi32(rn, 20), c_3c0);

    const __mmask16 m_sub = _mm512_cmp_ps_mask(a, c_sub_lim, _CMP_LT_OQ);
    const __m512i sub_mag = _mm512_sub_epi32(_mm512_castps_si512(_mm512_add_ps(a, c_16384)), c_sub_base);
    mag = _mm512_mask_mov_epi32(mag, m_sub, sub_mag);

    const __mmask16 m_pos = _mm512_cmp_ps_mask(a, zero_ps, _CMP_GT_OQ);
    mag = _mm512_maskz_mov_epi32(m_pos, mag);

    const __mmask16 m_sat = _mm512_cmp_ps_mask(a, c_pos448, _CMP_GE_OQ);
    mag = _mm512_mask_mov_epi32(mag, m_sat, c_sat7e);
    return _mm512_or_si512(sgn, mag);
  };

  for (int32_t b = 0; b < k_blks; ++b) {
    const __m256i x0_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bf16 + b * 32));
    const __m256i x1_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bf16 + b * 32 + 16));
    const __m512i x0_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x0_16), 16);
    const __m512i x1_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x1_16), 16);
    const __m512 v0 = _mm512_castsi512_ps(x0_32);
    const __m512 v1 = _mm512_castsi512_ps(x1_32);
    const __m512 a0_raw = _mm512_castsi512_ps(_mm512_and_si512(x0_32, abs_mask));
    const __m512 a1_raw = _mm512_castsi512_ps(_mm512_and_si512(x1_32, abs_mask));
    const __m512 a0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a0_raw, a0_raw, _CMP_ORD_Q), a0_raw);
    const __m512 a1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a1_raw, a1_raw, _CMP_ORD_Q), a1_raw);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));

    const uint8_t e = encode_ue8m0_ceil_f32(amax, 1e-4f, 1.0f / 448.0f);
    out_ue8m0[b] = e;
    const uint32_t inv_bits = (254u - static_cast<uint32_t>(e)) << 23;
    float inv_s = 0.0f;
    std::memcpy(&inv_s, &inv_bits, sizeof(float));
    const __m512 inv_v = _mm512_set1_ps(inv_s);

    const __m512 p0 = _mm512_mul_ps(v0, inv_v);
    const __m512 p1 = _mm512_mul_ps(v1, inv_v);
    const __m512 p0_ord = _mm512_mask_mov_ps(c_pos448, _mm512_cmp_ps_mask(p0, p0, _CMP_ORD_Q), p0);
    const __m512 p1_ord = _mm512_mask_mov_ps(c_pos448, _mm512_cmp_ps_mask(p1, p1, _CMP_ORD_Q), p1);
    const __m512 sc0 = _mm512_max_ps(_mm512_min_ps(p0_ord, c_pos448), c_neg448);
    const __m512 sc1 = _mm512_max_ps(_mm512_min_ps(p1_ord, c_pos448), c_neg448);
    const __m512i q0 = encode16_fp8(sc0);
    const __m512i q1 = encode16_fp8(sc1);

    if (out_fp8_opt) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out_fp8_opt + b * 32), _mm512_cvtepi32_epi8(q0));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out_fp8_opt + b * 32 + 16), _mm512_cvtepi32_epi8(q1));
    }
    if (out_q_bf16) {
      const __m256i q0_16 = _mm512_cvtepi32_epi16(q0);
      const __m256i q1_16 = _mm512_cvtepi32_epi16(q1);
      const __m512i q32_16 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_16), q1_16, 1);
      _mm512_storeu_si512(reinterpret_cast<void*>(out_q_bf16 + b * 32), fp8_32_u16_to_bf16(q32_16, bf_luts));
    }
  }
}

void dsv41_swiglu_row_bf16(const float* gr,
                           const float* ur,
                           int32_t rows,
                           float limit,
                           float rw,
                           uint16_t* mr) {
  const __m512 v_rw = _mm512_set1_ps(rw);
  const __m512 v_lim = _mm512_set1_ps(limit);
  const __m512 v_nlim = _mm512_set1_ps(-limit);
  const __m512d c_one = _mm512_set1_pd(1.0);
  const __m512d c_neg0 = _mm512_set1_pd(-0.0);
  const bool has_lim = (limit > 0.0f);

  int32_t r = 0;
  for (; r + 15 < rows; r += 16) {
    const __m256i gb_b16 = f32x16_to_bf16_rn_exact(_mm512_loadu_ps(gr + r));
    const __m256i ub_b16 = f32x16_to_bf16_rn_exact(_mm512_loadu_ps(ur + r));
    __m512 gb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(gb_b16), 16));
    __m512 ub = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(ub_b16), 16));
    if (has_lim) {
      gb = _mm512_mask_mov_ps(gb, _mm512_cmp_ps_mask(gb, v_lim, _CMP_GT_OQ), v_lim);
      ub = _mm512_mask_mov_ps(ub, _mm512_cmp_ps_mask(ub, v_lim, _CMP_GT_OQ), v_lim);
      ub = _mm512_mask_mov_ps(ub, _mm512_cmp_ps_mask(ub, v_nlim, _CMP_LT_OQ), v_nlim);
    }

    const __m512d g0 = _mm512_cvtps_pd(_mm512_castps512_ps256(gb));
    const __m512d u0 = _mm512_cvtps_pd(_mm512_castps512_ps256(ub));
    const __m512d g1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(gb, 1));
    const __m512d u1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(ub, 1));

    const __m512d e0 = avx512_exp_pd(_mm512_xor_pd(g0, c_neg0));
    const __m512d e1 = avx512_exp_pd(_mm512_xor_pd(g1, c_neg0));
    const __m512d s0 = _mm512_mul_pd(_mm512_div_pd(g0, _mm512_add_pd(c_one, e0)), u0);
    const __m512d s1 = _mm512_mul_pd(_mm512_div_pd(g1, _mm512_add_pd(c_one, e1)), u1);

    const __m512 res = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(s0)),
                                          _mm512_cvtpd_ps(s1), 1);
    const __m256i out_b16 = f32x16_to_bf16_rn_exact(_mm512_mul_ps(res, v_rw));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mr + r), out_b16);
  }
  for (; r < rows; ++r) {
    const float gb = bf16_to_f32(f32_to_bf16_rn(gr[r]));
    const float ub = bf16_to_f32(f32_to_bf16_rn(ur[r]));
    mr[r] = f32_to_bf16_rn(dsv41_clamped_swiglu_f64(gb, ub, limit) * rw);
  }
}

void compute_nvfp4_rows(const uint8_t* w_nvfp4,
                        const uint8_t* s_e4m3,
                        float tensor_scale,
                        const uint16_t* x_bf16,
                        float* y_fp32,
                        int32_t m_tokens,
                        int32_t n_dim,
                        int32_t k_dim,
                        int32_t row_begin,
                        int32_t row_end,
                        const float* ue4m3_lut) {
  for (int32_t m0 = 0; m0 < m_tokens; m0 += 8) {
    const int32_t mc = min_i32(8, m_tokens - m0);
    dispatch_mc_1_8(mc, [&](auto tag) {
      compute_nvfp4_rows_mtiled<tag.value>(
          w_nvfp4, s_e4m3, tensor_scale, x_bf16, y_fp32, m0, n_dim, k_dim, row_begin, row_end, ue4m3_lut);
    });
  }
}

void quantize_dequantize_bf16_w4a4(const uint16_t* x_bf16,
                                   int32_t m_tokens,
                                   int32_t k_dim,
                                   float input_scale,
                                   uint16_t* out_bf16,
                                   const float* ue4m3_lut) {
  const int32_t k_blocks = k_dim / 16;
  const float safe_in_scale = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in_scale);

  const __m512i abs_mask_i = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512i sign_mask_i = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512 zero_ps = _mm512_setzero_ps();
  const __m512 c_025 = _mm512_set1_ps(0.25f);
  const __m512 c_075 = _mm512_set1_ps(0.75f);
  const __m512 c_125 = _mm512_set1_ps(1.25f);
  const __m512 c_175 = _mm512_set1_ps(1.75f);
  const __m512 c_250 = _mm512_set1_ps(2.50f);
  const __m512 c_350 = _mm512_set1_ps(3.50f);
  const __m512 c_500 = _mm512_set1_ps(5.00f);
  const __m512 c_05 = _mm512_set1_ps(0.5f);
  const __m512 c_10 = _mm512_set1_ps(1.0f);
  const __m512 c_15 = _mm512_set1_ps(1.5f);
  const __m512 c_20 = _mm512_set1_ps(2.0f);
  const __m512 c_30 = _mm512_set1_ps(3.0f);
  const __m512 c_40 = _mm512_set1_ps(4.0f);
  const __m512 c_60 = _mm512_set1_ps(6.0f);

  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    uint16_t* yr = out_bf16 + static_cast<size_t>(m) * k_dim;
    for (int32_t b = 0; b < k_blocks; ++b) {
      const __m256i x16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + b * 16));
      const __m512i x32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x16), 16);
      const __m512 v = _mm512_castsi512_ps(x32);
      const __m512 abs_v = _mm512_castsi512_ps(_mm512_and_si512(x32, abs_mask_i));
      const float amax = _mm512_reduce_max_ps(abs_v);

      const uint8_t sf_bits = encode_ue4m3_rn(amax * inv_6_in);
      const float ue4m3 = ue4m3_lut[sf_bits];
      const float sf = ue4m3 * safe_in_scale;
      const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;

      const __m512 scaled = _mm512_mul_ps(v, _mm512_set1_ps(inv_sf));
      const __m512 a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(scaled), abs_mask_i));

      const __mmask16 m1 = _mm512_cmp_ps_mask(a, c_025, _CMP_NLE_UQ);
      const __mmask16 m2 = _mm512_cmp_ps_mask(a, c_075, _CMP_NLT_UQ);
      const __mmask16 m3 = _mm512_cmp_ps_mask(a, c_125, _CMP_NLE_UQ);
      const __mmask16 m4 = _mm512_cmp_ps_mask(a, c_175, _CMP_NLT_UQ);
      const __mmask16 m5 = _mm512_cmp_ps_mask(a, c_250, _CMP_NLE_UQ);
      const __mmask16 m6 = _mm512_cmp_ps_mask(a, c_350, _CMP_NLT_UQ);
      const __mmask16 m7 = _mm512_cmp_ps_mask(a, c_500, _CMP_NLE_UQ);

      const __m512 q_lo0 = _mm512_mask_mov_ps(zero_ps, m1, c_05);
      const __m512 q_lo1 = _mm512_mask_mov_ps(c_10, m3, c_15);
      const __m512 q_lo = _mm512_mask_mov_ps(q_lo0, m2, q_lo1);
      const __m512 q_hi0 = _mm512_mask_mov_ps(c_20, m5, c_30);
      const __m512 q_hi1 = _mm512_mask_mov_ps(c_40, m7, c_60);
      const __m512 q_hi = _mm512_mask_mov_ps(q_hi0, m6, q_hi1);
      __m512 q = _mm512_mask_mov_ps(q_lo, m4, q_hi);

      const __mmask16 neg_mask = _mm512_cmp_ps_mask(scaled, zero_ps, _CMP_LT_OQ);
      q = _mm512_castsi512_ps(_mm512_mask_or_epi32(
          _mm512_castps_si512(q), neg_mask, _mm512_castps_si512(q), sign_mask_i));

      const __m512 out_f = _mm512_mul_ps(q, _mm512_set1_ps(ue4m3));
      const __m256bh out_bf = _mm512_cvtneps_pbh(out_f);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + b * 16), cast_bh256_si256(out_bf));
    }
  }
}

void apply_down_epilogue_tile(float* dst,
                              int32_t m_tokens,
                              int32_t hidden_dim,
                              int32_t row_begin,
                              int32_t row_end,
                              bool round_bf16,
                              const float* routing_weights) {
  if (!round_bf16 && !routing_weights) return;
  for (int32_t m = 0; m < m_tokens; ++m) {
    float* dr = dst + static_cast<size_t>(m) * hidden_dim;
    int32_t d = row_begin;
    if (routing_weights) {
      const float w = routing_weights[m];
      const __m512 w_v = _mm512_set1_ps(w);
      if (round_bf16) {
        for (; d + 15 < row_end; d += 16) {
          const __m512 sv = _mm512_loadu_ps(dr + d);
          const __m256i sb = f32x16_to_bf16_rn_exact(sv);
          const __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
          _mm512_storeu_ps(dr + d, _mm512_mul_ps(w_v, sf));
        }
        for (; d < row_end; ++d) {
          dr[d] = w * bf16_to_f32(f32_to_bf16_rn(dr[d]));
        }
      } else {
        for (; d + 15 < row_end; d += 16) {
          const __m512 sv = _mm512_loadu_ps(dr + d);
          _mm512_storeu_ps(dr + d, _mm512_mul_ps(w_v, sv));
        }
        for (; d < row_end; ++d) {
          dr[d] = w * dr[d];
        }
      }
    } else {
      for (; d + 15 < row_end; d += 16) {
        const __m512 sv = _mm512_loadu_ps(dr + d);
        const __m256i sb = f32x16_to_bf16_rn_exact(sv);
        const __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
        _mm512_storeu_ps(dr + d, sf);
      }
      for (; d < row_end; ++d) {
        dr[d] = bf16_to_f32(f32_to_bf16_rn(dr[d]));
      }
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
void reduce_routed_moe_f64_stripe(const LoomCpuRoutedReduceDesc& desc,
                                  int32_t d_begin,
                                  int32_t d_end) {
  const int32_t cols = d_end - d_begin;
  const int32_t num_tokens = desc.num_tokens;
  const int32_t hidden_dim = desc.hidden_dim;
  const uint32_t total_assigns = desc.total_assigns;
  if (cols <= 0 || num_tokens <= 0) return;

  if (num_tokens == 1 && cols == 64) {
    __m512d a0 = _mm512_setzero_pd();
    __m512d a1 = _mm512_setzero_pd();
    __m512d a2 = _mm512_setzero_pd();
    __m512d a3 = _mm512_setzero_pd();
    __m512d a4 = _mm512_setzero_pd();
    __m512d a5 = _mm512_setzero_pd();
    __m512d a6 = _mm512_setzero_pd();
    __m512d a7 = _mm512_setzero_pd();
    for (uint32_t a = 0; a < total_assigns; ++a) {
      if (desc.assign_tok_ids[a] != 0) continue;
      const __m512d wv = _mm512_set1_pd(static_cast<double>(desc.assign_weights[a]));
      const float* src = desc.expert_outs_fp32 + static_cast<size_t>(a) * hidden_dim + d_begin;
      a0 = _mm512_add_pd(a0, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 0))));
      a1 = _mm512_add_pd(a1, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 8))));
      a2 = _mm512_add_pd(a2, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 16))));
      a3 = _mm512_add_pd(a3, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 24))));
      a4 = _mm512_add_pd(a4, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 32))));
      a5 = _mm512_add_pd(a5, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 40))));
      a6 = _mm512_add_pd(a6, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 48))));
      a7 = _mm512_add_pd(a7, _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 56))));
    }
    double* dst = desc.out_tokens_f64 + d_begin;
    _mm512_storeu_pd(dst + 0, a0);
    _mm512_storeu_pd(dst + 8, a1);
    _mm512_storeu_pd(dst + 16, a2);
    _mm512_storeu_pd(dst + 24, a3);
    _mm512_storeu_pd(dst + 32, a4);
    _mm512_storeu_pd(dst + 40, a5);
    _mm512_storeu_pd(dst + 48, a6);
    _mm512_storeu_pd(dst + 56, a7);
    return;
  }

  if (num_tokens <= 16 && cols <= kReduceColTile) {
    alignas(64) double local[16][kReduceColTile];
    for (int32_t t = 0; t < num_tokens; ++t) {
      std::memset(local[t], 0, static_cast<size_t>(cols) * sizeof(double));
    }
    for (uint32_t a = 0; a < total_assigns; ++a) {
      const int32_t tok = desc.assign_tok_ids[a];
      if (static_cast<uint32_t>(tok) >= static_cast<uint32_t>(num_tokens)) continue;
      const double w = static_cast<double>(desc.assign_weights[a]);
      const float* src = desc.expert_outs_fp32 + static_cast<size_t>(a) * hidden_dim + d_begin;
      double* dst = local[tok];
      const __m512d wv = _mm512_set1_pd(w);
      if (cols == 64) {
        _mm512_store_pd(dst + 0, _mm512_add_pd(_mm512_load_pd(dst + 0),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 0)))));
        _mm512_store_pd(dst + 8, _mm512_add_pd(_mm512_load_pd(dst + 8),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 8)))));
        _mm512_store_pd(dst + 16, _mm512_add_pd(_mm512_load_pd(dst + 16),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 16)))));
        _mm512_store_pd(dst + 24, _mm512_add_pd(_mm512_load_pd(dst + 24),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 24)))));
        _mm512_store_pd(dst + 32, _mm512_add_pd(_mm512_load_pd(dst + 32),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 32)))));
        _mm512_store_pd(dst + 40, _mm512_add_pd(_mm512_load_pd(dst + 40),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 40)))));
        _mm512_store_pd(dst + 48, _mm512_add_pd(_mm512_load_pd(dst + 48),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 48)))));
        _mm512_store_pd(dst + 56, _mm512_add_pd(_mm512_load_pd(dst + 56),
            _mm512_mul_pd(wv, _mm512_cvtps_pd(_mm256_loadu_ps(src + 56)))));
        continue;
      }
      int32_t j = 0;
      for (; j + 7 < cols; j += 8) {
        const __m512d cur = _mm512_load_pd(dst + j);
        const __m512d val = _mm512_cvtps_pd(_mm256_loadu_ps(src + j));
        _mm512_store_pd(dst + j, _mm512_add_pd(cur, _mm512_mul_pd(wv, val)));
      }
      for (; j < cols; ++j) {
        dst[j] += w * static_cast<double>(src[j]);
      }
    }
    for (int32_t t = 0; t < num_tokens; ++t) {
      std::memcpy(desc.out_tokens_f64 + static_cast<size_t>(t) * hidden_dim + d_begin,
                  local[t], static_cast<size_t>(cols) * sizeof(double));
    }
    return;
  }

  for (int32_t t = 0; t < num_tokens; ++t) {
    std::memset(desc.out_tokens_f64 + static_cast<size_t>(t) * hidden_dim + d_begin,
                0, static_cast<size_t>(cols) * sizeof(double));
  }
  for (uint32_t a = 0; a < total_assigns; ++a) {
    const int32_t tok = desc.assign_tok_ids[a];
    if (static_cast<uint32_t>(tok) >= static_cast<uint32_t>(num_tokens)) continue;
    const double w = static_cast<double>(desc.assign_weights[a]);
    const float* src = desc.expert_outs_fp32 + static_cast<size_t>(a) * hidden_dim + d_begin;
    double* dst = desc.out_tokens_f64 + static_cast<size_t>(tok) * hidden_dim + d_begin;
    const __m512d wv = _mm512_set1_pd(w);
    int32_t j = 0;
    for (; j + 7 < cols; j += 8) {
      const __m512d cur = _mm512_loadu_pd(dst + j);
      const __m512d val = _mm512_cvtps_pd(_mm256_loadu_ps(src + j));
      _mm512_storeu_pd(dst + j, _mm512_add_pd(cur, _mm512_mul_pd(wv, val)));
    }
    for (; j < cols; ++j) {
      dst[j] += w * static_cast<double>(src[j]);
    }
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void compute_mxfp4_rows(const uint8_t* w_fp4,
                        const uint8_t* w_ue8m0,
                        const uint16_t* x_q_bf16,
                        const uint8_t* x_ue8m0,
                        float* y_fp32,
                        int32_t m_tokens,
                        int32_t n_dim,
                        int32_t k_dim,
                        int32_t row_begin,
                        int32_t row_end,
                        const double* ue8m0_f64_lut) {
  const int32_t k_blocks = k_dim / 32;
  for (int32_t m0 = 0; m0 < m_tokens; m0 += 8) {
    const int32_t mc = min_i32(8, m_tokens - m0);
    dispatch_mc_1_8(mc, [&](auto tag) {
      compute_mxfp4_rows_mc<tag.value>(
          w_fp4, w_ue8m0, x_q_bf16 + static_cast<size_t>(m0) * k_dim,
          x_ue8m0 + static_cast<size_t>(m0) * k_blocks,
          y_fp32 + static_cast<size_t>(m0) * n_dim, n_dim, k_dim, row_begin, row_end, ue8m0_f64_lut);
    });
  }
}

void compute_mxfp4_gate_up_rows(const uint8_t* w1_fp4,
                                const uint8_t* w1_ue8m0,
                                const uint8_t* w3_fp4,
                                const uint8_t* w3_ue8m0,
                                const uint16_t* x_q_bf16,
                                const uint8_t* x_ue8m0,
                                float* g_fp32,
                                float* u_fp32,
                                int32_t m_tokens,
                                int32_t n_dim,
                                int32_t k_dim,
                                int32_t row_begin,
                                int32_t row_end,
                                const double* ue8m0_f64_lut) {
  const int32_t k_blocks = k_dim / 32;
  for (int32_t m0 = 0; m0 < m_tokens; m0 += 8) {
    const int32_t mc = min_i32(8, m_tokens - m0);
    dispatch_mc_1_8(mc, [&](auto tag) {
      compute_mxfp4_gate_up_mc<tag.value>(
          w1_fp4, w1_ue8m0, w3_fp4, w3_ue8m0,
          x_q_bf16 + static_cast<size_t>(m0) * k_dim, x_ue8m0 + static_cast<size_t>(m0) * k_blocks,
          g_fp32 + static_cast<size_t>(m0) * n_dim, u_fp32 + static_cast<size_t>(m0) * n_dim,
          n_dim, k_dim, row_begin, row_end, ue8m0_f64_lut);
    });
  }
}

void accum_weighted_f32(float* dr,
                        const float* sr,
                        float w,
                        int32_t d_begin,
                        int32_t col_end) {
  int32_t d = d_begin;
  const __m512 w_v = _mm512_set1_ps(w);
  for (; d + 15 < col_end; d += 16) {
    const __m512 sv = _mm512_loadu_ps(sr + d);
    const __m512 dv = _mm512_loadu_ps(dr + d);
    _mm512_storeu_ps(dr + d, _mm512_add_ps(dv, _mm512_mul_ps(w_v, sv)));
  }
  for (; d < col_end; ++d) {
    dr[d] += w * sr[d];
  }
}

void convert_f32_to_bf16_rn(const float* dr, uint16_t* dst, int32_t rows) {
  int32_t r = 0;
  for (; r + 15 < rows; r += 16) {
    const __m256i b16 = f32x16_to_bf16_rn_exact(_mm512_loadu_ps(dr + r));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + r), b16);
  }
  for (; r < rows; ++r) dst[r] = f32_to_bf16_rn(dr[r]);
}

// Private W4A8 scratch layout: 32 even then 32 odd BF16 values per 64 K.
void pack_int4_w4a8_activations(const uint16_t* x_bf16,
                                int32_t m_tokens,
                                int32_t k_dim,
                                uint16_t* out_q_bf16,
                                float* out_scales_f32,
                                const uint16_t* fp8_to_bf16_lut) {
  const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512 zero_ps = _mm512_setzero_ps();
  const __m512 c_pos448 = _mm512_set1_ps(448.0f);
  const __m512 c_neg448 = _mm512_set1_ps(-448.0f);
  const __m512 c_pos_inf = _mm512_set1_ps(INFINITY);
  const __m512 c_sub_lim = _mm512_set1_ps(0.015625f);
  const __m512 c_16384 = _mm512_set1_ps(16384.0f);
  const __m512i c_sgn80 = _mm512_set1_epi32(0x80);
  const __m512i c_sat7e = _mm512_set1_epi32(0x7E);
  const __m512i c_sub_base = _mm512_set1_epi32(0x46800000);
  const __m512i c_rn_half = _mm512_set1_epi32(0x0007FFFF);
  const __m512i c_one = _mm512_set1_epi32(1);
  const __m512i c_3c0 = _mm512_set1_epi32(0x3C0);
  const Fp8ToBf16Luts bf_luts = load_fp8_to_bf16_luts(fp8_to_bf16_lut);

  auto encode16_fp8 = [&](__m512 sc) -> __m512i {
    const __m512i sc_i = _mm512_castps_si512(sc);
    const __m512i sgn = _mm512_and_si512(_mm512_srli_epi32(sc_i, 24), c_sgn80);
    const __m512i a_i = _mm512_and_si512(sc_i, abs_mask);
    const __m512 a = _mm512_castsi512_ps(a_i);

    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(a_i, 20), c_one);
    const __m512i rn = _mm512_add_epi32(a_i, _mm512_add_epi32(c_rn_half, lsb));
    __m512i mag = _mm512_sub_epi32(_mm512_srli_epi32(rn, 20), c_3c0);

    const __mmask16 m_sub = _mm512_cmp_ps_mask(a, c_sub_lim, _CMP_LT_OQ);
    const __m512i sub_mag = _mm512_sub_epi32(_mm512_castps_si512(_mm512_add_ps(a, c_16384)), c_sub_base);
    mag = _mm512_mask_mov_epi32(mag, m_sub, sub_mag);

    const __mmask16 m_pos = _mm512_cmp_ps_mask(a, zero_ps, _CMP_GT_OQ);
    mag = _mm512_maskz_mov_epi32(m_pos, mag);

    const __mmask16 m_sat = _mm512_cmp_ps_mask(a, c_pos448, _CMP_GE_OQ);
    mag = _mm512_mask_mov_epi32(mag, m_sat, c_sat7e);
    return _mm512_or_si512(sgn, mag);
  };

  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    uint16_t* yr = out_q_bf16 + static_cast<size_t>(m) * k_dim;
    __m512 vmax = zero_ps;
    for (int32_t k = 0; k < k_dim; k += 32) {
      const __m256i x0_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k));
      const __m256i x1_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k + 16));
      const __m512i x0_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x0_16), 16);
      const __m512i x1_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x1_16), 16);
      const __m512 a0_raw = _mm512_castsi512_ps(_mm512_and_si512(x0_32, abs_mask));
      const __m512 a1_raw = _mm512_castsi512_ps(_mm512_and_si512(x1_32, abs_mask));
      /* Finite-only mask (abs < +Inf rejects both NaN and +/-Inf), matching CUDA and scalar CPU identically. */
      const __m512 a0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a0_raw, c_pos_inf, _CMP_LT_OQ), a0_raw);
      const __m512 a1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a1_raw, c_pos_inf, _CMP_LT_OQ), a1_raw);
      vmax = _mm512_max_ps(vmax, _mm512_max_ps(a0, a1));
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    const bool nz = (amax > 1e-30f);
    out_scales_f32[m] = nz ? (amax / 448.0f) : 1.0f;
    const __m512 inv_v = _mm512_set1_ps(nz ? (448.0f / amax) : 0.0f);

    auto quantize32 = [&](int32_t k) {
      const __m256i x0_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k));
      const __m256i x1_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k + 16));
      const __m512i x0_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x0_16), 16);
      const __m512i x1_32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(x1_16), 16);
      const __m512 a0_raw = _mm512_castsi512_ps(_mm512_and_si512(x0_32, abs_mask));
      const __m512 a1_raw = _mm512_castsi512_ps(_mm512_and_si512(x1_32, abs_mask));
      const __m512 v0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a0_raw, c_pos_inf, _CMP_LT_OQ), _mm512_castsi512_ps(x0_32));
      const __m512 v1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a1_raw, c_pos_inf, _CMP_LT_OQ), _mm512_castsi512_ps(x1_32));
      const __m512 p0 = _mm512_mul_ps(v0, inv_v);
      const __m512 p1 = _mm512_mul_ps(v1, inv_v);
      const __m512 p0_abs = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(p0), abs_mask));
      const __m512 p1_abs = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(p1), abs_mask));
      const __m512 p0_fin = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(p0_abs, c_pos_inf, _CMP_LT_OQ), p0);
      const __m512 p1_fin = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(p1_abs, c_pos_inf, _CMP_LT_OQ), p1);
      const __m512 sc0 = _mm512_max_ps(_mm512_min_ps(p0_fin, c_pos448), c_neg448);
      const __m512 sc1 = _mm512_max_ps(_mm512_min_ps(p1_fin, c_pos448), c_neg448);
      const __m256i q0_16 = _mm512_cvtepi32_epi16(encode16_fp8(sc0));
      const __m256i q1_16 = _mm512_cvtepi32_epi16(encode16_fp8(sc1));
      const __m512i q32_16 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_16), q1_16, 1);
      return fp8_32_u16_to_bf16(q32_16, bf_luts);
    };
    // Transpose once per token, shared by all rows of both Gate and Up.
    // Load both halves before storing because the Down input is packed in place.
    const __m512i even = _mm512_set_epi16(
        62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd = _mm512_add_epi16(even, _mm512_set1_epi16(1));
    for (int32_t k = 0; k < k_dim; k += 64) {
      const __m512i a = quantize32(k);
      const __m512i b = quantize32(k + 32);
      _mm512_storeu_si512(yr + k, _mm512_permutex2var_epi16(a, even, b));
      _mm512_storeu_si512(yr + k + 32, _mm512_permutex2var_epi16(a, odd, b));
    }
  }
}

static inline double hsum_f32x16_to_f64(__m512 a) {
  const __m512d s0 = _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(a)),
                                   _mm512_cvtps_pd(_mm512_extractf32x8_ps(a, 1)));
  return _mm512_reduce_add_pd(s0);
}

static inline double hsum2_f32x16_to_f64(__m512 a, __m512 b) {
  const __m512d s0 = _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(a)),
                                   _mm512_cvtps_pd(_mm512_extractf32x8_ps(a, 1)));
  const __m512d s1 = _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(b)),
                                   _mm512_cvtps_pd(_mm512_extractf32x8_ps(b, 1)));
  return _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
}

// VPERMW uses five index bits. The duplicated 16-entry table ignores
// bit 4, so neither low nor high nibbles need masking. Each 32-byte
// load supplies two independent BF16 vectors in the packed X order.
struct Int4Pair {
  __m512bh even;
  __m512bh odd;
};

static inline Int4Pair unpack_int4_pair(const uint8_t* w, __m512i lut) {
  const __m512i p = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
  return {cast_si512_bh(_mm512_permutexvar_epi16(p, lut)),
          cast_si512_bh(_mm512_permutexvar_epi16(_mm512_srli_epi16(p, 4), lut))};
}

static inline __m512 dot_int4_pair(__m512 acc, Int4Pair w, __m512bh even, __m512bh odd) {
  return _mm512_dpbf16_ps(_mm512_dpbf16_ps(acc, even, w.even), odd, w.odd);
}

// In each 128-bit quarter, reduce [a0..a3], [b0..b3] to
// [a0+a1, a2+a3, b0+b1, b2+b3]. Shuffles only move integer bits.
static inline __m512i pairwise_sum_int4(__m512i a, __m512i b) {
  const __m512 x = _mm512_castsi512_ps(a), y = _mm512_castsi512_ps(b);
  return _mm512_add_epi32(_mm512_castps_si512(_mm512_shuffle_ps(x, y, 0x88)),
                          _mm512_castps_si512(_mm512_shuffle_ps(x, y, 0xdd)));
}

// E4M3 x 512 is integral. Each lane is exact in FP32 and the full
// group is bounded by 128 * 448 * 8 * 512 < 2^28, even without cancellation.
// Reduce four rows together, then restore the exact group sums in FP64.
static inline __m256d sum_int4_w4a8_four(__m512 a, __m512 b, __m512 c, __m512 d) {
  const auto scaled = [](__m512 v) {
    return _mm512_cvttps_epi32(_mm512_mul_ps(v, _mm512_set1_ps(512.0f)));
  };
  const __m512i quarters = pairwise_sum_int4(pairwise_sum_int4(scaled(a), scaled(b)),
                                             pairwise_sum_int4(scaled(c), scaled(d)));
  const __m256i halves = _mm256_add_epi32(_mm512_castsi512_si256(quarters),
                                          _mm512_extracti64x4_epi64(quarters, 1));
  const __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
  return _mm256_mul_pd(_mm256_cvtepi32_pd(sums), _mm256_set1_pd(1.0 / 512.0));
}

template <int kM, bool kW4A8>
static void compute_int4_g128_rows_mtiled(
    const uint32_t* w_packed,
    const uint16_t* s_bf16,
    const uint16_t* x_bf16,
    const float* x_scales_opt,
    float* y_fp32,
    int32_t m_start,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end) {
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_groups = k_dim / 128;
  const auto* w_u8 = reinterpret_cast<const uint8_t*>(w_packed);
  const __m256i lut_bf16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kInt4B8LutBF16));
  const __m512i lut_zmm = _mm512_broadcast_i64x4(lut_bf16);
  const __m512 zero_ps = _mm512_setzero_ps();

  const uint16_t* x_ptrs[kM];
  double x_sc[kM];
  for (int m = 0; m < kM; ++m) {
    x_ptrs[m] = x_bf16 + static_cast<size_t>(m_start + m) * k_dim;
    x_sc[m] = kW4A8 ? static_cast<double>(x_scales_opt[m_start + m]) : 1.0;
  }

  /* Unified 0-ULP Exact Group-128 Ascending FP64 Reduction:
   * - W4A8: 4 dpbf16 iterations = 8 terms/lane -> |sum * 512| <= 14,680,064 < 2^24 -> 100% lossless
   *   in a SINGLE __m512 accumulator (cuts ZMM register pressure and cvtps_pd count in half!).
   * - W4A16 (BF16): splits s=0..1 vs s=2..3 into two __m512 accumulators for exact GPU parity. */
  int32_t n = row_begin;
  if constexpr (kM == 1 || kW4A8) {
    for (; n + 3 < row_end; n += 4) {
      const uint8_t* w0 = w_u8 + static_cast<size_t>(n) * k_bytes;
      const uint8_t* w1 = w0 + k_bytes;
      const uint8_t* w2 = w1 + k_bytes;
      const uint8_t* w3 = w2 + k_bytes;
      const uint16_t* s0 = s_bf16 + static_cast<size_t>(n) * k_groups;
      const uint16_t* s1 = s0 + k_groups;
      const uint16_t* s2 = s1 + k_groups;
      const uint16_t* s3 = s2 + k_groups;
      if (n + 7 < row_end) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w2 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w3 + static_cast<size_t>(4) * k_bytes), _MM_HINT_T0);
      }
      __m256d acc4[kM]{};
      double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
      for (int32_t g = 0; g < k_groups; ++g) {
        if (g + 3 < k_groups) {
          _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 3) * 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 3) * 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w2 + (g + 3) * 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(w3 + (g + 3) * 64), _MM_HINT_T0);
        }
        const size_t w_off = static_cast<size_t>(g) * 64;
        if constexpr (kW4A8 && kM == 1) {
          // Stream the two halves separately when there is no token reuse.
          const uint16_t* xg = x_ptrs[0] + g * 128;
          __m512 g0 = zero_ps, g1 = zero_ps, g2 = zero_ps, g3 = zero_ps;
          for (int s = 0; s < 2; ++s) {
            const __m512bh even = cast_si512_bh(_mm512_loadu_si512(xg + s * 64));
            const __m512bh odd = cast_si512_bh(_mm512_loadu_si512(xg + s * 64 + 32));
            g0 = dot_int4_pair(g0, unpack_int4_pair(w0 + w_off + s * 32, lut_zmm), even, odd);
            g1 = dot_int4_pair(g1, unpack_int4_pair(w1 + w_off + s * 32, lut_zmm), even, odd);
            g2 = dot_int4_pair(g2, unpack_int4_pair(w2 + w_off + s * 32, lut_zmm), even, odd);
            g3 = dot_int4_pair(g3, unpack_int4_pair(w3 + w_off + s * 32, lut_zmm), even, odd);
          }
          const __m128i scales = _mm_slli_epi32(_mm_set_epi32(s3[g], s2[g], s1[g], s0[g]), 16);
          acc4[0] = _mm256_fmadd_pd(sum_int4_w4a8_four(g0, g1, g2, g3),
                                    _mm256_cvtps_pd(_mm_castsi128_ps(scales)), acc4[0]);
        } else if constexpr (kW4A8) {
          // Decode both halves once. Keep only four dot accumulators live
          // per token, even for M=8. The FP64 chains still visit ascending g.
          const __m128i scales = _mm_slli_epi32(_mm_set_epi32(s3[g], s2[g], s1[g], s0[g]), 16);
          const __m256d scale4 = _mm256_cvtps_pd(_mm_castsi128_ps(scales));
          const Int4Pair lo[] = {unpack_int4_pair(w0 + w_off, lut_zmm), unpack_int4_pair(w1 + w_off, lut_zmm),
                                 unpack_int4_pair(w2 + w_off, lut_zmm), unpack_int4_pair(w3 + w_off, lut_zmm)};
          const Int4Pair hi[] = {unpack_int4_pair(w0 + w_off + 32, lut_zmm), unpack_int4_pair(w1 + w_off + 32, lut_zmm),
                                 unpack_int4_pair(w2 + w_off + 32, lut_zmm), unpack_int4_pair(w3 + w_off + 32, lut_zmm)};
          for (int m = 0; m < kM; ++m) {
            const uint16_t* xg = x_ptrs[m] + g * 128;
            const __m512bh e0 = cast_si512_bh(_mm512_loadu_si512(xg));
            const __m512bh o0 = cast_si512_bh(_mm512_loadu_si512(xg + 32));
            const __m512bh e1 = cast_si512_bh(_mm512_loadu_si512(xg + 64));
            const __m512bh o1 = cast_si512_bh(_mm512_loadu_si512(xg + 96));
            auto dot = [&](int r) {
              return dot_int4_pair(dot_int4_pair(zero_ps, lo[r], e0, o0), hi[r], e1, o1);
            };
            const __m256d sums = sum_int4_w4a8_four(dot(0), dot(1), dot(2), dot(3));
            acc4[m] = _mm256_fmadd_pd(sums, scale4, acc4[m]);
          }
        } else {
          const uint16_t* xg = x_ptrs[0] + g * 128;
          __m512 g0a = zero_ps, g1a = zero_ps, g2a = zero_ps, g3a = zero_ps;
          __m512 g0b = zero_ps, g1b = zero_ps, g2b = zero_ps, g3b = zero_ps;
          for (int s = 0; s < 2; ++s) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(xg + s * 32)));
            g0a = _mm512_dpbf16_ps(g0a, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm)));
            g1a = _mm512_dpbf16_ps(g1a, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w1 + w_off + s * 16, lut_zmm)));
            g2a = _mm512_dpbf16_ps(g2a, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w2 + w_off + s * 16, lut_zmm)));
            g3a = _mm512_dpbf16_ps(g3a, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w3 + w_off + s * 16, lut_zmm)));
          }
          for (int s = 2; s < 4; ++s) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(xg + s * 32)));
            g0b = _mm512_dpbf16_ps(g0b, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm)));
            g1b = _mm512_dpbf16_ps(g1b, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w1 + w_off + s * 16, lut_zmm)));
            g2b = _mm512_dpbf16_ps(g2b, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w2 + w_off + s * 16, lut_zmm)));
            g3b = _mm512_dpbf16_ps(g3b, xv, cast_si512_bh(unpack_e2m1_32_to_bf16(w3 + w_off + s * 16, lut_zmm)));
          }
          a0 = std::fma(hsum2_f32x16_to_f64(g0a, g0b), static_cast<double>(bf16_to_f32(s0[g])), a0);
          a1 = std::fma(hsum2_f32x16_to_f64(g1a, g1b), static_cast<double>(bf16_to_f32(s1[g])), a1);
          a2 = std::fma(hsum2_f32x16_to_f64(g2a, g2b), static_cast<double>(bf16_to_f32(s2[g])), a2);
          a3 = std::fma(hsum2_f32x16_to_f64(g3a, g3b), static_cast<double>(bf16_to_f32(s3[g])), a3);
        }
      }
      if constexpr (kW4A8) {
        for (int m = 0; m < kM; ++m) {
          float* ym = y_fp32 + static_cast<size_t>(m_start + m) * n_dim;
          _mm_storeu_ps(ym + n, _mm256_cvtpd_ps(_mm256_mul_pd(acc4[m], _mm256_set1_pd(x_sc[m]))));
        }
      } else {
        float* ym = y_fp32 + static_cast<size_t>(m_start) * n_dim;
        ym[n]     = static_cast<float>(a0 * x_sc[0]);
        ym[n + 1] = static_cast<float>(a1 * x_sc[0]);
        ym[n + 2] = static_cast<float>(a2 * x_sc[0]);
        ym[n + 3] = static_cast<float>(a3 * x_sc[0]);
      }
    }
  }

  for (; n + 1 < row_end; n += 2) {
    const uint8_t* w0 = w_u8 + static_cast<size_t>(n) * k_bytes;
    const uint8_t* w1 = w0 + k_bytes;
    const uint16_t* s0 = s_bf16 + static_cast<size_t>(n) * k_groups;
    const uint16_t* s1 = s0 + k_groups;
    double acc0[kM];
    double acc1[kM];
    for (int m = 0; m < kM; ++m) {
      acc0[m] = 0.0;
      acc1[m] = 0.0;
    }
    for (int32_t g = 0; g < k_groups; ++g) {
      if (g + 3 < k_groups) {
        _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 3) * 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 3) * 64), _MM_HINT_T0);
      }
      const double sc0 = static_cast<double>(bf16_to_f32(s0[g]));
      const double sc1 = static_cast<double>(bf16_to_f32(s1[g]));
      const size_t w_off = static_cast<size_t>(g) * 64;
      if constexpr (kW4A8) {
        __m512 g0[kM], g1[kM];
        for (int m = 0; m < kM; ++m) {
          g0[m] = zero_ps; g1[m] = zero_ps;
        }
        for (int s = 0; s < 2; ++s) {
          const Int4Pair wb0 = unpack_int4_pair(w0 + w_off + s * 32, lut_zmm);
          const Int4Pair wb1 = unpack_int4_pair(w1 + w_off + s * 32, lut_zmm);
          const int32_t x_off = g * 128 + s * 64;
          for (int m = 0; m < kM; ++m) {
            const __m512bh even = cast_si512_bh(_mm512_loadu_si512(x_ptrs[m] + x_off));
            const __m512bh odd = cast_si512_bh(_mm512_loadu_si512(x_ptrs[m] + x_off + 32));
            g0[m] = dot_int4_pair(g0[m], wb0, even, odd);
            g1[m] = dot_int4_pair(g1[m], wb1, even, odd);
          }
        }
        for (int m = 0; m < kM; ++m) {
          acc0[m] = std::fma(hsum_f32x16_to_f64(g0[m]), sc0, acc0[m]);
          acc1[m] = std::fma(hsum_f32x16_to_f64(g1[m]), sc1, acc1[m]);
        }
      } else {
        __m512 g0a[kM], g0b[kM], g1a[kM], g1b[kM];
        for (int m = 0; m < kM; ++m) {
          g0a[m] = zero_ps; g0b[m] = zero_ps;
          g1a[m] = zero_ps; g1b[m] = zero_ps;
        }
        for (int s = 0; s < 2; ++s) {
          const __m512bh wb0 = cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm));
          const __m512bh wb1 = cast_si512_bh(unpack_e2m1_32_to_bf16(w1 + w_off + s * 16, lut_zmm));
          const int32_t x_off = g * 128 + s * 32;
          for (int m = 0; m < kM; ++m) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + x_off)));
            g0a[m] = _mm512_dpbf16_ps(g0a[m], xv, wb0);
            g1a[m] = _mm512_dpbf16_ps(g1a[m], xv, wb1);
          }
        }
        for (int s = 2; s < 4; ++s) {
          const __m512bh wb0 = cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm));
          const __m512bh wb1 = cast_si512_bh(unpack_e2m1_32_to_bf16(w1 + w_off + s * 16, lut_zmm));
          const int32_t x_off = g * 128 + s * 32;
          for (int m = 0; m < kM; ++m) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + x_off)));
            g0b[m] = _mm512_dpbf16_ps(g0b[m], xv, wb0);
            g1b[m] = _mm512_dpbf16_ps(g1b[m], xv, wb1);
          }
        }
        for (int m = 0; m < kM; ++m) {
          acc0[m] = std::fma(hsum2_f32x16_to_f64(g0a[m], g0b[m]), sc0, acc0[m]);
          acc1[m] = std::fma(hsum2_f32x16_to_f64(g1a[m], g1b[m]), sc1, acc1[m]);
        }
      }
    }
    for (int m = 0; m < kM; ++m) {
      float* ym = y_fp32 + static_cast<size_t>(m_start + m) * n_dim;
      ym[n]     = static_cast<float>(acc0[m] * x_sc[m]);
      ym[n + 1] = static_cast<float>(acc1[m] * x_sc[m]);
    }
  }

  for (; n < row_end; ++n) {
    const uint8_t* w0 = w_u8 + static_cast<size_t>(n) * k_bytes;
    const uint16_t* s0 = s_bf16 + static_cast<size_t>(n) * k_groups;
    double acc0[kM];
    for (int m = 0; m < kM; ++m) acc0[m] = 0.0;
    for (int32_t g = 0; g < k_groups; ++g) {
      const double sc0 = static_cast<double>(bf16_to_f32(s0[g]));
      const size_t w_off = static_cast<size_t>(g) * 64;
      if constexpr (kW4A8) {
        __m512 g0[kM];
        for (int m = 0; m < kM; ++m) g0[m] = zero_ps;
        for (int s = 0; s < 2; ++s) {
          const Int4Pair wb0 = unpack_int4_pair(w0 + w_off + s * 32, lut_zmm);
          const int32_t x_off = g * 128 + s * 64;
          for (int m = 0; m < kM; ++m) {
            const __m512bh even = cast_si512_bh(_mm512_loadu_si512(x_ptrs[m] + x_off));
            const __m512bh odd = cast_si512_bh(_mm512_loadu_si512(x_ptrs[m] + x_off + 32));
            g0[m] = dot_int4_pair(g0[m], wb0, even, odd);
          }
        }
        for (int m = 0; m < kM; ++m) {
          acc0[m] = std::fma(hsum_f32x16_to_f64(g0[m]), sc0, acc0[m]);
        }
      } else {
        __m512 g0a[kM], g0b[kM];
        for (int m = 0; m < kM; ++m) {
          g0a[m] = zero_ps; g0b[m] = zero_ps;
        }
        for (int s = 0; s < 2; ++s) {
          const __m512bh wb0 = cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm));
          const int32_t x_off = g * 128 + s * 32;
          for (int m = 0; m < kM; ++m) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + x_off)));
            g0a[m] = _mm512_dpbf16_ps(g0a[m], xv, wb0);
          }
        }
        for (int s = 2; s < 4; ++s) {
          const __m512bh wb0 = cast_si512_bh(unpack_e2m1_32_to_bf16(w0 + w_off + s * 16, lut_zmm));
          const int32_t x_off = g * 128 + s * 32;
          for (int m = 0; m < kM; ++m) {
            const __m512bh xv = cast_si512_bh(_mm512_loadu_si512(reinterpret_cast<const void*>(x_ptrs[m] + x_off)));
            g0b[m] = _mm512_dpbf16_ps(g0b[m], xv, wb0);
          }
        }
        for (int m = 0; m < kM; ++m) {
          acc0[m] = std::fma(hsum2_f32x16_to_f64(g0a[m], g0b[m]), sc0, acc0[m]);
        }
      }
    }
    for (int m = 0; m < kM; ++m) {
      y_fp32[static_cast<size_t>(m_start + m) * n_dim + n] = static_cast<float>(acc0[m] * x_sc[m]);
    }
  }
}

void compute_int4_g128_rows(const uint32_t* w_packed,
                            const uint16_t* s_bf16,
                            const uint16_t* x_bf16,
                            const float* x_scales_opt,
                            float* y_fp32,
                            int32_t m_tokens,
                            int32_t n_dim,
                            int32_t k_dim,
                            int32_t row_begin,
                            int32_t row_end) {
  const bool w4a8 = (x_scales_opt != nullptr);
  for (int32_t m0 = 0; m0 < m_tokens; m0 += 8) {
    const int32_t mc = min_i32(8, m_tokens - m0);
    dispatch_mc_1_8(mc, [&](auto tag) {
      if (w4a8) {
        compute_int4_g128_rows_mtiled<tag.value, true>(
            w_packed, s_bf16, x_bf16, x_scales_opt, y_fp32, m0, n_dim, k_dim, row_begin, row_end);
      } else {
        compute_int4_g128_rows_mtiled<tag.value, false>(
            w_packed, s_bf16, x_bf16, x_scales_opt, y_fp32, m0, n_dim, k_dim, row_begin, row_end);
      }
    });
  }
}

}  // namespace loom_cpu_avx512
