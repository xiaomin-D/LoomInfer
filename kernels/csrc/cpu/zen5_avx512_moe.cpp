#include "loom_cpu_ops.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
  #include <linux/futex.h>
  #include <pthread.h>
  #include <sched.h>
  #include <sys/syscall.h>
  #include <unistd.h>
#endif

#if defined(__x86_64__)
  #include <immintrin.h>
  #define LOOM_CPU_PAUSE() _mm_pause()
  #if defined(LOOM_CPU_RUNTIME_AVX512)
    #include "cpu_ops_avx512.hpp"
    #include <cpuid.h>
  #endif
#else
  #define LOOM_CPU_PAUSE() ((void)0)
#endif

namespace {

#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
bool detect_avx512_bf16() {
  if (__get_cpuid_max(0, nullptr) < 7u) return false;

  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  __cpuid(1, eax, ebx, ecx, edx);
  constexpr unsigned int kLeaf1EcxMask = (1u << 27) | (1u << 28) | (1u << 12); /* OSXSAVE | AVX | FMA */
  if ((ecx & kLeaf1EcxMask) != kLeaf1EcxMask) return false;

  uint32_t xcr0_lo = 0, xcr0_hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
  (void)xcr0_hi;
  /* Require OS XSAVE state for XMM (bit 1), YMM (bit 2), opmask (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7). */
  if ((xcr0_lo & 0xE6u) != 0xE6u) return false;

  __cpuid_count(7, 0, eax, ebx, ecx, edx);
  if (eax < 1u) return false; /* Subleaf 1 required for AVX512_BF16 */
  constexpr unsigned int kLeaf7Sub0EbxMask =
      (1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31); /* AVX2 | AVX512F | AVX512DQ | AVX512BW | AVX512VL */
  if ((ebx & kLeaf7Sub0EbxMask) != kLeaf7Sub0EbxMask) return false;

  __cpuid_count(7, 1, eax, ebx, ecx, edx);
  constexpr unsigned int kLeaf7Sub1EaxBf16 = (1u << 5); /* AVX512_BF16 */
  return (eax & kLeaf7Sub1EaxBf16) != 0u;
}

inline bool cpu_use_avx512_bf16() {
  static const bool enabled = detect_avx512_bf16();
  return enabled;
}
#else
inline bool cpu_use_avx512_bf16() { return false; }
#endif

/* Self-contained SpinPool OS primitives (keeps kernels/ standalone without duplicating loom::pal). */
inline bool spinpool_pin_core(uint32_t os_core_id) {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(os_core_id, &set);
  return ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set) == 0;
#else
  (void)os_core_id;
  return true;
#endif
}

inline uint64_t spinpool_monotonic_ns() {
  using Clock = std::chrono::steady_clock;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

inline void spinpool_wait_u64(std::atomic<uint64_t>* addr, uint64_t expected, uint32_t timeout_us) {
#if defined(__linux__)
  auto* lo32 = reinterpret_cast<uint32_t*>(addr);
  struct timespec ts{};
  ts.tv_sec = timeout_us / 1000000U;
  ts.tv_nsec = (timeout_us % 1000000U) * 1000U;
  ::syscall(SYS_futex, lo32, FUTEX_WAIT_PRIVATE, static_cast<uint32_t>(expected), &ts, nullptr, 0);
#else
  (void)addr;
  (void)expected;
  std::this_thread::sleep_for(std::chrono::microseconds(std::min<uint32_t>(timeout_us, 500)));
#endif
}

inline void spinpool_wake_all(std::atomic<uint64_t>* addr) {
#if defined(__linux__)
  auto* lo32 = reinterpret_cast<uint32_t*>(addr);
  ::syscall(SYS_futex, lo32, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#else
  (void)addr;
#endif
}

/* Exact FP4 E2M1 16-entry LUT (sign=1, exp=2, mant=1). */
alignas(64) constexpr float kE2M1LutF32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/*
 * OCP FP8 UE4M3 (positive E4M3FN, bias=7, range [0, 448], 0x7F/0xFF=NaN -> 0) LUT.
 * Matches cutlass::float_ue4m3_t used by Blackwell SM120 NVFP4 block-scaled MMA bit-for-bit.
 */
alignas(64) float g_ue4m3_lut[256];
alignas(64) float g_fp8_e4m3_lut[256];
alignas(64) uint16_t g_fp8_e4m3_to_bf16_lut[256];
alignas(64) float g_ue8m0_lut[256];
alignas(64) double g_ue8m0_f64_lut[256];
alignas(64) double g_int4_silu_f64_lut[65536];
std::once_flag g_lut_once;

inline uint16_t f32_to_bf16_rn_early(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

void init_ue4m3_lut() {
  for (int i = 0; i < 256; ++i) {
    /* UE8M0: 0 -> 0.0f, 1..254 -> 2^(i - 127), 255 -> 0.0f (NaN) */
    if (i == 0 || i == 255) {
      g_ue8m0_lut[i] = 0.0f;
      g_ue8m0_f64_lut[i] = 0.0;
    } else {
      uint32_t bits = static_cast<uint32_t>(i) << 23;
      std::memcpy(&g_ue8m0_lut[i], &bits, sizeof(float));
      g_ue8m0_f64_lut[i] = static_cast<double>(g_ue8m0_lut[i]);
    }

    if (i == 0x7F || i == 0xFF) {
      g_ue4m3_lut[i] = 0.0f;
      g_fp8_e4m3_lut[i] = 0.0f;
      g_fp8_e4m3_to_bf16_lut[i] = 0u;
      continue;
    }
    const uint32_t sgn = (static_cast<uint32_t>(i) >> 7) & 1u;
    const uint32_t e = (static_cast<uint32_t>(i) >> 3) & 0x0Fu;
    const uint32_t m = static_cast<uint32_t>(i) & 0x07u;
    const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                               : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    g_ue4m3_lut[i] = mag;
    const float sval = sgn ? -mag : mag;
    g_fp8_e4m3_lut[i] = sval;
    g_fp8_e4m3_to_bf16_lut[i] = f32_to_bf16_rn_early(sval);
  }
  /* Exact 65,536-entry BF16 -> FP64 SiLU LUT (bit-identical to GPU Int4SiluF64Lut and std::exp). */
  for (uint32_t b = 0; b < 65536u; ++b) {
    const uint32_t u = b << 16;
    float gf = 0.0f;
    std::memcpy(&gf, &u, sizeof(float));
    const double gd = static_cast<double>(gf);
    g_int4_silu_f64_lut[b] = gd / (1.0 + std::exp(-gd));
  }
}

inline uint8_t encode_fp8_e4m3_rn(float val) {
  uint32_t vbits;
  std::memcpy(&vbits, &val, sizeof(vbits));
  const uint8_t sgn = static_cast<uint8_t>((vbits >> 24) & 0x80u);
  const float a = std::fabs(val);
  if (!(a > 0.0f)) return sgn;
  if (a >= 448.0f) return static_cast<uint8_t>(sgn | 0x7Eu);
  if (a < 0.015625f) {
    const float rounded = a + 16384.0f;
    uint32_t rbits;
    std::memcpy(&rbits, &rounded, sizeof(rbits));
    return static_cast<uint8_t>(sgn | (rbits - 0x46800000u));
  }
  uint32_t bits;
  std::memcpy(&bits, &a, sizeof(bits));
  bits += 0x0007FFFFu + ((bits >> 20) & 1u);
  return static_cast<uint8_t>(sgn | ((bits >> 20) - 0x3C0u));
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

inline void convert_fp8_to_bf16(const uint8_t* src, uint16_t* dst, size_t cnt) {
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::convert_fp8_to_bf16(src, dst, cnt, g_fp8_e4m3_to_bf16_lut);
    return;
  }
#endif
  for (size_t i = 0; i < cnt; ++i) dst[i] = g_fp8_e4m3_to_bf16_lut[src[i]];
}

inline void quantize_bf16_to_mxfp8_and_bf16(
    const uint16_t* src_bf16,
    int32_t k_dim,
    uint16_t* out_q_bf16,
    uint8_t* out_ue8m0,
    uint8_t* out_fp8_opt) {
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::quantize_bf16_to_mxfp8_and_bf16(
        src_bf16, k_dim, out_q_bf16, out_ue8m0, out_fp8_opt, g_fp8_e4m3_to_bf16_lut);
    return;
  }
#endif
  const int32_t k_blks = k_dim / 32;
  for (int32_t b = 0; b < k_blks; ++b) {
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      uint32_t bits = static_cast<uint32_t>(src_bf16[b * 32 + i]) << 16;
      std::memcpy(&vals[i], &bits, sizeof(float));
      const float a = std::fabs(vals[i]);
      if (a > amax) amax = a;
    }
    const uint8_t e = encode_ue8m0_ceil_f32(amax, 1e-4f, 1.0f / 448.0f);
    out_ue8m0[b] = e;
    const uint32_t inv_bits = (254u - static_cast<uint32_t>(e)) << 23;
    float inv_s = 0.0f;
    std::memcpy(&inv_s, &inv_bits, sizeof(float));
    for (int i = 0; i < 32; ++i) {
      const float sc = std::fmax(-448.0f, std::fmin(448.0f, vals[i] * inv_s));
      const uint8_t q = encode_fp8_e4m3_rn(sc);
      if (out_fp8_opt) out_fp8_opt[b * 32 + i] = q;
      if (out_q_bf16) out_q_bf16[b * 32 + i] = g_fp8_e4m3_to_bf16_lut[q];
    }
  }
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

/* Round-to-nearest-even FP32 -> BF16. */
inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u); /* Quiet NaN */
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

/*
 * Quantize non-negative FP32 scalar to nearest finite UE4M3 (0..448, bias=7, ties-to-even).
 * O(1) bit-exact IEEE-754 implementation matching binary search over g_ue4m3_lut[0..126] across all inputs.
 */
inline uint8_t encode_ue4m3_rn(float val) {
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu; /* 448.0 */
  if (val < 0.015625f) {
    /* Subnormal UE4M3 [0..7] * 2^-9 (plus round-up to 8 * 2^-9 = 2^-6 = 0x08):
     * 16384.0f (2^14) has FP32 ULP == 2^-9, so IEEE-754 RNE addition gives exact ties-to-even! */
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

/* Quantize FP32 scalar to nearest E2M1 nibble (ties to even). */
inline uint8_t encode_e2m1_rn(float val) {
  const uint8_t sign = (val < 0.0f) ? 8u : 0u;
  const float a = std::fabs(val);
  /* Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}. */
  uint8_t mag = 0u;
  if (a <= 0.25f) {
    mag = 0u; /* 0.0 (even) */
  } else if (a < 0.75f) {
    mag = 1u; /* 0.5 */
  } else if (a <= 1.25f) {
    mag = 2u; /* 1.0 (even) */
  } else if (a < 1.75f) {
    mag = 3u; /* 1.5 */
  } else if (a <= 2.5f) {
    mag = 4u; /* 2.0 (even) */
  } else if (a < 3.5f) {
    mag = 5u; /* 3.0 */
  } else if (a <= 5.0f) {
    mag = 6u; /* 4.0 (even) */
  } else {
    mag = 7u; /* 6.0 */
  }
  return static_cast<uint8_t>(sign | mag);
}

inline float clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  const float silu_g = g / (1.0f + std::exp(-g));
  return silu_g * u;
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

inline float int4_clamped_swiglu_f64_lut(uint16_t g_bits, float u_bf16, float limit, double silu_at_limit) {
  if (limit > 0.0f) {
    if (u_bf16 > limit) u_bf16 = limit;
    if (u_bf16 < -limit) u_bf16 = -limit;
    if (bf16_to_f32(g_bits) > limit) {
      return static_cast<float>(silu_at_limit * static_cast<double>(u_bf16));
    }
  }
  return static_cast<float>(g_int4_silu_f64_lut[g_bits] * static_cast<double>(u_bf16));
}

void compute_nvfp4_rows(
    const uint8_t* w_nvfp4,
    const uint8_t* s_e4m3,
    float tensor_scale,
    const uint16_t* x_bf16,
    float* y_fp32,
    int32_t m_tokens,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end) {
  if (row_begin >= row_end || m_tokens <= 0) return;

#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::compute_nvfp4_rows(
        w_nvfp4, s_e4m3, tensor_scale, x_bf16, y_fp32,
        m_tokens, n_dim, k_dim, row_begin, row_end, g_ue4m3_lut);
    return;
  }
#endif
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_blocks = k_dim / 16;
  for (int32_t n = row_begin; n < row_end; ++n) {
    const uint8_t* w_row = w_nvfp4 + static_cast<size_t>(n) * k_bytes;
    const uint8_t* s_row = s_e4m3 + static_cast<size_t>(n) * k_blocks;
    for (int32_t m = 0; m < m_tokens; ++m) {
      const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * k_dim;
      float acc = 0.0f;
      for (int32_t b = 0; b < k_blocks; ++b) {
        float blk = 0.0f;
        for (int32_t i = 0; i < 16; i += 2) {
          const uint8_t byte = w_row[b * 8 + i / 2];
          blk += bf16_to_f32(x_row[b * 16 + i]) * kE2M1LutF32[byte & 0xF];
          blk += bf16_to_f32(x_row[b * 16 + i + 1]) * kE2M1LutF32[(byte >> 4) & 0xF];
        }
        acc += blk * g_ue4m3_lut[s_row[b]];
      }
      y_fp32[static_cast<size_t>(m) * n_dim + n] = acc * tensor_scale;
    }
  }
}

/*
 * Quantize BF16 [m_tokens, k_dim] -> exact BF16 representation of (e2m1 * ue4m3) WITHOUT folding the
 * per-tensor `input_scale` into BF16! Because e2m1 (2 sig bits) * ue4m3 (4 sig bits) has <= 6 sig bits,
 * the product is 100% BIT-EXACT in BF16 (8 sig bits). The caller folds `input_scale * weight_scale_2`
 * in FP32 epilogue, matching SM120 CUTLASS NVFP4 block-scaled MMA to 0 ULP!
 */
void quantize_dequantize_bf16_w4a4(
    const uint16_t* x_bf16,
    int32_t m_tokens,
    int32_t k_dim,
    float input_scale,
    uint16_t* out_bf16) {
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::quantize_dequantize_bf16_w4a4(
        x_bf16, m_tokens, k_dim, input_scale, out_bf16, g_ue4m3_lut);
    return;
  }
#endif
  const int32_t k_blocks = k_dim / 16;
  const float safe_in_scale = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in_scale);
  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    uint16_t* yr = out_bf16 + static_cast<size_t>(m) * k_dim;
    for (int32_t b = 0; b < k_blocks; ++b) {
      float vals[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = bf16_to_f32(xr[b * 16 + i]);
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
      }
      const uint8_t sf_bits = encode_ue4m3_rn(amax * inv_6_in);
      const float ue4m3 = g_ue4m3_lut[sf_bits];
      const float sf = ue4m3 * safe_in_scale;
      const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      for (int i = 0; i < 16; ++i) {
        const uint8_t q = encode_e2m1_rn(vals[i] * inv_sf);
        yr[b * 16 + i] = f32_to_bf16_rn(kE2M1LutF32[q] * ue4m3);
      }
    }
  }
}

/*
 * Dynamic work item descriptor for lock-free tile scheduling across Dual-CCD workers.
 */
struct WorkItem {
  uint32_t task_idx;
  int32_t row_begin;
  int32_t row_end;
};

struct alignas(64) AlignedAtomicU32 {
  std::atomic<uint32_t> v{0};
};

constexpr int32_t kRowTile = 64;
constexpr int32_t kReduceColTile = 64;

/*
 * In-tile L1-hot Stage 2 epilogue: optional BF16 rounding (to match SM120 CUTLASS W4A4 BF16 epilogue)
 * and/or routing weight multiplication directly inside worker threads while the 64-float tile is in L1.
 */
void apply_down_epilogue_tile(
    float* dst,
    int32_t m_tokens,
    int32_t hidden_dim,
    int32_t row_begin,
    int32_t row_end,
    bool round_bf16,
    const float* routing_weights) {
  if (!round_bf16 && !routing_weights) return;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::apply_down_epilogue_tile(
        dst, m_tokens, hidden_dim, row_begin, row_end, round_bf16, routing_weights);
    return;
  }
#endif
  for (int32_t m = 0; m < m_tokens; ++m) {
    float* dr = dst + static_cast<size_t>(m) * hidden_dim;
    if (routing_weights) {
      const float w = routing_weights[m];
      if (round_bf16) {
        for (int32_t d = row_begin; d < row_end; ++d) {
          dr[d] = w * bf16_to_f32(f32_to_bf16_rn(dr[d]));
        }
      } else {
        for (int32_t d = row_begin; d < row_end; ++d) {
          dr[d] = w * dr[d];
        }
      }
    } else {
      for (int32_t d = row_begin; d < row_end; ++d) {
        dr[d] = bf16_to_f32(f32_to_bf16_rn(dr[d]));
      }
    }
  }
}

/*
 * Deterministic FP64 weighted token reduction for disjoint column stripe [d_begin, d_end).
 * Dispatches to AVX-512 FP64 when available; disables FP contraction for 0-ULP parity across tiers.
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
void reduce_routed_moe_f64_stripe(
    const LoomCpuRoutedReduceDesc& desc,
    int32_t d_begin,
    int32_t d_end) {
  const int32_t cols = d_end - d_begin;
  const int32_t num_tokens = desc.num_tokens;
  const int32_t hidden_dim = desc.hidden_dim;
  const uint32_t total_assigns = desc.total_assigns;
  if (cols <= 0 || num_tokens <= 0) return;

#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::reduce_routed_moe_f64_stripe(desc, d_begin, d_end);
    return;
  }
#endif

  /* L1-resident stack accumulator for decode / speculative-verify token counts (T <= 16):
   * guarantees 64B alignment, zero false sharing even for unaligned out_tokens_f64, and single writeback. */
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
      for (int32_t j = 0; j < cols; ++j) {
        dst[j] += w * static_cast<double>(src[j]);
      }
    }
    for (int32_t t = 0; t < num_tokens; ++t) {
      std::memcpy(desc.out_tokens_f64 + static_cast<size_t>(t) * hidden_dim + d_begin,
                  local[t], static_cast<size_t>(cols) * sizeof(double));
    }
    return;
  }

  /* General path for large num_tokens (> 16): zero & accumulate directly into disjoint column stripe. */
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
    for (int32_t j = 0; j < cols; ++j) {
      dst[j] += w * static_cast<double>(src[j]);
    }
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/* ============================================================================
 * Native OCP MXFP4 (E2M1 + UE8M0 block-32) Row GEMM (Runtime AVX-512 + Scalar)
 *   x_q_bf16: [m_tokens, k_dim] exact lossless BF16 representation of x_fp8 E4M3
 *   x_ue8m0:  [m_tokens, k_dim/32] UE8M0 block scales
 *   w_fp4:    [n_dim, k_dim/2] packed E2M1
 *   w_ue8m0:  [n_dim, k_dim/32] UE8M0 block scales
 * ============================================================================ */
void compute_mxfp4_rows(
    const uint8_t* w_fp4,
    const uint8_t* w_ue8m0,
    const uint16_t* x_q_bf16,
    const uint8_t* x_ue8m0,
    float* y_fp32,
    int32_t m_tokens,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end) {
  if (row_begin >= row_end || m_tokens <= 0) return;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::compute_mxfp4_rows(
        w_fp4, w_ue8m0, x_q_bf16, x_ue8m0, y_fp32,
        m_tokens, n_dim, k_dim, row_begin, row_end, g_ue8m0_f64_lut);
    return;
  }
#endif
  const int32_t k_blocks = k_dim / 32;
  const int32_t k_bytes = k_dim / 2;
  for (int32_t n = row_begin; n < row_end; ++n) {
    const uint8_t* w0 = w_fp4 + static_cast<size_t>(n) * k_bytes;
    const uint8_t* s0 = w_ue8m0 + static_cast<size_t>(n) * k_blocks;
    for (int32_t m = 0; m < m_tokens; ++m) {
      const uint16_t* xr = x_q_bf16 + static_cast<size_t>(m) * k_dim;
      const uint8_t* xs = x_ue8m0 + static_cast<size_t>(m) * k_blocks;
      double acc = 0.0;
      for (int32_t b = 0; b < k_blocks; ++b) {
        double bsum = 0.0;
        const uint8_t* wb = w0 + b * 16;
        const uint16_t* xb = xr + b * 32;
        for (int i = 0; i < 16; ++i) {
          const uint8_t byte = wb[i];
          bsum += static_cast<double>(kE2M1LutF32[byte & 0x0Fu]) * static_cast<double>(bf16_to_f32(xb[2 * i]));
          bsum += static_cast<double>(kE2M1LutF32[(byte >> 4) & 0x0Fu]) * static_cast<double>(bf16_to_f32(xb[2 * i + 1]));
        }
        acc += bsum * (g_ue8m0_f64_lut[s0[b]] * g_ue8m0_f64_lut[xs[b]]);
      }
      y_fp32[static_cast<size_t>(m) * n_dim + n] = static_cast<float>(acc);
    }
  }
}

void compute_mxfp4_gate_up_rows(
    const uint8_t* w1_fp4,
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
    int32_t row_end) {
  if (row_begin >= row_end || m_tokens <= 0) return;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::compute_mxfp4_gate_up_rows(
        w1_fp4, w1_ue8m0, w3_fp4, w3_ue8m0, x_q_bf16, x_ue8m0,
        g_fp32, u_fp32, m_tokens, n_dim, k_dim, row_begin, row_end, g_ue8m0_f64_lut);
    return;
  }
#endif
  compute_mxfp4_rows(w1_fp4, w1_ue8m0, x_q_bf16, x_ue8m0, g_fp32, m_tokens, n_dim, k_dim, row_begin, row_end);
  compute_mxfp4_rows(w3_fp4, w3_ue8m0, x_q_bf16, x_ue8m0, u_fp32, m_tokens, n_dim, k_dim, row_begin, row_end);
}

/* ============================================================================
 * Native Packed uint4b8 INT4 Group-128 (Hy4.1-Flash W4A8) CPU Compute Helpers
 * ============================================================================ */
void quantize_per_token_fp8_bf16(
    const uint16_t* x_bf16,
    int32_t m_tokens,
    int32_t k_dim,
    uint16_t* out_q_bf16,
    float* out_scales_f32) {
  if (m_tokens <= 0 || k_dim <= 0) return;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16() && (k_dim % 128) == 0) {
    loom_cpu_avx512::pack_int4_w4a8_activations(
        x_bf16, m_tokens, k_dim, out_q_bf16, out_scales_f32, g_fp8_e4m3_to_bf16_lut);
    return;
  }
#endif
  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    uint16_t* yr = out_q_bf16 + static_cast<size_t>(m) * k_dim;
    float amax = 0.0f;
    for (int32_t k = 0; k < k_dim; ++k) {
      const float raw = bf16_to_f32(xr[k]);
      const float v = std::isfinite(raw) ? std::fabs(raw) : 0.0f;
      if (v > amax) amax = v;
    }
    const bool nz = (amax > 1e-30f);
    out_scales_f32[m] = nz ? (amax / 448.0f) : 1.0f;
    const float inv_s = nz ? (448.0f / amax) : 0.0f;
    for (int32_t k = 0; k < k_dim; ++k) {
      const float raw = bf16_to_f32(xr[k]);
      const float vf = std::isfinite(raw) ? raw : 0.0f;
      const float p = vf * inv_s;
      const float pf = std::isfinite(p) ? p : 0.0f;
      const float sc = std::fmax(-448.0f, std::fmin(448.0f, pf));
      const uint8_t q = encode_fp8_e4m3_rn(sc);
      yr[k] = g_fp8_e4m3_to_bf16_lut[q];
    }
  }
}

void compute_int4_g128_rows(
    const uint32_t* w_packed,
    const uint16_t* s_bf16,
    const uint16_t* x_bf16,
    const float* x_scales_opt,
    float* y_fp32,
    int32_t m_tokens,
    int32_t n_dim,
    int32_t k_dim,
    int32_t row_begin,
    int32_t row_end) {
  if (row_begin >= row_end || m_tokens <= 0) return;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
  if (cpu_use_avx512_bf16()) {
    loom_cpu_avx512::compute_int4_g128_rows(
        w_packed, s_bf16, x_bf16, x_scales_opt, y_fp32,
        m_tokens, n_dim, k_dim, row_begin, row_end);
    return;
  }
#endif
  const int32_t k_words = k_dim / 8;
  const int32_t k_groups = k_dim / 128;
  for (int32_t n = row_begin; n < row_end; ++n) {
    const uint32_t* w_row = w_packed + static_cast<size_t>(n) * k_words;
    const uint16_t* s_row = s_bf16 + static_cast<size_t>(n) * k_groups;
    for (int32_t m = 0; m < m_tokens; ++m) {
      const uint16_t* x_row = x_bf16 + static_cast<size_t>(m) * k_dim;
      const double xsc = x_scales_opt ? static_cast<double>(x_scales_opt[m]) : 1.0;
      double acc = 0.0;
      for (int32_t g = 0; g < k_groups; ++g) {
        const double ws = static_cast<double>(bf16_to_f32(s_row[g]));
        const uint32_t* wg = w_row + g * 16;
        const uint16_t* xg = x_row + g * 128;
        double gsum = 0.0;
        for (int32_t w = 0; w < 16; ++w) {
          const uint32_t word = wg[w];
          for (int j = 0; j < 8; ++j) {
            const double wv = static_cast<double>(static_cast<int32_t>((word >> (4 * j)) & 0xFu) - 8);
            gsum += static_cast<double>(bf16_to_f32(xg[w * 8 + j])) * wv;
          }
        }
        acc = std::fma(gsum, ws, acc);
      }
      y_fp32[static_cast<size_t>(m) * n_dim + n] = static_cast<float>(acc * xsc);
    }
  }
}

int32_t validate_reduce_desc(const LoomCpuRoutedReduceDesc* d) {
  if (!d) return -1;
  if (d->num_tokens < 0 || d->hidden_dim <= 0) return -2;
  if (d->num_tokens > 0 && !d->out_tokens_f64) return -1;
  if (d->total_assigns > 0 && (!d->expert_outs_fp32 || !d->assign_tok_ids || !d->assign_weights)) {
    return -1;
  }
  return 0;
}

}  // namespace

struct LoomCpuPool {
  enum class OpKind : uint32_t {
    kNone = 0,
    kGemv = 1,
    kPrefetchL3 = 2,
    kRoutedPipeline = 3,
    kReduceF64 = 4,
    kMxfp4RoutedPipeline = 5,
    kInt4RoutedPipeline = 6,
  };

  std::mutex api_mu;
  std::vector<std::thread> workers;
  std::vector<uint32_t> core_ids;
  uint32_t num_threads = 0;
  uint32_t spin_backoff_us = 5000;

  alignas(64) std::atomic<uint64_t> epoch{0};
  alignas(64) std::atomic<uint32_t> done_count{0};
  alignas(64) std::atomic<uint32_t> next_item{0};
  alignas(64) std::atomic<uint32_t> sleeping_workers{0};
  alignas(64) std::atomic<bool> stop_flag{false};

  /* Cache-line-isolated per-stage work cursors and arrival barriers for autonomous multi-stage execution. */
  AlignedAtomicU32 stage_next[6];
  AlignedAtomicU32 stage_arrived[5];

  bool in_flight = false;
  bool routed_async_in_flight = false;

  OpKind current_op = OpKind::kNone;
  const LoomCpuExpertTask* tasks = nullptr;
  uint32_t num_tasks = 0;

  std::vector<LoomCpuRoutedExpertTask> routed_tasks_buf;
  const LoomCpuRoutedExpertTask* routed_tasks = nullptr;
  uint32_t num_routed_tasks = 0;

  /* Native MXFP4 routed expert pipeline state (DeepSeek-V4.1) */
  std::vector<LoomCpuMxfp4RoutedExpertTask> mxfp4_tasks_buf;
  std::vector<uint16_t> mxfp4_x_bf16;
  std::vector<size_t> mxfp4_x_offsets;
  std::vector<uint16_t> mxfp4_mid_bf16;
  std::vector<uint8_t> mxfp4_mid_ue8m0;
  std::vector<size_t> mxfp4_mid_offsets;
  std::vector<size_t> mxfp4_mid_sc_offsets;

  /* Native packed uint4b8 INT4-g128 routed expert pipeline state (Hy4.1-Flash) */
  std::vector<LoomCpuInt4RoutedExpertTask> int4_tasks_buf;
  std::vector<float> int4_x_scales;
  std::vector<size_t> int4_x_sc_offsets;
  std::vector<float> int4_mid_scales;
  std::vector<size_t> int4_mid_sc_offsets;
  std::vector<WorkItem> stage1b_items;
  bool pipe_has_stage1b = false;
  std::vector<uint16_t> routed_x_q;          /* Optional W4A4-matched gate input scratch */
  std::vector<uint16_t> routed_x_q_up;       /* Optional W4A4-matched up input scratch (when scale differs) */
  std::vector<size_t> routed_x_offsets;
  std::vector<uint8_t> routed_up_diff_scale;
  std::vector<uint16_t> routed_mid_bf16;     /* SwiGLU intermediate [total_m * inter_dim] */
  std::vector<size_t> routed_mid_offsets;
  std::vector<float> routed_down_tmp;        /* Temp down_proj output when accumulate_out == true */
  std::vector<size_t> routed_down_offsets;

  /* Autonomous pipeline stage configuration (immutable for duration of an epoch). */
  bool pipe_has_stage0 = false;
  bool pipe_has_stage1 = false;
  bool pipe_has_stage2 = false;
  bool pipe_has_accum = false;
  bool pipe_has_reduce = false;

  bool stage1_uniform = false;
  int32_t pipe_row_tile = kRowTile;
  int32_t mxfp4_s1_tile = 32;
  int32_t mxfp4_s2_tile = 32;
  uint32_t stage1_tiles_per_task = 0;
  uint32_t stage1_total_items = 0;
  int32_t stage1_uniform_dim = 0;

  bool stage2_uniform = false;
  uint32_t stage2_tiles_per_task = 0;
  uint32_t stage2_total_items = 0;
  int32_t stage2_uniform_dim = 0;

  uint32_t pipe_accum_stripes = 0;
  int32_t pipe_accum_col_tile = kRowTile;
  int32_t pipe_accum_max_hidden = 0;

  LoomCpuRoutedReduceDesc routed_reduce_desc{};
  uint32_t pipe_reduce_stripes = 0;

  std::vector<WorkItem> work_items;
  std::vector<WorkItem> stage0_items;
  std::vector<WorkItem> stage1_items;
  std::vector<WorkItem> stage2_items;

  const void* const* prefetch_ptrs = nullptr;
  const size_t* prefetch_bytes = nullptr;
  uint32_t num_prefetch = 0;

  void wait_unlocked() {
    if (!in_flight) return;
    while (done_count.load(std::memory_order_acquire) < num_threads) {
      LOOM_CPU_PAUSE();
    }
    in_flight = false;
  }

  void dispatch_unlocked(OpKind op) {
    current_op = op;
    next_item.store(0, std::memory_order_relaxed);
    done_count.store(0, std::memory_order_relaxed);
    in_flight = true;
    /*
     * Zero-syscall hot spin-pool wakeup:
     * seq_cst RMW on `epoch` followed by seq_cst load of `sleeping_workers` pairs with the
     * worker's seq_cst RMW on `sleeping_workers` followed by seq_cst load of `epoch` before futex_wait.
     * Guarantees zero lost wakeups while skipping futex_wake_all() when all workers are spinning!
     */
    epoch.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
      spinpool_wake_all(&epoch);
    }
  }

  inline void worker_stage_barrier(int slot) {
    if (num_threads <= 1) return;
    const uint32_t prev = stage_arrived[slot].v.fetch_add(1, std::memory_order_acq_rel);
    if (prev + 1 < num_threads) {
      while (stage_arrived[slot].v.load(std::memory_order_acquire) < num_threads) {
        LOOM_CPU_PAUSE();
      }
    }
  }

  void run_reduce_f64_worker(std::atomic<uint32_t>& cursor, uint32_t total_stripes) {
    const LoomCpuRoutedReduceDesc desc = routed_reduce_desc;
    while (true) {
      const uint32_t stripe = cursor.fetch_add(1, std::memory_order_relaxed);
      if (stripe >= total_stripes) break;
      const int32_t d_begin = static_cast<int32_t>(stripe) * kReduceColTile;
      const int32_t d_end = std::min(desc.hidden_dim, d_begin + kReduceColTile);
      reduce_routed_moe_f64_stripe(desc, d_begin, d_end);
    }
  }

  void worker_loop(uint32_t tid) {
    if (tid < core_ids.size()) {
      spinpool_pin_core(core_ids[tid]);
    }
    std::vector<float> g_buf, u_buf;
    uint64_t seen_epoch = 0;
    const uint64_t spin_ns = static_cast<uint64_t>(spin_backoff_us) * 1000ULL;
    while (!stop_flag.load(std::memory_order_relaxed)) {
      uint64_t cur = epoch.load(std::memory_order_acquire);
      if (cur == seen_epoch) {
        const uint64_t spin_start = spinpool_monotonic_ns();
        uint32_t spin_iters = 0;
        while ((cur = epoch.load(std::memory_order_acquire)) == seen_epoch &&
               !stop_flag.load(std::memory_order_relaxed)) {
          LOOM_CPU_PAUSE();
          if ((++spin_iters & 63u) == 0u &&
              (spinpool_monotonic_ns() - spin_start) > spin_ns) {
            while (!stop_flag.load(std::memory_order_acquire)) {
              sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
              cur = epoch.load(std::memory_order_seq_cst);
              if (cur != seen_epoch || stop_flag.load(std::memory_order_acquire)) {
                sleeping_workers.fetch_sub(1, std::memory_order_release);
                break;
              }
              spinpool_wait_u64(&epoch, seen_epoch, 20000);
              sleeping_workers.fetch_sub(1, std::memory_order_release);
              cur = epoch.load(std::memory_order_acquire);
              if (cur != seen_epoch) break;
            }
            break;
          }
        }
        if (stop_flag.load(std::memory_order_acquire)) break;
      }
      if (stop_flag.load(std::memory_order_acquire)) break;
      seen_epoch = cur;

      if (current_op == OpKind::kGemv && tasks && !work_items.empty()) {
        const uint32_t total = static_cast<uint32_t>(work_items.size());
        while (true) {
          const uint32_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
          if (idx >= total) break;
          const WorkItem wi = work_items[idx];
          const LoomCpuExpertTask& t = tasks[wi.task_idx];
          compute_nvfp4_rows(
              t.w_nvfp4, t.s_e4m3, t.tensor_scale, t.x_bf16, t.y_fp32,
              t.m_tokens, t.n_dim, t.k_dim, wi.row_begin, wi.row_end);
        }
      } else if (current_op == OpKind::kRoutedPipeline) {
        /* Stage 0 (optional): Parallel W4A4 input quantize-dequantize. */
        if (pipe_has_stage0) {
          const uint32_t total0 = static_cast<uint32_t>(stage0_items.size());
          while (true) {
            const uint32_t idx = stage_next[0].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total0) break;
            const WorkItem wi = stage0_items[idx];
            const LoomCpuRoutedExpertTask& rt = routed_tasks[wi.task_idx];
            const int32_t m_cnt = wi.row_end - wi.row_begin;
            const size_t row_off = static_cast<size_t>(wi.row_begin) * rt.hidden_dim;
            const uint16_t* xr = rt.x_bf16 + row_off;
            quantize_dequantize_bf16_w4a4(
                xr, m_cnt, rt.hidden_dim, rt.gate_input_scale,
                routed_x_q.data() + routed_x_offsets[wi.task_idx] + row_off);
            if (routed_up_diff_scale[wi.task_idx]) {
              quantize_dequantize_bf16_w4a4(
                  xr, m_cnt, rt.hidden_dim, rt.up_input_scale,
                  routed_x_q_up.data() + routed_x_offsets[wi.task_idx] + row_off);
            }
          }
          worker_stage_barrier(0);
        }

        /* Stage 1: Gate + Up + Clamped SwiGLU + L1-hot W4A4 mid quantize. */
        if (pipe_has_stage1) {
          const uint32_t total1 = stage1_uniform ? stage1_total_items : static_cast<uint32_t>(stage1_items.size());
          while (true) {
            const uint32_t idx = stage_next[1].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total1) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage1_uniform) {
              task_idx = idx / stage1_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage1_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * pipe_row_tile;
              row_end = std::min(stage1_uniform_dim, row_begin + pipe_row_tile);
            } else {
              const WorkItem wi = stage1_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const LoomCpuRoutedExpertTask& rt = routed_tasks[task_idx];
            const int32_t rows = row_end - row_begin;
            const size_t tile_elems = static_cast<size_t>(rt.m_tokens) * rows;
            if (g_buf.size() < tile_elems) g_buf.resize(tile_elems);
            if (u_buf.size() < tile_elems) u_buf.resize(tile_elems);

            const uint16_t* x_gate = rt.emulate_w4a4
                ? (routed_x_q.data() + routed_x_offsets[task_idx])
                : rt.x_bf16;
            const uint16_t* x_up = (rt.emulate_w4a4 && routed_up_diff_scale[task_idx])
                ? (routed_x_q_up.data() + routed_x_offsets[task_idx])
                : x_gate;
            const float g_in = (rt.emulate_w4a4 && rt.gate_input_scale > 0.0f) ? rt.gate_input_scale : 1.0f;
            const float u_in = (rt.emulate_w4a4 && rt.up_input_scale > 0.0f) ? rt.up_input_scale : 1.0f;

            const size_t w_off = static_cast<size_t>(row_begin) * (rt.hidden_dim / 2);
            const size_t s_off = static_cast<size_t>(row_begin) * (rt.hidden_dim / 16);

            compute_nvfp4_rows(
                rt.gate_w + w_off, rt.gate_s + s_off, rt.gate_scale_2 * g_in,
                x_gate, g_buf.data(), rt.m_tokens, rows, rt.hidden_dim, 0, rows);
            compute_nvfp4_rows(
                rt.up_w + w_off, rt.up_s + s_off, rt.up_scale_2 * u_in,
                x_up, u_buf.data(), rt.m_tokens, rows, rt.hidden_dim, 0, rows);

            uint16_t* mid_base = routed_mid_bf16.data() + routed_mid_offsets[task_idx];
            for (int32_t m = 0; m < rt.m_tokens; ++m) {
              const float* gr = g_buf.data() + static_cast<size_t>(m) * rows;
              const float* ur = u_buf.data() + static_cast<size_t>(m) * rows;
              uint16_t* mr = mid_base + static_cast<size_t>(m) * rt.inter_dim + row_begin;
              if (rt.emulate_w4a4) {
                for (int32_t r = 0; r < rows; ++r) {
                  const float gb = bf16_to_f32(f32_to_bf16_rn(gr[r]));
                  const float ub = bf16_to_f32(f32_to_bf16_rn(ur[r]));
                  mr[r] = f32_to_bf16_rn(clamped_swiglu(gb, ub, rt.swiglu_limit));
                }
                /* Parallel L1-hot W4A4 quantize-dequantize for Stage 2 down_proj (rows is a multiple of 16). */
                quantize_dequantize_bf16_w4a4(mr, 1, rows, rt.down_input_scale, mr);
              } else {
                for (int32_t r = 0; r < rows; ++r) {
                  mr[r] = f32_to_bf16_rn(clamped_swiglu(gr[r], ur[r], rt.swiglu_limit));
                }
              }
            }
          }
          worker_stage_barrier(1);
        }

        /* Stage 2: Down projection + in-tile L1-hot BF16 rounding / routing_weights scaling. */
        if (pipe_has_stage2) {
          const uint32_t total2 = stage2_uniform ? stage2_total_items : static_cast<uint32_t>(stage2_items.size());
          while (true) {
            const uint32_t idx = stage_next[2].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total2) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage2_uniform) {
              task_idx = idx / stage2_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage2_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * pipe_row_tile;
              row_end = std::min(stage2_uniform_dim, row_begin + pipe_row_tile);
            } else {
              const WorkItem wi = stage2_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const LoomCpuRoutedExpertTask& rt = routed_tasks[task_idx];
            const uint16_t* mid_in = routed_mid_bf16.data() + routed_mid_offsets[task_idx];
            const float d_in = (rt.emulate_w4a4 && rt.down_input_scale > 0.0f) ? rt.down_input_scale : 1.0f;
            float* dst = rt.accumulate_out
                ? (routed_down_tmp.data() + routed_down_offsets[task_idx])
                : rt.out_fp32;
            compute_nvfp4_rows(
                rt.down_w, rt.down_s, rt.down_scale_2 * d_in,
                mid_in, dst, rt.m_tokens, rt.hidden_dim, rt.inter_dim, row_begin, row_end);
            if (rt.accumulate_out) {
              if (rt.emulate_w4a4) {
                apply_down_epilogue_tile(dst, rt.m_tokens, rt.hidden_dim, row_begin, row_end,
                                         /*round_bf16=*/true, /*routing_weights=*/nullptr);
              }
            } else {
              apply_down_epilogue_tile(dst, rt.m_tokens, rt.hidden_dim, row_begin, row_end,
                                       rt.emulate_w4a4, rt.routing_weights);
            }
          }
          if (pipe_has_accum || pipe_has_reduce) {
            worker_stage_barrier(2);
          }
        }

        /* Stage 3a (optional): Parallel deterministic FP32 task accumulation in ascending task order. */
        if (pipe_has_accum) {
          const uint32_t total3a = pipe_accum_stripes;
          while (true) {
            const uint32_t stripe = stage_next[3].v.fetch_add(1, std::memory_order_relaxed);
            if (stripe >= total3a) break;
            const int32_t d_begin = static_cast<int32_t>(stripe) * pipe_accum_col_tile;
            const int32_t d_end = std::min(pipe_accum_max_hidden, d_begin + pipe_accum_col_tile);
            for (uint32_t i = 0; i < num_routed_tasks; ++i) {
              const auto& rt = routed_tasks[i];
              if (rt.m_tokens == 0 || !rt.accumulate_out || d_begin >= rt.hidden_dim) continue;
              const int32_t col_end = std::min(d_end, rt.hidden_dim);
              const float* src = routed_down_tmp.data() + routed_down_offsets[i];
              for (int32_t m = 0; m < rt.m_tokens; ++m) {
                const float w = rt.routing_weights ? rt.routing_weights[m] : 1.0f;
                const float* sr = src + static_cast<size_t>(m) * rt.hidden_dim;
                float* dr = rt.out_fp32 + static_cast<size_t>(m) * rt.hidden_dim;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
                if (cpu_use_avx512_bf16()) {
                  loom_cpu_avx512::accum_weighted_f32(dr, sr, w, d_begin, col_end);
                } else
#endif
                {
                  for (int32_t d = d_begin; d < col_end; ++d) {
                    dr[d] += w * sr[d];
                  }
                }
              }
            }
          }
          if (pipe_has_reduce) {
            worker_stage_barrier(3);
          }
        }

        /* Stage 3b (optional): Parallel deterministic AVX-512 FP64 weighted token reduction. */
        if (pipe_has_reduce) {
          run_reduce_f64_worker(stage_next[4].v, pipe_reduce_stripes);
        }
      } else if (current_op == OpKind::kMxfp4RoutedPipeline) {
        /* Stage 0: Convert task x_fp8 -> lossless BF16 for Zen 5 vdpbf16ps (skipped when inlined on host!). */
        if (!stage0_items.empty()) {
          const uint32_t total0 = static_cast<uint32_t>(stage0_items.size());
          while (true) {
            const uint32_t idx = stage_next[0].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total0) break;
            const WorkItem wi = stage0_items[idx];
            const auto& mt = mxfp4_tasks_buf[wi.task_idx];
            const size_t base = static_cast<size_t>(wi.row_begin) * mt.hidden_dim;
            const size_t cnt = static_cast<size_t>(wi.row_end - wi.row_begin) * mt.hidden_dim;
            const uint8_t* src = mt.x_fp8 + base;
            uint16_t* dst = mxfp4_x_bf16.data() + mxfp4_x_offsets[wi.task_idx] + base;
            convert_fp8_to_bf16(src, dst, cnt);
          }
          worker_stage_barrier(0);
        }
        /* Stage 1: Fused w1 + w3 -> BF16 -> AVX-512 FP64 clamped SwiGLU * rw -> BF16 -> zero-gather MXFP8 quant! */
        {
          const uint32_t total1 = stage1_uniform ? stage1_total_items : static_cast<uint32_t>(stage1_items.size());
          while (true) {
            const uint32_t idx = stage_next[1].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total1) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage1_uniform) {
              task_idx = idx / stage1_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage1_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * mxfp4_s1_tile;
              row_end = std::min(stage1_uniform_dim, row_begin + mxfp4_s1_tile);
            } else {
              const WorkItem wi = stage1_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const auto& mt = mxfp4_tasks_buf[task_idx];
            const int32_t rows = row_end - row_begin;
            const size_t tile_elems = static_cast<size_t>(mt.m_tokens) * rows;
            if (g_buf.size() < tile_elems) g_buf.resize(tile_elems);
            if (u_buf.size() < tile_elems) u_buf.resize(tile_elems);
            const uint16_t* x_q = mxfp4_x_bf16.data() + mxfp4_x_offsets[task_idx];
            const size_t w_off = static_cast<size_t>(row_begin) * (mt.hidden_dim / 2);
            const size_t s_off = static_cast<size_t>(row_begin) * (mt.hidden_dim / 32);
            compute_mxfp4_gate_up_rows(mt.w1_fp4 + w_off, mt.w1_scale + s_off,
                                       mt.w3_fp4 + w_off, mt.w3_scale + s_off,
                                       x_q, mt.x_ue8m0, g_buf.data(), u_buf.data(),
                                       mt.m_tokens, rows, mt.hidden_dim, 0, rows);
            uint16_t* mid_base = mxfp4_mid_bf16.data() + mxfp4_mid_offsets[task_idx];
            uint8_t* mid_sc_base = mxfp4_mid_ue8m0.data() + mxfp4_mid_sc_offsets[task_idx];
            const int32_t inter_blks = mt.inter_dim / 32;
            for (int32_t m = 0; m < mt.m_tokens; ++m) {
              const float* gr = g_buf.data() + static_cast<size_t>(m) * rows;
              const float* ur = u_buf.data() + static_cast<size_t>(m) * rows;
              const float rw = mt.routing_weights ? mt.routing_weights[m] : 1.0f;
              uint16_t* mr = mid_base + static_cast<size_t>(m) * mt.inter_dim + row_begin;
              uint8_t* ms = mid_sc_base + static_cast<size_t>(m) * inter_blks + (row_begin / 32);
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
              if (cpu_use_avx512_bf16()) {
                loom_cpu_avx512::dsv41_swiglu_row_bf16(gr, ur, rows, mt.swiglu_limit, rw, mr);
              } else
#endif
              {
                for (int32_t r = 0; r < rows; ++r) {
                  const float gb = bf16_to_f32(f32_to_bf16_rn(gr[r]));
                  const float ub = bf16_to_f32(f32_to_bf16_rn(ur[r]));
                  mr[r] = f32_to_bf16_rn(dsv41_clamped_swiglu_f64(gb, ub, mt.swiglu_limit) * rw);
                }
              }
              quantize_bf16_to_mxfp8_and_bf16(mr, rows, mr, ms, nullptr);
            }
          }
          worker_stage_barrier(1);
        }
        /* Stage 2: w2 (Down) -> out_bf16[m, hidden_dim] */
        {
          const uint32_t total2 = stage2_uniform ? stage2_total_items : static_cast<uint32_t>(stage2_items.size());
          while (true) {
            const uint32_t idx = stage_next[2].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total2) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage2_uniform) {
              task_idx = idx / stage2_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage2_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * mxfp4_s2_tile;
              row_end = std::min(stage2_uniform_dim, row_begin + mxfp4_s2_tile);
            } else {
              const WorkItem wi = stage2_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const auto& mt = mxfp4_tasks_buf[task_idx];
            const int32_t rows = row_end - row_begin;
            const size_t tile_elems = static_cast<size_t>(mt.m_tokens) * rows;
            if (g_buf.size() < tile_elems) g_buf.resize(tile_elems);
            const uint16_t* mid_q = mxfp4_mid_bf16.data() + mxfp4_mid_offsets[task_idx];
            const uint8_t* mid_s = mxfp4_mid_ue8m0.data() + mxfp4_mid_sc_offsets[task_idx];
            const size_t w_off = static_cast<size_t>(row_begin) * (mt.inter_dim / 2);
            const size_t s_off = static_cast<size_t>(row_begin) * (mt.inter_dim / 32);
            compute_mxfp4_rows(mt.w2_fp4 + w_off, mt.w2_scale + s_off, mid_q, mid_s,
                               g_buf.data(), mt.m_tokens, rows, mt.inter_dim, 0, rows);
            for (int32_t m = 0; m < mt.m_tokens; ++m) {
              const float* dr = g_buf.data() + static_cast<size_t>(m) * rows;
              uint16_t* dst = mt.out_bf16 + static_cast<size_t>(m) * mt.hidden_dim + row_begin;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
              if (cpu_use_avx512_bf16()) {
                loom_cpu_avx512::convert_f32_to_bf16_rn(dr, dst, rows);
              } else
#endif
              {
                for (int32_t r = 0; r < rows; ++r) dst[r] = f32_to_bf16_rn(dr[r]);
              }
            }
          }
        }
      } else if (current_op == OpKind::kInt4RoutedPipeline) {
        /* Stage 0 (optional): Parallel per-token FP8 quantization of x_bf16. */
        if (pipe_has_stage0) {
          const uint32_t total0 = static_cast<uint32_t>(stage0_items.size());
          while (true) {
            const uint32_t idx = stage_next[0].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total0) break;
            const WorkItem wi = stage0_items[idx];
            const auto& it = int4_tasks_buf[wi.task_idx];
            const int32_t m_cnt = wi.row_end - wi.row_begin;
            const size_t row_off = static_cast<size_t>(wi.row_begin) * it.hidden_dim;
            quantize_per_token_fp8_bf16(
                it.x_bf16 + row_off, m_cnt, it.hidden_dim,
                routed_x_q.data() + routed_x_offsets[wi.task_idx] + row_off,
                int4_x_scales.data() + int4_x_sc_offsets[wi.task_idx] + wi.row_begin);
          }
          worker_stage_barrier(0);
        }

        /* Stage 1: Gate + Up + BF16-rounded Clamped SwiGLU -> routed_mid_bf16. */
        if (pipe_has_stage1) {
          const uint32_t total1 = stage1_uniform ? stage1_total_items : static_cast<uint32_t>(stage1_items.size());
          while (true) {
            const uint32_t idx = stage_next[1].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total1) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage1_uniform) {
              task_idx = idx / stage1_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage1_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * pipe_row_tile;
              row_end = std::min(stage1_uniform_dim, row_begin + pipe_row_tile);
            } else {
              const WorkItem wi = stage1_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const auto& it = int4_tasks_buf[task_idx];
            const int32_t rows = row_end - row_begin;
            const size_t tile_elems = static_cast<size_t>(it.m_tokens) * rows;
            if (g_buf.size() < tile_elems) g_buf.resize(tile_elems);
            if (u_buf.size() < tile_elems) u_buf.resize(tile_elems);

            const uint16_t* x_in = it.emulate_w4a8
                ? (routed_x_q.data() + routed_x_offsets[task_idx])
                : it.x_bf16;
            const float* x_sc = it.emulate_w4a8
                ? (int4_x_scales.data() + int4_x_sc_offsets[task_idx])
                : nullptr;
            const size_t w_off = static_cast<size_t>(row_begin) * (it.hidden_dim / 8);
            const size_t s_off = static_cast<size_t>(row_begin) * (it.hidden_dim / 128);

            compute_int4_g128_rows(
                it.gate_w + w_off, it.gate_s + s_off, x_in, x_sc,
                g_buf.data(), it.m_tokens, rows, it.hidden_dim, 0, rows);
            compute_int4_g128_rows(
                it.up_w + w_off, it.up_s + s_off, x_in, x_sc,
                u_buf.data(), it.m_tokens, rows, it.hidden_dim, 0, rows);

            uint16_t* mid_base = routed_mid_bf16.data() + routed_mid_offsets[task_idx];
            const double silu_at_limit =
                (it.swiglu_limit > 0.0f)
                    ? (static_cast<double>(it.swiglu_limit) / (1.0 + std::exp(-static_cast<double>(it.swiglu_limit))))
                    : 0.0;
            for (int32_t m = 0; m < it.m_tokens; ++m) {
              const float* gr = g_buf.data() + static_cast<size_t>(m) * rows;
              const float* ur = u_buf.data() + static_cast<size_t>(m) * rows;
              uint16_t* mr = mid_base + static_cast<size_t>(m) * it.inter_dim + row_begin;
              for (int32_t r = 0; r < rows; ++r) {
                const uint16_t gb_bits = f32_to_bf16_rn(gr[r]);
                const float ub = bf16_to_f32(f32_to_bf16_rn(ur[r]));
                mr[r] = f32_to_bf16_rn(int4_clamped_swiglu_f64_lut(gb_bits, ub, it.swiglu_limit, silu_at_limit));
              }
            }
          }
          worker_stage_barrier(1);
        }

        /* Stage 1b (optional): Parallel full-row per-token FP8 quantization of routed_mid_bf16. */
        if (pipe_has_stage1b) {
          const uint32_t total1b = static_cast<uint32_t>(stage1b_items.size());
          while (true) {
            const uint32_t idx = stage_next[2].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total1b) break;
            const WorkItem wi = stage1b_items[idx];
            const auto& it = int4_tasks_buf[wi.task_idx];
            const int32_t m_cnt = wi.row_end - wi.row_begin;
            uint16_t* mid_row = routed_mid_bf16.data() + routed_mid_offsets[wi.task_idx] +
                                static_cast<size_t>(wi.row_begin) * it.inter_dim;
            float* mid_sc = int4_mid_scales.data() + int4_mid_sc_offsets[wi.task_idx] + wi.row_begin;
            quantize_per_token_fp8_bf16(mid_row, m_cnt, it.inter_dim, mid_row, mid_sc);
          }
          worker_stage_barrier(2);
        }

        /* Stage 2: Down projection + BF16 rounding + optional routing weight scaling. */
        if (pipe_has_stage2) {
          const uint32_t total2 = stage2_uniform ? stage2_total_items : static_cast<uint32_t>(stage2_items.size());
          while (true) {
            const uint32_t idx = stage_next[3].v.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total2) break;
            uint32_t task_idx;
            int32_t row_begin;
            int32_t row_end;
            if (stage2_uniform) {
              task_idx = idx / stage2_tiles_per_task;
              const uint32_t tile = idx - task_idx * stage2_tiles_per_task;
              row_begin = static_cast<int32_t>(tile) * pipe_row_tile;
              row_end = std::min(stage2_uniform_dim, row_begin + pipe_row_tile);
            } else {
              const WorkItem wi = stage2_items[idx];
              task_idx = wi.task_idx;
              row_begin = wi.row_begin;
              row_end = wi.row_end;
            }
            const auto& it = int4_tasks_buf[task_idx];
            const uint16_t* mid_in = routed_mid_bf16.data() + routed_mid_offsets[task_idx];
            const float* mid_sc = it.emulate_w4a8
                ? (int4_mid_scales.data() + int4_mid_sc_offsets[task_idx])
                : nullptr;
            float* dst = it.accumulate_out
                ? (routed_down_tmp.data() + routed_down_offsets[task_idx])
                : it.out_fp32;
            compute_int4_g128_rows(
                it.down_w, it.down_s, mid_in, mid_sc, dst,
                it.m_tokens, it.hidden_dim, it.inter_dim, row_begin, row_end);
            if (it.accumulate_out) {
              apply_down_epilogue_tile(dst, it.m_tokens, it.hidden_dim, row_begin, row_end,
                                       /*round_bf16=*/true, /*routing_weights=*/nullptr);
            } else {
              apply_down_epilogue_tile(dst, it.m_tokens, it.hidden_dim, row_begin, row_end,
                                       /*round_bf16=*/true, it.routing_weights);
            }
          }
          if (pipe_has_accum || pipe_has_reduce) {
            worker_stage_barrier(3);
          }
        }

        /* Stage 3a (optional): Parallel deterministic FP32 task accumulation in ascending task order. */
        if (pipe_has_accum) {
          const uint32_t total3a = pipe_accum_stripes;
          while (true) {
            const uint32_t stripe = stage_next[4].v.fetch_add(1, std::memory_order_relaxed);
            if (stripe >= total3a) break;
            const int32_t d_begin = static_cast<int32_t>(stripe) * pipe_accum_col_tile;
            const int32_t d_end = std::min(pipe_accum_max_hidden, d_begin + pipe_accum_col_tile);
            const uint32_t n_tasks = static_cast<uint32_t>(int4_tasks_buf.size());
            for (uint32_t i = 0; i < n_tasks; ++i) {
              const auto& it = int4_tasks_buf[i];
              if (it.m_tokens == 0 || !it.accumulate_out || d_begin >= it.hidden_dim) continue;
              const int32_t col_end = std::min(d_end, it.hidden_dim);
              const float* src = routed_down_tmp.data() + routed_down_offsets[i];
              for (int32_t m = 0; m < it.m_tokens; ++m) {
                const float w = it.routing_weights ? it.routing_weights[m] : 1.0f;
                const float* sr = src + static_cast<size_t>(m) * it.hidden_dim;
                float* dr = it.out_fp32 + static_cast<size_t>(m) * it.hidden_dim;
#if defined(LOOM_CPU_RUNTIME_AVX512) && defined(__x86_64__)
                if (cpu_use_avx512_bf16()) {
                  loom_cpu_avx512::accum_weighted_f32(dr, sr, w, d_begin, col_end);
                } else
#endif
                {
                  for (int32_t d = d_begin; d < col_end; ++d) {
                    dr[d] += w * sr[d];
                  }
                }
              }
            }
          }
          if (pipe_has_reduce) {
            worker_stage_barrier(4);
          }
        }

        /* Stage 3b (optional): Parallel deterministic AVX-512 FP64 weighted token reduction. */
        if (pipe_has_reduce) {
          run_reduce_f64_worker(stage_next[5].v, pipe_reduce_stripes);
        }
      } else if (current_op == OpKind::kReduceF64) {
        run_reduce_f64_worker(next_item, pipe_reduce_stripes);
      } else if (current_op == OpKind::kPrefetchL3 && prefetch_ptrs) {
        volatile uint64_t sink = 0;
        for (uint32_t i = 0; i < num_prefetch; ++i) {
          const uint8_t* base = static_cast<const uint8_t*>(prefetch_ptrs[i]);
          const size_t len = prefetch_bytes[i];
          const size_t chunk = (len + num_threads - 1) / num_threads;
          const size_t off0 = std::min(len, static_cast<size_t>(tid) * chunk);
          const size_t off1 = std::min(len, off0 + chunk);
          for (size_t off = off0; off + 64 <= off1; off += 64) {
            sink += base[off];
          }
        }
        (void)sink;
      }
      done_count.fetch_add(1, std::memory_order_release);
    }
  }
};

extern "C" {

LoomCpuPoolHandle loom_cpu_pool_create(const uint32_t* core_ids,
                                       uint32_t num_threads,
                                       uint32_t spin_backoff_us) {
  LoomCpuPool* pool = nullptr;
  try {
    std::call_once(g_lut_once, init_ue4m3_lut);
    if (num_threads == 0) num_threads = 12;
    pool = new LoomCpuPool();
    pool->num_threads = num_threads;
    pool->spin_backoff_us = spin_backoff_us > 0 ? spin_backoff_us : 5000;
    if (core_ids) {
      pool->core_ids.assign(core_ids, core_ids + num_threads);
    }
    pool->workers.reserve(num_threads);
    for (uint32_t i = 0; i < num_threads; ++i) {
      pool->workers.emplace_back([pool, i]() { pool->worker_loop(i); });
    }
    return pool;
  } catch (...) {
    if (pool) loom_cpu_pool_destroy(pool);
    return nullptr;
  }
}

void loom_cpu_pool_destroy(LoomCpuPoolHandle pool) {
  if (!pool) return;
  {
    std::lock_guard<std::mutex> lk(pool->api_mu);
    pool->wait_unlocked();
    pool->routed_async_in_flight = false;
    pool->current_op = LoomCpuPool::OpKind::kNone;
    pool->stop_flag.store(true, std::memory_order_seq_cst);
    pool->epoch.fetch_add(1, std::memory_order_seq_cst);
    spinpool_wake_all(&pool->epoch);
  }
  for (auto& w : pool->workers) {
    if (w.joinable()) w.join();
  }
  delete pool;
}

void loom_cpu_pool_wait(LoomCpuPoolHandle pool) {
  if (!pool) return;
  std::lock_guard<std::mutex> lk(pool->api_mu);
  pool->wait_unlocked();
  pool->routed_async_in_flight = false;
}

int32_t loom_cpu_run_nvfp4_experts(LoomCpuPoolHandle pool,
                                   const LoomCpuExpertTask* tasks,
                                   uint32_t num_tasks) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!pool || (!tasks && num_tasks > 0)) return -1;
  if (num_tasks == 0) return 0;

  for (uint32_t i = 0; i < num_tasks; ++i) {
    const auto& t = tasks[i];
    if (!t.w_nvfp4 || !t.s_e4m3 || !t.x_bf16 || !t.y_fp32) return -1;
    if (t.m_tokens < 0 || t.n_dim <= 0 || t.k_dim <= 0 || (t.k_dim % 16) != 0) return -2;
  }

  std::lock_guard<std::mutex> lk(pool->api_mu);
  pool->wait_unlocked();
  pool->routed_async_in_flight = false;

  try {
    pool->work_items.clear();
    for (uint32_t i = 0; i < num_tasks; ++i) {
      if (tasks[i].m_tokens == 0) continue;
      for (int32_t r = 0; r < tasks[i].n_dim; r += kRowTile) {
        pool->work_items.push_back({i, r, std::min(tasks[i].n_dim, r + kRowTile)});
      }
    }
  } catch (...) {
    pool->work_items.clear();
    return -3;
  }
  if (pool->work_items.empty()) return 0;

  pool->tasks = tasks;
  pool->num_tasks = num_tasks;
  pool->dispatch_unlocked(LoomCpuPool::OpKind::kGemv);
  pool->wait_unlocked();
  return 0;
}

int32_t loom_cpu_begin_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuRoutedExpertTask* tasks,
    uint32_t num_tasks,
    const LoomCpuRoutedReduceDesc* reduce_opt) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!pool || (!tasks && num_tasks > 0)) return -1;

  for (uint32_t i = 0; i < num_tasks; ++i) {
    const auto& rt = tasks[i];
    if (!rt.gate_w || !rt.gate_s || !rt.up_w || !rt.up_s || !rt.down_w || !rt.down_s ||
        !rt.x_bf16 || !rt.out_fp32) {
      return -1;
    }
    if (rt.m_tokens < 0 || rt.hidden_dim <= 0 || rt.inter_dim <= 0 ||
        (rt.hidden_dim % 16) != 0 || (rt.inter_dim % 16) != 0) {
      return -2;
    }
  }
  if (reduce_opt) {
    const int32_t vrc = validate_reduce_desc(reduce_opt);
    if (vrc != 0) return vrc;
  }

  std::lock_guard<std::mutex> lk(pool->api_mu);
  if (pool->routed_async_in_flight) return -1;
  pool->wait_unlocked();

  const bool want_reduce = (reduce_opt != nullptr && reduce_opt->num_tokens > 0);
  if (num_tasks == 0 && !want_reduce) {
    return 0;
  }

  try {
    if (num_tasks > 0) {
      pool->routed_tasks_buf.assign(tasks, tasks + num_tasks);
    } else {
      pool->routed_tasks_buf.clear();
    }
    pool->routed_tasks = pool->routed_tasks_buf.data();
    pool->num_routed_tasks = num_tasks;

    pool->routed_x_offsets.resize(num_tasks);
    pool->routed_up_diff_scale.assign(num_tasks, 0u);
    pool->routed_mid_offsets.resize(num_tasks);
    pool->routed_down_offsets.resize(num_tasks);

    size_t total_x_q = 0;
    size_t total_mid = 0;
    size_t total_down = 0;
    size_t total_quant_rows = 0;
    bool any_up_diff = false;
    bool any_active_task = false;
    bool any_accum = false;
    bool accum_same_hidden = true;
    int32_t first_accum_hidden = 0;
    int32_t max_accum_hidden = 0;

    bool uniform_dims = (num_tasks > 0);
    const int32_t first_inter = (num_tasks > 0) ? tasks[0].inter_dim : 0;
    const int32_t first_hidden = (num_tasks > 0) ? tasks[0].hidden_dim : 0;

    for (uint32_t i = 0; i < num_tasks; ++i) {
      const auto& rt = tasks[i];
      pool->routed_x_offsets[i] = total_x_q;
      pool->routed_mid_offsets[i] = total_mid;
      pool->routed_down_offsets[i] = total_down;
      if (rt.m_tokens == 0) {
        uniform_dims = false;
        continue;
      }
      any_active_task = true;
      if (rt.inter_dim != first_inter || rt.hidden_dim != first_hidden) {
        uniform_dims = false;
      }
      const size_t mh = static_cast<size_t>(rt.m_tokens) * static_cast<size_t>(rt.hidden_dim);
      const size_t mi = static_cast<size_t>(rt.m_tokens) * static_cast<size_t>(rt.inter_dim);
      if (rt.emulate_w4a4) {
        if (mh > std::numeric_limits<size_t>::max() - total_x_q) return -3;
        total_x_q += mh;
        total_quant_rows += static_cast<size_t>(rt.m_tokens);
        if (rt.up_input_scale != rt.gate_input_scale) {
          pool->routed_up_diff_scale[i] = 1u;
          any_up_diff = true;
        }
      }
      if (mi > std::numeric_limits<size_t>::max() - total_mid) return -3;
      total_mid += mi;
      if (rt.accumulate_out) {
        if (mh > std::numeric_limits<size_t>::max() - total_down) return -3;
        total_down += mh;
        if (!any_accum) {
          first_accum_hidden = rt.hidden_dim;
          any_accum = true;
        } else if (rt.hidden_dim != first_accum_hidden) {
          accum_same_hidden = false;
        }
        if (rt.hidden_dim > max_accum_hidden) max_accum_hidden = rt.hidden_dim;
      }
    }

    /* High-water-mark scratch growth: zero steady-state allocations AND zero per-layer memset zero-fills! */
    if (total_x_q > 0) {
      if (pool->routed_x_q.size() < total_x_q) pool->routed_x_q.resize(total_x_q);
      if (any_up_diff && pool->routed_x_q_up.size() < total_x_q) pool->routed_x_q_up.resize(total_x_q);
    }
    if (total_mid > 0 && pool->routed_mid_bf16.size() < total_mid) {
      pool->routed_mid_bf16.resize(total_mid);
    }
    if (total_down > 0 && pool->routed_down_tmp.size() < total_down) {
      pool->routed_down_tmp.resize(total_down);
    }

    /* Stage 0: inline small W4A4 input quantization on host (<= 32K elems = <= 21 Hy4 token-rows, <3 us!)
     * to eliminate 41 full cross-CCD worker barriers per step; parallelize only for large prefill batches! */
    pool->stage0_items.clear();
    if (total_x_q > 0) {
      const bool inline_stage0 = (total_x_q <= 32768u);
      if (inline_stage0) {
        for (uint32_t i = 0; i < num_tasks; ++i) {
          const auto& rt = tasks[i];
          if (!rt.emulate_w4a4 || rt.m_tokens == 0) continue;
          quantize_dequantize_bf16_w4a4(
              rt.x_bf16, rt.m_tokens, rt.hidden_dim, rt.gate_input_scale,
              pool->routed_x_q.data() + pool->routed_x_offsets[i]);
          if (pool->routed_up_diff_scale[i]) {
            quantize_dequantize_bf16_w4a4(
                rt.x_bf16, rt.m_tokens, rt.hidden_dim, rt.up_input_scale,
                pool->routed_x_q_up.data() + pool->routed_x_offsets[i]);
          }
        }
      } else {
        const int32_t m_step = (total_quant_rows >= static_cast<size_t>(pool->num_threads) * 4u) ? 2 : 1;
        for (uint32_t i = 0; i < num_tasks; ++i) {
          const auto& rt = tasks[i];
          if (!rt.emulate_w4a4 || rt.m_tokens == 0) continue;
          for (int32_t m = 0; m < rt.m_tokens; m += m_step) {
            pool->stage0_items.push_back({i, m, std::min(rt.m_tokens, m + m_step)});
          }
        }
      }
    }
    pool->pipe_has_stage0 = !pool->stage0_items.empty();

    /* Stage 1 & Stage 2: balanced row-tile sizing across 14-15 Zen 5 cores (keeps >= 5x cores work items
     * so num_tasks=6 on Hy4 D=1536 has 72 items instead of 36, cutting tail imbalance from 33% -> <8%!). */
    pool->pipe_has_stage1 = any_active_task;
    pool->pipe_has_stage2 = any_active_task;
    if (any_active_task) {
      const int32_t rt_tile = (num_tasks >= 12u) ? 256 : ((num_tasks >= 6u) ? 128 : kRowTile);
      pool->pipe_row_tile = rt_tile;
      if (uniform_dims) {
        pool->stage1_uniform = true;
        pool->stage1_uniform_dim = first_inter;
        pool->stage1_tiles_per_task = static_cast<uint32_t>((first_inter + rt_tile - 1) / rt_tile);
        pool->stage1_total_items = num_tasks * pool->stage1_tiles_per_task;

        pool->stage2_uniform = true;
        pool->stage2_uniform_dim = first_hidden;
        pool->stage2_tiles_per_task = static_cast<uint32_t>((first_hidden + rt_tile - 1) / rt_tile);
        pool->stage2_total_items = num_tasks * pool->stage2_tiles_per_task;
      } else {
        pool->stage1_uniform = false;
        pool->stage2_uniform = false;
        pool->stage1_items.clear();
        pool->stage2_items.clear();
        for (uint32_t i = 0; i < num_tasks; ++i) {
          if (tasks[i].m_tokens == 0) continue;
          for (int32_t r = 0; r < tasks[i].inter_dim; r += rt_tile) {
            pool->stage1_items.push_back({i, r, std::min(tasks[i].inter_dim, r + rt_tile)});
          }
          for (int32_t r = 0; r < tasks[i].hidden_dim; r += rt_tile) {
            pool->stage2_items.push_back({i, r, std::min(tasks[i].hidden_dim, r + rt_tile)});
          }
        }
      }
    }

    /* Stage 3a: parallel deterministic FP32 accumulation across disjoint column stripes. */
    pool->pipe_has_accum = any_accum;
    if (any_accum) {
      pool->pipe_accum_max_hidden = max_accum_hidden;
      if (accum_same_hidden) {
        pool->pipe_accum_col_tile = kRowTile;
        pool->pipe_accum_stripes = static_cast<uint32_t>((max_accum_hidden + kRowTile - 1) / kRowTile);
      } else {
        pool->pipe_accum_col_tile = max_accum_hidden;
        pool->pipe_accum_stripes = 1u;
      }
    }

    /* Stage 3b: optional parallel deterministic AVX-512 FP64 token reduction. */
    pool->pipe_has_reduce = want_reduce;
    if (want_reduce) {
      pool->routed_reduce_desc = *reduce_opt;
      pool->pipe_reduce_stripes =
          static_cast<uint32_t>((reduce_opt->hidden_dim + kReduceColTile - 1) / kReduceColTile);
    }

    if (!pool->pipe_has_stage0 && !pool->pipe_has_stage1 && !pool->pipe_has_stage2 &&
        !pool->pipe_has_accum && !pool->pipe_has_reduce) {
      return 0;
    }
  } catch (...) {
    pool->routed_tasks_buf.clear();
    pool->routed_tasks = nullptr;
    pool->num_routed_tasks = 0;
    pool->stage0_items.clear();
    pool->stage1_items.clear();
    pool->stage2_items.clear();
    pool->routed_async_in_flight = false;
    return -3;
  }

  for (int s = 0; s < 5; ++s) {
    pool->stage_next[s].v.store(0, std::memory_order_relaxed);
  }
  for (int s = 0; s < 4; ++s) {
    pool->stage_arrived[s].v.store(0, std::memory_order_relaxed);
  }

  pool->dispatch_unlocked(LoomCpuPool::OpKind::kRoutedPipeline);
  pool->routed_async_in_flight = true;
  return 0;
}

int32_t loom_cpu_wait_routed_moe_experts(LoomCpuPoolHandle pool) {
  if (!pool) return -1;
  std::lock_guard<std::mutex> lk(pool->api_mu);
  pool->wait_unlocked();
  pool->routed_async_in_flight = false;
  return 0;
}

int32_t loom_cpu_reduce_routed_moe_f64(
    LoomCpuPoolHandle pool,
    const LoomCpuRoutedReduceDesc* desc) {
  if (!pool) return -1;
  const int32_t vrc = validate_reduce_desc(desc);
  if (vrc != 0) return vrc;

  std::lock_guard<std::mutex> lk(pool->api_mu);
  if (pool->routed_async_in_flight) return -1;
  pool->wait_unlocked();
  if (desc->num_tokens == 0) return 0;

  pool->routed_reduce_desc = *desc;
  pool->pipe_reduce_stripes =
      static_cast<uint32_t>((desc->hidden_dim + kReduceColTile - 1) / kReduceColTile);
  pool->dispatch_unlocked(LoomCpuPool::OpKind::kReduceF64);
  pool->wait_unlocked();
  return 0;
}

int32_t loom_cpu_run_routed_moe_experts(LoomCpuPoolHandle pool,
                                        const LoomCpuRoutedExpertTask* tasks,
                                        uint32_t num_tasks) {
  const int32_t rc = loom_cpu_begin_routed_moe_experts(pool, tasks, num_tasks, nullptr);
  if (rc != 0) return rc;
  return loom_cpu_wait_routed_moe_experts(pool);
}

void loom_cpu_prefetch_experts_l3(LoomCpuPoolHandle pool,
                                  const void* const* expert_ptrs,
                                  const size_t* expert_bytes,
                                  uint32_t num_experts) {
  if (!pool || !expert_ptrs || !expert_bytes || num_experts == 0) return;
  std::lock_guard<std::mutex> lk(pool->api_mu);
  pool->wait_unlocked();
  pool->routed_async_in_flight = false;
  pool->prefetch_ptrs = expert_ptrs;
  pool->prefetch_bytes = expert_bytes;
  pool->num_prefetch = num_experts;
  pool->dispatch_unlocked(LoomCpuPool::OpKind::kPrefetchL3);
  /* Async non-blocking: next pool call waits cleanly via wait_unlocked(). */
}

int32_t loom_cpu_quantize_bf16_to_nvfp4(const uint16_t* x_bf16,
                                        int32_t m_tokens,
                                        int32_t k_dim,
                                        float input_scale,
                                        uint8_t* out_e2m1,
                                        uint8_t* out_ue4m3) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!x_bf16 || !out_e2m1 || !out_ue4m3 || m_tokens < 0 || k_dim <= 0 || (k_dim % 16) != 0) {
    return -1;
  }
  const float safe_in_scale = (input_scale > 0.0f) ? input_scale : 1.0f;
  const int32_t k_blocks = k_dim / 16;
  const int32_t k_bytes = k_dim / 2;
  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    uint8_t* qr = out_e2m1 + static_cast<size_t>(m) * k_bytes;
    uint8_t* sr = out_ue4m3 + static_cast<size_t>(m) * k_blocks;
    for (int32_t b = 0; b < k_blocks; ++b) {
      float vals[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = bf16_to_f32(xr[b * 16 + i]);
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
      }
      const uint8_t sf_bits = encode_ue4m3_rn(amax / (6.0f * safe_in_scale));
      sr[b] = sf_bits;
      const float sf = g_ue4m3_lut[sf_bits] * safe_in_scale;
      const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      for (int i = 0; i < 16; i += 2) {
        const uint8_t lo = encode_e2m1_rn(vals[i] * inv_sf);
        const uint8_t hi = encode_e2m1_rn(vals[i + 1] * inv_sf);
        qr[b * 8 + i / 2] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  }
  return 0;
}

bool loom_cpu_has_avx512_bf16(void) {
  return cpu_use_avx512_bf16();
}

int32_t loom_cpu_quantize_bf16_to_mxfp8(const uint16_t* x_bf16,
                                        int32_t m_tokens,
                                        int32_t k_dim,
                                        uint8_t* out_fp8,
                                        uint8_t* out_ue8m0) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!x_bf16 || !out_fp8 || !out_ue8m0 || m_tokens < 0 || k_dim <= 0 || (k_dim % 32) != 0) {
    return -1;
  }
  const int32_t k_blks = k_dim / 32;
  for (int32_t m = 0; m < m_tokens; ++m) {
    quantize_bf16_to_mxfp8_and_bf16(
        x_bf16 + static_cast<size_t>(m) * k_dim, k_dim, nullptr,
        out_ue8m0 + static_cast<size_t>(m) * k_blks,
        out_fp8 + static_cast<size_t>(m) * k_dim);
  }
  return 0;
}

int32_t loom_cpu_begin_mxfp4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuMxfp4RoutedExpertTask* tasks,
    uint32_t num_tasks) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!pool) return -1;
  if (num_tasks == 0) return 0;
  if (!tasks) return -1;
  for (uint32_t i = 0; i < num_tasks; ++i) {
    const auto& t = tasks[i];
    if (t.m_tokens < 0 || t.hidden_dim <= 0 || t.inter_dim <= 0 ||
        (t.hidden_dim % 32) != 0 || (t.inter_dim % 32) != 0) {
      return -2;
    }
    if (t.m_tokens > 0 && (!t.w1_fp4 || !t.w1_scale || !t.w3_fp4 || !t.w3_scale ||
                           !t.w2_fp4 || !t.w2_scale || !t.x_fp8 || !t.x_ue8m0 || !t.out_bf16)) {
      return -1;
    }
  }

  std::lock_guard<std::mutex> lk(pool->api_mu);
  if (pool->routed_async_in_flight) return -1;
  pool->wait_unlocked();

  try {
    pool->mxfp4_tasks_buf.assign(tasks, tasks + num_tasks);
    pool->mxfp4_x_offsets.resize(num_tasks);
    pool->mxfp4_mid_offsets.resize(num_tasks);
    pool->mxfp4_mid_sc_offsets.resize(num_tasks);

    /* Deduplicate identical (x_fp8, m_tokens, hidden_dim) slices across tasks so Stage 0 converts
     * each shared token row ONCE into a single L1/L2-hot BF16 buffer read by all worker cores! */
    uint8_t x_is_unique_stack[64];
    std::vector<uint8_t> x_is_unique_heap;
    uint8_t* x_is_unique = x_is_unique_stack;
    if (num_tasks > 64u) {
      x_is_unique_heap.resize(num_tasks);
      x_is_unique = x_is_unique_heap.data();
    }

    size_t total_x = 0, total_mid = 0, total_mid_sc = 0;
    bool uniform_dims = (num_tasks > 0);
    const int32_t first_inter = (num_tasks > 0) ? tasks[0].inter_dim : 0;
    const int32_t first_hidden = (num_tasks > 0) ? tasks[0].hidden_dim : 0;
    bool any_active_task = false;
    for (uint32_t i = 0; i < num_tasks; ++i) {
      const auto& t = tasks[i];
      pool->mxfp4_mid_offsets[i] = total_mid;
      pool->mxfp4_mid_sc_offsets[i] = total_mid_sc;
      if (t.m_tokens == 0) {
        pool->mxfp4_x_offsets[i] = total_x;
        x_is_unique[i] = 0u;
        uniform_dims = false;
        continue;
      }
      any_active_task = true;
      if (t.inter_dim != first_inter || t.hidden_dim != first_hidden) {
        uniform_dims = false;
      }
      bool found_dup = false;
      for (uint32_t j = 0; j < i; ++j) {
        if (x_is_unique[j] && tasks[j].x_fp8 == t.x_fp8 &&
            tasks[j].m_tokens == t.m_tokens && tasks[j].hidden_dim == t.hidden_dim) {
          pool->mxfp4_x_offsets[i] = pool->mxfp4_x_offsets[j];
          x_is_unique[i] = 0u;
          found_dup = true;
          break;
        }
      }
      const size_t mh = static_cast<size_t>(t.m_tokens) * static_cast<size_t>(t.hidden_dim);
      const size_t mi = static_cast<size_t>(t.m_tokens) * static_cast<size_t>(t.inter_dim);
      const size_t msc = static_cast<size_t>(t.m_tokens) * static_cast<size_t>(t.inter_dim / 32);
      if (!found_dup) {
        pool->mxfp4_x_offsets[i] = total_x;
        x_is_unique[i] = 1u;
        if (mh > std::numeric_limits<size_t>::max() - total_x) return -3;
        total_x += mh;
      }
      if (mi > std::numeric_limits<size_t>::max() - total_mid ||
          msc > std::numeric_limits<size_t>::max() - total_mid_sc) {
        return -3;
      }
      total_mid += mi;
      total_mid_sc += msc;
    }
    if (!any_active_task) return 0;

    if (pool->mxfp4_x_bf16.size() < total_x) pool->mxfp4_x_bf16.resize(total_x);
    if (pool->mxfp4_mid_bf16.size() < total_mid) pool->mxfp4_mid_bf16.resize(total_mid);
    if (pool->mxfp4_mid_ue8m0.size() < total_mid_sc) pool->mxfp4_mid_ue8m0.resize(total_mid_sc);

    pool->stage0_items.clear();
    /* Inline Stage 0 FP8->BF16 conversion on host for decode/verify batches (<=96K unique elems, <2 us!)
     * to eliminate 1 full 15-core cross-CCD barrier per layer (40 barriers/step!). */
    const bool inline_stage0 = (total_x <= 98304u);
    const int32_t s1_tile = (num_tasks <= 3u) ? 32 : 64;
    const int32_t s2_tile = (num_tasks <= 1u) ? 32 : ((num_tasks <= 2u) ? 64 : 128);
    pool->mxfp4_s1_tile = s1_tile;
    pool->mxfp4_s2_tile = s2_tile;
    for (uint32_t i = 0; i < num_tasks; ++i) {
      const auto& t = tasks[i];
      if (t.m_tokens == 0 || !x_is_unique[i]) continue;
      if (inline_stage0) {
        const size_t cnt = static_cast<size_t>(t.m_tokens) * t.hidden_dim;
        const uint8_t* src = t.x_fp8;
        uint16_t* dst = pool->mxfp4_x_bf16.data() + pool->mxfp4_x_offsets[i];
        convert_fp8_to_bf16(src, dst, cnt);
      } else {
        for (int32_t m = 0; m < t.m_tokens; ++m) {
          pool->stage0_items.push_back({i, m, m + 1});
        }
      }
    }
    if (uniform_dims) {
      pool->stage1_uniform = true;
      pool->stage1_uniform_dim = first_inter;
      pool->stage1_tiles_per_task = static_cast<uint32_t>((first_inter + s1_tile - 1) / s1_tile);
      pool->stage1_total_items = num_tasks * pool->stage1_tiles_per_task;

      pool->stage2_uniform = true;
      pool->stage2_uniform_dim = first_hidden;
      pool->stage2_tiles_per_task = static_cast<uint32_t>((first_hidden + s2_tile - 1) / s2_tile);
      pool->stage2_total_items = num_tasks * pool->stage2_tiles_per_task;
    } else {
      pool->stage1_uniform = false;
      pool->stage2_uniform = false;
      pool->stage1_items.clear();
      pool->stage2_items.clear();
      for (uint32_t i = 0; i < num_tasks; ++i) {
        const auto& t = tasks[i];
        if (t.m_tokens == 0) continue;
        for (int32_t r = 0; r < t.inter_dim; r += s1_tile) {
          pool->stage1_items.push_back({i, r, std::min(t.inter_dim, r + s1_tile)});
        }
        for (int32_t r = 0; r < t.hidden_dim; r += s2_tile) {
          pool->stage2_items.push_back({i, r, std::min(t.hidden_dim, r + s2_tile)});
        }
      }
    }
  } catch (...) {
    pool->mxfp4_tasks_buf.clear();
    pool->stage0_items.clear();
    pool->stage1_items.clear();
    pool->stage2_items.clear();
    pool->routed_async_in_flight = false;
    return -3;
  }
  for (int s = 0; s < 5; ++s) pool->stage_next[s].v.store(0, std::memory_order_relaxed);
  for (int s = 0; s < 4; ++s) pool->stage_arrived[s].v.store(0, std::memory_order_relaxed);

  pool->dispatch_unlocked(LoomCpuPool::OpKind::kMxfp4RoutedPipeline);
  pool->routed_async_in_flight = true;
  return 0;
}

int32_t loom_cpu_wait_mxfp4_routed_moe_experts(LoomCpuPoolHandle pool) {
  return loom_cpu_wait_routed_moe_experts(pool);
}

int32_t loom_cpu_run_mxfp4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuMxfp4RoutedExpertTask* tasks,
    uint32_t num_tasks) {
  const int32_t rc = loom_cpu_begin_mxfp4_routed_moe_experts(pool, tasks, num_tasks);
  if (rc != 0) return rc;
  return loom_cpu_wait_mxfp4_routed_moe_experts(pool);
}

int32_t loom_cpu_begin_int4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuInt4RoutedExpertTask* tasks,
    uint32_t num_tasks,
    const LoomCpuRoutedReduceDesc* reduce_opt) {
  std::call_once(g_lut_once, init_ue4m3_lut);
  if (!pool || (!tasks && num_tasks > 0)) return -1;

  for (uint32_t i = 0; i < num_tasks; ++i) {
    const auto& it = tasks[i];
    if (!it.gate_w || !it.gate_s || !it.up_w || !it.up_s || !it.down_w || !it.down_s ||
        !it.x_bf16 || !it.out_fp32) {
      return -1;
    }
    if (it.m_tokens < 0 || it.hidden_dim <= 0 || it.inter_dim <= 0 ||
        (it.hidden_dim % 128) != 0 || (it.inter_dim % 128) != 0) {
      return -2;
    }
  }
  if (reduce_opt) {
    const int32_t vrc = validate_reduce_desc(reduce_opt);
    if (vrc != 0) return vrc;
  }

  std::lock_guard<std::mutex> lk(pool->api_mu);
  if (pool->routed_async_in_flight) return -1;
  pool->wait_unlocked();

  const bool want_reduce = (reduce_opt != nullptr && reduce_opt->num_tokens > 0);
  if (num_tasks == 0 && !want_reduce) {
    return 0;
  }

  try {
    if (num_tasks > 0) {
      pool->int4_tasks_buf.assign(tasks, tasks + num_tasks);
    } else {
      pool->int4_tasks_buf.clear();
    }

    pool->routed_x_offsets.resize(num_tasks);
    pool->int4_x_sc_offsets.resize(num_tasks);
    pool->routed_mid_offsets.resize(num_tasks);
    pool->int4_mid_sc_offsets.resize(num_tasks);
    pool->routed_down_offsets.resize(num_tasks);

    size_t total_x_q = 0;
    size_t total_x_sc = 0;
    size_t total_mid = 0;
    size_t total_mid_sc = 0;
    size_t total_down = 0;
    bool any_active_task = false;
    bool any_w4a8 = false;
    bool any_accum = false;
    bool accum_same_hidden = true;
    int32_t first_accum_hidden = 0;
    int32_t max_accum_hidden = 0;

    bool uniform_dims = (num_tasks > 0);
    const int32_t first_inter = (num_tasks > 0) ? tasks[0].inter_dim : 0;
    const int32_t first_hidden = (num_tasks > 0) ? tasks[0].hidden_dim : 0;

    struct UniqueXKey {
      const uint16_t* x_bf16;
      int32_t m_tokens;
      int32_t hidden_dim;
      size_t x_off;
      size_t sc_off;
      uint32_t src_task;
    };
    std::vector<UniqueXKey> unique_x;
    unique_x.reserve(std::min<size_t>(num_tasks, 64u));

    for (uint32_t i = 0; i < num_tasks; ++i) {
      const auto& it = tasks[i];
      pool->routed_x_offsets[i] = total_x_q;
      pool->int4_x_sc_offsets[i] = total_x_sc;
      pool->routed_mid_offsets[i] = total_mid;
      pool->int4_mid_sc_offsets[i] = total_mid_sc;
      pool->routed_down_offsets[i] = total_down;
      if (it.m_tokens == 0) {
        uniform_dims = false;
        continue;
      }
      any_active_task = true;
      if (it.inter_dim != first_inter || it.hidden_dim != first_hidden) {
        uniform_dims = false;
      }
      const size_t mh = static_cast<size_t>(it.m_tokens) * static_cast<size_t>(it.hidden_dim);
      const size_t mi = static_cast<size_t>(it.m_tokens) * static_cast<size_t>(it.inter_dim);
      if (it.emulate_w4a8) {
        any_w4a8 = true;
        bool reused = false;
        const size_t scan_n = std::min<size_t>(unique_x.size(), 64u);
        for (size_t u = 0; u < scan_n; ++u) {
          const auto& ux = unique_x[u];
          if (ux.x_bf16 == it.x_bf16 && ux.m_tokens == it.m_tokens && ux.hidden_dim == it.hidden_dim) {
            pool->routed_x_offsets[i] = ux.x_off;
            pool->int4_x_sc_offsets[i] = ux.sc_off;
            reused = true;
            break;
          }
        }
        if (!reused) {
          if (mh > std::numeric_limits<size_t>::max() - total_x_q) return -3;
          unique_x.push_back({it.x_bf16, it.m_tokens, it.hidden_dim, total_x_q, total_x_sc, i});
          total_x_q += mh;
          total_x_sc += static_cast<size_t>(it.m_tokens);
        }
        total_mid_sc += static_cast<size_t>(it.m_tokens);
      }
      if (mi > std::numeric_limits<size_t>::max() - total_mid) return -3;
      total_mid += mi;
      if (it.accumulate_out) {
        if (mh > std::numeric_limits<size_t>::max() - total_down) return -3;
        total_down += mh;
        if (!any_accum) {
          first_accum_hidden = it.hidden_dim;
          any_accum = true;
        } else if (it.hidden_dim != first_accum_hidden) {
          accum_same_hidden = false;
        }
        if (it.hidden_dim > max_accum_hidden) max_accum_hidden = it.hidden_dim;
      }
    }

    if (total_x_q > 0 && pool->routed_x_q.size() < total_x_q) pool->routed_x_q.resize(total_x_q);
    if (total_x_sc > 0 && pool->int4_x_scales.size() < total_x_sc) pool->int4_x_scales.resize(total_x_sc);
    if (total_mid > 0 && pool->routed_mid_bf16.size() < total_mid) pool->routed_mid_bf16.resize(total_mid);
    if (total_mid_sc > 0 && pool->int4_mid_scales.size() < total_mid_sc) pool->int4_mid_scales.resize(total_mid_sc);
    if (total_down > 0 && pool->routed_down_tmp.size() < total_down) pool->routed_down_tmp.resize(total_down);

    pool->stage0_items.clear();
    if (total_x_q > 0) {
      const bool inline_stage0 = (total_x_q <= 65536u);
      if (inline_stage0) {
        for (const auto& ux : unique_x) {
          quantize_per_token_fp8_bf16(
              ux.x_bf16, ux.m_tokens, ux.hidden_dim,
              pool->routed_x_q.data() + ux.x_off,
              pool->int4_x_scales.data() + ux.sc_off);
        }
      } else {
        for (const auto& ux : unique_x) {
          for (int32_t m = 0; m < ux.m_tokens; ++m) {
            pool->stage0_items.push_back({ux.src_task, m, m + 1});
          }
        }
      }
    }
    pool->pipe_has_stage0 = !pool->stage0_items.empty();

    pool->stage1b_items.clear();
    if (any_w4a8) {
      for (uint32_t i = 0; i < num_tasks; ++i) {
        const auto& it = tasks[i];
        if (!it.emulate_w4a8 || it.m_tokens == 0) continue;
        for (int32_t m = 0; m < it.m_tokens; ++m) {
          pool->stage1b_items.push_back({i, m, m + 1});
        }
      }
    }
    pool->pipe_has_stage1b = !pool->stage1b_items.empty();

    pool->pipe_has_stage1 = any_active_task;
    pool->pipe_has_stage2 = any_active_task;
    if (any_active_task) {
      // Aim for at least three tiles per worker even for a single 1536-row
      // expert. Keep a cache line of BF16 output per tile and cap the tail
      // for mixed m_e batches. Both projections use the same work queue size.
      int32_t rt_tile = (num_tasks >= 12u) ? 256 : ((num_tasks >= 6u) ? 128 : kRowTile);
      if (any_w4a8 && uniform_dims) {
        const uint64_t rows = static_cast<uint64_t>(num_tasks) * std::min(first_inter, first_hidden);
        while (rt_tile > 32 && rows < 3ULL * pool->num_threads * rt_tile) rt_tile /= 2;
      }
      pool->pipe_row_tile = rt_tile;
      if (uniform_dims) {
        pool->stage1_uniform = true;
        pool->stage1_uniform_dim = first_inter;
        pool->stage1_tiles_per_task = static_cast<uint32_t>((first_inter + rt_tile - 1) / rt_tile);
        pool->stage1_total_items = num_tasks * pool->stage1_tiles_per_task;

        pool->stage2_uniform = true;
        pool->stage2_uniform_dim = first_hidden;
        pool->stage2_tiles_per_task = static_cast<uint32_t>((first_hidden + rt_tile - 1) / rt_tile);
        pool->stage2_total_items = num_tasks * pool->stage2_tiles_per_task;
      } else {
        pool->stage1_uniform = false;
        pool->stage2_uniform = false;
        pool->stage1_items.clear();
        pool->stage2_items.clear();
        for (uint32_t i = 0; i < num_tasks; ++i) {
          if (tasks[i].m_tokens == 0) continue;
          for (int32_t r = 0; r < tasks[i].inter_dim; r += rt_tile) {
            pool->stage1_items.push_back({i, r, std::min(tasks[i].inter_dim, r + rt_tile)});
          }
          for (int32_t r = 0; r < tasks[i].hidden_dim; r += rt_tile) {
            pool->stage2_items.push_back({i, r, std::min(tasks[i].hidden_dim, r + rt_tile)});
          }
        }
      }
    }

    pool->pipe_has_accum = any_accum;
    if (any_accum) {
      pool->pipe_accum_max_hidden = max_accum_hidden;
      if (accum_same_hidden) {
        pool->pipe_accum_col_tile = kRowTile;
        pool->pipe_accum_stripes = static_cast<uint32_t>((max_accum_hidden + kRowTile - 1) / kRowTile);
      } else {
        pool->pipe_accum_col_tile = max_accum_hidden;
        pool->pipe_accum_stripes = 1u;
      }
    }

    pool->pipe_has_reduce = want_reduce;
    if (want_reduce) {
      pool->routed_reduce_desc = *reduce_opt;
      pool->pipe_reduce_stripes =
          static_cast<uint32_t>((reduce_opt->hidden_dim + kReduceColTile - 1) / kReduceColTile);
    }

    if (!pool->pipe_has_stage0 && !pool->pipe_has_stage1 && !pool->pipe_has_stage1b &&
        !pool->pipe_has_stage2 && !pool->pipe_has_accum && !pool->pipe_has_reduce) {
      return 0;
    }
  } catch (...) {
    pool->int4_tasks_buf.clear();
    pool->stage0_items.clear();
    pool->stage1_items.clear();
    pool->stage1b_items.clear();
    pool->stage2_items.clear();
    pool->routed_async_in_flight = false;
    return -3;
  }

  for (int s = 0; s < 6; ++s) pool->stage_next[s].v.store(0, std::memory_order_relaxed);
  for (int s = 0; s < 5; ++s) pool->stage_arrived[s].v.store(0, std::memory_order_relaxed);

  pool->dispatch_unlocked(LoomCpuPool::OpKind::kInt4RoutedPipeline);
  pool->routed_async_in_flight = true;
  return 0;
}

int32_t loom_cpu_wait_int4_routed_moe_experts(LoomCpuPoolHandle pool) {
  return loom_cpu_wait_routed_moe_experts(pool);
}

int32_t loom_cpu_run_int4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuInt4RoutedExpertTask* tasks,
    uint32_t num_tasks) {
  const int32_t rc = loom_cpu_begin_int4_routed_moe_experts(pool, tasks, num_tasks, nullptr);
  if (rc != 0) return rc;
  return loom_cpu_wait_int4_routed_moe_experts(pool);
}

}  // extern "C"
