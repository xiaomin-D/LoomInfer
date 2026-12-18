/*
 * Exhaustive numerical & 0-ULP invariance verification for DeepSeek-V4.1-Flash kernels:
 *   - SM120 CUDA MXFP8 32x32 GEMM, grouped wo_a, MXFP4 Routed MoE, mHC Sinkhorn,
 *     complex tail RoPE (+ inverse), SqrtSoftplus Gate, Engram, CSA2 Compressor/Indexer/SparseAttn,
 *     and DSpark Markov Head.
 *   - Zen 5 AVX-512 (and portable scalar) CPU MXFP4 Routed MoE exact parity with GPU SM120.
 */
#include "loom_cpu_ops.h"
#include "loom_device_ops.h"
#include "loom_ext_dsv41.h"
#include "runtime/gpu_types.hpp"
#include "engram/engram_token_map.hpp"
#include "execution/moe_executor.hpp"
#include "memory/cache_paths.hpp"
#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {

/* Bounded, thread-local allocation fault injector for testing std::bad_alloc resilience
 * across extern "C" CPU pool boundaries (never affects worker threads or OS overcommit!). */
thread_local int g_oom_fail_countdown = 0;
thread_local int g_oom_injected_hits = 0;

struct ScopedThreadLocalOomFail {
  explicit ScopedThreadLocalOomFail(int countdown_1based) noexcept {
    g_oom_injected_hits = 0;
    g_oom_fail_countdown = countdown_1based;
  }
  ~ScopedThreadLocalOomFail() noexcept { g_oom_fail_countdown = 0; }
};

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_oom_fail_countdown > 0) {
    if (--g_oom_fail_countdown == 0) {
      ++g_oom_injected_hits;
      throw std::bad_alloc();
    }
  }
  void* p = std::malloc(sz == 0 ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                         \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                      \
      ++g_failures;                                                                               \
    }                                                                                             \
  } while (0)

inline uint16_t f32_to_bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float ue8m0_to_f32(uint8_t e) {
  if (e == 0 || e == 255) return 0.0f;
  uint32_t bits = static_cast<uint32_t>(e) << 23;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float fp8_e4m3_to_f32(uint8_t u) {
  if (u == 0x7F || u == 0xFF) return 0.0f;
  const uint32_t sgn = (u >> 7) & 1u;
  const uint32_t e = (u >> 3) & 0x0Fu;
  const uint32_t m = u & 0x07u;
  const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                             : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return sgn ? -mag : mag;
}

constexpr float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float clamped_swiglu_ref(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = std::min(g, limit);
    u = std::max(-limit, std::min(limit, u));
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

/* ============================================================================
 * Test 1: Portable CPU MXFP4 Routed MoE + MXFP8 Quant (runs on Mac AND Linux!)
 * ============================================================================ */
void test_cpu_mxfp4_moe() {
  std::printf("[Test 1] CPU MXFP4 quant + Zen5 AVX-512 Routed MoE (weights-before-w2)\n");
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> sc_dist(122, 130);

  const int32_t M = 3, H = 256, I = 128;
  std::vector<uint16_t> x_bf16(M * H);
  for (auto& v : x_bf16) v = f32_to_bf16(dist(rng));

  std::vector<uint8_t> x_fp8(M * H), x_sc(M * (H / 32));
  EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(x_bf16.data(), M, H, x_fp8.data(), x_sc.data()) == 0);

  /* Verify quantized values reconstruct closely to x_bf16 */
  float max_q_err = 0.0f;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < H; ++k) {
      float orig = bf16_to_f32(x_bf16[m * H + k]);
      float rec = fp8_e4m3_to_f32(x_fp8[m * H + k]) * ue8m0_to_f32(x_sc[m * (H / 32) + (k / 32)]);
      max_q_err = std::max(max_q_err, std::fabs(orig - rec));
    }
  }
  EXPECT_TRUE(max_q_err < 0.25f);

  std::vector<uint8_t> w1(I * (H / 2)), s1(I * (H / 32));
  std::vector<uint8_t> w3(I * (H / 2)), s3(I * (H / 32));
  std::vector<uint8_t> w2(H * (I / 2)), s2(H * (I / 32));
  for (auto& b : w1) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& b : w3) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& b : w2) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& b : s1) b = static_cast<uint8_t>(sc_dist(rng));
  for (auto& b : s3) b = static_cast<uint8_t>(sc_dist(rng));
  for (auto& b : s2) b = static_cast<uint8_t>(sc_dist(rng));

  std::vector<float> rw = {0.37f, 0.85f, 0.28f};
  std::vector<uint16_t> out_bf16(M * H, 0);

  LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
  EXPECT_TRUE(pool != nullptr);
  LoomCpuMxfp4RoutedExpertTask task{};
  task.w1_fp4 = w1.data(); task.w1_scale = s1.data();
  task.w3_fp4 = w3.data(); task.w3_scale = s3.data();
  task.w2_fp4 = w2.data(); task.w2_scale = s2.data();
  task.x_fp8 = x_fp8.data(); task.x_ue8m0 = x_sc.data();
  task.routing_weights = rw.data();
  task.out_bf16 = out_bf16.data();
  task.m_tokens = M; task.hidden_dim = H; task.inter_dim = I;
  task.swiglu_limit = 10.0f;
  EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &task, 1) == 0);
  loom_cpu_pool_destroy(pool);

  /* Reference scalar computation */
  auto ref_mxfp4 = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& ws,
                       const std::vector<uint8_t>& af, const std::vector<uint8_t>& as,
                       int m_tok, int N, int K) {
    std::vector<uint16_t> y(m_tok * N);
    for (int m = 0; m < m_tok; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int bk = 0; bk < K / 32; ++bk) {
          float bsum = 0.0f;
          for (int j = 0; j < 16; ++j) {
            uint8_t byte = w[n * (K / 2) + bk * 16 + j];
            bsum += kE2M1[byte & 0x0Fu] * fp8_e4m3_to_f32(af[m * K + bk * 32 + 2 * j]);
            bsum += kE2M1[(byte >> 4) & 0x0Fu] * fp8_e4m3_to_f32(af[m * K + bk * 32 + 2 * j + 1]);
          }
          acc += bsum * ue8m0_to_f32(ws[n * (K / 32) + bk]) * ue8m0_to_f32(as[m * (K / 32) + bk]);
        }
        y[m * N + n] = f32_to_bf16(acc);
      }
    }
    return y;
  };
  auto g_ref = ref_mxfp4(w1, s1, x_fp8, x_sc, M, I, H);
  auto u_ref = ref_mxfp4(w3, s3, x_fp8, x_sc, M, I, H);
  std::vector<uint16_t> mid_bf16(M * I);
  for (int m = 0; m < M; ++m) {
    for (int i = 0; i < I; ++i) {
      mid_bf16[m * I + i] = f32_to_bf16(
          clamped_swiglu_ref(bf16_to_f32(g_ref[m * I + i]), bf16_to_f32(u_ref[m * I + i]), 10.0f) * rw[m]);
    }
  }
  std::vector<uint8_t> mid_fp8(M * I), mid_sc(M * (I / 32));
  EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(mid_bf16.data(), M, I, mid_fp8.data(), mid_sc.data()) == 0);
  auto y_ref = ref_mxfp4(w2, s2, mid_fp8, mid_sc, M, H, I);

  float max_rel = 0.0f;
  for (size_t i = 0; i < y_ref.size(); ++i) {
    float a = bf16_to_f32(out_bf16[i]);
    float b = bf16_to_f32(y_ref[i]);
    float denom = std::max(1.0f, std::fabs(b));
    max_rel = std::max(max_rel, std::fabs(a - b) / denom);
  }
  std::printf("  CPU MXFP4 MoE max_rel_err=%.6g (avx512_bf16=%d)\n",
              max_rel, loom_cpu_has_avx512_bf16() ? 1 : 0);
  EXPECT_TRUE(max_rel < 2e-2f);

  /* Regression test: mixed m_tokens across tasks in multi-thread pool (ensures g_buf & u_buf resize independently). */
  const int32_t m_list[6] = {1, 3, 1, 2, 1, 3};
  std::vector<uint16_t> out_mixed(11 * H, 0);
  std::vector<LoomCpuMxfp4RoutedExpertTask> mtasks(6);
  size_t off = 0;
  for (int ti = 0; ti < 6; ++ti) {
    mtasks[ti] = {w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                  x_fp8.data(), x_sc.data(), rw.data(), out_mixed.data() + off * H,
                  m_list[ti], H, I, 10.0f};
    off += static_cast<size_t>(m_list[ti]);
  }
  LoomCpuPoolHandle pool8 = loom_cpu_pool_create(nullptr, 8, 500);
  EXPECT_TRUE(pool8 != nullptr);
  std::vector<uint16_t> ref_mixed;
  for (int it = 0; it < 20; ++it) {
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, mtasks.data(), 6) == 0);
    if (it == 0) {
      ref_mixed = out_mixed;
    } else {
      EXPECT_TRUE(out_mixed == ref_mixed);
    }
  }
  /* Verify MC=4 (gate+up 2-row unroll) & MC=6,8 (down 2-row unroll) exact 0-ULP vs M=1 single-token runs! */
  for (int32_t mc : {4, 6, 8}) {
    std::vector<uint16_t> x_mc(static_cast<size_t>(mc) * H);
    for (auto& v : x_mc) v = f32_to_bf16(dist(rng));
    std::vector<uint8_t> xf_mc(static_cast<size_t>(mc) * H), xs_mc(static_cast<size_t>(mc) * (H / 32));
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(x_mc.data(), mc, H, xf_mc.data(), xs_mc.data()) == 0);
    std::vector<float> rw_mc(static_cast<size_t>(mc));
    for (int32_t m = 0; m < mc; ++m) rw_mc[m] = 0.25f + 0.1f * static_cast<float>(m);
    std::vector<uint16_t> out_mc(static_cast<size_t>(mc) * H, 0);
    LoomCpuMxfp4RoutedExpertTask t_mc{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                      xf_mc.data(), xs_mc.data(), rw_mc.data(), out_mc.data(), mc, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &t_mc, 1) == 0);
    for (int32_t m = 0; m < mc; ++m) {
      std::vector<uint16_t> out_1(H, 0);
      LoomCpuMxfp4RoutedExpertTask t_1{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       xf_mc.data() + static_cast<size_t>(m) * H,
                                       xs_mc.data() + static_cast<size_t>(m) * (H / 32),
                                       &rw_mc[m], out_1.data(), 1, H, I, 10.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &t_1, 1) == 0);
      for (int32_t d = 0; d < H; ++d) {
        EXPECT_TRUE(out_mc[static_cast<size_t>(m) * H + d] == out_1[d]);
      }
    }
  }
  /* Exact FP64 reference matching Zen 5 AVX-512 & SM120 Strict-TC 0-ULP semantics. */
  auto ref_mxfp4_moe_f64_exact = [&](const uint8_t* rw1, const uint8_t* rs1,
                                     const uint8_t* rw3, const uint8_t* rs3,
                                     const uint8_t* rw2, const uint8_t* rs2,
                                     const uint8_t* af, const uint8_t* as,
                                     const float* rwt, int32_t m_tok, int32_t hid, int32_t inter,
                                     float limit) -> std::vector<uint16_t> {
    auto dot_f64 = [&](const uint8_t* w, const uint8_t* ws, const uint8_t* a, const uint8_t* asc,
                       int32_t m_i, int32_t n_i, int32_t k_dim) -> float {
      const int32_t kb = k_dim / 32;
      double acc = 0.0;
      for (int32_t bk = 0; bk < kb; ++bk) {
        double bsum = 0.0;
        const uint8_t* wb = w + static_cast<size_t>(n_i) * (k_dim / 2) + bk * 16;
        const uint8_t* ab = a + static_cast<size_t>(m_i) * k_dim + bk * 32;
        for (int32_t j = 0; j < 16; ++j) {
          const uint8_t byte = wb[j];
          bsum += static_cast<double>(kE2M1[byte & 0x0Fu]) * static_cast<double>(fp8_e4m3_to_f32(ab[2 * j]));
          bsum += static_cast<double>(kE2M1[(byte >> 4) & 0x0Fu]) * static_cast<double>(fp8_e4m3_to_f32(ab[2 * j + 1]));
        }
        const double sc = static_cast<double>(ue8m0_to_f32(ws[static_cast<size_t>(n_i) * kb + bk])) *
                          static_cast<double>(ue8m0_to_f32(asc[static_cast<size_t>(m_i) * kb + bk]));
        acc += bsum * sc;
      }
      return static_cast<float>(acc);
    };
    std::vector<uint16_t> mid_b16(static_cast<size_t>(m_tok) * inter);
    for (int32_t m = 0; m < m_tok; ++m) {
      const float rwm = rwt ? rwt[m] : 1.0f;
      for (int32_t n = 0; n < inter; ++n) {
        float gb = bf16_to_f32(f32_to_bf16(dot_f64(rw1, rs1, af, as, m, n, hid)));
        float ub = bf16_to_f32(f32_to_bf16(dot_f64(rw3, rs3, af, as, m, n, hid)));
        if (limit > 0.0f) {
          if (gb > limit) gb = limit;
          if (ub > limit) ub = limit;
          if (ub < -limit) ub = -limit;
        }
        const double gd = static_cast<double>(gb);
        const double ud = static_cast<double>(ub);
        const float sw = static_cast<float>((gd / (1.0 + std::exp(-gd))) * ud);
        mid_b16[static_cast<size_t>(m) * inter + n] = f32_to_bf16(sw * rwm);
      }
    }
    std::vector<uint8_t> mf(static_cast<size_t>(m_tok) * inter), ms(static_cast<size_t>(m_tok) * (inter / 32));
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(mid_b16.data(), m_tok, inter, mf.data(), ms.data()) == 0);
    std::vector<uint16_t> out(static_cast<size_t>(m_tok) * hid);
    for (int32_t m = 0; m < m_tok; ++m) {
      for (int32_t n = 0; n < hid; ++n) {
        out[static_cast<size_t>(m) * hid + n] = f32_to_bf16(dot_f64(rw2, rs2, mf.data(), ms.data(), m, n, inter));
      }
    }
    return out;
  };

  /* All 256 FP8 byte patterns (incl. 0x7F/0xFF NaN -> +0.0 & 0x80 -> -0.0) + wide SwiGLU regimes (limit=7 & 0) + ptr dedup! */
  {
    std::vector<uint8_t> x_all256(static_cast<size_t>(4) * 256);
    for (int r = 0; r < 4; ++r) {
      for (int i = 0; i < 256; ++i) x_all256[static_cast<size_t>(r) * 256 + i] = static_cast<uint8_t>((i + r * 67) & 0xFF);
    }
    /* Mix scale magnitudes across small, normal, and huge (triggers exp(-gd) normal, overflow, underflow!). */
    std::vector<uint8_t> x_all256_sc(static_cast<size_t>(4) * 8);
    const uint8_t sc_pat[8] = {115u, 122u, 127u, 130u, 133u, 136u, 120u, 129u};
    for (size_t i = 0; i < x_all256_sc.size(); ++i) x_all256_sc[i] = sc_pat[i & 7u];
    const float rw4[4] = {0.41f, 0.73f, 1.0f, 0.19f};
    for (float lim : {7.0f, 0.0f}) {
      std::vector<uint16_t> out_shared_0(4 * H, 0), out_shared_1(4 * H, 0), out_copy(4 * H, 0);
      std::vector<uint8_t> x_copy = x_all256;
      LoomCpuMxfp4RoutedExpertTask tasks_dedup[3] = {
          {w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
           x_all256.data(), x_all256_sc.data(), rw4, out_shared_0.data(), 4, H, I, lim},
          {w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
           x_all256.data(), x_all256_sc.data(), rw4, out_shared_1.data(), 4, H, I, lim},
          {w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
           x_copy.data(), x_all256_sc.data(), rw4, out_copy.data(), 4, H, I, lim},
      };
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, tasks_dedup, 3) == 0);
      auto ref_exact = ref_mxfp4_moe_f64_exact(w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                               x_all256.data(), x_all256_sc.data(), rw4, 4, H, I, lim);
      int diff_ref = 0, diff_dedup = 0;
      for (size_t i = 0; i < ref_exact.size(); ++i) {
        if (out_shared_0[i] != ref_exact[i]) ++diff_ref;
        if (out_shared_0[i] != out_shared_1[i] || out_shared_0[i] != out_copy[i]) ++diff_dedup;
      }
      std::printf("  CPU MXFP4 256-FP8-LUT + AVX-512 SwiGLU + x_fp8 dedup (limit=%.1f): diff_ref=%d diff_dedup=%d\n",
                  lim, diff_ref, diff_dedup);
      EXPECT_TRUE(diff_ref == 0);
      EXPECT_TRUE(diff_dedup == 0);
    }

    /* Direct CPU backend (AVX-512 or scalar) vs scalar FP64 reference parity on lanefold, same, narrow,
     * intra (6/7/16), and boundary UE8M0 scales {0, 1, 254, 255} using real loom_cpu_quantize_bf16_to_mxfp8 across M={1,4,8}! */
    {
      const int fail_before = g_failures;
      constexpr int32_t HC = 256, IC = 32, BC = HC / 32;
      auto run_cpu_parity_case = [&](const char* cname, const std::vector<uint16_t>& in_bf16,
                                     const std::vector<uint8_t>& cw1, const std::vector<uint8_t>& cs1,
                                     const std::vector<uint8_t>& cw3, const std::vector<uint8_t>& cs3,
                                     const std::vector<uint8_t>& cw2, const std::vector<uint8_t>& cs2,
                                     uint16_t expected_slot0) {
        std::vector<uint8_t> xf1(HC), xs1(BC);
        EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(in_bf16.data(), 1, HC, xf1.data(), xs1.data()) == 0);
        auto ref1 = ref_mxfp4_moe_f64_exact(cw1.data(), cs1.data(), cw3.data(), cs3.data(), cw2.data(), cs2.data(),
                                            xf1.data(), xs1.data(), nullptr, 1, HC, IC, 10.0f);
        if (ref1[0] != expected_slot0) {
          std::fprintf(stderr, "  CPU ref mismatch [%s]: expected=0x%04x actual_ref=0x%04x\n",
                       cname, expected_slot0, ref1[0]);
        }
        EXPECT_TRUE(ref1[0] == expected_slot0);
        for (int32_t m_chk : {1, 4, 8}) {
          std::vector<uint8_t> xfm(static_cast<size_t>(m_chk) * HC), xsm(static_cast<size_t>(m_chk) * BC);
          for (int32_t t = 0; t < m_chk; ++t) {
            std::copy(xf1.begin(), xf1.end(), xfm.begin() + static_cast<size_t>(t) * HC);
            std::copy(xs1.begin(), xs1.end(), xsm.begin() + static_cast<size_t>(t) * BC);
          }
          std::vector<float> rw_m(static_cast<size_t>(m_chk), 1.0f);
          std::vector<uint16_t> out_m(static_cast<size_t>(m_chk) * HC, 0xFFFFu);
          LoomCpuMxfp4RoutedExpertTask ct{cw1.data(), cs1.data(), cw3.data(), cs3.data(), cw2.data(), cs2.data(),
                                          xfm.data(), xsm.data(), rw_m.data(), out_m.data(), m_chk, HC, IC, 10.0f};
          EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &ct, 1) == 0);
          int diffs = 0;
          for (int32_t t = 0; t < m_chk; ++t) {
            for (int32_t d = 0; d < HC; ++d) {
              if (out_m[static_cast<size_t>(t) * HC + static_cast<size_t>(d)] != ref1[static_cast<size_t>(d)]) ++diffs;
            }
          }
          if (diffs != 0 || out_m[0] != expected_slot0) {
            std::fprintf(stderr,
                         "  CPU parity mismatch [%s M=%d]: diffs=%d expected_slot0=0x%04x actual_slot0=0x%04x\n",
                         cname, m_chk, diffs, expected_slot0, out_m[0]);
          }
          EXPECT_TRUE(diffs == 0);
          EXPECT_TRUE(out_m[0] == expected_slot0);
        }
      };

      /* lanefold (0x0000), same (0x0000), narrow (0x3400) */
      struct FoldCase { const char* name; int32_t elem_off; int32_t w_exp; uint16_t expect; };
      const FoldCase fcases[3] = {
          {"lanefold", 2, -17, 0x0000u},
          {"same",     0, -17, 0x0000u},
          {"narrow",   2, -14, 0x3400u},
      };
      for (const auto& fc : fcases) {
        std::vector<uint16_t> in_bf16(HC, 0);
        std::vector<uint8_t> cw1(IC * (HC / 2), 0), cs1(IC * BC, 127);
        std::vector<uint8_t> cw3(IC * (HC / 2), 0), cs3(IC * BC, 127);
        std::vector<uint8_t> cw2(HC * (IC / 2), 0), cs2(HC * (IC / 32), 127);
        in_bf16[0 * 32] = f32_to_bf16(std::ldexp(256.0f, 11)); cw1[0 * 16] = 2u;  cs1[0] = 127 + 11; /* +2^30 */
        in_bf16[3 * 32] = f32_to_bf16(std::ldexp(256.0f, 11)); cw1[3 * 16] = 10u; cs1[3] = 127 + 11; /* -2^30 */
        in_bf16[1 * 32 + fc.elem_off] = f32_to_bf16(std::ldexp(1.0f, -8));
        cw1[1 * 16 + (fc.elem_off / 2)] = static_cast<uint8_t>(2u << (4 * (fc.elem_off & 1)));
        cs1[1] = static_cast<uint8_t>(127 + fc.w_exp);
        in_bf16[2 * 32] = f32_to_bf16(1.0f); cw3[2 * 16] = 2u; cw2[0] = 2u;
        run_cpu_parity_case(fc.name, in_bf16, cw1, cs1, cw3, cs3, cw2, cs2, fc.expect);
      }

      /* intra count = 6, 7, 16 (0x3a00) */
      for (int count : {6, 7, 16}) {
        std::vector<uint16_t> in_bf16(HC, 0);
        std::vector<uint8_t> cw1(IC * (HC / 2), 0), cs1(IC * BC, 127);
        std::vector<uint8_t> cw3(IC * (HC / 2), 0), cs3(IC * BC, 127);
        std::vector<uint8_t> cw2(HC * (IC / 2), 0), cs2(HC * (IC / 32), 127);
        for (int i = 0; i < count; ++i) {
          in_bf16[static_cast<size_t>(i)] = f32_to_bf16(448.0f);
          in_bf16[static_cast<size_t>(32 + i)] = f32_to_bf16(448.0f);
          cw1[static_cast<size_t>(i / 2)] |= static_cast<uint8_t>(7u << (4 * (i & 1)));
          cw1[static_cast<size_t>(16 + i / 2)] |= static_cast<uint8_t>(15u << (4 * (i & 1)));
        }
        in_bf16[30] = f32_to_bf16(std::ldexp(1.0f, -9)); cw1[15] = 1u;
        in_bf16[64] = f32_to_bf16(1.0f); cw3[32] = 2u; cw2[0] = 2u;
        char iname[32];
        std::snprintf(iname, sizeof(iname), "intra_%d", count);
        run_cpu_parity_case(iname, in_bf16, cw1, cs1, cw3, cs3, cw2, cs2, 0x3A00u);
      }

      /* Boundary UE8M0 scales {0, 1, 254, 255} CPU backend vs scalar reference parity */
      {
        std::vector<uint8_t> bw1(IC * (HC / 2), 0x22u), bw3(IC * (HC / 2), 0x22u), bw2(HC * (IC / 2), 0x22u);
        std::vector<uint8_t> bs1(IC * BC, 127u), bs3(IC * BC, 127u), bs2(HC * (IC / 32), 127u);
        const uint8_t bscales[8] = {0u, 1u, 127u, 254u, 255u, 1u, 127u, 0u};
        for (int32_t r = 0; r < IC; ++r) {
          for (int32_t b = 0; b < BC; ++b) {
            bs1[static_cast<size_t>(r) * BC + b] = bscales[(r + b) & 7];
            bs3[static_cast<size_t>(r) * BC + b] = bscales[(r + b + 2) & 7];
          }
        }
        std::vector<uint8_t> bxf(HC, 0x38u), bxs(BC, 127u);
        bxs[0] = 0u; bxs[1] = 1u; bxs[3] = 1u; bxs[4] = 255u; /* 254*1 -> normal, 0/255 -> 0.0 */
        const float rw1 = 1.0f;
        std::vector<uint16_t> bout(HC, 0xFFFFu);
        LoomCpuMxfp4RoutedExpertTask bt{bw1.data(), bs1.data(), bw3.data(), bs3.data(), bw2.data(), bs2.data(),
                                        bxf.data(), bxs.data(), &rw1, bout.data(), 1, HC, IC, 10.0f};
        EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &bt, 1) == 0);
        auto bref = ref_mxfp4_moe_f64_exact(bw1.data(), bs1.data(), bw3.data(), bs3.data(), bw2.data(), bs2.data(),
                                            bxf.data(), bxs.data(), &rw1, 1, HC, IC, 10.0f);
        EXPECT_TRUE(bout == bref);
      }
      /* Exhaustive 65,536-BF16 MXFP8 quantizer parity (catches AVX-512 NaN amax poisoning, NaN->0x7E clamp,
       * and -0.0 sign preservation 0x80 across AVX-512, scalar CPU, and CUDA GPU) + k_blocks=257 (>256) M=9! */
      {
        auto ref_quant_b32 = [](const uint16_t* src, uint8_t* out_fp8, uint8_t* out_sc) {
          float vals[32];
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            vals[i] = bf16_to_f32(src[i]);
            const float a = std::fabs(vals[i]);
            if (a > amax) amax = a;
          }
          const float v = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
          uint32_t vb;
          std::memcpy(&vb, &v, 4);
          uint32_t e = ((vb >> 23) & 0xFFu) + ((vb & 0x7FFFFFu) ? 1u : 0u);
          if (e < 1u) e = 1u;
          if (e > 254u) e = 254u;
          *out_sc = static_cast<uint8_t>(e);
          const uint32_t inv_b = (254u - e) << 23;
          float inv = 0.0f;
          std::memcpy(&inv, &inv_b, 4);
          for (int i = 0; i < 32; ++i) {
            const float sc = std::fmax(-448.0f, std::fmin(448.0f, vals[i] * inv));
            uint32_t sb;
            std::memcpy(&sb, &sc, 4);
            const uint8_t sgn = static_cast<uint8_t>((sb >> 24) & 0x80u);
            const float a = std::fabs(sc);
            uint8_t q = sgn;
            if (a >= 448.0f) {
              q = static_cast<uint8_t>(sgn | 0x7Eu);
            } else if (a > 0.0f) {
              if (a < 0.015625f) {
                const float r = a + 16384.0f;
                uint32_t rb;
                std::memcpy(&rb, &r, 4);
                q = static_cast<uint8_t>(sgn | (rb - 0x46800000u));
              } else {
                uint32_t ab;
                std::memcpy(&ab, &a, 4);
                ab += 0x0007FFFFu + ((ab >> 20) & 1u);
                q = static_cast<uint8_t>(sgn | ((ab >> 20) - 0x3C0u));
              }
            }
            out_fp8[i] = q;
          }
        };
        std::vector<uint16_t> all_bf(65536);
        for (int i = 0; i < 65536; ++i) all_bf[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
        std::vector<uint8_t> c_fp8(65536), c_sc(2048), r_fp8(65536), r_sc(2048);
        EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(all_bf.data(), 2048, 32, c_fp8.data(), c_sc.data()) == 0);
        for (int b = 0; b < 2048; ++b) {
          ref_quant_b32(all_bf.data() + static_cast<size_t>(b) * 32,
                        r_fp8.data() + static_cast<size_t>(b) * 32, &r_sc[static_cast<size_t>(b)]);
        }
        EXPECT_TRUE(c_sc == r_sc);
        EXPECT_TRUE(c_fp8 == r_fp8);
        /* Mixed finite + qNaN block (old AVX-512 VMAXPS poisoned amax -> e=254 -> wiped all 31 finite lanes!) */
        std::vector<uint16_t> mix_bf(32, 0x3F80u);
        mix_bf[5] = 0x7FC0u;
        uint8_t mix_cf[32], mix_cs = 0, mix_rf[32], mix_rs = 0;
        EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(mix_bf.data(), 1, 32, mix_cf, &mix_cs) == 0);
        ref_quant_b32(mix_bf.data(), mix_rf, &mix_rs);
        EXPECT_TRUE(mix_cs == mix_rs && mix_cs == 119u);
        EXPECT_TRUE(std::memcmp(mix_cf, mix_rf, 32) == 0 && mix_cf[0] == 0x78u && mix_cf[5] == 0x7Eu);
      }
      {
        /* Large k_blocks=257 (>256 non-local x_sc AVX-512 path) + M=9 (M>8 chunking) parity */
        constexpr int32_t HL = 8224, IL = 32, BL = HL / 32, ML = 9;
        std::vector<uint8_t> lw1(IL * (HL / 2), 0x22u), ls1(IL * BL, 127u);
        std::vector<uint8_t> lw3(IL * (HL / 2), 0x22u), ls3(IL * BL, 127u);
        std::vector<uint8_t> lw2(HL * (IL / 2), 0x22u), ls2(HL, 127u);
        std::vector<uint8_t> lxf(static_cast<size_t>(ML) * HL, 0x38u), lxs(static_cast<size_t>(ML) * BL, 124u);
        lxs[BL - 1] = 128u; /* tail block 256 exercises non-local x_sc path */
        std::vector<float> lrw(ML, 0.5f);
        std::vector<uint16_t> lout(static_cast<size_t>(ML) * HL, 0xFFFFu);
        LoomCpuMxfp4RoutedExpertTask lt{lw1.data(), ls1.data(), lw3.data(), ls3.data(), lw2.data(), ls2.data(),
                                        lxf.data(), lxs.data(), lrw.data(), lout.data(), ML, HL, IL, 10.0f};
        EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &lt, 1) == 0);
        auto lref = ref_mxfp4_moe_f64_exact(lw1.data(), ls1.data(), lw3.data(), ls3.data(), lw2.data(), ls2.data(),
                                            lxf.data(), lxs.data(), lrw.data(), ML, HL, IL, 10.0f);
        EXPECT_TRUE(lout == lref);
      }
      const int fail_delta = g_failures - fail_before;
      const char* cpu_backend = loom_cpu_has_avx512_bf16() ? "AVX-512" : "scalar";
      if (fail_delta == 0) {
        std::printf("  CPU (%s) vs scalar FP64 ref (lanefold/same/narrow/intra 6,7,16/UE8M0-bounds): PASS\n",
                    cpu_backend);
      } else {
        std::printf("  CPU (%s) vs scalar FP64 ref (lanefold/same/narrow/intra 6,7,16/UE8M0-bounds): FAIL (failures=%d)\n",
                    cpu_backend, fail_delta);
      }
    }

    /* Subnormal / normal-boundary BF16 SwiGLU & Stage-2 parity (catches VCVTNEPS2BF16 DAZ/FTZ):
     *   (A) Stage-2 subnormal output parity: ss1=127, ss2=1 (2^-126) -> all 64 outputs are non-zero
     *       BF16 subnormals (0x0060 / 0x0024); VCVTNEPS2BF16 FTZ flushes all 64 to 0x0000!
     *   (B) Stage-1 SwiGLU input DAZ + 0x007f8000->0x0080/0x8080 normal-boundary parity (both gb & ub):
     *       m=0 constructs raw = +/-(255/256)*2^-126 (0x007f8000/0x807f8000) which IEEE-RNE rounds UP
     *       to normal +/-2^-126 (0x0080/0x8080); m=1 constructs subnormal +/-0.5*2^-126 (0x0040/0x8040);
     *       brw = 2^+126 brings mid into normal O(1) range before MXFP8 quant (bs2 = 128 -> 2.0) so all
     *       64 outputs have |out| >= 0.5, whereas buggy VCVTNEPS2BF16 DAZ collapses them to 0! */
    {
      constexpr int32_t HS = 32, IS = 32;
      /* (A) Stage-2 non-zero subnormal outputs */
      std::vector<uint8_t> sw1(IS * (HS / 2), 0u), ss1(IS * (HS / 32), 127u);
      std::vector<uint8_t> sw3(IS * (HS / 2), 0u), ss3(IS * (HS / 32), 127u);
      std::vector<uint8_t> sw2(HS * (IS / 2), 0u), ss2(HS * (IS / 32), 1u); /* UE8M0=1 -> 2^-126 */
      for (int r = 0; r < IS; ++r) {
        sw1[static_cast<size_t>(r) * (HS / 2)] = (r & 1) ? 0x0Au : 0x02u; /* +/-1.0 */
        sw3[static_cast<size_t>(r) * (HS / 2)] = 0x02u;                   /* +1.0 */
        sw2[static_cast<size_t>(r) * (IS / 2)] = 0x02u;                   /* +1.0 on col 0 */
      }
      std::vector<uint8_t> sxf(static_cast<size_t>(2) * HS, 0u), sxs(static_cast<size_t>(2) * (HS / 32), 127u);
      sxf[0] = 0x38u;      /* +1.0 -> silu(+1)*1 = +0.731 -> * 2^-126 -> BF16 subnormal 0x005e/0x0060 */
      sxf[HS + 0] = 0xB8u; /* -1.0 -> silu(-1)*1 = -0.269 -> * -1 * 2^-126 -> BF16 subnormal 0x0024 */
      const float srw[2] = {1.0f, 1.0f};
      std::vector<uint16_t> sout(static_cast<size_t>(2) * HS, 0u);
      LoomCpuMxfp4RoutedExpertTask stask{
          sw1.data(), ss1.data(), sw3.data(), ss3.data(), sw2.data(), ss2.data(),
          sxf.data(), sxs.data(), srw, sout.data(), 2, HS, IS, 7.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &stask, 1) == 0);
      auto sref = ref_mxfp4_moe_f64_exact(sw1.data(), ss1.data(), sw3.data(), ss3.data(), sw2.data(), ss2.data(),
                                          sxf.data(), sxs.data(), srw, 2, HS, IS, 7.0f);
      int sub_diffs = 0;
      int nonzero_subnormals = 0;
      for (size_t i = 0; i < sref.size(); ++i) {
        const uint16_t mag = static_cast<uint16_t>(sref[i] & 0x7FFFu);
        if (mag > 0u && (mag & 0x7F80u) == 0u) ++nonzero_subnormals;
        if (sout[i] != sref[i]) ++sub_diffs;
      }
      EXPECT_TRUE(nonzero_subnormals == 2 * HS);
      EXPECT_TRUE(sub_diffs == 0);

      /* (B) Stage-1 SwiGLU input DAZ + 0x007f8000->0x0080/0x8080 normal-boundary parity (both gb & ub!):
       *     Rows 0..15 test gb (bs1=1 -> 2^-126, bs3=127); rows 16..31 test ub (bs1=127, bs3=1 -> 2^-126).
       *     m=0: lanes 0..7 = 1/2+1/4+...+1/256 = 255/256 -> raw = +/-(255/256)*2^-126 (0x007f8000/0x807f8000),
       *          which IEEE-RNE rounds UP to normal +/-2^-126 (0x0080/0x8080); VCVTNEPS2BF16 flushes to 0!
       *     m=1: lane 0 = 0.5 -> raw = +/-0.5*2^-126 (pure BF16 subnormal 0x0040/0x8040); DAZ flushes to 0!
       *     Amplifying by srw = 2^+126 brings mid into normal O(1) range before MXFP8 quant so Stage-2 produces
       *     64/64 non-zero normal outputs (|out| >= 0.5), whereas buggy VCVTNEPS2BF16 produces 0/64! */
      std::vector<uint8_t> bw1(IS * (HS / 2), 0u), bs1(IS * (HS / 32), 127u);
      std::vector<uint8_t> bw3(IS * (HS / 2), 0u), bs3(IS * (HS / 32), 127u);
      std::vector<uint8_t> bw2(HS * (IS / 2), 0u), bs2(HS * (IS / 32), 128u); /* UE8M0=128 -> 2.0 */
      for (int r = 0; r < IS; ++r) {
        const uint8_t pair = (r & 1) ? 0xAAu : 0x22u; /* +/-1.0 on lanes 0..7 */
        if (r < 16) {
          bs1[static_cast<size_t>(r)] = 1u; /* 2^-126 on gate */
          for (int b = 0; b < 4; ++b) bw1[static_cast<size_t>(r) * (HS / 2) + b] = pair;
          bw3[static_cast<size_t>(r) * (HS / 2) + 4] = 0x02u; /* lane 8 = +1.0 on up */
          /* Stage 2 rows 0..15 read col 0 (+mid) for even rows, col 1 (-mid) for odd rows (gb path). */
          bw2[static_cast<size_t>(r) * (IS / 2) + 0] = (r & 1) ? 0x20u : 0x02u;
        } else {
          bs3[static_cast<size_t>(r)] = 1u; /* 2^-126 on up */
          bw1[static_cast<size_t>(r) * (HS / 2) + 4] = 0x02u; /* lane 8 = +1.0 on gate */
          for (int b = 0; b < 4; ++b) bw3[static_cast<size_t>(r) * (HS / 2) + b] = pair;
          /* Stage 2 rows 16..31 read col 16 (+mid) for even rows, col 17 (-mid) for odd rows (ub path). */
          bw2[static_cast<size_t>(r) * (IS / 2) + 8] = (r & 1) ? 0x20u : 0x02u;
        }
      }
      std::vector<uint8_t> bxf(static_cast<size_t>(2) * HS, 0u), bxs(static_cast<size_t>(2) * (HS / 32), 127u);
      /* m=0: lanes 0..7 = 2^-1 + 2^-2 + ... + 2^-8 = 255/256; lane 8 = +1.0 (0x38). */
      const uint8_t pow2_255_256[8] = {0x30u, 0x28u, 0x20u, 0x18u, 0x10u, 0x08u, 0x04u, 0x02u};
      for (int k = 0; k < 8; ++k) bxf[k] = pow2_255_256[k];
      bxf[8] = 0x38u;
      /* m=1: lane 0 = 0.5 (0x30) -> subnormal 0x0040/0x8040; lane 8 = +2.0 (0x40). */
      bxf[HS + 0] = 0x30u;
      bxf[HS + 8] = 0x40u;
      const float brw[2] = {std::ldexp(1.0f, 126), std::ldexp(1.0f, 126)};
      std::vector<uint16_t> bout(static_cast<size_t>(2) * HS, 0u);
      LoomCpuMxfp4RoutedExpertTask btask{
          bw1.data(), bs1.data(), bw3.data(), bs3.data(), bw2.data(), bs2.data(),
          bxf.data(), bxs.data(), brw, bout.data(), 2, HS, IS, 7.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &btask, 1) == 0);
      auto bref = ref_mxfp4_moe_f64_exact(bw1.data(), bs1.data(), bw3.data(), bs3.data(), bw2.data(), bs2.data(),
                                          bxf.data(), bxs.data(), brw, 2, HS, IS, 7.0f);
      int bnd_diffs = 0;
      int bnd_normal = 0;
      for (size_t i = 0; i < bref.size(); ++i) {
        if (std::fabs(bf16_to_f32(bref[i])) >= 0.5f) ++bnd_normal;
        if (bout[i] != bref[i]) ++bnd_diffs;
      }
      std::printf(
          "  CPU MXFP4 subnormal/0x007f8000-boundary SwiGLU+Stage2 exact RNE parity: "
          "sub_nonzero=%d/64 sub_diffs=%d bnd_normal=%d/64 bnd_diffs=%d\n",
          nonzero_subnormals, sub_diffs, bnd_normal, bnd_diffs);
      EXPECT_TRUE(bnd_normal == 2 * HS);
      EXPECT_TRUE(bnd_diffs == 0);
    }

    /* Stage 0 96K boundary switch: total_x == 98304 (inline) vs total_x == 98816 (parallel worker Stage 0)! */
    const int32_t HB = 512, IB = 64;
    std::vector<uint8_t> wb1(IB * (HB / 2)), sb1(IB * (HB / 32));
    std::vector<uint8_t> wb3(IB * (HB / 2)), sb3(IB * (HB / 32));
    std::vector<uint8_t> wb2(HB * (IB / 2)), sb2(HB * (IB / 32));
    for (auto& b : wb1) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : wb3) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : wb2) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : sb1) b = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : sb3) b = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : sb2) b = static_cast<uint8_t>(sc_dist(rng));
    for (int32_t m_bnd : {192, 193}) { /* 192*512 = 98304 (inline), 193*512 = 98816 (worker Stage 0) */
      std::vector<uint8_t> xb_fp8(static_cast<size_t>(m_bnd) * HB);
      std::vector<uint8_t> xb_sc(static_cast<size_t>(m_bnd) * (HB / 32));
      std::vector<float> rwb(static_cast<size_t>(m_bnd), 0.65f);
      for (size_t i = 0; i < xb_fp8.size(); ++i) xb_fp8[i] = static_cast<uint8_t>(i & 0xFFu);
      for (size_t i = 0; i < xb_sc.size(); ++i) xb_sc[i] = 127u;
      std::vector<uint16_t> out_bnd(static_cast<size_t>(m_bnd) * HB, 0);
      LoomCpuMxfp4RoutedExpertTask tb{wb1.data(), sb1.data(), wb3.data(), sb3.data(), wb2.data(), sb2.data(),
                                      xb_fp8.data(), xb_sc.data(), rwb.data(), out_bnd.data(), m_bnd, HB, IB, 7.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool8, &tb, 1) == 0);
      /* Spot-check first, middle, and last rows bit-exactly against exact FP64 scalar reference! */
      int bnd_diffs = 0;
      for (int32_t check_m : {0, m_bnd / 2, m_bnd - 1}) {
        auto ref_row = ref_mxfp4_moe_f64_exact(
            wb1.data(), sb1.data(), wb3.data(), sb3.data(), wb2.data(), sb2.data(),
            xb_fp8.data() + static_cast<size_t>(check_m) * HB,
            xb_sc.data() + static_cast<size_t>(check_m) * (HB / 32),
            &rwb[static_cast<size_t>(check_m)], 1, HB, IB, 7.0f);
        for (int32_t d = 0; d < HB; ++d) {
          if (out_bnd[static_cast<size_t>(check_m) * HB + d] != ref_row[static_cast<size_t>(d)]) ++bnd_diffs;
        }
      }
      std::printf("  CPU MXFP4 Stage-0 96K boundary (M=%d total_x=%d): bit_diffs=%d\n",
                  m_bnd, m_bnd * HB, bnd_diffs);
      EXPECT_TRUE(bnd_diffs == 0);
    }

    /* Exception-unwind / allocation-fault regression: injecting std::bad_alloc while async CPU
     * pool work is in flight MUST drain the pool BEFORE unpinning L2 frames, and the EXACT SAME
     * pool8 MUST immediately accept & execute a 2nd async request cleanly (begin() == 0)! */
    {
      std::vector<uint8_t> xf(static_cast<size_t>(4) * H);
      std::vector<uint8_t> xs(static_cast<size_t>(4) * (H / 32), 127u);
      for (size_t i = 0; i < xf.size(); ++i) xf[i] = static_cast<uint8_t>((i * 19u + 7u) & 0x7Eu);
      const float rwf[4] = {0.5f, 0.25f, 0.75f, 1.0f};
      std::vector<uint16_t> out_abort(4 * H, 0), out_retry(4 * H, 0), probe_out(4 * H, 0);
      LoomCpuMxfp4RoutedExpertTask task_abort{
          w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
          xf.data(), xs.data(), rwf, out_abort.data(), 4, H, I, 7.0f};
      LoomCpuMxfp4RoutedExpertTask task_retry{
          w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
          xf.data(), xs.data(), rwf, out_retry.data(), 4, H, I, 7.0f};

      /* Case A: Bounded, deterministic thread-local std::bad_alloc inside extern "C" begin()
       * (normal small task on a fresh pool whose scratch vectors have capacity 0 -> guaranteed
       * allocation inside assign()/resize() without huge virtual allocations!). Must return -3
       * cleanly through noexcept AsyncMxfp4CpuBatchGuard::begin() (NO std::terminate()) and
       * leave the EXACT same pool immediately reusable! */
      {
        LoomCpuPoolHandle pool_oom = loom_cpu_pool_create(nullptr, 2, 100);
        EXPECT_TRUE(pool_oom != nullptr);
        int oom_rc = 0;
        int mxfp4_oom_hits = 0;
        {
          loom::execution::AsyncMxfp4CpuBatchGuard oom_guard(pool_oom);
          {
            ScopedThreadLocalOomFail inj(1);
            oom_rc = oom_guard.begin(&task_retry, 1);
            mxfp4_oom_hits = g_oom_injected_hits;
          }
          EXPECT_TRUE(mxfp4_oom_hits == 1);
          EXPECT_TRUE(oom_rc == -3);
          EXPECT_TRUE(!oom_guard.in_flight());
        }

        /* Sibling NVFP4 routed begin() must also catch std::bad_alloc cleanly across extern "C"! */
        std::vector<float> dummy_out_f32(static_cast<size_t>(4) * H, 0.0f);
        LoomCpuRoutedExpertTask oom_nvfp4{};
        oom_nvfp4.gate_w = w1.data();
        oom_nvfp4.gate_s = s1.data();
        oom_nvfp4.up_w = w3.data();
        oom_nvfp4.up_s = s3.data();
        oom_nvfp4.down_w = w2.data();
        oom_nvfp4.down_s = s2.data();
        oom_nvfp4.x_bf16 = out_abort.data();
        oom_nvfp4.out_fp32 = dummy_out_f32.data();
        oom_nvfp4.m_tokens = 4;
        oom_nvfp4.hidden_dim = H;
        oom_nvfp4.inter_dim = I;
        oom_nvfp4.emulate_w4a4 = 1;
        int oom_nv_rc = 0;
        int nvfp4_oom_hits = 0;
        {
          ScopedThreadLocalOomFail inj(1);
          oom_nv_rc = loom_cpu_begin_routed_moe_experts(pool_oom, &oom_nvfp4, 1, nullptr);
          nvfp4_oom_hits = g_oom_injected_hits;
        }
        EXPECT_TRUE(nvfp4_oom_hits == 1);
        EXPECT_TRUE(oom_nv_rc == -3);

        /* Exact same pool_oom MUST immediately execute a valid MXFP4 request bit-exactly! */
        std::fill(out_retry.begin(), out_retry.end(), 0u);
        loom::execution::AsyncMxfp4CpuBatchGuard post_oom_guard(pool_oom);
        EXPECT_TRUE(post_oom_guard.begin(&task_retry, 1) == 0);
        EXPECT_TRUE(post_oom_guard.wait() == 0);
        auto ref_post_oom = ref_mxfp4_moe_f64_exact(w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                                    xf.data(), xs.data(), rwf, 4, H, I, 7.0f);
        int post_oom_diffs = 0;
        for (size_t i = 0; i < ref_post_oom.size(); ++i) {
          if (out_retry[i] != ref_post_oom[i]) ++post_oom_diffs;
        }
        EXPECT_TRUE(post_oom_diffs == 0);
        std::printf("  CPU MXFP4+NVFP4 pre-dispatch begin() OOM recovery (no std::terminate): rc=%d(hits=%d) nv_rc=%d(hits=%d) post_diffs=%d\n",
                    oom_rc, mxfp4_oom_hits, oom_nv_rc, nvfp4_oom_hits, post_oom_diffs);
        loom_cpu_pool_destroy(pool_oom);
      }

      /* Case B: std::bad_alloc AFTER begin() succeeds while workers are actively in flight! */
      std::fill(out_retry.begin(), out_retry.end(), 0u);
      bool unpinned_on_abort = false;
      bool pool_already_drained_before_unpin = false;
      bool caught_bad_alloc = false;
      try {
        auto layer_abort_guard = loom::execution::make_scoped_noexcept_guard([&]() noexcept {
          /* By C++ reverse-order destruction, cpu_guard MUST have ALREADY drained pool8 before
           * layer_abort_guard runs -> probing begin()+wait() on a valid task succeeds! */
          LoomCpuMxfp4RoutedExpertTask probe_task = task_retry;
          probe_task.out_bf16 = probe_out.data();
          const int probe_rc = loom_cpu_begin_mxfp4_routed_moe_experts(pool8, &probe_task, 1);
          if (probe_rc == 0) {
            pool_already_drained_before_unpin = (loom_cpu_wait_mxfp4_routed_moe_experts(pool8) == 0);
          }
          unpinned_on_abort = true;
        });
        loom::execution::AsyncMxfp4CpuBatchGuard cpu_guard(pool8);
        EXPECT_TRUE(cpu_guard.begin(&task_abort, 1) == 0);
        EXPECT_TRUE(cpu_guard.in_flight());
        /* Confirm pool8 IS actively in flight (duplicate begin() must reject with -1). */
        EXPECT_TRUE(loom_cpu_begin_mxfp4_routed_moe_experts(pool8, &task_retry, 1) == -1);
        /* Inject allocation fault simulating container growth failure while async CPU work is in flight! */
        throw std::bad_alloc();
        layer_abort_guard.disarm();
      } catch (const std::bad_alloc&) {
        caught_bad_alloc = true;
      }
      EXPECT_TRUE(caught_bad_alloc);
      EXPECT_TRUE(unpinned_on_abort);
      EXPECT_TRUE(pool_already_drained_before_unpin);

      /* Immediately execute a 2nd request on the EXACT SAME pool8 without rebuilding it! */
      loom::execution::AsyncMxfp4CpuBatchGuard cpu_guard2(pool8);
      EXPECT_TRUE(cpu_guard2.begin(&task_retry, 1) == 0);
      EXPECT_TRUE(cpu_guard2.wait() == 0);
      auto ref_retry = ref_mxfp4_moe_f64_exact(w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                               xf.data(), xs.data(), rwf, 4, H, I, 7.0f);
      int retry_diffs = 0;
      for (size_t i = 0; i < ref_retry.size(); ++i) {
        if (out_retry[i] != ref_retry[i]) ++retry_diffs;
      }
      std::printf("  CPU MXFP4 async bad_alloc unwind recovery (same pool8): drained_before_unpin=%d retry_diffs=%d\n",
                  pool_already_drained_before_unpin ? 1 : 0, retry_diffs);
      EXPECT_TRUE(retry_diffs == 0);
    }
  }
  loom_cpu_pool_destroy(pool8);
}

/* ============================================================================
 * Test 2..7: SM120 CUDA Backend Tests (skipped cleanly on non-CUDA hosts!)
 * ============================================================================ */
bool g_dsv41_gpu_skipped = false;

void test_strict_cross_tier_0ulp_cancellation_matrix(void* stream) {
  std::printf("[Test 6b] SM120 + scalar-fallback LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP cancellation matrices\n");
  constexpr int32_t H = 5120, I = 2304;
  constexpr int32_t h_blks = H / 32, i_blks = I / 32;
  constexpr int32_t kMaxT = 65;

  auto alloc_h2d_zero = [&](const void* src, size_t bytes) -> void* {
    void* d = nullptr;
    EXPECT_TRUE(loom_cuda_malloc(&d, bytes) == 0);
    if (src && bytes > 0) {
      EXPECT_TRUE(loom_cuda_memcpy_h2d(stream, d, src, bytes) == 0);
    } else if (bytes > 0) {
      EXPECT_TRUE(loom_cuda_memset(stream, d, 0, bytes) == 0);
    }
    return d;
  };
  auto set_fp4 = [](uint8_t* w, int32_t row, int32_t col, int32_t k_dim, uint8_t nib) {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(k_dim / 2) + static_cast<size_t>(col / 2);
    if (col & 1) {
      w[idx] = static_cast<uint8_t>((w[idx] & 0x0Fu) | ((nib & 0x0Fu) << 4));
    } else {
      w[idx] = static_cast<uint8_t>((w[idx] & 0xF0u) | (nib & 0x0Fu));
    }
  };

  /* Part A, A2, A3: Gate/Up catastrophic cancellation matrices (H=5120, I=2304):
   *   - Tail-small:  blocks {0 (+2^28), 1 (+8), 80 (-2^28), 84 (-8), 85 (+2^-22)}
   *   - Front-small: blocks {0 (+2^28), 1 (+8), 3 (+2^-22), 80 (-2^28), 84 (-8)} (51-bit live span -> requires FP64!)
   *   - Same-lane:   blocks {0 (+2^28), 32 (+8), 64 (+2^-22), 96 (-2^28), 128 (-8)} (same b%32 lane -> covers TC=0!)
   *   up=1, router=1, down[0,0]=1; Zen 5 CPU FP64 reference = 0x3400.
   *   Exercises ng=1..7 x T={1,4,65} (63/63 inline + non-inline) + ng=49 group-count non-inline boundary. */
  struct GuVariant {
    const char* name;
    int32_t b_p28, b_p8, b_sm, b_n28, b_n8;
  };
  const GuVariant gu_variants[3] = {
      {"tail-small (blk 85)", 0, 1, 85, 80, 84},
      {"front-small reordered (blk 3)", 0, 1, 3, 80, 84},
      {"same-lane (blks 0,32,64,96,128)", 0, 32, 64, 96, 128},
  };
  for (int variant = 0; variant < 3; ++variant) {
    const GuVariant& gv = gu_variants[variant];
    const char* vname = gv.name;
    std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2), 0), s1(static_cast<size_t>(I) * h_blks, 0);
    std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2), 0), s3(static_cast<size_t>(I) * h_blks, 0);
    std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2), 0), s2(static_cast<size_t>(H) * i_blks, 0);
    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * H, 0);
    std::vector<uint8_t> x_sc(static_cast<size_t>(kMaxT) * h_blks, 127);
    for (int32_t t = 0; t < kMaxT; ++t) {
      for (int32_t b : {gv.b_p28, gv.b_p8, gv.b_sm, gv.b_n28, gv.b_n8}) {
        x_fp8[static_cast<size_t>(t) * H + static_cast<size_t>(b) * 32] = 0x38; /* +1.0 */
      }
    }
    set_fp4(w1.data(), 0, gv.b_p28 * 32, H, 0x2); s1[gv.b_p28] = static_cast<uint8_t>(127 + 28); /* +2^28 */
    set_fp4(w1.data(), 0, gv.b_p8 * 32, H, 0x2);  s1[gv.b_p8] = static_cast<uint8_t>(127 + 3);   /* +8 */
    set_fp4(w1.data(), 0, gv.b_n28 * 32, H, 0xA); s1[gv.b_n28] = static_cast<uint8_t>(127 + 28); /* -2^28 */
    set_fp4(w1.data(), 0, gv.b_n8 * 32, H, 0xA);  s1[gv.b_n8] = static_cast<uint8_t>(127 + 3);   /* -8 */
    set_fp4(w1.data(), 0, gv.b_sm * 32, H, 0x2);  s1[gv.b_sm] = static_cast<uint8_t>(127 - 22);  /* +2^-22 */
    set_fp4(w3.data(), 0, gv.b_p28 * 32, H, 0x2); s3[gv.b_p28] = 127; /* +1 */
    set_fp4(w2.data(), 0, 0, I, 0x2);             s2[0] = 127; /* +1 */

    const float rw1 = 1.0f;
    std::vector<uint16_t> cpu_out(H, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x3400u);

    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};

    const size_t max_na = static_cast<size_t>(7 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * I * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * I);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * i_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * H * 2);

    int pass_cnt = 0;
    for (int ng = 1; ng <= 7; ++ng) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 4, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t;
            slots[static_cast<size_t>(a)] = a;
            eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * H, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < H; ++d) {
            if (ho[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }

    /* Verify Layer 2 descriptor dispatcher loom_op_routed_moe forwards LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP! */
    {
      const int32_t tok0 = 0, slot0 = 0, eid0 = 0;
      const float wt0 = 1.0f;
      LoomRoutedMoeDesc md{};
      md.weight_dtype = LOOM_DTYPE_MXFP4_E2M1;
      md.scale_layout = LOOM_SCALE_BLOCK32_UE8M0;
      md.act_kind = LOOM_ACT_CLAMPED_SWIGLU;
      md.flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP;
      md.act_ptr = d_xf;
      md.act_scale_ptr = d_xs;
      md.expert_ptrs = &ep;
      md.num_experts = 1;
      md.assign_toks = &tok0;
      md.assign_slots = &slot0;
      md.assign_eids = &eid0;
      md.assign_weights = &wt0;
      md.num_assigns = 1;
      md.hidden_dim = H;
      md.inter_dim = I;
      md.swiglu_limit = 10.0f;
      md.mid_bf16 = d_mbf;
      md.mid_q = d_mf8;
      md.mid_scale = d_msc;
      md.out_slots_bf16 = d_out;
      EXPECT_TRUE(loom_op_routed_moe(stream, &md) == 0);
      std::vector<uint16_t> ho_desc(H, 0xFFFFu);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho_desc.data(), d_out, ho_desc.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      EXPECT_TRUE(ho_desc[0] == 0x3400u);
    }

    /* Fast-mode contrast (flags = LOOM_MOE_FLAG_NONE): executes cleanly without error across ng={1,2,4}. */
    if (variant == 0) {
      for (int ng : {1, 2, 4}) {
        std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
        const int32_t na = ng * 4;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < 4; ++t) {
            const int a = g * 4 + t;
            toks[static_cast<size_t>(a)] = t;
            slots[static_cast<size_t>(a)] = a;
            eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_NONE, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
      }
      loom_cuda_stream_sync(stream);
    }

    /* Group-count non-inline boundary (ng=49 > kMaxInlineMxfp4Groups=48, T=1) on variant 2. */
    if (variant == 2) {
      constexpr int32_t kNg49 = 49;
      std::vector<LoomMxfp4ExpertPtrs> eps49(kNg49, ep);
      std::vector<int32_t> toks49(kNg49, 0), slots49(kNg49), eids49(kNg49);
      std::vector<float> wts49(kNg49, 1.0f);
      for (int g = 0; g < kNg49; ++g) { slots49[static_cast<size_t>(g)] = g; eids49[static_cast<size_t>(g)] = g; }
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps49.data(), .num_experts = kNg49, .assign_toks = toks49.data(), .assign_slots = slots49.data(), .assign_eids = eids49.data(), .assign_weights = wts49.data(), .num_assigns = kNg49, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
      std::vector<uint16_t> ho49(static_cast<size_t>(kNg49) * H, 0xFFFFu);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho49.data(), d_out, ho49.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      int diffs49 = 0;
      for (int a = 0; a < kNg49; ++a) {
        for (int d = 0; d < H; ++d) {
          if (ho49[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs49;
        }
      }
      EXPECT_TRUE(diffs49 == 0);
    }

    std::printf("  Gate/Up cancellation [%s] (ng=1..7 x T=1/4/65, cpu=0x%04x): %d/21 %s\n",
                vname, cpu_out[0], pass_cnt, (pass_cnt == 21 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 21);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* Part B & B2: Down-projection catastrophic cancellation matrices across I=2304 (72 K-blocks):
   *   - Tail-small:  blocks {0 (+10*2^25), 1 (+10), 24 (-10*2^25), 28 (-10), 29 (+10*2^-25)}
   *   - Front-small: blocks {0 (+10*2^25), 1 (+10), 3 (+10*2^-25), 24 (-10*2^25), 28 (-10)}
   *   Zen 5 CPU FP64 reference = 0x34A0. Exercises ng={1,2,3} x T={1,65} (6/6 + 6/6 = 12/12). */
  for (int variant = 0; variant < 2; ++variant) {
    const int32_t small_blk = (variant == 0) ? 29 : 3;
    const char* vname = (variant == 0) ? "tail-small (blk 29)" : "front-small reordered (blk 3)";
    std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2), 0), s1(static_cast<size_t>(I) * h_blks, 0);
    std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2), 0), s3(static_cast<size_t>(I) * h_blks, 0);
    std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2), 0), s2(static_cast<size_t>(H) * i_blks, 0);
    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * H, 0);
    std::vector<uint8_t> x_sc(static_cast<size_t>(kMaxT) * h_blks, 127);
    for (int32_t t = 0; t < kMaxT; ++t) {
      x_fp8[static_cast<size_t>(t) * H + 0] = 0x38; /* +1.0 */
    }
    for (int32_t b : {0, 1, 24, 28, small_blk}) {
      const int32_t r = b * 32;
      set_fp4(w1.data(), r, 0, H, 0x7); s1[static_cast<size_t>(r) * h_blks + 0] = 128; /* 6*2=12 -> clamped 10 */
      set_fp4(w3.data(), r, 0, H, 0x2); s3[static_cast<size_t>(r) * h_blks + 0] = 127; /* +1 */
    }
    set_fp4(w2.data(), 0, 0 * 32, I, 0x2);         s2[0] = static_cast<uint8_t>(127 + 25);         /* +10 * 2^25 */
    set_fp4(w2.data(), 0, 1 * 32, I, 0x2);         s2[1] = static_cast<uint8_t>(127 + 0);          /* +10 */
    set_fp4(w2.data(), 0, 24 * 32, I, 0xA);        s2[24] = static_cast<uint8_t>(127 + 25);        /* -10 * 2^25 */
    set_fp4(w2.data(), 0, 28 * 32, I, 0xA);        s2[28] = static_cast<uint8_t>(127 + 0);         /* -10 */
    set_fp4(w2.data(), 0, small_blk * 32, I, 0x2); s2[small_blk] = static_cast<uint8_t>(127 - 25); /* +10 * 2^-25 */

    const float rw1 = 1.0f;
    std::vector<uint16_t> cpu_out(H, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x34A0u);

    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};

    const size_t max_na = static_cast<size_t>(3 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * I * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * I);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * i_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * H * 2);

    int pass_cnt = 0;
    for (int ng : {1, 2, 3}) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t;
            slots[static_cast<size_t>(a)] = a;
            eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * H, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < H; ++d) {
            if (ho[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }

    /* Fast-mode contrast (flags = LOOM_MOE_FLAG_NONE) on down matrix: executes cleanly without error. */
    if (variant == 0) {
      for (int ng : {1, 2}) {
        std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
        const int32_t na = ng;
        std::vector<int32_t> toks(static_cast<size_t>(na), 0), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) { slots[static_cast<size_t>(g)] = g; eids[static_cast<size_t>(g)] = g; }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_NONE, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
      }
      loom_cuda_stream_sync(stream);
    }

    std::printf("  Down-proj cancellation [%s] (ng=1..3 x T=1/65, cpu=0x%04x): %d/6 %s\n",
                vname, cpu_out[0], pass_cnt, (pass_cnt == 6 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 6);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* Part C: Non-256-aligned legal 32-aligned scalar-fallback Gate/Up matrix (H=5152, I=2304, k_blks=161):
   *   Exercises scalar fallback under default STRICT_TC=1, partial final wave (161 % 32 == 1),
   *   same-lane blocks {0, 32, 64, 96, 128} across ng=1..7 x T={1,4,65} (21/21) + T=2 (kTileM=2),
   *   AND 55-bit cross-lane serial ordering {0 (+2^30), 1 (-2^30), 2 (+2^-25)}. */
  {
    constexpr int32_t Hs = 5152, Is = 2304;
    constexpr int32_t hs_blks = Hs / 32, is_blks = Is / 32;
    std::vector<uint8_t> w1(static_cast<size_t>(Is) * (Hs / 2), 0), s1(static_cast<size_t>(Is) * hs_blks, 0);
    std::vector<uint8_t> w3(static_cast<size_t>(Is) * (Hs / 2), 0), s3(static_cast<size_t>(Is) * hs_blks, 0);
    std::vector<uint8_t> w2(static_cast<size_t>(Hs) * (Is / 2), 0), s2(static_cast<size_t>(Hs) * is_blks, 0);
    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * Hs, 0);
    std::vector<uint8_t> x_sc(static_cast<size_t>(kMaxT) * hs_blks, 127);
    for (int32_t t = 0; t < kMaxT; ++t) {
      for (int32_t b : {0, 32, 64, 96, 128}) {
        x_fp8[static_cast<size_t>(t) * Hs + static_cast<size_t>(b) * 32] = 0x38;
      }
    }
    set_fp4(w1.data(), 0, 0 * 32, Hs, 0x2);   s1[0] = static_cast<uint8_t>(127 + 28);   /* +2^28 */
    set_fp4(w1.data(), 0, 32 * 32, Hs, 0x2);  s1[32] = static_cast<uint8_t>(127 + 3);   /* +8 */
    set_fp4(w1.data(), 0, 64 * 32, Hs, 0x2);  s1[64] = static_cast<uint8_t>(127 - 22);  /* +2^-22 */
    set_fp4(w1.data(), 0, 96 * 32, Hs, 0xA);  s1[96] = static_cast<uint8_t>(127 + 28);  /* -2^28 */
    set_fp4(w1.data(), 0, 128 * 32, Hs, 0xA); s1[128] = static_cast<uint8_t>(127 + 3);  /* -8 */
    set_fp4(w3.data(), 0, 0 * 32, Hs, 0x2);   s3[0] = 127;
    set_fp4(w2.data(), 0, 0, Is, 0x2);        s2[0] = 127;

    const float rw1 = 1.0f;
    std::vector<uint16_t> cpu_out(Hs, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, Hs, Is, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x3400u);

    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};

    const size_t max_na = static_cast<size_t>(7 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * Is * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * Is);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * is_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * Hs * 2);

    int pass_cnt = 0;
    for (int ng = 1; ng <= 7; ++ng) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 4, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t;
            slots[static_cast<size_t>(a)] = a;
            eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = Hs, .inter_dim = Is, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * Hs, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < Hs; ++d) {
            if (ho[static_cast<size_t>(a) * Hs + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }
    /* Also cover kTileM=2 on scalar fallback (ng=1, T=2). */
    {
      const int32_t toks2[2] = {0, 1}, slots2[2] = {0, 1}, eids2[2] = {0, 0};
      const float wts2[2] = {1.0f, 1.0f};
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = toks2, .assign_slots = slots2, .assign_eids = eids2, .assign_weights = wts2, .num_assigns = 2, .hidden_dim = Hs, .inter_dim = Is, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
      std::vector<uint16_t> ho2(2u * Hs, 0xFFFFu);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho2.data(), d_out, ho2.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      EXPECT_TRUE(ho2[0] == 0x3400u && ho2[Hs] == 0x3400u);
    }

    std::printf("  Scalar-fallback Gate/Up [H=5152 same-lane blks {0,32,64,96,128}] (ng=1..7 x T=1/4/65, cpu=0x%04x): %d/21 %s\n",
                cpu_out[0], pass_cnt, (pass_cnt == 21 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 21);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);

    /* 55-bit cross-lane serial ordering check on H=5152 (blocks 0=+2^30, 1=-2^30, 160=+2^-25 in final partial wave!). */
    const int fail_before_ord = g_failures;
    std::fill(w1.begin(), w1.end(), 0); std::fill(s1.begin(), s1.end(), 0);
    std::fill(x_fp8.begin(), x_fp8.begin() + Hs, 0);
    for (int32_t b : {0, 1, 160}) x_fp8[static_cast<size_t>(b) * 32] = 0x38;
    set_fp4(w1.data(), 0, 0 * 32, Hs, 0x2);   s1[0] = static_cast<uint8_t>(127 + 30);   /* +2^30 */
    set_fp4(w1.data(), 0, 1 * 32, Hs, 0xA);   s1[1] = static_cast<uint8_t>(127 + 30);   /* -2^30 */
    set_fp4(w1.data(), 0, 160 * 32, Hs, 0x2); s1[160] = static_cast<uint8_t>(127 - 25); /* +2^-25 (final wave!) */
    std::fill(cpu_out.begin(), cpu_out.end(), 0);
    pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask2{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                        x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, Hs, Is, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask2, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] != 0u);

    d_xf = alloc_h2d_zero(x_fp8.data(), static_cast<size_t>(Hs));
    d_xs = alloc_h2d_zero(x_sc.data(), static_cast<size_t>(hs_blks));
    d_w1 = alloc_h2d_zero(w1.data(), w1.size()); d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    d_w3 = alloc_h2d_zero(w3.data(), w3.size()); d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    d_w2 = alloc_h2d_zero(w2.data(), w2.size()); d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep2{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
    d_mbf = alloc_h2d_zero(nullptr, static_cast<size_t>(Is) * 2);
    d_mf8 = alloc_h2d_zero(nullptr, static_cast<size_t>(Is));
    d_msc = alloc_h2d_zero(nullptr, static_cast<size_t>(is_blks));
    d_out = alloc_h2d_zero(nullptr, static_cast<size_t>(Hs) * 2);
    const int32_t tok0 = 0, slot0 = 0, eid0 = 0;
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep2, .num_experts = 1, .assign_toks = &tok0, .assign_slots = &slot0, .assign_eids = &eid0, .assign_weights = &rw1, .num_assigns = 1, .hidden_dim = Hs, .inter_dim = Is, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
    std::vector<uint16_t> ho_ord(Hs, 0xFFFFu);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho_ord.data(), d_out, ho_ord.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    EXPECT_TRUE(ho_ord[0] == cpu_out[0]);
    std::printf("  Scalar-fallback Gate/Up [H=5152 55-bit serial order + tail blk 160] (cpu=0x%04x gpu=0x%04x): %s\n",
                cpu_out[0], ho_ord[0], (g_failures == fail_before_ord ? "PASS" : "FAIL"));
    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* Part D: Non-256-aligned legal 32-aligned scalar-fallback Down-proj matrix (H=5120, I=2336, i_blks=73):
   *   Exercises scalar fallback under default STRICT_TC=1, partial final wave (73 % 32 == 9),
   *   cross-lane blocks {0,1,2,3,4} across ng=1..3 x T={1,2,65} (9/9) + same-lane & tail block 72. */
  {
    constexpr int32_t Hd = 5120, Id = 2336;
    constexpr int32_t hd_blks = Hd / 32, id_blks = Id / 32;
    std::vector<uint8_t> w1(static_cast<size_t>(Id) * (Hd / 2), 0), s1(static_cast<size_t>(Id) * hd_blks, 0);
    std::vector<uint8_t> w3(static_cast<size_t>(Id) * (Hd / 2), 0), s3(static_cast<size_t>(Id) * hd_blks, 0);
    std::vector<uint8_t> w2(static_cast<size_t>(Hd) * (Id / 2), 0), s2(static_cast<size_t>(Hd) * id_blks, 0);
    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * Hd, 0);
    std::vector<uint8_t> x_sc(static_cast<size_t>(kMaxT) * hd_blks, 127);
    for (int32_t t = 0; t < kMaxT; ++t) x_fp8[static_cast<size_t>(t) * Hd + 0] = 0x38;
    for (int32_t b : {0, 1, 2, 3, 4}) {
      const int32_t r = b * 32;
      set_fp4(w1.data(), r, 0, Hd, 0x7); s1[static_cast<size_t>(r) * hd_blks + 0] = 128;
      set_fp4(w3.data(), r, 0, Hd, 0x2); s3[static_cast<size_t>(r) * hd_blks + 0] = 127;
    }
    set_fp4(w2.data(), 0, 0 * 32, Id, 0x2); s2[0] = static_cast<uint8_t>(127 + 25);
    set_fp4(w2.data(), 0, 1 * 32, Id, 0x2); s2[1] = static_cast<uint8_t>(127 + 0);
    set_fp4(w2.data(), 0, 2 * 32, Id, 0x2); s2[2] = static_cast<uint8_t>(127 - 25);
    set_fp4(w2.data(), 0, 3 * 32, Id, 0xA); s2[3] = static_cast<uint8_t>(127 + 25);
    set_fp4(w2.data(), 0, 4 * 32, Id, 0xA); s2[4] = static_cast<uint8_t>(127 + 0);

    const float rw1 = 1.0f;
    std::vector<uint16_t> cpu_out(Hd, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, Hd, Id, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x34A0u);

    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};

    const size_t max_na = static_cast<size_t>(3 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * Id * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * Id);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * id_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * Hd * 2);

    int pass_cnt = 0;
    for (int ng : {1, 2, 3}) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 2, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t;
            slots[static_cast<size_t>(a)] = a;
            eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = Hd, .inter_dim = Id, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * Hd, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < Hd; ++d) {
            if (ho[static_cast<size_t>(a) * Hd + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }
    std::printf("  Scalar-fallback Down-proj [I=2336 blks {0..4}] (ng=1..3 x T=1/2/65, cpu=0x%04x): %d/9 %s\n",
                cpu_out[0], pass_cnt, (pass_cnt == 9 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 9);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);

    /* Same-lane + final partial-wave tail block 72 check on I=2336 (blocks 0, 32, 64, 1, 72). */
    const int fail_before_tail = g_failures;
    std::fill(w1.begin(), w1.end(), 0); std::fill(s1.begin(), s1.end(), 0);
    std::fill(w3.begin(), w3.end(), 0); std::fill(s3.begin(), s3.end(), 0);
    std::fill(w2.begin(), w2.end(), 0); std::fill(s2.begin(), s2.end(), 0);
    for (int32_t b : {0, 1, 32, 64, 72}) {
      const int32_t r = b * 32;
      set_fp4(w1.data(), r, 0, Hd, 0x7); s1[static_cast<size_t>(r) * hd_blks + 0] = 128;
      set_fp4(w3.data(), r, 0, Hd, 0x2); s3[static_cast<size_t>(r) * hd_blks + 0] = 127;
    }
    set_fp4(w2.data(), 0, 0 * 32, Id, 0x2);  s2[0] = static_cast<uint8_t>(127 + 25);
    set_fp4(w2.data(), 0, 32 * 32, Id, 0x2); s2[32] = static_cast<uint8_t>(127 + 0);
    set_fp4(w2.data(), 0, 64 * 32, Id, 0xA); s2[64] = static_cast<uint8_t>(127 + 25);
    set_fp4(w2.data(), 0, 1 * 32, Id, 0xA);  s2[1] = static_cast<uint8_t>(127 + 0);
    set_fp4(w2.data(), 0, 72 * 32, Id, 0x2); s2[72] = static_cast<uint8_t>(127 - 25);
    std::fill(cpu_out.begin(), cpu_out.end(), 0);
    pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask3{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                        x_fp8.data(), x_sc.data(), &rw1, cpu_out.data(), 1, Hd, Id, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask3, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x34A0u);

    d_xf = alloc_h2d_zero(x_fp8.data(), static_cast<size_t>(Hd));
    d_xs = alloc_h2d_zero(x_sc.data(), static_cast<size_t>(hd_blks));
    d_w1 = alloc_h2d_zero(w1.data(), w1.size()); d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    d_w3 = alloc_h2d_zero(w3.data(), w3.size()); d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    d_w2 = alloc_h2d_zero(w2.data(), w2.size()); d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep3{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
    d_mbf = alloc_h2d_zero(nullptr, static_cast<size_t>(Id) * 2);
    d_mf8 = alloc_h2d_zero(nullptr, static_cast<size_t>(Id));
    d_msc = alloc_h2d_zero(nullptr, static_cast<size_t>(id_blks));
    d_out = alloc_h2d_zero(nullptr, static_cast<size_t>(Hd) * 2);
    const int32_t tok0 = 0, slot0 = 0, eid0 = 0;
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep3, .num_experts = 1, .assign_toks = &tok0, .assign_slots = &slot0, .assign_eids = &eid0, .assign_weights = &rw1, .num_assigns = 1, .hidden_dim = Hd, .inter_dim = Id, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
    std::vector<uint16_t> ho_tail(Hd, 0xFFFFu);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho_tail.data(), d_out, ho_tail.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    EXPECT_TRUE(ho_tail[0] == 0x34A0u);
    std::printf("  Scalar-fallback Down-proj [I=2336 same-lane + tail blk 72] (cpu=0x%04x gpu=0x%04x): %s\n",
                cpu_out[0], ho_tail[0], (g_failures == fail_before_tail ? "PASS" : "FAIL"));
    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* Part E: Intra-block >24-bit precision regressions (P1-A closure) using real loom_cpu_quantize_bf16_to_mxfp8:
   *   (E1) Gate/Up intra-block count={6, 7, 16}: count elements of 448*(+-6) in blk 0 & blk 1 + blk 0 idx 30 = 2^-10.
   *        For count>=7, 7*2688 + 2^-10 exceeds 24-bit FP32 mantissa (SM120 FP32 MMA drops 2^-10 -> 0x0000);
   *        exact 27-bit INT32 + ascending FP64 matches Zen 5 CPU == 0x3a00 across T={1,4,65} x ng=1..7 (63/63)!
   *   (E2) Down-proj intra-block >24-bit: gate_up produces mid_bf16[0..15]=mid_bf16[32..47]=56.0f (FP8 448, scale 2^-3)
   *        and mid_bf16[30]=2^-12 (FP8 2^-9, scale 2^-3); w2 has 16x(+6) + 1x(+0.5) in blk 0 and 16x(-6) in blk 1
   *        -> exact 2^-13 (0x3900) on BOTH CPU and GPU across T={1,4,65} x ng=1..3 (9/9)! */
  for (int count : {6, 7, 16}) {
    std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2), 0), s1(static_cast<size_t>(I) * h_blks, 127);
    std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2), 0), s3(static_cast<size_t>(I) * h_blks, 127);
    std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2), 0), s2(static_cast<size_t>(H) * i_blks, 127);
    std::vector<uint16_t> in_bf16(H, 0);
    for (int i = 0; i < count; ++i) {
      in_bf16[static_cast<size_t>(i)] = f32_to_bf16(448.0f);
      in_bf16[static_cast<size_t>(32 + i)] = f32_to_bf16(448.0f);
      set_fp4(w1.data(), 0, i, H, 0x7);       /* +6 */
      set_fp4(w1.data(), 0, 32 + i, H, 0xF);  /* -6 */
    }
    in_bf16[30] = f32_to_bf16(std::ldexp(1.0f, -9));
    set_fp4(w1.data(), 0, 30, H, 0x1); /* +0.5 -> +2^-10 */
    in_bf16[64] = f32_to_bf16(1.0f);
    set_fp4(w3.data(), 0, 64, H, 0x2); /* +1 */
    set_fp4(w2.data(), 0, 0, I, 0x2);  /* +1 */

    std::vector<uint8_t> x1(H), xs1(h_blks);
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(in_bf16.data(), 1, H, x1.data(), xs1.data()) == 0);
    EXPECT_TRUE(xs1[0] == 127u && xs1[1] == 127u && x1[0] == 0x7Eu && x1[30] == 0x01u);

    const float rw1 = 1.0f;
    std::vector<uint16_t> cpu_out(H, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x1.data(), xs1.data(), &rw1, cpu_out.data(), 1, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x3A00u);

    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * H), x_sc(static_cast<size_t>(kMaxT) * h_blks);
    for (int32_t t = 0; t < kMaxT; ++t) {
      std::copy(x1.begin(), x1.end(), x_fp8.begin() + static_cast<size_t>(t) * H);
      std::copy(xs1.begin(), xs1.end(), x_sc.begin() + static_cast<size_t>(t) * h_blks);
    }
    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
    const size_t max_na = static_cast<size_t>(7 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * I * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * I);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * i_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * H * 2);

    int pass_cnt = 0;
    for (int ng = 1; ng <= 7; ++ng) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 4, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), 1.0f);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t; slots[static_cast<size_t>(a)] = a; eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * H, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < H; ++d) {
            if (ho[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }
    std::printf("  Gate/Up intra-block >24b [count=%d] (ng=1..7 x T=1/4/65, cpu=0x%04x): %d/21 %s\n",
                count, cpu_out[0], pass_cnt, (pass_cnt == 21 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 21);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* (E2) Down-proj intra-block >24-bit regression (16x 448*(+-6) + 2^-10 in down blk 0/1 -> 0x3900)! */
  {
    std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2), 0), s1(static_cast<size_t>(I) * h_blks, 127);
    std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2), 0), s3(static_cast<size_t>(I) * h_blks, 127);
    std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2), 0), s2(static_cast<size_t>(H) * i_blks, 127);
    std::vector<uint16_t> in_bf16(H, 0);
    in_bf16[0] = f32_to_bf16(1.75f); /* 1.75 * 4 = 7.0 -> silu(10)*7*0.8 = 56.0f (FP8 448, scale 2^-3) */
    in_bf16[32] = f32_to_bf16(1.0f); /* 1.0 * 2^-15 -> silu(10)*2^-15*0.8 = 2^-12 (FP8 2^-9, scale 2^-3) */

    for (int i = 0; i < 16; ++i) {
      for (int r : {i, 32 + i}) {
        set_fp4(w1.data(), r, 32, H, 0x6); /* +4 */
        s1[static_cast<size_t>(r) * h_blks + 1] = 127 + 2; /* g = 16 -> clamps to 10.0 */
        set_fp4(w3.data(), r, 0, H, 0x6);  /* +4 -> u = 1.75 * 4 = 7.0 */
      }
      set_fp4(w2.data(), 0, i, I, 0x7);       /* +6 */
      set_fp4(w2.data(), 0, 32 + i, I, 0xF);  /* -6 */
    }
    set_fp4(w1.data(), 30, 32, H, 0x6);
    s1[static_cast<size_t>(30) * h_blks + 1] = 127 + 2; /* g = 16 -> clamps to 10.0 */
    set_fp4(w3.data(), 30, 32, H, 0x2);
    s3[static_cast<size_t>(30) * h_blks + 1] = 127 - 15; /* u = 2^-15 */
    set_fp4(w2.data(), 0, 30, I, 0x1); /* +0.5 -> +2^-10 * 2^-3 = 2^-13 (0x3900) */

    std::vector<uint8_t> x1(H), xs1(h_blks);
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(in_bf16.data(), 1, H, x1.data(), xs1.data()) == 0);

    const float rw08 = 0.8f;
    std::vector<uint16_t> cpu_out(H, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x1.data(), xs1.data(), &rw08, cpu_out.data(), 1, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);
    EXPECT_TRUE(cpu_out[0] == 0x3900u);

    std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * H), x_sc(static_cast<size_t>(kMaxT) * h_blks);
    for (int32_t t = 0; t < kMaxT; ++t) {
      std::copy(x1.begin(), x1.end(), x_fp8.begin() + static_cast<size_t>(t) * H);
      std::copy(xs1.begin(), xs1.end(), x_sc.begin() + static_cast<size_t>(t) * h_blks);
    }
    void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
    void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
    void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
    const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
    const size_t max_na = static_cast<size_t>(3 * kMaxT);
    void* d_mbf = alloc_h2d_zero(nullptr, max_na * I * 2);
    void* d_mf8 = alloc_h2d_zero(nullptr, max_na * I);
    void* d_msc = alloc_h2d_zero(nullptr, max_na * i_blks);
    void* d_out = alloc_h2d_zero(nullptr, max_na * H * 2);

    int pass_cnt = 0;
    for (int ng : {1, 2, 3}) {
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
      for (int T : {1, 4, 65}) {
        const int32_t na = ng * T;
        std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
        std::vector<float> wts(static_cast<size_t>(na), rw08);
        for (int g = 0; g < ng; ++g) {
          for (int t = 0; t < T; ++t) {
            const int a = g * T + t;
            toks[static_cast<size_t>(a)] = t; slots[static_cast<size_t>(a)] = a; eids[static_cast<size_t>(a)] = g;
          }
        }
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
        std::vector<uint16_t> ho(static_cast<size_t>(na) * H, 0xFFFFu);
        EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
        loom_cuda_stream_sync(stream);
        int diffs = 0;
        for (int a = 0; a < na; ++a) {
          for (int d = 0; d < H; ++d) {
            if (ho[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
          }
        }
        if (diffs == 0) ++pass_cnt;
        EXPECT_TRUE(diffs == 0);
      }
    }
    std::printf("  Down-proj intra-block >24b [count=16] (ng=1..3 x T=1/4/65, cpu=0x%04x): %d/9 %s\n",
                cpu_out[0], pass_cnt, (pass_cnt == 9 ? "PASS" : "FAIL"));
    EXPECT_TRUE(pass_cnt == 9);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
  }

  /* Part F: Cross-block serial FP64 lane-fold regressions (P1-B closure) using real loom_cpu_quantize_bf16_to_mxfp8:
   *   - lanefold: blk 0 idx 0 (+2^30), blk 1 idx 2 (+2^-25), blk 3 idx 0 (-2^30) -> CPU == GPU == 0x0000 (21/21)
   *   - same:     blk 0 idx 0 (+2^30), blk 1 idx 0 (+2^-25), blk 3 idx 0 (-2^30) -> CPU == GPU == 0x0000 (21/21)
   *   - narrow:   blk 0 idx 0 (+2^30), blk 1 idx 2 (+2^-22), blk 3 idx 0 (-2^30) -> CPU == GPU == 0x3400 (21/21) */
  {
    struct FoldMatrix { const char* name; int32_t elem_off; int32_t w_exp; uint16_t expect; };
    const FoldMatrix fms[3] = {
        {"lanefold", 2, -17, 0x0000u},
        {"same",     0, -17, 0x0000u},
        {"narrow",   2, -14, 0x3400u},
    };
    for (const auto& fm : fms) {
      std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2), 0), s1(static_cast<size_t>(I) * h_blks, 127);
      std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2), 0), s3(static_cast<size_t>(I) * h_blks, 127);
      std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2), 0), s2(static_cast<size_t>(H) * i_blks, 127);
      std::vector<uint16_t> in_bf16(H, 0);
      in_bf16[0 * 32] = f32_to_bf16(std::ldexp(256.0f, 11)); set_fp4(w1.data(), 0, 0 * 32, H, 0x2); s1[0] = 127 + 11;
      in_bf16[3 * 32] = f32_to_bf16(std::ldexp(256.0f, 11)); set_fp4(w1.data(), 0, 3 * 32, H, 0xA); s1[3] = 127 + 11;
      in_bf16[1 * 32 + fm.elem_off] = f32_to_bf16(std::ldexp(1.0f, -8));
      set_fp4(w1.data(), 0, 1 * 32 + fm.elem_off, H, 0x2);
      s1[1] = static_cast<uint8_t>(127 + fm.w_exp);
      in_bf16[2 * 32] = f32_to_bf16(1.0f); set_fp4(w3.data(), 0, 2 * 32, H, 0x2);
      set_fp4(w2.data(), 0, 0, I, 0x2);

      std::vector<uint8_t> x1(H), xs1(h_blks);
      EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(in_bf16.data(), 1, H, x1.data(), xs1.data()) == 0);

      const float rw1 = 1.0f;
      std::vector<uint16_t> cpu_out(H, 0);
      LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
      LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                         x1.data(), xs1.data(), &rw1, cpu_out.data(), 1, H, I, 10.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
      loom_cpu_pool_destroy(pool);
      EXPECT_TRUE(cpu_out[0] == fm.expect);

      std::vector<uint8_t> x_fp8(static_cast<size_t>(kMaxT) * H), x_sc(static_cast<size_t>(kMaxT) * h_blks);
      for (int32_t t = 0; t < kMaxT; ++t) {
        std::copy(x1.begin(), x1.end(), x_fp8.begin() + static_cast<size_t>(t) * H);
        std::copy(xs1.begin(), xs1.end(), x_sc.begin() + static_cast<size_t>(t) * h_blks);
      }
      void* d_xf = alloc_h2d_zero(x_fp8.data(), x_fp8.size());
      void* d_xs = alloc_h2d_zero(x_sc.data(), x_sc.size());
      void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
      void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
      void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
      const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
      const size_t max_na = static_cast<size_t>(7 * kMaxT);
      void* d_mbf = alloc_h2d_zero(nullptr, max_na * I * 2);
      void* d_mf8 = alloc_h2d_zero(nullptr, max_na * I);
      void* d_msc = alloc_h2d_zero(nullptr, max_na * i_blks);
      void* d_out = alloc_h2d_zero(nullptr, max_na * H * 2);

      int pass_cnt = 0;
      for (int ng = 1; ng <= 7; ++ng) {
        std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(ng), ep);
        for (int T : {1, 4, 65}) {
          const int32_t na = ng * T;
          std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
          std::vector<float> wts(static_cast<size_t>(na), 1.0f);
          for (int g = 0; g < ng; ++g) {
            for (int t = 0; t < T; ++t) {
              const int a = g * T + t;
              toks[static_cast<size_t>(a)] = t; slots[static_cast<size_t>(a)] = a; eids[static_cast<size_t>(a)] = g;
            }
          }
          EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = ng, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
          std::vector<uint16_t> ho(static_cast<size_t>(na) * H, 0xFFFFu);
          EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
          loom_cuda_stream_sync(stream);
          int diffs = 0;
          for (int a = 0; a < na; ++a) {
            for (int d = 0; d < H; ++d) {
              if (ho[static_cast<size_t>(a) * H + static_cast<size_t>(d)] != cpu_out[static_cast<size_t>(d)]) ++diffs;
            }
          }
          if (diffs == 0) ++pass_cnt;
          EXPECT_TRUE(diffs == 0);
        }
      }
      std::printf("  Cross-block serial FP64 [%s] (ng=1..7 x T=1/4/65, cpu=0x%04x): %d/21 %s\n",
                  fm.name, cpu_out[0], pass_cnt, (pass_cnt == 21 ? "PASS" : "FAIL"));
      EXPECT_TRUE(pass_cnt == 21);

      loom_cuda_free(d_xf); loom_cuda_free(d_xs);
      loom_cuda_free(d_w1); loom_cuda_free(d_s1);
      loom_cuda_free(d_w3); loom_cuda_free(d_s3);
      loom_cuda_free(d_w2); loom_cuda_free(d_s2);
      loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
    }
  }

  /* Part G: Exhaustive 65,536-BF16 CPU==GPU MXFP8 quantizer parity + extreme UE8M0 (254*254 NaN/Inf mid-quant),
   * minimum/tail dims (32x32, 288x288), unbalanced group counts [5,1,2,3,4], and FP32-overflow FP64 cancellation! */
  {
    const int fail_before_g = g_failures;
    /* (G1) All 65,536 BF16 values through CPU vs GPU MXFP8 quantizer (0 fp8 diffs, 0 scale diffs!) */
    {
      std::vector<uint16_t> bf(65536);
      for (int i = 0; i < 65536; ++i) bf[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
      std::vector<uint8_t> c_fp8(65536), c_sc(2048), g_fp8(65536), g_sc(2048);
      EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(bf.data(), 2048, 32, c_fp8.data(), c_sc.data()) == 0);
      void* d_bf = alloc_h2d_zero(bf.data(), 65536 * 2);
      void* d_fp8 = alloc_h2d_zero(nullptr, 65536);
      void* d_sc = alloc_h2d_zero(nullptr, 2048);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_mxfp8(stream, d_bf, 2048, 32, d_fp8, d_sc) == 0);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, g_fp8.data(), d_fp8, 65536) == 0);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, g_sc.data(), d_sc, 2048) == 0);
      loom_cuda_stream_sync(stream);
      EXPECT_TRUE(c_sc == g_sc);
      EXPECT_TRUE(c_fp8 == g_fp8);
      loom_cuda_free(d_bf); loom_cuda_free(d_fp8); loom_cuda_free(d_sc);
    }

    /* (G2) Extreme UE8M0 254*254 (neg -> swiglu(-inf)->NaN in mixed finite+NaN block, pos lim=0 -> +inf),
     * plus min/tail dims (32x32, 288x288), unbalanced group counts, NaN a_fp8 bytes, & +2^140+2^90-2^140! */
    LoomCpuPoolHandle pool_g = loom_cpu_pool_create(nullptr, 4, 500);
    auto run_edge_moe = [&](const char* ename, int32_t He, int32_t Ie,
                            const std::vector<int32_t>& g_cnts, float lim, int pattern) {
      const int32_t hbe = He / 32, ibe = Ie / 32, nge = static_cast<int32_t>(g_cnts.size());
      int32_t na = 0, max_t = 1;
      for (int c : g_cnts) { na += c; max_t = std::max(max_t, c); }
      std::vector<uint8_t> xf(static_cast<size_t>(max_t) * He, 0x38u);
      std::vector<uint8_t> xs(static_cast<size_t>(max_t) * hbe, 127u);
      std::vector<uint8_t> w1(static_cast<size_t>(Ie) * (He / 2), 0x22u), s1(static_cast<size_t>(Ie) * hbe, 127u);
      std::vector<uint8_t> w3(static_cast<size_t>(Ie) * (He / 2), 0x22u), s3(static_cast<size_t>(Ie) * hbe, 127u);
      std::vector<uint8_t> w2(static_cast<size_t>(He) * (Ie / 2), 0x22u), s2(static_cast<size_t>(He) * ibe, 127u);
      if (pattern == 0) {
        /* Mixed finite + NaN mid_bf16 block: row 0 has 254*254 negative -> g=-inf -> swiglu=NaN; rows 1..31 finite! */
        std::fill(xf.begin(), xf.end(), 0xB8u); /* -1.0 */
        std::fill(xs.begin(), xs.end(), 254u);
        for (int32_t b = 0; b < hbe; ++b) { s1[b] = 254u; s3[b] = 254u; } /* row 0 overflows -> -inf -> NaN */
        for (int32_t r = 1; r < Ie; ++r) {
          for (int32_t b = 0; b < hbe; ++b) { s1[static_cast<size_t>(r) * hbe + b] = 1u; s3[static_cast<size_t>(r) * hbe + b] = 1u; }
        }
      } else if (pattern == 1) {
        /* Unclamped +inf mid_bf16 -> e=254 -> inv_s=0 -> (+inf)*0=NaN -> 0x7E */
        std::fill(xs.begin(), xs.end(), 254u);
        std::fill(s1.begin(), s1.end(), 254u);
        std::fill(s3.begin(), s3.end(), 254u);
      } else if (pattern == 2) {
        /* Intermediate FP32-overflow FP64 cancellation: +2^140 (blk 0) + 2^90 (blk 1) - 2^140 (last tail blk) */
        std::fill(xf.begin(), xf.end(), 0); std::fill(xs.begin(), xs.end(), 127u);
        std::fill(w1.begin(), w1.end(), 0); std::fill(w3.begin(), w3.end(), 0); std::fill(w2.begin(), w2.end(), 0);
        for (int32_t t = 0; t < max_t; ++t) {
          xf[static_cast<size_t>(t) * He + 0] = 0x38u; xs[static_cast<size_t>(t) * hbe + 0] = 200u;
          xf[static_cast<size_t>(t) * He + 32] = 0x38u; xs[static_cast<size_t>(t) * hbe + 1] = 172u;
          xf[static_cast<size_t>(t) * He + (hbe - 1) * 32] = 0x38u; xs[static_cast<size_t>(t) * hbe + (hbe - 1)] = 200u;
        }
        for (int32_t r = 0; r < Ie; ++r) {
          set_fp4(w1.data(), r, 0, He, 0x2); s1[static_cast<size_t>(r) * hbe + 0] = 194u;
          set_fp4(w1.data(), r, 32, He, 0x2); s1[static_cast<size_t>(r) * hbe + 1] = 172u;
          set_fp4(w1.data(), r, (hbe - 1) * 32, He, 0xA); s1[static_cast<size_t>(r) * hbe + (hbe - 1)] = 194u;
          set_fp4(w3.data(), r, 32, He, 0x2); s3[static_cast<size_t>(r) * hbe + 1] = 127 - 45;
        }
        for (int32_t r = 0; r < He; ++r) set_fp4(w2.data(), r, 0, Ie, 0x2);
      } else {
        /* Edge a_fp8 NaN bytes (0x7F/0xFF) + -0.0 (0x80) + unbalanced group counts */
        std::mt19937 erng(9911u + static_cast<uint32_t>(He));
        static const uint8_t kF8[8] = {0x00u, 0x80u, 0x01u, 0x81u, 0x7Eu, 0xFEu, 0x7Fu, 0xFFu};
        static const uint8_t kSc[6] = {0u, 1u, 120u, 127u, 134u, 255u};
        for (auto& b : xf) b = kF8[erng() & 7u];
        for (auto& b : xs) b = kSc[erng() % 6u];
        for (auto& b : w1) b = static_cast<uint8_t>(erng() & 0xFFu);
        for (auto& b : w3) b = static_cast<uint8_t>(erng() & 0xFFu);
        for (auto& b : w2) b = static_cast<uint8_t>(erng() & 0xFFu);
        for (auto& b : s1) b = kSc[erng() % 6u];
        for (auto& b : s3) b = kSc[erng() % 6u];
        for (auto& b : s2) b = kSc[erng() % 6u];
      }
      void* d_xf = alloc_h2d_zero(xf.data(), xf.size());
      void* d_xs = alloc_h2d_zero(xs.data(), xs.size());
      void* d_w1 = alloc_h2d_zero(w1.data(), w1.size()); void* d_s1 = alloc_h2d_zero(s1.data(), s1.size());
      void* d_w3 = alloc_h2d_zero(w3.data(), w3.size()); void* d_s3 = alloc_h2d_zero(s3.data(), s3.size());
      void* d_w2 = alloc_h2d_zero(w2.data(), w2.size()); void* d_s2 = alloc_h2d_zero(s2.data(), s2.size());
      const LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
      std::vector<LoomMxfp4ExpertPtrs> eps(static_cast<size_t>(nge), ep);
      std::vector<int32_t> toks(static_cast<size_t>(na)), slots(static_cast<size_t>(na)), eids(static_cast<size_t>(na));
      std::vector<float> wts(static_cast<size_t>(na), 1.0f);
      int32_t cur = 0;
      for (int32_t g = 0; g < nge; ++g) {
        for (int32_t t = 0; t < g_cnts[static_cast<size_t>(g)]; ++t) {
          toks[static_cast<size_t>(cur)] = t; slots[static_cast<size_t>(cur)] = cur;
          eids[static_cast<size_t>(cur)] = g; wts[static_cast<size_t>(cur)] = (t & 1) ? 0.75f : 1.0f;
          ++cur;
        }
      }
      void* d_mbf = alloc_h2d_zero(nullptr, static_cast<size_t>(na) * Ie * 2);
      void* d_mf8 = alloc_h2d_zero(nullptr, static_cast<size_t>(na) * Ie);
      void* d_msc = alloc_h2d_zero(nullptr, static_cast<size_t>(na) * ibe);
      void* d_out = alloc_h2d_zero(nullptr, static_cast<size_t>(na) * He * 2);
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = nge, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = na, .hidden_dim = He, .inter_dim = Ie, .swiglu_limit = lim, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out}) == 0);
      std::vector<uint16_t> ho(static_cast<size_t>(na) * He, 0xFFFFu);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho.data(), d_out, ho.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      int diffs = 0;
      for (int32_t a = 0; a < na; ++a) {
        std::vector<uint16_t> co(static_cast<size_t>(He), 0xEEEEu);
        LoomCpuMxfp4RoutedExpertTask ct{
            w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
            xf.data() + static_cast<size_t>(toks[static_cast<size_t>(a)]) * He,
            xs.data() + static_cast<size_t>(toks[static_cast<size_t>(a)]) * hbe,
            &wts[static_cast<size_t>(a)], co.data(), 1, He, Ie, lim};
        EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool_g, &ct, 1) == 0);
        for (int32_t d = 0; d < He; ++d) {
          if (ho[static_cast<size_t>(a) * He + static_cast<size_t>(d)] != co[static_cast<size_t>(d)]) ++diffs;
        }
      }
      if (diffs != 0) {
        std::fprintf(stderr, "  Edge strict parity mismatch [%s]: diffs=%d\n", ename, diffs);
      }
      EXPECT_TRUE(diffs == 0);
      loom_cuda_free(d_xf); loom_cuda_free(d_xs);
      loom_cuda_free(d_w1); loom_cuda_free(d_s1);
      loom_cuda_free(d_w3); loom_cuda_free(d_s3);
      loom_cuda_free(d_w2); loom_cuda_free(d_s2);
      loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
    };
    run_edge_moe("ue8m0_254x254_mixed_nan_ng1", 32, 32, {1}, 10.0f, 0);
    run_edge_moe("ue8m0_254x254_mixed_nan_ng2", 32, 32, {2, 1}, 10.0f, 0);
    run_edge_moe("ue8m0_254x254_pos_inf_nolim", 32, 32, {1, 2}, 0.0f, 1);
    run_edge_moe("f32_ovf_cancel_288x64_unbal", 288, 64, {1, 4, 2}, 0.0f, 2);
    run_edge_moe("min_32x32_nan_fp8_unbal", 32, 32, {5, 1, 2, 3, 4}, 10.0f, 3);
    run_edge_moe("tail_288x288_nan_fp8_unbal", 288, 288, {5, 1, 2, 3, 4}, 10.0f, 3);
    loom_cpu_pool_destroy(pool_g);
    const int fail_delta_g = g_failures - fail_before_g;
    std::printf("  Edge strict parity (65536-BF16 quant, 254x254 NaN/Inf, 32x32/288x288, unbal, +2^140 cancel): %s\n",
                (fail_delta_g == 0 ? "PASS" : "FAIL"));
  }
}

void test_cuda_dsv41_suite() {
  LoomCudaDeviceInfo info{};
  if (loom_device_backend_kind() != LOOM_DEVICE_BACKEND_CUDA ||
      loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    g_dsv41_gpu_skipped = true;
    std::printf("[SKIP] test_dsv41_ops: CUDA GPU unavailable (backend=%d); skipping SM120 GPU DSV4.1 kernel tests.\n",
                loom_device_backend_kind());
    return;
  }

  void* stream = nullptr;
  EXPECT_TRUE(loom_cuda_stream_create(&stream) == 0);

  auto alloc_h2d = [&](const void* src, size_t bytes) -> void* {
    void* d = nullptr;
    EXPECT_TRUE(loom_cuda_malloc(&d, bytes) == 0);
    if (src && bytes > 0) EXPECT_TRUE(loom_cuda_memcpy_h2d(stream, d, src, bytes) == 0);
    return d;
  };

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> sc_dist(123, 130);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  /* --- Test 2: MXFP8 Act Quant (GPU == CPU 0-ULP bit-exact!) + 32x32 GEMM (0-ULP M-invariance!) --- */
  {
    std::printf("[Test 2] SM120 MXFP8 act_quant + 32x32-UE8M0 GEMM + M=1 vs M=6 vs M=17 0-ULP invariance\n");
    const int32_t M = 17, N = 256, K = 512;
    std::vector<uint16_t> a_bf16(M * K);
    for (auto& v : a_bf16) v = f32_to_bf16(dist(rng));

    std::vector<uint8_t> cpu_fp8(M * K), cpu_sc(M * (K / 32));
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(a_bf16.data(), M, K, cpu_fp8.data(), cpu_sc.data()) == 0);

    void* d_a_bf16 = alloc_h2d(a_bf16.data(), a_bf16.size() * 2);
    void* d_a_fp8 = alloc_h2d(nullptr, M * K);
    void* d_a_sc = alloc_h2d(nullptr, M * (K / 32));
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_mxfp8(stream, d_a_bf16, M, K, d_a_fp8, d_a_sc) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<uint8_t> gpu_fp8(M * K), gpu_sc(M * (K / 32));
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_fp8.data(), d_a_fp8, gpu_fp8.size()) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_sc.data(), d_a_sc, gpu_sc.size()) == 0);
    loom_cuda_stream_sync(stream);

    int sc_mismatch = 0, fp8_mismatch = 0;
    for (size_t i = 0; i < cpu_sc.size(); ++i) if (cpu_sc[i] != gpu_sc[i]) ++sc_mismatch;
    for (size_t i = 0; i < cpu_fp8.size(); ++i) if (cpu_fp8[i] != gpu_fp8[i]) ++fp8_mismatch;
    EXPECT_TRUE(sc_mismatch == 0);
    EXPECT_TRUE(fp8_mismatch == 0);

    /* Non-uniform 32x32 UE8M0 weight scales across ALL rows and ALL K-blocks! */
    std::vector<uint8_t> b_fp8(N * K), b_sc((N / 32) * (K / 32));
    for (auto& b : b_fp8) {
      uint8_t v = static_cast<uint8_t>(byte_dist(rng));
      if (v == 0x7F || v == 0xFF) v = 0x38;
      b = v;
    }
    for (auto& s : b_sc) s = static_cast<uint8_t>(sc_dist(rng));

    void* d_b_fp8 = alloc_h2d(b_fp8.data(), b_fp8.size());
    void* d_b_sc = alloc_h2d(b_sc.data(), b_sc.size());
    void* d_out_17 = alloc_h2d(nullptr, M * N * 2);
    void* d_out_6 = alloc_h2d(nullptr, 6 * N * 2);
    void* d_out_1 = alloc_h2d(nullptr, 1 * N * 2);

    EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, d_a_fp8, d_a_sc, d_b_fp8, d_b_sc, M, N, K, 0.0f, d_out_17) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, d_a_fp8, d_a_sc, d_b_fp8, d_b_sc, 6, N, K, 0.0f, d_out_6) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, d_a_fp8, d_a_sc, d_b_fp8, d_b_sc, 1, N, K, 0.0f, d_out_1) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<uint16_t> out17(M * N), out6(6 * N), out1(N);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, out17.data(), d_out_17, out17.size() * 2) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, out6.data(), d_out_6, out6.size() * 2) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, out1.data(), d_out_1, out1.size() * 2) == 0);
    loom_cuda_stream_sync(stream);

    /* Exact FP32 reference check */
    float max_rel = 0.0f;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int bk = 0; bk < K / 32; ++bk) {
          float bsum = 0.0f;
          for (int j = 0; j < 32; ++j) {
            bsum += fp8_e4m3_to_f32(gpu_fp8[m * K + bk * 32 + j]) * fp8_e4m3_to_f32(b_fp8[n * K + bk * 32 + j]);
          }
          acc += bsum * ue8m0_to_f32(gpu_sc[m * (K / 32) + bk]) * ue8m0_to_f32(b_sc[(n / 32) * (K / 32) + bk]);
        }
        float g = bf16_to_f32(out17[m * N + n]);
        max_rel = std::max(max_rel, std::fabs(g - acc) / std::max(1.0f, std::fabs(acc)));
      }
    }
    int diff_1_6 = 0, diff_6_17 = 0;
    for (int i = 0; i < N; ++i) if (out1[i] != out6[i]) ++diff_1_6;
    for (int i = 0; i < 6 * N; ++i) if (out6[i] != out17[i]) ++diff_6_17;
    std::printf("  FP8 32x32 GEMM max_rel=%.6g | M1 vs M6 diffs=%d | M6 vs M17 diffs=%d\n",
                max_rel, diff_1_6, diff_6_17);
    EXPECT_TRUE(max_rel < 1e-2f);
    EXPECT_TRUE(diff_1_6 == 0);
    EXPECT_TRUE(diff_6_17 == 0);

    loom_cuda_free(d_a_bf16); loom_cuda_free(d_a_fp8); loom_cuda_free(d_a_sc);
    loom_cuda_free(d_b_fp8); loom_cuda_free(d_b_sc);
    loom_cuda_free(d_out_17); loom_cuda_free(d_out_6); loom_cuda_free(d_out_1);

    /* Also verify kSplitK=8 (small N <= 2560, K >= 2048: wkv/wq_a/shared_w1) M=1 vs M=6 vs M=17 0-ULP! */
    {
      const int32_t M8 = 17, N8 = 512, K8 = 2048;
      std::vector<uint8_t> af8(M8 * K8), asc8(M8 * (K8 / 32)), bf8(N8 * K8), bsc8((N8 / 32) * (K8 / 32));
      for (auto& b : af8) { uint8_t v = static_cast<uint8_t>(byte_dist(rng)); b = (v == 0x7F || v == 0xFF) ? 0x38 : v; }
      for (auto& b : bf8) { uint8_t v = static_cast<uint8_t>(byte_dist(rng)); b = (v == 0x7F || v == 0xFF) ? 0x38 : v; }
      for (auto& s : asc8) s = static_cast<uint8_t>(sc_dist(rng));
      for (auto& s : bsc8) s = static_cast<uint8_t>(sc_dist(rng));
      void *da8 = alloc_h2d(af8.data(), af8.size()), *das8 = alloc_h2d(asc8.data(), asc8.size());
      void *db8 = alloc_h2d(bf8.data(), bf8.size()), *dbs8 = alloc_h2d(bsc8.data(), bsc8.size());
      void *do17 = alloc_h2d(nullptr, M8 * N8 * 2), *do6 = alloc_h2d(nullptr, 6 * N8 * 2), *do1 = alloc_h2d(nullptr, N8 * 2);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, da8, das8, db8, dbs8, M8, N8, K8, 0.0f, do17) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, da8, das8, db8, dbs8, 6, N8, K8, 0.0f, do6) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, da8, das8, db8, dbs8, 1, N8, K8, 0.0f, do1) == 0);
      std::vector<uint16_t> h17(M8 * N8), h6(6 * N8), h1(N8);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h17.data(), do17, h17.size() * 2) == 0);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h6.data(), do6, h6.size() * 2) == 0);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h1.data(), do1, h1.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      for (int i = 0; i < N8; ++i) EXPECT_TRUE(h1[i] == h6[i]);
      for (int i = 0; i < 6 * N8; ++i) EXPECT_TRUE(h6[i] == h17[i]);
      loom_cuda_free(da8); loom_cuda_free(das8); loom_cuda_free(db8); loom_cuda_free(dbs8);
      loom_cuda_free(do17); loom_cuda_free(do6); loom_cuda_free(do1);
    }
  }

  /* --- Test 3: GPU SM120 MXFP4 MoE vs CPU Zen 5 AVX-512 MXFP4 MoE 0-ULP Bit-Exact Parity --- */
  {
    std::printf("[Test 3] GPU SM120 MXFP4 MoE vs CPU Zen5 AVX-512 MXFP4 MoE 0-ULP parity (H=5120, I=2304)\n");
    const int32_t T = 4, H = 5120, I = 2304, top_k = 2;
    std::vector<uint16_t> x_bf16(T * H);
    for (auto& v : x_bf16) v = f32_to_bf16(dist(rng));
    std::vector<uint8_t> x_fp8(T * H), x_sc(T * (H / 32));
    EXPECT_TRUE(loom_cpu_quantize_bf16_to_mxfp8(x_bf16.data(), T, H, x_fp8.data(), x_sc.data()) == 0);

    std::vector<uint8_t> w1(static_cast<size_t>(I) * (H / 2)), s1(static_cast<size_t>(I) * (H / 32));
    std::vector<uint8_t> w3(static_cast<size_t>(I) * (H / 2)), s3(static_cast<size_t>(I) * (H / 32));
    std::vector<uint8_t> w2(static_cast<size_t>(H) * (I / 2)), s2(static_cast<size_t>(H) * (I / 32));
    for (auto& b : w1) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : w3) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : w2) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : s1) b = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : s3) b = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : s2) b = static_cast<uint8_t>(sc_dist(rng));

    std::vector<float> rw = {0.4f, 0.7f, 0.5f, 0.9f};
    std::vector<uint16_t> cpu_out(T * H, 0);
    LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
    LoomCpuMxfp4RoutedExpertTask ctask{w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data(),
                                       x_fp8.data(), x_sc.data(), rw.data(), cpu_out.data(), T, H, I, 10.0f};
    EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(pool, &ctask, 1) == 0);
    loom_cpu_pool_destroy(pool);

    void* d_xf = alloc_h2d(x_fp8.data(), x_fp8.size());
    void* d_xs = alloc_h2d(x_sc.data(), x_sc.size());
    void* d_w1 = alloc_h2d(w1.data(), w1.size()); void* d_s1 = alloc_h2d(s1.data(), s1.size());
    void* d_w3 = alloc_h2d(w3.data(), w3.size()); void* d_s3 = alloc_h2d(s3.data(), s3.size());
    void* d_w2 = alloc_h2d(w2.data(), w2.size()); void* d_s2 = alloc_h2d(s2.data(), s2.size());
    void* d_mid_bf = alloc_h2d(nullptr, static_cast<size_t>(T) * I * 2);
    void* d_mid_f8 = alloc_h2d(nullptr, static_cast<size_t>(T) * I);
    void* d_mid_sc = alloc_h2d(nullptr, static_cast<size_t>(T) * (I / 32));
    void* d_slots = alloc_h2d(nullptr, static_cast<size_t>(T) * top_k * H * 2);

    LoomMxfp4ExpertPtrs ep{d_w1, d_s1, d_w3, d_s3, d_w2, d_s2};
    int32_t atok[4] = {0, 1, 2, 3};
    int32_t aslot[4] = {0, 2, 4, 6};
    int32_t aeid[4] = {0, 0, 0, 0};
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 4, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots}) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<uint16_t> gpu_slots(static_cast<size_t>(T) * top_k * H);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_slots.data(), d_slots, gpu_slots.size() * 2) == 0);
    loom_cuda_stream_sync(stream);

    /* Also check T=1 vs T=4 0-ULP M-invariance on SM120 TC MXFP4 MoE! */
    void* d_slots_t1 = alloc_h2d(nullptr, static_cast<size_t>(top_k) * H * 2);
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 1, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots_t1}) == 0);
    loom_cuda_stream_sync(stream);
    std::vector<uint16_t> gpu_slots_t1(static_cast<size_t>(top_k) * H);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_slots_t1.data(), d_slots_t1, gpu_slots_t1.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    int m_inv_diff = 0;
    for (int d = 0; d < H; ++d) {
      if (gpu_slots_t1[d] != gpu_slots[d]) ++m_inv_diff;
    }

    float max_rel = 0.0f;
    int bit_mismatch = 0;
    for (int t = 0; t < T; ++t) {
      for (int d = 0; d < H; ++d) {
        const uint16_t gb = gpu_slots[(t * top_k + 0) * H + d];
        const uint16_t cb = cpu_out[t * H + d];
        if (gb != cb) ++bit_mismatch;
        float g = bf16_to_f32(gb);
        float c = bf16_to_f32(cb);
        max_rel = std::max(max_rel, std::fabs(g - c) / std::max(1.0f, std::fabs(c)));
      }
    }
    std::printf("  GPU SM120 TC vs CPU MXFP4 MoE max_rel=%.6g | bf16_bit_mismatch=%d / %d | T1 vs T4 diffs=%d\n",
                max_rel, bit_mismatch, T * H, m_inv_diff);
    EXPECT_TRUE(max_rel < 1e-2f);
    EXPECT_TRUE(m_inv_diff == 0);

    /* Benchmark SM120 TC vs Strict 0-ULP Double-Single mode on the exact same expert! */
    auto bench_moe = [&](uint32_t moe_flags, int iters) -> double {
      for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = moe_flags, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 4, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots}) == 0);
      }
      loom_cuda_stream_sync(stream);
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = moe_flags, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 4, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots}) == 0);
      }
      loom_cuda_stream_sync(stream);
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    const double tc_ms = bench_moe(LOOM_MOE_FLAG_NONE, 50);

    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &ep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 4, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots}) == 0);
    loom_cuda_stream_sync(stream);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_slots.data(), d_slots, gpu_slots.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    int strict_mismatch = 0;
    float strict_rel = 0.0f;
    for (int t = 0; t < T; ++t) {
      for (int d = 0; d < H; ++d) {
        const uint16_t gb = gpu_slots[(t * top_k + 0) * H + d];
        const uint16_t cb = cpu_out[t * H + d];
        if (gb != cb) ++strict_mismatch;
        strict_rel = std::max(strict_rel, std::fabs(bf16_to_f32(gb) - bf16_to_f32(cb)) /
                                              std::max(1.0f, std::fabs(bf16_to_f32(cb))));
      }
    }
    const double strict_ms = bench_moe(LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, 30);
    const double expert_mb = static_cast<double>(w1.size() + s1.size() + w3.size() + s3.size() + w2.size() + s2.size()) / 1e6;
    std::printf("  SM120 TC=%.3f ms (%.1f GB/s) vs Strict 0-ULP=%.3f ms (%.1f GB/s, %.2fx) | Strict mismatch=%d/%d\n",
                tc_ms, expert_mb / tc_ms, strict_ms, expert_mb / strict_ms,
                strict_ms / std::max(tc_ms, 1e-6), strict_mismatch, T * H);
    EXPECT_TRUE(strict_mismatch == 0);
    EXPECT_TRUE(strict_rel == 0.0f);

    /* Cross-ng 0-ULP invariance: ng=1 (kRW=1,kSK=4 unfused) == ng=2 (kSK=2 fused) == ng=5 (kSK=1 fused) == CPU! */
    for (int ng_test : {2, 5}) {
      std::vector<LoomMxfp4ExpertPtrs> eps_ng(static_cast<size_t>(ng_test), ep);
      const int32_t na_ng = ng_test * T;
      std::vector<int32_t> t_ng(static_cast<size_t>(na_ng)), s_ng(static_cast<size_t>(na_ng)), e_ng(static_cast<size_t>(na_ng));
      std::vector<float> w_ng(static_cast<size_t>(na_ng));
      for (int g = 0; g < ng_test; ++g) {
        for (int t = 0; t < T; ++t) {
          const int a = g * T + t;
          t_ng[a] = t; s_ng[a] = a; e_ng[a] = g; w_ng[a] = rw[t];
        }
      }
      void* dm_bf = alloc_h2d(nullptr, static_cast<size_t>(na_ng) * I * 2);
      void* dm_f8 = alloc_h2d(nullptr, static_cast<size_t>(na_ng) * I);
      void* dm_sc = alloc_h2d(nullptr, static_cast<size_t>(na_ng) * (I / 32));
      void* do_ng = alloc_h2d(nullptr, static_cast<size_t>(na_ng) * H * 2);
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps_ng.data(), .num_experts = ng_test, .assign_toks = t_ng.data(), .assign_slots = s_ng.data(), .assign_eids = e_ng.data(), .assign_weights = w_ng.data(), .num_assigns = na_ng, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = dm_bf, .mid_q = dm_f8, .mid_scale = dm_sc, .out_slots_bf16 = do_ng}) == 0);
      std::vector<uint16_t> ho_ng(static_cast<size_t>(na_ng) * H);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ho_ng.data(), do_ng, ho_ng.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      int ng_diffs = 0;
      for (int g = 0; g < ng_test; ++g) {
        for (int t = 0; t < T; ++t) {
          for (int d = 0; d < H; ++d) {
            if (ho_ng[static_cast<size_t>(g * T + t) * H + d] != cpu_out[static_cast<size_t>(t) * H + d]) ++ng_diffs;
          }
        }
      }
      EXPECT_TRUE(ng_diffs == 0);
      loom_cuda_free(dm_bf); loom_cuda_free(dm_f8); loom_cuda_free(dm_sc); loom_cuda_free(do_ng);
    }

    /* Adversarial wide-scale dynamic range (2^30 span across K-blocks) 0-ULP parity check vs Zen 5 CPU FP64! */
    {
      std::uniform_int_distribution<int> wide_sc(112, 142);
      std::vector<uint8_t> ws1(s1.size()), ws3(s3.size()), ws2(s2.size());
      for (auto& b : ws1) b = static_cast<uint8_t>(wide_sc(rng));
      for (auto& b : ws3) b = static_cast<uint8_t>(wide_sc(rng));
      for (auto& b : ws2) b = static_cast<uint8_t>(wide_sc(rng));
      std::vector<uint16_t> wcpu_out(T * H, 0);
      LoomCpuPoolHandle wpool = loom_cpu_pool_create(nullptr, 4, 500);
      LoomCpuMxfp4RoutedExpertTask wctask{w1.data(), ws1.data(), w3.data(), ws3.data(), w2.data(), ws2.data(),
                                          x_fp8.data(), x_sc.data(), rw.data(), wcpu_out.data(), T, H, I, 10.0f};
      EXPECT_TRUE(loom_cpu_run_mxfp4_routed_moe_experts(wpool, &wctask, 1) == 0);
      loom_cpu_pool_destroy(wpool);
      void* d_ws1 = alloc_h2d(ws1.data(), ws1.size());
      void* d_ws3 = alloc_h2d(ws3.data(), ws3.size());
      void* d_ws2 = alloc_h2d(ws2.data(), ws2.size());
      LoomMxfp4ExpertPtrs wep{d_w1, d_ws1, d_w3, d_ws3, d_w2, d_ws2};
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = &wep, .num_experts = 1, .assign_toks = atok, .assign_slots = aslot, .assign_eids = aeid, .assign_weights = rw.data(), .num_assigns = 4, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mid_bf, .mid_q = d_mid_f8, .mid_scale = d_mid_sc, .out_slots_bf16 = d_slots}) == 0);
      loom_cuda_stream_sync(stream);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, gpu_slots.data(), d_slots, gpu_slots.size() * 2) == 0);
      loom_cuda_stream_sync(stream);
      int wide_mismatch = 0;
      for (int t = 0; t < T; ++t) {
        for (int d = 0; d < H; ++d) {
          if (gpu_slots[(t * top_k + 0) * H + d] != wcpu_out[t * H + d]) ++wide_mismatch;
        }
      }
      std::printf("  Adversarial 2^30-scale Strict 0-ULP mismatch=%d/%d\n", wide_mismatch, T * H);
      EXPECT_TRUE(wide_mismatch == 0);
      loom_cuda_free(d_ws1); loom_cuda_free(d_ws3); loom_cuda_free(d_ws2);
    }

    loom_cuda_free(d_slots_t1);

    loom_cuda_free(d_xf); loom_cuda_free(d_xs);
    loom_cuda_free(d_w1); loom_cuda_free(d_s1);
    loom_cuda_free(d_w3); loom_cuda_free(d_s3);
    loom_cuda_free(d_w2); loom_cuda_free(d_s2);
    loom_cuda_free(d_mid_bf); loom_cuda_free(d_mid_f8); loom_cuda_free(d_mid_sc); loom_cuda_free(d_slots);
  }

  /* --- Test 4: mHC Sinkhorn + Pre/Post + Tail Complex RoPE (+ Inverse Identity) --- */
  {
    std::printf("[Test 4] mHC Sinkhorn-Knopp (doubly stochastic) + hc_post transpose + Tail Complex RoPE round-trip\n");
    const int32_t T = 3, HC = 4, D = 128;
    const int32_t mix_hc = (2 + HC) * HC;
    std::vector<uint16_t> x(T * HC * D), sub(T * D);
    for (auto& v : x) v = f32_to_bf16(dist(rng));
    for (auto& v : sub) v = f32_to_bf16(dist(rng));
    std::vector<float> hc_fn(mix_hc * HC * D), hc_sc = {0.5f, 0.5f, 0.5f}, hc_base(mix_hc);
    for (auto& v : hc_fn) v = dist(rng) * 0.05f;
    for (auto& v : hc_base) v = dist(rng) * 0.1f;

    void* d_x = alloc_h2d(x.data(), x.size() * 2);
    void* d_sub = alloc_h2d(sub.data(), sub.size() * 2);
    void* d_fn = alloc_h2d(hc_fn.data(), hc_fn.size() * 4);
    void* d_sc = alloc_h2d(hc_sc.data(), 12);
    void* d_bs = alloc_h2d(hc_base.data(), hc_base.size() * 4);
    void* d_mx = alloc_h2d(nullptr, T * mix_hc * 4);
    void* d_pre = alloc_h2d(nullptr, T * HC * 4);
    void* d_post = alloc_h2d(nullptr, T * HC * 4);
    void* d_comb = alloc_h2d(nullptr, T * HC * HC * 4);
    void* d_out = alloc_h2d(nullptr, T * HC * D * 2);

    EXPECT_TRUE(loom_dev_get_ext_dsv41()->hc_mixes(stream, d_x, static_cast<float*>(d_fn), static_cast<float*>(d_sc), static_cast<float*>(d_bs), T, HC, D, 1e-20f, 20, 1e-6f, static_cast<float*>(d_mx), static_cast<float*>(d_pre), static_cast<float*>(d_post), static_cast<float*>(d_comb)) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->hc_post_bf16(stream, d_sub, d_x, static_cast<float*>(d_post), static_cast<float*>(d_comb), T, HC, D, d_out) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<float> comb(T * HC * HC), post(T * HC);
    std::vector<uint16_t> out_x(T * HC * D);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, comb.data(), d_comb, comb.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, post.data(), d_post, post.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, out_x.data(), d_out, out_x.size() * 2) == 0);
    loom_cuda_stream_sync(stream);

    /* Check comb is doubly stochastic (rows & cols sum to ~1.0) AND verify hc_post uses comb[t, j, i]! */
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < HC; ++i) {
        float rs = 0.0f, cs = 0.0f;
        for (int j = 0; j < HC; ++j) {
          rs += comb[(t * HC + i) * HC + j];
          cs += comb[(t * HC + j) * HC + i];
        }
        EXPECT_TRUE(std::fabs(rs - 1.0f) < 1e-4f);
        EXPECT_TRUE(std::fabs(cs - 1.0f) < 1e-4f);
        for (int d = 0; d < D; ++d) {
          float ref = post[t * HC + i] * bf16_to_f32(sub[t * D + d]);
          for (int j = 0; j < HC; ++j) {
            ref += comb[(t * HC + j) * HC + i] * bf16_to_f32(x[(t * HC + j) * D + d]);
          }
          EXPECT_TRUE(std::fabs(bf16_to_f32(out_x[(t * HC + i) * D + d]) - ref) < 3e-2f);
        }
      }
    }

    /* Tail Complex RoPE forward -> inverse round-trip identity! */
    std::vector<float> cos_t(16 * 32), sin_t(16 * 32);
    for (int p = 0; p < 16; ++p) {
      for (int i = 0; i < 32; ++i) {
        float ang = static_cast<float>(p) / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
        cos_t[p * 32 + i] = std::cos(ang);
        sin_t[p * 32 + i] = std::sin(ang);
      }
    }
    int32_t pos_h[3] = {2, 5, 11};
    void* d_pos = alloc_h2d(pos_h, 12);
    void* d_cos = alloc_h2d(cos_t.data(), cos_t.size() * 4);
    void* d_sin = alloc_h2d(sin_t.data(), sin_t.size() * 4);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->rope_tail_complex_bf16(stream, d_x, static_cast<int32_t*>(d_pos), T, HC, D, 64, static_cast<float*>(d_cos), static_cast<float*>(d_sin), 0) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->rope_tail_complex_bf16(stream, d_x, static_cast<int32_t*>(d_pos), T, HC, D, 64, static_cast<float*>(d_cos), static_cast<float*>(d_sin), 1) == 0);
    loom_cuda_stream_sync(stream);
    std::vector<uint16_t> x_rt(T * HC * D);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, x_rt.data(), d_x, x_rt.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    float max_rt_err = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
      max_rt_err = std::max(max_rt_err, std::fabs(bf16_to_f32(x[i]) - bf16_to_f32(x_rt[i])));
    }
    std::printf("  mHC Sinkhorn+Post OK | Tail Complex RoPE fwd+inv roundtrip max_err=%.6g\n", max_rt_err);
    EXPECT_TRUE(max_rt_err < 3e-2f);

    loom_cuda_free(d_x); loom_cuda_free(d_sub); loom_cuda_free(d_fn); loom_cuda_free(d_sc);
    loom_cuda_free(d_bs); loom_cuda_free(d_mx); loom_cuda_free(d_pre); loom_cuda_free(d_post);
    loom_cuda_free(d_comb); loom_cuda_free(d_out); loom_cuda_free(d_pos); loom_cuda_free(d_cos); loom_cuda_free(d_sin);
  }

  /* --- Test 5: CSA2 Sparse Attention + attn_sink vs exact FP32 FlashAttention --- */
  {
    std::printf("[Test 5] CSA2 Unified Sparse Attention (window + staged new + compressed + attn_sink)\n");
    const int32_t T = 2, H = 8, D = 512, win_len = 8, new_len = 2, comp_len = 6;
    const int32_t win_k = 10, comp_k = 6;
    std::vector<uint16_t> q(T * H * D), kv_win(win_len * D), kv_new(new_len * D), kv_comp(comp_len * D);
    for (auto& v : q) v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& v : kv_win) v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& v : kv_new) v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& v : kv_comp) v = f32_to_bf16(dist(rng) * 0.5f);
    std::vector<float> sink(H);
    for (auto& v : sink) v = dist(rng);

    std::vector<int32_t> widx = {0, 1, 2, 3, 4, 5, 6, 7, 8, -1,
                                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int32_t> cidx = {0, 2, 4, -1, -1, -1,
                                 0, 1, 2, 3, 4, 5};

    void* d_q = alloc_h2d(q.data(), q.size() * 2);
    void* d_kw = alloc_h2d(kv_win.data(), kv_win.size() * 2);
    void* d_kn = alloc_h2d(kv_new.data(), kv_new.size() * 2);
    void* d_kc = alloc_h2d(kv_comp.data(), kv_comp.size() * 2);
    void* d_sk = alloc_h2d(sink.data(), sink.size() * 4);
    void* d_wi = alloc_h2d(widx.data(), widx.size() * 4);
    void* d_ci = alloc_h2d(cidx.data(), cidx.size() * 4);
    void* d_o = alloc_h2d(nullptr, T * H * D * 2);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->sparse_attn_bf16, stream, LoomDsv41SparseAttnDesc{.q_bf16 = d_q, .kv_win = d_kw, .win_len = win_len, .kv_new = d_kn, .kv_comp = d_kc, .attn_sink_f32 = static_cast<float*>(d_sk), .win_idxs_dev = static_cast<int32_t*>(d_wi), .win_k = win_k, .comp_idxs_dev = static_cast<int32_t*>(d_ci), .comp_k = comp_k, .num_tokens = T, .num_heads = H, .head_dim = D, .softmax_scale = scale, .out_bf16 = d_o}) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<uint16_t> out(T * H * D);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, out.data(), d_o, out.size() * 2) == 0);
    loom_cuda_stream_sync(stream);

    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) {
        std::vector<const uint16_t*> rows;
        for (int i = 0; i < win_k; ++i) {
          int idx = widx[t * win_k + i];
          if (idx >= 0) rows.push_back(idx < win_len ? &kv_win[idx * D] : &kv_new[(idx - win_len) * D]);
        }
        for (int i = 0; i < comp_k; ++i) {
          int idx = cidx[t * comp_k + i];
          if (idx >= 0) rows.push_back(&kv_comp[idx * D]);
        }
        std::vector<float> logits(rows.size());
        float mx = -1e30f;
        for (size_t r = 0; r < rows.size(); ++r) {
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) dot += bf16_to_f32(q[(t * H + h) * D + d]) * bf16_to_f32(rows[r][d]);
          logits[r] = dot * scale;
          mx = std::max(mx, logits[r]);
        }
        float sum = std::exp(sink[h] - mx);
        std::vector<float> acc(D, 0.0f);
        for (size_t r = 0; r < rows.size(); ++r) {
          float w = std::exp(logits[r] - mx);
          sum += w;
          for (int d = 0; d < D; ++d) acc[d] += w * bf16_to_f32(rows[r][d]);
        }
        for (int d = 0; d < D; ++d) {
          float ref = acc[d] / sum;
          float got = bf16_to_f32(out[(t * H + h) * D + d]);
          max_err = std::max(max_err, std::fabs(got - ref));
        }
      }
    }
    std::printf("  CSA2 SparseAttn max_abs_err=%.6g\n", max_err);
    EXPECT_TRUE(max_err < 5e-3f);

    loom_cuda_free(d_q); loom_cuda_free(d_kw); loom_cuda_free(d_kn); loom_cuda_free(d_kc);
    loom_cuda_free(d_sk); loom_cuda_free(d_wi); loom_cuda_free(d_ci); loom_cuda_free(d_o);
  }

  /* --- Test 6: CSA2 Indexer Top-K + Candidate Blocks + SqrtSoftplus Gate --- */
  {
    std::printf("[Test 6] CSA2 Indexer (ReLU 32-head + candidate blocks + sorted top-16) & SqrtSoftplus Gate\n");
    const int32_t T = 2, H = 32, D = 128, comp_tot = 40, topk = 16;
    std::vector<uint16_t> q(T * H * D), kc(comp_tot * D), w(T * H);
    for (auto& v : q) v = f32_to_bf16(dist(rng));
    for (auto& v : kc) v = f32_to_bf16(dist(rng));
    for (auto& v : w) v = f32_to_bf16(std::fabs(dist(rng)));

    void* d_q = alloc_h2d(q.data(), q.size() * 2);
    void* d_k = alloc_h2d(kc.data(), kc.size() * 2);
    void* d_w = alloc_h2d(w.data(), w.size() * 2);
    void* d_sc = alloc_h2d(nullptr, T * comp_tot * 4);
    void* d_cm = alloc_h2d(nullptr, T * comp_tot);
    void* d_tk = alloc_h2d(nullptr, T * topk * 4);

    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k, .weights_bf16 = d_w, .start_pos = 38, .num_tokens = T, .compress_ratio = 1, .compress_total = comp_tot, .index_n_heads = H, .index_head_dim = D, .index_topk = topk, .is_candidate_source = /*is_cand_src=*/1, .uses_candidates = /*uses_cand=*/0, .candidate_topk_blocks = /*cand_topk_blk=*/3, .candidate_block_size = /*cand_blk_sz=*/8, .scratch_scores_f32 = static_cast<float*>(d_sc), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm), .out_topk_idxs = static_cast<int32_t*>(d_tk)}) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<int32_t> tk(T * topk);
    std::vector<uint8_t> cm(T * comp_tot);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk.data(), d_tk, tk.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, cm.data(), d_cm, cm.size()) == 0);
    loom_cuda_stream_sync(stream);

    /* Verify strictly sorted ascending and valid indices < comp_len! */
    for (int t = 0; t < T; ++t) {
      int32_t comp_len = 38 + t + 1;
      for (int i = 0; i < topk; ++i) {
        EXPECT_TRUE(tk[t * topk + i] >= 0 && tk[t * topk + i] < comp_len);
        if (i > 0) EXPECT_TRUE(tk[t * topk + i] > tk[t * topk + i - 1]);
      }
      /* Verify newest partial block (comp_len - 1)/8 is pinned in candidate mask! */
      int32_t last_blk = (comp_len - 1) / 8;
      EXPECT_TRUE(cm[t * comp_tot + last_blk * 8] == 1u);
    }

    /* SqrtSoftplus Gate test */
    const int32_t E = 384, K_e = 6;
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = dist(rng) * 3.0f;
    for (auto& v : bias) v = dist(rng) * 0.2f;
    void* d_lg = alloc_h2d(logits.data(), logits.size() * 4);
    void* d_bs = alloc_h2d(bias.data(), bias.size() * 4);
    void* d_ids = alloc_h2d(nullptr, T * K_e * 4);
    void* d_wts = alloc_h2d(nullptr, T * K_e * 4);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->gate_sqrtsoftplus_topk(stream, static_cast<float*>(d_lg), static_cast<float*>(d_bs), T, E, K_e, 1.0f, 1.5f, static_cast<int32_t*>(d_ids), static_cast<float*>(d_wts)) == 0);
    loom_cuda_stream_sync(stream);
    std::vector<int32_t> ids(T * K_e);
    std::vector<float> wts(T * K_e);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, ids.data(), d_ids, ids.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, wts.data(), d_wts, wts.size() * 4) == 0);
    loom_cuda_stream_sync(stream);
    for (int t = 0; t < T; ++t) {
      float sum = 0.0f;
      for (int k = 0; k < K_e; ++k) sum += wts[t * K_e + k];
      EXPECT_TRUE(std::fabs(sum - 1.5f) < 1e-4f);
    }

    loom_cuda_free(d_q); loom_cuda_free(d_k); loom_cuda_free(d_w);
    loom_cuda_free(d_sc); loom_cuda_free(d_cm); loom_cuda_free(d_tk);
    loom_cuda_free(d_lg); loom_cuda_free(d_bs); loom_cuda_free(d_ids); loom_cuda_free(d_wts);
  }

  /* --- Test 7: Official §2.4.4 True Packed KV (MXFP8 528B SWA + NVFP4 288B DSA + MXFP4 68B Idx = 890 B/tok) --- */
  {
    std::printf("[Test 7] Official §2.4.4 Packed KV (MXFP8 528B + NVFP4 288B + MXFP4 68B = 890 B/tok) 0-ULP Parity\n");
    EXPECT_TRUE(loom_dsv41_mxfp8_kv_row_bytes(512) == 528u);
    EXPECT_TRUE(loom_dsv41_nvfp4_kv_row_bytes(512) == 288u);
    EXPECT_TRUE(loom_dsv41_mxfp4_kv_row_bytes(128) == 68u);
    const size_t global_kv_bpt =
        3u * (loom_dsv41_nvfp4_kv_row_bytes(512) + loom_dsv41_mxfp4_kv_row_bytes(128)) / 2u +
        1u * (loom_dsv41_nvfp4_kv_row_bytes(512) + loom_dsv41_mxfp4_kv_row_bytes(128));
    EXPECT_TRUE(global_kv_bpt == 890u);

    auto run_packed_attn_case = [&](int32_t D, int32_t H, int32_t T, int32_t win_len, int32_t new_len, int32_t comp_len) {
      const int32_t win_k = 10, comp_k = 9;
      std::vector<uint16_t> q(T * H * D), kv_win(win_len * D), kv_new(new_len * D), kv_comp(comp_len * D);
      std::vector<float> sink(H);
      for (auto& v : q) v = f32_to_bf16(dist(rng) * 0.5f);
      for (auto& v : kv_win) v = f32_to_bf16(dist(rng) * 1.5f);
      for (auto& v : kv_new) v = f32_to_bf16(dist(rng) * 1.5f);
      for (auto& v : kv_comp) v = f32_to_bf16(dist(rng) * 1.5f);
      for (auto& v : sink) v = dist(rng) * 0.5f;

      std::vector<int32_t> widx(T * win_k, -1), cidx(T * comp_k, -1);
      for (int t = 0; t < T; ++t) {
        for (int i = 0; i < 6 + t; ++i) widx[t * win_k + i] = i; /* crosses win_len into kv_new! */
        for (int i = 0; i < 5 + t; ++i) cidx[t * comp_k + i] = i;
      }

      void* d_q = alloc_h2d(q.data(), q.size() * 2);
      void* d_kw_bf16 = alloc_h2d(kv_win.data(), kv_win.size() * 2);
      void* d_kn_bf16 = alloc_h2d(kv_new.data(), kv_new.size() * 2);
      void* d_kc_bf16 = alloc_h2d(kv_comp.data(), kv_comp.size() * 2);
      void* d_kw_mx8 = alloc_h2d(nullptr, static_cast<size_t>(win_len) * loom_dsv41_mxfp8_kv_row_bytes(D));
      void* d_kn_mx8 = alloc_h2d(nullptr, static_cast<size_t>(new_len) * loom_dsv41_mxfp8_kv_row_bytes(D));
      void* d_kc_nv4 = alloc_h2d(nullptr, static_cast<size_t>(comp_len) * loom_dsv41_nvfp4_kv_row_bytes(D));
      void* d_sk = alloc_h2d(sink.data(), sink.size() * 4);
      void* d_wi = alloc_h2d(widx.data(), widx.size() * 4);
      void* d_ci = alloc_h2d(cidx.data(), cidx.size() * 4);
      void* d_out_ref = alloc_h2d(nullptr, T * H * D * 2);
      void* d_out_pk = alloc_h2d(nullptr, T * H * D * 2);

      /* Pack directly from raw BF16 BEFORE in-place fake quant */
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp8_kv(stream, d_kw_bf16, win_len, D, d_kw_mx8) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp8_kv(stream, d_kn_bf16, new_len, D, d_kn_mx8) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_nvfp4_kv(stream, d_kc_bf16, comp_len, D, d_kc_nv4) == 0);

      /* Reference path: existing in-place fake quant (mode=0 SWA, mode=1 compress_kv) + BF16 sparse attn */
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_inplace_bf16(stream, d_kw_bf16, win_len, D, /*mode=*/0) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_inplace_bf16(stream, d_kn_bf16, new_len, D, /*mode=*/0) == 0);
      EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_inplace_bf16(stream, d_kc_bf16, comp_len, D, /*mode=*/1) == 0);

      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->sparse_attn_bf16, stream, LoomDsv41SparseAttnDesc{.q_bf16 = d_q, .kv_win = d_kw_bf16, .win_len = win_len, .kv_new = d_kn_bf16, .kv_comp = d_kc_bf16, .attn_sink_f32 = static_cast<float*>(d_sk), .win_idxs_dev = static_cast<int32_t*>(d_wi), .win_k = win_k, .comp_idxs_dev = static_cast<int32_t*>(d_ci), .comp_k = comp_k, .num_tokens = T, .num_heads = H, .head_dim = D, .softmax_scale = scale, .out_bf16 = d_out_ref}) == 0);
      EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->sparse_attn_packed, stream, LoomDsv41SparseAttnDesc{.q_bf16 = d_q, .kv_win = d_kw_mx8, .win_len = win_len, .kv_new = d_kn_mx8, .kv_comp = d_kc_nv4, .attn_sink_f32 = static_cast<float*>(d_sk), .win_idxs_dev = static_cast<int32_t*>(d_wi), .win_k = win_k, .comp_idxs_dev = static_cast<int32_t*>(d_ci), .comp_k = comp_k, .num_tokens = T, .num_heads = H, .head_dim = D, .softmax_scale = scale, .out_bf16 = d_out_pk}) == 0);
      loom_cuda_stream_sync(stream);

      std::vector<uint16_t> h_ref(T * H * D), h_pk(T * H * D);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h_ref.data(), d_out_ref, h_ref.size() * 2) == 0);
      EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h_pk.data(), d_out_pk, h_pk.size() * 2) == 0);
      loom_cuda_stream_sync(stream);

      int bit_diffs = 0;
      for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_ref[i] != h_pk[i]) ++bit_diffs;
      }
      std::printf("  SparseAttn Packed(MXFP8+NVFP4) vs FakeQuant BF16 (D=%d H=%d): bit_diffs=%d\n", D, H, bit_diffs);
      EXPECT_TRUE(bit_diffs == 0);

      loom_cuda_free(d_q); loom_cuda_free(d_kw_bf16); loom_cuda_free(d_kn_bf16); loom_cuda_free(d_kc_bf16);
      loom_cuda_free(d_kw_mx8); loom_cuda_free(d_kn_mx8); loom_cuda_free(d_kc_nv4);
      loom_cuda_free(d_sk); loom_cuda_free(d_wi); loom_cuda_free(d_ci);
      loom_cuda_free(d_out_ref); loom_cuda_free(d_out_pk);
    };

    run_packed_attn_case(512, 8, 3, 7, 3, 9);
    run_packed_attn_case(64, 4, 2, 7, 3, 9);

    /* Indexer packed MXFP4 (68 B/slot) + devpos scatter vs BF16 fake-quant reference (0-ULP bit-exact!) */
    const int32_t T = 2, H = 32, ID = 128, comp_tot = 40, topk = 16;
    std::vector<uint16_t> q(T * H * ID), kc(comp_tot * ID), w(T * H);
    for (auto& v : q) v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto& v : kc) v = f32_to_bf16(dist(rng) * 1.5f);
    for (auto& v : w) v = f32_to_bf16(std::fabs(dist(rng)));

    void* d_q = alloc_h2d(q.data(), q.size() * 2);
    void* d_k_bf16 = alloc_h2d(kc.data(), kc.size() * 2);
    void* d_k_mx4 = alloc_h2d(nullptr, static_cast<size_t>(comp_tot) * loom_dsv41_mxfp4_kv_row_bytes(ID));
    void* d_w = alloc_h2d(w.data(), w.size() * 2);
    void* d_sc_ref = alloc_h2d(nullptr, T * comp_tot * 4);
    void* d_sc_pk = alloc_h2d(nullptr, T * comp_tot * 4);
    void* d_sc_dp = alloc_h2d(nullptr, T * comp_tot * 4);
    void* d_cm_ref = alloc_h2d(nullptr, T * comp_tot);
    void* d_cm_pk = alloc_h2d(nullptr, T * comp_tot);
    void* d_cm_dp = alloc_h2d(nullptr, T * comp_tot);
    void* d_tk_ref = alloc_h2d(nullptr, T * topk * 4);
    void* d_tk_pk = alloc_h2d(nullptr, T * topk * 4);
    void* d_tk_dp = alloc_h2d(nullptr, T * topk * 4);
    int32_t start_pos_val = 38;
    void* d_sp = alloc_h2d(&start_pos_val, sizeof(int32_t));

    /* Pack first 38 rows directly, then scatter last 2 rows via devpos! */
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp4_kv(stream, d_k_bf16, 38, ID, d_k_mx4) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp4_kv_devpos(stream, static_cast<const uint8_t*>(d_k_bf16) + 38ULL * ID * 2ULL, static_cast<const int32_t*>(d_sp), 2, 1, ID, d_k_mx4) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->act_quant_inplace_bf16(stream, d_k_bf16, comp_tot, ID, /*mode=*/2) == 0);

    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k_bf16, .weights_bf16 = d_w, .start_pos = start_pos_val, .num_tokens = T, .compress_ratio = 1, .compress_total = comp_tot, .index_n_heads = H, .index_head_dim = ID, .index_topk = topk, .is_candidate_source = 1, .uses_candidates = 0, .candidate_topk_blocks = 3, .candidate_block_size = 8, .scratch_scores_f32 = static_cast<float*>(d_sc_ref), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm_ref), .out_topk_idxs = static_cast<int32_t*>(d_tk_ref)}) == 0);
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk_mxfp4, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k_mx4, .weights_bf16 = d_w, .start_pos = start_pos_val, .num_tokens = T, .compress_ratio = 1, .compress_total = comp_tot, .index_n_heads = H, .index_head_dim = ID, .index_topk = topk, .is_candidate_source = 1, .uses_candidates = 0, .candidate_topk_blocks = 3, .candidate_block_size = 8, .scratch_scores_f32 = static_cast<float*>(d_sc_pk), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm_pk), .out_topk_idxs = static_cast<int32_t*>(d_tk_pk)}) == 0);
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk_mxfp4_devpos, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k_mx4, .weights_bf16 = d_w, .start_pos_dev = static_cast<const int32_t*>(d_sp), .num_tokens = T, .compress_ratio = 1, .compress_total = comp_tot, .index_n_heads = H, .index_head_dim = ID, .index_topk = topk, .is_candidate_source = 1, .uses_candidates = 0, .candidate_topk_blocks = 3, .candidate_block_size = 8, .scratch_scores_f32 = static_cast<float*>(d_sc_dp), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm_dp), .out_topk_idxs = static_cast<int32_t*>(d_tk_dp)}) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<float> sc_ref(T * comp_tot), sc_pk(T * comp_tot), sc_dp(T * comp_tot);
    std::vector<int32_t> tk_ref(T * topk), tk_pk(T * topk), tk_dp(T * topk);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, sc_ref.data(), d_sc_ref, sc_ref.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, sc_pk.data(), d_sc_pk, sc_pk.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, sc_dp.data(), d_sc_dp, sc_dp.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk_ref.data(), d_tk_ref, tk_ref.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk_pk.data(), d_tk_pk, tk_pk.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk_dp.data(), d_tk_dp, tk_dp.size() * 4) == 0);
    loom_cuda_stream_sync(stream);

    EXPECT_TRUE(std::memcmp(sc_ref.data(), sc_pk.data(), sc_ref.size() * 4) == 0);
    EXPECT_TRUE(std::memcmp(sc_ref.data(), sc_dp.data(), sc_ref.size() * 4) == 0);
    EXPECT_TRUE(std::memcmp(tk_ref.data(), tk_pk.data(), tk_ref.size() * 4) == 0);
    EXPECT_TRUE(std::memcmp(tk_ref.data(), tk_dp.data(), tk_ref.size() * 4) == 0);
    std::printf("  Indexer Packed MXFP4 (68B) host+devpos vs BF16 fake-quant: 0-ULP BIT-EXACT!\n");

    loom_cuda_free(d_q); loom_cuda_free(d_k_bf16); loom_cuda_free(d_k_mx4); loom_cuda_free(d_w);
    loom_cuda_free(d_sc_ref); loom_cuda_free(d_sc_pk); loom_cuda_free(d_sc_dp);
    loom_cuda_free(d_cm_ref); loom_cuda_free(d_cm_pk); loom_cuda_free(d_cm_dp);
    loom_cuda_free(d_tk_ref); loom_cuda_free(d_tk_pk); loom_cuda_free(d_tk_dp);
    loom_cuda_free(d_sp);
  }

  /* --- Test 8: True 1M (1,048,576-position) CSA2 MXFP4 Indexer + NVFP4 compress_kv Addressing & Needle Top-K --- */
  {
    std::printf("[Test 8] True 1M (1,048,576-pos) CSA2 MXFP4 Indexer + NVFP4 KV (pos=1,048,570..1,048,575)\n");
    constexpr int32_t kCtx1M = 1048576;
    constexpr int32_t T = 2, H = 32, ID = 128, HD = 512, TOPK = 32;
    const size_t ik_row = loom_dsv41_mxfp4_kv_row_bytes(ID);
    const size_t ckv_row = loom_dsv41_nvfp4_kv_row_bytes(HD);

    /* Allocate full 1,048,576-slot MXFP4 Indexer (68 MiB) & NVFP4 compress_kv (288 MiB) in VRAM! */
    void* d_k_mx4 = alloc_h2d(nullptr, static_cast<size_t>(kCtx1M) * ik_row);
    void* d_kv_nv4 = alloc_h2d(nullptr, static_cast<size_t>(kCtx1M) * ckv_row);
    EXPECT_TRUE(loom_cuda_memset(stream, d_k_mx4, 0, static_cast<size_t>(kCtx1M) * ik_row) == 0);
    EXPECT_TRUE(loom_cuda_memset(stream, d_kv_nv4, 0, static_cast<size_t>(kCtx1M) * ckv_row) == 0);

    /* Plant 6 needle rows at pos = 1,048,570..1,048,575 via devpos packers + 1 early needle at pos = 7! */
    const int32_t tail_start = kCtx1M - 6; /* 1,048,570 */
    std::vector<uint16_t> tail_ik_bf16(static_cast<size_t>(6) * ID, f32_to_bf16(0.0f));
    std::vector<uint16_t> tail_kv_bf16(static_cast<size_t>(6) * HD, f32_to_bf16(0.0f));
    for (int r = 0; r < 6; ++r) {
      tail_ik_bf16[static_cast<size_t>(r) * ID + 0] = f32_to_bf16(3.0f + 0.5f * static_cast<float>(r));
      for (int d = 0; d < HD; ++d) {
        tail_kv_bf16[static_cast<size_t>(r) * HD + d] = f32_to_bf16((d == r) ? 2.0f : 0.0f);
      }
    }
    std::vector<uint16_t> early_ik_bf16(ID, f32_to_bf16(0.0f));
    early_ik_bf16[0] = f32_to_bf16(6.0f);
    void* d_tail_ik = alloc_h2d(tail_ik_bf16.data(), tail_ik_bf16.size() * 2);
    void* d_tail_kv = alloc_h2d(tail_kv_bf16.data(), tail_kv_bf16.size() * 2);
    void* d_early_ik = alloc_h2d(early_ik_bf16.data(), early_ik_bf16.size() * 2);
    int32_t early_pos = 7;
    void* d_tail_pos = alloc_h2d(&tail_start, sizeof(int32_t));
    void* d_early_pos = alloc_h2d(&early_pos, sizeof(int32_t));

    EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp4_kv_devpos(stream, d_early_ik, static_cast<const int32_t*>(d_early_pos), 1, 1, ID, d_k_mx4) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_mxfp4_kv_devpos(stream, d_tail_ik, static_cast<const int32_t*>(d_tail_pos), 6, 1, ID, d_k_mx4) == 0);
    EXPECT_TRUE(loom_dev_get_ext_dsv41()->quant_pack_nvfp4_kv_devpos(stream, d_tail_kv, static_cast<const int32_t*>(d_tail_pos), 6, 1, HD, d_kv_nv4) == 0);

    std::vector<uint16_t> q(static_cast<size_t>(T) * H * ID, f32_to_bf16(0.0f));
    std::vector<uint16_t> w(static_cast<size_t>(T) * H, f32_to_bf16(1.0f));
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) q[(static_cast<size_t>(t) * H + h) * ID + 0] = f32_to_bf16(1.0f);
    }
    void* d_q = alloc_h2d(q.data(), q.size() * 2);
    void* d_w = alloc_h2d(w.data(), w.size() * 2);
    void* d_sc = alloc_h2d(nullptr, static_cast<size_t>(T) * kCtx1M * sizeof(float));
    void* d_cm = alloc_h2d(nullptr, static_cast<size_t>(T) * kCtx1M);
    void* d_tk_host = alloc_h2d(nullptr, static_cast<size_t>(T) * TOPK * sizeof(int32_t));
    void* d_tk_dev = alloc_h2d(nullptr, static_cast<size_t>(T) * TOPK * sizeof(int32_t));
    int32_t q_start = kCtx1M - 2; /* positions 1,048,574 and 1,048,575! */
    void* d_q_start = alloc_h2d(&q_start, sizeof(int32_t));

    /* Test BOTH host-pos grid-stride path AND devpos CUDA-Graph path at pos=1,048,574..1,048,575! */
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk_mxfp4, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k_mx4, .weights_bf16 = d_w, .start_pos = q_start, .num_tokens = T, .compress_ratio = 1, .compress_total = kCtx1M, .index_n_heads = H, .index_head_dim = ID, .index_topk = TOPK, .is_candidate_source = 1, .uses_candidates = 0, .candidate_topk_blocks = 64, .candidate_block_size = 8, .scratch_scores_f32 = static_cast<float*>(d_sc), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm), .out_topk_idxs = static_cast<int32_t*>(d_tk_host)}) == 0);
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->indexer_score_topk_mxfp4_devpos, stream, LoomDsv41IndexerDesc{.q_bf16 = d_q, .k_cache = d_k_mx4, .weights_bf16 = d_w, .start_pos_dev = static_cast<const int32_t*>(d_q_start), .num_tokens = T, .compress_ratio = 1, .compress_total = kCtx1M, .index_n_heads = H, .index_head_dim = ID, .index_topk = TOPK, .is_candidate_source = 1, .uses_candidates = 0, .candidate_topk_blocks = 64, .candidate_block_size = 8, .scratch_scores_f32 = static_cast<float*>(d_sc), .candidates_mask_u8 = static_cast<uint8_t*>(d_cm), .out_topk_idxs = static_cast<int32_t*>(d_tk_dev)}) == 0);
    loom_cuda_stream_sync(stream);

    std::vector<int32_t> tk_host(T * TOPK), tk_dev(T * TOPK);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk_host.data(), d_tk_host, tk_host.size() * 4) == 0);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, tk_dev.data(), d_tk_dev, tk_dev.size() * 4) == 0);
    loom_cuda_stream_sync(stream);

    EXPECT_TRUE(std::memcmp(tk_host.data(), tk_dev.data(), tk_host.size() * 4) == 0);
    /* Token 1 (pos = 1,048,575) MUST select early needle 7 AND all 6 tail needles 1,048,570..1,048,575! */
    auto has_idx = [&](int t, int32_t target) {
      for (int i = 0; i < TOPK; ++i) {
        if (tk_host[t * TOPK + i] == target) return true;
      }
      return false;
    };
    EXPECT_TRUE(has_idx(1, 7));
    for (int p = 1048570; p <= 1048575; ++p) EXPECT_TRUE(has_idx(1, p));
    /* Token 0 (pos = 1,048,574) must be strictly causal (never select 1,048,575)! */
    EXPECT_TRUE(!has_idx(0, 1048575));
    EXPECT_TRUE(has_idx(0, 1048574));

    /* Verify SparseAttn reads NVFP4 compress_kv cleanly at pos = 1,048,575 with zero int32 overflow! */
    std::vector<uint16_t> aq(HD, f32_to_bf16(0.0f));
    aq[5] = f32_to_bf16(1.0f); /* aligns with tail row 5 (pos = 1,048,575) */
    std::vector<int32_t> cidx = {1048570, 1048571, 1048572, 1048573, 1048574, 1048575};
    float sink0 = -20.0f;
    void* d_aq = alloc_h2d(aq.data(), aq.size() * 2);
    void* d_cidx = alloc_h2d(cidx.data(), cidx.size() * 4);
    void* d_sk = alloc_h2d(&sink0, sizeof(float));
    void* d_kw_dummy = alloc_h2d(nullptr, loom_dsv41_mxfp8_kv_row_bytes(HD));
    void* d_ao = alloc_h2d(nullptr, HD * 2);
    EXPECT_TRUE(loom::runtime::call_desc(loom_dev_get_ext_dsv41()->sparse_attn_packed, stream, LoomDsv41SparseAttnDesc{.q_bf16 = d_aq, .kv_win = d_kw_dummy, .win_len = 1, .kv_new = d_kw_dummy, .kv_comp = d_kv_nv4, .attn_sink_f32 = static_cast<float*>(d_sk), .win_idxs_dev = nullptr, .win_k = 0, .comp_idxs_dev = static_cast<int32_t*>(d_cidx), .comp_k = 6, .num_tokens = 1, .num_heads = 1, .head_dim = HD, .softmax_scale = 1.0f, .out_bf16 = d_ao}) == 0);
    std::vector<uint16_t> h_ao(HD);
    EXPECT_TRUE(loom_cuda_memcpy_d2h(stream, h_ao.data(), d_ao, h_ao.size() * 2) == 0);
    loom_cuda_stream_sync(stream);
    /* Dominant softmax weight on row 5 (dim 5 = 2.0) -> out[5] > out[0] significantly! */
    EXPECT_TRUE(bf16_to_f32(h_ao[5]) > 1.0f && bf16_to_f32(h_ao[5]) > bf16_to_f32(h_ao[0]) * 3.0f);
    std::printf("  1M CSA2 MXFP4 Indexer + NVFP4 KV (pos=1,048,570..1,048,575): EXACT PASS (out[5]=%.3f)\n",
                bf16_to_f32(h_ao[5]));

    loom_cuda_free(d_k_mx4); loom_cuda_free(d_kv_nv4);
    loom_cuda_free(d_tail_ik); loom_cuda_free(d_tail_kv); loom_cuda_free(d_early_ik);
    loom_cuda_free(d_tail_pos); loom_cuda_free(d_early_pos);
    loom_cuda_free(d_q); loom_cuda_free(d_w); loom_cuda_free(d_sc); loom_cuda_free(d_cm);
    loom_cuda_free(d_tk_host); loom_cuda_free(d_tk_dev); loom_cuda_free(d_q_start);
    loom_cuda_free(d_aq); loom_cuda_free(d_cidx); loom_cuda_free(d_sk);
    loom_cuda_free(d_kw_dummy); loom_cuda_free(d_ao);
  }

  if (std::getenv("LOOM_BENCH") && std::getenv("LOOM_BENCH")[0] == '1') {
    std::printf("[Bench] DSV4.1 SM120 FP8 Dense + MXFP4 MoE + Zen5 CPU MXFP4 Cold-Memory Roofline\n");
    /* 1. Cold-GDDR7 DSV4.1 FP8 32x32 GEMM shapes (rotate 8 matrices >= 256 MiB to bypass 96 MiB L2!) */
    struct Fp8Shape { const char* name; int32_t N; int32_t K; };
    const Fp8Shape shapes[] = {
        {"wkv",       512,   5120},
        {"wq_a",      1280,  5120},
        {"shared_w1", 2304,  5120},
        {"shared_w2", 5120,  2304},
        {"wo_b",      5120,  8192},
        {"wq_b",      32768, 1280},
    };
    const int32_t max_k = 8192, max_n = 32768, max_m = 6;
    void* da_f8 = alloc_h2d(nullptr, static_cast<size_t>(max_m) * max_k);
    void* da_sc = alloc_h2d(nullptr, static_cast<size_t>(max_m) * (max_k / 32));
    void* do_bf = alloc_h2d(nullptr, static_cast<size_t>(max_m) * max_n * 2);
    for (const auto& s : shapes) {
      const size_t w_b = static_cast<size_t>(s.N) * s.K;
      const size_t sc_b = static_cast<size_t>(s.N / 32) * (s.K / 32);
      const int copies = std::max(1, static_cast<int>((300ULL << 20) / std::max<size_t>(w_b, 1)));
      void* dw_pool = alloc_h2d(nullptr, w_b * copies);
      void* ds_pool = alloc_h2d(nullptr, sc_b * copies);
      for (int M : {1, 6}) {
        const int iters = std::max(copies * 2, 40);
        for (int i = 0; i < 4; ++i) {
          loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, da_f8, da_sc, dw_pool, ds_pool, M, s.N, s.K, 0.0f, do_bf);
        }
        loom_cuda_stream_sync(stream);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
          const int c = i % copies;
          loom_dev_get_ext_dsv41()->fp8_b32_gemm_bf16(stream, da_f8, da_sc, static_cast<const uint8_t*>(dw_pool) + static_cast<size_t>(c) * w_b, static_cast<const uint8_t*>(ds_pool) + static_cast<size_t>(c) * sc_b, M, s.N, s.K, 0.0f, do_bf);
        }
        loom_cuda_stream_sync(stream);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbps = static_cast<double>(w_b + sc_b) / (us * 1e3);
        std::printf("  FP8 %-9s (M=%d N=%5d K=%4d): %6.1f us | %6.1f GB/s\n", s.name, M, s.N, s.K, us, gbps);
      }
      loom_cuda_free(dw_pool); loom_cuda_free(ds_pool);
    }
    /* Grouped wo_a (o_groups=8, o_lora_rank=1024, group_k=4096) */
    {
      const size_t w_b = 8192ULL * 4096ULL, sc_b = (8192ULL / 32) * (4096ULL / 32);
      const int copies = 10;
      void* dw_pool = alloc_h2d(nullptr, w_b * copies);
      void* ds_pool = alloc_h2d(nullptr, sc_b * copies);
      void* da_o = alloc_h2d(nullptr, static_cast<size_t>(max_m) * 32768);
      void* ds_o = alloc_h2d(nullptr, static_cast<size_t>(max_m) * 1024);
      for (int M : {1, 6}) {
        const int iters = 40;
        for (int i = 0; i < 4; ++i) loom_dev_get_ext_dsv41()->wo_a_grouped_mxfp8_bf16(stream, da_o, ds_o, dw_pool, ds_pool, M, 8, 1024, 4096, do_bf);
        loom_cuda_stream_sync(stream);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
          const int c = i % copies;
          loom_dev_get_ext_dsv41()->wo_a_grouped_mxfp8_bf16(stream, da_o, ds_o, static_cast<const uint8_t*>(dw_pool) + static_cast<size_t>(c) * w_b, static_cast<const uint8_t*>(ds_pool) + static_cast<size_t>(c) * sc_b, M, 8, 1024, 4096, do_bf);
        }
        loom_cuda_stream_sync(stream);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("  FP8 %-9s (M=%d N= 8192 K=4096): %6.1f us | %6.1f GB/s\n", "wo_a_grp", M, us, static_cast<double>(w_b + sc_b) / (us * 1e3));
      }
      loom_cuda_free(dw_pool); loom_cuda_free(ds_pool); loom_cuda_free(da_o); loom_cuda_free(ds_o);
    }
    loom_cuda_free(da_f8); loom_cuda_free(da_sc); loom_cuda_free(do_bf);

    /* 2. Cold-GDDR7 DSV4.1 SM120 Strict-TC MXFP4 MoE (24 distinct experts = 451 MiB > 96 MiB L2!) */
    {
      constexpr int32_t H = 5120, I = 2304, kPoolE = 24;
      const size_t w1b = static_cast<size_t>(I) * (H / 2), s1b = static_cast<size_t>(I) * (H / 32);
      const size_t w2b = static_cast<size_t>(H) * (I / 2), s2b = static_cast<size_t>(H) * (I / 32);
      const size_t exp_b = (w1b + s1b) * 2 + w2b + s2b;
      void* d_pool = alloc_h2d(nullptr, exp_b * kPoolE);
      std::vector<LoomMxfp4ExpertPtrs> eps(kPoolE);
      for (int e = 0; e < kPoolE; ++e) {
        const uint8_t* p = static_cast<const uint8_t*>(d_pool) + static_cast<size_t>(e) * exp_b;
        eps[e] = {p, p + w1b, p + w1b + s1b, p + 2 * w1b + s1b, p + 2 * (w1b + s1b), p + 2 * (w1b + s1b) + w2b};
      }
      void* d_xf = alloc_h2d(nullptr, 6 * H);
      void* d_xs = alloc_h2d(nullptr, 6 * (H / 32));
      void* d_mbf = alloc_h2d(nullptr, 64 * I * 2);
      void* d_mf8 = alloc_h2d(nullptr, 64 * I);
      void* d_msc = alloc_h2d(nullptr, 64 * (I / 32));
      void* d_out = alloc_h2d(nullptr, 64 * H * 2);
      for (int ng : {1, 2, 4, 8, 12}) {
        for (int me : {1, 2, 4}) {
          if (ng * me > 64) continue;
          std::vector<int32_t> toks(ng * me), slots(ng * me), eids(ng * me);
          std::vector<float> wts(ng * me, 0.25f);
          const int iters = 24;
          for (int i = 0; i < 2; ++i) {
            for (int g = 0; g < ng; ++g)
              for (int m = 0; m < me; ++m) {
                int a = g * me + m;
                toks[a] = m; slots[a] = a; eids[a] = (i * ng + g) % kPoolE;
              }
            loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = kPoolE, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = ng * me, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out});
          }
          loom_cuda_stream_sync(stream);
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < iters; ++i) {
            for (int g = 0; g < ng; ++g)
              for (int m = 0; m < me; ++m) {
                int a = g * me + m;
                toks[a] = m; slots[a] = a; eids[a] = (i * ng + g) % kPoolE;
              }
            loom::runtime::call_desc(loom_dev_get_ext_dsv41()->mxfp4_moe_assigns_bf16, stream, LoomRoutedMoeDesc{.weight_dtype = LOOM_DTYPE_MXFP4_E2M1, .scale_layout = LOOM_SCALE_BLOCK32_UE8M0, .act_kind = LOOM_ACT_CLAMPED_SWIGLU, .flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP, .act_ptr = d_xf, .act_scale_ptr = d_xs, .expert_ptrs = eps.data(), .num_experts = kPoolE, .assign_toks = toks.data(), .assign_slots = slots.data(), .assign_eids = eids.data(), .assign_weights = wts.data(), .num_assigns = ng * me, .hidden_dim = H, .inter_dim = I, .swiglu_limit = 10.0f, .mid_bf16 = d_mbf, .mid_q = d_mf8, .mid_scale = d_msc, .out_slots_bf16 = d_out});
          }
          loom_cuda_stream_sync(stream);
          const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
          const double gbps = (static_cast<double>(ng) * exp_b) / (us * 1e3);
          std::printf("  MXFP4 MoE GPU (ng=%2d, me=%d, na=%2d): %6.1f us (%5.1f us/exp) | %6.1f GB/s\n",
                      ng, me, ng * me, us, us / ng, gbps);
        }
      }
      loom_cuda_free(d_pool); loom_cuda_free(d_xf); loom_cuda_free(d_xs);
      loom_cuda_free(d_mbf); loom_cuda_free(d_mf8); loom_cuda_free(d_msc); loom_cuda_free(d_out);
    }

    /* 3. Cold-DDR5 Zen 5 CPU MXFP4 MoE (16 distinct experts = 300 MiB > 64 MiB L3!) */
    {
      constexpr int32_t H = 5120, I = 2304, kPoolE = 16;
      const size_t w1b = static_cast<size_t>(I) * (H / 2), s1b = static_cast<size_t>(I) * (H / 32);
      const size_t w2b = static_cast<size_t>(H) * (I / 2), s2b = static_cast<size_t>(H) * (I / 32);
      const size_t exp_b = (w1b + s1b) * 2 + w2b + s2b;
      std::vector<uint8_t> hpool(exp_b * kPoolE, 0x33);
      std::vector<uint8_t> hxf(6 * H, 0x38), hxs(6 * (H / 32), 127);
      std::vector<float> hrw(6, 0.25f);
      std::vector<uint16_t> hout(64 * H, 0);
      LoomCpuPoolHandle bpool = loom_cpu_pool_create(nullptr, 15, 2000);
      for (int ne : {1, 2, 3, 4, 8}) {
        for (int me : {1, 2, 4, 6}) {
          if (ne * me > 64) continue;
          std::vector<LoomCpuMxfp4RoutedExpertTask> tasks(ne);
          const int iters = (ne >= 4) ? 8 : 16;
          auto fill_tasks = [&](int it) {
            for (int e = 0; e < ne; ++e) {
              const uint8_t* p = hpool.data() + static_cast<size_t>((it * ne + e) % kPoolE) * exp_b;
              tasks[e] = {p, p + w1b, p + w1b + s1b, p + 2 * w1b + s1b,
                          p + 2 * (w1b + s1b), p + 2 * (w1b + s1b) + w2b,
                          hxf.data(), hxs.data(), hrw.data(), hout.data() + static_cast<size_t>(e * me) * H,
                          me, H, I, 10.0f};
            }
          };
          fill_tasks(0);
          loom_cpu_run_mxfp4_routed_moe_experts(bpool, tasks.data(), static_cast<uint32_t>(ne));
          const auto t0 = std::chrono::steady_clock::now();
          for (int it = 0; it < iters; ++it) {
            fill_tasks(it);
            loom_cpu_run_mxfp4_routed_moe_experts(bpool, tasks.data(), static_cast<uint32_t>(ne));
          }
          const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
          const double gbps = (static_cast<double>(ne) * exp_b) / (us * 1e3);
          std::printf("  MXFP4 MoE CPU (ne=%2d, me=%d, 15T): %7.1f us (%6.1f us/exp) | %5.1f GB/s\n",
                      ne, me, us, us / ne, gbps);
        }
      }
      loom_cpu_pool_destroy(bpool);
    }
  }

  test_strict_cross_tier_0ulp_cancellation_matrix(stream);

  loom_cuda_stream_destroy(stream);
}

void test_dsv41_engram_runtime_concurrency() {
  std::printf("[Test 7] Dsv41EngramRuntime 8-thread rapid anchor+verify stress & cache=0 vs 1MiB 0-ULP parity\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_test_dsv41_engram_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  const uint32_t vocab = 64u, comp_vocab = 64u;
  {
    std::vector<int32_t> lookup(vocab);
    for (uint32_t i = 0; i < vocab; ++i) lookup[i] = static_cast<int32_t>(i);
    const auto blob = loom::engram::serialize_engram_token_map(vocab, comp_vocab, lookup);
    std::ofstream ofs(dir + "/.loom_engram_token_map.bin", std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
  }
  const int64_t num_rows = 4096;
  const uint32_t hd = 128u, sc = 4u;
  std::vector<uint8_t> table(static_cast<size_t>(num_rows) * hd);
  std::vector<uint8_t> scales(static_cast<size_t>(num_rows) * sc);
  for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(0x70u + (i & 15u));
  const std::string binp = dir + "/engram_tbl.bin";
  {
    std::ofstream ofs(binp, std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(table.data()), static_cast<std::streamsize>(table.size()));
    ofs.write(reinterpret_cast<const char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
  }

  loom::Dsv41Config cfg{};
  cfg.vocab_size = vocab;
  cfg.engram_compressed_vocab_size = comp_vocab;
  cfg.engram_pad_token_id = 0;
  cfg.engram_max_ngram_size = 3u;
  cfg.engram_n_heads = 2u;
  cfg.engram_head_dim = hd;
  cfg.engram_vocab_size = 100;
  cfg.engram_layer_ids = {1u, 2u};

  auto fd = loom::pal::open_readonly_random(binp);
  auto dfd = loom::pal::open_readonly_direct(binp);
  EXPECT_TRUE(loom::pal::is_valid_file(fd));
  loom::blocks::EngramShardView v1{};
  v1.layer_id = 1u;
  v1.num_rows = num_rows;
  v1.embed_dim = hd;
  v1.fd = fd;
  v1.direct_fd = dfd;
  v1.scale_inv_fd = fd;
  v1.scale_inv_direct_fd = dfd;
  v1.emb_file_offset = 0;
  v1.scale_file_offset = static_cast<uint64_t>(num_rows) * hd;
  loom::blocks::EngramShardView v2 = v1;
  v2.layer_id = 2u;

  std::vector<int32_t> hist = {1, 2, 3, 4};
  constexpr int kIters = 120;
  const size_t items = 6u * cfg.engram_num_hash_cols();
  std::vector<std::vector<uint8_t>> ref_fp8(kIters), ref_sc(kIters);

  for (int mode = 0; mode < 2; ++mode) {
    ::setenv("LOOM_ENGRAM_CACHE_MB", mode == 0 ? "0" : "1", 1);
    loom::Dsv41EngramRuntime rt;
    EXPECT_TRUE(rt.init(dir, cfg, {v1, v2}, 8u));
    EXPECT_TRUE(rt.row_cache_active() == (mode == 1));
    for (int iter = 0; iter < kIters; ++iter) {
      const int32_t t1 = (iter % 60) + 1;
      /* Back-to-back anchor T=1 prefetch immediately superseded by verify T=6 (stresses active_workers_ barrier!). */
      rt.prefetch_async(&t1, 1, 4, hist);
      const int32_t toks[6] = {t1, (iter + 1) % 60 + 1, t1, (iter + 2) % 60 + 1,
                               (iter + 3) % 60 + 1, (iter + 4) % 60 + 1};
      rt.prefetch_async(toks, 6, 4, hist);
      const uint8_t *fp8_1 = nullptr, *ue_1 = nullptr, *fp8_2 = nullptr, *ue_2 = nullptr;
      EXPECT_TRUE(rt.wait_layer(1u, fp8_1, ue_1));
      EXPECT_TRUE(rt.wait_layer(2u, fp8_2, ue_2));
      if (mode == 0) {
        ref_fp8[iter].assign(fp8_1, fp8_1 + items * hd);
        ref_sc[iter].assign(ue_1, ue_1 + items * sc);
      } else {
        EXPECT_TRUE(std::memcmp(fp8_1, ref_fp8[iter].data(), items * hd) == 0);
        EXPECT_TRUE(std::memcmp(ue_1, ref_sc[iter].data(), items * sc) == 0);
      }
    }
    rt.shutdown();
  }

  /* Deterministic reverse-order split completion regression:
   * Force weight op (miss_idx=0, is_scale=0) to complete fetch_or(1) FIRST, pause before
   * parts_rem.fetch_sub(1) until scale op (is_scale=1) finishes fetch_or(2) + parts_rem (2->1),
   * then resume weight op for parts_rem (1->0). Verifies reload of miss_ok_mask==3u inserts into
   * row_cache_ so a repeat prefetch hits 100% cache (0 misses) with identical bytes! */
  {
    struct ReverseOrderCtx {
      std::mutex mu;
      std::condition_variable cv;
      bool weight_mask_published = false;
      bool scale_observed_weight = false;
      bool scale_finished_sub = false;
      bool weight_waited_and_resumed = false;
    } rctx;
    auto hook = [](void* raw, uint32_t miss_idx, uint8_t is_scale, uint8_t stage) {
      if (miss_idx != 0u) return;
      auto* c = static_cast<ReverseOrderCtx*>(raw);
      if (is_scale == 0u && stage == 0u) {
        std::unique_lock<std::mutex> lk(c->mu);
        c->weight_mask_published = true;
        c->cv.notify_all();
        const bool ok = c->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return c->scale_finished_sub; });
        c->weight_waited_and_resumed = ok;
      } else if (is_scale == 1u && stage == 2u) {
        std::unique_lock<std::mutex> lk(c->mu);
        c->scale_observed_weight = c->cv.wait_for(
            lk, std::chrono::seconds(5), [&]() { return c->weight_mask_published; });
      } else if (is_scale == 1u && stage == 1u) {
        {
          std::lock_guard<std::mutex> lk(c->mu);
          c->scale_finished_sub = true;
        }
        c->cv.notify_all();
      }
    };

    ::setenv("LOOM_ENGRAM_CACHE_MB", "1", 1);
    loom::Dsv41EngramRuntime rt;
    rt.set_split_test_hook(hook, &rctx);
    EXPECT_TRUE(rt.init(dir, cfg, {v1}, 2u));
    EXPECT_TRUE(rt.row_cache_active());
    /* Let both IO workers park past the 200 us spin window into kernel futex/cv wait. */
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    const int32_t tok = 7;
    rt.prefetch_async(&tok, 1, 4, hist);
    const uint8_t *fp8_a = nullptr, *ue_a = nullptr;
    EXPECT_TRUE(rt.wait_layer(1u, fp8_a, ue_a));
    EXPECT_TRUE(rt.last_batch_misses() > 0u);
    EXPECT_TRUE(rctx.scale_observed_weight);
    EXPECT_TRUE(rctx.scale_finished_sub);
    EXPECT_TRUE(rctx.weight_waited_and_resumed);
    const size_t n_cols = cfg.engram_num_hash_cols();
    std::vector<uint8_t> first_fp8(fp8_a, fp8_a + n_cols * hd);
    std::vector<uint8_t> first_ue(ue_a, ue_a + n_cols * sc);

    /* Repeat identical query: miss_idx=0 MUST be cached -> 0 misses & exact byte parity! */
    rt.prefetch_async(&tok, 1, 4, hist);
    const uint8_t *fp8_b = nullptr, *ue_b = nullptr;
    EXPECT_TRUE(rt.wait_layer(1u, fp8_b, ue_b));
    EXPECT_TRUE(rt.last_batch_misses() == 0u);
    EXPECT_TRUE(std::memcmp(fp8_b, first_fp8.data(), n_cols * hd) == 0);
    EXPECT_TRUE(std::memcmp(ue_b, first_ue.data(), n_cols * sc) == 0);

    /* Rapid 32-round batch_pool_ recycle stress across 100%-hit, 1-tok, 6-tok, and >512 unsplit modes. */
    rt.set_split_test_hook(nullptr, nullptr);
    std::vector<int32_t> big_toks(512 / n_cols + 1, 0);
    for (size_t i = 0; i < big_toks.size(); ++i) big_toks[i] = static_cast<int32_t>((i * 7 + 3) % cfg.vocab_size);
    for (uint32_t r = 0; r < 32u; ++r) {
      const uint32_t mode = r % 4u;
      if (mode == 0u) {
        rt.prefetch_async(&tok, 1, 4, hist);
      } else if (mode == 1u) {
        int32_t t1 = static_cast<int32_t>((r + 11u) % cfg.vocab_size);
        rt.prefetch_async(&t1, 1, 4, hist);
      } else if (mode == 2u) {
        int32_t t6[6];
        for (int j = 0; j < 6; ++j) t6[j] = static_cast<int32_t>((r + static_cast<uint32_t>(j) * 5u) % cfg.vocab_size);
        rt.prefetch_async(t6, 6, 4, hist);
      } else {
        rt.prefetch_async(big_toks.data(), static_cast<int32_t>(big_toks.size()), 4, hist);
      }
      const uint8_t *fp8_r = nullptr, *ue_r = nullptr;
      EXPECT_TRUE(rt.wait_layer(1u, fp8_r, ue_r));
      EXPECT_TRUE(fp8_r != nullptr && ue_r != nullptr);
      if (mode == 3u) {
        EXPECT_TRUE(big_toks.size() * n_cols > 512u);
        EXPECT_TRUE(rt.last_batch_misses() == big_toks.size() * n_cols);
      }
      if (mode == 0u) {
        EXPECT_TRUE(rt.last_batch_misses() == 0u);
        EXPECT_TRUE(std::memcmp(fp8_r, first_fp8.data(), n_cols * hd) == 0);
        EXPECT_TRUE(std::memcmp(ue_r, first_ue.data(), n_cols * sc) == 0);
      }
    }

    rt.shutdown();
    rt.set_split_test_hook(nullptr, nullptr);
  }
  ::unsetenv("LOOM_ENGRAM_CACHE_MB");
  loom::pal::close_file(dfd);
  loom::pal::close_file(fd);
  std::filesystem::remove_all(dir, ec);
  std::printf("  Dsv41EngramRuntime 8-thread stress & 0-ULP cache=0 vs 1MiB parity: PASS\n");
}

void test_native_engram_token_map_and_cache() {
  std::printf("[Test 10] Pure C++20 Zero-Python Engram Token Map + Cache Paths + Warmup Tokenizer\n");
  /* 1. Exact Unicode normalizer edge cases (NFKC ligature/fullwidth, NFD accents, Mn|Mc|Me, lowercase, sentinel space). */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("  \xEF\xAC\x81  ") == "fi");                 /* U+FB01 ligature */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("\xEF\xBC\xA1\xEF\xBC\xA2") == "ab");       /* Fullwidth AB */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("Caf\xC3\xA9") == "cafe");                  /* é -> e */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("\xE0\xA6\xBE\xE0\xA6\xB0") == "\xE0\xA6\xB0"); /* Bengali Mc mark stripped! */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("   \t\r\n  ") == " ");                     /* Lone-space sentinel! */
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8(" Hello\t\nWorld ") == "hello world");
  EXPECT_TRUE(loom::engram::normalize_engram_token_utf8("\xC4\xB0") == "i");                        /* U+0130 -> i + Mn stripped? Wait: lowercase runs AFTER StripAccents! */

  /* 2. Synthetic tokenizer.json + 3-tier lookup (model-dir read-only -> user cache -> native build + cache write). */
  const std::string base_dir =
      loom::pal::temp_dir() + "/loom_test_engram_map_" + std::to_string(loom::pal::current_pid());
  const std::string model_dir = base_dir + "/model";
  const std::string cache_dir = base_dir + "/cache";
  std::error_code ec;
  std::filesystem::remove_all(base_dir, ec);
  std::filesystem::create_directories(model_dir, ec);

  {
    std::ofstream cfg_ofs(model_dir + "/config.json", std::ios::binary | std::ios::trunc);
    cfg_ofs << R"({"vocab_size": 8, "engram_vocab_size": 100})";
  }
  {
    /* ByteLevel tokens:
     *   0: added "<|bos|>"
     *   1: "ĠHello" (" Hello" -> "hello")
     *   2: "hello"  ("hello" -> "hello", MUST merge with 1!)
     *   3: "ĠCafÃ©" (" Café" -> "cafe")
     *   4: "cafe"   ("cafe" -> "cafe", MUST merge with 3!)
     *   5: "Ġ"      (" " -> " " via sentinel)
     *   6: "Ã"      (0xC3 lone invalid UTF-8 byte -> \ufffd -> raw token "Ã")
     *   7: "ãģĤ"    ("あ" -> "あ")
     */
    std::ofstream tok_ofs(model_dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
    tok_ofs << "{\n"
               "  \"decoder\": {\"type\": \"ByteLevel\"},\n"
               "  \"added_tokens\": [{\"id\": 0, \"content\": \"<|bos|>\", \"special\": true}],\n"
               "  \"model\": {\n"
               "    \"type\": \"BPE\",\n"
               "    \"vocab\": {\n"
               "      \"\\u0120Hello\": 1,\n"
               "      \"hello\": 2,\n"
               "      \"\\u0120Caf\\u00c3\\u00a9\": 3,\n"
               "      \"cafe\": 4,\n"
               "      \"\\u0120\": 5,\n"
               "      \"\\u00c3\": 6,\n"
               "      \"\\u00e3\\u0081\\u0082\": 7\n"
               "    },\n"
               "    \"merges\": []\n"
               "  }\n"
               "}\n";
  }

  ::setenv("LOOM_CACHE_DIR", cache_dir.c_str(), 1);
  loom::engram::TokenMapResult res1{};
  std::string err;
  EXPECT_TRUE(loom::engram::load_or_build_engram_token_map(model_dir, 8u, 6, res1, &err));
  EXPECT_TRUE(res1.vocab_size == 8u);
  EXPECT_TRUE(res1.compressed_vocab_size == 6u);
  EXPECT_TRUE(res1.lookup[1] == res1.lookup[2]); /* " Hello" == "hello" */
  EXPECT_TRUE(res1.lookup[3] == res1.lookup[4]); /* " Café" == "cafe" */
  EXPECT_TRUE(res1.lookup[5] != res1.lookup[6]); /* " " != invalid UTF-8 raw token */
  /* Must NEVER write hidden file into model_dir! */
  EXPECT_TRUE(!std::filesystem::exists(model_dir + "/.loom_engram_token_map.bin", ec));
  /* Must write into user cache! */
  const std::string cpath = loom::memory::engram_cache_path(model_dir);
  EXPECT_TRUE(!cpath.empty() && std::filesystem::exists(cpath, ec));

  /* Second call must hit user cache cleanly with identical lookup table! */
  loom::engram::TokenMapResult res2{};
  EXPECT_TRUE(loom::engram::load_or_build_engram_token_map(model_dir, 8u, 6, res2, &err));
  EXPECT_TRUE(res2.lookup == res1.lookup);
  EXPECT_TRUE(res2.source_desc.rfind("cache:", 0) == 0);

  /* Corrupt cache file with out-of-range lookup value MUST be rejected and auto-rebuilt! */
  {
    std::fstream fs(cpath, std::ios::binary | std::ios::in | std::ios::out);
    EXPECT_TRUE(fs.is_open());
    const int32_t bad_val = 9999999;
    fs.seekp(16, std::ios::beg);
    fs.write(reinterpret_cast<const char*>(&bad_val), sizeof(bad_val));
  }
  loom::engram::TokenMapResult res_oob{};
  EXPECT_TRUE(!loom::engram::load_engram_token_map_file(cpath, 8u, 6, res_oob));
  EXPECT_TRUE(loom::engram::load_or_build_engram_token_map(model_dir, 8u, 6, res_oob, &err));
  EXPECT_TRUE(res_oob.lookup == res1.lookup);
  EXPECT_TRUE(res_oob.source_desc.rfind("native-built->cache:", 0) == 0);

  /* Trailing junk bytes in cache file MUST also be rejected! */
  {
    std::ofstream fs(cpath, std::ios::binary | std::ios::app);
    fs << "JUNK";
  }
  EXPECT_TRUE(!loom::engram::load_engram_token_map_file(cpath, 8u, 6, res_oob));

  /* Unwritable cache path must still succeed gracefully in-memory! */
  const std::string bad_cache = base_dir + "/not_a_dir";
  { std::ofstream f(bad_cache); f << "blocker"; }
  ::setenv("LOOM_CACHE_DIR", bad_cache.c_str(), 1);
  loom::engram::TokenMapResult res3{};
  EXPECT_TRUE(loom::engram::load_or_build_engram_token_map(model_dir, 8u, 6, res3, &err));
  EXPECT_TRUE(res3.lookup == res1.lookup);

  /* Balanced 4-domain warmup tokenizer MUST include Code, EN Prose, ZH Prose, and Math at target=128! */
  const std::string warm_dir = base_dir + "/warm_model";
  std::filesystem::create_directories(warm_dir, ec);
  {
    /* Include single-byte ASCII + 4 unique domain sentinel tokens + common byte tokens so all 4 domains tokenize. */
    std::ofstream wtok(warm_dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
    wtok << "{\n  \"decoder\": {\"type\": \"Plain\"},\n  \"added_tokens\": [],\n  \"model\": {\"type\": \"BPE\", \"vocab\": {\n";
    int id = 0;
    wtok << "    \"C++20\": " << id++ << ",\n";                  /* Domain 0: Code */
    wtok << "    \"English\": " << id++ << ",\n";                /* Domain 1: EN Prose */
    wtok << "    \"\\u4e2d\\u6587\": " << id++ << ",\n";         /* Domain 2: ZH "中文" */
    wtok << "    \"Mathematics\": " << id++ << ",\n";            /* Domain 3: Math */
    for (int ch = 32; ch <= 126; ++ch) {
      if (ch == '"' || ch == '\\') continue;
      wtok << "    \"" << static_cast<char>(ch) << "\": " << id++ << ",\n";
    }
    wtok << "    \"\\n\": " << id++ << "\n  }, \"merges\": []}\n}\n";
  }
  std::vector<int32_t> wtoks;
  EXPECT_TRUE(loom::engram::build_multidomain_warmup_tokens(warm_dir, 256u, 128u, wtoks));
  EXPECT_TRUE(wtoks.size() == 128u);
  bool has_code = false, has_en = false, has_zh = false, has_math = false;
  for (int32_t tid : wtoks) {
    if (tid == 0) has_code = true;
    if (tid == 1) has_en = true;
    if (tid == 2) has_zh = true;
    if (tid == 3) has_math = true;
  }
  EXPECT_TRUE(has_code && has_en && has_zh && has_math);

  ::unsetenv("LOOM_CACHE_DIR");
  std::filesystem::remove_all(base_dir, ec);
  std::printf("  Pure C++20 Engram Token Map (Unicode/cache/corrupt-oob/unwritable/4-domain-warmup): PASS\n");
}

}  // namespace

int main() {
  test_cpu_mxfp4_moe();
  test_dsv41_engram_runtime_concurrency();
  test_native_engram_token_map_and_cache();
  test_cuda_dsv41_suite();
  if (g_failures > 0) {
    std::fprintf(stderr, "=== test_dsv41_ops FAILED (%d failures) ===\n", g_failures);
    return 1;
  }
  if (g_dsv41_gpu_skipped) {
    std::printf("=== test_dsv41_ops PASSED (CPU-only; GPU suite [SKIP]) ===\n");
  } else {
    std::printf("=== test_dsv41_ops PASSED (CPU + SM120 CUDA GPU) ===\n");
  }
  return 0;
}
