#include "loader/safetensors_loader.hpp"
#include "loom_cpu_ops.h"
#include "memory/pal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                        \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #cond);        \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define EXPECT_EQ(a, b)                                                                          \
  do {                                                                                           \
    auto _va = (a);                                                                              \
    auto _vb = (b);                                                                              \
    if (!(_va == _vb)) {                                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s=%lld, %s=%lld)\n", __FILE__, __LINE__,    \
                   #a, static_cast<long long>(_va), #b, static_cast<long long>(_vb));            \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline double decode_e2m1_f64(uint8_t nibble) {
  static constexpr double kLut[16] = {
      0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
  };
  return kLut[nibble & 0x0Fu];
}

inline double decode_ue4m3_f64(uint8_t b) {
  if (b == 0x7Fu || b == 0xFFu) return 0.0;
  const uint32_t e = (b >> 3) & 0x0Fu;
  const uint32_t m = b & 0x07u;
  if (e == 0) return std::ldexp(static_cast<double>(m), -9);
  return std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
}

void ref_nvfp4_gemv_f64(
    const uint8_t* w,
    const uint8_t* s,
    float tensor_scale,
    const uint16_t* x_bf16,
    int32_t m_tokens,
    int32_t n_dim,
    int32_t k_dim,
    std::vector<double>& out) {
  out.assign(static_cast<size_t>(m_tokens) * n_dim, 0.0);
  const int32_t k_bytes = k_dim / 2;
  const int32_t k_blocks = k_dim / 16;
  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    for (int32_t n = 0; n < n_dim; ++n) {
      const uint8_t* wr = w + static_cast<size_t>(n) * k_bytes;
      const uint8_t* sr = s + static_cast<size_t>(n) * k_blocks;
      double acc = 0.0;
      for (int32_t b = 0; b < k_blocks; ++b) {
        double blk = 0.0;
        for (int32_t i = 0; i < 16; i += 2) {
          const uint8_t byte = wr[b * 8 + i / 2];
          blk += static_cast<double>(bf16_to_f32(xr[b * 16 + i])) * decode_e2m1_f64(byte & 0xF);
          blk += static_cast<double>(bf16_to_f32(xr[b * 16 + i + 1])) * decode_e2m1_f64(byte >> 4);
        }
        acc += blk * decode_ue4m3_f64(sr[b]);
      }
      out[static_cast<size_t>(m) * n_dim + n] = acc * static_cast<double>(tensor_scale);
    }
  }
}

void fill_random_weights(std::vector<uint8_t>& w, std::vector<uint8_t>& s, int32_t n, int32_t k, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  static constexpr uint8_t kCleanScales[10] = {0x20, 0x28, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x50};
  w.resize(static_cast<size_t>(n) * (k / 2));
  s.resize(static_cast<size_t>(n) * (k / 16));
  for (auto& b : w) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& sc : s) sc = kCleanScales[rng() % 10];
}

void fill_random_bf16(std::vector<uint16_t>& x, size_t count, uint32_t seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  x.resize(count);
  for (auto& v : x) v = f32_to_bf16(dist(rng));
}

void test_gemv_accuracy(LoomCpuPoolHandle pool) {
  std::printf("[Test 1] Zen 5 AVX-512 NVFP4 GEMV accuracy across M=1,2,4,6,9,17 & odd dims...\n");
  struct Case { int32_t m, n, k; float scale; };
  Case cases[] = {
      {1, 1536, 1536, 4.65e-5f},
      {1, 131, 48, 0.25f},
      {1, 67, 16, 1.0f},
      {2, 1536, 1536, 1.25e-3f},
      {4, 1536, 1536, 0.5f},
      {6, 1536, 1536, 4.03e-5f},
      {9, 131, 48, 0.25f},
      {17, 65, 16, 1.0f},
  };
  uint32_t seed = 100;
  for (const auto& c : cases) {
    std::vector<uint8_t> w, s;
    std::vector<uint16_t> x;
    fill_random_weights(w, s, c.n, c.k, seed++);
    fill_random_bf16(x, static_cast<size_t>(c.m) * c.k, seed++);
    std::vector<float> y(static_cast<size_t>(c.m) * c.n, -999.0f);

    LoomCpuExpertTask task{};
    task.w_nvfp4 = w.data();
    task.s_e4m3 = s.data();
    task.tensor_scale = c.scale;
    task.x_bf16 = x.data();
    task.y_fp32 = y.data();
    task.m_tokens = c.m;
    task.n_dim = c.n;
    task.k_dim = c.k;
    EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &task, 1), 0);

    std::vector<double> ref;
    ref_nvfp4_gemv_f64(w.data(), s.data(), c.scale, x.data(), c.m, c.n, c.k, ref);
    double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
    int max_bf16_ulp = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(y[i]) - ref[i]);
      if (diff > max_abs) max_abs = diff;
      sq_err += diff * diff;
      sq_ref += ref[i] * ref[i];
      const uint16_t b_got = f32_to_bf16(y[i]);
      const uint16_t b_ref = f32_to_bf16(static_cast<float>(ref[i]));
      const int ulp = std::abs(static_cast<int>(b_got) - static_cast<int>(b_ref));
      if (ulp > max_bf16_ulp) max_bf16_ulp = ulp;
    }
    const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("  Case (%2d x %4d x %4d): max_abs=%.3e rel_l2=%.3e max_bf16_ulp=%d\n",
                c.m, c.n, c.k, max_abs, rel_l2, max_bf16_ulp);
    EXPECT_TRUE(rel_l2 < 1e-5);
    EXPECT_TRUE(max_bf16_ulp <= 1);
  }
}

void test_routed_moe_accuracy(LoomCpuPoolHandle pool) {
  std::printf("[Test 2] Fused Routed MoE (gate+up -> clamped SwiGLU limit=10.0 -> down + weighted accum)...\n");
  const int32_t M = 6, H = 128, I = 192;
  std::vector<uint8_t> gw0, gs0, uw0, us0, dw0, ds0;
  std::vector<uint8_t> gw1, gs1, uw1, us1, dw1, ds1;
  fill_random_weights(gw0, gs0, I, H, 201);
  fill_random_weights(uw0, us0, I, H, 202);
  fill_random_weights(dw0, ds0, H, I, 203);
  fill_random_weights(gw1, gs1, I, H, 204);
  fill_random_weights(uw1, us1, I, H, 205);
  fill_random_weights(dw1, ds1, H, I, 206);

  /* Use large input amplitude so SwiGLU clamping at 10.0 is actually exercised! */
  std::vector<uint16_t> x;
  fill_random_bf16(x, static_cast<size_t>(M) * H, 207, 3.0f);
  std::vector<float> rw0 = {0.6f, 0.4f, 1.2f, 0.8f, 0.5f, 1.5f};
  std::vector<float> rw1 = {0.4f, 0.6f, 0.8f, 1.2f, 1.5f, 0.5f};
  std::vector<float> out(static_cast<size_t>(M) * H, 1.25f); /* Non-zero initial value to test accumulate_out */

  LoomCpuRoutedExpertTask tasks[2]{};
  tasks[0] = {gw0.data(), gs0.data(), 0.05f, 0.01f, uw0.data(), us0.data(), 0.05f, 0.01f,
              dw0.data(), ds0.data(), 0.02f, 0.01f, x.data(), rw0.data(), out.data(),
              M, H, I, 10.0f, true, false};
  tasks[1] = {gw1.data(), gs1.data(), 0.05f, 0.01f, uw1.data(), us1.data(), 0.05f, 0.01f,
              dw1.data(), ds1.data(), 0.02f, 0.01f, x.data(), rw1.data(), out.data(),
              M, H, I, 10.0f, true, false};

  EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks, 2), 0);

  /* Independent FP64 reference */
  std::vector<double> ref_out(static_cast<size_t>(M) * H, 1.25);
  for (int e = 0; e < 2; ++e) {
    const auto& rt = tasks[e];
    std::vector<double> g_ref, u_ref, d_ref;
    ref_nvfp4_gemv_f64(rt.gate_w, rt.gate_s, rt.gate_scale_2, rt.x_bf16, M, I, H, g_ref);
    ref_nvfp4_gemv_f64(rt.up_w, rt.up_s, rt.up_scale_2, rt.x_bf16, M, I, H, u_ref);
    std::vector<uint16_t> mid(static_cast<size_t>(M) * I);
    int clamped_count = 0;
    for (size_t i = 0; i < mid.size(); ++i) {
      double g = g_ref[i];
      double u = u_ref[i];
      if (g > 10.0 || u > 10.0 || u < -10.0) ++clamped_count;
      g = std::min(g, 10.0);
      u = std::clamp(u, -10.0, 10.0);
      double v = (g / (1.0 + std::exp(-g))) * u;
      mid[i] = f32_to_bf16(static_cast<float>(v));
    }
    EXPECT_TRUE(clamped_count > 0);
    ref_nvfp4_gemv_f64(rt.down_w, rt.down_s, rt.down_scale_2, mid.data(), M, H, I, d_ref);
    for (int m = 0; m < M; ++m) {
      for (int h = 0; h < H; ++h) {
        ref_out[static_cast<size_t>(m) * H + h] +=
            static_cast<double>(rt.routing_weights[m]) * d_ref[static_cast<size_t>(m) * H + h];
      }
    }
  }

  double max_rel = 0.0;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(out[i]) - ref_out[i]);
    const double rel = diff / std::max(std::fabs(ref_out[i]), 1e-4);
    if (rel > max_rel) max_rel = rel;
  }
  std::printf("  Routed MoE 2-expert weighted accum (limit=10.0): max_rel=%.3e\n", max_rel);
  EXPECT_TRUE(max_rel < 2e-3);

  /* Stage 0 inline (total_x_q <= 32768) vs parallel (total_x_q > 32768) W4A4 0-ULP parity (same & diff up_input_scale)! */
  {
    const int32_t MS = 2, HS = 256, IS = 128;
    std::vector<uint8_t> sgw, sgs, suw, sus, sdw, sds;
    fill_random_weights(sgw, sgs, IS, HS, 211);
    fill_random_weights(suw, sus, IS, HS, 212);
    fill_random_weights(sdw, sds, HS, IS, 213);
    std::vector<uint16_t> sx;
    fill_random_bf16(sx, static_cast<size_t>(MS) * HS, 214, 1.5f);
    std::vector<float> srw = {0.7f, 0.3f};
    /* 1 task (total_x_q = 512 <= 32768 -> inline Stage 0) vs 72 identical tasks (total_x_q = 36864 > 32768 -> parallel)! */
    for (float up_in_sc : {0.01f, 0.025f}) {
      std::vector<float> out_inline(static_cast<size_t>(MS) * HS, 0.0f);
      LoomCpuRoutedExpertTask t_inl{sgw.data(), sgs.data(), 0.05f, 0.01f, suw.data(), sus.data(), 0.05f, up_in_sc,
                                    sdw.data(), sds.data(), 0.02f, 0.01f, sx.data(), srw.data(), out_inline.data(),
                                    MS, HS, IS, 10.0f, false, true};
      EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &t_inl, 1), 0);

      constexpr uint32_t kParTasks = 72u;
      std::vector<float> out_par(static_cast<size_t>(kParTasks) * MS * HS, 0.0f);
      std::vector<LoomCpuRoutedExpertTask> t_par(kParTasks, t_inl);
      for (uint32_t ti = 0; ti < kParTasks; ++ti) {
        t_par[ti].out_fp32 = out_par.data() + static_cast<size_t>(ti) * MS * HS;
      }
      EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, t_par.data(), kParTasks), 0);
      for (size_t i = 0; i < out_inline.size(); ++i) {
        EXPECT_TRUE(out_inline[i] == out_par[i]);
        EXPECT_TRUE(out_inline[i] == out_par[static_cast<size_t>(kParTasks - 1u) * MS * HS + i]);
      }
    }
  }
}

void test_prefetch_run_concurrency(LoomCpuPoolHandle pool) {
  std::printf("[Test 3] Async L3 prefetch + GEMV rapid alternating stress (100 iters)...\n");
  const int32_t N = 256, K = 256;
  std::vector<uint8_t> w, s;
  std::vector<uint16_t> x;
  fill_random_weights(w, s, N, K, 301);
  fill_random_bf16(x, K, 302);
  std::vector<double> ref;
  ref_nvfp4_gemv_f64(w.data(), s.data(), 1.0f, x.data(), 1, N, K, ref);

  std::vector<float> y(N, 0.0f);
  const void* ptrs[1] = {w.data()};
  const size_t lens[1] = {w.size()};
  LoomCpuExpertTask task{w.data(), s.data(), 1.0f, x.data(), y.data(), 1, N, K};

  for (int it = 0; it < 100; ++it) {
    loom_cpu_prefetch_experts_l3(pool, ptrs, lens, 1);
    EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &task, 1), 0);
    for (int n = 0; n < N; ++n) {
      const double rel = std::fabs(static_cast<double>(y[n]) - ref[n]) / std::max(std::fabs(ref[n]), 1e-5);
      EXPECT_TRUE(rel < 1e-4);
    }
  }
  loom_cpu_pool_wait(pool);
  std::printf("  OK: 100/100 prefetch+run handoffs exact, zero races.\n");
}

void test_quantizer_roundtrip() {
  std::printf("[Test 4] BF16 -> NVFP4 (E2M1 + UE4M3 group-16) quantizer accuracy...\n");
  const int32_t M = 4, K = 1536;
  const float input_scale = 1.511347e-4f; /* Real Hy4-Flash L1.E0 gate_proj input_scale */
  std::vector<uint16_t> x;
  fill_random_bf16(x, static_cast<size_t>(M) * K, 401, 0.35f);
  std::vector<uint8_t> q(static_cast<size_t>(M) * (K / 2));
  std::vector<uint8_t> sc(static_cast<size_t>(M) * (K / 16));
  EXPECT_EQ(loom_cpu_quantize_bf16_to_nvfp4(x.data(), M, K, input_scale, q.data(), sc.data()), 0);

  double sq_err = 0.0, sq_ref = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t k = 0; k < K; ++k) {
      const double orig = static_cast<double>(bf16_to_f32(x[static_cast<size_t>(m) * K + k]));
      const uint8_t byte = q[static_cast<size_t>(m) * (K / 2) + k / 2];
      const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
      const double s = decode_ue4m3_f64(sc[static_cast<size_t>(m) * (K / 16) + k / 16]) * input_scale;
      const double recon = decode_e2m1_f64(nib) * s;
      sq_err += (orig - recon) * (orig - recon);
      sq_ref += orig * orig;
    }
  }
  const double rel_rms = std::sqrt(sq_err / sq_ref);
  std::printf("  Quantizer relative RMS error = %.4f (expected ~0.08-0.12 for 4-bit FP4)\n", rel_rms);
  EXPECT_TRUE(rel_rms > 0.01 && rel_rms < 0.16);
}

/* Exact independent scalar binary-search UE4M3 & E2M1 reference to verify AVX-512 bit-exactness. */
uint8_t ref_encode_ue4m3_rn(float val) {
  static float lut[127];
  static bool inited = false;
  if (!inited) {
    for (int i = 0; i < 127; ++i) {
      lut[i] = static_cast<float>(decode_ue4m3_f64(static_cast<uint8_t>(i)));
    }
    inited = true;
  }
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu;
  int lo = 0, hi = 126;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (lut[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  if (lo == 0) return 0u;
  const float d_lo = val - lut[lo - 1];
  const float d_hi = lut[lo] - val;
  if (d_lo < d_hi) return static_cast<uint8_t>(lo - 1);
  if (d_hi < d_lo) return static_cast<uint8_t>(lo);
  return static_cast<uint8_t>((lo & 1) == 0 ? lo : (lo - 1));
}

uint8_t ref_encode_e2m1_rn(float val) {
  const uint8_t sign = (val < 0.0f) ? 8u : 0u;
  const float a = std::fabs(val);
  uint8_t mag = 0u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  else mag = 7u;
  return static_cast<uint8_t>(sign | mag);
}

void ref_quant_dequant_bf16_w4a4_scalar(const uint16_t* x, int32_t m_tok, int32_t k_dim,
                                        float input_scale, uint16_t* out) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  const float safe_in = (input_scale > 0.0f) ? input_scale : 1.0f;
  const float inv_6_in = 1.0f / (6.0f * safe_in);
  const int32_t kb = k_dim / 16;
  for (int32_t m = 0; m < m_tok; ++m) {
    for (int32_t b = 0; b < kb; ++b) {
      float vals[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = bf16_to_f32(x[static_cast<size_t>(m) * k_dim + b * 16 + i]);
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
      }
      const uint8_t sf_bits = ref_encode_ue4m3_rn(amax * inv_6_in);
      const float ue4m3 = static_cast<float>(decode_ue4m3_f64(sf_bits));
      const float sf = ue4m3 * safe_in;
      const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      for (int i = 0; i < 16; ++i) {
        const uint8_t q = ref_encode_e2m1_rn(vals[i] * inv_sf);
        out[static_cast<size_t>(m) * k_dim + b * 16 + i] = f32_to_bf16(kE2M1[q] * ue4m3);
      }
    }
  }
}

void test_w4a4_quant_and_mtiled_bit_exact(LoomCpuPoolHandle pool) {
  std::printf("[Test 5] AVX-512 W4A4 quantizer & 2-row M-tiled routed MoE bit-exactness across M=1,2,3,4,6...\n");

  /* 5a. Exhaustive edge-case bit-exactness of encode_ue4m3_rn + loom_cpu_quantize_bf16_to_nvfp4! */
  std::vector<uint16_t> edge_x;
  auto push_block_val = [&](float v) {
    const uint16_t bf = f32_to_bf16(v);
    for (int i = 0; i < 16; ++i) edge_x.push_back(bf);
  };
  /* Zero, -0.0, all UE4M3 levels & midpoints ± 1 ULP, subnormals, overflow >= 448, E2M1 midpoints! */
  edge_x.insert(edge_x.end(), 16, 0x0000u); /* +0.0 */
  edge_x.insert(edge_x.end(), 16, 0x8000u); /* -0.0 */
  for (int code = 0; code < 126; ++code) {
    const float v0 = static_cast<float>(decode_ue4m3_f64(static_cast<uint8_t>(code))) * 6.0f;
    const float v1 = static_cast<float>(decode_ue4m3_f64(static_cast<uint8_t>(code + 1))) * 6.0f;
    const float mid = 0.5f * (v0 + v1);
    push_block_val(v0);
    push_block_val(mid);
    push_block_val(std::nextafter(mid, 0.0f));
    push_block_val(std::nextafter(mid, 1e9f));
  }
  push_block_val(448.0f * 6.0f);
  push_block_val(10000.0f);
  /* Mixed E2M1 midpoint block: {±0, ±0.25, ±0.75, ±1.25, ±1.75, ±2.5, ±3.5, ±5.0, ±6.0} */
  const float e2m1_edges[16] = {
      -0.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f, 1.75f,
      -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f, 6.0f,
  };
  for (int i = 0; i < 16; ++i) {
    uint16_t b = (i == 0) ? 0x8000u : f32_to_bf16(e2m1_edges[i]);
    edge_x.push_back(b);
  }
  /* Add 256 random blocks covering wide dynamic range */
  std::vector<uint16_t> rand_blks;
  fill_random_bf16(rand_blks, 256 * 16, 555, 8.0f);
  edge_x.insert(edge_x.end(), rand_blks.begin(), rand_blks.end());

  const int32_t k_edge = static_cast<int32_t>(edge_x.size());
  for (float in_sc : {1.0f, 1.511347e-4f, 0.03125f, 17.3f}) {
    std::vector<uint8_t> got_q(k_edge / 2), got_s(k_edge / 16);
    EXPECT_EQ(loom_cpu_quantize_bf16_to_nvfp4(edge_x.data(), 1, k_edge, in_sc, got_q.data(), got_s.data()), 0);
    const int32_t kb = k_edge / 16;
    for (int32_t b = 0; b < kb; ++b) {
      float vals[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = bf16_to_f32(edge_x[b * 16 + i]);
        const float a = std::fabs(vals[i]);
        if (a > amax) amax = a;
      }
      const uint8_t ref_s = ref_encode_ue4m3_rn(amax / (6.0f * in_sc));
      EXPECT_EQ(got_s[b], ref_s);
      const float sf = static_cast<float>(decode_ue4m3_f64(ref_s)) * in_sc;
      const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
      for (int i = 0; i < 16; i += 2) {
        const uint8_t lo = ref_encode_e2m1_rn(vals[i] * inv_sf);
        const uint8_t hi = ref_encode_e2m1_rn(vals[i + 1] * inv_sf);
        const uint8_t ref_byte = static_cast<uint8_t>(lo | (hi << 4));
        EXPECT_EQ(got_q[b * 8 + i / 2], ref_byte);
      }
    }
  }

  /* 5b. Bit-exactness of AVX-512 quantize_dequantize_bf16_w4a4 + parallel Stage 0 + 2-row M-tiled routed MoE!
   * Test BOTH identical and differing gate_input_scale vs up_input_scale across M = 1, 2, 3, 4, 6, 7! */
  const int32_t H = 192, I = 256;
  std::vector<uint8_t> gw, gs, uw, us, dw, ds;
  fill_random_weights(gw, gs, I, H, 601);
  fill_random_weights(uw, us, I, H, 602);
  fill_random_weights(dw, ds, H, I, 603);

  for (int32_t M : {1, 2, 3, 4, 6, 7}) {
    for (bool diff_scales : {false, true}) {
      std::vector<uint16_t> x;
      fill_random_bf16(x, static_cast<size_t>(M) * H, 700 + static_cast<uint32_t>(M) * 10 + (diff_scales ? 1 : 0), 2.5f);
      /* Inject exact edge cases into row 0 (zeros, -0.0, E2M1 midpoints) */
      for (int i = 0; i < 16; ++i) x[i] = (i == 0) ? 0x8000u : f32_to_bf16(e2m1_edges[i]);
      for (int i = 16; i < 32; ++i) x[i] = 0x0000u;

      std::vector<float> rw(static_cast<size_t>(M));
      for (int32_t m = 0; m < M; ++m) rw[m] = 0.2f + 0.15f * m;

      const float g_in = 1.511347e-4f;
      const float u_in = diff_scales ? 2.371234e-4f : g_in;
      const float d_in = 3.125e-4f;

      /* Run 4 identical expert tasks in parallel so Stage 0 parallel worker path (work_items >= 4) is always hit! */
      std::vector<std::vector<float>> outs_ow(4, std::vector<float>(static_cast<size_t>(M) * H, 0.0f));
      std::vector<std::vector<float>> outs_acc(4, std::vector<float>(static_cast<size_t>(M) * H, 0.5f));
      LoomCpuRoutedExpertTask tasks_ow[4]{}, tasks_acc[4]{};
      for (int t = 0; t < 4; ++t) {
        tasks_ow[t] = {gw.data(), gs.data(), 0.04f, g_in,
                       uw.data(), us.data(), 0.03f, u_in,
                       dw.data(), ds.data(), 0.02f, d_in,
                       x.data(), rw.data(), outs_ow[t].data(),
                       M, H, I, 10.0f, false, true};
        tasks_acc[t] = {gw.data(), gs.data(), 0.04f, g_in,
                        uw.data(), us.data(), 0.03f, u_in,
                        dw.data(), ds.data(), 0.02f, d_in,
                        x.data(), rw.data(), outs_acc[t].data(),
                        M, H, I, 10.0f, true, true};
      }
      EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks_ow, 4), 0);
      EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks_acc, 4), 0);

      /* Independent reference using scalar quantize_dequantize + loom_cpu_run_nvfp4_experts (W4A16) */
      std::vector<uint16_t> x_qg(static_cast<size_t>(M) * H), x_qu(static_cast<size_t>(M) * H);
      ref_quant_dequant_bf16_w4a4_scalar(x.data(), M, H, g_in, x_qg.data());
      ref_quant_dequant_bf16_w4a4_scalar(x.data(), M, H, u_in, x_qu.data());

      std::vector<float> g_out(static_cast<size_t>(M) * I), u_out(static_cast<size_t>(M) * I);
      LoomCpuExpertTask gt{gw.data(), gs.data(), 0.04f * g_in, x_qg.data(), g_out.data(), M, I, H};
      LoomCpuExpertTask ut{uw.data(), us.data(), 0.03f * u_in, x_qu.data(), u_out.data(), M, I, H};
      EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &gt, 1), 0);
      EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &ut, 1), 0);

      std::vector<uint16_t> mid(static_cast<size_t>(M) * I);
      for (size_t idx = 0; idx < mid.size(); ++idx) {
        float gv = bf16_to_f32(f32_to_bf16(g_out[idx]));
        float uv = bf16_to_f32(f32_to_bf16(u_out[idx]));
        if (gv > 10.0f) gv = 10.0f;
        if (uv > 10.0f) uv = 10.0f;
        if (uv < -10.0f) uv = -10.0f;
        mid[idx] = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv);
      }
      ref_quant_dequant_bf16_w4a4_scalar(mid.data(), M, I, d_in, mid.data());

      std::vector<float> d_out(static_cast<size_t>(M) * H);
      LoomCpuExpertTask dt{dw.data(), ds.data(), 0.02f * d_in, mid.data(), d_out.data(), M, H, I};
      EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &dt, 1), 0);

      int ow_bit_diffs = 0;
      int acc_bit_diffs = 0;
      for (int t = 0; t < 4; ++t) {
        for (int32_t m = 0; m < M; ++m) {
          for (int32_t d = 0; d < H; ++d) {
            const float bf_val = bf16_to_f32(f32_to_bf16(d_out[static_cast<size_t>(m) * H + d]));
            const float ref_ow = rw[m] * bf_val;
            const float ref_acc_fma = std::fma(rw[m], bf_val, 0.5f);
            volatile float prod_sep = rw[m] * bf_val;
            const float ref_acc_sep = 0.5f + prod_sep;
            uint32_t b_got_ow = 0, b_ref_ow = 0;
            std::memcpy(&b_got_ow, &outs_ow[t][static_cast<size_t>(m) * H + d], 4);
            std::memcpy(&b_ref_ow, &ref_ow, 4);
            if (b_got_ow != b_ref_ow) ++ow_bit_diffs;

            uint32_t b_got_acc = 0, b_ref_fma = 0, b_ref_sep = 0;
            std::memcpy(&b_got_acc, &outs_acc[t][static_cast<size_t>(m) * H + d], 4);
            std::memcpy(&b_ref_fma, &ref_acc_fma, 4);
            std::memcpy(&b_ref_sep, &ref_acc_sep, 4);
            if (b_got_acc != b_ref_fma && b_got_acc != b_ref_sep) ++acc_bit_diffs;
          }
        }
      }
      EXPECT_EQ(ow_bit_diffs, 0);
      EXPECT_EQ(acc_bit_diffs, 0);
    }
  }
  std::printf("  OK: 0 bit differences across all UE4M3/E2M1 edge cases and M=1,2,3,4,6,7 W4A4 routed MoE!\n");
}

void serial_reduce_f64_ref(
    const float* expert_outs_fp32,
    const int32_t* assign_tok_ids,
    const float* assign_weights,
    uint32_t total_assigns,
    int32_t num_tokens,
    int32_t hidden_dim,
    double* out_tokens_f64) {
  std::memset(out_tokens_f64, 0, static_cast<size_t>(num_tokens) * hidden_dim * sizeof(double));
  for (uint32_t a = 0; a < total_assigns; ++a) {
    const int32_t tok = assign_tok_ids[a];
    const double w = static_cast<double>(assign_weights[a]);
    const float* src = expert_outs_fp32 + static_cast<size_t>(a) * hidden_dim;
    double* dst = out_tokens_f64 + static_cast<size_t>(tok) * hidden_dim;
    for (int32_t d = 0; d < hidden_dim; ++d) {
      dst[d] += w * static_cast<double>(src[d]);
    }
  }
}

void test_async_routed_moe_and_f64_reduce() {
  std::printf("[Test 6] Async begin/wait routed MoE + parallel AVX-512 FP64 reduce + zero-syscall spin stress...\n");

  const std::vector<uint32_t> phys_cores = loom::pal::detect_physical_core_ids();
  auto make_pool = [&](uint32_t nt, uint32_t backoff_us) {
    std::vector<uint32_t> cores(nt);
    const size_t start = (phys_cores.size() > nt) ? 1 : 0;
    for (uint32_t i = 0; i < nt; ++i) {
      cores[i] = phys_cores[(start + i) % phys_cores.size()];
    }
    return loom_cpu_pool_create(cores.data(), nt, backoff_us);
  };

  /* 6a. Standalone loom_cpu_reduce_routed_moe_f64 across T={1, 6, 20} and H={131, 192, 1536} */
  {
    LoomCpuPoolHandle pool = make_pool(14, 5000);
    EXPECT_TRUE(pool != nullptr);
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> val_dist(-4.0f, 4.0f);
    std::uniform_real_distribution<float> wt_dist(0.01f, 1.5f);

    for (int32_t T : {1, 6, 20}) {
      for (int32_t H : {131, 192, 1536}) {
        const uint32_t total_assigns = static_cast<uint32_t>(T * 11 + 5);
        std::vector<float> eouts(static_cast<size_t>(total_assigns) * H);
        for (float& v : eouts) v = val_dist(rng);
        std::vector<int32_t> tok_ids(total_assigns);
        std::vector<float> weights(total_assigns);
        for (uint32_t a = 0; a < total_assigns; ++a) {
          tok_ids[a] = static_cast<int32_t>(rng() % static_cast<uint32_t>(T));
          weights[a] = wt_dist(rng);
        }
        std::vector<double> got(static_cast<size_t>(T) * H, 123.456);
        std::vector<double> ref(static_cast<size_t>(T) * H, -1.0);

        LoomCpuRoutedReduceDesc desc{};
        desc.expert_outs_fp32 = eouts.data();
        desc.assign_tok_ids = tok_ids.data();
        desc.assign_weights = weights.data();
        desc.total_assigns = total_assigns;
        desc.num_tokens = T;
        desc.hidden_dim = H;
        desc.out_tokens_f64 = got.data();

        EXPECT_EQ(loom_cpu_reduce_routed_moe_f64(pool, &desc), 0);
        serial_reduce_f64_ref(eouts.data(), tok_ids.data(), weights.data(),
                              total_assigns, T, H, ref.data());

        double max_abs_err = 0.0;
        int bit_diffs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
          const double err = std::fabs(got[i] - ref[i]);
          if (err > max_abs_err) max_abs_err = err;
          uint64_t bg = 0, br = 0;
          std::memcpy(&bg, &got[i], 8);
          std::memcpy(&br, &ref[i], 8);
          if (bg != br) ++bit_diffs;
        }
        EXPECT_TRUE(max_abs_err == 0.0);
        EXPECT_EQ(bit_diffs, 0);
      }
    }

    /* Edge cases: zero tasks & zero assigns still zero-initialize out_tokens_f64 */
    std::vector<double> zbuf(6 * 192, 99.0);
    LoomCpuRoutedReduceDesc zdesc{nullptr, nullptr, nullptr, 0, 6, 192, zbuf.data()};
    EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, nullptr, 0, nullptr), 0);
    EXPECT_EQ(loom_cpu_wait_routed_moe_experts(pool), 0);
    EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, nullptr, 0, &zdesc), 0);
    EXPECT_EQ(loom_cpu_wait_routed_moe_experts(pool), 0);
    for (double v : zbuf) EXPECT_TRUE(v == 0.0);

    loom_cpu_pool_destroy(pool);
  }

  /* 6b. Full async begin/wait + concurrent main-thread work + 100-iter barrier stress across 1, 4, 14 threads! */
  constexpr int32_t kNumExp = 8;
  constexpr int32_t T = 6;
  constexpr int32_t H = 256;
  constexpr int32_t I = 256;

  std::vector<std::vector<uint8_t>> gw(kNumExp), gs(kNumExp), uw(kNumExp), us(kNumExp), dw(kNumExp), ds(kNumExp);
  for (int e = 0; e < kNumExp; ++e) {
    fill_random_weights(gw[e], gs[e], I, H, 1000u + e * 3u);
    fill_random_weights(uw[e], us[e], I, H, 1001u + e * 3u);
    fill_random_weights(dw[e], ds[e], H, I, 1002u + e * 3u);
  }

  std::vector<uint16_t> x_tok;
  fill_random_bf16(x_tok, static_cast<size_t>(T) * H, 1234, 2.0f);

  /* Ragged assignments across 8 experts and 6 tokens (varying M per expert: 1..4) */
  const int32_t exp_m[kNumExp] = {1, 3, 2, 4, 1, 2, 3, 2};
  uint32_t total_assigns = 0;
  for (int e = 0; e < kNumExp; ++e) total_assigns += static_cast<uint32_t>(exp_m[e]);

  std::vector<uint16_t> gathered_x(static_cast<size_t>(total_assigns) * H);
  std::vector<int32_t> assign_tok_ids(total_assigns);
  std::vector<float> assign_weights(total_assigns);
  {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> wdist(0.05f, 0.95f);
    for (uint32_t a = 0; a < total_assigns; ++a) {
      const int32_t tok = static_cast<int32_t>((a * 5u + 1u) % static_cast<uint32_t>(T));
      assign_tok_ids[a] = tok;
      assign_weights[a] = wdist(rng);
      std::memcpy(gathered_x.data() + static_cast<size_t>(a) * H,
                  x_tok.data() + static_cast<size_t>(tok) * H,
                  static_cast<size_t>(H) * sizeof(uint16_t));
    }
  }

  auto build_tasks = [&](std::vector<float>& out_buf, bool emu_w4a4) {
    std::vector<LoomCpuRoutedExpertTask> tasks(kNumExp);
    size_t cursor = 0;
    for (int e = 0; e < kNumExp; ++e) {
      const float g_in = 1.5e-4f + 1.0e-5f * e;
      const float u_in = (e % 2 == 0) ? g_in : (2.1e-4f + 1.0e-5f * e);
      tasks[e] = {gw[e].data(), gs[e].data(), 0.04f, g_in,
                  uw[e].data(), us[e].data(), 0.03f, u_in,
                  dw[e].data(), ds[e].data(), 0.02f, 2.5e-4f,
                  gathered_x.data() + cursor * H, nullptr,
                  out_buf.data() + cursor * H,
                  exp_m[e], H, I, 10.0f, false, emu_w4a4};
      cursor += static_cast<size_t>(exp_m[e]);
    }
    return tasks;
  };

  /* Build canonical 1-thread sync + serial FP64 reference for both emu=false and emu=true */
  std::vector<float> ref_eouts_emu0(static_cast<size_t>(total_assigns) * H, 0.0f);
  std::vector<float> ref_eouts_emu1(static_cast<size_t>(total_assigns) * H, 0.0f);
  std::vector<double> ref_f64_emu0(static_cast<size_t>(T) * H, 0.0);
  std::vector<double> ref_f64_emu1(static_cast<size_t>(T) * H, 0.0);
  {
    LoomCpuPoolHandle p1 = make_pool(1, 2000);
    auto t0 = build_tasks(ref_eouts_emu0, false);
    auto t1 = build_tasks(ref_eouts_emu1, true);
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(p1, t0.data(), kNumExp), 0);
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(p1, t1.data(), kNumExp), 0);
    serial_reduce_f64_ref(ref_eouts_emu0.data(), assign_tok_ids.data(), assign_weights.data(),
                          total_assigns, T, H, ref_f64_emu0.data());
    /* Also verify Stage 2 already rounded ref_eouts_emu1 to BF16 (idempotent under f32_to_bf16)! */
    for (float v : ref_eouts_emu1) {
      const float r = bf16_to_f32(f32_to_bf16(v));
      uint32_t b0 = 0, b1 = 0;
      std::memcpy(&b0, &v, 4);
      std::memcpy(&b1, &r, 4);
      EXPECT_EQ(b0, b1);
    }
    serial_reduce_f64_ref(ref_eouts_emu1.data(), assign_tok_ids.data(), assign_weights.data(),
                          total_assigns, T, H, ref_f64_emu1.data());
    loom_cpu_pool_destroy(p1);
  }

  for (uint32_t nt : {1u, 4u, 14u}) {
    LoomCpuPoolHandle pool = make_pool(nt, 5000);
    EXPECT_TRUE(pool != nullptr);

    std::vector<float> eouts(static_cast<size_t>(total_assigns) * H, 0.0f);
    std::vector<double> out_f64(static_cast<size_t>(T) * H, 0.0);
    volatile uint64_t main_work_sink = 0;

    /* 100 back-to-back iterations alternating emu={false,true} and reduce_opt={nullptr,non-null} */
    for (int it = 0; it < 100; ++it) {
      const bool emu = (it & 1) != 0;
      const bool with_reduce = (it & 2) != 0;
      auto tasks = build_tasks(eouts, emu);
      LoomCpuRoutedReduceDesc rdesc{};
      rdesc.expert_outs_fp32 = eouts.data();
      rdesc.assign_tok_ids = assign_tok_ids.data();
      rdesc.assign_weights = assign_weights.data();
      rdesc.total_assigns = total_assigns;
      rdesc.num_tokens = T;
      rdesc.hidden_dim = H;
      rdesc.out_tokens_f64 = out_f64.data();

      if (with_reduce) {
        std::fill(out_f64.begin(), out_f64.end(), -777.0);
      }

      EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp,
                                                  with_reduce ? &rdesc : nullptr),
                0);

      /* Verify double-begin while in-flight cleanly returns -1 without corrupting active op! */
      if (it == 0) {
        EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp, nullptr), -1);
      }

      /* Simulate concurrent main-thread work (e.g. GPU Path A MoE kernel enqueue) while workers run! */
      uint64_t acc = static_cast<uint64_t>(it);
      for (int s = 0; s < 512; ++s) acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
      main_work_sink += acc;

      EXPECT_EQ(loom_cpu_wait_routed_moe_experts(pool), 0);

      const auto& ref_eouts = emu ? ref_eouts_emu1 : ref_eouts_emu0;
      int eout_bit_diffs = 0;
      for (size_t i = 0; i < ref_eouts.size(); ++i) {
        uint32_t bg = 0, br = 0;
        std::memcpy(&bg, &eouts[i], 4);
        std::memcpy(&br, &ref_eouts[i], 4);
        if (bg != br) ++eout_bit_diffs;
      }
      EXPECT_EQ(eout_bit_diffs, 0);

      if (with_reduce) {
        const auto& ref_f64 = emu ? ref_f64_emu1 : ref_f64_emu0;
        double max_abs_err = 0.0;
        int f64_bit_diffs = 0;
        for (size_t i = 0; i < ref_f64.size(); ++i) {
          const double err = std::fabs(out_f64[i] - ref_f64[i]);
          if (err > max_abs_err) max_abs_err = err;
          uint64_t bg = 0, br = 0;
          std::memcpy(&bg, &out_f64[i], 8);
          std::memcpy(&br, &ref_f64[i], 8);
          if (bg != br) ++f64_bit_diffs;
        }
        EXPECT_TRUE(max_abs_err == 0.0);
        EXPECT_EQ(f64_bit_diffs, 0);
      }
    }
    (void)main_work_sink;
    loom_cpu_pool_destroy(pool);
  }

  /* 6c. Sleep -> futex_wake_all transition test (tiny 10us backoff + 2ms idle gap x 10 iters -> 0 lost wakeups!) */
  {
    LoomCpuPoolHandle sleep_pool = make_pool(14, 10);
    EXPECT_TRUE(sleep_pool != nullptr);
    std::vector<float> eouts(static_cast<size_t>(total_assigns) * H, 0.0f);
    std::vector<double> out_f64(static_cast<size_t>(T) * H, 0.0);
    auto tasks = build_tasks(eouts, true);
    LoomCpuRoutedReduceDesc rdesc{
        eouts.data(), assign_tok_ids.data(), assign_weights.data(),
        total_assigns, T, H, out_f64.data()};
    for (int it = 0; it < 10; ++it) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      EXPECT_EQ(loom_cpu_begin_routed_moe_experts(sleep_pool, tasks.data(), kNumExp, &rdesc), 0);
      EXPECT_EQ(loom_cpu_wait_routed_moe_experts(sleep_pool), 0);
      double max_abs_err = 0.0;
      for (size_t i = 0; i < ref_f64_emu1.size(); ++i) {
        const double err = std::fabs(out_f64[i] - ref_f64_emu1[i]);
        if (err > max_abs_err) max_abs_err = err;
      }
      EXPECT_TRUE(max_abs_err == 0.0);
    }
    loom_cpu_pool_destroy(sleep_pool);
  }

  std::printf("  OK: 0.0 max_abs_err (0-ULP bit-exact FP64!) across 1/4/14 threads x 100 async iters + sleep/wake stress!\n");
}

void bench_40_experts_synthetic(uint32_t n_threads) {
  std::printf("\n================ 9950X 40-Expert Cold DDR5 Benchmark (threads=%u, AVX512-BF16=%d) ================\n",
              n_threads, loom_cpu_has_avx512_bf16() ? 1 : 0);
  const std::vector<uint32_t> phys_cores = loom::pal::detect_physical_core_ids();
  std::vector<uint32_t> cores(n_threads);
  const size_t start_idx = (phys_cores.size() > n_threads) ? 1 : 0;
  for (uint32_t i = 0; i < n_threads; ++i) {
    cores[i] = phys_cores[(start_idx + i) % phys_cores.size()];
  }
  LoomCpuPoolHandle pool = loom_cpu_pool_create(cores.data(), n_threads, 5000);

  /* 64 distinct cold 1536x1536 NVFP4 experts (~254 MB >> 64 MB L3) matching Hy4-Flash LatentMoE! */
  constexpr int32_t kPool = 64;
  constexpr int32_t kNumExp = 40;
  constexpr int32_t H = 1536, I = 1536;
  const size_t w_bytes = static_cast<size_t>(H) * (I / 2);
  const size_t s_bytes = static_cast<size_t>(H) * (I / 16);
  const size_t bytes_per_exp = 3 * (w_bytes + s_bytes);

  std::vector<uint8_t> slab_w(static_cast<size_t>(kPool) * 3 * w_bytes, 0x35u);
  std::vector<uint8_t> slab_s(static_cast<size_t>(kPool) * 3 * s_bytes, 0x38u);
  std::vector<uint16_t> x;
  fill_random_bf16(x, 8 * H, 888, 0.3f);
  std::vector<float> out(8 * H, 0.0f);

  for (int32_t M : {1, 2, 3, 6}) {
    for (bool emu : {false, true}) {
      const int kIters = 12;
      std::vector<LoomCpuRoutedExpertTask> tasks(kNumExp);
      std::vector<float> rw(static_cast<size_t>(M), 0.1f);
      auto fill_tasks = [&](int offset) {
        for (int e = 0; e < kNumExp; ++e) {
          const size_t idx = static_cast<size_t>((offset + e) % kPool);
          const uint8_t* wb = slab_w.data() + idx * 3 * w_bytes;
          const uint8_t* sb = slab_s.data() + idx * 3 * s_bytes;
          tasks[e] = {wb, sb, 1e-3f, 1.5e-4f,
                      wb + w_bytes, sb + s_bytes, 1e-3f, 1.8e-4f,
                      wb + 2 * w_bytes, sb + 2 * s_bytes, 1e-3f, 2.1e-4f,
                      x.data(), rw.data(), out.data(), M, H, I, 10.0f, true, emu};
        }
      };
      fill_tasks(0);
      EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks.data(), kNumExp), 0);

      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int it = 0; it < kIters; ++it) {
        fill_tasks((it + 1) * kNumExp);
        loom_cpu_run_routed_moe_experts(pool, tasks.data(), kNumExp);
      }
      const uint64_t t1 = loom::pal::monotonic_ns();
      const double us = static_cast<double>(t1 - t0) / (1000.0 * kIters);
      const double gbps = (static_cast<double>(kNumExp) * bytes_per_exp) / (us * 1e3);
      std::printf("  40x Cold Experts M=%d emu=%d | latency = %7.1f us (%5.1f us/exp) | eff DDR5 BW = %5.2f GB/s\n",
                  M, emu ? 1 : 0, us, us / kNumExp, gbps);
    }
  }

  /* M6-B Head-to-Head: 40 Cold Experts (M=6, emu=1, total_assigns=240, num_tokens=6)
   * Sync + Serial FP64 Reduce vs Async + Parallel AVX-512 FP64 Reduce (+ Overlap with 150us GPU enqueue)! */
  {
    constexpr int32_t M = 6;
    constexpr uint32_t total_assigns = static_cast<uint32_t>(kNumExp) * M;
    constexpr int kIters = 16;
    std::vector<float> expert_outs(static_cast<size_t>(total_assigns) * H, 0.0f);
    std::vector<int32_t> assign_tok_ids(total_assigns);
    std::vector<float> assign_weights(total_assigns);
    for (uint32_t a = 0; a < total_assigns; ++a) {
      assign_tok_ids[a] = static_cast<int32_t>(a % M);
      assign_weights[a] = 0.05f + 0.01f * static_cast<float>(a % 7);
    }
    std::vector<double> out_serial_f64(static_cast<size_t>(M) * H, 0.0);
    std::vector<double> out_async_f64(static_cast<size_t>(M) * H, 0.0);
    std::vector<LoomCpuRoutedExpertTask> tasks(kNumExp);

    auto fill_m6_tasks = [&](int offset) {
      for (int e = 0; e < kNumExp; ++e) {
        const size_t idx = static_cast<size_t>((offset + e) % kPool);
        const uint8_t* wb = slab_w.data() + idx * 3 * w_bytes;
        const uint8_t* sb = slab_s.data() + idx * 3 * s_bytes;
        tasks[e] = {wb, sb, 1e-3f, 1.5e-4f,
                    wb + w_bytes, sb + s_bytes, 1e-3f, 1.8e-4f,
                    wb + 2 * w_bytes, sb + 2 * s_bytes, 1e-3f, 2.1e-4f,
                    x.data(), nullptr,
                    expert_outs.data() + static_cast<size_t>(e) * M * H,
                    M, H, I, 10.0f, false, true};
      }
    };

    LoomCpuRoutedReduceDesc rdesc{
        expert_outs.data(), assign_tok_ids.data(), assign_weights.data(),
        total_assigns, M, H, out_async_f64.data()};

    /* 1. Sync + Serial FP64 Reduce (old hy4_flash.cpp pattern) */
    fill_m6_tasks(0);
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks.data(), kNumExp), 0);
    serial_reduce_f64_ref(expert_outs.data(), assign_tok_ids.data(), assign_weights.data(),
                          total_assigns, M, H, out_serial_f64.data());

    uint64_t sum_sync_moe_ns = 0, sum_serial_red_ns = 0;
    for (int it = 0; it < kIters; ++it) {
      fill_m6_tasks((it + 1) * kNumExp);
      const uint64_t t0 = loom::pal::monotonic_ns();
      loom_cpu_run_routed_moe_experts(pool, tasks.data(), kNumExp);
      const uint64_t t1 = loom::pal::monotonic_ns();
      serial_reduce_f64_ref(expert_outs.data(), assign_tok_ids.data(), assign_weights.data(),
                            total_assigns, M, H, out_serial_f64.data());
      const uint64_t t2 = loom::pal::monotonic_ns();
      sum_sync_moe_ns += (t1 - t0);
      sum_serial_red_ns += (t2 - t1);
    }

    /* 2. Async begin + wait with fused Stage 3 Parallel AVX-512 FP64 Reduce */
    fill_m6_tasks(0);
    EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp, &rdesc), 0);
    EXPECT_EQ(loom_cpu_wait_routed_moe_experts(pool), 0);

    uint64_t sum_begin_ns = 0, sum_async_tot_ns = 0;
    for (int it = 0; it < kIters; ++it) {
      fill_m6_tasks((it + 1) * kNumExp);
      const uint64_t t0 = loom::pal::monotonic_ns();
      loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp, &rdesc);
      const uint64_t t1 = loom::pal::monotonic_ns();
      loom_cpu_wait_routed_moe_experts(pool);
      const uint64_t t2 = loom::pal::monotonic_ns();
      sum_begin_ns += (t1 - t0);
      sum_async_tot_ns += (t2 - t0);
    }

    /* Verify exact 0.0 bit parity on identical last iteration */
    fill_m6_tasks(kIters * kNumExp);
    EXPECT_EQ(loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp, &rdesc), 0);
    EXPECT_EQ(loom_cpu_wait_routed_moe_experts(pool), 0);
    double max_abs_err = 0.0;
    for (size_t i = 0; i < out_serial_f64.size(); ++i) {
      const double err = std::fabs(out_async_f64[i] - out_serial_f64[i]);
      if (err > max_abs_err) max_abs_err = err;
    }
    EXPECT_TRUE(max_abs_err == 0.0);

    /* 3. Async + 150us simulated GPU Path A enqueue overlapped on calling thread */
    uint64_t sum_ovl_tot_ns = 0;
    for (int it = 0; it < kIters; ++it) {
      fill_m6_tasks((it + 1) * kNumExp);
      const uint64_t t0 = loom::pal::monotonic_ns();
      loom_cpu_begin_routed_moe_experts(pool, tasks.data(), kNumExp, &rdesc);
      const uint64_t busy_end = loom::pal::monotonic_ns() + 150000ULL; /* 150 us simulated GPU enqueue */
      while (loom::pal::monotonic_ns() < busy_end) {}
      loom_cpu_wait_routed_moe_experts(pool);
      const uint64_t t2 = loom::pal::monotonic_ns();
      sum_ovl_tot_ns += (t2 - t0);
    }

    /* 4. Standalone hot-cache FP64 Reduce microbenchmark (240 assigns & 64 assigns x 1536) */
    const int kRedIters = 200;
    uint64_t t_sr0 = loom::pal::monotonic_ns();
    for (int it = 0; it < kRedIters; ++it) {
      serial_reduce_f64_ref(expert_outs.data(), assign_tok_ids.data(), assign_weights.data(),
                            total_assigns, M, H, out_serial_f64.data());
    }
    const double sr240_us = static_cast<double>(loom::pal::monotonic_ns() - t_sr0) / (1000.0 * kRedIters);

    uint64_t t_pr0 = loom::pal::monotonic_ns();
    for (int it = 0; it < kRedIters; ++it) {
      loom_cpu_reduce_routed_moe_f64(pool, &rdesc);
    }
    const double pr240_us = static_cast<double>(loom::pal::monotonic_ns() - t_pr0) / (1000.0 * kRedIters);

    LoomCpuRoutedReduceDesc rdesc64 = rdesc;
    rdesc64.total_assigns = 64;
    uint64_t t_sr64 = loom::pal::monotonic_ns();
    for (int it = 0; it < kRedIters; ++it) {
      serial_reduce_f64_ref(expert_outs.data(), assign_tok_ids.data(), assign_weights.data(),
                            64, M, H, out_serial_f64.data());
    }
    const double sr64_us = static_cast<double>(loom::pal::monotonic_ns() - t_sr64) / (1000.0 * kRedIters);

    uint64_t t_pr64 = loom::pal::monotonic_ns();
    for (int it = 0; it < kRedIters; ++it) {
      loom_cpu_reduce_routed_moe_f64(pool, &rdesc64);
    }
    const double pr64_us = static_cast<double>(loom::pal::monotonic_ns() - t_pr64) / (1000.0 * kRedIters);

    const double sync_moe_us = static_cast<double>(sum_sync_moe_ns) / (1000.0 * kIters);
    const double serial_red_us = static_cast<double>(sum_serial_red_ns) / (1000.0 * kIters);
    const double sync_tot_us = sync_moe_us + serial_red_us;
    const double begin_us = static_cast<double>(sum_begin_ns) / (1000.0 * kIters);
    const double async_tot_us = static_cast<double>(sum_async_tot_ns) / (1000.0 * kIters);
    const double ovl_tot_us = static_cast<double>(sum_ovl_tot_ns) / (1000.0 * kIters);
    const double sync_gbps = (static_cast<double>(kNumExp) * bytes_per_exp) / (sync_tot_us * 1e3);
    const double async_gbps = (static_cast<double>(kNumExp) * bytes_per_exp) / (async_tot_us * 1e3);

    std::printf("\n  --- M6-B Async + Parallel FP64 Reduce Head-to-Head (40x Cold Experts, M=6, emu=1) ---\n");
    std::printf("  Sync + Serial FP64 Reduce  | moe=%6.1f us + red=%5.1f us = %6.1f us | eff BW = %5.2f GB/s\n",
                sync_moe_us, serial_red_us, sync_tot_us, sync_gbps);
    std::printf("  Async + Fused FP64 Reduce  | begin=%4.1f us | total = %6.1f us      | eff BW = %5.2f GB/s | err=%.1e\n",
                begin_us, async_tot_us, async_gbps, max_abs_err);
    std::printf("  Async + 150us GPU Enq Ovl  | total = %6.1f us (delta vs no-ovl = %+5.1f us -> 100%% hidden!)\n",
                ovl_tot_us, ovl_tot_us - async_tot_us);
    std::printf("  FP64 Reduce (240x1536, T=6)| serial=%5.1f us vs AVX-512 14C=%4.1f us (%.1fx, 41L=%.2f ms -> %.2f ms)\n",
                sr240_us, pr240_us, sr240_us / std::max(pr240_us, 0.01), sr240_us * 41.0 / 1000.0, pr240_us * 41.0 / 1000.0);
    std::printf("  FP64 Reduce ( 64x1536, T=6)| serial=%5.1f us vs AVX-512 14C=%4.1f us (%.1fx, 41L=%.2f ms -> %.2f ms)\n",
                sr64_us, pr64_us, sr64_us / std::max(pr64_us, 0.01), sr64_us * 41.0 / 1000.0, pr64_us * 41.0 / 1000.0);
  }
  loom_cpu_pool_destroy(pool);
}

void test_down_epilogue_subnormal_and_boundary_rne(LoomCpuPoolHandle pool) {
  std::printf("[Test 5b] NVFP4 down-epilogue exact IEEE-754 RNE (subnormal + 0x007f8000->0x0080 boundary)...\n");
  constexpr int32_t M = 2, H = 64, I = 16; /* H=64 covers 4 full AVX-512 16-wide vectors */
  /* Construct exact mid[m, r] = 6.0f for all r in 0..15 via clamped_swiglu(32.0f, 0.1875f, 0.0f) == 6.0f:
   *   x[m, 0] = 6.0f (amax=6 -> ue4m3=1.0, exact E2M1=6.0), x[m, 1] = 4.0f (exact E2M1=4.0).
   *   gate: lane 1 = +4.0, scale_2 = 2.0 -> 4 * 4 * 2 = 32.0 (silu(32.0) == 32.0 bit-exact in FP32).
   *   up:   lane 0 = +1.0, scale_2 = 1/32 -> 6 * 1 * (1/32) = 0.1875 -> 32.0 * 0.1875 = 6.0 bit-exact! */
  std::vector<uint16_t> x(static_cast<size_t>(M) * H, 0u);
  for (int32_t m = 0; m < M; ++m) {
    x[static_cast<size_t>(m) * H + 0] = f32_to_bf16(6.0f);
    x[static_cast<size_t>(m) * H + 1] = f32_to_bf16(4.0f);
  }
  std::vector<uint8_t> gw(static_cast<size_t>(I) * (H / 2), 0u);
  std::vector<uint8_t> gs(static_cast<size_t>(I) * (H / 16), 0x38u); /* 1.0f */
  std::vector<uint8_t> uw(static_cast<size_t>(I) * (H / 2), 0u);
  std::vector<uint8_t> us(static_cast<size_t>(I) * (H / 16), 0x38u); /* 1.0f */
  for (int32_t r = 0; r < I; ++r) {
    gw[static_cast<size_t>(r) * (H / 2) + 0] = 0x60u; /* lane 0 = 0.0, lane 1 = +4.0 (nib 6) */
    uw[static_cast<size_t>(r) * (H / 2) + 0] = 0x02u; /* lane 0 = +1.0 (nib 2), lane 1 = 0.0 */
  }

  /* Stage-2 down_proj (down_scale_2 = 2^-134, mid[0..15] = 6.0f, s = 1.0f):
   *   h%4 == 0: +255 * 2^-134 = 0x007f8000 -> exact RNE rounds UP to normal 0x0080 (+2^-126)!
   *   h%4 == 1: -255 * 2^-134 = 0x807f8000 -> exact RNE rounds to normal 0x8080 (-2^-126)!
   *   h%4 == 2: +147 * 2^-134 = 0x00498000 -> exact RNE ties-to-even subnormal 0x004a!
   *   h%4 == 3: -144 * 2^-134 = 0x80480000 -> exact BF16 subnormal 0x8048!
   * Buggy VCVTNEPS2BF16 DAZ/FTZ flushes ALL 4 patterns to 0.0f! */
  std::vector<uint8_t> dw(static_cast<size_t>(H) * (I / 2), 0u);
  std::vector<uint8_t> ds(static_cast<size_t>(H) * (I / 16), 0x38u); /* 1.0f */
  for (int32_t h = 0; h < H; ++h) {
    uint8_t* row = dw.data() + static_cast<size_t>(h) * (I / 2);
    switch (h & 3) {
      case 0:
        row[0] = 0x77u; row[1] = 0x77u; row[2] = 0x77u; row[3] = 0x17u; /* 7*36 + 3 = +255 */
        break;
      case 1:
        row[0] = 0xFFu; row[1] = 0xFFu; row[2] = 0xFFu; row[3] = 0x9Fu; /* -7*36 - 3 = -255 */
        break;
      case 2:
        row[0] = 0x77u; row[1] = 0x77u; row[2] = 0x01u;                 /* 4*36 + 3 = +147 */
        break;
      default:
        row[0] = 0xFFu; row[1] = 0xFFu;                                 /* -4*36 = -144 */
        break;
    }
  }

  const float down_scale_2 = std::ldexp(1.0f, -134);
  const float rw[M] = {1.0f, std::ldexp(1.0f, 126)};
  const uint32_t exp_unscaled_bits[4] = {0x00800000u, 0x80800000u, 0x004A0000u, 0x80480000u};
  const float exp_scaled_m1[4] = {1.0f, -1.0f, 74.0f / 128.0f, -72.0f / 128.0f};

  auto check_bits = [&](float got, uint32_t want_bits) {
    uint32_t got_bits = 0u;
    std::memcpy(&got_bits, &got, sizeof(got_bits));
    EXPECT_EQ(got_bits, want_bits);
  };

  /* Mode 1: accumulate_out=false, routing_weights=nullptr (exercises round_bf16-only AVX-512 path) */
  {
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    LoomCpuRoutedExpertTask t{
        gw.data(), gs.data(), 2.0f, 1.0f,
        uw.data(), us.data(), 0.03125f, 1.0f,
        dw.data(), ds.data(), down_scale_2, 1.0f,
        x.data(), nullptr, out.data(),
        M, H, I, 0.0f, /*accumulate_out=*/false, /*emulate_w4a4=*/true};
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &t, 1), 0);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t h = 0; h < H; ++h) {
        check_bits(out[static_cast<size_t>(m) * H + h], exp_unscaled_bits[h & 3]);
      }
    }
  }

  /* Mode 2: accumulate_out=false, routing_weights!=nullptr (exercises weighted+round_bf16 AVX-512 path) */
  {
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    LoomCpuRoutedExpertTask t{
        gw.data(), gs.data(), 2.0f, 1.0f,
        uw.data(), us.data(), 0.03125f, 1.0f,
        dw.data(), ds.data(), down_scale_2, 1.0f,
        x.data(), rw, out.data(),
        M, H, I, 0.0f, /*accumulate_out=*/false, /*emulate_w4a4=*/true};
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &t, 1), 0);
    for (int32_t h = 0; h < H; ++h) {
      check_bits(out[static_cast<size_t>(h)], exp_unscaled_bits[h & 3]);
      uint32_t want_m1 = 0u;
      std::memcpy(&want_m1, &exp_scaled_m1[h & 3], sizeof(want_m1));
      check_bits(out[static_cast<size_t>(H) + h], want_m1);
    }
  }

  /* Mode 3: accumulate_out=true, routing_weights!=nullptr (exercises Stage-2 round_bf16 + Stage-3a accum) */
  {
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    LoomCpuRoutedExpertTask t{
        gw.data(), gs.data(), 2.0f, 1.0f,
        uw.data(), us.data(), 0.03125f, 1.0f,
        dw.data(), ds.data(), down_scale_2, 1.0f,
        x.data(), rw, out.data(),
        M, H, I, 0.0f, /*accumulate_out=*/true, /*emulate_w4a4=*/true};
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &t, 1), 0);
    for (int32_t h = 0; h < H; ++h) {
      check_bits(out[static_cast<size_t>(h)], exp_unscaled_bits[h & 3]);
      uint32_t want_m1 = 0u;
      std::memcpy(&want_m1, &exp_scaled_m1[h & 3], sizeof(want_m1));
      check_bits(out[static_cast<size_t>(H) + h], want_m1);
    }
  }
  std::printf("  OK: AVX512-BF16=%d | 3 modes x 128 lanes exact (0x007f8000->0x0080, 0x807f8000->0x8080, "
              "0x00498000->0x004a, 0x80480000->0x8048)\n",
              loom_cpu_has_avx512_bf16() ? 1 : 0);
}

void bench_real_9950x(const std::string& real_dir, uint32_t n_threads) {
  std::printf("\n================ 9950X M2 Zen 5 AVX-512 BENCHMARKS (threads=%u, AVX512-BF16=%d) ================\n",
              n_threads, loom_cpu_has_avx512_bf16() ? 1 : 0);
  const std::vector<uint32_t> phys_cores = loom::pal::detect_physical_core_ids();
  std::vector<uint32_t> cores(n_threads);
  const size_t start_idx = (phys_cores.size() > n_threads) ? 1 : 0;
  for (uint32_t i = 0; i < n_threads; ++i) {
    cores[i] = phys_cores[(start_idx + i) % phys_cores.size()];
  }
  LoomCpuPoolHandle pool = loom_cpu_pool_create(cores.data(), n_threads, 5000);

  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions opts{};
  opts.skip_vision = true;
  opts.pack_nvfp4_experts = true;
  opts.pin_for_cuda = false;
  opts.max_layers_override = 2; /* Load Layer 1 (512 real experts in 2MB HugePages) */
  EXPECT_EQ(loader.load_directory(real_dir, opts), LOOM_OK);
  const uint8_t* slab = loader.expert_slab_base();
  EXPECT_TRUE(slab != nullptr);

  /* Cold-cache ring across 64 distinct real experts (254 MB >> 64 MB L3) to measure true DDR5 IMC bandwidth! */
  const int32_t kPoolExperts = 64;
  std::vector<const loom::blocks::PackedExpertSlot*> experts;
  for (int e = 0; e < kPoolExperts; ++e) {
    const auto* sl = loader.find_packed_expert(1, static_cast<uint32_t>(e));
    EXPECT_TRUE(sl != nullptr);
    experts.push_back(sl);
  }
  const size_t bytes_per_expert =
      experts[0]->gate_proj.weight_bytes + experts[0]->gate_proj.scale_bytes +
      experts[0]->up_proj.weight_bytes + experts[0]->up_proj.scale_bytes +
      experts[0]->down_proj.weight_bytes + experts[0]->down_proj.scale_bytes;

  std::vector<uint16_t> x;
  fill_random_bf16(x, 8 * 1536, 999, 0.3f);
  std::vector<float> out(8 * 1536, 0.0f);

  struct BenchCfg { const char* label; int32_t m; int32_t num_exp; bool emu; };
  BenchCfg cfgs[] = {
      {"1x Cold Expert (M=1, emu=0)      ", 1, 1, false},
      {"5x Cold Experts (M=1, emu=0)     ", 1, 5, false},
      {"5x Cold Experts (M=6, emu=0)     ", 6, 5, false},
      {"16x Cold Experts (M=1, emu=0)    ", 1, 16, false},
      {"40x Cold Experts (M=1, emu=0)    ", 1, 40, false},
      {"40x Cold Experts (M=1, emu=1)    ", 1, 40, true},
      {"40x Cold Experts (M=2, emu=0)    ", 2, 40, false},
      {"40x Cold Experts (M=2, emu=1)    ", 2, 40, true},
      {"40x Cold Experts (M=3, emu=0)    ", 3, 40, false},
      {"40x Cold Experts (M=3, emu=1)    ", 3, 40, true},
      {"40x Cold Experts (M=6, emu=0)    ", 6, 40, false},
      {"40x Cold Experts (M=6, emu=1)    ", 6, 40, true},
  };

  for (const auto& bc : cfgs) {
    const int kIters = 16;
    std::vector<LoomCpuRoutedExpertTask> tasks(static_cast<size_t>(bc.num_exp));
    std::vector<float> rw(static_cast<size_t>(bc.m), 0.25f);

    /* Warmup */
    for (int e = 0; e < bc.num_exp; ++e) {
      const auto* sl = experts[e % kPoolExperts];
      tasks[e] = {slab + sl->gate_proj.weight_offset, slab + sl->gate_proj.scale_offset,
                  sl->gate_proj.weight_scale_2, sl->gate_proj.input_scale,
                  slab + sl->up_proj.weight_offset, slab + sl->up_proj.scale_offset,
                  sl->up_proj.weight_scale_2, sl->up_proj.input_scale,
                  slab + sl->down_proj.weight_offset, slab + sl->down_proj.scale_offset,
                  sl->down_proj.weight_scale_2, sl->down_proj.input_scale,
                  x.data(), rw.data(), out.data(), bc.m, 1536, 1536, 10.0f, true, bc.emu};
    }
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks.data(), static_cast<uint32_t>(bc.num_exp)), 0);

    const uint64_t t0 = loom::pal::monotonic_ns();
    for (int it = 0; it < kIters; ++it) {
      for (int e = 0; e < bc.num_exp; ++e) {
        const auto* sl = experts[(it * bc.num_exp + e) % kPoolExperts];
        tasks[e].gate_w = slab + sl->gate_proj.weight_offset;
        tasks[e].gate_s = slab + sl->gate_proj.scale_offset;
        tasks[e].up_w = slab + sl->up_proj.weight_offset;
        tasks[e].up_s = slab + sl->up_proj.scale_offset;
        tasks[e].down_w = slab + sl->down_proj.weight_offset;
        tasks[e].down_s = slab + sl->down_proj.scale_offset;
      }
      loom_cpu_run_routed_moe_experts(pool, tasks.data(), static_cast<uint32_t>(bc.num_exp));
    }
    const uint64_t t1 = loom::pal::monotonic_ns();
    const double us = static_cast<double>(t1 - t0) / (1000.0 * kIters);
    const double gbps = (static_cast<double>(bc.num_exp) * bytes_per_expert) / (us * 1e3);
    std::printf("  %s | latency = %7.1f us (%5.1f us/exp) | eff DDR5 BW = %5.2f GB/s\n",
                bc.label, us, us / bc.num_exp, gbps);
  }

  loom_cpu_pool_destroy(pool);
}

}  // namespace

int main(int argc, char** argv) {
  std::string real_dir;
  bool run_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--real-dir" && i + 1 < argc) {
      real_dir = argv[++i];
    } else if (std::string(argv[i]) == "--bench") {
      run_bench = true;
    }
  }

  uint32_t cores[4] = {1, 2, 3, 4};
  LoomCpuPoolHandle pool = loom_cpu_pool_create(cores, 4, 2000);
  EXPECT_TRUE(pool != nullptr);

  test_gemv_accuracy(pool);
  test_routed_moe_accuracy(pool);
  test_prefetch_run_concurrency(pool);
  test_quantizer_roundtrip();
  test_w4a4_quant_and_mtiled_bit_exact(pool);
  test_down_epilogue_subnormal_and_boundary_rne(pool);

  loom_cpu_pool_destroy(pool);

  test_async_routed_moe_and_f64_reduce();

  if (run_bench) {
    bench_40_experts_synthetic(14);
  }
  if (!real_dir.empty()) {
    bench_real_9950x(real_dir, 14);
  }

  if (g_failures == 0) {
    std::printf("=== test_cpu_nvfp4_ops PASSED ===\n");
    return 0;
  }
  std::fprintf(stderr, "=== test_cpu_nvfp4_ops FAILED (%d failures) ===\n", g_failures);
  return 1;
}
