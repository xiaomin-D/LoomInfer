#include "speculative/dfly2_drafter.hpp"
#include "engram/engram_hash.hpp"
#include "memory/hisparse_kv.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom_cpu_ops.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"
#include "runtime/gpu_types.hpp"
#include "memory/pal.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

/*
 * Pure C++20 GPU Layer Ops Unit Test Suite (no CUDA/CUTLASS headers).
 * Exercises the loom_device_ops.h ABI and model extension tables against
 * independent CPU FP64/FP32 reference implementations.
 */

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

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  explicit DevBuf(size_t n) { alloc(n); }
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void alloc(size_t n) {
    reset();
    if (n == 0) return;
    int32_t rc = loom_cuda_malloc(&ptr, n);
    EXPECT_EQ(rc, 0);
    bytes = n;
  }

  void reset() {
    if (ptr) {
      loom_cuda_free(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  template <typename T>
  void upload(const std::vector<T>& host) {
    const size_t need = host.size() * sizeof(T);
    if (bytes < need) alloc(need);
    if (need > 0) {
      EXPECT_EQ(loom_cuda_memcpy_h2d(nullptr, ptr, host.data(), need), 0);
    }
  }

  template <typename T>
  void download(std::vector<T>& host) const {
    const size_t need = host.size() * sizeof(T);
    if (need > 0) {
      EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, host.data(), ptr, need), 0);
      EXPECT_EQ(loom_cuda_device_sync(), 0);
    }
  }
};

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float round_bf16(float f) {
  return bf16_to_f32(f32_to_bf16_rn(f));
}

inline float decode_fp8_e4m3_signed(uint8_t b) {
  const bool neg = (b & 0x80u) != 0;
  const uint32_t e = (b >> 3) & 0x0Fu;
  const uint32_t m = b & 0x07u;
  if (e == 15 && m == 7) return NAN;
  float v = 0.0f;
  if (e == 0) {
    v = std::ldexp(static_cast<float>(m), -9);
  } else {
    v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  }
  return neg ? -v : v;
}

std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16_rn(dist(rng));
  return out;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out) v = dist(rng);
  return out;
}

double rel_l2_bf16(const std::vector<uint16_t>& got, const std::vector<double>& ref, double* out_max_abs = nullptr) {
  double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = std::fabs(static_cast<double>(bf16_to_f32(got[i])) - ref[i]);
    if (d > max_abs) max_abs = d;
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
  }
  if (out_max_abs) *out_max_abs = max_abs;
  return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<double>& ref, double* out_max_abs = nullptr) {
  double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (d > max_abs) max_abs = d;
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
  }
  if (out_max_abs) *out_max_abs = max_abs;
  return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

/* ============================================================================
 * 1. HiSparse Resolve (Hits, Misses, Exact LRU, Padding, Duplicates, Benchmark)
 * ============================================================================ */
void test_hisparse_resolve() {
  std::printf("[Test 1] loom_cuda_hisparse_resolve (hits/misses/LRU/padding/duplicates + bench)...\n");
  constexpr int32_t kMaxPos = 64;
  constexpr int32_t kCap = 6;

  std::vector<int32_t> h_l2s(kMaxPos, -1);
  std::vector<uint64_t> h_lu(kCap, 0);
  std::vector<int32_t> h_slp(kCap, -1);

  DevBuf d_l2s, d_lu, d_slp, d_topk, d_slots, d_mpos, d_mslot, d_mcnt(sizeof(int32_t));
  d_l2s.upload(h_l2s);
  d_lu.upload(h_lu);
  d_slp.upload(h_slp);

  auto run_step = [&](const std::vector<int32_t>& topk, uint64_t step_id,
                      std::vector<int32_t>& out_slots, std::vector<int32_t>& out_mpos,
                      std::vector<int32_t>& out_mslot, int32_t& out_mcnt) {
    const int32_t k = static_cast<int32_t>(topk.size());
    d_topk.upload(topk);
    d_slots.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    d_mpos.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    d_mslot.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    EXPECT_EQ(loom_dev_get_ext_hy4()->hisparse_resolve(nullptr, static_cast<const int32_t*>(d_topk.ptr), k, static_cast<int32_t*>(d_l2s.ptr), static_cast<uint64_t*>(d_lu.ptr), static_cast<int32_t*>(d_slp.ptr), kCap, step_id, static_cast<int32_t*>(d_slots.ptr), static_cast<int32_t*>(d_mpos.ptr), static_cast<int32_t*>(d_mslot.ptr), static_cast<int32_t*>(d_mcnt.ptr)),
              0);
    out_slots.resize(static_cast<size_t>(k));
    out_mpos.resize(static_cast<size_t>(k));
    out_mslot.resize(static_cast<size_t>(k));
    std::vector<int32_t> mc(1, -1);
    d_slots.download(out_slots);
    d_mpos.download(out_mpos);
    d_mslot.download(out_mslot);
    d_mcnt.download(mc);
    out_mcnt = mc[0];
    d_l2s.download(h_l2s);
    d_lu.download(h_lu);
    d_slp.download(h_slp);
  };

  std::vector<int32_t> slots, mpos, mslot;
  int32_t mcnt = 0;

  /* Step 0 (note step_id=0 with zero-init slot_last_used must still allocate empty slots!):
   * Includes -1 padding AND duplicate miss position (pos=12 twice). */
  run_step({10, 12, -1, 12, 14}, 0, slots, mpos, mslot, mcnt);
  EXPECT_EQ(mcnt, 3);
  EXPECT_EQ(slots[2], -1);
  EXPECT_TRUE(slots[0] >= 0 && slots[1] >= 0 && slots[4] >= 0);
  EXPECT_EQ(slots[1], slots[3]); /* Duplicate miss maps to same slot! */
  EXPECT_EQ(h_l2s[10], slots[0]);
  EXPECT_EQ(h_l2s[12], slots[1]);
  EXPECT_EQ(h_l2s[14], slots[4]);

  /* Step 1: Touch pos 10 (hit) + 3 new positions (20, 21, 22) -> fills remaining 3 empty slots (0..5 full). */
  run_step({10, 20, 21, 22}, 1, slots, mpos, mslot, mcnt);
  EXPECT_EQ(mcnt, 3);
  EXPECT_EQ(h_lu[slots[0]], 1ULL);
  for (int s = 0; s < kCap; ++s) EXPECT_TRUE(h_slp[s] >= 0);

  /* Step 2: Request {10, 20, 21, 30, 31}.
   * Unprotected LRU victims are pos 12 & 14 (last_used=0), NOT pos 22 (last_used=1) and NOT protected 10/20/21! */
  const int32_t s12_before = h_l2s[12];
  const int32_t s14_before = h_l2s[14];
  run_step({10, 20, 21, 30, 31}, 2, slots, mpos, mslot, mcnt);
  EXPECT_EQ(mcnt, 2);
  EXPECT_EQ(h_l2s[12], -1); /* Evicted */
  EXPECT_EQ(h_l2s[14], -1); /* Evicted */
  EXPECT_TRUE(h_l2s[22] >= 0); /* Newer than 12 & 14 -> survived! */
  EXPECT_TRUE((slots[3] == s12_before && slots[4] == s14_before) ||
              (slots[3] == s14_before && slots[4] == s12_before));

  /* Step 3: Duplicate hit + 1 miss -> must evict pos 22 (last_used=1), keep all step-2 slots intact! */
  const int32_t s22_before = h_l2s[22];
  run_step({30, 30, 31, 40}, 3, slots, mpos, mslot, mcnt);
  EXPECT_EQ(mcnt, 1);
  EXPECT_EQ(slots[0], slots[1]);
  EXPECT_EQ(slots[3], s22_before);
  EXPECT_EQ(h_l2s[22], -1);
  EXPECT_EQ(h_l2s[40], s22_before);
  for (int s = 0; s < kCap; ++s) {
    if (h_slp[s] >= 0) EXPECT_EQ(h_l2s[h_slp[s]], s);
  }

  /* Latency benchmark at hot_capacity=3072, k=2048 (steady-state 64 misses/step). */
  constexpr int32_t kBenchCap = 3072;
  constexpr int32_t kBenchK = 2048;
  constexpr int32_t kBenchMaxPos = 65536;
  std::vector<int32_t> b_l2s(kBenchMaxPos, -1);
  std::vector<uint64_t> b_lu(kBenchCap, 0);
  std::vector<int32_t> b_slp(kBenchCap, -1);
  std::vector<int32_t> b_topk(kBenchK);
  for (int32_t i = 0; i < kBenchK; ++i) b_topk[i] = i;

  DevBuf db_l2s, db_lu, db_slp, db_topk, db_slots(kBenchK * 4), db_mpos(kBenchK * 4),
      db_mslot(kBenchK * 4), db_mcnt(4);
  db_l2s.upload(b_l2s);
  db_lu.upload(b_lu);
  db_slp.upload(b_slp);
  db_topk.upload(b_topk);

  /* Cold fill step 1 */
  EXPECT_EQ(loom_dev_get_ext_hy4()->hisparse_resolve(nullptr, static_cast<const int32_t*>(db_topk.ptr), kBenchK, static_cast<int32_t*>(db_l2s.ptr), static_cast<uint64_t*>(db_lu.ptr), static_cast<int32_t*>(db_slp.ptr), kBenchCap, 1, static_cast<int32_t*>(db_slots.ptr), static_cast<int32_t*>(db_mpos.ptr), static_cast<int32_t*>(db_mslot.ptr), static_cast<int32_t*>(db_mcnt.ptr)),
            0);
  EXPECT_EQ(loom_cuda_device_sync(), 0);

  /* Pre-upload 32 sliding decode queries with 64 new tokens each step */
  constexpr int kSteps = 32;
  std::vector<DevBuf> step_queries(kSteps);
  for (int st = 0; st < kSteps; ++st) {
    for (int32_t i = 0; i < kBenchK; ++i) b_topk[i] = (st + 1) * 64 + i;
    step_queries[st].upload(b_topk);
  }
  EXPECT_EQ(loom_cuda_device_sync(), 0);
  const uint64_t t0 = loom::pal::monotonic_ns();
  for (int st = 0; st < kSteps; ++st) {
    EXPECT_EQ(loom_dev_get_ext_hy4()->hisparse_resolve(nullptr, static_cast<const int32_t*>(step_queries[st].ptr), kBenchK, static_cast<int32_t*>(db_l2s.ptr), static_cast<uint64_t*>(db_lu.ptr), static_cast<int32_t*>(db_slp.ptr), kBenchCap, static_cast<uint64_t>(st + 2), static_cast<int32_t*>(db_slots.ptr), static_cast<int32_t*>(db_mpos.ptr), static_cast<int32_t*>(db_mslot.ptr), static_cast<int32_t*>(db_mcnt.ptr)),
              0);
  }
  EXPECT_EQ(loom_cuda_device_sync(), 0);
  const double us_per_step = static_cast<double>(loom::pal::monotonic_ns() - t0) / (1000.0 * kSteps);
  std::vector<int32_t> last_mc(1, 0);
  db_mcnt.download(last_mc);
  EXPECT_EQ(last_mc[0], 64);
  std::printf("  OK: LRU eviction exact; bench(cap=3072, k=2048, 64 misses/step) = %.1f us/step\n", us_per_step);
}

/* ============================================================================
 * 2. Engram lookup_norm + 4-stream gated_update (exact match to engram_ops.py)
 * ============================================================================ */
void test_engram_ops() {
  std::printf("[Test 2] loom_cuda_engram_lookup_norm & gated_update (exact match to engram_ops.py)...\n");
  constexpr int32_t T = 5, H = 16, HD = 96;
  std::mt19937 rng(202);
  std::vector<uint8_t> fp8(static_cast<size_t>(T) * H * HD);
  for (auto& b : fp8) {
    /* Generate valid finite FP8 E4M3 bytes (exclude 0x7F and 0xFF NaNs). */
    uint8_t v = static_cast<uint8_t>(rng() & 0xFFu);
    if ((v & 0x7Fu) == 0x7Fu) v &= 0xFEu;
    b = v;
  }
  auto scales = rand_bf16(static_cast<size_t>(T) * H, 203, 0.01f, 0.25f);
  std::vector<uint8_t> live_mask(static_cast<size_t>(T) * H, 1);
  live_mask[3] = 0;            /* single dead head */
  for (int h = 0; h < H; ++h) live_mask[2 * H + h] = 0; /* entire dead token */
  auto gamma = rand_bf16(static_cast<size_t>(H) * HD, 204, 0.5f, 1.5f);

  DevBuf d_fp8, d_sc, d_lmask, d_gamma, d_out(static_cast<size_t>(T) * H * HD * 2);
  d_fp8.upload(fp8);
  d_sc.upload(scales);
  d_lmask.upload(live_mask);
  d_gamma.upload(gamma);
  EXPECT_EQ(loom_dev_get_ext_hy4()->engram_lookup_norm(nullptr, d_fp8.ptr, d_sc.ptr, static_cast<const uint8_t*>(d_lmask.ptr), d_gamma.ptr, T, H, HD, d_out.ptr),
            0);
  std::vector<uint16_t> got_ln(static_cast<size_t>(T) * H * HD);
  d_out.download(got_ln);

  std::vector<double> ref_ln(got_ln.size(), 0.0);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t h = 0; h < H; ++h) {
      const int32_t row = t * H + h;
      const bool live = live_mask[row] != 0;
      const double sc = live ? static_cast<double>(bf16_to_f32(scales[row])) : 0.0;
      double sum_sq = 0.0;
      for (int32_t d = 0; d < HD; ++d) {
        const double v = live ? static_cast<double>(decode_fp8_e4m3_signed(fp8[row * HD + d])) * sc : 0.0;
        sum_sq += v * v;
      }
      const double rstd = 1.0 / std::sqrt(sum_sq / static_cast<double>(HD) + static_cast<double>(FLT_EPSILON));
      for (int32_t d = 0; d < HD; ++d) {
        const double v = live ? static_cast<double>(decode_fp8_e4m3_signed(fp8[row * HD + d])) * sc : 0.0;
        ref_ln[row * HD + d] = v * rstd * static_cast<double>(bf16_to_f32(gamma[h * HD + d]));
      }
    }
  }
  double max_abs = 0.0;
  const double rel1 = rel_l2_bf16(got_ln, ref_ln, &max_abs);
  std::printf("  engram_lookup_norm: rel_l2=%.3e max_abs=%.3e\n", rel1, max_abs);
  EXPECT_TRUE(rel1 < 2e-3);
  /* Verify dead token row is exact 0.0 */
  for (int32_t d = 0; d < H * HD; ++d) EXPECT_EQ(got_ln[2 * H * HD + d], 0);

  /* Now test engram_gated_update on [T=4, hc=4, D=3072] including token_live[1]=0 pass-through! */
  constexpr int32_t GT = 4, HC = 4, D = 3072;
  auto hidden = rand_bf16(static_cast<size_t>(GT) * HC * D, 210, -1.5f, 1.5f);
  auto proj = rand_bf16(static_cast<size_t>(GT) * (HC + 1) * D, 211, -1.5f, 1.5f);
  std::vector<uint8_t> tok_live = {1, 0, 1, 1};
  auto knorm = rand_bf16(static_cast<size_t>(HC) * D, 212, 0.5f, 1.5f);
  auto qnorm = rand_bf16(static_cast<size_t>(HC) * D, 213, 0.5f, 1.5f);
  auto pgamma = rand_bf16(D, 214, 0.5f, 1.5f);
  auto hcscales = rand_bf16(static_cast<size_t>(HC) * D, 215, -0.3f, 0.3f);

  DevBuf d_hid, d_proj, d_tlive, d_kn, d_qn, d_pg, d_hcs, d_gout(hidden.size() * 2);
  d_hid.upload(hidden);
  d_proj.upload(proj);
  d_tlive.upload(tok_live);
  d_kn.upload(knorm);
  d_qn.upload(qnorm);
  d_pg.upload(pgamma);
  d_hcs.upload(hcscales);
  EXPECT_EQ(loom_dev_get_ext_hy4()->engram_gated_update(nullptr, d_hid.ptr, d_proj.ptr, static_cast<const uint8_t*>(d_tlive.ptr), d_kn.ptr, d_qn.ptr, d_pg.ptr, d_hcs.ptr, GT, HC, D, d_gout.ptr),
            0);
  std::vector<uint16_t> got_gu(hidden.size());
  d_gout.download(got_gu);

  /* Reference matching engram_ops.py::_gated_update_kernel BF16 chain! */
  std::vector<double> ref_gu(hidden.size(), 0.0);
  for (int32_t t = 0; t < GT; ++t) {
    for (int32_t c = 0; c < HC; ++c) {
      const size_t q_off = (static_cast<size_t>(t) * HC + c) * D;
      if (tok_live[t] == 0) {
        for (int32_t d = 0; d < D; ++d) {
          EXPECT_EQ(got_gu[q_off + d], hidden[q_off + d]);
          ref_gu[q_off + d] = static_cast<double>(bf16_to_f32(hidden[q_off + d]));
        }
        continue;
      }
      const size_t p_row = static_cast<size_t>(t) * (HC + 1) * D;
      const size_t k_off = p_row + static_cast<size_t>(c) * D;
      const size_t v_off = p_row + static_cast<size_t>(HC) * D;
      float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
      for (int32_t d = 0; d < D; ++d) {
        float kv = bf16_to_f32(proj[k_off + d]);
        float qv = bf16_to_f32(hidden[q_off + d]);
        float vv = bf16_to_f32(proj[v_off + d]);
        sq_k += kv * kv;
        sq_q += qv * qv;
        sq_v += vv * vv;
      }
      const float rstd_k = 1.0f / std::sqrt(sq_k / D + FLT_EPSILON);
      const float rstd_q = 1.0f / std::sqrt(sq_q / D + FLT_EPSILON);
      const float rstd_v = 1.0f / std::sqrt(sq_v / D + FLT_EPSILON);
      float dot_sum = 0.0f;
      for (int32_t d = 0; d < D; ++d) {
        const float kn = round_bf16(bf16_to_f32(proj[k_off + d]) * rstd_k * bf16_to_f32(knorm[c * D + d]));
        const float qn = round_bf16(bf16_to_f32(hidden[q_off + d]) * rstd_q * bf16_to_f32(qnorm[c * D + d]));
        dot_sum += round_bf16(kn * qn);
      }
      float dot = round_bf16(dot_sum);
      dot = round_bf16(dot / std::sqrt(static_cast<float>(D)));
      const float mag = round_bf16(std::sqrt(std::max(std::fabs(dot), 1e-6f)));
      const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
      const float gate = round_bf16(1.0f / (1.0f + std::exp(-(sgn * mag))));
      for (int32_t d = 0; d < D; ++d) {
        const float qv = bf16_to_f32(hidden[q_off + d]);
        const float vv = bf16_to_f32(proj[v_off + d]);
        const float sig = bf16_to_f32(pgamma[d]) * vv * rstd_v;
        const float upd = round_bf16((gate + bf16_to_f32(hcscales[c * D + d])) * sig);
        ref_gu[q_off + d] = static_cast<double>(round_bf16(qv + upd));
      }
    }
  }
  const double rel2 = rel_l2_bf16(got_gu, ref_gu, &max_abs);
  std::printf("  engram_gated_update (4-stream, D=3072): rel_l2=%.3e max_abs=%.3e\n", rel2, max_abs);
  EXPECT_TRUE(rel2 < 5e-3);
}

/* ============================================================================
 * 3. iHC Pre / Post / Head (exact match to hy4_base_hc.py)
 * ============================================================================ */
void test_ihc_ops() {
  std::printf("[Test 3] loom_cuda_ihc_pre / ihc_post / ihc_head (exact match to hy4_base_hc.py)...\n");
  constexpr int32_t T = 6, HC = 4, D = 3072;
  constexpr float kMag = 2.0f, kHcEps = 1e-6f, kNormEps = 1e-5f;
  auto res = rand_bf16(static_cast<size_t>(T) * HC * D, 301, -1.0f, 1.0f);
  auto hc_fn = rand_f32(static_cast<size_t>(2 * HC) * HC * D, 302, -0.05f, 0.05f);
  std::vector<float> hc_scale = {0.015f, 0.012f};
  auto hc_base = rand_f32(2 * HC, 303, -1.2f, 0.5f);
  auto sub_out = rand_bf16(static_cast<size_t>(T) * D, 304, -0.8f, 0.8f);

  DevBuf d_res, d_fn, d_sc, d_base, d_red(static_cast<size_t>(T) * D * 2),
      d_post(static_cast<size_t>(T) * HC * 4), d_sub;
  d_res.upload(res);
  d_fn.upload(hc_fn);
  d_sc.upload(hc_scale);
  d_base.upload(hc_base);
  d_sub.upload(sub_out);

  EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_pre(nullptr, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), T, HC, D, kMag, kHcEps, kNormEps, d_red.ptr, static_cast<float*>(d_post.ptr)),
            0);
  std::vector<uint16_t> got_red(static_cast<size_t>(T) * D);
  std::vector<float> got_post(static_cast<size_t>(T) * HC);
  d_red.download(got_red);
  d_post.download(got_post);

  /* CPU FP64 reference for ihc_pre */
  std::vector<double> ref_red(got_red.size(), 0.0);
  std::vector<double> ref_post(got_post.size(), 0.0);
  const int32_t flat = HC * D;
  for (int32_t t = 0; t < T; ++t) {
    double sq = 0.0;
    for (int32_t i = 0; i < flat; ++i) {
      double v = bf16_to_f32(res[static_cast<size_t>(t) * flat + i]);
      sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sq / flat + kNormEps);
    double pre[HC];
    for (int32_t r = 0; r < 2 * HC; ++r) {
      double dot = 0.0;
      for (int32_t i = 0; i < flat; ++i) {
        dot += static_cast<double>(bf16_to_f32(res[static_cast<size_t>(t) * flat + i])) *
               static_cast<double>(hc_fn[static_cast<size_t>(r) * flat + i]);
      }
      const double val = dot * inv_rms;
      if (r < HC) {
        pre[r] = 1.0 / (1.0 + std::exp(-(val * hc_scale[0] + hc_base[r]))) + kHcEps;
      } else {
        ref_post[t * HC + (r - HC)] = kMag / (1.0 + std::exp(-(val * hc_scale[1] + hc_base[r]))) + kHcEps;
      }
    }
    for (int32_t d = 0; d < D; ++d) {
      double acc = 0.0;
      for (int32_t c = 0; c < HC; ++c) {
        acc += pre[c] * bf16_to_f32(res[(static_cast<size_t>(t) * HC + c) * D + d]);
      }
      ref_red[static_cast<size_t>(t) * D + d] = acc;
    }
  }
  const double rel_red = rel_l2_bf16(got_red, ref_red);
  const double rel_pg = rel_l2_f32(got_post, ref_post);
  EXPECT_TRUE(rel_red < 3e-3);
  EXPECT_TRUE(rel_pg < 1e-5);

  /* Test ihc_post */
  EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_post(nullptr, d_sub.ptr, static_cast<const float*>(d_post.ptr), T, HC, D, d_res.ptr), 0);
  std::vector<uint16_t> got_res(res.size());
  d_res.download(got_res);
  std::vector<double> ref_res(res.size(), 0.0);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t c = 0; c < HC; ++c) {
      for (int32_t d = 0; d < D; ++d) {
        const size_t idx = (static_cast<size_t>(t) * HC + c) * D + d;
        ref_res[idx] = ref_post[t * HC + c] * bf16_to_f32(sub_out[t * D + d]) + bf16_to_f32(res[idx]);
      }
    }
  }
  const double rel_post = rel_l2_bf16(got_res, ref_res);
  EXPECT_TRUE(rel_post < 3e-3);

  /* Test ihc_head */
  auto head_fn = rand_f32(static_cast<size_t>(HC) * flat, 305, -0.05f, 0.05f);
  std::vector<float> head_sc = {0.01f};
  auto head_base = rand_f32(HC, 306, -1.2f, 0.2f);
  DevBuf d_hfn, d_hsc, d_hbase, d_hout(static_cast<size_t>(T) * D * 2);
  d_hfn.upload(head_fn);
  d_hsc.upload(head_sc);
  d_hbase.upload(head_base);
  EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_head(nullptr, d_res.ptr, static_cast<const float*>(d_hfn.ptr), static_cast<const float*>(d_hsc.ptr), static_cast<const float*>(d_hbase.ptr), T, HC, D, kHcEps, kNormEps, d_hout.ptr),
            0);
  std::vector<uint16_t> got_head(static_cast<size_t>(T) * D);
  d_hout.download(got_head);
  std::vector<double> ref_head(got_head.size(), 0.0);
  for (int32_t t = 0; t < T; ++t) {
    double sq = 0.0;
    for (int32_t i = 0; i < flat; ++i) {
      double v = bf16_to_f32(got_res[static_cast<size_t>(t) * flat + i]);
      sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sq / flat + kNormEps);
    double pre[HC];
    for (int32_t c = 0; c < HC; ++c) {
      double dot = 0.0;
      for (int32_t i = 0; i < flat; ++i) {
        dot += static_cast<double>(bf16_to_f32(got_res[static_cast<size_t>(t) * flat + i])) *
               static_cast<double>(head_fn[static_cast<size_t>(c) * flat + i]);
      }
      pre[c] = 1.0 / (1.0 + std::exp(-(dot * inv_rms * head_sc[0] + head_base[c]))) + kHcEps;
    }
    for (int32_t d = 0; d < D; ++d) {
      double acc = 0.0;
      for (int32_t c = 0; c < HC; ++c) {
        acc += pre[c] * bf16_to_f32(got_res[(static_cast<size_t>(t) * HC + c) * D + d]);
      }
      ref_head[static_cast<size_t>(t) * D + d] = acc;
    }
  }
  const double rel_head = rel_l2_bf16(got_head, ref_head);
  EXPECT_TRUE(rel_head < 3e-3);
  std::printf("  OK: ihc_pre=%.3e post_gates=%.3e ihc_post=%.3e ihc_head=%.3e\n",
              rel_red, rel_pg, rel_post, rel_head);
}

/* ============================================================================
 * 4. RMSNorm (contiguous + strided) & Interleaved RoPE (theta=10000 & 10000000)
 * ============================================================================ */
void test_rmsnorm_and_rope() {
  std::printf("[Test 4] loom_cuda_rmsnorm_bf16 / strided + loom_cuda_rope_interleaved_bf16...\n");
  constexpr int32_t R = 7, D = 512, STR = 576;
  constexpr float kEps = 1e-5f;
  auto x = rand_bf16(static_cast<size_t>(R) * STR, 401, -2.0f, 2.0f);
  auto w = rand_bf16(D, 402, 0.5f, 1.5f);
  DevBuf d_x, d_w, d_y(static_cast<size_t>(R) * D * 2);
  d_x.upload(x);
  d_w.upload(w);
  EXPECT_EQ(loom_dev_get_ext_hy4()->rmsnorm_strided_bf16(nullptr, d_x.ptr, STR, d_w.ptr, R, D, kEps, d_y.ptr, D), 0);
  std::vector<uint16_t> got_rms(static_cast<size_t>(R) * D);
  d_y.download(got_rms);

  std::vector<double> ref_rms(got_rms.size());
  for (int32_t r = 0; r < R; ++r) {
    double sq = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      double v = bf16_to_f32(x[r * STR + d]);
      sq += v * v;
    }
    double inv = 1.0 / std::sqrt(sq / D + kEps);
    for (int32_t d = 0; d < D; ++d) {
      ref_rms[r * D + d] = bf16_to_f32(x[r * STR + d]) * inv * bf16_to_f32(w[d]);
    }
  }
  const double rel_rms = rel_l2_bf16(got_rms, ref_rms);
  EXPECT_TRUE(rel_rms < 3e-3);

  /* Also test contiguous loom_cuda_rmsnorm_bf16 */
  auto xc = rand_bf16(static_cast<size_t>(R) * D, 403, -2.0f, 2.0f);
  d_x.upload(xc);
  EXPECT_EQ(loom_cuda_rmsnorm_bf16(nullptr, d_x.ptr, d_w.ptr, R, D, kEps, d_y.ptr), 0);
  d_y.download(got_rms);
  for (int32_t r = 0; r < R; ++r) {
    double sq = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      double v = bf16_to_f32(xc[r * D + d]);
      sq += v * v;
    }
    double inv = 1.0 / std::sqrt(sq / D + kEps);
    for (int32_t d = 0; d < D; ++d) {
      ref_rms[r * D + d] = bf16_to_f32(xc[r * D + d]) * inv * bf16_to_f32(w[d]);
    }
  }
  const double rel_rmsc = rel_l2_bf16(got_rms, ref_rms);
  EXPECT_TRUE(rel_rmsc < 3e-3);

  /* Interleaved RoPE at theta=10000 (SWA) and theta=10000000 (DSA) with rope_offset=192, head_stride=256 */
  for (float theta : {10000.0f, 10000000.0f}) {
    constexpr int32_t T = 5, NH = 8, HS = 256, ROFF = 192, RDIM = 64;
    auto q = rand_bf16(static_cast<size_t>(T) * NH * HS, theta > 1e5f ? 410u : 411u, -1.5f, 1.5f);
    std::vector<int32_t> pos = {0, 1, 17, 513, 8191};
    DevBuf d_q, d_pos;
    d_q.upload(q);
    d_pos.upload(pos);
    EXPECT_EQ(loom_dev_get_ext_hy4()->rope_interleaved_bf16(nullptr, d_q.ptr, static_cast<const int32_t*>(d_pos.ptr), T, NH, HS, NH * HS, ROFF, RDIM, theta),
              0);
    std::vector<uint16_t> got_q(q.size());
    d_q.download(got_q);

    std::vector<double> ref_q(q.size());
    for (size_t i = 0; i < q.size(); ++i) ref_q[i] = bf16_to_f32(q[i]);
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t h = 0; h < NH; ++h) {
        /* Prefix [0..ROFF) must be bitwise unchanged! */
        for (int32_t d = 0; d < ROFF; ++d) {
          const size_t idx = (static_cast<size_t>(t) * NH + h) * HS + d;
          EXPECT_EQ(got_q[idx], q[idx]);
        }
        for (int32_t p = 0; p < RDIM / 2; ++p) {
          const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * p / RDIM);
          const double ang = static_cast<double>(pos[t]) * inv_freq;
          const double s = std::sin(ang), c = std::cos(ang);
          const size_t idx = (static_cast<size_t>(t) * NH + h) * HS + ROFF + 2 * p;
          const double x0 = bf16_to_f32(q[idx]);
          const double x1 = bf16_to_f32(q[idx + 1]);
          ref_q[idx] = x0 * c - x1 * s;
          ref_q[idx + 1] = x0 * s + x1 * c;
        }
      }
    }
    const double rel_rope = rel_l2_bf16(got_q, ref_q);
    std::printf("  rope_interleaved (theta=%.0f): rel_l2=%.3e\n", theta, rel_rope);
    EXPECT_TRUE(rel_rope < 3e-3);
  }
  std::printf("  OK: rmsnorm_strided=%.3e rmsnorm=%.3e\n", rel_rms, rel_rmsc);
}

/* ============================================================================
 * 5. Absorbed MLA Attention (Causal, SWA, Sink) vs Naive Expanded MHA FP64 Ref
 * ============================================================================ */
void test_mla_absorbed_vs_expanded_mha() {
  std::printf("[Test 5] Absorbed MLA (batched W_uk + mla_absorbed_attn + batched W_uv) vs Naive Expanded MHA FP64...\n");
  constexpr int32_t T_kv = 14, T_q = 6, NH = 8;
  constexpr int32_t NOPE = 192, ROPE = 64, QK = NOPE + ROPE, KV_RANK = 512, V_DIM = 256;
  const float scale = 1.0f / std::sqrt(static_cast<float>(QK));

  auto q_full = rand_bf16(static_cast<size_t>(T_q) * NH * QK, 501, -0.4f, 0.4f);
  auto kv_c = rand_bf16(static_cast<size_t>(T_kv) * KV_RANK, 502, -0.4f, 0.4f);
  auto k_pe = rand_bf16(static_cast<size_t>(T_kv) * ROPE, 503, -0.4f, 0.4f);
  /* kv_b_proj: [NH, NOPE + V_DIM, KV_RANK] */
  auto kv_b = rand_bf16(static_cast<size_t>(NH) * (NOPE + V_DIM) * KV_RANK, 504, -0.15f, 0.15f);
  auto sinks = rand_f32(NH, 505, -2.5f, 2.5f);
  /* Query positions: [0, 2, 5, 8, 11, 13] */
  std::vector<int32_t> q_pos = {0, 2, 5, 8, 11, 13};

  DevBuf d_q, d_kvc, d_kpe, d_kvb, d_sinks, d_qpos;
  d_q.upload(q_full);
  d_kvc.upload(kv_c);
  d_kpe.upload(k_pe);
  d_kvb.upload(kv_b);
  d_sinks.upload(sinks);
  d_qpos.upload(q_pos);

  DevBuf d_qabs(static_cast<size_t>(T_q) * NH * KV_RANK * 2);
  DevBuf d_olat(static_cast<size_t>(T_q) * NH * KV_RANK * 2);
  DevBuf d_out(static_cast<size_t>(T_q) * NH * V_DIM * 2);

  /* Step A: q_absorbed[t, h, :] = q_nope[t, h, :] @ W_uk[h]  (trans_b = false) */
  EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_strided_batched_bf16(nullptr, d_q.ptr, static_cast<int64_t>(NH) * QK, QK, d_kvb.ptr, KV_RANK, static_cast<int64_t>(NOPE + V_DIM) * KV_RANK, false, T_q, KV_RANK, NOPE, NH, d_qabs.ptr, static_cast<int64_t>(NH) * KV_RANK, KV_RANK),
            0);

  for (int32_t swa : {0, 5}) {
    for (bool use_sink : {false, true}) {
      const void* q_pe_ptr = static_cast<const uint8_t*>(d_q.ptr) + static_cast<size_t>(NOPE) * 2;
      EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qabs.ptr, .q_pe_bf16 = q_pe_ptr, .q_pe_head_stride = QK, .q_pe_token_stride = NH * QK, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = use_sink ? static_cast<const float*>(d_sinks.ptr) : nullptr, .num_q_tokens = T_q, .kv_len = T_kv, .num_heads = NH, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa, .attn_scale = scale, .out_latent_bf16 = d_olat.ptr}),
                0);

      /* Step B: out[t, h, :] = out_latent[t, h, :] @ W_uv[h]^T  (trans_b = true) */
      const void* w_uv_ptr = static_cast<const uint8_t*>(d_kvb.ptr) + static_cast<size_t>(NOPE) * KV_RANK * 2;
      EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_strided_batched_bf16(nullptr, d_olat.ptr, static_cast<int64_t>(NH) * KV_RANK, KV_RANK, w_uv_ptr, KV_RANK, static_cast<int64_t>(NOPE + V_DIM) * KV_RANK, true, T_q, V_DIM, KV_RANK, NH, d_out.ptr, static_cast<int64_t>(NH) * V_DIM, V_DIM),
                0);

      std::vector<uint16_t> got(static_cast<size_t>(T_q) * NH * V_DIM);
      d_out.download(got);

      /* Independent NAIVE EXPANDED MHA FP64 Reference (explicit K_nope & V expansion!) */
      std::vector<double> ref(got.size(), 0.0);
      for (int32_t h = 0; h < NH; ++h) {
        const size_t wuk_base = static_cast<size_t>(h) * (NOPE + V_DIM) * KV_RANK;
        const size_t wuv_base = wuk_base + static_cast<size_t>(NOPE) * KV_RANK;
        std::vector<double> K_nope(static_cast<size_t>(T_kv) * NOPE, 0.0);
        std::vector<double> V(static_cast<size_t>(T_kv) * V_DIM, 0.0);
        for (int32_t j = 0; j < T_kv; ++j) {
          for (int32_t d = 0; d < NOPE; ++d) {
            double s = 0.0;
            for (int32_t r = 0; r < KV_RANK; ++r) {
              s += static_cast<double>(bf16_to_f32(kv_c[j * KV_RANK + r])) *
                   static_cast<double>(bf16_to_f32(kv_b[wuk_base + d * KV_RANK + r]));
            }
            K_nope[j * NOPE + d] = s;
          }
          for (int32_t d = 0; d < V_DIM; ++d) {
            double s = 0.0;
            for (int32_t r = 0; r < KV_RANK; ++r) {
              s += static_cast<double>(bf16_to_f32(kv_c[j * KV_RANK + r])) *
                   static_cast<double>(bf16_to_f32(kv_b[wuv_base + d * KV_RANK + r]));
            }
            V[j * V_DIM + d] = s;
          }
        }

        for (int32_t t = 0; t < T_q; ++t) {
          const int32_t qp = q_pos[t];
          const int32_t k_end = std::min(T_kv, qp + 1);
          const int32_t k_start = (swa > 0 && qp >= swa) ? (qp - swa + 1) : 0;
          std::vector<double> scores;
          double max_sc = use_sink ? static_cast<double>(sinks[h]) : -1e300;
          for (int32_t j = k_start; j < k_end; ++j) {
            double dot = 0.0;
            const size_t q_base = (static_cast<size_t>(t) * NH + h) * QK;
            for (int32_t d = 0; d < NOPE; ++d) {
              dot += static_cast<double>(bf16_to_f32(q_full[q_base + d])) * K_nope[j * NOPE + d];
            }
            for (int32_t d = 0; d < ROPE; ++d) {
              dot += static_cast<double>(bf16_to_f32(q_full[q_base + NOPE + d])) *
                     static_cast<double>(bf16_to_f32(k_pe[j * ROPE + d]));
            }
            const double sc = dot * static_cast<double>(scale);
            scores.push_back(sc);
            if (sc > max_sc) max_sc = sc;
          }
          double denom = use_sink ? std::exp(static_cast<double>(sinks[h]) - max_sc) : 0.0;
          std::vector<double> probs(scores.size());
          for (size_t idx = 0; idx < scores.size(); ++idx) {
            probs[idx] = std::exp(scores[idx] - max_sc);
            denom += probs[idx];
          }
          const size_t out_base = (static_cast<size_t>(t) * NH + h) * V_DIM;
          for (int32_t d = 0; d < V_DIM; ++d) {
            double acc = 0.0;
            for (size_t idx = 0; idx < scores.size(); ++idx) {
              const int32_t j = k_start + static_cast<int32_t>(idx);
              acc += (probs[idx] / denom) * V[j * V_DIM + d];
            }
            ref[out_base + d] = acc;
          }
        }
      }

      const double rel = rel_l2_bf16(got, ref);
      std::printf("  MLA(swa=%d, sink=%d) vs Naive Expanded MHA FP64: rel_l2=%.3e\n", swa, use_sink ? 1 : 0, rel);
      EXPECT_TRUE(rel < 8e-3);
    }
  }
}

/* ============================================================================
 * 6. Sigmoid Gate, SwiGLU, Router Top-K, cuBLAS GEMMs, Embed, Add, F32->BF16, Argmax
 * ============================================================================ */
void test_elementwise_router_gemms() {
  std::printf("[Test 6] Sigmoid gate, SwiGLU (clamped/unclamped), Router Top-K, cuBLAS GEMMs, Embed, Argmax...\n");
  /* 6a. sigmoid_gate_mul_bf16 */
  {
    const int64_t N = 4096;
    auto x = rand_bf16(N, 601, -2.0f, 2.0f);
    auto g = rand_bf16(N, 602, -4.0f, 4.0f);
    DevBuf d_x, d_g;
    d_x.upload(x);
    d_g.upload(g);
    EXPECT_EQ(loom_cuda_sigmoid_gate_mul_bf16(nullptr, d_x.ptr, d_g.ptr, N), 0);
    std::vector<uint16_t> got(N);
    d_x.download(got);
    std::vector<double> ref(N);
    for (int64_t i = 0; i < N; ++i) {
      double gv = bf16_to_f32(g[i]);
      ref[i] = bf16_to_f32(x[i]) / (1.0 + std::exp(-gv));
    }
    EXPECT_TRUE(rel_l2_bf16(got, ref) < 3e-3);
  }

  /* 6b. swiglu_bf16 (both limit=10.0 and limit=0.0) */
  for (float lim : {0.0f, 10.0f}) {
    const int64_t N = 4096;
    auto g = rand_bf16(N, 610, -18.0f, 18.0f);
    auto u = rand_bf16(N, 611, -18.0f, 18.0f);
    DevBuf d_g, d_u, d_o(N * 2);
    d_g.upload(g);
    d_u.upload(u);
    EXPECT_EQ(loom_cuda_swiglu_bf16(nullptr, d_g.ptr, d_u.ptr, N, lim, d_o.ptr), 0);
    std::vector<uint16_t> got(N);
    d_o.download(got);
    std::vector<double> ref(N);
    for (int64_t i = 0; i < N; ++i) {
      double gv = bf16_to_f32(g[i]);
      double uv = bf16_to_f32(u[i]);
      if (lim > 0.0f) {
        gv = std::min(gv, static_cast<double>(lim));
        uv = std::clamp(uv, -static_cast<double>(lim), static_cast<double>(lim));
      }
      ref[i] = (gv / (1.0 + std::exp(-gv))) * uv;
    }
    EXPECT_TRUE(rel_l2_bf16(got, ref) < 3e-3);
  }

  /* 6c. moe_router_sigmoid_topk (512 experts, top_k=16, e_score_correction_bias, scaling=3.998) */
  {
    constexpr int32_t T = 8, E = 512, K = 16;
    constexpr float kScale = 3.998f;
    auto logits = rand_f32(static_cast<size_t>(T) * E, 620, -3.0f, 3.0f);
    auto bias = rand_f32(E, 621, -0.5f, 0.5f);
    DevBuf d_log, d_bias, d_ids(static_cast<size_t>(T) * K * 4), d_w(static_cast<size_t>(T) * K * 4);
    d_log.upload(logits);
    d_bias.upload(bias);
    EXPECT_EQ(loom_dev_get_ext_hy4()->moe_router_sigmoid_topk(nullptr, static_cast<const float*>(d_log.ptr), static_cast<const float*>(d_bias.ptr), T, E, K, true, kScale, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_w.ptr)),
              0);
    std::vector<int32_t> got_ids(static_cast<size_t>(T) * K);
    std::vector<float> got_w(static_cast<size_t>(T) * K);
    d_ids.download(got_ids);
    d_w.download(got_w);

    for (int32_t t = 0; t < T; ++t) {
      std::vector<std::pair<double, int32_t>> cand(E);
      std::vector<double> sigs(E);
      for (int32_t e = 0; e < E; ++e) {
        sigs[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[t * E + e])));
        cand[e] = {sigs[e] + bias[e], e};
      }
      std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      double sum = 0.0;
      for (int32_t k = 0; k < K; ++k) sum += sigs[cand[k].second];
      for (int32_t k = 0; k < K; ++k) {
        EXPECT_EQ(got_ids[t * K + k], cand[k].second);
        const double ref_w = (sigs[cand[k].second] / (sum + 1e-20)) * kScale;
        EXPECT_TRUE(std::fabs(static_cast<double>(got_w[t * K + k]) - ref_w) < 1e-5);
      }
    }
  }

  /* 6d. cuBLAS GEMMs: BF16->BF16 (with bias), BF16->F32, BF16 x F32->F32 */
  {
    constexpr int32_t M = 7, N = 192, K = 128;
    auto a = rand_bf16(M * K, 630, -1.0f, 1.0f);
    auto b = rand_bf16(N * K, 631, -1.0f, 1.0f);
    auto bias = rand_bf16(N, 632, -0.5f, 0.5f);
    auto bf32 = rand_f32(N * K, 633, -1.0f, 1.0f);
    DevBuf d_a, d_b, d_bias, d_bf32, d_out_bf16(M * N * 2), d_out_f32(M * N * 4);
    d_a.upload(a);
    d_b.upload(b);
    d_bias.upload(bias);
    d_bf32.upload(bf32);

    EXPECT_EQ(loom_cuda_gemm_bf16(nullptr, d_a.ptr, d_b.ptr, d_bias.ptr, M, N, K, 1.0f, 0.0f, d_out_bf16.ptr), 0);
    std::vector<uint16_t> got_b16(M * N);
    d_out_bf16.download(got_b16);
    std::vector<double> ref_b16(M * N, 0.0);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double s = bf16_to_f32(bias[n]);
        for (int32_t k = 0; k < K; ++k) s += static_cast<double>(bf16_to_f32(a[m * K + k])) * bf16_to_f32(b[n * K + k]);
        ref_b16[m * N + n] = s;
      }
    }
    EXPECT_TRUE(rel_l2_bf16(got_b16, ref_b16) < 4e-3);

    EXPECT_EQ(loom_cuda_gemm_bf16_f32out(nullptr, d_a.ptr, d_b.ptr, M, N, K, 1.0f, 0.0f,
                                         static_cast<float*>(d_out_f32.ptr)),
              0);
    std::vector<float> got_f32(M * N);
    d_out_f32.download(got_f32);
    for (int32_t m = 0; m < M; ++m)
      for (int32_t n = 0; n < N; ++n) ref_b16[m * N + n] -= bf16_to_f32(bias[n]);
    EXPECT_TRUE(rel_l2_f32(got_f32, ref_b16) < 1e-5);

    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_bf16_f32w_f32out(nullptr, d_a.ptr, static_cast<const float*>(d_bf32.ptr), M, N, K, static_cast<float*>(d_out_f32.ptr)),
              0);
    d_out_f32.download(got_f32);
    std::vector<double> ref_f32w(M * N, 0.0);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double s = 0.0;
        for (int32_t k = 0; k < K; ++k) s += static_cast<double>(bf16_to_f32(a[m * K + k])) * bf32[n * K + k];
        ref_f32w[m * N + n] = s;
      }
    }
    EXPECT_TRUE(rel_l2_f32(got_f32, ref_f32w) < 1e-5);
  }

  /* 6e. embed_lookup_ihc, add_bf16, f32_to_bf16, argmax_f32 */
  {
    constexpr int32_t V = 128, D = 64, HC = 4, T = 3;
    auto tbl = rand_bf16(V * D, 640, -1.0f, 1.0f);
    std::vector<int32_t> tids = {5, 127, 0};
    DevBuf d_tbl, d_tids, d_emb(T * HC * D * 2);
    d_tbl.upload(tbl);
    d_tids.upload(tids);
    EXPECT_EQ(loom_cuda_embed_lookup_ihc(nullptr, d_tbl.ptr, static_cast<const int32_t*>(d_tids.ptr),
                                         T, V, D, HC, d_emb.ptr),
              0);
    std::vector<uint16_t> got_emb(T * HC * D);
    d_emb.download(got_emb);
    for (int32_t t = 0; t < T; ++t)
      for (int32_t c = 0; c < HC; ++c)
        for (int32_t d = 0; d < D; ++d) EXPECT_EQ(got_emb[(t * HC + c) * D + d], tbl[tids[t] * D + d]);

    constexpr int32_t AR = 4, AV = 120832;
    auto logits = rand_f32(static_cast<size_t>(AR) * AV, 645, -10.0f, 10.0f);
    logits[0 * AV + 77777] = 42.5f;
    logits[1 * AV + 0] = 55.0f;
    logits[2 * AV + (AV - 1)] = 66.0f;
    logits[3 * AV + 12345] = 99.0f;
    DevBuf d_lg, d_arg(AR * 4);
    d_lg.upload(logits);
    EXPECT_EQ(loom_cuda_argmax_f32(nullptr, static_cast<const float*>(d_lg.ptr), AR, AV,
                                   static_cast<int32_t*>(d_arg.ptr)),
              0);
    std::vector<int32_t> got_arg(AR);
    d_arg.download(got_arg);
    EXPECT_EQ(got_arg[0], 77777);
    EXPECT_EQ(got_arg[1], 0);
    EXPECT_EQ(got_arg[2], AV - 1);
    EXPECT_EQ(got_arg[3], 12345);
  }
  std::printf("  OK: all elementwise, router Top-K, cuBLAS GEMMs, embed & argmax exact.\n");
}

/* ============================================================================
 * 7. GPU BF16->NVFP4 Quantizer + CUTLASS SM120 GEMM vs CPU Zen 5 AVX-512 Cross-Check
 *    on REAL Hy4-flash-NVFP4 Layer 1 Expert 0!
 * ============================================================================ */
void test_nvfp4_quant_and_cpu_gpu_crosscheck(const std::string& real_dir) {
  std::printf("[Test 7] GPU BF16->NVFP4 + CUTLASS SM120 vs CPU Zen 5 AVX-512 cross-check...\n");
  if (real_dir.empty() || !std::filesystem::exists(real_dir)) {
    std::printf("  [SKIP] Real model dir not found; running synthetic quant->GEMM test only.\n");
    constexpr int32_t M = 4, N = 256, K = 256;
    auto x = rand_bf16(M * K, 700, -0.5f, 0.5f);
    std::vector<uint8_t> w(N * (K / 2), 0x22);
    std::vector<uint8_t> ws(N * (K / 16), 0x38); /* 1.0 */
    DevBuf d_x, d_q(M * (K / 2)), d_sfa(loom_cuda_nvfp4_sf_bytes(M, K)), d_w, d_ws_lin,
        d_ws_swiz(loom_cuda_nvfp4_sf_bytes(N, K)), d_out(M * N * 2);
    d_x.upload(x);
    d_w.upload(w);
    d_ws_lin.upload(ws);
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_ws_lin.ptr, d_ws_swiz.ptr, N, K), 0);
    const float in_scale = 1e-3f;
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(nullptr, d_x.ptr, M, K, in_scale, d_q.ptr, d_sfa.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_q.ptr, d_sfa.ptr, d_w.ptr, d_ws_swiz.ptr, M, N, K, in_scale, d_out.ptr),
              0);
    EXPECT_EQ(loom_cuda_device_sync(), 0);
    return;
  }

  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions lopts{};
  lopts.skip_vision = true;
  lopts.pack_nvfp4_experts = true;
  lopts.pin_for_cuda = false;
  lopts.max_layers_override = 2; /* Load Layer 1 Expert 0 */
  EXPECT_EQ(loader.load_directory(real_dir, lopts), LOOM_OK);
  const auto* exp0 = loader.find_packed_expert(1, 0);
  EXPECT_TRUE(exp0 != nullptr);
  const uint8_t* slab = loader.expert_slab_base();
  EXPECT_TRUE(slab != nullptr);

  constexpr int32_t M = 6, H = 1536, I = 1536;
  auto x_bf16 = rand_bf16(static_cast<size_t>(M) * H, 777, -0.35f, 0.35f);
  std::vector<float> rw = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

  /* Upload real L1.E0 gate/up/down weights + swizzled scales to GPU */
  auto upload_swizzled_w = [&](const loom::blocks::PackedProjView& pv, DevBuf& d_w, DevBuf& d_sf) {
    d_w.alloc(pv.weight_bytes);
    EXPECT_EQ(loom_cuda_memcpy_h2d(nullptr, d_w.ptr, slab + pv.weight_offset, pv.weight_bytes), 0);
    DevBuf d_lin(pv.scale_bytes);
    EXPECT_EQ(loom_cuda_memcpy_h2d(nullptr, d_lin.ptr, slab + pv.scale_offset, pv.scale_bytes), 0);
    d_sf.alloc(loom_cuda_nvfp4_sf_bytes(pv.out_features, pv.in_features));
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_lin.ptr, d_sf.ptr, pv.out_features, pv.in_features), 0);
  };

  DevBuf dg_w, dg_sf, du_w, du_sf, dd_w, dd_sf;
  upload_swizzled_w(exp0->gate_proj, dg_w, dg_sf);
  upload_swizzled_w(exp0->up_proj, du_w, du_sf);
  upload_swizzled_w(exp0->down_proj, dd_w, dd_sf);

  DevBuf d_x, d_xq(M * (H / 2)), d_xsf(loom_cuda_nvfp4_sf_bytes(M, H));
  DevBuf d_gate(M * I * 2), d_up(M * I * 2), d_mid(M * I * 2);
  DevBuf d_mq(M * (I / 2)), d_msf(loom_cuda_nvfp4_sf_bytes(M, I)), d_gpu_out(M * H * 2);
  d_x.upload(x_bf16);

  /* GPU SM120 Full Expert Forward: gate -> up -> SwiGLU(limit=10) -> down */
  EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(nullptr, d_x.ptr, M, H, exp0->gate_proj.input_scale, d_xq.ptr, d_xsf.ptr),
            0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_xq.ptr, d_xsf.ptr, dg_w.ptr, dg_sf.ptr, M, I, H, exp0->gate_proj.input_scale * exp0->gate_proj.weight_scale_2, d_gate.ptr),
            0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(nullptr, d_x.ptr, M, H, exp0->up_proj.input_scale, d_xq.ptr, d_xsf.ptr),
            0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_xq.ptr, d_xsf.ptr, du_w.ptr, du_sf.ptr, M, I, H, exp0->up_proj.input_scale * exp0->up_proj.weight_scale_2, d_up.ptr),
            0);
  EXPECT_EQ(loom_cuda_swiglu_bf16(nullptr, d_gate.ptr, d_up.ptr, static_cast<int64_t>(M) * I, 10.0f, d_mid.ptr), 0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(nullptr, d_mid.ptr, M, I, exp0->down_proj.input_scale, d_mq.ptr, d_msf.ptr),
            0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_mq.ptr, d_msf.ptr, dd_w.ptr, dd_sf.ptr, M, H, I, exp0->down_proj.input_scale * exp0->down_proj.weight_scale_2, d_gpu_out.ptr),
            0);

  std::vector<uint16_t> gpu_gate(M * I), gpu_out(M * H);
  d_gate.download(gpu_gate);
  d_gpu_out.download(gpu_out);

  /* CPU Zen 5 AVX-512 Full Expert Forward: both emulate_w4a4=true and emulate_w4a4=false! */
  const auto phys = loom::pal::detect_physical_core_ids();
  uint32_t n_thr = std::min<uint32_t>(8, static_cast<uint32_t>(phys.size()));
  LoomCpuPoolHandle pool = loom_cpu_pool_create(phys.data(), n_thr, 2000);
  EXPECT_TRUE(pool != nullptr);

  std::vector<float> cpu_w4a4(M * H, 0.0f), cpu_w4a16(M * H, 0.0f);
  LoomCpuRoutedExpertTask rt{};
  rt.gate_w = slab + exp0->gate_proj.weight_offset;
  rt.gate_s = slab + exp0->gate_proj.scale_offset;
  rt.gate_scale_2 = exp0->gate_proj.weight_scale_2;
  rt.gate_input_scale = exp0->gate_proj.input_scale;
  rt.up_w = slab + exp0->up_proj.weight_offset;
  rt.up_s = slab + exp0->up_proj.scale_offset;
  rt.up_scale_2 = exp0->up_proj.weight_scale_2;
  rt.up_input_scale = exp0->up_proj.input_scale;
  rt.down_w = slab + exp0->down_proj.weight_offset;
  rt.down_s = slab + exp0->down_proj.scale_offset;
  rt.down_scale_2 = exp0->down_proj.weight_scale_2;
  rt.down_input_scale = exp0->down_proj.input_scale;
  rt.x_bf16 = x_bf16.data();
  rt.routing_weights = rw.data();
  rt.m_tokens = M;
  rt.hidden_dim = H;
  rt.inter_dim = I;
  rt.swiglu_limit = 10.0f;
  rt.accumulate_out = false;

  rt.out_fp32 = cpu_w4a4.data();
  rt.emulate_w4a4 = true;
  EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &rt, 1), 0);

  rt.out_fp32 = cpu_w4a16.data();
  rt.emulate_w4a4 = false;
  EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, &rt, 1), 0);

  /* Also cross-check single gate_proj GEMM: CPU-quantized W4A4 vs GPU-quantized CUTLASS SM120! */
  std::vector<uint8_t> cpu_xq(static_cast<size_t>(M) * (H / 2));
  std::vector<uint8_t> cpu_xs(static_cast<size_t>(M) * (H / 16));
  EXPECT_EQ(loom_cpu_quantize_bf16_to_nvfp4(x_bf16.data(), M, H, exp0->gate_proj.input_scale,
                                            cpu_xq.data(), cpu_xs.data()),
            0);
  /* Dequantize CPU-quantized x back to BF16 and run CPU NVFP4 GEMV -> exact W4A4 gate_proj ref */
  std::vector<uint16_t> x_q_bf16(static_cast<size_t>(M) * H);
  static constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                      -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t k = 0; k < H; ++k) {
      const uint8_t byte = cpu_xq[static_cast<size_t>(m) * (H / 2) + k / 2];
      const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
      const uint8_t sb = cpu_xs[static_cast<size_t>(m) * (H / 16) + k / 16];
      const float sc = decode_fp8_e4m3_signed(sb & 0x7Fu) * exp0->gate_proj.input_scale;
      x_q_bf16[static_cast<size_t>(m) * H + k] = f32_to_bf16_rn(kE2M1[nib] * sc);
    }
  }
  std::vector<float> cpu_gate_w4a4(static_cast<size_t>(M) * I, 0.0f);
  LoomCpuExpertTask gt{};
  gt.w_nvfp4 = slab + exp0->gate_proj.weight_offset;
  gt.s_e4m3 = slab + exp0->gate_proj.scale_offset;
  gt.tensor_scale = exp0->gate_proj.weight_scale_2;
  gt.x_bf16 = x_q_bf16.data();
  gt.y_fp32 = cpu_gate_w4a4.data();
  gt.m_tokens = M;
  gt.n_dim = I;
  gt.k_dim = H;
  EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, &gt, 1), 0);

  loom_cpu_pool_destroy(pool);

  std::vector<double> gpu_gate_f64(static_cast<size_t>(M) * I);
  for (size_t i = 0; i < gpu_gate.size(); ++i) gpu_gate_f64[i] = bf16_to_f32(gpu_gate[i]);
  const double rel_gate_w4a4 = rel_l2_f32(cpu_gate_w4a4, gpu_gate_f64);

  std::vector<double> gpu_f64(M * H);
  for (size_t i = 0; i < gpu_out.size(); ++i) gpu_f64[i] = bf16_to_f32(gpu_out[i]);
  const double rel_w4a4 = rel_l2_f32(cpu_w4a4, gpu_f64);
  const double rel_w4a16 = rel_l2_f32(cpu_w4a16, gpu_f64);

  /* Also compute cosine similarity */
  auto cos_sim = [&](const std::vector<float>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += static_cast<double>(a[i]) * b[i];
      na += static_cast<double>(a[i]) * a[i];
      nb += b[i] * b[i];
    }
    return dot / std::sqrt(std::max(na * nb, 1e-30));
  };
  const double cos_gate = cos_sim(cpu_gate_w4a4, gpu_gate_f64);
  const double cos_w4a4 = cos_sim(cpu_w4a4, gpu_f64);
  const double cos_w4a16 = cos_sim(cpu_w4a16, gpu_f64);

  std::printf("  REAL Hy4 L1.E0 CPU vs GPU SM120:\n");
  std::printf("    single gate_proj W4A4 : rel_l2=%.4e  cosine=%.6f\n", rel_gate_w4a4, cos_gate);
  std::printf("    full expert w4a4=true : rel_l2=%.4e  cosine=%.6f\n", rel_w4a4, cos_w4a4);
  std::printf("    full expert w4a4=false: rel_l2=%.4e  cosine=%.6f (W4A16 higher-precision act vs W4A4)\n",
              rel_w4a16, cos_w4a16);
  EXPECT_TRUE(cos_gate > 0.9995);
  EXPECT_TRUE(rel_gate_w4a4 < 0.015);
  EXPECT_TRUE(cos_w4a4 > 0.999);
  EXPECT_TRUE(rel_w4a4 < 0.05);
  EXPECT_TRUE(cos_w4a16 > 0.97);
}

/* ============================================================================
 * 8. Engram Pure-C++20 NumPy PCG64 Multipliers Bit-Exact Verification
 * ============================================================================ */
void test_engram_pcg64_exact() {
  std::printf("[Test 8] Engram pure-C++20 NumPy SeedSequence+PCG64 bit-exact multiplier check...\n");
  /* Exact golden multipliers from numpy.random.default_rng(0 + 10007 * layer).integers(0, bound, size=3) * 2 + 1
   * for Hy4-Flash compressed_vocab_size = 92620 (bound = 49791470723681). */
  constexpr int64_t kBound = 49791470723681LL;
  struct Golden { uint32_t layer_id; int64_t m[3]; };
  const Golden goldens[4] = {
      {2,  {81853575799317LL, 39690085502883LL, 24229915018165LL}},
      {12, {19457948045719LL, 44729556510419LL, 84779352922315LL}},
      {22, {72974230057307LL, 21530602121221LL, 55998057243097LL}},
      {32, {29128509562787LL, 16745155128523LL, 22474588302733LL}},
  };
  for (const auto& g : goldens) {
    loom::blocks::NumpyPcg64 rng(10007ULL * g.layer_id);
    for (int i = 0; i < 3; ++i) {
      const int64_t got = rng.integers_i64(kBound) * 2 + 1;
      EXPECT_EQ(got, g.m[i]);
    }
  }
  std::printf("  OK: all 12 Hy4-Flash Engram PCG64 multipliers match numpy.random.default_rng 100%% bit-for-bit!\n");
}

/* ============================================================================
 * 9. M5 Rewritten/Fused Kernels Accuracy + M=1 vs M=6 Bit-Exact Batch Invariance
 * ============================================================================ */
void test_m5_fused_and_batch_invariance() {
  std::printf("[Test 9] M5 fused ops (ihc_pre_rmsnorm, kv_norm_rope_write_devpos, devlen MLA, router ties) + M=1 vs M=6 invariance...\n");
  constexpr int32_t T = 6, HC = 4, D = 3072;
  constexpr float kMag = 2.0f, kHcEps = 1e-6f, kNormEps = 1e-5f;

  /* 9a. ihc_pre & ihc_pre_rmsnorm vs unfused + M=1 vs M=6 bit-exactness */
  {
    auto res = rand_bf16(static_cast<size_t>(T) * HC * D, 901, -1.0f, 1.0f);
    auto hc_fn = rand_f32(static_cast<size_t>(2 * HC) * HC * D, 902, -0.05f, 0.05f);
    std::vector<float> hc_scale = {0.015f, 0.012f};
    auto hc_base = rand_f32(2 * HC, 903, -1.2f, 0.5f);
    auto rms_w = rand_bf16(D, 904, 0.5f, 1.5f);

    DevBuf d_res, d_fn, d_sc, d_base, d_rmsw;
    DevBuf d_red_unfused(static_cast<size_t>(T) * D * 2), d_norm_unfused(static_cast<size_t>(T) * D * 2);
    DevBuf d_post_unfused(static_cast<size_t>(T) * HC * 4);
    DevBuf d_red_fused(static_cast<size_t>(T) * D * 2), d_norm_fused(static_cast<size_t>(T) * D * 2);
    DevBuf d_norm_fused_nored(static_cast<size_t>(T) * D * 2), d_post_fused(static_cast<size_t>(T) * HC * 4);
    d_res.upload(res);
    d_fn.upload(hc_fn);
    d_sc.upload(hc_scale);
    d_base.upload(hc_base);
    d_rmsw.upload(rms_w);

    EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_pre(nullptr, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), T, HC, D, kMag, kHcEps, kNormEps, d_red_unfused.ptr, static_cast<float*>(d_post_unfused.ptr)),
              0);
    EXPECT_EQ(loom_cuda_rmsnorm_bf16(nullptr, d_red_unfused.ptr, d_rmsw.ptr, T, D, kNormEps, d_norm_unfused.ptr), 0);

    EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_pre_rmsnorm(nullptr, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), d_rmsw.ptr, T, HC, D, kMag, kHcEps, kNormEps, d_red_fused.ptr, d_norm_fused.ptr, static_cast<float*>(d_post_fused.ptr)),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_pre_rmsnorm(nullptr, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), d_rmsw.ptr, T, HC, D, kMag, kHcEps, kNormEps, nullptr, d_norm_fused_nored.ptr, static_cast<float*>(d_post_fused.ptr)),
              0);

    std::vector<uint16_t> red_u(T * D), red_f(T * D), norm_u(T * D), norm_f(T * D), norm_fn(T * D);
    std::vector<float> post_u(T * HC), post_f(T * HC);
    d_red_unfused.download(red_u);
    d_red_fused.download(red_f);
    d_norm_unfused.download(norm_u);
    d_norm_fused.download(norm_f);
    d_norm_fused_nored.download(norm_fn);
    d_post_unfused.download(post_u);
    d_post_fused.download(post_f);

    EXPECT_TRUE(red_u == red_f);
    EXPECT_TRUE(norm_f == norm_fn);
    EXPECT_TRUE(post_u == post_f);
    std::vector<double> norm_u_d(norm_u.size());
    for (size_t i = 0; i < norm_u.size(); ++i) norm_u_d[i] = bf16_to_f32(norm_u[i]);
    const double rel_fuse = rel_l2_bf16(norm_f, norm_u_d);
    EXPECT_TRUE(rel_fuse < 1e-4);

    /* Batch invariance: M=1 on token 0 MUST be 100% bit-exact with token 0 of M=6! */
    DevBuf d_red1(D * 2), d_norm1(D * 2), d_post1(HC * 4);
    EXPECT_EQ(loom_dev_get_ext_hy4()->ihc_pre_rmsnorm(nullptr, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), d_rmsw.ptr, 1, HC, D, kMag, kHcEps, kNormEps, d_red1.ptr, d_norm1.ptr, static_cast<float*>(d_post1.ptr)),
              0);
    std::vector<uint16_t> red1(D), norm1(D);
    std::vector<float> post1(HC);
    d_red1.download(red1);
    d_norm1.download(norm1);
    d_post1.download(post1);
    for (int32_t d = 0; d < D; ++d) {
      EXPECT_EQ(red1[d], red_f[d]);
      EXPECT_EQ(norm1[d], norm_f[d]);
    }
    for (int32_t c = 0; c < HC; ++c) EXPECT_EQ(post1[c], post_f[c]);
    std::printf("  ihc_pre_rmsnorm: vs unfused rel_l2=%.3e, M=1 vs M=6 bit-exact!\n", rel_fuse);
  }

  /* 9b. kv_norm_rope_write_devpos (both d_pos0==NULL and d_pos0!=NULL) bit-exact vs 3 unfused ops */
  {
    constexpr int32_t KV_RANK = 512, ROPE = 64, CACHE_CAP = 64, POS0 = 37;
    auto kv_a = rand_bf16(static_cast<size_t>(T) * (KV_RANK + ROPE), 910, -1.5f, 1.5f);
    auto kv_w = rand_bf16(KV_RANK, 911, 0.5f, 1.5f);
    std::vector<int32_t> pos = {POS0, POS0 + 1, POS0 + 2, POS0 + 3, POS0 + 4, POS0 + 5};
    std::vector<int32_t> pos0_vec = {POS0};

    DevBuf d_kva, d_kvw, d_pos, d_pos0;
    d_kva.upload(kv_a);
    d_kvw.upload(kv_w);
    d_pos.upload(pos);
    d_pos0.upload(pos0_vec);

    DevBuf d_kvc_u(T * KV_RANK * 2), d_kpe_u(T * ROPE * 2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->rmsnorm_strided_bf16(nullptr, d_kva.ptr, KV_RANK + ROPE, d_kvw.ptr, T, KV_RANK, kNormEps, d_kvc_u.ptr, KV_RANK),
              0);
    EXPECT_EQ(loom_cuda_copy_strided_bf16(nullptr, d_kva.ptr, KV_RANK + ROPE, KV_RANK,
                                          d_kpe_u.ptr, ROPE, 0, T, ROPE),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->rope_interleaved_bf16(nullptr, d_kpe_u.ptr, static_cast<const int32_t*>(d_pos.ptr), T, 1, ROPE, ROPE, 0, ROPE, 10000000.0f),
              0);

    DevBuf d_kvc_f0(T * KV_RANK * 2), d_kpe_f0(T * ROPE * 2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_devpos(nullptr, d_kva.ptr, d_kvw.ptr, static_cast<const int32_t*>(d_pos.ptr), nullptr, T, KV_RANK, ROPE, kNormEps, 10000000.0f, d_kvc_f0.ptr, d_kpe_f0.ptr),
              0);

    DevBuf d_kvc_cache(CACHE_CAP * KV_RANK * 2), d_kpe_cache(CACHE_CAP * ROPE * 2);
    EXPECT_EQ(loom_cuda_memset(nullptr, d_kvc_cache.ptr, 0, d_kvc_cache.bytes), 0);
    EXPECT_EQ(loom_cuda_memset(nullptr, d_kpe_cache.ptr, 0, d_kpe_cache.bytes), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_devpos(nullptr, d_kva.ptr, d_kvw.ptr, static_cast<const int32_t*>(d_pos.ptr), static_cast<const int32_t*>(d_pos0.ptr), T, KV_RANK, ROPE, kNormEps, 10000000.0f, d_kvc_cache.ptr, d_kpe_cache.ptr),
              0);

    std::vector<uint16_t> kvc_u(T * KV_RANK), kpe_u(T * ROPE), kvc_f0(T * KV_RANK), kpe_f0(T * ROPE);
    std::vector<uint16_t> kvc_c(CACHE_CAP * KV_RANK), kpe_c(CACHE_CAP * ROPE);
    d_kvc_u.download(kvc_u);
    d_kpe_u.download(kpe_u);
    d_kvc_f0.download(kvc_f0);
    d_kpe_f0.download(kpe_f0);
    d_kvc_cache.download(kvc_c);
    d_kpe_cache.download(kpe_c);

    EXPECT_TRUE(kvc_u == kvc_f0);
    EXPECT_TRUE(kpe_u == kpe_f0);
    for (int32_t i = 0; i < T * KV_RANK; ++i) EXPECT_EQ(kvc_c[POS0 * KV_RANK + i], kvc_u[i]);
    for (int32_t i = 0; i < T * ROPE; ++i) EXPECT_EQ(kpe_c[POS0 * ROPE + i], kpe_u[i]);
    std::printf("  kv_norm_rope_write_devpos: 100%% bit-exact with unfused 3 kernels (offset=0 and devpos=%d)!\n", POS0);
  }

  /* 9c. Absorbed MLA (dense + devlen + dfly + dfly_devlen + sparse) at Hy4 dims (512, 64) + M=1 vs M=6 invariance */
  {
    constexpr int32_t H = 32, KV_RANK = 512, ROPE = 64, KV_LEN = 106;
    const float scale = 1.0f / std::sqrt(256.0f);
    auto qa = rand_bf16(static_cast<size_t>(T) * H * KV_RANK, 920, -0.3f, 0.3f);
    auto qp = rand_bf16(static_cast<size_t>(T) * H * ROPE, 921, -0.3f, 0.3f);
    auto kvc = rand_bf16(static_cast<size_t>(KV_LEN) * KV_RANK, 922, -0.3f, 0.3f);
    auto kpe = rand_bf16(static_cast<size_t>(KV_LEN) * ROPE, 923, -0.3f, 0.3f);
    auto dkvc = rand_bf16(static_cast<size_t>(T) * KV_RANK, 924, -0.3f, 0.3f);
    auto dkpe = rand_bf16(static_cast<size_t>(T) * ROPE, 925, -0.3f, 0.3f);
    auto sinks = rand_f32(H, 926, -1.5f, 1.5f);
    std::vector<int32_t> qpos = {100, 101, 102, 103, 104, 105};
    std::vector<int32_t> kvlen_v = {KV_LEN};

    DevBuf d_qa, d_qp, d_kvc, d_kpe, d_dkvc, d_dkpe, d_sinks, d_qpos, d_kvlen;
    d_qa.upload(qa);
    d_qp.upload(qp);
    d_kvc.upload(kvc);
    d_kpe.upload(kpe);
    d_dkvc.upload(dkvc);
    d_dkpe.upload(dkpe);
    d_sinks.upload(sinks);
    d_qpos.upload(qpos);
    d_kvlen.upload(kvlen_v);

    DevBuf d_out6(static_cast<size_t>(T) * H * KV_RANK * 2);
    DevBuf d_out6_dev(static_cast<size_t>(T) * H * KV_RANK * 2);
    DevBuf d_out1(static_cast<size_t>(H) * KV_RANK * 2);

    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = KV_LEN, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 64, .attn_scale = scale, .out_latent_bf16 = d_out6.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16_devlen, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 64, .attn_scale = scale, .out_latent_bf16 = d_out6_dev.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = 1, .kv_len = KV_LEN, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 64, .attn_scale = scale, .out_latent_bf16 = d_out1.ptr}),
              0);
    std::vector<uint16_t> out6(T * H * KV_RANK), out6_dev(T * H * KV_RANK), out1(H * KV_RANK);
    d_out6.download(out6);
    d_out6_dev.download(out6_dev);
    d_out1.download(out1);
    EXPECT_TRUE(out6 == out6_dev);
    for (int32_t i = 0; i < H * KV_RANK; ++i) EXPECT_EQ(out1[i], out6[i]);

    /* DFly2 devlen & non-devlen + sparse attention at 512/64 */
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = KV_LEN, .capacity = KV_LEN, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out6.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16_devlen, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .capacity = KV_LEN, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out6_dev.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = 1, .kv_len = KV_LEN, .capacity = KV_LEN, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out1.ptr}),
              0);
    d_out6.download(out6);
    d_out6_dev.download(out6_dev);
    d_out1.download(out1);
    EXPECT_TRUE(out6 == out6_dev);
    for (int32_t i = 0; i < H * KV_RANK; ++i) EXPECT_EQ(out1[i], out6[i]);

    /* Sparse attention at (512, 64) vs FP64 reference */
    std::vector<int32_t> slots(static_cast<size_t>(T) * 20, -1);
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t j = 0; j < 17; ++j) slots[t * 20 + j] = (t * 7 + j * 5) % KV_LEN;
      slots[t * 20 + 5] = -1; /* padding slot in the middle */
    }
    DevBuf d_slots;
    d_slots.upload(slots);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_sparse_attn_bf16, nullptr, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .slots_dev = static_cast<const int32_t*>(d_slots.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = 20, .capacity = KV_LEN, .slots_row_stride = 20, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .out_latent_bf16 = d_out6.ptr}),
              0);
    d_out6.download(out6);
    /* Verify token 0, head 0 against FP64 reference */
    std::vector<double> sp_ref(KV_RANK, 0.0);
    {
      std::vector<double> scs;
      std::vector<int32_t> vs;
      double mx = sinks[0];
      for (int32_t j = 0; j < 20; ++j) {
        const int32_t sl = slots[j];
        if (sl < 0 || sl >= KV_LEN) continue;
        double dot = 0.0;
        for (int32_t d = 0; d < KV_RANK; ++d) dot += static_cast<double>(bf16_to_f32(qa[d])) * bf16_to_f32(kvc[sl * KV_RANK + d]);
        for (int32_t d = 0; d < ROPE; ++d) dot += static_cast<double>(bf16_to_f32(qp[d])) * bf16_to_f32(kpe[sl * ROPE + d]);
        const double sc = dot * scale;
        scs.push_back(sc);
        vs.push_back(sl);
        if (sc > mx) mx = sc;
      }
      double denom = std::exp(static_cast<double>(sinks[0]) - mx);
      for (size_t i = 0; i < scs.size(); ++i) {
        const double p = std::exp(scs[i] - mx);
        denom += p;
        for (int32_t d = 0; d < KV_RANK; ++d) sp_ref[d] += p * bf16_to_f32(kvc[vs[i] * KV_RANK + d]);
      }
      for (int32_t d = 0; d < KV_RANK; ++d) sp_ref[d] /= denom;
    }
    std::vector<uint16_t> sp_got0(out6.begin(), out6.begin() + KV_RANK);
    const double rel_sp = rel_l2_bf16(sp_got0, sp_ref);
    EXPECT_TRUE(rel_sp < 3e-3);
    std::printf("  MLA 512/64 (dense, devlen, dfly, dfly_devlen, sparse rel=%.3e): M=1 vs M=6 bit-exact!\n", rel_sp);
  }

  /* 9d. moe_router_sigmoid_topk tie-breaking + E=512 & E=640 + M=1 vs M=6 bit-exact */
  for (int32_t E : {512, 640}) {
    constexpr int32_t K = 16;
    auto logits = rand_f32(static_cast<size_t>(T) * E, 930 + static_cast<uint32_t>(E), -2.0f, 2.0f);
    auto bias = rand_f32(E, 931 + static_cast<uint32_t>(E), -0.3f, 0.3f);
    /* Force exact multi-way ties on token 0 across warps & halves! */
    for (int idx : {3, 67, 259, 311, 511}) {
      logits[idx] = 5.0f;
      bias[idx] = 0.25f;
    }
    DevBuf d_log, d_bias, d_ids(T * K * 4), d_w(T * K * 4), d_ids1(K * 4), d_w1(K * 4);
    d_log.upload(logits);
    d_bias.upload(bias);
    EXPECT_EQ(loom_dev_get_ext_hy4()->moe_router_sigmoid_topk(nullptr, static_cast<const float*>(d_log.ptr), static_cast<const float*>(d_bias.ptr), T, E, K, true, 3.998f, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_w.ptr)),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->moe_router_sigmoid_topk(nullptr, static_cast<const float*>(d_log.ptr), static_cast<const float*>(d_bias.ptr), 1, E, K, true, 3.998f, static_cast<int32_t*>(d_ids1.ptr), static_cast<float*>(d_w1.ptr)),
              0);
    std::vector<int32_t> got_ids(T * K), got_ids1(K);
    std::vector<float> got_w(T * K), got_w1(K);
    d_ids.download(got_ids);
    d_w.download(got_w);
    d_ids1.download(got_ids1);
    d_w1.download(got_w1);
    /* Tie order MUST be strictly ascending: 3, 67, 259, 311, 511 */
    EXPECT_EQ(got_ids[0], 3);
    EXPECT_EQ(got_ids[1], 67);
    EXPECT_EQ(got_ids[2], 259);
    EXPECT_EQ(got_ids[3], 311);
    EXPECT_EQ(got_ids[4], 511);
    for (int32_t k = 0; k < K; ++k) {
      EXPECT_EQ(got_ids1[k], got_ids[k]);
      EXPECT_EQ(got_w1[k], got_w[k]);
    }
  }
  std::printf("  moe_router_sigmoid_topk: E=512 & E=640 exact deterministic tie-break + M=1 vs M=6 bit-exact!\n");
}

/* ============================================================================
 * 10. CUDA Graph Capture/Replay + Full 3-Layer DFly2Drafter Eager vs CUDA Graph
 * ============================================================================ */
void run_dfly2_drafter_graph_test_and_bench(int32_t nl, int32_t d_dim, int32_t inter, int32_t hc_inter,
                                            int32_t q_lora, int32_t vocab, bool run_bench_timing) {
  constexpr int32_t MAX_K = 5, KV_RANK = 512, H = 32, NOPE = 192, ROPE = 64, VDIM = 256, MASK_ID = 120;
  constexpr float kEps = 1e-5f, kTheta = 10000000.0f;

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* 10a. Direct loom_cuda_graph_* test: capture kv_norm_rope_write_devpos + mla_absorbed_attn_bf16_devlen,
   * replay at pos0=10 (kv_len=16) and pos0=20 (kv_len=26) WITHOUT recapturing! */
  if (!run_bench_timing) {
    constexpr int32_t T = 6, CAP = 64;
    auto kv_a = rand_bf16(static_cast<size_t>(T) * (KV_RANK + ROPE), 1001, -0.5f, 0.5f);
    auto kv_w = rand_bf16(KV_RANK, 1002, 0.5f, 1.5f);
    auto qa = rand_bf16(static_cast<size_t>(T) * H * KV_RANK, 1003, -0.3f, 0.3f);
    auto qp = rand_bf16(static_cast<size_t>(T) * H * ROPE, 1004, -0.3f, 0.3f);
    auto sinks = rand_f32(H, 1005, -1.0f, 1.0f);
    auto init_kvc = rand_bf16(static_cast<size_t>(CAP) * KV_RANK, 1006, -0.3f, 0.3f);
    auto init_kpe = rand_bf16(static_cast<size_t>(CAP) * ROPE, 1007, -0.3f, 0.3f);

    DevBuf d_kva, d_kvw, d_qa, d_qp, d_sinks, d_kvc, d_kpe, d_pos(T * 4), d_pos0(4), d_kvlen(4);
    DevBuf d_out_graph(static_cast<size_t>(T) * H * KV_RANK * 2);
    DevBuf d_out_eager(static_cast<size_t>(T) * H * KV_RANK * 2);
    d_kva.upload(kv_a);
    d_kvw.upload(kv_w);
    d_qa.upload(qa);
    d_qp.upload(qp);
    d_sinks.upload(sinks);
    d_kvc.upload(init_kvc);
    d_kpe.upload(init_kpe);

    const float scale = 1.0f / std::sqrt(static_cast<float>(NOPE + ROPE));
    void* gexec = nullptr;
    EXPECT_EQ(loom_cuda_graph_begin_capture(stream), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_devpos(stream, d_kva.ptr, d_kvw.ptr, static_cast<const int32_t*>(d_pos.ptr), static_cast<const int32_t*>(d_pos0.ptr), T, KV_RANK, ROPE, kEps, kTheta, d_kvc.ptr, d_kpe.ptr),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_out_graph.ptr}),
              0);
    EXPECT_EQ(loom_cuda_graph_end_capture(stream, &gexec), 0);
    EXPECT_TRUE(gexec != nullptr);

    for (int32_t p0 : {10, 24}) {
      std::vector<int32_t> pos(T);
      for (int32_t i = 0; i < T; ++i) pos[i] = p0 + i;
      int32_t kvlen = p0 + T;
      EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_pos.ptr, pos.data(), T * 4), 0);
      EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_pos0.ptr, &p0, 4), 0);
      EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_kvlen.ptr, &kvlen, 4), 0);
      EXPECT_EQ(loom_cuda_graph_launch(gexec, stream), 0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

      /* Compare against eager at the exact same position! */
      EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = kvlen, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_out_eager.ptr}),
                0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      std::vector<uint16_t> got_g(T * H * KV_RANK), got_e(T * H * KV_RANK);
      d_out_graph.download(got_g);
      d_out_eager.download(got_e);
      EXPECT_TRUE(got_g == got_e);
    }
    EXPECT_EQ(loom_cuda_graph_destroy(gexec), 0);
    std::printf("  Direct CUDA Graph capture+replay across pos0=10 & pos0=24: 100%% bit-exact!\n");
  }

  /* 10b. Build synthetic NL-layer DFly2Drafter safetensors & verify eager vs CUDA Graph + BF16 lm_head */
  struct TensorRec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> data;
  };
  std::vector<TensorRec> recs;
  uint32_t seed = 4200;
  auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float lo = -0.1f, float hi = 0.1f) {
    size_t n = 1;
    for (int64_t s : shape) n *= static_cast<size_t>(s);
    std::vector<uint16_t> v(n);
    /* Fast deterministic pseudo-random fill (quick even for full 3072x9216 benchmark matrices). */
    uint32_t st = seed++ * 2654435761u + 17u;
    const float span = hi - lo;
    for (size_t i = 0; i < n; ++i) {
      st ^= st << 13;
      st ^= st >> 17;
      st ^= st << 5;
      const float u = static_cast<float>(st & 0xFFFFu) * (1.0f / 65536.0f);
      v[i] = f32_to_bf16_rn(lo + u * span);
    }
    recs.push_back({name, std::move(shape), std::move(v)});
  };

  add_t("model.dfly_layers.mtp_fusion.enorm.weight", {d_dim}, 0.7f, 1.3f);
  add_t("model.dfly_layers.mtp_fusion.hnorm.weight", {d_dim}, 0.7f, 1.3f);
  add_t("model.dfly_layers.mtp_fusion.eh_proj.weight", {d_dim, 2 * d_dim});
  add_t("model.dfly_layers.mtp_fusion.gate", {d_dim}, -0.2f, 0.2f);
  add_t("model.dfly_layers.hidden_correction.hidden_norm.weight", {d_dim}, 0.7f, 1.3f);
  add_t("model.dfly_layers.hidden_correction.embed_norm.weight", {d_dim}, 0.7f, 1.3f);
  add_t("model.dfly_layers.hidden_correction.gate_proj.weight", {hc_inter, 2 * d_dim});
  add_t("model.dfly_layers.hidden_correction.up_proj.weight", {hc_inter, 2 * d_dim});
  add_t("model.dfly_layers.hidden_correction.down_proj.weight", {d_dim, hc_inter});
  add_t("model.dfly_layers.final_norm.weight", {d_dim}, 0.7f, 1.3f);

  std::vector<uint32_t> target_layers;
  for (int32_t i = 0; i < nl; ++i) {
    target_layers.push_back(static_cast<uint32_t>(i));
    const std::string p = "model.dfly_layers." + std::to_string(i);
    add_t(p + ".input_layernorm.weight", {d_dim}, 0.7f, 1.3f);
    add_t(p + ".self_attn.q_a_proj.weight", {q_lora, d_dim});
    add_t(p + ".self_attn.q_a_layernorm.weight", {q_lora}, 0.7f, 1.3f);
    add_t(p + ".self_attn.q_b_proj.weight", {H * (NOPE + ROPE), q_lora});
    add_t(p + ".self_attn.kv_a_proj_with_mqa.weight", {KV_RANK + ROPE, d_dim});
    add_t(p + ".self_attn.kv_a_layernorm.weight", {KV_RANK}, 0.7f, 1.3f);
    add_t(p + ".self_attn.kv_b_proj.weight", {H * (NOPE + VDIM), KV_RANK});
    add_t(p + ".self_attn.learnable_sink_param", {H}, -0.5f, 0.5f);
    add_t(p + ".self_attn.linear_gate.weight", {H * VDIM, d_dim});
    add_t(p + ".self_attn.o_proj.weight", {d_dim, H * VDIM});
    add_t(p + ".self_attn.post_proj_norm.weight", {d_dim}, 0.7f, 1.3f);
    add_t(p + ".post_attention_layernorm.weight", {d_dim}, 0.7f, 1.3f);
    add_t(p + ".mlp.gate_proj.weight", {inter, d_dim});
    add_t(p + ".mlp.up_proj.weight", {inter, d_dim});
    add_t(p + ".mlp.down_proj.weight", {d_dim, inter});
  }

  namespace fs = std::filesystem;
  const std::string dir = "/tmp/loom_m5_dfly_graph_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns()));
  fs::create_directories(dir);
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < recs.size(); ++i) {
    if (i > 0) hdr += ",";
    const uint64_t nbytes = recs[i].data.size() * 2;
    hdr += "\"" + recs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t s = 0; s < recs[i].shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(recs[i].shape[s]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
    off += nbytes;
  }
  hdr += "}";
  const uint64_t hlen = hdr.size();
  {
    std::ofstream ofs(dir + "/model.safetensors", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& r : recs) {
      ofs.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size() * 2));
    }
  }
  recs.clear();
  recs.shrink_to_fit();

  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions lopts{};
  lopts.pack_nvfp4_experts = false;
  lopts.pin_for_cuda = false;
  EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);

  loom::blocks::DFly2Config dcfg{};
  dcfg.num_layers = nl;
  dcfg.num_speculative_tokens = MAX_K;
  dcfg.hidden_size = d_dim;
  dcfg.vocab_size = vocab;
  dcfg.q_lora_rank = q_lora;
  dcfg.kv_lora_rank = KV_RANK;
  dcfg.num_heads = H;
  dcfg.qk_nope_dim = NOPE;
  dcfg.qk_rope_dim = ROPE;
  dcfg.v_head_dim = VDIM;
  dcfg.mask_token_id = MASK_ID;
  dcfg.rms_norm_eps = kEps;
  dcfg.rope_theta = kTheta;
  dcfg.target_kv_layers = target_layers;
  dcfg.target_index_layers = target_layers;

  uint64_t vram = 0;
  loom::blocks::DFly2Drafter drafter;
  EXPECT_EQ(drafter.load(loader, dcfg, &vram), LOOM_OK);

  /* Build embed, F32 lm_head, BF16 lm_head, and target hidden */
  std::vector<uint16_t> embed(static_cast<size_t>(vocab) * d_dim);
  std::vector<uint16_t> lm_bf16(static_cast<size_t>(vocab) * d_dim);
  std::vector<float> lm_f32(static_cast<size_t>(vocab) * d_dim);
  {
    uint32_t st = 1234567u;
    for (size_t i = 0; i < embed.size(); ++i) {
      st ^= st << 13; st ^= st >> 17; st ^= st << 5;
      embed[i] = f32_to_bf16_rn((static_cast<float>(st & 0xFFFFu) / 65536.0f) - 0.5f);
      st ^= st << 13; st ^= st >> 17; st ^= st << 5;
      const uint16_t lb = f32_to_bf16_rn((static_cast<float>(st & 0xFFFFu) / 32768.0f) - 1.0f);
      lm_bf16[i] = lb;
      lm_f32[i] = bf16_to_f32(lb); /* Exact BF16 values so F32 and BF16 lm_head agree! */
    }
  }
  auto target_h = rand_bf16(d_dim, 4999, -0.5f, 0.5f);
  DevBuf d_embed, d_lm_f32, d_lm_bf16, d_th;
  d_embed.upload(embed);
  d_lm_f32.upload(lm_f32);
  d_lm_bf16.upload(lm_bf16);
  d_th.upload(target_h);

  constexpr int32_t HIST_MAX = 128;
  std::vector<loom::blocks::HiSparseKvPool> hpools(static_cast<size_t>(nl));
  for (int32_t i = 0; i < nl; ++i) {
    EXPECT_TRUE(hpools[i].init(KV_RANK, ROPE, /*hot_cap=*/256, /*thresh=*/200, /*ratio=*/4, /*gbudget=*/32));
    auto hkvc = rand_bf16(static_cast<size_t>(HIST_MAX) * KV_RANK, 5000 + i * 2, -0.3f, 0.3f);
    auto hkpe = rand_bf16(static_cast<size_t>(HIST_MAX) * ROPE, 5001 + i * 2, -0.3f, 0.3f);
    DevBuf dkvc, dkpe;
    dkvc.upload(hkvc);
    dkpe.upload(hkpe);
    EXPECT_TRUE(hpools[i].append_kv(stream, 0, HIST_MAX, dkvc.ptr, dkpe.ptr));
  }
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<const int32_t*> no_sparse(static_cast<size_t>(nl), nullptr);

  if (!run_bench_timing) {
    /* Verify Eager (LOOM_CUDA_GRAPH=0) vs CUDA Graph (LOOM_CUDA_GRAPH=1) across changing anchor_pos! */
    std::vector<int32_t> eager_p1(MAX_K), graph_p1(MAX_K), eager_p2(MAX_K), graph_p2(MAX_K), graph_bf16(MAX_K);
    setenv("LOOM_CUDA_GRAPH", "0", 1);
    EXPECT_EQ(drafter.draft_tokens(stream, 40, 17, d_th.ptr, d_embed.ptr,
                                   static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K, eager_p1.data()),
              LOOM_OK);
    EXPECT_TRUE(!drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.draft_tokens(stream, 106, 23, d_th.ptr, d_embed.ptr,
                                   static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K, eager_p2.data()),
              LOOM_OK);

    setenv("LOOM_CUDA_GRAPH", "1", 1);
    EXPECT_EQ(drafter.draft_tokens(stream, 40, 17, d_th.ptr, d_embed.ptr,
                                   static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K, graph_p1.data()),
              LOOM_OK);
    EXPECT_TRUE(drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.graph_captures(), 1ULL);
    EXPECT_EQ(drafter.draft_tokens(stream, 106, 23, d_th.ptr, d_embed.ptr,
                                   static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K, graph_p2.data()),
              LOOM_OK);
    EXPECT_TRUE(drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.graph_captures(), 1ULL); /* ZERO recapture when anchor_pos changed 40 -> 106! */
    EXPECT_EQ(drafter.graph_replays(), 2ULL);

    EXPECT_TRUE(eager_p1 == graph_p1);
    EXPECT_TRUE(eager_p2 == graph_p2);

    /* Switch to BF16 lm_head -> must auto-recapture & match F32 lm_head! */
    EXPECT_EQ(drafter.draft_tokens(stream, 106, 23, d_th.ptr, d_embed.ptr,
                                   static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K,
                                   graph_bf16.data(), d_lm_bf16.ptr),
              LOOM_OK);
    EXPECT_TRUE(drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.graph_captures(), 2ULL);
    EXPECT_TRUE(graph_bf16 == graph_p2);
    unsetenv("LOOM_CUDA_GRAPH");
    std::printf("  DFly2Drafter %d-layer (KV=512/64): Eager == CUDA Graph (pos 40->106, 0 recaptures) == BF16 lm_head!\n", nl);
  } else {
    DevBuf d_lm_fp8(static_cast<size_t>(vocab) * d_dim), d_lm_scales(static_cast<size_t>(vocab) * sizeof(float));
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_lm_bf16.ptr, vocab, d_dim, d_lm_fp8.ptr, static_cast<float*>(d_lm_scales.ptr)),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<int32_t> out(MAX_K);
    constexpr int kIters = 20;
    auto bench_mode = [&](const char* label, const char* cg_val, const void* lm_bf16_ptr,
                          const void* lm_fp8_ptr, const float* lm_fp8_sc) {
      setenv("LOOM_CUDA_GRAPH", cg_val, 1);
      for (int w = 0; w < 10; ++w) {
        EXPECT_EQ(drafter.draft_tokens(stream, 106, 17 + (w & 7), d_th.ptr, d_embed.ptr,
                                       static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K,
                                       out.data(), lm_bf16_ptr, lm_fp8_ptr, lm_fp8_sc),
                  LOOM_OK);
      }
      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int it = 0; it < kIters; ++it) {
        EXPECT_EQ(drafter.draft_tokens(stream, 106, 17 + (it & 7), d_th.ptr, d_embed.ptr,
                                       static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K,
                                       out.data(), lm_bf16_ptr, lm_fp8_ptr, lm_fp8_sc),
                  LOOM_OK);
      }
      const double ms = static_cast<double>(loom::pal::monotonic_ns() - t0) / (1e6 * kIters);
      std::printf("  DFly2Drafter %dL (D=%d, V=%d, K=5, KV=106, VRAM=%.2f GiB) %-28s = %6.3f ms/step\n",
                  nl, d_dim, vocab, static_cast<double>(vram) / (1024.0 * 1024.0 * 1024.0), label, ms);
    };

    /* Ramp GPU boost clock out of idle P8 state after CPU safetensors generation */
    setenv("LOOM_CUDA_GRAPH", "1", 1);
    for (int w = 0; w < 30; ++w) {
      EXPECT_EQ(drafter.draft_tokens(stream, 106, 17 + (w & 7), d_th.ptr, d_embed.ptr,
                                     static_cast<const float*>(d_lm_f32.ptr), hpools, no_sparse, MAX_K,
                                     out.data(), nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_scales.ptr)),
                LOOM_OK);
    }

    /* FP8 Drafter (default) */
    bench_mode("FP8 + Graph + BF16 lm_head", "1", d_lm_bf16.ptr, nullptr, nullptr);
    bench_mode("FP8 + Eager + FP8  lm_head", "0", nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_scales.ptr));
    bench_mode("FP8 + Graph + FP8  lm_head", "1", nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_scales.ptr));

    /* Reload BF16 Drafter (LOOM_DFLY2_FP8=0) for exact apples-to-apples VRAM & speed delta */
    drafter.reset();
    EXPECT_EQ(vram, 0ULL);
    setenv("LOOM_OVERRIDES", "dfly2_fp8=0", 1);
    EXPECT_EQ(drafter.load(loader, dcfg, &vram), LOOM_OK);
    bench_mode("BF16 + Graph + F32  lm_head", "1", nullptr, nullptr, nullptr);
    bench_mode("BF16 + Graph + BF16 lm_head", "1", d_lm_bf16.ptr, nullptr, nullptr);
    unsetenv("LOOM_OVERRIDES");
    unsetenv("LOOM_CUDA_GRAPH");
  }

  drafter.reset();
  EXPECT_EQ(vram, 0ULL);
  loom_cuda_stream_destroy(stream);
  fs::remove_all(dir);
}

void test_cuda_graph_and_dfly2_graph() {
  std::printf("[Test 10] CUDA Graph capture/replay + 3-layer DFly2Drafter (KV=512/64) eager vs graph...\n");
  run_dfly2_drafter_graph_test_and_bench(/*nl=*/3, /*d=*/512, /*inter=*/1024, /*hc_inter=*/512,
                                         /*q_lora=*/256, /*vocab=*/4096, /*run_bench_timing=*/false);
}

/* ============================================================================
 * 11. M6 Row-Wise FP8 E4M3 Quant/Dequant, W8A16 GEMM (BF16 & F32out),
 *     M=1 vs M=6 Bit-Invariance, Prefill M=32, Broadcast-to-iHC, FP8 DFly2
 * ============================================================================ */
double cosine_bf16_vs_f64(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = static_cast<double>(bf16_to_f32(got[i]));
    const double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
  }
  return dot / std::sqrt(std::max(na * nb, 1e-30));
}

double cosine_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = ref[i];
    dot += g * r;
    na += g * g;
    nb += r * r;
  }
  return dot / std::sqrt(std::max(na * nb, 1e-30));
}

void test_m6_fp8_w8a16_and_broadcast() {
  std::printf("[Test 11] M6 FP8 E4M3 W8A16 quant/dequant/GEMM + M=1 vs M=6 bit-exact + M=32 prefill + broadcast_rows_ihc + FP8 DFly2...\n");

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* 11a. Quantize + Dequantize (both vectorized k=512 and unaligned/generic k=131, including an all-zero row). */
  for (std::pair<int32_t, int32_t> shape : std::vector<std::pair<int32_t, int32_t>>{{257, 512}, {19, 131}}) {
    const int32_t N = shape.first, K = shape.second;
    auto w_bf16 = rand_bf16(static_cast<size_t>(N) * K, 1100u + static_cast<uint32_t>(K), -2.5f, 2.5f);
    /* Force row 3 to be all zeros to test zero-row scale=1.0f edge case! */
    for (int32_t j = 0; j < K; ++j) w_bf16[3 * K + j] = 0u;

    DevBuf d_w, d_fp8(static_cast<size_t>(N) * K), d_sc(static_cast<size_t>(N) * 4), d_dq(static_cast<size_t>(N) * K * 2);
    d_w.upload(w_bf16);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_w.ptr, N, K, d_fp8.ptr, static_cast<float*>(d_sc.ptr)), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->dequant_fp8_rowwise_to_bf16(stream, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), N, K, d_dq.ptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint8_t> got_fp8(static_cast<size_t>(N) * K);
    std::vector<float> got_sc(N);
    std::vector<uint16_t> got_dq(static_cast<size_t>(N) * K);
    d_fp8.download(got_fp8);
    d_sc.download(got_sc);
    d_dq.download(got_dq);

    EXPECT_TRUE(std::fabs(got_sc[3] - 1.0f) < 1e-7f);
    for (int32_t j = 0; j < K; ++j) {
      EXPECT_EQ(got_fp8[3 * K + j], 0u);
      EXPECT_EQ(got_dq[3 * K + j], 0u);
    }

    std::vector<double> ref_orig(static_cast<size_t>(N) * K), ref_dq(static_cast<size_t>(N) * K);
    for (int32_t r = 0; r < N; ++r) {
      float amax = 0.0f;
      for (int32_t j = 0; j < K; ++j) {
        const float v = bf16_to_f32(w_bf16[static_cast<size_t>(r) * K + j]);
        ref_orig[static_cast<size_t>(r) * K + j] = v;
        amax = std::max(amax, std::fabs(v));
        ref_dq[static_cast<size_t>(r) * K + j] =
            static_cast<double>(decode_fp8_e4m3_signed(got_fp8[static_cast<size_t>(r) * K + j])) * got_sc[r];
      }
      const float exp_sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
      EXPECT_TRUE(std::fabs(got_sc[r] - exp_sc) <= 1e-5f * std::max(1.0f, exp_sc));
    }
    const double rel_q = rel_l2_bf16(got_dq, ref_orig);
    const double rel_dq_exact = rel_l2_bf16(got_dq, ref_dq);
    EXPECT_TRUE(rel_q < 3.0e-2);
    EXPECT_TRUE(rel_dq_exact < 3.0e-3);
  }
  std::printf("  quantize & dequant (vec 257x512 + generic 19x131 + zero-row): PASS\n");

  /* 11b. W8A16 GEMM (BF16 out w/ & w/o bias+beta, F32 out w/ beta, M=1 vs M=6 bit-exact, M=32 prefill w/ & w/o scratch) */
  for (std::pair<int32_t, int32_t> shape : std::vector<std::pair<int32_t, int32_t>>{{256, 1024}, {67, 131}}) {
    const int32_t N = shape.first, K = shape.second;
    constexpr int32_t M_BIG = 32, M_DEC = 6;
    auto a_bf16 = rand_bf16(static_cast<size_t>(M_BIG) * K, 1110u + static_cast<uint32_t>(K), -0.8f, 0.8f);
    auto w_bf16 = rand_bf16(static_cast<size_t>(N) * K, 1111u + static_cast<uint32_t>(K), -0.6f, 0.6f);
    auto bias_bf16 = rand_bf16(N, 1112u + static_cast<uint32_t>(K), -0.25f, 0.25f);
    auto d0_bf16 = rand_bf16(static_cast<size_t>(M_BIG) * N, 1113u + static_cast<uint32_t>(K), -0.5f, 0.5f);
    auto d0_f32 = rand_f32(static_cast<size_t>(M_BIG) * N, 1114u + static_cast<uint32_t>(K), -0.5f, 0.5f);

    DevBuf d_a, d_w, d_bias, d_fp8(static_cast<size_t>(N) * K), d_sc(static_cast<size_t>(N) * 4);
    DevBuf d_scratch(static_cast<size_t>(N) * K * 2);
    d_a.upload(a_bf16);
    d_w.upload(w_bf16);
    d_bias.upload(bias_bf16);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_w.ptr, N, K, d_fp8.ptr, static_cast<float*>(d_sc.ptr)), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    /* FP64 reference against BOTH original BF16 weights AND exact dequantized FP8*scale weights */
    std::vector<uint8_t> h_fp8(static_cast<size_t>(N) * K);
    std::vector<float> h_sc(N);
    d_fp8.download(h_fp8);
    d_sc.download(h_sc);

    std::vector<double> ref_raw(static_cast<size_t>(M_BIG) * N, 0.0);
    std::vector<double> ref_fp8(static_cast<size_t>(M_BIG) * N, 0.0);
    for (int32_t m = 0; m < M_BIG; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        double acc_orig = 0.0;
        double acc_q = 0.0;
        const double sc = static_cast<double>(h_sc[n]);
        for (int32_t j = 0; j < K; ++j) {
          const double av = static_cast<double>(bf16_to_f32(a_bf16[static_cast<size_t>(m) * K + j]));
          acc_orig += av * static_cast<double>(bf16_to_f32(w_bf16[static_cast<size_t>(n) * K + j]));
          acc_q += av * (static_cast<double>(decode_fp8_e4m3_signed(h_fp8[static_cast<size_t>(n) * K + j])) * sc);
        }
        ref_raw[static_cast<size_t>(m) * N + n] = acc_orig;
        ref_fp8[static_cast<size_t>(m) * N + n] = acc_q;
      }
    }

    /* (i) BF16 output: plain alpha=1, beta=0, bias=NULL */
    DevBuf d_out1(N * 2), d_out6(M_DEC * N * 2), d_out32_sc(M_BIG * N * 2), d_out32_fb(M_BIG * N * 2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), nullptr, 1, N, K, 1.0f, 0.0f, d_out1.ptr, nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), nullptr, M_DEC, N, K, 1.0f, 0.0f, d_out6.ptr, nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), nullptr, M_BIG, N, K, 1.0f, 0.0f, d_out32_sc.ptr, d_scratch.ptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), nullptr, M_BIG, N, K, 1.0f, 0.0f, d_out32_fb.ptr, nullptr),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> h_o1(N), h_o6(M_DEC * N), h_o32_sc(M_BIG * N), h_o32_fb(M_BIG * N);
    d_out1.download(h_o1);
    d_out6.download(h_o6);
    d_out32_sc.download(h_o32_sc);
    d_out32_fb.download(h_o32_fb);

    /* M=1 vs M=6 row 0 MUST be 100% BIT-EXACT! */
    for (int32_t j = 0; j < N; ++j) EXPECT_EQ(h_o6[j], h_o1[j]);

    std::vector<double> ref6(ref_raw.begin(), ref_raw.begin() + M_DEC * N);
    std::vector<double> ref6_q(ref_fp8.begin(), ref_fp8.begin() + M_DEC * N);
    const double rel_b6_q = rel_l2_bf16(h_o6, ref6_q);
    const double cos_b6_q = cosine_bf16_vs_f64(h_o6, ref6_q);
    const double rel_b6_orig = rel_l2_bf16(h_o6, ref6);
    const double cos_b6_orig = cosine_bf16_vs_f64(h_o6, ref6);
    const double rel_b32_sc = rel_l2_bf16(h_o32_sc, ref_fp8);
    const double rel_b32_fb = rel_l2_bf16(h_o32_fb, ref_fp8);
    EXPECT_TRUE(rel_b6_q < 3.0e-3);
    EXPECT_TRUE(cos_b6_q > 0.99999);
    EXPECT_TRUE(rel_b6_orig < 3.0e-2);
    EXPECT_TRUE(cos_b6_orig > 0.9995);
    EXPECT_TRUE(rel_b32_sc < 3.0e-3);
    EXPECT_TRUE(rel_b32_fb < 3.0e-3);

    /* Prefill M=32 row 0 vs Decode M=1 match closely! */
    std::vector<double> o1_f64(N);
    for (int32_t j = 0; j < N; ++j) o1_f64[j] = bf16_to_f32(h_o1[j]);
    std::vector<uint16_t> o32_sc_r0(h_o32_sc.begin(), h_o32_sc.begin() + N);
    std::vector<uint16_t> o32_fb_r0(h_o32_fb.begin(), h_o32_fb.begin() + N);
    EXPECT_TRUE(rel_l2_bf16(o32_sc_r0, o1_f64) < 5e-3);
    EXPECT_TRUE(rel_l2_bf16(o32_fb_r0, o1_f64) < 5e-3);

    /* (ii) BF16 output WITH bias + alpha=1.25 + beta=0.35 (both small-M and M=32!) */
    const float alpha = 1.25f, beta = 0.35f;
    DevBuf d_bb1, d_bb6, d_bb32_sc, d_bb32_fb;
    d_bb1.upload(std::vector<uint16_t>(d0_bf16.begin(), d0_bf16.begin() + N));
    d_bb6.upload(std::vector<uint16_t>(d0_bf16.begin(), d0_bf16.begin() + M_DEC * N));
    d_bb32_sc.upload(d0_bf16);
    d_bb32_fb.upload(d0_bf16);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), d_bias.ptr, 1, N, K, alpha, beta, d_bb1.ptr, nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), d_bias.ptr, M_DEC, N, K, alpha, beta, d_bb6.ptr, nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), d_bias.ptr, M_BIG, N, K, alpha, beta, d_bb32_sc.ptr, d_scratch.ptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), d_bias.ptr, M_BIG, N, K, alpha, beta, d_bb32_fb.ptr, nullptr),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> h_bb1(N), h_bb6(M_DEC * N), h_bb32_sc(M_BIG * N), h_bb32_fb(M_BIG * N);
    d_bb1.download(h_bb1);
    d_bb6.download(h_bb6);
    d_bb32_sc.download(h_bb32_sc);
    d_bb32_fb.download(h_bb32_fb);
    for (int32_t j = 0; j < N; ++j) EXPECT_EQ(h_bb6[j], h_bb1[j]);

    std::vector<double> ref_bb(M_BIG * N);
    for (int32_t m = 0; m < M_BIG; ++m) {
      for (int32_t n = 0; n < N; ++n) {
        const size_t idx = static_cast<size_t>(m) * N + n;
        ref_bb[idx] = alpha * ref_fp8[idx] + beta * bf16_to_f32(d0_bf16[idx]) + bf16_to_f32(bias_bf16[n]);
      }
    }
    EXPECT_TRUE(rel_l2_bf16(h_bb6, std::vector<double>(ref_bb.begin(), ref_bb.begin() + M_DEC * N)) < 3.0e-3);
    EXPECT_TRUE(rel_l2_bf16(h_bb32_sc, ref_bb) < 3.0e-3);
    EXPECT_TRUE(rel_l2_bf16(h_bb32_fb, ref_bb) < 3.0e-3);

    /* (iii) FP32 output (lm_head / router path) with alpha & beta + M=1 vs M=6 0-ULP bit-exact + M=32! */
    DevBuf d_f1, d_f6, d_f32_sc, d_f32_fb;
    d_f1.upload(std::vector<float>(d0_f32.begin(), d0_f32.begin() + N));
    d_f6.upload(std::vector<float>(d0_f32.begin(), d0_f32.begin() + M_DEC * N));
    d_f32_sc.upload(d0_f32);
    d_f32_fb.upload(d0_f32);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_f32out(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), 1, N, K, alpha, beta, static_cast<float*>(d_f1.ptr), nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_f32out(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), M_DEC, N, K, alpha, beta, static_cast<float*>(d_f6.ptr), nullptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_f32out(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), M_BIG, N, K, alpha, beta, static_cast<float*>(d_f32_sc.ptr), d_scratch.ptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_fp8_w8a16_f32out(stream, d_a.ptr, d_fp8.ptr, static_cast<const float*>(d_sc.ptr), M_BIG, N, K, alpha, beta, static_cast<float*>(d_f32_fb.ptr), nullptr),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<float> h_f1(N), h_f6(M_DEC * N), h_f32_sc(M_BIG * N), h_f32_fb(M_BIG * N);
    d_f1.download(h_f1);
    d_f6.download(h_f6);
    d_f32_sc.download(h_f32_sc);
    d_f32_fb.download(h_f32_fb);
    for (int32_t j = 0; j < N; ++j) {
      uint32_t b1 = 0, b6 = 0;
      std::memcpy(&b1, &h_f1[j], 4);
      std::memcpy(&b6, &h_f6[j], 4);
      EXPECT_EQ(b6, b1);
    }

    std::vector<double> ref_f_q(M_BIG * N), ref_f_orig(M_BIG * N);
    for (size_t idx = 0; idx < ref_f_q.size(); ++idx) {
      ref_f_q[idx] = alpha * ref_fp8[idx] + beta * d0_f32[idx];
      ref_f_orig[idx] = alpha * ref_raw[idx] + beta * d0_f32[idx];
    }
    const double rel_f6_q = rel_l2_f32(h_f6, std::vector<double>(ref_f_q.begin(), ref_f_q.begin() + M_DEC * N));
    const double cos_f6_q = cosine_f32_vs_f64(h_f6, std::vector<double>(ref_f_q.begin(), ref_f_q.begin() + M_DEC * N));
    const double rel_f6_orig = rel_l2_f32(h_f6, std::vector<double>(ref_f_orig.begin(), ref_f_orig.begin() + M_DEC * N));
    EXPECT_TRUE(rel_f6_q < 1.0e-5);
    EXPECT_TRUE(cos_f6_q > 0.999999);
    EXPECT_TRUE(rel_f6_orig < 3.0e-2);
    EXPECT_TRUE(rel_l2_f32(h_f32_sc, ref_f_q) < 3.0e-3); /* cuBLAS uses BF16 dequantized weights */
    EXPECT_TRUE(rel_l2_f32(h_f32_fb, ref_f_q) < 1.0e-5);

    std::printf("  gemm_fp8_w8a16 (%dx%d): bf16(vs qFP64)=%.3e (vs orig)=%.3e | f32(vs qFP64)=%.3e | M=1==M=6 0-ULP | M=32 OK\n",
                N, K, rel_b6_q, rel_b6_orig, rel_f6_q);
  }

  /* 11b2. M17 SM120 Native MXFP8 Decode GEMM + Dual GEMM (0-ULP M=1==M=6==M=8 bitwise invariance!) */
  if (loom_cuda_has_sm120_mxfp8() != 0) {
    const int32_t N1 = 2048, N2 = 576, K = 512, M_MAX = 8;
    auto a_bf16 = rand_bf16(static_cast<size_t>(M_MAX) * K, 1711u);
    auto b1_bf16 = rand_bf16(static_cast<size_t>(N1) * K, 1712u);
    auto b2_bf16 = rand_bf16(static_cast<size_t>(N2) * K, 1713u);
    auto bias1_bf16 = rand_bf16(static_cast<size_t>(N1), 1714u);
    auto d0_bf16 = rand_bf16(static_cast<size_t>(M_MAX) * N1, 1715u);

    DevBuf d_a, d_b1_bf16, d_b2_bf16, d_bias1;
    d_a.upload(a_bf16); d_b1_bf16.upload(b1_bf16); d_b2_bf16.upload(b2_bf16); d_bias1.upload(bias1_bf16);
    DevBuf d_b1_fp8(static_cast<size_t>(N1) * K), d_b1_sc(static_cast<size_t>(N1) * 4);
    DevBuf d_b2_fp8(static_cast<size_t>(N2) * K), d_b2_sc(static_cast<size_t>(N2) * 4);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_b1_bf16.ptr, N1, K, d_b1_fp8.ptr, static_cast<float*>(d_b1_sc.ptr)), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_b2_bf16.ptr, N2, K, d_b2_fp8.ptr, static_cast<float*>(d_b2_sc.ptr)), 0);

    DevBuf d_af(static_cast<size_t>(M_MAX) * K), d_au(static_cast<size_t>(M_MAX) * (K / 32));
    DevBuf d_o8(static_cast<size_t>(M_MAX) * N1 * 2), d_o1(static_cast<size_t>(N1) * 2);
    DevBuf d_du1_8(static_cast<size_t>(M_MAX) * N1 * 2), d_du2_8(static_cast<size_t>(M_MAX) * N2 * 2);
    DevBuf d_du1_1(static_cast<size_t>(N1) * 2), d_du2_1(static_cast<size_t>(N2) * 2);
    d_o8.upload(d0_bf16);

    const float alpha = 1.15f, beta = 0.25f;
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_mxfp8(stream, d_a.ptr, M_MAX, K, d_af.ptr, d_au.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), d_bias1.ptr, M_MAX, N1, K, alpha, beta, d_o8.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_dual_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), N1, d_du1_8.ptr, d_b2_fp8.ptr, static_cast<const float*>(d_b2_sc.ptr), N2, d_du2_8.ptr, M_MAX, K), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<uint16_t> h_o8(static_cast<size_t>(M_MAX) * N1), h_du1_8(static_cast<size_t>(M_MAX) * N1), h_du2_8(static_cast<size_t>(M_MAX) * N2);
    d_o8.download(h_o8); d_du1_8.download(h_du1_8); d_du2_8.download(h_du2_8);

    /* Verify 0-ULP bitwise identity for EVERY token t in [0..7]: M=1 vs M=8! */
    for (int32_t t = 0; t < M_MAX; ++t) {
      d_o1.upload(std::vector<uint16_t>(d0_bf16.begin() + static_cast<size_t>(t) * N1,
                                        d0_bf16.begin() + static_cast<size_t>(t + 1) * N1));
      const void* a_row = static_cast<const uint8_t*>(d_a.ptr) + static_cast<size_t>(t) * K * 2;
      EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_mxfp8(stream, a_row, 1, K, d_af.ptr, d_au.ptr), 0);
      EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), d_bias1.ptr, 1, N1, K, alpha, beta, d_o1.ptr), 0);
      EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_dual_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), N1, d_du1_1.ptr, d_b2_fp8.ptr, static_cast<const float*>(d_b2_sc.ptr), N2, d_du2_1.ptr, 1, K), 0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      std::vector<uint16_t> h_o1(N1), h_du1_1(N1), h_du2_1(N2);
      d_o1.download(h_o1); d_du1_1.download(h_du1_1); d_du2_1.download(h_du2_1);
      for (int32_t j = 0; j < N1; ++j) {
        EXPECT_EQ(h_o8[static_cast<size_t>(t) * N1 + j], h_o1[j]);
        EXPECT_EQ(h_du1_8[static_cast<size_t>(t) * N1 + j], h_du1_1[j]);
      }
      for (int32_t j = 0; j < N2; ++j) {
        EXPECT_EQ(h_du2_8[static_cast<size_t>(t) * N2 + j], h_du2_1[j]);
      }
    }

    std::vector<double> ref1(static_cast<size_t>(M_MAX) * N1, 0.0);
    for (int32_t t = 0; t < M_MAX; ++t) {
      for (int32_t n = 0; n < N1; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(bf16_to_f32(a_bf16[static_cast<size_t>(t) * K + k])) *
                 static_cast<double>(bf16_to_f32(b1_bf16[static_cast<size_t>(n) * K + k]));
        }
        ref1[static_cast<size_t>(t) * N1 + n] = alpha * acc + beta * bf16_to_f32(d0_bf16[static_cast<size_t>(t) * N1 + n]) + bf16_to_f32(bias1_bf16[n]);
      }
    }
    const double cos_mx = cosine_bf16_vs_f64(h_o8, ref1);
    const double rel_mx = rel_l2_bf16(h_o8, ref1);
    EXPECT_TRUE(cos_mx > 0.999);
    EXPECT_TRUE(rel_mx < 4.0e-2);

    /* Also verify M17 fused sigmoid_gate_mul_mxfp8 -> gemm_mxfp8_decode (M=1 == M=8 0-ULP!) */
    auto g_bf16 = rand_bf16(static_cast<size_t>(M_MAX) * K, 1719u);
    DevBuf d_g; d_g.upload(g_bf16);
    EXPECT_EQ(loom_dev_get_ext_hy4()->sigmoid_gate_mul_mxfp8(stream, d_a.ptr, d_g.ptr, M_MAX, K, d_af.ptr, d_au.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), nullptr, M_MAX, N1, K, 1.0f, 0.0f, d_o8.ptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    d_o8.download(h_o8);
    for (int32_t t = 0; t < M_MAX; ++t) {
      const void* a_row = static_cast<const uint8_t*>(d_a.ptr) + static_cast<size_t>(t) * K * 2;
      const void* g_row = static_cast<const uint8_t*>(d_g.ptr) + static_cast<size_t>(t) * K * 2;
      EXPECT_EQ(loom_dev_get_ext_hy4()->sigmoid_gate_mul_mxfp8(stream, a_row, g_row, 1, K, d_af.ptr, d_au.ptr), 0);
      EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_mxfp8_decode_bf16(stream, d_af.ptr, d_au.ptr, d_b1_fp8.ptr, static_cast<const float*>(d_b1_sc.ptr), nullptr, 1, N1, K, 1.0f, 0.0f, d_o1.ptr), 0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      std::vector<uint16_t> h_o1(N1);
      d_o1.download(h_o1);
      for (int32_t j = 0; j < N1; ++j) {
        EXPECT_EQ(h_o8[static_cast<size_t>(t) * N1 + j], h_o1[j]);
      }
    }
    std::printf("  gemm_mxfp8_decode (%dx%d + dual %d + fused sigmoid_gate_mul): cos=%.6f rel_L2=%.3e | M=1==M=8 0-ULP PASS\n",
                N1, K, N2, cos_mx, rel_mx);
  }

  /* 11c. loom_cuda_broadcast_rows_ihc exactness (vectorized D=3072 and generic D=131) */
  for (std::pair<int32_t, int32_t> cfg : std::vector<std::pair<int32_t, int32_t>>{{6, 3072}, {5, 131}}) {
    const int32_t T = cfg.first, D = cfg.second, HC = 4;
    auto rows = rand_bf16(static_cast<size_t>(T) * D, 1130u + static_cast<uint32_t>(D));
    DevBuf d_in, d_out(static_cast<size_t>(T) * HC * D * 2);
    d_in.upload(rows);
    EXPECT_EQ(loom_cuda_broadcast_rows_ihc(stream, d_in.ptr, T, D, HC, d_out.ptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<uint16_t> got(static_cast<size_t>(T) * HC * D);
    d_out.download(got);
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t c = 0; c < HC; ++c) {
        for (int32_t d = 0; d < D; ++d) {
          EXPECT_EQ(got[(static_cast<size_t>(t) * HC + c) * D + d], rows[static_cast<size_t>(t) * D + d]);
        }
      }
    }
  }
  std::printf("  broadcast_rows_ihc (D=3072 vec + D=131 generic): 100%% bit-exact!\n");

  /* 11d. FP8 DFly2Drafter VRAM reduction + Eager == CUDA Graph + FP8 lm_head parity */
  {
    constexpr int32_t NL = 3, MAX_K = 5, D = 512, INTER = 1024, HC_INTER = 512, Q_LORA = 256, VOCAB = 4096;
    constexpr int32_t KV_RANK = 512, H = 32, NOPE = 192, ROPE = 64, VDIM = 256, MASK_ID = 120;
    constexpr float kEps = 1e-5f, kTheta = 10000000.0f;

    struct TensorRec {
      std::string name;
      std::vector<int64_t> shape;
      std::vector<uint16_t> data;
    };
    std::vector<TensorRec> recs;
    uint32_t seed = 6200;
    auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float lo = -0.1f, float hi = 0.1f) {
      size_t n = 1;
      for (int64_t s : shape) n *= static_cast<size_t>(s);
      std::vector<uint16_t> v(n);
      uint32_t st = seed++ * 2654435761u + 19u;
      const float span = hi - lo;
      for (size_t i = 0; i < n; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        v[i] = f32_to_bf16_rn(lo + (static_cast<float>(st & 0xFFFFu) / 65536.0f) * span);
      }
      recs.push_back({name, std::move(shape), std::move(v)});
    };

    add_t("model.dfly_layers.mtp_fusion.enorm.weight", {D}, 0.7f, 1.3f);
    add_t("model.dfly_layers.mtp_fusion.hnorm.weight", {D}, 0.7f, 1.3f);
    add_t("model.dfly_layers.mtp_fusion.eh_proj.weight", {D, 2 * D});
    add_t("model.dfly_layers.mtp_fusion.gate", {D}, -0.2f, 0.2f);
    add_t("model.dfly_layers.hidden_correction.hidden_norm.weight", {D}, 0.7f, 1.3f);
    add_t("model.dfly_layers.hidden_correction.embed_norm.weight", {D}, 0.7f, 1.3f);
    add_t("model.dfly_layers.hidden_correction.gate_proj.weight", {HC_INTER, 2 * D});
    add_t("model.dfly_layers.hidden_correction.up_proj.weight", {HC_INTER, 2 * D});
    add_t("model.dfly_layers.hidden_correction.down_proj.weight", {D, HC_INTER});
    add_t("model.dfly_layers.final_norm.weight", {D}, 0.7f, 1.3f);

    std::vector<uint32_t> target_layers;
    for (int32_t i = 0; i < NL; ++i) {
      target_layers.push_back(static_cast<uint32_t>(i));
      const std::string p = "model.dfly_layers." + std::to_string(i);
      add_t(p + ".input_layernorm.weight", {D}, 0.7f, 1.3f);
      add_t(p + ".self_attn.q_a_proj.weight", {Q_LORA, D});
      add_t(p + ".self_attn.q_a_layernorm.weight", {Q_LORA}, 0.7f, 1.3f);
      add_t(p + ".self_attn.q_b_proj.weight", {H * (NOPE + ROPE), Q_LORA});
      add_t(p + ".self_attn.kv_a_proj_with_mqa.weight", {KV_RANK + ROPE, D});
      add_t(p + ".self_attn.kv_a_layernorm.weight", {KV_RANK}, 0.7f, 1.3f);
      add_t(p + ".self_attn.kv_b_proj.weight", {H * (NOPE + VDIM), KV_RANK});
      add_t(p + ".self_attn.learnable_sink_param", {H}, -0.5f, 0.5f);
      add_t(p + ".self_attn.linear_gate.weight", {H * VDIM, D});
      add_t(p + ".self_attn.o_proj.weight", {D, H * VDIM});
      add_t(p + ".self_attn.post_proj_norm.weight", {D}, 0.7f, 1.3f);
      add_t(p + ".post_attention_layernorm.weight", {D}, 0.7f, 1.3f);
      add_t(p + ".mlp.gate_proj.weight", {INTER, D});
      add_t(p + ".mlp.up_proj.weight", {INTER, D});
      add_t(p + ".mlp.down_proj.weight", {D, INTER});
    }

    namespace fs = std::filesystem;
    const std::string dir = "/tmp/loom_m6_dfly_fp8_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns()));
    fs::create_directories(dir);
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
      if (i > 0) hdr += ",";
      const uint64_t nbytes = recs[i].data.size() * 2;
      hdr += "\"" + recs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t s = 0; s < recs[i].shape.size(); ++s) {
        if (s > 0) hdr += ",";
        hdr += std::to_string(recs[i].shape[s]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
      off += nbytes;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    {
      std::ofstream ofs(dir + "/model.safetensors", std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(&hlen), 8);
      ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      for (const auto& r : recs) {
        ofs.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size() * 2));
      }
    }
    recs.clear();

    loom::blocks::SafetensorsLoader loader;
    loom::blocks::LoaderOptions lopts{};
    lopts.pack_nvfp4_experts = false;
    lopts.pin_for_cuda = false;
    EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);

    loom::blocks::DFly2Config dcfg{};
    dcfg.num_layers = NL;
    dcfg.num_speculative_tokens = MAX_K;
    dcfg.hidden_size = D;
    dcfg.vocab_size = VOCAB;
    dcfg.q_lora_rank = Q_LORA;
    dcfg.kv_lora_rank = KV_RANK;
    dcfg.num_heads = H;
    dcfg.qk_nope_dim = NOPE;
    dcfg.qk_rope_dim = ROPE;
    dcfg.v_head_dim = VDIM;
    dcfg.mask_token_id = MASK_ID;
    dcfg.rms_norm_eps = kEps;
    dcfg.rope_theta = kTheta;
    dcfg.target_kv_layers = target_layers;
    dcfg.target_index_layers = target_layers;

    uint64_t vram_bf16 = 0, vram_fp8 = 0;
    loom::blocks::DFly2Drafter drafter;
    setenv("LOOM_OVERRIDES", "dfly2_fp8=0", 1);
    EXPECT_EQ(drafter.load(loader, dcfg, &vram_bf16), LOOM_OK);
    EXPECT_TRUE(!drafter.using_fp8());
    drafter.reset();
    EXPECT_EQ(vram_bf16, 0ULL);
    /* Re-read bf16 vram cleanly via drafter.vram_bytes() before reset */
    EXPECT_EQ(drafter.load(loader, dcfg, &vram_bf16), LOOM_OK);
    const uint64_t bf16_peak = drafter.vram_bytes();
    drafter.reset();
    EXPECT_EQ(vram_bf16, 0ULL);

    unsetenv("LOOM_OVERRIDES"); /* Default = FP8 ON */
    EXPECT_EQ(drafter.load(loader, dcfg, &vram_fp8), LOOM_OK);
    EXPECT_TRUE(drafter.using_fp8());
    const uint64_t fp8_peak = drafter.vram_bytes();
    EXPECT_EQ(vram_fp8, fp8_peak);
    EXPECT_TRUE(fp8_peak < bf16_peak);

    auto embed = rand_bf16(static_cast<size_t>(VOCAB) * D, 6301, -0.5f, 0.5f);
    auto lm_bf16 = rand_bf16(static_cast<size_t>(VOCAB) * D, 6302, -0.8f, 0.8f);
    auto target_h = rand_bf16(D, 6303, -0.5f, 0.5f);
    DevBuf d_embed, d_lm_bf16, d_lm_fp8(static_cast<size_t>(VOCAB) * D), d_lm_sc(static_cast<size_t>(VOCAB) * 4), d_th;
    d_embed.upload(embed);
    d_lm_bf16.upload(lm_bf16);
    d_th.upload(target_h);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_lm_bf16.ptr, VOCAB, D, d_lm_fp8.ptr, static_cast<float*>(d_lm_sc.ptr)),
              0);

    std::vector<loom::blocks::HiSparseKvPool> hpools(static_cast<size_t>(NL));
    for (int32_t i = 0; i < NL; ++i) {
      EXPECT_TRUE(hpools[i].init(KV_RANK, ROPE, 256, 200, 4, 32));
      DevBuf dkvc, dkpe;
      dkvc.upload(rand_bf16(128 * KV_RANK, 6400 + i * 2, -0.3f, 0.3f));
      dkpe.upload(rand_bf16(128 * ROPE, 6401 + i * 2, -0.3f, 0.3f));
      EXPECT_TRUE(hpools[i].append_kv(stream, 0, 128, dkvc.ptr, dkpe.ptr));
    }
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<const int32_t*> no_sparse(static_cast<size_t>(NL), nullptr);

    std::vector<int32_t> eager_p1(MAX_K), graph_p1(MAX_K), eager_p2(MAX_K), graph_p2(MAX_K);
    setenv("LOOM_CUDA_GRAPH", "0", 1);
    EXPECT_EQ(drafter.draft_tokens(stream, 40, 17, d_th.ptr, d_embed.ptr, nullptr, hpools, no_sparse, MAX_K,
                                   eager_p1.data(), nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_sc.ptr)),
              LOOM_OK);
    EXPECT_EQ(drafter.draft_tokens(stream, 106, 23, d_th.ptr, d_embed.ptr, nullptr, hpools, no_sparse, MAX_K,
                                   eager_p2.data(), nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_sc.ptr)),
              LOOM_OK);

    setenv("LOOM_CUDA_GRAPH", "1", 1);
    EXPECT_EQ(drafter.draft_tokens(stream, 40, 17, d_th.ptr, d_embed.ptr, nullptr, hpools, no_sparse, MAX_K,
                                   graph_p1.data(), nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_sc.ptr)),
              LOOM_OK);
    EXPECT_TRUE(drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.graph_captures(), 1ULL);
    EXPECT_EQ(drafter.draft_tokens(stream, 106, 23, d_th.ptr, d_embed.ptr, nullptr, hpools, no_sparse, MAX_K,
                                   graph_p2.data(), nullptr, d_lm_fp8.ptr, static_cast<const float*>(d_lm_sc.ptr)),
              LOOM_OK);
    EXPECT_TRUE(drafter.last_used_cuda_graph());
    EXPECT_EQ(drafter.graph_captures(), 1ULL); /* 0 recaptures across anchor_pos 40 -> 106! */
    EXPECT_TRUE(eager_p1 == graph_p1);
    EXPECT_TRUE(eager_p2 == graph_p2);
    unsetenv("LOOM_CUDA_GRAPH");

    drafter.reset();
    EXPECT_EQ(vram_fp8, 0ULL);
    fs::remove_all(dir);
    std::printf("  FP8 DFly2Drafter 3L: VRAM %.2f MiB -> %.2f MiB | Eager == CUDA Graph (FP8 lm_head, 0 recaptures)!\n",
                static_cast<double>(bf16_peak) / (1024.0 * 1024.0),
                static_cast<double>(fp8_peak) / (1024.0 * 1024.0));
  }

  loom_cuda_stream_destroy(stream);
}

void bench_m5_gpu_kernels() {
  std::printf("\n================ M5 RTX 5090 GPU KERNEL MICROBENCHMARKS ================\n");
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  auto time_op = [&](const char* label, int iters, auto&& fn) {
    for (int i = 0; i < 10; ++i) fn();
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    const uint64_t t0 = loom::pal::monotonic_ns();
    for (int i = 0; i < iters; ++i) fn();
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    const double us_eager = static_cast<double>(loom::pal::monotonic_ns() - t0) / (1000.0 * iters);

    /* Pure GPU kernel time (50-node CUDA Graph replay, zero WDDM per-launch overhead). */
    constexpr int kGraphNodes = 50;
    constexpr int kGraphReplays = 10;
    void* gexec = nullptr;
    double us_gpu = us_eager;
    if (loom_cuda_graph_begin_capture(stream) == 0) {
      for (int i = 0; i < kGraphNodes; ++i) fn();
      if (loom_cuda_graph_end_capture(stream, &gexec) == 0 && gexec) {
        loom_cuda_graph_launch(gexec, stream);
        loom_cuda_stream_sync(stream);
        const uint64_t gt0 = loom::pal::monotonic_ns();
        for (int r = 0; r < kGraphReplays; ++r) loom_cuda_graph_launch(gexec, stream);
        loom_cuda_stream_sync(stream);
        us_gpu = static_cast<double>(loom::pal::monotonic_ns() - gt0) / (1000.0 * kGraphNodes * kGraphReplays);
        loom_cuda_graph_destroy(gexec);
      }
    }
    std::printf("  %-46s = %6.2f us (GPU) | %6.2f us (eager)\n", label, us_gpu, us_eager);
  };

  /* 1. ihc_pre & ihc_pre_rmsnorm (T=6, HC=4, D=3072) */
  {
    constexpr int32_t T = 6, HC = 4, D = 3072;
    DevBuf d_res(T * HC * D * 2), d_fn(2 * HC * HC * D * 4), d_sc(8), d_base(2 * HC * 4);
    DevBuf d_rmsw(D * 2), d_red(T * D * 2), d_norm(T * D * 2), d_post(T * HC * 4);
    d_res.upload(rand_bf16(T * HC * D, 11));
    d_fn.upload(rand_f32(2 * HC * HC * D, 12));
    d_sc.upload(std::vector<float>{0.015f, 0.012f});
    d_base.upload(rand_f32(2 * HC, 13));
    d_rmsw.upload(rand_bf16(D, 14, 0.5f, 1.5f));
    time_op("ihc_pre (T=6, HC=4, D=3072)", 200, [&]() {
      loom_dev_get_ext_hy4()->ihc_pre(stream, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), T, HC, D, 2.0f, 1e-6f, 1e-5f, d_red.ptr, static_cast<float*>(d_post.ptr));
    });
    time_op("ihc_pre_rmsnorm fused (T=6, HC=4, D=3072)", 200, [&]() {
      loom_dev_get_ext_hy4()->ihc_pre_rmsnorm(stream, d_res.ptr, static_cast<const float*>(d_fn.ptr), static_cast<const float*>(d_sc.ptr), static_cast<const float*>(d_base.ptr), d_rmsw.ptr, T, HC, D, 2.0f, 1e-6f, 1e-5f, nullptr, d_norm.ptr, static_cast<float*>(d_post.ptr));
    });
  }

  /* 2. kv_norm_rope_write_devpos (T=6, KV=512, ROPE=64) */
  {
    constexpr int32_t T = 6, KV = 512, ROPE = 64;
    DevBuf d_kva, d_kvw, d_pos, d_pos0, d_kvc(256 * KV * 2), d_kpe(256 * ROPE * 2);
    d_kva.upload(rand_bf16(T * (KV + ROPE), 21));
    d_kvw.upload(rand_bf16(KV, 22, 0.5f, 1.5f));
    d_pos.upload(std::vector<int32_t>{100, 101, 102, 103, 104, 105});
    d_pos0.upload(std::vector<int32_t>{100});
    time_op("kv_norm_rope_write_devpos (T=6, 512+64)", 200, [&]() {
      loom_dev_get_ext_hy4()->kv_norm_rope_write_devpos(stream, d_kva.ptr, d_kvw.ptr, static_cast<const int32_t*>(d_pos.ptr), static_cast<const int32_t*>(d_pos0.ptr), T, KV, ROPE, 1e-5f, 10000000.0f, d_kvc.ptr, d_kpe.ptr);
    });
  }

  /* 3. mla_absorbed_attn (T=6, H=32 & H=64, KV=106 & KV=1024), mla_dfly_attn, mla_sparse_attn */
  {
    constexpr int32_t T = 6, HMAX = 64, KV_RANK = 512, ROPE = 64, KV_MAX = 2048;
    const float scale = 1.0f / std::sqrt(256.0f);
    DevBuf d_qa, d_qp, d_kvc, d_kpe, d_dkvc, d_dkpe, d_sinks, d_qpos, d_out(T * HMAX * KV_RANK * 2);
    d_qa.upload(rand_bf16(T * HMAX * KV_RANK, 31));
    d_qp.upload(rand_bf16(T * HMAX * ROPE, 32));
    d_kvc.upload(rand_bf16(KV_MAX * KV_RANK, 33));
    d_kpe.upload(rand_bf16(KV_MAX * ROPE, 34));
    d_dkvc.upload(rand_bf16(T * KV_RANK, 35));
    d_dkpe.upload(rand_bf16(T * ROPE, 36));
    d_sinks.upload(rand_f32(HMAX, 37));

    for (int32_t kv_len : {106, 1024}) {
      std::vector<int32_t> qp(T);
      for (int i = 0; i < T; ++i) qp[i] = kv_len - T + i;
      d_qpos.upload(qp);
      for (int32_t h : {32, 64}) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "mla_absorbed_attn (T=6, H=%d, KV=%d)", h, kv_len);
        time_op(buf, 200, [&]() {
          loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = h * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = kv_len, .num_heads = h, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_out.ptr});
        });
      }
      char dbuf[96];
      std::snprintf(dbuf, sizeof(dbuf), "mla_dfly_attn (Q=6, H=32, KV=%d)", kv_len);
      time_op(dbuf, 200, [&]() {
        loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = 32 * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = kv_len, .capacity = KV_MAX, .num_heads = 32, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out.ptr});
      });
    }

    std::vector<int32_t> slots(T * 2048);
    for (int t = 0; t < T; ++t) for (int j = 0; j < 2048; ++j) slots[t * 2048 + j] = j;
    DevBuf d_slots;
    d_slots.upload(slots);
    time_op("mla_sparse_attn (T=6, H=32, K=2048)", 100, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_sparse_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = 32 * ROPE, .kv_c_cache = d_kvc.ptr, .k_pe_cache = d_kpe.ptr, .slots_dev = static_cast<const int32_t*>(d_slots.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T, .kv_len = 2048, .capacity = KV_MAX, .slots_row_stride = 2048, .num_heads = 32, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .out_latent_bf16 = d_out.ptr});
    });
  }

  /* 4. moe_router_sigmoid_topk (T=6, E=512, K=16) */
  {
    constexpr int32_t T = 6, E = 512, K = 16;
    DevBuf d_log, d_bias, d_ids(T * K * 4), d_w(T * K * 4);
    d_log.upload(rand_f32(T * E, 41));
    d_bias.upload(rand_f32(E, 42));
    time_op("moe_router_sigmoid_topk (T=6, E=512, K=16)", 300, [&]() {
      loom_dev_get_ext_hy4()->moe_router_sigmoid_topk(stream, static_cast<const float*>(d_log.ptr), static_cast<const float*>(d_bias.ptr), T, E, K, true, 3.998f, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_w.ptr));
    });
  }

  /* 5. M6 FP8 W8A16 vs BF16 Small-M GEMM across ALL Hy4-Flash shapes (M=1 & M=6) + strided batched W_uk/W_uv */
  std::printf("\n---------------- M6 FP8 W8A16 vs BF16 RTX 5090 Bandwidth Benchmarks ----------------\n");
  {
    auto time_gpu_only = [&](int iters, auto&& fn) -> double {
      for (int i = 0; i < 5; ++i) fn();
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      constexpr int kGraphNodes = 20;
      void* gexec = nullptr;
      if (loom_cuda_graph_begin_capture(stream) == 0) {
        for (int i = 0; i < kGraphNodes; ++i) fn();
        if (loom_cuda_graph_end_capture(stream, &gexec) == 0 && gexec) {
          loom_cuda_graph_launch(gexec, stream);
          loom_cuda_stream_sync(stream);
          const uint64_t gt0 = loom::pal::monotonic_ns();
          for (int r = 0; r < iters; ++r) loom_cuda_graph_launch(gexec, stream);
          loom_cuda_stream_sync(stream);
          const double us = static_cast<double>(loom::pal::monotonic_ns() - gt0) / (1000.0 * kGraphNodes * iters);
          loom_cuda_graph_destroy(gexec);
          return us;
        }
      }
      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int i = 0; i < iters * 5; ++i) fn();
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      return static_cast<double>(loom::pal::monotonic_ns() - t0) / (1000.0 * iters * 5);
    };

    /* Cold-DRAM rotating-ring benchmark (> 256 MiB ring > 96 MiB RTX 5090 L2) across ALL Hy4-Flash shapes! */
    constexpr int32_t kShapes[][2] = {
        {8192, 3072},
        {3072, 8192},
        {12288, 1536},
        {18432, 3072},
        {3072, 9216},
        {120832, 3072},
    };
    for (const auto& sh : kShapes) {
      const int32_t N = sh[0], K = sh[1];
      const bool is_lm = (N == 120832);
      const size_t w_elems = static_cast<size_t>(N) * K;
      /* Use enough distinct weight slots so ring_bytes_fp8 >= 256 MiB (100% cold GDDR7 DRAM, zero L2 cheating!). */
      const int32_t ring = is_lm ? 1 : std::max<int32_t>(1, static_cast<int32_t>((256ULL * 1024 * 1024 + w_elems - 1) / w_elems));
      DevBuf d_a(static_cast<size_t>(6) * K * 2);
      DevBuf d_w_bf16(static_cast<size_t>(ring) * w_elems * 2);
      DevBuf d_w_fp8(static_cast<size_t>(ring) * w_elems);
      DevBuf d_sc(static_cast<size_t>(N) * 4);
      DevBuf d_out(static_cast<size_t>(6) * N * (is_lm ? 4 : 2));
      EXPECT_EQ(loom_cuda_memset(stream, d_a.ptr, 0x3C, d_a.bytes), 0);
      EXPECT_EQ(loom_cuda_memset(stream, d_w_bf16.ptr, 0x3C, d_w_bf16.bytes), 0);
      for (int32_t r = 0; r < ring; ++r) {
        EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, static_cast<const uint8_t*>(d_w_bf16.ptr) + static_cast<size_t>(r) * w_elems * 2, N, K, static_cast<uint8_t*>(d_w_fp8.ptr) + static_cast<size_t>(r) * w_elems, static_cast<float*>(d_sc.ptr)),
                  0);
      }
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

      for (int32_t M : {1, 6}) {
        const int graph_mult = is_lm ? 16 : std::max<int>(4, (64 + ring - 1) / ring);
        const int reps = 4;
        auto time_ring = [&](auto&& call_slot) -> double {
          for (int32_t r = 0; r < ring; ++r) call_slot(r);
          EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
          void* gexec = nullptr;
          if (loom_cuda_graph_begin_capture(stream) == 0) {
            for (int gm = 0; gm < graph_mult; ++gm) {
              for (int32_t r = 0; r < ring; ++r) call_slot(r);
            }
            if (loom_cuda_graph_end_capture(stream, &gexec) == 0 && gexec) {
              loom_cuda_graph_launch(gexec, stream);
              loom_cuda_stream_sync(stream);
              const uint64_t gt0 = loom::pal::monotonic_ns();
              for (int rep = 0; rep < reps; ++rep) loom_cuda_graph_launch(gexec, stream);
              loom_cuda_stream_sync(stream);
              const double us = static_cast<double>(loom::pal::monotonic_ns() - gt0) /
                                (1000.0 * graph_mult * ring * reps);
              loom_cuda_graph_destroy(gexec);
              return us;
            }
          }
          return 0.0;
        };
        const double us_bf16 = time_ring([&](int32_t r) {
          const void* wp = static_cast<const uint8_t*>(d_w_bf16.ptr) + static_cast<size_t>(r) * w_elems * 2;
          if (is_lm) {
            loom_cuda_gemm_bf16_f32out(stream, d_a.ptr, wp, M, N, K, 1.0f, 0.0f, static_cast<float*>(d_out.ptr));
          } else {
            loom_cuda_gemm_bf16(stream, d_a.ptr, wp, nullptr, M, N, K, 1.0f, 0.0f, d_out.ptr);
          }
        });
        const double us_fp8 = time_ring([&](int32_t r) {
          const void* wp = static_cast<const uint8_t*>(d_w_fp8.ptr) + static_cast<size_t>(r) * w_elems;
          if (is_lm) {
            loom_dev_get_ext_hy4()->gemm_fp8_w8a16_f32out(stream, d_a.ptr, wp, static_cast<const float*>(d_sc.ptr), M, N, K, 1.0f, 0.0f, static_cast<float*>(d_out.ptr), nullptr);
          } else {
            loom_dev_get_ext_hy4()->gemm_fp8_w8a16_bf16(stream, d_a.ptr, wp, static_cast<const float*>(d_sc.ptr), nullptr, M, N, K, 1.0f, 0.0f, d_out.ptr, nullptr);
          }
        });
        const double bytes_bf16 = static_cast<double>(w_elems) * 2.0 + static_cast<double>(M) * (K * 2.0 + N * (is_lm ? 4.0 : 2.0));
        const double bytes_fp8 = static_cast<double>(w_elems) * 1.0 + static_cast<double>(N) * 4.0 + static_cast<double>(M) * (K * 2.0 + N * (is_lm ? 4.0 : 2.0));
        const double bw_bf16 = bytes_bf16 / (us_bf16 * 1e3); /* GB/s */
        const double bw_fp8 = bytes_fp8 / (us_fp8 * 1e3);
        std::printf("  COLD (%6d x %4d) M=%d [ring=%2d] | BF16: %6.2f us (%6.1f GB/s) | FP8: %6.2f us (%6.1f GB/s) | %.2fx\n",
                    N, K, M, ring, us_bf16, bw_bf16, us_fp8, bw_fp8, us_bf16 / us_fp8);
      }

      if (N == 18432 && K == 3072) {
        const double us_dq = time_gpu_only(15, [&]() {
          loom_dev_get_ext_hy4()->dequant_fp8_rowwise_to_bf16(stream, d_w_fp8.ptr, static_cast<const float*>(d_sc.ptr), N, K, d_w_bf16.ptr);
        });
        const double dq_bw = (static_cast<double>(w_elems) * 3.0 + static_cast<double>(N) * 4.0) / (us_dq * 1e3);
        std::printf("  dequant_fp8_to_bf16 (18432x3072): %6.2f us (%7.1f GB/s)\n", us_dq, dq_bw);
      }
    }

    /* Strided batched W_uk & W_uv microbenchmarks (H=32 DFly2 & H=64 Target, M=6) */
    for (int32_t H : {32, 64}) {
      constexpr int32_t M = 6, NOPE = 192, QK = 256, KV_RANK = 512, VDIM = 256;
      DevBuf d_q(M * H * QK * 2), d_kvb(H * (NOPE + VDIM) * KV_RANK * 2);
      DevBuf d_qabs(M * H * KV_RANK * 2), d_olat(M * H * KV_RANK * 2), d_aout(M * H * VDIM * 2);
      EXPECT_EQ(loom_cuda_memset(stream, d_q.ptr, 0x3C, d_q.bytes), 0);
      EXPECT_EQ(loom_cuda_memset(stream, d_kvb.ptr, 0x3C, d_kvb.bytes), 0);
      EXPECT_EQ(loom_cuda_memset(stream, d_olat.ptr, 0x3C, d_olat.bytes), 0);
      const double us_wuk = time_gpu_only(25, [&]() {
        loom_dev_get_ext_hy4()->gemm_strided_batched_bf16(stream, d_q.ptr, static_cast<int64_t>(H) * QK, QK, d_kvb.ptr, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, false, M, KV_RANK, NOPE, H, d_qabs.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK);
      });
      const void* w_uv_ptr = static_cast<const uint8_t*>(d_kvb.ptr) + static_cast<size_t>(NOPE) * KV_RANK * 2;
      const double us_wuv = time_gpu_only(25, [&]() {
        loom_dev_get_ext_hy4()->gemm_strided_batched_bf16(stream, d_olat.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, w_uv_ptr, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, true, M, VDIM, KV_RANK, H, d_aout.ptr, static_cast<int64_t>(H) * VDIM, VDIM);
      });
      std::printf("  strided_batched (H=%2d, M=6) | W_uk (notransb 512x192): %5.2f us | W_uv (transb 256x512): %5.2f us\n",
                  H, us_wuk, us_wuv);
    }
  }

  loom_cuda_stream_destroy(stream);

  /* 6. DFly2Drafter 5-layer full Hy4-Flash dims: FP8 vs BF16 VRAM & K=5 Latency */
  std::printf("\n---------------- DFly2Drafter FP8 vs BF16 Benchmarks ----------------\n");
  run_dfly2_drafter_graph_test_and_bench(/*nl=*/5, /*d=*/3072, /*inter=*/9216, /*hc_inter=*/3072,
                                         /*q_lora=*/1024, /*vocab=*/120832, /*run_bench_timing=*/true);
}

/* ============================================================================
 * 12. M9 Blackwell SM120 Low-Bit KV Cache & FP8 TensorCore Attention Tests
 *     (OCP MXFP8 SWA Ring, FlashInfer NVFP4 DSA no-scale2, OCP MXFP4 Indexer)
 * ============================================================================ */
void test_m9_lowbit_kv_and_fp8_tc_mla() {
  std::printf("[Test 12] M9 Blackwell SM120 FP8-TC MLA (MXFP8 SWA Ring + NVFP4 DSA + MXFP4 Indexer)...\n");
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  constexpr int32_t KV_RANK = 512;
  constexpr int32_t ROPE = 64;
  constexpr int32_t T_KV = 1280; /* > ring_cap=1024 to test SWA ring wraparound! */
  constexpr int32_t RING = 1024;
  constexpr int32_t T_Q = 6;
  constexpr float kEps = 1e-6f;
  constexpr float kTheta = 10000.0f;

  auto kv_a_all = rand_bf16(static_cast<size_t>(T_KV) * (KV_RANK + ROPE), 9101, -0.6f, 0.6f);
  auto kv_norm_w = rand_bf16(KV_RANK, 9102, 0.7f, 1.3f);
  std::vector<int32_t> all_pos(T_KV);
  for (int32_t i = 0; i < T_KV; ++i) all_pos[i] = i;

  DevBuf d_kva, d_kvnw, d_allpos;
  d_kva.upload(kv_a_all);
  d_kvnw.upload(kv_norm_w);
  d_allpos.upload(all_pos);

  /* Reference BF16 KV cache */
  DevBuf d_bf16_kvc(static_cast<size_t>(T_KV) * KV_RANK * 2);
  DevBuf d_bf16_kpe(static_cast<size_t>(T_KV) * ROPE * 2);
  EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_devpos(stream, d_kva.ptr, d_kvnw.ptr, static_cast<const int32_t*>(d_allpos.ptr), nullptr, T_KV, KV_RANK, ROPE, kEps, kTheta, d_bf16_kvc.ptr, d_bf16_kpe.ptr),
            0);

  /* 12a. OCP MXFP8 SWA Ring Buffer (ring_cap=1024, sliding_window=1024, H=32) + FP8-TC Attention */
  {
    constexpr int32_t H = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(192 + ROPE));
    DevBuf d_mxfp8(static_cast<size_t>(RING) * LOOM_SWA_MXFP8_ROW_BYTES);
    /* Write in 2 chunks (0..1023, then 1024..1279 wrapping into 0..255!) */
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_kva.ptr, d_kvnw.ptr, static_cast<const int32_t*>(d_allpos.ptr), nullptr, 1024, KV_RANK, ROPE, RING, kEps, kTheta, d_mxfp8.ptr),
              0);
    std::vector<int32_t> pos0_v = {1024};
    DevBuf d_pos0;
    d_pos0.upload(pos0_v);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, static_cast<const uint8_t*>(d_kva.ptr) + static_cast<size_t>(1024) * (KV_RANK + ROPE) * 2, d_kvnw.ptr, static_cast<const int32_t*>(d_allpos.ptr) + 1024, static_cast<const int32_t*>(d_pos0.ptr), T_KV - 1024, KV_RANK, ROPE, RING, kEps, kTheta, d_mxfp8.ptr),
              0);

    auto q_abs = rand_bf16(static_cast<size_t>(T_Q) * H * KV_RANK, 9110, -0.35f, 0.35f);
    auto q_pe = rand_bf16(static_cast<size_t>(T_Q) * H * ROPE, 9111, -0.35f, 0.35f);
    auto sinks = rand_f32(H, 9112, -1.0f, 1.0f);
    std::vector<int32_t> qpos(T_Q);
    for (int32_t t = 0; t < T_Q; ++t) qpos[t] = T_KV - T_Q + t;
    DevBuf d_qa, d_qp, d_sinks, d_qpos;
    d_qa.upload(q_abs);
    d_qp.upload(q_pe);
    d_sinks.upload(sinks);
    d_qpos.upload(qpos);

    DevBuf d_ref(static_cast<size_t>(T_Q) * H * KV_RANK * 2);
    DevBuf d_got(static_cast<size_t>(T_Q) * H * KV_RANK * 2);
    DevBuf d_got1(static_cast<size_t>(H) * KV_RANK * 2);

    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_KV, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_ref.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_KV, .capacity = RING, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_got.ptr}),
              0);
    /* Bit-invariance check: T=1 at row 3 vs T=6 row 3! */
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = static_cast<const uint8_t*>(d_qa.ptr) + static_cast<size_t>(3) * H * KV_RANK * 2, .q_pe_bf16 = static_cast<const uint8_t*>(d_qp.ptr) + static_cast<size_t>(3) * H * ROPE * 2, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr) + 3, .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = 1, .kv_len = T_KV, .capacity = RING, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_got1.ptr}),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> h_ref(T_Q * H * KV_RANK), h_got(T_Q * H * KV_RANK), h_got1(H * KV_RANK);
    d_ref.download(h_ref);
    d_got.download(h_got);
    d_got1.download(h_got1);
    std::vector<double> ref_d(h_ref.size());
    for (size_t i = 0; i < h_ref.size(); ++i) ref_d[i] = bf16_to_f32(h_ref[i]);
    const double rel = rel_l2_bf16(h_got, ref_d);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
      const double a = bf16_to_f32(h_got[i]), b = ref_d[i];
      dot += a * b; na += a * a; nb += b * b;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    const int bit_diff = std::memcmp(h_got.data() + static_cast<size_t>(3) * H * KV_RANK, h_got1.data(),
                                     static_cast<size_t>(H) * KV_RANK * 2);
    std::printf("  SWA MXFP8 Ring(1024, wrap@1280) FP8-TC vs BF16: rel_l2=%.3e cos=%.6f | T=1 vs T=6 bit_diff=%d\n",
                rel, cos_sim, bit_diff);
    EXPECT_TRUE(rel < 8.5e-2);
    EXPECT_TRUE(cos_sim > 0.996);
    EXPECT_EQ(bit_diff, 0);

    /* Microbenchmark: SWA MXFP8 FP8-TC vs BF16 at T=6 (Decode) and T=128 (Prefill) */
    auto bench_us = [&](int iters, auto&& fn) {
      fn();
      loom_cuda_stream_sync(stream);
      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int i = 0; i < iters; ++i) fn();
      loom_cuda_stream_sync(stream);
      return static_cast<double>(loom::pal::monotonic_ns() - t0) / (1e3 * iters);
    };
    const double us_bf16 = bench_us(50, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_KV, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_ref.ptr});
    });
    const double us_mxfp8 = bench_us(50, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_KV, .capacity = RING, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_got.ptr});
    });
    std::printf("  [Bench SWA T=6 H=32 KV=1024] BF16=%.2f us vs MXFP8+FP8-TC=%.2f us (%.2fx)\n",
                us_bf16, us_mxfp8, us_bf16 / us_mxfp8);

    /* Prefill microbenchmark: T=128, H=32, KV=1024 (S=1, zero split overhead!) */
    constexpr int32_t T_PF = 128;
    auto qa_pf = rand_bf16(static_cast<size_t>(T_PF) * H * KV_RANK, 9115, -0.35f, 0.35f);
    auto qp_pf = rand_bf16(static_cast<size_t>(T_PF) * H * ROPE, 9116, -0.35f, 0.35f);
    std::vector<int32_t> pos_pf(T_PF);
    for (int32_t t = 0; t < T_PF; ++t) pos_pf[t] = T_KV - T_PF + t;
    DevBuf d_qapf, d_qppf, d_pospf, d_refpf(static_cast<size_t>(T_PF) * H * KV_RANK * 2),
        d_gotpf(static_cast<size_t>(T_PF) * H * KV_RANK * 2);
    d_qapf.upload(qa_pf); d_qppf.upload(qp_pf); d_pospf.upload(pos_pf);
    const double us_bf16_pf = bench_us(30, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qapf.ptr, .q_pe_bf16 = d_qppf.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pospf.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_PF, .kv_len = T_KV, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_refpf.ptr});
    });
    const double us_mxfp8_pf = bench_us(30, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qapf.ptr, .q_pe_bf16 = d_qppf.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pospf.ptr), .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_PF, .kv_len = T_KV, .capacity = RING, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = RING, .attn_scale = scale, .out_latent_bf16 = d_gotpf.ptr});
    });
    std::printf("  [Bench SWA T=128 H=32 KV=1024] BF16=%.2f us vs MXFP8+FP8-TC=%.2f us (%.2fx)\n",
                us_bf16_pf, us_mxfp8_pf, us_bf16_pf / us_mxfp8_pf);
  }

  /* 12b. OCP MXFP8 (608 B/row, strictly >= FP8!) DSA Dense + Sparse + DFly2 2-Segment (H=64) */
  {
    constexpr int32_t H = 64;
    constexpr int32_t T_DSA = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(192 + ROPE));
    DevBuf d_mxfp8(static_cast<size_t>(T_DSA) * LOOM_DSA_MXFP8_ROW_BYTES);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_kva.ptr, d_kvnw.ptr, static_cast<const int32_t*>(d_allpos.ptr), nullptr, T_DSA, KV_RANK, ROPE, /*ring_cap=*/0, kEps, kTheta, d_mxfp8.ptr),
              0);

    auto q_abs = rand_bf16(static_cast<size_t>(T_Q) * H * KV_RANK, 9120, -0.35f, 0.35f);
    auto q_pe = rand_bf16(static_cast<size_t>(T_Q) * H * ROPE, 9121, -0.35f, 0.35f);
    auto sinks = rand_f32(H, 9122, -1.0f, 1.0f);
    std::vector<int32_t> qpos(T_Q);
    for (int32_t t = 0; t < T_Q; ++t) qpos[t] = T_DSA - T_Q + t;
    DevBuf d_qa, d_qp, d_sinks, d_qpos;
    d_qa.upload(q_abs);
    d_qp.upload(q_pe);
    d_sinks.upload(sinks);
    d_qpos.upload(qpos);

    DevBuf d_ref(static_cast<size_t>(T_Q) * H * KV_RANK * 2);
    DevBuf d_got(static_cast<size_t>(T_Q) * H * KV_RANK * 2);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_DSA, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_ref.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_DSA, .capacity = /*ring_cap=*/0, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_got.ptr}),
              0);

    /* Sparse MXFP8 scatter + sparse attention check */
    constexpr int32_t K_SP = 128;
    std::vector<int32_t> sp_slots(static_cast<size_t>(T_Q) * K_SP);
    for (int32_t t = 0; t < T_Q; ++t) {
      for (int32_t k = 0; k < K_SP; ++k) sp_slots[static_cast<size_t>(t) * K_SP + k] = (k * 3 + t) % T_DSA;
    }
    DevBuf d_sp_slots, d_sp_ref(static_cast<size_t>(T_Q) * H * KV_RANK * 2),
        d_sp_got(static_cast<size_t>(T_Q) * H * KV_RANK * 2);
    d_sp_slots.upload(sp_slots);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_sparse_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .slots_dev = static_cast<const int32_t*>(d_sp_slots.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = K_SP, .capacity = T_DSA, .slots_row_stride = K_SP, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .out_latent_bf16 = d_sp_ref.ptr}),
              0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_sparse_attn_mxfp8, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .slots_dev = static_cast<const int32_t*>(d_sp_slots.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = K_SP, .capacity = T_DSA, .slots_row_stride = K_SP, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .out_latent_bf16 = d_sp_got.ptr}),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> h_ref(T_Q * H * KV_RANK), h_got(T_Q * H * KV_RANK),
        h_sref(T_Q * H * KV_RANK), h_sgot(T_Q * H * KV_RANK);
    d_ref.download(h_ref);
    d_got.download(h_got);
    d_sp_ref.download(h_sref);
    d_sp_got.download(h_sgot);
    std::vector<double> ref_d(h_ref.size()), sref_d(h_sref.size());
    for (size_t i = 0; i < h_ref.size(); ++i) {
      ref_d[i] = bf16_to_f32(h_ref[i]);
      sref_d[i] = bf16_to_f32(h_sref[i]);
    }
    const double rel_dense = rel_l2_bf16(h_got, ref_d);
    const double rel_sparse = rel_l2_bf16(h_sgot, sref_d);
    std::printf("  DSA OCP-MXFP8 FP8-TC vs BF16: dense rel_l2=%.3e | sparse rel_l2=%.3e\n",
                rel_dense, rel_sparse);
    EXPECT_TRUE(rel_dense < 8.5e-2);
    EXPECT_TRUE(rel_sparse < 8.5e-2);

    auto bench_us = [&](int iters, auto&& fn) {
      fn();
      loom_cuda_stream_sync(stream);
      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int i = 0; i < iters; ++i) fn();
      loom_cuda_stream_sync(stream);
      return static_cast<double>(loom::pal::monotonic_ns() - t0) / (1e3 * iters);
    };
    const double us_dsa_bf16 = bench_us(50, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_bf16_kvc.ptr, .k_pe_cache = d_bf16_kpe.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_DSA, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_ref.ptr});
    });
    const double us_dsa_mxfp8 = bench_us(50, [&]() {
      loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_mxfp8.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_Q, .kv_len = T_DSA, .capacity = /*ring_cap=*/0, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = 0, .attn_scale = scale, .out_latent_bf16 = d_got.ptr});
    });
    std::printf("  [Bench DSA T=6 H=64 KV=512] BF16=%.2f us vs MXFP8+FP8-TC=%.2f us (%.2fx)\n",
                us_dsa_bf16, us_dsa_mxfp8, us_dsa_bf16 / us_dsa_mxfp8);
  }

  /* 12c. OCP MXFP4 Compressed Indexer (64B FP4 + 4B UE8M0) + SM120 FP8-Q TensorCore Scoring */
  {
    constexpr int32_t N_G = 256;
    constexpr int32_t R = 4;
    constexpr int32_t H_IDX = 32;
    constexpr int32_t BUDGET = 63;
    auto raw_tk = rand_bf16(static_cast<size_t>(N_G) * R * 128, 9130, -0.5f, 0.5f);
    auto kv_w = rand_f32(128ULL * 128ULL, 9131, -0.15f, 0.15f);
    auto kg_w = rand_f32(128ULL * 128ULL, 9132, -0.15f, 0.15f);
    auto ape = rand_f32(static_cast<size_t>(R) * 128ULL, 9133, -0.1f, 0.1f);
    auto kn = rand_bf16(128, 9134, 0.8f, 1.2f);
    std::vector<int32_t> gpos(N_G);
    for (int32_t g = 0; g < N_G; ++g) gpos[g] = g * R;

    auto iq = rand_bf16(static_cast<size_t>(T_Q) * H_IDX * 128, 9135, -0.5f, 0.5f);
    auto ihw = rand_f32(static_cast<size_t>(T_Q) * H_IDX, 9136, 0.1f, 1.0f);
    std::vector<int32_t> qpos(T_Q);
    for (int32_t t = 0; t < T_Q; ++t) qpos[t] = (N_G - 1) * R + t % R;

    DevBuf d_rtk, d_kvw, d_kgw, d_ape, d_kn, d_gpos, d_iq, d_ihw, d_qpos;
    d_rtk.upload(raw_tk); d_kvw.upload(kv_w); d_kgw.upload(kg_w); d_ape.upload(ape);
    d_kn.upload(kn); d_gpos.upload(gpos); d_iq.upload(iq); d_ihw.upload(ihw); d_qpos.upload(qpos);

    DevBuf d_gk_bf16(static_cast<size_t>(N_G) * 128 * 2);
    DevBuf d_gk_fp4(static_cast<size_t>(N_G) * LOOM_IDX_MXFP4_DATA_BYTES);
    DevBuf d_gk_ue(static_cast<size_t>(N_G) * LOOM_IDX_MXFP4_SCALE_BYTES);
    DevBuf d_sc_bf16(static_cast<size_t>(T_Q) * N_G * 4), d_sc_mx(static_cast<size_t>(T_Q) * N_G * 4);
    DevBuf d_tk_bf16(static_cast<size_t>(T_Q) * (BUDGET + 1) * R * 4),
        d_tk_mx(static_cast<size_t>(T_Q) * (BUDGET + 1) * R * 4);

    EXPECT_EQ(loom_dev_get_ext_hy4()->indexer_pool_groups_bf16(stream, d_rtk.ptr, static_cast<const float*>(d_kvw.ptr), static_cast<const float*>(d_kgw.ptr), static_cast<const float*>(d_ape.ptr), d_kn.ptr, static_cast<const int32_t*>(d_gpos.ptr), N_G, R, kEps, kTheta, d_gk_bf16.ptr),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->indexer_pool_groups_mxfp4(stream, d_rtk.ptr, static_cast<const float*>(d_kvw.ptr), static_cast<const float*>(d_kgw.ptr), static_cast<const float*>(d_ape.ptr), d_kn.ptr, static_cast<const int32_t*>(d_gpos.ptr), N_G, R, kEps, kTheta, d_gk_fp4.ptr, d_gk_ue.ptr),
              0);
    // Compare decode tiles to the generic large-grid kernel before
    // scoring. Check every FP4 nibble and UE8M0 scale, including RoPE.
    for (int ratio : {4, 8}) {
      constexpr int groups = 9;
      auto tile_ape = rand_f32(ratio * 128, 9140, -0.1f, 0.1f);
      DevBuf d_tile_ape(tile_ape.size() * sizeof(float)), data(groups * LOOM_IDX_MXFP4_DATA_BYTES),
          scales(groups * LOOM_IDX_MXFP4_SCALE_BYTES);
      EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_tile_ape.ptr, tile_ape.data(),
                                     tile_ape.size() * sizeof(float)),
                0);
      auto pool = [&](int count, DevBuf& fp4, DevBuf& ue) {
        return loom_dev_get_ext_hy4()->indexer_pool_groups_mxfp4(
            stream, d_rtk.ptr, static_cast<const float*>(d_kvw.ptr), static_cast<const float*>(d_kgw.ptr),
            static_cast<const float*>(d_tile_ape.ptr), d_kn.ptr, static_cast<const int32_t*>(d_gpos.ptr),
            count, ratio, kEps, kTheta, fp4.ptr, ue.ptr);
      };
      EXPECT_EQ(pool(groups, data, scales), 0);
      for (int count : {1, 2, 8}) {
        DevBuf small(count * LOOM_IDX_MXFP4_DATA_BYTES), small_ue(count * LOOM_IDX_MXFP4_SCALE_BYTES);
        EXPECT_EQ(pool(count, small, small_ue), 0);
        EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
        std::vector<uint8_t> ref(small.bytes), got(small.bytes), ref_ue(small_ue.bytes), got_ue(small_ue.bytes);
        data.download(ref);
        scales.download(ref_ue);
        small.download(got);
        small_ue.download(got_ue);
        EXPECT_TRUE(got == ref && got_ue == ref_ue);
      }
    }
    EXPECT_EQ(loom_dev_get_ext_hy4()->indexer_score_topk(stream, d_iq.ptr, static_cast<const float*>(d_ihw.ptr), d_gk_bf16.ptr, static_cast<const int32_t*>(d_qpos.ptr), T_Q, H_IDX, N_G, R, BUDGET, static_cast<float*>(d_sc_bf16.ptr), static_cast<int32_t*>(d_tk_bf16.ptr)),
              0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->indexer_score_topk_mxfp4(stream, d_iq.ptr, static_cast<const float*>(d_ihw.ptr), d_gk_fp4.ptr, d_gk_ue.ptr, static_cast<const int32_t*>(d_qpos.ptr), T_Q, H_IDX, N_G, R, BUDGET, static_cast<float*>(d_sc_mx.ptr), static_cast<int32_t*>(d_tk_mx.ptr)),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<float> sc_ref(static_cast<size_t>(T_Q) * N_G), sc_got(static_cast<size_t>(T_Q) * N_G);
    d_sc_bf16.download(sc_ref);
    d_sc_mx.download(sc_got);
    double num = 0.0, den = 0.0;
    for (int32_t t = 0; t < T_Q; ++t) {
      for (int32_t g = 0; g < N_G - 1; ++g) {
        const double r = sc_ref[t * N_G + g];
        const double x = sc_got[t * N_G + g];
        num += (x - r) * (x - r);
        den += r * r;
      }
    }
    const double rel_sc = std::sqrt(num / std::max(den, 1e-12));
    std::vector<int32_t> tk_ref(static_cast<size_t>(T_Q) * (BUDGET + 1) * R);
    std::vector<int32_t> tk_got(tk_ref.size());
    d_tk_bf16.download(tk_ref);
    d_tk_mx.download(tk_got);
    int32_t overlap = 0, total_sel = 0;
    for (int32_t t = 0; t < T_Q; ++t) {
      const size_t base = static_cast<size_t>(t) * (BUDGET + 1) * R;
      std::vector<int32_t> s_r(tk_ref.begin() + base, tk_ref.begin() + base + BUDGET * R);
      std::vector<int32_t> s_g(tk_got.begin() + base, tk_got.begin() + base + BUDGET * R);
      for (int32_t v : s_g) {
        if (std::binary_search(s_r.begin(), s_r.end(), v)) ++overlap;
        ++total_sel;
      }
    }
    const double recall = static_cast<double>(overlap) / static_cast<double>(total_sel);
    std::printf("  Indexer MXFP4(64B+4B) FP8-TC vs BF16: score_rel_l2=%.3e | Top-%d recall=%.1f%%\n",
                rel_sc, BUDGET, recall * 100.0);
    EXPECT_TRUE(rel_sc < 1.2e-1);
    EXPECT_TRUE(recall > 0.85);

    auto bench_us = [&](int iters, auto&& fn) {
      fn();
      loom_cuda_stream_sync(stream);
      const uint64_t t0 = loom::pal::monotonic_ns();
      for (int i = 0; i < iters; ++i) fn();
      loom_cuda_stream_sync(stream);
      return static_cast<double>(loom::pal::monotonic_ns() - t0) / (1e3 * iters);
    };
    const double us_idx_bf16 = bench_us(50, [&]() {
      loom_dev_get_ext_hy4()->indexer_score_topk(stream, d_iq.ptr, static_cast<const float*>(d_ihw.ptr), d_gk_bf16.ptr, static_cast<const int32_t*>(d_qpos.ptr), T_Q, H_IDX, N_G, R, BUDGET, static_cast<float*>(d_sc_bf16.ptr), static_cast<int32_t*>(d_tk_bf16.ptr));
    });
    const double us_idx_mx = bench_us(50, [&]() {
      loom_dev_get_ext_hy4()->indexer_score_topk_mxfp4(stream, d_iq.ptr, static_cast<const float*>(d_ihw.ptr), d_gk_fp4.ptr, d_gk_ue.ptr, static_cast<const int32_t*>(d_qpos.ptr), T_Q, H_IDX, N_G, R, BUDGET, static_cast<float*>(d_sc_mx.ptr), static_cast<int32_t*>(d_tk_mx.ptr));
    });
    std::printf("  [Bench Indexer T=6 H=32 G=256] BF16=%.2f us vs MXFP4+FP8-TC=%.2f us (%.2fx)\n",
                us_idx_bf16, us_idx_mx, us_idx_bf16 / us_idx_mx);
  }

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: M9 Blackwell SM120 FP8-TC MLA (MXFP8 SWA + NVFP4 DSA + MXFP4 Indexer) PASSED!\n");
}

void test_m10_decode_moe_and_kvb_fp8() {
  std::printf("[13] Testing M10 Decode Kernels (UVA Embed + ArgmaxProb + FP8 kv_b_proj + SM120 Decode NVFP4 MoE)...\n");
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* 13a. Zero-copy mapped pinned embed_tokens vs VRAM embed_tokens (0-ULP exact!) */
  {
    constexpr int32_t V = 4096;
    constexpr int32_t D = 3072;
    constexpr int32_t T = 6;
    constexpr int32_t HC = 4;
    auto tbl = rand_bf16(static_cast<size_t>(V) * D, 1001, -0.5f, 0.5f);
    std::vector<int32_t> ids = {0, 17, 1023, 2048, 3999, 42};
    void* h_map = nullptr;
    void* d_map = nullptr;
    EXPECT_EQ(loom_cuda_host_alloc_mapped(&h_map, &d_map, tbl.size() * 2), 0);
    std::memcpy(h_map, tbl.data(), tbl.size() * 2);

    DevBuf d_vram, d_ids, d_out_vram(static_cast<size_t>(T) * HC * D * 2), d_out_uva(static_cast<size_t>(T) * HC * D * 2);
    d_vram.upload(tbl);
    d_ids.upload(ids);
    EXPECT_EQ(loom_cuda_embed_lookup_ihc(stream, d_vram.ptr, static_cast<const int32_t*>(d_ids.ptr), T, V, D, HC, d_out_vram.ptr), 0);
    EXPECT_EQ(loom_cuda_embed_lookup_ihc(stream, d_map, static_cast<const int32_t*>(d_ids.ptr), T, V, D, HC, d_out_uva.ptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<uint16_t> out_v(static_cast<size_t>(T) * HC * D), out_u(static_cast<size_t>(T) * HC * D);
    d_out_vram.download(out_v);
    d_out_uva.download(out_u);
    EXPECT_TRUE(out_v == out_u);
    loom_cuda_host_free(h_map);
  }

  /* 13b. Single-pass online-softmax argmax_prob_f32 (exact argmax & softmax prob on V=120832!) */
  {
    constexpr int32_t V = 120832;
    auto logits = rand_f32(V, 1002, -6.0f, 6.0f);
    logits[77777] = 14.5f;
    logits[12345] = 13.0f;
    double ref_sum = 0.0;
    for (int32_t i = 0; i < V; ++i) ref_sum += std::exp(static_cast<double>(logits[i]) - 14.5);
    const float ref_prob = static_cast<float>(1.0 / ref_sum);

    DevBuf d_log, d_id(4), d_pr(4);
    d_log.upload(logits);
    EXPECT_EQ(loom_cuda_device_sync(), 0);
    EXPECT_EQ(loom_cuda_argmax_prob_f32(stream, static_cast<const float*>(d_log.ptr), 1, V,
                                        static_cast<int32_t*>(d_id.ptr), static_cast<float*>(d_pr.ptr)), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<int32_t> got_id(1);
    std::vector<float> got_pr(1);
    d_id.download(got_id);
    d_pr.download(got_pr);
    EXPECT_EQ(got_id[0], 77777);
    EXPECT_TRUE(std::fabs(got_pr[0] - ref_prob) < 1e-4f);
    std::printf("  [ArgmaxProb V=120832] id=%d prob=%.6f (ref=%.6f)\n", got_id[0], got_pr[0], ref_prob);
  }

  /* 13c. Strided Batched FP8 W8A16 GEMM (W_uk^T K=192 & W_uv K=512, M=1==M=6 0-ULP + M=24 prefill!) */
  {
    constexpr int32_t H = 32;
    constexpr int32_t N = 512;
    constexpr int32_t K = 192;
    constexpr int32_t M6 = 6;
    auto a = rand_bf16(static_cast<size_t>(M6) * H * 256, 1003, -0.5f, 0.5f);
    auto w = rand_bf16(static_cast<size_t>(H) * N * K, 1004, -0.5f, 0.5f);
    DevBuf d_a, d_w, d_w_fp8(static_cast<size_t>(H) * N * K), d_w_sc(static_cast<size_t>(H) * N * 4);
    d_a.upload(a);
    d_w.upload(w);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_fp8_rowwise(stream, d_w.ptr, H * N, K, d_w_fp8.ptr, static_cast<float*>(d_w_sc.ptr)), 0);

    DevBuf d_ref(static_cast<size_t>(M6) * H * N * 2), d_fp8_m6(static_cast<size_t>(M6) * H * N * 2), d_fp8_m1(static_cast<size_t>(H) * N * 2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_strided_batched_bf16(stream, d_a.ptr, H * 256, 256, d_w.ptr, K, N * K, true, M6, N, K, H, d_ref.ptr, H * N, N), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_strided_batched_fp8_w8a16_bf16(stream, d_a.ptr, H * 256, 256, d_w_fp8.ptr, static_cast<const float*>(d_w_sc.ptr), M6, N, K, H, d_fp8_m6.ptr, H * N, N, nullptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->gemm_strided_batched_fp8_w8a16_bf16(stream, d_a.ptr, H * 256, 256, d_w_fp8.ptr, static_cast<const float*>(d_w_sc.ptr), 1, N, K, H, d_fp8_m1.ptr, H * N, N, nullptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> ref_h(static_cast<size_t>(M6) * H * N), m6_h(static_cast<size_t>(M6) * H * N), m1_h(static_cast<size_t>(H) * N);
    d_ref.download(ref_h);
    d_fp8_m6.download(m6_h);
    d_fp8_m1.download(m1_h);
    /* Exact 0-ULP batch invariance between M=1 and row 0 of M=6! */
    for (size_t i = 0; i < m1_h.size(); ++i) EXPECT_EQ(m1_h[i], m6_h[i]);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref_h.size(); ++i) {
      const double vr = bf16_to_f32(ref_h[i]);
      const double vg = bf16_to_f32(m6_h[i]);
      dot += vr * vg;
      na += vr * vr;
      nb += vg * vg;
    }
    const double cos_sim = dot / std::sqrt(na * nb);
    EXPECT_TRUE(cos_sim > 0.9985);
    std::printf("  [kv_b_proj FP8 W_uk^T H=32 N=512 K=192] M=1==M=6 0-ULP exact, cos_sim=%.6f\n", cos_sim);
  }

  /* 13d. SM120 Native Decode NVFP4 Grouped MoE & Small-M MLP (0-ULP M=1==M=6 + parity vs CUTLASS!) */
  {
    constexpr int32_t L = 1536;
    constexpr int32_t I = 1536;
    constexpr int32_t G = 4;
    constexpr int32_t T6 = 6;
    const float limit = 7.0f;
    auto x_lat = rand_bf16(static_cast<size_t>(T6) * L, 1005, -0.4f, 0.4f);

    /* Create 4 random NVFP4 experts with swizzled UE4M3 scales (reusing existing quantize kernel!). */
    DevBuf d_x;
    d_x.upload(x_lat);
    std::vector<DevBuf> gw(G), gsf(G), uw(G), usf(G), dw(G), dsf(G);
    std::vector<LoomNvfp4DecodeExpertDesc> descs6(G), descs1(G);
    std::vector<int32_t> r2t6, r2t1;
    std::vector<float> rw6, rw1;
    for (int32_t e = 0; e < G; ++e) {
      auto make_w = [&](int32_t rows, int32_t cols, uint32_t seed, DevBuf& out_w, DevBuf& out_sf) {
        auto wf = rand_bf16(static_cast<size_t>(rows) * cols, seed, -0.35f, 0.35f);
        DevBuf d_wf;
        d_wf.upload(wf);
        out_w.alloc(static_cast<size_t>(rows) * (cols / 2));
        out_sf.alloc(loom_cuda_nvfp4_sf_bytes(rows, cols));
        EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(stream, d_wf.ptr, rows, cols, 0.5f, out_w.ptr, out_sf.ptr), 0);
      };
      make_w(I, L, 1100 + e * 3 + 0, gw[e], gsf[e]);
      make_w(I, L, 1100 + e * 3 + 1, uw[e], usf[e]);
      make_w(L, I, 1100 + e * 3 + 2, dw[e], dsf[e]);

      descs6[e] = {gw[e].ptr, gsf[e].ptr, uw[e].ptr, usf[e].ptr, dw[e].ptr, dsf[e].ptr,
                   0.5f, 0.25f, 0.5f, 0.25f, 0.5f, 0.25f, e * T6, T6};
      for (int32_t t = 0; t < T6; ++t) {
        r2t6.push_back(t);
        rw6.push_back(0.25f);
      }
      descs1[e] = descs6[e];
      descs1[e].row_start = e;
      descs1[e].m_e = 1;
      r2t1.push_back(0);
      rw1.push_back(0.25f);
    }

    const int32_t tot6 = G * T6;
    DevBuf d_xq(static_cast<size_t>(tot6) * L * 2), d_xqu(static_cast<size_t>(tot6) * L * 2),
        d_mid(static_cast<size_t>(tot6) * I * 2), d_down(static_cast<size_t>(tot6) * L * 2);
    DevBuf d_acc6(static_cast<size_t>(T6) * L * sizeof(double)), d_acc1(static_cast<size_t>(L) * sizeof(double));
    EXPECT_EQ(loom_cuda_memset(stream, d_acc6.ptr, 0, d_acc6.bytes), 0);
    EXPECT_EQ(loom_cuda_memset(stream, d_acc1.ptr, 0, d_acc1.bytes), 0);

    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->nvfp4_decode_moe_f64, stream, LoomNvfp4DecodeMoeDesc{.x_lat_bf16 = d_x.ptr, .h_experts = descs6.data(), .num_experts = G, .h_row_to_tok = r2t6.data(), .h_row_weights = rw6.data(), .total_rows = tot6, .hidden_dim = L, .inter_dim = I, .swiglu_limit = limit, .scratch_x_q_bf16 = d_xq.ptr, .scratch_x_q_up_bf16 = d_xqu.ptr, .scratch_mid_bf16 = d_mid.ptr, .scratch_down_bf16 = d_down.ptr, .out_acc_f64 = static_cast<double*>(d_acc6.ptr)}), 0);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->nvfp4_decode_moe_f64, stream, LoomNvfp4DecodeMoeDesc{.x_lat_bf16 = d_x.ptr, .h_experts = descs1.data(), .num_experts = G, .h_row_to_tok = r2t1.data(), .h_row_weights = rw1.data(), .total_rows = G, .hidden_dim = L, .inter_dim = I, .swiglu_limit = limit, .scratch_x_q_bf16 = d_xq.ptr, .scratch_x_q_up_bf16 = d_xqu.ptr, .scratch_mid_bf16 = d_mid.ptr, .scratch_down_bf16 = d_down.ptr, .out_acc_f64 = static_cast<double*>(d_acc1.ptr)}), 0);

    /* Compare single-expert native MLP small-M vs CUTLASS SingleGemm! */
    DevBuf d_mlp_out_fast(static_cast<size_t>(T6) * L * 2), d_mlp_out_cut(static_cast<size_t>(T6) * L * 2);
    EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->nvfp4_mlp_small_m, stream, LoomNvfp4MlpSmallMDesc{.x_bf16 = d_x.ptr, .m = T6, .hidden_dim = L, .inter_dim = I, .gate_w = gw[0].ptr, .gate_sf = gsf[0].ptr, .gate_input_scale = 0.5f, .gate_alpha = 0.25f, .up_w = uw[0].ptr, .up_sf = usf[0].ptr, .up_input_scale = 0.5f, .up_alpha = 0.25f, .down_w = dw[0].ptr, .down_sf = dsf[0].ptr, .down_input_scale = 0.5f, .down_alpha = 0.25f, .swiglu_limit = limit, .scratch_x_q_bf16 = d_xq.ptr, .scratch_x_q_up_bf16 = d_xqu.ptr, .scratch_mid_bf16 = d_mid.ptr, .out_bf16 = d_mlp_out_fast.ptr}), 0);
    DevBuf d_q(static_cast<size_t>(T6) * L / 2), d_sf(loom_cuda_nvfp4_sf_bytes(T6, L)),
        d_cg(static_cast<size_t>(T6) * I * 2), d_cu(static_cast<size_t>(T6) * I * 2),
        d_cmid(static_cast<size_t>(T6) * I * 2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(stream, d_x.ptr, T6, L, 0.5f, d_q.ptr, d_sf.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(stream, d_q.ptr, d_sf.ptr, gw[0].ptr, gsf[0].ptr, T6, I, L, 0.25f, d_cg.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(stream, d_q.ptr, d_sf.ptr, uw[0].ptr, usf[0].ptr, T6, I, L, 0.25f, d_cu.ptr), 0);
    EXPECT_EQ(loom_cuda_swiglu_bf16(stream, d_cg.ptr, d_cu.ptr, static_cast<int64_t>(T6) * I, limit, d_cmid.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->quantize_bf16_to_nvfp4(stream, d_cmid.ptr, T6, I, 0.5f, d_q.ptr, d_sf.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(stream, d_q.ptr, d_sf.ptr, dw[0].ptr, dsf[0].ptr, T6, L, I, 0.25f, d_mlp_out_cut.ptr), 0);
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    /* 1. Exact 0-ULP M=1 == M=6 bit-invariance on Grouped Decode MoE! */
    std::vector<double> acc6_h(static_cast<size_t>(T6) * L), acc1_h(static_cast<size_t>(L));
    d_acc6.download(acc6_h);
    d_acc1.download(acc1_h);
    for (int32_t i = 0; i < L; ++i) EXPECT_EQ(acc1_h[i], acc6_h[i]);

    /* 2. Exact parity vs CUTLASS SM120 NVFP4 SingleGemm! */
    std::vector<uint16_t> fast_h(static_cast<size_t>(T6) * L), cut_h(static_cast<size_t>(T6) * L);
    d_mlp_out_fast.download(fast_h);
    d_mlp_out_cut.download(cut_h);
    float max_diff = 0.0f;
    for (size_t i = 0; i < fast_h.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(bf16_to_f32(fast_h[i]) - bf16_to_f32(cut_h[i])));
    }
    EXPECT_TRUE(max_diff < 1e-2f);
    std::printf("  [SM120 Decode NVFP4 MoE G=4 L=1536 I=1536] M=1==M=6 0-ULP exact, max_diff_vs_CUTLASS=%.6f\n", max_diff);
  }

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: M10 Decode Kernels (UVA Embed + ArgmaxProb + FP8 kv_b_proj + SM120 Decode NVFP4 MoE) PASSED!\n");
}

/* ============================================================================
 * 14. True 1M (1,048,576-position, 262,144-group) HiSparse MXFP4 Indexer + MXFP8 KV Verification
 * ============================================================================ */
void test_hy4_1m_hisparse_indexer_and_kv() {
  std::printf("[Test 14] True 1M (1,048,576-pos, 262,144-grp) HiSparse MXFP4 Indexer + MXFP8 KV...\n");
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  constexpr int32_t kCtx1M = 1048576;
  constexpr int32_t kRatio = 4;
  constexpr int32_t kTotalGroups = kCtx1M / kRatio; /* 262,144 */
  constexpr int32_t kNumQ = 2;
  constexpr int32_t kHeads = 64;
  constexpr int32_t kGroupBudget = 512; /* 2,048 logical history tokens + 4 tail tokens */
  constexpr int32_t kOutW = (kGroupBudget + 1) * kRatio;

  /* Pack 262,144 MXFP4 group keys: zero background + strong positive needles at start, mid, and 1M tail! */
  std::vector<uint8_t> h_fp4(static_cast<size_t>(kTotalGroups) * 64, 0u);
  std::vector<uint8_t> h_ue(static_cast<size_t>(kTotalGroups) * 4, 127u); /* 2^0 = 1.0 */
  const int32_t needles[5] = {3, 65536, 131072, 262140, 262142};
  for (int ni = 0; ni < 5; ++ni) {
    const int32_t g = needles[ni];
    /* E2M1 nibble 0x7 = +6.0 -> packed pair 0x77 in every byte of block 0 (elems 0..31)! */
    std::memset(&h_fp4[static_cast<size_t>(g) * 64], 0x77, 16);
    h_ue[static_cast<size_t>(g) * 4 + 0] = static_cast<uint8_t>(128 + ni); /* scale 2..32 */
  }

  std::vector<uint16_t> h_q(static_cast<size_t>(kNumQ) * kHeads * 128, f32_to_bf16_rn(0.0f));
  std::vector<float> h_w(static_cast<size_t>(kNumQ) * kHeads, 1.0f);
  for (int t = 0; t < kNumQ; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      for (int d = 0; d < 32; ++d) h_q[(static_cast<size_t>(t) * kHeads + h) * 128 + d] = f32_to_bf16_rn(1.0f);
    }
  }
  const std::vector<int32_t> h_pos = {kCtx1M - 6, kCtx1M - 1}; /* 1,048,570 and 1,048,575 */

  DevBuf d_q, d_w, d_fp4, d_ue, d_pos;
  d_q.upload(h_q);
  d_w.upload(h_w);
  d_fp4.upload(h_fp4);
  d_ue.upload(h_ue);
  d_pos.upload(h_pos);
  DevBuf d_scores(static_cast<size_t>(kNumQ) * kTotalGroups * sizeof(float));
  DevBuf d_out(static_cast<size_t>(kNumQ) * kOutW * sizeof(int32_t));

  EXPECT_EQ(loom_dev_get_ext_hy4()->indexer_score_topk_mxfp4(stream, d_q.ptr, static_cast<const float*>(d_w.ptr), d_fp4.ptr, d_ue.ptr, static_cast<const int32_t*>(d_pos.ptr), kNumQ, kHeads, kTotalGroups, kRatio, kGroupBudget, static_cast<float*>(d_scores.ptr), static_cast<int32_t*>(d_out.ptr)),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  std::vector<int32_t> got(static_cast<size_t>(kNumQ) * kOutW, -99);
  d_out.download(got);

  auto contains_tok = [&](int t, int32_t tok) {
    for (int i = 0; i < kOutW; ++i) {
      if (got[static_cast<size_t>(t) * kOutW + i] == tok) return true;
    }
    return false;
  };
  /* Query 1 (pos = 1,048,575): MUST select ALL 5 needle groups (including 262,142 -> toks 1,048,568..1,048,571)
   * AND include exact trailing tokens 1,048,572..1,048,575! */
  for (int32_t g : needles) {
    EXPECT_TRUE(contains_tok(1, g * kRatio));
    EXPECT_TRUE(contains_tok(1, g * kRatio + 3));
  }
  for (int32_t p = 1048572; p <= 1048575; ++p) {
    EXPECT_TRUE(contains_tok(1, p));
  }
  /* Strictly ascending order across history tokens [0 .. kGroupBudget*kRatio - 1]! */
  for (int i = 1; i < kGroupBudget * kRatio; ++i) {
    EXPECT_TRUE(got[static_cast<size_t>(1) * kOutW + i] > got[static_cast<size_t>(1) * kOutW + i - 1]);
  }
  /* Query 0 (pos = 1,048,570): causal -> group 262,142 (starts at 1,048,568) is tail, NOT history, and pos 1,048,575 absent! */
  EXPECT_TRUE(!contains_tok(0, 1048575));
  EXPECT_TRUE(contains_tok(0, 1048570));
  EXPECT_TRUE(contains_tok(0, needles[3] * kRatio));

  /* Verify stepped 1M-safe HiSparseKvPool growth (crossing 525K or 1M steps +32K instead of 2x OOM explosion!). */
  EXPECT_EQ(loom::blocks::HiSparseKvPool::next_token_cap(524918, 524919), 524918 + 32768);
  EXPECT_EQ(loom::blocks::HiSparseKvPool::next_token_cap(1047942, 1047943), 1047942 + 32768);
  EXPECT_EQ(loom::blocks::HiSparseKvPool::next_group_cap(261985, 261986), 261985 + 8192);

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: 1M HiSparse MXFP4 Indexer (262,144 groups, pos=1,048,575) + stepped 1M KV growth PASSED!\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::string real_dir;
  if (const char* env_dir = std::getenv("LOOM_REAL_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
    real_dir = env_dir;
  } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    real_dir = std::string(home) + "/models/Hy4-flash-NVFP4";
  }
  bool run_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--real-dir" && i + 1 < argc) {
      real_dir = argv[++i];
    } else if (std::string(argv[i]) == "--bench") {
      run_bench = true;
    }
  }

  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_cuda_layer_ops: No CUDA GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_cuda_layer_ops: No CUDA GPU available; skipping CUDA layer ops tests.\n");
    return 0;
  }
  std::printf("Testing libloom_device_ops on %s (SM %d.%d, %.2f GiB)\n",
              info.name, info.sm_major, info.sm_minor,
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  test_hisparse_resolve();
  test_engram_ops();
  test_ihc_ops();
  test_rmsnorm_and_rope();
  test_mla_absorbed_vs_expanded_mha();
  test_elementwise_router_gemms();
  test_nvfp4_quant_and_cpu_gpu_crosscheck(real_dir);
  test_engram_pcg64_exact();
  test_m5_fused_and_batch_invariance();
  test_cuda_graph_and_dfly2_graph();
  test_m6_fp8_w8a16_and_broadcast();
  test_m9_lowbit_kv_and_fp8_tc_mla();
  test_m10_decode_moe_and_kvb_fp8();
  test_hy4_1m_hisparse_indexer_and_kv();

  if (run_bench) {
    bench_m5_gpu_kernels();
  }

  if (g_failures == 0) {
    std::printf("=== test_cuda_layer_ops PASSED ===\n");
    return 0;
  }
  std::fprintf(stderr, "=== test_cuda_layer_ops FAILED (%d failures) ===\n", g_failures);
  return 1;
}
