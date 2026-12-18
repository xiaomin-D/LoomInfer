#include "speculative/dfly2_drafter.hpp"
#include "memory/expert_cache.hpp"
#include "memory/hisparse_kv.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"
#include "runtime/gpu_types.hpp"
#include "memory/pal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

/*
 * Pure C++20 M4a DFly2 Speculative Decoding & Transactional Rollback Unit Test Suite
 * (Strict compile firewall: ZERO CUDA/CUTLASS headers!)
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
    EXPECT_EQ(loom_cuda_malloc(&ptr, n), 0);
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
      EXPECT_EQ(loom_cuda_stream_sync(nullptr), 0);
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

std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16_rn(dist(rng));
  return out;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out) v = dist(rng);
  return out;
}

double rel_l2_bf16_vs_f64(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
  double sq_err = 0.0, sq_ref = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(bf16_to_f32(got[i])) - ref[i];
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
  }
  return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

/* FP64 CPU reference helpers */
std::vector<double> cpu_rmsnorm(const std::vector<double>& x,
                                const std::vector<uint16_t>& w_bf16,
                                int32_t rows,
                                int32_t dim,
                                double eps) {
  std::vector<double> out(static_cast<size_t>(rows) * dim, 0.0);
  for (int32_t r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double v = x[static_cast<size_t>(r) * dim + d];
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(dim) + eps);
    for (int32_t d = 0; d < dim; ++d) {
      out[static_cast<size_t>(r) * dim + d] = x[static_cast<size_t>(r) * dim + d] * inv * bf16_to_f32(w_bf16[d]);
    }
  }
  return out;
}

std::vector<double> cpu_linear_bf16w(const std::vector<double>& x,
                                     const std::vector<uint16_t>& w_bf16,
                                     int32_t m,
                                     int32_t n,
                                     int32_t k) {
  std::vector<double> out(static_cast<size_t>(m) * n, 0.0);
  for (int32_t i = 0; i < m; ++i) {
    for (int32_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (int32_t p = 0; p < k; ++p) {
        acc += x[static_cast<size_t>(i) * k + p] * bf16_to_f32(w_bf16[static_cast<size_t>(j) * k + p]);
      }
      out[static_cast<size_t>(i) * n + j] = acc;
    }
  }
  return out;
}

void cpu_rope_interleaved(std::vector<double>& x,
                          const std::vector<int32_t>& positions,
                          int32_t T,
                          int32_t H,
                          int32_t head_stride,
                          int32_t rope_offset,
                          int32_t rope_dim,
                          double theta) {
  const int32_t half = rope_dim / 2;
  for (int32_t t = 0; t < T; ++t) {
    const double pos = static_cast<double>(positions[t]);
    for (int32_t h = 0; h < H; ++h) {
      double* ptr = x.data() + (static_cast<size_t>(t) * H + h) * head_stride + rope_offset;
      for (int32_t p = 0; p < half; ++p) {
        const double inv_f = std::pow(theta, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim));
        const double ang = pos * inv_f;
        const double s = std::sin(ang);
        const double c = std::cos(ang);
        const double x0 = ptr[2 * p];
        const double x1 = ptr[2 * p + 1];
        ptr[2 * p] = x0 * c - x1 * s;
        ptr[2 * p + 1] = x0 * s + x1 * c;
      }
    }
  }
}

/* ============================================================================
 * Test 1: DFly2 MTP Fusion & Hidden Correction GPU vs FP64 CPU Reference
 * ============================================================================ */
void test_dfly2_fusion_and_hidden_correction() {
  std::printf("[Test 1] DFly2 mtp_fusion & hidden_correction GPU vs FP64 CPU reference...\n");
  constexpr int32_t D = 128;
  constexpr int32_t HC_INTER = 128;
  constexpr float kEps = 1e-5f;

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* 1a. MTP Fusion: out = anchor + gate * eh_proj(cat(enorm(anchor), hnorm(target_hidden))) */
  auto anchor = rand_bf16(D, 1001);
  auto target_h = rand_bf16(D, 1002);
  auto enorm_w = rand_bf16(D, 1003, 0.5f, 1.5f);
  auto hnorm_w = rand_bf16(D, 1004, 0.5f, 1.5f);
  auto eh_proj_w = rand_bf16(static_cast<size_t>(D) * (2 * D), 1005, -0.15f, 0.15f);
  auto gate_w = rand_bf16(D, 1006, -0.5f, 0.5f);

  DevBuf d_anchor, d_target_h, d_enorm, d_hnorm, d_eh_proj, d_gate;
  DevBuf d_cat(static_cast<size_t>(2 * D) * 2), d_fused(static_cast<size_t>(D) * 2), d_out(static_cast<size_t>(D) * 2);
  d_anchor.upload(anchor);
  d_target_h.upload(target_h);
  d_enorm.upload(enorm_w);
  d_hnorm.upload(hnorm_w);
  d_eh_proj.upload(eh_proj_w);
  d_gate.upload(gate_w);

  EXPECT_EQ(loom_cuda_rmsnorm_bf16(stream, d_anchor.ptr, d_enorm.ptr, 1, D, kEps, d_cat.ptr), 0);
  EXPECT_EQ(loom_cuda_rmsnorm_bf16(stream, d_target_h.ptr, d_hnorm.ptr, 1, D, kEps,
                                   static_cast<uint8_t*>(d_cat.ptr) + static_cast<size_t>(D) * 2),
            0);
  EXPECT_EQ(loom_cuda_gemm_bf16(stream, d_cat.ptr, d_eh_proj.ptr, nullptr, 1, D, 2 * D, 1.0f, 0.0f, d_fused.ptr), 0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->gated_residual_add_bf16(stream, d_anchor.ptr, d_gate.ptr, d_fused.ptr, 1, D, d_out.ptr), 0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  std::vector<uint16_t> got_mtp(D);
  d_out.download(got_mtp);

  std::vector<double> a_f64(D), th_f64(D);
  for (int32_t i = 0; i < D; ++i) {
    a_f64[i] = bf16_to_f32(anchor[i]);
    th_f64[i] = bf16_to_f32(target_h[i]);
  }
  auto an = cpu_rmsnorm(a_f64, enorm_w, 1, D, kEps);
  auto hn = cpu_rmsnorm(th_f64, hnorm_w, 1, D, kEps);
  std::vector<double> cat_f64(2 * D);
  std::copy(an.begin(), an.end(), cat_f64.begin());
  std::copy(hn.begin(), hn.end(), cat_f64.begin() + D);
  auto fused_f64 = cpu_linear_bf16w(cat_f64, eh_proj_w, 1, D, 2 * D);
  std::vector<double> ref_mtp(D);
  for (int32_t i = 0; i < D; ++i) {
    ref_mtp[i] = a_f64[i] + static_cast<double>(bf16_to_f32(gate_w[i])) * fused_f64[i];
  }
  const double rel_mtp = rel_l2_bf16_vs_f64(got_mtp, ref_mtp);
  EXPECT_TRUE(rel_mtp < 5e-3);

  /* 1b. Hidden Correction: h + down_proj(silu(gate_proj(cat)) * up_proj(cat)) */
  auto hid = rand_bf16(D, 1010);
  auto emb = rand_bf16(D, 1011);
  auto hn_w = rand_bf16(D, 1012, 0.5f, 1.5f);
  auto en_w = rand_bf16(D, 1013, 0.5f, 1.5f);
  auto hc_g_w = rand_bf16(static_cast<size_t>(HC_INTER) * (2 * D), 1014, -0.15f, 0.15f);
  auto hc_u_w = rand_bf16(static_cast<size_t>(HC_INTER) * (2 * D), 1015, -0.15f, 0.15f);
  auto hc_d_w = rand_bf16(static_cast<size_t>(D) * HC_INTER, 1016, -0.15f, 0.15f);

  DevBuf d_hid, d_emb, d_hnw, d_enw, d_hcgw, d_hcuw, d_hcdw;
  DevBuf d_g(HC_INTER * 2), d_u(HC_INTER * 2), d_mid(HC_INTER * 2), d_delta(D * 2), d_corr(D * 2);
  d_hid.upload(hid);
  d_emb.upload(emb);
  d_hnw.upload(hn_w);
  d_enw.upload(en_w);
  d_hcgw.upload(hc_g_w);
  d_hcuw.upload(hc_u_w);
  d_hcdw.upload(hc_d_w);

  EXPECT_EQ(loom_cuda_rmsnorm_bf16(stream, d_hid.ptr, d_hnw.ptr, 1, D, kEps, d_cat.ptr), 0);
  EXPECT_EQ(loom_cuda_rmsnorm_bf16(stream, d_emb.ptr, d_enw.ptr, 1, D, kEps,
                                   static_cast<uint8_t*>(d_cat.ptr) + static_cast<size_t>(D) * 2),
            0);
  EXPECT_EQ(loom_cuda_gemm_bf16(stream, d_cat.ptr, d_hcgw.ptr, nullptr, 1, HC_INTER, 2 * D, 1.0f, 0.0f, d_g.ptr), 0);
  EXPECT_EQ(loom_cuda_gemm_bf16(stream, d_cat.ptr, d_hcuw.ptr, nullptr, 1, HC_INTER, 2 * D, 1.0f, 0.0f, d_u.ptr), 0);
  EXPECT_EQ(loom_cuda_swiglu_bf16(stream, d_g.ptr, d_u.ptr, HC_INTER, 0.0f, d_mid.ptr), 0);
  EXPECT_EQ(loom_cuda_gemm_bf16(stream, d_mid.ptr, d_hcdw.ptr, nullptr, 1, D, HC_INTER, 1.0f, 0.0f, d_delta.ptr), 0);
  EXPECT_EQ(loom_cuda_add_bf16(stream, d_hid.ptr, d_delta.ptr, D, d_corr.ptr), 0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  std::vector<uint16_t> got_hc(D);
  d_corr.download(got_hc);

  std::vector<double> h_f64(D), e_f64(D);
  for (int32_t i = 0; i < D; ++i) {
    h_f64[i] = bf16_to_f32(hid[i]);
    e_f64[i] = bf16_to_f32(emb[i]);
  }
  auto hc_hn = cpu_rmsnorm(h_f64, hn_w, 1, D, kEps);
  auto hc_en = cpu_rmsnorm(e_f64, en_w, 1, D, kEps);
  std::copy(hc_hn.begin(), hc_hn.end(), cat_f64.begin());
  std::copy(hc_en.begin(), hc_en.end(), cat_f64.begin() + D);
  auto gv = cpu_linear_bf16w(cat_f64, hc_g_w, 1, HC_INTER, 2 * D);
  auto uv = cpu_linear_bf16w(cat_f64, hc_u_w, 1, HC_INTER, 2 * D);
  std::vector<double> mv(HC_INTER);
  for (int32_t i = 0; i < HC_INTER; ++i) {
    mv[i] = (gv[i] / (1.0 + std::exp(-gv[i]))) * uv[i];
  }
  auto dv = cpu_linear_bf16w(mv, hc_d_w, 1, D, HC_INTER);
  std::vector<double> ref_hc(D);
  for (int32_t i = 0; i < D; ++i) ref_hc[i] = h_f64[i] + dv[i];
  const double rel_hc = rel_l2_bf16_vs_f64(got_hc, ref_hc);
  EXPECT_TRUE(rel_hc < 1e-2);

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: mtp_fusion rel_l2=%.3e, hidden_correction rel_l2=%.3e\n", rel_mtp, rel_hc);
}

/* ============================================================================
 * Test 2: DFly2 2-Segment MLA Attention (Dense/Sparse x Causal/Bidir + Sinks)
 * ============================================================================ */
void test_dfly2_two_segment_mla_attention() {
  std::printf("[Test 2] DFly2 2-segment Absorbed MLA attention (dense/sparse, causal/bidir, sinks)...\n");
  constexpr int32_t Q = 6, H = 4, KV_RANK = 64, ROPE = 16, HIST_CAP = 32, HIST_LEN = 18;
  const float scale = 1.0f / std::sqrt(64.0f);

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  auto q_abs = rand_bf16(static_cast<size_t>(Q) * H * KV_RANK, 2001);
  auto q_pe = rand_bf16(static_cast<size_t>(Q) * H * ROPE, 2002);
  auto hist_kvc = rand_bf16(static_cast<size_t>(HIST_CAP) * KV_RANK, 2003);
  auto hist_kpe = rand_bf16(static_cast<size_t>(HIST_CAP) * ROPE, 2004);
  auto draft_kvc = rand_bf16(static_cast<size_t>(Q) * KV_RANK, 2005);
  auto draft_kpe = rand_bf16(static_cast<size_t>(Q) * ROPE, 2006);
  auto sinks = rand_f32(H, 2007, -1.0f, 1.0f);

  std::vector<int32_t> sparse_slots = {17, 3, -1, 25, 0, 11, 29, -1, 7, 14, 2, 31};

  DevBuf d_qa, d_qp, d_hkvc, d_hkpe, d_dkvc, d_dkpe, d_sinks, d_slots;
  DevBuf d_out(static_cast<size_t>(Q) * H * KV_RANK * 2);
  d_qa.upload(q_abs);
  d_qp.upload(q_pe);
  d_hkvc.upload(hist_kvc);
  d_hkpe.upload(hist_kpe);
  d_dkvc.upload(draft_kvc);
  d_dkpe.upload(draft_kpe);
  d_sinks.upload(sinks);
  d_slots.upload(sparse_slots);

  auto run_ref = [&](const std::vector<int32_t>* slots_opt, int32_t hlen, bool causal) {
    std::vector<double> ref(static_cast<size_t>(Q) * H * KV_RANK, 0.0);
    for (int32_t t = 0; t < Q; ++t) {
      for (int32_t h = 0; h < H; ++h) {
        std::vector<double> scores;
        std::vector<const uint16_t*> vals;
        for (int32_t j = 0; j < hlen; ++j) {
          const int32_t slot = slots_opt ? (*slots_opt)[static_cast<size_t>(j)] : j;
          if (slot < 0 || slot >= HIST_CAP) continue;
          double dot = 0.0;
          for (int32_t d = 0; d < KV_RANK; ++d) {
            dot += static_cast<double>(bf16_to_f32(q_abs[(t * H + h) * KV_RANK + d])) *
                   bf16_to_f32(hist_kvc[slot * KV_RANK + d]);
          }
          for (int32_t d = 0; d < ROPE; ++d) {
            dot += static_cast<double>(bf16_to_f32(q_pe[(t * H + h) * ROPE + d])) *
                   bf16_to_f32(hist_kpe[slot * ROPE + d]);
          }
          scores.push_back(dot * scale);
          vals.push_back(hist_kvc.data() + static_cast<size_t>(slot) * KV_RANK);
        }
        const int32_t dend = causal ? (t + 1) : Q;
        for (int32_t j = 0; j < dend; ++j) {
          double dot = 0.0;
          for (int32_t d = 0; d < KV_RANK; ++d) {
            dot += static_cast<double>(bf16_to_f32(q_abs[(t * H + h) * KV_RANK + d])) *
                   bf16_to_f32(draft_kvc[j * KV_RANK + d]);
          }
          for (int32_t d = 0; d < ROPE; ++d) {
            dot += static_cast<double>(bf16_to_f32(q_pe[(t * H + h) * ROPE + d])) *
                   bf16_to_f32(draft_kpe[j * ROPE + d]);
          }
          scores.push_back(dot * scale);
          vals.push_back(draft_kvc.data() + static_cast<size_t>(j) * KV_RANK);
        }

        double mx = sinks[h];
        for (double sc : scores) mx = std::max(mx, sc);
        double denom = std::exp(static_cast<double>(sinks[h]) - mx);
        std::vector<double> acc(KV_RANK, 0.0);
        for (size_t i = 0; i < scores.size(); ++i) {
          const double w = std::exp(scores[i] - mx);
          denom += w;
          for (int32_t d = 0; d < KV_RANK; ++d) acc[d] += w * bf16_to_f32(vals[i][d]);
        }
        for (int32_t d = 0; d < KV_RANK; ++d) {
          ref[(t * H + h) * KV_RANK + d] = acc[d] / denom;
        }
      }
    }
    return ref;
  };

  /* Case A: Dense history + causal draft */
  EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_hkvc.ptr, .k_pe_cache = d_hkpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = Q, .kv_len = HIST_LEN, .capacity = HIST_CAP, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out.ptr}),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<uint16_t> got_a(static_cast<size_t>(Q) * H * KV_RANK);
  d_out.download(got_a);
  const double rel_a = rel_l2_bf16_vs_f64(got_a, run_ref(nullptr, HIST_LEN, true));
  EXPECT_TRUE(rel_a < 3e-3);

  /* Case B: Dense history + bidirectional draft */
  EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_hkvc.ptr, .k_pe_cache = d_hkpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = nullptr, .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = Q, .kv_len = HIST_LEN, .capacity = HIST_CAP, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = false, .out_latent_bf16 = d_out.ptr}),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<uint16_t> got_b(static_cast<size_t>(Q) * H * KV_RANK);
  d_out.download(got_b);
  const double rel_b = rel_l2_bf16_vs_f64(got_b, run_ref(nullptr, HIST_LEN, false));
  EXPECT_TRUE(rel_b < 3e-3);

  /* Case C: Sparse permuted history + causal draft */
  EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_dfly_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_hkvc.ptr, .k_pe_cache = d_hkpe.ptr, .draft_kv_c = d_dkvc.ptr, .draft_k_pe = d_dkpe.ptr, .slots_dev = static_cast<const int32_t*>(d_slots.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = Q, .kv_len = static_cast<int32_t>(sparse_slots.size()), .capacity = HIST_CAP, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = scale, .causal_draft = true, .out_latent_bf16 = d_out.ptr}),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<uint16_t> got_c(static_cast<size_t>(Q) * H * KV_RANK);
  d_out.download(got_c);
  const double rel_c = rel_l2_bf16_vs_f64(got_c, run_ref(&sparse_slots, static_cast<int32_t>(sparse_slots.size()), true));
  EXPECT_TRUE(rel_c < 3e-3);

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: dense+causal=%.3e, dense+bidir=%.3e, sparse+causal=%.3e\n", rel_a, rel_b, rel_c);
}

/* ============================================================================
 * Test 3: End-to-End DFly2Drafter vs Independent FP64 CPU Reference
 * ============================================================================ */
void test_dfly2_drafter_end_to_end() {
  std::printf("[Test 3] Full DFly2Drafter (synthetic 2-layer safetensors, BF16 sink) vs FP64 CPU ref...\n");
  constexpr int32_t NL = 2, MAX_K = 5, D = 64, INTER = 96, HC_INTER = 64, VOCAB = 128;
  constexpr int32_t Q_LORA = 32, KV_RANK = 32, H = 4, NOPE = 16, ROPE = 16, VDIM = 16, MASK_ID = 120;
  constexpr float kEps = 1e-5f, kTheta = 10000000.0f;

  struct TensorRec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> data;
  };
  std::vector<TensorRec> recs;
  uint32_t seed = 3000;
  auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float lo = -0.25f, float hi = 0.25f)
      -> const std::vector<uint16_t>& {
    size_t n = 1;
    for (int64_t s : shape) n *= static_cast<size_t>(s);
    recs.push_back({name, std::move(shape), rand_bf16(n, seed++, lo, hi)});
    return recs.back().data;
  };

  /* Keep copies in named refs for CPU verification. */
  std::map<std::string, std::vector<uint16_t>> wmap;
  auto reg = [&](const std::string& name, std::vector<int64_t> shape, float lo = -0.25f, float hi = 0.25f) {
    const auto& d = add_t(name, std::move(shape), lo, hi);
    wmap[name] = d;
  };

  reg("model.dfly_layers.mtp_fusion.enorm.weight", {D}, 0.6f, 1.4f);
  reg("model.dfly_layers.mtp_fusion.hnorm.weight", {D}, 0.6f, 1.4f);
  reg("model.dfly_layers.mtp_fusion.eh_proj.weight", {D, 2 * D});
  reg("model.dfly_layers.mtp_fusion.gate", {D}, -0.3f, 0.3f);

  reg("model.dfly_layers.hidden_correction.hidden_norm.weight", {D}, 0.6f, 1.4f);
  reg("model.dfly_layers.hidden_correction.embed_norm.weight", {D}, 0.6f, 1.4f);
  reg("model.dfly_layers.hidden_correction.gate_proj.weight", {HC_INTER, 2 * D});
  reg("model.dfly_layers.hidden_correction.up_proj.weight", {HC_INTER, 2 * D});
  reg("model.dfly_layers.hidden_correction.down_proj.weight", {D, HC_INTER});
  reg("model.dfly_layers.final_norm.weight", {D}, 0.6f, 1.4f);

  for (int32_t i = 0; i < NL; ++i) {
    const std::string p = "model.dfly_layers." + std::to_string(i);
    reg(p + ".input_layernorm.weight", {D}, 0.6f, 1.4f);
    reg(p + ".self_attn.q_a_proj.weight", {Q_LORA, D});
    reg(p + ".self_attn.q_a_layernorm.weight", {Q_LORA}, 0.6f, 1.4f);
    reg(p + ".self_attn.q_b_proj.weight", {H * (NOPE + ROPE), Q_LORA});
    reg(p + ".self_attn.kv_a_proj_with_mqa.weight", {KV_RANK + ROPE, D});
    reg(p + ".self_attn.kv_a_layernorm.weight", {KV_RANK}, 0.6f, 1.4f);
    reg(p + ".self_attn.kv_b_proj.weight", {H * (NOPE + VDIM), KV_RANK});
    reg(p + ".self_attn.learnable_sink_param", {H}, -0.5f, 0.5f); /* BF16 like real Hy4-Flash! */
    reg(p + ".self_attn.linear_gate.weight", {H * VDIM, D});
    reg(p + ".self_attn.o_proj.weight", {D, H * VDIM});
    reg(p + ".self_attn.post_proj_norm.weight", {D}, 0.6f, 1.4f);
    reg(p + ".post_attention_layernorm.weight", {D}, 0.6f, 1.4f);
    reg(p + ".mlp.gate_proj.weight", {INTER, D});
    reg(p + ".mlp.up_proj.weight", {INTER, D});
    reg(p + ".mlp.down_proj.weight", {D, INTER});
  }

  /* Write synthetic safetensors file to /tmp */
  namespace fs = std::filesystem;
  const std::string dir = "/tmp/loom_m4a_dfly_synth_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns()));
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
  dcfg.target_kv_layers = {0, 1};
  dcfg.target_index_layers = {0, 1};

  uint64_t vram = 0;
  loom::blocks::DFly2Drafter drafter;
  EXPECT_EQ(drafter.load(loader, dcfg, &vram), LOOM_OK);
  EXPECT_TRUE(drafter.loaded());
  EXPECT_EQ(drafter.max_draft_k(), MAX_K);
  EXPECT_TRUE(vram > 0);

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* Shared target embed_tokens (BF16) + lm_head (F32, with clear distinct logits) + target_hidden */
  auto embed = rand_bf16(static_cast<size_t>(VOCAB) * D, 3500, -0.5f, 0.5f);
  auto lm_head = rand_f32(static_cast<size_t>(VOCAB) * D, 3501, -1.5f, 1.5f);
  auto target_hidden = rand_bf16(D, 3502, -0.5f, 0.5f);
  DevBuf d_embed, d_lm_head, d_th;
  d_embed.upload(embed);
  d_lm_head.upload(lm_head);
  d_th.upload(target_hidden);

  /* Target KV history of length anchor_pos = 10 in two HiSparseKvPools */
  constexpr int32_t ANCHOR_POS = 10;
  constexpr int32_t ANCHOR_TOK = 17;
  std::vector<loom::blocks::HiSparseKvPool> hpools(NL);
  std::vector<std::vector<uint16_t>> hist_kvc(NL), hist_kpe(NL);
  for (int32_t i = 0; i < NL; ++i) {
    EXPECT_TRUE(hpools[i].init(KV_RANK, ROPE, /*hot_cap=*/32, /*thresh=*/24, /*ratio=*/4, /*gbudget=*/5));
    hist_kvc[i] = rand_bf16(static_cast<size_t>(ANCHOR_POS) * KV_RANK, 3600 + i * 2);
    hist_kpe[i] = rand_bf16(static_cast<size_t>(ANCHOR_POS) * ROPE, 3601 + i * 2);
    DevBuf dkvc, dkpe;
    dkvc.upload(hist_kvc[i]);
    dkpe.upload(hist_kpe[i]);
    EXPECT_TRUE(hpools[i].append_kv(stream, 0, ANCHOR_POS, dkvc.ptr, dkpe.ptr));
  }
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  /* Run GPU DFly2Drafter for K = 5 AND K = 3 (verify causal prefix invariance!). */
  std::vector<int32_t> draft_k5(MAX_K, -1), draft_k3(3, -1);
  std::vector<const int32_t*> no_sparse(NL, nullptr);
  EXPECT_EQ(drafter.draft_tokens(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                                 static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, MAX_K, draft_k5.data()),
            LOOM_OK);
  EXPECT_EQ(drafter.draft_tokens(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                                 static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, 3, draft_k3.data()),
            LOOM_OK);

  /* Causal prefix invariance: first 3 tokens of K=3 MUST equal first 3 tokens of K=5! */
  for (int32_t j = 0; j < 3; ++j) {
    EXPECT_EQ(draft_k3[j], draft_k5[j]);
  }
  /* Target HiSparse KV pools MUST be completely untouched (kv_len still == ANCHOR_POS)! */
  for (int32_t i = 0; i < NL; ++i) {
    EXPECT_EQ(hpools[i].kv_len(), ANCHOR_POS);
  }

  /* Independent FP64 CPU reference of full 2-layer DFly2 forward pass */
  const int32_t Q = MAX_K + 1;
  std::vector<int32_t> q_toks(Q, MASK_ID);
  q_toks[0] = ANCHOR_TOK;
  std::vector<int32_t> q_pos(Q);
  for (int32_t t = 0; t < Q; ++t) q_pos[t] = ANCHOR_POS + t;

  std::vector<double> h(static_cast<size_t>(Q) * D);
  for (int32_t t = 0; t < Q; ++t) {
    for (int32_t d = 0; d < D; ++d) h[t * D + d] = bf16_to_f32(embed[q_toks[t] * D + d]);
  }
  /* Slot 0 mtp_fusion */
  {
    std::vector<double> h0(h.begin(), h.begin() + D);
    std::vector<double> th(D);
    for (int32_t d = 0; d < D; ++d) th[d] = bf16_to_f32(target_hidden[d]);
    auto en = cpu_rmsnorm(h0, wmap["model.dfly_layers.mtp_fusion.enorm.weight"], 1, D, kEps);
    auto hn = cpu_rmsnorm(th, wmap["model.dfly_layers.mtp_fusion.hnorm.weight"], 1, D, kEps);
    std::vector<double> cat(2 * D);
    std::copy(en.begin(), en.end(), cat.begin());
    std::copy(hn.begin(), hn.end(), cat.begin() + D);
    auto fused = cpu_linear_bf16w(cat, wmap["model.dfly_layers.mtp_fusion.eh_proj.weight"], 1, D, 2 * D);
    const auto& gw = wmap["model.dfly_layers.mtp_fusion.gate"];
    for (int32_t d = 0; d < D; ++d) h[d] += static_cast<double>(bf16_to_f32(gw[d])) * fused[d];
  }

  const double attn_scale = 1.0 / std::sqrt(static_cast<double>(NOPE + ROPE));
  for (int32_t i = 0; i < NL; ++i) {
    const std::string p = "model.dfly_layers." + std::to_string(i);
    auto normed = cpu_rmsnorm(h, wmap[p + ".input_layernorm.weight"], Q, D, kEps);
    auto q_a = cpu_linear_bf16w(normed, wmap[p + ".self_attn.q_a_proj.weight"], Q, Q_LORA, D);
    auto q_c = cpu_rmsnorm(q_a, wmap[p + ".self_attn.q_a_layernorm.weight"], Q, Q_LORA, kEps);
    auto q = cpu_linear_bf16w(q_c, wmap[p + ".self_attn.q_b_proj.weight"], Q, H * (NOPE + ROPE), Q_LORA);
    auto kv_a = cpu_linear_bf16w(normed, wmap[p + ".self_attn.kv_a_proj_with_mqa.weight"], Q, KV_RANK + ROPE, D);

    std::vector<double> dkvc_raw(static_cast<size_t>(Q) * KV_RANK), dkpe(static_cast<size_t>(Q) * ROPE);
    for (int32_t t = 0; t < Q; ++t) {
      for (int32_t d = 0; d < KV_RANK; ++d) dkvc_raw[t * KV_RANK + d] = kv_a[t * (KV_RANK + ROPE) + d];
      for (int32_t d = 0; d < ROPE; ++d) dkpe[t * ROPE + d] = kv_a[t * (KV_RANK + ROPE) + KV_RANK + d];
    }
    auto dkvc = cpu_rmsnorm(dkvc_raw, wmap[p + ".self_attn.kv_a_layernorm.weight"], Q, KV_RANK, kEps);
    cpu_rope_interleaved(q, q_pos, Q, H, NOPE + ROPE, NOPE, ROPE, kTheta);
    cpu_rope_interleaved(dkpe, q_pos, Q, 1, ROPE, 0, ROPE, kTheta);

    const auto& kvb = wmap[p + ".self_attn.kv_b_proj.weight"];
    const auto& sink_bf16 = wmap[p + ".self_attn.learnable_sink_param"];
    std::vector<double> q_abs(static_cast<size_t>(Q) * H * KV_RANK, 0.0);
    for (int32_t t = 0; t < Q; ++t) {
      for (int32_t hh = 0; hh < H; ++hh) {
        const size_t w_base = static_cast<size_t>(hh) * (NOPE + VDIM) * KV_RANK;
        for (int32_t r = 0; r < KV_RANK; ++r) {
          double acc = 0.0;
          for (int32_t d = 0; d < NOPE; ++d) {
            acc += q[(t * H + hh) * (NOPE + ROPE) + d] * bf16_to_f32(kvb[w_base + d * KV_RANK + r]);
          }
          q_abs[(t * H + hh) * KV_RANK + r] = acc;
        }
      }
    }

    std::vector<double> out_lat(static_cast<size_t>(Q) * H * KV_RANK, 0.0);
    for (int32_t t = 0; t < Q; ++t) {
      for (int32_t hh = 0; hh < H; ++hh) {
        std::vector<double> scs;
        std::vector<std::vector<double>> vs;
        for (int32_t j = 0; j < ANCHOR_POS; ++j) {
          double dot = 0.0;
          std::vector<double> vj(KV_RANK);
          for (int32_t d = 0; d < KV_RANK; ++d) {
            vj[d] = bf16_to_f32(hist_kvc[i][j * KV_RANK + d]);
            dot += q_abs[(t * H + hh) * KV_RANK + d] * vj[d];
          }
          for (int32_t d = 0; d < ROPE; ++d) {
            dot += q[(t * H + hh) * (NOPE + ROPE) + NOPE + d] * bf16_to_f32(hist_kpe[i][j * ROPE + d]);
          }
          scs.push_back(dot * attn_scale);
          vs.push_back(std::move(vj));
        }
        for (int32_t j = 0; j <= t; ++j) {
          double dot = 0.0;
          std::vector<double> vj(KV_RANK);
          for (int32_t d = 0; d < KV_RANK; ++d) {
            vj[d] = dkvc[j * KV_RANK + d];
            dot += q_abs[(t * H + hh) * KV_RANK + d] * vj[d];
          }
          for (int32_t d = 0; d < ROPE; ++d) {
            dot += q[(t * H + hh) * (NOPE + ROPE) + NOPE + d] * dkpe[j * ROPE + d];
          }
          scs.push_back(dot * attn_scale);
          vs.push_back(std::move(vj));
        }
        const double sk = bf16_to_f32(sink_bf16[hh]);
        double mx = sk;
        for (double s : scs) mx = std::max(mx, s);
        double denom = std::exp(sk - mx);
        for (size_t idx = 0; idx < scs.size(); ++idx) {
          const double w = std::exp(scs[idx] - mx);
          denom += w;
          for (int32_t d = 0; d < KV_RANK; ++d) out_lat[(t * H + hh) * KV_RANK + d] += w * vs[idx][d];
        }
        for (int32_t d = 0; d < KV_RANK; ++d) out_lat[(t * H + hh) * KV_RANK + d] /= denom;
      }
    }

    std::vector<double> attn_out(static_cast<size_t>(Q) * H * VDIM, 0.0);
    for (int32_t t = 0; t < Q; ++t) {
      for (int32_t hh = 0; hh < H; ++hh) {
        const size_t w_base = (static_cast<size_t>(hh) * (NOPE + VDIM) + NOPE) * KV_RANK;
        for (int32_t v = 0; v < VDIM; ++v) {
          double acc = 0.0;
          for (int32_t r = 0; r < KV_RANK; ++r) {
            acc += out_lat[(t * H + hh) * KV_RANK + r] * bf16_to_f32(kvb[w_base + v * KV_RANK + r]);
          }
          attn_out[(t * H + hh) * VDIM + v] = acc;
        }
      }
    }

    auto gate = cpu_linear_bf16w(normed, wmap[p + ".self_attn.linear_gate.weight"], Q, H * VDIM, D);
    for (size_t idx = 0; idx < attn_out.size(); ++idx) {
      attn_out[idx] *= 1.0 / (1.0 + std::exp(-gate[idx]));
    }
    auto o_out = cpu_linear_bf16w(attn_out, wmap[p + ".self_attn.o_proj.weight"], Q, D, H * VDIM);
    o_out = cpu_rmsnorm(o_out, wmap[p + ".self_attn.post_proj_norm.weight"], Q, D, kEps);
    for (size_t idx = 0; idx < h.size(); ++idx) h[idx] += o_out[idx];

    auto mlp_in = cpu_rmsnorm(h, wmap[p + ".post_attention_layernorm.weight"], Q, D, kEps);
    auto mg = cpu_linear_bf16w(mlp_in, wmap[p + ".mlp.gate_proj.weight"], Q, INTER, D);
    auto mu = cpu_linear_bf16w(mlp_in, wmap[p + ".mlp.up_proj.weight"], Q, INTER, D);
    std::vector<double> mm(mg.size());
    for (size_t idx = 0; idx < mg.size(); ++idx) mm[idx] = (mg[idx] / (1.0 + std::exp(-mg[idx]))) * mu[idx];
    auto md = cpu_linear_bf16w(mm, wmap[p + ".mlp.down_proj.weight"], Q, D, INTER);
    for (size_t idx = 0; idx < h.size(); ++idx) h[idx] += md[idx];
  }

  auto h_final = cpu_rmsnorm(h, wmap["model.dfly_layers.final_norm.weight"], Q, D, kEps);
  std::vector<int32_t> ref_draft(MAX_K, -1);
  int32_t prev = ANCHOR_TOK;
  for (int32_t step = 0; step < MAX_K; ++step) {
    std::vector<double> hs(h_final.begin() + (step + 1) * D, h_final.begin() + (step + 2) * D);
    std::vector<double> pe(D);
    for (int32_t d = 0; d < D; ++d) pe[d] = bf16_to_f32(embed[prev * D + d]);
    auto hn = cpu_rmsnorm(hs, wmap["model.dfly_layers.hidden_correction.hidden_norm.weight"], 1, D, kEps);
    auto en = cpu_rmsnorm(pe, wmap["model.dfly_layers.hidden_correction.embed_norm.weight"], 1, D, kEps);
    std::vector<double> cat(2 * D);
    std::copy(hn.begin(), hn.end(), cat.begin());
    std::copy(en.begin(), en.end(), cat.begin() + D);
    auto gv = cpu_linear_bf16w(cat, wmap["model.dfly_layers.hidden_correction.gate_proj.weight"], 1, HC_INTER, 2 * D);
    auto uv = cpu_linear_bf16w(cat, wmap["model.dfly_layers.hidden_correction.up_proj.weight"], 1, HC_INTER, 2 * D);
    std::vector<double> mv(HC_INTER);
    for (int32_t d = 0; d < HC_INTER; ++d) mv[d] = (gv[d] / (1.0 + std::exp(-gv[d]))) * uv[d];
    auto delta = cpu_linear_bf16w(mv, wmap["model.dfly_layers.hidden_correction.down_proj.weight"], 1, D, HC_INTER);
    std::vector<double> corr(D);
    for (int32_t d = 0; d < D; ++d) corr[d] = hs[d] + delta[d];

    int32_t best_id = 0;
    double best_v = -1e30;
    for (int32_t v = 0; v < VOCAB; ++v) {
      double dot = 0.0;
      for (int32_t d = 0; d < D; ++d) dot += corr[d] * lm_head[v * D + d];
      if (dot > best_v) {
        best_v = dot;
        best_id = v;
      }
    }
    ref_draft[step] = best_id;
    prev = best_id;
  }

  for (int32_t step = 0; step < MAX_K; ++step) {
    EXPECT_EQ(draft_k5[step], ref_draft[step]);
  }

  /* M12 Batched-M Tree Drafter check (capture + CUDA Graph replay + exact main-spine match!) */
  loom::blocks::DFly2TreeCandidates tc1{}, tc2{};
  EXPECT_EQ(drafter.draft_tree(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                               static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, MAX_K, tc1),
            LOOM_OK);
  EXPECT_EQ(drafter.draft_tree(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                               static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, MAX_K, tc2),
            LOOM_OK);
  EXPECT_EQ(tc1.num_cands, loom::blocks::DFly2TreeCandidates::kMaxCands);
  EXPECT_EQ(tc2.num_cands, loom::blocks::DFly2TreeCandidates::kMaxCands);
  static constexpr int32_t kSpineIdx[5] = {0, 3, 9, 15, 19};
  for (int32_t step = 0; step < MAX_K; ++step) {
    EXPECT_EQ(tc1.token_ids[kSpineIdx[step]], draft_k5[step]);
  }
  for (int32_t c = 0; c < tc1.num_cands; ++c) {
    EXPECT_TRUE(tc1.token_ids[c] >= 0 && tc1.token_ids[c] < VOCAB);
    EXPECT_TRUE(tc1.probs[c] > 0.0f && tc1.probs[c] <= 1.0001f);
    EXPECT_EQ(tc1.token_ids[c], tc2.token_ids[c]);
    EXPECT_EQ(std::memcmp(&tc1.probs[c], &tc2.probs[c], sizeof(float)), 0);
  }
  /* Sibling ordering & distinctness under every parent */
  EXPECT_TRUE(tc1.probs[0] >= tc1.probs[1] && tc1.probs[1] >= tc1.probs[2]);
  EXPECT_TRUE(tc1.token_ids[0] != tc1.token_ids[1] && tc1.token_ids[1] != tc1.token_ids[2] &&
              tc1.token_ids[0] != tc1.token_ids[2]);
  for (int32_t pair_start : {3, 5, 7, 9, 11, 13, 15, 17, 19}) {
    EXPECT_TRUE(tc1.probs[pair_start] >= tc1.probs[pair_start + 1]);
    EXPECT_TRUE(tc1.token_ids[pair_start] != tc1.token_ids[pair_start + 1]);
  }

  /* M17 Regression Guard: init_nvfp4_lm_head_from_bf16() MUST preserve CUDA Graph capture & replay! */
  auto lm_bf16 = rand_bf16(static_cast<size_t>(VOCAB) * D, 3509, -1.5f, 1.5f);
  DevBuf d_lm_bf16;
  d_lm_bf16.upload(lm_bf16);
  EXPECT_TRUE(drafter.init_nvfp4_lm_head_from_bf16(d_lm_bf16.ptr));
  loom::blocks::DFly2TreeCandidates tc_nv1{}, tc_nv2{};
  EXPECT_EQ(drafter.draft_tree(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                               static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, MAX_K, tc_nv1,
                               d_lm_bf16.ptr),
            LOOM_OK);
  EXPECT_TRUE(drafter.last_used_cuda_graph());
  EXPECT_EQ(drafter.draft_tree(stream, ANCHOR_POS, ANCHOR_TOK, d_th.ptr, d_embed.ptr,
                               static_cast<const float*>(d_lm_head.ptr), hpools, no_sparse, MAX_K, tc_nv2,
                               d_lm_bf16.ptr),
            LOOM_OK);
  EXPECT_TRUE(drafter.last_used_cuda_graph());
  for (int32_t c = 0; c < tc_nv1.num_cands; ++c) {
    EXPECT_EQ(tc_nv1.token_ids[c], tc_nv2.token_ids[c]);
    EXPECT_EQ(std::memcmp(&tc_nv1.probs[c], &tc_nv2.probs[c], sizeof(float)), 0);
  }

  drafter.reset();
  EXPECT_EQ(vram, 0ULL);
  loom_cuda_stream_destroy(stream);
  fs::remove_all(dir);
  std::printf("  OK: 5/5 draft tokens + 21-cand tree spine match FP64 CPU ref (%d,%d,%d,%d,%d) + graph replay bit-exact + 0 VRAM leak\n",
              draft_k5[0], draft_k5[1], draft_k5[2], draft_k5[3], draft_k5[4]);
}

/* ============================================================================
 * Test 4: HiSparseKvPool Transactional Rollback Invariance (KV LRU + Indexer Tail/Groups)
 * ============================================================================ */
void test_hisparse_transactional_rollback() {
  std::printf("[Test 4] HiSparseKvPool transactional rollback (sparse LRU + indexer ring/groups invariance)...\n");
  constexpr int32_t KV_RANK = 64, ROPE = 16, HOT_CAP = 24, THRESH = 16, RATIO = 4, GBUDGET = 3;
  constexpr int32_t TOPK = (GBUDGET + 1) * RATIO; /* 16 */
  constexpr int32_t IDX_HEADS = 4, ATTN_HEADS = 4;
  constexpr float kEps = 1e-5f, kTheta = 10000000.0f;
  const float attn_scale = 1.0f / std::sqrt(64.0f);

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* Shared synthetic indexer weights */
  auto w_val = rand_f32(128 * 128, 4001, -0.1f, 0.1f);
  auto w_gate = rand_f32(128 * 128, 4002, -0.1f, 0.1f);
  auto w_ape = rand_f32(RATIO * 128, 4003, -0.1f, 0.1f);
  auto w_knorm = rand_bf16(128, 4004, 0.5f, 1.5f);
  DevBuf d_wval, d_wgate, d_wape, d_wknorm;
  d_wval.upload(w_val);
  d_wgate.upload(w_gate);
  d_wape.upload(w_ape);
  d_wknorm.upload(w_knorm);

  loom::blocks::CompressedIndexerWeightsView iv{};
  iv.key_val_proj = static_cast<const float*>(d_wval.ptr);
  iv.key_gate_proj = static_cast<const float*>(d_wgate.ptr);
  iv.intra_group_ape = static_cast<const float*>(d_wape.ptr);
  iv.key_norm = d_wknorm.ptr;
  iv.num_heads = IDX_HEADS;
  iv.head_dim = 128;
  iv.ratio = RATIO;

  loom::blocks::HiSparseKvPool ref_pool, spec_pool;
  EXPECT_TRUE(ref_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, RATIO, GBUDGET));
  EXPECT_TRUE(spec_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, RATIO, GBUDGET));

  /* Real timeline of 28 tokens (positions 0..27) + bogus rejected draft tokens for 22..25 */
  auto real_kvc = rand_bf16(28 * KV_RANK, 4100);
  auto real_kpe = rand_bf16(28 * ROPE, 4101);
  auto real_tkeys = rand_bf16(28 * 128, 4102);

  auto bogus_kvc = rand_bf16(6 * KV_RANK, 4200, 1.5f, 2.5f);
  auto bogus_kpe = rand_bf16(6 * ROPE, 4201, 1.5f, 2.5f);
  auto bogus_tkeys = rand_bf16(6 * 128, 4202, 1.5f, 2.5f);
  /* First 2 tokens of verify batch (pos 20, 21) match real; last 4 (pos 22..25) are bogus rejected drafts! */
  std::copy(real_kvc.begin() + 20 * KV_RANK, real_kvc.begin() + 22 * KV_RANK, bogus_kvc.begin());
  std::copy(real_kpe.begin() + 20 * ROPE, real_kpe.begin() + 22 * ROPE, bogus_kpe.begin());
  std::copy(real_tkeys.begin() + 20 * 128, real_tkeys.begin() + 22 * 128, bogus_tkeys.begin());

  DevBuf d_rkvc, d_rkpe, d_rtkeys, d_bkvc, d_bkpe, d_btkeys;
  DevBuf d_raw_grp(32 * 128 * 2), d_grp_pos(16 * 4);
  d_rkvc.upload(real_kvc);
  d_rkpe.upload(real_kpe);
  d_rtkeys.upload(real_tkeys);
  d_bkvc.upload(bogus_kvc);
  d_bkpe.upload(bogus_kpe);
  d_btkeys.upload(bogus_tkeys);

  /* Phase 1: Both pools receive identical prefix 0..19 (past threshold=16 -> sparse mode!). */
  EXPECT_TRUE(ref_pool.append_kv(stream, 0, 20, d_rkvc.ptr, d_rkpe.ptr));
  EXPECT_TRUE(spec_pool.append_kv(stream, 0, 20, d_rkvc.ptr, d_rkpe.ptr));
  EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 0, 20, d_rtkeys.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
  EXPECT_TRUE(spec_pool.update_indexer_groups(stream, 0, 20, d_rtkeys.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));

  /* Phase 2: Speculative verify batch T=6 at pos 20..25 on spec_pool, including sparse LRU resolution! */
  EXPECT_TRUE(spec_pool.append_kv(stream, 20, 6, d_bkvc.ptr, d_bkpe.ptr));
  EXPECT_TRUE(spec_pool.update_indexer_groups(stream, 20, 6, d_btkeys.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
  EXPECT_EQ(spec_pool.kv_len(), 26);
  EXPECT_EQ(spec_pool.num_complete_groups(), 6);
  EXPECT_EQ(spec_pool.tail_len(), 2);

  /* Deliberately pull rejected positions 22, 23, 24, 25 into GPU Hot KV LRU cache! */
  std::vector<int32_t> force_pollute(TOPK, -1);
  for (int32_t i = 0; i < 16; ++i) force_pollute[i] = 10 + i; /* positions 10..25! */
  DevBuf d_pollute;
  d_pollute.upload(force_pollute);
  const int32_t* dummy_slots = nullptr;
  EXPECT_TRUE(spec_pool.resolve_slots_only(stream, static_cast<const int32_t*>(d_pollute.ptr), &dummy_slots));

  /* Phase 3: Roll back spec_pool to commit_len = 22 (accepting 20, 21; rejecting 22, 23, 24, 25)! */
  EXPECT_TRUE(spec_pool.rollback_to(stream, 22));
  EXPECT_EQ(spec_pool.kv_len(), 22);
  EXPECT_EQ(spec_pool.num_complete_groups(), 5);
  EXPECT_EQ(spec_pool.tail_len(), 2);

  /* Advance ref_pool cleanly by 2 real tokens (20, 21). */
  EXPECT_TRUE(ref_pool.append_kv(stream, 20, 2,
                                 static_cast<const uint8_t*>(d_rkvc.ptr) + 20 * KV_RANK * 2,
                                 static_cast<const uint8_t*>(d_rkpe.ptr) + 20 * ROPE * 2));
  EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 20, 2,
                                             static_cast<const uint8_t*>(d_rtkeys.ptr) + 20 * 128 * 2,
                                             iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));

  /* Phase 4: Now append REAL tokens 22..27 to BOTH pools (crossing groups 5->6->7!). */
  EXPECT_TRUE(ref_pool.append_kv(stream, 22, 6,
                                 static_cast<const uint8_t*>(d_rkvc.ptr) + 22 * KV_RANK * 2,
                                 static_cast<const uint8_t*>(d_rkpe.ptr) + 22 * ROPE * 2));
  EXPECT_TRUE(spec_pool.append_kv(stream, 22, 6,
                                  static_cast<const uint8_t*>(d_rkvc.ptr) + 22 * KV_RANK * 2,
                                  static_cast<const uint8_t*>(d_rkpe.ptr) + 22 * ROPE * 2));
  EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 22, 6,
                                             static_cast<const uint8_t*>(d_rtkeys.ptr) + 22 * 128 * 2,
                                             iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
  EXPECT_TRUE(spec_pool.update_indexer_groups(stream, 22, 6,
                                              static_cast<const uint8_t*>(d_rtkeys.ptr) + 22 * 128 * 2,
                                              iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  /* Verify compressed indexer group_keys[0..6] are 100% BIT-IDENTICAL between ref_pool and spec_pool! */
  EXPECT_EQ(spec_pool.num_complete_groups(), 7);
  EXPECT_EQ(ref_pool.num_complete_groups(), 7);
  std::vector<uint16_t> ref_gk(7 * 128), spec_gk(7 * 128);
  EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, ref_gk.data(), ref_pool.group_keys_dev(), ref_gk.size() * 2), 0);
  EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, spec_gk.data(), spec_pool.group_keys_dev(), spec_gk.size() * 2), 0);
  EXPECT_EQ(loom_cuda_device_sync(), 0);
  EXPECT_EQ(std::memcmp(ref_gk.data(), spec_gk.data(), ref_gk.size() * 2), 0);

  /* Verify sparse MLA attention querying positions 12..27 (including rolled-back 22..25!) is BIT-IDENTICAL!
   * If rollback failed to invalidate LRU slots for 22..25, spec_pool would return stale bogus KV! */
  std::vector<int32_t> q_topk(TOPK);
  for (int32_t i = 0; i < TOPK; ++i) q_topk[i] = 12 + i; /* 12..27 */
  auto qa = rand_bf16(ATTN_HEADS * KV_RANK, 4300);
  auto qp = rand_bf16(ATTN_HEADS * ROPE, 4301);
  auto sk = rand_f32(ATTN_HEADS, 4302, -0.5f, 0.5f);
  DevBuf d_qtk, d_qa, d_qp, d_sk, d_out_ref(ATTN_HEADS * KV_RANK * 2), d_out_spec(ATTN_HEADS * KV_RANK * 2);
  d_qtk.upload(q_topk);
  d_qa.upload(qa);
  d_qp.upload(qp);
  d_sk.upload(sk);

  EXPECT_TRUE(ref_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, ATTN_HEADS * ROPE,
                                                 static_cast<const int32_t*>(d_qtk.ptr),
                                                 static_cast<const float*>(d_sk.ptr),
                                                 1, ATTN_HEADS, attn_scale, d_out_ref.ptr));
  EXPECT_TRUE(spec_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, ATTN_HEADS * ROPE,
                                                  static_cast<const int32_t*>(d_qtk.ptr),
                                                  static_cast<const float*>(d_sk.ptr),
                                                  1, ATTN_HEADS, attn_scale, d_out_spec.ptr));
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  std::vector<uint16_t> out_ref(ATTN_HEADS * KV_RANK), out_spec(ATTN_HEADS * KV_RANK);
  d_out_ref.download(out_ref);
  d_out_spec.download(out_spec);
  EXPECT_EQ(std::memcmp(out_ref.data(), out_spec.data(), out_ref.size() * 2), 0);

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: group_keys[0..6] AND sparse MLA output 100%% bit-exact after rollback across R=4 boundary!\n");
}

/* ============================================================================
 * Test 5: Greedy Verify Rules + C API Dummy-Weights Speculative Equivalence
 * ============================================================================ */
void test_greedy_verify_and_c_api() {
  std::printf("[Test 5] Greedy speculative verification rules & C API draft_k=0 vs draft_k=5 equivalence...\n");

  auto greedy_verify = [](const std::vector<int32_t>& draft, const std::vector<int32_t>& target) {
    std::vector<int32_t> out;
    bool all_match = true;
    for (size_t j = 0; j < draft.size(); ++j) {
      out.push_back(target[j]);
      if (target[j] != draft[j]) {
        all_match = false;
        break;
      }
    }
    if (all_match) out.push_back(target[draft.size()]);
    return out;
  };

  /* 0 draft match -> accepted = 1 (correction token only) */
  {
    auto r = greedy_verify({10, 20, 30, 40, 50}, {99, 20, 30, 40, 50, 60});
    EXPECT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0], 99);
  }
  /* 3 draft match -> accepted = 4 (3 matched + 1 correction) */
  {
    auto r = greedy_verify({10, 20, 30, 40, 50}, {10, 20, 30, 88, 50, 60});
    EXPECT_EQ(r.size(), 4u);
    EXPECT_EQ(r[0], 10);
    EXPECT_EQ(r[1], 20);
    EXPECT_EQ(r[2], 30);
    EXPECT_EQ(r[3], 88);
  }
  /* All 5 draft match -> accepted = 6 (5 matched + 1 bonus token) */
  {
    auto r = greedy_verify({10, 20, 30, 40, 50}, {10, 20, 30, 40, 50, 77});
    EXPECT_EQ(r.size(), 6u);
    EXPECT_EQ(r[5], 77);
  }

  /* C API dummy-weights check: caps.max_draft_k == 5 and draft_k=5 == draft_k=0 */
  LoomEngineConfig cfg{};
  cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
  cfg.set_flags = LOOM_CFG_HAS_MAX_LAYERS | LOOM_CFG_HAS_CPU_CORES;
  cfg.dummy_weights = true;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 2;
  LoomEngineHandle eng = nullptr;
  LoomModelCapabilities caps{};
  EXPECT_EQ(loom_engine_init(&cfg, &eng, &caps), LOOM_OK);
  EXPECT_EQ(caps.drafter_kind, LOOM_DRAFTER_DFLY2);
  EXPECT_EQ(caps.max_draft_k, 5u);

  auto gen_dummy = [&](uint64_t sid, uint32_t dk, uint32_t total) {
    uint32_t matched = 0;
    EXPECT_EQ(loom_seq_create(eng, sid, nullptr, 0, &matched), LOOM_OK);
    const int32_t ptoks[3] = {1, 2, 3};
    LoomSamplingParams sp{};
    sp.top_p = 1.0f;
    sp.top_k = 1;
    sp.repetition_penalty = 1.0f;
    std::vector<int32_t> buf(caps.max_draft_k + 1, 0);
    uint32_t acc = 0;
    LoomStepOutput so{};
    so.num_seqs = 1; so.accepted_counts = &acc; so.accepted_tokens = buf.data();
    LoomUnifiedSeqDesc pseq{};
    pseq.seq_id = sid; pseq.token_offset = 0; pseq.num_tokens = 3; pseq.pos_offset = 0;
    pseq.draft_k = 0; pseq.is_prefill_chunk = true; pseq.emit_next_token = true; pseq.sampling = sp;
    LoomUnifiedBatchDesc pb{1, &pseq, 3, ptoks};
    EXPECT_EQ(loom_step_unified(eng, &pb, &so), LOOM_OK);
    EXPECT_EQ(acc, 1u);

    std::vector<int32_t> out = {buf[0]};
    int32_t cur = buf[0];
    uint32_t cur_pos = 3u;
    while (out.size() < total) {
      LoomUnifiedSeqDesc dseq{};
      dseq.seq_id = sid; dseq.token_offset = 0; dseq.num_tokens = 1; dseq.pos_offset = cur_pos;
      dseq.draft_k = dk; dseq.is_prefill_chunk = false; dseq.emit_next_token = true; dseq.sampling = sp;
      LoomUnifiedBatchDesc db{1, &dseq, 1, &cur};
      acc = 0;
      EXPECT_EQ(loom_step_unified(eng, &db, &so), LOOM_OK);
      for (uint32_t j = 0; j < acc && out.size() < total; ++j) out.push_back(buf[j]);
      cur_pos += acc;
      cur = buf[acc - 1];
    }
    EXPECT_EQ(loom_seq_release(eng, sid, false), LOOM_OK);
    return out;
  };

  auto seq0 = gen_dummy(1, 0, 20);
  auto seq5 = gen_dummy(2, 5, 20);
  EXPECT_EQ(seq0.size(), seq5.size());
  for (size_t i = 0; i < seq0.size(); ++i) EXPECT_EQ(seq0[i], seq5[i]);

  loom_engine_shutdown(eng);
  std::printf("  OK: all greedy verify edge cases & C API draft_k=0 vs draft_k=5 passed!\n");
}

/* ============================================================================
 * Test 6: M12 Tree Speculative Verification Primitives
 *   6a. loom_cuda_topk_prob_f32 (M=3, topk=2/3, tie-break & max-shift stability)
 *   6b. loom_cuda_mla_absorbed_attn_mxfp8_tree (512/64 FP8-TC + 64/32 generic + SWA ring wrap)
 *   6c. HiSparseKvPool::compact_tree_rows(..., indexer_deferred=true) across R=4 boundary (BF16 + MXFP8)
 * ============================================================================ */
void test_m12_tree_speculative_primitives() {
  std::printf("[Test 6] M12 tree-spec primitives (topk_prob_f32, MXFP8 tree attn + ring wrap, HiSparse tree compact)...\n");

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* --- 6a. loom_cuda_topk_prob_f32 --- */
  {
    constexpr int32_t M = 3, V = 1003;
    auto logits = rand_f32(static_cast<size_t>(M) * V, 6001, -3.0f, 3.0f);
    /* Inject large shift on row 0 and exact tie on row 1 (index 42 must beat index 77!). */
    for (int32_t j = 0; j < V; ++j) logits[static_cast<size_t>(j)] += 500.0f;
    logits[static_cast<size_t>(1) * V + 42] = 6.5f;
    logits[static_cast<size_t>(1) * V + 77] = 6.5f;
    logits[static_cast<size_t>(1) * V + 19] = 6.25f;

    DevBuf d_logits, d_ids(static_cast<size_t>(M) * 4 * sizeof(int32_t)), d_probs(static_cast<size_t>(M) * 4 * sizeof(float));
    d_logits.upload(logits);

    for (int32_t topk : {2, 3}) {
      EXPECT_EQ(loom_dev_get_ext_hy4()->topk_prob_f32(stream, static_cast<const float*>(d_logits.ptr), M, V, topk, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_probs.ptr)),
                0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      std::vector<int32_t> got_ids(static_cast<size_t>(M) * topk);
      std::vector<float> got_probs(static_cast<size_t>(M) * topk);
      EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, got_ids.data(), d_ids.ptr, got_ids.size() * sizeof(int32_t)), 0);
      EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, got_probs.data(), d_probs.ptr, got_probs.size() * sizeof(float)), 0);
      EXPECT_EQ(loom_cuda_device_sync(), 0);

      for (int32_t r = 0; r < M; ++r) {
        std::vector<std::pair<double, int32_t>> items(V);
        double mx = -1e300;
        for (int32_t j = 0; j < V; ++j) {
          const double v = static_cast<double>(logits[static_cast<size_t>(r) * V + j]);
          items[static_cast<size_t>(j)] = {v, j};
          mx = std::max(mx, v);
        }
        double denom = 0.0;
        for (int32_t j = 0; j < V; ++j) denom += std::exp(items[static_cast<size_t>(j)].first - mx);
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return a.second < b.second;
        });
        for (int32_t k = 0; k < topk; ++k) {
          EXPECT_EQ(got_ids[static_cast<size_t>(r) * topk + k], items[static_cast<size_t>(k)].second);
          const double ref_p = std::exp(items[static_cast<size_t>(k)].first - mx) / denom;
          EXPECT_TRUE(std::abs(static_cast<double>(got_probs[static_cast<size_t>(r) * topk + k]) - ref_p) < 2e-5);
        }
      }
      /* Verify exact tie-break on row 1: 42 before 77 */
      EXPECT_EQ(got_ids[static_cast<size_t>(1) * topk + 0], 42);
      EXPECT_EQ(got_ids[static_cast<size_t>(1) * topk + 1], 77);
    }
  }

  /* --- 6b. OCP MXFP8 Tree-Masked Absorbed MLA Attention (512/64 FP8-TC + 64/32 Generic + SWA Ring Wrap) --- */
  {
    /* 7-node non-linear branching tree: root=0, children 1&2 of 0, children 3&4 of 1, child 5 of 2, child 6 of 3. */
    constexpr int32_t T_TREE = 7;
    const int32_t parents[T_TREE] = {-1, 0, 0, 1, 1, 2, 3};
    const int32_t depths[T_TREE]  = { 0, 1, 1, 2, 2, 2, 3};
    uint64_t tree_mask = 0ULL;
    for (int32_t q = 0; q < T_TREE; ++q) {
      int32_t a = q;
      while (a >= 0) {
        tree_mask |= (1ULL << (q * 8 + a));
        a = parents[a];
      }
    }

    auto verify_tree_attn_case = [&](int32_t KV_RANK, int32_t ROPE, int32_t H,
                                     int32_t hist_len, int32_t ring_cap, int32_t swa_win,
                                     uint32_t seed) {
      const float scale = 1.0f / std::sqrt(static_cast<float>(KV_RANK + ROPE));
      const float kEps = 1e-5f, kTheta = 10000.0f;
      const size_t row_bytes = loom_mxfp8_kv_row_bytes(KV_RANK, ROPE);
      const int32_t total_kv = hist_len + T_TREE;
      const int32_t alloc_rows = (ring_cap > 0) ? ring_cap : total_kv;

      auto kv_norm_w = rand_bf16(KV_RANK, seed + 1, 0.7f, 1.3f);
      auto hist_kva = rand_bf16(static_cast<size_t>(hist_len) * (KV_RANK + ROPE), seed + 2);
      auto tree_kva = rand_bf16(static_cast<size_t>(T_TREE) * (KV_RANK + ROPE), seed + 3);
      auto q_abs = rand_bf16(static_cast<size_t>(T_TREE) * H * KV_RANK, seed + 4);
      auto q_pe = rand_bf16(static_cast<size_t>(T_TREE) * H * ROPE, seed + 5);
      auto sinks = rand_f32(H, seed + 6, -0.5f, 0.5f);

      std::vector<int32_t> hist_pos(hist_len), tree_pos(T_TREE);
      for (int32_t i = 0; i < hist_len; ++i) hist_pos[static_cast<size_t>(i)] = i;
      for (int32_t t = 0; t < T_TREE; ++t) tree_pos[static_cast<size_t>(t)] = hist_len + depths[t];

      DevBuf d_knw, d_hkva, d_tkva, d_qa, d_qp, d_sinks, d_hpos, d_tpos;
      DevBuf d_pos0_zero, d_pos0_hist, d_kvlen, d_mask, d_mask_zero;
      DevBuf d_cache(static_cast<size_t>(alloc_rows) * row_bytes);
      DevBuf d_out_tree(static_cast<size_t>(T_TREE) * H * KV_RANK * 2);
      DevBuf d_out_lin1(static_cast<size_t>(T_TREE) * H * KV_RANK * 2);
      DevBuf d_out_lin2(static_cast<size_t>(T_TREE) * H * KV_RANK * 2);

      d_knw.upload(kv_norm_w);
      d_hkva.upload(hist_kva);
      d_tkva.upload(tree_kva);
      d_qa.upload(q_abs);
      d_qp.upload(q_pe);
      d_sinks.upload(sinks);
      d_hpos.upload(hist_pos);
      d_tpos.upload(tree_pos);
      d_pos0_zero.upload(std::vector<int32_t>{0});
      d_pos0_hist.upload(std::vector<int32_t>{hist_len});
      d_kvlen.upload(std::vector<int32_t>{total_kv});
      d_mask.upload(std::vector<uint64_t>{tree_mask});
      d_mask_zero.upload(std::vector<uint64_t>{0ULL});

      auto write_hist_mxfp8 = [&](void* dst_cache) {
        const int32_t step = (ring_cap > 0) ? std::max(1, ring_cap / 2) : hist_len;
        for (int32_t off = 0; off < hist_len; off += step) {
          const int32_t chunk = std::min(step, hist_len - off);
          DevBuf d_p0;
          d_p0.upload(std::vector<int32_t>{off});
          const void* src_kva = static_cast<const uint8_t*>(d_hkva.ptr) +
                                static_cast<size_t>(off) * (KV_RANK + ROPE) * 2;
          const int32_t* src_pos = static_cast<const int32_t*>(d_hpos.ptr) + off;
          EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, src_kva, d_knw.ptr, src_pos, static_cast<const int32_t*>(d_p0.ptr), chunk, KV_RANK, ROPE, ring_cap, kEps, kTheta, dst_cache),
                    0);
          EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
        }
      };

      /* Populate history + tree KV cache (unified OCP MXFP8 for both SWA ring & linear DSA) */
      write_hist_mxfp8(d_cache.ptr);
      EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_tkva.ptr, d_knw.ptr, static_cast<const int32_t*>(d_tpos.ptr), static_cast<const int32_t*>(d_pos0_hist.ptr), T_TREE, KV_RANK, ROPE, ring_cap, kEps, kTheta, d_cache.ptr),
                0);
      EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_cache.ptr, .q_positions_dev = static_cast<const int32_t*>(d_tpos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = T_TREE, .kv_len = 0, .capacity = ring_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_win, .attn_scale = scale, .out_latent_bf16 = d_out_lin1.ptr}),
                0);
      EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_tree, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_cache.ptr, .q_positions_dev = static_cast<const int32_t*>(d_tpos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .tree_mask_dev = static_cast<const uint64_t*>(d_mask_zero.ptr), .num_q_tokens = T_TREE, .kv_len = 0, .capacity = ring_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_win, .attn_scale = scale, .out_latent_bf16 = d_out_lin2.ptr}),
                0);
      EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_tree, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_qa.ptr, .q_pe_bf16 = d_qp.ptr, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_cache.ptr, .q_positions_dev = static_cast<const int32_t*>(d_tpos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .tree_mask_dev = static_cast<const uint64_t*>(d_mask.ptr), .num_q_tokens = T_TREE, .kv_len = 0, .capacity = ring_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_win, .attn_scale = scale, .out_latent_bf16 = d_out_tree.ptr}),
                0);
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

      std::vector<uint16_t> out_lin1(static_cast<size_t>(T_TREE) * H * KV_RANK);
      std::vector<uint16_t> out_lin2(static_cast<size_t>(T_TREE) * H * KV_RANK);
      std::vector<uint16_t> out_tree(static_cast<size_t>(T_TREE) * H * KV_RANK);
      d_out_lin1.download(out_lin1);
      d_out_lin2.download(out_lin2);
      d_out_tree.download(out_tree);
      EXPECT_EQ(std::memcmp(out_lin1.data(), out_lin2.data(), out_lin1.size() * 2), 0);

      /* Compare EVERY tree node q against single-path linear devlen on [hist, path(0..q)]! */
      DevBuf d_ref_cache(static_cast<size_t>(alloc_rows) * row_bytes);
      DevBuf d_ref_out(static_cast<size_t>(H) * KV_RANK * 2);
      for (int32_t q = 0; q < T_TREE; ++q) {
        std::vector<int32_t> path;
        for (int32_t a = q; a >= 0; a = parents[a]) path.push_back(a);
        std::reverse(path.begin(), path.end());
        const int32_t plen = static_cast<int32_t>(path.size());
        std::vector<uint16_t> pkva(static_cast<size_t>(plen) * (KV_RANK + ROPE));
        std::vector<int32_t> ppos(static_cast<size_t>(plen));
        for (int32_t i = 0; i < plen; ++i) {
          const int32_t node = path[static_cast<size_t>(i)];
          std::copy(tree_kva.begin() + static_cast<size_t>(node) * (KV_RANK + ROPE),
                    tree_kva.begin() + static_cast<size_t>(node + 1) * (KV_RANK + ROPE),
                    pkva.begin() + static_cast<size_t>(i) * (KV_RANK + ROPE));
          ppos[static_cast<size_t>(i)] = hist_len + i;
        }
        DevBuf d_pkva, d_ppos, d_qpos, d_ref_kvlen;
        d_pkva.upload(pkva);
        d_ppos.upload(ppos);
        d_qpos.upload(std::vector<int32_t>{hist_len + plen - 1});
        d_ref_kvlen.upload(std::vector<int32_t>{hist_len + plen});

        const void* qa_q = static_cast<const uint8_t*>(d_qa.ptr) + static_cast<size_t>(q) * H * KV_RANK * 2;
        const void* qp_q = static_cast<const uint8_t*>(d_qp.ptr) + static_cast<size_t>(q) * H * ROPE * 2;
        write_hist_mxfp8(d_ref_cache.ptr);
        EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_pkva.ptr, d_knw.ptr, static_cast<const int32_t*>(d_ppos.ptr), static_cast<const int32_t*>(d_pos0_hist.ptr), plen, KV_RANK, ROPE, ring_cap, kEps, kTheta, d_ref_cache.ptr),
                  0);
        EXPECT_EQ(loom::runtime::call_desc(loom_dev_get_ext_hy4()->mla_absorbed_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = qa_q, .q_pe_bf16 = qp_q, .q_pe_head_stride = ROPE, .q_pe_token_stride = H * ROPE, .kv_c_cache = d_ref_cache.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .kv_len_dev = static_cast<const int32_t*>(d_ref_kvlen.ptr), .sinks_f32 = static_cast<const float*>(d_sinks.ptr), .num_q_tokens = 1, .kv_len = 0, .capacity = ring_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .sliding_window = swa_win, .attn_scale = scale, .out_latent_bf16 = d_ref_out.ptr}),
                  0);
        EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
        std::vector<uint16_t> ref_q(static_cast<size_t>(H) * KV_RANK);
        d_ref_out.download(ref_q);
        std::vector<uint16_t> got_q(out_tree.begin() + static_cast<size_t>(q) * H * KV_RANK,
                                    out_tree.begin() + static_cast<size_t>(q + 1) * H * KV_RANK);
        /* Contiguous ancestor packing inside tree kernel guarantees 0-ULP bit-exact parity with linear devlen! */
        EXPECT_EQ(std::memcmp(got_q.data(), ref_q.data(), got_q.size() * 2), 0);
      }
    };

    /* SM120 FP8-TC specialized 512/64 path: MXFP8 linear DSA dense, MXFP8 SWA ring wrap (570+7 > ring=544!) */
    verify_tree_attn_case(512, 64, 16, /*hist=*/20,  /*ring=*/0,   /*swa=*/0,   6100);
    verify_tree_attn_case(512, 64, 16, /*hist=*/570, /*ring=*/544, /*swa=*/512, 6200);
    /* Generic fallback 64/32 path (ROPE >= 32 multiple of 32 for MXFP8): MXFP8 ring wrap + linear dense */
    verify_tree_attn_case(64,  32, 4,  /*hist=*/50,  /*ring=*/48,  /*swa=*/32,  6400);
    verify_tree_attn_case(64,  32, 4,  /*hist=*/20,  /*ring=*/0,   /*swa=*/0,   6500);
  }

  /* --- 6c. HiSparseKvPool::compact_tree_rows(..., indexer_deferred=true) across R=4 boundary (BF16 + MXFP8) --- */
  {
    constexpr int32_t KV_RANK = 64, ROPE = 32, HOT_CAP = 32, THRESH = 14, RATIO = 4, GBUDGET = 3;
    constexpr int32_t TOPK = (GBUDGET + 1) * RATIO;
    constexpr int32_t IDX_HEADS = 4, ATTN_HEADS = 4;
    constexpr float kEps = 1e-5f, kTheta = 10000000.0f;
    const float attn_scale = 1.0f / std::sqrt(64.0f);

    auto w_val = rand_f32(128 * 128, 6601, -0.1f, 0.1f);
    auto w_gate = rand_f32(128 * 128, 6602, -0.1f, 0.1f);
    auto w_ape = rand_f32(RATIO * 128, 6603, -0.1f, 0.1f);
    auto w_knorm = rand_bf16(128, 6604, 0.5f, 1.5f);
    DevBuf d_wval, d_wgate, d_wape, d_wknorm;
    d_wval.upload(w_val); d_wgate.upload(w_gate); d_wape.upload(w_ape); d_wknorm.upload(w_knorm);

    loom::blocks::CompressedIndexerWeightsView iv{};
    iv.key_val_proj = static_cast<const float*>(d_wval.ptr);
    iv.key_gate_proj = static_cast<const float*>(d_wgate.ptr);
    iv.intra_group_ape = static_cast<const float*>(d_wape.ptr);
    iv.key_norm = d_wknorm.ptr;
    iv.num_heads = IDX_HEADS;
    iv.head_dim = 128;
    iv.ratio = RATIO;

    for (bool use_mxfp8 : {false, true}) {
      loom::blocks::HiSparseKvPool ref_pool, tree_pool;
      EXPECT_TRUE(ref_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, RATIO, GBUDGET, nullptr, nullptr, use_mxfp8));
      EXPECT_TRUE(tree_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, RATIO, GBUDGET, nullptr, nullptr, use_mxfp8));

      /* 6 base + 7 tree (accepting non-linear path [0, 2, 5] -> 3 tokens) + 6 tail = 15 final tokens! */
      const size_t row_b = use_mxfp8 ? loom_mxfp8_kv_row_bytes(KV_RANK, ROPE) : 0ULL;
      auto base_kvc = rand_bf16(6 * KV_RANK, 6700);
      auto base_kpe = rand_bf16(6 * ROPE, 6701);
      auto tree_kvc = rand_bf16(7 * KV_RANK, 6702);
      auto tree_kpe = rand_bf16(7 * ROPE, 6703);
      auto tail_kvc = rand_bf16(6 * KV_RANK, 6704);
      auto tail_kpe = rand_bf16(6 * ROPE, 6705);
      auto base_tk = rand_bf16(6 * 128, 6706);
      auto tree_tk = rand_bf16(7 * 128, 6707);
      auto tail_tk = rand_bf16(6 * 128, 6708);

      std::vector<uint8_t> base_mx8(6 * row_b), tree_mx8(7 * row_b), tail_mx8(6 * row_b);
      if (use_mxfp8) {
        std::mt19937 rng(6710);
        for (auto& b : base_mx8) b = static_cast<uint8_t>(rng() & 0x77u);
        for (auto& b : tree_mx8) b = static_cast<uint8_t>(rng() & 0x77u);
        for (auto& b : tail_mx8) b = static_cast<uint8_t>(rng() & 0x77u);
      }

      const int32_t acc_path[3] = {0, 2, 5};
      std::vector<uint16_t> acc_kvc(3 * KV_RANK), acc_kpe(3 * ROPE), acc_tk(3 * 128);
      std::vector<uint8_t> acc_mx8(3 * row_b);
      for (int32_t m = 0; m < 3; ++m) {
        const int32_t si = acc_path[m];
        std::copy(tree_kvc.begin() + si * KV_RANK, tree_kvc.begin() + (si + 1) * KV_RANK, acc_kvc.begin() + m * KV_RANK);
        std::copy(tree_kpe.begin() + si * ROPE, tree_kpe.begin() + (si + 1) * ROPE, acc_kpe.begin() + m * ROPE);
        std::copy(tree_tk.begin() + si * 128, tree_tk.begin() + (si + 1) * 128, acc_tk.begin() + m * 128);
        if (use_mxfp8) {
          std::copy(tree_mx8.begin() + si * row_b, tree_mx8.begin() + (si + 1) * row_b, acc_mx8.begin() + m * row_b);
        }
      }

      DevBuf d_bkvc, d_bkpe, d_tkvc, d_tkpe, d_akvc, d_akpe, d_lkvc, d_lkpe;
      DevBuf d_bmx8, d_tmx8, d_amx8, d_lmx8, d_btk, d_atk, d_ltk;
      DevBuf d_raw_grp(32 * 128 * 2), d_grp_pos(16 * 4);
      d_btk.upload(base_tk); d_atk.upload(acc_tk); d_ltk.upload(tail_tk);
      if (use_mxfp8) {
        d_bmx8.upload(base_mx8); d_tmx8.upload(tree_mx8); d_amx8.upload(acc_mx8); d_lmx8.upload(tail_mx8);
        EXPECT_TRUE(ref_pool.append_kv_mxfp8(stream, 0, 6, d_bmx8.ptr));
        EXPECT_TRUE(tree_pool.append_kv_mxfp8(stream, 0, 6, d_bmx8.ptr));
      } else {
        d_bkvc.upload(base_kvc); d_bkpe.upload(base_kpe); d_tkvc.upload(tree_kvc); d_tkpe.upload(tree_kpe);
        d_akvc.upload(acc_kvc); d_akpe.upload(acc_kpe); d_lkvc.upload(tail_kvc); d_lkpe.upload(tail_kpe);
        EXPECT_TRUE(ref_pool.append_kv(stream, 0, 6, d_bkvc.ptr, d_bkpe.ptr));
        EXPECT_TRUE(tree_pool.append_kv(stream, 0, 6, d_bkvc.ptr, d_bkpe.ptr));
      }
      EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 0, 6, d_btk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
      EXPECT_TRUE(tree_pool.update_indexer_groups(stream, 0, 6, d_btk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));

      /* Tree verify writes 7 rows at pos 6..12 WITHOUT updating indexer, then compacts [0, 2, 5] + deferred indexer! */
      if (use_mxfp8) {
        EXPECT_TRUE(tree_pool.append_kv_mxfp8(stream, 6, 7, d_tmx8.ptr));
        EXPECT_TRUE(ref_pool.append_kv_mxfp8(stream, 6, 3, d_amx8.ptr));
      } else {
        EXPECT_TRUE(tree_pool.append_kv(stream, 6, 7, d_tkvc.ptr, d_tkpe.ptr));
        EXPECT_TRUE(ref_pool.append_kv(stream, 6, 3, d_akvc.ptr, d_akpe.ptr));
      }
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      EXPECT_TRUE(tree_pool.compact_tree_rows(stream, 6, acc_path, 3, 7, /*indexer_deferred=*/true));
      EXPECT_EQ(tree_pool.kv_len(), 9);
      EXPECT_EQ(tree_pool.num_complete_groups(), 1);
      EXPECT_EQ(tree_pool.tail_len(), 2);

      EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 6, 3, d_atk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
      EXPECT_TRUE(tree_pool.update_indexer_groups(stream, 6, 3, d_atk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
      EXPECT_EQ(tree_pool.num_complete_groups(), 2);
      EXPECT_EQ(tree_pool.tail_len(), 1);

      /* Append 6 more normal tokens (9..14, crossing threshold=12 into sparse mode!) */
      if (use_mxfp8) {
        EXPECT_TRUE(ref_pool.append_kv_mxfp8(stream, 9, 6, d_lmx8.ptr));
        EXPECT_TRUE(tree_pool.append_kv_mxfp8(stream, 9, 6, d_lmx8.ptr));
      } else {
        EXPECT_TRUE(ref_pool.append_kv(stream, 9, 6, d_lkvc.ptr, d_lkpe.ptr));
        EXPECT_TRUE(tree_pool.append_kv(stream, 9, 6, d_lkvc.ptr, d_lkpe.ptr));
      }
      EXPECT_TRUE(ref_pool.update_indexer_groups(stream, 9, 6, d_ltk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
      EXPECT_TRUE(tree_pool.update_indexer_groups(stream, 9, 6, d_ltk.ptr, iv, kEps, kTheta, d_raw_grp.ptr, d_grp_pos.ptr));
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

      EXPECT_EQ(ref_pool.kv_len(), 15);
      EXPECT_EQ(tree_pool.kv_len(), 15);
      EXPECT_EQ(ref_pool.num_complete_groups(), 3);
      EXPECT_EQ(tree_pool.num_complete_groups(), 3);
      EXPECT_EQ(tree_pool.tail_len(), 3);

      /* Verify group_keys[0..2] AND sparse MLA attention over all 15 positions are 100% BIT-EXACT! */
      if (use_mxfp8) {
        std::vector<uint8_t> r_fp4(3 * 64), t_fp4(3 * 64), r_sc(3 * 4), t_sc(3 * 4);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, r_fp4.data(), ref_pool.group_keys_fp4_dev(), r_fp4.size()), 0);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, t_fp4.data(), tree_pool.group_keys_fp4_dev(), t_fp4.size()), 0);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, r_sc.data(), ref_pool.group_keys_ue8m0_dev(), r_sc.size()), 0);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, t_sc.data(), tree_pool.group_keys_ue8m0_dev(), t_sc.size()), 0);
        EXPECT_EQ(loom_cuda_device_sync(), 0);
        EXPECT_EQ(std::memcmp(r_fp4.data(), t_fp4.data(), r_fp4.size()), 0);
        EXPECT_EQ(std::memcmp(r_sc.data(), t_sc.data(), r_sc.size()), 0);
      } else {
        std::vector<uint16_t> r_gk(3 * 128), t_gk(3 * 128);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, r_gk.data(), ref_pool.group_keys_dev(), r_gk.size() * 2), 0);
        EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, t_gk.data(), tree_pool.group_keys_dev(), t_gk.size() * 2), 0);
        EXPECT_EQ(loom_cuda_device_sync(), 0);
        EXPECT_EQ(std::memcmp(r_gk.data(), t_gk.data(), r_gk.size() * 2), 0);
      }

      std::vector<int32_t> q_topk(TOPK, -1);
      for (int32_t i = 0; i < 15 && i < TOPK; ++i) q_topk[static_cast<size_t>(i)] = i;
      auto qa = rand_bf16(ATTN_HEADS * KV_RANK, 6800);
      auto qp = rand_bf16(ATTN_HEADS * ROPE, 6801);
      auto sk = rand_f32(ATTN_HEADS, 6802, -0.5f, 0.5f);
      DevBuf d_qtk, d_qa, d_qp, d_sk, d_or(ATTN_HEADS * KV_RANK * 2), d_ot(ATTN_HEADS * KV_RANK * 2);
      d_qtk.upload(q_topk); d_qa.upload(qa); d_qp.upload(qp); d_sk.upload(sk);

      EXPECT_TRUE(ref_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, ATTN_HEADS * ROPE,
                                                     static_cast<const int32_t*>(d_qtk.ptr),
                                                     static_cast<const float*>(d_sk.ptr),
                                                     1, ATTN_HEADS, attn_scale, d_or.ptr));
      EXPECT_TRUE(tree_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, ATTN_HEADS * ROPE,
                                                      static_cast<const int32_t*>(d_qtk.ptr),
                                                      static_cast<const float*>(d_sk.ptr),
                                                      1, ATTN_HEADS, attn_scale, d_ot.ptr));
      EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
      std::vector<uint16_t> out_r(ATTN_HEADS * KV_RANK), out_t(ATTN_HEADS * KV_RANK);
      d_or.download(out_r); d_ot.download(out_t);
      EXPECT_EQ(std::memcmp(out_r.data(), out_t.data(), out_r.size() * 2), 0);
    }
  }

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: topk_prob_f32, unified MXFP8 tree attn (FP8-TC 512/64 + generic + ring wrap), and HiSparse tree compaction 100%% bit-exact!\n");
}

/* ============================================================================
 * Test 7: M13 WDDM Stream Query, HiSparse Prefetch + GPU Zero-Sync Fast-Path (0-ULP),
 *         and GpuExpertCache Hybrid Lookahead Prefetch (Cold L1 + Transient Fallback)
 * ============================================================================ */
void test_m13_prefetch_and_hisparse_fastpath() {
  std::printf("[Test 7] M13 stream_query, HiSparse KV prefetch + GPU Fast-Path (0-ULP) & MoE hybrid lookahead...\n");
  void* stream = nullptr;
  void* copy_stream = nullptr;
  void* ev = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);
  EXPECT_EQ(loom_cuda_stream_create(&copy_stream), 0);
  EXPECT_EQ(loom_cuda_event_create(&ev), 0);

  /* 7a. loom_cuda_stream_query must return >= 0 (0=idle, 1=busy) on valid non-blocking streams. */
  const int32_t qrc = loom_cuda_stream_query(copy_stream);
  EXPECT_TRUE(qrc == 0 || qrc == 1);

  /* 7b. HiSparse MXFP8 Prefill Warm-Seed + 1LA Async KV Prefetch + GPU Zero-Sync Fast-Path (0-ULP exact!)
   * Use HIST=56 > HOT_CAP=48 so LRU eviction, warm-seeding, and 1LA prefetch are truly exercised! */
  {
    constexpr int32_t KV_RANK = 64, ROPE = 32, HOT_CAP = 48, THRESH = 16, R = 4, GBUDGET = 3, TOPK = 16, HEADS = 4;
    constexpr int32_t HIST = 56;
    const float eps = 1e-5f, theta = 10000.0f, scale = 1.0f / std::sqrt(static_cast<float>(KV_RANK + ROPE));
    const size_t row_b = loom_mxfp8_kv_row_bytes(KV_RANK, ROPE);

    loom::blocks::HiSparseKvPool ref_pool, fast_pool;
    EXPECT_TRUE(ref_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, R, GBUDGET, nullptr, nullptr, /*lowbit_mxfp8=*/true));
    EXPECT_TRUE(fast_pool.init(KV_RANK, ROPE, HOT_CAP, THRESH, R, GBUDGET, nullptr, nullptr, /*lowbit_mxfp8=*/true));

    auto knw = rand_bf16(KV_RANK, 7100, 0.7f, 1.3f);
    auto kva_hist = rand_bf16(static_cast<size_t>(HIST) * (KV_RANK + ROPE), 7101);
    auto kva_new = rand_bf16(static_cast<size_t>(2) * (KV_RANK + ROPE), 7102);
    std::vector<int32_t> pos_hist(HIST), pos_new{HIST, HIST + 1};
    for (int32_t i = 0; i < HIST; ++i) pos_hist[static_cast<size_t>(i)] = i;

    DevBuf d_knw, d_kvah, d_kvan, d_ph, d_pn, d_mxh(static_cast<size_t>(HIST) * row_b), d_mxn(2 * row_b);
    d_knw.upload(knw); d_kvah.upload(kva_hist); d_kvan.upload(kva_new); d_ph.upload(pos_hist); d_pn.upload(pos_new);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_kvah.ptr, d_knw.ptr, static_cast<const int32_t*>(d_ph.ptr), nullptr, HIST, KV_RANK, ROPE, /*ring_cap=*/0, eps, theta, d_mxh.ptr), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->kv_norm_rope_write_mxfp8_devpos(stream, d_kvan.ptr, d_knw.ptr, static_cast<const int32_t*>(d_pn.ptr), nullptr, 2, KV_RANK, ROPE, /*ring_cap=*/0, eps, theta, d_mxn.ptr), 0);
    EXPECT_TRUE(ref_pool.append_kv_mxfp8(stream, 0, HIST, d_mxh.ptr));
    EXPECT_TRUE(fast_pool.append_kv_mxfp8(stream, 0, HIST, d_mxh.ptr));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    /* Warm-seed fast_pool with a prefill top-k row, then prefetch predicted rows on copy_stream! */
    std::vector<int32_t> seed_topk(TOPK, -1);
    for (int32_t i = 0; i < TOPK; ++i) seed_topk[static_cast<size_t>(i)] = (i * 2) % HIST;
    DevBuf d_seed_topk;
    d_seed_topk.upload(seed_topk);
    EXPECT_TRUE(fast_pool.warm_seed_from_topk_dev(stream, static_cast<const int32_t*>(d_seed_topk.ptr)));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    /* Next step queries 2 tokens whose top-k includes both warm-seeded, prefetched odd rows, and the 2 newly appended rows! */
    std::vector<int32_t> pred_topk(2 * TOPK, -1);
    for (int32_t i = 0; i < TOPK - 2; ++i) {
      pred_topk[static_cast<size_t>(i)] = (i * 2 + 1) % HIST;
      pred_topk[static_cast<size_t>(TOPK + i)] = (i * 2) % HIST;
    }
    const uint32_t pref_n = fast_pool.prefetch_topk_logical_async(copy_stream, ev, pred_topk.data(), 2);
    EXPECT_TRUE(pref_n > 0);
    EXPECT_EQ(loom_cuda_stream_wait_event(stream, ev), 0);

    /* Append the 2 new tokens -> fast_pool directly inserts them on GPU so map_slots_gpu sees 0 misses! */
    EXPECT_TRUE(ref_pool.append_kv_mxfp8(stream, HIST, 2, d_mxn.ptr));
    EXPECT_TRUE(fast_pool.append_kv_mxfp8(stream, HIST, 2, d_mxn.ptr));

    std::vector<int32_t> q_topk = pred_topk;
    q_topk[TOPK - 2] = HIST; q_topk[TOPK - 1] = HIST + 1;
    q_topk[2 * TOPK - 2] = HIST; q_topk[2 * TOPK - 1] = HIST + 1;
    DevBuf d_qtk, d_qa, d_qp, d_sk, d_or(2 * HEADS * KV_RANK * 2), d_of(2 * HEADS * KV_RANK * 2);
    d_qtk.upload(q_topk);
    d_qa.upload(rand_bf16(2 * HEADS * KV_RANK, 7103));
    d_qp.upload(rand_bf16(2 * HEADS * ROPE, 7104));
    d_sk.upload(rand_f32(HEADS, 7105, -0.5f, 0.5f));

    EXPECT_TRUE(ref_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, HEADS * ROPE,
                                                   static_cast<const int32_t*>(d_qtk.ptr),
                                                   static_cast<const float*>(d_sk.ptr),
                                                   2, HEADS, scale, d_or.ptr, nullptr, nullptr,
                                                   /*allow_gpu_fastpath=*/false));
    EXPECT_TRUE(fast_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, ROPE, HEADS * ROPE,
                                                    static_cast<const int32_t*>(d_qtk.ptr),
                                                    static_cast<const float*>(d_sk.ptr),
                                                    2, HEADS, scale, d_of.ptr, nullptr, nullptr,
                                                    /*allow_gpu_fastpath=*/true));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    EXPECT_EQ(fast_pool.fastpath_hits(), 1ULL);
    EXPECT_EQ(fast_pool.fastpath_fallbacks(), 0ULL);

    std::vector<uint16_t> out_ref(2 * HEADS * KV_RANK), out_fast(2 * HEADS * KV_RANK);
    d_or.download(out_ref); d_of.download(out_fast);
    EXPECT_EQ(std::memcmp(out_ref.data(), out_fast.data(), out_ref.size() * 2), 0);
  }

  /* 7c. GpuExpertCache hybrid lookahead prefetch: cold L1 persistent promote + hot L1 transient fallback + mid-step safety! */
  {
    constexpr uint32_t LAYERS = 2, EXPERTS = 8;
    constexpr int32_t H_DIM = 128, I_DIM = 128;
    loom::blocks::GpuExpertCache cache;
    EXPECT_TRUE(cache.init(LAYERS, EXPERTS, H_DIM, I_DIM, LAYERS * EXPERTS, nullptr, /*explicit_slots=*/2));
    EXPECT_TRUE(cache.ensure_lookahead_scratch(2u, /*min_free_vram_bytes=*/0ULL));

    const uint64_t sb = cache.slot_bytes();
    std::vector<uint8_t> fake_slab(static_cast<size_t>(LAYERS * EXPERTS) * sb, 0x3Cu);
    auto make_ps = [&](uint32_t lid, uint32_t eid) {
      loom::blocks::PackedExpertSlot ps{};
      const uint64_t base = static_cast<uint64_t>(lid * EXPERTS + eid) * sb;
      ps.slab_offset = base;
      ps.total_bytes = sb;
      const uint64_t gw = static_cast<uint64_t>(I_DIM) * (H_DIM / 2);
      const uint64_t gsf = static_cast<uint64_t>(I_DIM) * (H_DIM / 16);
      auto au = [](uint64_t v) { return (v + 255ULL) & ~255ULL; };
      uint64_t cur = 0;
      auto fill_proj = [&](loom::blocks::PackedProjView& pv, int32_t out_f, int32_t in_f) {
        pv.weight_offset = base + cur;
        pv.weight_bytes = gw;
        cur = au(cur + gw);
        pv.scale_offset = base + cur;
        pv.scale_bytes = gsf;
        cur = au(cur + gsf);
        pv.weight_scale_2 = 1.0f;
        pv.input_scale = 1.0f;
        pv.out_features = out_f;
        pv.in_features = in_f;
        pv.present = true;
      };
      fill_proj(ps.gate_proj, I_DIM, H_DIM);
      fill_proj(ps.up_proj, I_DIM, H_DIM);
      fill_proj(ps.down_proj, H_DIM, I_DIM);
      return ps;
    };
    loom::blocks::GpuExpertCache::ExpertResolverFn res = [&](uint32_t lid, uint32_t eid,
                                                             const uint8_t*& base,
                                                             loom::blocks::PackedExpertSlot& out) -> bool {
      base = fake_slab.data();
      out = make_ps(lid, eid);
      return true;
    };

    /* Step 1: fill the 2 L1 slots via lookahead on empty cache */
    cache.begin_step(/*prepare_lookahead_victims=*/true);
    int32_t c1[2] = {0, 1};
    std::vector<std::pair<int32_t, loom::blocks::GpuExpertView>> trans;
    bool used_tr = false;
    EXPECT_EQ(cache.prefetch_layer_lookahead_async(0, c1, 2, res, copy_stream, ev, 0, 2.5f, trans, &used_tr), 2u);
    EXPECT_EQ(loom_cuda_stream_wait_event(stream, ev), 0);
    EXPECT_TRUE(cache.flush_lookahead_swizzles(stream));
    EXPECT_TRUE(!used_tr && trans.empty());
    EXPECT_TRUE(cache.is_resident(0, 0) && cache.is_resident(0, 1));

    /* Touch (0,0) and (0,1) heavily in Step 2 so BOTH become hot (score >= 5.0) */
    cache.begin_step(/*prepare_lookahead_victims=*/true);
    loom::blocks::GpuExpertView vw{};
    for (int r = 0; r < 5; ++r) {
      EXPECT_TRUE(cache.lookup_and_touch(0, 0, &vw));
      EXPECT_TRUE(cache.lookup_and_touch(0, 1, &vw));
    }

    /* Step 3 (immediately after Step 2): both L1 slots are hot -> lookahead MUST route to transient scratch (0 L1 eviction!) */
    cache.begin_step(/*prepare_lookahead_victims=*/true);
    int32_t c2[2] = {2, 3};
    EXPECT_EQ(cache.prefetch_layer_lookahead_async(1, c2, 2, res, copy_stream, ev, 1, 2.5f, trans, &used_tr), 2u);
    EXPECT_EQ(loom_cuda_stream_wait_event(stream, ev), 0);
    EXPECT_TRUE(cache.flush_lookahead_swizzles(stream));
    EXPECT_TRUE(used_tr && trans.size() == 2u);
    EXPECT_TRUE(cache.is_resident(0, 0) && cache.is_resident(0, 1)); /* Hot L1 slots untouched! */
    EXPECT_TRUE(!cache.is_resident(1, 2) && !cache.is_resident(1, 3));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  }

  loom_cuda_event_destroy(ev);
  loom_cuda_stream_destroy(copy_stream);
  loom_cuda_stream_destroy(stream);
  std::printf("  OK: stream_query, HiSparse GPU Zero-Sync Fast-Path (0-ULP memcmp==0) & MoE hybrid lookahead verified!\n");
}

}  // namespace

int main() {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_dfly2_speculative: No CUDA GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_dfly2_speculative: No CUDA GPU available; skipping DFly2 GPU tests.\n");
    return 0;
  }
  test_dfly2_fusion_and_hidden_correction();
  test_dfly2_two_segment_mla_attention();
  test_dfly2_drafter_end_to_end();
  test_hisparse_transactional_rollback();
  test_greedy_verify_and_c_api();
  test_m12_tree_speculative_primitives();
  test_m13_prefetch_and_hisparse_fastpath();

  if (g_failures > 0) {
    std::fprintf(stderr, "\n[FAIL] test_dfly2_speculative: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("\n[PASS] test_dfly2_speculative: all 7 M4a+M12+M13 speculative, tree & prefetch tests passed!\n");
  return 0;
}
