#include "loom_cpu_ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint8_t ref_encode_fp8_e4m3_rn(float val) {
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

inline float ref_decode_fp8_e4m3(uint8_t b) {
  if (b == 0x7F || b == 0xFF) return 0.0f;
  const uint32_t sgn = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                             : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return sgn ? -mag : mag;
}

inline float ref_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

void ref_quant_per_token(const uint16_t* x_bf16, int32_t m_tokens, int32_t k_dim,
                         std::vector<float>& out_x, std::vector<float>& out_sc) {
  out_x.resize(static_cast<size_t>(m_tokens) * k_dim);
  out_sc.resize(static_cast<size_t>(m_tokens));
  for (int32_t m = 0; m < m_tokens; ++m) {
    const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * k_dim;
    float amax = 0.0f;
    for (int32_t k = 0; k < k_dim; ++k) {
      amax = std::fmax(amax, std::fabs(bf16_to_f32(xr[k])));
    }
    const bool nz = (amax > 1e-30f);
    out_sc[m] = nz ? (amax / 448.0f) : 1.0f;
    const float inv_s = nz ? (448.0f / amax) : 0.0f;
    for (int32_t k = 0; k < k_dim; ++k) {
      const float sc = std::fmax(-448.0f, std::fmin(448.0f, bf16_to_f32(xr[k]) * inv_s));
      out_x[static_cast<size_t>(m) * k_dim + k] = ref_decode_fp8_e4m3(ref_encode_fp8_e4m3_rn(sc));
    }
  }
}

void ref_int4_matvec(const uint32_t* w_packed, const uint16_t* s_bf16,
                     const float* x, const float* x_sc,
                     int32_t m_tokens, int32_t n_dim, int32_t k_dim,
                     std::vector<float>& out) {
  out.resize(static_cast<size_t>(m_tokens) * n_dim);
  const int32_t k_words = k_dim / 8;
  const int32_t k_groups = k_dim / 128;
  for (int32_t m = 0; m < m_tokens; ++m) {
    const float xs = x_sc ? x_sc[m] : 1.0f;
    const float* xr = x + static_cast<size_t>(m) * k_dim;
    for (int32_t n = 0; n < n_dim; ++n) {
      const uint32_t* wr = w_packed + static_cast<size_t>(n) * k_words;
      const uint16_t* sr = s_bf16 + static_cast<size_t>(n) * k_groups;
      double acc = 0.0;
      for (int32_t g = 0; g < k_groups; ++g) {
        const double ws = static_cast<double>(bf16_to_f32(sr[g]));
        double gsum = 0.0;
        for (int32_t w = 0; w < 16; ++w) {
          const uint32_t word = wr[g * 16 + w];
          for (int j = 0; j < 8; ++j) {
            const double wv = static_cast<double>(static_cast<int32_t>((word >> (4 * j)) & 0xFu) - 8);
            gsum += static_cast<double>(xr[g * 128 + w * 8 + j]) * wv;
          }
        }
        acc += gsum * ws;
      }
      out[static_cast<size_t>(m) * n_dim + n] = static_cast<float>(acc * static_cast<double>(xs));
    }
  }
}

struct SyntheticExpert {
  std::vector<uint32_t> gate_w, up_w, down_w;
  std::vector<uint16_t> gate_s, up_s, down_s;
};

SyntheticExpert make_expert(int32_t hidden_dim, int32_t inter_dim, uint32_t seed) {
  auto next_u32 = [&seed]() -> uint32_t {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  auto fill_w = [&](std::vector<uint32_t>& dst, int32_t n, int32_t k) {
    dst.resize(static_cast<size_t>(n) * (k / 8));
    for (auto& v : dst) v = next_u32();
  };
  auto fill_s = [&](std::vector<uint16_t>& dst, int32_t n, int32_t k) {
    dst.resize(static_cast<size_t>(n) * (k / 128));
    for (auto& v : dst) {
      const float f = 0.005f + 0.03f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
      v = f32_to_bf16_rn(f);
    }
  };
  SyntheticExpert e;
  fill_w(e.gate_w, inter_dim, hidden_dim);
  fill_s(e.gate_s, inter_dim, hidden_dim);
  fill_w(e.up_w, inter_dim, hidden_dim);
  fill_s(e.up_s, inter_dim, hidden_dim);
  fill_w(e.down_w, hidden_dim, inter_dim);
  fill_s(e.down_s, hidden_dim, inter_dim);
  return e;
}

bool run_case(LoomCpuPoolHandle pool, int32_t m_tokens, int32_t hidden_dim, int32_t inter_dim,
              bool emulate_w4a8, bool with_reduce) {
  const uint32_t num_experts = 3;
  std::vector<SyntheticExpert> experts;
  for (uint32_t i = 0; i < num_experts; ++i) {
    experts.push_back(make_expert(hidden_dim, inter_dim, 12345u + i * 7919u));
  }

  uint32_t seed = 987654321u + static_cast<uint32_t>(m_tokens * 31 + (emulate_w4a8 ? 7 : 0));
  auto next_f = [&seed]() -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>(seed & 0xFFFFu) / 32767.5f - 1.0f) * 2.5f;
  };

  std::vector<uint16_t> x_bf16(static_cast<size_t>(m_tokens) * hidden_dim);
  for (auto& v : x_bf16) v = f32_to_bf16_rn(next_f());

  std::vector<float> rw(static_cast<size_t>(num_experts) * m_tokens);
  for (size_t i = 0; i < rw.size(); ++i) rw[i] = 0.25f + 0.1f * static_cast<float>(i % 7);

  std::vector<float> flat_outs(static_cast<size_t>(num_experts) * m_tokens * hidden_dim, 0.0f);
  std::vector<LoomCpuInt4RoutedExpertTask> tasks(num_experts);
  std::vector<int32_t> assign_toks;
  std::vector<float> assign_weights;
  for (uint32_t e = 0; e < num_experts; ++e) {
    tasks[e].gate_w = experts[e].gate_w.data();
    tasks[e].gate_s = experts[e].gate_s.data();
    tasks[e].up_w = experts[e].up_w.data();
    tasks[e].up_s = experts[e].up_s.data();
    tasks[e].down_w = experts[e].down_w.data();
    tasks[e].down_s = experts[e].down_s.data();
    tasks[e].x_bf16 = x_bf16.data();
    tasks[e].routing_weights = with_reduce ? nullptr : (rw.data() + static_cast<size_t>(e) * m_tokens);
    tasks[e].out_fp32 = flat_outs.data() + static_cast<size_t>(e) * m_tokens * hidden_dim;
    tasks[e].m_tokens = m_tokens;
    tasks[e].hidden_dim = hidden_dim;
    tasks[e].inter_dim = inter_dim;
    tasks[e].swiglu_limit = 10.0f;
    tasks[e].accumulate_out = false;
    tasks[e].emulate_w4a8 = emulate_w4a8;
    for (int32_t m = 0; m < m_tokens; ++m) {
      assign_toks.push_back(m);
      assign_weights.push_back(rw[static_cast<size_t>(e) * m_tokens + m]);
    }
  }

  std::vector<double> reduced_f64(static_cast<size_t>(m_tokens) * hidden_dim, 0.0);
  LoomCpuRoutedReduceDesc rdesc{};
  rdesc.expert_outs_fp32 = flat_outs.data();
  rdesc.assign_tok_ids = assign_toks.data();
  rdesc.assign_weights = assign_weights.data();
  rdesc.total_assigns = static_cast<uint32_t>(assign_toks.size());
  rdesc.num_tokens = m_tokens;
  rdesc.hidden_dim = hidden_dim;
  rdesc.out_tokens_f64 = reduced_f64.data();

  int32_t rc = with_reduce
      ? loom_cpu_begin_int4_routed_moe_experts(pool, tasks.data(), num_experts, &rdesc)
      : loom_cpu_run_int4_routed_moe_experts(pool, tasks.data(), num_experts);
  if (rc != 0) {
    std::fprintf(stderr, "FAIL: launch returned %d\n", rc);
    return false;
  }
  if (with_reduce) {
    rc = loom_cpu_wait_int4_routed_moe_experts(pool);
    if (rc != 0) {
      std::fprintf(stderr, "FAIL: wait returned %d\n", rc);
      return false;
    }
  }

  /* Compute exact FP64 reference */
  std::vector<float> x_ref, x_sc_ref;
  if (emulate_w4a8) {
    ref_quant_per_token(x_bf16.data(), m_tokens, hidden_dim, x_ref, x_sc_ref);
  } else {
    x_ref.resize(x_bf16.size());
    for (size_t i = 0; i < x_bf16.size(); ++i) x_ref[i] = bf16_to_f32(x_bf16[i]);
  }

  std::vector<double> ref_reduced(static_cast<size_t>(m_tokens) * hidden_dim, 0.0);
  double max_abs_err = 0.0;
  for (uint32_t e = 0; e < num_experts; ++e) {
    std::vector<float> g_ref, u_ref;
    ref_int4_matvec(experts[e].gate_w.data(), experts[e].gate_s.data(),
                    x_ref.data(), emulate_w4a8 ? x_sc_ref.data() : nullptr,
                    m_tokens, inter_dim, hidden_dim, g_ref);
    ref_int4_matvec(experts[e].up_w.data(), experts[e].up_s.data(),
                    x_ref.data(), emulate_w4a8 ? x_sc_ref.data() : nullptr,
                    m_tokens, inter_dim, hidden_dim, u_ref);

    std::vector<uint16_t> mid_bf16(static_cast<size_t>(m_tokens) * inter_dim);
    for (size_t i = 0; i < mid_bf16.size(); ++i) {
      const float gb = bf16_to_f32(f32_to_bf16_rn(g_ref[i]));
      const float ub = bf16_to_f32(f32_to_bf16_rn(u_ref[i]));
      mid_bf16[i] = f32_to_bf16_rn(ref_clamped_swiglu(gb, ub, 10.0f));
    }

    std::vector<float> mid_q, mid_sc;
    if (emulate_w4a8) {
      ref_quant_per_token(mid_bf16.data(), m_tokens, inter_dim, mid_q, mid_sc);
    } else {
      mid_q.resize(mid_bf16.size());
      for (size_t i = 0; i < mid_bf16.size(); ++i) mid_q[i] = bf16_to_f32(mid_bf16[i]);
    }

    std::vector<float> d_ref;
    ref_int4_matvec(experts[e].down_w.data(), experts[e].down_s.data(),
                    mid_q.data(), emulate_w4a8 ? mid_sc.data() : nullptr,
                    m_tokens, hidden_dim, inter_dim, d_ref);

    for (int32_t m = 0; m < m_tokens; ++m) {
      const float w = rw[static_cast<size_t>(e) * m_tokens + m];
      for (int32_t d = 0; d < hidden_dim; ++d) {
        const size_t off = static_cast<size_t>(m) * hidden_dim + d;
        const float rounded = bf16_to_f32(f32_to_bf16_rn(d_ref[off]));
        const float got = flat_outs[static_cast<size_t>(e) * m_tokens * hidden_dim + off];
        const float expected = with_reduce ? rounded : (w * rounded);
        if (!std::isfinite(got) || !std::isfinite(expected)) {
          std::fprintf(stderr, "FAIL: non-finite output in test_cpu_int4_ops\n");
          return false;
        }
        const double err = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
        if (err > max_abs_err) max_abs_err = err;
        if (with_reduce) {
          ref_reduced[off] += static_cast<double>(w) * static_cast<double>(rounded);
        }
      }
    }
  }

  double max_red_err = 0.0;
  if (with_reduce) {
    for (size_t i = 0; i < ref_reduced.size(); ++i) {
      if (!std::isfinite(reduced_f64[i]) || !std::isfinite(ref_reduced[i])) {
        std::fprintf(stderr, "FAIL: non-finite reduced output in test_cpu_int4_ops\n");
        return false;
      }
      const double err = std::fabs(reduced_f64[i] - ref_reduced[i]);
      if (err > max_red_err) max_red_err = err;
    }
  }

  std::printf("[test_cpu_int4_ops] M=%d D=%d I=%d w4a8=%d reduce=%d avx512=%d max_err=%.3e max_red_err=%.3e\n",
              m_tokens, hidden_dim, inter_dim, static_cast<int>(emulate_w4a8),
              static_cast<int>(with_reduce), static_cast<int>(loom_cpu_has_avx512_bf16()),
              max_abs_err, max_red_err);
  if (emulate_w4a8) {
    /* W4A8 uses exact integer-scaled group sums -> strict 0-ULP parity across scalar and AVX-512! */
    return (max_abs_err == 0.0) && (max_red_err == 0.0);
  }
  return (max_abs_err <= 5e-2) && (max_red_err <= 1e-1);
}

}  // namespace

int main() {
  LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
  if (!pool) {
    std::fprintf(stderr, "FAIL: loom_cpu_pool_create returned null\n");
    return 1;
  }

  bool ok = true;
  ok &= run_case(pool, 1, 256, 256, true, false);
  ok &= run_case(pool, 1, 256, 256, false, false);
  for (int32_t m = 2; m <= 7; ++m) {
    ok &= run_case(pool, m, 256, 384, true, true);
  }
  ok &= run_case(pool, 1, 1536, 1536, true, true);
  ok &= run_case(pool, 8, 512, 512, true, true);
  ok &= run_case(pool, 8, 1536, 1536, true, true);
  ok &= run_case(pool, 12, 256, 256, true, false);

  /* Validate error handling on invalid hidden_dim / inter_dim (not divisible by 128) */
  SyntheticExpert bad_e = make_expert(256, 256, 1u);
  std::vector<uint16_t> bad_x(256, 0);
  std::vector<float> bad_y(256, 0.0f);
  LoomCpuInt4RoutedExpertTask bad_t{};
  bad_t.gate_w = bad_e.gate_w.data();
  bad_t.gate_s = bad_e.gate_s.data();
  bad_t.up_w = bad_e.up_w.data();
  bad_t.up_s = bad_e.up_s.data();
  bad_t.down_w = bad_e.down_w.data();
  bad_t.down_s = bad_e.down_s.data();
  bad_t.x_bf16 = bad_x.data();
  bad_t.out_fp32 = bad_y.data();
  bad_t.m_tokens = 1;
  bad_t.hidden_dim = 192;
  bad_t.inter_dim = 256;
  if (loom_cpu_run_int4_routed_moe_experts(pool, &bad_t, 1) != -2) {
    std::fprintf(stderr, "FAIL: expected -2 for hidden_dim not divisible by 128\n");
    ok = false;
  }
  bad_t.hidden_dim = 256;
  bad_t.inter_dim = 192;
  if (loom_cpu_run_int4_routed_moe_experts(pool, &bad_t, 1) != -2) {
    std::fprintf(stderr, "FAIL: expected -2 for inter_dim not divisible by 128\n");
    ok = false;
  }

  loom_cpu_pool_destroy(pool);
  if (!ok) return 1;
  std::printf("[test_cpu_int4_ops] ALL PASS\n");
  return 0;
}
