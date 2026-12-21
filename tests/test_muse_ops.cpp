#include "loom_device_ops.h"
#include "loom_ext_muse.h"
#include "loom_ext_qwen4.h"
#include "qwen4_ops_test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

uint16_t f32_bits_bf16(float x) { return f32_to_bf16_rn_host(x); }

uint32_t f32_to_u32(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

bool d2h(void* stream, const DevBuf& src, void* dst, size_t bytes) {
  return loom_cuda_memcpy_d2h(stream, dst, src.ptr, bytes) == 0 &&
         loom_cuda_stream_sync(stream) == 0;
}

void test_nvfp4_embed_lookup(void* stream, const LoomExtMuseOps* muse) {
  constexpr int32_t V = 64;
  constexpr int32_t H = 256;  // multiple of 16
  constexpr float scale2 = 0.015625f;
  constexpr float eps = 1e-5f;

  std::vector<uint8_t> h_w(static_cast<size_t>(V) * (H / 2));
  std::vector<uint8_t> h_sf(static_cast<size_t>(V) * (H / 16));
  for (int32_t v = 0; v < V; ++v) {
    for (int32_t b = 0; b < H / 2; ++b) {
      const uint8_t lo = static_cast<uint8_t>((v * 7 + b * 3 + 1) & 0x0Fu);
      const uint8_t hi = static_cast<uint8_t>((v * 5 + b * 11 + 2) & 0x0Fu);
      h_w[static_cast<size_t>(v) * (H / 2) + b] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int32_t sb = 0; sb < H / 16; ++sb) {
      const float sv = 0.25f + 0.125f * static_cast<float>((v + sb * 3) % 9);
      h_sf[static_cast<size_t>(v) * (H / 16) + sb] = encode_fp8_e4m3_simple(sv);
    }
  }

  const std::vector<int32_t> h_ids = {0, 17, 63, 17, -1, 999};
  const int32_t T = static_cast<int32_t>(h_ids.size());

  DevBuf d_w, d_sf, d_ids, d_out_norm, d_out_raw, d_out_nonorm;
  d_w.upload(h_w.data(), h_w.size());
  d_sf.upload(h_sf.data(), h_sf.size());
  d_ids.upload(h_ids.data(), h_ids.size() * sizeof(int32_t));
  d_out_norm.alloc(static_cast<size_t>(T) * H * sizeof(uint16_t));
  d_out_raw.alloc(static_cast<size_t>(T) * H * sizeof(uint16_t));
  d_out_nonorm.alloc(static_cast<size_t>(T) * H * sizeof(uint16_t));

  if (muse->nvfp4_embed_lookup_bf16(stream, d_w.ptr, d_sf.ptr, scale2,
                                    static_cast<const int32_t*>(d_ids.ptr), T, V, H,
                                    /*apply_rmsnorm=*/1, eps, d_out_norm.ptr, d_out_raw.ptr) != 0 ||
      muse->nvfp4_embed_lookup_bf16(stream, d_w.ptr, d_sf.ptr, scale2,
                                    static_cast<const int32_t*>(d_ids.ptr), T, V, H,
                                    /*apply_rmsnorm=*/0, eps, d_out_nonorm.ptr, nullptr) != 0 ||
      loom_cuda_stream_sync(stream) != 0) {
    std::fprintf(stderr, "FAIL [nvfp4_embed_lookup]: kernel launch/sync failed\n");
    ++g_fail;
    return;
  }

  std::vector<uint16_t> got_norm(static_cast<size_t>(T) * H);
  std::vector<uint16_t> got_raw(static_cast<size_t>(T) * H);
  std::vector<uint16_t> got_nonorm(static_cast<size_t>(T) * H);
  d2h(stream, d_out_norm, got_norm.data(), got_norm.size() * sizeof(uint16_t));
  d2h(stream, d_out_raw, got_raw.data(), got_raw.size() * sizeof(uint16_t));
  d2h(stream, d_out_nonorm, got_nonorm.data(), got_nonorm.size() * sizeof(uint16_t));

  for (int32_t t = 0; t < T; ++t) {
    const int32_t tid = h_ids[t];
    std::vector<double> raw_ref(H, 0.0);
    if (tid >= 0 && tid < V) {
      for (int32_t c = 0; c < H; ++c) {
        const uint8_t packed = h_w[static_cast<size_t>(tid) * (H / 2) + (c / 2)];
        const uint8_t nib = (c & 1) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
        const float sf = decode_fp8_e4m3_ref(h_sf[static_cast<size_t>(tid) * (H / 16) + (c / 16)]);
        raw_ref[c] = static_cast<double>(kE2M1Lut[nib]) * static_cast<double>(sf) * static_cast<double>(scale2);
      }
    }
    double sum_sq = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const float raw_bf16 = bf16_to_f32_host(f32_bits_bf16(static_cast<float>(raw_ref[c])));
      sum_sq += static_cast<double>(raw_bf16) * static_cast<double>(raw_bf16);
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(eps));

    for (int32_t c = 0; c < H; ++c) {
      const size_t idx = static_cast<size_t>(t) * H + c;
      const float r_ref = static_cast<float>(raw_ref[c]);
      const float n_ref = static_cast<float>(raw_ref[c] * inv_rms);
      check_close("embed_raw_opt", bf16_to_f32_host(got_raw[idx]), r_ref, 5e-3f);
      check_close("embed_nonorm", bf16_to_f32_host(got_nonorm[idx]), r_ref, 5e-3f);
      check_close("embed_norm", bf16_to_f32_host(got_norm[idx]), n_ref, 2e-2f);
      if (got_raw[idx] != got_nonorm[idx]) {
        std::fprintf(stderr, "FAIL [embed_raw_parity]: t=%d c=%d raw=0x%04x nonorm=0x%04x\n",
                     t, c, got_raw[idx], got_nonorm[idx]);
        ++g_fail;
      }
    }
  }
}

void test_muse_qkvg_prep(void* stream, const LoomExtMuseOps* muse, bool is_local) {
  constexpr int32_t Hq = 8;
  constexpr int32_t Hkv = 2;
  constexpr int32_t HD = 128;
  constexpr int32_t T = 6;
  const int32_t cap = is_local ? 8 : 64;
  const int32_t ring_cap = is_local ? cap : 0;
  const float rope_theta = is_local ? 500000.0f : 0.0f;
  constexpr float qk_scale = 3.87f;
  constexpr float eps = 1e-5f;

  // For local ring_cap=8, test wrapping positions (0, 1, 7, 8->0, 9->1, 19->3) without duplicate targets in same batch.
  const std::vector<int32_t> h_pos = is_local
                                         ? std::vector<int32_t>{0, 2, 7, 9, 12, 19}
                                         : std::vector<int32_t>{0, 1, 5, 17, 33, 60};
  const int32_t q_dim = Hq * HD;
  const int32_t kv_dim = Hkv * HD;
  const int32_t fused_dim = 2 * q_dim + 2 * kv_dim;

  std::vector<uint16_t> h_fused(static_cast<size_t>(T) * fused_dim);
  for (size_t i = 0; i < h_fused.size(); ++i) {
    const float v = std::sin(static_cast<float>(i) * 0.031f) * 0.75f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
    h_fused[i] = f32_bits_bf16(v);
  }

  DevBuf d_fused, d_pos, d_q, d_g, d_kc, d_vc;
  d_fused.upload(h_fused.data(), h_fused.size() * sizeof(uint16_t));
  d_pos.upload(h_pos.data(), h_pos.size() * sizeof(int32_t));
  d_q.alloc(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
  d_g.alloc(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
  d_kc.alloc(static_cast<size_t>(cap) * kv_dim * sizeof(uint16_t));
  d_vc.alloc(static_cast<size_t>(cap) * kv_dim * sizeof(uint16_t));
  loom_cuda_memset(stream, d_kc.ptr, 0, static_cast<size_t>(cap) * kv_dim * sizeof(uint16_t));
  loom_cuda_memset(stream, d_vc.ptr, 0, static_cast<size_t>(cap) * kv_dim * sizeof(uint16_t));

  LoomMuseQkvgPrepDesc desc{};
  desc.fused_qkvg_bf16 = d_fused.ptr;
  desc.pos_dev = static_cast<const int32_t*>(d_pos.ptr);
  desc.num_tokens = T;
  desc.num_q_heads = Hq;
  desc.num_kv_heads = Hkv;
  desc.head_dim = HD;
  desc.ring_cap = ring_cap;
  desc.rope_theta = rope_theta;
  desc.qk_scale_factor = qk_scale;
  desc.eps = eps;
  desc.q_out_bf16 = d_q.ptr;
  desc.gate_out_bf16 = d_g.ptr;
  desc.k_cache_bf16 = d_kc.ptr;
  desc.v_cache_bf16 = d_vc.ptr;

  if (muse->muse_qkvg_prep_bf16(stream, &desc) != 0 || loom_cuda_stream_sync(stream) != 0) {
    std::fprintf(stderr, "FAIL [muse_qkvg_prep(%s)]: launch/sync failed\n", is_local ? "local" : "global");
    ++g_fail;
    return;
  }

  std::vector<uint16_t> got_q(static_cast<size_t>(T) * q_dim);
  std::vector<uint16_t> got_g(static_cast<size_t>(T) * q_dim);
  std::vector<uint16_t> got_kc(static_cast<size_t>(cap) * kv_dim);
  std::vector<uint16_t> got_vc(static_cast<size_t>(cap) * kv_dim);
  d2h(stream, d_q, got_q.data(), got_q.size() * sizeof(uint16_t));
  d2h(stream, d_g, got_g.data(), got_g.size() * sizeof(uint16_t));
  d2h(stream, d_kc, got_kc.data(), got_kc.size() * sizeof(uint16_t));
  d2h(stream, d_vc, got_vc.data(), got_vc.size() * sizeof(uint16_t));

  const char* tag = is_local ? "qkvg_local" : "qkvg_global";
  for (int32_t t = 0; t < T; ++t) {
    const int32_t pos = h_pos[t];
    const int32_t slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    const uint16_t* row = h_fused.data() + static_cast<size_t>(t) * fused_dim;

    // Q heads
    for (int32_t h = 0; h < Hq; ++h) {
      double ss = 0.0;
      for (int32_t d = 0; d < HD; ++d) {
        const double v = static_cast<double>(bf16_to_f32_host(row[h * HD + d]));
        ss += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(HD) + static_cast<double>(eps));
      for (int32_t d = 0; d < HD / 2; ++d) {
        const float q0_norm = bf16_to_f32_host(f32_bits_bf16(static_cast<float>(bf16_to_f32_host(row[h * HD + d]) * inv_rms)));
        const float q1_norm = bf16_to_f32_host(f32_bits_bf16(static_cast<float>(bf16_to_f32_host(row[h * HD + d + HD / 2]) * inv_rms)));
        const double x0 = static_cast<double>(bf16_to_f32_host(f32_bits_bf16(q0_norm * qk_scale)));
        const double x1 = static_cast<double>(bf16_to_f32_host(f32_bits_bf16(q1_norm * qk_scale)));
        double y0 = x0, y1 = x1;
        if (rope_theta > 0.0f) {
          const double inv_freq = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * d) / static_cast<double>(HD));
          const double ang = static_cast<double>(pos) * inv_freq;
          const double c = std::cos(ang), s = std::sin(ang);
          y0 = x0 * c - x1 * s;
          y1 = x1 * c + x0 * s;
        }
        const float r0 = static_cast<float>(y0);
        const float r1 = static_cast<float>(y1);
        check_close(tag, bf16_to_f32_host(got_q[static_cast<size_t>(t) * q_dim + h * HD + d]), r0,
                    std::max(1.5e-2f, 0.01f * std::fabs(r0)));
        check_close(tag, bf16_to_f32_host(got_q[static_cast<size_t>(t) * q_dim + h * HD + d + HD / 2]), r1,
                    std::max(1.5e-2f, 0.01f * std::fabs(r1)));
      }
    }

    // K heads
    const uint16_t* k_row = row + q_dim;
    for (int32_t h = 0; h < Hkv; ++h) {
      double ss = 0.0;
      for (int32_t d = 0; d < HD; ++d) {
        const double v = static_cast<double>(bf16_to_f32_host(k_row[h * HD + d]));
        ss += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(HD) + static_cast<double>(eps));
      for (int32_t d = 0; d < HD / 2; ++d) {
        const double x0 = static_cast<double>(bf16_to_f32_host(k_row[h * HD + d])) * inv_rms;
        const double x1 = static_cast<double>(bf16_to_f32_host(k_row[h * HD + d + HD / 2])) * inv_rms;
        double y0 = x0, y1 = x1;
        if (rope_theta > 0.0f) {
          const double inv_freq = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * d) / static_cast<double>(HD));
          const double ang = static_cast<double>(pos) * inv_freq;
          const double c = std::cos(ang), s = std::sin(ang);
          y0 = x0 * c - x1 * s;
          y1 = x1 * c + x0 * s;
        }
        check_close(tag, bf16_to_f32_host(got_kc[static_cast<size_t>(slot) * kv_dim + h * HD + d]), static_cast<float>(y0), 2e-2f);
        check_close(tag, bf16_to_f32_host(got_kc[static_cast<size_t>(slot) * kv_dim + h * HD + d + HD / 2]), static_cast<float>(y1), 2e-2f);
      }
    }

    // V exact copy
    const uint16_t* v_row = row + q_dim + kv_dim;
    for (int32_t i = 0; i < kv_dim; ++i) {
      if (got_vc[static_cast<size_t>(slot) * kv_dim + i] != v_row[i]) {
        std::fprintf(stderr, "FAIL [%s_v_copy]: t=%d i=%d got=0x%04x ref=0x%04x\n",
                     tag, t, i, got_vc[static_cast<size_t>(slot) * kv_dim + i], v_row[i]);
        ++g_fail;
        break;
      }
    }

    // Gate exact copy
    const uint16_t* g_row = row + q_dim + 2 * kv_dim;
    for (int32_t i = 0; i < q_dim; ++i) {
      if (got_g[static_cast<size_t>(t) * q_dim + i] != g_row[i]) {
        std::fprintf(stderr, "FAIL [%s_gate_copy]: t=%d i=%d got=0x%04x ref=0x%04x\n",
                     tag, t, i, got_g[static_cast<size_t>(t) * q_dim + i], g_row[i]);
        ++g_fail;
        break;
      }
    }
  }
}

void test_rmsnorm_plus1_add(void* stream, const LoomExtMuseOps* muse) {
  constexpr int32_t rows = 5;
  constexpr int32_t dim = 4096;
  constexpr float eps = 1e-8f;

  std::vector<uint16_t> h_x(static_cast<size_t>(rows) * dim);
  std::vector<uint16_t> h_w(dim);
  std::vector<uint16_t> h_res(static_cast<size_t>(rows) * dim);
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.013f) * 1.5f);
    h_res[i] = f32_bits_bf16(std::cos(static_cast<float>(i) * 0.021f) * 0.8f);
  }
  for (int32_t c = 0; c < dim; ++c) {
    h_w[c] = f32_bits_bf16(-0.25f + 0.5f * std::sin(static_cast<float>(c) * 0.07f));
  }

  DevBuf d_x, d_w, d_res;
  d_x.upload(h_x.data(), h_x.size() * sizeof(uint16_t));
  d_w.upload(h_w.data(), h_w.size() * sizeof(uint16_t));
  d_res.upload(h_res.data(), h_res.size() * sizeof(uint16_t));

  if (muse->rmsnorm_plus1_add_bf16(stream, d_x.ptr, d_w.ptr, rows, dim, eps, d_res.ptr) != 0 ||
      loom_cuda_stream_sync(stream) != 0) {
    std::fprintf(stderr, "FAIL [rmsnorm_plus1_add]: launch/sync failed\n");
    ++g_fail;
    return;
  }

  std::vector<uint16_t> got(static_cast<size_t>(rows) * dim);
  d2h(stream, d_res, got.data(), got.size() * sizeof(uint16_t));

  for (int32_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double xv = static_cast<double>(bf16_to_f32_host(h_x[static_cast<size_t>(r) * dim + c]));
      ss += xv * xv;
    }
    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps));
    for (int32_t c = 0; c < dim; ++c) {
      const size_t idx = static_cast<size_t>(r) * dim + c;
      const double xv = static_cast<double>(bf16_to_f32_host(h_x[idx]));
      const double wv = 1.0 + static_cast<double>(bf16_to_f32_host(h_w[c]));
      const float normed_bf16 = bf16_to_f32_host(f32_bits_bf16(static_cast<float>(xv * inv_rms * wv)));
      const float ref = bf16_to_f32_host(h_res[idx]) + normed_bf16;
      check_close("rmsnorm_plus1_add", bf16_to_f32_host(got[idx]), ref, 2.5e-2f);
    }
  }

  /* Verify misaligned sub-buffer offset (+2 bytes) safely takes scalar path instead of faulting. */
  {
    constexpr int32_t m_dim = 64;
    std::vector<uint16_t> mx(m_dim + 1), mw(m_dim + 1), mres(m_dim + 1);
    for (int32_t i = 0; i < m_dim + 1; ++i) {
      mx[i] = f32_bits_bf16(0.25f * std::sin(static_cast<float>(i)));
      mw[i] = f32_bits_bf16(0.1f * std::cos(static_cast<float>(i)));
      mres[i] = f32_bits_bf16(-0.5f + 0.02f * static_cast<float>(i));
    }
    DevBuf dx, dw, dr;
    dx.upload(mx.data(), mx.size() * sizeof(uint16_t));
    dw.upload(mw.data(), mw.size() * sizeof(uint16_t));
    dr.upload(mres.data(), mres.size() * sizeof(uint16_t));
    const void* x_off = static_cast<const uint8_t*>(dx.ptr) + 2u;
    const void* w_off = static_cast<const uint8_t*>(dw.ptr) + 2u;
    void* r_off = static_cast<uint8_t*>(dr.ptr) + 2u;
    if (muse->rmsnorm_plus1_add_bf16(stream, x_off, w_off, 1, m_dim, eps, r_off) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [rmsnorm_plus1_add_unaligned]: launch/sync failed\n");
      ++g_fail;
    } else {
      std::vector<uint16_t> mgot(m_dim + 1);
      d2h(stream, dr, mgot.data(), mgot.size() * sizeof(uint16_t));
      double ss = 0.0;
      for (int32_t c = 0; c < m_dim; ++c) {
        const double xv = static_cast<double>(bf16_to_f32_host(mx[c + 1]));
        ss += xv * xv;
      }
      const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(m_dim) + static_cast<double>(eps));
      for (int32_t c = 0; c < m_dim; ++c) {
        const double xv = static_cast<double>(bf16_to_f32_host(mx[c + 1]));
        const double wv = 1.0 + static_cast<double>(bf16_to_f32_host(mw[c + 1]));
        const float normed = bf16_to_f32_host(f32_bits_bf16(static_cast<float>(xv * inv_rms * wv)));
        const float ref = bf16_to_f32_host(mres[c + 1]) + normed;
        check_close("rmsnorm_plus1_add_unaligned", bf16_to_f32_host(mgot[c + 1]), ref, 2.5e-2f);
      }
    }
  }
}

void test_logit_scale_softcap(void* stream, const LoomExtMuseOps* muse) {
  constexpr int32_t rows = 4;
  constexpr int32_t vocab = 513;  // non-power-of-two tail check
  constexpr float mult = 0.015625f;
  constexpr float cap = 30.0f;

  std::vector<float> h_in(static_cast<size_t>(rows) * vocab);
  for (size_t i = 0; i < h_in.size(); ++i) {
    if (i == 7 || i == 512) h_in[i] = std::numeric_limits<float>::quiet_NaN();
    else if (i % 97 == 0) h_in[i] = 15000.0f;
    else if (i % 97 == 1) h_in[i] = -15000.0f;
    else h_in[i] = std::sin(static_cast<float>(i) * 0.11f) * 2000.0f;
  }

  DevBuf d_cap, d_nocap;
  d_cap.upload(h_in.data(), h_in.size() * sizeof(float));
  d_nocap.upload(h_in.data(), h_in.size() * sizeof(float));

  if (muse->logit_scale_softcap_f32(stream, static_cast<float*>(d_cap.ptr), rows, vocab, mult, cap) != 0 ||
      muse->logit_scale_softcap_f32(stream, static_cast<float*>(d_nocap.ptr), rows, vocab, mult, 0.0f) != 0 ||
      loom_cuda_stream_sync(stream) != 0) {
    std::fprintf(stderr, "FAIL [logit_scale_softcap]: launch/sync failed\n");
    ++g_fail;
    return;
  }

  std::vector<float> got_cap(h_in.size()), got_nocap(h_in.size());
  d2h(stream, d_cap, got_cap.data(), got_cap.size() * sizeof(float));
  d2h(stream, d_nocap, got_nocap.data(), got_nocap.size() * sizeof(float));

  for (size_t i = 0; i < h_in.size(); ++i) {
    if (std::isnan(h_in[i])) {
      if (!std::isnan(got_cap[i]) || !std::isnan(got_nocap[i])) {
        std::fprintf(stderr, "FAIL [logit_softcap_nan]: idx=%zu cap=%f nocap=%f (expected NaN)\n",
                     i, got_cap[i], got_nocap[i]);
        ++g_fail;
      }
      continue;
    }
    const double scaled = static_cast<double>(h_in[i]) * static_cast<double>(mult);
    const double capped = static_cast<double>(cap) * std::tanh(scaled / static_cast<double>(cap));
    check_close("logit_softcap", got_cap[i], static_cast<float>(capped), 1e-4f);
    check_close("logit_nocap", got_nocap[i], static_cast<float>(scaled), 1e-4f);
  }
}

void test_nvfp4_linear_0ulp_m_invariance(void* stream, const LoomExtQwen4Ops* q4) {
  struct Shape { int32_t N; int32_t K; };
  /* Verify both large dense projections (N>=4096, K>=4096) AND smaller shared-caller shapes
   * (e.g. Qwen4 K=2048 < 4096) preserve strict bitwise 0-ULP M-invariance across M=1, 8, 9, 16. */
  const Shape shapes[2] = {{4096, 4096}, {1280, 2048}};
  constexpr int32_t M_BIG = 16;
  constexpr float scale2 = 0.0078125f;

  for (const auto& sh : shapes) {
    const int32_t N = sh.N;
    const int32_t K = sh.K;

    std::vector<uint16_t> h_a(static_cast<size_t>(M_BIG) * K);
    for (int32_t m = 0; m < M_BIG; ++m) {
      for (int32_t k = 0; k < K; ++k) {
        const float v = std::sin(static_cast<float>(m * 131 + k) * 0.007f) * 0.5f;
        h_a[static_cast<size_t>(m) * K + k] = f32_bits_bf16(v);
      }
    }
    std::vector<uint8_t> h_bw(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> h_bsf(static_cast<size_t>(N) * (K / 16));
    for (int32_t n = 0; n < N; ++n) {
      for (int32_t kb = 0; kb < K / 2; ++kb) {
        const uint8_t lo = static_cast<uint8_t>((n * 5 + kb * 3 + 1) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((n * 7 + kb * 11 + 2) & 0x0Fu);
        h_bw[static_cast<size_t>(n) * (K / 2) + kb] = static_cast<uint8_t>(lo | (hi << 4));
      }
      for (int32_t sb = 0; sb < K / 16; ++sb) {
        const float sv = 0.25f + 0.125f * static_cast<float>((n + sb * 5) % 7);
        h_bsf[static_cast<size_t>(n) * (K / 16) + sb] = encode_fp8_e4m3_simple(sv);
      }
    }

    DevBuf d_a, d_bw, d_bsf;
    DevBuf d_bf16_m1, d_bf16_m8, d_bf16_m9, d_bf16_m16;
    DevBuf d_f32_m1, d_f32_m8, d_f32_m9, d_f32_m16;
    d_a.upload(h_a.data(), h_a.size() * sizeof(uint16_t));
    d_bw.upload(h_bw.data(), h_bw.size());
    d_bsf.upload(h_bsf.data(), h_bsf.size());
    d_bf16_m1.alloc(static_cast<size_t>(N) * sizeof(uint16_t));
    d_bf16_m8.alloc(static_cast<size_t>(8) * N * sizeof(uint16_t));
    d_bf16_m9.alloc(static_cast<size_t>(9) * N * sizeof(uint16_t));
    d_bf16_m16.alloc(static_cast<size_t>(M_BIG) * N * sizeof(uint16_t));
    d_f32_m1.alloc(static_cast<size_t>(N) * sizeof(float));
    d_f32_m8.alloc(static_cast<size_t>(8) * N * sizeof(float));
    d_f32_m9.alloc(static_cast<size_t>(9) * N * sizeof(float));
    d_f32_m16.alloc(static_cast<size_t>(M_BIG) * N * sizeof(float));

    if (q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 1, N, K, d_bf16_m1.ptr) != 0 ||
        q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 8, N, K, d_bf16_m8.ptr) != 0 ||
        q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 9, N, K, d_bf16_m9.ptr) != 0 ||
        q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, M_BIG, N, K, d_bf16_m16.ptr) != 0 ||
        q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 1, N, K,
                                static_cast<float*>(d_f32_m1.ptr)) != 0 ||
        q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 8, N, K,
                                static_cast<float*>(d_f32_m8.ptr)) != 0 ||
        q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 9, N, K,
                                static_cast<float*>(d_f32_m9.ptr)) != 0 ||
        q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, M_BIG, N, K,
                                static_cast<float*>(d_f32_m16.ptr)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [nvfp4_linear_0ulp(N=%d,K=%d)]: launch/sync failed\n", N, K);
      ++g_fail;
      return;
    }

    std::vector<uint16_t> bf16_m1(N), bf16_m8(static_cast<size_t>(8) * N),
        bf16_m9(static_cast<size_t>(9) * N), bf16_m16(static_cast<size_t>(M_BIG) * N);
    std::vector<float> f32_m1(N), f32_m8(static_cast<size_t>(8) * N),
        f32_m9(static_cast<size_t>(9) * N), f32_m16(static_cast<size_t>(M_BIG) * N);
    d2h(stream, d_bf16_m1, bf16_m1.data(), bf16_m1.size() * sizeof(uint16_t));
    d2h(stream, d_bf16_m8, bf16_m8.data(), bf16_m8.size() * sizeof(uint16_t));
    d2h(stream, d_bf16_m9, bf16_m9.data(), bf16_m9.size() * sizeof(uint16_t));
    d2h(stream, d_bf16_m16, bf16_m16.data(), bf16_m16.size() * sizeof(uint16_t));
    d2h(stream, d_f32_m1, f32_m1.data(), f32_m1.size() * sizeof(float));
    d2h(stream, d_f32_m8, f32_m8.data(), f32_m8.size() * sizeof(float));
    d2h(stream, d_f32_m9, f32_m9.data(), f32_m9.size() * sizeof(float));
    d2h(stream, d_f32_m16, f32_m16.data(), f32_m16.size() * sizeof(float));

    int bf16_mismatches = 0;
    int f32_mismatches = 0;
    for (int32_t n = 0; n < N; ++n) {
      if (bf16_m1[n] != bf16_m16[n]) ++bf16_mismatches;
      if (f32_to_u32(f32_m1[n]) != f32_to_u32(f32_m16[n])) ++f32_mismatches;
    }
    for (size_t i = 0; i < static_cast<size_t>(8) * N; ++i) {
      if (bf16_m8[i] != bf16_m9[i] || bf16_m8[i] != bf16_m16[i]) ++bf16_mismatches;
      if (f32_to_u32(f32_m8[i]) != f32_to_u32(f32_m9[i]) ||
          f32_to_u32(f32_m8[i]) != f32_to_u32(f32_m16[i])) {
        ++f32_mismatches;
      }
    }
    if (bf16_mismatches > 0 || f32_mismatches > 0) {
      std::fprintf(stderr, "FAIL [nvfp4_linear_0ulp]: bf16_mismatches=%d f32_mismatches=%d (N=%d K=%d)\n",
                   bf16_mismatches, f32_mismatches, N, K);
      ++g_fail;
    }

    // Spot-check first 16 output columns of row 0 against FP64 CPU reference.
    for (int32_t n = 0; n < 16; ++n) {
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        const double av = static_cast<double>(bf16_to_f32_host(h_a[k]));
        const uint8_t packed = h_bw[static_cast<size_t>(n) * (K / 2) + (k / 2)];
        const uint8_t nib = (k & 1) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
        const float sf = decode_fp8_e4m3_ref(h_bsf[static_cast<size_t>(n) * (K / 16) + (k / 16)]);
        acc += av * static_cast<double>(kE2M1Lut[nib]) * static_cast<double>(sf) * static_cast<double>(scale2);
      }
      check_close("nvfp4_linear_f32_ref", f32_m1[n], static_cast<float>(acc), 5e-2f);
      check_close("nvfp4_linear_bf16_ref", bf16_to_f32_host(bf16_m1[n]), static_cast<float>(acc), 1.5e-1f);
    }
  }
}

void test_rmsnorm_plus1_add_prenorm(void* stream, const LoomExtMuseOps* muse, const LoomExtQwen4Ops* q4) {
  if (!muse->rmsnorm_plus1_add_prenorm_bf16) return;
  const int32_t dims[2] = {6656, 131};  // Muse exact hidden_size (vec path) + odd tail (scalar path)
  for (int32_t dim : dims) {
    constexpr int32_t rows = 5;
    constexpr float post_eps = 1e-8f;
    constexpr float pre_eps = 1e-5f;
    const size_t n = static_cast<size_t>(rows) * dim;

    std::vector<uint16_t> h_x(n), h_res(n), h_pw(dim), h_nw(dim);
    for (size_t i = 0; i < n; ++i) {
      h_x[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.017f) * 1.4f);
      h_res[i] = f32_bits_bf16(std::cos(static_cast<float>(i) * 0.023f) * 0.9f);
    }
    for (int32_t c = 0; c < dim; ++c) {
      h_pw[c] = f32_bits_bf16(-0.2f + 0.4f * std::sin(static_cast<float>(c) * 0.05f));
      h_nw[c] = f32_bits_bf16(0.15f + 0.3f * std::cos(static_cast<float>(c) * 0.09f));
    }

    DevBuf d_x, d_pw, d_nw, d_res_ref, d_res_fus, d_pre_ref, d_pre_fus;
    d_x.upload(h_x.data(), n * sizeof(uint16_t));
    d_pw.upload(h_pw.data(), static_cast<size_t>(dim) * sizeof(uint16_t));
    d_nw.upload(h_nw.data(), static_cast<size_t>(dim) * sizeof(uint16_t));
    d_res_ref.upload(h_res.data(), n * sizeof(uint16_t));
    d_res_fus.upload(h_res.data(), n * sizeof(uint16_t));
    d_pre_ref.alloc(n * sizeof(uint16_t));
    d_pre_fus.alloc(n * sizeof(uint16_t));

    if (muse->rmsnorm_plus1_add_bf16(stream, d_x.ptr, d_pw.ptr, rows, dim, post_eps, d_res_ref.ptr) != 0 ||
        q4->rmsnorm_plus1_bf16(stream, d_res_ref.ptr, d_nw.ptr, rows, dim, 1, pre_eps, d_pre_ref.ptr) != 0 ||
        muse->rmsnorm_plus1_add_prenorm_bf16(stream, d_x.ptr, d_pw.ptr, post_eps, d_res_fus.ptr,
                                             d_nw.ptr, pre_eps, rows, dim, d_pre_fus.ptr) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [rmsnorm_add_prenorm(dim=%d)]: launch/sync failed\n", dim);
      ++g_fail;
      return;
    }

    std::vector<uint16_t> res_ref(n), res_fus(n), pre_ref(n), pre_fus(n);
    d2h(stream, d_res_ref, res_ref.data(), n * sizeof(uint16_t));
    d2h(stream, d_res_fus, res_fus.data(), n * sizeof(uint16_t));
    d2h(stream, d_pre_ref, pre_ref.data(), n * sizeof(uint16_t));
    d2h(stream, d_pre_fus, pre_fus.data(), n * sizeof(uint16_t));

    int res_diff = 0;
    for (size_t i = 0; i < n; ++i) {
      if (res_ref[i] != res_fus[i]) ++res_diff;
      check_close("rmsnorm_add_prenorm_res", bf16_to_f32_host(res_fus[i]), bf16_to_f32_host(res_ref[i]), 1e-2f);
      check_close("rmsnorm_add_prenorm_out", bf16_to_f32_host(pre_fus[i]), bf16_to_f32_host(pre_ref[i]), 2e-2f);
    }
    if (res_diff > 0) {
      std::fprintf(stderr, "FAIL [rmsnorm_add_prenorm(dim=%d)]: residual bit diffs=%d\n", dim, res_diff);
      ++g_fail;
    }
  }
}

void test_gqa_attn_d128_splitk(void* stream, const LoomExtMuseOps* muse, const LoomExtQwen4Ops* q4) {
  if (!muse->gqa_attn_d128_splitk_bf16) return;
  constexpr int32_t HD = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  auto run_case = [&](const char* tag, int32_t Hq, int32_t Hkv, int32_t cap, int32_t ring_cap,
                      int32_t swa_window, int32_t is_causal, int32_t start_pos, int32_t T,
                      int32_t kv_len_arg, int32_t sk, bool check_t1_0ulp) {
    const int32_t q_dim = Hq * HD;
    const int32_t kv_dim = Hkv * HD;
    std::vector<uint16_t> h_q(static_cast<size_t>(T) * q_dim);
    std::vector<uint16_t> h_k(static_cast<size_t>(cap) * kv_dim);
    std::vector<uint16_t> h_v(static_cast<size_t>(cap) * kv_dim);
    std::vector<int32_t> h_pos(T);
    for (int32_t t = 0; t < T; ++t) h_pos[t] = start_pos + t;
    for (size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.019f) * 0.6f);
    }
    for (size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = f32_bits_bf16(std::cos(static_cast<float>(i) * 0.013f) * 0.5f);
      h_v[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.029f + 0.3f) * 0.5f);
    }

    DevBuf d_q, d_k, d_v, d_pos, d_ws, d_out, d_ref;
    d_q.upload(h_q.data(), h_q.size() * sizeof(uint16_t));
    d_k.upload(h_k.data(), h_k.size() * sizeof(uint16_t));
    d_v.upload(h_v.data(), h_v.size() * sizeof(uint16_t));
    d_pos.upload(h_pos.data(), h_pos.size() * sizeof(int32_t));
    d_ws.alloc(static_cast<size_t>(T) * Hq * sk * 130u * sizeof(float));
    d_out.alloc(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
    d_ref.alloc(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));

    LoomMuseGqaAttnDesc md{};
    md.q_bf16 = d_q.ptr;
    md.k_cache_bf16 = d_k.ptr;
    md.v_cache_bf16 = d_v.ptr;
    md.q_positions_dev = static_cast<const int32_t*>(d_pos.ptr);
    md.num_q_tokens = T;
    md.kv_len = kv_len_arg;
    md.kv_ring_cap = ring_cap;
    md.swa_window = swa_window;
    md.is_causal = is_causal;
    md.num_q_heads = Hq;
    md.num_kv_heads = Hkv;
    md.head_dim = HD;
    md.attn_scale = scale;
    md.split_k = sk;
    md.split_workspace_f32 = (sk > 1) ? static_cast<float*>(d_ws.ptr) : nullptr;
    md.out_bf16 = d_out.ptr;

    LoomGqaAttnDesc rd{};
    rd.q_bf16 = d_q.ptr;
    rd.k_cache = d_k.ptr;
    rd.v_cache = d_v.ptr;
    rd.q_positions_dev = static_cast<const int32_t*>(d_pos.ptr);
    rd.num_q_tokens = T;
    rd.kv_len = kv_len_arg;
    rd.kv_ring_cap = ring_cap;
    rd.swa_window = swa_window;
    rd.is_causal = is_causal;
    rd.num_q_heads = Hq;
    rd.num_kv_heads = Hkv;
    rd.head_dim = HD;
    rd.attn_scale = scale;
    rd.out_bf16 = d_ref.ptr;

    if (muse->gqa_attn_d128_splitk_bf16(stream, &md) != 0 ||
        q4->gqa_attn_dflash_ring_ex_bf16(stream, &rd) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [%s]: launch/sync failed\n", tag);
      ++g_fail;
      return;
    }

    std::vector<uint16_t> got(static_cast<size_t>(T) * q_dim), ref(static_cast<size_t>(T) * q_dim);
    d2h(stream, d_out, got.data(), got.size() * sizeof(uint16_t));
    d2h(stream, d_ref, ref.data(), ref.size() * sizeof(uint16_t));
    for (size_t i = 0; i < got.size(); ++i) {
      check_close(tag, bf16_to_f32_host(got[i]), bf16_to_f32_host(ref[i]), 2.5e-2f);
    }

    if (check_t1_0ulp) {
      DevBuf d_q1, d_pos1, d_out1;
      d_q1.alloc(static_cast<size_t>(q_dim) * sizeof(uint16_t));
      d_pos1.alloc(sizeof(int32_t));
      d_out1.alloc(static_cast<size_t>(q_dim) * sizeof(uint16_t));
      const int32_t check_rows[3] = {0, T / 2, T - 1};
      for (int32_t r : check_rows) {
        d_q1.upload(h_q.data() + static_cast<size_t>(r) * q_dim, static_cast<size_t>(q_dim) * sizeof(uint16_t));
        d_pos1.upload(&h_pos[r], sizeof(int32_t));
        LoomMuseGqaAttnDesc md1 = md;
        md1.q_bf16 = d_q1.ptr;
        md1.q_positions_dev = static_cast<const int32_t*>(d_pos1.ptr);
        md1.num_q_tokens = 1;
        md1.kv_len = (kv_len_arg == 0) ? 0 : (h_pos[r] + 1);
        md1.out_bf16 = d_out1.ptr;
        if (muse->gqa_attn_d128_splitk_bf16(stream, &md1) != 0 || loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL [%s_t1]: launch/sync failed\n", tag);
          ++g_fail;
          return;
        }
        std::vector<uint16_t> got1(q_dim);
        d2h(stream, d_out1, got1.data(), got1.size() * sizeof(uint16_t));
        int mis = 0;
        for (int32_t c = 0; c < q_dim; ++c) {
          if (got1[c] != got[static_cast<size_t>(r) * q_dim + c]) ++mis;
        }
        if (mis > 0) {
          std::fprintf(stderr, "FAIL [%s_t1_0ulp]: row=%d pos=%d mismatches=%d/%d\n",
                       tag, r, h_pos[r], mis, q_dim);
          ++g_fail;
        }
      }
    }
  };

  /* 1. Target GQA-16 SWA ring wrap crossing 2048 boundary (unaligned start_pos=2045..2060, kv_len=0 graph mode!). */
  run_case("gqa16_swa_wrap", 32, 2, 2048, 2048, 2047, 1, 2045, 16, 0, 8, /*check_t1_0ulp=*/true);
  /* 2. Target GQA-16 Global linear non-multiple-of-32 kv_len (pos=129..144). */
  run_case("gqa16_global_lin", 32, 2, 256, 0, 0, 1, 129, 16, 145, 8, /*check_t1_0ulp=*/true);
  /* 3. DFlash-2 GQA-4 Bidirectional SWA ring wrap (pos=2045..2060, causal=0, sk=4). */
  run_case("gqa4_bidir_swa", 32, 8, 2048, 2048, 2047, 0, 2045, 16, 0, 4, /*check_t1_0ulp=*/false);
}

void test_nvfp4_w4a16_sk_0ulp(void* stream, const LoomExtMuseOps* muse) {
  if (!muse->nvfp4_w4a16_linear_sk) return;
  struct ShapeCase {
    const char* name;
    int32_t N;
    int32_t K;
    int32_t sk;
    int32_t f32_out;
  };
  const ShapeCase cases[] = {
      {"qkvg_sk2", 8704, 6656, 2, 0},
      {"qkvg_sk4", 8704, 6656, 4, 0},
      {"oproj_sk4", 6656, 4096, 4, 0},
      {"down_sk8", 6656, 19968, 8, 0},
      {"gu_sk2", 4096, 6656, 2, 0},
      {"unaligned_n_tk256_sk2", 130, 6656, 2, 0},
      {"lmhead_f32_sk1", 2048, 6656, 1, 1},
  };
  constexpr float scale2 = 0.0078125f;
  const int32_t test_ms[] = {1, 2, 5, 8, 15};

  for (const auto& sc : cases) {
    constexpr int32_t M16 = 16;
    std::vector<uint16_t> h_a(static_cast<size_t>(M16) * sc.K);
    for (int32_t m = 0; m < M16; ++m) {
      for (int32_t k = 0; k < sc.K; ++k) {
        h_a[static_cast<size_t>(m) * sc.K + k] =
            f32_bits_bf16(std::sin(static_cast<float>(m * 137 + k) * 0.005f) * 0.45f);
      }
    }
    std::vector<uint8_t> h_bw(static_cast<size_t>(sc.N) * (sc.K / 2));
    std::vector<uint8_t> h_bsf(static_cast<size_t>(sc.N) * (sc.K / 16));
    for (int32_t n = 0; n < sc.N; ++n) {
      for (int32_t kb = 0; kb < sc.K / 2; ++kb) {
        const uint8_t lo = static_cast<uint8_t>((n * 5 + kb * 3 + 1) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((n * 7 + kb * 11 + 2) & 0x0Fu);
        h_bw[static_cast<size_t>(n) * (sc.K / 2) + kb] = static_cast<uint8_t>(lo | (hi << 4));
      }
      for (int32_t sb = 0; sb < sc.K / 16; ++sb) {
        h_bsf[static_cast<size_t>(n) * (sc.K / 16) + sb] =
            encode_fp8_e4m3_simple(0.25f + 0.125f * static_cast<float>((n + sb * 5) % 7));
      }
    }

    DevBuf d_a, d_bw, d_bsf, d_ws, d_out16, d_outm;
    d_a.upload(h_a.data(), h_a.size() * sizeof(uint16_t));
    d_bw.upload(h_bw.data(), h_bw.size());
    d_bsf.upload(h_bsf.data(), h_bsf.size());
    d_ws.alloc(static_cast<size_t>(sc.sk) * M16 * sc.N * sizeof(float));
    const size_t elem_sz = sc.f32_out ? sizeof(float) : sizeof(uint16_t);
    d_out16.alloc(static_cast<size_t>(M16) * sc.N * elem_sz);
    d_outm.alloc(static_cast<size_t>(M16) * sc.N * elem_sz);

    if (muse->nvfp4_w4a16_linear_sk(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2,
                                    M16, sc.N, sc.K, sc.sk, sc.f32_out,
                                    (sc.sk > 1) ? static_cast<float*>(d_ws.ptr) : nullptr,
                                    d_out16.ptr) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [%s]: M=16 launch/sync failed\n", sc.name);
      ++g_fail;
      continue;
    }

    std::vector<uint8_t> ref16(static_cast<size_t>(M16) * sc.N * elem_sz);
    d2h(stream, d_out16, ref16.data(), ref16.size());

    for (int32_t m : test_ms) {
      if (muse->nvfp4_w4a16_linear_sk(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2,
                                      m, sc.N, sc.K, sc.sk, sc.f32_out,
                                      (sc.sk > 1) ? static_cast<float*>(d_ws.ptr) : nullptr,
                                      d_outm.ptr) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [%s]: M=%d launch/sync failed\n", sc.name, m);
        ++g_fail;
        break;
      }
      const size_t bytes = static_cast<size_t>(m) * sc.N * elem_sz;
      std::vector<uint8_t> gotm(bytes);
      d2h(stream, d_outm, gotm.data(), bytes);
      if (std::memcmp(gotm.data(), ref16.data(), bytes) != 0) {
        std::fprintf(stderr, "FAIL [%s_0ulp]: M=%d vs M=16 bit mismatch!\n", sc.name, m);
        ++g_fail;
      }
    }

    // Spot-check first 8 output cols of row 0 and row 15 against FP64 CPU reference.
    const int32_t check_r[2] = {0, 15};
    for (int32_t r : check_r) {
      for (int32_t n = 0; n < 8; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < sc.K; ++k) {
          const double av = static_cast<double>(bf16_to_f32_host(h_a[static_cast<size_t>(r) * sc.K + k]));
          const uint8_t packed = h_bw[static_cast<size_t>(n) * (sc.K / 2) + (k / 2)];
          const uint8_t nib = (k & 1) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
          const float sf = decode_fp8_e4m3_ref(h_bsf[static_cast<size_t>(n) * (sc.K / 16) + (k / 16)]);
          acc += av * static_cast<double>(kE2M1Lut[nib]) * static_cast<double>(sf) * static_cast<double>(scale2);
        }
        const size_t idx = static_cast<size_t>(r) * sc.N + n;
        const float got_v = sc.f32_out
            ? reinterpret_cast<const float*>(ref16.data())[idx]
            : bf16_to_f32_host(reinterpret_cast<const uint16_t*>(ref16.data())[idx]);
        const float tol = std::max(0.2f, 0.02f * std::fabs(static_cast<float>(acc)));
        check_close(sc.name, got_v, static_cast<float>(acc), tol);
      }
    }
  }

  /* Verify NaN activation propagates as NaN through W4A16 (never silently clamped to +65504). */
  {
    constexpr int32_t N = 64;
    constexpr int32_t K = 256;
    std::vector<uint16_t> h_a(K, f32_bits_bf16(0.25f));
    h_a[3] = 0x7FC0u;  // BF16 quiet NaN
    std::vector<uint8_t> h_bw(static_cast<size_t>(N) * (K / 2), 0x22u);
    std::vector<uint8_t> h_bsf(static_cast<size_t>(N) * (K / 16), encode_fp8_e4m3_simple(1.0f));
    DevBuf d_a, d_bw, d_bsf, d_out;
    d_a.upload(h_a.data(), h_a.size() * sizeof(uint16_t));
    d_bw.upload(h_bw.data(), h_bw.size());
    d_bsf.upload(h_bsf.data(), h_bsf.size());
    d_out.alloc(static_cast<size_t>(N) * sizeof(float));
    if (muse->nvfp4_w4a16_linear_sk(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, 1.0f,
                                    1, N, K, 1, /*f32_out=*/1, nullptr, d_out.ptr) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [nvfp4_w4a16_nan]: launch/sync failed\n");
      ++g_fail;
    } else {
      std::vector<float> got(N);
      d2h(stream, d_out, got.data(), got.size() * sizeof(float));
      for (int32_t n = 0; n < N; ++n) {
        if (!std::isnan(got[n])) {
          std::fprintf(stderr, "FAIL [nvfp4_w4a16_nan]: col=%d got=%f (expected NaN)\n", n, got[n]);
          ++g_fail;
          break;
        }
      }
    }
  }
}

void test_sm120_w4a4_and_swiglu_quant(void* stream, const LoomExtMuseOps* muse, const LoomExtQwen4Ops* q4) {
  LoomBackendCaps caps{};
  loom_device_query_caps(&caps);
  if (!muse->nvfp4_w4a4_linear_sk_bf16 || !muse->swiglu_split_quant_nvfp4_bf16 ||
      (caps.cap_flags & LOOM_CAP_SM120_MXFP4_TC) == 0ULL) {
    return;
  }

  /* 1. Fused SwiGLU-split + NVFP4 quant vs unfused swiglu_split_bf16 + linear quant (0-ULP bit-exact!). */
  {
    constexpr int32_t M = 16;
    constexpr int32_t I = 19968;
    constexpr int32_t N = 6656;
    constexpr float in_sc = 0.00390625f;
    constexpr float s2 = 0.0078125f;

    std::vector<uint16_t> h_gu(static_cast<size_t>(M) * 2u * I);
    for (size_t i = 0; i < h_gu.size(); ++i) {
      h_gu[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.009f) * 1.2f);
    }
    std::vector<uint8_t> h_bw(static_cast<size_t>(N) * (I / 2));
    std::vector<uint8_t> h_bsf(static_cast<size_t>(N) * (I / 16));
    for (int32_t n = 0; n < N; ++n) {
      for (int32_t kb = 0; kb < I / 2; ++kb) {
        h_bw[static_cast<size_t>(n) * (I / 2) + kb] =
            static_cast<uint8_t>(((n + kb * 3) & 0x0Fu) | (((n * 5 + kb) & 0x0Fu) << 4));
      }
      for (int32_t sb = 0; sb < I / 16; ++sb) {
        h_bsf[static_cast<size_t>(n) * (I / 16) + sb] =
            encode_fp8_e4m3_simple(0.25f + 0.125f * static_cast<float>((n + sb) % 7));
      }
    }

    DevBuf d_gu, d_mid, d_bw, d_bsf, d_q1, d_sf1, d_q2, d_sf2, d_ws, d_o_fus, d_o_ref, d_o_m1;
    d_gu.upload(h_gu.data(), h_gu.size() * sizeof(uint16_t));
    d_mid.alloc(static_cast<size_t>(M) * I * sizeof(uint16_t));
    d_bw.upload(h_bw.data(), h_bw.size());
    d_bsf.upload(h_bsf.data(), h_bsf.size());
    d_q1.alloc(static_cast<size_t>(M) * (I / 2));
    d_sf1.alloc(static_cast<size_t>(M) * (I / 16));
    d_q2.alloc(static_cast<size_t>(M) * (I / 2));
    d_sf2.alloc(static_cast<size_t>(M) * (I / 16));
    d_ws.alloc(static_cast<size_t>(6) * M * N * sizeof(float));
    d_o_fus.alloc(static_cast<size_t>(M) * N * sizeof(uint16_t));
    d_o_ref.alloc(static_cast<size_t>(M) * N * sizeof(uint16_t));
    d_o_m1.alloc(static_cast<size_t>(N) * sizeof(uint16_t));

    if (q4->swiglu_split_bf16(stream, d_gu.ptr, M, I, d_mid.ptr) != 0 ||
        muse->nvfp4_w4a4_linear_sk_bf16(stream, d_mid.ptr, in_sc, d_bw.ptr, d_bsf.ptr, s2,
                                        M, N, I, 6, d_q1.ptr, d_sf1.ptr, static_cast<float*>(d_ws.ptr),
                                        d_o_ref.ptr) != 0 ||
        muse->swiglu_split_quant_nvfp4_bf16(stream, d_gu.ptr, M, I, in_sc, d_q2.ptr, d_sf2.ptr) != 0 ||
        muse->nvfp4_w4a4_linear_sk_bf16(stream, nullptr, in_sc, d_bw.ptr, d_bsf.ptr, s2,
                                        M, N, I, 6, d_q2.ptr, d_sf2.ptr, static_cast<float*>(d_ws.ptr),
                                        d_o_fus.ptr) != 0 ||
        muse->nvfp4_w4a4_linear_sk_bf16(stream, d_mid.ptr, in_sc, d_bw.ptr, d_bsf.ptr, s2,
                                        1, N, I, 6, d_q1.ptr, d_sf1.ptr, static_cast<float*>(d_ws.ptr),
                                        d_o_m1.ptr) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [sm120_w4a4_swiglu]: launch/sync failed\n");
      ++g_fail;
      return;
    }

    std::vector<uint16_t> o_ref(static_cast<size_t>(M) * N), o_fus(static_cast<size_t>(M) * N), o_m1(N);
    d2h(stream, d_o_ref, o_ref.data(), o_ref.size() * sizeof(uint16_t));
    d2h(stream, d_o_fus, o_fus.data(), o_fus.size() * sizeof(uint16_t));
    d2h(stream, d_o_m1, o_m1.data(), o_m1.size() * sizeof(uint16_t));

    if (std::memcmp(o_ref.data(), o_fus.data(), o_ref.size() * sizeof(uint16_t)) != 0) {
      std::fprintf(stderr, "FAIL [sm120_swiglu_quant_0ulp]: fused vs unfused output mismatch!\n");
      ++g_fail;
    }
    if (std::memcmp(o_ref.data(), o_m1.data(), static_cast<size_t>(N) * sizeof(uint16_t)) != 0) {
      std::fprintf(stderr, "FAIL [sm120_w4a4_sk6_0ulp]: M=1 vs M=16 row0 mismatch!\n");
      ++g_fail;
    }

    /* Verify numerical accuracy of SM120 W4A4 MMA against exact FP64 dot of quantized A x quantized W! */
    std::vector<uint8_t> aq(static_cast<size_t>(M) * (I / 2));
    std::vector<uint8_t> asf(static_cast<size_t>(M) * (I / 16));
    d2h(stream, d_q2, aq.data(), aq.size());
    d2h(stream, d_sf2, asf.data(), asf.size());
    const int32_t check_rows[2] = {0, 15};
    for (int32_t r : check_rows) {
      for (int32_t n = 0; n < 8; ++n) {
        double acc = 0.0;
        for (int32_t k = 0; k < I; ++k) {
          const uint8_t ap = aq[static_cast<size_t>(r) * (I / 2) + (k / 2)];
          const uint8_t anib = (k & 1) ? ((ap >> 4) & 0x0Fu) : (ap & 0x0Fu);
          const float as = decode_fp8_e4m3_ref(asf[static_cast<size_t>(r) * (I / 16) + (k / 16)]);
          const uint8_t bp = h_bw[static_cast<size_t>(n) * (I / 2) + (k / 2)];
          const uint8_t bnib = (k & 1) ? ((bp >> 4) & 0x0Fu) : (bp & 0x0Fu);
          const float bs = decode_fp8_e4m3_ref(h_bsf[static_cast<size_t>(n) * (I / 16) + (k / 16)]);
          acc += static_cast<double>(kE2M1Lut[anib]) * static_cast<double>(as) *
                 static_cast<double>(kE2M1Lut[bnib]) * static_cast<double>(bs) *
                 static_cast<double>(in_sc) * static_cast<double>(s2);
        }
        const float got_v = bf16_to_f32_host(o_fus[static_cast<size_t>(r) * N + n]);
        const float tol = std::max(0.05f, 0.015f * std::fabs(static_cast<float>(acc)));
        check_close("sm120_w4a4_fp64_ref", got_v, static_cast<float>(acc), tol);
      }
    }
  }
}

void test_bf16_gemm_m16_sk(void* stream, const LoomExtMuseOps* muse) {
  if (!muse->bf16_gemm_m16_sk_bf16) return;
  struct Case {
    const char* name;
    int32_t N;
    int32_t K;
    int32_t sk;
  };
  const Case cases[] = {
      {"conv_1664x6656_sk8", 1664, 6656, 8},
      {"unaligned_130x512_sk4", 130, 512, 4},
      {"unaligned_130x256_sk1", 130, 256, 1},
  };
  const int32_t test_ms[] = {1, 5, 9, 15};
  for (const auto& c : cases) {
    constexpr int32_t M16 = 16;
    std::vector<uint16_t> h_a(static_cast<size_t>(M16) * c.K);
    std::vector<uint16_t> h_b(static_cast<size_t>(c.N) * c.K);
    for (size_t i = 0; i < h_a.size(); ++i) {
      h_a[i] = f32_bits_bf16(std::sin(static_cast<float>(i) * 0.011f) * 0.4f);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
      h_b[i] = f32_bits_bf16(std::cos(static_cast<float>(i) * 0.007f) * 0.35f);
    }
    DevBuf d_a, d_b, d_ws, d_o16, d_om;
    d_a.upload(h_a.data(), h_a.size() * sizeof(uint16_t));
    d_b.upload(h_b.data(), h_b.size() * sizeof(uint16_t));
    d_ws.alloc(static_cast<size_t>(c.sk) * M16 * c.N * sizeof(float));
    d_o16.alloc(static_cast<size_t>(M16) * c.N * sizeof(uint16_t));
    d_om.alloc(static_cast<size_t>(M16) * c.N * sizeof(uint16_t));

    if (muse->bf16_gemm_m16_sk_bf16(stream, d_a.ptr, d_b.ptr, M16, c.N, c.K, c.sk,
                                    (c.sk > 1) ? static_cast<float*>(d_ws.ptr) : nullptr, d_o16.ptr) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [bf16_gemm_m16_sk %s]: M=16 failed\n", c.name);
      ++g_fail;
      continue;
    }
    std::vector<uint16_t> o16(static_cast<size_t>(M16) * c.N);
    d2h(stream, d_o16, o16.data(), o16.size() * sizeof(uint16_t));

    for (int32_t m : test_ms) {
      if (muse->bf16_gemm_m16_sk_bf16(stream, d_a.ptr, d_b.ptr, m, c.N, c.K, c.sk,
                                      (c.sk > 1) ? static_cast<float*>(d_ws.ptr) : nullptr, d_om.ptr) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [bf16_gemm_m16_sk %s]: M=%d failed\n", c.name, m);
        ++g_fail;
        continue;
      }
      std::vector<uint16_t> om(static_cast<size_t>(m) * c.N);
      d2h(stream, d_om, om.data(), om.size() * sizeof(uint16_t));
      if (std::memcmp(om.data(), o16.data(), om.size() * sizeof(uint16_t)) != 0) {
        std::fprintf(stderr, "FAIL [bf16_gemm_m16_sk %s]: M=%d vs M=16 0-ULP mismatch\n", c.name, m);
        ++g_fail;
      }
    }

    const int32_t rows_chk[2] = {0, 15};
    const int32_t cols_chk[3] = {0, c.N / 2, c.N - 1};
    for (int32_t r : rows_chk) {
      for (int32_t n : cols_chk) {
        double acc = 0.0;
        for (int32_t k = 0; k < c.K; ++k) {
          acc += static_cast<double>(bf16_to_f32_host(h_a[static_cast<size_t>(r) * c.K + k])) *
                 static_cast<double>(bf16_to_f32_host(h_b[static_cast<size_t>(n) * c.K + k]));
        }
        const float got = bf16_to_f32_host(o16[static_cast<size_t>(r) * c.N + n]);
        const float tol = std::max(0.05f, 0.015f * std::fabs(static_cast<float>(acc)));
        check_close(c.name, got, static_cast<float>(acc), tol);
      }
    }
  }
}

}  // namespace

int main() {
  void* stream = nullptr;
  const int init_rc = init_qwen4_test_stream("muse_ops", &stream);
  if (init_rc != 0) return (init_rc > 0) ? 0 : 1;

  const LoomExtMuseOps* muse = loom_dev_get_ext_muse();
  const LoomExtQwen4Ops* q4 = loom_dev_get_ext_qwen4();
  if (!muse || !q4) {
    std::fprintf(stderr, "FAIL [muse_ops]: extension table is NULL on GPU backend\n");
    loom_cuda_stream_destroy(stream);
    return 1;
  }
  if (muse->struct_size != sizeof(LoomExtMuseOps) || muse->abi_version != LOOM_KERNEL_ABI_VERSION) {
    std::fprintf(stderr, "FAIL [muse_ops]: ABI mismatch struct_size=%u abi=%u\n",
                 muse->struct_size, muse->abi_version);
    ++g_fail;
  }

  test_nvfp4_embed_lookup(stream, muse);
  test_muse_qkvg_prep(stream, muse, /*is_local=*/true);
  test_muse_qkvg_prep(stream, muse, /*is_local=*/false);
  test_rmsnorm_plus1_add(stream, muse);
  test_rmsnorm_plus1_add_prenorm(stream, muse, q4);
  test_logit_scale_softcap(stream, muse);
  test_gqa_attn_d128_splitk(stream, muse, q4);
  test_nvfp4_linear_0ulp_m_invariance(stream, q4);
  test_nvfp4_w4a16_sk_0ulp(stream, muse);
  test_sm120_w4a4_and_swiglu_quant(stream, muse, q4);
  test_bf16_gemm_m16_sk(stream, muse);

  return finish_qwen4_test_stream("muse_ops", stream);
}
