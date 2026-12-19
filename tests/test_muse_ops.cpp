#include "loom_device_ops.h"
#include "loom_ext_muse.h"
#include "loom_ext_qwen4.h"
#include "qwen4_ops_test_common.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
}

void test_logit_scale_softcap(void* stream, const LoomExtMuseOps* muse) {
  constexpr int32_t rows = 4;
  constexpr int32_t vocab = 513;  // non-power-of-two tail check
  constexpr float mult = 0.015625f;
  constexpr float cap = 30.0f;

  std::vector<float> h_in(static_cast<size_t>(rows) * vocab);
  for (size_t i = 0; i < h_in.size(); ++i) {
    if (i % 97 == 0) h_in[i] = 15000.0f;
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
    const double scaled = static_cast<double>(h_in[i]) * static_cast<double>(mult);
    const double capped = static_cast<double>(cap) * std::tanh(scaled / static_cast<double>(cap));
    check_close("logit_softcap", got_cap[i], static_cast<float>(capped), 1e-4f);
    check_close("logit_nocap", got_nocap[i], static_cast<float>(scaled), 1e-4f);
  }
}

void test_nvfp4_linear_0ulp_m_invariance(void* stream, const LoomExtQwen4Ops* q4) {
  constexpr int32_t N = 4096;
  constexpr int32_t K = 4096;
  constexpr int32_t M_BIG = 16;
  constexpr float scale2 = 0.0078125f;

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

  DevBuf d_a, d_bw, d_bsf, d_bf16_m1, d_bf16_m16, d_f32_m1, d_f32_m16;
  d_a.upload(h_a.data(), h_a.size() * sizeof(uint16_t));
  d_bw.upload(h_bw.data(), h_bw.size());
  d_bsf.upload(h_bsf.data(), h_bsf.size());
  d_bf16_m1.alloc(static_cast<size_t>(N) * sizeof(uint16_t));
  d_bf16_m16.alloc(static_cast<size_t>(M_BIG) * N * sizeof(uint16_t));
  d_f32_m1.alloc(static_cast<size_t>(N) * sizeof(float));
  d_f32_m16.alloc(static_cast<size_t>(M_BIG) * N * sizeof(float));

  if (q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 1, N, K, d_bf16_m1.ptr) != 0 ||
      q4->nvfp4_linear_bf16(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, M_BIG, N, K, d_bf16_m16.ptr) != 0 ||
      q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, 1, N, K,
                              static_cast<float*>(d_f32_m1.ptr)) != 0 ||
      q4->nvfp4_linear_f32out(stream, d_a.ptr, d_bw.ptr, d_bsf.ptr, scale2, M_BIG, N, K,
                              static_cast<float*>(d_f32_m16.ptr)) != 0 ||
      loom_cuda_stream_sync(stream) != 0) {
    std::fprintf(stderr, "FAIL [nvfp4_linear_0ulp]: launch/sync failed\n");
    ++g_fail;
    return;
  }

  std::vector<uint16_t> bf16_m1(N), bf16_m16(static_cast<size_t>(M_BIG) * N);
  std::vector<float> f32_m1(N), f32_m16(static_cast<size_t>(M_BIG) * N);
  d2h(stream, d_bf16_m1, bf16_m1.data(), bf16_m1.size() * sizeof(uint16_t));
  d2h(stream, d_bf16_m16, bf16_m16.data(), bf16_m16.size() * sizeof(uint16_t));
  d2h(stream, d_f32_m1, f32_m1.data(), f32_m1.size() * sizeof(float));
  d2h(stream, d_f32_m16, f32_m16.data(), f32_m16.size() * sizeof(float));

  int bf16_mismatches = 0;
  int f32_mismatches = 0;
  for (int32_t n = 0; n < N; ++n) {
    if (bf16_m1[n] != bf16_m16[n]) ++bf16_mismatches;
    if (f32_to_u32(f32_m1[n]) != f32_to_u32(f32_m16[n])) ++f32_mismatches;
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
  test_logit_scale_softcap(stream, muse);
  test_nvfp4_linear_0ulp_m_invariance(stream, q4);

  return finish_qwen4_test_stream("muse_ops", stream);
}
