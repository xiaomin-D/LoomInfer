#include "loom_cpu_ops.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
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

inline float decode_fp8_e4m3(uint8_t b) {
  if (b == 0x7F || b == 0xFF) return 0.0f;
  const uint32_t sgn = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                             : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return sgn ? -mag : mag;
}

uint32_t lcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

// Exercise both v2 dequantization slots directly. With scale 2, byte 0x39
// encodes 2.25 in E4M3 and the pair (2, -10) in biased packed INT4.
bool test_dequant_callbacks(const LoomExtHy4Ops* hy4) {
  constexpr int k = 128;
  const uint16_t scale = f32_to_bf16_rn(2.0f);
  uint16_t fp8[k], packed[k];
  void *src = nullptr, *sc = nullptr, *dst = nullptr;
  const bool ok = cudaMalloc(&src, k) == cudaSuccess && cudaMalloc(&sc, sizeof(scale)) == cudaSuccess &&
      cudaMalloc(&dst, sizeof(fp8)) == cudaSuccess && cudaMemset(src, 0x39, k) == cudaSuccess &&
      cudaMemcpy(sc, &scale, sizeof(scale), cudaMemcpyHostToDevice) == cudaSuccess &&
      hy4->dequant_fp8_block128_to_bf16(nullptr, src, sc, 1, k, dst) == 0 &&
      cudaMemcpy(fp8, dst, sizeof(fp8), cudaMemcpyDeviceToHost) == cudaSuccess &&
      hy4->dequant_int4_g128_to_bf16(nullptr, src, sc, 1, k, dst) == 0 &&
      cudaMemcpy(packed, dst, sizeof(packed), cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(src); cudaFree(sc); cudaFree(dst);
  if (!ok) return false;
  for (int i = 0; i < k; ++i) {
    if (fp8[i] != f32_to_bf16_rn(2.25f) || packed[i] != f32_to_bf16_rn(i % 2 ? -10.0f : 2.0f)) return false;
  }
  return true;
}

bool test_engram_lookup_norm_bf16(const LoomExtHy4Ops* hy4) {
  const int32_t T = 4, H = 16, D = 96;
  uint32_t seed = 42u;
  std::vector<uint16_t> gathered(static_cast<size_t>(T) * H * D);
  std::vector<uint16_t> gamma(static_cast<size_t>(H) * D);
  std::vector<uint8_t> mask(static_cast<size_t>(T) * H);
  for (auto& v : gathered) v = f32_to_bf16_rn((static_cast<float>(lcg(seed) & 0xFFFFu) / 32767.5f - 1.0f) * 3.0f);
  for (auto& v : gamma) v = f32_to_bf16_rn(0.5f + static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f);
  for (size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 5 == 0) ? 0u : 1u;

  void *d_g = nullptr, *d_gm = nullptr, *d_m = nullptr, *d_out = nullptr;
  cudaMalloc(&d_g, gathered.size() * 2);
  cudaMalloc(&d_gm, gamma.size() * 2);
  cudaMalloc(&d_m, mask.size());
  cudaMalloc(&d_out, gathered.size() * 2);
  cudaMemcpy(d_g, gathered.data(), gathered.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_gm, gamma.data(), gamma.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_m, mask.data(), mask.size(), cudaMemcpyHostToDevice);

  const int32_t rc = hy4->engram_lookup_norm_bf16(nullptr, d_g, static_cast<uint8_t*>(d_m), d_gm, T, H, D, d_out);
  cudaDeviceSynchronize();
  std::vector<uint16_t> got(gathered.size());
  cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost);
  cudaFree(d_g); cudaFree(d_gm); cudaFree(d_m); cudaFree(d_out);
  if (rc != 0) return false;

  int bad = 0;
  for (int32_t row = 0; row < T * H; ++row) {
    const int32_t h = row % H;
    const bool live = mask[row] != 0;
    float sum_sq = 0.0f;
    for (int32_t d = 0; d < D; ++d) {
      const float v = live ? bf16_to_f32(gathered[static_cast<size_t>(row) * D + d]) : 0.0f;
      sum_sq += v * v;
    }
    const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + FLT_EPSILON);
    for (int32_t d = 0; d < D; ++d) {
      const float v = live ? bf16_to_f32(gathered[static_cast<size_t>(row) * D + d]) : 0.0f;
      const float exp_v = v * rstd * bf16_to_f32(gamma[static_cast<size_t>(h) * D + d]);
      const float got_v = bf16_to_f32(got[static_cast<size_t>(row) * D + d]);
      if (std::fabs(got_v - exp_v) > 2e-2f) ++bad;
    }
  }
  std::printf("[test_cuda_int4_fp8block] engram_lookup_norm_bf16 bad=%d\n", bad);
  return bad == 0;
}

// Compare every row to its own M=1 result. Odd N covers the final
// unpaired row and K=8192/16384 exercise both long output projections.
bool test_fp8_decode_invariance(const LoomExtHy4Ops* hy4, int32_t k) {
  constexpr int n = 129, max_m = 16;
  uint32_t seed = 6181u;
  std::vector<uint16_t> a(max_m * k), scales(2 * ((k + 127) / 128));
  std::vector<uint8_t> b(n * k);
  for (auto& v : a) v = f32_to_bf16_rn(static_cast<int>(lcg(seed) >> 16) / 32768.0f - 1.0f);
  for (auto& v : scales) v = f32_to_bf16_rn(0.001f + (lcg(seed) >> 16) * 1e-7f);
  for (auto& v : b) {
    v = static_cast<uint8_t>(lcg(seed) >> 24);
    if ((v & 127) == 127) --v;
  }
  uint16_t *da = nullptr, *ds = nullptr;
  float* dy = nullptr;  // Large enough for either output dtype.
  uint8_t* db = nullptr;
  bool ok = cudaMalloc(&da, a.size() * 2) == cudaSuccess &&
            cudaMalloc(&ds, scales.size() * 2) == cudaSuccess &&
            cudaMalloc(&db, b.size()) == cudaSuccess && cudaMalloc(&dy, max_m * n * sizeof(float)) == cudaSuccess &&
            cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(ds, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice) == cudaSuccess;
  // With no dequant scratch, M=9..16 runs an eight-row tile and a tail.
  for (bool f32 : {false, true}) {
    const size_t row_bytes = n * (f32 ? sizeof(float) : sizeof(uint16_t));
    std::vector<uint8_t> ref(max_m * row_bytes), actual(max_m * row_bytes);
    auto run = [&](int start, int m, uint8_t* host) {
      const int rc = f32
          ? hy4->gemm_fp8_block128_f32out(nullptr, da + start * k, db, ds, m, n, k, 1.0f, 0.0f, dy, nullptr)
          : hy4->gemm_fp8_block128_bf16(nullptr, da + start * k, db, ds, nullptr, m, n, k, 1.0f, 0.0f, dy, nullptr);
      return rc == 0 && cudaMemcpy(host, dy, m * row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    for (int t = 0; t < max_m && ok; ++t) ok = run(t, 1, ref.data() + t * row_bytes);
    for (int m = 2; m <= max_m && ok; ++m) {
      ok = run(0, m, actual.data()) && std::memcmp(actual.data(), ref.data(), m * row_bytes) == 0;
      if (!ok) std::fprintf(stderr, "FP8 scratch-free %s mismatch M=%d K=%d\n", f32 ? "F32" : "BF16", m, k);
    }
  }
  cudaFree(da); cudaFree(db); cudaFree(ds); cudaFree(dy);
  std::printf("[test_cuda_int4_fp8block] M=1..16 BF16/F32 K=%d exact=%d\n", k, static_cast<int>(ok));
  return ok;
}

bool test_fp8_block128(const LoomExtHy4Ops* hy4) {
  const int32_t M_max = 16, N = 256, K = 384;
  const int32_t sN = (N + 127) / 128, sK = (K + 127) / 128;
  uint32_t seed = 777u;
  std::vector<uint16_t> h_a(static_cast<size_t>(M_max) * K);
  std::vector<uint8_t> h_b(static_cast<size_t>(N) * K);
  std::vector<uint16_t> h_s(static_cast<size_t>(sN) * sK);
  for (auto& v : h_a) v = f32_to_bf16_rn((static_cast<float>(lcg(seed) & 0xFFFFu) / 32767.5f - 1.0f) * 2.0f);
  for (auto& v : h_b) {
    uint8_t byte = static_cast<uint8_t>(lcg(seed) & 0xFFu);
    if ((byte & 0x7Fu) == 0x7Fu) byte = 0x7Eu;
    v = byte;
  }
  for (auto& v : h_s) v = f32_to_bf16_rn(0.0005f + 0.003f * (static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f));

  void *d_a = nullptr, *d_b = nullptr, *d_s = nullptr, *d_out_m1 = nullptr, *d_out_m8 = nullptr;
  void *d_out_m16 = nullptr, *d_scratch = nullptr;
  cudaMalloc(&d_a, h_a.size() * 2);
  cudaMalloc(&d_b, h_b.size());
  cudaMalloc(&d_s, h_s.size() * 2);
  cudaMalloc(&d_out_m1, N * 2);
  cudaMalloc(&d_out_m8, 8 * N * 2);
  cudaMalloc(&d_out_m16, M_max * N * 2);
  cudaMalloc(&d_scratch, static_cast<size_t>(N) * K * 2);
  cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice);

  int32_t rc = 0;
  rc |= hy4->gemm_fp8_block128_bf16(nullptr, d_a, d_b, d_s, nullptr, 1, N, K, 1.0f, 0.0f, d_out_m1, nullptr);
  rc |= hy4->gemm_fp8_block128_bf16(nullptr, d_a, d_b, d_s, nullptr, 8, N, K, 1.0f, 0.0f, d_out_m8, nullptr);
  rc |= hy4->gemm_fp8_block128_bf16(nullptr, d_a, d_b, d_s, nullptr, M_max, N, K, 1.0f, 0.0f, d_out_m16, d_scratch);
  cudaDeviceSynchronize();

  std::vector<uint16_t> out_m1(N), out_m8(8 * N), out_m16(M_max * N);
  cudaMemcpy(out_m1.data(), d_out_m1, N * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_m8.data(), d_out_m8, 8 * N * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(out_m16.data(), d_out_m16, M_max * N * 2, cudaMemcpyDeviceToHost);

  /* 0-ULP bit-invariance check between M=1 and row 0 of M=8 */
  int m1_vs_m8_diff = 0;
  for (int32_t n = 0; n < N; ++n) {
    if (out_m1[n] != out_m8[n]) ++m1_vs_m8_diff;
  }

  /* Reference check for M=8 and M=16 */
  double max_err8 = 0.0, max_err16 = 0.0;
  for (int32_t m = 0; m < M_max; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        const double av = bf16_to_f32(h_a[static_cast<size_t>(m) * K + k]);
        const double bv = decode_fp8_e4m3(h_b[static_cast<size_t>(n) * K + k]);
        const double sv = bf16_to_f32(h_s[static_cast<size_t>(n >> 7) * sK + (k >> 7)]);
        acc += av * bv * sv;
      }
      if (m < 8) {
        max_err8 = std::fmax(max_err8, std::fabs(bf16_to_f32(out_m8[static_cast<size_t>(m) * N + n]) - acc));
      }
      max_err16 = std::fmax(max_err16, std::fabs(bf16_to_f32(out_m16[static_cast<size_t>(m) * N + n]) - acc));
    }
  }

  cudaFree(d_a); cudaFree(d_b); cudaFree(d_s);
  cudaFree(d_out_m1); cudaFree(d_out_m8); cudaFree(d_out_m16); cudaFree(d_scratch);
  std::printf("[test_cuda_int4_fp8block] fp8_block128 rc=%d m1_vs_m8_diff=%d err8=%.3e err16=%.3e\n",
              rc, m1_vs_m8_diff, max_err8, max_err16);
  return (rc == 0) && (m1_vs_m8_diff == 0) && (max_err8 < 0.25) && (max_err16 < 0.35);
}

bool test_int4_gemm_and_moe_parity(const LoomExtHy4Ops* hy4) {
  /* Part A: K=128 (DFly2.1 logit_correction.out_proj shape) + beta=1.0f F32 accumulate */
  uint32_t seed = 9001u;
  const int32_t M_lc = 3, N_lc = 512, K_lc = 128;
  std::vector<uint16_t> h_a_lc(M_lc * K_lc);
  std::vector<uint32_t> h_b_lc(N_lc * (K_lc / 8));
  std::vector<uint16_t> h_s_lc(N_lc);
  std::vector<float> h_base_lc(M_lc * N_lc);
  for (auto& v : h_a_lc) v = f32_to_bf16_rn((static_cast<float>(lcg(seed) & 0xFFFFu) / 32767.5f - 1.0f));
  for (auto& v : h_b_lc) v = lcg(seed);
  for (auto& v : h_s_lc) v = f32_to_bf16_rn(0.01f + 0.02f * (static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f));
  for (auto& v : h_base_lc) v = (static_cast<float>(lcg(seed) & 0xFFFFu) / 32767.5f - 1.0f) * 4.0f;

  void *d_a = nullptr, *d_b = nullptr, *d_s = nullptr;
  float *d_out_f32 = nullptr;
  cudaMalloc(&d_a, h_a_lc.size() * 2);
  cudaMalloc(&d_b, h_b_lc.size() * 4);
  cudaMalloc(&d_s, h_s_lc.size() * 2);
  cudaMalloc(&d_out_f32, h_base_lc.size() * 4);
  cudaMemcpy(d_a, h_a_lc.data(), h_a_lc.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b_lc.data(), h_b_lc.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_s, h_s_lc.data(), h_s_lc.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_out_f32, h_base_lc.data(), h_base_lc.size() * 4, cudaMemcpyHostToDevice);

  int32_t rc = hy4->int4_g128_gemm_f32out(nullptr, d_a, d_b, d_s, M_lc, N_lc, K_lc,
                                          /*emulate_w4a8=*/false, 1.0f, 1.0f, d_out_f32, nullptr);
  cudaDeviceSynchronize();
  std::vector<float> got_lc(h_base_lc.size());
  cudaMemcpy(got_lc.data(), d_out_f32, got_lc.size() * 4, cudaMemcpyDeviceToHost);
  cudaFree(d_a); cudaFree(d_b); cudaFree(d_s); cudaFree(d_out_f32);

  double max_lc_err = 0.0;
  for (int32_t m = 0; m < M_lc; ++m) {
    for (int32_t n = 0; n < N_lc; ++n) {
      double acc = 0.0;
      const double ws = bf16_to_f32(h_s_lc[n]);
      for (int32_t w = 0; w < 16; ++w) {
        const uint32_t word = h_b_lc[static_cast<size_t>(n) * 16 + w];
        for (int j = 0; j < 8; ++j) {
          const double wv = static_cast<double>(static_cast<int32_t>((word >> (4 * j)) & 0xFu) - 8);
          acc += static_cast<double>(bf16_to_f32(h_a_lc[static_cast<size_t>(m) * K_lc + w * 8 + j])) * wv;
        }
      }
      const double exp_v = static_cast<double>(h_base_lc[static_cast<size_t>(m) * N_lc + n]) + acc * ws;
      max_lc_err = std::fmax(max_lc_err, std::fabs(static_cast<double>(got_lc[static_cast<size_t>(m) * N_lc + n]) - exp_v));
    }
  }
  std::printf("[test_cuda_int4_fp8block] int4_k128_f32out_beta1 rc=%d max_err=%.3e\n", rc, max_lc_err);
  if (rc != 0 || max_lc_err > 1e-4) return false;

  /* Part B: Full GPU vs CPU INT4-g128 Decode MoE Cross-Tier Parity + M=1 vs M=8 Bit-Invariance! */
  const int32_t D = 1536, I = 1536, M = 8, E = 2;
  std::vector<uint16_t> h_x(static_cast<size_t>(M) * D);
  for (auto& v : h_x) v = f32_to_bf16_rn((static_cast<float>(lcg(seed) & 0xFFFFu) / 32767.5f - 1.0f) * 1.5f);

  std::vector<std::vector<uint32_t>> gw(E), uw(E), dw(E);
  std::vector<std::vector<uint16_t>> gs(E), us(E), ds(E);
  void *d_gw[2], *d_gs[2], *d_uw[2], *d_us[2], *d_dw[2], *d_ds[2];
  for (int e = 0; e < E; ++e) {
    gw[e].resize(I * (D / 8)); uw[e].resize(I * (D / 8)); dw[e].resize(D * (I / 8));
    gs[e].resize(I * (D / 128)); us[e].resize(I * (D / 128)); ds[e].resize(D * (I / 128));
    for (auto& v : gw[e]) v = lcg(seed);
    for (auto& v : uw[e]) v = lcg(seed);
    for (auto& v : dw[e]) v = lcg(seed);
    for (auto& v : gs[e]) v = f32_to_bf16_rn(0.01f + 0.02f * (static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f));
    for (auto& v : us[e]) v = f32_to_bf16_rn(0.01f + 0.02f * (static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f));
    for (auto& v : ds[e]) v = f32_to_bf16_rn(0.01f + 0.02f * (static_cast<float>(lcg(seed) & 0xFFFFu) / 65535.0f));
    cudaMalloc(&d_gw[e], gw[e].size() * 4); cudaMemcpy(d_gw[e], gw[e].data(), gw[e].size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_gs[e], gs[e].size() * 2); cudaMemcpy(d_gs[e], gs[e].data(), gs[e].size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_uw[e], uw[e].size() * 4); cudaMemcpy(d_uw[e], uw[e].data(), uw[e].size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_us[e], us[e].size() * 2); cudaMemcpy(d_us[e], us[e].data(), us[e].size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_dw[e], dw[e].size() * 4); cudaMemcpy(d_dw[e], dw[e].data(), dw[e].size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ds[e], ds[e].size() * 2); cudaMemcpy(d_ds[e], ds[e].data(), ds[e].size() * 2, cudaMemcpyHostToDevice);
  }

  void *d_x = nullptr, *d_sx = nullptr, *d_smid = nullptr, *d_sdn = nullptr;
  float *d_xsc = nullptr, *d_msc = nullptr;
  double *d_acc_m1 = nullptr, *d_acc_m8 = nullptr;
  cudaMalloc(&d_x, h_x.size() * 2);
  cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&d_sx, static_cast<size_t>(M) * D * 2);
  cudaMalloc(&d_xsc, static_cast<size_t>(M) * 4);
  cudaMalloc(&d_smid, static_cast<size_t>(E * M) * I * 2);
  cudaMalloc(&d_msc, static_cast<size_t>(E * M) * 4);
  cudaMalloc(&d_sdn, static_cast<size_t>(E * M) * D * 2);
  cudaMalloc(&d_acc_m1, static_cast<size_t>(D) * 8);
  cudaMalloc(&d_acc_m8, static_cast<size_t>(M) * D * 8);

  /* Run M=8 on GPU */
  LoomInt4DecodeExpertDesc ex8[2];
  std::vector<int32_t> r2t8;
  std::vector<float> rw8;
  for (int e = 0; e < E; ++e) {
    ex8[e] = {d_gw[e], d_gs[e], d_uw[e], d_us[e], d_dw[e], d_ds[e], e * M, M};
    for (int m = 0; m < M; ++m) {
      r2t8.push_back(m);
      rw8.push_back(0.4f + 0.15f * static_cast<float>(e));
    }
  }
  LoomInt4DecodeMoeDesc desc8{};
  desc8.x_lat_bf16 = d_x;
  desc8.h_experts = ex8;
  desc8.num_experts = E;
  desc8.h_row_to_tok = r2t8.data();
  desc8.h_row_weights = rw8.data();
  desc8.total_rows = E * M;
  desc8.num_tokens = M;
  desc8.hidden_dim = D;
  desc8.inter_dim = I;
  desc8.swiglu_limit = 10.0f;
  desc8.emulate_w4a8 = true;
  desc8.scratch_x_bf16 = d_sx;
  desc8.scratch_x_scales_f32 = d_xsc;
  desc8.scratch_mid_bf16 = d_smid;
  desc8.scratch_mid_scales_f32 = d_msc;
  desc8.scratch_down_bf16 = d_sdn;
  desc8.out_acc_f64 = d_acc_m8;
  rc = hy4->int4_g128_decode_moe_set_f64(nullptr, &desc8);

  /* Run M=1 (token 0 only) on GPU -> must be 0-ULP BIT-IDENTICAL to row 0 of M=8! */
  LoomInt4DecodeExpertDesc ex1[2];
  int32_t r2t1[2] = {0, 0};
  float rw1[2] = {0.4f, 0.55f};
  for (int e = 0; e < E; ++e) {
    ex1[e] = {d_gw[e], d_gs[e], d_uw[e], d_us[e], d_dw[e], d_ds[e], e, 1};
  }
  LoomInt4DecodeMoeDesc desc1 = desc8;
  desc1.h_experts = ex1;
  desc1.h_row_to_tok = r2t1;
  desc1.h_row_weights = rw1;
  desc1.total_rows = E;
  desc1.num_tokens = 1;
  desc1.out_acc_f64 = d_acc_m1;
  rc |= hy4->int4_g128_decode_moe_set_f64(nullptr, &desc1);
  if (cudaDeviceSynchronize() != cudaSuccess) return false;

  std::vector<double> gpu_m1(D), gpu_m8(M * D);
  if (cudaMemcpy(gpu_m1.data(), d_acc_m1, D * 8, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(gpu_m8.data(), d_acc_m8, M * D * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }

  int m1_vs_m8_f64_diff = 0;
  for (int d = 0; d < D; ++d) {
    if (!std::isfinite(gpu_m1[d]) || !std::isfinite(gpu_m8[d]) || gpu_m1[d] != gpu_m8[d]) ++m1_vs_m8_f64_diff;
  }

  // After warming the SiLU LUT, capture both larger tiers with inactive
  // descriptors and reversed expert order. Replay must use the captured
  // metadata even after the host vector goes out of scope.
  std::vector<double> wide_out(M * D);
  cudaStream_t capture_stream = nullptr;
  if (cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  bool graph_ok = true;
  for (int count : {48, 96}) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    {
      std::vector<LoomInt4DecodeExpertDesc> padded(count);
      padded.front() = ex8[1];
      padded.back() = ex8[0];
      auto wide = desc8;
      wide.h_experts = padded.data();
      wide.num_experts = count;
      if (cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        graph_ok = false;
        break;
      }
      graph_ok = hy4->int4_g128_decode_moe_set_f64(capture_stream, &wide) == 0 &&
                 hy4->int4_g128_decode_moe_f64(capture_stream, &wide) == 0;
      if (cudaStreamEndCapture(capture_stream, &graph) != cudaSuccess) graph_ok = false;
    }
    graph_ok = graph_ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
               cudaGraphLaunch(exec, capture_stream) == cudaSuccess &&
               cudaStreamSynchronize(capture_stream) == cudaSuccess &&
               cudaMemcpy(wide_out.data(), d_acc_m8, wide_out.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    for (size_t i = 0; graph_ok && i < wide_out.size(); ++i) {
      graph_ok = wide_out[i] == 2.0 * gpu_m8[i];
    }
    if (!graph_ok) break;
  }
  cudaStreamDestroy(capture_stream);
  if (!graph_ok) return false;
  // Set mode also clears empty tokens beyond the last active row.
  auto sparse = desc1;
  sparse.num_tokens = M;
  sparse.out_acc_f64 = d_acc_m8;
  if (hy4->int4_g128_decode_moe_set_f64(nullptr, &sparse) != 0 ||
      cudaMemcpy(wide_out.data(), d_acc_m8, wide_out.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  for (size_t i = 0; i < wide_out.size(); ++i) {
    if (wide_out[i] != (i < D ? gpu_m1[i] : 0.0)) return false;
  }

  // Exercise every expert occupancy and both wave partials. Token IDs
  // descend so the producer cannot use row_start as an input token.
  uint32_t* counts = nullptr;
  if (cudaMalloc(&counts, LOOM_HY4_INT4_COMPLETION_COUNT * sizeof(uint32_t)) != cudaSuccess) return false;
  auto empty = desc8;
  empty.total_rows = 0;
  if (hy4->int4_g128_decode_layer_f64(nullptr, &empty, true, counts, 0) != -1 ||
      hy4->int4_g128_decode_layer_f64(nullptr, &desc8, true, counts, desc8.total_rows) != -1) return false;
  for (int m = 1; m <= M; ++m) {
    auto batch = desc8;
    LoomInt4DecodeExpertDesc ex[] = {ex8[0], ex8[1]};
    ex[0].m_e = ex[1].m_e = m;
    ex[1].row_start = m;
    int32_t tokens[2 * M];
    float weights[2 * M];
    for (int i = 0; i < 2 * m; ++i) {
      tokens[i] = M - 1 - i % m;
      weights[i] = i < m ? rw8[0] : rw8[M];
    }
    batch.h_experts = ex;
    batch.h_row_to_tok = tokens;
    batch.h_row_weights = weights;
    batch.total_rows = 2 * m;
    if (hy4->int4_g128_decode_layer_f64(nullptr, &batch, true, counts, m) != 0 ||
        cudaMemcpy(wide_out.data(), d_acc_m8, wide_out.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    for (size_t i = 0; i < wide_out.size(); ++i) {
      if (wide_out[i] != (i < static_cast<size_t>(M - m) * D ? 0.0 : gpu_m8[i])) return false;
    }
  }
  // Cancellation makes a regrouped eight-expert sum observably different.
  // Reference two four-expert calls, then combine both into one wave.
  {
    LoomInt4DecodeExpertDesc repeated[8];
    int32_t tokens[8]{};
    float weights[] = {1.f, 0.f, 0.f, 0.f, -1.f, 0x1p-70f, 0.f, 0.f};
    for (int i = 0; i < 8; ++i) {
      repeated[i] = ex1[0];
      repeated[i].row_start = i;
    }
    auto wave = sparse;
    wave.h_experts = repeated;
    wave.h_row_to_tok = tokens;
    wave.h_row_weights = weights;
    wave.num_experts = wave.total_rows = 4;
    std::vector<double> ref(D), actual(D);
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &wave) != 0) return false;
    wave.h_row_weights = weights + 4;
    if (hy4->int4_g128_decode_moe_f64(nullptr, &wave) != 0 ||
        cudaMemcpy(ref.data(), d_acc_m8, D * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    wave.h_row_weights = weights;
    wave.num_experts = wave.total_rows = 8;
    if (hy4->int4_g128_decode_layer_f64(nullptr, &wave, true, counts, 4) != 0 ||
        cudaMemcpy(actual.data(), d_acc_m8, D * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        actual != ref) return false;
  }
  // A sparse first group must prepare even the tokens first seen by a
  // later group. Two groups capture 1 input quantizer + 2 * 3 kernels.
  if (cudaMemset(d_sx, 0xff, h_x.size() * 2) != cudaSuccess ||
      cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  for (int count : {16, 48, 96}) {
    std::vector<LoomInt4DecodeExpertDesc> padded(count);
    padded.front() = ex8[1];
    padded.back() = ex8[0];
    auto wide = desc8;
    wide.h_experts = padded.data();
    wide.num_experts = count;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    graph_ok = hy4->int4_g128_decode_layer_f64(capture_stream, &sparse, true, counts, 0) == 0 &&
               hy4->int4_g128_decode_layer_f64(capture_stream, &wide, false, counts, 0) == 0;
    if (cudaStreamEndCapture(capture_stream, &graph) != cudaSuccess) return false;
    size_t nodes = 0;
    graph_ok = graph_ok && cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 7 &&
               cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
               cudaGraphLaunch(exec, capture_stream) == cudaSuccess &&
               cudaGraphLaunch(exec, capture_stream) == cudaSuccess &&
               cudaStreamSynchronize(capture_stream) == cudaSuccess &&
               cudaMemcpy(wide_out.data(), d_acc_m8, wide_out.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    for (size_t i = 0; graph_ok && i < wide_out.size(); ++i) {
      graph_ok = wide_out[i] == gpu_m8[i] + (i < D ? gpu_m1[i] : 0.0);
    }
    if (!graph_ok) break;
  }
  cudaStreamDestroy(capture_stream);
  cudaFree(counts);
  if (!graph_ok) return false;

  /* Run exact same M=8 workload on CPU (AVX-512-BF16 / scalar) + FP64 reduce -> cross-tier 0-ULP parity! */
  LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 4, 500);
  std::vector<float> cpu_outs(static_cast<size_t>(E * M) * D, 0.0f);
  std::vector<double> cpu_acc(static_cast<size_t>(M) * D, 0.0);
  LoomCpuInt4RoutedExpertTask ctasks[2];
  for (int e = 0; e < E; ++e) {
    ctasks[e] = {gw[e].data(), gs[e].data(), uw[e].data(), us[e].data(), dw[e].data(), ds[e].data(),
                 h_x.data(), nullptr, cpu_outs.data() + static_cast<size_t>(e * M) * D,
                 M, D, I, 10.0f, false, true};
  }
  LoomCpuRoutedReduceDesc rdesc{cpu_outs.data(), r2t8.data(), rw8.data(), static_cast<uint32_t>(E * M), M, D, cpu_acc.data()};
  rc |= loom_cpu_begin_int4_routed_moe_experts(pool, ctasks, E, &rdesc);
  rc |= loom_cpu_wait_int4_routed_moe_experts(pool);
  loom_cpu_pool_destroy(pool);

  double max_cpu_gpu_diff = 0.0;
  int nonfinite_cnt = 0;
  for (size_t i = 0; i < cpu_acc.size(); ++i) {
    if (!std::isfinite(cpu_acc[i]) || !std::isfinite(gpu_m8[i])) {
      ++nonfinite_cnt;
    } else {
      max_cpu_gpu_diff = std::fmax(max_cpu_gpu_diff, std::fabs(cpu_acc[i] - gpu_m8[i]));
    }
  }

  /* Validate strict descriptor bounds rejection (OOB row_start, overlapping ranges, INT32_MAX tok). */
  bool validation_ok = true;
  {
    LoomInt4DecodeExpertDesc bad_oob = ex1[0];
    bad_oob.row_start = 1;
    bad_oob.m_e = 1;
    LoomInt4DecodeMoeDesc bad_desc = desc1;
    bad_desc.h_experts = &bad_oob;
    bad_desc.num_experts = 1;
    bad_desc.total_rows = 1;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &bad_desc) == 0) validation_ok = false;

    LoomInt4DecodeExpertDesc bad_overlap[2] = {ex1[0], ex1[1]};
    bad_overlap[0].row_start = 0; bad_overlap[0].m_e = 1;
    bad_overlap[1].row_start = 0; bad_overlap[1].m_e = 1;
    bad_desc = desc1;
    bad_desc.h_experts = bad_overlap;
    bad_desc.num_experts = 2;
    bad_desc.total_rows = 2;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &bad_desc) == 0) validation_ok = false;

    int32_t outside_extent[2] = {desc1.num_tokens, 0};
    bad_desc = desc1;
    bad_desc.h_row_to_tok = outside_extent;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &bad_desc) == 0 ||
        hy4->int4_g128_decode_moe_f64(nullptr, &bad_desc) == 0) validation_ok = false;

    int32_t bad_tok[2] = {INT32_MAX, 0};
    bad_desc = desc1;
    bad_desc.h_row_to_tok = bad_tok;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &bad_desc) == 0) validation_ok = false;

    /* Empty-set fast path must still reject null out_acc_f64 when zero_init && num_tokens > 0. */
    LoomInt4DecodeMoeDesc empty_desc = desc1;
    empty_desc.num_experts = 0;
    empty_desc.total_rows = 0;
    empty_desc.num_tokens = 1;
    empty_desc.out_acc_f64 = nullptr;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &empty_desc) == 0) validation_ok = false;
    if (hy4->int4_g128_decode_moe_f64(nullptr, &empty_desc) != 0) validation_ok = false;
    empty_desc.num_tokens = 0;
    if (hy4->int4_g128_decode_moe_set_f64(nullptr, &empty_desc) != 0) validation_ok = false;
  }

  /* Validate concurrent non-blocking streams for Int4ActScratch (zero cross-stream scratch race). */
  bool stream_ok = true;
  {
    cudaStream_t stA = nullptr, stB = nullptr;
    if (cudaStreamCreateWithFlags(&stA, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stB, cudaStreamNonBlocking) != cudaSuccess) {
      stream_ok = false;
    } else {
      constexpr int reps = 8;
      const size_t row_bytes = I * sizeof(uint16_t);
      uint16_t *d_outA = nullptr, *d_outB = nullptr;
      std::vector<uint16_t> refA(I), refB(I), outA(reps * I), outB(reps * I);
      auto run = [&](cudaStream_t stream, int row, uint16_t* out) {
        const auto* x = static_cast<const uint16_t*>(d_x) + row * D;
        return hy4->int4_g128_gemm_bf16(stream, x, d_gw[0], d_gs[0], 1, I, D, true,
                                         1.0f, 0.0f, out, nullptr) == 0;
      };
      // Synchronizing each reference separately also primes each stream's lazy scratch.
      stream_ok = cudaMalloc(&d_outA, reps * row_bytes) == cudaSuccess &&
                  cudaMalloc(&d_outB, reps * row_bytes) == cudaSuccess &&
                  run(stA, 0, d_outA) && cudaStreamSynchronize(stA) == cudaSuccess &&
                  cudaMemcpy(refA.data(), d_outA, row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  run(stB, 1, d_outB) && cudaStreamSynchronize(stB) == cudaSuccess &&
                  cudaMemcpy(refB.data(), d_outB, row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  refA != refB &&
                  cudaMemsetAsync(d_outA, 0xff, reps * row_bytes, stA) == cudaSuccess &&
                  cudaMemsetAsync(d_outB, 0xff, reps * row_bytes, stB) == cudaSuccess;
      // Preserve every result so a subsequent good launch cannot hide a race.
      for (int rep = 0; rep < reps && stream_ok; ++rep) {
        stream_ok = run(stA, 0, d_outA + rep * I) && run(stB, 1, d_outB + rep * I);
      }
      stream_ok = stream_ok && cudaStreamSynchronize(stA) == cudaSuccess &&
                  cudaStreamSynchronize(stB) == cudaSuccess &&
                  cudaMemcpy(outA.data(), d_outA, reps * row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(outB.data(), d_outB, reps * row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
      for (int rep = 0; rep < reps && stream_ok; ++rep) {
        const bool exactA = std::memcmp(refA.data(), outA.data() + rep * I, row_bytes) == 0;
        const bool exactB = std::memcmp(refB.data(), outB.data() + rep * I, row_bytes) == 0;
        stream_ok = exactA && exactB;
        if (!stream_ok) std::fprintf(stderr, "INT4 stream mismatch rep=%d exactA=%d exactB=%d\n", rep, exactA, exactB);
      }
      cudaFree(d_outA);
      cudaFree(d_outB);
    }
    if (stA) cudaStreamDestroy(stA);
    if (stB) cudaStreamDestroy(stB);
  }

  for (int e = 0; e < E; ++e) {
    cudaFree(d_gw[e]); cudaFree(d_gs[e]);
    cudaFree(d_uw[e]); cudaFree(d_us[e]);
    cudaFree(d_dw[e]); cudaFree(d_ds[e]);
  }
  cudaFree(d_x); cudaFree(d_sx); cudaFree(d_xsc);
  cudaFree(d_smid); cudaFree(d_msc); cudaFree(d_sdn);
  cudaFree(d_acc_m1); cudaFree(d_acc_m8);

  std::printf("[test_cuda_int4_fp8block] int4_moe rc=%d m1_vs_m8_f64_diff=%d nonfinite=%d max_cpu_gpu_diff=%.3e val=%d st=%d\n",
              rc, m1_vs_m8_f64_diff, nonfinite_cnt, max_cpu_gpu_diff, static_cast<int>(validation_ok), static_cast<int>(stream_ok));
  return (rc == 0) && (m1_vs_m8_f64_diff == 0) && (nonfinite_cnt == 0) &&
         (max_cpu_gpu_diff == 0.0) && validation_ok && stream_ok;
}

}  // namespace

int main() {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_cuda_int4_fp8block: No CUDA GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_cuda_int4_fp8block: No CUDA GPU available; skipping INT4/FP8 GPU tests.\n");
    return 0;
  }
  const LoomExtHy4Ops* hy4 = loom_dev_get_ext_hy4();
  if (!hy4 || hy4->struct_size < sizeof(LoomExtHy4Ops) ||
      !hy4->engram_lookup_norm_bf16 || !hy4->gemm_fp8_block128_bf16 || !hy4->gemm_fp8_block128_f32out ||
      !hy4->dequant_fp8_block128_to_bf16 || !hy4->dequant_int4_g128_to_bf16 ||
      !hy4->int4_g128_gemm_bf16 || !hy4->int4_g128_gemm_f32out || !hy4->int4_g128_decode_moe_f64 ||
      !hy4->int4_g128_decode_moe_set_f64 || !hy4->int4_g128_decode_layer_f64) {
    std::fprintf(stderr, "FAIL: incomplete Hy4.1 extension table\n");
    return 1;
  }
  bool ok = true;
  ok &= test_dequant_callbacks(hy4);
  ok &= test_engram_lookup_norm_bf16(hy4);
  ok &= test_fp8_block128(hy4);
  for (int k : {1024, 3072, 8192, 16384}) ok &= test_fp8_decode_invariance(hy4, k);
  ok &= test_int4_gemm_and_moe_parity(hy4);
  loom_cuda_release_scratch();
  if (!ok) return 1;
  std::printf("[test_cuda_int4_fp8block] ALL PASS\n");
  return 0;
}
