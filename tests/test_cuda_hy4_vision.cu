#include "loom_device_ops.h"
#include "loom_ext_hy4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint32_t lcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

float rand_f32(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
  const float u = static_cast<float>(lcg(s) & 0xFFFFu) / 65535.0f;
  return lo + u * (hi - lo);
}

bool check_close(const std::vector<uint16_t>& got,
                 const std::vector<float>& ref,
                 float abs_tol,
                 float rel_tol,
                 const char* name) {
  if (got.size() != ref.size()) {
    std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
    return false;
  }
  float max_err = 0.0f;
  size_t worst = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = bf16_to_f32(got[i]);
    const float r = ref[i];
    const float err = std::fabs(g - r);
    const float tol = abs_tol + rel_tol * std::fabs(r);
    if (err > max_err) {
      max_err = err;
      worst = i;
    }
    if (!std::isfinite(g) || err > tol) {
      std::fprintf(stderr, "FAIL %s at [%zu]: got=%f ref=%f err=%f tol=%f\n",
                   name, i, g, r, err, tol);
      return false;
    }
  }
  std::printf("  ok %-36s (max_err=%.5f at %zu)\n", name, max_err, worst);
  return true;
}

bool test_vit_pos_embed_bilinear(const LoomExtHy4Ops* hy4) {
  const int32_t E = 16, gh = 6, gw = 10, D = 128;
  uint32_t seed = 101u;
  std::vector<uint16_t> patches(static_cast<size_t>(gh) * gw * D);
  std::vector<uint16_t> table(static_cast<size_t>(E) * E * D);
  for (auto& v : patches) v = f32_to_bf16_rn(rand_f32(seed, -2.0f, 2.0f));
  for (auto& v : table) v = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));

  std::vector<float> ref(patches.size());
  const double sh = static_cast<double>(E) / (static_cast<double>(gh) + 0.1);
  const double sw = static_cast<double>(E) / (static_cast<double>(gw) + 0.1);
  for (int32_t r = 0; r < gh; ++r) {
    double sy = std::max(0.0, sh * (r + 0.5) - 0.5);
    int32_t y0 = static_cast<int32_t>(std::floor(sy));
    int32_t y1 = y0 + 1;
    float wy = static_cast<float>(sy - y0);
    if (y0 >= E - 1) { y0 = y1 = E - 1; wy = 0.0f; }
    for (int32_t c = 0; c < gw; ++c) {
      double sx = std::max(0.0, sw * (c + 0.5) - 0.5);
      int32_t x0 = static_cast<int32_t>(std::floor(sx));
      int32_t x1 = x0 + 1;
      float wx = static_cast<float>(sx - x0);
      if (x0 >= E - 1) { x0 = x1 = E - 1; wx = 0.0f; }
      const size_t row = static_cast<size_t>(r) * gw + c;
      for (int32_t d = 0; d < D; ++d) {
        const float v00 = bf16_to_f32(table[(static_cast<size_t>(y0) * E + x0) * D + d]);
        const float v01 = bf16_to_f32(table[(static_cast<size_t>(y0) * E + x1) * D + d]);
        const float v10 = bf16_to_f32(table[(static_cast<size_t>(y1) * E + x0) * D + d]);
        const float v11 = bf16_to_f32(table[(static_cast<size_t>(y1) * E + x1) * D + d]);
        const float top = (1.0f - wx) * v00 + wx * v01;
        const float bot = (1.0f - wx) * v10 + wx * v11;
        const float interp = bf16_to_f32(f32_to_bf16_rn((1.0f - wy) * top + wy * bot));
        ref[row * D + d] = bf16_to_f32(patches[row * D + d]) + interp;
      }
    }
  }

  void *d_p = nullptr, *d_t = nullptr;
  std::vector<uint16_t> got(patches.size());
  const bool ok = cudaMalloc(&d_p, patches.size() * 2) == cudaSuccess &&
                  cudaMalloc(&d_t, table.size() * 2) == cudaSuccess &&
                  cudaMemcpy(d_p, patches.data(), patches.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_t, table.data(), table.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  hy4->vit_add_pos_embed_bilinear_bf16(nullptr, d_p, d_t, E, gh, gw, D) == 0 &&
                  cudaMemcpy(got.data(), d_p, got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_p); cudaFree(d_t);
  if (!ok || !check_close(got, ref, 2e-2f, 1e-2f, "vit_add_pos_embed_bilinear_bf16")) return false;

  // Native 128x128 identity fast path (exact 0-ULP match, including corner (127,127))
  {
    const int32_t EN = 128, DN = 32;
    std::vector<uint16_t> p_nat(static_cast<size_t>(EN) * EN * DN);
    std::vector<uint16_t> t_nat(static_cast<size_t>(EN) * EN * DN);
    std::vector<uint16_t> ref_nat(p_nat.size());
    for (size_t i = 0; i < p_nat.size(); ++i) {
      p_nat[i] = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
      t_nat[i] = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
      ref_nat[i] = f32_to_bf16_rn(bf16_to_f32(p_nat[i]) + bf16_to_f32(t_nat[i]));
    }
    void *dpn = nullptr, *dtn = nullptr;
    std::vector<uint16_t> got_nat(p_nat.size());
    const bool nok = cudaMalloc(&dpn, p_nat.size() * 2) == cudaSuccess &&
                     cudaMalloc(&dtn, t_nat.size() * 2) == cudaSuccess &&
                     cudaMemcpy(dpn, p_nat.data(), p_nat.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMemcpy(dtn, t_nat.data(), t_nat.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                     hy4->vit_add_pos_embed_bilinear_bf16(nullptr, dpn, dtn, EN, EN, EN, DN) == 0 &&
                     cudaMemcpy(got_nat.data(), dpn, got_nat.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dpn); cudaFree(dtn);
    if (!nok || got_nat != ref_nat) {
      std::fprintf(stderr, "FAIL vit_add_pos_embed_bilinear_bf16: 128x128 native identity mismatch\n");
      return false;
    }
    std::printf("  ok %-36s (0-ULP 128x128 identity)\n", "vit_pos_embed_128x128_identity");
  }
  return true;
}

bool test_vit_layernorm_and_gelu(const LoomExtHy4Ops* hy4) {
  const int32_t R = 12, D = 1152;
  uint32_t seed = 202u;
  std::vector<uint16_t> x(static_cast<size_t>(R) * D);
  std::vector<uint16_t> w(D), b(D);
  for (auto& v : x) v = f32_to_bf16_rn(rand_f32(seed, -4.0f, 4.0f));
  for (auto& v : w) v = f32_to_bf16_rn(rand_f32(seed, 0.5f, 1.5f));
  for (auto& v : b) v = f32_to_bf16_rn(rand_f32(seed, -0.5f, 0.5f));

  const float eps = 1e-6f;
  std::vector<float> ln_ref(x.size()), gelu_ref(x.size());
  for (int32_t r = 0; r < R; ++r) {
    double sum = 0.0;
    for (int32_t d = 0; d < D; ++d) sum += bf16_to_f32(x[r * D + d]);
    const double mean = sum / D;
    double var = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      const double diff = bf16_to_f32(x[r * D + d]) - mean;
      var += diff * diff;
    }
    const double inv_std = 1.0 / std::sqrt(var / D + eps);
    for (int32_t d = 0; d < D; ++d) {
      const double nv = (bf16_to_f32(x[r * D + d]) - mean) * inv_std;
      ln_ref[r * D + d] = static_cast<float>(nv * bf16_to_f32(w[d]) + bf16_to_f32(b[d]));
      const double xv = bf16_to_f32(x[r * D + d]);
      gelu_ref[r * D + d] = static_cast<float>(0.5 * xv * (1.0 + std::erf(xv / std::sqrt(2.0))));
    }
  }

  void *d_x = nullptr, *d_w = nullptr, *d_b = nullptr, *d_out = nullptr;
  std::vector<uint16_t> ln_got(x.size()), gelu_got(x.size());
  const bool ok = cudaMalloc(&d_x, x.size() * 2) == cudaSuccess &&
                  cudaMalloc(&d_w, w.size() * 2) == cudaSuccess &&
                  cudaMalloc(&d_b, b.size() * 2) == cudaSuccess &&
                  cudaMalloc(&d_out, x.size() * 2) == cudaSuccess &&
                  cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_b, b.data(), b.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  hy4->vit_layernorm_bf16(nullptr, d_x, d_w, d_b, R, D, eps, d_out) == 0 &&
                  cudaMemcpy(ln_got.data(), d_out, ln_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  hy4->vit_gelu_exact_bf16(nullptr, d_x, static_cast<int64_t>(x.size())) == 0 &&
                  cudaMemcpy(gelu_got.data(), d_x, gelu_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_x); cudaFree(d_w); cudaFree(d_b); cudaFree(d_out);
  return ok &&
         check_close(ln_got, ln_ref, 3e-2f, 2e-2f, "vit_layernorm_bf16") &&
         check_close(gelu_got, gelu_ref, 2e-2f, 2e-2f, "vit_gelu_exact_bf16");
}

bool test_vit_bidirectional_attn_merge_newline(const LoomExtHy4Ops* hy4) {
  const int32_t N = 48, H = 16, HD = 72;
  const int32_t D = H * HD;
  uint32_t seed = 303u;
  std::vector<uint16_t> q(static_cast<size_t>(N) * D), k(static_cast<size_t>(N) * D), v(static_cast<size_t>(N) * D);
  for (auto& e : q) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
  for (auto& e : k) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
  for (auto& e : v) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));

  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  std::vector<float> attn_ref(static_cast<size_t>(N) * D, 0.0f);
  for (int32_t h = 0; h < H; ++h) {
    for (int32_t qi = 0; qi < N; ++qi) {
      std::vector<double> scores(N);
      double mx = -1e30;
      for (int32_t ki = 0; ki < N; ++ki) {
        double dot = 0.0;
        for (int32_t d = 0; d < HD; ++d) {
          dot += static_cast<double>(bf16_to_f32(q[(qi * H + h) * HD + d])) *
                 static_cast<double>(bf16_to_f32(k[(ki * H + h) * HD + d]));
        }
        scores[ki] = dot * scale;
        mx = std::max(mx, scores[ki]);
      }
      double sum_e = 0.0;
      for (int32_t ki = 0; ki < N; ++ki) {
        scores[ki] = std::exp(scores[ki] - mx);
        sum_e += scores[ki];
      }
      for (int32_t d = 0; d < HD; ++d) {
        double acc = 0.0;
        for (int32_t ki = 0; ki < N; ++ki) {
          acc += (scores[ki] / sum_e) * bf16_to_f32(v[(ki * H + h) * HD + d]);
        }
        attn_ref[(qi * H + h) * HD + d] = static_cast<float>(acc);
      }
    }
  }

  void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
  std::vector<uint16_t> attn_got(attn_ref.size());
  bool ok = cudaMalloc(&d_q, q.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_k, k.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_v, v.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_o, q.size() * 2) == cudaSuccess &&
            cudaMemcpy(d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_k, k.data(), k.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_v, v.data(), v.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            hy4->vit_bidirectional_attn_bf16(nullptr, d_q, d_k, d_v, N, H, HD, scale, d_o) == 0 &&
            cudaMemcpy(attn_got.data(), d_o, attn_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
  if (!ok || !check_close(attn_got, attn_ref, 2e-2f, 2e-2f, "vit_bidirectional_attn_bf16")) return false;

  // Tail sequence lengths (1, 7, 9, 31, 33) + head dims (64, 96, 128, generic 160)
  struct AttnCase { int32_t n; int32_t h; int32_t hd; };
  const AttnCase cases[] = {
      {1, 2, 64}, {7, 2, 72}, {9, 2, 96}, {31, 2, 128}, {33, 2, 72}, {11, 2, 160},
  };
  for (const auto& tc : cases) {
    const int32_t cd = tc.h * tc.hd;
    std::vector<uint16_t> cq(static_cast<size_t>(tc.n) * cd), ck(cq.size()), cv(cq.size());
    for (auto& e : cq) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
    for (auto& e : ck) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
    for (auto& e : cv) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
    const float sc = 1.0f / std::sqrt(static_cast<float>(tc.hd));
    std::vector<float> cref(cq.size(), 0.0f);
    for (int32_t h = 0; h < tc.h; ++h) {
      for (int32_t qi = 0; qi < tc.n; ++qi) {
        std::vector<double> scores(tc.n);
        double mx = -1e30;
        for (int32_t ki = 0; ki < tc.n; ++ki) {
          double dot = 0.0;
          for (int32_t d = 0; d < tc.hd; ++d) {
            dot += static_cast<double>(bf16_to_f32(cq[(qi * tc.h + h) * tc.hd + d])) *
                   static_cast<double>(bf16_to_f32(ck[(ki * tc.h + h) * tc.hd + d]));
          }
          scores[ki] = dot * sc;
          mx = std::max(mx, scores[ki]);
        }
        double sum_e = 0.0;
        for (int32_t ki = 0; ki < tc.n; ++ki) {
          scores[ki] = std::exp(scores[ki] - mx);
          sum_e += scores[ki];
        }
        for (int32_t d = 0; d < tc.hd; ++d) {
          double acc = 0.0;
          for (int32_t ki = 0; ki < tc.n; ++ki) {
            acc += (scores[ki] / sum_e) * bf16_to_f32(cv[(ki * tc.h + h) * tc.hd + d]);
          }
          cref[(qi * tc.h + h) * tc.hd + d] = static_cast<float>(acc);
        }
      }
    }
    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_ = nullptr;
    std::vector<uint16_t> cgot(cq.size());
    const bool cok = cudaMalloc(&dq, cq.size() * 2) == cudaSuccess &&
                     cudaMalloc(&dk, ck.size() * 2) == cudaSuccess &&
                     cudaMalloc(&dv, cv.size() * 2) == cudaSuccess &&
                     cudaMalloc(&do_, cq.size() * 2) == cudaSuccess &&
                     cudaMemcpy(dq, cq.data(), cq.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMemcpy(dk, ck.data(), ck.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMemcpy(dv, cv.data(), cv.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                     hy4->vit_bidirectional_attn_bf16(nullptr, dq, dk, dv, tc.n, tc.h, tc.hd, sc, do_) == 0 &&
                     cudaMemcpy(cgot.data(), do_, cgot.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_);
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "vit_attn_n%d_hd%d", tc.n, tc.hd);
    if (!cok || !check_close(cgot, cref, 2e-2f, 2e-2f, lbl)) return false;
  }

  // Test vit_patch_merge_2x2_bf16 + vit_append_image_newline_bf16
  const int32_t gh = 4, gw = 6, C = 32, M = 2;
  const int32_t mh = gh / M, mw = gw / M;
  std::vector<uint16_t> in_grid(static_cast<size_t>(gh) * gw * C);
  for (size_t i = 0; i < in_grid.size(); ++i) in_grid[i] = f32_to_bf16_rn(static_cast<float>((i % 251) - 125) * 0.1f);
  std::vector<float> merge_ref(static_cast<size_t>(mh) * mw * C * M * M);
  for (int32_t r = 0; r < mh; ++r) {
    for (int32_t c = 0; c < mw; ++c) {
      const size_t out_row = static_cast<size_t>(r) * mw + c;
      for (int32_t ch = 0; ch < C; ++ch) {
        for (int32_t dy = 0; dy < M; ++dy) {
          for (int32_t dx = 0; dx < M; ++dx) {
            const size_t src_tok = static_cast<size_t>(r * M + dy) * gw + (c * M + dx);
            const size_t dst_col = (static_cast<size_t>(ch) * M + dy) * M + dx;
            merge_ref[out_row * (C * M * M) + dst_col] = bf16_to_f32(in_grid[src_tok * C + ch]);
          }
        }
      }
    }
  }
  const int32_t out_dim = C * M * M;
  std::vector<uint16_t> nl(out_dim);
  for (int32_t d = 0; d < out_dim; ++d) nl[d] = f32_to_bf16_rn(3.5f + d * 0.01f);
  std::vector<float> nl_ref(static_cast<size_t>(mh) * (mw + 1) * out_dim);
  for (int32_t r = 0; r < mh; ++r) {
    for (int32_t c = 0; c <= mw; ++c) {
      const size_t dst_row = static_cast<size_t>(r) * (mw + 1) + c;
      for (int32_t d = 0; d < out_dim; ++d) {
        nl_ref[dst_row * out_dim + d] = (c < mw)
            ? merge_ref[(static_cast<size_t>(r) * mw + c) * out_dim + d]
            : bf16_to_f32(nl[d]);
      }
    }
  }

  void *d_in = nullptr, *d_mg = nullptr, *d_nl = nullptr, *d_out = nullptr;
  std::vector<uint16_t> merge_got(merge_ref.size()), nl_got(nl_ref.size());
  ok = cudaMalloc(&d_in, in_grid.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_mg, merge_got.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_nl, nl.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_out, nl_got.size() * 2) == cudaSuccess &&
       cudaMemcpy(d_in, in_grid.data(), in_grid.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_nl, nl.data(), nl.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       hy4->vit_patch_merge_2x2_bf16(nullptr, d_in, gh, gw, C, M, d_mg) == 0 &&
       cudaMemcpy(merge_got.data(), d_mg, merge_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       hy4->vit_append_image_newline_bf16(nullptr, d_mg, d_nl, mh, mw, out_dim, d_out) == 0 &&
       cudaMemcpy(nl_got.data(), d_out, nl_got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_in); cudaFree(d_mg); cudaFree(d_nl); cudaFree(d_out);
  return ok &&
         check_close(merge_got, merge_ref, 1e-4f, 1e-4f, "vit_patch_merge_2x2_bf16") &&
         check_close(nl_got, nl_ref, 1e-4f, 1e-4f, "vit_append_image_newline_bf16");
}

bool test_mrope_kernels(const LoomExtHy4Ops* hy4) {
  // 1. rope_mrope_interleaved_bf16 vs exact FP64 reference AND 0-ULP equivalence with 1D when t==h==w
  const int32_t T = 8, H = 4, rope_dim = 64, head_stride = 192, rope_off = 128;
  const int32_t s1 = 10, s2 = 10;
  const float theta = 1000000.0f;
  uint32_t seed = 404u;
  std::vector<uint16_t> x(static_cast<size_t>(T) * H * head_stride);
  for (auto& e : x) e = f32_to_bf16_rn(rand_f32(seed, -2.0f, 2.0f));
  std::vector<int32_t> pos3(static_cast<size_t>(T) * 3);
  std::vector<int32_t> pos1d(T);
  std::vector<int32_t> pos3_eq(static_cast<size_t>(T) * 3);
  for (int32_t t = 0; t < T; ++t) {
    pos3[t * 3 + 0] = 10;
    pos3[t * 3 + 1] = 10 + (t / 3);
    pos3[t * 3 + 2] = 10 + (t % 3);
    pos1d[t] = 10 + t;
    pos3_eq[t * 3 + 0] = pos1d[t];
    pos3_eq[t * 3 + 1] = pos1d[t];
    pos3_eq[t * 3 + 2] = pos1d[t];
  }

  std::vector<float> ref_3d(x.size());
  for (size_t i = 0; i < x.size(); ++i) ref_3d[i] = bf16_to_f32(x[i]);
  for (int32_t t = 0; t < T; ++t) {
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t p = 0; p < rope_dim / 2; ++p) {
        int32_t axis = 0;
        if ((p % 3) == 1 && p < s1 * 3) axis = 1;
        else if ((p % 3) == 2 && p < s2 * 3) axis = 2;
        const double pos = static_cast<double>(pos3[t * 3 + axis]);
        const double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * p) / rope_dim);
        const double ang = pos * inv_freq;
        const double c = std::cos(ang), s = std::sin(ang);
        const size_t base = (static_cast<size_t>(t) * H + h) * head_stride + rope_off;
        const double v0 = bf16_to_f32(x[base + 2 * p]);
        const double v1 = bf16_to_f32(x[base + 2 * p + 1]);
        ref_3d[base + 2 * p] = static_cast<float>(v0 * c - v1 * s);
        ref_3d[base + 2 * p + 1] = static_cast<float>(v0 * s + v1 * c);
      }
    }
  }

  void *d_x1 = nullptr, *d_x2 = nullptr, *d_x3 = nullptr;
  int32_t *d_p3 = nullptr, *d_p1 = nullptr, *d_p3eq = nullptr;
  std::vector<uint16_t> got_3d(x.size()), got_1d(x.size()), got_eq(x.size());
  bool ok = cudaMalloc(&d_x1, x.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_x2, x.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_x3, x.size() * 2) == cudaSuccess &&
            cudaMalloc(&d_p3, pos3.size() * 4) == cudaSuccess &&
            cudaMalloc(&d_p1, pos1d.size() * 4) == cudaSuccess &&
            cudaMalloc(&d_p3eq, pos3_eq.size() * 4) == cudaSuccess &&
            cudaMemcpy(d_x1, x.data(), x.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_x2, x.data(), x.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_x3, x.data(), x.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_p3, pos3.data(), pos3.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_p1, pos1d.data(), pos1d.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_p3eq, pos3_eq.data(), pos3_eq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            hy4->rope_mrope_interleaved_bf16(nullptr, d_x1, d_p3, T, H, head_stride, H * head_stride, rope_off, rope_dim, s1, s2, theta) == 0 &&
            hy4->rope_interleaved_bf16(nullptr, d_x2, d_p1, T, H, head_stride, H * head_stride, rope_off, rope_dim, theta) == 0 &&
            hy4->rope_mrope_interleaved_bf16(nullptr, d_x3, d_p3eq, T, H, head_stride, H * head_stride, rope_off, rope_dim, s1, s2, theta) == 0 &&
            cudaMemcpy(got_3d.data(), d_x1, x.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(got_1d.data(), d_x2, x.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(got_eq.data(), d_x3, x.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_x3);
  cudaFree(d_p3); cudaFree(d_p1); cudaFree(d_p3eq);
  if (!ok || !check_close(got_3d, ref_3d, 2e-2f, 2e-2f, "rope_mrope_interleaved_bf16")) return false;
  if (got_1d != got_eq) {
    std::fprintf(stderr, "FAIL rope_mrope_interleaved_bf16: 1D t==h==w parity mismatch\n");
    return false;
  }
  std::printf("  ok %-36s (0-ULP 1D equivalence)\n", "rope_mrope_1d_equiv");

  // 2. kv_norm_mrope_write_devpos & kv_norm_mrope_write_mxfp8_devpos 0-ULP 1D equivalence + 3D sanity
  const int32_t kv_rank = 512, kpe_dim = 64, ring_cap = 16;
  const int32_t kv_in = kv_rank + kpe_dim;
  std::vector<uint16_t> kv_a(static_cast<size_t>(T) * kv_in), kv_nw(kv_rank);
  for (auto& e : kv_a) e = f32_to_bf16_rn(rand_f32(seed, -1.5f, 1.5f));
  for (auto& e : kv_nw) e = f32_to_bf16_rn(rand_f32(seed, 0.5f, 1.5f));
  const int32_t pos0_val = 2;
  const size_t mx_row = loom_mxfp8_kv_row_bytes(kv_rank, kpe_dim);

  void *d_kva = nullptr, *d_kvnw = nullptr, *d_kvc1 = nullptr, *d_kpe1 = nullptr, *d_kvc2 = nullptr, *d_kpe2 = nullptr;
  void *d_mx1 = nullptr, *d_mx2 = nullptr;
  int32_t *d_pos0 = nullptr;
  std::vector<uint16_t> kvc1(static_cast<size_t>(pos0_val + T) * kv_rank), kvc2(kvc1.size());
  std::vector<uint16_t> kpe1(static_cast<size_t>(pos0_val + T) * kpe_dim), kpe2(kpe1.size());
  std::vector<uint8_t> mx1(static_cast<size_t>(ring_cap) * mx_row), mx2(mx1.size());

  ok = cudaMalloc(&d_kva, kv_a.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_kvnw, kv_nw.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_p1, pos1d.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_p3eq, pos3_eq.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_pos0, 4) == cudaSuccess &&
       cudaMalloc(&d_kvc1, kvc1.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_kpe1, kpe1.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_kvc2, kvc2.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_kpe2, kpe2.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_mx1, mx1.size()) == cudaSuccess &&
       cudaMalloc(&d_mx2, mx2.size()) == cudaSuccess &&
       cudaMemset(d_kvc1, 0, kvc1.size() * 2) == cudaSuccess &&
       cudaMemset(d_kpe1, 0, kpe1.size() * 2) == cudaSuccess &&
       cudaMemset(d_kvc2, 0, kvc2.size() * 2) == cudaSuccess &&
       cudaMemset(d_kpe2, 0, kpe2.size() * 2) == cudaSuccess &&
       cudaMemset(d_mx1, 0, mx1.size()) == cudaSuccess &&
       cudaMemset(d_mx2, 0, mx2.size()) == cudaSuccess &&
       cudaMemcpy(d_kva, kv_a.data(), kv_a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_kvnw, kv_nw.data(), kv_nw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_p1, pos1d.data(), pos1d.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_p3eq, pos3_eq.data(), pos3_eq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_pos0, &pos0_val, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       hy4->kv_norm_rope_write_devpos(nullptr, d_kva, d_kvnw, d_p1, d_pos0, T, kv_rank, kpe_dim, 1e-6f, theta, d_kvc1, d_kpe1) == 0 &&
       hy4->kv_norm_mrope_write_devpos(nullptr, d_kva, d_kvnw, d_p3eq, d_pos0, T, kv_rank, kpe_dim, s1, s2, 1e-6f, theta, d_kvc2, d_kpe2) == 0 &&
       hy4->kv_norm_rope_write_mxfp8_devpos(nullptr, d_kva, d_kvnw, d_p1, d_pos0, T, kv_rank, kpe_dim, ring_cap, 1e-6f, theta, d_mx1) == 0 &&
       hy4->kv_norm_mrope_write_mxfp8_devpos(nullptr, d_kva, d_kvnw, d_p3eq, d_pos0, T, kv_rank, kpe_dim, ring_cap, s1, s2, 1e-6f, theta, d_mx2) == 0 &&
       cudaMemcpy(kvc1.data(), d_kvc1, kvc1.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(kvc2.data(), d_kvc2, kvc2.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(kpe1.data(), d_kpe1, kpe1.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(kpe2.data(), d_kpe2, kpe2.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(mx1.data(), d_mx1, mx1.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(mx2.data(), d_mx2, mx2.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_kva); cudaFree(d_kvnw); cudaFree(d_p1); cudaFree(d_p3eq); cudaFree(d_pos0);
  cudaFree(d_kvc1); cudaFree(d_kpe1); cudaFree(d_kvc2); cudaFree(d_kpe2);
  cudaFree(d_mx1); cudaFree(d_mx2);
  if (!ok || kvc1 != kvc2 || kpe1 != kpe2 || mx1 != mx2) {
    std::fprintf(stderr, "FAIL kv_norm_mrope_write[_mxfp8]: 1D t==h==w equivalence mismatch\n");
    return false;
  }
  std::printf("  ok %-36s (0-ULP BF16 + MXFP8 equivalence)\n", "kv_norm_mrope_write_1d_equiv");

  // 2b. Unequal-axis 3D MRoPE verification (t != h != w) for BF16 + MXFP8 kv_norm_mrope_write
  {
    std::vector<float> kpe_3d_ref(static_cast<size_t>(T) * kpe_dim);
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t p = 0; p < kpe_dim / 2; ++p) {
        int32_t axis = 0;
        if ((p % 3) == 1 && p < s1 * 3) axis = 1;
        else if ((p % 3) == 2 && p < s2 * 3) axis = 2;
        const double pos = static_cast<double>(pos3[t * 3 + axis]);
        const double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * p) / kpe_dim);
        const double ang = pos * inv_freq;
        const double c = std::cos(ang), s = std::sin(ang);
        const size_t src_b = static_cast<size_t>(t) * kv_in + kv_rank;
        const double v0 = bf16_to_f32(kv_a[src_b + 2 * p]);
        const double v1 = bf16_to_f32(kv_a[src_b + 2 * p + 1]);
        kpe_3d_ref[t * kpe_dim + 2 * p] = static_cast<float>(v0 * c - v1 * s);
        kpe_3d_ref[t * kpe_dim + 2 * p + 1] = static_cast<float>(v0 * s + v1 * c);
      }
    }
    void *dkva = nullptr, *dkvnw = nullptr, *dkvc = nullptr, *dkpe = nullptr, *dmx3 = nullptr, *dmx1t = nullptr;
    int32_t *dp3 = nullptr, *dp1t = nullptr, *dp0 = nullptr;
    std::vector<int32_t> pos_t_only(T, 10);
    std::vector<uint16_t> got_kpe3(static_cast<size_t>(pos0_val + T) * kpe_dim);
    std::vector<uint8_t> got_mx3(static_cast<size_t>(ring_cap) * mx_row), got_mx1t(got_mx3.size());
    const bool ok3 =
        cudaMalloc(&dkva, kv_a.size() * 2) == cudaSuccess &&
        cudaMalloc(&dkvnw, kv_nw.size() * 2) == cudaSuccess &&
        cudaMalloc(&dp3, pos3.size() * 4) == cudaSuccess &&
        cudaMalloc(&dp1t, pos_t_only.size() * 4) == cudaSuccess &&
        cudaMalloc(&dp0, 4) == cudaSuccess &&
        cudaMalloc(&dkvc, kvc1.size() * 2) == cudaSuccess &&
        cudaMalloc(&dkpe, got_kpe3.size() * 2) == cudaSuccess &&
        cudaMalloc(&dmx3, got_mx3.size()) == cudaSuccess &&
        cudaMalloc(&dmx1t, got_mx1t.size()) == cudaSuccess &&
        cudaMemset(dmx3, 0, got_mx3.size()) == cudaSuccess &&
        cudaMemset(dmx1t, 0, got_mx1t.size()) == cudaSuccess &&
        cudaMemcpy(dkva, kv_a.data(), kv_a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dkvnw, kv_nw.data(), kv_nw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dp3, pos3.data(), pos3.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dp1t, pos_t_only.data(), pos_t_only.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dp0, &pos0_val, 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        hy4->kv_norm_mrope_write_devpos(nullptr, dkva, dkvnw, dp3, dp0, T, kv_rank, kpe_dim, s1, s2, 1e-6f, theta, dkvc, dkpe) == 0 &&
        hy4->kv_norm_mrope_write_mxfp8_devpos(nullptr, dkva, dkvnw, dp3, dp0, T, kv_rank, kpe_dim, ring_cap, s1, s2, 1e-6f, theta, dmx3) == 0 &&
        hy4->kv_norm_rope_write_mxfp8_devpos(nullptr, dkva, dkvnw, dp1t, dp0, T, kv_rank, kpe_dim, ring_cap, 1e-6f, theta, dmx1t) == 0 &&
        cudaMemcpy(got_kpe3.data(), dkpe, got_kpe3.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(got_mx3.data(), dmx3, got_mx3.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(got_mx1t.data(), dmx1t, got_mx1t.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dkva); cudaFree(dkvnw); cudaFree(dp3); cudaFree(dp1t); cudaFree(dp0);
    cudaFree(dkvc); cudaFree(dkpe); cudaFree(dmx3); cudaFree(dmx1t);
    std::vector<uint16_t> slice_kpe(got_kpe3.begin() + static_cast<size_t>(pos0_val) * kpe_dim, got_kpe3.end());
    if (!ok3 || !check_close(slice_kpe, kpe_3d_ref, 2e-2f, 2e-2f, "kv_norm_mrope_write_3d_unequal")) return false;
    if (got_mx3 == got_mx1t) {
      std::fprintf(stderr, "FAIL kv_norm_mrope_write_mxfp8: unequal 3D axes unexpectedly matched temporal-only 1D\n");
      return false;
    }
    std::printf("  ok %-36s (unequal t!=h!=w axis verified)\n", "kv_norm_mrope_mxfp8_3d_unequal");
  }

  // 3. indexer_pool_groups_mrope_bf16 & mxfp4 0-ULP 1D equivalence
  const int32_t G = 4, R = 4;
  std::vector<uint16_t> raw_k(static_cast<size_t>(G) * R * 128), knw(128);
  std::vector<float> val_p(128 * 128), gate_p(128 * 128), ape(static_cast<size_t>(R) * 128);
  for (auto& e : raw_k) e = f32_to_bf16_rn(rand_f32(seed, -1.0f, 1.0f));
  for (auto& e : knw) e = f32_to_bf16_rn(rand_f32(seed, 0.5f, 1.5f));
  for (auto& e : val_p) e = rand_f32(seed, -0.2f, 0.2f);
  for (auto& e : gate_p) e = rand_f32(seed, -0.2f, 0.2f);
  for (auto& e : ape) e = rand_f32(seed, -0.1f, 0.1f);
  std::vector<int32_t> gpos1(G), gpos3_eq(G * 3);
  for (int32_t g = 0; g < G; ++g) {
    gpos1[g] = 5 + g * 4;
    gpos3_eq[g * 3 + 0] = gpos1[g];
    gpos3_eq[g * 3 + 1] = gpos1[g];
    gpos3_eq[g * 3 + 2] = gpos1[g];
  }
  void *d_rk = nullptr, *d_vp = nullptr, *d_gp = nullptr, *d_ape = nullptr, *d_knw = nullptr;
  void *d_ob1 = nullptr, *d_ob2 = nullptr, *d_fp4_1 = nullptr, *d_ue_1 = nullptr, *d_fp4_2 = nullptr, *d_ue_2 = nullptr;
  int32_t *d_gp1 = nullptr, *d_gp3 = nullptr;
  std::vector<uint16_t> ob1(G * 128), ob2(G * 128);
  std::vector<uint8_t> fp4_1(G * 64), fp4_2(G * 64), ue_1(G * 4), ue_2(G * 4);
  ok = cudaMalloc(&d_rk, raw_k.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_vp, val_p.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_gp, gate_p.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_ape, ape.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_knw, knw.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_gp1, gpos1.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_gp3, gpos3_eq.size() * 4) == cudaSuccess &&
       cudaMalloc(&d_ob1, ob1.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_ob2, ob2.size() * 2) == cudaSuccess &&
       cudaMalloc(&d_fp4_1, fp4_1.size()) == cudaSuccess &&
       cudaMalloc(&d_ue_1, ue_1.size()) == cudaSuccess &&
       cudaMalloc(&d_fp4_2, fp4_2.size()) == cudaSuccess &&
       cudaMalloc(&d_ue_2, ue_2.size()) == cudaSuccess &&
       cudaMemcpy(d_rk, raw_k.data(), raw_k.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_vp, val_p.data(), val_p.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_gp, gate_p.data(), gate_p.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_ape, ape.data(), ape.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_knw, knw.data(), knw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_gp1, gpos1.data(), gpos1.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaMemcpy(d_gp3, gpos3_eq.data(), gpos3_eq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
       hy4->indexer_pool_groups_bf16(nullptr, d_rk, static_cast<const float*>(d_vp), static_cast<const float*>(d_gp), static_cast<const float*>(d_ape), d_knw, d_gp1, G, R, 1e-6f, theta, d_ob1) == 0 &&
       hy4->indexer_pool_groups_mrope_bf16(nullptr, d_rk, static_cast<const float*>(d_vp), static_cast<const float*>(d_gp), static_cast<const float*>(d_ape), d_knw, d_gp3, G, R, s1, s2, 1e-6f, theta, d_ob2) == 0 &&
       hy4->indexer_pool_groups_mxfp4(nullptr, d_rk, static_cast<const float*>(d_vp), static_cast<const float*>(d_gp), static_cast<const float*>(d_ape), d_knw, d_gp1, G, R, 1e-6f, theta, d_fp4_1, d_ue_1) == 0 &&
       hy4->indexer_pool_groups_mrope_mxfp4(nullptr, d_rk, static_cast<const float*>(d_vp), static_cast<const float*>(d_gp), static_cast<const float*>(d_ape), d_knw, d_gp3, G, R, s1, s2, 1e-6f, theta, d_fp4_2, d_ue_2) == 0 &&
       cudaMemcpy(ob1.data(), d_ob1, ob1.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(ob2.data(), d_ob2, ob2.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(fp4_1.data(), d_fp4_1, fp4_1.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(fp4_2.data(), d_fp4_2, fp4_2.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(ue_1.data(), d_ue_1, ue_1.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
       cudaMemcpy(ue_2.data(), d_ue_2, ue_2.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(d_rk); cudaFree(d_vp); cudaFree(d_gp); cudaFree(d_ape); cudaFree(d_knw);
  cudaFree(d_gp1); cudaFree(d_gp3);
  cudaFree(d_ob1); cudaFree(d_ob2); cudaFree(d_fp4_1); cudaFree(d_ue_1); cudaFree(d_fp4_2); cudaFree(d_ue_2);
  if (!ok || ob1 != ob2 || fp4_1 != fp4_2 || ue_1 != ue_2) {
    std::fprintf(stderr, "FAIL indexer_pool_groups_mrope: 1D t==h==w equivalence mismatch\n");
    return false;
  }
  std::printf("  ok %-36s (0-ULP BF16 + MXFP4 equivalence)\n", "indexer_pool_groups_mrope_1d_equiv");

  // 3b. Unequal-axis 3D MRoPE verification (t != h != w) for BF16 + MXFP4 indexer_pool_groups
  {
    std::vector<int32_t> gpos3_uneq(G * 3), gpos1_t(G);
    for (int32_t g = 0; g < G; ++g) {
      gpos1_t[g] = 10;
      gpos3_uneq[g * 3 + 0] = 10;
      gpos3_uneq[g * 3 + 1] = 12 + g;
      gpos3_uneq[g * 3 + 2] = 20 + g * 3;
    }
    void *drk = nullptr, *dvp = nullptr, *dgp = nullptr, *dape = nullptr, *dknw = nullptr;
    void *dob_t = nullptr, *dob_3 = nullptr, *dfp4_t = nullptr, *due_t = nullptr, *dfp4_3 = nullptr, *due_3 = nullptr;
    int32_t *dgp1 = nullptr, *dgp3 = nullptr;
    std::vector<uint16_t> ob_t(G * 128), ob_3(G * 128);
    std::vector<uint8_t> fp4_t(G * 64), fp4_3(G * 64), ue_t(G * 4), ue_3(G * 4);
    const bool ok3 =
        cudaMalloc(&drk, raw_k.size() * 2) == cudaSuccess &&
        cudaMalloc(&dvp, val_p.size() * 4) == cudaSuccess &&
        cudaMalloc(&dgp, gate_p.size() * 4) == cudaSuccess &&
        cudaMalloc(&dape, ape.size() * 4) == cudaSuccess &&
        cudaMalloc(&dknw, knw.size() * 2) == cudaSuccess &&
        cudaMalloc(&dgp1, gpos1_t.size() * 4) == cudaSuccess &&
        cudaMalloc(&dgp3, gpos3_uneq.size() * 4) == cudaSuccess &&
        cudaMalloc(&dob_t, ob_t.size() * 2) == cudaSuccess &&
        cudaMalloc(&dob_3, ob_3.size() * 2) == cudaSuccess &&
        cudaMalloc(&dfp4_t, fp4_t.size()) == cudaSuccess &&
        cudaMalloc(&due_t, ue_t.size()) == cudaSuccess &&
        cudaMalloc(&dfp4_3, fp4_3.size()) == cudaSuccess &&
        cudaMalloc(&due_3, ue_3.size()) == cudaSuccess &&
        cudaMemcpy(drk, raw_k.data(), raw_k.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dvp, val_p.data(), val_p.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dgp, gate_p.data(), gate_p.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dape, ape.data(), ape.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dknw, knw.data(), knw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dgp1, gpos1_t.data(), gpos1_t.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dgp3, gpos3_uneq.data(), gpos3_uneq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        hy4->indexer_pool_groups_bf16(nullptr, drk, static_cast<const float*>(dvp), static_cast<const float*>(dgp), static_cast<const float*>(dape), dknw, dgp1, G, R, 1e-6f, theta, dob_t) == 0 &&
        hy4->indexer_pool_groups_mrope_bf16(nullptr, drk, static_cast<const float*>(dvp), static_cast<const float*>(dgp), static_cast<const float*>(dape), dknw, dgp3, G, R, s1, s2, 1e-6f, theta, dob_3) == 0 &&
        hy4->indexer_pool_groups_mxfp4(nullptr, drk, static_cast<const float*>(dvp), static_cast<const float*>(dgp), static_cast<const float*>(dape), dknw, dgp1, G, R, 1e-6f, theta, dfp4_t, due_t) == 0 &&
        hy4->indexer_pool_groups_mrope_mxfp4(nullptr, drk, static_cast<const float*>(dvp), static_cast<const float*>(dgp), static_cast<const float*>(dape), dknw, dgp3, G, R, s1, s2, 1e-6f, theta, dfp4_3, due_3) == 0 &&
        cudaMemcpy(ob_t.data(), dob_t, ob_t.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(ob_3.data(), dob_3, ob_3.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(fp4_t.data(), dfp4_t, fp4_t.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(fp4_3.data(), dfp4_3, fp4_3.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(ue_t.data(), due_t, ue_t.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(ue_3.data(), due_3, ue_3.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(drk); cudaFree(dvp); cudaFree(dgp); cudaFree(dape); cudaFree(dknw);
    cudaFree(dgp1); cudaFree(dgp3);
    cudaFree(dob_t); cudaFree(dob_3); cudaFree(dfp4_t); cudaFree(due_t); cudaFree(dfp4_3); cudaFree(due_3);
    if (!ok3) return false;
    // First 64 dims are NoPE (must match identically); last 64 dims are MRoPE (must differ on H/W pairs!)
    for (int32_t g = 0; g < G; ++g) {
      for (int32_t d = 0; d < 64; ++d) {
        if (ob_t[g * 128 + d] != ob_3[g * 128 + d]) {
          std::fprintf(stderr, "FAIL indexer_pool_groups_mrope_bf16: NoPE slice altered\n");
          return false;
        }
      }
      // Pair 0 uses axis 0 (t=10 in both), pair 1 uses axis 1 (h != 10), pair 2 uses axis 2 (w != 10)
      if (ob_t[g * 128 + 64] != ob_3[g * 128 + 64] || ob_t[g * 128 + 65] != ob_3[g * 128 + 65]) {
        std::fprintf(stderr, "FAIL indexer_pool_groups_mrope_bf16: temporal pair 0 mismatch\n");
        return false;
      }
    }
    if (ob_t == ob_3 || fp4_t == fp4_3) {
      std::fprintf(stderr, "FAIL indexer_pool_groups_mrope: unequal 3D axes matched temporal-only 1D\n");
      return false;
    }
    std::printf("  ok %-36s (unequal t!=h!=w BF16 + MXFP4)\n", "indexer_pool_groups_mrope_3d");
  }

  // 4. Invalid stride/bounds/eps rejection tests
  {
    void* dummy = reinterpret_cast<void*>(0x1000);
    const int32_t* dummy_i = reinterpret_cast<const int32_t*>(0x1000);
    if (hy4->rope_mrope_interleaved_bf16(nullptr, dummy, dummy_i, 1, 1, 64, 64, 2, 64, 10, 10, theta) != -1 ||
        hy4->rope_mrope_interleaved_bf16(nullptr, dummy, dummy_i, 1, 2, 64, 64, 0, 64, 10, 10, theta) != -1 ||
        hy4->vit_layernorm_bf16(nullptr, dummy, dummy, nullptr, 1, 64, 0.0f, dummy) != -1 ||
        hy4->vit_bidirectional_attn_bf16(nullptr, dummy, dummy, dummy, 1, 1, 512, 0.1f, dummy) != -1 ||
        hy4->vit_bidirectional_attn_bf16(nullptr, dummy, dummy, dummy, 1, 1, 64, NAN, dummy) != -1 ||
        hy4->kv_norm_mrope_write_mxfp8_devpos(nullptr, dummy, dummy, dummy_i, nullptr, 4, 512, 64, 2, 10, 10, 1e-6f, theta, dummy) != -1 ||
        hy4->kv_norm_mrope_write_devpos(nullptr, dummy, dummy, dummy_i, nullptr, 1, 512, 64, 10, 10, 0.0f, theta, dummy, dummy) != -1) {
      std::fprintf(stderr, "FAIL bounds_validation: invalid stride/eps/ring_cap was not rejected\n");
      return false;
    }
    std::printf("  ok %-36s (invalid strides/ring/eps rejected)\n", "vision_cuda_bounds_validation");
  }
  return true;
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("SKIP: no CUDA GPU available\n");
    return 77;
  }
  const LoomExtHy4Ops* hy4 = loom_dev_get_ext_hy4();
  if (!hy4 || hy4->struct_size < LOOM_EXT_HY4_V2_VISION_SIZE) {
    std::fprintf(stderr, "FAIL: LoomExtHy4Ops missing vision callbacks\n");
    return 1;
  }
  std::printf("Running test_cuda_hy4_vision (11 ViT + 3D MRoPE CUDA kernels)...\n");
  if (!test_vit_pos_embed_bilinear(hy4)) return 1;
  if (!test_vit_layernorm_and_gelu(hy4)) return 1;
  if (!test_vit_bidirectional_attn_merge_newline(hy4)) return 1;
  if (!test_mrope_kernels(hy4)) return 1;
  std::printf("PASS: test_cuda_hy4_vision\n");
  return 0;
}
