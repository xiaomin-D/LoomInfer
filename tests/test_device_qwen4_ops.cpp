#include "loom_device_ops.h"
#include "loom_ext_qwen4.h"
#include "memory/pal.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "speculative/speculative_step.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using loom::runtime::DevBuf;
using loom::runtime::bf16_to_f32_host;
using loom::runtime::f32_to_bf16_rn_host;

namespace {

int g_fail = 0;

void check_close(const char* name, float got, float ref, float tol = 2e-2f) {
  const float err = std::fabs(got - ref);
  if (!std::isfinite(got) || err > tol) {
    std::fprintf(stderr, "FAIL [%s]: got=%.6f ref=%.6f err=%.6f (tol=%.6f)\n", name, got, ref, err, tol);
    ++g_fail;
  }
}

uint8_t encode_fp8_e4m3_simple(float v) {
  /* Exact for powers of two & small positive floats used in tests (1.0 -> 0x38, 0.5 -> 0x30, 2.0 -> 0x40). */
  if (v == 0.0f) return 0u;
  uint8_t s = (v < 0.0f) ? 0x80u : 0u;
  float a = std::fabs(v);
  int exp2 = static_cast<int>(std::floor(std::log2(a)));
  int e = std::clamp(exp2 + 7, 1, 14);
  float base = std::ldexp(1.0f, e - 7);
  int m = std::clamp(static_cast<int>(std::lround((a / base - 1.0f) * 8.0f)), 0, 7);
  return static_cast<uint8_t>(s | (static_cast<uint32_t>(e) << 3) | static_cast<uint32_t>(m));
}

float decode_fp8_e4m3_ref(uint8_t bits) {
  const uint32_t s = (bits >> 7) & 1u;
  const uint32_t e = (bits >> 3) & 0xFu;
  const uint32_t m = bits & 0x7u;
  float val = (e == 0u) ? (static_cast<float>(m) / 512.0f) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return s ? -val : val;
}

}  // namespace

int main() {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_device_qwen4_ops: No GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_device_qwen4_ops: No GPU available (backend=%d); skipping device Qwen4 ops tests.\n",
                loom_device_backend_kind());
    return 0;
  }
  std::printf("[Test] Device: %s | backend=%d | UMA=%d | linear_sf=%d | VRAM=%.2f GiB\n",
              info.name,
              loom_device_backend_kind(),
              loom_device_is_unified_memory(),
              loom_device_nvfp4_scales_are_linear(),
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  void* stream = nullptr;
  if (loom_cuda_stream_create(&stream) != 0 || !stream) {
    std::fprintf(stderr, "FAIL: stream create\n");
    return 1;
  }

  /* 1. RMSNorm (+1 weight) with weight_groups=4 */
  {
    constexpr int T = 2, G = 4, D = 256;
    std::vector<uint16_t> hx(T * G * D), hw(G * D), ho(T * G * D);
    for (int i = 0; i < T * G * D; ++i) hx[i] = f32_to_bf16_rn_host(std::sin(0.03f * i));
    for (int i = 0; i < G * D; ++i) hw[i] = f32_to_bf16_rn_host(0.1f * std::cos(0.05f * i));
    DevBuf dx, dw, dout;
    dx.upload(hx.data(), hx.size() * 2);
    dw.upload(hw.data(), hw.size() * 2);
    dout.alloc(ho.size() * 2);
    if (loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dx.ptr, dw.ptr, T * G, D, G, 1e-6f, dout.ptr) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: rmsnorm_plus1 exec\n");
      return 1;
    }
    for (int r = 0; r < T * G; ++r) {
      double ss = 0.0;
      for (int d = 0; d < D; ++d) {
        double v = bf16_to_f32_host(hx[r * D + d]);
        ss += v * v;
      }
      double inv = 1.0 / std::sqrt(ss / D + 1e-6);
      int g = r % G;
      for (int d = 0; d < D; d += 37) {
        float ref = static_cast<float>(bf16_to_f32_host(hx[r * D + d]) * inv * (1.0 + bf16_to_f32_host(hw[g * D + d])));
        check_close("rmsnorm_plus1", bf16_to_f32_host(ho[r * D + d]), ref, 2e-2f);
      }
    }
  }

  /* 2. Causal Conv1D (dilation=3, K=4, apply_silu=1) — matches Qwen4 PLE dilated short conv! */
  {
    constexpr int T = 5, C = 16, K = 4, DIL = 3;
    constexpr int SLEN = (K - 1) * DIL;
    std::vector<uint16_t> hx(T * C), hw(C * K), hst(C * SLEN, 0), ho(T * C);
    for (int i = 0; i < T * C; ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.11f * i + 0.3f));
    for (int i = 0; i < C * K; ++i) hw[i] = f32_to_bf16_rn_host(0.3f * std::cos(0.17f * i));
    DevBuf dx, dw, dst, dout;
    dx.upload(hx.data(), hx.size() * 2);
    dw.upload(hw.data(), hw.size() * 2);
    dst.upload(hst.data(), hst.size() * 2);
    dout.alloc(ho.size() * 2);
    if (loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst.ptr, T, C, K, DIL, 1, dout.ptr) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: causal_conv1d exec\n");
      return 1;
    }
    for (int c = 0; c < C; ++c) {
      std::vector<float> hist(SLEN, 0.0f);
      for (int t = 0; t < T; ++t) {
        float xt = bf16_to_f32_host(hx[t * C + c]);
        float acc = xt * bf16_to_f32_host(hw[c * K + K - 1]);
        for (int k = 0; k < K - 1; ++k) {
          int lag = (K - 1 - k) * DIL;
          acc += hist[SLEN - lag] * bf16_to_f32_host(hw[c * K + k]);
        }
        float ref = acc / (1.0f + std::exp(-acc));
        check_close("causal_conv1d_dil3", bf16_to_f32_host(ho[t * C + c]), ref, 2e-2f);
        for (int i = 0; i < SLEN - 1; ++i) hist[i] = hist[i + 1];
        hist[SLEN - 1] = xt;
      }
    }
  }

  /* 3. Gated DeltaNet Recurrent Rule (multi-step T=3, Hk=2, Hv=4, Dk=128, Dv=128) */
  {
    constexpr int T = 3, Hk = 2, Hv = 4, Dk = 128, Dv = 128;
    constexpr int CD = 2 * Hk * Dk + Hv * Dv;
    std::vector<uint16_t> hqkv(T * CD), ha(T * Hv), hb(T * Hv), hal(Hv), hdt(Hv), ho(T * Hv * Dv);
    for (int i = 0; i < T * CD; ++i) hqkv[i] = f32_to_bf16_rn_host(0.2f * std::sin(0.07f * i));
    for (int i = 0; i < T * Hv; ++i) { ha[i] = f32_to_bf16_rn_host(-0.5f + 0.1f * i); hb[i] = f32_to_bf16_rn_host(0.3f * i); }
    for (int i = 0; i < Hv; ++i) { hal[i] = f32_to_bf16_rn_host(-1.0f + 0.2f * i); hdt[i] = f32_to_bf16_rn_host(0.5f); }
    std::vector<float> hS(Hv * Dk * Dv, 0.0f);
    DevBuf dqkv, da, db, dal, ddt, dS, dout;
    dqkv.upload(hqkv.data(), hqkv.size() * 2);
    da.upload(ha.data(), ha.size() * 2);
    db.upload(hb.data(), hb.size() * 2);
    dal.upload(hal.data(), hal.size() * 2);
    ddt.upload(hdt.data(), hdt.size() * 2);
    dS.upload(hS.data(), hS.size() * 4);
    dout.alloc(ho.size() * 2);
    if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dqkv.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dal.ptr, .dt_bias_bf16 = ddt.ptr, .state_f32 = static_cast<float*>(dS.ptr), .num_tokens_or_seqs = T, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dout.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: gated_delta_rule exec\n");
      return 1;
    }
    /* CPU reference */
    for (int hv = 0; hv < Hv; ++hv) {
      int hk = hv / (Hv / Hk);
      std::vector<float> S(Dk * Dv, 0.0f);
      float a_exp = std::exp(bf16_to_f32_host(hal[hv]));
      float dt_b = bf16_to_f32_host(hdt[hv]);
      for (int t = 0; t < T; ++t) {
        std::vector<float> q(Dk), k(Dk), v(Dv);
        float q2 = 0.0f, k2 = 0.0f;
        for (int j = 0; j < Dk; ++j) {
          q[j] = bf16_to_f32_host(hqkv[t * CD + hk * Dk + j]);
          k[j] = bf16_to_f32_host(hqkv[t * CD + Hk * Dk + hk * Dk + j]);
          q2 += q[j] * q[j];
          k2 += k[j] * k[j];
        }
        float iq = 1.0f / std::sqrt(q2 + 1e-6f) / std::sqrt(static_cast<float>(Dk));
        float ik = 1.0f / std::sqrt(k2 + 1e-6f);
        for (int j = 0; j < Dk; ++j) { q[j] *= iq; k[j] *= ik; }
        for (int j = 0; j < Dv; ++j) v[j] = bf16_to_f32_host(hqkv[t * CD + 2 * Hk * Dk + hv * Dv + j]);
        float av = bf16_to_f32_host(ha[t * Hv + hv]) + dt_b;
        float g = -a_exp * std::log1p(std::exp(av));
        float dec = std::exp(g);
        float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32_host(hb[t * Hv + hv])));
        for (int j = 0; j < Dk * Dv; ++j) S[j] *= dec;
        std::vector<float> kv(Dv, 0.0f);
        for (int j = 0; j < Dk; ++j)
          for (int d = 0; d < Dv; ++d) kv[d] += S[j * Dv + d] * k[j];
        for (int j = 0; j < Dk; ++j)
          for (int d = 0; d < Dv; ++d) S[j * Dv + d] += k[j] * ((v[d] - kv[d]) * beta);
        for (int d = 0; d < Dv; d += 31) {
          float o = 0.0f;
          for (int j = 0; j < Dk; ++j) o += S[j * Dv + d] * q[j];
          check_close("gated_delta_rule", bf16_to_f32_host(ho[(t * Hv + hv) * Dv + d]), o, 1e-2f);
        }
      }
    }
  }

  /* 4. BF16 GEMM (both small-M=2 and tiled Prefill M=17) */
  {
    for (int M : {2, 17}) {
      constexpr int N = 96, K = 128;
      std::vector<uint16_t> ha(M * K), hb(N * K), hd(M * N);
      for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16_rn_host(0.15f * std::sin(0.09f * i));
      for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16_rn_host(0.15f * std::cos(0.07f * i));
      DevBuf da, db, dd;
      da.upload(ha.data(), ha.size() * 2);
      db.upload(hb.data(), hb.size() * 2);
      dd.alloc(hd.size() * 2);
      if (loom_cuda_gemm_bf16(stream, da.ptr, db.ptr, nullptr, M, N, K, 1.0f, 0.0f, dd.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, hd.data(), dd.ptr, hd.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: gemm_bf16 M=%d\n", M);
        return 1;
      }
      for (int m = 0; m < M; m += 5) {
        for (int n = 0; n < N; n += 19) {
          float ref = 0.0f;
          for (int k = 0; k < K; ++k) ref += bf16_to_f32_host(ha[m * K + k]) * bf16_to_f32_host(hb[n * K + k]);
          check_close("gemm_bf16", bf16_to_f32_host(hd[m * N + n]), ref, 2e-2f);
        }
      }
    }
  }

  /* 5. NVFP4 Linear + Fused NVFP4 Top-K MoE (Metal linear scales!) */
  if (loom_device_nvfp4_scales_are_linear()) {
    constexpr int T = 2, D = 2048, I = 512, E = 8, K_TOP = 2;
    const size_t gw_bytes = static_cast<size_t>(I) * (D / 2);
    const size_t gs_bytes = static_cast<size_t>(I) * (D / 16);
    const size_t dw_bytes = static_cast<size_t>(D) * (I / 2);
    const size_t ds_bytes = static_cast<size_t>(D) * (I / 16);
    const size_t exp_bytes = (gw_bytes + gs_bytes) * 2 + dw_bytes + ds_bytes;
    std::vector<uint8_t> hslab(E * exp_bytes, 0);
    std::vector<uint16_t> hx(T * D), ho(T * D);
    for (int i = 0; i < T * D; ++i) hx[i] = f32_to_bf16_rn_host(0.05f * std::sin(0.013f * i));

    /* Fill expert 3 & 5 with deterministic E2M1 + FP8 scales */
    for (int e = 0; e < E; ++e) {
      uint8_t* base = hslab.data() + static_cast<size_t>(e) * exp_bytes;
      for (size_t i = 0; i < gw_bytes; ++i) base[i] = static_cast<uint8_t>(((i + e) & 7u) | (((i * 3 + e) & 7u) << 4));
      for (size_t i = 0; i < gs_bytes; ++i) base[gw_bytes + i] = encode_fp8_e4m3_simple(0.25f);
      uint8_t* up = base + gw_bytes + gs_bytes;
      for (size_t i = 0; i < gw_bytes; ++i) up[i] = static_cast<uint8_t>(((i * 5 + e) & 7u) | (((i + 2 + e) & 7u) << 4));
      for (size_t i = 0; i < gs_bytes; ++i) up[gw_bytes + i] = encode_fp8_e4m3_simple(0.25f);
      uint8_t* dn = up + gw_bytes + gs_bytes;
      for (size_t i = 0; i < dw_bytes; ++i) dn[i] = static_cast<uint8_t>(((i + e * 2) & 7u) | (((i * 7 + e) & 7u) << 4));
      for (size_t i = 0; i < ds_bytes; ++i) dn[dw_bytes + i] = encode_fp8_e4m3_simple(0.25f);
    }

    DevBuf dslab, dx, dids, dwts, dout;
    dslab.upload(hslab.data(), hslab.size());
    dx.upload(hx.data(), hx.size() * 2);
    int32_t hids[T * K_TOP] = {3, 5, 1, 6};
    float hwts[T * K_TOP] = {0.6f, 0.4f, 0.7f, 0.3f};
    dids.upload(hids, sizeof(hids));
    dwts.upload(hwts, sizeof(hwts));
    dout.alloc(ho.size() * 2);

    std::vector<LoomNvfp4ExpertPtrs> ptrs(E);
    const uint8_t* dbase = static_cast<const uint8_t*>(dslab.ptr);
    for (int e = 0; e < E; ++e) {
      const uint8_t* eb = dbase + static_cast<size_t>(e) * exp_bytes;
      ptrs[e].gate_w = eb;
      ptrs[e].gate_sf = eb + gw_bytes;
      ptrs[e].gate_scale2 = 0.5f;
      ptrs[e].up_w = eb + gw_bytes + gs_bytes;
      ptrs[e].up_sf = eb + 2 * gw_bytes + gs_bytes;
      ptrs[e].up_scale2 = 0.5f;
      ptrs[e].down_w = eb + 2 * (gw_bytes + gs_bytes);
      ptrs[e].down_sf = eb + 2 * (gw_bytes + gs_bytes) + dw_bytes;
      ptrs[e].down_scale2 = 0.5f;
    }

    if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K_TOP, D, I, dout.ptr) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: nvfp4_moe_topk exec\n");
      return 1;
    }

    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    /* Spot-check exact CPU reference on token 0, dim 0 and 123 */
    for (int d_chk : {0, 123}) {
      float ref_out = 0.0f;
      for (int ki = 0; ki < K_TOP; ++ki) {
        int e = hids[ki];
        float wt = hwts[ki];
        const uint8_t* eb = hslab.data() + static_cast<size_t>(e) * exp_bytes;
        const uint8_t* gw = eb;
        const uint8_t* gs = eb + gw_bytes;
        const uint8_t* uw = eb + gw_bytes + gs_bytes;
        const uint8_t* us = eb + 2 * gw_bytes + gs_bytes;
        const uint8_t* dw = eb + 2 * (gw_bytes + gs_bytes);
        const uint8_t* ds = eb + 2 * (gw_bytes + gs_bytes) + dw_bytes;
        std::vector<float> mid(I, 0.0f);
        for (int i = 0; i < I; ++i) {
          float gv = 0.0f, uv = 0.0f;
          for (int blk = 0; blk < D / 16; ++blk) {
            float gsc = decode_fp8_e4m3_ref(gs[i * (D / 16) + blk]) * 0.5f;
            float usc = decode_fp8_e4m3_ref(us[i * (D / 16) + blk]) * 0.5f;
            float gb = 0.0f, ub = 0.0f;
            for (int j = 0; j < 8; ++j) {
              uint8_t gb8 = gw[i * (D / 2) + blk * 8 + j];
              uint8_t ub8 = uw[i * (D / 2) + blk * 8 + j];
              float x0 = bf16_to_f32_host(hx[blk * 16 + 2 * j]);
              float x1 = bf16_to_f32_host(hx[blk * 16 + 2 * j + 1]);
              gb += x0 * kLut[gb8 & 0xFu] + x1 * kLut[gb8 >> 4];
              ub += x0 * kLut[ub8 & 0xFu] + x1 * kLut[ub8 >> 4];
            }
            gv += gb * gsc;
            uv += ub * usc;
          }
          mid[i] = bf16_to_f32_host(f32_to_bf16_rn_host((gv / (1.0f + std::exp(-gv))) * uv));
        }
        float dv = 0.0f;
        for (int blk = 0; blk < I / 16; ++blk) {
          float dsc = decode_fp8_e4m3_ref(ds[d_chk * (I / 16) + blk]) * 0.5f;
          float db = 0.0f;
          for (int j = 0; j < 8; ++j) {
            uint8_t db8 = dw[d_chk * (I / 2) + blk * 8 + j];
            db += mid[blk * 16 + 2 * j] * kLut[db8 & 0xFu] + mid[blk * 16 + 2 * j + 1] * kLut[db8 >> 4];
          }
          dv += db * dsc;
        }
        ref_out += dv * wt;
      }
      const float ref_bf16 = bf16_to_f32_host(f32_to_bf16_rn_host(ref_out));
      check_close("nvfp4_moe_topk", bf16_to_f32_host(ho[d_chk]), ref_bf16,
                  std::max(5e-2f, 0.01f * std::fabs(ref_bf16)));
    }

    /* Cold-memory Metal 4 NVFP4 MoE bandwidth microbenchmark:
     * Qwen4-35B-A3B shape (T=1, K=8, D=2048, I=512 -> 14.16 MiB/layer) across 40 layers (~566 MiB total, exceeds SLC!). */
    const int E_b = 64, K_b = 8;
    DevBuf dslab_b, dids_b, dwts_b;
    dslab_b.alloc(static_cast<size_t>(E_b) * exp_bytes);
    std::vector<LoomNvfp4ExpertPtrs> ptrs_b(E_b);
    for (int e = 0; e < E_b; ++e) {
      const uint8_t* eb = static_cast<const uint8_t*>(dslab_b.ptr) + static_cast<size_t>(e) * exp_bytes;
      ptrs_b[e].gate_w = eb;
      ptrs_b[e].gate_sf = eb + gw_bytes;
      ptrs_b[e].gate_scale2 = 0.5f;
      ptrs_b[e].up_w = eb + gw_bytes + gs_bytes;
      ptrs_b[e].up_sf = eb + 2 * gw_bytes + gs_bytes;
      ptrs_b[e].up_scale2 = 0.5f;
      ptrs_b[e].down_w = eb + 2 * (gw_bytes + gs_bytes);
      ptrs_b[e].down_sf = eb + 2 * (gw_bytes + gs_bytes) + dw_bytes;
      ptrs_b[e].down_scale2 = 0.5f;
    }
    int32_t hids_b[8] = {0, 7, 15, 23, 31, 39, 47, 55};
    float hwts_b[8] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
    dids_b.upload(hids_b, sizeof(hids_b));
    dwts_b.upload(hwts_b, sizeof(hwts_b));
    /* Warmup once to compile/cache expert desc table */
    loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids_b.ptr), static_cast<const float*>(dwts_b.ptr), 1, K_b, D, I, dout.ptr);
    loom_cuda_stream_sync(stream);

    const int iters = 40;
    const uint64_t t0 = loom::pal::monotonic_ns();
    for (int it = 0; it < iters; ++it) {
      loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids_b.ptr), static_cast<const float*>(dwts_b.ptr), 1, K_b, D, I, dout.ptr);
    }
    loom_cuda_stream_sync(stream);
    const double dt_s = static_cast<double>(loom::pal::monotonic_ns() - t0) / 1e9;
    const double bytes_moved = static_cast<double>(iters) * K_b * static_cast<double>(exp_bytes);
    std::printf("[Bench] Metal NVFP4 MoE (T=1, K=8, D=2048, I=512, 40x batched): %.2f us/layer, %.1f GB/s\n",
                (dt_s / iters) * 1e6, (bytes_moved / dt_s) / 1e9);

    /* Benchmark BF16 Dense GEMV (q_proj / in_proj_qkv shape: M=1, N=8192, K=2048 = 33.55 MB x 20 = 671 MB) */
    {
      const int BN = 8192, BK = 2048;
      DevBuf dba, dbb, dbd;
      dba.alloc(BK * 2);
      dbb.alloc(static_cast<size_t>(BN) * BK * 2);
      dbd.alloc(BN * 2);
      loom_cuda_gemm_bf16(stream, dba.ptr, dbb.ptr, nullptr, 1, BN, BK, 1.0f, 0.0f, dbd.ptr);
      loom_cuda_stream_sync(stream);
      const int biters = 20;
      const uint64_t bt0 = loom::pal::monotonic_ns();
      for (int it = 0; it < biters; ++it) {
        loom_cuda_gemm_bf16(stream, dba.ptr, dbb.ptr, nullptr, 1, BN, BK, 1.0f, 0.0f, dbd.ptr);
      }
      loom_cuda_stream_sync(stream);
      const double bdt = static_cast<double>(loom::pal::monotonic_ns() - bt0) / 1e9;
      const double bbytes = static_cast<double>(biters) * static_cast<double>(BN) * BK * 2.0;
      std::printf("[Bench] Metal BF16 GEMV (M=1, N=8192, K=2048, 20x batched): %.2f us/call, %.1f GB/s\n",
                  (bdt / biters) * 1e6, (bbytes / bdt) / 1e9);

      /* Benchmark Metal 4 simdgroup_bfloat8x8 Prefill GEMM (M=128, N=8192, K=2048) */
      const int PM = 128;
      DevBuf dpa, dpd;
      dpa.alloc(static_cast<size_t>(PM) * BK * 2);
      dpd.alloc(static_cast<size_t>(PM) * BN * 2);
      loom_cuda_gemm_bf16(stream, dpa.ptr, dbb.ptr, nullptr, PM, BN, BK, 1.0f, 0.0f, dpd.ptr);
      loom_cuda_stream_sync(stream);
      const int piters = 20;
      const uint64_t pt0 = loom::pal::monotonic_ns();
      for (int it = 0; it < piters; ++it) {
        loom_cuda_gemm_bf16(stream, dpa.ptr, dbb.ptr, nullptr, PM, BN, BK, 1.0f, 0.0f, dpd.ptr);
      }
      loom_cuda_stream_sync(stream);
      const double pdt = static_cast<double>(loom::pal::monotonic_ns() - pt0) / 1e9;
      const double pflops = static_cast<double>(piters) * 2.0 * PM * BN * BK;
      std::printf("[Bench] Metal BF16 simdgroup GEMM (M=128, N=8192, K=2048): %.2f us/call, %.2f TFLOPS\n",
                  (pdt / piters) * 1e6, (pflops / pdt) / 1e12);

      if (std::getenv("LOOM_BENCH") != nullptr) {
        /* 1. BF16 GEMM M=8 (DFlash2 K=7 verify & draft shapes) */
        auto bench_bf16 = [&](const char* tag, int bm, int bn, int bk, int nit) {
          DevBuf ba, bb, bd;
          ba.alloc(static_cast<size_t>(bm) * bk * 2);
          bb.alloc(static_cast<size_t>(bn) * bk * 2);
          bd.alloc(static_cast<size_t>(bm) * bn * 2);
          for (int w = 0; w < 3; ++w) {
            loom_cuda_gemm_bf16(stream, ba.ptr, bb.ptr, nullptr, bm, bn, bk, 1.0f, 0.0f, bd.ptr);
          }
          loom_cuda_stream_sync(stream);
          const uint64_t t_a = loom::pal::monotonic_ns();
          for (int it = 0; it < nit; ++it) {
            loom_cuda_gemm_bf16(stream, ba.ptr, bb.ptr, nullptr, bm, bn, bk, 1.0f, 0.0f, bd.ptr);
          }
          loom_cuda_stream_sync(stream);
          const double dt = static_cast<double>(loom::pal::monotonic_ns() - t_a) / 1e9;
          const double bw = (static_cast<double>(nit) * static_cast<double>(bn) * bk * 2.0 / dt) / 1e9;
          std::printf("[Bench] %s (M=%d N=%d K=%d): %.2f us/call, %.1f GB/s\n",
                      tag, bm, bn, bk, (dt / nit) * 1e6, bw);
        };
        bench_bf16("BF16 GEMV in_proj", 1, 10240, 2048, 20);
        bench_bf16("BF16 GEMM in_proj", 8, 10240, 2048, 20);
        bench_bf16("BF16 GEMV out_proj", 1, 2048, 4096, 20);
        bench_bf16("BF16 GEMM out_proj", 8, 2048, 4096, 20);
        bench_bf16("BF16 GEMV shared_gu", 1, 1025, 2048, 40);
        bench_bf16("BF16 GEMM shared_gu", 8, 1025, 2048, 40);
        bench_bf16("BF16 GEMV lm_head", 1, 248320, 2048, 6);
        bench_bf16("BF16 GEMM lm_head", 8, 248320, 2048, 6);
        bench_bf16("BF16 GEMV hc_down", 1, 260, 8192, 80);
        bench_bf16("BF16 GEMM hc_down", 8, 260, 8192, 80);

        /* 1b. NVFP4 Draft lm_head (M=1 MTP & M=6 DFlash2, N=248320, K=2048) */
        {
          const int VN = 248320, VK = 2048;
          DevBuf da6, dw4, dsf, do6;
          da6.alloc(static_cast<size_t>(6) * VK * 2);
          dw4.alloc(static_cast<size_t>(VN) * (VK / 2));
          dsf.alloc(static_cast<size_t>(VN) * (VK / 16));
          do6.alloc(static_cast<size_t>(6) * VN * 4);
          for (int bm : {1, 6}) {
            for (int w = 0; w < 2; ++w) {
              loom_dev_get_ext_qwen4()->nvfp4_linear_f32out(stream, da6.ptr, dw4.ptr, dsf.ptr, 0.5f, bm, VN, VK, static_cast<float*>(do6.ptr));
            }
            loom_cuda_stream_sync(stream);
            const uint64_t tn0 = loom::pal::monotonic_ns();
            for (int it = 0; it < 8; ++it) {
              loom_dev_get_ext_qwen4()->nvfp4_linear_f32out(stream, da6.ptr, dw4.ptr, dsf.ptr, 0.5f, bm, VN, VK, static_cast<float*>(do6.ptr));
            }
            loom_cuda_stream_sync(stream);
            const double dtn = static_cast<double>(loom::pal::monotonic_ns() - tn0) / 1e9;
            const double nbytes = 8.0 * static_cast<double>(VN) * (VK / 2.0 + VK / 16.0);
            std::printf("[Bench] NVFP4 Linear lm_head (M=%d N=%d K=%d): %.2f us/call, %.1f GB/s\n",
                        bm, VN, VK, (dtn / 8.0) * 1e6, (nbytes / dtn) / 1e9);
          }
        }
        /* 1c. HC up_mix (M=1 & M=8, HC=4, D=2048, LR=256) */
        {
          const int HC = 4, HD = 2048, LR = 256;
          DevBuf dhn, ddn, dupw, dout_hc;
          dhn.alloc(static_cast<size_t>(8) * HC * HD * 2);
          ddn.alloc(static_cast<size_t>(8) * (LR + HC) * 2);
          dupw.alloc(static_cast<size_t>(HC) * HD * LR * 2);
          dout_hc.alloc(static_cast<size_t>(8) * HD * 2);
          for (int bm : {1, 8}) {
            for (int w = 0; w < 3; ++w) {
              loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, dhn.ptr, ddn.ptr, LR + HC, dupw.ptr, bm, HC, HD, LR, dout_hc.ptr);
            }
            loom_cuda_stream_sync(stream);
            const uint64_t th0 = loom::pal::monotonic_ns();
            for (int it = 0; it < 80; ++it) {
              loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, dhn.ptr, ddn.ptr, LR + HC, dupw.ptr, bm, HC, HD, LR, dout_hc.ptr);
            }
            loom_cuda_stream_sync(stream);
            const double dth = static_cast<double>(loom::pal::monotonic_ns() - th0) / 1e9;
            const double hbytes = 80.0 * static_cast<double>(HC) * HD * LR * 2.0;
            std::printf("[Bench] HC up_mix (M=%d, 80x): %.2f us/call (80x=%.2f ms), %.1f GB/s\n",
                        bm, (dth / 80.0) * 1e6, dth * 1e3, (hbytes / dth) / 1e9);
          }
        }
        /* 1d. Gated DeltaNet Recurrent Rule (T=1 & T=8, Hk=16, Hv=32, Dk=128, Dv=128) */
        {
          const int Hk = 16, Hv = 32, Dk = 128, Dv = 128, CD = 2 * Hk * Dk + Hv * Dv;
          DevBuf dqkv, da, db, dal, ddt, dS, dout_g;
          dqkv.alloc(static_cast<size_t>(8) * CD * 2);
          da.alloc(static_cast<size_t>(8) * Hv * 2);
          db.alloc(static_cast<size_t>(8) * Hv * 2);
          dal.alloc(static_cast<size_t>(Hv) * 2);
          ddt.alloc(static_cast<size_t>(Hv) * 2);
          dS.alloc(static_cast<size_t>(Hv) * Dk * Dv * 4);
          dout_g.alloc(static_cast<size_t>(8) * Hv * Dv * 2);
          for (int bt : {1, 8}) {
            for (int w = 0; w < 3; ++w) {
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dqkv.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dal.ptr, .dt_bias_bf16 = ddt.ptr, .state_f32 = static_cast<float*>(dS.ptr), .num_tokens_or_seqs = bt, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dout_g.ptr});
            }
            loom_cuda_stream_sync(stream);
            const uint64_t tg0 = loom::pal::monotonic_ns();
            for (int it = 0; it < 30; ++it) {
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dqkv.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dal.ptr, .dt_bias_bf16 = ddt.ptr, .state_f32 = static_cast<float*>(dS.ptr), .num_tokens_or_seqs = bt, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dout_g.ptr});
            }
            loom_cuda_stream_sync(stream);
            const double dtg = static_cast<double>(loom::pal::monotonic_ns() - tg0) / 1e9;
            const double gbytes = 30.0 * static_cast<double>(Hv) * Dk * Dv * 8.0;
            std::printf("[Bench] Gated DeltaNet (T=%d, 30x): %.2f us/layer (30L=%.2f ms), %.1f GB/s\n",
                        bt, (dtg / 30.0) * 1e6, dtg * 1e3, (gbytes / dtg) / 1e9);
          }
        }

        /* 2. NVFP4 MoE T=1 (warm clocks) & T=8 (realistic ~40 unique experts out of 64 slots) */
        {
          for (int w = 0; w < 3; ++w) {
            loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids_b.ptr), static_cast<const float*>(dwts_b.ptr), 1, K_b, D, I, dout.ptr);
          }
          loom_cuda_stream_sync(stream);
          const uint64_t tm1 = loom::pal::monotonic_ns();
          for (int it = 0; it < 40; ++it) {
            loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids_b.ptr), static_cast<const float*>(dwts_b.ptr), 1, K_b, D, I, dout.ptr);
          }
          loom_cuda_stream_sync(stream);
          const double dtm1 = static_cast<double>(loom::pal::monotonic_ns() - tm1) / 1e9;
          std::printf("[Bench] NVFP4 MoE Warm (T=1, K=8, D=2048, I=512): %.2f us/layer, %.1f GB/s\n",
                      (dtm1 / 40.0) * 1e6, (40.0 * K_b * static_cast<double>(exp_bytes) / dtm1) / 1e9);
        }
        const int T8 = 8;
        DevBuf dx8, dout8, dids8, dwts8;
        dx8.alloc(static_cast<size_t>(T8) * D * 2);
        dout8.alloc(static_cast<size_t>(T8) * D * 2);
        int32_t hids8[64];
        float hwts8[64];
        for (int t = 0; t < T8; ++t) {
          for (int k = 0; k < 8; ++k) {
            /* 40 unique experts: 24 cnt=1, 8 cnt=2, 8 cnt=3 -> 64 slots! */
            int idx = t * 8 + k;
            hids8[idx] = (idx < 24) ? idx : ((idx < 40) ? (24 + ((idx - 24) % 8)) : (32 + ((idx - 40) % 8)));
            hwts8[idx] = 0.125f;
          }
        }
        dids8.upload(hids8, sizeof(hids8));
        dwts8.upload(hwts8, sizeof(hwts8));
        for (int w = 0; w < 3; ++w) {
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx8.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids8.ptr), static_cast<const float*>(dwts8.ptr), T8, K_b, D, I, dout8.ptr);
        }
        loom_cuda_stream_sync(stream);
        const uint64_t tm0 = loom::pal::monotonic_ns();
        for (int it = 0; it < 20; ++it) {
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx8.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids8.ptr), static_cast<const float*>(dwts8.ptr), T8, K_b, D, I, dout8.ptr);
        }
        loom_cuda_stream_sync(stream);
        const double dtm = static_cast<double>(loom::pal::monotonic_ns() - tm0) / 1e9;
        const double mbytes = 20.0 * 40.0 * static_cast<double>(exp_bytes);
        std::printf("[Bench] NVFP4 MoE (T=8, U=40/64, D=2048, I=512): %.2f us/layer, %.1f GB/s\n",
                    (dtm / 20.0) * 1e6, (mbytes / dtm) / 1e9);
        /* Also measure cold T=1 across 40 distinct experts (5x8) to know the true cold DRAM roofline! */
        {
          DevBuf dids_c[5];
          for (int g = 0; g < 5; ++g) {
            int32_t hi[8];
            for (int k = 0; k < 8; ++k) hi[k] = g * 8 + k;
            dids_c[g].upload(hi, sizeof(hi));
          }
          loom_cuda_stream_sync(stream);
          const uint64_t tc0 = loom::pal::monotonic_ns();
          for (int it = 0; it < 20; ++it) {
            for (int g = 0; g < 5; ++g) {
              loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, ptrs_b.data(), E_b, static_cast<const int32_t*>(dids_c[g].ptr), static_cast<const float*>(dwts_b.ptr), 1, K_b, D, I, dout.ptr);
            }
          }
          loom_cuda_stream_sync(stream);
          const double dtc = static_cast<double>(loom::pal::monotonic_ns() - tc0) / 1e9;
          std::printf("[Bench] NVFP4 MoE Cold (5x T=1, U=40, D=2048, I=512): %.2f us/40exp, %.1f GB/s\n",
                      (dtc / 20.0) * 1e6, (mbytes / dtc) / 1e9);
        }

        /* 3. Long-Ctx QSA FP8 Sparse Attention (KV=200K, topk=2051, T=1 & T=8) */
        {
          const int KV = 200000, TK = 2051, Hq = 16, Hkv = 2, HD = 256;
          DevBuf dq, dk, dks, dv, dvs, dp, dtk, do1;
          dq.alloc(static_cast<size_t>(8) * Hq * HD * 2);
          dk.alloc(static_cast<size_t>(KV) * Hkv * HD);
          dks.alloc(static_cast<size_t>(KV) * Hkv * (HD / 32) * 2);
          dv.alloc(static_cast<size_t>(KV) * Hkv * HD);
          dvs.alloc(static_cast<size_t>(KV) * Hkv * (HD / 32) * 2);
          do1.alloc(static_cast<size_t>(8) * Hq * HD * 2);
          std::vector<int32_t> hpos(8), htk(8 * TK);
          for (int t = 0; t < 8; ++t) {
            hpos[t] = KV - 8 + t;
            for (int j = 0; j < TK; ++j) htk[t * TK + j] = (j * 97) % KV;
          }
          dp.upload(hpos.data(), hpos.size() * sizeof(int32_t));
          dtk.upload(htk.data(), htk.size() * sizeof(int32_t));
          for (int bt : {1, 8}) {
            for (int w = 0; w < 3; ++w) {
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .k_sf_cache = dks.ptr, .v_cache = dv.ptr, .v_sf_cache = dvs.ptr, .q_positions_dev = static_cast<const int32_t*>(dp.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk.ptr), .topk_width = TK, .num_q_tokens = bt, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = 1.0f / 16.0f, .out_bf16 = do1.ptr});
            }
            loom_cuda_stream_sync(stream);
            const uint64_t tg0 = loom::pal::monotonic_ns();
            for (int it = 0; it < 20; ++it) {
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .k_sf_cache = dks.ptr, .v_cache = dv.ptr, .v_sf_cache = dvs.ptr, .q_positions_dev = static_cast<const int32_t*>(dp.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk.ptr), .topk_width = TK, .num_q_tokens = bt, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = 1.0f / 16.0f, .out_bf16 = do1.ptr});
            }
            loom_cuda_stream_sync(stream);
            const double dtg = static_cast<double>(loom::pal::monotonic_ns() - tg0) / 1e9;
            std::printf("[Bench] GQA FP8 Sparse (T=%d, KV=200K, topk=2051): %.2f us/layer (10L=%.2f ms)\n",
                        bt, (dtg / 20.0) * 1e6, (dtg / 20.0) * 10e3);
          }
        }

        /* 4. Long-Ctx 1M QSA Indexer Score + Radix Select (262,144 non-zero groups, T=1 & T=8) */
        {
          const int NG = 262144, IH = 4, ID = 128, R = 4, BUD = 2048;
          DevBuf diq, dik, dip, dikeys, ditk;
          std::vector<uint16_t> hiq(static_cast<size_t>(8) * IH * ID);
          std::vector<uint16_t> hik(static_cast<size_t>(NG) * ID);
          for (size_t i = 0; i < hiq.size(); ++i) hiq[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.031f * i + 0.1f));
          for (size_t g = 0; g < static_cast<size_t>(NG); ++g) {
            uint32_t h = static_cast<uint32_t>(g * 2654435761u);
            for (int d = 0; d < ID; ++d) {
              h = h * 1664525u + 1013904223u;
              float v = (static_cast<int32_t>(h >> 16) - 32768) * (1.0f / 32768.0f);
              hik[g * ID + d] = f32_to_bf16_rn_host(v);
            }
          }
          diq.upload(hiq.data(), hiq.size() * 2);
          dik.upload(hik.data(), hik.size() * 2);
          dikeys.alloc(static_cast<size_t>(8) * NG * sizeof(uint32_t));
          ditk.alloc(static_cast<size_t>(8) * (BUD + R - 1) * sizeof(int32_t));
          int32_t hpos[8];
          for (int t = 0; t < 8; ++t) hpos[t] = NG * R - 8 + t;
          dip.upload(hpos, sizeof(hpos));
          for (int bt : {1, 8}) {
            for (int w = 0; w < 2; ++w) {
              loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, diq.ptr, dik.ptr, static_cast<const int32_t*>(dip.ptr), bt, NG, NG, IH, ID, R, BUD, static_cast<uint32_t*>(dikeys.ptr), static_cast<int32_t*>(ditk.ptr));
            }
            loom_cuda_stream_sync(stream);
            const uint64_t ti0 = loom::pal::monotonic_ns();
            for (int it = 0; it < 10; ++it) {
              loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, diq.ptr, dik.ptr, static_cast<const int32_t*>(dip.ptr), bt, NG, NG, IH, ID, R, BUD, static_cast<uint32_t*>(dikeys.ptr), static_cast<int32_t*>(ditk.ptr));
            }
            loom_cuda_stream_sync(stream);
            const double dti = static_cast<double>(loom::pal::monotonic_ns() - ti0) / 1e9;
            std::printf("[Bench] QSA 1M Indexer+Radix (T=%d, NG=262144): %.2f us/layer (10L=%.2f ms)\n",
                        bt, (dti / 10.0) * 1e6, (dti / 10.0) * 10e3);
          }
        }
      }
    }
  }

  /* 6. QSA FlashDecoding GQA Attention (D=256, Hq=16, Hkv=2, exact FP64 reference check) */
  {
    const int T = 3, KV = 23, Hq = 16, Hkv = 2, D = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<uint16_t> hq(T * Hq * D), hk(KV * Hkv * D), hv(KV * Hkv * D), ho(T * Hq * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.017f * i));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.023f * i));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.031f * i + 0.4f));
    int32_t hpos[T] = {10, 17, 22};

    DevBuf dq, dk, dv, dpos, dout;
    dq.upload(hq.data(), hq.size() * 2);
    dk.upload(hk.data(), hk.size() * 2);
    dv.upload(hv.data(), hv.size() * 2);
    dpos.upload(hpos, sizeof(hpos));
    dout.alloc(ho.size() * 2);

    if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .v_cache = dv.ptr, .q_positions_dev = static_cast<const int32_t*>(dpos.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = T, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = dout.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: gqa_attn_bf16 dense exec\n");
      return 1;
    }

    for (int t = 0; t < T; ++t) {
      for (int hq_i : {0, 7, 8, 15}) {
        const int hkv_i = hq_i / (Hq / Hkv);
        const int lim = hpos[t] + 1;
        std::vector<double> sc(lim);
        double mx = -1e30;
        for (int kp = 0; kp < lim; ++kp) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(bf16_to_f32_host(hq[(t * Hq + hq_i) * D + d])) *
                   static_cast<double>(bf16_to_f32_host(hk[(kp * Hkv + hkv_i) * D + d]));
          }
          sc[kp] = dot * scale;
          mx = std::max(mx, sc[kp]);
        }
        double denom = 0.0;
        for (int kp = 0; kp < lim; ++kp) { sc[kp] = std::exp(sc[kp] - mx); denom += sc[kp]; }
        for (int d_chk : {0, 63, 128, 255}) {
          double ref = 0.0;
          for (int kp = 0; kp < lim; ++kp) {
            ref += (sc[kp] / denom) * static_cast<double>(bf16_to_f32_host(hv[(kp * Hkv + hkv_i) * D + d_chk]));
          }
          check_close("gqa_attn_dense", bf16_to_f32_host(ho[(t * Hq + hq_i) * D + d_chk]),
                      static_cast<float>(ref), 2e-2f);
        }
      }
    }
  }

  /* 7. Fused HC silu_scale + up_proj + hc_mix (exact match vs reference) */
  {
    const int T = 3, HC = 4, D = 64, LR = 32, STRIDE = LR + HC;
    std::vector<uint16_t> hnorm(T * HC * D), hdown(T * STRIDE), hup(HC * D * LR), ho(T * D);
    for (size_t i = 0; i < hnorm.size(); ++i) hnorm[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.05f * i));
    for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f32_to_bf16_rn_host(0.5f * std::cos(0.07f * i));
    for (size_t i = 0; i < hup.size(); ++i) hup[i] = f32_to_bf16_rn_host(0.2f * std::sin(0.03f * i + 0.1f));

    DevBuf dhn, ddn, dup, dout;
    dhn.upload(hnorm.data(), hnorm.size() * 2);
    ddn.upload(hdown.data(), hdown.size() * 2);
    dup.upload(hup.data(), hup.size() * 2);
    dout.alloc(ho.size() * 2);

    if (loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup.ptr, T, HC, D, LR, dout.ptr) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: hc_up_mix_bf16 exec\n");
      return 1;
    }
    for (int t = 0; t < T; ++t) {
      std::vector<float> ds(LR);
      for (int r = 0; r < LR; ++r) {
        float v = bf16_to_f32_host(hdown[t * STRIDE + r]) / static_cast<float>(HC);
        ds[r] = bf16_to_f32_host(f32_to_bf16_rn_host(v / (1.0f + std::exp(-v))));
      }
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int c = 0; c < HC; ++c) {
          float dot = 0.0f;
          for (int r = 0; r < LR; ++r) dot += ds[r] * bf16_to_f32_host(hup[(c * D + d) * LR + r]);
          float u = bf16_to_f32_host(f32_to_bf16_rn_host(dot));
          acc += (1.0f / (1.0f + std::exp(-u))) * bf16_to_f32_host(hnorm[(t * HC + c) * D + d]);
        }
        check_close("hc_up_mix", bf16_to_f32_host(ho[t * D + d]),
                    bf16_to_f32_host(f32_to_bf16_rn_host(acc / static_cast<float>(HC))), 2e-2f);
      }
    }
  }

  /* 8. NVFP4 Linear -> FP32 output (draft lm_head path) */
  {
    const int M = 2, N = 37, K = 64;
    std::vector<uint16_t> ha(M * K);
    std::vector<uint8_t> hw(N * (K / 2)), hsf(N * (K / 16));
    std::vector<float> ho(M * N, 0.0f);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.11f * i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(((i * 5 + 1) & 15) | (((i * 3 + 2) & 15) << 4));
    for (size_t i = 0; i < hsf.size(); ++i) hsf[i] = static_cast<uint8_t>(0x38 + (i % 7));
    const float s2 = 0.25f;

    DevBuf da, dw, dsf, dout;
    da.upload(ha.data(), ha.size() * 2);
    dw.upload(hw.data(), hw.size());
    dsf.upload(hsf.data(), hsf.size());
    dout.alloc(ho.size() * sizeof(float));

    if (loom_dev_get_ext_qwen4()->nvfp4_linear_f32out(stream, da.ptr, dw.ptr, dsf.ptr, s2, M, N, K, static_cast<float*>(dout.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: nvfp4_linear_f32out exec\n");
      return 1;
    }
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double ref = 0.0;
        for (int blk = 0; blk < K / 16; ++blk) {
          double sc = decode_fp8_e4m3_ref(hsf[n * (K / 16) + blk]) * s2;
          double bsum = 0.0;
          for (int j = 0; j < 8; ++j) {
            uint8_t b = hw[n * (K / 2) + blk * 8 + j];
            bsum += bf16_to_f32_host(ha[m * K + blk * 16 + 2 * j]) * kLut[b & 15];
            bsum += bf16_to_f32_host(ha[m * K + blk * 16 + 2 * j + 1]) * kLut[b >> 4];
          }
          ref += bsum * sc;
        }
        check_close("nvfp4_linear_f32out", ho[m * N + n], static_cast<float>(ref), 2e-3f);
      }
    }
  }

  /* 9. Group-32 FP8 W8A16 Linear (small_n, mma8 M=1/6/8 0-ULP determinism, tiled prefill M=33)
   *    + NVFP4 MMA8 (M=1/6/8 0-ULP determinism, tiled M=33) + Fused HC FP8 up+mix (Metal linear backend). */
  if (loom_device_nvfp4_scales_are_linear()) {
    auto f32_to_f16_simple = [](float x) -> uint16_t {
      uint32_t f = 0;
      std::memcpy(&f, &x, sizeof(f));
      uint32_t sign = (f >> 16) & 0x8000u;
      int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
      uint32_t mant = (f >> 13) & 0x3FFu;
      if (exp <= 0) return static_cast<uint16_t>(sign);
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
    };
    auto f16_to_f32_simple = [](uint16_t h) -> float {
      uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
      uint32_t exp = (h >> 10) & 0x1Fu;
      uint32_t mant = h & 0x3FFu;
      if (exp == 0u) return 0.0f;
      uint32_t fb = sign | ((exp + 112u) << 23) | (mant << 13);
      float out = 0.0f;
      std::memcpy(&out, &fb, sizeof(out));
      return out;
    };

    /* 9a. FP8-G32 (N=1280, odd small_n N=1025, large odd N=4101 SM120 TC, K=2048 + SwiGLU outliers |a|=3500)
     *     T=1 == T=6 == T=8 0-ULP bit-exactness + M=33 tiled prefill */
    for (int test_n : {1280, 1025, 4101}) {
      const int N = test_n, K = 2048, NG = K / 32;
      std::vector<uint16_t> ha(33 * K), hsf(N * NG);
      std::vector<uint8_t> hw(N * K);
      for (size_t i = 0; i < ha.size(); ++i) {
        float v = ((i % 257) == 0) ? (3500.0f * ((i & 1) ? 1.0f : -1.0f)) : (0.15f * std::sin(0.017f * i));
        ha[i] = f32_to_bf16_rn_host(v);
      }
      for (size_t i = 0; i < hw.size(); ++i) {
        static constexpr uint8_t kCodes[8] = {0x38, 0x3C, 0x40, 0xB8, 0xBC, 0xC0, 0x30, 0xB0};
        hw[i] = kCodes[(i * 7 + (i >> 5)) & 7];
      }
      for (size_t i = 0; i < hsf.size(); ++i) {
        hsf[i] = f32_to_f16_simple((0.02f + 0.005f * static_cast<float>(i % 9)) * 256.0f);
      }

      DevBuf da, dw, dsf, do1, do6, do8, do33, dof1, dof8;
      da.upload(ha.data(), ha.size() * 2);
      dw.upload(hw.data(), hw.size());
      dsf.upload(hsf.data(), hsf.size() * 2);
      do1.alloc(1 * N * 2);
      do6.alloc(6 * N * 2);
      do8.alloc(8 * N * 2);
      do33.alloc(33 * N * 2);
      dof1.alloc(1 * N * sizeof(float));
      dof8.alloc(8 * N * sizeof(float));

      std::vector<uint16_t> ho1(N), ho6(6 * N), ho8(8 * N), ho33(33 * N);
      std::vector<float> hof1(N), hof8(8 * N);
      if (loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, 1, N, K, 0.0f, do1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, 6, N, K, 0.0f, do6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, 8, N, K, 0.0f, do8.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, 33, N, K, 0.0f, do33.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_f32out(stream, da.ptr, dw.ptr, dsf.ptr, 1, N, K, static_cast<float*>(dof1.ptr)) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_f32out(stream, da.ptr, dw.ptr, dsf.ptr, 8, N, K, static_cast<float*>(dof8.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), do6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho8.data(), do8.ptr, ho8.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho33.data(), do33.ptr, ho33.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hof1.data(), dof1.ptr, hof1.size() * sizeof(float)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hof8.data(), dof8.ptr, hof8.size() * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: fp8_g32_linear exec\n");
        return 1;
      }

      /* 0-ULP SPEC-EXACT: row 0 must be bit-identical across T=1, T=6, T=8! */
      for (int n = 0; n < N; ++n) {
        if (ho1[n] != ho6[n] || ho1[n] != ho8[n]) {
          std::fprintf(stderr, "FAIL [fp8_g32_bf16_0ulp N=%d] n=%d t1=0x%04x t6=0x%04x t8=0x%04x\n",
                       N, n, ho1[n], ho6[n], ho8[n]);
          ++g_fail;
          break;
        }
        uint32_t b1 = 0, b8 = 0;
        std::memcpy(&b1, &hof1[n], 4);
        std::memcpy(&b8, &hof8[n], 4);
        if (b1 != b8) {
          std::fprintf(stderr, "FAIL [fp8_g32_f32_0ulp N=%d] n=%d t1=%.6f (0x%08x) t8=%.6f (0x%08x)\n",
                       N, n, hof1[n], b1, hof8[n], b8);
          ++g_fail;
          break;
        }
      }
      /* Accuracy vs CPU FP64 reference (verifying zero FP16 overflow on |a|=3500!) */
      for (int n = 0; n < N; n += 137) {
        double ref0 = 0.0, ref32 = 0.0;
        for (int g = 0; g < NG; ++g) {
          double sc = static_cast<double>(f16_to_f32_simple(hsf[n * NG + g])) / 256.0;
          double s0 = 0.0, s32 = 0.0;
          for (int i = 0; i < 32; ++i) {
            double wv = decode_fp8_e4m3_ref(hw[n * K + g * 32 + i]);
            s0 += bf16_to_f32_host(ha[g * 32 + i]) * wv;
            s32 += bf16_to_f32_host(ha[32 * K + g * 32 + i]) * wv;
          }
          ref0 += s0 * sc;
          ref32 += s32 * sc;
        }
        check_close("fp8_g32_f32_outlier", hof1[n], static_cast<float>(ref0), 1e-1f);
        check_close("fp8_g32_tiled33_bf16", bf16_to_f32_host(ho33[32 * N + n]), static_cast<float>(ref32), 4.5f);
      }
    }

    /* 9b. NVFP4 (N=1280 & small_n N=1025, K=2048 + SwiGLU outliers) T=1 == T=6 == T=8 0-ULP determinism + M=33 */
    for (int test_n : {1280, 1025}) {
      const int N = test_n, K = 2048;
      std::vector<uint16_t> ha(33 * K);
      std::vector<uint8_t> hw(N * (K / 2)), hsf(N * (K / 16));
      for (size_t i = 0; i < ha.size(); ++i) {
        float v = ((i % 257) == 0) ? (3500.0f * ((i & 1) ? 1.0f : -1.0f)) : (0.15f * std::cos(0.019f * i));
        ha[i] = f32_to_bf16_rn_host(v);
      }
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(((i * 5 + 1) & 15) | (((i * 3 + 2) & 15) << 4));
      for (size_t i = 0; i < hsf.size(); ++i) hsf[i] = static_cast<uint8_t>(0x30 + (i % 9));
      const float s2 = 0.05f;

      DevBuf da, dw, dsf, do1, do6, do8, do33;
      da.upload(ha.data(), ha.size() * 2);
      dw.upload(hw.data(), hw.size());
      dsf.upload(hsf.data(), hsf.size());
      do1.alloc(1 * N * 2);
      do6.alloc(6 * N * 2);
      do8.alloc(8 * N * 2);
      do33.alloc(33 * N * 2);
      std::vector<uint16_t> ho1(N), ho6(6 * N), ho8(8 * N), ho33(33 * N);
      if (loom_dev_get_ext_qwen4()->nvfp4_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, s2, 1, N, K, do1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, s2, 6, N, K, do6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, s2, 8, N, K, do8.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_linear_bf16(stream, da.ptr, dw.ptr, dsf.ptr, s2, 33, N, K, do33.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), do6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho8.data(), do8.ptr, ho8.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho33.data(), do33.ptr, ho33.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: nvfp4_linear exec\n");
        return 1;
      }
      for (int n = 0; n < N; ++n) {
        if (ho1[n] != ho6[n] || ho1[n] != ho8[n]) {
          std::fprintf(stderr, "FAIL [nvfp4_0ulp N=%d] n=%d t1=0x%04x t6=0x%04x t8=0x%04x\n",
                       N, n, ho1[n], ho6[n], ho8[n]);
          ++g_fail;
          break;
        }
      }
      for (int n = 0; n < N; n += 113) {
        check_close("nvfp4_vs_tiled", bf16_to_f32_host(ho1[n]), bf16_to_f32_host(ho33[n]), 2.0f);
      }
    }

    /* 9c. Fused Group-32 FP8 HC up+mix (T=1 == T=6 == T=8 0-ULP + CPU FP64 reference) */
    {
      constexpr int T = 8, HC = 4, D = 64, LR = 256, STRIDE = LR + HC, NG = LR / 32;
      std::vector<uint16_t> hnorm(T * HC * D), hdown(T * STRIDE), hsf(HC * D * NG), ho1(D), ho6(6 * D), ho(T * D);
      std::vector<uint8_t> hup(HC * D * LR);
      for (size_t i = 0; i < hnorm.size(); ++i) hnorm[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.05f * i));
      for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f32_to_bf16_rn_host(0.5f * std::cos(0.07f * i));
      for (size_t i = 0; i < hup.size(); ++i) {
        static constexpr uint8_t kCodes[4] = {0x38, 0xB8, 0x34, 0xB4};
        hup[i] = kCodes[(i * 3 + 1) & 3];
      }
      for (size_t i = 0; i < hsf.size(); ++i) hsf[i] = f32_to_f16_simple(0.25f * 256.0f);

      DevBuf dhn, ddn, dup, dsf, dout1, dout6, dout;
      dhn.upload(hnorm.data(), hnorm.size() * 2);
      ddn.upload(hdown.data(), hdown.size() * 2);
      dup.upload(hup.data(), hup.size());
      dsf.upload(hsf.data(), hsf.size() * 2);
      dout1.alloc(ho1.size() * 2);
      dout6.alloc(ho6.size() * 2);
      dout.alloc(ho.size() * 2);

      if (loom_dev_get_ext_qwen4()->hc_up_mix_fp8_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup.ptr, dsf.ptr, 1, HC, D, LR, dout1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_up_mix_fp8_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup.ptr, dsf.ptr, 6, HC, D, LR, dout6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_up_mix_fp8_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup.ptr, dsf.ptr, T, HC, D, LR, dout.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), dout1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), dout6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: hc_up_mix_fp8 exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        if (ho1[d] != ho6[d] || ho1[d] != ho[d]) {
          std::fprintf(stderr, "FAIL [hc_up_mix_fp8_0ulp] d=%d t1=0x%04x t6=0x%04x t8=0x%04x\n",
                       d, ho1[d], ho6[d], ho[d]);
          ++g_fail;
          break;
        }
      }
      for (int t = 0; t < T; ++t) {
        std::vector<float> ds(LR);
        for (int r = 0; r < LR; ++r) {
          float v = bf16_to_f32_host(hdown[t * STRIDE + r]) / static_cast<float>(HC);
          ds[r] = bf16_to_f32_host(f32_to_bf16_rn_host(v / (1.0f + std::exp(-v))));
        }
        for (int d = 0; d < D; d += 7) {
          float acc = 0.0f;
          for (int c = 0; c < HC; ++c) {
            float dot = 0.0f;
            for (int g = 0; g < NG; ++g) {
              float sc = f16_to_f32_simple(hsf[(c * D + d) * NG + g]) / 256.0f;
              float gd = 0.0f;
              for (int i = 0; i < 32; ++i) gd += ds[g * 32 + i] * decode_fp8_e4m3_ref(hup[(c * D + d) * LR + g * 32 + i]);
              dot += gd * sc;
            }
            float u = bf16_to_f32_host(f32_to_bf16_rn_host(dot));
            acc += (1.0f / (1.0f + std::exp(-u))) * bf16_to_f32_host(hnorm[(t * HC + c) * D + d]);
          }
          check_close("hc_up_mix_fp8", bf16_to_f32_host(ho[t * D + d]),
                      bf16_to_f32_host(f32_to_bf16_rn_host(acc / static_cast<float>(HC))), 2e-2f);
        }
      }
    }

    /* 9d. Split Hit-First / Miss-Second & T=1 vs T=8 NVFP4 MoE M-invariance at strict 0-ULP! */
    {
      constexpr int T = 8, K = 8, D = 256, I = 128, E = 12;
      const size_t gu_w = static_cast<size_t>(I) * (D / 2);
      const size_t gu_s = static_cast<size_t>(I) * (D / 16);
      const size_t dn_w = static_cast<size_t>(D) * (I / 2);
      const size_t dn_s = static_cast<size_t>(D) * (I / 16);
      const size_t per_e = 2 * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E * per_e);
      for (size_t i = 0; i < hslab.size(); ++i) hslab[i] = static_cast<uint8_t>((i * 17 + 3) & 0x77);
      std::vector<uint16_t> hx(T * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.031f * i));
      std::vector<int32_t> hids(T * K), hhit(T * K, -1), hmiss(T * K, -1);
      std::vector<float> hwts(T * K);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          int e = (t * 3 + k) % E;
          hids[t * K + k] = e;
          hwts[t * K + k] = 0.05f + 0.02f * static_cast<float>(k);
          if (e < 8) hhit[t * K + k] = e;
          else hmiss[t * K + k] = e - 8;
        }
      }
      DevBuf dslab, dx, dids, dhit, dmiss, dwts, dout_t1, dout_full, dout_split;
      dslab.upload(hslab.data(), hslab.size());
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dhit.upload(hhit.data(), hhit.size() * 4);
      dmiss.upload(hmiss.data(), hmiss.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      dout_t1.alloc(D * 2);
      dout_full.alloc(T * D * 2);
      dout_split.alloc(T * D * 2);

      std::vector<LoomNvfp4ExpertPtrs> eps(E);
      const auto* base = static_cast<const uint8_t*>(dslab.ptr);
      for (int e = 0; e < E; ++e) {
        const uint8_t* p = base + static_cast<size_t>(e) * per_e;
        eps[e].gate_w = p; eps[e].gate_sf = p + gu_w; eps[e].gate_scale2 = 0.02f;
        eps[e].up_w = p + gu_w + gu_s; eps[e].up_sf = p + 2 * gu_w + gu_s; eps[e].up_scale2 = 0.02f;
        eps[e].down_w = p + 2 * (gu_w + gu_s); eps[e].down_sf = p + 2 * (gu_w + gu_s) + dn_w; eps[e].down_scale2 = 0.02f;
      }
      std::vector<uint16_t> ho_t1(D), ho_full(T * D), ho_split(T * D);
      if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), 1, K, D, I, dout_t1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, dout_full.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_split_bf16(stream, dx.ptr, eps.data(), 8, static_cast<const int32_t*>(dhit.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, 1, dout_split.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_split_bf16(stream, dx.ptr, eps.data() + 8, 4, static_cast<const int32_t*>(dmiss.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, 2, dout_split.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_t1.data(), dout_t1.ptr, ho_t1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_full.data(), dout_full.ptr, ho_full.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_split.data(), dout_split.ptr, ho_split.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: nvfp4_moe_topk_split exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        if (ho_t1[d] != ho_full[d]) {
          std::fprintf(stderr, "FAIL [nvfp4_moe_0ulp_t1_t8] d=%d t1=0x%04x t8=0x%04x\n",
                       d, ho_t1[d], ho_full[d]);
          ++g_fail;
          break;
        }
      }
      for (int i = 0; i < T * D; ++i) {
        if (ho_full[i] != ho_split[i]) {
          std::fprintf(stderr, "FAIL [nvfp4_moe_split_0ulp] idx=%d full=0x%04x split=0x%04x\n",
                       i, ho_full[i], ho_split[i]);
          ++g_fail;
          break;
        }
      }
    }
  }

  /* 10. Warp-Parallel Softmax MoE Router Top-8 (exact reference check) */
  {
    constexpr int T = 4, E = 256, K = 8;
    std::vector<float> hlog(T * E), hwts(T * K);
    std::vector<int32_t> hids(T * K);
    for (int t = 0; t < T; ++t) {
      for (int e = 0; e < E; ++e) {
        hlog[t * E + e] = 2.0f * std::sin(0.13f * (t * 37 + e)) + 0.5f * std::cos(0.07f * e);
      }
    }
    DevBuf dlog, dids, dwts;
    dlog.upload(hlog.data(), hlog.size() * sizeof(float));
    dids.alloc(hids.size() * sizeof(int32_t));
    dwts.alloc(hwts.size() * sizeof(float));
    if (loom_dev_get_ext_qwen4()->moe_router_softmax_topk(stream, static_cast<const float*>(dlog.ptr), T, E, K, true, static_cast<int32_t*>(dids.ptr), static_cast<float*>(dwts.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hids.data(), dids.ptr, hids.size() * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hwts.data(), dwts.ptr, hwts.size() * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: moe_router_softmax_topk exec\n");
      return 1;
    }
    for (int t = 0; t < T; ++t) {
      std::vector<double> probs(E);
      double mx = -1e30;
      for (int e = 0; e < E; ++e) mx = std::max(mx, static_cast<double>(hlog[t * E + e]));
      double sum = 0.0;
      for (int e = 0; e < E; ++e) { probs[e] = std::exp(hlog[t * E + e] - mx); sum += probs[e]; }
      for (int e = 0; e < E; ++e) probs[e] /= sum;
      std::vector<int> ord(E);
      for (int e = 0; e < E; ++e) ord[e] = e;
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return probs[a] > probs[b]; });
      double wsum = 0.0;
      for (int k = 0; k < K; ++k) wsum += probs[ord[k]];
      for (int k = 0; k < K; ++k) {
        if (hids[t * K + k] != ord[k]) {
          std::fprintf(stderr, "FAIL [router_topk] t=%d k=%d got=%d ref=%d\n", t, k, hids[t * K + k], ord[k]);
          ++g_fail;
        }
        check_close("router_topk_wt", hwts[t * K + k], static_cast<float>(probs[ord[k]] / wsum), 1e-4f);
      }
    }
  }

  /* 11. QSA Indexer Score + Top-K (both <=budget fast path and >budget sparse selection) */
  {
    constexpr int T = 2, H = 4, D = 32, R = 4, BUDGET = 16, NGRP = 12;
    constexpr int OUT_W = BUDGET + R - 1;
    std::vector<uint16_t> hq(T * H * D), hk(NGRP * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.09f * i + 0.2f));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.4f * std::cos(0.11f * i));
    int32_t hpos[T] = {10, 49}; /* token 0: 11 <= 16 (fast path); token 1: 50 > 16 (12 complete groups + 2 tail) */
    std::vector<int32_t> hout(T * OUT_W, -99);
    DevBuf dq, dk, dpos, dout;
    dq.upload(hq.data(), hq.size() * 2);
    dk.upload(hk.data(), hk.size() * 2);
    dpos.upload(hpos, sizeof(hpos));
    dout.alloc(hout.size() * sizeof(int32_t));
    if (loom_dev_get_ext_qwen4()->qsa_indexer_score_topk(stream, dq.ptr, dk.ptr, static_cast<const int32_t*>(dpos.ptr), T, NGRP, H, D, R, BUDGET, static_cast<int32_t*>(dout.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hout.data(), dout.ptr, hout.size() * sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: qsa_indexer_score_topk exec\n");
      return 1;
    }
    for (int i = 0; i < OUT_W; ++i) {
      int expected = (i <= 10) ? i : -1;
      if (hout[i] != expected) {
        std::fprintf(stderr, "FAIL [qsa_idx_fast] i=%d got=%d ref=%d\n", i, hout[i], expected);
        ++g_fail;
        break;
      }
    }
    /* Token 1 tail check: 12*4 = 48, 49 -> tail entries [48, 49, -1] */
    if (hout[OUT_W + BUDGET + 0] != 48 || hout[OUT_W + BUDGET + 1] != 49 || hout[OUT_W + BUDGET + 2] != -1) {
      std::fprintf(stderr, "FAIL [qsa_idx_tail] got=[%d,%d,%d]\n",
                   hout[OUT_W + BUDGET + 0], hout[OUT_W + BUDGET + 1], hout[OUT_W + BUDGET + 2]);
      ++g_fail;
    }
  }

  /* 12. DFlash2 Grouped Conv + Bidirectional SWA GQA + Clamp + 2-Pass Exact Top-K F32 */
  {
    constexpr int T = 8, D = 64, BLK = 8, TAPS = 2, GRP = 16, NGRP = D / GRP;
    std::vector<uint16_t> hx(T * D), hdelta(T * 2 * TAPS * NGRP), hbase(2 * TAPS * D), ho(T * D);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.07f * i));
    for (size_t i = 0; i < hdelta.size(); ++i) hdelta[i] = f32_to_bf16_rn_host(0.1f * std::cos(0.13f * i));
    for (size_t i = 0; i < hbase.size(); ++i) hbase[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.05f * i + 0.3f));
    DevBuf dx, ddelta, dbase, dout;
    dx.upload(hx.data(), hx.size() * 2);
    ddelta.upload(hdelta.data(), hdelta.size() * 2);
    dbase.upload(hbase.data(), hbase.size() * 2);
    dout.alloc(ho.size() * 2);
    if (loom_dev_get_ext_qwen4()->dflash_grouped_conv_bf16(stream, dx.ptr, ddelta.ptr, dbase.ptr, T, D, BLK, TAPS, GRP, 1, dout.ptr) != 0 ||
        loom_dev_get_ext_qwen4()->clamp_bf16(stream, dout.ptr, static_cast<int64_t>(T) * D, -0.25f, 0.25f) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: dflash_grouped_conv/clamp exec\n");
      return 1;
    }
    for (int t = 0; t < T; ++t) {
      for (int d = 0; d < D; d += 11) {
        int g = d / GRP;
        float acc = 0.0f;
        for (int tap = 0; tap < TAPS; ++tap) {
          if (tap <= (t % BLK)) {
            float c = bf16_to_f32_host(hbase[(1 * TAPS + tap) * D + d]) +
                      bf16_to_f32_host(hdelta[t * 2 * TAPS * NGRP + (1 * TAPS + tap) * NGRP + g]);
            acc += c * bf16_to_f32_host(hx[(t - tap) * D + d]);
          }
        }
        float ref = std::clamp(bf16_to_f32_host(f32_to_bf16_rn_host(acc)), -0.25f, 0.25f);
        check_close("dflash_conv_clamp", bf16_to_f32_host(ho[t * D + d]), ref, 2e-2f);
      }
    }

    /* Bidirectional SWA GQA (D=256) */
    constexpr int BT = 4, KV = 24, Hq = 8, Hkv = 2, HD = 256, SWA = 12;
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<uint16_t> bq(BT * Hq * HD), bk(KV * Hkv * HD), bv(KV * Hkv * HD), bo(BT * Hq * HD);
    for (size_t i = 0; i < bq.size(); ++i) bq[i] = f32_to_bf16_rn_host(0.2f * std::sin(0.019f * i));
    for (size_t i = 0; i < bk.size(); ++i) bk[i] = f32_to_bf16_rn_host(0.2f * std::cos(0.023f * i));
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.029f * i + 0.5f));
    int32_t bpos[BT] = {20, 21, 22, 23};
    DevBuf dbq, dbk, dbv, dbpos, dbo;
    dbq.upload(bq.data(), bq.size() * 2);
    dbk.upload(bk.data(), bk.size() * 2);
    dbv.upload(bv.data(), bv.size() * 2);
    dbpos.upload(bpos, sizeof(bpos));
    dbo.alloc(bo.size() * 2);
    if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dbq.ptr, .k_cache = dbk.ptr, .v_cache = dbv.ptr, .q_positions_dev = static_cast<const int32_t*>(dbpos.ptr), .num_q_tokens = BT, .kv_len = KV, .swa_window = SWA, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = dbo.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, bo.data(), dbo.ptr, bo.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: gqa_attn_dflash exec\n");
      return 1;
    }
    for (int t : {0, 3}) {
      int ks = (bpos[t] > SWA) ? (bpos[t] - SWA) : 0;
      for (int hq : {0, 5}) {
        int hkv = hq / (Hq / Hkv);
        std::vector<double> w(KV, 0.0);
        double mx = -1e30;
        for (int kp = ks; kp < KV; ++kp) {
          double dot = 0.0;
          for (int d = 0; d < HD; ++d) {
            dot += bf16_to_f32_host(bq[(t * Hq + hq) * HD + d]) * bf16_to_f32_host(bk[(kp * Hkv + hkv) * HD + d]);
          }
          w[kp] = dot * sc;
          mx = std::max(mx, w[kp]);
        }
        double denom = 0.0;
        for (int kp = ks; kp < KV; ++kp) { w[kp] = std::exp(w[kp] - mx); denom += w[kp]; }
        for (int d : {0, 77, 255}) {
          double ref = 0.0;
          for (int kp = ks; kp < KV; ++kp) ref += (w[kp] / denom) * bf16_to_f32_host(bv[(kp * Hkv + hkv) * HD + d]);
          check_close("gqa_attn_dflash", bf16_to_f32_host(bo[(t * Hq + hq) * HD + d]), static_cast<float>(ref), 2e-2f);
        }
      }
    }

    /* 2-Pass Exact Top-K F32 (DFlash2 candidate selector shape: rows=7, cols=4096, top_k=16) */
    constexpr int KR = 6, KC = 4096, KK = 16;
    std::vector<float> hsc(KR * KC), hov(KR * KK);
    std::vector<int32_t> hoi(KR * KK);
    for (int r = 0; r < KR; ++r) {
      for (int c = 0; c < KC; ++c) {
        hsc[r * KC + c] = std::sin(0.017f * (r * 131 + c)) + 0.001f * static_cast<float>((c * 19 + r) % 97);
      }
    }
    DevBuf dsc, doi, dov;
    dsc.upload(hsc.data(), hsc.size() * sizeof(float));
    doi.alloc(hoi.size() * sizeof(int32_t));
    dov.alloc(hov.size() * sizeof(float));
    if (loom_dev_topk_f32(stream, static_cast<const float*>(dsc.ptr), KR, KC, KK,
                          static_cast<int32_t*>(doi.ptr), static_cast<float*>(dov.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hoi.data(), doi.ptr, hoi.size() * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hov.data(), dov.ptr, hov.size() * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: topk_f32 exec\n");
      return 1;
    }
    for (int r = 0; r < KR; ++r) {
      std::vector<int> idx(KC);
      for (int c = 0; c < KC; ++c) idx[c] = c;
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return hsc[r * KC + a] > hsc[r * KC + b];
      });
      for (int k = 0; k < KK; ++k) {
        if (hoi[r * KK + k] != idx[k]) {
          std::fprintf(stderr, "FAIL [topk_f32] r=%d k=%d got=%d ref=%d\n", r, k, hoi[r * KK + k], idx[k]);
          ++g_fail;
          break;
        }
        check_close("topk_f32_val", hov[r * KK + k], hsc[r * KC + idx[k]], 1e-6f);
      }
    }
  }

  /* 13. FP8 E4M3 Group-32 QSA KV Quantize+Scatter + FP8 FlashDecoding (0-ULP T=1==T=6) +
   *     GQA-Grouped Tiled Prefill FlashAttention (BF16 & FP8, T=17, D=256) + GPU QSA Group Compress! */
  {
    const int KV = 45, Hq = 16, Hkv = 2, D = 256, NG = D / 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<uint16_t> hq(17 * Hq * D), hk(KV * Hkv * D), hv(KV * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.017f * i));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.35f * std::cos(0.023f * i + 0.1f));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_host(0.40f * std::sin(0.031f * i + 0.4f));
    std::vector<int32_t> hkv_pos(KV);
    for (int i = 0; i < KV; ++i) hkv_pos[i] = i;
    int32_t hq_pos17[17];
    for (int t = 0; t < 17; ++t) hq_pos17[t] = 28 + t; /* causal positions [28..44] */

    DevBuf dq, dk, dv, dk_fp8, dk_sf, dv_fp8, dv_sf, dkv_pos, dq_pos, do_bf16_17, do_fp8_17, do_fp8_1, do_fp8_6;
    dq.upload(hq.data(), hq.size() * 2);
    dk.upload(hk.data(), hk.size() * 2);
    dv.upload(hv.data(), hv.size() * 2);
    dkv_pos.upload(hkv_pos.data(), hkv_pos.size() * 4);
    dq_pos.upload(hq_pos17, sizeof(hq_pos17));
    dk_fp8.alloc(static_cast<size_t>(KV) * Hkv * D);
    dv_fp8.alloc(static_cast<size_t>(KV) * Hkv * D);
    dk_sf.alloc(static_cast<size_t>(KV) * Hkv * NG * 2);
    dv_sf.alloc(static_cast<size_t>(KV) * Hkv * NG * 2);
    do_bf16_17.alloc(17ULL * Hq * D * 2);
    do_fp8_17.alloc(17ULL * Hq * D * 2);
    do_fp8_1.alloc(1ULL * Hq * D * 2);
    do_fp8_6.alloc(6ULL * Hq * D * 2);

    std::vector<uint16_t> ho_bf16_17(17 * Hq * D), ho_fp8_17(17 * Hq * D), ho_fp8_1(Hq * D), ho_fp8_6(6 * Hq * D);
    if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, dk.ptr, dv.ptr, static_cast<const int32_t*>(dkv_pos.ptr), KV, Hkv, D, dk_fp8.ptr, dk_sf.ptr, dv_fp8.ptr, dv_sf.ptr) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .v_cache = dv.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 17, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_bf16_17.ptr}) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 17, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_fp8_17.ptr}) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 1, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_fp8_1.ptr}) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 6, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_fp8_6.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho_bf16_17.data(), do_bf16_17.ptr, ho_bf16_17.size() * 2) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho_fp8_17.data(), do_fp8_17.ptr, ho_fp8_17.size() * 2) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho_fp8_1.data(), do_fp8_1.ptr, ho_fp8_1.size() * 2) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho_fp8_6.data(), do_fp8_6.ptr, ho_fp8_6.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: fp8/tiled gqa attn exec\n");
      return 1;
    }

    /* 0-ULP SPEC-EXACT check for FP8 FlashDecoding: token 0 must be bit-identical for T=1 vs T=6! */
    for (int i = 0; i < Hq * D; ++i) {
      if (ho_fp8_1[i] != ho_fp8_6[i]) {
        std::fprintf(stderr, "FAIL [gqa_fp8_0ulp] i=%d t1=0x%04x t6=0x%04x\n", i, ho_fp8_1[i], ho_fp8_6[i]);
        ++g_fail;
        break;
      }
    }

    /* FP64 exact reference check for T=17 tiled BF16 Prefill, T=17 tiled FP8 Prefill, and T=1 FP8 Decode! */
    for (int t : {0, 1, 7, 16}) {
      for (int hq_i : {0, 7, 8, 15}) {
        const int hkv_i = hq_i / (Hq / Hkv);
        const int lim = hq_pos17[t] + 1;
        std::vector<double> sc(lim);
        double mx = -1e30;
        for (int kp = 0; kp < lim; ++kp) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(bf16_to_f32_host(hq[(t * Hq + hq_i) * D + d])) *
                   static_cast<double>(bf16_to_f32_host(hk[(kp * Hkv + hkv_i) * D + d]));
          }
          sc[kp] = dot * scale;
          mx = std::max(mx, sc[kp]);
        }
        double denom = 0.0;
        for (int kp = 0; kp < lim; ++kp) { sc[kp] = std::exp(sc[kp] - mx); denom += sc[kp]; }
        for (int d_chk : {0, 63, 128, 255}) {
          double ref = 0.0;
          for (int kp = 0; kp < lim; ++kp) {
            ref += (sc[kp] / denom) * static_cast<double>(bf16_to_f32_host(hv[(kp * Hkv + hkv_i) * D + d_chk]));
          }
          const size_t oi = static_cast<size_t>(t * Hq + hq_i) * D + d_chk;
          check_close("gqa_tiled_bf16", bf16_to_f32_host(ho_bf16_17[oi]), static_cast<float>(ref), 2e-2f);
          check_close("gqa_tiled_fp8", bf16_to_f32_host(ho_fp8_17[oi]), static_cast<float>(ref), 3e-2f);
          if (t == 0) {
            check_close("gqa_decode_fp8", bf16_to_f32_host(ho_fp8_1[oi]), static_cast<float>(ref), 3e-2f);
          }
        }
      }
    }

    /* GPU QSA Compress Groups check vs CPU reference */
    {
      constexpr int NG_C = 5, R = 4, DI = 128, ROT = 64;
      std::vector<uint16_t> hraw(NG_C * R * DI), hkw(DI), hgrp(NG_C * DI);
      for (size_t i = 0; i < hraw.size(); ++i) hraw[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.05f * i));
      for (int i = 0; i < DI; ++i) hkw[i] = f32_to_bf16_rn_host(0.1f * std::cos(0.09f * i));
      DevBuf draw, dkw, dgrp;
      draw.upload(hraw.data(), hraw.size() * 2);
      dkw.upload(hkw.data(), hkw.size() * 2);
      dgrp.alloc(hgrp.size() * 2);
      if (loom_dev_get_ext_qwen4()->qsa_compress_groups_bf16(stream, draw.ptr, dkw.ptr, 0, NG_C, R, DI, ROT, 10000000.0f, 0, 1e-6f, dgrp.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, hgrp.data(), dgrp.ptr, hgrp.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: qsa_compress_groups exec\n");
        return 1;
      }
      for (int g = 0; g < NG_C; ++g) {
        std::vector<float> v(DI);
        double ss = 0.0;
        for (int d = 0; d < DI; ++d) {
          float s = 0.0f;
          for (int r = 0; r < R; ++r) s += bf16_to_f32_host(hraw[(g * R + r) * DI + d]);
          v[d] = bf16_to_f32_host(f32_to_bf16_rn_host(s / R));
          ss += static_cast<double>(v[d]) * v[d];
        }
        double inv = 1.0 / std::sqrt(ss / DI + 1e-6);
        for (int d = 0; d < DI; ++d) {
          v[d] = bf16_to_f32_host(f32_to_bf16_rn_host(static_cast<float>(v[d] * inv * (1.0 + bf16_to_f32_host(hkw[d])))));
        }
        const float pos = static_cast<float>(g * R);
        for (int i = 0; i < ROT / 2; ++i) {
          float freq = pos / std::pow(10000000.0f, static_cast<float>(2 * i) / ROT);
          float c = std::cos(freq), s = std::sin(freq);
          float x0 = v[i], x1 = v[i + ROT / 2];
          v[i] = x0 * c - x1 * s;
          v[i + ROT / 2] = x1 * c + x0 * s;
        }
        for (int d : {0, 15, 32, 63, 100, 127}) {
          check_close("qsa_compress_grp", bf16_to_f32_host(hgrp[g * DI + d]), v[d], 2e-2f);
        }
      }
      /* 13e. Tail-group compression must match batch group compression bit-for-bit (0-ULP)! */
      std::vector<int32_t> hpos = {3, 4, 5, 6, 7, 8}; /* covers g=0 (0..3) and g=1 (4..7) */
      DevBuf dpos, dgrp2;
      dpos.upload(hpos.data(), hpos.size() * 4);
      dgrp2.alloc(hgrp.size() * 2);
      loom_cuda_memset(stream, dgrp2.ptr, 0, hgrp.size() * 2);
      std::vector<uint16_t> hgrp2(hgrp.size());
      if (loom_dev_get_ext_qwen4()->qsa_compress_tail_groups_bf16(stream, draw.ptr, dkw.ptr, static_cast<const int32_t*>(dpos.ptr), static_cast<int32_t>(hpos.size()), R, DI, ROT, 10000000.0f, 0, 1e-6f, dgrp2.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, hgrp2.data(), dgrp2.ptr, hgrp2.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: qsa_compress_tail_groups exec\n");
        return 1;
      }
      for (int g = 0; g < 2; ++g) {
        for (int d = 0; d < DI; ++d) {
          if (hgrp2[g * DI + d] != hgrp[g * DI + d]) {
            std::fprintf(stderr, "FAIL [qsa_tail_0ulp] g=%d d=%d tail=0x%04x ref=0x%04x\n",
                         g, d, hgrp2[g * DI + d], hgrp[g * DI + d]);
            ++g_fail;
            break;
          }
        }
      }
    }
  }

  /* 14. Prefill TC & Grouped MoE Accuracy (M=17 FP8-G32 Split-K TC, T=17 HC LR=256 TC, T=17 Grouped NVFP4 MoE) */
  {
    /* 14a. FP8-G32 Linear M=17, N=130, K=1024 (exercises Split-K TC path + non-multiple-of-64 N & M!) */
    {
      constexpr int M = 17, N = 130, K = 1024, NG = K / 32;
      std::vector<uint16_t> ha(M * K), hsf(N * NG), ho_tc(M * N), ho_m1(N);
      std::vector<uint8_t> hfp8(N * K);
      for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.2f * std::sin(0.013f * i));
      for (size_t i = 0; i < hfp8.size(); ++i) {
        uint8_t mag = static_cast<uint8_t>((i * 29 + 5) % 0x70);
        hfp8[i] = static_cast<uint8_t>(((i & 1) ? 0x80 : 0x00) | mag);
      }
      static constexpr uint16_t kSfHalf[4] = {0x3C00u, 0x4000u, 0x4200u, 0x4400u}; /* 1, 2, 3, 4 -> real 1..4/256 */
      for (size_t i = 0; i < hsf.size(); ++i) hsf[i] = kSfHalf[i & 3];
      DevBuf da, dfp8, dsf, do_tc, do_m1;
      da.upload(ha.data(), ha.size() * 2);
      dfp8.upload(hfp8.data(), hfp8.size());
      dsf.upload(hsf.data(), hsf.size() * 2);
      do_tc.alloc(M * N * 2);
      do_m1.alloc(N * 2);
      if (loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, da.ptr, dfp8.ptr, dsf.ptr, M, N, K, 0.0f, do_tc.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_g32_linear_bf16(stream, static_cast<const uint8_t*>(da.ptr) + 16 * K * 2, dfp8.ptr, dsf.ptr, 1, N, K, 0.0f, do_m1.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_tc.data(), do_tc.ptr, ho_tc.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_m1.data(), do_m1.ptr, ho_m1.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: fp8_g32_prefill_tc exec\n");
        return 1;
      }
      for (int n = 0; n < N; ++n) {
        check_close("fp8_g32_tc_m17", bf16_to_f32_host(ho_tc[16 * N + n]), bf16_to_f32_host(ho_m1[n]), 5e-2f);
      }
    }

    /* 14b. HC up+mix BF16 & FP8 T=17, LR=256 (exercises SM120 TC prefill path!) */
    {
      constexpr int T = 17, HC = 4, D = 130, LR = 256, STRIDE = 260, NG = LR / 32;
      std::vector<uint16_t> hnorm(T * HC * D), hdown(T * STRIDE), hup(HC * D * LR), hup_sf(HC * D * NG);
      std::vector<uint8_t> hup_fp8(HC * D * LR);
      for (size_t i = 0; i < hnorm.size(); ++i) hnorm[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.019f * i));
      for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f32_to_bf16_rn_host(0.5f * std::cos(0.023f * i));
      for (size_t i = 0; i < hup.size(); ++i) hup[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.029f * i));
      for (size_t i = 0; i < hup_fp8.size(); ++i) {
        uint8_t mag = static_cast<uint8_t>((i * 19 + 3) % 0x60);
        hup_fp8[i] = static_cast<uint8_t>(((i & 1) ? 0x80 : 0x00) | mag);
      }
      static constexpr uint16_t kSfHalf[4] = {0x3C00u, 0x4000u, 0x4200u, 0x4400u};
      for (size_t i = 0; i < hup_sf.size(); ++i) hup_sf[i] = kSfHalf[i & 3];
      DevBuf dhn, ddn, dup, dup_fp8, dup_sf, dob_tc, dob_1, dof_tc, dof_1;
      dhn.upload(hnorm.data(), hnorm.size() * 2);
      ddn.upload(hdown.data(), hdown.size() * 2);
      dup.upload(hup.data(), hup.size() * 2);
      dup_fp8.upload(hup_fp8.data(), hup_fp8.size());
      dup_sf.upload(hup_sf.data(), hup_sf.size() * 2);
      dob_tc.alloc(T * D * 2); dob_1.alloc(D * 2);
      dof_tc.alloc(T * D * 2); dof_1.alloc(D * 2);
      std::vector<uint16_t> hob_tc(T * D), hob_1(D), hof_tc(T * D), hof_1(D);
      if (loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup.ptr, T, HC, D, LR, dob_tc.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, static_cast<const uint8_t*>(dhn.ptr) + 16 * HC * D * 2, static_cast<const uint8_t*>(ddn.ptr) + 16 * STRIDE * 2, STRIDE, dup.ptr, 1, HC, D, LR, dob_1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_up_mix_fp8_bf16(stream, dhn.ptr, ddn.ptr, STRIDE, dup_fp8.ptr, dup_sf.ptr, T, HC, D, LR, dof_tc.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_up_mix_fp8_bf16(stream, static_cast<const uint8_t*>(dhn.ptr) + 16 * HC * D * 2, static_cast<const uint8_t*>(ddn.ptr) + 16 * STRIDE * 2, STRIDE, dup_fp8.ptr, dup_sf.ptr, 1, HC, D, LR, dof_1.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, hob_tc.data(), dob_tc.ptr, hob_tc.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hob_1.data(), dob_1.ptr, hob_1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hof_tc.data(), dof_tc.ptr, hof_tc.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hof_1.data(), dof_1.ptr, hof_1.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: hc_up_mix_prefill_tc exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        check_close("hc_bf16_tc_t17", bf16_to_f32_host(hob_tc[16 * D + d]), bf16_to_f32_host(hob_1[d]), 2e-2f);
        check_close("hc_fp8_tc_t17", bf16_to_f32_host(hof_tc[16 * D + d]), bf16_to_f32_host(hof_1[d]), 2e-2f);
      }
    }

    /* 14c. Grouped NVFP4 MoE Prefill T=17 vs T=1 exact per-token match! */
    {
      constexpr int T = 17, K = 8, D = 256, I = 128, E = 16;
      const size_t gu_w = static_cast<size_t>(I) * (D / 2);
      const size_t gu_s = static_cast<size_t>(I) * (D / 16);
      const size_t dn_w = static_cast<size_t>(D) * (I / 2);
      const size_t dn_s = static_cast<size_t>(D) * (I / 16);
      const size_t per_e = 2 * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E * per_e);
      for (size_t i = 0; i < hslab.size(); ++i) hslab[i] = static_cast<uint8_t>((i * 23 + 7) & 0x77);
      std::vector<uint16_t> hx(T * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.037f * i));
      std::vector<int32_t> hids(T * K);
      std::vector<float> hwts(T * K);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          hids[t * K + k] = (t * 5 + k * 2) % E;
          hwts[t * K + k] = 0.06f + 0.015f * static_cast<float>(k);
        }
      }
      DevBuf dslab, dx, dids, dwts, dout_grp, dout_1;
      dslab.upload(hslab.data(), hslab.size());
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      dout_grp.alloc(T * D * 2);
      dout_1.alloc(D * 2);
      std::vector<LoomNvfp4ExpertPtrs> eps(E);
      const auto* base = static_cast<const uint8_t*>(dslab.ptr);
      for (int e = 0; e < E; ++e) {
        const uint8_t* p = base + static_cast<size_t>(e) * per_e;
        eps[e].gate_w = p; eps[e].gate_sf = p + gu_w; eps[e].gate_scale2 = 0.02f;
        eps[e].up_w = p + gu_w + gu_s; eps[e].up_sf = p + 2 * gu_w + gu_s; eps[e].up_scale2 = 0.02f;
        eps[e].down_w = p + 2 * (gu_w + gu_s); eps[e].down_sf = p + 2 * (gu_w + gu_s) + dn_w; eps[e].down_scale2 = 0.02f;
      }
      std::vector<uint16_t> ho_grp(T * D), ho_1(D);
      if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, dout_grp.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, static_cast<const uint8_t*>(dx.ptr) + 16 * D * 2, eps.data(), E, static_cast<const int32_t*>(dids.ptr) + 16 * K, static_cast<const float*>(dwts.ptr) + 16 * K, 1, K, D, I, dout_1.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_grp.data(), dout_grp.ptr, ho_grp.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_1.data(), dout_1.ptr, ho_1.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: nvfp4_moe_grouped_t17 exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        const float got = bf16_to_f32_host(ho_grp[16 * D + d]);
        const float ref = bf16_to_f32_host(ho_1[d]);
        check_close("nvfp4_moe_grp_t17", got, ref, std::max(3e-2f, 0.02f * std::fabs(ref)));
      }
    }
  }

  /* 15. Native FP8-MoE Top-K (Block-128x128 F32 AND Group-32 F16x256):
   *     FP64 reference + 0-ULP T=1==T=6 + 0-ULP Split Hit/Miss == Full + T=17 Grouped TC Prefill! */
  {
    auto decode_fp8_host = [](uint8_t b) -> double {
      const int sign = (b & 0x80u) ? -1 : 1;
      const uint32_t e = (b >> 3) & 0xFu;
      const uint32_t m = b & 0x7u;
      if (e == 0u) return sign * (static_cast<double>(m) / 512.0);
      if (e == 15u && m == 7u) return 0.0;
      const uint32_t fb = ((e + 120u) << 23) | (m << 20);
      float f = 0.0f;
      std::memcpy(&f, &fb, sizeof(f));
      return sign * static_cast<double>(f);
    };
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };

    /* 15a. HF Fine-Grained FP8 Block-128x128 F32 scale_inv (D=256, I=256, E=16, K=8) */
    {
      constexpr int T = 17, T6 = 6, K = 8, D = 256, I = 256, E = 16, BM = 128, BK = 128;
      constexpr int sI = I / BM, sD = D / BK;
      const size_t gu_w = align256(static_cast<size_t>(I) * D);
      const size_t gu_s = align256(static_cast<size_t>(sI) * sD * sizeof(float));
      const size_t dn_w = align256(static_cast<size_t>(D) * I);
      const size_t dn_s = align256(static_cast<size_t>(sD) * sI * sizeof(float));
      const size_t per_e = 2u * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E * per_e, 0u);
      for (int e = 0; e < E; ++e) {
        uint8_t* p = hslab.data() + static_cast<size_t>(e) * per_e;
        auto fill_w = [&](uint8_t* dst, size_t n, uint32_t seed) {
          for (size_t i = 0; i < n; ++i) {
            uint8_t mag = static_cast<uint8_t>((i * 29u + seed * 17u + 3u) % 0x48u); /* small finite FP8 */
            dst[i] = static_cast<uint8_t>((((i + seed) & 1u) ? 0x80u : 0x00u) | mag);
          }
        };
        auto fill_sf = [&](float* dst, int n, uint32_t seed) {
          for (int i = 0; i < n; ++i) dst[i] = 0.015f + 0.004f * static_cast<float>((seed + i) % 7u);
        };
        fill_w(p, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 3 + 1));
        fill_sf(reinterpret_cast<float*>(p + gu_w), sI * sD, static_cast<uint32_t>(e * 3 + 1));
        fill_w(p + gu_w + gu_s, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 3 + 2));
        fill_sf(reinterpret_cast<float*>(p + 2u * gu_w + gu_s), sI * sD, static_cast<uint32_t>(e * 3 + 2));
        fill_w(p + 2u * (gu_w + gu_s), static_cast<size_t>(D) * I, static_cast<uint32_t>(e * 3 + 3));
        fill_sf(reinterpret_cast<float*>(p + 2u * (gu_w + gu_s) + dn_w), sD * sI, static_cast<uint32_t>(e * 3 + 3));
      }
      std::vector<uint16_t> hx(T * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.031f * i + 0.2f));
      std::vector<int32_t> hids(T * K), hhit(T6 * K, -1), hmiss(T6 * K, -1);
      std::vector<float> hwts(T * K);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          int e = (t * 5 + k * 2) % E;
          hids[t * K + k] = e;
          hwts[t * K + k] = 0.06f + 0.015f * static_cast<float>(k);
          if (t < T6) {
            if (e < 10) hhit[t * K + k] = e;
            else hmiss[t * K + k] = e - 10;
          }
        }
      }
      DevBuf dslab, dx, dids, dhit, dmiss, dwts, do1, do6, dosplit, do17, do1_last;
      dslab.upload(hslab.data(), hslab.size());
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dhit.upload(hhit.data(), hhit.size() * 4);
      dmiss.upload(hmiss.data(), hmiss.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      do1.alloc(D * 2); do6.alloc(T6 * D * 2); dosplit.alloc(T6 * D * 2); do17.alloc(T * D * 2); do1_last.alloc(D * 2);

      std::vector<LoomFp8ExpertPtrs> eps(E);
      const auto* dbase = static_cast<const uint8_t*>(dslab.ptr);
      for (int e = 0; e < E; ++e) {
        const uint8_t* p = dbase + static_cast<size_t>(e) * per_e;
        eps[e] = {p, p + gu_w, p + gu_w + gu_s, p + 2u * gu_w + gu_s,
                  p + 2u * (gu_w + gu_s), p + 2u * (gu_w + gu_s) + dn_w};
      }
      std::vector<uint16_t> ho1(D), ho6(T6 * D), hosplit(T6 * D), ho17(T * D), ho1_last(D);
      if (loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), 1, K, D, I, BM, BK, 0, do1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, do6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data(), 10, static_cast<const int32_t*>(dhit.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, 1, dosplit.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data() + 10, 6, static_cast<const int32_t*>(dmiss.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, 2, dosplit.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, BM, BK, 0, do17.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, static_cast<const uint8_t*>(dx.ptr) + 16 * D * 2, eps.data(), E, static_cast<const int32_t*>(dids.ptr) + 16 * K, static_cast<const float*>(dwts.ptr) + 16 * K, 1, K, D, I, BM, BK, 0, do1_last.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), do6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hosplit.data(), dosplit.ptr, hosplit.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho17.data(), do17.ptr, ho17.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1_last.data(), do1_last.ptr, ho1_last.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: fp8_moe_blk128 exec\n");
        return 1;
      }

      /* 0-ULP check: T=1 == T=6 token 0! */
      for (int d = 0; d < D; ++d) {
        if (ho1[d] != ho6[d]) {
          std::fprintf(stderr, "FAIL [fp8_moe_blk_0ulp_t1_t6] d=%d t1=0x%04x t6=0x%04x\n", d, ho1[d], ho6[d]);
          ++g_fail;
          break;
        }
      }
      /* 0-ULP check: Split Hit/Miss == Full across all 6 tokens! */
      for (int i = 0; i < T6 * D; ++i) {
        if (ho6[i] != hosplit[i]) {
          std::fprintf(stderr, "FAIL [fp8_moe_blk_0ulp_split] i=%d full=0x%04x split=0x%04x\n", i, ho6[i], hosplit[i]);
          ++g_fail;
          break;
        }
      }
      /* FP64 exact reference check on token 0! */
      std::vector<double> ref0(D, 0.0);
      for (int k = 0; k < K; ++k) {
        const int e = hids[k];
        const double wt = hwts[k];
        const uint8_t* p = hslab.data() + static_cast<size_t>(e) * per_e;
        const uint8_t* gw = p;
        const auto* gs = reinterpret_cast<const float*>(p + gu_w);
        const uint8_t* uw = p + gu_w + gu_s;
        const auto* us = reinterpret_cast<const float*>(p + 2u * gu_w + gu_s);
        const uint8_t* dw = p + 2u * (gu_w + gu_s);
        const auto* ds = reinterpret_cast<const float*>(p + 2u * (gu_w + gu_s) + dn_w);
        std::vector<double> mid_v(I, 0.0);
        for (int n = 0; n < I; ++n) {
          double gv = 0.0, uv = 0.0;
          for (int d = 0; d < D; ++d) {
            const double xv = bf16_to_f32_host(hx[d]);
            gv += xv * decode_fp8_host(gw[n * D + d]) * gs[(n / BM) * sD + (d / BK)];
            uv += xv * decode_fp8_host(uw[n * D + d]) * us[(n / BM) * sD + (d / BK)];
          }
          const double silu = gv / (1.0 + std::exp(-gv));
          mid_v[n] = bf16_to_f32_host(f32_to_bf16_rn_host(static_cast<float>(silu * uv)));
        }
        for (int d = 0; d < D; ++d) {
          double dv = 0.0;
          for (int n = 0; n < I; ++n) {
            dv += mid_v[n] * decode_fp8_host(dw[d * I + n]) * ds[(d / BM) * sI + (n / BK)];
          }
          ref0[d] += dv * wt;
        }
      }
      for (int d = 0; d < D; ++d) {
        const float got = bf16_to_f32_host(ho1[d]);
        const float rf = static_cast<float>(ref0[d]);
        check_close("fp8_moe_blk_fp64", got, rf, std::max(2e-2f, 0.015f * std::fabs(rf)));
        const float got17 = bf16_to_f32_host(ho17[16 * D + d]);
        const float ref17 = bf16_to_f32_host(ho1_last[d]);
        check_close("fp8_moe_blk_grp_t17", got17, ref17, std::max(3e-2f, 0.02f * std::fabs(ref17)));
      }
    }

    /* 15a2. SM120 BF16-TC Split-K=4 FP8 Block-128x128 MoE (D=512, I=256: 0-ULP T=1 == T=6 == Split + FP64!) */
    {
      constexpr int T6 = 6, K = 8, D = 512, I = 256, E = 16, BM = 128, BK = 128;
      constexpr int sI = I / BM, sD = D / BK;
      const size_t gu_w = align256(static_cast<size_t>(I) * D);
      const size_t gu_s = align256(static_cast<size_t>(sI * sD) * sizeof(float));
      const size_t dn_w = align256(static_cast<size_t>(D) * I);
      const size_t dn_s = align256(static_cast<size_t>(sD * sI) * sizeof(float));
      const size_t per_e = 2u * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E * per_e, 0u);
      for (int e = 0; e < E; ++e) {
        uint8_t* p = hslab.data() + static_cast<size_t>(e) * per_e;
        auto fill_w = [&](uint8_t* dst, size_t n, uint32_t seed) {
          for (size_t i = 0; i < n; ++i) {
            uint8_t mag = static_cast<uint8_t>((i * 23u + seed * 17u + 3u) % 0x54u);
            dst[i] = static_cast<uint8_t>((((i + seed) & 1u) ? 0x80u : 0x00u) | mag);
          }
        };
        auto fill_sf = [&](float* dst, int n, uint32_t seed) {
          for (int i = 0; i < n; ++i) dst[i] = 0.012f + 0.003f * static_cast<float>((seed + i) % 9u);
        };
        fill_w(p, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 5 + 1));
        fill_sf(reinterpret_cast<float*>(p + gu_w), sI * sD, static_cast<uint32_t>(e * 5 + 1));
        fill_w(p + gu_w + gu_s, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 5 + 2));
        fill_sf(reinterpret_cast<float*>(p + 2u * gu_w + gu_s), sI * sD, static_cast<uint32_t>(e * 5 + 2));
        fill_w(p + 2u * (gu_w + gu_s), static_cast<size_t>(D) * I, static_cast<uint32_t>(e * 5 + 3));
        fill_sf(reinterpret_cast<float*>(p + 2u * (gu_w + gu_s) + dn_w), sD * sI, static_cast<uint32_t>(e * 5 + 3));
      }
      std::vector<uint16_t> hx(T6 * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.029f * i + 0.3f));
      std::vector<int32_t> hids(T6 * K), hhit(T6 * K, -1), hmiss(T6 * K, -1);
      std::vector<float> hwts(T6 * K);
      for (int t = 0; t < T6; ++t) {
        for (int k = 0; k < K; ++k) {
          int e = (t * 3 + k * 2) % E;
          hids[t * K + k] = e;
          hwts[t * K + k] = 0.05f + 0.017f * static_cast<float>(k);
          if (e < 10) hhit[t * K + k] = e;
          else hmiss[t * K + k] = e - 10;
        }
      }
      DevBuf dslab, dx, dids, dhit, dmiss, dwts, do1, do6, dosplit;
      dslab.upload(hslab.data(), hslab.size());
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dhit.upload(hhit.data(), hhit.size() * 4);
      dmiss.upload(hmiss.data(), hmiss.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      do1.alloc(D * 2); do6.alloc(T6 * D * 2); dosplit.alloc(T6 * D * 2);
      std::vector<LoomFp8ExpertPtrs> eps(E);
      const auto* dbase = static_cast<const uint8_t*>(dslab.ptr);
      for (int e = 0; e < E; ++e) {
        const uint8_t* p = dbase + static_cast<size_t>(e) * per_e;
        eps[e] = {p, p + gu_w, p + gu_w + gu_s, p + 2u * gu_w + gu_s,
                  p + 2u * (gu_w + gu_s), p + 2u * (gu_w + gu_s) + dn_w};
      }
      std::vector<uint16_t> ho1(D), ho6(T6 * D), hosplit(T6 * D);
      if (loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), 1, K, D, I, BM, BK, 0, do1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, do6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data(), 10, static_cast<const int32_t*>(dhit.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, 1, dosplit.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data() + 10, 6, static_cast<const int32_t*>(dmiss.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, BM, BK, 0, 2, dosplit.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), do6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hosplit.data(), dosplit.ptr, hosplit.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: fp8_moe_blk128_splitk4 exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        if (ho1[d] != ho6[d]) {
          std::fprintf(stderr, "FAIL [fp8_moe_blk_splitk4_0ulp_t1_t6] d=%d t1=0x%04x t6=0x%04x\n", d, ho1[d], ho6[d]);
          ++g_fail;
          break;
        }
      }
      for (int i = 0; i < T6 * D; ++i) {
        if (ho6[i] != hosplit[i]) {
          std::fprintf(stderr, "FAIL [fp8_moe_blk_splitk4_0ulp_split] i=%d full=0x%04x split=0x%04x\n", i, ho6[i], hosplit[i]);
          ++g_fail;
          break;
        }
      }
      std::vector<double> ref0(D, 0.0);
      for (int k = 0; k < K; ++k) {
        const int e = hids[k];
        const double wt = hwts[k];
        const uint8_t* p = hslab.data() + static_cast<size_t>(e) * per_e;
        const uint8_t* gw = p;
        const auto* gs = reinterpret_cast<const float*>(p + gu_w);
        const uint8_t* uw = p + gu_w + gu_s;
        const auto* us = reinterpret_cast<const float*>(p + 2u * gu_w + gu_s);
        const uint8_t* dw = p + 2u * (gu_w + gu_s);
        const auto* ds = reinterpret_cast<const float*>(p + 2u * (gu_w + gu_s) + dn_w);
        std::vector<double> mid_v(I, 0.0);
        for (int n = 0; n < I; ++n) {
          double gv = 0.0, uv = 0.0;
          for (int d = 0; d < D; ++d) {
            const double xv = bf16_to_f32_host(hx[d]);
            gv += xv * decode_fp8_host(gw[n * D + d]) * gs[(n / BM) * sD + (d / BK)];
            uv += xv * decode_fp8_host(uw[n * D + d]) * us[(n / BM) * sD + (d / BK)];
          }
          const double silu = gv / (1.0 + std::exp(-gv));
          mid_v[n] = bf16_to_f32_host(f32_to_bf16_rn_host(static_cast<float>(silu * uv)));
        }
        for (int d = 0; d < D; ++d) {
          double dv = 0.0;
          for (int n = 0; n < I; ++n) {
            dv += mid_v[n] * decode_fp8_host(dw[d * I + n]) * ds[(d / BM) * sI + (n / BK)];
          }
          ref0[d] += dv * wt;
        }
      }
      for (int d = 0; d < D; ++d) {
        const float got = bf16_to_f32_host(ho1[d]);
        const float rf = static_cast<float>(ref0[d]);
        check_close("fp8_moe_blk_splitk4_fp64", got, rf, std::max(2e-2f, 0.015f * std::fabs(rf)));
      }
    }

    /* 15b. Loom Group-32 FP8 F16x256 (scale_block_m=1, scale_block_k=32, scale_is_f16_x256=1) */
    {
      constexpr int T = 17, T6 = 6, K = 8, D = 256, I = 128, E = 16;
      const size_t gu_w = align256(static_cast<size_t>(I) * D);
      const size_t gu_s = align256(static_cast<size_t>(I) * (D / 32) * sizeof(uint16_t));
      const size_t dn_w = align256(static_cast<size_t>(D) * I);
      const size_t dn_s = align256(static_cast<size_t>(D) * (I / 32) * sizeof(uint16_t));
      const size_t per_e = 2u * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E * per_e, 0u);
      static constexpr uint16_t kSfHalf[4] = {0x3C00u, 0x4000u, 0x4200u, 0x4400u}; /* 1..4 -> real 1..4/256 */
      for (int e = 0; e < E; ++e) {
        uint8_t* p = hslab.data() + static_cast<size_t>(e) * per_e;
        auto fill_w = [&](uint8_t* dst, size_t n, uint32_t seed) {
          for (size_t i = 0; i < n; ++i) {
            uint8_t mag = static_cast<uint8_t>((i * 19u + seed * 13u + 5u) % 0x50u);
            dst[i] = static_cast<uint8_t>((((i + seed) & 1u) ? 0x80u : 0x00u) | mag);
          }
        };
        auto fill_sf = [&](uint16_t* dst, size_t n, uint32_t seed) {
          for (size_t i = 0; i < n; ++i) dst[i] = kSfHalf[(i + seed) & 3u];
        };
        fill_w(p, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 3 + 1));
        fill_sf(reinterpret_cast<uint16_t*>(p + gu_w), static_cast<size_t>(I) * (D / 32), static_cast<uint32_t>(e));
        fill_w(p + gu_w + gu_s, static_cast<size_t>(I) * D, static_cast<uint32_t>(e * 3 + 2));
        fill_sf(reinterpret_cast<uint16_t*>(p + 2u * gu_w + gu_s), static_cast<size_t>(I) * (D / 32), static_cast<uint32_t>(e + 1));
        fill_w(p + 2u * (gu_w + gu_s), static_cast<size_t>(D) * I, static_cast<uint32_t>(e * 3 + 3));
        fill_sf(reinterpret_cast<uint16_t*>(p + 2u * (gu_w + gu_s) + dn_w), static_cast<size_t>(D) * (I / 32), static_cast<uint32_t>(e + 2));
      }
      std::vector<uint16_t> hx(T * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.027f * i));
      std::vector<int32_t> hids(T * K), hhit(T6 * K, -1), hmiss(T6 * K, -1);
      std::vector<float> hwts(T * K);
      for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
          int e = (t * 3 + k * 2) % E;
          hids[t * K + k] = e;
          hwts[t * K + k] = 0.05f + 0.02f * static_cast<float>(k);
          if (t < T6) {
            if (e < 9) hhit[t * K + k] = e;
            else hmiss[t * K + k] = e - 9;
          }
        }
      }
      DevBuf dslab, dx, dids, dhit, dmiss, dwts, do1, do6, dosplit, do17, do1_last;
      dslab.upload(hslab.data(), hslab.size());
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dhit.upload(hhit.data(), hhit.size() * 4);
      dmiss.upload(hmiss.data(), hmiss.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      do1.alloc(D * 2); do6.alloc(T6 * D * 2); dosplit.alloc(T6 * D * 2); do17.alloc(T * D * 2); do1_last.alloc(D * 2);

      std::vector<LoomFp8ExpertPtrs> eps(E);
      const auto* dbase = static_cast<const uint8_t*>(dslab.ptr);
      for (int e = 0; e < E; ++e) {
        const uint8_t* p = dbase + static_cast<size_t>(e) * per_e;
        eps[e] = {p, p + gu_w, p + gu_w + gu_s, p + 2u * gu_w + gu_s,
                  p + 2u * (gu_w + gu_s), p + 2u * (gu_w + gu_s) + dn_w};
      }
      std::vector<uint16_t> ho1(D), ho6(T6 * D), hosplit(T6 * D), ho17(T * D), ho1_last(D);
      if (loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), 1, K, D, I, 1, 32, 1, do1.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, 1, 32, 1, do6.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data(), 9, static_cast<const int32_t*>(dhit.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, 1, 32, 1, 1, dosplit.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_split_bf16(stream, dx.ptr, eps.data() + 9, 7, static_cast<const int32_t*>(dmiss.ptr), static_cast<const float*>(dwts.ptr), T6, K, D, I, 1, 32, 1, 2, dosplit.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, eps.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, 1, 32, 1, do17.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, static_cast<const uint8_t*>(dx.ptr) + 16 * D * 2, eps.data(), E, static_cast<const int32_t*>(dids.ptr) + 16 * K, static_cast<const float*>(dwts.ptr) + 16 * K, 1, K, D, I, 1, 32, 1, do1_last.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho6.data(), do6.ptr, ho6.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hosplit.data(), dosplit.ptr, hosplit.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho17.data(), do17.ptr, ho17.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho1_last.data(), do1_last.ptr, ho1_last.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: fp8_moe_g32 exec\n");
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        if (ho1[d] != ho6[d]) {
          std::fprintf(stderr, "FAIL [fp8_moe_g32_0ulp_t1_t6] d=%d t1=0x%04x t6=0x%04x\n", d, ho1[d], ho6[d]);
          ++g_fail;
          break;
        }
      }
      for (int i = 0; i < T6 * D; ++i) {
        if (ho6[i] != hosplit[i]) {
          std::fprintf(stderr, "FAIL [fp8_moe_g32_0ulp_split] i=%d full=0x%04x split=0x%04x\n", i, ho6[i], hosplit[i]);
          ++g_fail;
          break;
        }
      }
      for (int d = 0; d < D; ++d) {
        const float got17 = bf16_to_f32_host(ho17[16 * D + d]);
        const float ref17 = bf16_to_f32_host(ho1_last[d]);
        check_close("fp8_moe_g32_grp_t17", got17, ref17, std::max(3e-2f, 0.02f * std::fabs(ref17)));
      }
    }
  }

  /* 16. Unlimited-Context QSA Global Indexer (16,384 groups = 65,536 tokens > 8192 SMEM cap!)
   *     + DFlash2 SWA Ring-Buffer wrap-around across boundary (pos 4092..4099 into ring_cap=4096)! */
  {
    constexpr int T = 2, NG = 16384, H = 4, D = 128, R = 4, BUDGET = 64;
    constexpr int OUT_W = BUDGET + R - 1;
    std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D);
    std::vector<uint16_t> hk(static_cast<size_t>(NG) * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.5f * std::sin(0.031f * i + 0.1f));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.05f * std::cos(0.017f * i));
    /* Plant unmistakable high-score peaks at both ends (group 5, 4097, 12000, 16380) to prove ZERO truncation! */
    const int planted_g[4] = {5, 4097, 12000, 16380};
    for (int pg : planted_g) {
      for (int d = 0; d < D; ++d) {
        hk[static_cast<size_t>(pg) * D + d] = hq[d]; /* Align with query 0 head 0 -> huge positive score! */
      }
      for (int d = 0; d < D; ++d) {
        float v = bf16_to_f32_host(hk[static_cast<size_t>(pg) * D + d]) * 4.0f;
        hk[static_cast<size_t>(pg) * D + d] = f32_to_bf16_rn_host(v);
      }
    }
    int32_t hpos[T] = {NG * R - 1, NG * R + 2}; /* token 65535 (complete_groups=16384), 65538 (tail 3 toks) */
    std::vector<int32_t> hout(static_cast<size_t>(T) * OUT_W, -99);
    DevBuf dq, dk, dpos, dkeys, dout;
    dq.upload(hq.data(), hq.size() * 2);
    dk.upload(hk.data(), hk.size() * 2);
    dpos.upload(hpos, sizeof(hpos));
    dkeys.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
    dout.alloc(hout.size() * sizeof(int32_t));
    if (loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, dq.ptr, dk.ptr, static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys.ptr), static_cast<int32_t*>(dout.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(stream, hout.data(), dout.ptr, hout.size() * sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: qsa_indexer_score_topk_global exec\n");
      return 1;
    }
    /* Verify ALL 4 planted groups (including group 5 far before old 8192 window!) are selected in row 0! */
    for (int pg : planted_g) {
      bool found = false;
      for (int i = 0; i < BUDGET; ++i) {
        if (hout[i] == pg * R) { found = true; break; }
      }
      if (!found) {
        std::fprintf(stderr, "FAIL [qsa_indexer_global] planted group %d (tok %d) missing from top-%d!\n",
                     pg, pg * R, BUDGET);
        ++g_fail;
      }
    }
    /* Verify row 1 unfinished tail tokens [65536, 65537, 65538] are placed at out[BUDGET..BUDGET+2]. */
    if (hout[OUT_W + BUDGET + 0] != NG * R + 0 ||
        hout[OUT_W + BUDGET + 1] != NG * R + 1 ||
        hout[OUT_W + BUDGET + 2] != NG * R + 2) {
      std::fprintf(stderr, "FAIL [qsa_indexer_global] tail mismatch: got [%d,%d,%d]\n",
                   hout[OUT_W + BUDGET + 0], hout[OUT_W + BUDGET + 1], hout[OUT_W + BUDGET + 2]);
      ++g_fail;
    }

    /* DFlash2 SWA Ring-Buffer wrap-around: write positions 4080..4099 into ring_cap=64 (wraps 63->0!) */
    constexpr int RT = 4, RCAP = 64, RSWA = 16, RHq = 8, RHkv = 2, RHD = 256, RKV_DIM = RHkv * RHD;
    const float rsc = 1.0f / std::sqrt(static_cast<float>(RHD));
    constexpr int RSTART = 4080, RCNT = 20; /* logical positions 4080..4099, wraps across 4096! */
    std::vector<uint16_t> lin_k(RCNT * RKV_DIM), lin_v(RCNT * RKV_DIM);
    std::vector<uint16_t> rq(RT * RHq * RHD), ro(RT * RHq * RHD);
    std::vector<int32_t> wpos(RCNT);
    for (int i = 0; i < RCNT; ++i) wpos[i] = RSTART + i;
    for (size_t i = 0; i < lin_k.size(); ++i) lin_k[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.013f * i + 0.2f));
    for (size_t i = 0; i < lin_v.size(); ++i) lin_v[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.019f * i - 0.3f));
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = f32_to_bf16_rn_host(0.20f * std::sin(0.023f * i));
    int32_t qpos_ring[RT] = {4096, 4097, 4098, 4099};
    DevBuf d_src_k, d_src_v, d_wpos, d_ring_k, d_ring_v, d_rq, d_qpos, d_ro;
    d_src_k.upload(lin_k.data(), lin_k.size() * 2);
    d_src_v.upload(lin_v.data(), lin_v.size() * 2);
    d_wpos.upload(wpos.data(), wpos.size() * sizeof(int32_t));
    d_ring_k.alloc(static_cast<size_t>(RCAP) * RKV_DIM * 2);
    d_ring_v.alloc(static_cast<size_t>(RCAP) * RKV_DIM * 2);
    d_rq.upload(rq.data(), rq.size() * 2);
    d_qpos.upload(qpos_ring, sizeof(qpos_ring));
    d_ro.alloc(ro.size() * 2);
    if (loom_dev_get_ext_qwen4()->scatter_rows_ring_bf16(stream, d_src_k.ptr, RKV_DIM, 0, d_ring_k.ptr, RKV_DIM, static_cast<const int32_t*>(d_wpos.ptr), RCNT, RKV_DIM, RCAP) != 0 ||
        loom_dev_get_ext_qwen4()->scatter_rows_ring_bf16(stream, d_src_v.ptr, RKV_DIM, 0, d_ring_v.ptr, RKV_DIM, static_cast<const int32_t*>(d_wpos.ptr), RCNT, RKV_DIM, RCAP) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_ring_bf16, stream, LoomGqaAttnDesc{.q_bf16 = d_rq.ptr, .k_cache = d_ring_k.ptr, .v_cache = d_ring_v.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .num_q_tokens = RT, .kv_len = RSTART + RCNT, .kv_ring_cap = RCAP, .swa_window = RSWA, .num_q_heads = RHq, .num_kv_heads = RHkv, .head_dim = RHD, .attn_scale = rsc, .out_bf16 = d_ro.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, ro.data(), d_ro.ptr, ro.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: dflash_ring exec\n");
      return 1;
    }
    for (int t : {0, 3}) {
      const int ks = qpos_ring[t] - RSWA;
      for (int hq : {0, 7}) {
        const int hkv = hq / (RHq / RHkv);
        std::vector<double> w(RCNT, 0.0);
        double mx = -1e30;
        for (int kp = ks; kp < RSTART + RCNT; ++kp) {
          const int li = kp - RSTART;
          double dot = 0.0;
          for (int d = 0; d < RHD; ++d) {
            dot += bf16_to_f32_host(rq[(t * RHq + hq) * RHD + d]) * bf16_to_f32_host(lin_k[(li * RHkv + hkv) * RHD + d]);
          }
          w[li] = dot * rsc;
          mx = std::max(mx, w[li]);
        }
        double denom = 0.0;
        for (int kp = ks; kp < RSTART + RCNT; ++kp) { w[kp - RSTART] = std::exp(w[kp - RSTART] - mx); denom += w[kp - RSTART]; }
        for (int d : {0, 127, 255}) {
          double ref = 0.0;
          for (int kp = ks; kp < RSTART + RCNT; ++kp) {
            ref += (w[kp - RSTART] / denom) * bf16_to_f32_host(lin_v[((kp - RSTART) * RHkv + hkv) * RHD + d]);
          }
          check_close("gqa_attn_dflash_ring", bf16_to_f32_host(ro[(t * RHq + hq) * RHD + d]), static_cast<float>(ref), 2e-2f);
        }
      }
    }
  }

  /* 17. GQA-8 Sparse FP8 FlashAttention (T=17 >= 16, Hq=16, Hkv=2, HD=256, topk!=nullptr):
   *     Directly exercises gqa_attn_d256_gqa8_sparse_fp8_kernel vs T=1 FlashAttention & exact FP64 reference! */
  {
    constexpr int T = 17, KV = 64, Hq = 16, Hkv = 2, HD = 256, TOPKW = 19;
    constexpr int KV_DIM = Hkv * HD, SF_DIM = Hkv * (HD / 32);
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<uint16_t> hq(static_cast<size_t>(T) * Hq * HD);
    std::vector<uint16_t> hk_bf16(static_cast<size_t>(KV) * KV_DIM);
    std::vector<uint16_t> hv_bf16(static_cast<size_t>(KV) * KV_DIM);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.017f * i + 0.1f));
    for (size_t i = 0; i < hk_bf16.size(); ++i) hk_bf16[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.013f * i - 0.2f));
    for (size_t i = 0; i < hv_bf16.size(); ++i) hv_bf16[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.023f * i + 0.3f));
    std::vector<int32_t> hpos(T), htopk(static_cast<size_t>(T) * TOPKW, -1);
    for (int t = 0; t < T; ++t) {
      hpos[t] = 40 + t; /* 40..56 < KV=64 */
      for (int c = 0; c < TOPKW; ++c) {
        /* Mix valid in-order, out-of-order, future (masked!), and -1 entries to stress boundary masking! */
        if (c == 17) htopk[t * TOPKW + c] = -1;
        else if (c == 18) htopk[t * TOPKW + c] = hpos[t] + 3; /* future -> must be masked! */
        else htopk[t * TOPKW + c] = (c * 3 + t) % (hpos[t] + 1);
      }
    }
    DevBuf dq, dkb, dvb, dk_fp8, dk_sf, dv_fp8, dv_sf, dpos, dtopk, do17, do1;
    dq.upload(hq.data(), hq.size() * 2);
    dkb.upload(hk_bf16.data(), hk_bf16.size() * 2);
    dvb.upload(hv_bf16.data(), hv_bf16.size() * 2);
    dk_fp8.alloc(static_cast<size_t>(KV) * KV_DIM);
    dv_fp8.alloc(static_cast<size_t>(KV) * KV_DIM);
    dk_sf.alloc(static_cast<size_t>(KV) * SF_DIM * 2);
    dv_sf.alloc(static_cast<size_t>(KV) * SF_DIM * 2);
    dpos.upload(hpos.data(), hpos.size() * sizeof(int32_t));
    dtopk.upload(htopk.data(), htopk.size() * sizeof(int32_t));
    do17.alloc(static_cast<size_t>(T) * Hq * HD * 2);
    do1.alloc(static_cast<size_t>(Hq) * HD * 2);
    std::vector<int32_t> kpos(KV);
    for (int i = 0; i < KV; ++i) kpos[i] = i;
    DevBuf dkpos;
    dkpos.upload(kpos.data(), kpos.size() * sizeof(int32_t));
    std::vector<uint16_t> ho17(static_cast<size_t>(T) * Hq * HD), ho1(static_cast<size_t>(Hq) * HD);
    if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, dkb.ptr, dvb.ptr, static_cast<const int32_t*>(dkpos.ptr), KV, Hkv, HD, dk_fp8.ptr, dk_sf.ptr, dv_fp8.ptr, dv_sf.ptr) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dpos.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtopk.ptr), .topk_width = TOPKW, .num_q_tokens = T, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do17.ptr}) != 0 ||
        loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = static_cast<const uint8_t*>(dq.ptr) + 16 * Hq * HD * 2, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dpos.ptr) + 16, .topk_indices_opt = static_cast<const int32_t*>(dtopk.ptr) + 16 * TOPKW, .topk_width = TOPKW, .num_q_tokens = 1, .kv_len = KV, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do1.ptr}) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho17.data(), do17.ptr, ho17.size() * 2) != 0 ||
        loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL: gqa_attn_d256_gqa8_sparse_fp8 exec\n");
      return 1;
    }
    /* Verify row 16 of T=17 GQA-8 sparse FP8 kernel matches T=1 FlashAttention AND exact FP64 reference! */
    for (int hq_i = 0; hq_i < Hq; ++hq_i) {
      const int hkv_i = hq_i / (Hq / Hkv);
      std::vector<double> w(TOPKW, -1e30);
      double mx = -1e30;
      for (int c = 0; c < TOPKW; ++c) {
        const int kp = htopk[16 * TOPKW + c];
        if (kp < 0 || kp > hpos[16] || kp >= KV) continue;
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) {
          dot += bf16_to_f32_host(hq[(16 * Hq + hq_i) * HD + d]) *
                 bf16_to_f32_host(hk_bf16[(kp * Hkv + hkv_i) * HD + d]);
        }
        w[c] = dot * sc;
        mx = std::max(mx, w[c]);
      }
      double denom = 0.0;
      for (int c = 0; c < TOPKW; ++c) {
        if (w[c] > -1e20) { w[c] = std::exp(w[c] - mx); denom += w[c]; }
        else w[c] = 0.0;
      }
      for (int d : {0, 63, 128, 255}) {
        double ref = 0.0;
        for (int c = 0; c < TOPKW; ++c) {
          const int kp = htopk[16 * TOPKW + c];
          if (w[c] > 0.0) ref += (w[c] / denom) * bf16_to_f32_host(hv_bf16[(kp * Hkv + hkv_i) * HD + d]);
        }
        const float got17 = bf16_to_f32_host(ho17[(16 * Hq + hq_i) * HD + d]);
        const float got1 = bf16_to_f32_host(ho1[hq_i * HD + d]);
        check_close("gqa8_sparse_fp8_vs_t1", got17, got1, 1e-2f);
        check_close("gqa8_sparse_fp8_vs_ref", got17, static_cast<float>(ref), 3e-2f);
      }
    }
  }

  /* 18. Loom V2 Global-Pool Batched & Paged Ops (Phase A — 0-ULP vs Linear + B=3 Batched + Sink Padding!):
   *     Tests causal_conv1d_batched (dil=1 & dil=3), gated_delta_rule_batched (Ping-Pong),
   *     gqa_attn_paged_fp8 & bf16 (shuffled non-contiguous pages + mixed dense/sparse + pos=-1 sink),
   *     qsa_compress_groups_paged, and qsa_indexer_score_topk_paged (SMEM & global)! */
  {
    /* 18a. Batched Ping-Pong Conv1D (K=4, dil=1 & dil=3) + GDN (B=3 with seq 2 padded empty!) -> 0-ULP vs linear! */
    {
      constexpr int B = 3, T0 = 3, T1 = 2, T_TOT = T0 + T1;
      constexpr int Hk = 4, Hv = 8, Dk = 128, Dv = 128, CD = 2 * Hk * Dk + Hv * Dv;
      constexpr int NUM_SLOTS = 5; /* 0=Sink, 1=seq0_in, 2=seq0_out, 3=seq1_in, 4=seq1_out */
      std::vector<uint16_t> hx(T_TOT * CD), hw(CD * 4), ha(T_TOT * Hv), hb(T_TOT * Hv);
      std::vector<uint16_t> halog(Hv), hdt(Hv);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.017f * i + 0.1f));
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rn_host(0.20f * std::cos(0.013f * i));
      for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.15f * std::sin(0.031f * i));
      for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16_rn_host(0.10f * std::cos(0.029f * i));
      for (int h = 0; h < Hv; ++h) {
        halog[h] = f32_to_bf16_rn_host(-1.5f + 0.1f * h);
        hdt[h] = f32_to_bf16_rn_host(-0.5f + 0.05f * h);
      }
      const size_t conv_slot = static_cast<size_t>(CD) * 3;
      const size_t delta_slot = static_cast<size_t>(Hv) * Dk * Dv;
      std::vector<uint16_t> h_cpool(NUM_SLOTS * conv_slot, 0);
      std::vector<float> h_dpool(NUM_SLOTS * delta_slot, 0.0f);
      for (size_t i = 0; i < conv_slot; ++i) {
        h_cpool[1 * conv_slot + i] = f32_to_bf16_rn_host(0.1f * std::sin(0.021f * i));
        h_cpool[3 * conv_slot + i] = f32_to_bf16_rn_host(0.12f * std::cos(0.019f * i));
      }
      for (size_t i = 0; i < delta_slot; ++i) {
        h_dpool[1 * delta_slot + i] = 0.05f * std::sin(0.011f * i);
        h_dpool[3 * delta_slot + i] = 0.04f * std::cos(0.013f * i);
      }
      int32_t h_in[B] = {1, 3, 0}, h_out[B] = {2, 4, 0}, h_cu[B + 1] = {0, T0, T0 + T1, T0 + T1};

      DevBuf dx, dw, dcpool, ddpool, din, dout_s, dcu, dc_bat, dc_ref0, dc_ref1, d_st0, d_st1;
      DevBuf da, db, dalog, ddt, dg_bat, dg_ref0, dg_ref1, dd_st0_in, dd_st0_out, dd_st1_in, dd_st1_out;
      dx.upload(hx.data(), hx.size() * 2); dw.upload(hw.data(), hw.size() * 2);
      dcpool.upload(h_cpool.data(), h_cpool.size() * 2);
      ddpool.upload(h_dpool.data(), h_dpool.size() * 4);
      din.upload(h_in, sizeof(h_in)); dout_s.upload(h_out, sizeof(h_out)); dcu.upload(h_cu, sizeof(h_cu));
      dc_bat.alloc(T_TOT * CD * 2); dc_ref0.alloc(T0 * CD * 2); dc_ref1.alloc(T1 * CD * 2);
      d_st0.upload(h_cpool.data() + conv_slot, conv_slot * 2);
      d_st1.upload(h_cpool.data() + 3 * conv_slot, conv_slot * 2);
      da.upload(ha.data(), ha.size() * 2); db.upload(hb.data(), hb.size() * 2);
      dalog.upload(halog.data(), halog.size() * 2); ddt.upload(hdt.data(), hdt.size() * 2);
      dg_bat.alloc(T_TOT * Hv * Dv * 2); dg_ref0.alloc(T0 * Hv * Dv * 2); dg_ref1.alloc(T1 * Hv * Dv * 2);
      dd_st0_in.upload(h_dpool.data() + delta_slot, delta_slot * 4); dd_st0_out.alloc(delta_slot * 4);
      dd_st1_in.upload(h_dpool.data() + 3 * delta_slot, delta_slot * 4); dd_st1_out.alloc(delta_slot * 4);

      if (loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dx.ptr, dw.ptr, dcpool.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(dout_s.ptr), static_cast<const int32_t*>(dcu.ptr), B, CD, 4, 1, 1, dc_bat.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, d_st0.ptr, T0, CD, 4, 1, 1, dc_ref0.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, static_cast<const uint8_t*>(dx.ptr) + T0 * CD * 2, dw.ptr, d_st1.ptr, T1, CD, 4, 1, 1, dc_ref1.ptr) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_batched_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dc_bat.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dalog.ptr, .dt_bias_bf16 = ddt.ptr, .state_f32 = static_cast<float*>(ddpool.ptr), .state_in_slots = static_cast<const int32_t*>(din.ptr), .state_out_slots = static_cast<const int32_t*>(dout_s.ptr), .cu_tokens = static_cast<const int32_t*>(dcu.ptr), .num_tokens_or_seqs = B, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dg_bat.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_out_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dc_ref0.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dalog.ptr, .dt_bias_bf16 = ddt.ptr, .state_in_f32 = static_cast<const float*>(dd_st0_in.ptr), .state_f32 = static_cast<float*>(dd_st0_out.ptr), .num_tokens_or_seqs = T0, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dg_ref0.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_out_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dc_ref1.ptr, .a_bf16 = static_cast<const uint8_t*>(da.ptr) + T0 * Hv * 2, .b_bf16 = static_cast<const uint8_t*>(db.ptr) + T0 * Hv * 2, .a_log_bf16 = dalog.ptr, .dt_bias_bf16 = ddt.ptr, .state_in_f32 = static_cast<const float*>(dd_st1_in.ptr), .state_f32 = static_cast<float*>(dd_st1_out.ptr), .num_tokens_or_seqs = T1, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dg_ref1.ptr}) != 0) {
        std::fprintf(stderr, "FAIL: batched conv1d/gdn exec\n");
        return 1;
      }
      std::vector<uint16_t> ho_bat(T_TOT * Hv * Dv), ho_r0(T0 * Hv * Dv), ho_r1(T1 * Hv * Dv);
      std::vector<uint16_t> h_cpool_after(h_cpool.size());
      std::vector<float> h_dpool_after(h_dpool.size()), h_dr0(delta_slot);
      if (loom_cuda_memcpy_d2h(stream, ho_bat.data(), dg_bat.ptr, ho_bat.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_r0.data(), dg_ref0.ptr, ho_r0.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho_r1.data(), dg_ref1.ptr, ho_r1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_cpool_after.data(), dcpool.ptr, h_cpool_after.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_dpool_after.data(), ddpool.ptr, h_dpool_after.size() * 4) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_dr0.data(), dd_st0_out.ptr, h_dr0.size() * 4) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: batched conv1d/gdn d2h\n");
        return 1;
      }
      /* Verify 0-ULP bit-exact match for BOTH seq 0 and seq 1 AND input Ping-Pong slots untouched! */
      for (size_t i = 0; i < ho_r0.size(); ++i) {
        if (ho_bat[i] != ho_r0[i]) {
          std::fprintf(stderr, "FAIL [gdn_batched_0ulp_s0] i=%zu bat=0x%04x ref=0x%04x\n", i, ho_bat[i], ho_r0[i]);
          ++g_fail; break;
        }
      }
      for (size_t i = 0; i < ho_r1.size(); ++i) {
        if (ho_bat[ho_r0.size() + i] != ho_r1[i]) {
          std::fprintf(stderr, "FAIL [gdn_batched_0ulp_s1] i=%zu bat=0x%04x ref=0x%04x\n", i, ho_bat[ho_r0.size() + i], ho_r1[i]);
          ++g_fail; break;
        }
      }
      for (size_t i = 0; i < conv_slot; ++i) {
        if (h_cpool_after[1 * conv_slot + i] != h_cpool[1 * conv_slot + i]) {
          std::fprintf(stderr, "FAIL [conv_pingpong_preserved] i=%zu\n", i);
          ++g_fail; break;
        }
      }
      for (size_t i = 0; i < delta_slot; ++i) {
        if (h_dpool_after[1 * delta_slot + i] != h_dpool[1 * delta_slot + i]) {
          std::fprintf(stderr, "FAIL [delta_pingpong_preserved] i=%zu\n", i);
          ++g_fail; break;
        }
        if (h_dpool_after[2 * delta_slot + i] != h_dr0[i]) {
          std::fprintf(stderr, "FAIL [delta_batched_state_0ulp] i=%zu\n", i);
          ++g_fail; break;
        }
      }
    }

    /* 18b. Paged QSA FP8/BF16 Attention + Paged Compress + Paged Indexer (shuffled non-contiguous pages + Sink!) */
    {
      constexpr int PS = 16, R = 4, GPP = PS / R, MAX_P = 8, NUM_PAGES = 10, MAX_REQS = 3;
      constexpr int Hq = 16, Hkv = 2, HD = 256, KV_DIM = Hkv * HD, SF_DIM = Hkv * (HD / 32);
      constexpr int IDX_H = 4, IDX_D = 128, BUDGET = 32;
      constexpr int N_SEQ0 = 48; /* 3 full pages mapped non-contiguously to physical pages [7, 2, 5]! */
      const float sc = 1.0f / std::sqrt(static_cast<float>(HD));

      std::vector<int32_t> h_pt(MAX_REQS * MAX_P, 0);
      h_pt[1 * MAX_P + 0] = 7; h_pt[1 * MAX_P + 1] = 2; h_pt[1 * MAX_P + 2] = 5;
      h_pt[2 * MAX_P + 0] = 9; h_pt[2 * MAX_P + 1] = 3;

      std::vector<uint16_t> hk0(N_SEQ0 * KV_DIM), hv0(N_SEQ0 * KV_DIM), hraw0(N_SEQ0 * IDX_D);
      for (size_t i = 0; i < hk0.size(); ++i) hk0[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.015f * i));
      for (size_t i = 0; i < hv0.size(); ++i) hv0[i] = f32_to_bf16_rn_host(0.30f * std::sin(0.019f * i));
      for (size_t i = 0; i < hraw0.size(); ++i) hraw0[i] = f32_to_bf16_rn_host(0.20f * std::sin(0.023f * i));
      std::vector<uint16_t> hkw(IDX_D);
      for (int d = 0; d < IDX_D; ++d) hkw[d] = f32_to_bf16_rn_host(0.1f * std::cos(0.07f * d));

      std::vector<int32_t> slots0(N_SEQ0), lin_pos0(N_SEQ0);
      for (int p = 0; p < N_SEQ0; ++p) {
        slots0[p] = h_pt[1 * MAX_P + (p / PS)] * PS + (p % PS);
        lin_pos0[p] = p;
      }

      /* Batch T=3: t=0 -> seq0 pos=47 (sparse >32), t=1 -> seq1 pos=15 (dense <=32), t=2 -> padded sink pos=-1!
       * Sweep phase=0..31 (preserving original phase=0 and locking phase=2, 25, etc.) so paged vs linear FP8 0-ULP
       * parity is locked across rounding-boundary queries on all Apple Silicon & Paravirtual Metal GPUs. */
      constexpr int BT = 3, BB = 3;
      std::vector<uint16_t> hq(BT * Hq * HD), hqi(BT * IDX_H * IDX_D);
      for (size_t i = 0; i < hqi.size(); ++i) hqi[i] = f32_to_bf16_rn_host(0.35f * std::cos(0.017f * i));
      int32_t h_rslots[BB] = {1, 2, 0};
      int32_t h_t2s[BT] = {0, 1, 2};
      int32_t h_qpos[BT] = {47, 15, -1};
      const int32_t OUT_W = BUDGET + R - 1;

      DevBuf d_pt, d_rslots, d_t2s, d_qpos, d_slots0, d_lpos0, d_k0, d_v0, d_raw0, d_kw;
      DevBuf d_kfp8_p, d_ksf_p, d_vfp8_p, d_vsf_p, d_raw_p, d_grp_p;
      DevBuf d_kfp8_l, d_ksf_l, d_vfp8_l, d_vsf_l, d_grp_l;
      DevBuf d_q, d_qi, d_tk_p, d_tk_l, d_o_p, d_o_l;

      d_pt.upload(h_pt.data(), h_pt.size() * 4);
      d_rslots.upload(h_rslots, sizeof(h_rslots));
      d_t2s.upload(h_t2s, sizeof(h_t2s));
      d_qpos.upload(h_qpos, sizeof(h_qpos));
      d_slots0.upload(slots0.data(), slots0.size() * 4);
      d_lpos0.upload(lin_pos0.data(), lin_pos0.size() * 4);
      d_k0.upload(hk0.data(), hk0.size() * 2); d_v0.upload(hv0.data(), hv0.size() * 2);
      d_raw0.upload(hraw0.data(), hraw0.size() * 2); d_kw.upload(hkw.data(), hkw.size() * 2);
      d_kfp8_p.alloc(NUM_PAGES * PS * KV_DIM); d_vfp8_p.alloc(NUM_PAGES * PS * KV_DIM);
      d_ksf_p.alloc(NUM_PAGES * PS * SF_DIM * 2); d_vsf_p.alloc(NUM_PAGES * PS * SF_DIM * 2);
      d_raw_p.alloc(NUM_PAGES * PS * IDX_D * 2); d_grp_p.alloc(NUM_PAGES * GPP * IDX_D * 2);
      d_kfp8_l.alloc(N_SEQ0 * KV_DIM); d_vfp8_l.alloc(N_SEQ0 * KV_DIM);
      d_ksf_l.alloc(N_SEQ0 * SF_DIM * 2); d_vsf_l.alloc(N_SEQ0 * SF_DIM * 2);
      d_grp_l.alloc((N_SEQ0 / R) * IDX_D * 2);
      d_qi.upload(hqi.data(), hqi.size() * 2);
      d_tk_p.alloc(BT * OUT_W * 4); d_tk_l.alloc(OUT_W * 4);
      d_o_p.alloc(BT * Hq * HD * 2); d_o_l.alloc(Hq * HD * 2);

      if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, d_k0.ptr, d_v0.ptr, static_cast<const int32_t*>(d_slots0.ptr), N_SEQ0, Hkv, HD, d_kfp8_p.ptr, d_ksf_p.ptr, d_vfp8_p.ptr, d_vsf_p.ptr) != 0 ||
          loom_dev_scatter_rows_bf16(stream, d_raw0.ptr, IDX_D, 0, d_raw_p.ptr, IDX_D,
                                     static_cast<const int32_t*>(d_slots0.ptr), N_SEQ0, IDX_D) != 0 ||
          loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, d_k0.ptr, d_v0.ptr, static_cast<const int32_t*>(d_lpos0.ptr), N_SEQ0, Hkv, HD, d_kfp8_l.ptr, d_ksf_l.ptr, d_vfp8_l.ptr, d_vsf_l.ptr) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_compress_groups_paged_bf16, stream, LoomQsaCompressPagedDesc{.idx_k_raw_pool = d_raw_p.ptr, .k_norm_w_bf16 = d_kw.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = nullptr, .positions_dev = nullptr, .g0 = 0, .num_groups_or_tokens = N_SEQ0 / R, .max_pages_per_seq = MAX_P, .page_size = PS, .compress_ratio = R, .head_dim = IDX_D, .rotary_dim = 64, .rope_theta = 10000000.0f, .rope_pos_offset = 0, .eps = 1e-6f, .idx_k_grp_pool = d_grp_p.ptr}) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_compress_groups_bf16(stream, d_raw0.ptr, d_kw.ptr, 0, N_SEQ0 / R, R, IDX_D, 64, 10000000.0f, 0, 1e-6f, d_grp_l.ptr) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = d_qi.ptr, .k_grp_pool_bf16 = d_grp_p.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = static_cast<const int32_t*>(d_t2s.ptr), .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .max_groups_cap = 0, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = nullptr, .out_topk_indices = static_cast<int32_t*>(d_tk_p.ptr)}) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_indexer_score_topk(stream, d_qi.ptr, d_grp_l.ptr, static_cast<const int32_t*>(d_qpos.ptr), 1, N_SEQ0 / R, IDX_H, IDX_D, R, BUDGET, static_cast<int32_t*>(d_tk_l.ptr)) != 0) {
        std::fprintf(stderr, "FAIL: paged qsa/indexer exec\n");
        return 1;
      }
      std::vector<int32_t> htk_p(BT * OUT_W), htk_l(OUT_W);
      if (loom_cuda_memcpy_d2h(stream, htk_p.data(), d_tk_p.ptr, htk_p.size() * 4) != 0 ||
          loom_cuda_memcpy_d2h(stream, htk_l.data(), d_tk_l.ptr, htk_l.size() * 4) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL: paged qsa/indexer d2h\n");
        return 1;
      }
      for (int i = 0; i < OUT_W; ++i) {
        if (htk_p[i] != htk_l[i]) {
          std::fprintf(stderr, "FAIL [paged_idx_0ulp] i=%d paged=%d lin=%d\n", i, htk_p[i], htk_l[i]);
          ++g_fail; break;
        }
      }
      /* Also test BT9=9 (t=0..2 identical, t=3..8 padded sink pos=-1) to lock the T=8->9 chunk boundary at 0-ULP! */
      constexpr int BT9 = 9;
      int32_t h_t2s9[BT9] = {0, 1, 2, 2, 2, 2, 2, 2, 2};
      int32_t h_qpos9[BT9] = {47, 15, -1, -1, -1, -1, -1, -1, -1};
      std::vector<int32_t> htk_p9(BT9 * OUT_W, -1);
      std::copy(htk_p.begin(), htk_p.end(), htk_p9.begin());
      DevBuf d_t2s9, d_qpos9, d_tk_p9, d_q9, d_o_p9;
      d_t2s9.upload(h_t2s9, sizeof(h_t2s9));
      d_qpos9.upload(h_qpos9, sizeof(h_qpos9));
      d_tk_p9.upload(htk_p9.data(), htk_p9.size() * 4);
      d_o_p9.alloc(BT9 * Hq * HD * 2);

      std::vector<uint16_t> hq9(BT9 * Hq * HD, 0u);
      std::vector<uint16_t> ho_p(BT * Hq * HD), ho_p9(BT9 * Hq * HD), ho_l(Hq * HD);
      for (int phase = 0; phase < 32; ++phase) {
        const float phi = 0.2f + 0.01f * static_cast<float>(phase);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.021f * i + phi));
        std::copy(hq.begin(), hq.end(), hq9.begin());
        d_q.upload(hq.data(), hq.size() * 2);
        d_q9.upload(hq9.data(), hq9.size() * 2);
        if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8, stream, LoomGqaPagedDesc{.q_bf16 = d_q.ptr, .k_pool = d_kfp8_p.ptr, .k_sf_pool = d_ksf_p.ptr, .v_pool = d_vfp8_p.ptr, .v_sf_pool = d_vsf_p.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = static_cast<const int32_t*>(d_t2s.ptr), .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .topk_indices_opt = static_cast<const int32_t*>(d_tk_p.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o_p.ptr}) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8, stream, LoomGqaPagedDesc{.q_bf16 = d_q9.ptr, .k_pool = d_kfp8_p.ptr, .k_sf_pool = d_ksf_p.ptr, .v_pool = d_vfp8_p.ptr, .v_sf_pool = d_vsf_p.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = static_cast<const int32_t*>(d_t2s9.ptr), .q_positions_dev = static_cast<const int32_t*>(d_qpos9.ptr), .topk_indices_opt = static_cast<const int32_t*>(d_tk_p9.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT9, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o_p9.ptr}) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = d_q.ptr, .k_cache = d_kfp8_l.ptr, .k_sf_cache = d_ksf_l.ptr, .v_cache = d_vfp8_l.ptr, .v_sf_cache = d_vsf_l.ptr, .q_positions_dev = static_cast<const int32_t*>(d_qpos.ptr), .topk_indices_opt = static_cast<const int32_t*>(d_tk_l.ptr), .topk_width = OUT_W, .num_q_tokens = 1, .kv_len = N_SEQ0, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o_l.ptr}) != 0) {
          std::fprintf(stderr, "FAIL: paged qsa/attn exec (phase=%d)\n", phase);
          return 1;
        }
        if (loom_cuda_memcpy_d2h(stream, ho_p.data(), d_o_p.ptr, ho_p.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, ho_p9.data(), d_o_p9.ptr, ho_p9.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, ho_l.data(), d_o_l.ptr, ho_l.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL: paged qsa/attn d2h (phase=%d)\n", phase);
          return 1;
        }
        for (int i = 0; i < Hq * HD; ++i) {
          if (ho_p[i] != ho_l[i]) {
            std::fprintf(stderr, "FAIL [paged_attn_fp8_0ulp] phase=%d i=%d paged=0x%04x lin=0x%04x\n",
                         phase, i, ho_p[i], ho_l[i]);
            ++g_fail; break;
          }
          if (ho_p9[i] != ho_l[i]) {
            std::fprintf(stderr, "FAIL [paged_attn_fp8_t9_0ulp] phase=%d i=%d paged9=0x%04x lin=0x%04x\n",
                         phase, i, ho_p9[i], ho_l[i]);
            ++g_fail; break;
          }
          if (ho_p9[Hq * HD + i] != ho_p[Hq * HD + i]) {
            std::fprintf(stderr, "FAIL [paged_attn_fp8_t9_dense_0ulp] phase=%d i=%d p9=0x%04x p3=0x%04x\n",
                         phase, i, ho_p9[Hq * HD + i], ho_p[Hq * HD + i]);
            ++g_fail; break;
          }
        }
        /* Verify padded sink rows (t=2 in BT=3, t=2..8 in BT=9) output exact 0.0! */
        for (int i = 0; i < Hq * HD; ++i) {
          if (ho_p[2 * Hq * HD + i] != 0u) {
            std::fprintf(stderr, "FAIL [paged_attn_sink_zero] phase=%d i=%d got=0x%04x\n",
                         phase, i, ho_p[2 * Hq * HD + i]);
            ++g_fail; break;
          }
        }
        for (int s = 2; s < BT9; ++s) {
          bool bad_sink = false;
          for (int i = 0; i < Hq * HD; ++i) {
            if (ho_p9[s * Hq * HD + i] != 0u) {
              std::fprintf(stderr, "FAIL [paged_attn_t9_sink_zero] phase=%d t=%d i=%d got=0x%04x\n",
                           phase, s, i, ho_p9[s * Hq * HD + i]);
              ++g_fail; bad_sink = true; break;
            }
          }
          if (bad_sink) break;
        }
      }

      /* 18c. Cross-chunk non-zero dense page 9 + sparse page [7,2,5], pre-filled output sentinel 0x3c00,
       * verified 0-ULP vs per-row (T=1) linear decode for BOTH FP8 and BF16!
       * - Metal: BT=17 (valid rows 0, 1, 8, 16 across 3 <=8-token Split-K chunks) -> 0-ULP vs T=1 linear decode.
       * - CUDA:  BT=10 (valid rows 0, 1, 8, 9, staying <16 where CUDA FP8 paged & T=1 linear share flash_kernel)
       *          -> 0-ULP vs T=1 linear decode (at T>=16 CUDA FP8 paged intentionally switches to gqa8_sparse_fp8). */
      {
        constexpr int N_SEQ1 = PS; /* 16 tokens populating physical page 9 (non-zero dense KV) */
        const bool is_metal = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_METAL);
        const int BT_C = is_metal ? 17 : 10;
        const int last_valid = is_metal ? 16 : 9;
        std::vector<uint16_t> hk1(N_SEQ1 * KV_DIM), hv1(N_SEQ1 * KV_DIM);
        for (size_t i = 0; i < hk1.size(); ++i) hk1[i] = f32_to_bf16_rn_host(0.28f * std::sin(0.013f * i + 0.4f));
        for (size_t i = 0; i < hv1.size(); ++i) hv1[i] = f32_to_bf16_rn_host(0.22f * std::cos(0.017f * i - 0.3f));
        std::vector<int32_t> slots1(N_SEQ1), lin_pos1(N_SEQ1);
        for (int p = 0; p < N_SEQ1; ++p) {
          slots1[p] = h_pt[2 * MAX_P + 0] * PS + p; /* physical page 9 */
          lin_pos1[p] = p;
        }

        DevBuf d_slots1, d_lpos1, d_k1, d_v1;
        DevBuf d_kfp8_l1, d_ksf_l1, d_vfp8_l1, d_vsf_l1;
        DevBuf d_kbf_p, d_vbf_p;
        d_slots1.upload(slots1.data(), slots1.size() * 4);
        d_lpos1.upload(lin_pos1.data(), lin_pos1.size() * 4);
        d_k1.upload(hk1.data(), hk1.size() * 2);
        d_v1.upload(hv1.data(), hv1.size() * 2);
        d_kfp8_l1.alloc(N_SEQ1 * KV_DIM); d_vfp8_l1.alloc(N_SEQ1 * KV_DIM);
        d_ksf_l1.alloc(N_SEQ1 * SF_DIM * 2); d_vsf_l1.alloc(N_SEQ1 * SF_DIM * 2);
        d_kbf_p.alloc(NUM_PAGES * PS * KV_DIM * 2);
        d_vbf_p.alloc(NUM_PAGES * PS * KV_DIM * 2);

        if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, d_k1.ptr, d_v1.ptr, static_cast<const int32_t*>(d_slots1.ptr), N_SEQ1, Hkv, HD, d_kfp8_p.ptr, d_ksf_p.ptr, d_vfp8_p.ptr, d_vsf_p.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, d_k1.ptr, d_v1.ptr, static_cast<const int32_t*>(d_lpos1.ptr), N_SEQ1, Hkv, HD, d_kfp8_l1.ptr, d_ksf_l1.ptr, d_vfp8_l1.ptr, d_vsf_l1.ptr) != 0 ||
            loom_dev_scatter_rows_bf16(stream, d_k0.ptr, KV_DIM, 0, d_kbf_p.ptr, KV_DIM,
                                       static_cast<const int32_t*>(d_slots0.ptr), N_SEQ0, KV_DIM) != 0 ||
            loom_dev_scatter_rows_bf16(stream, d_v0.ptr, KV_DIM, 0, d_vbf_p.ptr, KV_DIM,
                                       static_cast<const int32_t*>(d_slots0.ptr), N_SEQ0, KV_DIM) != 0 ||
            loom_dev_scatter_rows_bf16(stream, d_k1.ptr, KV_DIM, 0, d_kbf_p.ptr, KV_DIM,
                                       static_cast<const int32_t*>(d_slots1.ptr), N_SEQ1, KV_DIM) != 0 ||
            loom_dev_scatter_rows_bf16(stream, d_v1.ptr, KV_DIM, 0, d_vbf_p.ptr, KV_DIM,
                                       static_cast<const int32_t*>(d_slots1.ptr), N_SEQ1, KV_DIM) != 0) {
          std::fprintf(stderr, "FAIL: paged 18c kv setup\n");
          return 1;
        }

        std::vector<int32_t> h_t2s17(BT_C, 2), h_qpos17(BT_C, -1);
        /* Valid rows in chunk 0 (t=0 sparse, t=1 dense), chunk 1 (t=8 dense), and tail (t=16 on Metal / t=9 on CUDA). */
        h_t2s17[0] = 0;          h_qpos17[0] = 47;
        h_t2s17[1] = 1;          h_qpos17[1] = 15;
        h_t2s17[8] = 1;          h_qpos17[8] = 15;
        h_t2s17[last_valid] = 0; h_qpos17[last_valid] = 47;

        std::vector<int32_t> htk_p17(BT_C * OUT_W, -1);
        std::copy(htk_l.begin(), htk_l.end(), htk_p17.begin());
        std::copy(htk_l.begin(), htk_l.end(), htk_p17.begin() + last_valid * OUT_W);

        std::vector<uint16_t> hq17(BT_C * Hq * HD, 0u);
        const int kValidRows[4] = {0, 1, 8, last_valid};
        constexpr float kRowPhi[4] = {0.22f, 0.45f, 0.77f, 1.13f};
        for (int r = 0; r < 4; ++r) {
          const int row = kValidRows[r];
          for (int i = 0; i < Hq * HD; ++i) {
            hq17[row * Hq * HD + i] = f32_to_bf16_rn_host(0.25f * std::sin(0.021f * i + kRowPhi[r]));
          }
        }
        std::vector<uint16_t> sentinel17(BT_C * Hq * HD, 0x3c00u);

        DevBuf d_t2s17, d_qpos17, d_tk_p17, d_q17, d_o17_fp8, d_o17_bf16;
        DevBuf d_q_row, d_pos_row, d_o_ref;
        d_t2s17.upload(h_t2s17.data(), h_t2s17.size() * 4);
        d_qpos17.upload(h_qpos17.data(), h_qpos17.size() * 4);
        d_tk_p17.upload(htk_p17.data(), htk_p17.size() * 4);
        d_q17.upload(hq17.data(), hq17.size() * 2);
        d_o17_fp8.upload(sentinel17.data(), sentinel17.size() * 2);
        d_o17_bf16.upload(sentinel17.data(), sentinel17.size() * 2);
        d_o_ref.alloc(Hq * HD * 2);

        if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8, stream, LoomGqaPagedDesc{.q_bf16 = d_q17.ptr, .k_pool = d_kfp8_p.ptr, .k_sf_pool = d_ksf_p.ptr, .v_pool = d_vfp8_p.ptr, .v_sf_pool = d_vsf_p.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = static_cast<const int32_t*>(d_t2s17.ptr), .q_positions_dev = static_cast<const int32_t*>(d_qpos17.ptr), .topk_indices_opt = static_cast<const int32_t*>(d_tk_p17.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT_C, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o17_fp8.ptr}) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_bf16, stream, LoomGqaPagedDesc{.q_bf16 = d_q17.ptr, .k_pool = d_kbf_p.ptr, .v_pool = d_vbf_p.ptr, .req_page_table = static_cast<const int32_t*>(d_pt.ptr), .req_slots = static_cast<const int32_t*>(d_rslots.ptr), .token_to_seq = static_cast<const int32_t*>(d_t2s17.ptr), .q_positions_dev = static_cast<const int32_t*>(d_qpos17.ptr), .topk_indices_opt = static_cast<const int32_t*>(d_tk_p17.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT_C, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o17_bf16.ptr}) != 0) {
          std::fprintf(stderr, "FAIL: paged 18c exec\n");
          return 1;
        }
        std::vector<uint16_t> ho17_fp8(BT_C * Hq * HD), ho17_bf16(BT_C * Hq * HD), ho_ref(Hq * HD);
        if (loom_cuda_memcpy_d2h(stream, ho17_fp8.data(), d_o17_fp8.ptr, ho17_fp8.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, ho17_bf16.data(), d_o17_bf16.ptr, ho17_bf16.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL: paged 18c d2h\n");
          return 1;
        }

        for (int r = 0; r < 4; ++r) {
          const int row = kValidRows[r];
          const bool is_sparse = (h_t2s17[row] == 0);
          const int32_t pos_val = h_qpos17[row];
          d_q_row.upload(hq17.data() + row * Hq * HD, Hq * HD * 2);
          d_pos_row.upload(&pos_val, sizeof(pos_val));

          /* Per-row (T=1) linear decode FP8 reference */
          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = d_q_row.ptr, .k_cache = is_sparse ? d_kfp8_l.ptr : d_kfp8_l1.ptr, .k_sf_cache = is_sparse ? d_ksf_l.ptr : d_ksf_l1.ptr, .v_cache = is_sparse ? d_vfp8_l.ptr : d_vfp8_l1.ptr, .v_sf_cache = is_sparse ? d_vsf_l.ptr : d_vsf_l1.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos_row.ptr), .topk_indices_opt = is_sparse ? static_cast<const int32_t*>(d_tk_l.ptr) : nullptr, .topk_width = is_sparse ? OUT_W : 0, .num_q_tokens = 1, .kv_len = is_sparse ? N_SEQ0 : N_SEQ1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o_ref.ptr}) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho_ref.data(), d_o_ref.ptr, ho_ref.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL: paged 18c fp8 linear ref row=%d\n", row);
            return 1;
          }
          bool any_nonzero = false;
          for (int i = 0; i < Hq * HD; ++i) {
            if (ho_ref[i] != 0u) any_nonzero = true;
            if (ho17_fp8[row * Hq * HD + i] != ho_ref[i]) {
              std::fprintf(stderr, "FAIL [paged_attn_18c_fp8_0ulp] row=%d i=%d paged=0x%04x lin=0x%04x\n",
                           row, i, ho17_fp8[row * Hq * HD + i], ho_ref[i]);
              ++g_fail; break;
            }
          }
          if (!any_nonzero) {
            std::fprintf(stderr, "FAIL [paged_attn_18c_fp8_nonzero] row=%d produced all zeros\n", row);
            ++g_fail;
          }

          /* Per-row (T=1) linear decode BF16 reference */
          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = d_q_row.ptr, .k_cache = is_sparse ? d_k0.ptr : d_k1.ptr, .v_cache = is_sparse ? d_v0.ptr : d_v1.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos_row.ptr), .topk_indices_opt = is_sparse ? static_cast<const int32_t*>(d_tk_l.ptr) : nullptr, .topk_width = is_sparse ? OUT_W : 0, .num_q_tokens = 1, .kv_len = is_sparse ? N_SEQ0 : N_SEQ1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = d_o_ref.ptr}) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho_ref.data(), d_o_ref.ptr, ho_ref.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL: paged 18c bf16 linear ref row=%d\n", row);
            return 1;
          }
          any_nonzero = false;
          for (int i = 0; i < Hq * HD; ++i) {
            if (ho_ref[i] != 0u) any_nonzero = true;
            if (ho17_bf16[row * Hq * HD + i] != ho_ref[i]) {
              std::fprintf(stderr, "FAIL [paged_attn_18c_bf16_0ulp] row=%d i=%d paged=0x%04x lin=0x%04x\n",
                           row, i, ho17_bf16[row * Hq * HD + i], ho_ref[i]);
              ++g_fail; break;
            }
          }
          if (!any_nonzero) {
            std::fprintf(stderr, "FAIL [paged_attn_18c_bf16_nonzero] row=%d produced all zeros\n", row);
            ++g_fail;
          }
        }

        /* Verify every padded sink row overwrote the 0x3c00 sentinel with exact 0x0000 for BOTH FP8 and BF16! */
        for (int t = 0; t < BT_C; ++t) {
          if (h_qpos17[t] >= 0) continue;
          for (int i = 0; i < Hq * HD; ++i) {
            if (ho17_fp8[t * Hq * HD + i] != 0u || ho17_bf16[t * Hq * HD + i] != 0u) {
              std::fprintf(stderr, "FAIL [paged_attn_18c_sink_zero] t=%d i=%d fp8=0x%04x bf16=0x%04x\n",
                           t, i, ho17_fp8[t * Hq * HD + i], ho17_bf16[t * Hq * HD + i]);
              ++g_fail; break;
            }
          }
        }
      }
    }
  }

  /* 19. SM120 Fused MXFP8 Norm-Quant (0-ULP bit-exact) + Indirect Fixed-Address MoE Table & Live 48B Graph Patch! */
  if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
    /* 19a. loom_dev_rmsnorm_plus1_mxfp8_bf16 vs separate rmsnorm_plus1 + quantize_bf16_to_mxfp8 */
    {
      constexpr int T = 6, HC = 4, D = 2048, ROWS = T * HC;
      std::vector<uint16_t> hx(ROWS * D), hw(HC * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.017f * i) - 0.1f * std::cos(0.005f * i));
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rn_host(0.15f * std::cos(0.023f * i));

      DevBuf dx, dw, do_bf_f, do_fp8_f, do_sc_f, do_bf_r, do_fp8_r, do_sc_r;
      dx.upload(hx.data(), hx.size() * 2);
      dw.upload(hw.data(), hw.size() * 2);
      do_bf_f.alloc(ROWS * D * 2); do_fp8_f.alloc(ROWS * D); do_sc_f.alloc(ROWS * (D / 32));
      do_bf_r.alloc(ROWS * D * 2); do_fp8_r.alloc(ROWS * D); do_sc_r.alloc(ROWS * (D / 32));

      if ((loom_dev_get_ext_qwen4()->rmsnorm_plus1_mxfp8_bf16 ? loom_dev_get_ext_qwen4()->rmsnorm_plus1_mxfp8_bf16(stream, dx.ptr, dw.ptr, ROWS, D, HC, 1e-6f, do_bf_f.ptr, do_fp8_f.ptr, do_sc_f.ptr) : -1) != 0 ||
          loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dx.ptr, dw.ptr, ROWS, D, HC, 1e-6f, do_bf_r.ptr) != 0 ||
          (loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8 ? loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8(stream, do_bf_r.ptr, T, HC * D, do_fp8_r.ptr, do_sc_r.ptr) : -1) != 0) {
        std::fprintf(stderr, "FAIL [19a] rmsnorm_plus1_mxfp8 exec\n");
        return 1;
      }
      std::vector<uint16_t> hbf_f(ROWS * D), hbf_r(ROWS * D);
      std::vector<uint8_t> hfp_f(ROWS * D), hfp_r(ROWS * D), hsc_f(ROWS * (D / 32)), hsc_r(ROWS * (D / 32));
      if (loom_cuda_memcpy_d2h(stream, hbf_f.data(), do_bf_f.ptr, hbf_f.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hbf_r.data(), do_bf_r.ptr, hbf_r.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hfp_f.data(), do_fp8_f.ptr, hfp_f.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hfp_r.data(), do_fp8_r.ptr, hfp_r.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hsc_f.data(), do_sc_f.ptr, hsc_f.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hsc_r.data(), do_sc_r.ptr, hsc_r.size()) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [19a] d2h\n");
        return 1;
      }
      if (hbf_f != hbf_r || hfp_f != hfp_r || hsc_f != hsc_r) {
        std::fprintf(stderr, "FAIL [19a] rmsnorm_plus1_mxfp8 bit mismatch (bf=%d fp8=%d sc=%d)\n",
                     hbf_f == hbf_r, hfp_f == hfp_r, hsc_f == hsc_r);
        ++g_fail;
      }
    }

    /* 19b. loom_dev_rmsnorm_gated_mxfp8_bf16 vs separate rmsnorm_gated + quantize_bf16_to_mxfp8 */
    {
      constexpr int T = 8, HV = 32, DV = 128, ROWS = T * HV;
      std::vector<uint16_t> hx(ROWS * DV), hg(ROWS * DV), hw(DV);
      for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = f32_to_bf16_rn_host(0.5f * std::sin(0.019f * i));
        hg[i] = f32_to_bf16_rn_host(0.7f * std::cos(0.013f * i));
      }
      for (int i = 0; i < DV; ++i) hw[i] = f32_to_bf16_rn_host(0.8f + 0.2f * std::sin(0.07f * i));

      DevBuf dx, dg, dw, do_bf_r, do_fp8_f, do_sc_f, do_fp8_r, do_sc_r;
      dx.upload(hx.data(), hx.size() * 2);
      dg.upload(hg.data(), hg.size() * 2);
      dw.upload(hw.data(), hw.size() * 2);
      do_bf_r.alloc(ROWS * DV * 2);
      do_fp8_f.alloc(ROWS * DV); do_sc_f.alloc(ROWS * (DV / 32));
      do_fp8_r.alloc(ROWS * DV); do_sc_r.alloc(ROWS * (DV / 32));

      if ((loom_dev_get_ext_qwen4()->rmsnorm_gated_mxfp8_bf16 ? loom_dev_get_ext_qwen4()->rmsnorm_gated_mxfp8_bf16(stream, dx.ptr, dg.ptr, dw.ptr, ROWS, DV, 1e-6f, 0, do_fp8_f.ptr, do_sc_f.ptr) : -1) != 0 ||
          loom_dev_get_ext_qwen4()->rmsnorm_gated_bf16(stream, dx.ptr, dg.ptr, dw.ptr, ROWS, DV, 1e-6f, 0, do_bf_r.ptr) != 0 ||
          (loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8 ? loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8(stream, do_bf_r.ptr, T, HV * DV, do_fp8_r.ptr, do_sc_r.ptr) : -1) != 0) {
        std::fprintf(stderr, "FAIL [19b] rmsnorm_gated_mxfp8 exec\n");
        return 1;
      }
      std::vector<uint8_t> hfp_f(ROWS * DV), hfp_r(ROWS * DV), hsc_f(ROWS * (DV / 32)), hsc_r(ROWS * (DV / 32));
      if (loom_cuda_memcpy_d2h(stream, hfp_f.data(), do_fp8_f.ptr, hfp_f.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hfp_r.data(), do_fp8_r.ptr, hfp_r.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hsc_f.data(), do_sc_f.ptr, hsc_f.size()) != 0 ||
          loom_cuda_memcpy_d2h(stream, hsc_r.data(), do_sc_r.ptr, hsc_r.size()) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [19b] d2h\n");
        return 1;
      }
      if (hfp_f != hfp_r || hsc_f != hsc_r) {
        std::fprintf(stderr, "FAIL [19b] rmsnorm_gated_mxfp8 bit mismatch (fp8=%d sc=%d)\n",
                     hfp_f == hfp_r, hsc_f == hsc_r);
        ++g_fail;
      }
    }

    /* 19c. loom_dev_fp8_moe_topk_devptrs_bf16: live 48B host-mapped -> L1 VRAM pointer patch inside 1 CUDA Graph! */
    {
      constexpr int T = 4, K = 2, E = 4, D = 256, I = 128, BM = 128, BK = 128;
      std::vector<uint16_t> hx(T * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.03f * i));
      std::vector<int32_t> hids = {0, 2, 1, 3, 2, 0, 3, 2};
      std::vector<float> hwts = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.8f, 0.2f};

      std::vector<uint8_t> w_gu(I * D, 0x38u), w_dn(D * I, 0x3Cu); /* FP8 1.0 & 1.5 */
      std::vector<float> sf_gu((I / BM) * (D / BK), 0.25f), sf_dn((D / BM) * (I / BK), 0.125f);

      /* Place expert 2 initially in L2 Host-Mapped RAM, then promote to L1 VRAM with 48B live patch! */
      void* h_map_gu = nullptr; void* d_map_gu = nullptr;
      void* h_map_dn = nullptr; void* d_map_dn = nullptr;
      void* h_map_sgu = nullptr; void* d_map_sgu = nullptr;
      void* h_map_sdn = nullptr; void* d_map_sdn = nullptr;
      if (loom_cuda_host_alloc_mapped(&h_map_gu, &d_map_gu, w_gu.size()) != 0 ||
          loom_cuda_host_alloc_mapped(&h_map_dn, &d_map_dn, w_dn.size()) != 0 ||
          loom_cuda_host_alloc_mapped(&h_map_sgu, &d_map_sgu, sf_gu.size() * 4) != 0 ||
          loom_cuda_host_alloc_mapped(&h_map_sdn, &d_map_sdn, sf_dn.size() * 4) != 0) {
        std::fprintf(stderr, "FAIL [19c] mapped alloc\n");
        return 1;
      }
      std::memcpy(h_map_gu, w_gu.data(), w_gu.size());
      std::memcpy(h_map_dn, w_dn.data(), w_dn.size());
      std::memcpy(h_map_sgu, sf_gu.data(), sf_gu.size() * 4);
      std::memcpy(h_map_sdn, sf_dn.data(), sf_dn.size() * 4);

      DevBuf dw_gu, dw_dn, dsf_gu, dsf_dn, dx, dids, dwts, dtab, dhits, dout_g, dout_ref;
      dw_gu.upload(w_gu.data(), w_gu.size());
      dw_dn.upload(w_dn.data(), w_dn.size());
      dsf_gu.upload(sf_gu.data(), sf_gu.size() * 4);
      dsf_dn.upload(sf_dn.data(), sf_dn.size() * 4);
      dx.upload(hx.data(), hx.size() * 2);
      dids.upload(hids.data(), hids.size() * 4);
      dwts.upload(hwts.data(), hwts.size() * 4);
      dhits.alloc(E * sizeof(uint32_t));
      loom_cuda_memset(stream, dhits.ptr, 0, E * sizeof(uint32_t));
      dout_g.alloc(T * D * 2);
      dout_ref.alloc(T * D * 2);

      std::vector<LoomFp8ExpertPtrs> htab(E);
      for (int e = 0; e < E; ++e) {
        htab[e] = {dw_gu.ptr, dsf_gu.ptr, dw_gu.ptr, dsf_gu.ptr, dw_dn.ptr, dsf_dn.ptr};
      }
      htab[2] = {d_map_gu, d_map_sgu, d_map_gu, d_map_sgu, d_map_dn, d_map_sdn};
      dtab.upload(htab.data(), htab.size() * sizeof(LoomFp8ExpertPtrs));

      /* Reference with host ptrs + capture 1 CUDA graph with dev ptrs + replay AFTER 48B live patch! */
      if (loom_dev_get_ext_qwen4()->fp8_moe_topk_bf16(stream, dx.ptr, htab.data(), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, BM, BK, 0, dout_ref.ptr) != 0 ||
          (loom_dev_get_ext_qwen4()->fp8_moe_topk_devptrs_bf16 ? loom_dev_get_ext_qwen4()->fp8_moe_topk_devptrs_bf16(stream, dx.ptr, static_cast<const LoomFp8ExpertPtrs*>(dtab.ptr), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, BM, BK, 0, static_cast<uint32_t*>(dhits.ptr), dout_g.ptr) : -1) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [19c] warmup\n");
        return 1;
      }
      loom_cuda_memset(stream, dhits.ptr, 0, E * sizeof(uint32_t));
      void* gexec = nullptr;
      if (loom_cuda_graph_begin_capture(stream) != 0) return 1;
      int32_t cap_rc = (loom_dev_get_ext_qwen4()->fp8_moe_topk_devptrs_bf16 ? loom_dev_get_ext_qwen4()->fp8_moe_topk_devptrs_bf16(stream, dx.ptr, static_cast<const LoomFp8ExpertPtrs*>(dtab.ptr), E, static_cast<const int32_t*>(dids.ptr), static_cast<const float*>(dwts.ptr), T, K, D, I, BM, BK, 0, static_cast<uint32_t*>(dhits.ptr), dout_g.ptr) : -1);
      int32_t end_rc = loom_cuda_graph_end_capture(stream, &gexec);
      if (cap_rc != 0 || end_rc != 0 || !gexec) {
        std::fprintf(stderr, "FAIL [19c] graph capture rc=%d end=%d\n", cap_rc, end_rc);
        return 1;
      }
      /* Live 48B patch: promote expert 2 from L2 Mapped Host -> L1 VRAM with ZERO recapture! */
      LoomFp8ExpertPtrs patched = {dw_gu.ptr, dsf_gu.ptr, dw_gu.ptr, dsf_gu.ptr, dw_dn.ptr, dsf_dn.ptr};
      if (loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(dtab.ptr) + 2 * sizeof(LoomFp8ExpertPtrs),
                               &patched, sizeof(LoomFp8ExpertPtrs)) != 0 ||
          loom_cuda_graph_launch(gexec, stream) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        loom_cuda_graph_destroy(gexec);
        std::fprintf(stderr, "FAIL [19c] live patch + replay\n");
        return 1;
      }
      loom_cuda_graph_destroy(gexec);

      std::vector<uint16_t> ho_g(T * D), ho_r(T * D);
      uint32_t hhits[E]{};
      loom_cuda_memcpy_d2h(stream, ho_g.data(), dout_g.ptr, ho_g.size() * 2);
      loom_cuda_memcpy_d2h(stream, ho_r.data(), dout_ref.ptr, ho_r.size() * 2);
      loom_cuda_memcpy_d2h(stream, hhits, dhits.ptr, sizeof(hhits));
      loom_cuda_stream_sync(stream);
      if (ho_g != ho_r || hhits[0] != 2 || hhits[1] != 1 || hhits[2] != 3 || hhits[3] != 2) {
        std::fprintf(stderr, "FAIL [19c] devptrs mismatch eq=%d hits=[%u,%u,%u,%u]\n",
                     ho_g == ho_r, hhits[0], hhits[1], hhits[2], hhits[3]);
        ++g_fail;
      }
      loom_cuda_host_free(h_map_gu);
      loom_cuda_host_free(h_map_dn);
      loom_cuda_host_free(h_map_sgu);
      loom_cuda_host_free(h_map_sdn);
    }

    /* 19d. SM120 MXFP8 batched decode GEMM M=16 and M=25 (kSplitK=4, kSplitK=2, AND grid_splitk N=260 K=4096)
     *      must be 0-ULP bit-identical to running M=1 per row! */
    if (loom_cuda_has_sm120_mxfp8() != 0) {
      const std::pair<int32_t, int32_t> shapes[3] = {{256, 1024}, {2560, 1024}, {260, 4096}};
      for (const auto& [N, K] : shapes) {
        for (int32_t M : {16, 25}) {
          std::vector<uint16_t> ha(static_cast<size_t>(M) * K);
          std::vector<uint8_t> hb(static_cast<size_t>(N) * K);
          std::vector<float> hsc(static_cast<size_t>(N));
          for (size_t i = 0; i < ha.size(); ++i) {
            ha[i] = f32_to_bf16_rn_host(0.45f * std::sin(0.017f * i + 0.13f));
          }
          for (size_t i = 0; i < hb.size(); ++i) {
            hb[i] = static_cast<uint8_t>(((i * 37u + 11u) & 0x3Fu) | ((i & 1u) ? 0x80u : 0x00u));
          }
          for (int32_t n = 0; n < N; ++n) hsc[n] = 0.01f * (1.0f + (n % 7) * 0.25f);

          DevBuf da, da_fp8, da_sc, db, dsc, do_batch, do_ref;
          da.upload(ha.data(), ha.size() * 2);
          da_fp8.alloc(static_cast<size_t>(M) * K);
          da_sc.alloc(static_cast<size_t>(M) * (K / 32));
          db.upload(hb.data(), hb.size());
          dsc.upload(hsc.data(), hsc.size() * sizeof(float));
          do_batch.alloc(static_cast<size_t>(M) * N * 2);
          do_ref.alloc(static_cast<size_t>(M) * N * 2);

          if ((loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8 ? loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8(stream, da.ptr, M, K, da_fp8.ptr, da_sc.ptr) : -1) != 0 ||
              (loom_dev_get_ext_qwen4()->gemm_mxfp8_decode_bf16 ? loom_dev_get_ext_qwen4()->gemm_mxfp8_decode_bf16(stream, da_fp8.ptr, da_sc.ptr, db.ptr, static_cast<const float*>(dsc.ptr), nullptr, M, N, K, 1.0f, 0.0f, do_batch.ptr) : -1) != 0) {
            std::fprintf(stderr, "FAIL [19d] batched mxfp8 decode M=%d N=%d\n", M, N);
            return 1;
          }
          for (int32_t m = 0; m < M; ++m) {
            if ((loom_dev_get_ext_qwen4()->gemm_mxfp8_decode_bf16 ? loom_dev_get_ext_qwen4()->gemm_mxfp8_decode_bf16(stream, static_cast<const uint8_t*>(da_fp8.ptr) + static_cast<size_t>(m) * K, static_cast<const uint8_t*>(da_sc.ptr) + static_cast<size_t>(m) * (K / 32), db.ptr, static_cast<const float*>(dsc.ptr), nullptr, 1, N, K, 1.0f, 0.0f, static_cast<uint8_t*>(do_ref.ptr) + static_cast<size_t>(m) * N * 2) : -1) != 0) {
              std::fprintf(stderr, "FAIL [19d] ref M=1 m=%d N=%d\n", m, N);
              return 1;
            }
          }
          std::vector<uint16_t> ho_b(static_cast<size_t>(M) * N), ho_r(static_cast<size_t>(M) * N);
          if (loom_cuda_memcpy_d2h(stream, ho_b.data(), do_batch.ptr, ho_b.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho_r.data(), do_ref.ptr, ho_r.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            return 1;
          }
          if (ho_b != ho_r) {
            std::fprintf(stderr, "FAIL [19d] SM120 mxfp8_decode M=%d N=%d not 0-ULP vs M=1!\n", M, N);
            ++g_fail;
          }
        }
      }
    }
  }

  /* 20. Round-4 Zero-Spill Kernel Edge-Case & Fallback Coverage:
   *     Directly verifies gdn_coalesced128 (T=10, EmitOut=true & false), gdn_wy_chunk32_prepare (T=40),
   *     moe_router_softmax_topk_warp (E=384 > 256), topk_f32 stage1/stage2 (top_k=40 > 32),
   *     causal_conv1d_batched (K=4,dil=3 & K=3,dil=2 generic), and rope_neox_partial (large pos). */
  {
    /* 20a. GDN T=10 (coalesced128 EmitOut=true & false) and T=40 (WY chunk32 with partial tail chunk mc=8). */
    for (int T : {10, 40}) {
      constexpr int Hk = 2, Hv = 4, Dk = 128, Dv = 128;
      constexpr int CD = 2 * Hk * Dk + Hv * Dv;
      std::vector<uint16_t> hqkv(T * CD), ha(T * Hv), hb(T * Hv), hal(Hv), hdt(Hv), ho(T * Hv * Dv);
      for (int i = 0; i < T * CD; ++i) hqkv[i] = f32_to_bf16_rn_host(0.18f * std::sin(0.053f * i + 0.1f));
      for (int i = 0; i < T * Hv; ++i) {
        ha[i] = f32_to_bf16_rn_host(-0.6f + 0.03f * (i % 19));
        hb[i] = f32_to_bf16_rn_host(-0.3f + 0.07f * (i % 13));
      }
      for (int i = 0; i < Hv; ++i) {
        hal[i] = f32_to_bf16_rn_host(-1.2f + 0.15f * i);
        hdt[i] = f32_to_bf16_rn_host(0.4f);
      }
      std::vector<float> hS_in(Hv * Dk * Dv), hS_out(Hv * Dk * Dv);
      for (size_t i = 0; i < hS_in.size(); ++i) hS_in[i] = 0.03f * std::cos(0.017f * i);
      DevBuf dqkv, da, db, dal, ddt, dSin, dSout, dout;
      dqkv.upload(hqkv.data(), hqkv.size() * 2);
      da.upload(ha.data(), ha.size() * 2);
      db.upload(hb.data(), hb.size() * 2);
      dal.upload(hal.data(), hal.size() * 2);
      ddt.upload(hdt.data(), hdt.size() * 2);
      dSin.upload(hS_in.data(), hS_in.size() * 4);
      dSout.alloc(hS_out.size() * 4);
      dout.alloc(ho.size() * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_out_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dqkv.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dal.ptr, .dt_bias_bf16 = ddt.ptr, .state_in_f32 = static_cast<const float*>(dSin.ptr), .state_f32 = static_cast<float*>(dSout.ptr), .num_tokens_or_seqs = T, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = dout.ptr}) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho.data(), dout.ptr, ho.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hS_out.data(), dSout.ptr, hS_out.size() * 4) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [20a] gdn T=%d exec\n", T);
        return 1;
      }
      /* For T=10 on CUDA, also verify EmitOut=false produces 0-ULP identical state_out_f32! */
      if (T == 10 && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
        DevBuf dSout_no;
        dSout_no.alloc(hS_out.size() * 4);
        std::vector<float> hS_no(hS_out.size());
        if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gated_delta_rule_out_bf16, stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = dqkv.ptr, .a_bf16 = da.ptr, .b_bf16 = db.ptr, .a_log_bf16 = dal.ptr, .dt_bias_bf16 = ddt.ptr, .state_in_f32 = static_cast<const float*>(dSin.ptr), .state_f32 = static_cast<float*>(dSout_no.ptr), .num_tokens_or_seqs = T, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = 1e-6f, .out_bf16 = nullptr}) != 0 ||
            loom_cuda_memcpy_d2h(stream, hS_no.data(), dSout_no.ptr, hS_no.size() * 4) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL [20a] gdn T=10 EmitOut=false exec\n");
          return 1;
        }
        if (hS_no != hS_out) {
          std::fprintf(stderr, "FAIL [20a] gdn T=10 EmitOut=false state mismatch!\n");
          ++g_fail;
        }
      }
      /* CPU FP32 reference check on representative heads & tokens (including partial tail token T-1). */
      for (int hv : {0, 3}) {
        int hk = hv / (Hv / Hk);
        std::vector<float> S(hS_in.begin() + hv * Dk * Dv, hS_in.begin() + (hv + 1) * Dk * Dv);
        float a_exp = std::exp(bf16_to_f32_host(hal[hv]));
        float dt_b = bf16_to_f32_host(hdt[hv]);
        for (int t = 0; t < T; ++t) {
          std::vector<float> q(Dk), k(Dk), v(Dv);
          float q2 = 0.0f, k2 = 0.0f;
          for (int j = 0; j < Dk; ++j) {
            q[j] = bf16_to_f32_host(hqkv[t * CD + hk * Dk + j]);
            k[j] = bf16_to_f32_host(hqkv[t * CD + Hk * Dk + hk * Dk + j]);
            q2 += q[j] * q[j];
            k2 += k[j] * k[j];
          }
          float iq = 1.0f / std::sqrt(q2 + 1e-6f) / std::sqrt(static_cast<float>(Dk));
          float ik = 1.0f / std::sqrt(k2 + 1e-6f);
          for (int j = 0; j < Dk; ++j) { q[j] *= iq; k[j] *= ik; }
          for (int j = 0; j < Dv; ++j) v[j] = bf16_to_f32_host(hqkv[t * CD + 2 * Hk * Dk + hv * Dv + j]);
          float av = bf16_to_f32_host(ha[t * Hv + hv]) + dt_b;
          float g = -a_exp * ((av > 20.0f) ? av : std::log1p(std::exp(av)));
          float dec = std::exp(g);
          float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32_host(hb[t * Hv + hv])));
          for (int j = 0; j < Dk * Dv; ++j) S[j] *= dec;
          std::vector<float> kv(Dv, 0.0f);
          for (int j = 0; j < Dk; ++j)
            for (int d = 0; d < Dv; ++d) kv[d] += S[j * Dv + d] * k[j];
          for (int j = 0; j < Dk; ++j)
            for (int d = 0; d < Dv; ++d) S[j * Dv + d] += k[j] * ((v[d] - kv[d]) * beta);
          if (t == 0 || t == T / 2 || t == T - 1) {
            for (int d = 0; d < Dv; d += 29) {
              float o = 0.0f;
              for (int j = 0; j < Dk; ++j) o += S[j * Dv + d] * q[j];
              check_close(T == 10 ? "gdn_coalesced128_t10" : "gdn_wy_chunk32_t40",
                          bf16_to_f32_host(ho[(t * Hv + hv) * Dv + d]), o, 2e-2f);
            }
          }
        }
        for (int idx = 0; idx < Dk * Dv; idx += 509) {
          check_close(T == 10 ? "gdn_coalesced128_S" : "gdn_wy_chunk32_S",
                      hS_out[hv * Dk * Dv + idx], S[idx], 2e-2f);
        }
      }
    }

    /* 20b. Softmax MoE Router Top-K with E=384 (>256 -> exercises moe_router_softmax_topk_warp_kernel). */
    {
      constexpr int T = 3, E = 384, K = 8;
      std::vector<float> hlog(T * E), hwts(T * K);
      std::vector<int32_t> hids(T * K);
      for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
          hlog[t * E + e] = 2.0f * std::sin(0.11f * (t * 41 + e)) + 0.4f * std::cos(0.07f * e);
        }
        hlog[t * E + 300] = 3.5f;
        hlog[t * E + 310] = 3.5f; /* exact tie check -> lower index 300 must precede 310 */
      }
      DevBuf dlog, dids, dwts;
      dlog.upload(hlog.data(), hlog.size() * sizeof(float));
      dids.alloc(hids.size() * sizeof(int32_t));
      dwts.alloc(hwts.size() * sizeof(float));
      if (loom_dev_get_ext_qwen4()->moe_router_softmax_topk(stream, static_cast<const float*>(dlog.ptr), T, E, K, true, static_cast<int32_t*>(dids.ptr), static_cast<float*>(dwts.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hids.data(), dids.ptr, hids.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hwts.data(), dwts.ptr, hwts.size() * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [20b] moe_router_softmax_topk E=384 exec\n");
        return 1;
      }
      for (int t = 0; t < T; ++t) {
        std::vector<double> probs(E);
        double mx = -1e30;
        for (int e = 0; e < E; ++e) mx = std::max(mx, static_cast<double>(hlog[t * E + e]));
        double sum = 0.0;
        for (int e = 0; e < E; ++e) { probs[e] = std::exp(hlog[t * E + e] - mx); sum += probs[e]; }
        for (int e = 0; e < E; ++e) probs[e] /= sum;
        std::vector<int> ord(E);
        for (int e = 0; e < E; ++e) ord[e] = e;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return probs[a] > probs[b]; });
        double wsum = 0.0;
        for (int k = 0; k < K; ++k) wsum += probs[ord[k]];
        for (int k = 0; k < K; ++k) {
          if (hids[t * K + k] != ord[k]) {
            std::fprintf(stderr, "FAIL [20b router E=384] t=%d k=%d got=%d ref=%d\n", t, k, hids[t * K + k], ord[k]);
            ++g_fail;
          }
          check_close("router_e384_wt", hwts[t * K + k], static_cast<float>(probs[ord[k]] / wsum), 1e-4f);
        }
      }
    }

    /* 20c. Top-K F32 multi-chunk (KC=9000 -> num_chunks=3) cross-chunk ties + -FLT_MAX / -INF / NaN edge cases! */
    {
      constexpr int KR = 3, KC = 9000, KK = 40;
      std::vector<float> hsc(KR * KC), hov(KR * KK);
      std::vector<int32_t> hoi(KR * KK);
      for (int r = 0; r < KR; ++r) {
        for (int c = 0; c < KC; ++c) {
          hsc[r * KC + c] = std::sin(0.019f * (r * 173 + c)) + 0.002f * static_cast<float>((c * 23 + r) % 89);
        }
        /* True cross-chunk exact ties across chunks 0, 1, 2 (chunk_len = 3000): 123 < 3500 < 7500! */
        hsc[r * KC + 123] = 5.0f;
        hsc[r * KC + 3500] = 5.0f;
        hsc[r * KC + 7500] = 5.0f;
      }
      DevBuf dsc, doi, dov;
      dsc.upload(hsc.data(), hsc.size() * sizeof(float));
      doi.alloc(hoi.size() * sizeof(int32_t));
      dov.alloc(hov.size() * sizeof(float));
      if (loom_dev_topk_f32(stream, static_cast<const float*>(dsc.ptr), KR, KC, KK,
                            static_cast<int32_t*>(doi.ptr), static_cast<float*>(dov.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hoi.data(), doi.ptr, hoi.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hov.data(), dov.ptr, hov.size() * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [20c] topk_f32 top_k=40 multi-chunk exec\n");
        return 1;
      }
      for (int r = 0; r < KR; ++r) {
        std::vector<int> idx(KC);
        for (int c = 0; c < KC; ++c) idx[c] = c;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
          return hsc[r * KC + a] > hsc[r * KC + b];
        });
        for (int k = 0; k < KK; ++k) {
          if (hoi[r * KK + k] != idx[k]) {
            std::fprintf(stderr, "FAIL [20c topk40] r=%d k=%d got=%d ref=%d\n", r, k, hoi[r * KK + k], idx[k]);
            ++g_fail;
            break;
          }
          check_close("topk40_val", hov[r * KK + k], hsc[r * KC + idx[k]], 1e-6f);
        }
      }

      /* Edge-case matrix on BOTH fast path (top_k=16) and fallback path (top_k=40):
       *   row 0: all -FLT_MAX (ties -> 0, 1, ..., top_k-1)
       *   row 1: masked logits (5 finite + 1 NaN at col 0 + rest -INFINITY -> finite first, then -INF, NaN last!)
       *   row 2: NaN-heavy row with +INF, finite, -FLT_MAX, -INF, NaN */
      for (int ek : {16, 40}) {
        constexpr int ER = 3, EC = 64;
        const float ninf = -std::numeric_limits<float>::infinity();
        const float pinf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> eh(ER * EC, -FLT_MAX);
        /* row 1: col 0 = NaN, cols 5, 19, 31, 42, 60 finite, all others -INF */
        for (int c = 0; c < EC; ++c) eh[1 * EC + c] = ninf;
        eh[1 * EC + 0] = qnan;
        eh[1 * EC + 5] = 1.5f;
        eh[1 * EC + 19] = -3.0f;
        eh[1 * EC + 31] = 1.5f;
        eh[1 * EC + 42] = -FLT_MAX;
        eh[1 * EC + 60] = 0.0f;
        /* row 2: mixed NaN, +INF, -INF, -FLT_MAX */
        for (int c = 0; c < EC; ++c) eh[2 * EC + c] = (c % 3 == 0) ? qnan : ((c % 3 == 1) ? ninf : -FLT_MAX);
        eh[2 * EC + 7] = pinf;
        eh[2 * EC + 22] = pinf;
        eh[2 * EC + 11] = -10.0f;

        std::vector<int32_t> eoi(ER * ek, -99);
        std::vector<float> eov(ER * ek, 0.0f);
        DevBuf edsc, edoi, edov;
        edsc.upload(eh.data(), eh.size() * sizeof(float));
        edoi.alloc(eoi.size() * sizeof(int32_t));
        edov.alloc(eov.size() * sizeof(float));
        if (loom_dev_topk_f32(stream, static_cast<const float*>(edsc.ptr), ER, EC, ek,
                              static_cast<int32_t*>(edoi.ptr), static_cast<float*>(edov.ptr)) != 0 ||
            loom_cuda_memcpy_d2h(stream, eoi.data(), edoi.ptr, eoi.size() * sizeof(int32_t)) != 0 ||
            loom_cuda_memcpy_d2h(stream, eov.data(), edov.ptr, eov.size() * sizeof(float)) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL [20c edge] topk_f32 ek=%d exec\n", ek);
          return 1;
        }
        auto ref_better = [](float av, int a, float bv, int b) -> bool {
          const bool an = std::isnan(av), bn = std::isnan(bv);
          if (an != bn) return bn;
          if (an) return a < b;
          return (av > bv) || (av == bv && a < b);
        };
        for (int r = 0; r < ER; ++r) {
          std::vector<int> ord(EC);
          for (int c = 0; c < EC; ++c) ord[c] = c;
          std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return ref_better(eh[r * EC + a], a, eh[r * EC + b], b);
          });
          for (int k = 0; k < ek; ++k) {
            if (eoi[r * ek + k] != ord[k]) {
              std::fprintf(stderr, "FAIL [20c edge ek=%d r=%d k=%d] got=%d (%.3g) ref=%d (%.3g)\n",
                           ek, r, k, eoi[r * ek + k], eov[r * ek + k], ord[k], eh[r * EC + ord[k]]);
              ++g_fail;
              break;
            }
            const float ref_v = eh[r * EC + ord[k]];
            const float got_v = eov[r * ek + k];
            const bool val_ok = (std::isnan(ref_v) && std::isnan(got_v)) || (got_v == ref_v);
            if (!val_ok) {
              std::fprintf(stderr, "FAIL [20c edge val ek=%d r=%d k=%d] got=%.6g ref=%.6g\n",
                           ek, r, k, got_v, ref_v);
              ++g_fail;
              break;
            }
          }
        }
      }
    }

    /* 20d. Batched Causal Conv1D: K=4,dil=3 (k4_d3_batched) + generic boundaries (K=3,d=2; K=1,d=1; K=8,d=2; K=5,d=4) + invalid guards! */
    for (std::pair<int, int> kd : {std::make_pair(4, 3), std::make_pair(3, 2),
                                   std::make_pair(1, 1), std::make_pair(8, 2), std::make_pair(5, 4)}) {
      const int K = kd.first, DIL = kd.second, SLEN = (K - 1) * DIL;
      constexpr int B = 2, T0 = 5, T1 = 4, T_TOT = T0 + T1, C = 96, NSLOTS = 5;
      std::vector<uint16_t> hx(T_TOT * C), hw(C * K);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.031f * i + 0.2f));
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rn_host(0.30f * std::cos(0.043f * i));
      const size_t slot_e = static_cast<size_t>(C) * static_cast<size_t>(SLEN);
      const size_t alloc_slot_e = std::max<size_t>(slot_e, 16u);
      std::vector<uint16_t> hpool(NSLOTS * alloc_slot_e, 0);
      for (size_t i = 0; i < slot_e; ++i) {
        hpool[1 * slot_e + i] = f32_to_bf16_rn_host(0.15f * std::sin(0.019f * i));
        hpool[3 * slot_e + i] = f32_to_bf16_rn_host(0.12f * std::cos(0.023f * i));
      }
      int32_t h_in[B] = {1, 3}, h_out[B] = {2, 4}, h_cu[B + 1] = {0, T0, T_TOT};
      DevBuf dx, dw, dpool, din, douts, dcu, dbat, dr0, dr1, dst0, dst1;
      dx.upload(hx.data(), hx.size() * 2);
      dw.upload(hw.data(), hw.size() * 2);
      dpool.upload(hpool.data(), hpool.size() * 2);
      din.upload(h_in, sizeof(h_in));
      douts.upload(h_out, sizeof(h_out));
      dcu.upload(h_cu, sizeof(h_cu));
      dbat.alloc(T_TOT * C * 2);
      dr0.alloc(T0 * C * 2);
      dr1.alloc(T1 * C * 2);
      dst0.upload(hpool.data() + 1 * slot_e, alloc_slot_e * 2);
      dst1.upload(hpool.data() + 3 * slot_e, alloc_slot_e * 2);
      if (loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dx.ptr, dw.ptr, dpool.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(douts.ptr), static_cast<const int32_t*>(dcu.ptr), B, C, K, DIL, 1, dbat.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst0.ptr, T0, C, K, DIL, 1, dr0.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, static_cast<const uint8_t*>(dx.ptr) + T0 * C * 2, dw.ptr, dst1.ptr, T1, C, K, DIL, 1, dr1.ptr) != 0) {
        std::fprintf(stderr, "FAIL [20d] conv1d batched K=%d dil=%d exec\n", K, DIL);
        return 1;
      }
      /* Verify invalid lower/upper parameter guards cleanly return -1 (checked once on first iteration). */
      if (K == 4 && DIL == 3) {
        if (loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst0.ptr, T0, C, 0, 1, 1, dr0.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst0.ptr, T0, C, 4, 0, 1, dr0.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst0.ptr, T0, C, 9, 1, 1, dr0.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dx.ptr, dw.ptr, dst0.ptr, T0, C, 5, 5, 1, dr0.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dx.ptr, dw.ptr, dpool.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(douts.ptr), static_cast<const int32_t*>(dcu.ptr), B, C, 0, 1, 1, dbat.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dx.ptr, dw.ptr, dpool.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(douts.ptr), static_cast<const int32_t*>(dcu.ptr), B, C, 4, 0, 1, dbat.ptr) != -1 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dx.ptr, dw.ptr, dpool.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(douts.ptr), static_cast<const int32_t*>(dcu.ptr), B, C, 9, 1, 1, dbat.ptr) != -1) {
          std::fprintf(stderr, "FAIL [20d] conv1d invalid K/dil guard did not return -1!\n");
          ++g_fail;
        }
      }
      std::vector<uint16_t> hob(T_TOT * C), hor0(T0 * C), hor1(T1 * C);
      std::vector<uint16_t> hpool_a(hpool.size()), hst0_a(alloc_slot_e), hst1_a(alloc_slot_e);
      if (loom_cuda_memcpy_d2h(stream, hob.data(), dbat.ptr, hob.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hor0.data(), dr0.ptr, hor0.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hor1.data(), dr1.ptr, hor1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hpool_a.data(), dpool.ptr, hpool_a.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hst0_a.data(), dst0.ptr, hst0_a.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hst1_a.data(), dst1.ptr, hst1_a.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      for (size_t i = 0; i < hor0.size(); ++i) {
        if (hob[i] != hor0[i]) {
          std::fprintf(stderr, "FAIL [20d conv K=%d d=%d s0] i=%zu\n", K, DIL, i);
          ++g_fail; break;
        }
      }
      for (size_t i = 0; i < hor1.size(); ++i) {
        if (hob[hor0.size() + i] != hor1[i]) {
          std::fprintf(stderr, "FAIL [20d conv K=%d d=%d s1] i=%zu\n", K, DIL, i);
          ++g_fail; break;
        }
      }
      for (size_t i = 0; i < slot_e; ++i) {
        if (hpool_a[2 * slot_e + i] != hst0_a[i] || hpool_a[4 * slot_e + i] != hst1_a[i]) {
          std::fprintf(stderr, "FAIL [20d conv K=%d d=%d state] i=%zu\n", K, DIL, i);
          ++g_fail; break;
        }
      }
    }

    /* 20e. Partial NeoX RoPE (rope_neox_partial_bf16_kernel with zero-spill FP64 Cody-Waite at large pos!). */
    {
      constexpr int T = 3, H = 4, D = 128, ROT = 64;
      constexpr float THETA = 10000000.0f;
      int32_t hpos[T] = {0, 17, 131072};
      std::vector<uint16_t> hx(T * H * D), ho(T * H * D);
      for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.5f * std::sin(0.037f * i + 0.1f));
      DevBuf dx, dpos;
      dx.upload(hx.data(), hx.size() * 2);
      dpos.upload(hpos, sizeof(hpos));
      if (loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dx.ptr, static_cast<const int32_t*>(dpos.ptr), T, H, D, ROT, THETA) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho.data(), dx.ptr, ho.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [20e] rope_neox_partial exec\n");
        return 1;
      }
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          for (int i = 0; i < ROT / 2; ++i) {
            double freq = static_cast<double>(hpos[t]) /
                          std::pow(static_cast<double>(THETA), static_cast<double>(2 * i) / static_cast<double>(ROT));
            float s = static_cast<float>(std::sin(freq));
            float c = static_cast<float>(std::cos(freq));
            const size_t base = (static_cast<size_t>(t) * H + h) * D;
            float x0 = bf16_to_f32_host(hx[base + i]);
            float x1 = bf16_to_f32_host(hx[base + i + ROT / 2]);
            check_close("rope_neox_0", bf16_to_f32_host(ho[base + i]), x0 * c - x1 * s, 2e-2f);
            check_close("rope_neox_1", bf16_to_f32_host(ho[base + i + ROT / 2]), x1 * c + x0 * s, 2e-2f);
          }
          for (int d = ROT; d < D; ++d) {
            const size_t idx = (static_cast<size_t>(t) * H + h) * D + d;
            if (ho[idx] != hx[idx]) {
              std::fprintf(stderr, "FAIL [20e rope_neox unrotated modified] d=%d\n", d);
              ++g_fail; break;
            }
          }
        }
      }
    }

    /* 20f. Non-multiple-of-32 D (blockDim.x > D -> active partial warp) on all 3 QSA compress kernels
     *      (regression test for Bug #3 divergent early-return before warp_reduce_sum/__syncthreads). */
    {
      constexpr int R = 4, DI = 100, ROT = 32, NG_C = 4, NTOK = NG_C * R;
      constexpr int PAGE_SZ = 8, MAX_PAGES = 4, GPP = PAGE_SZ / R;
      constexpr float THETA = 10000000.0f, EPS = 1e-6f;
      std::vector<uint16_t> hraw(NTOK * DI), hkw(DI);
      for (size_t i = 0; i < hraw.size(); ++i) hraw[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.053f * i + 0.2f));
      for (int d = 0; d < DI; ++d) hkw[d] = f32_to_bf16_rn_host(0.15f * std::cos(0.11f * d));

      /* Compute exact CPU reference for groups 0..NG_C-1. */
      std::vector<float> href(NG_C * DI, 0.0f);
      for (int g = 0; g < NG_C; ++g) {
        std::vector<float> v(DI, 0.0f);
        double sq = 0.0;
        for (int d = 0; d < DI; ++d) {
          float s = 0.0f;
          for (int r = 0; r < R; ++r) s += bf16_to_f32_host(hraw[(g * R + r) * DI + d]);
          v[d] = bf16_to_f32_host(f32_to_bf16_rn_host(s / static_cast<float>(R)));
          sq += static_cast<double>(v[d]) * static_cast<double>(v[d]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq) / static_cast<float>(DI) + EPS);
        for (int d = 0; d < DI; ++d) {
          v[d] = bf16_to_f32_host(f32_to_bf16_rn_host(v[d] * inv * (1.0f + bf16_to_f32_host(hkw[d]))));
        }
        std::vector<float> out = v;
        for (int i = 0; i < ROT / 2; ++i) {
          const double freq = static_cast<double>(g * R) /
                              std::pow(static_cast<double>(THETA), static_cast<double>(2 * i) / static_cast<double>(ROT));
          const float s = static_cast<float>(std::sin(freq));
          const float c = static_cast<float>(std::cos(freq));
          out[i] = v[i] * c - v[i + ROT / 2] * s;
          out[i + ROT / 2] = v[i + ROT / 2] * c + v[i] * s;
        }
        for (int d = 0; d < DI; ++d) href[g * DI + d] = out[d];
      }

      DevBuf draw, dkw, dgrp1, dgrp2, dpos;
      draw.upload(hraw.data(), hraw.size() * 2);
      dkw.upload(hkw.data(), hkw.size() * 2);
      dgrp1.alloc(NG_C * DI * 2);
      dgrp2.alloc(NG_C * DI * 2);
      std::vector<int32_t> hpos(NTOK);
      for (int i = 0; i < NTOK; ++i) hpos[i] = i;
      dpos.upload(hpos.data(), hpos.size() * sizeof(int32_t));

      /* 1) Linear qsa_compress_groups_bf16 (D=100, threads=128) */
      if (loom_dev_get_ext_qwen4()->qsa_compress_groups_bf16(stream, draw.ptr, dkw.ptr, 0, NG_C, R, DI, ROT, THETA, 0, EPS, dgrp1.ptr) != 0 ||
          /* 2) Tail qsa_compress_tail_groups_bf16 (D=100, threads=128) */
          loom_dev_get_ext_qwen4()->qsa_compress_tail_groups_bf16(stream, draw.ptr, dkw.ptr, static_cast<const int32_t*>(dpos.ptr), NTOK, R, DI, ROT, THETA, 0, EPS, dgrp2.ptr) != 0) {
        std::fprintf(stderr, "FAIL [20f] qsa_compress linear/tail D=100 exec\n");
        return 1;
      }

      /* 3) Paged qsa_compress_groups_paged_bf16 (D=100, threads=128, non-contiguous physical pages 2 & 1!) */
      std::vector<uint16_t> hraw_pool(4 * PAGE_SZ * DI, 0);
      std::memcpy(hraw_pool.data() + 2 * PAGE_SZ * DI, hraw.data() + 0 * PAGE_SZ * DI, PAGE_SZ * DI * 2);
      std::memcpy(hraw_pool.data() + 1 * PAGE_SZ * DI, hraw.data() + 1 * PAGE_SZ * DI, PAGE_SZ * DI * 2);
      int32_t hpt[2 * MAX_PAGES] = {0, 0, 0, 0, 2, 1, 0, 0}; /* req 1 -> phys pages [2, 1] */
      int32_t hreq[1] = {1};
      DevBuf draw_p, dgrp_p, dpt, dreq;
      draw_p.upload(hraw_pool.data(), hraw_pool.size() * 2);
      dgrp_p.alloc(4 * GPP * DI * 2);
      dpt.upload(hpt, sizeof(hpt));
      dreq.upload(hreq, sizeof(hreq));
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_compress_groups_paged_bf16, stream, LoomQsaCompressPagedDesc{.idx_k_raw_pool = draw_p.ptr, .k_norm_w_bf16 = dkw.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(dreq.ptr), .token_to_seq = nullptr, .positions_dev = nullptr, .g0 = 0, .num_groups_or_tokens = NG_C, .max_pages_per_seq = MAX_PAGES, .page_size = PAGE_SZ, .compress_ratio = R, .head_dim = DI, .rotary_dim = ROT, .rope_theta = THETA, .rope_pos_offset = 0, .eps = EPS, .idx_k_grp_pool = dgrp_p.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [20f] qsa_compress paged D=100 exec\n");
        return 1;
      }

      std::vector<uint16_t> ho1(NG_C * DI), ho2(NG_C * DI), hop(4 * GPP * DI);
      if (loom_cuda_memcpy_d2h(stream, ho1.data(), dgrp1.ptr, ho1.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ho2.data(), dgrp2.ptr, ho2.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, hop.data(), dgrp_p.ptr, hop.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      for (int g = 0; g < NG_C; ++g) {
        const int phys_p = (g < GPP) ? 2 : 1;
        const int g_in_p = g % GPP;
        const int pslot = phys_p * GPP + g_in_p;
        for (int d = 0; d < DI; ++d) {
          check_close("qsa_cmp_d100_lin", bf16_to_f32_host(ho1[g * DI + d]), href[g * DI + d], 2e-2f);
          check_close("qsa_cmp_d100_tail", bf16_to_f32_host(ho2[g * DI + d]), href[g * DI + d], 2e-2f);
          check_close("qsa_cmp_d100_paged", bf16_to_f32_host(hop[pslot * DI + d]), href[g * DI + d], 2e-2f);
        }
      }
    }

    /* 20g. Global scratch release & clean re-allocation round-trip (Bug #5). */
    {
      if (loom_cuda_stream_sync(stream) != 0 || loom_cuda_release_scratch() != 0) {
        std::fprintf(stderr, "FAIL [20g] loom_cuda_release_scratch failed\n");
        ++g_fail;
      }
      /* Re-run topk_f32 after scratch release to prove safe lazy re-allocation! */
      constexpr int R = 2, C = 128, K = 8;
      std::vector<float> hl(R * C);
      for (int i = 0; i < R * C; ++i) hl[i] = static_cast<float>((i * 19) % 97) * 0.1f;
      DevBuf dl, dids, dvals;
      dl.upload(hl.data(), hl.size() * sizeof(float));
      dids.alloc(R * K * sizeof(int32_t));
      dvals.alloc(R * K * sizeof(float));
      std::vector<int32_t> hids(R * K, -1);
      if (loom_dev_topk_f32(stream, static_cast<const float*>(dl.ptr), R, C, K,
                            static_cast<int32_t*>(dids.ptr), static_cast<float*>(dvals.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hids.data(), dids.ptr, hids.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_stream_sync(stream) != 0 || hids[0] < 0) {
        std::fprintf(stderr, "FAIL [20g] post-release topk_f32 re-alloc failed\n");
        ++g_fail;
      }
      int32_t cur_dev = -1;
      if (loom_cuda_get_device(&cur_dev) != 0 || cur_dev < 0 || loom_cuda_set_device(cur_dev) != 0) {
        std::fprintf(stderr, "FAIL [20g] loom_cuda_get/set_device failed\n");
        ++g_fail;
      }
      if (loom_cuda_set_device(9999) == 0) {
        std::fprintf(stderr, "FAIL [20g] loom_cuda_set_device(9999) should fail\n");
        ++g_fail;
      }
      if (loom_cuda_release_scratch() != 0) {
        std::fprintf(stderr, "FAIL [20g] final loom_cuda_release_scratch failed\n");
        ++g_fail;
      }
    }

    /* 20h. Fast Iter #4 SM120 Fused QSA QKV Prep, DFlash2 QKVG Ring Prep, & SwiGLU-MXFP8 0-ULP parity! */
    if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
      constexpr float EPS = 1e-6f;
      constexpr float THETA = 10000000.0f;

      /* (a) loom_dev_qsa_qkv_prep_bf16 vs 6 unfused kernels for T=1 and T=8 (0-ULP bit-exact!). */
      for (int T : {1, 8}) {
        constexpr int Hq = 16, Hkv = 2, HD = 256, ROT = 64, IQ = 512, ID = 128;
        const int QDIM = Hq * HD, KVDIM = Hkv * HD, IQK = IQ + ID;
        const int FUSED = QDIM * 2 + KVDIM * 2 + IQK;
        const int CAP = 64;
        std::vector<uint16_t> hfused(static_cast<size_t>(T) * FUSED);
        for (size_t i = 0; i < hfused.size(); ++i) {
          hfused[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 29 % 211) - 105) * 0.017f);
        }
        std::vector<uint16_t> hqn(HD), hkn(HD);
        for (int i = 0; i < HD; ++i) {
          hqn[i] = f32_to_bf16_rn_host(static_cast<float>((i * 11) % 31 - 15) * 0.04f);
          hkn[i] = f32_to_bf16_rn_host(static_cast<float>((i * 13) % 29 - 14) * 0.04f);
        }
        std::vector<int32_t> hpos(T), hslot(T);
        for (int t = 0; t < T; ++t) {
          hpos[t] = 17 + t;
          hslot[t] = 5 + t * 3;
        }
        DevBuf df, dqn, dkn, dpos, dslot;
        df.upload(hfused.data(), hfused.size() * 2);
        dqn.upload(hqn.data(), hqn.size() * 2);
        dkn.upload(hkn.data(), hkn.size() * 2);
        dpos.upload(hpos.data(), hpos.size() * sizeof(int32_t));
        dslot.upload(hslot.data(), hslot.size() * sizeof(int32_t));

        DevBuf dq1, dg1, dk1, dv1, di1, dr1;
        DevBuf dq2, dg2, dk2, dv2, di2, dr2;
        dq1.alloc(static_cast<size_t>(T) * QDIM * 2); dg1.alloc(static_cast<size_t>(T) * QDIM * 2);
        dk1.alloc(static_cast<size_t>(T) * KVDIM * 2); dv1.alloc(static_cast<size_t>(T) * KVDIM * 2);
        di1.alloc(static_cast<size_t>(T) * IQK * 2); dr1.alloc(static_cast<size_t>(CAP) * ID * 2);
        dq2.alloc(static_cast<size_t>(T) * QDIM * 2); dg2.alloc(static_cast<size_t>(T) * QDIM * 2);
        dk2.alloc(static_cast<size_t>(T) * KVDIM * 2); dv2.alloc(static_cast<size_t>(T) * KVDIM * 2);
        di2.alloc(static_cast<size_t>(T) * IQK * 2); dr2.alloc(static_cast<size_t>(CAP) * ID * 2);
        loom_cuda_memset(stream, dr1.ptr, 0, static_cast<size_t>(CAP) * ID * 2);
        loom_cuda_memset(stream, dr2.ptr, 0, static_cast<size_t>(CAP) * ID * 2);

        if (loom_dev_get_ext_qwen4()->split_qsa_in_bf16(stream, df.ptr, T, Hq, Hkv, HD, IQK, dq1.ptr, dg1.ptr, dk1.ptr, dv1.ptr, di1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dq1.ptr, dqn.ptr, T * Hq, HD, 1, EPS, dq1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dk1.ptr, dkn.ptr, T * Hkv, HD, 1, EPS, dk1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dq1.ptr, static_cast<const int32_t*>(dpos.ptr), T, Hq, HD, ROT, THETA) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dk1.ptr, static_cast<const int32_t*>(dpos.ptr), T, Hkv, HD, ROT, THETA) != 0 ||
            loom_dev_scatter_rows_bf16(stream, di1.ptr, IQK, IQ, dr1.ptr, ID, static_cast<const int32_t*>(dslot.ptr), T, ID) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_qkv_prep_bf16, stream, LoomQkvPrepDesc{.fused_bf16 = df.ptr, .q_norm_w_bf16 = dqn.ptr, .k_norm_w_bf16 = dkn.ptr, .pos_dev = static_cast<const int32_t*>(dpos.ptr), .slot_map_opt = static_cast<const int32_t*>(dslot.ptr), .num_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .rotary_dim = ROT, .idx_q_dim = IQ, .idx_d = ID, .rope_theta = THETA, .eps = EPS, .q_out_bf16 = dq2.ptr, .gate_out_bf16 = dg2.ptr, .k_out_bf16 = dk2.ptr, .v_out_bf16 = dv2.ptr, .idx_qk_out_opt = di2.ptr, .idx_k_raw_dst_opt = dr2.ptr}) != 0) {
          std::fprintf(stderr, "FAIL [20h-a] qsa_qkv_prep T=%d exec\n", T);
          return 1;
        }
        auto cmp_u16 = [&](const char* tag, const DevBuf& a, const DevBuf& b, size_t n) {
          std::vector<uint16_t> ha(n), hb(n);
          loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2);
          loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2);
          loom_cuda_stream_sync(stream);
          for (size_t i = 0; i < n; ++i) {
            if (ha[i] != hb[i]) {
              std::fprintf(stderr, "FAIL [20h] %s idx=%zu ref=0x%04x got=0x%04x\n", tag, i, ha[i], hb[i]);
              ++g_fail;
              break;
            }
          }
        };
        cmp_u16("qsa_prep_q", dq1, dq2, static_cast<size_t>(T) * QDIM);
        cmp_u16("qsa_prep_g", dg1, dg2, static_cast<size_t>(T) * QDIM);
        cmp_u16("qsa_prep_k", dk1, dk2, static_cast<size_t>(T) * KVDIM);
        cmp_u16("qsa_prep_v", dv1, dv2, static_cast<size_t>(T) * KVDIM);
        cmp_u16("qsa_prep_idx", di1, di2, static_cast<size_t>(T) * IQK);
        cmp_u16("qsa_prep_raw", dr1, dr2, static_cast<size_t>(CAP) * ID);
      }

      /* (b) loom_dev_dflash_qkvg_prep_ring_bf16 (ring wrap + linear) 0-ULP parity! */
      for (int ring_cap : {0, 16}) {
        constexpr int B = 8, Hq = 16, Hkv = 2, HD = 256, ROT = 64;
        const int QDIM = Hq * HD, KVDIM = Hkv * HD, KV_CAP = 32;
        const int FUSED = QDIM * 2 + KVDIM * 2;
        std::vector<uint16_t> hqkvg(static_cast<size_t>(B) * FUSED), hqn(HD), hkn(HD);
        for (size_t i = 0; i < hqkvg.size(); ++i) {
          hqkvg[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 31 % 199) - 99) * 0.015f);
        }
        for (int i = 0; i < HD; ++i) {
          hqn[i] = f32_to_bf16_rn_host(static_cast<float>((i * 7) % 23 - 11) * 0.05f);
          hkn[i] = f32_to_bf16_rn_host(static_cast<float>((i * 9) % 25 - 12) * 0.05f);
        }
        std::vector<int32_t> hpos(B), hring(B);
        for (int b = 0; b < B; ++b) {
          hpos[b] = 12 + b;
          hring[b] = (ring_cap > 0) ? (hpos[b] % ring_cap) : hpos[b];
        }
        DevBuf df, dqn, dkn, dpos, dring;
        df.upload(hqkvg.data(), hqkvg.size() * 2);
        dqn.upload(hqn.data(), hqn.size() * 2);
        dkn.upload(hkn.data(), hkn.size() * 2);
        dpos.upload(hpos.data(), hpos.size() * sizeof(int32_t));
        dring.upload(hring.data(), hring.size() * sizeof(int32_t));

        DevBuf dq1, dg1, dk1, dv1, dkc1, dvc1, dq2, dg2, dkc2, dvc2;
        dq1.alloc(static_cast<size_t>(B) * QDIM * 2); dg1.alloc(static_cast<size_t>(B) * QDIM * 2);
        dk1.alloc(static_cast<size_t>(B) * KVDIM * 2); dv1.alloc(static_cast<size_t>(B) * KVDIM * 2);
        dkc1.alloc(static_cast<size_t>(KV_CAP) * KVDIM * 2); dvc1.alloc(static_cast<size_t>(KV_CAP) * KVDIM * 2);
        dq2.alloc(static_cast<size_t>(B) * QDIM * 2); dg2.alloc(static_cast<size_t>(B) * QDIM * 2);
        dkc2.alloc(static_cast<size_t>(KV_CAP) * KVDIM * 2); dvc2.alloc(static_cast<size_t>(KV_CAP) * KVDIM * 2);
        loom_cuda_memset(stream, dkc1.ptr, 0, static_cast<size_t>(KV_CAP) * KVDIM * 2);
        loom_cuda_memset(stream, dvc1.ptr, 0, static_cast<size_t>(KV_CAP) * KVDIM * 2);
        loom_cuda_memset(stream, dkc2.ptr, 0, static_cast<size_t>(KV_CAP) * KVDIM * 2);
        loom_cuda_memset(stream, dvc2.ptr, 0, static_cast<size_t>(KV_CAP) * KVDIM * 2);

        if (loom_cuda_copy_strided_bf16(stream, df.ptr, FUSED, 0, dq1.ptr, QDIM, 0, B, QDIM) != 0 ||
            loom_cuda_copy_strided_bf16(stream, df.ptr, FUSED, QDIM, dk1.ptr, KVDIM, 0, B, KVDIM) != 0 ||
            loom_cuda_copy_strided_bf16(stream, df.ptr, FUSED, QDIM + KVDIM, dv1.ptr, KVDIM, 0, B, KVDIM) != 0 ||
            loom_cuda_copy_strided_bf16(stream, df.ptr, FUSED, QDIM + KVDIM * 2, dg1.ptr, QDIM, 0, B, QDIM) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dq1.ptr, dqn.ptr, B * Hq, HD, 1, EPS, dq1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dk1.ptr, dkn.ptr, B * Hkv, HD, 1, EPS, dk1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dq1.ptr, static_cast<const int32_t*>(dpos.ptr), B, Hq, HD, ROT, THETA) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dk1.ptr, static_cast<const int32_t*>(dpos.ptr), B, Hkv, HD, ROT, THETA) != 0 ||
            loom_dev_scatter_rows_bf16(stream, dk1.ptr, KVDIM, 0, dkc1.ptr, KVDIM, static_cast<const int32_t*>(dring.ptr), B, KVDIM) != 0 ||
            loom_dev_scatter_rows_bf16(stream, dv1.ptr, KVDIM, 0, dvc1.ptr, KVDIM, static_cast<const int32_t*>(dring.ptr), B, KVDIM) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->dflash_qkvg_prep_ring_bf16, stream, LoomQkvPrepDesc{.fused_bf16 = df.ptr, .q_norm_w_bf16 = dqn.ptr, .k_norm_w_bf16 = dkn.ptr, .pos_dev = static_cast<const int32_t*>(dpos.ptr), .num_tokens = B, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .rotary_dim = ROT, .ring_cap = ring_cap, .rope_theta = THETA, .eps = EPS, .q_out_bf16 = dq2.ptr, .gate_out_bf16 = dg2.ptr, .k_out_bf16 = dkc2.ptr, .v_out_bf16 = dvc2.ptr}) != 0) {
          std::fprintf(stderr, "FAIL [20h-b] dflash_qkvg_prep ring=%d exec\n", ring_cap);
          return 1;
        }
        auto cmp_u16 = [&](const char* tag, const DevBuf& a, const DevBuf& b, size_t n) {
          std::vector<uint16_t> ha(n), hb(n);
          loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2);
          loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2);
          loom_cuda_stream_sync(stream);
          for (size_t i = 0; i < n; ++i) {
            if (ha[i] != hb[i]) {
              std::fprintf(stderr, "FAIL [20h] %s idx=%zu ref=0x%04x got=0x%04x\n", tag, i, ha[i], hb[i]);
              ++g_fail;
              break;
            }
          }
        };
        cmp_u16("dflash_q", dq1, dq2, static_cast<size_t>(B) * QDIM);
        cmp_u16("dflash_g", dg1, dg2, static_cast<size_t>(B) * QDIM);
        cmp_u16("dflash_kc", dkc1, dkc2, static_cast<size_t>(KV_CAP) * KVDIM);
        cmp_u16("dflash_vc", dvc1, dvc2, static_cast<size_t>(KV_CAP) * KVDIM);
      }

      /* (c) loom_dev_swiglu_split_mxfp8 vs unfused copy_strided + swiglu + quantize_mxfp8 (0-ULP bit-exact!). */
      {
        constexpr int B = 8, I = 1024;
        std::vector<uint16_t> hgu(static_cast<size_t>(B) * 2 * I);
        for (size_t i = 0; i < hgu.size(); ++i) {
          hgu[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 37 % 181) - 90) * 0.025f);
        }
        DevBuf dgu, dg, du, dmid, dfp1, dsc1, dfp2, dsc2;
        dgu.upload(hgu.data(), hgu.size() * 2);
        dg.alloc(static_cast<size_t>(B) * I * 2);
        du.alloc(static_cast<size_t>(B) * I * 2);
        dmid.alloc(static_cast<size_t>(B) * I * 2);
        dfp1.alloc(static_cast<size_t>(B) * I); dsc1.alloc(static_cast<size_t>(B) * (I / 32));
        dfp2.alloc(static_cast<size_t>(B) * I); dsc2.alloc(static_cast<size_t>(B) * (I / 32));
        if (loom_cuda_copy_strided_bf16(stream, dgu.ptr, 2 * I, 0, dg.ptr, I, 0, B, I) != 0 ||
            loom_cuda_copy_strided_bf16(stream, dgu.ptr, 2 * I, I, du.ptr, I, 0, B, I) != 0 ||
            loom_cuda_swiglu_bf16(stream, dg.ptr, du.ptr, static_cast<int64_t>(B) * I, 0.0f, dmid.ptr) != 0 ||
            (loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8 ? loom_dev_get_ext_qwen4()->quantize_bf16_to_mxfp8(stream, dmid.ptr, B, I, dfp1.ptr, dsc1.ptr) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->swiglu_split_mxfp8 ? loom_dev_get_ext_qwen4()->swiglu_split_mxfp8(stream, dgu.ptr, B, I, dfp2.ptr, dsc2.ptr) : -1) != 0) {
          std::fprintf(stderr, "FAIL [20h-c] swiglu_split_mxfp8 exec\n");
          return 1;
        }
        std::vector<uint8_t> hf1(B * I), hf2(B * I), hs1(B * (I / 32)), hs2(B * (I / 32));
        loom_cuda_memcpy_d2h(stream, hf1.data(), dfp1.ptr, hf1.size());
        loom_cuda_memcpy_d2h(stream, hf2.data(), dfp2.ptr, hf2.size());
        loom_cuda_memcpy_d2h(stream, hs1.data(), dsc1.ptr, hs1.size());
        loom_cuda_memcpy_d2h(stream, hs2.data(), dsc2.ptr, hs2.size());
        loom_cuda_stream_sync(stream);
        if (hf1 != hf2 || hs1 != hs2) {
          std::fprintf(stderr, "FAIL [20h-c] swiglu_split_mxfp8 0-ULP mismatch\n");
          ++g_fail;
        }
      }

      /* (d) loom_dev_split_gdn_conv1d_k4_bf16 vs unfused split_gdn_in + causal_conv1d (0-ULP bit-exact!). */
      {
        constexpr int T = 8, CD = 8192, VD = 4096, Hv = 32, K = 4;
        const int FUSED = CD + VD + 2 * Hv;
        std::vector<uint16_t> hfused(static_cast<size_t>(T) * FUSED), hw(static_cast<size_t>(CD) * K),
            hst(static_cast<size_t>(CD) * (K - 1));
        for (size_t i = 0; i < hfused.size(); ++i)
          hfused[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 19 % 173) - 86) * 0.02f);
        for (size_t i = 0; i < hw.size(); ++i)
          hw[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 13 % 97) - 48) * 0.03f);
        for (size_t i = 0; i < hst.size(); ++i)
          hst[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 7 % 89) - 44) * 0.02f);

        DevBuf df, dw, dst1, dst2, dqkv1, dqkv2, dconv1, dconv2, dz1, dz2, db1, db2, da1, da2;
        df.upload(hfused.data(), hfused.size() * 2);
        dw.upload(hw.data(), hw.size() * 2);
        dst1.upload(hst.data(), hst.size() * 2);
        dst2.upload(hst.data(), hst.size() * 2);
        dqkv1.alloc(static_cast<size_t>(T) * CD * 2); dqkv2.alloc(static_cast<size_t>(T) * CD * 2);
        dconv1.alloc(static_cast<size_t>(T) * CD * 2); dconv2.alloc(static_cast<size_t>(T) * CD * 2);
        dz1.alloc(static_cast<size_t>(T) * VD * 2); dz2.alloc(static_cast<size_t>(T) * VD * 2);
        db1.alloc(static_cast<size_t>(T) * Hv * 2); db2.alloc(static_cast<size_t>(T) * Hv * 2);
        da1.alloc(static_cast<size_t>(T) * Hv * 2); da2.alloc(static_cast<size_t>(T) * Hv * 2);

        if (loom_dev_get_ext_qwen4()->split_gdn_in_bf16(stream, df.ptr, T, CD, VD, Hv, dqkv1.ptr, dz1.ptr, db1.ptr, da1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_bf16(stream, dqkv1.ptr, dw.ptr, dst1.ptr, T, CD, K, 1, 1, dconv1.ptr) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->split_gdn_conv1d_k4_bf16, stream, LoomSplitGdnConvDesc{.fused_bf16 = df.ptr, .conv_weight_bf16 = dw.ptr, .conv_state_bf16 = dst2.ptr, .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = Hv, .apply_silu = 1, .qkv_save_opt = dqkv2.ptr, .qkv_conv_out_bf16 = dconv2.ptr, .z_out_bf16 = dz2.ptr, .b_out_bf16 = db2.ptr, .a_out_bf16 = da2.ptr}) != 0) {
          std::fprintf(stderr, "FAIL [20h-d] split_gdn_conv1d_k4 exec\n");
          return 1;
        }
        auto cmp = [&](const char* tag, const DevBuf& a, const DevBuf& b, size_t n) {
          std::vector<uint16_t> ha(n), hb(n);
          loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2);
          loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2);
          loom_cuda_stream_sync(stream);
          if (ha != hb) {
            std::fprintf(stderr, "FAIL [20h-d] %s 0-ULP mismatch\n", tag);
            ++g_fail;
          }
        };
        cmp("gdn_qkv_save", dqkv1, dqkv2, static_cast<size_t>(T) * CD);
        cmp("gdn_conv_out", dconv1, dconv2, static_cast<size_t>(T) * CD);
        cmp("gdn_conv_st", dst1, dst2, static_cast<size_t>(CD) * (K - 1));
        cmp("gdn_z", dz1, dz2, static_cast<size_t>(T) * VD);
        cmp("gdn_b", db1, db2, static_cast<size_t>(T) * Hv);
        cmp("gdn_a", da1, da2, static_cast<size_t>(T) * Hv);

        /* (e) loom_dev_split_gdn_conv1d_k4_pooled_bf16 ping-pong (slot 1 -> slot 2) 0-ULP vs batched unfused! */
        constexpr int SLOTS = 3;
        std::vector<uint16_t> hpool(static_cast<size_t>(SLOTS) * CD * (K - 1), 0);
        std::memcpy(hpool.data() + static_cast<size_t>(CD) * (K - 1), hst.data(), hst.size() * 2);
        const int32_t h_in[1] = {1}, h_out[1] = {2}, h_cu[2] = {0, T};
        DevBuf dpool1, dpool2, din, dout, dcu;
        dpool1.upload(hpool.data(), hpool.size() * 2);
        dpool2.upload(hpool.data(), hpool.size() * 2);
        din.upload(h_in, sizeof(h_in));
        dout.upload(h_out, sizeof(h_out));
        dcu.upload(h_cu, sizeof(h_cu));
        if (loom_dev_get_ext_qwen4()->split_gdn_in_bf16(stream, df.ptr, T, CD, VD, Hv, dqkv1.ptr, dz1.ptr, db1.ptr, da1.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, dqkv1.ptr, dw.ptr, dpool1.ptr, static_cast<const int32_t*>(din.ptr), static_cast<const int32_t*>(dout.ptr), static_cast<const int32_t*>(dcu.ptr), 1, CD, K, 1, 1, dconv1.ptr) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->split_gdn_conv1d_k4_pooled_bf16, stream, LoomSplitGdnConvDesc{.fused_bf16 = df.ptr, .conv_weight_bf16 = dw.ptr, .conv_state_bf16 = dpool2.ptr, .state_in_slots = static_cast<const int32_t*>(din.ptr), .state_out_slots = static_cast<const int32_t*>(dout.ptr), .cu_tokens = static_cast<const int32_t*>(dcu.ptr), .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = Hv, .apply_silu = 1, .qkv_save_opt = dqkv2.ptr, .qkv_conv_out_bf16 = dconv2.ptr, .z_out_bf16 = dz2.ptr, .b_out_bf16 = db2.ptr, .a_out_bf16 = da2.ptr}) != 0) {
          std::fprintf(stderr, "FAIL [20h-e] split_gdn_conv1d_k4_pooled exec\n");
          return 1;
        }
        cmp("pooled_qkv_save", dqkv1, dqkv2, static_cast<size_t>(T) * CD);
        cmp("pooled_conv_out", dconv1, dconv2, static_cast<size_t>(T) * CD);
        cmp("pooled_conv_pool", dpool1, dpool2, hpool.size());
        cmp("pooled_z", dz1, dz2, static_cast<size_t>(T) * VD);
        cmp("pooled_b", db1, db2, static_cast<size_t>(T) * Hv);
        cmp("pooled_a", da1, da2, static_cast<size_t>(T) * Hv);
      }

      /* (f) SM120 loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16 vs splitk16 single-launch (0-ULP bit-exact!). */
      if (loom_cuda_has_sm120_mxfp8() != 0) {
        constexpr int HC = 4, D = 2048, LR = 256, DS = 260;
        for (int T : {1, 8, 13}) {
          std::vector<uint16_t> hhn(static_cast<size_t>(T) * HC * D);
          std::vector<float> hpart(static_cast<size_t>(16) * T * DS), hsc(DS);
          std::vector<uint8_t> hup(static_cast<size_t>(HC) * D * LR);
          std::vector<uint16_t> hupsf(static_cast<size_t>(HC) * D * (LR / 32));
          for (size_t i = 0; i < hhn.size(); ++i)
            hhn[i] = f32_to_bf16_rn_host(static_cast<float>(static_cast<int>(i * 17 % 193) - 96) * 0.02f);
          for (size_t i = 0; i < hpart.size(); ++i)
            hpart[i] = static_cast<float>(static_cast<int>(i * 23 % 131) - 65) * 0.015f;
          for (int i = 0; i < DS; ++i) hsc[i] = 0.05f + 0.001f * static_cast<float>(i % 19);
          for (size_t i = 0; i < hup.size(); ++i) hup[i] = static_cast<uint8_t>((i * 29 + 7) & 0x77u);
          for (size_t i = 0; i < hupsf.size(); ++i) hupsf[i] = 0x3C00u; /* 1.0f in FP16 */

          DevBuf dhn, dpart, dsc, dup, dupsf, dtmp, do1, do2, dinj1, dinj2;
          dhn.upload(hhn.data(), hhn.size() * 2);
          dpart.upload(hpart.data(), hpart.size() * sizeof(float));
          dsc.upload(hsc.data(), hsc.size() * sizeof(float));
          dup.upload(hup.data(), hup.size());
          dupsf.upload(hupsf.data(), hupsf.size() * 2);
          dtmp.alloc(static_cast<size_t>(T) * 512ULL);
          do1.alloc(static_cast<size_t>(T) * D * 2);
          do2.alloc(static_cast<size_t>(T) * D * 2);
          dinj1.alloc(static_cast<size_t>(T) * HC * 2);
          dinj2.alloc(static_cast<size_t>(T) * HC * 2);

          if ((loom_dev_get_ext_qwen4()->hc_up_mix_fp8_splitk16_bf16 ? loom_dev_get_ext_qwen4()->hc_up_mix_fp8_splitk16_bf16(stream, dhn.ptr, static_cast<const float*>(dpart.ptr), static_cast<const float*>(dsc.ptr), DS, dup.ptr, dupsf.ptr, T, HC, D, LR, do1.ptr, dinj1.ptr) : -1) != 0 ||
              (loom_dev_get_ext_qwen4()->hc_up_mix_fp8_splitk16_prequant_bf16 ? loom_dev_get_ext_qwen4()->hc_up_mix_fp8_splitk16_prequant_bf16(stream, dhn.ptr, static_cast<const float*>(dpart.ptr), static_cast<const float*>(dsc.ptr), DS, dup.ptr, dupsf.ptr, T, HC, D, LR, dtmp.ptr, do2.ptr, dinj2.ptr) : -1) != 0) {
            std::fprintf(stderr, "FAIL [20h-f] hc_up_mix_fp8_splitk16_prequant T=%d exec\n", T);
            return 1;
          }
          std::vector<uint16_t> ho1(static_cast<size_t>(T) * D), ho2(static_cast<size_t>(T) * D);
          std::vector<uint16_t> hi1(static_cast<size_t>(T) * HC), hi2(static_cast<size_t>(T) * HC);
          loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2);
          loom_cuda_memcpy_d2h(stream, ho2.data(), do2.ptr, ho2.size() * 2);
          loom_cuda_memcpy_d2h(stream, hi1.data(), dinj1.ptr, hi1.size() * 2);
          loom_cuda_memcpy_d2h(stream, hi2.data(), dinj2.ptr, hi2.size() * 2);
          loom_cuda_stream_sync(stream);
          if (ho1 != ho2 || hi1 != hi2) {
            std::fprintf(stderr, "FAIL [20h-f] hc_up_mix_fp8_splitk16_prequant T=%d 0-ULP mismatch\n", T);
            ++g_fail;
          }
        }
      }

      /* (g) Fast Iter #16: Multi-CTA Tiled-8 Paged QSA Indexer + Split-K=16 GQA-8 Paged Attn (FP8 & BF16) +
       *     SM120 BF16 TC Split-K=16 DFlash2 Attention (SWA Ring + Full Attn). */
      {
        constexpr int PS = 16, R = 4, GPP = PS / R, MAX_P = 32, NUM_P = 40;
        constexpr int Hq = 16, Hkv = 2, HD = 256, IDX_H = 4, IDX_D = 128, BUDGET = 64, OUT_W = BUDGET + R - 1;
        constexpr int N0 = 320, N1 = 192; /* 80 groups & 48 groups */
        constexpr int MAX_G = MAX_P * GPP;

        std::vector<int32_t> hpt(2 * MAX_P, 0);
        for (int p = 0; p < N0 / PS; ++p) hpt[0 * MAX_P + p] = 2 + (p * 7) % 20;
        /* Ensure unique physical pages for seq0 & seq1 */
        for (int p = 0; p < N0 / PS; ++p) hpt[0 * MAX_P + p] = 20 - p; /* 20..1 */
        for (int p = 0; p < N1 / PS; ++p) hpt[1 * MAX_P + p] = 21 + p; /* 21..32 */

        std::vector<uint16_t> hgrp(static_cast<size_t>(NUM_P) * GPP * IDX_D, 0);
        for (size_t i = 0; i < hgrp.size(); ++i)
          hgrp[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.013f * i) - 0.12f * std::cos(0.007f * i));

        constexpr int BT = 8;
        std::vector<uint16_t> hqi(static_cast<size_t>(BT) * IDX_H * IDX_D);
        for (size_t i = 0; i < hqi.size(); ++i)
          hqi[i] = f32_to_bf16_rn_host(0.4f * std::cos(0.019f * i) + 0.15f * std::sin(0.009f * i));

        DevBuf dpt, dgrp, dqi, dkeys, dtk_smem, dtk_glob;
        dpt.upload(hpt.data(), hpt.size() * 4);
        dgrp.upload(hgrp.data(), hgrp.size() * 2);
        dqi.upload(hqi.data(), hqi.size() * 2);
        dkeys.alloc(static_cast<size_t>(BT) * MAX_G * 4);
        dtk_smem.alloc(static_cast<size_t>(BT) * OUT_W * 4);
        dtk_glob.alloc(static_cast<size_t>(BT) * OUT_W * 4);

        /* Case 1: Same-seq T=8 (DFlash2 verify) & Case 2: Mixed multi-seq + sink pos=-1 */
        for (int mode = 0; mode < 2; ++mode) {
          std::vector<int32_t> hrslots = {0, 1};
          std::vector<int32_t> ht2s(BT, 0), hpos(BT, 0);
          if (mode == 0) {
            for (int t = 0; t < BT; ++t) { ht2s[t] = 0; hpos[t] = 310 + t; }
          } else {
            ht2s = {0, 1, 0, 1, 0, 0, 1, 0};
            hpos = {315, 185, 50, -1, 319, 128, 191, 63};
          }
          DevBuf drs, dt2s, dpos;
          drs.upload(hrslots.data(), hrslots.size() * 4);
          dt2s.upload(ht2s.data(), ht2s.size() * 4);
          dpos.upload(hpos.data(), hpos.size() * 4);
          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = dqi.ptr, .k_grp_pool_bf16 = dgrp.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos.ptr), .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .max_groups_cap = 0, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = nullptr, .out_topk_indices = static_cast<int32_t*>(dtk_smem.ptr)}) != 0 ||
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = dqi.ptr, .k_grp_pool_bf16 = dgrp.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos.ptr), .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .max_groups_cap = MAX_G, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = static_cast<uint32_t*>(dkeys.ptr), .out_topk_indices = static_cast<int32_t*>(dtk_glob.ptr)}) != 0) {
            std::fprintf(stderr, "FAIL [20h-g] tiled8 paged indexer exec mode=%d\n", mode);
            return 1;
          }
          std::vector<int32_t> htk1(static_cast<size_t>(BT) * OUT_W), htk2(static_cast<size_t>(BT) * OUT_W);
          loom_cuda_memcpy_d2h(stream, htk1.data(), dtk_smem.ptr, htk1.size() * 4);
          loom_cuda_memcpy_d2h(stream, htk2.data(), dtk_glob.ptr, htk2.size() * 4);
          loom_cuda_stream_sync(stream);
          if (htk1 != htk2) {
            std::fprintf(stderr, "FAIL [20h-g] tiled8 paged indexer 0-ULP mismatch mode=%d\n", mode);
            ++g_fail;
          }
        }

        /* Split-K=16 GQA-8 Paged ShuttleKV Attention (FP8 & BF16): M=1 == M=8 0-ULP + ref parity! */
        std::vector<uint16_t> hq(static_cast<size_t>(BT) * Hq * HD);
        std::vector<uint16_t> hk_bf(static_cast<size_t>(NUM_P) * PS * Hkv * HD);
        std::vector<uint16_t> hv_bf(static_cast<size_t>(NUM_P) * PS * Hkv * HD);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.011f * i));
        for (size_t i = 0; i < hk_bf.size(); ++i) hk_bf[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.009f * i));
        for (size_t i = 0; i < hv_bf.size(); ++i) hv_bf[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.015f * i));
        std::vector<int32_t> hslots_all(NUM_P * PS);
        for (int i = 0; i < NUM_P * PS; ++i) hslots_all[i] = i;

        DevBuf dq, dkbf, dvbf, dkfp8, dksf, dvfp8, dvsf, dslots_all, dws;
        dq.upload(hq.data(), hq.size() * 2);
        dkbf.upload(hk_bf.data(), hk_bf.size() * 2);
        dvbf.upload(hv_bf.data(), hv_bf.size() * 2);
        dkfp8.alloc(hk_bf.size()); dvfp8.alloc(hv_bf.size());
        dksf.alloc(static_cast<size_t>(NUM_P) * PS * Hkv * (HD / 32) * 2);
        dvsf.alloc(static_cast<size_t>(NUM_P) * PS * Hkv * (HD / 32) * 2);
        dslots_all.upload(hslots_all.data(), hslots_all.size() * 4);
        dws.alloc(static_cast<size_t>(BT) * Hq * 16 * 258 * sizeof(float));
        if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, dkbf.ptr, dvbf.ptr, static_cast<const int32_t*>(dslots_all.ptr), NUM_P * PS, Hkv, HD, dkfp8.ptr, dksf.ptr, dvfp8.ptr, dvsf.ptr) != 0) {
          std::fprintf(stderr, "FAIL [20h-g] quantize_scatter_kv_fp8 exec\n");
          return 1;
        }
        std::vector<int32_t> hrslots = {0, 1}, ht2s = {0, 0, 0, 0, 0, 0, 0, 0};
        std::vector<int32_t> hpos8 = {310, 311, 312, 313, 314, 315, 316, -1};
        DevBuf drs, dt2s, dpos8, do_ref, do_sp8, do_sp1;
        drs.upload(hrslots.data(), hrslots.size() * 4);
        dt2s.upload(ht2s.data(), ht2s.size() * 4);
        dpos8.upload(hpos8.data(), hpos8.size() * 4);
        do_ref.alloc(static_cast<size_t>(BT) * Hq * HD * 2);
        do_sp8.alloc(static_cast<size_t>(BT) * Hq * HD * 2);
        do_sp1.alloc(static_cast<size_t>(Hq) * HD * 2);
        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        for (int fp8_kv : {0, 1}) {
          for (int has_l2 : {0, 1}) {
            LoomKvShuttleView sh{};
            const int32_t l1_pages = has_l2 ? 12 : NUM_P; /* Split pages [0..11] in L1 and [12..NUM_P-1] in L2! */
            const size_t l1_toks = static_cast<size_t>(l1_pages) * PS;
            const size_t kv_row_b = static_cast<size_t>(Hkv) * HD * (fp8_kv ? 1ULL : 2ULL);
            const size_t sf_row_b = static_cast<size_t>(Hkv) * (HD / 32) * 2ULL;
            sh.k_l1 = fp8_kv ? dkfp8.ptr : dkbf.ptr;
            sh.v_l1 = fp8_kv ? dvfp8.ptr : dvbf.ptr;
            sh.k_sf_l1 = fp8_kv ? dksf.ptr : nullptr;
            sh.v_sf_l1 = fp8_kv ? dvsf.ptr : nullptr;
            if (has_l2) {
              sh.k_l2 = static_cast<uint8_t*>(sh.k_l1) + l1_toks * kv_row_b;
              sh.v_l2 = static_cast<uint8_t*>(sh.v_l1) + l1_toks * kv_row_b;
              sh.k_sf_l2 = fp8_kv ? (static_cast<uint8_t*>(sh.k_sf_l1) + l1_toks * sf_row_b) : nullptr;
              sh.v_sf_l2 = fp8_kv ? (static_cast<uint8_t*>(sh.v_sf_l1) + l1_toks * sf_row_b) : nullptr;
            }
            sh.l1_num_pages = l1_pages;
            sh.page_size = PS;
            const int rc_ref = fp8_kv
                ? loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_ref.ptr})
                : loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_bf16_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_ref.ptr});
            if (rc_ref != 0 ||
                loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_sp8.ptr}) != 0 ||
                loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = 1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_sp1.ptr}) != 0) {
              std::fprintf(stderr, "FAIL [20h-g] splitk paged attn exec fp8=%d l2=%d\n", fp8_kv, has_l2);
              return 1;
            }
            std::vector<uint16_t> href(static_cast<size_t>(BT) * Hq * HD), hsp8(href.size()), hsp1(Hq * HD);
            loom_cuda_memcpy_d2h(stream, href.data(), do_ref.ptr, href.size() * 2);
            loom_cuda_memcpy_d2h(stream, hsp8.data(), do_sp8.ptr, hsp8.size() * 2);
            loom_cuda_memcpy_d2h(stream, hsp1.data(), do_sp1.ptr, hsp1.size() * 2);
            loom_cuda_stream_sync(stream);
            float max_err = 0.0f;
            for (size_t i = 0; i < href.size(); ++i)
              max_err = std::max(max_err, std::fabs(bf16_to_f32_host(href[i]) - bf16_to_f32_host(hsp8[i])));
            if (max_err > 4e-3f) {
              std::fprintf(stderr, "FAIL [20h-g] splitk paged attn fp8=%d l2=%d max_err=%g\n", fp8_kv, has_l2, max_err);
              ++g_fail;
            }
            for (int i = 0; i < Hq * HD; ++i) {
              if (hsp1[i] != hsp8[i]) {
                std::fprintf(stderr, "FAIL [20h-g] splitk M=1 vs M=8 0-ULP mismatch fp8=%d l2=%d i=%d\n", fp8_kv, has_l2, i);
                ++g_fail; break;
              }
              if (hsp8[static_cast<size_t>(BT - 1) * Hq * HD + i] != 0u) {
                std::fprintf(stderr, "FAIL [20h-g] splitk sink pos=-1 non-zero fp8=%d l2=%d\n", fp8_kv, has_l2);
                ++g_fail; break;
              }
            }
            /* Also test contiguous (req_page_table==nullptr) GQA-8 Split-K=16 (used for 1M L2 Host-Mapped KV!) */
            if (!has_l2) {
              LoomKvShuttleView sv_c{};
              sv_c.k_l1 = fp8_kv ? dkfp8.ptr : dkbf.ptr;
              sv_c.v_l1 = fp8_kv ? dvfp8.ptr : dvbf.ptr;
              sv_c.k_sf_l1 = fp8_kv ? dksf.ptr : nullptr;
              sv_c.v_sf_l1 = fp8_kv ? dvsf.ptr : nullptr;
              const int rc_c_ref = fp8_kv
                  ? loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = sv_c.k_l1, .k_sf_cache = sv_c.k_sf_l1, .v_cache = sv_c.v_l1, .v_sf_cache = sv_c.v_sf_l1, .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .num_q_tokens = BT, .kv_len = 0, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_ref.ptr})
                  : loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = sv_c.k_l1, .v_cache = sv_c.v_l1, .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .num_q_tokens = BT, .kv_len = 0, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_ref.ptr});
              if (rc_c_ref != 0 ||
                  loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sv_c, .req_page_table = nullptr, .req_slots = nullptr, .token_to_seq = nullptr, .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = 0, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_sp8.ptr}) != 0 ||
                  loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sv_c, .req_page_table = nullptr, .req_slots = nullptr, .token_to_seq = nullptr, .q_positions_dev = static_cast<const int32_t*>(dpos8.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_glob.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = 0, .num_q_tokens = 1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_sp1.ptr}) != 0) {
                std::fprintf(stderr, "FAIL [20h-g] splitk contiguous attn exec fp8=%d\n", fp8_kv);
                return 1;
              }
              loom_cuda_memcpy_d2h(stream, href.data(), do_ref.ptr, href.size() * 2);
              loom_cuda_memcpy_d2h(stream, hsp8.data(), do_sp8.ptr, hsp8.size() * 2);
              loom_cuda_memcpy_d2h(stream, hsp1.data(), do_sp1.ptr, hsp1.size() * 2);
              loom_cuda_stream_sync(stream);
              float c_err = 0.0f;
              for (size_t i = 0; i < static_cast<size_t>(BT - 1) * Hq * HD; ++i)
                c_err = std::max(c_err, std::fabs(bf16_to_f32_host(href[i]) - bf16_to_f32_host(hsp8[i])));
              if (c_err > 4e-3f) {
                std::fprintf(stderr, "FAIL [20h-g] splitk contiguous fp8=%d max_err=%g\n", fp8_kv, c_err);
                ++g_fail;
              }
              for (int i = 0; i < Hq * HD; ++i) {
                if (hsp1[i] != hsp8[i]) {
                  std::fprintf(stderr, "FAIL [20h-g] splitk contiguous M=1 vs M=8 0-ULP mismatch fp8=%d i=%d\n", fp8_kv, i);
                  ++g_fail; break;
                }
              }
            }
          }
        }

        /* [20h-h] Mixed dense+sparse boundary GQA-8 Split-K (0-ULP parity across BUDGET transition & multi-seq!):
         * Dense tokens (pos+1 <= BUDGET) MUST match independent T=1 single-CTA Flash 0-ULP; sparse tokens
         * (pos+1 > BUDGET) MUST match independent T=1 Split-K=16 0-ULP; sink tokens (pos < 0) MUST output 0.
         * Also verifies same-bucket CUDA Graph replay with varied interleaved request slots & positions. */
        {
          const std::vector<int32_t> hpos_mix1 = {
              BUDGET - 4, BUDGET - 1, BUDGET, BUDGET + 3, BUDGET - 2, BUDGET + 5, 17, -1};
          const std::vector<int32_t> ht2s_mix1 = {0, 1, 0, 1, 1, 0, 1, 0};
          const std::vector<int32_t> hpos_mix2 = {
              BUDGET + 2, 11, BUDGET - 1, -1, BUDGET, BUDGET + 4, BUDGET - 3, BUDGET + 1};
          const std::vector<int32_t> ht2s_mix2 = {1, 0, 1, 0, 0, 1, 0, 1};
          DevBuf dpos_mix, dt2s_mix, dtk_mix, do_mix, do_row1;
          if (!dpos_mix.upload(hpos_mix1.data(), hpos_mix1.size() * 4) ||
              !dt2s_mix.upload(ht2s_mix1.data(), ht2s_mix1.size() * 4) ||
              !dtk_mix.alloc(static_cast<size_t>(BT) * OUT_W * 4) ||
              !do_mix.alloc(static_cast<size_t>(BT) * Hq * HD * 2) ||
              !do_row1.alloc(static_cast<size_t>(Hq) * HD * 2)) {
            std::fprintf(stderr, "FAIL [20h-h] mixed splitk DevBuf alloc/upload\n");
            return 1;
          }

          auto verify_mixed_against_t1 = [&](const char* tag, const LoomKvShuttleView& sh, int fp8_kv, int has_l2,
                                             const std::vector<int32_t>& cur_pos,
                                             const std::vector<uint16_t>& hmix) -> bool {
            std::vector<uint16_t> hrow_want(static_cast<size_t>(Hq) * HD, 0xBEEFu);
            for (int t = 0; t < BT; ++t) {
              const int32_t p = cur_pos[static_cast<size_t>(t)];
              const size_t base = static_cast<size_t>(t) * Hq * HD;
              if (p < 0) {
                for (int i = 0; i < Hq * HD; ++i) {
                  if (hmix[base + i] != 0u) {
                    std::fprintf(stderr, "FAIL [20h-h] %s sink non-zero fp8=%d l2=%d t=%d i=%d got=0x%04x\n",
                                 tag, fp8_kv, has_l2, t, i, hmix[base + i]);
                    ++g_fail;
                    return false;
                  }
                }
                continue;
              }
              const void* q_row = static_cast<const uint8_t*>(dq.ptr) + base * 2ULL;
              const int32_t* t2s_row = static_cast<const int32_t*>(dt2s_mix.ptr) + t;
              const int32_t* pos_row = static_cast<const int32_t*>(dpos_mix.ptr) + t;
              const int32_t* tk_row = static_cast<const int32_t*>(dtk_mix.ptr) + static_cast<size_t>(t) * OUT_W;
              int rc_ref = 0;
              if (p + 1 <= BUDGET) {
                rc_ref = fp8_kv
                    ? loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = q_row, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = t2s_row, .q_positions_dev = pos_row, .topk_indices_opt = nullptr, .topk_width = 0, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = 1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_row1.ptr})
                    : loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_bf16_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = q_row, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = t2s_row, .q_positions_dev = pos_row, .topk_indices_opt = nullptr, .topk_width = 0, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = 1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = do_row1.ptr});
              } else {
                rc_ref = loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = q_row, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = t2s_row, .q_positions_dev = pos_row, .topk_indices_opt = tk_row, .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = 1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_row1.ptr});
              }
              std::fill(hrow_want.begin(), hrow_want.end(), static_cast<uint16_t>(0xBEEFu));
              if (rc_ref != 0 ||
                  loom_cuda_memcpy_d2h(stream, hrow_want.data(), do_row1.ptr, hrow_want.size() * 2) != 0 ||
                  loom_cuda_stream_sync(stream) != 0) {
                std::fprintf(stderr, "FAIL [20h-h] %s T=1 ref exec/d2h fp8=%d l2=%d t=%d\n", tag, fp8_kv, has_l2, t);
                ++g_fail;
                return false;
              }
              for (int i = 0; i < Hq * HD; ++i) {
                if (hmix[base + i] != hrow_want[static_cast<size_t>(i)]) {
                  std::fprintf(stderr, "FAIL [20h-h] %s 0-ULP mismatch fp8=%d l2=%d t=%d pos=%d i=%d got=0x%04x want=0x%04x\n",
                               tag, fp8_kv, has_l2, t, p, i, hmix[base + i], hrow_want[static_cast<size_t>(i)]);
                  ++g_fail;
                  return false;
                }
              }
            }
            return true;
          };

          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = dqi.ptr, .k_grp_pool_bf16 = dgrp.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s_mix.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos_mix.ptr), .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .max_groups_cap = MAX_G, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = static_cast<uint32_t*>(dkeys.ptr), .out_topk_indices = static_cast<int32_t*>(dtk_mix.ptr)}) != 0) {
            std::fprintf(stderr, "FAIL [20h-h] mixed indexer exec\n");
            return 1;
          }
          for (int fp8_kv : {0, 1}) {
            for (int has_l2 : {0, 1}) {
              LoomKvShuttleView sh{};
              const int32_t l1_pages = has_l2 ? 12 : NUM_P;
              const size_t l1_toks = static_cast<size_t>(l1_pages) * PS;
              const size_t kv_row_b = static_cast<size_t>(Hkv) * HD * (fp8_kv ? 1ULL : 2ULL);
              const size_t sf_row_b = static_cast<size_t>(Hkv) * (HD / 32) * 2ULL;
              sh.k_l1 = fp8_kv ? dkfp8.ptr : dkbf.ptr;
              sh.v_l1 = fp8_kv ? dvfp8.ptr : dvbf.ptr;
              sh.k_sf_l1 = fp8_kv ? dksf.ptr : nullptr;
              sh.v_sf_l1 = fp8_kv ? dvsf.ptr : nullptr;
              if (has_l2) {
                sh.k_l2 = static_cast<uint8_t*>(sh.k_l1) + l1_toks * kv_row_b;
                sh.v_l2 = static_cast<uint8_t*>(sh.v_l1) + l1_toks * kv_row_b;
                sh.k_sf_l2 = fp8_kv ? (static_cast<uint8_t*>(sh.k_sf_l1) + l1_toks * sf_row_b) : nullptr;
                sh.v_sf_l2 = fp8_kv ? (static_cast<uint8_t*>(sh.v_sf_l1) + l1_toks * sf_row_b) : nullptr;
              }
              sh.l1_num_pages = l1_pages;
              sh.page_size = PS;
              std::vector<uint16_t> hmix(static_cast<size_t>(BT) * Hq * HD, 0xBEEFu);
              if (loom_cuda_memset(stream, do_mix.ptr, 0x5A, hmix.size() * 2) != 0 ||
                  loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_mixed_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s_mix.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos_mix.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_mix.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_mix.ptr}) != 0 ||
                  loom_cuda_memcpy_d2h(stream, hmix.data(), do_mix.ptr, hmix.size() * 2) != 0 ||
                  loom_cuda_stream_sync(stream) != 0) {
                std::fprintf(stderr, "FAIL [20h-h] mixed splitk exec/d2h fp8=%d l2=%d\n", fp8_kv, has_l2);
                return 1;
              }
              if (!verify_mixed_against_t1("eager-mixed", sh, fp8_kv, has_l2, hpos_mix1, hmix)) {
                return 1;
              }

              /* Same-bucket CUDA Graph capture + replay across two distinct interleaved multi-seq layouts! */
              if (fp8_kv == 1 && has_l2 == 1) {
                struct GraphGuard {
                  void* exec = nullptr;
                  ~GraphGuard() { if (exec) loom_cuda_graph_destroy(exec); }
                } gg;
                if (loom_cuda_graph_begin_capture(stream) != 0) {
                  std::fprintf(stderr, "FAIL [20h-h] mixed splitk graph begin_capture\n");
                  return 1;
                }
                const int cap_rc = loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_mixed_splitk_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = dq.ptr, .shuttle = &sh, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s_mix.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos_mix.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk_mix.ptr), .topk_width = OUT_W, .sparse_budget = BUDGET, .max_pages_per_seq = MAX_P, .num_q_tokens = BT, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .fp8_kv = fp8_kv, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = do_mix.ptr});
                const int end_rc = loom_cuda_graph_end_capture(stream, &gg.exec);
                if (cap_rc != 0 || end_rc != 0 || !gg.exec) {
                  std::fprintf(stderr, "FAIL [20h-h] mixed splitk graph capture rc=%d end=%d\n", cap_rc, end_rc);
                  return 1;
                }
                std::fill(hmix.begin(), hmix.end(), static_cast<uint16_t>(0xBEEFu));
                if (loom_cuda_memcpy_h2d(stream, dpos_mix.ptr, hpos_mix2.data(), hpos_mix2.size() * 4) != 0 ||
                    loom_cuda_memcpy_h2d(stream, dt2s_mix.ptr, ht2s_mix2.data(), ht2s_mix2.size() * 4) != 0 ||
                    loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = dqi.ptr, .k_grp_pool_bf16 = dgrp.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s_mix.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos_mix.ptr), .max_pages_per_seq = MAX_P, .page_size = PS, .num_q_tokens = BT, .max_groups_cap = MAX_G, .index_n_heads = IDX_H, .index_head_dim = IDX_D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = static_cast<uint32_t*>(dkeys.ptr), .out_topk_indices = static_cast<int32_t*>(dtk_mix.ptr)}) != 0 ||
                    loom_cuda_memset(stream, do_mix.ptr, 0x5A, hmix.size() * 2) != 0 ||
                    loom_cuda_graph_launch(gg.exec, stream) != 0 ||
                    loom_cuda_memcpy_d2h(stream, hmix.data(), do_mix.ptr, hmix.size() * 2) != 0 ||
                    loom_cuda_stream_sync(stream) != 0) {
                  std::fprintf(stderr, "FAIL [20h-h] mixed splitk graph replay exec/io\n");
                  return 1;
                }
                if (!verify_mixed_against_t1("graph-replay", sh, fp8_kv, has_l2, hpos_mix2, hmix)) {
                  return 1;
                }
                if (loom_cuda_memcpy_h2d(stream, dpos_mix.ptr, hpos_mix1.data(), hpos_mix1.size() * 4) != 0 ||
                    loom_cuda_memcpy_h2d(stream, dt2s_mix.ptr, ht2s_mix1.data(), ht2s_mix1.size() * 4) != 0 ||
                    loom_cuda_stream_sync(stream) != 0) {
                  std::fprintf(stderr, "FAIL [20h-h] mixed splitk restore h2d\n");
                  return 1;
                }
              }
            }
          }
        }

        /* SM120 BF16 TC Split-K=16 DFlash2 Attention (both SWA ring and full-attn devpos)! */
        for (int df_case = 0; df_case < 2; ++df_case) {
          const int ring_cap = (df_case == 0) ? 128 : 0;
          const int swa_win = (df_case == 0) ? 64 : 0;
          const int kv_len_arg = (df_case == 0) ? 0 : 512; /* case 0 tests CUDA-Graph devpos kv_len==0! */
          std::vector<int32_t> df_pos(BT);
          for (int t = 0; t < BT; ++t) df_pos[t] = (df_case == 0) ? (190 + t) : (504 + t);
          DevBuf ddf_pos, ddf_ref, ddf_tc;
          ddf_pos.upload(df_pos.data(), df_pos.size() * 4);
          ddf_ref.alloc(static_cast<size_t>(BT) * Hq * HD * 2);
          ddf_tc.alloc(static_cast<size_t>(BT) * Hq * HD * 2);
          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_ring_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dkbf.ptr, .v_cache = dvbf.ptr, .q_positions_dev = static_cast<const int32_t*>(ddf_pos.ptr), .num_q_tokens = BT, .kv_len = kv_len_arg, .kv_ring_cap = ring_cap, .swa_window = swa_win, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .out_bf16 = ddf_ref.ptr}) != 0 ||
              loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_ring_tc_splitk_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dkbf.ptr, .v_cache = dvbf.ptr, .q_positions_dev = static_cast<const int32_t*>(ddf_pos.ptr), .num_q_tokens = BT, .kv_len = kv_len_arg, .kv_ring_cap = ring_cap, .swa_window = swa_win, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = sc, .split_k = 16, .split_workspace_f32 = static_cast<float*>(dws.ptr), .out_bf16 = ddf_tc.ptr}) != 0) {
            std::fprintf(stderr, "FAIL [20h-g] dflash tc splitk exec case=%d\n", df_case);
            return 1;
          }
          std::vector<uint16_t> hr(static_cast<size_t>(BT) * Hq * HD), ht(hr.size());
          loom_cuda_memcpy_d2h(stream, hr.data(), ddf_ref.ptr, hr.size() * 2);
          loom_cuda_memcpy_d2h(stream, ht.data(), ddf_tc.ptr, ht.size() * 2);
          loom_cuda_stream_sync(stream);
          float max_err = 0.0f;
          for (size_t i = 0; i < hr.size(); ++i)
            max_err = std::max(max_err, std::fabs(bf16_to_f32_host(hr[i]) - bf16_to_f32_host(ht[i])));
          if (max_err > 1.2e-2f) {
            std::fprintf(stderr, "FAIL [20h-g] dflash tc splitk case=%d max_err=%g\n", df_case, max_err);
            ++g_fail;
          }
        }
      }
    }
  }

  /* 21. Mechanisms #2/#3/#4 + Fused QSA/DFlash Prep Unit Tests (Metal 4 & CUDA SM120). */
  {
    /* 21a. Mechanism #3 (0-ULP): Device-side greedy speculative accept + LoomSpecPipeState (Metal & CUDA). */
    struct SpecCase {
      int32_t k;
      int32_t start_pos;
      int32_t verify[8];
      int32_t argmax[8];
    };
    const SpecCase cases[4] = {
        {7, 100, {10, 11, 12, 13, 14, 15, 16, 17}, {11, 12, 13, 14, 15, 16, 17, 99}}, /* full accept (8) */
        {7, 250, {20, 21, 22, 23, 24, 25, 26, 27}, {21, 22, 23, 88, 25, 26, 27, 28}}, /* partial accept (4) */
        {7, 300, {30, 31, 32, 33, 34, 35, 36, 37}, {77, 32, 33, 34, 35, 36, 37, 38}}, /* zero draft accept (1) */
        {0, 400, {40, 0, 0, 0, 0, 0, 0, 0}, {55, 0, 0, 0, 0, 0, 0, 0}},               /* draft_k=0 (1) */
    };
    DevBuf dv, da, ds;
    dv.alloc(8 * sizeof(int32_t));
    da.alloc(8 * sizeof(int32_t));
    ds.alloc(sizeof(LoomSpecPipeState));
    for (int ci = 0; ci < 4; ++ci) {
      const auto& sc = cases[ci];
      LoomSpecPipeState got{};
      if (loom_cuda_memcpy_h2d(stream, dv.ptr, sc.verify, sizeof(sc.verify)) != 0 ||
          loom_cuda_memcpy_h2d(stream, da.ptr, sc.argmax, sizeof(sc.argmax)) != 0 ||
          loom_dev_get_ext_qwen4()->spec_greedy_accept(stream, static_cast<const int32_t*>(da.ptr), static_cast<const int32_t*>(dv.ptr), sc.k, sc.start_pos, static_cast<LoomSpecPipeState*>(ds.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, &got, ds.ptr, sizeof(got)) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21a] spec_greedy_accept exec case=%d\n", ci);
        return 1;
      }
      int32_t exp_acc = 1;
      int32_t exp_toks[8] = {sc.argmax[0]};
      for (int32_t j = 0; j < sc.k; ++j) {
        if (sc.argmax[j] == sc.verify[j + 1]) {
          exp_toks[exp_acc++] = sc.argmax[j + 1];
        } else {
          break;
        }
      }
      const int32_t exp_bonus = exp_toks[exp_acc - 1];
      if (got.accepted_count != exp_acc || got.bonus_token != exp_bonus ||
          got.next_pos != sc.start_pos + exp_acc) {
        std::fprintf(stderr, "FAIL [21a] spec_greedy_accept hdr case=%d got=(%d,%d,%d) exp=(%d,%d,%d)\n",
                     ci, got.accepted_count, got.bonus_token, got.next_pos,
                     exp_acc, exp_bonus, sc.start_pos + exp_acc);
        ++g_fail;
      }
      for (int32_t j = 0; j < exp_acc; ++j) {
        const int32_t exp_mtp = (j + 1 < exp_acc) ? sc.verify[j + 1] : exp_bonus;
        if (got.accepted_tokens[j] != exp_toks[j] || got.mtp_commit_toks[j] != exp_mtp) {
          std::fprintf(stderr, "FAIL [21a] spec_greedy_accept tok case=%d j=%d\n", ci, j);
          ++g_fail;
          break;
        }
      }
    }

    /* 21c. Fused DFlash2 QKVG Prep + Ring KV Scatter parity (Metal & CUDA). */
    {
      constexpr int T = 4, Hq = 4, Hkv = 2, HD = 64, ROT = 32, RING = 16;
      constexpr int Q_DIM = Hq * HD, KV_DIM = Hkv * HD, QKVG_DIM = 2 * Q_DIM + 2 * KV_DIM;
      std::vector<uint16_t> h_fused(T * QKVG_DIM), h_qn(HD), h_kn(HD);
      for (size_t i = 0; i < h_fused.size(); ++i) h_fused[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.071f * i + 0.1f));
      for (int d = 0; d < HD; ++d) {
        h_qn[d] = f32_to_bf16_rn_host(0.15f * std::cos(0.11f * d));
        h_kn[d] = f32_to_bf16_rn_host(0.12f * std::sin(0.13f * d));
      }
      const int32_t h_pos[T] = {14, 15, 16, 17}; /* Wraps across ring boundary 16! */
      DevBuf df, dqn, dkn, dpos, dq, dg, dkc, dvc;
      df.upload(h_fused.data(), h_fused.size() * 2);
      dqn.upload(h_qn.data(), h_qn.size() * 2);
      dkn.upload(h_kn.data(), h_kn.size() * 2);
      dpos.upload(h_pos, sizeof(h_pos));
      dq.alloc(T * Q_DIM * 2);
      dg.alloc(T * Q_DIM * 2);
      dkc.alloc(RING * KV_DIM * 2);
      dvc.alloc(RING * KV_DIM * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->dflash_qkvg_prep_ring_bf16, stream, LoomQkvPrepDesc{.fused_bf16 = df.ptr, .q_norm_w_bf16 = dqn.ptr, .k_norm_w_bf16 = dkn.ptr, .pos_dev = static_cast<const int32_t*>(dpos.ptr), .num_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .rotary_dim = ROT, .ring_cap = RING, .rope_theta = 1000000.0f, .eps = 1e-6f, .q_out_bf16 = dq.ptr, .gate_out_bf16 = dg.ptr, .k_out_bf16 = dkc.ptr, .v_out_bf16 = dvc.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [21c] dflash_qkvg_prep_ring exec\n");
        return 1;
      }
      std::vector<uint16_t> hq_out(T * Q_DIM), hg_out(T * Q_DIM), hkc_out(RING * KV_DIM), hvc_out(RING * KV_DIM);
      loom_cuda_memcpy_d2h(stream, hq_out.data(), dq.ptr, hq_out.size() * 2);
      loom_cuda_memcpy_d2h(stream, hg_out.data(), dg.ptr, hg_out.size() * 2);
      loom_cuda_memcpy_d2h(stream, hkc_out.data(), dkc.ptr, hkc_out.size() * 2);
      loom_cuda_memcpy_d2h(stream, hvc_out.data(), dvc.ptr, hvc_out.size() * 2);
      loom_cuda_stream_sync(stream);
      auto ref_head = [&](const uint16_t* src, const uint16_t* nw, int32_t pos, std::vector<float>& out) {
        out.resize(HD);
        double sq = 0.0;
        for (int d = 0; d < HD; ++d) { const double v = bf16_to_f32_host(src[d]); sq += v * v; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / HD) + 1e-6f);
        std::vector<float> tmp(HD);
        for (int d = 0; d < HD; ++d) {
          tmp[d] = bf16_to_f32_host(f32_to_bf16_rn_host(bf16_to_f32_host(src[d]) * inv * (1.0f + bf16_to_f32_host(nw[d]))));
          out[d] = tmp[d];
        }
        for (int i = 0; i < ROT / 2; ++i) {
          const double freq = static_cast<double>(pos) / std::pow(1000000.0, static_cast<double>(2 * i) / ROT);
          const float c = static_cast<float>(std::cos(freq)), s = static_cast<float>(std::sin(freq));
          out[i] = tmp[i] * c - tmp[i + ROT / 2] * s;
          out[i + ROT / 2] = tmp[i + ROT / 2] * c + tmp[i] * s;
        }
      };
      std::vector<float> ref_v;
      for (int t = 0; t < T; ++t) {
        const uint16_t* row = h_fused.data() + t * QKVG_DIM;
        for (int h = 0; h < Hq; ++h) {
          ref_head(row + h * HD, h_qn.data(), h_pos[t], ref_v);
          for (int d = 0; d < HD; ++d) {
            check_close("21c_q", bf16_to_f32_host(hq_out[(t * Hq + h) * HD + d]), ref_v[d], 2e-2f);
            if (hg_out[(t * Hq + h) * HD + d] != row[Q_DIM + 2 * KV_DIM + h * HD + d]) {
              std::fprintf(stderr, "FAIL [21c] gate mismatch t=%d h=%d d=%d\n", t, h, d);
              ++g_fail; break;
            }
          }
        }
        const int rslot = h_pos[t] & (RING - 1);
        for (int h = 0; h < Hkv; ++h) {
          ref_head(row + Q_DIM + h * HD, h_kn.data(), h_pos[t], ref_v);
          for (int d = 0; d < HD; ++d) {
            check_close("21c_k_ring", bf16_to_f32_host(hkc_out[(rslot * Hkv + h) * HD + d]), ref_v[d], 2e-2f);
            if (hvc_out[(rslot * Hkv + h) * HD + d] != row[Q_DIM + KV_DIM + h * HD + d]) {
              std::fprintf(stderr, "FAIL [21c] v_ring mismatch t=%d h=%d d=%d\n", t, h, d);
              ++g_fail; break;
            }
          }
        }
      }
    }

    /* 21d. Mechanism #4 (Exact 0-ULP): 1M-Context 3-Pass Warp-Aggregated Radix-Histogram QSA Top-K
     *      tested at ng=32768 (131K ctx) with heavy ties, all-zero bands, and exact ascending tie-break! */
    {
      constexpr int T = 2, H = 4, D = 128, R = 4, BUDGET = 2048, NG = 32768;
      constexpr int G_BUDGET = BUDGET / R, OUT_W = BUDGET + R - 1;
      std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D, f32_to_bf16_rn_host(0.0f));
      std::vector<uint16_t> hkg(static_cast<size_t>(NG) * D, f32_to_bf16_rn_host(0.0f));
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          hq[(t * H + h) * D + 0] = f32_to_bf16_rn_host(1.0f);
          hq[(t * H + h) * D + 1] = f32_to_bf16_rn_host(t == 0 ? 0.5f : -0.5f);
        }
      }
      /* Craft exact score bands:
       * - 200 strictly highest needles scattered at start/mid/end (k = 4.0..8.0)
       * - 1000 tied boundary groups all with EXACT identical score (k = 2.0) -> tests deterministic lowest-index tie-break!
       * - Remainder mostly 0.0 (all-zero ReLU) + small scores -> stresses warp __match_any_sync collision aggregation! */
      std::vector<uint32_t> exp_keys_t0(NG, 0u);
      const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
      for (int g = 0; g < NG; ++g) {
        float v0 = 0.0f;
        if (g < 100 || (g >= 16000 && g < 16050) || (g >= NG - 50)) {
          v0 = 4.0f + static_cast<float>(g % 17) * 0.25f;
        } else if ((g % 31) == 7 && g < 31000) {
          v0 = 2.0f; /* 1000 exact ties on boundary! */
        } else if ((g % 5) == 0) {
          v0 = 0.25f;
        } else {
          v0 = -1.0f; /* ReLU -> 0.0f */
        }
        hkg[static_cast<size_t>(g) * D + 0] = f32_to_bf16_rn_host(v0);
        const float dot = std::max(0.0f, bf16_to_f32_host(hkg[static_cast<size_t>(g) * D + 0]));
        const float sc = std::max(0.0f, (4.0f * dot) * inv_sd);
        uint32_t kb = 0u;
        if (sc > 0.0f) std::memcpy(&kb, &sc, sizeof(kb));
        exp_keys_t0[g] = kb;
      }
      const int32_t h_pos[T] = {NG * R + 1, NG * R + 2};
      DevBuf dq, dkg, dpos, dkeys, dout;
      dq.upload(hq.data(), hq.size() * 2);
      dkg.upload(hkg.data(), hkg.size() * 2);
      dpos.upload(h_pos, sizeof(h_pos));
      dkeys.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
      dout.alloc(static_cast<size_t>(T) * OUT_W * sizeof(int32_t));
      if (loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, dq.ptr, dkg.ptr, static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys.ptr), static_cast<int32_t*>(dout.ptr)) != 0) {
        std::fprintf(stderr, "FAIL [21d] qsa_indexer_score_topk_global 131K exec\n");
        return 1;
      }
      std::vector<int32_t> hout(static_cast<size_t>(T) * OUT_W, -99);
      loom_cuda_memcpy_d2h(stream, hout.data(), dout.ptr, hout.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);

      /* Exact CPU reference for token 0: strict > thr in ascending g, then == thr in ascending g up to G_BUDGET! */
      std::vector<uint32_t> sorted_k = exp_keys_t0;
      std::nth_element(sorted_k.begin(), sorted_k.begin() + (G_BUDGET - 1), sorted_k.end(), std::greater<uint32_t>());
      const uint32_t thr = sorted_k[G_BUDGET - 1];
      std::vector<int32_t> ref_g;
      ref_g.reserve(G_BUDGET);
      for (int g = 0; g < NG; ++g) if (exp_keys_t0[g] > thr) ref_g.push_back(g);
      for (int g = 0; g < NG && static_cast<int>(ref_g.size()) < G_BUDGET; ++g) {
        if (exp_keys_t0[g] == thr) ref_g.push_back(g);
      }
      for (int i = 0; i < G_BUDGET; ++i) {
        for (int r = 0; r < R; ++r) {
          const int32_t got = hout[i * R + r];
          const int32_t exp = ref_g[i] * R + r;
          if (got != exp) {
            std::fprintf(stderr, "FAIL [21d] radix131K mismatch idx=%d got=%d exp=%d (thr=0x%08x)\n",
                         i * R + r, got, exp, thr);
            ++g_fail;
            i = G_BUDGET;
            break;
          }
        }
      }
      /* Check partial trailing tokens at [BUDGET .. BUDGET+R-2] */
      if (hout[BUDGET + 0] != NG * R || hout[BUDGET + 1] != NG * R + 1 || hout[BUDGET + 2] != -1) {
        std::fprintf(stderr, "FAIL [21d] radix131K tail got=(%d,%d,%d)\n",
                     hout[BUDGET + 0], hout[BUDGET + 1], hout[BUDGET + 2]);
        ++g_fail;
      }
    }

    /* 21e. True 1M (1,048,576-token) QSA Global Top-K (Contiguous + Paged at 64K/256K/1M) & 1M RoPE Precision! */
    {
      constexpr int H = 4, D = 128, R = 4, BUDGET = 2048, G_BUDGET = BUDGET / R, OUT_W = BUDGET + R - 1;
      const int test_ngs[3] = {16384, 65536, 262144}; /* 64K, 256K, 1,048,576 tokens */
      const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
      for (int ni = 0; ni < 3; ++ni) {
        const int NG = test_ngs[ni];
        const int T = (NG == 262144) ? 2 : 4;
        std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D, f32_to_bf16_rn_host(0.0f));
        std::vector<uint16_t> hkg(static_cast<size_t>(NG) * D, f32_to_bf16_rn_host(0.0f));
        for (int t = 0; t < T; ++t) {
          for (int h = 0; h < H; ++h) hq[(t * H + h) * D + 0] = f32_to_bf16_rn_host(1.0f);
        }
        std::vector<uint32_t> exp_keys(NG, 0u);
        for (int g = 0; g < NG; ++g) {
          float v0 = -1.0f;
          if (g < 80 || (g >= NG / 2 && g < NG / 2 + 80) || g >= NG - 80) {
            v0 = 5.0f + static_cast<float>(g % 13) * 0.25f;
          } else if ((g % 101) == 3) {
            v0 = 2.5f;
          } else if ((g % 7) == 0) {
            v0 = 0.5f;
          }
          hkg[static_cast<size_t>(g) * D + 0] = f32_to_bf16_rn_host(v0);
          const float dot = std::max(0.0f, bf16_to_f32_host(hkg[static_cast<size_t>(g) * D + 0]));
          const float sc = std::max(0.0f, (4.0f * dot) * inv_sd);
          uint32_t kb = 0u;
          if (sc > 0.0f) std::memcpy(&kb, &sc, sizeof(kb));
          exp_keys[g] = kb;
        }
        std::vector<int32_t> h_pos(T, NG * R - 1);
        /* Verify pos = 1,048,575 (exact last token of 1M context!) on NG == 262144! */
        if (T >= 2) h_pos[1] = NG * R - 2;
        DevBuf dq, dkg, dpos, dkeys, dout;
        dq.upload(hq.data(), hq.size() * 2);
        dkg.upload(hkg.data(), hkg.size() * 2);
        dpos.upload(h_pos.data(), h_pos.size() * sizeof(int32_t));
        dkeys.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
        dout.alloc(static_cast<size_t>(T) * OUT_W * sizeof(int32_t));
        if (loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, dq.ptr, dkg.ptr, static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys.ptr), static_cast<int32_t*>(dout.ptr)) != 0) {
          std::fprintf(stderr, "FAIL [21e] qsa_indexer_score_topk_global NG=%d exec\n", NG);
          return 1;
        }
        std::vector<int32_t> hout(static_cast<size_t>(T) * OUT_W, -99);
        loom_cuda_memcpy_d2h(stream, hout.data(), dout.ptr, hout.size() * sizeof(int32_t));
        loom_cuda_stream_sync(stream);

        std::vector<uint32_t> sorted_k = exp_keys;
        std::nth_element(sorted_k.begin(), sorted_k.begin() + (G_BUDGET - 1), sorted_k.end(), std::greater<uint32_t>());
        const uint32_t thr = sorted_k[G_BUDGET - 1];
        std::vector<int32_t> ref_g;
        ref_g.reserve(G_BUDGET);
        for (int g = 0; g < NG; ++g) if (exp_keys[g] > thr) ref_g.push_back(g);
        for (int g = 0; g < NG && static_cast<int>(ref_g.size()) < G_BUDGET; ++g) {
          if (exp_keys[g] == thr) ref_g.push_back(g);
        }
        for (int i = 0; i < G_BUDGET; ++i) {
          for (int r = 0; r < R; ++r) {
            const int32_t got = hout[i * R + r];
            const int32_t exp = ref_g[i] * R + r;
            if (got != exp) {
              std::fprintf(stderr, "FAIL [21e] contig NG=%d mismatch idx=%d got=%d exp=%d\n", NG, i * R + r, got, exp);
              ++g_fail;
              i = G_BUDGET;
              break;
            }
          }
        }
        /* Also test paged global top-k (reversed page mapping) at 64K and 1M! */
        if (NG == 16384 || NG == 262144) {
          constexpr int PAGE_SIZE = 16;
          constexpr int GPP = PAGE_SIZE / R;
          const int num_pages = NG / GPP;
          std::vector<int32_t> h_pt(num_pages);
          std::vector<uint16_t> hkg_paged(static_cast<size_t>(NG) * D, 0);
          for (int p = 0; p < num_pages; ++p) {
            const int phys_p = num_pages - 1 - p;
            h_pt[p] = phys_p;
            for (int gp = 0; gp < GPP; ++gp) {
              const size_t src_g = static_cast<size_t>(p) * GPP + gp;
              const size_t dst_g = static_cast<size_t>(phys_p) * GPP + gp;
              std::memcpy(&hkg_paged[dst_g * D], &hkg[src_g * D], static_cast<size_t>(D) * 2);
            }
          }
          const int32_t h_rslots[1] = {0};
          std::vector<int32_t> h_t2s(T, 0);
          DevBuf dkg_p, dpt, drs, dt2s;
          dkg_p.upload(hkg_paged.data(), hkg_paged.size() * 2);
          dpt.upload(h_pt.data(), h_pt.size() * sizeof(int32_t));
          drs.upload(h_rslots, sizeof(h_rslots));
          dt2s.upload(h_t2s.data(), h_t2s.size() * sizeof(int32_t));
          if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_paged, stream, LoomQsaIndexerPagedDesc{.q_idx_bf16 = dq.ptr, .k_grp_pool_bf16 = dkg_p.ptr, .req_page_table = static_cast<const int32_t*>(dpt.ptr), .req_slots = static_cast<const int32_t*>(drs.ptr), .token_to_seq = static_cast<const int32_t*>(dt2s.ptr), .q_positions_dev = static_cast<const int32_t*>(dpos.ptr), .max_pages_per_seq = num_pages, .page_size = PAGE_SIZE, .num_q_tokens = T, .max_groups_cap = NG, .index_n_heads = H, .index_head_dim = D, .compress_ratio = R, .token_budget = BUDGET, .keys_scratch_dev = static_cast<uint32_t*>(dkeys.ptr), .out_topk_indices = static_cast<int32_t*>(dout.ptr)}) != 0) {
            std::fprintf(stderr, "FAIL [21e] paged global NG=%d exec\n", NG);
            return 1;
          }
          std::vector<int32_t> hout_p(static_cast<size_t>(T) * OUT_W, -99);
          loom_cuda_memcpy_d2h(stream, hout_p.data(), dout.ptr, hout_p.size() * sizeof(int32_t));
          loom_cuda_stream_sync(stream);
          for (int t = 0; t < T; ++t) {
            for (int i = 0; i < OUT_W; ++i) {
              const size_t idx = static_cast<size_t>(t) * OUT_W + i;
              if (hout_p[idx] != hout[idx]) {
                std::fprintf(stderr, "FAIL [21e] paged NG=%d t=%d mismatch idx=%d got=%d exp=%d\n", NG, t, i, hout_p[idx], hout[idx]);
                ++g_fail;
                t = T;
                break;
              }
            }
          }
          /* Also verify TensorCore/MPP GEMM + loom_dev_qsa_indexer_gemm_topk_global bit-exact match (all T rows)! */
          DevBuf ddots, dkeys_g, dout_g;
          ddots.alloc(static_cast<size_t>(T) * H * NG * sizeof(float));
          dkeys_g.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
          dout_g.alloc(static_cast<size_t>(T) * OUT_W * sizeof(int32_t));
          /* Defensive bounds check: num_groups > keys_stride MUST fail cleanly instead of OOB GPU read! */
          if (loom_dev_get_ext_qwen4()->qsa_indexer_gemm_topk_global(stream, static_cast<const float*>(ddots.ptr), static_cast<const int32_t*>(dpos.ptr), T, NG + 1, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys_g.ptr), static_cast<int32_t*>(dout_g.ptr)) == 0) {
            std::fprintf(stderr, "FAIL [21e] gemm_topk_global allowed num_groups > keys_stride!\n");
            ++g_fail;
          }
          if (loom_cuda_gemm_bf16_f32out(stream, dq.ptr, dkg.ptr, T * H, NG, D, 1.0f, 0.0f,
                                         static_cast<float*>(ddots.ptr)) != 0 ||
              loom_dev_get_ext_qwen4()->qsa_indexer_gemm_topk_global(stream, static_cast<const float*>(ddots.ptr), static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys_g.ptr), static_cast<int32_t*>(dout_g.ptr)) != 0) {
            std::fprintf(stderr, "FAIL [21e] gemm_topk_global NG=%d exec\n", NG);
            return 1;
          }
          std::vector<int32_t> hout_g(static_cast<size_t>(T) * OUT_W, -99);
          loom_cuda_memcpy_d2h(stream, hout_g.data(), dout_g.ptr, hout_g.size() * sizeof(int32_t));
          loom_cuda_stream_sync(stream);
          for (int t = 0; t < T; ++t) {
            for (int i = 0; i < OUT_W; ++i) {
              const size_t idx = static_cast<size_t>(t) * OUT_W + i;
              if (hout_g[idx] != hout[idx]) {
                std::fprintf(stderr, "FAIL [21e] gemm_topk NG=%d t=%d mismatch idx=%d got=%d exp=%d\n", NG, t, i, hout_g[idx], hout[idx]);
                ++g_fail;
                t = T;
                break;
              }
            }
          }
          /* Verify t=1 (pos = NG*R - 2, partial tail group!) includes exact trailing tokens and excludes NG*R-1! */
          if (T >= 2) {
            const int32_t tail_base = (NG - 1) * R;
            for (int r = 0; r < R - 1; ++r) {
              if (hout[OUT_W + BUDGET + r] != tail_base + r) {
                std::fprintf(stderr, "FAIL [21e] NG=%d t=1 tail[%d] got=%d exp=%d\n",
                             NG, r, hout[OUT_W + BUDGET + r], tail_base + r);
                ++g_fail;
                break;
              }
            }
          }
        }
      }

      /* Verify Ring-Buffered QSA Group Compression (raw_ring_cap=4096) at 1M tail (g=262,143, pos=1,048,572..1,048,575)
       * matches linear compression 0-ULP bit-exact on BOTH CUDA & Metal! */
      {
        constexpr int D_I = 128, R_I = 4, ROT_I = 64, RING_CAP = 4096;
        constexpr int G_TARGET = 262143; /* pos = 1,048,572..1,048,575 -> wraps into ring slots 4092..4095! */
        constexpr int RING_OFF = (G_TARGET * R_I) % RING_CAP; /* 4092 */
        std::vector<uint16_t> h_raw_ring(static_cast<size_t>(RING_CAP) * D_I, f32_to_bf16_rn_host(0.0f));
        std::vector<uint16_t> h_raw_4(static_cast<size_t>(R_I) * D_I);
        std::vector<uint16_t> h_kw(D_I);
        for (int r = 0; r < R_I; ++r) {
          for (int d = 0; d < D_I; ++d) {
            const uint16_t v = f32_to_bf16_rn_host(std::sin(static_cast<float>(r * 131 + d) * 0.07f));
            h_raw_4[static_cast<size_t>(r) * D_I + d] = v;
            h_raw_ring[static_cast<size_t>(RING_OFF + r) * D_I + d] = v;
          }
        }
        for (int d = 0; d < D_I; ++d) h_kw[d] = f32_to_bf16_rn_host(0.1f * std::cos(static_cast<float>(d)));
        DevBuf d_ring, d_lin, d_kw, d_grp_ring, d_grp_tail, d_grp_ref, d_p4;
        d_ring.upload(h_raw_ring.data(), h_raw_ring.size() * 2);
        d_lin.upload(h_raw_4.data(), h_raw_4.size() * 2);
        d_kw.upload(h_kw.data(), h_kw.size() * 2);
        d_grp_ring.alloc(static_cast<size_t>(G_TARGET + 1) * D_I * 2);
        d_grp_tail.alloc(static_cast<size_t>(G_TARGET + 1) * D_I * 2);
        d_grp_ref.alloc(static_cast<size_t>(D_I) * 2);
        const int32_t h_p4[4] = {G_TARGET * R_I, G_TARGET * R_I + 1, G_TARGET * R_I + 2, G_TARGET * R_I + 3};
        d_p4.upload(h_p4, sizeof(h_p4));
        if (loom_dev_get_ext_qwen4()->qsa_compress_groups_ring_bf16(stream, d_ring.ptr, d_kw.ptr, G_TARGET, 1, R_I, D_I, ROT_I, 10000000.0f, 0, 1e-6f, RING_CAP, d_grp_ring.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->qsa_compress_tail_groups_ring_bf16(stream, d_ring.ptr, d_kw.ptr, static_cast<const int32_t*>(d_p4.ptr), 4, R_I, D_I, ROT_I, 10000000.0f, 0, 1e-6f, RING_CAP, d_grp_tail.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->qsa_compress_groups_bf16(stream, d_lin.ptr, d_kw.ptr, 0, 1, R_I, D_I, ROT_I, 10000000.0f, G_TARGET * R_I, 1e-6f, d_grp_ref.ptr) != 0) {
          std::fprintf(stderr, "FAIL [21e] qsa_compress_groups_ring 1M exec\n");
          return 1;
        }
        std::vector<uint16_t> got_ring(D_I), got_tail(D_I), got_ref(D_I);
        loom_cuda_memcpy_d2h(stream, got_ring.data(),
                             static_cast<const uint8_t*>(d_grp_ring.ptr) + static_cast<size_t>(G_TARGET) * D_I * 2,
                             D_I * 2);
        loom_cuda_memcpy_d2h(stream, got_tail.data(),
                             static_cast<const uint8_t*>(d_grp_tail.ptr) + static_cast<size_t>(G_TARGET) * D_I * 2,
                             D_I * 2);
        loom_cuda_memcpy_d2h(stream, got_ref.data(), d_grp_ref.ptr, D_I * 2);
        loom_cuda_stream_sync(stream);
        if (std::memcmp(got_ring.data(), got_ref.data(), D_I * 2) != 0 ||
            std::memcmp(got_tail.data(), got_ref.data(), D_I * 2) != 0) {
          std::fprintf(stderr, "FAIL [21e] qsa_compress_groups_ring 1M mismatch vs linear reference!\n");
          ++g_fail;
        }
      }

      /* Verify 1M-position (pos = 1,048,575) RoPE accuracy vs FP64 reference! */
      {
        constexpr int T = 2, Hq = 2, HD = 256, ROT = 64;
        const float theta = 10000000.0f;
        const int32_t h_pos[T] = {524287, 1048575};
        std::vector<uint16_t> hx(T * Hq * HD);
        for (size_t i = 0; i < hx.size(); ++i) {
          hx[i] = f32_to_bf16_rn_host(std::sin(static_cast<float>(i) * 0.17f + 0.3f));
        }
        std::vector<uint16_t> h_ref = hx;
        DevBuf dx, dpos;
        dx.upload(hx.data(), hx.size() * 2);
        dpos.upload(h_pos, sizeof(h_pos));
        if (loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, dx.ptr, static_cast<const int32_t*>(dpos.ptr), T, Hq, HD, ROT, theta) != 0) {
          std::fprintf(stderr, "FAIL [21e] 1M rope exec\n");
          return 1;
        }
        std::vector<uint16_t> h_got(hx.size());
        loom_cuda_memcpy_d2h(stream, h_got.data(), dx.ptr, h_got.size() * 2);
        loom_cuda_stream_sync(stream);
        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
          for (int h = 0; h < Hq; ++h) {
            const size_t base = static_cast<size_t>(t * Hq + h) * HD;
            for (int i = 0; i < ROT / 2; ++i) {
              const double ang = static_cast<double>(h_pos[t]) /
                                 std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / static_cast<double>(ROT));
              const float c = static_cast<float>(std::cos(ang));
              const float s = static_cast<float>(std::sin(ang));
              const float x0 = bf16_to_f32_host(h_ref[base + i]);
              const float x1 = bf16_to_f32_host(h_ref[base + i + ROT / 2]);
              const float e0 = std::fabs(bf16_to_f32_host(h_got[base + i]) - (x0 * c - x1 * s));
              const float e1 = std::fabs(bf16_to_f32_host(h_got[base + i + ROT / 2]) - (x1 * c + x0 * s));
              max_err = std::max(max_err, std::max(e0, e1));
            }
          }
        }
        if (max_err > 0.02f) {
          std::fprintf(stderr, "FAIL [21e] 1M RoPE max_err=%.5f (> 0.02)\n", max_err);
          ++g_fail;
        }
      }
    }

    /* 21f. BF16 GEMM M=4..8 (Metal 4 MPP 8x64 & CUDA small-M) exactness vs FP32 reference! */
    {
      constexpr int N = 512, K = 512;
      for (int M : {4, 6, 8}) {
        std::vector<uint16_t> ha(M * K), hb(N * K);
        for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16_rn_host(std::sin(i * 0.013f) * 0.5f);
        for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16_rn_host(std::cos(i * 0.017f) * 0.5f);
        DevBuf da, db, dd_bf, dd_f32;
        da.upload(ha.data(), ha.size() * 2);
        db.upload(hb.data(), hb.size() * 2);
        dd_bf.alloc(static_cast<size_t>(M) * N * 2);
        dd_f32.alloc(static_cast<size_t>(M) * N * sizeof(float));
        if (loom_cuda_gemm_bf16(stream, da.ptr, db.ptr, nullptr, M, N, K, 1.0f, 0.0f, dd_bf.ptr) != 0 ||
            loom_cuda_gemm_bf16_f32out(stream, da.ptr, db.ptr, M, N, K, 1.0f, 0.0f,
                                       static_cast<float*>(dd_f32.ptr)) != 0) {
          std::fprintf(stderr, "FAIL [21f] gemm_bf16 M=%d exec\n", M);
          return 1;
        }
        std::vector<uint16_t> got_bf(M * N);
        std::vector<float> got_f32(M * N);
        loom_cuda_memcpy_d2h(stream, got_bf.data(), dd_bf.ptr, got_bf.size() * 2);
        loom_cuda_memcpy_d2h(stream, got_f32.data(), dd_f32.ptr, got_f32.size() * sizeof(float));
        loom_cuda_stream_sync(stream);
        float max_e_f32 = 0.0f, max_e_bf = 0.0f;
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) {
              ref += bf16_to_f32_host(ha[m * K + k]) * bf16_to_f32_host(hb[n * K + k]);
            }
            max_e_f32 = std::max(max_e_f32, std::fabs(got_f32[m * N + n] - ref));
            const float ref_bf = bf16_to_f32_host(f32_to_bf16_rn_host(ref));
            max_e_bf = std::max(max_e_bf, std::fabs(bf16_to_f32_host(got_bf[m * N + n]) - ref_bf));
          }
        }
        if (max_e_f32 > 1e-3f || max_e_bf > 0.01f) {
          std::fprintf(stderr, "FAIL [21f] gemm_bf16 M=%d err_f32=%.5f err_bf=%.5f\n", M, max_e_f32, max_e_bf);
          ++g_fail;
        }
      }
    }

    /* 21g. Decoupled QSA Indexer relu_sum + radix_select (2-Pass SMEM fast-path AND flat-tie fallback) exact CPU parity! */
    {
      constexpr int32_t T_IDX = 4, NG = 3072, H = 4, D = 64, R = 4, BUDGET = 512, OUT_W = BUDGET + R - 1;
      std::vector<float> h_dots(static_cast<size_t>(T_IDX) * H * NG);
      std::vector<int32_t> h_pos = {NG * R - 1, NG * R - 3, NG * R - 2, NG * R - 1};
      uint32_t rng = 0x13579BDFu;
      auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng >> 8) / 16777216.0f) * 6.0f - 2.0f;
      };
      for (int32_t t = 0; t < T_IDX; ++t) {
        for (int32_t h = 0; h < H; ++h) {
          for (int32_t g = 0; g < NG; ++g) {
            /* Token 0 & 1: wide dynamic range -> triggers 2-Pass SMEM Radix fast-path (eq0 <= 2048);
             * Token 2: massive ties at exact score 1.5f -> triggers >2048 fallback path;
             * Token 3: mixed sparse spikes + ties! */
            float v = (t == 2) ? 1.5f : ((t == 3 && (g % 3 == 0)) ? 2.0f : next_f());
            h_dots[(static_cast<size_t>(t) * H + h) * NG + g] = v;
          }
        }
      }
      DevBuf d_dots, d_pos, d_keys, d_out_dec, d_out_fused;
      d_dots.upload(h_dots.data(), h_dots.size() * sizeof(float));
      d_pos.upload(h_pos.data(), h_pos.size() * sizeof(int32_t));
      d_keys.alloc(static_cast<size_t>(T_IDX) * NG * sizeof(uint32_t));
      d_out_dec.alloc(static_cast<size_t>(T_IDX) * OUT_W * sizeof(int32_t));
      d_out_fused.alloc(static_cast<size_t>(T_IDX) * OUT_W * sizeof(int32_t));

      if (loom_dev_get_ext_qwen4()->qsa_indexer_relu_sum_global(stream, static_cast<const float*>(d_dots.ptr), static_cast<const int32_t*>(d_pos.ptr), T_IDX, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(d_keys.ptr)) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_indexer_radix_select_global(stream, static_cast<const uint32_t*>(d_keys.ptr), static_cast<const int32_t*>(d_pos.ptr), T_IDX, NG, NG, R, BUDGET, static_cast<int32_t*>(d_out_dec.ptr)) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_indexer_gemm_topk_global(stream, static_cast<const float*>(d_dots.ptr), static_cast<const int32_t*>(d_pos.ptr), T_IDX, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(d_keys.ptr), static_cast<int32_t*>(d_out_fused.ptr)) != 0) {
        std::fprintf(stderr, "FAIL [21g] decoupled qsa indexer exec\n");
        return 1;
      }
      std::vector<int32_t> got_dec(T_IDX * OUT_W), got_fused(T_IDX * OUT_W);
      loom_cuda_memcpy_d2h(stream, got_dec.data(), d_out_dec.ptr, got_dec.size() * sizeof(int32_t));
      loom_cuda_memcpy_d2h(stream, got_fused.data(), d_out_fused.ptr, got_fused.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);
      if (std::memcmp(got_dec.data(), got_fused.data(), got_dec.size() * sizeof(int32_t)) != 0) {
        std::fprintf(stderr, "FAIL [21g] decoupled != fused qsa indexer\n");
        ++g_fail;
      }
      /* Verify bit-exact [gt_asc | eq_asc] against CPU reference for all 4 tokens! */
      const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
      for (int32_t t = 0; t < T_IDX; ++t) {
        const int32_t qcnt = h_pos[t] + 1;
        const int32_t cg = std::min<int32_t>(NG, qcnt / R);
        const int32_t gb = std::min<int32_t>(BUDGET / R, cg);
        std::vector<uint32_t> keys_cpu(cg);
        for (int32_t g = 0; g < cg; ++g) {
          float s = 0.0f;
          for (int32_t h = 0; h < H; ++h) {
            s += std::max(h_dots[(static_cast<size_t>(t) * H + h) * NG + g], 0.0f);
          }
          float sc = std::max(s * inv_sd, 0.0f);
          uint32_t u = 0u;
          if (sc != 0.0f) std::memcpy(&u, &sc, 4);
          keys_cpu[g] = u;
        }
        std::vector<uint32_t> sorted_k = keys_cpu;
        std::nth_element(sorted_k.begin(), sorted_k.begin() + (gb - 1), sorted_k.end(), std::greater<uint32_t>());
        const uint32_t thr = sorted_k[gb - 1];
        std::vector<int32_t> gt_g, eq_g;
        for (int32_t g = 0; g < cg; ++g) {
          if (keys_cpu[g] > thr) gt_g.push_back(g);
          else if (keys_cpu[g] == thr) eq_g.push_back(g);
        }
        std::vector<int32_t> ref_row(OUT_W, -1);
        int32_t pos_g = 0;
        for (int32_t g : gt_g) {
          for (int32_t r = 0; r < R; ++r) ref_row[pos_g * R + r] = g * R + r;
          ++pos_g;
        }
        for (int32_t g : eq_g) {
          if (pos_g >= gb) break;
          for (int32_t r = 0; r < R; ++r) ref_row[pos_g * R + r] = g * R + r;
          ++pos_g;
        }
        for (int32_t r = 0; r < R - 1; ++r) {
          const int32_t pi = cg * R + r;
          ref_row[BUDGET + r] = (pi < qcnt) ? pi : -1;
        }
        if (std::memcmp(got_dec.data() + t * OUT_W, ref_row.data(), OUT_W * sizeof(int32_t)) != 0) {
          std::fprintf(stderr, "FAIL [21g] token=%d radix output mismatch vs CPU [gt_asc|eq_asc]\n", t);
          ++g_fail;
        }
      }
    }

    /* 21h. 0-ULP Chunk-Union L1 Staging Sparse GQA vs direct FP8 GQA (both normal & overflow fallback)! */
    {
      constexpr int32_t KV_LEN = 259, T_Q = 18, Hq = 16, Hkv = 2, D = 256, TOPK_W = 48, NG_SF = D / 32;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      std::vector<uint16_t> hq(T_Q * Hq * D), hk(KV_LEN * Hkv * D), hv(KV_LEN * Hkv * D);
      for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.28f * std::sin(0.019f * i));
      for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.32f * std::cos(0.023f * i));
      for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_host(0.36f * std::sin(0.029f * i + 0.3f));
      std::vector<int32_t> hkv_pos(KV_LEN), hq_pos(T_Q), htk(T_Q * TOPK_W, -1);
      for (int32_t i = 0; i < KV_LEN; ++i) hkv_pos[i] = i;
      for (int32_t t = 0; t < T_Q; ++t) {
        hq_pos[t] = 200 + t * 3;
        if (hq_pos[t] >= KV_LEN) hq_pos[t] = KV_LEN - 1;
        /* Mix shared groups (0..4), sliding local groups, and tail partial group (64*4=256..258) + out-of-range! */
        for (int32_t j = 0; j < TOPK_W; ++j) {
          int32_t kp = (j < 16) ? j : (40 + ((t * 7 + j * 3) % 219));
          htk[t * TOPK_W + j] = (j == TOPK_W - 1) ? -1 : kp;
        }
      }
      DevBuf dq, dk, dv, dkv_pos, dq_pos, dtk, dk_fp8, dk_sf, dv_fp8, dv_sf;
      DevBuf do_ref, do_stg_ok, do_stg_ovf;
      DevBuf sk, s_ksf, sv, s_vsf, s_remap, s_uniq, s_meta, s_topk;
      dq.upload(hq.data(), hq.size() * 2);
      dk.upload(hk.data(), hk.size() * 2);
      dv.upload(hv.data(), hv.size() * 2);
      dkv_pos.upload(hkv_pos.data(), hkv_pos.size() * 4);
      dq_pos.upload(hq_pos.data(), hq_pos.size() * 4);
      dtk.upload(htk.data(), htk.size() * 4);
      dk_fp8.alloc(static_cast<size_t>(KV_LEN) * Hkv * D);
      dv_fp8.alloc(static_cast<size_t>(KV_LEN) * Hkv * D);
      dk_sf.alloc(static_cast<size_t>(KV_LEN) * Hkv * NG_SF * 2);
      dv_sf.alloc(static_cast<size_t>(KV_LEN) * Hkv * NG_SF * 2);
      do_ref.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_stg_ok.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_stg_ovf.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      constexpr int32_t kCapG = 128, kRemapG = 128;
      sk.alloc(static_cast<size_t>(kCapG * 4) * Hkv * D);
      sv.alloc(static_cast<size_t>(kCapG * 4) * Hkv * D);
      s_ksf.alloc(static_cast<size_t>(kCapG * 4) * Hkv * NG_SF * 2);
      s_vsf.alloc(static_cast<size_t>(kCapG * 4) * Hkv * NG_SF * 2);
      s_remap.alloc(kRemapG * sizeof(uint32_t));
      s_uniq.alloc(kCapG * sizeof(int32_t));
      s_meta.alloc(4u * sizeof(uint32_t));
      s_topk.alloc(static_cast<size_t>(T_Q) * TOPK_W * sizeof(int32_t));
      loom_cuda_memset(stream, s_remap.ptr, 0, kRemapG * sizeof(uint32_t));

      if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, dk.ptr, dv.ptr, static_cast<const int32_t*>(dkv_pos.ptr), KV_LEN, Hkv, D, dk_fp8.ptr, dk_sf.ptr, dv_fp8.ptr, dv_sf.ptr) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_ref.ptr}) != 0 ||
          /* Case A: normal L1 staging (max_stage_groups = 128 >= total 65 groups) */
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = kCapG, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/1u, .out_bf16 = do_stg_ok.ptr}) != 0 ||
          /* Case B: forced overflow fallback (max_stage_groups = 4 < U -> zero-sync GPU L2 fallback!) */
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = /*max_stage_groups=*/4, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/2u, .out_bf16 = do_stg_ovf.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [21h] gqa_attn_staged_l2 exec\n");
        return 1;
      }
      std::vector<uint16_t> ho_ref(T_Q * Hq * D), ho_ok(T_Q * Hq * D), ho_ovf(T_Q * Hq * D);
      loom_cuda_memcpy_d2h(stream, ho_ref.data(), do_ref.ptr, ho_ref.size() * 2);
      loom_cuda_memcpy_d2h(stream, ho_ok.data(), do_stg_ok.ptr, ho_ok.size() * 2);
      loom_cuda_memcpy_d2h(stream, ho_ovf.data(), do_stg_ovf.ptr, ho_ovf.size() * 2);
      loom_cuda_stream_sync(stream);
      if (std::memcmp(ho_ref.data(), ho_ok.data(), ho_ref.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL [21h] staged L1 GQA != direct FP8 GQA (0-ULP mismatch)\n");
        ++g_fail;
      }
      if (std::memcmp(ho_ref.data(), ho_ovf.data(), ho_ref.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL [21h] staged L1 overflow fallback != direct FP8 GQA (0-ULP mismatch)\n");
        ++g_fail;
      }

      /* Case C: max_stage_groups > 65534 (must fall back safely without 16-bit slot/epoch corruption),
       * Case D: stage_remap_cap < num_groups (triggers remap OOB overflow fallback cleanly),
       * Case E: epoch_tag = 65534u (max valid) and 65535u (safe fallback), plus q_pos[0] = -1! */
      std::vector<int32_t> hq_pos_neg = hq_pos;
      hq_pos_neg[0] = -1;
      DevBuf dq_pos_neg, do_ref_neg, do_c, do_d, do_e1, do_e2;
      dq_pos_neg.upload(hq_pos_neg.data(), hq_pos_neg.size() * 4);
      do_ref_neg.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_c.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_d.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_e1.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      do_e2.alloc(static_cast<size_t>(T_Q) * Hq * D * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk_fp8.ptr, .k_sf_cache = dk_sf.ptr, .v_cache = dv_fp8.ptr, .v_sf_cache = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos_neg.ptr), .topk_indices_opt = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .out_bf16 = do_ref_neg.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos_neg.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = /*max_stage_groups=*/70000, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/3u, .out_bf16 = do_c.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos_neg.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = /*remap_cap=*/16, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = kCapG, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/4u, .out_bf16 = do_d.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos_neg.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = kCapG, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/65534u, .out_bf16 = do_e1.ptr}) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos_neg.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = kCapG, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/65535u, .out_bf16 = do_e2.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [21h edge] gqa_attn_staged_l2 guard/wrap/neg-pos exec\n");
        return 1;
      }
      std::vector<uint16_t> href_n(T_Q * Hq * D), hc(T_Q * Hq * D), hd(T_Q * Hq * D), he1(T_Q * Hq * D), he2(T_Q * Hq * D);
      loom_cuda_memcpy_d2h(stream, href_n.data(), do_ref_neg.ptr, href_n.size() * 2);
      loom_cuda_memcpy_d2h(stream, hc.data(), do_c.ptr, hc.size() * 2);
      loom_cuda_memcpy_d2h(stream, hd.data(), do_d.ptr, hd.size() * 2);
      loom_cuda_memcpy_d2h(stream, he1.data(), do_e1.ptr, he1.size() * 2);
      loom_cuda_memcpy_d2h(stream, he2.data(), do_e2.ptr, he2.size() * 2);
      loom_cuda_stream_sync(stream);
      if (std::memcmp(href_n.data(), hc.data(), href_n.size() * 2) != 0 ||
          std::memcmp(href_n.data(), hd.data(), href_n.size() * 2) != 0 ||
          std::memcmp(href_n.data(), he1.data(), href_n.size() * 2) != 0 ||
          std::memcmp(href_n.data(), he2.data(), href_n.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL [21h edge] staged L1 guard/remap/epoch/neg-pos 0-ULP mismatch\n");
        ++g_fail;
      }
    }

    /* 21i. Exact eq0=2048 vs eq0=2049 2-Pass/3-Pass Radix Crossover (g_budget=512)
     *      + Split-Occupancy Indirect-Dispatch NVFP4 MoE (D=2048, I=512) Adversarial Stress! */
    {
      /* Part A: Exact eq0 = 2048 (enters 2-pass SMEM/TG-SRAM fast path) vs eq0 = 2049 (falls back to 3-pass)
       * at full g_budget = 512 (budget = 2048, R = 4), with 511 strict-gt + exact tie bucket + partial tail! */
      constexpr int32_t T_B = 2, NG_B = 4096, R_B = 4, BUD_B = 2048, OUT_WB = BUD_B + R_B - 1;
      std::vector<uint32_t> h_keys(static_cast<size_t>(T_B) * NG_B, 0u);
      int32_t h_pos_b[T_B] = {NG_B * R_B - 1, NG_B * R_B - 2};
      /* Construct uint32 sortable positive FP32 keys directly:
       *   - top11 bucket 0x400 (500 keys strictly > thr bucket)
       *   - top11 bucket 0x3F8: exact count 2048 for tok 0 (fast path), 2049 for tok 1 (fallback),
       *     containing 10 keys > thr_exact and rest == thr_exact (requiring exact 2 ascending ties!). */
      const uint32_t k_hi = (0x400u << 21u) | 0x123u;
      const uint32_t k_mid_gt = (0x3F8u << 21u) | 0x2000u;
      const uint32_t k_mid_eq = (0x3F8u << 21u) | 0x1000u;
      const uint32_t k_lo = (0x3F0u << 21u) | 0x55u;
      for (int32_t t = 0; t < T_B; ++t) {
        const int32_t eq0_cnt = (t == 0) ? 2048 : 2049;
        for (int32_t g = 0; g < NG_B; ++g) {
          uint32_t kv = k_lo;
          if (g < 500) kv = k_hi + static_cast<uint32_t>((g * 7) & 0xFF);
          else if (g < 500 + 10) kv = k_mid_gt + static_cast<uint32_t>(g);
          else if (g < 500 + eq0_cnt) kv = k_mid_eq;
          h_keys[static_cast<size_t>(t) * NG_B + g] = kv;
        }
      }
      DevBuf dk_b, dp_b, do_b;
      dk_b.upload(h_keys.data(), h_keys.size() * sizeof(uint32_t));
      dp_b.upload(h_pos_b, sizeof(h_pos_b));
      do_b.alloc(static_cast<size_t>(T_B) * OUT_WB * sizeof(int32_t));
      if (loom_dev_get_ext_qwen4()->qsa_indexer_radix_select_global(stream, static_cast<const uint32_t*>(dk_b.ptr), static_cast<const int32_t*>(dp_b.ptr), T_B, NG_B, NG_B, R_B, BUD_B, static_cast<int32_t*>(do_b.ptr)) != 0) {
        std::fprintf(stderr, "FAIL [21i-A] radix_select eq0=2048/2049 exec\n");
        return 1;
      }
      std::vector<int32_t> got_b(T_B * OUT_WB);
      loom_cuda_memcpy_d2h(stream, got_b.data(), do_b.ptr, got_b.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);
      for (int32_t t = 0; t < T_B; ++t) {
        const int32_t qcnt = h_pos_b[t] + 1;
        const int32_t cg = std::min<int32_t>(NG_B, qcnt / R_B);
        /* Expected exact groups: 0..509 (510 gt groups) + 510, 511 (first 2 ascending eq groups)! */
        for (int32_t gi = 0; gi < 512; ++gi) {
          for (int32_t r = 0; r < R_B; ++r) {
            if (got_b[t * OUT_WB + gi * R_B + r] != gi * R_B + r) {
              std::fprintf(stderr, "FAIL [21i-A] t=%d gi=%d r=%d got=%d exp=%d\n",
                           t, gi, r, got_b[t * OUT_WB + gi * R_B + r], gi * R_B + r);
              ++g_fail;
              gi = 512;
              break;
            }
          }
        }
        for (int32_t r = 0; r < R_B - 1; ++r) {
          const int32_t pi = cg * R_B + r;
          const int32_t exp_p = (pi < qcnt) ? pi : -1;
          if (got_b[t * OUT_WB + BUD_B + r] != exp_p) {
            std::fprintf(stderr, "FAIL [21i-A] t=%d partial r=%d got=%d exp=%d\n",
                         t, r, got_b[t * OUT_WB + BUD_B + r], exp_p);
            ++g_fail;
          }
        }
      }

      /* Part B: Split-Occupancy Indirect-Dispatch NVFP4 MoE at Qwen4 dimensions (D=2048, I=512, K=8, T=8):
       * tests 4 routing patterns: (0) all cnt==1 (zero cnt2/multi!), (1) all cnt==2 (zero cnt1/multi!),
       * (2) all cnt==8 (zero cnt1/cnt2!), (3) mixed cnt=1+2+3+8 + eid=-1 + wt=0.0f!
       * Every pattern MUST be 0-ULP bit-identical to T=1 reference across all T tokens! */
      constexpr int32_t T_M = 8, K_M = 8, D_M = 2048, I_M = 512, E_M = 64;
      const size_t gu_w = static_cast<size_t>(I_M) * (D_M / 2);
      const size_t gu_s = static_cast<size_t>(I_M) * (D_M / 16);
      const size_t dn_w = static_cast<size_t>(D_M) * (I_M / 2);
      const size_t dn_s = static_cast<size_t>(D_M) * (I_M / 16);
      const size_t per_e = 2 * (gu_w + gu_s) + dn_w + dn_s;
      std::vector<uint8_t> hslab(E_M * per_e);
      for (size_t i = 0; i < hslab.size(); ++i) hslab[i] = static_cast<uint8_t>(((i * 29u + 7u) & 0x77u));
      std::vector<uint16_t> hx_m(T_M * D_M);
      for (size_t i = 0; i < hx_m.size(); ++i) hx_m[i] = f32_to_bf16_rn_host(0.22f * std::sin(0.017f * i + 0.1f));
      DevBuf dslab_m, dx_m, dids_m, dwts_m, do_batch, do_t1;
      dslab_m.upload(hslab.data(), hslab.size());
      dx_m.upload(hx_m.data(), hx_m.size() * 2);
      dids_m.alloc(T_M * K_M * sizeof(int32_t));
      dwts_m.alloc(T_M * K_M * sizeof(float));
      do_batch.alloc(T_M * D_M * 2);
      do_t1.alloc(D_M * 2);
      std::vector<LoomNvfp4ExpertPtrs> eps_m(E_M);
      const auto* base_m = static_cast<const uint8_t*>(dslab_m.ptr);
      for (int32_t e = 0; e < E_M; ++e) {
        const uint8_t* p = base_m + static_cast<size_t>(e) * per_e;
        eps_m[e].gate_w = p; eps_m[e].gate_sf = p + gu_w; eps_m[e].gate_scale2 = 0.015f;
        eps_m[e].up_w = p + gu_w + gu_s; eps_m[e].up_sf = p + 2 * gu_w + gu_s; eps_m[e].up_scale2 = 0.015f;
        eps_m[e].down_w = p + 2 * (gu_w + gu_s); eps_m[e].down_sf = p + 2 * (gu_w + gu_s) + dn_w; eps_m[e].down_scale2 = 0.015f;
      }
      for (int pat = 0; pat < 4; ++pat) {
        std::vector<int32_t> hids(T_M * K_M, -1);
        std::vector<float> hwts(T_M * K_M, 0.125f);
        for (int32_t t = 0; t < T_M; ++t) {
          for (int32_t k = 0; k < K_M; ++k) {
            hwts[t * K_M + k] = 0.06f + 0.015f * static_cast<float>((t + k) % 7);
            if (pat == 0) {
              hids[t * K_M + k] = t * K_M + k; /* 64 unique experts -> all cnt==1! */
            } else if (pat == 1) {
              hids[t * K_M + k] = (t / 2) * K_M + k; /* 32 unique experts -> all cnt==2! */
            } else if (pat == 2) {
              hids[t * K_M + k] = k; /* 8 unique experts -> all cnt==8! */
            } else {
              /* Mixed cnt=1, cnt=2, cnt=3, cnt=8 + eid=-1 + wt=0.0f! */
              if (k == 0) hids[t * K_M + k] = 0; /* cnt=8 */
              else if (k == 1 && t < 3) hids[t * K_M + k] = 1; /* cnt=3 */
              else if (k == 2 && t < 2) hids[t * K_M + k] = 2; /* cnt=2 */
              else if (k == 7 && t == 0) { hids[t * K_M + k] = -1; }
              else if (k == 6 && t == 1) { hids[t * K_M + k] = 40; hwts[t * K_M + k] = 0.0f; }
              else hids[t * K_M + k] = 8 + ((t * 7 + k) % 55);
            }
          }
        }
        loom_cuda_memcpy_h2d(stream, dids_m.ptr, hids.data(), hids.size() * 4);
        loom_cuda_memcpy_h2d(stream, dwts_m.ptr, hwts.data(), hwts.size() * 4);
        if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, dx_m.ptr, eps_m.data(), E_M, static_cast<const int32_t*>(dids_m.ptr), static_cast<const float*>(dwts_m.ptr), T_M, K_M, D_M, I_M, do_batch.ptr) != 0) {
          std::fprintf(stderr, "FAIL [21i-B] nvfp4_moe pat=%d batch exec\n", pat);
          return 1;
        }
        std::vector<uint16_t> ho_b(T_M * D_M), ho_1(D_M);
        loom_cuda_memcpy_d2h(stream, ho_b.data(), do_batch.ptr, ho_b.size() * 2);
        loom_cuda_stream_sync(stream);
        for (int32_t t = 0; t < T_M; ++t) {
          if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, static_cast<const uint8_t*>(dx_m.ptr) + static_cast<size_t>(t) * D_M * 2, eps_m.data(), E_M, static_cast<const int32_t*>(dids_m.ptr) + t * K_M, static_cast<const float*>(dwts_m.ptr) + t * K_M, 1, K_M, D_M, I_M, do_t1.ptr) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho_1.data(), do_t1.ptr, ho_1.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [21i-B] nvfp4_moe pat=%d t=%d ref exec\n", pat, t);
            return 1;
          }
          if (std::memcmp(ho_b.data() + static_cast<size_t>(t) * D_M, ho_1.data(), D_M * 2) != 0) {
            std::fprintf(stderr, "FAIL [21i-B] nvfp4_moe pat=%d t=%d 0-ULP mismatch vs T=1\n", pat, t);
            ++g_fail;
            break;
          }
        }
      }
    }

    /* 21j. Strict 0-ULP GQA-8 Split-K Boundary Parity (pos=0/63/250/2044 dense-vs-topk/300 + pos=-1 sink + FP64)
     *      & 32-CTA Split-Radix g_budget=0 stale-metadata guard (Metal 4 & CUDA)! */
    {
      constexpr int32_t Hq = 16, Hkv = 2, D = 256, KV = 2100;
      const float sc = 1.0f / std::sqrt(static_cast<float>(D));
      std::vector<uint16_t> hq(static_cast<size_t>(8) * Hq * D);
      std::vector<uint16_t> hk(static_cast<size_t>(KV) * Hkv * D);
      std::vector<uint16_t> hv(static_cast<size_t>(KV) * Hkv * D);
      for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.017f * i + 0.1f));
      for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16_rn_host(0.30f * std::cos(0.023f * i + 0.2f));
      for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_host(0.40f * std::sin(0.031f * i + 0.3f));
      std::vector<int32_t> kpos(KV);
      for (int32_t i = 0; i < KV; ++i) kpos[i] = i;

      DevBuf dq, dk, dv, dkpos, dkf, dks, dvf, dvs, do1, do8;
      dq.upload(hq.data(), hq.size() * 2);
      dk.upload(hk.data(), hk.size() * 2);
      dv.upload(hv.data(), hv.size() * 2);
      dkpos.upload(kpos.data(), kpos.size() * sizeof(int32_t));
      dkf.alloc(static_cast<size_t>(KV) * Hkv * D);
      dvf.alloc(static_cast<size_t>(KV) * Hkv * D);
      dks.alloc(static_cast<size_t>(KV) * Hkv * (D / 32) * 2);
      dvs.alloc(static_cast<size_t>(KV) * Hkv * (D / 32) * 2);
      do1.alloc(static_cast<size_t>(Hq) * D * 2);
      do8.alloc(static_cast<size_t>(8) * Hq * D * 2);
      if (loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8(stream, dk.ptr, dv.ptr, static_cast<const int32_t*>(dkpos.ptr), KV, Hkv, D, dkf.ptr, dks.ptr, dvf.ptr, dvs.ptr) != 0) {
        std::fprintf(stderr, "FAIL [21j] quantize_scatter_kv_fp8 exec\n");
        return 1;
      }

      struct BoundaryCase {
        const char* tag;
        int32_t pos0;
        int32_t kv1;
        int32_t kv8;
        int32_t tk8_w;
      };
      const BoundaryCase cases[] = {
          {"pos0_1v8", 0, 1, 8, 0},
          {"pos63_64v71", 63, 64, 71, 0},
          {"pos250_251v258", 250, 251, 258, 0},
          {"pos2044_dense_vs_topk2051", 2044, 2045, 2052, 2051},
          {"pos300_301v308", 300, 301, 308, 0},
      };
      std::vector<uint16_t> ho1(static_cast<size_t>(Hq) * D), ho8(static_cast<size_t>(8) * Hq * D);
      for (const auto& bc : cases) {
        int32_t hqp[8];
        for (int32_t t = 0; t < 8; ++t) hqp[t] = (t == 7 && bc.pos0 == 300) ? -1 : (bc.pos0 + t);
        DevBuf dqp, dtk;
        dqp.upload(hqp, sizeof(hqp));
        const int32_t* tk_ptr = nullptr;
        if (bc.tk8_w > 0) {
          std::vector<int32_t> htk(static_cast<size_t>(8) * bc.tk8_w, -1);
          for (int32_t t = 0; t < 8; ++t) {
            const int32_t lim = std::min<int32_t>(bc.pos0 + t + 1, bc.tk8_w);
            for (int32_t c = 0; c < lim; ++c) htk[static_cast<size_t>(t) * bc.tk8_w + c] = c;
          }
          dtk.upload(htk.data(), htk.size() * sizeof(int32_t));
          tk_ptr = static_cast<const int32_t*>(dtk.ptr);
        }
        for (int fp8_mode = 0; fp8_mode < 2; ++fp8_mode) {
          const int rc1 = fp8_mode
              ? loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dkf.ptr, .k_sf_cache = dks.ptr, .v_cache = dvf.ptr, .v_sf_cache = dvs.ptr, .q_positions_dev = static_cast<const int32_t*>(dqp.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 1, .kv_len = bc.kv1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = sc, .out_bf16 = do1.ptr})
              : loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .v_cache = dv.ptr, .q_positions_dev = static_cast<const int32_t*>(dqp.ptr), .topk_indices_opt = nullptr, .topk_width = 0, .num_q_tokens = 1, .kv_len = bc.kv1, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = sc, .out_bf16 = do1.ptr});
          const int rc8 = fp8_mode
              ? loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_fp8, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dkf.ptr, .k_sf_cache = dks.ptr, .v_cache = dvf.ptr, .v_sf_cache = dvs.ptr, .q_positions_dev = static_cast<const int32_t*>(dqp.ptr), .topk_indices_opt = tk_ptr, .topk_width = bc.tk8_w, .num_q_tokens = 8, .kv_len = bc.kv8, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = sc, .out_bf16 = do8.ptr})
              : loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_bf16, stream, LoomGqaAttnDesc{.q_bf16 = dq.ptr, .k_cache = dk.ptr, .v_cache = dv.ptr, .q_positions_dev = static_cast<const int32_t*>(dqp.ptr), .topk_indices_opt = tk_ptr, .topk_width = bc.tk8_w, .num_q_tokens = 8, .kv_len = bc.kv8, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = sc, .out_bf16 = do8.ptr});
          if (rc1 != 0 || rc8 != 0 ||
              loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho8.data(), do8.ptr, ho8.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [21j] exec %s fp8=%d\n", bc.tag, fp8_mode);
            return 1;
          }
          if (std::memcmp(ho1.data(), ho8.data(), ho1.size() * 2) != 0) {
            std::fprintf(stderr, "FAIL [21j] 0-ULP mismatch %s fp8=%d (T=1 vs T=8)\n", bc.tag, fp8_mode);
            ++g_fail;
          }
          if (bc.pos0 == 300) {
            /* Token 7 had pos=-1 sink -> output must be exactly 0.0! */
            for (int32_t i = 0; i < Hq * D; ++i) {
              if (bf16_to_f32_host(ho8[static_cast<size_t>(7) * Hq * D + i]) != 0.0f) {
                std::fprintf(stderr, "FAIL [21j] pos=-1 sink non-zero fp8=%d i=%d\n", fp8_mode, i);
                ++g_fail;
                break;
              }
            }
            /* FP64 numerical accuracy check on heads 0/7/8/15 for token 0 (pos=300)! */
            for (int32_t hq_i : {0, 7, 8, 15}) {
              const int32_t hkv_i = hq_i / 8;
              std::vector<double> scores(301);
              double mx = -1e30;
              for (int32_t kp = 0; kp <= 300; ++kp) {
                double dot = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                  dot += static_cast<double>(bf16_to_f32_host(hq[static_cast<size_t>(hq_i) * D + d])) *
                         static_cast<double>(bf16_to_f32_host(hk[(static_cast<size_t>(kp) * Hkv + hkv_i) * D + d]));
                }
                scores[kp] = dot * sc;
                mx = std::max(mx, scores[kp]);
              }
              double denom = 0.0;
              for (int32_t kp = 0; kp <= 300; ++kp) {
                scores[kp] = std::exp(scores[kp] - mx);
                denom += scores[kp];
              }
              for (int32_t d : {0, 127, 255}) {
                double ref = 0.0;
                for (int32_t kp = 0; kp <= 300; ++kp) {
                  ref += (scores[kp] / denom) *
                         static_cast<double>(bf16_to_f32_host(hv[(static_cast<size_t>(kp) * Hkv + hkv_i) * D + d]));
                }
                check_close(fp8_mode ? "21j_splitk_fp8_ref" : "21j_splitk_bf16_ref",
                            bf16_to_f32_host(ho1[static_cast<size_t>(hq_i) * D + d]),
                            static_cast<float>(ref), fp8_mode ? 3e-2f : 1.5e-2f);
              }
            }
          }
        }
      }

      /* 21j-B: Split-Radix ng=20000 stale-metadata guard (prime with budget=64, call g_budget=0, then re-verify!). */
      constexpr int32_t kNG = 20000;
      std::vector<uint32_t> hkeys(kNG);
      for (int32_t i = 0; i < kNG; ++i) hkeys[i] = 0x3F800000u + static_cast<uint32_t>((i * 2654435761u) & 0x7FFFFFu);
      const int32_t qpos_r = kNG * 4 - 1;
      DevBuf dkr, dpr, dor1, dor0, dor2;
      dkr.upload(hkeys.data(), hkeys.size() * sizeof(uint32_t));
      dpr.upload(&qpos_r, sizeof(int32_t));
      dor1.alloc(67 * sizeof(int32_t));
      std::vector<int32_t> init0(16, 777777);
      dor0.upload(init0.data(), init0.size() * sizeof(int32_t));
      dor2.alloc(67 * sizeof(int32_t));
      std::vector<int32_t> hr1(67), hr0(16), hr2(67);
      if (loom_dev_get_ext_qwen4()->qsa_indexer_radix_select_global(stream, static_cast<const uint32_t*>(dkr.ptr), static_cast<const int32_t*>(dpr.ptr), 1, kNG, kNG, 4, 64, static_cast<int32_t*>(dor1.ptr)) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_indexer_radix_select_global(stream, static_cast<const uint32_t*>(dkr.ptr), static_cast<const int32_t*>(dpr.ptr), 1, kNG, kNG, 4, 2, static_cast<int32_t*>(dor0.ptr)) != 0 ||
          loom_dev_get_ext_qwen4()->qsa_indexer_radix_select_global(stream, static_cast<const uint32_t*>(dkr.ptr), static_cast<const int32_t*>(dpr.ptr), 1, kNG, kNG, 4, 64, static_cast<int32_t*>(dor2.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hr1.data(), dor1.ptr, hr1.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hr0.data(), dor0.ptr, hr0.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(stream, hr2.data(), dor2.ptr, hr2.size() * sizeof(int32_t)) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21j-B] split radix g_budget=0 exec\n");
        return 1;
      }
      for (int i = 0; i < 5; ++i) {
        if (hr0[i] != -1) {
          std::fprintf(stderr, "FAIL [21j-B] g_budget=0 out[%d]=%d != -1\n", i, hr0[i]);
          ++g_fail;
          break;
        }
      }
      if (hr1 != hr2) {
        std::fprintf(stderr, "FAIL [21j-B] split radix state corrupted after g_budget=0\n");
        ++g_fail;
      }
    }

    /* 21k: 0-ULP bit-exact parity of fused BF16 hc_inject+rmsnorm_plus1 & split_gdn_conv1d_k4_pooled (CUDA & Metal)! */
    {
      constexpr int32_t T = 8, HC = 4, D = 2048, HCD = HC * D, INJS = 8;
      const bool is_cuda = (loom_device_backend_kind() == 1);
      std::vector<uint16_t> h_sub(T * D), h_inj(T * INJS), h_res0(T * HCD), h_nw(HCD);
      for (size_t i = 0; i < h_sub.size(); ++i) h_sub[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.05f * i));
      for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = f32_to_bf16_rn_host(0.2f * std::cos(0.11f * i));
      for (size_t i = 0; i < h_res0.size(); ++i) h_res0[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.03f * i + 0.7f));
      for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = f32_to_bf16_rn_host(0.1f * std::cos(0.07f * i));
      DevBuf d_sub, d_inj, d_res_ref, d_res_fus, d_nw, d_norm_ref, d_norm_fus, d_fp8, d_sf;
      d_sub.upload(h_sub.data(), h_sub.size() * 2);
      d_inj.upload(h_inj.data(), h_inj.size() * 2);
      d_res_ref.upload(h_res0.data(), h_res0.size() * 2);
      d_res_fus.upload(h_res0.data(), h_res0.size() * 2);
      d_nw.upload(h_nw.data(), h_nw.size() * 2);
      d_norm_ref.alloc(h_res0.size() * 2);
      d_norm_fus.alloc(h_res0.size() * 2);
      if (is_cuda) {
        d_fp8.alloc(static_cast<size_t>(T) * HCD);
        d_sf.alloc(static_cast<size_t>(T) * HCD / 32);
      }
      void* p_fp8 = is_cuda ? d_fp8.ptr : nullptr;
      void* p_sf = is_cuda ? d_sf.ptr : nullptr;
      std::vector<uint16_t> o_res_ref(T * HCD), o_res_fus(T * HCD), o_n_ref(T * HCD), o_n_fus(T * HCD);
      if (loom_dev_get_ext_qwen4()->hc_inject_strided_bf16(stream, d_sub.ptr, d_inj.ptr, INJS, T, HC, D, d_res_ref.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, d_res_ref.ptr, d_nw.ptr, T * HC, D, HC, 1e-6f, d_norm_ref.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->hc_inject_rmsnorm_plus1_mxfp8_bf16(stream, d_sub.ptr, d_inj.ptr, INJS, d_nw.ptr, T, HC, D, 1e-6f, d_res_fus.ptr, d_norm_fus.ptr, p_fp8, p_sf) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_res_ref.data(), d_res_ref.ptr, o_res_ref.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_res_fus.data(), d_res_fus.ptr, o_res_fus.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_n_ref.data(), d_norm_ref.ptr, o_n_ref.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_n_fus.data(), d_norm_fus.ptr, o_n_fus.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21k] fused hc_inject+rmsnorm_plus1 exec\n");
        return 1;
      }
      if (o_res_ref != o_res_fus || o_n_ref != o_n_fus) {
        std::fprintf(stderr, "FAIL [21k] fused hc_inject+rmsnorm_plus1 bit mismatch!\n");
        ++g_fail;
      }
      if (!is_cuda) {
        /* Metal backend must fail closed if SM120-only MXFP8 output pointers are requested. */
        if (loom_dev_get_ext_qwen4()->hc_inject_rmsnorm_plus1_mxfp8_bf16(stream, d_sub.ptr, d_inj.ptr, INJS, d_nw.ptr, T, HC, D, 1e-6f, d_res_fus.ptr, d_norm_fus.ptr, d_norm_fus.ptr, d_norm_fus.ptr) != -1) {
          std::fprintf(stderr, "FAIL [21k] Metal non-null MXFP8 output guard did not return -1!\n");
          ++g_fail;
        }
        /* Verify 0-ULP parity across ALL TG geometries: D<=128 (tg=32), 128<D<1024 (tg=256), D>2048 (loop). */
        for (int32_t td : {128, 256, 512, 3072}) {
          const int32_t thcd = HC * td;
          std::vector<uint16_t> s_in(T * td), r_in(T * thcd), w_in(thcd);
          for (size_t i = 0; i < s_in.size(); ++i) s_in[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.07f * i));
          for (size_t i = 0; i < r_in.size(); ++i) r_in[i] = f32_to_bf16_rn_host(0.45f * std::cos(0.05f * i + 0.3f));
          for (size_t i = 0; i < w_in.size(); ++i) w_in[i] = f32_to_bf16_rn_host(0.12f * std::sin(0.11f * i));
          DevBuf ds, dr_r, dr_f, dw, dn_r, dn_f;
          ds.upload(s_in.data(), s_in.size() * 2);
          dr_r.upload(r_in.data(), r_in.size() * 2);
          dr_f.upload(r_in.data(), r_in.size() * 2);
          dw.upload(w_in.data(), w_in.size() * 2);
          dn_r.alloc(r_in.size() * 2);
          dn_f.alloc(r_in.size() * 2);
          std::vector<uint16_t> or_r(T * thcd), or_f(T * thcd), on_r(T * thcd), on_f(T * thcd);
          if (loom_dev_get_ext_qwen4()->hc_inject_strided_bf16(stream, ds.ptr, d_inj.ptr, INJS, T, HC, td, dr_r.ptr) != 0 ||
              loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, dr_r.ptr, dw.ptr, T * HC, td, HC, 1e-6f, dn_r.ptr) != 0 ||
              loom_dev_get_ext_qwen4()->hc_inject_rmsnorm_plus1_mxfp8_bf16(stream, ds.ptr, d_inj.ptr, INJS, dw.ptr, T, HC, td, 1e-6f, dr_f.ptr, dn_f.ptr, nullptr, nullptr) != 0 ||
              loom_cuda_memcpy_d2h(stream, or_r.data(), dr_r.ptr, or_r.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, or_f.data(), dr_f.ptr, or_f.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, on_r.data(), dn_r.ptr, on_r.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, on_f.data(), dn_f.ptr, on_f.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [21k] Metal fused hc_inject+rmsnorm D=%d exec\n", td);
            return 1;
          }
          if (or_r != or_f || on_r != on_f) {
            std::fprintf(stderr, "FAIL [21k] Metal fused hc_inject+rmsnorm D=%d bit mismatch!\n", td);
            ++g_fail;
          }
        }
      }

      /* 21k-B: split_gdn_conv1d_k4_pooled_bf16 vs split_gdn_in + causal_conv1d_batched (0-ULP!). */
      constexpr int32_t CD = 64, VD = 32, HV = 8, ROW_W = CD + VD + 2 * HV, K = 4, SLOTS = 2;
      std::vector<uint16_t> h_fused(T * ROW_W), h_cw(CD * K), h_pool0(SLOTS * CD * (K - 1));
      for (size_t i = 0; i < h_fused.size(); ++i) h_fused[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.09f * i));
      for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = f32_to_bf16_rn_host(0.2f * std::cos(0.13f * i));
      for (size_t i = 0; i < h_pool0.size(); ++i) h_pool0[i] = f32_to_bf16_rn_host(0.15f * std::sin(0.07f * i + 1.0f));
      const int32_t h_in_slot = 0, h_out_slot = 1, h_cu[2] = {0, T};
      DevBuf d_fus, d_cw, d_p_ref, d_p_fus, d_in_s, d_out_s, d_cu;
      DevBuf d_qkv_r, d_qkv_f, d_conv_r, d_conv_f, d_z_r, d_z_f, d_b_r, d_b_f, d_a_r, d_a_f;
      d_fus.upload(h_fused.data(), h_fused.size() * 2);
      d_cw.upload(h_cw.data(), h_cw.size() * 2);
      d_p_ref.upload(h_pool0.data(), h_pool0.size() * 2);
      d_p_fus.upload(h_pool0.data(), h_pool0.size() * 2);
      d_in_s.upload(&h_in_slot, 4);
      d_out_s.upload(&h_out_slot, 4);
      d_cu.upload(h_cu, 8);
      d_qkv_r.alloc(T * CD * 2); d_qkv_f.alloc(T * CD * 2);
      d_conv_r.alloc(T * CD * 2); d_conv_f.alloc(T * CD * 2);
      d_z_r.alloc(T * VD * 2); d_z_f.alloc(T * VD * 2);
      d_b_r.alloc(T * HV * 2); d_b_f.alloc(T * HV * 2);
      d_a_r.alloc(T * HV * 2); d_a_f.alloc(T * HV * 2);
      if (loom_dev_get_ext_qwen4()->split_gdn_in_bf16(stream, d_fus.ptr, T, CD, VD, HV, d_qkv_r.ptr, d_z_r.ptr, d_b_r.ptr, d_a_r.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->causal_conv1d_batched_bf16(stream, d_qkv_r.ptr, d_cw.ptr, d_p_ref.ptr, static_cast<const int32_t*>(d_in_s.ptr), static_cast<const int32_t*>(d_out_s.ptr), static_cast<const int32_t*>(d_cu.ptr), 1, CD, K, 1, 1, d_conv_r.ptr) != 0 ||
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->split_gdn_conv1d_k4_pooled_bf16, stream, LoomSplitGdnConvDesc{.fused_bf16 = d_fus.ptr, .conv_weight_bf16 = d_cw.ptr, .conv_state_bf16 = d_p_fus.ptr, .state_in_slots = static_cast<const int32_t*>(d_in_s.ptr), .state_out_slots = static_cast<const int32_t*>(d_out_s.ptr), .cu_tokens = static_cast<const int32_t*>(d_cu.ptr), .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = HV, .apply_silu = 1, .qkv_save_opt = d_qkv_f.ptr, .qkv_conv_out_bf16 = d_conv_f.ptr, .z_out_bf16 = d_z_f.ptr, .b_out_bf16 = d_b_f.ptr, .a_out_bf16 = d_a_f.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled exec\n");
        return 1;
      }
      std::vector<uint16_t> vr(T * CD), vf(T * CD), pr(h_pool0.size()), pf(h_pool0.size()), zr(T * VD), zf(T * VD);
      std::vector<uint16_t> qr(T * CD), qf(T * CD), br(T * HV), bf(T * HV), ar(T * HV), af(T * HV);
      if (loom_cuda_memcpy_d2h(stream, vr.data(), d_conv_r.ptr, vr.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, vf.data(), d_conv_f.ptr, vf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, pr.data(), d_p_ref.ptr, pr.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, pf.data(), d_p_fus.ptr, pf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, zr.data(), d_z_r.ptr, zr.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, zf.data(), d_z_f.ptr, zf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, qr.data(), d_qkv_r.ptr, qr.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, qf.data(), d_qkv_f.ptr, qf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, br.data(), d_b_r.ptr, br.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, bf.data(), d_b_f.ptr, bf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, ar.data(), d_a_r.ptr, ar.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, af.data(), d_a_f.ptr, af.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      if (vr != vf || pr != pf || zr != zf || qr != qf || br != bf || ar != af) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled bit mismatch!\n");
        ++g_fail;
      }
      /* Also verify qkv_save_opt == nullptr path (has_save=0) under MTL_DEBUG_LAYER=1 / CUDA! */
      d_p_fus.upload(h_pool0.data(), h_pool0.size() * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->split_gdn_conv1d_k4_pooled_bf16, stream, LoomSplitGdnConvDesc{.fused_bf16 = d_fus.ptr, .conv_weight_bf16 = d_cw.ptr, .conv_state_bf16 = d_p_fus.ptr, .state_in_slots = static_cast<const int32_t*>(d_in_s.ptr), .state_out_slots = static_cast<const int32_t*>(d_out_s.ptr), .cu_tokens = static_cast<const int32_t*>(d_cu.ptr), .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = HV, .apply_silu = 1, .qkv_save_opt = nullptr, .qkv_conv_out_bf16 = d_conv_f.ptr, .z_out_bf16 = d_z_f.ptr, .b_out_bf16 = d_b_f.ptr, .a_out_bf16 = d_a_f.ptr}) != 0 ||
          loom_cuda_memcpy_d2h(stream, vf.data(), d_conv_f.ptr, vf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, pf.data(), d_p_fus.ptr, pf.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled null-save exec\n");
        return 1;
      }
      if (vr != vf || pr != pf) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled null-save bit mismatch!\n");
        ++g_fail;
      }
    }

    /* 21l. Official DFlash2 HD=128 kernels: dflash_qkv_prep_ring_bf16 (plain & +1, ring & linear) +
     *      gqa_attn_dflash_ring_ex_bf16 (D=128, causal=0/1, SWA ring wrap, graph kv_len=0)! */
    {
      constexpr int32_t T = 8, Hq = 16, Hkv = 2, HD = 128, ROT = 128, RING = 32, SWA = 12;
      constexpr int32_t Q_DIM = Hq * HD, KV_DIM = Hkv * HD, QKV_DIM = Q_DIM + 2 * KV_DIM;
      constexpr float THETA = 10000000.0f, EPS = 1e-6f;
      const float SCALE = 1.0f / std::sqrt(static_cast<float>(HD));
      const int32_t pos_start = 28; /* Wraps around RING=32 with zero active-window overwrite! */
      std::vector<int32_t> h_pos(T);
      for (int32_t t = 0; t < T; ++t) h_pos[t] = pos_start + t;
      std::vector<uint16_t> h_fused(T * QKV_DIM), h_qn(HD), h_kn(HD);
      for (size_t i = 0; i < h_fused.size(); ++i) h_fused[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.037f * i + 0.1f));
      for (int32_t d = 0; d < HD; ++d) {
        h_qn[d] = f32_to_bf16_rn_host(1.2f + 0.3f * std::cos(0.11f * d));
        h_kn[d] = f32_to_bf16_rn_host(0.9f + 0.25f * std::sin(0.17f * d));
      }
      DevBuf d_fused, d_qn, d_kn, d_pos, d_q_fus, d_q_ref, d_k_ring, d_v_ring, d_k_ref, d_v_ref;
      d_fused.upload(h_fused.data(), h_fused.size() * 2);
      d_qn.upload(h_qn.data(), h_qn.size() * 2);
      d_kn.upload(h_kn.data(), h_kn.size() * 2);
      d_pos.upload(h_pos.data(), h_pos.size() * 4);
      d_q_fus.alloc(T * Q_DIM * 2);
      d_q_ref.alloc(T * Q_DIM * 2);
      std::vector<uint16_t> h_kv_init(RING * KV_DIM);
      for (size_t i = 0; i < h_kv_init.size(); ++i) h_kv_init[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.053f * i));

      for (int32_t plus1 : {0, 1}) {
        d_k_ring.upload(h_kv_init.data(), h_kv_init.size() * 2);
        d_v_ring.upload(h_kv_init.data(), h_kv_init.size() * 2);
        d_k_ref.upload(h_kv_init.data(), h_kv_init.size() * 2);
        d_v_ref.upload(h_kv_init.data(), h_kv_init.size() * 2);
        DevBuf d_k_tmp;
        d_k_tmp.alloc(T * KV_DIM * 2);
        if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->dflash_qkv_prep_ring_bf16, stream, LoomQkvPrepDesc{.fused_bf16 = d_fused.ptr, .q_norm_w_bf16 = d_qn.ptr, .k_norm_w_bf16 = d_kn.ptr, .pos_dev = static_cast<const int32_t*>(d_pos.ptr), .num_tokens = T, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .rotary_dim = ROT, .ring_cap = RING, .norm_plus_one = plus1, .rope_theta = THETA, .eps = EPS, .q_out_bf16 = d_q_fus.ptr, .k_out_bf16 = d_k_ring.ptr, .v_out_bf16 = d_v_ring.ptr}) != 0 ||
            loom_cuda_copy_strided_bf16(stream, d_fused.ptr, QKV_DIM, 0, d_q_ref.ptr, Q_DIM, 0, T, Q_DIM) != 0 ||
            loom_cuda_copy_strided_bf16(stream, d_fused.ptr, QKV_DIM, Q_DIM, d_k_tmp.ptr, KV_DIM, 0, T, KV_DIM) != 0 ||
            loom_dev_get_ext_qwen4()->scatter_rows_ring_bf16(stream, d_fused.ptr, QKV_DIM, Q_DIM + KV_DIM, d_v_ref.ptr, KV_DIM, static_cast<const int32_t*>(d_pos.ptr), T, KV_DIM, RING) != 0 ||
            (plus1 ? loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, d_q_ref.ptr, d_qn.ptr, T * Hq, HD, 1, EPS, d_q_ref.ptr)
                   : loom_cuda_rmsnorm_bf16(stream, d_q_ref.ptr, d_qn.ptr, T * Hq, HD, EPS, d_q_ref.ptr)) != 0 ||
            (plus1 ? loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, d_k_tmp.ptr, d_kn.ptr, T * Hkv, HD, 1, EPS, d_k_tmp.ptr)
                   : loom_cuda_rmsnorm_bf16(stream, d_k_tmp.ptr, d_kn.ptr, T * Hkv, HD, EPS, d_k_tmp.ptr)) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, d_q_ref.ptr, static_cast<const int32_t*>(d_pos.ptr), T, Hq, HD, ROT, THETA) != 0 ||
            loom_dev_get_ext_qwen4()->rope_neox_partial_bf16(stream, d_k_tmp.ptr, static_cast<const int32_t*>(d_pos.ptr), T, Hkv, HD, ROT, THETA) != 0 ||
            loom_dev_get_ext_qwen4()->scatter_rows_ring_bf16(stream, d_k_tmp.ptr, KV_DIM, 0, d_k_ref.ptr, KV_DIM, static_cast<const int32_t*>(d_pos.ptr), T, KV_DIM, RING) != 0) {
          std::fprintf(stderr, "FAIL [21l-A] dflash_qkv_prep_ring_bf16 exec (plus1=%d)\n", plus1);
          return 1;
        }
        std::vector<uint16_t> qf(T * Q_DIM), qr(T * Q_DIM), kf(RING * KV_DIM), kr(RING * KV_DIM), vf(RING * KV_DIM), vr(RING * KV_DIM);
        if (loom_cuda_memcpy_d2h(stream, qf.data(), d_q_fus.ptr, qf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, qr.data(), d_q_ref.ptr, qr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, kf.data(), d_k_ring.ptr, kf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, kr.data(), d_k_ref.ptr, kr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, vf.data(), d_v_ring.ptr, vf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, vr.data(), d_v_ref.ptr, vr.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        for (size_t i = 0; i < qf.size(); ++i) {
          check_close("21l_qkv_prep_q", bf16_to_f32_host(qf[i]), bf16_to_f32_host(qr[i]), 2e-2f);
        }
        for (size_t i = 0; i < kf.size(); ++i) {
          check_close("21l_qkv_prep_k", bf16_to_f32_host(kf[i]), bf16_to_f32_host(kr[i]), 2e-2f);
          if (vf[i] != vr[i]) {
            std::fprintf(stderr, "FAIL [21l-A] V ring mismatch plus1=%d i=%zu\n", plus1, i);
            ++g_fail;
            break;
          }
        }
      }

      /* 21l-B: gqa_attn_dflash_ring_ex_bf16 (HD=128, causal=0 & causal=1, graph kv_len=0 == explicit kv_len) vs FP64! */
      std::vector<uint16_t> h_q(T * Q_DIM), h_k(RING * KV_DIM), h_v(RING * KV_DIM);
      if (loom_cuda_memcpy_d2h(stream, h_q.data(), d_q_fus.ptr, h_q.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_k.data(), d_k_ring.ptr, h_k.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_v.data(), d_v_ring.ptr, h_v.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      DevBuf d_out_exp, d_out_g;
      d_out_exp.alloc(T * Q_DIM * 2);
      d_out_g.alloc(T * Q_DIM * 2);
      const int32_t kv_len = pos_start + T;
      for (int32_t causal : {0, 1}) {
        if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_ring_ex_bf16, stream, LoomGqaAttnDesc{.q_bf16 = d_q_fus.ptr, .k_cache = d_k_ring.ptr, .v_cache = d_v_ring.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos.ptr), .num_q_tokens = T, .kv_len = kv_len, .kv_ring_cap = RING, .swa_window = SWA, .is_causal = causal, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = SCALE, .out_bf16 = d_out_exp.ptr}) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_dflash_ring_ex_bf16, stream, LoomGqaAttnDesc{.q_bf16 = d_q_fus.ptr, .k_cache = d_k_ring.ptr, .v_cache = d_v_ring.ptr, .q_positions_dev = static_cast<const int32_t*>(d_pos.ptr), .num_q_tokens = T, .kv_len = /*kv_len=*/0, .kv_ring_cap = RING, .swa_window = SWA, .is_causal = causal, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = HD, .attn_scale = SCALE, .out_bf16 = d_out_g.ptr}) != 0) {
          std::fprintf(stderr, "FAIL [21l-B] gqa_attn_dflash_ring_ex_bf16 exec (causal=%d)\n", causal);
          return 1;
        }
        std::vector<uint16_t> h_oe(T * Q_DIM), h_og(T * Q_DIM);
        if (loom_cuda_memcpy_d2h(stream, h_oe.data(), d_out_exp.ptr, h_oe.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, h_og.data(), d_out_g.ptr, h_og.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        if (h_oe != h_og) {
          std::fprintf(stderr, "FAIL [21l-B] graph kv_len=0 vs explicit kv_len bit mismatch (causal=%d)\n", causal);
          ++g_fail;
        }
        const int32_t gsz = Hq / Hkv;
        for (int32_t t = 0; t < T; ++t) {
          const int32_t qp = h_pos[t];
          const int32_t kp_beg = (qp > SWA) ? (qp - SWA) : 0;
          const int32_t kp_end = causal ? std::min<int32_t>(kv_len, qp + 1) : kv_len;
          for (int32_t hq = 0; hq < Hq; ++hq) {
            const int32_t hkv = hq / gsz;
            std::vector<double> scores(static_cast<size_t>(kp_end - kp_beg), 0.0);
            double max_s = -1e30;
            for (int32_t kp = kp_beg; kp < kp_end; ++kp) {
              const int32_t slot = kp & (RING - 1);
              double s = 0.0;
              for (int32_t d = 0; d < HD; ++d) {
                s += static_cast<double>(bf16_to_f32_host(h_q[(t * Hq + hq) * HD + d])) *
                     static_cast<double>(bf16_to_f32_host(h_k[(slot * Hkv + hkv) * HD + d]));
              }
              s *= static_cast<double>(SCALE);
              scores[static_cast<size_t>(kp - kp_beg)] = s;
              if (s > max_s) max_s = s;
            }
            double sum_w = 0.0;
            for (double& s : scores) { s = std::exp(s - max_s); sum_w += s; }
            for (int32_t d = 0; d < HD; ++d) {
              double acc = 0.0;
              for (int32_t kp = kp_beg; kp < kp_end; ++kp) {
                const int32_t slot = kp & (RING - 1);
                acc += scores[static_cast<size_t>(kp - kp_beg)] *
                       static_cast<double>(bf16_to_f32_host(h_v[(slot * Hkv + hkv) * HD + d]));
              }
              const float ref = static_cast<float>(acc / sum_w);
              const float got = bf16_to_f32_host(h_oe[(t * Hq + hq) * HD + d]);
              check_close(causal ? "21l_dflash_gqa_d128_causal" : "21l_dflash_gqa_d128_bidir", got, ref, 1.5e-2f);
            }
          }
        }
      }
    }
  }

  /* 21m. Unit Tests: SwiGLU split, DFlash grouped conv add (CUDA + Metal), and
   *      CUDA Native BF16 Register-Direct TC GEMMs, SplitK16 HC up_mix, and BF16-only HC inject+RMSNorm (+1) 0-ULP! */
  {
    /* 21m-A: loom_dev_swiglu_split_bf16 & loom_dev_dflash_grouped_conv_add_bf16 (runs on BOTH CUDA & Metal!). */
    {
      constexpr int32_t T = 8, I = 192;
      std::vector<uint16_t> h_gu(T * 2 * I), h_out(T * I);
      for (size_t i = 0; i < h_gu.size(); ++i) h_gu[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.023f * i + 0.1f));
      DevBuf d_gu, d_out;
      d_gu.upload(h_gu.data(), h_gu.size() * 2);
      d_out.alloc(h_out.size() * 2);
      if (loom_dev_get_ext_qwen4()->swiglu_split_bf16(stream, d_gu.ptr, T, I, d_out.ptr) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_out.data(), d_out.ptr, h_out.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21m-A] swiglu_split_bf16 exec\n");
        return 1;
      }
      for (int32_t t = 0; t < T; ++t) {
        for (int32_t i = 0; i < I; ++i) {
          const float g = bf16_to_f32_host(h_gu[t * 2 * I + i]);
          const float u = bf16_to_f32_host(h_gu[t * 2 * I + I + i]);
          const float ref = bf16_to_f32_host(f32_to_bf16_rn_host((g / (1.0f + std::exp(-g))) * u));
          check_close("21m_swiglu_split", bf16_to_f32_host(h_out[t * I + i]), ref, 2e-2f);
        }
      }
    }
    {
      constexpr int32_t T = 8, D = 256, BLK = 8, TAPS = 2, GRP = 16;
      const int32_t NG = D / GRP;
      std::vector<uint16_t> h_x(T * D), h_res(T * D), h_delta(T * 2 * TAPS * NG), h_base(2 * TAPS * D);
      for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.017f * i));
      for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = f32_to_bf16_rn_host(0.45f * std::cos(0.031f * i));
      for (size_t i = 0; i < h_delta.size(); ++i) h_delta[i] = f32_to_bf16_rn_host(0.15f * std::sin(0.043f * i));
      for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = f32_to_bf16_rn_host(0.5f + 0.1f * std::cos(0.029f * i));
      DevBuf d_x, d_delta, d_base, d_conv, d_res_ref, d_res_fus;
      d_x.upload(h_x.data(), h_x.size() * 2);
      d_delta.upload(h_delta.data(), h_delta.size() * 2);
      d_base.upload(h_base.data(), h_base.size() * 2);
      d_conv.alloc(h_x.size() * 2);
      d_res_ref.upload(h_res.data(), h_res.size() * 2);
      d_res_fus.upload(h_res.data(), h_res.size() * 2);
      if (loom_dev_get_ext_qwen4()->dflash_grouped_conv_bf16(stream, d_x.ptr, d_delta.ptr, d_base.ptr, T, D, BLK, TAPS, GRP, 1, d_conv.ptr) != 0 ||
          loom_cuda_add_bf16(stream, d_res_ref.ptr, d_conv.ptr, static_cast<int64_t>(T) * D, d_res_ref.ptr) != 0 ||
          loom_dev_get_ext_qwen4()->dflash_grouped_conv_add_bf16(stream, d_x.ptr, d_delta.ptr, d_base.ptr, T, D, BLK, TAPS, GRP, 1, d_res_fus.ptr) != 0) {
        std::fprintf(stderr, "FAIL [21m-A] dflash_grouped_conv_add_bf16 exec\n");
        return 1;
      }
      std::vector<uint16_t> o_ref(T * D), o_fus(T * D);
      if (loom_cuda_memcpy_d2h(stream, o_ref.data(), d_res_ref.ptr, o_ref.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_fus.data(), d_res_fus.ptr, o_fus.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      if (o_fus != o_ref) {
        std::fprintf(stderr, "FAIL [21m-A] dflash_grouped_conv_add_bf16 bit mismatch vs unfused!\n");
        ++g_fail;
      }
    }

    /* 21m-B: CUDA Native BF16 TC RegDirect GEMM (all dispatch buckets + 0-ULP M=1 vs M=3/7/8 invariance,
     *        alpha/beta/bias, cold-stream CUDA-Graph capture parity, >8 concurrent streams),
     *        SplitK16 HC down + RegDirect HC up_mix (0-ULP T=1 vs T=8 & T=10), and pure-BF16 HC inject + RMSNorm(+1). */
    if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
      struct GemmCase { const char* name; int32_t N; int32_t K; bool f32out; };
      const GemmCase cases[] = {
          {"tc_smallk_reg2", 256, 128, false},
          {"tc_router_gsk8", 256, 2048, true},
          {"tc_hc_down_gsk16", 260, 4096, false},
          {"tc_shared_gu_gsk8", 1025, 2048, false},
          {"tc_out_proj_gsk4", 2048, 4096, false},
          {"tc_dflash_qkv_gsk4", 2560, 2048, false},
          {"tc_shared_dn_reg4", 2048, 512, false},
          {"tc_in_proj_stream4", 4112, 2048, false},
      };
      for (const auto& tc : cases) {
        constexpr int32_t M8 = 8;
        std::vector<uint16_t> ha(static_cast<size_t>(M8) * tc.K), hb(static_cast<size_t>(tc.N) * tc.K);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.12f * std::sin(0.011f * i + 0.2f));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16_rn_host(0.12f * std::cos(0.007f * i + 0.1f));
        DevBuf da, db, d1, d3, d7, d8;
        da.upload(ha.data(), ha.size() * 2);
        db.upload(hb.data(), hb.size() * 2);
        const size_t elem_b = tc.f32out ? 4u : 2u;
        d1.alloc(static_cast<size_t>(tc.N) * elem_b);
        d3.alloc(static_cast<size_t>(3) * tc.N * elem_b);
        d7.alloc(static_cast<size_t>(7) * tc.N * elem_b);
        d8.alloc(static_cast<size_t>(M8) * tc.N * elem_b);
        auto run_m = [&](int32_t mm, void* dst) -> int32_t {
          return tc.f32out
                     ? loom_cuda_gemm_bf16_f32out(stream, da.ptr, db.ptr, mm, tc.N, tc.K, 1.0f, 0.0f, static_cast<float*>(dst))
                     : loom_cuda_gemm_bf16(stream, da.ptr, db.ptr, nullptr, mm, tc.N, tc.K, 1.0f, 0.0f, dst);
        };
        if (run_m(1, d1.ptr) != 0 || run_m(3, d3.ptr) != 0 || run_m(7, d7.ptr) != 0 || run_m(M8, d8.ptr) != 0) {
          std::fprintf(stderr, "FAIL [21m-B] %s exec\n", tc.name);
          return 1;
        }
        std::vector<uint8_t> h1(static_cast<size_t>(tc.N) * elem_b), h3(static_cast<size_t>(3) * tc.N * elem_b);
        std::vector<uint8_t> h7(static_cast<size_t>(7) * tc.N * elem_b), h8(static_cast<size_t>(M8) * tc.N * elem_b);
        if (loom_cuda_memcpy_d2h(stream, h1.data(), d1.ptr, h1.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, h3.data(), d3.ptr, h3.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, h7.data(), d7.ptr, h7.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, h8.data(), d8.ptr, h8.size()) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        /* Strict 0-ULP bit-for-bit identity across M=1, M=3, M=7, and M=8! */
        if (std::memcmp(h1.data(), h8.data(), h1.size()) != 0 ||
            std::memcmp(h3.data(), h8.data(), h3.size()) != 0 ||
            std::memcmp(h7.data(), h8.data(), h7.size()) != 0) {
          std::fprintf(stderr, "FAIL [21m-B] %s 0-ULP M=1/3/7 vs M=8 mismatch!\n", tc.name);
          ++g_fail;
        }
        /* Spot-check CPU FP32 reference across rows and tokens. */
        for (int32_t m : {0, 3, 7}) {
          for (int32_t n = 0; n < tc.N; n += std::max<int32_t>(1, tc.N / 9)) {
            double ref = 0.0;
            for (int32_t k = 0; k < tc.K; ++k) {
              ref += static_cast<double>(bf16_to_f32_host(ha[static_cast<size_t>(m) * tc.K + k])) *
                     static_cast<double>(bf16_to_f32_host(hb[static_cast<size_t>(n) * tc.K + k]));
            }
            const float got = tc.f32out
                                  ? reinterpret_cast<const float*>(h8.data())[static_cast<size_t>(m) * tc.N + n]
                                  : bf16_to_f32_host(reinterpret_cast<const uint16_t*>(h8.data())[static_cast<size_t>(m) * tc.N + n]);
            check_close(tc.name, got, static_cast<float>(ref), std::max(4e-2f, 0.015f * std::fabs(static_cast<float>(ref))));
          }
        }
      }

      /* 21m-B2: Non-unit alpha, non-zero beta, and bias on both RegDirect and Grid-Split-K paths. */
      {
        struct AbbCase { const char* name; int32_t N; int32_t K; };
        for (const auto& ac : std::vector<AbbCase>{{"abb_reg4", 2048, 512}, {"abb_gsk8", 1025, 2048}}) {
          constexpr int32_t M = 5;
          constexpr float alpha = 0.75f, beta = 0.5f;
          std::vector<uint16_t> ha(M * ac.K), hb(ac.N * ac.K), hbias(ac.N), hc(M * ac.N);
          for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.11f * std::sin(0.013f * i));
          for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16_rn_host(0.11f * std::cos(0.009f * i));
          for (size_t i = 0; i < hbias.size(); ++i) hbias[i] = f32_to_bf16_rn_host(0.25f * std::sin(0.031f * i));
          for (size_t i = 0; i < hc.size(); ++i) hc[i] = f32_to_bf16_rn_host(0.35f * std::cos(0.019f * i));
          DevBuf da, db, dbias, dc;
          da.upload(ha.data(), ha.size() * 2);
          db.upload(hb.data(), hb.size() * 2);
          dbias.upload(hbias.data(), hbias.size() * 2);
          dc.upload(hc.data(), hc.size() * 2);
          if (loom_cuda_gemm_bf16(stream, da.ptr, db.ptr, dbias.ptr, M, ac.N, ac.K, alpha, beta, dc.ptr) != 0) {
            std::fprintf(stderr, "FAIL [21m-B2] %s exec\n", ac.name);
            return 1;
          }
          std::vector<uint16_t> ho(M * ac.N);
          if (loom_cuda_memcpy_d2h(stream, ho.data(), dc.ptr, ho.size() * 2) != 0 || loom_cuda_stream_sync(stream) != 0) {
            return 1;
          }
          for (int32_t m : {0, 2, 4}) {
            for (int32_t n = 0; n < ac.N; n += std::max<int32_t>(1, ac.N / 11)) {
              double dot = 0.0;
              for (int32_t k = 0; k < ac.K; ++k) {
                dot += static_cast<double>(bf16_to_f32_host(ha[static_cast<size_t>(m) * ac.K + k])) *
                       static_cast<double>(bf16_to_f32_host(hb[static_cast<size_t>(n) * ac.K + k]));
              }
              const float ref = alpha * static_cast<float>(dot) + beta * bf16_to_f32_host(hc[static_cast<size_t>(m) * ac.N + n]) +
                                bf16_to_f32_host(hbias[n]);
              check_close(ac.name, bf16_to_f32_host(ho[static_cast<size_t>(m) * ac.N + n]), ref,
                          std::max(5e-2f, 0.02f * std::fabs(ref)));
            }
          }
        }
      }

      /* 21m-B3: Cold-stream CUDA Graph capture BEFORE eager warmup + >8 concurrent streams (Bf16SplitkScratch safety). */
      {
        constexpr int32_t M = 7, N = 1025, K = 2048;
        std::vector<uint16_t> ha(M * K), hb(N * K);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16_rn_host(0.13f * std::sin(0.017f * i));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16_rn_host(0.13f * std::cos(0.011f * i));
        DevBuf da, db, d_eager, d_graph;
        da.upload(ha.data(), ha.size() * 2);
        db.upload(hb.data(), hb.size() * 2);
        d_eager.alloc(static_cast<size_t>(M) * N * 2);
        d_graph.alloc(static_cast<size_t>(M) * N * 2);
        if (loom_cuda_gemm_bf16(stream, da.ptr, db.ptr, nullptr, M, N, K, 1.0f, 0.0f, d_eager.ptr) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        void* cold_stream = nullptr;
        void* gexec = nullptr;
        if (loom_cuda_stream_create(&cold_stream) != 0 || !cold_stream ||
            loom_cuda_graph_begin_capture(cold_stream) != 0 ||
            loom_cuda_gemm_bf16(cold_stream, da.ptr, db.ptr, nullptr, M, N, K, 1.0f, 0.0f, d_graph.ptr) != 0 ||
            loom_cuda_graph_end_capture(cold_stream, &gexec) != 0 || !gexec ||
            loom_cuda_graph_launch(gexec, cold_stream) != 0 ||
            loom_cuda_stream_sync(cold_stream) != 0) {
          std::fprintf(stderr, "FAIL [21m-B3] cold-stream graph capture failed!\n");
          if (gexec) loom_cuda_graph_destroy(gexec);
          if (cold_stream) loom_cuda_stream_destroy(cold_stream);
          return 1;
        }
        loom_cuda_graph_destroy(gexec);
        loom_cuda_stream_destroy(cold_stream);
        std::vector<uint16_t> he(M * N), hg(M * N);
        if (loom_cuda_memcpy_d2h(stream, he.data(), d_eager.ptr, he.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hg.data(), d_graph.ptr, hg.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        if (he != hg) {
          std::fprintf(stderr, "FAIL [21m-B3] cold-stream CUDA Graph vs eager GSK 0-ULP mismatch!\n");
          ++g_fail;
        }
        /* >8 concurrent streams exercising independent Bf16SplitkScratch slots (no slot-0 stealing!). */
        constexpr int kNumStreams = 10;
        std::vector<void*> streams(kNumStreams, nullptr);
        std::vector<DevBuf> douts(kNumStreams);
        for (int s = 0; s < kNumStreams; ++s) {
          if (loom_cuda_stream_create(&streams[s]) != 0 || !streams[s]) return 1;
          douts[s].alloc(static_cast<size_t>(M) * N * 2);
        }
        for (int s = 0; s < kNumStreams; ++s) {
          if (loom_cuda_gemm_bf16(streams[s], da.ptr, db.ptr, nullptr, M, N, K, 1.0f, 0.0f, douts[s].ptr) != 0) {
            return 1;
          }
        }
        for (int s = 0; s < kNumStreams; ++s) {
          std::vector<uint16_t> hs(M * N);
          if (loom_cuda_stream_sync(streams[s]) != 0 ||
              loom_cuda_memcpy_d2h(streams[s], hs.data(), douts[s].ptr, hs.size() * 2) != 0 ||
              loom_cuda_stream_sync(streams[s]) != 0) {
            return 1;
          }
          if (hs != he) {
            std::fprintf(stderr, "FAIL [21m-B3] concurrent stream %d GSK mismatch!\n", s);
            ++g_fail;
          }
          loom_cuda_stream_destroy(streams[s]);
        }
      }

      /* 21m-C: SplitK16 HC down + Wave-Balanced RegDirect HC up_mix (0-ULP T=1 vs T=8 & T=10 + unfused!). */
      {
        constexpr int32_t T10 = 10, T8 = 8, HC = 4, D = 2048, LR = 256, RN = LR + HC;
        std::vector<uint16_t> h_hn(T10 * HC * D), h_dnw(RN * HC * D), h_upw(HC * D * LR);
        for (size_t i = 0; i < h_hn.size(); ++i) h_hn[i] = f32_to_bf16_rn_host(0.15f * std::sin(0.013f * i));
        for (size_t i = 0; i < h_dnw.size(); ++i) h_dnw[i] = f32_to_bf16_rn_host(0.05f * std::cos(0.009f * i));
        for (size_t i = 0; i < h_upw.size(); ++i) h_upw[i] = f32_to_bf16_rn_host(0.12f * std::sin(0.017f * i));
        DevBuf d_hn, d_dnw, d_upw, d_p16, d_ds, d_o1, d_o8, d_o10, d_inj1, d_inj8, d_inj10, d_dn8, d_oref;
        d_hn.upload(h_hn.data(), h_hn.size() * 2);
        d_dnw.upload(h_dnw.data(), h_dnw.size() * 2);
        d_upw.upload(h_upw.data(), h_upw.size() * 2);
        d_p16.alloc(16ULL * T10 * RN * sizeof(float));
        d_ds.alloc(static_cast<size_t>(T10) * LR * 2);
        d_o1.alloc(static_cast<size_t>(D) * 2);
        d_o8.alloc(static_cast<size_t>(T8) * D * 2);
        d_o10.alloc(static_cast<size_t>(T10) * D * 2);
        d_inj1.alloc(static_cast<size_t>(HC) * 2);
        d_inj8.alloc(static_cast<size_t>(T8) * HC * 2);
        d_inj10.alloc(static_cast<size_t>(T10) * HC * 2);
        d_dn8.alloc(static_cast<size_t>(T8) * RN * 2);
        d_oref.alloc(static_cast<size_t>(T8) * D * 2);
        if ((loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial ? loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial(stream, d_hn.ptr, d_dnw.ptr, 1, RN, HC * D, static_cast<float*>(d_p16.ptr)) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16 ? loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16(stream, d_hn.ptr, static_cast<const float*>(d_p16.ptr), RN, d_upw.ptr, 1, HC, D, LR, d_ds.ptr, d_o1.ptr, d_inj1.ptr) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial ? loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial(stream, d_hn.ptr, d_dnw.ptr, T8, RN, HC * D, static_cast<float*>(d_p16.ptr)) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16 ? loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16(stream, d_hn.ptr, static_cast<const float*>(d_p16.ptr), RN, d_upw.ptr, T8, HC, D, LR, d_ds.ptr, d_o8.ptr, d_inj8.ptr) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial ? loom_dev_get_ext_qwen4()->gemm_bf16_grid_splitk16_partial(stream, d_hn.ptr, d_dnw.ptr, T10, RN, HC * D, static_cast<float*>(d_p16.ptr)) : -1) != 0 ||
            (loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16 ? loom_dev_get_ext_qwen4()->hc_up_mix_bf16_splitk16(stream, d_hn.ptr, static_cast<const float*>(d_p16.ptr), RN, d_upw.ptr, T10, HC, D, LR, d_ds.ptr, d_o10.ptr, d_inj10.ptr) : -1) != 0 ||
            loom_cuda_gemm_bf16(stream, d_hn.ptr, d_dnw.ptr, nullptr, T8, RN, HC * D, 1.0f, 0.0f, d_dn8.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->hc_up_mix_bf16(stream, d_hn.ptr, d_dn8.ptr, RN, d_upw.ptr, T8, HC, D, LR, d_oref.ptr) != 0) {
          std::fprintf(stderr, "FAIL [21m-C] splitk16 hc_up_mix exec\n");
          return 1;
        }
        std::vector<uint16_t> ho1(D), ho8(T8 * D), ho10(T10 * D), horef(T8 * D), hinj1(HC), hinj8(T8 * HC), hinj10(T10 * HC);
        if (loom_cuda_memcpy_d2h(stream, ho1.data(), d_o1.ptr, ho1.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, ho8.data(), d_o8.ptr, ho8.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, ho10.data(), d_o10.ptr, ho10.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, horef.data(), d_oref.ptr, horef.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hinj1.data(), d_inj1.ptr, hinj1.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hinj8.data(), d_inj8.ptr, hinj8.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hinj10.data(), d_inj10.ptr, hinj10.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        if (std::memcmp(ho1.data(), ho8.data(), D * 2) != 0 || std::memcmp(hinj1.data(), hinj8.data(), HC * 2) != 0 ||
            std::memcmp(ho8.data(), ho10.data(), T8 * D * 2) != 0 || std::memcmp(hinj8.data(), hinj10.data(), T8 * HC * 2) != 0) {
          std::fprintf(stderr, "FAIL [21m-C] splitk16 hc_up_mix 0-ULP T=1 vs T=8 vs T=10 mismatch!\n");
          ++g_fail;
        }
        if (ho8 != horef) {
          std::fprintf(stderr, "FAIL [21m-C] splitk16 fused vs unfused hc_up_mix bit mismatch!\n");
          ++g_fail;
        }
      }

      /* 21m-D: Pure-BF16 (out_fp8 == nullptr) HC inject (+ shared + MoE partial) + RMSNorm(+1) bit-exactness vs unfused! */
      {
        constexpr int32_t T = 8, HC = 4, D = 2048, K = 8;
        std::vector<uint16_t> h_sub(T * D), h_sh(T * D), h_sc(T), h_inj(T * HC), h_nw(HC * D), h_in(T * HC * D);
        std::vector<float> h_part(T * K * D);
        std::vector<int32_t> h_tids(T * K);
        for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = f32_to_bf16_rn_host(0.25f * std::cos(0.023f * i));
        for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.37f * i));
        for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = f32_to_bf16_rn_host(0.4f * std::cos(0.11f * i));
        for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = f32_to_bf16_rn_host(0.2f * std::sin(0.013f * i));
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = f32_to_bf16_rn_host(0.5f * std::cos(0.007f * i));
        for (int32_t t = 0; t < T; ++t) {
          for (int32_t k = 0; k < K; ++k) {
            h_tids[t * K + k] = (k == 5 && (t & 1)) ? -1 : (t * 7 + k);
            for (int32_t d = 0; d < D; ++d) {
              h_part[(t * K + k) * D + d] = 0.08f * std::sin(0.019f * ((t * K + k) * D + d));
            }
          }
          for (int32_t d = 0; d < D; ++d) {
            float s = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
              if (h_tids[t * K + k] >= 0) s += h_part[(t * K + k) * D + d];
            }
            h_sub[t * D + d] = f32_to_bf16_rn_host(s);
          }
        }
        DevBuf d_sub, d_part, d_tids, d_sh, d_sc, d_inj, d_nw;
        DevBuf d_h_fus, d_h_ref, d_hn_fus, d_hn_ref, d_h_shf, d_h_shr, d_h_pf, d_hn_shf, d_hn_shr, d_hn_pf;
        d_sub.upload(h_sub.data(), h_sub.size() * 2);
        d_part.upload(h_part.data(), h_part.size() * sizeof(float));
        d_tids.upload(h_tids.data(), h_tids.size() * sizeof(int32_t));
        d_sh.upload(h_sh.data(), h_sh.size() * 2);
        d_sc.upload(h_sc.data(), h_sc.size() * 2);
        d_inj.upload(h_inj.data(), h_inj.size() * 2);
        d_nw.upload(h_nw.data(), h_nw.size() * 2);
        d_h_fus.upload(h_in.data(), h_in.size() * 2);
        d_h_ref.upload(h_in.data(), h_in.size() * 2);
        d_h_shf.upload(h_in.data(), h_in.size() * 2);
        d_h_shr.upload(h_in.data(), h_in.size() * 2);
        d_h_pf.upload(h_in.data(), h_in.size() * 2);
        d_hn_fus.alloc(h_in.size() * 2);
        d_hn_ref.alloc(h_in.size() * 2);
        d_hn_shf.alloc(h_in.size() * 2);
        d_hn_shr.alloc(h_in.size() * 2);
        d_hn_pf.alloc(h_in.size() * 2);
        if (loom_dev_get_ext_qwen4()->hc_inject_rmsnorm_plus1_mxfp8_bf16(stream, d_sub.ptr, d_inj.ptr, HC, d_nw.ptr, T, HC, D, 1e-6f, d_h_fus.ptr, d_hn_fus.ptr, nullptr, nullptr) != 0 ||
            loom_dev_get_ext_qwen4()->hc_inject_strided_bf16(stream, d_sub.ptr, d_inj.ptr, HC, T, HC, D, d_h_ref.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, d_h_ref.ptr, d_nw.ptr, T * HC, D, HC, 1e-6f, d_hn_ref.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(stream, d_sub.ptr, d_sh.ptr, d_sc.ptr, d_inj.ptr, HC, d_nw.ptr, T, HC, D, 1e-6f, d_h_shf.ptr, d_hn_shf.ptr, nullptr, nullptr) != 0 ||
            loom::runtime::call_desc(loom_dev_get_ext_qwen4()->moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, stream, LoomMoePartialHcInjectDesc{.partial_out_f32 = static_cast<const float*>(d_part.ptr), .topk_ids_dev = static_cast<const int32_t*>(d_tids.ptr), .top_k = K, .shared_out_bf16 = d_sh.ptr, .shared_scalar_bf16 = d_sc.ptr, .raw_inj_bf16 = d_inj.ptr, .inj_stride = HC, .norm_weight_bf16 = d_nw.ptr, .num_tokens = T, .hc_count = HC, .hidden_dim = D, .eps = 1e-6f, .inout_h_bf16 = d_h_pf.ptr, .out_hn_bf16 = d_hn_pf.ptr, .out_fp8_u8 = nullptr, .out_ue8m0_u8 = nullptr}) != 0 ||
            loom_dev_get_ext_qwen4()->hc_inject_shared_strided_bf16(stream, d_sub.ptr, d_sh.ptr, d_sc.ptr, d_inj.ptr, HC, T, HC, D, d_h_shr.ptr) != 0 ||
            loom_dev_get_ext_qwen4()->rmsnorm_plus1_bf16(stream, d_h_shr.ptr, d_nw.ptr, T * HC, D, HC, 1e-6f, d_hn_shr.ptr) != 0) {
          std::fprintf(stderr, "FAIL [21m-D] pure-BF16 hc_inject_rmsnorm exec\n");
          return 1;
        }
        std::vector<uint16_t> hf(T * HC * D), hr(T * HC * D), hnf(T * HC * D), hnr(T * HC * D);
        std::vector<uint16_t> hshf(T * HC * D), hshr(T * HC * D), hpf(T * HC * D);
        std::vector<uint16_t> hnshf(T * HC * D), hnshr(T * HC * D), hnpf(T * HC * D);
        if (loom_cuda_memcpy_d2h(stream, hf.data(), d_h_fus.ptr, hf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hr.data(), d_h_ref.ptr, hr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hnf.data(), d_hn_fus.ptr, hnf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hnr.data(), d_hn_ref.ptr, hnr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hshf.data(), d_h_shf.ptr, hshf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hshr.data(), d_h_shr.ptr, hshr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hpf.data(), d_h_pf.ptr, hpf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hnshf.data(), d_hn_shf.ptr, hnshf.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hnshr.data(), d_hn_shr.ptr, hnshr.size() * 2) != 0 ||
            loom_cuda_memcpy_d2h(stream, hnpf.data(), d_hn_pf.ptr, hnpf.size() * 2) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          return 1;
        }
        if (hf != hr || hnf != hnr) {
          std::fprintf(stderr, "FAIL [21m-D] pure-BF16 hc_inject_rmsnorm bit mismatch vs unfused!\n");
          ++g_fail;
        }
        if (hshf != hshr || hnshf != hnshr) {
          std::fprintf(stderr, "FAIL [21m-D] pure-BF16 hc_inject_shared_rmsnorm bit mismatch vs unfused!\n");
          ++g_fail;
        }
        if (hpf != hshr || hnpf != hnshr) {
          std::fprintf(stderr, "FAIL [21m-D] pure-BF16 moe_partial_hc_inject_shared_rmsnorm bit mismatch vs unfused!\n");
          ++g_fail;
        }
      }
    }
  }

  /* 21n-A. Metal partial_out_f32 16B alignment guard: aligned pointer MUST succeed (0), +4B shifted
   *        in-bounds pointer MUST be rejected (-1) cleanly without executing misaligned float4 loads! */
  if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_METAL) {
    constexpr int32_t T = 2, HC = 4, D = 64, K = 2;
    std::vector<float> h_part(static_cast<size_t>(T) * K * D + 4u, 0.125f);
    std::vector<int32_t> h_tids(static_cast<size_t>(T) * K, 0);
    std::vector<uint16_t> h_sh(static_cast<size_t>(T) * D, f32_to_bf16_rn_host(0.25f));
    std::vector<uint16_t> h_sc(static_cast<size_t>(T), f32_to_bf16_rn_host(0.5f));
    std::vector<uint16_t> h_inj(static_cast<size_t>(T) * HC, f32_to_bf16_rn_host(0.3f));
    std::vector<uint16_t> h_nw(static_cast<size_t>(HC) * D, f32_to_bf16_rn_host(0.1f));
    std::vector<uint16_t> h_res(static_cast<size_t>(T) * HC * D, f32_to_bf16_rn_host(0.2f));
    DevBuf d_part, d_tids, d_sh, d_sc, d_inj, d_nw, d_res, d_hn;
    d_part.upload(h_part.data(), h_part.size() * sizeof(float));
    d_tids.upload(h_tids.data(), h_tids.size() * sizeof(int32_t));
    d_sh.upload(h_sh.data(), h_sh.size() * 2);
    d_sc.upload(h_sc.data(), h_sc.size() * 2);
    d_inj.upload(h_inj.data(), h_inj.size() * 2);
    d_nw.upload(h_nw.data(), h_nw.size() * 2);
    d_res.upload(h_res.data(), h_res.size() * 2);
    d_hn.alloc(h_res.size() * 2);
    const int32_t ok_rc = loom::runtime::call_desc(loom_dev_get_ext_qwen4()->moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, stream, LoomMoePartialHcInjectDesc{.partial_out_f32 = static_cast<const float*>(d_part.ptr), .topk_ids_dev = static_cast<const int32_t*>(d_tids.ptr), .top_k = K, .shared_out_bf16 = d_sh.ptr, .shared_scalar_bf16 = d_sc.ptr, .raw_inj_bf16 = d_inj.ptr, .inj_stride = HC, .norm_weight_bf16 = d_nw.ptr, .num_tokens = T, .hc_count = HC, .hidden_dim = D, .eps = 1e-6f, .inout_h_bf16 = d_res.ptr, .out_hn_bf16 = d_hn.ptr, .out_fp8_u8 = nullptr, .out_ue8m0_u8 = nullptr});
    const int32_t mis_rc = loom::runtime::call_desc(loom_dev_get_ext_qwen4()->moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, stream, LoomMoePartialHcInjectDesc{.partial_out_f32 = static_cast<const float*>(d_part.ptr) + 1, .topk_ids_dev = static_cast<const int32_t*>(d_tids.ptr), .top_k = K, .shared_out_bf16 = d_sh.ptr, .shared_scalar_bf16 = d_sc.ptr, .raw_inj_bf16 = d_inj.ptr, .inj_stride = HC, .norm_weight_bf16 = d_nw.ptr, .num_tokens = T, .hc_count = HC, .hidden_dim = D, .eps = 1e-6f, .inout_h_bf16 = d_res.ptr, .out_hn_bf16 = d_hn.ptr, .out_fp8_u8 = nullptr, .out_ue8m0_u8 = nullptr});
    if (ok_rc != 0 || loom_cuda_stream_sync(stream) != 0) {
      std::fprintf(stderr, "FAIL [21n-A] Metal aligned partial_out_f32 failed (rc=%d)!\n", ok_rc);
      ++g_fail;
    } else if (mis_rc == 0) {
      std::fprintf(stderr, "FAIL [21n-A] Metal accepted +4B misaligned in-bounds partial_out_f32!\n");
      ++g_fail;
    } else {
      std::printf("[Test] [21n-A] Metal partial_out 16B alignment guard PASSED (aligned=0, +4B=%d)\n", mis_rc);
    }
  }

  /* 21n-B. Metal NVFP4 MoE uniq_dn_multi (I != 512) wt==0.0f MUST zero partial_out (no stale prior-layer leakage!). */
  if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_METAL) {
    constexpr int32_t T = 4, K = 2, D = 64, I = 128, E = 2;
    const size_t gu_w_b = static_cast<size_t>(I) * (D / 2);
    const size_t gu_sf_b = static_cast<size_t>(I) * (D / 16);
    const size_t dn_w_b = static_cast<size_t>(D) * (I / 2);
    const size_t dn_sf_b = static_cast<size_t>(D) * (I / 16);
    const size_t exp_stride = ((gu_w_b + gu_sf_b + gu_w_b + gu_sf_b + dn_w_b + dn_sf_b) + 255u) & ~size_t(255u);
    std::vector<uint8_t> h_slab(static_cast<size_t>(E) * exp_stride, 0u);
    /* Fill weights with FP4 code 0x22 (+1.0, +1.0) and FP8 scale 0x38 (+1.0) so expert output is strongly non-zero. */
    for (int32_t e = 0; e < E; ++e) {
      uint8_t* base = h_slab.data() + static_cast<size_t>(e) * exp_stride;
      std::memset(base, 0x22, gu_w_b);
      std::memset(base + gu_w_b, 0x38, gu_sf_b);
      std::memset(base + gu_w_b + gu_sf_b, 0x22, gu_w_b);
      std::memset(base + 2 * gu_w_b + gu_sf_b, 0x38, gu_sf_b);
      std::memset(base + 2 * (gu_w_b + gu_sf_b), 0x22, dn_w_b);
      std::memset(base + 2 * (gu_w_b + gu_sf_b) + dn_w_b, 0x38, dn_sf_b);
    }
    DevBuf d_slab, d_x, d_ids, d_wts1, d_wts2, d_out;
    d_slab.upload(h_slab.data(), h_slab.size());
    std::vector<uint16_t> h_x(static_cast<size_t>(T) * D, f32_to_bf16_rn_host(1.0f));
    d_x.upload(h_x.data(), h_x.size() * 2);
    /* All 4 tokens route slot 0 -> expert 0 (cnt=4 triggers nvfp4_moe_uniq_dn_multi_k with I=128!=512!), slot 1 -> -1. */
    std::vector<int32_t> h_ids = {0, -1, 0, -1, 0, -1, 0, -1};
    std::vector<float> h_wts_dirty = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    std::vector<float> h_wts_zero_t2 = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    d_ids.upload(h_ids.data(), h_ids.size() * sizeof(int32_t));
    d_wts1.upload(h_wts_dirty.data(), h_wts_dirty.size() * sizeof(float));
    d_wts2.upload(h_wts_zero_t2.data(), h_wts_zero_t2.size() * sizeof(float));
    d_out.alloc(static_cast<size_t>(T) * D * 2);
    std::vector<LoomNvfp4ExpertPtrs> exps(E);
    for (int32_t e = 0; e < E; ++e) {
      const uint8_t* b = static_cast<const uint8_t*>(d_slab.ptr) + static_cast<size_t>(e) * exp_stride;
      exps[e] = {b, b + gu_w_b, 1.0f, 1.0f,
                 b + gu_w_b + gu_sf_b, b + 2 * gu_w_b + gu_sf_b, 1.0f, 1.0f,
                 b + 2 * (gu_w_b + gu_sf_b), b + 2 * (gu_w_b + gu_sf_b) + dn_w_b, 1.0f, 1.0f};
    }
    /* Pass 1: dirty partial_out_buf across all 4 tokens with non-zero outputs. */
    const float* partial_sentinel = nullptr;
    if (loom_dev_get_ext_qwen4()->nvfp4_moe_router_topk_bf16(stream, d_x.ptr, nullptr, exps.data(), E, 0, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_wts1.ptr), T, K, D, I, d_out.ptr, nullptr) != 0) {
      std::fprintf(stderr, "FAIL [21n-B] dirty NVFP4 MoE pass exec\n");
      ++g_fail;
    }
    /* Pass 2: token 2 has wt=0.0f -> partial_out for token 2 MUST be explicitly zeroed! */
    if (loom_dev_get_ext_qwen4()->nvfp4_moe_router_topk_bf16(stream, d_x.ptr, nullptr, exps.data(), E, 0, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_wts2.ptr), T, K, D, I, nullptr, &partial_sentinel) != 0 ||
        partial_sentinel == nullptr) {
      std::fprintf(stderr, "FAIL [21n-B] zero-weight NVFP4 MoE partial pass exec\n");
      ++g_fail;
    } else {
      constexpr int32_t HC = 4;
      std::vector<uint16_t> h_zero(static_cast<size_t>(T) * D, 0u);
      std::vector<uint16_t> h_sc(T, f32_to_bf16_rn_host(0.0f));
      std::vector<uint16_t> h_inj(static_cast<size_t>(T) * HC, f32_to_bf16_rn_host(0.0f));
      std::vector<uint16_t> h_nw(static_cast<size_t>(HC) * D, 0u);
      std::vector<uint16_t> h_res(static_cast<size_t>(T) * HC * D, 0u);
      DevBuf d_sh, d_sc, d_inj, d_nw, d_res, d_hn;
      d_sh.upload(h_zero.data(), h_zero.size() * 2);
      d_sc.upload(h_sc.data(), h_sc.size() * 2);
      d_inj.upload(h_inj.data(), h_inj.size() * 2);
      d_nw.upload(h_nw.data(), h_nw.size() * 2);
      d_res.upload(h_res.data(), h_res.size() * 2);
      d_hn.alloc(h_res.size() * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16, stream, LoomMoePartialHcInjectDesc{.partial_out_f32 = partial_sentinel, .topk_ids_dev = static_cast<const int32_t*>(d_ids.ptr), .top_k = K, .shared_out_bf16 = d_sh.ptr, .shared_scalar_bf16 = d_sc.ptr, .raw_inj_bf16 = d_inj.ptr, .inj_stride = HC, .norm_weight_bf16 = d_nw.ptr, .num_tokens = T, .hc_count = HC, .hidden_dim = D, .eps = 1e-6f, .inout_h_bf16 = d_res.ptr, .out_hn_bf16 = d_hn.ptr, .out_fp8_u8 = nullptr, .out_ue8m0_u8 = nullptr}) != 0 ||
          loom_cuda_memcpy_d2h(stream, h_res.data(), d_res.ptr, h_res.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21n-B] partial_hc_inject exec\n");
        ++g_fail;
      } else {
        /* Token 2 (wt=0.0f) MUST produce exact 0.0f across all HC*D elements, while token 0 MUST be non-zero. */
        float max_t2 = 0.0f;
        float max_t0 = 0.0f;
        for (int32_t i = 0; i < HC * D; ++i) {
          max_t0 = std::max(max_t0, std::fabs(bf16_to_f32_host(h_res[static_cast<size_t>(i)])));
          max_t2 = std::max(max_t2, std::fabs(bf16_to_f32_host(h_res[static_cast<size_t>(2 * HC * D + i)])));
        }
        if (max_t0 < 1e-3f || max_t2 != 0.0f) {
          std::fprintf(stderr, "FAIL [21n-B] stale partial_out leaked on wt==0.0f! max_t0=%.6f max_t2=%.6f\n",
                       max_t0, max_t2);
          ++g_fail;
        } else {
          std::printf("[Test] [21n-B] Metal NVFP4 MoE uniq_dn_multi wt==0 zeroing PASSED (max_t0=%.4f max_t2=0)\n",
                      max_t0);
        }
      }
    }
  }

  /* 21o. CUDA live LoomGraphRunner + mapped publish_pkt_and_signal counter lockstep across warmup,
   *      graph capture, cached replay, and post-submit exception! */
  if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && !loom_device_is_unified_memory()) {
    DevBuf d_src, d_pkt_mapped, d_flag_mapped;
    if (!d_src.alloc(64u) || !d_pkt_mapped.alloc_host_mapped(64u, nullptr) ||
        !d_flag_mapped.alloc_host_mapped(64u, nullptr)) {
      std::fprintf(stderr, "FAIL [21o] alloc mapped signal buffers\n");
      ++g_fail;
    } else {
      *static_cast<uint32_t*>(d_flag_mapped.host_ptr) = 0u;
      uint32_t step_signal_seq = 0u;
      loom::runtime::LoomGraphRunner runner;
      constexpr uint64_t kSigKey = 0x0100000100002100ULL;

      auto run_one_mapped_step = [&](int32_t tok, bool throw_after_submit) -> LoomStatus {
        int32_t h_tok[4] = {tok, 0, 0, 0};
        if (loom_cuda_memcpy_h2d(stream, d_src.ptr, h_tok, 16u) != 0) return LOOM_ERR_CUDA;
        auto record_fn = [&]() -> LoomStatus {
          if (loom_dev_publish_pkt_and_signal(stream, d_src.ptr, d_pkt_mapped.ptr, 16u, static_cast<uint32_t*>(d_flag_mapped.ptr)) != 0) {
            return LOOM_ERR_CUDA;
          }
          if (!runner.is_capturing()) ++step_signal_seq;
          return LOOM_OK;
        };
        auto on_replay = [&]() noexcept { ++step_signal_seq; };
        LoomStatus st = runner.run_or_capture_with_replay_hook(kSigKey, stream, /*enabled=*/true, record_fn, on_replay);
        if (st != LOOM_OK) return st;
        if (throw_after_submit) throw std::bad_alloc();
        if (loom_dev_wait_mapped_signal(stream, static_cast<const uint32_t*>(d_flag_mapped.host_ptr),
                                        step_signal_seq, /*timeout_ms=*/2000u) != 0) {
          return LOOM_ERR_CUDA;
        }
        return LOOM_OK;
      };

      const int32_t* h_pkt = static_cast<const int32_t*>(d_pkt_mapped.host_ptr);
      const uint32_t* h_flag = static_cast<const uint32_t*>(d_flag_mapped.host_ptr);

      /* Step 1: warmup (eager) -> flag=1, seq=1, tok=111 */
      if (run_one_mapped_step(111, false) != LOOM_OK || step_signal_seq != 1u || *h_flag != 1u || h_pkt[0] != 111) {
        std::fprintf(stderr, "FAIL [21o] step 1 warmup seq=%u flag=%u tok=%d\n", step_signal_seq, *h_flag, h_pkt[0]);
        ++g_fail;
      }
      /* Step 2: graph capture + first launch -> flag=2, seq=2, tok=222 (capture MUST NOT double-increment!) */
      if (run_one_mapped_step(222, false) != LOOM_OK || step_signal_seq != 2u || *h_flag != 2u || h_pkt[0] != 222 ||
          runner.total_captures() != 1u) {
        std::fprintf(stderr, "FAIL [21o] step 2 capture seq=%u flag=%u tok=%d cap=%llu\n",
                     step_signal_seq, *h_flag, h_pkt[0], static_cast<unsigned long long>(runner.total_captures()));
        ++g_fail;
      }
      /* Step 3: cached graph replay -> flag=3, seq=3, tok=333 */
      if (run_one_mapped_step(333, false) != LOOM_OK || step_signal_seq != 3u || *h_flag != 3u || h_pkt[0] != 333 ||
          runner.total_replays() != 1u) {
        std::fprintf(stderr, "FAIL [21o] step 3 replay seq=%u flag=%u tok=%d rep=%llu\n",
                     step_signal_seq, *h_flag, h_pkt[0], static_cast<unsigned long long>(runner.total_replays()));
        ++g_fail;
      }
      /* Step 4: post-submit exception -> seq poisoned, step_signal_seq STILL latched to 4! */
      bool poisoned = false;
      bool mutated = true;
      struct NullSink { void set_last_error_detail(const char*) {} } sink{};
      const LoomStatus st4 = loom::speculative::run_post_mutation_guarded(
          &sink, mutated, [&]() noexcept { poisoned = true; },
          [&]() -> LoomStatus { return run_one_mapped_step(444, /*throw_after_submit=*/true); });
      if (st4 != LOOM_ERR_SEQ_CORRUPT || !poisoned || step_signal_seq != 4u) {
        std::fprintf(stderr, "FAIL [21o] step 4 post-submit throw st=%d poisoned=%d seq=%u\n",
                     static_cast<int>(st4), poisoned ? 1 : 0, step_signal_seq);
        ++g_fail;
      }
      /* Step 5: next sequence MUST wait for target=5 and read 555 (NEVER stale 444!). */
      if (run_one_mapped_step(555, false) != LOOM_OK || step_signal_seq != 5u || *h_flag != 5u || h_pkt[0] != 555) {
        std::fprintf(stderr, "FAIL [21o] step 5 recovery seq=%u flag=%u tok=%d\n", step_signal_seq, *h_flag, h_pkt[0]);
        ++g_fail;
      } else {
        std::printf("[Test] [21o] CUDA LoomGraphRunner + mapped signal lockstep PASSED (seq=%u flag=%u tok=%d)\n",
                    step_signal_seq, *h_flag, h_pkt[0]);
      }
    }
  }

  loom_cuda_stream_destroy(stream);
  if (g_fail > 0) {
    std::fprintf(stderr, "FAILED with %d mismatches\n", g_fail);
    return 1;
  }
  std::printf("[Test] ALL device_qwen4_ops checks PASSED!\n");
  return 0;
}
