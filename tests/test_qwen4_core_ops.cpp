#include "qwen4_ops_test_common.hpp"

int main() {
  void* stream = nullptr;
  const int init_rc = init_qwen4_test_stream("qwen4_core_ops", &stream);
  if (init_rc != 0) return (init_rc > 0) ? 0 : 1;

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

  /* 2. Causal Conv1D (dilation=3, K=4, apply_silu=1) — matches Qwen4 PLE dilated short conv */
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

  /* 5. NVFP4 Linear + Fused NVFP4 Top-K MoE (Metal linear scales) */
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
     * Qwen4-35B-A3B shape (T=1, K=8, D=2048, I=512 -> 14.16 MiB/layer) across 40 layers (~566 MiB total, exceeds SLC). */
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
            /* 40 unique experts: 24 cnt=1, 8 cnt=2, 8 cnt=3 -> 64 slots */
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
        /* Also measure cold T=1 across 40 distinct experts (5x8) to know the true cold DRAM roofline */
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

    /* FP8-G32 (N=1280, odd small_n N=1025, large odd N=4101 SM120 TC, K=2048 + SwiGLU outliers |a|=3500)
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

      /* 0-ULP SPEC-EXACT: row 0 must be bit-identical across T=1, T=6, T=8 */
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
      /* Accuracy vs CPU FP64 reference (verifying zero FP16 overflow on |a|=3500) */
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

    /* NVFP4 (N=1280 & small_n N=1025, K=2048 + SwiGLU outliers) T=1 == T=6 == T=8 0-ULP determinism + M=33 */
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

    /* Fused Group-32 FP8 HC up+mix (T=1 == T=6 == T=8 0-ULP + CPU FP64 reference) */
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

    /* Split Hit-First / Miss-Second & T=1 vs T=8 NVFP4 MoE M-invariance at strict 0-ULP */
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
    /* Token 1 sparse top-K prefix check against CPU reference (top BUDGET/R=4 groups out of 12). */
    constexpr int GBUDGET = BUDGET / R;
    std::vector<std::pair<double, int>> grp_scores;
    grp_scores.reserve(NGRP);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    for (int g = 0; g < NGRP; ++g) {
      double ssum = 0.0;
      for (int h = 0; h < H; ++h) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot += static_cast<double>(bf16_to_f32_host(hq[(1 * H + h) * D + d])) *
                 static_cast<double>(bf16_to_f32_host(hk[g * D + d]));
        }
        ssum += std::max(dot, 0.0);
      }
      grp_scores.emplace_back(std::max(ssum * inv_sqrt_d, 0.0), g);
    }
    std::stable_sort(grp_scores.begin(), grp_scores.end(), [](const auto& a, const auto& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::vector<int> ref_groups(GBUDGET), got_groups(GBUDGET, -1);
    for (int i = 0; i < GBUDGET; ++i) ref_groups[i] = grp_scores[i].second;
    std::sort(ref_groups.begin(), ref_groups.end());
    bool grp_layout_ok = true;
    for (int gi = 0; gi < GBUDGET; ++gi) {
      const int base_tok = hout[OUT_W + gi * R];
      if (base_tok < 0 || (base_tok % R) != 0 || base_tok / R >= NGRP) {
        grp_layout_ok = false;
        break;
      }
      for (int r = 0; r < R; ++r) {
        if (hout[OUT_W + gi * R + r] != base_tok + r) {
          grp_layout_ok = false;
          break;
        }
      }
      got_groups[gi] = base_tok / R;
    }
    std::sort(got_groups.begin(), got_groups.end());
    if (!grp_layout_ok || got_groups != ref_groups) {
      std::fprintf(stderr, "FAIL [qsa_idx_sparse_prefix] layout_ok=%d got_groups=[%d,%d,%d,%d] ref_groups=[%d,%d,%d,%d]\n",
                   grp_layout_ok ? 1 : 0, got_groups[0], got_groups[1], got_groups[2], got_groups[3],
                   ref_groups[0], ref_groups[1], ref_groups[2], ref_groups[3]);
      ++g_fail;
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


  return finish_qwen4_test_stream("qwen4_core_ops", stream);
}
