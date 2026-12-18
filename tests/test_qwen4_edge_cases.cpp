#include "qwen4_ops_test_common.hpp"

int main() {
  void* stream = nullptr;
  const int init_rc = init_qwen4_test_stream("qwen4_edge_cases", &stream);
  if (init_rc != 0) return (init_rc > 0) ? 0 : 1;

  /* 20. Round-4 Zero-Spill Kernel Edge-Case & Fallback Coverage:
   *     Directly verifies gdn_coalesced128 (T=10, EmitOut=true & false), gdn_wy_chunk32_prepare (T=40),
   *     moe_router_softmax_topk_warp (E=384 > 256), topk_f32 stage1/stage2 (top_k=40 > 32),
   *     causal_conv1d_batched (K=4,dil=3 & K=3,dil=2 generic), and rope_neox_partial (large pos). */
  {
    /* GDN T=10 (coalesced128 EmitOut=true & false) and T=40 (WY chunk32 with partial tail chunk mc=8). */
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
      /* For T=10 on CUDA, also verify EmitOut=false produces 0-ULP identical state_out_f32 */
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
          std::fprintf(stderr, "FAIL [20a] gdn T=10 EmitOut=false state mismatch\n");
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

    /* Softmax MoE Router Top-K with E=384 (>256 -> exercises moe_router_softmax_topk_warp_kernel). */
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

    /* Top-K F32 multi-chunk (KC=9000 -> num_chunks=3) cross-chunk ties + -FLT_MAX / -INF / NaN edge cases */
    {
      constexpr int KR = 3, KC = 9000, KK = 40;
      std::vector<float> hsc(KR * KC), hov(KR * KK);
      std::vector<int32_t> hoi(KR * KK);
      for (int r = 0; r < KR; ++r) {
        for (int c = 0; c < KC; ++c) {
          hsc[r * KC + c] = std::sin(0.019f * (r * 173 + c)) + 0.002f * static_cast<float>((c * 23 + r) % 89);
        }
        /* True cross-chunk exact ties across chunks 0, 1, 2 (chunk_len = 3000): 123 < 3500 < 7500 */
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
       *   row 1: masked logits (5 finite + 1 NaN at col 0 + rest -INFINITY -> finite first, then -INF, NaN last)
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

    /* Batched Causal Conv1D: K=4,dil=3 (k4_d3_batched) + generic boundaries (K=3,d=2; K=1,d=1; K=8,d=2; K=5,d=4) + invalid guards */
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
          std::fprintf(stderr, "FAIL [20d] conv1d invalid K/dil guard did not return -1\n");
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

    /* Partial NeoX RoPE (rope_neox_partial_bf16_kernel with zero-spill FP64 Cody-Waite at large pos). */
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

    /* Non-multiple-of-32 D (blockDim.x > D -> active partial warp) on all 3 QSA compress kernels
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

      /* 3) Paged qsa_compress_groups_paged_bf16 (D=100, threads=128, non-contiguous physical pages 2 & 1) */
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

    /* Global scratch release & clean re-allocation round-trip (Bug #5). */
    {
      if (loom_cuda_stream_sync(stream) != 0 || loom_cuda_release_scratch() != 0) {
        std::fprintf(stderr, "FAIL [20g] loom_cuda_release_scratch failed\n");
        ++g_fail;
      }
      /* Re-run topk_f32 after scratch release to prove safe lazy re-allocation */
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
          loom_cuda_stream_sync(stream) != 0 || hids[0] != 51) {
        std::fprintf(stderr, "FAIL [20g] post-release topk_f32 re-alloc failed (got top0=%d, want=51)\n", hids[0]);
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

    /* SM120 Fused QSA QKV Prep, DFlash2 QKVG Ring Prep, & SwiGLU-MXFP8 0-ULP parity */
    if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
      constexpr float EPS = 1e-6f;
      constexpr float THETA = 10000000.0f;

      /* (a) loom_dev_qsa_qkv_prep_bf16 vs 6 unfused kernels for T=1 and T=8 (0-ULP bit-exact). */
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
          if (loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-a] %s d2h/sync failed\n", tag);
            ++g_fail;
            return;
          }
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

      /* (b) loom_dev_dflash_qkvg_prep_ring_bf16 (ring wrap + linear) 0-ULP parity */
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
          if (loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-a] %s d2h/sync failed\n", tag);
            ++g_fail;
            return;
          }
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

      /* (c) loom_dev_swiglu_split_mxfp8 vs unfused copy_strided + swiglu + quantize_mxfp8 (0-ULP bit-exact). */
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
        if (loom_cuda_memcpy_d2h(stream, hf1.data(), dfp1.ptr, hf1.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, hf2.data(), dfp2.ptr, hf2.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, hs1.data(), dsc1.ptr, hs1.size()) != 0 ||
            loom_cuda_memcpy_d2h(stream, hs2.data(), dsc2.ptr, hs2.size()) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          std::fprintf(stderr, "FAIL [20h-c] swiglu_split_mxfp8 d2h/sync failed\n");
          ++g_fail;
        } else if (hf1 != hf2 || hs1 != hs2) {
          std::fprintf(stderr, "FAIL [20h-c] swiglu_split_mxfp8 0-ULP mismatch\n");
          ++g_fail;
        }
      }

      /* (d) loom_dev_split_gdn_conv1d_k4_bf16 vs unfused split_gdn_in + causal_conv1d (0-ULP bit-exact). */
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
          if (loom_cuda_memcpy_d2h(stream, ha.data(), a.ptr, n * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, hb.data(), b.ptr, n * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-d] %s d2h/sync failed\n", tag);
            ++g_fail;
            return;
          }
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

        /* (e) loom_dev_split_gdn_conv1d_k4_pooled_bf16 ping-pong (slot 1 -> slot 2) 0-ULP vs batched unfused */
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

      /* (f) SM120 loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16 vs splitk16 single-launch (0-ULP bit-exact). */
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
          if (loom_cuda_memcpy_d2h(stream, ho1.data(), do1.ptr, ho1.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho2.data(), do2.ptr, ho2.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, hi1.data(), dinj1.ptr, hi1.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, hi2.data(), dinj2.ptr, hi2.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-f] hc_up_mix_fp8_splitk16_prequant T=%d d2h/sync failed\n", T);
            ++g_fail;
          } else if (ho1 != ho2 || hi1 != hi2) {
            std::fprintf(stderr, "FAIL [20h-f] hc_up_mix_fp8_splitk16_prequant T=%d 0-ULP mismatch\n", T);
            ++g_fail;
          }
        }
      }

      /* (g) Multi-CTA Tiled-8 Paged QSA Indexer + Split-K=16 GQA-8 Paged Attn (FP8 & BF16) +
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
          if (loom_cuda_memcpy_d2h(stream, htk1.data(), dtk_smem.ptr, htk1.size() * 4) != 0 ||
              loom_cuda_memcpy_d2h(stream, htk2.data(), dtk_glob.ptr, htk2.size() * 4) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-g] tiled8 paged indexer d2h/sync failed mode=%d\n", mode);
            ++g_fail;
          } else if (htk1 != htk2) {
            std::fprintf(stderr, "FAIL [20h-g] tiled8 paged indexer 0-ULP mismatch mode=%d\n", mode);
            ++g_fail;
          }
        }

        /* Split-K=16 GQA-8 Paged ShuttleKV Attention (FP8 & BF16): M=1 == M=8 0-ULP + ref parity */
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
            const int32_t l1_pages = has_l2 ? 12 : NUM_P; /* Split pages [0..11] in L1 and [12..NUM_P-1] in L2 */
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
            if (loom_cuda_memcpy_d2h(stream, href.data(), do_ref.ptr, href.size() * 2) != 0 ||
                loom_cuda_memcpy_d2h(stream, hsp8.data(), do_sp8.ptr, hsp8.size() * 2) != 0 ||
                loom_cuda_memcpy_d2h(stream, hsp1.data(), do_sp1.ptr, hsp1.size() * 2) != 0 ||
                loom_cuda_stream_sync(stream) != 0) {
              std::fprintf(stderr, "FAIL [20h-g] splitk paged attn d2h/sync fp8=%d l2=%d\n", fp8_kv, has_l2);
              return 1;
            }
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
            /* Also test contiguous (req_page_table==nullptr) GQA-8 Split-K=16 (used for 1M L2 Host-Mapped KV) */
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
              if (loom_cuda_memcpy_d2h(stream, href.data(), do_ref.ptr, href.size() * 2) != 0 ||
                  loom_cuda_memcpy_d2h(stream, hsp8.data(), do_sp8.ptr, hsp8.size() * 2) != 0 ||
                  loom_cuda_memcpy_d2h(stream, hsp1.data(), do_sp1.ptr, hsp1.size() * 2) != 0 ||
                  loom_cuda_stream_sync(stream) != 0) {
                std::fprintf(stderr, "FAIL [20h-g] splitk contiguous d2h/sync fp8=%d\n", fp8_kv);
                return 1;
              }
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

        /* [20h-h] Mixed dense+sparse boundary GQA-8 Split-K (0-ULP parity across BUDGET transition & multi-seq):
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

              /* Same-bucket CUDA Graph capture + replay across two distinct interleaved multi-seq layouts */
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

        /* SM120 BF16 TC Split-K=16 DFlash2 Attention (both SWA ring and full-attn devpos) */
        for (int df_case = 0; df_case < 2; ++df_case) {
          const int ring_cap = (df_case == 0) ? 128 : 0;
          const int swa_win = (df_case == 0) ? 64 : 0;
          const int kv_len_arg = (df_case == 0) ? 0 : 512; /* case 0 tests CUDA-Graph devpos kv_len==0 */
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
          if (loom_cuda_memcpy_d2h(stream, hr.data(), ddf_ref.ptr, hr.size() * 2) != 0 ||
              loom_cuda_memcpy_d2h(stream, ht.data(), ddf_tc.ptr, ht.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [20h-g] dflash tc splitk d2h/sync case=%d\n", df_case);
            return 1;
          }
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


  return finish_qwen4_test_stream("qwen4_edge_cases", stream);
}
