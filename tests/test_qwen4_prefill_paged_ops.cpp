#include "qwen4_ops_test_common.hpp"

int main() {
  void* stream = nullptr;
  const int init_rc = init_qwen4_test_stream("qwen4_prefill_paged_ops", &stream);
  if (init_rc != 0) return (init_rc > 0) ? 0 : 1;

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


  return finish_qwen4_test_stream("qwen4_prefill_paged_ops", stream);
}
