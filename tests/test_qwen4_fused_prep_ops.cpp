#include "qwen4_ops_test_common.hpp"

int main() {
  void* stream = nullptr;
  const int init_rc = init_qwen4_test_stream("qwen4_fused_prep_ops", &stream);
  if (init_rc != 0) return (init_rc > 0) ? 0 : 1;

  /* 21. Mechanisms #2/#3/#4 + Fused QSA/DFlash Prep Unit Tests (Metal 4 & CUDA SM120). */
  {
    /* (0-ULP): Device-side greedy speculative accept + LoomSpecPipeState (Metal & CUDA). */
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
        std::fprintf(stderr, "FAIL [spec_greedy_accept] spec_greedy_accept exec case=%d\n", ci);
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
        std::fprintf(stderr, "FAIL [spec_greedy_accept] spec_greedy_accept hdr case=%d got=(%d,%d,%d) exp=(%d,%d,%d)\n",
                     ci, got.accepted_count, got.bonus_token, got.next_pos,
                     exp_acc, exp_bonus, sc.start_pos + exp_acc);
        ++g_fail;
      }
      for (int32_t j = 0; j < exp_acc; ++j) {
        const int32_t exp_mtp = (j + 1 < exp_acc) ? sc.verify[j + 1] : exp_bonus;
        if (got.accepted_tokens[j] != exp_toks[j] || got.mtp_commit_toks[j] != exp_mtp) {
          std::fprintf(stderr, "FAIL [spec_greedy_accept] spec_greedy_accept tok case=%d j=%d\n", ci, j);
          ++g_fail;
          break;
        }
      }
    }

    /* Fused DFlash2 QKVG Prep + Ring KV Scatter parity (Metal & CUDA). */
    {
      constexpr int T = 4, Hq = 4, Hkv = 2, HD = 64, ROT = 32, RING = 16;
      constexpr int Q_DIM = Hq * HD, KV_DIM = Hkv * HD, QKVG_DIM = 2 * Q_DIM + 2 * KV_DIM;
      std::vector<uint16_t> h_fused(T * QKVG_DIM), h_qn(HD), h_kn(HD);
      for (size_t i = 0; i < h_fused.size(); ++i) h_fused[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.071f * i + 0.1f));
      for (int d = 0; d < HD; ++d) {
        h_qn[d] = f32_to_bf16_rn_host(0.15f * std::cos(0.11f * d));
        h_kn[d] = f32_to_bf16_rn_host(0.12f * std::sin(0.13f * d));
      }
      const int32_t h_pos[T] = {14, 15, 16, 17}; /* Wraps across ring boundary 16 */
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
        std::fprintf(stderr, "FAIL [dflash_qkvg_prep_ring] dflash_qkvg_prep_ring exec\n");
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
            check_close("dflash_prep_q", bf16_to_f32_host(hq_out[(t * Hq + h) * HD + d]), ref_v[d], 2e-2f);
            if (hg_out[(t * Hq + h) * HD + d] != row[Q_DIM + 2 * KV_DIM + h * HD + d]) {
              std::fprintf(stderr, "FAIL [dflash_qkvg_prep_ring] gate mismatch t=%d h=%d d=%d\n", t, h, d);
              ++g_fail; break;
            }
          }
        }
        const int rslot = h_pos[t] & (RING - 1);
        for (int h = 0; h < Hkv; ++h) {
          ref_head(row + Q_DIM + h * HD, h_kn.data(), h_pos[t], ref_v);
          for (int d = 0; d < HD; ++d) {
            check_close("dflash_prep_k_ring", bf16_to_f32_host(hkc_out[(rslot * Hkv + h) * HD + d]), ref_v[d], 2e-2f);
            if (hvc_out[(rslot * Hkv + h) * HD + d] != row[Q_DIM + KV_DIM + h * HD + d]) {
              std::fprintf(stderr, "FAIL [dflash_qkvg_prep_ring] v_ring mismatch t=%d h=%d d=%d\n", t, h, d);
              ++g_fail; break;
            }
          }
        }
      }
    }

    /* (Exact 0-ULP): 1M-Context 3-Pass Warp-Aggregated Radix-Histogram QSA Top-K
     *      tested at ng=32768 (131K ctx) with heavy ties, all-zero bands, and exact ascending tie-break */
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
       * - 1000 tied boundary groups all with EXACT identical score (k = 2.0) -> tests deterministic lowest-index tie-break
       * - Remainder mostly 0.0 (all-zero ReLU) + small scores -> stresses warp __match_any_sync collision aggregation */
      std::vector<uint32_t> exp_keys_t0(NG, 0u);
      const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
      for (int g = 0; g < NG; ++g) {
        float v0 = 0.0f;
        if (g < 100 || (g >= 16000 && g < 16050) || (g >= NG - 50)) {
          v0 = 4.0f + static_cast<float>(g % 17) * 0.25f;
        } else if ((g % 31) == 7 && g < 31000) {
          v0 = 2.0f; /* 1000 exact ties on boundary */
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
        std::fprintf(stderr, "FAIL [qsa_radix_131k] qsa_indexer_score_topk_global 131K exec\n");
        return 1;
      }
      std::vector<int32_t> hout(static_cast<size_t>(T) * OUT_W, -99);
      loom_cuda_memcpy_d2h(stream, hout.data(), dout.ptr, hout.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);

      /* Exact CPU reference for token 0: strict > thr in ascending g, then == thr in ascending g up to G_BUDGET */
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
            std::fprintf(stderr, "FAIL [qsa_radix_131k] radix131K mismatch idx=%d got=%d exp=%d (thr=0x%08x)\n",
                         i * R + r, got, exp, thr);
            ++g_fail;
            i = G_BUDGET;
            break;
          }
        }
      }
      /* Check partial trailing tokens at [BUDGET .. BUDGET+R-2] */
      if (hout[BUDGET + 0] != NG * R || hout[BUDGET + 1] != NG * R + 1 || hout[BUDGET + 2] != -1) {
        std::fprintf(stderr, "FAIL [qsa_radix_131k] radix131K tail got=(%d,%d,%d)\n",
                     hout[BUDGET + 0], hout[BUDGET + 1], hout[BUDGET + 2]);
        ++g_fail;
      }
    }

    /* True 1M (1,048,576-token) QSA Global Top-K (Contiguous + Paged at 64K/256K/1M) & 1M RoPE Precision */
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
        /* Verify pos = 1,048,575 (exact last token of 1M context) on NG == 262144 */
        if (T >= 2) h_pos[1] = NG * R - 2;
        DevBuf dq, dkg, dpos, dkeys, dout;
        dq.upload(hq.data(), hq.size() * 2);
        dkg.upload(hkg.data(), hkg.size() * 2);
        dpos.upload(h_pos.data(), h_pos.size() * sizeof(int32_t));
        dkeys.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
        dout.alloc(static_cast<size_t>(T) * OUT_W * sizeof(int32_t));
        if (loom_dev_get_ext_qwen4()->qsa_indexer_score_topk_global(stream, dq.ptr, dkg.ptr, static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys.ptr), static_cast<int32_t*>(dout.ptr)) != 0) {
          std::fprintf(stderr, "FAIL [qsa_global_1m] qsa_indexer_score_topk_global NG=%d exec\n", NG);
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
              std::fprintf(stderr, "FAIL [qsa_global_1m] contig NG=%d mismatch idx=%d got=%d exp=%d\n", NG, i * R + r, got, exp);
              ++g_fail;
              i = G_BUDGET;
              break;
            }
          }
        }
        /* Also test paged global top-k (reversed page mapping) at 64K and 1M */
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
            std::fprintf(stderr, "FAIL [qsa_global_1m] paged global NG=%d exec\n", NG);
            return 1;
          }
          std::vector<int32_t> hout_p(static_cast<size_t>(T) * OUT_W, -99);
          loom_cuda_memcpy_d2h(stream, hout_p.data(), dout.ptr, hout_p.size() * sizeof(int32_t));
          loom_cuda_stream_sync(stream);
          for (int t = 0; t < T; ++t) {
            for (int i = 0; i < OUT_W; ++i) {
              const size_t idx = static_cast<size_t>(t) * OUT_W + i;
              if (hout_p[idx] != hout[idx]) {
                std::fprintf(stderr, "FAIL [qsa_global_1m] paged NG=%d t=%d mismatch idx=%d got=%d exp=%d\n", NG, t, i, hout_p[idx], hout[idx]);
                ++g_fail;
                t = T;
                break;
              }
            }
          }
          /* Also verify TensorCore/MPP GEMM + loom_dev_qsa_indexer_gemm_topk_global bit-exact match (all T rows) */
          DevBuf ddots, dkeys_g, dout_g;
          ddots.alloc(static_cast<size_t>(T) * H * NG * sizeof(float));
          dkeys_g.alloc(static_cast<size_t>(T) * NG * sizeof(uint32_t));
          dout_g.alloc(static_cast<size_t>(T) * OUT_W * sizeof(int32_t));
          /* Defensive bounds check: num_groups > keys_stride MUST fail cleanly instead of OOB GPU read */
          if (loom_dev_get_ext_qwen4()->qsa_indexer_gemm_topk_global(stream, static_cast<const float*>(ddots.ptr), static_cast<const int32_t*>(dpos.ptr), T, NG + 1, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys_g.ptr), static_cast<int32_t*>(dout_g.ptr)) == 0) {
            std::fprintf(stderr, "FAIL [qsa_global_1m] gemm_topk_global allowed num_groups > keys_stride\n");
            ++g_fail;
          }
          if (loom_cuda_gemm_bf16_f32out(stream, dq.ptr, dkg.ptr, T * H, NG, D, 1.0f, 0.0f,
                                         static_cast<float*>(ddots.ptr)) != 0 ||
              loom_dev_get_ext_qwen4()->qsa_indexer_gemm_topk_global(stream, static_cast<const float*>(ddots.ptr), static_cast<const int32_t*>(dpos.ptr), T, NG, NG, H, D, R, BUDGET, static_cast<uint32_t*>(dkeys_g.ptr), static_cast<int32_t*>(dout_g.ptr)) != 0) {
            std::fprintf(stderr, "FAIL [qsa_global_1m] gemm_topk_global NG=%d exec\n", NG);
            return 1;
          }
          std::vector<int32_t> hout_g(static_cast<size_t>(T) * OUT_W, -99);
          loom_cuda_memcpy_d2h(stream, hout_g.data(), dout_g.ptr, hout_g.size() * sizeof(int32_t));
          loom_cuda_stream_sync(stream);
          for (int t = 0; t < T; ++t) {
            for (int i = 0; i < OUT_W; ++i) {
              const size_t idx = static_cast<size_t>(t) * OUT_W + i;
              if (hout_g[idx] != hout[idx]) {
                std::fprintf(stderr, "FAIL [qsa_global_1m] gemm_topk NG=%d t=%d mismatch idx=%d got=%d exp=%d\n", NG, t, i, hout_g[idx], hout[idx]);
                ++g_fail;
                t = T;
                break;
              }
            }
          }
          /* Verify t=1 (pos = NG*R - 2, partial tail group) includes exact trailing tokens and excludes NG*R-1 */
          if (T >= 2) {
            const int32_t tail_base = (NG - 1) * R;
            for (int r = 0; r < R - 1; ++r) {
              if (hout[OUT_W + BUDGET + r] != tail_base + r) {
                std::fprintf(stderr, "FAIL [qsa_global_1m] NG=%d t=1 tail[%d] got=%d exp=%d\n",
                             NG, r, hout[OUT_W + BUDGET + r], tail_base + r);
                ++g_fail;
                break;
              }
            }
          }
        }
      }

      /* Verify Ring-Buffered QSA Group Compression (raw_ring_cap=4096) at 1M tail (g=262,143, pos=1,048,572..1,048,575)
       * matches linear compression 0-ULP bit-exact on BOTH CUDA & Metal */
      {
        constexpr int D_I = 128, R_I = 4, ROT_I = 64, RING_CAP = 4096;
        constexpr int G_TARGET = 262143; /* pos = 1,048,572..1,048,575 -> wraps into ring slots 4092..4095 */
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
          std::fprintf(stderr, "FAIL [qsa_global_1m] qsa_compress_groups_ring 1M exec\n");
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
          std::fprintf(stderr, "FAIL [qsa_global_1m] qsa_compress_groups_ring 1M mismatch vs linear reference\n");
          ++g_fail;
        }
      }

      /* Verify 1M-position (pos = 1,048,575) RoPE accuracy vs FP64 reference */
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
          std::fprintf(stderr, "FAIL [qsa_global_1m] 1M rope exec\n");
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
          std::fprintf(stderr, "FAIL [qsa_global_1m] 1M RoPE max_err=%.5f (> 0.02)\n", max_err);
          ++g_fail;
        }
      }
    }

    /* BF16 GEMM M=4..8 (Metal 4 MPP 8x64 & CUDA small-M) exactness vs FP32 reference */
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
          std::fprintf(stderr, "FAIL [gemm_bf16_small_m] gemm_bf16 M=%d exec\n", M);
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
          std::fprintf(stderr, "FAIL [gemm_bf16_small_m] gemm_bf16 M=%d err_f32=%.5f err_bf=%.5f\n", M, max_e_f32, max_e_bf);
          ++g_fail;
        }
      }
    }

    /* Decoupled QSA Indexer relu_sum + radix_select (2-Pass SMEM fast-path AND flat-tie fallback) exact CPU parity */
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
             * Token 3: mixed sparse spikes + ties */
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
        std::fprintf(stderr, "FAIL [qsa_radix_decoupled] decoupled qsa indexer exec\n");
        return 1;
      }
      std::vector<int32_t> got_dec(T_IDX * OUT_W), got_fused(T_IDX * OUT_W);
      loom_cuda_memcpy_d2h(stream, got_dec.data(), d_out_dec.ptr, got_dec.size() * sizeof(int32_t));
      loom_cuda_memcpy_d2h(stream, got_fused.data(), d_out_fused.ptr, got_fused.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);
      if (std::memcmp(got_dec.data(), got_fused.data(), got_dec.size() * sizeof(int32_t)) != 0) {
        std::fprintf(stderr, "FAIL [qsa_radix_decoupled] decoupled != fused qsa indexer\n");
        ++g_fail;
      }
      /* Verify bit-exact [gt_asc | eq_asc] against CPU reference for all 4 tokens */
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
          std::fprintf(stderr, "FAIL [qsa_radix_decoupled] token=%d radix output mismatch vs CPU [gt_asc|eq_asc]\n", t);
          ++g_fail;
        }
      }
    }

    /* 0-ULP Chunk-Union L1 Staging Sparse GQA vs direct FP8 GQA (both normal & overflow fallback) */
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
        /* Mix shared groups (0..4), sliding local groups, and tail partial group (64*4=256..258) + out-of-range */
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
          /* Case B: forced overflow fallback (max_stage_groups = 4 < U -> zero-sync GPU L2 fallback) */
          loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_staged_l2, stream, LoomGqaStagedL2Desc{.q_bf16 = dq.ptr, .l2_k = dk_fp8.ptr, .l2_k_sf_opt = dk_sf.ptr, .l2_v = dv_fp8.ptr, .l2_v_sf_opt = dv_sf.ptr, .q_positions_dev = static_cast<const int32_t*>(dq_pos.ptr), .topk_indices_dev = static_cast<const int32_t*>(dtk.ptr), .topk_width = TOPK_W, .num_q_tokens = T_Q, .kv_len = KV_LEN, .num_q_heads = Hq, .num_kv_heads = Hkv, .head_dim = D, .attn_scale = scale, .fp8_kv = 1, .stage_k_l1 = sk.ptr, .stage_k_sf_l1_opt = s_ksf.ptr, .stage_v_l1 = sv.ptr, .stage_v_sf_l1_opt = s_vsf.ptr, .stage_remap_u32 = static_cast<uint32_t*>(s_remap.ptr), .stage_remap_cap = kRemapG, .stage_uniq_groups = static_cast<int32_t*>(s_uniq.ptr), .max_stage_groups = /*max_stage_groups=*/4, .stage_meta_u32 = static_cast<uint32_t*>(s_meta.ptr), .stage_topk_i32 = static_cast<int32_t*>(s_topk.ptr), .epoch_tag = /*epoch_tag=*/2u, .out_bf16 = do_stg_ovf.ptr}) != 0) {
        std::fprintf(stderr, "FAIL [qsa_chunk_union_gqa] gqa_attn_staged_l2 exec\n");
        return 1;
      }
      std::vector<uint16_t> ho_ref(T_Q * Hq * D), ho_ok(T_Q * Hq * D), ho_ovf(T_Q * Hq * D);
      loom_cuda_memcpy_d2h(stream, ho_ref.data(), do_ref.ptr, ho_ref.size() * 2);
      loom_cuda_memcpy_d2h(stream, ho_ok.data(), do_stg_ok.ptr, ho_ok.size() * 2);
      loom_cuda_memcpy_d2h(stream, ho_ovf.data(), do_stg_ovf.ptr, ho_ovf.size() * 2);
      loom_cuda_stream_sync(stream);
      if (std::memcmp(ho_ref.data(), ho_ok.data(), ho_ref.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL [qsa_chunk_union_gqa] staged L1 GQA != direct FP8 GQA (0-ULP mismatch)\n");
        ++g_fail;
      }
      if (std::memcmp(ho_ref.data(), ho_ovf.data(), ho_ref.size() * 2) != 0) {
        std::fprintf(stderr, "FAIL [qsa_chunk_union_gqa] staged L1 overflow fallback != direct FP8 GQA (0-ULP mismatch)\n");
        ++g_fail;
      }

      /* Case C: max_stage_groups > 65534 (must fall back safely without 16-bit slot/epoch corruption),
       * Case D: stage_remap_cap < num_groups (triggers remap OOB overflow fallback cleanly),
       * Case E: epoch_tag = 65534u (max valid) and 65535u (safe fallback), plus q_pos[0] = -1 */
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

    /* Exact eq0=2048 vs eq0=2049 2-Pass/3-Pass Radix Crossover (g_budget=512)
     *      + Split-Occupancy Indirect-Dispatch NVFP4 MoE (D=2048, I=512) Adversarial Stress */
    {
      /* Part A: Exact eq0 = 2048 (enters 2-pass SMEM/TG-SRAM fast path) vs eq0 = 2049 (falls back to 3-pass)
       * at full g_budget = 512 (budget = 2048, R = 4), with 511 strict-gt + exact tie bucket + partial tail */
      constexpr int32_t T_B = 2, NG_B = 4096, R_B = 4, BUD_B = 2048, OUT_WB = BUD_B + R_B - 1;
      std::vector<uint32_t> h_keys(static_cast<size_t>(T_B) * NG_B, 0u);
      int32_t h_pos_b[T_B] = {NG_B * R_B - 1, NG_B * R_B - 2};
      /* Construct uint32 sortable positive FP32 keys directly:
       *   - top11 bucket 0x400 (500 keys strictly > thr bucket)
       *   - top11 bucket 0x3F8: exact count 2048 for tok 0 (fast path), 2049 for tok 1 (fallback),
       *     containing 10 keys > thr_exact and rest == thr_exact (requiring exact 2 ascending ties). */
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
        std::fprintf(stderr, "FAIL [radix_select_eq0] radix_select eq0=2048/2049 exec\n");
        return 1;
      }
      std::vector<int32_t> got_b(T_B * OUT_WB);
      loom_cuda_memcpy_d2h(stream, got_b.data(), do_b.ptr, got_b.size() * sizeof(int32_t));
      loom_cuda_stream_sync(stream);
      for (int32_t t = 0; t < T_B; ++t) {
        const int32_t qcnt = h_pos_b[t] + 1;
        const int32_t cg = std::min<int32_t>(NG_B, qcnt / R_B);
        /* Expected exact groups: 0..509 (510 gt groups) + 510, 511 (first 2 ascending eq groups) */
        for (int32_t gi = 0; gi < 512; ++gi) {
          for (int32_t r = 0; r < R_B; ++r) {
            if (got_b[t * OUT_WB + gi * R_B + r] != gi * R_B + r) {
              std::fprintf(stderr, "FAIL [radix_select_eq0] t=%d gi=%d r=%d got=%d exp=%d\n",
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
            std::fprintf(stderr, "FAIL [radix_select_eq0] t=%d partial r=%d got=%d exp=%d\n",
                         t, r, got_b[t * OUT_WB + BUD_B + r], exp_p);
            ++g_fail;
          }
        }
      }

      /* Part B: Split-Occupancy Indirect-Dispatch NVFP4 MoE at Qwen4 dimensions (D=2048, I=512, K=8, T=8):
       * tests 4 routing patterns: (0) all cnt==1 (zero cnt2/multi), (1) all cnt==2 (zero cnt1/multi),
       * (2) all cnt==8 (zero cnt1/cnt2), (3) mixed cnt=1+2+3+8 + eid=-1 + wt=0.0f
       * Every pattern MUST be 0-ULP bit-identical to T=1 reference across all T tokens */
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
              hids[t * K_M + k] = t * K_M + k; /* 64 unique experts -> all cnt==1 */
            } else if (pat == 1) {
              hids[t * K_M + k] = (t / 2) * K_M + k; /* 32 unique experts -> all cnt==2 */
            } else if (pat == 2) {
              hids[t * K_M + k] = k; /* 8 unique experts -> all cnt==8 */
            } else {
              /* Mixed cnt=1, cnt=2, cnt=3, cnt=8 + eid=-1 + wt=0.0f */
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
          std::fprintf(stderr, "FAIL [nvfp4_moe_split_occ] nvfp4_moe pat=%d batch exec\n", pat);
          return 1;
        }
        std::vector<uint16_t> ho_b(T_M * D_M), ho_1(D_M);
        loom_cuda_memcpy_d2h(stream, ho_b.data(), do_batch.ptr, ho_b.size() * 2);
        loom_cuda_stream_sync(stream);
        for (int32_t t = 0; t < T_M; ++t) {
          if (loom_dev_get_ext_qwen4()->nvfp4_moe_topk_bf16(stream, static_cast<const uint8_t*>(dx_m.ptr) + static_cast<size_t>(t) * D_M * 2, eps_m.data(), E_M, static_cast<const int32_t*>(dids_m.ptr) + t * K_M, static_cast<const float*>(dwts_m.ptr) + t * K_M, 1, K_M, D_M, I_M, do_t1.ptr) != 0 ||
              loom_cuda_memcpy_d2h(stream, ho_1.data(), do_t1.ptr, ho_1.size() * 2) != 0 ||
              loom_cuda_stream_sync(stream) != 0) {
            std::fprintf(stderr, "FAIL [nvfp4_moe_split_occ] nvfp4_moe pat=%d t=%d ref exec\n", pat, t);
            return 1;
          }
          if (std::memcmp(ho_b.data() + static_cast<size_t>(t) * D_M, ho_1.data(), D_M * 2) != 0) {
            std::fprintf(stderr, "FAIL [nvfp4_moe_split_occ] nvfp4_moe pat=%d t=%d 0-ULP mismatch vs T=1\n", pat, t);
            ++g_fail;
            break;
          }
        }
      }
    }

    /* Strict 0-ULP GQA-8 Split-K Boundary Parity (pos=0/63/250/2044 dense-vs-topk/300 + pos=-1 sink + FP64)
     *      & 32-CTA Split-Radix g_budget=0 stale-metadata guard (Metal 4 & CUDA) */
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
            /* Token 7 had pos=-1 sink -> output must be exactly 0.0 */
            for (int32_t i = 0; i < Hq * D; ++i) {
              if (bf16_to_f32_host(ho8[static_cast<size_t>(7) * Hq * D + i]) != 0.0f) {
                std::fprintf(stderr, "FAIL [21j] pos=-1 sink non-zero fp8=%d i=%d\n", fp8_mode, i);
                ++g_fail;
                break;
              }
            }
            /* FP64 numerical accuracy check on heads 0/7/8/15 for token 0 (pos=300) */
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
                check_close(fp8_mode ? "splitk_gqa_splitk_fp8_ref" : "splitk_gqa_splitk_bf16_ref",
                            bf16_to_f32_host(ho1[static_cast<size_t>(hq_i) * D + d]),
                            static_cast<float>(ref), fp8_mode ? 3e-2f : 1.5e-2f);
              }
            }
          }
        }
      }

      /* Split-Radix ng=20000 stale-metadata guard (prime with budget=64, call g_budget=0, then re-verify). */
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
        std::fprintf(stderr, "FAIL [split_radix_stale_guard] split radix g_budget=0 exec\n");
        return 1;
      }
      for (int i = 0; i < 5; ++i) {
        if (hr0[i] != -1) {
          std::fprintf(stderr, "FAIL [split_radix_stale_guard] g_budget=0 out[%d]=%d != -1\n", i, hr0[i]);
          ++g_fail;
          break;
        }
      }
      if (hr1 != hr2) {
        std::fprintf(stderr, "FAIL [split_radix_stale_guard] split radix state corrupted after g_budget=0\n");
        ++g_fail;
      }
    }

    /* 0-ULP bit-exact parity of fused BF16 hc_inject+rmsnorm_plus1 & split_gdn_conv1d_k4_pooled (CUDA & Metal) */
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
        std::fprintf(stderr, "FAIL [hc_inject_rmsnorm_fused] fused hc_inject+rmsnorm_plus1 exec\n");
        return 1;
      }
      if (o_res_ref != o_res_fus || o_n_ref != o_n_fus) {
        std::fprintf(stderr, "FAIL [hc_inject_rmsnorm_fused] fused hc_inject+rmsnorm_plus1 bit mismatch\n");
        ++g_fail;
      }
      if (!is_cuda) {
        /* Metal backend must fail closed if SM120-only MXFP8 output pointers are requested. */
        if (loom_dev_get_ext_qwen4()->hc_inject_rmsnorm_plus1_mxfp8_bf16(stream, d_sub.ptr, d_inj.ptr, INJS, d_nw.ptr, T, HC, D, 1e-6f, d_res_fus.ptr, d_norm_fus.ptr, d_norm_fus.ptr, d_norm_fus.ptr) != -1) {
          std::fprintf(stderr, "FAIL [hc_inject_rmsnorm_fused] Metal non-null MXFP8 output guard did not return -1\n");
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
            std::fprintf(stderr, "FAIL [hc_inject_rmsnorm_fused] Metal fused hc_inject+rmsnorm D=%d exec\n", td);
            return 1;
          }
          if (or_r != or_f || on_r != on_f) {
            std::fprintf(stderr, "FAIL [hc_inject_rmsnorm_fused] Metal fused hc_inject+rmsnorm D=%d bit mismatch\n", td);
            ++g_fail;
          }
        }
      }

      /* split_gdn_conv1d_k4_pooled_bf16 vs split_gdn_in + causal_conv1d_batched (0-ULP). */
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
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled bit mismatch\n");
        ++g_fail;
      }
      /* Also verify qkv_save_opt == nullptr path (has_save=0) under MTL_DEBUG_LAYER=1 / CUDA */
      d_p_fus.upload(h_pool0.data(), h_pool0.size() * 2);
      if (loom::runtime::call_desc(loom_dev_get_ext_qwen4()->split_gdn_conv1d_k4_pooled_bf16, stream, LoomSplitGdnConvDesc{.fused_bf16 = d_fus.ptr, .conv_weight_bf16 = d_cw.ptr, .conv_state_bf16 = d_p_fus.ptr, .state_in_slots = static_cast<const int32_t*>(d_in_s.ptr), .state_out_slots = static_cast<const int32_t*>(d_out_s.ptr), .cu_tokens = static_cast<const int32_t*>(d_cu.ptr), .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = HV, .apply_silu = 1, .qkv_save_opt = nullptr, .qkv_conv_out_bf16 = d_conv_f.ptr, .z_out_bf16 = d_z_f.ptr, .b_out_bf16 = d_b_f.ptr, .a_out_bf16 = d_a_f.ptr}) != 0 ||
          loom_cuda_memcpy_d2h(stream, vf.data(), d_conv_f.ptr, vf.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, pf.data(), d_p_fus.ptr, pf.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled null-save exec\n");
        return 1;
      }
      if (vr != vf || pr != pf) {
        std::fprintf(stderr, "FAIL [21k-B] split_gdn_conv1d_k4_pooled null-save bit mismatch\n");
        ++g_fail;
      }
    }

    /* Official DFlash2 HD=128 kernels: dflash_qkv_prep_ring_bf16 (plain & +1, ring & linear) +
     *      gqa_attn_dflash_ring_ex_bf16 (D=128, causal=0/1, SWA ring wrap, graph kv_len=0) */
    {
      constexpr int32_t T = 8, Hq = 16, Hkv = 2, HD = 128, ROT = 128, RING = 32, SWA = 12;
      constexpr int32_t Q_DIM = Hq * HD, KV_DIM = Hkv * HD, QKV_DIM = Q_DIM + 2 * KV_DIM;
      constexpr float THETA = 10000000.0f, EPS = 1e-6f;
      const float SCALE = 1.0f / std::sqrt(static_cast<float>(HD));
      const int32_t pos_start = 28; /* Wraps around RING=32 with zero active-window overwrite */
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

      /* gqa_attn_dflash_ring_ex_bf16 (HD=128, causal=0 & causal=1, graph kv_len=0 == explicit kv_len) vs FP64 */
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

  /* Unit Tests: SwiGLU split, DFlash grouped conv add (CUDA + Metal), and
   *      CUDA Native BF16 Register-Direct TC GEMMs, SplitK16 HC up_mix, and BF16-only HC inject+RMSNorm (+1) 0-ULP */
  {
    /* loom_dev_swiglu_split_bf16 & loom_dev_dflash_grouped_conv_add_bf16 (runs on BOTH CUDA & Metal). */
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
        std::fprintf(stderr, "FAIL [bf16_gemm_regdirect] swiglu_split_bf16 exec\n");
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
        std::fprintf(stderr, "FAIL [bf16_gemm_regdirect] dflash_grouped_conv_add_bf16 exec\n");
        return 1;
      }
      std::vector<uint16_t> o_ref(T * D), o_fus(T * D);
      if (loom_cuda_memcpy_d2h(stream, o_ref.data(), d_res_ref.ptr, o_ref.size() * 2) != 0 ||
          loom_cuda_memcpy_d2h(stream, o_fus.data(), d_res_fus.ptr, o_fus.size() * 2) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return 1;
      }
      if (o_fus != o_ref) {
        std::fprintf(stderr, "FAIL [bf16_gemm_regdirect] dflash_grouped_conv_add_bf16 bit mismatch vs unfused\n");
        ++g_fail;
      }
    }

    /* CUDA Native BF16 TC RegDirect GEMM (all dispatch buckets + 0-ULP M=1 vs M=3/7/8 invariance,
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
          std::fprintf(stderr, "FAIL [bf16_gemm_m_invariance] %s exec\n", tc.name);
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
        /* Strict 0-ULP bit-for-bit identity across M=1, M=3, M=7, and M=8 */
        if (std::memcmp(h1.data(), h8.data(), h1.size()) != 0 ||
            std::memcmp(h3.data(), h8.data(), h3.size()) != 0 ||
            std::memcmp(h7.data(), h8.data(), h7.size()) != 0) {
          std::fprintf(stderr, "FAIL [bf16_gemm_m_invariance] %s 0-ULP M=1/3/7 vs M=8 mismatch\n", tc.name);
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

      /* Non-unit alpha, non-zero beta, and bias on both RegDirect and Grid-Split-K paths. */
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
            std::fprintf(stderr, "FAIL [bf16_gemm_alpha_beta] %s exec\n", ac.name);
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

      /* Cold-stream CUDA Graph capture BEFORE eager warmup + >8 concurrent streams (Bf16SplitkScratch safety). */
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
          std::fprintf(stderr, "FAIL [bf16_gemm_cold_graph] cold-stream graph capture failed\n");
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
          std::fprintf(stderr, "FAIL [bf16_gemm_cold_graph] cold-stream CUDA Graph vs eager GSK 0-ULP mismatch\n");
          ++g_fail;
        }
        /* >8 concurrent streams exercising independent Bf16SplitkScratch slots (no slot-0 stealing). */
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
            std::fprintf(stderr, "FAIL [bf16_gemm_cold_graph] concurrent stream %d GSK mismatch\n", s);
            ++g_fail;
          }
          loom_cuda_stream_destroy(streams[s]);
        }
      }

      /* SplitK16 HC down + Wave-Balanced RegDirect HC up_mix (0-ULP T=1 vs T=8 & T=10 + unfused). */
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
          std::fprintf(stderr, "FAIL [hc_splitk16_up_mix] splitk16 hc_up_mix exec\n");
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
          std::fprintf(stderr, "FAIL [hc_splitk16_up_mix] splitk16 hc_up_mix 0-ULP T=1 vs T=8 vs T=10 mismatch\n");
          ++g_fail;
        }
        if (ho8 != horef) {
          std::fprintf(stderr, "FAIL [hc_splitk16_up_mix] splitk16 fused vs unfused hc_up_mix bit mismatch\n");
          ++g_fail;
        }
      }

      /* Pure-BF16 (out_fp8 == nullptr) HC inject (+ shared + MoE partial) + RMSNorm(+1) bit-exactness vs unfused */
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
          std::fprintf(stderr, "FAIL [hc_inject_pure_bf16] pure-BF16 hc_inject_rmsnorm exec\n");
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
          std::fprintf(stderr, "FAIL [hc_inject_pure_bf16] pure-BF16 hc_inject_rmsnorm bit mismatch vs unfused\n");
          ++g_fail;
        }
        if (hshf != hshr || hnshf != hnshr) {
          std::fprintf(stderr, "FAIL [hc_inject_pure_bf16] pure-BF16 hc_inject_shared_rmsnorm bit mismatch vs unfused\n");
          ++g_fail;
        }
        if (hpf != hshr || hnpf != hnshr) {
          std::fprintf(stderr, "FAIL [hc_inject_pure_bf16] pure-BF16 moe_partial_hc_inject_shared_rmsnorm bit mismatch vs unfused\n");
          ++g_fail;
        }
      }
    }
  }

  /* Metal partial_out_f32 16B alignment guard: aligned pointer MUST succeed (0), +4B shifted
   *        in-bounds pointer MUST be rejected (-1) cleanly without executing misaligned float4 loads */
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
      std::fprintf(stderr, "FAIL [metal_partial_align16] Metal aligned partial_out_f32 failed (rc=%d)\n", ok_rc);
      ++g_fail;
    } else if (mis_rc == 0) {
      std::fprintf(stderr, "FAIL [metal_partial_align16] Metal accepted +4B misaligned in-bounds partial_out_f32\n");
      ++g_fail;
    } else {
      std::printf("[Test] [metal_partial_align16] Metal partial_out 16B alignment guard PASSED (aligned=0, +4B=%d)\n", mis_rc);
    }
  }

  /* Metal NVFP4 MoE uniq_dn_multi (I != 512) wt==0.0f MUST zero partial_out (no stale prior-layer leakage). */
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
    /* All 4 tokens route slot 0 -> expert 0 (cnt=4 triggers nvfp4_moe_uniq_dn_multi_k with I=128!=512), slot 1 -> -1. */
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
      std::fprintf(stderr, "FAIL [metal_moe_wt0_zeroing] dirty NVFP4 MoE pass exec\n");
      ++g_fail;
    }
    /* Pass 2: token 2 has wt=0.0f -> partial_out for token 2 MUST be explicitly zeroed */
    if (loom_dev_get_ext_qwen4()->nvfp4_moe_router_topk_bf16(stream, d_x.ptr, nullptr, exps.data(), E, 0, static_cast<int32_t*>(d_ids.ptr), static_cast<float*>(d_wts2.ptr), T, K, D, I, nullptr, &partial_sentinel) != 0 ||
        partial_sentinel == nullptr) {
      std::fprintf(stderr, "FAIL [metal_moe_wt0_zeroing] zero-weight NVFP4 MoE partial pass exec\n");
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
        std::fprintf(stderr, "FAIL [metal_moe_wt0_zeroing] partial_hc_inject exec\n");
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
          std::fprintf(stderr, "FAIL [metal_moe_wt0_zeroing] stale partial_out leaked on wt==0.0f! max_t0=%.6f max_t2=%.6f\n",
                       max_t0, max_t2);
          ++g_fail;
        } else {
          std::printf("[Test] [metal_moe_wt0_zeroing] Metal NVFP4 MoE uniq_dn_multi wt==0 zeroing PASSED (max_t0=%.4f max_t2=0)\n",
                      max_t0);
        }
      }
    }
  }

  /* CUDA live LoomGraphRunner + mapped publish_pkt_and_signal counter lockstep across warmup,
   *      graph capture, cached replay, and post-submit exception */
  if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && !loom_device_is_unified_memory()) {
    DevBuf d_src, d_pkt_mapped, d_flag_mapped;
    if (!d_src.alloc(64u) || !d_pkt_mapped.alloc_host_mapped(64u, nullptr) ||
        !d_flag_mapped.alloc_host_mapped(64u, nullptr)) {
      std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] alloc mapped signal buffers\n");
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
        std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] step 1 warmup seq=%u flag=%u tok=%d\n", step_signal_seq, *h_flag, h_pkt[0]);
        ++g_fail;
      }
      /* Step 2: graph capture + first launch -> flag=2, seq=2, tok=222 (capture MUST NOT double-increment) */
      if (run_one_mapped_step(222, false) != LOOM_OK || step_signal_seq != 2u || *h_flag != 2u || h_pkt[0] != 222 ||
          runner.total_captures() != 1u) {
        std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] step 2 capture seq=%u flag=%u tok=%d cap=%llu\n",
                     step_signal_seq, *h_flag, h_pkt[0], static_cast<unsigned long long>(runner.total_captures()));
        ++g_fail;
      }
      /* Step 3: cached graph replay -> flag=3, seq=3, tok=333 */
      if (run_one_mapped_step(333, false) != LOOM_OK || step_signal_seq != 3u || *h_flag != 3u || h_pkt[0] != 333 ||
          runner.total_replays() != 1u) {
        std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] step 3 replay seq=%u flag=%u tok=%d rep=%llu\n",
                     step_signal_seq, *h_flag, h_pkt[0], static_cast<unsigned long long>(runner.total_replays()));
        ++g_fail;
      }
      /* Step 4: post-submit exception -> seq poisoned, step_signal_seq STILL latched to 4 */
      bool poisoned = false;
      bool mutated = true;
      struct NullSink { void set_last_error_detail(const char*) {} } sink{};
      const LoomStatus st4 = loom::speculative::run_post_mutation_guarded(
          &sink, mutated, [&]() noexcept { poisoned = true; },
          [&]() -> LoomStatus { return run_one_mapped_step(444, /*throw_after_submit=*/true); });
      if (st4 != LOOM_ERR_SEQ_CORRUPT || !poisoned || step_signal_seq != 4u) {
        std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] step 4 post-submit throw st=%d poisoned=%d seq=%u\n",
                     static_cast<int>(st4), poisoned ? 1 : 0, step_signal_seq);
        ++g_fail;
      }
      /* Step 5: next sequence MUST wait for target=5 and read 555 (NEVER stale 444). */
      if (run_one_mapped_step(555, false) != LOOM_OK || step_signal_seq != 5u || *h_flag != 5u || h_pkt[0] != 555) {
        std::fprintf(stderr, "FAIL [cuda_graph_mapped_signal] step 5 recovery seq=%u flag=%u tok=%d\n", step_signal_seq, *h_flag, h_pkt[0]);
        ++g_fail;
      } else {
        std::printf("[Test] [cuda_graph_mapped_signal] CUDA LoomGraphRunner + mapped signal lockstep PASSED (seq=%u flag=%u tok=%d)\n",
                    step_signal_seq, *h_flag, h_pkt[0]);
      }
    }
  }


  return finish_qwen4_test_stream("qwen4_fused_prep_ops", stream);
}
