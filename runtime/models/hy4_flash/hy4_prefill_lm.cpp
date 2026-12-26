#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace loom {

LoomStatus Hy4FlashModel::forward_seq_prefill_layer_major(SeqState& seq,
                                           const int32_t* token_ids,
                                           int32_t T_all,
                                           int32_t pos0,
                                           int32_t* out_pred_token) {
  const int32_t end_pos_est = pos0 + T_all;
  const int32_t kSub =
      (end_pos_est > 524288) ? 128 : ((end_pos_est > 262144) ? 256 : ((end_pos_est > 65536) ? 512 : 1024));
  const int32_t C = (T_all + kSub - 1) / kSub;
  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  const int32_t L_DIM = cfg_.routed_expert_hidden_size;
  const int32_t K_TOK = cfg_.num_experts_per_tok;

  LoomStatus st = ensure_seq_kv(seq, pos0 + T_all, kSub);
  if (st != LOOM_OK) return st;
  st = ensure_scratch(kSub);
  if (st != LOOM_OK) return st;
  st = ensure_head_scratch(1);
  if (st != LOOM_OK) return st;

  const uint64_t l1_b = shuttle_.hw().l1_budget_bytes;
  const uint32_t stage_cap =
      (l1_b > 0 && l1_b <= 10ULL * 1024 * 1024 * 1024)
          ? 8u
          : ((l1_b > 0 && l1_b <= 18ULL * 1024 * 1024 * 1024) ? 16u : 32u);
  const size_t xlat_all_bytes = static_cast<size_t>(T_all) * static_cast<size_t>(L_DIM) * sizeof(uint16_t);
  const size_t rlat_f64_bytes = static_cast<size_t>(T_all) * static_cast<size_t>(L_DIM) * sizeof(double);
  const uint64_t stage_need = expert_cache_.prefill_staging_growth_bytes(stage_cap);
  /* Reuse d_lm_xlat in-place as Sub-pass C's BF16 routed output (disjoint lifetimes!) -> net +3 KiB/tok for 0-ULP FP64! */
  const uint64_t lm_vram_need = static_cast<uint64_t>(xlat_all_bytes + rlat_f64_bytes) + stage_need;
  if (lm_vram_need > 0) {
    drain_pending_promote();
    shuttle_.ensure_l1_capacity(lm_vram_need, memory::ObjectClass::kScratch,
                                expert_cache_, compute_stream_, &vram_used_bytes_);
  }
  if (!expert_cache_.ensure_prefill_staging(stage_cap)) {
    /* Graceful fallback to Chunk-Major if VRAM is extremely constrained. */
    int32_t off = 0;
    while (off < T_all) {
      const int32_t n = std::min(kSub, T_all - off);
      int32_t tmp_pred = 0;
      st = forward_seq_multi(seq, token_ids + off, n, pos0 + off, false,
                             (off + n == T_all) ? out_pred_token : &tmp_pred, false, true);
      if (st != LOOM_OK) return st;
      seq.kv_len = pos0 + off + n;
      seq.token_history.insert(seq.token_history.end(), token_ids + off, token_ids + off + n);
      off += n;
    }
    return LOOM_OK;
  }

  DevBuf d_lm_xlat, d_lm_routed_f64;
  if (!d_lm_xlat.alloc(xlat_all_bytes, &vram_used_bytes_) ||
      !d_lm_routed_f64.alloc(rlat_f64_bytes, &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }

  std::fprintf(stderr,
               "[Loom][Shuttle] Layer-Major Prefill: T=%d (%d chunks x <=%d, L3=%s) — streaming each layer's MoE ONCE!\n",
               T_all, C, kSub, shuttle_.is_experts_l3_tiered() ? "ON" : "OFF");

  auto& s = scratch_;
  if (dfly_drafter_.loaded()) {
    s.dfly_step_topk_captured.assign(static_cast<size_t>(dfly_drafter_.num_layers()), 0u);
    s.dfly_step_topk_rows = 1;
  }
  if (profile_enabled_) step_prof_ = StepProfile{};
  expert_cache_.begin_step(false, 0u);
  shuttle_.begin_expert_step();
  shuttle_.begin_forward_step(copy_stream_);

  /* Append token_ids to seq.token_history up front so Engram lookback is exact for EVERY chunk c=0..C-1! */
  const size_t old_hist_sz = seq.token_history.size();
  seq.token_history.insert(seq.token_history.end(), token_ids, token_ids + T_all);
  bool committed = false;
  struct HistRollback {
    std::vector<int32_t>* h; size_t old_sz; bool* ok;
    ~HistRollback() { if (!(*ok)) h->resize(old_sz); }
  } hist_guard{&seq.token_history, old_hist_sz, &committed};

  /* Host activation buffers (~34 KiB/token = 140 MiB at 4K; best-effort cudaHostRegister for 44.5 GB/s DMA!). */
  const size_t res_tok_elems = static_cast<size_t>(HC) * static_cast<size_t>(D);
  std::vector<uint16_t> h_res_all(static_cast<size_t>(T_all) * res_tok_elems);
  std::vector<uint16_t> h_shared_all(static_cast<size_t>(T_all) * static_cast<size_t>(D));
  std::vector<float> h_post_gates_all(static_cast<size_t>(T_all) * static_cast<size_t>(HC));
  std::vector<int32_t> h_ids_all(static_cast<size_t>(T_all) * static_cast<size_t>(K_TOK));
  std::vector<float> h_wts_all(static_cast<size_t>(T_all) * static_cast<size_t>(K_TOK));
  struct HostPinGuard {
    void* p1 = nullptr;
    void* p2 = nullptr;
    ~HostPinGuard() {
      if (p2) loom_cuda_host_unregister(p2);
      if (p1) loom_cuda_host_unregister(p1);
    }
  } host_pin_guard{};
  if (loom_cuda_host_register(h_res_all.data(), h_res_all.size() * sizeof(uint16_t)) == 0) {
    host_pin_guard.p1 = h_res_all.data();
  }
  if (loom_cuda_host_register(h_shared_all.data(), h_shared_all.size() * sizeof(uint16_t)) == 0) {
    host_pin_guard.p2 = h_shared_all.data();
  }

  /* 1. Token Embedding across chunks c = 0 .. C-1 (with vision embedding splicing) */
  for (int32_t c = 0; c < C; ++c) {
    const int32_t c_off = c * kSub;
    const int32_t c_n = std::min(kSub, T_all - c_off);
    std::memcpy(s.h_step_tokens.as<int32_t>(), token_ids + c_off, static_cast<size_t>(c_n) * sizeof(int32_t));
    if (loom_cuda_memcpy_h2d(compute_stream_, s.d_token_ids.ptr, s.h_step_tokens.as<void>(),
                             static_cast<size_t>(c_n) * 4) != 0 ||
        loom_cuda_embed_lookup_ihc(compute_stream_, embed_tokens_dev(),
                                   static_cast<const int32_t*>(s.d_token_ids.ptr),
                                   c_n, cfg_.vocab_size, D, HC, s.d_residual.ptr) != 0 ||
        inject_vision_embeddings(compute_stream_, seq, pos0 + c_off, c_n) != LOOM_OK ||
        loom_cuda_memcpy_d2h(compute_stream_,
                             h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                             s.d_residual.ptr,
                             static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const bool has_vision_scratch = (s.d_rope_positions.ptr != nullptr);
  const int32_t* d_pos0_ptr = static_cast<const int32_t*>(s.d_step_pos_kvlen.ptr);
  const int32_t* d_rope_pos_ptr =
      has_vision_scratch ? static_cast<const int32_t*>(s.d_rope_positions.ptr)
                         : static_cast<const int32_t*>(s.d_positions.ptr);
  auto upload_chunk_meta = [&](int32_t c_pos0, int32_t c_n, bool& out_use_mrope) -> LoomStatus {
    auto* h_pos = s.h_step_positions.as<int32_t>();
    auto* h_rope_pos = has_vision_scratch ? s.h_step_rope_positions.as<int32_t>() : nullptr;
    auto* h_mrope_pos = has_vision_scratch ? s.h_step_mrope_positions.as<int32_t>() : nullptr;
    auto* h_pk = s.h_step_pos_kvlen.as<int32_t>();
    out_use_mrope = false;
    for (int32_t t = 0; t < c_n; ++t) {
      h_pos[t] = c_pos0 + t;
      if (has_vision_scratch) {
        if (seq.has_vision()) {
          int32_t p3[3];
          seq.mrope_pos_for(c_pos0 + t, p3);
          h_rope_pos[t] = p3[0];
          h_mrope_pos[static_cast<size_t>(t) * 3ULL + 0] = p3[0];
          h_mrope_pos[static_cast<size_t>(t) * 3ULL + 1] = p3[1];
          h_mrope_pos[static_cast<size_t>(t) * 3ULL + 2] = p3[2];
          if (p3[0] != p3[1] || p3[0] != p3[2]) out_use_mrope = true;
        } else {
          h_rope_pos[t] = c_pos0 + t;
        }
      }
    }
    h_pk[0] = c_pos0;
    h_pk[1] = c_pos0 + c_n;
    h_pk[2] = 0;
    h_pk[3] = 0;
    if (loom_cuda_memcpy_h2d(compute_stream_, s.d_positions.ptr, h_pos, static_cast<size_t>(c_n) * 4) != 0 ||
        (has_vision_scratch && loom_cuda_memcpy_h2d(compute_stream_, s.d_rope_positions.ptr, h_rope_pos,
                                                    static_cast<size_t>(c_n) * 4) != 0) ||
        (out_use_mrope && loom_cuda_memcpy_h2d(compute_stream_, s.d_mrope_positions.ptr, h_mrope_pos,
                                               static_cast<size_t>(c_n) * 3ULL * 4ULL) != 0) ||
        loom_cuda_memcpy_h2d(compute_stream_, s.d_step_pos_kvlen.ptr, h_pk, 4 * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };

  /* 2. Outer Layer Loop l = 0 .. active_num_layers_ - 1 */
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto layer_lease = shuttle_.acquire_layer(l, compute_stream_, copy_stream_);
    if (!layer_lease.ok) return LOOM_ERR_CUDA;
    if (layer_lease.rebound) {
      bind_layer_blob(l, layer_lease.l1_ptr);
    }
    LayerLeaseGuard lease_guard{&shuttle_, layer_lease, compute_stream_};

    const Hy4LayerGpu& lg = layers_[l];
    const void* q_pe_ptr = static_cast<const uint8_t*>(s.d_q.ptr) + static_cast<size_t>(lg.qk_nope_dim) * 2;
    const auto* d_pos_ptr = static_cast<const int32_t*>(s.d_positions.ptr);

    auto run_chunk_attention_to_mlp_norm = [&](int32_t c, int32_t c_off, int32_t c_n) -> LoomStatus {
      const int32_t c_pos0 = pos0 + c_off;
      const int32_t c_new_kv = c_pos0 + c_n;
      const bool is_last_c = (c == C - 1);
      bool c_use_mrope = false;
      LoomStatus cst = upload_chunk_meta(c_pos0, c_n, c_use_mrope);
      if (cst != LOOM_OK) return cst;
      const int32_t* c_mrope_ptr = c_use_mrope ? static_cast<const int32_t*>(s.d_mrope_positions.ptr) : nullptr;
      if (loom_cuda_memcpy_h2d(compute_stream_, s.d_residual.ptr,
                               h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                               static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (lg.engram.present) {
        const uint64_t tp_e0 = profile_enabled_ ? pal::monotonic_ns() : 0;
        cst = run_engram_layer(lg, seq, token_ids + c_off, c_n, c_pos0, nullptr, /*allow_prefetcher=*/false);
        if (profile_enabled_) step_prof_.engram_ms += static_cast<double>(pal::monotonic_ns() - tp_e0) / 1e6;
        if (cst != LOOM_OK) return cst;
      }
      const uint64_t tp_a0 = profile_enabled_ ? pal::monotonic_ns() : 0;
      if ((cst = run_mla_pre_proj(compute_stream_, lg, c_n, /*use_dual_qkv=*/false,
                                  d_rope_pos_ptr, c_mrope_ptr)) != LOOM_OK) return cst;

      if (lg.is_swa) {
        if ((cst = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_rope_pos_ptr, d_pos0_ptr,
                                          c_n, seq.swa_ring_cap, seq.swa_kv_mxfp8[l].ptr, nullptr, nullptr,
                                          c_mrope_ptr)) != LOOM_OK ||
            (cst = run_mla_dense_attn(compute_stream_, lg, s.d_q_abs.ptr, q_pe_ptr, d_pos_ptr, c_n,
                                      nullptr, c_new_kv, seq.swa_ring_cap, lg.sliding_window, nullptr,
                                      seq.swa_kv_mxfp8[l].ptr, nullptr, nullptr, s.d_out_lat.ptr)) != LOOM_OK) {
          return cst;
        }
      } else {
        auto& hpool = seq.hisparse[l];
        if ((cst = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_rope_pos_ptr, nullptr,
                                          c_n, /*ring_cap=*/0, s.d_new_kv_mxfp8.ptr, nullptr, nullptr,
                                          c_mrope_ptr)) != LOOM_OK) {
          return cst;
        }
        if (!hpool.append_kv_mxfp8(compute_stream_, c_pos0, c_n, s.d_new_kv_mxfp8.ptr)) return LOOM_ERR_OOM_VRAM;
        if (lg.indexer.present) {
          const auto iv = lg.indexer.view();
          std::vector<int32_t> c_grp_mrope;
          const bool has_c_grp_mrope = build_indexer_group_mrope(
              seq, c_pos0, c_n, cfg_.compressed_indexer_compress_ratio, c_grp_mrope);
          if (loom_cuda_gemm_bf16(compute_stream_, s.d_normed.ptr, iv.token_key_proj, nullptr,
                                  c_n, 128, D, 1.0f, 0.0f, s.d_idx_tok_k.ptr) != 0 ||
              loom_cuda_rmsnorm_bf16(compute_stream_, s.d_idx_tok_k.ptr, iv.token_key_norm,
                                     c_n, 128, cfg_.rms_norm_eps, s.d_idx_tok_k_norm.ptr) != 0 ||
              !hpool.update_indexer_groups(compute_stream_, c_pos0, c_n, s.d_idx_tok_k_norm.ptr, iv,
                                           cfg_.rms_norm_eps, lg.rope_theta,
                                           s.d_idx_raw_groups.ptr, s.d_idx_grp_pos.ptr,
                                           has_c_grp_mrope ? c_grp_mrope.data() : nullptr,
                                           cfg_.mrope_section[1], cfg_.mrope_section[2])) {
            return LOOM_ERR_CUDA;
          }
        }
        if (!hpool.should_use_sparse(c_new_kv) || !lg.indexer.present) {
          if ((cst = run_mla_dense_attn(compute_stream_, lg, s.d_q_abs.ptr, q_pe_ptr, d_pos_ptr, c_n,
                                        nullptr, c_new_kv, /*ring_cap=*/0, 0, nullptr,
                                        hpool.hot_kv_mxfp8_dev(), nullptr, nullptr, s.d_out_lat.ptr)) != LOOM_OK) {
            return cst;
          }
        } else if ((cst = run_dsa_sparse_attend(compute_stream_, l, lg, hpool, s.d_q_abs.ptr, q_pe_ptr,
                                                s.d_q_c.ptr, s.d_normed.ptr, d_pos_ptr, c_pos0, c_n, c_new_kv,
                                                s.d_new_kv_mxfp8.ptr, nullptr, nullptr, s.d_out_lat.ptr,
                                                /*allow_gpu_fastpath=*/kv_prefetch_enabled_,
                                                /*warm_seed_last=*/(is_last_c && kv_prefetch_enabled_),
                                                /*dfly_src_row0=*/c_n - 1, /*dfly_cnt=*/is_last_c ? 1 : 0,
                                                /*dfly_dst_row=*/0, /*dfly_alloc_rows=*/1, nullptr,
                                                d_rope_pos_ptr, c_mrope_ptr)) != LOOM_OK) {
          return cst;
        }
      }

      /* Post-Attention -> iHC_post -> iHC_pre_rmsnorm(MLP) */
      if ((cst = run_post_attn_to_mlp_norm(compute_stream_, lg, c_n, /*allow_mxfp8_reuse=*/false)) != LOOM_OK) {
        return cst;
      }
      if (profile_enabled_) step_prof_.attn_enq_ms += static_cast<double>(pal::monotonic_ns() - tp_a0) / 1e6;
      return LOOM_OK;
    };

    if (lg.is_dense_mlp) {
      /* Layer 0 Dense MLP across all chunks c = 0 .. C-1 */
      for (int32_t c = 0; c < C; ++c) {
        const int32_t c_off = c * kSub;
        const int32_t c_n = std::min(kSub, T_all - c_off);
        st = run_chunk_attention_to_mlp_norm(c, c_off, c_n);
        if (st != LOOM_OK) return st;
        void* mlp_final = nullptr;
        if ((st = run_dense_mlp_block(compute_stream_, lg, c_n, mlp_final)) != LOOM_OK) return st;
        if (hy4_ops_->ihc_post(compute_stream_, mlp_final, static_cast<const float*>(s.d_post_gates.ptr), c_n, HC, D, s.d_residual.ptr) != 0 ||
            loom_cuda_memcpy_d2h(compute_stream_,
                                 h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                                 s.d_residual.ptr,
                                 static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0 ||
            loom_cuda_stream_sync(compute_stream_) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      continue;
    }

    /* === MoE Layer l (1..41): Sub-pass A (Attention + Shared MLP + Router across all C chunks) === */
    for (int32_t c = 0; c < C; ++c) {
      const int32_t c_off = c * kSub;
      const int32_t c_n = std::min(kSub, T_all - c_off);
      st = run_chunk_attention_to_mlp_norm(c, c_off, c_n);
      if (st != LOOM_OK) return st;

      /* Run Shared MLP + Router + routed_down_proj while s.d_normed is hot in VRAM! */
      void* d_xlat_dst = static_cast<uint8_t*>(d_lm_xlat.ptr) +
                         static_cast<size_t>(c_off) * static_cast<size_t>(L_DIM) * sizeof(uint16_t);
      if ((st = run_mlp_gpu(compute_stream_, s.d_normed.ptr, c_n,
                            lg.shared_gate, lg.shared_up, lg.shared_down,
                            lg.shared_gate_lin, lg.shared_up_lin, lg.shared_down_lin,
                            0.0f, s.d_shared_out.ptr)) != LOOM_OK ||
          (st = run_router_and_down(compute_stream_, lg, c_n, s.d_topk_ids.ptr,
                                    s.d_topk_weights.ptr, d_xlat_dst)) != LOOM_OK) {
        return st;
      }

      if (loom_cuda_memcpy_d2h(compute_stream_,
                               h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                               s.d_residual.ptr,
                               static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_,
                               h_shared_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(D),
                               s.d_shared_out.ptr,
                               static_cast<size_t>(c_n) * static_cast<size_t>(D) * sizeof(uint16_t)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_,
                               h_post_gates_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(HC),
                               s.d_post_gates.ptr,
                               static_cast<size_t>(c_n) * static_cast<size_t>(HC) * sizeof(float)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_,
                               h_ids_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(K_TOK),
                               s.d_topk_ids.ptr,
                               static_cast<size_t>(c_n) * static_cast<size_t>(K_TOK) * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_,
                               h_wts_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(K_TOK),
                               s.d_topk_weights.ptr,
                               static_cast<size_t>(c_n) * static_cast<size_t>(K_TOK) * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(compute_stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* === Sub-pass B: SINGLE Layer-Wide MoE Pass across ALL T_all tokens (1x NVMe + 1x PCIe!) === */
    const uint64_t tp_pb0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    const int32_t E = cfg_.n_routed_experts;
    std::vector<int32_t> eid_to_slot(static_cast<size_t>(E), -1);
    std::vector<GroupedExpert> buckets;
    buckets.reserve(static_cast<size_t>(E));
    for (int32_t t = 0; t < T_all; ++t) {
      for (int32_t k = 0; k < K_TOK; ++k) {
        const int32_t eid = h_ids_all[static_cast<size_t>(t) * K_TOK + k];
        int32_t slot = eid_to_slot[static_cast<size_t>(eid)];
        if (slot < 0) {
          slot = static_cast<int32_t>(buckets.size());
          eid_to_slot[static_cast<size_t>(eid)] = slot;
          GroupedExpert ge{};
          ge.eid = eid;
          buckets.push_back(std::move(ge));
        }
        buckets[static_cast<size_t>(slot)].assigns.push_back({t, h_wts_all[static_cast<size_t>(t) * K_TOK + k]});
      }
    }
    std::vector<GroupedExpert> gpu_hits, misses;
    gpu_hits.reserve(buckets.size());
    misses.reserve(buckets.size());
    const float touch_w = 2.0f / static_cast<float>(T_all);
    for (auto& ge : buckets) {
      blocks::GpuExpertView view{};
      bool hit = false;
      for (size_t i = 0; i < ge.assigns.size(); ++i) {
        hit = expert_cache_.lookup_and_touch(l, static_cast<uint32_t>(ge.eid), &view, /*record_stats=*/true, touch_w);
      }
      ge.gpu_view = view;
      if (hit) gpu_hits.push_back(std::move(ge));
      else misses.push_back(std::move(ge));
    }
    auto by_eid = [](const GroupedExpert& a, const GroupedExpert& b) { return a.eid < b.eid; };
    std::sort(gpu_hits.begin(), gpu_hits.end(), by_eid);
    std::sort(misses.begin(), misses.end(), by_eid);

    if (profile_enabled_) {
      step_prof_.uniq_hits += static_cast<uint32_t>(gpu_hits.size());
      step_prof_.uniq_misses += static_cast<uint32_t>(misses.size());
      for (const auto& ge : gpu_hits) step_prof_.assign_hits += static_cast<uint32_t>(ge.assigns.size());
      for (const auto& ge : misses) step_prof_.assign_misses += static_cast<uint32_t>(ge.assigns.size());
    }

    /* Launch Layer l L3 NVMe reads ONCE in background while GPU computes L1 Hits! */
    moe_miss_eids_.clear();
    moe_l2_hit_idxs_.clear();
    moe_l2_handles_.clear();
    moe_l3_miss_idxs_.clear();
    moe_l3_handles_.clear();
    if (!misses.empty()) {
      moe_miss_eids_.reserve(misses.size());
      for (const auto& ge : misses) moe_miss_eids_.push_back(ge.eid);
      if (!shuttle_.prepare_layer_experts(l, moe_miss_eids_.data(), moe_miss_eids_.size(),
                                          moe_l2_hit_idxs_, moe_l2_handles_, moe_l3_miss_idxs_,
                                          nullptr, /*prefill_transient=*/true)) {
        return LOOM_ERR_IO;
      }
    }
    L2PinGuard l2_pin_guard{misses.empty() ? nullptr : &shuttle_, nullptr};

    /* Temporarily swap s.d_routed_lat_f64 -> d_lm_routed_f64 for deterministic, L1-hit-invariant FP64 MoE! */
    std::swap(s.d_routed_lat_f64, d_lm_routed_f64);
    struct RoutedSwapGuard {
      DevBuf* a; DevBuf* b;
      ~RoutedSwapGuard() { std::swap(*a, *b); }
    } routed_swap{&s.d_routed_lat_f64, &d_lm_routed_f64};

    if (loom_cuda_memset(compute_stream_, s.d_routed_lat_f64.ptr, 0, rlat_f64_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }

    /* Execute L1 GPU Hits in row-bounded batches (<= 16384 rows -> bounded VRAM on 8G..32G!). */
    constexpr int32_t kMaxBatchRows = 16384;
    for (size_t hit_cur = 0; hit_cur < gpu_hits.size();) {
      moe_hit_pack_.reset();
      int32_t cur_row = 0;
      while (hit_cur < gpu_hits.size()) {
        const int32_t add_r = static_cast<int32_t>(gpu_hits[hit_cur].assigns.size());
        if (cur_row > 0 && cur_row + add_r > kMaxBatchRows) break;
        cur_row = moe_hit_pack_.append(gpu_hits[hit_cur].gpu_view, gpu_hits[hit_cur].assigns);
        ++hit_cur;
      }
      st = run_gpu_grouped_experts(compute_stream_, 0, d_lm_xlat.ptr,
                                   moe_hit_pack_.views, moe_hit_pack_.offsets,
                                   moe_hit_pack_.row_to_tok.data(), moe_hit_pack_.row_weights.data(), cur_row,
                                   /*use_f64_acc=*/true, /*zero_init_num_tokens=*/0);
      if (st != LOOM_OK) return st;
      if (loom_cuda_event_record(ev_stage_consumed_[0], compute_stream_) != 0) return LOOM_ERR_CUDA;
      if (hit_cur < gpu_hits.size() && loom_cuda_event_sync(ev_stage_consumed_[0]) != 0) return LOOM_ERR_CUDA;
    }

    if ((st = stream_path_b_misses(l, d_lm_xlat.ptr, misses, !gpu_hits.empty(), kMaxBatchRows,
                                   l2_pin_guard)) != LOOM_OK) {
      return st;
    }

    /* Sub-pass B no longer reads d_lm_xlat -> convert FP64 routed output directly into d_lm_xlat in-place! */
    if (hy4_ops_->add_f64_to_bf16(compute_stream_, static_cast<const double*>(s.d_routed_lat_f64.ptr), nullptr, static_cast<int64_t>(T_all) * static_cast<int64_t>(L_DIM), d_lm_xlat.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (profile_enabled_) {
      step_prof_.gpu_moe_enq_ms += static_cast<double>(pal::monotonic_ns() - tp_pb0) / 1e6;
    }

    /* === Sub-pass C: routed_up_proj + combine + iHC_post(MLP) across all C chunks === */
    for (int32_t c = 0; c < C; ++c) {
      const int32_t c_off = c * kSub;
      const int32_t c_n = std::min(kSub, T_all - c_off);
      const void* rlat_slice = static_cast<const uint8_t*>(d_lm_xlat.ptr) +
                               static_cast<size_t>(c_off) * static_cast<size_t>(L_DIM) * sizeof(uint16_t);
      if (loom_cuda_memcpy_h2d(compute_stream_, s.d_residual.ptr,
                               h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                               static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0 ||
          loom_cuda_memcpy_h2d(compute_stream_, s.d_shared_out.ptr,
                               h_shared_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(D),
                               static_cast<size_t>(c_n) * static_cast<size_t>(D) * sizeof(uint16_t)) != 0 ||
          loom_cuda_memcpy_h2d(compute_stream_, s.d_post_gates.ptr,
                               h_post_gates_all.data() + static_cast<size_t>(c_off) * static_cast<size_t>(HC),
                               static_cast<size_t>(c_n) * static_cast<size_t>(HC) * sizeof(float)) != 0 ||
          run_dense_linear(compute_stream_, rlat_slice, lg.routed_up_proj, nullptr,
                           c_n, D, L_DIM, 1.0f, 1.0f, s.d_shared_out.ptr) != LOOM_OK ||
          run_combine_norm_and_ihc_post(compute_stream_, lg, c_n, s.d_shared_out.ptr) != LOOM_OK) {
        return LOOM_ERR_CUDA;
      }
      if (l + 1 < active_num_layers_ &&
          loom_cuda_memcpy_d2h(compute_stream_,
                               h_res_all.data() + static_cast<size_t>(c_off) * res_tok_elems,
                               s.d_residual.ptr,
                               static_cast<size_t>(c_n) * res_tok_elems * sizeof(uint16_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    }
  }

  /* 3. Final Head on last token (already live in s.d_residual after Layer 41 last chunk C-1!) */
  const int32_t last_c_n = T_all - (C - 1) * kSub;
  const void* head_res = static_cast<const uint8_t*>(s.d_residual.ptr) +
                         static_cast<size_t>(last_c_n - 1) * res_tok_elems * sizeof(uint16_t);
  int32_t* h_toks_ptr = s.h_next_tok.as<int32_t>();
  if ((st = run_final_head_argmax(compute_stream_, head_res, 1)) != LOOM_OK ||
      loom_cuda_memcpy_d2h(compute_stream_, h_toks_ptr, s.d_next_tok.ptr, sizeof(int32_t)) != 0 ||
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }

  const uint32_t n_prom = run_sync_promote(/*is_prefill=*/true);
  if (profile_enabled_) {
    std::fprintf(stderr,
                 "[Loom][PROFILE] T=%d (layer-major,chunks=%d) | engram=%.2f attn_enq=%.2f gpu_moe_enq=%.2f "
                 "| promote=%u exp | uniq_hit=%u uniq_miss=%u assign_hit=%u assign_miss=%u\n",
                 T_all, C, step_prof_.engram_ms, step_prof_.attn_enq_ms, step_prof_.gpu_moe_enq_ms,
                 n_prom, step_prof_.uniq_hits, step_prof_.uniq_misses,
                 step_prof_.assign_hits, step_prof_.assign_misses);
  }

  committed = true;
  seq.kv_len = pos0 + T_all;
  seq.release_consumed_vision_embeddings();
  *out_pred_token = h_toks_ptr[0];
  return LOOM_OK;
}


}  // namespace loom
