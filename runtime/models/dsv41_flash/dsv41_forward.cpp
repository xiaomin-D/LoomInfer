#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace loom {

namespace {

constexpr int32_t kDsv41PrefillChunkSize = 512;

}  // namespace

int32_t Dsv41FlashModel::adaptive_prefill_chunk(int32_t cur_pos) {
  if (cur_pos >= 262144) return 64;
  if (cur_pos >= 131072) return 128;
  if (cur_pos >= 65536) return 256;
  return kDsv41PrefillChunkSize;
}

LoomStatus Dsv41FlashModel::run_block(Dsv41SequenceState& seq,
                                      const Dsv41LayerGpu& layer,
                                      void* inout_h_bf16,
                                      float* inout_pre_mix_f32,
                                      int32_t T,
                                      int32_t start_pos,
                                      DevBuf* staged_win_kv_out,
                                      bool non_destructive) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const float eps = cfg_.rms_norm_eps;

  using Clock = std::chrono::steady_clock;
  const auto t_att0 = profile_enabled_ ? Clock::now() : Clock::time_point{};
  /* 1. Attention sub-block with single-pass mHC lag (uses incoming pre_mix; emits attn_pre for FFN!). */
  LoomStatus st = run_hc_mix_pre_norm(inout_h_bf16, inout_pre_mix_f32,
                                      layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.attn_norm,
                                      T, static_cast<float*>(d_hc_pre_next_.ptr), nullptr);
  if (st != LOOM_OK) return st;

  /* 1b. Optional Precision-Gated Pre-Attention L3 -> L2 NVMe Lookahead (0-ULP invariant, 0 extra VRAM).
   *     Opt-in via LOOM_DSV41_L3_LOOKAHEAD_K (1..4) + LOOM_DSV41_L3_LOOKAHEAD_MIN_W (default 0.25)
   *     so 17.9 MiB MXFP4 experts are only prefetched when pre-attention router confidence is high. */
  const uint32_t l3_la_k = l3_lookahead_k_cfg_;
  if (shuttle_.is_experts_l3_tiered() && l3_la_k > 0u && T > 0 && T <= 8 &&
      layer.gate_weight.ptr != nullptr) {
    const float min_w = l3_lookahead_min_w_;
    const int32_t E = static_cast<int32_t>(layer.num_routed_experts);
    const int32_t K = static_cast<int32_t>(layer.num_experts_per_tok);
    const int32_t total_slots = T * K;
    if (loom_dsv41_hc_pre_bf16(compute_stream_, inout_h_bf16,
                               static_cast<const float*>(d_hc_pre_next_.ptr), T, HC, D, d_sub_out_.ptr) == 0 &&
        loom_cuda_rmsnorm_bf16(compute_stream_, d_sub_out_.ptr, layer.ffn_norm.ptr, T, D, eps, d_sub_out_.ptr) == 0 &&
        loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_out_.ptr, layer.gate_weight.ptr,
                                   T, E, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) == 0 &&
        loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_, static_cast<const float*>(d_gate_logits_.ptr),
                                          static_cast<const float*>(layer.gate_bias.ptr),
                                          T, E, K, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                          static_cast<int32_t*>(d_topk_ids_.ptr),
                                          static_cast<float*>(d_topk_weights_.ptr)) == 0) {
      const size_t la_id_bytes = static_cast<size_t>(total_slots) * sizeof(int32_t);
      const size_t la_wt_bytes = static_cast<size_t>(total_slots) * sizeof(float);
      if (h_topk_ids_pin_.ensure(la_id_bytes) && h_topk_weights_pin_.ensure(la_wt_bytes) &&
          loom_cuda_memcpy_d2h(compute_stream_, h_topk_ids_pin_.data(), d_topk_ids_.ptr, la_id_bytes) == 0 &&
          loom_cuda_memcpy_d2h(compute_stream_, h_topk_weights_pin_.data(), d_topk_weights_.ptr, la_wt_bytes) == 0 &&
          loom_cuda_stream_sync(compute_stream_) == 0) {
        const int32_t* la_ids = h_topk_ids_pin_.as<int32_t>();
        const float* la_wts = h_topk_weights_pin_.as<float>();
        const uint32_t cache_lid = layer.cache_layer_id;
        float w_sum[512];
        std::memset(w_sum, 0, static_cast<size_t>(E) * sizeof(float));
        for (int32_t i = 0; i < total_slots; ++i) {
          const int32_t eid = la_ids[static_cast<size_t>(i)];
          if (eid >= 0 && eid < E &&
              !expert_cache_.is_resident(cache_lid, static_cast<uint32_t>(eid)) &&
              !shuttle_.is_expert_in_l2(cache_lid, static_cast<uint32_t>(eid))) {
            w_sum[eid] += la_wts[static_cast<size_t>(i)];
          }
        }
        struct LaCand { float w; int32_t eid; };
        LaCand cands[64];
        size_t nc = 0;
        for (int32_t e = 0; e < E && nc < 64u; ++e) {
          if (w_sum[e] >= min_w) cands[nc++] = {w_sum[e], e};
        }
        if (nc > 0) {
          const uint32_t cap_k = (T == 1) ? std::min<uint32_t>(l3_la_k, 4u)
                                          : std::min<uint32_t>(l3_la_k * 2u, 8u);
          const size_t take = std::min<size_t>(nc, static_cast<size_t>(cap_k));
          if (take < nc) {
            std::partial_sort(cands, cands + take, cands + nc,
                              [](const LaCand& a, const LaCand& b) { return a.w > b.w; });
          }
          int32_t eids_out[8];
          for (size_t i = 0; i < take; ++i) eids_out[i] = cands[i].eid;
          (void)shuttle_.prefetch_layer_l3_async(cache_lid, eids_out, take);
        }
      }
    }
  }

  st = run_attention(seq, layer, d_sub_norm_.ptr, T, start_pos, d_sub_out_.ptr,
                     staged_win_kv_out, non_destructive);
  if (st != LOOM_OK) return st;

  if (loom_dsv41_hc_post_bf16(compute_stream_, d_sub_out_.ptr, inout_h_bf16,
                              static_cast<const float*>(d_hc_post_.ptr),
                              static_cast<const float*>(d_hc_comb_.ptr),
                              T, HC, D, d_h_hc_tmp_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (profile_enabled_) {
    loom_cuda_stream_sync(compute_stream_);
    prof_.attn_us += std::chrono::duration<double, std::micro>(Clock::now() - t_att0).count();
  }

  /* 2. FFN sub-block (uses attn_pre in d_hc_pre_next_; writes ffn_pre into inout_pre_mix_f32 for next layer!). */
  st = run_hc_mix_pre_norm(d_h_hc_tmp_.ptr, static_cast<const float*>(d_hc_pre_next_.ptr),
                           layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.ffn_norm,
                           T, inout_pre_mix_f32, nullptr);
  if (st != LOOM_OK) return st;

  st = run_moe(layer, d_sub_norm_.ptr, T, d_sub_out_.ptr);
  if (st != LOOM_OK) return st;

  if (loom_dsv41_hc_post_bf16(compute_stream_, d_sub_out_.ptr, d_h_hc_tmp_.ptr,
                              static_cast<const float*>(d_hc_post_.ptr),
                              static_cast<const float*>(d_hc_comb_.ptr),
                              T, HC, D, inout_h_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_backbone_forward(Dsv41SequenceState& seq,
                                                 const int32_t* input_ids,
                                                 int32_t T,
                                                 int32_t start_pos,
                                                 bool capture_dspark_hidden,
                                                 bool non_destructive_verify,
                                                 bool compute_logits,
                                                 bool full_logits,
                                                 bool begin_cache_step,
                                                 bool engram_already_prefetched) {
  if (T <= 0) return LOOM_OK;
  if (start_pos < 0 || start_pos + T > max_seq_len_) {
    std::fprintf(stderr, "[Loom][DSV4.1] Sequence position %d exceeds max_seq_len %d\n",
                 start_pos + T, max_seq_len_);
    return LOOM_ERR_INVALID_ARG;
  }

  LoomStatus st = ensure_rope_tables(start_pos + T);
  if (st != LOOM_OK) return st;
  st = ensure_seq_kv(seq, start_pos + T);
  if (st != LOOM_OK) return st;

  int32_t max_comp_needed = 1;
  for (const auto& ks : seq.kv_sources) {
    const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
    max_comp_needed = std::max<int32_t>(max_comp_needed, (start_pos + T) / ratio + 1);
  }
  st = ensure_workspace(T, max_comp_needed);
  if (st != LOOM_OK) return st;
  if (non_destructive_verify) {
    st = ensure_verify_staging(seq, T);
    if (st != LOOM_OK) return st;
  }

  spec_verify_active_ = non_destructive_verify;
  if (spec_verify_active_) {
    spec_tier_counts_ = StepSpecTierCounts{};
    spec_l1_touches_.clear();
    spec_l3_loads_.clear();
  }
  struct SpecVerifyGuard {
    bool& flag;
    ~SpecVerifyGuard() { flag = false; }
  } spec_guard{spec_verify_active_};
  struct LaGuard {
    Dsv41FlashModel* self;
    ~LaGuard() {
      self->drain_pending_dualbus_dma();
      self->drain_pending_la();
    }
  } la_guard{this};

  /* Drain any prior between-step async L2->L1 expert promotion & start cache/pager step! */
  using Clock = std::chrono::steady_clock;
  prof_ = StepProf{};
  fprof_ = FastProf{};
  const auto t_step0 = (profile_enabled_ || fast_profile_enabled_) ? Clock::now() : Clock::time_point{};
  if (begin_cache_step) {
    /* Prefill (Path B) drains copy_stream_ up front; Decode (Path C) overlaps copy_stream_ lazily per-layer! */
    if (T >= path_b_min_t_) {
      drain_pending_promote();
    }
    if (profile_enabled_) {
      prof_.promote_us = std::chrono::duration<double, std::micro>(Clock::now() - t_step0).count();
    }
    /* Backbone-only step (prefill or draft_k=0): do NOT decay inactive DSpark MTP layers! */
    expert_cache_.set_decay_skip_layer_begin(active_num_layers_);
    expert_cache_.begin_step(/*prepare_lookahead_victims=*/(T < path_b_min_t_), /*max_cold_victims=*/256u);
    shuttle_.begin_expert_step(active_num_layers_);
  }

  /* Launch async 16-thread NVMe Engram prefetch BEFORE Layer 0 so it overlaps with Layer 0! */
  if (engram_rt_.active() && !engram_already_prefetched) {
    engram_rt_.prefetch_async(input_ids, T, start_pos, seq.token_history);
  }

  /* Upload start_pos, positions [start_pos .. start_pos + T), & initial one-hot mHC pre_mix [1, 0, 0, 0]
   * from pinned host buffers (zero pageable WSL2 driver bounce!). */
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const size_t pos_bytes = static_cast<size_t>(T) * sizeof(int32_t);
  const size_t pre_bytes = static_cast<size_t>(T) * HC * sizeof(float);
  if (!h_step_scalar_pin_.ensure(16) || !h_step_pos_pin_.ensure(pos_bytes) || !h_step_pre_pin_.ensure(pre_bytes)) {
    return LOOM_ERR_OOM_HOST;
  }
  h_step_scalar_pin_.as<int32_t>()[0] = start_pos;
  int32_t* h_pos = h_step_pos_pin_.as<int32_t>();
  float* h_pre = h_step_pre_pin_.as<float>();
  std::memset(h_pre, 0, pre_bytes);
  for (int32_t t = 0; t < T; ++t) {
    h_pos[t] = start_pos + t;
    h_pre[static_cast<size_t>(t) * HC] = 1.0f;
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, d_start_pos_.ptr, h_step_scalar_pin_.data(), sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_positions_.ptr, h_pos, pos_bytes) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_hc_pre_.ptr, h_pre, pre_bytes) != 0) {
    return LOOM_ERR_CUDA;
  }

  st = lookup_embed_to_hc(input_ids, T, d_h_hc_.ptr);
  if (st != LOOM_OK) return st;
  if (fast_profile_enabled_) {
    fprof_.prep_us = std::chrono::duration<double, std::micro>(Clock::now() - t_step0).count();
  }

  shared_kv_src_ = nullptr;
  shared_comp_k_ = 0;
  const int32_t n_targets = static_cast<int32_t>(cfg_.dspark_target_layer_ids.size());

  const bool l3_la_active = (l3_lookahead_k_cfg_ > 0u);
  const int graph_mode = (non_destructive_verify ? 2 : 0) | (capture_dspark_hidden ? 1 : 0);
  bool use_backbone_graph = cuda_graphs_enabled_ && (T >= 1 && T <= 8) && (T < path_b_min_t_) &&
                            (cpu_pool_ != nullptr) && can_use_router_pkt(T) && !l3_la_active;
  if (use_backbone_graph) {
    if (!h_router_pkt_pin_.ensure(router_pkt_bytes(T))) return LOOM_ERR_OOM_HOST;
    if (seq.backbone_graphs[graph_mode][T].size() != active_num_layers_) {
      seq.backbone_graphs[graph_mode][T].resize(active_num_layers_);
    }
    /* Hoist invariant sliding-window index table once per step (-39 kernel launches inside 40L graphs!). */
    if (loom_dsv41_build_win_idxs_devpos(compute_stream_, static_cast<const int32_t*>(d_start_pos_.ptr),
                                         T, static_cast<int32_t>(cfg_.sliding_window), /*mode=*/0,
                                         static_cast<int32_t*>(d_win_idxs_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  Dsv41KvSourceState* cur_kv_src = nullptr;
  size_t cur_kv_src_idx = 0;

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto& layer = layers_[l];
    if (layer.compressor.present) {
      cur_kv_src = nullptr;
      for (size_t i = 0; i < seq.kv_sources.size(); ++i) {
        if (seq.kv_sources[i].layer_id == layer.layer_id) {
          cur_kv_src = &seq.kv_sources[i];
          cur_kv_src_idx = i;
          break;
        }
      }
      if (!cur_kv_src) return LOOM_ERR_OOM_VRAM;
      const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(layer.compress_ratio, 1u));
      if ((start_pos + T) / ratio > cur_kv_src->cap_slots) return LOOM_ERR_OOM_VRAM;
    }

    /* 1. Engram gated residual injection BEFORE target hidden capture and BEFORE layer(h)! */
    if ((st = run_engram_injection(layer, l, T)) != LOOM_OK) return st;

    /* 2. Zero-Recapture Per-Layer CUDA Graph (target capture + mHC + CSA2 + FFN norm + router + act_quant + mapped signal + shared expert)! */
    DevBuf* staged_win = non_destructive_verify ? &seq.verify_staged_win_kv[l] : nullptr;
    if (use_backbone_graph) {
      const auto t_att0 = profile_enabled_ ? Clock::now() : Clock::time_point{};
      const bool graph_mapped_sig = use_mapped_router_signal_ && !profile_enabled_;
      const bool graph_shared = graph_mapped_sig;
      const void* pkt_host_key = active_router_pkt_host(graph_mapped_sig);
      Dsv41GraphEntry& ge = seq.backbone_graphs[graph_mode][T][l];
      const void* staged_ptr = staged_win ? staged_win->ptr : nullptr;
      if (!ge.valid_for(d_h_hc_.ptr, d_router_pkt_.ptr, pkt_host_key,
                        d_idx_scores_.ptr, staged_ptr, ws_max_comp_len_)) {
        ge.reset();
        if (loom_cuda_graph_begin_capture(compute_stream_) == 0) {
          const bool use_aux_dag = (aux_stream_ != nullptr && ev_graph_fork_[0] != nullptr &&
                                    ev_graph_fork_[1] != nullptr && ev_graph_join_[0] != nullptr &&
                                    ev_graph_join_[1] != nullptr && d_qr_fp8_.ptr != nullptr &&
                                    d_qr_ue8m0_.ptr != nullptr);
          LoomStatus cap_st = (capture_dspark_hidden && n_targets > 0)
                                  ? capture_dspark_target_hidden(l, T)
                                  : LOOM_OK;
          bool aux_unjoined = false;
          if (cap_st == LOOM_OK) {
            if (use_aux_dag) {
              if (loom_cuda_event_record(ev_graph_fork_[0], compute_stream_) != 0 ||
                  loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[0]) != 0) {
                cap_st = LOOM_ERR_CUDA;
              } else {
                aux_unjoined = true;
                if (loom_dsv41_hc_mixes(aux_stream_, d_h_hc_.ptr,
                                        static_cast<const float*>(layer.hc_attn_fn.ptr),
                                        static_cast<const float*>(layer.hc_attn_scale.ptr),
                                        static_cast<const float*>(layer.hc_attn_base.ptr),
                                        T, HC, D, cfg_.rms_norm_eps,
                                        static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                                        static_cast<float*>(d_hc_mixes_.ptr),
                                        static_cast<float*>(d_hc_pre_next_.ptr),
                                        static_cast<float*>(d_hc_post_.ptr),
                                        static_cast<float*>(d_hc_comb_.ptr)) != 0 ||
                    loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_.ptr,
                                                   static_cast<const float*>(d_hc_pre_.ptr), layer.attn_norm.ptr,
                                                   T, HC, D, cfg_.rms_norm_eps, nullptr, d_sub_norm_.ptr,
                                                   d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
                  cap_st = LOOM_ERR_CUDA;
                }
              }
            } else {
              cap_st = run_hc_mix_pre_norm(d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                           layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.attn_norm,
                                           T, static_cast<float*>(d_hc_pre_next_.ptr), nullptr,
                                           d_act_fp8_.ptr, d_act_ue8m0_.ptr);
            }
          }
          if (cap_st == LOOM_OK) {
            cap_st = run_attention_devpos(seq, layer, cur_kv_src, cur_kv_src_idx, d_sub_norm_.ptr,
                                          T, d_sub_out_.ptr, staged_win, non_destructive_verify,
                                          /*act_already_quantized=*/true, /*use_aux_dag=*/use_aux_dag);
            if (cap_st == LOOM_OK && use_aux_dag) aux_unjoined = false;
          }
          if (aux_unjoined) {
            (void)loom_cuda_event_record(ev_graph_join_[0], aux_stream_);
            (void)loom_cuda_stream_wait_event(compute_stream_, ev_graph_join_[0]);
            aux_unjoined = false;
          }
          if (cap_st == LOOM_OK &&
              loom_dsv41_hc_post_bf16(compute_stream_, d_sub_out_.ptr, d_h_hc_.ptr,
                                      static_cast<const float*>(d_hc_post_.ptr),
                                      static_cast<const float*>(d_hc_comb_.ptr),
                                      T, HC, D, d_h_hc_tmp_.ptr) != 0) {
            cap_st = LOOM_ERR_CUDA;
          }
          if (cap_st == LOOM_OK) {
            cap_st = run_ffn_mhc_and_router_pkt(layer, l, T, /*use_pkt=*/true,
                                                /*use_mapped_signal=*/graph_mapped_sig,
                                                /*include_shared_expert=*/graph_shared,
                                                /*use_aux_dag=*/use_aux_dag);
          }
          void* captured_exec = nullptr;
          const int32_t end_rc = loom_cuda_graph_end_capture(compute_stream_, &captured_exec);
          if (cap_st == LOOM_OK && end_rc == 0 && captured_exec != nullptr) {
            ge.graph.exec = captured_exec;
            ge.h_hc_ptr = d_h_hc_.ptr;
            ge.router_pkt_ptr = d_router_pkt_.ptr;
            ge.h_router_pkt_ptr = pkt_host_key;
            ge.idx_scores_ptr = d_idx_scores_.ptr;
            ge.aux_ptr = staged_ptr;
            ge.scores_stride = ws_max_comp_len_;
          } else {
            if (captured_exec) loom_cuda_graph_destroy(captured_exec);
            cuda_graphs_enabled_ = false;
            use_backbone_graph = false;
          }
        } else {
          cuda_graphs_enabled_ = false;
          use_backbone_graph = false;
        }
      }

      if (use_backbone_graph && ge.graph.exec != nullptr) {
        if (loom_cuda_graph_launch(ge.graph.exec, compute_stream_) != 0) return LOOM_ERR_CUDA;
        if (graph_mapped_sig) ++router_signal_seq_;
        if (layer.compressor.present && !non_destructive_verify && cur_kv_src != nullptr) {
          cur_kv_src->valid_slots = (start_pos + T) / static_cast<int32_t>(std::max<uint32_t>(layer.compress_ratio, 1u));
        }
        if (profile_enabled_) {
          loom_cuda_stream_sync(compute_stream_);
          prof_.attn_us += std::chrono::duration<double, std::micro>(Clock::now() - t_att0).count();
        }
        st = run_moe(layer, d_sub_norm_.ptr, T, d_sub_out_.ptr, /*router_already_d2h=*/true,
                     d_h_hc_tmp_.ptr, static_cast<const float*>(d_hc_post_.ptr),
                     static_cast<const float*>(d_hc_comb_.ptr), d_h_hc_.ptr,
                     /*router_mapped_signal=*/graph_mapped_sig,
                     /*shared_already_launched=*/graph_shared);
        if (st != LOOM_OK) return st;
        continue;
      }
    }

    /* 2b. Eager path (Path B Prefill or LOOM_CUDA_GRAPH=0 fallback). */
    if (capture_dspark_hidden && n_targets > 0) {
      if ((st = capture_dspark_target_hidden(l, T)) != LOOM_OK) return st;
    }

    st = run_block(seq, layer, d_h_hc_.ptr, static_cast<float*>(d_hc_pre_.ptr),
                   T, start_pos, staged_win, non_destructive_verify);
    if (st != LOOM_OK) return st;
  }

  /* Final mHC collapse -> RMSNorm -> LM Head FP32 logits (always read d_logits_f32_.ptr AFTER ensure_workspace!). */
  if (compute_logits) {
    const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
    const size_t need_logits_bytes =
        static_cast<size_t>(full_logits ? T : 1) * static_cast<size_t>(V) * sizeof(float);
    if (d_logits_f32_.bytes < need_logits_bytes) {
      if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
      invalidate_all_graphs();
      if (!d_logits_f32_.alloc(need_logits_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
    float* out_logits_f32_dev = static_cast<float*>(d_logits_f32_.ptr);
    const auto t_lm0 = (profile_enabled_ || fast_profile_enabled_) ? Clock::now() : Clock::time_point{};
    if (full_logits) {
      if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                         final_norm_bf16_.ptr, T, HC, D, cfg_.rms_norm_eps,
                                         nullptr, d_sub_norm_.ptr, nullptr, nullptr) != 0 ||
          loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, lm_head_bf16_.ptr,
                                     T, V, D, 1.0f, 0.0f, out_logits_f32_dev) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      const void* last_h = static_cast<const uint8_t*>(d_h_hc_.ptr) +
                           static_cast<size_t>(T - 1) * HC * D * 2;
      const float* last_pre = static_cast<const float*>(d_hc_pre_.ptr) + static_cast<size_t>(T - 1) * HC;
      if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, last_h, last_pre,
                                         final_norm_bf16_.ptr, 1, HC, D, cfg_.rms_norm_eps,
                                         nullptr, d_sub_norm_.ptr, nullptr, nullptr) != 0 ||
          loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, lm_head_bf16_.ptr,
                                     1, V, D, 1.0f, 0.0f, out_logits_f32_dev) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (profile_enabled_) {
      loom_cuda_stream_sync(compute_stream_);
      prof_.lm_head_us = std::chrono::duration<double, std::micro>(Clock::now() - t_lm0).count();
      const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step0).count();
      std::fprintf(stderr,
                   "[DSV4.1-PROF] pos=%d T=%d tot=%.2fms | prom=%.2f attn=%.2f gate=%.2f "
                   "l1=%.2f(%u) l2=%.2f(%u) l3=%.2f(%u) red=%.2f lm=%.2f\n",
                   start_pos, T, tot_ms,
                   prof_.promote_us / 1e3, prof_.attn_us / 1e3, prof_.moe_gate_us / 1e3,
                   prof_.moe_l1_us / 1e3, prof_.l1_e, prof_.moe_l2_us / 1e3, prof_.l2_e,
                   prof_.moe_l3_us / 1e3, prof_.l3_e, prof_.moe_red_us / 1e3, prof_.lm_head_us / 1e3);
    } else if (fast_profile_enabled_) {
      fprof_.lm_enq_us = std::chrono::duration<double, std::micro>(Clock::now() - t_lm0).count();
      const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step0).count();
      std::fprintf(stderr,
                   "[DSV4.1-FASTPROF] pos=%d T=%d tot=%.2fms | prep=%.2f eng=%.2f gsync=%.2f "
                   "plan_l1=%.2f l2w=%.2f(c:%.2f g:%.2f) l3w=%.2f red=%.2f lm=%.2f | u1=%u u2=%u(c:%u g:%u la:%u) u3=%u(L:%u w:%u)\n",
                   start_pos, T, tot_ms,
                   fprof_.prep_us / 1e3, fprof_.engram_us / 1e3, fprof_.graph_sync_us / 1e3,
                   fprof_.plan_l1_us / 1e3, fprof_.l2_wait_us / 1e3,
                   fprof_.l2_cpu_us / 1e3, fprof_.l2_gpu_us / 1e3, fprof_.l3_wait_us / 1e3,
                   fprof_.red_enq_us / 1e3, fprof_.lm_enq_us / 1e3,
                   fprof_.u1_e, fprof_.u2_cpu + fprof_.u2_gpu + fprof_.u2_la,
                   fprof_.u2_cpu, fprof_.u2_gpu, fprof_.u2_la,
                   fprof_.u3_e, fprof_.l3_layers, fprof_.l3_waves);
    }
    if (!dump_logits_prefix_.empty()) {
      const std::string p = dump_logits_prefix_ + "_pos" + std::to_string(start_pos) + ".f32";
      std::vector<float> hlog(static_cast<size_t>(V));
      const float* row = full_logits ? (out_logits_f32_dev + static_cast<size_t>(T - 1) * V) : out_logits_f32_dev;
      loom_cuda_memcpy_d2h(compute_stream_, hlog.data(), row, static_cast<size_t>(V) * sizeof(float));
      loom_cuda_stream_sync(compute_stream_);
      if (FILE* f = std::fopen(p.c_str(), "wb")) {
        std::fwrite(hlog.data(), sizeof(float), hlog.size(), f);
        std::fclose(f);
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_chunked_seq_forward(Dsv41SequenceState& seq, const int32_t* token_ids,
                                                    uint32_t total_len, bool is_prefill, bool emit_last,
                                                    const LoomSamplingParams& sampling, int32_t* out_next_tok,
                                                    LoomTokenLogprob* lp_out) {
  if (total_len > 0u) {
    const int64_t final_pos = static_cast<int64_t>(seq.seq_len) + static_cast<int64_t>(total_len);
    if (final_pos > static_cast<int64_t>(max_seq_len_)) return LOOM_ERR_INVALID_ARG;
    LoomStatus pre_st = ensure_rope_tables(static_cast<int32_t>(final_pos));
    if (pre_st != LOOM_OK) return pre_st;
    pre_st = ensure_seq_kv(seq, static_cast<int32_t>(final_pos));
    if (pre_st != LOOM_OK) return pre_st;
    reserve_token_history(seq.token_history, static_cast<size_t>(total_len));
  }
  uint32_t off = 0;
  bool mutated = false;
  auto poison_seq = [&]() noexcept { seq.corrupt = true; };
  return run_post_mutation_guarded(this, mutated, poison_seq, [&]() -> LoomStatus {
    while (off < total_len) {
      const int32_t chunk = static_cast<int32_t>(
          std::min<uint32_t>(static_cast<uint32_t>(adaptive_prefill_chunk(seq.seq_len)), total_len - off));
      const bool is_last = (off + static_cast<uint32_t>(chunk) == total_len);
      const bool emit = is_last && emit_last;
      const int32_t start_pos = seq.seq_len;
      const int32_t* chunk_ids = token_ids + off;

      mutated = true;
      LoomStatus st = run_backbone_forward(seq, chunk_ids, chunk, start_pos, active_mtp_layers_ > 0,
                                           /*non_destructive_verify=*/false, /*compute_logits=*/emit, /*full_logits=*/false);
      if (st != LOOM_OK) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
      if ((st = seed_and_save_dspark_hidden(seq, start_pos, chunk)) != LOOM_OK) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }

      int32_t next_tok = cfg_.eos_token_id;
      if (emit) {
        st = sample_token_from_row(
            seq, static_cast<const float*>(d_logits_f32_.ptr), sampling,
            static_cast<uint64_t>(start_pos + chunk), &next_tok,
            chunk_ids, static_cast<size_t>(chunk), lp_out);
        if (st != LOOM_OK) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
      } else if (loom_cuda_stream_sync(compute_stream_) != 0) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
      seq.token_history.insert(seq.token_history.end(), chunk_ids, chunk_ids + chunk);
      seq.seq_len = start_pos + chunk;
      if (emit) {
        if (out_next_tok) *out_next_tok = next_tok;
        seq.last_token = next_tok;
        seq.has_last_token = true;
      }
      if (is_prefill && prefix_cache_budget_bytes_ > 0) publish_seq_prefix_blocks(seq);
      trigger_async_promote(/*is_prefill=*/is_prefill);
      if (is_prefill && is_last) expert_cache_.release_prefill_staging();
      off += static_cast<uint32_t>(chunk);
    }
    mutated = false;
    return LOOM_OK;
  });
}

LoomStatus Dsv41FlashModel::decode_single_seq(Dsv41SequenceState& seq, int32_t tok, uint32_t dk,
                                              const LoomSamplingParams& sp, uint32_t* out_acc,
                                              int32_t* out_toks, LoomTokenLogprob* lp_out) {
  const uint32_t eff_dk = has_sequence_logit_mask(seq.seq_id) ? 0u : dk;
  const bool dspark_fits_ctx =
      (seq.seq_len >= 0 &&
       static_cast<int64_t>(seq.seq_len) + static_cast<int64_t>(cfg_.dspark_block_size) <=
           static_cast<int64_t>(max_seq_len_));
  if (active_mtp_layers_ > 0 && eff_dk > 0u && dspark_fits_ctx &&
      seq.dspark_ready && seq.dspark_main_pos == seq.seq_len - 1) {
    return decode_verify_dspark(seq, tok, eff_dk, sp, out_acc, out_toks, lp_out);
  }
  const int32_t start_pos = seq.seq_len;
  if (static_cast<int64_t>(start_pos) + 1 > static_cast<int64_t>(max_seq_len_)) {
    return LOOM_ERR_INVALID_ARG;
  }
  LoomStatus pre_st = ensure_rope_tables(start_pos + 1);
  if (pre_st != LOOM_OK) return pre_st;
  pre_st = ensure_seq_kv(seq, start_pos + 1);
  if (pre_st != LOOM_OK) return pre_st;
  reserve_token_history(seq.token_history, 1u);

  decode_step_routed_.clear();
  decode_step_track_hotset_ = hotset_.enabled();
  struct HotSetStepGuard {
    bool& flag;
    ~HotSetStepGuard() { flag = false; }
  } hs_guard{decode_step_track_hotset_};
  bool mutated = true;
  auto poison_seq = [&]() noexcept { seq.corrupt = true; };
  LoomStatus single_st = run_post_mutation_guarded(this, mutated, poison_seq, [&]() -> LoomStatus {
    LoomStatus st = run_backbone_forward(seq, &tok, 1, start_pos, active_mtp_layers_ > 0,
                                         /*non_destructive_verify=*/false, /*compute_logits=*/true, /*full_logits=*/true);
    decode_step_track_hotset_ = false;
    if (st != LOOM_OK) {
      seq.corrupt = true;
      return LOOM_ERR_SEQ_CORRUPT;
    }
    if ((st = seed_and_save_dspark_hidden(seq, start_pos, 1)) != LOOM_OK) {
      seq.corrupt = true;
      return LOOM_ERR_SEQ_CORRUPT;
    }
    int32_t next_tok = cfg_.eos_token_id;
    st = sample_token_from_row(
        seq, static_cast<const float*>(d_logits_f32_.ptr), sp,
        static_cast<uint64_t>(start_pos + 1), &next_tok, &tok, 1u, lp_out);
    if (st != LOOM_OK) {
      seq.corrupt = true;
      return LOOM_ERR_SEQ_CORRUPT;
    }
    hotset_.record_committed_step(1u, decode_step_routed_, 256u);
    seq.token_history.push_back(tok);
    seq.seq_len = start_pos + 1;
    seq.last_token = next_tok;
    seq.has_last_token = true;
    out_toks[0] = next_tok;
    *out_acc = 1u;
    mutated = false;
    return LOOM_OK;
  });
  if (single_st != LOOM_OK) return single_st;
  ++total_decode_steps_;
  ++total_spec_accepted_tokens_;
  trigger_async_promote(/*is_prefill=*/false);
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::prefill_chunk(const LoomPrefillBatchDesc& batch,
                                          const LoomSamplingParams& sampling,
                                          int32_t* out_first_tokens) {
  if (!loaded_) return LOOM_ERR_INVALID_ARG;
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (batch.pos_offsets[s] != static_cast<uint32_t>(it->second->seq_len)) return LOOM_ERR_INVALID_ARG;
    const uint32_t len = batch.cu_seqlens[s + 1] - batch.cu_seqlens[s];
    if (static_cast<uint64_t>(batch.pos_offsets[s]) + static_cast<uint64_t>(len) >
        static_cast<uint64_t>(max_seq_len_)) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    const uint32_t begin = batch.cu_seqlens[s], end = batch.cu_seqlens[s + 1];
    if (end == begin) continue;
    LoomStatus st = run_chunked_seq_forward(*it->second, batch.token_ids + begin, end - begin,
                                            /*is_prefill=*/true, /*emit_last=*/out_first_tokens != nullptr,
                                            sampling, out_first_tokens ? &out_first_tokens[s] : nullptr, nullptr);
    if (st != LOOM_OK) return st;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::decode_verify(const LoomDecodeBatchDesc& batch,
                                          LoomStepOutput* out_tokens) {
  if (!loaded_ || !out_tokens) return LOOM_ERR_INVALID_ARG;
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (static_cast<int64_t>(it->second->seq_len) + 1 > static_cast<int64_t>(max_seq_len_)) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  out_tokens->num_seqs = batch.num_seqs;
  const uint32_t stride = capabilities().max_draft_k + 1u;
  LoomSamplingParams default_sp{};
  default_sp.top_p = 1.0f;

  if (batch.num_seqs >= 2u) {
    std::vector<Dsv41SequenceState*> b_seqs;
    std::vector<int32_t> b_toks;
    std::vector<LoomSamplingParams> b_sp;
    std::vector<LoomTokenLogprob*> b_lp;
    b_seqs.reserve(batch.num_seqs); b_toks.reserve(batch.num_seqs);
    b_sp.reserve(batch.num_seqs);   b_lp.reserve(batch.num_seqs);
    for (uint32_t s = 0; s < batch.num_seqs; ++s) {
      auto it = seqs_.find(batch.seq_ids[s]);
      b_seqs.push_back(it->second.get());
      b_toks.push_back(batch.last_token_ids[s]);
      const LoomSamplingParams sp = batch.sampling ? batch.sampling[s] : default_sp;
      b_sp.push_back(sp);
      b_lp.push_back((out_tokens->token_logprobs && sampling::want_logprobs(sp))
                         ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride)
                         : nullptr);
    }
    std::vector<int32_t> next_toks;
    size_t completed_cnt = 0;
    return run_batched_decode(b_seqs, b_toks, b_sp, next_toks, b_lp, &completed_cnt,
                              out_tokens, /*slot_indices=*/nullptr, stride);
  }

  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    const LoomSamplingParams sp = batch.sampling ? batch.sampling[s] : default_sp;
    LoomTokenLogprob* lp_out = (out_tokens->token_logprobs && sampling::want_logprobs(sp))
                                   ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride)
                                   : nullptr;
    uint32_t acc = 0;
    LoomStatus st = decode_single_seq(*it->second, batch.last_token_ids[s], batch.draft_k ? batch.draft_k[s] : 0u,
                                      sp, &acc, out_tokens->accepted_tokens + static_cast<size_t>(s) * stride, lp_out);
    if (st != LOOM_OK) return st;
    out_tokens->accepted_counts[s] = acc;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::step_unified(const LoomUnifiedBatchDesc& batch,
                                         LoomStepOutput* out_tokens) {
  if (!loaded_ || !out_tokens) return LOOM_ERR_INVALID_ARG;
  /* Pass 0: strictly validate ALL sequences (existence, corrupt flag, pos_offset, bounds) BEFORE mutation! */
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    const auto& sd = batch.seqs[s];
    auto it = seqs_.find(sd.seq_id);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (sd.pos_offset != static_cast<uint32_t>(it->second->seq_len)) return LOOM_ERR_INVALID_ARG;
    if (static_cast<uint64_t>(sd.pos_offset) + static_cast<uint64_t>(sd.num_tokens) >
        static_cast<uint64_t>(max_seq_len_)) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  out_tokens->num_seqs = batch.num_seqs;
  const uint32_t stride = capabilities().max_draft_k + 1u;

  std::vector<uint32_t> decode_indices;
  decode_indices.reserve(batch.num_seqs);
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    const auto& sd = batch.seqs[s];
    auto it = seqs_.find(sd.seq_id);
    if (sd.num_tokens == 0) { out_tokens->accepted_counts[s] = 0u; continue; }
    if (!sd.is_prefill_chunk && sd.num_tokens == 1u && sd.emit_next_token) {
      decode_indices.push_back(s);
      continue;
    }
    LoomTokenLogprob* lp_out = (out_tokens->token_logprobs && sampling::want_logprobs(sd.sampling))
                                   ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride)
                                   : nullptr;
    int32_t next_tok = cfg_.eos_token_id;
    LoomStatus st = run_chunked_seq_forward(*it->second, batch.token_ids + sd.token_offset, sd.num_tokens,
                                            sd.is_prefill_chunk, sd.emit_next_token, sd.sampling,
                                            sd.emit_next_token ? &next_tok : nullptr, lp_out);
    if (st != LOOM_OK) return st;
    if (sd.emit_next_token) {
      out_tokens->accepted_counts[s] = 1u;
      out_tokens->accepted_tokens[static_cast<size_t>(s) * stride] = next_tok;
      if (!sd.is_prefill_chunk) { ++total_decode_steps_; ++total_spec_accepted_tokens_; }
    } else {
      out_tokens->accepted_counts[s] = 0u;
    }
  }

  if (decode_indices.size() >= 2u) {
    std::vector<Dsv41SequenceState*> b_seqs;
    std::vector<int32_t> b_toks;
    std::vector<LoomSamplingParams> b_sp;
    std::vector<LoomTokenLogprob*> b_lp;
    b_seqs.reserve(decode_indices.size()); b_toks.reserve(decode_indices.size());
    b_sp.reserve(decode_indices.size());   b_lp.reserve(decode_indices.size());
    for (uint32_t s : decode_indices) {
      const auto& sd = batch.seqs[s];
      b_seqs.push_back(seqs_.at(sd.seq_id).get());
      b_toks.push_back(batch.token_ids[sd.token_offset]);
      b_sp.push_back(sd.sampling);
      b_lp.push_back((out_tokens->token_logprobs && sampling::want_logprobs(sd.sampling))
                         ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride)
                         : nullptr);
    }
    std::vector<int32_t> next_toks;
    size_t completed_cnt = 0;
    LoomStatus st = run_batched_decode(b_seqs, b_toks, b_sp, next_toks, b_lp, &completed_cnt,
                                       out_tokens, decode_indices.data(), stride);
    if (st != LOOM_OK) return st;
  } else if (decode_indices.size() == 1u) {
    const uint32_t s = decode_indices[0];
    const auto& sd = batch.seqs[s];
    LoomTokenLogprob* lp_out = (out_tokens->token_logprobs && sampling::want_logprobs(sd.sampling))
                                   ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride)
                                   : nullptr;
    uint32_t acc = 0;
    LoomStatus st = decode_single_seq(*seqs_.at(sd.seq_id), batch.token_ids[sd.token_offset], sd.draft_k,
                                      sd.sampling, &acc,
                                      out_tokens->accepted_tokens + static_cast<size_t>(s) * stride, lp_out);
    if (st != LOOM_OK) return st;
    out_tokens->accepted_counts[s] = acc;
  }
  return LOOM_OK;
}

}  // namespace loom
