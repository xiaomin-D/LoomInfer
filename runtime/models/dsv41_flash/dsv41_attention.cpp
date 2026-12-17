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

LoomStatus Dsv41FlashModel::lookup_embed_to_hc(const int32_t* token_ids,
                                               int32_t T,
                                               void* out_h_hc_bf16) {
  const size_t D = cfg_.hidden_size;
  const size_t HC = cfg_.hc_mult;
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const size_t nbytes = static_cast<size_t>(T) * HC * D * sizeof(uint16_t);
  if (!h_embed_stage_pin_.ensure(nbytes)) return LOOM_ERR_OOM_HOST;
  uint16_t* dst_stage = h_embed_stage_pin_.as<uint16_t>();
  const auto* emb = static_cast<const uint16_t*>(h_embed_bf16_);

  for (int32_t t = 0; t < T; ++t) {
    int32_t tid = token_ids[t];
    if (tid < 0 || tid >= V) tid = 0;
    const uint16_t* src_row = emb + static_cast<size_t>(tid) * D;
    for (size_t c = 0; c < HC; ++c) {
      std::memcpy(dst_stage + (static_cast<size_t>(t) * HC + c) * D, src_row, D * 2);
    }
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, out_h_hc_bf16, dst_stage, nbytes) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_linear(const Dsv41LinearMat& mat,
                                       const void* x_bf16,
                                       const void* x_fp8_prequant,
                                       const void* x_ue8m0_prequant,
                                       int32_t T,
                                       void* out_bf16,
                                       float beta,
                                       void* stream_opt) {
  void* strm = stream_opt ? stream_opt : compute_stream_;
  if (mat.is_fp8) {
    const void* a_fp8 = x_fp8_prequant;
    const void* a_sc = x_ue8m0_prequant;
    if (!a_fp8 || !a_sc) {
      if (loom_dsv41_act_quant_mxfp8(strm, x_bf16, T, mat.cols,
                                     d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      a_fp8 = d_act_fp8_.ptr;
      a_sc = d_act_ue8m0_.ptr;
    }
    if (loom_dsv41_fp8_b32_gemm_bf16(strm, a_fp8, a_sc,
                                     mat.weight.ptr, mat.scale.ptr,
                                     T, mat.rows, mat.cols, beta, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (loom_cuda_gemm_bf16(strm, x_bf16, mat.weight.ptr, nullptr,
                          T, mat.rows, mat.cols, 1.0f, beta, out_bf16) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_attn_qkv_proj(const Dsv41LayerGpu& layer, const void* x_bf16,
                                              const int32_t* pos_dev, int32_t T, void* cur_win_kv_ptr,
                                              const float* cos_tbl, const float* sin_tbl,
                                              bool act_already_quantized, bool use_aux_dag) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t H = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t QR = static_cast<int32_t>(cfg_.q_lora_rank);
  const float eps = cfg_.rms_norm_eps;
  if (!act_already_quantized &&
      loom_dsv41_act_quant_mxfp8(compute_stream_, x_bf16, T, D, d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  void* kv_stream = use_aux_dag ? aux_stream_ : compute_stream_;
  void* qr_fp8 = (use_aux_dag && d_qr_fp8_.ptr) ? d_qr_fp8_.ptr : d_act_fp8_.ptr;
  void* qr_sc = (use_aux_dag && d_qr_ue8m0_.ptr) ? d_qr_ue8m0_.ptr : d_act_ue8m0_.ptr;
  if (use_aux_dag) {
    /* Overlap low-CTA wkv(32 CTAs)->kv_norm->rope->pack_kv on aux_stream_ against wq_a(80 CTAs)->wq_b on compute_stream_! */
    if (loom_cuda_event_record(ev_graph_fork_[1], compute_stream_) != 0 ||
        loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[1]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  LoomStatus st = run_linear(layer.wq_a, x_bf16, d_act_fp8_.ptr, d_act_ue8m0_.ptr, T, d_qr_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_qr_.ptr, layer.q_norm.ptr, T, QR, eps, d_qr_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  st = run_linear(layer.wkv, x_bf16, d_act_fp8_.ptr, d_act_ue8m0_.ptr, T, d_kv_cur_.ptr, 0.0f, kv_stream);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(kv_stream, d_kv_cur_.ptr, layer.kv_norm.ptr, T, HD, eps, d_kv_cur_.ptr) != 0 ||
      loom_dsv41_rope_tail_complex_bf16(kv_stream, d_kv_cur_.ptr, pos_dev, T, 1, HD, RD,
                                        cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
      loom_dsv41_quant_pack_mxfp8_kv(kv_stream, d_kv_cur_.ptr, T, HD, cur_win_kv_ptr) != 0 ||
      loom_dsv41_act_quant_mxfp8(compute_stream_, d_qr_.ptr, T, QR, qr_fp8, qr_sc) != 0) {
    return LOOM_ERR_CUDA;
  }
  st = run_linear(layer.wq_b, d_qr_.ptr, qr_fp8, qr_sc, T, d_q_.ptr);
  if (st != LOOM_OK) return st;
  return (loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_q_.ptr, pos_dev, T, H, HD, RD,
                                            cos_tbl, sin_tbl, /*inverse=*/0) == 0)
             ? LOOM_OK
             : LOOM_ERR_CUDA;
}

LoomStatus Dsv41FlashModel::run_attn_out_proj(const Dsv41LayerGpu& layer, const int32_t* pos_dev, int32_t T,
                                              const float* cos_tbl, const float* sin_tbl, void* out_bf16) {
  const int32_t H = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t total_o_k = H * HD;
  const int32_t og = static_cast<int32_t>(cfg_.o_groups);
  const int32_t r = static_cast<int32_t>(cfg_.o_lora_rank);
  const int32_t group_k = total_o_k / og;
  if (loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_attn_o_.ptr, pos_dev, T, H, HD, RD,
                                        cos_tbl, sin_tbl, /*inverse=*/1) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (layer.wo_a.is_fp8) {
    if (loom_dsv41_act_quant_mxfp8(compute_stream_, d_attn_o_.ptr, T, total_o_k, d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0 ||
        loom_dsv41_wo_a_grouped_mxfp8_bf16(compute_stream_, d_act_fp8_.ptr, d_act_ue8m0_.ptr,
                                           layer.wo_a.weight.ptr, layer.wo_a.scale.ptr,
                                           T, og, r, group_k, d_wo_a_out_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_dsv41_act_quant_inplace_bf16(compute_stream_, d_attn_o_.ptr, T * og, group_k, /*mode=*/0) != 0 ||
        loom_cuda_gemm_strided_batched_bf16(compute_stream_, d_attn_o_.ptr, total_o_k, group_k,
                                            layer.wo_a.weight.ptr, group_k, static_cast<int64_t>(r) * group_k,
                                            /*trans_b=*/true, T, r, group_k, og, d_wo_a_out_.ptr, og * r, r) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return run_linear(layer.wo_b, d_wo_a_out_.ptr, nullptr, nullptr, T, out_bf16);
}

LoomStatus Dsv41FlashModel::run_engram_injection(const Dsv41LayerGpu& layer, uint32_t l, int32_t T) {
  if (!layer.engram.present || !engram_rt_.has_layer(l)) return LOOM_OK;
  const auto t0 = fast_profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const uint8_t* h_fp8 = nullptr;
  const uint8_t* h_ue8m0 = nullptr;
  if (engram_rt_.wait_layer(l, h_fp8, h_ue8m0) && h_fp8 && h_ue8m0) {
    const int32_t n_rows = T * static_cast<int32_t>(cfg_.engram_num_hash_cols());
    const int32_t ehd = static_cast<int32_t>(cfg_.engram_head_dim);
    const size_t fp8_b = static_cast<size_t>(n_rows) * ehd;
    const size_t sc_b = static_cast<size_t>(n_rows) * (ehd / 32);
    const uint32_t eng_slot = (!cfg_.engram_layer_ids.empty() && l == cfg_.engram_layer_ids[0]) ? 0u : 1u;
    const void* eng_fp8_dev = d_eng_fp8_.ptr;
    const void* eng_sc_dev = d_eng_ue8m0_.ptr;
    if (d_eng_fp8_mapped_[eng_slot].alloc_host_mapped(fp8_b, nullptr) &&
        d_eng_ue8m0_mapped_[eng_slot].alloc_host_mapped(sc_b, nullptr)) {
      std::memcpy(d_eng_fp8_mapped_[eng_slot].host_ptr, h_fp8, fp8_b);
      std::memcpy(d_eng_ue8m0_mapped_[eng_slot].host_ptr, h_ue8m0, sc_b);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      eng_fp8_dev = d_eng_fp8_mapped_[eng_slot].ptr;
      eng_sc_dev = d_eng_ue8m0_mapped_[eng_slot].ptr;
    } else if (loom_cuda_memcpy_h2d(compute_stream_, d_eng_fp8_.ptr, h_fp8, fp8_b) != 0 ||
               loom_cuda_memcpy_h2d(compute_stream_, d_eng_ue8m0_.ptr, h_ue8m0, sc_b) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (loom_dsv41_engram_dequant_mxfp8_bf16(compute_stream_, eng_fp8_dev, eng_sc_dev,
                                             n_rows, ehd, d_eng_emb_bf16_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    LoomStatus st = run_linear(layer.engram.wkv, d_eng_emb_bf16_.ptr, nullptr, nullptr, T, d_eng_kv_bf16_.ptr);
    if (st != LOOM_OK) return st;
    if (loom_dsv41_engram_gate_add_bf16(compute_stream_, d_h_hc_.ptr, d_eng_kv_bf16_.ptr,
                                        static_cast<const float*>(layer.engram.qk_weight_f32.ptr),
                                        T, static_cast<int32_t>(cfg_.hc_mult), static_cast<int32_t>(cfg_.hidden_size),
                                        cfg_.rms_norm_eps) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (fast_profile_enabled_) {
    fprof_.engram_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_hc_mix_pre_norm(const void* h_ptr, const float* pre_in,
                                                const DevBuf& fn, const DevBuf& scale, const DevBuf& base,
                                                const DevBuf& norm_w, int32_t T,
                                                float* pre_next_out, void* sub_in_opt,
                                                void* fp8_out, void* sc_out) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const float eps = cfg_.rms_norm_eps;
  if (loom_dsv41_hc_mixes(compute_stream_, h_ptr, static_cast<const float*>(fn.ptr),
                          static_cast<const float*>(scale.ptr), static_cast<const float*>(base.ptr),
                          T, HC, D, eps, static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                          static_cast<float*>(d_hc_mixes_.ptr), pre_next_out,
                          static_cast<float*>(d_hc_post_.ptr), static_cast<float*>(d_hc_comb_.ptr)) != 0 ||
      loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, h_ptr, pre_in, norm_w.ptr,
                                     T, HC, D, eps, sub_in_opt, d_sub_norm_.ptr, fp8_out, sc_out) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_ffn_mhc_and_router_pkt(const Dsv41LayerGpu& layer, uint32_t l, int32_t T, bool use_pkt,
                                                       bool use_mapped_signal, bool include_shared_expert,
                                                       bool use_aux_dag) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const float eps = cfg_.rms_norm_eps;
  const bool emit_1la = use_pkt && la_enabled_ && (l + 1u < active_num_layers_) &&
                        layers_[l + 1u].gate_weight.ptr != nullptr && layers_[l + 1u].ffn_norm.ptr != nullptr;
  uint8_t* dpkt = static_cast<uint8_t*>(d_router_pkt_.ptr);
  /* Compute FFN pre-norm + MXFP8 act_quant FIRST using attn's d_hc_pre_next_ (100% independent of
   * hc_ffn_mixes!), so router + publish_pkt_and_signal wake the host ~9 us earlier on EVERY layer! */
  if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_tmp_.ptr,
                                     static_cast<const float*>(d_hc_pre_next_.ptr), layer.ffn_norm.ptr,
                                     T, HC, D, eps, emit_1la ? d_sub_in_.ptr : nullptr, d_sub_norm_.ptr,
                                     use_pkt ? (dpkt + kRouterPktFp8Off) : nullptr,
                                     use_pkt ? (dpkt + kRouterPktScOff) : nullptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  auto run_ffn_hc_mixes = [&](void* strm) -> LoomStatus {
    return (loom_dsv41_hc_mixes(strm, d_h_hc_tmp_.ptr,
                                static_cast<const float*>(layer.hc_ffn_fn.ptr),
                                static_cast<const float*>(layer.hc_ffn_scale.ptr),
                                static_cast<const float*>(layer.hc_ffn_base.ptr),
                                T, HC, D, eps, static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                                static_cast<float*>(d_hc_mixes_.ptr),
                                static_cast<float*>(d_hc_pre_.ptr),
                                static_cast<float*>(d_hc_post_.ptr),
                                static_cast<float*>(d_hc_comb_.ptr)) == 0)
               ? LOOM_OK
               : LOOM_ERR_CUDA;
  };
  if (!use_pkt) return run_ffn_hc_mixes(compute_stream_);
  const int32_t E = static_cast<int32_t>(layer.num_routed_experts);
  const int32_t K = static_cast<int32_t>(layer.num_experts_per_tok);
  if (loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, layer.gate_weight.ptr,
                                 T, E, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) != 0 ||
      loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_, static_cast<const float*>(d_gate_logits_.ptr),
                                        static_cast<const float*>(layer.gate_bias.ptr),
                                        T, E, K, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                        reinterpret_cast<int32_t*>(dpkt + kRouterPktIdsOff),
                                        reinterpret_cast<float*>(dpkt + kRouterPktWtsOff)) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (emit_1la) {
    const auto& nlayer = layers_[l + 1u];
    const int32_t nE = static_cast<int32_t>(nlayer.num_routed_experts);
    const int32_t nK = static_cast<int32_t>(nlayer.num_experts_per_tok);
    if (loom_cuda_rmsnorm_bf16(compute_stream_, d_sub_in_.ptr, nlayer.ffn_norm.ptr, T, D, eps, d_sub_out_.ptr) != 0 ||
        loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_out_.ptr, nlayer.gate_weight.ptr,
                                   T, nE, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) != 0 ||
        loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_, static_cast<const float*>(d_gate_logits_.ptr),
                                          static_cast<const float*>(nlayer.gate_bias.ptr),
                                          T, nE, nK, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                          reinterpret_cast<int32_t*>(dpkt + kRouterPktPredIdsOff),
                                          static_cast<float*>(d_topk_weights_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (use_mapped_signal && d_router_pkt_mapped_.ptr && d_router_flag_mapped_.ptr) {
    if (loom_dsv41_publish_pkt_and_signal(compute_stream_, dpkt, d_router_pkt_mapped_.ptr,
                                          router_pkt_bytes(T),
                                          static_cast<uint32_t*>(d_router_flag_mapped_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_cuda_memcpy_d2h(compute_stream_, h_router_pkt_pin_.data(), dpkt, router_pkt_bytes(T)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  /* Execute deferred hc_ffn_mixes + shared expert (w1 + w3 + SwiGLU + w2) INSIDE the same CUDA Graph
   * right after signaling the host: hides 100% of hc_ffn_mixes + shared expert behind host planning
   * & Zen 5 CPU MoE wakeup, and overlaps hc_ffn_mixes(24 CTAs)+shared_w3 with shared_w1(144 CTAs)! */
  if (include_shared_expert) {
    const void* act_fp8 = dpkt + kRouterPktFp8Off;
    const void* act_sc = dpkt + kRouterPktScOff;
    LoomStatus st = LOOM_OK;
    if (use_aux_dag && aux_stream_ && ev_graph_fork_[1] && ev_graph_join_[1]) {
      if (loom_cuda_event_record(ev_graph_fork_[1], compute_stream_) != 0 ||
          loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[1]) != 0) {
        return LOOM_ERR_CUDA;
      }
      bool joined = false;
      struct JoinGuard {
        void* aux;
        void* main;
        void* ev;
        bool& done;
        ~JoinGuard() {
          if (!done) {
            (void)loom_cuda_event_record(ev, aux);
            (void)loom_cuda_stream_wait_event(main, ev);
          }
        }
      } jg{aux_stream_, compute_stream_, ev_graph_join_[1], joined};
      st = run_ffn_hc_mixes(aux_stream_);
      if (st != LOOM_OK) return st;
      st = run_linear(layer.shared_w1, d_sub_norm_.ptr, act_fp8, act_sc, T, d_shared_g_.ptr);
      if (st != LOOM_OK) return st;
      st = run_linear(layer.shared_w3, d_sub_norm_.ptr, act_fp8, act_sc, T, d_shared_u_.ptr, 0.0f, aux_stream_);
      if (st != LOOM_OK) return st;
      if (loom_cuda_event_record(ev_graph_join_[1], aux_stream_) != 0 ||
          loom_cuda_stream_wait_event(compute_stream_, ev_graph_join_[1]) != 0) {
        return LOOM_ERR_CUDA;
      }
      joined = true;
    } else {
      st = run_ffn_hc_mixes(compute_stream_);
      if (st != LOOM_OK) return st;
      st = run_linear(layer.shared_w1, d_sub_norm_.ptr, act_fp8, act_sc, T, d_shared_g_.ptr);
      if (st != LOOM_OK) return st;
      st = run_linear(layer.shared_w3, d_sub_norm_.ptr, act_fp8, act_sc, T, d_shared_u_.ptr);
      if (st != LOOM_OK) return st;
    }
    if (loom_dsv41_clamped_swiglu_bf16(compute_stream_, d_shared_g_.ptr, d_shared_u_.ptr,
                                       static_cast<int64_t>(T) * static_cast<int32_t>(cfg_.moe_intermediate_size),
                                       cfg_.swiglu_limit, d_shared_mid_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    st = run_linear(layer.shared_w2, d_shared_mid_.ptr, nullptr, nullptr, T, d_shared_out_.ptr);
    if (st != LOOM_OK) return st;
  } else {
    LoomStatus st = run_ffn_hc_mixes(compute_stream_);
    if (st != LOOM_OK) return st;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_attention_impl(Dsv41SequenceState& seq,
                                               const Dsv41LayerGpu& layer,
                                               bool use_devpos,
                                               int32_t start_pos,
                                               Dsv41KvSourceState* kv_src,
                                               size_t kv_src_idx,
                                               const void* x_bf16,
                                               int32_t T,
                                               void* out_bf16,
                                               DevBuf* staged_win_kv_out,
                                               bool non_destructive,
                                               bool act_already_quantized,
                                               bool use_aux_dag) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t H = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const float eps = cfg_.rms_norm_eps;
  const float* cos_tbl = static_cast<const float*>(
      (layer.compress_ratio > 0) ? rope_comp_cos_.ptr : rope_swa_cos_.ptr);
  const float* sin_tbl = static_cast<const float*>(
      (layer.compress_ratio > 0) ? rope_comp_sin_.ptr : rope_swa_sin_.ptr);
  const auto* pos_dev = static_cast<const int32_t*>(d_positions_.ptr);
  const auto* start_pos_dev = static_cast<const int32_t*>(d_start_pos_.ptr);
  const bool aux_dag = use_aux_dag && use_devpos && (aux_stream_ != nullptr) &&
                       (ev_graph_fork_[1] != nullptr) && (ev_graph_join_[0] != nullptr) &&
                       (d_qr_fp8_.ptr != nullptr) && (d_qr_ue8m0_.ptr != nullptr);
  void* kv_stream = aux_dag ? aux_stream_ : compute_stream_;
  void* qr_fp8 = aux_dag ? d_qr_fp8_.ptr : d_act_fp8_.ptr;
  void* qr_sc = aux_dag ? d_qr_ue8m0_.ptr : d_act_ue8m0_.ptr;
  bool aux_joined = !aux_dag;
  auto join_aux_now = [&]() -> LoomStatus {
    if (aux_joined) return LOOM_OK;
    if (loom_cuda_event_record(ev_graph_join_[0], aux_stream_) != 0 ||
        loom_cuda_stream_wait_event(compute_stream_, ev_graph_join_[0]) != 0) {
      return LOOM_ERR_CUDA;
    }
    aux_joined = true;
    return LOOM_OK;
  };

  /* 1-3. Q/KV/RoPE projections + MXFP8 window KV pack (in non-destructive verify, pack straight to staged_win_kv_out). */
  const size_t win_row_b = loom_dsv41_mxfp8_kv_row_bytes(HD);
  void* cur_win_kv_ptr = (non_destructive && staged_win_kv_out) ? staged_win_kv_out->ptr : d_kv_cur_mxfp8_.ptr;
  LoomStatus st = run_attn_qkv_proj(layer, x_bf16, pos_dev, T, cur_win_kv_ptr, cos_tbl, sin_tbl,
                                    act_already_quantized, aux_dag);
  if (st != LOOM_OK) return st;

  /* 4. Chronological sliding-window index table (hoisted once/step in devpos mode; tight win_k in host mode). */
  int32_t win_k = W;
  if (!use_devpos) {
    win_k = std::min(start_pos + T, W);
    h_win_idxs_.resize(static_cast<size_t>(T) * win_k);
    for (int32_t t = 0; t < T; ++t) {
      const int32_t q_pos = start_pos + t;
      const int32_t p0 = std::max<int32_t>(0, q_pos - W + 1);
      int32_t* row = h_win_idxs_.data() + static_cast<size_t>(t) * win_k;
      for (int32_t j = 0; j < win_k; ++j) {
        const int32_t p = p0 + j;
        if (p > q_pos) {
          row[j] = -1;
        } else if (p < start_pos) {
          row[j] = p % W;
        } else {
          row[j] = W + (p - start_pos);
        }
      }
    }
    if (loom_cuda_memcpy_h2d(compute_stream_, d_win_idxs_.ptr, h_win_idxs_.data(),
                             h_win_idxs_.size() * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 5. Optional Shared Compressor + 32-Head Indexer (layers 2..39). */
  if (layer.compress_ratio > 0 && (!use_devpos || kv_src != nullptr)) {
    const int32_t ratio = static_cast<int32_t>(layer.compress_ratio);
    const int32_t slot_start = use_devpos ? 0 : (start_pos / ratio);
    const int32_t compress_total = use_devpos ? 0 : ((start_pos + T) / ratio);
    const int32_t num_new = use_devpos ? ((T + ratio - 1) / ratio) : (compress_total - slot_start);

    Dsv41KvSourceState* src = kv_src;
    size_t ks_idx = kv_src_idx;
    if (!use_devpos) {
      if (layer.compressor.present) {
        shared_kv_src_ = nullptr;
        for (size_t i = 0; i < seq.kv_sources.size(); ++i) {
          if (seq.kv_sources[i].layer_id == layer.layer_id) {
            shared_kv_src_ = &seq.kv_sources[i];
            ks_idx = i;
            break;
          }
        }
        if (!shared_kv_src_ || compress_total > shared_kv_src_->cap_slots) return LOOM_ERR_OOM_VRAM;
      }
      src = shared_kv_src_;
    }

    const int32_t* comp_pos_dev =
        (use_devpos && ratio == 1) ? pos_dev : static_cast<const int32_t*>(d_comp_positions_.ptr);
    bool has_new_latent = use_devpos;

    if (layer.compressor.present) {
      if (ratio == 1) {
        if (loom_cuda_gemm_bf16(kv_stream, x_bf16, layer.compressor.wkv_bf16.ptr, nullptr,
                                T, HD, D, 1.0f, 0.0f, d_comp_latent_.ptr) != 0 ||
            loom_cuda_rmsnorm_bf16(kv_stream, d_comp_latent_.ptr, layer.compressor.norm_w.ptr,
                                   T, HD, eps, d_comp_latent_.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
        has_new_latent = use_devpos || (num_new > 0);
      } else {
        if (loom_cuda_gemm_bf16_f32w_f32out(kv_stream, x_bf16,
                                            static_cast<const float*>(layer.compressor.wkv_f32.ptr),
                                            T, HD, D, static_cast<float*>(d_comp_kv_f32_.ptr)) != 0 ||
            loom_cuda_gemm_bf16_f32w_f32out(kv_stream, x_bf16,
                                            static_cast<const float*>(layer.compressor.wgate_f32.ptr),
                                            T, HD, D, static_cast<float*>(d_comp_gate_f32_.ptr)) != 0) {
          return LOOM_ERR_CUDA;
        }
        float* st_kv = static_cast<float*>(src->comp_state_kv.ptr);
        float* st_sc = static_cast<float*>(src->comp_state_sc.ptr);
        if (non_destructive) {
          const size_t f32_row = static_cast<size_t>(HD) * 4;
          const size_t f32_batch = static_cast<size_t>(T) * f32_row;
          if (loom_cuda_memcpy_d2d(kv_stream, seq.verify_staged_comp_kv[ks_idx].ptr,
                                   d_comp_kv_f32_.ptr, f32_batch) != 0 ||
              loom_cuda_memcpy_d2d(kv_stream, seq.verify_staged_comp_gate[ks_idx].ptr,
                                   d_comp_gate_f32_.ptr, f32_batch) != 0 ||
              loom_cuda_memcpy_d2d(kv_stream, seq.verify_tmp_comp_state_kv[ks_idx].ptr,
                                   st_kv, f32_row) != 0 ||
              loom_cuda_memcpy_d2d(kv_stream, seq.verify_tmp_comp_state_sc[ks_idx].ptr,
                                   st_sc, f32_row) != 0) {
            return LOOM_ERR_CUDA;
          }
          st_kv = static_cast<float*>(seq.verify_tmp_comp_state_kv[ks_idx].ptr);
          st_sc = static_cast<float*>(seq.verify_tmp_comp_state_sc[ks_idx].ptr);
        }
        if (use_devpos) {
          if (loom_dsv41_compressor_ratio2_pool_devpos(
                  kv_stream,
                  static_cast<const float*>(d_comp_kv_f32_.ptr),
                  static_cast<const float*>(d_comp_gate_f32_.ptr),
                  st_kv, st_sc, start_pos_dev, T, HD, num_new,
                  d_comp_latent_.ptr, static_cast<int32_t*>(d_comp_positions_.ptr)) != 0 ||
              loom_cuda_rmsnorm_bf16(kv_stream, d_comp_latent_.ptr, layer.compressor.norm_w.ptr,
                                     num_new, HD, eps, d_comp_latent_.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else {
          if (loom_dsv41_compressor_ratio2_pool(kv_stream,
                                                static_cast<const float*>(d_comp_kv_f32_.ptr),
                                                static_cast<const float*>(d_comp_gate_f32_.ptr),
                                                st_kv, st_sc, start_pos, T, HD,
                                                d_comp_latent_.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
          if (num_new > 0) {
            if (loom_cuda_rmsnorm_bf16(kv_stream, d_comp_latent_.ptr, layer.compressor.norm_w.ptr,
                                       num_new, HD, eps, d_comp_latent_.ptr) != 0) {
              return LOOM_ERR_CUDA;
            }
            has_new_latent = true;
          }
        }
      }
      if (!use_devpos && has_new_latent) {
        h_comp_positions_.resize(static_cast<size_t>(num_new));
        for (int32_t u = 0; u < num_new; ++u) h_comp_positions_[static_cast<size_t>(u)] = (slot_start + u) * ratio;
        if (loom_cuda_memcpy_h2d(kv_stream, d_comp_positions_.ptr, h_comp_positions_.data(),
                                 h_comp_positions_.size() * sizeof(int32_t)) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }

    /* Indexer consumes pre-RoPE latent BEFORE compressed KV is RoPE'd and overwritten! */
    if (layer.indexer.present) {
      const int32_t IH = static_cast<int32_t>(cfg_.index_n_heads);
      const int32_t ID = static_cast<int32_t>(cfg_.index_head_dim);
      const size_t ik_row_b = loom_dsv41_mxfp4_kv_row_bytes(ID);
      if (layer.indexer.owns_k && layer.compressor.present && has_new_latent && src) {
        if (loom_cuda_gemm_bf16(kv_stream, d_comp_latent_.ptr, layer.indexer.wk_bf16.ptr, nullptr,
                                num_new, ID, HD, 1.0f, 0.0f, d_idx_k_tmp_.ptr) != 0 ||
            loom_cuda_rmsnorm_bf16(kv_stream, d_idx_k_tmp_.ptr, layer.indexer.k_norm_bf16.ptr,
                                   num_new, ID, eps, d_idx_k_tmp_.ptr) != 0 ||
            loom_dsv41_rope_tail_complex_bf16(kv_stream, d_idx_k_tmp_.ptr, comp_pos_dev,
                                              num_new, 1, ID, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (use_devpos) {
          if (loom_dsv41_quant_pack_mxfp4_kv_devpos(kv_stream, d_idx_k_tmp_.ptr, start_pos_dev,
                                                    T, ratio, ID, src->index_k.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else {
          uint8_t* dst_k = static_cast<uint8_t*>(src->index_k.ptr) +
                           static_cast<size_t>(slot_start) * ik_row_b;
          if (loom_dsv41_quant_pack_mxfp4_kv(kv_stream, d_idx_k_tmp_.ptr, num_new, ID, dst_k) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      }

      /* Also pack RoPE'd compressed KV onto kv_stream BEFORE joining so it overlaps indexer.wq_b on compute_stream_! */
      if (layer.compressor.present && has_new_latent && src) {
        if (loom_dsv41_rope_tail_complex_bf16(kv_stream, d_comp_latent_.ptr, comp_pos_dev,
                                              num_new, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (use_devpos) {
          if (loom_dsv41_quant_pack_nvfp4_kv_devpos(kv_stream, d_comp_latent_.ptr, start_pos_dev,
                                                    T, ratio, HD, src->compress_kv.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else {
          const size_t ckv_row_b = loom_dsv41_nvfp4_kv_row_bytes(HD);
          uint8_t* dst_c = static_cast<uint8_t*>(src->compress_kv.ptr) +
                           static_cast<size_t>(slot_start) * ckv_row_b;
          if (loom_dsv41_quant_pack_nvfp4_kv(kv_stream, d_comp_latent_.ptr, num_new, HD, dst_c) != 0) {
            return LOOM_ERR_CUDA;
          }
          if (!non_destructive) src->valid_slots = compress_total;
        }
      }

      if ((use_devpos || compress_total > 0) && src) {
        /* qr_fp8 / qr_sc still hold pre-quantized d_qr_ from step 3! */
        st = run_linear(layer.indexer.wq_b, d_qr_.ptr, qr_fp8, qr_sc, T, d_idx_q_.ptr);
        if (st != LOOM_OK) return st;
        if (loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_idx_q_.ptr, pos_dev,
                                              T, IH, ID, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
            loom_dsv41_act_quant_inplace_bf16(compute_stream_, d_idx_q_.ptr, T * IH, ID, /*mode=*/2) != 0 ||
            loom_cuda_gemm_bf16(compute_stream_, x_bf16, layer.indexer.weights_proj_bf16.ptr, nullptr,
                                T, IH, D, 1.0f, 0.0f, d_idx_weights_.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
        if ((st = join_aux_now()) != LOOM_OK) return st;
        if (use_devpos) {
          if (loom_dsv41_indexer_score_topk_mxfp4_devpos(
                  compute_stream_, d_idx_q_.ptr, src->index_k.ptr, d_idx_weights_.ptr,
                  start_pos_dev, T, ratio, ws_max_comp_len_, IH, ID, static_cast<int32_t>(cfg_.index_topk),
                  layer.indexer.is_candidate_source ? 1 : 0,
                  layer.indexer.uses_candidates ? 1 : 0,
                  static_cast<int32_t>(cfg_.candidate_topk_blocks),
                  static_cast<int32_t>(cfg_.candidate_block_size),
                  static_cast<float*>(d_idx_scores_.ptr),
                  static_cast<uint8_t*>(d_idx_cand_mask_.ptr),
                  static_cast<int32_t*>(d_idx_topk_.ptr)) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else {
          const int32_t eff_topk = std::min<int32_t>(static_cast<int32_t>(cfg_.index_topk), compress_total);
          if (loom_dsv41_indexer_score_topk_mxfp4(
                  compute_stream_, d_idx_q_.ptr, src->index_k.ptr, d_idx_weights_.ptr,
                  start_pos, T, ratio, compress_total, IH, ID, eff_topk,
                  layer.indexer.is_candidate_source ? 1 : 0,
                  layer.indexer.uses_candidates ? 1 : 0,
                  static_cast<int32_t>(cfg_.candidate_topk_blocks),
                  static_cast<int32_t>(cfg_.candidate_block_size),
                  static_cast<float*>(d_idx_scores_.ptr),
                  static_cast<uint8_t*>(d_idx_cand_mask_.ptr),
                  static_cast<int32_t*>(d_idx_topk_.ptr)) != 0) {
            return LOOM_ERR_CUDA;
          }
          shared_comp_k_ = eff_topk;
        }
      } else if (!use_devpos) {
        shared_comp_k_ = 0;
      }
    } else if (layer.compressor.present && has_new_latent && src) {
      if (loom_dsv41_rope_tail_complex_bf16(kv_stream, d_comp_latent_.ptr, comp_pos_dev,
                                            num_new, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (use_devpos) {
        if (loom_dsv41_quant_pack_nvfp4_kv_devpos(kv_stream, d_comp_latent_.ptr, start_pos_dev,
                                                  T, ratio, HD, src->compress_kv.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else {
        const size_t ckv_row_b = loom_dsv41_nvfp4_kv_row_bytes(HD);
        uint8_t* dst_c = static_cast<uint8_t*>(src->compress_kv.ptr) +
                         static_cast<size_t>(slot_start) * ckv_row_b;
        if (loom_dsv41_quant_pack_nvfp4_kv(kv_stream, d_comp_latent_.ptr, num_new, HD, dst_c) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (!non_destructive) src->valid_slots = compress_total;
      }
    }
  }

  if ((st = join_aux_now()) != LOOM_OK) return st;

  /* 6. Unified Packed Sparse Attention (MXFP8 Window Ring + MXFP8 New KV + NVFP4 Top-512 Compressed KV + attn_sink). */
  Dsv41KvSourceState* eff_src = use_devpos ? kv_src : shared_kv_src_;
  const bool use_comp = (layer.compress_ratio > 0 && eff_src != nullptr &&
                         (use_devpos || shared_comp_k_ > 0));
  const void* kv_comp_ptr = use_comp ? eff_src->compress_kv.ptr : nullptr;
  const int32_t* comp_idxs_ptr = kv_comp_ptr ? static_cast<const int32_t*>(d_idx_topk_.ptr) : nullptr;
  const int32_t comp_k = kv_comp_ptr ? (use_devpos ? static_cast<int32_t>(cfg_.index_topk) : shared_comp_k_) : 0;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  if (loom_dsv41_sparse_attn_packed(compute_stream_, d_q_.ptr,
                                    seq.window_kv[layer.layer_id].ptr, W,
                                    cur_win_kv_ptr, kv_comp_ptr,
                                    static_cast<const float*>(layer.attn_sink.ptr),
                                    static_cast<const int32_t*>(d_win_idxs_.ptr), win_k,
                                    comp_idxs_ptr, comp_k,
                                    T, H, HD, sm_scale, d_attn_o_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* Commit window KV ring immediately unless in non-destructive speculative verify! */
  if (!non_destructive) {
    if (use_devpos) {
      if (loom_dsv41_write_ring_kv_bytes_devpos(compute_stream_, cur_win_kv_ptr, start_pos_dev,
                                                T, W, static_cast<int32_t>(win_row_b),
                                                seq.window_kv[layer.layer_id].ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      write_ring_window_kv(compute_stream_, cur_win_kv_ptr, T, start_pos, W, win_row_b,
                           seq.window_kv[layer.layer_id].ptr);
    }
  }

  /* 7. Inverse RoPE on attention output tail 64 dims + grouped native FP8 wo_a + wo_b! */
  return run_attn_out_proj(layer, pos_dev, T, cos_tbl, sin_tbl, out_bf16);
}

}  // namespace loom
