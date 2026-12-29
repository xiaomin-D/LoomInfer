#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

LoomStatus Qwen4FlashModel::run_v2_backbone_layers(int32_t num_seqs,
                                                   int32_t T,
                                                   bool save_verify_inputs,
                                                   bool capture_dflash2_aux,
                                                   bool sparse_qsa,
                                                   bool use_global_idx,
                                                   bool has_final_lm,
                                                   bool* out_prev_norm_fused,
                                                   const std::function<LoomStatus()>& before_layer1,
                                                   bool mixed_sparse_qsa,
                                                   int32_t rope_pos_offset) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t CD = static_cast<int32_t>(cfg_.linear_conv_dim());
  const int32_t VD = static_cast<int32_t>(cfg_.linear_val_dim());
  const int32_t Hk = static_cast<int32_t>(cfg_.linear_num_key_heads);
  const int32_t Hv = static_cast<int32_t>(cfg_.linear_num_value_heads);
  const int32_t Dk = static_cast<int32_t>(cfg_.linear_key_head_dim);
  const int32_t Dv = static_cast<int32_t>(cfg_.linear_value_head_dim);
  const int32_t K = static_cast<int32_t>(cfg_.linear_conv_kernel_dim);

  const bool can_parallel_moe_mxfp8 =
      (aux_stream_ != nullptr && moe_fork_ev_ != nullptr && moe_join_ev_ != nullptr &&
       scratch_.mxfp8_sh_act_fp8.ptr != nullptr && scratch_.mxfp8_sh_act_sc.ptr != nullptr &&
       T >= 1 && T <= 32 && (D & 127) == 0 && (cfg_.shared_expert_intermediate_size & 127) == 0);
  const bool can_parallel_moe_bf16 =
      (((aux_stream_ != nullptr && moe_fork_ev_ != nullptr && moe_join_ev_ != nullptr) ||
        (unified_memory_ && !experts_l3_tiered_ && !experts_l1_cached_ && !experts_l1_indirect_)) &&
       T >= 1 && T <= 8 && (D & 63) == 0 && (cfg_.shared_expert_intermediate_size & 63) == 0);

  if (loom_cuda_embed_lookup_ihc(stream_, embed_tokens_.ptr, graph_runner_.d_token_ids(),
                                 T, V, D, HC, scratch_.h.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  bool prev_norm_fused = false;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (l == 1u && before_layer1) {
      LoomStatus pst = before_layer1();
      if (pst != LOOM_OK) return pst;
    }
    const auto& lg = layers_[l];
    if (lg.ple) {
      prev_norm_fused = false;
      const auto& ple = *lg.ple;
      const int32_t E_DIM = static_cast<int32_t>(cfg_.ple_embed_dim);
      void* gv_norm_dst = (save_verify_inputs && rollback_.ple_gv_norm_save.ptr)
                              ? rollback_.ple_gv_norm_save.ptr
                              : scratch_.ple_gv_norm.ptr;
      if (qwen4_ops_->ple_dequant_fp8_bf16(stream_, scratch_.ple_fp8.ptr, ple.weight_scale, static_cast<int64_t>(T) * E_DIM, scratch_.ple_emb.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream_, scratch_.ple_emb.ptr, ple.key_proj.ptr, nullptr,
                              T, HCD, E_DIM, 1.0f, 0.0f, scratch_.ple_k.ptr) != 0 ||
          qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.ple_k.ptr, ple.norm_key.ptr, T * HC, D, HC, cfg_.rms_norm_eps, scratch_.ple_k_norm.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream_, scratch_.ple_emb.ptr, ple.value_proj.ptr, nullptr,
                              T, D, E_DIM, 1.0f, 0.0f, scratch_.ple_v.ptr) != 0 ||
          qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.h.ptr, ple.norm_query.ptr, T * HC, D, HC, cfg_.rms_norm_eps, scratch_.ple_q_norm.ptr) != 0 ||
          qwen4_ops_->ple_gate_bf16(stream_, scratch_.ple_k_norm.ptr, scratch_.ple_q_norm.ptr, scratch_.ple_v.ptr, T, HC, D, scratch_.ple_gv.ptr) != 0 ||
          qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.ple_gv.ptr, ple.norm_conv.ptr, T * HC, D, HC, cfg_.rms_norm_eps, gv_norm_dst) != 0 ||
          qwen4_ops_->causal_conv1d_batched_bf16(stream_, gv_norm_dst, ple.conv1d_w.ptr, rpool_.ple_conv_pool_ptr(), graph_runner_.d_state_in_slots(), graph_runner_.d_state_out_slots(), graph_runner_.d_cu_tokens(), num_seqs, HCD, static_cast<int32_t>(cfg_.ple_conv_kernel_size), static_cast<int32_t>(cfg_.ple_conv_dilation()), /*apply_silu=*/1, scratch_.ple_conv_out.ptr) != 0 ||
          loom_cuda_add_bf16(stream_, scratch_.ple_gv.ptr, scratch_.ple_conv_out.ptr,
                             static_cast<int64_t>(T) * HCD, scratch_.ple_gv.ptr) != 0 ||
          loom_cuda_add_bf16(stream_, scratch_.h.ptr, scratch_.ple_gv.ptr,
                             static_cast<int64_t>(T) * HCD, scratch_.h.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    void* inj_ptr = nullptr;
    int32_t inj_stride = HC;
    const bool want_attn_mxfp8 =
        (sm120_mxfp8_active_ && T >= 2 && T <= 32 && (D & 127) == 0 &&
         scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr &&
         (lg.is_full_attn ? lg.qkv_idx_proj.quant : lg.in_proj_all.quant) == Qwen4DenseQuant::kRowFP8);
    bool attn_sub_in_mxfp8 = false;
    LoomStatus st = run_hc_pre(lg.attn_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr,
                               &inj_ptr, &inj_stride, /*skip_norm_quant=*/prev_norm_fused,
                               want_attn_mxfp8 ? scratch_.mxfp8_act_fp8.ptr : nullptr,
                               want_attn_mxfp8 ? scratch_.mxfp8_act_sc.ptr : nullptr,
                               &attn_sub_in_mxfp8);
    prev_norm_fused = false;
    if (st != LOOM_OK) return st;

    if (capture_dflash2_aux && l > 0u) {
      st = copy_dflash2_aux_if_target(l - 1u, scratch_.sub_in.ptr, T);
      if (st != LOOM_OK) return st;
    }

    if (!lg.is_full_attn) {
      const uint32_t lin = static_cast<uint32_t>(lg.linear_idx);
      st = run_dense_linear_bf16(lg.in_proj_all, scratch_.sub_in.ptr, T, scratch_.fused_proj.ptr,
                                 0.0f, attn_sub_in_mxfp8);
      if (st != LOOM_OK) return st;
      const void* qkv_ptr = nullptr;
      const void* z_ptr = nullptr;
      const void* b_ptr = nullptr;
      const void* a_ptr = nullptr;
      bool conv1d_done = false;
      if (num_seqs == 1 && T == 1 && !save_verify_inputs) {
        const auto* base = static_cast<const uint8_t*>(scratch_.fused_proj.ptr);
        qkv_ptr = base;
        z_ptr = base + static_cast<size_t>(CD) * 2;
        b_ptr = base + static_cast<size_t>(CD + VD) * 2;
        a_ptr = base + static_cast<size_t>(CD + VD + Hv) * 2;
      } else if (num_seqs == 1 && K == 4) {
        /* V2Pools fused split_gdn_in + ping-pong causal_conv1d(K=4, dil=1, SiLU): -30 launches/step on CUDA & Metal! */
        void* qkv_save = (save_verify_inputs && rollback_.ready) ? rollback_.verify_qkv_save[lin].ptr : nullptr;
        void* b_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_b_save[lin].ptr : scratch_.gdn_b.ptr;
        void* a_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_a_save[lin].ptr : scratch_.gdn_a.ptr;
        if (loom::runtime::call_desc(qwen4_ops_->split_gdn_conv1d_k4_pooled_bf16, stream_, LoomSplitGdnConvDesc{.fused_bf16 = scratch_.fused_proj.ptr, .conv_weight_bf16 = lg.conv1d_w.ptr, .conv_state_bf16 = rpool_.conv_pool_ptr(lin), .state_in_slots = graph_runner_.d_state_in_slots(), .state_out_slots = graph_runner_.d_state_out_slots(), .cu_tokens = graph_runner_.d_cu_tokens(), .num_tokens = T, .conv_dim = CD, .val_dim = VD, .num_v_heads = Hv, .apply_silu = /*apply_silu=*/1, .qkv_save_opt = qkv_save, .qkv_conv_out_bf16 = scratch_.qkv_conv.ptr, .z_out_bf16 = scratch_.z_or_gate.ptr, .b_out_bf16 = b_dst, .a_out_bf16 = a_dst}) != 0) {
          return LOOM_ERR_CUDA;
        }
        z_ptr = scratch_.z_or_gate.ptr;
        b_ptr = b_dst;
        a_ptr = a_dst;
        conv1d_done = true;
      } else {
        void* qkv_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_qkv_save[lin].ptr : scratch_.qkv.ptr;
        void* b_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_b_save[lin].ptr : scratch_.gdn_b.ptr;
        void* a_dst = (save_verify_inputs && rollback_.ready) ? rollback_.verify_a_save[lin].ptr : scratch_.gdn_a.ptr;
        if (qwen4_ops_->split_gdn_in_bf16(stream_, scratch_.fused_proj.ptr, T, CD, VD, Hv, qkv_dst, scratch_.z_or_gate.ptr, b_dst, a_dst) != 0) {
          return LOOM_ERR_CUDA;
        }
        qkv_ptr = qkv_dst;
        z_ptr = scratch_.z_or_gate.ptr;
        b_ptr = b_dst;
        a_ptr = a_dst;
      }
      if ((!conv1d_done &&
           qwen4_ops_->causal_conv1d_batched_bf16(stream_, qkv_ptr, lg.conv1d_w.ptr, rpool_.conv_pool_ptr(lin), graph_runner_.d_state_in_slots(), graph_runner_.d_state_out_slots(), graph_runner_.d_cu_tokens(), num_seqs, CD, K, /*dilation=*/1, /*apply_silu=*/1, scratch_.qkv_conv.ptr) != 0) ||
          loom::runtime::call_desc(qwen4_ops_->gated_delta_rule_batched_bf16, stream_, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = scratch_.qkv_conv.ptr, .a_bf16 = a_ptr, .b_bf16 = b_ptr, .a_log_bf16 = lg.a_log.ptr, .dt_bias_bf16 = lg.dt_bias.ptr, .state_f32 = static_cast<float*>(rpool_.delta_pool_ptr(lin)), .state_in_slots = graph_runner_.d_state_in_slots(), .state_out_slots = graph_runner_.d_state_out_slots(), .cu_tokens = graph_runner_.d_cu_tokens(), .num_tokens_or_seqs = num_seqs, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = cfg_.rms_norm_eps, .out_bf16 = scratch_.attn_out.ptr}) != 0) {
        return LOOM_ERR_CUDA;
      }
      st = run_gated_attn_out_proj(lg.out_proj, z_ptr, lg.gdn_norm.ptr, T, Hv, Dv, /*is_gdn=*/true);
      if (st != LOOM_OK) return st;
    } else {
      st = run_qsa_layer_v2_paged(lg, T, graph_runner_.d_positions(), graph_runner_.d_slot_mapping(),
                                  graph_runner_.d_req_slots(), graph_runner_.d_token_to_seq(),
                                  sparse_qsa, use_global_idx, attn_sub_in_mxfp8, mixed_sparse_qsa,
                                  graph_runner_.d_rope_positions(), rope_pos_offset);
      if (st != LOOM_OK) return st;
    }

    bool fuse_mlp_hc_norm = false;
    st = run_hc_inject_or_norm(lg.mlp_hc, inj_ptr, inj_stride, T, &fuse_mlp_hc_norm);
    if (st != LOOM_OK) return st;

    const bool want_mlp_mxfp8 =
        (can_parallel_moe_mxfp8 && sm120_mxfp8_active_ && T >= 2 && T <= 32 && (D & 127) == 0 &&
         scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr &&
         lg.shared_gu_s.quant == Qwen4DenseQuant::kRowFP8 && lg.shared_down.quant == Qwen4DenseQuant::kRowFP8);
    bool mlp_sub_in_mxfp8 = false;
    st = run_hc_pre(lg.mlp_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr,
                    &inj_ptr, &inj_stride, /*skip_norm_quant=*/fuse_mlp_hc_norm,
                    want_mlp_mxfp8 ? scratch_.mxfp8_act_fp8.ptr : nullptr,
                    want_mlp_mxfp8 ? scratch_.mxfp8_act_sc.ptr : nullptr,
                    &mlp_sub_in_mxfp8);
    if (st != LOOM_OK) return st;

    const bool use_parallel_moe =
        (can_parallel_moe_mxfp8 && lg.shared_gu_s.quant == Qwen4DenseQuant::kRowFP8 &&
         lg.shared_down.quant == Qwen4DenseQuant::kRowFP8) ||
        (can_parallel_moe_bf16 && lg.shared_gu_s.quant == Qwen4DenseQuant::kBF16 &&
         lg.shared_down.quant == Qwen4DenseQuant::kBF16);
    if (use_parallel_moe) {
      const void* next_norm_w = select_next_fused_hc_norm(l + 1u, active_num_layers_, has_final_lm);
      st = run_moe_and_inject_parallel(lg, T, inj_ptr, inj_stride, scratch_.h.ptr,
                                       next_norm_w, &prev_norm_fused, mlp_sub_in_mxfp8);
      if (st != LOOM_OK) return st;
    } else {
      st = run_moe_layer(lg, T);
      if (st != LOOM_OK) return st;
      const Qwen4HcWeights* next_hc_opt = nullptr;
      if (l + 1u < active_num_layers_) {
        if (!layers_[l + 1u].ple) next_hc_opt = &layers_[l + 1u].attn_hc;
      } else if (has_final_lm) {
        next_hc_opt = &final_hc_;
      }
      if (next_hc_opt) {
        st = run_hc_inject_or_norm(*next_hc_opt, inj_ptr, inj_stride, T, &prev_norm_fused);
      } else {
        st = run_hc_inject_only(inj_ptr, inj_stride, T);
      }
      if (st != LOOM_OK) return st;
    }
  }
  if (out_prev_norm_fused) *out_prev_norm_fused = prev_norm_fused;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::wait_async_backbone_barriers() {
  LoomStatus st = wait_rollback_on_main_stream();
  if (st != LOOM_OK) return st;
  st = wait_dflash2_commit_on_main_stream();
  return (st == LOOM_OK) ? wait_l1_promote_on_main_stream() : st;
}

LoomStatus Qwen4FlashModel::run_final_lm_head(int32_t T, bool prev_norm_fused, bool capture_dflash2_aux,
                                              int32_t lm_mode, bool d2h_argmax) {
  LoomStatus st = run_hc_pre(final_hc_, scratch_.h.ptr, T, scratch_.final_h.ptr, scratch_.h_norm.ptr,
                             nullptr, nullptr, /*skip_norm_quant=*/prev_norm_fused);
  if (st != LOOM_OK) return st;
  if (capture_dflash2_aux && dflash2_.enabled && dflash2_.needs_final_layer_aux) {
    st = copy_dflash2_aux_if_target(active_num_layers_ - 1u, scratch_.final_h.ptr, T);
    if (st != LOOM_OK) return st;
  }
  st = run_dense_linear_f32out(lm_head_, scratch_.final_h.ptr, T,
                               static_cast<float*>(scratch_.logits_f32.ptr));
  if (st != LOOM_OK) return st;
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  if (lm_mode < 0) {
    if (loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                             T, V, static_cast<int32_t*>(scratch_.argmax_id.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (d2h_argmax) {
      const size_t pkt_bytes = (static_cast<size_t>(T) * sizeof(int32_t) + 15u) & ~size_t(15u);
      if (use_mapped_step_signal_ && d_step_pkt_mapped_.ptr && d_step_flag_mapped_.ptr &&
          pkt_bytes <= d_step_pkt_mapped_.bytes) {
        if (publish_mapped_step_signal(scratch_.argmax_id.ptr, pkt_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else if (h_verify_argmax_pin_.data() &&
                 static_cast<size_t>(T) * sizeof(int32_t) <= h_verify_argmax_pin_.cap &&
                 loom_cuda_memcpy_d2h(stream_, h_verify_argmax_pin_.data(), scratch_.argmax_id.ptr,
                                      static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  } else if (lm_mode > 0) {
    if (loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                          T, V, lm_mode,
                          static_cast<int32_t*>(scratch_.sample_topk_ids.ptr),
                          static_cast<float*>(scratch_.sample_topk_vals.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (!graph_capturing_ && !graph_runner_.is_capturing()) {
    last_step_ran_fused_lm_ = true;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_backbone_v2_single(Qwen4SeqState& seq,
                                                   const int32_t* host_token_ids,
                                                   int32_t start_pos,
                                                   int32_t T,
                                                   bool save_verify_inputs,
                                                   bool capture_dflash2_aux,
                                                   int32_t include_lm_mode,
                                                   bool eligible_cuda_graph,
                                                   const std::function<LoomStatus()>& before_layer1) {
  const int32_t ps = kv_pool_.page_size();
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t smem_max_groups = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 8192 : 6144;
  const bool sparse_qsa = (start_pos + T > static_cast<int32_t>(cfg_.indexer_budget));
  const bool mixed_sparse_qsa = sparse_qsa && (start_pos + 1 <= static_cast<int32_t>(cfg_.indexer_budget));
  const bool use_global_idx =
      sparse_qsa &&
      (((start_pos + T) / R > smem_max_groups) ||
       (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && scratch_.idx_keys_global.ptr != nullptr));

  /* Plan step metadata into ONE 1.8 KiB LoomStepMeta upload (ZERO per-sequence graph pointers!). */
  runtime::LoomStepMeta meta{};
  meta.clear_to_sink();
  for (int32_t i = 0; i < T; ++i) {
    const int32_t pos = start_pos + i;
    const int32_t phys_p = kv_pool_.logical_to_phys_page(seq.kv_req_slot, pos / ps);
    if (phys_p <= 0) return LOOM_ERR_CUDA;
    meta.token_ids[i] = host_token_ids[i];
    meta.positions[i] = pos;
    meta.rope_positions[i] = pos + seq.mrope_position_delta;
    meta.slot_mapping[i] = phys_p * ps + (pos % ps);
    meta.token_to_seq[i] = 0;
  }
  meta.req_slots[0] = seq.kv_req_slot;
  meta.state_in_slots[0] = seq.state_slot;
  meta.state_out_slots[0] = save_verify_inputs ? verify_scratch_slot_ : seq.state_slot;
  meta.cu_tokens[0] = 0;
  meta.cu_tokens[1] = T;
  if (!graph_runner_.upload_meta(stream_, meta)) return LOOM_ERR_CUDA;

  const bool do_dflash2_aux = capture_dflash2_aux && dflash2_.enabled;
  auto record_body = [&]() -> LoomStatus {
    bool prev_norm_fused = false;
    LoomStatus st = run_v2_backbone_layers(/*num_seqs=*/1, T, save_verify_inputs, do_dflash2_aux,
                                           sparse_qsa, use_global_idx, include_lm_mode != 0, &prev_norm_fused,
                                           eligible_cuda_graph ? std::function<LoomStatus()>{} : before_layer1,
                                           mixed_sparse_qsa, seq.mrope_position_delta);
    if (st != LOOM_OK) return st;
    return (include_lm_mode != 0)
               ? run_final_lm_head(T, prev_norm_fused, do_dflash2_aux, include_lm_mode, /*d2h_argmax=*/true)
               : LOOM_OK;
  };

  /* Model-level global graph key (0 per-sequence pointers -> 0 recaptures across all requests!). */
  const bool emit_mapped =
      (include_lm_mode < 0 && use_mapped_step_signal_ && d_step_pkt_mapped_.ptr != nullptr &&
       d_step_flag_mapped_.ptr != nullptr &&
       ((static_cast<size_t>(T) * sizeof(int32_t) + 15u) & ~size_t(15u)) <= d_step_pkt_mapped_.bytes);
  const uint64_t lm_enc = static_cast<uint64_t>(include_lm_mode + 2);
  const uint64_t key =
      (1ULL << 56) | /* B=1 single-seq namespace */
      (static_cast<uint64_t>(T) << 40) |
      (static_cast<uint64_t>(mixed_sparse_qsa ? 1 : 0) << 37) |
      (static_cast<uint64_t>(save_verify_inputs ? 1 : 0) << 36) |
      (static_cast<uint64_t>(capture_dflash2_aux ? 1 : 0) << 35) |
      (static_cast<uint64_t>(sparse_qsa ? 1 : 0) << 34) |
      (static_cast<uint64_t>(use_global_idx ? 1 : 0) << 33) |
      (static_cast<uint64_t>(emit_mapped ? 1 : 0) << 32) |
      ((lm_enc & 0xFFULL) << 24) |
      ((reinterpret_cast<uintptr_t>(scratch_.h.ptr) >> 4) & 0xFFFFFFULL);
  auto on_replay = [&]() noexcept {
    if (include_lm_mode != 0) {
      last_step_ran_fused_lm_ = true;
      if (emit_mapped) {
        note_mapped_step_signal_submitted();
      }
    }
  };
  return graph_runner_.run_or_capture_with_replay_hook(key, stream_, eligible_cuda_graph, record_body, on_replay);
}

bool Qwen4FlashModel::will_use_v2_pingpong(const Qwen4SeqState& seq, int32_t T) const noexcept {
  return v2_pools_active_ && seq.uses_v2_kv && seq.state_slot > 0 && verify_scratch_slot_ > 0 &&
         !embed_l3_ondemand_ && T >= 1 && T <= 8 &&
         (!seq.has_vision() ||
          seq.seq_len >= seq.aligned_vision_end(static_cast<int32_t>(cfg_.indexer_compress_ratio)));
}

LoomStatus Qwen4FlashModel::run_backbone_tokens(Qwen4SeqState& seq,
                                                const int32_t* host_token_ids,
                                                int32_t start_pos,
                                                int32_t T,
                                                bool save_verify_inputs,
                                                bool profile_step,
                                                bool ple_already_staged,
                                                bool capture_dflash2_aux,
                                                bool ple_async_inflight,
                                                std::atomic<bool>* ple_async_ok,
                                                int32_t include_lm_mode) {
  last_step_ran_fused_lm_ = false;
  last_step_used_v2_pingpong_ = false;
  last_step_used_mapped_signal_ = false;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);

  /* Ensure any prior async rollback, DFlash2 commit, or indirect L1 expert promotion has completed! */
  if (LoomStatus wst = wait_async_backbone_barriers(); wst != LOOM_OK) return wst;

  host_positions_.resize(static_cast<size_t>(T));
  for (int32_t i = 0; i < T; ++i) host_positions_[static_cast<size_t>(i)] = start_pos + i;

  /* Overlap Layer-1 PLE NVMe pread with Layer-0 GPU compute!
   * In Qwen4, Layer 0 has no PLE and only Layer 1 has PLE, so starting async pread before Layer 0
   * and finalizing right before Layer 1 hides 0.35-0.90 ms of NVMe latency behind Layer 0! */
  const Qwen4PleWeights* overlap_ple_l1 = find_single_l1_ple(layers_, active_num_layers_);

  std::vector<int64_t> local_ple_rows;
  std::atomic<bool> local_ple_ok{true};
  std::atomic<bool>* active_ple_ok = ple_async_ok;
  bool waiting_ple_l1 = false;
  struct PleAsyncDrainGuard {
    const Qwen4PleWeights* ple = nullptr;
    bool* waiting = nullptr;
    ~PleAsyncDrainGuard() {
      if (waiting && *waiting && ple) {
        ple->wait_parallel_io();
        *waiting = false;
      }
    }
  } ple_drain_guard{overlap_ple_l1, &waiting_ple_l1};
  const size_t ple_tok_bytes = static_cast<size_t>(cfg_.ple_embed_dim);
  uint8_t* ple_hbuf = (overlap_ple_l1 != nullptr)
                          ? ensure_host_ple_buf(static_cast<size_t>(T) * ple_tok_bytes)
                          : nullptr;

  if (ple_async_inflight && overlap_ple_l1) {
    waiting_ple_l1 = true;
  } else if (!ple_already_staged) {
    if (overlap_ple_l1 && !overlap_ple_l1->l2_ram_resident && !profile_step && ple_hbuf) {
      const size_t n_heads = static_cast<size_t>(cfg_.ple_num_heads());
      compute_ple_ngram_rows(*overlap_ple_l1, seq.ple_prev_tokens, host_token_ids, T, local_ple_rows);
      start_ple_pread_async(*overlap_ple_l1, local_ple_rows.data(),
                            static_cast<size_t>(T) * n_heads, ple_hbuf, local_ple_ok);
      active_ple_ok = &local_ple_ok;
      waiting_ple_l1 = true;
    } else {
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        if (layers_[l].ple) {
          LoomStatus st = prefetch_ple_fp8(*layers_[l].ple, seq, host_token_ids, T);
          if (st != LOOM_OK) return st;
        }
      }
    }
  }

  auto abort_ple = [&]() {
    if (waiting_ple_l1 && overlap_ple_l1) {
      overlap_ple_l1->wait_parallel_io();
      waiting_ple_l1 = false;
    }
  };

  auto finalize_ple_l1 = [&](bool kick_stream) -> LoomStatus {
    if (!waiting_ple_l1 || !overlap_ple_l1) return LOOM_OK;
    if (kick_stream && overlap_ple_l1->has_pending_io()) (void)loom_cuda_stream_query(stream_);
    const uint64_t tw0 = pal::monotonic_ns();
    overlap_ple_l1->wait_parallel_io();
    waiting_ple_l1 = false;
    ++ple_pread_calls_;
    ple_pread_total_us_ += static_cast<double>(pal::monotonic_ns() - tw0) * 1e-3;
    if (active_ple_ok && !active_ple_ok->load(std::memory_order_relaxed)) return LOOM_ERR_IO;
    if (!ple_hbuf ||
        loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, ple_hbuf,
                             static_cast<size_t>(T) * ple_tok_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };

  /* V2 Fixed-Address Pool Fast Path (B=1, T=1..8):
   * Uses global RecurrentStatePool (O(1) Ping-Pong swap!) + ShuttleKvPool + model-level LoomGraphRunner! */
  if (will_use_v2_pingpong(seq, T)) {
    last_step_used_v2_pingpong_ = true;
    /* Keep the model-level V2 CUDA graph disabled when seq.has_vision(): qsa_compress_groups_paged_bf16
     * captures scalar rope_pos_offset = seq.mrope_position_delta by value, so sharing the delta=0 graph
     * would corrupt compressed QSA group RoPE while keying by arbitrary per-image deltas would proliferate
     * cached graphs across image resolutions (dynamic device offset requires a LoomQsaCompressPagedDesc ABI
     * extension left for a follow-up). Post-vision decode still uses V2 fixed-address pools + DFlash2. */
    const bool v2_graph_ok =
        cuda_graph_enabled_ && !unified_memory_ && (!experts_l1_cached_ || experts_l1_indirect_) &&
        !experts_l3_tiered_ && !profile_step && !seq.has_vision();
    if (v2_graph_ok) {
      if (LoomStatus pst = finalize_ple_l1(/*kick_stream=*/false); pst != LOOM_OK) return pst;
      return run_backbone_v2_single(seq, host_token_ids, start_pos, T, save_verify_inputs,
                                    capture_dflash2_aux, include_lm_mode, true);
    }
    LoomStatus vst = run_backbone_v2_single(
        seq, host_token_ids, start_pos, T, save_verify_inputs, capture_dflash2_aux, include_lm_mode, false,
        [&]() -> LoomStatus { return finalize_ple_l1(/*kick_stream=*/true); });
    abort_ple();
    return vst;
  }

  /* Zero-Recapture 40-Layer Backbone CUDA Graph Fast Path (Discrete CUDA Full-VRAM, T=1..8, dense & sparse QSA!):
   * Collapses ~800 WSL2/CUDA kernel launches into ONE single cudaGraphLaunch (~15 us CPU overhead!). */
  const bool sparse_qsa_step = (start_pos + T > static_cast<int32_t>(cfg_.indexer_budget));
  const bool mixed_sparse_step = sparse_qsa_step && (start_pos + 1 <= static_cast<int32_t>(cfg_.indexer_budget));
  const bool eligible_cuda_graph =
      cuda_graph_enabled_ && !unified_memory_ && (!experts_l1_cached_ || experts_l1_indirect_) &&
      !experts_l3_tiered_ && !embed_l3_ondemand_ && !profile_step && !seq.has_vision() && T >= 1 && T <= 8;

  if (eligible_cuda_graph) {
    /* For sparse QSA (>2048 ctx), ensure all historical groups [0 .. start_pos/R) are compressed once before launch. */
    const int32_t R_idx = static_cast<int32_t>(cfg_.indexer_compress_ratio);
    if (sparse_qsa_step) {
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        const auto& lg = layers_[l];
        if (!lg.is_full_attn) continue;
        auto& qc = seq.qsa_caches[static_cast<size_t>(lg.full_idx)];
        if (qc.num_compressed_groups < start_pos / R_idx) {
          LoomStatus cst = compress_pending_qsa_groups(lg, qc, start_pos, 0);
          if (cst != LOOM_OK) {
            abort_ple();
            return cst;
          }
        }
      }
    }
    auto advance_qsa_groups = [&]() {
      if (!sparse_qsa_step) return;
      const int32_t target_g = (start_pos + T) / R_idx;
      for (auto& qc : seq.qsa_caches) {
        if (qc.num_compressed_groups < target_g) qc.num_compressed_groups = target_g;
      }
    };

    /* Stage token_ids & positions first; Layer-1 PLE NVMe pread overlaps behind Layer-0 CUDA Graph! */
    if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, host_token_ids,
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, host_positions_.data(),
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
      abort_ple();
      return LOOM_ERR_CUDA;
    }

    auto finalize_ple_before_l1 = [&]() -> LoomStatus { return finalize_ple_l1(/*kick_stream=*/true); };

    const void* d0_ptr = seq.delta_states.empty() ? nullptr : seq.delta_states[0].ptr;
    const void* dc0_ptr = seq.delta_conv_states.empty() ? nullptr : seq.delta_conv_states[0].ptr;
    const void* pc_ptr = seq.ple_conv_state.ptr;
    const void* qk0_ptr = seq.qsa_caches.empty() ? nullptr : seq.qsa_caches[0].k_cache.ptr;
    const void* h_ptr = scratch_.h.ptr;
    const void* rb_d0_ptr = (save_verify_inputs && !rollback_.delta_backup.empty())
                                ? rollback_.delta_backup[0].ptr
                                : nullptr;
    const bool single_graph = !waiting_ple_l1;
    const int32_t fused_lm_mode = single_graph ? include_lm_mode : 0;
    const bool emit_mapped_non_v2 =
        (fused_lm_mode < 0 && use_mapped_step_signal_ && d_step_pkt_mapped_.ptr != nullptr &&
         d_step_flag_mapped_.ptr != nullptr &&
         ((static_cast<size_t>(T) * sizeof(int32_t) + 15u) & ~size_t(15u)) <= d_step_pkt_mapped_.bytes);
    auto on_fused_graph_launched = [&]() noexcept {
      if (fused_lm_mode != 0) {
        last_step_ran_fused_lm_ = true;
        if (emit_mapped_non_v2) {
          note_mapped_step_signal_submitted();
        }
      }
    };

    for (const auto& g : seq.backbone_graphs) {
      if (g.exec_l0 && g.T == T && g.save_verify == save_verify_inputs && g.capture_dflash2 == capture_dflash2_aux &&
          g.sparse_qsa == sparse_qsa_step && g.single_graph == single_graph &&
          g.include_lm_mode == fused_lm_mode && g.emit_mapped == emit_mapped_non_v2 &&
          g.mixed_sparse_qsa == mixed_sparse_step &&
          g.delta0_ptr == d0_ptr && g.delta_conv0_ptr == dc0_ptr && g.ple_conv_ptr == pc_ptr &&
          g.qsa0_k_ptr == qk0_ptr && g.h_ptr == h_ptr && g.rollback_delta0_ptr == rb_d0_ptr) {
        if (loom_cuda_graph_launch(g.exec_l0, stream_) != 0) {
          abort_ple();
          return LOOM_ERR_CUDA;
        }
        if (single_graph) on_fused_graph_launched();
        LoomStatus pst = finalize_ple_before_l1();
        if (pst != LOOM_OK) return pst;
        if (g.exec_l1 && loom_cuda_graph_launch(g.exec_l1, stream_) != 0) return LOOM_ERR_CUDA;
        advance_qsa_groups();
        return LOOM_OK;
      }
    }

    const bool can_parallel_moe_mxfp8 =
        (aux_stream_ != nullptr && moe_fork_ev_ != nullptr && moe_join_ev_ != nullptr &&
         scratch_.mxfp8_sh_act_fp8.ptr != nullptr && scratch_.mxfp8_sh_act_sc.ptr != nullptr &&
         T >= 1 && T <= 8 && (D & 127) == 0 && (cfg_.shared_expert_intermediate_size & 127) == 0);
    const bool can_parallel_moe_bf16 =
        (((aux_stream_ != nullptr && moe_fork_ev_ != nullptr && moe_join_ev_ != nullptr) ||
          (unified_memory_ && !experts_l3_tiered_ && !experts_l1_cached_ && !experts_l1_indirect_)) &&
         T >= 1 && T <= 8 && (D & 63) == 0 && (cfg_.shared_expert_intermediate_size & 63) == 0);
    const size_t conv_bytes_bk = static_cast<size_t>(cfg_.linear_conv_dim()) *
                                 (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
    const size_t ple_conv_bytes_bk = !cfg_.ple_layer_ids.empty()
                                         ? static_cast<size_t>(cfg_.hc_hidden_size()) *
                                               cfg_.ple_conv_state_len() * sizeof(uint16_t)
                                         : 0u;

    auto run_layer_range_graphable = [&](uint32_t l_beg, uint32_t l_end) -> LoomStatus {
      LoomStatus st = LOOM_OK;
      if (l_beg == 0u) {
        if (fused_lm_mode != 0 && save_verify_inputs && rollback_.ready) {
          for (uint32_t i = 0; i < num_linear_layers_; ++i) {
            if (loom_cuda_memcpy_d2d(stream_, rollback_.delta_conv_backup[i].ptr,
                                     seq.delta_conv_states[i].ptr, conv_bytes_bk) != 0) {
              return LOOM_ERR_CUDA;
            }
          }
          if (ple_conv_bytes_bk > 0) {
            if (loom_cuda_memcpy_d2d(stream_, rollback_.ple_conv_backup.ptr,
                                     seq.ple_conv_state.ptr, ple_conv_bytes_bk) != 0) {
              return LOOM_ERR_CUDA;
            }
          }
        }
        st = embed_lookup_tokens(host_token_ids, T, HC, scratch_.h.ptr);
        if (st != LOOM_OK) return st;
      }
      bool prev_norm_fused = false;
      for (uint32_t l = l_beg; l < l_end; ++l) {
        const auto& lg = layers_[l];
        if (lg.ple) {
          prev_norm_fused = false;
          st = run_ple_layer(*lg.ple, seq, T, save_verify_inputs);
          if (st != LOOM_OK) return st;
        }
        void* inj_ptr = nullptr;
        int32_t inj_stride = HC;
        st = run_hc_pre(lg.attn_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr,
                        &inj_ptr, &inj_stride, /*skip_norm_quant=*/prev_norm_fused);
        prev_norm_fused = false;
        if (st != LOOM_OK) return st;
        if (capture_dflash2_aux && dflash2_.enabled && l > 0u) {
          st = copy_dflash2_aux_if_target(l - 1u, scratch_.sub_in.ptr, T);
          if (st != LOOM_OK) return st;
        }
        if (!lg.is_full_attn) {
          st = run_deltanet_layer(lg, seq, T, save_verify_inputs);
        } else {
          st = run_qsa_layer(lg, seq.qsa_caches[static_cast<size_t>(lg.full_idx)],
                             start_pos, T, 0, /*graph_mode=*/true);
        }
        if (st != LOOM_OK) return st;
        bool fuse_mlp_hc_norm = false;
        st = run_hc_inject_or_norm(lg.mlp_hc, inj_ptr, inj_stride, T, &fuse_mlp_hc_norm);
        if (st != LOOM_OK) return st;
        st = run_hc_pre(lg.mlp_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr,
                        &inj_ptr, &inj_stride, /*skip_norm_quant=*/fuse_mlp_hc_norm);
        if (st != LOOM_OK) return st;
        const bool use_parallel_moe =
            (can_parallel_moe_mxfp8 && lg.shared_gu_s.quant == Qwen4DenseQuant::kRowFP8 &&
             lg.shared_down.quant == Qwen4DenseQuant::kRowFP8) ||
            (can_parallel_moe_bf16 && lg.shared_gu_s.quant == Qwen4DenseQuant::kBF16 &&
             lg.shared_down.quant == Qwen4DenseQuant::kBF16);
        if (use_parallel_moe) {
          const void* next_norm_w = select_next_fused_hc_norm(
              l + 1u, l_end, fused_lm_mode != 0 && l_end >= active_num_layers_);
          st = run_moe_and_inject_parallel(lg, T, inj_ptr, inj_stride, scratch_.h.ptr,
                                           next_norm_w, &prev_norm_fused);
          if (st != LOOM_OK) return st;
        } else {
          st = run_moe_layer(lg, T);
          if (st != LOOM_OK) return st;
          st = run_hc_inject_only(inj_ptr, inj_stride, T);
          if (st != LOOM_OK) return st;
        }
      }
      if (fused_lm_mode != 0 && l_end >= active_num_layers_) {
        return run_final_lm_head(T, prev_norm_fused, capture_dflash2_aux, fused_lm_mode, /*d2h_argmax=*/true);
      }
      return LOOM_OK;
    };

    const uint32_t l0_end = single_graph ? active_num_layers_ : std::min<uint32_t>(1u, active_num_layers_);
    auto run_eager_split = [&]() -> LoomStatus {
      LoomStatus st = run_layer_range_graphable(0u, l0_end);
      if (st != LOOM_OK) { abort_ple(); return st; }
      st = finalize_ple_before_l1();
      if (st != LOOM_OK) return st;
      if (l0_end < active_num_layers_) st = run_layer_range_graphable(l0_end, active_num_layers_);
      if (st == LOOM_OK) {
        advance_qsa_groups();
      }
      return st;
    };
    const uint32_t warm_bit = ((T == 1) ? 1u : 2u) | ((fused_lm_mode > 0) ? 4u : 0u);
    if ((decode_warm_mask_ & warm_bit) != warm_bit) {
      LoomStatus st = run_eager_split();
      if (st == LOOM_OK) decode_warm_mask_ |= warm_bit;
      return st;
    }

    /* Pre-reserve non-V2 graph cache BEFORE capture/launch so push_back cannot throw after GPU submit! */
    try {
      seq.backbone_graphs.reserve(seq.backbone_graphs.size() + 1u);
    } catch (const std::bad_alloc&) {
      return run_eager_split();
    }

    auto capture_exec = [&](uint32_t lb, uint32_t le, void** out_exec) -> bool {
      *out_exec = nullptr;
      if (loom_cuda_graph_begin_capture(stream_) != 0) return false;
      GraphCaptureScope cap_scope{graph_capturing_};
      struct EndGuard {
        void* cu_stream;
        bool ended = false;
        ~EndGuard() noexcept {
          if (!ended) {
            void* leaked = nullptr;
            if (loom_cuda_graph_end_capture(cu_stream, &leaked) == 0 && leaked != nullptr) {
              loom_cuda_graph_destroy(leaked);
            }
          }
        }
      } end_guard{stream_, false};
      const LoomStatus st = run_layer_range_graphable(lb, le);
      const int32_t end_rc = loom_cuda_graph_end_capture(stream_, out_exec);
      end_guard.ended = true;
      if (end_rc == 0 && st == LOOM_OK && *out_exec) return true;
      if (*out_exec) { loom_cuda_graph_destroy(*out_exec); *out_exec = nullptr; }
      return false;
    };

    void* exec_l0 = nullptr;
    void* exec_l1 = nullptr;
    if (capture_exec(0u, l0_end, &exec_l0)) {
      if (loom_cuda_graph_launch(exec_l0, stream_) != 0) {
        loom_cuda_graph_destroy(exec_l0);
        abort_ple();
        return LOOM_ERR_CUDA;
      }
      if (single_graph) on_fused_graph_launched();
      if (LoomStatus pst = finalize_ple_before_l1(); pst != LOOM_OK) {
        loom_cuda_graph_destroy(exec_l0);
        return pst;
      }
      bool cap_ok = (l0_end >= active_num_layers_);
      if (!cap_ok && capture_exec(l0_end, active_num_layers_, &exec_l1)) {
        if (loom_cuda_graph_launch(exec_l1, stream_) != 0) {
          loom_cuda_graph_destroy(exec_l0);
          loom_cuda_graph_destroy(exec_l1);
          return LOOM_ERR_CUDA;
        }
        cap_ok = true;
      }
      if (cap_ok) {
        seq.backbone_graphs.push_back(Qwen4SeqState::BackboneGraphEntry{
            exec_l0, exec_l1, T, save_verify_inputs, capture_dflash2_aux, sparse_qsa_step,
            d0_ptr, dc0_ptr, pc_ptr, qk0_ptr, h_ptr, rb_d0_ptr, single_graph, fused_lm_mode,
            emit_mapped_non_v2, mixed_sparse_step});
        advance_qsa_groups();
        return LOOM_OK;
      }
      loom_cuda_graph_destroy(exec_l0);
      cuda_graph_enabled_ = false;
      LoomStatus st_fb1 = run_layer_range_graphable(l0_end, active_num_layers_);
      if (st_fb1 == LOOM_OK) {
        advance_qsa_groups();
      }
      return st_fb1;
    }
    cuda_graph_enabled_ = false;
    return run_eager_split();
  }

  if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, host_token_ids,
                           static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, host_positions_.data(),
                           static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
      embed_lookup_tokens(host_token_ids, T, HC, scratch_.h.ptr) != LOOM_OK) {
    abort_ple();
    return LOOM_ERR_CUDA;
  }
  if (seq.has_vision()) {
    if (LoomStatus ist = inject_vision_embeddings(seq, start_pos, T, HC, scratch_.h.ptr); ist != LOOM_OK) {
      abort_ple();
      return ist;
    }
  }

  /* For V2 paged prefill (T > 8), upload physical KV slot_mapping + req_slot once before the 40-layer loop. */
  const bool eager_v2_paged = (seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0);
  const int32_t eager_R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t eager_smem_g = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 8192 : 6144;
  const bool eager_sparse = (start_pos + T > static_cast<int32_t>(cfg_.indexer_budget));
  const bool eager_mixed_sparse = eager_sparse && (start_pos + 1 <= static_cast<int32_t>(cfg_.indexer_budget));
  const bool eager_global_idx =
      eager_sparse &&
      (((start_pos + T) / eager_R > eager_smem_g) ||
       (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && scratch_.idx_keys_global.ptr != nullptr));

  /* Prepare 3D Interleaved MRoPE or shifted 1D RoPE coordinates when sequence contains vision spans. */
  const bool eager_need_mrope = seq.has_vision() && (start_pos < seq.aligned_vision_end(eager_R));
  const int32_t eager_rope_offset = seq.has_vision() ? seq.mrope_position_delta : 0;
  const int32_t* eager_d_mrope = nullptr;
  const int32_t* eager_d_rope = static_cast<const int32_t*>(scratch_.positions.ptr);
  int32_t v2_grp_g0 = 0;
  int32_t v2_grp_ng = 0;
  const int32_t* v2_d_grp_mrope = nullptr;
  if (eager_need_mrope) {
    v2_grp_g0 = start_pos / eager_R;
    v2_grp_ng = (start_pos + T) / eager_R - v2_grp_g0;
    if (LoomStatus mst = upload_mrope_positions(seq, start_pos, T, 0, v2_grp_ng, eager_d_mrope); mst != LOOM_OK) {
      abort_ple();
      return mst;
    }
    if (eager_v2_paged) {
      if (v2_grp_ng > 0) {
        host_grp_mrope_positions_.resize(static_cast<size_t>(v2_grp_ng) * 3ULL);
        for (int32_t i = 0; i < v2_grp_ng; ++i) {
          seq.mrope_pos_for((v2_grp_g0 + i) * eager_R,
                            host_grp_mrope_positions_.data() + static_cast<size_t>(i) * 3ULL);
        }
        if (loom_cuda_memcpy_h2d(stream_, scratch_.idx_grp_mrope_pos.ptr, host_grp_mrope_positions_.data(),
                                 host_grp_mrope_positions_.size() * sizeof(int32_t)) != 0) {
          abort_ple();
          return LOOM_ERR_CUDA;
        }
      }
      v2_d_grp_mrope = static_cast<const int32_t*>(scratch_.idx_grp_mrope_pos.ptr);
    }
  } else if (eager_v2_paged && eager_rope_offset != 0) {
    host_rope_positions_.resize(static_cast<size_t>(T));
    for (int32_t i = 0; i < T; ++i) host_rope_positions_[static_cast<size_t>(i)] = start_pos + i + eager_rope_offset;
    if (loom_cuda_memcpy_h2d(stream_, scratch_.shifted_rope_pos.ptr, host_rope_positions_.data(),
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
      abort_ple();
      return LOOM_ERR_CUDA;
    }
    eager_d_rope = static_cast<const int32_t*>(scratch_.shifted_rope_pos.ptr);
  }
  if (eager_v2_paged) {
    const int32_t ps = kv_pool_.page_size();
    host_slot_mapping_.resize(static_cast<size_t>(T));
    for (int32_t i = 0; i < T; ++i) {
      const int32_t pos = start_pos + i;
      const int32_t phys_p = kv_pool_.logical_to_phys_page(seq.kv_req_slot, pos / ps);
      if (phys_p <= 0) {
        abort_ple();
        return LOOM_ERR_CUDA;
      }
      host_slot_mapping_[static_cast<size_t>(i)] = phys_p * ps + (pos % ps);
    }
    const int32_t rslot = seq.kv_req_slot;
    if (loom_cuda_memcpy_h2d(stream_, scratch_.v2_slot_mapping.ptr, host_slot_mapping_.data(),
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream_, scratch_.v2_req_slots.ptr, &rslot, sizeof(int32_t)) != 0) {
      abort_ple();
      return LOOM_ERR_CUDA;
    }
  }

  double t_ple_us = 0, t_hc_us = 0, t_gdn_us = 0, t_qsa_us = 0, t_moe_us = 0;
  auto sync_mark = [&](double& acc_us, uint64_t& t_prev) {
    if (!profile_step) return;
    loom_cuda_stream_sync(stream_);
    const uint64_t now = pal::monotonic_ns();
    acc_us += static_cast<double>(now - t_prev) * 1e-3;
    t_prev = now;
  };
  uint64_t t_mark = profile_step ? pal::monotonic_ns() : 0;

  if (experts_l3_tiered_) {
    if (l3_layer_pinned_) {
      loom_cuda_stream_sync(stream_);
      shuttle_.unpin_layer_experts();
      l3_layer_pinned_ = false;
    }
    shuttle_.begin_expert_step();
  }

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto& lg = layers_[l];
    LoomStatus st = LOOM_OK;
    if (l == 1u) {
      if (LoomStatus pst = finalize_ple_l1(/*kick_stream=*/true); pst != LOOM_OK) return pst;
    }
    if (lg.ple) {
      st = run_ple_layer(*lg.ple, seq, T, save_verify_inputs);
      if (st != LOOM_OK) { abort_ple(); return st; }
      sync_mark(t_ple_us, t_mark);
    }

    /* Attention / DeltaNet block with Hyper-Connection gated residual. */
    void* inj_ptr = nullptr;
    int32_t inj_stride = HC;
    st = run_hc_pre(lg.attn_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr, &inj_ptr, &inj_stride);
    if (st != LOOM_OK) { abort_ple(); return st; }
    if (capture_dflash2_aux && dflash2_.enabled && l > 0u) {
      st = copy_dflash2_aux_if_target(l - 1u, scratch_.sub_in.ptr, T);
      if (st != LOOM_OK) { abort_ple(); return st; }
    }
    sync_mark(t_hc_us, t_mark);

    if (!lg.is_full_attn) {
      st = run_deltanet_layer(lg, seq, T, save_verify_inputs);
      if (st != LOOM_OK) { abort_ple(); return st; }
      sync_mark(t_gdn_us, t_mark);
    } else if (eager_v2_paged) {
      st = run_qsa_layer_v2_paged(lg, T,
                                  static_cast<const int32_t*>(scratch_.positions.ptr),
                                  static_cast<const int32_t*>(scratch_.v2_slot_mapping.ptr),
                                  static_cast<const int32_t*>(scratch_.v2_req_slots.ptr),
                                  static_cast<const int32_t*>(scratch_.v2_tok_to_seq.ptr),
                                  eager_sparse, eager_global_idx, /*sub_in_mxfp8_ready=*/false, eager_mixed_sparse,
                                  eager_d_rope, eager_rope_offset, eager_d_mrope,
                                  v2_grp_g0, v2_grp_ng, v2_d_grp_mrope);
      if (st != LOOM_OK) { abort_ple(); return st; }
      sync_mark(t_qsa_us, t_mark);
    } else {
      st = run_qsa_layer(lg, seq.qsa_caches[static_cast<size_t>(lg.full_idx)], start_pos, T,
                         eager_rope_offset, /*graph_mode=*/false, eager_d_mrope,
                         seq.has_vision() ? &seq : nullptr);
      if (st != LOOM_OK) { abort_ple(); return st; }
      sync_mark(t_qsa_us, t_mark);
    }

    bool fuse_mlp_hc_norm = false;
    st = run_hc_inject_or_norm(lg.mlp_hc, inj_ptr, inj_stride, T, &fuse_mlp_hc_norm);
    if (st != LOOM_OK) { abort_ple(); return st; }

    /* MoE block with Hyper-Connection gated residual. */
    st = run_hc_pre(lg.mlp_hc, scratch_.h.ptr, T, scratch_.sub_in.ptr, scratch_.h_norm.ptr,
                    &inj_ptr, &inj_stride, /*skip_norm_quant=*/fuse_mlp_hc_norm);
    if (st != LOOM_OK) { abort_ple(); return st; }
    sync_mark(t_hc_us, t_mark);

    st = run_moe_layer(lg, T);
    if (st != LOOM_OK) { abort_ple(); return st; }
    sync_mark(t_moe_us, t_mark);

    st = run_hc_inject_only(inj_ptr, inj_stride, T);
    if (st != LOOM_OK) { abort_ple(); return st; }
    sync_mark(t_hc_us, t_mark);
  }
  abort_ple();
  if (T == 1) decode_warm_mask_ |= 1u;
  else if (T <= 8) decode_warm_mask_ |= 2u;

  if (experts_l3_tiered_ && l3_layer_pinned_) {
    if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
    shuttle_.unpin_layer_experts();
    l3_layer_pinned_ = false;
  }

  if (profile_step) {
    const double tot = t_ple_us + t_hc_us + t_gdn_us + t_qsa_us + t_moe_us;
    std::fprintf(stderr,
                 "[Loom][Qwen4][Profile T=%d pos=%d] backbone=%.2fms | PLE=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f\n",
                 T, start_pos + T, tot * 1e-3, t_ple_us * 1e-3, t_hc_us * 1e-3, t_gdn_us * 1e-3,
                 t_qsa_us * 1e-3, t_moe_us * 1e-3);
  }
  return LOOM_OK;
}

}  // namespace loom
