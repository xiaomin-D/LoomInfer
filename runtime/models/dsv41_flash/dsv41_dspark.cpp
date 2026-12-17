#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace loom {

namespace {

inline void write_mtp_ring_kv(void* stream,
                              const void* src_rows,
                              int32_t count,
                              int32_t start_pos,
                              int32_t win,
                              size_t row_bytes,
                              void* dst_ring_rows) {
  if (count <= 0) return;
  const int32_t keep = std::min(count, win);
  const int32_t src_off = count - keep;
  const int32_t first_pos = start_pos + src_off;
  const int32_t ring_start = first_pos % win;
  const int32_t part1 = std::min(keep, win - ring_start);
  const uint8_t* src = static_cast<const uint8_t*>(src_rows);
  uint8_t* dst = static_cast<uint8_t*>(dst_ring_rows);
  loom_cuda_memcpy_d2d(stream, dst + static_cast<size_t>(ring_start) * row_bytes,
                       src + static_cast<size_t>(src_off) * row_bytes,
                       static_cast<size_t>(part1) * row_bytes);
  if (part1 < keep) {
    loom_cuda_memcpy_d2d(stream, dst,
                         src + static_cast<size_t>(src_off + part1) * row_bytes,
                         static_cast<size_t>(keep - part1) * row_bytes);
  }
}

}  // namespace

LoomStatus Dsv41FlashModel::dspark_seed_batch(Dsv41SequenceState& seq,
                                              const void* main_hidden_bf16,
                                              int32_t start_pos,
                                              int32_t count) {
  if (active_mtp_layers_ == 0 || count <= 0) return LOOM_OK;
  LoomStatus st = ensure_rope_tables(start_pos + count);
  if (st != LOOM_OK) return st;
  st = ensure_workspace(count, ws_max_comp_len_);
  if (st != LOOM_OK) return st;

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const float eps = cfg_.rms_norm_eps;
  const auto* cos_tbl = static_cast<const float*>(rope_swa_cos_.ptr);
  const auto* sin_tbl = static_cast<const float*>(rope_swa_sin_.ptr);

  /* main_x = main_norm(main_proj(main_hidden)) */
  st = run_linear(mtp_layers_[0].main_proj, main_hidden_bf16, nullptr, nullptr, count, d_main_x_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_main_x_.ptr, mtp_layers_[0].main_norm.ptr,
                             count, D, eps, d_main_x_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const size_t pos_bytes = static_cast<size_t>(count) * sizeof(int32_t);
  if (!h_step_pos_pin_.ensure(pos_bytes)) return LOOM_ERR_OOM_HOST;
  int32_t* h_pos = h_step_pos_pin_.as<int32_t>();
  for (int32_t i = 0; i < count; ++i) h_pos[i] = start_pos + i;
  if (loom_cuda_memcpy_h2d(compute_stream_, d_positions_.ptr, h_pos, pos_bytes) != 0 ||
      loom_dsv41_act_quant_mxfp8(compute_stream_, d_main_x_.ptr, count, D,
                                 d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const size_t win_row_b = loom_dsv41_mxfp8_kv_row_bytes(HD);
  for (uint32_t m = 0; m < active_mtp_layers_; ++m) {
    const auto& ml = mtp_layers_[m].base;
    st = run_linear(ml.wkv, d_main_x_.ptr, d_act_fp8_.ptr, d_act_ue8m0_.ptr, count, d_kv_cur_.ptr);
    if (st != LOOM_OK) return st;
    if (loom_cuda_rmsnorm_bf16(compute_stream_, d_kv_cur_.ptr, ml.kv_norm.ptr,
                               count, HD, eps, d_kv_cur_.ptr) != 0 ||
        loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_kv_cur_.ptr,
                                          static_cast<const int32_t*>(d_positions_.ptr),
                                          count, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
        loom_dsv41_quant_pack_mxfp8_kv(compute_stream_, d_kv_cur_.ptr, count, HD, d_kv_cur_mxfp8_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    write_mtp_ring_kv(compute_stream_, d_kv_cur_mxfp8_.ptr, count, start_pos, W, win_row_b, seq.mtp_window_kv[m].ptr);
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::dspark_seed_batched_decode(
    const std::vector<Dsv41SequenceState*>& ready_seqs,
    const std::vector<int32_t>& ready_positions) {
  const int32_t R = static_cast<int32_t>(ready_seqs.size());
  if (active_mtp_layers_ == 0 || R <= 0 || ready_positions.size() != ready_seqs.size()) {
    return LOOM_OK;
  }
  const size_t mh_row_bytes =
      std::max<size_t>(cfg_.dspark_target_layer_ids.size(), 1) * cfg_.hidden_size * 2;
  int32_t max_pos = 0;
  for (int32_t p : ready_positions) {
    if (p > max_pos) max_pos = p;
  }
  LoomStatus st = ensure_rope_tables(max_pos + 1);
  if (st != LOOM_OK) return st;
  st = ensure_workspace(R, ws_max_comp_len_);
  if (st != LOOM_OK) return st;

  /* Stage previous main_hidden rows into dead post-backbone scratch (d_eng_kv_bf16_ or d_h_hc_tmp_)
   * so d_main_hidden_ (holding current step's newly captured target hidden states!) is NEVER
   * overwritten before we save it! */
  const size_t stage_bytes = static_cast<size_t>(R) * mh_row_bytes;
  void* stage_buf = nullptr;
  if (d_eng_kv_bf16_.ptr && d_eng_kv_bf16_.bytes >= stage_bytes) {
    stage_buf = d_eng_kv_bf16_.ptr;
  } else if (d_h_hc_tmp_.ptr && d_h_hc_tmp_.bytes >= stage_bytes) {
    stage_buf = d_h_hc_tmp_.ptr;
  }
  if (!stage_buf) {
    for (int32_t r = 0; r < R; ++r) {
      st = dspark_seed_batch(*ready_seqs[static_cast<size_t>(r)],
                             ready_seqs[static_cast<size_t>(r)]->dspark_last_main_hidden.ptr,
                             ready_positions[static_cast<size_t>(r)], 1);
      if (st != LOOM_OK) return st;
    }
    return LOOM_OK;
  }

  for (int32_t r = 0; r < R; ++r) {
    uint8_t* dst = static_cast<uint8_t*>(stage_buf) + static_cast<size_t>(r) * mh_row_bytes;
    if (loom_cuda_memcpy_d2d(compute_stream_, dst,
                             ready_seqs[static_cast<size_t>(r)]->dspark_last_main_hidden.ptr,
                             mh_row_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const float eps = cfg_.rms_norm_eps;
  const auto* cos_tbl = static_cast<const float*>(rope_swa_cos_.ptr);
  const auto* sin_tbl = static_cast<const float*>(rope_swa_sin_.ptr);

  st = run_linear(mtp_layers_[0].main_proj, stage_buf, nullptr, nullptr, R, d_main_x_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_main_x_.ptr, mtp_layers_[0].main_norm.ptr,
                             R, D, eps, d_main_x_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const size_t pos_bytes = static_cast<size_t>(R) * sizeof(int32_t);
  if (!h_step_pos_pin_.ensure(pos_bytes)) return LOOM_ERR_OOM_HOST;
  std::memcpy(h_step_pos_pin_.as<int32_t>(), ready_positions.data(), pos_bytes);
  if (loom_cuda_memcpy_h2d(compute_stream_, d_positions_.ptr, h_step_pos_pin_.data(), pos_bytes) != 0 ||
      loom_dsv41_act_quant_mxfp8(compute_stream_, d_main_x_.ptr, R, D,
                                 d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const size_t row_bytes = loom_dsv41_mxfp8_kv_row_bytes(HD);
  for (uint32_t m = 0; m < active_mtp_layers_; ++m) {
    const auto& ml = mtp_layers_[m].base;
    st = run_linear(ml.wkv, d_main_x_.ptr, d_act_fp8_.ptr, d_act_ue8m0_.ptr, R, d_kv_cur_.ptr);
    if (st != LOOM_OK) return st;
    if (loom_cuda_rmsnorm_bf16(compute_stream_, d_kv_cur_.ptr, ml.kv_norm.ptr,
                               R, HD, eps, d_kv_cur_.ptr) != 0 ||
        loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_kv_cur_.ptr,
                                          static_cast<const int32_t*>(d_positions_.ptr),
                                          R, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
        loom_dsv41_quant_pack_mxfp8_kv(compute_stream_, d_kv_cur_.ptr, R, HD, d_kv_cur_mxfp8_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    for (int32_t r = 0; r < R; ++r) {
      const int32_t ring_slot = ready_positions[static_cast<size_t>(r)] % W;
      const uint8_t* src_row = static_cast<const uint8_t*>(d_kv_cur_mxfp8_.ptr) + static_cast<size_t>(r) * row_bytes;
      uint8_t* dst_row =
          static_cast<uint8_t*>(ready_seqs[static_cast<size_t>(r)]->mtp_window_kv[m].ptr) +
          static_cast<size_t>(ring_slot) * row_bytes;
      if (loom_cuda_memcpy_d2d(compute_stream_, dst_row, src_row, row_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::run_dspark_attn(Dsv41SequenceState& seq,
                                            uint32_t mtp_idx,
                                            const Dsv41LayerGpu& layer,
                                            const void* x_bf16,
                                            const void* main_x_bf16,
                                            int32_t block_size,
                                            int32_t main_pos,
                                            void* out_bf16,
                                            bool use_devpos,
                                            bool act_already_quantized) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t H = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t QR = static_cast<int32_t>(cfg_.q_lora_rank);
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const float eps = cfg_.rms_norm_eps;
  const auto* cos_tbl = static_cast<const float*>(rope_swa_cos_.ptr);
  const auto* sin_tbl = static_cast<const float*>(rope_swa_sin_.ptr);

  /* 1. Project draft block x[block_size, 5120] FIRST so fused hc_pre_rmsnorm MXFP8 act_quant is reused directly! */
  const auto* draft_pos_dev = static_cast<const int32_t*>(d_positions_.ptr);
  if (!act_already_quantized &&
      loom_dsv41_act_quant_mxfp8(compute_stream_, x_bf16, block_size, D,
                                 d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  LoomStatus st = run_linear(layer.wq_a, x_bf16, d_act_fp8_.ptr, d_act_ue8m0_.ptr, block_size, d_qr_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_qr_.ptr, layer.q_norm.ptr, block_size, QR, eps, d_qr_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  st = run_linear(layer.wkv, x_bf16, d_act_fp8_.ptr, d_act_ue8m0_.ptr, block_size, d_dspark_kv_new_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_dspark_kv_new_.ptr, layer.kv_norm.ptr,
                             block_size, HD, eps, d_dspark_kv_new_.ptr) != 0 ||
      loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_dspark_kv_new_.ptr, draft_pos_dev,
                                        block_size, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
      loom_dsv41_quant_pack_mxfp8_kv(compute_stream_, d_dspark_kv_new_.ptr, block_size, HD,
                                     d_dspark_kv_new_mxfp8_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 2. Append main_x[1, 5120] at main_pos into seq.mtp_window_kv[mtp_idx] ring! */
  const int32_t* main_pos_dev = static_cast<const int32_t*>(d_start_pos_.ptr);
  if (!use_devpos) {
    if (!h_step_scalar_pin_.ensure(16)) return LOOM_ERR_OOM_HOST;
    h_step_scalar_pin_.as<int32_t>()[0] = main_pos;
    if (loom_cuda_memcpy_h2d(compute_stream_, d_start_pos_.ptr, h_step_scalar_pin_.data(), sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  const int32_t win_row_b = static_cast<int32_t>(loom_dsv41_mxfp8_kv_row_bytes(HD));
  st = run_linear(layer.wkv, main_x_bf16, nullptr, nullptr, 1, d_kv_cur_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_cuda_rmsnorm_bf16(compute_stream_, d_kv_cur_.ptr, layer.kv_norm.ptr, 1, HD, eps, d_kv_cur_.ptr) != 0 ||
      loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_kv_cur_.ptr, main_pos_dev,
                                        1, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
      loom_dsv41_quant_pack_mxfp8_kv(compute_stream_, d_kv_cur_.ptr, 1, HD, d_kv_cur_mxfp8_.ptr) != 0 ||
      loom_dsv41_write_ring_kv_bytes_devpos(compute_stream_, d_kv_cur_mxfp8_.ptr, main_pos_dev, 1, W, win_row_b,
                                            seq.mtp_window_kv[mtp_idx].ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  st = run_linear(layer.wq_b, d_qr_.ptr, nullptr, nullptr, block_size, d_q_.ptr);
  if (st != LOOM_OK) return st;
  if (loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_q_.ptr, draft_pos_dev,
                                        block_size, H, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 3. GPU-side bidirectional-block + window index table (hoisted once per draft block when use_devpos=true). */
  const int32_t total_k = W + block_size;
  if (!use_devpos) {
    if (loom_dsv41_build_win_idxs_devpos(compute_stream_, main_pos_dev, block_size, W, /*mode=*/1,
                                         static_cast<int32_t*>(d_win_idxs_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  if (loom_dsv41_sparse_attn_packed(compute_stream_, d_q_.ptr,
                                    seq.mtp_window_kv[mtp_idx].ptr, W,
                                    d_dspark_kv_new_mxfp8_.ptr, nullptr,
                                  static_cast<const float*>(layer.attn_sink.ptr),
                                  static_cast<const int32_t*>(d_win_idxs_.ptr), total_k,
                                  nullptr, 0, block_size, H, HD, sm_scale, d_attn_o_.ptr) != 0 ||
      loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_attn_o_.ptr, draft_pos_dev,
                                        block_size, H, HD, RD, cos_tbl, sin_tbl, /*inverse=*/1) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 4. Grouped native FP8 wo_a + wo_b */
  const int32_t total_o_k = H * HD;
  const int32_t group_k = total_o_k / static_cast<int32_t>(cfg_.o_groups);
  if (layer.wo_a.is_fp8) {
    if (loom_dsv41_act_quant_mxfp8(compute_stream_, d_attn_o_.ptr, block_size, total_o_k,
                                   d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0 ||
        loom_dsv41_wo_a_grouped_mxfp8_bf16(compute_stream_, d_act_fp8_.ptr, d_act_ue8m0_.ptr,
                                           layer.wo_a.weight.ptr, layer.wo_a.scale.ptr,
                                           block_size, static_cast<int32_t>(cfg_.o_groups),
                                           static_cast<int32_t>(cfg_.o_lora_rank), group_k,
                                           d_wo_a_out_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_dsv41_act_quant_inplace_bf16(compute_stream_, d_attn_o_.ptr,
                                          block_size * static_cast<int32_t>(cfg_.o_groups), group_k, 0) != 0 ||
        loom_cuda_gemm_strided_batched_bf16(
            compute_stream_, d_attn_o_.ptr, total_o_k, group_k,
            layer.wo_a.weight.ptr, group_k, static_cast<int64_t>(cfg_.o_lora_rank) * group_k, true,
            block_size, static_cast<int32_t>(cfg_.o_lora_rank), group_k,
            static_cast<int32_t>(cfg_.o_groups), d_wo_a_out_.ptr,
            static_cast<int32_t>(cfg_.o_groups * cfg_.o_lora_rank),
            static_cast<int32_t>(cfg_.o_lora_rank)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return run_linear(layer.wo_b, d_wo_a_out_.ptr, nullptr, nullptr, block_size, out_bf16);
}

LoomStatus Dsv41FlashModel::dspark_draft_block(Dsv41SequenceState& seq,
                                               int32_t last_tok,
                                               int32_t main_pos,
                                               std::vector<int32_t>& out_draft_ids,
                                               std::vector<float>* out_conf_probs) {
  const int32_t B = static_cast<int32_t>(cfg_.dspark_block_size);
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const float eps = cfg_.rms_norm_eps;
  if (main_pos + 1 + B > max_seq_len_) return LOOM_ERR_INVALID_ARG;

  LoomStatus st = ensure_rope_tables(main_pos + 1 + B);
  if (st != LOOM_OK) return st;
  st = ensure_workspace(B, ws_max_comp_len_);
  if (st != LOOM_OK) return st;
  /* Keep prior step's async L2->L1 H2D promote overlapping DSpark & early layers (synchronized lazily
   * per layer via GPU-only ensure_promote_ready_for_layer() inside run_moe() -> 0 ms host stall!). */

  /* 1. Upload draft input embeddings, main_pos, draft_pos, pre_mix, and last_tok from pinned host buffers! */
  int32_t draft_in[16];
  for (int32_t i = 0; i < B; ++i) draft_in[i] = cfg_.dspark_noise_token_id;
  draft_in[0] = last_tok;
  st = lookup_embed_to_hc(draft_in, B, d_h_hc_.ptr);
  if (st != LOOM_OK) return st;

  const size_t pos_bytes = static_cast<size_t>(B) * sizeof(int32_t);
  const size_t pre_bytes = static_cast<size_t>(B) * HC * sizeof(float);
  if (!h_step_scalar_pin_.ensure(16) || !h_step_pos_pin_.ensure(pos_bytes) ||
      !h_step_pre_pin_.ensure(pre_bytes) || !h_draft_out_pin_.ensure(64)) {
    return LOOM_ERR_OOM_HOST;
  }
  int32_t* scalars = h_step_scalar_pin_.as<int32_t>();
  scalars[0] = main_pos;
  scalars[1] = last_tok;
  int32_t* draft_pos = h_step_pos_pin_.as<int32_t>();
  float* h_pre = h_step_pre_pin_.as<float>();
  std::memset(h_pre, 0, pre_bytes);
  for (int32_t i = 0; i < B; ++i) {
    draft_pos[i] = main_pos + 1 + i;
    h_pre[static_cast<size_t>(i) * HC] = 1.0f;
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, d_start_pos_.ptr, scalars + 0, sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_markov_tok_.ptr, scalars + 1, sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_positions_.ptr, draft_pos, pos_bytes) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_hc_pre_.ptr, h_pre, pre_bytes) != 0 ||
      loom_dsv41_build_win_idxs_devpos(compute_stream_, static_cast<const int32_t*>(d_start_pos_.ptr),
                                       B, static_cast<int32_t>(cfg_.sliding_window), /*mode=*/1,
                                       static_cast<int32_t*>(d_win_idxs_.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }

  bool use_mtp_graph = cuda_graphs_enabled_ && (B <= 8) && can_use_router_pkt(B) && (cpu_pool_ != nullptr);
  const bool mtp_mapped_sig = use_mtp_graph && use_mapped_router_signal_ && !profile_enabled_;
  if (use_mtp_graph) {
    if (!h_router_pkt_pin_.ensure(router_pkt_bytes(B))) return LOOM_ERR_OOM_HOST;
    if (seq.mtp_layer_graphs.size() != active_mtp_layers_) {
      seq.mtp_layer_graphs.resize(active_mtp_layers_);
    }
  }
  struct DualBusDraftGuard {
    Dsv41FlashModel* self;
    ~DualBusDraftGuard() { self->drain_pending_dualbus_dma(); }
  } dualbus_draft_guard{this};

  /* 2. Run 3 DSparkBlock layers (Zero-Recapture per-layer CUDA Graph + 1-packet pinned D2H)! */
  for (uint32_t m = 0; m < active_mtp_layers_; ++m) {
    const auto& layer = mtp_layers_[m].base;
    auto emit_mtp_pre_moe = [&](bool use_aux_dag) -> LoomStatus {
      const bool aux_dag = use_aux_dag && (aux_stream_ != nullptr) &&
                           (ev_graph_fork_[0] != nullptr) && (ev_graph_fork_[1] != nullptr) &&
                           (ev_graph_join_[0] != nullptr) && (ev_graph_join_[1] != nullptr);
      bool attn_aux_forked = false;
      struct AuxGuard {
        void* aux;
        void* main;
        void* ev;
        bool& active;
        ~AuxGuard() {
          if (active) {
            (void)loom_cuda_event_record(ev, aux);
            (void)loom_cuda_stream_wait_event(main, ev);
            active = false;
          }
        }
      } attn_jg{aux_stream_, compute_stream_, ev_graph_join_[0], attn_aux_forked};
      if (aux_dag) {
        if (loom_cuda_event_record(ev_graph_fork_[0], compute_stream_) != 0 ||
            loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[0]) != 0) {
          return LOOM_ERR_CUDA;
        }
        attn_aux_forked = true;
        if (loom_dsv41_hc_mixes(aux_stream_, d_h_hc_.ptr,
                                static_cast<const float*>(layer.hc_attn_fn.ptr),
                                static_cast<const float*>(layer.hc_attn_scale.ptr),
                                static_cast<const float*>(layer.hc_attn_base.ptr),
                                B, HC, D, eps, static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                                static_cast<float*>(d_hc_mixes_.ptr),
                                static_cast<float*>(d_hc_pre_next_.ptr),
                                static_cast<float*>(d_hc_post_.ptr),
                                static_cast<float*>(d_hc_comb_.ptr)) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      if (m == 0) {
        LoomStatus lst = run_linear(mtp_layers_[0].main_proj, seq.dspark_last_main_hidden.ptr,
                                    nullptr, nullptr, 1, d_main_x_.ptr);
        if (lst != LOOM_OK) return lst;
        if (loom_cuda_rmsnorm_bf16(compute_stream_, d_main_x_.ptr, mtp_layers_[0].main_norm.ptr,
                                   1, D, eps, d_main_x_.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      if (!aux_dag &&
          loom_dsv41_hc_mixes(compute_stream_, d_h_hc_.ptr,
                              static_cast<const float*>(layer.hc_attn_fn.ptr),
                              static_cast<const float*>(layer.hc_attn_scale.ptr),
                              static_cast<const float*>(layer.hc_attn_base.ptr),
                              B, HC, D, eps, static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                              static_cast<float*>(d_hc_mixes_.ptr),
                              static_cast<float*>(d_hc_pre_next_.ptr),
                              static_cast<float*>(d_hc_post_.ptr),
                              static_cast<float*>(d_hc_comb_.ptr)) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                         layer.attn_norm.ptr, B, HC, D, eps, nullptr, d_sub_norm_.ptr,
                                         d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      LoomStatus ast = run_dspark_attn(seq, m, layer, d_sub_norm_.ptr, d_main_x_.ptr,
                                       B, main_pos, d_sub_out_.ptr, /*use_devpos=*/true,
                                       /*act_already_quantized=*/true);
      if (ast != LOOM_OK) return ast;
      if (attn_aux_forked) {
        if (loom_cuda_event_record(ev_graph_join_[0], aux_stream_) != 0 ||
            loom_cuda_stream_wait_event(compute_stream_, ev_graph_join_[0]) != 0) {
          return LOOM_ERR_CUDA;
        }
        attn_aux_forked = false;
      }
      const int32_t E = static_cast<int32_t>(layer.num_routed_experts);
      const int32_t K = static_cast<int32_t>(layer.num_experts_per_tok);
      uint8_t* dpkt = static_cast<uint8_t*>(d_router_pkt_.ptr);
      if (loom_dsv41_hc_post_bf16(compute_stream_, d_sub_out_.ptr, d_h_hc_.ptr,
                                  static_cast<const float*>(d_hc_post_.ptr),
                                  static_cast<const float*>(d_hc_comb_.ptr),
                                  B, HC, D, d_h_hc_tmp_.ptr) != 0 ||
          loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_tmp_.ptr,
                                         static_cast<const float*>(d_hc_pre_next_.ptr), layer.ffn_norm.ptr,
                                         B, HC, D, eps, nullptr, d_sub_norm_.ptr,
                                         use_mtp_graph ? (dpkt + kRouterPktFp8Off) : nullptr,
                                         use_mtp_graph ? (dpkt + kRouterPktScOff) : nullptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      auto run_mtp_ffn_hc_mixes = [&](void* strm) -> LoomStatus {
        return (loom_dsv41_hc_mixes(strm, d_h_hc_tmp_.ptr,
                                    static_cast<const float*>(layer.hc_ffn_fn.ptr),
                                    static_cast<const float*>(layer.hc_ffn_scale.ptr),
                                    static_cast<const float*>(layer.hc_ffn_base.ptr),
                                    B, HC, D, eps, static_cast<int32_t>(cfg_.hc_sinkhorn_iters), cfg_.hc_eps,
                                    static_cast<float*>(d_hc_mixes_.ptr),
                                    static_cast<float*>(d_hc_pre_.ptr),
                                    static_cast<float*>(d_hc_post_.ptr),
                                    static_cast<float*>(d_hc_comb_.ptr)) == 0)
                   ? LOOM_OK
                   : LOOM_ERR_CUDA;
      };
      if (use_mtp_graph) {
        if (loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, layer.gate_weight.ptr,
                                       B, E, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) != 0 ||
            loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_,
                                              static_cast<const float*>(d_gate_logits_.ptr),
                                              static_cast<const float*>(layer.gate_bias.ptr),
                                              B, E, K, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                              reinterpret_cast<int32_t*>(dpkt + kRouterPktIdsOff),
                                              reinterpret_cast<float*>(dpkt + kRouterPktWtsOff)) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (mtp_mapped_sig && d_router_pkt_mapped_.ptr && d_router_flag_mapped_.ptr) {
          if (loom_dsv41_publish_pkt_and_signal(compute_stream_, dpkt, d_router_pkt_mapped_.ptr,
                                                router_pkt_bytes(B),
                                                static_cast<uint32_t*>(d_router_flag_mapped_.ptr)) != 0) {
            return LOOM_ERR_CUDA;
          }
          const void* act_fp8 = dpkt + kRouterPktFp8Off;
          const void* act_sc = dpkt + kRouterPktScOff;
          if (aux_dag) {
            if (loom_cuda_event_record(ev_graph_fork_[1], compute_stream_) != 0 ||
                loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[1]) != 0) {
              return LOOM_ERR_CUDA;
            }
            bool ffn_aux_forked = true;
            AuxGuard ffn_jg{aux_stream_, compute_stream_, ev_graph_join_[1], ffn_aux_forked};
            LoomStatus sst = run_mtp_ffn_hc_mixes(aux_stream_);
            if (sst != LOOM_OK) return sst;
            sst = run_linear(layer.shared_w1, d_sub_norm_.ptr, act_fp8, act_sc, B, d_shared_g_.ptr);
            if (sst != LOOM_OK) return sst;
            sst = run_linear(layer.shared_w3, d_sub_norm_.ptr, act_fp8, act_sc, B, d_shared_u_.ptr, 0.0f, aux_stream_);
            if (sst != LOOM_OK) return sst;
            if (loom_cuda_event_record(ev_graph_join_[1], aux_stream_) != 0 ||
                loom_cuda_stream_wait_event(compute_stream_, ev_graph_join_[1]) != 0) {
              return LOOM_ERR_CUDA;
            }
            ffn_aux_forked = false;
          } else {
            LoomStatus sst = run_mtp_ffn_hc_mixes(compute_stream_);
            if (sst != LOOM_OK) return sst;
            sst = run_linear(layer.shared_w1, d_sub_norm_.ptr, act_fp8, act_sc, B, d_shared_g_.ptr);
            if (sst != LOOM_OK) return sst;
            sst = run_linear(layer.shared_w3, d_sub_norm_.ptr, act_fp8, act_sc, B, d_shared_u_.ptr);
            if (sst != LOOM_OK) return sst;
          }
          if (loom_dsv41_clamped_swiglu_bf16(compute_stream_, d_shared_g_.ptr, d_shared_u_.ptr,
                                             static_cast<int64_t>(B) * static_cast<int32_t>(cfg_.moe_intermediate_size),
                                             cfg_.swiglu_limit, d_shared_mid_.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
          LoomStatus sst = run_linear(layer.shared_w2, d_shared_mid_.ptr, nullptr, nullptr, B, d_shared_out_.ptr);
          if (sst != LOOM_OK) return sst;
        } else {
          if (loom_cuda_memcpy_d2h(compute_stream_, h_router_pkt_pin_.data(), dpkt, router_pkt_bytes(B)) != 0) {
            return LOOM_ERR_CUDA;
          }
          LoomStatus mst = run_mtp_ffn_hc_mixes(compute_stream_);
          if (mst != LOOM_OK) return mst;
        }
      } else {
        LoomStatus mst = run_mtp_ffn_hc_mixes(compute_stream_);
        if (mst != LOOM_OK) return mst;
      }
      return LOOM_OK;
    };

    bool router_done = false;
    bool router_mapped = false;
    bool shared_done = false;
    if (use_mtp_graph) {
      const void* mtp_pkt_key = active_router_pkt_host(mtp_mapped_sig);
      Dsv41GraphEntry& ge = seq.mtp_layer_graphs[m];
      if (!ge.valid_for(d_h_hc_.ptr, d_router_pkt_.ptr, mtp_pkt_key,
                        seq.dspark_last_main_hidden.ptr, seq.mtp_window_kv[m].ptr, B)) {
        ge.reset();
        if (loom_cuda_graph_begin_capture(compute_stream_) == 0) {
          LoomStatus cap_st = emit_mtp_pre_moe(/*use_aux_dag=*/true);
          void* captured_exec = nullptr;
          const int32_t end_rc = loom_cuda_graph_end_capture(compute_stream_, &captured_exec);
          if (cap_st == LOOM_OK && end_rc == 0 && captured_exec != nullptr) {
            ge.graph.exec = captured_exec;
            ge.h_hc_ptr = d_h_hc_.ptr;
            ge.router_pkt_ptr = d_router_pkt_.ptr;
            ge.h_router_pkt_ptr = mtp_pkt_key;
            ge.idx_scores_ptr = seq.dspark_last_main_hidden.ptr;
            ge.aux_ptr = seq.mtp_window_kv[m].ptr;
            ge.scores_stride = B;
          } else {
            if (captured_exec) loom_cuda_graph_destroy(captured_exec);
            cuda_graphs_enabled_ = false;
            use_mtp_graph = false;
          }
        } else {
          cuda_graphs_enabled_ = false;
          use_mtp_graph = false;
        }
      }
      if (use_mtp_graph && ge.graph.exec != nullptr) {
        if (loom_cuda_graph_launch(ge.graph.exec, compute_stream_) != 0) return LOOM_ERR_CUDA;
        router_done = true;
        if (mtp_mapped_sig) {
          ++router_signal_seq_;
          router_mapped = true;
          shared_done = true;
        }
      }
    }
    if (!router_done) {
      st = emit_mtp_pre_moe(/*use_aux_dag=*/false);
      if (st != LOOM_OK) return st;
    }

    st = run_moe(layer, d_sub_norm_.ptr, B, d_sub_out_.ptr, router_done,
                 d_h_hc_tmp_.ptr, static_cast<const float*>(d_hc_post_.ptr),
                 static_cast<const float*>(d_hc_comb_.ptr), d_h_hc_.ptr,
                 router_mapped, shared_done);
    if (st != LOOM_OK) return st;
  }

  /* 3. DSpark Head + 5-step Markov Head + GPU Confidence Head + zero-copy mapped signal! */
  const auto& last_mtp = mtp_layers_[active_mtp_layers_ - 1];
  const int32_t MR = static_cast<int32_t>(cfg_.dspark_markov_rank);
  const bool has_gpu_conf = (last_mtp.confidence_proj_f32.ptr != nullptr);
  const bool tail_mapped_sig = use_mtp_graph && mtp_mapped_sig && d_router_pkt_mapped_.ptr && d_router_flag_mapped_.ptr;
  auto emit_mtp_tail = [&]() -> LoomStatus {
    if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                       last_mtp.final_norm.ptr, B, HC, D, eps, nullptr, d_sub_norm_.ptr,
                                       nullptr, nullptr) != 0 ||
        loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, lm_head_bf16_.ptr,
                                   B, V, D, 1.0f, 0.0f, static_cast<float*>(d_logits_f32_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    int32_t* d_ids = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(d_draft_out_.ptr) + 0);
    float* d_probs = reinterpret_cast<float*>(static_cast<uint8_t*>(d_draft_out_.ptr) + 32);
    for (int32_t i = 0; i < B; ++i) {
      float* row_logits = static_cast<float*>(d_logits_f32_.ptr) + static_cast<size_t>(i) * V;
      int32_t* dst_tok = d_ids + i;
      const int32_t* prev_tok = (i == 0) ? static_cast<const int32_t*>(d_markov_tok_.ptr) : (d_ids + i - 1);
      void* dst_emb = static_cast<uint8_t*>(d_markov_emb_.ptr) + static_cast<size_t>(i) * MR * 2;
      if (loom_dsv41_dspark_markov_step(compute_stream_, row_logits,
                                        last_mtp.markov_embed_dev_ptr(), last_mtp.markov_head.ptr,
                                        prev_tok, V, MR, dst_emb, dst_tok) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (has_gpu_conf) {
      if (loom_dsv41_dspark_confidence_probs(compute_stream_, d_sub_norm_.ptr, d_markov_emb_.ptr,
                                             static_cast<const float*>(last_mtp.confidence_proj_f32.ptr),
                                             B, D, MR, d_probs) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (tail_mapped_sig) {
      if (loom_dsv41_publish_pkt_and_signal(compute_stream_, d_draft_out_.ptr, d_router_pkt_mapped_.ptr,
                                            64u, static_cast<uint32_t*>(d_router_flag_mapped_.ptr)) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else if (loom_cuda_memcpy_d2h(compute_stream_, h_draft_out_pin_.data(), d_draft_out_.ptr, 64) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };

  bool tail_ran = false;
  bool tail_used_mapped = false;
  if (use_mtp_graph && B <= 8) {
    const void* tail_host_key = tail_mapped_sig ? d_router_pkt_mapped_.host_ptr : h_draft_out_pin_.data();
    Dsv41GraphEntry& tg = seq.mtp_tail_graph;
    if (!tg.valid_for(d_h_hc_.ptr, d_draft_out_.ptr, tail_host_key,
                      d_logits_f32_.ptr, d_markov_emb_.ptr, B)) {
      tg.reset();
      if (loom_cuda_graph_begin_capture(compute_stream_) == 0) {
        LoomStatus cap_st = emit_mtp_tail();
        void* captured_exec = nullptr;
        const int32_t end_rc = loom_cuda_graph_end_capture(compute_stream_, &captured_exec);
        if (cap_st == LOOM_OK && end_rc == 0 && captured_exec != nullptr) {
          tg.graph.exec = captured_exec;
          tg.h_hc_ptr = d_h_hc_.ptr;
          tg.router_pkt_ptr = d_draft_out_.ptr;
          tg.h_router_pkt_ptr = tail_host_key;
          tg.idx_scores_ptr = d_logits_f32_.ptr;
          tg.aux_ptr = d_markov_emb_.ptr;
          tg.scores_stride = B;
        } else {
          if (captured_exec) loom_cuda_graph_destroy(captured_exec);
          cuda_graphs_enabled_ = false;
        }
      } else {
        cuda_graphs_enabled_ = false;
      }
    }
    if (tg.graph.exec != nullptr) {
      if (loom_cuda_graph_launch(tg.graph.exec, compute_stream_) != 0) return LOOM_ERR_CUDA;
      tail_ran = true;
      if (tail_mapped_sig) {
        ++router_signal_seq_;
        tail_used_mapped = true;
      }
    }
  }
  if (!tail_ran) {
    st = emit_mtp_tail();
    if (st != LOOM_OK) return st;
    if (tail_mapped_sig) {
      ++router_signal_seq_;
      tail_used_mapped = true;
    }
  }

  const uint8_t* draft_host_ptr = h_draft_out_pin_.data();
  if (tail_used_mapped) {
    if (loom_dev_wait_mapped_signal(compute_stream_,
                                    static_cast<const uint32_t*>(d_router_flag_mapped_.host_ptr),
                                    router_signal_seq_, /*timeout_ms=*/2000u) != 0) {
      return LOOM_ERR_CUDA;
    }
    draft_host_ptr = static_cast<const uint8_t*>(d_router_pkt_mapped_.host_ptr);
  } else {
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
  }
  const int32_t* h_ids = reinterpret_cast<const int32_t*>(draft_host_ptr + 0);
  const float* h_probs = reinterpret_cast<const float*>(draft_host_ptr + 32);
  out_draft_ids.assign(h_ids, h_ids + B);
  if (out_conf_probs != nullptr && has_gpu_conf) {
    out_conf_probs->assign(h_probs, h_probs + B);
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::decode_verify_dspark(Dsv41SequenceState& seq,
                                                 int32_t last_tok,
                                                 uint32_t draft_k,
                                                 const LoomSamplingParams& sampling,
                                                 uint32_t* out_accepted_count,
                                                 int32_t* out_accepted_tokens,
                                                 LoomTokenLogprob* out_logprobs) {
  const int32_t start_pos = seq.seq_len;
  if (start_pos < 0 || static_cast<int64_t>(start_pos) + 1 > static_cast<int64_t>(max_seq_len_)) {
    return LOOM_ERR_INVALID_ARG;
  }
  const uint32_t K = clamp_draft_k_to_context(
      draft_k, cfg_.dspark_block_size,
      static_cast<uint32_t>(start_pos), static_cast<uint32_t>(max_seq_len_));
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const size_t mh_row_bytes =
      std::max<size_t>(cfg_.dspark_target_layer_ids.size(), 1) * cfg_.hidden_size * 2;

  /* 1. Start cache/pager step BEFORE DSpark drafting so hot MTP experts ALSO promote to L1 VRAM!
   *    Prior step's async L2->L1 promotion stays in flight on copy_stream_ (0 ms host stall!) and
   *    synchronizes lazily via GPU-only stream_wait_event right before the first promoted layer runs. */
  const double prom_ms = 0.0;
  expert_cache_.set_decay_skip_layer_begin(UINT32_MAX);
  expert_cache_.begin_step(/*prepare_lookahead_victims=*/true, /*max_cold_victims=*/256u);
  shuttle_.begin_expert_step(UINT32_MAX);

  /* Pre-warm anchor token (verify_ids[0] == last_tok) into bounded O_DIRECT Engram hot-row cache
   * behind DSpark's 3-layer draft window (zero OS page cache, overlaps ~3-5 ms for free!). */
  if (engram_rt_.active() && engram_rt_.row_cache_active()) {
    engram_rt_.prefetch_async(&last_tok, 1, start_pos, seq.token_history);
  }

  /* Draft 5 tokens with DSpark (commits main_pos = start_pos - 1 into mtp_window_kv!). */
  prof_ = StepProf{};
  fprof_ = FastProf{};
  const uint64_t t_dr_ns = pal::monotonic_ns();
  std::vector<int32_t> draft_ids;
  std::vector<float> conf_probs;
  const bool need_conf = tier_spec_enabled_ || (dspark_conf_thresh_ > 0.0f) || profile_enabled_;
  LoomStatus st = dspark_draft_block(seq, last_tok, seq.dspark_main_pos, draft_ids,
                                     need_conf ? &conf_probs : nullptr);
  if (st != LOOM_OK) return st;
  const double draft_ms = static_cast<double>(pal::monotonic_ns() - t_dr_ns) / 1e6;
  const uint32_t dr_l1 = profile_enabled_ ? prof_.l1_e : fprof_.u1_e;
  const uint32_t dr_l2 = profile_enabled_ ? prof_.l2_e : (fprof_.u2_cpu + fprof_.u2_gpu + fprof_.u2_la);
  const uint32_t dr_l3 = profile_enabled_ ? prof_.l3_e : fprof_.u3_e;

  /* 2. Tier-Aware Renewal-Reward Speculative Prefix Planning (100% 0-ULP SPEC-EXACT!):
   *    Solves Speculative I/O Amplification by selecting k* = argmax_k [ G(k) - lambda * C_tier(k) ]
   *    using ShuttlePager hardware-calibrated tier bandwidths & exact accepted/rejected L3 miss rates! */
  uint32_t k_eff = K;
  speculative::TierSpecDecision spec_dec{};
  if (tier_spec_enabled_ && conf_probs.size() >= K) {
    spec_dec = tier_spec_.select_optimal_k(K, conf_probs.data(), conf_probs.size());
    k_eff = spec_dec.k_opt;
  } else if (dspark_conf_thresh_ > 0.0f && conf_probs.size() >= K) {
    k_eff = 0u;
    for (uint32_t i = 0; i < K; ++i) {
      if (conf_probs[i] >= dspark_conf_thresh_) {
        k_eff = i + 1u;
      } else {
        break;
      }
    }
  }

  /* Build verify sequence [last_tok, draft[0], ..., draft[k_eff-1]] (length T = k_eff + 1).
   * Clamp k_eff to remaining context and pre-reserve RoPE/KV capacity BEFORE running target verify! */
  k_eff = clamp_draft_k_to_context(
      k_eff, cfg_.dspark_block_size,
      static_cast<uint32_t>(start_pos), static_cast<uint32_t>(max_seq_len_));
  const int32_t T = static_cast<int32_t>(k_eff) + 1;
  if (T <= 0 || T > 16 ||
      static_cast<int64_t>(start_pos) + static_cast<int64_t>(T) > static_cast<int64_t>(max_seq_len_)) {
    return LOOM_ERR_INVALID_ARG;
  }
  int32_t verify_ids[16];
  verify_ids[0] = last_tok;
  for (uint32_t i = 0; i < k_eff; ++i) verify_ids[static_cast<size_t>(i + 1)] = draft_ids[i];
  /* Fire async split weight/scale NVMe Engram prefetch for verify_ids[0..T-1] IMMEDIATELY
   * right after k_eff is decided — overlaps with RoPE/KV/workspace/embed prep + Layer 0! */
  bool engram_prefetched = false;
  if (engram_rt_.active()) {
    engram_rt_.prefetch_async(verify_ids, T, start_pos, seq.token_history);
    engram_prefetched = true;
  }
  if ((st = ensure_rope_tables(start_pos + T)) != LOOM_OK) return st;
  if ((st = ensure_seq_kv(seq, start_pos + T)) != LOOM_OK) return st;
  reserve_token_history(seq.token_history, static_cast<size_t>(T));

  /* 3. Non-destructive batched target verify on 40-layer backbone (sharing same cache step!). */
  decode_step_routed_.clear();
  memory::ScopedSuppressFlag hs_ver_guard(decode_step_track_hotset_, hotset_.enabled());
  const uint64_t t_ver_ns = pal::monotonic_ns();
  st = run_backbone_forward(seq, verify_ids, T, start_pos,
                            /*capture_dspark_hidden=*/true, /*non_destructive_verify=*/true,
                            /*compute_logits=*/true, /*full_logits=*/true,
                            /*begin_cache_step=*/false,
                            /*engram_already_prefetched=*/engram_prefetched);
  decode_step_track_hotset_ = false;
  if (st != LOOM_OK) return st;

  /* Stage accepted tokens locally — NEVER publish *out_accepted_count, seq.seq_len, or seq.token_history
   * until commit_verify_state, dspark_seed_batch, and dspark_last_main_hidden copy ALL succeed! */
  uint32_t accepted = 1u;
  int32_t local_acc_tokens[16] = {};
  double verify_ms = 0.0;
  const bool has_penalties = sampling::has_logit_penalties(sampling);
  const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sampling);
  if (sampling.temperature <= 0.0f && !has_penalties && !need_lp) {
    /* Exact 0-ULP greedy speculative verification: 1 GPU argmax + tiny D2H! */
    if (!h_target_toks_pin_.ensure(static_cast<size_t>(T) * sizeof(int32_t))) return LOOM_ERR_OOM_HOST;
    int32_t* target_toks = h_target_toks_pin_.as<int32_t>();
    if (loom_cuda_argmax_f32(compute_stream_, static_cast<const float*>(d_logits_f32_.ptr),
                             T, V, static_cast<int32_t*>(d_argmax_i32_.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, target_toks, d_argmax_i32_.ptr,
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    verify_ms = static_cast<double>(pal::monotonic_ns() - t_ver_ns) / 1e6;

    uint32_t matched = 0u;
    for (uint32_t i = 0; i < k_eff; ++i) {
      local_acc_tokens[i] = target_toks[i];
      if (target_toks[i] == draft_ids[i]) {
        ++matched;
      } else {
        break;
      }
    }
    if (matched == k_eff) {
      local_acc_tokens[k_eff] = target_toks[k_eff];
    }
    accepted = matched + 1u;
  } else {
    /* Exact 1-draw inverse-CDF coupled speculative verification via shared runtime/sampling/sampler!
     * Uses batched GPU loom_dev_topk_f32 when !has_penalties && !need_lp && T > 0 && 1 <= tk <= 64, and full
     * CPU logits + incremental history penalty application otherwise -> 100% k>0 == k=0 bit-identical! */
    const int32_t tk = (sampling.top_k > 0 && sampling.top_k < V) ? sampling.top_k : V;
    const bool use_gpu_topk = (sampling.temperature > 0.0f && !has_penalties && !need_lp && tk <= 64 && T <= 16 &&
                               d_sample_topk_ids_.ptr && d_sample_topk_vals_.ptr &&
                               h_sample_topk_ids_pin_.ensure(static_cast<size_t>(T) * tk * sizeof(int32_t)) &&
                               h_sample_topk_vals_pin_.ensure(static_cast<size_t>(T) * tk * sizeof(float)));
    const int32_t* all_ids = nullptr;
    const float* all_vals = nullptr;
    if (use_gpu_topk) {
      if (loom_dev_topk_f32(compute_stream_, static_cast<const float*>(d_logits_f32_.ptr),
                            T, V, tk, static_cast<int32_t*>(d_sample_topk_ids_.ptr),
                            static_cast<float*>(d_sample_topk_vals_.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, h_sample_topk_ids_pin_.data(), d_sample_topk_ids_.ptr,
                               static_cast<size_t>(T) * tk * sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, h_sample_topk_vals_pin_.data(), d_sample_topk_vals_.ptr,
                               static_cast<size_t>(T) * tk * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(compute_stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
      all_ids = h_sample_topk_ids_pin_.as<int32_t>();
      all_vals = h_sample_topk_vals_pin_.as<float>();
    } else {
      h_logits_f32_.resize(static_cast<size_t>(T) * static_cast<size_t>(V));
      if (loom_cuda_memcpy_d2h(compute_stream_, h_logits_f32_.data(), d_logits_f32_.ptr,
                               static_cast<size_t>(T) * static_cast<size_t>(V) * sizeof(float)) != 0 ||
          loom_cuda_stream_sync(compute_stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    accepted = sampling::verify_spec_rows(
        use_gpu_topk ? nullptr : h_logits_f32_.data(),
        all_ids, all_vals, use_gpu_topk ? tk : 0, V,
        sampling, seq.rng_seed, start_pos, static_cast<int32_t>(k_eff),
        verify_ids, seq.token_history.data(), seq.token_history.size(),
        local_acc_tokens, sampler_ws_, need_lp ? out_logprobs : nullptr);
    verify_ms = static_cast<double>(pal::monotonic_ns() - t_ver_ns) / 1e6;
  }

  /* 4b. Speculative Cache Isolation (Mechanism B):
   *     Optional L1 touch deferral (spec_l1_isolation_) + Priority-2B L2 rejected-draft demotion
   *     (spec_l2_isolation_, strictly AFTER redundant L1 shadows and BEFORE warm accepted L2!). */
  size_t demoted_l2_cnt = 0;
  const int32_t acc_i32 = static_cast<int32_t>(accepted);
  if (spec_l1_isolation_) {
    for (const auto& t : spec_l1_touches_) {
      if (t.tok < acc_i32) {
        expert_cache_.commit_touch(t.layer_id, t.expert_id, t.weight);
      }
    }
  }
  if (spec_l2_isolation_) {
    spec_rejected_l2_scratch_.clear();
    for (const auto& l : spec_l3_loads_) {
      if (l.min_tok >= acc_i32) {
        spec_rejected_l2_scratch_.emplace_back(l.layer_id, l.expert_id);
      }
    }
    demoted_l2_cnt = spec_rejected_l2_scratch_.size();
    if (demoted_l2_cnt > 0) {
      shuttle_.demote_rejected_l2_experts(spec_rejected_l2_scratch_);
    }
  }

  /* 4c. Update TierAwareSpecController with exact ground-truth accepted vs rejected tier counts! */
  speculative::TierSpecObservation obs{};
  obs.k_verified = k_eff;
  obs.accepted = accepted;
  obs.pred_cal_matched = spec_dec.pred_cal_matched;
  obs.pred_cost_ms = spec_dec.pred_cost_ms;
  obs.draft_ms = prom_ms + draft_ms;
  obs.verify_ms = verify_ms;
  obs.l3_io_ms = spec_tier_counts_.unhidden_l3_ms;
  obs.u1_total = spec_tier_counts_.u1_total;
  obs.u2_base = spec_tier_counts_.l2_by_min_tok[0];
  obs.u3_base = spec_tier_counts_.l3_by_min_tok[0];
  for (uint32_t t = 1u; t < static_cast<uint32_t>(T) && t < 16u; ++t) {
    if (t < accepted) {
      obs.u2_acc_sum += spec_tier_counts_.l2_by_min_tok[t];
      obs.u3_acc_sum += spec_tier_counts_.l3_by_min_tok[t];
    } else {
      obs.u2_rej_sum += spec_tier_counts_.l2_by_min_tok[t];
      obs.u3_rej_sum += spec_tier_counts_.l3_by_min_tok[t];
    }
  }
  if (tier_spec_enabled_) {
    tier_spec_.update(obs);
  }

  /* 5. Commit ONLY accepted tokens to backbone window KV + Compressor + Engram + Persistent HotSet!
   *    Once commit_verify_state starts mutating committed KV/MTP state, any failure OR exception poisons seq.corrupt! */
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };
  double commit_ms = 0.0;
  double seed_ms = 0.0;
  bool mutated = true;
  LoomStatus commit_st = run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    const uint64_t t_cm0 = fast_profile_enabled_ ? pal::monotonic_ns() : 0ULL;
    st = commit_verify_state(seq, start_pos, static_cast<int32_t>(accepted));
    if (st != LOOM_OK) return fail_corrupt();
    commit_ms = fast_profile_enabled_ ? (static_cast<double>(pal::monotonic_ns() - t_cm0) / 1e6) : 0.0;

    /* 6. Sync DSpark MTP state for next step: seed [0 .. accepted-2], save [accepted-1] for next draft! */
    const uint64_t t_sd0 = fast_profile_enabled_ ? pal::monotonic_ns() : 0ULL;
    if (accepted > 1u) {
      st = dspark_seed_batch(seq, d_main_hidden_.ptr, start_pos, static_cast<int32_t>(accepted - 1u));
      if (st != LOOM_OK) return fail_corrupt();
    }
    const uint8_t* next_mh = static_cast<const uint8_t*>(d_main_hidden_.ptr) +
                             static_cast<size_t>(accepted - 1u) * mh_row_bytes;
    if (loom_cuda_memcpy_d2d(compute_stream_, seq.dspark_last_main_hidden.ptr, next_mh, mh_row_bytes) != 0) {
      return fail_corrupt();
    }
    seq.dspark_main_pos = start_pos + static_cast<int32_t>(accepted) - 1;
    seq.dspark_ready = true;
    seed_ms = fast_profile_enabled_ ? (static_cast<double>(pal::monotonic_ns() - t_sd0) / 1e6) : 0.0;

    /* All post-verify commits & DSpark state updates succeeded -> publish metadata & outputs atomically! */
    hotset_.record_committed_step(accepted, decode_step_routed_, 256u);
    seq.token_history.insert(seq.token_history.end(), verify_ids, verify_ids + accepted);
    seq.seq_len = start_pos + static_cast<int32_t>(accepted);
    seq.last_token = local_acc_tokens[accepted - 1];
    seq.has_last_token = true;
    for (uint32_t j = 0; j < accepted; ++j) {
      out_accepted_tokens[j] = local_acc_tokens[j];
    }
    *out_accepted_count = accepted;
    mutated = false;
    return LOOM_OK;
  });
  if (commit_st != LOOM_OK) return commit_st;

  ++total_decode_steps_;
  total_spec_draft_tokens_ += k_eff;
  total_spec_accepted_tokens_ += accepted;
  if (profile_enabled_) {
    std::fprintf(stderr,
                 "[Loom][DSV4.1][DSpark] pos=%d acc=%u/%u(keff=%u) (avg=%.2f tok/step) | "
                 "prom=%.2fms draft=%.2fms(l1=%u,l2=%u,l3=%u) ver=%.2fms l3io=%.1fms | "
                 "u3(base=%u,acc=%u,rej=%u,dem=%zu) lam=%.1ft/s cal=%.2f c3=%.2f mu3(a=%.1f,r=%.1f)",
                 start_pos, accepted, k_eff + 1u, k_eff,
                 static_cast<double>(total_spec_accepted_tokens_) / static_cast<double>(total_decode_steps_),
                 prom_ms, draft_ms, dr_l1, dr_l2, dr_l3, verify_ms, obs.l3_io_ms,
                 obs.u3_base, obs.u3_acc_sum, obs.u3_rej_sum, demoted_l2_cnt,
                 tier_spec_.lambda_tps(), tier_spec_.conf_cal(), tier_spec_.c_l3_ms(),
                 tier_spec_.mu_l3_acc(), tier_spec_.mu_l3_rej());
    if (!conf_probs.empty()) {
      std::fprintf(stderr, " conf=[");
      for (size_t i = 0; i < conf_probs.size(); ++i) {
        std::fprintf(stderr, "%s%.2f", i == 0 ? "" : ",", conf_probs[i]);
      }
      std::fprintf(stderr, "]");
    }
    std::fprintf(stderr, "\n");
  }

  const uint64_t t_pr0 = fast_profile_enabled_ ? pal::monotonic_ns() : 0ULL;
  trigger_async_promote(/*is_prefill=*/false);
  if (fast_profile_enabled_) {
    const double pr_ms = static_cast<double>(pal::monotonic_ns() - t_pr0) / 1e6;
    std::fprintf(stderr,
                 "[DSV4.1-DSPARK-FP] pos=%d acc=%u/%u | draft=%.2f(l1:%u l2:%u l3:%u) ver=%.2f commit=%.2f seed=%.2f prom=%.2f\n",
                 start_pos, accepted, k_eff + 1u, draft_ms, dr_l1, dr_l2, dr_l3, verify_ms, commit_ms, seed_ms, pr_ms);
  }
  return LOOM_OK;
}

}  // namespace loom
