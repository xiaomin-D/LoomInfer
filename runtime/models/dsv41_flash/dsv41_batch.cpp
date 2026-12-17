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

LoomStatus Dsv41FlashModel::run_batched_decode_chunk(
    const std::vector<Dsv41SequenceState*>& batch_seqs,
    const std::vector<int32_t>& batch_toks,
    const std::vector<LoomSamplingParams>& batch_samplings,
    std::vector<int32_t>& out_next_toks,
    std::vector<LoomTokenLogprob*>& out_logprobs) {
  const int32_t B = static_cast<int32_t>(batch_seqs.size());
  if (B <= 0) return LOOM_OK;
  if (B > 8 || static_cast<int32_t>(batch_toks.size()) != B ||
      static_cast<int32_t>(batch_samplings.size()) != B) {
    return LOOM_ERR_INVALID_ARG;
  }
  out_next_toks.resize(static_cast<size_t>(B), cfg_.eos_token_id);

  std::vector<int32_t> start_pos(static_cast<size_t>(B), 0);
  int32_t max_pos = 0;
  for (int32_t b = 0; b < B; ++b) {
    if (!batch_seqs[static_cast<size_t>(b)]) return LOOM_ERR_INVALID_ARG;
    const int32_t p = batch_seqs[static_cast<size_t>(b)]->seq_len;
    if (p < 0 || p + 1 > max_seq_len_) {
      std::fprintf(stderr, "[Loom][DSV4.1] Batched decode position %d exceeds max_seq_len %d\n",
                   p + 1, max_seq_len_);
      return LOOM_ERR_INVALID_ARG;
    }
    start_pos[static_cast<size_t>(b)] = p;
    if (p > max_pos) max_pos = p;
  }

  LoomStatus st = ensure_rope_tables(max_pos + 1);
  if (st != LOOM_OK) return st;
  int32_t max_comp_needed = 1;
  for (int32_t b = 0; b < B; ++b) {
    auto& seq = *batch_seqs[static_cast<size_t>(b)];
    st = ensure_seq_kv(seq, start_pos[static_cast<size_t>(b)] + 1);
    if (st != LOOM_OK) return st;
    reserve_token_history(seq.token_history, 1u);
    for (const auto& ks : seq.kv_sources) {
      const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
      max_comp_needed = std::max<int32_t>(
          max_comp_needed, (start_pos[static_cast<size_t>(b)] + 1) / ratio + 1);
    }
  }
  st = ensure_workspace(B, max_comp_needed);
  if (st != LOOM_OK) return st;

  /* Pre-allocate ALL post-mutation staging buffers BEFORE layer loop mutates window KV / compressor state! */
  std::vector<const std::vector<int32_t>*> engram_hists;
  if (engram_rt_.active()) {
    engram_hists.resize(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      engram_hists[static_cast<size_t>(b)] = &batch_seqs[static_cast<size_t>(b)]->token_history;
    }
  }
  std::vector<Dsv41SequenceState*> ready_seqs;
  std::vector<int32_t> ready_pos;
  ready_seqs.reserve(static_cast<size_t>(B));
  ready_pos.reserve(static_cast<size_t>(B));
  std::vector<int32_t> staged_next(static_cast<size_t>(B), cfg_.eos_token_id);

  /* Once the layer loop starts mutating window KV / compressor state, any subsequent failure or exception
   * poisons every sequence in this chunk and returns LOOM_ERR_SEQ_CORRUPT so callers NEVER retry mutated state! */
  auto poison_batch = [&]() noexcept -> LoomStatus {
    for (auto* s : batch_seqs) {
      if (s) s->corrupt = true;
    }
    return LOOM_ERR_SEQ_CORRUPT;
  };
  bool batch_mutated = true;
  return run_post_mutation_guarded(this, batch_mutated, poison_batch, [&]() -> LoomStatus {
    struct BatchCorruptOnFail {
      const std::vector<Dsv41SequenceState*>& seqs;
      bool armed = true;
      ~BatchCorruptOnFail() {
        if (armed) {
          for (auto* s : seqs) {
            if (s) s->corrupt = true;
          }
        }
      }
    } corrupt_guard{batch_seqs, true};

    struct LaGuard {
      Dsv41FlashModel* self;
      ~LaGuard() { self->drain_pending_la(); }
    } la_guard{this};

    using Clock = std::chrono::steady_clock;
    prof_ = StepProf{};
    fprof_ = FastProf{};
    const auto t_step0 = (profile_enabled_ || fast_profile_enabled_) ? Clock::now() : Clock::time_point{};

    /* Start ONE shared cache/pager step across all B sequences (deduplicated L1/L2/L3 MoE!). */
    decode_step_routed_.clear();
    decode_step_track_hotset_ = hotset_.enabled();
    struct HotSetBatchGuard {
      bool& flag;
      ~HotSetBatchGuard() { flag = false; }
    } hs_batch_guard{decode_step_track_hotset_};
    expert_cache_.set_decay_skip_layer_begin(active_num_layers_);
    expert_cache_.begin_step(/*prepare_lookahead_victims=*/true, /*max_cold_victims=*/256u);
    shuttle_.begin_expert_step(active_num_layers_);

    /* Launch parallel 16-thread NVMe Engram gather for ALL B sequences BEFORE Layer 0! */
    if (engram_rt_.active()) {
      engram_rt_.prefetch_async_batched(batch_toks.data(), start_pos.data(), engram_hists);
    }

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  const int32_t H = static_cast<int32_t>(cfg_.num_attention_heads);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const int32_t RD = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const int32_t IH = static_cast<int32_t>(cfg_.index_n_heads);
  const int32_t ID = static_cast<int32_t>(cfg_.index_head_dim);
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const float eps = cfg_.rms_norm_eps;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const int32_t n_targets = static_cast<int32_t>(cfg_.dspark_target_layer_ids.size());
  const bool capture_dspark = (active_mtp_layers_ > 0 && n_targets > 0);
  const size_t mh_row_bytes = std::max<size_t>(cfg_.dspark_target_layer_ids.size(), 1) * cfg_.hidden_size * 2;

  /* Upload per-sequence positions, ratio-2 compressed positions, initial mHC pre_mix, and chronological
   * sliding-window index rows ONCE for all 40 layers (0-ULP identical to B=1!). */
  const size_t pos_bytes = static_cast<size_t>(B) * sizeof(int32_t);
  const size_t pre_bytes = static_cast<size_t>(B) * HC * sizeof(float);
  if (!h_step_pos_pin_.ensure(pos_bytes * 2) || !h_step_pre_pin_.ensure(pre_bytes)) {
    return LOOM_ERR_OOM_HOST;
  }
  int32_t* h_pos = h_step_pos_pin_.as<int32_t>();
  int32_t* h_cpos = h_pos + B;
  float* h_pre = h_step_pre_pin_.as<float>();
  std::memset(h_pre, 0, pre_bytes);
  h_win_idxs_.resize(static_cast<size_t>(B) * static_cast<size_t>(W));
  for (int32_t b = 0; b < B; ++b) {
    const int32_t q_pos = start_pos[static_cast<size_t>(b)];
    h_pos[b] = q_pos;
    h_cpos[b] = (q_pos / 2) * 2;
    h_pre[static_cast<size_t>(b) * HC] = 1.0f;
    const int32_t win_k_b = std::min(q_pos + 1, W);
    const int32_t p0 = std::max<int32_t>(0, q_pos - W + 1);
    int32_t* row = h_win_idxs_.data() + static_cast<size_t>(b) * static_cast<size_t>(W);
    for (int32_t j = 0; j < W; ++j) {
      if (j >= win_k_b) {
        row[j] = -1;
      } else {
        const int32_t p = p0 + j;
        row[j] = (p < q_pos) ? (p % W) : W;
      }
    }
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, d_positions_.ptr, h_pos, pos_bytes) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_comp_positions_.ptr, h_cpos, pos_bytes) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_hc_pre_.ptr, h_pre, pre_bytes) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, d_win_idxs_.ptr, h_win_idxs_.data(),
                           h_win_idxs_.size() * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }

  st = lookup_embed_to_hc(batch_toks.data(), B, d_h_hc_.ptr);
  if (st != LOOM_OK) return st;

  const int32_t* pos_dev = static_cast<const int32_t*>(d_positions_.ptr);
  const int32_t* comp_pos_dev = static_cast<const int32_t*>(d_comp_positions_.ptr);
  const bool use_pkt = can_use_router_pkt(B) && (cpu_pool_ != nullptr);
  if (use_pkt && !h_router_pkt_pin_.ensure(router_pkt_bytes(B))) {
    return LOOM_ERR_OOM_HOST;
  }

  std::vector<Dsv41KvSourceState*> seq_shared_kv_src(static_cast<size_t>(B), nullptr);
  std::vector<int32_t> seq_shared_comp_k(static_cast<size_t>(B), 0);
  uint8_t seq_has_new_latent[8] = {};
  int32_t seq_slot_start[8] = {};
  int32_t seq_compress_total[8] = {};

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto& layer = layers_[l];

    /* 1-2. Batched Engram injection + DSpark target hidden capture */
    if ((st = run_engram_injection(layer, l, B)) != LOOM_OK) return st;
    if (capture_dspark && (st = capture_dspark_target_hidden(l, B)) != LOOM_OK) return st;

    const auto t_att0 = profile_enabled_ ? Clock::now() : Clock::time_point{};
    /* 3. Batched Attention mHC pre + Dense MXFP8 q/kv projections across all B sequences */
    if ((st = run_hc_mix_pre_norm(d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                  layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.attn_norm,
                                  B, static_cast<float*>(d_hc_pre_next_.ptr), nullptr,
                                  d_act_fp8_.ptr, d_act_ue8m0_.ptr)) != LOOM_OK) {
      return st;
    }

    const float* cos_tbl = static_cast<const float*>(
        (layer.compress_ratio > 0) ? rope_comp_cos_.ptr : rope_swa_cos_.ptr);
    const float* sin_tbl = static_cast<const float*>(
        (layer.compress_ratio > 0) ? rope_comp_sin_.ptr : rope_swa_sin_.ptr);
    if ((st = run_attn_qkv_proj(layer, d_sub_norm_.ptr, pos_dev, B, d_kv_cur_mxfp8_.ptr,
                                cos_tbl, sin_tbl, /*act_already_quantized=*/true)) != LOOM_OK) {
      return st;
    }

    /* 4. Optional Batched Compressor + Per-Sequence Isolated CSA2 Indexer (layers 2..39) */
    if (layer.compress_ratio > 0) {
      const int32_t ratio = static_cast<int32_t>(layer.compress_ratio);
      for (int32_t b = 0; b < B; ++b) {
        seq_has_new_latent[b] = 0u;
        seq_slot_start[b] = start_pos[static_cast<size_t>(b)] / ratio;
        seq_compress_total[b] = (start_pos[static_cast<size_t>(b)] + 1) / ratio;
        if (layer.compressor.present) {
          seq_shared_kv_src[static_cast<size_t>(b)] = nullptr;
          auto& seq = *batch_seqs[static_cast<size_t>(b)];
          for (auto& ks : seq.kv_sources) {
            if (ks.layer_id == layer.layer_id) {
              seq_shared_kv_src[static_cast<size_t>(b)] = &ks;
              break;
            }
          }
          if (!seq_shared_kv_src[static_cast<size_t>(b)] ||
              seq_compress_total[b] > seq_shared_kv_src[static_cast<size_t>(b)]->cap_slots) {
            return LOOM_ERR_OOM_VRAM;
          }
        }
      }

      if (layer.compressor.present) {
        if (ratio == 1) {
          if (loom_cuda_gemm_bf16(compute_stream_, d_sub_norm_.ptr, layer.compressor.wkv_bf16.ptr, nullptr,
                                  B, HD, D, 1.0f, 0.0f, d_comp_latent_.ptr) != 0 ||
              loom_cuda_rmsnorm_bf16(compute_stream_, d_comp_latent_.ptr, layer.compressor.norm_w.ptr,
                                     B, HD, eps, d_comp_latent_.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
          for (int32_t b = 0; b < B; ++b) seq_has_new_latent[b] = 1u;
        } else {
          if (loom_cuda_gemm_bf16_f32w_f32out(compute_stream_, d_sub_norm_.ptr,
                                              static_cast<const float*>(layer.compressor.wkv_f32.ptr),
                                              B, HD, D, static_cast<float*>(d_comp_kv_f32_.ptr)) != 0 ||
              loom_cuda_gemm_bf16_f32w_f32out(compute_stream_, d_sub_norm_.ptr,
                                              static_cast<const float*>(layer.compressor.wgate_f32.ptr),
                                              B, HD, D, static_cast<float*>(d_comp_gate_f32_.ptr)) != 0) {
            return LOOM_ERR_CUDA;
          }
          for (int32_t b = 0; b < B; ++b) {
            auto* ks = seq_shared_kv_src[static_cast<size_t>(b)];
            const float* ckv_b = static_cast<const float*>(d_comp_kv_f32_.ptr) + static_cast<size_t>(b) * HD;
            const float* cgt_b = static_cast<const float*>(d_comp_gate_f32_.ptr) + static_cast<size_t>(b) * HD;
            void* lat_b = static_cast<uint8_t*>(d_comp_latent_.ptr) + static_cast<size_t>(b) * HD * 2;
            if (loom_dsv41_compressor_ratio2_pool(compute_stream_, ckv_b, cgt_b,
                                                  static_cast<float*>(ks->comp_state_kv.ptr),
                                                  static_cast<float*>(ks->comp_state_sc.ptr),
                                                  start_pos[static_cast<size_t>(b)], 1, HD, lat_b) != 0) {
              return LOOM_ERR_CUDA;
            }
            if (seq_compress_total[b] > seq_slot_start[b]) {
              if (loom_cuda_rmsnorm_bf16(compute_stream_, lat_b, layer.compressor.norm_w.ptr,
                                         1, HD, eps, lat_b) != 0) {
                return LOOM_ERR_CUDA;
              }
              seq_has_new_latent[b] = 1u;
            }
          }
        }
      }

      if (layer.indexer.present) {
        if (layer.indexer.owns_k) {
          for (int32_t b = 0; b < B; ++b) {
            if (!seq_has_new_latent[b] || !seq_shared_kv_src[static_cast<size_t>(b)]) continue;
            const void* lat_b = static_cast<const uint8_t*>(d_comp_latent_.ptr) + static_cast<size_t>(b) * HD * 2;
            const int32_t* cpos_b = (ratio == 1) ? (pos_dev + b) : (comp_pos_dev + b);
            if (ratio != 1 && ratio != 2) {
              const size_t slot = static_cast<size_t>(l) * 8u + static_cast<size_t>(b);
              if (!h_step_scalar_pin_.ensure((slot + 1u) * sizeof(int32_t))) {
                return LOOM_ERR_OOM_HOST;
              }
              int32_t* h_cp = h_step_scalar_pin_.as<int32_t>() + slot;
              *h_cp = seq_slot_start[b] * ratio;
              if (loom_cuda_memcpy_h2d(compute_stream_, d_start_pos_.ptr, h_cp, sizeof(int32_t)) != 0) {
                return LOOM_ERR_CUDA;
              }
              cpos_b = static_cast<const int32_t*>(d_start_pos_.ptr);
            }
            const size_t ik_row_b = loom_dsv41_mxfp4_kv_row_bytes(ID);
            if (loom_cuda_gemm_bf16(compute_stream_, lat_b, layer.indexer.wk_bf16.ptr, nullptr,
                                    1, ID, HD, 1.0f, 0.0f, d_idx_k_tmp_.ptr) != 0 ||
                loom_cuda_rmsnorm_bf16(compute_stream_, d_idx_k_tmp_.ptr, layer.indexer.k_norm_bf16.ptr,
                                       1, ID, eps, d_idx_k_tmp_.ptr) != 0 ||
                loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_idx_k_tmp_.ptr, cpos_b,
                                                  1, 1, ID, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
              return LOOM_ERR_CUDA;
            }
            uint8_t* dst_k = static_cast<uint8_t*>(seq_shared_kv_src[static_cast<size_t>(b)]->index_k.ptr) +
                             static_cast<size_t>(seq_slot_start[b]) * ik_row_b;
            if (loom_dsv41_quant_pack_mxfp4_kv(compute_stream_, d_idx_k_tmp_.ptr, 1, ID, dst_k) != 0) {
              return LOOM_ERR_CUDA;
            }
          }
        }

        bool any_comp = false;
        for (int32_t b = 0; b < B; ++b) {
          if (seq_compress_total[b] > 0 && seq_shared_kv_src[static_cast<size_t>(b)] != nullptr) {
            any_comp = true;
            break;
          }
        }
        if (any_comp) {
          /* d_act_fp8_ / d_act_ue8m0_ still hold pre-quantized d_qr_[B, 1280]! */
          st = run_linear(layer.indexer.wq_b, d_qr_.ptr, d_act_fp8_.ptr, d_act_ue8m0_.ptr, B, d_idx_q_.ptr);
          if (st != LOOM_OK) return st;
          if (loom_dsv41_rope_tail_complex_bf16(compute_stream_, d_idx_q_.ptr, pos_dev,
                                                B, IH, ID, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0 ||
              loom_dsv41_act_quant_inplace_bf16(compute_stream_, d_idx_q_.ptr, B * IH, ID, /*mode=*/2) != 0 ||
              loom_cuda_gemm_bf16(compute_stream_, d_sub_norm_.ptr, layer.indexer.weights_proj_bf16.ptr, nullptr,
                                  B, IH, D, 1.0f, 0.0f, d_idx_weights_.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
          for (int32_t b = 0; b < B; ++b) {
            auto* ks = seq_shared_kv_src[static_cast<size_t>(b)];
            const int32_t ctot = seq_compress_total[b];
            if (ctot > 0 && ks != nullptr) {
              const int32_t eff_topk = std::min<int32_t>(static_cast<int32_t>(cfg_.index_topk), ctot);
              const void* iq_b = static_cast<const uint8_t*>(d_idx_q_.ptr) +
                                 static_cast<size_t>(b) * IH * ID * 2;
              const void* iw_b = static_cast<const uint8_t*>(d_idx_weights_.ptr) +
                                 static_cast<size_t>(b) * IH * 2;
              float* sc_b = static_cast<float*>(d_idx_scores_.ptr) +
                            static_cast<size_t>(b) * static_cast<size_t>(ws_max_comp_len_);
              uint8_t* cm_b = static_cast<uint8_t*>(d_idx_cand_mask_.ptr) +
                              static_cast<size_t>(b) * static_cast<size_t>(ws_max_comp_len_);
              int32_t* tk_b = static_cast<int32_t*>(d_idx_topk_.ptr) +
                              static_cast<size_t>(b) * static_cast<size_t>(cfg_.index_topk);
              if (loom_dsv41_indexer_score_topk_mxfp4(
                      compute_stream_, iq_b, ks->index_k.ptr, iw_b,
                      start_pos[static_cast<size_t>(b)], 1, ratio, ctot, IH, ID, eff_topk,
                      layer.indexer.is_candidate_source ? 1 : 0,
                      layer.indexer.uses_candidates ? 1 : 0,
                      static_cast<int32_t>(cfg_.candidate_topk_blocks),
                      static_cast<int32_t>(cfg_.candidate_block_size),
                      sc_b, cm_b, tk_b) != 0) {
                return LOOM_ERR_CUDA;
              }
              seq_shared_comp_k[static_cast<size_t>(b)] = eff_topk;
            } else {
              seq_shared_comp_k[static_cast<size_t>(b)] = 0;
            }
          }
        } else {
          std::fill(seq_shared_comp_k.begin(), seq_shared_comp_k.end(), 0);
        }
      }

      if (layer.compressor.present) {
        for (int32_t b = 0; b < B; ++b) {
          if (!seq_has_new_latent[b] || !seq_shared_kv_src[static_cast<size_t>(b)]) continue;
          void* lat_b = static_cast<uint8_t*>(d_comp_latent_.ptr) + static_cast<size_t>(b) * HD * 2;
          const int32_t* cpos_b = (ratio == 1) ? (pos_dev + b) : (comp_pos_dev + b);
          if (ratio != 1 && ratio != 2) {
            const size_t slot = static_cast<size_t>(l) * 8u + static_cast<size_t>(b);
            if (!h_step_scalar_pin_.ensure((slot + 1u) * sizeof(int32_t))) {
              return LOOM_ERR_OOM_HOST;
            }
            int32_t* h_cp = h_step_scalar_pin_.as<int32_t>() + slot;
            *h_cp = seq_slot_start[b] * ratio;
            if (loom_cuda_memcpy_h2d(compute_stream_, d_start_pos_.ptr, h_cp, sizeof(int32_t)) != 0) {
              return LOOM_ERR_CUDA;
            }
            cpos_b = static_cast<const int32_t*>(d_start_pos_.ptr);
          }
          const size_t ckv_row_b = loom_dsv41_nvfp4_kv_row_bytes(HD);
          if (loom_dsv41_rope_tail_complex_bf16(compute_stream_, lat_b, cpos_b,
                                                1, 1, HD, RD, cos_tbl, sin_tbl, /*inverse=*/0) != 0) {
            return LOOM_ERR_CUDA;
          }
          uint8_t* dst_c = static_cast<uint8_t*>(seq_shared_kv_src[static_cast<size_t>(b)]->compress_kv.ptr) +
                           static_cast<size_t>(seq_slot_start[b]) * ckv_row_b;
          if (loom_dsv41_quant_pack_nvfp4_kv(compute_stream_, lat_b, 1, HD, dst_c) != 0) {
            return LOOM_ERR_CUDA;
          }
          seq_shared_kv_src[static_cast<size_t>(b)]->valid_slots = seq_compress_total[b];
        }
      }
    }

    /* 5. Per-sequence Packed Sparse Attention + 1-row MXFP8 sliding-window KV ring commit */
    const size_t win_row_b = loom_dsv41_mxfp8_kv_row_bytes(HD);
    for (int32_t b = 0; b < B; ++b) {
      auto& seq = *batch_seqs[static_cast<size_t>(b)];
      const int32_t q_pos = start_pos[static_cast<size_t>(b)];
      const int32_t win_k_b = std::min(q_pos + 1, W);
      const void* q_b = static_cast<const uint8_t*>(d_q_.ptr) + static_cast<size_t>(b) * H * HD * 2;
      const void* kv_cur_b = static_cast<const uint8_t*>(d_kv_cur_mxfp8_.ptr) + static_cast<size_t>(b) * win_row_b;
      void* attn_o_b = static_cast<uint8_t*>(d_attn_o_.ptr) + static_cast<size_t>(b) * H * HD * 2;
      const int32_t* win_idxs_b = static_cast<const int32_t*>(d_win_idxs_.ptr) + static_cast<size_t>(b) * W;
      const void* kv_comp_b =
          (layer.compress_ratio > 0 && seq_shared_kv_src[static_cast<size_t>(b)] &&
           seq_shared_comp_k[static_cast<size_t>(b)] > 0)
              ? seq_shared_kv_src[static_cast<size_t>(b)]->compress_kv.ptr
              : nullptr;
      const int32_t* comp_idxs_b =
          kv_comp_b ? (static_cast<const int32_t*>(d_idx_topk_.ptr) +
                       static_cast<size_t>(b) * static_cast<size_t>(cfg_.index_topk))
                    : nullptr;
      const int32_t comp_k_b = kv_comp_b ? seq_shared_comp_k[static_cast<size_t>(b)] : 0;

      if (loom_dsv41_sparse_attn_packed(compute_stream_, q_b, seq.window_kv[l].ptr, W,
                                        kv_cur_b, kv_comp_b,
                                        static_cast<const float*>(layer.attn_sink.ptr),
                                        win_idxs_b, win_k_b, comp_idxs_b, comp_k_b,
                                        1, H, HD, sm_scale, attn_o_b) != 0) {
        return LOOM_ERR_CUDA;
      }
      uint8_t* dst_win = static_cast<uint8_t*>(seq.window_kv[l].ptr) +
                         static_cast<size_t>(q_pos % W) * win_row_b;
      if (loom_cuda_memcpy_d2d(compute_stream_, dst_win, kv_cur_b, win_row_b) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 6. Batched Inverse RoPE + Grouped FP8 wo_a + wo_b + Attention mHC post */
    if ((st = run_attn_out_proj(layer, pos_dev, B, cos_tbl, sin_tbl, d_sub_out_.ptr)) != LOOM_OK) return st;

    if (loom_dsv41_hc_post_bf16(compute_stream_, d_sub_out_.ptr, d_h_hc_.ptr,
                                static_cast<const float*>(d_hc_post_.ptr),
                                static_cast<const float*>(d_hc_comb_.ptr),
                                B, HC, D, d_h_hc_tmp_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (profile_enabled_) {
      loom_cuda_stream_sync(compute_stream_);
      prof_.attn_us += std::chrono::duration<double, std::micro>(Clock::now() - t_att0).count();
    }

    /* 7. Batched FFN mHC pre + single-packet router + 1LA next-layer prediction + Deduplicated MoE! */
    if ((st = run_ffn_mhc_and_router_pkt(layer, l, B, use_pkt)) != LOOM_OK) return st;

    st = run_moe(layer, d_sub_norm_.ptr, B, d_sub_out_.ptr, /*router_already_d2h=*/use_pkt,
                 d_h_hc_tmp_.ptr, static_cast<const float*>(d_hc_post_.ptr),
                 static_cast<const float*>(d_hc_comb_.ptr), d_h_hc_.ptr);
    if (st != LOOM_OK) return st;
  }
  decode_step_track_hotset_ = false;
  hotset_.record_committed_step(static_cast<uint32_t>(B), decode_step_routed_, 256u);

  /* 8. Batched Final mHC collapse -> RMSNorm -> BF16 LM Head FP32 logits [B, V] */
  const auto t_lm0 = profile_enabled_ ? Clock::now() : Clock::time_point{};
  if (loom_dsv41_hc_pre_rmsnorm_bf16(compute_stream_, d_h_hc_.ptr, static_cast<const float*>(d_hc_pre_.ptr),
                                     final_norm_bf16_.ptr, B, HC, D, eps, nullptr, d_sub_norm_.ptr,
                                     nullptr, nullptr) != 0 ||
      loom_cuda_gemm_bf16_f32out(compute_stream_, d_sub_norm_.ptr, lm_head_bf16_.ptr,
                                 B, V, D, 1.0f, 0.0f, static_cast<float*>(d_logits_f32_.ptr)) != 0) {
    return poison_batch();
  }

  /* 9. Batched DSpark MTP state sync: seed previous dspark_last_main_hidden -> save current d_main_hidden_! */
  if (capture_dspark) {
    ready_seqs.clear();
    ready_pos.clear();
    for (int32_t b = 0; b < B; ++b) {
      auto* seq = batch_seqs[static_cast<size_t>(b)];
      if (seq->dspark_ready && seq->dspark_main_pos == start_pos[static_cast<size_t>(b)] - 1) {
        ready_seqs.push_back(seq);
        ready_pos.push_back(seq->dspark_main_pos);
      }
    }
    if (!ready_seqs.empty()) {
      st = dspark_seed_batched_decode(ready_seqs, ready_pos);
      if (st != LOOM_OK) return poison_batch();
    }
    for (int32_t b = 0; b < B; ++b) {
      auto* seq = batch_seqs[static_cast<size_t>(b)];
      const uint8_t* src_mh = static_cast<const uint8_t*>(d_main_hidden_.ptr) +
                              static_cast<size_t>(b) * mh_row_bytes;
      if (loom_cuda_memcpy_d2d(compute_stream_, seq->dspark_last_main_hidden.ptr, src_mh, mh_row_bytes) != 0) {
        return poison_batch();
      }
      seq->dspark_main_pos = start_pos[static_cast<size_t>(b)];
      seq->dspark_ready = true;
    }
  }

  /* 10. Sample next tokens BEFORE advancing seq.seq_len / token_history! */
  bool all_fast_greedy = true;
  for (int32_t b = 0; b < B; ++b) {
    const auto& seq = *batch_seqs[static_cast<size_t>(b)];
    const auto& sp = batch_samplings[static_cast<size_t>(b)];
    const bool need_lp_b = (static_cast<size_t>(b) < out_logprobs.size()) &&
                           (out_logprobs[static_cast<size_t>(b)] != nullptr) &&
                           sampling::want_logprobs(sp);
    if (sp.temperature > 0.0f || sampling::has_logit_penalties(sp) ||
        has_sequence_logit_mask(seq.seq_id) || need_lp_b) {
      all_fast_greedy = false;
    }
  }

  if (all_fast_greedy) {
    if (!h_target_toks_pin_.ensure(static_cast<size_t>(B) * sizeof(int32_t))) return poison_batch();
    int32_t* h_toks = h_target_toks_pin_.as<int32_t>();
    if (loom_cuda_argmax_f32(compute_stream_, static_cast<const float*>(d_logits_f32_.ptr),
                             B, V, static_cast<int32_t*>(d_argmax_i32_.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, h_toks, d_argmax_i32_.ptr,
                             static_cast<size_t>(B) * sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return poison_batch();
    }
    for (int32_t b = 0; b < B; ++b) staged_next[static_cast<size_t>(b)] = h_toks[b];
  } else {
    for (int32_t b = 0; b < B; ++b) {
      const auto& seq = *batch_seqs[static_cast<size_t>(b)];
      const float* row_dev = static_cast<const float*>(d_logits_f32_.ptr) +
                             static_cast<size_t>(b) * static_cast<size_t>(V);
      LoomTokenLogprob* lp_b =
          (static_cast<size_t>(b) < out_logprobs.size()) ? out_logprobs[static_cast<size_t>(b)] : nullptr;
      int32_t tok = cfg_.eos_token_id;
      st = sample_token_from_row(
          seq, row_dev, batch_samplings[static_cast<size_t>(b)],
          static_cast<uint64_t>(start_pos[static_cast<size_t>(b)] + 1), &tok,
          &batch_toks[static_cast<size_t>(b)], 1u, lp_b);
      if (st != LOOM_OK) return poison_batch();
      staged_next[static_cast<size_t>(b)] = tok;
    }
  }

  /* All sampling & state sync succeeded -> publish seq metadata & outputs atomically! */
  for (int32_t b = 0; b < B; ++b) {
    auto& seq = *batch_seqs[static_cast<size_t>(b)];
    seq.token_history.push_back(batch_toks[static_cast<size_t>(b)]);
    seq.seq_len = start_pos[static_cast<size_t>(b)] + 1;
    out_next_toks[static_cast<size_t>(b)] = staged_next[static_cast<size_t>(b)];
    seq.last_token = staged_next[static_cast<size_t>(b)];
    seq.has_last_token = true;
  }

  if (profile_enabled_) {
    prof_.lm_head_us = std::chrono::duration<double, std::micro>(Clock::now() - t_lm0).count();
    const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step0).count();
    std::fprintf(stderr,
                 "[DSV4.1-BATCH-PROF] B=%d tot=%.2fms (%.2f agg tok/s) | attn=%.2f gate=%.2f "
                 "l1=%.2f(%u) l2=%.2f(%u) l3=%.2f(%u) red=%.2f lm=%.2f\n",
                 B, tot_ms, (tot_ms > 0.0) ? (1000.0 * static_cast<double>(B) / tot_ms) : 0.0,
                 prof_.attn_us / 1e3, prof_.moe_gate_us / 1e3,
                 prof_.moe_l1_us / 1e3, prof_.l1_e, prof_.moe_l2_us / 1e3, prof_.l2_e,
                 prof_.moe_l3_us / 1e3, prof_.l3_e, prof_.moe_red_us / 1e3, prof_.lm_head_us / 1e3);
  }

  ++total_decode_steps_;
  total_spec_accepted_tokens_ += static_cast<uint64_t>(B);
  corrupt_guard.armed = false;
  batch_mutated = false;
  trigger_async_promote(/*is_prefill=*/false);
  return LOOM_OK;
  });
}

LoomStatus Dsv41FlashModel::run_batched_decode(
    const std::vector<Dsv41SequenceState*>& batch_seqs,
    const std::vector<int32_t>& batch_toks,
    const std::vector<LoomSamplingParams>& batch_samplings,
    std::vector<int32_t>& out_next_toks,
    std::vector<LoomTokenLogprob*>& out_logprobs,
    size_t* out_completed_count,
    LoomStepOutput* out_tokens,
    const uint32_t* slot_indices,
    uint32_t stride) {
  const size_t total = batch_seqs.size();
  out_next_toks.assign(total, cfg_.eos_token_id);
  if (out_completed_count) *out_completed_count = 0;
  if (total == 0) return LOOM_OK;
  auto publish_range = [&](size_t off, size_t cnt) noexcept {
    if (!out_tokens) return;
    for (size_t j = 0; j < cnt; ++j) {
      const size_t idx = off + j;
      const uint32_t slot = slot_indices ? slot_indices[idx] : static_cast<uint32_t>(idx);
      out_tokens->accepted_tokens[static_cast<size_t>(slot) * stride] = out_next_toks[idx];
      out_tokens->accepted_counts[slot] = 1u;
    }
  };
  /* Chunk into sub-batches of <= 8 so every sub-batch enjoys 100% 0-ULP M=1..8 kernel invariance,
   * single-packet router+act D2H, 1LA prefetch, and Dual-Bus Split-L2 (Zen 5 || PCIe 5.0 GPU)! */
  constexpr size_t kMaxSubBatch = 8u;
  if (total <= kMaxSubBatch) {
    LoomStatus st =
        run_batched_decode_chunk(batch_seqs, batch_toks, batch_samplings, out_next_toks, out_logprobs);
    if (st == LOOM_OK) {
      publish_range(0u, total);
      if (out_completed_count) *out_completed_count = total;
      return LOOM_OK;
    }
    for (const auto* s : batch_seqs) {
      if (s && s->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    }
    return st;
  }

  /* Hoist & pre-reserve ALL sub-batch scratch buffers ONCE before chunk 0 (zero inter-chunk allocs!)
   * and publish each committed sub-batch immediately so earlier committed chunks are NEVER hidden! */
  std::vector<Dsv41SequenceState*> sub_seqs;
  std::vector<int32_t> sub_toks;
  std::vector<LoomSamplingParams> sub_sp;
  std::vector<LoomTokenLogprob*> sub_lp;
  std::vector<int32_t> sub_out;
  sub_seqs.reserve(kMaxSubBatch);
  sub_toks.reserve(kMaxSubBatch);
  sub_sp.reserve(kMaxSubBatch);
  sub_lp.reserve(kMaxSubBatch);
  sub_out.reserve(kMaxSubBatch);

  return run_chunked_subbatches(
      this, total, kMaxSubBatch, out_completed_count,
      [&](size_t off, size_t cnt) -> LoomStatus {
        sub_seqs.clear();
        sub_toks.clear();
        sub_sp.clear();
        sub_lp.clear();
        for (size_t j = 0; j < cnt; ++j) {
          const size_t idx = off + j;
          sub_seqs.push_back(batch_seqs[idx]);
          sub_toks.push_back(batch_toks[idx]);
          sub_sp.push_back(batch_samplings[idx]);
          sub_lp.push_back((idx < out_logprobs.size()) ? out_logprobs[idx] : nullptr);
        }
        LoomStatus st = run_batched_decode_chunk(sub_seqs, sub_toks, sub_sp, sub_out, sub_lp);
        if (st != LOOM_OK) {
          for (const auto* s : sub_seqs) {
            if (s && s->corrupt) return LOOM_ERR_SEQ_CORRUPT;
          }
          return st;
        }
        for (size_t j = 0; j < cnt; ++j) out_next_toks[off + j] = sub_out[j];
        return LOOM_OK;
      },
      publish_range);
}

}  // namespace loom
