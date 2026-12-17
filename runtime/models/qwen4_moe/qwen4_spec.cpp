#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

LoomStatus Qwen4FlashModel::sample_from_logits(const Qwen4SeqState& seq,
                                               const LoomSamplingParams& sampling,
                                               uint64_t step_salt,
                                               int32_t* out_tok,
                                               const int32_t* extra_tokens,
                                               size_t extra_len,
                                               LoomTokenLogprob* out_logprob) {
  if (!out_tok) return LOOM_ERR_INVALID_ARG;
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const bool has_pen = sampling::has_logit_penalties(sampling);
  const bool need_lp = (out_logprob != nullptr) && sampling::want_logprobs(sampling);
  size_t mask_words = 0u;
  const uint64_t* mask_ptr = get_sequence_logit_mask(seq.seq_id, &mask_words);
  const bool has_mask = (mask_ptr != nullptr && mask_words > 0u);
  if (sampling.temperature <= 0.0f && !has_pen && !need_lp && !has_mask) {
    if (loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                             1, V, static_cast<int32_t*>(scratch_.argmax_id.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (unified_memory_) {
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
      *out_tok = *static_cast<const int32_t*>(scratch_.argmax_id.ptr);
      return LOOM_OK;
    }
    int32_t* best_p = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
    main_io_ring_ = (main_io_ring_ + 1u) & 7u;
    if (loom_cuda_memcpy_d2h(stream_, best_p, scratch_.argmax_id.ptr, sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    *out_tok = *best_p;
    return LOOM_OK;
  }

  const uint64_t rng_seed = sampling::derive_step_seed(sampling, seq.rng_seed, step_salt);
  const int32_t k = (sampling.top_k > 0 && sampling.top_k < V) ? sampling.top_k : V;
  if (sampling.temperature > 0.0f && !has_pen && !need_lp && !has_mask && k <= 64 &&
      scratch_.sample_topk_ids.ptr && scratch_.sample_topk_vals.ptr &&
      loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr), 1, V, k,
                        static_cast<int32_t*>(scratch_.sample_topk_ids.ptr),
                        static_cast<float*>(scratch_.sample_topk_vals.ptr)) == 0) {
    int32_t top_ids[64] = {};
    float top_vals[64] = {};
    if (loom_cuda_memcpy_d2h(stream_, top_ids, scratch_.sample_topk_ids.ptr,
                             static_cast<size_t>(k) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_d2h(stream_, top_vals, scratch_.sample_topk_vals.ptr,
                             static_cast<size_t>(k) * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    *out_tok = sampling::sample_from_sorted_topk(top_ids, top_vals, k, sampling, rng_seed);
    return LOOM_OK;
  }

  host_logits_.resize(static_cast<size_t>(V));
  if (loom_cuda_memcpy_d2h(stream_, host_logits_.data(), scratch_.logits_f32.ptr,
                           static_cast<size_t>(V) * sizeof(float)) != 0 ||
      loom_cuda_stream_sync(stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  bool all_masked = false;
  const int32_t tok = sampling::sample_from_logits_row(
      host_logits_.data(), V, sampling, rng_seed,
      seq.token_history.data(), seq.token_history.size(),
      extra_tokens, extra_len, sampler_ws_,
      mask_ptr, mask_words, out_logprob, &all_masked);
  if (all_masked || tok < 0) return LOOM_ERR_INVALID_ARG;
  *out_tok = tok;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::verify_spec_logits_sampling(const Qwen4SeqState& seq,
                                                        const LoomSamplingParams& sampling,
                                                        int32_t start_pos,
                                                        int32_t actual_k,
                                                        const int32_t* verify_toks,
                                                        uint32_t* out_accepted_count,
                                                        int32_t* out_accepted_tokens,
                                                        bool topk_already_computed,
                                                        LoomTokenLogprob* out_logprobs) {
  const int32_t actual_T = actual_k + 1;
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const bool has_pen = sampling::has_logit_penalties(sampling);
  const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sampling);
  const int32_t k = (sampling.top_k > 0 && sampling.top_k < V) ? sampling.top_k : V;

  if (!need_lp && sampling.temperature > 0.0f && !has_pen && k <= 64 &&
      scratch_.sample_topk_ids.ptr && scratch_.sample_topk_vals.ptr &&
      (topk_already_computed ||
       loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr), actual_T, V, k,
                         static_cast<int32_t*>(scratch_.sample_topk_ids.ptr),
                         static_cast<float*>(scratch_.sample_topk_vals.ptr)) == 0)) {
    std::vector<int32_t> all_ids(static_cast<size_t>(actual_T) * static_cast<size_t>(k));
    std::vector<float> all_vals(static_cast<size_t>(actual_T) * static_cast<size_t>(k));
    if (loom_cuda_memcpy_d2h(stream_, all_ids.data(), scratch_.sample_topk_ids.ptr,
                             all_ids.size() * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_d2h(stream_, all_vals.data(), scratch_.sample_topk_vals.ptr,
                             all_vals.size() * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      (void)loom_cuda_stream_sync(stream_);
      return LOOM_ERR_CUDA;
    }
    *out_accepted_count = sampling::verify_spec_rows(
        nullptr, all_ids.data(), all_vals.data(), k, V, sampling, seq.rng_seed, start_pos,
        actual_k, verify_toks, seq.token_history.data(), seq.token_history.size(),
        out_accepted_tokens, sampler_ws_);
    return LOOM_OK;
  }

  host_logits_.resize(static_cast<size_t>(actual_T) * static_cast<size_t>(V));
  if (loom_cuda_memcpy_d2h(stream_, host_logits_.data(), scratch_.logits_f32.ptr,
                           host_logits_.size() * sizeof(float)) != 0 ||
      loom_cuda_stream_sync(stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  *out_accepted_count = sampling::verify_spec_rows(
      host_logits_.data(), nullptr, nullptr, 0, V, sampling, seq.rng_seed, start_pos,
      actual_k, verify_toks, seq.token_history.data(), seq.token_history.size(),
      out_accepted_tokens, sampler_ws_, out_logprobs);
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::copy_dflash2_aux_if_target(uint32_t layer_idx, const void* src_bf16, int32_t T) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t aux_stride = static_cast<int32_t>(dflash2_.target_layer_ids.size()) * D;
  for (size_t s = 0; s < dflash2_.target_layer_ids.size(); ++s) {
    if (dflash2_.target_layer_ids[s] == layer_idx) {
      if (loom_cuda_copy_strided_bf16(stream_, src_bf16, D, 0,
                                      scratch_.dflash2_aux_h.ptr, aux_stride,
                                      static_cast<int32_t>(s) * D, T, D) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_hc_inject_only(const void* inj_ptr, int32_t inj_stride, int32_t T, void* h_inout) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size), HC = static_cast<int32_t>(cfg_.hc_count);
  void* dst = h_inout ? h_inout : scratch_.h.ptr;
  const int32_t rc = (inj_stride == HC)
                         ? loom_dev_hc_inject_bf16(stream_, scratch_.sub_out.ptr, inj_ptr, T, HC, D, dst)
                         : loom_dev_hc_inject_strided_bf16(stream_, scratch_.sub_out.ptr, inj_ptr, inj_stride,
                                                           T, HC, D, dst);
  return (rc == 0) ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Qwen4FlashModel::run_hc_inject_or_norm(const Qwen4HcWeights& next_hc, const void* inj_ptr,
                                                  int32_t inj_stride, int32_t T, bool* out_fused, void* h_inout) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size), HC = static_cast<int32_t>(cfg_.hc_count);
  void* dst = h_inout ? h_inout : scratch_.h.ptr;
  const bool fuse_mxfp8 = (sm120_mxfp8_active_ && next_hc.down_and_inj.quant == Qwen4DenseQuant::kRowFP8 &&
                           T <= 32 && D == 2048 && (next_hc.down_and_inj.cols & 127) == 0 &&
                           scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr);
  const bool fuse_bf16 = (!fuse_mxfp8 && next_hc.down_and_inj.quant != Qwen4DenseQuant::kRowFP8 &&
                          T >= 1 && T <= 32 && next_hc.hc_norm.ptr != nullptr &&
                          (unified_memory_ ? ((D & 3) == 0) : (D == 2048)));
  const bool fuse = fuse_mxfp8 || fuse_bf16;
  if (out_fused) *out_fused = fuse;
  if (fuse) {
    return (loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16(
                stream_, scratch_.sub_out.ptr, inj_ptr, inj_stride, next_hc.hc_norm.ptr,
                T, HC, D, cfg_.rms_norm_eps, dst, scratch_.h_norm.ptr,
                fuse_mxfp8 ? scratch_.mxfp8_act_fp8.ptr : nullptr,
                fuse_mxfp8 ? scratch_.mxfp8_act_sc.ptr : nullptr) == 0)
               ? LOOM_OK : LOOM_ERR_CUDA;
  }
  return run_hc_inject_only(inj_ptr, inj_stride, T, dst);
}

const Qwen4PleWeights* Qwen4FlashModel::find_single_ple_layer() const {
  const Qwen4PleWeights* found = nullptr;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (layers_[l].ple) {
      if (found) return nullptr;
      found = layers_[l].ple.get();
    }
  }
  return found;
}

LoomStatus Qwen4FlashModel::stage_l2_ple_rows(const Qwen4PleWeights& ple, std::vector<int32_t>& ple_prev,
                                              const int32_t* tokens, int32_t T, uint8_t* ple_hbuf,
                                              std::vector<int64_t>& step_rows) {
  const uint64_t tw0 = pal::monotonic_ns();
  compute_ple_ngram_rows(ple, ple_prev, tokens, T, step_rows);
  if (!gather_ple_fp8_l2(ple, step_rows.data(), static_cast<size_t>(T) * cfg_.ple_num_heads(), ple_hbuf)) {
    return LOOM_ERR_IO;
  }
  ++ple_pread_calls_;
  ple_pread_total_us_ += static_cast<double>(pal::monotonic_ns() - tw0) * 1e-3;
  return (loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, ple_hbuf,
                               static_cast<size_t>(T) * cfg_.ple_embed_dim) == 0)
             ? LOOM_OK : LOOM_ERR_CUDA;
}

void Qwen4FlashModel::rollback_qsa_ple_meta(Qwen4SeqState& seq, int32_t start_pos, int32_t accepted_tokens,
                                            const std::vector<int32_t>& old_ple_prev, const int32_t* verify_tokens) {
  const int32_t max_g = (start_pos + accepted_tokens) / static_cast<int32_t>(cfg_.indexer_compress_ratio);
  for (auto& c : seq.qsa_caches) c.num_compressed_groups = std::min<int32_t>(c.num_compressed_groups, max_g);
  if (!cfg_.ple_layer_ids.empty()) {
    const size_t ctx_len = static_cast<size_t>(cfg_.ngram_size - 1u);
    std::vector<int32_t> hist = old_ple_prev;
    if (hist.size() != ctx_len) hist.assign(ctx_len, cfg_.eos_token_id);
    for (int32_t i = 0; i < accepted_tokens; ++i) hist.push_back(verify_tokens[i]);
    seq.ple_prev_tokens.assign(hist.end() - static_cast<std::ptrdiff_t>(ctx_len), hist.end());
  }
}

LoomStatus Qwen4FlashModel::run_draft_lm_head_f32out(const void* h_bf16, int32_t m, bool allow_nvfp4) {
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size), D = static_cast<int32_t>(cfg_.hidden_size);
  auto* out = static_cast<float*>(scratch_.logits_f32.ptr);
  if (allow_nvfp4 && mtp_.use_sm120_nvfp4_lm_head) {
    return (loom_cuda_nvfp4_gemv_f32out(stream_, h_bf16, mtp_.lm_head_nvfp4_w.ptr, mtp_.lm_head_nvfp4_sf.ptr,
                                        mtp_.lm_head_nvfp4_scale2, m, V, D, out,
                                        scratch_.nvfp4_lm_act_scratch.ptr) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
  }
  if (allow_nvfp4 && mtp_.use_nvfp4_lm_head) {
    return (loom_dev_nvfp4_linear_f32out(stream_, h_bf16, mtp_.lm_head_nvfp4_w.ptr, mtp_.lm_head_nvfp4_sf.ptr,
                                         mtp_.lm_head_nvfp4_scale2, m, V, D, out) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
  }
  return run_dense_linear_f32out(lm_head_, h_bf16, m, out);
}

void Qwen4FlashModel::log_spec_verify(const char* tag, int32_t start_pos, int32_t actual_k, int32_t max_k,
                                      float cum_prob, bool greedy, const int32_t* verify_toks,
                                      const int32_t* target_toks, const int32_t* accepted_toks,
                                      uint32_t accepted) const {
  if (max_k >= 0) {
    std::fprintf(stderr, "[Loom][Qwen4][%s] pos=%d k=%d/%d p_cum=%.2f draft=[", tag, start_pos, actual_k, max_k, cum_prob);
  } else {
    std::fprintf(stderr, "[Loom][Qwen4][%s] pos=%d k=%d draft=[", tag, start_pos, actual_k);
  }
  for (int32_t j = 0; j < actual_k; ++j) std::fprintf(stderr, "%s%d", j ? "," : "", verify_toks[j + 1]);
  const bool show_target = (greedy && target_toks != nullptr);
  std::fprintf(stderr, show_target ? "] target=[" : "] accepted=[");
  const int32_t n = show_target ? (actual_k + 1) : static_cast<int32_t>(accepted);
  const int32_t* arr = show_target ? target_toks : accepted_toks;
  for (int32_t j = 0; j < n; ++j) std::fprintf(stderr, "%s%d", j ? "," : "", arr[j]);
  std::fprintf(stderr, "] -> accepted=%u/%d\n", accepted, actual_k + 1);
}

const void* Qwen4FlashModel::select_next_fused_hc_norm(uint32_t next_layer, uint32_t end_layer,
                                                       bool allow_final) const {
  auto eligible_hc = [](const Qwen4HcWeights& hc) -> bool {
    if (!hc.hc_norm.ptr) return false;
    if (hc.down_and_inj.quant == Qwen4DenseQuant::kRowFP8) return (hc.down_and_inj.cols & 127) == 0;
    return hc.down_and_inj.quant == Qwen4DenseQuant::kBF16;
  };
  if (next_layer < end_layer) {
    const auto& nlg = layers_[next_layer];
    if (!nlg.ple && eligible_hc(nlg.attn_hc)) {
      return nlg.attn_hc.hc_norm.ptr;
    }
  } else if (allow_final && eligible_hc(final_hc_)) {
    return final_hc_.hc_norm.ptr;
  }
  return nullptr;
}

LoomStatus Qwen4FlashModel::stage_batch_spec_row(Qwen4SeqState& seq,
                                                 int32_t pos,
                                                 int32_t tok_in,
                                                 const void* new_h_ptr,
                                                 const void* dflash2_aux_row_ptr) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const size_t h_row_bytes = static_cast<size_t>(HCD) * 2ULL;

  if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.last_backbone_h.ptr != nullptr) {
    /* Check if a previous B=1 MTP step already prefetched MTP slot (pos - 1) for tok_in. */
    const bool already_prefetched =
        seq.batch_mtp_toks.empty() && seq.mtp_seq_len == pos &&
        (seq.mtp_has_prefetched_t1 && seq.mtp_prefetched_anchor == tok_in);
    if (!already_prefetched) {
      if (seq.batch_mtp_toks.empty() && seq.mtp_seq_len == pos &&
          seq.mtp_has_prefetched_t1 && pos > 0) {
        /* Caller supplied a different token than prefetched anchor: overwrite slot (pos - 1). */
        seq.mtp_seq_len = pos - 1;
        seq.mtp_qsa_cache.num_compressed_groups =
            std::min<int32_t>(seq.mtp_qsa_cache.num_compressed_groups, seq.mtp_seq_len / R);
      }
      const int32_t expected_mtp_len =
          seq.batch_mtp_toks.empty()
              ? seq.mtp_seq_len
              : (seq.batch_mtp_start_pos + static_cast<int32_t>(seq.batch_mtp_toks.size()));
      if (pos > 0 && seq.has_last_backbone_h && expected_mtp_len == pos - 1 &&
          static_cast<int32_t>(seq.batch_mtp_toks.size()) < Qwen4SeqState::kBatchSpecFlush) {
        if (!seq.batch_mtp_h.ptr) {
          (void)seq.batch_mtp_h.alloc(static_cast<size_t>(Qwen4SeqState::kBatchSpecFlush) * h_row_bytes,
                                      &vram_used_bytes_);
        }
        if (seq.batch_mtp_h.ptr) {
          if (seq.batch_mtp_toks.empty()) seq.batch_mtp_start_pos = pos - 1;
          const size_t slot = seq.batch_mtp_toks.size();
          if (loom_cuda_memcpy_d2d(stream_,
                                   static_cast<uint8_t*>(seq.batch_mtp_h.ptr) + slot * h_row_bytes,
                                   seq.last_backbone_h.ptr, h_row_bytes) != 0) {
            return LOOM_ERR_CUDA;
          }
          seq.batch_mtp_toks.push_back(tok_in);
        }
      }
    }
    if (loom_cuda_memcpy_d2d(stream_, seq.last_backbone_h.ptr, new_h_ptr, h_row_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    seq.has_last_backbone_h = true;
  } else {
    seq.has_last_backbone_h = false;
  }

  const size_t aux_row_bytes =
      (dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx && dflash2_aux_row_ptr != nullptr)
          ? (dflash2_.target_layer_ids.size() * static_cast<size_t>(D) * 2ULL)
          : 0ULL;
  if (aux_row_bytes > 0 && pos < dflash2_max_ctx_len_) {
    const int32_t expected_df_len =
        (seq.batch_dflash2_count == 0) ? seq.dflash2_ctx_len : (seq.batch_dflash2_start_pos + seq.batch_dflash2_count);
    if (expected_df_len == pos && seq.batch_dflash2_count < Qwen4SeqState::kBatchSpecFlush) {
      if (!seq.batch_dflash2_aux_h.ptr) {
        (void)seq.batch_dflash2_aux_h.alloc(
            static_cast<size_t>(Qwen4SeqState::kBatchSpecFlush) * aux_row_bytes, &vram_used_bytes_);
      }
      if (seq.batch_dflash2_aux_h.ptr) {
        if (seq.batch_dflash2_count == 0) seq.batch_dflash2_start_pos = pos;
        uint8_t* aux_dst =
            static_cast<uint8_t*>(seq.batch_dflash2_aux_h.ptr) +
            static_cast<size_t>(seq.batch_dflash2_count) * aux_row_bytes;
        if (loom_cuda_memcpy_d2d(stream_, aux_dst, dflash2_aux_row_ptr, aux_row_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
        seq.batch_dflash2_count += 1;
      }
    }
  }

  seq.mtp_has_prefetched_t1 = false;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::flush_batch_spec_sync(Qwen4SeqState& seq) {
  if (seq.batch_dflash2_count > 0) {
    if (dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx && seq.batch_dflash2_aux_h.ptr != nullptr &&
        seq.batch_dflash2_start_pos == seq.dflash2_ctx_len &&
        seq.batch_dflash2_start_pos + seq.batch_dflash2_count <= dflash2_max_ctx_len_) {
      LoomStatus st = wait_dflash2_commit_on_main_stream();
      if (st != LOOM_OK) return st;
      st = ensure_scratch(seq.batch_dflash2_count);
      if (st != LOOM_OK) return st;
      const int32_t aux_dim = static_cast<int32_t>(dflash2_.target_layer_ids.size()) *
                              static_cast<int32_t>(cfg_.hidden_size);
      const size_t bytes = static_cast<size_t>(seq.batch_dflash2_count) *
                           static_cast<size_t>(aux_dim) * 2ULL;
      if (loom_cuda_memcpy_d2d(stream_, scratch_.dflash2_aux_h.ptr,
                               seq.batch_dflash2_aux_h.ptr, bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
      st = dflash2_commit_context_kv(seq, seq.batch_dflash2_start_pos, seq.batch_dflash2_count,
                                     /*async_aux_stream=*/false);
      if (st != LOOM_OK) return st;
    }
    seq.batch_dflash2_count = 0;
  }
  if (!seq.batch_mtp_toks.empty()) {
    if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.batch_mtp_h.ptr != nullptr &&
        seq.batch_mtp_start_pos == seq.mtp_seq_len) {
      const int32_t n = static_cast<int32_t>(seq.batch_mtp_toks.size());
      LoomStatus st = run_mtp_step(seq, seq.batch_mtp_h.ptr, seq.batch_mtp_toks.data(),
                                   seq.batch_mtp_start_pos, n, /*emit_last_draft=*/false,
                                   nullptr, nullptr);
      if (st != LOOM_OK) return st;
    }
    seq.batch_mtp_toks.clear();
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::try_decode_verify_spec(Qwen4SeqState& seq, int32_t tok, uint32_t dk,
                                                   const LoomSamplingParams& sampling, uint32_t* out_acc,
                                                   int32_t* out_toks, LoomTokenLogprob* lp_slot,
                                                   bool* out_handled) {
  *out_handled = false;
  if (dk == 0u) return LOOM_OK;
  LoomStatus fst = flush_batch_spec_sync(seq);
  if (fst != LOOM_OK) return fst;
  if (dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx && seq.dflash2_ctx_len == seq.seq_len) {
    *out_handled = true;
    return decode_verify_dflash2(seq, tok, dk, sampling, out_acc, out_toks, lp_slot);
  }
  const bool mtp_ready = (seq.mtp_seq_len == seq.seq_len - 1) ||
                         (seq.mtp_has_prefetched_t1 && seq.mtp_seq_len == seq.seq_len &&
                          seq.mtp_prefetched_anchor == tok);
  if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.has_last_backbone_h && mtp_ready) {
    *out_handled = true;
    return decode_verify_mtp(seq, tok, dk, sampling, out_acc, out_toks, lp_slot);
  }
  return LOOM_OK;
}

}  // namespace loom
