#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>

namespace loom {

namespace {

inline LoomSamplingParams hy4_default_sampling() {
  LoomSamplingParams sp{};
  sp.temperature = 0.0f;
  sp.top_p = 1.0f;
  sp.top_k = 1;
  sp.seed = 0ULL;
  return sp;
}

}  // namespace

uint64_t Hy4FlashModel::ensure_seq_rng_seed(SeqState& seq, uint64_t seq_id) {
  if (seq.rng_seed == 0ULL) seq.rng_seed = sampling::make_seq_seed(seq_id);
  return seq.rng_seed;
}

int32_t Hy4FlashModel::pick_dummy_token(uint64_t seq_id, int32_t preferred) const {
  const int32_t V = std::max(1, cfg_.vocab_size);
  size_t num_words = 0;
  const uint64_t* mask = get_sequence_logit_mask(seq_id, &num_words);
  if (!mask || num_words == 0) return preferred;
  if (preferred >= 0 && preferred < V) {
    const size_t w = static_cast<size_t>(preferred) >> 6;
    const uint32_t b = static_cast<uint32_t>(preferred) & 63u;
    if (w < num_words && ((mask[w] >> b) & 1ULL) != 0ULL) {
      return preferred;
    }
  }
  /* Prefer first allowed printable non-whitespace token (>= 33) to avoid whitespace loops in dummy mode,
   * falling back to [0..33) if only control/whitespace bits are set. */
  int32_t fallback_tok = -1;
  for (size_t w = 0; w < num_words; ++w) {
    uint64_t bits = mask[w];
    if (bits == 0ULL) continue;
    for (uint32_t b = 0; b < 64u; ++b) {
      if (((bits >> b) & 1ULL) != 0ULL) {
        const int32_t tok = static_cast<int32_t>((w << 6) | b);
        if (tok >= V) continue;
        if (tok >= 33) return tok;
        if (fallback_tok < 0) fallback_tok = tok;
      }
    }
  }
  return (fallback_tok >= 0) ? fallback_tok : preferred;
}

void Hy4FlashModel::fill_dummy_logprob(int32_t chosen,
                                       const LoomSamplingParams& sp,
                                       LoomTokenLogprob* out_lp) const {
  if (!out_lp) return;
  const int32_t V = std::max(1, cfg_.vocab_size);
  out_lp->token_id = chosen;
  out_lp->logprob = -0.1f;
  const uint32_t n_top = std::min<uint32_t>(sp.top_logprobs, LOOM_MAX_TOP_LOGPROBS);
  out_lp->num_top_logprobs = n_top;
  for (uint32_t t = 0; t < n_top; ++t) {
    out_lp->top_logprobs[t].token_id = (t == 0) ? chosen : ((chosen + static_cast<int32_t>(t)) % V);
    out_lp->top_logprobs[t].logprob = -0.1f - 0.5f * static_cast<float>(t);
  }
}

LoomStatus Hy4FlashModel::sample_logits_row(SeqState& seq,
                                            uint64_t seq_id,
                                            const float* logits_dev_row,
                                            const LoomSamplingParams& sp,
                                            uint64_t step_seed,
                                            int32_t* out_tok,
                                            const int32_t* extra_tokens,
                                            size_t extra_len,
                                            LoomTokenLogprob* out_lp) {
  const int32_t V = cfg_.vocab_size;
  if (!logits_dev_row || !out_tok || V <= 0) return LOOM_ERR_INVALID_ARG;
  size_t mask_words = 0;
  const uint64_t* mask_ptr = get_sequence_logit_mask(seq_id, &mask_words);
  const bool has_mask = (mask_ptr != nullptr && mask_words > 0);
  const bool need_lp = (out_lp != nullptr) && sampling::want_logprobs(sp);
  const bool has_penalties = sampling::has_logit_penalties(sp);
  if (sp.temperature <= 0.0f && !has_penalties && !has_mask && !need_lp) {
    if (loom_cuda_argmax_f32(compute_stream_, logits_dev_row, 1, V,
                             static_cast<int32_t*>(scratch_.d_next_tok.ptr)) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_next_tok.as<void>(), scratch_.d_next_tok.ptr,
                             sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    *out_tok = scratch_.h_next_tok.as<int32_t>()[0];
    return LOOM_OK;
  }

  const uint64_t seq_seed = ensure_seq_rng_seed(seq, seq_id);
  const uint64_t rng_seed = sampling::derive_step_seed(sp, seq_seed, step_seed);
  const int32_t tk = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
  if (sp.temperature > 0.0f && !has_penalties && !has_mask && !need_lp && tk <= 64 &&
      scratch_.d_sample_topk_ids.ptr && scratch_.d_sample_topk_vals.ptr &&
      loom_dev_topk_f32(compute_stream_, logits_dev_row, 1, V, tk,
                        static_cast<int32_t*>(scratch_.d_sample_topk_ids.ptr),
                        static_cast<float*>(scratch_.d_sample_topk_vals.ptr)) == 0) {
    if (loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_sample_topk_ids.as<void>(),
                             scratch_.d_sample_topk_ids.ptr, static_cast<size_t>(tk) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_sample_topk_vals.as<void>(),
                             scratch_.d_sample_topk_vals.ptr, static_cast<size_t>(tk) * sizeof(float)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    *out_tok = sampling::sample_from_sorted_topk(
        scratch_.h_sample_topk_ids.as<int32_t>(), scratch_.h_sample_topk_vals.as<float>(), tk, sp, rng_seed);
    return LOOM_OK;
  }

  scratch_.h_logits.ensure(static_cast<size_t>(V) * sizeof(float));
  float* hl = scratch_.h_logits.as<float>();
  if (loom_cuda_memcpy_d2h(compute_stream_, hl, logits_dev_row, static_cast<size_t>(V) * sizeof(float)) != 0 ||
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  bool all_masked = false;
  const int32_t tok = sampling::sample_from_logits_row(
      hl, V, sp, rng_seed, seq.token_history.data(), seq.token_history.size(),
      extra_tokens, extra_len, sampler_ws_, mask_ptr, mask_words, need_lp ? out_lp : nullptr, &all_masked);
  if (all_masked || tok < 0) return LOOM_ERR_INVALID_ARG;
  *out_tok = tok;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::verify_spec_linear_sampled(SeqState& seq,
                                                     uint64_t seq_id,
                                                     int32_t head_row_offset,
                                                     int32_t K,
                                                     const int32_t* verify_toks,
                                                     const LoomSamplingParams& sp,
                                                     int32_t base_pos,
                                                     uint32_t* out_accepted,
                                                     int32_t* out_tokens,
                                                     LoomTokenLogprob* out_logprobs) {
  const int32_t V = cfg_.vocab_size;
  const int32_t T_rows = K + 1;
  const int32_t tk = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
  const bool has_penalties = sampling::has_logit_penalties(sp);
  const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sp);
  const float* base_logits =
      static_cast<const float*>(scratch_.d_logits.ptr) + static_cast<size_t>(head_row_offset) * static_cast<size_t>(V);

  const bool use_gpu_topk = (sp.temperature > 0.0f && !has_penalties && !need_lp && tk <= 64 &&
                             T_rows <= scratch_.head_cap_t &&
                             scratch_.d_sample_topk_ids.ptr && scratch_.d_sample_topk_vals.ptr);
  const int32_t* all_ids = nullptr;
  const float* all_vals = nullptr;
  const float* all_logits = nullptr;
  if (use_gpu_topk &&
      loom_dev_topk_f32(compute_stream_, base_logits, T_rows, V, tk,
                        static_cast<int32_t*>(scratch_.d_sample_topk_ids.ptr),
                        static_cast<float*>(scratch_.d_sample_topk_vals.ptr)) == 0) {
    const size_t id_bytes = static_cast<size_t>(T_rows) * static_cast<size_t>(tk) * sizeof(int32_t);
    const size_t val_bytes = static_cast<size_t>(T_rows) * static_cast<size_t>(tk) * sizeof(float);
    if (loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_sample_topk_ids.as<void>(),
                             scratch_.d_sample_topk_ids.ptr, id_bytes) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_sample_topk_vals.as<void>(),
                             scratch_.d_sample_topk_vals.ptr, val_bytes) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    all_ids = scratch_.h_sample_topk_ids.as<int32_t>();
    all_vals = scratch_.h_sample_topk_vals.as<float>();
  } else {
    /* Single pinned D2H of T_rows * V logits + lazy per-accepted-row O(V) sampling (skips rejected rows!). */
    const size_t total_bytes = static_cast<size_t>(T_rows) * static_cast<size_t>(V) * sizeof(float);
    scratch_.h_logits.ensure(total_bytes);
    if (loom_cuda_memcpy_d2h(compute_stream_, scratch_.h_logits.as<void>(), base_logits, total_bytes) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    all_logits = scratch_.h_logits.as<float>();
  }

  const uint64_t seq_seed = ensure_seq_rng_seed(seq, seq_id);
  *out_accepted = sampling::verify_spec_rows(
      all_logits, all_ids, all_vals, all_ids ? tk : 0, V, sp, seq_seed, base_pos, K,
      verify_toks, seq.token_history.data(), seq.token_history.size(), out_tokens, sampler_ws_,
      need_lp ? out_logprobs : nullptr);
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::prefill_chunk(const LoomPrefillBatchDesc& batch,
                         const LoomSamplingParams& sampling,
                         int32_t* out_first_tokens) {
  return prefill_chunk_ex(batch, sampling, out_first_tokens, nullptr);
}

LoomStatus Hy4FlashModel::prefill_chunk_ex(const LoomPrefillBatchDesc& batch,
                                           const LoomSamplingParams& sampling,
                                           int32_t* out_first_tokens,
                                           LoomTokenLogprob* out_first_logprobs) {
  if (!out_first_tokens) return LOOM_ERR_INVALID_ARG;
  if (dummy_weights_) {
    if (!batch.seq_ids || !batch.cu_seqlens || !batch.pos_offsets ||
        (batch.total_tokens > 0 && !batch.token_ids)) {
      return LOOM_ERR_INVALID_ARG;
    }
    /* Pass 1: strictly validate ALL sequences before mutating ANY sequence. */
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint64_t sid = batch.seq_ids[i];
      auto it = seqs_.find(sid);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      const uint32_t t0 = batch.cu_seqlens[i];
      const uint32_t t1 = batch.cu_seqlens[i + 1];
      if (t1 < t0 || t1 > batch.total_tokens) return LOOM_ERR_INVALID_ARG;
      const uint32_t pos0 = batch.pos_offsets[i];
      if (pos0 != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
      if (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t1 - t0) >
          static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
    /* Optional deterministic test-only fault injection (dummy weights ONLY; zero real-weight cost). */
    const std::string fi_str = runtime::env_string("LOOM_TEST_FAULT_INJECT");
    const char* fi = fi_str.empty() ? nullptr : fi_str.c_str();
    if (fi) {
      if (std::strcmp(fi, "pre_commit_oom") == 0) return LOOM_ERR_OOM_VRAM;
      if (std::strcmp(fi, "pre_commit_capacity") == 0) return LOOM_ERR_CAPACITY;
      if (std::strcmp(fi, "post_mutation_corrupt") == 0 && batch.num_seqs > 0u) {
        seqs_.at(batch.seq_ids[0]).corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
    }
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint32_t t0 = batch.cu_seqlens[i];
      const uint32_t t1 = batch.cu_seqlens[i + 1];
      if (t1 > t0) {
        reserve_token_history(seqs_.at(batch.seq_ids[i]).token_history, static_cast<size_t>(t1 - t0));
      }
    }
    const bool need_lp = (out_first_logprobs != nullptr) && sampling::want_logprobs(sampling);
    const bool inject_subchunk2_fail = (fi && std::strcmp(fi, "prefill_second_subchunk_fail") == 0);
    const bool inject_subchunk2_oom = (fi && std::strcmp(fi, "prefill_second_subchunk_throw_bad_alloc") == 0);
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint64_t sid = batch.seq_ids[i];
      SeqState& seq = seqs_.at(sid);
      const uint32_t t0 = batch.cu_seqlens[i];
      const uint32_t t1 = batch.cu_seqlens[i + 1];
      const int32_t num_tokens = static_cast<int32_t>(t1 - t0);
      const int32_t pos0 = static_cast<int32_t>(batch.pos_offsets[i]);
      if (num_tokens > 0) {
        /* Multi-subchunk monotonic-latch path (mirrors real prefill_chunk_ex loop verbatim). */
        const int32_t dummy_sub = ((inject_subchunk2_fail || inject_subchunk2_oom) && num_tokens >= 2)
                                      ? (num_tokens / 2)
                                      : num_tokens;
        bool any_mutated = false;
        auto poison_seq = [&]() noexcept { seq.corrupt = true; };
        LoomStatus seq_st = run_post_mutation_guarded(this, any_mutated, poison_seq, [&]() -> LoomStatus {
          for (int32_t off = 0; off < num_tokens;) {
            const int32_t n = std::min(dummy_sub, num_tokens - off);
            if (off > 0) {
              if (inject_subchunk2_fail) {
                /* Simulate a pre-write error entering sub-chunk >= 2 after sub-chunk 0 already mutated! */
                if (any_mutated) {
                  seq.corrupt = true;
                  return LOOM_ERR_SEQ_CORRUPT;
                }
                return LOOM_ERR_OOM_VRAM;
              }
              if (inject_subchunk2_oom) {
                throw std::bad_alloc();
              }
            }
            any_mutated = true;
            seq.token_history.insert(seq.token_history.end(),
                                     batch.token_ids + t0 + off,
                                     batch.token_ids + t0 + off + n);
            seq.kv_len = pos0 + off + n;
            off += n;
          }
          any_mutated = false;
          return LOOM_OK;
        });
        if (seq_st != LOOM_OK) return seq_st;
      }
      const int32_t tok = pick_dummy_token(sid, 42);
      out_first_tokens[i] = tok;
      if (need_lp) {
        fill_dummy_logprob(tok, sampling, &out_first_logprobs[i]);
      }
      if (!suppress_prefill_publish_) {
        publish_seq_prefix_blocks(seq);
      }
    }
    return LOOM_OK;
  }
  if (!batch.seq_ids || !batch.cu_seqlens || !batch.pos_offsets || !batch.token_ids) {
    return LOOM_ERR_INVALID_ARG;
  }
  /* Pre-validate ALL sequences before mutating ANY sequence (transactional contract). */
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    const uint64_t seq_id = batch.seq_ids[s];
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    const uint32_t t0 = batch.cu_seqlens[s];
    const uint32_t t1 = batch.cu_seqlens[s + 1];
    if (t1 < t0 || t1 > batch.total_tokens) return LOOM_ERR_INVALID_ARG;
    const uint32_t pos0 = batch.pos_offsets[s];
    if (pos0 != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
    if (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t1 - t0) >
        static_cast<uint64_t>(caps_.max_context_len)) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  drain_pending_promote();

  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    const uint64_t seq_id = batch.seq_ids[s];
    const uint32_t t0 = batch.cu_seqlens[s];
    const uint32_t t1 = batch.cu_seqlens[s + 1];
    const int32_t num_tokens = static_cast<int32_t>(t1 - t0);
    if (num_tokens == 0) {
      out_first_tokens[s] = 0;
      continue;
    }
    const int32_t pos0 = static_cast<int32_t>(batch.pos_offsets[s]);
    SeqState& seq = seqs_.at(seq_id);
    const int32_t* toks = batch.token_ids + t0;
    /* M15 Loom Shuttle Layer-Major Multi-Chunk Prefill: stream each layer's 512 NVFP4 experts ONCE! */
    const int32_t end_pos_est = pos0 + num_tokens;
    const int32_t adaptive_sub =
        (end_pos_est > 524288) ? 128 : ((end_pos_est > 262144) ? 256 : ((end_pos_est > 65536) ? 512 : 1024));
    const int32_t max_sub = (use_lowbit_kv_ && cfg_.sliding_window > 0)
                                ? adaptive_sub
                                : std::min<int32_t>(num_tokens, adaptive_sub);
    const bool lm_disabled = (layer_major_prefill_ == "0");
    const bool lm_force_full = (layer_major_prefill_ == "full");
    const bool use_layer_major = !lm_disabled && use_lowbit_kv_ && cfg_.sliding_window > 0 && num_tokens > max_sub;

    const int32_t swa_cap_est = std::max<int32_t>(1024, cfg_.sliding_window + 1024);
    const uint64_t l1_b = shuttle_.hw().l1_budget_bytes;
    const int32_t max_full_sup = (l1_b > 0 && l1_b <= 10ULL * 1024 * 1024 * 1024) ? 4096 : 16384;
    const int32_t chunk_max = use_layer_major
                                  ? ((lm_force_full || shuttle_.is_experts_l3_tiered() || !prefix_cache_.initialized())
                                         ? max_full_sup
                                         : swa_cap_est)
                                  : max_sub;
    /* Pre-reserve HiSparse MXFP8 Host KV + MXFP4 Group Keys ONCE up front (adding +2048 decode headroom for
     * long-context >=16K prompts, capped at max_context_len) to eliminate prefill & Decode Token-1 reallocs
     * without inflating short-prompt (<16K) KV reservations or triggering unnecessary Elastic L1 Reclaim! */
    const int32_t decode_headroom = (pos0 + num_tokens >= 16384) ? 2048 : 0;
    const int32_t reserve_len = std::min<int32_t>(
        static_cast<int32_t>(caps_.max_context_len), pos0 + num_tokens + decode_headroom);
    if (LoomStatus kv_st = ensure_seq_kv(seq, reserve_len, max_sub); kv_st != LOOM_OK) return kv_st;
    reserve_token_history(seq.token_history, static_cast<size_t>(num_tokens));
    /* Strictly monotonic across ALL sub-chunks of this sequence: once sub-chunk 0 mutates KV/state,
     * ANY failure or exception entering sub-chunk >= 2 MUST poison seq.corrupt (LOOM_ERR_SEQ_CORRUPT)! */
    bool any_mutated = false;
    auto poison_seq = [&]() noexcept { seq.corrupt = true; };
    LoomStatus seq_st = run_post_mutation_guarded(this, any_mutated, poison_seq, [&]() -> LoomStatus {
      for (int32_t off = 0; off < num_tokens;) {
        const int32_t n = std::min(chunk_max, num_tokens - off);
        const bool is_last = (off + n == num_tokens);
        int32_t tmp_pred = 0;
        const bool ran_lm = (use_layer_major && n > max_sub);
        if (ran_lm || off > 0) any_mutated = true;
        LoomStatus st = ran_lm
                            ? forward_seq_prefill_layer_major(seq, toks + off, n, pos0 + off, &tmp_pred)
                            : forward_seq_multi(seq, toks + off, n, pos0 + off,
                                                /*emit_all_positions=*/false, &tmp_pred,
                                                /*defer_promote=*/false, /*is_prefill=*/true,
                                                nullptr, nullptr, 0ULL, &any_mutated);
        if (st != LOOM_OK) {
          if (any_mutated || ran_lm || off > 0) {
            seq.corrupt = true;
            return LOOM_ERR_SEQ_CORRUPT;
          }
          return st;
        }
        any_mutated = true;
        if (is_last) {
          const bool need_lp = (out_first_logprobs != nullptr) && sampling::want_logprobs(sampling);
          const int32_t new_kv_len = pos0 + off + n;
          if (sampling.temperature > 0.0f || sampling::has_logit_penalties(sampling) || need_lp ||
              has_sequence_logit_mask(seq_id)) {
            if ((st = sample_logits_row(seq, seq_id, static_cast<const float*>(scratch_.d_logits.ptr),
                                        sampling, static_cast<uint64_t>(new_kv_len), &tmp_pred,
                                        ran_lm ? nullptr : (toks + off), ran_lm ? 0u : static_cast<size_t>(n),
                                        need_lp ? &out_first_logprobs[s] : nullptr)) != LOOM_OK) {
              seq.corrupt = true;
              return LOOM_ERR_SEQ_CORRUPT;
            }
          }
          if ((st = save_seq_dfly_state(seq, /*source_head_row=*/0, /*source_topk_row=*/0)) != LOOM_OK) {
            seq.corrupt = true;
            return LOOM_ERR_SEQ_CORRUPT;
          }
        }
        if (!ran_lm) {
          seq.kv_len = pos0 + off + n;
          seq.token_history.insert(seq.token_history.end(), toks + off, toks + off + n);
        }
        if (is_last) {
          out_first_tokens[s] = tmp_pred;
        }
        if (use_lowbit_kv_ || (!suppress_prefill_publish_ && is_last)) {
          publish_seq_prefix_blocks(seq);
        }
        off += n;
      }
      any_mutated = false;
      return LOOM_OK;
    });
    if (seq_st != LOOM_OK) return seq_st;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::decode_verify(const LoomDecodeBatchDesc& batch,
                         LoomStepOutput* out_tokens) {
  if (!out_tokens || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }
  const uint32_t stride = caps_.max_draft_k + 1;
  if (dummy_weights_) {
    if (!batch.seq_ids || !batch.last_token_ids) return LOOM_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      auto it = seqs_.find(batch.seq_ids[i]);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    }
    if (const std::string fi = runtime::env_string("LOOM_TEST_FAULT_INJECT"); !fi.empty()) {
      if (fi == "pre_commit_oom") return LOOM_ERR_OOM_VRAM;
      if (fi == "pre_commit_capacity") return LOOM_ERR_CAPACITY;
      if (fi == "post_mutation_corrupt" && batch.num_seqs > 0u) {
        seqs_.at(batch.seq_ids[0]).corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
    }
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint64_t sid = batch.seq_ids[i];
      SeqState& seq = seqs_.at(sid);
      const bool has_mask = has_sequence_logit_mask(sid);
      const uint32_t req_k = has_mask ? 0u : (batch.draft_k ? batch.draft_k[i] : 0u);
      const uint32_t k = std::min(req_k, caps_.max_draft_k);
      const LoomSamplingParams sp = batch.sampling ? batch.sampling[i] : hy4_default_sampling();
      const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(sp);
      out_tokens->accepted_counts[i] = k + 1;
      for (uint32_t j = 0; j <= k; ++j) {
        const int32_t pref = batch.last_token_ids[i] + 1 + static_cast<int32_t>(j);
        const int32_t tok = pick_dummy_token(sid, pref);
        out_tokens->accepted_tokens[i * stride + j] = tok;
        if (need_lp) {
          fill_dummy_logprob(tok, sp, &out_tokens->token_logprobs[i * stride + j]);
        }
      }
      seq.kv_len += static_cast<int32_t>(k + 1);
    }
    return LOOM_OK;
  }
  if (!batch.seq_ids || !batch.last_token_ids) return LOOM_ERR_INVALID_ARG;
  if (batch.num_seqs >= 2) {
    std::vector<LoomUnifiedSeqDesc> useqs(batch.num_seqs);
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      auto it = seqs_.find(batch.seq_ids[i]);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      useqs[i].seq_id = batch.seq_ids[i];
      useqs[i].token_offset = i;
      useqs[i].num_tokens = 1;
      useqs[i].pos_offset = static_cast<uint32_t>(it->second.kv_len);
      useqs[i].draft_k = batch.draft_k ? batch.draft_k[i] : 0u;
      useqs[i].is_prefill_chunk = false;
      useqs[i].emit_next_token = true;
      useqs[i].sampling = batch.sampling ? batch.sampling[i] : hy4_default_sampling();
    }
    LoomUnifiedBatchDesc udesc{};
    udesc.num_seqs = batch.num_seqs;
    udesc.seqs = useqs.data();
    udesc.total_input_tokens = batch.num_seqs;
    udesc.token_ids = batch.last_token_ids;
    return step_unified(udesc, out_tokens);
  }

  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    SeqState& seq = it->second;
    if (seq.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    const int32_t last_tok = batch.last_token_ids[s];
    const bool has_mask = has_sequence_logit_mask(batch.seq_ids[s]);
    const uint32_t req_k = has_mask ? 0u : (batch.draft_k ? batch.draft_k[s] : 0u);
    const LoomSamplingParams sp = batch.sampling ? batch.sampling[s] : hy4_default_sampling();
    const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(sp);
    const bool fast_gpu_greedy =
        (sp.temperature <= 0.0f) && !sampling::has_logit_penalties(sp) && !has_mask && !need_lp;

    if (seq.kv_len < 0 || static_cast<int64_t>(seq.kv_len) + 1 > static_cast<int64_t>(caps_.max_context_len)) {
      return LOOM_ERR_INVALID_ARG;
    }
    const uint32_t max_k_by_ctx = static_cast<uint32_t>(
        std::max<int64_t>(0, static_cast<int64_t>(caps_.max_context_len) - static_cast<int64_t>(seq.kv_len) - 1));
    const uint32_t eff_req_k = std::min<uint32_t>(req_k, max_k_by_ctx);

    if (eff_req_k == 0 || !dfly_drafter_.loaded() || !seq.has_last_target_hidden) {
      reserve_token_history(seq.token_history, 1u);
      int32_t next_tok = 0;
      bool mutated = false;
      auto poison_seq = [&]() noexcept { seq.corrupt = true; };
      LoomStatus dec_st = run_post_mutation_guarded(this, mutated, poison_seq, [&]() -> LoomStatus {
        LoomStatus st = forward_seq_multi(seq, &last_tok, 1, seq.kv_len, /*emit_all_positions=*/true,
                                          &next_tok, /*defer_promote=*/false, /*is_prefill=*/false,
                                          nullptr, nullptr, 0ULL, &mutated);
        if (st != LOOM_OK) {
          if (mutated) {
            seq.corrupt = true;
            return LOOM_ERR_SEQ_CORRUPT;
          }
          return st;
        }
        mutated = true;
        if (!fast_gpu_greedy) {
          if ((st = sample_logits_row(seq, batch.seq_ids[s], static_cast<const float*>(scratch_.d_logits.ptr),
                                      sp, static_cast<uint64_t>(seq.kv_len + 1), &next_tok,
                                      &last_tok, 1,
                                      need_lp ? (out_tokens->token_logprobs + s * stride) : nullptr)) != LOOM_OK) {
            seq.corrupt = true;
            return LOOM_ERR_SEQ_CORRUPT;
          }
        }
        if ((st = save_seq_dfly_state(seq, /*source_head_row=*/0, /*source_topk_row=*/0)) != LOOM_OK) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        seq.kv_len += 1;
        seq.token_history.push_back(last_tok);
        out_tokens->accepted_tokens[s * stride] = next_tok;
        out_tokens->accepted_counts[s] = 1;
        mutated = false;
        return LOOM_OK;
      });
      if (dec_st != LOOM_OK) return dec_st;
      continue;
    }

    /* === M4a/M5/M6/M10/M12 DFly2 Speculative Decoding (Dynamic Tree + Confidence-Gated K*) === */
    const int32_t raw_k_max = (conf_adaptive_k_enabled_ && eff_req_k > 0)
                                  ? dfly_drafter_.max_draft_k()
                                  : std::min<int32_t>(static_cast<int32_t>(eff_req_k), dfly_drafter_.max_draft_k());
    const int32_t K_max = std::min<int32_t>(raw_k_max, static_cast<int32_t>(max_k_by_ctx));
    int32_t K_draft = K_max;
    if (adaptive_k_enabled_ && !conf_adaptive_k_enabled_ && K_max >= 3) {
      /* Legacy reactive Adaptive K (used only when LOOM_CONF_ADAPTIVE_K=0). */
      if (seq.dyn_draft_k <= 0 || seq.dyn_draft_k > K_max || K_max > seq.last_req_k) {
        seq.dyn_draft_k = K_max;
      }
      K_draft = std::clamp(seq.dyn_draft_k, 2, K_max);
    }
    seq.last_req_k = K_max;
    const int32_t base_kv_len = seq.kv_len;

    /* 1. Prepare optional sparse history snapshots for long-context DFly2 attention. */
    const int32_t n_dfly = dfly_drafter_.num_layers();
    std::vector<const int32_t*> sparse_hist_ptrs(static_cast<size_t>(n_dfly), nullptr);
    if (seq.dfly_hist_topk_valid && static_cast<int32_t>(seq.dfly_hist_topk.size()) == n_dfly) {
      for (int32_t di = 0; di < n_dfly; ++di) {
        sparse_hist_ptrs[static_cast<size_t>(di)] =
            static_cast<const int32_t*>(seq.dfly_hist_topk[static_cast<size_t>(di)].ptr);
      }
    }

    /* Check whether all DSA layers stay in dense mode for this step (enables multi-branch tree!). */
    bool any_dsa_sparse = false;
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (!layers_[l].is_swa && l < seq.hisparse.size() && seq.hisparse[l].initialized()) {
        if (seq.hisparse[l].should_use_sparse(base_kv_len + 8)) {
          any_dsa_sparse = true;
          break;
        }
      }
    }
    const bool use_tree_drafter =
        fast_gpu_greedy && tree_spec_enabled_ && adaptive_k_enabled_ && conf_adaptive_k_enabled_ &&
        use_lowbit_kv_ && K_draft >= 2 && K_draft <= 5 &&
        (static_cast<int64_t>(base_kv_len) + 8 <= static_cast<int64_t>(caps_.max_context_len));

    /* 2. Pre-touch Token 0's Layer-1 Engram NVMe pages asynchronously (~2.9 ms early!) before DFly2 drafts. */
    if (engram_prefetcher_.active()) {
      int32_t lookback[8];
      const int32_t lb_n = std::min<int32_t>(cfg_.engram_max_ngram_size - 1, 8);
      fill_engram_lookback(seq, base_kv_len, lookback, lb_n);
      engram_prefetcher_.pretouch_anchor_token(last_tok, base_kv_len, lookback, lb_n);
    }

    /* 2b. Run DFly2 5-layer drafter purely on GPU (Tree or Linear CUDA Graph) + build verify plan. */
    float p0_display = 0.0f;
    double draft_ms = 0.0;
    speculative::SpecVerifyPlan plan{};

    if (use_tree_drafter) {
      blocks::DFly2TreeCandidates tree_cands{};
      const uint64_t t_d0 = pal::monotonic_ns();
      LoomStatus st = dfly_drafter_.draft_tree(
          compute_stream_, base_kv_len, last_tok,
          seq.last_target_hidden.ptr, embed_tokens_dev(), static_cast<const float*>(lm_head_.ptr),
          seq.hisparse, sparse_hist_ptrs, K_draft, tree_cands,
          lm_head_bf16_.ptr,
          lm_head_fp8_.is_fp8() ? lm_head_fp8_.fp8.ptr : nullptr,
          lm_head_fp8_.is_fp8() ? static_cast<const float*>(lm_head_fp8_.fp8_scales.ptr) : nullptr);
      if (st != LOOM_OK) return st;
      draft_ms = static_cast<double>(pal::monotonic_ns() - t_d0) / 1e6;
      p0_display = (tree_cands.num_cands > 0) ? tree_cands.probs[0] : 0.0f;
      plan = speculative::build_tree_verify_plan(last_tok, base_kv_len, K_draft, draft_ms,
                                                 any_dsa_sparse, tree_cands, verify_cost_model_);
    } else {
      std::vector<int32_t> draft_toks(static_cast<size_t>(K_draft), 0);
      std::vector<float> draft_probs(static_cast<size_t>(K_draft), 1.0f);
      const uint64_t t_d0 = pal::monotonic_ns();
      LoomStatus st = dfly_drafter_.draft_tokens(
          compute_stream_, base_kv_len, last_tok,
          seq.last_target_hidden.ptr, embed_tokens_dev(), static_cast<const float*>(lm_head_.ptr),
          seq.hisparse, sparse_hist_ptrs, K_draft, draft_toks.data(),
          lm_head_bf16_.ptr,
          lm_head_fp8_.is_fp8() ? lm_head_fp8_.fp8.ptr : nullptr,
          lm_head_fp8_.is_fp8() ? static_cast<const float*>(lm_head_fp8_.fp8_scales.ptr) : nullptr,
          draft_probs.data());
      if (st != LOOM_OK) return st;
      draft_ms = static_cast<double>(pal::monotonic_ns() - t_d0) / 1e6;
      p0_display = (K_draft > 0) ? draft_probs[0] : 0.0f;
      plan = speculative::build_linear_verify_plan(
          last_tok, K_draft, draft_ms, adaptive_k_enabled_ && conf_adaptive_k_enabled_,
          draft_toks.data(), draft_probs.data(), verify_cost_model_);
    }

    const int32_t T_verify = plan.T_verify;
    const int32_t K = plan.K;
    const double pred_matched = plan.pred_matched;
    const uint64_t tree_mask = plan.tree_mask;
    const auto& verify_toks = plan.verify_toks;
    const auto& verify_pos = plan.verify_pos;
    const auto& verify_parents = plan.verify_parents;

    /* 3. Target Verification Forward Pass (Linear OR Tree-Masked CUDA Graph!). */
    if (base_kv_len < 0 ||
        static_cast<int64_t>(base_kv_len) + static_cast<int64_t>(T_verify) >
            static_cast<int64_t>(caps_.max_context_len)) {
      return LOOM_ERR_INVALID_ARG;
    }
    /* Pre-reserve token_history AND ALL post-verify staging buffers BEFORE irreversible forward_seq_multi! */
    reserve_token_history(seq.token_history, static_cast<size_t>(T_verify));
    std::vector<int32_t> target_preds(static_cast<size_t>(T_verify), 0);
    std::vector<int32_t> acc_path;
    acc_path.reserve(static_cast<size_t>(T_verify));
    std::vector<int32_t> local_acc_toks(stride, 0);
    uint32_t accepted = 0u;
    double verify_ms = 0.0;
    double rb_ms = 0.0;
    bool mutated = false;
    auto poison_seq = [&]() noexcept { seq.corrupt = true; };
    LoomStatus spec_st = run_post_mutation_guarded(this, mutated, poison_seq, [&]() -> LoomStatus {
      const uint64_t t_v0 = pal::monotonic_ns();
      LoomStatus st = forward_seq_multi(
          seq, verify_toks.data(), T_verify, base_kv_len, /*emit_all_positions=*/true,
          target_preds.data(), /*defer_promote=*/true, /*is_prefill=*/false,
          (tree_mask != 0ULL) ? verify_pos.data() : nullptr,
          (tree_mask != 0ULL) ? verify_parents.data() : nullptr,
          tree_mask, &mutated);
      if (st != LOOM_OK) {
        if (mutated) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        return st;
      }
      mutated = true;
      verify_ms = static_cast<double>(pal::monotonic_ns() - t_v0) / 1e6;

      /* 4. Exact Verification: stage accepted tokens locally; NEVER publish accepted_counts or seq.kv_len
       *    until all post-verify state commits/compactions/rollbacks succeed! */
      if (fast_gpu_greedy) {
        const auto verify_out = speculative::walk_verified_path(
            plan, target_preds.data(), local_acc_toks.data());
        accepted = verify_out.accepted;
        acc_path.assign(verify_out.acc_path.begin(), verify_out.acc_path.end());
        tree_spec_branch_hits_ += verify_out.branch_hits;
      } else {
        st = verify_spec_linear_sampled(seq, batch.seq_ids[s], /*head_row_offset=*/0, K,
                                        verify_toks.data(), sp, base_kv_len,
                                        &accepted, local_acc_toks.data(),
                                        need_lp ? (out_tokens->token_logprobs + s * stride) : nullptr);
        if (st != LOOM_OK) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        acc_path.clear();
        for (uint32_t j = 0; j < accepted; ++j) acc_path.push_back(static_cast<int32_t>(j));
      }

      /* 5. Transactional Commit / In-Place Tree Compaction / Rollback (0-ULP Exact!). */
      const int32_t commit_len = base_kv_len + static_cast<int32_t>(accepted);
      const int32_t source_row = acc_path.back();

      const uint64_t t_rb0 = profile_enabled_ ? pal::monotonic_ns() : 0;
      if ((st = save_seq_dfly_state(seq, source_row, source_row)) != LOOM_OK) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }

      if (tree_mask != 0ULL) {
        const size_t swa_row_bytes = loom_mxfp8_kv_row_bytes(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim);
        for (uint32_t l = 0; l < active_num_layers_; ++l) {
          const Hy4LayerGpu& lg = layers_[l];
          if (lg.is_swa) {
            if (use_lowbit_kv_ && l < seq.swa_kv_mxfp8.size() && seq.swa_kv_mxfp8[l].ptr) {
              auto* swa_base = static_cast<uint8_t*>(seq.swa_kv_mxfp8[l].ptr);
              for (int32_t m = 1; m < static_cast<int32_t>(accepted); ++m) {
                const int32_t src_idx = acc_path[static_cast<size_t>(m)];
                if (src_idx == m) continue;
                const int32_t src_slot = (seq.swa_ring_cap > 0) ? ((base_kv_len + src_idx) % seq.swa_ring_cap)
                                                                : (base_kv_len + src_idx);
                const int32_t dst_slot = (seq.swa_ring_cap > 0) ? ((base_kv_len + m) % seq.swa_ring_cap)
                                                                : (base_kv_len + m);
                if (loom_cuda_memcpy_d2d(compute_stream_,
                                         swa_base + static_cast<size_t>(dst_slot) * swa_row_bytes,
                                         swa_base + static_cast<size_t>(src_slot) * swa_row_bytes,
                                         swa_row_bytes) != 0) {
                  seq.corrupt = true;
                  return LOOM_ERR_SEQ_CORRUPT;
                }
              }
            }
          } else if (l < seq.hisparse.size() && seq.hisparse[l].initialized()) {
            auto& hpool = seq.hisparse[l];
            if (!hpool.compact_tree_rows(compute_stream_, base_kv_len, acc_path.data(),
                                         static_cast<int32_t>(accepted), T_verify,
                                         /*indexer_deferred=*/lg.indexer.present)) {
              seq.corrupt = true;
              return LOOM_ERR_SEQ_CORRUPT;
            }
            if (lg.indexer.present && l < scratch_.d_tree_idx_tok_k.size() && scratch_.d_tree_idx_tok_k[l].ptr) {
              const auto layer_lease = shuttle_.acquire_layer(l, compute_stream_, copy_stream_);
              if (!layer_lease.ok) {
                seq.corrupt = true;
                return LOOM_ERR_SEQ_CORRUPT;
              }
              if (layer_lease.rebound) bind_layer_blob(l, layer_lease.l1_ptr);
              LayerLeaseGuard g{&shuttle_, layer_lease, compute_stream_};

              auto* tk_base = static_cast<uint8_t*>(scratch_.d_tree_idx_tok_k[l].ptr);
              constexpr size_t kTkRowBytes = 128ULL * 2ULL;
              for (int32_t m = 1; m < static_cast<int32_t>(accepted); ++m) {
                const int32_t src_idx = acc_path[static_cast<size_t>(m)];
                if (src_idx == m) continue;
                if (loom_cuda_memcpy_d2d(compute_stream_,
                                         tk_base + static_cast<size_t>(m) * kTkRowBytes,
                                         tk_base + static_cast<size_t>(src_idx) * kTkRowBytes,
                                         kTkRowBytes) != 0) {
                  seq.corrupt = true;
                  return LOOM_ERR_SEQ_CORRUPT;
                }
              }
              const auto iv = layers_[l].indexer.view();
              if (!hpool.update_indexer_groups(compute_stream_, base_kv_len, static_cast<int32_t>(accepted),
                                               tk_base, iv, cfg_.rms_norm_eps, layers_[l].rope_theta,
                                               scratch_.d_idx_raw_groups.ptr, scratch_.d_idx_grp_pos.ptr)) {
                seq.corrupt = true;
                return LOOM_ERR_SEQ_CORRUPT;
              }
            }
          }
        }
      } else if (commit_len < base_kv_len + T_verify) {
        for (uint32_t l = 0; l < active_num_layers_; ++l) {
          if (!layers_[l].is_swa && l < seq.hisparse.size() && seq.hisparse[l].initialized()) {
            if (!seq.hisparse[l].rollback_to(compute_stream_, commit_len)) {
              seq.corrupt = true;
              return LOOM_ERR_SEQ_CORRUPT;
            }
          }
        }
      }
      /* Same compute_stream_ FIFO orders commit/compaction before next DFly2 draft -> 0 WDDM sync tax! */
      rb_ms = profile_enabled_ ? (static_cast<double>(pal::monotonic_ns() - t_rb0) / 1e6) : 0.0;

      /* Commit metadata & publish outputs ONLY after all fallible commit/rollback ops succeeded! */
      seq.kv_len = commit_len;
      for (int32_t idx : acc_path) {
        seq.token_history.push_back(verify_toks[static_cast<size_t>(idx)]);
      }
      for (uint32_t j = 0; j < accepted; ++j) {
        out_tokens->accepted_tokens[s * stride + j] = local_acc_toks[j];
      }
      out_tokens->accepted_counts[s] = accepted;
      mutated = false;
      return LOOM_OK;
    });
    if (spec_st != LOOM_OK) return spec_st;

    /* 6. Zero-Bubble Pure Copy-Engine Async Shuttle Promotion (HorizonVM 3-tier L2/L3 resolver!). */
    const uint64_t t_pr0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    const uint32_t n_prom = launch_async_promote(/*is_prefill=*/false, 0u, 256u);
    const double prom_ms = profile_enabled_ ? (static_cast<double>(pal::monotonic_ns() - t_pr0) / 1e6) : 0.0;

    /* 7. Speculative telemetry + 2-param Normalized-LMS online verify cost model (C(T) = base + T*slope). */
    if (adaptive_k_enabled_ && conf_adaptive_k_enabled_) {
      verify_cost_model_.update(T_verify, verify_ms, K, accepted, pred_matched);
    } else if (adaptive_k_enabled_ && K_max >= 3) {
      update_legacy_adaptive_k(seq, K, K_max, accepted);
    }
    ++spec_total_steps_;
    spec_total_accepted_ += accepted;
    spec_total_draft_ms_ += draft_ms;
    spec_total_verify_ms_ += verify_ms;

    /* Periodic atomic persistence of GPU hot-expert profile so restarts prewarm to 80%+ hit rate! */
    if (!expert_profile_path_.empty() && expert_cache_.used_slots() >= 256u &&
        (spec_total_steps_ - last_profile_save_step_ >= 200u)) {
      expert_cache_.save_hotness_profile(expert_profile_path_);
      last_profile_save_step_ = spec_total_steps_;
    }

    if (profile_enabled_) {
      std::fprintf(stderr,
                   "[Loom][DFly2] pos=%d -> accepted=%u/%d (%s=%d/%d p0=%.2f draft=%.2f ms, verify=%.2f ms, "
                   "avg_acc=%.2f, step_hit=%.1f%%, cum_hit=%.1f%%)\n",
                   base_kv_len, accepted, T_verify, (tree_mask != 0ULL) ? "tree" : "k*", K, K_draft,
                   p0_display, draft_ms, verify_ms,
                   static_cast<double>(spec_total_accepted_) / static_cast<double>(spec_total_steps_),
                   expert_cache_.step_hit_rate() * 100.0,
                   expert_cache_.hit_rate() * 100.0);
      std::fprintf(stderr,
                   "[Loom][PROFILE] T=%d | draft=%.2f | verify=%.2f [engram=%.2f attn_enq=%.2f router_enq=%.2f "
                   "d2h_wait=%.2f part=%.2f gpu_moe_enq=%.2f cpu_prep=%.2f cpu_moe=%.2f cpu_red_h2d=%.2f "
                   "post_enq=%.2f head_sync=%.2f] | rb_sync=%.2f | promote=%.2f (%u exp) | "
                   "uniq_hit=%u uniq_miss=%u assign_hit=%u assign_miss=%u\n",
                   T_verify, draft_ms, verify_ms,
                   step_prof_.engram_ms, step_prof_.attn_enq_ms, step_prof_.router_enq_ms,
                   step_prof_.d2h_wait_ms, step_prof_.part_ms, step_prof_.gpu_moe_enq_ms,
                   step_prof_.cpu_prep_ms, step_prof_.cpu_moe_ms, step_prof_.cpu_red_h2d_ms,
                   step_prof_.post_enq_ms, step_prof_.head_sync_ms,
                   rb_ms, prom_ms, n_prom,
                   step_prof_.uniq_hits, step_prof_.uniq_misses,
                   step_prof_.assign_hits, step_prof_.assign_misses);
      if (shuttle_.is_experts_l3_tiered()) {
        const auto& ss = shuttle_.stats();
        std::fprintf(stderr,
                     "[Loom][Shuttle] L2_hits=%llu L3_pageins=%llu L3_pref=%llu (hits=%llu) "
                     "shadow_rescues=%llu shadow_cur=%u excl_rel=%llu l2_evict=%llu "
                     "l3_read_ms=%.1f l3_pref_ms=%.1f io_coalesce=%llu/%llu\n",
                     static_cast<unsigned long long>(ss.expert_l2_hits),
                     static_cast<unsigned long long>(ss.expert_l3_pageins),
                     static_cast<unsigned long long>(ss.expert_l3_prefetches),
                     static_cast<unsigned long long>(ss.expert_l3_prefetch_hits),
                     static_cast<unsigned long long>(ss.expert_shadow_rescues),
                     ss.experts_l2_shadow_count,
                     static_cast<unsigned long long>(ss.expert_exclusive_releases),
                     static_cast<unsigned long long>(ss.expert_l2_evictions),
                     ss.expert_l3_read_ms_total,
                     ss.expert_l3_prefetch_ms_total,
                     static_cast<unsigned long long>(ss.l3_coalesced_reads),
                     static_cast<unsigned long long>(ss.l3_raw_slices));
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::forward_seq_multi(SeqState& seq,
                             const int32_t* token_ids,
                             int32_t T,
                             int32_t pos0,
                             bool emit_all_positions,
                             int32_t* out_pred_tokens,
                             bool defer_promote,
                             bool is_prefill,
                             const int32_t* custom_positions,
                             const int32_t* tree_parents,
                             uint64_t tree_mask,
                             bool* out_mutated) {
  /* out_mutated is a strictly monotonic latch (caller initializes false; callee only ever sets true). */
  const int32_t new_kv_len = pos0 + T;
  const int32_t M_head = emit_all_positions ? T : 1;
  LoomStatus st = ensure_seq_kv(seq, new_kv_len, T);
  if (st != LOOM_OK) return st;
  st = ensure_scratch(T);
  if (st != LOOM_OK) return st;
  st = ensure_head_scratch(M_head);
  if (st != LOOM_OK) return st;

  auto& s = scratch_;
  if (dfly_drafter_.loaded()) {
    s.dfly_step_topk_captured.assign(static_cast<size_t>(dfly_drafter_.num_layers()), 0u);
    s.dfly_step_topk_rows = M_head;
  }

  if (profile_enabled_) step_prof_ = StepProfile{};
  const bool use_piecewise_graphs_step = cuda_graphs_enabled_ && (T >= 1 && T <= 8);
  const bool enable_step_lookahead =
      lookahead_moe_enabled_ && !is_prefill && use_piecewise_graphs_step &&
      (expert_cache_.capacity_slots() > 0 || shuttle_.is_experts_l3_tiered()) &&
      can_use_dec_router_pkt(T);
  step_lookahead_active_ = enable_step_lookahead;
  expert_cache_.begin_step(/*prepare_lookahead_victims=*/(dualbus_pct_ > 0 && !is_prefill), 256u);
  reset_step_lookahead_state(&seq, new_kv_len);
  shuttle_.begin_expert_step();
  shuttle_.begin_forward_step(copy_stream_);
  if (engram_prefetcher_.active()) {
    int32_t lookback[8];
    const int32_t lb_n = std::min<int32_t>(cfg_.engram_max_ngram_size - 1, 8);
    fill_engram_lookback(seq, pos0, lookback, lb_n);
    engram_prefetcher_.submit(token_ids, T, pos0, lookback, lb_n, tree_parents);
  }

  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;

  auto* h_toks = s.h_step_tokens.as<int32_t>();
  auto* h_pos = s.h_step_positions.as<int32_t>();
  auto* h_pk = s.h_step_pos_kvlen.as<int32_t>();
  std::memcpy(h_toks, token_ids, static_cast<size_t>(T) * sizeof(int32_t));
  if (custom_positions) {
    std::memcpy(h_pos, custom_positions, static_cast<size_t>(T) * sizeof(int32_t));
  } else {
    for (int32_t t = 0; t < T; ++t) h_pos[t] = pos0 + t;
  }
  h_pk[0] = pos0;
  h_pk[1] = new_kv_len;
  std::memcpy(h_pk + 2, &tree_mask, sizeof(uint64_t));

  if (loom_cuda_memcpy_h2d(compute_stream_, s.d_token_ids.ptr, h_toks, static_cast<size_t>(T) * 4) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, s.d_positions.ptr, h_pos, static_cast<size_t>(T) * 4) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, s.d_step_pos_kvlen.ptr, h_pk, 4 * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }

  const int32_t* d_pos0_ptr = static_cast<const int32_t*>(s.d_step_pos_kvlen.ptr);
  const int32_t* d_kv_len_ptr = d_pos0_ptr + 1;
  const uint64_t* d_tree_mask_ptr = reinterpret_cast<const uint64_t*>(d_pos0_ptr + 2);

  /* 1. Token Embedding -> 4-stream iHC residual [T, 4, 3072] */
  if (loom_cuda_embed_lookup_ihc(compute_stream_, embed_tokens_dev(),
                                 static_cast<const int32_t*>(s.d_token_ids.ptr),
                                 T, cfg_.vocab_size, D, HC, s.d_residual.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (out_mutated) *out_mutated = true;

  /* Keep all prefill paths (cold T>8 and prefix-cached tail T<=8) strictly W8A16 precision-consistent
   * (fixes HY4-3: 0-ULP cold == prefix-cached parity!) while Decode/Verify keeps 100% MXFP8 + CUDA Graphs! */
  const bool allow_mxfp8_decode = !is_prefill;
  const bool use_piecewise_graphs = !is_prefill && cuda_graphs_enabled_ && (T >= 1 && T <= 8);
  if (use_piecewise_graphs && seq.layer_graphs[T].size() != active_num_layers_) {
    seq.layer_graphs[T].resize(active_num_layers_);
  }
  if (use_piecewise_graphs && model_dsa_pre_graphs_[T].size() != active_num_layers_) {
    model_dsa_pre_graphs_[T].resize(active_num_layers_);
  }
  if (use_piecewise_graphs && model_dsa_post_graphs_[T].size() != active_num_layers_) {
    model_dsa_post_graphs_[T].resize(active_num_layers_);
  }

  /* 2. Decoder Layers 0 .. active_num_layers_ - 1 (Hardware-Agnostic Loom Shuttle Lease!) */
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto layer_lease = shuttle_.acquire_layer(l, compute_stream_, copy_stream_);
    if (!layer_lease.ok) return LOOM_ERR_CUDA;
    if (layer_lease.rebound) {
      bind_layer_blob(l, layer_lease.l1_ptr);
    }
    LayerLeaseGuard lease_guard{&shuttle_, layer_lease, compute_stream_};

    const Hy4LayerGpu& lg = layers_[l];

    /* Non-blocking poll of any finished L3->L2 prefetch so ready frames unpin before Attention! */
    if (shuttle_.is_experts_l3_tiered()) {
      shuttle_.poll_l3_prefetch_done();
    }

    /* M13/M14/M16 Fallback Lookahead Launch (if Layer l-1 did not early-launch right after cpu_moe). */
    if (enable_step_lookahead && pending_lookahead_layer_ == l && !pending_lookahead_eids_.empty()) {
      launch_pending_lookahead_for_layer(l);
    }

    /* 2a. Engram update before attention on layers {1, 11, 21, 31} (prefetched asynchronously!) */
    if (lg.engram.present) {
      if (use_piecewise_graphs && l > 0 && engram_prefetcher_.active()) {
        /* Flush Layer l-1's combine_norm + iHC_post to GPU before waiting on Engram prefetcher! */
        loom_cuda_stream_query(compute_stream_);
      }
      const uint64_t tp_e0 = profile_enabled_ ? pal::monotonic_ns() : 0;
      st = run_engram_layer(lg, seq, token_ids, T, pos0, tree_parents);
      if (profile_enabled_) step_prof_.engram_ms += static_cast<double>(pal::monotonic_ns() - tp_e0) / 1e6;
      if (st != LOOM_OK) return st;
    }

    const uint64_t tp_a0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    const void* q_pe_ptr = static_cast<const uint8_t*>(s.d_q.ptr) + static_cast<size_t>(lg.qk_nope_dim) * 2;
    const auto* d_pos_ptr = static_cast<const int32_t*>(s.d_positions.ptr);

    const bool emit_next_router_in_graph =
        lookahead_moe_enabled_ && can_use_dec_router_pkt(T) &&
        (l + 1 < active_num_layers_) && !layers_[l + 1].is_dense_mlp &&
        (shuttle_.layer_tier(l + 1) == memory::Tier::kL1Vram);
    const bool layer_is_l1 = (shuttle_.layer_tier(l) == memory::Tier::kL1Vram);
    const size_t dec_pkt_bytes = can_use_dec_router_pkt(T) ? dec_router_pkt_bytes(T) : 0ULL;
    const bool use_mapped_router =
        use_piecewise_graphs && layer_is_l1 && !lg.is_dense_mlp &&
        can_use_dec_router_pkt(T) && (dec_pkt_bytes > 0ULL) && ((dec_pkt_bytes & 15ULL) == 0ULL) &&
        (s.d_dec_router_pkt_mapped.ptr != nullptr) && (s.d_router_flag_mapped.ptr != nullptr);
    const bool include_shared_in_graph = use_mapped_router;
    const bool use_aux_dag =
        use_piecewise_graphs && layer_is_l1 && !lg.is_dense_mlp &&
        (T >= 1 && T <= 8) && use_fp8_backbone_ && use_kv_b_fp8_ &&
        lg.q_b_proj.is_fp8() && lg.kv_b_proj.is_fp8() && lg.routed_down_proj.is_fp8() &&
        aux_stream_ != nullptr && ev_graph_fork_[0] != nullptr && ev_graph_join_[0] != nullptr &&
        ev_graph_fork_[1] != nullptr && ev_graph_join_[1] != nullptr;
    const uint32_t router_graph_flags =
        (use_mapped_router ? 1u : 0u) |
        (emit_next_router_in_graph ? 2u : 0u) |
        (include_shared_in_graph ? 4u : 0u) |
        (use_aux_dag ? 8u : 0u);
    void* const mpkt_key = use_mapped_router ? s.d_dec_router_pkt_mapped.ptr : nullptr;
    void* const mflag_key = use_mapped_router ? s.d_router_flag_mapped.ptr : nullptr;

    auto emit_post_attn_and_router = [&](bool include_router, bool include_shared,
                                         bool linear_gate_already_done, bool use_aux) -> LoomStatus {
      if (run_post_attn_to_mlp_norm(compute_stream_, lg, T, /*allow_mxfp8_reuse=*/allow_mxfp8_decode,
                                    linear_gate_already_done,
                                    use_aux ? aux_stream_ : nullptr) != LOOM_OK) {
        return LOOM_ERR_CUDA;
      }
      if (!include_router) return LOOM_OK;
      if (use_aux) {
        /* Multi-stream CUDA Graph DAG: overlap routed_down_proj (3072->1536 FP8) on aux_stream_
         * against router_topk(l) + 1LA next_router_topk(l+1) on compute_stream_ (100% disjoint!). */
        if (loom_cuda_event_record(ev_graph_fork_[1], compute_stream_) != 0 ||
            loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[1]) != 0) {
          return LOOM_ERR_CUDA;
        }
        AuxGraphJoinGuard rjg{aux_stream_, compute_stream_, ev_graph_join_[1], true};
        if (run_dense_linear(aux_stream_, s.d_normed.ptr, lg.routed_down_proj, nullptr,
                             T, cfg_.routed_expert_hidden_size, D, 1.0f, 0.0f, router_xlat_dev(T)) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (run_router_topk(compute_stream_, s.d_normed.ptr, lg, T,
                            router_ids_dev(T), router_wts_dev(T)) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (emit_next_router_in_graph) {
          const Hy4LayerGpu& nl = layers_[l + 1];
          if (loom_cuda_ihc_pre_rmsnorm(compute_stream_, s.d_residual.ptr,
                                        static_cast<const float*>(nl.hc_mlp.hc_fn.ptr),
                                        static_cast<const float*>(nl.hc_mlp.hc_scale.ptr),
                                        static_cast<const float*>(nl.hc_mlp.hc_base.ptr),
                                        nl.post_attention_layernorm.ptr,
                                        T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps,
                                        nullptr, s.d_hidden.ptr, static_cast<float*>(s.d_attn_gate.ptr)) != 0 ||
              run_router_topk(compute_stream_, s.d_hidden.ptr, nl, T,
                              router_next_ids_dev(T), s.d_topk_weights.ptr) != LOOM_OK) {
            return LOOM_ERR_CUDA;
          }
        }
        if (rjg.join() != LOOM_OK) return LOOM_ERR_CUDA;
      } else {
        if (run_router_and_down(compute_stream_, lg, T, router_ids_dev(T), router_wts_dev(T),
                                router_xlat_dev(T)) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (emit_next_router_in_graph) {
          /* M13 Zero-Extra-Sync 1-Layer-Ahead MoE Router captured inside Layer `l` CUDA Graph! */
          const Hy4LayerGpu& nl = layers_[l + 1];
          if (loom_cuda_ihc_pre_rmsnorm(compute_stream_, s.d_residual.ptr,
                                        static_cast<const float*>(nl.hc_mlp.hc_fn.ptr),
                                        static_cast<const float*>(nl.hc_mlp.hc_scale.ptr),
                                        static_cast<const float*>(nl.hc_mlp.hc_base.ptr),
                                        nl.post_attention_layernorm.ptr,
                                        T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps,
                                        nullptr, s.d_hidden.ptr, static_cast<float*>(s.d_attn_gate.ptr)) != 0 ||
              run_router_topk(compute_stream_, s.d_hidden.ptr, nl, T,
                              router_next_ids_dev(T), s.d_topk_weights.ptr) != LOOM_OK) {
            return LOOM_ERR_CUDA;
          }
        }
      }
      if (use_mapped_router) {
        /* Zero-Copy Mapped Router Signal: eliminates Copy-Engine DMA + ev_d2h_done_ sync on all 41 MoE layers! */
        if (loom_dsv41_publish_pkt_and_signal(compute_stream_, s.d_dec_router_pkt.ptr,
                                              s.d_dec_router_pkt_mapped.ptr, dec_pkt_bytes,
                                              static_cast<uint32_t*>(s.d_router_flag_mapped.ptr)) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else if (can_use_dec_router_pkt(T) &&
                 loom_cuda_memcpy_d2h(compute_stream_, s.h_dec_router_pkt.as<void>(),
                                      s.d_dec_router_pkt.ptr, dec_pkt_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (include_shared) {
        /* Capture Shared NVFP4 Expert right AFTER mapped router signal -> overlaps 100% with host plan + CPU wakeup! */
        if (run_nvfp4_mlp_gpu(compute_stream_, s.d_normed.ptr, T,
                              lg.shared_gate, lg.shared_up, lg.shared_down,
                              0.0f, s.d_shared_out.ptr) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
      }
      return LOOM_OK;
    };

    bool router_already_computed = false;
    bool d2h_already_emitted = false;
    bool next_ids_already_emitted = false;
    bool router_mapped_signal = false;
    bool shared_already_launched = false;
    void* swa_mx = (lg.is_swa && use_lowbit_kv_) ? seq.swa_kv_mxfp8[l].ptr : nullptr;
    void* swa_kvc = (lg.is_swa && !use_lowbit_kv_) ? seq.swa_kv_c[l].ptr : nullptr;
    void* swa_kpe = (lg.is_swa && !use_lowbit_kv_) ? seq.swa_k_pe[l].ptr : nullptr;
    if (use_piecewise_graphs && layer_is_l1 && lg.is_swa && !lg.is_dense_mlp) {
      /* === Piecewise Target CUDA Graph for SWA Layer (Multi-Stream DAG Attention + Router + Shared Expert!) === */
      if (seq.layer_graphs[T].size() <= l) seq.layer_graphs[T].resize(active_num_layers_);
      if ((st = capture_or_launch_graph(
               seq.layer_graphs[T][l], s.d_residual.ptr, use_lowbit_kv_ ? swa_mx : swa_kvc, swa_kpe,
               s.d_positions.ptr, s.d_step_pos_kvlen.ptr,
               [&]() -> LoomStatus {
                 LoomStatus cst = LOOM_OK;
                 bool lg_done = false;
                 if (use_aux_dag) {
                   if (loom_cuda_ihc_pre_rmsnorm(compute_stream_, s.d_residual.ptr,
                                                 static_cast<const float*>(lg.hc_attn.hc_fn.ptr),
                                                 static_cast<const float*>(lg.hc_attn.hc_scale.ptr),
                                                 static_cast<const float*>(lg.hc_attn.hc_base.ptr),
                                                 lg.input_layernorm.ptr,
                                                 T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps,
                                                 nullptr, s.d_normed.ptr, static_cast<float*>(s.d_post_gates.ptr)) != 0 ||
                       run_dual_q_kv_a_proj(compute_stream_, s.d_normed.ptr, lg, T, cfg_.q_lora_rank,
                                            cfg_.kv_lora_rank + lg.qk_rope_dim, D,
                                            s.d_q_a.ptr, s.d_kv_a.ptr) != LOOM_OK ||
                       loom_cuda_event_record(ev_graph_fork_[0], compute_stream_) != 0 ||
                       loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[0]) != 0) {
                     return LOOM_ERR_CUDA;
                   }
                   AuxGraphJoinGuard ajg{aux_stream_, compute_stream_, ev_graph_join_[0], true};
                   /* Overlap KV write + linear_gate (3072->4096) on aux_stream_ vs Q path on compute_stream_! */
                   if (run_kv_norm_rope_write(aux_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, d_pos0_ptr,
                                              T, seq.swa_ring_cap, swa_mx, swa_kvc, swa_kpe) != LOOM_OK ||
                       run_linear_gate(aux_stream_, lg, T, allow_mxfp8_decode) != LOOM_OK ||
                       run_mla_q_path(compute_stream_, lg, T) != LOOM_OK ||
                       ajg.join() != LOOM_OK) {
                     return LOOM_ERR_CUDA;
                   }
                   lg_done = true;
                 } else {
                   cst = run_mla_pre_proj(compute_stream_, lg, T, /*use_dual_qkv=*/true);
                   if (cst == LOOM_OK) {
                     cst = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, d_pos0_ptr,
                                                  T, seq.swa_ring_cap, swa_mx, swa_kvc, swa_kpe);
                   }
                 }
                 if (cst == LOOM_OK) {
                   cst = run_mla_dense_attn(compute_stream_, lg, s.d_q_abs.ptr, q_pe_ptr, d_pos_ptr, T,
                                            d_kv_len_ptr, 0, seq.swa_ring_cap, lg.sliding_window, d_tree_mask_ptr,
                                            swa_mx, swa_kvc, swa_kpe, s.d_out_lat.ptr);
                 }
                 return (cst == LOOM_OK)
                            ? emit_post_attn_and_router(/*include_router=*/true,
                                                        /*include_shared=*/include_shared_in_graph,
                                                        /*linear_gate_already_done=*/lg_done,
                                                        /*use_aux=*/use_aux_dag)
                            : cst;
               },
               mpkt_key, mflag_key, router_graph_flags)) != LOOM_OK) {
        return st;
      }
      if (use_mapped_router) ++router_signal_seq_;
      router_already_computed = true;
      d2h_already_emitted = can_use_dec_router_pkt(T);
      next_ids_already_emitted = d2h_already_emitted && emit_next_router_in_graph;
      router_mapped_signal = use_mapped_router;
      shared_already_launched = include_shared_in_graph;
    } else {
      const bool can_dsa_pre_graph = use_piecewise_graphs && layer_is_l1 && !lg.is_swa && !lg.is_dense_mlp;
      bool dsa_kv_and_tokk_done = false;
      auto emit_dsa_tokk = [&](void* stream) -> LoomStatus {
        if (!lg.indexer.present) return LOOM_OK;
        const auto iv = lg.indexer.view();
        return (loom_cuda_gemm_bf16(stream, s.d_normed.ptr, iv.token_key_proj, nullptr,
                                    T, 128, D, 1.0f, 0.0f, s.d_idx_tok_k.ptr) == 0 &&
                loom_cuda_rmsnorm_bf16(stream, s.d_idx_tok_k.ptr, iv.token_key_norm,
                                       T, 128, cfg_.rms_norm_eps, s.d_idx_tok_k_norm.ptr) == 0)
                   ? LOOM_OK
                   : LOOM_ERR_CUDA;
      };
      if (can_dsa_pre_graph) {
        /* === Piecewise DSA Pre-Attention CUDA Graph (Multi-Stream DAG: KV+TokK || Q-path!) === */
        if (model_dsa_pre_graphs_[T].size() <= l) model_dsa_pre_graphs_[T].resize(active_num_layers_);
        void* dsa_k0 = use_lowbit_kv_ ? s.d_new_kv_mxfp8.ptr : s.d_new_kv_c.ptr;
        void* dsa_k1 = use_lowbit_kv_ ? nullptr : s.d_new_k_pe.ptr;
        if ((st = capture_or_launch_graph(
                 model_dsa_pre_graphs_[T][l], s.d_residual.ptr, dsa_k0, dsa_k1, s.d_positions.ptr, s.d_q_abs.ptr,
                 [&]() -> LoomStatus {
                   if (use_aux_dag) {
                     if (loom_cuda_ihc_pre_rmsnorm(compute_stream_, s.d_residual.ptr,
                                                   static_cast<const float*>(lg.hc_attn.hc_fn.ptr),
                                                   static_cast<const float*>(lg.hc_attn.hc_scale.ptr),
                                                   static_cast<const float*>(lg.hc_attn.hc_base.ptr),
                                                   lg.input_layernorm.ptr,
                                                   T, HC, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps,
                                                   nullptr, s.d_normed.ptr, static_cast<float*>(s.d_post_gates.ptr)) != 0 ||
                         run_dual_q_kv_a_proj(compute_stream_, s.d_normed.ptr, lg, T, cfg_.q_lora_rank,
                                              cfg_.kv_lora_rank + lg.qk_rope_dim, D,
                                              s.d_q_a.ptr, s.d_kv_a.ptr) != LOOM_OK ||
                         loom_cuda_event_record(ev_graph_fork_[0], compute_stream_) != 0 ||
                         loom_cuda_stream_wait_event(aux_stream_, ev_graph_fork_[0]) != 0) {
                       return LOOM_ERR_CUDA;
                     }
                     AuxGraphJoinGuard djg{aux_stream_, compute_stream_, ev_graph_join_[0], true};
                     if (run_kv_norm_rope_write(aux_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, nullptr,
                                                T, /*ring_cap=*/0, s.d_new_kv_mxfp8.ptr, s.d_new_kv_c.ptr,
                                                s.d_new_k_pe.ptr) != LOOM_OK ||
                         emit_dsa_tokk(aux_stream_) != LOOM_OK ||
                         run_mla_q_path(compute_stream_, lg, T) != LOOM_OK ||
                         djg.join() != LOOM_OK) {
                       return LOOM_ERR_CUDA;
                     }
                     return LOOM_OK;
                   }
                   LoomStatus cst = run_mla_pre_proj(compute_stream_, lg, T, /*use_dual_qkv=*/true);
                   if (cst == LOOM_OK) {
                     cst = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, nullptr,
                                                  T, /*ring_cap=*/0, s.d_new_kv_mxfp8.ptr, s.d_new_kv_c.ptr,
                                                  s.d_new_k_pe.ptr);
                   }
                   return (cst == LOOM_OK) ? emit_dsa_tokk(compute_stream_) : cst;
                 },
                 nullptr, nullptr, use_aux_dag ? 8u : 0u)) != LOOM_OK) {
          return st;
        }
        dsa_kv_and_tokk_done = true;
      } else if ((st = run_mla_pre_proj(compute_stream_, lg, T, /*use_dual_qkv=*/allow_mxfp8_decode)) != LOOM_OK) {
        return st;
      }

      if (lg.is_swa) {
        if ((st = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, d_pos0_ptr,
                                         T, seq.swa_ring_cap, swa_mx, swa_kvc, swa_kpe)) != LOOM_OK ||
            (st = run_mla_dense_attn(compute_stream_, lg, s.d_q_abs.ptr, q_pe_ptr, d_pos_ptr, T,
                                     nullptr, new_kv_len, seq.swa_ring_cap, lg.sliding_window,
                                     (tree_mask != 0ULL) ? d_tree_mask_ptr : nullptr,
                                     swa_mx, swa_kvc, swa_kpe, s.d_out_lat.ptr)) != LOOM_OK) {
          return st;
        }
      } else {
        auto& hpool = seq.hisparse[l];
        if (!dsa_kv_and_tokk_done &&
            (st = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr, d_pos_ptr, nullptr,
                                         T, /*ring_cap=*/0, s.d_new_kv_mxfp8.ptr, s.d_new_kv_c.ptr,
                                         s.d_new_k_pe.ptr)) != LOOM_OK) {
          return st;
        }
        if (kv_prefetch_in_flight_ && kv_prefetch_target_layer_ == l) {
          if (loom_cuda_stream_wait_event(compute_stream_, ev_kv_prefetch_done_) != 0) return LOOM_ERR_CUDA;
          kv_prefetch_in_flight_ = false;
        }
        const bool app_ok = use_lowbit_kv_
                                ? hpool.append_kv_mxfp8(compute_stream_, pos0, T, s.d_new_kv_mxfp8.ptr)
                                : hpool.append_kv(compute_stream_, pos0, T, s.d_new_kv_c.ptr, s.d_new_k_pe.ptr);
        if (!app_ok) return LOOM_ERR_OOM_VRAM;

        if (lg.indexer.present) {
          if (!dsa_kv_and_tokk_done && (st = emit_dsa_tokk(compute_stream_)) != LOOM_OK) return st;
          if (tree_mask != 0ULL) {
            if (l < s.d_tree_idx_tok_k.size() && s.d_tree_idx_tok_k[l].ptr && T <= 8 &&
                loom_cuda_memcpy_d2d(compute_stream_, s.d_tree_idx_tok_k[l].ptr, s.d_idx_tok_k_norm.ptr,
                                     static_cast<size_t>(T) * 128ULL * 2ULL) != 0) {
              return LOOM_ERR_CUDA;
            }
          } else if (!hpool.update_indexer_groups(compute_stream_, pos0, T, s.d_idx_tok_k_norm.ptr,
                                                  lg.indexer.view(), cfg_.rms_norm_eps, lg.rope_theta,
                                                  s.d_idx_raw_groups.ptr, s.d_idx_grp_pos.ptr)) {
            return LOOM_ERR_CUDA;
          }
        }

        if (!hpool.should_use_sparse(new_kv_len) || !lg.indexer.present) {
          if ((st = run_mla_dense_attn(compute_stream_, lg, s.d_q_abs.ptr, q_pe_ptr, d_pos_ptr, T,
                                       nullptr, new_kv_len, /*ring_cap=*/0, 0,
                                       (tree_mask != 0ULL) ? d_tree_mask_ptr : nullptr,
                                       hpool.hot_kv_mxfp8_dev(), hpool.hot_kv_c_dev(), hpool.hot_k_pe_dev(),
                                       s.d_out_lat.ptr)) != LOOM_OK) {
            return st;
          }
        } else if ((st = run_dsa_sparse_attend(compute_stream_, l, lg, hpool, s.d_q_abs.ptr, q_pe_ptr,
                                               s.d_q_c.ptr, s.d_normed.ptr, d_pos_ptr, pos0, T, new_kv_len,
                                               s.d_new_kv_mxfp8.ptr, s.d_new_kv_c.ptr, s.d_new_k_pe.ptr,
                                               s.d_out_lat.ptr, /*allow_gpu_fastpath=*/kv_prefetch_enabled_,
                                               /*warm_seed_last=*/(kv_prefetch_enabled_ && is_prefill),
                                               /*dfly_src_row0=*/emit_all_positions ? 0 : (T - 1),
                                               /*dfly_cnt=*/M_head, /*dfly_dst_row=*/0,
                                               /*dfly_alloc_rows=*/M_head)) != LOOM_OK) {
          return st;
        }
      }

      /* Post-attention + iHC_post + fused MLP iHC_pre_rmsnorm (+ router + mapped signal + shared expert in DSA graph!) */
      if (use_piecewise_graphs && layer_is_l1 && !lg.is_dense_mlp) {
        if (model_dsa_post_graphs_[T].size() <= l) model_dsa_post_graphs_[T].resize(active_num_layers_);
        if ((st = capture_or_launch_graph(
                 model_dsa_post_graphs_[T][l], s.d_residual.ptr, s.d_out_lat.ptr, s.d_normed.ptr,
                 s.d_positions.ptr, s.d_step_pos_kvlen.ptr,
                 [&]() -> LoomStatus {
                   return emit_post_attn_and_router(/*include_router=*/true,
                                                    /*include_shared=*/include_shared_in_graph,
                                                    /*linear_gate_already_done=*/false,
                                                    /*use_aux=*/use_aux_dag);
                 },
                 mpkt_key, mflag_key, router_graph_flags)) != LOOM_OK) {
          return st;
        }
        if (use_mapped_router) ++router_signal_seq_;
        router_already_computed = true;
        d2h_already_emitted = can_use_dec_router_pkt(T);
        next_ids_already_emitted = d2h_already_emitted && emit_next_router_in_graph;
        router_mapped_signal = use_mapped_router;
        shared_already_launched = include_shared_in_graph;
      } else if ((st = emit_post_attn_and_router(/*include_router=*/false, /*include_shared=*/false,
                                                 /*linear_gate_already_done=*/false, /*use_aux=*/false)) != LOOM_OK) {
        return st;
      }
    }

    /* 2f. MLP: Dense NVFP4 (Layer 0) vs Heterogeneous LatentMoE (Layers 1..41) + combine norm + iHC Post */
    if (profile_enabled_) step_prof_.attn_enq_ms += static_cast<double>(pal::monotonic_ns() - tp_a0) / 1e6;
    void* mlp_in = s.d_shared_out.ptr;
    if (lg.is_dense_mlp) {
      if ((st = run_dense_mlp_block(compute_stream_, lg, T, mlp_in)) != LOOM_OK) return st;
    } else if ((st = run_latent_moe_layer(l, lg, T, router_already_computed, d2h_already_emitted,
                                          /*is_first_prefill_chunk=*/(is_prefill && pos0 == 0),
                                          /*is_prefill_step=*/is_prefill,
                                          /*next_ids_emitted=*/next_ids_already_emitted,
                                          /*router_mapped_signal=*/router_mapped_signal,
                                          /*shared_already_launched=*/shared_already_launched)) != LOOM_OK) {
      return st;
    }
    if ((st = run_combine_norm_and_ihc_post(compute_stream_, lg, T, mlp_in)) != LOOM_OK) return st;
  }

  /* 3. Final Head (last token for prefill, or ALL T tokens for decode/verify):
   *    iHC Head -> model.norm -> BF16/F32 lm_head -> Argmax */
  const uint64_t tp_h0 = profile_enabled_ ? pal::monotonic_ns() : 0;
  const int32_t head_row0 = emit_all_positions ? 0 : (T - 1);
  const void* head_res = static_cast<const uint8_t*>(s.d_residual.ptr) +
                         static_cast<size_t>(head_row0) * HC * D * 2;
  if ((st = run_final_head_argmax(compute_stream_, head_res, M_head)) != LOOM_OK) return st;

  int32_t* h_toks_ptr = s.h_next_tok.as<int32_t>();
  const bool check_logits = (!defer_promote) && (is_prefill || profile_enabled_);
  float* h_logits_ptr = s.h_logits.as<float>();
  const bool use_mapped_head =
      !check_logits && (M_head > 0) && (M_head <= 16) &&
      (s.d_next_tok_mapped.ptr != nullptr) && (s.d_head_flag_mapped.ptr != nullptr);
  if (use_mapped_head) {
    const size_t pub_bytes = (static_cast<size_t>(M_head) * sizeof(int32_t) + 15ULL) & ~15ULL;
    if (loom_dsv41_publish_pkt_and_signal(compute_stream_, s.d_next_tok.ptr, s.d_next_tok_mapped.ptr,
                                          pub_bytes, static_cast<uint32_t*>(s.d_head_flag_mapped.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    ++head_signal_seq_;
    if (loom_dev_wait_mapped_signal(compute_stream_,
                                    static_cast<const uint32_t*>(s.d_head_flag_mapped.host_ptr),
                                    head_signal_seq_, /*timeout_ms=*/2000u) != 0) {
      return LOOM_ERR_CUDA;
    }
    h_toks_ptr = static_cast<int32_t*>(s.d_next_tok_mapped.host_ptr);
  } else {
    if (loom_cuda_memcpy_d2h(compute_stream_, h_toks_ptr, s.d_next_tok.ptr,
                             static_cast<size_t>(M_head) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (check_logits) {
      if (loom_cuda_memcpy_d2h(compute_stream_, h_logits_ptr, s.d_logits.ptr,
                               static_cast<size_t>(cfg_.vocab_size) * sizeof(float)) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (profile_enabled_) step_prof_.head_sync_ms += static_cast<double>(pal::monotonic_ns() - tp_h0) / 1e6;
  if (lookahead_copy_pending_ && ev_lookahead_done_) {
    loom_cuda_event_sync(ev_lookahead_done_);
    expert_cache_.clear_lookahead_swizzles();
    lookahead_copy_pending_ = false;
  }
  lookahead_in_flight_ = false;
  lookahead_l1_installed_ = false;
  step_lookahead_active_ = false;
  if (!is_prefill) {
    ema_decode_hit_ = 0.75 * ema_decode_hit_ + 0.25 * expert_cache_.step_hit_rate();
  }
  shuttle_.finish_lookahead_batch();
  shuttle_.drain_l3_prefetch();
  cur_seq_for_kv_prefetch_ = nullptr;
  kv_prefetch_in_flight_ = false;
  pending_lookahead_layer_ = 0;
  pending_lookahead_eids_.clear();
  pending_l3_lookahead_layer_ = 0;
  pending_l3_lookahead_eids_.clear();

  if (engram_prefetcher_.active()) {
    engram_prefetcher_.wait_all();
  }

  /* V2 Single-Master Between-Step Global Shuttle Promotion (zero-bubble Copy-Engine async for K=0 decode too!). */
  if (!defer_promote) {
    const uint64_t tp_pr0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    const uint32_t n_prom =
        is_prefill ? run_sync_promote(/*is_prefill=*/true) : launch_async_promote(/*is_prefill=*/false, 0u, 256u);
    if (profile_enabled_) {
      const double prom_ms = static_cast<double>(pal::monotonic_ns() - tp_pr0) / 1e6;
      std::fprintf(stderr,
                   "[Loom][PROFILE] T=%d (no-spec,prefill=%d) | engram=%.2f attn_enq=%.2f router_enq=%.2f "
                   "d2h_wait=%.2f part=%.2f gpu_moe_enq=%.2f cpu_prep=%.2f cpu_moe=%.2f cpu_red_h2d=%.2f "
                   "post_enq=%.2f head_sync=%.2f | promote=%.2f (%u exp) | "
                   "uniq_hit=%u uniq_miss=%u assign_hit=%u assign_miss=%u\n",
                   T, is_prefill ? 1 : 0, step_prof_.engram_ms, step_prof_.attn_enq_ms, step_prof_.router_enq_ms,
                   step_prof_.d2h_wait_ms, step_prof_.part_ms, step_prof_.gpu_moe_enq_ms,
                   step_prof_.cpu_prep_ms, step_prof_.cpu_moe_ms, step_prof_.cpu_red_h2d_ms,
                   step_prof_.post_enq_ms, step_prof_.head_sync_ms, prom_ms, n_prom,
                   step_prof_.uniq_hits, step_prof_.uniq_misses,
                   step_prof_.assign_hits, step_prof_.assign_misses);
    }
  }

  if (check_logits) {
    int32_t non_finite = 0;
    float lmin = std::numeric_limits<float>::infinity();
    float lmax = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < cfg_.vocab_size; ++i) {
      const float lv = h_logits_ptr[i];
      if (!std::isfinite(lv)) {
        ++non_finite;
      } else {
        if (lv < lmin) lmin = lv;
        if (lv > lmax) lmax = lv;
      }
    }
    if (non_finite > 0) {
      std::fprintf(stderr, "[Loom][Hy4Flash] WARNING: %d non-finite logits detected!\n", non_finite);
    } else {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] step pos=%d..%d -> next_tok=%d (logits min=%.2f max=%.2f finite=100%% "
                   "step_hit=%.1f%% cum_hit=%.1f%% slots=%u/%u)\n",
                   pos0, pos0 + T - 1, h_toks_ptr[0], lmin, lmax,
                   expert_cache_.step_hit_rate() * 100.0,
                   expert_cache_.hit_rate() * 100.0,
                   expert_cache_.used_slots(), expert_cache_.capacity_slots());
    }
  }

  for (int32_t i = 0; i < M_head; ++i) {
    out_pred_tokens[i] = h_toks_ptr[i];
  }
  return LOOM_OK;
}


}  // namespace loom
