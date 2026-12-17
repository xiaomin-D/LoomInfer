#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

namespace loom {

LoomStatus Hy4FlashModel::step_unified(const LoomUnifiedBatchDesc& batch,
                        LoomStepOutput* out_tokens) {
  if (!out_tokens || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }
  const uint32_t B = batch.num_seqs;
  if (B == 0) return LOOM_OK;
  if (!batch.seqs || (batch.total_input_tokens > 0 && !batch.token_ids)) {
    return LOOM_ERR_INVALID_ARG;
  }
  const uint32_t stride = caps_.max_draft_k + 1;

  if (dummy_weights_) {
    /* Pass 1: strictly validate ALL items in the batch before mutating ANY sequence! */
    for (uint32_t i = 0; i < B; ++i) {
      const auto& sd = batch.seqs[i];
      if (sd.token_offset + sd.num_tokens > batch.total_input_tokens) return LOOM_ERR_INVALID_ARG;
      auto it = seqs_.find(sd.seq_id);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      if (sd.pos_offset != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
      if (static_cast<uint64_t>(sd.pos_offset) + static_cast<uint64_t>(sd.num_tokens) >
          static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
    /* Optional deterministic test-only fault injection (dummy weights ONLY; zero real-weight cost)
     * exercised through the exact same run_post_mutation_guarded() exception firewall used by real paths! */
    const std::string fi_str = runtime::env_string("LOOM_TEST_FAULT_INJECT");
    const char* fi = fi_str.empty() ? nullptr : fi_str.c_str();
    if (fi) {
      if (std::strcmp(fi, "pre_commit_oom") == 0) return LOOM_ERR_OOM_VRAM;
      if (std::strcmp(fi, "pre_commit_capacity") == 0) return LOOM_ERR_CAPACITY;
      if (std::strcmp(fi, "post_mutation_corrupt") == 0) {
        seqs_.at(batch.seqs[0].seq_id).corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
      if (std::strcmp(fi, "post_mutation_corrupt_all") == 0) {
        for (uint32_t i = 0; i < B; ++i) seqs_.at(batch.seqs[i].seq_id).corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
    }
    for (uint32_t i = 0; i < B; ++i) {
      const auto& sd = batch.seqs[i];
      if (sd.is_prefill_chunk && sd.num_tokens > 0u) {
        reserve_token_history(seqs_.at(sd.seq_id).token_history, static_cast<size_t>(sd.num_tokens));
      }
    }
    bool dummy_mutated = false;
    uint32_t committed_items = 0u;
    auto poison_uncommitted = [&]() noexcept {
      for (uint32_t k = committed_items; k < B; ++k) {
        auto it = seqs_.find(batch.seqs[k].seq_id);
        if (it != seqs_.end()) it->second.corrupt = true;
      }
    };
    return run_post_mutation_guarded(this, dummy_mutated, poison_uncommitted, [&]() -> LoomStatus {
      if (fi && fi[0] != '\0') {
        if (std::strcmp(fi, "throw_bad_alloc") == 0) throw std::bad_alloc();
        if (std::strcmp(fi, "throw_runtime_error") == 0) {
          throw std::runtime_error("injected pre-mutation C++ exception for FFI firewall test");
        }
        if (std::strcmp(fi, "throw_unknown") == 0) throw 42;
        if (std::strcmp(fi, "post_mutation_throw_bad_alloc") == 0) {
          dummy_mutated = true;
          throw std::bad_alloc();
        }
        if (std::strcmp(fi, "post_mutation_throw_runtime_error") == 0) {
          dummy_mutated = true;
          throw std::runtime_error("injected post-mutation runtime_error");
        }
        if (std::strcmp(fi, "post_mutation_throw_unknown") == 0) {
          dummy_mutated = true;
          throw 42;
        }
      }
      const bool partial_post_bad_alloc = (fi && std::strcmp(fi, "post_mutation_partial_throw_bad_alloc") == 0);
      for (uint32_t i = 0; i < B; ++i) {
        if (partial_post_bad_alloc && i > 0u) {
          dummy_mutated = true;
          throw std::bad_alloc();
        }
        const auto& sd = batch.seqs[i];
        SeqState& seq = seqs_.at(sd.seq_id);
        const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(sd.sampling);
        if (sd.is_prefill_chunk) {
          if (sd.num_tokens > 0) {
            seq.token_history.insert(seq.token_history.end(),
                                     batch.token_ids + sd.token_offset,
                                     batch.token_ids + sd.token_offset + sd.num_tokens);
            seq.kv_len = static_cast<int32_t>(sd.pos_offset + sd.num_tokens);
          }
          if (sd.emit_next_token) {
            const int32_t tok = pick_dummy_token(sd.seq_id, 42);
            out_tokens->accepted_tokens[i * stride] = tok;
            if (need_lp) {
              fill_dummy_logprob(tok, sd.sampling, &out_tokens->token_logprobs[i * stride]);
            }
            out_tokens->accepted_counts[i] = 1;
            {
              memory::ScopedSuppressFlag sup_guard(suppress_prefill_publish_, false);
              publish_seq_prefix_blocks(seq);
            }
          } else {
            out_tokens->accepted_counts[i] = 0;
          }
        } else {
          const int32_t last_tok = (sd.num_tokens > 0) ? batch.token_ids[sd.token_offset] : 42;
          const bool has_mask = has_sequence_logit_mask(sd.seq_id);
          const uint32_t k = clamp_draft_k_to_context(
              sd.draft_k, caps_.max_draft_k, sd.pos_offset, caps_.max_context_len, has_mask);
          for (uint32_t j = 0; j <= k; ++j) {
            const int32_t tok = pick_dummy_token(sd.seq_id, last_tok + 1 + static_cast<int32_t>(j));
            out_tokens->accepted_tokens[i * stride + j] = tok;
            if (need_lp) {
              fill_dummy_logprob(tok, sd.sampling, &out_tokens->token_logprobs[i * stride + j]);
            }
          }
          seq.kv_len += static_cast<int32_t>(k + 1);
          out_tokens->accepted_counts[i] = k + 1;
        }
        committed_items = i + 1u;
      }
      dummy_mutated = false;
      return LOOM_OK;
    });
  }

  /* Zero-regression single-sequence fast paths (keeps M7 CUDA Graph & 763 tok/s Prefill verbatim!). */
  if (B == 1) {
    const auto& sd = batch.seqs[0];
    if (sd.token_offset + sd.num_tokens > batch.total_input_tokens) return LOOM_ERR_INVALID_ARG;
    if (sd.is_prefill_chunk) {
      const uint64_t sid = sd.seq_id;
      const uint32_t cu[2] = {0u, sd.num_tokens};
      const uint32_t po = sd.pos_offset;
      LoomPrefillBatchDesc pdesc{};
      pdesc.num_seqs = 1;
      pdesc.seq_ids = &sid;
      pdesc.cu_seqlens = cu;
      pdesc.pos_offsets = &po;
      pdesc.total_tokens = sd.num_tokens;
      pdesc.token_ids = batch.token_ids + sd.token_offset;
      int32_t first_tok = 0;
      LoomTokenLogprob* first_lp =
          (sd.emit_next_token && out_tokens->token_logprobs && sampling::want_logprobs(sd.sampling))
              ? out_tokens->token_logprobs
              : nullptr;
      /* In legacy BF16 mode publish on final chunk only; in M9 MXFP8 ring mode publish per chunk before wrap!
       * Always restore suppress_prefill_publish_ via RAII guard on every return/exception path. */
      memory::ScopedSuppressFlag sup_guard(suppress_prefill_publish_,
                                           (!use_lowbit_kv_) && (!sd.emit_next_token));
      LoomStatus st = prefill_chunk_ex(pdesc, sd.sampling, &first_tok, first_lp);
      if (st != LOOM_OK) return st;
      if (sd.emit_next_token) {
        out_tokens->accepted_counts[0] = 1;
        out_tokens->accepted_tokens[0] = first_tok;
      } else {
        out_tokens->accepted_counts[0] = 0;
      }
      return LOOM_OK;
    } else {
      if (sd.num_tokens < 1) return LOOM_ERR_INVALID_ARG;
      auto it = seqs_.find(sd.seq_id);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      if (sd.pos_offset != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
      const uint64_t sid = sd.seq_id;
      const int32_t ltok = batch.token_ids[sd.token_offset];
      const uint32_t dk = sd.draft_k;
      LoomDecodeBatchDesc ddesc{};
      ddesc.num_seqs = 1;
      ddesc.seq_ids = &sid;
      ddesc.last_token_ids = &ltok;
      ddesc.draft_k = &dk;
      ddesc.sampling = &sd.sampling;
      return decode_verify(ddesc, out_tokens);
    }
  }

  /* === Multi-Sequence Unified Mixed Batch (B >= 2: Prefill Chunks + Decode/SpecVerify!) === */
  struct UnifiedSeqWork {
    uint64_t seq_id = 0;
    SeqState* seq = nullptr;
    bool is_prefill = false;
    bool emit_next = false;
    int32_t pos0 = 0;
    int32_t tok_off = 0;
    int32_t num_toks = 0;
    int32_t K = 0;
    int32_t head_off = 0;
    int32_t head_cnt = 0;
    LoomSamplingParams sampling{};
    std::vector<int32_t> draft_toks;
  };

  std::vector<UnifiedSeqWork> work(B);
  std::vector<int32_t> flat_tokens;
  std::vector<int32_t> flat_positions;
  int32_t total_head_rows = 0;
  bool has_prefill = false;
  bool has_decode = false;
  uint32_t num_decode_seqs = 0;
  for (uint32_t i = 0; i < B; ++i) {
    if (batch.seqs[i].is_prefill_chunk) has_prefill = true;
    else {
      has_decode = true;
      ++num_decode_seqs;
    }
  }
  /* First-principles batch-aware speculative depth law for single-node DDR5-bound MoE:
   *  - Mixed Prefill + Decode (`has_prefill`): allow full K (<=5) so active Decode streams
   *    piggyback speculative tokens nearly for free on Path B!
   *  - Pure Decode `B <= 4`: cap K <= 1 so total batch stays at T <= 8 (direct SM120 FP8 GEMV +
   *    packed dec_router_pkt + minimal wasted DDR5 expert misses -> +20-31% agg throughput!).
   *  - Pure Decode `B >= 5`: cap K = 0 so T = B <= 8 with 0 DFly2 overhead, 0 rejected cold
   *    expert fetches, ~93% DDR5 IMC utilization, and 3x smoother ~140ms ITL! */
  int32_t batch_k_cap = dfly_drafter_.loaded() ? dfly_drafter_.max_draft_k() : 0;
  if (batch_adaptive_k_enabled_ && !has_prefill && num_decode_seqs >= 2) {
    batch_k_cap = (num_decode_seqs <= 4) ? std::min(batch_k_cap, 1) : 0;
  }
  const uint64_t t_step0 = pal::monotonic_ns();
  double total_draft_ms = 0.0;

  /* Pass 0: strictly validate ALL sequences in the batch BEFORE drafting or mutating ANY sequence! */
  for (uint32_t i = 0; i < B; ++i) {
    const auto& sd = batch.seqs[i];
    if (sd.token_offset + sd.num_tokens > batch.total_input_tokens) return LOOM_ERR_INVALID_ARG;
    auto it = seqs_.find(sd.seq_id);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (sd.pos_offset != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
    if (sd.is_prefill_chunk) {
      if (static_cast<uint64_t>(sd.pos_offset) + static_cast<uint64_t>(sd.num_tokens) >
          static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    } else {
      if (sd.num_tokens < 1u) return LOOM_ERR_INVALID_ARG;
      if (static_cast<uint64_t>(sd.pos_offset) + 1u > static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
  }

  for (uint32_t i = 0; i < B; ++i) {
    const auto& sd = batch.seqs[i];
    auto& w = work[i];
    w.seq_id = sd.seq_id;
    w.is_prefill = sd.is_prefill_chunk;
    w.emit_next = sd.emit_next_token;
    w.sampling = sd.sampling;

    if (sd.is_prefill_chunk) {
      has_prefill = true;
      SeqState& seq = seqs_.at(sd.seq_id);
      w.seq = &seq;
      w.pos0 = static_cast<int32_t>(sd.pos_offset);
      w.tok_off = static_cast<int32_t>(flat_tokens.size());
      w.num_toks = static_cast<int32_t>(sd.num_tokens);
      for (int32_t t = 0; t < w.num_toks; ++t) {
        flat_tokens.push_back(batch.token_ids[sd.token_offset + static_cast<uint32_t>(t)]);
        flat_positions.push_back(w.pos0 + t);
      }
      w.head_off = total_head_rows;
      w.head_cnt = sd.emit_next_token ? 1 : 0;
      total_head_rows += w.head_cnt;
    } else {
      has_decode = true;
      SeqState& seq = seqs_.at(sd.seq_id);
      w.seq = &seq;
      w.pos0 = seq.kv_len;
      const int32_t last_tok = batch.token_ids[sd.token_offset];

      int32_t K = 0;
      const bool seq_has_mask = has_sequence_logit_mask(sd.seq_id);
      const int32_t max_k_by_ctx = std::max<int32_t>(
          0, static_cast<int32_t>(caps_.max_context_len) - w.pos0 - 1);
      const int32_t eff_req_k =
          seq_has_mask ? 0 : std::min<int32_t>(std::min<int32_t>(static_cast<int32_t>(sd.draft_k), batch_k_cap), max_k_by_ctx);
      if (eff_req_k > 0 && dfly_drafter_.loaded() && seq.has_last_target_hidden) {
        const int32_t K_max = std::min<int32_t>(eff_req_k, dfly_drafter_.max_draft_k());
        K = K_max;
        if (adaptive_k_enabled_ && K_max >= 3) {
          if (seq.dyn_draft_k <= 0 || seq.dyn_draft_k > K_max || K_max > seq.last_req_k) {
            seq.dyn_draft_k = K_max;
          }
          K = std::clamp(seq.dyn_draft_k, 2, K_max);
        }
        seq.last_req_k = K_max;

        const int32_t n_dfly = dfly_drafter_.num_layers();
        std::vector<const int32_t*> sparse_hist_ptrs(static_cast<size_t>(n_dfly), nullptr);
        if (seq.dfly_hist_topk_valid && static_cast<int32_t>(seq.dfly_hist_topk.size()) == n_dfly) {
          for (int32_t di = 0; di < n_dfly; ++di) {
            sparse_hist_ptrs[static_cast<size_t>(di)] =
                static_cast<const int32_t*>(seq.dfly_hist_topk[static_cast<size_t>(di)].ptr);
          }
        }
        if (engram_prefetcher_.active()) {
          int32_t lookback[8];
          const int32_t lb_n = std::min<int32_t>(cfg_.engram_max_ngram_size - 1, 8);
          fill_engram_lookback(seq, w.pos0, lookback, lb_n);
          engram_prefetcher_.pretouch_anchor_token(last_tok, w.pos0, lookback, lb_n);
        }
        w.draft_toks.assign(static_cast<size_t>(K), 0);
        std::vector<float> dprobs(static_cast<size_t>(K), 1.0f);
        const uint64_t t_d0 = pal::monotonic_ns();
        LoomStatus dst = dfly_drafter_.draft_tokens(
            compute_stream_, w.pos0, last_tok,
            seq.last_target_hidden.ptr, embed_tokens_dev(), static_cast<const float*>(lm_head_.ptr),
            seq.hisparse, sparse_hist_ptrs, K, w.draft_toks.data(),
            lm_head_bf16_.ptr,
            lm_head_fp8_.is_fp8() ? lm_head_fp8_.fp8.ptr : nullptr,
            lm_head_fp8_.is_fp8() ? static_cast<const float*>(lm_head_fp8_.fp8_scales.ptr) : nullptr,
            dprobs.data());
        if (dst != LOOM_OK) return dst;
        total_draft_ms += static_cast<double>(pal::monotonic_ns() - t_d0) / 1e6;
        /* Per-sequence confidence trim in pure-decode multi-seq batches (B=2..4): skip low-confidence
         * speculative tokens that would otherwise inflate DDR5 cold expert misses for the whole batch! */
        if (adaptive_k_enabled_ && conf_adaptive_k_enabled_ && !has_prefill && num_decode_seqs >= 2) {
          K = speculative::trim_batch_draft_k(dprobs.data(), K, verify_cost_model_.conf_cal(), 0.45);
          w.draft_toks.resize(static_cast<size_t>(K));
        }
      }
      w.K = K;
      w.tok_off = static_cast<int32_t>(flat_tokens.size());
      w.num_toks = K + 1;
      flat_tokens.push_back(last_tok);
      flat_positions.push_back(w.pos0);
      for (int32_t j = 0; j < K; ++j) {
        flat_tokens.push_back(w.draft_toks[static_cast<size_t>(j)]);
        flat_positions.push_back(w.pos0 + 1 + j);
      }
      w.head_off = total_head_rows;
      w.head_cnt = w.num_toks;
      total_head_rows += w.head_cnt;
    }
  }

  const int32_t T_total = static_cast<int32_t>(flat_tokens.size());
  if (T_total == 0) {
    for (uint32_t i = 0; i < B; ++i) out_tokens->accepted_counts[i] = 0;
    return LOOM_OK;
  }

  /* Prepare unified batch slice descriptors for forward_batch_unified(). */
  std::vector<UnifiedForwardSlice> fwd_slices(B);
  for (uint32_t i = 0; i < B; ++i) {
    fwd_slices[i].seq = work[i].seq;
    fwd_slices[i].tok_off = work[i].tok_off;
    fwd_slices[i].num_toks = work[i].num_toks;
    fwd_slices[i].pos0 = work[i].pos0;
    fwd_slices[i].emit_tok_off = work[i].is_prefill ? (work[i].tok_off + work[i].num_toks - 1) : work[i].tok_off;
    fwd_slices[i].emit_cnt = work[i].head_cnt;
    fwd_slices[i].head_off = work[i].head_off;
  }

  /* Pre-reserve token_history and ALL staging buffers BEFORE irreversible forward_batch_unified! */
  for (uint32_t i = 0; i < B; ++i) {
    if (work[i].seq && work[i].num_toks > 0) {
      reserve_token_history(work[i].seq->token_history, static_cast<size_t>(work[i].num_toks));
    }
  }

  std::vector<int32_t> flat_preds(static_cast<size_t>(std::max(1, total_head_rows)), 0);
  std::vector<uint32_t> staged_acc_counts(B, 0u);
  std::vector<int32_t> staged_acc_tokens(static_cast<size_t>(B) * stride, 0);
  std::vector<int32_t> staged_commit_len(B, 0);
  std::vector<uint32_t> staged_hist_count(B, 0u);
  const int32_t n_dfly_layers = dfly_drafter_.loaded() ? dfly_drafter_.num_layers() : 0;

  double fwd_ms = 0.0;
  uint32_t batch_accepted_sum = 0;
  bool batch_mutated = false;
  auto poison_all_batch_seqs = [&]() noexcept -> LoomStatus {
    for (uint32_t k = 0; k < B; ++k) {
      if (work[k].seq) work[k].seq->corrupt = true;
    }
    return LOOM_ERR_SEQ_CORRUPT;
  };

  LoomStatus guarded_st = run_post_mutation_guarded(this, batch_mutated, poison_all_batch_seqs, [&]() -> LoomStatus {
    const uint64_t t_f0 = pal::monotonic_ns();
    LoomStatus st = forward_batch_unified(fwd_slices, flat_tokens.data(), flat_positions.data(),
                                          T_total, total_head_rows, flat_preds.data(),
                                          /*is_mixed_or_prefill=*/has_prefill, &batch_mutated);
    if (st != LOOM_OK) {
      if (batch_mutated) return poison_all_batch_seqs();
      return st;
    }
    fwd_ms = static_cast<double>(pal::monotonic_ns() - t_f0) / 1e6;

    /* Per-sequence verification + transactional KV rollback + DFly2 state update.
     * Stage ALL accepted counts/tokens and seq.kv_len/token_history updates until
     * every fallible post-verify step AND compute_stream_ sync succeed! */
    for (uint32_t i = 0; i < B; ++i) {
      auto& w = work[i];
      SeqState& seq = *w.seq;
      const bool seq_has_sparse_topk =
          (n_dfly_layers > 0 && fwd_slices[i].dfly_topk_captured_layers == n_dfly_layers);
      const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(w.sampling);
      const bool seq_has_mask = has_sequence_logit_mask(w.seq_id);
      const bool fast_greedy = (w.sampling.temperature <= 0.0f) && !sampling::has_logit_penalties(w.sampling) &&
                               !need_lp && !seq_has_mask;
      if (w.is_prefill) {
        staged_commit_len[i] = w.pos0 + w.num_toks;
        staged_hist_count[i] = static_cast<uint32_t>(w.num_toks);
        if (w.emit_next && w.head_cnt == 1) {
          int32_t first_tok = flat_preds[static_cast<size_t>(w.head_off)];
          if (!fast_greedy) {
            const float* row = static_cast<const float*>(scratch_.d_logits.ptr) +
                               static_cast<size_t>(w.head_off) * static_cast<size_t>(cfg_.vocab_size);
            if ((st = sample_logits_row(seq, w.seq_id, row, w.sampling, static_cast<uint64_t>(staged_commit_len[i]),
                                        &first_tok, flat_tokens.data() + w.tok_off, static_cast<size_t>(w.num_toks),
                                        need_lp ? (out_tokens->token_logprobs + i * stride) : nullptr)) != LOOM_OK) {
              return poison_all_batch_seqs();
            }
          }
          if ((st = save_seq_dfly_state(seq, w.head_off, seq_has_sparse_topk ? w.head_off : -1)) != LOOM_OK) {
            return poison_all_batch_seqs();
          }
          staged_acc_counts[i] = 1u;
          staged_acc_tokens[static_cast<size_t>(i) * stride] = first_tok;
        } else {
          staged_acc_counts[i] = 0u;
        }
      } else if (w.K == 0) {
        int32_t pred = flat_preds[static_cast<size_t>(w.head_off)];
        if (!fast_greedy) {
          const float* row = static_cast<const float*>(scratch_.d_logits.ptr) +
                             static_cast<size_t>(w.head_off) * static_cast<size_t>(cfg_.vocab_size);
          if ((st = sample_logits_row(seq, w.seq_id, row, w.sampling, static_cast<uint64_t>(w.pos0 + 1),
                                      &pred, flat_tokens.data() + w.tok_off, 1,
                                      need_lp ? (out_tokens->token_logprobs + i * stride) : nullptr)) != LOOM_OK) {
            return poison_all_batch_seqs();
          }
        }
        if ((st = save_seq_dfly_state(seq, w.head_off, seq_has_sparse_topk ? w.head_off : -1)) != LOOM_OK) {
          return poison_all_batch_seqs();
        }
        staged_commit_len[i] = w.pos0 + 1;
        staged_hist_count[i] = 1u;
        staged_acc_counts[i] = 1u;
        staged_acc_tokens[static_cast<size_t>(i) * stride] = pred;
        batch_accepted_sum += 1;
      } else {
        uint32_t accepted = 0;
        if (fast_greedy) {
          bool all_matched = true;
          for (int32_t j = 0; j < w.K; ++j) {
            const int32_t pred = flat_preds[static_cast<size_t>(w.head_off + j)];
            staged_acc_tokens[static_cast<size_t>(i) * stride + accepted] = pred;
            ++accepted;
            if (pred != w.draft_toks[static_cast<size_t>(j)]) {
              all_matched = false;
              break;
            }
          }
          if (all_matched) {
            staged_acc_tokens[static_cast<size_t>(i) * stride + accepted] =
                flat_preds[static_cast<size_t>(w.head_off + w.K)];
            ++accepted;
          }
        } else {
          st = verify_spec_linear_sampled(seq, w.seq_id, w.head_off, w.K,
                                          flat_tokens.data() + w.tok_off,
                                          w.sampling, w.pos0, &accepted,
                                          staged_acc_tokens.data() + static_cast<size_t>(i) * stride,
                                          need_lp ? (out_tokens->token_logprobs + i * stride) : nullptr);
          if (st != LOOM_OK) return poison_all_batch_seqs();
        }

        const int32_t commit_len = w.pos0 + static_cast<int32_t>(accepted);
        const int32_t source_row = w.head_off + static_cast<int32_t>(accepted) - 1;
        if ((st = save_seq_dfly_state(seq, source_row, seq_has_sparse_topk ? source_row : -1)) != LOOM_OK) {
          return poison_all_batch_seqs();
        }
        if (commit_len < w.pos0 + w.num_toks) {
          for (uint32_t l = 0; l < active_num_layers_; ++l) {
            if (!layers_[l].is_swa && l < seq.hisparse.size() && seq.hisparse[l].initialized()) {
              if (!seq.hisparse[l].rollback_to(compute_stream_, commit_len)) {
                return poison_all_batch_seqs();
              }
            }
          }
        }
        staged_commit_len[i] = commit_len;
        staged_hist_count[i] = accepted;
        staged_acc_counts[i] = accepted;
        batch_accepted_sum += accepted;
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) {
      return poison_all_batch_seqs();
    }

    /* All post-verify commits, rollbacks, and stream sync succeeded -> publish seq metadata & outputs atomically! */
    for (uint32_t i = 0; i < B; ++i) {
      auto& w = work[i];
      SeqState& seq = *w.seq;
      seq.kv_len = staged_commit_len[i];
      if (staged_hist_count[i] > 0u) {
        seq.token_history.insert(seq.token_history.end(),
                                 flat_tokens.data() + w.tok_off,
                                 flat_tokens.data() + w.tok_off + staged_hist_count[i]);
      }
      for (uint32_t j = 0; j < staged_acc_counts[i]; ++j) {
        out_tokens->accepted_tokens[i * stride + j] = staged_acc_tokens[static_cast<size_t>(i) * stride + j];
      }
      out_tokens->accepted_counts[i] = staged_acc_counts[i];
    }
    batch_mutated = false;
    return LOOM_OK;
  });
  if (guarded_st != LOOM_OK) return guarded_st;

  for (uint32_t i = 0; i < B; ++i) {
    auto& w = work[i];
    SeqState& seq = *w.seq;
    if (w.is_prefill) {
      if ((w.emit_next && w.head_cnt == 1) || use_lowbit_kv_) {
        publish_seq_prefix_blocks(seq);
      }
    } else if (w.K > 0) {
      if (adaptive_k_enabled_ && w.K >= 2) {
        update_legacy_adaptive_k(seq, w.K, seq.last_req_k, staged_acc_counts[i]);
      }
      ++spec_total_steps_;
      spec_total_accepted_ += staged_acc_counts[i];
    }
  }

  /* Single async expert cache promotion per unified step (HorizonVM 3-tier L2/L3 resolver!). */
  const uint32_t n_prom = launch_async_promote(/*is_prefill=*/(has_prefill && !has_decode), 0u, 256u);

  const double step_ms = static_cast<double>(pal::monotonic_ns() - t_step0) / 1e6;
  if (profile_enabled_) {
    std::fprintf(stderr,
                 "[Loom][Unified] B=%u T=%d (prefill=%d decode=%d) | draft=%.2f ms fwd=%.2f ms "
                 "[d2h=%.2f part=%.2f gpu_moe=%.2f cpu_prep=%.2f cpu_moe=%.2f cpu_h2d=%.2f] tot=%.2f ms | "
                 "acc=%u | hit=%.1f%% (uHit=%u uMiss=%u aHit=%u aMiss=%u) | prom=%u\n",
                 B, T_total, has_prefill ? 1 : 0, has_decode ? 1 : 0,
                 total_draft_ms, fwd_ms,
                 step_prof_.d2h_wait_ms, step_prof_.part_ms, step_prof_.gpu_moe_enq_ms,
                 step_prof_.cpu_prep_ms, step_prof_.cpu_moe_ms, step_prof_.cpu_red_h2d_ms,
                 step_ms, batch_accepted_sum,
                 expert_cache_.step_hit_rate() * 100.0,
                 step_prof_.uniq_hits, step_prof_.uniq_misses,
                 step_prof_.assign_hits, step_prof_.assign_misses, n_prom);
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::forward_batch_unified(std::vector<UnifiedForwardSlice>& slices,
                                 const int32_t* flat_tokens,
                                 const int32_t* flat_positions,
                                 int32_t T_total,
                                 int32_t M_head,
                                 int32_t* out_preds,
                                 bool is_mixed_or_prefill,
                                 bool* out_mutated) {
  /* out_mutated is a strictly monotonic latch (caller initializes false; callee only ever sets true). */
  for (const auto& sl : slices) {
    LoomStatus st = ensure_seq_kv(*sl.seq, sl.pos0 + sl.num_toks, sl.num_toks);
    if (st != LOOM_OK) return st;
  }
  LoomStatus st = ensure_scratch(T_total);
  if (st != LOOM_OK) return st;
  if (M_head > 0) {
    st = ensure_head_scratch(M_head);
    if (st != LOOM_OK) return st;
  }

  auto& s = scratch_;
  if (dfly_drafter_.loaded()) {
    s.dfly_step_topk_captured.assign(static_cast<size_t>(dfly_drafter_.num_layers()), 0u);
    s.dfly_step_topk_rows = M_head;
    if (M_head > 0) {
      const int32_t R = std::max(1, cfg_.compressed_indexer_compress_ratio);
      const int32_t topk_w = (hisparse_group_budget_ + 1) * R;
      const size_t snap_bytes = static_cast<size_t>(M_head) * static_cast<size_t>(topk_w) * sizeof(int32_t);
      if (s.d_dfly_step_topk.size() != static_cast<size_t>(dfly_drafter_.num_layers())) {
        s.d_dfly_step_topk.resize(static_cast<size_t>(dfly_drafter_.num_layers()));
      }
      for (int32_t di = 0; di < dfly_drafter_.num_layers(); ++di) {
        if (s.d_dfly_step_topk[static_cast<size_t>(di)].bytes < snap_bytes) {
          if (!s.d_dfly_step_topk[static_cast<size_t>(di)].alloc(snap_bytes, &vram_used_bytes_)) {
            return LOOM_ERR_OOM_VRAM;
          }
        }
      }
    }
  }

  if (profile_enabled_) step_prof_ = StepProfile{};
  expert_cache_.begin_step(/*prepare_lookahead_victims=*/(dualbus_pct_ > 0 && !is_mixed_or_prefill), 256u);
  reset_step_lookahead_state(nullptr, 0);
  shuttle_.begin_expert_step();
  shuttle_.begin_forward_step(copy_stream_);

  /* 0. Launch 16-thread parallel pread() Engram prefetch for ALL sequences at Layer 0 entry! */
  if (engram_prefetcher_.active()) {
    const int32_t lb_depth = std::min<int32_t>(std::max(0, cfg_.engram_max_ngram_size - 1), 8);
    std::vector<int32_t> flat_lb(slices.size() * static_cast<size_t>(lb_depth), -1);
    std::vector<blocks::AsyncEngramPrefetcher::SeqSlice> eng_slices;
    eng_slices.reserve(slices.size());
    for (size_t si = 0; si < slices.size(); ++si) {
      const auto& sl = slices[si];
      const int32_t lb_off = static_cast<int32_t>(si) * lb_depth;
      if (lb_depth > 0) fill_engram_lookback(*sl.seq, sl.pos0, flat_lb.data() + lb_off, lb_depth);
      eng_slices.push_back({sl.tok_off, sl.num_toks, sl.pos0, lb_off, lb_depth});
    }
    engram_prefetcher_.submit_batch(flat_tokens, T_total,
                                    flat_lb.empty() ? nullptr : flat_lb.data(),
                                    static_cast<int32_t>(flat_lb.size()),
                                    eng_slices.data(), static_cast<int32_t>(eng_slices.size()));
  }

  const int32_t D = cfg_.hidden_size;
  const int32_t HC = cfg_.hc_mult;
  std::memcpy(s.h_step_tokens.as<int32_t>(), flat_tokens, static_cast<size_t>(T_total) * sizeof(int32_t));
  std::memcpy(s.h_step_positions.as<int32_t>(), flat_positions, static_cast<size_t>(T_total) * sizeof(int32_t));
  if (loom_cuda_memcpy_h2d(compute_stream_, s.d_token_ids.ptr, s.h_step_tokens.as<void>(),
                           static_cast<size_t>(T_total) * 4) != 0 ||
      loom_cuda_memcpy_h2d(compute_stream_, s.d_positions.ptr, s.h_step_positions.as<void>(),
                           static_cast<size_t>(T_total) * 4) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 1. Batched Token Embedding -> 4-stream iHC residual [T_total, 4, 3072] */
  if (loom_cuda_embed_lookup_ihc(compute_stream_, embed_tokens_dev(),
                                 static_cast<const int32_t*>(s.d_token_ids.ptr),
                                 T_total, cfg_.vocab_size, D, HC, s.d_residual.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (out_mutated) *out_mutated = true;

  /* 2. 42 Decoder Layers (Batched Dense/MoE + Ragged Per-Seq Attention, Hardware-Agnostic Loom Shuttle Lease!) */
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto layer_lease = shuttle_.acquire_layer(l, compute_stream_, copy_stream_);
    if (!layer_lease.ok) return LOOM_ERR_CUDA;
    if (layer_lease.rebound) {
      bind_layer_blob(l, layer_lease.l1_ptr);
    }
    LayerLeaseGuard lease_guard{&shuttle_, layer_lease, compute_stream_};

    const Hy4LayerGpu& lg = layers_[l];
    if (lg.engram.present) {
      if ((st = run_engram_layer_unified(lg, slices, flat_tokens, T_total)) != LOOM_OK) return st;
    }

    const int32_t H = lg.num_heads;
    const int32_t NOPE = lg.qk_nope_dim;
    const int32_t ROPE = lg.qk_rope_dim;
    const int32_t QK = NOPE + ROPE;
    const int32_t KV_RANK = cfg_.kv_lora_rank;

    /* 2a. Batched Pre-Attention Projections across ALL T_total tokens! */
    const bool allow_unified_mxfp8 = (!is_mixed_or_prefill && T_total >= 1 && T_total <= 32);
    if ((st = run_mla_pre_proj(compute_stream_, lg, T_total, /*use_dual_qkv=*/allow_unified_mxfp8)) != LOOM_OK) {
      return st;
    }

    /* 2b. Ragged Per-Sequence Attention Core (SWA or DSA HiSparse KV)! */
    const size_t kvc_row = static_cast<size_t>(KV_RANK) * 2ULL;
    const size_t kpe_row = static_cast<size_t>(ROPE) * 2ULL;
    if (lg.is_swa) {
      const size_t kva_row = static_cast<size_t>(KV_RANK + ROPE) * 2ULL;
      for (const auto& sl : slices) {
        const int32_t Ti = sl.num_toks;
        const int32_t new_kv = sl.pos0 + Ti;
        const void* kva_i = static_cast<const uint8_t*>(s.d_kv_a.ptr) + static_cast<size_t>(sl.tok_off) * kva_row;
        const int32_t* pos_i = static_cast<const int32_t*>(s.d_positions.ptr) + sl.tok_off;
        const void* qa_i = static_cast<const uint8_t*>(s.d_q_abs.ptr) + static_cast<size_t>(sl.tok_off) * H * KV_RANK * 2ULL;
        const void* qp_i = static_cast<const uint8_t*>(s.d_q.ptr) + (static_cast<size_t>(sl.tok_off) * H * QK + NOPE) * 2ULL;
        void* out_i = static_cast<uint8_t*>(s.d_out_lat.ptr) + static_cast<size_t>(sl.tok_off) * H * KV_RANK * 2ULL;
        void* dst_mx = use_lowbit_kv_ ? sl.seq->swa_kv_mxfp8[l].ptr : nullptr;
        void* dst_kvc = use_lowbit_kv_ ? nullptr : (static_cast<uint8_t*>(sl.seq->swa_kv_c[l].ptr) + static_cast<size_t>(sl.pos0) * kvc_row);
        void* dst_kpe = use_lowbit_kv_ ? nullptr : (static_cast<uint8_t*>(sl.seq->swa_k_pe[l].ptr) + static_cast<size_t>(sl.pos0) * kpe_row);
        if ((st = run_kv_norm_rope_write(compute_stream_, lg, kva_i, pos_i, use_lowbit_kv_ ? pos_i : nullptr,
                                         Ti, sl.seq->swa_ring_cap, dst_mx, dst_kvc, dst_kpe)) != LOOM_OK ||
            (st = run_mla_dense_attn(compute_stream_, lg, qa_i, qp_i, pos_i, Ti, nullptr, new_kv,
                                     sl.seq->swa_ring_cap, cfg_.sliding_window, nullptr, dst_mx,
                                     use_lowbit_kv_ ? nullptr : sl.seq->swa_kv_c[l].ptr,
                                     use_lowbit_kv_ ? nullptr : sl.seq->swa_k_pe[l].ptr, out_i)) != LOOM_OK) {
          return st;
        }
      }
    } else {
      if ((st = run_kv_norm_rope_write(compute_stream_, lg, s.d_kv_a.ptr,
                                       static_cast<const int32_t*>(s.d_positions.ptr), nullptr, T_total,
                                       /*ring_cap=*/0, s.d_new_kv_mxfp8.ptr, s.d_new_kv_c.ptr,
                                       s.d_new_k_pe.ptr)) != LOOM_OK) {
        return st;
      }
      const auto iv = lg.indexer.present ? lg.indexer.view() : blocks::CompressedIndexerWeightsView{};
      if (lg.indexer.present &&
          (loom_cuda_gemm_bf16(compute_stream_, s.d_normed.ptr, iv.token_key_proj, nullptr,
                               T_total, 128, D, 1.0f, 0.0f, s.d_idx_tok_k.ptr) != 0 ||
           loom_cuda_rmsnorm_bf16(compute_stream_, s.d_idx_tok_k.ptr, iv.token_key_norm,
                                  T_total, 128, cfg_.rms_norm_eps, s.d_idx_tok_k_norm.ptr) != 0)) {
        return LOOM_ERR_CUDA;
      }
      const size_t mxfp8_row = loom_mxfp8_kv_row_bytes(KV_RANK, ROPE);
      for (auto& sl : slices) {
        const int32_t Ti = sl.num_toks;
        const int32_t new_kv = sl.pos0 + Ti;
        auto& hpool = sl.seq->hisparse[l];
        const void* nkvc_i = static_cast<const uint8_t*>(s.d_new_kv_c.ptr) + static_cast<size_t>(sl.tok_off) * kvc_row;
        const void* nkpe_i = static_cast<const uint8_t*>(s.d_new_k_pe.ptr) + static_cast<size_t>(sl.tok_off) * kpe_row;
        const void* nmx_i = static_cast<const uint8_t*>(s.d_new_kv_mxfp8.ptr) + static_cast<size_t>(sl.tok_off) * mxfp8_row;
        const bool app_ok = use_lowbit_kv_
                                ? hpool.append_kv_mxfp8(compute_stream_, sl.pos0, Ti, nmx_i)
                                : hpool.append_kv(compute_stream_, sl.pos0, Ti, nkvc_i, nkpe_i);
        if (!app_ok) return LOOM_ERR_OOM_VRAM;

        if (lg.indexer.present) {
          const void* tk_i = static_cast<const uint8_t*>(s.d_idx_tok_k_norm.ptr) +
                             static_cast<size_t>(sl.tok_off) * 128ULL * 2ULL;
          if (!hpool.update_indexer_groups(compute_stream_, sl.pos0, Ti, tk_i, iv,
                                           cfg_.rms_norm_eps, lg.rope_theta,
                                           s.d_idx_raw_groups.ptr, s.d_idx_grp_pos.ptr)) {
            return LOOM_ERR_CUDA;
          }
        }
        const void* qa_i = static_cast<const uint8_t*>(s.d_q_abs.ptr) + static_cast<size_t>(sl.tok_off) * H * KV_RANK * 2ULL;
        const void* qp_i = static_cast<const uint8_t*>(s.d_q.ptr) + (static_cast<size_t>(sl.tok_off) * H * QK + NOPE) * 2ULL;
        const int32_t* pos_i = static_cast<const int32_t*>(s.d_positions.ptr) + sl.tok_off;
        void* out_i = static_cast<uint8_t*>(s.d_out_lat.ptr) + static_cast<size_t>(sl.tok_off) * H * KV_RANK * 2ULL;
        if (!(lg.indexer.present && hpool.should_use_sparse(new_kv) && hpool.num_complete_groups() > 0)) {
          if ((st = run_mla_dense_attn(compute_stream_, lg, qa_i, qp_i, pos_i, Ti, nullptr, new_kv,
                                       /*ring_cap=*/0, 0, nullptr, hpool.hot_kv_mxfp8_dev(),
                                       hpool.hot_kv_c_dev(), hpool.hot_k_pe_dev(), out_i)) != LOOM_OK) {
            return st;
          }
        } else {
          const void* q_c_i = static_cast<const uint8_t*>(s.d_q_c.ptr) + static_cast<size_t>(sl.tok_off) * cfg_.q_lora_rank * 2ULL;
          const void* norm_i = static_cast<const uint8_t*>(s.d_normed.ptr) + static_cast<size_t>(sl.tok_off) * D * 2ULL;
          bool dfly_cap = false;
          if ((st = run_dsa_sparse_attend(compute_stream_, l, lg, hpool, qa_i, qp_i, q_c_i, norm_i, pos_i,
                                          sl.pos0, Ti, new_kv, nmx_i, nkvc_i, nkpe_i, out_i,
                                          /*allow_gpu_fastpath=*/false, /*warm_seed_last=*/false,
                                          /*dfly_src_row0=*/sl.emit_tok_off - sl.tok_off,
                                          /*dfly_cnt=*/sl.emit_cnt, /*dfly_dst_row=*/sl.head_off,
                                          /*dfly_alloc_rows=*/0, &dfly_cap)) != LOOM_OK) {
            return st;
          }
          if (dfly_cap) ++sl.dfly_topk_captured_layers;
        }
      }
    }

    /* 2c. Batched Post-Attention Projections + iHC + MLP Pre across ALL T_total tokens! */
    if ((st = run_post_attn_to_mlp_norm(compute_stream_, lg, T_total, /*allow_mxfp8_reuse=*/allow_unified_mxfp8)) != LOOM_OK) {
      return st;
    }

    /* 2d. Unified Batched MLP / LatentMoE across ALL T_total tokens + combine norm + iHC post! */
    void* mlp_in = s.d_shared_out.ptr;
    if (lg.is_dense_mlp) {
      if ((st = run_dense_mlp_block(compute_stream_, lg, T_total, mlp_in)) != LOOM_OK) return st;
    } else if ((st = run_latent_moe_layer(l, lg, T_total, /*router_already_computed=*/false,
                                          /*d2h_already_emitted=*/false,
                                          /*is_first_prefill_chunk=*/is_mixed_or_prefill,
                                          /*is_prefill_step=*/is_mixed_or_prefill)) != LOOM_OK) {
      return st;
    }
    if ((st = run_combine_norm_and_ihc_post(compute_stream_, lg, T_total, mlp_in)) != LOOM_OK) return st;
    loom_cuda_stream_query(compute_stream_);
  }

  /* 3. Batched Final Head on ONLY the M_head emitted rows across all sequences! */
  if (M_head > 0) {
    const size_t res_row_bytes = static_cast<size_t>(HC) * static_cast<size_t>(D) * 2ULL;
    for (const auto& sl : slices) {
      if (sl.emit_cnt <= 0) continue;
      const void* src_r = static_cast<const uint8_t*>(s.d_residual.ptr) +
                          static_cast<size_t>(sl.emit_tok_off) * res_row_bytes;
      void* dst_r = static_cast<uint8_t*>(s.d_residual_tmp.ptr) +
                    static_cast<size_t>(sl.head_off) * res_row_bytes;
      if (loom_cuda_memcpy_d2d(compute_stream_, dst_r, src_r,
                               static_cast<size_t>(sl.emit_cnt) * res_row_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if ((st = run_final_head_argmax(compute_stream_, s.d_residual_tmp.ptr, M_head)) != LOOM_OK) return st;
    if (loom_cuda_memcpy_d2h(compute_stream_, s.h_next_tok.as<void>(), s.d_next_tok.ptr,
                             static_cast<size_t>(M_head) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
  if (engram_prefetcher_.active()) {
    engram_prefetcher_.wait_all();
  }
  if (M_head > 0 && out_preds) {
    std::memcpy(out_preds, s.h_next_tok.as<int32_t>(), static_cast<size_t>(M_head) * sizeof(int32_t));
  }
  return LOOM_OK;
}


}  // namespace loom
