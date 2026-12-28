#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

namespace {

constexpr int32_t kPrefillChunkSize = 128;

}  // namespace

LoomStatus Qwen4FlashModel::forward_tokens(Qwen4SeqState& seq,
                                           const int32_t* host_token_ids,
                                           int32_t T,
                                           bool emit_next_token,
                                           bool sync_mtp_cache,
                                           const LoomSamplingParams& sampling,
                                           int32_t* out_next_token,
                                           bool ple_already_staged,
                                           LoomTokenLogprob* out_logprob) {
  if (T <= 0) return LOOM_OK;

  LoomStatus st = wait_rollback_on_main_stream();
  if (st != LOOM_OK) return st;
  st = wait_dflash2_commit_on_main_stream();
  if (st != LOOM_OK) return st;
  const bool stage_spec_single = (!sync_mtp_cache && T == 1 && (mtp_.enabled || dflash2_.enabled));
  if (!stage_spec_single) {
    st = flush_batch_spec_sync(seq);
    if (st != LOOM_OK) return st;
  }
  st = ensure_scratch(T);
  if (st != LOOM_OK) return st;
  const int32_t start_pos = seq.seq_len;
  st = ensure_seq_qsa_capacity(seq, start_pos + T);
  if (st != LOOM_OK) return st;
  reserve_token_history(seq.token_history, static_cast<size_t>(T));

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);

  const bool capture_dflash2 =
      (sync_mtp_cache && dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx && (start_pos + T <= dflash2_max_ctx_len_));
  if (capture_dflash2) {
    st = ensure_dflash2_kv_capacity(seq, start_pos + T);
    if (st != LOOM_OK) return st;
  }

  if (!stage_spec_single) {
    const int32_t saved_mtp_len = seq.mtp_seq_len;
    const bool saved_mtp_prefetch = seq.mtp_has_prefetched_t1;
    const int32_t saved_mtp_groups = seq.mtp_qsa_cache.num_compressed_groups;
    /* If a previous speculative step prefetched slot (start_pos - 1) for a different anchor token, roll it back. */
    if (sync_mtp_cache && mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.mtp_seq_len == start_pos &&
        start_pos > 0 &&
        (seq.mtp_has_prefetched_t1 && seq.mtp_prefetched_anchor != host_token_ids[0])) {
      seq.mtp_seq_len = start_pos - 1;
      seq.mtp_qsa_cache.num_compressed_groups =
          std::min<int32_t>(seq.mtp_qsa_cache.num_compressed_groups, seq.mtp_seq_len / R);
    }
    seq.mtp_has_prefetched_t1 = false;

    /* If chunked prefill continues from an earlier chunk, feed (last_backbone_h, host_token_ids[0]) to MTP KV. */
    if (sync_mtp_cache && mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.has_last_backbone_h &&
        seq.mtp_seq_len == start_pos - 1) {
      st = run_mtp_step(seq, seq.last_backbone_h.ptr, &host_token_ids[0], seq.mtp_seq_len, 1,
                        /*emit_last_draft=*/false, nullptr, nullptr);
      if (st != LOOM_OK) {
        seq.mtp_seq_len = saved_mtp_len;
        seq.mtp_has_prefetched_t1 = saved_mtp_prefetch;
        seq.mtp_qsa_cache.num_compressed_groups = saved_mtp_groups;
        return st;
      }
    }
  }
  const bool stage_dflash2_single =
      (stage_spec_single && dflash2_.enabled && !seq.dflash2_disabled_for_long_ctx &&
       scratch_.dflash2_aux_h.ptr != nullptr && start_pos < dflash2_max_ctx_len_);
  bool mutated = true;
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };
  const bool k0_greedy =
      (sampling.temperature <= 0.0f) && !sampling::has_logit_penalties(sampling) &&
      !(out_logprob && sampling::want_logprobs(sampling)) && !has_sequence_logit_mask(seq.seq_id);
  const bool fused_k0_lm =
      (T == 1 && emit_next_token && out_next_token && k0_greedy && !profile_stages_ &&
       cuda_graph_enabled_ && !unified_memory_ && (!experts_l1_cached_ || experts_l1_indirect_) &&
       !experts_l3_tiered_ && !embed_l3_ondemand_ && !seq.has_vision() &&
       (stage_spec_single || (!capture_dflash2 && !(sync_mtp_cache && mtp_.enabled))));
  return run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    st = run_backbone_tokens(seq, host_token_ids, start_pos, T, /*save_verify_inputs=*/false,
                             profile_stages_ && T == 1, ple_already_staged, capture_dflash2 || stage_dflash2_single,
                             /*ple_async_inflight=*/false, nullptr, /*include_lm_mode=*/fused_k0_lm ? -1 : 0);
    if (st != LOOM_OK) return fail_corrupt();

    const int32_t new_seq_len = start_pos + T;
    const void* last_h = static_cast<const uint8_t*>(scratch_.h.ptr) +
                         static_cast<size_t>(T - 1) * static_cast<size_t>(HCD) * 2;
    if (stage_spec_single) {
      /* Non-speculative single-token decode (draft_k == 0): stage MTP/DFlash2 hidden states into the
       * bounded kBatchSpecFlush buffer so returning to draft_k > 0 recovers full-speed DFlash2/MTP! */
      if (!last_step_ran_fused_lm_) {
        if ((emit_next_token && out_next_token) || (stage_dflash2_single && dflash2_.needs_final_layer_aux)) {
          st = run_hc_pre(final_hc_, last_h, 1, scratch_.final_h.ptr, scratch_.h_norm.ptr, nullptr);
          if (st != LOOM_OK) return fail_corrupt();
        }
        if (stage_dflash2_single && dflash2_.needs_final_layer_aux) {
          st = copy_dflash2_aux_if_target(active_num_layers_ - 1u, scratch_.final_h.ptr, 1);
          if (st != LOOM_OK) return fail_corrupt();
        }
      }
      st = stage_batch_spec_row(seq, start_pos, host_token_ids[0], last_h,
                                stage_dflash2_single ? scratch_.dflash2_aux_h.ptr : nullptr);
      if (st != LOOM_OK) return fail_corrupt();

      int32_t sampled_tok = cfg_.eos_token_id;
      if (emit_next_token && out_next_token) {
        if (last_step_ran_fused_lm_) {
          if (last_step_used_mapped_signal_) {
            if (loom_dev_wait_mapped_signal(stream_, static_cast<const uint32_t*>(d_step_flag_mapped_.host_ptr),
                                            step_signal_seq_, /*timeout_ms=*/2000u) != 0) {
              return fail_corrupt();
            }
            sampled_tok = static_cast<const int32_t*>(d_step_pkt_mapped_.host_ptr)[0];
          } else {
            if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
            sampled_tok = h_verify_argmax_pin_.as<int32_t>()[0];
          }
        } else {
          st = run_dense_linear_f32out(lm_head_, scratch_.final_h.ptr, 1, static_cast<float*>(scratch_.logits_f32.ptr));
          if (st != LOOM_OK) return fail_corrupt();
          st = sample_from_logits(seq, sampling, static_cast<uint64_t>(new_seq_len), &sampled_tok,
                                  host_token_ids, static_cast<size_t>(T), out_logprob);
          if (st != LOOM_OK) return fail_corrupt();
        }
      } else {
        if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
      }
      /* Non-speculative single-token decode (K=0): keep ShuttleGPU-LRU L1 expert cache hot! */
      if (experts_l1_indirect_) {
        st = maintain_indirect_l1_experts();
        if (st != LOOM_OK) return fail_corrupt();
      }
      if (static_cast<int32_t>(seq.batch_mtp_toks.size()) >= Qwen4SeqState::kBatchSpecFlush ||
          seq.batch_dflash2_count >= Qwen4SeqState::kBatchSpecFlush) {
        st = flush_batch_spec_sync(seq);
        if (st != LOOM_OK) return fail_corrupt();
      }
      seq.seq_len = new_seq_len;
      seq.token_history.insert(seq.token_history.end(), host_token_ids, host_token_ids + T);
      seq.release_consumed_vision_embeddings();
      if (emit_next_token && out_next_token) *out_next_token = sampled_tok;
      mutated = false;
      return LOOM_OK;
    }

    if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx) {
      if (loom_cuda_copy_strided_bf16(stream_, last_h, HCD, 0, seq.last_backbone_h.ptr, HCD, 0, 1, HCD) != 0) {
        return fail_corrupt();
      }
      seq.has_last_backbone_h = true;
    }

    /* If DFlash2 is active during prefill, commit target features into 5L DFlash2 SWA KV! */
    const bool computed_all_final_h = (capture_dflash2 && dflash2_.needs_final_layer_aux);
    if (capture_dflash2) {
      if (dflash2_.needs_final_layer_aux) {
        st = run_hc_pre(final_hc_, scratch_.h.ptr, T, scratch_.dflash2_final_h_all.ptr, scratch_.h_norm.ptr, nullptr);
        if (st != LOOM_OK) return fail_corrupt();
        st = copy_dflash2_aux_if_target(active_num_layers_ - 1u, scratch_.dflash2_final_h_all.ptr, T);
        if (st != LOOM_OK) return fail_corrupt();
      }
      st = dflash2_commit_context_kv(seq, start_pos, T);
      if (st != LOOM_OK) return fail_corrupt();
    }

    int32_t sampled_tok = cfg_.eos_token_id;
    if (emit_next_token && out_next_token) {
      if (last_step_ran_fused_lm_) {
        if (last_step_used_mapped_signal_) {
          if (loom_dev_wait_mapped_signal(stream_, static_cast<const uint32_t*>(d_step_flag_mapped_.host_ptr),
                                          step_signal_seq_, /*timeout_ms=*/2000u) != 0) {
            return fail_corrupt();
          }
          sampled_tok = static_cast<const int32_t*>(d_step_pkt_mapped_.host_ptr)[0];
        } else {
          if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
          sampled_tok = h_verify_argmax_pin_.as<int32_t>()[0];
        }
      } else {
        const void* last_final_h = scratch_.final_h.ptr;
        if (computed_all_final_h) {
          last_final_h = static_cast<const uint8_t*>(scratch_.dflash2_final_h_all.ptr) +
                         static_cast<size_t>(T - 1) * static_cast<size_t>(D) * 2;
        } else {
          /* Final Hyper-Connection Mixer on the last token only ([1, 8192] -> [1, 2048]) + LM Head. */
          st = run_hc_pre(final_hc_, last_h, 1, scratch_.final_h.ptr, scratch_.h_norm.ptr, nullptr);
          if (st != LOOM_OK) return fail_corrupt();
        }

        st = run_dense_linear_f32out(lm_head_, last_final_h, 1, static_cast<float*>(scratch_.logits_f32.ptr));
        if (st != LOOM_OK) return fail_corrupt();
        st = sample_from_logits(seq, sampling, static_cast<uint64_t>(new_seq_len), &sampled_tok,
                                host_token_ids, static_cast<size_t>(T), out_logprob);
        if (st != LOOM_OK) return fail_corrupt();
      }
    }

    /* Populate MTP QSA KV cache across prefill pairs (h[0..T-2], tok[1..T-1]) so speculative decode starts warm! */
    if (sync_mtp_cache && mtp_.enabled && !seq.mtp_disabled_for_long_ctx && T > 1 && seq.mtp_seq_len == start_pos) {
      st = run_mtp_step(seq, scratch_.h.ptr, host_token_ids + 1, seq.mtp_seq_len, T - 1,
                        /*emit_last_draft=*/false, nullptr, nullptr);
      if (st != LOOM_OK) return fail_corrupt();
      if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
    } else if (!(emit_next_token && out_next_token)) {
      if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
    }
    if (T == 1 && emit_next_token && experts_l1_indirect_) {
      st = maintain_indirect_l1_experts();
      if (st != LOOM_OK) return fail_corrupt();
    }
    seq.seq_len = new_seq_len;
    seq.token_history.insert(seq.token_history.end(), host_token_ids, host_token_ids + T);
    const int32_t vision_consumed =
        (mtp_.enabled && !seq.mtp_disabled_for_long_ctx)
            ? std::min<int32_t>(seq.seq_len, seq.mtp_seq_len + 1)
            : seq.seq_len;
    seq.release_consumed_vision_embeddings(vision_consumed);
    if (emit_next_token && out_next_token) *out_next_token = sampled_tok;
    mutated = false;
    return LOOM_OK;
  });
}

LoomStatus Qwen4FlashModel::forward_prefill_chunks(Qwen4SeqState& seq,
                                                   const int32_t* host_token_ids,
                                                   uint32_t len,
                                                   bool emit_last,
                                                   bool sync_mtp_cache,
                                                   const LoomSamplingParams& sampling,
                                                   int32_t* out_next_token,
                                                   LoomTokenLogprob* out_logprob) {
  if (len == 0u) return LOOM_OK;

  /* Use 512-token prefill chunks on Full-Resident CUDA & UMA GPUs (unlocks SM120 NVFP4 TensorCore MoE,
   * Metal 4 MPP grouped MoE with 4x larger expert batching, and 2x-4x weight-read amortization!) while
   * keeping 128-token chunks on L1-cached / L3-tiered setups. */
  const uint32_t chunk_sz = (!experts_l1_cached_ && !experts_l3_tiered_)
                                ? 512u
                                : static_cast<uint32_t>(kPrefillChunkSize);

  /* Double-buffer Layer-1 PLE NVMe preads across multi-chunk prefill (or inline ~50 us L2-RAM gather!). */
  const Qwen4PleWeights* ple_l1 = (len > chunk_sz) ? find_single_l1_ple(layers_, active_num_layers_) : nullptr;

  /* Periodic GDN+Conv+PLE Radix checkpoints during long prefills: enables 0-ULP zero-copy
   * mid-prefix branch hits at every interval boundary (2048 <=16K, 8192 <=64K, 16384 >64K)! */
  const int32_t total_expected = seq.seq_len + static_cast<int32_t>(len);
  const int32_t eff_ckpt_interval =
      (prefix_checkpoint_interval_ > 0 && seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0 &&
       prefix_cache_budget_bytes_ > 0 && !seq.has_vision())
          ? ((total_expected > 65536)
                 ? std::max<int32_t>(prefix_checkpoint_interval_, 16384)
                 : ((total_expected > 16384) ? std::max<int32_t>(prefix_checkpoint_interval_, 8192)
                                             : prefix_checkpoint_interval_))
          : 0;
  auto pick_chunk_at = [&](int32_t cur_seq_len, uint32_t rem) -> uint32_t {
    uint32_t c = std::min<uint32_t>(chunk_sz, rem);
    if (eff_ckpt_interval > 0) {
      const int32_t to_ckpt = ((cur_seq_len / eff_ckpt_interval) + 1) * eff_ckpt_interval - cur_seq_len;
      if (to_ckpt > 0 && static_cast<uint32_t>(to_ckpt) < c && static_cast<uint32_t>(to_ckpt) < rem) {
        c = static_cast<uint32_t>(to_ckpt);
      }
    }
    return c;
  };
  auto maybe_save_interval_checkpoint = [&](bool is_last) -> LoomStatus {
    /* Only skip on the final chunk of the ENTIRE prompt (emit_last=true), NOT on intermediate
     * scheduler prefill chunks (emit_last=false) whose end lands right on 16K/32K/64K/112K! */
    if ((is_last && emit_last) || eff_ckpt_interval <= 0) return LOOM_OK;
    if (seq.seq_len >= eff_ckpt_interval && (seq.seq_len % eff_ckpt_interval) == 0 &&
        prefix_cache_budget_bytes_ >= (256ULL << 20)) {
      return save_prefix_snapshot(seq, /*radix_only_checkpoint=*/true);
    }
    return LOOM_OK;
  };

  if (ple_l1) {
    const size_t n_heads = static_cast<size_t>(cfg_.ple_num_heads());
    const size_t ple_tok_bytes = static_cast<size_t>(cfg_.ple_embed_dim);
    const std::vector<int32_t> old_ple_prev = seq.ple_prev_tokens;
    std::vector<int64_t> all_rows;
    compute_ple_ngram_rows(*ple_l1, seq.ple_prev_tokens, host_token_ids, static_cast<int32_t>(len), all_rows);
    bool any_chunk_mutated = false;
    struct PrefillPleGuard {
      Qwen4SeqState& s;
      const std::vector<int32_t>& saved_ple;
      bool& mutated;
      bool armed = true;
      ~PrefillPleGuard() {
        if (armed && !mutated) {
          s.ple_prev_tokens = saved_ple;
        }
      }
    } prefill_ple_guard{seq, old_ple_prev, any_chunk_mutated, true};
    LoomStatus st = ensure_scratch(static_cast<int32_t>(chunk_sz));
    if (st != LOOM_OK) return st;

    const bool l2_res = ple_l1->l2_ram_resident;
    uint8_t* l2_hbuf = l2_res ? ensure_host_ple_buf(static_cast<size_t>(chunk_sz) * ple_tok_bytes) : nullptr;
    if (l2_res && !l2_hbuf) return LOOM_ERR_OOM_HOST;
    std::vector<uint8_t> ple_buf[2];
    std::atomic<bool> ok_flag[2];
    if (!l2_res) {
      ple_buf[0].resize(static_cast<size_t>(chunk_sz) * ple_tok_bytes);
      ple_buf[1].resize(static_cast<size_t>(chunk_sz) * ple_tok_bytes);
      ok_flag[0].store(true, std::memory_order_relaxed);
      ok_flag[1].store(true, std::memory_order_relaxed);
    }
    uint32_t cur_chunk = pick_chunk_at(seq.seq_len, len);
    if (!l2_res) {
      start_ple_pread_async(*ple_l1, all_rows.data(), static_cast<size_t>(cur_chunk) * n_heads,
                            ple_buf[0].data(), ok_flag[0]);
    }

    auto fail_chunk = [&](LoomStatus err) noexcept -> LoomStatus {
      if (any_chunk_mutated) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
      return err;
    };
    auto poison_ple_seq = [&]() noexcept { seq.corrupt = true; };
    bool ple_io_inflight = !l2_res;
    struct PleIoDrainGuard {
      const Qwen4PleWeights* ple;
      bool& inflight;
      ~PleIoDrainGuard() {
        if (ple && inflight) {
          ple->wait_parallel_io();
          inflight = false;
        }
      }
    } ple_io_guard{ple_l1, ple_io_inflight};

    return run_post_mutation_guarded(this, any_chunk_mutated, poison_ple_seq, [&]() -> LoomStatus {
      uint32_t off = 0;
      int slot = 0;
      while (off < len) {
        const uint32_t chunk = cur_chunk;
        const uint32_t next_off = off + chunk;
        const bool is_last = (next_off == len);
        const uint64_t tw0 = pal::monotonic_ns();
        const uint8_t* src_ple = l2_hbuf;
        if (l2_res) {
          if (!gather_ple_fp8_l2(*ple_l1, all_rows.data() + static_cast<size_t>(off) * n_heads,
                                 static_cast<size_t>(chunk) * n_heads, l2_hbuf)) {
            return fail_chunk(LOOM_ERR_IO);
          }
        } else {
          ple_l1->wait_parallel_io();
          ple_io_inflight = false;
          if (!ok_flag[slot].load(std::memory_order_relaxed)) return fail_chunk(LOOM_ERR_IO);
          src_ple = ple_buf[slot].data();
        }
        ++ple_pread_calls_;
        ple_pread_total_us_ += static_cast<double>(pal::monotonic_ns() - tw0) * 1e-3;
        if (loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, src_ple,
                                 static_cast<size_t>(chunk) * ple_tok_bytes) != 0) {
          return fail_chunk(LOOM_ERR_CUDA);
        }

        const int next_slot = slot ^ 1;
        const uint32_t next_chunk = is_last ? 0u : pick_chunk_at(seq.seq_len + static_cast<int32_t>(chunk), len - next_off);
        if (!l2_res && !is_last) {
          start_ple_pread_async(*ple_l1, all_rows.data() + static_cast<size_t>(next_off) * n_heads,
                                static_cast<size_t>(next_chunk) * n_heads,
                                ple_buf[next_slot].data(), ok_flag[next_slot]);
          ple_io_inflight = true;
        }

        const bool emit = is_last && emit_last;
        st = forward_tokens(seq, host_token_ids + off, static_cast<int32_t>(chunk),
                            emit, sync_mtp_cache, sampling, emit ? out_next_token : nullptr,
                            /*ple_already_staged=*/true, emit ? out_logprob : nullptr);
        if (st == LOOM_OK) {
          any_chunk_mutated = true;
          st = maybe_save_interval_checkpoint(is_last);
        }
        if (st != LOOM_OK) {
          return fail_chunk(st);
        }
        off = next_off;
        cur_chunk = next_chunk;
        slot = next_slot;
      }
      prefill_ple_guard.armed = false;
      any_chunk_mutated = false;
      return LOOM_OK;
    });
  }

  uint32_t off = 0;
  bool any_chunk_mutated = false;
  auto poison_chunk_seq = [&]() noexcept { seq.corrupt = true; };
  return run_post_mutation_guarded(this, any_chunk_mutated, poison_chunk_seq, [&]() -> LoomStatus {
    while (off < len) {
      const int32_t chunk = static_cast<int32_t>(pick_chunk_at(seq.seq_len, len - off));
      const bool is_last = (off + static_cast<uint32_t>(chunk) == len);
      const bool emit = is_last && emit_last;
      LoomStatus st = forward_tokens(seq, host_token_ids + off, chunk, emit, sync_mtp_cache,
                                     sampling, emit ? out_next_token : nullptr,
                                     /*ple_already_staged=*/false, emit ? out_logprob : nullptr);
      if (st != LOOM_OK) {
        if (any_chunk_mutated) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        return st;
      }
      any_chunk_mutated = true;
      st = maybe_save_interval_checkpoint(is_last);
      if (st != LOOM_OK) {
        seq.corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
      off += static_cast<uint32_t>(chunk);
    }
    any_chunk_mutated = false;
    return LOOM_OK;
  });
}

LoomStatus Qwen4FlashModel::prefill_with_prefix_cache(Qwen4SeqState& seq,
                                                      const int32_t* token_ids,
                                                      uint32_t len,
                                                      bool emit_last,
                                                      const LoomSamplingParams& sampling,
                                                      int32_t* out_next_token,
                                                      LoomTokenLogprob* out_logprob) {
  if (len == 0u) return LOOM_OK;
  const int32_t kBlk = static_cast<int32_t>(blocks::KvPrefixCache::kBlockTokens);
  const int32_t total_after = seq.seq_len + static_cast<int32_t>(len);
  /* Pre-reserve QSA (and MTP) KV capacity ONCE for the whole prefill -> zero repeated reallocations up to 1M ctx! */
  if (total_after > dflash2_max_ctx_len_ && dflash2_.enabled) {
    release_seq_dflash2_kv(seq);
  }
  LoomStatus cap_st = ensure_seq_qsa_capacity(seq, total_after);
  if (cap_st != LOOM_OK) return cap_st;
  if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && total_after > 1) {
    const int32_t old_mtp_cap = seq.mtp_qsa_cache.cap;
    const bool mtp_host_kv = (!seq.qsa_caches.empty() && seq.qsa_caches[0].kv_host_mapped);
    bool disable_mtp_uma = false;
    if (unified_memory_ && total_vram_bytes_ > 0 && total_after > old_mtp_cap) {
      const int32_t max_ctx = static_cast<int32_t>(std::min<uint32_t>(cfg_.max_position_embeddings, 1048576u));
      const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
      const int32_t next_cap = next_qsa_kv_slab_cap(old_mtp_cap, total_after, max_ctx, R);
      const size_t kv_stride = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (qsa_kv_fp8_ ? 1ULL : 2ULL);
      const size_t sf_stride = qsa_kv_fp8_ ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;
      const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;
      const uint64_t new_bytes = static_cast<uint64_t>(next_cap) * (2ULL * kv_stride + 2ULL * sf_stride) +
                                 static_cast<uint64_t>(next_cap / R) * idx_stride;
      const uint64_t old_bytes = static_cast<uint64_t>(old_mtp_cap) * (2ULL * kv_stride + 2ULL * sf_stride) +
                                 static_cast<uint64_t>(old_mtp_cap / R) * idx_stride;
      const uint64_t delta_bytes = (new_bytes > old_bytes) ? (new_bytes - old_bytes) : 0ULL;
      /* Keep UMA Metal working set safely inside the flat-bandwidth plateau (<= 97.5% of recommended max working set)
       * so 48 GiB Macs never tip over the 37.44 GiB GPU paging cliff during TRUE 1M decode! */
      const uint64_t uma_safe_cap = (total_vram_bytes_ * 39ULL) / 40ULL;
      if (vram_used_bytes_ + delta_bytes > uma_safe_cap) {
        disable_mtp_uma = true;
      }
    }
    if (disable_mtp_uma) {
      disable_seq_mtp_for_long_ctx(seq);
    } else {
      cap_st = ensure_qsa_cache_capacity(seq.mtp_qsa_cache, seq.mtp_seq_len, total_after, mtp_host_kv);
      if (cap_st == LOOM_ERR_OOM_VRAM && unified_memory_) {
        disable_seq_mtp_for_long_ctx(seq);
      } else if (cap_st != LOOM_OK) {
        return cap_st;
      } else if (seq.mtp_qsa_cache.cap != old_mtp_cap) {
        seq.destroy_mtp_graphs();
      }
    }
  }

  /* Snapshot aligned block-16 prefix on the final prefill chunk (handles both single-shot and chunked HTTP prefill). */
  if (emit_last && prefix_cache_budget_bytes_ > 0 && !seq.has_vision()) {
    const int32_t aligned_total = (total_after > 1) ? (((total_after - 1) / kBlk) * kBlk) : 0;
    const bool v2_radix_zero_copy = (seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0 && aligned_total > 16384);
    const uint64_t qsa_layers_for_est =
        v2_radix_zero_copy ? (mtp_.enabled ? 1u : 0u) : (num_full_layers_ + (mtp_.enabled ? 1u : 0u));
    const uint64_t est_snap_bytes =
        68ULL * 1024ULL * 1024ULL +
        static_cast<uint64_t>(aligned_total) * qsa_layers_for_est * (qsa_kv_fp8_ ? 1280ULL : 2304ULL);
    if (aligned_total >= kBlk && est_snap_bytes <= prefix_cache_budget_bytes_) {
      if (aligned_total > seq.seq_len) {
        const uint32_t prefix_new = static_cast<uint32_t>(aligned_total - seq.seq_len);
        const uint32_t suffix_new = len - prefix_new;
        LoomStatus st = forward_prefill_chunks(seq, token_ids, prefix_new,
                                               /*emit_last=*/false, /*sync_mtp_cache=*/true,
                                               sampling, nullptr);
        if (st != LOOM_OK) return st;
        st = save_prefix_snapshot(seq, /*radix_only_checkpoint=*/v2_radix_zero_copy);
        if (st != LOOM_OK) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        LoomStatus suf_st = forward_prefill_chunks(seq, token_ids + prefix_new, suffix_new,
                                                   /*emit_last=*/true, /*sync_mtp_cache=*/true,
                                                   sampling, out_next_token, out_logprob);
        if (suf_st != LOOM_OK) {
          seq.corrupt = true;
          return LOOM_ERR_SEQ_CORRUPT;
        }
        if (experts_l1_indirect_) {
          (void)maintain_indirect_l1_experts(/*force_now=*/true);
        }
        return LOOM_OK;
      }
      if (aligned_total == seq.seq_len) {
        LoomStatus st = save_prefix_snapshot(seq, /*radix_only_checkpoint=*/v2_radix_zero_copy);
        if (st != LOOM_OK) return st;
      }
    }
  }
  LoomStatus pst = forward_prefill_chunks(seq, token_ids, len, emit_last, /*sync_mtp_cache=*/true,
                                          sampling, emit_last ? out_next_token : nullptr,
                                          emit_last ? out_logprob : nullptr);
  if (pst == LOOM_OK && emit_last && experts_l1_indirect_) {
    (void)maintain_indirect_l1_experts(/*force_now=*/true);
  }
  return pst;
}

LoomStatus Qwen4FlashModel::prefill_chunk(const LoomPrefillBatchDesc& batch,
                                          const LoomSamplingParams& sampling,
                                          int32_t* out_first_tokens) {
  if (!loaded_) return LOOM_ERR_INVALID_ARG;
  const uint32_t max_ctx = capabilities().max_context_len;
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (batch.pos_offsets[s] != static_cast<uint32_t>(it->second->seq_len)) return LOOM_ERR_INVALID_ARG;
    const uint32_t len = batch.cu_seqlens[s + 1] - batch.cu_seqlens[s];
    if (static_cast<uint64_t>(batch.pos_offsets[s]) + static_cast<uint64_t>(len) >
        static_cast<uint64_t>(max_ctx)) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (validate_vision_chunk(*it->second, batch.token_ids + batch.cu_seqlens[s],
                              static_cast<int32_t>(batch.pos_offsets[s]), static_cast<int32_t>(len),
                              /*is_prefill=*/true, /*emit_next=*/true) != LOOM_OK) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto& seq = *seqs_.at(batch.seq_ids[s]);
    const uint32_t begin = batch.cu_seqlens[s];
    const uint32_t end = batch.cu_seqlens[s + 1];
    const uint32_t len = end - begin;
    if (len == 0) continue;
    LoomStatus st = prefill_with_prefix_cache(seq, batch.token_ids + begin, len,
                                              /*emit_last=*/true, sampling, &out_first_tokens[s]);
    if (st != LOOM_OK) return st;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_batched_decode_v2(const std::vector<Qwen4SeqState*>& batch_seqs,
                                                  const std::vector<int32_t>& batch_last_toks,
                                                  const std::vector<LoomSamplingParams>& batch_samplings,
                                                  std::vector<int32_t>& out_next_toks,
                                                  std::vector<LoomTokenLogprob>* out_logprobs) {
  const int32_t B_actual = static_cast<int32_t>(batch_seqs.size());
  out_next_toks.resize(static_cast<size_t>(B_actual), cfg_.eos_token_id);
  if (out_logprobs) {
    out_logprobs->assign(static_cast<size_t>(B_actual), LoomTokenLogprob{});
  }
  if (B_actual <= 0 || B_actual > runtime::LoomStepMeta::kMaxBatch) return LOOM_ERR_INVALID_ARG;

  LoomStatus st = wait_async_backbone_barriers();
  if (st != LOOM_OK) return st;

  const int32_t B_bucket = runtime::LoomGraphRunner::select_batch_bucket(B_actual);
  st = ensure_scratch(B_bucket);
  if (st != LOOM_OK) return st;

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t ps = kv_pool_.page_size();
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t smem_max_groups = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 8192 : 6144;

  /* 1. Plan LoomStepMeta for all B_actual active sequences + Sink padding up to B_bucket! */
  runtime::LoomStepMeta meta{};
  meta.clear_to_sink();
  bool sparse_qsa = false;
  bool has_dense_qsa = false;
  bool use_global_idx = false;
  bool all_greedy = true;
  for (int32_t b = 0; b < B_actual; ++b) {
    auto& seq = *batch_seqs[static_cast<size_t>(b)];
    const int32_t pos = seq.seq_len;
    const int32_t phys_p = kv_pool_.logical_to_phys_page(seq.kv_req_slot, pos / ps);
    if (phys_p <= 0) return LOOM_ERR_CUDA;
    meta.token_ids[b] = batch_last_toks[static_cast<size_t>(b)];
    meta.positions[b] = pos;
    meta.rope_positions[b] = pos + seq.mrope_position_delta;
    meta.slot_mapping[b] = phys_p * ps + (pos % ps);
    meta.token_to_seq[b] = b;
    meta.req_slots[b] = seq.kv_req_slot;
    meta.state_in_slots[b] = seq.state_slot;
    meta.state_out_slots[b] = seq.state_slot;
    meta.cu_tokens[b] = b;
    if (pos + 1 > static_cast<int32_t>(cfg_.indexer_budget)) {
      sparse_qsa = true;
      if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && scratch_.idx_keys_global.ptr != nullptr) {
        use_global_idx = true;
      }
    } else {
      has_dense_qsa = true;
    }
    if ((pos + 1) / R > smem_max_groups) use_global_idx = true;
    const auto& sp = batch_samplings[static_cast<size_t>(b)];
    if (sp.temperature > 0.0f || sampling::has_logit_penalties(sp) ||
        (out_logprobs != nullptr && sampling::want_logprobs(sp)) ||
        has_sequence_logit_mask(seq.seq_id)) {
      all_greedy = false;
    }
  }
  for (int32_t b = B_actual; b < B_bucket; ++b) {
    meta.token_ids[b] = 0;
    meta.positions[b] = -1;
    meta.slot_mapping[b] = -1;
    meta.token_to_seq[b] = b;
    meta.req_slots[b] = 0;
    meta.state_in_slots[b] = 0;
    meta.state_out_slots[b] = 0;
    meta.cu_tokens[b] = B_actual;
  }
  meta.cu_tokens[B_bucket] = B_actual;

  /* 2. Stage PLE FP8 rows for all B_actual active sequences in ONE batch H2D (zero-fill padded rows).
   *    Snapshot ple_prev_tokens so ANY pre-backbone error restores every sequence cleanly! */
  std::vector<std::vector<int32_t>> saved_batch_ple(static_cast<size_t>(B_actual));
  struct BatchPleRestoreGuard {
    const std::vector<Qwen4SeqState*>& seqs;
    const std::vector<std::vector<int32_t>>& saved;
    bool armed = false;
    ~BatchPleRestoreGuard() {
      if (armed) {
        for (size_t b = 0; b < saved.size(); ++b) {
          if (seqs[b]) seqs[b]->ple_prev_tokens = saved[b];
        }
      }
    }
  } batch_ple_guard{batch_seqs, saved_batch_ple, false};
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (!layers_[l].ple) continue;
    const auto& ple = *layers_[l].ple;
    const size_t n_heads = static_cast<size_t>(cfg_.ple_num_heads());
    const size_t ple_tok_bytes = static_cast<size_t>(cfg_.ple_embed_dim);
    std::vector<int64_t> all_rows(static_cast<size_t>(B_actual) * n_heads, 0);
    std::vector<int64_t> one_row;
    for (int32_t b = 0; b < B_actual; ++b) {
      saved_batch_ple[static_cast<size_t>(b)] = batch_seqs[static_cast<size_t>(b)]->ple_prev_tokens;
    }
    batch_ple_guard.armed = true;
    for (int32_t b = 0; b < B_actual; ++b) {
      compute_ple_ngram_rows(ple, batch_seqs[static_cast<size_t>(b)]->ple_prev_tokens,
                             &batch_last_toks[static_cast<size_t>(b)], 1, one_row);
      std::memcpy(all_rows.data() + static_cast<size_t>(b) * n_heads, one_row.data(),
                  n_heads * sizeof(int64_t));
    }
    uint8_t* hbuf = ensure_host_ple_buf(static_cast<size_t>(B_bucket) * ple_tok_bytes);
    if (!hbuf) return LOOM_ERR_OOM_HOST;
    if (!pread_ple_fp8_rows(ple, all_rows, hbuf)) return LOOM_ERR_IO;
    if (B_bucket > B_actual) {
      std::memset(hbuf + static_cast<size_t>(B_actual) * ple_tok_bytes, 0,
                  static_cast<size_t>(B_bucket - B_actual) * ple_tok_bytes);
    }
    if (loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, hbuf,
                             static_cast<size_t>(B_bucket) * ple_tok_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    break; /* Single PLE layer buffer; avoids double-advancing ple_prev_tokens */
  }

  /* 3. Pre-reserve token_history (zero-alloc commit) & single 1.5 KiB metadata H2D upload. */
  for (int32_t b = 0; b < B_actual; ++b) {
    reserve_token_history(batch_seqs[static_cast<size_t>(b)]->token_history, 1u);
  }
  if (!graph_runner_.upload_meta(stream_, meta)) return LOOM_ERR_CUDA;
  batch_ple_guard.armed = false;

  const bool mixed_sparse_qsa = sparse_qsa && has_dense_qsa;
  const bool capture_dflash2_batch = (dflash2_.enabled && scratch_.dflash2_aux_h.ptr != nullptr);
  auto record_batch = [&]() -> LoomStatus {
    bool prev_norm_fused = false;
    LoomStatus lst = run_v2_backbone_layers(/*num_seqs=*/B_bucket, /*T=*/B_bucket,
                                            /*save_verify_inputs=*/false, capture_dflash2_batch,
                                            sparse_qsa, use_global_idx, /*has_final_lm=*/true,
                                            &prev_norm_fused, {}, mixed_sparse_qsa);
    if (lst != LOOM_OK) return lst;

    /* Final HC + Batched LM Head across all B_bucket sequences (+ fused argmax if all greedy!). */
    return run_final_lm_head(B_bucket, prev_norm_fused, capture_dflash2_batch,
                             all_greedy ? -1 : 0, /*d2h_argmax=*/false);
  };

  const bool graph_ok =
      cuda_graph_enabled_ && !unified_memory_ && (!experts_l1_cached_ || experts_l1_indirect_) &&
      !experts_l3_tiered_ && !embed_l3_ondemand_;
  const uint64_t key =
      (2ULL << 56) | /* B>1 parallel batched decode namespace */
      (static_cast<uint64_t>(B_bucket) << 40) |
      (static_cast<uint64_t>(mixed_sparse_qsa ? 1 : 0) << 37) |
      (static_cast<uint64_t>(capture_dflash2_batch ? 1 : 0) << 35) |
      (static_cast<uint64_t>(sparse_qsa ? 1 : 0) << 34) |
      (static_cast<uint64_t>(use_global_idx ? 1 : 0) << 33) |
      (static_cast<uint64_t>(all_greedy ? 1 : 0) << 32) |
      ((reinterpret_cast<uintptr_t>(scratch_.h.ptr) >> 4) & 0xFFFFFFULL);
  /* Pre-compute sampling dispatch plan & pre-allocate ALL host staging buffers BEFORE irreversible
   * graph_runner_.run_or_capture() so post-mutation sampling cannot throw std::bad_alloc! */
  enum class RowSamplePath : uint8_t { kGpuArgmax = 0, kGpuTopK = 1, kCpuFull = 2 };
  std::vector<RowSamplePath> paths;
  std::vector<int32_t> row_tk;
  std::vector<int32_t> cpu_slot;
  std::vector<int32_t> h_argmax;
  std::vector<int32_t> h_topk_ids;
  std::vector<float> h_topk_vals;
  const bool has_topk_buf =
      (B_actual <= 32 && scratch_.sample_topk_ids.ptr && scratch_.sample_topk_vals.ptr &&
       scratch_.sample_topk_ids.bytes >= static_cast<size_t>(B_actual) * 64ULL * sizeof(int32_t));
  int32_t uniform_tk = -1;
  bool all_uniform_topk = has_topk_buf;
  int32_t num_cpu_rows = 0;
  if (!all_greedy) {
    paths.assign(static_cast<size_t>(B_actual), RowSamplePath::kCpuFull);
    row_tk.assign(static_cast<size_t>(B_actual), 0);
    cpu_slot.assign(static_cast<size_t>(B_actual), -1);
    for (int32_t b = 0; b < B_actual; ++b) {
      const auto& sp = batch_samplings[static_cast<size_t>(b)];
      const bool has_pen = sampling::has_logit_penalties(sp);
      const bool need_lp_b = (out_logprobs != nullptr) && sampling::want_logprobs(sp);
      const bool has_mask_b = has_sequence_logit_mask(batch_seqs[static_cast<size_t>(b)]->seq_id);
      if (need_lp_b || has_mask_b) {
        paths[static_cast<size_t>(b)] = RowSamplePath::kCpuFull;
        cpu_slot[static_cast<size_t>(b)] = num_cpu_rows++;
        all_uniform_topk = false;
      } else if (sp.temperature <= 0.0f && !has_pen) {
        paths[static_cast<size_t>(b)] = RowSamplePath::kGpuArgmax;
        all_uniform_topk = false;
      } else {
        const int32_t tk_b = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
        row_tk[static_cast<size_t>(b)] = tk_b;
        if (sp.temperature > 0.0f && !has_pen && tk_b <= 64 && has_topk_buf) {
          paths[static_cast<size_t>(b)] = RowSamplePath::kGpuTopK;
          if (uniform_tk < 0) uniform_tk = tk_b;
          else if (tk_b != uniform_tk) all_uniform_topk = false;
        } else {
          paths[static_cast<size_t>(b)] = RowSamplePath::kCpuFull;
          cpu_slot[static_cast<size_t>(b)] = num_cpu_rows++;
          all_uniform_topk = false;
        }
      }
    }
    h_argmax.assign(static_cast<size_t>(B_actual), cfg_.eos_token_id);
    if (all_uniform_topk && uniform_tk > 0) {
      h_topk_ids.resize(static_cast<size_t>(B_actual) * static_cast<size_t>(uniform_tk), 0);
      h_topk_vals.resize(static_cast<size_t>(B_actual) * static_cast<size_t>(uniform_tk), 0.0f);
    } else {
      if (has_topk_buf) {
        h_topk_ids.resize(static_cast<size_t>(B_actual) * 64ULL, 0);
        h_topk_vals.resize(static_cast<size_t>(B_actual) * 64ULL, 0.0f);
      }
      if (num_cpu_rows > 0) {
        host_logits_.resize(static_cast<size_t>(num_cpu_rows) * static_cast<size_t>(V));
      }
    }
  }

  auto poison_batch = [&]() noexcept -> LoomStatus {
    for (auto* s : batch_seqs) {
      if (s) s->corrupt = true;
    }
    return LOOM_ERR_SEQ_CORRUPT;
  };
  bool batch_mutated = true;
  return run_post_mutation_guarded(this, batch_mutated, poison_batch, [&]() -> LoomStatus {
    st = graph_runner_.run_or_capture(key, stream_, graph_ok, record_batch);
    if (st != LOOM_OK) return poison_batch();

    /* 4. Read sampled tokens for all B_actual sequences with AT MOST ONE stream sync across
     *    arbitrary mixed batches (greedy + mixed top_k<=64 + full-vocab top_k==0 + penalties)! */
    if (all_greedy) {
      if (loom_cuda_memcpy_d2h(stream_, out_next_toks.data(), scratch_.argmax_id.ptr,
                               static_cast<size_t>(B_actual) * sizeof(int32_t)) != 0 ||
          loom_cuda_stream_sync(stream_) != 0) {
        return poison_batch();
      }
    } else {
      if (all_uniform_topk && uniform_tk > 0) {
        if (loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                              B_actual, V, uniform_tk,
                              static_cast<int32_t*>(scratch_.sample_topk_ids.ptr),
                              static_cast<float*>(scratch_.sample_topk_vals.ptr)) != 0 ||
            loom_cuda_memcpy_d2h(stream_, h_topk_ids.data(), scratch_.sample_topk_ids.ptr,
                                 h_topk_ids.size() * sizeof(int32_t)) != 0 ||
            loom_cuda_memcpy_d2h(stream_, h_topk_vals.data(), scratch_.sample_topk_vals.ptr,
                                 h_topk_vals.size() * sizeof(float)) != 0 ||
            loom_cuda_stream_sync(stream_) != 0) {
          (void)loom_cuda_stream_sync(stream_);
          return poison_batch();
        }
        for (int32_t b = 0; b < B_actual; ++b) {
          auto& seq = *batch_seqs[static_cast<size_t>(b)];
          const auto& samp = batch_samplings[static_cast<size_t>(b)];
          const int32_t* ids = h_topk_ids.data() + static_cast<size_t>(b) * static_cast<size_t>(uniform_tk);
          const float* vals = h_topk_vals.data() + static_cast<size_t>(b) * static_cast<size_t>(uniform_tk);
          const uint64_t rng_seed =
              sampling::derive_step_seed(samp, seq.rng_seed, static_cast<uint64_t>(seq.seq_len + 1));
          out_next_toks[static_cast<size_t>(b)] =
              sampling::sample_from_sorted_topk(ids, vals, uniform_tk, samp, rng_seed);
        }
      } else {
        /* Queue ALL per-row GPU argmax, GPU Top-K, and CPU full-logits D2H transfers first -> 1 single sync! */
        for (int32_t b = 0; b < B_actual; ++b) {
          const float* row_dev = static_cast<const float*>(scratch_.logits_f32.ptr) +
                                 static_cast<size_t>(b) * static_cast<size_t>(V);
          if (paths[static_cast<size_t>(b)] == RowSamplePath::kGpuArgmax) {
            int32_t* dst_dev = static_cast<int32_t*>(scratch_.argmax_id.ptr) + b;
            if (loom_cuda_argmax_f32(stream_, row_dev, 1, V, dst_dev) != 0 ||
                loom_cuda_memcpy_d2h(stream_, &h_argmax[static_cast<size_t>(b)], dst_dev, sizeof(int32_t)) != 0) {
              (void)loom_cuda_stream_sync(stream_);
              return poison_batch();
            }
          } else if (paths[static_cast<size_t>(b)] == RowSamplePath::kGpuTopK) {
            const int32_t tk = row_tk[static_cast<size_t>(b)];
            int32_t* dst_ids = static_cast<int32_t*>(scratch_.sample_topk_ids.ptr) + static_cast<size_t>(b) * 64ULL;
            float* dst_vals = static_cast<float*>(scratch_.sample_topk_vals.ptr) + static_cast<size_t>(b) * 64ULL;
            if (loom_dev_topk_f32(stream_, row_dev, 1, V, tk, dst_ids, dst_vals) != 0 ||
                loom_cuda_memcpy_d2h(stream_, h_topk_ids.data() + static_cast<size_t>(b) * 64ULL,
                                     dst_ids, static_cast<size_t>(tk) * sizeof(int32_t)) != 0 ||
                loom_cuda_memcpy_d2h(stream_, h_topk_vals.data() + static_cast<size_t>(b) * 64ULL,
                                     dst_vals, static_cast<size_t>(tk) * sizeof(float)) != 0) {
              (void)loom_cuda_stream_sync(stream_);
              return poison_batch();
            }
          } else {
            const int32_t cidx = cpu_slot[static_cast<size_t>(b)];
            float* dst_host = host_logits_.data() + static_cast<size_t>(cidx) * static_cast<size_t>(V);
            if (loom_cuda_memcpy_d2h(stream_, dst_host, row_dev, static_cast<size_t>(V) * sizeof(float)) != 0) {
              (void)loom_cuda_stream_sync(stream_);
              return poison_batch();
            }
          }
        }
        if (loom_cuda_stream_sync(stream_) != 0) {
          return poison_batch();
        }
        for (int32_t b = 0; b < B_actual; ++b) {
          auto& seq = *batch_seqs[static_cast<size_t>(b)];
          const auto& samp = batch_samplings[static_cast<size_t>(b)];
          const uint64_t rng_seed =
              sampling::derive_step_seed(samp, seq.rng_seed, static_cast<uint64_t>(seq.seq_len + 1));
          if (paths[static_cast<size_t>(b)] == RowSamplePath::kGpuArgmax) {
            out_next_toks[static_cast<size_t>(b)] = h_argmax[static_cast<size_t>(b)];
          } else if (paths[static_cast<size_t>(b)] == RowSamplePath::kGpuTopK) {
            const int32_t tk = row_tk[static_cast<size_t>(b)];
            out_next_toks[static_cast<size_t>(b)] = sampling::sample_from_sorted_topk(
                h_topk_ids.data() + static_cast<size_t>(b) * 64ULL,
                h_topk_vals.data() + static_cast<size_t>(b) * 64ULL,
                tk, samp, rng_seed);
          } else {
            const int32_t cidx = cpu_slot[static_cast<size_t>(b)];
            const float* row_host = host_logits_.data() + static_cast<size_t>(cidx) * static_cast<size_t>(V);
            size_t mask_words = 0u;
            const uint64_t* mask_ptr = get_sequence_logit_mask(seq.seq_id, &mask_words);
            LoomTokenLogprob* lp_dst =
                (out_logprobs != nullptr && sampling::want_logprobs(samp)) ? &(*out_logprobs)[static_cast<size_t>(b)] : nullptr;
            bool all_masked = false;
            const int32_t tok = sampling::sample_from_logits_row(
                row_host, V, samp, rng_seed, seq.token_history.data(), seq.token_history.size(),
                &batch_last_toks[static_cast<size_t>(b)], 1u, sampler_ws_,
                mask_ptr, mask_words, lp_dst, &all_masked);
            if (all_masked || tok < 0) return poison_batch();
            out_next_toks[static_cast<size_t>(b)] = tok;
          }
        }
      }
    }

    /* 5. Stage MTP/DFlash2 hidden states (Pass 1) & flush (Pass 2), ONLY advancing seq.seq_len and
     *    token_history AFTER all post-backbone staging/flushing succeeds! */
    const size_t h_row_bytes = static_cast<size_t>(HCD) * 2ULL;
    const size_t aux_row_bytes =
        capture_dflash2_batch ? (dflash2_.target_layer_ids.size() * static_cast<size_t>(D) * 2ULL) : 0ULL;
    for (int32_t b = 0; b < B_actual; ++b) {
      auto& seq = *batch_seqs[static_cast<size_t>(b)];
      const int32_t pos = seq.seq_len;
      const int32_t tok_in = batch_last_toks[static_cast<size_t>(b)];
      const uint8_t* h_src = static_cast<const uint8_t*>(scratch_.h.ptr) + static_cast<size_t>(b) * h_row_bytes;
      const void* aux_src =
          (capture_dflash2_batch && aux_row_bytes > 0)
              ? static_cast<const void*>(static_cast<const uint8_t*>(scratch_.dflash2_aux_h.ptr) +
                                         static_cast<size_t>(b) * aux_row_bytes)
              : nullptr;
      st = stage_batch_spec_row(seq, pos, tok_in, h_src, aux_src);
      if (st != LOOM_OK) return poison_batch();
    }

    /* Pass 2: Flush any sequence whose bounded MTP/DFlash2 staging buffer reached kBatchSpecFlush. */
    for (int32_t b = 0; b < B_actual; ++b) {
      auto& seq = *batch_seqs[static_cast<size_t>(b)];
      if (static_cast<int32_t>(seq.batch_mtp_toks.size()) >= Qwen4SeqState::kBatchSpecFlush ||
          seq.batch_dflash2_count >= Qwen4SeqState::kBatchSpecFlush) {
        st = flush_batch_spec_sync(seq);
        if (st != LOOM_OK) return poison_batch();
      }
    }
    if (experts_l1_indirect_) {
      st = maintain_indirect_l1_experts();
      if (st != LOOM_OK) return poison_batch();
    }
    for (int32_t b = 0; b < B_actual; ++b) {
      auto& seq = *batch_seqs[static_cast<size_t>(b)];
      seq.seq_len += 1;
      seq.token_history.push_back(batch_last_toks[static_cast<size_t>(b)]);
    }
    batch_mutated = false;
    return LOOM_OK;
  });
}

LoomStatus Qwen4FlashModel::dispatch_v2_batched_subset(const std::vector<uint32_t>& v2_idxs,
                                                       const std::vector<Qwen4SeqState*>& v2_seqs,
                                                       const std::vector<int32_t>& v2_toks,
                                                       const std::vector<LoomSamplingParams>& v2_samps,
                                                       uint32_t stride, LoomStepOutput* out_tokens,
                                                       std::vector<uint8_t>& handled) {
  const bool want_batch_lp = (out_tokens->token_logprobs != nullptr);
  const size_t kMaxB = static_cast<size_t>(runtime::LoomStepMeta::kMaxBatch);
  std::vector<Qwen4SeqState*> b_seqs;
  std::vector<int32_t> b_toks;
  std::vector<LoomSamplingParams> b_samps;
  std::vector<int32_t> next_toks;
  std::vector<LoomTokenLogprob> batch_lps;
  b_seqs.reserve(kMaxB);
  b_toks.reserve(kMaxB);
  b_samps.reserve(kMaxB);
  next_toks.reserve(kMaxB);
  if (want_batch_lp) batch_lps.reserve(kMaxB);

  return run_chunked_subbatches(
      this, v2_idxs.size(), kMaxB, nullptr,
      [&](size_t off, size_t cnt) -> LoomStatus {
        b_seqs.clear();
        b_toks.clear();
        b_samps.clear();
        for (size_t j = 0; j < cnt; ++j) {
          b_seqs.push_back(v2_seqs[off + j]);
          b_toks.push_back(v2_toks[off + j]);
          b_samps.push_back(v2_samps[off + j]);
        }
        LoomStatus bst = run_batched_decode_v2(b_seqs, b_toks, b_samps, next_toks,
                                               want_batch_lp ? &batch_lps : nullptr);
        if (bst != LOOM_OK) {
          for (const auto* s : b_seqs) {
            if (s && s->corrupt) return LOOM_ERR_SEQ_CORRUPT;
          }
          return bst;
        }
        return LOOM_OK;
      },
      [&](size_t off, size_t cnt) noexcept {
        for (size_t j = 0; j < cnt; ++j) {
          const uint32_t idx = v2_idxs[off + j];
          out_tokens->accepted_counts[idx] = 1u;
          out_tokens->accepted_tokens[static_cast<size_t>(idx) * stride] = next_toks[j];
          if (want_batch_lp && sampling::want_logprobs(b_samps[j])) {
            out_tokens->token_logprobs[static_cast<size_t>(idx) * stride] = batch_lps[j];
          }
          handled[idx] = 1u;
        }
      });
}

LoomStatus Qwen4FlashModel::decode_verify(const LoomDecodeBatchDesc& batch,
                                          LoomStepOutput* out_tokens) {
  if (!loaded_ || !out_tokens) return LOOM_ERR_INVALID_ARG;
  const uint32_t max_ctx = capabilities().max_context_len;
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    auto it = seqs_.find(batch.seq_ids[s]);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (static_cast<uint64_t>(it->second->seq_len) + 1u > static_cast<uint64_t>(max_ctx)) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (validate_vision_chunk(*it->second, &batch.last_token_ids[s], it->second->seq_len, 1,
                              /*is_prefill=*/false, /*emit_next=*/true) != LOOM_OK) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  out_tokens->num_seqs = batch.num_seqs;
  const uint32_t stride = capabilities().max_draft_k + 1u;

  std::vector<uint8_t> handled(batch.num_seqs, 0u);
  if (v2_pools_active_ && batch.num_seqs >= 2u) {
    std::vector<uint32_t> v2_idxs;
    std::vector<Qwen4SeqState*> v2_seqs;
    std::vector<int32_t> v2_toks;
    std::vector<LoomSamplingParams> v2_samps;
    bool all_dk_zero = true;
    for (uint32_t s = 0; s < batch.num_seqs; ++s) {
      auto& seq = *seqs_.at(batch.seq_ids[s]);
      if (seq.uses_v2_kv && seq.state_slot > 0 && !seq.has_vision()) {
        LoomStatus cst = ensure_seq_qsa_capacity(seq, seq.seq_len + 1);
        if (cst != LOOM_OK) return cst;
        if (seq.uses_v2_kv) {
          v2_idxs.push_back(s);
          v2_seqs.push_back(&seq);
          v2_toks.push_back(batch.last_token_ids[s]);
          v2_samps.push_back(batch.sampling[s]);
          if (batch.draft_k && batch.draft_k[s] > 0u) all_dk_zero = false;
        }
      }
    }
    if (v2_idxs.size() >= (all_dk_zero ? 2u : batch_min_b_)) {
      LoomStatus bst = dispatch_v2_batched_subset(v2_idxs, v2_seqs, v2_toks, v2_samps, stride, out_tokens, handled);
      if (bst != LOOM_OK) return bst;
    }
  }

  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    if (handled[s]) continue;
    auto& seq = *seqs_.at(batch.seq_ids[s]);
    const uint32_t dk = has_sequence_logit_mask(seq.seq_id) ? 0u : (batch.draft_k ? batch.draft_k[s] : 0u);
    LoomTokenLogprob* lp_slot =
        out_tokens->token_logprobs ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride) : nullptr;
    uint32_t acc = 0u;
    bool spec_done = false;
    LoomStatus st = try_decode_verify_spec(seq, batch.last_token_ids[s], dk, batch.sampling[s], &acc,
                                           &out_tokens->accepted_tokens[static_cast<size_t>(s) * stride],
                                           lp_slot, &spec_done);
    if (st != LOOM_OK) return st;
    if (spec_done) {
      out_tokens->accepted_counts[s] = acc;
      continue;
    }
    int32_t next_tok = cfg_.eos_token_id;
    st = forward_tokens(seq, &batch.last_token_ids[s], 1, /*emit_next_token=*/true,
                        /*sync_mtp_cache=*/false, batch.sampling[s], &next_tok,
                        /*ple_already_staged=*/false, lp_slot);
    if (st != LOOM_OK) return st;
    out_tokens->accepted_counts[s] = 1u;
    out_tokens->accepted_tokens[static_cast<size_t>(s) * stride] = next_tok;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::step_unified(const LoomUnifiedBatchDesc& batch,
                                         LoomStepOutput* out_tokens) {
  if (!loaded_ || !out_tokens) return LOOM_ERR_INVALID_ARG;
  const uint32_t max_ctx = capabilities().max_context_len;
  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    const auto& sd = batch.seqs[s];
    auto it = seqs_.find(sd.seq_id);
    if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
    if (it->second->corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (sd.pos_offset != static_cast<uint32_t>(it->second->seq_len)) return LOOM_ERR_INVALID_ARG;
    if (static_cast<uint64_t>(sd.pos_offset) + static_cast<uint64_t>(sd.num_tokens) >
        static_cast<uint64_t>(max_ctx)) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (validate_vision_chunk(*it->second, batch.token_ids + sd.token_offset,
                              static_cast<int32_t>(sd.pos_offset), static_cast<int32_t>(sd.num_tokens),
                              sd.is_prefill_chunk, sd.emit_next_token) != LOOM_OK) {
      return LOOM_ERR_INVALID_ARG;
    }
  }
  out_tokens->num_seqs = batch.num_seqs;
  const uint32_t stride = capabilities().max_draft_k + 1u;

  std::vector<uint8_t> handled(batch.num_seqs, 0u);
  if (v2_pools_active_ && batch.num_seqs >= 2u) {
    std::vector<uint32_t> v2_idxs;
    std::vector<Qwen4SeqState*> v2_seqs;
    std::vector<int32_t> v2_toks;
    std::vector<LoomSamplingParams> v2_samps;
    bool all_dk_zero = true;
    for (uint32_t s = 0; s < batch.num_seqs; ++s) {
      const auto& sd = batch.seqs[s];
      if (!sd.is_prefill_chunk && sd.num_tokens == 1u && sd.emit_next_token) {
        auto& seq = *seqs_.at(sd.seq_id);
        if (seq.uses_v2_kv && seq.state_slot > 0 && !seq.has_vision()) {
          LoomStatus cst = ensure_seq_qsa_capacity(seq, seq.seq_len + 1);
          if (cst != LOOM_OK) return cst;
          if (seq.uses_v2_kv) {
            v2_idxs.push_back(s);
            v2_seqs.push_back(&seq);
            v2_toks.push_back(batch.token_ids[sd.token_offset]);
            v2_samps.push_back(sd.sampling);
            if (sd.draft_k > 0u) all_dk_zero = false;
          }
        }
      }
    }
    if (v2_idxs.size() >= (all_dk_zero ? 2u : batch_min_b_)) {
      LoomStatus bst = dispatch_v2_batched_subset(v2_idxs, v2_seqs, v2_toks, v2_samps, stride, out_tokens, handled);
      if (bst != LOOM_OK) return bst;
    }
  }

  for (uint32_t s = 0; s < batch.num_seqs; ++s) {
    if (handled[s]) continue;
    const auto& sd = batch.seqs[s];
    auto& seq = *seqs_.at(sd.seq_id);
    if (sd.num_tokens == 0) {
      out_tokens->accepted_counts[s] = 0u;
      continue;
    }
    const uint32_t eff_dk = has_sequence_logit_mask(seq.seq_id) ? 0u : sd.draft_k;
    LoomTokenLogprob* lp_slot =
        out_tokens->token_logprobs ? (out_tokens->token_logprobs + static_cast<size_t>(s) * stride) : nullptr;
    if (!sd.is_prefill_chunk && sd.num_tokens == 1u && sd.emit_next_token) {
      uint32_t acc = 0u;
      bool spec_done = false;
      LoomStatus st = try_decode_verify_spec(seq, batch.token_ids[sd.token_offset], eff_dk, sd.sampling, &acc,
                                             &out_tokens->accepted_tokens[static_cast<size_t>(s) * stride],
                                             lp_slot, &spec_done);
      if (st != LOOM_OK) return st;
      if (spec_done) {
        out_tokens->accepted_counts[s] = acc;
        continue;
      }
    }

    int32_t next_tok = cfg_.eos_token_id;
    LoomStatus st = sd.is_prefill_chunk
                        ? prefill_with_prefix_cache(seq, batch.token_ids + sd.token_offset, sd.num_tokens,
                                                    sd.emit_next_token, sd.sampling,
                                                    sd.emit_next_token ? &next_tok : nullptr,
                                                    sd.emit_next_token ? lp_slot : nullptr)
                        : forward_prefill_chunks(seq, batch.token_ids + sd.token_offset, sd.num_tokens,
                                                 sd.emit_next_token, /*sync_mtp_cache=*/false,
                                                 sd.sampling, sd.emit_next_token ? &next_tok : nullptr,
                                                 sd.emit_next_token ? lp_slot : nullptr);
    if (st != LOOM_OK) return st;
    if (sd.emit_next_token) {
      out_tokens->accepted_counts[s] = 1u;
      out_tokens->accepted_tokens[static_cast<size_t>(s) * stride] = next_tok;
    } else {
      out_tokens->accepted_counts[s] = 0u;
    }
  }
  return LOOM_OK;
}

}  // namespace loom
