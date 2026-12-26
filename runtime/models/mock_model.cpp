#include "models/model.hpp"

#include "memory/kv_prefix_cache.hpp"
#include "memory/radix_cache.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"
#include "sampling/sampler.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace loom {

namespace {

inline LoomSamplingParams default_mock_sampling() {
  LoomSamplingParams sp{};
  sp.temperature = 0.0f;
  sp.top_p = 1.0f;
  sp.top_k = 1;
  sp.seed = 0ULL;
  return sp;
}

class MockModel final : public ILoomModel {
 public:
  LoomStatus load(const LoomEngineConfig& cfg) override {
    const auto tc = runtime::current_tuning_config();
    caps_ = {};
    caps_.num_layers = cfg.max_layers_override > 0 ? cfg.max_layers_override : 42u;
    caps_.hidden_size = 3072u;
    caps_.vocab_size = 120832u;
    caps_.max_context_len = 1048576u;
    caps_.max_active_seqs = 8u;
    if (tc.max_active_seqs.has_value()) {
      caps_.max_active_seqs = static_cast<uint32_t>(std::clamp(*tc.max_active_seqs, 1, 64));
    }
    caps_.kv_bytes_per_token_host = 12u * 1024u;
    caps_.has_engram = true;
    caps_.num_engram_layers = 4u;
    caps_.engram_n_hashes = 8u;
    caps_.drafter_kind = LOOM_DRAFTER_DFLY2;
    caps_.max_draft_k = 5u;
    prefix_cache_.clear();
    seqs_.clear();
    prefix_hits_ = 0;
    prefix_misses_ = 0;
    prefix_tokens_saved_ = 0;
    std::fprintf(stderr, "[Loom][Mock] Dummy-weights fast boot (%u layers, 0 disk I/O)\n", caps_.num_layers);
    return LOOM_OK;
  }

  LoomModelCapabilities capabilities() const override { return caps_; }

  void fill_telemetry(LoomTelemetrySnapshot& out) const override {
    out.prefix_cache_hits = prefix_hits_;
    out.prefix_cache_misses = prefix_misses_;
    out.prefix_cache_tokens_saved = prefix_tokens_saved_;
    out.prefix_cache_bytes_used = 0ULL;
  }

  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t* prefix_block_hashes,
                             uint32_t num_prefix_blocks,
                             uint32_t* out_matched_prefix_tokens) override {
    if (!out_matched_prefix_tokens) return LOOM_ERR_INVALID_ARG;
    *out_matched_prefix_tokens = 0;
    if (seqs_.find(seq_id) != seqs_.end()) return LOOM_ERR_INVALID_ARG;

    SeqState seq{};

    if (prefix_block_hashes && num_prefix_blocks > 0) {
      uint32_t matched_blks = 0;
      uint64_t prev = 0;
      std::vector<int32_t> restored_tokens;
      for (uint32_t b = 0; b < num_prefix_blocks; ++b) {
        auto it = prefix_cache_.find(prefix_block_hashes[b]);
        if (it == prefix_cache_.end() || it->second.parent != prev || it->second.block_idx != b) {
          break;
        }
        restored_tokens.insert(restored_tokens.end(), it->second.tokens.begin(), it->second.tokens.end());
        ++matched_blks;
        prev = prefix_block_hashes[b];
      }
      if (matched_blks > 0) {
        ++prefix_hits_;
        const uint32_t mtok = matched_blks * blocks::KvPrefixCache::kBlockTokens;
        prefix_tokens_saved_ += mtok;
        seq.kv_len = static_cast<int32_t>(mtok);
        seq.token_history = std::move(restored_tokens);
        seq.cached_prefix_blocks = matched_blks;
        *out_matched_prefix_tokens = mtok;
      } else {
        ++prefix_misses_;
      }
    }
    seqs_.emplace(seq_id, std::move(seq));
    return LOOM_OK;
  }

  void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) override {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return;
    if (keep_as_prefix && !it->second.corrupt) {
      publish_seq_prefix_blocks(it->second);
    }
    clear_sequence_logit_mask(seq_id);
    seqs_.erase(it);
  }

  bool has_sequence(uint64_t seq_id) const override {
    return seqs_.find(seq_id) != seqs_.end();
  }
  bool sequence_is_at_start(uint64_t seq_id) const override {
    auto it = seqs_.find(seq_id);
    return it != seqs_.end() && it->second.kv_len == 0;
  }

  LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                           const LoomSamplingParams& sampling,
                           int32_t* out_first_tokens) override {
    if (!out_first_tokens) return LOOM_ERR_INVALID_ARG;
    if (!batch.seq_ids || !batch.cu_seqlens || !batch.pos_offsets ||
        (batch.total_tokens > 0 && !batch.token_ids)) {
      return LOOM_ERR_INVALID_ARG;
    }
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

#ifdef LOOM_ENABLE_TEST_HOOKS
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
    const bool inject_subchunk2_fail = (fi && std::strcmp(fi, "prefill_second_subchunk_fail") == 0);
    const bool inject_subchunk2_oom = (fi && std::strcmp(fi, "prefill_second_subchunk_throw_bad_alloc") == 0);
#else
    const bool inject_subchunk2_fail = false;
    const bool inject_subchunk2_oom = false;
#endif

    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint32_t t0 = batch.cu_seqlens[i];
      const uint32_t t1 = batch.cu_seqlens[i + 1];
      if (t1 > t0) {
        reserve_token_history(seqs_.at(batch.seq_ids[i]).token_history, static_cast<size_t>(t1 - t0));
      }
    }

    (void)sampling;
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint64_t sid = batch.seq_ids[i];
      SeqState& seq = seqs_.at(sid);
      const uint32_t t0 = batch.cu_seqlens[i];
      const uint32_t t1 = batch.cu_seqlens[i + 1];
      const int32_t num_tokens = static_cast<int32_t>(t1 - t0);
      const int32_t pos0 = static_cast<int32_t>(batch.pos_offsets[i]);
      if (num_tokens > 0) {
        const int32_t sub =
            ((inject_subchunk2_fail || inject_subchunk2_oom) && num_tokens >= 2) ? (num_tokens / 2) : num_tokens;
        bool any_mutated = false;
        auto poison_seq = [&]() noexcept { seq.corrupt = true; };
        LoomStatus seq_st = run_post_mutation_guarded(this, any_mutated, poison_seq, [&]() -> LoomStatus {
          for (int32_t off = 0; off < num_tokens;) {
            const int32_t n = std::min(sub, num_tokens - off);
            if (off > 0) {
              if (inject_subchunk2_fail) {
                if (any_mutated) {
                  seq.corrupt = true;
                  return LOOM_ERR_SEQ_CORRUPT;
                }
                return LOOM_ERR_OOM_VRAM;
              }
              if (inject_subchunk2_oom) throw std::bad_alloc();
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
      out_first_tokens[i] = pick_token(sid, 42);
      publish_seq_prefix_blocks(seq);
    }
    return LOOM_OK;
  }

  LoomStatus decode_verify(const LoomDecodeBatchDesc& batch, LoomStepOutput* out_tokens) override {
    if (!out_tokens || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (!batch.seq_ids || !batch.last_token_ids) return LOOM_ERR_INVALID_ARG;
    const uint32_t stride = caps_.max_draft_k + 1u;

    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      auto it = seqs_.find(batch.seq_ids[i]);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      const bool has_mask = has_sequence_logit_mask(batch.seq_ids[i]);
      const uint32_t req_k = has_mask ? 0u : (batch.draft_k ? batch.draft_k[i] : 0u);
      const uint32_t k = std::min(req_k, caps_.max_draft_k);
      if (it->second.kv_len < 0 ||
          static_cast<uint64_t>(it->second.kv_len) + static_cast<uint64_t>(k) + 1ULL >
              static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }

#ifdef LOOM_ENABLE_TEST_HOOKS
    if (const std::string fi = runtime::env_string("LOOM_TEST_FAULT_INJECT"); !fi.empty()) {
      if (fi == "pre_commit_oom") return LOOM_ERR_OOM_VRAM;
      if (fi == "pre_commit_capacity") return LOOM_ERR_CAPACITY;
      if (fi == "post_mutation_corrupt" && batch.num_seqs > 0u) {
        seqs_.at(batch.seq_ids[0]).corrupt = true;
        return LOOM_ERR_SEQ_CORRUPT;
      }
    }
#endif

    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
      const uint64_t sid = batch.seq_ids[i];
      SeqState& seq = seqs_.at(sid);
      const bool has_mask = has_sequence_logit_mask(sid);
      const uint32_t req_k = has_mask ? 0u : (batch.draft_k ? batch.draft_k[i] : 0u);
      const uint32_t k = std::min(req_k, caps_.max_draft_k);
      const LoomSamplingParams sp = batch.sampling ? batch.sampling[i] : default_mock_sampling();
      const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(sp);
      out_tokens->accepted_counts[i] = k + 1u;
      reserve_token_history(seq.token_history, static_cast<size_t>(k + 1u));
      for (uint32_t j = 0; j <= k; ++j) {
        const int32_t pref = batch.last_token_ids[i] + 1 + static_cast<int32_t>(j);
        const int32_t tok = pick_token(sid, pref);
        out_tokens->accepted_tokens[i * stride + j] = tok;
        seq.token_history.push_back(tok);
        if (need_lp) {
          fill_logprob(tok, sp, &out_tokens->token_logprobs[i * stride + j]);
        }
      }
      seq.kv_len += static_cast<int32_t>(k + 1u);
    }
    return LOOM_OK;
  }

  LoomStatus step_unified(const LoomUnifiedBatchDesc& batch, LoomStepOutput* out_tokens) override {
    if (!out_tokens || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
      return LOOM_ERR_INVALID_ARG;
    }
    const uint32_t B = batch.num_seqs;
    if (B == 0) return LOOM_OK;
    if (!batch.seqs || (batch.total_input_tokens > 0 && !batch.token_ids)) {
      return LOOM_ERR_INVALID_ARG;
    }
    const uint32_t stride = caps_.max_draft_k + 1u;

    for (uint32_t i = 0; i < B; ++i) {
      const auto& sd = batch.seqs[i];
      if (static_cast<uint64_t>(sd.token_offset) + static_cast<uint64_t>(sd.num_tokens) >
          static_cast<uint64_t>(batch.total_input_tokens)) {
        return LOOM_ERR_INVALID_ARG;
      }
      auto it = seqs_.find(sd.seq_id);
      if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
      if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
      if (sd.pos_offset != static_cast<uint32_t>(it->second.kv_len)) return LOOM_ERR_INVALID_ARG;
      if (static_cast<uint64_t>(sd.pos_offset) + static_cast<uint64_t>(sd.num_tokens) >
          static_cast<uint64_t>(caps_.max_context_len)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }

#ifdef LOOM_ENABLE_TEST_HOOKS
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
#else
    [[maybe_unused]] const char* fi = nullptr;
#endif

    for (uint32_t i = 0; i < B; ++i) {
      const auto& sd = batch.seqs[i];
      if (sd.is_prefill_chunk && sd.num_tokens > 0u) {
        reserve_token_history(seqs_.at(sd.seq_id).token_history, static_cast<size_t>(sd.num_tokens));
      } else if (!sd.is_prefill_chunk) {
        reserve_token_history(seqs_.at(sd.seq_id).token_history, static_cast<size_t>(caps_.max_draft_k + 1u));
      }
    }

    bool mutated = false;
    uint32_t committed_items = 0u;
    auto poison_uncommitted = [&]() noexcept {
      for (uint32_t k = committed_items; k < B; ++k) {
        auto it = seqs_.find(batch.seqs[k].seq_id);
        if (it != seqs_.end()) it->second.corrupt = true;
      }
    };

    return run_post_mutation_guarded(this, mutated, poison_uncommitted, [&]() -> LoomStatus {
#ifdef LOOM_ENABLE_TEST_HOOKS
      if (fi && fi[0] != '\0') {
        if (std::strcmp(fi, "throw_bad_alloc") == 0) throw std::bad_alloc();
        if (std::strcmp(fi, "throw_runtime_error") == 0) {
          throw std::runtime_error("injected pre-mutation C++ exception for FFI firewall test");
        }
        if (std::strcmp(fi, "throw_unknown") == 0) throw 42;
        if (std::strcmp(fi, "post_mutation_throw_bad_alloc") == 0) {
          mutated = true;
          throw std::bad_alloc();
        }
        if (std::strcmp(fi, "post_mutation_throw_runtime_error") == 0) {
          mutated = true;
          throw std::runtime_error("injected post-mutation runtime_error");
        }
        if (std::strcmp(fi, "post_mutation_throw_unknown") == 0) {
          mutated = true;
          throw 42;
        }
      }
      const bool partial_post_bad_alloc = (fi && std::strcmp(fi, "post_mutation_partial_throw_bad_alloc") == 0);
      const bool inject_subchunk2_fail = (fi && std::strcmp(fi, "prefill_second_subchunk_fail") == 0);
      const bool inject_subchunk2_oom = (fi && std::strcmp(fi, "prefill_second_subchunk_throw_bad_alloc") == 0);
#else
      const bool partial_post_bad_alloc = false;
      const bool inject_subchunk2_fail = false;
      const bool inject_subchunk2_oom = false;
#endif

      for (uint32_t i = 0; i < B; ++i) {
        if (partial_post_bad_alloc && i > 0u) {
          mutated = true;
          throw std::bad_alloc();
        }
        const auto& sd = batch.seqs[i];
        SeqState& seq = seqs_.at(sd.seq_id);
        const bool need_lp = (out_tokens->token_logprobs != nullptr) && sampling::want_logprobs(sd.sampling);
        if (sd.is_prefill_chunk) {
          if (sd.num_tokens > 0) {
            const uint32_t sub =
                ((inject_subchunk2_fail || inject_subchunk2_oom) && sd.num_tokens >= 2u) ? (sd.num_tokens / 2u)
                                                                                         : sd.num_tokens;
            for (uint32_t off = 0; off < sd.num_tokens;) {
              const uint32_t n = std::min(sub, sd.num_tokens - off);
              if (off > 0u) {
                if (inject_subchunk2_fail) {
                  seq.corrupt = true;
                  return LOOM_ERR_SEQ_CORRUPT;
                }
                if (inject_subchunk2_oom) throw std::bad_alloc();
              }
              mutated = true;
              seq.token_history.insert(seq.token_history.end(),
                                       batch.token_ids + sd.token_offset + off,
                                       batch.token_ids + sd.token_offset + off + n);
              seq.kv_len = static_cast<int32_t>(sd.pos_offset + off + n);
              off += n;
            }
            mutated = false;
          }
          if (sd.emit_next_token) {
            const int32_t tok = pick_token(sd.seq_id, 42);
            out_tokens->accepted_tokens[i * stride] = tok;
            if (need_lp) {
              fill_logprob(tok, sd.sampling, &out_tokens->token_logprobs[i * stride]);
            }
            out_tokens->accepted_counts[i] = 1;
            publish_seq_prefix_blocks(seq);
          } else {
            out_tokens->accepted_counts[i] = 0;
          }
        } else {
          const int32_t last_tok = (sd.num_tokens > 0) ? batch.token_ids[sd.token_offset] : 42;
          const bool has_mask = has_sequence_logit_mask(sd.seq_id);
          const uint32_t k = clamp_draft_k_to_context(
              sd.draft_k, caps_.max_draft_k, sd.pos_offset, caps_.max_context_len, has_mask);
          for (uint32_t j = 0; j <= k; ++j) {
            const int32_t tok = pick_token(sd.seq_id, last_tok + 1 + static_cast<int32_t>(j));
            out_tokens->accepted_tokens[i * stride + j] = tok;
            seq.token_history.push_back(tok);
            if (need_lp) {
              fill_logprob(tok, sd.sampling, &out_tokens->token_logprobs[i * stride + j]);
            }
          }
          seq.kv_len += static_cast<int32_t>(k + 1u);
          out_tokens->accepted_counts[i] = k + 1u;
        }
        committed_items = i + 1u;
      }
      mutated = false;
      return LOOM_OK;
    });
  }

 private:
  struct SeqState {
    std::vector<int32_t> token_history;
    int32_t kv_len = 0;
    uint32_t cached_prefix_blocks = 0;
    bool corrupt = false;
  };

  int32_t pick_token(uint64_t seq_id, int32_t preferred) const {
    const int32_t V = std::max<int32_t>(1, static_cast<int32_t>(caps_.vocab_size));
    const int32_t norm = ((preferred % V) + V) % V;
    size_t num_words = 0;
    const uint64_t* mask = get_sequence_logit_mask(seq_id, &num_words);
    if (!mask || num_words == 0) return norm;
    {
      const size_t w = static_cast<size_t>(norm) >> 6;
      const uint32_t b = static_cast<uint32_t>(norm) & 63u;
      if (w < num_words && ((mask[w] >> b) & 1ULL) != 0ULL) return norm;
    }
    int32_t fallback_tok = -1;
    for (size_t w = 0; w < num_words; ++w) {
      const uint64_t bits = mask[w];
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
    return (fallback_tok >= 0) ? fallback_tok : norm;
  }

  void fill_logprob(int32_t chosen, const LoomSamplingParams& sp, LoomTokenLogprob* out_lp) const {
    if (!out_lp) return;
    const int32_t V = std::max<int32_t>(1, static_cast<int32_t>(caps_.vocab_size));
    out_lp->token_id = chosen;
    out_lp->logprob = -0.1f;
    const uint32_t n_top = std::min<uint32_t>(sp.top_logprobs, LOOM_MAX_TOP_LOGPROBS);
    out_lp->num_top_logprobs = n_top;
    for (uint32_t t = 0; t < n_top; ++t) {
      out_lp->top_logprobs[t].token_id = (t == 0) ? chosen : ((chosen + static_cast<int32_t>(t)) % V);
      out_lp->top_logprobs[t].logprob = -0.1f - 0.5f * static_cast<float>(t);
    }
  }

  void publish_seq_prefix_blocks(SeqState& seq) {
    (void)memory::publish_prefix_best_effort(seq.corrupt, /*suppressed=*/false, [&]() {
#ifdef LOOM_ENABLE_TEST_HOOKS
      if (runtime::env_string("LOOM_TEST_FAULT_INJECT") == "prefix_publish_throw_bad_alloc") {
        throw std::bad_alloc();
      }
#endif
      constexpr uint32_t kBlk = blocks::KvPrefixCache::kBlockTokens;
      const uint32_t avail_toks = static_cast<uint32_t>(
          std::min<size_t>(static_cast<size_t>(std::max(0, seq.kv_len)), seq.token_history.size()));
      const uint32_t total_blks = avail_toks / kBlk;
      if (total_blks <= seq.cached_prefix_blocks) return;

      const auto hashes = blocks::KvPrefixCache::compute_block_hashes(seq.token_history.data(),
                                                                      static_cast<size_t>(total_blks) * kBlk);
      if (hashes.size() < total_blks) return;
      uint64_t prev = (seq.cached_prefix_blocks > 0) ? hashes[seq.cached_prefix_blocks - 1] : 0ULL;
      for (uint32_t b = seq.cached_prefix_blocks; b < total_blks; ++b) {
        CachedBlock blk{};
        blk.parent = prev;
        blk.block_idx = b;
        const size_t off = static_cast<size_t>(b) * kBlk;
        blk.tokens.assign(seq.token_history.begin() + static_cast<std::ptrdiff_t>(off),
                          seq.token_history.begin() + static_cast<std::ptrdiff_t>(off + kBlk));
        prefix_cache_.emplace(hashes[b], std::move(blk));
        prev = hashes[b];
      }
      seq.cached_prefix_blocks = total_blks;
    });
  }

  struct CachedBlock {
    uint64_t parent = 0;
    uint32_t block_idx = 0;
    std::vector<int32_t> tokens;
  };

  LoomModelCapabilities caps_{};
  std::unordered_map<uint64_t, SeqState> seqs_;
  std::unordered_map<uint64_t, CachedBlock> prefix_cache_;
  uint64_t prefix_hits_ = 0;
  uint64_t prefix_misses_ = 0;
  uint64_t prefix_tokens_saved_ = 0;
};

}  // namespace

std::unique_ptr<ILoomModel> create_mock_model() {
  return std::make_unique<MockModel>();
}

}  // namespace loom
