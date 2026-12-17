#ifndef LOOM_MODEL_INTERFACE_HPP
#define LOOM_MODEL_INTERFACE_HPP

#include "loom.h"
#include "loom_cpu_ops.h"
#include "speculative/speculative_step.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

/*
 * Minimal flat model contract (Zero-Inheritance Composition).
 * Each supported architecture lives under runtime/models/,
 * directly reading native HF config.json + safetensors and assembling the shared system blocks.
 */
class ILoomModel {
 public:
  virtual ~ILoomModel() = default;
  virtual void set_cpu_pool(LoomCpuPoolHandle pool) { (void)pool; }
  virtual LoomStatus load(const LoomEngineConfig& cfg) = 0;
  virtual LoomModelCapabilities capabilities() const = 0;
  virtual uint64_t host_pinned_bytes() const { return 0; }
  virtual uint64_t vram_used_bytes() const { return 0; }
  virtual void fill_telemetry(LoomTelemetrySnapshot& out) const {
    out.host_pinned_bytes = host_pinned_bytes();
    out.vram_used_bytes = vram_used_bytes();
  }
  virtual LoomStatus create_sequence(uint64_t seq_id,
                                     const uint64_t* prefix_block_hashes,
                                     uint32_t num_prefix_blocks,
                                     uint32_t* out_matched_prefix_tokens) {
    (void)seq_id;
    (void)prefix_block_hashes;
    (void)num_prefix_blocks;
    if (out_matched_prefix_tokens) *out_matched_prefix_tokens = 0;
    return LOOM_OK;
  }
  virtual void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) {
    (void)seq_id;
    (void)keep_as_prefix;
  }
  virtual LoomStatus set_sequence_logit_mask(uint64_t seq_id,
                                             const uint64_t* allowed_bitset,
                                             uint32_t num_words) {
    if (!allowed_bitset || num_words == 0u) {
      seq_logit_masks_.erase(seq_id);
      return LOOM_OK;
    }
    const uint32_t vocab = capabilities().vocab_size;
    if (vocab == 0u) return LOOM_ERR_INVALID_ARG;
    const uint32_t max_words = (vocab - 1u) / 64u + 1u;
    if (num_words > max_words) return LOOM_ERR_INVALID_ARG;
    bool any_allowed = false;
    for (uint32_t w = 0u; w < num_words; ++w) {
      uint64_t bits = allowed_bitset[w];
      const uint32_t base_tok = w * 64u;
      if (base_tok >= vocab) break;
      const uint32_t rem = vocab - base_tok;
      if (rem < 64u) bits &= ((1ULL << rem) - 1ULL);
      if (bits != 0ULL) {
        any_allowed = true;
        break;
      }
    }
    if (!any_allowed) return LOOM_ERR_INVALID_ARG;
    auto& dst = seq_logit_masks_[seq_id];
    dst.assign(allowed_bitset, allowed_bitset + num_words);
    return LOOM_OK;
  }
  void clear_sequence_logit_mask(uint64_t seq_id) { seq_logit_masks_.erase(seq_id); }
  const uint64_t* get_sequence_logit_mask(uint64_t seq_id, size_t* out_words) const {
    auto it = seq_logit_masks_.find(seq_id);
    if (it == seq_logit_masks_.end() || it->second.empty()) {
      if (out_words) *out_words = 0u;
      return nullptr;
    }
    if (out_words) *out_words = it->second.size();
    return it->second.data();
  }
  bool has_sequence_logit_mask(uint64_t seq_id) const {
    auto it = seq_logit_masks_.find(seq_id);
    return it != seq_logit_masks_.end() && !it->second.empty();
  }
  /* ==========================================================================
   * Step-Granularity Execution Contracts (Single-Thread Owned, All-or-Nothing)
   *
   * Common Preconditions (enforced by C ABI layer + each ILoomModel impl):
   *   - Single-thread ownership: all calls on a model instance are serialized
   *     on one engine thread (no concurrent step/create/release calls).
   *   - Model is loaded (`load()` returned LOOM_OK).
   *   - Every seq_id in a batch is unique (no duplicates) and was previously
   *     created via create_sequence() (sequences are NEVER implicitly created).
   *   - Every input token ID satisfies 0 <= id < capabilities().vocab_size.
   *   - Every LoomSamplingParams has finite in-range parameters (byte-identical
   *     to the v1 C11 ABI layout).
   *
   * Common Per-Sequence Transactional & Error-Code Semantics:
   *   - Atomicity is strictly PER-SEQUENCE (not whole-batch): in a multi-sequence
   *     batch executed sequentially or by sub-batch, earlier sequences `0..k-1`
   *     that already committed publish their `accepted_counts[i] != UINT32_MAX`
   *     and stay committed if a later sequence `k` fails. Callers MUST inspect
   *     the `UINT32_MAX` sentinel in `accepted_counts` and NEVER retry already-
   *     committed sequences as a whole batch.
   *   - Pre-commit errors (LOOM_ERR_INVALID_ARG, LOOM_ERR_NOT_FOUND,
   *     LOOM_ERR_CAPACITY, LOOM_ERR_OOM_VRAM, LOOM_ERR_OOM_HOST) leave each
   *     uncommitted sequence's committed KV/recurrent state, seq_len,
   *     token_history, and caller `accepted_counts[i] == UINT32_MAX` sentinel
   *     untouched so callers may safely retry or abort those uncommitted items.
   *   - Token history capacity MUST be reserved before irreversible GPU/state
   *     mutation so post-verify metadata commit cannot fail or throw bad_alloc.
   *   - Unrecoverable failures AFTER irreversible GPU/KV/recurrent mutation
   *     poison affected uncommitted sequence(s) (`seq.corrupt = true`), return
   *     LOOM_ERR_SEQ_CORRUPT (non-retryable), NEVER publish `accepted_counts` or
   *     advance `seq_len` for poisoned items, and prevent snapshotting them into
   *     prefix caches.
   *   - Any subsequent step on a poisoned sequence returns LOOM_ERR_SEQ_CORRUPT
   *     immediately until release_sequence(seq_id, false) is called.
   *   - Error codes:
   *       LOOM_OK                 : step committed cleanly.
   *       LOOM_ERR_INVALID_ARG    : malformed descriptor, pos_offset != seq_len,
   *                                 context overflow, OOB token, or bad mask.
   *       LOOM_ERR_NOT_FOUND      : unknown seq_id.
   *       LOOM_ERR_CAPACITY       : retryable pool/slot/cache exhaustion.
   *       LOOM_ERR_OOM_VRAM       : pre-commit device memory exhaustion.
   *       LOOM_ERR_OOM_HOST       : pre-commit host memory exhaustion.
   *       LOOM_ERR_IO             : storage/NVMe read failure.
   *       LOOM_ERR_CUDA           : pre-commit GPU/device backend failure.
   *       LOOM_ERR_SEQ_CORRUPT    : post-mutation failure; sequence poisoned.
   *       LOOM_ERR_INTERNAL       : internal invariant violation.
   * ========================================================================== */

  /* Execute one ragged 1D prefill batch across `batch.num_seqs` sequences.
   *
   * Preconditions:
   *   - batch.cu_seqlens[0] == 0, non-decreasing, cu_seqlens[num_seqs] == total_tokens.
   *   - For every sequence i: batch.pos_offsets[i] == committed seq_len and
   *     pos_offsets[i] + (cu_seqlens[i+1] - cu_seqlens[i]) <= max_context_len.
   *   - out_first_tokens has space for at least `batch.num_seqs` entries.
   *
   * Postconditions (on LOOM_OK):
   *   - Advances each sequence's committed KV/recurrent state, seq_len, and
   *     token_history by its chunk length (cu_seqlens[i+1] - cu_seqlens[i]).
   *   - Writes the sampled next token for each sequence i to out_first_tokens[i].
   *   - Updates prefix-cache blocks for full aligned blocks when enabled. */
  virtual LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                                   const LoomSamplingParams& sampling,
                                   int32_t* out_first_tokens) = 0;

  /* Execute one decode (+ optional speculative draft/verify) batch.
   *
   * Preconditions:
   *   - For every sequence i: committed seq_len + 1 <= max_context_len.
   *   - out_tokens->accepted_counts has space for `batch.num_seqs`, and
   *     out_tokens->accepted_tokens (and optional token_logprobs if non-NULL)
   *     has stride `capabilities().max_draft_k + 1` per sequence.
   *   - Requested batch.draft_k[i] is clamped to remaining context and
   *     capabilities().max_draft_k (forced to 0 when a sequence logit mask
   *     is active).
   *
   * Postconditions (on LOOM_OK):
   *   - For each sequence i, commits `a_i` accepted tokens (`1 <= a_i <= k_i + 1`)
   *     into KV/recurrent state, seq_len, and token_history, then writes
   *     out_tokens->accepted_tokens[i * stride .. +a_i) (and token_logprobs
   *     when requested) and finally publishes out_tokens->accepted_counts[i] = a_i.
   *   - Rejected draft states are rolled back cleanly before commit so
   *     draft_k > 0 matches draft_k == 0 (SPEC-EXACT). */
  virtual LoomStatus decode_verify(const LoomDecodeBatchDesc& batch,
                                   LoomStepOutput* out_tokens) = 0;

  /* Execute one vLLM V1-style unified ragged step mixing chunked prefill slices
   * and decode/speculative-verify slices in a single pass.
   *
   * Preconditions:
   *   - For every slice i: token_offset + num_tokens <= batch.total_input_tokens,
   *     pos_offset == committed seq_len (strict assertion; NEVER resets on 0),
   *     and pos_offset + num_tokens <= max_context_len (decode requires num_tokens >= 1).
   *   - out_tokens->accepted_counts (caller may pre-fill with UINT32_MAX to
   *     observe partial completion across independent sequences) and
   *     out_tokens->accepted_tokens (stride `max_draft_k + 1`) are non-NULL.
   *
   * Postconditions (on LOOM_OK):
   *   - Intermediate prefill chunks (`is_prefill_chunk && !emit_next_token`)
   *     advance KV/recurrent state & token_history and publish accepted_counts[i] = 0.
   *   - Final prefill chunks (`is_prefill_chunk && emit_next_token`) publish
   *     accepted_counts[i] = 1 and the first sampled token (plus optional logprob).
   *   - Decode slices (`!is_prefill_chunk`) commit `1 <= a_i <= eff_k + 1` verified
   *     tokens with SPEC-EXACT rollback semantics and publish accepted_counts[i] = a_i.
   *   - On failure, accepted_counts[i] is NEVER written for any uncommitted or
   *     poisoned slice (preserving the caller's UINT32_MAX sentinel). */
  virtual LoomStatus step_unified(const LoomUnifiedBatchDesc& batch,
                                  LoomStepOutput* out_tokens) = 0;

  /* Zero-allocation diagnostic message slot for post-mutation / model error reporting. */
  void clear_last_error_detail() noexcept { last_error_buf_[0] = '\0'; }
  void set_last_error_detail(const char* msg) noexcept {
    if (!msg || msg[0] == '\0') {
      last_error_buf_[0] = '\0';
      return;
    }
    std::snprintf(last_error_buf_, sizeof(last_error_buf_), "%s", msg);
  }
  const char* last_error_detail() const noexcept { return last_error_buf_; }

 protected:
  std::unordered_map<uint64_t, std::vector<uint64_t>> seq_logit_masks_;
  char last_error_buf_[256] = {};
};

/* Shared speculative/transactional helpers live in runtime/speculative/speculative_step.hpp. */
inline void reserve_token_history(std::vector<int32_t>& hist, size_t extra_tokens) {
  speculative::reserve_token_history_geometric(hist, extra_tokens);
}
using speculative::clamp_draft_k_to_context;
using speculative::run_chunked_subbatches;
using speculative::run_post_mutation_guarded;
using speculative::SpecStepLedger;

/* Strong exception-safe L1 expert promotion planner:
 * Pre-allocates ALL scratch buffers (`out_hot_l2`, `out_victims`) BEFORE mutating any L1/L2
 * score/slot metadata so a host std::bad_alloc leaves L1/L2 tables 100% untouched & consistent! */
inline bool plan_l1_expert_promotions(size_t total_experts,
                                      size_t l1_used,
                                      size_t max_promotes,
                                      float decay,
                                      const uint32_t* hits_host,
                                      const int32_t* l1_key_to_slot,
                                      std::vector<float>& l1_all_scores,
                                      std::vector<float>& l1_slot_score,
                                      uint64_t& l1_hits,
                                      uint64_t& l1_misses,
                                      std::vector<int32_t>& out_hot_l2,
                                      std::vector<uint32_t>& out_victims,
                                      size_t& out_num_v) noexcept {
  out_num_v = 0u;
  try {
    /* Phase 1 (purely fallible allocation, ZERO mutations to L1/L2 state): */
    out_hot_l2.clear();
    out_hot_l2.reserve(total_experts);
    out_victims.resize(l1_used);
  } catch (...) {
    out_hot_l2.clear();
    out_victims.clear();
    return false;
  }

  /* Phase 2 (noexcept score update + candidate/victim selection; cannot throw or allocate!): */
  for (size_t g = 0u; g < total_experts; ++g) {
    l1_all_scores[g] *= decay;
    const uint32_t h = hits_host[g];
    const int32_t slot = l1_key_to_slot[g];
    if (h > 0u) {
      l1_all_scores[g] += static_cast<float>(h);
      if (slot >= 0) {
        l1_hits += h;
      } else {
        l1_misses += h;
        out_hot_l2.push_back(static_cast<int32_t>(g));
      }
    }
    if (slot >= 0) {
      l1_slot_score[static_cast<size_t>(slot)] = l1_all_scores[g];
    }
  }
  if (out_hot_l2.empty() || l1_used == 0u || max_promotes == 0u) return true;

  const size_t num_cands = std::min<size_t>(max_promotes, out_hot_l2.size());
  std::partial_sort(out_hot_l2.begin(), out_hot_l2.begin() + static_cast<std::ptrdiff_t>(num_cands),
                    out_hot_l2.end(),
                    [&](int32_t a, int32_t b) { return l1_all_scores[a] > l1_all_scores[b]; });

  std::iota(out_victims.begin(), out_victims.end(), 0u);
  out_num_v = std::min<size_t>(num_cands, out_victims.size());
  std::partial_sort(out_victims.begin(), out_victims.begin() + static_cast<std::ptrdiff_t>(out_num_v),
                    out_victims.end(),
                    [&](uint32_t a, uint32_t b) { return l1_slot_score[a] < l1_slot_score[b]; });
  return true;
}

/* Built-in model factories (registered automatically inside ModelRegistry). */
std::unique_ptr<ILoomModel> create_hy4_flash_model();
std::unique_ptr<ILoomModel> create_qwen4_moe_model();
std::unique_ptr<ILoomModel> create_dsv41_flash_model();
std::unique_ptr<ILoomModel> create_model_by_arch(const std::string& hf_arch);

}  // namespace loom

#endif /* LOOM_MODEL_INTERFACE_HPP */
