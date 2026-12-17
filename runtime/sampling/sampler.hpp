#ifndef LOOM_CORE_SAMPLING_SAMPLER_HPP
#define LOOM_CORE_SAMPLING_SAMPLER_HPP

#include "loom.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace loom::sampling {

/* Reusable per-model CPU scratch workspace for zero-allocation steady-state sampling. */
struct SamplerWorkspace {
  std::vector<std::pair<float, int32_t>> pairs;
  std::vector<double> probs;
  std::vector<float> tmp_vals;
  std::vector<int32_t> tmp_ids;
  std::vector<float> penalized_logits;
  std::vector<int32_t> sorted_history;
  std::vector<std::pair<int32_t, int32_t>> history_counts;
};

/* Returns true if repetition_penalty, frequency_penalty, or presence_penalty is active.
 * Note: zero-initialized repetition_penalty (0.0f) is treated as neutral (1.0f). */
bool has_logit_penalties(const LoomSamplingParams& sp);

/* Returns true if min_p probability floor filtering is active (0 < min_p <= 1). */
bool has_min_p(const LoomSamplingParams& sp);

/* Returns true if the caller requested chosen-token logprob or top-N logprobs. */
inline bool want_logprobs(const LoomSamplingParams& sp) {
  return (sp.return_logprobs != 0u) || (sp.top_logprobs > 0u);
}

/* Compute exact FP64 log-softmax chosen logprob and up to `top_n` (<= LOOM_MAX_TOP_LOGPROBS)
 * descending alternative logprobs in O(V) with zero heap allocation. */
void compute_token_logprob(const float* eff_logits,
                           int32_t vocab_size,
                           int32_t chosen_tok,
                           uint32_t top_n,
                           LoomTokenLogprob* out_lp);

/* Generate a non-zero SplitMix64 per-sequence RNG seed when caller passes seed == 0. */
uint64_t make_seq_seed(uint64_t seq_id);

/* Deterministic per-position RNG seed derivation shared identically across k=0 and k>0 verify. */
uint64_t derive_step_seed(const LoomSamplingParams& sp, uint64_t seq_seed, uint64_t step_pos);

/* Apply repetition / frequency / presence penalties to raw_logits[0..vocab_size) into
 * ws.penalized_logits and return a pointer to the penalized logits row. */
const float* apply_penalties_to_row(const float* raw_logits,
                                    int32_t vocab_size,
                                    const LoomSamplingParams& sp,
                                    const int32_t* history_tokens,
                                    size_t history_len,
                                    const int32_t* extra_tokens,
                                    size_t extra_len,
                                    SamplerWorkspace& ws);

/* Apply penalties AND optional allowed-token bitset mask (disallowed -> -INFINITY) to raw_logits.
 * If allowed_bitset is active and NO allowed token has a valid (> -inf, non-NaN) logit,
 * sets *out_all_masked = true (if non-null) and returns nullptr (NEVER silently drops the mask!). */
const float* apply_penalties_and_mask_to_row(const float* raw_logits,
                                             int32_t vocab_size,
                                             const LoomSamplingParams& sp,
                                             const int32_t* history_tokens,
                                             size_t history_len,
                                             const int32_t* extra_tokens,
                                             size_t extra_len,
                                             const uint64_t* allowed_bitset,
                                             size_t bitset_words,
                                             SamplerWorkspace& ws,
                                             bool* out_all_masked = nullptr);

/* Sample 1 token from pre-extracted descending Top-K pairs (e.g. GPU loom_dev_topk_f32).
 * Applies temperature scaling, min_p filtering, top_p nucleus truncation, and deterministic RNG.
 * Caller must ensure !has_logit_penalties(sp) and sp.temperature > 0.0f. */
int32_t sample_from_sorted_topk(const int32_t* topk_ids,
                                const float* topk_vals,
                                int32_t k,
                                const LoomSamplingParams& sp,
                                uint64_t rng_seed);

/* Sample 1 token from a full CPU FP32 logits row [vocab_size].
 * Supports:
 *   - Greedy (temperature <= 0.0f) with or without logit penalties (exact ascending-ID tie-break)
 *   - Full-vocab top_k == 0 via O(V) zero-sort (temperature), O(V) log-floor (min_p),
 *     and O(V) mx - 20.0f hot-prefix nucleus (top_p)
 *   - Arbitrary top_k > 0 via partial selection + exact min_p -> top_p filtering
 *   - Repetition, frequency, and presence penalties over history_tokens + extra_tokens */
int32_t sample_from_logits_row(const float* raw_logits,
                               int32_t vocab_size,
                               const LoomSamplingParams& sp,
                               uint64_t rng_seed,
                               const int32_t* history_tokens,
                               size_t history_len,
                               const int32_t* extra_tokens,
                               size_t extra_len,
                               SamplerWorkspace& ws,
                               const uint64_t* allowed_bitset = nullptr,
                               size_t bitset_words = 0,
                               LoomTokenLogprob* out_logprob = nullptr,
                               bool* out_all_masked = nullptr);

/* Exact 1-draw inverse-CDF coupled speculative verification across (actual_k + 1) rows.
 * Guarantees exact target distribution AND 100% seed-reproducible k>0 == k=0 invariance
 * across all sampling modes (greedy, T>0, top_k, top_p, min_p, repetition/frequency/presence penalties).
 *
 * Arguments:
 *   - logits_all:    [actual_k + 1, vocab_size] CPU FP32 logits (required if topk_ids_all == nullptr)
 *   - topk_ids_all:  optional [actual_k + 1, topk_stride] GPU Top-K IDs (used iff !has_logit_penalties && T > 0)
 *   - topk_vals_all: optional [actual_k + 1, topk_stride] GPU Top-K values
 *   - verify_toks:   [actual_k + 1] where verify_toks[0] = anchor (last committed token),
 *                    verify_toks[1..actual_k] = proposed draft tokens
 *   - history_tokens: committed sequence history strictly BEFORE verify_toks[0]
 *   - out_accepted_tokens: receives accepted tokens [0..return_val - 1]
 * Returns accepted count in [1, actual_k + 1]. */
uint32_t verify_spec_rows(const float* logits_all,
                          const int32_t* topk_ids_all,
                          const float* topk_vals_all,
                          int32_t topk_stride,
                          int32_t vocab_size,
                          const LoomSamplingParams& sp,
                          uint64_t seq_seed,
                          int32_t start_pos,
                          int32_t actual_k,
                          const int32_t* verify_toks,
                          const int32_t* history_tokens,
                          size_t history_len,
                          int32_t* out_accepted_tokens,
                          SamplerWorkspace& ws,
                          LoomTokenLogprob* out_logprobs = nullptr);

}  // namespace loom::sampling

#endif /* LOOM_CORE_SAMPLING_SAMPLER_HPP */
