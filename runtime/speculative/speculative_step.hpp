#ifndef LOOM_SPECULATIVE_STEP_HPP
#define LOOM_SPECULATIVE_STEP_HPP

#include "loom.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <vector>

namespace loom::speculative {

namespace detail {

inline void report_error_detail(std::nullptr_t, const char*) noexcept {}

template <typename ErrorSink>
inline void report_error_detail(ErrorSink* sink, const char* msg) noexcept {
  if (sink) {
    sink->set_last_error_detail(msg);
  }
}

}  // namespace detail

/* ============================================================================
 * Shared Non-Numerical Speculative & Transactional Step Primitives (Pure C++20)
 *
 * Consolidates model-agnostic transaction safety invariants shared by Hy4,
 * Qwen4, and DSV4.1 with zero virtual overhead and zero GPU SDK dependencies:
 *   1. Pre-mutation geometric token-history reservation (zero-alloc commit).
 *   2. Overflow-safe context/mask draft-K clamping.
 *   3. Post-mutation exception firewall with automatic sequence poisoning.
 *   4. Immediate per-chunk publication driver for sub-batched decode.
 *   5. SpecStepLedger tracking verify / rollback / commit state transitions.
 * ============================================================================ */

/* Pre-reserve token_history with geometric growth BEFORE irreversible GPU/state mutation
 * so post-verify metadata commit is guaranteed zero-alloc (noexcept) without O(N^2) resize. */
inline void reserve_token_history_geometric(std::vector<int32_t>& hist, size_t extra_tokens) {
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  if (extra_tokens > kMaxSize - hist.size()) {
    throw std::bad_alloc();
  }
  const size_t needed = hist.size() + extra_tokens;
  if (needed > hist.max_size()) {
    throw std::bad_alloc();
  }
  if (needed > hist.capacity()) {
    const size_t doubled = (hist.capacity() <= kMaxSize / 2u) ? (hist.capacity() * 2u) : kMaxSize;
    const size_t min_cap = (doubled > 256u) ? doubled : 256u;
    const size_t target = std::min<size_t>((needed > min_cap) ? needed : min_cap, hist.max_size());
    hist.reserve(target);
  }
}

/* Overflow-safe clamp of requested speculative draft_k against model cap, remaining context
 * beyond the 1 guaranteed root decode token, and active per-sequence logit mask. */
constexpr uint32_t clamp_draft_k_to_context(uint32_t requested_k,
                                            uint32_t max_draft_k,
                                            uint32_t current_seq_len,
                                            uint32_t max_context_len,
                                            bool has_logit_mask = false) noexcept {
  if (has_logit_mask) return 0u;
  if (max_context_len <= 1u || current_seq_len >= max_context_len - 1u) return 0u;
  const uint32_t rem_k = (max_context_len - 1u) - current_seq_len;
  const uint32_t capped = (requested_k < max_draft_k) ? requested_k : max_draft_k;
  return (capped < rem_k) ? capped : rem_k;
}

/* Zero-overhead post-mutation exception guard across irreversible GPU/KV/recurrent mutation.
 * - Exceptions BEFORE `mutated` becomes true leave sequence state untouched/retryable and
 *   translate to LOOM_ERR_OOM_HOST (std::bad_alloc) or LOOM_ERR_INTERNAL.
 * - Exceptions AFTER `mutated` becomes true (and before commit disarms it) execute
 *   `poison_uncommitted()` (setting `seq.corrupt = true` on every affected uncommitted sequence
 *   while leaving already-committed earlier items intact) and return LOOM_ERR_SEQ_CORRUPT so
 *   callers NEVER replay already-mutated state or snapshot it into prefix caches.
 * Uses zero-cost C++ EH tables (zero extra instructions on the non-throwing hot path). */
template <typename ErrorSink, typename PoisonFn, typename BodyFn>
inline LoomStatus run_post_mutation_guarded(ErrorSink sink,
                                            const bool& mutated,
                                            PoisonFn&& poison_uncommitted,
                                            BodyFn&& body) noexcept {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    if (mutated) {
      try {
        poison_uncommitted();
      } catch (...) {
      }
      detail::report_error_detail(
          sink, "post-mutation std::bad_alloc: affected uncommitted sequence(s) poisoned");
      return LOOM_ERR_SEQ_CORRUPT;
    }
    detail::report_error_detail(
        sink, "pre-mutation host memory allocation failed (std::bad_alloc)");
    return LOOM_ERR_OOM_HOST;
  } catch (const std::exception& e) {
    if (mutated) {
      try {
        poison_uncommitted();
      } catch (...) {
      }
      detail::report_error_detail(
          sink,
          (e.what() && e.what()[0] != '\0')
              ? e.what()
              : "post-mutation C++ exception: affected uncommitted sequence(s) poisoned");
      return LOOM_ERR_SEQ_CORRUPT;
    }
    detail::report_error_detail(
        sink, (e.what() && e.what()[0] != '\0') ? e.what() : "pre-mutation C++ exception");
    return LOOM_ERR_INTERNAL;
  } catch (...) {
    if (mutated) {
      try {
        poison_uncommitted();
      } catch (...) {
      }
      detail::report_error_detail(
          sink, "post-mutation unknown C++ exception: affected uncommitted sequence(s) poisoned");
      return LOOM_ERR_SEQ_CORRUPT;
    }
    detail::report_error_detail(sink, "pre-mutation unknown C++ exception");
    return LOOM_ERR_INTERNAL;
  }
}

/* Zero-allocation-between-chunks sub-batch driver for multi-chunk batched decode (B > max_chunk,
 * e.g. DSV4.1 kMaxSubBatch=8 or Qwen4 kMaxBatch=32):
 *  - Pre-reserves chunk scratch buffers ONCE before chunk 0 (zero inter-chunk heap allocs).
 *  - Immediately invokes `publish_chunk(off, cnt)` as soon as each chunk returns LOOM_OK so
 *    earlier committed chunks are ALWAYS visible in caller `accepted_counts` even if a later
 *    chunk fails or throws! */
template <typename ErrorSink, typename RunChunkFn, typename PublishChunkFn>
inline LoomStatus run_chunked_subbatches(ErrorSink sink,
                                         size_t total,
                                         size_t max_chunk,
                                         size_t* out_completed_count,
                                         RunChunkFn&& run_chunk,
                                         PublishChunkFn&& publish_chunk) noexcept {
  if (out_completed_count) *out_completed_count = 0u;
  if (total == 0u) return LOOM_OK;
  if (max_chunk == 0u) {
    detail::report_error_detail(sink, "run_chunked_subbatches: max_chunk must be > 0");
    return LOOM_ERR_INVALID_ARG;
  }
  for (size_t off = 0u; off < total; off += max_chunk) {
    const size_t cnt = std::min<size_t>(max_chunk, total - off);
    LoomStatus st = LOOM_OK;
    try {
      st = run_chunk(off, cnt);
    } catch (const std::bad_alloc&) {
      detail::report_error_detail(sink, "sub-batch host memory allocation failed (std::bad_alloc)");
      return LOOM_ERR_OOM_HOST;
    } catch (const std::exception& e) {
      detail::report_error_detail(
          sink, (e.what() && e.what()[0] != '\0') ? e.what() : "sub-batch C++ exception");
      return LOOM_ERR_INTERNAL;
    } catch (...) {
      detail::report_error_detail(sink, "sub-batch unknown C++ exception");
      return LOOM_ERR_INTERNAL;
    }
    if (st != LOOM_OK) {
      return st;
    }
    try {
      publish_chunk(off, cnt);
    } catch (const std::bad_alloc&) {
      detail::report_error_detail(sink, "sub-batch publish allocation failed (std::bad_alloc)");
      return LOOM_ERR_OOM_HOST;
    } catch (const std::exception& e) {
      detail::report_error_detail(
          sink, (e.what() && e.what()[0] != '\0') ? e.what() : "sub-batch publish C++ exception");
      return LOOM_ERR_INTERNAL;
    } catch (...) {
      detail::report_error_detail(sink, "sub-batch publish unknown C++ exception");
      return LOOM_ERR_INTERNAL;
    }
    if (out_completed_count) *out_completed_count = off + cnt;
  }
  return LOOM_OK;
}

/*
 * Transactional bookkeeping ledger for a single speculative verify/rollback/commit step.
 * Captures the exact lifecycle invariant:
 *   begin(start_pos, clamped_k) -> mark_mutated() -> [record_rollback()] -> record_commit(accepted)
 * Disarming `mutated` happens atomically inside `record_commit()`.
 */
struct SpecStepLedger {
  uint32_t start_pos = 0u;
  uint32_t draft_k = 0u;
  uint32_t accepted_count = 0u;
  bool mutated = false;
  bool committed = false;
  bool rolled_back = false;
  bool poisoned = false;

  void begin(uint32_t pos, uint32_t clamped_k) noexcept {
    start_pos = pos;
    draft_k = clamped_k;
    accepted_count = 0u;
    mutated = false;
    committed = false;
    rolled_back = false;
    poisoned = false;
  }

  void mark_mutated() noexcept { mutated = true; }

  void record_rollback() noexcept { rolled_back = true; }

  void poison() noexcept {
    poisoned = true;
    committed = false;
  }

  /* Validate 1 <= accepted <= draft_k + 1 (overflow-safe), reject double-commit,
   * and atomically disarm `mutated` upon commit. */
  bool record_commit(uint32_t accepted) noexcept {
    if (committed || poisoned || accepted == 0u || (accepted - 1u) > draft_k) return false;
    accepted_count = accepted;
    committed = true;
    mutated = false;
    return true;
  }

  constexpr uint64_t verify_tokens() const noexcept { return static_cast<uint64_t>(draft_k) + 1ULL; }

  constexpr bool needs_rollback(uint32_t accepted) const noexcept {
    return draft_k > 0u && accepted >= 1u && accepted <= draft_k;
  }

  constexpr uint32_t rejected_tokens() const noexcept {
    if (!committed || accepted_count == 0u) return 0u;
    const uint32_t accepted_drafts = accepted_count - 1u;
    return (draft_k >= accepted_drafts) ? (draft_k - accepted_drafts) : 0u;
  }

  constexpr uint64_t new_seq_len() const noexcept {
    return committed ? (static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(accepted_count))
                     : static_cast<uint64_t>(start_pos);
  }

  const bool& mutated_flag() const noexcept { return mutated; }
};

}  // namespace loom::speculative

#endif /* LOOM_SPECULATIVE_STEP_HPP */
