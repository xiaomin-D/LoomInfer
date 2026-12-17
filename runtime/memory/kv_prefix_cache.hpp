#ifndef LOOM_MEMORY_KV_PREFIX_CACHE_HPP
#define LOOM_MEMORY_KV_PREFIX_CACHE_HPP

#include "loom.h"

#include <cstdint>
#include <limits>
#include <new>

namespace loom::memory {

/* ============================================================================
 * Prefix-Cache Publish / Suppress Lifecycle Primitives (Pure C++20)
 *
 * Enforces three model-agnostic invariants across Hy4, Qwen4, and DSV4.1:
 *   1. Corrupt-sequence skip: poisoned sequences (`seq.corrupt == true`) are
 *      NEVER snapshotted or published into any prefix cache.
 *   2. RAII suppression: intermediate prefill chunks can temporarily suppress
 *      prefix publication with guaranteed restore on every return/exception path.
 *   3. Best-effort exception firewall: host OOM / prefix-cache bookkeeping
 *      exceptions during post-commit publication NEVER unwind or turn an
 *      already-committed prefill/decode step into a retryable failure.
 * ============================================================================ */

class ScopedSuppressFlag {
 public:
  explicit ScopedSuppressFlag(bool& flag, bool new_value = true) noexcept
      : flag_(flag), prev_(flag) {
    flag_ = new_value;
  }

  ~ScopedSuppressFlag() noexcept { flag_ = prev_; }

  ScopedSuppressFlag(const ScopedSuppressFlag&) = delete;
  ScopedSuppressFlag& operator=(const ScopedSuppressFlag&) = delete;

  void set(bool value) noexcept { flag_ = value; }
  bool previous() const noexcept { return prev_; }

 private:
  bool& flag_;
  bool prev_;
};

enum class PrefixPublishOutcome : uint8_t {
  kPublished = 0,
  kSkippedCorrupt = 1,
  kSkippedSuppressed = 2,
  kSuppressedException = 3,
};

/*
 * Void post-commit best-effort prefix publish wrapper (used by Hy4 & DSV4.1).
 * Never throws; skips immediately when `seq_corrupt` or `suppressed` is true.
 */
template <typename PublishFn>
inline PrefixPublishOutcome publish_prefix_best_effort(bool seq_corrupt,
                                                       bool suppressed,
                                                       PublishFn&& publish_fn) noexcept {
  if (seq_corrupt) return PrefixPublishOutcome::kSkippedCorrupt;
  if (suppressed) return PrefixPublishOutcome::kSkippedSuppressed;
  try {
    publish_fn();
    return PrefixPublishOutcome::kPublished;
  } catch (...) {
    return PrefixPublishOutcome::kSuppressedException;
  }
}

/*
 * Status-returning prefix snapshot wrapper (used by Qwen4 save_prefix_snapshot):
 *   - Corrupt sequences immediately return LOOM_ERR_SEQ_CORRUPT (never snapshot).
 *   - Suppressed calls immediately return LOOM_OK (no-op).
 *   - Device/stream errors returned explicitly by `publish_fn()` propagate cleanly.
 *   - Any host C++ exception (bad_alloc, length_error, bookkeeping errors) is swallowed
 *     and returns LOOM_OK (strictly best-effort; never terminates or poisons a step).
 */
template <typename PublishFn>
inline LoomStatus publish_prefix_status_best_effort(bool seq_corrupt,
                                                    bool suppressed,
                                                    PublishFn&& publish_fn) noexcept {
  if (seq_corrupt) return LOOM_ERR_SEQ_CORRUPT;
  if (suppressed) return LOOM_OK;
  try {
    return publish_fn();
  } catch (...) {
    return LOOM_OK;
  }
}

/*
 * Pure C++20 byte-budget & telemetry ledger for model-specific prefix caches.
 * Provides underflow-safe release accounting, overflow-safe fit checks, and
 * monotonic LRU access ticks without forcing a single cache data layout.
 */
class PrefixBudgetLedger {
 public:
  explicit constexpr PrefixBudgetLedger(uint64_t budget_bytes = 0ULL) noexcept
      : budget_bytes_(budget_bytes) {}

  void set_budget(uint64_t budget_bytes) noexcept { budget_bytes_ = budget_bytes; }
  constexpr uint64_t budget_bytes() const noexcept { return budget_bytes_; }
  constexpr uint64_t used_bytes() const noexcept { return used_bytes_; }
  constexpr uint64_t hits() const noexcept { return hits_; }
  constexpr uint64_t misses() const noexcept { return misses_; }
  constexpr uint64_t tokens_saved() const noexcept { return tokens_saved_; }

  constexpr bool enabled() const noexcept { return budget_bytes_ > 0ULL; }

  constexpr bool fits_total(uint64_t entry_bytes) const noexcept {
    return budget_bytes_ > 0ULL && entry_bytes <= budget_bytes_;
  }

  constexpr bool fits_without_eviction(uint64_t extra_bytes) const noexcept {
    return budget_bytes_ > 0ULL && extra_bytes <= budget_bytes_ &&
           used_bytes_ <= budget_bytes_ - extra_bytes;
  }

  void charge(uint64_t bytes) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    used_bytes_ = (bytes > kMax - used_bytes_) ? kMax : (used_bytes_ + bytes);
  }

  void release(uint64_t bytes) noexcept {
    used_bytes_ = (used_bytes_ >= bytes) ? (used_bytes_ - bytes) : 0ULL;
  }

  void clear_usage() noexcept { used_bytes_ = 0ULL; }

  uint64_t next_tick() noexcept { return ++tick_; }

  void record_hit(uint64_t saved_tokens) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (hits_ < kMax) ++hits_;
    tokens_saved_ = (saved_tokens > kMax - tokens_saved_) ? kMax : (tokens_saved_ + saved_tokens);
  }

  void record_miss() noexcept {
    if (misses_ < std::numeric_limits<uint64_t>::max()) ++misses_;
  }

 private:
  uint64_t budget_bytes_ = 0ULL;
  uint64_t used_bytes_ = 0ULL;
  uint64_t tick_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t tokens_saved_ = 0ULL;
};

}  // namespace loom::memory

#endif /* LOOM_MEMORY_KV_PREFIX_CACHE_HPP */
