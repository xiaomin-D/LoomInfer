#ifndef LOOM_EXECUTION_WORKSPACE_HPP
#define LOOM_EXECUTION_WORKSPACE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace loom::execution {

/* ============================================================================
 * CPU/GPU-Agnostic Workspace & Scratch Capacity Tracker (Pure C++20)
 *
 * Zero OS/CUDA/Metal dependencies: usable for GPU slab layout planning,
 * host staging buffers, and deterministic unit testing on all platforms.
 * ============================================================================ */

constexpr uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
  if (alignment <= 1ULL) return value;
  const bool is_pow2 = (alignment & (alignment - 1ULL)) == 0ULL;
  if (is_pow2) {
    return (value + (alignment - 1ULL)) & ~(alignment - 1ULL);
  }
  const uint64_t rem = value % alignment;
  return (rem == 0ULL) ? value : (value + (alignment - rem));
}

constexpr bool try_align_up(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
  if (alignment == 0ULL) return false;
  if (alignment == 1ULL) {
    out = value;
    return true;
  }
  const bool is_pow2 = (alignment & (alignment - 1ULL)) == 0ULL;
  if (is_pow2) {
    const uint64_t add = alignment - 1ULL;
    if (value > std::numeric_limits<uint64_t>::max() - add) return false;
    out = (value + add) & ~add;
    return true;
  }
  const uint64_t rem = value % alignment;
  if (rem == 0ULL) {
    out = value;
    return true;
  }
  const uint64_t pad = alignment - rem;
  if (value > std::numeric_limits<uint64_t>::max() - pad) return false;
  out = value + pad;
  return true;
}

struct ScratchSlice {
  uint64_t offset = 0;
  uint64_t bytes = 0;

  constexpr bool valid() const noexcept { return bytes > 0ULL; }
  constexpr uint64_t end() const noexcept { return offset + bytes; }
};

/*
 * Explicit byte-capacity, alignment, and peak/used accounting tracker.
 *
 * Operates purely on byte offsets (no backing memory allocation), so callers can
 * run a deterministic dry-run sizing pass (unbounded capacity) OR sub-allocate
 * inside any fixed-capacity GPU/host slab with atomic overflow/OOM checking.
 */
class WorkspaceLedger {
 public:
  explicit constexpr WorkspaceLedger(
      uint64_t capacity_bytes = std::numeric_limits<uint64_t>::max()) noexcept
      : capacity_bytes_(capacity_bytes) {}

  /* Reserve `bytes` aligned to `alignment`. On overflow or capacity exceeded,
   * returns false and leaves ledger state completely unchanged. */
  bool reserve(uint64_t bytes, uint64_t alignment = 256ULL, uint64_t* out_offset = nullptr) noexcept {
    uint64_t aligned_off = 0ULL;
    if (!try_align_up(used_bytes_, alignment, aligned_off)) return false;
    if (bytes > std::numeric_limits<uint64_t>::max() - aligned_off) return false;
    const uint64_t next_used = aligned_off + bytes;
    if (next_used > capacity_bytes_) return false;
    used_bytes_ = next_used;
    if (used_bytes_ > peak_bytes_) peak_bytes_ = used_bytes_;
    if (bytes > 0ULL) ++alloc_count_;
    if (out_offset) *out_offset = aligned_off;
    return true;
  }

  ScratchSlice allocate(uint64_t bytes, uint64_t alignment = 256ULL) noexcept {
    uint64_t off = 0ULL;
    if (bytes == 0ULL || !reserve(bytes, alignment, &off)) return {};
    return ScratchSlice{off, bytes};
  }

  uint64_t mark() const noexcept { return used_bytes_; }

  void rewind(uint64_t mark_bytes) noexcept {
    if (mark_bytes < used_bytes_) {
      used_bytes_ = mark_bytes;
    }
  }

  /* Deterministic frame reset: rewinds active usage to 0 while preserving peak watermark. */
  void reset() noexcept { used_bytes_ = 0ULL; }

  /* Full deterministic reset including capacity, peak watermark, and allocation counter. */
  void reset_all(uint64_t new_capacity_bytes = std::numeric_limits<uint64_t>::max()) noexcept {
    capacity_bytes_ = new_capacity_bytes;
    used_bytes_ = 0ULL;
    peak_bytes_ = 0ULL;
    alloc_count_ = 0ULL;
  }

  constexpr uint64_t capacity_bytes() const noexcept { return capacity_bytes_; }
  constexpr uint64_t used_bytes() const noexcept { return used_bytes_; }
  constexpr uint64_t remaining_bytes() const noexcept {
    return (capacity_bytes_ >= used_bytes_) ? (capacity_bytes_ - used_bytes_) : 0ULL;
  }
  constexpr uint64_t peak_bytes() const noexcept { return peak_bytes_; }
  constexpr uint64_t alloc_count() const noexcept { return alloc_count_; }

  class ScopedMark {
   public:
    explicit ScopedMark(WorkspaceLedger& ledger) noexcept
        : ledger_(ledger), mark_(ledger.mark()) {}
    ~ScopedMark() noexcept { ledger_.rewind(mark_); }
    ScopedMark(const ScopedMark&) = delete;
    ScopedMark& operator=(const ScopedMark&) = delete;

    uint64_t saved_mark() const noexcept { return mark_; }

   private:
    WorkspaceLedger& ledger_;
    uint64_t mark_;
  };

 private:
  uint64_t capacity_bytes_ = std::numeric_limits<uint64_t>::max();
  uint64_t used_bytes_ = 0ULL;
  uint64_t peak_bytes_ = 0ULL;
  uint64_t alloc_count_ = 0ULL;
};

}  // namespace loom::execution

#endif /* LOOM_EXECUTION_WORKSPACE_HPP */
