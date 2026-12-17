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

/*
 * CPU/GPU-agnostic RAII ScratchArena pairing a contiguous byte region with WorkspaceLedger.
 *
 * Ownership modes:
 *   1. Borrowed (`from_borrowed`): non-owning view over caller-managed GPU/host slab.
 *   2. Custom-owned (`from_owned`): invokes caller-supplied `deleter(base, ctx)` on dtor/reset.
 *   3. Host-owned (`create_host`): allocates an aligned host backing vector (portable, zero OS calls).
 */
class ScratchArena {
 public:
  using DeleterFn = void (*)(void* ptr, void* ctx) noexcept;

  ScratchArena() = default;
  ~ScratchArena() { release(); }

  ScratchArena(const ScratchArena&) = delete;
  ScratchArena& operator=(const ScratchArena&) = delete;

  ScratchArena(ScratchArena&& other) noexcept
      : base_(other.base_),
        raw_owned_(other.raw_owned_),
        deleter_(other.deleter_),
        deleter_ctx_(other.deleter_ctx_),
        host_backing_(std::move(other.host_backing_)),
        ledger_(other.ledger_) {
    other.base_ = nullptr;
    other.raw_owned_ = nullptr;
    other.deleter_ = nullptr;
    other.deleter_ctx_ = nullptr;
    other.ledger_.reset_all(0ULL);
  }

  ScratchArena& operator=(ScratchArena&& other) noexcept {
    if (this != &other) {
      release();
      base_ = other.base_;
      raw_owned_ = other.raw_owned_;
      deleter_ = other.deleter_;
      deleter_ctx_ = other.deleter_ctx_;
      host_backing_ = std::move(other.host_backing_);
      ledger_ = other.ledger_;
      other.base_ = nullptr;
      other.raw_owned_ = nullptr;
      other.deleter_ = nullptr;
      other.deleter_ctx_ = nullptr;
      other.ledger_.reset_all(0ULL);
    }
    return *this;
  }

  static ScratchArena from_borrowed(void* base, uint64_t capacity_bytes) noexcept {
    ScratchArena a;
    if (base && capacity_bytes > 0ULL) {
      a.base_ = static_cast<uint8_t*>(base);
      a.ledger_.reset_all(capacity_bytes);
    } else {
      a.ledger_.reset_all(0ULL);
    }
    return a;
  }

  static ScratchArena from_owned(void* base,
                                 uint64_t capacity_bytes,
                                 DeleterFn deleter,
                                 void* deleter_ctx = nullptr) noexcept {
    ScratchArena a;
    if (base && capacity_bytes > 0ULL) {
      a.base_ = static_cast<uint8_t*>(base);
      a.raw_owned_ = base;
      a.deleter_ = deleter;
      a.deleter_ctx_ = deleter_ctx;
      a.ledger_.reset_all(capacity_bytes);
    } else {
      if (base && deleter) deleter(base, deleter_ctx);
      a.ledger_.reset_all(0ULL);
    }
    return a;
  }

  static ScratchArena create_host(uint64_t capacity_bytes, uint64_t base_alignment = 256ULL) {
    ScratchArena a;
    a.ledger_.reset_all(0ULL);
    if (capacity_bytes == 0ULL || base_alignment == 0ULL) return a;
    const uint64_t pad_max = base_alignment - 1ULL;
    if (capacity_bytes > std::numeric_limits<size_t>::max() - pad_max) return a;
    a.host_backing_.resize(static_cast<size_t>(capacity_bytes + pad_max));
    const uintptr_t raw = reinterpret_cast<uintptr_t>(a.host_backing_.data());
    uint64_t aligned_addr = 0ULL;
    if (!try_align_up(static_cast<uint64_t>(raw), base_alignment, aligned_addr)) {
      std::vector<uint8_t>().swap(a.host_backing_);
      return a;
    }
    a.base_ = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(aligned_addr));
    a.ledger_.reset_all(capacity_bytes);
    return a;
  }

  void* allocate_bytes(uint64_t bytes, uint64_t alignment = 256ULL) noexcept {
    if (!base_ || bytes == 0ULL || alignment == 0ULL) return nullptr;
    const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_));
    const uint64_t cur_used = ledger_.used_bytes();
    if (cur_used > std::numeric_limits<uint64_t>::max() - base_addr) return nullptr;
    const uint64_t cur_addr = base_addr + cur_used;
    uint64_t aligned_addr = 0ULL;
    if (!try_align_up(cur_addr, alignment, aligned_addr)) return nullptr;
    const uint64_t pad = aligned_addr - cur_addr;
    if (bytes > std::numeric_limits<uint64_t>::max() - pad) return nullptr;
    uint64_t raw_off = 0ULL;
    if (!ledger_.reserve(pad + bytes, 1ULL, &raw_off)) return nullptr;
    return base_ + raw_off + pad;
  }

  template <typename T>
  T* allocate(size_t count, uint64_t alignment = alignof(T)) noexcept {
    if (!base_ || count == 0u || alignment == 0ULL) return nullptr;
    if (count > std::numeric_limits<uint64_t>::max() / sizeof(T)) return nullptr;
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);
    constexpr uint64_t kTypeAlign = static_cast<uint64_t>(alignof(T));
    const uint64_t g = std::gcd(alignment, kTypeAlign);
    const uint64_t q = alignment / g;
    if (q > std::numeric_limits<uint64_t>::max() / kTypeAlign) return nullptr;
    const uint64_t eff_align = q * kTypeAlign;
    return static_cast<T*>(allocate_bytes(bytes, eff_align));
  }

  uint64_t mark() const noexcept { return ledger_.mark(); }
  void rewind(uint64_t mark_bytes) noexcept { ledger_.rewind(mark_bytes); }
  void reset() noexcept { ledger_.reset(); }

  void release() noexcept {
    if (raw_owned_ && deleter_) {
      deleter_(raw_owned_, deleter_ctx_);
    }
    raw_owned_ = nullptr;
    deleter_ = nullptr;
    deleter_ctx_ = nullptr;
    base_ = nullptr;
    std::vector<uint8_t>().swap(host_backing_);
    ledger_.reset_all(0ULL);
  }

  bool valid() const noexcept { return base_ != nullptr && ledger_.capacity_bytes() > 0ULL; }
  uint8_t* base() noexcept { return base_; }
  const uint8_t* base() const noexcept { return base_; }
  uint64_t capacity_bytes() const noexcept { return ledger_.capacity_bytes(); }
  uint64_t used_bytes() const noexcept { return ledger_.used_bytes(); }
  uint64_t remaining_bytes() const noexcept { return ledger_.remaining_bytes(); }
  uint64_t peak_bytes() const noexcept { return ledger_.peak_bytes(); }
  uint64_t alloc_count() const noexcept { return ledger_.alloc_count(); }
  WorkspaceLedger& ledger() noexcept { return ledger_; }
  const WorkspaceLedger& ledger() const noexcept { return ledger_; }

  class ScopedMark {
   public:
    explicit ScopedMark(ScratchArena& arena) noexcept : guard_(arena.ledger()) {}
    explicit ScopedMark(WorkspaceLedger& ledger) noexcept : guard_(ledger) {}
    ScopedMark(const ScopedMark&) = delete;
    ScopedMark& operator=(const ScopedMark&) = delete;

    uint64_t saved_mark() const noexcept { return guard_.saved_mark(); }

   private:
    WorkspaceLedger::ScopedMark guard_;
  };

 private:
  uint8_t* base_ = nullptr;
  void* raw_owned_ = nullptr;
  DeleterFn deleter_ = nullptr;
  void* deleter_ctx_ = nullptr;
  std::vector<uint8_t> host_backing_;
  WorkspaceLedger ledger_{0ULL};
};

}  // namespace loom::execution

#endif /* LOOM_EXECUTION_WORKSPACE_HPP */
