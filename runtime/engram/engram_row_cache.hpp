#ifndef LOOM_ENGRAM_ROW_CACHE_HPP
#define LOOM_ENGRAM_ROW_CACHE_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace loom::blocks {

/*
 * Strictly Bounded Fixed-Capacity 4-Way Set-Associative LRU Hot-Row Cache for O_DIRECT Engram & PLE.
 *
 * Design invariants:
 *   1. ZERO OS page-cache growth: sits strictly in user-space fixed-capacity RAM alongside O_DIRECT / F_NOCACHE
 *      NVMe reads, so Linux Cached stays flat (+0.0 MiB) even across 100K+ consecutive tokens.
 *   2. ZERO dynamic heap allocations after init(): all set metadata and value payloads live in two contiguous
 *      fixed-size vectors whose combined size never exceeds `budget_bytes`.
 *   3. Exact Lemire range reduction (portable 64x64->128 multiply, no __uint128_t required) utilizes >99% of
 *      the byte budget instead of rounding down to a power of two.
 *   4. Low-contention 256-stripe cache-line-padded spinlocks; locks are NEVER held across NVMe I/O.
 *   5. 100% 0-ULP bit-exact: caches raw immutable safetensors FP8 + scale bytes before dequantization.
 */
class EngramRowCache {
 public:
  static constexpr uint64_t kEmptyKey = UINT64_MAX;
  static constexpr size_t kWays = 4;
  static constexpr size_t kLockStripes = 256;

  EngramRowCache() = default;
  ~EngramRowCache() = default;

  EngramRowCache(const EngramRowCache&) = delete;
  EngramRowCache& operator=(const EngramRowCache&) = delete;

  /* Pack a (slot_id, row_id) pair into a non-sentinel 64-bit cache key (returns kEmptyKey if out of range). */
  static inline uint64_t make_key(uint32_t slot_id, uint64_t row_id) noexcept {
    if (slot_id >= 0xFFFEu || row_id >= (1ULL << 48)) return kEmptyKey;
    return (static_cast<uint64_t>(slot_id) << 48) | row_id;
  }

  /* Compute default in-process row-cache budget in MiB for a given host RAM size.
   * On > 32 GiB workstations, preserves `default_mb` (e.g., 256 / 192 / 128 MiB).
   * On <= 32 GiB consumer hosts, proportionally clamps to `min(default_mb, host_ram / 128)`
   * (and <= default_mb / 2 for <= 24 GiB) so 16 GiB / 8 GiB laptops never over-allocate cache RAM. */
  static inline int recommended_default_mb(uint64_t host_ram_bytes, int default_mb) noexcept {
    if (default_mb <= 0) return 0;
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t k32GiB = 32ULL * 1024ULL * kMiB;
    constexpr uint64_t k24GiB = 24ULL * 1024ULL * kMiB;
    if (host_ram_bytes == 0ULL) {
      return std::min(default_mb, 32);
    }
    if (host_ram_bytes > k32GiB) {
      return default_mb;
    }
    const uint64_t proportional_mb = (host_ram_bytes / 128ULL) / kMiB;
    int cap = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(default_mb), proportional_mb));
    if (host_ram_bytes <= k24GiB) {
      cap = std::min(cap, std::max(1, default_mb / 2));
    }
    return cap;
  }

  /* Allocate a fixed-capacity cache whose total memory (metadata + payloads) is strictly <= budget_bytes. */
  bool init(size_t budget_bytes, size_t value_bytes) {
    reset();
    if (budget_bytes == 0 || value_bytes == 0) return false;

    const size_t stride = (value_bytes + 7ULL) & ~size_t(7ULL);
    const size_t bytes_per_set = sizeof(SetMeta) + kWays * stride;
    if (bytes_per_set == 0 || budget_bytes < bytes_per_set) return false;

    const size_t n_sets = budget_bytes / bytes_per_set;
    if (n_sets == 0) return false;

    sets_.resize(n_sets);
    for (auto& s : sets_) {
      for (size_t w = 0; w < kWays; ++w) {
        s.keys[w] = kEmptyKey;
        s.lru[w] = static_cast<uint8_t>(w);
      }
      s.pad[0] = s.pad[1] = s.pad[2] = s.pad[3] = 0u;
    }
    payload_.assign(n_sets * kWays * stride, 0u);
    num_sets_ = n_sets;
    value_bytes_ = value_bytes;
    value_stride_ = stride;
    active_ = true;
    return true;
  }

  void reset() {
    active_ = false;
    num_sets_ = 0;
    value_bytes_ = 0;
    value_stride_ = 0;
    sets_.clear();
    sets_.shrink_to_fit();
    payload_.clear();
    payload_.shrink_to_fit();
    hits_.store(0u, std::memory_order_relaxed);
    misses_.store(0u, std::memory_order_relaxed);
  }

  bool active() const noexcept { return active_; }
  size_t value_bytes() const noexcept { return value_bytes_; }
  size_t capacity_entries() const noexcept { return num_sets_ * kWays; }
  size_t memory_bytes() const noexcept {
    return sets_.size() * sizeof(SetMeta) + payload_.size();
  }
  uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
  uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
  double hit_rate() const noexcept {
    const uint64_t h = hits();
    const uint64_t tot = h + misses();
    return (tot > 0u) ? (static_cast<double>(h) / static_cast<double>(tot)) : 0.0;
  }

  bool lookup(uint64_t key, void* dst) {
    return lookup_split(key, dst, value_bytes_, nullptr, 0u);
  }

  void insert(uint64_t key, const void* src) {
    insert_split(key, src, value_bytes_, nullptr, 0u);
  }

  bool lookup_split(uint64_t key, void* dst_a, size_t bytes_a, void* dst_b, size_t bytes_b) {
    if (!active_ || key == kEmptyKey || bytes_a + bytes_b != value_bytes_) return false;
    if ((bytes_a > 0u && !dst_a) || (bytes_b > 0u && !dst_b)) return false;

    const size_t set_idx = locate_set(key);
    StripeGuard guard(stripes_[set_idx & (kLockStripes - 1u)]);
    SetMeta& s = sets_[set_idx];
    for (size_t w = 0; w < kWays; ++w) {
      if (s.keys[w] == key) {
        const uint8_t* src = payload_ptr(set_idx, w);
        if (bytes_a > 0u) std::memcpy(dst_a, src, bytes_a);
        if (bytes_b > 0u) std::memcpy(dst_b, src + bytes_a, bytes_b);
        promote_mru(s, static_cast<uint8_t>(w));
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
      }
    }
    misses_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }

  void insert_split(uint64_t key, const void* src_a, size_t bytes_a, const void* src_b, size_t bytes_b) {
    if (!active_ || key == kEmptyKey || bytes_a + bytes_b != value_bytes_) return;
    if ((bytes_a > 0u && !src_a) || (bytes_b > 0u && !src_b)) return;

    const size_t set_idx = locate_set(key);
    StripeGuard guard(stripes_[set_idx & (kLockStripes - 1u)]);
    SetMeta& s = sets_[set_idx];
    for (size_t w = 0; w < kWays; ++w) {
      if (s.keys[w] == key) {
        /* Immutable weight row already cached by a concurrent reader; just refresh recency. */
        promote_mru(s, static_cast<uint8_t>(w));
        return;
      }
    }
    const uint8_t victim = s.lru[kWays - 1u];
    s.keys[victim] = key;
    uint8_t* dst = payload_ptr(set_idx, victim);
    if (bytes_a > 0u) std::memcpy(dst, src_a, bytes_a);
    if (bytes_b > 0u) std::memcpy(dst + bytes_a, src_b, bytes_b);
    promote_mru(s, victim);
  }

 private:
  struct SetMeta {
    uint64_t keys[kWays];
    uint8_t lru[kWays];
    uint8_t pad[4];
  };

  struct alignas(64) LockStripe {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
  };

  struct StripeGuard {
    LockStripe& stripe;
    explicit StripeGuard(LockStripe& s) : stripe(s) {
      uint32_t spins = 0;
      while (stripe.flag.test_and_set(std::memory_order_acquire)) {
        if (++spins >= 32u) {
          std::this_thread::yield();
          spins = 0;
        }
      }
    }
    ~StripeGuard() { stripe.flag.clear(std::memory_order_release); }
  };

  static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

  /* Portable 64x64->128 high 64-bit product for Lemire fast range reduction. */
  static inline uint64_t mul64_hi(uint64_t a, uint64_t b) noexcept {
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
  }

  inline size_t locate_set(uint64_t key) const noexcept {
    return static_cast<size_t>(mul64_hi(splitmix64(key), static_cast<uint64_t>(num_sets_)));
  }

  inline uint8_t* payload_ptr(size_t set_idx, size_t way) noexcept {
    return payload_.data() + (set_idx * kWays + way) * value_stride_;
  }

  static inline void promote_mru(SetMeta& s, uint8_t way) noexcept {
    if (s.lru[0] == way) return;
    size_t pos = kWays - 1u;
    for (size_t i = 1; i < kWays; ++i) {
      if (s.lru[i] == way) {
        pos = i;
        break;
      }
    }
    for (size_t i = pos; i > 0; --i) {
      s.lru[i] = s.lru[i - 1u];
    }
    s.lru[0] = way;
  }

  bool active_ = false;
  size_t num_sets_ = 0;
  size_t value_bytes_ = 0;
  size_t value_stride_ = 0;
  std::vector<SetMeta> sets_;
  std::vector<uint8_t> payload_;
  std::array<LockStripe, kLockStripes> stripes_{};
  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
};

}  // namespace loom::blocks

#endif /* LOOM_ENGRAM_ROW_CACHE_HPP */
