#ifndef LOOM_SHUTTLE_KV_POOL_HPP
#define LOOM_SHUTTLE_KV_POOL_HPP

#include "loom_device_ops.h"
#include "runtime/gpu_types.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace loom::memory {

/*
 * Loom V2 Global Fixed-Address Pools (Pure C++20, Zero CUDA Headers):
 *   1. RecurrentStatePool — Fixed-address GDN/Mamba/PLE recurrent state slots with
 *      Slot 0 permanently reserved as Padding Sink and O(1) Ping-Pong speculative commit.
 *   2. ShuttleKvPool — Fixed-address L1 Paged KV Pool (PAGE_SIZE=16 aligned to
 *      LOOM_PREFIX_BLOCK_TOKENS=16 & QSA compress_ratio=4), Page 0 permanently reserved
 *      as Padding Sink, persistent GPU ReqToPageTable, and L1 Zero-Copy Ref-Counted
 *      Radix Prefix Sharing with Copy-On-Write safety.
 */

class RecurrentStatePool {
 public:
  static constexpr int32_t kSinkSlot = 0;

  RecurrentStatePool() = default;
  ~RecurrentStatePool() { reset(); }

  RecurrentStatePool(const RecurrentStatePool&) = delete;
  RecurrentStatePool& operator=(const RecurrentStatePool&) = delete;

  bool init(void* stream,
            uint32_t num_linear_layers,
            size_t delta_slot_bytes,
            size_t conv_slot_bytes,
            size_t ple_conv_slot_bytes,
            int32_t num_slots,
            uint64_t* vram_counter);

  void reset();

  void swap(RecurrentStatePool& other) noexcept {
    std::swap(ready_, other.ready_);
    std::swap(num_linear_layers_, other.num_linear_layers_);
    std::swap(num_slots_, other.num_slots_);
    std::swap(delta_slot_bytes_, other.delta_slot_bytes_);
    std::swap(conv_slot_bytes_, other.conv_slot_bytes_);
    std::swap(ple_conv_slot_bytes_, other.ple_conv_slot_bytes_);
    delta_pools_.swap(other.delta_pools_);
    conv_pools_.swap(other.conv_pools_);
    std::swap(ple_conv_pool_, other.ple_conv_pool_);
    free_slots_.swap(other.free_slots_);
    slot_in_use_.swap(other.slot_in_use_);
  }

  bool ready() const { return ready_; }
  int32_t num_slots() const { return num_slots_; }
  int32_t free_slot_count() const { return static_cast<int32_t>(free_slots_.size()); }

  /* Allocate a recurrent state slot >= 1 (optionally zeroing GPU memory). Returns -1 if exhausted. */
  int32_t alloc_slot(void* stream, bool zero_init = true);
  void free_slot(int32_t slot);
  bool zero_slot(void* stream, int32_t slot);

  /* Global pool base pointers (fixed for lifetime of model -> zero CUDA Graph recapture!). */
  void* delta_pool_ptr(uint32_t linear_idx) const { return delta_pools_[linear_idx].ptr; }
  void* conv_pool_ptr(uint32_t linear_idx) const { return conv_pools_[linear_idx].ptr; }
  void* ple_conv_pool_ptr() const { return ple_conv_pool_.ptr; }

  /* Direct per-slot device pointers (for snapshot D2H/H2D & single-seq eager fallback). */
  void* delta_slot_ptr(uint32_t linear_idx, int32_t slot) const {
    return static_cast<uint8_t*>(delta_pools_[linear_idx].ptr) +
           static_cast<size_t>(slot) * delta_slot_bytes_;
  }
  void* conv_slot_ptr(uint32_t linear_idx, int32_t slot) const {
    return static_cast<uint8_t*>(conv_pools_[linear_idx].ptr) +
           static_cast<size_t>(slot) * conv_slot_bytes_;
  }
  void* ple_conv_slot_ptr(int32_t slot) const {
    if (!ple_conv_pool_.ptr) return nullptr;
    return static_cast<uint8_t*>(ple_conv_pool_.ptr) +
           static_cast<size_t>(slot) * ple_conv_slot_bytes_;
  }

  size_t delta_slot_bytes() const { return delta_slot_bytes_; }
  size_t conv_slot_bytes() const { return conv_slot_bytes_; }
  size_t ple_conv_slot_bytes() const { return ple_conv_slot_bytes_; }

 private:
  bool ready_ = false;
  uint32_t num_linear_layers_ = 0;
  int32_t num_slots_ = 0;
  size_t delta_slot_bytes_ = 0;
  size_t conv_slot_bytes_ = 0;
  size_t ple_conv_slot_bytes_ = 0;
  std::vector<runtime::DevBuf> delta_pools_;
  std::vector<runtime::DevBuf> conv_pools_;
  runtime::DevBuf ple_conv_pool_;
  std::vector<int32_t> free_slots_;
  std::vector<uint8_t> slot_in_use_;
};

struct ShuttleKvPoolConfig {
  uint32_t num_layers = 0;
  uint32_t num_kv_heads = 2;
  uint32_t head_dim = 256;
  uint32_t idx_head_dim = 128;
  uint32_t idx_compress_ratio = 4;
  int32_t page_size = 16;
  int32_t num_pages = 0;           /* L1 VRAM pages (includes Page 0 Sink; must be >= 2) */
  int32_t l2_num_pages = 0;        /* Optional L2 Host-Mapped UVA pages (0 = L1-only, e.g. UMA) */
  int32_t max_reqs = 33;           /* Includes Req Slot 0 Sink */
  int32_t max_pages_per_seq = 0;   /* Columns in persistent d_req_page_table */
  bool fp8_kv = true;
  bool idx_raw_host_mapped = false; /* Keep idx_k_raw in L2 mapped RAM when L1 budget tight */
};

struct ShuttleKvPoolStats {
  int32_t total_pages = 0;         /* Usable L1 + L2 pages (excludes Page 0 Sink) */
  int32_t total_l1_pages = 0;      /* Usable L1 VRAM pages */
  int32_t total_l2_pages = 0;      /* Usable L2 Host-Mapped pages */
  int32_t active_pages = 0;        /* Active L1 + L2 pages with ref_count > 0 */
  int32_t active_l1_pages = 0;
  int32_t active_l2_pages = 0;
  int32_t cached_l1_pages = 0;     /* Pages with ref_count == 0 sitting warm in L1 Radix LRU */
  int32_t cached_l2_pages = 0;     /* Pages with ref_count == 0 sitting warm in L2 Radix LRU */
  int32_t free_pages = 0;          /* Immediately free L1 + L2 pages */
  int32_t free_l1_pages = 0;
  int32_t free_l2_pages = 0;
  uint64_t l1_radix_page_hits = 0;
  uint64_t l2_radix_page_hits = 0;
  uint64_t l1_to_l2_demotions = 0;
  uint64_t l1_radix_evictions = 0;
  uint64_t l2_radix_evictions = 0;
};

class ShuttleKvPool {
 public:
  static constexpr int32_t kSinkPage = 0;
  static constexpr int32_t kSinkReqSlot = 0;

  ShuttleKvPool() = default;
  ~ShuttleKvPool() { reset(); }

  ShuttleKvPool(const ShuttleKvPool&) = delete;
  ShuttleKvPool& operator=(const ShuttleKvPool&) = delete;

  bool init(void* stream,
            const ShuttleKvPoolConfig& cfg,
            uint64_t* vram_counter,
            uint64_t* host_pinned_counter);

  void reset();

  bool ready() const { return ready_; }
  const ShuttleKvPoolConfig& config() const { return cfg_; }
  int32_t page_size() const { return cfg_.page_size; }
  int32_t max_pages_per_seq() const { return cfg_.max_pages_per_seq; }
  int32_t num_pages() const { return cfg_.num_pages; }
  int32_t l2_num_pages() const { return cfg_.l2_num_pages; }
  int32_t total_pool_pages() const { return cfg_.num_pages + cfg_.l2_num_pages; }
  bool has_l2() const { return cfg_.l2_num_pages > 0; }

  /* Request slot lifecycle (Slot 0 permanently reserved as Padding Sink row). */
  int32_t alloc_req_slot();
  void free_req_slot(void* stream, int32_t req_slot, bool retain_radix_pages = true);

  /* Ensure req_slot has at least needed_pages mapped in both host mirror & GPU d_req_page_table. */
  bool ensure_pages(void* stream, int32_t req_slot, int32_t needed_pages);

  /* Truncate/rollback extra pages beyond keep_pages (e.g. on sequence reset) and sync trimmed GPU tail. */
  void release_pages_from(void* stream, int32_t req_slot, int32_t keep_pages, bool retain_radix_pages);

  /* L1 Zero-Copy Radix Prefix Matching: pins matching full 16-token pages in L1 (ref_count++)
   * and writes their page IDs into d_req_page_table[req_slot, 0..matched-1] (0 KV bytes copied!).
   * Returns number of matched contiguous prefix pages (tokens = returned * page_size). */
  int32_t match_prefix_l1(void* stream,
                          int32_t req_slot,
                          const uint64_t* block_hashes,
                          int32_t num_blocks);

  /* Register committed immutable full 16-token pages [0..num_blocks-1] of req_slot into L1 Radix table. */
  void register_committed_pages(int32_t req_slot,
                                const uint64_t* block_hashes,
                                int32_t num_blocks);

  /* Physical page ID lookup for host plan() slot_mapping = (phys_page * page_size) + (pos % page_size). */
  int32_t logical_to_phys_page(int32_t req_slot, int32_t logical_page) const;
  int32_t seq_num_pages(int32_t req_slot) const;
  int32_t available_pages() const;

  /* Global fixed-address GPU pool pointers (constant for lifetime of model!). */
  void* k_pool_ptr(uint32_t layer) const { return layers_[layer].k_pool.ptr; }
  void* v_pool_ptr(uint32_t layer) const { return layers_[layer].v_pool.ptr; }
  void* k_sf_pool_ptr(uint32_t layer) const { return layers_[layer].k_sf_pool.ptr; }
  void* v_sf_pool_ptr(uint32_t layer) const { return layers_[layer].v_sf_pool.ptr; }
  void* k_pool_l2_ptr(uint32_t layer) const { return layers_[layer].k_pool_l2.ptr; }
  void* v_pool_l2_ptr(uint32_t layer) const { return layers_[layer].v_pool_l2.ptr; }
  void* k_sf_pool_l2_ptr(uint32_t layer) const { return layers_[layer].k_sf_pool_l2.ptr; }
  void* v_sf_pool_l2_ptr(uint32_t layer) const { return layers_[layer].v_sf_pool_l2.ptr; }
  void* idx_k_grp_pool_ptr(uint32_t layer) const { return layers_[layer].idx_k_grp_pool.ptr; }
  void* idx_k_raw_pool_ptr(uint32_t layer) const { return layers_[layer].idx_k_raw_pool.ptr; }
  LoomKvShuttleView shuttle_view(uint32_t layer) const {
    const auto& lp = layers_[layer];
    LoomKvShuttleView v{};
    v.k_l1 = lp.k_pool.ptr;
    v.k_sf_l1 = lp.k_sf_pool.ptr;
    v.v_l1 = lp.v_pool.ptr;
    v.v_sf_l1 = lp.v_sf_pool.ptr;
    v.k_l2 = lp.k_pool_l2.ptr;
    v.k_sf_l2 = lp.k_sf_pool_l2.ptr;
    v.v_l2 = lp.v_pool_l2.ptr;
    v.v_sf_l2 = lp.v_sf_pool_l2.ptr;
    v.l1_num_pages = cfg_.num_pages;
    v.page_size = cfg_.page_size;
    return v;
  }
  const int32_t* d_req_page_table() const {
    return static_cast<const int32_t*>(d_req_page_table_.ptr);
  }

  ShuttleKvPoolStats stats() const;

  static size_t bytes_per_page_vram(const ShuttleKvPoolConfig& cfg);
  static size_t bytes_per_l2_page_host(const ShuttleKvPoolConfig& cfg);
  static size_t bytes_per_l2_page_vram_overhead(const ShuttleKvPoolConfig& cfg);
  static size_t l1_idx_raw_host_bytes(const ShuttleKvPoolConfig& cfg);
  /* Clamps requested L2 host-mapped page count against total host RAM, explicit --ram-budget
   * (l2_ram_budget_bytes), already-pinned host bytes, L1 idx_k_raw host overhead, and VRAM slack
   * required to preserve at least min_l1_vram_bytes of hot L1 pages. */
  static int32_t clamp_l2_pages_for_budget(const ShuttleKvPoolConfig& base_cfg,
                                           int32_t requested_l2_pages,
                                           uint64_t total_host_ram_bytes,
                                           uint64_t l2_ram_budget_bytes,
                                           uint64_t host_pinned_used_bytes,
                                           uint64_t rem_vram_for_kv_bytes,
                                           uint64_t min_l1_vram_bytes);

 private:
  struct LayerPools {
    runtime::DevBuf k_pool;
    runtime::DevBuf v_pool;
    runtime::DevBuf k_sf_pool;
    runtime::DevBuf v_sf_pool;
    runtime::DevBuf k_pool_l2;
    runtime::DevBuf v_pool_l2;
    runtime::DevBuf k_sf_pool_l2;
    runtime::DevBuf v_sf_pool_l2;
    runtime::DevBuf idx_k_grp_pool;
    runtime::DevBuf idx_k_raw_pool;
  };

  struct PageMeta {
    int32_t ref_count = 0;
    bool has_hash = false;
    uint64_t block_hash = 0;
    bool in_lru = false;
    std::list<int32_t>::iterator lru_it;
  };

  bool is_l2_page(int32_t phys_page) const { return phys_page >= cfg_.num_pages; }
  int32_t alloc_one_l2_page_raw();
  int32_t alloc_one_page(void* stream, bool allow_demote_to_l2);
  void release_one_page(int32_t phys_page, bool retain_if_hashed);
  bool sync_req_pages_h2d(void* stream, int32_t req_slot, int32_t start_page, int32_t count);

  bool ready_ = false;
  ShuttleKvPoolConfig cfg_{};
  std::vector<LayerPools> layers_;

  runtime::DevBuf d_req_page_table_;
  std::vector<int32_t> h_req_page_table_;
  std::vector<int32_t> req_num_pages_;
  std::vector<int32_t> free_req_slots_;
  std::vector<uint8_t> req_in_use_;

  std::vector<PageMeta> pages_;
  std::vector<int32_t> free_pages_;       /* Free L1 VRAM pages (1 .. num_pages - 1) */
  std::vector<int32_t> free_l2_pages_;    /* Free L2 Host-Mapped pages (num_pages .. total - 1) */
  std::list<int32_t> lru_cached_pages_;   /* L1 Radix LRU: Front = MRU, Back = LRU victim */
  std::list<int32_t> lru_l2_pages_;       /* L2 Radix LRU: Front = MRU, Back = LRU victim */
  std::unordered_map<uint64_t, int32_t> radix_map_;

  int32_t active_pages_ = 0;
  int32_t active_l2_pages_ = 0;
  uint64_t l1_radix_page_hits_ = 0;
  uint64_t l2_radix_page_hits_ = 0;
  uint64_t l1_to_l2_demotions_ = 0;
  uint64_t l1_radix_evictions_ = 0;
  uint64_t l2_radix_evictions_ = 0;
};

}  // namespace loom::memory

#endif  // LOOM_SHUTTLE_KV_POOL_HPP
