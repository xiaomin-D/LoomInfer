#include "memory/shuttle_kv_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace loom::memory {

/* ============================================================================
 * RecurrentStatePool
 * ============================================================================ */

bool RecurrentStatePool::init(void* stream,
                              uint32_t num_linear_layers,
                              size_t delta_slot_bytes,
                              size_t conv_slot_bytes,
                              size_t ple_conv_slot_bytes,
                              int32_t num_slots,
                              uint64_t* vram_counter) {
  reset();
  if (num_slots < 2 || num_linear_layers == 0 || delta_slot_bytes == 0 || conv_slot_bytes == 0) {
    return false;
  }

  num_linear_layers_ = num_linear_layers;
  num_slots_ = num_slots;
  delta_slot_bytes_ = delta_slot_bytes;
  conv_slot_bytes_ = conv_slot_bytes;
  ple_conv_slot_bytes_ = ple_conv_slot_bytes;

  delta_pools_.resize(num_linear_layers_);
  conv_pools_.resize(num_linear_layers_);

  const size_t total_delta = static_cast<size_t>(num_slots_) * delta_slot_bytes_;
  const size_t total_conv = static_cast<size_t>(num_slots_) * conv_slot_bytes_;
  for (uint32_t l = 0; l < num_linear_layers_; ++l) {
    if (!delta_pools_[l].alloc(total_delta, vram_counter) ||
        !conv_pools_[l].alloc(total_conv, vram_counter)) {
      reset();
      return false;
    }
    /* Zero Slot 0 Padding Sink once at init! */
    if (stream &&
        (loom_cuda_memset(stream, delta_pools_[l].ptr, 0, delta_slot_bytes_) != 0 ||
         loom_cuda_memset(stream, conv_pools_[l].ptr, 0, conv_slot_bytes_) != 0)) {
      reset();
      return false;
    }
  }
  if (ple_conv_slot_bytes_ > 0) {
    const size_t total_ple = static_cast<size_t>(num_slots_) * ple_conv_slot_bytes_;
    if (!ple_conv_pool_.alloc(total_ple, vram_counter)) {
      reset();
      return false;
    }
    if (stream && loom_cuda_memset(stream, ple_conv_pool_.ptr, 0, ple_conv_slot_bytes_) != 0) {
      reset();
      return false;
    }
  }
  if (stream && loom_cuda_stream_sync(stream) != 0) {
    reset();
    return false;
  }

  free_slots_.clear();
  free_slots_.reserve(static_cast<size_t>(num_slots_ - 1));
  slot_in_use_.assign(static_cast<size_t>(num_slots_), 0u);
  slot_in_use_[kSinkSlot] = 1u;
  for (int32_t s = num_slots_ - 1; s >= 1; --s) {
    free_slots_.push_back(s);
  }
  ready_ = true;
  return true;
}

void RecurrentStatePool::reset() {
  delta_pools_.clear();
  conv_pools_.clear();
  ple_conv_pool_.reset();
  free_slots_.clear();
  slot_in_use_.clear();
  num_linear_layers_ = 0;
  num_slots_ = 0;
  delta_slot_bytes_ = 0;
  conv_slot_bytes_ = 0;
  ple_conv_slot_bytes_ = 0;
  ready_ = false;
}

bool RecurrentStatePool::zero_slot(void* stream, int32_t slot) {
  if (!ready_ || slot <= 0 || slot >= num_slots_) return false;
  for (uint32_t l = 0; l < num_linear_layers_; ++l) {
    if (loom_cuda_memset(stream, delta_slot_ptr(l, slot), 0, delta_slot_bytes_) != 0 ||
        loom_cuda_memset(stream, conv_slot_ptr(l, slot), 0, conv_slot_bytes_) != 0) {
      return false;
    }
  }
  if (ple_conv_pool_.ptr && ple_conv_slot_bytes_ > 0) {
    if (loom_cuda_memset(stream, ple_conv_slot_ptr(slot), 0, ple_conv_slot_bytes_) != 0) {
      return false;
    }
  }
  return true;
}

int32_t RecurrentStatePool::alloc_slot(void* stream, bool zero_init) {
  if (!ready_ || free_slots_.empty()) return -1;
  const int32_t slot = free_slots_.back();
  free_slots_.pop_back();
  if (zero_init && stream && !zero_slot(stream, slot)) {
    free_slots_.push_back(slot);
    return -1;
  }
  slot_in_use_[static_cast<size_t>(slot)] = 1u;
  return slot;
}

void RecurrentStatePool::free_slot(int32_t slot) {
  if (!ready_ || slot <= 0 || slot >= num_slots_) return;
  if (slot_in_use_[static_cast<size_t>(slot)] == 0u) return; /* Double-free guard */
  slot_in_use_[static_cast<size_t>(slot)] = 0u;
  free_slots_.push_back(slot);
}

/* ============================================================================
 * ShuttleKvPool (Global Fixed-Address L1 Paged Pool + Radix Sharing)
 * ============================================================================ */

size_t ShuttleKvPool::bytes_per_page_vram(const ShuttleKvPoolConfig& cfg) {
  const size_t ps = static_cast<size_t>(cfg.page_size);
  const size_t kv_elem = cfg.fp8_kv ? 1ULL : 2ULL;
  const size_t kv_tok = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim * kv_elem;
  const size_t sf_tok = cfg.fp8_kv ? (static_cast<size_t>(cfg.num_kv_heads) * (cfg.head_dim / 32u) * 2ULL) : 0ULL;
  const size_t gpp = ps / static_cast<size_t>(cfg.idx_compress_ratio);
  const size_t grp_page = gpp * static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
  const bool raw_on_host = cfg.idx_raw_host_mapped || (cfg.l2_num_pages > 0);
  const size_t raw_page = raw_on_host ? 0ULL : (ps * static_cast<size_t>(cfg.idx_head_dim) * 2ULL);
  const size_t per_layer = ps * (2ULL * kv_tok + 2ULL * sf_tok) + grp_page + raw_page;
  return static_cast<size_t>(cfg.num_layers) * per_layer;
}

size_t ShuttleKvPool::bytes_per_l2_page_host(const ShuttleKvPoolConfig& cfg) {
  const size_t ps = static_cast<size_t>(cfg.page_size);
  const size_t kv_elem = cfg.fp8_kv ? 1ULL : 2ULL;
  const size_t kv_tok = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim * kv_elem;
  const size_t sf_tok = cfg.fp8_kv ? (static_cast<size_t>(cfg.num_kv_heads) * (cfg.head_dim / 32u) * 2ULL) : 0ULL;
  const size_t raw_page = ps * static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
  const size_t per_layer = ps * (2ULL * kv_tok + 2ULL * sf_tok) + raw_page;
  return static_cast<size_t>(cfg.num_layers) * per_layer;
}

size_t ShuttleKvPool::bytes_per_l2_page_vram_overhead(const ShuttleKvPoolConfig& cfg) {
  const size_t ps = static_cast<size_t>(cfg.page_size);
  const size_t gpp = ps / static_cast<size_t>(cfg.idx_compress_ratio);
  const size_t grp_page = gpp * static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
  return static_cast<size_t>(cfg.num_layers) * grp_page;
}

size_t ShuttleKvPool::l1_idx_raw_host_bytes(const ShuttleKvPoolConfig& cfg) {
  const bool raw_on_host = cfg.idx_raw_host_mapped || (cfg.l2_num_pages > 0);
  if (!raw_on_host) return 0ULL;
  const size_t ps = static_cast<size_t>(cfg.page_size);
  const size_t raw_page = ps * static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
  return static_cast<size_t>(cfg.num_layers) * static_cast<size_t>(cfg.num_pages) * raw_page;
}

int32_t ShuttleKvPool::clamp_l2_pages_for_budget(const ShuttleKvPoolConfig& base_cfg,
                                                 int32_t requested_l2_pages,
                                                 uint64_t total_host_ram_bytes,
                                                 uint64_t l2_ram_budget_bytes,
                                                 uint64_t host_pinned_used_bytes,
                                                 uint64_t rem_vram_for_kv_bytes,
                                                 uint64_t min_l1_vram_bytes) {
  if (requested_l2_pages <= 0) return 0;
  const size_t per_page_vram = bytes_per_page_vram(base_cfg);
  const size_t host_per_l2 = bytes_per_l2_page_host(base_cfg);
  const size_t vram_per_l2 = bytes_per_l2_page_vram_overhead(base_cfg);
  if (per_page_vram == 0 || host_per_l2 == 0) return 0;

  int32_t l2_pages = requested_l2_pages;
  uint64_t max_l2_host_budget = std::max<uint64_t>(2ULL * 1024 * 1024 * 1024, total_host_ram_bytes / 8ULL);
  if (l2_ram_budget_bytes > 0) {
    const uint64_t ram_rem =
        (l2_ram_budget_bytes > host_pinned_used_bytes) ? (l2_ram_budget_bytes - host_pinned_used_bytes) : 0ULL;
    max_l2_host_budget = std::min<uint64_t>(max_l2_host_budget, ram_rem);
  }
  ShuttleKvPoolConfig l1_probe = base_cfg;
  l1_probe.num_pages = static_cast<int32_t>(std::min<uint64_t>(8192ULL, rem_vram_for_kv_bytes / per_page_vram));
  l1_probe.l2_num_pages = l2_pages;
  const uint64_t l1_raw_host = l1_idx_raw_host_bytes(l1_probe);
  const uint64_t eff_l2_host_budget =
      (max_l2_host_budget > l1_raw_host) ? (max_l2_host_budget - l1_raw_host) : 0ULL;
  const int32_t max_by_host = static_cast<int32_t>(eff_l2_host_budget / host_per_l2);
  l2_pages = std::min<int32_t>(l2_pages, std::max<int32_t>(0, max_by_host));

  const uint64_t vram_slack =
      (rem_vram_for_kv_bytes > min_l1_vram_bytes) ? (rem_vram_for_kv_bytes - min_l1_vram_bytes) : 0ULL;
  if (vram_per_l2 > 0) {
    const int32_t max_by_vram = static_cast<int32_t>(vram_slack / vram_per_l2);
    l2_pages = std::min<int32_t>(l2_pages, std::max<int32_t>(0, max_by_vram));
  }
  return l2_pages;
}

bool ShuttleKvPool::init(void* stream,
                         const ShuttleKvPoolConfig& cfg,
                         uint64_t* vram_counter,
                         uint64_t* host_pinned_counter) {
  reset();
  if (cfg.num_layers == 0 || cfg.page_size <= 0 || cfg.num_pages < 2 || cfg.l2_num_pages < 0 ||
      cfg.max_reqs < 2 || cfg.max_pages_per_seq <= 0 ||
      cfg.idx_compress_ratio == 0 || (cfg.page_size % static_cast<int32_t>(cfg.idx_compress_ratio)) != 0) {
    return false;
  }
  cfg_ = cfg;

  const int32_t total_pages = cfg_.num_pages + cfg_.l2_num_pages;
  const size_t l1_toks = static_cast<size_t>(cfg_.num_pages) * static_cast<size_t>(cfg_.page_size);
  const size_t l2_toks = static_cast<size_t>(cfg_.l2_num_pages) * static_cast<size_t>(cfg_.page_size);
  const size_t all_toks = static_cast<size_t>(total_pages) * static_cast<size_t>(cfg_.page_size);
  const size_t all_grps = all_toks / static_cast<size_t>(cfg_.idx_compress_ratio);

  const size_t kv_tok_bytes = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim * (cfg_.fp8_kv ? 1ULL : 2ULL);
  const size_t sf_tok_bytes = cfg_.fp8_kv
                                  ? (static_cast<size_t>(cfg_.num_kv_heads) * (cfg_.head_dim / 32u) * 2ULL)
                                  : 0ULL;
  const size_t idx_tok_bytes = static_cast<size_t>(cfg_.idx_head_dim) * 2ULL;

  const size_t kv_l1_bytes = l1_toks * kv_tok_bytes;
  const size_t sf_l1_bytes = l1_toks * sf_tok_bytes;
  const size_t kv_l2_bytes = l2_toks * kv_tok_bytes;
  const size_t sf_l2_bytes = l2_toks * sf_tok_bytes;
  const size_t grp_bytes = all_grps * idx_tok_bytes;
  const size_t raw_bytes = all_toks * idx_tok_bytes;
  const bool raw_on_host = cfg_.idx_raw_host_mapped || (cfg_.l2_num_pages > 0);

  layers_.resize(cfg_.num_layers);
  for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
    auto& lp = layers_[l];
    if (!lp.k_pool.alloc(kv_l1_bytes, vram_counter) ||
        !lp.v_pool.alloc(kv_l1_bytes, vram_counter) ||
        !lp.idx_k_grp_pool.alloc(grp_bytes, vram_counter)) {
      reset();
      return false;
    }
    if (cfg_.fp8_kv &&
        (!lp.k_sf_pool.alloc(sf_l1_bytes, vram_counter) ||
         !lp.v_sf_pool.alloc(sf_l1_bytes, vram_counter))) {
      reset();
      return false;
    }
    if (cfg_.l2_num_pages > 0) {
      if (!lp.k_pool_l2.alloc_host_mapped(kv_l2_bytes, host_pinned_counter) ||
          !lp.v_pool_l2.alloc_host_mapped(kv_l2_bytes, host_pinned_counter)) {
        reset();
        return false;
      }
      if (cfg_.fp8_kv &&
          (!lp.k_sf_pool_l2.alloc_host_mapped(sf_l2_bytes, host_pinned_counter) ||
           !lp.v_sf_pool_l2.alloc_host_mapped(sf_l2_bytes, host_pinned_counter))) {
        reset();
        return false;
      }
    }
    if (raw_on_host) {
      if (!lp.idx_k_raw_pool.alloc_host_mapped(raw_bytes, host_pinned_counter)) {
        reset();
        return false;
      }
    } else if (!lp.idx_k_raw_pool.alloc(raw_bytes, vram_counter)) {
      reset();
      return false;
    }
    /* Zero Page 0 Padding Sink once at init so padded reads can never encounter uninitialized NaN. */
    if (stream) {
      const size_t sink_kv_b = static_cast<size_t>(cfg_.page_size) * kv_tok_bytes;
      const size_t sink_sf_b = static_cast<size_t>(cfg_.page_size) * sf_tok_bytes;
      const size_t sink_grp_b =
          static_cast<size_t>(cfg_.page_size / static_cast<int32_t>(cfg_.idx_compress_ratio)) * idx_tok_bytes;
      const size_t sink_raw_b = static_cast<size_t>(cfg_.page_size) * idx_tok_bytes;
      if (loom_cuda_memset(stream, lp.k_pool.ptr, 0, sink_kv_b) != 0 ||
          loom_cuda_memset(stream, lp.v_pool.ptr, 0, sink_kv_b) != 0 ||
          loom_cuda_memset(stream, lp.idx_k_grp_pool.ptr, 0, sink_grp_b) != 0 ||
          (cfg_.fp8_kv && (loom_cuda_memset(stream, lp.k_sf_pool.ptr, 0, sink_sf_b) != 0 ||
                           loom_cuda_memset(stream, lp.v_sf_pool.ptr, 0, sink_sf_b) != 0))) {
        reset();
        return false;
      }
      if (raw_on_host) {
        std::memset(lp.idx_k_raw_pool.host_ptr ? lp.idx_k_raw_pool.host_ptr : lp.idx_k_raw_pool.ptr, 0, sink_raw_b);
      } else if (loom_cuda_memset(stream, lp.idx_k_raw_pool.ptr, 0, sink_raw_b) != 0) {
        reset();
        return false;
      }
    }
  }

  const size_t pt_elems = static_cast<size_t>(cfg_.max_reqs) * static_cast<size_t>(cfg_.max_pages_per_seq);
  h_req_page_table_.assign(pt_elems, kSinkPage);
  if (!d_req_page_table_.alloc(pt_elems * sizeof(int32_t), vram_counter)) {
    reset();
    return false;
  }
  if (stream && loom_cuda_memset(stream, d_req_page_table_.ptr, 0, pt_elems * sizeof(int32_t)) != 0) {
    reset();
    return false;
  }
  if (stream && loom_cuda_stream_sync(stream) != 0) {
    reset();
    return false;
  }

  req_num_pages_.assign(static_cast<size_t>(cfg_.max_reqs), 0);
  req_in_use_.assign(static_cast<size_t>(cfg_.max_reqs), 0u);
  req_in_use_[kSinkReqSlot] = 1u;
  free_req_slots_.clear();
  free_req_slots_.reserve(static_cast<size_t>(cfg_.max_reqs - 1));
  for (int32_t r = cfg_.max_reqs - 1; r >= 1; --r) {
    free_req_slots_.push_back(r);
  }

  pages_.assign(static_cast<size_t>(total_pages), PageMeta{});
  pages_[kSinkPage].ref_count = 1; /* Permanently pinned Page 0 Padding Sink! */
  free_pages_.clear();
  free_pages_.reserve(static_cast<size_t>(cfg_.num_pages - 1));
  for (int32_t p = cfg_.num_pages - 1; p >= 1; --p) {
    free_pages_.push_back(p);
  }
  free_l2_pages_.clear();
  free_l2_pages_.reserve(static_cast<size_t>(cfg_.l2_num_pages));
  for (int32_t p = total_pages - 1; p >= cfg_.num_pages; --p) {
    free_l2_pages_.push_back(p);
  }
  lru_cached_pages_.clear();
  lru_l2_pages_.clear();
  radix_map_.clear();
  active_pages_ = 0;
  active_l2_pages_ = 0;
  l1_radix_page_hits_ = 0;
  l2_radix_page_hits_ = 0;
  l1_to_l2_demotions_ = 0;
  l1_radix_evictions_ = 0;
  l2_radix_evictions_ = 0;
  ready_ = true;
  return true;
}

void ShuttleKvPool::reset() {
  layers_.clear();
  d_req_page_table_.reset();
  h_req_page_table_.clear();
  req_num_pages_.clear();
  req_in_use_.clear();
  free_req_slots_.clear();
  pages_.clear();
  free_pages_.clear();
  free_l2_pages_.clear();
  lru_cached_pages_.clear();
  lru_l2_pages_.clear();
  radix_map_.clear();
  active_pages_ = 0;
  active_l2_pages_ = 0;
  l1_radix_page_hits_ = 0;
  l2_radix_page_hits_ = 0;
  l1_to_l2_demotions_ = 0;
  l1_radix_evictions_ = 0;
  l2_radix_evictions_ = 0;
  ready_ = false;
}

int32_t ShuttleKvPool::available_pages() const {
  return static_cast<int32_t>(free_pages_.size() + lru_cached_pages_.size() +
                              free_l2_pages_.size() + lru_l2_pages_.size());
}

int32_t ShuttleKvPool::alloc_req_slot() {
  if (!ready_ || free_req_slots_.empty()) return -1;
  const int32_t r = free_req_slots_.back();
  free_req_slots_.pop_back();
  req_in_use_[static_cast<size_t>(r)] = 1u;
  req_num_pages_[static_cast<size_t>(r)] = 0;
  return r;
}

int32_t ShuttleKvPool::alloc_one_l2_page_raw() {
  if (!free_l2_pages_.empty()) {
    const int32_t p = free_l2_pages_.back();
    free_l2_pages_.pop_back();
    return p;
  }
  if (!lru_l2_pages_.empty()) {
    const int32_t victim = lru_l2_pages_.back();
    lru_l2_pages_.pop_back();
    auto& pm = pages_[static_cast<size_t>(victim)];
    if (pm.has_hash) {
      auto it = radix_map_.find(pm.block_hash);
      if (it != radix_map_.end() && it->second == victim) {
        radix_map_.erase(it);
      }
      pm.has_hash = false;
      pm.block_hash = 0;
    }
    pm.in_lru = false;
    ++l2_radix_evictions_;
    return victim;
  }
  return -1;
}

int32_t ShuttleKvPool::alloc_one_page(void* stream, bool allow_demote_to_l2) {
  /* Priority 1: Free hot L1 VRAM page. */
  if (!free_pages_.empty()) {
    const int32_t p = free_pages_.back();
    free_pages_.pop_back();
    auto& pm = pages_[static_cast<size_t>(p)];
    pm.ref_count = 1;
    pm.has_hash = false;
    pm.block_hash = 0;
    pm.in_lru = false;
    ++active_pages_;
    return p;
  }
  /* Priority 2: Demote coldest L1 Radix LRU page to L2 Host-Mapped Tier (zero prefix loss!), or evict.
   * Caller disables demotion when the same ensure_pages() batch would immediately overwrite those L2 slots. */
  if (!lru_cached_pages_.empty()) {
    const int32_t victim = lru_cached_pages_.back();
    lru_cached_pages_.pop_back();
    auto& pm = pages_[static_cast<size_t>(victim)];
    pm.in_lru = false;
    bool demoted = false;
    if (allow_demote_to_l2 && pm.has_hash && has_l2() && stream != nullptr) {
      const int32_t dst_l2 = alloc_one_l2_page_raw();
      if (dst_l2 >= cfg_.num_pages) {
        bool copy_ok = true;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
          const LoomKvShuttleView sv = shuttle_view(l);
          if (loom_dev_copy_kv_page_shuttle(
                  stream, &sv, layers_[l].idx_k_grp_pool.ptr, layers_[l].idx_k_raw_pool.ptr,
                  victim, dst_l2, static_cast<int32_t>(cfg_.num_kv_heads),
                  static_cast<int32_t>(cfg_.head_dim), static_cast<int32_t>(cfg_.idx_head_dim),
                  static_cast<int32_t>(cfg_.idx_compress_ratio), cfg_.fp8_kv ? 1 : 0) != 0) {
            copy_ok = false;
            break;
          }
        }
        if (copy_ok) {
          auto& pm_l2 = pages_[static_cast<size_t>(dst_l2)];
          pm_l2.ref_count = 0;
          pm_l2.has_hash = true;
          pm_l2.block_hash = pm.block_hash;
          lru_l2_pages_.push_front(dst_l2);
          pm_l2.lru_it = lru_l2_pages_.begin();
          pm_l2.in_lru = true;
          radix_map_[pm.block_hash] = dst_l2;
          ++l1_to_l2_demotions_;
          demoted = true;
        } else {
          free_l2_pages_.push_back(dst_l2);
        }
      }
    }
    if (!demoted) {
      if (pm.has_hash) {
        auto it = radix_map_.find(pm.block_hash);
        if (it != radix_map_.end() && it->second == victim) {
          radix_map_.erase(it);
        }
      }
      ++l1_radix_evictions_;
    }
    pm.ref_count = 1;
    pm.has_hash = false;
    pm.block_hash = 0;
    pm.in_lru = false;
    ++active_pages_;
    return victim;
  }
  /* Priority 3: Seamless L2 Host-Mapped Overflow when all L1 VRAM pages are actively pinned (128K-1M!). */
  if (has_l2()) {
    const int32_t p_l2 = alloc_one_l2_page_raw();
    if (p_l2 >= cfg_.num_pages) {
      auto& pm = pages_[static_cast<size_t>(p_l2)];
      pm.ref_count = 1;
      pm.has_hash = false;
      pm.block_hash = 0;
      pm.in_lru = false;
      ++active_pages_;
      ++active_l2_pages_;
      return p_l2;
    }
  }
  return -1;
}

void ShuttleKvPool::release_one_page(int32_t phys_page, bool retain_if_hashed) {
  const int32_t total_pages = cfg_.num_pages + cfg_.l2_num_pages;
  if (phys_page <= 0 || phys_page >= total_pages) return;
  auto& pm = pages_[static_cast<size_t>(phys_page)];
  if (pm.ref_count <= 0) return;
  --pm.ref_count;
  if (pm.ref_count > 0) return;
  --active_pages_;
  const bool in_l2 = is_l2_page(phys_page);
  if (in_l2) --active_l2_pages_;
  if (retain_if_hashed && pm.has_hash) {
    if (in_l2) {
      lru_l2_pages_.push_front(phys_page);
      pm.lru_it = lru_l2_pages_.begin();
    } else {
      lru_cached_pages_.push_front(phys_page);
      pm.lru_it = lru_cached_pages_.begin();
    }
    pm.in_lru = true;
  } else {
    if (pm.has_hash) {
      auto it = radix_map_.find(pm.block_hash);
      if (it != radix_map_.end() && it->second == phys_page) {
        radix_map_.erase(it);
      }
      pm.has_hash = false;
      pm.block_hash = 0;
    }
    pm.in_lru = false;
    if (in_l2) {
      free_l2_pages_.push_back(phys_page);
    } else {
      free_pages_.push_back(phys_page);
    }
  }
}

bool ShuttleKvPool::sync_req_pages_h2d(void* stream, int32_t req_slot, int32_t start_page, int32_t count) {
  if (count <= 0) return true;
  if (!stream) return true;
  const size_t offset = static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq) +
                        static_cast<size_t>(start_page);
  void* dst = static_cast<uint8_t*>(d_req_page_table_.ptr) + offset * sizeof(int32_t);
  return loom_cuda_memcpy_h2d(stream, dst, h_req_page_table_.data() + offset,
                              static_cast<size_t>(count) * sizeof(int32_t)) == 0;
}

bool ShuttleKvPool::ensure_pages(void* stream, int32_t req_slot, int32_t needed_pages) {
  if (!ready_ || req_slot <= 0 || req_slot >= cfg_.max_reqs || needed_pages < 0 ||
      needed_pages > cfg_.max_pages_per_seq) {
    return false;
  }
  const int32_t cur = req_num_pages_[static_cast<size_t>(req_slot)];
  if (needed_pages <= cur) return true;
  const int32_t delta = needed_pages - cur;
  if (delta > available_pages()) return false;

  /* Prevent L1->L2 demote-then-immediately-overwrite PCIe thrashing:
   * compute how many L1 LRU victims can actually survive in L2 after this batch's own L2 overflow. */
  const int32_t l1_avail = static_cast<int32_t>(free_pages_.size() + lru_cached_pages_.size());
  const int32_t l2_avail = static_cast<int32_t>(free_l2_pages_.size() + lru_l2_pages_.size());
  const int32_t l2_overflow_need = std::max<int32_t>(0, delta - l1_avail);
  int32_t remaining_useful_demotions = std::max<int32_t>(0, l2_avail - l2_overflow_need);

  const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq);
  for (int32_t i = cur; i < needed_pages; ++i) {
    const bool will_use_l1_lru = free_pages_.empty() && !lru_cached_pages_.empty();
    const bool allow_demote = will_use_l1_lru && (remaining_useful_demotions > 0);
    const uint64_t dem_before = l1_to_l2_demotions_;
    const int32_t p = alloc_one_page(stream, allow_demote);
    if (l1_to_l2_demotions_ > dem_before && remaining_useful_demotions > 0) {
      --remaining_useful_demotions;
    }
    if (p < 0) {
      /* Roll back partial allocation on failure. */
      for (int32_t j = cur; j < i; ++j) {
        release_one_page(h_req_page_table_[row_base + static_cast<size_t>(j)], false);
        h_req_page_table_[row_base + static_cast<size_t>(j)] = kSinkPage;
      }
      return false;
    }
    h_req_page_table_[row_base + static_cast<size_t>(i)] = p;
  }
  req_num_pages_[static_cast<size_t>(req_slot)] = needed_pages;
  if (!sync_req_pages_h2d(stream, req_slot, cur, delta)) {
    release_pages_from(stream, req_slot, cur, false);
    return false;
  }
  return true;
}

void ShuttleKvPool::release_pages_from(void* stream, int32_t req_slot, int32_t keep_pages, bool retain_radix_pages) {
  if (!ready_ || req_slot <= 0 || req_slot >= cfg_.max_reqs) return;
  const int32_t cur = req_num_pages_[static_cast<size_t>(req_slot)];
  if (keep_pages < 0) keep_pages = 0;
  if (keep_pages >= cur) return;
  const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq);
  for (int32_t i = keep_pages; i < cur; ++i) {
    const int32_t p = h_req_page_table_[row_base + static_cast<size_t>(i)];
    release_one_page(p, retain_radix_pages);
    h_req_page_table_[row_base + static_cast<size_t>(i)] = kSinkPage;
  }
  req_num_pages_[static_cast<size_t>(req_slot)] = keep_pages;
  if (stream) {
    (void)sync_req_pages_h2d(stream, req_slot, keep_pages, cur - keep_pages);
  }
}

void ShuttleKvPool::free_req_slot(void* stream, int32_t req_slot, bool retain_radix_pages) {
  if (!ready_ || req_slot <= 0 || req_slot >= cfg_.max_reqs) return;
  if (req_in_use_[static_cast<size_t>(req_slot)] == 0u) return; /* Double-free guard */
  release_pages_from(stream, req_slot, 0, retain_radix_pages);
  req_in_use_[static_cast<size_t>(req_slot)] = 0u;
  free_req_slots_.push_back(req_slot);
}

int32_t ShuttleKvPool::match_prefix_l1(void* stream,
                                       int32_t req_slot,
                                       const uint64_t* block_hashes,
                                       int32_t num_blocks) {
  if (!ready_ || req_slot <= 0 || req_slot >= cfg_.max_reqs || !block_hashes || num_blocks <= 0) {
    return 0;
  }
  if (req_num_pages_[static_cast<size_t>(req_slot)] != 0) return 0;
  const int32_t max_match = std::min<int32_t>(num_blocks, cfg_.max_pages_per_seq);
  const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq);
  int32_t matched = 0;
  int32_t l1_hits = 0;
  int32_t l2_hits = 0;
  for (int32_t i = 0; i < max_match; ++i) {
    auto it = radix_map_.find(block_hashes[i]);
    if (it == radix_map_.end()) break;
    const int32_t phys_p = it->second;
    const bool in_l2 = is_l2_page(phys_p);
    auto& pm = pages_[static_cast<size_t>(phys_p)];
    if (pm.in_lru) {
      if (in_l2) {
        lru_l2_pages_.erase(pm.lru_it);
      } else {
        lru_cached_pages_.erase(pm.lru_it);
      }
      pm.in_lru = false;
    }
    if (pm.ref_count == 0) {
      ++active_pages_;
      if (in_l2) ++active_l2_pages_;
    }
    ++pm.ref_count;
    h_req_page_table_[row_base + static_cast<size_t>(i)] = phys_p;
    ++matched;
    if (in_l2) ++l2_hits; else ++l1_hits;
  }
  if (matched > 0) {
    req_num_pages_[static_cast<size_t>(req_slot)] = matched;
    l1_radix_page_hits_ += static_cast<uint64_t>(l1_hits);
    l2_radix_page_hits_ += static_cast<uint64_t>(l2_hits);
    if (!sync_req_pages_h2d(stream, req_slot, 0, matched)) {
      release_pages_from(stream, req_slot, 0, true);
      return 0;
    }
  }
  return matched;
}

void ShuttleKvPool::register_committed_pages(int32_t req_slot,
                                             const uint64_t* block_hashes,
                                             int32_t num_blocks) {
  if (!ready_ || req_slot <= 0 || req_slot >= cfg_.max_reqs || !block_hashes || num_blocks <= 0) {
    return;
  }
  const int32_t total_pages = cfg_.num_pages + cfg_.l2_num_pages;
  const int32_t n = std::min<int32_t>(num_blocks, req_num_pages_[static_cast<size_t>(req_slot)]);
  const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq);
  for (int32_t i = 0; i < n; ++i) {
    const int32_t phys_p = h_req_page_table_[row_base + static_cast<size_t>(i)];
    if (phys_p <= 0 || phys_p >= total_pages) continue;
    auto& pm = pages_[static_cast<size_t>(phys_p)];
    if (pm.has_hash) continue; /* Already registered / shared canonical page */
    const uint64_t h = block_hashes[i];
    if (radix_map_.find(h) != radix_map_.end()) {
      /* Another canonical copy already owns this hash in L1/L2; keep ours private & free on release. */
      continue;
    }
    pm.has_hash = true;
    pm.block_hash = h;
    radix_map_[h] = phys_p;
  }
}

int32_t ShuttleKvPool::logical_to_phys_page(int32_t req_slot, int32_t logical_page) const {
  if (!ready_ || req_slot < 0 || req_slot >= cfg_.max_reqs ||
      logical_page < 0 || logical_page >= req_num_pages_[static_cast<size_t>(req_slot)]) {
    return kSinkPage;
  }
  return h_req_page_table_[static_cast<size_t>(req_slot) * static_cast<size_t>(cfg_.max_pages_per_seq) +
                           static_cast<size_t>(logical_page)];
}

int32_t ShuttleKvPool::seq_num_pages(int32_t req_slot) const {
  if (!ready_ || req_slot < 0 || req_slot >= cfg_.max_reqs) return 0;
  return req_num_pages_[static_cast<size_t>(req_slot)];
}

ShuttleKvPoolStats ShuttleKvPool::stats() const {
  ShuttleKvPoolStats s{};
  s.total_l1_pages = std::max<int32_t>(0, cfg_.num_pages - 1);
  s.total_l2_pages = cfg_.l2_num_pages;
  s.total_pages = s.total_l1_pages + s.total_l2_pages;
  s.active_pages = active_pages_;
  s.active_l2_pages = active_l2_pages_;
  s.active_l1_pages = active_pages_ - active_l2_pages_;
  s.cached_l1_pages = static_cast<int32_t>(lru_cached_pages_.size());
  s.cached_l2_pages = static_cast<int32_t>(lru_l2_pages_.size());
  s.free_l1_pages = static_cast<int32_t>(free_pages_.size());
  s.free_l2_pages = static_cast<int32_t>(free_l2_pages_.size());
  s.free_pages = s.free_l1_pages + s.free_l2_pages;
  s.l1_radix_page_hits = l1_radix_page_hits_;
  s.l2_radix_page_hits = l2_radix_page_hits_;
  s.l1_to_l2_demotions = l1_to_l2_demotions_;
  s.l1_radix_evictions = l1_radix_evictions_;
  s.l2_radix_evictions = l2_radix_evictions_;
  return s;
}

}  // namespace loom::memory
