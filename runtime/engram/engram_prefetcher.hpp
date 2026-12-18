#ifndef LOOM_ENGRAM_PREFETCHER_HPP
#define LOOM_ENGRAM_PREFETCHER_HPP

#include "engram/engram_hash.hpp"
#include "loom_device_ops.h"
#include "memory/pal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace loom::blocks {

struct EngramLayerSpec {
  uint32_t layer_idx = 0;
  const EngramShardView* host_view = nullptr;
  const EngramLayerHashConfig* hash_cfg = nullptr;
};

struct EngramPrefetchedData {
  const uint8_t* fp8 = nullptr;            /* [T, cols, head_dim] */
  size_t fp8_bytes = 0;
  const uint16_t* scale_bf16 = nullptr;    /* [T, cols] */
  size_t scale_bytes = 0;
  const uint8_t* live_head_mask = nullptr; /* [T, cols] */
  size_t live_mask_bytes = 0;
  const uint8_t* token_live = nullptr;     /* [T] */
  size_t token_live_bytes = 0;
  int32_t num_tokens = 0;
  int32_t num_cols = 0;
  int32_t head_dim = 0;
};

/*
 * Asynchronous Parallel NVMe pread() Engram Prefetcher (default 8 persistent I/O threads,
 * configurable via LOOM_ENGRAM_IO_THREADS, unpinned so sleeping I/O threads never contend with
 * AVX-512 MoE compute cores).
 *
 * At Layer 0 entry, submits token IDs + lookback history for ALL active Engram layers (1, 11, 21, 31).
 * Processes Engram layers STRICTLY IN ORDER (Layer 1 first, then 11, 21, 31):
 *   - Computes N-gram rolling-XOR hashes for Layer i (~10 us).
 *   - Dispatches all T * cols random NVMe 4KB pread() calls across the I/O worker pool in parallel
 *     (QD=8..16, dynamic work-stealing for tail latency hiding; falls back to mmap when fd < 0).
 *   - Marks slots_[i].ready_epoch and notifies waiters IMMEDIATELY when Layer i completes,
 *     then proceeds to Layer i+1.
 */
class AsyncEngramPrefetcher {
 public:
  AsyncEngramPrefetcher() = default;
  ~AsyncEngramPrefetcher() { shutdown(); }

  AsyncEngramPrefetcher(const AsyncEngramPrefetcher&) = delete;
  AsyncEngramPrefetcher& operator=(const AsyncEngramPrefetcher&) = delete;

  bool init(const EngramHasher* hasher,
            const std::vector<EngramLayerSpec>& specs,
            uint32_t io_threads = 0) {
    shutdown();
    if (!hasher || !hasher->initialized() || specs.empty()) return false;

    hasher_ = hasher;
    specs_ = specs;
    std::sort(specs_.begin(), specs_.end(),
              [](const EngramLayerSpec& a, const EngramLayerSpec& b) { return a.layer_idx < b.layer_idx; });

    layer_to_slot_.clear();
    slots_.resize(specs_.size());
    for (size_t i = 0; i < specs_.size(); ++i) {
      if (!specs_[i].host_view || !specs_[i].hash_cfg) {
        shutdown();
        return false;
      }
      layer_to_slot_[specs_[i].layer_idx] = i;
      slots_[i].head_dim = static_cast<int32_t>(specs_[i].host_view->embed_dim);
      slots_[i].num_cols = hasher_->num_hash_cols();
      slots_[i].ready_epoch.store(0, std::memory_order_relaxed);
    }

    const auto phys = pal::detect_physical_core_ids();
    pinned_core_id_ = phys.empty() ? 0u : phys.back();

    /* Initialize strictly bounded fixed-cap 4-way LRU hot-row cache when file/O_DIRECT I/O is active. */
    size_t common_hd = 0;
    bool uniform_hd = true;
    bool any_file_io = false;
    for (const auto& sp : specs_) {
      const auto& v = *sp.host_view;
      if (pal::is_valid_file(v.direct_fd) || pal::is_valid_file(v.fd)) any_file_io = true;
      const size_t hd = static_cast<size_t>(v.embed_dim);
      if (common_hd == 0) common_hd = hd;
      else if (hd != common_hd) uniform_hd = false;
    }
    const auto tc = runtime::current_tuning_config();
    if (any_file_io && uniform_hd && common_hd > 0) {
      const uint64_t total_ram = pal::probe_total_host_ram_bytes();
      const int default_cache_mb = EngramRowCache::recommended_default_mb(total_ram, 192);
      const int cache_mb = std::max<int>(0, tc.engram_cache_mb.value_or(default_cache_mb));
      if (cache_mb > 0) {
        row_cache_.init(static_cast<size_t>(cache_mb) * 1024ULL * 1024ULL, common_hd + sizeof(uint16_t));
      }
    }

    uint32_t n_io = io_threads;
    if (n_io == 0) {
      const int parsed = tc.engram_io_threads.value_or(8);
      n_io = (parsed >= 1) ? static_cast<uint32_t>(parsed) : 8u;
    }
    num_io_threads_ = std::clamp<uint32_t>(n_io, 1u, 32u);

    stop_ = false;
    stop_atom_.store(false, std::memory_order_relaxed);
    submitted_epoch_ = 0;
    worker_target_epoch_ = 0;
    worker_target_atom_.store(0u, std::memory_order_relaxed);
    completed_epoch_ = 0;
    total_waits_ = 0;
    immediate_ready_count_ = 0;
    total_wait_us_ = 0.0;

    io_stop_ = false;
    io_stop_atom_.store(false, std::memory_order_relaxed);
    io_gen_ = 0;
    io_gen_atom_.store(0u, std::memory_order_relaxed);
    io_active_helpers_ = 0;
    io_layer_idx_ = 0;
    io_total_items_ = 0;
    io_next_item_.store(0, std::memory_order_relaxed);

    io_helpers_.reserve(num_io_threads_ > 1 ? num_io_threads_ - 1 : 0);
    for (uint32_t t = 1; t < num_io_threads_; ++t) {
      io_helpers_.emplace_back([this]() { io_helper_main(); });
    }
    worker_ = std::thread([this]() { worker_main(); });
    active_ = true;
    return true;
  }

  void shutdown() {
    if (active_) {
      /* Stop coordinator first while IO helpers remain alive so in-flight layers finish cleanly. */
      stop_atom_.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
      }
      work_cv_.notify_all();
      done_cv_.notify_all();
      if (worker_.joinable()) worker_.join();

      io_stop_atom_.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> iolk(io_mu_);
        io_stop_ = true;
        ++io_gen_;
        io_gen_atom_.store(io_gen_, std::memory_order_release);
      }
      io_start_cv_.notify_all();
      for (auto& h : io_helpers_) {
        if (h.joinable()) h.join();
      }
      io_helpers_.clear();
      active_ = false;
    }
    row_cache_.reset();
    for (auto& s : slots_) {
      s.free_buffers();
    }
    slots_.clear();
    specs_.clear();
    layer_to_slot_.clear();
    hasher_ = nullptr;
  }

  bool active() const { return active_; }
  uint32_t pinned_core_id() const { return pinned_core_id_; }
  uint32_t num_io_threads() const { return num_io_threads_; }
  size_t row_cache_bytes() const { return row_cache_.memory_bytes(); }
  size_t row_cache_entries() const { return row_cache_.capacity_entries(); }

  /* M16: Non-blocking OS page-cache pre-warm of Layer-1 Engram BF16 scale_inv (only when buffered I/O is used). */
  void warm_first_layer_scales_async() const {
    if (!active_ || specs_.empty()) return;
    const EngramShardView& view = *specs_[0].host_view;
    const pal::FileHandle s_direct = pal::is_valid_file(view.scale_inv_direct_fd)
                                         ? view.scale_inv_direct_fd
                                         : ((view.shard_id == view.scale_inv_shard_id) ? view.direct_fd
                                                                                       : pal::kInvalidFileHandle);
    if (pal::is_valid_file(s_direct)) return; /* O_DIRECT bypasses OS page cache by design! */
    const pal::FileHandle s_fd = pal::is_valid_file(view.scale_inv_fd)
                                     ? view.scale_inv_fd
                                     : ((view.shard_id == view.scale_inv_shard_id) ? view.fd : pal::kInvalidFileHandle);
    if (pal::is_valid_file(s_fd) && view.scale_inv_bytes > 0) {
      pal::advise_fd_willneed(s_fd, view.scale_file_offset, static_cast<size_t>(view.scale_inv_bytes));
    }
  }

  /* M16+: Non-blocking anchor-token Engram pre-warm BEFORE DFly2 drafts:
   *   - Under O_DIRECT + bounded row_cache_: asynchronously pre-loads anchor rows straight into the fixed-cap
   *     user-space LRU cache (ZERO OS page-cache growth!) if the worker pool is idle.
   *   - Under buffered fallback: submits non-blocking POSIX_FADV_WILLNEED hints. */
  void pretouch_anchor_token(int32_t anchor_token,
                             int64_t pos,
                             const int32_t* lookback_nearest_first,
                             int32_t lookback_len) {
    if (!active_ || specs_.empty() || !hasher_) return;
    const EngramShardView& view = *specs_[0].host_view;
    if (pal::is_valid_file(view.direct_fd)) {
      if (!row_cache_.active()) return;
      std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
      if (!lk.owns_lock() || completed_epoch_ != submitted_epoch_) return;
      const int32_t eff_lb = (lookback_nearest_first && lookback_len > 0) ? lookback_len : 0;
      bool any_miss = false;
      for (size_t i = 0; i < specs_.size(); ++i) {
        LayerSlot& s = slots_[i];
        s.ensure_capacity(1);
        s.inline_done = 0u;
        s.has_prehashed = 1u;
        s.miss_indices.clear();
        hasher_->compute_hashes(*specs_[i].hash_cfg, &anchor_token, 1, pos,
                                eff_lb > 0 ? lookback_nearest_first : nullptr, eff_lb,
                                s.buckets.data(), nullptr);
        const EngramShardView& sv = *specs_[i].host_view;
        const size_t hd = static_cast<size_t>(sv.embed_dim);
        uint8_t* fp8 = s.fp8_ptr();
        uint16_t* sc = s.scale_ptr();
        uint8_t* lm = s.lmask_ptr();
        for (size_t idx = 0; idx < static_cast<size_t>(s.num_cols); ++idx) {
          const int32_t b = s.buckets[idx];
          if (b < 0 || static_cast<int64_t>(b) >= sv.num_rows) {
            lm[idx] = 0u;
            continue;
          }
          const uint64_t ckey = EngramRowCache::make_key(static_cast<uint32_t>(i), static_cast<uint64_t>(b));
          if (row_cache_.lookup_split(ckey, fp8 + idx * hd, hd, sc + idx, sizeof(uint16_t))) {
            lm[idx] = 1u;
          } else {
            s.miss_indices.push_back(idx);
          }
        }
        if (s.miss_indices.empty()) {
          s.inline_done = 1u;
        } else {
          any_miss = true;
        }
      }
      if (!any_miss) return;
      job_tokens_.assign(1u, anchor_token);
      job_tree_parents_.clear();
      if (eff_lb > 0) {
        job_lookback_.assign(lookback_nearest_first, lookback_nearest_first + eff_lb);
      } else {
        job_lookback_.clear();
      }
      SeqSlice sl{};
      sl.tok_off = 0;
      sl.num_toks = 1;
      sl.pos0 = pos;
      sl.lb_off = 0;
      sl.lb_len = eff_lb;
      job_slices_.assign(1u, sl);
      ++submitted_epoch_;
      worker_target_epoch_ = submitted_epoch_;
      worker_target_atom_.store(worker_target_epoch_, std::memory_order_release);
      lk.unlock();
      work_cv_.notify_one();
      return;
    }
    const pal::FileHandle w_fd = view.fd;
    const pal::FileHandle s_fd = pal::is_valid_file(view.scale_inv_fd)
                                     ? view.scale_inv_fd
                                     : ((view.shard_id == view.scale_inv_shard_id) ? view.fd : pal::kInvalidFileHandle);
    if (!pal::is_valid_file(w_fd) && !pal::is_valid_file(s_fd)) return;
    const int32_t ncols = hasher_->num_hash_cols();
    if (ncols <= 0 || ncols > 64) return;
    int32_t buckets[64];
    hasher_->compute_hashes(*specs_[0].hash_cfg, &anchor_token, 1, pos,
                            lookback_nearest_first, lookback_len, buckets, nullptr);
    const size_t hd = static_cast<size_t>(view.embed_dim);
    const int64_t num_rows = view.num_rows;
    const bool has_sc = (pal::is_valid_file(s_fd) && num_rows > 0 &&
                         view.scale_inv_bytes >= static_cast<uint64_t>(num_rows) * sizeof(uint16_t));
    for (int32_t c = 0; c < ncols; ++c) {
      const int32_t b = buckets[c];
      if (b >= 0 && static_cast<int64_t>(b) < num_rows) {
        const uint64_t ub = static_cast<uint64_t>(b);
        if (pal::is_valid_file(w_fd)) {
          pal::advise_fd_willneed(w_fd, view.emb_file_offset + ub * hd, hd);
        }
        if (has_sc) {
          pal::advise_fd_willneed(s_fd, view.scale_file_offset + ub * sizeof(uint16_t), sizeof(uint16_t));
        }
      }
    }
  }

  /* Per-sequence slice inside a unified ragged batch Engram prefetch job. */
  struct SeqSlice {
    int32_t tok_off = 0;
    int32_t num_toks = 0;
    int64_t pos0 = 0;
    int32_t lb_off = 0;
    int32_t lb_len = 0;
  };

  /* Submit a single-sequence batch for async prefetch across ALL active Engram layers (call at Layer 0 entry). */
  void submit(const int32_t* token_ids,
              int32_t num_tokens,
              int64_t pos0,
              const int32_t* lookback_nearest_first,
              int32_t lookback_len,
              const int32_t* tree_parents = nullptr) {
    if (!active_ || num_tokens <= 0 || !token_ids) return;
    SeqSlice sl{};
    sl.tok_off = 0;
    sl.num_toks = num_tokens;
    sl.pos0 = pos0;
    sl.lb_off = 0;
    sl.lb_len = (lookback_nearest_first && lookback_len > 0) ? lookback_len : 0;
    submit_batch(token_ids, num_tokens, lookback_nearest_first, sl.lb_len, &sl, 1, tree_parents);
  }

  /* Submit a ragged multi-sequence unified batch for 16-thread parallel pread() across ALL Engram layers. */
  void submit_batch(const int32_t* flat_token_ids,
                    int32_t total_tokens,
                    const int32_t* flat_lookback,
                    int32_t total_lookback,
                    const SeqSlice* slices,
                    int32_t num_slices,
                    const int32_t* flat_tree_parents = nullptr) {
    if (!active_ || total_tokens <= 0 || !flat_token_ids || !slices || num_slices <= 0) return;

    std::unique_lock<std::mutex> lk(mu_);
    /* Ensure any previous job has finished before reusing job/staging buffers. */
    done_cv_.wait(lk, [&]() { return completed_epoch_ == submitted_epoch_; });

    job_tokens_.assign(flat_token_ids, flat_token_ids + total_tokens);
    if (flat_tree_parents && num_slices == 1) {
      job_tree_parents_.assign(flat_tree_parents, flat_tree_parents + total_tokens);
    } else {
      job_tree_parents_.clear();
    }
    if (flat_lookback && total_lookback > 0) {
      job_lookback_.assign(flat_lookback, flat_lookback + total_lookback);
    } else {
      job_lookback_.clear();
    }
    job_slices_.assign(slices, slices + num_slices);

    for (auto& s : slots_) {
      s.ensure_capacity(total_tokens);
      s.inline_done = 0u;
      s.has_prehashed = 0u;
      s.miss_indices.clear();
    }

    const uint64_t next_epoch = submitted_epoch_ + 1u;
    /* Inline bounded row_cache_ fast-path for decode/speculative steps (T <= 16):
     * 100% cache hits resolve synchronously in ~4 us with ZERO worker thread wakeups (100% ready, 0 us wait!).
     * Partial misses pre-fill all cached rows inline and dispatch ONLY missing rows to NVMe I/O threads! */
    if (row_cache_.active() && total_tokens <= 16) {
      bool any_miss = false;
      for (size_t i = 0; i < specs_.size(); ++i) {
        LayerSlot& s = slots_[i];
        s.has_prehashed = 1u;
        for (const auto& sl : job_slices_) {
          const int32_t* lb_ptr = (sl.lb_len > 0 && sl.lb_off + sl.lb_len <= static_cast<int32_t>(job_lookback_.size()))
                                      ? (job_lookback_.data() + sl.lb_off)
                                      : nullptr;
          const int32_t* tp_ptr =
              (!job_tree_parents_.empty() && sl.tok_off + sl.num_toks <= static_cast<int32_t>(job_tree_parents_.size()))
                  ? (job_tree_parents_.data() + sl.tok_off)
                  : nullptr;
          hasher_->compute_hashes(*specs_[i].hash_cfg,
                                  job_tokens_.data() + sl.tok_off, sl.num_toks, sl.pos0,
                                  lb_ptr, sl.lb_len,
                                  s.buckets.data() + static_cast<size_t>(sl.tok_off) * static_cast<size_t>(s.num_cols),
                                  tp_ptr);
        }
        const EngramShardView& sv = *specs_[i].host_view;
        const size_t hd = static_cast<size_t>(sv.embed_dim);
        const size_t total_items = static_cast<size_t>(total_tokens) * static_cast<size_t>(s.num_cols);
        uint8_t* fp8 = s.fp8_ptr();
        uint16_t* sc = s.scale_ptr();
        uint8_t* lm = s.lmask_ptr();
        for (size_t idx = 0; idx < total_items; ++idx) {
          const int32_t b = s.buckets[idx];
          if (b < 0 || static_cast<int64_t>(b) >= sv.num_rows) {
            std::memset(fp8 + idx * hd, 0, hd);
            sc[idx] = 0u;
            lm[idx] = 0u;
            continue;
          }
          const uint64_t ckey = EngramRowCache::make_key(static_cast<uint32_t>(i), static_cast<uint64_t>(b));
          if (row_cache_.lookup_split(ckey, fp8 + idx * hd, hd, sc + idx, sizeof(uint16_t))) {
            lm[idx] = 1u;
          } else {
            s.miss_indices.push_back(idx);
          }
        }
        if (s.miss_indices.empty()) {
          EngramHasher::finalize_token_live(lm, total_tokens, s.num_cols, s.tlive_ptr());
          s.inline_done = 1u;
          s.ready_epoch.store(next_epoch, std::memory_order_release);
        } else {
          any_miss = true;
        }
      }
      if (!any_miss) {
        submitted_epoch_ = next_epoch;
        completed_epoch_ = next_epoch;
        return;
      }
    }

    submitted_epoch_ = next_epoch;
    worker_target_epoch_ = next_epoch;
    worker_target_atom_.store(next_epoch, std::memory_order_release);
    lk.unlock();
    work_cv_.notify_one();
  }

  /*
   * Wait for `layer_idx`'s prefetched staging buffer to be ready and return a zero-copy view.
   * Records exact wait latency (microseconds) and immediate-ready telemetry.
   */
  bool wait_layer(uint32_t layer_idx,
                  EngramPrefetchedData& out_data,
                  double* out_wait_us = nullptr,
                  bool* out_ready_immediately = nullptr) {
    if (!active_) return false;
    auto it = layer_to_slot_.find(layer_idx);
    if (it == layer_to_slot_.end()) return false;

    const size_t slot_idx = it->second;
    LayerSlot& s = slots_[slot_idx];
    const uint64_t target_epoch = submitted_epoch_;

    const uint64_t t0 = pal::monotonic_ns();
    const bool immediate = (s.ready_epoch.load(std::memory_order_acquire) >= target_epoch);
    if (!immediate) {
      constexpr uint64_t kWaitSpinNs = 150000ULL;
      while (s.ready_epoch.load(std::memory_order_acquire) < target_epoch &&
             !stop_atom_.load(std::memory_order_relaxed)) {
        if (pal::monotonic_ns() - t0 >= kWaitSpinNs) {
          std::unique_lock<std::mutex> lk(mu_);
          done_cv_.wait(lk, [&]() {
            return s.ready_epoch.load(std::memory_order_acquire) >= target_epoch || stop_;
          });
          break;
        }
        std::this_thread::yield();
      }
    }
    const uint64_t t1 = pal::monotonic_ns();
    const double wait_us = static_cast<double>(t1 - t0) / 1000.0;

    ++total_waits_;
    if (immediate) ++immediate_ready_count_;
    total_wait_us_ += wait_us;

    if (out_wait_us) *out_wait_us = wait_us;
    if (out_ready_immediately) *out_ready_immediately = immediate;

    const int32_t T = s.active_tokens;
    out_data.fp8 = s.fp8_ptr();
    out_data.fp8_bytes = static_cast<size_t>(T) * s.num_cols * s.head_dim;
    out_data.scale_bf16 = s.scale_ptr();
    out_data.scale_bytes = static_cast<size_t>(T) * s.num_cols * sizeof(uint16_t);
    out_data.live_head_mask = s.lmask_ptr();
    out_data.live_mask_bytes = static_cast<size_t>(T) * s.num_cols;
    out_data.token_live = s.tlive_ptr();
    out_data.token_live_bytes = static_cast<size_t>(T);
    out_data.num_tokens = T;
    out_data.num_cols = s.num_cols;
    out_data.head_dim = s.head_dim;
    return true;
  }

  /* Drain any remaining layers from the current job (safe barrier before shutdown or early exit). */
  void wait_all() {
    if (!active_) return;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return completed_epoch_ == submitted_epoch_; });
  }

  /* Synchronous single-layer parallel cached O_DIRECT gather (used by Hy4 Layer-Major Prefill
   * where cross-layer async prefetch is inactive, eliminating serial QD=1 NVMe stalls!). */
  bool gather_single_layer(uint32_t layer_idx,
                           const int32_t* token_ids,
                           int32_t num_tokens,
                           int64_t pos0,
                           const int32_t* lookback_nearest_first,
                           int32_t lookback_len,
                           const int32_t* tree_parents,
                           EngramPrefetchedData& out_data) {
    if (!active_ || !hasher_ || !token_ids || num_tokens <= 0) return false;
    auto it = layer_to_slot_.find(layer_idx);
    if (it == layer_to_slot_.end()) return false;
    wait_all();

    const size_t slot_idx = it->second;
    LayerSlot& s = slots_[slot_idx];
    s.ensure_capacity(num_tokens);
    s.inline_done = 0u;
    s.has_prehashed = 0u;
    s.miss_indices.clear();

    const int32_t eff_lb = (lookback_nearest_first && lookback_len > 0) ? lookback_len : 0;
    hasher_->compute_hashes(*specs_[slot_idx].hash_cfg, token_ids, num_tokens, pos0,
                            eff_lb > 0 ? lookback_nearest_first : nullptr, eff_lb,
                            s.buckets.data(), tree_parents);

    const size_t total_items = static_cast<size_t>(num_tokens) * static_cast<size_t>(s.num_cols);
    constexpr size_t kBounceBytes = 16384ULL;
    uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
    struct BounceGuard {
      uint8_t* ptr;
      ~BounceGuard() { pal::free_aligned_4k(ptr); }
    } bounce_guard{bounce};

    if (total_items > 0u) {
      if (io_helpers_.empty() || total_items <= 2u) {
        EngramHasher::gather_fp8_rows_range(*specs_[slot_idx].host_view, s.buckets.data(), 0u, total_items,
                                            s.fp8_ptr(), s.scale_ptr(), s.lmask_ptr(),
                                            bounce, bounce ? kBounceBytes : 0ULL,
                                            row_cache_.active() ? &row_cache_ : nullptr,
                                            static_cast<uint32_t>(slot_idx));
      } else {
        {
          std::lock_guard<std::mutex> iolk(io_mu_);
          io_layer_idx_ = slot_idx;
          io_total_items_ = total_items;
          io_next_item_.store(0u, std::memory_order_relaxed);
          io_active_helpers_ = static_cast<uint32_t>(io_helpers_.size());
          io_active_helpers_atom_.store(io_active_helpers_, std::memory_order_release);
          ++io_gen_;
          io_gen_atom_.store(io_gen_, std::memory_order_release);
        }
        io_start_cv_.notify_all();
        run_io_steal_loop(slot_idx, total_items, bounce, bounce ? kBounceBytes : 0ULL);
        const uint64_t tw0 = pal::monotonic_ns();
        while (io_active_helpers_atom_.load(std::memory_order_acquire) != 0u) {
          if (pal::monotonic_ns() - tw0 >= 250000ULL) {
            std::unique_lock<std::mutex> iolk(io_mu_);
            io_done_cv_.wait(iolk, [&]() { return io_active_helpers_atom_.load(std::memory_order_acquire) == 0u; });
            break;
          }
          std::this_thread::yield();
        }
      }
    }

    EngramHasher::finalize_token_live(s.lmask_ptr(), num_tokens, s.num_cols, s.tlive_ptr());
    out_data.fp8 = s.fp8_ptr();
    out_data.fp8_bytes = total_items * static_cast<size_t>(s.head_dim);
    out_data.scale_bf16 = s.scale_ptr();
    out_data.scale_bytes = total_items * sizeof(uint16_t);
    out_data.live_head_mask = s.lmask_ptr();
    out_data.live_mask_bytes = total_items;
    out_data.token_live = s.tlive_ptr();
    out_data.token_live_bytes = static_cast<size_t>(num_tokens);
    out_data.num_tokens = num_tokens;
    out_data.num_cols = s.num_cols;
    out_data.head_dim = s.head_dim;
    return true;
  }

  double ready_rate() const {
    return (total_waits_ > 0) ? (static_cast<double>(immediate_ready_count_) / static_cast<double>(total_waits_)) : 0.0;
  }
  double avg_wait_us() const {
    return (total_waits_ > 0) ? (total_wait_us_ / static_cast<double>(total_waits_)) : 0.0;
  }
  double total_wait_us() const { return total_wait_us_; }
  uint64_t total_waits() const { return total_waits_; }

 private:
  struct PinnedOrVec {
    void* pinned_ptr = nullptr;
    size_t pinned_cap = 0;
    std::vector<uint8_t> fallback;

    void ensure(size_t bytes) {
      if (bytes == 0) return;
      if (pinned_ptr && pinned_cap >= bytes) return;
      if (!pinned_ptr && fallback.size() >= bytes) return;

      free_buf();
      const size_t alloc_b = std::max<size_t>(bytes, 4096);
      if (loom_cuda_host_alloc(&pinned_ptr, alloc_b) == 0 && pinned_ptr) {
        pinned_cap = alloc_b;
      } else {
        pinned_ptr = nullptr;
        pinned_cap = 0;
        fallback.resize(alloc_b);
      }
    }

    uint8_t* data() { return pinned_ptr ? static_cast<uint8_t*>(pinned_ptr) : fallback.data(); }
    const uint8_t* data() const { return pinned_ptr ? static_cast<const uint8_t*>(pinned_ptr) : fallback.data(); }

    void free_buf() {
      if (pinned_ptr) {
        loom_cuda_host_free(pinned_ptr);
        pinned_ptr = nullptr;
        pinned_cap = 0;
      }
      fallback.clear();
    }
  };

  struct LayerSlot {
    int32_t num_cols = 0;
    int32_t head_dim = 0;
    int32_t cap_tokens = 0;
    int32_t active_tokens = 0;
    uint8_t inline_done = 0u;
    uint8_t has_prehashed = 0u;

    std::vector<int32_t> buckets;
    std::vector<size_t> miss_indices;
    PinnedOrVec fp8;
    PinnedOrVec scale;
    PinnedOrVec lmask;
    PinnedOrVec tlive;
    std::atomic<uint64_t> ready_epoch{0};

    void ensure_capacity(int32_t T) {
      active_tokens = T;
      if (cap_tokens >= T) return;
      const int32_t ncap = std::max<int32_t>(T, std::max<int32_t>(16, cap_tokens * 2));
      buckets.resize(static_cast<size_t>(ncap) * num_cols);
      fp8.ensure(static_cast<size_t>(ncap) * num_cols * head_dim);
      scale.ensure(static_cast<size_t>(ncap) * num_cols * sizeof(uint16_t));
      lmask.ensure(static_cast<size_t>(ncap) * num_cols);
      tlive.ensure(static_cast<size_t>(ncap));
      cap_tokens = ncap;
    }

    uint8_t* fp8_ptr() { return fp8.data(); }
    const uint8_t* fp8_ptr() const { return fp8.data(); }
    uint16_t* scale_ptr() { return reinterpret_cast<uint16_t*>(scale.data()); }
    const uint16_t* scale_ptr() const { return reinterpret_cast<const uint16_t*>(scale.data()); }
    uint8_t* lmask_ptr() { return lmask.data(); }
    const uint8_t* lmask_ptr() const { return lmask.data(); }
    uint8_t* tlive_ptr() { return tlive.data(); }
    const uint8_t* tlive_ptr() const { return tlive.data(); }

    void free_buffers() {
      fp8.free_buf();
      scale.free_buf();
      lmask.free_buf();
      tlive.free_buf();
      buckets.clear();
      cap_tokens = 0;
      active_tokens = 0;
    }
  };

  void run_io_steal_loop(size_t li, size_t total_items, uint8_t* bounce_4k, size_t bounce_cap) {
    LayerSlot& s = slots_[li];
    const EngramShardView& view = *specs_[li].host_view;
    const int32_t* buckets = s.buckets.data();
    uint8_t* fp8 = s.fp8_ptr();
    uint16_t* sc = s.scale_ptr();
    uint8_t* lm = s.lmask_ptr();
    EngramRowCache* rc = row_cache_.active() ? &row_cache_ : nullptr;
    if (s.has_prehashed != 0u) {
      const size_t n_miss = s.miss_indices.size();
      while (true) {
        const size_t pos = io_next_item_.fetch_add(1u, std::memory_order_relaxed);
        if (pos >= n_miss) break;
        const size_t idx = s.miss_indices[pos];
        EngramHasher::gather_fp8_rows_range(view, buckets, idx, idx + 1u, fp8, sc, lm, bounce_4k, bounce_cap,
                                            rc, static_cast<uint32_t>(li));
      }
      return;
    }
    /* 1-item work stealing for NVMe pread() hides random-4KB tail latency; coarser chunks for RAM mmap. */
    const size_t chunk = (pal::is_valid_file(view.direct_fd) || pal::is_valid_file(view.fd))
                             ? 1u
                             : std::max<size_t>(1u, total_items / (static_cast<size_t>(num_io_threads_) * 4u));
    while (true) {
      const size_t begin = io_next_item_.fetch_add(chunk, std::memory_order_relaxed);
      if (begin >= total_items) break;
      const size_t end = std::min(begin + chunk, total_items);
      EngramHasher::gather_fp8_rows_range(view, buckets, begin, end, fp8, sc, lm, bounce_4k, bounce_cap,
                                          rc, static_cast<uint32_t>(li));
    }
  }

  void io_helper_main() {
    /* Intentionally not pinned to MoE compute cores so sleeping I/O threads never preempt CPU compute. */
    constexpr size_t kBounceBytes = 16384ULL;
    uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
    struct BounceGuard {
      uint8_t* ptr;
      ~BounceGuard() { pal::free_aligned_4k(ptr); }
    } bounce_guard{bounce};

    constexpr uint64_t kSpinNs = 1500000ULL;
    uint64_t seen_gen = 0;
    while (true) {
      size_t li = 0;
      size_t total_items = 0;
      uint64_t cur_gen = io_gen_atom_.load(std::memory_order_acquire);
      if (cur_gen == seen_gen) {
        const uint64_t t_spin0 = pal::monotonic_ns();
        while ((cur_gen = io_gen_atom_.load(std::memory_order_acquire)) == seen_gen) {
          if (io_stop_atom_.load(std::memory_order_relaxed)) return;
          if (pal::monotonic_ns() - t_spin0 >= kSpinNs) break;
          std::this_thread::yield();
        }
      }
      if (cur_gen != seen_gen) {
        if (io_stop_atom_.load(std::memory_order_acquire)) return;
        seen_gen = cur_gen;
        li = io_layer_idx_;
        total_items = io_total_items_;
      } else {
        std::unique_lock<std::mutex> iolk(io_mu_);
        io_start_cv_.wait(iolk, [&]() { return io_stop_ || io_gen_ > seen_gen; });
        if (io_stop_) break;
        seen_gen = io_gen_;
        li = io_layer_idx_;
        total_items = io_total_items_;
      }
      run_io_steal_loop(li, total_items, bounce, bounce ? kBounceBytes : 0ULL);
      if (io_active_helpers_atom_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        std::lock_guard<std::mutex> iolk(io_mu_);
        io_active_helpers_ = 0u;
        io_done_cv_.notify_one();
      }
    }
  }

  void worker_main() {
    /* Coordinator also participates in parallel pread() I/O (total active IO threads == num_io_threads_). */
    constexpr size_t kBounceBytes = 16384ULL;
    uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
    struct BounceGuard {
      uint8_t* ptr;
      ~BounceGuard() { pal::free_aligned_4k(ptr); }
    } bounce_guard{bounce};

    constexpr uint64_t kSpinNs = 1500000ULL;
    uint64_t seen_epoch = 0;
    while (true) {
      uint64_t cur_epoch = worker_target_atom_.load(std::memory_order_acquire);
      if (cur_epoch == seen_epoch) {
        const uint64_t t_spin0 = pal::monotonic_ns();
        while ((cur_epoch = worker_target_atom_.load(std::memory_order_acquire)) == seen_epoch) {
          if (stop_atom_.load(std::memory_order_relaxed)) return;
          if (pal::monotonic_ns() - t_spin0 >= kSpinNs) break;
          std::this_thread::yield();
        }
      }
      if (cur_epoch != seen_epoch) {
        if (stop_atom_.load(std::memory_order_acquire)) return;
      } else {
        std::unique_lock<std::mutex> lk(mu_);
        work_cv_.wait(lk, [&]() { return stop_ || worker_target_epoch_ > seen_epoch; });
        if (stop_) break;
        cur_epoch = worker_target_epoch_;
      }

      const int32_t T = static_cast<int32_t>(job_tokens_.size());

      /* Process Engram layers STRICTLY IN ORDER (Layer 1 -> 11 -> 21 -> 31). */
      for (size_t i = 0; i < specs_.size(); ++i) {
        LayerSlot& s = slots_[i];
        if (s.inline_done != 0u) continue;
        if (s.has_prehashed == 0u) {
          for (const auto& sl : job_slices_) {
            const int32_t* lb_ptr = (sl.lb_len > 0 && sl.lb_off + sl.lb_len <= static_cast<int32_t>(job_lookback_.size()))
                                        ? (job_lookback_.data() + sl.lb_off)
                                        : nullptr;
            const int32_t* tp_ptr =
                (!job_tree_parents_.empty() && sl.tok_off + sl.num_toks <= static_cast<int32_t>(job_tree_parents_.size()))
                    ? (job_tree_parents_.data() + sl.tok_off)
                    : nullptr;
            hasher_->compute_hashes(*specs_[i].hash_cfg,
                                    job_tokens_.data() + sl.tok_off, sl.num_toks, sl.pos0,
                                    lb_ptr, sl.lb_len,
                                    s.buckets.data() + static_cast<size_t>(sl.tok_off) * static_cast<size_t>(s.num_cols),
                                    tp_ptr);
          }
        }

        const size_t total_items = static_cast<size_t>(T) * static_cast<size_t>(s.num_cols);
        const size_t work_items = (s.has_prehashed != 0u) ? s.miss_indices.size() : total_items;
        if (work_items > 0) {
          /* M16: Burst-submit Layer-1 random 4KB reads into NVMe queue (buffered fallback only; skip under O_DIRECT). */
          if (i == 0 && s.has_prehashed == 0u && total_items > num_io_threads_ && total_items <= 256u) {
            const EngramShardView& view = *specs_[0].host_view;
            if (!pal::is_valid_file(view.direct_fd) && pal::is_valid_file(view.fd)) {
              const size_t hd = static_cast<size_t>(view.embed_dim);
              const int64_t num_rows = view.num_rows;
              const int32_t* bkts = s.buckets.data();
              for (size_t idx = 0; idx < total_items; ++idx) {
                const int32_t b = bkts[idx];
                if (b >= 0 && static_cast<int64_t>(b) < num_rows) {
                  pal::advise_fd_willneed(view.fd, view.emb_file_offset + static_cast<uint64_t>(b) * hd, hd);
                }
              }
            }
          }
          if (io_helpers_.empty() || work_items <= 2u) {
            if (s.has_prehashed != 0u) {
              EngramRowCache* rc = row_cache_.active() ? &row_cache_ : nullptr;
              for (size_t idx : s.miss_indices) {
                EngramHasher::gather_fp8_rows_range(*specs_[i].host_view, s.buckets.data(), idx, idx + 1u,
                                                    s.fp8_ptr(), s.scale_ptr(), s.lmask_ptr(),
                                                    bounce, bounce ? kBounceBytes : 0ULL, rc,
                                                    static_cast<uint32_t>(i));
              }
            } else {
              EngramHasher::gather_fp8_rows_range(*specs_[i].host_view, s.buckets.data(), 0, total_items,
                                                  s.fp8_ptr(), s.scale_ptr(), s.lmask_ptr(),
                                                  bounce, bounce ? kBounceBytes : 0ULL,
                                                  row_cache_.active() ? &row_cache_ : nullptr,
                                                  static_cast<uint32_t>(i));
            }
          } else {
            {
              std::lock_guard<std::mutex> iolk(io_mu_);
              io_layer_idx_ = i;
              io_total_items_ = total_items;
              io_next_item_.store(0, std::memory_order_relaxed);
              io_active_helpers_ = static_cast<uint32_t>(io_helpers_.size());
              io_active_helpers_atom_.store(io_active_helpers_, std::memory_order_release);
              ++io_gen_;
              io_gen_atom_.store(io_gen_, std::memory_order_release);
            }
            io_start_cv_.notify_all();
            run_io_steal_loop(i, total_items, bounce, bounce ? kBounceBytes : 0ULL);
            const uint64_t tw0 = pal::monotonic_ns();
            while (io_active_helpers_atom_.load(std::memory_order_acquire) != 0u) {
              if (pal::monotonic_ns() - tw0 >= 250000ULL) {
                std::unique_lock<std::mutex> iolk(io_mu_);
                io_done_cv_.wait(iolk, [&]() { return io_active_helpers_atom_.load(std::memory_order_acquire) == 0u; });
                break;
              }
              std::this_thread::yield();
            }
          }
        }
        EngramHasher::finalize_token_live(s.lmask_ptr(), T, s.num_cols, s.tlive_ptr());

        s.ready_epoch.store(cur_epoch, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(mu_);
        }
        done_cv_.notify_all();
      }

      seen_epoch = cur_epoch;
      {
        std::lock_guard<std::mutex> lk(mu_);
        completed_epoch_ = cur_epoch;
      }
      done_cv_.notify_all();
    }
  }

  bool active_ = false;
  uint32_t pinned_core_id_ = 0;
  uint32_t num_io_threads_ = 8;
  const EngramHasher* hasher_ = nullptr;
  std::vector<EngramLayerSpec> specs_;
  std::unordered_map<uint32_t, size_t> layer_to_slot_;
  std::deque<LayerSlot> slots_;
  EngramRowCache row_cache_;

  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::thread worker_;
  bool stop_ = false;
  std::atomic<bool> stop_atom_{false};
  uint64_t submitted_epoch_ = 0;
  uint64_t worker_target_epoch_ = 0;
  std::atomic<uint64_t> worker_target_atom_{0};
  uint64_t completed_epoch_ = 0;

  std::mutex io_mu_;
  std::condition_variable io_start_cv_;
  std::condition_variable io_done_cv_;
  std::vector<std::thread> io_helpers_;
  bool io_stop_ = false;
  std::atomic<bool> io_stop_atom_{false};
  uint64_t io_gen_ = 0;
  std::atomic<uint64_t> io_gen_atom_{0};
  uint32_t io_active_helpers_ = 0;
  std::atomic<uint32_t> io_active_helpers_atom_{0};
  size_t io_layer_idx_ = 0;
  size_t io_total_items_ = 0;
  std::atomic<size_t> io_next_item_{0};

  std::vector<int32_t> job_tokens_;
  std::vector<int32_t> job_tree_parents_;
  std::vector<int32_t> job_lookback_;
  std::vector<SeqSlice> job_slices_;

  uint64_t total_waits_ = 0;
  uint64_t immediate_ready_count_ = 0;
  double total_wait_us_ = 0.0;
};

}  // namespace loom::blocks

#endif /* LOOM_ENGRAM_PREFETCHER_HPP */
