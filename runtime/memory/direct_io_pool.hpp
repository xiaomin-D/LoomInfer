#ifndef LOOM_MEMORY_DIRECT_IO_POOL_HPP
#define LOOM_MEMORY_DIRECT_IO_POOL_HPP

#include "memory/pal.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace loom::memory {

/*
 * Reusable persistent Direct-I/O worker pool with per-worker 4K-aligned bounce buffers.
 * Uses native futex wakeups where available and avoids per-step thread creation overhead.
 */
class DirectIoThreadPool {
 public:
  using TaskFn = std::function<void(uint32_t worker_id, size_t item_idx, uint8_t* bounce, size_t bounce_cap)>;

  DirectIoThreadPool() = default;
  ~DirectIoThreadPool() { stop(); }

  DirectIoThreadPool(const DirectIoThreadPool&) = delete;
  DirectIoThreadPool& operator=(const DirectIoThreadPool&) = delete;

  void start(uint32_t num_threads, size_t bounce_bytes_per_worker = 64ULL * 1024ULL) {
    stop();
    const uint32_t n = std::clamp<uint32_t>(num_threads, 1u, 32u);
    bounce_cap_ = std::max<size_t>(4096u, (bounce_bytes_per_worker + 4095u) & ~size_t(4095u));
    stop_ = false;
    gen_ = 0;
    cur_batch_.reset();
    wake_seq_.store(0u, std::memory_order_relaxed);
    sleeping_.store(0u, std::memory_order_relaxed);
    bounces_.resize(n, nullptr);
    for (uint32_t i = 0; i < n; ++i) {
      bounces_[i] = pal::alloc_aligned_4k(bounce_cap_);
    }
    workers_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
      workers_.emplace_back(&DirectIoThreadPool::worker_loop, this, i);
    }
  }

  void stop() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        cur_batch_.reset();
        wake_seq_.fetch_add(1u, std::memory_order_release);
      }
      if (pal::has_native_futex()) {
        pal::futex_wake_n(&wake_seq_, static_cast<uint32_t>(workers_.size()) + 16u);
      } else {
        cv_.notify_all();
      }
      for (auto& th : workers_) {
        if (th.joinable()) th.join();
      }
      workers_.clear();
      sleeping_.store(0u, std::memory_order_relaxed);
    }
    for (void* b : bounces_) {
      pal::free_aligned_4k(b);
    }
    bounces_.clear();
    bounce_cap_ = 0;
  }

  bool active() const noexcept { return !workers_.empty(); }
  uint32_t size() const noexcept { return static_cast<uint32_t>(workers_.size()); }

  /* Execute `fn(worker_id, i, bounce, bounce_cap)` for `i in [0, count)` in parallel and wait for completion.
   * Serialized across callers so concurrent invocations never race on `cur_batch_` or `bounces_[0]`. */
  void parallel_for(size_t count, const TaskFn& fn) {
    if (count == 0u || !fn) return;
    std::lock_guard<std::mutex> call_lk(call_mu_);
    if (workers_.empty() || count == 1u) {
      uint8_t* b = bounces_.empty() ? nullptr : static_cast<uint8_t*>(bounces_[0]);
      for (size_t i = 0; i < count; ++i) fn(0u, i, b, b ? bounce_cap_ : 0u);
      return;
    }

    auto batch = std::make_shared<Batch>(&fn, count);
    const uint32_t want = static_cast<uint32_t>(std::min<size_t>(count, workers_.size()));
    uint32_t wake_n = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cur_batch_ = batch;
      ++gen_;
      wake_seq_.fetch_add(1u, std::memory_order_release);
      wake_n = std::min<uint32_t>(want, sleeping_.load(std::memory_order_relaxed));
    }
    if (wake_n > 0u) {
      if (pal::has_native_futex()) {
        pal::futex_wake_n(&wake_seq_, wake_n);
      } else if (wake_n == 1u) {
        cv_.notify_one();
      } else {
        cv_.notify_all();
      }
    }

    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() {
      return batch->remaining.load(std::memory_order_acquire) == 0u &&
             batch->active_workers.load(std::memory_order_acquire) == 0u;
    });
    cur_batch_.reset();
  }

 private:
  struct Batch {
    const TaskFn* fn;
    size_t count;
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> remaining;
    std::atomic<uint32_t> active_workers{0};

    Batch(const TaskFn* fn_in, size_t count_in) : fn(fn_in), count(count_in), remaining(count_in) {}
  };

  void worker_loop(uint32_t wid) {
    auto* bounce = static_cast<uint8_t*>(bounces_[wid]);
    uint64_t seen_gen = 0;
    while (true) {
      std::shared_ptr<Batch> batch;
      if (pal::has_native_futex()) {
        while (true) {
          uint32_t seq_before = 0u;
          {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            if (gen_ > seen_gen && cur_batch_ != nullptr) {
              seen_gen = gen_;
              batch = cur_batch_;
              batch->active_workers.fetch_add(1u, std::memory_order_acq_rel);
              break;
            }
            seq_before = wake_seq_.load(std::memory_order_relaxed);
            sleeping_.fetch_add(1u, std::memory_order_relaxed);
          }
          pal::futex_wait_u32(&wake_seq_, seq_before);
          sleeping_.fetch_sub(1u, std::memory_order_relaxed);
        }
      } else {
        std::unique_lock<std::mutex> lk(mu_);
        if (!stop_ && (gen_ <= seen_gen || cur_batch_ == nullptr)) {
          sleeping_.fetch_add(1u, std::memory_order_relaxed);
          cv_.wait(lk, [&]() { return stop_ || (gen_ > seen_gen && cur_batch_ != nullptr); });
          sleeping_.fetch_sub(1u, std::memory_order_relaxed);
        }
        if (stop_) return;
        seen_gen = gen_;
        batch = cur_batch_;
        batch->active_workers.fetch_add(1u, std::memory_order_acq_rel);
      }

      while (true) {
        const size_t idx = batch->next_idx.fetch_add(1u, std::memory_order_acq_rel);
        if (idx >= batch->count) break;
        (*batch->fn)(wid, idx, bounce, bounce ? bounce_cap_ : 0u);
        batch->remaining.fetch_sub(1u, std::memory_order_acq_rel);
      }
      const uint32_t prev_active = batch->active_workers.fetch_sub(1u, std::memory_order_acq_rel);
      if (prev_active == 1u && batch->remaining.load(std::memory_order_acquire) == 0u) {
        std::lock_guard<std::mutex> lk(mu_);
        done_cv_.notify_all();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::vector<void*> bounces_;
  size_t bounce_cap_ = 0;

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  bool stop_ = false;
  uint64_t gen_ = 0;
  std::atomic<uint32_t> wake_seq_{0};
  std::atomic<uint32_t> sleeping_{0};
  std::shared_ptr<Batch> cur_batch_;
};

}  // namespace loom::memory

#endif /* LOOM_MEMORY_DIRECT_IO_POOL_HPP */
