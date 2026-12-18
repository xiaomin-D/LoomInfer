#include "models/dsv41_flash/dsv41_internal.hpp"
#include "engram/engram_token_map.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace loom {

namespace {

bool is_prime_i64(int64_t n) {
  if (n < 2) return false;
  if (n == 2 || n == 3) return true;
  if ((n % 2) == 0 || (n % 3) == 0) return false;
  for (int64_t i = 5; i * i <= n; i += 6) {
    if ((n % i) == 0 || (n % (i + 2)) == 0) return false;
  }
  return true;
}

int64_t find_next_prime_i64(int64_t start, std::unordered_set<int64_t>& seen) {
  int64_t cand = start + 1;
  while (!is_prime_i64(cand) || seen.count(cand) != 0u) {
    ++cand;
  }
  seen.insert(cand);
  return cand;
}

}  // namespace

bool Dsv41EngramRuntime::init(const std::string& model_dir,
                              const Dsv41Config& cfg,
                              const std::vector<blocks::EngramShardView>& views,
                              uint32_t num_io_threads) {
  shutdown();
  if (cfg.engram_layer_ids.empty() || views.empty()) {
    return true; /* Engram inactive (e.g., --max-layers 1 before layer 1 shard) */
  }

  /* 1. Load or natively build exact compressed tokenizer lookup table (zero Python!).
   *    Order: read-only <model_dir>/.loom_engram_token_map.bin -> ~/.cache/loominfer/engram/<hash>.bin
   *    -> pure C++20 native build from <model_dir>/tokenizer.json (<0.3s) + atomic cache write. */
  engram::TokenMapResult map_res{};
  std::string map_err;
  if (!engram::load_or_build_engram_token_map(model_dir, cfg.vocab_size, cfg.engram_compressed_vocab_size,
                                              map_res, &map_err)) {
    std::fprintf(stderr,
                 "[Loom][DSV4.1][Engram] WARNING: Could not load/build Engram token map (%s); Engram disabled.\n",
                 map_err.c_str());
    return false;
  }
  token_map_ = std::move(map_res.lookup);
  if (map_res.build_ms > 0.0) {
    std::fprintf(stderr,
                 "[Loom][DSV4.1][Engram] Built compressed token map natively in %.1f ms (vocab=%u -> %u, %s)\n",
                 map_res.build_ms, map_res.vocab_size, map_res.compressed_vocab_size, map_res.source_desc.c_str());
  }

  vocab_size_ = static_cast<int32_t>(cfg.vocab_size);
  pad_id_compressed_ =
      (cfg.engram_pad_token_id >= 0 && cfg.engram_pad_token_id < vocab_size_)
          ? token_map_[static_cast<size_t>(cfg.engram_pad_token_id)]
          : 0;
  max_ngram_size_ = cfg.engram_max_ngram_size;
  n_heads_ = cfg.engram_n_heads;
  head_dim_ = cfg.engram_head_dim;
  scale_cols_ = head_dim_ / 32u;
  num_hash_cols_ = cfg.engram_num_hash_cols();

  /* 2. Generate exact primes & offsets matching EngramLayout.from_args(args) in inference_engram.py!
   *    CRITICAL: iterate over ALL configured engram_layer_ids in order so `seen` stays identical! */
  const int64_t mult_bound = std::max<int64_t>(
      1, (std::numeric_limits<int64_t>::max() / cfg.engram_compressed_vocab_size) / 2);

  std::unordered_set<int64_t> seen_primes;
  seen_primes.reserve(cfg.engram_layer_ids.size() * num_hash_cols_ * 2u);

  for (size_t li = 0; li < cfg.engram_layer_ids.size(); ++li) {
    const uint32_t lid = cfg.engram_layer_ids[li];
    Dsv41EngramLayerHash h{};
    h.layer_id = lid;
    h.primes.reserve(num_hash_cols_);
    h.offsets.reserve(num_hash_cols_);

    int64_t off_acc = 0;
    for (uint32_t ng = 2u; ng <= max_ngram_size_; ++ng) {
      int64_t cur = cfg.engram_vocab_size - 1;
      for (uint32_t hd = 0u; hd < n_heads_; ++hd) {
        cur = find_next_prime_i64(cur, seen_primes);
        h.primes.push_back(cur);
        h.offsets.push_back(off_acc);
        off_acc += cur;
      }
    }
    h.total_rows = off_acc;

    if (li < cfg.engram_num_embeddings.size() && h.total_rows != cfg.engram_num_embeddings[li]) {
      std::fprintf(stderr,
                   "[Loom][DSV4.1][Engram] ERROR: Prime sum mismatch on layer %u (%lld != %lld)\n",
                   lid, static_cast<long long>(h.total_rows),
                   static_cast<long long>(cfg.engram_num_embeddings[li]));
      return false;
    }

    /* Exact NumpyPcg64(10007 * layer_id) multipliers (0-based layer_id per inference_engram.py!) */
    blocks::NumpyPcg64 rng(10007ULL * static_cast<uint64_t>(lid));
    h.multipliers.resize(max_ngram_size_);
    for (uint32_t s = 0; s < max_ngram_size_; ++s) {
      h.multipliers[s] = rng.integers_i64(mult_bound) * 2 + 1;
    }

    /* Attach view if this Engram layer's shard is loaded (respects --max-layers!). */
    for (const auto& v : views) {
      if (v.layer_id == lid && v.num_rows > 0) {
        LayerSlot slot{};
        slot.layer_id = lid;
        slot.hash = std::move(h);
        slot.view = v;
        slots_.push_back(std::move(slot));
        break;
      }
    }
  }

  if (slots_.empty()) {
    return true;
  }

  /* 3. Initialize strictly bounded fixed-capacity 4-way LRU hot-row cache for O_DIRECT Engram reads
   *    (0 OS page-cache growth; eliminates repeated NVMe reads on Zipfian n-grams & spec re-verifies!). */
  size_t direct_tables = 0;
  size_t file_tables = 0;
  for (const auto& s : slots_) {
    if (pal::is_valid_file(s.view.direct_fd)) ++direct_tables;
    if (pal::is_valid_file(s.view.direct_fd) || pal::is_valid_file(s.view.fd)) ++file_tables;
  }
  if (file_tables > 0) {
    const uint64_t total_ram = pal::probe_total_host_ram_bytes();
    const int default_cache_mb = blocks::EngramRowCache::recommended_default_mb(total_ram, 256);
    const int cache_mb = std::max<int>(0, runtime::current_tuning_config().engram_cache_mb.value_or(default_cache_mb));
    if (cache_mb > 0) {
      row_cache_.init(static_cast<size_t>(cache_mb) * 1024ULL * 1024ULL,
                      static_cast<size_t>(head_dim_) + static_cast<size_t>(scale_cols_));
    }
  }

  /* 4. Pre-size reusable pooled batch containers & launch persistent parallel NVMe pread() thread pool. */
  batch_pool_.clear();
  batch_pool_.reserve(kEngramBatchPoolSize);
  for (size_t bi = 0; bi < kEngramBatchPoolSize; ++bi) {
    batch_pool_.push_back(make_batch_template());
  }
  cur_batch_.reset();
  active_batch_.reset();
  has_batch_ = false;

  const uint32_t n_thr = std::clamp<uint32_t>(num_io_threads, 1u, 32u);
  stop_ = false;
  stop_atom_.store(false, std::memory_order_relaxed);
  gen_ = 0;
  gen_atom_.store(0u, std::memory_order_relaxed);
  wake_seq_.store(0u, std::memory_order_relaxed);
  sleeping_workers_.store(0u, std::memory_order_relaxed);
  workers_.reserve(n_thr);
  for (uint32_t i = 0; i < n_thr; ++i) {
    workers_.emplace_back(&Dsv41EngramRuntime::worker_loop, this);
  }
  active_ = true;
  std::fprintf(stderr,
               "[Loom][DSV4.1][Engram] Initialized %zu NVMe MXFP8 tables (0 GiB OS page cache, "
               "row_cache=%.1f MiB/%zu entries, %u IO threads, direct_fds=%zu/%zu, comp_vocab=%lld)\n",
               slots_.size(),
               static_cast<double>(row_cache_.memory_bytes()) / (1024.0 * 1024.0),
               row_cache_.capacity_entries(), n_thr, direct_tables, slots_.size(),
               static_cast<long long>(cfg.engram_compressed_vocab_size));
  return true;
}

void Dsv41EngramRuntime::shutdown() {
  if (!workers_.empty()) {
    stop_atom_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      cur_batch_.reset();
      ++gen_;
      gen_atom_.store(gen_, std::memory_order_release);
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
  }
  sleeping_workers_.store(0u, std::memory_order_relaxed);
  has_batch_ = false;
  active_batch_.reset();
  cur_batch_.reset();
  batch_pool_.clear();
  row_cache_.reset();
  slots_.clear();
  token_map_.clear();
  wait_calls_ = 0;
  ready_hits_ = 0;
  total_wait_us_ = 0.0;
  active_ = false;
}

bool Dsv41EngramRuntime::has_layer(uint32_t layer_id) const {
  if (!active_) return false;
  for (const auto& s : slots_) {
    if (s.layer_id == layer_id) return true;
  }
  return false;
}

void Dsv41EngramRuntime::compute_layer_buckets(const Dsv41EngramLayerHash& h,
                                               const int32_t* input_ids,
                                               int32_t num_tokens,
                                               int32_t start_pos,
                                               const std::vector<int32_t>& seq_history,
                                               std::vector<int64_t>& out_buckets) const {
  out_buckets.resize(static_cast<size_t>(num_tokens) * num_hash_cols_);
  for (int32_t t = 0; t < num_tokens; ++t) {
    const int32_t pos = start_pos + t;
    int64_t rolling = 0;
    bool blocked = false;
    int64_t* dst = out_buckets.data() + static_cast<size_t>(t) * num_hash_cols_;

    for (uint32_t shift = 0; shift < max_ngram_size_; ++shift) {
      const int32_t hist_pos = pos - static_cast<int32_t>(shift);
      int32_t raw_tok = -1;
      if (hist_pos < 0) {
        blocked = true;
      } else if (hist_pos >= start_pos) {
        raw_tok = input_ids[hist_pos - start_pos];
      } else if (hist_pos < static_cast<int32_t>(seq_history.size())) {
        raw_tok = seq_history[static_cast<size_t>(hist_pos)];
      } else {
        blocked = true;
      }

      int64_t comp_id = pad_id_compressed_;
      if (!blocked) {
        if (raw_tok >= 0 && raw_tok < vocab_size_) {
          comp_id = static_cast<int64_t>(token_map_[static_cast<size_t>(raw_tok)]);
        } else {
          blocked = true;
          comp_id = pad_id_compressed_;
        }
      }
      const int64_t prod = (blocked ? static_cast<int64_t>(pad_id_compressed_) : comp_id) * h.multipliers[shift];
      rolling = (shift == 0) ? prod : (rolling ^ prod);

      if (shift > 0) {
        const uint32_t col_base = (shift - 1u) * n_heads_;
        for (uint32_t hd = 0; hd < n_heads_; ++hd) {
          const uint32_t col = col_base + hd;
          const int64_t p = h.primes[col];
          int64_t b = rolling % p;
          if (b < 0) b += p;
          dst[col] = b + h.offsets[col];
        }
      }
    }
  }
}

std::shared_ptr<Dsv41EngramRuntime::EngramBatch> Dsv41EngramRuntime::make_batch_template() const {
  auto b = std::make_shared<EngramBatch>();
  const size_t n_slots = slots_.size();
  b->buckets.resize(n_slots);
  b->h_fp8.resize(n_slots);
  b->h_ue8m0.resize(n_slots);
  b->dup_copies.resize(n_slots);
  b->dup_applied.assign(n_slots, 0u);
  b->misses.reserve(kMaxMissListCap);
  b->miss_ops.reserve(kMaxMissListCap * 2u);
  b->miss_parts_rem = std::make_unique<std::atomic<uint8_t>[]>(kMaxMissListCap);
  b->miss_ok_mask = std::make_unique<std::atomic<uint8_t>[]>(kMaxMissListCap);
  for (size_t i = 0; i < kMaxMissListCap; ++i) {
    b->miss_parts_rem[i].store(0u, std::memory_order_relaxed);
    b->miss_ok_mask[i].store(0u, std::memory_order_relaxed);
  }
  b->remaining.store(0u, std::memory_order_relaxed);
  for (size_t s = 0; s < kMaxEngramSlots; ++s) {
    b->slot_remaining[s].store(0u, std::memory_order_relaxed);
  }
  return b;
}

std::shared_ptr<Dsv41EngramRuntime::EngramBatch> Dsv41EngramRuntime::acquire_free_batch() {
  wait_active_batch();
  for (const auto& cand : batch_pool_) {
    if (cand && cand.get() != active_batch_.get() && cand.get() != cur_batch_.get() &&
        cand->active_workers.load(std::memory_order_acquire) == 0u) {
      return cand;
    }
  }
  return make_batch_template();
}

void Dsv41EngramRuntime::wait_active_batch() {
  if (!active_batch_) return;
  const std::shared_ptr<EngramBatch> b = active_batch_;
  auto all_done = [&]() { return b->remaining.load(std::memory_order_acquire) == 0u; };
  if (all_done()) return;
  const uint64_t t0 = pal::monotonic_ns();
  constexpr uint64_t kWaitSpinNs = 150000ULL;
  while (!all_done()) {
    if (pal::monotonic_ns() - t0 >= kWaitSpinNs) {
      std::unique_lock<std::mutex> lk(mu_);
      done_cv_.wait(lk, all_done);
      break;
    }
    std::this_thread::yield();
  }
}

void Dsv41EngramRuntime::worker_loop() {
  /* Per-thread 4KB-aligned scratch buffer for O_DIRECT unbuffered NVMe reads (zero OS page-cache bloat!). */
  constexpr size_t kBounceBytes = 16384ULL;
  uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
  struct BounceGuard {
    uint8_t* ptr;
    ~BounceGuard() { pal::free_aligned_4k(ptr); }
  } bounce_guard{bounce};

  constexpr uint64_t kSpinNs = 200000ULL; /* Short 200 us pause spin -> fast back-to-back wake without stealing CPU MoE cores! */
  uint64_t seen_gen = 0;
  while (true) {
    if (seen_gen > 0u && gen_atom_.load(std::memory_order_acquire) <= seen_gen &&
        !stop_atom_.load(std::memory_order_relaxed)) {
      const uint64_t t_spin0 = pal::monotonic_ns();
      uint32_t sp = 0;
      while (gen_atom_.load(std::memory_order_acquire) <= seen_gen) {
        if (stop_atom_.load(std::memory_order_relaxed)) return;
        if ((sp & 63u) == 63u && pal::monotonic_ns() - t_spin0 >= kSpinNs) break;
#if defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm64__)
        __asm__ volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
        ++sp;
      }
    }

    std::shared_ptr<EngramBatch> acquired_batch;
    if (pal::has_native_futex()) {
      while (true) {
        uint32_t seq_before = 0u;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (stop_) return;
          if (gen_ > seen_gen) {
            seen_gen = gen_;
            acquired_batch = cur_batch_;
            if (acquired_batch) {
              acquired_batch->active_workers.fetch_add(1u, std::memory_order_relaxed);
            }
            break;
          }
          seq_before = wake_seq_.load(std::memory_order_relaxed);
          sleeping_workers_.fetch_add(1u, std::memory_order_relaxed);
        }
        pal::futex_wait_u32(&wake_seq_, seq_before);
        sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
      }
    } else {
      std::unique_lock<std::mutex> lk(mu_);
      if (!stop_ && gen_ <= seen_gen) {
        sleeping_workers_.fetch_add(1u, std::memory_order_relaxed);
        cv_.wait(lk, [&]() { return stop_ || gen_ > seen_gen; });
        sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
      }
      if (stop_) return;
      seen_gen = gen_;
      acquired_batch = cur_batch_;
      if (acquired_batch) {
        acquired_batch->active_workers.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    struct BatchWorkerGuard {
      std::shared_ptr<EngramBatch> batch;
      ~BatchWorkerGuard() {
        if (batch) batch->active_workers.fetch_sub(1u, std::memory_order_release);
      }
    } batch_guard{std::move(acquired_batch)};
    const std::shared_ptr<EngramBatch>& b = batch_guard.batch;
    if (!b || b->items_per_slot == 0) continue;

    const bool miss_mode = b->miss_list_mode;
    const size_t work_total = miss_mode ? b->miss_ops.size() : b->total_items;
    if (work_total == 0) continue;

    if (miss_mode) {
      /* Split single-pread work queue: weight & scale are independent O_DIRECT reads, ordered
       * strictly by slot (all Layer-1 si=0 ops before Layer-14 si=1 ops) -> 2x tail parallelism
       * and zero si=1 NVMe contention during Layer 1's critical window! */
      while (true) {
        const size_t flat = b->next_item.fetch_add(1, std::memory_order_relaxed);
        if (flat >= work_total) break;

        const MissOp op = b->miss_ops[flat];
        const MissItem& mi = b->misses[op.miss_idx];
        const LayerSlot& s = slots_[mi.si];
        const uint64_t urow = static_cast<uint64_t>(mi.row);

        uint8_t ok_bit = 0u;
        if (op.is_scale == 0u) {
          uint8_t* dst_w = b->h_fp8[mi.si].data() + mi.ri * head_dim_;
          const bool ok_w =
              (pal::is_valid_file(s.view.direct_fd) || pal::is_valid_file(s.view.fd)) &&
              pal::pread_direct_unaligned(s.view.direct_fd, s.view.fd, dst_w, head_dim_,
                                          s.view.emb_file_offset + urow * head_dim_,
                                          bounce, bounce ? kBounceBytes : 0ULL);
          bool valid_w = ok_w;
          if (!ok_w) {
            if (s.view.weight_ptr) {
              std::memcpy(dst_w, static_cast<const uint8_t*>(s.view.weight_ptr) + urow * head_dim_, head_dim_);
              valid_w = true;
            } else {
              std::memset(dst_w, 0, head_dim_);
            }
          }
          if (valid_w) ok_bit = 1u;
        } else {
          uint8_t* dst_s = b->h_ue8m0[mi.si].data() + mi.ri * scale_cols_;
          const pal::FileHandle s_direct = pal::is_valid_file(s.view.scale_inv_direct_fd)
                                               ? s.view.scale_inv_direct_fd
                                               : ((s.view.shard_id == s.view.scale_inv_shard_id)
                                                      ? s.view.direct_fd
                                                      : pal::kInvalidFileHandle);
          const pal::FileHandle sfd = pal::is_valid_file(s.view.scale_inv_fd)
                                          ? s.view.scale_inv_fd
                                          : ((s.view.shard_id == s.view.scale_inv_shard_id)
                                                 ? s.view.fd
                                                 : pal::kInvalidFileHandle);
          const bool ok_s =
              (pal::is_valid_file(s_direct) || pal::is_valid_file(sfd)) &&
              pal::pread_direct_unaligned(s_direct, sfd, dst_s, scale_cols_,
                                          s.view.scale_file_offset + urow * scale_cols_,
                                          bounce, bounce ? kBounceBytes : 0ULL);
          bool valid_s = ok_s;
          if (!ok_s) {
            if (s.view.scale_inv_ptr) {
              std::memcpy(dst_s, static_cast<const uint8_t*>(s.view.scale_inv_ptr) + urow * scale_cols_, scale_cols_);
              valid_s = true;
            } else {
              std::memset(dst_s, 0x7Fu, scale_cols_); /* UE8M0 1.0 */
            }
          }
          if (valid_s) ok_bit = 2u;
        }

#ifdef LOOM_ENABLE_TEST_HOOKS
        const auto hook_fn = split_test_hook_.load(std::memory_order_acquire);
        if (hook_fn && op.is_scale != 0u) {
          hook_fn(split_test_hook_ctx_.load(std::memory_order_acquire), op.miss_idx, op.is_scale, 2u);
        }
#endif
        if (ok_bit != 0u) {
          b->miss_ok_mask[op.miss_idx].fetch_or(ok_bit, std::memory_order_release);
        }
#ifdef LOOM_ENABLE_TEST_HOOKS
        if (hook_fn) {
          hook_fn(split_test_hook_ctx_.load(std::memory_order_acquire), op.miss_idx, op.is_scale, 0u);
        }
#endif
        const bool last_part = (b->miss_parts_rem[op.miss_idx].fetch_sub(1u, std::memory_order_acq_rel) == 1u);
#ifdef LOOM_ENABLE_TEST_HOOKS
        if (hook_fn) {
          hook_fn(split_test_hook_ctx_.load(std::memory_order_acquire), op.miss_idx, op.is_scale, 1u);
        }
#endif
        if (last_part) {
          if (b->miss_ok_mask[op.miss_idx].load(std::memory_order_acquire) == 3u && row_cache_.active()) {
            const uint64_t ckey = blocks::EngramRowCache::make_key(static_cast<uint32_t>(mi.si), urow);
            row_cache_.insert_split(ckey,
                                    b->h_fp8[mi.si].data() + mi.ri * head_dim_, head_dim_,
                                    b->h_ue8m0[mi.si].data() + mi.ri * scale_cols_, scale_cols_);
          }
          const bool slot_done =
              (mi.si < kMaxEngramSlots) && (b->slot_remaining[mi.si].fetch_sub(1, std::memory_order_acq_rel) == 1);
          const bool all_done = (b->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1);
          if (slot_done || all_done) {
            std::lock_guard<std::mutex> lk(mu_);
            done_cv_.notify_all();
          }
        }
      }
      continue;
    }

    while (true) {
      const size_t flat = b->next_item.fetch_add(1, std::memory_order_relaxed);
      if (flat >= work_total) break;

      const size_t si = flat / b->items_per_slot;
      const size_t ri = flat - si * b->items_per_slot;
      const int64_t row = b->buckets[si][ri];

      const LayerSlot& s = slots_[si];
      uint8_t* dst_w = b->h_fp8[si].data() + ri * head_dim_;
      uint8_t* dst_s = b->h_ue8m0[si].data() + ri * scale_cols_;

      if (row >= 0 && row < s.view.num_rows) {
        const uint64_t urow = static_cast<uint64_t>(row);
        const uint64_t ckey = blocks::EngramRowCache::make_key(static_cast<uint32_t>(si), urow);
        const bool hit = row_cache_.active() &&
                         row_cache_.lookup_split(ckey, dst_w, head_dim_, dst_s, scale_cols_);
        if (!hit) {
          const bool ok_w =
              (pal::is_valid_file(s.view.direct_fd) || pal::is_valid_file(s.view.fd)) &&
              pal::pread_direct_unaligned(s.view.direct_fd, s.view.fd, dst_w, head_dim_,
                                          s.view.emb_file_offset + urow * head_dim_,
                                          bounce, bounce ? kBounceBytes : 0ULL);
          bool valid_w = ok_w;
          if (!ok_w) {
            if (s.view.weight_ptr) {
              std::memcpy(dst_w, static_cast<const uint8_t*>(s.view.weight_ptr) + urow * head_dim_, head_dim_);
              valid_w = true;
            } else {
              std::memset(dst_w, 0, head_dim_);
            }
          }
          const pal::FileHandle s_direct = pal::is_valid_file(s.view.scale_inv_direct_fd)
                                               ? s.view.scale_inv_direct_fd
                                               : ((s.view.shard_id == s.view.scale_inv_shard_id)
                                                      ? s.view.direct_fd
                                                      : pal::kInvalidFileHandle);
          const pal::FileHandle sfd = pal::is_valid_file(s.view.scale_inv_fd)
                                          ? s.view.scale_inv_fd
                                          : ((s.view.shard_id == s.view.scale_inv_shard_id)
                                                 ? s.view.fd
                                                 : pal::kInvalidFileHandle);
          const bool ok_s =
              (pal::is_valid_file(s_direct) || pal::is_valid_file(sfd)) &&
              pal::pread_direct_unaligned(s_direct, sfd, dst_s, scale_cols_,
                                          s.view.scale_file_offset + urow * scale_cols_,
                                          bounce, bounce ? kBounceBytes : 0ULL);
          bool valid_s = ok_s;
          if (!ok_s) {
            if (s.view.scale_inv_ptr) {
              std::memcpy(dst_s, static_cast<const uint8_t*>(s.view.scale_inv_ptr) + urow * scale_cols_, scale_cols_);
              valid_s = true;
            } else {
              std::memset(dst_s, 0x7Fu, scale_cols_); /* UE8M0 1.0 */
            }
          }
          if (valid_w && valid_s && row_cache_.active()) {
            row_cache_.insert_split(ckey, dst_w, head_dim_, dst_s, scale_cols_);
          }
        }
      } else {
        std::memset(dst_w, 0, head_dim_);
        std::memset(dst_s, 0, scale_cols_);
      }

      const bool slot_done =
          (si < kMaxEngramSlots) && (b->slot_remaining[si].fetch_sub(1, std::memory_order_acq_rel) == 1);
      const bool all_done = (b->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1);
      if (slot_done || all_done) {
        std::lock_guard<std::mutex> lk(mu_);
        done_cv_.notify_all();
      }
    }
  }
}

void Dsv41EngramRuntime::dispatch_prepared_batch(std::shared_ptr<EngramBatch> b) {
  const size_t n_slots = slots_.size();
  b->misses.clear();
  b->miss_ops.clear();
  for (size_t si = 0; si < n_slots; ++si) {
    b->dup_copies[si].clear();
    b->dup_applied[si] = 0u;
  }

  size_t work_items = 0;
  /* For small decode/verify batches (total_items <= 512), probe the fixed-cap hot-row cache inline,
   * deduplicate identical (slot, row) misses, and emit independent weight+scale single-pread ops
   * strictly ordered by slot (all Layer-1 si=0 ops before Layer-14 si=1 ops)! */
  if (row_cache_.active() && b->total_items <= kMaxMissListCap) {
    b->miss_list_mode = true;
    constexpr size_t kDedupCap = 1024u;
    constexpr size_t kDedupMask = kDedupCap - 1u;
    int64_t dedup_row[kDedupCap];
    size_t dedup_ri[kDedupCap];
    for (size_t si = 0; si < n_slots; ++si) {
      const LayerSlot& s = slots_[si];
      const int64_t* bkts = b->buckets[si].data();
      uint8_t* fp8_base = b->h_fp8[si].data();
      uint8_t* sc_base = b->h_ue8m0[si].data();
      size_t slot_misses = 0;
      std::fill_n(dedup_row, kDedupCap, -1LL);

      for (size_t ri = 0; ri < b->items_per_slot; ++ri) {
        const int64_t row = bkts[ri];
        uint8_t* dst_w = fp8_base + ri * head_dim_;
        uint8_t* dst_s = sc_base + ri * scale_cols_;
        if (row < 0 || row >= s.view.num_rows) {
          std::memset(dst_w, 0, head_dim_);
          std::memset(dst_s, 0, scale_cols_);
          continue;
        }
        const uint64_t ckey =
            blocks::EngramRowCache::make_key(static_cast<uint32_t>(si), static_cast<uint64_t>(row));
        if (row_cache_.lookup_split(ckey, dst_w, head_dim_, dst_s, scale_cols_)) {
          continue;
        }
        size_t pos = static_cast<size_t>((static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ULL) >> 54) & kDedupMask;
        bool is_dup = false;
        while (dedup_row[pos] != -1LL) {
          if (dedup_row[pos] == row) {
            b->dup_copies[si].push_back({dedup_ri[pos], ri});
            is_dup = true;
            break;
          }
          pos = (pos + 1u) & kDedupMask;
        }
        if (!is_dup) {
          dedup_row[pos] = row;
          dedup_ri[pos] = ri;
          const uint32_t midx = static_cast<uint32_t>(b->misses.size());
          b->misses.push_back({static_cast<uint32_t>(si), ri, row});
          b->miss_parts_rem[midx].store(2u, std::memory_order_relaxed);
          b->miss_ok_mask[midx].store(0u, std::memory_order_relaxed);
          b->miss_ops.push_back({midx, 0u});
          b->miss_ops.push_back({midx, 1u});
          ++slot_misses;
        }
      }
      if (si < kMaxEngramSlots) {
        b->slot_remaining[si].store(slot_misses, std::memory_order_release);
      }
    }
    for (size_t s = n_slots; s < kMaxEngramSlots; ++s) {
      b->slot_remaining[s].store(0u, std::memory_order_release);
    }
    b->next_item.store(0u, std::memory_order_relaxed);
    b->remaining.store(b->misses.size(), std::memory_order_release);
    last_batch_misses_ = b->misses.size();
    active_batch_ = b;
    has_batch_ = true;
    if (b->misses.empty()) {
      return; /* 100% cache hit: zero worker wakeup, zero NVMe I/O! */
    }
    work_items = b->miss_ops.size();
  } else {
    b->miss_list_mode = false;
    for (size_t s = 0; s < kMaxEngramSlots; ++s) {
      b->slot_remaining[s].store((s < n_slots) ? b->items_per_slot : 0u, std::memory_order_release);
    }
    b->next_item.store(0u, std::memory_order_relaxed);
    b->remaining.store(b->total_items, std::memory_order_release);
    last_batch_misses_ = b->total_items;
    active_batch_ = b;
    has_batch_ = true;
    if (b->total_items == 0u) {
      return;
    }
    work_items = b->total_items;
  }

  const uint32_t want_workers =
      static_cast<uint32_t>(std::min<size_t>(work_items, workers_.size()));
  uint32_t wake_n = 0u;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cur_batch_ = std::move(b);
    ++gen_;
    gen_atom_.store(gen_, std::memory_order_release);
    wake_seq_.fetch_add(1u, std::memory_order_release);
    const uint32_t sleeping = sleeping_workers_.load(std::memory_order_relaxed);
    wake_n = std::min<uint32_t>(want_workers, sleeping);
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
}

void Dsv41EngramRuntime::prefetch_async(const int32_t* input_ids,
                                        int32_t num_tokens,
                                        int32_t start_pos,
                                        const std::vector<int32_t>& seq_history) {
  if (!active_ || num_tokens <= 0 || slots_.empty()) return;

  std::shared_ptr<EngramBatch> b = acquire_free_batch();
  const size_t n_slots = slots_.size();
  const size_t items_per_slot = static_cast<size_t>(num_tokens) * num_hash_cols_;
  b->items_per_slot = items_per_slot;
  b->total_items = n_slots * items_per_slot;
  for (size_t si = 0; si < n_slots; ++si) {
    compute_layer_buckets(slots_[si].hash, input_ids, num_tokens, start_pos, seq_history, b->buckets[si]);
    b->h_fp8[si].resize(items_per_slot * head_dim_);
    b->h_ue8m0[si].resize(items_per_slot * scale_cols_);
  }
  dispatch_prepared_batch(std::move(b));
}

void Dsv41EngramRuntime::prefetch_async_batched(
    const int32_t* input_ids,
    const int32_t* start_pos,
    const std::vector<const std::vector<int32_t>*>& seq_histories) {
  const size_t B = seq_histories.size();
  if (!active_ || B == 0 || !input_ids || !start_pos || slots_.empty()) return;

  std::shared_ptr<EngramBatch> b = acquire_free_batch();
  const size_t n_slots = slots_.size();
  const size_t items_per_slot = B * num_hash_cols_;
  b->items_per_slot = items_per_slot;
  b->total_items = n_slots * items_per_slot;
  std::vector<int64_t> tmp_row;
  tmp_row.reserve(num_hash_cols_);
  static const std::vector<int32_t> kEmptyHist;
  for (size_t si = 0; si < n_slots; ++si) {
    b->buckets[si].resize(items_per_slot);
    for (size_t b_idx = 0; b_idx < B; ++b_idx) {
      const std::vector<int32_t>& hist = seq_histories[b_idx] ? *seq_histories[b_idx] : kEmptyHist;
      compute_layer_buckets(slots_[si].hash, &input_ids[b_idx], 1, start_pos[b_idx], hist, tmp_row);
      std::memcpy(b->buckets[si].data() + b_idx * num_hash_cols_, tmp_row.data(),
                  num_hash_cols_ * sizeof(int64_t));
    }
    b->h_fp8[si].resize(items_per_slot * head_dim_);
    b->h_ue8m0[si].resize(items_per_slot * scale_cols_);
  }
  dispatch_prepared_batch(std::move(b));
}

bool Dsv41EngramRuntime::wait_layer(uint32_t layer_id, const uint8_t*& out_fp8, const uint8_t*& out_ue8m0) {
  out_fp8 = nullptr;
  out_ue8m0 = nullptr;
  if (!active_ || !has_batch_ || !active_batch_) return false;
  size_t target_si = slots_.size();
  for (size_t si = 0; si < slots_.size(); ++si) {
    if (slots_[si].layer_id == layer_id) {
      target_si = si;
      break;
    }
  }
  if (target_si >= slots_.size()) return false;

  const std::shared_ptr<EngramBatch>& b = active_batch_;
  auto is_ready = [&]() {
    return (target_si < kMaxEngramSlots)
               ? (b->slot_remaining[target_si].load(std::memory_order_acquire) == 0u)
               : (b->remaining.load(std::memory_order_acquire) == 0u);
  };
  ++wait_calls_;
  if (is_ready()) {
    ++ready_hits_;
  } else {
    const uint64_t t0 = pal::monotonic_ns();
    constexpr uint64_t kWaitSpinNs = 200000ULL; /* Spin 200 us before falling back to cv wait. */
    while (!is_ready()) {
      if (pal::monotonic_ns() - t0 >= kWaitSpinNs) {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, is_ready);
        break;
      }
      std::this_thread::yield();
    }
    total_wait_us_ += static_cast<double>(pal::monotonic_ns() - t0) / 1e3;
  }

  if (!b->dup_applied[target_si] && !b->dup_copies[target_si].empty()) {
    uint8_t* fp8_base = b->h_fp8[target_si].data();
    uint8_t* sc_base = b->h_ue8m0[target_si].data();
    for (const auto& dc : b->dup_copies[target_si]) {
      std::memcpy(fp8_base + dc.dst_ri * head_dim_, fp8_base + dc.src_ri * head_dim_, head_dim_);
      std::memcpy(sc_base + dc.dst_ri * scale_cols_, sc_base + dc.src_ri * scale_cols_, scale_cols_);
    }
    b->dup_applied[target_si] = 1u;
  }

  out_fp8 = b->h_fp8[target_si].data();
  out_ue8m0 = b->h_ue8m0[target_si].data();
  return true;
}

}  // namespace loom
