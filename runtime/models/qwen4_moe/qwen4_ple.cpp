#include "models/qwen4_moe/qwen4_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace loom {

Qwen4PleWeights::~Qwen4PleWeights() {
  if (!io_workers.empty()) {
    io_stop_atom.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(io_mu);
      io_stop = true;
      ++io_gen;
      io_state_atom.store(io_gen << 16, std::memory_order_release);
    }
    io_cv.notify_all();
    for (auto& th : io_workers) {
      if (th.joinable()) th.join();
    }
    io_workers.clear();
  }
  for (auto& reg : owned_l2_mmaps) {
    pal::munmap_readonly(reg);
  }
  owned_l2_mmaps.clear();
  for (pal::FileHandle fd : owned_direct_fds) {
    pal::close_file(fd);
  }
  owned_direct_fds.clear();
  for (uint8_t* p : bounce_bufs) {
    pal::free_aligned_4k(p);
  }
  bounce_bufs.clear();
}

void Qwen4PleWeights::init_row_cache(size_t cache_mb, size_t head_dim_bytes) {
  row_cache_stride = head_dim_bytes;
  row_cache.reset();
  if (l2_ram_resident || cache_mb == 0 || head_dim_bytes == 0) return;
  row_cache.init(cache_mb * 1024ULL * 1024ULL, head_dim_bytes);
}

void Qwen4PleWeights::start_io_pool() {
  if (!io_workers.empty() || l2_ram_resident) return;
  io_workers.reserve(kNumBounceSlots);
  for (uint32_t tid = 0; tid < kNumBounceSlots; ++tid) {
    io_workers.emplace_back([this]() {
      uint64_t seen_gen = 0;
      constexpr uint64_t kSpinNs = 2500000ULL; /* Spin 2.5 ms between steps -> ~2 us wakeup, 0 idle CPU! */
      while (true) {
        uint64_t st = io_state_atom.load(std::memory_order_acquire);
        if ((st >> 16) == seen_gen) {
          const uint64_t t_spin0 = pal::monotonic_ns();
          while (((st = io_state_atom.load(std::memory_order_acquire)) >> 16) == seen_gen) {
            if (io_stop_atom.load(std::memory_order_relaxed)) return;
            if (pal::monotonic_ns() - t_spin0 >= kSpinNs) break;
            std::this_thread::yield();
          }
        }
        if ((st >> 16) == seen_gen) {
          std::unique_lock<std::mutex> lk(io_mu);
          io_cv.wait(lk, [&]() { return io_gen != seen_gen || io_stop; });
          if (io_stop) return;
          st = io_state_atom.load(std::memory_order_acquire);
        }
        if (io_stop_atom.load(std::memory_order_acquire)) return;
        const uint64_t target_gen = st >> 16;
        if (target_gen == seen_gen) continue;
        uint32_t slot = 0;
        bool claimed = false;
        while ((st >> 16) == target_gen && (st & 0xFFFFu) > 0u) {
          if (io_state_atom.compare_exchange_weak(st, st - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
            slot = static_cast<uint32_t>((st & 0xFFFFu) - 1u);
            claimed = true;
            break;
          }
        }
        seen_gen = target_gen;
        if (!claimed) continue;
        if (auto& job = io_jobs[target_gen & 3u]) job(slot);
        if (io_pending_atom.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
          std::lock_guard<std::mutex> lk(io_mu);
          io_pending = 0u;
          io_done_cv.notify_one();
        }
      }
    });
  }
}

void Qwen4PleWeights::start_parallel_io_async(uint32_t num_workers_req, const std::function<void(uint32_t)>& fn) const {
  const uint32_t nw = std::min<uint32_t>(num_workers_req, static_cast<uint32_t>(io_workers.size()));
  if (nw == 0u || io_workers.empty()) {
    if (num_workers_req > 0u) fn(0u);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(io_mu);
    ++io_gen;
    io_jobs[io_gen & 3u] = fn;
    io_pending = nw;
    io_pending_atom.store(nw, std::memory_order_release);
    io_state_atom.store((io_gen << 16) | static_cast<uint64_t>(nw), std::memory_order_release);
  }
  io_cv.notify_all();
}

void Qwen4PleWeights::wait_parallel_io() const {
  if (!io_workers.empty()) {
    if (io_pending_atom.load(std::memory_order_acquire) != 0u) {
      const uint64_t t_spin0 = pal::monotonic_ns();
      while (io_pending_atom.load(std::memory_order_acquire) != 0u) {
        if (pal::monotonic_ns() - t_spin0 >= 2500000ULL) {
          std::unique_lock<std::mutex> lk(io_mu);
          io_done_cv.wait(lk, [&]() { return io_pending_atom.load(std::memory_order_acquire) == 0u; });
          break;
        }
        std::this_thread::yield();
      }
    }
    io_jobs[io_gen & 3u] = nullptr;
  }
  /* Commit newly fetched exact FP8 rows into the lossless 4-way LRU RAM cache & fill intra-batch duplicates. */
  if (row_cache.active() && pending_dst != nullptr &&
      (!pending_ok_ptr || pending_ok_ptr->load(std::memory_order_relaxed))) {
    const size_t rb = row_cache_stride;
    for (const auto& kv : pending_misses) {
      const size_t idx = kv.first;
      const int64_t g_row = kv.second;
      const uint64_t ckey = blocks::EngramRowCache::make_key(0u, static_cast<uint64_t>(g_row));
      row_cache.insert(ckey, pending_dst + idx * rb);
    }
    for (const auto& dp : pending_dups) {
      std::memcpy(pending_dst + dp.second * rb, pending_dst + dp.first * rb, rb);
    }
  }
  pending_misses.clear();
  pending_dups.clear();
  pending_dst = nullptr;
  pending_ok_ptr = nullptr;
}

uint8_t* Qwen4FlashModel::ensure_host_ple_buf(size_t bytes) {
  if (bytes == 0) return nullptr;
  if (!unified_memory_) {
    if (bytes > host_ple_pinned_cap_) {
      if (host_ple_pinned_) {
        loom_cuda_host_free(host_ple_pinned_);
        host_ple_pinned_ = nullptr;
        host_ple_pinned_cap_ = 0;
      }
      const size_t alloc_b = std::max<size_t>(bytes, 1024ULL * 1024ULL);
      void* p = nullptr;
      if (loom_cuda_host_alloc(&p, alloc_b) == 0 && p) {
        host_ple_pinned_ = static_cast<uint8_t*>(p);
        host_ple_pinned_cap_ = alloc_b;
        return host_ple_pinned_;
      }
    }
    if (host_ple_pinned_) return host_ple_pinned_;
  }
  if (host_ple_fp8_.size() < bytes) host_ple_fp8_.resize(bytes);
  return host_ple_fp8_.data();
}

void Qwen4PleWeights::run_parallel_io(uint32_t num_workers_req, const std::function<void(uint32_t)>& fn) const {
  start_parallel_io_async(num_workers_req, fn);
  wait_parallel_io();
}

void Qwen4FlashModel::compute_ple_ngram_rows(const Qwen4PleWeights& ple,
                                             std::vector<int32_t>& prev_tokens,
                                             const int32_t* input_ids,
                                             int32_t num_tokens,
                                             std::vector<int64_t>& out_rows) const {
  const int32_t ctx_len = static_cast<int32_t>(cfg_.ngram_size - 1u);
  const int32_t ngram_size = static_cast<int32_t>(cfg_.ngram_size);
  const int32_t h_per_ng = static_cast<int32_t>(cfg_.heads_per_ngram);
  const int32_t n_heads = static_cast<int32_t>(cfg_.ple_num_heads());
  const int64_t eos = static_cast<int64_t>(cfg_.eos_token_id);

  if (static_cast<int32_t>(prev_tokens.size()) != ctx_len) {
    prev_tokens.assign(static_cast<size_t>(ctx_len), cfg_.eos_token_id);
  }

  const int32_t hist_len = ctx_len + num_tokens;
  std::vector<int64_t> hist(static_cast<size_t>(hist_len));
  for (int32_t i = 0; i < ctx_len; ++i) {
    hist[static_cast<size_t>(i)] = static_cast<int64_t>(prev_tokens[static_cast<size_t>(i)]);
  }
  for (int32_t i = 0; i < num_tokens; ++i) {
    hist[static_cast<size_t>(ctx_len + i)] = static_cast<int64_t>(input_ids[i]);
  }

  for (int32_t i = 0; i < ctx_len; ++i) {
    prev_tokens[static_cast<size_t>(i)] = static_cast<int32_t>(hist[static_cast<size_t>(hist_len - ctx_len + i)]);
  }

  std::vector<int32_t> pos_in_seg(static_cast<size_t>(hist_len));
  int32_t prev_eos_inc = -1;
  for (int32_t i = 0; i < hist_len; ++i) {
    const int32_t prev_eos = prev_eos_inc;
    const int32_t seg_start = prev_eos + 1;
    pos_in_seg[static_cast<size_t>(i)] = i - seg_start;
    if (hist[static_cast<size_t>(i)] == eos) {
      prev_eos_inc = i;
    }
  }

  auto shifted_at = [&](int32_t i, int32_t shift) -> int64_t {
    if (shift == 0) return hist[static_cast<size_t>(i)];
    if (pos_in_seg[static_cast<size_t>(i)] >= shift && i >= shift) {
      return hist[static_cast<size_t>(i - shift)];
    }
    return eos;
  };

  out_rows.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(n_heads));
  for (int32_t t = 0; t < num_tokens; ++t) {
    const int32_t hi = ctx_len + t;
    int64_t* dst = out_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(n_heads);

    for (int32_t ng = 2; ng <= ngram_size; ++ng) {
      const int32_t start_h = (ng - 2) * h_per_ng;
      uint64_t mixed_u = static_cast<uint64_t>(shifted_at(hi, 0)) *
                         static_cast<uint64_t>(ple.layer_multipliers[0]);
      for (int32_t pos = 1; pos < ng; ++pos) {
        const uint64_t term = static_cast<uint64_t>(shifted_at(hi, pos)) *
                              static_cast<uint64_t>(ple.layer_multipliers[static_cast<size_t>(pos)]);
        mixed_u ^= term;
      }
      const int64_t mixed = static_cast<int64_t>(mixed_u);

      for (int32_t h = 0; h < h_per_ng; ++h) {
        const size_t gh = static_cast<size_t>(start_h + h);
        const int64_t v = ple.ngram_heads_vocab_sizes[gh];
        const int64_t off = ple.ngram_heads_offsets[gh];
        int64_t r = mixed % v;
        if (r < 0) r += v;
        dst[gh] = r + off;
      }
    }
  }
}

bool Qwen4FlashModel::gather_ple_fp8_l2(const Qwen4PleWeights& ple,
                                        const int64_t* rows,
                                        size_t num_lookups,
                                        uint8_t* dst_fp8) const {
  const int64_t row_bytes = static_cast<int64_t>(cfg_.ple_head_dim());
  if (num_lookups == 0 || ple.shards.empty()) return true;
  const int64_t stride0 = ple.shards[0].num_rows;
  for (size_t idx = 0; idx < num_lookups; ++idx) {
    const int64_t g_row = rows[idx];
    uint8_t* dst = dst_fp8 + idx * static_cast<size_t>(row_bytes);
    if (g_row < 0 || g_row >= ple.total_rows) {
      std::memset(dst, 0, static_cast<size_t>(row_bytes));
      continue;
    }
    size_t sid = 0;
    if (stride0 > 0) {
      const size_t guess = static_cast<size_t>(g_row / stride0);
      if (guess < ple.shards.size() &&
          g_row >= ple.shards[guess].start_row &&
          g_row < ple.shards[guess].start_row + ple.shards[guess].num_rows) {
        sid = guess;
      } else {
        auto it = std::upper_bound(
            ple.shards.begin(), ple.shards.end(), g_row,
            [](int64_t r, const Qwen4PleShardSlice& s) { return r < s.start_row; });
        if (it == ple.shards.begin()) return false;
        --it;
        sid = static_cast<size_t>(it - ple.shards.begin());
      }
    }
    const auto& sh = ple.shards[sid];
    if (!sh.ram_ptr) return false;
    const int64_t local_row = g_row - sh.start_row;
    std::memcpy(dst, sh.ram_ptr + static_cast<size_t>(local_row) * static_cast<size_t>(row_bytes),
                static_cast<size_t>(row_bytes));
  }
  return true;
}

void Qwen4FlashModel::start_ple_pread_async(const Qwen4PleWeights& ple,
                                            const int64_t* rows,
                                            size_t num_lookups,
                                            uint8_t* dst_fp8,
                                            std::atomic<bool>& ok_flag) const {
  const int64_t row_bytes = static_cast<int64_t>(cfg_.ple_head_dim());
  ok_flag.store(true, std::memory_order_relaxed);
  if (num_lookups == 0 || ple.shards.empty()) return;

  if (ple.l2_ram_resident) {
    const bool ok = gather_ple_fp8_l2(ple, rows, num_lookups, dst_fp8);
    if (!ok) ok_flag.store(false, std::memory_order_relaxed);
    return;
  }

  const uint32_t nw = static_cast<uint32_t>(ple.io_workers.size());
  ple.pending_misses.clear();
  ple.pending_dups.clear();
  ple.pending_dst = nullptr;
  ple.pending_ok_ptr = nullptr;

  auto read_one_row = [&ple, row_bytes](int64_t g_row, uint8_t* dst, uint32_t tid) -> bool {
    size_t sid = 0;
    const int64_t stride0 = ple.shards[0].num_rows;
    if (stride0 > 0) {
      const size_t guess = static_cast<size_t>(g_row / stride0);
      if (guess < ple.shards.size() &&
          g_row >= ple.shards[guess].start_row &&
          g_row < ple.shards[guess].start_row + ple.shards[guess].num_rows) {
        sid = guess;
      } else {
        auto it = std::upper_bound(
            ple.shards.begin(), ple.shards.end(), g_row,
            [](int64_t r, const Qwen4PleShardSlice& s) { return r < s.start_row; });
        if (it == ple.shards.begin()) return false;
        --it;
        sid = static_cast<size_t>(it - ple.shards.begin());
      }
    }
    const auto& sh = ple.shards[sid];
    const int64_t local_row = g_row - sh.start_row;
    const uint64_t off = sh.file_offset + static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_bytes);
    uint8_t* bounce = ple.bounce_bufs[tid % ple.bounce_bufs.size()];
    return pal::pread_direct_unaligned(sh.direct_fd, sh.fallback_fd, dst,
                                       static_cast<size_t>(row_bytes), off,
                                       bounce, Qwen4PleWeights::kBounceBytes);
  };

  if (ple.row_cache.active() && static_cast<size_t>(row_bytes) == ple.row_cache_stride) {
    const size_t rb = static_cast<size_t>(row_bytes);
    ple.pending_misses.reserve(num_lookups);
    const bool do_dedup = (num_lookups <= 512u);
    constexpr size_t kDedupCap = 1024u;
    constexpr size_t kDedupMask = kDedupCap - 1u;
    int64_t dedup_row[kDedupCap];
    size_t dedup_idx[kDedupCap];
    if (do_dedup) std::fill_n(dedup_row, kDedupCap, -1LL);

    for (size_t idx = 0; idx < num_lookups; ++idx) {
      const int64_t g_row = rows[idx];
      uint8_t* dst = dst_fp8 + idx * rb;
      if (g_row < 0 || g_row >= ple.total_rows) {
        std::memset(dst, 0, rb);
        continue;
      }
      ++ple.cache_lookups;
      const uint64_t ckey = blocks::EngramRowCache::make_key(0u, static_cast<uint64_t>(g_row));
      if (ple.row_cache.lookup(ckey, dst)) {
        ++ple.cache_hits;
      } else if (do_dedup) {
        size_t pos = static_cast<size_t>((static_cast<uint64_t>(g_row) * 0x9E3779B97F4A7C15ULL) >> 54) & kDedupMask;
        bool is_dup = false;
        while (dedup_row[pos] != -1LL) {
          if (dedup_row[pos] == g_row) {
            ple.pending_dups.emplace_back(dedup_idx[pos], idx);
            is_dup = true;
            break;
          }
          pos = (pos + 1u) & kDedupMask;
        }
        if (!is_dup) {
          dedup_row[pos] = g_row;
          dedup_idx[pos] = idx;
          ple.pending_misses.emplace_back(idx, g_row);
        }
      } else {
        ple.pending_misses.emplace_back(idx, g_row);
      }
    }
    if (ple.pending_misses.empty()) return; /* 100% RAM cache hit -> 0 NVMe I/O & 0 thread wakeup! */
    ple.pending_dst = dst_fp8;
    ple.pending_ok_ptr = &ok_flag;
    const size_t n_miss = ple.pending_misses.size();
    const uint32_t max_w = (n_miss <= 16u) ? std::min<uint32_t>(nw, 8u) : nw;
    const uint32_t stride_w = std::max<uint32_t>(1u, std::min<uint32_t>(static_cast<uint32_t>(n_miss), max_w));
    ple.start_parallel_io_async(stride_w, [&ple, n_miss, dst_fp8, row_bytes, stride_w, &ok_flag, read_one_row](uint32_t tid) {
      for (size_t m = tid; m < n_miss; m += stride_w) {
        const size_t idx = ple.pending_misses[m].first;
        const int64_t g_row = ple.pending_misses[m].second;
        if (!read_one_row(g_row, dst_fp8 + idx * static_cast<size_t>(row_bytes), tid)) {
          ok_flag.store(false, std::memory_order_relaxed);
          return;
        }
      }
    });
    return;
  }

  const uint32_t stride_w = std::max<uint32_t>(1u, nw);
  ple.start_parallel_io_async(nw, [&ple, rows, num_lookups, dst_fp8, row_bytes, stride_w, &ok_flag, read_one_row](uint32_t tid) {
    for (size_t idx = tid; idx < num_lookups; idx += stride_w) {
      const int64_t g_row = rows[idx];
      uint8_t* dst = dst_fp8 + idx * static_cast<size_t>(row_bytes);
      if (g_row < 0 || g_row >= ple.total_rows) {
        std::memset(dst, 0, static_cast<size_t>(row_bytes));
        continue;
      }
      if (!read_one_row(g_row, dst, tid)) {
        ok_flag.store(false, std::memory_order_relaxed);
        return;
      }
    }
  });
}

bool Qwen4FlashModel::pread_ple_fp8_rows(const Qwen4PleWeights& ple,
                                         const std::vector<int64_t>& rows,
                                         uint8_t* dst_fp8) const {
  const uint64_t t0 = pal::monotonic_ns();
  const size_t n_lookups = rows.size();
  if (n_lookups == 0 || ple.shards.empty()) return true;

  bool ok_val = true;
  if (ple.l2_ram_resident) {
    ok_val = gather_ple_fp8_l2(ple, rows.data(), n_lookups, dst_fp8);
  } else {
    std::atomic<bool> ok{true};
    start_ple_pread_async(ple, rows.data(), n_lookups, dst_fp8, ok);
    ple.wait_parallel_io();
    ok_val = ok.load(std::memory_order_relaxed);
  }

  const uint64_t dt_ns = pal::monotonic_ns() - t0;
  ++ple_pread_calls_;
  ple_pread_total_us_ += static_cast<double>(dt_ns) * 1e-3;
  return ok_val;
}

LoomStatus Qwen4FlashModel::prefetch_ple_fp8(const Qwen4PleWeights& ple,
                                             Qwen4SeqState& seq,
                                             const int32_t* host_token_ids,
                                             int32_t T) {
  compute_ple_ngram_rows(ple, seq.ple_prev_tokens, host_token_ids, T, host_ple_rows_);
  const size_t fp8_bytes = static_cast<size_t>(T) * static_cast<size_t>(cfg_.ple_embed_dim);
  uint8_t* hbuf = ensure_host_ple_buf(fp8_bytes);
  if (!hbuf) return LOOM_ERR_OOM_HOST;
  if (!pread_ple_fp8_rows(ple, host_ple_rows_, hbuf)) {
    std::fprintf(stderr, "[Loom][Qwen4][PLE] NVMe pread failed for layer %u\n", ple.layer_idx);
    return LOOM_ERR_IO;
  }
  if (loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, hbuf, fp8_bytes) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_ple_layer(const Qwen4PleWeights& ple,
                                          Qwen4SeqState& seq,
                                          int32_t T,
                                          bool save_verify_gv_norm) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t E_DIM = static_cast<int32_t>(cfg_.ple_embed_dim);
  const size_t fp8_bytes = static_cast<size_t>(T) * static_cast<size_t>(E_DIM);

  /* 1. Dequantize already-staged FP8 rows [T, 2048] with scalar weight_scale -> BF16 (ZERO blit/sync!). */
  if (loom_dev_ple_dequant_fp8_bf16(stream_, scratch_.ple_fp8.ptr, ple.weight_scale,
                                    static_cast<int64_t>(fp8_bytes), scratch_.ple_emb.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 2. key_normed = norm_key(key_proj(emb)), value = value_proj(emb), query_normed = norm_query(h). */
  if (loom_cuda_gemm_bf16(stream_, scratch_.ple_emb.ptr, ple.key_proj.ptr, nullptr,
                          T, HCD, E_DIM, 1.0f, 0.0f, scratch_.ple_k.ptr) != 0 ||
      loom_dev_rmsnorm_plus1_bf16(stream_, scratch_.ple_k.ptr, ple.norm_key.ptr,
                                  T * HC, D, HC, cfg_.rms_norm_eps, scratch_.ple_k_norm.ptr) != 0 ||
      loom_cuda_gemm_bf16(stream_, scratch_.ple_emb.ptr, ple.value_proj.ptr, nullptr,
                          T, D, E_DIM, 1.0f, 0.0f, scratch_.ple_v.ptr) != 0 ||
      loom_dev_rmsnorm_plus1_bf16(stream_, scratch_.h.ptr, ple.norm_query.ptr,
                                  T * HC, D, HC, cfg_.rms_norm_eps, scratch_.ple_q_norm.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 3. Context-aware signed-sqrt sigmoid gate: gv[t, c, d] = sigmoid(sign(g)*sqrt(|g|)) * value[t, d]. */
  if (loom_dev_ple_gate_bf16(stream_, scratch_.ple_k_norm.ptr, scratch_.ple_q_norm.ptr,
                             scratch_.ple_v.ptr, T, HC, D, scratch_.ple_gv.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 4. Dilated causal depthwise conv1d (K=4, dilation=3, SiLU) over norm_conv(gv).
   *    When verifying speculative drafts, write directly into rollback_.ple_gv_norm_save (0 extra copies!). */
  void* gv_norm_dst = (save_verify_gv_norm && rollback_.ple_gv_norm_save.ptr)
                          ? rollback_.ple_gv_norm_save.ptr
                          : scratch_.ple_gv_norm.ptr;
  if (loom_dev_rmsnorm_plus1_bf16(stream_, scratch_.ple_gv.ptr, ple.norm_conv.ptr,
                                  T * HC, D, HC, cfg_.rms_norm_eps, gv_norm_dst) != 0 ||
      loom_dev_causal_conv1d_bf16(stream_, gv_norm_dst, ple.conv1d_w.ptr,
                                  seq.ple_conv_state.ptr, T, HCD,
                                  static_cast<int32_t>(cfg_.ple_conv_kernel_size),
                                  static_cast<int32_t>(cfg_.ple_conv_dilation()),
                                  /*apply_silu=*/1, scratch_.ple_conv_out.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 5. h += gv + conv_out (in-place residual injection into all 4 HC streams). */
  const int64_t hc_elems = static_cast<int64_t>(T) * static_cast<int64_t>(HCD);
  if (loom_cuda_add_bf16(stream_, scratch_.ple_gv.ptr, scratch_.ple_conv_out.ptr,
                         hc_elems, scratch_.ple_gv.ptr) != 0 ||
      loom_cuda_add_bf16(stream_, scratch_.h.ptr, scratch_.ple_gv.ptr,
                         hc_elems, scratch_.h.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

}  // namespace loom
