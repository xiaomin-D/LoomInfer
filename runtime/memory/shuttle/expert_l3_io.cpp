#include "memory/shuttle_pager.hpp"
#include "memory/shuttle/shuttle_io_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace loom::memory {

void ShuttlePager::start_io_workers(uint32_t num_threads) {
  stop_io_workers();
  const uint32_t n = std::clamp<uint32_t>(num_threads, 1u, 32u);
  io_stop_ = false;
  io_stop_atom_.store(false, std::memory_order_release);
  io_wake_seq_.store(0u, std::memory_order_relaxed);
  io_sleeping_count_.store(0u, std::memory_order_relaxed);
  io_bounces_.resize(n, nullptr);
  for (uint32_t i = 0; i < n; ++i) {
    io_bounces_[i] = pal::alloc_aligned_4k(io_bounce_cap_);
  }
  io_workers_.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    io_workers_.emplace_back(&ShuttlePager::io_worker_loop, this, i);
  }
}

void ShuttlePager::stop_io_workers() {
  if (!io_workers_.empty()) {
    io_stop_atom_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(io_mu_);
      io_stop_ = true;
      io_wake_seq_.fetch_add(1u, std::memory_order_release);
    }
    if (pal::has_native_futex()) {
      pal::futex_wake_n(&io_wake_seq_, static_cast<uint32_t>(io_workers_.size()) + 16u);
    } else {
      io_cv_.notify_all();
    }
    for (auto& th : io_workers_) {
      if (th.joinable()) th.join();
    }
    io_workers_.clear();
    io_sleeping_count_.store(0u, std::memory_order_relaxed);
  }
  for (void* b : io_bounces_) {
    pal::free_aligned_4k(b);
  }
  io_bounces_.clear();
  io_cur_batch_.reset();
  io_bg_prefetch_.reset();
  io_batch_active_ = false;
  io_batch_is_prefetch_ = false;
}

void ShuttlePager::publish_and_wake_io_batch(std::shared_ptr<IoBatch> batch, bool* committed_flag) {
  if (!batch) return;
  const size_t work_items =
      batch->direct_chunks.empty() ? batch->jobs.size() : batch->direct_chunks.size();
  const uint32_t want_workers =
      static_cast<uint32_t>(std::min<size_t>(work_items, io_workers_.size()));
  uint32_t wake_n = 0u;
  {
    std::lock_guard<std::mutex> lk(io_mu_);
    io_cur_batch_ = std::move(batch);
    ++io_batch_gen_;
    io_batch_gen_atom_.store(io_batch_gen_, std::memory_order_release);
    io_wake_seq_.fetch_add(1u, std::memory_order_release);
    const uint32_t sleeping = io_sleeping_count_.load(std::memory_order_relaxed);
    wake_n = std::min<uint32_t>(want_workers, sleeping);
  }
  if (committed_flag) *committed_flag = true;
  if (wake_n > 0u) {
    if (pal::has_native_futex()) {
      pal::futex_wake_n(&io_wake_seq_, wake_n);
    } else if (wake_n == 1u) {
      io_cv_.notify_one();
    } else {
      io_cv_.notify_all();
    }
  }
}


bool ShuttlePager::read_l3_expert_into_frame(const blocks::ExpertL3Source& src,
                                             uint8_t* frame_ptr,
                                             uint8_t* bounce_4k,
                                             size_t bounce_cap,
                                             uint64_t* out_reads,
                                             uint64_t* out_slices,
                                             DirectFrameLayout* out_direct_layout) const {
  if (!loader_ || !frame_ptr) return false;
  if (out_direct_layout) out_direct_layout->active = false;

  struct Slice {
    uint32_t sid;
    uint64_t file_off;
    uint64_t nbytes;
    uint64_t rel_dst;
    uint8_t proj_idx; /* 0=gate, 1=up, 2=down */
    uint8_t is_scale; /* 0=weight, 1=scale */
  };
  Slice slices[6];
  size_t n_slices = 0;
  auto push_proj = [&](const blocks::ExpertProjL3& p, uint8_t pidx) {
    if (!p.present) return true;
    if (p.w_bytes > 0) slices[n_slices++] = {p.w_shard_id, p.w_file_offset, p.w_bytes, p.rel_weight_offset, pidx, 0u};
    if (p.quant_format == blocks::ExpertQuantFormat::kInt4G128 &&
        p.raw_scale_dtype != blocks::SafetensorDType::kBF16) {
      if (!loader_->read_int4_scales_as_bf16(p.s_shard_id, p.s_file_offset, p.s_bytes, p.raw_scale_dtype,
                                              frame_ptr + p.rel_scale_offset, bounce_4k, bounce_cap)) return false;
      if (out_reads) ++*out_reads;
      if (out_slices) ++*out_slices;
    } else if (p.s_bytes > 0) {
      slices[n_slices++] = {p.s_shard_id, p.s_file_offset, p.s_bytes, p.rel_scale_offset, pidx, 1u};
    }
    return true;
  };
  if (!push_proj(src.gate_proj, 0u) || !push_proj(src.up_proj, 1u) || !push_proj(src.down_proj, 2u)) return false;
  if (n_slices == 0) return true;

  /* Insertion sort on <= 6 slices (faster than std::sort & zero GCC -Warray-bounds warnings). */
  for (size_t a = 1; a < n_slices; ++a) {
    const Slice key = slices[a];
    size_t b = a;
    while (b > 0 && (key.sid < slices[b - 1].sid ||
                     (key.sid == slices[b - 1].sid && key.file_off < slices[b - 1].file_off))) {
      slices[b] = slices[b - 1];
      --b;
    }
    slices[b] = key;
  }

  constexpr uint64_t kMaxMergeGap = 65536ULL; /* Coalesce adjacent tensors within 64 KiB -> 6 to 2 syscalls! */
  const size_t aligned_cap = bounce_cap & ~4095ULL;

  /* Fast Zero-Copy Direct-to-Frame O_DIRECT path for large byte-addressed MXFP4 experts (e.g. DSV4.1 17.93 MiB):
   * DMAs coalesced 4K-aligned spans straight into pinned hugepage `frame_ptr` -> 0 bounce memcpy,
   * 0 DDR5 contention with concurrent Zen 5 CPU L2 MoE, and +16% higher NVMe O_DIRECT throughput! */
  if (out_direct_layout && direct_dma_enabled_ &&
      src.quant_format == blocks::ExpertQuantFormat::kMxfp4 &&
      (reinterpret_cast<uintptr_t>(frame_ptr) & 4095u) == 0u) {
    struct Span {
      size_t s_beg;
      size_t s_end;
      uint32_t sid;
      uint64_t al_off;
      uint64_t span_end;
      size_t need_io;
    };
    Span spans[6];
    size_t n_spans = 0;
    uint64_t total_io = 0;
    bool can_direct = true;

    size_t si = 0;
    while (si < n_slices) {
      const uint32_t sid = slices[si].sid;
      if (!pal::is_valid_file(loader_->shard_direct_fd(sid))) {
        can_direct = false;
        break;
      }
      size_t sj = si + 1;
      uint64_t sb = slices[si].file_off;
      uint64_t se = slices[si].file_off + slices[si].nbytes;
      while (sj < n_slices && slices[sj].sid == sid) {
        const uint64_t noff = slices[sj].file_off;
        const uint64_t nend = noff + slices[sj].nbytes;
        const uint64_t gap = (noff > se) ? (noff - se) : 0ULL;
        if (gap <= kMaxMergeGap) {
          se = std::max(se, nend);
          ++sj;
        } else {
          break;
        }
      }
      const uint64_t al_off = sb & ~4095ULL;
      const size_t need_io = static_cast<size_t>(align_up_u64(se, kAlign4K) - al_off);
      total_io += need_io;
      spans[n_spans++] = {si, sj, sid, al_off, se, need_io};
      si = sj;
    }

    if (can_direct && n_spans > 0 && total_io <= expert_frame_stride_) {
      DirectFrameLayout dl{};
      uint64_t dst_cursor = 0;
      bool all_ok = true;
      for (size_t sp = 0; sp < n_spans; ++sp) {
        const auto& s = spans[sp];
        const pal::FileHandle dfd = loader_->shard_direct_fd(s.sid);
        const int64_t done = pal::pread_direct_aligned(dfd, frame_ptr + dst_cursor, s.need_io, s.al_off);
        if (done < 0 || static_cast<size_t>(done) < static_cast<size_t>(s.span_end - s.al_off)) {
          all_ok = false;
          break;
        }
        for (size_t k = s.s_beg; k < s.s_end; ++k) {
          const uint64_t rel = dst_cursor + (slices[k].file_off - s.al_off);
          if (slices[k].is_scale) {
            dl.rel_s[slices[k].proj_idx] = rel;
          } else {
            dl.rel_w[slices[k].proj_idx] = rel;
          }
        }
        dst_cursor += s.need_io;
      }
      if (all_ok) {
        dl.active = true;
        *out_direct_layout = dl;
        if (out_reads) *out_reads += n_spans;
        if (out_slices) *out_slices += n_slices;
        return true;
      }
    }
  }

  uint64_t reads_done = 0;

  size_t i = 0;
  while (i < n_slices) {
    const uint32_t sid = slices[i].sid;
    const pal::FileHandle dfd = loader_->shard_direct_fd(sid);
    const pal::FileHandle bfd = loader_->shard_fd(sid);
    const uint8_t* mm = loader_->shard_mmap_base(sid);

    /* Fast path: mmap resident (e.g., synthetic unit tests or fallback). */
    if (!pal::is_valid_file(dfd) && !pal::is_valid_file(bfd) && mm) {
      std::memcpy(frame_ptr + slices[i].rel_dst, mm + slices[i].file_off, static_cast<size_t>(slices[i].nbytes));
      ++reads_done;
      ++i;
      continue;
    }

    /* Greedily coalesce contiguous / nearby slices on the same shard into one direct bounce read! */
    size_t j = i + 1;
    uint64_t span_begin = slices[i].file_off;
    uint64_t span_end = slices[i].file_off + slices[i].nbytes;
    while (j < n_slices && slices[j].sid == sid) {
      const uint64_t next_off = slices[j].file_off;
      const uint64_t next_end = next_off + slices[j].nbytes;
      const uint64_t gap = (next_off > span_end) ? (next_off - span_end) : 0ULL;
      const uint64_t al_b = span_begin & ~4095ULL;
      const uint64_t al_e = align_up_u64(std::max(span_end, next_end), kAlign4K);
      if (gap <= kMaxMergeGap && bounce_4k && (al_e - al_b) <= aligned_cap) {
        span_end = std::max(span_end, next_end);
        ++j;
      } else {
        break;
      }
    }

    const uint64_t al_off = span_begin & ~4095ULL;
    const size_t need_io = static_cast<size_t>(align_up_u64(span_end, kAlign4K) - al_off);
    const size_t raw_span = static_cast<size_t>(span_end - span_begin);

    if (j > i + 1 && bounce_4k && need_io <= aligned_cap && (pal::is_valid_file(dfd) || pal::is_valid_file(bfd))) {
      bool ok = false;
      uint64_t buf_base_off = al_off;
      if (pal::is_valid_file(dfd)) {
        const int64_t done = pal::pread_direct_aligned(dfd, bounce_4k, need_io, al_off);
        ok = (done >= 0 && static_cast<size_t>(done) >= static_cast<size_t>(span_end - al_off));
      }
      if (!ok && pal::is_valid_file(bfd)) {
        buf_base_off = span_begin;
        ok = pread_exact_fd(bfd, bounce_4k, raw_span, span_begin);
      }
      if (!ok) return false;
      for (size_t k = i; k < j; ++k) {
        const size_t off_in_buf = static_cast<size_t>(slices[k].file_off - buf_base_off);
        std::memcpy(frame_ptr + slices[k].rel_dst, bounce_4k + off_in_buf, static_cast<size_t>(slices[k].nbytes));
      }
      ++reads_done;
      i = j;
      continue;
    }

    /* Single-slice fallback (or oversized slice > bounce_cap). */
    for (size_t k = i; k < j; ++k) {
      if (pal::is_valid_file(dfd) || pal::is_valid_file(bfd)) {
        if (!pal::pread_direct_unaligned(dfd, bfd, frame_ptr + slices[k].rel_dst,
                                         static_cast<size_t>(slices[k].nbytes), slices[k].file_off,
                                         bounce_4k, bounce_cap)) {
          return false;
        }
      } else if (mm) {
        std::memcpy(frame_ptr + slices[k].rel_dst, mm + slices[k].file_off, static_cast<size_t>(slices[k].nbytes));
      } else {
        return false;
      }
      ++reads_done;
    }
    i = j;
  }

  if (out_reads) *out_reads += reads_done;
  if (out_slices) *out_slices += n_slices;

  /* Normalize 16-bit BF16/F16 FP8 block scales in-place to F32 after L3 read (zero extra buffer!). */
  auto normalize_fp8_scales = [&](const blocks::ExpertProjL3& p) {
    if (!p.present || p.quant_format != blocks::ExpertQuantFormat::kFp8Block) return;
    if (p.raw_scale_dtype != blocks::SafetensorDType::kBF16 &&
        p.raw_scale_dtype != blocks::SafetensorDType::kF16) {
      return;
    }
    uint8_t* buf = frame_ptr + p.rel_scale_offset;
    const int64_t n = static_cast<int64_t>(p.s_bytes / 2u);
    auto* dst_f = reinterpret_cast<float*>(buf);
    const auto* src_u = reinterpret_cast<const uint16_t*>(buf);
    if (p.raw_scale_dtype == blocks::SafetensorDType::kBF16) {
      for (int64_t idx = n - 1; idx >= 0; --idx) {
        const uint32_t bits = static_cast<uint32_t>(src_u[idx]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        dst_f[idx] = f;
      }
    } else {
      for (int64_t idx = n - 1; idx >= 0; --idx) {
        const uint16_t h = src_u[idx];
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        float val = 0.0f;
        if (exp == 0u) {
          val = (mant == 0u) ? (sign ? -0.0f : 0.0f) : (sign ? -std::ldexp(static_cast<float>(mant), -24) : std::ldexp(static_cast<float>(mant), -24));
        } else if (exp == 31u) {
          val = sign ? -65504.0f : 65504.0f;
        } else {
          const uint32_t fb = sign | ((exp + 112u) << 23) | (mant << 13);
          std::memcpy(&val, &fb, sizeof(val));
        }
        dst_f[idx] = val;
      }
    }
  };
  normalize_fp8_scales(src.gate_proj);
  normalize_fp8_scales(src.up_proj);
  normalize_fp8_scales(src.down_proj);
  return true;
}

bool ShuttlePager::plan_direct_dma_batch(IoBatch& batch) {
  if (!direct_dma_enabled_ || !loader_ || batch.jobs.empty()) return false;

  constexpr uint64_t kMaxMergeGap = 65536ULL;
  /* Equal ~2.4 MiB sub-chunks gang-read a single 17.93 MiB MXFP4 expert across 8 IO workers
   * (QD=8 for 1 expert, QD=16 for 2+ experts saturating Gen4/Gen5 NVMe!), and order chunks by
   * job_idx=0,1,... so Expert 0 completes first for immediate streaming Zen 5 CPU MoE! */
  constexpr size_t kDirectChunkMaxBytes = 2400ULL * 1024ULL;
  const bool split_subchunks = (batch.jobs.size() < 16u);

  const size_t n_jobs = batch.jobs.size();
  auto& planned_layouts = dma_layouts_scratch_;
  auto& job_chunk_counts = dma_counts_scratch_;
  planned_layouts.assign(n_jobs, DirectFrameLayout{});
  job_chunk_counts.assign(n_jobs, 0u);
  batch.direct_chunks.clear();
  batch.direct_chunks.reserve(n_jobs * 8u);
  auto& planned_chunks = batch.direct_chunks;
  bool direct_ok = false;
  struct DirectChunkRollback {
    std::vector<DirectIoChunk>& chunks;
    bool& ok;
    ~DirectChunkRollback() noexcept {
      if (!ok) chunks.clear();
    }
  } chunk_rollback{planned_chunks, direct_ok};
  uint64_t total_slices = 0;

  for (size_t j = 0; j < n_jobs; ++j) {
    const L3ReadJob& job = batch.jobs[j];
    if (!job.src || job.src->quant_format != blocks::ExpertQuantFormat::kMxfp4) return false;
    if (job.frame_id < 0 || static_cast<size_t>(job.frame_id) >= frame_direct_layout_.size()) return false;
    const uint8_t* cbase = nullptr;
    uint64_t loff = 0;
    uint8_t* frame_ptr = l2_frame_ptr(job.frame_id, cbase, loff);
    if (!frame_ptr || (reinterpret_cast<uintptr_t>(frame_ptr) & 4095u) != 0u) return false;

    struct Slice {
      uint32_t sid;
      uint64_t file_off;
      uint64_t nbytes;
      uint8_t proj_idx;
      uint8_t is_scale;
    };
    Slice slices[6];
    size_t n_slices = 0;
    auto push_proj = [&](const blocks::ExpertProjL3& p, uint8_t pidx) {
      if (!p.present) return;
      if (p.w_bytes > 0) slices[n_slices++] = {p.w_shard_id, p.w_file_offset, p.w_bytes, pidx, 0u};
      if (p.s_bytes > 0) slices[n_slices++] = {p.s_shard_id, p.s_file_offset, p.s_bytes, pidx, 1u};
    };
    push_proj(job.src->gate_proj, 0u);
    push_proj(job.src->up_proj, 1u);
    push_proj(job.src->down_proj, 2u);
    if (n_slices == 0) return false;

    for (size_t a = 1; a < n_slices; ++a) {
      const Slice key = slices[a];
      size_t b = a;
      while (b > 0 && (key.sid < slices[b - 1].sid ||
                       (key.sid == slices[b - 1].sid && key.file_off < slices[b - 1].file_off))) {
        slices[b] = slices[b - 1];
        --b;
      }
      slices[b] = key;
    }

    DirectFrameLayout dl{};
    uint64_t dst_cursor = 0;
    uint32_t chunks_for_job = 0;
    size_t si = 0;
    while (si < n_slices) {
      const uint32_t sid = slices[si].sid;
      const pal::FileHandle dfd = loader_->shard_direct_fd(sid);
      if (!pal::is_valid_file(dfd)) return false;

      size_t sj = si + 1;
      uint64_t sb = slices[si].file_off;
      uint64_t se = slices[si].file_off + slices[si].nbytes;
      while (sj < n_slices && slices[sj].sid == sid) {
        const uint64_t noff = slices[sj].file_off;
        const uint64_t nend = noff + slices[sj].nbytes;
        const uint64_t gap = (noff > se) ? (noff - se) : 0ULL;
        if (gap <= kMaxMergeGap) {
          se = std::max(se, nend);
          ++sj;
        } else {
          break;
        }
      }
      const uint64_t al_off = sb & ~4095ULL;
      const size_t need_io = static_cast<size_t>(align_up_u64(se, kAlign4K) - al_off);
      if (dst_cursor + need_io > expert_frame_stride_) return false;
      const size_t min_valid_span = static_cast<size_t>(se - al_off);

      for (size_t k = si; k < sj; ++k) {
        const uint64_t rel = dst_cursor + (slices[k].file_off - al_off);
        if (slices[k].is_scale) {
          dl.rel_s[slices[k].proj_idx] = rel;
        } else {
          dl.rel_w[slices[k].proj_idx] = rel;
        }
      }

      const size_t n_sub = split_subchunks
                               ? std::max<size_t>(1u, (need_io + kDirectChunkMaxBytes - 1u) / kDirectChunkMaxBytes)
                               : 1u;
      const size_t pages = need_io / kAlign4K;
      size_t page_cur = 0;
      for (size_t c = 0; c < n_sub; ++c) {
        const size_t rem_pages = pages - page_cur;
        const size_t rem_chunks = n_sub - c;
        const size_t c_pages = (rem_pages + rem_chunks - 1u) / rem_chunks;
        const size_t c_off = page_cur * kAlign4K;
        const size_t c_len = c_pages * kAlign4K;
        const size_t c_min_valid =
            (c_off < min_valid_span) ? std::min<size_t>(c_len, min_valid_span - c_off) : 0u;
        if (c_len > 0) {
          DirectIoChunk ch{};
          ch.fd = dfd;
          ch.dst = frame_ptr + dst_cursor + c_off;
          ch.need_io = c_len;
          ch.min_valid = c_min_valid;
          ch.al_off = al_off + c_off;
          ch.job_idx = static_cast<uint32_t>(j);
          planned_chunks.push_back(ch);
          ++chunks_for_job;
        }
        page_cur += c_pages;
      }

      dst_cursor += need_io;
      si = sj;
    }

    if (chunks_for_job == 0) return false;
    dl.active = true;
    planned_layouts[j] = dl;
    job_chunk_counts[j] = chunks_for_job;
    total_slices += n_slices;
  }

  /* Commit planned layouts & handles atomically before waking IO workers (0 data races!). */
  batch.job_chunks_rem = std::make_unique<std::atomic<uint32_t>[]>(n_jobs);
  for (size_t j = 0; j < n_jobs; ++j) {
    const int32_t fid = batch.jobs[j].frame_id;
    frame_direct_layout_[static_cast<size_t>(fid)] = planned_layouts[j];
    batch.jobs[j].handle = build_l2_handle(fid, *batch.jobs[j].src, /*from_l3=*/true);
    batch.job_chunks_rem[j].store(job_chunk_counts[j], std::memory_order_relaxed);
  }
  batch.ready_queue.reserve(n_jobs);
  batch.slices.store(total_slices, std::memory_order_relaxed);
  direct_ok = true;
  return true;
}

void ShuttlePager::io_worker_loop(uint32_t worker_id) {
  auto* bounce = static_cast<uint8_t*>(io_bounces_[worker_id]);
  uint64_t seen_gen = 0;

  /* Short 150 us SMT-friendly pause spin between back-to-back L3 layers -> fast wakeup without
   * stealing Zen 5 AVX-512 cores during Dual-Bus CPU MoE execution! */
  constexpr uint64_t kIoSpinNs = 150000ULL;
  while (true) {
    if (seen_gen > 0 && io_batch_gen_atom_.load(std::memory_order_acquire) <= seen_gen &&
        !io_stop_atom_.load(std::memory_order_relaxed)) {
      const uint64_t t_spin0 = pal::monotonic_ns();
      uint32_t sp = 0;
      while (io_batch_gen_atom_.load(std::memory_order_acquire) <= seen_gen) {
        if (io_stop_atom_.load(std::memory_order_relaxed)) return;
        if ((sp & 63u) == 63u && pal::monotonic_ns() - t_spin0 >= kIoSpinNs) break;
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
#ifdef LOOM_ENABLE_TEST_HOOKS
    if (const auto pre_fn = io_test_before_wait_hook_.load(std::memory_order_acquire)) {
      pre_fn(io_test_hook_ctx_.load(std::memory_order_acquire));
    }
#endif
    std::shared_ptr<IoBatch> batch;
    if (pal::has_native_futex()) {
      while (true) {
        uint32_t seq_before = 0u;
        {
          std::lock_guard<std::mutex> lk(io_mu_);
          if (io_stop_) return;
          if (io_batch_gen_ > seen_gen) {
            seen_gen = io_batch_gen_;
            batch = io_cur_batch_;
            break;
          }
          seq_before = io_wake_seq_.load(std::memory_order_relaxed);
          io_sleeping_count_.fetch_add(1u, std::memory_order_relaxed);
        }
        pal::futex_wait_u32(&io_wake_seq_, seq_before);
        io_sleeping_count_.fetch_sub(1u, std::memory_order_relaxed);
      }
    } else {
      std::unique_lock<std::mutex> lk(io_mu_);
      if (!io_stop_ && io_batch_gen_ <= seen_gen) {
        io_sleeping_count_.fetch_add(1u, std::memory_order_relaxed);
        io_cv_.wait(lk, [&]() { return io_stop_ || io_batch_gen_ > seen_gen; });
        io_sleeping_count_.fetch_sub(1u, std::memory_order_relaxed);
      }
      if (io_stop_) return;
      seen_gen = io_batch_gen_;
      batch = io_cur_batch_;
    }
    if (!batch) continue;

    if (!batch->direct_chunks.empty()) {
      const size_t total = batch->direct_chunks.size();
      while (true) {
        const size_t idx = batch->next_job.fetch_add(1, std::memory_order_acq_rel);
        if (idx >= total) break;
#ifdef LOOM_ENABLE_TEST_HOOKS
        if (const auto job_fn = io_test_on_job_hook_.load(std::memory_order_acquire)) {
          job_fn(io_test_hook_ctx_.load(std::memory_order_acquire));
        }
#endif
        const DirectIoChunk& ch = batch->direct_chunks[idx];
        if (batch->cancelled.load(std::memory_order_acquire)) {
          if (batch->job_failed) batch->job_failed[ch.job_idx].store(1u, std::memory_order_release);
        } else {
          const int64_t done = pal::pread_direct_aligned(ch.fd, ch.dst, ch.need_io, ch.al_off);
          if (done < 0 || static_cast<size_t>(done) < ch.min_valid) {
            if (batch->job_failed) batch->job_failed[ch.job_idx].store(1u, std::memory_order_release);
            batch->failed.store(true, std::memory_order_release);
          } else {
            batch->reads.fetch_add(1, std::memory_order_relaxed);
          }
        }
        if (batch->job_chunks_rem[ch.job_idx].fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
          {
            std::lock_guard<std::mutex> lk(io_mu_);
            batch->ready_queue.push_back(ch.job_idx);
            batch->remaining.fetch_sub(1, std::memory_order_acq_rel);
          }
          io_done_cv_.notify_all();
        }
      }
      continue;
    }

    const size_t total = batch->jobs.size();
    while (true) {
      const size_t idx = batch->next_job.fetch_add(1, std::memory_order_acq_rel);
      if (idx >= total) break;
#ifdef LOOM_ENABLE_TEST_HOOKS
      if (const auto job_fn = io_test_on_job_hook_.load(std::memory_order_acquire)) {
        job_fn(io_test_hook_ctx_.load(std::memory_order_acquire));
      }
#endif
      const L3ReadJob& job = batch->jobs[idx];
      if (batch->cancelled.load(std::memory_order_acquire)) {
        if (batch->job_failed) batch->job_failed[idx].store(1u, std::memory_order_release);
      } else {
        const uint8_t* cbase = nullptr;
        uint64_t loff = 0;
        uint8_t* dst = l2_frame_ptr(job.frame_id, cbase, loff);
        uint64_t r_cnt = 0, s_cnt = 0;
        DirectFrameLayout* dl = (direct_dma_enabled_ && job.frame_id >= 0 &&
                                 static_cast<size_t>(job.frame_id) < frame_direct_layout_.size())
                                    ? &frame_direct_layout_[static_cast<size_t>(job.frame_id)]
                                    : nullptr;
        if (!dst || !job.src ||
            !read_l3_expert_into_frame(*job.src, dst, bounce, io_bounce_cap_, &r_cnt, &s_cnt, dl)) {
          if (batch->job_failed) batch->job_failed[idx].store(1u, std::memory_order_release);
          batch->failed.store(true, std::memory_order_release);
        } else {
          batch->reads.fetch_add(r_cnt, std::memory_order_relaxed);
          batch->slices.fetch_add(s_cnt, std::memory_order_relaxed);
        }
      }
      {
        std::lock_guard<std::mutex> lk(io_mu_);
        batch->ready_queue.push_back(static_cast<uint32_t>(idx));
        batch->remaining.fetch_sub(1, std::memory_order_acq_rel);
      }
      io_done_cv_.notify_all();
    }
  }
}


bool ShuttlePager::poll_bg_prefetch_done() {
  if (!io_bg_prefetch_) return true;
  if (io_bg_prefetch_->remaining.load(std::memory_order_acquire) != 0) return false;
  std::shared_ptr<IoBatch> bg = std::move(io_bg_prefetch_);
  const bool failed = bg->failed.load(std::memory_order_acquire);
  finalize_adopted_prefetch(bg, failed);
  return true;
}

void ShuttlePager::drain_bg_prefetch() noexcept {
  try {
    if (!io_bg_prefetch_) return;
    std::shared_ptr<IoBatch> bg = std::move(io_bg_prefetch_);
    bg->cancelled.store(true, std::memory_order_release);
    {
      std::unique_lock<std::mutex> lk(io_mu_);
      io_done_cv_.wait(lk, [&]() { return bg->remaining.load(std::memory_order_acquire) == 0; });
    }
    const bool failed = bg->failed.load(std::memory_order_acquire);
    finalize_adopted_prefetch(bg, failed);
  } catch (...) {
    io_bg_prefetch_.reset();
  }
}

void ShuttlePager::retire_prefetch_to_bg(bool block_until_done) noexcept {
  try {
    if (io_bg_prefetch_) {
      drain_bg_prefetch();
    }
    if (!io_batch_active_ || !io_batch_is_prefetch_) return;
    std::shared_ptr<IoBatch> batch;
    {
      std::lock_guard<std::mutex> lk(io_mu_);
      batch = std::move(io_cur_batch_);
      if (batch) {
        batch->cancelled.store(true, std::memory_order_release);
      }
    }
    io_batch_active_ = false;
    io_batch_is_prefetch_ = false;
    if (!batch) return;

    /* Atomically claim & cancel ALL unclaimed chunks/jobs BEFORE any subsequent demand batch can
     * overwrite io_cur_batch_ / io_batch_gen_! Every item in [0, start_unclaimed) is owned by a
     * worker that already holds a local shared_ptr to `batch` and is guaranteed to decrement
     * `remaining`; every item in [start_unclaimed, total) is cancelled right here (0 deadlock!). */
    const bool direct = !batch->direct_chunks.empty();
    const size_t total = direct ? batch->direct_chunks.size() : batch->jobs.size();
    size_t prev_next = batch->next_job.load(std::memory_order_acquire);
    while (prev_next < total &&
           !batch->next_job.compare_exchange_weak(prev_next, total,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {}
    const size_t start_unclaimed = std::min(prev_next, total);
    if (start_unclaimed < total) {
      if (direct) {
        for (size_t idx = start_unclaimed; idx < total; ++idx) {
          const uint32_t jidx = batch->direct_chunks[idx].job_idx;
          if (batch->job_failed) batch->job_failed[jidx].store(1u, std::memory_order_release);
          if (batch->job_chunks_rem[jidx].fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            batch->remaining.fetch_sub(1, std::memory_order_acq_rel);
          }
        }
      } else {
        for (size_t idx = start_unclaimed; idx < total; ++idx) {
          if (batch->job_failed) batch->job_failed[idx].store(1u, std::memory_order_release);
          batch->remaining.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
    }

    if (batch->remaining.load(std::memory_order_acquire) == 0) {
      const bool failed = batch->failed.load(std::memory_order_acquire);
      finalize_adopted_prefetch(batch, failed);
      return;
    }
    if (block_until_done) {
      {
        std::unique_lock<std::mutex> lk(io_mu_);
        io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
      }
      const bool failed = batch->failed.load(std::memory_order_acquire);
      finalize_adopted_prefetch(batch, failed);
      return;
    }
    io_bg_prefetch_ = std::move(batch);
  } catch (...) {
    io_batch_active_ = false;
    io_batch_is_prefetch_ = false;
  }
}

bool ShuttlePager::poll_l3_prefetch_done() {
  const bool bg_done = poll_bg_prefetch_done();
  if (!io_batch_active_ || !io_batch_is_prefetch_) return bg_done;
  if (io_cur_batch_ && io_cur_batch_->remaining.load(std::memory_order_acquire) != 0) return false;
  drain_l3_prefetch();
  return true;
}

int32_t ShuttlePager::find_batch_gid_frame(const std::shared_ptr<IoBatch>& batch, size_t gid) const {
  if (!batch) return -1;
  for (const auto& jb : batch->jobs) {
    const size_t jgid = static_cast<size_t>(jb.layer_id) * experts_per_layer_ + jb.expert_id;
    if (jgid == gid) return jb.frame_id;
  }
  return -1;
}

int32_t ShuttlePager::find_inflight_prefetch_frame(size_t gid) const {
  if (!io_batch_active_ || !io_batch_is_prefetch_ || !io_cur_batch_) return -1;
  return find_batch_gid_frame(io_cur_batch_, gid);
}

void ShuttlePager::publish_completed_l3_job(const L3ReadJob& job, bool prefill_transient) {
  if (job.frame_id < 0 || static_cast<uint32_t>(job.frame_id) >= l2_total_frames_) return;
  const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
  if (gid >= expert_meta_.size()) return;
  const int32_t fid = job.frame_id;
  frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
  expert_meta_[gid].l2_frame = fid;
  expert_meta_[gid].prefetched_flag = 0u;
  if (!prefill_transient) {
    expert_meta_[gid].tier_queue = (expert_meta_[gid].base_heat > 0.5f) ? 1u : 0u;
  } else {
    expert_meta_[gid].tier_queue = 0u;
    layer_transient_l2_frames_.push_back(fid);
  }
}

void ShuttlePager::release_failed_l3_frame(int32_t fid, size_t gid) {
  if (gid < expert_meta_.size() && expert_meta_[gid].l2_frame == fid) {
    expert_meta_[gid].l2_frame = -1;
    expert_meta_[gid].prefetched_flag = 0u;
  }
  if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) return;
  const size_t idx = static_cast<size_t>(fid);
  frame_to_gid_[idx] = -1;
  frame_pin_mask_[idx] &= static_cast<uint8_t>(~(kPinLayer | kPinL3Prefetch));
  frame_is_rejected_[idx] = 0u;
  frame_is_transient_[idx] = 0u;
  unmark_frame_shadow(fid);
  if (idx < frame_direct_layout_.size()) {
    frame_direct_layout_[idx].active = false;
  }
  layer_pinned_frames_.erase(
      std::remove(layer_pinned_frames_.begin(), layer_pinned_frames_.end(), fid),
      layer_pinned_frames_.end());
  free_l2_frames_.push_back(fid);
  if (stats_.experts_l2_used > 0) --stats_.experts_l2_used;
}

void ShuttlePager::finalize_adopted_prefetch(const std::shared_ptr<IoBatch>& batch, bool failed) {
  const uint64_t t0 = (batch && batch->t0_ns != 0ULL) ? batch->t0_ns : io_batch_t0_ns_;
  const double ms = static_cast<double>(pal::monotonic_ns() - t0) / 1e6;
  stats_.expert_l3_prefetch_ms_total += ms;
  if (batch) {
    stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
    stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
    for (const auto& job : batch->jobs) {
      if (job.frame_id >= 0 && static_cast<uint32_t>(job.frame_id) < l2_total_frames_) {
        frame_pin_mask_[static_cast<size_t>(job.frame_id)] &= static_cast<uint8_t>(~kPinL3Prefetch);
      }
    }
  }
  for (int32_t fid : l3_prefetch_pinned_frames_) {
    if (fid >= 0 && static_cast<uint32_t>(fid) < l2_total_frames_) {
      frame_pin_mask_[static_cast<size_t>(fid)] &= static_cast<uint8_t>(~kPinL3Prefetch);
    }
  }
  size_t published_jobs = 0u;
  if (batch) {
    for (size_t j = 0; j < batch->jobs.size(); ++j) {
      if (j < batch->job_published.size() && batch->job_published[j] != 0u) {
        ++published_jobs;
        continue;
      }
      const auto& job = batch->jobs[j];
      const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
      const bool job_ok =
          !failed && (!batch->job_failed || batch->job_failed[j].load(std::memory_order_acquire) == 0u);
      if (job_ok && job.frame_id >= 0 && static_cast<uint32_t>(job.frame_id) < l2_total_frames_ &&
          gid < expert_meta_.size()) {
        if (expert_meta_[gid].l2_frame >= 0 && expert_meta_[gid].l2_frame != job.frame_id) {
          /* Already loaded by a newer demand batch -> reclaim duplicate frame cleanly without clobbering. */
          release_failed_l3_frame(job.frame_id, SIZE_MAX);
          continue;
        }
        const int32_t fid = job.frame_id;
        frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
        expert_meta_[gid].l2_frame = fid;
        expert_meta_[gid].last_step = expert_step_;
        if (expert_meta_[gid].score < 0.25f) expert_meta_[gid].score = 0.25f;
        const bool is_adopted_hit = batch->adopted_from_prefetch &&
                                    j < batch->job_to_miss_idx.size() &&
                                    batch->job_to_miss_idx[j] >= 0;
        if (is_adopted_hit) {
          expert_meta_[gid].prefetched_flag = 0u;
          ++stats_.expert_l3_prefetch_hits;
          if (!batch->prefill_transient) {
            expert_meta_[gid].tier_queue = 1u;
          }
        } else {
          expert_meta_[gid].prefetched_flag = 1u;
        }
        if (j < batch->job_published.size()) batch->job_published[j] = 1u;
        ++published_jobs;
      } else {
        release_failed_l3_frame(job.frame_id, gid);
      }
    }
  }
  if (!failed && published_jobs > 0u) {
    stats_.expert_l3_prefetches += published_jobs;
  }
  l3_prefetch_pinned_frames_.clear();
}

void ShuttlePager::drain_l3_prefetch() {
  drain_bg_prefetch();
  if (!io_batch_active_ || !io_batch_is_prefetch_) return;
  std::shared_ptr<IoBatch> batch = io_cur_batch_;
  if (batch) {
    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
  }
  io_batch_active_ = false;
  io_batch_is_prefetch_ = false;
  const bool failed = batch ? batch->failed.load(std::memory_order_relaxed) : false;
  finalize_adopted_prefetch(batch, failed);
}

uint32_t ShuttlePager::prefetch_layer_l3_async(uint32_t layer_id,
                                               const int32_t* cand_eids,
                                               size_t count) {
  if (!l3_expert_mode_ || !loader_ || !cand_eids || count == 0 || layer_id >= num_moe_layers_) {
    return 0;
  }
  /* Finalize any completed prefetch; never block or collide with an active demand or detached bg prefetch! */
  if (!poll_bg_prefetch_done()) return 0;
  if (io_batch_active_) {
    if (!poll_l3_prefetch_done()) return 0;
  }

  io_jobs_.clear();
  for (size_t i = 0; i < count; ++i) {
    const int32_t raw_eid = cand_eids[i];
    if (raw_eid < 0 || static_cast<uint32_t>(raw_eid) >= experts_per_layer_) continue;
    const uint32_t eid = static_cast<uint32_t>(raw_eid);
    const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + eid;
    if (expert_meta_[gid].l2_frame >= 0) continue; /* Already in L2 RAM! */
    const auto* l3src = loader_->find_expert_l3_source(layer_id, eid);
    if (!l3src) continue;
    bool dup = false;
    for (const auto& prev : io_jobs_) {
      if (prev.expert_id == eid) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    L3ReadJob job{};
    job.layer_id = layer_id;
    job.expert_id = eid;
    job.src = l3src;
    io_jobs_.push_back(job);
  }
  if (io_jobs_.empty()) return 0;

  /* Hoist ALL heap allocations BEFORE claiming or pinning any L2 frames so an OOM here leaves
   * zero leaked/orphaned frames, and keep a zero-alloc noexcept rollback guard through direct-DMA
   * planning until io_cur_batch_ is published to the worker threads! */
  auto batch = std::make_shared<IoBatch>();
  batch->jobs = io_jobs_;
  batch->job_failed = std::make_unique<std::atomic<uint8_t>[]>(batch->jobs.size());
  for (size_t i = 0; i < batch->jobs.size(); ++i) batch->job_failed[i].store(0u, std::memory_order_relaxed);
  batch->job_published.assign(batch->jobs.size(), 0u);
  batch->job_to_miss_idx.assign(batch->jobs.size(), -1);
  batch->ready_queue.reserve(batch->jobs.size());
  l3_newly_ready_scratch_.reserve(batch->jobs.size());
  l3_prefetch_pinned_frames_.reserve(batch->jobs.size());

  if (!allocate_l2_frames(io_jobs_.size(), alloc_frame_scratch_)) {
    io_jobs_.clear();
    return 0;
  }

  bool committed = false;
  struct PrefetchRollbackGuard {
    ShuttlePager* self;
    bool& committed;
    ~PrefetchRollbackGuard() noexcept {
      if (committed) return;
      self->l3_prefetch_pinned_frames_.clear();
      for (int32_t fid : self->alloc_frame_scratch_) {
        self->release_failed_l3_frame(fid, SIZE_MAX);
      }
      self->alloc_frame_scratch_.clear();
      self->io_jobs_.clear();
    }
  } rollback_guard{this, committed};

  l3_prefetch_pinned_frames_.clear();
  for (size_t i = 0; i < io_jobs_.size(); ++i) {
    const int32_t fid = alloc_frame_scratch_[i];
    auto& job = io_jobs_[i];
    /* Defer publishing expert_meta_[gid].l2_frame & frame_to_gid_[fid] until O_DIRECT read completes
     * with full byte count and zero error (pinned with kPinL3Prefetch while I/O is in-flight). */
    frame_to_gid_[static_cast<size_t>(fid)] = -1;
    frame_pin_mask_[static_cast<size_t>(fid)] |= kPinL3Prefetch;
    l3_prefetch_pinned_frames_.push_back(fid);
    job.frame_id = fid;
    job.handle = build_l2_handle(fid, *job.src, /*from_l3=*/true);
    batch->jobs[i] = job;
  }

  (void)plan_direct_dma_batch(*batch);
  batch->remaining.store(batch->jobs.size(), std::memory_order_release);
  io_batch_t0_ns_ = pal::monotonic_ns();
  batch->t0_ns = io_batch_t0_ns_;
  io_batch_active_ = true;
  io_batch_is_prefetch_ = true;
  publish_and_wake_io_batch(std::move(batch), &committed);
  return static_cast<uint32_t>(io_jobs_.size());
}

bool ShuttlePager::prepare_layer_experts(uint32_t layer_id,
                                         const int32_t* missed_l1_eids,
                                         size_t count,
                                         std::vector<size_t>& out_l2_hit_indices,
                                         std::vector<L2ExpertHandle>& out_l2_handles,
                                         std::vector<size_t>& out_l3_miss_indices,
                                         const float* expert_weights,
                                         bool prefill_transient) {
  out_l2_hit_indices.clear();
  out_l2_handles.clear();
  out_l3_miss_indices.clear();
  if (!loader_ || count == 0) return true;

  if (!l3_expert_mode_) {
    const uint8_t* slab = loader_->expert_slab_base();
    if (!slab) return false;
    out_l2_hit_indices.reserve(count);
    out_l2_handles.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto* ps = loader_->find_packed_expert(layer_id, static_cast<uint32_t>(missed_l1_eids[i]));
      if (!ps) return false;
      L2ExpertHandle h{};
      h.slab_base = slab;
      h.slot_desc = *ps;
      h.l2_frame_id = -1;
      h.from_l3 = false;
      out_l2_hit_indices.push_back(i);
      out_l2_handles.push_back(h);
    }
    stats_.expert_l2_hits += count;
    return true;
  }

  /* Non-blocking check first! Finalize any completed background or active prefetch without stalling.
   * If this layer needs new demand L3 reads while a mispredicted prefetch is still running, cancel
   * all unclaimed prefetch chunks atomically and detach any in-flight tail to io_bg_prefetch_ so
   * demand L3, L1 GPU, and Zen 5 CPU start IMMEDIATELY with 0 ms blocking wait and 0 deadlock! */
  (void)poll_l3_prefetch_done();

  if (layer_id >= num_moe_layers_) return false;
  if (io_bg_prefetch_) {
    for (size_t i = 0; i < count; ++i) {
      const uint32_t eid = static_cast<uint32_t>(missed_l1_eids[i]);
      if (eid >= experts_per_layer_) return false;
      const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + eid;
      if (expert_meta_[gid].l2_frame < 0 && find_batch_gid_frame(io_bg_prefetch_, gid) >= 0) {
        drain_bg_prefetch();
        break;
      }
    }
  }
  if (io_batch_active_ && io_batch_is_prefetch_) {
    bool has_truly_missing = false;
    bool has_inflight_hit = false;
    bool has_ready_l2_hit = false;
    for (size_t i = 0; i < count; ++i) {
      const uint32_t eid = static_cast<uint32_t>(missed_l1_eids[i]);
      if (eid >= experts_per_layer_) return false;
      const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + eid;
      if (expert_meta_[gid].l2_frame >= 0) {
        has_ready_l2_hit = true;
      } else if (find_inflight_prefetch_frame(gid) >= 0) {
        has_inflight_hit = true;
      } else {
        has_truly_missing = true;
      }
    }
    if (has_truly_missing) {
      if (has_inflight_hit) {
        /* Layer needs BOTH a prefetched expert and new demand experts: drain so the hit enters L2. */
        drain_l3_prefetch();
      } else {
        /* Pure misprediction: cancel unclaimed prefetch chunks atomically & detach tail (0 ms stall!). */
        retire_prefetch_to_bg(/*block_until_done=*/false);
      }
    } else if (has_inflight_hit && !has_ready_l2_hit) {
      drain_l3_prefetch();
    }
  }

  out_l2_hit_indices.reserve(count);
  out_l2_handles.reserve(count);
  out_l3_miss_indices.reserve(count);
  io_jobs_.clear();
  io_jobs_.reserve(count);
  layer_pinned_frames_.reserve(layer_pinned_frames_.size() + count);
  auto& adopted_gid_miss = adopted_gid_miss_scratch_;
  adopted_gid_miss.clear();
  if (adopted_gid_miss.capacity() < count) adopted_gid_miss.reserve(count);

  /* Zero-allocation noexcept RAII rollback guard: on ANY early return or std::bad_alloc BEFORE
   * the demand/adopted batch commits, release every newly claimed L2 frame, unpin all kPinLayer
   * frames from Pass 1, and clear output vectors so L2 frame capacity is 100% conserved! */
  bool frames_claimed = false;
  bool committed = false;
  struct DemandRollbackGuard {
    ShuttlePager* self;
    std::vector<size_t>& out_l2_hit;
    std::vector<L2ExpertHandle>& out_l2_h;
    std::vector<size_t>& out_l3_miss;
    bool& frames_claimed;
    bool& committed;
    ~DemandRollbackGuard() noexcept {
      if (committed) return;
      if (frames_claimed) {
        for (int32_t fid : self->alloc_frame_scratch_) {
          self->release_failed_l3_frame(fid, SIZE_MAX);
        }
        self->alloc_frame_scratch_.clear();
        frames_claimed = false;
      }
      self->unpin_layer_experts();
      out_l2_hit.clear();
      out_l2_h.clear();
      out_l3_miss.clear();
      self->io_jobs_.clear();
      self->adopted_gid_miss_scratch_.clear();
    }
  } demand_rollback{this, out_l2_hit_indices, out_l2_handles, out_l3_miss_indices, frames_claimed, committed};

  /* Pass 1: Touch & pin all experts ALREADY resident in L2 RAM (including completed 1LA prefetches!). */
  for (size_t i = 0; i < count; ++i) {
    const uint32_t eid = static_cast<uint32_t>(missed_l1_eids[i]);
    if (eid >= experts_per_layer_) {
      return false;
    }
    const size_t gid = static_cast<size_t>(layer_id) * experts_per_layer_ + eid;
    ExpertL2Meta& m = expert_meta_[gid];
    if (!prefill_transient) {
      const float w_inc = (expert_weights && expert_weights[i] > 0.0f) ? expert_weights[i] : 1.0f;
      m.score += w_inc;
      m.last_step = expert_step_;
    }

    const auto* l3src = loader_->find_expert_l3_source(layer_id, eid);
    if (!l3src) {
      return false;
    }

    if (m.l2_frame >= 0) {
      const int32_t fid = m.l2_frame;
      if (!prefill_transient) {
        frame_is_rejected_[static_cast<size_t>(fid)] = 0u;
        frame_is_transient_[static_cast<size_t>(fid)] = 0u;
        m.tier_queue = 1u; /* S3-FIFO: 2nd access (L2 hit) promotes into protected queue! */
      }
      /* If this was a Clean Shadow that got missed in L1 (e.g. after elastic shrink), unmark shadow! */
      if (frame_in_l1_shadow_[static_cast<size_t>(fid)] != 0u) {
        unmark_frame_shadow(fid);
        ++stats_.expert_shadow_rescues;
      }
      if (m.prefetched_flag != 0u) {
        m.prefetched_flag = 0u;
        ++stats_.expert_l3_prefetch_hits;
      }
      if ((frame_pin_mask_[static_cast<size_t>(fid)] & kPinLayer) == 0) {
        frame_pin_mask_[static_cast<size_t>(fid)] |= kPinLayer;
        layer_pinned_frames_.push_back(fid);
      }
      out_l2_hit_indices.push_back(i);
      out_l2_handles.push_back(build_l2_handle(fid, *l3src, /*from_l3=*/false));
      ++stats_.expert_l2_hits;
    } else if (const int32_t inflight_fid = find_inflight_prefetch_frame(gid); inflight_fid >= 0) {
      /* Still being DMA'd by in-flight 1LA prefetch -> adopt as L3 wave (published only after I/O succeeds!). */
      if ((frame_pin_mask_[static_cast<size_t>(inflight_fid)] & kPinLayer) == 0) {
        frame_pin_mask_[static_cast<size_t>(inflight_fid)] |= kPinLayer;
        layer_pinned_frames_.push_back(inflight_fid);
      }
      out_l3_miss_indices.push_back(i);
      adopted_gid_miss.emplace_back(gid, out_l3_miss_indices.size() - 1u);
    } else {
      out_l3_miss_indices.push_back(i);
      L3ReadJob job{};
      job.layer_id = layer_id;
      job.expert_id = eid;
      job.src = l3src;
      io_jobs_.push_back(job);
    }
  }

  if (!adopted_gid_miss.empty() && io_batch_active_ && io_batch_is_prefetch_ && io_cur_batch_) {
    if (l3_newly_ready_scratch_.capacity() < io_cur_batch_->jobs.size()) {
      l3_newly_ready_scratch_.reserve(io_cur_batch_->jobs.size());
    }
    if (io_cur_batch_->job_to_miss_idx.size() == io_cur_batch_->jobs.size()) {
      std::fill(io_cur_batch_->job_to_miss_idx.begin(), io_cur_batch_->job_to_miss_idx.end(), -1);
    } else {
      io_cur_batch_->job_to_miss_idx.assign(io_cur_batch_->jobs.size(), -1);
    }
    for (const auto& [agid, midx] : adopted_gid_miss) {
      for (size_t j = 0; j < io_cur_batch_->jobs.size(); ++j) {
        const auto& jb = io_cur_batch_->jobs[j];
        const size_t jgid = static_cast<size_t>(jb.layer_id) * experts_per_layer_ + jb.expert_id;
        if (jgid == agid) {
          io_cur_batch_->job_to_miss_idx[j] = static_cast<int32_t>(midx);
          break;
        }
      }
    }
    io_cur_batch_->adopted_from_prefetch = true;
    io_cur_batch_->prefill_transient = prefill_transient;
    io_batch_is_prefetch_ = false;
    committed = true;
    return true;
  }

  if (io_jobs_.empty()) {
    if (!io_batch_is_prefetch_) {
      io_batch_active_ = false;
    }
    committed = true;
    return true;
  }

  /* Pass 2: Hoist ALL batch heap allocations BEFORE claiming any L2 frames! */
  auto batch = std::make_shared<IoBatch>();
  batch->jobs = io_jobs_;
  batch->prefill_transient = prefill_transient;
  batch->job_failed = std::make_unique<std::atomic<uint8_t>[]>(batch->jobs.size());
  for (size_t i = 0; i < batch->jobs.size(); ++i) batch->job_failed[i].store(0u, std::memory_order_relaxed);
  batch->job_published.assign(batch->jobs.size(), 0u);
  batch->job_to_miss_idx.assign(batch->jobs.size(), -1);
  batch->ready_queue.reserve(batch->jobs.size());
  l3_newly_ready_scratch_.reserve(batch->jobs.size());
  if (prefill_transient) {
    layer_transient_l2_frames_.reserve(layer_transient_l2_frames_.size() + batch->jobs.size());
  }

  /* Allocate L2 frames using Lazy-Exclusive + O(1) per-step victim pool! If tight L2 capacity is
   * temporarily held by a detached background prefetch, drain & reclaim those frames and retry once. */
  if (!allocate_l2_frames(io_jobs_.size(), alloc_frame_scratch_)) {
    if (!io_bg_prefetch_) return false;
    drain_bg_prefetch();
    if (!allocate_l2_frames(io_jobs_.size(), alloc_frame_scratch_)) return false;
  }
  frames_claimed = true;

  for (size_t i = 0; i < io_jobs_.size(); ++i) {
    const int32_t fid = alloc_frame_scratch_[i];
    auto& job = io_jobs_[i];
    /* Pin frame while O_DIRECT read is in-flight, but do NOT publish expert_meta_[gid].l2_frame
     * or frame_to_gid_[fid] until the read completes with full byte count and zero error! */
    frame_to_gid_[static_cast<size_t>(fid)] = -1;
    frame_pin_mask_[static_cast<size_t>(fid)] |= kPinLayer;
    layer_pinned_frames_.push_back(fid);

    job.frame_id = fid;
    job.handle = build_l2_handle(fid, *job.src, /*from_l3=*/true);
    batch->jobs[i] = job;
  }

  /* Pass 3: Launch parallel coalesced O_DIRECT reads asynchronously (overlaps w/ L1 GPU + L2 CPU hits!). */
  (void)plan_direct_dma_batch(*batch);
  batch->remaining.store(batch->jobs.size(), std::memory_order_release);
  io_batch_t0_ns_ = pal::monotonic_ns();
  batch->t0_ns = io_batch_t0_ns_;
  io_batch_active_ = true;
  io_batch_is_prefetch_ = false;
  publish_and_wake_io_batch(std::move(batch), &committed);
  return true;
}

bool ShuttlePager::wait_layer_l3_experts(std::vector<L2ExpertHandle>& out_l3_handles) {
  out_l3_handles.clear();
  if (!io_batch_active_ || io_batch_is_prefetch_) return true;

  std::shared_ptr<IoBatch> batch = io_cur_batch_;
  if (batch) {
    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
  }
  io_batch_active_ = false;
  if (!batch) return true;
  const bool failed = batch->failed.load(std::memory_order_acquire);
  if (batch->adopted_from_prefetch) {
    finalize_adopted_prefetch(batch, failed);
    if (failed) {
      std::fprintf(stderr, "[Loom][Shuttle] ERROR: Adopted L3 O_DIRECT prefetch batch failed!\n");
      return false;
    }
    int32_t max_midx = -1;
    for (int32_t midx : batch->job_to_miss_idx) {
      if (midx > max_midx) max_midx = midx;
    }
    if (max_midx >= 0) {
      out_l3_handles.resize(static_cast<size_t>(max_midx + 1));
      for (size_t j = 0; j < batch->jobs.size() && j < batch->job_to_miss_idx.size(); ++j) {
        const int32_t midx = batch->job_to_miss_idx[j];
        if (midx < 0) continue;
        const auto& job = batch->jobs[j];
        out_l3_handles[static_cast<size_t>(midx)] =
            (direct_dma_enabled_ && job.src && job.frame_id >= 0)
                ? build_l2_handle(job.frame_id, *job.src, /*from_l3=*/true)
                : job.handle;
      }
    }
    return true;
  }

  const double ms = static_cast<double>(pal::monotonic_ns() - io_batch_t0_ns_) / 1e6;
  stats_.expert_l3_read_ms_total += ms;
  stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
  stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);

  if (failed) {
    for (size_t j = 0; j < batch->jobs.size(); ++j) {
      if (j < batch->job_published.size() && batch->job_published[j] != 0u) continue;
      const auto& job = batch->jobs[j];
      const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
      release_failed_l3_frame(job.frame_id, gid);
    }
    std::fprintf(stderr, "[Loom][Shuttle] ERROR: L3 O_DIRECT expert read batch failed!\n");
    return false;
  }
  stats_.expert_l3_pageins += batch->jobs.size();
  /* Publish ALL completed L2 frame mappings BEFORE reserving caller output vector so a
   * std::bad_alloc in out_l3_handles.reserve() can never orphan unpublished L2 frames! */
  for (size_t j = 0; j < batch->jobs.size(); ++j) {
    if (j >= batch->job_published.size() || batch->job_published[j] == 0u) {
      publish_completed_l3_job(batch->jobs[j], batch->prefill_transient);
      if (j < batch->job_published.size()) batch->job_published[j] = 1u;
    }
  }
  out_l3_handles.reserve(batch->jobs.size());
  for (size_t j = 0; j < batch->jobs.size(); ++j) {
    const auto& job = batch->jobs[j];
    if (direct_dma_enabled_ && job.src && job.frame_id >= 0) {
      out_l3_handles.push_back(build_l2_handle(job.frame_id, *job.src, /*from_l3=*/true));
    } else {
      out_l3_handles.push_back(job.handle);
    }
  }
  return true;
}

bool ShuttlePager::wait_next_l3_experts(std::vector<std::pair<size_t, L2ExpertHandle>>& out_ready,
                                        bool& out_all_done) {
  out_ready.clear();
  out_all_done = true;
  if (!io_batch_active_ || io_batch_is_prefetch_) return true;

  std::shared_ptr<IoBatch> batch = io_cur_batch_;
  if (!batch) {
    io_batch_active_ = false;
    return true;
  }

  while (true) {
    auto& newly_ready = l3_newly_ready_scratch_;
    newly_ready.clear();
    bool done_now = false;
    {
      std::unique_lock<std::mutex> lk(io_mu_);
      io_done_cv_.wait(lk, [&]() {
        return batch->ready_cursor < batch->ready_queue.size() ||
               batch->remaining.load(std::memory_order_acquire) == 0;
      });
      while (batch->ready_cursor < batch->ready_queue.size()) {
        newly_ready.push_back(batch->ready_queue[batch->ready_cursor++]);
      }
      done_now = (batch->remaining.load(std::memory_order_acquire) == 0);
    }

    if (batch->failed.load(std::memory_order_acquire)) {
      if (!done_now) {
        std::unique_lock<std::mutex> lk(io_mu_);
        io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
      }
      io_batch_active_ = false;
      if (batch->adopted_from_prefetch) {
        finalize_adopted_prefetch(batch, /*failed=*/true);
      } else {
        const double ms = static_cast<double>(pal::monotonic_ns() - io_batch_t0_ns_) / 1e6;
        stats_.expert_l3_read_ms_total += ms;
        stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
        stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
        for (size_t j = 0; j < batch->jobs.size(); ++j) {
          if (j < batch->job_published.size() && batch->job_published[j] != 0u) continue;
          const auto& job = batch->jobs[j];
          const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
          release_failed_l3_frame(job.frame_id, gid);
        }
      }
      std::fprintf(stderr, "[Loom][Shuttle] ERROR: L3 O_DIRECT expert read batch failed!\n");
      out_all_done = true;
      return false;
    }

    /* Publish ALL newly completed L2 frame mappings BEFORE reserving caller out_ready so a
     * std::bad_alloc in out_ready.reserve() leaves zero unpublished/orphaned L2 frames! */
    for (uint32_t jidx : newly_ready) {
      if (jidx >= batch->jobs.size()) continue;
      if (batch->job_failed && batch->job_failed[jidx].load(std::memory_order_acquire) != 0u) continue;
      const auto& job = batch->jobs[static_cast<size_t>(jidx)];
      if (jidx >= batch->job_published.size() || batch->job_published[jidx] == 0u) {
        if (batch->adopted_from_prefetch) {
          const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
          if (job.frame_id >= 0 && static_cast<uint32_t>(job.frame_id) < l2_total_frames_ &&
              gid < expert_meta_.size()) {
            const int32_t fid = job.frame_id;
            frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
            expert_meta_[gid].l2_frame = fid;
            expert_meta_[gid].last_step = expert_step_;
            if (expert_meta_[gid].score < 0.25f) expert_meta_[gid].score = 0.25f;
            const bool is_adopted_hit =
                (jidx < batch->job_to_miss_idx.size() && batch->job_to_miss_idx[jidx] >= 0);
            if (is_adopted_hit) {
              expert_meta_[gid].prefetched_flag = 0u;
              ++stats_.expert_l3_prefetch_hits;
              if (!batch->prefill_transient) expert_meta_[gid].tier_queue = 1u;
            } else {
              expert_meta_[gid].prefetched_flag = 1u;
            }
          }
        } else {
          publish_completed_l3_job(job, batch->prefill_transient);
        }
        if (jidx < batch->job_published.size()) batch->job_published[jidx] = 1u;
      }
    }

    out_ready.reserve(out_ready.size() + newly_ready.size());
    for (uint32_t jidx : newly_ready) {
      if (jidx >= batch->jobs.size()) continue;
      if (batch->job_failed && batch->job_failed[jidx].load(std::memory_order_acquire) != 0u) continue;
      const auto& job = batch->jobs[static_cast<size_t>(jidx)];
      size_t emit_idx = static_cast<size_t>(jidx);
      if (batch->adopted_from_prefetch) {
        if (jidx >= batch->job_to_miss_idx.size() || batch->job_to_miss_idx[jidx] < 0) continue;
        emit_idx = static_cast<size_t>(batch->job_to_miss_idx[jidx]);
      }
      if (direct_dma_enabled_ && job.src && job.frame_id >= 0) {
        out_ready.emplace_back(emit_idx, build_l2_handle(job.frame_id, *job.src, /*from_l3=*/true));
      } else {
        out_ready.emplace_back(emit_idx, job.handle);
      }
    }

    if (done_now) {
      io_batch_active_ = false;
      if (batch->adopted_from_prefetch) {
        finalize_adopted_prefetch(batch, /*failed=*/false);
      } else {
        const double ms = static_cast<double>(pal::monotonic_ns() - io_batch_t0_ns_) / 1e6;
        stats_.expert_l3_read_ms_total += ms;
        stats_.expert_l3_pageins += batch->jobs.size();
        stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
        stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
      }
      out_all_done = true;
      return true;
    }
    if (!out_ready.empty()) {
      out_all_done = false;
      return true;
    }
  }
}

void ShuttlePager::drain_layer_l3_noexcept() noexcept {
  try {
    drain_bg_prefetch();
    if (!io_batch_active_ || io_batch_is_prefetch_) return;
    std::shared_ptr<IoBatch> batch = io_cur_batch_;
    if (batch) {
      std::unique_lock<std::mutex> lk(io_mu_);
      io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
    }
    io_batch_active_ = false;
    if (!batch) return;
    const bool failed = batch->failed.load(std::memory_order_acquire);
    if (batch->adopted_from_prefetch) {
      finalize_adopted_prefetch(batch, failed);
      return;
    }
    const double ms = static_cast<double>(pal::monotonic_ns() - io_batch_t0_ns_) / 1e6;
    stats_.expert_l3_read_ms_total += ms;
    stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
    stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
    if (failed) {
      for (size_t j = 0; j < batch->jobs.size(); ++j) {
        if (j < batch->job_published.size() && batch->job_published[j] != 0u) continue;
        const auto& job = batch->jobs[j];
        const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
        release_failed_l3_frame(job.frame_id, gid);
      }
      return;
    }
    stats_.expert_l3_pageins += batch->jobs.size();
    for (size_t j = 0; j < batch->jobs.size(); ++j) {
      if (j >= batch->job_published.size() || batch->job_published[j] == 0u) {
        publish_completed_l3_job(batch->jobs[j], batch->prefill_transient);
        if (j < batch->job_published.size()) batch->job_published[j] = 1u;
      }
    }
  } catch (...) {
    io_batch_active_ = false;
  }
}

void ShuttlePager::unpin_layer_experts() {
  /* Defense-in-depth (Audit Round 14): never unpin L2 frames while a demand L3 O_DIRECT batch
   * is still writing into them (e.g., on an early CUDA error exit before wait_layer_l3_experts). */
  if (io_batch_active_ && !io_batch_is_prefetch_) {
    drain_layer_l3_noexcept();
  }
  for (int32_t fid : layer_pinned_frames_) {
    frame_pin_mask_[static_cast<size_t>(fid)] &= static_cast<uint8_t>(~kPinLayer);
  }
  layer_pinned_frames_.clear();
  /* Addendum #1 (Prefill-vs-Decode L2 Protection): immediately recycle Path B prefill-only L3 frames
   * into Priority-1B transient pool so Layer l+1 reuses Layer l's ~200 frames with ZERO decode L2 eviction!
   * Compact stale entries in-place before push_back so unpin_layer_experts() NEVER reallocates or throws
   * std::bad_alloc inside noexcept RAII destructors (~L2PinGuard / ~DemandRollbackGuard). */
  for (int32_t fid : layer_transient_l2_frames_) {
    if (fid < 0 || static_cast<uint32_t>(fid) >= l2_total_frames_) continue;
    const size_t idx = static_cast<size_t>(fid);
    if (frame_in_l1_shadow_[idx] == 0u && frame_is_transient_[idx] == 0u) {
      if (transient_l2_frames_.size() == transient_l2_frames_.capacity()) {
        size_t keep = 0u;
        for (size_t i = 0u; i < transient_l2_frames_.size(); ++i) {
          const int32_t tf = transient_l2_frames_[i];
          if (tf >= 0 && static_cast<uint32_t>(tf) < l2_total_frames_) {
            const size_t tidx = static_cast<size_t>(tf);
            if (frame_is_transient_[tidx] == 1u && frame_in_l1_shadow_[tidx] == 0u) {
              frame_is_transient_[tidx] = 2u; /* Deduplicate reused frame IDs in-place. */
              transient_l2_frames_[keep++] = tf;
            }
          }
        }
        transient_l2_frames_.resize(keep);
        for (size_t i = 0u; i < keep; ++i) {
          frame_is_transient_[static_cast<size_t>(transient_l2_frames_[i])] = 1u;
        }
      }
      try {
        transient_l2_frames_.push_back(fid);
        frame_is_transient_[idx] = 1u;
      } catch (...) {
      }
    }
  }
  layer_transient_l2_frames_.clear();
}

bool ShuttlePager::prewarm_3tier_from_profile(const std::string& profile_path,
                                              blocks::GpuExpertCache& expert_cache,
                                              void* copy_stream,
                                              uint32_t* out_l1_loaded,
                                              uint32_t* out_l2_loaded) {
  if (out_l1_loaded) *out_l1_loaded = 0;
  if (out_l2_loaded) *out_l2_loaded = 0;
  if (!l3_expert_mode_ || !loader_ || profile_path.empty() || l2_total_frames_ == 0) return false;

  std::vector<blocks::GpuExpertCache::HotnessEntry> entries;
  if (!expert_cache.read_hotness_profile_entries(profile_path, entries)) return false;
  return prewarm_3tier_from_entries(entries, expert_cache, copy_stream, out_l1_loaded, out_l2_loaded, 0.0f);
}

bool ShuttlePager::prewarm_3tier_from_entries(const std::vector<blocks::GpuExpertCache::HotnessEntry>& entries,
                                              blocks::GpuExpertCache& expert_cache,
                                              void* copy_stream,
                                              uint32_t* out_l1_loaded,
                                              uint32_t* out_l2_loaded,
                                              float max_l2_fill_frac) {
  if (out_l1_loaded) *out_l1_loaded = 0;
  if (out_l2_loaded) *out_l2_loaded = 0;
  if (!l3_expert_mode_ || !loader_ || entries.empty() || l2_total_frames_ == 0) return false;

  /* Restore rank-preserving bounded hotness priors into BOTH L1 cache and L2 pager metadata!
   * Previous sessions (or long prefill/MTP runs) can accumulate raw scores in [50..700], which
   * multiplied by no_l2_evict_penalty_ would lock stale prewarmed slots in L1 for 50-100+ steps
   * on a new prompt/domain. Monotonic log1p compression into [0..2.0] preserves 100% of relative
   * hotness ranking while letting active session experts adapt L1 smoothly within 2-4 steps. */
  float max_raw_score = 0.0f;
  for (const auto& e : entries) {
    if (std::isfinite(e.score) && e.score > max_raw_score) max_raw_score = e.score;
  }
  const bool hotset_mode = (max_l2_fill_frac > 0.0f);
  const float prior_cap = hotset_mode ? 0.85f : 2.0f;
  const float log_denom = (max_raw_score > prior_cap) ? std::log1p(max_raw_score) : 0.0f;
  auto norm_prior = [&](float raw_s) -> float {
    if (!std::isfinite(raw_s) || raw_s <= 0.0f) return 0.0f;
    return (log_denom > 0.0f) ? (prior_cap * std::log1p(raw_s) / log_denom) : raw_s;
  };
  for (const auto& e : entries) {
    if (e.layer_id >= num_moe_layers_ || e.expert_id >= experts_per_layer_) continue;
    const float sc = norm_prior(e.score);
    expert_cache.set_expert_score(e.layer_id, e.expert_id, sc);
    const size_t gid = static_cast<size_t>(e.layer_id) * experts_per_layer_ + e.expert_id;
    expert_meta_[gid].score = sc;
    expert_meta_[gid].base_heat = sc;
  }

  /* Helper to run a synchronous zero-copy Direct-DMA coalesced O_DIRECT read batch across all IO workers. */
  auto run_sync_io_batch = [&]() -> bool {
    if (io_jobs_.empty()) return true;
    auto batch = std::make_shared<IoBatch>();
    batch->jobs = io_jobs_;
    batch->job_failed = std::make_unique<std::atomic<uint8_t>[]>(batch->jobs.size());
    for (size_t i = 0; i < batch->jobs.size(); ++i) batch->job_failed[i].store(0u, std::memory_order_relaxed);
    batch->job_published.assign(batch->jobs.size(), 0u);
    (void)plan_direct_dma_batch(*batch);
    batch->remaining.store(batch->jobs.size(), std::memory_order_release);
    io_batch_active_ = true;
    io_batch_is_prefetch_ = false;
    publish_and_wake_io_batch(batch);
    {
      std::unique_lock<std::mutex> lk(io_mu_);
      io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
    }
    io_batch_active_ = false;
    stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
    stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
    return !batch->failed.load(std::memory_order_relaxed);
  };

  /* Stage 1: Warm-fill L1 VRAM (zero-NVMe PCIe promotion for any expert already resident in L2,
   * followed by fast 256-expert Direct-DMA O_DIRECT->H2D waves for remaining NVMe entries!). */
  size_t cursor = 0;
  uint32_t l1_loaded = 0;
  const uint32_t l1_cap = expert_cache.capacity_slots();
  const size_t stage_batch = std::clamp<size_t>(std::max<size_t>(1u, l2_total_frames_ / 2u), 1u, 256u);
  const bool explicit_prewarm_env = runtime::current_tuning_config().shuttle_prewarm_gib_explicit;
  size_t unprotected_in_l2 = 0u;
  for (uint32_t f = 0; f < l2_total_frames_; ++f) {
    const int64_t gid = frame_to_gid_[f];
    if (gid >= 0 && experts_per_layer_ > 0) {
      const uint32_t lid = static_cast<uint32_t>(static_cast<uint64_t>(gid) / experts_per_layer_);
      if (lid < l2_protect_layer_begin_) ++unprotected_in_l2;
    }
  }
  const size_t unprotected_l2_pool = free_l2_frames_.size() + unprotected_in_l2;

  uint32_t max_l2_prewarm = 0u;
  if (max_l2_fill_frac > 0.0f && !explicit_prewarm_env) {
    const double clamped = std::clamp(static_cast<double>(max_l2_fill_frac), 0.0, 0.90);
    max_l2_prewarm = static_cast<uint32_t>(std::floor(static_cast<double>(unprotected_l2_pool) * clamped));
  } else if (hw_.prewarm_l2_budget_bytes > 0 && expert_frame_stride_ > 0) {
    max_l2_prewarm = static_cast<uint32_t>(std::min<uint64_t>(
        (static_cast<uint64_t>(l2_total_frames_) * 85ULL) / 100ULL,
        hw_.prewarm_l2_budget_bytes / expert_frame_stride_));
  }
  /* In Always-Warm HotSet mode (max_l2_fill_frac > 0), reserve Stage 2 L2 budget + burst headroom;
   * remaining free L2 headroom becomes Clean Shadows for the L1-EDGE (coldest) preloaded L1 experts so
   * Zero-Copy Dual-Bus In-Place L1 Promotion works on Step 1 with 0 NVMe rescue penalty! */
  const size_t hotset_burst_reserve =
      (max_l2_fill_frac >= 0.80f)
          ? std::min<size_t>(256u, unprotected_l2_pool / 16u)
          : std::min<size_t>(512u, unprotected_l2_pool / 8u);
  const size_t shadow_reserve =
      hotset_mode
          ? std::min<size_t>(unprotected_l2_pool,
                             static_cast<size_t>(max_l2_prewarm) + hotset_burst_reserve)
          : std::max<size_t>(l2_total_frames_ / 2u, static_cast<size_t>(max_l2_prewarm));
  const bool allow_shadows_global = direct_dma_enabled_ && hw_.exclusive_l1_l2 && hw_.lazy_exclusive;
  const size_t total_shadow_target =
      (allow_shadows_global && unprotected_l2_pool > shadow_reserve)
          ? (unprotected_l2_pool - shadow_reserve)
          : 0u;
  /* For HotSet mode, skip shadows on the hottest L1 core slots and attach them to the coldest L1 edge! */
  const size_t l1_avail = (l1_cap > expert_cache.used_slots()) ? (l1_cap - expert_cache.used_slots()) : 0u;
  const size_t shadow_start_rank =
      (hotset_mode && l1_avail > total_shadow_target) ? (l1_avail - total_shadow_target) : 0u;
  size_t shadows_kept = 0u;

  if (l1_cap > 0 && l1_avail > 0u) {
    /* Identify the exact Stage 1 candidate slice [0..stage1_end) matching l1_avail. */
    size_t stage1_end = 0u;
    size_t stage1_count = 0u;
    std::vector<size_t> stage1_ranks(entries.size(), SIZE_MAX);
    for (size_t idx = 0; idx < entries.size() && stage1_count < l1_avail; ++idx) {
      const auto& e = entries[idx];
      stage1_end = idx + 1u;
      if (e.layer_id >= num_moe_layers_ || e.expert_id >= experts_per_layer_) continue;
      if (expert_cache.is_resident(e.layer_id, e.expert_id)) continue;
      if (!loader_->find_expert_l3_source(e.layer_id, e.expert_id)) continue;
      stage1_ranks[idx] = stage1_count++;
    }

    /* Phase 1A: Zero-NVMe PCIe Gen5 promotion for Stage 1 experts already resident in L2 RAM! */
    struct PromotedL2 {
      int32_t fid;
      size_t gid;
      size_t rank;
    };
    std::vector<PromotedL2> l2_promoted;
    std::vector<blocks::GpuExpertCache::PendingSwizzle> batch_swizzles;
    batch_swizzles.reserve(stage_batch);
    if (unprotected_in_l2 > 0u) {
      for (size_t idx = 0; idx < stage1_end && expert_cache.used_slots() < l1_cap; ++idx) {
        if (stage1_ranks[idx] == SIZE_MAX) continue;
        const auto& e = entries[idx];
        const size_t gid = static_cast<size_t>(e.layer_id) * experts_per_layer_ + e.expert_id;
        const int32_t fid = expert_meta_[gid].l2_frame;
        if (fid < 0) continue;
        const auto* l3src = loader_->find_expert_l3_source(e.layer_id, e.expert_id);
        if (!l3src) continue;
        const L2ExpertHandle h = build_l2_handle(fid, *l3src, /*from_l3=*/false);
        if (h.valid() &&
            expert_cache.preload_expert_from_host(e.layer_id, e.expert_id, norm_prior(e.score),
                                                  h.slab_base, h.slot_desc,
                                                  copy_stream, &batch_swizzles)) {
          ++l1_loaded;
          l2_promoted.push_back({fid, gid, stage1_ranks[idx]});
        }
      }
      if (!l2_promoted.empty()) {
        if (!batch_swizzles.empty()) {
          expert_cache.flush_swizzle_list(copy_stream, batch_swizzles);
          batch_swizzles.clear();
        }
        loom_cuda_stream_sync(copy_stream);
        for (const auto& pr : l2_promoted) {
          const uint32_t lid = static_cast<uint32_t>(pr.gid / experts_per_layer_);
          if (lid >= l2_protect_layer_begin_) continue;
          if (allow_shadows_global && pr.rank >= shadow_start_rank && shadows_kept < total_shadow_target) {
            mark_frame_shadow(pr.fid);
            ++shadows_kept;
          } else {
            expert_meta_[pr.gid].l2_frame = -1;
            expert_meta_[pr.gid].tier_queue = 0u;
            frame_to_gid_[static_cast<size_t>(pr.fid)] = -1;
            frame_direct_layout_[static_cast<size_t>(pr.fid)].active = false;
            frame_in_l1_shadow_[static_cast<size_t>(pr.fid)] = 0u;
            if (stats_.experts_l2_used > 0) --stats_.experts_l2_used;
            free_l2_frames_.push_back(pr.fid);
          }
        }
      }
    }

    /* Phase 1B: Direct-DMA O_DIRECT->H2D waves for remaining Stage 1 experts not yet in L1. */
    std::vector<float> batch_scores;
    batch_scores.reserve(stage_batch);
    std::vector<size_t> batch_ranks;
    batch_ranks.reserve(stage_batch);

    while (cursor < stage1_end && expert_cache.used_slots() < l1_cap && !free_l2_frames_.empty()) {
      io_jobs_.clear();
      batch_scores.clear();
      batch_ranks.clear();
      const size_t want = std::min<size_t>(
          {stage_batch, static_cast<size_t>(l1_cap - expert_cache.used_slots()), free_l2_frames_.size()});
      while (cursor < stage1_end && io_jobs_.size() < want) {
        const size_t cur_idx = cursor++;
        const auto& e = entries[cur_idx];
        if (e.layer_id >= num_moe_layers_ || e.expert_id >= experts_per_layer_) continue;
        if (expert_cache.is_resident(e.layer_id, e.expert_id)) continue;
        const auto* l3src = loader_->find_expert_l3_source(e.layer_id, e.expert_id);
        if (!l3src) continue;
        L3ReadJob job{};
        job.layer_id = e.layer_id;
        job.expert_id = e.expert_id;
        job.src = l3src;
        io_jobs_.push_back(job);
        batch_scores.push_back(norm_prior(e.score));
        batch_ranks.push_back(stage1_ranks[cur_idx]);
      }
      if (io_jobs_.empty()) break;

      /* Borrow temporary free L2 frames for staging this wave, then release non-shadow frames immediately! */
      const size_t free_before = free_l2_frames_.size();
      if (free_before < io_jobs_.size()) break;
      std::vector<int32_t> tmp_frames;
      tmp_frames.reserve(io_jobs_.size());
      for (size_t i = 0; i < io_jobs_.size(); ++i) {
        const int32_t fid = free_l2_frames_.back();
        free_l2_frames_.pop_back();
        tmp_frames.push_back(fid);
        io_jobs_[i].frame_id = fid;
        io_jobs_[i].handle = build_l2_handle(fid, *io_jobs_[i].src, /*from_l3=*/true);
      }

      std::vector<uint8_t> kept_shadow(io_jobs_.size(), 0u);

      if (run_sync_io_batch()) {
        batch_swizzles.clear();
        for (size_t i = 0; i < io_jobs_.size(); ++i) {
          const auto& job = io_jobs_[i];
          const L2ExpertHandle h =
              (direct_dma_enabled_ && job.src && job.frame_id >= 0)
                  ? build_l2_handle(job.frame_id, *job.src, /*from_l3=*/true)
                  : job.handle;
          if (h.valid() &&
              expert_cache.preload_expert_from_host(job.layer_id, job.expert_id, batch_scores[i],
                                                    h.slab_base, h.slot_desc,
                                                    copy_stream, &batch_swizzles)) {
            const size_t this_rank = (batch_ranks[i] != SIZE_MAX) ? batch_ranks[i] : l1_loaded;
            ++l1_loaded;
            if (allow_shadows_global && shadows_kept < total_shadow_target &&
                this_rank >= shadow_start_rank && job.frame_id >= 0) {
              const int32_t fid = job.frame_id;
              const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
              if (expert_meta_[gid].l2_frame < 0) {
                frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
                expert_meta_[gid].l2_frame = fid;
                ++stats_.experts_l2_used;
                mark_frame_shadow(fid);
                kept_shadow[i] = 1u;
                ++shadows_kept;
              }
            }
          }
        }
        if (!batch_swizzles.empty()) {
          expert_cache.flush_swizzle_list(copy_stream, batch_swizzles);
        }
        loom_cuda_stream_sync(copy_stream);
      }

      /* Return non-retained staging frames to free list. */
      for (size_t i = 0; i < tmp_frames.size(); ++i) {
        if (!kept_shadow[i]) {
          const int32_t tfid = tmp_frames[i];
          if (tfid >= 0 && static_cast<size_t>(tfid) < frame_direct_layout_.size()) {
            frame_direct_layout_[static_cast<size_t>(tfid)].active = false;
          }
          free_l2_frames_.push_back(tfid);
        }
      }
    }
  }

  /* Stage 2: Warm-fill hottest non-L1 experts into L2 2MB-HugePage frames (reusing any already-in-L2!). */
  uint32_t l2_loaded = 0;
  uint32_t l2_reused = 0;

  while (cursor < entries.size() && (l2_loaded + l2_reused) < max_l2_prewarm) {
    io_jobs_.clear();
    const size_t max_io = std::min<size_t>({static_cast<size_t>(256u),
                                            static_cast<size_t>(max_l2_prewarm - (l2_loaded + l2_reused)),
                                            free_l2_frames_.size()});
    while (cursor < entries.size() && (l2_loaded + l2_reused) + io_jobs_.size() < max_l2_prewarm) {
      const auto& e = entries[cursor];
      if (e.layer_id >= num_moe_layers_ || e.expert_id >= experts_per_layer_) {
        ++cursor;
        continue;
      }
      if (expert_cache.is_resident(e.layer_id, e.expert_id)) {
        ++cursor;
        continue;
      }
      const size_t gid = static_cast<size_t>(e.layer_id) * experts_per_layer_ + e.expert_id;
      if (expert_meta_[gid].l2_frame >= 0) {
        /* Already resident in L2 from cold-start warmup: promote metadata in-place with 0 NVMe I/O! */
        unmark_frame_shadow(expert_meta_[gid].l2_frame);
        expert_meta_[gid].tier_queue = (expert_meta_[gid].base_heat >= 0.85f) ? 1u : 0u;
        ++l2_reused;
        ++cursor;
        continue;
      }
      if (io_jobs_.size() >= max_io) break;
      ++cursor;
      const auto* l3src = loader_->find_expert_l3_source(e.layer_id, e.expert_id);
      if (!l3src) continue;
      L3ReadJob job{};
      job.layer_id = e.layer_id;
      job.expert_id = e.expert_id;
      job.src = l3src;
      io_jobs_.push_back(job);
    }
    if (io_jobs_.empty()) {
      if (free_l2_frames_.empty()) {
        /* No free frames left for NVMe loads, but keep scanning only if entries remain for in-place L2 hits. */
        if (cursor < entries.size()) {
          ++cursor;
          continue;
        }
      }
      break;
    }

    for (auto& job : io_jobs_) {
      const int32_t fid = free_l2_frames_.back();
      free_l2_frames_.pop_back();
      ++stats_.experts_l2_used;
      frame_to_gid_[static_cast<size_t>(fid)] = -1;
      job.frame_id = fid;
    }

    if (!run_sync_io_batch()) {
      for (const auto& job : io_jobs_) {
        const int32_t fid = job.frame_id;
        const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
        release_failed_l3_frame(fid, gid);
      }
      break;
    }
    for (const auto& job : io_jobs_) {
      const int32_t fid = job.frame_id;
      const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
      frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
      expert_meta_[gid].l2_frame = fid;
      /* S3-FIFO: protect only the top Zipfian core (base_heat >= 0.85) at boot; keep mid/cold preload
       * frames probationary so active-session prompt experts never thrash against untouched boot frames! */
      expert_meta_[gid].tier_queue = (expert_meta_[gid].base_heat >= 0.85f) ? 1u : 0u;
    }
    l2_loaded += static_cast<uint32_t>(io_jobs_.size());
  }

  stats_.expert_prewarmed_l1 += l1_loaded;
  stats_.expert_prewarmed_l2 += l2_loaded;
  const uint32_t out_l2 = hotset_mode ? (l2_loaded + l2_reused) : l2_loaded;
  if (out_l1_loaded) *out_l1_loaded = l1_loaded;
  if (out_l2_loaded) *out_l2_loaded = out_l2;
  return (l1_loaded > 0 || out_l2 > 0);
}



uint32_t ShuttlePager::prewarm_layer_range_l2(uint32_t layer_begin,
                                              uint32_t layer_end,
                                              uint32_t experts_per_layer_count) {
  if (!l3_expert_mode_ || !loader_ || l2_total_frames_ == 0 || layer_begin >= layer_end ||
      layer_begin >= num_moe_layers_) {
    return 0;
  }
  drain_l3_prefetch();
  const uint32_t clamped_end = std::min(layer_end, num_moe_layers_);
  const uint32_t clamped_e = std::min(experts_per_layer_count, experts_per_layer_);
  io_jobs_.clear();
  for (uint32_t lid = layer_begin; lid < clamped_end; ++lid) {
    for (uint32_t eid = 0; eid < clamped_e; ++eid) {
      const size_t gid = static_cast<size_t>(lid) * experts_per_layer_ + eid;
      if (expert_meta_[gid].l2_frame >= 0) continue;
      const auto* l3src = loader_->find_expert_l3_source(lid, eid);
      if (!l3src) continue;
      L3ReadJob job{};
      job.layer_id = lid;
      job.expert_id = eid;
      job.src = l3src;
      io_jobs_.push_back(job);
    }
  }
  if (io_jobs_.empty() || free_l2_frames_.size() < io_jobs_.size()) {
    io_jobs_.clear();
    return 0;
  }
  auto batch = std::make_shared<IoBatch>();
  batch->jobs = io_jobs_;
  batch->job_failed = std::make_unique<std::atomic<uint8_t>[]>(batch->jobs.size());
  for (size_t i = 0; i < batch->jobs.size(); ++i) batch->job_failed[i].store(0u, std::memory_order_relaxed);
  batch->job_published.assign(batch->jobs.size(), 0u);
  batch->job_to_miss_idx.assign(batch->jobs.size(), -1);
  batch->ready_queue.reserve(batch->jobs.size());
  l3_newly_ready_scratch_.reserve(batch->jobs.size());

  bool prewarm_committed = false;
  struct PrewarmRollbackGuard {
    ShuttlePager* self;
    bool& committed;
    ~PrewarmRollbackGuard() noexcept {
      if (committed) return;
      for (const auto& job : self->io_jobs_) {
        if (job.frame_id >= 0) {
          self->release_failed_l3_frame(job.frame_id, SIZE_MAX);
        }
      }
      self->io_jobs_.clear();
    }
  } prewarm_rollback{this, prewarm_committed};

  for (size_t i = 0; i < io_jobs_.size(); ++i) {
    auto& job = io_jobs_[i];
    const int32_t fid = free_l2_frames_.back();
    free_l2_frames_.pop_back();
    ++stats_.experts_l2_used;
    frame_to_gid_[static_cast<size_t>(fid)] = -1;
    job.frame_id = fid;
    job.handle = build_l2_handle(fid, *job.src, /*from_l3=*/true);
    batch->jobs[i] = job;
  }
  (void)plan_direct_dma_batch(*batch);
  batch->remaining.store(batch->jobs.size(), std::memory_order_release);
  io_batch_t0_ns_ = pal::monotonic_ns();
  batch->t0_ns = io_batch_t0_ns_;
  io_batch_active_ = true;
  io_batch_is_prefetch_ = false;
  publish_and_wake_io_batch(batch, &prewarm_committed);
  {
    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [&]() { return batch->remaining.load(std::memory_order_acquire) == 0; });
  }
  io_batch_active_ = false;
  stats_.l3_coalesced_reads += batch->reads.load(std::memory_order_relaxed);
  stats_.l3_raw_slices += batch->slices.load(std::memory_order_relaxed);
  if (batch->failed.load(std::memory_order_acquire)) {
    for (const auto& job : io_jobs_) {
      const int32_t fid = job.frame_id;
      const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
      release_failed_l3_frame(fid, gid);
    }
    return 0;
  }
  for (const auto& job : io_jobs_) {
    const int32_t fid = job.frame_id;
    const size_t gid = static_cast<size_t>(job.layer_id) * experts_per_layer_ + job.expert_id;
    frame_to_gid_[static_cast<size_t>(fid)] = static_cast<int32_t>(gid);
    expert_meta_[gid].l2_frame = fid;
    expert_meta_[gid].score = 1.0f;
    expert_meta_[gid].base_heat = 2.0f;
    expert_meta_[gid].tier_queue = 1u;
  }
  const uint32_t loaded = static_cast<uint32_t>(io_jobs_.size());
  stats_.expert_prewarmed_l2 += loaded;
  return loaded;
}

}  // namespace loom::memory
