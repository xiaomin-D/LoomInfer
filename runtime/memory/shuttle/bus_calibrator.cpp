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

ShuttlePager::~ShuttlePager() {
  reset();
}

uint64_t ShuttlePager::compute_os_ram_reserve_bytes(uint64_t total_ram_bytes, bool unified_memory) {
  if (total_ram_bytes <= 8ULL * 1024 * 1024 * 1024) {
    return total_ram_bytes / 4ULL;
  }
  if (unified_memory) {
    /* Apple Silicon UMA shares physical RAM with Metal working set: keep 18% clamped [4 GiB, 14 GiB]. */
    return std::clamp<uint64_t>((total_ram_bytes * 18ULL) / 100ULL,
                                4ULL * 1024 * 1024 * 1024,
                                14ULL * 1024 * 1024 * 1024);
  }
  /* Discrete GPUs (Linux / WSL2 / WDDM): pinned host allocations are unevictable,
   * so reserve 22% clamped to [6 GiB, 26 GiB] to prevent swap thrashing. */
  return std::clamp<uint64_t>((total_ram_bytes * 22ULL) / 100ULL,
                              6ULL * 1024 * 1024 * 1024,
                              26ULL * 1024 * 1024 * 1024);
}

ShuttleProfile ShuttlePager::probe_hardware_from_env() {
  ShuttleProfile hw{};
  const auto tc = runtime::current_tuning_config();

  hw.unified_memory = (loom_device_is_unified_memory() != 0);
  if (hw.unified_memory) {
    /* 2-Tier UMA degeneration (B_PCIe -> inf): L1 and L2 share physical unified memory. */
    hw.bw_l2_pcie_gbps = 1000.0;
    hw.lazy_exclusive = false;
  }

  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0 && total_vram > 0) {
    hw.l1_total_bytes = total_vram;
    /* Adaptive driver / compositor VRAM safety margin across consumer GPUs. */
    uint64_t driver_margin = 768ULL * 1024 * 1024;
    uint64_t safety_res = 384ULL * 1024 * 1024;
    if (total_vram >= 28ULL * 1024 * 1024 * 1024) {
      driver_margin = 2048ULL * 1024 * 1024;
      safety_res = 768ULL * 1024 * 1024;
    } else if (total_vram >= 14ULL * 1024 * 1024 * 1024) {
      driver_margin = 1280ULL * 1024 * 1024;
      safety_res = 512ULL * 1024 * 1024;
    }
    if (tc.vram_headroom_mib.has_value() && *tc.vram_headroom_mib >= 256) {
      driver_margin = static_cast<uint64_t>(*tc.vram_headroom_mib) * 1024ULL * 1024ULL;
    }
    const uint64_t safe_total = (total_vram > driver_margin) ? (total_vram - driver_margin) : (total_vram / 2);
    hw.l1_budget_bytes = std::min(free_vram, safe_total);
    hw.l1_safety_reserve = safety_res;
  }

  hw.l2_total_bytes = pal::probe_total_host_ram_bytes();
  const uint64_t os_reserve = compute_os_ram_reserve_bytes(hw.l2_total_bytes, hw.unified_memory);
  hw.l2_budget_bytes = (hw.l2_total_bytes > os_reserve) ? (hw.l2_total_bytes - os_reserve) : (hw.l2_total_bytes / 2);

  /* Explicit hardware-simulation or deployment overrides */
  if (tc.vram_budget_gib.has_value()) {
    hw.l1_budget_bytes = static_cast<uint64_t>(*tc.vram_budget_gib * 1024.0 * 1024.0 * 1024.0);
    hw.simulated_vram_cap = true;
    hw.l1_safety_reserve = std::min<uint64_t>(512ULL * 1024 * 1024, hw.l1_budget_bytes / 12ULL);
  }

  if (tc.ram_budget_gib.has_value()) {
    hw.l2_budget_bytes = static_cast<uint64_t>(*tc.ram_budget_gib * 1024.0 * 1024.0 * 1024.0);
    hw.simulated_ram_cap = true;
  }

  if (tc.l2_expert_gib.has_value()) {
    hw.l2_expert_budget_bytes = static_cast<uint64_t>(*tc.l2_expert_gib * 1024.0 * 1024.0 * 1024.0);
  }

  hw.l3_prefix_budget_bytes = static_cast<uint64_t>(tc.l3_prefix_gib * 1024.0 * 1024.0 * 1024.0);
  hw.prewarm_l2_budget_bytes = static_cast<uint64_t>(tc.shuttle_prewarm_gib * 1024.0 * 1024.0 * 1024.0);

  if (tc.l3_io_threads.has_value() && *tc.l3_io_threads >= 1) {
    hw.l3_io_threads = static_cast<uint32_t>(std::min<int32_t>(*tc.l3_io_threads, 32));
  }
  hw.force_l2_layers = tc.force_l2_layers;
  hw.force_l3_layers = tc.force_l3_layers;
  if (tc.exclusive_l1_l2.has_value()) hw.exclusive_l1_l2 = *tc.exclusive_l1_l2;
  if (tc.shuttle_lazy_exclusive.has_value()) hw.lazy_exclusive = *tc.shuttle_lazy_exclusive;
  if (tc.shuttle_calibrate.has_value()) hw.enable_auto_calibrate = *tc.shuttle_calibrate;
  if (!tc.l3_cache_dir.empty()) {
    hw.l3_cache_dir = tc.l3_cache_dir;
  }

  return hw;
}

void ShuttlePager::refresh_auto_lookahead_depths() {
  /* M16 Early-Launch Zero-Thrash Lookahead: launching right after cpu_moe gives ~300 us overlap window ->
   * K=3 (11.4 MB / 54 GB/s = 211 us) fits cleanly on PCIe 5.0! */
  if (hw_.bw_l2_pcie_gbps >= 38.0) {
    hw_.auto_l2_to_l1_k = 3u;
  } else if (hw_.bw_l2_pcie_gbps >= 18.0) {
    hw_.auto_l2_to_l1_k = 2u;
  } else {
    hw_.auto_l2_to_l1_k = 1u;
  }

  /* Precision-gated L3->L2 prefetch depth: K=2 fits inside ~1.3 ms CPU-MoE+Attention overlap window! */
  const uint32_t l3_k = (hw_.bw_l3_nvme_gbps >= 4.0) ? 2u : 1u;
  hw_.auto_l3_to_l2_k = l3_k;
  if (const auto tc = runtime::current_tuning_config(); tc.l3_lookahead_k.has_value()) {
    hw_.auto_l3_to_l2_k = static_cast<uint32_t>(std::clamp<int32_t>(*tc.l3_lookahead_k, 0, 16));
  }
}

void ShuttlePager::calibrate_buses(void* copy_stream) {
  if (!hw_.enable_auto_calibrate) {
    refresh_auto_lookahead_depths();
    return;
  }

  /* 1. CPU DDR Exclusive Read Micro-Benchmark (128 MiB bypasses even 96 MiB X3D L3 cache, ~5-10 ms!). */
  const size_t cpu_bytes = (hw_.l2_total_bytes > 0 && hw_.l2_total_bytes < 16ULL * 1024 * 1024 * 1024)
                               ? (64ULL * 1024 * 1024)
                               : (128ULL * 1024 * 1024);
  void* cpu_buf = pal::alloc_hugepages_2mb(cpu_bytes);
  if (cpu_buf) {
    auto* u64p = static_cast<const uint64_t*>(cpu_buf);
    const size_t total_u64 = cpu_bytes / sizeof(uint64_t);
    const uint32_t hw_thr = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t n_thr = std::clamp<uint32_t>(hw_thr > 2u ? (hw_thr - 2u) : hw_thr, 1u, 16u);
    std::atomic<uint64_t> sink{0};
    std::atomic<uint32_t> phase{0};
    std::atomic<uint32_t> done_cnt{0};
    std::vector<std::thread> ths;
    ths.reserve(n_thr);
    for (uint32_t t = 0; t < n_thr; ++t) {
      const size_t i0 = (total_u64 * t) / n_thr;
      const size_t i1 = (total_u64 * (t + 1)) / n_thr;
      ths.emplace_back([&, i0, i1]() {
        uint32_t cur = 0;
        while (true) {
          while (phase.load(std::memory_order_acquire) == cur) std::this_thread::yield();
          cur = phase.load(std::memory_order_acquire);
          if (cur == UINT32_MAX) return;
          uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
          size_t i = i0;
          for (; i + 32 <= i1; i += 32) {
            acc0 += u64p[i + 0];
            acc1 += u64p[i + 8];
            acc2 += u64p[i + 16];
            acc3 += u64p[i + 24];
          }
          for (; i < i1; i += 8) acc0 += u64p[i];
          sink.fetch_add(acc0 ^ acc1 ^ acc2 ^ acc3, std::memory_order_relaxed);
          done_cnt.fetch_add(1u, std::memory_order_release);
        }
      });
    }
    uint32_t seq = 0;
    auto run_pass = [&]() {
      done_cnt.store(0u, std::memory_order_relaxed);
      phase.store(++seq, std::memory_order_release);
      while (done_cnt.load(std::memory_order_acquire) < n_thr) std::this_thread::yield();
    };

    run_pass(); /* Warmup TLB, page faults & thread wakeup */
    double best_cpu_gbps = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
      const uint64_t t0 = pal::monotonic_ns();
      run_pass();
      run_pass();
      const uint64_t dt_ns = pal::monotonic_ns() - t0;
      if (dt_ns > 0 && sink.load(std::memory_order_relaxed) != UINT64_MAX) {
        const double gbps = (2.0 * static_cast<double>(cpu_bytes)) / static_cast<double>(dt_ns);
        if (std::isfinite(gbps) && gbps >= 5.0 && gbps <= 500.0 && gbps > best_cpu_gbps) {
          best_cpu_gbps = gbps;
        }
      }
    }
    phase.store(UINT32_MAX, std::memory_order_release);
    for (auto& th : ths) th.join();
    if (best_cpu_gbps > 0.0) {
      hw_.bw_l2_cpu_gbps = best_cpu_gbps;
      hw_.l2_cpu_calibrated = true;
      hw_.buses_calibrated = true;
    }
    pal::free_hugepages_2mb(cpu_buf, cpu_bytes);
  }

  /* 2. Device L1 VRAM D2D Bandwidth Micro-Benchmark (skipped if allocation unavailable). */
  {
    size_t vram_probe_bytes = 16ULL * 1024 * 1024;
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
      /* Size working set (src + dst = 2 * vram_probe_bytes) well above GPU L2 / SLC when VRAM permits. */
      if (free_vram >= 2ULL * 1024 * 1024 * 1024) {
        vram_probe_bytes = 192ULL * 1024 * 1024;
      } else if (free_vram >= 512ULL * 1024 * 1024) {
        vram_probe_bytes = 64ULL * 1024 * 1024;
      }
    }
    constexpr int kVramReps = 4;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    if (loom_cuda_malloc(&d_src, vram_probe_bytes) == 0 && d_src &&
        loom_cuda_malloc(&d_dst, vram_probe_bytes) == 0 && d_dst) {
      if (loom_cuda_memcpy_d2d(copy_stream, d_dst, d_src, vram_probe_bytes) == 0 &&
          loom_cuda_stream_sync(copy_stream) == 0) {
        double best_l1 = 0.0;
        for (int trial = 0; trial < 3; ++trial) {
          const uint64_t t0 = pal::monotonic_ns();
          int rc = 0;
          for (int r = 0; r < kVramReps && rc == 0; ++r) {
            rc = loom_cuda_memcpy_d2d(copy_stream, d_dst, d_src, vram_probe_bytes);
          }
          if (rc == 0) rc = loom_cuda_stream_sync(copy_stream);
          const uint64_t dt_ns = pal::monotonic_ns() - t0;
          if (rc == 0 && dt_ns > 0) {
            /* D2D reads + writes vram_probe_bytes per copy (2x traffic on HBM/GDDR/UMA). */
            const double gbps = (2.0 * static_cast<double>(kVramReps) * static_cast<double>(vram_probe_bytes)) /
                                static_cast<double>(dt_ns);
            if (std::isfinite(gbps) && gbps >= 20.0 && gbps <= 10000.0 && gbps > best_l1) {
              best_l1 = gbps;
            }
          }
        }
        if (best_l1 > 0.0) {
          hw_.bw_l1_gbps = best_l1;
        }
      }
    }
    if (d_dst) loom_cuda_free(d_dst);
    if (d_src) loom_cuda_free(d_src);
  }

  /* 3. PCIe H2D Micro-Benchmark (skipped on Unified Memory architectures where B_PCIe -> inf). */
  if (hw_.unified_memory) {
    hw_.bw_l2_pcie_gbps = 1000.0;
    hw_.pcie_calibrated = true;
    refresh_auto_lookahead_depths();
    return;
  }
  constexpr size_t kPcieProbeBytes = 32ULL * 1024 * 1024;
  constexpr int kPcieReps = 4;
  void* h_pcie = pal::alloc_hugepages_2mb(kPcieProbeBytes);
  void* d_pcie = nullptr;
  if (h_pcie) {
    const bool pinned = (loom_cuda_host_register(h_pcie, kPcieProbeBytes) == 0);
    if (loom_cuda_malloc(&d_pcie, kPcieProbeBytes) == 0 && d_pcie) {
      if (loom_cuda_memcpy_h2d(copy_stream, d_pcie, h_pcie, kPcieProbeBytes) == 0 &&
          loom_cuda_stream_sync(copy_stream) == 0) {
        double best_gbps = 0.0;
        for (int trial = 0; trial < 3; ++trial) {
          const uint64_t t0 = pal::monotonic_ns();
          int rc = 0;
          for (int r = 0; r < kPcieReps && rc == 0; ++r) {
            rc = loom_cuda_memcpy_h2d(copy_stream, d_pcie, h_pcie, kPcieProbeBytes);
          }
          if (rc == 0) rc = loom_cuda_stream_sync(copy_stream);
          const uint64_t dt_ns = pal::monotonic_ns() - t0;
          if (rc == 0 && dt_ns > 0) {
            const double gbps =
                (static_cast<double>(kPcieReps) * static_cast<double>(kPcieProbeBytes)) / static_cast<double>(dt_ns);
            if (std::isfinite(gbps) && gbps >= 2.0 && gbps <= 250.0 && gbps > best_gbps) {
              best_gbps = gbps;
            }
          }
        }
        if (best_gbps > 0.0) {
          hw_.bw_l2_pcie_gbps = best_gbps;
          hw_.pcie_calibrated = true;
          hw_.buses_calibrated = true;
        }
      }
      loom_cuda_free(d_pcie);
    }
    if (pinned) loom_cuda_host_unregister(h_pcie);
    pal::free_hugepages_2mb(h_pcie, kPcieProbeBytes);
  }

  refresh_auto_lookahead_depths();
}

void ShuttlePager::calibrate_nvme_bus(const blocks::SafetensorsLoader& loader) {
  if (!hw_.enable_auto_calibrate) {
    refresh_auto_lookahead_depths();
    return;
  }

  /* Pick the first expert shard with size >= 32 MiB and probe 16 MiB across 4 O_DIRECT threads (~3 ms!). */
  pal::FileHandle probe_dfd = pal::kInvalidFileHandle;
  pal::FileHandle probe_bfd = pal::kInvalidFileHandle;
  uint64_t shard_sz = 0;
  for (const auto& src : loader.expert_l3_sources()) {
    if (!src.gate_proj.present) continue;
    const uint32_t sid = src.gate_proj.w_shard_id;
    const pal::FileHandle dfd = loader.shard_direct_fd(sid);
    const pal::FileHandle bfd = loader.shard_fd(sid);
    const pal::FileHandle check_fd = pal::is_valid_file(dfd) ? dfd : bfd;
    if (!pal::is_valid_file(check_fd)) continue;
    const int64_t fsz = pal::file_size_bytes(check_fd);
    if (fsz >= static_cast<int64_t>(32ULL * 1024 * 1024)) {
      probe_dfd = dfd;
      probe_bfd = bfd;
      shard_sz = static_cast<uint64_t>(fsz);
      break;
    }
  }
  if ((!pal::is_valid_file(probe_dfd) && !pal::is_valid_file(probe_bfd)) || shard_sz < 32ULL * 1024 * 1024) {
    refresh_auto_lookahead_depths();
    return;
  }

  constexpr uint32_t kThreads = 4u;
  constexpr size_t kChunk = 4ULL * 1024 * 1024;
  std::vector<void*> bufs(kThreads, nullptr);
  bool alloc_ok = true;
  for (uint32_t i = 0; i < kThreads; ++i) {
    bufs[i] = pal::alloc_aligned_4k(kChunk);
    if (!bufs[i]) alloc_ok = false;
  }
  if (alloc_ok) {
    std::atomic<bool> ok{true};
    const uint64_t base_off = align_up_u64(4ULL * 1024 * 1024, kAlign4K);
    const uint64_t t0 = pal::monotonic_ns();
    std::vector<std::thread> ths;
    ths.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
      ths.emplace_back([&, t]() {
        const uint64_t off = base_off + static_cast<uint64_t>(t) * kChunk;
        if (!pal::pread_direct_unaligned(probe_dfd, probe_bfd, bufs[t], kChunk, off,
                                         static_cast<uint8_t*>(bufs[t]), kChunk)) {
          ok.store(false, std::memory_order_relaxed);
        }
      });
    }
    for (auto& th : ths) th.join();
    const uint64_t dt_ns = pal::monotonic_ns() - t0;
    if (ok.load(std::memory_order_relaxed) && dt_ns > 0) {
      const double gbps = (static_cast<double>(kThreads) * static_cast<double>(kChunk)) / static_cast<double>(dt_ns);
      if (std::isfinite(gbps) && gbps >= 0.3 && gbps <= 30.0) {
        hw_.bw_l3_nvme_gbps = gbps;
        hw_.nvme_calibrated = true;
        hw_.buses_calibrated = true;
      }
    }
  }
  for (void* b : bufs) pal::free_aligned_4k(b);
  refresh_auto_lookahead_depths();
}

double ShuttlePager::compute_phi(ObjectClass cls,
                                 HorizonKind horizon,
                                 Tier target_tier,
                                 uint64_t size_bytes,
                                 double access_rate_lambda,
                                 const ShuttleProfile& hw) {
  if (size_bytes == 0 || access_rate_lambda <= 0.0) return 0.0;
  const double size_mib = static_cast<double>(size_bytes) / (1024.0 * 1024.0);
  const double size_gb = static_cast<double>(size_bytes) / 1e9;

  double t_miss_ms = 0.0;
  if (target_tier == Tier::kL1Vram) {
    if (cls == ObjectClass::kMoEExpert) {
      const double cpu_ms = (size_gb / std::max(1.0, hw.bw_l2_cpu_gbps)) * 1e3;
      const double gpu_ms = (size_gb / std::max(1.0, hw.bw_l1_gbps)) * 1e3;
      t_miss_ms = std::max(0.0, cpu_ms - gpu_ms);
    } else if (cls == ObjectClass::kKvBlock) {
      t_miss_ms = (size_gb / std::max(1.0, hw.bw_l2_pcie_gbps)) * 1e3 + 0.15;
    } else {
      t_miss_ms = (size_gb / std::max(1.0, hw.bw_l2_pcie_gbps)) * 1e3;
    }
  } else if (target_tier == Tier::kL2HostRam) {
    if (cls == ObjectClass::kEngramTable) {
      t_miss_ms = 2.5;
    } else {
      t_miss_ms = (size_gb / std::max(0.5, hw.bw_l3_nvme_gbps)) * 1e3;
    }
  } else {
    return 0.0;
  }

  double t_hide_ms = 0.0;
  switch (horizon) {
    case HorizonKind::kZero:
      t_hide_ms = 0.0;
      break;
    case HorizonKind::kIntraLayer:
      t_hide_ms = 0.02;
      break;
    case HorizonKind::kCrossLayer:
      t_hide_ms = hw.layer_compute_ms;
      break;
    case HorizonKind::kRequestPre:
      t_hide_ms = 0.50;
      break;
    case HorizonKind::kInfinite:
      t_hide_ms = 10.0 * std::max(0.35, hw.layer_compute_ms);
      break;
  }

  const double unhideable_ms = std::max(0.0, t_miss_ms - t_hide_ms);
  const double unhideable_us = unhideable_ms * 1000.0;
  return (unhideable_us * access_rate_lambda) / std::max(1e-6, size_mib);
}

void ShuttlePager::init(const ShuttleProfile& hw) {
  reset();
  hw_ = hw;
  refresh_auto_lookahead_depths();
  stats_.exclusive_l1_l2 = hw_.exclusive_l1_l2;
  stats_.lazy_exclusive = hw_.exclusive_l1_l2 && hw_.lazy_exclusive;
}

void ShuttlePager::reset() {
  retire_prefetch_to_bg(/*block_until_done=*/true);
  drain_layer_l3_noexcept();
  stop_io_workers();
  dense_l3_pool_.stop();

  for (int i = 0; i < 2; ++i) {
    if (ev_layer_ready_[i]) {
      loom_cuda_event_destroy(ev_layer_ready_[i]);
      ev_layer_ready_[i] = nullptr;
    }
    if (ev_layer_consumed_[i]) {
      loom_cuda_event_destroy(ev_layer_consumed_[i]);
      ev_layer_consumed_[i] = nullptr;
    }
    if (d_layer_ring_[i]) {
      loom_cuda_free(d_layer_ring_[i]);
      if (vram_tracker_ && *vram_tracker_ >= d_layer_ring_bytes_) {
        *vram_tracker_ -= d_layer_ring_bytes_;
      }
      d_layer_ring_[i] = nullptr;
    }
    if (h_layer_stage_[i]) {
      if (h_layer_stage_pinned_[i]) {
        loom_cuda_host_unregister(h_layer_stage_[i]);
        h_layer_stage_pinned_[i] = false;
      }
      pal::free_hugepages_2mb(h_layer_stage_[i], h_layer_stage_bytes_);
      h_layer_stage_[i] = nullptr;
    }
    ring_layer_[i] = -1;
    ring_in_use_[i] = false;
    ring_has_consumer_event_[i] = false;
  }
  d_layer_ring_bytes_ = 0;
  h_layer_stage_bytes_ = 0;
  next_ring_slot_ = 0;

  for (auto& lr : layers_) {
    if (lr.l1_ptr) {
      loom_cuda_free(lr.l1_ptr);
      if (vram_tracker_ && *vram_tracker_ >= lr.blob_bytes) {
        *vram_tracker_ -= lr.blob_bytes;
      }
      lr.l1_ptr = nullptr;
    }
    if (lr.l2_huge_ptr) {
      if (lr.l2_pinned) loom_cuda_host_unregister(lr.l2_huge_ptr);
      pal::free_hugepages_2mb(lr.l2_huge_ptr, lr.l2_alloc_bytes);
      lr.l2_huge_ptr = nullptr;
    }
  }
  layers_.clear();
  has_paged_layers_ = false;
  max_paged_layer_bytes_ = 0;

  if (pal::is_valid_file(l3_layers_direct_fd_)) {
    pal::close_file(l3_layers_direct_fd_);
    l3_layers_direct_fd_ = pal::kInvalidFileHandle;
  }
  if (pal::is_valid_file(l3_layers_wr_fd_)) {
    pal::close_file(l3_layers_wr_fd_);
    l3_layers_wr_fd_ = pal::kInvalidFileHandle;
  }
  if (!l3_layers_path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(l3_layers_path_, ec);
    l3_layers_path_.clear();
  }
  l3_layers_cursor_ = 0;
  if (layer_l3_bounce_) {
    pal::free_aligned_4k(layer_l3_bounce_);
    layer_l3_bounce_ = nullptr;
    layer_l3_bounce_cap_ = 0;
  }

  for (auto& ck : l2_chunks_) {
    if (ck.base) {
      if (ck.cuda_pinned) loom_cuda_host_unregister(ck.base);
      pal::free_hugepages_2mb(ck.base, static_cast<size_t>(ck.alloc_bytes));
      ck.base = nullptr;
    }
  }
  l2_chunks_.clear();
  expert_meta_.clear();
  frame_to_gid_.clear();
  frame_direct_layout_.clear();
  frame_pin_mask_.clear();
  frame_in_l1_shadow_.clear();
  frame_is_rejected_.clear();
  free_l2_frames_.clear();
  transient_l2_frames_.clear();
  rejected_l2_frames_.clear();
  frame_is_transient_.clear();
  shadow_l2_frames_.clear();
  step_l2_victims_.clear();
  step_l2_vic_cursor_ = 0;
  alloc_frame_scratch_.clear();
  fallback_vic_scratch_.clear();
  layer_pinned_frames_.clear();
  layer_transient_l2_frames_.clear();
  promote_pinned_frames_.clear();
  lookahead_pinned_frames_.clear();
  l3_prefetch_pinned_frames_.clear();
  for (int i = 0; i < kDualBusDmaRingSlots; ++i) dualbus_dma_pinned_frames_[i].clear();

  loader_ = nullptr;
  l1_score_fn_ = {};
  l3_expert_mode_ = false;
  direct_dma_enabled_ = false;
  num_moe_layers_ = 0;
  experts_per_layer_ = 0;
  expert_frame_stride_ = 0;
  l2_frames_per_chunk_ = 0;
  l2_total_frames_ = 0;
  l2_protect_layer_begin_ = UINT32_MAX;
  expert_step_ = 0;
  vram_tracker_ = nullptr;
  stats_ = {};
}

uint64_t ShuttlePager::recommended_loader_expert_ram_budget(uint64_t estimated_backbone_bytes,
                                                            uint64_t estimated_total_expert_bytes,
                                                            uint64_t extra_host_reserve_bytes) const {
  if (hw_.l2_expert_budget_bytes > 0) {
    return hw_.l2_expert_budget_bytes;
  }

  /* 2-Tier Unified Memory (Apple Silicon UMA): dense backbone, KV/scratch, and hot experts share ONE pool! */
  if (hw_.unified_memory) {
    uint64_t uma_budget = std::min(hw_.l1_budget_bytes, hw_.l2_budget_bytes);
    if (hw_.simulated_ram_cap && !hw_.simulated_vram_cap) {
      uma_budget = hw_.l2_budget_bytes;
    } else if (hw_.simulated_vram_cap && !hw_.simulated_ram_cap) {
      uma_budget = hw_.l1_budget_bytes;
    }
    const uint64_t kv_scratch_reserve = std::clamp<uint64_t>(
        uma_budget / 16ULL,
        640ULL * 1024 * 1024,
        1536ULL * 1024 * 1024);
    const uint64_t non_expert_reserve =
        estimated_backbone_bytes + kv_scratch_reserve + extra_host_reserve_bytes;
    const uint64_t avail_for_experts =
        (uma_budget > non_expert_reserve + (512ULL * 1024 * 1024))
            ? (uma_budget - non_expert_reserve)
            : (512ULL * 1024 * 1024);
    if (estimated_total_expert_bytes > 0 && estimated_total_expert_bytes <= avail_for_experts) {
      return 0; /* Full-UMA zero-copy fast path: all experts fit cleanly alongside dense weights! */
    }
    return avail_for_experts;
  }

  /* Estimate ONLY the portion of Dense backbone that will actually spill out of L1 VRAM into L2 RAM! */
  const uint64_t l1_needed_for_all_dense = estimated_backbone_bytes + (2200ULL * 1024 * 1024);
  uint64_t spilled_backbone_est = 0ULL;
  if (hw_.force_l2_layers > 0 || hw_.force_l3_layers > 0) {
    spilled_backbone_est = std::min<uint64_t>(estimated_backbone_bytes, hw_.l2_budget_bytes / 3ULL);
  } else if (hw_.l1_budget_bytes < l1_needed_for_all_dense) {
    const uint64_t deficit = l1_needed_for_all_dense - hw_.l1_budget_bytes;
    spilled_backbone_est = std::min<uint64_t>(deficit + (512ULL * 1024 * 1024), estimated_backbone_bytes);
  }

  /* Proportional host reserve for active low-bit KV, Radix prefix, UVA embeddings, CUDA/process RSS, & scratch. */
  const uint64_t kv_prefix_reserve = std::clamp<uint64_t>(
      hw_.l2_budget_bytes / 10ULL,
      2048ULL * 1024 * 1024,
      8192ULL * 1024 * 1024);

  const uint64_t non_expert_reserve =
      spilled_backbone_est + kv_prefix_reserve + extra_host_reserve_bytes;
  const uint64_t remaining_after_reserves =
      (hw_.l2_budget_bytes > non_expert_reserve)
          ? (hw_.l2_budget_bytes - non_expert_reserve)
          : 0ULL;
  const uint64_t low_budget_fallback = std::min<uint64_t>(
      std::max<uint64_t>(2560ULL * 1024 * 1024, (hw_.l2_budget_bytes * 65ULL) / 100ULL),
      remaining_after_reserves);
  /* Never return 0 (Full-L2 passthrough) on tight RAM, while clamping strictly to remaining L2
   * capacity after all reserves whenever >= 512 MiB remains. */
  const uint64_t avail_for_experts =
      (remaining_after_reserves > (2048ULL * 1024 * 1024))
          ? remaining_after_reserves
          : std::max<uint64_t>(512ULL * 1024 * 1024, low_budget_fallback);

  if (!hw_.simulated_ram_cap) {
    /* Allow Full-L2 HugePage when all experts fit with >= 6 GiB KV/prefix headroom above the OS
     * reserve so full-RAM models do not fall back to L3 NVMe demand paging near the boundary. */
    const uint64_t full_l2_kv_reserve = std::min<uint64_t>(kv_prefix_reserve, 6144ULL * 1024 * 1024);
    const uint64_t full_l2_non_expert =
        spilled_backbone_est + full_l2_kv_reserve + extra_host_reserve_bytes;
    const uint64_t full_l2_avail =
        (hw_.l2_budget_bytes > full_l2_non_expert + (2048ULL * 1024 * 1024))
            ? (hw_.l2_budget_bytes - full_l2_non_expert)
            : avail_for_experts;
    if (estimated_total_expert_bytes > 0 && estimated_total_expert_bytes <= full_l2_avail) {
      return 0; /* Full-L2 HugePage fast path: all experts fit cleanly in RAM! */
    }
    if (estimated_total_expert_bytes == 0 && hw_.l2_total_bytes >= 96ULL * 1024 * 1024 * 1024) {
      return 0;
    }
  }
  return avail_for_experts;
}

void ShuttlePager::plan_dense_layer_budgets(uint32_t num_layers,
                                            uint64_t current_vram_used,
                                            uint64_t estimated_backbone_bytes,
                                            uint64_t estimated_max_layer_bytes,
                                            uint64_t reserved_kv_scratch_bytes,
                                            uint64_t& out_l1_layer_budget,
                                            uint64_t& out_l2_layer_budget,
                                            bool& out_prefer_spill_dsa_first) const {
  (void)num_layers;
  out_prefer_spill_dsa_first = false;
  const uint64_t fixed_and_reserve = current_vram_used + reserved_kv_scratch_bytes;
  const uint64_t avail_for_layers_and_moe =
      (hw_.l1_budget_bytes > fixed_and_reserve) ? (hw_.l1_budget_bytes - fixed_and_reserve) : 0ULL;

  const uint64_t ring_bytes = 2ULL * estimated_max_layer_bytes;

  /* 1. Ample VRAM (>= backbone + 1.5 GiB): pin ALL dense layers in L1 (0 paging overhead!). */
  if (hw_.force_l2_layers == 0 && hw_.force_l3_layers == 0 &&
      avail_for_layers_and_moe >= estimated_backbone_bytes + (1536ULL * 1024 * 1024)) {
    out_l1_layer_budget = avail_for_layers_and_moe;
  } else if (hw_.force_l2_layers == 0 && hw_.force_l3_layers == 0 &&
             avail_for_layers_and_moe >= estimated_backbone_bytes &&
             avail_for_layers_and_moe < estimated_backbone_bytes + (1536ULL * 1024 * 1024)) {
    /* 2. Phi-Optimal 8 GiB Frontier: spill smaller DSA layers to L2 ping-pong to keep ~1.2 GiB hot MoE! */
    const double phi_dsa = compute_phi(ObjectClass::kDenseLayer, HorizonKind::kCrossLayer,
                                       Tier::kL1Vram, 95ULL * 1024 * 1024, 1.0, hw_);
    const double phi_hot_moe = compute_phi(ObjectClass::kMoEExpert, HorizonKind::kZero,
                                           Tier::kL1Vram, 3974144ULL, 0.85, hw_);
    if (phi_hot_moe > phi_dsa && avail_for_layers_and_moe > ring_bytes + (1400ULL * 1024 * 1024)) {
      const uint64_t target_moe_reserve = 1280ULL * 1024 * 1024;
      out_l1_layer_budget = avail_for_layers_and_moe - ring_bytes - target_moe_reserve;
      out_prefer_spill_dsa_first = true;
    } else {
      out_l1_layer_budget = avail_for_layers_and_moe;
    }
  } else {
    /* 3. Tight VRAM (< backbone, e.g. 6-8 GiB GPU): reserve 2-slot ping-pong ring AND an ultra-hot
     *    Zipf MoE reserve (spilling smaller DSA layers first!) so 8G GPUs get ~250+ hot L1 MoE slots! */
    const uint64_t after_ring = (avail_for_layers_and_moe > ring_bytes)
                                    ? (avail_for_layers_and_moe - ring_bytes)
                                    : 0ULL;
    const uint64_t moe_reserve =
        (after_ring >= 2560ULL * 1024 * 1024)
            ? std::min<uint64_t>(1152ULL * 1024 * 1024, after_ring / 4ULL)
            : 0ULL;
    out_l1_layer_budget = after_ring - moe_reserve;
    out_prefer_spill_dsa_first = true;
  }

  const uint64_t max_l2_for_layers = std::min<uint64_t>(estimated_backbone_bytes + (512ULL * 1024 * 1024),
                                                        hw_.l2_budget_bytes / 3ULL);
  out_l2_layer_budget = max_l2_for_layers;
}



}  // namespace loom::memory
