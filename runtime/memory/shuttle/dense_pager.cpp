#include "memory/shuttle_pager.hpp"
#include "memory/cache_paths.hpp"
#include "memory/shuttle/shuttle_io_util.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

namespace loom::memory {

/* ============================================================================
 * 1. 3-Tier Dense/Attention Layer Pager
 * ============================================================================ */

bool ShuttlePager::init_layer_pager(uint32_t num_layers,
                                    uint64_t l1_layer_budget_bytes,
                                    uint64_t l2_layer_budget_bytes,
                                    bool prefer_spill_dsa_first,
                                    uint64_t* vram_tracker) {
  vram_tracker_ = vram_tracker;
  l1_layer_budget_ = l1_layer_budget_bytes;
  l2_layer_budget_ = l2_layer_budget_bytes;
  prefer_spill_dsa_first_ = prefer_spill_dsa_first;
  has_paged_layers_ = false;
  max_paged_layer_bytes_ = 0;
  layers_.assign(num_layers, LayerRecord{});
  stats_.layers_l1 = 0;
  stats_.layers_l2 = 0;
  stats_.layers_l3 = 0;
  stats_.layers_l1_bytes = 0;
  stats_.layers_l2_bytes = 0;
  stats_.layers_l3_bytes = 0;
  return true;
}

bool ShuttlePager::register_dense_layer(uint32_t layer_id,
                                        bool is_swa,
                                        const void* host_blob,
                                        size_t blob_bytes,
                                        void** out_permanent_l1_ptr) {
  if (layer_id >= layers_.size() || !host_blob || blob_bytes == 0) return false;
  if (out_permanent_l1_ptr) *out_permanent_l1_ptr = nullptr;

  LayerRecord& rec = layers_[layer_id];
  rec.layer_id = layer_id;
  rec.is_swa = is_swa;
  rec.blob_bytes = blob_bytes;

  const uint32_t num_layers = static_cast<uint32_t>(layers_.size());
  const bool forced_l3 = (hw_.force_l3_layers > 0 && layer_id + hw_.force_l3_layers >= num_layers);
  const bool forced_l2 = !forced_l3 && (hw_.force_l2_layers > 0 && layer_id + hw_.force_l2_layers >= num_layers);

  Tier chosen = Tier::kL1Vram;
  if (forced_l3) {
    chosen = Tier::kL3Nvme;
  } else if (forced_l2) {
    chosen = Tier::kL2HostRam;
  } else if (prefer_spill_dsa_first_ && !is_swa &&
             (stats_.layers_l1_bytes + blob_bytes > l1_layer_budget_ ||
              (l1_layer_budget_ > 0 &&
               stats_.layers_l1_bytes + static_cast<uint64_t>(num_layers - layer_id) * blob_bytes >
                   l1_layer_budget_))) {
    chosen = Tier::kL2HostRam;
  } else if (stats_.layers_l1_bytes + blob_bytes > l1_layer_budget_) {
    chosen = Tier::kL2HostRam;
  }

  if (chosen == Tier::kL1Vram) {
    void* d_ptr = nullptr;
    if (loom_cuda_malloc(&d_ptr, blob_bytes) == 0 && d_ptr) {
      if (loom_cuda_memcpy_h2d(nullptr, d_ptr, host_blob, blob_bytes) == 0 &&
          loom_cuda_stream_sync(nullptr) == 0) {
        rec.tier = Tier::kL1Vram;
        rec.l1_ptr = d_ptr;
        ++stats_.layers_l1;
        stats_.layers_l1_bytes += blob_bytes;
        if (vram_tracker_) *vram_tracker_ += blob_bytes;
        if (out_permanent_l1_ptr) *out_permanent_l1_ptr = d_ptr;
        return true;
      }
      loom_cuda_free(d_ptr);
    }
    chosen = Tier::kL2HostRam;
  }

  if (chosen == Tier::kL2HostRam && stats_.layers_l2_bytes + blob_bytes <= l2_layer_budget_) {
    const size_t alloc_b = static_cast<size_t>(align_up_u64(blob_bytes, kHugePageBytes));
    void* h_ptr = pal::alloc_hugepages_2mb(alloc_b);
    if (h_ptr) {
      std::memcpy(h_ptr, host_blob, blob_bytes);
      bool pinned = (loom_cuda_host_register(h_ptr, alloc_b) == 0);
      rec.tier = Tier::kL2HostRam;
      rec.l2_huge_ptr = h_ptr;
      rec.l2_alloc_bytes = alloc_b;
      rec.l2_pinned = pinned;
      ++stats_.layers_l2;
      stats_.layers_l2_bytes += blob_bytes;
      has_paged_layers_ = true;
      if (blob_bytes > max_paged_layer_bytes_) max_paged_layer_bytes_ = blob_bytes;
      return true;
    }
  }

  if (!pal::is_valid_file(l3_layers_wr_fd_)) {
    std::string dir = hw_.l3_cache_dir;
    if (dir.empty()) {
      const std::string root = loom_cache_root();
      if (root.empty()) {
        std::fprintf(stderr,
                     "[Loom][Shuttle] ERROR: L3 layer spill requires LOOM_L3_CACHE_DIR or a writable cache root\n");
        return false;
      }
      dir = root + "/shuttle_l3";
    }
    static std::atomic<uint64_t> g_l3_spill_seq{0};
    const std::string probe_path = dir + "/.loom_spill_probe";
    if (!ensure_cache_parent_dir(probe_path)) {
      std::fprintf(stderr, "[Loom][Shuttle] ERROR: Failed to create private L3 spill directory %s\n",
                   dir.c_str());
      l3_layers_path_.clear();
      return false;
    }
    const unsigned long long pid = static_cast<unsigned long long>(pal::current_pid());
    const unsigned long long nonce = static_cast<unsigned long long>(pal::monotonic_ns());
    l3_layers_wr_fd_ = pal::kInvalidFileHandle;
    for (int attempt = 0; attempt < 64; ++attempt) {
      const uint64_t seq = g_l3_spill_seq.fetch_add(1u, std::memory_order_relaxed);
      char fname[160];
      std::snprintf(fname, sizeof(fname), "/shuttle_layers_l3_%llu_%llu_%llu.bin",
                    pid, nonce, static_cast<unsigned long long>(seq));
      l3_layers_path_ = dir + fname;
      l3_layers_wr_fd_ = pal::open_readwrite_exclusive(l3_layers_path_);
      if (pal::is_valid_file(l3_layers_wr_fd_)) {
        break;
      }
    }
    std::error_code ec;
    if (!pal::is_valid_file(l3_layers_wr_fd_)) {
      std::fprintf(stderr, "[Loom][Shuttle] ERROR: Failed to create L3 layer spill file %s\n",
                   l3_layers_path_.c_str());
      l3_layers_path_.clear();
      return false;
    }
    l3_layers_direct_fd_ = pal::open_readonly_direct(l3_layers_path_);
    if (pal::is_valid_file(l3_layers_direct_fd_) &&
        !pal::same_file(l3_layers_wr_fd_, l3_layers_direct_fd_)) {
      pal::close_file(l3_layers_direct_fd_);
      l3_layers_direct_fd_ = pal::kInvalidFileHandle;
    }
    /* Unlink immediately after opening both handles so the OS reclaims spill storage even on crash.
     * Keep l3_layers_path_ when remove() fails (e.g. WSL2 DrvFS/NFS busy open fd) so reset() retries
     * deletion after closing the descriptors. */
    std::filesystem::remove(l3_layers_path_, ec);
    if (!ec) {
      l3_layers_path_.clear();
    }
    l3_layers_cursor_ = 0;
  }

  const size_t io_bytes = static_cast<size_t>(align_up_u64(blob_bytes, kAlign4K));
  const uint64_t off = l3_layers_cursor_;
  if (!pwrite_exact_fd(l3_layers_wr_fd_, host_blob, blob_bytes, off)) {
    return false;
  }
  if (io_bytes > blob_bytes) {
    std::vector<uint8_t> pad(io_bytes - blob_bytes, 0u);
    if (!pwrite_exact_fd(l3_layers_wr_fd_, pad.data(), pad.size(), off + blob_bytes)) {
      return false;
    }
  }
  l3_layers_cursor_ += io_bytes;

  rec.tier = Tier::kL3Nvme;
  rec.l3_file_offset = off;
  rec.l3_io_bytes = io_bytes;
  ++stats_.layers_l3;
  stats_.layers_l3_bytes += blob_bytes;
  has_paged_layers_ = true;
  if (blob_bytes > max_paged_layer_bytes_) max_paged_layer_bytes_ = blob_bytes;
  return true;
}

bool ShuttlePager::finalize_layer_pager() {
  if (!has_paged_layers_) {
    return true;
  }
  if (pal::is_valid_file(l3_layers_wr_fd_)) {
    pal::sync_file(l3_layers_wr_fd_);
  }

  const size_t ring_b = static_cast<size_t>(align_up_u64(max_paged_layer_bytes_, kAlign4K));
  d_layer_ring_bytes_ = ring_b;
  for (int i = 0; i < 2; ++i) {
    if (loom_cuda_malloc(&d_layer_ring_[i], ring_b) != 0 || !d_layer_ring_[i] ||
        loom_cuda_event_create(&ev_layer_ready_[i]) != 0 ||
        loom_cuda_event_create(&ev_layer_consumed_[i]) != 0) {
      return false;
    }
    if (vram_tracker_) *vram_tracker_ += ring_b;
    stats_.layer_ring_vram_bytes += ring_b;
    ring_layer_[i] = -1;
    ring_in_use_[i] = false;
    ring_has_consumer_event_[i] = false;
  }

  if (stats_.layers_l3 > 0) {
    const size_t hp_b = static_cast<size_t>(align_up_u64(ring_b, kHugePageBytes));
    h_layer_stage_bytes_ = hp_b;
    for (int i = 0; i < 2; ++i) {
      h_layer_stage_[i] = pal::alloc_hugepages_2mb(hp_b);
      if (!h_layer_stage_[i]) return false;
      h_layer_stage_pinned_[i] = (loom_cuda_host_register(h_layer_stage_[i], hp_b) == 0);
    }
    layer_l3_bounce_cap_ = 2ULL * 1024 * 1024;
    layer_l3_bounce_ = pal::alloc_aligned_4k(layer_l3_bounce_cap_);
  }
  return true;
}

int32_t ShuttlePager::next_paged_after(uint32_t layer_id) const {
  for (uint32_t l = layer_id + 1; l < layers_.size(); ++l) {
    if (layers_[l].tier != Tier::kL1Vram) return static_cast<int32_t>(l);
  }
  return -1;
}

bool ShuttlePager::read_l3_layer_into_host(const LayerRecord& rec, void* dst_4k_aligned) {
  if (rec.tier != Tier::kL3Nvme || !dst_4k_aligned) return false;
  const uint32_t n_thr = (rec.l3_io_bytes >= 16ULL * 1024 * 1024) ? 4u : 1u;
  if (n_thr == 1u) {
    return pal::pread_direct_unaligned(l3_layers_direct_fd_, l3_layers_wr_fd_, dst_4k_aligned,
                                       rec.l3_io_bytes, rec.l3_file_offset,
                                       static_cast<uint8_t*>(layer_l3_bounce_), layer_l3_bounce_cap_);
  }
  std::atomic<bool> ok{true};
  std::vector<std::thread> ths;
  ths.reserve(n_thr);
  const size_t total_pages = rec.l3_io_bytes / kAlign4K;
  for (uint32_t t = 0; t < n_thr; ++t) {
    const size_t p0 = (total_pages * t) / n_thr;
    const size_t p1 = (total_pages * (t + 1)) / n_thr;
    const size_t byte_off = p0 * kAlign4K;
    const size_t byte_len = (p1 - p0) * kAlign4K;
    if (byte_len == 0) continue;
    ths.emplace_back([&, byte_off, byte_len]() {
      uint8_t* dst = static_cast<uint8_t*>(dst_4k_aligned) + byte_off;
      if (!pal::pread_direct_unaligned(l3_layers_direct_fd_, l3_layers_wr_fd_, dst,
                                       byte_len, rec.l3_file_offset + byte_off,
                                       dst, kAlign4K)) {
        ok.store(false, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : ths) th.join();
  return ok.load(std::memory_order_relaxed);
}

bool ShuttlePager::prefetch_layer_into_slot(uint32_t layer_id, int slot, void* copy_stream) {
  if (layer_id >= layers_.size() || slot < 0 || slot > 1 || ring_in_use_[slot]) return false;
  if (ring_layer_[slot] == static_cast<int32_t>(layer_id)) return true;

  const LayerRecord& rec = layers_[layer_id];
  if (rec.tier == Tier::kL1Vram) return true;

  if (rec.tier == Tier::kL2HostRam) {
    if (ring_has_consumer_event_[slot]) {
      if (loom_cuda_stream_wait_event(copy_stream, ev_layer_consumed_[slot]) != 0) return false;
    }
    if (loom_cuda_memcpy_h2d(copy_stream, d_layer_ring_[slot], rec.l2_huge_ptr, rec.blob_bytes) != 0) {
      return false;
    }
    if (loom_cuda_event_record(ev_layer_ready_[slot], copy_stream) != 0) return false;
    loom_cuda_stream_query(copy_stream);
    ring_layer_[slot] = static_cast<int32_t>(layer_id);
    ++stats_.layer_l2_pageins;
    return true;
  }

  if (rec.tier == Tier::kL3Nvme) {
    if (ring_layer_[slot] >= 0) {
      if (loom_cuda_event_sync(ev_layer_ready_[slot]) != 0) return false;
    }
    if (!read_l3_layer_into_host(rec, h_layer_stage_[slot])) return false;
    if (ring_has_consumer_event_[slot]) {
      if (loom_cuda_stream_wait_event(copy_stream, ev_layer_consumed_[slot]) != 0) return false;
    }
    if (loom_cuda_memcpy_h2d(copy_stream, d_layer_ring_[slot], h_layer_stage_[slot], rec.blob_bytes) != 0) {
      return false;
    }
    if (loom_cuda_event_record(ev_layer_ready_[slot], copy_stream) != 0) return false;
    loom_cuda_stream_query(copy_stream);
    ring_layer_[slot] = static_cast<int32_t>(layer_id);
    ++stats_.layer_l3_pageins;
    return true;
  }
  return false;
}

void ShuttlePager::begin_forward_step(void* copy_stream) {
  if (!has_paged_layers_) return;
  for (uint32_t l = 0; l < layers_.size(); ++l) {
    if (layers_[l].tier != Tier::kL1Vram) {
      if (ring_layer_[0] != static_cast<int32_t>(l) && ring_layer_[1] != static_cast<int32_t>(l)) {
        const int s = ring_in_use_[next_ring_slot_] ? (1 - next_ring_slot_) : next_ring_slot_;
        prefetch_layer_into_slot(l, s, copy_stream);
      }
      break;
    }
  }
}

LayerLease ShuttlePager::acquire_layer(uint32_t layer_id, void* compute_stream, void* copy_stream) {
  LayerLease lease{};
  lease.layer_id = layer_id;
  if (layer_id >= layers_.size()) return lease;

  const LayerRecord& rec = layers_[layer_id];
  if (rec.tier == Tier::kL1Vram) {
    if (has_paged_layers_) {
      const int32_t np = next_paged_after(layer_id);
      if (np >= 0 && ring_layer_[0] != np && ring_layer_[1] != np) {
        const int s = !ring_in_use_[next_ring_slot_] ? next_ring_slot_ : (1 - next_ring_slot_);
        if (!ring_in_use_[s]) {
          prefetch_layer_into_slot(static_cast<uint32_t>(np), s, copy_stream);
        }
      }
    }
    lease.l1_ptr = rec.l1_ptr;
    lease.ring_slot = -1;
    lease.rebound = false;
    lease.ok = (rec.l1_ptr != nullptr);
    return lease;
  }

  int slot = -1;
  if (ring_layer_[0] == static_cast<int32_t>(layer_id)) slot = 0;
  else if (ring_layer_[1] == static_cast<int32_t>(layer_id)) slot = 1;
  else {
    slot = !ring_in_use_[next_ring_slot_] ? next_ring_slot_ : (1 - next_ring_slot_);
    if (!prefetch_layer_into_slot(layer_id, slot, copy_stream)) {
      return lease;
    }
  }

  if (loom_cuda_stream_wait_event(compute_stream, ev_layer_ready_[slot]) != 0) {
    return lease;
  }
  ring_in_use_[slot] = true;
  next_ring_slot_ = 1 - slot;

  const int32_t np = next_paged_after(layer_id);
  if (np >= 0 && ring_layer_[1 - slot] != np) {
    prefetch_layer_into_slot(static_cast<uint32_t>(np), 1 - slot, copy_stream);
  }

  lease.l1_ptr = d_layer_ring_[slot];
  lease.ring_slot = slot;
  lease.rebound = true;
  lease.ok = true;
  return lease;
}

void ShuttlePager::release_layer(const LayerLease& lease, void* compute_stream) {
  if (lease.ring_slot < 0 || lease.ring_slot > 1) return;
  loom_cuda_event_record(ev_layer_consumed_[lease.ring_slot], compute_stream);
  ring_has_consumer_event_[lease.ring_slot] = true;
  ring_in_use_[lease.ring_slot] = false;
}



}  // namespace loom::memory
