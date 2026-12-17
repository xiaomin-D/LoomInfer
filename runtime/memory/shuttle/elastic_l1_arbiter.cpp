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

/* ============================================================================
 * 3. Elastic L1 VRAM Arbiter
 * ============================================================================ */

int32_t ShuttlePager::compute_initial_expert_l1_slots(uint64_t current_vram_used,
                                                      uint64_t slot_bytes,
                                                      size_t total_experts) const {
  if (slot_bytes == 0 || total_experts == 0) return 0;

  const auto tc = runtime::current_tuning_config();
  if (tc.vram_expert_cache_slots.has_value()) {
    return *tc.vram_expert_cache_slots;
  }
  if (tc.vram_expert_cache_gib.has_value()) {
    const double gib = *tc.vram_expert_cache_gib;
    if (gib <= 0.0) return 0;
    const uint64_t req = static_cast<uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
    return static_cast<int32_t>(std::min<uint64_t>(req / slot_bytes, total_experts));
  }

  uint64_t avail = 0;
  const uint64_t floor_reserved = current_vram_used + hw_.l1_safety_reserve;
  if (hw_.l1_budget_bytes > floor_reserved) {
    avail = hw_.l1_budget_bytes - floor_reserved;
  }

  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
    const uint64_t phys_avail = (free_vram > hw_.l1_safety_reserve) ? (free_vram - hw_.l1_safety_reserve) : 0ULL;
    avail = std::min(avail, phys_avail);
  }

  const uint32_t spc = blocks::GpuExpertCache::slots_per_chunk_for_bytes(slot_bytes);
  const uint64_t chunk_b = static_cast<uint64_t>(spc) * slot_bytes;
  const uint64_t num_chunks = avail / chunk_b;
  const uint64_t slots = std::min<uint64_t>(num_chunks * spc, total_experts);
  return static_cast<int32_t>(slots);
}

bool ShuttlePager::ensure_l1_capacity(uint64_t need_bytes,
                                      ObjectClass requester,
                                      blocks::GpuExpertCache& expert_cache,
                                      void* compute_stream,
                                      uint64_t* vram_used_bytes) {
  if (need_bytes == 0 || requester == ObjectClass::kMoEExpert) return true;
  if (expert_cache.capacity_slots() == 0) return true;

  uint64_t deficit = 0;
  const bool large_kv_growth = (need_bytes >= (32ULL << 20));
  const uint64_t budget_margin =
      large_kv_growth ? std::max<uint64_t>(hw_.l1_safety_reserve, 1024ULL * 1024 * 1024)
                      : (256ULL * 1024 * 1024);
  if (vram_used_bytes && hw_.l1_budget_bytes > 0) {
    const uint64_t projected = *vram_used_bytes + need_bytes + budget_margin;
    if (projected > hw_.l1_budget_bytes) {
      deficit = std::max(deficit, projected - hw_.l1_budget_bytes);
    }
  }

  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
    /* On >=24 GiB discrete GPUs (e.g. RTX 5090 32.6 GB WSL2 WDDM where DWM + driver overhead push
     * WDDM shared-memory paging to start around ~30.5 GiB / <2.1 GiB free), preserve >=2.25 GiB
     * free physical VRAM during large KV/scratch growth (>=32 MiB) so WDDM never demotes active
     * VRAM into PCIe Shared Memory during 131K-525K Layer-Major prefill! */
    const uint64_t phys_margin =
        (large_kv_growth && total_vram >= (24ULL << 30))
            ? std::max<uint64_t>(hw_.l1_safety_reserve, 2304ULL * 1024 * 1024)
            : (512ULL * 1024 * 1024);
    const uint64_t min_phys_free = need_bytes + phys_margin;
    if (free_vram < min_phys_free) {
      deficit = std::max(deficit, min_phys_free - free_vram);
    }
  }

  if (deficit == 0) return true;

  loom_cuda_stream_sync(compute_stream);
  const uint64_t freed = expert_cache.shrink_by_bytes(deficit, compute_stream);
  if (freed > 0) {
    ++stats_.l1_elastic_reclaims;
    stats_.l1_elastic_reclaimed_bytes += freed;
    std::fprintf(stderr,
                 "[Loom][Shuttle] Elastic L1 Reclaim: freed %.1f MiB from MoE -> %u slots remain (for cls=%u)\n",
                 static_cast<double>(freed) / (1024.0 * 1024.0),
                 expert_cache.capacity_slots(), static_cast<unsigned>(requester));
  }
  return true;
}

uint32_t ShuttlePager::reclaim_idle_l1_to_experts(blocks::GpuExpertCache& expert_cache,
                                                  uint64_t vram_used_bytes,
                                                  uint32_t max_total_experts) {
  if (expert_cache.slot_bytes() == 0 || max_total_experts == 0) return 0;
  const uint64_t chunk_b = static_cast<uint64_t>(expert_cache.slots_per_chunk()) * expert_cache.slot_bytes();

  uint64_t surplus = 0;
  if (hw_.l1_budget_bytes > vram_used_bytes + hw_.l1_safety_reserve) {
    surplus = hw_.l1_budget_bytes - vram_used_bytes - hw_.l1_safety_reserve;
  }
  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
    /* Align idle L1 expansion floor with ensure_l1_capacity()'s 2304 MiB WDDM paging guard (+320 MiB
     * hysteresis for 1 active sequence's base SWA/DSA KV) on >=24 GiB discrete GPUs so sequence
     * release -> create never oscillates L1 capacity & evicts hot L1 experts! */
    const uint64_t phys_floor =
        (!hw_.unified_memory && !hw_.simulated_vram_cap && total_vram >= (24ULL << 30))
            ? std::max<uint64_t>(hw_.l1_safety_reserve, 2624ULL * 1024 * 1024)
            : hw_.l1_safety_reserve;
    const uint64_t phys_surplus = (free_vram > phys_floor) ? (free_vram - phys_floor) : 0ULL;
    surplus = std::min(surplus, phys_surplus);
  }
  if (surplus < chunk_b) return 0;

  const uint32_t added = expert_cache.grow_by_bytes(surplus, max_total_experts);
  if (added > 0) {
    ++stats_.l1_elastic_expansions;
  }
  return added;
}



}  // namespace loom::memory
