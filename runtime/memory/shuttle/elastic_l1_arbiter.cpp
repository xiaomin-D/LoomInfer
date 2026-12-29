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

namespace {
constexpr uint64_t kLargeKvBudgetMargin = 1ULL << 30;
constexpr uint64_t kLargeKvPhysicalMargin = 2304ULL << 20;
constexpr uint64_t kDecodeHysteresis = 320ULL << 20;
}  // namespace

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

  uint64_t budget_deficit = 0, physical_deficit = 0;
  const bool large_kv_growth = (need_bytes >= (32ULL << 20));
  const uint64_t budget_margin =
      large_kv_growth ? std::max<uint64_t>(hw_.l1_safety_reserve, kLargeKvBudgetMargin)
                      : (256ULL * 1024 * 1024);
  if (vram_used_bytes && hw_.l1_budget_bytes > 0) {
    const uint64_t projected = *vram_used_bytes + need_bytes + budget_margin;
    if (projected > hw_.l1_budget_bytes) {
      budget_deficit = projected - hw_.l1_budget_bytes;
    }
  }

  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
    const uint64_t phys_margin =
        (large_kv_growth && total_vram >= ShuttleProfile::kLargeVramThreshold)
            ? std::max<uint64_t>(hw_.l1_safety_reserve, kLargeKvPhysicalMargin)
            : (512ULL * 1024 * 1024);
    const uint64_t min_phys_free = need_bytes + phys_margin;
    if (free_vram < min_phys_free) {
      physical_deficit = min_phys_free - free_vram;
    }
  }

  const uint64_t deficit = std::max(budget_deficit, physical_deficit);
  if (deficit == 0) return true;

  loom_cuda_stream_sync(compute_stream);
  const uint64_t freed = expert_cache.shrink_by_bytes(deficit, compute_stream);
  if (freed > 0) {
    ++stats_.l1_elastic_reclaims;
    stats_.l1_elastic_reclaimed_bytes += freed;
    std::fprintf(stderr,
                 "[Loom][Shuttle] Elastic L1 Reclaim: freed %.1f MiB from MoE -> %u slots remain (for cls=%u) "
                 "need=%.1f MiB budget_deficit=%.1f MiB physical_deficit=%.1f MiB\n",
                 static_cast<double>(freed) / (1024.0 * 1024.0),
                 expert_cache.capacity_slots(), static_cast<unsigned>(requester),
                 static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(budget_deficit) / (1024.0 * 1024.0),
                 static_cast<double>(physical_deficit) / (1024.0 * 1024.0));
  }
  return true;
}

uint32_t ShuttlePager::reclaim_idle_l1_to_experts(blocks::GpuExpertCache& expert_cache,
                                                  uint64_t vram_used_bytes,
                                                  uint32_t max_total_experts,
                                                  bool active_decode) {
  if (expert_cache.slot_bytes() == 0 || max_total_experts == 0) return 0;
  if (expert_cache.capacity_slots() >= max_total_experts) return 0;
  const uint32_t next_slots = std::min(max_total_experts - expert_cache.capacity_slots(),
                                       expert_cache.slots_per_chunk());
  const uint64_t min_grow_b = static_cast<uint64_t>(next_slots) * expert_cache.slot_bytes();

  // Keep the next KV allocation from immediately evicting the chunks we restore.
  const uint64_t reserve = active_decode
      ? std::max(hw_.l1_safety_reserve, kLargeKvBudgetMargin) + kDecodeHysteresis
      : hw_.l1_safety_reserve;
  if (vram_used_bytes >= hw_.l1_budget_bytes || hw_.l1_budget_bytes - vram_used_bytes <= reserve) return 0;
  uint64_t surplus = hw_.l1_budget_bytes - vram_used_bytes - reserve;
  uint64_t free_vram = 0, total_vram = 0;
  if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
    const uint64_t phys_floor =
        (!hw_.unified_memory && !hw_.simulated_vram_cap && total_vram >= ShuttleProfile::kLargeVramThreshold)
            ? std::max(hw_.l1_safety_reserve, kLargeKvPhysicalMargin) + kDecodeHysteresis
            : hw_.l1_safety_reserve;
    const uint64_t phys_surplus = (free_vram > phys_floor) ? (free_vram - phys_floor) : 0ULL;
    surplus = std::min(surplus, phys_surplus);
  } else if (active_decode) {
    return 0;
  }
  if (surplus < min_grow_b) return 0;

  const uint32_t added = expert_cache.grow_by_bytes(surplus, max_total_experts);
  if (added > 0) {
    ++stats_.l1_elastic_expansions;
  }
  return added;
}



}  // namespace loom::memory
