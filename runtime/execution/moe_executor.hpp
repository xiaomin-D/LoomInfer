#ifndef LOOM_EXECUTION_MOE_EXECUTOR_HPP
#define LOOM_EXECUTION_MOE_EXECUTOR_HPP

#include "loom_cpu_ops.h"
#include "loom_ext_hy4.h"
#include "memory/expert_cache.hpp"
#include "memory/shuttle_pager.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace loom::execution {

/*
 * Zero-Inheritance 3-Tier Host-Planned MoE Dispatch Planner (L1 VRAM <-> L2 RAM <-> L3 NVMe).
 *
 * Ownership & Scope:
 *   - Used directly by `dsv41_flash` (748B MXFP4 3-tier L1/L2/L3 + DSpark speculative
 *     I/O attribution where host routing splits unique experts across L1 GPU hits, L2 RAM,
 *     and async L3 O_DIRECT loads).
 *   - Intentionally NOT forced onto `qwen4_moe` (which uses GPU-indirect fixed-address
 *     expert pointer tables patched between steps for zero-host-sync CUDA Graph execution)
 *     or `hy4_flash` (which uses NVFP4 LatentMoE with double-buffered Path B prefill
 *     staging, Path C Dual-CCD FP64 host reduction, and 1LA transient lookahead views).
 *
 * Responsibilities:
 *   1. Deduplicates routed (token, slot, expert, weight) assignments per unique expert.
 *   2. Splits unique experts into L1 GPU hits vs L2/L3 misses via GpuExpertCache.
 *   3. Dispatches L2 hits + async L3 O_DIRECT loads via ShuttlePager::prepare_layer_experts().
 *   4. Records exact min_tok attribution for TierAwareSpecController and optional cache isolation.
 */
struct MoEAssignRef {
  int32_t tok = 0;
  int32_t slot = 0;
  float weight = 0.0f;
};

struct MoESpecL1Touch {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  int32_t tok = 0;
  float weight = 0.0f;
};

struct MoESpecL3Load {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  int32_t min_tok = 0;
};

struct MoELayerPlan {
  std::vector<int32_t> uniq_eids;
  std::vector<std::vector<MoEAssignRef>> eid_assigns;

  /* L1 GPU resident assignments */
  std::vector<int32_t> l1_eids;                /* Unique L1 expert IDs (1:1 with l1_views) */
  std::vector<blocks::GpuExpertView> l1_views; /* 1:1 with l1_eids */
  std::vector<int32_t> l1_toks;                /* Per-assignment token index */
  std::vector<int32_t> l1_slots;               /* Per-assignment output slot */
  std::vector<int32_t> l1_assign_eids;         /* Per-assignment expert ID (1:1 with l1_slots) */
  std::vector<float> l1_weights;               /* Per-assignment routing weight */

  /* L1-missed unique experts -> resolved by ShuttlePager into L2 hits & L3 misses */
  std::vector<int32_t> missed_eids;
  std::vector<float> missed_weights;
  std::vector<size_t> l2_hit_idxs;
  std::vector<size_t> l3_miss_idxs;
  std::vector<memory::L2ExpertHandle> l2_handles;

  /* Per-layer exact hit counters */
  uint64_t l1_slot_hits = 0;
  uint64_t l2_slot_hits = 0;
  uint64_t l3_slot_misses = 0;
  uint32_t u1_unique = 0;
  uint32_t l2_by_min_tok[16] = {};
  uint32_t l3_by_min_tok[16] = {};

  void reset_for_layer(int32_t num_experts, int32_t total_slots) {
    for (int32_t e : uniq_eids) {
      if (e >= 0 && static_cast<size_t>(e) < eid_assigns.size()) {
        eid_assigns[static_cast<size_t>(e)].clear();
      }
    }
    uniq_eids.clear();
    if (total_slots > 0) {
      uniq_eids.reserve(static_cast<size_t>(total_slots));
    }
    if (num_experts > 0 && static_cast<int32_t>(eid_assigns.size()) < num_experts) {
      eid_assigns.resize(static_cast<size_t>(num_experts));
    }

    l1_eids.clear();
    l1_views.clear();
    l1_toks.clear();
    l1_slots.clear();
    l1_assign_eids.clear();
    l1_weights.clear();
    if (total_slots > 0) {
      l1_toks.reserve(static_cast<size_t>(total_slots));
      l1_slots.reserve(static_cast<size_t>(total_slots));
      l1_assign_eids.reserve(static_cast<size_t>(total_slots));
      l1_weights.reserve(static_cast<size_t>(total_slots));
    }

    missed_eids.clear();
    missed_weights.clear();
    l2_hit_idxs.clear();
    l3_miss_idxs.clear();
    l2_handles.clear();

    l1_slot_hits = 0;
    l2_slot_hits = 0;
    l3_slot_misses = 0;
    u1_unique = 0;
    for (int i = 0; i < 16; ++i) {
      l2_by_min_tok[i] = 0;
      l3_by_min_tok[i] = 0;
    }
  }

  /* Pure-host assignment deduplication (no GPU/Shuttle dependency; deterministic first-seen order). */
  void build_assignments(int32_t num_experts,
                         int32_t num_tokens,
                         int32_t top_k,
                         const int32_t* topk_ids,
                         const float* topk_weights) {
    if (num_experts <= 0 || num_tokens <= 0 || top_k <= 0 || !topk_ids || !topk_weights ||
        num_tokens > std::numeric_limits<int32_t>::max() / top_k) {
      reset_for_layer(num_experts, 0);
      return;
    }
    const int32_t total_slots = num_tokens * top_k;
    reset_for_layer(num_experts, total_slots);
    for (int32_t t = 0; t < num_tokens; ++t) {
      for (int32_t k = 0; k < top_k; ++k) {
        const int32_t slot = t * top_k + k;
        const int32_t eid = topk_ids[static_cast<size_t>(slot)];
        if (eid < 0 || eid >= num_experts) continue;
        auto& vec = eid_assigns[static_cast<size_t>(eid)];
        if (vec.empty()) uniq_eids.push_back(eid);
        vec.push_back({t, slot, topk_weights[static_cast<size_t>(slot)]});
      }
    }
  }
};

class TieredMoEExecutor {
 public:
  static bool plan_layer(uint32_t cache_lid,
                         int32_t num_experts,
                         int32_t num_tokens,
                         int32_t top_k,
                         const int32_t* topk_ids,
                         const float* topk_weights,
                         blocks::GpuExpertCache& expert_cache,
                         memory::ShuttlePager& shuttle,
                         bool isolate_l1,
                         bool isolate_l2,
                         bool track_spec,
                         std::vector<MoESpecL1Touch>* out_l1_touches,
                         std::vector<MoESpecL3Load>* out_l3_loads,
                         MoELayerPlan& plan,
                         float touch_weight_mult = 1.0f,
                         bool prefill_transient = false) {
    plan.build_assignments(num_experts, num_tokens, top_k, topk_ids, topk_weights);

    const int touch_mode = []() {
      int32_t active_mode = 2;
      if (runtime::try_active_cache_touch_mode(active_mode)) {
        return static_cast<int>(active_mode);
      }
      return static_cast<int>(runtime::current_tuning_config().cache_touch_mode);
    }();

    plan.missed_eids.reserve(plan.uniq_eids.size());
    plan.missed_weights.reserve(plan.uniq_eids.size());

    for (int32_t eid : plan.uniq_eids) {
      const auto& arefs = plan.eid_assigns[static_cast<size_t>(eid)];
      float w_sum = 0.0f;
      for (const auto& a : arefs) {
        w_sum += a.weight;
      }
      float touch_w = w_sum;
      if (touch_mode == 1) {
        touch_w = 1.0f;
      } else if (touch_mode == 2) {
        touch_w = static_cast<float>(arefs.size());
      } else if (touch_mode == 3) {
        touch_w = 0.5f * static_cast<float>(arefs.size()) + w_sum;
      }
      touch_w *= touch_weight_mult;
      if (isolate_l1 && out_l1_touches) {
        if (touch_mode == 1) {
          /* Per-expert activation-frequency scoring: commit 1.0 once at min_tok if accepted! */
          if (!arefs.empty()) {
            out_l1_touches->push_back({cache_lid, static_cast<uint32_t>(eid), arefs.front().tok, touch_weight_mult});
          }
        } else {
          for (const auto& a : arefs) {
            const float per_tok_w = (touch_mode == 2)
                                        ? touch_weight_mult
                                        : ((touch_mode == 3) ? (0.5f + a.weight) * touch_weight_mult
                                                             : a.weight * touch_weight_mult);
            out_l1_touches->push_back({cache_lid, static_cast<uint32_t>(eid), a.tok, per_tok_w});
          }
        }
      }
      blocks::GpuExpertView view{};
      const bool hit = (isolate_l1 || prefill_transient)
                           ? expert_cache.lookup_readonly(cache_lid, static_cast<uint32_t>(eid), &view,
                                                          /*record_stats=*/true)
                           : expert_cache.lookup_and_touch(cache_lid, static_cast<uint32_t>(eid), &view,
                                                           /*record_stats=*/true, touch_w);
      if (hit) {
        plan.l1_eids.push_back(eid);
        plan.l1_views.push_back(view);
        for (const auto& a : arefs) {
          plan.l1_toks.push_back(a.tok);
          plan.l1_slots.push_back(a.slot);
          plan.l1_assign_eids.push_back(eid);
          plan.l1_weights.push_back(a.weight);
        }
        plan.l1_slot_hits += arefs.size();
        if (track_spec) ++plan.u1_unique;
      } else {
        plan.missed_eids.push_back(eid);
        plan.missed_weights.push_back(touch_w);
      }
    }

    if (!plan.missed_eids.empty()) {
      if (isolate_l2 && out_l3_loads) {
        out_l3_loads->reserve(out_l3_loads->size() + plan.missed_eids.size());
      }
      if (!shuttle.prepare_layer_experts(cache_lid, plan.missed_eids.data(), plan.missed_eids.size(),
                                         plan.l2_hit_idxs, plan.l2_handles, plan.l3_miss_idxs,
                                         plan.missed_weights.data(), prefill_transient)) {
        return false;
      }
      for (size_t idx : plan.l2_hit_idxs) {
        const int32_t eid = plan.missed_eids[idx];
        const auto& arefs = plan.eid_assigns[static_cast<size_t>(eid)];
        plan.l2_slot_hits += arefs.size();
        if (track_spec && !arefs.empty()) {
          const int32_t mt = std::clamp<int32_t>(arefs.front().tok, 0, 15);
          ++plan.l2_by_min_tok[mt];
        }
      }
      for (size_t idx : plan.l3_miss_idxs) {
        const int32_t eid = plan.missed_eids[idx];
        const auto& arefs = plan.eid_assigns[static_cast<size_t>(eid)];
        plan.l3_slot_misses += arefs.size();
        if (track_spec && !arefs.empty()) {
          const int32_t mt = std::clamp<int32_t>(arefs.front().tok, 0, 15);
          ++plan.l3_by_min_tok[mt];
          if (isolate_l2 && out_l3_loads && mt > 0) {
            out_l3_loads->push_back({cache_lid, static_cast<uint32_t>(eid), mt});
          }
        }
      }
    }
    return true;
  }
};

/*
 * Zero-allocation noexcept RAII scope guard for async MoE execution (CPU thread pool,
 * L3 O_DIRECT I/O, and Dual-Bus PCIe DMA). Guarantees in-flight workers are drained
 * and pinned L2 frames are safely released on BOTH early error returns AND C++ exception
 * unwind (e.g. std::bad_alloc), preventing permanently wedged CPU pools or UAF on DMA!
 */
template <typename CleanupFn>
class ScopedNoexceptGuard {
 public:
  explicit ScopedNoexceptGuard(CleanupFn&& fn) noexcept : fn_(std::move(fn)) {}
  ScopedNoexceptGuard(const ScopedNoexceptGuard&) = delete;
  ScopedNoexceptGuard& operator=(const ScopedNoexceptGuard&) = delete;
  ~ScopedNoexceptGuard() noexcept {
    if (active_) {
      active_ = false;
      try {
        fn_();
      } catch (...) {
      }
    }
  }
  void disarm() noexcept { active_ = false; }

 private:
  CleanupFn fn_;
  bool active_ = true;
};

template <typename CleanupFn>
inline ScopedNoexceptGuard<CleanupFn> make_scoped_noexcept_guard(CleanupFn&& fn) noexcept {
  return ScopedNoexceptGuard<CleanupFn>(std::forward<CleanupFn>(fn));
}

/*
 * Concrete zero-allocation noexcept RAII guard for async LoomCpuMoePool MXFP4 batches.
 * Tracks whether `loom_cpu_begin_mxfp4_routed_moe_experts` has an in-flight batch and
 * unconditionally drains it via `loom_cpu_wait_mxfp4_routed_moe_experts` on abnormal exit
 * (early return or stack unwind) so the pool NEVER wedges (`begin() == -1`) on subsequent calls.
 */
class AsyncMxfp4CpuBatchGuard {
 public:
  explicit AsyncMxfp4CpuBatchGuard(LoomCpuPoolHandle pool) noexcept : pool_(pool) {}
  AsyncMxfp4CpuBatchGuard(const AsyncMxfp4CpuBatchGuard&) = delete;
  AsyncMxfp4CpuBatchGuard& operator=(const AsyncMxfp4CpuBatchGuard&) = delete;
  ~AsyncMxfp4CpuBatchGuard() noexcept { drain_if_active(); }

  int begin(const LoomCpuMxfp4RoutedExpertTask* tasks, uint32_t num_tasks) noexcept {
    if (!pool_) return -1;
    const int rc = loom_cpu_begin_mxfp4_routed_moe_experts(pool_, tasks, num_tasks);
    if (rc == 0) in_flight_ = true;
    return rc;
  }

  int wait() noexcept {
    if (!in_flight_) return 0;
    in_flight_ = false;
    return loom_cpu_wait_mxfp4_routed_moe_experts(pool_);
  }

  void drain_if_active() noexcept {
    if (in_flight_ && pool_) {
      in_flight_ = false;
      (void)loom_cpu_wait_mxfp4_routed_moe_experts(pool_);
    }
  }

  bool in_flight() const noexcept { return in_flight_; }

 private:
  LoomCpuPoolHandle pool_ = nullptr;
  bool in_flight_ = false;
};

/*
 * Concrete zero-allocation noexcept RAII guard for async LoomCpuMoePool NVFP4 routed batches
 * (Hy4 LatentMoE). Mirrors AsyncMxfp4CpuBatchGuard so abnormal exit never wedges the pool.
 */
class AsyncRoutedCpuBatchGuard {
 public:
  explicit AsyncRoutedCpuBatchGuard(LoomCpuPoolHandle pool) noexcept : pool_(pool) {}
  AsyncRoutedCpuBatchGuard(const AsyncRoutedCpuBatchGuard&) = delete;
  AsyncRoutedCpuBatchGuard& operator=(const AsyncRoutedCpuBatchGuard&) = delete;
  ~AsyncRoutedCpuBatchGuard() noexcept { drain_if_active(); }

  int begin(const LoomCpuRoutedExpertTask* tasks,
            uint32_t num_tasks,
            const LoomCpuRoutedReduceDesc* reduce_opt = nullptr) noexcept {
    if (!pool_) return -1;
    const int rc = loom_cpu_begin_routed_moe_experts(pool_, tasks, num_tasks, reduce_opt);
    if (rc == 0) {
      in_flight_ = true;
      is_int4_ = false;
    }
    return rc;
  }

  int begin_int4(const LoomCpuInt4RoutedExpertTask* tasks,
                 uint32_t num_tasks,
                 const LoomCpuRoutedReduceDesc* reduce_opt = nullptr) noexcept {
    if (!pool_) return -1;
    const int rc = loom_cpu_begin_int4_routed_moe_experts(pool_, tasks, num_tasks, reduce_opt);
    if (rc == 0) {
      in_flight_ = true;
      is_int4_ = true;
    }
    return rc;
  }

  int wait() noexcept {
    if (!in_flight_) return 0;
    in_flight_ = false;
    const bool int4 = is_int4_;
    is_int4_ = false;
    return int4 ? loom_cpu_wait_int4_routed_moe_experts(pool_)
                : loom_cpu_wait_routed_moe_experts(pool_);
  }

  void drain_if_active() noexcept {
    if (in_flight_ && pool_) {
      in_flight_ = false;
      const bool int4 = is_int4_;
      is_int4_ = false;
      if (int4) (void)loom_cpu_wait_int4_routed_moe_experts(pool_);
      else (void)loom_cpu_wait_routed_moe_experts(pool_);
    }
  }

  bool in_flight() const noexcept { return in_flight_; }

 private:
  LoomCpuPoolHandle pool_ = nullptr;
  bool in_flight_ = false;
  bool is_int4_ = false;
};

/*
 * Pre-reserved zero-allocation host descriptor & fallback pointer/scale scratch for
 * Hy4 LatentMoE `run_gpu_grouped_experts`. Reserving to the per-layer upper bound
 * `max_groups = n_routed_experts` at model init guarantees 0 host vector reallocations
 * for decode descriptors and grouped pointer/scale arrays even on first encounter of
 * larger group counts `G`.
 */
struct GroupedNvfp4HostScratch {
  std::vector<LoomNvfp4DecodeExpertDesc> decode_descs;
  std::vector<LoomInt4DecodeExpertDesc> int4_decode_descs;
  std::vector<const void*> gate_w;
  std::vector<const void*> gate_sf;
  std::vector<float> gate_in;
  std::vector<float> gate_alpha;
  std::vector<const void*> up_w;
  std::vector<const void*> up_sf;
  std::vector<float> up_in;
  std::vector<float> up_alpha;
  std::vector<const void*> down_w;
  std::vector<const void*> down_sf;
  std::vector<float> down_in;
  std::vector<float> down_alpha;

  void reserve_groups(size_t max_groups) {
    decode_descs.reserve(max_groups);
    int4_decode_descs.reserve(max_groups);
    gate_w.reserve(max_groups);
    gate_sf.reserve(max_groups);
    gate_in.reserve(max_groups);
    gate_alpha.reserve(max_groups);
    up_w.reserve(max_groups);
    up_sf.reserve(max_groups);
    up_in.reserve(max_groups);
    up_alpha.reserve(max_groups);
    down_w.reserve(max_groups);
    down_sf.reserve(max_groups);
    down_in.reserve(max_groups);
    down_alpha.reserve(max_groups);
  }

  size_t capacity_groups() const noexcept {
    size_t cap = std::min(decode_descs.capacity(), int4_decode_descs.capacity());
    cap = std::min(cap, gate_w.capacity());
    cap = std::min(cap, gate_sf.capacity());
    cap = std::min(cap, gate_in.capacity());
    cap = std::min(cap, gate_alpha.capacity());
    cap = std::min(cap, up_w.capacity());
    cap = std::min(cap, up_sf.capacity());
    cap = std::min(cap, up_in.capacity());
    cap = std::min(cap, up_alpha.capacity());
    cap = std::min(cap, down_w.capacity());
    cap = std::min(cap, down_sf.capacity());
    cap = std::min(cap, down_in.capacity());
    cap = std::min(cap, down_alpha.capacity());
    return cap;
  }

  void populate_decode(const std::vector<blocks::GpuExpertView>& views,
                       const std::vector<int32_t>& offsets) {
    const size_t G = views.size();
    decode_descs.resize(G);
    for (size_t g = 0; g < G; ++g) {
      const auto& v = views[g];
      LoomNvfp4DecodeExpertDesc& d = decode_descs[g];
      d.gate_w = v.gate_w;
      d.gate_sf = v.gate_sf;
      d.up_w = v.up_w;
      d.up_sf = v.up_sf;
      d.down_w = v.down_w;
      d.down_sf = v.down_sf;
      d.gate_input_scale = v.gate_input_scale;
      d.gate_alpha = v.gate_input_scale * v.gate_scale_2;
      d.up_input_scale = v.up_input_scale;
      d.up_alpha = v.up_input_scale * v.up_scale_2;
      d.down_input_scale = v.down_input_scale;
      d.down_alpha = v.down_input_scale * v.down_scale_2;
      d.row_start = offsets[g];
      d.m_e = offsets[g + 1] - d.row_start;
    }
  }

  void reserve_int4_decode(size_t groups, size_t rows) {
    // Each expert needs at most one partial descriptor plus its full eight-row chunks.
    int4_decode_descs.reserve(std::min(rows, groups + rows / 8u));
  }

  void populate_int4_decode(const std::vector<blocks::GpuExpertView>& views,
                            const std::vector<int32_t>& offsets) {
    const size_t G = views.size();
    int4_decode_descs.clear();
    if (G) reserve_int4_decode(G, static_cast<size_t>(offsets[G]));
    for (size_t g = 0; g < G; ++g) {
      const auto& v = views[g];
      const int32_t r0 = offsets[g];
      const int32_t me = offsets[g + 1] - r0;
      for (int32_t off = 0; off < me; off += 8) {
        const int32_t chunk = (me - off > 8) ? 8 : (me - off);
        LoomInt4DecodeExpertDesc d{};
        d.gate_w = v.gate_w;
        d.gate_s = v.gate_sf;
        d.up_w = v.up_w;
        d.up_s = v.up_sf;
        d.down_w = v.down_w;
        d.down_s = v.down_sf;
        d.row_start = r0 + off;
        d.m_e = chunk;
        int4_decode_descs.push_back(d);
      }
    }
  }

  bool populate_grouped(const std::vector<blocks::GpuExpertView>& views) {
    const size_t G = views.size();
    gate_w.resize(G);
    gate_sf.resize(G);
    gate_in.resize(G);
    gate_alpha.resize(G);
    up_w.resize(G);
    up_sf.resize(G);
    up_in.resize(G);
    up_alpha.resize(G);
    down_w.resize(G);
    down_sf.resize(G);
    down_in.resize(G);
    down_alpha.resize(G);

    bool same_gate_up_in = true;
    for (size_t g = 0; g < G; ++g) {
      const auto& v = views[g];
      gate_w[g] = v.gate_w;
      gate_sf[g] = v.gate_sf;
      gate_in[g] = v.gate_input_scale;
      gate_alpha[g] = v.gate_input_scale * v.gate_scale_2;

      up_w[g] = v.up_w;
      up_sf[g] = v.up_sf;
      up_in[g] = v.up_input_scale;
      up_alpha[g] = v.up_input_scale * v.up_scale_2;
      if (v.up_input_scale != v.gate_input_scale) same_gate_up_in = false;

      down_w[g] = v.down_w;
      down_sf[g] = v.down_sf;
      down_in[g] = v.down_input_scale;
      down_alpha[g] = v.down_input_scale * v.down_scale_2;
    }
    return same_gate_up_in;
  }
};

}  // namespace loom::execution

namespace loom::blocks {
using execution::AsyncMxfp4CpuBatchGuard;
using execution::AsyncRoutedCpuBatchGuard;
using execution::GroupedNvfp4HostScratch;
using execution::make_scoped_noexcept_guard;
using execution::MoEAssignRef;
using execution::MoELayerPlan;
using execution::MoESpecL1Touch;
using execution::MoESpecL3Load;
using execution::ScopedNoexceptGuard;
using execution::TieredMoEExecutor;
}  // namespace loom::blocks

#endif /* LOOM_EXECUTION_MOE_EXECUTOR_HPP */
