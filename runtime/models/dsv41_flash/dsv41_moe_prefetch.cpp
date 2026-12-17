#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace loom {

namespace {

struct PredRouterCand {
  int32_t eid = -1;
  int32_t conf = 0;
  float score = 0.0f;
};

inline int32_t gather_pred_router_cands(const int32_t* pred_ids, int32_t total_slots,
                                        int32_t next_E, int32_t K, PredRouterCand cands[64]) {
  int32_t n_cand = 0;
  const int32_t n_pred = std::min<int32_t>(total_slots, 64);
  for (int32_t s = 0; s < n_pred; ++s) {
    const int32_t peid = pred_ids[s];
    if (peid < 0 || peid >= next_E) continue;
    const int32_t w = K - (s % K);
    int32_t idx = -1;
    for (int32_t c = 0; c < n_cand; ++c) {
      if (cands[c].eid == peid) { idx = c; break; }
    }
    if (idx >= 0) cands[idx].conf += w;
    else if (n_cand < 64) cands[n_cand++] = {peid, w, 0.0f};
  }
  return n_cand;
}

}  // namespace

void Dsv41FlashModel::drain_pending_promote(bool already_synced) {
  if (!promote_in_flight_) return;
  if (!already_synced) {
    if (!promote_gpu_waited_) {
      loom_cuda_stream_wait_event(compute_stream_, ev_promote_done_);
      promote_gpu_waited_ = true;
    }
    loom_cuda_event_sync(ev_promote_done_);
  }
  shuttle_.finish_l1_promote_batch();
  expert_cache_.mark_async_promote_drained();
  promote_in_flight_ = false;
  promote_gpu_waited_ = false;
  promote_layer_mask_ = 0ULL;
}

void Dsv41FlashModel::drain_pending_la(bool already_synced) {
  if (la_count_ <= 0) return;
  if (!already_synced) {
    const int last_slot = kL2LaSlotBase + la_count_ - 1;
    if (ev_l2_copy_done_[last_slot]) {
      loom_cuda_event_sync(ev_l2_copy_done_[last_slot]);
    }
  }
  shuttle_.finish_lookahead_batch();
  la_count_ = 0;
  la_layer_id_ = UINT32_MAX;
  for (int p = 0; p < kL2MaxLa; ++p) {
    la_eids_[p] = -1;
    la_installed_l1_[p] = false;
  }
}

void Dsv41FlashModel::drain_dualbus_dma_slot(int slot, bool already_synced) {
  if (slot < 0 || slot >= kDualBusDmaRingSlots || !dualbus_dma_in_flight_[slot]) return;
  if (!already_synced && ev_dualbus_dma_done_[slot]) {
    loom_cuda_event_sync(ev_dualbus_dma_done_[slot]);
  }
  shuttle_.finish_dualbus_dma_batch(slot);
  dualbus_dma_in_flight_[slot] = false;
}

void Dsv41FlashModel::drain_pending_dualbus_dma(bool already_synced) {
  bool any = false;
  for (int i = 0; i < kDualBusDmaRingSlots; ++i) {
    if (dualbus_dma_in_flight_[i]) { any = true; break; }
  }
  if (!any) return;
  bool synced = already_synced || (copy_stream_ != nullptr && loom_cuda_stream_query(copy_stream_) == 0);
  /* Sync the newest in-flight FIFO slot first, which also guarantees all older slots on copy_stream_ finished! */
  for (int step = 1; step <= kDualBusDmaRingSlots; ++step) {
    const int slot = (dualbus_dma_ring_cur_ + kDualBusDmaRingSlots - step) % kDualBusDmaRingSlots;
    if (dualbus_dma_in_flight_[slot]) {
      drain_dualbus_dma_slot(slot, synced);
      synced = true;
    }
  }
}

void Dsv41FlashModel::ensure_promote_ready_for_layer(uint32_t cache_lid) {
  if (!promote_in_flight_ || promote_gpu_waited_) return;
  if (cache_lid < 64u && (promote_layer_mask_ & (1ULL << cache_lid)) == 0ULL) return;
  /* GPU-only stream wait (0 host CPU stall!): lets copy_stream_ H2D overlap DSpark + earlier layers + CPU L2! */
  loom_cuda_stream_wait_event(compute_stream_, ev_promote_done_);
  promote_gpu_waited_ = true;
}

void Dsv41FlashModel::trigger_async_promote(bool is_prefill) {
  try {
    /* Finish & unpin any prior step's deferred Dual-Bus DMAs & async promote batch! */
    drain_pending_dualbus_dma();
    drain_pending_promote();
    if (expert_cache_.capacity_slots() == 0) return;
    /* Guard against WAR hazard on victim L1 slots still read by compute_stream_ from this step (GPU-only wait!). */
    if (ev_compute_before_promote_) {
      loom_cuda_event_record(ev_compute_before_promote_, compute_stream_);
      loom_cuda_stream_wait_event(copy_stream_, ev_compute_before_promote_);
    }
    auto resolver = [this](uint32_t l, uint32_t e,
                           const uint8_t*& out_slab,
                           blocks::PackedExpertSlot& out_slot) -> bool {
      return shuttle_.pin_expert_for_l1_promote(l, e, out_slab, out_slot);
    };
    const uint32_t promoted = expert_cache_.end_step_promote_async_with_resolver(
        resolver, copy_stream_, ev_promote_done_, is_prefill,
        /*max_promote_steady=*/0, /*max_promote_fill=*/0, /*defer_swizzle=*/false);
    if (promoted > 0) {
      promote_in_flight_ = true;
      promote_gpu_waited_ = false;
      promote_layer_mask_ = expert_cache_.last_promoted_layer_mask();
      /* Immediately flush WSL2 WDDM queues so L2->L1 promote H2Ds run during DSpark/host overhead! */
      if (compute_stream_) (void)loom_cuda_stream_query(compute_stream_);
      if (copy_stream_) (void)loom_cuda_stream_query(copy_stream_);
    } else {
      shuttle_.finish_l1_promote_batch();
    }
  } catch (...) {
    /* Best-effort post-commit L1 promotion must NEVER abort an already-committed step AND must
     * NEVER release source L2 frames while copy_stream_ DMAs could still be in flight! */
    if (copy_stream_) (void)loom_cuda_stream_sync(copy_stream_);
    expert_cache_.mark_async_promote_drained();
    promote_in_flight_ = false;
    promote_gpu_waited_ = false;
    promote_layer_mask_ = 0ULL;
    shuttle_.finish_l1_promote_batch();
  }
}

void Dsv41FlashModel::launch_moe_1la_prefetch(uint32_t cache_lid,
                                              int32_t T,
                                              int32_t total_slots,
                                              int32_t K,
                                              bool router_already_d2h,
                                              bool use_path_c_cpu,
                                              bool& la_launched_next) {
  if (la_launched_next || la_count_ > 0) return;
  la_launched_next = true;
  if (!(la_max_k_ > 0 && router_already_d2h && use_path_c_cpu && (cache_lid + 1u < active_num_layers_) &&
        d_l2_split_buf_[kL2LaSlotBase].ptr != nullptr && d_l2_split_buf_[kL2LaSlotBase].bytes > 0)) {
    return;
  }
  if (promote_in_flight_ && ev_promote_done_ && loom_cuda_event_query(ev_promote_done_) == 0) {
    drain_pending_promote(/*already_synced=*/true);
  }
  if (promote_in_flight_) return;

  const int32_t la_max_t1 = la_max_t1_;
  const int32_t min_conf_t1 = la_t1_min_conf_;
  const int32_t cap_k = (T == 1) ? std::min<int32_t>(la_max_k_, la_max_t1) : la_max_k_;
  if (cap_k <= 0) return;

  const bool la_l1_promote = la_l1_promote_;
  const uint32_t next_lid = cache_lid + 1u;
  const int32_t next_E = static_cast<int32_t>(layers_[next_lid].num_routed_experts);
  const int32_t* pred_ids = reinterpret_cast<const int32_t*>(
      active_router_pkt_host(last_router_pkt_mapped_) + kRouterPktPredIdsOff);
  PredRouterCand cands[64];
  const int32_t n_cand = gather_pred_router_cands(pred_ids, total_slots, next_E, K, cands);
  int32_t n_valid = 0;
  for (int32_t c = 0; c < n_cand; ++c) {
    const int32_t peid = cands[c].eid;
    if (expert_cache_.is_resident(next_lid, static_cast<uint32_t>(peid)) ||
        !shuttle_.is_expert_in_l2(next_lid, static_cast<uint32_t>(peid))) {
      continue;
    }
    cands[n_valid++] = {peid, cands[c].conf, expert_cache_.expert_score(next_lid, static_cast<uint32_t>(peid))};
  }
  const int32_t want = std::min<int32_t>(n_valid, cap_k);
  if (want <= 0) return;

  auto cand_cmp = [](const PredRouterCand& a, const PredRouterCand& b) {
    return (a.conf != b.conf) ? (a.conf > b.conf) : (a.score > b.score);
  };
  if (want < n_valid) {
    std::partial_sort(cands, cands + want, cands + n_valid, cand_cmp);
  } else if (want > 1) {
    std::sort(cands, cands + want, cand_cmp);
  }
  const int32_t min_conf_slot2 = la_min_conf2_;
  la_layer_id_ = next_lid;
  for (int32_t p = 0; p < want; ++p) {
    /* On T==1 (~0.65ms/layer), require high confidence so 1LA never over-saturates copy_stream_;
     * on T>=2, require escalating confidence for 2nd/3rd prefetch slots. */
    if (T == 1 && cands[p].conf < min_conf_t1) break;
    if (p == 1 && cands[p].conf < 3) break;
    if (p >= 2 && cands[p].conf < min_conf_slot2) break;
    const int32_t peid = cands[p].eid;
    const int slot = kL2LaSlotBase + la_count_;
    const uint8_t* slab = nullptr;
    blocks::PackedExpertSlot sdesc{};
    if (!shuttle_.pin_expert_for_lookahead(next_lid, static_cast<uint32_t>(peid), slab, sdesc)) {
      continue;
    }
    bool installed_l1 = false;
    if (la_l1_promote) {
      const float proj_bonus =
          (cands[p].conf >= K) ? static_cast<float>(std::min<int32_t>(cands[p].conf / K, 3)) : 0.0f;
      installed_l1 = expert_cache_.try_promote_dualbus_inplace(
          next_lid, static_cast<uint32_t>(peid), proj_bonus,
          slab, sdesc, copy_stream_, la_views_[la_count_],
          /*protect_layer_begin=*/active_num_layers_);
    }
    bool ok = installed_l1;
    if (!installed_l1) {
      ok = true;
      if (la_used_scratch_[la_count_]) {
        ok = (loom_cuda_stream_wait_event(copy_stream_, ev_l2_compute_done_[slot]) == 0);
        la_used_scratch_[la_count_] = false;
      }
      if (ok) {
        ok = expert_cache_.upload_expert_to_dev_ptr(
            slab, sdesc, d_l2_split_buf_[slot].ptr, -1, copy_stream_,
            la_views_[la_count_], nullptr, d_l2_split_buf_[slot].bytes);
      }
    }
    if (ok && loom_cuda_event_record(ev_l2_copy_done_[slot], copy_stream_) == 0) {
      la_eids_[la_count_] = peid;
      la_installed_l1_[la_count_] = installed_l1;
      ++la_slot_launches_[la_count_];
      ++la_launches_;
      if (installed_l1) ++la_l1_promotes_;
      ++la_count_;
    }
  }
  if (la_count_ > 0) {
    loom_cuda_stream_query(copy_stream_);
  } else {
    shuttle_.finish_lookahead_batch();
    la_layer_id_ = UINT32_MAX;
  }
}

void Dsv41FlashModel::launch_moe_l3_1la_prefetch(uint32_t cache_lid,
                                                 int32_t total_slots,
                                                 int32_t K,
                                                 bool router_already_d2h,
                                                 bool use_path_c_cpu,
                                                 bool& l3_la_launched_next) {
  if (l3_la_launched_next || l3_la_k_ <= 0 || !router_already_d2h || !use_path_c_cpu ||
      !shuttle_.is_experts_l3_tiered() || (cache_lid + 1u >= active_num_layers_)) {
    return;
  }
  l3_la_launched_next = true;
  const uint32_t next_lid = cache_lid + 1u;
  const int32_t next_E = static_cast<int32_t>(layers_[next_lid].num_routed_experts);
  const int32_t* pred_ids = reinterpret_cast<const int32_t*>(
      active_router_pkt_host(last_router_pkt_mapped_) + kRouterPktPredIdsOff);
  PredRouterCand cands[64];
  const int32_t n_cand = gather_pred_router_cands(pred_ids, total_slots, next_E, K, cands);
  const auto& ss = shuttle_.stats();
  const bool l2_full = (ss.experts_l2_used >= ss.experts_l2_capacity && ss.experts_l2_shadow_count < 32u);
  const int32_t min_conf = l2_full ? K : std::max<int32_t>(K - 1, 2);
  int32_t n_valid = 0;
  for (int32_t c = 0; c < n_cand; ++c) {
    if (cands[c].conf < min_conf) continue;
    const int32_t peid = cands[c].eid;
    if (expert_cache_.is_resident(next_lid, static_cast<uint32_t>(peid)) ||
        shuttle_.is_expert_in_l2(next_lid, static_cast<uint32_t>(peid))) {
      continue;
    }
    cands[n_valid++] = cands[c];
  }
  if (n_valid <= 0) return;
  const int32_t take = std::min<int32_t>(n_valid, l3_la_k_);
  auto cmp = [](const PredRouterCand& a, const PredRouterCand& b) {
    return (a.conf != b.conf) ? (a.conf > b.conf) : (a.eid < b.eid);
  };
  if (take < n_valid) {
    std::partial_sort(cands, cands + take, cands + n_valid, cmp);
  } else if (take > 1) {
    std::sort(cands, cands + take, cmp);
  }
  int32_t eids_out[4];
  for (int32_t i = 0; i < take; ++i) eids_out[i] = cands[i].eid;
  (void)shuttle_.prefetch_layer_l3_async(next_lid, eids_out, static_cast<size_t>(take));
}

}  // namespace loom
