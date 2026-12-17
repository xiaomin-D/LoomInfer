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

LoomStatus Dsv41FlashModel::run_moe(const Dsv41LayerGpu& layer,
                                    const void* x_bf16,
                                    int32_t T,
                                    void* out_bf16,
                                    bool router_already_d2h,
                                    const void* hc_residual_bf16,
                                    const float* hc_post_f32,
                                    const float* hc_comb_f32,
                                    void* hc_out_x_bf16,
                                    bool router_mapped_signal,
                                    bool shared_already_launched) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t I = static_cast<int32_t>(cfg_.moe_intermediate_size);
  const int32_t E = static_cast<int32_t>(layer.num_routed_experts);
  const int32_t K = static_cast<int32_t>(layer.num_experts_per_tok);
  const int32_t total_slots = T * K;

  using Clock = std::chrono::steady_clock;
  auto us_since = [](Clock::time_point t0) -> double {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
  };
  const auto t_moe0 = (profile_enabled_ || fast_profile_enabled_) ? Clock::now() : Clock::time_point{};

  const bool use_path_c_cpu = (T < path_b_min_t_) && (cpu_pool_ != nullptr);
  const size_t act_fp8_bytes = static_cast<size_t>(T) * D;
  const size_t act_sc_bytes = static_cast<size_t>(T) * (D / 32);
  const bool use_pkt = router_already_d2h || (use_path_c_cpu && can_use_router_pkt(T));

  void* dev_act_fp8 = use_pkt ? (static_cast<uint8_t*>(d_router_pkt_.ptr) + kRouterPktFp8Off) : d_act_fp8_.ptr;
  void* dev_act_sc = use_pkt ? (static_cast<uint8_t*>(d_router_pkt_.ptr) + kRouterPktScOff) : d_act_ue8m0_.ptr;
  int32_t* h_topk_ids = nullptr;
  float* h_topk_weights = nullptr;
  const uint8_t* h_act_fp8_src = nullptr;
  const uint8_t* h_act_sc_src = nullptr;

  if (use_pkt) {
    const size_t pkt_b = router_pkt_bytes(T);
    if (!h_router_pkt_pin_.ensure(pkt_b)) return LOOM_ERR_OOM_HOST;
    if (!router_already_d2h) {
      uint8_t* dpkt = static_cast<uint8_t*>(d_router_pkt_.ptr);
      if (loom_cuda_gemm_bf16_f32out(compute_stream_, x_bf16, layer.gate_weight.ptr,
                                     T, E, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) != 0 ||
          loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_,
                                            static_cast<const float*>(d_gate_logits_.ptr),
                                            static_cast<const float*>(layer.gate_bias.ptr),
                                            T, E, K, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                            reinterpret_cast<int32_t*>(dpkt + kRouterPktIdsOff),
                                            reinterpret_cast<float*>(dpkt + kRouterPktWtsOff)) != 0 ||
          loom_dsv41_act_quant_mxfp8(compute_stream_, x_bf16, T, D, dev_act_fp8, dev_act_sc) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, h_router_pkt_pin_.data(), dpkt, pkt_b) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    uint8_t* hpkt = h_router_pkt_pin_.data();
    if (router_already_d2h && router_mapped_signal && d_router_pkt_mapped_.host_ptr && d_router_flag_mapped_.host_ptr) {
      if (loom_dev_wait_mapped_signal(compute_stream_,
                                      static_cast<const uint32_t*>(d_router_flag_mapped_.host_ptr),
                                      router_signal_seq_, /*timeout_ms=*/2000u) != 0) {
        return LOOM_ERR_CUDA;
      }
      hpkt = static_cast<uint8_t*>(d_router_pkt_mapped_.host_ptr);
      last_router_pkt_mapped_ = true;
    } else {
      if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
      last_router_pkt_mapped_ = false;
    }
    h_topk_ids = reinterpret_cast<int32_t*>(hpkt + kRouterPktIdsOff);
    h_topk_weights = reinterpret_cast<float*>(hpkt + kRouterPktWtsOff);
    h_act_sc_src = hpkt + kRouterPktScOff;
    h_act_fp8_src = hpkt + kRouterPktFp8Off;
  } else {
    /* 1. Router + single MXFP8 quantize of x_bf16 shared across shared expert + ALL routed experts! */
    if (loom_cuda_gemm_bf16_f32out(compute_stream_, x_bf16, layer.gate_weight.ptr,
                                   T, E, D, 1.0f, 0.0f, static_cast<float*>(d_gate_logits_.ptr)) != 0 ||
        loom_dsv41_gate_sqrtsoftplus_topk(compute_stream_,
                                          static_cast<const float*>(d_gate_logits_.ptr),
                                          static_cast<const float*>(layer.gate_bias.ptr),
                                          T, E, K, cfg_.gate_temp, cfg_.routed_scaling_factor,
                                          static_cast<int32_t*>(d_topk_ids_.ptr),
                                          static_cast<float*>(d_topk_weights_.ptr)) != 0 ||
        loom_dsv41_act_quant_mxfp8(compute_stream_, x_bf16, T, D,
                                   d_act_fp8_.ptr, d_act_ue8m0_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    const size_t topk_id_bytes = static_cast<size_t>(total_slots) * sizeof(int32_t);
    const size_t topk_wt_bytes = static_cast<size_t>(total_slots) * sizeof(float);
    if (!h_topk_ids_pin_.ensure(topk_id_bytes) || !h_topk_weights_pin_.ensure(topk_wt_bytes)) {
      return LOOM_ERR_OOM_HOST;
    }
    h_topk_ids = h_topk_ids_pin_.as<int32_t>();
    h_topk_weights = h_topk_weights_pin_.as<float>();
    if (loom_cuda_memcpy_d2h(compute_stream_, h_topk_ids, d_topk_ids_.ptr, topk_id_bytes) != 0 ||
        loom_cuda_memcpy_d2h(compute_stream_, h_topk_weights, d_topk_weights_.ptr, topk_wt_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (use_path_c_cpu) {
      if (!h_act_fp8_pin_.ensure(act_fp8_bytes) || !h_act_ue8m0_pin_.ensure(act_sc_bytes)) {
        return LOOM_ERR_OOM_HOST;
      }
      if (loom_cuda_memcpy_d2h(compute_stream_, h_act_fp8_pin_.data(), d_act_fp8_.ptr, act_fp8_bytes) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, h_act_ue8m0_pin_.data(), d_act_ue8m0_.ptr, act_sc_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    h_act_fp8_src = h_act_fp8_pin_.data();
    h_act_sc_src = h_act_ue8m0_pin_.data();
  }
  if (profile_enabled_) prof_.moe_gate_us += us_since(t_moe0);
  if (fast_profile_enabled_) fprof_.graph_sync_us += us_since(t_moe0);
  const auto t_plan0 = fast_profile_enabled_ ? Clock::now() : Clock::time_point{};

  /* 4. Partition routed assignments across L1 VRAM / L2 Pinned RAM / L3 NVMe via shared TieredMoEExecutor! */
  const uint32_t cache_lid = layer.cache_layer_id;
  const bool is_mtp = (cache_lid >= active_num_layers_);
  const bool track_spec = spec_verify_active_ && !is_mtp;
  const bool isolate_l1 = track_spec && spec_l1_isolation_;
  const bool isolate_l2 = track_spec && spec_l2_isolation_;
  const float mtp_touch_mult = mtp_touch_mult_;
  const float touch_mult = is_mtp ? mtp_touch_mult : 1.0f;
  const bool prefill_transient = (warmup_track_hotset_ || ((T >= 128) && (T >= path_b_min_t_))) && !is_mtp;
  if ((warmup_track_hotset_ || (decode_step_track_hotset_ && T <= 64 && !prefill_transient)) && !is_mtp) {
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t k = 0; k < K; ++k) {
        const int32_t eid = h_topk_ids[static_cast<size_t>(t) * K + k];
        if (eid >= 0 && eid < E) {
          decode_step_routed_.push_back({cache_lid, static_cast<uint32_t>(eid), t});
        }
      }
    }
  }
  if (!blocks::TieredMoEExecutor::plan_layer(
          cache_lid, E, T, K, h_topk_ids, h_topk_weights,
          expert_cache_, shuttle_, isolate_l1, isolate_l2, track_spec,
          isolate_l1 ? &spec_l1_touches_ : nullptr,
          isolate_l2 ? &spec_l3_loads_ : nullptr,
          moe_plan_scratch_, touch_mult, prefill_transient)) {
    return LOOM_ERR_IO;
  }

  const auto& eid_assigns = moe_plan_scratch_.eid_assigns;
  const auto& l1_toks = moe_plan_scratch_.l1_toks;
  const auto& l1_slots = moe_plan_scratch_.l1_slots;
  const auto& l1_eids = moe_plan_scratch_.l1_assign_eids;
  const auto& l1_weights = moe_plan_scratch_.l1_weights;
  const auto& missed_eids = moe_plan_scratch_.missed_eids;
  const auto& l2_hit_idxs = moe_plan_scratch_.l2_hit_idxs;
  const auto& l3_miss_idxs = moe_plan_scratch_.l3_miss_idxs;
  const auto& l2_handles = moe_plan_scratch_.l2_handles;

  /* Zero-allocation noexcept RAII lifecycle guards covering ALL post-plan_layer async work:
   *   1. `layer_abort_guard` (destroyed SECOND): drains L3 O_DIRECT I/O, syncs dirty CUDA streams,
   *      drains Dual-Bus/1LA DMA batches, and unpins layer L2 frames before any memory can be freed.
   *   2. `cpu_batch_guard` (destroyed FIRST by C++ reverse-order destruction): unconditionally drains
   *      any in-flight Zen 5 CPU pool workers BEFORE `layer_abort_guard` unpins the L2/L3 frames!
   * Guarantees zero CPU pool wedging (`begin() == -1`) and zero DMA/CPU UAF on error or exception! */
  bool layer_pinned = !missed_eids.empty();
  bool copy_stream_dirty = false;
  bool compute_stream_dirty = false;
  bool gpu_dma_deferred = false;
  bool abort_drain_la = false;
  auto layer_abort_guard = blocks::make_scoped_noexcept_guard([&]() noexcept {
    if (layer_pinned) {
      shuttle_.drain_layer_l3_noexcept();
    }
    bool copy_synced = false;
    if (copy_stream_dirty && !gpu_dma_deferred && copy_stream_ != nullptr) {
      copy_synced = (loom_cuda_stream_sync(copy_stream_) == 0);
    }
    if (copy_stream_dirty || abort_drain_la) {
      drain_pending_dualbus_dma(/*already_synced=*/copy_synced);
    }
    if (abort_drain_la) {
      drain_pending_la(/*already_synced=*/copy_synced);
    }
    if (compute_stream_dirty && compute_stream_ != nullptr) {
      (void)loom_cuda_stream_sync(compute_stream_);
    }
    if (layer_pinned) {
      shuttle_.unpin_layer_experts();
      layer_pinned = false;
    }
  });
  blocks::AsyncMxfp4CpuBatchGuard cpu_batch_guard(cpu_pool_);

  if (gpu_expert_ptrs_scratch_.size() < static_cast<size_t>(E)) {
    gpu_expert_ptrs_scratch_.resize(static_cast<size_t>(E));
  }
  for (size_t i = 0; i < moe_plan_scratch_.l1_eids.size(); ++i) {
    const int32_t eid = moe_plan_scratch_.l1_eids[i];
    const auto& view = moe_plan_scratch_.l1_views[i];
    gpu_expert_ptrs_scratch_[static_cast<size_t>(eid)] = {
        view.gate_w, view.gate_sf, view.up_w, view.up_sf, view.down_w, view.down_sf};
  }
  total_l1_hits_ += moe_plan_scratch_.l1_slot_hits;
  total_l2_hits_ += moe_plan_scratch_.l2_slot_hits;
  total_l3_misses_ += moe_plan_scratch_.l3_slot_misses;
  if (track_spec) {
    spec_tier_counts_.u1_total += moe_plan_scratch_.u1_unique;
    for (int t = 0; t < 16; ++t) {
      spec_tier_counts_.l2_by_min_tok[t] += moe_plan_scratch_.l2_by_min_tok[t];
      spec_tier_counts_.l3_by_min_tok[t] += moe_plan_scratch_.l3_by_min_tok[t];
    }
  }

  /* Helper to run a batch of L2/L3 handles on Zen 5 AVX-512 CPU into disjoint UVA mapped staging slices!
   * Using double-buffered cudaHostAllocMapped lets loom_dev_scatter_rows_bf16 read 20-160 KB over SM UVA
   * directly with ZERO Copy-Engine H2D (eliminates 20-28 ms/step Head-Of-Line stalls behind 36 MiB 1LA DMA!). */
  const uint32_t mapped_buf_idx = cache_lid & 1u;
  const size_t cpu_out_need_bytes = static_cast<size_t>(total_slots + 2) * D * sizeof(uint16_t);
  const size_t cpu_slots_need_bytes = static_cast<size_t>(total_slots + 2) * sizeof(int32_t);
  const bool use_uva_cpu_upload =
      d_cpu_out_mapped_[mapped_buf_idx].alloc_host_mapped(cpu_out_need_bytes, nullptr) &&
      d_cpu_slots_mapped_[mapped_buf_idx].alloc_host_mapped(cpu_slots_need_bytes, nullptr);
  uint16_t* h_cpu_out_all = nullptr;
  int32_t* h_cpu_slots_all = nullptr;
  if (use_uva_cpu_upload) {
    h_cpu_out_all = static_cast<uint16_t*>(d_cpu_out_mapped_[mapped_buf_idx].host_ptr);
    h_cpu_slots_all = static_cast<int32_t*>(d_cpu_slots_mapped_[mapped_buf_idx].host_ptr);
  } else {
    if (!h_cpu_gather_out_pin_.ensure(cpu_out_need_bytes) ||
        !h_cpu_target_slots_pin_.ensure(cpu_slots_need_bytes)) {
      return LOOM_ERR_OOM_HOST;
    }
    h_cpu_out_all = h_cpu_gather_out_pin_.as<uint16_t>();
    h_cpu_slots_all = h_cpu_target_slots_pin_.as<int32_t>();
  }

  auto build_cpu_tasks = [&](const std::vector<int32_t>& eids_batch,
                             const std::vector<memory::L2ExpertHandle>& handles_batch,
                             size_t slot_base,
                             size_t& out_row_count) {
    cpu_moe_tasks_scratch_.clear();
    size_t total_rows = 0;
    size_t gather_rows = 0;
    for (int32_t eid : eids_batch) {
      const size_t cnt = eid_assigns[static_cast<size_t>(eid)].size();
      total_rows += cnt;
      if (cnt > 1u) gather_rows += cnt;
    }
    if (gather_rows > 0u) {
      h_cpu_gather_fp8_.resize(gather_rows * D);
      h_cpu_gather_sc_.resize(gather_rows * (D / 32));
    }
    h_cpu_gather_weights_.resize(total_rows);
    const uint8_t* h_act_fp8 = h_act_fp8_src ? h_act_fp8_src : h_act_fp8_pin_.data();
    const uint8_t* h_act_sc = h_act_sc_src ? h_act_sc_src : h_act_ue8m0_pin_.data();

    size_t row_cur = 0;
    size_t gather_cur = 0;
    for (size_t idx = 0; idx < eids_batch.size(); ++idx) {
      const int32_t eid = eids_batch[idx];
      const auto& h = handles_batch[idx];
      const auto& arefs = eid_assigns[static_cast<size_t>(eid)];
      const int32_t m = static_cast<int32_t>(arefs.size());
      const size_t row_start = row_cur;
      const uint8_t* task_x_fp8 = nullptr;
      const uint8_t* task_x_sc = nullptr;
      if (m == 1) {
        /* Zero-copy single-token pointer: avoids 5 KB memcpy/expert AND enables Stage-0 dedup across experts! */
        const auto& a = arefs[0];
        task_x_fp8 = h_act_fp8 + static_cast<size_t>(a.tok) * D;
        task_x_sc = h_act_sc + static_cast<size_t>(a.tok) * (D / 32);
        h_cpu_gather_weights_[row_cur] = a.weight;
        h_cpu_slots_all[slot_base + row_cur] = a.slot;
        ++row_cur;
      } else {
        const size_t g_start = gather_cur;
        for (int32_t r = 0; r < m; ++r) {
          const auto& a = arefs[static_cast<size_t>(r)];
          std::memcpy(h_cpu_gather_fp8_.data() + gather_cur * D,
                      h_act_fp8 + static_cast<size_t>(a.tok) * D, D);
          std::memcpy(h_cpu_gather_sc_.data() + gather_cur * (D / 32),
                      h_act_sc + static_cast<size_t>(a.tok) * (D / 32), D / 32);
          h_cpu_gather_weights_[row_cur] = a.weight;
          h_cpu_slots_all[slot_base + row_cur] = a.slot;
          ++gather_cur;
          ++row_cur;
        }
        task_x_fp8 = h_cpu_gather_fp8_.data() + g_start * D;
        task_x_sc = h_cpu_gather_sc_.data() + g_start * (D / 32);
      }
      LoomCpuMxfp4RoutedExpertTask task{};
      task.w1_fp4 = h.slab_base + h.slot_desc.gate_proj.weight_offset;
      task.w1_scale = h.slab_base + h.slot_desc.gate_proj.scale_offset;
      task.w3_fp4 = h.slab_base + h.slot_desc.up_proj.weight_offset;
      task.w3_scale = h.slab_base + h.slot_desc.up_proj.scale_offset;
      task.w2_fp4 = h.slab_base + h.slot_desc.down_proj.weight_offset;
      task.w2_scale = h.slab_base + h.slot_desc.down_proj.scale_offset;
      task.x_fp8 = task_x_fp8;
      task.x_ue8m0 = task_x_sc;
      task.routing_weights = h_cpu_gather_weights_.data() + row_start;
      task.out_bf16 = h_cpu_out_all + (slot_base + row_start) * D;
      task.m_tokens = m;
      task.hidden_dim = D;
      task.inter_dim = I;
      task.swiglu_limit = cfg_.swiglu_limit;
      cpu_moe_tasks_scratch_.push_back(task);
    }
    out_row_count = row_cur;
  };

  /* Zero-Copy UVA GPU scatter (0 Copy-Engine H2D!) with pinned 1-blob H2D fallback! */
  auto upload_cpu_slots = [&](size_t slot_base, size_t count, bool allow_inline_ids = true) -> LoomStatus {
    if (count == 0) return LOOM_OK;
    const size_t row_bytes = static_cast<size_t>(D) * 2;
    if (use_uva_cpu_upload) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      const void* dev_src =
          static_cast<const uint8_t*>(d_cpu_out_mapped_[mapped_buf_idx].ptr) + slot_base * row_bytes;
      const int32_t* dev_slots =
          static_cast<const int32_t*>(d_cpu_slots_mapped_[mapped_buf_idx].ptr) + slot_base;
      if (loom_dev_scatter_rows_bf16(compute_stream_, dev_src, D, 0,
                                     d_moe_slots_bf16_.ptr, D, dev_slots,
                                     static_cast<int32_t>(count), D) != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    }
    const size_t rows_bytes = count * row_bytes;
    const size_t ids_bytes = count * sizeof(int32_t);
    uint8_t* h_src = reinterpret_cast<uint8_t*>(h_cpu_out_all + slot_base * D);
    uint8_t* dst_stage = static_cast<uint8_t*>(d_cpu_out_stage_.ptr) + slot_base * row_bytes;
    if (allow_inline_ids && ids_bytes <= row_bytes) {
      std::memcpy(h_src + rows_bytes, h_cpu_slots_all + slot_base, ids_bytes);
      if (loom_cuda_memcpy_h2d(compute_stream_, dst_stage, h_src, rows_bytes + ids_bytes) != 0 ||
          loom_dev_scatter_rows_bf16(compute_stream_, dst_stage, D, 0,
                                     d_moe_slots_bf16_.ptr, D,
                                     reinterpret_cast<const int32_t*>(dst_stage + rows_bytes),
                                     static_cast<int32_t>(count), D) != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    }
    int32_t* dst_ids = static_cast<int32_t*>(d_cpu_slot_ids_.ptr) + slot_base;
    if (loom_cuda_memcpy_h2d(compute_stream_, dst_stage, h_src, rows_bytes) != 0 ||
        loom_cuda_memcpy_h2d(compute_stream_, dst_ids, h_cpu_slots_all + slot_base, ids_bytes) != 0 ||
        loom_dev_scatter_rows_bf16(compute_stream_, dst_stage, D, 0,
                                   d_moe_slots_bf16_.ptr, D, dst_ids,
                                   static_cast<int32_t>(count), D) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };

  /* Check if 1-Layer-Ahead Attention-Window Prefetch (1LA, slots 2..3 or Direct-to-L1) hit Layer l! */
  struct LaScratchHit {
    size_t l2_pos = SIZE_MAX;
    int32_t eid = -1;
    int slot = -1;
    blocks::GpuExpertView view{};
  };
  LaScratchHit la_scratch_hits[kL2MaxLa];
  int n_la_scratch_hits = 0;
  int max_la_l1_wait_slot = -1;
  if (la_count_ > 0 && use_path_c_cpu && la_layer_id_ == cache_lid) {
    for (int p = 0; p < la_count_; ++p) {
      const int32_t leid = la_eids_[p];
      if (leid < 0 || leid >= E) continue;
      if (la_installed_l1_[p]) {
        /* Promoted straight into L1 VRAM during Attention: already routed to l1_slots if selected! */
        if (!eid_assigns[static_cast<size_t>(leid)].empty()) {
          ++la_hits_;
          ++la_slot_hits_[p];
          max_la_l1_wait_slot = kL2LaSlotBase + p;
        }
      } else {
        for (size_t i = 0; i < l2_hit_idxs.size(); ++i) {
          if (missed_eids[l2_hit_idxs[i]] == leid) {
            la_scratch_hits[n_la_scratch_hits++] = {i, leid, kL2LaSlotBase + p, la_views_[p]};
            ++la_hits_;
            ++la_slot_hits_[p];
            break;
          }
        }
      }
    }
  }

  auto run_moe_batch = [&](const int32_t* toks, const int32_t* slots, const int32_t* eids,
                           const float* weights, int32_t na) -> LoomStatus {
    if (na <= 0) return LOOM_OK;
    LoomRoutedMoeDesc md{};
    md.weight_dtype = LOOM_DTYPE_MXFP4_E2M1;
    md.scale_layout = LOOM_SCALE_BLOCK32_UE8M0;
    md.act_kind = LOOM_ACT_CLAMPED_SWIGLU;
    md.flags = LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP;
    md.act_ptr = dev_act_fp8;
    md.act_scale_ptr = dev_act_sc;
    md.expert_ptrs = gpu_expert_ptrs_scratch_.data();
    md.num_experts = E;
    md.assign_toks = toks;
    md.assign_slots = slots;
    md.assign_eids = eids;
    md.assign_weights = weights;
    md.num_assigns = na;
    md.hidden_dim = D;
    md.inter_dim = I;
    md.swiglu_limit = cfg_.swiglu_limit;
    md.mid_bf16 = d_moe_mid_bf16_.ptr;
    md.mid_q = d_moe_mid_fp8_.ptr;
    md.mid_scale = d_moe_mid_sc_.ptr;
    md.out_slots_bf16 = d_moe_slots_bf16_.ptr;
    return (loom_op_routed_moe(compute_stream_, &md) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
  };

  bool l1_launched = false;
  bool shared_w2_launched = shared_already_launched;
  LoomStatus st = LOOM_OK;
  auto launch_gpu_work = [&](bool also_run_shared_w2) -> LoomStatus {
    if (l1_launched) return LOOM_OK;
    l1_launched = true;
    const auto tl1 = profile_enabled_ ? Clock::now() : Clock::time_point{};
    /* Shared expert w1 + w3 + SwiGLU overlap 100% with Zen 5 CPU MoE & L3 NVMe reads!
     * (Skipped here when already captured inside the per-layer CUDA graph right after router signal.) */
    if (!shared_already_launched) {
      LoomStatus lst = run_linear(layer.shared_w1, x_bf16, dev_act_fp8, dev_act_sc, T, d_shared_g_.ptr);
      if (lst != LOOM_OK) return lst;
      lst = run_linear(layer.shared_w3, x_bf16, dev_act_fp8, dev_act_sc, T, d_shared_u_.ptr);
      if (lst != LOOM_OK) return lst;
      if (loom_dsv41_clamped_swiglu_bf16(compute_stream_, d_shared_g_.ptr, d_shared_u_.ptr,
                                         static_cast<int64_t>(T) * I, cfg_.swiglu_limit, d_shared_mid_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (!l1_slots.empty() || n_la_scratch_hits > 0) {
      /* GPU-only stream wait if an async L2->L1 promote batch or 1LA DMA touched this layer! */
      if (!l1_slots.empty()) {
        ensure_promote_ready_for_layer(cache_lid);
      }
      int max_la_wait_slot = max_la_l1_wait_slot;
      for (int h = 0; h < n_la_scratch_hits; ++h) {
        const auto& hit = la_scratch_hits[h];
        if (hit.slot > max_la_wait_slot) max_la_wait_slot = hit.slot;
        gpu_expert_ptrs_scratch_[static_cast<size_t>(hit.eid)] = {
            hit.view.gate_w, hit.view.gate_sf, hit.view.up_w,
            hit.view.up_sf,  hit.view.down_w,  hit.view.down_sf};
      }

      if (max_la_wait_slot < 0) {
        LoomStatus rlst = run_moe_batch(l1_toks.data(), l1_slots.data(), l1_eids.data(),
                                        l1_weights.data(), static_cast<int32_t>(l1_slots.size()));
        if (rlst != LOOM_OK) return rlst;
      } else {
        auto is_la_l1_eid = [&](int32_t eid) -> bool {
          if (max_la_l1_wait_slot < 0) return false;
          for (int p = 0; p < la_count_; ++p) {
            if (la_installed_l1_[p] && la_eids_[p] == eid) return true;
          }
          return false;
        };
        const bool need_split_l1 = (max_la_l1_wait_slot >= 0) && (l1_slots.size() <= 128u);
        int32_t rdy_toks[128], rdy_slots[128], rdy_eids[128];
        float rdy_weights[128];
        int32_t def_toks[128], def_slots[128], def_eids[128];
        float def_weights[128];
        int32_t n_rdy = 0, n_def = 0;
        if (need_split_l1) {
          for (size_t i = 0; i < l1_slots.size(); ++i) {
            const int32_t eid = l1_eids[i];
            if (is_la_l1_eid(eid)) {
              def_toks[n_def] = l1_toks[i];
              def_slots[n_def] = l1_slots[i];
              def_eids[n_def] = eid;
              def_weights[n_def] = l1_weights[i];
              ++n_def;
            } else {
              rdy_toks[n_rdy] = l1_toks[i];
              rdy_slots[n_rdy] = l1_slots[i];
              rdy_eids[n_rdy] = eid;
              rdy_weights[n_rdy] = l1_weights[i];
              ++n_rdy;
            }
          }
          if (n_rdy > 0) {
            LoomStatus rlst = run_moe_batch(rdy_toks, rdy_slots, rdy_eids, rdy_weights, n_rdy);
            if (rlst != LOOM_OK) return rlst;
          }
        } else if (max_la_l1_wait_slot < 0 && !l1_slots.empty()) {
          /* All l1_slots are already resident; only 1LA scratch hits need to wait on copy_stream_! */
          LoomStatus rlst = run_moe_batch(l1_toks.data(), l1_slots.data(), l1_eids.data(),
                                          l1_weights.data(), static_cast<int32_t>(l1_slots.size()));
          if (rlst != LOOM_OK) return rlst;
        }
        if (loom_cuda_stream_wait_event(compute_stream_, ev_l2_copy_done_[max_la_wait_slot]) != 0) {
          return LOOM_ERR_CUDA;
        }
        if (!need_split_l1 && max_la_l1_wait_slot >= 0 && !l1_slots.empty()) {
          LoomStatus rlst = run_moe_batch(l1_toks.data(), l1_slots.data(), l1_eids.data(),
                                          l1_weights.data(), static_cast<int32_t>(l1_slots.size()));
          if (rlst != LOOM_OK) return rlst;
        }
        for (int h = 0; h < n_la_scratch_hits; ++h) {
          const auto& hit = la_scratch_hits[h];
          for (const auto& a : eid_assigns[static_cast<size_t>(hit.eid)]) {
            if (n_def == 128) {
              LoomStatus dlst = run_moe_batch(def_toks, def_slots, def_eids, def_weights, n_def);
              if (dlst != LOOM_OK) return dlst;
              n_def = 0;
            }
            def_toks[n_def] = a.tok;
            def_slots[n_def] = a.slot;
            def_eids[n_def] = hit.eid;
            def_weights[n_def] = a.weight;
            ++n_def;
          }
        }
        if (n_def > 0) {
          LoomStatus dlst = run_moe_batch(def_toks, def_slots, def_eids, def_weights, n_def);
          if (dlst != LOOM_OK) return dlst;
        }
      }

      for (int h = 0; h < n_la_scratch_hits; ++h) {
        const int slot = la_scratch_hits[h].slot;
        if (loom_cuda_event_record(ev_l2_compute_done_[slot], compute_stream_) != 0) {
          return LOOM_ERR_CUDA;
        }
        la_used_scratch_[slot - kL2LaSlotBase] = true;
      }
    }
    if (also_run_shared_w2 && !shared_w2_launched) {
      LoomStatus lst = run_linear(layer.shared_w2, d_shared_mid_.ptr, nullptr, nullptr, T, d_shared_out_.ptr);
      if (lst != LOOM_OK) return lst;
      shared_w2_launched = true;
    }
    if (profile_enabled_) {
      loom_cuda_stream_sync(compute_stream_);
      prof_.moe_l1_us += us_since(tl1);
      prof_.l1_e += static_cast<uint32_t>(l1_slots.size());
    }
    return LOOM_OK;
  };

  /* Helper: Launch 1-Layer-Ahead Attention-Window L2->VRAM / Direct-to-L1 Prefetch (1LA, slots 2..4)!
   * Safe to launch ONLY when prior 1LA is drained (la_count_ == 0) & current Dual-Bus gpu_l2 H2Ds are queued
   * (uses disjoint slots 2..4, disjoint kPinLookahead pins, and shadow-aware cold L1 victims untouched
   * in current_step_), overlapping 1LA across L3 NVMe + reduce + Layer l+1 Attention! */
  bool la_launched_next = false;
  auto launch_1la_prefetch = [&]() {
    launch_moe_1la_prefetch(cache_lid, T, total_slots, K, router_already_d2h, use_path_c_cpu, la_launched_next);
  };
  bool l3_la_launched_next = false;
  auto launch_l3_1la_prefetch = [&]() {
    launch_moe_l3_1la_prefetch(cache_lid, total_slots, K, router_already_d2h, use_path_c_cpu, l3_la_launched_next);
  };

  /* 5. Execute L1 GPU + L2 RAM + L3 NVMe with 3-tier concurrent overlap! */
  if (!missed_eids.empty()) {
    if (profile_enabled_) {
      prof_.l2_e += static_cast<uint32_t>(l2_hit_idxs.size());
      prof_.l3_e += static_cast<uint32_t>(l3_miss_idxs.size());
    }

    if (use_path_c_cpu) {
      /* Spot 1 (L3->L2 ShuttlePaging): 0 demand L3 misses on Layer l -> NVMe I/O pool is 100% idle!
       * Fire Layer l+1 L3->L2 O_DIRECT prefetch NOW to overlap Layer l's entire cpu_l2 + gpu_l2 + Layer l+1 Attn! */
      if (l3_miss_idxs.empty()) {
        launch_l3_1la_prefetch();
      }
      /* PATH C (Decode / Verify): Dual-Bus Split-L2 (Zen 5 CPU || PCIe 5.0 H2D -> GPU) + L1 GPU + L3 NVMe!
       * On Ryzen 9 9950X + PCIe 5.0, PCIe DMA inside the IOD bypasses the CCD GMI3 link, lifting
       * aggregate DDR5-6000 bandwidth from 53 GB/s -> 73.4 GB/s (+39%) with 100% 0-ULP SPEC-EXACT parity!
       * With l2_gpu_split_pct_=46, N=3 splits 1 GPU + 2 CPU cleanly; N>=2 uses Dual-Bus ring slots 0..2
       * while slot 3 stays dedicated to 1LA Attention-window prefetch! */
      const bool promote_done =
          !promote_in_flight_ || (ev_promote_done_ != nullptr && loom_cuda_event_query(ev_promote_done_) == 0);
      if (promote_in_flight_ && promote_done) {
        drain_pending_promote(/*already_synced=*/true);
      }
      const bool copy_idle = !promote_in_flight_;
      auto& order = l2_order_scratch_;
      order.clear();
      for (size_t i = 0; i < l2_hit_idxs.size(); ++i) {
        bool hit_by_la = false;
        for (int h = 0; h < n_la_scratch_hits; ++h) {
          if (la_scratch_hits[h].l2_pos == i) {
            hit_by_la = true;
            break;
          }
        }
        if (!hit_by_la) order.push_back(i);
      }
      const size_t n_l2 = order.size();
      const int32_t eff_split_pct = l2_gpu_split_pct_;
      const bool single_l2_gpu = l2_single_gpu_;
      const bool single_multi_tok_l2 =
          (n_l2 == 1u) && (eid_assigns[static_cast<size_t>(missed_eids[l2_hit_idxs[order[0]]])].size() >= 2u);
      const bool split_beneficial = (n_l2 >= 2u) || single_multi_tok_l2 || single_l2_gpu || is_mtp;
      const bool can_split_l2 = (n_l2 > 0u) && (eff_split_pct > 0) && copy_idle && split_beneficial &&
                                (d_l2_split_buf_[0].ptr != nullptr);

      auto& cpu_l2_eids = cpu_l2_eids_scratch_;
      auto& cpu_l2_handles = cpu_l2_handles_scratch_;
      auto& gpu_l2_eids = gpu_l2_eids_scratch_;
      auto& gpu_l2_handles = gpu_l2_handles_scratch_;
      cpu_l2_eids.clear();
      cpu_l2_handles.clear();
      gpu_l2_eids.clear();
      gpu_l2_handles.clear();
      size_t n_gpu_l2 = 0u;
      if (can_split_l2) {
        /* Route multi-token L2 experts (m >= 2) to GPU first so CPU stays at peak M=1 DDR5 roofline;
         * tie-break by highest projected L1 hotness score so Zero-Copy Dual-Bus In-Place L1 Promotion
         * upgrades the hottest L2 misses straight into L1 VRAM using the exact same PCIe 5.0 DMA! */
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          const int32_t ea = missed_eids[l2_hit_idxs[a]];
          const int32_t eb = missed_eids[l2_hit_idxs[b]];
          const auto& aa = eid_assigns[static_cast<size_t>(ea)];
          const auto& ab = eid_assigns[static_cast<size_t>(eb)];
          if (aa.size() != ab.size()) return aa.size() > ab.size();
          const float raw_sa = expert_cache_.expert_score(cache_lid, static_cast<uint32_t>(ea)) +
                               ((isolate_l1 && !aa.empty() && aa.front().tok == 0) ? touch_mult : 0.0f);
          const float raw_sb = expert_cache_.expert_score(cache_lid, static_cast<uint32_t>(eb)) +
                               ((isolate_l1 && !ab.empty() && ab.front().tok == 0) ? touch_mult : 0.0f);
          const float sa = std::isfinite(raw_sa) ? raw_sa : 0.0f;
          const float sb = std::isfinite(raw_sb) ? raw_sb : 0.0f;
          return sa > sb;
        });
        if (n_l2 == 1u) {
          n_gpu_l2 = 1u;
        } else {
          /* Exact Minimax Dual-Bus Split: choose k = argmin_k max(gpu_work(k) / frac, cpu_work(k) / (1 - frac))
           * with multi-token CPU work weighting (1.0 + 0.12*(m_e - 1)) so GPU and CPU finish together
           * across DDR5-6000 dual-bus instead of under-allocating GPU by 1 expert on every even n_l2! */
          const double frac = static_cast<double>(eff_split_pct) / 100.0;
          split_weights_scratch_.resize(n_l2);
          for (size_t k = 0; k < n_l2; ++k) {
            const int32_t ek = missed_eids[l2_hit_idxs[order[k]]];
            const double me = static_cast<double>(std::max<size_t>(1u, eid_assigns[static_cast<size_t>(ek)].size()));
            split_weights_scratch_[k] = 1.0 + 0.12 * (me - 1.0);
          }
          n_gpu_l2 = memory::shuttle_minimax_dualbus_split(split_weights_scratch_.data(), n_l2, frac);
        }
        for (size_t k = 0; k < order.size(); ++k) {
          const size_t pos = order[k];
          const int32_t eid = missed_eids[l2_hit_idxs[pos]];
          if (k < n_gpu_l2) {
            gpu_l2_eids.push_back(eid);
            gpu_l2_handles.push_back(l2_handles[pos]);
          } else {
            cpu_l2_eids.push_back(eid);
            cpu_l2_handles.push_back(l2_handles[pos]);
          }
        }
      } else {
        for (size_t pos : order) {
          cpu_l2_eids.push_back(missed_eids[l2_hit_idxs[pos]]);
          cpu_l2_handles.push_back(l2_handles[pos]);
        }
      }
      n_gpu_l2 = gpu_l2_eids.size();

      /* Pre-reserve ALL per-layer/per-wave scratch containers BEFORE launching any async CPU or DMA work
       * so zero heap growth / std::bad_alloc can occur while workers or Copy-Engine DMAs are in flight! */
      cpu_moe_tasks_scratch_.reserve(missed_eids.size());
      l3_ready_scratch_.reserve(l3_miss_idxs.size());
      l3_eids_scratch_.reserve(l3_miss_idxs.size());
      l3_handles_scratch_.reserve(l3_miss_idxs.size());
      h_cpu_gather_fp8_.reserve(static_cast<size_t>(total_slots) * D);
      h_cpu_gather_sc_.reserve(static_cast<size_t>(total_slots) * (D / 32));
      h_cpu_gather_weights_.reserve(static_cast<size_t>(total_slots));

      abort_drain_la = true;
      size_t l2_rows = 0;
      const auto tl2 = profile_enabled_ ? Clock::now() : Clock::time_point{};
      if (!cpu_l2_eids.empty()) {
        build_cpu_tasks(cpu_l2_eids, cpu_l2_handles, /*slot_base=*/0, l2_rows);
        if (cpu_batch_guard.begin(cpu_moe_tasks_scratch_.data(),
                                  static_cast<uint32_t>(cpu_moe_tasks_scratch_.size())) != 0) {
          return LOOM_ERR_CUDA;
        }
      }

      /* Double-buffered Dual-Bus waves: wave 0 = single expert 0 (min 18 MiB fill bubble!),
       * subsequent waves batch up to 2 experts per half ({0,1} vs {2,3}) -> ~2x fewer WDDM events & launches! */
      const bool dualbus_l1_promote = dualbus_l1_promote_;
      int n_slots = 0;
      while (n_slots < kL2DualBusSlots && d_l2_split_buf_[n_slots].ptr != nullptr) ++n_slots;
      if (n_slots <= 0) n_slots = 1;
      const bool use_2exp_waves = (n_slots >= 4);
      const size_t n_waves =
          (n_gpu_l2 == 0u) ? 0u : (use_2exp_waves ? (1u + (n_gpu_l2 - 1u + 1u) / 2u) : n_gpu_l2);
      auto wave_bounds = [&](size_t w, size_t& beg, size_t& end) {
        if (use_2exp_waves) {
          beg = (w == 0u) ? 0u : (1u + (w - 1u) * 2u);
          end = (w == 0u) ? 1u : std::min(n_gpu_l2, beg + 2u);
        } else {
          beg = w;
          end = w + 1u;
        }
      };
      bool all_ring_evs_ok = use_2exp_waves;
      for (int rs = 0; rs < kDualBusDmaRingSlots; ++rs) {
        if (ev_dualbus_dma_done_[rs] == nullptr) { all_ring_evs_ok = false; break; }
      }
      const bool defer_dualbus_unpin = (n_waves > 0u) && all_ring_evs_ok;
      const int db_ring_slot = dualbus_dma_ring_cur_;
      if (defer_dualbus_unpin && dualbus_dma_in_flight_[db_ring_slot]) {
        if (loom_cuda_stream_query(copy_stream_) == 0) {
          drain_pending_dualbus_dma(/*already_synced=*/true);
        } else if (loom_cuda_event_query(ev_dualbus_dma_done_[db_ring_slot]) == 0) {
          drain_dualbus_dma_slot(db_ring_slot, /*already_synced=*/true);
        } else {
          drain_dualbus_dma_slot(db_ring_slot, /*already_synced=*/false);
        }
      }
      blocks::GpuExpertView split_views[kL2DualBusSlots];
      bool gpu_l2_copied = false;
      int last_copied_slot = 0;

      auto stage_one_gpu_expert = [&](int32_t eid, const memory::L2ExpertHandle& h,
                                      int slot, bool& used_scratch_flag) -> bool {
        copy_stream_dirty = true;
        bool installed_l1 = false;
        if (dualbus_l1_promote) {
          const auto& arefs = eid_assigns[static_cast<size_t>(eid)];
          const float proj_bonus =
              is_mtp ? (static_cast<float>(arefs.size()) * touch_mult)
                     : ((isolate_l1 && !arefs.empty() && arefs.front().tok == 0) ? touch_mult : 0.0f);
          installed_l1 = expert_cache_.try_promote_dualbus_inplace(
              cache_lid, static_cast<uint32_t>(eid), proj_bonus,
              h.slab_base, h.slot_desc, copy_stream_, split_views[slot],
              /*protect_layer_begin=*/active_num_layers_);
        }
        if (!installed_l1) {
          if (!expert_cache_.upload_expert_to_dev_ptr(
                  h.slab_base, h.slot_desc, d_l2_split_buf_[slot].ptr, -1, copy_stream_, split_views[slot],
                  /*pending_swizzles=*/nullptr, d_l2_split_buf_[slot].bytes)) {
            return false;
          }
          used_scratch_flag = true;
        }
        return true;
      };

      auto stage_wave = [&](size_t w) -> bool {
        size_t wb = 0u, we = 0u;
        wave_bounds(w, wb, we);
        const int ev_idx = use_2exp_waves ? static_cast<int>(w & 1u) : static_cast<int>(w % static_cast<size_t>(n_slots));
        if (use_2exp_waves) {
          if (dualbus_half_used_scratch_[ev_idx]) {
            if (loom_cuda_stream_wait_event(copy_stream_, ev_l2_compute_done_[ev_idx]) != 0) return false;
            dualbus_half_used_scratch_[ev_idx] = false;
          }
          const int slot_base = ev_idx * 2;
          for (size_t j = wb; j < we; ++j) {
            const int slot = slot_base + static_cast<int>(j - wb);
            if (!stage_one_gpu_expert(gpu_l2_eids[j], gpu_l2_handles[j], slot, dualbus_half_used_scratch_[ev_idx])) {
              return false;
            }
          }
        } else {
          if (w >= static_cast<size_t>(n_slots)) {
            if (loom_cuda_stream_wait_event(copy_stream_, ev_l2_compute_done_[ev_idx]) != 0) return false;
          }
          bool dummy = false;
          if (!stage_one_gpu_expert(gpu_l2_eids[wb], gpu_l2_handles[wb], ev_idx, dummy)) return false;
        }
        if (loom_cuda_event_record(ev_l2_copy_done_[ev_idx], copy_stream_) != 0) return false;
        gpu_l2_copied = true;
        last_copied_slot = ev_idx;
        return true;
      };

      const size_t init_waves = (n_waves == 0u) ? 0u : (use_2exp_waves ? std::min<size_t>(n_waves, 2u) : 1u);
      for (size_t iw = 0; iw < init_waves; ++iw) {
        if (!stage_wave(iw)) return LOOM_ERR_CUDA;
      }
      if (init_waves > 0u) loom_cuda_stream_query(copy_stream_);

      /* While Zen 5 crunches cpu_l2 AND PCIe 5.0 DMAs gpu_l2[0..init_waves) AND NVMe fetches L3, run shared+L1!
       * When use_pkt==false (T=9..15 Path C prefill), dev_act_fp8 aliases d_act_fp8_, which run_linear(shared_w2)
       * would overwrite before Dual-Bus gpu_l2 waves read it -> defer shared_w2 to Step 6! */
      st = launch_gpu_work(/*also_run_shared_w2=*/(use_pkt || n_waves == 0u));
      if (st != LOOM_OK) return st;

      if (n_waves > 0u) {
        int32_t g_toks[64], g_slots[64], g_eids[64];
        float g_weights[64];
        for (size_t w = 0; w < n_waves; ++w) {
          size_t wb = 0u, we = 0u;
          wave_bounds(w, wb, we);
          const int ev_idx = use_2exp_waves ? static_cast<int>(w & 1u) : static_cast<int>(w % static_cast<size_t>(n_slots));
          if (!use_2exp_waves && w + 1u < n_waves) {
            if (!stage_wave(w + 1u)) return LOOM_ERR_CUDA;
          }
          if (loom_cuda_stream_wait_event(compute_stream_, ev_l2_copy_done_[ev_idx]) != 0) {
            return LOOM_ERR_CUDA;
          }
          const int slot_base = use_2exp_waves ? (ev_idx * 2) : ev_idx;
          int32_t na = 0;
          for (size_t j = wb; j < we; ++j) {
            const int slot = slot_base + static_cast<int>(j - wb);
            const auto& sv = split_views[slot];
            const int32_t eid = gpu_l2_eids[j];
            gpu_expert_ptrs_scratch_[static_cast<size_t>(eid)] = {
                sv.gate_w, sv.gate_sf, sv.up_w, sv.up_sf, sv.down_w, sv.down_sf};
            for (const auto& a : eid_assigns[static_cast<size_t>(eid)]) {
              if (na == 64) {
                if (run_moe_batch(g_toks, g_slots, g_eids, g_weights, na) != LOOM_OK) return LOOM_ERR_CUDA;
                na = 0;
              }
              g_toks[na] = a.tok;
              g_slots[na] = a.slot;
              g_eids[na] = eid;
              g_weights[na] = a.weight;
              ++na;
            }
          }
          if ((na > 0 && run_moe_batch(g_toks, g_slots, g_eids, g_weights, na) != LOOM_OK) ||
              loom_cuda_event_record(ev_l2_compute_done_[ev_idx], compute_stream_) != 0) {
            return LOOM_ERR_CUDA;
          }
          if (use_2exp_waves && w + init_waves < n_waves) {
            if (!stage_wave(w + init_waves)) return LOOM_ERR_CUDA;
          }
        }
        if (n_waves > init_waves) loom_cuda_stream_query(copy_stream_);
      }
      /* Single non-blocking WDDM flush of all queued shared + L1 + Dual-Bus compute right before blocking on CPU/L3! */
      if (!profile_enabled_ && (cpu_batch_guard.in_flight() || !l3_miss_idxs.empty() || n_waves > 0u)) {
        loom_cuda_stream_query(compute_stream_);
      }

      if (fast_profile_enabled_) {
        fprof_.plan_l1_us += us_since(t_plan0);
        fprof_.u1_e += static_cast<uint32_t>(moe_plan_scratch_.l1_eids.size());
        fprof_.u2_cpu += static_cast<uint32_t>(cpu_l2_eids.size());
        fprof_.u2_gpu += static_cast<uint32_t>(gpu_l2_eids.size());
        fprof_.u2_la += static_cast<uint32_t>(n_la_scratch_hits);
      }
      const auto t_l2w0 = fast_profile_enabled_ ? Clock::now() : Clock::time_point{};

      if (cpu_batch_guard.in_flight()) {
        if (cpu_batch_guard.wait() != 0) return LOOM_ERR_CUDA;
        st = upload_cpu_slots(/*slot_base=*/0, l2_rows, /*allow_inline_ids=*/l3_miss_idxs.empty());
        if (st != LOOM_OK) return st;
      }
      const auto t_l2g0 = fast_profile_enabled_ ? Clock::now() : Clock::time_point{};
      if (fast_profile_enabled_) fprof_.l2_cpu_us += us_since(t_l2w0);
      if (gpu_l2_copied) {
        if (defer_dualbus_unpin &&
            loom_cuda_event_record(ev_dualbus_dma_done_[db_ring_slot], copy_stream_) == 0) {
          /* Pin Dual-Bus L2 source frames in the 4-slot Deferred Unpin Ring and skip blocking event_sync!
           * 1LA uses disjoint slots 2..4 & disjoint kPinLookahead pins, so both overlap safely on copy_stream_! */
          shuttle_.pin_frames_for_dualbus_dma(db_ring_slot, gpu_l2_handles);
          dualbus_dma_in_flight_[db_ring_slot] = true;
          dualbus_dma_ring_cur_ = (db_ring_slot + 1) % kDualBusDmaRingSlots;
          gpu_dma_deferred = true;
          copy_stream_dirty = false;
          loom_cuda_stream_query(copy_stream_);
        } else {
          if (loom_cuda_event_sync(ev_l2_copy_done_[last_copied_slot]) != 0) return LOOM_ERR_CUDA;
          copy_stream_dirty = false;
          if (l3_miss_idxs.empty() && !la_launched_next && la_count_ > 0) {
            drain_pending_la(/*already_synced=*/true);
          }
        }
      }
      if (!l3_miss_idxs.empty() && !la_launched_next) {
        /* 1LA lookahead overlaps Layer l's L3 NVMe wait; drain prior 1LA cleanly before launching next! */
        drain_pending_la();
        launch_1la_prefetch();
      } else if (l3_miss_idxs.empty() && !la_launched_next && la_count_ > 0 &&
                 ev_l2_copy_done_[kL2LaSlotBase + la_count_ - 1] != nullptr &&
                 loom_cuda_event_query(ev_l2_copy_done_[kL2LaSlotBase + la_count_ - 1]) == 0) {
        drain_pending_la(/*already_synced=*/true);
      }
      if (fast_profile_enabled_) {
        fprof_.l2_gpu_us += us_since(t_l2g0);
        fprof_.l2_wait_us += us_since(t_l2w0);
      }
      if (profile_enabled_ && !l2_hit_idxs.empty()) prof_.moe_l2_us += us_since(tl2);

      if (!l3_miss_idxs.empty()) {
        const uint64_t tl3_ns = (track_spec || profile_enabled_ || fast_profile_enabled_) ? pal::monotonic_ns() : 0ULL;
        if (fast_profile_enabled_) {
          fprof_.u3_e += static_cast<uint32_t>(l3_miss_idxs.size());
          ++fprof_.l3_layers;
        }
        size_t l3_slot_cursor = l2_rows;
        size_t prev_slot_base = 0;
        size_t prev_rows = 0;
        bool l3_all_done = false;
        auto& l3_ready = l3_ready_scratch_;
        auto& l3_eids = l3_eids_scratch_;
        auto& l3_handles = l3_handles_scratch_;

        /* Pure streaming Zen 5 AVX-512 CPU waves for L3 NVMe arrivals: CPU MoE (~0.26 ms/expert) is ~11x
         * faster than NVMe O_DIRECT (~3.0 ms/expert), so overlapping CPU wave i behind NVMe read i+1 hides
         * ~100% of compute with ZERO PCIe contention against NVMe, ZERO gsync tail stall, and ZERO L1 pollution! */
        while (!l3_all_done) {
          l3_ready.clear();
          if (!shuttle_.wait_next_l3_experts(l3_ready, l3_all_done)) {
            return LOOM_ERR_IO;
          }
          if (fast_profile_enabled_ && !l3_ready.empty()) ++fprof_.l3_waves;
          /* Finish previous overlapped CPU wave before mutating h_cpu_gather_* for the next wave! */
          if (cpu_batch_guard.in_flight()) {
            if (cpu_batch_guard.wait() != 0) return LOOM_ERR_CUDA;
            st = upload_cpu_slots(prev_slot_base, prev_rows, /*allow_inline_ids=*/false);
            if (st != LOOM_OK) return st;
            loom_cuda_stream_query(compute_stream_);
          }
          if (!l3_ready.empty()) {
            l3_eids.clear();
            l3_handles.clear();
            for (const auto& [jidx, handle] : l3_ready) {
              l3_eids.push_back(missed_eids[l3_miss_idxs[jidx]]);
              l3_handles.push_back(handle);
            }
            size_t wave_rows = 0;
            build_cpu_tasks(l3_eids, l3_handles, /*slot_base=*/l3_slot_cursor, wave_rows);
            if (cpu_batch_guard.begin(cpu_moe_tasks_scratch_.data(),
                                      static_cast<uint32_t>(cpu_moe_tasks_scratch_.size())) != 0) {
              return LOOM_ERR_CUDA;
            }
            prev_slot_base = l3_slot_cursor;
            prev_rows = wave_rows;
            l3_slot_cursor += wave_rows;
          }
          /* Spot 2 (L3->L2 ShuttlePaging): Demand L3 I/O finished -> immediately overlap Layer l+1
           * precision-gated L3->L2 NVMe prefetch behind the final L3 CPU wave + reduce + Layer l+1 Attn! */
          if (l3_all_done) {
            launch_l3_1la_prefetch();
          }
        }

        if (cpu_batch_guard.in_flight()) {
          if (cpu_batch_guard.wait() != 0) return LOOM_ERR_CUDA;
          st = upload_cpu_slots(prev_slot_base, prev_rows, /*allow_inline_ids=*/false);
          if (st != LOOM_OK) return st;
        }

        if (tl3_ns != 0ULL) {
          const double l3_us = static_cast<double>(pal::monotonic_ns() - tl3_ns) / 1e3;
          if (profile_enabled_) prof_.moe_l3_us += l3_us;
          if (fast_profile_enabled_) fprof_.l3_wait_us += l3_us;
          if (track_spec) spec_tier_counts_.unhidden_l3_ms += l3_us / 1e3;
        }
      }
    } else {
      /* PATH B (Prefill): Stage L2+L3 experts in GPU ping-pong staging chunks -> SM120 GPU! */
      drain_pending_dualbus_dma();
      drain_pending_la();
      drain_pending_promote();
      st = launch_gpu_work(/*also_run_shared_w2=*/false);
      if (st != LOOM_OK) return st;
      const bool has_staging = expert_cache_.ensure_prefill_staging(8u);
      if (has_staging) {
        const uint32_t chunk_cap = expert_cache_.staging_half_capacity();
        int half = 0;
        auto stage_and_run_batch = [&](const std::vector<int32_t>& eids_b,
                                       const std::vector<memory::L2ExpertHandle>& handles_b) -> LoomStatus {
          for (size_t off = 0; off < eids_b.size(); off += chunk_cap) {
            const size_t cnt = std::min<size_t>(chunk_cap, eids_b.size() - off);
            std::vector<int32_t> b_toks, b_slots, b_eids;
            std::vector<float> b_weights;
            for (size_t j = 0; j < cnt; ++j) {
              const int32_t eid = eids_b[off + j];
              const auto& h = handles_b[off + j];
              blocks::GpuExpertView sv{};
              if (shuttle_.is_experts_l3_tiered()) compute_stream_dirty = true;
              if (!expert_cache_.stage_prefill_expert(half, static_cast<uint32_t>(j),
                                                      h.slab_base, h.slot_desc, compute_stream_, sv)) {
                return LOOM_ERR_CUDA;
              }
              gpu_expert_ptrs_scratch_[static_cast<size_t>(eid)] = {
                  sv.gate_w, sv.gate_sf, sv.up_w, sv.up_sf, sv.down_w, sv.down_sf};
              for (const auto& a : eid_assigns[static_cast<size_t>(eid)]) {
                b_toks.push_back(a.tok);
                b_slots.push_back(a.slot);
                b_eids.push_back(eid);
                b_weights.push_back(a.weight);
              }
            }
            if (loom_dsv41_mxfp4_moe_assigns_bf16_ex(
                    compute_stream_, d_act_fp8_.ptr, d_act_ue8m0_.ptr,
                    gpu_expert_ptrs_scratch_.data(), E,
                    b_toks.data(), b_slots.data(), b_eids.data(), b_weights.data(),
                    static_cast<int32_t>(b_slots.size()), D, I, cfg_.swiglu_limit,
                    LOOM_MOE_FLAG_STRICT_CROSS_TIER_0ULP,
                    d_moe_mid_bf16_.ptr, d_moe_mid_fp8_.ptr, d_moe_mid_sc_.ptr,
                    d_moe_slots_bf16_.ptr) != 0) {
              return LOOM_ERR_CUDA;
            }
            half ^= 1;
          }
          return LOOM_OK;
        };

        /* Overlap L2-hit GPU staging + compute concurrently with async L3 NVMe O_DIRECT reads! */
        std::vector<int32_t> l2_eids;
        l2_eids.reserve(l2_hit_idxs.size());
        for (size_t idx : l2_hit_idxs) l2_eids.push_back(missed_eids[idx]);
        if (!l2_eids.empty()) {
          st = stage_and_run_batch(l2_eids, l2_handles);
          if (st != LOOM_OK) return st;
        }
        if (!l3_miss_idxs.empty()) {
          std::vector<memory::L2ExpertHandle> l3_handles;
          if (!shuttle_.wait_layer_l3_experts(l3_handles)) return LOOM_ERR_IO;
          std::vector<int32_t> l3_eids;
          l3_eids.reserve(l3_miss_idxs.size());
          for (size_t idx : l3_miss_idxs) l3_eids.push_back(missed_eids[idx]);
          st = stage_and_run_batch(l3_eids, l3_handles);
          if (st != LOOM_OK) return st;
        }
        /* CRITICAL: Keep pinned L2 frames alive until compute_stream_ completes async H2D reads! */
        if (shuttle_.is_experts_l3_tiered()) {
          if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
          compute_stream_dirty = false;
        }
      } else {
        /* Low-VRAM fallback: execute prefill misses on Zen 5 AVX-512 CPU! */
        std::vector<int32_t> all_miss_eids;
        std::vector<memory::L2ExpertHandle> all_miss_handles;
        all_miss_eids.reserve(missed_eids.size());
        all_miss_handles.reserve(missed_eids.size());
        for (size_t i = 0; i < l2_hit_idxs.size(); ++i) {
          all_miss_eids.push_back(missed_eids[l2_hit_idxs[i]]);
          all_miss_handles.push_back(l2_handles[i]);
        }
        if (!l3_miss_idxs.empty()) {
          std::vector<memory::L2ExpertHandle> l3_handles;
          if (!shuttle_.wait_layer_l3_experts(l3_handles)) return LOOM_ERR_IO;
          for (size_t i = 0; i < l3_miss_idxs.size(); ++i) {
            all_miss_eids.push_back(missed_eids[l3_miss_idxs[i]]);
            all_miss_handles.push_back(l3_handles[i]);
          }
        }
        if (!h_act_fp8_pin_.ensure(act_fp8_bytes) || !h_act_ue8m0_pin_.ensure(act_sc_bytes)) {
          return LOOM_ERR_OOM_HOST;
        }
        if (loom_cuda_memcpy_d2h(compute_stream_, h_act_fp8_pin_.data(), d_act_fp8_.ptr, act_fp8_bytes) != 0 ||
            loom_cuda_memcpy_d2h(compute_stream_, h_act_ue8m0_pin_.data(), d_act_ue8m0_.ptr, act_sc_bytes) != 0 ||
            loom_cuda_stream_sync(compute_stream_) != 0) {
          return LOOM_ERR_CUDA;
        }
        size_t fb_rows = 0;
        build_cpu_tasks(all_miss_eids, all_miss_handles, /*slot_base=*/0, fb_rows);
        if (loom_cpu_run_mxfp4_routed_moe_experts(cpu_pool_, cpu_moe_tasks_scratch_.data(),
                                                  static_cast<uint32_t>(cpu_moe_tasks_scratch_.size())) != 0) {
          return LOOM_ERR_CUDA;
        }
        st = upload_cpu_slots(/*slot_base=*/0, fb_rows);
        if (st != LOOM_OK) return st;
      }
    }

    shuttle_.unpin_layer_experts();
    layer_pinned = false;
    layer_abort_guard.disarm();
  } else {
    layer_abort_guard.disarm();
    /* Spot 1 (all L1 hits -> 0 demand L3 misses): overlap Layer l+1 L3->L2 prefetch with L1 GPU + Attn! */
    launch_l3_1la_prefetch();
    st = launch_gpu_work(/*also_run_shared_w2=*/true);
    if (st != LOOM_OK) return st;
    if (fast_profile_enabled_) {
      fprof_.plan_l1_us += us_since(t_plan0);
      fprof_.u1_e += static_cast<uint32_t>(moe_plan_scratch_.l1_eids.size());
    }
  }

  /* 6. Finish shared expert w2 (if Path B) + deterministic ascending-k slot reduction -> out_bf16[T, D]!
   *    Enqueue reduction onto compute_stream_ BEFORE launching next-layer 1LA so GPU never waits on CPU! */
  const auto tred = (profile_enabled_ || fast_profile_enabled_) ? Clock::now() : Clock::time_point{};
  if (!shared_w2_launched) {
    st = run_linear(layer.shared_w2, d_shared_mid_.ptr, nullptr, nullptr, T, d_shared_out_.ptr);
    if (st != LOOM_OK) return st;
  }
  if (hc_residual_bf16 && hc_post_f32 && hc_comb_f32 && hc_out_x_bf16) {
    if (loom_dsv41_reduce_moe_hc_post_bf16(compute_stream_, d_moe_slots_bf16_.ptr, d_shared_out_.ptr,
                                           hc_residual_bf16, hc_post_f32, hc_comb_f32,
                                           T, K, static_cast<int32_t>(cfg_.hc_mult), D, hc_out_x_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_dsv41_reduce_moe_slots_bf16(compute_stream_, d_moe_slots_bf16_.ptr, d_shared_out_.ptr,
                                         T, K, D, out_bf16) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (profile_enabled_) {
    loom_cuda_stream_sync(compute_stream_);
    prof_.moe_red_us += us_since(tred);
  } else {
    /* Unconditional WDDM flush right after scatter+reduce_moe_hc_post: empirically saves ~1.5ms/step on gsync
     * by avoiding a WDDM batch-split penalty when mixing non-graph kernels with Layer l+1's cudaGraphLaunch! */
    loom_cuda_stream_query(compute_stream_);
    if (fast_profile_enabled_) fprof_.red_enq_us += us_since(tred);
  }

  /* 6b. Non-blocking 1LA completion poll + Layer l+1 1LA launch (if not already overlapped behind L3 NVMe!). */
  if (!la_launched_next) {
    if (la_count_ > 0 && ev_l2_copy_done_[kL2LaSlotBase + la_count_ - 1] != nullptr &&
        loom_cuda_event_query(ev_l2_copy_done_[kL2LaSlotBase + la_count_ - 1]) == 0) {
      drain_pending_la(/*already_synced=*/true);
    }
    launch_1la_prefetch();
  }
  return LOOM_OK;
}

}  // namespace loom
