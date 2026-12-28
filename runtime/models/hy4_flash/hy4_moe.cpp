#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace loom {

bool Hy4FlashModel::can_use_int4_layer_w4a8() const {
  return is_int4_moe_ && cpu_emulate_w4a4_ && hy4_ops_ != nullptr &&
         cfg_.routed_expert_hidden_size > 0 && cfg_.moe_intermediate_size > 0 &&
         (cfg_.routed_expert_hidden_size & 127) == 0 && (cfg_.moe_intermediate_size & 127) == 0 &&
         hy4_ops_->struct_size >= LOOM_EXT_HY4_V2_LAYER_SIZE &&
         hy4_ops_->int4_g128_decode_layer_f64 != nullptr &&
         hy4_ops_->int4_g128_decode_moe_f64 != nullptr &&
         hy4_ops_->int4_g128_decode_moe_set_f64 != nullptr;
}

void Hy4FlashModel::reserve_moe_host_scratch() {
  const size_t max_groups = static_cast<size_t>(
      std::max<int32_t>(1, std::max<int32_t>(cfg_.n_routed_experts, cfg_.num_experts_per_tok)));
  const size_t k_wave = can_use_int4_layer_w4a8() ? kHy4Int4Wave : kHy4DualBusWave;
  const size_t max_la = static_cast<size_t>(
      std::max<uint32_t>(4u, std::max<uint32_t>(lookahead_k_shallow_, lookahead_k_deep_)));
  const size_t decode_rows = static_cast<size_t>(std::max<int32_t>(1, cfg_.num_experts_per_tok)) * 8u;

  /* Pre-reserve run_gpu_grouped_experts descriptor, fallback pointer/scale, and MoE wave host
   * vectors to upper bound E so they perform 0 reallocations even on first larger group count G. */
  moe_grouped_scratch_.reserve_groups(max_groups);
  if (is_int4_moe_) moe_grouped_scratch_.reserve_int4_decode(max_groups, decode_rows);

  moe_hit_pack_.views.reserve(max_groups);
  moe_hit_pack_.offsets.reserve(max_groups + 1u);
  moe_hit_pack_.row_to_tok.reserve(decode_rows);
  moe_hit_pack_.row_weights.reserve(decode_rows);

  moe_la_hit_pack_.views.reserve(max_la);
  moe_la_hit_pack_.offsets.reserve(max_la + 1u);
  moe_la_hit_pack_.row_to_tok.reserve(decode_rows);
  moe_la_hit_pack_.row_weights.reserve(decode_rows);

  moe_wave_pack_.views.reserve(k_wave);
  moe_wave_pack_.offsets.reserve(k_wave + 1u);
  moe_wave_pack_.row_to_tok.reserve(decode_rows);
  moe_wave_pack_.row_weights.reserve(decode_rows);

  moe_dualbus_order_.reserve(max_groups);
  moe_cpu_tasks_.reserve(max_groups);
  moe_cpu_int4_tasks_.reserve(max_groups);
  moe_miss_eids_.reserve(max_groups);
  moe_l2_hit_idxs_.reserve(max_groups);
  moe_l2_handles_.reserve(max_groups);
  moe_l3_miss_idxs_.reserve(max_groups);
  moe_l3_handles_.reserve(max_groups);
  moe_gpu_l2_idxs_.reserve(max_groups);
  moe_cpu_l2_idxs_.reserve(max_groups);
  moe_gpu_l2_handles_.reserve(max_groups);
  moe_cpu_l2_handles_.reserve(max_groups);
  moe_gpu_l2_views_.reserve(max_groups);
  moe_dualbus_swizzles_[0].reserve(k_wave);
  moe_dualbus_swizzles_[1].reserve(k_wave);
  moe_gpu_hits_scratch_.reserve(max_groups);
  moe_misses_scratch_.reserve(max_groups);
  moe_buckets_scratch_.reserve(max_groups);
  moe_eid_to_slot_.reserve(max_groups);
  lookahead_score_buf_.reserve(max_groups);
  lookahead_cand_list_.reserve(max_groups);
  lookahead_transient_views_.reserve(max_la);
}

LoomStatus Hy4FlashModel::run_gpu_grouped_experts(void* stream,
                                   int buf_idx,
                                   const void* d_x_lat_ptr,
                                   const std::vector<blocks::GpuExpertView>& views,
                                   const std::vector<int32_t>& offsets,
                                   const int32_t* h_row_to_tok,
                                   const float* h_row_weights,
                                   int32_t total_rows,
                                   bool use_f64_acc,
                                   int32_t zero_init_num_tokens,
                                   int32_t layer_tokens,
                                   int32_t split_row) {
  const int32_t G = static_cast<int32_t>(views.size());
  if (G == 0 || total_rows == 0) return LOOM_OK;

  const int32_t L_DIM = cfg_.routed_expert_hidden_size;
  const int32_t I_DIM = cfg_.moe_intermediate_size;
  int32_t max_me = 0;
  size_t need_sf = 0;
  for (int32_t g = 0; g < G; ++g) {
    const int32_t me = offsets[static_cast<size_t>(g + 1)] - offsets[static_cast<size_t>(g)];
    if (me > max_me) max_me = me;
    if (!is_int4_moe_) {
      need_sf += std::max(loom_cuda_nvfp4_sf_bytes(me, L_DIM), loom_cuda_nvfp4_sf_bytes(me, I_DIM));
    }
  }
  // Decode already knows the full token extent, including empty tokens.
  // Only independent add calls need to infer it from the row map.
  int32_t input_tokens = std::max(layer_tokens, zero_init_num_tokens);
  if (is_int4_moe_ && input_tokens == 0) {
    input_tokens = *std::max_element(h_row_to_tok, h_row_to_tok + total_rows) + 1;
  }
  const int32_t scratch_rows = is_int4_moe_ ? std::max(total_rows, input_tokens) : total_rows;
  LoomStatus st = ensure_moe_gpu_scratch(scratch_rows, need_sf);
  if (st != LOOM_OK) return st;

  auto& s = scratch_;
  if (is_int4_moe_) {
    if (use_f64_acc && max_me >= 1 &&
        ((L_DIM & 127) == 0) && ((I_DIM & 127) == 0) &&
        hy4_ops_->struct_size >= LOOM_EXT_HY4_V2_INT4_SIZE &&
        hy4_ops_->int4_g128_decode_moe_f64 && hy4_ops_->int4_g128_decode_moe_set_f64) {
      moe_grouped_scratch_.populate_int4_decode(views, offsets);
      if (moe_grouped_scratch_.int4_decode_descs.size() <= 65535u) {
        const LoomInt4DecodeMoeDesc desc{
            .x_lat_bf16 = d_x_lat_ptr,
            .h_experts = moe_grouped_scratch_.int4_decode_descs.data(),
            .num_experts = static_cast<int32_t>(moe_grouped_scratch_.int4_decode_descs.size()),
            .h_row_to_tok = h_row_to_tok,
            .h_row_weights = h_row_weights,
            .total_rows = total_rows,
            .num_tokens = input_tokens,
            .hidden_dim = L_DIM,
            .inter_dim = I_DIM,
            .swiglu_limit = cfg_.swiglu_limit,
            .emulate_w4a8 = cpu_emulate_w4a4_,
            .scratch_x_bf16 = s.d_moe_x.ptr,
            .scratch_x_scales_f32 = static_cast<float*>(s.d_moe_x_scales.ptr),
            .scratch_mid_bf16 = s.d_moe_mid.ptr,
            .scratch_mid_scales_f32 = static_cast<float*>(s.d_moe_mid_scales.ptr),
            .scratch_down_bf16 = s.d_moe_down.ptr,
            .out_acc_f64 = static_cast<double*>(s.d_routed_lat_f64.ptr),
        };
        // The grouped path never materializes separate gate/up matrices.
        // Scratch was reserved for every group before starting the layer.
        if (layer_tokens > 0 && s.d_moe_g.bytes < LOOM_HY4_INT4_COMPLETION_COUNT * sizeof(uint32_t)) {
          return LOOM_ERR_OOM_VRAM;
        }
        const uint64_t launch_start = profile_enabled_ ? pal::monotonic_ns() : 0;
        const bool first = zero_init_num_tokens > 0;
        const int32_t moe_rc = layer_tokens > 0
            ? hy4_ops_->int4_g128_decode_layer_f64(stream, &desc, first,
                  static_cast<uint32_t*>(s.d_moe_g.ptr), split_row)
            : loom::runtime::call_desc(first ? hy4_ops_->int4_g128_decode_moe_set_f64
                                             : hy4_ops_->int4_g128_decode_moe_f64, stream, desc);
        if (profile_enabled_) {
          ++step_prof_.int4_groups;
          step_prof_.int4_launch_ms += static_cast<double>(pal::monotonic_ns() - launch_start) / 1e6;
        }
        if (moe_rc != 0) return LOOM_ERR_CUDA;
        return LOOM_OK;
      }
    }
  } else {
    const size_t x_q_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(L_DIM) * sizeof(uint16_t);
    if (use_decode_nvfp4_moe_ && use_f64_acc && max_me >= 1 && max_me <= 8 &&
        ((L_DIM & 15) == 0) && ((I_DIM & 15) == 0) &&
        s.d_moe_x.bytes >= x_q_bytes && s.d_moe_g.bytes >= x_q_bytes) {
      moe_grouped_scratch_.populate_decode(views, offsets);
      const int32_t moe_rc = (zero_init_num_tokens > 0)
          ? loom::runtime::call_desc(hy4_ops_->nvfp4_decode_moe_set_f64, stream, LoomNvfp4DecodeMoeDesc{.x_lat_bf16 = d_x_lat_ptr, .h_experts = moe_grouped_scratch_.decode_descs.data(), .num_experts = G, .h_row_to_tok = h_row_to_tok, .h_row_weights = h_row_weights, .total_rows = total_rows, .num_tokens = zero_init_num_tokens, .hidden_dim = L_DIM, .inter_dim = I_DIM, .swiglu_limit = cfg_.swiglu_limit, .scratch_x_q_bf16 = s.d_moe_x.ptr, .scratch_x_q_up_bf16 = s.d_moe_g.ptr, .scratch_mid_bf16 = s.d_moe_mid.ptr, .scratch_down_bf16 = s.d_moe_down.ptr, .out_acc_f64 = static_cast<double*>(s.d_routed_lat_f64.ptr)})
          : loom::runtime::call_desc(hy4_ops_->nvfp4_decode_moe_f64, stream, LoomNvfp4DecodeMoeDesc{.x_lat_bf16 = d_x_lat_ptr, .h_experts = moe_grouped_scratch_.decode_descs.data(), .num_experts = G, .h_row_to_tok = h_row_to_tok, .h_row_weights = h_row_weights, .total_rows = total_rows, .num_tokens = 0, .hidden_dim = L_DIM, .inter_dim = I_DIM, .swiglu_limit = cfg_.swiglu_limit, .scratch_x_q_bf16 = s.d_moe_x.ptr, .scratch_x_q_up_bf16 = s.d_moe_g.ptr, .scratch_mid_bf16 = s.d_moe_mid.ptr, .scratch_down_bf16 = s.d_moe_down.ptr, .out_acc_f64 = static_cast<double*>(s.d_routed_lat_f64.ptr)});
      if (moe_rc != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    }
  }

  if (zero_init_num_tokens > 0 && use_f64_acc) {
    if (loom_cuda_memset(stream, s.d_routed_lat_f64.ptr, 0,
                         static_cast<size_t>(zero_init_num_tokens) * static_cast<size_t>(L_DIM) * sizeof(double)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const int b = buf_idx & 1;
  std::memcpy(s.h_gpu_row_to_tok[b].as<int32_t>(), h_row_to_tok, static_cast<size_t>(total_rows) * sizeof(int32_t));
  std::memcpy(s.h_gpu_row_weights[b].as<float>(), h_row_weights, static_cast<size_t>(total_rows) * sizeof(float));

  if (loom_cuda_memcpy_h2d(stream, s.d_moe_row_to_tok[b].ptr, s.h_gpu_row_to_tok[b].as<void>(),
                           static_cast<size_t>(total_rows) * sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(stream, s.d_moe_row_weights[b].ptr, s.h_gpu_row_weights[b].as<void>(),
                           static_cast<size_t>(total_rows) * sizeof(float)) != 0) {
    return LOOM_ERR_CUDA;
  }

  if (hy4_ops_->gather_rows_bf16(stream, d_x_lat_ptr, static_cast<const int32_t*>(s.d_moe_row_to_tok[b].ptr), total_rows, L_DIM, s.d_moe_x.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  if (is_int4_moe_) {
    void* deq_scratch = nullptr;
    if (max_me > 8) {
      const size_t need_deq = static_cast<size_t>(I_DIM) * static_cast<size_t>(L_DIM) * sizeof(uint16_t);
      if (s.d_fp8_dequant.bytes < need_deq) {
        if (!s.d_fp8_dequant.alloc(need_deq, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
      }
      deq_scratch = s.d_fp8_dequant.ptr;
    }
    const auto* x_base = static_cast<const uint8_t*>(s.d_moe_x.ptr);
    auto* g_base = static_cast<uint8_t*>(s.d_moe_g.ptr);
    auto* u_base = static_cast<uint8_t*>(s.d_moe_u.ptr);
    const auto* mid_base = static_cast<const uint8_t*>(s.d_moe_mid.ptr);
    auto* dn_base = static_cast<uint8_t*>(s.d_moe_down.ptr);
    const size_t x_row_b = static_cast<size_t>(L_DIM) * sizeof(uint16_t);
    const size_t mid_row_b = static_cast<size_t>(I_DIM) * sizeof(uint16_t);
    for (int32_t g = 0; g < G; ++g) {
      const int32_t row0 = offsets[static_cast<size_t>(g)];
      const int32_t me = offsets[static_cast<size_t>(g + 1)] - row0;
      if (me <= 0) continue;
      const auto& v = views[static_cast<size_t>(g)];
      if (hy4_ops_->int4_g128_gemm_bf16(stream, x_base + static_cast<size_t>(row0) * x_row_b,
                                        v.gate_w, v.gate_sf, me, I_DIM, L_DIM, cpu_emulate_w4a4_,
                                        1.0f, 0.0f, g_base + static_cast<size_t>(row0) * mid_row_b, deq_scratch) != 0 ||
          hy4_ops_->int4_g128_gemm_bf16(stream, x_base + static_cast<size_t>(row0) * x_row_b,
                                        v.up_w, v.up_sf, me, I_DIM, L_DIM, cpu_emulate_w4a4_,
                                        1.0f, 0.0f, u_base + static_cast<size_t>(row0) * mid_row_b, deq_scratch) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_swiglu_bf16(stream, s.d_moe_g.ptr, s.d_moe_u.ptr,
                              static_cast<int64_t>(total_rows) * I_DIM, cfg_.swiglu_limit, s.d_moe_mid.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    for (int32_t g = 0; g < G; ++g) {
      const int32_t row0 = offsets[static_cast<size_t>(g)];
      const int32_t me = offsets[static_cast<size_t>(g + 1)] - row0;
      if (me <= 0) continue;
      const auto& v = views[static_cast<size_t>(g)];
      if (hy4_ops_->int4_g128_gemm_bf16(stream, mid_base + static_cast<size_t>(row0) * mid_row_b,
                                        v.down_w, v.down_sf, me, L_DIM, I_DIM, cpu_emulate_w4a4_,
                                        1.0f, 0.0f, dn_base + static_cast<size_t>(row0) * x_row_b, deq_scratch) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  } else {
    const bool same_gate_up_in = moe_grouped_scratch_.populate_grouped(views);

    if (hy4_ops_->quantize_bf16_to_nvfp4_grouped(stream, s.d_moe_x.ptr, offsets.data(), moe_grouped_scratch_.gate_in.data(), G, L_DIM, s.d_moe_q.ptr, s.d_moe_sf.ptr) != 0 ||
        hy4_ops_->nvfp4_grouped_gemm_ptrs(stream, s.d_moe_q.ptr, s.d_moe_sf.ptr, moe_grouped_scratch_.gate_w.data(), moe_grouped_scratch_.gate_sf.data(), moe_grouped_scratch_.gate_alpha.data(), offsets.data(), G, I_DIM, L_DIM, s.d_moe_g.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    if (!same_gate_up_in) {
      if (hy4_ops_->quantize_bf16_to_nvfp4_grouped(stream, s.d_moe_x.ptr, offsets.data(), moe_grouped_scratch_.up_in.data(), G, L_DIM, s.d_moe_q.ptr, s.d_moe_sf.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (hy4_ops_->nvfp4_grouped_gemm_ptrs(stream, s.d_moe_q.ptr, s.d_moe_sf.ptr, moe_grouped_scratch_.up_w.data(), moe_grouped_scratch_.up_sf.data(), moe_grouped_scratch_.up_alpha.data(), offsets.data(), G, I_DIM, L_DIM, s.d_moe_u.ptr) != 0 ||
        loom_cuda_swiglu_bf16(stream, s.d_moe_g.ptr, s.d_moe_u.ptr,
                              static_cast<int64_t>(total_rows) * I_DIM, cfg_.swiglu_limit, s.d_moe_mid.ptr) != 0 ||
        hy4_ops_->quantize_bf16_to_nvfp4_grouped(stream, s.d_moe_mid.ptr, offsets.data(), moe_grouped_scratch_.down_in.data(), G, I_DIM, s.d_moe_q.ptr, s.d_moe_sf.ptr) != 0 ||
        hy4_ops_->nvfp4_grouped_gemm_ptrs(stream, s.d_moe_q.ptr, s.d_moe_sf.ptr, moe_grouped_scratch_.down_w.data(), moe_grouped_scratch_.down_sf.data(), moe_grouped_scratch_.down_alpha.data(), offsets.data(), G, L_DIM, I_DIM, s.d_moe_down.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  if (use_f64_acc) {
    if (hy4_ops_->scatter_weighted_add_bf16_to_f64(stream, s.d_moe_down.ptr, static_cast<const int32_t*>(s.d_moe_row_to_tok[b].ptr), static_cast<const float*>(s.d_moe_row_weights[b].ptr), total_rows, L_DIM, static_cast<double*>(s.d_routed_lat_f64.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (hy4_ops_->scatter_weighted_add_bf16_to_f32(stream, s.d_moe_down.ptr, static_cast<const int32_t*>(s.d_moe_row_to_tok[b].ptr), static_cast<const float*>(s.d_moe_row_weights[b].ptr), total_rows, L_DIM, static_cast<float*>(s.d_routed_lat_f32.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::stream_path_b_misses(uint32_t layer_idx,
                                               const void* d_xlat_ptr,
                                               const std::vector<GroupedExpert>& misses,
                                               bool first_half_busy,
                                               int32_t max_batch_rows,
                                               L2PinGuard& l2_pin_guard) {
  if (!moe_l3_miss_idxs_.empty() && !shuttle_.wait_layer_l3_experts(moe_l3_handles_)) {
    return LOOM_ERR_IO;
  }
  std::vector<memory::L2ExpertHandle> all_miss_handles(misses.size());
  for (size_t i = 0; i < moe_l2_hit_idxs_.size(); ++i) all_miss_handles[moe_l2_hit_idxs_[i]] = moe_l2_handles_[i];
  for (size_t i = 0; i < moe_l3_miss_idxs_.size(); ++i) all_miss_handles[moe_l3_miss_idxs_[i]] = moe_l3_handles_[i];
  if (shuttle_.is_experts_l3_tiered()) l2_pin_guard.sync_stream = copy_stream_;

  const uint32_t chunk_cap = expert_cache_.staging_half_capacity();
  bool half_used[2] = {first_half_busy, false};
  size_t miss_cursor = 0;
  uint32_t chunk_idx = 0;
  std::vector<blocks::GpuExpertCache::PendingSwizzle> c_swizzles;
  c_swizzles.reserve(chunk_cap);
  GroupedPack pack;
  while (miss_cursor < misses.size()) {
    const int half = static_cast<int>(chunk_idx & 1u);
    if (half_used[half] && loom_cuda_stream_wait_event(copy_stream_, ev_stage_consumed_[half]) != 0) {
      return LOOM_ERR_CUDA;
    }
    size_t count = 0;
    int32_t est_rows = 0;
    while (count < chunk_cap && (miss_cursor + count) < misses.size()) {
      const int32_t add_r = static_cast<int32_t>(misses[miss_cursor + count].assigns.size());
      if (max_batch_rows > 0 && count > 0 && est_rows + add_r > max_batch_rows) break;
      est_rows += add_r;
      ++count;
    }
    pack.reset(count);
    c_swizzles.clear();
    int32_t cur_row = 0;
    for (size_t j = 0; j < count; ++j) {
      const auto& ge = misses[miss_cursor + j];
      const auto& mh = all_miss_handles[miss_cursor + j];
      if (!mh.valid()) {
        std::fprintf(stderr, "[Loom][Hy4Flash] Missing L2/L3 expert L%u E%d\n", layer_idx, ge.eid);
        return LOOM_ERR_IO;
      }
      blocks::GpuExpertView v{};
      if (!expert_cache_.stage_prefill_expert(half, static_cast<uint32_t>(j),
                                              mh.slab_base, mh.slot_desc, copy_stream_, v, &c_swizzles)) {
        return LOOM_ERR_CUDA;
      }
      cur_row = pack.append(v, ge.assigns);
    }
    if (loom_cuda_event_record(ev_stage_ready_[half], copy_stream_) != 0) return LOOM_ERR_CUDA;
    if (half_used[half] && loom_cuda_event_sync(ev_stage_consumed_[half]) != 0) return LOOM_ERR_CUDA;
    if (loom_cuda_stream_wait_event(compute_stream_, ev_stage_ready_[half]) != 0 ||
        !expert_cache_.flush_swizzle_list(compute_stream_, c_swizzles)) {
      return LOOM_ERR_CUDA;
    }
    LoomStatus st = run_gpu_grouped_experts(compute_stream_, half, d_xlat_ptr, pack.views, pack.offsets,
                                            pack.row_to_tok.data(), pack.row_weights.data(), cur_row,
                                            /*use_f64_acc=*/true, /*zero_init_num_tokens=*/0);
    if (st != LOOM_OK) return st;
    if (loom_cuda_event_record(ev_stage_consumed_[half], compute_stream_) != 0) return LOOM_ERR_CUDA;
    half_used[half] = true;
    miss_cursor += count;
    ++chunk_idx;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::run_latent_moe_layer(uint32_t layer_idx,
                                const Hy4LayerGpu& lg,
                                int32_t T,
                                bool router_already_computed,
                                bool d2h_already_emitted,
                                bool is_first_prefill_chunk,
                                bool is_prefill_step,
                                bool next_ids_emitted,
                                bool router_mapped_signal,
                                bool shared_already_launched) {
  if (!shuttle_.is_experts_l3_tiered() && !loader_.expert_slab_base()) return LOOM_ERR_IO;

  const int32_t D = cfg_.hidden_size;
  const int32_t L_DIM = cfg_.routed_expert_hidden_size;
  const int32_t I_DIM = cfg_.moe_intermediate_size;
  const int32_t K_TOK = cfg_.num_experts_per_tok;
  auto& s = scratch_;
  const bool use_dec_pkt = can_use_dec_router_pkt(T);
  void* d_xlat_ptr = router_xlat_dev(T);
  const bool use_mapped_wait =
      use_dec_pkt && d2h_already_emitted && router_mapped_signal &&
      (s.d_dec_router_pkt_mapped.host_ptr != nullptr) && (s.d_router_flag_mapped.host_ptr != nullptr);

  const uint64_t tp_r0 = profile_enabled_ ? pal::monotonic_ns() : 0;
  /* 1. Router logits + Top-16 + Latent down projection on compute_stream_ (skipped if already inside CUDA Graph!) */
  if (!router_already_computed &&
      run_router_and_down(compute_stream_, lg, T, router_ids_dev(T), router_wts_dev(T), d_xlat_ptr) != LOOM_OK) {
    return LOOM_ERR_CUDA;
  }

  /* 2. Single-stream async D2H or Zero-Copy Mapped Signal (0 Copy-Engine DMA + 0 ev_d2h_done_ sync!). */
  const size_t topk_cnt = static_cast<size_t>(T) * K_TOK;
  const size_t xlat_cnt = static_cast<size_t>(T) * L_DIM;
  if (!d2h_already_emitted) {
    if (use_dec_pkt) {
      if (loom_cuda_memcpy_d2h(compute_stream_, s.h_dec_router_pkt.as<void>(),
                               s.d_dec_router_pkt.ptr, dec_router_pkt_bytes(T)) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (loom_cuda_memcpy_d2h(compute_stream_, s.h_topk_ids.as<void>(), s.d_topk_ids.ptr, topk_cnt * 4) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, s.h_topk_weights.as<void>(), s.d_topk_weights.ptr, topk_cnt * 4) != 0 ||
          loom_cuda_memcpy_d2h(compute_stream_, s.h_x_lat.as<void>(), s.d_x_lat.ptr, xlat_cnt * 2) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  if (!use_mapped_wait && loom_cuda_event_record(ev_d2h_done_, compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }

  const uint64_t tp_d2h0 = (profile_enabled_ || profile_layers_) ? pal::monotonic_ns() : 0;
  if (profile_enabled_) step_prof_.router_enq_ms += static_cast<double>(tp_d2h0 - tp_r0) / 1e6;

  /* 3. Wait IMMEDIATELY for router packet (mapped spin-wait when in-graph, else ev_d2h_done_ sync). */
  if (use_mapped_wait) {
    if (loom_dev_wait_mapped_signal(compute_stream_,
                                    static_cast<const uint32_t*>(s.d_router_flag_mapped.host_ptr),
                                    router_signal_seq_, /*timeout_ms=*/2000u) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_cuda_event_sync(ev_d2h_done_) != 0) return LOOM_ERR_CUDA;
  }
  // The router packet follows all preceding compute-stream waits on
  // ev_l2_copy_done_. It is now safe to recycle the previous layer's frames.
  if (dualbus_pins_pending_) {
    shuttle_.finish_dualbus_dma_batch(0);
    dualbus_pins_pending_ = false;
  }
  const uint64_t tp_part0 = (profile_enabled_ || profile_layers_) ? pal::monotonic_ns() : 0;
  const double layer_d2h_ms = (profile_enabled_ || profile_layers_)
                                  ? (static_cast<double>(tp_part0 - tp_d2h0) / 1e6)
                                  : 0.0;
  if (profile_enabled_) step_prof_.d2h_wait_ms += layer_d2h_ms;
  if (profile_layers_ && layer_d2h_ms > 0.35) {
    std::fprintf(stderr, "  [L%02u] d2h_wait=%.3f ms (T=%d, swa=%d)\n",
                 layer_idx, layer_d2h_ms, T, lg.is_swa ? 1 : 0);
  }

  auto enqueue_shared_experts = [&]() -> LoomStatus {
    return run_mlp_gpu(compute_stream_, s.d_normed.ptr, T,
                       lg.shared_gate, lg.shared_up, lg.shared_down,
                       lg.shared_gate_lin, lg.shared_up_lin, lg.shared_down_lin,
                       0.0f, s.d_shared_out.ptr);
  };

  const uint8_t* pkt_base =
      use_mapped_wait ? static_cast<const uint8_t*>(s.d_dec_router_pkt_mapped.host_ptr)
                      : s.h_dec_router_pkt.as<const uint8_t>();
  const auto* h_ids = use_dec_pkt ? reinterpret_cast<const int32_t*>(pkt_base) : s.h_topk_ids.as<int32_t>();
  const auto* h_wts =
      use_dec_pkt ? reinterpret_cast<const float*>(pkt_base + s.dec_pkt_wts_off) : s.h_topk_weights.as<float>();
  const auto* h_xlat =
      use_dec_pkt ? reinterpret_cast<const uint16_t*>(pkt_base + s.dec_pkt_xlat_off) : s.h_x_lat.as<uint16_t>();
  LoomStatus st = LOOM_OK;

  /* 5. Partition routed assignments into GPU Hits (Path A) and Misses (Path B / Path C) with 0 per-layer allocs! */
  auto& gpu_hits = moe_gpu_hits_scratch_;
  auto& misses = moe_misses_scratch_;
  gpu_hits.clear();
  misses.clear();
  bool layer_hit_lookahead_transient = false;

  auto classify_and_push = [&](GroupedExpert&& ge, float touch_w) {
    blocks::GpuExpertView view{};
    bool hit = false;
    for (size_t i = 0; i < ge.assigns.size(); ++i) {
      hit = expert_cache_.lookup_and_touch(layer_idx, static_cast<uint32_t>(ge.eid), &view,
                                           /*record_stats=*/true, touch_w);
    }
    bool la_tr = false;
    if (!hit) {
      for (const auto& kv : lookahead_transient_views_) {
        if (kv.first == ge.eid) {
          view = kv.second;
          layer_hit_lookahead_transient = true;
          hit = true;
          la_tr = true;
          expert_cache_.record_lookahead_hit();
          break;
        }
      }
    }
    ge.is_hit = hit;
    ge.is_la_transient = la_tr;
    ge.gpu_view = view;
    if (hit) gpu_hits.push_back(std::move(ge));
    else misses.push_back(std::move(ge));
  };

  if (T == 1) {
    gpu_hits.reserve(static_cast<size_t>(K_TOK));
    misses.reserve(static_cast<size_t>(K_TOK));
    for (int32_t k = 0; k < K_TOK; ++k) {
      GroupedExpert ge{};
      ge.eid = h_ids[k];
      ge.assigns.push_back({0, h_wts[k]});
      classify_and_push(std::move(ge), 1.0f);
    }
  } else {
    const int32_t E = cfg_.n_routed_experts;
    moe_eid_to_slot_.assign(static_cast<size_t>(E), -1);
    auto& buckets = moe_buckets_scratch_;
    buckets.clear();
    buckets.reserve(std::min<size_t>(static_cast<size_t>(E), topk_cnt));
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t k = 0; k < K_TOK; ++k) {
        const int32_t eid = h_ids[static_cast<size_t>(t) * K_TOK + k];
        int32_t slot = moe_eid_to_slot_[static_cast<size_t>(eid)];
        if (slot < 0) {
          slot = static_cast<int32_t>(buckets.size());
          moe_eid_to_slot_[static_cast<size_t>(eid)] = slot;
          GroupedExpert ge{};
          ge.eid = eid;
          buckets.push_back(std::move(ge));
        }
        buckets[static_cast<size_t>(slot)].assigns.push_back({t, h_wts[static_cast<size_t>(t) * K_TOK + k]});
      }
    }
    gpu_hits.reserve(buckets.size());
    misses.reserve(buckets.size());
    const float touch_w = (is_prefill_step && T > 6)
                              ? ((is_first_prefill_chunk && T <= 256)
                                     ? std::min(1.0f, 16.0f / static_cast<float>(T))
                                     : (2.0f / static_cast<float>(T)))
                              : 1.0f;
    for (auto& ge : buckets) classify_and_push(std::move(ge), touch_w);
  }

  /* M13/M14 ShuttlePaging: Partition Layer `layer_idx + 1` predicted non-L1 experts into
   *   Lane 1 (L2->L1 PCIe Shuttle during Layer L+1 GPU Attention idle-IMC window)
   *   Lane 2 (L3->L2 O_DIRECT NVMe Shuttle overlapped with Layer L CPU MoE + Layer L+1 Attention!). */
  if (next_ids_emitted && !is_prefill_step && use_dec_pkt &&
      layer_idx + 1 < active_num_layers_ && !layers_[layer_idx + 1].is_dense_mlp) {
    const uint32_t next_l = layer_idx + 1;
    const uint32_t k_pref_base = (next_l <= 10u) ? lookahead_k_shallow_ : lookahead_k_deep_;
    uint32_t k_pref = k_pref_base;
    if (!lookahead_k_explicit_) {
      if (!shuttle_.is_experts_l3_tiered() && ema_decode_hit_ >= 0.89) {
        k_pref = 0u; /* Already >=89% L1 hit (~1-2 misses/layer) -> skip H2D completely! */
      } else if (ema_decode_hit_ >= 0.83) {
        k_pref = std::min<uint32_t>(k_pref_base, 2u);
      }
    }
    const uint32_t k_l3 = shuttle_.is_experts_l3_tiered() ? l3_lookahead_k_ : 0u;
    if (k_pref > 0 || k_l3 > 0) {
      const auto* h_next_ids = reinterpret_cast<const int32_t*>(pkt_base + s.dec_pkt_next_ids_off);
      const int32_t E = cfg_.n_routed_experts;
      lookahead_score_buf_.assign(static_cast<size_t>(E), 0.0f);
      lookahead_cand_list_.clear();
      for (int32_t t = 0; t < T; ++t) {
        for (int32_t rk = 0; rk < K_TOK; ++rk) {
          const int32_t e = h_next_ids[static_cast<size_t>(t) * K_TOK + rk];
          if (e < 0 || e >= E) continue;
          if (expert_cache_.is_resident(next_l, static_cast<uint32_t>(e))) continue;
          if (lookahead_score_buf_[static_cast<size_t>(e)] == 0.0f) {
            lookahead_cand_list_.push_back(e);
          }
          lookahead_score_buf_[static_cast<size_t>(e)] += 1.0f / static_cast<float>(rk + 1);
        }
      }
      if (!lookahead_cand_list_.empty()) {
        auto cmp_la = [&](int32_t a, int32_t b) {
          const float sa = lookahead_score_buf_[static_cast<size_t>(a)];
          const float sb = lookahead_score_buf_[static_cast<size_t>(b)];
          if (sa != sb) return sa > sb;
          return a < b;
        };
        if (k_l3 == 0) {
          const size_t take = std::min<size_t>(lookahead_cand_list_.size(), k_pref);
          if (take < lookahead_cand_list_.size()) {
            std::partial_sort(lookahead_cand_list_.begin(), lookahead_cand_list_.begin() + take,
                              lookahead_cand_list_.end(), cmp_la);
          } else {
            std::sort(lookahead_cand_list_.begin(), lookahead_cand_list_.end(), cmp_la);
          }
          pending_lookahead_layer_ = next_l;
          pending_lookahead_eids_.assign(lookahead_cand_list_.begin(), lookahead_cand_list_.begin() + take);
        } else {
          const size_t top_n = std::min<size_t>(lookahead_cand_list_.size(),
                                                static_cast<size_t>(k_pref + k_l3 + 8u));
          if (top_n < lookahead_cand_list_.size()) {
            std::partial_sort(lookahead_cand_list_.begin(), lookahead_cand_list_.begin() + top_n,
                              lookahead_cand_list_.end(), cmp_la);
          } else {
            std::sort(lookahead_cand_list_.begin(), lookahead_cand_list_.end(), cmp_la);
          }
          pending_lookahead_eids_.clear();
          pending_l3_lookahead_eids_.clear();
          /* Precision-gated L3->L2 prefetch: only prefetch high-confidence predictions (>=0.50 when L2 has
           * headroom, >=1.00 when L2 is full!) so speculative NVMe reads NEVER thrash warm L2 frames! */
          const auto& ss = shuttle_.stats();
          const bool l2_full = (ss.experts_l2_used >= ss.experts_l2_capacity && ss.experts_l2_shadow_count < 32u);
          const float l3_min_score = l2_full ? 1.00f : 0.50f;
          for (size_t ci = 0; ci < top_n; ++ci) {
            const int32_t e = lookahead_cand_list_[ci];
            if (shuttle_.is_expert_in_l2(next_l, static_cast<uint32_t>(e))) {
              if (pending_lookahead_eids_.size() < k_pref) {
                pending_lookahead_eids_.push_back(e);
              }
            } else if (lookahead_score_buf_[static_cast<size_t>(e)] >= l3_min_score) {
              if (pending_l3_lookahead_eids_.size() < k_l3) {
                pending_l3_lookahead_eids_.push_back(e);
              }
            }
            if (pending_lookahead_eids_.size() >= k_pref && pending_l3_lookahead_eids_.size() >= k_l3) {
              break;
            }
          }
          if (!pending_lookahead_eids_.empty()) pending_lookahead_layer_ = next_l;
          if (!pending_l3_lookahead_eids_.empty()) pending_l3_lookahead_layer_ = next_l;
        }
      }
    }
  }

  /* Sort gpu_hits & misses by ascending eid so T=1 and T=K+1 accumulate experts in identical FP32 order! */
  auto by_eid = [](const GroupedExpert& a, const GroupedExpert& b) { return a.eid < b.eid; };
  std::sort(gpu_hits.begin(), gpu_hits.end(), by_eid);
  std::sort(misses.begin(), misses.end(), by_eid);

  const size_t total_active_experts = gpu_hits.size() + misses.size();
  if (is_int4_moe_ && T > 8) {
    // Cover every pack before launching CPU workers, including split prefill experts.
    moe_grouped_scratch_.reserve_int4_decode(static_cast<size_t>(cfg_.n_routed_experts), topk_cnt);
  }
  const double avg_toks_per_exp =
      (total_active_experts > 0) ? (static_cast<double>(topk_cnt) / static_cast<double>(total_active_experts)) : 0.0;
  const bool want_path_b = !misses.empty() && ((avg_toks_per_exp > 8.0) || (T >= path_b_min_t_));
  bool use_path_b = false;
  if (want_path_b) {
    const uint64_t l1_b = shuttle_.hw().l1_budget_bytes;
    const uint32_t stage_cap =
        (l1_b > 0 && l1_b <= 10ULL * 1024 * 1024 * 1024)
            ? 8u
            : ((l1_b > 0 && l1_b <= 18ULL * 1024 * 1024 * 1024) ? 16u : 32u);
    if (expert_cache_.staging_half_capacity() < stage_cap) {
      drain_pending_promote();
      const uint32_t cap_before = expert_cache_.capacity_slots();
      const uint64_t stage_need = expert_cache_.prefill_staging_growth_bytes(stage_cap);
      shuttle_.ensure_l1_capacity(stage_need, memory::ObjectClass::kScratch,
                                  expert_cache_, compute_stream_, &vram_used_bytes_);
      /* If elastic shrink relocated/evicted L1 expert chunks, re-resolve gpu_hits pointers cleanly! */
      if (expert_cache_.capacity_slots() != cap_before && !gpu_hits.empty()) {
        std::vector<GroupedExpert> kept_hits;
        kept_hits.reserve(gpu_hits.size());
        for (auto& ge : gpu_hits) {
          blocks::GpuExpertView fresh_view{};
          if (expert_cache_.lookup_and_touch(layer_idx, static_cast<uint32_t>(ge.eid), &fresh_view,
                                             /*record_stats=*/false, 0.0f)) {
            ge.gpu_view = fresh_view;
            kept_hits.push_back(std::move(ge));
          } else {
            ge.is_hit = false;
            misses.push_back(std::move(ge));
          }
        }
        gpu_hits.swap(kept_hits);
        std::sort(misses.begin(), misses.end(), by_eid);
      }
    }
    use_path_b = expert_cache_.ensure_prefill_staging(stage_cap);
  }

  /* Resolve non-L1 experts through Loom Shuttle (L2 hits ready immediately; L3 O_DIRECT launches in background!). */
  moe_miss_eids_.clear();
  moe_l2_hit_idxs_.clear();
  moe_l2_handles_.clear();
  moe_l3_miss_idxs_.clear();
  moe_l3_handles_.clear();
  if (!misses.empty()) {
    moe_miss_eids_.reserve(misses.size());
    for (const auto& ge : misses) moe_miss_eids_.push_back(ge.eid);
    if (!shuttle_.prepare_layer_experts(layer_idx, moe_miss_eids_.data(), moe_miss_eids_.size(),
                                        moe_l2_hit_idxs_, moe_l2_handles_, moe_l3_miss_idxs_)) {
      return LOOM_ERR_IO;
    }
  }
  L2PinGuard l2_pin_guard{misses.empty() ? nullptr : &shuttle_, nullptr};
  /* Constructed AFTER l2_pin_guard so reverse-order destruction ALWAYS drains Zen 5 CPU workers
   * BEFORE L2PinGuard syncs copy_stream_ / unpins L2 frames on any early return or exception unwind! */
  blocks::AsyncRoutedCpuBatchGuard cpu_batch_guard(cpu_pool_);

  /* ShuttlePaging L3->L2 Lane (Spot 1): When Layer `layer_idx` has 0 demand L3 misses,
   * I/O workers are 100% idle -> fire Layer `layer_idx + 1` L3->L2 NVMe prefetch NOW! */
  if (moe_l3_miss_idxs_.empty() && pending_l3_lookahead_layer_ == layer_idx + 1 &&
      !pending_l3_lookahead_eids_.empty()) {
    shuttle_.prefetch_layer_l3_async(pending_l3_lookahead_layer_,
                                     pending_l3_lookahead_eids_.data(),
                                     pending_l3_lookahead_eids_.size());
    pending_l3_lookahead_layer_ = 0;
    pending_l3_lookahead_eids_.clear();
  }

  /* Pack Path A GPU Hit experts into compact ragged metadata (zero per-layer alloc). */
  const bool split_la_transient = (!use_path_b && !lookahead_l1_installed_ && layer_hit_lookahead_transient);
  moe_hit_pack_.reset(gpu_hits.size(), /*seed_zero=*/!gpu_hits.empty());
  moe_la_hit_pack_.reset(0, /*seed_zero=*/!gpu_hits.empty() && split_la_transient);
  for (const auto& ge : gpu_hits) {
    if (split_la_transient && ge.is_la_transient) moe_la_hit_pack_.append(ge.gpu_view, ge.assigns);
    else moe_hit_pack_.append(ge.gpu_view, ge.assigns);
  }
  auto& hit_views = moe_hit_pack_.views;
  auto& hit_offsets = moe_hit_pack_.offsets;
  auto& hit_row_to_tok = moe_hit_pack_.row_to_tok;
  auto& hit_row_weights = moe_hit_pack_.row_weights;
  auto& la_hit_views = moe_la_hit_pack_.views;
  auto& la_hit_offsets = moe_la_hit_pack_.offsets;
  auto& la_hit_row_to_tok = moe_la_hit_pack_.row_to_tok;
  auto& la_hit_row_weights = moe_la_hit_pack_.row_weights;

  if (use_path_b) {
    /* === PATH B: Large-Batch Prefill — Copy-Engine/SM Decoupled Double-Buffered SM120 CUTLASS Grouped GEMM === */
    const uint64_t tp_pb0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (profile_enabled_) {
      step_prof_.part_ms += static_cast<double>(tp_pb0 - tp_part0) / 1e6;
      step_prof_.uniq_hits += static_cast<uint32_t>(gpu_hits.size());
      step_prof_.uniq_misses += static_cast<uint32_t>(misses.size());
      step_prof_.assign_hits += static_cast<uint32_t>(hit_row_to_tok.size() + la_hit_row_to_tok.size());
      for (const auto& ge : misses) step_prof_.assign_misses += static_cast<uint32_t>(ge.assigns.size());
    }
    if (promote_in_flight_) {
      if (loom_cuda_stream_wait_event(compute_stream_, ev_promote_done_) != 0 ||
          !expert_cache_.flush_pending_swizzles(compute_stream_)) {
        return LOOM_ERR_CUDA;
      }
      promote_in_flight_ = false;
    }
    if (!shared_already_launched && (st = enqueue_shared_experts()) != LOOM_OK) return st;
    if (loom_cuda_memset(compute_stream_, s.d_routed_lat_f64.ptr, 0, xlat_cnt * sizeof(double)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (!hit_views.empty()) {
      st = run_gpu_grouped_experts(compute_stream_, 0, d_xlat_ptr, hit_views, hit_offsets,
                                   hit_row_to_tok.data(), hit_row_weights.data(), hit_offsets.back(),
                                   /*use_f64_acc=*/true, /*zero_init_num_tokens=*/0);
      if (st != LOOM_OK) return st;
      if (loom_cuda_event_record(ev_stage_consumed_[0], compute_stream_) != 0) return LOOM_ERR_CUDA;
    }
    if ((st = stream_path_b_misses(layer_idx, d_xlat_ptr, misses, !hit_views.empty(),
                                   /*max_batch_rows=*/0, l2_pin_guard)) != LOOM_OK) {
      return st;
    }
    if (hy4_ops_->add_f64_to_bf16(compute_stream_, static_cast<const double*>(s.d_routed_lat_f64.ptr), nullptr, static_cast<int64_t>(xlat_cnt), s.d_routed_lat_bf16.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (profile_enabled_) {
      step_prof_.gpu_moe_enq_ms += static_cast<double>(pal::monotonic_ns() - tp_pb0) / 1e6;
    }
  } else {
    /* === 3-TIER CONCURRENT INTRA-LAYER EXECUTION (L1 GPU || L2 CPU || L3 O_DIRECT, 0-ULP FP64!) === */
    const bool has_gpu_hits = !hit_views.empty();
    const bool has_cpu_misses = !misses.empty();
    const bool has_l2_hits = !moe_l2_hit_idxs_.empty();
    const bool has_l3_misses = !moe_l3_miss_idxs_.empty();
    const uint64_t tp_gmoe0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (profile_enabled_) {
      step_prof_.part_ms += static_cast<double>(tp_gmoe0 - tp_part0) / 1e6;
      step_prof_.uniq_hits += static_cast<uint32_t>(gpu_hits.size());
      step_prof_.uniq_misses += static_cast<uint32_t>(misses.size());
      step_prof_.assign_hits += static_cast<uint32_t>(hit_row_to_tok.size() + la_hit_row_to_tok.size());
      for (const auto& ge : misses) step_prof_.assign_misses += static_cast<uint32_t>(ge.assigns.size());
    }

    auto launch_cpu_wave = [&](const std::vector<size_t>& miss_idxs,
                               const std::vector<memory::L2ExpertHandle>& handles,
                               double* dst_f64,
                               LoomCpuRoutedReduceDesc& out_desc) -> LoomStatus {
      size_t total_assigns = 0;
      size_t gather_assigns = 0;
      for (size_t idx : miss_idxs) {
        const size_t cnt = misses[idx].assigns.size();
        total_assigns += cnt;
        if (cnt > 1u) gather_assigns += cnt;
      }
      if (gather_assigns > 0u) moe_gathered_x_.resize(gather_assigns * L_DIM);
      moe_expert_outs_.resize(total_assigns * L_DIM);
      moe_assign_tok_ids_.resize(total_assigns);
      moe_assign_weights_.resize(total_assigns);
      if (is_int4_moe_) {
        moe_cpu_int4_tasks_.clear();
        moe_cpu_int4_tasks_.reserve(miss_idxs.size());
      } else {
        moe_cpu_tasks_.clear();
        moe_cpu_tasks_.reserve(miss_idxs.size());
      }

      size_t cursor = 0;
      size_t gather_cur = 0;
      for (size_t i = 0; i < miss_idxs.size(); ++i) {
        const auto& ge = misses[miss_idxs[i]];
        const auto& mh = handles[i];
        if (!mh.valid()) return LOOM_ERR_IO;
        const uint8_t* e_slab = mh.slab_base;
        const auto& slot = mh.slot_desc;
        const int32_t me = static_cast<int32_t>(ge.assigns.size());
        const uint16_t* task_x_bf16 = nullptr;
        if (me == 1) {
          /* Zero-copy single-token pointer: eliminates 3 KB memcpy/expert in Path C decode! */
          const auto& a = ge.assigns[0];
          task_x_bf16 = h_xlat + static_cast<size_t>(a.tok) * L_DIM;
          moe_assign_tok_ids_[cursor] = a.tok;
          moe_assign_weights_[cursor] = a.weight;
        } else {
          const size_t g_start = gather_cur;
          for (int32_t j = 0; j < me; ++j) {
            const auto& a = ge.assigns[static_cast<size_t>(j)];
            std::memcpy(moe_gathered_x_.data() + (gather_cur + j) * L_DIM,
                        h_xlat + static_cast<size_t>(a.tok) * L_DIM,
                        static_cast<size_t>(L_DIM) * sizeof(uint16_t));
            moe_assign_tok_ids_[cursor + j] = a.tok;
            moe_assign_weights_[cursor + j] = a.weight;
          }
          task_x_bf16 = moe_gathered_x_.data() + g_start * L_DIM;
          gather_cur += static_cast<size_t>(me);
        }
        if (is_int4_moe_) {
          LoomCpuInt4RoutedExpertTask rt{};
          rt.gate_w = reinterpret_cast<const uint32_t*>(e_slab + slot.gate_proj.weight_offset);
          rt.gate_s = reinterpret_cast<const uint16_t*>(e_slab + slot.gate_proj.scale_offset);
          rt.up_w = reinterpret_cast<const uint32_t*>(e_slab + slot.up_proj.weight_offset);
          rt.up_s = reinterpret_cast<const uint16_t*>(e_slab + slot.up_proj.scale_offset);
          rt.down_w = reinterpret_cast<const uint32_t*>(e_slab + slot.down_proj.weight_offset);
          rt.down_s = reinterpret_cast<const uint16_t*>(e_slab + slot.down_proj.scale_offset);
          rt.x_bf16 = task_x_bf16;
          rt.routing_weights = nullptr;
          rt.out_fp32 = moe_expert_outs_.data() + cursor * L_DIM;
          rt.m_tokens = me;
          rt.hidden_dim = L_DIM;
          rt.inter_dim = I_DIM;
          rt.swiglu_limit = cfg_.swiglu_limit;
          rt.accumulate_out = false;
          rt.emulate_w4a8 = cpu_emulate_w4a4_;
          moe_cpu_int4_tasks_.push_back(rt);
        } else {
          LoomCpuRoutedExpertTask rt{};
          rt.gate_w = e_slab + slot.gate_proj.weight_offset;
          rt.gate_s = e_slab + slot.gate_proj.scale_offset;
          rt.gate_scale_2 = slot.gate_proj.weight_scale_2;
          rt.gate_input_scale = slot.gate_proj.input_scale;
          rt.up_w = e_slab + slot.up_proj.weight_offset;
          rt.up_s = e_slab + slot.up_proj.scale_offset;
          rt.up_scale_2 = slot.up_proj.weight_scale_2;
          rt.up_input_scale = slot.up_proj.input_scale;
          rt.down_w = e_slab + slot.down_proj.weight_offset;
          rt.down_s = e_slab + slot.down_proj.scale_offset;
          rt.down_scale_2 = slot.down_proj.weight_scale_2;
          rt.down_input_scale = slot.down_proj.input_scale;
          rt.x_bf16 = task_x_bf16;
          rt.routing_weights = nullptr;
          rt.out_fp32 = moe_expert_outs_.data() + cursor * L_DIM;
          rt.m_tokens = me;
          rt.hidden_dim = L_DIM;
          rt.inter_dim = I_DIM;
          rt.swiglu_limit = cfg_.swiglu_limit;
          rt.accumulate_out = false;
          rt.emulate_w4a4 = cpu_emulate_w4a4_;
          moe_cpu_tasks_.push_back(rt);
        }
        cursor += static_cast<size_t>(me);
      }

      out_desc.expert_outs_fp32 = moe_expert_outs_.data();
      out_desc.assign_tok_ids = moe_assign_tok_ids_.data();
      out_desc.assign_weights = moe_assign_weights_.data();
      out_desc.total_assigns = static_cast<uint32_t>(total_assigns);
      out_desc.num_tokens = T;
      out_desc.hidden_dim = L_DIM;
      out_desc.out_tokens_f64 = dst_f64;

      const int begin_rc = is_int4_moe_
                               ? cpu_batch_guard.begin_int4(moe_cpu_int4_tasks_.data(),
                                                            static_cast<uint32_t>(moe_cpu_int4_tasks_.size()),
                                                            &out_desc)
                               : cpu_batch_guard.begin(moe_cpu_tasks_.data(),
                                                       static_cast<uint32_t>(moe_cpu_tasks_.size()),
                                                       &out_desc);
      if (begin_rc != 0) {
        return LOOM_ERR_INVALID_ARG;
      }
      return LOOM_OK;
    };

    bool cpu_wave1_started = false;
    const int cbuf = static_cast<int>(layer_idx & 1u);
    const size_t cpu_f64_bytes = xlat_cnt * sizeof(double);
    bool use_cpu_mapped = false;
    double* h_out_f64 = s.h_routed_lat_f32.as<double>();
    const void* cpu_lat_dev_ptr = s.d_cpu_lat_f64.ptr;
    LoomCpuRoutedReduceDesc reduce_desc{};

    if (has_cpu_misses && !cpu_pool_) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Missing CPU pool for LatentMoE Path C misses!\n");
      return LOOM_ERR_INVALID_ARG;
    }

    /* === DUAL-BUS SPLIT-L2 (PCIe 5.0 || Zen 5 CPU DDR5) + ZERO-COPY DIRECT-TO-L1 NVFP4 PROMOTION ===
     * Routes multi-token (m_e >= 2) and hottest L2-missed experts over PCIe 5.0 to SM120 NVFP4 TC
     * concurrently with Zen 5 CPU AVX-512 on the remaining L2 misses (100% 0-ULP FP64 invariant!). */
    moe_gpu_l2_idxs_.clear();
    moe_cpu_l2_idxs_.clear();
    moe_gpu_l2_handles_.clear();
    moe_cpu_l2_handles_.clear();
    // Path B and older v2 tables retain independent quantization. Only
    // batch waves when the backend also preserves their FP64 boundaries.
    const bool layer_w4a8 = can_use_int4_layer_w4a8() && T > 0 && T <= 8;
    const int32_t layer_tokens = layer_w4a8 ? T : 0;
    const bool wide_wave =
        layer_w4a8 && expert_cache_.slot_bytes() > 0 &&
        d_l2_dualbus_buf_.bytes >= 2u * static_cast<size_t>(kHy4Int4Wave) * expert_cache_.slot_bytes();
    const size_t k_wave = wide_wave ? kHy4Int4Wave : kHy4DualBusWave;
    const bool allow_dualbus =
        has_l2_hits && moe_l2_hit_idxs_.size() >= 2u && dualbus_pct_ > 0 &&
        d_l2_dualbus_buf_.ptr != nullptr && expert_cache_.slot_bytes() > 0 &&
        d_l2_dualbus_buf_.bytes >= 2u * static_cast<size_t>(kHy4DualBusWave) * expert_cache_.slot_bytes();
    if (allow_dualbus) {
      const size_t n_l2 = moe_l2_hit_idxs_.size();
      auto& order = moe_dualbus_order_;
      order.resize(n_l2);
      for (size_t i = 0; i < n_l2; ++i) order[i] = i;
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto& ga = misses[moe_l2_hit_idxs_[a]];
        const auto& gb = misses[moe_l2_hit_idxs_[b]];
        if (ga.assigns.size() != gb.assigns.size()) return ga.assigns.size() > gb.assigns.size();
        const float sa = expert_cache_.expert_score(layer_idx, static_cast<uint32_t>(ga.eid));
        const float sb = expert_cache_.expert_score(layer_idx, static_cast<uint32_t>(gb.eid));
        if (sa != sb) return sa > sb;
        return ga.eid < gb.eid;
      });
      /* Exact Minimax Dual-Bus Split (eliminates floor-truncation bias that dumped 63-75% onto CPU!). */
      const double frac = static_cast<double>(dualbus_pct_) / 100.0;
      double cpu_w_stack[64];
      std::vector<double> cpu_w_heap;
      double* cpu_w = cpu_w_stack;
      if (n_l2 > 64u) {
        cpu_w_heap.resize(n_l2);
        cpu_w = cpu_w_heap.data();
      }
      for (size_t i = 0; i < n_l2; ++i) {
        const double me = static_cast<double>(misses[moe_l2_hit_idxs_[order[i]]].assigns.size());
        cpu_w[i] = 1.0 + 0.15 * (me - 1.0);
      }
      size_t n_gpu_take = memory::shuttle_minimax_dualbus_split(cpu_w, n_l2, frac);
      if (n_gpu_take == 0 && n_l2 >= 2u) n_gpu_take = 1u;
      moe_gpu_l2_idxs_.reserve(n_gpu_take);
      moe_gpu_l2_handles_.reserve(n_gpu_take);
      moe_cpu_l2_idxs_.reserve(n_l2 - n_gpu_take);
      moe_cpu_l2_handles_.reserve(n_l2 - n_gpu_take);
      for (size_t i = 0; i < n_l2; ++i) {
        const size_t oi = order[i];
        if (i < n_gpu_take) {
          moe_gpu_l2_idxs_.push_back(moe_l2_hit_idxs_[oi]);
          moe_gpu_l2_handles_.push_back(moe_l2_handles_[oi]);
        } else {
          moe_cpu_l2_idxs_.push_back(moe_l2_hit_idxs_[oi]);
          moe_cpu_l2_handles_.push_back(moe_l2_handles_[oi]);
        }
      }
    } else if (has_l2_hits) {
      moe_cpu_l2_idxs_ = moe_l2_hit_idxs_;
      moe_cpu_l2_handles_ = moe_l2_handles_;
    }

    const bool has_cpu_l2 = !moe_cpu_l2_idxs_.empty();
    const bool has_gpu_l2 = !moe_gpu_l2_idxs_.empty();
    const bool has_cpu_work = has_cpu_l2 || has_l3_misses;

    if (has_cpu_work) {
      /* ev_d2h_done_ on compute_stream_ (line 244) already FIFO-completed all prior GPU reads of d_cpu_lat_f64_mapped! */
      if (s.d_cpu_lat_f64_mapped[cbuf].alloc_host_mapped(std::max<size_t>(cpu_f64_bytes, 64ULL), nullptr)) {
        h_out_f64 = static_cast<double*>(s.d_cpu_lat_f64_mapped[cbuf].host_ptr);
        cpu_lat_dev_ptr = s.d_cpu_lat_f64_mapped[cbuf].ptr;
        use_cpu_mapped = true;
      }
    }

    /* Pre-reserve Dual-Bus wave row buffers and pre-ensure GPU/pinned row-map scratch BEFORE
     * launching async CPU work. All run_gpu_grouped_experts descriptor & grouped pointer/scale
     * host vectors are pre-reserved to E at init (`reserve_moe_host_scratch()`), so no wave,
     * descriptor, grouped-pointer, or row-map scratch vectors grow while Zen 5 CPU workers run. */
    const size_t n_gpu_l2 = moe_gpu_l2_idxs_.size();
    if (profile_enabled_) {
      step_prof_.cpu_l2 += static_cast<uint32_t>(moe_cpu_l2_idxs_.size());
      step_prof_.gpu_l2 += static_cast<uint32_t>(n_gpu_l2);
      step_prof_.l3 += static_cast<uint32_t>(moe_l3_miss_idxs_.size());
    }
    const size_t n_waves = (n_gpu_l2 + k_wave - 1u) / k_wave;
    moe_gpu_l2_views_.resize(n_gpu_l2);
    moe_wave_pack_.row_to_tok.reserve(topk_cnt);
    moe_wave_pack_.row_weights.reserve(topk_cnt);
    if (has_gpu_hits || !la_hit_views.empty() || has_gpu_l2) {
      int32_t pre_rows = is_int4_moe_ ? T : 0;
      size_t pre_sf = 0u;
      auto acc_pack = [&](const std::vector<int32_t>& offs) {
        if (offs.size() < 2u) return;
        pre_rows = std::max(pre_rows, offs.back());
        if (!is_int4_moe_) {
          size_t sf = 0u;
          for (size_t g = 0; g + 1u < offs.size(); ++g) {
            const int32_t me = offs[g + 1u] - offs[g];
            sf += std::max(loom_cuda_nvfp4_sf_bytes(me, L_DIM), loom_cuda_nvfp4_sf_bytes(me, I_DIM));
          }
          pre_sf = std::max(pre_sf, sf);
        }
      };
      acc_pack(hit_offsets);
      acc_pack(la_hit_offsets);
      for (size_t w = 0; w < n_waves; ++w) {
        const size_t j_beg = w * k_wave;
        const size_t j_end = std::min(n_gpu_l2, j_beg + k_wave);
        int32_t w_rows = 0;
        size_t w_sf = 0u;
        for (size_t j = j_beg; j < j_end; ++j) {
          const int32_t me = static_cast<int32_t>(misses[moe_gpu_l2_idxs_[j]].assigns.size());
          w_rows += me;
          if (!is_int4_moe_) {
            w_sf += std::max(loom_cuda_nvfp4_sf_bytes(me, L_DIM), loom_cuda_nvfp4_sf_bytes(me, I_DIM));
          }
        }
        pre_rows = std::max(pre_rows, w_rows);
        pre_sf = std::max(pre_sf, w_sf);
      }
      if (pre_rows > 0) {
        if ((st = ensure_moe_gpu_scratch(pre_rows, pre_sf)) != LOOM_OK) return st;
      }
    }
    if (has_gpu_l2 && shuttle_.is_experts_l3_tiered()) {
      l2_pin_guard.sync_stream = copy_stream_;
    }

    /* Wave 1: Wake Zen 5 cores on CPU-partitioned L2 experts IMMEDIATELY while GPU + PCIe 5.0 run in parallel! */
    if (has_cpu_l2) {
      const uint64_t tp_cbegin = profile_enabled_ ? pal::monotonic_ns() : 0;
      if ((st = launch_cpu_wave(moe_cpu_l2_idxs_, moe_cpu_l2_handles_, h_out_f64, reduce_desc)) != LOOM_OK) {
        return st;
      }
      if (profile_enabled_) step_prof_.cpu_prep_ms += static_cast<double>(pal::monotonic_ns() - tp_cbegin) / 1e6;
      cpu_wave1_started = true;
    }

    /* Double-buffer up to eight W4A8 or four NVFP4 experts per wave. */
    auto stage_gpu_l2_wave = [&](size_t w) -> bool {
      const int half = static_cast<int>(w & 1u);
      if (w >= 2u) {
        if (loom_cuda_stream_wait_event(copy_stream_, ev_l2_compute_done_[half]) != 0) return false;
      }
      const size_t j_beg = w * k_wave;
      const size_t j_end = std::min(n_gpu_l2, j_beg + k_wave);
      moe_dualbus_swizzles_[half].clear();
      for (size_t j = j_beg; j < j_end; ++j) {
        const auto& ge = misses[moe_gpu_l2_idxs_[j]];
        const auto& mh = moe_gpu_l2_handles_[j];
        if (!mh.valid()) return false;
        blocks::GpuExpertView view{};
        /* Note: lookup_and_touch already credited ge.assigns.size() -> projected_bonus = 0.0f (unbiased LFU!). */
        const bool promoted = expert_cache_.try_promote_dualbus_inplace(
            layer_idx, static_cast<uint32_t>(ge.eid), /*projected_bonus=*/0.0f,
            mh.slab_base, mh.slot_desc, copy_stream_, view,
            /*protect_layer_begin=*/active_num_layers_, &moe_dualbus_swizzles_[half]);
        if (!promoted) {
          const int slot = half * static_cast<int>(k_wave) + static_cast<int>(j - j_beg);
          void* dst = static_cast<uint8_t*>(d_l2_dualbus_buf_.ptr) +
                      static_cast<size_t>(slot) * expert_cache_.slot_bytes();
          if (!expert_cache_.upload_expert_to_dev_ptr(mh.slab_base, mh.slot_desc, dst, slot,
                                                      copy_stream_, view, &moe_dualbus_swizzles_[half])) {
            return false;
          }
        }
        moe_gpu_l2_views_[j] = view;
      }
      return loom_cuda_event_record(ev_l2_copy_done_[half], copy_stream_) == 0;
    };

    /* Pre-stage up to 2 Dual-Bus waves BEFORE Shared + L1 GPU compute so PCIe 5.0 overlaps GPU compute! */
    size_t last_copied_wave = 0;
    bool gpu_l2_copied = false;
    LoomStatus gpu_st = LOOM_OK;
    const uint64_t pre_start = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (has_gpu_l2) {
      const size_t init_waves = std::min<size_t>(n_waves, 2u);
      for (size_t w = 0; w < init_waves; ++w) {
        if (!stage_gpu_l2_wave(w)) {
          gpu_st = LOOM_ERR_CUDA;
          break;
        }
        last_copied_wave = w;
        gpu_l2_copied = true;
      }
      if (gpu_l2_copied) loom_cuda_stream_query(copy_stream_);
    }

    /* Concurrently enqueue Shared NVFP4 Expert (if not already in CUDA Graph!) + promote/LA flush + L1 GPU Hits! */
    const uint64_t tp_g0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (profile_enabled_ && has_gpu_l2) {
      step_prof_.dualbus_prestage_ms += static_cast<double>(tp_g0 - pre_start) / 1e6;
    }
    if (gpu_st == LOOM_OK && !shared_already_launched) gpu_st = enqueue_shared_experts();
    if (gpu_st == LOOM_OK && promote_in_flight_) {
      if (loom_cuda_stream_wait_event(compute_stream_, ev_promote_done_) != 0 ||
          !expert_cache_.flush_pending_swizzles(compute_stream_)) {
        gpu_st = LOOM_ERR_CUDA;
      }
      promote_in_flight_ = false;
    }
    if (gpu_st == LOOM_OK && lookahead_in_flight_ && (!split_la_transient || lookahead_l1_installed_)) {
      /* Warm-up / unsplit path: wait before hit_views ONLY if 1LA installed an L1 slot or wasn't split. */
      if (layer_hit_lookahead_transient || lookahead_l1_installed_) {
        if (loom_cuda_stream_wait_event(compute_stream_, ev_lookahead_done_) != 0 ||
            !expert_cache_.flush_lookahead_swizzles(compute_stream_)) {
          gpu_st = LOOM_ERR_CUDA;
        }
        lookahead_copy_pending_ = false;
      } else {
        expert_cache_.clear_lookahead_swizzles();
      }
      lookahead_in_flight_ = false;
      lookahead_l1_installed_ = false;
    }
    bool gpu_acc_inited = false;
    bool host_buf_busy[2] = {false, false};
    const bool decode_moe_dims_ok =
        is_int4_moe_ ? (((L_DIM & 127) == 0) && ((I_DIM & 127) == 0))
                     : (use_decode_nvfp4_moe_ && ((L_DIM & 15) == 0) && ((I_DIM & 15) == 0));
    if (gpu_st == LOOM_OK && has_gpu_hits) {
      int32_t hit_max_me = 0;
      for (size_t g = 0; g + 1 < hit_offsets.size(); ++g) {
        hit_max_me = std::max(hit_max_me, hit_offsets[g + 1] - hit_offsets[g]);
      }
      gpu_st = run_gpu_grouped_experts(compute_stream_, 0, d_xlat_ptr, hit_views, hit_offsets,
                                       hit_row_to_tok.data(), hit_row_weights.data(), hit_offsets.back(),
                                       /*use_f64_acc=*/true, /*zero_init_num_tokens=*/T, layer_tokens);
      gpu_acc_inited = (gpu_st == LOOM_OK);
      if (gpu_st == LOOM_OK && (!decode_moe_dims_ok || hit_max_me > 8)) {
        if (loom_cuda_event_record(ev_l2_compute_done_[0], compute_stream_) != 0) {
          gpu_st = LOOM_ERR_CUDA;
        } else {
          host_buf_busy[0] = true;
        }
      }
    }
    /* Zero-Stall Split 1LA Transient Execution: wait ev_lookahead_done_ AFTER all ~48 resident L1 hits! */
    if (gpu_st == LOOM_OK && !la_hit_views.empty()) {
      if (lookahead_in_flight_) {
        if (loom_cuda_stream_wait_event(compute_stream_, ev_lookahead_done_) != 0 ||
            !expert_cache_.flush_lookahead_swizzles(compute_stream_)) {
          gpu_st = LOOM_ERR_CUDA;
        }
        lookahead_copy_pending_ = false;
        lookahead_in_flight_ = false;
        lookahead_l1_installed_ = false;
      }
      if (gpu_st == LOOM_OK) {
        int32_t la_max_me = 0;
        for (size_t g = 0; g + 1 < la_hit_offsets.size(); ++g) {
          la_max_me = std::max(la_max_me, la_hit_offsets[g + 1] - la_hit_offsets[g]);
        }
        gpu_st = run_gpu_grouped_experts(compute_stream_, 1, d_xlat_ptr, la_hit_views, la_hit_offsets,
                                         la_hit_row_to_tok.data(), la_hit_row_weights.data(),
                                         la_hit_offsets.back(), /*use_f64_acc=*/true,
                                         /*zero_init_num_tokens=*/gpu_acc_inited ? 0 : T, layer_tokens);
        if (gpu_st == LOOM_OK) {
          gpu_acc_inited = true;
          if (!decode_moe_dims_ok || la_max_me > 8) {
            if (loom_cuda_event_record(ev_l2_compute_done_[1], compute_stream_) != 0) {
              gpu_st = LOOM_ERR_CUDA;
            } else {
              host_buf_busy[1] = true;
            }
          }
        }
      }
    } else if (lookahead_in_flight_) {
      expert_cache_.clear_lookahead_swizzles();
      lookahead_in_flight_ = false;
      lookahead_l1_installed_ = false;
    }
    if (layer_hit_lookahead_transient) {
      const int half = static_cast<int>(layer_idx & 1u);
      if (ev_lookahead_consumed_[half]) {
        loom_cuda_event_record(ev_lookahead_consumed_[half], compute_stream_);
        lookahead_transient_in_flight_[half] = true;
      }
    }
    lookahead_used_transient_ = false;
    lookahead_transient_views_.clear();

    auto flush_compute = [&]() {
      const uint64_t start = profile_enabled_ ? pal::monotonic_ns() : 0;
      loom_cuda_stream_query(compute_stream_);
      if (profile_enabled_) step_prof_.query_ms += static_cast<double>(pal::monotonic_ns() - start) / 1e6;
    };
    /* Non-blocking WSL2 WDDM command-buffer flush ONLY when CPU MoE will actually run and no Dual-Bus waves follow
     * (otherwise Dual-Bus tail or next-layer event_sync flushes in ONE WDDM packet -> saves ~40-80 WDDM thunks/step!). */
    if (gpu_st == LOOM_OK && !has_gpu_l2 && (cpu_wave1_started || has_l3_misses)) {
      flush_compute();
    }

    /* Consume each half only after its copy event. Only NVFP4 needs a swizzle. */
    if (gpu_st == LOOM_OK && has_gpu_l2) {
      for (size_t w = 0; w < n_waves; ++w) {
        const int half = static_cast<int>(w & 1u);
        if (loom_cuda_stream_wait_event(compute_stream_, ev_l2_copy_done_[half]) != 0 ||
            !expert_cache_.flush_swizzle_list(compute_stream_, moe_dualbus_swizzles_[half])) {
          gpu_st = LOOM_ERR_CUDA;
          break;
        }
        const size_t j_beg = w * k_wave;
        const size_t j_end = std::min(n_gpu_l2, j_beg + k_wave);
        moe_wave_pack_.reset(j_end - j_beg);
        int32_t cur_row = 0;
        int32_t wave_max_me = 0;
        for (size_t j = j_beg; j < j_end; ++j) {
          const auto& ge = misses[moe_gpu_l2_idxs_[j]];
          cur_row = moe_wave_pack_.append(moe_gpu_l2_views_[j], ge.assigns);
          wave_max_me = std::max(wave_max_me, static_cast<int32_t>(ge.assigns.size()));
        }
        const bool wave_uses_host_buf = !decode_moe_dims_ok || (wave_max_me > 8);
        if (wave_uses_host_buf && host_buf_busy[half]) {
          if (loom_cuda_event_sync(ev_l2_compute_done_[half]) != 0) {
            gpu_st = LOOM_ERR_CUDA;
            break;
          }
          host_buf_busy[half] = false;
        }
        gpu_st = run_gpu_grouped_experts(compute_stream_, half, d_xlat_ptr,
                                         moe_wave_pack_.views, moe_wave_pack_.offsets,
                                         moe_wave_pack_.row_to_tok.data(), moe_wave_pack_.row_weights.data(),
                                         cur_row, /*use_f64_acc=*/true,
                                         /*zero_init_num_tokens=*/gpu_acc_inited ? 0 : T, layer_tokens,
                                         j_end - j_beg > kHy4DualBusWave
                                             ? moe_wave_pack_.offsets[kHy4DualBusWave] : 0);
        // The last two halves are protected across layers by the next router wait.
        const bool need_reuse_event = !is_int4_moe_ || wave_uses_host_buf || w + 2u < n_waves;
        if (gpu_st != LOOM_OK ||
            (need_reuse_event && loom_cuda_event_record(ev_l2_compute_done_[half], compute_stream_) != 0)) {
          if (gpu_st == LOOM_OK) gpu_st = LOOM_ERR_CUDA;
          break;
        }
        if (wave_uses_host_buf) host_buf_busy[half] = true;
        gpu_acc_inited = true;
        const size_t next_w = w + 2u;
        if (next_w < n_waves) {
          if (!stage_gpu_l2_wave(next_w)) {
            gpu_st = LOOM_ERR_CUDA;
            break;
          }
          last_copied_wave = next_w;
          loom_cuda_stream_query(copy_stream_);
        }
      }
      if (gpu_st == LOOM_OK && (cpu_wave1_started || has_l3_misses)) {
        flush_compute();
      }
    }

    /* Early 1LA Launch: all Layer l Dual-Bus DMAs are now queued on copy_stream_ -> fire Layer l+1 1LA
     * RIGHT NOW so PCIe 5.0 overlaps Layer l's CPU MoE tail + Layer l+1 Attention with ZERO bubble! */
    if (gpu_st == LOOM_OK && step_lookahead_active_ &&
        pending_lookahead_layer_ == layer_idx + 1 && !pending_lookahead_eids_.empty()) {
      const uint64_t start = profile_enabled_ ? pal::monotonic_ns() : 0;
      launch_pending_lookahead_for_layer(layer_idx + 1);
      if (profile_enabled_) step_prof_.lookahead_ms += static_cast<double>(pal::monotonic_ns() - start) / 1e6;
    }

    /* M13 1-Layer-Ahead DSA Top-K KV Indexer Lookahead (runs on IDLE GPU during SWA Layer `l` cpu_moe!). */
    bool kv_idx_launched = false;
    uint32_t kv_idx_next_layer = 0;
    if (gpu_st == LOOM_OK && kv_prefetch_enabled_ && !is_prefill_step && use_lowbit_kv_ &&
        T <= 8 && layer_idx + 1 < active_num_layers_ && !layers_[layer_idx + 1].is_swa &&
        layers_[layer_idx + 1].indexer.present &&
        shuttle_.layer_tier(layer_idx + 1) == memory::Tier::kL1Vram &&
        cur_seq_for_kv_prefetch_ && (layer_idx + 1) < cur_seq_for_kv_prefetch_->hisparse.size()) {
      const uint32_t nl_idx = layer_idx + 1;
      auto& hp_next = cur_seq_for_kv_prefetch_->hisparse[nl_idx];
      if (hp_next.initialized() && hp_next.should_use_sparse(cur_new_kv_len_for_kv_prefetch_) &&
          hp_next.num_complete_groups() > 0 && s.h_kv_pred_topk.pinned) {
        const Hy4LayerGpu& nlg = layers_[nl_idx];
        if (hy4_ops_->ihc_pre_rmsnorm(compute_stream_, s.d_residual.ptr, static_cast<const float*>(nlg.hc_attn.hc_fn.ptr), static_cast<const float*>(nlg.hc_attn.hc_scale.ptr), static_cast<const float*>(nlg.hc_attn.hc_base.ptr), nlg.input_layernorm.ptr, T, cfg_.hc_mult, D, cfg_.hc_magnitude, cfg_.hc_eps, cfg_.rms_norm_eps, nullptr, s.d_hidden.ptr, static_cast<float*>(s.d_attn_gate.ptr)) == 0 &&
            run_dense_linear(compute_stream_, s.d_hidden.ptr, nlg.q_a_proj, nullptr,
                             T, cfg_.q_lora_rank, D, 1.0f, 0.0f, s.d_q_a.ptr) == LOOM_OK &&
            loom_cuda_rmsnorm_bf16(compute_stream_, s.d_q_a.ptr, nlg.q_a_layernorm.ptr,
                                   T, cfg_.q_lora_rank, cfg_.rms_norm_eps, s.d_q_c.ptr) == 0 &&
            run_indexer_score_topk(compute_stream_, nlg, hp_next, s.d_q_c.ptr, s.d_hidden.ptr,
                                   static_cast<const int32_t*>(s.d_positions.ptr), T,
                                   /*allow_elastic_shrink=*/false,
                                   s.d_rope_positions.ptr
                                       ? static_cast<const int32_t*>(s.d_rope_positions.ptr)
                                       : static_cast<const int32_t*>(s.d_positions.ptr)) == LOOM_OK &&
            loom_cuda_memcpy_d2h(compute_stream_, s.h_kv_pred_topk.as<void>(), s.d_idx_topk_log.ptr,
                                 static_cast<size_t>(T) * static_cast<size_t>(hp_next.topk_width()) * sizeof(int32_t)) == 0 &&
            loom_cuda_event_record(ev_kv_idx_done_, compute_stream_) == 0) {
          kv_idx_launched = true;
          kv_idx_next_layer = nl_idx;
        }
      }
    }

    const uint64_t tp_cwait0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (profile_enabled_) step_prof_.gpu_moe_enq_ms += static_cast<double>(tp_cwait0 - tp_g0) / 1e6;

    if (cpu_wave1_started) {
      if (cpu_batch_guard.wait() != 0) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
    if (profile_enabled_ && cpu_wave1_started) {
      step_prof_.cpu_wave1_wait_ms += static_cast<double>(pal::monotonic_ns() - tp_cwait0) / 1e6;
    }
    /* Keep pinned L2 frames alive until copy_stream_ finishes reading them in 3-tier tight-RAM mode!
     * Only clear l2_pin_guard.sync_stream when gpu_st == LOOM_OK: if a later Dual-Bus wave failed
     * partway after queuing async H2D on copy_stream_ without recording ev_l2_copy_done_, keep
     * sync_stream = copy_stream_ so ~L2PinGuard() syncs the full copy_stream_ before unpinning! */
    if (gpu_l2_copied && shuttle_.is_experts_l3_tiered() && gpu_st == LOOM_OK) {
      if (is_int4_moe_ && !is_prefill_step && router_mapped_signal && T <= 8) {
        // Transfer ownership while the layer pin still protects every frame.
        // Only the single-sequence graph path has a guaranteed router/head
        // fence. Error cleanup drains compute_stream_ before releasing pins.
        shuttle_.pin_frames_for_dualbus_dma(0, moe_gpu_l2_handles_);
        dualbus_pins_pending_ = true;
      } else if (loom_cuda_event_sync(ev_l2_copy_done_[last_copied_wave & 1u]) != 0) {
        return LOOM_ERR_CUDA;
      }
      l2_pin_guard.sync_stream = nullptr;
    }
    if (kv_idx_launched && cur_seq_for_kv_prefetch_) {
      if (loom_cuda_event_sync(ev_kv_idx_done_) == 0) {
        auto& hp_next = cur_seq_for_kv_prefetch_->hisparse[kv_idx_next_layer];
        const uint32_t np = hp_next.prefetch_topk_logical_async(
            copy_stream_, ev_kv_prefetch_done_, s.h_kv_pred_topk.as<int32_t>(), T);
        if (np > 0) {
          kv_prefetch_in_flight_ = true;
          kv_prefetch_target_layer_ = kv_idx_next_layer;
        }
      }
    }

    /* Wave 2 (ONLY active in 3-tier tight-RAM mode): wait for overlapped L3 O_DIRECT experts & fold in FP64! */
    if (has_l3_misses) {
      const uint64_t start = profile_enabled_ ? pal::monotonic_ns() : 0;
      if (!shuttle_.wait_layer_l3_experts(moe_l3_handles_)) return LOOM_ERR_IO;
      if (profile_enabled_) step_prof_.l3_wait_ms += static_cast<double>(pal::monotonic_ns() - start) / 1e6;
      /* ShuttlePaging L3->L2 Lane (Spot 2): Demand I/O finished -> immediately fire Layer `layer_idx + 1`
       * L3->L2 NVMe prefetch to overlap with Wave 2 CPU MoE + Layer `layer_idx + 1` GPU Attention! */
      if (pending_l3_lookahead_layer_ == layer_idx + 1 && !pending_l3_lookahead_eids_.empty()) {
        shuttle_.prefetch_layer_l3_async(pending_l3_lookahead_layer_,
                                         pending_l3_lookahead_eids_.data(),
                                         pending_l3_lookahead_eids_.size());
        pending_l3_lookahead_layer_ = 0;
        pending_l3_lookahead_eids_.clear();
      }
      if (gpu_st == LOOM_OK) {
        double* wave2_dst = h_out_f64;
        if (cpu_wave1_started) {
          moe_wave2_f64_.assign(xlat_cnt, 0.0);
          wave2_dst = moe_wave2_f64_.data();
        }
        LoomCpuRoutedReduceDesc reduce_desc2{};
        if ((st = launch_cpu_wave(moe_l3_miss_idxs_, moe_l3_handles_, wave2_dst, reduce_desc2)) != LOOM_OK ||
            cpu_batch_guard.wait() != 0) {
          return LOOM_ERR_INVALID_ARG;
        }
        if (cpu_wave1_started) {
          for (size_t i = 0; i < xlat_cnt; ++i) {
            h_out_f64[i] += moe_wave2_f64_[i];
          }
        }
      }
    }
    if (gpu_st != LOOM_OK) return gpu_st;

    const uint64_t tp_cred0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    if (profile_enabled_ && (cpu_wave1_started || has_l3_misses)) {
      step_prof_.cpu_moe_ms += static_cast<double>(tp_cred0 - tp_cwait0) / 1e6;
    }

    const bool has_cpu_acc = cpu_wave1_started || has_l3_misses;
    if (has_cpu_acc) {
      if (use_cpu_mapped) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
      } else {
        if (loom_cuda_memcpy_h2d(compute_stream_, s.d_cpu_lat_f64.ptr, h_out_f64, cpu_f64_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      if (profile_enabled_) {
        step_prof_.cpu_red_h2d_ms += static_cast<double>(pal::monotonic_ns() - tp_cred0) / 1e6;
      }
    }

    const uint64_t tp_post0 = profile_enabled_ ? pal::monotonic_ns() : 0;
    /* Merge Path A (L1 GPU) + Dual-Bus GPU L2 + Path C CPU L2/L3 in FP64 -> BF16 (0-ULP invariant!). */
    if (gpu_acc_inited || has_cpu_acc) {
      if (hy4_ops_->add_f64_to_bf16(compute_stream_, gpu_acc_inited ? static_cast<const double*>(s.d_routed_lat_f64.ptr) : nullptr, has_cpu_acc ? static_cast<const double*>(cpu_lat_dev_ptr) : nullptr, static_cast<int64_t>(xlat_cnt), s.d_routed_lat_bf16.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (loom_cuda_memset(compute_stream_, s.d_routed_lat_bf16.ptr, 0, xlat_cnt * 2) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (profile_enabled_) {
      step_prof_.post_enq_ms += static_cast<double>(pal::monotonic_ns() - tp_post0) / 1e6;
    }
  }

  /* 6. Latent up projection [1536 -> 3072] accumulated directly into d_shared_out (beta=1.0). */
  if (run_dense_linear(compute_stream_, s.d_routed_lat_bf16.ptr, lg.routed_up_proj, nullptr,
                       T, D, L_DIM, 1.0f, 1.0f, s.d_shared_out.ptr) != LOOM_OK) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

blocks::GpuExpertCache::ExpertResolverFn Hy4FlashModel::make_vm_promote_resolver() {
  return [this](uint32_t lid, uint32_t eid, const uint8_t*& out_base, blocks::PackedExpertSlot& out_slot) -> bool {
    return shuttle_.pin_expert_for_l1_promote(lid, eid, out_base, out_slot);
  };
}

blocks::GpuExpertCache::ExpertResolverFn Hy4FlashModel::make_vm_lookahead_resolver() {
  return [this](uint32_t lid, uint32_t eid, const uint8_t*& out_base, blocks::PackedExpertSlot& out_slot) -> bool {
    return shuttle_.pin_expert_for_lookahead(lid, eid, out_base, out_slot);
  };
}

void Hy4FlashModel::launch_pending_lookahead_for_layer(uint32_t l) {
  const int half = static_cast<int>(l & 1u);
  if (lookahead_transient_in_flight_[half] && ev_lookahead_consumed_[half]) {
    loom_cuda_stream_wait_event(copy_stream_, ev_lookahead_consumed_[half]);
    lookahead_transient_in_flight_[half] = false;
  }
  lookahead_used_transient_ = false;
  lookahead_l1_installed_ = false;
  /* M16 Zero-Thrash Policy: speculative lookahead NEVER evicts resident L1 slots (cold_vic_thresh=0.0f);
   * it only populates genuinely empty L1 slots or the 30 MiB transient double-buffer! */
  const uint32_t n_la = expert_cache_.prefetch_layer_lookahead_async(
      l, pending_lookahead_eids_.data(), static_cast<uint32_t>(pending_lookahead_eids_.size()),
      make_vm_lookahead_resolver(), copy_stream_, ev_lookahead_done_, half,
      /*cold_victim_max_score=*/0.0f, lookahead_transient_views_,
      &lookahead_used_transient_, &lookahead_l1_installed_);
  lookahead_in_flight_ = (n_la > 0);
  if (n_la > 0) lookahead_copy_pending_ = true;
  pending_lookahead_layer_ = 0;
  pending_lookahead_eids_.clear();
}

uint32_t Hy4FlashModel::launch_async_promote(bool is_prefill, uint32_t max_steady, uint32_t max_fill) {
  try {
    /* By end-of-step compute_stream_ already synced past prior ev_promote_done_, so release prior L2 pins! */
    if (promote_in_flight_ && ev_promote_done_) {
      loom_cuda_event_sync(ev_promote_done_);
      expert_cache_.flush_pending_swizzles(compute_stream_);
      promote_in_flight_ = false;
    }
    shuttle_.finish_l1_promote_batch();
    const uint32_t n_prom = expert_cache_.end_step_promote_async_with_resolver(
        make_vm_promote_resolver(), copy_stream_, ev_promote_done_, is_prefill,
        max_steady, max_fill, /*defer_swizzle=*/true);
    if (n_prom > 0u) {
      promote_in_flight_ = true;
    } else {
      promote_in_flight_ = false;
      shuttle_.finish_l1_promote_batch();
    }
    return n_prom;
  } catch (...) {
    /* Best-effort post-commit L1 promotion must NEVER unwind an already-committed step AND must
     * NEVER release source L2 frames or drop pending swizzles before copy_stream_ DMAs complete! */
    if (copy_stream_) (void)loom_cuda_stream_sync(copy_stream_);
    if (compute_stream_ && expert_cache_.pending_swizzle_count() > 0u) {
      (void)expert_cache_.flush_pending_swizzles(compute_stream_);
      (void)loom_cuda_stream_sync(compute_stream_);
    }
    expert_cache_.mark_async_promote_drained();
    shuttle_.finish_l1_promote_batch();
    promote_in_flight_ = false;
    return 0u;
  }
}

uint32_t Hy4FlashModel::run_sync_promote(bool is_prefill) {
  try {
    drain_pending_promote();
    const uint32_t n_prom = expert_cache_.end_step_promote_async_with_resolver(
        make_vm_promote_resolver(), copy_stream_, ev_promote_done_, is_prefill,
        0u, 0u, /*defer_swizzle=*/false);
    if (n_prom > 0u && copy_stream_) {
      loom_cuda_stream_sync(copy_stream_);
    }
    expert_cache_.mark_async_promote_drained();
    shuttle_.finish_l1_promote_batch();
    return n_prom;
  } catch (...) {
    if (copy_stream_) (void)loom_cuda_stream_sync(copy_stream_);
    expert_cache_.mark_async_promote_drained();
    shuttle_.finish_l1_promote_batch();
    promote_in_flight_ = false;
    return 0u;
  }
}

void Hy4FlashModel::drain_pending_promote() {
  if ((lookahead_in_flight_ || lookahead_copy_pending_) && ev_lookahead_done_) {
    loom_cuda_stream_wait_event(compute_stream_, ev_lookahead_done_);
    expert_cache_.flush_lookahead_swizzles(compute_stream_);
    lookahead_in_flight_ = false;
    lookahead_l1_installed_ = false;
    lookahead_copy_pending_ = false;
  }
  if (kv_prefetch_in_flight_ && ev_kv_prefetch_done_) {
    loom_cuda_stream_wait_event(compute_stream_, ev_kv_prefetch_done_);
    kv_prefetch_in_flight_ = false;
  }
  if (promote_in_flight_ && ev_promote_done_) {
    loom_cuda_stream_wait_event(compute_stream_, ev_promote_done_);
    expert_cache_.flush_pending_swizzles(compute_stream_);
    loom_cuda_stream_sync(compute_stream_);
    promote_in_flight_ = false;
  } else if (compute_stream_) {
    loom_cuda_stream_sync(compute_stream_);
  }
  shuttle_.finish_l1_promote_batch();
  if (dualbus_pins_pending_) {
    shuttle_.finish_dualbus_dma_batch(0);
    dualbus_pins_pending_ = false;
  }
  shuttle_.finish_lookahead_batch();
  shuttle_.drain_l3_prefetch();
  expert_cache_.mark_async_promote_drained();
}


}  // namespace loom
