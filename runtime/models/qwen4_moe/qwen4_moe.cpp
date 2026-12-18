#include "models/qwen4_moe/qwen4_internal.hpp"
#include "memory/expert_promotion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace loom {

namespace {

inline LoomNvfp4ExpertPtrs make_nvfp4_ep(const uint8_t* base, uint64_t rel_base,
                                         const blocks::PackedExpertSlot& desc) {
  LoomNvfp4ExpertPtrs ep{};
  ep.gate_w = base + (desc.gate_proj.weight_offset - rel_base);
  ep.gate_sf = base + (desc.gate_proj.scale_offset - rel_base);
  ep.gate_scale2 = desc.gate_proj.weight_scale_2;
  ep.gate_input_scale = desc.gate_proj.input_scale;
  ep.up_w = base + (desc.up_proj.weight_offset - rel_base);
  ep.up_sf = base + (desc.up_proj.scale_offset - rel_base);
  ep.up_scale2 = desc.up_proj.weight_scale_2;
  ep.up_input_scale = desc.up_proj.input_scale;
  ep.down_w = base + (desc.down_proj.weight_offset - rel_base);
  ep.down_sf = base + (desc.down_proj.scale_offset - rel_base);
  ep.down_scale2 = desc.down_proj.weight_scale_2;
  ep.down_input_scale = desc.down_proj.input_scale;
  return ep;
}

inline LoomFp8ExpertPtrs make_fp8_ep(const uint8_t* base, uint64_t rel_base,
                                     const blocks::PackedExpertSlot& desc) {
  LoomFp8ExpertPtrs ep{};
  ep.gate_w = base + (desc.gate_proj.weight_offset - rel_base);
  ep.gate_sf = base + (desc.gate_proj.scale_offset - rel_base);
  ep.up_w = base + (desc.up_proj.weight_offset - rel_base);
  ep.up_sf = base + (desc.up_proj.scale_offset - rel_base);
  ep.down_w = base + (desc.down_proj.weight_offset - rel_base);
  ep.down_sf = base + (desc.down_proj.scale_offset - rel_base);
  return ep;
}

inline int32_t build_remapped_topk_h2d(void* stream, const std::vector<size_t>& sub_idx,
                                       const std::vector<int32_t>& remapped_topk, size_t tk_count,
                                       std::vector<int32_t>& topk_vec, void* dev_topk) {
  int32_t u_to_sub[256];
  std::memset(u_to_sub, -1, sizeof(u_to_sub));
  for (size_t i = 0; i < sub_idx.size(); ++i) u_to_sub[sub_idx[i]] = static_cast<int32_t>(i);
  topk_vec.resize(tk_count);
  for (size_t i = 0; i < tk_count; ++i) topk_vec[i] = u_to_sub[remapped_topk[i]];
  return loom_cuda_memcpy_h2d(stream, dev_topk, topk_vec.data(), tk_count * sizeof(int32_t));
}

}  // namespace

LoomStatus Qwen4FlashModel::run_shared_expert_compute(const Qwen4LayerGpu& lg,
                                                      int32_t T,
                                                      const void** out_scalar_ptr) {
  const int32_t I_sh = static_cast<int32_t>(cfg_.shared_expert_intermediate_size);
  LoomStatus st = run_dense_linear_bf16(lg.shared_gu_s, scratch_.sub_in.ptr, T, scratch_.shared_gu_s_out.ptr);
  if (st != LOOM_OK) return st;
  void* sg_ptr = nullptr;
  const void* su_ptr = nullptr;
  const void* ss_ptr = nullptr;
  bool swiglu_done = false;
  if (T == 1) {
    auto* base = static_cast<uint8_t*>(scratch_.shared_gu_s_out.ptr);
    sg_ptr = base;
    su_ptr = base + static_cast<size_t>(I_sh) * 2;
    ss_ptr = base + static_cast<size_t>(2 * I_sh) * 2;
  } else {
    if (loom_dev_shared_swiglu_split_bf16(stream_, scratch_.shared_gu_s_out.ptr, T, I_sh,
                                          scratch_.shared_gate.ptr, scratch_.shared_scalar.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    sg_ptr = scratch_.shared_gate.ptr;
    ss_ptr = scratch_.shared_scalar.ptr;
    swiglu_done = true;
  }

  if (!swiglu_done &&
      loom_cuda_swiglu_bf16(stream_, sg_ptr, su_ptr,
                            static_cast<int64_t>(T) * I_sh, /*limit=*/0.0f, sg_ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  st = run_dense_linear_bf16(lg.shared_down, sg_ptr, T, scratch_.shared_out.ptr);
  if (st != LOOM_OK) return st;
  if (out_scalar_ptr) *out_scalar_ptr = ss_ptr;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_shared_expert(const Qwen4LayerGpu& lg, int32_t T) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const void* ss_ptr = nullptr;
  LoomStatus st = run_shared_expert_compute(lg, T, &ss_ptr);
  if (st != LOOM_OK) return st;
  if (loom_dev_shared_gate_add_bf16(stream_, scratch_.shared_out.ptr, ss_ptr,
                                    T, D, scratch_.sub_out.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_moe_and_inject_parallel(const Qwen4LayerGpu& lg,
                                                        int32_t T,
                                                        const void* inj_ptr,
                                                        int32_t inj_stride,
                                                        void* h_inout,
                                                        const void* next_hc_norm_w,
                                                        bool* out_fused_next_norm,
                                                        bool sub_in_mxfp8_ready) {
  if (out_fused_next_norm) *out_fused_next_norm = false;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);
  const int32_t I_moe = static_cast<int32_t>(cfg_.moe_intermediate_size);
  const int32_t I_sh = static_cast<int32_t>(cfg_.shared_expert_intermediate_size);

  if (aux_stream_ == nullptr) {
    /* Metal 4 single-encoder interleaved MoE (disjoint-buffer hardware overlap in 1 serial encoder!):
     *   - router_gemm -> shared_gu_s (disjoint writes -> hardware overlaps automatically without global cache flush!)
     *   - router_softmax_topk -> shared_swiglu_split (disjoint writes -> overlaps!)
     *   - shared_down -> routed_moe (disjoint writes -> overlaps!)
     *   - fused partial-reduce(T=1)/shared-add + hc_inject + next RMSNorm(+1) (-80/-40 dispatches/step, 0-ULP!). */
    const bool fuse_next_norm = (next_hc_norm_w != nullptr && T <= 32 && D == 2048);
    const float* d_moe_partial = nullptr;
    if (loom_cuda_gemm_bf16_f32out(stream_, scratch_.sub_in.ptr, lg.router_w.ptr,
                                   T, E, D, 1.0f, 0.0f,
                                   static_cast<float*>(scratch_.router_logits.ptr)) != 0 ||
        loom_cuda_gemm_bf16(stream_, scratch_.sub_in.ptr, lg.shared_gu_s.data.ptr, nullptr,
                            T, lg.shared_gu_s.rows, lg.shared_gu_s.cols, 1.0f, 0.0f,
                            scratch_.shared_gu_s_out.ptr) != 0 ||
        loom_dev_moe_router_softmax_topk(stream_, static_cast<const float*>(scratch_.router_logits.ptr),
                                         T, E, K, cfg_.norm_topk_prob,
                                         static_cast<int32_t*>(scratch_.topk_ids.ptr),
                                         static_cast<float*>(scratch_.topk_weights.ptr)) != 0 ||
        loom_dev_shared_swiglu_split_bf16(stream_, scratch_.shared_gu_s_out.ptr, T, I_sh,
                                          scratch_.shared_gate.ptr, scratch_.shared_scalar.ptr) != 0 ||
        loom_cuda_gemm_bf16(stream_, scratch_.shared_gate.ptr, lg.shared_down.data.ptr, nullptr,
                            T, lg.shared_down.rows, lg.shared_down.cols, 1.0f, 0.0f,
                            scratch_.shared_out.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    int32_t rc = -1;
    if (!moe_is_fp8_ && T <= 8 && E <= 256 && K <= 8 &&
        loom_cuda_nvfp4_moe_router_topk_bf16(stream_, scratch_.sub_in.ptr,
                                             /*router_logits_f32=*/nullptr,
                                             lg.experts.data(), E, cfg_.norm_topk_prob ? 1 : 0,
                                             static_cast<int32_t*>(scratch_.topk_ids.ptr),
                                             static_cast<float*>(scratch_.topk_weights.ptr),
                                             T, K, D, I_moe, scratch_.sub_out.ptr,
                                             (fuse_next_norm && T == 1) ? &d_moe_partial : nullptr) == 0) {
      rc = 0;
    } else {
      rc = dispatch_host_moe_topk(lg.fp8_experts.data(), lg.experts.data(), E,
                                  static_cast<const int32_t*>(scratch_.topk_ids.ptr), T, 0);
    }
    if (rc != 0) return LOOM_ERR_CUDA;
    if (fuse_next_norm) {
      const int32_t inj_rc =
          (d_moe_partial != nullptr)
              ? loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
                    stream_, d_moe_partial, static_cast<const int32_t*>(scratch_.topk_ids.ptr), K,
                    scratch_.shared_out.ptr, scratch_.shared_scalar.ptr,
                    inj_ptr, inj_stride, next_hc_norm_w, T, HC, D, cfg_.rms_norm_eps,
                    h_inout, scratch_.h_norm.ptr, nullptr, nullptr)
              : loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
                    stream_, scratch_.sub_out.ptr, scratch_.shared_out.ptr, scratch_.shared_scalar.ptr,
                    inj_ptr, inj_stride, next_hc_norm_w, T, HC, D, cfg_.rms_norm_eps,
                    h_inout, scratch_.h_norm.ptr, nullptr, nullptr);
      if (inj_rc != 0) return LOOM_ERR_CUDA;
      if (out_fused_next_norm) *out_fused_next_norm = true;
      return LOOM_OK;
    }
    if (loom_dev_hc_inject_shared_strided_bf16(stream_, scratch_.sub_out.ptr, scratch_.shared_out.ptr,
                                               scratch_.shared_scalar.ptr, inj_ptr, inj_stride,
                                               T, HC, D, h_inout) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }

  /* Fork-Join Concurrent Shared Expert (aux_stream_) + Router & Routed MoE (stream_) inside CUDA Graph!
   * Hides ~0.65 ms of Shared Expert latency 100% behind Routed W4A4 MoE + eliminates 2 launches/layer (0-ULP exact!). */
  if (loom_cuda_event_record(moe_fork_ev_, stream_) != 0 ||
      loom_cuda_stream_wait_event(aux_stream_, moe_fork_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* Branch B (aux_stream_): Fused Shared Expert (supports both SM120 MXFP8 and pure native BF16!). */
  const bool sh_mxfp8 = (lg.shared_gu_s.quant == Qwen4DenseQuant::kRowFP8 &&
                         lg.shared_down.quant == Qwen4DenseQuant::kRowFP8 &&
                         scratch_.mxfp8_sh_act_fp8.ptr != nullptr && scratch_.mxfp8_sh_act_sc.ptr != nullptr);
  if (sh_mxfp8) {
    const void* sh_in_fp8 = sub_in_mxfp8_ready ? scratch_.mxfp8_act_fp8.ptr : scratch_.mxfp8_sh_act_fp8.ptr;
    const void* sh_in_sc = sub_in_mxfp8_ready ? scratch_.mxfp8_act_sc.ptr : scratch_.mxfp8_sh_act_sc.ptr;
    if ((!sub_in_mxfp8_ready &&
         loom_cuda_quantize_bf16_to_mxfp8(aux_stream_, scratch_.sub_in.ptr, T, D,
                                          scratch_.mxfp8_sh_act_fp8.ptr, scratch_.mxfp8_sh_act_sc.ptr) != 0) ||
        loom_cuda_gemm_mxfp8_decode_bf16(aux_stream_, sh_in_fp8, sh_in_sc,
                                         lg.shared_gu_s.data.ptr, static_cast<const float*>(lg.shared_gu_s.scales.ptr),
                                         nullptr, T, lg.shared_gu_s.rows, lg.shared_gu_s.cols, 1.0f, 0.0f,
                                         scratch_.shared_gu_s_out.ptr) != 0 ||
        loom_dev_shared_swiglu_mxfp8(aux_stream_, scratch_.shared_gu_s_out.ptr, T, I_sh,
                                     scratch_.mxfp8_sh_act_fp8.ptr, scratch_.mxfp8_sh_act_sc.ptr,
                                     scratch_.shared_scalar.ptr) != 0 ||
        loom_cuda_gemm_mxfp8_decode_bf16(aux_stream_, scratch_.mxfp8_sh_act_fp8.ptr, scratch_.mxfp8_sh_act_sc.ptr,
                                         lg.shared_down.data.ptr, static_cast<const float*>(lg.shared_down.scales.ptr),
                                         nullptr, T, lg.shared_down.rows, lg.shared_down.cols, 1.0f, 0.0f,
                                         scratch_.shared_out.ptr) != 0 ||
        loom_cuda_event_record(moe_join_ev_, aux_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    if (loom_cuda_gemm_bf16(aux_stream_, scratch_.sub_in.ptr, lg.shared_gu_s.data.ptr, nullptr,
                            T, lg.shared_gu_s.rows, lg.shared_gu_s.cols, 1.0f, 0.0f,
                            scratch_.shared_gu_s_out.ptr) != 0 ||
        loom_dev_shared_swiglu_split_bf16(aux_stream_, scratch_.shared_gu_s_out.ptr, T, I_sh,
                                          scratch_.shared_gate.ptr, scratch_.shared_scalar.ptr) != 0 ||
        loom_cuda_gemm_bf16(aux_stream_, scratch_.shared_gate.ptr, lg.shared_down.data.ptr, nullptr,
                            T, lg.shared_down.rows, lg.shared_down.cols, 1.0f, 0.0f,
                            scratch_.shared_out.ptr) != 0 ||
        loom_cuda_event_record(moe_join_ev_, aux_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* Branch A (stream_): Router + Routed Top-8 MoE (W4A4 NVFP4 or FP8) -> scratch_.sub_out. */
  if (loom_cuda_gemm_bf16_f32out(stream_, scratch_.sub_in.ptr, lg.router_w.ptr,
                                 T, E, D, 1.0f, 0.0f,
                                 static_cast<float*>(scratch_.router_logits.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }
  const bool emit_next_mxfp8 =
      (sm120_mxfp8_active_ && scratch_.mxfp8_act_fp8.ptr != nullptr && scratch_.mxfp8_act_sc.ptr != nullptr);
  const bool fuse_next_norm = (next_hc_norm_w != nullptr && T <= 32 && D == 2048);
  const float* d_moe_partial = nullptr;
  int32_t rc = -1;
  if (!experts_l1_indirect_ && !moe_is_fp8_ && T <= 8 && E <= 256 && K <= 8 &&
      loom_cuda_nvfp4_moe_router_topk_bf16(stream_, scratch_.sub_in.ptr,
                                           static_cast<const float*>(scratch_.router_logits.ptr),
                                           lg.experts.data(), E, cfg_.norm_topk_prob ? 1 : 0,
                                           static_cast<int32_t*>(scratch_.topk_ids.ptr),
                                           static_cast<float*>(scratch_.topk_weights.ptr),
                                           T, K, D, I_moe, scratch_.sub_out.ptr,
                                           fuse_next_norm ? &d_moe_partial : nullptr) == 0) {
    rc = 0;
  } else {
    if (loom_dev_moe_router_softmax_topk(stream_, static_cast<const float*>(scratch_.router_logits.ptr),
                                         T, E, K, cfg_.norm_topk_prob,
                                         static_cast<int32_t*>(scratch_.topk_ids.ptr),
                                         static_cast<float*>(scratch_.topk_weights.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (experts_l1_indirect_) {
      rc = dispatch_indirect_moe_topk(lg, T);
    } else {
      rc = dispatch_host_moe_topk(lg.fp8_experts.data(), lg.experts.data(), E,
                                  static_cast<const int32_t*>(scratch_.topk_ids.ptr), T, 0);
    }
  }
  if (rc != 0) return LOOM_ERR_CUDA;

  /* Join + Fused Shared Gate Add + Strided HC Inject (+ optional next-layer RMSNorm -> -120 launches/step!). */
  if (loom_cuda_stream_wait_event(stream_, moe_join_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (fuse_next_norm) {
    void* fp8_out = emit_next_mxfp8 ? scratch_.mxfp8_act_fp8.ptr : nullptr;
    void* sc_out = emit_next_mxfp8 ? scratch_.mxfp8_act_sc.ptr : nullptr;
    const int32_t inj_rc =
        (d_moe_partial != nullptr)
            ? loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
                  stream_, d_moe_partial, static_cast<const int32_t*>(scratch_.topk_ids.ptr), K,
                  scratch_.shared_out.ptr, scratch_.shared_scalar.ptr,
                  inj_ptr, inj_stride, next_hc_norm_w, T, HC, D, cfg_.rms_norm_eps,
                  h_inout, scratch_.h_norm.ptr, fp8_out, sc_out)
            : loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
                  stream_, scratch_.sub_out.ptr, scratch_.shared_out.ptr, scratch_.shared_scalar.ptr,
                  inj_ptr, inj_stride, next_hc_norm_w, T, HC, D, cfg_.rms_norm_eps,
                  h_inout, scratch_.h_norm.ptr, fp8_out, sc_out);
    if (inj_rc != 0) {
      return LOOM_ERR_CUDA;
    }
    if (out_fused_next_norm) *out_fused_next_norm = true;
    return LOOM_OK;
  }
  if (loom_dev_hc_inject_shared_strided_bf16(stream_, scratch_.sub_out.ptr, scratch_.shared_out.ptr,
                                             scratch_.shared_scalar.ptr, inj_ptr, inj_stride,
                                             T, HC, D, h_inout) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::dedup_host_topk_experts(size_t tk_count) {
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  l3_unique_eids_.clear();
  l3_unique_weights_.clear();
  l3_remapped_topk_.resize(tk_count);
  int32_t eid_to_local[256];
  std::memset(eid_to_local, -1, sizeof(eid_to_local));
  for (size_t i = 0; i < tk_count; ++i) {
    const int32_t eid = l3_host_topk_ids_[i];
    if (eid < 0 || eid >= E) return LOOM_ERR_CUDA;
    int32_t loc = eid_to_local[eid];
    if (loc < 0) {
      loc = static_cast<int32_t>(l3_unique_eids_.size());
      eid_to_local[eid] = loc;
      l3_unique_eids_.push_back(eid);
      l3_unique_weights_.push_back(1.0f);
    } else if (l3_unique_weights_[static_cast<size_t>(loc)] < 8.0f) {
      l3_unique_weights_[static_cast<size_t>(loc)] += 1.0f;
    }
    l3_remapped_topk_[i] = loc;
  }
  return LOOM_OK;
}

int32_t Qwen4FlashModel::dispatch_host_moe_topk(const LoomFp8ExpertPtrs* fp8_e,
                                                const LoomNvfp4ExpertPtrs* nv_e,
                                                int32_t num_e, const int32_t* topk_dev,
                                                int32_t T, int32_t phase) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);
  const int32_t I_moe = static_cast<int32_t>(cfg_.moe_intermediate_size);
  const auto* wts = static_cast<const float*>(scratch_.topk_weights.ptr);
  if (phase == 0) {
    return moe_is_fp8_
               ? loom_dev_fp8_moe_topk_bf16(stream_, scratch_.sub_in.ptr, fp8_e, num_e, topk_dev, wts,
                                            T, K, D, I_moe, moe_fp8_block_m_, moe_fp8_block_k_,
                                            moe_fp8_scale_f16_x256_ ? 1 : 0, scratch_.sub_out.ptr)
               : loom_dev_nvfp4_moe_topk_bf16(stream_, scratch_.sub_in.ptr, nv_e, num_e, topk_dev, wts,
                                              T, K, D, I_moe, scratch_.sub_out.ptr);
  }
  return moe_is_fp8_
             ? loom_dev_fp8_moe_topk_split_bf16(stream_, scratch_.sub_in.ptr, fp8_e, num_e, topk_dev, wts,
                                                T, K, D, I_moe, moe_fp8_block_m_, moe_fp8_block_k_,
                                                moe_fp8_scale_f16_x256_ ? 1 : 0, phase, scratch_.sub_out.ptr)
             : loom_dev_nvfp4_moe_topk_split_bf16(stream_, scratch_.sub_in.ptr, nv_e, num_e, topk_dev, wts,
                                                  T, K, D, I_moe, phase, scratch_.sub_out.ptr);
}

int32_t Qwen4FlashModel::dispatch_indirect_moe_topk(const Qwen4LayerGpu& lg, int32_t T) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);
  const int32_t I_moe = static_cast<int32_t>(cfg_.moe_intermediate_size);
  uint32_t* hits_layer = d_expert_hits_.ptr
                             ? (static_cast<uint32_t*>(d_expert_hits_.ptr) +
                                static_cast<size_t>(lg.layer_idx) * static_cast<size_t>(E))
                             : nullptr;
  return moe_is_fp8_
             ? loom_dev_fp8_moe_topk_devptrs_bf16(
                   stream_, scratch_.sub_in.ptr, static_cast<const LoomFp8ExpertPtrs*>(lg.d_fp8_experts.ptr), E,
                   static_cast<const int32_t*>(scratch_.topk_ids.ptr),
                   static_cast<const float*>(scratch_.topk_weights.ptr),
                   T, K, D, I_moe, moe_fp8_block_m_, moe_fp8_block_k_,
                   moe_fp8_scale_f16_x256_ ? 1 : 0, hits_layer, scratch_.sub_out.ptr)
             : loom_dev_nvfp4_moe_topk_devptrs_bf16(
                   stream_, scratch_.sub_in.ptr, static_cast<const LoomNvfp4ExpertPtrs*>(lg.d_nvfp4_experts.ptr), E,
                   lg.nvfp4_w4a4_uniform, lg.nvfp4_uniform_gate_in_scale,
                   static_cast<const int32_t*>(scratch_.topk_ids.ptr),
                   static_cast<const float*>(scratch_.topk_weights.ptr),
                   T, K, D, I_moe, hits_layer, scratch_.sub_out.ptr);
}

LoomStatus Qwen4FlashModel::run_moe_layer(const Qwen4LayerGpu& lg, int32_t T) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);

  /* 1. Softmax Top-8 Router -> topk_ids / topk_weights. */
  if (loom_cuda_gemm_bf16_f32out(stream_, scratch_.sub_in.ptr, lg.router_w.ptr,
                                 T, E, D, 1.0f, 0.0f,
                                 static_cast<float*>(scratch_.router_logits.ptr)) != 0 ||
      loom_dev_moe_router_softmax_topk(stream_, static_cast<const float*>(scratch_.router_logits.ptr),
                                       T, E, K, cfg_.norm_topk_prob,
                                       static_cast<int32_t*>(scratch_.topk_ids.ptr),
                                       static_cast<float*>(scratch_.topk_weights.ptr)) != 0) {
    return LOOM_ERR_CUDA;
  }

  if (experts_l1_indirect_) {
    if (dispatch_indirect_moe_topk(lg, T) != 0) return LOOM_ERR_CUDA;
    return run_shared_expert(lg, T);
  }
  if (experts_l1_cached_) return run_moe_layer_l1_cached(lg, T);
  if (!experts_l3_tiered_) {
    if (dispatch_host_moe_topk(lg.fp8_experts.data(), lg.experts.data(), E,
                               static_cast<const int32_t*>(scratch_.topk_ids.ptr), T, 0) != 0) {
      return LOOM_ERR_CUDA;
    }
    return run_shared_expert(lg, T);
  }

  /* Zero-Bubble Pipelined ShuttlePaging 2-Tier UMA + L3 NVMe F_NOCACHE Expert Cache. */
  const size_t tk_count = static_cast<size_t>(T) * static_cast<size_t>(K);
  l3_host_topk_ids_.resize(tk_count);

  const bool do_lookahead =
      (unified_memory_ && l3_router_ev_ && l3_lookahead_k_ > 0u && T <= 8 && lg.layer_idx + 1u < active_num_layers_);
  if (do_lookahead) {
    if (loom_cuda_gemm_bf16_f32out(stream_, scratch_.sub_in.ptr, layers_[lg.layer_idx + 1u].router_w.ptr,
                                   T, E, D, 1.0f, 0.0f,
                                   static_cast<float*>(scratch_.router_logits.ptr)) != 0 ||
        loom_dev_moe_router_softmax_topk(stream_, static_cast<const float*>(scratch_.router_logits.ptr),
                                         T, E, K, cfg_.norm_topk_prob,
                                         static_cast<int32_t*>(scratch_.lookahead_topk_ids.ptr),
                                         static_cast<float*>(scratch_.lookahead_topk_wts.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const void* ss_ptr = nullptr;
  bool overlapped_shared = false;
  if (unified_memory_ && l3_router_ev_) {
    if (loom_cuda_event_record(l3_router_ev_, stream_) != 0) return LOOM_ERR_CUDA;
    LoomStatus sst = run_shared_expert_compute(lg, T, &ss_ptr);
    if (sst != LOOM_OK) return sst;
    (void)loom_cuda_stream_query(stream_);
    if (loom_cuda_event_sync(l3_router_ev_) != 0) return LOOM_ERR_CUDA;
    std::memcpy(l3_host_topk_ids_.data(), scratch_.topk_ids.ptr, tk_count * sizeof(int32_t));
    if (do_lookahead) {
      l3_host_lookahead_ids_.resize(tk_count);
      l3_host_lookahead_wts_.resize(tk_count);
      std::memcpy(l3_host_lookahead_ids_.data(), scratch_.lookahead_topk_ids.ptr, tk_count * sizeof(int32_t));
      std::memcpy(l3_host_lookahead_wts_.data(), scratch_.lookahead_topk_wts.ptr, tk_count * sizeof(float));
    }
    overlapped_shared = true;
  } else {
    if (loom_cuda_memcpy_d2h(stream_, l3_host_topk_ids_.data(), scratch_.topk_ids.ptr,
                             tk_count * sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  if (l3_layer_pinned_) {
    shuttle_.unpin_layer_experts();
    l3_layer_pinned_ = false;
  }
  LoomStatus dst = dedup_host_topk_experts(tk_count);
  if (dst != LOOM_OK) return dst;

  const size_t U = l3_unique_eids_.size();
  if (!shuttle_.prepare_layer_experts(lg.layer_idx, l3_unique_eids_.data(), U,
                                      l3_hit_idx_, l3_hit_handles_, l3_miss_idx_,
                                      l3_unique_weights_.data())) {
    return LOOM_ERR_IO;
  }
  l3_layer_pinned_ = true;

  auto fill_h_nv = [](const memory::L2ExpertHandle& h) { return make_nvfp4_ep(h.slab_base, 0, h.slot_desc); };
  auto fill_h_fp = [](const memory::L2ExpertHandle& h) { return make_fp8_ep(h.slab_base, 0, h.slot_desc); };
  auto dispatch_subset = [&](const std::vector<size_t>& sub_idx,
                             const std::vector<memory::L2ExpertHandle>& handles,
                             std::vector<LoomFp8ExpertPtrs>& fp8_vec,
                             std::vector<LoomNvfp4ExpertPtrs>& nv_vec,
                             std::vector<int32_t>& topk_vec, void* dev_topk, int32_t phase) -> int32_t {
    const size_t N_sub = sub_idx.size();
    if (moe_is_fp8_) { fp8_vec.resize(N_sub); for (size_t i = 0; i < N_sub; ++i) fp8_vec[i] = fill_h_fp(handles[i]); }
    else { nv_vec.resize(N_sub); for (size_t i = 0; i < N_sub; ++i) nv_vec[i] = fill_h_nv(handles[i]); }
    if (build_remapped_topk_h2d(stream_, sub_idx, l3_remapped_topk_, tk_count, topk_vec, dev_topk) != 0) return -2;
    return dispatch_host_moe_topk(fp8_vec.data(), nv_vec.data(), static_cast<int32_t>(N_sub),
                                  static_cast<const int32_t*>(dev_topk), T, phase);
  };

  /* Hit-First Async L3 Overlap (T <= 8, both L2 hits & L3 misses present). */
  bool split_done = false;
  if (T <= 8 && K <= 8 && !l3_hit_idx_.empty() && !l3_miss_idx_.empty()) {
    const int32_t p1_rc = dispatch_subset(l3_hit_idx_, l3_hit_handles_, l3_hit_fp8_experts_,
                                          l3_hit_experts_, l3_hit_topk_, scratch_.topk_ids_remapped.ptr, 1);
    if (p1_rc == -2) {
      shuttle_.wait_layer_l3_experts(l3_miss_handles_);
      shuttle_.unpin_layer_experts();
      l3_layer_pinned_ = false;
      return LOOM_ERR_CUDA;
    }
    if (p1_rc == 0) {
      (void)loom_cuda_stream_query(stream_);
      if (!shuttle_.wait_layer_l3_experts(l3_miss_handles_)) {
        shuttle_.unpin_layer_experts();
        l3_layer_pinned_ = false;
        return LOOM_ERR_IO;
      }
      if (dispatch_subset(l3_miss_idx_, l3_miss_handles_, l3_miss_fp8_experts_,
                          l3_miss_experts_, l3_miss_topk_, scratch_.topk_ids_miss.ptr, 2) != 0) {
        return LOOM_ERR_CUDA;
      }
      split_done = true;
    }
  }

  if (!split_done) {
    if (!l3_miss_idx_.empty()) {
      if (!shuttle_.wait_layer_l3_experts(l3_miss_handles_)) {
        shuttle_.unpin_layer_experts();
        l3_layer_pinned_ = false;
        return LOOM_ERR_IO;
      }
    } else {
      l3_miss_handles_.clear();
    }
    if (moe_is_fp8_) {
      l3_active_fp8_experts_.resize(U);
      for (size_t i = 0; i < l3_hit_idx_.size(); ++i) l3_active_fp8_experts_[l3_hit_idx_[i]] = fill_h_fp(l3_hit_handles_[i]);
      for (size_t i = 0; i < l3_miss_idx_.size(); ++i) l3_active_fp8_experts_[l3_miss_idx_[i]] = fill_h_fp(l3_miss_handles_[i]);
    } else {
      l3_active_experts_.resize(U);
      for (size_t i = 0; i < l3_hit_idx_.size(); ++i) l3_active_experts_[l3_hit_idx_[i]] = fill_h_nv(l3_hit_handles_[i]);
      for (size_t i = 0; i < l3_miss_idx_.size(); ++i) l3_active_experts_[l3_miss_idx_[i]] = fill_h_nv(l3_miss_handles_[i]);
    }
    if (loom_cuda_memcpy_h2d(stream_, scratch_.topk_ids_remapped.ptr, l3_remapped_topk_.data(),
                             tk_count * sizeof(int32_t)) != 0 ||
        dispatch_host_moe_topk(l3_active_fp8_experts_.data(), l3_active_experts_.data(),
                               static_cast<int32_t>(U),
                               static_cast<const int32_t*>(scratch_.topk_ids_remapped.ptr), T, 0) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  if (overlapped_shared) {
    if (loom_dev_shared_gate_add_bf16(stream_, scratch_.shared_out.ptr, ss_ptr,
                                      T, D, scratch_.sub_out.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (do_lookahead) {
      const uint32_t next_l = lg.layer_idx + 1u;
      float w_sum[256] = {};
      for (size_t i = 0; i < tk_count; ++i) {
        const int32_t eid = l3_host_lookahead_ids_[i];
        if (eid >= 0 && eid < E && !shuttle_.is_expert_in_l2(next_l, static_cast<uint32_t>(eid))) {
          w_sum[eid] += l3_host_lookahead_wts_[i];
        }
      }
      struct Cand { float w; int32_t eid; };
      Cand cands[64];
      size_t nc = 0;
      for (int32_t e = 0; e < E && nc < 64u; ++e) {
        if (w_sum[e] > l3_lookahead_min_w_) cands[nc++] = {w_sum[e], e};
      }
      if (nc > 0) {
        const uint32_t eff_k = (T == 1) ? std::min<uint32_t>(l3_lookahead_k_, 2u) : l3_lookahead_k_;
        const size_t take = std::min<size_t>(nc, static_cast<size_t>(eff_k));
        if (take < nc) {
          std::partial_sort(cands, cands + take, cands + nc,
                            [](const Cand& a, const Cand& b) { return a.w > b.w; });
        }
        l3_lookahead_cands_.resize(take);
        for (size_t i = 0; i < take; ++i) l3_lookahead_cands_[i] = cands[i].eid;
        (void)shuttle_.prefetch_layer_l3_async(next_l, l3_lookahead_cands_.data(), take);
      }
    }
    return LOOM_OK;
  }
  return run_shared_expert(lg, T);
}

LoomStatus Qwen4FlashModel::run_moe_layer_l1_cached(const Qwen4LayerGpu& lg, int32_t T) {
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);
  const size_t tk_count = static_cast<size_t>(T) * static_cast<size_t>(K);
  l3_host_topk_ids_.resize(tk_count);

  const void* ss_ptr = nullptr;
  if (loom_cuda_event_record(l3_router_ev_, stream_) != 0) return LOOM_ERR_CUDA;
  LoomStatus sst = run_shared_expert_compute(lg, T, &ss_ptr);
  if (sst != LOOM_OK) return sst;
  if (loom_cuda_stream_wait_event(h2d_stream_, l3_router_ev_) != 0 ||
      loom_cuda_memcpy_d2h(h2d_stream_, l3_host_topk_ids_.data(), scratch_.topk_ids.ptr,
                           tk_count * sizeof(int32_t)) != 0 ||
      loom_cuda_stream_sync(h2d_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }

  if (l3_layer_pinned_) {
    shuttle_.unpin_layer_experts();
    l3_layer_pinned_ = false;
  }
  LoomStatus dst = dedup_host_topk_experts(tk_count);
  if (dst != LOOM_OK) return dst;

  if ((++l1_layer_calls_ & 63u) == 0u) {
    for (uint32_t s = 0; s < l1_used_; ++s) l1_slot_score_[s] *= 0.94f;
  }
  const uint64_t pin_gen = ++l1_pin_gen_;
  const size_t U = l3_unique_eids_.size();
  const int32_t key_base = static_cast<int32_t>(lg.layer_idx) * E;

  l3_hit_idx_.clear();
  l3_miss_idx_.clear();
  std::vector<int32_t> unique_slots(U, -1);
  for (size_t u = 0; u < U; ++u) {
    const int32_t slot = l1_key_to_slot_[static_cast<size_t>(key_base + l3_unique_eids_[u])];
    if (slot >= 0) {
      l1_slot_pin_gen_[static_cast<size_t>(slot)] = pin_gen;
      l1_slot_score_[static_cast<size_t>(slot)] += l3_unique_weights_[u];
      unique_slots[u] = slot;
      l3_hit_idx_.push_back(u);
      ++l1_hits_;
    } else {
      l3_miss_idx_.push_back(u);
      ++l1_misses_;
    }
  }

  auto dispatch_l1_subset = [&](const std::vector<size_t>& sub_idx, std::vector<LoomFp8ExpertPtrs>& fp8_vec,
                                std::vector<LoomNvfp4ExpertPtrs>& nv_vec, std::vector<int32_t>& topk_vec,
                                void* dev_topk, int32_t phase) -> LoomStatus {
    const size_t N_sub = sub_idx.size();
    if (moe_is_fp8_) {
      fp8_vec.resize(N_sub);
      for (size_t i = 0; i < N_sub; ++i) fp8_vec[i] = l1_slot_fp8_ptrs_[static_cast<size_t>(unique_slots[sub_idx[i]])];
    } else {
      nv_vec.resize(N_sub);
      for (size_t i = 0; i < N_sub; ++i) nv_vec[i] = l1_slot_ptrs_[static_cast<size_t>(unique_slots[sub_idx[i]])];
    }
    if (build_remapped_topk_h2d(stream_, sub_idx, l3_remapped_topk_, tk_count, topk_vec, dev_topk) != 0 ||
        dispatch_host_moe_topk(fp8_vec.data(), nv_vec.data(), static_cast<int32_t>(N_sub),
                               static_cast<const int32_t*>(dev_topk), T, phase) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };
  auto dispatch_l1_all = [&]() -> LoomStatus {
    if (moe_is_fp8_) {
      l3_active_fp8_experts_.resize(U);
      for (size_t u = 0; u < U; ++u) l3_active_fp8_experts_[u] = l1_slot_fp8_ptrs_[static_cast<size_t>(unique_slots[u])];
    } else {
      l3_active_experts_.resize(U);
      for (size_t u = 0; u < U; ++u) l3_active_experts_[u] = l1_slot_ptrs_[static_cast<size_t>(unique_slots[u])];
    }
    if (loom_cuda_memcpy_h2d(stream_, scratch_.topk_ids_remapped.ptr, l3_remapped_topk_.data(),
                             tk_count * sizeof(int32_t)) != 0 ||
        dispatch_host_moe_topk(l3_active_fp8_experts_.data(), l3_active_experts_.data(),
                               static_cast<int32_t>(U),
                               static_cast<const int32_t*>(scratch_.topk_ids_remapped.ptr), T, 0) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  };
  auto finish_l1_shared = [&]() -> LoomStatus {
    if (loom_cuda_event_record(l1_moe_done_ev_, stream_) != 0 ||
        loom_dev_shared_gate_add_bf16(stream_, scratch_.shared_out.ptr, ss_ptr,
                                      T, D, scratch_.sub_out.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    l1_moe_ev_recorded_ = true;
    return LOOM_OK;
  };

  if (l3_miss_idx_.empty()) {
    LoomStatus st = dispatch_l1_all();
    return (st == LOOM_OK) ? finish_l1_shared() : st;
  }

  const bool use_split = (T <= 8 && K <= 8 && !l3_hit_idx_.empty());
  if (use_split) {
    LoomStatus st = dispatch_l1_subset(l3_hit_idx_, l3_hit_fp8_experts_, l3_hit_experts_,
                                       l3_hit_topk_, scratch_.topk_ids_remapped.ptr, 1);
    if (st != LOOM_OK) return st;
  }

  if (l1_moe_ev_recorded_ && loom_cuda_stream_wait_event(h2d_stream_, l1_moe_done_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }

  const size_t M = l3_miss_idx_.size();
  std::vector<int32_t> miss_eids(M);
  std::vector<float> miss_wts(M);
  for (size_t i = 0; i < M; ++i) {
    miss_eids[i] = l3_unique_eids_[l3_miss_idx_[i]];
    miss_wts[i] = l3_unique_weights_[l3_miss_idx_[i]];
  }

  std::vector<const uint8_t*> miss_host_base(M, nullptr);
  std::vector<blocks::PackedExpertSlot> miss_descs(M);
  if (experts_l3_tiered_) {
    std::vector<size_t> l2_hit_i, l2_miss_i;
    if (!shuttle_.prepare_layer_experts(lg.layer_idx, miss_eids.data(), M,
                                        l2_hit_i, l3_hit_handles_, l2_miss_i, miss_wts.data())) {
      return LOOM_ERR_IO;
    }
    l3_layer_pinned_ = true;
    if (!l2_miss_i.empty() && !shuttle_.wait_layer_l3_experts(l3_miss_handles_)) {
      shuttle_.unpin_layer_experts();
      l3_layer_pinned_ = false;
      return LOOM_ERR_IO;
    }
    for (size_t j = 0; j < l2_hit_i.size(); ++j) {
      miss_host_base[l2_hit_i[j]] = l3_hit_handles_[j].slab_base + l3_hit_handles_[j].slot_desc.slab_offset;
      miss_descs[l2_hit_i[j]] = l3_hit_handles_[j].slot_desc;
    }
    for (size_t j = 0; j < l2_miss_i.size(); ++j) {
      miss_host_base[l2_miss_i[j]] = l3_miss_handles_[j].slab_base + l3_miss_handles_[j].slot_desc.slab_offset;
      miss_descs[l2_miss_i[j]] = l3_miss_handles_[j].slot_desc;
    }
  } else {
    const uint8_t* h_slab = loader_.expert_slab_base();
    for (size_t i = 0; i < M; ++i) {
      const auto* desc = loader_.find_packed_expert(lg.layer_idx, static_cast<uint32_t>(miss_eids[i]));
      if (!desc) return LOOM_ERR_IO;
      miss_host_base[i] = h_slab + desc->slab_offset;
      miss_descs[i] = *desc;
    }
  }

  auto alloc_l1_slot = [&](int32_t new_gkey, float init_score) -> int32_t {
    uint32_t slot = 0;
    if (l1_used_ < l1_capacity_) {
      slot = l1_used_++;
    } else {
      float best_score = 1e30f;
      bool found = false;
      const uint32_t probes = std::min<uint32_t>(32u, l1_capacity_);
      for (uint32_t p = 0; p < probes; ++p) {
        const uint32_t cand = (l1_clock_hand_ + p) % l1_capacity_;
        if (l1_slot_pin_gen_[cand] == pin_gen) continue;
        if (!found || l1_slot_score_[cand] < best_score) { best_score = l1_slot_score_[cand]; slot = cand; found = true; }
      }
      if (!found) {
        for (uint32_t cand = 0; cand < l1_capacity_; ++cand) {
          if (l1_slot_pin_gen_[cand] != pin_gen) { slot = cand; break; }
        }
      }
      l1_clock_hand_ = (slot + 1u) % l1_capacity_;
      if (l1_slot_key_[slot] >= 0) l1_key_to_slot_[static_cast<size_t>(l1_slot_key_[slot])] = -1;
    }
    l1_slot_key_[slot] = new_gkey;
    l1_slot_score_[slot] = init_score;
    l1_slot_pin_gen_[slot] = pin_gen;
    l1_key_to_slot_[static_cast<size_t>(new_gkey)] = static_cast<int32_t>(slot);
    return static_cast<int32_t>(slot);
  };

  auto* d_base = static_cast<uint8_t*>(d_expert_slab_.ptr);
  for (size_t i = 0; i < M; ++i) {
    const size_t u = l3_miss_idx_[i];
    const int32_t slot = alloc_l1_slot(key_base + miss_eids[i], miss_wts[i]);
    unique_slots[u] = slot;
    uint8_t* dst_slot = d_base + static_cast<size_t>(slot) * l1_slot_stride_;
    const auto& desc = miss_descs[i];
    if (loom_cuda_memcpy_h2d(h2d_stream_, dst_slot, miss_host_base[i], static_cast<size_t>(desc.total_bytes)) != 0) {
      return LOOM_ERR_CUDA;
    }
    l1_h2d_bytes_ += desc.total_bytes;
    if (moe_is_fp8_) l1_slot_fp8_ptrs_[static_cast<size_t>(slot)] = make_fp8_ep(dst_slot, desc.slab_offset, desc);
    else l1_slot_ptrs_[static_cast<size_t>(slot)] = make_nvfp4_ep(dst_slot, desc.slab_offset, desc);
  }

  if (loom_cuda_event_record(h2d_done_ev_, h2d_stream_) != 0 ||
      loom_cuda_stream_wait_event(stream_, h2d_done_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }
  l1_h2d_ev_recorded_ = true;

  LoomStatus st = use_split ? dispatch_l1_subset(l3_miss_idx_, l3_miss_fp8_experts_, l3_miss_experts_,
                                                 l3_miss_topk_, scratch_.topk_ids_miss.ptr, 2)
                            : dispatch_l1_all();
  return (st == LOOM_OK) ? finish_l1_shared() : st;
}

LoomStatus Qwen4FlashModel::wait_l1_promote_on_main_stream() {
  if (!l1_promote_inflight_ || !h2d_done_ev_) return LOOM_OK;
  if (loom_cuda_stream_wait_event(stream_, h2d_done_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }
  l1_promote_inflight_ = false;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::maintain_indirect_l1_experts(bool force_now) {
  if (!experts_l1_indirect_ || !d_expert_hits_.ptr || !h2d_stream_ || !h2d_done_ev_) return LOOM_OK;
  ++l1_indirect_steps_;
  const bool fast_warm = (l1_indirect_steps_ <= 24u);
  if (!force_now && !fast_warm && (l1_indirect_steps_ % 2u) != 0u) return LOOM_OK;

  const size_t E = static_cast<size_t>(cfg_.num_experts);
  const size_t total = static_cast<size_t>(active_num_layers_) * E;
  const size_t hits_bytes = total * sizeof(uint32_t);
  try {
    if (l1_all_scores_.size() != total) l1_all_scores_.assign(total, 0.0f);
    uint32_t* hits_host = nullptr;
    if (h_expert_hits_pin_.ensure(hits_bytes)) {
      hits_host = h_expert_hits_pin_.as<uint32_t>();
    } else {
      if (h_expert_hits_.size() != total) h_expert_hits_.assign(total, 0u);
      hits_host = h_expert_hits_.data();
    }

    /* Ensure any prior async promotion has finished before touching pinned staging or L1 slots. */
    if (l1_promote_inflight_) {
      if (loom_cuda_stream_sync(h2d_stream_) != 0) return LOOM_ERR_CUDA;
      l1_promote_inflight_ = false;
    }

    /* Copy 40 KiB hit counters D2H into pinned host buffer & zero GPU counters (stream_ is idle!). */
    if (loom_cuda_memcpy_d2h(stream_, hits_host, d_expert_hits_.ptr, hits_bytes) != 0 ||
        loom_cuda_memset(stream_, d_expert_hits_.ptr, 0, hits_bytes) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      return LOOM_ERR_CUDA;
    }

    /* Strong exception-safe L1 promotion planning: pre-allocate hot_l2 & victims BEFORE mutating
     * any score/slot metadata so host OOM leaves all L1/L2 cache invariants 100% intact and never
     * aborts an already-committed prefill/decode step! */
    const float decay = fast_warm ? 0.98f : 0.96f;
    const size_t kMaxPromotes =
        force_now ? 128u : (moe_is_fp8_ ? (fast_warm ? 24u : 12u) : (fast_warm ? 64u : 24u));
    std::vector<int32_t> hot_l2;
    std::vector<uint32_t> victims;
    size_t num_v = 0u;
    if (!memory::plan_l1_expert_promotions(total, l1_used_, kMaxPromotes, decay, hits_host,
                                   l1_key_to_slot_.data(), l1_all_scores_, l1_slot_score_,
                                   l1_hits_, l1_misses_, hot_l2, victims, num_v)) {
      return LOOM_OK;
    }
    if (hot_l2.empty() || l1_capacity_ == 0u || num_v == 0u) return LOOM_OK;

    const uint8_t* h_slab = loader_.expert_slab_base();
    auto* l1_dev = static_cast<uint8_t*>(d_expert_slab_.ptr);
    const size_t entry_bytes = moe_is_fp8_ ? sizeof(LoomFp8ExpertPtrs) : sizeof(LoomNvfp4ExpertPtrs);
    const size_t pin_need = std::max<size_t>(num_v * 2u, 1u) * entry_bytes;
    if (!h_l1_promote_pin_.ensure(pin_need)) return LOOM_OK;
    size_t pin_idx = 0u;

    /* Pinned-host indirect table patching: eliminates synchronous pageable-H2D stalls behind 3.15 MiB
     * expert DMAs on WDDM (turning ~22 ms host stall into <0.1 ms truly-async queue time!). */
    auto patch_indirect_entry = [&](uint32_t lid, uint32_t eid, const uint8_t* l1_dst,
                                    const blocks::PackedExpertSlot* desc_opt, uint32_t slot_opt) -> bool {
      if (moe_is_fp8_) {
        const LoomFp8ExpertPtrs ep = desc_opt ? make_fp8_ep(l1_dst, desc_opt->slab_offset, *desc_opt)
                                              : layers_[lid].fp8_experts[eid];
        if (desc_opt) l1_slot_fp8_ptrs_[slot_opt] = ep;
        LoomFp8ExpertPtrs* staged = h_l1_promote_pin_.as<LoomFp8ExpertPtrs>() + (pin_idx++);
        *staged = ep;
        return loom_cuda_memcpy_h2d(h2d_stream_,
                                    static_cast<LoomFp8ExpertPtrs*>(layers_[lid].d_fp8_experts.ptr) + eid,
                                    staged, sizeof(LoomFp8ExpertPtrs)) == 0;
      }
      const LoomNvfp4ExpertPtrs ep = desc_opt ? make_nvfp4_ep(l1_dst, desc_opt->slab_offset, *desc_opt)
                                              : layers_[lid].experts[eid];
      if (desc_opt) l1_slot_ptrs_[slot_opt] = ep;
      LoomNvfp4ExpertPtrs* staged = h_l1_promote_pin_.as<LoomNvfp4ExpertPtrs>() + (pin_idx++);
      *staged = ep;
      return loom_cuda_memcpy_h2d(h2d_stream_,
                                  static_cast<LoomNvfp4ExpertPtrs*>(layers_[lid].d_nvfp4_experts.ptr) + eid,
                                  staged, sizeof(LoomNvfp4ExpertPtrs)) == 0;
    };

    size_t promoted = 0;
    for (size_t i = 0; i < num_v; ++i) {
      const int32_t hot_gkey = hot_l2[i];
      const uint32_t vslot = victims[i];
      if (l1_all_scores_[static_cast<size_t>(hot_gkey)] <= l1_slot_score_[vslot] * 1.10f) break;

      const int32_t old_gkey = l1_slot_key_[vslot];
      const uint32_t hl = static_cast<uint32_t>(hot_gkey / static_cast<int32_t>(E));
      const uint32_t he = static_cast<uint32_t>(hot_gkey % static_cast<int32_t>(E));
      const auto* desc = loader_.find_packed_expert(hl, he);
      if (!desc) continue;

      /* Step 1: Patch evicted victim back to zero-copy L2 pointer FIRST (FIFO safe!). */
      if (old_gkey >= 0) {
        if (!patch_indirect_entry(static_cast<uint32_t>(old_gkey / static_cast<int32_t>(E)),
                                  static_cast<uint32_t>(old_gkey % static_cast<int32_t>(E)), nullptr, nullptr, 0u)) {
          if (promoted > 0u) (void)loom_cuda_stream_sync(h2d_stream_);
          return LOOM_ERR_CUDA;
        }
        l1_key_to_slot_[static_cast<size_t>(old_gkey)] = -1;
        l1_slot_key_[vslot] = -1;
        l1_slot_score_[vslot] = -1.0f;
      }
      /* Step 2-3: DMA hot expert into freed L1 slot & patch winner's GPU table entry! */
      uint8_t* dst = l1_dev + static_cast<size_t>(vslot) * l1_slot_stride_;
      if (loom_cuda_memcpy_h2d(h2d_stream_, dst, h_slab + desc->slab_offset,
                               static_cast<size_t>(desc->total_bytes)) != 0 ||
          !patch_indirect_entry(hl, he, dst, desc, vslot)) {
        if (promoted > 0u) (void)loom_cuda_stream_sync(h2d_stream_);
        return LOOM_ERR_CUDA;
      }
      l1_h2d_bytes_ += desc->total_bytes;

      l1_slot_key_[vslot] = hot_gkey;
      l1_slot_score_[vslot] = l1_all_scores_[static_cast<size_t>(hot_gkey)];
      l1_key_to_slot_[static_cast<size_t>(hot_gkey)] = static_cast<int32_t>(vslot);
      ++promoted;
    }

    if (promoted > 0u) {
      if (loom_cuda_event_record(h2d_done_ev_, h2d_stream_) != 0) return LOOM_ERR_CUDA;
      /* Kick WDDM queue so async DMA begins immediately behind MTP/DFlash/host work! */
      (void)loom_cuda_stream_query(h2d_stream_);
      l1_promote_inflight_ = true;
    }
    return LOOM_OK;
  } catch (const std::bad_alloc&) {
    /* Best-effort L1 cache maintenance: host OOM must never abort an already-committed step! */
    return LOOM_OK;
  } catch (...) {
    return LOOM_OK;
  }
}

}  // namespace loom
