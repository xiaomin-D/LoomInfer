#include "speculative/dfly2_drafter.hpp"

#include "runtime/env_util.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace loom::blocks {

namespace {

std::string format_tensor_shape(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

}  // namespace

void DFly2Drafter::fill_tree_topology(int32_t K, DFly2TreeCandidates& out) {
  /* Static parent/depth map matching the 5 batched-M GPU tree expansion steps:
   *   Step 0 (M=1, top3 -> 0..2):   parents {-1, -1, -1}, depth 1
   *   Step 1 (M=3, top2 -> 3..8):   parents {0,0, 1,1, 2,2}, depth 2
   *   Step 2 (M=3, top2 -> 9..14):  parents {3,3, 4,4, 5,5}, depth 3
   *   Step 3 (M=2, top2 -> 15..18): parents {9,9, 13,13}, depth 4
   *   Step 4 (M=1, top2 -> 19..20): parents {15,15}, depth 5 */
  static constexpr int32_t kParents[DFly2TreeCandidates::kMaxCands] = {
      -1, -1, -1,
      0, 0, 1, 1, 2, 2,
      3, 3, 4, 4, 5, 5,
      9, 9, 13, 13,
      15, 15,
  };
  static constexpr int32_t kDepths[DFly2TreeCandidates::kMaxCands] = {
      1, 1, 1,
      2, 2, 2, 2, 2, 2,
      3, 3, 3, 3, 3, 3,
      4, 4, 4, 4,
      5, 5,
  };
  static constexpr int32_t kCountsByK[6] = {0, 3, 9, 15, 19, 21};
  const int32_t kk = std::clamp<int32_t>(K, 1, 5);
  out.num_cands = kCountsByK[kk];
  for (int32_t i = 0; i < out.num_cands; ++i) {
    out.parent_idx[i] = kParents[i];
    out.depth[i] = kDepths[i];
  }
}

bool DFly2Drafter::StagingGuard::ensure(size_t need) {
  if (bytes >= need && ptr) return true;
  release();
  if (need == 0) return true;
  if (loom_cuda_malloc(&ptr, need) != 0) {
    ptr = nullptr;
    bytes = 0;
    return false;
  }
  bytes = need;
  return true;
}

void DFly2Drafter::StagingGuard::release() {
  if (ptr) {
    loom_cuda_device_sync();
    loom_cuda_free(ptr);
    ptr = nullptr;
    bytes = 0;
  }
}

LoomStatus DFly2Drafter::load(const SafetensorsLoader& loader,
                              const DFly2Config& cfg_in,
                              uint64_t* vram_tracker) {
  reset();
  hy4_ops_ = loom_dev_get_ext_hy4();
  if (!hy4_ops_ || hy4_ops_->abi_version != LOOM_KERNEL_ABI_VERSION ||
      hy4_ops_->struct_size < LOOM_EXT_HY4_V2_LEGACY_SIZE) {
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  cfg_ = cfg_in;
  vram_tracker_ = vram_tracker;

  if (cfg_.num_layers <= 0 || cfg_.num_speculative_tokens <= 0 ||
      cfg_.num_speculative_tokens > (INT32_MAX - 3) / 2 || cfg_.vocab_size <= 0 ||
      cfg_.hidden_size <= 0 || cfg_.hidden_size > INT32_MAX / 2 ||
      cfg_.q_lora_rank <= 0 || cfg_.kv_lora_rank <= 0 || cfg_.num_heads <= 0 ||
      cfg_.qk_nope_dim <= 0 || cfg_.qk_rope_dim <= 0 || cfg_.v_head_dim <= 0 ||
      cfg_.qk_nope_dim > INT32_MAX - cfg_.qk_rope_dim ||
      cfg_.qk_nope_dim > INT32_MAX - cfg_.v_head_dim ||
      cfg_.kv_lora_rank > INT32_MAX - cfg_.qk_rope_dim ||
      cfg_.num_heads > INT32_MAX / (cfg_.qk_nope_dim + cfg_.qk_rope_dim) ||
      cfg_.num_heads > INT32_MAX / (cfg_.qk_nope_dim + cfg_.v_head_dim) ||
      (cfg_.block_size > 0 && query_width_for_k(cfg_.num_speculative_tokens) > cfg_.block_size) ||
      (cfg_.enable_logit_correction && cfg_.logit_correction_num_slots > 0 &&
       cfg_.num_speculative_tokens > cfg_.logit_correction_num_slots) ||
      static_cast<int32_t>(cfg_.target_kv_layers.size()) != cfg_.num_layers ||
      static_cast<int32_t>(cfg_.target_index_layers.size()) != cfg_.num_layers) {
    return LOOM_ERR_INVALID_ARG;
  }

  /* Older checkpoints only describe the FFN and correction widths in their weights. */
  const auto* gate0 = loader.find_tensor("model.dfly_layers.0.mlp.gate_proj.weight");
  const auto* hc_gate = loader.find_tensor("model.dfly_layers.hidden_correction.gate_proj.weight");
  if (!hc_gate && loader.find_tensor("model.dfly_layers.logit_correction.gate_proj.weight_packed")) {
    cfg_.enable_logit_correction = true;
  }
  if (!gate0 || gate0->shape.size() != 2 || gate0->shape[0] <= 0 || gate0->shape[0] > INT32_MAX ||
      (cfg_.dfly_intermediate_size && cfg_.dfly_intermediate_size != gate0->shape[0]) ||
      (!cfg_.enable_logit_correction &&
       (!hc_gate || hc_gate->shape.size() != 2 || hc_gate->shape[0] <= 0 || hc_gate->shape[0] > INT32_MAX))) {
    std::fprintf(stderr, "[Loom][DFly2] Missing or invalid DFly layer dimensions; drafter disabled\n");
    return LOOM_ERR_IO;
  }
  cfg_.intermediate_size = static_cast<int32_t>(gate0->shape[0]);
  if (!cfg_.enable_logit_correction) cfg_.hc_intermediate_size = static_cast<int32_t>(hc_gate->shape[0]);

  const int32_t D = cfg_.hidden_size;
  const int32_t H = cfg_.num_heads;
  const int32_t QK = cfg_.qk_nope_dim + cfg_.qk_rope_dim;
  const int32_t VDIM = cfg_.v_head_dim;
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  const int32_t ROPE = cfg_.qk_rope_dim;
  const int32_t INTER = cfg_.intermediate_size;
  const int32_t HC_INTER = cfg_.hc_intermediate_size;

  const auto active_tc = runtime::try_active_tuning_config();
  bound_to_engine_ = static_cast<bool>(active_tc);
  const auto tc = active_tc ? *active_tc : runtime::current_tuning_config();
  use_fp8_ = tc.dfly2_fp8;
  cuda_graph_enabled_ = tc.cuda_graph;
  use_mxfp8_decode_ = use_fp8_ && (loom_cuda_has_sm120_mxfp8() != 0);
  StagingGuard staging{};
  LoomStatus st = LOOM_OK;

  /* 1. MTP Fusion weights */
  if ((st = upload_bf16_1d(loader, "model.dfly_layers.mtp_fusion.enorm.weight", mtp_enorm_, D)) != LOOM_OK ||
      (st = upload_bf16_1d(loader, "model.dfly_layers.mtp_fusion.hnorm.weight", mtp_hnorm_, D)) != LOOM_OK ||
      (st = upload_linear_weight(loader, "model.dfly_layers.mtp_fusion.eh_proj.weight", mtp_eh_proj_,
                                 staging, use_fp8_, D, 2 * D)) != LOOM_OK ||
      (st = upload_bf16_1d(loader, "model.dfly_layers.mtp_fusion.gate", mtp_gate_, D)) != LOOM_OK) {
    reset();
    return st;
  }

  if (loader.find_tensor("model.dfly_layers.mtp_fusion.gate1")) cfg_.use_mtp_fuse012 = true;
  if (cfg_.use_mtp_fuse012) {
    for (const auto& [name, dst] : {std::pair{"model.dfly_layers.mtp_fusion.gate1", &mtp_gate1_},
                                    std::pair{"model.dfly_layers.mtp_fusion.gate2", &mtp_gate2_}}) {
      if ((st = upload_bf16_1d(loader, name, *dst, D)) != LOOM_OK) {
        reset();
        return st;
      }
    }
  }

  /* 2. Correction weights and output heads */
  if (cfg_.enable_logit_correction) {
    if ((st = load_logit_correction(loader)) != LOOM_OK) {
      reset();
      return st;
    }
  } else if ((st = upload_bf16_1d(loader, "model.dfly_layers.hidden_correction.hidden_norm.weight",
                                  hc_hidden_norm_, D)) != LOOM_OK ||
      (st = upload_bf16_1d(loader, "model.dfly_layers.hidden_correction.embed_norm.weight",
                           hc_embed_norm_, D)) != LOOM_OK ||
      (st = upload_linear_weight(loader, "model.dfly_layers.hidden_correction.gate_proj.weight", hc_gate_proj_,
                                 staging, use_fp8_, HC_INTER, 2 * D)) != LOOM_OK ||
      (st = upload_linear_weight(loader, "model.dfly_layers.hidden_correction.up_proj.weight", hc_up_proj_,
                                 staging, use_fp8_, HC_INTER, 2 * D)) != LOOM_OK ||
      (st = upload_linear_weight(loader, "model.dfly_layers.hidden_correction.down_proj.weight", hc_down_proj_,
                                 staging, use_fp8_, D, HC_INTER)) != LOOM_OK) {
    reset();
    return st;
  }

  if ((st = load_heads(loader, staging)) != LOOM_OK) {
    reset();
    return st;
  }

  /* 3. Final RMSNorm */
  if ((st = upload_bf16_1d(loader, "model.dfly_layers.final_norm.weight", final_norm_, D)) != LOOM_OK) {
    reset();
    return st;
  }

  /* 4. 5 DFly Decoder Layers */
  layers_.clear();
  layers_.resize(static_cast<size_t>(cfg_.num_layers));
  for (int32_t i = 0; i < cfg_.num_layers; ++i) {
    LayerGpu& lg = layers_[static_cast<size_t>(i)];
    const std::string pfx = "model.dfly_layers." + std::to_string(i);
    const std::string ap = pfx + ".self_attn";
    const std::string mp = pfx + ".mlp";

    if ((st = upload_bf16_1d(loader, pfx + ".input_layernorm.weight", lg.input_layernorm, D)) != LOOM_OK ||
        (st = upload_linear_weight(loader, ap + ".q_a_proj.weight", lg.q_a_proj, staging, use_fp8_,
                                   cfg_.q_lora_rank, D)) != LOOM_OK ||
        (st = upload_bf16_1d(loader, ap + ".q_a_layernorm.weight", lg.q_a_layernorm, cfg_.q_lora_rank)) != LOOM_OK ||
        (st = upload_linear_weight(loader, ap + ".q_b_proj.weight", lg.q_b_proj, staging, use_fp8_,
                                   H * QK, cfg_.q_lora_rank)) != LOOM_OK ||
        (st = upload_linear_weight(loader, ap + ".kv_a_proj_with_mqa.weight", lg.kv_a_proj, staging, use_fp8_,
                                   KV_RANK + ROPE, D)) != LOOM_OK ||
        (st = upload_bf16_1d(loader, ap + ".kv_a_layernorm.weight", lg.kv_a_layernorm, KV_RANK)) != LOOM_OK ||
        (st = upload_kv_b_proj(loader, ap + ".kv_b_proj.weight", cfg_.num_heads, cfg_.qk_nope_dim, cfg_.v_head_dim,
                               cfg_.kv_lora_rank, lg, staging, use_fp8_)) != LOOM_OK ||
        (st = upload_sink_f32(loader, ap + ".learnable_sink_param", lg.learnable_sink_f32, H)) != LOOM_OK ||
        (st = upload_linear_weight(loader, ap + ".linear_gate.weight", lg.linear_gate, staging, use_fp8_,
                                   H * VDIM, D)) != LOOM_OK ||
        (st = upload_linear_weight(loader, ap + ".o_proj.weight", lg.o_proj, staging, use_fp8_,
                                   D, H * VDIM)) != LOOM_OK ||
        (st = upload_bf16_1d(loader, ap + ".post_proj_norm.weight", lg.post_proj_norm, D, /*required=*/false)) !=
            LOOM_OK ||
        (st = upload_bf16_1d(loader, pfx + ".post_attention_layernorm.weight", lg.post_attention_layernorm, D)) !=
            LOOM_OK ||
        (st = upload_linear_weight(loader, mp + ".gate_proj.weight", lg.mlp_gate_proj, staging, use_fp8_,
                                   INTER, D)) != LOOM_OK ||
        (st = upload_linear_weight(loader, mp + ".up_proj.weight", lg.mlp_up_proj, staging, use_fp8_,
                                   INTER, D)) != LOOM_OK ||
        (st = upload_linear_weight(loader, mp + ".down_proj.weight", lg.mlp_down_proj, staging, use_fp8_,
                                   D, INTER)) != LOOM_OK) {
      reset();
      return st;
    }
  }
  staging.release();

  /* 5. Size persistent query scratch for the widest supported draft. */
  const int32_t max_q = max_query_width();
  const int32_t correction_width = cfg_.enable_logit_correction
      ? std::max(cfg_.hc_intermediate_size, cfg_.logit_correction_intermediate_size)
      : cfg_.hc_intermediate_size;

  const size_t ctrl_bytes = static_cast<size_t>(2 * max_q + 1) * sizeof(int32_t);
  const size_t tb = static_cast<size_t>(DFly2TreeCandidates::kMaxBatch);
  const size_t tree_io_bytes =
      static_cast<size_t>(DFly2TreeCandidates::kMaxCands) * (sizeof(int32_t) + sizeof(float));
  const int32_t max_mxfp8_k = std::max({D, H * VDIM, INTER, correction_width, 2 * D});

  if (!alloc_buf(d_ctrl_, ctrl_bytes) ||
      !alloc_buf(d_h_, static_cast<size_t>(max_q) * D * 2) ||
      !alloc_buf(d_h_final_, static_cast<size_t>(max_q) * D * 2) ||
      !alloc_buf(d_normed_, static_cast<size_t>(max_q) * D * 2) ||
      !alloc_buf(d_cat_, tb * static_cast<size_t>(2 * D) * 2) ||
      !alloc_buf(d_fused_, static_cast<size_t>(D) * 2) ||
      !alloc_buf(d_q_a_, static_cast<size_t>(max_q) * cfg_.q_lora_rank * 2) ||
      !alloc_buf(d_q_c_, static_cast<size_t>(max_q) * cfg_.q_lora_rank * 2) ||
      !alloc_buf(d_q_, static_cast<size_t>(max_q) * H * QK * 2) ||
      !alloc_buf(d_kv_a_, static_cast<size_t>(max_q) * (KV_RANK + ROPE) * 2) ||
      !alloc_buf(d_draft_kv_c_, static_cast<size_t>(max_q) * KV_RANK * 2) ||
      !alloc_buf(d_draft_k_pe_, static_cast<size_t>(max_q) * ROPE * 2) ||
      !alloc_buf(d_draft_kv_mxfp8_, static_cast<size_t>(max_q) * loom_mxfp8_kv_row_bytes(KV_RANK, ROPE)) ||
      !alloc_buf(d_q_abs_, static_cast<size_t>(max_q) * H * KV_RANK * 2) ||
      !alloc_buf(d_out_lat_, static_cast<size_t>(max_q) * H * KV_RANK * 2) ||
      !alloc_buf(d_attn_out_, static_cast<size_t>(max_q) * H * VDIM * 2) ||
      !alloc_buf(d_attn_gate_, static_cast<size_t>(max_q) * H * VDIM * 2) ||
      !alloc_buf(d_o_out_, static_cast<size_t>(max_q) * D * 2) ||
      !alloc_buf(d_mlp_g_, static_cast<size_t>(max_q) * INTER * 2) ||
      !alloc_buf(d_mlp_u_, static_cast<size_t>(max_q) * INTER * 2) ||
      !alloc_buf(d_mlp_mid_, static_cast<size_t>(max_q) * INTER * 2) ||
      !alloc_buf(d_mlp_out_, static_cast<size_t>(max_q) * D * 2) ||
      !alloc_buf(d_prev_emb_, tb * static_cast<size_t>(D) * 2) ||
      !alloc_buf(d_prev_emb_norm_, tb * static_cast<size_t>(D) * 2) ||
      !alloc_buf(d_hc_hnorm_, static_cast<size_t>(D) * 2) ||
      !alloc_buf(d_hc_g_, tb * static_cast<size_t>(correction_width) * 2) ||
      !alloc_buf(d_hc_u_, tb * static_cast<size_t>(correction_width) * 2) ||
      !alloc_buf(d_hc_mid_, tb * static_cast<size_t>(correction_width) * 2) ||
      !alloc_buf(d_hc_delta_, tb * static_cast<size_t>(D) * 2) ||
      !alloc_buf(d_corrected_, tb * static_cast<size_t>(D) * 2) ||
      (cfg_.enable_logit_correction && !alloc_buf(d_lc_low_, static_cast<size_t>(cfg_.logit_correction_rank) * 2)) ||
      !alloc_buf(d_logits_, std::max<size_t>(tb, cfg_.num_speculative_tokens) * cfg_.vocab_size * sizeof(float)) ||
      !alloc_buf(d_draft_tokens_, static_cast<size_t>(cfg_.num_speculative_tokens) * (sizeof(int32_t) + sizeof(float))) ||
      !alloc_buf(d_tree_step_prev_, tb * sizeof(int32_t)) ||
      !alloc_buf(d_tree_out_, tree_io_bytes) ||
      !alloc_buf(d_lm_act_scratch_, 65536ULL) ||
      !alloc_buf(d_mxfp8_norm_fp8_, 8ULL * static_cast<size_t>(D)) ||
      !alloc_buf(d_mxfp8_norm_ue_, 8ULL * static_cast<size_t>((D + 31) / 32)) ||
      !alloc_buf(d_mxfp8_tmp_fp8_, 8ULL * static_cast<size_t>(max_mxfp8_k)) ||
      !alloc_buf(d_mxfp8_tmp_ue_, 8ULL * static_cast<size_t>((max_mxfp8_k + 31) / 32))) {
    reset();
    return LOOM_ERR_OOM_VRAM;
  }

  /* Pinned host tiny I/O buffers for single-DMA H2D and in-graph D2H ([toks | probs]). */
  if (!alloc_host_buf(h_ctrl_, ctrl_bytes) ||
      !alloc_host_buf(h_draft_tokens_, static_cast<size_t>(cfg_.num_speculative_tokens) * (sizeof(int32_t) + sizeof(float))) ||
      !alloc_host_buf(h_tree_out_, tree_io_bytes)) {
    reset();
    return LOOM_ERR_OOM_HOST;
  }

  graphs_.resize(static_cast<size_t>(cfg_.num_speculative_tokens) + 1);
  tree_graphs_.resize(static_cast<size_t>(cfg_.num_speculative_tokens) + 1);
  cur_hist_kvc_.assign(static_cast<size_t>(cfg_.num_layers), nullptr);
  cur_hist_kpe_.assign(static_cast<size_t>(cfg_.num_layers), nullptr);
  cur_hist_slots_.assign(static_cast<size_t>(cfg_.num_layers), nullptr);
  cur_hist_cap_.assign(static_cast<size_t>(cfg_.num_layers), 0);
  loaded_ = true;
  return LOOM_OK;
}

void DFly2Drafter::reset() {
  destroy_graphs();
  clear_layers();
  for (LinearWeight* w : {&mtp_eh_proj_, &hc_gate_proj_, &hc_up_proj_, &hc_down_proj_, &own_lm_head_}) {
    free_linear_weight(*w);
  }
  for (Int4Weight* w : {&lc_gate_proj_, &lc_up_proj_, &lc_down_proj_, &lc_out_proj_}) free_int4_weight(*w);
  lc_slot_scales_.clear();
  for (Buf* b : {&mtp_gate1_, &mtp_gate2_, &conf_proj_w_, &conf_proj_b_, &d_lc_low_,
                 &mtp_enorm_, &mtp_hnorm_, &mtp_gate_, &hc_hidden_norm_, &hc_embed_norm_, &final_norm_,
                 &d_ctrl_, &d_h_, &d_h_final_, &d_normed_, &d_cat_, &d_fused_, &d_q_a_, &d_q_c_, &d_q_,
                 &d_kv_a_, &d_draft_kv_c_, &d_draft_k_pe_, &d_draft_kv_mxfp8_, &d_q_abs_, &d_out_lat_,
                 &d_attn_out_, &d_attn_gate_, &d_o_out_, &d_mlp_g_, &d_mlp_u_, &d_mlp_mid_, &d_mlp_out_,
                 &d_prev_emb_, &d_prev_emb_norm_, &d_hc_hnorm_, &d_hc_g_, &d_hc_u_, &d_hc_mid_, &d_hc_delta_,
                 &d_corrected_, &d_logits_, &d_draft_tokens_, &d_tree_step_prev_, &d_tree_out_,
                 &d_lm_act_scratch_, &d_mxfp8_norm_fp8_, &d_mxfp8_norm_ue_, &d_mxfp8_tmp_fp8_,
                 &d_mxfp8_tmp_ue_, &lm_head_nvfp4_, &lm_head_nvfp4_sf_}) {
    free_buf(*b);
  }
  lm_head_nvfp4_scale2_ = 0.0f;
  for (HostBuf* hb : {&h_ctrl_, &h_draft_tokens_, &h_tree_out_}) free_host_buf(*hb);

  bound_to_engine_ = false;
  cuda_graph_enabled_ = true;
  last_used_cuda_graph_ = false;
  graph_captures_ = 0;
  graph_replays_ = 0;
  use_fp8_ = false;
  use_mxfp8_decode_ = false;
  loaded_ = false;
}

bool DFly2Drafter::init_nvfp4_lm_head_from_bf16(const void* d_lm_head_bf16) {
  if (!loaded_ || has_own_lm_head() || !d_lm_head_bf16 || (cfg_.hidden_size & 63) != 0) return false;
  if (!runtime::current_tuning_config().dfly2_lm_head_nvfp4) {
    return false;
  }
  const size_t w_bytes = static_cast<size_t>(cfg_.vocab_size) * static_cast<size_t>(cfg_.hidden_size >> 1);
  const size_t sf_bytes = loom_cuda_nvfp4_sf_bytes(cfg_.vocab_size, cfg_.hidden_size);
  if (sf_bytes == 0) return false;
  free_buf(lm_head_nvfp4_);
  free_buf(lm_head_nvfp4_sf_);
  if (!alloc_buf(lm_head_nvfp4_, w_bytes) || !alloc_buf(lm_head_nvfp4_sf_, sf_bytes)) {
    free_buf(lm_head_nvfp4_);
    free_buf(lm_head_nvfp4_sf_);
    return false;
  }
  constexpr float kScale2 = 1.0f / 128.0f;
  if (hy4_ops_->quantize_bf16_to_nvfp4_weights_swizzled(nullptr, d_lm_head_bf16, cfg_.vocab_size, cfg_.hidden_size, kScale2, lm_head_nvfp4_.ptr, lm_head_nvfp4_sf_.ptr) != 0 ||
      loom_cuda_device_sync() != 0) {
    free_buf(lm_head_nvfp4_);
    free_buf(lm_head_nvfp4_sf_);
    return false;
  }
  lm_head_nvfp4_scale2_ = kScale2;
  invalidate_graphs();
  return true;
}

LoomStatus DFly2Drafter::run_draft_pipeline(void* stream,
                                            int32_t anchor_pos,
                                            int32_t anchor_token,
                                            const void* d_target_hidden_bf16,
                                            const void* d_embed_tokens_bf16,
                                            const float* d_lm_head_f32,
                                            const void* d_lm_head_bf16,
                                            const void* lm_head_fp8_u8,
                                            const float* lm_head_fp8_scales,
                                            std::vector<HiSparseKvPool>& target_hisparse,
                                            const std::vector<const int32_t*>& sparse_hist_topk_dev,
                                            int32_t K,
                                            bool tree_mode,
                                            int32_t rope_pos_delta) {
  const int32_t max_q = max_query_width();
  const int32_t Q = query_width_for_k(K);

  /* 1. Build contiguous control packet: [q_tokens(max_q), q_positions(max_q), hist_len(1)]. */
  auto* h_ctrl = h_ctrl_.as<int32_t>();
  int32_t* h_toks = h_ctrl;
  int32_t* h_pos = h_ctrl + max_q;
  int32_t* h_hlen = h_ctrl + 2 * max_q;
  h_toks[0] = anchor_token;
  h_pos[0] = anchor_pos + rope_pos_delta;
  for (int32_t i = 1; i < Q; ++i) {
    h_toks[i] = cfg_.mask_token_id;
    h_pos[i] = anchor_pos + rope_pos_delta + i;
  }
  for (int32_t i = Q; i < max_q; ++i) {
    h_toks[i] = 0;
    h_pos[i] = 0;
  }
  *h_hlen = anchor_pos;

  /* 2. Validate target KV pools and determine dense vs sparse CUDA Graph eligibility. */
  const HostBuf& out_hbuf = tree_mode ? h_tree_out_ : h_draft_tokens_;
  const bool graph_enabled =
      bound_to_engine_ ? cuda_graph_enabled_ : runtime::current_tuning_config().cuda_graph;
  const bool base_graph_ok =
      graph_enabled && (stream != nullptr) && (anchor_pos > 0) &&
      (h_ctrl_.pinned != nullptr) && (out_hbuf.pinned != nullptr);
  bool dense_graph_eligible = base_graph_ok;
  bool sparse_graph_eligible = base_graph_ok;
  int32_t uniform_sparse_topk = -1;
  bool use_mxfp8_kv = false;

  for (int32_t i = 0; i < cfg_.num_layers; ++i) {
    const uint32_t tl = cfg_.target_kv_layers[static_cast<size_t>(i)];
    if (tl >= target_hisparse.size() || !target_hisparse[tl].initialized()) {
      return LOOM_ERR_INVALID_ARG;
    }
    HiSparseKvPool& hp = target_hisparse[tl];
    if (i == 0) {
      use_mxfp8_kv = hp.lowbit_mode();
    } else if (hp.lowbit_mode() != use_mxfp8_kv) {
      return LOOM_ERR_INVALID_ARG;
    }
    const bool has_hist_buf = use_mxfp8_kv
                                  ? (hp.hot_kv_mxfp8_dev() != nullptr && hp.hot_capacity() > 0)
                                  : (hp.hot_kv_c_dev() != nullptr && hp.hot_k_pe_dev() != nullptr &&
                                     hp.hot_capacity() > 0);
    const bool is_dense = !hp.entered_sparse_mode() && anchor_pos <= hp.hisparse_threshold();
    if (is_dense) {
      sparse_graph_eligible = false;
      if (dense_graph_eligible) {
        if (has_hist_buf) {
          cur_hist_kvc_[static_cast<size_t>(i)] = use_mxfp8_kv ? hp.hot_kv_mxfp8_dev() : hp.hot_kv_c_dev();
          cur_hist_kpe_[static_cast<size_t>(i)] = use_mxfp8_kv ? nullptr : hp.hot_k_pe_dev();
          cur_hist_slots_[static_cast<size_t>(i)] = nullptr;
          cur_hist_cap_[static_cast<size_t>(i)] = hp.hot_capacity();
        } else {
          dense_graph_eligible = false;
        }
      }
    } else {
      dense_graph_eligible = false;
      if (tree_mode && (static_cast<size_t>(i) >= sparse_hist_topk_dev.size() ||
                        !sparse_hist_topk_dev[static_cast<size_t>(i)])) {
        return LOOM_ERR_INVALID_ARG;
      }
      if (sparse_graph_eligible) {
        if (static_cast<size_t>(i) < sparse_hist_topk_dev.size() &&
            sparse_hist_topk_dev[static_cast<size_t>(i)] != nullptr &&
            has_hist_buf &&
            (uniform_sparse_topk < 0 || uniform_sparse_topk == hp.topk_width())) {
          uniform_sparse_topk = hp.topk_width();
          cur_hist_kvc_[static_cast<size_t>(i)] = use_mxfp8_kv ? hp.hot_kv_mxfp8_dev() : hp.hot_kv_c_dev();
          cur_hist_kpe_[static_cast<size_t>(i)] = use_mxfp8_kv ? nullptr : hp.hot_k_pe_dev();
          cur_hist_cap_[static_cast<size_t>(i)] = hp.hot_capacity();
        } else {
          sparse_graph_eligible = false;
        }
      }
    }
  }

  /* 3. Sparse slot resolution: M17 zero-sync identity fast-path OR single-sync batched 5-layer resolve. */
  if (sparse_graph_eligible) {
    bool all_id_res = true;
    for (int32_t i = 0; i < cfg_.num_layers; ++i) {
      const uint32_t tl = cfg_.target_kv_layers[static_cast<size_t>(i)];
      if (!target_hisparse[tl].is_identity_resident()) {
        all_id_res = false;
        break;
      }
    }
    if (all_id_res) {
      for (int32_t i = 0; i < cfg_.num_layers; ++i) {
        cur_hist_slots_[static_cast<size_t>(i)] = sparse_hist_topk_dev[static_cast<size_t>(i)];
      }
    } else {
      for (int32_t i = 0; i < cfg_.num_layers; ++i) {
        const uint32_t tl = cfg_.target_kv_layers[static_cast<size_t>(i)];
        if (!target_hisparse[tl].enqueue_topk_d2h_single(stream, sparse_hist_topk_dev[static_cast<size_t>(i)])) {
          return LOOM_ERR_CUDA;
        }
      }
      if (loom_cuda_stream_sync(stream) != 0) return LOOM_ERR_CUDA;
      for (int32_t i = 0; i < cfg_.num_layers; ++i) {
        const uint32_t tl = cfg_.target_kv_layers[static_cast<size_t>(i)];
        const int32_t* slots_dev = nullptr;
        if (!target_hisparse[tl].finish_resolve_slots_single(stream, &slots_dev) || !slots_dev) {
          return LOOM_ERR_CUDA;
        }
        cur_hist_slots_[static_cast<size_t>(i)] = slots_dev;
      }
    }
    *h_hlen = uniform_sparse_topk;
  }

  /* 4. Single async H2D of tokens + positions + hist_len. */
  if (loom_cuda_memcpy_h2d(stream, d_ctrl_.ptr, h_ctrl,
                           static_cast<size_t>(2 * max_q + 1) * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 5. Capture/replay full-drafter CUDA Graph when eligible; else run eager fallback. */
  last_used_cuda_graph_ = false;
  auto& graph_vec = tree_mode ? tree_graphs_ : graphs_;
  const bool graph_eligible = dense_graph_eligible || sparse_graph_eligible;
  if (graph_eligible && static_cast<size_t>(K) < graph_vec.size()) {
    GraphSlot& slot = graph_vec[static_cast<size_t>(K)];
    const bool cache_hit =
        (slot.exec != nullptr) &&
        (slot.stream == stream) &&
        (slot.lowbit_mxfp8 == use_mxfp8_kv) &&
        (slot.target_hidden == d_target_hidden_bf16) &&
        (slot.embed_tokens == d_embed_tokens_bf16) &&
        (slot.lm_head_f32 == d_lm_head_f32) &&
        (slot.lm_head_bf16 == d_lm_head_bf16) &&
        (slot.lm_head_fp8_u8 == lm_head_fp8_u8) &&
        (slot.lm_head_fp8_scales == lm_head_fp8_scales) &&
        (slot.hist_kvc == cur_hist_kvc_) &&
        (slot.hist_kpe == cur_hist_kpe_) &&
        (slot.hist_slots == cur_hist_slots_) &&
        (slot.hist_cap == cur_hist_cap_);

    if (!cache_hit) {
      if (slot.exec) {
        loom_cuda_graph_destroy(slot.exec);
        slot.exec = nullptr;
      }
      if (cfg_.enable_logit_correction && hy4_ops_->struct_size >= LOOM_EXT_HY4_V2_INT4_SIZE &&
          hy4_ops_->int4_g128_gemm_bf16) {
        (void)hy4_ops_->int4_g128_gemm_bf16(stream, nullptr, nullptr, nullptr, 0, 128, 128,
                                            /*emulate_w4a8=*/true, 1.0f, 0.0f, nullptr, nullptr);
      }
      void* new_exec = nullptr;
      const bool captured = runtime::capture_graph_guarded(
          stream,
          [&]() {
            return enqueue_drafter_body(
                stream, K, anchor_pos, d_target_hidden_bf16, d_embed_tokens_bf16,
                d_lm_head_f32, d_lm_head_bf16, lm_head_fp8_u8, lm_head_fp8_scales,
                target_hisparse, sparse_hist_topk_dev, use_mxfp8_kv,
                /*use_dev_hist_len=*/true, &cur_hist_kvc_, &cur_hist_kpe_, &cur_hist_slots_, &cur_hist_cap_,
                tree_mode);
          },
          new_exec);
      if (captured) {
        slot.exec = new_exec;
        slot.stream = stream;
        slot.lowbit_mxfp8 = use_mxfp8_kv;
        slot.target_hidden = d_target_hidden_bf16;
        slot.embed_tokens = d_embed_tokens_bf16;
        slot.lm_head_f32 = d_lm_head_f32;
        slot.lm_head_bf16 = d_lm_head_bf16;
        slot.lm_head_fp8_u8 = lm_head_fp8_u8;
        slot.lm_head_fp8_scales = lm_head_fp8_scales;
        slot.hist_kvc = cur_hist_kvc_;
        slot.hist_kpe = cur_hist_kpe_;
        slot.hist_slots = cur_hist_slots_;
        slot.hist_cap = cur_hist_cap_;
        ++graph_captures_;
      }
    }

    if (slot.exec != nullptr) {
      if (loom_cuda_graph_launch(slot.exec, stream) != 0 ||
          loom_cuda_stream_sync(stream) != 0) {
        return LOOM_ERR_CUDA;
      }
      last_used_cuda_graph_ = true;
      ++graph_replays_;
      return LOOM_OK;
    }
  }

  /* Eager fallback path (LOOM_CUDA_GRAPH=0, mixed dense/sparse, anchor_pos == 0, or null stream). */
  const LoomStatus eager_st = enqueue_drafter_body(
      stream, K, anchor_pos, d_target_hidden_bf16, d_embed_tokens_bf16,
      d_lm_head_f32, d_lm_head_bf16, lm_head_fp8_u8, lm_head_fp8_scales,
      target_hisparse, sparse_hist_topk_dev, use_mxfp8_kv,
      /*use_dev_hist_len=*/false, nullptr, nullptr, nullptr, nullptr,
      tree_mode);
  if (eager_st != LOOM_OK) return eager_st;
  if (loom_cuda_stream_sync(stream) != 0) return LOOM_ERR_CUDA;
  return LOOM_OK;
}

LoomStatus DFly2Drafter::draft_tokens(void* stream,
                                      int32_t anchor_pos,
                                      int32_t anchor_token,
                                      const void* d_target_hidden_bf16,
                                      const void* d_embed_tokens_bf16,
                                      const float* d_lm_head_f32,
                                      std::vector<HiSparseKvPool>& target_hisparse,
                                      const std::vector<const int32_t*>& sparse_hist_topk_dev,
                                      int32_t k_draft,
                                      int32_t* out_draft_tokens,
                                      const void* d_lm_head_bf16,
                                      const void* lm_head_fp8_u8,
                                      const float* lm_head_fp8_scales,
                                      float* out_draft_probs,
                                      int32_t rope_pos_delta) {
  const bool has_lm_fp8 = (lm_head_fp8_u8 != nullptr && lm_head_fp8_scales != nullptr);
  if (!loaded_ || !d_target_hidden_bf16 || !d_embed_tokens_bf16 ||
      (!d_lm_head_f32 && !d_lm_head_bf16 && !has_lm_fp8 && !has_own_lm_head()) || !out_draft_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }
  const int32_t K = std::clamp<int32_t>(k_draft, 1, cfg_.num_speculative_tokens);
  const LoomStatus st = run_draft_pipeline(
      stream, anchor_pos, anchor_token, d_target_hidden_bf16, d_embed_tokens_bf16,
      d_lm_head_f32, d_lm_head_bf16, lm_head_fp8_u8, lm_head_fp8_scales,
      target_hisparse, sparse_hist_topk_dev, K, /*tree_mode=*/false, rope_pos_delta);
  if (st != LOOM_OK) return st;

  std::memcpy(out_draft_tokens, h_draft_tokens_.as<int32_t>(), static_cast<size_t>(K) * sizeof(int32_t));
  if (out_draft_probs) {
    const float* h_probs = reinterpret_cast<const float*>(
        h_draft_tokens_.as<const int32_t>() + cfg_.num_speculative_tokens);
    std::memcpy(out_draft_probs, h_probs, static_cast<size_t>(K) * sizeof(float));
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::draft_tree(void* stream,
                                    int32_t anchor_pos,
                                    int32_t anchor_token,
                                    const void* d_target_hidden_bf16,
                                    const void* d_embed_tokens_bf16,
                                    const float* d_lm_head_f32,
                                    std::vector<HiSparseKvPool>& target_hisparse,
                                    const std::vector<const int32_t*>& sparse_hist_topk_dev,
                                    int32_t k_depth,
                                    DFly2TreeCandidates& out_tree,
                                    const void* d_lm_head_bf16,
                                    const void* lm_head_fp8_u8,
                                    const float* lm_head_fp8_scales,
                                    int32_t rope_pos_delta) {
  if (uses_logit_correction()) return LOOM_ERR_UNSUPPORTED_MODEL;
  const bool has_lm_fp8 = (lm_head_fp8_u8 != nullptr && lm_head_fp8_scales != nullptr);
  if (!loaded_ || !d_target_hidden_bf16 || !d_embed_tokens_bf16 ||
      (!d_lm_head_f32 && !d_lm_head_bf16 && !has_lm_fp8 && !has_own_lm_head())) {
    return LOOM_ERR_INVALID_ARG;
  }
  const int32_t K = std::clamp<int32_t>(k_depth, 1, std::min<int32_t>(cfg_.num_speculative_tokens, 5));
  const LoomStatus st = run_draft_pipeline(
      stream, anchor_pos, anchor_token, d_target_hidden_bf16, d_embed_tokens_bf16,
      d_lm_head_f32, d_lm_head_bf16, lm_head_fp8_u8, lm_head_fp8_scales,
      target_hisparse, sparse_hist_topk_dev, K, /*tree_mode=*/true, rope_pos_delta);
  if (st != LOOM_OK) return st;

  fill_tree_topology(K, out_tree);
  const int32_t* h_ids = h_tree_out_.as<const int32_t>();
  const float* h_prs = reinterpret_cast<const float*>(h_ids + DFly2TreeCandidates::kMaxCands);
  std::memcpy(out_tree.token_ids, h_ids, static_cast<size_t>(out_tree.num_cands) * sizeof(int32_t));
  std::memcpy(out_tree.probs, h_prs, static_cast<size_t>(out_tree.num_cands) * sizeof(float));
  return LOOM_OK;
}

int32_t DFly2Drafter::gemm_linear(void* stream,
                                  const void* a_bf16,
                                  const LinearWeight& w,
                                  int32_t m,
                                  int32_t n,
                                  int32_t k,
                                  void* d_bf16,
                                  float beta) const {
  if (w.is_fp8_block128) {
    if (n != w.fp8.n || k != w.fp8.k) return -1;
    return hy4_ops_->gemm_fp8_block128_bf16(stream, a_bf16, w.fp8.data.ptr, w.fp8.scales.ptr,
                                             nullptr, m, n, k, 1.0f, beta, d_bf16, nullptr);
  }
  if (w.is_fp8) {
    return hy4_ops_->gemm_fp8_w8a16_bf16(stream, a_bf16, w.fp8.data.ptr, static_cast<const float*>(w.fp8.scales.ptr), nullptr, m, n, k, 1.0f, beta, d_bf16, nullptr);
  }
  return loom_cuda_gemm_bf16(stream, a_bf16, w.bf16.ptr, nullptr, m, n, k, 1.0f, beta, d_bf16);
}

int32_t DFly2Drafter::gemm_dual_linear(void* stream,
                                       const void* a_bf16,
                                       const LinearWeight& w1,
                                       int32_t n1,
                                       void* d1_bf16,
                                       const LinearWeight& w2,
                                       int32_t n2,
                                       void* d2_bf16,
                                       int32_t m,
                                       int32_t k,
                                       bool* out_used_mxfp8) const {
  const bool mxfp8_ok = use_mxfp8_decode_ && m >= 1 && m <= 8 && (k & 127) == 0 &&
                        w1.is_fp8 && w2.is_fp8 && d_mxfp8_norm_fp8_.ptr && d_mxfp8_norm_ue_.ptr &&
                        static_cast<size_t>(m) * static_cast<size_t>(k) <= d_mxfp8_norm_fp8_.bytes &&
                        static_cast<size_t>(m) * static_cast<size_t>(k / 32) <= d_mxfp8_norm_ue_.bytes;
  if (out_used_mxfp8) *out_used_mxfp8 = mxfp8_ok;
  if (mxfp8_ok) {
    if (hy4_ops_->quantize_bf16_to_mxfp8(stream, a_bf16, m, k, d_mxfp8_norm_fp8_.ptr, d_mxfp8_norm_ue_.ptr) != 0) {
      return -1;
    }
    return hy4_ops_->gemm_mxfp8_decode_dual_bf16(stream, d_mxfp8_norm_fp8_.ptr, d_mxfp8_norm_ue_.ptr, w1.fp8.data.ptr, static_cast<const float*>(w1.fp8.scales.ptr), n1, d1_bf16, w2.fp8.data.ptr, static_cast<const float*>(w2.fp8.scales.ptr), n2, d2_bf16, m, k);
  }
  if (m >= 1 && m <= 8 && w1.is_fp8 && w2.is_fp8) {
    return hy4_ops_->gemm_fp8_w8a16_dual_bf16(stream, a_bf16, w1.fp8.data.ptr, static_cast<const float*>(w1.fp8.scales.ptr), n1, d1_bf16, w2.fp8.data.ptr, static_cast<const float*>(w2.fp8.scales.ptr), n2, d2_bf16, m, k);
  }
  return (gemm_linear(stream, a_bf16, w1, m, n1, k, d1_bf16) == 0 &&
          gemm_linear(stream, a_bf16, w2, m, n2, k, d2_bf16) == 0)
             ? 0
             : -1;
}

int32_t DFly2Drafter::run_lm_head(void* stream,
                                  const void* d_hidden_bf16,
                                  int32_t m_batch,
                                  const float* d_lm_head_f32,
                                  const void* d_lm_head_bf16,
                                  const void* lm_head_fp8_u8,
                                  const float* lm_head_fp8_scales) const {
  const int32_t D = cfg_.hidden_size;
  if (own_lm_head_.is_fp8_block128) {
    const auto& w = own_lm_head_.fp8;
    return hy4_ops_->gemm_fp8_block128_f32out(stream, d_hidden_bf16, w.data.ptr, w.scales.ptr,
                                               m_batch, cfg_.vocab_size, D, 1.0f, 0.0f,
                                               static_cast<float*>(d_logits_.ptr), nullptr);
  }
  if (own_lm_head_.bf16.ptr) {
    return loom_cuda_gemm_bf16_f32out(stream, d_hidden_bf16, own_lm_head_.bf16.ptr,
                                      m_batch, cfg_.vocab_size, D, 1.0f, 0.0f,
                                      static_cast<float*>(d_logits_.ptr));
  }
  if (lm_head_nvfp4_.ptr && lm_head_nvfp4_sf_.ptr) {
    return hy4_ops_->nvfp4_gemv_f32out(stream, d_hidden_bf16, lm_head_nvfp4_.ptr, lm_head_nvfp4_sf_.ptr, lm_head_nvfp4_scale2_, m_batch, cfg_.vocab_size, D, static_cast<float*>(d_logits_.ptr), d_lm_act_scratch_.ptr);
  }
  if (lm_head_fp8_u8 && lm_head_fp8_scales) {
    return hy4_ops_->gemm_fp8_w8a16_f32out(stream, d_hidden_bf16, lm_head_fp8_u8, lm_head_fp8_scales, m_batch, cfg_.vocab_size, D, 1.0f, 0.0f, static_cast<float*>(d_logits_.ptr), nullptr);
  }
  if (d_lm_head_bf16) {
    return loom_cuda_gemm_bf16_f32out(stream, d_hidden_bf16, d_lm_head_bf16,
                                      m_batch, cfg_.vocab_size, D, 1.0f, 0.0f,
                                      static_cast<float*>(d_logits_.ptr));
  }
  return hy4_ops_->gemm_bf16_f32w_f32out(stream, d_hidden_bf16, d_lm_head_f32, m_batch, cfg_.vocab_size, D, static_cast<float*>(d_logits_.ptr));
}

LoomStatus DFly2Drafter::correct_logits(void* stream, int32_t step, float* logits) const {
  const auto project = [&](const Int4Weight& w, const void* input, float alpha, void* out) {
    return hy4_ops_->int4_g128_gemm_bf16(stream, input, w.packed.ptr, w.scales.ptr,
                                         1, w.n, w.k, /*emulate_w4a8=*/true, alpha, 0.0f, out, nullptr);
  };
  const float scale = static_cast<size_t>(step) < lc_slot_scales_.size() ? lc_slot_scales_[step] : 1.0f;
  const auto& out = lc_out_proj_;
  if (project(lc_gate_proj_, d_cat_.ptr, 1.0f, d_hc_g_.ptr) != 0 ||
      project(lc_up_proj_, d_cat_.ptr, 1.0f, d_hc_u_.ptr) != 0 ||
      loom_cuda_swiglu_bf16(stream, d_hc_g_.ptr, d_hc_u_.ptr, cfg_.logit_correction_intermediate_size,
                            0.0f, d_hc_mid_.ptr) != 0 ||
      project(lc_down_proj_, d_hc_mid_.ptr, scale, d_lc_low_.ptr) != 0 ||
      hy4_ops_->int4_g128_gemm_f32out(stream, d_lc_low_.ptr, out.packed.ptr, out.scales.ptr,
                                      1, out.n, out.k, true, 1.0f, /*beta=*/1.0f, logits, nullptr) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::enqueue_drafter_body(
    void* stream,
    int32_t K,
    int32_t anchor_pos,
    const void* d_target_hidden_bf16,
    const void* d_embed_tokens_bf16,
    const float* d_lm_head_f32,
    const void* d_lm_head_bf16,
    const void* lm_head_fp8_u8,
    const float* lm_head_fp8_scales,
    std::vector<HiSparseKvPool>& target_hisparse,
    const std::vector<const int32_t*>& sparse_hist_topk_dev,
    bool use_mxfp8_kv,
    bool use_dev_hist_len,
    const std::vector<const void*>* dense_hist_kvc,
    const std::vector<const void*>* dense_hist_kpe,
    const std::vector<const int32_t*>* graph_hist_slots,
    const std::vector<int32_t>* dense_hist_cap,
    bool tree_mode) {
  const int32_t Q = query_width_for_k(K);
  const int32_t D = cfg_.hidden_size;
  const int32_t H = cfg_.num_heads;
  const int32_t NOPE = cfg_.qk_nope_dim;
  const int32_t ROPE = cfg_.qk_rope_dim;
  const int32_t QK = NOPE + ROPE;
  const int32_t VDIM = cfg_.v_head_dim;
  const int32_t KV_RANK = cfg_.kv_lora_rank;
  const int32_t INTER = cfg_.intermediate_size;
  const int32_t HC_INTER = cfg_.hc_intermediate_size;
  const float eps = cfg_.rms_norm_eps;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(QK));

  /* 2. Shared target embed_tokens lookup (hc_mult=1) -> d_h_[Q, D]. */
  if (loom_cuda_embed_lookup_ihc(stream, d_embed_tokens_bf16, d_q_tokens_ptr(),
                                 Q, cfg_.vocab_size, D, /*hc_mult=*/1, d_h_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 3. MTP Fusion: h[0] = h[0] + gate * eh_proj(cat(enorm(h[0]), hnorm(target_hidden))). */
  if (loom_cuda_rmsnorm_bf16(stream, d_h_.ptr, mtp_enorm_.ptr, 1, D, eps, d_cat_.ptr) != 0 ||
      loom_cuda_rmsnorm_bf16(stream, d_target_hidden_bf16, mtp_hnorm_.ptr, 1, D, eps,
                             static_cast<uint8_t*>(d_cat_.ptr) + static_cast<size_t>(D) * 2) != 0 ||
      gemm_linear(stream, d_cat_.ptr, mtp_eh_proj_, 1, D, 2 * D, d_fused_.ptr) != 0 ||
      hy4_ops_->gated_residual_add_bf16(stream, d_h_.ptr, mtp_gate_.ptr, d_fused_.ptr, 1, D, d_h_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  const auto fuse_slot = [&](int32_t slot, const Buf& gate) {
    if (!gate.ptr || slot >= Q) return 0;
    auto* h = static_cast<uint16_t*>(d_h_.ptr) + static_cast<size_t>(slot) * D;
    return hy4_ops_->gated_residual_add_bf16(stream, h, gate.ptr, d_fused_.ptr, 1, D, h);
  };
  if (fuse_slot(1, mtp_gate1_) != 0 || fuse_slot(2, mtp_gate2_) != 0) return LOOM_ERR_CUDA;

  const void* q_pe_ptr = static_cast<const uint8_t*>(d_q_.ptr) + static_cast<size_t>(NOPE) * 2;

  /* 4. 5 DFly Decoder Layers (single-stream residual + causal Absorbed Gated MLA + dense SwiGLU MLP). */
  for (int32_t i = 0; i < cfg_.num_layers; ++i) {
    const LayerGpu& lg = layers_[static_cast<size_t>(i)];

    /* 4a. Input RMSNorm + MLA projections (fused dual q_a+kv_a, reuse MXFP8 norm for linear_gate) */
    if (loom_cuda_rmsnorm_bf16(stream, d_h_.ptr, lg.input_layernorm.ptr, Q, D, eps, d_normed_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    bool attn_mxfp8_norm = false;
    if (gemm_dual_linear(stream, d_normed_.ptr,
                         lg.q_a_proj, cfg_.q_lora_rank, d_q_a_.ptr,
                         lg.kv_a_proj, KV_RANK + ROPE, d_kv_a_.ptr,
                         Q, D, &attn_mxfp8_norm) != 0 ||
        loom_cuda_rmsnorm_bf16(stream, d_q_a_.ptr, lg.q_a_layernorm.ptr,
                               Q, cfg_.q_lora_rank, eps, d_q_c_.ptr) != 0 ||
        gemm_linear(stream, d_q_c_.ptr, lg.q_b_proj, Q, H * QK, cfg_.q_lora_rank, d_q_.ptr) != 0 ||
        (use_mxfp8_kv
             ? hy4_ops_->kv_norm_rope_write_mxfp8_devpos(stream, d_kv_a_.ptr, lg.kv_a_layernorm.ptr, d_q_positions_ptr(), /*d_pos0=*/nullptr, Q, KV_RANK, ROPE, /*ring_cap=*/0, eps, cfg_.rope_theta, d_draft_kv_mxfp8_.ptr)
             : hy4_ops_->kv_norm_rope_write_devpos(stream, d_kv_a_.ptr, lg.kv_a_layernorm.ptr, d_q_positions_ptr(), /*d_pos0=*/nullptr, Q, KV_RANK, ROPE, eps, cfg_.rope_theta, d_draft_kv_c_.ptr, d_draft_k_pe_.ptr)) != 0 ||
        hy4_ops_->rope_interleaved_bf16(stream, d_q_.ptr, d_q_positions_ptr(), Q, H, QK, H * QK, NOPE, ROPE, cfg_.rope_theta) != 0 ||
        (lg.kv_b_is_fp8()
             ? hy4_ops_->gemm_strided_batched_fp8_w8a16_bf16(stream, d_q_.ptr, static_cast<int64_t>(H) * QK, QK, lg.w_uk_t_fp8.ptr, static_cast<const float*>(lg.w_uk_t_scales.ptr), Q, KV_RANK, NOPE, H, d_q_abs_.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, nullptr)
             : hy4_ops_->gemm_strided_batched_bf16(stream, d_q_.ptr, static_cast<int64_t>(H) * QK, QK, lg.kv_b_proj.ptr, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, false, Q, KV_RANK, NOPE, H, d_q_abs_.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK)) != 0) {
      return LOOM_ERR_CUDA;
    }

    /* 4b. 2-Segment Causal Absorbed MLA Attention reusing target layer `tl` KV cache + draft block KV */
    const void* hist_kvc = nullptr;
    const void* hist_kpe = nullptr;
    const int32_t* hist_slots = nullptr;
    int32_t hist_len = 0;
    int32_t hist_cap = 0;
    if (use_dev_hist_len) {
      hist_kvc = (*dense_hist_kvc)[static_cast<size_t>(i)];
      hist_kpe = (*dense_hist_kpe)[static_cast<size_t>(i)];
      hist_slots = graph_hist_slots ? (*graph_hist_slots)[static_cast<size_t>(i)] : nullptr;
      hist_cap = (*dense_hist_cap)[static_cast<size_t>(i)];
    } else if (anchor_pos > 0) {
      HiSparseKvPool& hp = target_hisparse[cfg_.target_kv_layers[static_cast<size_t>(i)]];
      const bool dense = !hp.entered_sparse_mode() && anchor_pos <= hp.hisparse_threshold();
      if (!dense) {
        if (static_cast<size_t>(i) >= sparse_hist_topk_dev.size() || !sparse_hist_topk_dev[static_cast<size_t>(i)]) {
          return LOOM_ERR_INVALID_ARG;
        }
        if (!hp.resolve_slots_only(stream, sparse_hist_topk_dev[static_cast<size_t>(i)], &hist_slots)) {
          return LOOM_ERR_CUDA;
        }
      }
      hist_kvc = use_mxfp8_kv ? hp.hot_kv_mxfp8_dev() : hp.hot_kv_c_dev();
      hist_kpe = use_mxfp8_kv ? nullptr : hp.hot_k_pe_dev();
      hist_len = dense ? anchor_pos : hp.topk_width();
      hist_cap = hp.hot_capacity();
    }
    const int32_t dfly_rc = use_mxfp8_kv
        ? loom::runtime::call_desc(hy4_ops_->mla_absorbed_dfly_attn_mxfp8_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs_.ptr, .q_pe_bf16 = q_pe_ptr, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = hist_kvc, .draft_kv_c = d_draft_kv_mxfp8_.ptr, .slots_dev = hist_slots, .kv_len_dev = use_dev_hist_len ? d_hist_len_ptr() : nullptr, .sinks_f32 = static_cast<const float*>(lg.learnable_sink_f32.ptr), .num_q_tokens = Q, .kv_len = use_dev_hist_len ? 0 : hist_len, .capacity = hist_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = attn_scale, .causal_draft = /*causal_draft=*/true, .out_latent_bf16 = d_out_lat_.ptr})
        : (use_dev_hist_len
               ? loom::runtime::call_desc(hy4_ops_->mla_absorbed_dfly_attn_bf16_devlen, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs_.ptr, .q_pe_bf16 = q_pe_ptr, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = hist_kvc, .k_pe_cache = hist_kpe, .draft_kv_c = d_draft_kv_c_.ptr, .draft_k_pe = d_draft_k_pe_.ptr, .slots_dev = hist_slots, .kv_len_dev = d_hist_len_ptr(), .sinks_f32 = static_cast<const float*>(lg.learnable_sink_f32.ptr), .num_q_tokens = Q, .capacity = hist_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = attn_scale, .causal_draft = /*causal_draft=*/true, .out_latent_bf16 = d_out_lat_.ptr})
               : loom::runtime::call_desc(hy4_ops_->mla_absorbed_dfly_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = d_q_abs_.ptr, .q_pe_bf16 = q_pe_ptr, .q_pe_head_stride = QK, .q_pe_token_stride = H * QK, .kv_c_cache = hist_kvc, .k_pe_cache = hist_kpe, .draft_kv_c = d_draft_kv_c_.ptr, .draft_k_pe = d_draft_k_pe_.ptr, .slots_dev = hist_slots, .sinks_f32 = static_cast<const float*>(lg.learnable_sink_f32.ptr), .num_q_tokens = Q, .kv_len = hist_len, .capacity = hist_cap, .num_heads = H, .kv_lora_rank = KV_RANK, .qk_rope_dim = ROPE, .attn_scale = attn_scale, .causal_draft = /*causal_draft=*/true, .out_latent_bf16 = d_out_lat_.ptr}));
    if (dfly_rc != 0) return LOOM_ERR_CUDA;

    /* 4c. Value expansion (FP8 or BF16) + Fused Sigmoid Gate + o_proj (MXFP8 fused) + Residual Add */
    const int32_t vexp_rc = lg.kv_b_is_fp8()
        ? hy4_ops_->gemm_strided_batched_fp8_w8a16_bf16(stream, d_out_lat_.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, lg.w_uv_fp8.ptr, static_cast<const float*>(lg.w_uv_scales.ptr), Q, VDIM, KV_RANK, H, d_attn_out_.ptr, static_cast<int64_t>(H) * VDIM, VDIM, nullptr)
        : hy4_ops_->gemm_strided_batched_bf16(stream, d_out_lat_.ptr, static_cast<int64_t>(H) * KV_RANK, KV_RANK, static_cast<const uint8_t*>(lg.kv_b_proj.ptr) + static_cast<size_t>(NOPE) * KV_RANK * 2, KV_RANK, static_cast<int64_t>(NOPE + VDIM) * KV_RANK, true, Q, VDIM, KV_RANK, H, d_attn_out_.ptr, static_cast<int64_t>(H) * VDIM, VDIM);
    const int32_t lgate_rc =
        (attn_mxfp8_norm && lg.linear_gate.is_fp8)
            ? hy4_ops_->gemm_mxfp8_decode_bf16(stream, d_mxfp8_norm_fp8_.ptr, d_mxfp8_norm_ue_.ptr, lg.linear_gate.fp8.data.ptr, static_cast<const float*>(lg.linear_gate.fp8.scales.ptr), nullptr, Q, H * VDIM, D, 1.0f, 0.0f, d_attn_gate_.ptr)
            : gemm_linear(stream, d_normed_.ptr, lg.linear_gate, Q, H * VDIM, D, d_attn_gate_.ptr);
    if (vexp_rc != 0 || lgate_rc != 0) return LOOM_ERR_CUDA;

    const bool fuse_o_add = (lg.post_proj_norm.ptr == nullptr);
    void* o_dst = fuse_o_add ? d_h_.ptr : d_o_out_.ptr;
    const float o_beta = fuse_o_add ? 1.0f : 0.0f;
    const bool fuse_o_mxfp8 =
        use_mxfp8_decode_ && Q >= 1 && Q <= 8 && lg.o_proj.is_fp8 &&
        ((H * VDIM) & 127) == 0 && d_mxfp8_tmp_fp8_.ptr && d_mxfp8_tmp_ue_.ptr &&
        static_cast<size_t>(Q) * static_cast<size_t>(H * VDIM) <= d_mxfp8_tmp_fp8_.bytes;
    if (fuse_o_mxfp8) {
      if (hy4_ops_->sigmoid_gate_mul_mxfp8(stream, d_attn_out_.ptr, d_attn_gate_.ptr, Q, H * VDIM, d_mxfp8_tmp_fp8_.ptr, d_mxfp8_tmp_ue_.ptr) != 0 ||
          hy4_ops_->gemm_mxfp8_decode_bf16(stream, d_mxfp8_tmp_fp8_.ptr, d_mxfp8_tmp_ue_.ptr, lg.o_proj.fp8.data.ptr, static_cast<const float*>(lg.o_proj.fp8.scales.ptr), nullptr, Q, D, H * VDIM, 1.0f, o_beta, o_dst) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (loom_cuda_sigmoid_gate_mul_bf16(stream, d_attn_out_.ptr, d_attn_gate_.ptr,
                                          static_cast<int64_t>(Q) * H * VDIM) != 0 ||
          gemm_linear(stream, d_attn_out_.ptr, lg.o_proj, Q, D, H * VDIM, o_dst, o_beta) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    if (!fuse_o_add) {
      if (loom_cuda_rmsnorm_bf16(stream, d_o_out_.ptr, lg.post_proj_norm.ptr, Q, D, eps, d_normed_.ptr) != 0 ||
          loom_cuda_add_bf16(stream, d_h_.ptr, d_normed_.ptr, static_cast<int64_t>(Q) * D, d_h_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }

    /* 4d. Dense SwiGLU MLP (NO swiglu clamp, fused dual gate+up, beta=1.0 fused residual add!) */
    if (loom_cuda_rmsnorm_bf16(stream, d_h_.ptr, lg.post_attention_layernorm.ptr, Q, D, eps, d_normed_.ptr) != 0 ||
        gemm_dual_linear(stream, d_normed_.ptr,
                         lg.mlp_gate_proj, INTER, d_mlp_g_.ptr,
                         lg.mlp_up_proj, INTER, d_mlp_u_.ptr,
                         Q, D) != 0 ||
        loom_cuda_swiglu_bf16(stream, d_mlp_g_.ptr, d_mlp_u_.ptr,
                              static_cast<int64_t>(Q) * INTER, /*limit=*/0.0f, d_mlp_mid_.ptr) != 0 ||
        gemm_linear(stream, d_mlp_mid_.ptr, lg.mlp_down_proj, Q, D, INTER, d_h_.ptr, /*beta=*/1.0f) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 5. Final DFly RMSNorm -> d_h_final_[Q, D] */
  if (loom_cuda_rmsnorm_bf16(stream, d_h_.ptr, final_norm_.ptr, Q, D, eps, d_h_final_.ptr) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 6. Only logit correction can project all slots before the first token is sampled. */
  const int32_t slot_offset = cfg_.sample_from_anchor ? 0 : 1;
  const auto* h_base = static_cast<const uint16_t*>(d_h_final_.ptr) + static_cast<size_t>(slot_offset) * D;
  if (cfg_.enable_logit_correction &&
      run_lm_head(stream, h_base, K, d_lm_head_f32, d_lm_head_bf16, lm_head_fp8_u8, lm_head_fp8_scales) != 0) {
    return LOOM_ERR_CUDA;
  }

  auto run_step = [&](int32_t step_idx, int32_t m_batch, const int32_t* d_prev_ids,
                      int32_t topk, int32_t* d_out_ids, float* d_out_probs) -> LoomStatus {
    const auto* h_step = h_base + static_cast<size_t>(step_idx) * D;
    if (loom_cuda_embed_lookup_ihc(stream, d_embed_tokens_bf16, d_prev_ids,
                                   m_batch, cfg_.vocab_size, D, /*hc_mult=*/1, d_prev_emb_.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (m_batch == 1) {
      if (loom_cuda_rmsnorm_bf16(stream, h_step, hc_hidden_norm_.ptr, 1, D, eps, d_cat_.ptr) != 0 ||
          loom_cuda_rmsnorm_bf16(stream, d_prev_emb_.ptr, hc_embed_norm_.ptr, 1, D, eps,
                                 static_cast<uint8_t*>(d_cat_.ptr) + static_cast<size_t>(D) * 2) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (loom_cuda_rmsnorm_bf16(stream, h_step, hc_hidden_norm_.ptr, 1, D, eps, d_hc_hnorm_.ptr) != 0 ||
          loom_cuda_rmsnorm_bf16(stream, d_prev_emb_.ptr, hc_embed_norm_.ptr, m_batch, D, eps,
                                 d_prev_emb_norm_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      for (int32_t r = 0; r < m_batch; ++r) {
        uint8_t* cat_row = static_cast<uint8_t*>(d_cat_.ptr) + static_cast<size_t>(r) * (2ULL * D) * 2;
        const uint8_t* emb_row = static_cast<const uint8_t*>(d_prev_emb_norm_.ptr) + static_cast<size_t>(r) * D * 2;
        if (loom_cuda_memcpy_d2d(stream, cat_row, d_hc_hnorm_.ptr, static_cast<size_t>(D) * 2) != 0 ||
            loom_cuda_memcpy_d2d(stream, cat_row + static_cast<size_t>(D) * 2, emb_row,
                                 static_cast<size_t>(D) * 2) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    auto* logits = static_cast<float*>(d_logits_.ptr);
    if (cfg_.enable_logit_correction) {
      logits += static_cast<size_t>(step_idx) * cfg_.vocab_size;
      if (correct_logits(stream, step_idx, logits) != LOOM_OK) return LOOM_ERR_CUDA;
    } else {
      if (gemm_dual_linear(stream, d_cat_.ptr, hc_gate_proj_, HC_INTER, d_hc_g_.ptr,
                           hc_up_proj_, HC_INTER, d_hc_u_.ptr, m_batch, 2 * D) != 0 ||
          loom_cuda_swiglu_bf16(stream, d_hc_g_.ptr, d_hc_u_.ptr,
                                static_cast<int64_t>(m_batch) * HC_INTER, /*limit=*/0.0f, d_hc_mid_.ptr) != 0 ||
          gemm_linear(stream, d_hc_mid_.ptr, hc_down_proj_, m_batch, D, HC_INTER, d_hc_delta_.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      for (int32_t r = 0; r < m_batch; ++r) {
        const uint8_t* d_row = static_cast<const uint8_t*>(d_hc_delta_.ptr) + static_cast<size_t>(r) * D * 2;
        uint8_t* c_row = static_cast<uint8_t*>(d_corrected_.ptr) + static_cast<size_t>(r) * D * 2;
        if (loom_cuda_add_bf16(stream, h_step, d_row, D, c_row) != 0) return LOOM_ERR_CUDA;
      }
      if (run_lm_head(stream, d_corrected_.ptr, m_batch, d_lm_head_f32, d_lm_head_bf16,
                      lm_head_fp8_u8, lm_head_fp8_scales) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (topk > 0) {
      return hy4_ops_->topk_prob_f32(stream, logits, m_batch, cfg_.vocab_size, topk, d_out_ids, d_out_probs) == 0
                 ? LOOM_OK : LOOM_ERR_CUDA;
    }
    if (has_confidence_head()) {
      const void* hidden = cfg_.enable_logit_correction ? h_step : d_corrected_.ptr;
      const int32_t rank = cfg_.confidence_head_with_lc ? cfg_.logit_correction_rank : 0;
      if (hy4_ops_->dfly_confidence_sigmoid_bf16(stream, hidden, rank ? d_lc_low_.ptr : nullptr,
                                                 conf_proj_w_.ptr, conf_proj_b_.ptr, D, rank, d_out_probs) != 0 ||
          loom_cuda_argmax_f32(stream, logits, 1, cfg_.vocab_size, d_out_ids) != 0) return LOOM_ERR_CUDA;
      return LOOM_OK;
    }
    return loom_cuda_argmax_prob_f32(stream, logits, 1, cfg_.vocab_size, d_out_ids, d_out_probs) == 0
               ? LOOM_OK : LOOM_ERR_CUDA;
  };

  if (tree_mode) {
    int32_t* d_tree_ids = static_cast<int32_t*>(d_tree_out_.ptr);
    float* d_tree_probs = reinterpret_cast<float*>(d_tree_ids + DFly2TreeCandidates::kMaxCands);
    if (run_step(0, 1, d_q_tokens_ptr(), 3, d_tree_ids + 0, d_tree_probs + 0) != LOOM_OK) return LOOM_ERR_CUDA;
    if (K >= 2 && run_step(1, 3, d_tree_ids + 0, 2, d_tree_ids + 3, d_tree_probs + 3) != LOOM_OK) return LOOM_ERR_CUDA;
    if (K >= 3 && run_step(2, 3, d_tree_ids + 3, 2, d_tree_ids + 9, d_tree_probs + 9) != LOOM_OK) return LOOM_ERR_CUDA;
    if (K >= 4) {
      auto* d_sp = static_cast<int32_t*>(d_tree_step_prev_.ptr);
      if (loom_cuda_memcpy_d2d(stream, d_sp + 0, d_tree_ids + 9, sizeof(int32_t)) != 0 ||
          loom_cuda_memcpy_d2d(stream, d_sp + 1, d_tree_ids + 13, sizeof(int32_t)) != 0 ||
          run_step(3, 2, d_sp, 2, d_tree_ids + 15, d_tree_probs + 15) != LOOM_OK) {
        return LOOM_ERR_CUDA;
      }
    }
    if (K >= 5 && run_step(4, 1, d_tree_ids + 15, 2, d_tree_ids + 19, d_tree_probs + 19) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
    if (loom_cuda_memcpy_d2h(stream, h_tree_out_.as<void>(), d_tree_out_.ptr,
                             static_cast<size_t>(DFly2TreeCandidates::kMaxCands) *
                                 (sizeof(int32_t) + sizeof(float))) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }

  const int32_t* d_prev_tok = d_q_tokens_ptr();
  for (int32_t step = 0; step < K; ++step) {
    int32_t* d_dst_tok = static_cast<int32_t*>(d_draft_tokens_.ptr) + step;
    float* d_dst_prob = reinterpret_cast<float*>(
        static_cast<int32_t*>(d_draft_tokens_.ptr) + cfg_.num_speculative_tokens) + step;
    if (run_step(step, 1, d_prev_tok, /*topk=*/0, d_dst_tok, d_dst_prob) != LOOM_OK) return LOOM_ERR_CUDA;
    d_prev_tok = d_dst_tok;
  }
  if (loom_cuda_memcpy_d2h(stream, h_draft_tokens_.as<void>(), d_draft_tokens_.ptr,
                           static_cast<size_t>(cfg_.num_speculative_tokens) * (sizeof(int32_t) + sizeof(float))) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

void DFly2Drafter::invalidate_graphs() {
  for (auto& g : graphs_) {
    if (g.exec) loom_cuda_graph_destroy(g.exec);
    g = GraphSlot{};
  }
  for (auto& g : tree_graphs_) {
    if (g.exec) loom_cuda_graph_destroy(g.exec);
    g = GraphSlot{};
  }
}

void DFly2Drafter::destroy_graphs() {
  invalidate_graphs();
  graphs_.clear();
  tree_graphs_.clear();
}

bool DFly2Drafter::alloc_buf(Buf& b, size_t bytes) {
  free_buf(b);
  if (bytes == 0) return true;
  if (loom_cuda_malloc(&b.ptr, bytes) != 0) {
    b.ptr = nullptr;
    b.bytes = 0;
    return false;
  }
  b.bytes = bytes;
  vram_bytes_ += bytes;
  if (vram_tracker_) *vram_tracker_ += bytes;
  return true;
}

void DFly2Drafter::free_buf(Buf& b) {
  if (b.ptr) {
    loom_cuda_free(b.ptr);
    if (vram_bytes_ >= b.bytes) vram_bytes_ -= b.bytes;
    if (vram_tracker_ && *vram_tracker_ >= b.bytes) *vram_tracker_ -= b.bytes;
    b.ptr = nullptr;
    b.bytes = 0;
  }
}

bool DFly2Drafter::alloc_host_buf(HostBuf& hb, size_t bytes) {
  free_host_buf(hb);
  if (bytes == 0) return true;
  if (loom_cuda_host_alloc(&hb.pinned, bytes) == 0 && hb.pinned) {
    return true;
  }
  hb.pinned = nullptr;
  hb.fallback.resize(bytes);
  return true;
}

void DFly2Drafter::free_host_buf(HostBuf& hb) {
  if (hb.pinned) {
    loom_cuda_host_free(hb.pinned);
    hb.pinned = nullptr;
  }
  hb.fallback.clear();
}

void DFly2Drafter::free_linear_weight(LinearWeight& w) {
  free_buf(w.bf16);
  free_buf(w.fp8.data);
  free_buf(w.fp8.scales);
  w.fp8.n = 0;
  w.fp8.k = 0;
  w.is_fp8 = false;
  w.is_fp8_block128 = false;
}

void DFly2Drafter::free_int4_weight(Int4Weight& w) {
  free_buf(w.packed);
  free_buf(w.scales);
  w.n = w.k = 0;
}

LoomStatus DFly2Drafter::upload_int4_weight(const SafetensorsLoader& loader,
                                            const std::string& prefix, Int4Weight& dst) {
  const auto* packed = loader.find_tensor(prefix + ".weight_packed");
  const auto* scales = loader.find_tensor(prefix + ".weight_scale");
  if (!packed || packed->dtype != SafetensorDType::kI32 || packed->shape.size() != 2 ||
      packed->shape[0] <= 0 || packed->shape[0] > INT32_MAX ||
      packed->shape[1] <= 0 || packed->shape[1] > INT32_MAX / 8) return LOOM_ERR_IO;

  const int32_t n = static_cast<int32_t>(packed->shape[0]);
  const int32_t k = static_cast<int32_t>(packed->shape[1]) * 8;
  if (k % 128 || !scales || scales->dtype != SafetensorDType::kBF16 ||
      scales->shape != std::vector<int64_t>{n, k / 128}) return LOOM_ERR_IO;

  if (const auto* shape = loader.find_tensor(prefix + ".weight_shape")) {
    if (!loader.matches_weight_shape(*shape, n, k)) return LOOM_ERR_IO;
  }
  LoomStatus st = upload_tensor(loader, packed->name, dst.packed);
  if (st != LOOM_OK) return st;
  if ((st = upload_tensor(loader, scales->name, dst.scales)) != LOOM_OK) return st;
  dst.n = n;
  dst.k = k;
  return LOOM_OK;
}

LoomStatus DFly2Drafter::load_logit_correction(const SafetensorsLoader& loader) {
  if (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE ||
      !hy4_ops_->int4_g128_gemm_bf16 || !hy4_ops_->int4_g128_gemm_f32out) {
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  /* Pre-warm fixed small-M W4A8 activation scratch outside any CUDA Graph capture! */
  if (hy4_ops_->int4_g128_gemm_bf16(nullptr, nullptr, nullptr, nullptr, 0, 128, 128,
                                    /*emulate_w4a8=*/true, 1.0f, 0.0f, nullptr, nullptr) != 0) {
    return LOOM_ERR_OOM_VRAM;
  }
  const std::string p = "model.dfly_layers.logit_correction.";
  const int32_t D = cfg_.hidden_size;
  for (const auto& [suffix, dst] : {std::pair{"hidden_norm.weight", &hc_hidden_norm_},
                                    std::pair{"embed_norm.weight", &hc_embed_norm_}}) {
    const auto* norm = loader.find_tensor(p + suffix);
    if (!norm || norm->dtype != SafetensorDType::kBF16 || norm->shape != std::vector<int64_t>{D}) {
      return LOOM_ERR_IO;
    }
    const LoomStatus st = upload_tensor(loader, norm->name, *dst);
    if (st != LOOM_OK) return st;
  }
  LoomStatus st;
  if ((st = upload_int4_weight(loader, p + "gate_proj", lc_gate_proj_)) != LOOM_OK ||
      (st = upload_int4_weight(loader, p + "up_proj", lc_up_proj_)) != LOOM_OK ||
      (st = upload_int4_weight(loader, p + "down_proj", lc_down_proj_)) != LOOM_OK ||
      (st = upload_int4_weight(loader, p + "out_proj", lc_out_proj_)) != LOOM_OK) return st;

  auto& inter = cfg_.logit_correction_intermediate_size;
  auto& rank = cfg_.logit_correction_rank;
  if (!inter) inter = lc_gate_proj_.n;
  if (!rank) rank = lc_down_proj_.n;
  if (lc_gate_proj_.n != inter || lc_gate_proj_.k != 2 * D ||
      lc_up_proj_.n != inter || lc_up_proj_.k != 2 * D ||
      lc_down_proj_.n != rank || lc_down_proj_.k != inter ||
      lc_out_proj_.n != cfg_.vocab_size || lc_out_proj_.k != rank) return LOOM_ERR_IO;

  const int32_t slots = cfg_.logit_correction_num_slots;
  if (slots > 0 && cfg_.num_speculative_tokens > slots) return LOOM_ERR_INVALID_ARG;
  const auto* scale = loader.find_tensor(p + "slot_scale");
  if (!scale) {
    lc_slot_scales_.assign(slots > 0 ? slots : cfg_.num_speculative_tokens, 1.0f);
    return LOOM_OK;
  }
  const auto* data = static_cast<const uint8_t*>(loader.tensor_mmap_ptr(scale->name));
  if (!data || scale->shape.size() != 1 || scale->shape[0] <= 0 ||
      scale->shape[0] < cfg_.num_speculative_tokens ||
      (scale->dtype != SafetensorDType::kF32 && scale->dtype != SafetensorDType::kBF16) ||
      (slots > 0 && scale->shape[0] != slots)) return LOOM_ERR_IO;
  lc_slot_scales_.resize(scale->shape[0]);
  if (scale->dtype == SafetensorDType::kF32) {
    std::memcpy(lc_slot_scales_.data(), data, scale->nbytes);
  } else {
    for (size_t i = 0; i < lc_slot_scales_.size(); ++i) {
      uint16_t v;
      std::memcpy(&v, data + i * sizeof(v), sizeof(v));
      lc_slot_scales_[i] = runtime::bf16_to_f32_host(v);
    }
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::load_heads(const SafetensorsLoader& loader, StagingGuard& staging) {
  const auto* lm = loader.find_tensor("model.dfly_layers.lm_head.weight");
  const int32_t D = cfg_.hidden_size;
  if (cfg_.has_own_lm_head || lm) {
    if (!lm || (lm->dtype != SafetensorDType::kBF16 && lm->dtype != SafetensorDType::kF8_E4M3)) return LOOM_ERR_IO;
    const LoomStatus st = upload_linear_weight(loader, lm->name, own_lm_head_, staging, false, cfg_.vocab_size, D);
    if (st != LOOM_OK) return st;
    cfg_.has_own_lm_head = true;
  }

  const auto* w = loader.find_tensor("model.dfly_layers.confidence_head.proj.weight");
  if (!cfg_.enable_confidence_head) return LOOM_OK;
  if (!w) return LOOM_ERR_IO;
  if (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE || !hy4_ops_->dfly_confidence_sigmoid_bf16) {
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  if (w->dtype != SafetensorDType::kBF16 || w->shape.size() != 2 || w->shape[0] != 1) return LOOM_ERR_IO;
  const int32_t rank = cfg_.enable_logit_correction ? cfg_.logit_correction_rank : 0;
  if (rank > 0 && w->shape[1] == static_cast<int64_t>(D) + rank) cfg_.confidence_head_with_lc = true;
  if ((cfg_.confidence_head_with_lc && rank == 0) ||
      w->shape[1] != static_cast<int64_t>(D) + (cfg_.confidence_head_with_lc ? rank : 0)) return LOOM_ERR_IO;
  const LoomStatus st = upload_tensor(loader, w->name, conf_proj_w_);
  if (st != LOOM_OK) return st;
  if (const auto* bias = loader.find_tensor("model.dfly_layers.confidence_head.proj.bias")) {
    if (bias->dtype != SafetensorDType::kBF16 || bias->shape != std::vector<int64_t>{1}) return LOOM_ERR_IO;
    return upload_tensor(loader, bias->name, conf_proj_b_);
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::upload_linear_weight(const SafetensorsLoader& loader,
                                              const std::string& name,
                                              LinearWeight& dst,
                                              StagingGuard& staging,
                                              bool use_fp8,
                                              int32_t expected_n,
                                              int32_t expected_k) {
  free_linear_weight(dst);
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][DFly2] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->shape.size() != 2 || meta->shape[0] != expected_n || meta->shape[1] != expected_k) {
    const std::string got_shape = format_tensor_shape(meta->shape);
    std::fprintf(stderr, "[Loom][DFly2] Shape mismatch for %s: got %s, expected [%d, %d]\n",
                 name.c_str(), got_shape.c_str(), expected_n, expected_k);
    return LOOM_ERR_IO;
  }
  if (meta->dtype == SafetensorDType::kF8_E4M3) {
    if (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE ||
        !hy4_ops_->gemm_fp8_block128_bf16 || !hy4_ops_->gemm_fp8_block128_f32out) {
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    const int64_t sn = (static_cast<int64_t>(expected_n) + 127) / 128;
    const int64_t sk = (static_cast<int64_t>(expected_k) + 127) / 128;
    const auto* scale = loader.find_tensor(name + "_scale");
    if (!scale) scale = loader.find_tensor(name + "_scale_inv");
    if (!scale || scale->shape != std::vector<int64_t>{sn, sk}) {
      return LOOM_ERR_IO;
    }
    LoomStatus st = upload_tensor(loader, name, dst.fp8.data);
    if (st != LOOM_OK) return st;
    if (scale->dtype == SafetensorDType::kBF16) {
      if ((st = upload_tensor(loader, scale->name, dst.fp8.scales)) != LOOM_OK) return st;
    } else if (scale->dtype == SafetensorDType::kF32) {
      const auto* raw = static_cast<const uint8_t*>(loader.tensor_mmap_ptr(scale->name));
      if (!raw) return LOOM_ERR_IO;
      std::vector<uint16_t> converted(sn * sk);
      for (size_t i = 0; i < converted.size(); ++i) {
        float v;
        std::memcpy(&v, raw + i * sizeof(v), sizeof(v));
        converted[i] = runtime::f32_to_bf16_rn_host(v);
      }
      if (!alloc_buf(dst.fp8.scales, converted.size() * 2)) return LOOM_ERR_OOM_VRAM;
      if (loom_cuda_memcpy_h2d(nullptr, dst.fp8.scales.ptr, converted.data(), dst.fp8.scales.bytes) != 0 ||
          loom_cuda_stream_sync(nullptr) != 0) return LOOM_ERR_CUDA;
    } else {
      return LOOM_ERR_IO;
    }
    dst.fp8.n = expected_n;
    dst.fp8.k = expected_k;
    dst.is_fp8_block128 = true;
    dst.is_fp8 = false;
    return LOOM_OK;
  }
  if (!meta->is_bf16_matrix()) {
    std::fprintf(stderr, "[Loom][DFly2] Expected BF16 matrix for %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (use_fp8) {
    const int32_t n = expected_n;
    const int32_t k = expected_k;
    const size_t bf16_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * 2ULL;
    if (!staging.ensure(bf16_bytes) ||
        !alloc_buf(dst.fp8.data, static_cast<size_t>(n) * static_cast<size_t>(k)) ||
        !alloc_buf(dst.fp8.scales, static_cast<size_t>(n) * sizeof(float))) {
      free_linear_weight(dst);
      return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(nullptr, staging.ptr, ptr, bf16_bytes) != 0 ||
        hy4_ops_->quantize_bf16_to_fp8_rowwise(nullptr, staging.ptr, n, k, dst.fp8.data.ptr, static_cast<float*>(dst.fp8.scales.ptr)) != 0) {
      free_linear_weight(dst);
      return LOOM_ERR_CUDA;
    }
    dst.fp8.n = n;
    dst.fp8.k = k;
    dst.is_fp8 = true;
    return LOOM_OK;
  }
  dst.is_fp8 = false;
  return upload_tensor(loader, name, dst.bf16);
}

LoomStatus DFly2Drafter::upload_kv_b_proj(const SafetensorsLoader& loader,
                                          const std::string& name,
                                          int32_t num_heads,
                                          int32_t qk_nope_dim,
                                          int32_t v_head_dim,
                                          int32_t kv_rank,
                                          LayerGpu& dst,
                                          StagingGuard& staging,
                                          bool quantize_fp8) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][DFly2] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  const int64_t expected_rows =
      static_cast<int64_t>(num_heads) * (static_cast<int64_t>(qk_nope_dim) + static_cast<int64_t>(v_head_dim));
  const int64_t expected_cols = static_cast<int64_t>(kv_rank);
  if (!meta->is_bf16_matrix() || meta->shape[0] != expected_rows || meta->shape[1] != expected_cols) {
    const std::string got_shape = format_tensor_shape(meta->shape);
    std::fprintf(stderr,
                 "[Loom][DFly2] Invalid BF16 KV projection %s: got dtype=%u shape=%s, expected 2D BF16 [%lld, %lld]\n",
                 name.c_str(), static_cast<unsigned>(meta->dtype), got_shape.c_str(),
                 static_cast<long long>(expected_rows), static_cast<long long>(expected_cols));
    return LOOM_ERR_IO;
  }
  const bool can_fp8 = quantize_fp8 &&
                       ((qk_nope_dim & 15) == 0) && ((kv_rank & 15) == 0);
  if (!can_fp8) {
    return upload_tensor(loader, name, dst.kv_b_proj);
  }
  const auto* src = static_cast<const uint16_t*>(ptr);
  const size_t head_stride = static_cast<size_t>(qk_nope_dim + v_head_dim) * static_cast<size_t>(kv_rank);

  auto upload_fp8_block = [&](const uint16_t* h_src, int32_t rows, int32_t cols, Buf& fp8_dst, Buf& sc_dst) -> bool {
    const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return staging.ensure(elems * sizeof(uint16_t)) && alloc_buf(fp8_dst, elems) &&
           alloc_buf(sc_dst, static_cast<size_t>(rows) * sizeof(float)) &&
           loom_cuda_memcpy_h2d(nullptr, staging.ptr, h_src, elems * sizeof(uint16_t)) == 0 &&
           hy4_ops_->quantize_bf16_to_fp8_rowwise(nullptr, staging.ptr, rows, cols, fp8_dst.ptr, static_cast<float*>(sc_dst.ptr)) == 0 &&
           loom_cuda_stream_sync(nullptr) == 0;
  };
  /* 1. W_uk^T [H, KV_RANK, NOPE] -> row-wise FP8 E4M3 */
  std::vector<uint16_t> h_uk_t(static_cast<size_t>(num_heads) * static_cast<size_t>(kv_rank) * static_cast<size_t>(qk_nope_dim));
  for (int32_t h = 0; h < num_heads; ++h) {
    const uint16_t* s_h = src + static_cast<size_t>(h) * head_stride;
    uint16_t* d_h = h_uk_t.data() + static_cast<size_t>(h) * kv_rank * qk_nope_dim;
    for (int32_t r = 0; r < qk_nope_dim; ++r) {
      const uint16_t* s_row = s_h + static_cast<size_t>(r) * kv_rank;
      for (int32_t c = 0; c < kv_rank; ++c) d_h[static_cast<size_t>(c) * qk_nope_dim + r] = s_row[c];
    }
  }
  /* 2. W_uv [H, VDIM, KV_RANK] -> row-wise FP8 E4M3 */
  const size_t uv_h = static_cast<size_t>(v_head_dim) * static_cast<size_t>(kv_rank);
  std::vector<uint16_t> h_uv(static_cast<size_t>(num_heads) * uv_h);
  for (int32_t h = 0; h < num_heads; ++h) {
    std::memcpy(h_uv.data() + static_cast<size_t>(h) * uv_h,
                src + static_cast<size_t>(h) * head_stride + static_cast<size_t>(qk_nope_dim) * kv_rank,
                uv_h * sizeof(uint16_t));
  }
  if (!upload_fp8_block(h_uk_t.data(), num_heads * kv_rank, qk_nope_dim, dst.w_uk_t_fp8, dst.w_uk_t_scales) ||
      !upload_fp8_block(h_uv.data(), num_heads * v_head_dim, kv_rank, dst.w_uv_fp8, dst.w_uv_scales)) {
    for (Buf* b : {&dst.w_uk_t_fp8, &dst.w_uk_t_scales, &dst.w_uv_fp8, &dst.w_uv_scales}) free_buf(*b);
    return upload_tensor(loader, name, dst.kv_b_proj);
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::upload_bf16_1d(const SafetensorsLoader& loader,
                                        const std::string& name,
                                        Buf& dst,
                                        int32_t expected_len,
                                        bool required) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][DFly2] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->dtype != SafetensorDType::kBF16 || meta->shape.size() != 1 || meta->shape[0] != expected_len) {
    const std::string got_shape = format_tensor_shape(meta->shape);
    std::fprintf(stderr,
                 "[Loom][DFly2] Invalid 1D BF16 tensor %s: got dtype=%u shape=%s, expected 1D BF16 [%d]\n",
                 name.c_str(), static_cast<unsigned>(meta->dtype), got_shape.c_str(), expected_len);
    return LOOM_ERR_IO;
  }
  if (!alloc_buf(dst, static_cast<size_t>(meta->nbytes))) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (loom_cuda_memcpy_h2d(nullptr, dst.ptr, ptr, static_cast<size_t>(meta->nbytes)) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::upload_tensor(const SafetensorsLoader& loader,
                                       const std::string& name,
                                       Buf& dst,
                                       bool required) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][DFly2] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (!alloc_buf(dst, static_cast<size_t>(meta->nbytes))) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (loom_cuda_memcpy_h2d(nullptr, dst.ptr, ptr, static_cast<size_t>(meta->nbytes)) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus DFly2Drafter::upload_sink_f32(const SafetensorsLoader& loader,
                                         const std::string& name,
                                         Buf& dst,
                                         int32_t expected_heads) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][DFly2] Missing required sink tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->shape.size() != 1 || meta->shape[0] != expected_heads) {
    const std::string got_shape = format_tensor_shape(meta->shape);
    std::fprintf(stderr, "[Loom][DFly2] Invalid sink shape for %s: got %s, expected [%d]\n",
                 name.c_str(), got_shape.c_str(), expected_heads);
    return LOOM_ERR_IO;
  }
  if (meta->dtype == SafetensorDType::kF32) {
    if (!alloc_buf(dst, static_cast<size_t>(meta->nbytes))) return LOOM_ERR_OOM_VRAM;
    return (loom_cuda_memcpy_h2d(nullptr, dst.ptr, ptr, static_cast<size_t>(meta->nbytes)) == 0)
               ? LOOM_OK
               : LOOM_ERR_CUDA;
  }
  if (meta->dtype == SafetensorDType::kBF16) {
    const size_t n = static_cast<size_t>(meta->nbytes / 2);
    const auto* src = static_cast<const uint16_t*>(ptr);
    std::vector<float> f32(n);
    for (size_t i = 0; i < n; ++i) f32[i] = runtime::bf16_to_f32_host(src[i]);
    if (!alloc_buf(dst, n * sizeof(float))) return LOOM_ERR_OOM_VRAM;
    return (loom_cuda_memcpy_h2d(nullptr, dst.ptr, f32.data(), n * sizeof(float)) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
  }
  std::fprintf(stderr, "[Loom][DFly2] Unsupported sink dtype for %s\n", name.c_str());
  return LOOM_ERR_IO;
}

void DFly2Drafter::clear_layers() {
  for (auto& lg : layers_) {
    for (LinearWeight* w : {&lg.q_a_proj, &lg.q_b_proj, &lg.kv_a_proj, &lg.linear_gate, &lg.o_proj,
                            &lg.mlp_gate_proj, &lg.mlp_up_proj, &lg.mlp_down_proj}) {
      free_linear_weight(*w);
    }
    for (Buf* b : {&lg.input_layernorm, &lg.q_a_layernorm, &lg.kv_a_layernorm, &lg.kv_b_proj,
                   &lg.w_uk_t_fp8, &lg.w_uk_t_scales, &lg.w_uv_fp8, &lg.w_uv_scales,
                   &lg.learnable_sink_f32, &lg.post_proj_norm, &lg.post_attention_layernorm}) {
      free_buf(*b);
    }
  }
  layers_.clear();
}

}  // namespace loom::blocks
