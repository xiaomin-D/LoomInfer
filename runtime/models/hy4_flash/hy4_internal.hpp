#ifndef LOOM_MODELS_HY4_FLASH_INTERNAL_HPP
#define LOOM_MODELS_HY4_FLASH_INTERNAL_HPP

#include "engram/engram_hash.hpp"
#include "engram/engram_prefetcher.hpp"
#include "execution/moe_executor.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom_cpu_ops.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"
#include "memory/expert_cache.hpp"
#include "memory/hisparse_kv.hpp"
#include "memory/kv_prefix_cache.hpp"
#include "memory/pal.hpp"
#include "memory/radix_cache.hpp"
#include "memory/shuttle_pager.hpp"
#include "models/model.hpp"
#include "runtime/env_util.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "runtime/tuning_config.hpp"
#include "sampling/sampler.hpp"
#include "speculative/dfly2_drafter.hpp"
#include "speculative/spec_controller.hpp"
#include "vision/hy4_vision_encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace loom {

using runtime::DenseLinearWeight;
using runtime::DevBuf;
using runtime::KvBProjWeight;
using runtime::MappedHostBuf;
using runtime::Nvfp4GpuWeight;
using runtime::PinnedHostBuf;

struct CompressedIndexerGpuWeights {
  bool present = false;
  int32_t num_heads = 16;
  int32_t head_dim = 128;
  int32_t ratio = 4;
  DevBuf token_key_proj;   /* BF16 [128, 3072] */
  DevBuf token_key_norm;   /* BF16 [128] */
  DevBuf key_val_proj;     /* F32 [128, 128] */
  DevBuf key_gate_proj;    /* F32 [128, 128] */
  DevBuf intra_group_ape;  /* F32 [4, 128] */
  DevBuf key_norm;         /* BF16 [128] */
  DevBuf query_proj;       /* BF16 [2048, 1024] */
  DevBuf head_weight_proj; /* BF16 [16, 3072] */

  blocks::CompressedIndexerWeightsView view() const {
    blocks::CompressedIndexerWeightsView v{};
    v.token_key_proj = token_key_proj.ptr;
    v.token_key_norm = token_key_norm.ptr;
    v.key_val_proj = static_cast<const float*>(key_val_proj.ptr);
    v.key_gate_proj = static_cast<const float*>(key_gate_proj.ptr);
    v.intra_group_ape = static_cast<const float*>(intra_group_ape.ptr);
    v.key_norm = key_norm.ptr;
    v.query_proj = query_proj.ptr;
    v.head_weight_proj = head_weight_proj.ptr;
    v.num_heads = num_heads;
    v.head_dim = head_dim;
    v.ratio = ratio;
    return v;
  }
};

struct IhcPreGpuWeights {
  DevBuf hc_fn;    /* F32 [2*hc, hc*D] */
  DevBuf hc_scale; /* F32 [2] */
  DevBuf hc_base;  /* F32 [2*hc] */
};

struct EngramGpuWeights {
  bool present = false;
  const blocks::EngramShardView* host_view = nullptr;
  const blocks::EngramLayerHashConfig* hash_cfg = nullptr;
  DevBuf lookup_norm;            /* BF16 [16, 96] */
  DenseLinearWeight proj_weight; /* BF16 or FP8 [5*3072, 1536] */
  DevBuf proj_bias;              /* BF16 [5*3072] */
  DevBuf key_norm;               /* BF16 [4, 3072] */
  DevBuf query_norm;             /* BF16 [4, 3072] */
  DevBuf hc_scales;              /* BF16 [4, 3072] */
  DevBuf pre_gamma;              /* BF16 [3072] */
};

struct Hy4LayerGpu {
  uint32_t layer_idx = 0;
  bool is_swa = false;
  bool is_dense_mlp = false;
  int32_t num_heads = 32;
  int32_t qk_nope_dim = 192;
  int32_t qk_rope_dim = 64;
  int32_t v_head_dim = 256;
  int32_t sliding_window = 0;
  float rope_theta = 10000000.0f;

  EngramGpuWeights engram{};

  IhcPreGpuWeights hc_attn{};
  IhcPreGpuWeights hc_mlp{};
  DevBuf input_layernorm;
  DevBuf post_attention_layernorm;

  /* Absorbed Gated MLA weights */
  DenseLinearWeight q_a_proj;
  DevBuf q_a_layernorm;
  DenseLinearWeight q_b_proj;
  DenseLinearWeight kv_a_proj;
  DevBuf kv_a_layernorm;
  KvBProjWeight kv_b_proj;
  DevBuf learnable_sink;
  DenseLinearWeight linear_gate;
  DenseLinearWeight o_proj;
  DevBuf post_proj_norm;
  CompressedIndexerGpuWeights indexer{};

  /* Dense MLP (Layer 0): NVFP4 (Hy4.0) or BF16/FP8 DenseLinearWeight (Hy4.1) */
  Nvfp4GpuWeight dense_gate{};
  Nvfp4GpuWeight dense_up{};
  Nvfp4GpuWeight dense_down{};
  DenseLinearWeight dense_gate_lin{};
  DenseLinearWeight dense_up_lin{};
  DenseLinearWeight dense_down_lin{};
  DevBuf post_fc2_norm;

  /* LatentMoE (Layers 1..41) */
  DevBuf router_weight;               /* BF16 [512, 3072] */
  DevBuf router_bias;                 /* F32 [512] */
  DenseLinearWeight routed_down_proj; /* BF16/FP8 [1536, 3072] */
  DenseLinearWeight routed_up_proj;   /* BF16/FP8 [3072, 1536] */
  Nvfp4GpuWeight shared_gate{};
  Nvfp4GpuWeight shared_up{};
  Nvfp4GpuWeight shared_down{};
  DenseLinearWeight shared_gate_lin{};
  DenseLinearWeight shared_up_lin{};
  DenseLinearWeight shared_down_lin{};
  DevBuf combine_output_norm;
};

struct Hy4Config {
  uint32_t num_hidden_layers = 42;
  int32_t hidden_size = 3072;
  int32_t vocab_size = 120832;
  int32_t intermediate_size = 13824;
  int32_t moe_intermediate_size = 1536;
  int32_t routed_expert_hidden_size = 1536;
  int32_t n_routed_experts = 512;
  int32_t n_shared_experts = 1;
  int32_t num_experts_per_tok = 16;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 3.998f;
  float swiglu_limit = 10.0f;
  float rms_norm_eps = 1e-5f;
  int32_t hc_mult = 4;
  float hc_magnitude = 2.0f;
  float hc_eps = 1e-6f;
  int32_t q_lora_rank = 1024;
  int32_t kv_lora_rank = 512;
  int32_t num_attention_heads = 32;
  int32_t qk_nope_head_dim = 192;
  int32_t qk_rope_head_dim = 64;
  int32_t v_head_dim = 256;
  int32_t swa_num_attention_heads = 64;
  int32_t swa_qk_nope_head_dim = 192;
  int32_t swa_qk_rope_head_dim = 64;
  int32_t swa_v_head_dim = 256;
  int32_t sliding_window = 512;
  float rope_theta_swa = 10000.0f;
  float rope_theta_dsa = 10000000.0f;
  bool sandwich_norm = true;
  bool dsa_skip_attn_post_norm = false;

  int32_t engram_max_ngram_size = 3;
  int32_t engram_n_head_per_ngram = 8;
  int32_t engram_n_embed_per_ngram = 768;
  int32_t engram_pad_id = 120002;
  uint64_t engram_seed = 0;
  std::vector<uint32_t> engram_layer_ids;
  std::vector<std::vector<int64_t>> engram_layer_primes;

  /* Compressed Indexer (DSA layers) */
  int32_t compressed_indexer_compress_ratio = 4;
  int32_t compressed_indexer_num_attention_heads = 16;
  int32_t compressed_indexer_head_dim = 128;
  int32_t compressed_indexer_group_topk = 512;
  int32_t compressed_indexer_candidate_topk = 2048;

  /* DFly2 checkpoint-native speculative decoding config */
  int32_t dfly_num_hidden_layers = 0;
  int32_t dfly_num_speculative_tokens = 5;
  int32_t dfly_mask_token_id = 120009;
  bool dfly_enable_hidden_correction = true;
  bool dfly_enable_logit_correction = false;
  int32_t dfly_logit_correction_rank = 0;
  int32_t dfly_logit_correction_intermediate_size = 0;
  int32_t dfly_logit_correction_num_slots = 0;
  int32_t dfly_block_size = 0;
  bool dfly_sample_from_anchor = false;
  bool dfly_has_own_lm_head = false;
  bool dfly_use_mtp_fuse012 = false;
  bool dfly_enable_confidence_head = false;
  bool dfly_confidence_head_with_lc = false;
  int32_t dfly_intermediate_size = 0;
  std::string dfly_method;
  std::vector<uint32_t> dfly_target_kv_layers;
  std::vector<uint32_t> dfly_target_index_layers;

  std::vector<bool> is_swa_layer;
  std::vector<bool> is_dense_mlp_layer;

  /* Native multimodal vision + Interleaved 3D MRoPE config */
  vision::Hy4VisionConfig vision_cfg{};
  bool has_vision = false;
  int32_t mrope_section[3] = {12, 10, 10};
  bool mrope_interleaved = true;

  LoomStatus validate_routed_experts(const blocks::SafetensorsLoader& loader,
                                     uint32_t active_layers = 0) const {
    const uint32_t layer_cap =
        (active_layers > 0 && active_layers < num_hidden_layers) ? active_layers : num_hidden_layers;
    const auto& sources = loader.expert_l3_sources();
    if (!sources.empty()) {
      const auto format = loader.stats().expert_quant_format;
      if (format != blocks::ExpertQuantFormat::kNvfp4 && format != blocks::ExpertQuantFormat::kInt4G128) {
        std::fprintf(stderr, "[Loom][Hy4Flash] Routed experts require NVFP4 or INT4-g128 (got format %u)\n",
                     static_cast<unsigned>(format));
        return LOOM_ERR_UNSUPPORTED_MODEL;
      }
      // Both tiers retain these descriptors. The loader already checked gate/up/down consistency.
      for (const auto& ex : sources) {
        if (ex.layer_id < layer_cap &&
            (n_routed_experts <= 0 || ex.expert_id >= static_cast<uint32_t>(n_routed_experts))) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] Routed expert L%u E%u exceeds configured n_routed_experts=%d\n",
                       ex.layer_id, ex.expert_id, n_routed_experts);
          return LOOM_ERR_IO;
        }
        if (ex.gate_proj.in_features != routed_expert_hidden_size ||
            ex.gate_proj.out_features != moe_intermediate_size) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] Routed expert L%u E%u shape mismatch: got [%d, %d], expected [%d, %d]\n",
                       ex.layer_id, ex.expert_id, ex.gate_proj.out_features, ex.gate_proj.in_features,
                       moe_intermediate_size, routed_expert_hidden_size);
          return LOOM_ERR_IO;
        }
      }
    }
    for (uint32_t l = 0; l < layer_cap; ++l) {
      const bool dense = (l < is_dense_mlp_layer.size()) ? is_dense_mlp_layer[l] : false;
      if (dense) continue;
      if (n_routed_experts <= 0) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] Invalid n_routed_experts=%d for active MoE layer %u (active_layers=%u)\n",
                     n_routed_experts, l, layer_cap);
        return LOOM_ERR_IO;
      }
      for (int32_t e = 0; e < n_routed_experts; ++e) {
        if (!loader.find_expert_l3_source(l, static_cast<uint32_t>(e))) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] Missing routed expert L%u E%d "
                       "(active_layers=%u, n_routed_experts=%d)\n",
                       l, e, layer_cap, n_routed_experts);
          return LOOM_ERR_IO;
        }
      }
    }
    return LOOM_OK;
  }

  LoomStatus validate_mlp_triplet(uint32_t layer_idx,
                                  const Nvfp4GpuWeight& gate_nv,
                                  const Nvfp4GpuWeight& up_nv,
                                  const Nvfp4GpuWeight& down_nv,
                                  const DenseLinearWeight& gate_lin,
                                  const DenseLinearWeight& up_lin,
                                  const DenseLinearWeight& down_lin,
                                  int32_t exp_i,
                                  const char* block_label) const {
    const int32_t max_inter = (intermediate_size > moe_intermediate_size) ? intermediate_size : moe_intermediate_size;
    const bool gate_is_nvfp4 = (gate_nv.weight.ptr != nullptr);
    const bool up_is_nvfp4 = (up_nv.weight.ptr != nullptr);
    const bool down_is_nvfp4 = (down_nv.weight.ptr != nullptr);
    if (up_is_nvfp4 != gate_is_nvfp4 || down_is_nvfp4 != gate_is_nvfp4) {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] Layer %u %s mixed projection formats (gate=%s, up=%s, down=%s)\n",
                   layer_idx, block_label,
                   gate_is_nvfp4 ? "NVFP4" : "dense",
                   up_is_nvfp4 ? "NVFP4" : "dense",
                   down_is_nvfp4 ? "NVFP4" : "dense");
      return LOOM_ERR_IO;
    }
    const int32_t gn = gate_is_nvfp4 ? gate_nv.out_n : gate_lin.out_n;
    const int32_t gk = gate_is_nvfp4 ? gate_nv.in_k : gate_lin.in_k;
    const int32_t un = gate_is_nvfp4 ? up_nv.out_n : up_lin.out_n;
    const int32_t uk = gate_is_nvfp4 ? up_nv.in_k : up_lin.in_k;
    const int32_t dn = gate_is_nvfp4 ? down_nv.out_n : down_lin.out_n;
    const int32_t dk = gate_is_nvfp4 ? down_nv.in_k : down_lin.in_k;
    const int32_t want_i = (exp_i >= 0) ? exp_i : gn;
    if (want_i <= 0 || want_i > max_inter) {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] Layer %u %s.gate_proj intermediate dim out of range: got %d, expected in [1, %d]\n",
                   layer_idx, block_label, want_i, max_inter);
      return LOOM_ERR_IO;
    }
    auto check_proj = [&](int32_t got_n, int32_t got_k, int32_t en, int32_t ek, const char* suffix) -> LoomStatus {
      if (got_n != en || got_k != ek) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] Layer %u %s.%s shape mismatch: got [%d, %d], expected [%d, %d]\n",
                     layer_idx, block_label, suffix, got_n, got_k, en, ek);
        return LOOM_ERR_IO;
      }
      return LOOM_OK;
    };
    LoomStatus cst = LOOM_OK;
    if ((cst = check_proj(gn, gk, want_i, hidden_size, "gate_proj")) != LOOM_OK ||
        (cst = check_proj(un, uk, want_i, hidden_size, "up_proj")) != LOOM_OK ||
        (cst = check_proj(dn, dk, hidden_size, want_i, "down_proj")) != LOOM_OK) {
      return cst;
    }
    return LOOM_OK;
  }
};

struct LayerGraphEntry {
  runtime::GraphExec graph;
  void* residual_ptr = nullptr;
  void* kv_c_ptr = nullptr;
  void* k_pe_ptr = nullptr;
  void* d_pos_ptr = nullptr;
  void* d_ctrl_ptr = nullptr;
  void* mapped_pkt_ptr = nullptr;
  void* mapped_flag_ptr = nullptr;
  uint32_t graph_flags = 0u;
  void reset() {
    graph.reset();
    residual_ptr = nullptr;
    kv_c_ptr = nullptr;
    k_pe_ptr = nullptr;
    d_pos_ptr = nullptr;
    d_ctrl_ptr = nullptr;
    mapped_pkt_ptr = nullptr;
    mapped_flag_ptr = nullptr;
    graph_flags = 0u;
  }
  bool valid_for(void* res, void* kvc, void* kpe, void* pos, void* ctrl,
                 void* mpkt = nullptr, void* mflag = nullptr, uint32_t flags = 0u) const {
    return graph.exec != nullptr && residual_ptr == res && kv_c_ptr == kvc && k_pe_ptr == kpe &&
           d_pos_ptr == pos && d_ctrl_ptr == ctrl &&
           mapped_pkt_ptr == mpkt && mapped_flag_ptr == mflag && graph_flags == flags;
  }
};

struct SeqState {
  uint64_t rng_seed = 0;
  std::vector<int32_t> token_history;
  int32_t kv_len = 0;
  int32_t swa_kv_cap = 0;
  int32_t swa_ring_cap = 0;                     /* >0 in MXFP8 ring buffer mode */
  std::vector<DevBuf> swa_kv_c;                 /* Legacy BF16 SWA: [swa_kv_cap, kv_lora_rank] BF16 */
  std::vector<DevBuf> swa_k_pe;                 /* Legacy BF16 SWA: [swa_kv_cap, qk_rope_dim] BF16 */
  std::vector<DevBuf> swa_kv_mxfp8;             /* OCP MXFP8 SWA Ring: [swa_ring_cap, 608B] fixed O(1) VRAM */
  std::vector<blocks::HiSparseKvPool> hisparse; /* DSA layers only: Host Pinned KV + Fixed O(1) GPU Hot KV */
  DevBuf last_target_hidden;                    /* [D] BF16 post-model.norm(hc_head(residual)) for DFly2 */
  bool has_last_target_hidden = false;
  std::vector<DevBuf> dfly_hist_topk;           /* [dfly_num_layers] of [topk_width] I32 for long-ctx DFly2 */
  bool dfly_hist_topk_valid = false;
  std::vector<LayerGraphEntry> layer_graphs[9];
  void clear_graphs() {
    for (int t = 0; t < 9; ++t) {
      for (auto& e : layer_graphs[t]) e.reset();
      layer_graphs[t].clear();
    }
  }
  int32_t dyn_draft_k = 0;
  int32_t last_req_k = 0;
  float ema_accept_len = 0.0f;
  uint32_t cached_prefix_blocks = 0;
  uint32_t swa_valid_from_block = 0;
  bool corrupt = false;

  /* Per-sequence multimodal visual spans & 3D MRoPE coordinate geometry.
   * Heavy `embeddings_bf16` host buffers are released as soon as prefill advances past each span,
   * while the lightweight 4-int span metadata stays for exact MRoPE & straddling IndexPool groups. */
  struct VisionSpan {
    int32_t token_offset = 0;
    int32_t num_tokens = 0;
    int32_t grid_rows = 0;
    int32_t grid_cols = 0;
    std::vector<uint16_t> embeddings_bf16;
  };
  std::vector<VisionSpan> vision_spans;
  int32_t mrope_position_delta = 0;

  bool has_vision() const { return !vision_spans.empty(); }

  void mrope_pos_for(int32_t pos, int32_t out_pos3[3]) const {
    int32_t shift = 0;
    for (const auto& sp : vision_spans) {
      if (pos < sp.token_offset) {
        const int32_t p = pos + shift;
        out_pos3[0] = p;
        out_pos3[1] = p;
        out_pos3[2] = p;
        return;
      }
      if (pos < sp.token_offset + sp.num_tokens) {
        const int32_t base = sp.token_offset + shift;
        const int32_t rel = pos - sp.token_offset;
        out_pos3[0] = base;
        out_pos3[1] = base + (rel / sp.grid_cols);
        out_pos3[2] = base + (rel % sp.grid_cols);
        return;
      }
      shift += std::max(sp.grid_rows, sp.grid_cols) - sp.num_tokens;
    }
    const int32_t p = pos + shift;
    out_pos3[0] = p;
    out_pos3[1] = p;
    out_pos3[2] = p;
  }

  void release_consumed_vision_embeddings() {
    for (auto& sp : vision_spans) {
      if (!sp.embeddings_bf16.empty() && kv_len >= sp.token_offset + sp.num_tokens) {
        sp.embeddings_bf16.clear();
        sp.embeddings_bf16.shrink_to_fit();
      }
    }
  }
};

struct UnifiedForwardSlice {
  SeqState* seq = nullptr;
  int32_t tok_off = 0;
  int32_t num_toks = 0;
  int32_t pos0 = 0;
  int32_t emit_tok_off = 0;
  int32_t emit_cnt = 0;
  int32_t head_off = 0;
  int32_t dfly_topk_captured_layers = 0;
};

struct ForwardScratch {
  int32_t cap_t = 0;
  int32_t head_cap_t = 0;
  int32_t moe_cap_rows = 0;
  size_t moe_cap_sf_bytes = 0;
  size_t idx_scores_cap = 0;
  int32_t sparse_prefill_kv_cap = 0;

  DevBuf d_sparse_prefill_kv_c;
  DevBuf d_sparse_prefill_k_pe;
  DevBuf d_sparse_prefill_kv_mxfp8;

  DevBuf d_token_ids;
  DevBuf d_positions;
  DevBuf d_rope_positions;
  DevBuf d_mrope_positions;
  DevBuf d_step_pos_kvlen;
  std::vector<DevBuf> d_tree_idx_tok_k;
  DevBuf d_residual;
  DevBuf d_residual_tmp;
  DevBuf d_hidden;
  DevBuf d_normed;
  DevBuf d_post_gates;

  /* Engram scratch */
  DevBuf d_eng_fp8;
  DevBuf d_eng_scale;
  DevBuf d_eng_lmask;
  DevBuf d_eng_tlive;
  DevBuf d_eng_fp8_mapped[4];
  DevBuf d_eng_scale_mapped[4];
  DevBuf d_eng_lmask_mapped[4];
  DevBuf d_eng_tlive_mapped[4];
  DevBuf d_eng_norm;
  DevBuf d_eng_proj;

  /* Attention + Compressed Indexer scratch */
  DevBuf d_q_a;
  DevBuf d_q_c;
  DevBuf d_q;
  DevBuf d_kv_a;
  DevBuf d_new_kv_c;
  DevBuf d_new_k_pe;
  DevBuf d_new_kv_mxfp8;
  DevBuf d_q_abs;
  DevBuf d_out_lat;
  DevBuf d_attn_out;
  DevBuf d_attn_gate;
  DevBuf d_o_out;
  DevBuf d_idx_tok_k;
  DevBuf d_idx_tok_k_norm;
  DevBuf d_idx_raw_groups;
  DevBuf d_idx_grp_pos;
  DevBuf d_idx_q;
  DevBuf d_idx_hw;
  DevBuf d_idx_topk_log;
  DevBuf d_idx_scores;

  /* MLP / Heterogeneous MoE scratch */
  DevBuf d_mlp_g;
  DevBuf d_mlp_u;
  DevBuf d_mlp_mid;
  DevBuf d_nvfp4_q;
  DevBuf d_nvfp4_sf;
  DevBuf d_router_logits;
  DevBuf d_topk_ids;
  DevBuf d_topk_weights;
  DevBuf d_x_lat;
  DevBuf d_dec_router_pkt;
  DevBuf d_dec_router_pkt_mapped;
  DevBuf d_router_flag_mapped;
  PinnedHostBuf h_dec_router_pkt;
  size_t dec_pkt_wts_off = 0;
  size_t dec_pkt_next_ids_off = 0;
  size_t dec_pkt_xlat_off = 0;
  DevBuf d_routed_lat_f32;
  DevBuf d_routed_lat_f64;
  DevBuf d_cpu_lat_f64;
  DevBuf d_cpu_lat_f64_mapped[2];
  DevBuf d_routed_lat_bf16;
  DevBuf d_shared_out;
  DevBuf d_mlp_out;

  /* Grouped GPU Expert scratch */
  DevBuf d_moe_row_to_tok[2];
  DevBuf d_moe_row_weights[2];
  DevBuf d_moe_x;
  DevBuf d_moe_g;
  DevBuf d_moe_u;
  DevBuf d_moe_mid;
  DevBuf d_moe_down;
  DevBuf d_moe_q;
  DevBuf d_moe_sf;
  DevBuf d_moe_x_scales;
  DevBuf d_moe_mid_scales;

  /* Final head + MXFP8 decode scratch */
  DevBuf d_head_out;
  DevBuf d_mxfp8_norm_fp8;
  DevBuf d_mxfp8_norm_ue;
  DevBuf d_mxfp8_tmp_fp8;
  DevBuf d_mxfp8_tmp_ue;
  DevBuf d_final_norm;
  DevBuf d_logits;
  DevBuf d_next_tok;
  DevBuf d_next_tok_mapped;
  DevBuf d_head_flag_mapped;
  DevBuf d_sample_topk_ids;
  DevBuf d_sample_topk_vals;
  DevBuf d_fp8_dequant;
  std::vector<DevBuf> d_dfly_step_topk;
  std::vector<uint8_t> dfly_step_topk_captured;
  int32_t dfly_step_topk_rows = 0;

  /* Reusable host buffers */
  std::vector<int32_t> h_buckets;
  std::vector<uint8_t> h_eng_fp8;
  std::vector<uint16_t> h_eng_bf16;
  std::vector<uint16_t> h_eng_scale;
  std::vector<uint8_t> h_eng_lmask;
  std::vector<uint8_t> h_eng_tlive;
  PinnedHostBuf h_x_lat;
  PinnedHostBuf h_topk_ids;
  PinnedHostBuf h_topk_weights;
  PinnedHostBuf h_routed_lat_f32;
  PinnedHostBuf h_gpu_row_to_tok[2];
  PinnedHostBuf h_gpu_row_weights[2];
  PinnedHostBuf h_next_tok;
  PinnedHostBuf h_logits;
  PinnedHostBuf h_sample_topk_ids;
  PinnedHostBuf h_sample_topk_vals;
  PinnedHostBuf h_step_tokens;
  PinnedHostBuf h_step_positions;
  PinnedHostBuf h_step_rope_positions;
  PinnedHostBuf h_step_mrope_positions;
  PinnedHostBuf h_step_pos_kvlen;
  PinnedHostBuf h_kv_pred_topk;
};

struct StepProfile {
  double engram_ms = 0.0;
  double attn_enq_ms = 0.0;
  double router_enq_ms = 0.0;
  double d2h_wait_ms = 0.0;
  double part_ms = 0.0;
  double gpu_moe_enq_ms = 0.0;
  double int4_launch_ms = 0.0;
  double dualbus_prestage_ms = 0.0;
  double query_ms = 0.0;
  double lookahead_ms = 0.0;
  double cpu_wave1_wait_ms = 0.0;
  double l3_wait_ms = 0.0;
  uint32_t cpu_l2 = 0, gpu_l2 = 0, l3 = 0, int4_groups = 0;
  uint32_t graph_builds = 0, graph_launches = 0, aux_layers = 0;
  double cpu_prep_ms = 0.0;
  double cpu_moe_ms = 0.0;
  double cpu_red_h2d_ms = 0.0;
  double post_enq_ms = 0.0;
  double head_sync_ms = 0.0;
  uint32_t uniq_hits = 0;
  uint32_t uniq_misses = 0;
  uint32_t assign_hits = 0;
  uint32_t assign_misses = 0;
};

struct AuxGraphJoinGuard {
  void* aux = nullptr;
  void* main = nullptr;
  void* ev_join = nullptr;
  bool active = false;
  ~AuxGraphJoinGuard() noexcept {
    if (active && aux && main && ev_join) {
      (void)loom_cuda_event_record(ev_join, aux);
      (void)loom_cuda_stream_wait_event(main, ev_join);
    }
  }
  LoomStatus join() {
    if (!active) return LOOM_OK;
    active = false;
    if (loom_cuda_event_record(ev_join, aux) != 0 ||
        loom_cuda_stream_wait_event(main, ev_join) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
};

struct LayerLeaseGuard {
  memory::ShuttlePager* vm = nullptr;
  memory::LayerLease lease{};
  void* stream = nullptr;
  ~LayerLeaseGuard() noexcept {
    if (vm) vm->release_layer(lease, stream);
  }
};

struct L2PinGuard {
  memory::ShuttlePager* vm = nullptr;
  void* sync_stream = nullptr;
  ~L2PinGuard() noexcept {
    if (vm) {
      if (sync_stream) (void)loom_cuda_stream_sync(sync_stream);
      vm->unpin_layer_experts();
    }
  }
};

struct TokenAssign {
  int32_t tok;
  float weight;
};

struct SmallAssignVec {
  TokenAssign inline_buf[8];
  uint32_t inline_n = 0;
  std::vector<TokenAssign> heap;

  void push_back(const TokenAssign& a) {
    if (heap.empty() && inline_n < 8u) {
      inline_buf[inline_n++] = a;
    } else {
      if (heap.empty()) {
        heap.reserve(16);
        for (uint32_t i = 0; i < inline_n; ++i) heap.push_back(inline_buf[i]);
        inline_n = 0;
      }
      heap.push_back(a);
    }
  }
  void clear() noexcept {
    inline_n = 0u;
    heap.clear();
  }
  size_t size() const { return heap.empty() ? static_cast<size_t>(inline_n) : heap.size(); }
  const TokenAssign& operator[](size_t i) const { return heap.empty() ? inline_buf[i] : heap[i]; }
  const TokenAssign* begin() const { return heap.empty() ? inline_buf : heap.data(); }
  const TokenAssign* end() const { return begin() + size(); }
};

struct GroupedExpert {
  int32_t eid = 0;
  bool is_hit = false;
  bool is_la_transient = false;
  blocks::GpuExpertView gpu_view{};
  SmallAssignVec assigns;
};

struct GroupedPack {
  std::vector<blocks::GpuExpertView> views;
  std::vector<int32_t> offsets;
  std::vector<int32_t> row_to_tok;
  std::vector<float> row_weights;

  void reset(size_t reserve_g = 0, bool seed_zero = true) {
    views.clear();
    offsets.clear();
    row_to_tok.clear();
    row_weights.clear();
    if (reserve_g > 0) {
      views.reserve(reserve_g);
      offsets.reserve(reserve_g + 1);
    }
    if (seed_zero) offsets.push_back(0);
  }
  int32_t append(const blocks::GpuExpertView& view, const SmallAssignVec& assigns) {
    views.push_back(view);
    for (const auto& a : assigns) {
      row_to_tok.push_back(a.tok);
      row_weights.push_back(a.weight);
    }
    const int32_t cur = static_cast<int32_t>(row_to_tok.size());
    offsets.push_back(cur);
    return cur;
  }
};

/*
 * Modular Tencent Hy4-Flash-NVFP4 (HYV4FlashForConditionalGeneration) model engine.
 * Pure C++20 with ZERO CUDA/CUTLASS headers (strict compile firewall via loom_device_ops.h + loom_cpu_ops.h).
 */
class Hy4FlashModel final : public ILoomModel {
 public:
  ~Hy4FlashModel() override;

  void set_cpu_pool(LoomCpuPoolHandle pool) override { cpu_pool_ = pool; }

  LoomStatus load(const LoomEngineConfig& cfg) override;

  LoomModelCapabilities capabilities() const override { return caps_; }
  uint64_t host_pinned_bytes() const override {
    return shuttle_.expert_l2_pinned_bytes() + host_kv_used_bytes_ + embed_tokens_mapped_.bytes;
  }
  uint64_t vram_used_bytes() const override { return vram_used_bytes_; }

  void fill_telemetry(LoomTelemetrySnapshot& out) const override;

  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t* prefix_block_hashes,
                             uint32_t num_prefix_blocks,
                             uint32_t* out_matched_prefix_tokens) override;

  void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) override;
  bool has_sequence(uint64_t seq_id) const override { return seqs_.find(seq_id) != seqs_.end(); }
  bool sequence_is_at_start(uint64_t seq_id) const override {
    auto it = seqs_.find(seq_id);
    return it != seqs_.end() && it->second.kv_len == 0;
  }

  LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                           const LoomSamplingParams& sampling,
                           int32_t* out_first_tokens) override;

  LoomStatus decode_verify(const LoomDecodeBatchDesc& batch,
                           LoomStepOutput* out_tokens) override;

  LoomStatus step_unified(const LoomUnifiedBatchDesc& batch,
                          LoomStepOutput* out_tokens) override;

  LoomVisionConfig vision_config() const override;
  LoomStatus set_sequence_images(uint64_t seq_id,
                                 const LoomImageInput* images,
                                 uint32_t num_images) override;

 private:
  /* hy4_init.cpp */
  LoomStatus parse_config_json(const std::string& model_dir);
  LoomStatus init_engram_hasher();

  /* hy4_weights.cpp */
  LoomStatus upload_tensor(const std::string& name, DevBuf& dst, bool required = true);
  LoomStatus upload_nvfp4_proj(const std::string& prefix, Nvfp4GpuWeight& dst);
  LoomStatus upload_mlp_proj(const std::string& prefix,
                             Nvfp4GpuWeight& nvfp4_dst,
                             DenseLinearWeight& lin_dst,
                             DevBuf& tmp_stage);
  LoomStatus upload_stacked_bf16(const std::vector<std::string>& names, DevBuf& dst);
  LoomStatus upload_dense_linear(const std::string& name, DenseLinearWeight& dst, DevBuf& tmp_stage);
  LoomStatus upload_stacked_dense_linear(const std::vector<std::string>& names,
                                         int32_t rows_per_matrix,
                                         int32_t common_k,
                                         DenseLinearWeight& dst,
                                         DevBuf& tmp_stage);
  LoomStatus upload_kv_b_proj(const std::string& name,
                              int32_t num_heads,
                              int32_t qk_nope_dim,
                              int32_t v_head_dim,
                              int32_t kv_rank,
                              KvBProjWeight& dst,
                              DevBuf& tmp_stage);
  LoomStatus upload_lm_head(DevBuf& tmp_stage);
  void bind_layer_blob(uint32_t layer_id, void* l1_base);
  LoomStatus upload_backbone_weights(bool reserve_for_dfly = true);

  /* hy4_ops.cpp */
  const void* embed_tokens_dev() const {
    return embed_tokens_mapped_.dev_ptr ? embed_tokens_mapped_.dev_ptr : embed_tokens_.ptr;
  }
  bool can_use_dec_router_pkt(int32_t T) const {
    return (T > 0 && T <= 8 && scratch_.d_dec_router_pkt.ptr != nullptr &&
            scratch_.h_dec_router_pkt.pinned != nullptr);
  }
  void* router_ids_dev(int32_t T) const {
    return can_use_dec_router_pkt(T) ? scratch_.d_dec_router_pkt.ptr : scratch_.d_topk_ids.ptr;
  }
  void* router_wts_dev(int32_t T) const {
    return can_use_dec_router_pkt(T)
               ? (static_cast<uint8_t*>(scratch_.d_dec_router_pkt.ptr) + scratch_.dec_pkt_wts_off)
               : scratch_.d_topk_weights.ptr;
  }
  void* router_next_ids_dev(int32_t T) const {
    return can_use_dec_router_pkt(T)
               ? (static_cast<uint8_t*>(scratch_.d_dec_router_pkt.ptr) + scratch_.dec_pkt_next_ids_off)
               : nullptr;
  }
  void* router_xlat_dev(int32_t T) const {
    return can_use_dec_router_pkt(T)
               ? (static_cast<uint8_t*>(scratch_.d_dec_router_pkt.ptr) + scratch_.dec_pkt_xlat_off)
               : scratch_.d_x_lat.ptr;
  }
  size_t dec_router_pkt_bytes(int32_t T) const {
    return scratch_.dec_pkt_xlat_off +
           static_cast<size_t>(T) * static_cast<size_t>(cfg_.routed_expert_hidden_size) * 2ULL;
  }

  LoomStatus ensure_seq_kv(SeqState& seq, int32_t needed_len, int32_t chunk_t = 1024);
  LoomStatus ensure_moe_gpu_scratch(int32_t rows, size_t need_sf_bytes);
  LoomStatus ensure_head_scratch(int32_t M_head);
  LoomStatus ensure_scratch(int32_t T);
  uint64_t vision_scratch_vram_bytes(int32_t cap) const;
  bool alloc_vision_scratch_buffers(int32_t cap);
  LoomStatus ensure_vision_scratch();
  void invalidate_all_seq_graphs() {
    for (auto& kv : seqs_) kv.second.clear_graphs();
    for (int t = 0; t < 9; ++t) {
      for (auto& e : model_dsa_pre_graphs_[t]) e.reset();
      for (auto& e : model_dsa_post_graphs_[t]) e.reset();
      for (auto& e : recycled_swa_graphs_[t]) e.reset();
      model_dsa_pre_graphs_[t].clear();
      model_dsa_post_graphs_[t].clear();
      recycled_swa_graphs_[t].clear();
    }
  }
  void adopt_recycled_swa_ring(SeqState& seq) {
    if (use_lowbit_kv_ && cfg_.sliding_window > 0 && seq.swa_kv_mxfp8.empty() && !recycled_swa_kv_mxfp8_.empty()) {
      seq.swa_kv_mxfp8 = std::move(recycled_swa_kv_mxfp8_);
      recycled_swa_kv_mxfp8_.clear();
      seq.swa_ring_cap = recycled_swa_ring_cap_;
      seq.swa_kv_cap = recycled_swa_ring_cap_;
      recycled_swa_ring_cap_ = 0;
      for (int t = 0; t < 9; ++t) {
        seq.layer_graphs[t] = std::move(recycled_swa_graphs_[t]);
        recycled_swa_graphs_[t].clear();
      }
    }
  }
  void release_recycled_swa_ring() {
    for (int t = 0; t < 9; ++t) recycled_swa_graphs_[t].clear();
    recycled_swa_kv_mxfp8_.clear();
    recycled_swa_ring_cap_ = 0;
  }
  LoomStatus ensure_sparse_prefill_kv_buf(int32_t new_kv, const blocks::HiSparseKvPool& hpool);
  LoomStatus save_seq_dfly_state(SeqState& seq, int32_t source_head_row, int32_t source_topk_row);

  LoomStatus run_dense_linear(void* stream,
                              const void* a_bf16,
                              const DenseLinearWeight& w,
                              const void* bias_opt,
                              int32_t m,
                              int32_t n,
                              int32_t k,
                              float alpha,
                              float beta,
                              void* d_bf16);
  LoomStatus run_dual_q_kv_a_proj(void* stream,
                                  const void* d_normed,
                                  const Hy4LayerGpu& lg,
                                  int32_t T,
                                  int32_t q_rank,
                                  int32_t kv_dim,
                                  int32_t D,
                                  void* d_q_a,
                                  void* d_kv_a);
  LoomStatus run_kv_b_q_abs(void* stream,
                            const void* d_q_ptr,
                            const Hy4LayerGpu& lg,
                            int32_t T,
                            void* d_q_abs_ptr);
  LoomStatus run_kv_b_v_exp(void* stream,
                            const void* d_out_lat_ptr,
                            const Hy4LayerGpu& lg,
                            int32_t T,
                            void* d_attn_out_ptr);
  LoomStatus run_nvfp4_linear_gpu(void* stream,
                                  const void* x_bf16,
                                  int32_t m,
                                  const Nvfp4GpuWeight& w,
                                  void* out_bf16);
  LoomStatus run_nvfp4_mlp_gpu(void* stream,
                               const void* x_bf16,
                               int32_t m,
                               const Nvfp4GpuWeight& gate,
                               const Nvfp4GpuWeight& up,
                               const Nvfp4GpuWeight& down,
                               float swiglu_limit,
                               void* out_bf16);
  LoomStatus run_mlp_gpu(void* stream,
                         const void* x_bf16,
                         int32_t m,
                         const Nvfp4GpuWeight& gate_nv,
                         const Nvfp4GpuWeight& up_nv,
                         const Nvfp4GpuWeight& down_nv,
                         const DenseLinearWeight& gate_lin,
                         const DenseLinearWeight& up_lin,
                         const DenseLinearWeight& down_lin,
                         float swiglu_limit,
                         void* out_bf16);

  /* Deduplicated shared sub-block ops used across forward_seq_multi / prefill_layer_major / batch_unified */
  template <typename Fn>
  LoomStatus capture_or_launch_graph(LayerGraphEntry& ge,
                                     void* p0, void* p1, void* p2,
                                     void* p3, void* p4, Fn&& fn,
                                     void* mpkt = nullptr, void* mflag = nullptr,
                                     uint32_t gflags = 0u) {
    if (!ge.valid_for(p0, p1, p2, p3, p4, mpkt, mflag, gflags)) {
      ge.graph.reset();
      if (!runtime::capture_graph_guarded(compute_stream_, std::forward<Fn>(fn), ge.graph)) {
        return LOOM_ERR_CUDA;
      }
      ge.residual_ptr = p0;
      ge.kv_c_ptr = p1;
      ge.k_pe_ptr = p2;
      ge.d_pos_ptr = p3;
      ge.d_ctrl_ptr = p4;
      ge.mapped_pkt_ptr = mpkt;
      ge.mapped_flag_ptr = mflag;
      ge.graph_flags = gflags;
      ++target_graph_captures_;
      if (profile_enabled_) ++step_prof_.graph_builds;
    }
    if (loom_cuda_graph_launch(ge.graph.exec, compute_stream_) != 0) return LOOM_ERR_CUDA;
    ++target_graph_replays_;
    if (profile_enabled_) ++step_prof_.graph_launches;
    return LOOM_OK;
  }
  LoomStatus run_mla_q_path(void* stream, const Hy4LayerGpu& lg, int32_t T,
                            const int32_t* d_rope_pos = nullptr,
                            const int32_t* d_mrope_pos3 = nullptr);
  LoomStatus run_mla_pre_proj(void* stream, const Hy4LayerGpu& lg, int32_t T, bool use_dual_qkv,
                              const int32_t* d_rope_pos = nullptr,
                              const int32_t* d_mrope_pos3 = nullptr);
  LoomStatus run_linear_gate(void* stream, const Hy4LayerGpu& lg, int32_t T, bool allow_mxfp8_reuse);
  LoomStatus run_kv_norm_rope_write(void* stream,
                                    const Hy4LayerGpu& lg,
                                    const void* d_kv_a,
                                    const int32_t* d_pos,
                                    const int32_t* d_pos0,
                                    int32_t T,
                                    int32_t ring_cap,
                                    void* dst_mxfp8,
                                    void* dst_kvc,
                                    void* dst_kpe,
                                    const int32_t* d_mrope_pos3 = nullptr);
  LoomStatus run_mla_dense_attn(void* stream,
                                const Hy4LayerGpu& lg,
                                const void* d_q_abs,
                                const void* q_pe,
                                const int32_t* d_pos,
                                int32_t T,
                                const int32_t* d_kv_len,
                                int32_t kv_len,
                                int32_t ring_cap,
                                int32_t swa_window,
                                const uint64_t* d_tree_mask,
                                const void* kv_mxfp8,
                                const void* kv_c,
                                const void* k_pe,
                                void* d_out_lat);
  LoomStatus run_dsa_sparse_attend(void* stream,
                                   uint32_t layer_idx,
                                   const Hy4LayerGpu& lg,
                                   blocks::HiSparseKvPool& hpool,
                                   const void* d_q_abs,
                                   const void* q_pe,
                                   const void* d_q_c,
                                   const void* d_normed,
                                   const int32_t* d_pos,
                                   int32_t pos0,
                                   int32_t T,
                                   int32_t new_kv,
                                   const void* d_new_mx,
                                   const void* d_new_kvc,
                                   const void* d_new_kpe,
                                   void* d_out_lat,
                                   bool allow_gpu_fastpath,
                                   bool warm_seed_last,
                                   int32_t dfly_src_row0,
                                   int32_t dfly_cnt,
                                   int32_t dfly_dst_row,
                                   int32_t dfly_alloc_rows,
                                   bool* out_dfly_captured = nullptr,
                                   const int32_t* d_rope_pos = nullptr,
                                   const int32_t* d_mrope_pos3 = nullptr);
  LoomStatus run_router_topk(void* stream,
                             const void* d_in_bf16,
                             const Hy4LayerGpu& lg,
                             int32_t T,
                             void* d_ids,
                             void* d_wts);
  LoomStatus run_router_and_down(void* stream,
                                 const Hy4LayerGpu& lg,
                                 int32_t T,
                                 void* d_ids,
                                 void* d_wts,
                                 void* d_xlat);
  LoomStatus run_post_attn_to_mlp_norm(void* stream,
                                       const Hy4LayerGpu& lg,
                                       int32_t T,
                                       bool allow_mxfp8_reuse,
                                       bool linear_gate_already_done = false,
                                       void* aux_stream = nullptr);
  LoomStatus run_dense_mlp_block(void* stream, const Hy4LayerGpu& lg, int32_t T, void*& out_mlp_final);
  LoomStatus run_combine_norm_and_ihc_post(void* stream, const Hy4LayerGpu& lg, int32_t T, void* mlp_in);
  LoomStatus run_final_head_argmax(void* stream, const void* head_res, int32_t M_head);
  LoomStatus run_indexer_score_topk(void* stream,
                                    const Hy4LayerGpu& lg,
                                    const blocks::HiSparseKvPool& hpool,
                                    const void* d_q_c,
                                    const void* d_normed,
                                    const int32_t* d_positions,
                                    int32_t T,
                                    bool allow_elastic_shrink = true,
                                    const int32_t* d_rope_pos = nullptr,
                                    const int32_t* d_mrope_pos3 = nullptr);
  void prepare_step_mrope_positions(const SeqState& seq,
                                    const int32_t* h_pos,
                                    int32_t T,
                                    int32_t out_off,
                                    bool& out_use_mrope);
  LoomStatus validate_vision_chunk(const SeqState& seq,
                                   const int32_t* toks,
                                   int32_t pos0,
                                   int32_t T,
                                   bool is_prefill,
                                   bool emit_next) const;
  LoomStatus inject_vision_embeddings(void* stream,
                                      const SeqState& seq,
                                      int32_t pos0,
                                      int32_t T,
                                      int32_t local_tok_off = 0);
  bool build_indexer_group_mrope(const SeqState& seq,
                                 int32_t pos0,
                                 int32_t num_tokens,
                                 int32_t compress_ratio,
                                 std::vector<int32_t>& out_pos3) const;
  LoomStatus run_lm_head_logits(void* stream, const void* d_final_norm, int32_t M_head, void* d_logits);
  void fill_engram_lookback(const SeqState& seq, int32_t pos0, int32_t* out_lb, int32_t lb_n) const;
  void reset_seq_state(SeqState& seq, bool apply_topic_decay);
  void reset_step_lookahead_state(SeqState* kv_seq, int32_t kv_len);
  void update_legacy_adaptive_k(SeqState& seq, int32_t K, int32_t K_max, uint32_t accepted) const;
  LoomStatus run_engram_gpu_update(const Hy4LayerGpu& lg,
                                   int32_t T,
                                   const void* data_src,
                                   size_t data_bytes,
                                   const void* scale_src,
                                   size_t scale_bytes,
                                   const void* lmask_src,
                                   size_t lmask_bytes,
                                   const void* tlive_src,
                                   size_t tlive_bytes,
                                   bool is_bf16 = false);
  LoomStatus run_engram_layer(const Hy4LayerGpu& lg,
                              const SeqState& seq,
                              const int32_t* token_ids,
                              int32_t T,
                              int32_t pos0,
                              const int32_t* tree_parents = nullptr,
                              bool allow_prefetcher = true);
  LoomStatus run_engram_layer_unified(const Hy4LayerGpu& lg,
                                      const std::vector<UnifiedForwardSlice>& slices,
                                      const int32_t* flat_tokens,
                                      int32_t T_total);

  /* hy4_moe.cpp */
  bool can_use_int4_layer_w4a8() const;
  void reserve_moe_host_scratch();
  LoomStatus stream_path_b_misses(uint32_t layer_idx,
                                  const void* d_xlat_ptr,
                                  const std::vector<GroupedExpert>& misses,
                                  bool first_half_busy,
                                  int32_t max_batch_rows,
                                  L2PinGuard& l2_pin_guard);
  LoomStatus run_gpu_grouped_experts(void* stream,
                                     int buf_idx,
                                     const void* d_x_lat_ptr,
                                     const std::vector<blocks::GpuExpertView>& views,
                                     const std::vector<int32_t>& offsets,
                                     const int32_t* h_row_to_tok,
                                     const float* h_row_weights,
                                     int32_t total_rows,
                                     bool use_f64_acc = false,
                                     int32_t zero_init_num_tokens = 0,
                                     int32_t layer_tokens = 0,
                                     int32_t split_row = 0);
  LoomStatus run_latent_moe_layer(uint32_t layer_idx,
                                  const Hy4LayerGpu& lg,
                                  int32_t T,
                                  bool router_already_computed = false,
                                  bool d2h_already_emitted = false,
                                  bool is_first_prefill_chunk = false,
                                  bool is_prefill_step = true,
                                  bool next_ids_emitted = false,
                                  bool router_mapped_signal = false,
                                  bool shared_already_launched = false);
  blocks::GpuExpertCache::ExpertResolverFn make_vm_promote_resolver();
  blocks::GpuExpertCache::ExpertResolverFn make_vm_lookahead_resolver();
  void launch_pending_lookahead_for_layer(uint32_t l);
  uint32_t launch_async_promote(bool is_prefill, uint32_t max_steady = 0u, uint32_t max_fill = 256u);
  uint32_t run_sync_promote(bool is_prefill);
  void drain_pending_promote();

  /* hy4_forward.cpp / hy4_prefill_lm.cpp / hy4_unified.cpp / hy4_prefix.cpp */
  LoomStatus forward_seq_multi(SeqState& seq,
                               const int32_t* token_ids,
                               int32_t T,
                               int32_t pos0,
                               bool emit_all_positions,
                               int32_t* out_pred_tokens,
                               bool defer_promote = false,
                               bool is_prefill = false,
                               const int32_t* custom_positions = nullptr,
                               const int32_t* tree_parents = nullptr,
                               uint64_t tree_mask = 0ULL,
                               bool* out_mutated = nullptr);
  LoomStatus forward_seq_prefill_layer_major(SeqState& seq,
                                             const int32_t* token_ids,
                                             int32_t T_all,
                                             int32_t pos0,
                                             int32_t* out_pred_token);
  LoomStatus forward_batch_unified(std::vector<UnifiedForwardSlice>& slices,
                                   const int32_t* flat_tokens,
                                   const int32_t* flat_positions,
                                   int32_t T_total,
                                   int32_t M_head,
                                   int32_t* out_preds,
                                   bool is_mixed_or_prefill,
                                   bool* out_mutated = nullptr);
  void publish_seq_prefix_blocks(SeqState& seq);
  uint64_t ensure_seq_rng_seed(SeqState& seq, uint64_t seq_id);
  LoomStatus prefill_chunk_ex(const LoomPrefillBatchDesc& batch,
                              const LoomSamplingParams& sampling,
                              int32_t* out_first_tokens,
                              LoomTokenLogprob* out_first_logprobs,
                              bool emit_next = true);
  LoomStatus sample_logits_row(SeqState& seq,
                               uint64_t seq_id,
                               const float* logits_dev_row,
                               const LoomSamplingParams& sp,
                               uint64_t step_seed,
                               int32_t* out_tok,
                               const int32_t* extra_tokens = nullptr,
                               size_t extra_len = 0,
                               LoomTokenLogprob* out_lp = nullptr);
  LoomStatus verify_spec_linear_sampled(SeqState& seq,
                                        uint64_t seq_id,
                                        int32_t head_row_offset,
                                        int32_t K,
                                        const int32_t* verify_toks,
                                        const LoomSamplingParams& sp,
                                        int32_t base_pos,
                                        uint32_t* out_accepted,
                                        int32_t* out_tokens,
                                        LoomTokenLogprob* out_logprobs = nullptr);

  /* Runtime configuration & state */
  bool cpu_emulate_w4a4_ = true;
  bool is_int4_moe_ = false;
  uint32_t initial_expert_slots_ = 0;
  bool decode_regrow_pending_ = true;
  bool dualbus_pins_pending_ = false;
  bool use_f32_lm_head_ = false;
  bool use_fp8_backbone_ = true;
  bool use_kv_b_fp8_ = true;
  bool use_embed_uva_ = true;
  bool use_fp8_lm_head_ = false;
  bool adaptive_k_enabled_ = true;
  bool conf_adaptive_k_enabled_ = true;
  bool tree_spec_enabled_ = true;
  bool lookahead_moe_enabled_ = true;
  bool lookahead_explicit_ = false;
  bool lookahead_k_explicit_ = false;
  uint32_t lookahead_k_shallow_ = 3u;
  uint32_t lookahead_k_deep_ = 3u;
  uint32_t l3_lookahead_k_ = 4u;
  bool kv_prefetch_enabled_ = true;
  bool batch_adaptive_k_enabled_ = true;
  speculative::OnlineVerifyCostModel verify_cost_model_{};
  uint64_t tree_spec_branch_hits_ = 0;
  uint64_t last_profile_save_step_ = 0;
  bool cuda_graphs_enabled_ = true;
  bool use_lowbit_kv_ = true;
  bool use_decode_nvfp4_moe_ = true;
  bool use_mxfp8_decode_ = false;
  bool profile_enabled_ = false;
  bool profile_layers_ = false;
  bool promote_in_flight_ = false;
  bool suppress_prefill_publish_ = false;
  StepProfile step_prof_{};
  uint32_t active_num_layers_ = 42;
  uint64_t vram_used_bytes_ = 0;
  uint64_t host_kv_used_bytes_ = 0;
  uint64_t hisparse_total_lookups_ = 0;
  uint64_t hisparse_total_hits_ = 0;
  uint64_t spec_total_steps_ = 0;
  uint64_t spec_total_accepted_ = 0;
  uint64_t target_graph_captures_ = 0;
  uint64_t target_graph_replays_ = 0;
  double spec_total_draft_ms_ = 0.0;
  double spec_total_verify_ms_ = 0.0;
  int32_t hisparse_threshold_ = 2048;
  int32_t hisparse_hot_capacity_ = 3072;
  int32_t hisparse_group_budget_ = 511;
  int32_t path_b_min_t_ = 24;
  int32_t dualbus_pct_ = -1; /* -1 = auto from calibrated PCIe/DDR bandwidths, 0 = disabled */
  std::string expert_profile_path_;
  std::string layer_major_prefill_;

  static constexpr int kHy4DualBusWave = 4;
  static constexpr int kHy4Int4Wave = 2 * kHy4DualBusWave;
  void* compute_stream_ = nullptr;
  void* copy_stream_ = nullptr;
  void* aux_stream_ = nullptr;
  void* ev_graph_fork_[2] = {nullptr, nullptr};
  void* ev_graph_join_[2] = {nullptr, nullptr};
  void* ev_router_ready_ = nullptr;
  void* ev_d2h_done_ = nullptr;
  void* ev_promote_done_ = nullptr;
  void* ev_lookahead_done_ = nullptr;
  void* ev_lookahead_consumed_[2] = {nullptr, nullptr};
  void* ev_kv_idx_done_ = nullptr;
  void* ev_kv_prefetch_done_ = nullptr;
  void* ev_stage_ready_[2] = {nullptr, nullptr};
  void* ev_stage_consumed_[2] = {nullptr, nullptr};
  void* ev_l2_copy_done_[2] = {nullptr, nullptr};
  void* ev_l2_compute_done_[2] = {nullptr, nullptr};
  void* ev_eng_done_[4] = {nullptr, nullptr, nullptr, nullptr};
  bool eng_mapped_in_flight_[4] = {false, false, false, false};
  uint32_t eng_ring_cursor_ = 0u;
  uint32_t router_signal_seq_ = 0u;
  uint32_t head_signal_seq_ = 0u;
  DevBuf d_l2_dualbus_buf_;

  /* Lookahead MoE & KV Prefetch per-step state */
  uint32_t pending_lookahead_layer_ = 0;
  std::vector<int32_t> pending_lookahead_eids_;
  uint32_t pending_l3_lookahead_layer_ = 0;
  std::vector<int32_t> pending_l3_lookahead_eids_;
  std::vector<float> lookahead_score_buf_;
  std::vector<int32_t> lookahead_cand_list_;
  std::vector<std::pair<int32_t, blocks::GpuExpertView>> lookahead_transient_views_;
  bool lookahead_in_flight_ = false;
  bool lookahead_l1_installed_ = false;
  bool lookahead_copy_pending_ = false;
  bool lookahead_used_transient_ = false;
  bool step_lookahead_active_ = false;
  double ema_decode_hit_ = 0.78;
  std::vector<int32_t> moe_eid_to_slot_;
  bool lookahead_transient_in_flight_[2] = {false, false};
  bool kv_prefetch_in_flight_ = false;
  uint32_t kv_prefetch_target_layer_ = 0;
  SeqState* cur_seq_for_kv_prefetch_ = nullptr;
  int32_t cur_new_kv_len_for_kv_prefetch_ = 0;

  Hy4Config cfg_{};
  LoomModelCapabilities caps_{};
  LoomCpuPoolHandle cpu_pool_ = nullptr;
  blocks::SafetensorsLoader loader_{};
  blocks::EngramHasher engram_hasher_{};
  blocks::AsyncEngramPrefetcher engram_prefetcher_{};
  blocks::DFly2Drafter dfly_drafter_{};
  vision::Hy4VisionEncoder vision_encoder_{};
  blocks::GpuExpertCache expert_cache_{};
  blocks::KvPrefixCache prefix_cache_{};
  memory::ShuttlePager shuttle_{};
  std::vector<std::vector<std::pair<size_t, size_t>>> layer_blob_fields_;
  std::vector<uint32_t> swa_layer_ids_;
  std::vector<uint32_t> dsa_layer_ids_;
  std::vector<int32_t> dfly_target_layer_slot_;

  /* Global GPU weights */
  DevBuf embed_tokens_;
  MappedHostBuf embed_tokens_mapped_;
  DevBuf hc_head_fn_;
  DevBuf hc_head_scale_;
  DevBuf hc_head_base_;
  DevBuf final_norm_;
  DevBuf lm_head_;
  DevBuf lm_head_bf16_;
  DenseLinearWeight lm_head_fp8_;

  std::vector<Hy4LayerGpu> layers_;
  std::unordered_map<uint64_t, SeqState> seqs_;
  /* Model-level sequence-independent DSA CUDA graphs + 1-slot recycled SWA ring (0 B Host KV!)
   * eliminate 252 CUDA graph recaptures (~32-35 ms) on every subsequent request! */
  std::vector<LayerGraphEntry> model_dsa_pre_graphs_[9];
  std::vector<LayerGraphEntry> model_dsa_post_graphs_[9];
  std::vector<DevBuf> recycled_swa_kv_mxfp8_;
  int32_t recycled_swa_ring_cap_ = 0;
  std::vector<LayerGraphEntry> recycled_swa_graphs_[9];
  ForwardScratch scratch_{};
  bool vision_scratch_activated_ = false;

  /* Reusable host arrays for Path A / Path B / Path C MoE (pre-reserved to E at init) */
  execution::GroupedNvfp4HostScratch moe_grouped_scratch_;
  GroupedPack moe_hit_pack_, moe_la_hit_pack_, moe_wave_pack_;
  std::vector<size_t> moe_dualbus_order_;
  std::vector<uint16_t> moe_gathered_x_;
  std::vector<float> moe_expert_outs_;
  std::vector<int32_t> moe_assign_tok_ids_;
  std::vector<float> moe_assign_weights_;
  std::vector<LoomCpuRoutedExpertTask> moe_cpu_tasks_;
  std::vector<LoomCpuInt4RoutedExpertTask> moe_cpu_int4_tasks_;
  std::vector<int32_t> moe_miss_eids_;
  std::vector<size_t> moe_l2_hit_idxs_;
  std::vector<memory::L2ExpertHandle> moe_l2_handles_;
  std::vector<size_t> moe_l3_miss_idxs_;
  std::vector<memory::L2ExpertHandle> moe_l3_handles_;
  std::vector<double> moe_wave2_f64_;
  std::vector<size_t> moe_gpu_l2_idxs_;
  std::vector<size_t> moe_cpu_l2_idxs_;
  std::vector<memory::L2ExpertHandle> moe_gpu_l2_handles_;
  std::vector<memory::L2ExpertHandle> moe_cpu_l2_handles_;
  std::vector<blocks::GpuExpertView> moe_gpu_l2_views_;
  std::vector<blocks::GpuExpertCache::PendingSwizzle> moe_dualbus_swizzles_[2];
  std::vector<GroupedExpert> moe_gpu_hits_scratch_;
  std::vector<GroupedExpert> moe_misses_scratch_;
  std::vector<GroupedExpert> moe_buckets_scratch_;
  sampling::SamplerWorkspace sampler_ws_;
  const LoomExtHy4Ops* hy4_ops_ = nullptr;
};

}  // namespace loom

#endif /* LOOM_MODELS_HY4_FLASH_INTERNAL_HPP */
