#ifndef LOOM_MODELS_MUSE_GLIMMER_INTERNAL_HPP
#define LOOM_MODELS_MUSE_GLIMMER_INTERNAL_HPP

#include "loom_ext_hy4.h"
#include "loom_ext_muse.h"
#include "loom_ext_qwen4.h"
#include "loader/safetensors_loader.hpp"
#include "memory/pal.hpp"
#include "models/model.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "runtime/mini_json.hpp"
#include "sampling/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

using runtime::DevBuf;
using runtime::GraphExec;
using runtime::PinnedHostBuf;

struct MuseGlimmerConfig {
  uint32_t vocab_size = 202048;
  uint32_t hidden_size = 6656;
  uint32_t intermediate_size = 19968;
  uint32_t num_hidden_layers = 52;
  uint32_t num_attention_heads = 32;
  uint32_t num_key_value_heads = 2;
  uint32_t head_dim = 128;
  uint32_t sliding_window = 2048;
  uint32_t max_position_embeddings = 1048576;
  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float rope_theta = 500000.0f;
  float qk_scale_factor = 3.87f;
  float output_multiplier = 0.19611613513818404f;
  float final_logit_softcapping = 20.0f;
  int32_t bos_token_id = 200000;
  int32_t eos_token_id = 200001;
  int32_t pad_token_id = 200018;
  std::vector<bool> is_local_layer; /* true = sliding_attention (RoPE), false = full_attention (NoPE) */
  std::vector<float> layer_rope_theta;

  uint32_t q_dim() const { return num_attention_heads * head_dim; }
  uint32_t kv_dim() const { return num_key_value_heads * head_dim; }
  uint32_t qkvg_dim() const { return 2u * q_dim() + 2u * kv_dim(); }
};

/* ModelOpt NVFP4 linear weight matrix [rows, cols] (group_size=16).
 * Linear FP8 E4M3 scales are used for W4A16 (CUDA + Metal 4).
 * Optional swizzled FP8 scales + input_scale enable CUTLASS SM120 W4A4 Tensor Core GEMM on MLP layers. */
struct MuseNvfp4Mat {
  DevBuf weight;          /* [rows, cols/2] U8 packed FP4 E2M1 */
  DevBuf scale_linear;    /* [rows, cols/16] U8 FP8 E4M3FN (linear layout) */
  DevBuf scale_swizzled;  /* Optional SM120 CUTLASS swizzled FP8 scales (for W4A4 MLP) */
  int32_t rows = 0;
  int32_t cols = 0;
  float scale2 = 1.0f;      /* weight_scale_2 = amax / 2688.0 */
  float input_scale = 0.0f; /* >0 when static calibrated W4A4 input_scale is present and allowed */
  bool use_w4a4 = false;
  bool allow_w4a4_decode = false;
};

struct MuseLayerWeights {
  uint32_t layer_idx = 0;
  bool is_local = true;
  float rope_theta = 500000.0f;

  DevBuf input_layernorm;            /* BF16 [D], centered (1+w), eps=rms_norm_eps */
  DevBuf post_attention_layernorm;   /* BF16 [D], centered (1+w), eps=post_norm_eps */
  DevBuf pre_feedforward_layernorm;  /* BF16 [D], centered (1+w), eps=rms_norm_eps */
  DevBuf post_feedforward_layernorm; /* BF16 [D], centered (1+w), eps=post_norm_eps */

  /* Attention: fused [Q, K, V, Gate] when scale2 matches (standard ModelOpt package), else separate. */
  bool qkvg_fused = false;
  MuseNvfp4Mat qkvg_proj;
  MuseNvfp4Mat q_proj;
  MuseNvfp4Mat k_proj;
  MuseNvfp4Mat v_proj;
  MuseNvfp4Mat gate_proj;
  MuseNvfp4Mat o_proj;

  /* MLP: fused [Gate, Up] when scale2 & input_scale match, else separate. */
  bool gate_up_fused = false;
  MuseNvfp4Mat gate_up_proj;
  MuseNvfp4Mat mlp_gate_proj;
  MuseNvfp4Mat mlp_up_proj;
  MuseNvfp4Mat mlp_down_proj;
};

struct MuseDFlash2Conv {
  DevBuf base_kernel;       /* BF16 [2, taps, D] */
  DevBuf kernel_projection; /* BF16 [2 * taps * (D / group_size), D] */
};

struct MuseDFlash2Layer {
  uint32_t layer_idx = 0;
  int32_t swa_window = 2048;
  DevBuf input_layernorm;          /* BF16 [D] */
  DevBuf post_attention_layernorm; /* BF16 [D] */
  DevBuf q_norm;                   /* BF16 [HD] */
  DevBuf k_norm;                   /* BF16 [HD] */
  MuseDFlash2Conv attn_conv;
  MuseDFlash2Conv mlp_conv;
  bool qkv_fused = false;
  MuseNvfp4Mat qkv_proj;
  MuseNvfp4Mat q_proj;
  MuseNvfp4Mat k_proj;
  MuseNvfp4Mat v_proj;
  MuseNvfp4Mat o_proj;
  bool gate_up_fused = false;
  MuseNvfp4Mat gate_up_proj;
  MuseNvfp4Mat gate_proj;
  MuseNvfp4Mat up_proj;
  MuseNvfp4Mat down_proj;
};

struct MuseDFlash2Weights {
  bool enabled = false;
  blocks::SafetensorsLoader loader;
  uint32_t num_layers = 5;
  uint32_t hidden_size = 6656;
  uint32_t intermediate_size = 19968;
  uint32_t num_attention_heads = 32;
  uint32_t num_key_value_heads = 8;
  uint32_t head_dim = 128;
  float rope_theta = 500000.0f;
  float rms_norm_eps = 1e-5f;
  bool use_gemma_norm = false;
  bool is_causal = false;
  int32_t block_size = 16;
  int32_t num_proposals = 15;
  int32_t mask_token_id = 201818;
  int32_t conv_taps = 2;
  int32_t conv_group_size = 16;
  int32_t selector_rank = 256;
  int32_t selector_top_k = 16;
  float min_cum_prob = 0.0f;
  std::vector<uint32_t> target_layer_ids; /* 0-based target layer output indices, e.g. [1,13,25,37,49] */

  MuseNvfp4Mat fc;      /* NVFP4 [D, num_target * D] */
  DevBuf hidden_norm;   /* BF16 [D] */
  DevBuf final_norm;    /* BF16 [D] */
  DevBuf sel_hidden_proj; /* BF16 [selector_rank, D] */
  const uint16_t* pred_codebook_bf16 = nullptr; /* Host mmap [V, selector_rank] */
  const uint16_t* succ_codebook_bf16 = nullptr; /* Host mmap [V, selector_rank] */
  std::vector<MuseDFlash2Layer> layers;
};

struct MuseLayerKvCache {
  DevBuf k_cache; /* BF16 [cap, Hkv * HD] */
  DevBuf v_cache; /* BF16 [cap, Hkv * HD] */
  int32_t cap = 0;
  int32_t ring_cap = 0; /* >0 for SWA ring buffer, 0 for linear global cache */
};

struct MuseCachedGraph {
  GraphExec graph;
  int32_t T = 0;
  bool emit_logits = false;
  bool emit_argmax = false;
  bool capture_aux = false;
  uint64_t kv_sig = 0;
  const void* h_ptr = nullptr;
};

struct MuseDFlashCommitGraph {
  GraphExec graph;
  int32_t count = 0;
  uint64_t kv_sig = 0;
  const void* aux_ptr = nullptr;
};

struct MuseSeqState {
  static constexpr uint32_t kMaxDraftK = 15;

  uint64_t seq_id = 0;
  uint64_t rng_seed = 0;
  int32_t seq_len = 0;
  int32_t dflash2_ctx_len = 0;
  bool corrupt = false;
  std::vector<int32_t> token_history;
  std::vector<MuseLayerKvCache> kv_caches;         /* [active_num_layers] */
  std::vector<MuseLayerKvCache> dflash2_kv_caches; /* [dflash2.num_layers] */
  std::vector<MuseCachedGraph> target_graphs;
  std::vector<MuseDFlashCommitGraph> dflash2_commit_graphs;
  GraphExec dflash2_draft_graph;
  uint64_t dflash2_graph_kv_sig = 0;
  const void* dflash2_graph_h_ptr = nullptr;
  bool dflash2_graph_warm = false;

  uint64_t target_kv_sig() const {
    uint64_t h = 1469598103934665603ULL;
    for (const auto& c : kv_caches) {
      h ^= reinterpret_cast<uintptr_t>(c.k_cache.ptr);
      h *= 1099511628211ULL;
      h ^= reinterpret_cast<uintptr_t>(c.v_cache.ptr);
      h *= 1099511628211ULL;
    }
    return h;
  }

  uint64_t dflash2_kv_sig() const {
    uint64_t h = 1469598103934665603ULL;
    for (const auto& c : dflash2_kv_caches) {
      h ^= reinterpret_cast<uintptr_t>(c.k_cache.ptr);
      h *= 1099511628211ULL;
      h ^= reinterpret_cast<uintptr_t>(c.v_cache.ptr);
      h *= 1099511628211ULL;
    }
    return h;
  }

  void destroy_graphs() {
    target_graphs.clear();
    dflash2_commit_graphs.clear();
    dflash2_draft_graph.reset();
    dflash2_graph_kv_sig = 0;
    dflash2_graph_h_ptr = nullptr;
    dflash2_graph_warm = false;
  }
};

struct MuseScratch {
  int32_t max_t = 0;
  DevBuf token_ids;    /* I32 [max_t] */
  DevBuf positions;    /* I32 [max_t] */
  DevBuf h;            /* BF16 [max_t, D] */
  DevBuf h_norm;       /* BF16 [max_t, D] */
  DevBuf qkvg;         /* BF16 [max_t, QKVG_DIM] */
  DevBuf attn_q;       /* BF16 [max_t, Q_DIM] */
  DevBuf attn_gate;    /* BF16 [max_t, Q_DIM] */
  DevBuf attn_out;     /* BF16 [max_t, Q_DIM] */
  DevBuf sub_out;      /* BF16 [max_t, D] */
  DevBuf mlp_gu;       /* BF16 [max_t, 2 * I] */
  DevBuf mlp_mid;      /* BF16 [max_t, I] */
  DevBuf nvfp4_act_q;      /* U8  [max_t, max(D, I) / 2] (for SM120 CUTLASS W4A4 prefill) */
  DevBuf nvfp4_act_sf;     /* U8  swizzled FP8 scales for CUTLASS W4A4 prefill */
  DevBuf nvfp4_act_q_lin;  /* U8  [16, max(D, I) / 2] (for SM120 linear-scale W4A4 decode/verify) */
  DevBuf nvfp4_act_sf_lin; /* U8  [16, max(D, I) / 16] (for SM120 linear-scale W4A4 decode/verify) */
  int32_t nvfp4_act_lin_max_k = 0;
  DevBuf attn_split_ws;    /* F32 [16 * max_hq * 8 * 130] for Split-K GQA attention */
  DevBuf gemm_split_ws;    /* F32 [gemm_split_ws_elems] for Split-K NVFP4 linear */
  size_t attn_split_ws_elems = 0;
  size_t gemm_split_ws_elems = 0;
  DevBuf logits_f32;       /* F32 [max_verify_t, V] */
  DevBuf argmax_id;        /* I32 [max_verify_t] */

  /* DFlash-2 scratch buffers */
  DevBuf dflash2_aux_h;      /* BF16 [max_t, num_target * D] */
  DevBuf dflash2_ctx;        /* BF16 [max_t, D] */
  DevBuf dflash2_ctx_k;      /* BF16 [max_t, df_kv_dim] */
  DevBuf dflash2_ctx_v;      /* BF16 [max_t, df_kv_dim] */
  DevBuf dflash2_h;          /* BF16 [B, D] */
  DevBuf dflash2_norm;       /* BF16 [B, D] */
  DevBuf dflash2_conv_delta; /* BF16 [B, 2 * taps * (D / group_size)] */
  DevBuf dflash2_conv_in;    /* BF16 [B, D] */
  DevBuf dflash2_qkv;        /* BF16 [B, df_q_dim + 2 * df_kv_dim] */
  DevBuf dflash2_q;          /* BF16 [B, df_q_dim] */
  DevBuf dflash2_attn_out;   /* BF16 [B, df_q_dim] */
  DevBuf dflash2_mlp_gu;     /* BF16 [B, 2 * df_I] */
  DevBuf dflash2_mlp_mid;    /* BF16 [B, df_I] */
  DevBuf dflash2_draft_h;    /* BF16 [B, D] */
  DevBuf dflash2_sel_pkt;    /* Packed [topk_ids | topk_vals | sel_proj] for single D2H sync */
  size_t dflash2_sel_vals_off = 0;
  size_t dflash2_sel_proj_off = 0;
  size_t dflash2_sel_pkt_bytes = 0;
};

class MuseGlimmerModel final : public ILoomModel {
 public:
  MuseGlimmerModel() = default;
  ~MuseGlimmerModel() override;

  LoomStatus load(const LoomEngineConfig& cfg) override;
  LoomModelCapabilities capabilities() const override;
  uint64_t host_pinned_bytes() const override { return host_pinned_bytes_; }
  uint64_t vram_used_bytes() const override { return vram_used_bytes_; }
  void fill_telemetry(LoomTelemetrySnapshot& out) const override;

  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t* prefix_block_hashes,
                             uint32_t num_prefix_blocks,
                             uint32_t* out_matched_prefix_tokens) override;
  void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) override;
  bool has_sequence(uint64_t seq_id) const override;
  bool sequence_is_at_start(uint64_t seq_id) const override;

  LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                           const LoomSamplingParams& sampling,
                           int32_t* out_first_tokens) override;
  LoomStatus decode_verify(const LoomDecodeBatchDesc& batch,
                           LoomStepOutput* out_tokens) override;
  LoomStatus step_unified(const LoomUnifiedBatchDesc& batch,
                          LoomStepOutput* out_tokens) override;

 private:
  /* Init helpers */
  LoomStatus parse_config(const std::string& model_dir);
  LoomStatus upload_bf16(const blocks::SafetensorsLoader& ldr, const std::string& name, DevBuf& dst);
  LoomStatus upload_nvfp4_mat(const blocks::SafetensorsLoader& ldr,
                              const std::string& prefix,
                              bool allow_w4a4,
                              MuseNvfp4Mat& dst);
  LoomStatus upload_nvfp4_concat(const blocks::SafetensorsLoader& ldr,
                                 const std::vector<std::string>& prefixes,
                                 bool allow_w4a4,
                                 bool* out_fused,
                                 MuseNvfp4Mat& dst);
  LoomStatus init_dflash2(const std::string& model_dir);
  LoomStatus ensure_scratch(int32_t need_t);
  LoomStatus ensure_seq_kv_capacity(MuseSeqState& seq, int32_t needed_len);
  LoomStatus ensure_dflash2_kv_capacity(MuseSeqState& seq, int32_t needed_len);

  /* Forward & linear helpers */
  int32_t choose_w4a16_sk(int32_t n, int32_t k) const;
  LoomStatus run_nvfp4_linear_bf16(const MuseNvfp4Mat& w, const void* a_bf16, int32_t m, void* out_bf16);
  LoomStatus run_nvfp4_slice_bf16(const MuseNvfp4Mat& w,
                                  int32_t row_off,
                                  int32_t num_rows,
                                  const void* a_bf16,
                                  int32_t m,
                                  void* out_bf16);
  LoomStatus run_nvfp4_linear_f32out(const MuseNvfp4Mat& w, const void* a_bf16, int32_t m, float* out_f32);
  LoomStatus run_target_layers(MuseSeqState& seq, int32_t T, bool capture_aux, bool graph_mode);
  LoomStatus run_target_step(MuseSeqState& seq,
                             const int32_t* host_token_ids,
                             int32_t start_pos,
                             int32_t T,
                             bool emit_logits,
                             bool emit_argmax,
                             bool capture_aux);
  LoomStatus forward_tokens_commit(MuseSeqState& seq,
                                   const int32_t* host_token_ids,
                                   int32_t count,
                                   bool emit_next_token,
                                   const LoomSamplingParams& sampling,
                                   int32_t* out_next_token,
                                   LoomTokenLogprob* out_logprob,
                                   bool update_dflash2_ctx = true);

  /* DFlash-2 helpers */
  LoomStatus copy_dflash2_aux_if_target(uint32_t layer_idx, const void* src_bf16, int32_t T);
  LoomStatus dflash2_commit_context_kv(MuseSeqState& seq,
                                       int32_t start_pos,
                                       int32_t count,
                                       bool use_pinned_pos = false);
  LoomStatus decode_verify_dflash2(MuseSeqState& seq,
                                   int32_t last_token,
                                   uint32_t draft_k,
                                   const LoomSamplingParams& sampling,
                                   uint32_t* out_accepted_count,
                                   int32_t* out_accepted_tokens,
                                   LoomTokenLogprob* out_logprobs);

  static constexpr int32_t kPinMetaCap = 64;
  int32_t* pin_draft_tok() { return h_meta_pin_.as<int32_t>() + 0 * kPinMetaCap; }
  int32_t* pin_draft_pos() { return h_meta_pin_.as<int32_t>() + 1 * kPinMetaCap; }
  int32_t* pin_tgt_tok() { return h_meta_pin_.as<int32_t>() + 2 * kPinMetaCap; }
  int32_t* pin_tgt_pos() { return h_meta_pin_.as<int32_t>() + 3 * kPinMetaCap; }
  int32_t* pin_commit_pos() { return h_meta_pin_.as<int32_t>() + 4 * kPinMetaCap; }
  int32_t* pin_argmax() { return h_meta_pin_.as<int32_t>() + 5 * kPinMetaCap; }

  MuseGlimmerConfig cfg_{};
  uint32_t active_num_layers_ = 0;
  uint32_t max_context_len_ = 65536;
  bool loaded_ = false;
  bool unified_memory_ = false;
  bool cuda_graph_enabled_ = false;
  bool use_w4a4_mlp_ = false;
  bool use_sm120_w4a4_decode_ = false;
  int32_t device_id_ = 0;
  void* stream_ = nullptr;
  const LoomExtQwen4Ops* qwen4_ops_ = nullptr;
  const LoomExtHy4Ops* hy4_ops_ = nullptr;
  const LoomExtMuseOps* muse_ops_ = nullptr;

  uint64_t vram_used_bytes_ = 0;
  uint64_t host_pinned_bytes_ = 0;
  size_t h_dflash2_sel_pin_accounted_ = 0;
  blocks::SafetensorsLoader loader_;

  MuseNvfp4Mat embed_tokens_;
  DevBuf final_norm_; /* BF16 [D], standard RMSNorm (NOT centered!) */
  MuseNvfp4Mat lm_head_;
  std::vector<MuseLayerWeights> layers_;
  MuseDFlash2Weights dflash2_;

  MuseScratch scratch_;
  PinnedHostBuf h_logits_pin_;
  PinnedHostBuf h_dflash2_sel_pin_;
  PinnedHostBuf h_meta_pin_;
  std::vector<int32_t> host_positions_;
  sampling::SamplerWorkspace sampler_ws_;

  std::unordered_map<uint64_t, MuseSeqState> seqs_;

  /* Telemetry counters */
  mutable uint64_t total_spec_verify_steps_ = 0;
  mutable uint64_t total_spec_accepted_ = 0;
};

}  // namespace loom

#endif /* LOOM_MODELS_MUSE_GLIMMER_INTERNAL_HPP */
