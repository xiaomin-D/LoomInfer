#ifndef LOOM_EXT_QWEN4_H
#define LOOM_EXT_QWEN4_H

#include "loom_device_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Optional Extension: Qwen4 / GDN / QSA / DFlash / FP8 & NVFP4 MoE
 *
 * Queried via loom_dev_get_ext_qwen4(). Populated on CUDA SM120 and Apple
 * Silicon Metal 4; returns NULL on CPU-only stub builds.
 * Optional SM120-only fast-path pointers (marked nullable) may be NULL on
 * backends without those fused ISA paths (e.g., Metal 4).
 * ABI versioning: POD `Loom*Desc` parameter structs do not carry an embedded
 * `struct_size`; adding, removing, or reordering fields in any `Loom*Desc`
 * struct requires bumping `LOOM_KERNEL_ABI_VERSION` in `loom_runtime.h`.
 * ============================================================================ */

typedef struct LoomNvfp4ExpertPtrs {
  const void* gate_w;
  const void* gate_sf;
  float gate_scale2;
  float gate_input_scale;
  const void* up_w;
  const void* up_sf;
  float up_scale2;
  float up_input_scale;
  const void* down_w;
  const void* down_sf;
  float down_scale2;
  float down_input_scale;
} LoomNvfp4ExpertPtrs;

typedef struct LoomFp8ExpertPtrs {
  const void* gate_w;
  const void* gate_sf;
  const void* up_w;
  const void* up_sf;
  const void* down_w;
  const void* down_sf;
} LoomFp8ExpertPtrs;

typedef struct LoomQwen4GdnRollbackLayerDesc {
  const void* verify_qkv_save; /* BF16 [max_t, conv_dim] */
  const void* verify_a_save;   /* BF16 [max_t, num_v_heads] */
  const void* verify_b_save;   /* BF16 [max_t, num_v_heads] */
  const void* conv1d_w;        /* BF16 [conv_dim, 4] */
  const void* a_log;           /* BF16 [num_v_heads] */
  const void* dt_bias;         /* BF16 [num_v_heads] */
  void* conv_pool;             /* BF16 [max_slots, conv_dim, 3] */
  float* delta_pool;           /* F32  [max_slots, num_v_heads, key_head_dim, val_head_dim] */
  void* qkv_conv_tmp;          /* BF16 [max_t, conv_dim] private per-layer conv output */
} LoomQwen4GdnRollbackLayerDesc;

typedef struct LoomSpecPipeState {
  int32_t accepted_count;     /* 1 .. draft_k + 1 */
  int32_t bonus_token;        /* target_argmax[accepted_count - 1] */
  int32_t next_pos;           /* start_pos + accepted_count */
  int32_t pad0;
  int32_t accepted_tokens[8]; /* emitted tokens [0 .. accepted_count - 1] */
  int32_t mtp_commit_toks[8]; /* [verify_toks[1..acc-1], bonus_token] */
} LoomSpecPipeState;

/* Descriptor for L2->L1 staged sparse GQA attention. */
typedef struct LoomGqaStagedL2Desc {
  const void* q_bf16;
  const void* l2_k;
  const void* l2_k_sf_opt;
  const void* l2_v;
  const void* l2_v_sf_opt;
  const int32_t* q_positions_dev;
  const int32_t* topk_indices_dev;
  int32_t topk_width;
  int32_t num_q_tokens;
  int32_t kv_len;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  float attn_scale;
  int32_t fp8_kv;
  void* stage_k_l1;
  void* stage_k_sf_l1_opt;
  void* stage_v_l1;
  void* stage_v_sf_l1_opt;
  uint32_t* stage_remap_u32;
  int32_t stage_remap_cap;
  int32_t* stage_uniq_groups;
  int32_t max_stage_groups;
  uint32_t* stage_meta_u32;
  int32_t* stage_topk_i32;
  uint32_t epoch_tag;
  void* out_bf16;
} LoomGqaStagedL2Desc;

/* Unified descriptor for paged & L1/L2 shuttle GQA attention (BF16 / FP8 / Split-K). */
typedef struct LoomGqaPagedDesc {
  const void* q_bf16;
  const LoomKvShuttleView* shuttle; /* Used by *_shuttle variants */
  const void* k_pool;               /* Used by non-shuttle paged variants */
  const void* k_sf_pool;            /* FP8 scale pool (non-shuttle FP8 only) */
  const void* v_pool;               /* Used by non-shuttle paged variants */
  const void* v_sf_pool;            /* FP8 scale pool (non-shuttle FP8 only) */
  const int32_t* req_page_table;
  const int32_t* req_slots;
  const int32_t* token_to_seq;
  const int32_t* q_positions_dev;
  const int32_t* topk_indices_opt;
  int32_t topk_width;
  int32_t sparse_budget;
  int32_t max_pages_per_seq;
  int32_t page_size;                /* Non-shuttle variants (shuttle carries page_size) */
  int32_t num_q_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  float attn_scale;
  int32_t fp8_kv;                   /* Split-K shuttle variants */
  int32_t split_k;                  /* Split-K shuttle variants */
  float* split_workspace_f32;       /* Split-K shuttle variants */
  void* out_bf16;
} LoomGqaPagedDesc;

/* Descriptor for gathering paged L1/L2 shuttle KV + indexer buffers to contiguous storage. */
typedef struct LoomKvShuttleGatherDesc {
  const LoomKvShuttleView* shuttle;
  const void* idx_k_grp_pool_bf16;
  const void* idx_k_raw_pool_bf16;
  const int32_t* req_page_table_dev;
  int32_t req_slot;
  int32_t max_pages_per_seq;
  int32_t num_tokens;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t idx_head_dim;
  int32_t idx_compress_ratio;
  int32_t fp8_kv;
  void* dst_k;
  void* dst_k_sf;
  void* dst_v;
  void* dst_v_sf;
  void* dst_idx_k_raw;
  void* dst_idx_k_grp;
} LoomKvShuttleGatherDesc;

/* Unified descriptor for dense, FP8, and DFlash ring/split-K GQA attention. */
typedef struct LoomGqaAttnDesc {
  const void* q_bf16;
  const void* k_cache;
  const void* k_sf_cache;           /* FP8 only */
  const void* v_cache;
  const void* v_sf_cache;           /* FP8 only */
  const int32_t* q_positions_dev;
  const int32_t* topk_indices_opt;  /* Dense BF16/FP8 GQA only */
  int32_t topk_width;
  int32_t num_q_tokens;
  int32_t kv_len;
  int32_t kv_ring_cap;              /* DFlash ring variants */
  int32_t swa_window;               /* DFlash variants */
  int32_t is_causal;                /* DFlash ring_ex variant */
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  float attn_scale;
  int32_t split_k;                  /* DFlash split-K variant */
  float* split_workspace_f32;       /* DFlash split-K variant */
  void* out_bf16;
} LoomGqaAttnDesc;

/* Unified descriptor for fused QSA and DFlash ring QKV norm+RoPE+scatter prep. */
typedef struct LoomQkvPrepDesc {
  const void* fused_bf16;
  const void* q_norm_w_bf16;
  const void* k_norm_w_bf16;
  const int32_t* pos_dev;
  const int32_t* slot_map_opt;      /* QSA only */
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t idx_q_dim;                /* QSA only */
  int32_t idx_d;                    /* QSA only */
  int32_t ring_cap;                 /* DFlash ring variants */
  int32_t norm_plus_one;            /* DFlash qkv_prep_ring variant */
  float rope_theta;
  float eps;
  void* q_out_bf16;
  void* gate_out_bf16;              /* QSA and DFlash qkvg variants */
  void* k_out_bf16;
  void* v_out_bf16;
  void* idx_qk_out_opt;             /* QSA only */
  void* idx_k_raw_dst_opt;          /* QSA only */
} LoomQkvPrepDesc;

/* Descriptor for paged QSA group compression. */
typedef struct LoomQsaCompressPagedDesc {
  const void* idx_k_raw_pool;
  const void* k_norm_w_bf16;
  const int32_t* req_page_table;
  const int32_t* req_slots;
  const int32_t* token_to_seq;
  const int32_t* positions_dev;
  int32_t g0;
  int32_t num_groups_or_tokens;
  int32_t max_pages_per_seq;
  int32_t page_size;
  int32_t compress_ratio;
  int32_t head_dim;
  int32_t rotary_dim;
  float rope_theta;
  int32_t rope_pos_offset;
  float eps;
  void* idx_k_grp_pool;
} LoomQsaCompressPagedDesc;

/* Descriptor for paged QSA indexer top-k scoring. */
typedef struct LoomQsaIndexerPagedDesc {
  const void* q_idx_bf16;
  const void* k_grp_pool_bf16;
  const int32_t* req_page_table;
  const int32_t* req_slots;
  const int32_t* token_to_seq;
  const int32_t* q_positions_dev;
  int32_t max_pages_per_seq;
  int32_t page_size;
  int32_t num_q_tokens;
  int32_t max_groups_cap;
  int32_t index_n_heads;
  int32_t index_head_dim;
  int32_t compress_ratio;
  int32_t token_budget;
  uint32_t* keys_scratch_dev;
  int32_t* out_topk_indices;
} LoomQsaIndexerPagedDesc;

/* Unified descriptor for fused GDN split + causal conv1d (single-seq or pooled). */
typedef struct LoomSplitGdnConvDesc {
  const void* fused_bf16;
  const void* conv_weight_bf16;
  void* conv_state_bf16;            /* Single-seq state or pooled state table */
  const int32_t* state_in_slots;    /* Pooled variant only */
  const int32_t* state_out_slots;   /* Pooled variant only */
  const int32_t* cu_tokens;         /* Pooled variant only */
  int32_t num_tokens;
  int32_t conv_dim;
  int32_t val_dim;
  int32_t num_v_heads;
  int32_t apply_silu;
  void* qkv_save_opt;
  void* qkv_conv_out_bf16;
  void* z_out_bf16;
  void* b_out_bf16;
  void* a_out_bf16;
} LoomSplitGdnConvDesc;

/* Unified descriptor for Gated Delta Rule recurrence (in-place, split-out, or batched). */
typedef struct LoomGatedDeltaRuleDesc {
  const void* mixed_qkv_bf16;
  const void* a_bf16;
  const void* b_bf16;
  const void* a_log_bf16;
  const void* dt_bias_bf16;
  const float* state_in_f32;        /* gated_delta_rule_out_bf16 only */
  float* state_f32;                 /* In-place state, state_out_f32, or state_pool_f32 */
  const int32_t* state_in_slots;    /* Batched variant only */
  const int32_t* state_out_slots;   /* Batched variant only */
  const int32_t* cu_tokens;         /* Batched variant only */
  int32_t num_tokens_or_seqs;       /* num_tokens (single) or num_seqs (batched) */
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t head_k_dim;
  int32_t head_v_dim;
  float eps;
  void* out_bf16;
} LoomGatedDeltaRuleDesc;

/* Descriptor for fused FP8 split-K16 HC up-mix with MXFP8 prequantization. */
typedef struct LoomHcUpMixSplitkDesc {
  const void* h_norm_bf16;
  const float* splitk16_partial_f32;
  const float* down_row_scales_f32;
  int32_t down_stride;
  const void* up_fp8;
  const void* up_sf_f16;
  int32_t num_tokens;
  int32_t hc_count;
  int32_t hidden_dim;
  int32_t lowrank_dim;
  void* tmp_ds_scratch;
  void* out_bf16;
  void* out_inj_bf16_opt;
  void* out_mxfp8_fp8_u8;
  void* out_mxfp8_sc_u8;
} LoomHcUpMixSplitkDesc;

/* Descriptor for fused QSA QKV norm+3D Interleaved MRoPE+scatter prep. */
typedef struct LoomQkvPrepMropeDesc {
  const void* fused_bf16;
  const void* q_norm_w_bf16;
  const void* k_norm_w_bf16;
  const int32_t* mrope_pos3_dev;    /* [num_tokens, 3] */
  const int32_t* slot_map_opt;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t mrope_s1;
  int32_t mrope_s2;
  int32_t idx_q_dim;
  int32_t idx_d;
  float rope_theta;
  float eps;
  void* q_out_bf16;
  void* gate_out_bf16;
  void* k_out_bf16;
  void* v_out_bf16;
  void* idx_qk_out_opt;
  void* idx_k_raw_dst_opt;
} LoomQkvPrepMropeDesc;

/* Descriptor for paged QSA group compression with 3D Interleaved MRoPE. */
typedef struct LoomQsaCompressPagedMropeDesc {
  const void* idx_k_raw_pool;
  const void* k_norm_w_bf16;
  const int32_t* req_page_table;
  const int32_t* req_slots;         /* [1] single sequence req_slot */
  const int32_t* grp_mrope_pos3_dev; /* [num_groups, 3] */
  int32_t g0;
  int32_t num_groups;
  int32_t max_pages_per_seq;
  int32_t page_size;
  int32_t compress_ratio;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t mrope_s1;
  int32_t mrope_s2;
  float rope_theta;
  float eps;
  void* idx_k_grp_pool;
} LoomQsaCompressPagedMropeDesc;

/* Descriptor for fused MoE partial reduction + HC inject + shared residual + RMSNorm+1. */
typedef struct LoomMoePartialHcInjectDesc {
  const float* partial_out_f32;
  const int32_t* topk_ids_dev;
  int32_t top_k;
  const void* shared_out_bf16;
  const void* shared_scalar_bf16;
  const void* raw_inj_bf16;
  int32_t inj_stride;
  const void* norm_weight_bf16;
  int32_t num_tokens;
  int32_t hc_count;
  int32_t hidden_dim;
  float eps;
  void* inout_h_bf16;
  void* out_hn_bf16;
  void* out_fp8_u8;
  void* out_ue8m0_u8;
} LoomMoePartialHcInjectDesc;

typedef struct LoomExtQwen4Ops {
  uint32_t struct_size;
  uint32_t abi_version;

  /* Core Qwen4 ops (implemented on both CUDA SM120 and Apple Metal 4). */
  int32_t (*rmsnorm_plus1_bf16)(void* stream, const void* x_bf16, const void* weight_bf16, int32_t rows, int32_t dim, int32_t weight_groups, float eps, void* out_bf16);
  int32_t (*rmsnorm_gated_bf16)(void* stream, const void* x_bf16, const void* gate_bf16, const void* weight_bf16, int32_t rows, int32_t dim, float eps, int32_t act_kind, void* out_bf16);
  int32_t (*hc_up_mix_bf16)(void* stream, const void* h_norm_bf16, const void* hc_down_bf16, int32_t down_stride, const void* up_weight_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16);
  int32_t (*hc_inject_bf16)(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* inout_res_bf16);
  int32_t (*causal_conv1d_bf16)(void* stream, const void* x_bf16, const void* weight_bf16, void* conv_state_bf16, int32_t num_tokens, int32_t channels, int32_t kernel_size, int32_t dilation, int32_t apply_silu, void* out_bf16);
  int32_t (*split_q_gate_bf16)(void* stream, const void* q_and_gate_bf16, int32_t num_tokens, int32_t num_heads, int32_t head_dim, void* q_out_bf16, void* gate_out_bf16);
  int32_t (*rope_neox_partial_bf16)(void* stream, void* x_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_heads, int32_t head_dim, int32_t rotary_dim, float rope_theta);
  int32_t (*qsa_indexer_score_topk)(void* stream, const void* q_idx_bf16, const void* k_grp_bf16, const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups, int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio, int32_t token_budget, int32_t* out_topk_indices);
  int32_t (*qsa_indexer_score_topk_global)(void* stream, const void* q_idx_bf16, const void* k_grp_bf16, const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups, int32_t max_groups_cap, int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio, int32_t token_budget, uint32_t* keys_scratch_dev, int32_t* out_topk_indices);
  int32_t (*qsa_indexer_gemm_topk_global)(void* stream, const float* dots_f32, const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups, int32_t keys_stride, int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio, int32_t token_budget, uint32_t* keys_scratch_dev, int32_t* out_topk_indices);
  int32_t (*qsa_indexer_relu_sum_global)(void* stream, const float* dots_f32, const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups, int32_t keys_stride, int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio, int32_t token_budget, uint32_t* keys_scratch_dev);
  int32_t (*qsa_indexer_radix_select_global)(void* stream, const uint32_t* keys_scratch_dev, const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t token_budget, int32_t* out_topk_indices);
  int32_t (*moe_router_softmax_topk)(void* stream, const float* logits_f32, int32_t num_tokens, int32_t num_experts, int32_t top_k, bool norm_topk_prob, int32_t* out_topk_ids, float* out_topk_weights);
  int32_t (*ple_dequant_fp8_bf16)(void* stream, const void* src_fp8_u8, float weight_scale, int64_t num_elems, void* out_bf16);
  int32_t (*ple_gate_bf16)(void* stream, const void* key_norm_bf16, const void* query_norm_bf16, const void* value_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* out_bf16);
  int32_t (*shared_gate_add_bf16)(void* stream, const void* shared_bf16, const void* gate_scalar_bf16, int32_t num_tokens, int32_t hidden_dim, void* inout_bf16);
  int32_t (*hc_inject_shared_strided_bf16)(void* stream, const void* routed_out_bf16, const void* shared_out_bf16, const void* shared_scalar_bf16, const void* raw_inj_bf16, int32_t inj_stride, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* inout_res_bf16);
  int32_t (*nvfp4_moe_topk_bf16)(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host, int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16);
  int32_t (*bf16_moe_topk_bf16)(void* stream, const void* x_bf16, const void* gate_up_bf16, const void* down_bf16, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16);
  int32_t (*nvfp4_linear_bf16)(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf, float b_scale2, int32_t m, int32_t n, int32_t k, void* out_bf16);
  int32_t (*nvfp4_linear_f32out)(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf, float b_scale2, int32_t m, int32_t n, int32_t k, float* out_f32);
  int32_t (*fp8_g32_linear_bf16)(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16, int32_t m, int32_t n, int32_t k, float beta, void* out_bf16);
  int32_t (*fp8_g32_linear_f32out)(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16, int32_t m, int32_t n, int32_t k, float* out_f32);
  int32_t (*hc_up_mix_fp8_bf16)(void* stream, const void* h_norm_bf16, const void* hc_down_bf16, int32_t down_stride, const void* up_fp8, const void* up_sf_f16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16);
  int32_t (*nvfp4_moe_topk_split_bf16)(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host, int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, int32_t phase, void* out_bf16);
  int32_t (*fp8_moe_topk_bf16)(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host, int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m, int32_t scale_block_k, int32_t scale_is_f16_x256, void* out_bf16);
  int32_t (*fp8_moe_topk_split_bf16)(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host, int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m, int32_t scale_block_k, int32_t scale_is_f16_x256, int32_t phase, void* out_bf16);
  int32_t (*dflash_grouped_conv_bf16)(void* stream, const void* x_bf16, const void* delta_bf16, const void* base_bf16, int32_t num_tokens, int32_t hidden_dim, int32_t block_size, int32_t taps, int32_t group_size, int32_t side, void* out_bf16);
  int32_t (*dflash_grouped_conv_add_bf16)(void* stream, const void* x_bf16, const void* delta_bf16, const void* base_bf16, int32_t num_tokens, int32_t hidden_dim, int32_t block_size, int32_t taps, int32_t group_size, int32_t side, void* inout_res_bf16);
  int32_t (*clamp_bf16)(void* stream, void* inout_bf16, int64_t num_elems, float min_val, float max_val);
  int32_t (*scatter_rows_ring_bf16)(void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_offset, void* dst_bf16, int32_t dst_stride, const int32_t* positions_dev, int32_t num_tokens, int32_t cols, int32_t ring_cap);
  int32_t (*split_gdn_in_bf16)(void* stream, const void* fused_bf16, int32_t num_tokens, int32_t conv_dim, int32_t val_dim, int32_t num_v_heads, void* qkv_out_bf16, void* z_out_bf16, void* b_out_bf16, void* a_out_bf16);
  int32_t (*split_qsa_in_bf16)(void* stream, const void* fused_bf16, int32_t num_tokens, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t idx_qk_dim, void* q_out_bf16, void* gate_out_bf16, void* k_out_bf16, void* v_out_bf16, void* idx_qk_out_bf16);
  int32_t (*shared_swiglu_split_bf16)(void* stream, const void* gu_s_bf16, int32_t num_tokens, int32_t inter_dim, void* gate_out_bf16, void* scalar_out_bf16);
  int32_t (*hc_inject_strided_bf16)(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16, int32_t inj_stride, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* inout_res_bf16);
  int32_t (*quantize_scatter_kv_fp8)(void* stream, const void* k_bf16, const void* v_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_kv_heads, int32_t head_dim, void* k_fp8_cache, void* k_sf_f16_cache, void* v_fp8_cache, void* v_sf_f16_cache);
  int32_t (*qsa_compress_groups_bf16)(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16, int32_t g0, int32_t num_new_groups, int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16);
  int32_t (*qsa_compress_tail_groups_bf16)(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16);
  int32_t (*qsa_compress_groups_ring_bf16)(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16, int32_t g0, int32_t num_new_groups, int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset, float eps, int32_t raw_ring_cap, void* idx_k_grp_bf16);
  int32_t (*qsa_compress_tail_groups_ring_bf16)(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset, float eps, int32_t raw_ring_cap, void* idx_k_grp_bf16);
  int32_t (*causal_conv1d_batched_bf16)(void* stream, const void* x_bf16, const void* w_bf16, void* state_pool_bf16, const int32_t* state_in_slots, const int32_t* state_out_slots, const int32_t* cu_tokens, int32_t num_seqs, int32_t channels, int32_t kernel_size, int32_t dilation, int32_t apply_silu, void* out_bf16);
  int32_t (*quantize_scatter_kv_fp8_shuttle)(void* stream, const void* k_bf16, const void* v_bf16, const int32_t* slot_mapping_dev, int32_t num_tokens, int32_t num_kv_heads, int32_t head_dim, const LoomKvShuttleView* shuttle);
  int32_t (*scatter_kv_bf16_shuttle)(void* stream, const void* k_bf16, const void* v_bf16, const int32_t* slot_mapping_dev, int32_t num_tokens, int32_t num_kv_heads, int32_t head_dim, const LoomKvShuttleView* shuttle);
  int32_t (*hc_inject_rmsnorm_plus1_mxfp8_bf16)(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16, int32_t inj_stride, const void* norm_weight_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, float eps, void* inout_h_bf16, void* out_hn_bf16, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*hc_inject_shared_rmsnorm_plus1_mxfp8_bf16)(void* stream, const void* routed_out_bf16, const void* shared_out_bf16, const void* shared_scalar_bf16, const void* raw_inj_bf16, int32_t inj_stride, const void* norm_weight_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, float eps, void* inout_h_bf16, void* out_hn_bf16, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*swiglu_split_bf16)(void* stream, const void* gu_bf16, int32_t num_tokens, int32_t inter_dim, void* out_bf16);
  int32_t (*nvfp4_moe_router_topk_bf16)(void* stream, const void* x_bf16, const float* router_logits_f32, const LoomNvfp4ExpertPtrs* experts_host, int32_t num_experts_total, int32_t norm_prob, int32_t* topk_ids_dev, float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16, const float** out_partial_dev_opt);
  int32_t (*spec_greedy_accept)(void* stream, const int32_t* target_argmax_dev, const int32_t* verify_toks_dev, int32_t draft_k, int32_t start_pos, LoomSpecPipeState* out_pipe_state_dev);
  int32_t (*gqa_attn_staged_l2)(void* stream, const LoomGqaStagedL2Desc* desc);
  int32_t (*gqa_attn_paged_fp8)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gqa_attn_paged_bf16)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gqa_attn_paged_fp8_shuttle)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gqa_attn_paged_bf16_shuttle)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gqa_attn_paged_splitk_shuttle)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gqa_attn_paged_mixed_splitk_shuttle)(void* stream, const LoomGqaPagedDesc* desc);
  int32_t (*gather_kv_pages_to_contiguous_shuttle)(void* stream, const LoomKvShuttleGatherDesc* desc);
  int32_t (*gqa_attn_bf16)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*gqa_attn_fp8)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*gqa_attn_dflash_bf16)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*gqa_attn_dflash_ring_bf16)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*gqa_attn_dflash_ring_ex_bf16)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*gqa_attn_dflash_ring_tc_splitk_bf16)(void* stream, const LoomGqaAttnDesc* desc);
  int32_t (*qsa_qkv_prep_bf16)(void* stream, const LoomQkvPrepDesc* desc);
  int32_t (*dflash_qkvg_prep_ring_bf16)(void* stream, const LoomQkvPrepDesc* desc);
  int32_t (*dflash_qkv_prep_ring_bf16)(void* stream, const LoomQkvPrepDesc* desc);
  int32_t (*qsa_compress_groups_paged_bf16)(void* stream, const LoomQsaCompressPagedDesc* desc);
  int32_t (*qsa_indexer_score_topk_paged)(void* stream, const LoomQsaIndexerPagedDesc* desc);
  int32_t (*split_gdn_conv1d_k4_pooled_bf16)(void* stream, const LoomSplitGdnConvDesc* desc);
  int32_t (*gated_delta_rule_batched_bf16)(void* stream, const LoomGatedDeltaRuleDesc* desc);
  int32_t (*gated_delta_rule_out_bf16)(void* stream, const LoomGatedDeltaRuleDesc* desc);
  int32_t (*gated_delta_rule_bf16)(void* stream, const LoomGatedDeltaRuleDesc* desc);
  int32_t (*moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16)(void* stream, const LoomMoePartialHcInjectDesc* desc);

  /* Optional SM120 / CUDA-only fused fast paths (nullable: NULL on Metal 4). */
  int32_t (*gemm_bf16_grid_splitk16_partial)(void* stream, const void* a_bf16, const void* b_bf16, int32_t m, int32_t n, int32_t k, float* out_partial_f32);
  int32_t (*gemm_fp8_w8a16_bf16)(void* stream, const void* a_bf16, const void* b_fp8_u8, const float* b_row_scales_f32, const void* bias_bf16_opt, int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_fp8_w8a16_f32out)(void* stream, const void* a_bf16, const void* b_fp8_u8, const float* b_row_scales_f32, int32_t m, int32_t n, int32_t k, float alpha, float beta, float* d_f32, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_mxfp8_decode_bf16)(void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b_fp8_u8, const float* b_row_scales_f32, const void* bias_bf16_opt, int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16);
  int32_t (*gemm_mxfp8_decode_grid_splitk16_partial)(void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b_fp8_u8, int32_t m, int32_t n, int32_t k, float* out_partial_f32);
  int32_t (*nvfp4_gemv_f32out)(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf_swizzled, float b_scale2, int32_t m, int32_t n, int32_t k, float* d_f32, void* act_scratch_opt);
  int32_t (*quantize_bf16_to_mxfp8)(void* stream, const void* a_bf16, int32_t m, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*quantize_bf16_to_nvfp4_weights_swizzled)(void* stream, const void* src_bf16, int32_t n, int32_t k, float weight_scale2, void* out_nvfp4, void* out_sf_swizzled);
  int32_t (*multilayer_gdn_rollback_bf16)(void* stream, const LoomQwen4GdnRollbackLayerDesc* layer_descs_dev, int32_t num_layers, const int32_t* state_slot_dev, const int32_t* cu_tokens_dev, int32_t conv_dim, int32_t num_k_heads, int32_t num_v_heads, int32_t key_head_dim, int32_t val_head_dim, float eps);
  int32_t (*sigmoid_gate_mul_mxfp8)(void* stream, const void* x_bf16, const void* gate_bf16, int32_t m, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*fp8_moe_topk_devptrs_bf16)(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_dev, int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m, int32_t scale_block_k, int32_t scale_is_f16_x256, uint32_t* expert_hits_dev, void* out_bf16);
  int32_t (*hc_up_mix_bf16_splitk16)(void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32, int32_t down_stride, const void* up_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* tmp_ds_scratch, void* out_bf16, void* out_inj_bf16_opt);
  int32_t (*hc_up_mix_fp8_splitk16_bf16)(void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32, const float* down_row_scales_f32, int32_t down_stride, const void* up_fp8, const void* up_sf_f16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16, void* out_inj_bf16_opt);
  int32_t (*hc_up_mix_fp8_splitk16_prequant_bf16)(void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32, const float* down_row_scales_f32, int32_t down_stride, const void* up_fp8, const void* up_sf_f16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* tmp_ds_scratch, void* out_bf16, void* out_inj_bf16_opt);
  int32_t (*nvfp4_moe_topk_devptrs_bf16)(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_dev, int32_t num_experts_total, int32_t w4a4_uniform, float uniform_gate_in_scale, const int32_t* topk_ids_dev, const float* topk_weights_dev, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, uint32_t* expert_hits_dev, void* out_bf16);
  int32_t (*rmsnorm_gated_mxfp8_bf16)(void* stream, const void* x_bf16, const void* gate_bf16, const void* weight_bf16, int32_t rows, int32_t dim, float eps, int32_t act_kind, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*rmsnorm_plus1_mxfp8_bf16)(void* stream, const void* x_bf16, const void* weight_bf16, int32_t rows, int32_t dim, int32_t weight_groups, float eps, void* out_bf16, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*shared_swiglu_mxfp8)(void* stream, const void* gu_s_bf16, int32_t num_tokens, int32_t inter_dim, void* out_fp8_u8, void* out_ue8m0_u8, void* out_scalar_bf16);
  int32_t (*swiglu_split_mxfp8)(void* stream, const void* gu_bf16, int32_t num_tokens, int32_t inter_dim, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*split_gdn_conv1d_k4_bf16)(void* stream, const LoomSplitGdnConvDesc* desc);
  int32_t (*hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16)(void* stream, const LoomHcUpMixSplitkDesc* desc);

  /* Optional Qwen4 multimodal vision & 3D Interleaved MRoPE ops (CUDA SM120 & Apple Metal 4). */
  int32_t (*vit_add_pos_embed_qwen4_bf16)(void* stream, void* inout_patches_bf16, const void* pos_embed_table_bf16, int32_t num_grid_per_side, int32_t grid_h, int32_t grid_w, int32_t merge_size, int32_t hidden_dim);
  int32_t (*vit_layernorm_bf16)(void* stream, const void* x_bf16, const void* weight_bf16, const void* bias_bf16, int32_t rows, int32_t dim, float eps, void* out_bf16);
  int32_t (*vit_gelu_bf16)(void* stream, void* inout_bf16, int64_t num_elems, int32_t approx_tanh);
  int32_t (*vit_qkv_split_rope2d_bf16)(void* stream, const void* qkv_bf16, const float* cos_f32, const float* sin_f32, int32_t seq_len, int32_t num_heads, int32_t head_dim, void* q_out_bf16, void* k_out_bf16, void* v_out_bf16);
  int32_t (*vit_bidirectional_attn_bf16)(void* stream, const void* q_bf16, const void* k_bf16, const void* v_bf16, int32_t seq_len, int32_t num_heads, int32_t head_dim, float scale, void* out_bf16);
  int32_t (*rope_neox_partial_mrope_bf16)(void* stream, void* x_bf16, const int32_t* mrope_pos3_dev, int32_t num_tokens, int32_t num_heads, int32_t head_dim, int32_t rotary_dim, int32_t mrope_s1, int32_t mrope_s2, float rope_theta);
  int32_t (*qsa_qkv_prep_mrope_bf16)(void* stream, const LoomQkvPrepMropeDesc* desc);
  int32_t (*qsa_compress_groups_mrope_bf16)(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16, const int32_t* grp_mrope_pos3_dev, int32_t g0, int32_t num_new_groups, int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim, int32_t mrope_s1, int32_t mrope_s2, float rope_theta, float eps, int32_t raw_ring_cap, void* idx_k_grp_bf16);
  int32_t (*qsa_compress_groups_paged_mrope_bf16)(void* stream, const LoomQsaCompressPagedMropeDesc* desc);
} LoomExtQwen4Ops;

#define LOOM_EXT_QWEN4_V1_BASE_SIZE \
  (offsetof(LoomExtQwen4Ops, hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16) + sizeof(void*))
#define LOOM_EXT_QWEN4_V2_VISION_SIZE \
  (offsetof(LoomExtQwen4Ops, qsa_compress_groups_paged_mrope_bf16) + sizeof(void*))

/* Returns static extension table on CUDA and Metal 4, or NULL on CPU-only stub. */
LOOM_DEVICE_API const LoomExtQwen4Ops* loom_dev_get_ext_qwen4(void);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EXT_QWEN4_H */
