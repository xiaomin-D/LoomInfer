#ifndef LOOM_EXT_DSV41_H
#define LOOM_EXT_DSV41_H

#include "loom_device_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Optional Extension: DSV4.1 / CSA2 / MXFP4 MoE / mHC / DSpark
 *
 * Queried via loom_dev_get_ext_dsv41(). Returns NULL on backends that do not
 * implement this extension (e.g., Apple Metal 4, CPU-only stub).
 * ABI versioning: POD `Loom*Desc` parameter structs do not carry an embedded
 * `struct_size`; adding, removing, or reordering fields in any `Loom*Desc`
 * struct requires bumping `LOOM_KERNEL_ABI_VERSION` in `loom_runtime.h`.
 * ============================================================================ */

typedef struct LoomMxfp4ExpertPtrs {
  const void* w1_fp4;   /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const void* w1_scale; /* [inter_dim, hidden_dim / 32] UE8M0 */
  const void* w3_fp4;   /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const void* w3_scale; /* [inter_dim, hidden_dim / 32] UE8M0 */
  const void* w2_fp4;   /* [hidden_dim, inter_dim / 2] packed E2M1 */
  const void* w2_scale; /* [hidden_dim, inter_dim / 32] UE8M0 */
} LoomMxfp4ExpertPtrs;

static inline size_t loom_dsv41_mxfp8_kv_row_bytes(int32_t dim) {
  return (size_t)dim + (size_t)(dim / 32);
}

static inline size_t loom_dsv41_nvfp4_kv_row_bytes(int32_t dim) {
  return (size_t)(dim / 2) + (size_t)(dim / 16);
}

static inline size_t loom_dsv41_mxfp4_kv_row_bytes(int32_t dim) {
  return (size_t)(dim / 2) + (size_t)(dim / 32);
}

/* Unified POD descriptor for DSV4.1 indexer top-k scoring (BF16 / MXFP4 / devpos). */
typedef struct LoomDsv41IndexerDesc {
  const void* q_bf16;
  const void* k_cache;            /* BF16 or packed MXFP4 */
  const void* weights_bf16;
  const int32_t* start_pos_dev;   /* Device start_pos (devpos variant only) */
  int32_t start_pos;              /* Host start_pos (non-devpos variants) */
  int32_t num_tokens;
  int32_t compress_ratio;
  int32_t compress_total;         /* compress_total (or scores_stride for devpos) */
  int32_t index_n_heads;
  int32_t index_head_dim;
  int32_t index_topk;
  int32_t is_candidate_source;
  int32_t uses_candidates;
  int32_t candidate_topk_blocks;
  int32_t candidate_block_size;
  float* scratch_scores_f32;
  uint8_t* candidates_mask_u8;
  int32_t* out_topk_idxs;
} LoomDsv41IndexerDesc;

/* Unified POD descriptor for DSV4.1 sparse attention (BF16 or MXFP8+NVFP4 packed). */
typedef struct LoomDsv41SparseAttnDesc {
  const void* q_bf16;
  const void* kv_win;             /* BF16 or packed MXFP8 */
  int32_t win_len;
  const void* kv_new;             /* BF16 or packed MXFP8 */
  const void* kv_comp;            /* BF16 or packed NVFP4 */
  const float* attn_sink_f32;
  const int32_t* win_idxs_dev;
  int32_t win_k;
  const int32_t* comp_idxs_dev;
  int32_t comp_k;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;
  float softmax_scale;
  void* out_bf16;
} LoomDsv41SparseAttnDesc;

typedef struct LoomExtDsv41Ops {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t (*act_quant_mxfp8)(void* stream, const void* x_bf16, int32_t rows, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*act_quant_inplace_bf16)(void* stream, void* inout_bf16, int32_t rows, int32_t k, int32_t mode);
  int32_t (*fp8_b32_gemm_bf16)(void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b_fp8_u8, const void* b_ue8m0_32x32_u8, int32_t m, int32_t n, int32_t k, float beta, void* out_bf16);
  int32_t (*wo_a_grouped_mxfp8_bf16)(void* stream, const void* o_fp8_u8, const void* o_ue8m0_u8, const void* wo_a_fp8_u8, const void* wo_a_ue8m0_u8, int32_t num_tokens, int32_t o_groups, int32_t o_lora_rank, int32_t group_k, void* out_bf16);
  int32_t (*reduce_moe_slots_bf16)(void* stream, const void* slot_outs_bf16, const void* shared_bf16, int32_t num_tokens, int32_t top_k, int32_t hidden_dim, void* out_bf16);
  int32_t (*reduce_moe_hc_post_bf16)(void* stream, const void* slot_outs_bf16, const void* shared_bf16, const void* residual_bf16, const float* post_f32, const float* comb_f32, int32_t num_tokens, int32_t top_k, int32_t hc_mult, int32_t hidden_dim, void* out_x_bf16);
  int32_t (*clamped_swiglu_bf16)(void* stream, const void* gate_bf16, const void* up_bf16, int64_t num_elems, float swiglu_limit, void* out_bf16);
  int32_t (*hc_mixes)(void* stream, const void* x_bf16, const float* hc_fn_f32, const float* hc_scale_f32, const float* hc_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float norm_eps, int32_t sinkhorn_iters, float hc_eps, float* scratch_mixes_f32, float* out_pre_f32, float* out_post_f32, float* out_comb_f32);
  int32_t (*hc_pre_bf16)(void* stream, const void* x_bf16, const float* pre_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_bf16);
  int32_t (*hc_pre_rmsnorm_bf16)(void* stream, const void* x_bf16, const float* pre_f32, const void* norm_weight_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float eps, void* out_pre_bf16, void* out_norm_bf16, void* out_fp8, void* out_ue8m0);
  int32_t (*hc_post_bf16)(void* stream, const void* sub_out_bf16, const void* residual_bf16, const float* post_f32, const float* comb_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_x_bf16);
  int32_t (*hc_mean_bf16)(void* stream, const void* x_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_bf16);
  int32_t (*rope_tail_complex_bf16)(void* stream, void* x_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_heads, int32_t head_dim, int32_t rope_dim, const float* cos_table_f32, const float* sin_table_f32, int32_t inverse);
  int32_t (*gate_sqrtsoftplus_topk)(void* stream, const float* logits_f32, const float* bias_f32, int32_t num_tokens, int32_t num_experts, int32_t top_k, float gate_temp, float route_scale, int32_t* out_topk_ids, float* out_topk_weights);
  int32_t (*engram_dequant_mxfp8_bf16)(void* stream, const void* raw_fp8_u8, const void* raw_ue8m0_u8, int32_t num_rows, int32_t cols, void* out_bf16);
  int32_t (*engram_gate_add_bf16)(void* stream, void* inout_h_bf16, const void* kv_bf16, const float* qk_weight_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float norm_eps);
  int32_t (*compressor_ratio2_pool)(void* stream, const float* kv_f32, const float* gate_f32, float* state_kv_f32, float* state_score_f32, int32_t start_pos, int32_t num_tokens, int32_t head_dim, void* out_pooled_bf16);
  int32_t (*dspark_markov_step)(void* stream, float* inout_logits_f32, const void* markov_embed_table_bf16, const void* markov_head_bf16, const int32_t* prev_tok_dev, int32_t vocab_size, int32_t markov_rank, void* out_markov_embed_bf16, int32_t* out_next_tok_dev);
  int32_t (*build_win_idxs_devpos)(void* stream, const int32_t* start_pos_dev, int32_t num_tokens, int32_t win_len, int32_t mode, int32_t* out_win_idxs);
  int32_t (*compressor_ratio2_pool_devpos)(void* stream, const float* kv_f32, const float* gate_f32, float* state_kv_f32, float* state_score_f32, const int32_t* start_pos_dev, int32_t num_tokens, int32_t head_dim, int32_t max_new, void* out_pooled_bf16, int32_t* out_comp_pos);
  int32_t (*dspark_confidence_probs)(void* stream, const void* hidden_bf16, const void* markov_emb_bf16, const float* conf_proj_f32, int32_t block_size, int32_t hidden_dim, int32_t markov_rank, float* out_probs_f32);
  int32_t (*quant_pack_mxfp8_kv)(void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_mxfp8);
  int32_t (*quant_pack_nvfp4_kv)(void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_nvfp4);
  int32_t (*quant_pack_nvfp4_kv_devpos)(void* stream, const void* src_bf16, const int32_t* start_pos_dev, int32_t num_tokens, int32_t compress_ratio, int32_t dim, void* dst_cache_nvfp4);
  int32_t (*quant_pack_mxfp4_kv)(void* stream, const void* src_bf16, int32_t rows, int32_t dim, void* dst_mxfp4);
  int32_t (*quant_pack_mxfp4_kv_devpos)(void* stream, const void* src_bf16, const int32_t* start_pos_dev, int32_t num_tokens, int32_t compress_ratio, int32_t dim, void* dst_cache_mxfp4);
  int32_t (*write_ring_kv_bytes_devpos)(void* stream, const void* src_rows, const int32_t* start_pos_dev, int32_t num_tokens, int32_t win_len, int32_t row_bytes, void* dst_ring_rows);
  int32_t (*commit_verify_kv_batch)(void* stream, const void* const* win_src_ptrs, void* const* win_dst_ptrs, int32_t num_win_layers, int32_t accepted_count, int32_t start_pos, int32_t win_len, int32_t win_row_bytes, const void* const* comp_src_ptrs, void* const* comp_dst_ptrs, int32_t num_comp_copies, int32_t comp_row_bytes);
  int32_t (*gemm_bf16_f32w_f32out)(void* stream, const void* a_bf16, const float* b_f32, int32_t m, int32_t n, int32_t k, float* d_f32);
  int32_t (*gemm_strided_batched_bf16)(void* stream, const void* a_bf16, int64_t lda, int64_t stride_a, const void* b_bf16, int64_t ldb, int64_t stride_b, bool trans_b, int32_t m, int32_t n, int32_t k, int32_t batch_count, void* d_bf16, int64_t ldd, int64_t stride_d);
  int32_t (*mxfp4_moe_assigns_bf16)(void* stream, const LoomRoutedMoeDesc* desc);
  int32_t (*indexer_score_topk)(void* stream, const LoomDsv41IndexerDesc* desc);
  int32_t (*indexer_score_topk_mxfp4)(void* stream, const LoomDsv41IndexerDesc* desc);
  int32_t (*indexer_score_topk_mxfp4_devpos)(void* stream, const LoomDsv41IndexerDesc* desc);
  int32_t (*sparse_attn_bf16)(void* stream, const LoomDsv41SparseAttnDesc* desc);
  int32_t (*sparse_attn_packed)(void* stream, const LoomDsv41SparseAttnDesc* desc);
} LoomExtDsv41Ops;

/* Returns static extension table on CUDA backends, or NULL if unsupported. */
LOOM_DEVICE_API const LoomExtDsv41Ops* loom_dev_get_ext_dsv41(void);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EXT_DSV41_H */
