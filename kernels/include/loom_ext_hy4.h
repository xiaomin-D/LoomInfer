#ifndef LOOM_EXT_HY4_H
#define LOOM_EXT_HY4_H

#include "loom_device_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Optional Extension: Hy4 / MLA / HiSparse / Engram / SM120 NVFP4
 *
 * Queried via loom_dev_get_ext_hy4(). Returns NULL on backends that do not
 * implement this extension (e.g., Apple Metal 4, CPU-only stub).
 * ABI versioning: POD `Loom*Desc` parameter structs do not carry an embedded
 * `struct_size`; adding, removing, or reordering fields in any `Loom*Desc`
 * struct requires bumping `LOOM_KERNEL_ABI_VERSION` in `loom_runtime.h`.
 * ============================================================================ */

#define LOOM_SWA_MXFP8_ROW_BYTES   608u
#define LOOM_DSA_MXFP8_ROW_BYTES   608u
#define LOOM_IDX_MXFP4_DATA_BYTES   64u
#define LOOM_IDX_MXFP4_SCALE_BYTES   4u

static inline size_t loom_mxfp8_kv_row_bytes(int32_t kv_rank, int32_t rope_dim) {
  const size_t raw = (size_t)kv_rank + (size_t)rope_dim +
                     (size_t)(kv_rank / 32) + (size_t)(rope_dim / 32);
  return (raw + 15u) & ~(size_t)15u;
}

typedef struct LoomNvfp4DecodeExpertDesc {
  const void* gate_w;
  const void* gate_sf;
  const void* up_w;
  const void* up_sf;
  const void* down_w;
  const void* down_sf;
  float gate_input_scale;
  float gate_alpha;
  float up_input_scale;
  float up_alpha;
  float down_input_scale;
  float down_alpha;
  int32_t row_start;
  int32_t m_e;
} LoomNvfp4DecodeExpertDesc;

/* Unified POD descriptor for all absorbed/sparse/dfly/tree MLA attention ops. */
typedef struct LoomMlaAttnDesc {
  const void* q_absorbed_bf16;
  const void* q_pe_bf16;
  int32_t q_pe_head_stride;
  int32_t q_pe_token_stride;
  const void* kv_c_cache;         /* BF16 kv_c, MXFP8 packed kv, hot_kv, or hist_kv */
  const void* k_pe_cache;         /* BF16 k_pe, hot_k_pe, or hist_k_pe (NULL for MXFP8) */
  const void* draft_kv_c;         /* Dfly draft kv_c / draft_kv_mxfp8 (NULL if non-dfly) */
  const void* draft_k_pe;         /* Dfly draft k_pe (NULL for MXFP8 or non-dfly) */
  const int32_t* q_positions_dev;
  const int32_t* slots_dev;       /* Sparse active_gpu_slots_dev or dfly hist_slots_dev */
  const int32_t* kv_len_dev;      /* Device-side kv_len / hist_len (devlen variants) */
  const float* sinks_f32;
  const uint64_t* tree_mask_dev;  /* Tree attention bitmask (tree variant only) */
  int32_t num_q_tokens;
  int32_t kv_len;                 /* kv_len / k_tokens / hist_len / kv_len_val */
  int32_t capacity;               /* ring_cap / hot_capacity / hist_cap */
  int32_t slots_row_stride;       /* Sparse slots_row_stride */
  int32_t num_heads;
  int32_t kv_lora_rank;
  int32_t qk_rope_dim;
  int32_t sliding_window;
  float attn_scale;
  bool causal_draft;
  void* out_latent_bf16;
} LoomMlaAttnDesc;

/* Descriptor for fused small-M NVFP4 SwiGLU MLP. */
typedef struct LoomNvfp4MlpSmallMDesc {
  const void* x_bf16;
  int32_t m;
  int32_t hidden_dim;
  int32_t inter_dim;
  const void* gate_w;
  const void* gate_sf;
  float gate_input_scale;
  float gate_alpha;
  const void* up_w;
  const void* up_sf;
  float up_input_scale;
  float up_alpha;
  const void* down_w;
  const void* down_sf;
  float down_input_scale;
  float down_alpha;
  float swiglu_limit;
  void* scratch_x_q_bf16;
  void* scratch_x_q_up_bf16;
  void* scratch_mid_bf16;
  void* out_bf16;
} LoomNvfp4MlpSmallMDesc;

/* Descriptor for NVFP4 decode MoE FP64 accumulation (add or overwrite). */
typedef struct LoomNvfp4DecodeMoeDesc {
  const void* x_lat_bf16;
  const LoomNvfp4DecodeExpertDesc* h_experts;
  int32_t num_experts;
  const int32_t* h_row_to_tok;
  const float* h_row_weights;
  int32_t total_rows;
  int32_t num_tokens;             /* Used by nvfp4_decode_moe_set_f64 */
  int32_t hidden_dim;
  int32_t inter_dim;
  float swiglu_limit;
  void* scratch_x_q_bf16;
  void* scratch_x_q_up_bf16;
  void* scratch_mid_bf16;
  void* scratch_down_bf16;
  double* out_acc_f64;
} LoomNvfp4DecodeMoeDesc;

/* Descriptor for one packed uint4b8 INT4-g128 routed expert (Hy4.1-Flash). */
typedef struct LoomInt4DecodeExpertDesc {
  const void* gate_w;          /* uint32_t [inter_dim, hidden_dim / 8] packed uint4b8 */
  const void* gate_s;          /* BF16 [inter_dim, hidden_dim / 128] group-128 scales */
  const void* up_w;            /* uint32_t [inter_dim, hidden_dim / 8] packed uint4b8 */
  const void* up_s;            /* BF16 [inter_dim, hidden_dim / 128] group-128 scales */
  const void* down_w;          /* uint32_t [hidden_dim, inter_dim / 8] packed uint4b8 */
  const void* down_s;          /* BF16 [hidden_dim, inter_dim / 128] group-128 scales */
  int32_t row_start;
  int32_t m_e;
} LoomInt4DecodeExpertDesc;

/* Descriptor for INT4-g128 decode MoE FP64 accumulation (add or overwrite). */
typedef struct LoomInt4DecodeMoeDesc {
  const void* x_lat_bf16;
  const LoomInt4DecodeExpertDesc* h_experts;
  int32_t num_experts;
  const int32_t* h_row_to_tok;
  const float* h_row_weights;
  int32_t total_rows;
  int32_t num_tokens;          /* When > 0, both set and add validate every token index against this bound. */
  int32_t hidden_dim;
  int32_t inter_dim;
  float swiglu_limit;
  bool emulate_w4a8;           /* Dynamic per-token FP8 E4M3 activation quant matching W4A8 */
  void* scratch_x_bf16;        /* >= [num_tokens, hidden_dim] BF16 */
  float* scratch_x_scales_f32; /* >= [num_tokens] FP32 per-token scales */
  void* scratch_mid_bf16;      /* >= [total_rows, inter_dim] BF16 */
  float* scratch_mid_scales_f32;/* >= [total_rows] FP32 per-row scales */
  void* scratch_down_bf16;     /* >= [total_rows, hidden_dim] BF16 */
  double* out_acc_f64;         /* [num_tokens, hidden_dim] FP64 */
} LoomInt4DecodeMoeDesc;

typedef struct LoomExtHy4Ops {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t (*quantize_bf16_to_nvfp4)(void* stream, const void* x_bf16, int32_t m, int32_t k, float input_scale, void* out_e2m1, void* out_scales_swizzled);
  int32_t (*nvfp4_gemm)(void* stream, const void* act_nvfp4, const void* act_scales_swizzled, const void* weight_nvfp4, const void* weight_scales_swizzled, int32_t m, int32_t n, int32_t k, float alpha, void* out_bf16);
  int32_t (*nvfp4_grouped_gemm)(void* stream, const void* act_nvfp4, const void* act_scales_swizzled, const void* weights_nvfp4, const void* weight_scales_swizzled, const float* alphas, const int32_t* expert_offsets, int32_t num_experts, int32_t n_dim, int32_t k_dim, void* out_bf16);
  int32_t (*nvfp4_grouped_gemm_ptrs)(void* stream, const void* act_nvfp4, const void* act_scales_swizzled, const void* const* weight_ptrs, const void* const* weight_scale_ptrs, const float* alphas, const int32_t* expert_offsets, int32_t num_experts, int32_t n_dim, int32_t k_dim, void* out_bf16);
  int32_t (*hisparse_resolve)(void* stream, const int32_t* topk_logical_pos, int32_t k_tokens, int32_t* logical_to_slot, uint64_t* slot_last_used, int32_t* slot_logical_pos, int32_t hot_capacity, uint64_t step_id, int32_t* out_gpu_slots, int32_t* out_miss_host_pos, int32_t* out_miss_gpu_slots, int32_t* out_miss_count);
  int32_t (*engram_lookup_norm)(void* stream, const void* gathered_fp8, const void* gathered_scale_bf16, const uint8_t* live_head_mask, const void* lookup_norm_bf16, int32_t num_tokens, int32_t num_heads, int32_t head_dim, void* out_bf16);
  int32_t (*engram_gated_update)(void* stream, const void* hidden_bf16, const void* proj_bf16, const uint8_t* token_live, const void* key_norm_bf16, const void* query_norm_bf16, const void* pre_gamma_bf16, const void* hc_scales_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* out_hidden_bf16);
  int32_t (*gemm_bf16_f32w_f32out)(void* stream, const void* a_bf16, const float* b_f32, int32_t m, int32_t n, int32_t k, float* d_f32);
  int32_t (*gemm_strided_batched_bf16)(void* stream, const void* a_bf16, int64_t lda, int64_t stride_a, const void* b_bf16, int64_t ldb, int64_t stride_b, bool trans_b, int32_t m, int32_t n, int32_t k, int32_t batch_count, void* d_bf16, int64_t ldd, int64_t stride_d);
  int32_t (*rmsnorm_strided_bf16)(void* stream, const void* x_bf16, int32_t x_stride, const void* weight_bf16, int32_t rows, int32_t dim, float eps, void* out_bf16, int32_t out_stride);
  int32_t (*ihc_pre)(void* stream, const void* residual_bf16, const float* hc_fn_f32, const float* hc_scale_f32, const float* hc_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float magnitude, float hc_eps, float norm_eps, void* out_reduced_bf16, float* out_post_gates_f32);
  int32_t (*ihc_post)(void* stream, const void* subblock_out_bf16, const float* post_gates_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, void* inout_residual_bf16);
  int32_t (*ihc_head)(void* stream, const void* residual_bf16, const float* hc_head_fn_f32, const float* hc_head_scale_f32, const float* hc_head_base_f32, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float hc_eps, float norm_eps, void* out_bf16);
  int32_t (*rope_interleaved_bf16)(void* stream, void* x_bf16, const int32_t* positions_dev, int32_t num_tokens, int32_t num_heads, int32_t head_stride, int32_t token_stride, int32_t rope_offset, int32_t rope_dim, float rope_theta);
  int32_t (*moe_router_sigmoid_topk)(void* stream, const float* logits_f32, const float* e_score_bias_f32, int32_t num_tokens, int32_t num_experts, int32_t top_k, bool norm_topk_prob, float routed_scaling_factor, int32_t* out_topk_ids, float* out_topk_weights);
  int32_t (*gather_rows_bf16)(void* stream, const void* src_bf16, const int32_t* row_indices_dev, int32_t num_out_rows, int32_t dim, void* dst_bf16);
  int32_t (*quantize_bf16_to_nvfp4_grouped)(void* stream, const void* x_bf16, const int32_t* expert_offsets, const float* input_scales, int32_t num_experts, int32_t k, void* out_e2m1, void* out_scales_swizzled);
  int32_t (*scatter_weighted_add_bf16_to_f32)(void* stream, const void* src_bf16, const int32_t* row_to_token_dev, const float* weights_dev, int32_t num_rows, int32_t dim, float* inout_acc_f32);
  int32_t (*add_f32_to_bf16)(void* stream, const float* a_f32, const float* b_f32, int64_t num_elems, void* dst_bf16);
  int32_t (*scatter_weighted_add_bf16_to_f64)(void* stream, const void* src_bf16, const int32_t* row_to_token_dev, const float* weights_dev, int32_t num_rows, int32_t dim, double* inout_acc_f64);
  int32_t (*add_f64_to_bf16)(void* stream, const double* a_f64, const double* b_f64, int64_t num_elems, void* dst_bf16);
  int32_t (*hisparse_scatter_kv)(void* stream, const void* src_kv_c_bf16, const void* src_k_pe_bf16, const int32_t* miss_gpu_slots_dev, int32_t miss_count, int32_t kv_lora_rank, int32_t qk_rope_dim, void* dst_hot_kv_c_bf16, void* dst_hot_k_pe_bf16);
  int32_t (*indexer_pool_groups_bf16)(void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32, const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16, const int32_t* group_positions_dev, int32_t num_groups, int32_t ratio, float eps, float rope_theta, void* out_group_keys_bf16);
  int32_t (*indexer_score_topk)(void* stream, const void* q_bf16, const float* head_weights_f32, const void* group_keys_bf16, const int32_t* q_positions_dev, int32_t num_q, int32_t num_heads, int32_t total_groups, int32_t ratio, int32_t group_budget, float* scores_scratch_f32, int32_t* out_topk_logical_dev);
  int32_t (*gated_residual_add_bf16)(void* stream, const void* a_bf16, const void* gate_bf16, const void* b_bf16, int32_t rows, int32_t dim, void* out_bf16);
  int32_t (*ihc_pre_rmsnorm)(void* stream, const void* residual_bf16, const float* hc_fn_f32, const float* hc_scale_f32, const float* hc_base_f32, const void* rms_weight_bf16, int32_t num_tokens, int32_t hc_mult, int32_t hidden_dim, float magnitude, float hc_eps, float norm_eps, void* out_reduced_bf16, void* out_normed_bf16, float* out_post_gates_f32);
  int32_t (*kv_norm_rope_write_devpos)(void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* positions_dev, const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim, float eps, float rope_theta, void* dst_kv_c_bf16, void* dst_k_pe_bf16);
  int32_t (*quantize_bf16_to_fp8_rowwise)(void* stream, const void* src_bf16, int32_t n, int32_t k, void* out_fp8_u8, float* out_row_scales_f32);
  int32_t (*dequant_fp8_rowwise_to_bf16)(void* stream, const void* src_fp8_u8, const float* row_scales_f32, int32_t n, int32_t k, void* out_bf16);
  int32_t (*gemm_fp8_w8a16_bf16)(void* stream, const void* a_bf16, const void* b_fp8_u8, const float* b_row_scales_f32, const void* bias_bf16_opt, int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_fp8_w8a16_f32out)(void* stream, const void* a_bf16, const void* b_fp8_u8, const float* b_row_scales_f32, int32_t m, int32_t n, int32_t k, float alpha, float beta, float* d_f32, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_strided_batched_fp8_w8a16_bf16)(void* stream, const void* a_bf16, int64_t lda, int64_t stride_a, const void* b_fp8_u8, const float* b_row_scales_f32, int32_t m, int32_t n, int32_t k, int32_t batch_count, void* d_bf16, int64_t ldd, int64_t stride_d, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_fp8_w8a16_dual_bf16)(void* stream, const void* a_bf16, const void* b1_fp8_u8, const float* b1_row_scales_f32, int32_t n1, void* d1_bf16, const void* b2_fp8_u8, const float* b2_row_scales_f32, int32_t n2, void* d2_bf16, int32_t m, int32_t k);
  int32_t (*kv_norm_rope_write_mxfp8_devpos)(void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* positions_dev, const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim, int32_t ring_cap, float eps, float rope_theta, void* dst_mxfp8_rows);
  int32_t (*hisparse_scatter_kv_mxfp8)(void* stream, const void* src_mxfp8_rows, const int32_t* miss_gpu_slots_dev, int32_t miss_count, int32_t row_bytes, void* dst_hot_mxfp8_rows);
  int32_t (*indexer_pool_groups_mxfp4)(void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32, const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16, const int32_t* group_positions_dev, int32_t num_groups, int32_t ratio, float eps, float rope_theta, void* out_group_keys_fp4, void* out_group_keys_ue8m0);
  int32_t (*indexer_score_topk_mxfp4)(void* stream, const void* q_bf16, const float* head_weights_f32, const void* group_keys_fp4, const void* group_keys_ue8m0, const int32_t* q_positions_dev, int32_t num_q, int32_t num_heads, int32_t total_groups, int32_t ratio, int32_t group_budget, float* scores_scratch_f32, int32_t* out_topk_logical_dev);
  int32_t (*topk_prob_f32)(void* stream, const float* logits_f32, int32_t num_rows, int32_t vocab_size, int32_t topk, int32_t* out_ids_dev, float* out_probs_dev);
  int32_t (*hisparse_map_slots_gpu)(void* stream, const int32_t* topk_logical, const int32_t* logical_to_slot, int32_t num_entries, int32_t host_cap, int32_t* out_active_slots, int32_t* out_miss_count_dev);
  int32_t (*hisparse_update_slot_map_gpu)(void* stream, int32_t* logical_to_slot, const int32_t* patch_pos, const int32_t* patch_slot, int32_t num_patches, int32_t host_cap);
  int32_t (*quantize_bf16_to_nvfp4_weights_swizzled)(void* stream, const void* src_bf16, int32_t n, int32_t k, float weight_scale2, void* out_nvfp4, void* out_sf_swizzled);
  int32_t (*nvfp4_gemv_f32out)(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf_swizzled, float b_scale2, int32_t m, int32_t n, int32_t k, float* d_f32, void* act_scratch_opt);
  int32_t (*quantize_bf16_to_mxfp8)(void* stream, const void* a_bf16, int32_t m, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*sigmoid_gate_mul_mxfp8)(void* stream, const void* x_bf16, const void* gate_bf16, int32_t m, int32_t k, void* out_fp8_u8, void* out_ue8m0_u8);
  int32_t (*gemm_mxfp8_decode_bf16)(void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b_fp8_u8, const float* b_row_scales_f32, const void* bias_bf16_opt, int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16);
  int32_t (*gemm_mxfp8_decode_dual_bf16)(void* stream, const void* a_fp8_u8, const void* a_ue8m0_u8, const void* b1_fp8_u8, const float* b1_row_scales_f32, int32_t n1, void* d1_bf16, const void* b2_fp8_u8, const float* b2_row_scales_f32, int32_t n2, void* d2_bf16, int32_t m, int32_t k);
  int32_t (*mla_absorbed_attn_bf16)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_attn_bf16_devlen)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_attn_mxfp8_devlen)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_attn_mxfp8_tree)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_sparse_attn_bf16)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_sparse_attn_mxfp8)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_dfly_attn_bf16)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_dfly_attn_bf16_devlen)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*mla_absorbed_dfly_attn_mxfp8_devlen)(void* stream, const LoomMlaAttnDesc* desc);
  int32_t (*nvfp4_mlp_small_m)(void* stream, const LoomNvfp4MlpSmallMDesc* desc);
  int32_t (*nvfp4_decode_moe_f64)(void* stream, const LoomNvfp4DecodeMoeDesc* desc);
  int32_t (*nvfp4_decode_moe_set_f64)(void* stream, const LoomNvfp4DecodeMoeDesc* desc);
  int32_t (*engram_lookup_norm_bf16)(void* stream, const void* gathered_bf16, const uint8_t* live_head_mask, const void* lookup_norm_bf16, int32_t num_tokens, int32_t num_heads, int32_t head_dim, void* out_bf16);
  int32_t (*dequant_fp8_block128_to_bf16)(void* stream, const void* src_fp8_u8, const void* block_scales_bf16, int32_t n, int32_t k, void* out_bf16);
  int32_t (*gemm_fp8_block128_bf16)(void* stream, const void* a_bf16, const void* b_fp8_u8, const void* b_block_scales_bf16, const void* bias_bf16_opt, int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16, void* dequant_scratch_bf16_opt);
  int32_t (*gemm_fp8_block128_f32out)(void* stream, const void* a_bf16, const void* b_fp8_u8, const void* b_block_scales_bf16, int32_t m, int32_t n, int32_t k, float alpha, float beta, float* d_f32, void* dequant_scratch_bf16_opt);
  int32_t (*dequant_int4_g128_to_bf16)(void* stream, const void* src_i32_packed, const void* group_scales_bf16, int32_t n, int32_t k, void* out_bf16);
  /* With emulate_w4a8 = true, small-M calls (m <= 8) and scratch-free m > 8
   * calls (tiled in <= 8-row slices when dequant_scratch_bf16_opt == NULL) use
   * a fixed 256 KiB per-(device, stream) activation scratch whenever
   * align64(2 * chunk_m * k) + align64(4 * chunk_m) <= 256 KiB. Any slice
   * exceeding 256 KiB (including m <= 8 with large k) or any m > 8 call with
   * dequant_scratch_bf16_opt != NULL uses a separate growable per-(device,
   * stream) scratch, so m > 8 calls with dequant_scratch_bf16_opt do not
   * invalidate captured graphs using the fixed 256 KiB slot. Before CUDA Graph
   * capture on `stream`, pre-warm that fixed 256 KiB slot outside capture with
   * m == 0, emulate_w4a8 = true, and positive n, k (tensor pointers may be
   * NULL); m == 0 warmup does not cover the growable fallback. */
  int32_t (*int4_g128_gemm_bf16)(void* stream, const void* a_bf16, const void* b_i32_packed, const void* b_group_scales_bf16, int32_t m, int32_t n, int32_t k, bool emulate_w4a8, float alpha, float beta, void* d_bf16, void* dequant_scratch_bf16_opt);
  int32_t (*int4_g128_gemm_f32out)(void* stream, const void* a_bf16, const void* b_i32_packed, const void* b_group_scales_bf16, int32_t m, int32_t n, int32_t k, bool emulate_w4a8, float alpha, float beta, float* d_f32, void* dequant_scratch_bf16_opt);
  int32_t (*int4_g128_decode_moe_f64)(void* stream, const LoomInt4DecodeMoeDesc* desc);
  int32_t (*int4_g128_decode_moe_set_f64)(void* stream, const LoomInt4DecodeMoeDesc* desc);
  int32_t (*dfly_confidence_sigmoid_bf16)(void* stream, const void* hidden_bf16, const void* lc_low_bf16_opt, const void* proj_w_bf16, const void* proj_b_bf16_opt, int32_t hidden_dim, int32_t lc_rank, float* out_prob_f32);
  /* Optional W4A8 layer sequence on one stream. First group quantizes all
   * num_tokens (1..8), clears LOOM_HY4_INT4_COMPLETION_COUNT uint32_t
   * counters in completion_counts and sets the output. Subsequent groups
   * reuse the unchanged x scratch and counters and add to the output.
   * total_rows <= 0 or split_row outside [0, total_rows) returns -1.
   * Use split_row = 0 for one FP64 partial. A nonzero split retains two
   * separately accumulated partials and requires the inline limits of
   * <= LOOM_HY4_INT4_COMPLETION_COUNT experts and <= 128 rows, else -1. */
  int32_t (*int4_g128_decode_layer_f64)(void* stream, const LoomInt4DecodeMoeDesc* desc, bool first_group, uint32_t* completion_counts, int32_t split_row);
  /* Hy4 / Hy4.1-Flash native vision tower & Interleaved 3D MRoPE callbacks. */
  int32_t (*vit_add_pos_embed_bilinear_bf16)(void* stream, void* inout_patches_bf16, const void* pos_embed_table_bf16, int32_t pos_edge, int32_t grid_h, int32_t grid_w, int32_t hidden_dim);
  int32_t (*vit_layernorm_bf16)(void* stream, const void* x_bf16, const void* weight_bf16, const void* bias_bf16, int32_t rows, int32_t dim, float eps, void* out_bf16);
  int32_t (*vit_gelu_exact_bf16)(void* stream, void* inout_bf16, int64_t num_elems);
  int32_t (*vit_bidirectional_attn_bf16)(void* stream, const void* q_bf16, const void* k_bf16, const void* v_bf16, int32_t seq_len, int32_t num_heads, int32_t head_dim, float scale, void* out_bf16);
  int32_t (*vit_patch_merge_2x2_bf16)(void* stream, const void* in_bf16, int32_t grid_h, int32_t grid_w, int32_t hidden_dim, int32_t merge_size, void* out_bf16);
  int32_t (*vit_append_image_newline_bf16)(void* stream, const void* in_bf16, const void* newline_bf16, int32_t merged_h, int32_t merged_w, int32_t out_dim, void* out_bf16);
  int32_t (*rope_mrope_interleaved_bf16)(void* stream, void* x_bf16, const int32_t* mrope_pos3_dev, int32_t num_tokens, int32_t num_heads, int32_t head_stride, int32_t token_stride, int32_t rope_offset, int32_t rope_dim, int32_t mrope_s1, int32_t mrope_s2, float rope_theta);
  int32_t (*kv_norm_mrope_write_devpos)(void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* mrope_pos3_dev, const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim, int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta, void* dst_kv_c_bf16, void* dst_k_pe_bf16);
  int32_t (*kv_norm_mrope_write_mxfp8_devpos)(void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* mrope_pos3_dev, const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim, int32_t ring_cap, int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta, void* dst_mxfp8_rows);
  int32_t (*indexer_pool_groups_mrope_bf16)(void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32, const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16, const int32_t* group_mrope_pos3_dev, int32_t num_groups, int32_t ratio, int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta, void* out_group_keys_bf16);
  int32_t (*indexer_pool_groups_mrope_mxfp4)(void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32, const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16, const int32_t* group_mrope_pos3_dev, int32_t num_groups, int32_t ratio, int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta, void* out_group_keys_fp4, void* out_group_keys_ue8m0);
} LoomExtHy4Ops;

/* Size including all Hy4 / Hy4.1-Flash vision tower & 3D MRoPE callbacks (frozen through final vision callback). */
#define LOOM_EXT_HY4_V2_VISION_SIZE \
  (offsetof(LoomExtHy4Ops, indexer_pool_groups_mrope_mxfp4) + sizeof(void*))

/* Size through optional W4A8 layer batching (before vision callbacks). */
#define LOOM_EXT_HY4_V2_LAYER_SIZE offsetof(LoomExtHy4Ops, vit_add_pos_embed_bilinear_bf16)

/* Size through the original Hy4.1 callbacks, before optional layer batching. */
#define LOOM_EXT_HY4_V2_INT4_SIZE offsetof(LoomExtHy4Ops, int4_g128_decode_layer_f64)
#define LOOM_HY4_INT4_COMPLETION_COUNT 96u

/* Minimum struct_size for pre-Hy4.1 v2 extension tables (all legacy NVFP4/HiSparse/Muse fields). */
#define LOOM_EXT_HY4_V2_LEGACY_SIZE offsetof(LoomExtHy4Ops, engram_lookup_norm_bf16)

/* Returns static extension table on CUDA backends, or NULL if unsupported. */
LOOM_DEVICE_API const LoomExtHy4Ops* loom_dev_get_ext_hy4(void);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_EXT_HY4_H */
