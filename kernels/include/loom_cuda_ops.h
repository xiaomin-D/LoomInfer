#ifndef LOOM_CUDA_OPS_H
#define LOOM_CUDA_OPS_H

#include "loom_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Portable pure-C GPU Kernel Package ABI (libloom_cuda_ops.so).
 * Strict compile firewall: ZERO <cutlass/...>, <flashinfer/...>, <cublas_v2.h>, or <cuda_runtime.h> types here.
 * Runtime / device / memory / stream / event / graph primitives live in loom_runtime.h;
 * orthogonal descriptor-driven GEMM & MoE ops live in loom_ops_core.h.
 */

/* Exact byte size of CUTLASS Sm1xxBlkScaledConfig (128x4, SFVecSize=16) swizzled E4M3 scale tensor. */
LOOM_CUDA_API size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim);

/*
 * <1us E4M3 scale swizzle kernel (linear row-major [rows, k_dim/16] -> Sm1xxBlkScaledConfig 128x4).
 * Tail rows/cols up to (ceil_div(rows,128)*128, ceil_div(k_dim/16,4)*4) are zero-filled.
 */
LOOM_CUDA_API int32_t loom_cuda_swizzle_e4m3_scales(
    void* stream,
    const void* linear_scales,
    void* swizzled_scales,
    int32_t rows,
    int32_t k_dim);

/* Single-launch grouped E4M3 scale swizzle for ragged MoE activations. */
LOOM_CUDA_API int32_t loom_cuda_swizzle_e4m3_scales_grouped(
    void* stream,
    const void* linear_scales,
    void* swizzled_scales,
    const int32_t* group_offsets,
    int32_t num_groups,
    int32_t k_dim);

/* Single-launch in-place batched E4M3 scale swizzle for aligned expert tensors (rows%128==0, k_dim%64==0). */
LOOM_CUDA_API int32_t loom_cuda_swizzle_e4m3_scales_inplace_batch(
    void* stream,
    void* const* ptrs,
    int32_t num_ptrs,
    int32_t rows,
    int32_t k_dim);

/*
 * Fused GPU BF16 [m, k] -> NVFP4 (E2M1 [m, k/2] + Sm1xxBlkScaledConfig swizzled UE4M3 scales)
 * using ModelOpt static input_scale (= amax_X / (6 * 448)).
 */
LOOM_CUDA_API int32_t loom_cuda_quantize_bf16_to_nvfp4(
    void* stream,
    const void* x_bf16,
    int32_t m,
    int32_t k,
    float input_scale,
    void* out_e2m1,
    void* out_scales_swizzled);

/* Single-matrix W4A4 NVFP4 Block-Scaled GEMM (CUTLASS 4.0 SM120). */
LOOM_CUDA_API int32_t loom_cuda_nvfp4_gemm(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* weight_nvfp4,
    const void* weight_scales_swizzled,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    void* out_bf16);

/* W4A4 NVFP4 Grouped GEMM (CUTLASS 4.0 SM120 GemmUniversalMode::kGrouped) for contiguous staged experts. */
LOOM_CUDA_API int32_t loom_cuda_nvfp4_grouped_gemm(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* weights_nvfp4,
    const void* weight_scales_swizzled,
    const float* alphas,
    const int32_t* expert_offsets,
    int32_t num_experts,
    int32_t n_dim,
    int32_t k_dim,
    void* out_bf16);

/* Pointer-array variant of W4A4 NVFP4 Grouped GEMM for non-contiguous GPU expert cache slots. */
LOOM_CUDA_API int32_t loom_cuda_nvfp4_grouped_gemm_ptrs(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* const* weight_ptrs,
    const void* const* weight_scale_ptrs,
    const float* alphas,
    const int32_t* expert_offsets,
    int32_t num_experts,
    int32_t n_dim,
    int32_t k_dim,
    void* out_bf16);

/* ============================================================================
 * M2 Core Layer Ops: HiSparse, Engram, iHC, Gated MLA, MoE Router, BF16 GEMM
 * ============================================================================ */

/*
 * Fused HiSparse Hit/Miss + exact LRU eviction kernel (GPU-resident metadata).
 * Resolves topk_logical_pos[k_tokens] against logical_to_slot[max_logical_len] and hot_capacity slots.
 * Entries < 0 in topk_logical_pos are treated as padding (out_gpu_slots[i] = -1).
 */
LOOM_CUDA_API int32_t loom_cuda_hisparse_resolve(
    void* stream,
    const int32_t* topk_logical_pos,
    int32_t k_tokens,
    int32_t* logical_to_slot,
    uint64_t* slot_last_used,
    int32_t* slot_logical_pos,
    int32_t hot_capacity,
    uint64_t step_id,
    int32_t* out_gpu_slots,
    int32_t* out_miss_host_pos,
    int32_t* out_miss_gpu_slots,
    int32_t* out_miss_count);

/*
 * Hy4-Flash Engram Step 1: Dequantize gathered FP8 E4M3 rows [T, heads, head_dim] * BF16 scale_inv[T, heads]
 * and apply per-head RMSNorm (eps = FLT_EPSILON) * lookup_norm_weight[heads, head_dim] -> BF16 [T, heads*head_dim].
 * Valid mask is conveyed via live_head_mask[T, heads] (0 => zero head, non-zero => valid).
 */
LOOM_CUDA_API int32_t loom_cuda_engram_lookup_norm(
    void* stream,
    const void* gathered_fp8,
    const void* gathered_scale_bf16,
    const uint8_t* live_head_mask,
    const void* lookup_norm_bf16,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    void* out_bf16);

/*
 * Hy4-Flash Engram Step 2: 4-stream context-aware gated residual update on hidden[T, hc_mult, dim].
 * proj_bf16: [T, (hc_mult + 1) * dim] (first hc_mult slices = keys, last slice = shared value).
 * token_live: [T] uint8 mask (0 => pass-through unchanged).
 */
LOOM_CUDA_API int32_t loom_cuda_engram_gated_update(
    void* stream,
    const void* hidden_bf16,
    const void* proj_bf16,
    const uint8_t* token_live,
    const void* key_norm_bf16,
    const void* query_norm_bf16,
    const void* pre_gamma_bf16,
    const void* hc_scales_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* out_hidden_bf16);

/* cuBLAS BF16 TensorCore GEMM: D[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * D[M, N] (+ optional bias[N]). */
LOOM_CUDA_API int32_t loom_cuda_gemm_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    const void* bias_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16);

/* cuBLAS BF16 input x BF16 weight -> FP32 output (e.g. MoE router logits). */
LOOM_CUDA_API int32_t loom_cuda_gemm_bf16_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    float* d_f32);

/* cuBLAS FP32 weight [N, K] x BF16 input [M, K] -> FP32 output [M, N] (lm_head.weight F32). */
LOOM_CUDA_API int32_t loom_cuda_gemm_bf16_f32w_f32out(
    void* stream,
    const void* a_bf16,
    const float* b_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    float* d_f32);

/*
 * Strided batched BF16 GEMM (used by Absorbed MLA head projections):
 * For batch h in [0, batch_count):
 *   If trans_b == false: D[h, M, N] = A[h, M, K] @ B[h, K, N]
 *   If trans_b == true:  D[h, M, N] = A[h, M, K] @ B[h, N, K]^T
 * All matrices are row-major with explicit element strides (lda, ldb, ldd, stride_a, stride_b, stride_d).
 */
LOOM_CUDA_API int32_t loom_cuda_gemm_strided_batched_bf16(
    void* stream,
    const void* a_bf16,
    int64_t lda,
    int64_t stride_a,
    const void* b_bf16,
    int64_t ldb,
    int64_t stride_b,
    bool trans_b,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t batch_count,
    void* d_bf16,
    int64_t ldd,
    int64_t stride_d);

/* RMSNorm (FP32 variance, BF16 in/out): out[t, d] = (x[t, d] / sqrt(mean(x^2) + eps)) * weight[d]. */
LOOM_CUDA_API int32_t loom_cuda_rmsnorm_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    void* out_bf16);

/* Strided RMSNorm for slicing kv_c [T, 512] out of kv_a [T, 576] without extra copy. */
LOOM_CUDA_API int32_t loom_cuda_rmsnorm_strided_bf16(
    void* stream,
    const void* x_bf16,
    int32_t x_stride,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    void* out_bf16,
    int32_t out_stride);

/* Hy4-Flash iHC Pre: reduces [T, hc, D] -> out_bf16[T, D] and emits post_gates_f32[T, hc]. */
LOOM_CUDA_API int32_t loom_cuda_ihc_pre(
    void* stream,
    const void* residual_bf16,
    const float* hc_fn_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float magnitude,
    float hc_eps,
    float norm_eps,
    void* out_reduced_bf16,
    float* out_post_gates_f32);

/* Hy4-Flash iHC Post: residual[t, c, d] = residual[t, c, d] + post_gates[t, c] * subblock_out[t, d]. */
LOOM_CUDA_API int32_t loom_cuda_ihc_post(
    void* stream,
    const void* subblock_out_bf16,
    const float* post_gates_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* inout_residual_bf16);

/* Hy4-Flash iHC Head: final merge [T, hc, D] -> [T, D] before model.norm. */
LOOM_CUDA_API int32_t loom_cuda_ihc_head(
    void* stream,
    const void* residual_bf16,
    const float* hc_head_fn_f32,
    const float* hc_head_scale_f32,
    const float* hc_head_base_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float hc_eps,
    float norm_eps,
    void* out_bf16);

/* Interleaved RoPE (is_neox_style=false): rotates trailing [rope_offset .. rope_offset+rope_dim) in-place. */
LOOM_CUDA_API int32_t loom_cuda_rope_interleaved_bf16(
    void* stream,
    void* x_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_stride,
    int32_t token_stride,
    int32_t rope_offset,
    int32_t rope_dim,
    float rope_theta);

/*
 * Exact Absorbed MLA Attention with causal mask, optional sliding window, and per-head learnable sink.
 * q_absorbed: [T_q, num_heads, kv_lora_rank(512)] BF16
 * q_pe:       [T_q, num_heads, qk_rope_dim(64)]   BF16 (strided by q_head_stride, q_token_stride)
 * kv_c_cache: [T_kv, kv_lora_rank(512)]           BF16
 * k_pe_cache: [T_kv, qk_rope_dim(64)]             BF16
 * q_positions:[T_q] int32 device positions (query token logical position)
 * sinks_f32:  [num_heads] FP32 learnable_sink_param (or NULL)
 * sliding_window: 0 = full causal; >0 = attend to [max(0, pos - (sliding_window - 1)) .. pos]
 * out_latent: [T_q, num_heads, kv_lora_rank(512)] BF16
 */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_attn_bf16(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* kv_c_cache_bf16,
    const void* k_pe_cache_bf16,
    const int32_t* q_positions_dev,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t sliding_window,
    float attn_scale,
    void* out_latent_bf16);

/* Fused Gated MLA elementwise multiply: out[i] = out[i] * sigmoid(gate[i]). */
LOOM_CUDA_API int32_t loom_cuda_sigmoid_gate_mul_bf16(
    void* stream,
    void* inout_bf16,
    const void* gate_bf16,
    int64_t num_elems);

/* SwiGLU: out[i] = silu(gate[i]) * up[i], with optional Hy4 routed clamp (limit > 0). */
LOOM_CUDA_API int32_t loom_cuda_swiglu_bf16(
    void* stream,
    const void* gate_bf16,
    const void* up_bf16,
    int64_t num_elems,
    float swiglu_limit,
    void* out_bf16);

/*
 * Hy4-Flash Sigmoid MoE Router Top-K:
 * logits_f32[T, num_experts] -> sigmoid -> select top_k by (sigmoid + e_score_bias_f32) ->
 * gather raw sigmoid weights -> optional L1 normalize -> multiply by routed_scaling_factor.
 */
LOOM_CUDA_API int32_t loom_cuda_moe_router_sigmoid_topk(
    void* stream,
    const float* logits_f32,
    const float* e_score_bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    int32_t* out_topk_ids,
    float* out_topk_weights);

/* Broadcast embed_tokens lookup [T] -> [T, hc_mult, hidden_dim] BF16. */
LOOM_CUDA_API int32_t loom_cuda_embed_lookup_ihc(
    void* stream,
    const void* embed_table_bf16,
    const int32_t* token_ids_dev,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t hidden_dim,
    int32_t hc_mult,
    void* out_ihc_bf16);

/* Elementwise add: dst[i] = a[i] + b[i] (BF16). */
LOOM_CUDA_API int32_t loom_cuda_add_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int64_t num_elems,
    void* dst_bf16);

/* Argmax over FP32 logits [M, V] -> int32 token_ids[M] on device. */
LOOM_CUDA_API int32_t loom_cuda_argmax_f32(
    void* stream,
    const float* logits_f32,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t* out_ids_dev);

/* Single-pass row-wise argmax + exact softmax probability max_prob = exp(max_v - lse) of FP32 logits. */
LOOM_CUDA_API int32_t loom_cuda_argmax_prob_f32(
    void* stream,
    const float* logits_f32,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t* out_ids_dev,
    float* out_probs_dev);

/* ============================================================================
 * M3 Heterogeneous Execution & HiSparse Long-Context Helper Kernels
 * ============================================================================ */

/* Strided 2D BF16 copy: dst[r, dst_col_off + c] = src[r, src_col_off + c] (1 launch vs T D2Ds). */
LOOM_CUDA_API int32_t loom_cuda_copy_strided_bf16(
    void* stream,
    const void* src_bf16,
    int32_t src_stride,
    int32_t src_col_offset,
    void* dst_bf16,
    int32_t dst_stride,
    int32_t dst_col_offset,
    int32_t rows,
    int32_t cols);

/* Gather rows from BF16 [T, D] using device row_indices[num_out_rows] into compact [num_out_rows, D]. */
LOOM_CUDA_API int32_t loom_cuda_gather_rows_bf16(
    void* stream,
    const void* src_bf16,
    const int32_t* row_indices_dev,
    int32_t num_out_rows,
    int32_t dim,
    void* dst_bf16);

/*
 * Fused grouped GPU BF16 [total_m, k] -> packed E2M1 [total_m, k/2] + concatenated per-group
 * Sm1xxBlkScaledConfig swizzled UE4M3 scales directly matching loom_cuda_nvfp4_grouped_gemm(_ptrs).
 * `expert_offsets` [num_experts + 1] and `input_scales` [num_experts] (NULL => 1.0f) are host pointers.
 */
LOOM_CUDA_API int32_t loom_cuda_quantize_bf16_to_nvfp4_grouped(
    void* stream,
    const void* x_bf16,
    const int32_t* expert_offsets,
    const float* input_scales,
    int32_t num_experts,
    int32_t k,
    void* out_e2m1,
    void* out_scales_swizzled);

/*
 * Scatter-accumulate weighted BF16 rows [num_rows, dim] into FP32 accumulator [num_tokens, dim]:
 *   inout_acc_f32[row_to_token_dev[r], d] += weights_dev[r] * float(src_bf16[r, d])
 */
LOOM_CUDA_API int32_t loom_cuda_scatter_weighted_add_bf16_to_f32(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t dim,
    float* inout_acc_f32);

/* Fused FP32 sum + BF16 cast: dst_bf16[i] = bf16(a_f32[i] + b_f32[i]) (either input may be NULL). */
LOOM_CUDA_API int32_t loom_cuda_add_f32_to_bf16(
    void* stream,
    const float* a_f32,
    const float* b_f32,
    int64_t num_elems,
    void* dst_bf16);

/*
 * Order-invariant FP64 scatter-weighted-add (ZERO atomicAdd, 53-bit mantissa):
 *   inout_acc_f64[row_to_token_dev[r], d] += double(weights_dev[r]) * double(src_bf16[r, d])
 * Guarantees GPU+CPU heterogeneous MoE merge is bit-for-bit invariant to cache hit/miss partition!
 */
LOOM_CUDA_API int32_t loom_cuda_scatter_weighted_add_bf16_to_f64(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t dim,
    double* inout_acc_f64);

/* M16 Order-invariant FP64 scatter-weighted-SET (overwrites [num_tokens, dim] directly, eliminating cudaMemsetAsync!). */
LOOM_CUDA_API int32_t loom_cuda_scatter_weighted_set_bf16_to_f64(
    void* stream,
    const void* src_bf16,
    const int32_t* row_to_token_dev,
    const float* weights_dev,
    int32_t num_rows,
    int32_t num_tokens,
    int32_t dim,
    double* out_acc_f64);

/* Fused FP64 sum + BF16 cast: dst_bf16[i] = bf16(float(a_f64[i] + b_f64[i])) (either input may be NULL). */
LOOM_CUDA_API int32_t loom_cuda_add_f64_to_bf16(
    void* stream,
    const double* a_f64,
    const double* b_f64,
    int64_t num_elems,
    void* dst_bf16);

/* Scatter Host->Device gathered KV rows into GPU Hot KV Buffer at miss_gpu_slots_dev[miss_count]. */
LOOM_CUDA_API int32_t loom_cuda_hisparse_scatter_kv(
    void* stream,
    const void* src_kv_c_bf16,
    const void* src_k_pe_bf16,
    const int32_t* miss_gpu_slots_dev,
    int32_t miss_count,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    void* dst_hot_kv_c_bf16,
    void* dst_hot_k_pe_bf16);

/*
 * Absorbed MLA Sparse Attention reading directly from fixed O(1) GPU Hot KV Buffer indexed via
 * active_gpu_slots_dev[num_q_tokens, slots_row_stride] (entries < 0 skipped as padding) + sinks_f32.
 */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_sparse_attn_bf16(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* gpu_hot_kv_c_bf16,
    const void* gpu_hot_k_pe_bf16,
    const int32_t* active_gpu_slots_dev,
    int32_t slots_row_stride,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t k_tokens,
    int32_t hot_capacity,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    float attn_scale,
    void* out_latent_bf16);

/*
 * Hy4-Flash Compressed Indexer Group Gated Pooling + Key RMSNorm + Interleaved RoPE:
 * raw_token_keys_bf16: [num_groups, ratio, 128] BF16 (post token_key_norm)
 * key_val_proj_f32:    [128, 128] F32
 * key_gate_proj_f32:   [128, 128] F32
 * intra_group_ape_f32: [ratio, 128] F32
 * key_norm_bf16:       [128] BF16
 * group_positions_dev: [num_groups] I32 (first token position of each group = g * ratio)
 * out_group_keys_bf16: [num_groups, 128] BF16 (RoPE'd trailing 64 dims)
 */
LOOM_CUDA_API int32_t loom_cuda_indexer_pool_groups_bf16(
    void* stream,
    const void* raw_token_keys_bf16,
    const float* key_val_proj_f32,
    const float* key_gate_proj_f32,
    const float* intra_group_ape_f32,
    const void* key_norm_bf16,
    const int32_t* group_positions_dev,
    int32_t num_groups,
    int32_t ratio,
    float eps,
    float rope_theta,
    void* out_group_keys_bf16);

/*
 * Hy4-Flash Compressed Indexer MQA Scoring + Exact Top-K Group Selection + Expansion:
 * q_bf16:               [num_q, num_heads, 128] BF16 (already RoPE'd)
 * head_weights_f32:     [num_q, num_heads] F32
 * group_keys_bf16:      [total_groups, 128] BF16 (already RoPE'd)
 * q_positions_dev:      [num_q] I32
 * scores_scratch_f32:   [num_q, max(1, total_groups)] F32 scratch buffer
 * out_topk_logical_dev: [num_q, (group_budget + 1) * ratio] I32 (ascending valid logical pos + -1 pad)
 */
LOOM_CUDA_API int32_t loom_cuda_indexer_score_topk(
    void* stream,
    const void* q_bf16,
    const float* head_weights_f32,
    const void* group_keys_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q,
    int32_t num_heads,
    int32_t total_groups,
    int32_t ratio,
    int32_t group_budget,
    float* scores_scratch_f32,
    int32_t* out_topk_logical_dev);

/* ============================================================================
 * M4a DFly2 Speculative Decoding & Transactional HiSparse Rollback Kernels
 * ============================================================================ */

/* DFly2 MTP Fusion residual update: out[r, d] = a[r, d] + gate[d] * b[r, d] (FP32 math, BF16 in/out). */
LOOM_CUDA_API int32_t loom_cuda_gated_residual_add_bf16(
    void* stream,
    const void* a_bf16,
    const void* gate_bf16,
    const void* b_bf16,
    int32_t rows,
    int32_t dim,
    void* out_bf16);

/*
 * DFly2 2-Segment Absorbed MLA Attention (ZERO mutation of target KV cache):
 *   - Segment 1 (Target History KV):
 *       * Dense mode (`hist_slots_dev == NULL`): attends to `hist_kv_c[0..hist_len-1]`
 *       * Sparse mode (`hist_slots_dev != NULL`): attends to `hist_kv_c[hist_slots_dev[0..hist_len-1]]`
 *         (skipping entries < 0 or >= hist_cap)
 *   - Segment 2 (DFly Draft Block KV `[0..num_q_tokens-1]`):
 *       * `causal_draft == true`  (official Hy4-Flash DFly2): query `t` attends to draft `0..t`
 *       * `causal_draft == false`: query `t` attends to draft `0..num_q_tokens-1`
 *   - Learnable per-head sink `sinks_f32[num_heads]` (or NULL).
 */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_dfly_attn_bf16(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* hist_kv_c_bf16,
    const void* hist_k_pe_bf16,
    const int32_t* hist_slots_dev,
    int32_t hist_len,
    int32_t hist_cap,
    const void* draft_kv_c_bf16,
    const void* draft_k_pe_bf16,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    bool causal_draft,
    float attn_scale,
    void* out_latent_bf16);

/* ============================================================================
 * M5 Fused & CUDA-Graph Device-Length Layer Ops
 * ============================================================================ */

/*
 * Fused Hy4-Flash iHC Pre + RMSNorm (1 launch vs 2):
 * Reduces residual_bf16[T, hc_mult, hidden_dim] -> reduced[T, D], emits post_gates_f32[T, hc_mult],
 * optionally stores BF16 reduced to out_reduced_bf16 (if non-NULL), and writes
 * RMSNorm(bf16(reduced), rms_weight_bf16, norm_eps) -> out_normed_bf16[T, D].
 */
LOOM_CUDA_API int32_t loom_cuda_ihc_pre_rmsnorm(
    void* stream,
    const void* residual_bf16,
    const float* hc_fn_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    const void* rms_weight_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float magnitude,
    float hc_eps,
    float norm_eps,
    void* out_reduced_bf16,
    void* out_normed_bf16,
    float* out_post_gates_f32);

/*
 * Fused KV-A Split + kv_c RMSNorm + k_pe Interleaved RoPE + Optional Device-Position Cache Write (1 launch vs 3):
 *   kv_a_bf16:      [num_tokens, kv_lora_rank + qk_rope_dim] BF16
 *   kv_norm_w_bf16: [kv_lora_rank] BF16
 *   positions_dev:  [num_tokens] int32 device positions (for k_pe RoPE)
 *   d_pos0:         optional device pointer to cache write row offset (NULL => write at offset 0)
 *   dst_kv_c_bf16:  base pointer; writes rows [pos0 .. pos0 + num_tokens) with stride kv_lora_rank
 *   dst_k_pe_bf16:  base pointer; writes rows [pos0 .. pos0 + num_tokens) with stride qk_rope_dim
 */
LOOM_CUDA_API int32_t loom_cuda_kv_norm_rope_write_devpos(
    void* stream,
    const void* kv_a_bf16,
    const void* kv_norm_w_bf16,
    const int32_t* positions_dev,
    const int32_t* d_pos0,
    int32_t num_tokens,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    float eps,
    float rope_theta,
    void* dst_kv_c_bf16,
    void* dst_k_pe_bf16);

/* CUDA-Graph-friendly Absorbed MLA Attention taking device pointer `d_kv_len`. */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_attn_bf16_devlen(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* kv_c_cache_bf16,
    const void* k_pe_cache_bf16,
    const int32_t* q_positions_dev,
    const float* sinks_f32,
    int32_t num_q_tokens,
    const int32_t* d_kv_len,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t sliding_window,
    float attn_scale,
    void* out_latent_bf16);

/* CUDA-Graph-friendly DFly2 2-Segment Absorbed MLA Attention taking device pointer `d_hist_len`. */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_dfly_attn_bf16_devlen(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* hist_kv_c_bf16,
    const void* hist_k_pe_bf16,
    const int32_t* hist_slots_dev,
    const int32_t* d_hist_len,
    int32_t hist_cap,
    const void* draft_kv_c_bf16,
    const void* draft_k_pe_bf16,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    bool causal_draft,
    float attn_scale,
    void* out_latent_bf16);

/* ============================================================================
 * M6 Row-Wise FP8 E4M3 W8A16 Linear & Host-to-iHC Broadcast Ops
 * ============================================================================ */

/*
 * Quantize row-major BF16 weight matrix W [n, k] -> row-major FP8 E4M3FN [n, k] + per-row FP32 dequant scale [n].
 * Each row n uses scale[n] = max(|W[n, :]|) / 448.0f (or 1.0f if row is all zero),
 * and q[n, j] = fp8_e4m3_rn(W[n, j] / scale[n]).
 */
LOOM_CUDA_API int32_t loom_cuda_quantize_bf16_to_fp8_rowwise(
    void* stream,
    const void* src_bf16,
    int32_t n,
    int32_t k,
    void* out_fp8_u8,
    float* out_row_scales_f32);

/*
 * Dequantize row-major FP8 E4M3FN [n, k] + per-row scale [n] -> BF16 [n, k]
 * (used for M > 8 Prefill TensorCore cuBLAS path).
 */
LOOM_CUDA_API int32_t loom_cuda_dequant_fp8_rowwise_to_bf16(
    void* stream,
    const void* src_fp8_u8,
    const float* row_scales_f32,
    int32_t n,
    int32_t k,
    void* out_bf16);

/*
 * W8A16 Row-Wise FP8 E4M3 GEMM -> BF16 output:
 *   D[m, n] = alpha * (A[m, k] @ B_fp8[n, k]^T * row_scale[n]) + beta * D + bias[n].
 * - For 1 <= m <= 8 (decode / DFly2 verify): executes high-BW SM120 FP8 vectorized small-M kernel
 *   (100% bit-invariant across m=1..8, zero scratch, CUDA Graph capturable).
 * - For m > 8 (Prefill): if `dequant_scratch_bf16_opt` (size >= n*k*2 bytes) is provided, dequantizes
 *   B_fp8 -> BF16 into scratch and dispatches cuBLAS BF16 TensorCore GEMM; if NULL, uses a fallback
 *   tiled FP8 kernel.
 */
LOOM_CUDA_API int32_t loom_cuda_gemm_fp8_w8a16_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    const void* bias_bf16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16,
    void* dequant_scratch_bf16_opt);

/* Same as loom_cuda_gemm_fp8_w8a16_bf16 with FP32 output D[m, n] (for lm_head and router_logits). */
LOOM_CUDA_API int32_t loom_cuda_gemm_fp8_w8a16_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    float* d_f32,
    void* dequant_scratch_bf16_opt);

/*
 * Strided Batched Row-Wise FP8 E4M3 W8A16 GEMM (trans_b = true):
 *   For h in [0, batch_count), computes D[h, m, n] = A[h, m, k] @ (dequant(B_fp8[h, n, k])^T),
 *   where B_fp8 is contiguous [batch_count, n, k] FP8 E4M3 and b_row_scales_f32 is [batch_count, n] F32.
 *   For 1 <= m <= 8, executes a zero-scratch batch-invariant coalesced SM120 FP8 W8A16 kernel;
 *   for m > 8, uses dequant_scratch_bf16_opt (size >= batch_count * n * k * 2) + cuBLAS TensorCore BF16.
 */
LOOM_CUDA_API int32_t loom_cuda_gemm_strided_batched_fp8_w8a16_bf16(
    void* stream,
    const void* a_bf16,
    int64_t lda,
    int64_t stride_a,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t batch_count,
    void* d_bf16,
    int64_t ldd,
    int64_t stride_d,
    void* dequant_scratch_bf16_opt);

/* M16 Fused Dual-Output Row-Wise FP8 W8A16 Small-M GEMM (1 <= M <= 8, 1 launch for q_a_proj + kv_a_proj, 0-ULP exact!). */
LOOM_CUDA_API int32_t loom_cuda_gemm_fp8_w8a16_dual_bf16(
    void* stream,
    const void* a_bf16,
    const void* b1_fp8_u8,
    const float* b1_row_scales_f32,
    int32_t n1,
    void* d1_bf16,
    const void* b2_fp8_u8,
    const float* b2_row_scales_f32,
    int32_t n2,
    void* d2_bf16,
    int32_t m,
    int32_t k);

/* Fast Host-to-iHC-Residual Broadcast: expands T BF16 embedding rows [T, D] on device -> [T, HC, D]. */
LOOM_CUDA_API int32_t loom_cuda_broadcast_rows_ihc(
    void* stream,
    const void* src_rows_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t hc_mult,
    void* out_residual_bf16);

/* ============================================================================
 * M9 Blackwell SM120 Low-Bit KV Cache & FP8 TensorCore Attention Ops
 *   - 30x SWA KV Cache: OCP MXFP8 (block=32, FP8 E4M3 + UE8M0) + O(1) Ring Buffer
 *   - 12x DSA KV Cache: OCP MXFP8 (block=32, FP8 E4M3 + UE8M0, strictly >= FP8!)
 *   - 12x Compressed Indexer: OCP MXFP4 (block=32, FP4 E2M1 + UE8M0) + FP8-Q Scoring
 *   - Attention Core: SM120 FP8 TensorCore MMA (mma.sync.aligned.kind::mxf8f6f4.m16n8k32)
 * ============================================================================ */

/* Packed per-token row sizes (for Hy4-Flash kv_lora_rank=512, qk_rope_dim=64, idx_dim=128):
 *   SWA & DSA MXFP8 (608 B): [kv_c_e4m3: 512B | k_pe_e4m3: 64B | kv_c_ue8m0: 16B | k_pe_ue8m0: 2B | pad: 14B]
 *   IDX MXFP4 (64B + 4B): separate 64B-aligned e2m1 data [G, 64] + 4B-aligned ue8m0 scales [G, 4] */
#define LOOM_SWA_MXFP8_ROW_BYTES   608u
#define LOOM_DSA_MXFP8_ROW_BYTES   608u
#define LOOM_IDX_MXFP4_DATA_BYTES   64u
#define LOOM_IDX_MXFP4_SCALE_BYTES   4u

/* Generic packed row byte size helper for arbitrary (kv_rank % 32 == 0, rope_dim % 32 == 0). */
static inline size_t loom_mxfp8_kv_row_bytes(int32_t kv_rank, int32_t rope_dim) {
  const size_t raw = (size_t)kv_rank + (size_t)rope_dim +
                     (size_t)(kv_rank / 32) + (size_t)(rope_dim / 32);
  return (raw + 15u) & ~(size_t)15u;
}

/* Fused KV-A Split + kv_c RMSNorm + k_pe Interleaved RoPE + OCP MXFP8 Quantize + Optional Ring Write.
 * If ring_cap > 0, writes token (pos0 + t) to slot ((pos0 + t) % ring_cap); else writes to row (pos0 + t). */
LOOM_CUDA_API int32_t loom_cuda_kv_norm_rope_write_mxfp8_devpos(
    void* stream,
    const void* kv_a_bf16,
    const void* kv_norm_w_bf16,
    const int32_t* positions_dev,
    const int32_t* d_pos0,
    int32_t num_tokens,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t ring_cap,
    float eps,
    float rope_theta,
    void* dst_mxfp8_rows);

/* Scatter packed MXFP8 KV rows [miss_count, row_bytes] into GPU Hot MXFP8 KV Buffer at miss_gpu_slots_dev. */
LOOM_CUDA_API int32_t loom_cuda_hisparse_scatter_kv_mxfp8(
    void* stream,
    const void* src_mxfp8_rows,
    const int32_t* miss_gpu_slots_dev,
    int32_t miss_count,
    int32_t row_bytes,
    void* dst_hot_mxfp8_rows);

/* SM120 FP8 TensorCore Dense/SWA Absorbed MLA Attention reading OCP MXFP8 KV Cache (ring_cap=0 for linear DSA). */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_attn_mxfp8_devlen(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* kv_mxfp8_cache,
    const int32_t* q_positions_dev,
    const float* sinks_f32,
    int32_t num_q_tokens,
    const int32_t* d_kv_len,
    int32_t kv_len_val,
    int32_t ring_cap,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t sliding_window,
    float attn_scale,
    void* out_latent_bf16);

/* SM120 FP8 TensorCore Sparse Absorbed MLA Attention reading OCP MXFP8 GPU Hot KV Buffer. */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_sparse_attn_mxfp8(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* gpu_hot_kv_mxfp8,
    const int32_t* active_gpu_slots_dev,
    int32_t slots_row_stride,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t k_tokens,
    int32_t hot_capacity,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    float attn_scale,
    void* out_latent_bf16);

/* SM120 FP8 TensorCore 2-Segment DFly2 MLA reading OCP MXFP8 Target History + MXFP8 Draft KV. */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_dfly_attn_mxfp8_devlen(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* hist_kv_mxfp8,
    const int32_t* hist_slots_dev,
    const int32_t* d_hist_len,
    int32_t hist_len_val,
    int32_t hist_cap,
    const void* draft_kv_mxfp8,
    const float* sinks_f32,
    int32_t num_q_tokens,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    bool causal_draft,
    float attn_scale,
    void* out_latent_bf16);

/* Hy4-Flash Compressed Indexer Group Gated Pooling + Key RMSNorm + RoPE -> OCP MXFP4 (64B FP4 + 4B UE8M0). */
LOOM_CUDA_API int32_t loom_cuda_indexer_pool_groups_mxfp4(
    void* stream,
    const void* raw_token_keys_bf16,
    const float* key_val_proj_f32,
    const float* key_gate_proj_f32,
    const float* intra_group_ape_f32,
    const void* key_norm_bf16,
    const int32_t* group_positions_dev,
    int32_t num_groups,
    int32_t ratio,
    float eps,
    float rope_theta,
    void* out_group_keys_fp4,
    void* out_group_keys_ue8m0);

/* Hy4-Flash Compressed Indexer SM120 FP8-Q x OCP-MXFP4-K Scoring + Exact Top-K Group Selection & Expansion. */
LOOM_CUDA_API int32_t loom_cuda_indexer_score_topk_mxfp4(
    void* stream,
    const void* q_bf16,
    const float* head_weights_f32,
    const void* group_keys_fp4,
    const void* group_keys_ue8m0,
    const int32_t* q_positions_dev,
    int32_t num_q,
    int32_t num_heads,
    int32_t total_groups,
    int32_t ratio,
    int32_t group_budget,
    float* scores_scratch_f32,
    int32_t* out_topk_logical_dev);

/* Native SM120 Decode NVFP4 Fused MoE & Small-M Linear Kernels (1 <= M <= 8, 0-ULP M-invariant!)
 * Eliminates CUTLASS Grouped/Single GEMM host setup & WDDM ring-event overhead on Decode. */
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

LOOM_CUDA_API int32_t loom_cuda_nvfp4_mlp_small_m(
    void* stream,
    const void* x_bf16,
    int32_t m,
    int32_t hidden_dim,
    int32_t inter_dim,
    const void* gate_w,
    const void* gate_sf,
    float gate_input_scale,
    float gate_alpha,
    const void* up_w,
    const void* up_sf,
    float up_input_scale,
    float up_alpha,
    const void* down_w,
    const void* down_sf,
    float down_input_scale,
    float down_alpha,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* out_bf16);

LOOM_CUDA_API int32_t loom_cuda_nvfp4_decode_moe_f64(
    void* stream,
    const void* x_lat_bf16,
    const LoomNvfp4DecodeExpertDesc* h_experts,
    int32_t num_experts,
    const int32_t* h_row_to_tok,
    const float* h_row_weights,
    int32_t total_rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* scratch_down_bf16,
    double* inout_acc_f64);

/* M16 Zero-Init variant of loom_cuda_nvfp4_decode_moe_f64: overwrites out_acc_f64[num_tokens, hidden_dim] without cudaMemset! */
LOOM_CUDA_API int32_t loom_cuda_nvfp4_decode_moe_set_f64(
    void* stream,
    const void* x_lat_bf16,
    const LoomNvfp4DecodeExpertDesc* h_experts,
    int32_t num_experts,
    const int32_t* h_row_to_tok,
    const float* h_row_weights,
    int32_t total_rows,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_x_q_bf16,
    void* scratch_x_q_up_bf16,
    void* scratch_mid_bf16,
    void* scratch_down_bf16,
    double* out_acc_f64);

/* M12 Single-pass Top-K (1 <= topk <= 4) + exact Softmax probabilities per row [num_rows, vocab_size]. */
LOOM_CUDA_API int32_t loom_cuda_topk_prob_f32(
    void* stream,
    const float* logits_f32,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t topk,
    int32_t* out_ids_dev,
    float* out_probs_dev);

/* M12 Tree-Masked SM120 FP8-TC Absorbed MLA Attention (OCP MXFP8 for both SWA Ring & linear DSA).
 * When d_tree_mask == NULL or *d_tree_mask == 0, identical to causal devlen; otherwise for num_q_tokens <= 8,
 * bit (q * 8 + j) in *d_tree_mask gates tree KV slot (kv_len - num_q_tokens + j) for query q. */
LOOM_CUDA_API int32_t loom_cuda_mla_absorbed_attn_mxfp8_tree(
    void* stream,
    const void* q_absorbed_bf16,
    const void* q_pe_bf16,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const void* kv_mxfp8_cache,
    const int32_t* q_positions_dev,
    const float* sinks_f32,
    int32_t num_q_tokens,
    const int32_t* d_kv_len,
    int32_t kv_len_val,
    int32_t ring_cap,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t sliding_window,
    float attn_scale,
    const uint64_t* d_tree_mask,
    void* out_latent_bf16);

/*
 * M13 HiSparse GPU Zero-Sync Fast-Path:
 * Maps `topk_logical[num_entries]` -> `out_active_slots[num_entries]` via GPU-mirrored `logical_to_slot[host_cap]`
 * in a single 256-thread block (~1.5 us, zero atomics, zero memset) and writes exact miss count to `out_miss_count_dev[0]`.
 */
LOOM_CUDA_API int32_t loom_cuda_hisparse_map_slots_gpu(
    void* stream,
    const int32_t* topk_logical,
    const int32_t* logical_to_slot,
    int32_t num_entries,
    int32_t host_cap,
    int32_t* out_active_slots,
    int32_t* out_miss_count_dev);

/* Patch GPU-mirrored `logical_to_slot[patch_pos[i]] = patch_slot[i]` for incremental LRU / prefetch updates. */
LOOM_CUDA_API int32_t loom_cuda_hisparse_update_slot_map_gpu(
    void* stream,
    int32_t* logical_to_slot,
    const int32_t* patch_pos,
    const int32_t* patch_slot,
    int32_t num_patches,
    int32_t host_cap);

/*
 * M15 Blackwell SM120 Native m16n8k64 NVFP4 TensorCore GEMV & Weight Quantizer (for DFly2 NVFP4 lm_head):
 *   - Quantizes [n, k] BF16 weights into packed E2M1 [n, k/2] + CUTLASS-swizzled UE4M3 scales
 *     (size = loom_cuda_nvfp4_sf_bytes(n, k)) using global weight_scale2.
 *   - Executes 128B-coalesced SMEM + native SM120 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
 *     for 1 <= m <= 8 (~1,550 GB/s cold GDDR7, 100% CUDA Graph capturable, 0-ULP M-invariant!).
 */
LOOM_CUDA_API int32_t loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled(
    void* stream,
    const void* src_bf16,
    int32_t n,
    int32_t k,
    float weight_scale2,
    void* out_nvfp4,
    void* out_sf_swizzled);

LOOM_CUDA_API int32_t loom_cuda_nvfp4_gemv_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf_swizzled,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    float* d_f32,
    void* act_scratch_opt);

/*
 * M17 Blackwell SM120 Native MXFP8 (mxf8f6f4.block_scale.scale_vec::1X.m16n8k32) Decode GEMM:
 *   - 0-ULP M=1..8 bit-exact (per-token independent block-32 MXFP8 activation quant + deterministic Split-K).
 *   - Consumes existing Row-wise FP8 E4M3 weights + row scales (0 extra VRAM for weights!).
 *   - `loom_cuda_has_sm120_mxfp8()` returns 1 on SM120+ unless `LOOM_SM120_MXFP8_DECODE=0`.
 */
LOOM_CUDA_API int32_t loom_cuda_has_sm120_mxfp8(void);

LOOM_CUDA_API int32_t loom_cuda_quantize_bf16_to_mxfp8(
    void* stream,
    const void* a_bf16,
    int32_t m,
    int32_t k,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* M17 Fused `y = x * sigmoid(gate)` + per-32-element MXFP8 quantization (0 extra launch before o_proj!). */
LOOM_CUDA_API int32_t loom_cuda_sigmoid_gate_mul_mxfp8(
    void* stream,
    const void* x_bf16,
    const void* gate_bf16,
    int32_t m,
    int32_t k,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

LOOM_CUDA_API int32_t loom_cuda_gemm_mxfp8_decode_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b_fp8_u8,
    const float* b_row_scales_f32,
    const void* bias_bf16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta,
    void* d_bf16);

LOOM_CUDA_API int32_t loom_cuda_gemm_mxfp8_decode_dual_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b1_fp8_u8,
    const float* b1_row_scales_f32,
    int32_t n1,
    void* d1_bf16,
    const void* b2_fp8_u8,
    const float* b2_row_scales_f32,
    int32_t n2,
    void* d2_bf16,
    int32_t m,
    int32_t k);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_CUDA_OPS_H */
