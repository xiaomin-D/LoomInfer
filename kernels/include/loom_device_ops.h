#ifndef LOOM_DEVICE_OPS_H
#define LOOM_DEVICE_OPS_H

#include "loom_cuda_ops.h"
#include "loom_ops_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Portable pure-C11 Device Kernel ABI (backend-agnostic superset of loom_runtime.h + loom_ops_core.h).
 * Strict compile firewall: ZERO CUDA, CUTLASS, Metal, or Objective-C headers here.
 *
 * Implemented identically across:
 *   - CUDA SM120 Blackwell  (kernels/csrc/...)
 *   - Apple Silicon Metal 4 (kernels/csrc/metal/...)
 *   - CPU-only Stub         (kernels/csrc/cpu/cuda_ops_stub.cpp)
 */

/* ============================================================================
 * Universal Sequence-Model Ops (Qwen4-MoE & Cross-Architecture Primitives)
 * ============================================================================ */

/* Gemma/Qwen4 RMSNorm: out[r, d] = (x[r, d] / sqrt(mean(x^2) + eps)) * (1.0 + weight[d]).
 * For grouped norms (e.g., hc_count=4 streams of hidden_size=2048), pass rows = T * hc_count, dim = hidden_size,
 * with weight_groups = hc_count (weight[group * dim + d]). When weight_groups <= 1, weight[d] is broadcast. */
LOOM_CUDA_API int32_t loom_dev_rmsnorm_plus1_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    int32_t weight_groups,
    float eps,
    void* out_bf16);

/* Gated RMSNorm (Qwen4MoeTextRMSNormGated): out = weight * norm(x) * act(gate).
 * act_kind: 0 = sigmoid, 1 = silu. */
LOOM_CUDA_API int32_t loom_dev_rmsnorm_gated_bf16(
    void* stream,
    const void* x_bf16,
    const void* gate_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t act_kind,
    void* out_bf16);

/* Fused Qwen4 HC silu_scale + up_proj + hc_mix (eliminates intermediate [T, hc*D] DRAM traffic!):
 *   ds[t, r] = bfloat(silu(hc_down[t * down_stride + r] / hc_count))
 *   out[t, d] = (1 / hc_count) * sum_c( sigmoid(bfloat(dot(ds[t], up_weight[c*D + d]))) * h_norm[t, c, d] ). */
LOOM_CUDA_API int32_t loom_dev_hc_up_mix_bf16(
    void* stream,
    const void* h_norm_bf16,
    const void* hc_down_bf16,
    int32_t down_stride,
    const void* up_weight_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* out_bf16);

/* Qwen4 Gated Residual HC Inject:
 *   inout_res[t, c, d] += (2.0 * sigmoid(raw_inj[t, c] / hc_count)) * sub_out[t, d]. */
LOOM_CUDA_API int32_t loom_dev_hc_inject_bf16(
    void* stream,
    const void* sub_out_bf16,
    const void* raw_inj_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    void* inout_res_bf16);

/* Causal Depthwise Conv1D with persistent rolling state [channels, state_len] (BF16) and optional SiLU.
 *   state_len = (kernel_size - 1) * dilation.
 *   x_bf16: [num_tokens, channels] (token-major); weight_bf16: [channels, kernel_size].
 *   Updates conv_state_bf16 in-place and writes out_bf16[num_tokens, channels]. */
LOOM_CUDA_API int32_t loom_dev_causal_conv1d_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    void* conv_state_bf16,
    int32_t num_tokens,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation,
    int32_t apply_silu,
    void* out_bf16);

/* Qwen4 Gated DeltaNet Recurrent Step (supports T >= 1 tokens sequentially with FP32 state [Hv, Dk, Dv]).
 *   mixed_qkv_bf16: [T, 2*Hk*Dk + Hv*Dv] (post-conv1d+silu)
 *   a_bf16, b_bf16: [T, Hv]
 *   a_log_bf16, dt_bias_bf16: [Hv]
 *   state_f32: [Hv, Dk, Dv] FP32 updated in-place
 *   out_bf16: [T, Hv, Dv] BF16 */
LOOM_CUDA_API int32_t loom_dev_gated_delta_rule_bf16(
    void* stream,
    const void* mixed_qkv_bf16,
    const void* a_bf16,
    const void* b_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    float* state_f32,
    int32_t num_tokens,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_k_dim,
    int32_t head_v_dim,
    float eps,
    void* out_bf16);

/* Out-of-place variant of Gated DeltaNet: reads state_in_f32, writes updated state to state_out_f32
 * (state_in_f32 == state_out_f32 is permitted; eliminates 63 MB pre-verify backup copy on speculative verify!). */
LOOM_CUDA_API int32_t loom_dev_gated_delta_rule_out_bf16(
    void* stream,
    const void* mixed_qkv_bf16,
    const void* a_bf16,
    const void* b_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    const float* state_in_f32,
    float* state_out_f32,
    int32_t num_tokens,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_k_dim,
    int32_t head_v_dim,
    float eps,
    void* out_bf16);

/* Split QSA q_proj output [T, H, 2*D] -> q_out[T, H, D] + gate_out[T, H, D] (BF16). */
LOOM_CUDA_API int32_t loom_dev_split_q_gate_bf16(
    void* stream,
    const void* q_and_gate_bf16,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    void* q_out_bf16,
    void* gate_out_bf16);

/* Non-interleaved (NeoX / rotate_half) partial RoPE on leading [0 .. rotary_dim) of each head in-place.
 *   x_bf16: [T, num_heads, head_dim] (contiguous or strided by head_dim).
 *   positions_dev: [T] int32 token positions. */
LOOM_CUDA_API int32_t loom_dev_rope_neox_partial_bf16(
    void* stream,
    void* x_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta);

/* Causal GQA Attention over dense [0..kv_len) OR QSA top-k selected KV positions (BF16).
 *   q_bf16: [T, num_q_heads, head_dim]
 *   k_cache_bf16, v_cache_bf16: [kv_cap, num_kv_heads, head_dim]
 *   q_positions_dev: [T] int32 logical positions
 *   topk_indices_opt: optional [T, topk_width] int32 KV positions (-1 = masked); NULL = dense causal [0..pos]
 *   out_bf16: [T, num_q_heads, head_dim] */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* QSA Block-Compressed Indexer: score query q_idx[T, H_idx, D_idx] against compressed group keys
 * k_grp[num_groups, D_idx], select top-(budget/compress_ratio) causal groups + unfinished tail.
 *   out_topk_indices: [T, budget + compress_ratio - 1] int32 (-1 padded). */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_score_topk(
    void* stream,
    const void* q_idx_bf16,
    const void* k_grp_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t compress_ratio,
    int32_t token_budget,
    int32_t* out_topk_indices);

/* Unlimited-context QSA Block-Compressed Indexer (2-stage global-memory scoring + exact 3-pass
 * (11+11+10 bit) warp-aggregated MSB radix-histogram select over arbitrary num_groups up to 1M+ tokens;
 * CUDA-Graph-safe via caller keys_scratch_dev sized [num_q_tokens, max_groups_cap] uint32_t). */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_score_topk_global(
    void* stream,
    const void* q_idx_bf16,
    const void* k_grp_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t max_groups_cap,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t compress_ratio,
    int32_t token_budget,
    uint32_t* keys_scratch_dev,
    int32_t* out_topk_indices);

/* Reduce precomputed BF16->F32 TensorCore/MPP GEMM dots [T * H, keys_stride] via ReLU+sum over H
 * into sortable uint32 keys [T, keys_stride] and run exact 3-pass radix top-k -> out_topk_indices. */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_gemm_topk_global(
    void* stream,
    const float* dots_f32,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t keys_stride,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t compress_ratio,
    int32_t token_budget,
    uint32_t* keys_scratch_dev,
    int32_t* out_topk_indices);

/* Stage 1 only: reduce BF16->F32 GEMM dots [T * H, keys_stride] via ReLU+sum into sortable uint32 keys [T, keys_stride].
 * Decouples small GEMM dot chunks (e.g. ct_gemm=8) from full-occupancy radix-select batches (ct_keys=64..128 CTAs). */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_relu_sum_global(
    void* stream,
    const float* dots_f32,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t keys_stride,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t compress_ratio,
    int32_t token_budget,
    uint32_t* keys_scratch_dev);

/* Stage 2 only: exact MSB radix top-k over precomputed sortable uint32 keys [T, keys_stride] -> out_topk_indices. */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_radix_select_global(
    void* stream,
    const uint32_t* keys_scratch_dev,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t keys_stride,
    int32_t compress_ratio,
    int32_t token_budget,
    int32_t* out_topk_indices);

/* 0-ULP Chunk-Union L1 Staging Sparse GQA Attention for Host-Mapped ShuttleKV Prefill:
 * Deduplicates unique 4-token KV groups across [0..num_q_tokens), gathers each unique group ONCE
 * in contiguous coalesced bursts from L2 Host-Mapped into L1 VRAM staging buffers, remaps topk indices,
 * and runs GDDR7-speed L1 sparse GQA (zero-sync GPU fallback to direct L2 if U > max_stage_groups). */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_staged_l2(
    void* stream,
    const void* q_bf16,
    const void* l2_k,
    const void* l2_k_sf_opt,
    const void* l2_v,
    const void* l2_v_sf_opt,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_dev,
    int32_t topk_width,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    int32_t fp8_kv,
    void* stage_k_l1,
    void* stage_k_sf_l1_opt,
    void* stage_v_l1,
    void* stage_v_sf_l1_opt,
    uint32_t* stage_remap_u32,
    int32_t stage_remap_cap,
    int32_t* stage_uniq_groups,
    int32_t max_stage_groups,
    uint32_t* stage_meta_u32,
    int32_t* stage_topk_i32,
    uint32_t epoch_tag,
    void* out_bf16);

/* Softmax MoE Router Top-K (Qwen4):
 *   probs = softmax(logits_f32[T, E]), select top_k, optional L1 normalize -> out_topk_ids / out_topk_weights. */
LOOM_CUDA_API int32_t loom_dev_moe_router_softmax_topk(
    void* stream,
    const float* logits_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    int32_t* out_topk_ids,
    float* out_topk_weights);

/* Dequantize gathered FP8 E4M3 PLE embedding rows with scalar weight_scale -> BF16. */
LOOM_CUDA_API int32_t loom_dev_ple_dequant_fp8_bf16(
    void* stream,
    const void* src_fp8_u8,
    float weight_scale,
    int64_t num_elems,
    void* out_bf16);

/* Qwen4 PLE context gate:
 *   g[t, c] = dot(key_norm[t, c], query_norm[t, c]) / sqrt(D)
 *   g_sq = sign(g) * sqrt(max(|g|, 1e-6))
 *   out[t, c, d] = sigmoid(g_sq) * value[t, d]. */
LOOM_CUDA_API int32_t loom_dev_ple_gate_bf16(
    void* stream,
    const void* key_norm_bf16,
    const void* query_norm_bf16,
    const void* value_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    void* out_bf16);

/* Shared expert gated residual add:
 *   inout_bf16[t, d] += sigmoid(gate_scalar_bf16[t]) * shared_bf16[t, d]. */
LOOM_CUDA_API int32_t loom_dev_shared_gate_add_bf16(
    void* stream,
    const void* shared_bf16,
    const void* gate_scalar_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    void* inout_bf16);

/* Fused Shared-Expert SwiGLU + scalar split + MXFP8 block-32 activation quant (eliminates 2 launches & BF16 roundtrip). */
LOOM_CUDA_API int32_t loom_dev_shared_swiglu_mxfp8(
    void* stream,
    const void* gu_s_bf16,
    int32_t num_tokens,
    int32_t inter_dim,
    void* out_fp8_u8,
    void* out_ue8m0_u8,
    void* out_scalar_bf16);

/* Fused Shared-Expert sigmoid gate add + strided HC inject (eliminates shared_gate_add launch & sub_out roundtrip). */
LOOM_CUDA_API int32_t loom_dev_hc_inject_shared_strided_bf16(
    void* stream,
    const void* routed_out_bf16,
    const void* shared_out_bf16,
    const void* shared_scalar_bf16,
    const void* raw_inj_bf16,
    int32_t inj_stride,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    void* inout_res_bf16);

/*
 * Universal NVFP4 W4A16/W4A4 MoE Routed Expert Forward (linear or CUTLASS scales depending on backend):
 *   x_bf16: [T, hidden_dim]
 *   topk_ids: [T, top_k] int32 (host or device — pointer array desc maps expert -> weight/scale pointers!)
 *   For each (t, k), computes down_proj(silu(gate_proj(x[t])) * up_proj(x[t])) * weight[t, k] and accumulates
 *   into out_bf16[T, hidden_dim].
 */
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

LOOM_CUDA_API int32_t loom_dev_nvfp4_moe_topk_bf16(
    void* stream,
    const void* x_bf16,
    const LoomNvfp4ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    void* out_bf16);

/* Stacked BF16 MoE Routed Expert Forward (for Qwen4 MTP layer: gate_up[E, 2*inter, D], down[E, D, inter]). */
LOOM_CUDA_API int32_t loom_dev_bf16_moe_topk_bf16(
    void* stream,
    const void* x_bf16,
    const void* gate_up_bf16,
    const void* down_bf16,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    void* out_bf16);

/* Single-matrix NVFP4 W4A16 Linear: out[M, N] = A_bf16[M, K] @ dequant(B_nvfp4[N, K/2], B_sf[N, K/16], scale2)^T. */
LOOM_CUDA_API int32_t loom_dev_nvfp4_linear_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    void* out_bf16);

/* Single-matrix NVFP4 W4A16 Linear -> FP32 output (e.g., fast speculative draft lm_head). */
LOOM_CUDA_API int32_t loom_dev_nvfp4_linear_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_f32);

/* Group-32 FP8 E4M3 W8A16 Linear: out[M, N] = A_bf16[M, K] @ dequant(B_fp8[N, K], B_sf_f16[N, K/32])^T + beta * out. */
LOOM_CUDA_API int32_t loom_dev_fp8_g32_linear_bf16(
    void* stream,
    const void* a_bf16,
    const void* b_fp8,
    const void* b_sf_f16,
    int32_t m,
    int32_t n,
    int32_t k,
    float beta,
    void* out_bf16);

/* Group-32 FP8 E4M3 W8A16 Linear -> FP32 output (e.g., fast near-lossless FP8 lm_head). */
LOOM_CUDA_API int32_t loom_dev_fp8_g32_linear_f32out(
    void* stream,
    const void* a_bf16,
    const void* b_fp8,
    const void* b_sf_f16,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_f32);

/* Fused Qwen4 Hyper-Connection silu_scale + Group-32 FP8 up_proj + hc_mix (0-ULP T=1..8!). */
LOOM_CUDA_API int32_t loom_dev_hc_up_mix_fp8_bf16(
    void* stream,
    const void* h_norm_bf16,
    const void* hc_down_bf16,
    int32_t down_stride,
    const void* up_fp8,
    const void* up_sf_f16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* out_bf16);

/* Split Hit-First / Miss-Second NVFP4 Top-K MoE for zero-bubble L3 NVMe overlap (T <= 8, K <= 8):
 *   phase == 1: run non-negative topk_ids slots into device partial_out[T, K, D] (skipping eid < 0).
 *   phase == 2: run remaining non-negative topk_ids slots into partial_out[T, K, D], then reduce k=0..K-1 -> out_bf16[T, D] (0-ULP!).
 * Returns 0 on success, -1 if backend does not support split MoE. */
LOOM_CUDA_API int32_t loom_dev_nvfp4_moe_topk_split_bf16(
    void* stream,
    const void* x_bf16,
    const LoomNvfp4ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t phase,
    void* out_bf16);

/* Native FP8 E4M3 routed expert device pointers (block-wise F32 scale_inv OR Group-32 FP16 sf*256).
 *   scale_is_f16_x256 == 0: *_sf is F32 [ceil(N/scale_block_m), ceil(K/scale_block_k)] direct weight_scale_inv
 *                           (e.g. HF FineGrainedFP8 [128, 128], per-channel [1, K], or per-tensor [N, K]).
 *   scale_is_f16_x256 == 1: *_sf is IEEE FP16 [N, K/32] storing (real_scale * 256.0) with bm=1, bk=32. */
typedef struct LoomFp8ExpertPtrs {
  const void* gate_w;
  const void* gate_sf;
  const void* up_w;
  const void* up_sf;
  const void* down_w;
  const void* down_sf;
} LoomFp8ExpertPtrs;

/* Native FP8 E4M3 W8A16 Top-K Routed MoE (0-ULP T=1..8 decode + grouped Tensor Core prefill T>=16!). */
LOOM_CUDA_API int32_t loom_dev_fp8_moe_topk_bf16(
    void* stream,
    const void* x_bf16,
    const LoomFp8ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t scale_block_m,
    int32_t scale_block_k,
    int32_t scale_is_f16_x256,
    void* out_bf16);

/* Split Hit-First / Miss-Second Native FP8 Top-K MoE for ShuttlePaging L1/L2/L3 overlap (0-ULP!). */
LOOM_CUDA_API int32_t loom_dev_fp8_moe_topk_split_bf16(
    void* stream,
    const void* x_bf16,
    const LoomFp8ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t scale_block_m,
    int32_t scale_block_k,
    int32_t scale_is_f16_x256,
    int32_t phase,
    void* out_bf16);

/* DFlash2 dynamic grouped depthwise K-tap causal conv across each block of `block_size` tokens:
 *   x_bf16:     [T, D] (D = num_groups * group_size)
 *   delta_bf16: [T, 2, taps, num_groups] (output of kernel_projection, side in {0, 1})
 *   base_bf16:  [2, taps, D] (identity already folded into base_kernel)
 *   out_bf16:   [T, D] */
LOOM_CUDA_API int32_t loom_dev_dflash_grouped_conv_bf16(
    void* stream,
    const void* x_bf16,
    const void* delta_bf16,
    const void* base_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    int32_t side,
    void* out_bf16);

/* Fused DFlash2 grouped depthwise conv (typically side=1) + in-place residual add:
 *   inout_res[t, d] = bfloat(float(inout_res[t, d]) + float(bfloat(conv(x)[t, d]))). */
LOOM_CUDA_API int32_t loom_dev_dflash_grouped_conv_add_bf16(
    void* stream,
    const void* x_bf16,
    const void* delta_bf16,
    const void* base_bf16,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    int32_t side,
    void* inout_res_bf16);

/* Bidirectional-block + optional Sliding-Window GQA Attention for DFlash2 drafter:
 *   q_bf16: [T, Hq, D] at logical positions q_positions_dev[T]
 *   k_cache_bf16, v_cache_bf16: [kv_cap, Hkv, D] (committed prefix + current draft block up to kv_len)
 *   Every query attends to all keys kp in [k_start .. kv_len - 1] (non-causal within draft block!),
 *   where k_start = (swa_window > 0 && q_pos > swa_window) ? (q_pos - swa_window) : 0. */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_dflash_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t swa_window,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* Ring-buffered variant of DFlash2 GQA Attention for SWA layers:
 *   kv_ring_cap == 0: linear indexing kp (identical to loom_dev_gqa_attn_dflash_bf16).
 *   kv_ring_cap >  0: ring-wrapped slot kp % kv_ring_cap (bitwise AND when power-of-two). */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_dflash_ring_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* Extended Ring-buffered DFlash2 GQA Attention supporting causal (is_causal != 0) or bidirectional-block (is_causal == 0). */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_dflash_ring_ex_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t is_causal,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* SM120 BF16 Tensor Core Split-KV GQA-8 DFlash2 Attention (16x KV reuse + full SM occupancy for long context!).
 * split_workspace_f32 must have at least (num_q_tokens * num_q_heads * split_k * 258) floats. */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_dflash_ring_tc_splitk_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* v_cache_bf16,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    int32_t split_k,
    float* split_workspace_f32,
    void* out_bf16);

/* In-place BF16 elementwise clamp: x[i] = clamp(x[i], min_val, max_val). */
LOOM_CUDA_API int32_t loom_dev_clamp_bf16(
    void* stream,
    void* inout_bf16,
    int64_t num_elems,
    float min_val,
    float max_val);

/* Exact per-row Top-K selection on FP32 matrix [rows, cols] (rows <= 32, 1 <= top_k <= 32).
 *   out_ids_dev:  [rows, top_k] int32 (sorted descending by value)
 *   out_vals_dev: [rows, top_k] float */
LOOM_CUDA_API int32_t loom_dev_topk_f32(
    void* stream,
    const float* scores_f32,
    int32_t rows,
    int32_t cols,
    int32_t top_k,
    int32_t* out_ids_dev,
    float* out_vals_dev);

/* Scatter T rows [T, cols] from src_bf16[t * src_stride + src_col_offset] into
 * dst_bf16[positions_dev[t] * dst_stride .. +cols) (zero-recapture CUDA Graph KV appends). */
LOOM_CUDA_API int32_t loom_dev_scatter_rows_bf16(
    void* stream,
    const void* src_bf16,
    int32_t src_stride,
    int32_t src_col_offset,
    void* dst_bf16,
    int32_t dst_stride,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t cols);

/* Ring-buffered row scatter: writes row t to dst[(positions_dev[t] % ring_cap) * dst_stride] when ring_cap > 0. */
LOOM_CUDA_API int32_t loom_dev_scatter_rows_ring_bf16(
    void* stream,
    const void* src_bf16,
    int32_t src_stride,
    int32_t src_col_offset,
    void* dst_bf16,
    int32_t dst_stride,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t cols,
    int32_t ring_cap);

/* Fused single-launch splits for T > 1 batched decode/verify (eliminates ~330 serial launches/pass): */
LOOM_CUDA_API int32_t loom_dev_split_gdn_in_bf16(
    void* stream,
    const void* fused_bf16,
    int32_t num_tokens,
    int32_t conv_dim,
    int32_t val_dim,
    int32_t num_v_heads,
    void* qkv_out_bf16,
    void* z_out_bf16,
    void* b_out_bf16,
    void* a_out_bf16);

LOOM_CUDA_API int32_t loom_dev_split_qsa_in_bf16(
    void* stream,
    const void* fused_bf16,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t idx_qk_dim,
    void* q_out_bf16,
    void* gate_out_bf16,
    void* k_out_bf16,
    void* v_out_bf16,
    void* idx_qk_out_bf16);

LOOM_CUDA_API int32_t loom_dev_shared_swiglu_split_bf16(
    void* stream,
    const void* gu_s_bf16,
    int32_t num_tokens,
    int32_t inter_dim,
    void* gate_out_bf16,
    void* scalar_out_bf16);

LOOM_CUDA_API int32_t loom_dev_hc_inject_strided_bf16(
    void* stream,
    const void* sub_out_bf16,
    const void* raw_inj_bf16,
    int32_t inj_stride,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    void* inout_res_bf16);

/* Quantize BF16 K[T, Hkv, D] and V[T, Hkv, D] into Group-32 FP8 E4M3 + FP16 (real_scale * 256.0)
 * and scatter rows into cache[positions_dev[t], Hkv, D] (zero-recapture CUDA Graph compatible!). */
LOOM_CUDA_API int32_t loom_dev_quantize_scatter_kv_fp8(
    void* stream,
    const void* k_bf16,
    const void* v_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    void* k_fp8_cache,
    void* k_sf_f16_cache,
    void* v_fp8_cache,
    void* v_sf_f16_cache);

/* Causal GQA Attention over Group-32 FP8 E4M3 KV cache (dense [0..kv_len) OR QSA top-k):
 *   q_bf16: [T, Hq, D] BF16
 *   k_fp8_cache, v_fp8_cache: [kv_cap, Hkv, D] U8 FP8 E4M3
 *   k_sf_f16_cache, v_sf_f16_cache: [kv_cap, Hkv, D / 32] FP16 (real_scale * 256.0)
 *   q_positions_dev: [T] int32 logical positions
 *   topk_indices_opt: optional [T, topk_width] int32 KV positions (-1 = masked); NULL = dense causal
 *   out_bf16: [T, Hq, D] BF16 */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_fp8(
    void* stream,
    const void* q_bf16,
    const void* k_fp8_cache,
    const void* k_sf_f16_cache,
    const void* v_fp8_cache,
    const void* v_sf_f16_cache,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t num_q_tokens,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* GPU-resident QSA indexer group compression (eliminates D2H + stream_sync + H2D at ctx > budget!):
 * Mean-pools compress_ratio consecutive raw keys idx_k_raw[(g0+gi)*R .. +R), rounds to BF16,
 * applies RMSNorm(+1) and NeoX partial RoPE at pos = (g0 + gi) * R + rope_pos_offset -> idx_k_grp[g0+gi]. */
LOOM_CUDA_API int32_t loom_dev_qsa_compress_groups_bf16(
    void* stream,
    const void* idx_k_raw_bf16,
    const void* k_norm_w_bf16,
    int32_t g0,
    int32_t num_new_groups,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t rope_pos_offset,
    float eps,
    void* idx_k_grp_bf16);

/* CUDA-Graph safe tail group compression: derives [g_start = pos[0]/R, g_end = (pos[T-1]+1)/R)
 * directly from device positions_dev[0..T-1] and compresses any group completed by this step! */
LOOM_CUDA_API int32_t loom_dev_qsa_compress_tail_groups_bf16(
    void* stream,
    const void* idx_k_raw_bf16,
    const void* k_norm_w_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t rope_pos_offset,
    float eps,
    void* idx_k_grp_bf16);

/* Ring-buffered variants (raw_ring_cap == 0 -> linear; > 0 & multiple of compress_ratio -> ring modulo raw_ring_cap).
 * Saves 2.50 GiB of idx_k_raw at 1M context (4K ring = 10 MiB total across 10 QSA layers)! */
LOOM_CUDA_API int32_t loom_dev_qsa_compress_groups_ring_bf16(
    void* stream,
    const void* idx_k_raw_bf16,
    const void* k_norm_w_bf16,
    int32_t g0,
    int32_t num_new_groups,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t rope_pos_offset,
    float eps,
    int32_t raw_ring_cap,
    void* idx_k_grp_bf16);

LOOM_CUDA_API int32_t loom_dev_qsa_compress_tail_groups_ring_bf16(
    void* stream,
    const void* idx_k_raw_bf16,
    const void* k_norm_w_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t rope_pos_offset,
    float eps,
    int32_t raw_ring_cap,
    void* idx_k_grp_bf16);

/* ============================================================================
 * Loom V2 Global Pool (ShuttleKvPool + RecurrentStatePool + LoomGraphRunner)
 * Zero-recapture batched & paged ops with Ping-Pong state slots & Page 0 Sink.
 * ============================================================================ */

/* Batched out-of-place Ping-Pong Causal Depthwise Conv1D (handles both GDN K=4,dil=1 & PLE K=4,dil=3).
 *   state_pool_bf16: [num_slots, C, (K-1)*dil] fixed-address pool (slot 0 = padding sink)
 *   state_in_slots[B], state_out_slots[B]: input/output slot IDs (in == out permitted)
 *   cu_tokens[B+1]: prefix sum of tokens per batch slot (cu[b+1] == cu[b] -> padded no-op). */
LOOM_CUDA_API int32_t loom_dev_causal_conv1d_batched_bf16(
    void* stream,
    const void* x_bf16,
    const void* w_bf16,
    void* state_pool_bf16,
    const int32_t* state_in_slots,
    const int32_t* state_out_slots,
    const int32_t* cu_tokens,
    int32_t num_seqs,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation,
    int32_t apply_silu,
    void* out_bf16);

/* Batched out-of-place Ping-Pong Gated DeltaNet (0-ULP Wave-3 float4 8-chunk kernel, dim3(Hv,8,B)).
 *   state_pool_f32: [num_slots, Hv, Dk, Dv] fixed-address pool (slot 0 = padding sink)
 *   out_bf16 == NULL -> state-only update (fast speculative rollback!). */
LOOM_CUDA_API int32_t loom_dev_gated_delta_rule_batched_bf16(
    void* stream,
    const void* mixed_qkv_bf16,
    const void* a_bf16,
    const void* b_bf16,
    const void* a_log_bf16,
    const void* dt_bias_bf16,
    float* state_pool_f32,
    const int32_t* state_in_slots,
    const int32_t* state_out_slots,
    const int32_t* cu_tokens,
    int32_t num_seqs,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_k_dim,
    int32_t head_v_dim,
    float eps,
    void* out_bf16);

/* Global Paged Causal GQA Attention over Group-32 FP8 E4M3 KV Pool (PAGE_SIZE=16, Page 0 = Sink).
 *   req_page_table: [max_reqs, max_pages_per_seq] physical page IDs
 *   req_slots[B]: row index in req_page_table per batch slot
 *   token_to_seq[T]: batch index b in [0..B-1] per query token
 *   q_positions_dev[T]: logical position per query token (< 0 -> padded sink zero output!)
 *   topk_indices_opt: optional [T, topk_width] logical KV positions; used when pos+1 > sparse_budget. */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_fp8(
    void* stream,
    const void* q_bf16,
    const void* k_fp8_pool,
    const void* k_sf_pool,
    const void* v_fp8_pool,
    const void* v_sf_pool,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* Global Paged Causal GQA Attention over BF16 KV Pool (same contract as paged FP8). */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_bf16(
    void* stream,
    const void* q_bf16,
    const void* k_pool_bf16,
    const void* v_pool_bf16,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* Paged QSA Indexer Group Compression (range mode when positions_dev == NULL, batched token mode otherwise). */
LOOM_CUDA_API int32_t loom_dev_qsa_compress_groups_paged_bf16(
    void* stream,
    const void* idx_k_raw_pool,
    const void* k_norm_w_bf16,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* positions_dev,
    int32_t g0,
    int32_t num_groups_or_tokens,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_theta,
    int32_t rope_pos_offset,
    float eps,
    void* idx_k_grp_pool);

/* Paged QSA Indexer Top-K Selection (SMEM <=8192 groups when keys_scratch_dev == NULL, global radix otherwise). */
LOOM_CUDA_API int32_t loom_dev_qsa_indexer_score_topk_paged(
    void* stream,
    const void* q_idx_bf16,
    const void* k_grp_pool_bf16,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t num_q_tokens,
    int32_t max_groups_cap,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t compress_ratio,
    int32_t token_budget,
    uint32_t* keys_scratch_dev,
    int32_t* out_topk_indices);

/* ============================================================================
 * Phase C: Two-Tier Fixed-Address Page-Level ShuttleKV (L1 VRAM + L2 Host-Mapped)
 *   - Page IDs [0 .. l1_num_pages - 1] address L1 VRAM (Page 0 = Sink).
 *   - Page IDs [l1_num_pages .. l1_num_pages + l2_num_pages - 1] address L2 Host-Mapped RAM.
 *   - Fixed base pointers for model lifetime -> 0 CUDA Graph recaptures up to 256K-1M ctx!
 * ============================================================================ */
typedef struct LoomKvShuttleView {
  void* k_l1;
  void* k_sf_l1;
  void* v_l1;
  void* v_sf_l1;
  void* k_l2;      /* NULL when single-tier L1 only */
  void* k_sf_l2;   /* NULL when BF16 KV or single-tier L1 */
  void* v_l2;      /* NULL when single-tier L1 only */
  void* v_sf_l2;   /* NULL when BF16 KV or single-tier L1 */
  int32_t l1_num_pages;
  int32_t page_size;
} LoomKvShuttleView;

LOOM_CUDA_API int32_t loom_dev_quantize_scatter_kv_fp8_shuttle(
    void* stream,
    const void* k_bf16,
    const void* v_bf16,
    const int32_t* slot_mapping_dev,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    const LoomKvShuttleView* shuttle);

LOOM_CUDA_API int32_t loom_dev_scatter_kv_bf16_shuttle(
    void* stream,
    const void* k_bf16,
    const void* v_bf16,
    const int32_t* slot_mapping_dev,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    const LoomKvShuttleView* shuttle);

LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_fp8_shuttle(
    void* stream,
    const void* q_bf16,
    const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_bf16_shuttle(
    void* stream,
    const void* q_bf16,
    const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    void* out_bf16);

/* Fixed-Split-K GQA-8 Paged ShuttleKV FlashAttention (FP8 & BF16, 8x KV reuse, 0-ULP M-invariant!).
 * split_workspace_f32 must have at least (num_q_tokens * num_q_heads * split_k * 258) floats. */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_splitk_shuttle(
    void* stream,
    const void* q_bf16,
    const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    int32_t fp8_kv,
    int32_t split_k,
    float* split_workspace_f32,
    void* out_bf16);

/* Mixed dense+sparse boundary GQA-8 Paged ShuttleKV FlashAttention (0-ULP SPEC-EXACT across sparse_budget):
 * Routes dense tokens (0 <= pos < sparse_budget) through the exact single-CTA Flash kernel and
 * sparse tokens (pos >= sparse_budget) through the exact Split-K=16 kernel in one batch/CUDA Graph. */
LOOM_CUDA_API int32_t loom_dev_gqa_attn_paged_mixed_splitk_shuttle(
    void* stream,
    const void* q_bf16,
    const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table,
    const int32_t* req_slots,
    const int32_t* token_to_seq,
    const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt,
    int32_t topk_width,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t num_q_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float attn_scale,
    int32_t fp8_kv,
    int32_t split_k,
    float* split_workspace_f32,
    void* out_bf16);

LOOM_CUDA_API int32_t loom_dev_copy_kv_page_shuttle(
    void* stream,
    const LoomKvShuttleView* shuttle,
    void* idx_k_grp_pool_bf16,
    void* idx_k_raw_pool_bf16,
    int32_t src_page,
    int32_t dst_page,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t idx_head_dim,
    int32_t idx_compress_ratio,
    int32_t fp8_kv);

/* Single-launch GPU gather of all L1+L2 pages belonging to req_slot into contiguous KV/indexer buffers
 * (replaces up to 983K per-page cudaMemcpyAsync calls during >262K ShuttleKV overflow migration). */
LOOM_CUDA_API int32_t loom_dev_gather_kv_pages_to_contiguous_shuttle(
    void* stream,
    const LoomKvShuttleView* shuttle,
    const void* idx_k_grp_pool_bf16,
    const void* idx_k_raw_pool_bf16,
    const int32_t* req_page_table_dev,
    int32_t req_slot,
    int32_t max_pages_per_seq,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t idx_head_dim,
    int32_t idx_compress_ratio,
    int32_t fp8_kv,
    void* dst_k,
    void* dst_k_sf,
    void* dst_v,
    void* dst_v_sf,
    void* dst_idx_k_raw,
    void* dst_idx_k_grp);

/* ============================================================================
 * Loom V2 SM120 Fused MXFP8 Norm-Quant + Indirect Fixed-Address MoE Expert Tables
 *   - Eliminates 110+ activation-quant launches & DRAM round-trips per step (0-ULP bit-exact!).
 *   - Enables SGLang ExpertLocationUpdater-style 48B live GPU pointer patching with 0 graph recapture!
 * ============================================================================ */

/* Fused RMSNorm(+1) writing BOTH BF16 out_bf16 AND block-32 MXFP8 (out_fp8_u8 + out_ue8m0_u8).
 * Bit-identical to loom_dev_rmsnorm_plus1_bf16 + loom_cuda_quantize_bf16_to_mxfp8. */
LOOM_CUDA_API int32_t loom_dev_rmsnorm_plus1_mxfp8_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    int32_t weight_groups,
    float eps,
    void* out_bf16,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Fused Gated RMSNorm writing block-32 MXFP8 directly (skips BF16 DRAM write+read before GDN out_proj!).
 * Bit-identical to loom_dev_rmsnorm_gated_bf16 + loom_cuda_quantize_bf16_to_mxfp8. */
LOOM_CUDA_API int32_t loom_dev_rmsnorm_gated_mxfp8_bf16(
    void* stream,
    const void* x_bf16,
    const void* gate_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t act_kind,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Native FP8 Top-K MoE reading caller-owned fixed GPU pointer table experts_dev[num_experts_total]
 * (supports L1 VRAM + L2 Host-Mapped zero-copy hybrid experts inside 1-Launch Full CUDA Graphs!).
 * Optional expert_hits_dev[num_experts_total] atomically counts routed hits per expert for async promotion. */
LOOM_CUDA_API int32_t loom_dev_fp8_moe_topk_devptrs_bf16(
    void* stream,
    const void* x_bf16,
    const LoomFp8ExpertPtrs* experts_dev,
    int32_t num_experts_total,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t scale_block_m,
    int32_t scale_block_k,
    int32_t scale_is_f16_x256,
    uint32_t* expert_hits_dev,
    void* out_bf16);

/* Native NVFP4 Top-K MoE reading caller-owned fixed GPU pointer table experts_dev[num_experts_total]
 * (supports L1 VRAM + L2 Host-Mapped zero-copy hybrid experts inside 1-Launch Full CUDA Graphs!). */
LOOM_CUDA_API int32_t loom_dev_nvfp4_moe_topk_devptrs_bf16(
    void* stream,
    const void* x_bf16,
    const LoomNvfp4ExpertPtrs* experts_dev,
    int32_t num_experts_total,
    int32_t w4a4_uniform,
    float uniform_gate_in_scale,
    const int32_t* topk_ids_dev,
    const float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    uint32_t* expert_hits_dev,
    void* out_bf16);

/* ============================================================================
 * DeepSeek-V4.1-Flash Native MXFP4 / MXFP8 / mHC / CSA2 / Engram / DSpark Ops
 * ============================================================================ */

/* Native MXFP4 routed expert device pointers (linear UE8M0 [N, K/32] scales, zero swizzle). */
typedef struct LoomMxfp4ExpertPtrs {
  const void* w1_fp4;   /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const void* w1_scale; /* [inter_dim, hidden_dim / 32] UE8M0 */
  const void* w3_fp4;   /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const void* w3_scale; /* [inter_dim, hidden_dim / 32] UE8M0 */
  const void* w2_fp4;   /* [hidden_dim, inter_dim / 2] packed E2M1 */
  const void* w2_scale; /* [hidden_dim, inter_dim / 32] UE8M0 */
} LoomMxfp4ExpertPtrs;

/* Exact DeepSeek-V4.1 block-32 MXFP8 dynamic activation quant (amax floor 1e-4, pow2-ceil UE8M0):
 *   x_bf16[rows, k] -> out_fp8_u8[rows, k] + out_ue8m0_u8[rows, k/32]. */
LOOM_CUDA_API int32_t loom_dsv41_act_quant_mxfp8(
    void* stream,
    const void* x_bf16,
    int32_t rows,
    int32_t k,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* In-place quant-dequant back to BF16 matching DeepSeek-V4.1 training/inference kernels:
 *   mode == 0: MXFP8 block-32 UE8M0 (amax floor 1e-4)   [window KV & wo_a input]
 *   mode == 1: FP4 block-16 E4M3   (amax floor 6*2^-9)  [compressed KV cache]
 *   mode == 2: FP4 block-32 UE8M0  (amax floor 6*2^-126)[indexer Q & K] */
LOOM_CUDA_API int32_t loom_dsv41_act_quant_inplace_bf16(
    void* stream,
    void* inout_bf16,
    int32_t rows,
    int32_t k,
    int32_t mode);

/* DeepSeek-V4.1 MXFP8 32x32 block-scaled GEMM (SM120 native mxf8f6f4.m16n8k32, 0-ULP M-invariant!):
 *   out_bf16[M, N] = A_fp8[M, K] (scale A_ue8m0[M, K/32]) @ B_fp8[N, K]^T (scale B_ue8m0[ceil(N/32), K/32]) + beta * out. */
LOOM_CUDA_API int32_t loom_dsv41_fp8_b32_gemm_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b_fp8_u8,
    const void* b_ue8m0_32x32_u8,
    int32_t m,
    int32_t n,
    int32_t k,
    float beta,
    void* out_bf16);

/* DeepSeek-V4.1 Grouped wo_a MXFP8 32x32 GEMM directly on native checkpoint F8_E4M3 + F8_E8M0:
 *   o_fp8[T, o_groups * group_k] (o_ue8m0[T, o_groups * group_k / 32])
 *   wo_a_fp8[o_groups * o_lora_rank, group_k] (wo_a_ue8m0[(o_groups*o_lora_rank)/32, group_k/32])
 *   -> out_bf16[T, o_groups * o_lora_rank]. */
LOOM_CUDA_API int32_t loom_dsv41_wo_a_grouped_mxfp8_bf16(
    void* stream,
    const void* o_fp8_u8,
    const void* o_ue8m0_u8,
    const void* wo_a_fp8_u8,
    const void* wo_a_ue8m0_u8,
    int32_t num_tokens,
    int32_t o_groups,
    int32_t o_lora_rank,
    int32_t group_k,
    void* out_bf16);

/* DeepSeek-V4.1 Native MXFP4 Routed MoE with explicit mode flags (LoomMoeFlags). */
LOOM_CUDA_API int32_t loom_dsv41_mxfp4_moe_assigns_bf16_ex(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const LoomMxfp4ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* assign_tok_host,
    const int32_t* assign_slot_host,
    const int32_t* assign_eid_host,
    const float* assign_weight_host,
    int32_t num_assigns,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    uint32_t flags,
    void* scratch_mid_bf16,
    void* scratch_mid_fp8,
    void* scratch_mid_ue8m0,
    void* out_slots_bf16);

/* DeepSeek-V4.1 Native MXFP4 Routed MoE (exact weights-before-w2, clamped SwiGLU, per-slot output):
 *   a_fp8[T, hidden_dim], a_ue8m0[T, hidden_dim/32]
 *   assign_tok_host[num_assigns], assign_slot_host[num_assigns] (in 0..T*top_k-1),
 *   assign_eid_host[num_assigns], assign_weight_host[num_assigns]
 *   Writes each assigned routed expert output into out_slots_bf16[assign_slot, hidden_dim]. */
LOOM_CUDA_API int32_t loom_dsv41_mxfp4_moe_assigns_bf16(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const LoomMxfp4ExpertPtrs* experts_host,
    int32_t num_experts_total,
    const int32_t* assign_tok_host,
    const int32_t* assign_slot_host,
    const int32_t* assign_eid_host,
    const float* assign_weight_host,
    int32_t num_assigns,
    int32_t hidden_dim,
    int32_t inter_dim,
    float swiglu_limit,
    void* scratch_mid_bf16,
    void* scratch_mid_fp8,
    void* scratch_mid_ue8m0,
    void* out_slots_bf16);

/* Deterministic ascending-k reduction of routed expert slot outputs [T, top_k, D] + shared_bf16[T, D] -> out_bf16[T, D]. */
LOOM_CUDA_API int32_t loom_dsv41_reduce_moe_slots_bf16(
    void* stream,
    const void* slot_outs_bf16,
    const void* shared_bf16,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    void* out_bf16);

/* Fused deterministic ascending-k MoE slot reduction + mHC Post expand/mix (0-ULP identical to
 * loom_dsv41_reduce_moe_slots_bf16 followed by loom_dsv41_hc_post_bf16, 1 kernel launch & 0 round-trip!). */
LOOM_CUDA_API int32_t loom_dsv41_reduce_moe_hc_post_bf16(
    void* stream,
    const void* slot_outs_bf16,
    const void* shared_bf16,
    const void* residual_bf16,
    const float* post_f32,
    const float* comb_f32,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* out_x_bf16);

/* Clamped SwiGLU (gate <= limit, -limit <= up <= limit) without routing weight (for shared expert). */
LOOM_CUDA_API int32_t loom_dsv41_clamped_swiglu_bf16(
    void* stream,
    const void* gate_bf16,
    const void* up_bf16,
    int64_t num_elems,
    float swiglu_limit,
    void* out_bf16);

/* Single-Pass mHC: fused RMS-normalized hc_fn projection + 20-iter Sinkhorn-Knopp:
 *   x_bf16[T, hc_mult, D], hc_fn_f32[(2+hc)*hc, hc*D], hc_scale_f32[3], hc_base_f32[(2+hc)*hc]
 *   -> out_pre_f32[T, hc], out_post_f32[T, hc], out_comb_f32[T, hc, hc]. */
LOOM_CUDA_API int32_t loom_dsv41_hc_mixes(
    void* stream,
    const void* x_bf16,
    const float* hc_fn_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float norm_eps,
    int32_t sinkhorn_iters,
    float hc_eps,
    float* scratch_mixes_f32,
    float* out_pre_f32,
    float* out_post_f32,
    float* out_comb_f32);

/* mHC Pre collapse: out_bf16[T, D] = bf16(sum_s pre_f32[T, s] * float(x_bf16[T, s, D])). */
LOOM_CUDA_API int32_t loom_dsv41_hc_pre_bf16(
    void* stream,
    const void* x_bf16,
    const float* pre_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* out_bf16);

/* Fused mHC Pre collapse + RMSNorm + optional block-32 MXFP8 quantize (0-ULP M-invariant, single register pass). */
LOOM_CUDA_API int32_t loom_dsv41_hc_pre_rmsnorm_bf16(
    void* stream,
    const void* x_bf16,
    const float* pre_f32,
    const void* norm_weight_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float eps,
    void* out_pre_bf16,
    void* out_norm_bf16,
    void* out_fp8,
    void* out_ue8m0);

/* mHC Post expand+mix (exact official comb[t, j, i] convention!):
 *   out_x[t, i, d] = bf16(post[t, i] * float(sub_out[t, d]) + sum_j comb[t, j, i] * float(residual[t, j, d])). */
LOOM_CUDA_API int32_t loom_dsv41_hc_post_bf16(
    void* stream,
    const void* sub_out_bf16,
    const void* residual_bf16,
    const float* post_f32,
    const float* comb_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* out_x_bf16);

/* mHC stream mean (for DSpark target layers {37, 38, 39}): out_bf16[t, d] = mean_s(x_bf16[t, s, d]). */
LOOM_CUDA_API int32_t loom_dsv41_hc_mean_bf16(
    void* stream,
    const void* x_bf16,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    void* out_bf16);

/* Complex-pair RoPE (or inverse conjugate RoPE) on the LAST `rope_dim` dims of [T, num_heads, head_dim] in-place.
 *   cos_table_f32, sin_table_f32: [max_pos, rope_dim/2] FP32 (plain theta=10000 or YaRN theta=160000). */
LOOM_CUDA_API int32_t loom_dsv41_rope_tail_complex_bf16(
    void* stream,
    void* x_bf16,
    const int32_t* positions_dev,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rope_dim,
    const float* cos_table_f32,
    const float* sin_table_f32,
    int32_t inverse);

/* DeepSeek-V4.1 SqrtSoftplus MoE Router Top-K:
 *   scores = sqrt(softplus(logits_f32 / gate_temp)), topk on (scores + bias_f32), gather unbiased scores,
 *   normalize by (sum + 1e-20), multiply by route_scale. */
LOOM_CUDA_API int32_t loom_dsv41_gate_sqrtsoftplus_topk(
    void* stream,
    const float* logits_f32,
    const float* bias_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    float gate_temp,
    float route_scale,
    int32_t* out_topk_ids,
    float* out_topk_weights);

/* DeepSeek-V4.1 Engram MXFP8 row dequantization:
 *   raw_fp8[num_rows, cols], raw_ue8m0[num_rows, cols/32] -> out_bf16[num_rows, cols]. */
LOOM_CUDA_API int32_t loom_dsv41_engram_dequant_mxfp8_bf16(
    void* stream,
    const void* raw_fp8_u8,
    const void* raw_ue8m0_u8,
    int32_t num_rows,
    int32_t cols,
    void* out_bf16);

/* DeepSeek-V4.1 Engram signed-sqrt sigmoid gated residual add into hc_mult streams in-place:
 *   kv_bf16[T, (hc_mult+1)*D] = concat(key[T, hc_mult, D], val[T, D]), qk_weight_f32[hc_mult, D]. */
LOOM_CUDA_API int32_t loom_dsv41_engram_gate_add_bf16(
    void* stream,
    void* inout_h_bf16,
    const void* kv_bf16,
    const float* qk_weight_f32,
    int32_t num_tokens,
    int32_t hc_mult,
    int32_t hidden_dim,
    float norm_eps);

/* CSA2 Ratio-2 Softmax-Pooled Compressor Step:
 *   kv_f32[T, D], gate_f32[T, D] for positions start_pos .. start_pos + T - 1.
 *   Uses persistent odd-token state (state_kv_f32[D], state_score_f32[D]) and outputs
 *   `out_num_completed` pooled BF16 pre-norm latents into out_pooled_bf16[num_completed, D]. */
LOOM_CUDA_API int32_t loom_dsv41_compressor_ratio2_pool(
    void* stream,
    const float* kv_f32,
    const float* gate_f32,
    float* state_kv_f32,
    float* state_score_f32,
    int32_t start_pos,
    int32_t num_tokens,
    int32_t head_dim,
    void* out_pooled_bf16);

/* CSA2 Indexer: 32-head ReLU-weighted scoring + optional candidate block selection (layer 20) /
 * candidate masking (layers 24,28,32,36) + sorted top-512 compressed indices (-1 padded).
 *   q_bf16: [T, index_n_heads, index_head_dim] (RoPE'd + inplace FP4-32-UE8M0)
 *   k_cache_bf16: [compress_total, index_head_dim] (RoPE'd + inplace FP4-32-UE8M0)
 *   weights_bf16: [T, index_n_heads] (raw weights_proj(x); kernel scales by (D^-0.5 * H^-0.5))
 *   candidates_mask_u8: [T, compress_total] uint8 bool mask (written if is_candidate_source; read if uses_candidates)
 *   out_topk_idxs: [T, topk_cap] int32 (sorted ascending compressed indices, -1 padded). */
LOOM_CUDA_API int32_t loom_dsv41_indexer_score_topk(
    void* stream,
    const void* q_bf16,
    const void* k_cache_bf16,
    const void* weights_bf16,
    int32_t start_pos,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t index_topk,
    int32_t is_candidate_source,
    int32_t uses_candidates,
    int32_t candidate_topk_blocks,
    int32_t candidate_block_size,
    float* scratch_scores_f32,
    uint8_t* candidates_mask_u8,
    int32_t* out_topk_idxs);

/* CSA2 & DSpark Unified Sparse Multi-Head Attention (FlashAttention online softmax + attn_sink):
 *   q_bf16:       [T, num_heads, head_dim]
 *   kv_win_bf16:  [win_len, head_dim]   (ring cache or prefill window KV)
 *   kv_new_bf16:  optional [new_len, head_dim] (staged non-destructive verify/draft KV; may be NULL)
 *   kv_comp_bf16: optional [comp_len, head_dim] (shared compressed KV cache; NULL for pure SWA / DSpark)
 *   attn_sink_f32:[num_heads] FP32
 *   win_idxs:     [T, win_k] int32 indices into kv_win (or >= win_len -> index into kv_new as idx - win_len; -1 = masked)
 *   comp_idxs:    optional [T, comp_k] int32 indices into kv_comp (-1 = masked; NULL if comp_k == 0)
 *   out_bf16:     [T, num_heads, head_dim] */
LOOM_CUDA_API int32_t loom_dsv41_sparse_attn_bf16(
    void* stream,
    const void* q_bf16,
    const void* kv_win_bf16,
    int32_t win_len,
    const void* kv_new_bf16,
    const void* kv_comp_bf16,
    const float* attn_sink_f32,
    const int32_t* win_idxs_dev,
    int32_t win_k,
    const int32_t* comp_idxs_dev,
    int32_t comp_k,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale,
    void* out_bf16);

/* DSpark autoregressive Markov logit refinement + greedy argmax for 1 draft position:
 *   logits_f32[vocab_size] += markov_head_bf16[vocab_size, rank] @ markov_embed_bf16[prev_tok, rank],
 *   writes greedy argmax -> out_next_tok_dev[0] and copies markov_embed -> out_embed_bf16[rank]. */
LOOM_CUDA_API int32_t loom_dsv41_dspark_markov_step(
    void* stream,
    float* inout_logits_f32,
    const void* markov_embed_table_bf16,
    const void* markov_head_bf16,
    const int32_t* prev_tok_dev,
    int32_t vocab_size,
    int32_t markov_rank,
    void* out_markov_embed_bf16,
    int32_t* out_next_tok_dev);

/* Device-driven Zero-Recapture CUDA Graph primitives for DeepSeek-V4.1-Flash: */

/* Build chronological sliding-window index table [T, out_stride] on GPU reading start_pos from device.
 *   mode == 0 (backbone causal, out_stride == win_len): [p0..q_pos] mapped to ring/staged, tail = -1.
 *   mode == 1 (DSpark bidirectional, out_stride == win_len + T): [win_valid] ring + [T] new, tail = -1. */
LOOM_CUDA_API int32_t loom_dsv41_build_win_idxs_devpos(
    void* stream,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t win_len,
    int32_t mode,
    int32_t* out_win_idxs);

/* Device-driven CSA2 ratio-2 softmax-pooled compressor + comp_positions generator (zero host H2D!).
 * Writes valid pooled rows [0..num_completed), zero-fills [num_completed..max_new), and fills
 * out_comp_pos[0..max_new) with valid positions (clamped to >=0). */
LOOM_CUDA_API int32_t loom_dsv41_compressor_ratio2_pool_devpos(
    void* stream,
    const float* kv_f32,
    const float* gate_f32,
    float* state_kv_f32,
    float* state_score_f32,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t head_dim,
    int32_t max_new,
    void* out_pooled_bf16,
    int32_t* out_comp_pos);

/* GPU-side DSparkConfidenceHead: computes FP64 dot(cat(hidden[b], markov_emb[b]), conf_proj) -> sigmoid! */
LOOM_CUDA_API int32_t loom_dsv41_dspark_confidence_probs(
    void* stream,
    const void* hidden_bf16,
    const void* markov_emb_bf16,
    const float* conf_proj_f32,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t markov_rank,
    float* out_probs_f32);

/* ============================================================================
 * DeepSeek-V4.1-Flash Official §2.4.4 True Packed Low-Bit KV Cache Primitives
 *   - SWA Window KV (dim=512):    OCP MXFP8 block-32  -> 512 B E4M3 + 16 B UE8M0 = 528 B/slot
 *   - DSA Compress KV (dim=512):  NVFP4 block-16      -> 256 B E2M1 + 32 B E4M3  = 288 B/slot (no scale_2)
 *   - Indexer K (dim=128):        OCP MXFP4 block-32  ->  64 B E2M1 +  4 B UE8M0 =  68 B/slot
 *   Global KV/tok = 3 * (288 + 68) / 2 + 1 * (288 + 68) = 534 + 356 = 890 B/tok exact!
 *   0-ULP bit-exact parity with fake-quantized BF16 reference!
 * ============================================================================ */
static inline size_t loom_dsv41_mxfp8_kv_row_bytes(int32_t dim) {
  return (size_t)dim + (size_t)(dim / 32);
}

static inline size_t loom_dsv41_nvfp4_kv_row_bytes(int32_t dim) {
  return (size_t)(dim / 2) + (size_t)(dim / 16);
}

static inline size_t loom_dsv41_mxfp4_kv_row_bytes(int32_t dim) {
  return (size_t)(dim / 2) + (size_t)(dim / 32);
}

LOOM_CUDA_API int32_t loom_dsv41_quant_pack_mxfp8_kv(
    void* stream,
    const void* src_bf16,
    int32_t rows,
    int32_t dim,
    void* dst_mxfp8);

LOOM_CUDA_API int32_t loom_dsv41_quant_pack_nvfp4_kv(
    void* stream,
    const void* src_bf16,
    int32_t rows,
    int32_t dim,
    void* dst_nvfp4);

LOOM_CUDA_API int32_t loom_dsv41_quant_pack_nvfp4_kv_devpos(
    void* stream,
    const void* src_bf16,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t dim,
    void* dst_cache_nvfp4);

LOOM_CUDA_API int32_t loom_dsv41_quant_pack_mxfp4_kv(
    void* stream,
    const void* src_bf16,
    int32_t rows,
    int32_t dim,
    void* dst_mxfp4);

LOOM_CUDA_API int32_t loom_dsv41_quant_pack_mxfp4_kv_devpos(
    void* stream,
    const void* src_bf16,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t dim,
    void* dst_cache_mxfp4);

LOOM_CUDA_API int32_t loom_dsv41_write_ring_kv_bytes_devpos(
    void* stream,
    const void* src_rows,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t win_len,
    int32_t row_bytes,
    void* dst_ring_rows);

LOOM_CUDA_API int32_t loom_dsv41_commit_verify_kv_batch(
    void* stream,
    const void* const* win_src_ptrs,
    void* const* win_dst_ptrs,
    int32_t num_win_layers,
    int32_t accepted_count,
    int32_t start_pos,
    int32_t win_len,
    int32_t win_row_bytes,
    const void* const* comp_src_ptrs,
    void* const* comp_dst_ptrs,
    int32_t num_comp_copies,
    int32_t comp_row_bytes);

LOOM_CUDA_API int32_t loom_dsv41_indexer_score_topk_mxfp4(
    void* stream,
    const void* q_bf16,
    const void* k_cache_mxfp4,
    const void* weights_bf16,
    int32_t start_pos,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t compress_total,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t index_topk,
    int32_t is_candidate_source,
    int32_t uses_candidates,
    int32_t candidate_topk_blocks,
    int32_t candidate_block_size,
    float* scratch_scores_f32,
    uint8_t* candidates_mask_u8,
    int32_t* out_topk_idxs);

LOOM_CUDA_API int32_t loom_dsv41_indexer_score_topk_mxfp4_devpos(
    void* stream,
    const void* q_bf16,
    const void* k_cache_mxfp4,
    const void* weights_bf16,
    const int32_t* start_pos_dev,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t scores_stride,
    int32_t index_n_heads,
    int32_t index_head_dim,
    int32_t index_topk,
    int32_t is_candidate_source,
    int32_t uses_candidates,
    int32_t candidate_topk_blocks,
    int32_t candidate_block_size,
    float* scratch_scores_f32,
    uint8_t* candidates_mask_u8,
    int32_t* out_topk_idxs);

LOOM_CUDA_API int32_t loom_dsv41_sparse_attn_packed(
    void* stream,
    const void* q_bf16,
    const void* kv_win_mxfp8,
    int32_t win_len,
    const void* kv_new_mxfp8,
    const void* kv_comp_nvfp4,
    const float* attn_sink_f32,
    const int32_t* win_idxs_dev,
    int32_t win_k,
    const int32_t* comp_idxs_dev,
    int32_t comp_k,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    float softmax_scale,
    void* out_bf16);

/* ============================================================================
 * Sprint 7 SM120 Fused Decode Primitives (0-ULP Exact, 0 Spills, CUDA-Graph Safe)
 * ============================================================================ */

/* Stage 1 of 16-way single-warp Grid-Split-K MXFP8 decode GEMM writing raw FP32 partials [16, m, n]
 * for fusion directly into loom_dev_hc_up_mix_fp8_splitk16_bf16 (eliminates 81 reduce launches/step!). */
LOOM_CUDA_API int32_t loom_cuda_gemm_mxfp8_decode_grid_splitk16_partial(
    void* stream,
    const void* a_fp8_u8,
    const void* a_ue8m0_u8,
    const void* b_fp8_u8,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_partial_f32);

/* Stage 1 of 16-way single-warp Grid-Split-K Native BF16 TC decode GEMM writing raw FP32 partials [16, m, n]
 * for fusion directly into loom_dev_hc_up_mix_bf16_splitk16 (0-ULP M=1..8 invariant, -81 reduce launches/step!). */
LOOM_CUDA_API int32_t loom_cuda_gemm_bf16_grid_splitk16_partial(
    void* stream,
    const void* a_bf16,
    const void* b_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    float* out_partial_f32);

/* Fused 16-way Split-K reduction + Native BF16 TC HC up-mix (T=1..32, LR=256, HC=4) + optional raw_inj write [T, 4]. */
LOOM_CUDA_API int32_t loom_dev_hc_up_mix_bf16_splitk16(
    void* stream,
    const void* h_norm_bf16,
    const float* splitk16_partial_f32,
    int32_t down_stride,
    const void* up_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* tmp_ds_scratch,
    void* out_bf16,
    void* out_inj_bf16_opt);

/* Fused 16-way Split-K reduction + HC up-mix FP8-G32 (T=1..32, LR=256, HC=4) + optional raw_inj write [T, 4]. */
LOOM_CUDA_API int32_t loom_dev_hc_up_mix_fp8_splitk16_bf16(
    void* stream,
    const void* h_norm_bf16,
    const float* splitk16_partial_f32,
    const float* down_row_scales_f32,
    int32_t down_stride,
    const void* up_fp8,
    const void* up_sf_f16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* out_bf16,
    void* out_inj_bf16_opt);

/* SM120 2-stage pre-quantized Split-K16 HC up-mix FP8-G32 (T=1..32, LR=256, HC=4):
 * Stage 1 reduces splitk16_partial ONCE into pre-quantized ds_f8[T,64]+ds_sc[T,8] in tmp_ds_scratch (>= T*288 B)
 * (+ optional out_inj_bf16_opt[T,4]); Stage 2 runs register-direct 8-CTA/SM MMA with zero s_w SMEM. 0-ULP exact! */
LOOM_CUDA_API int32_t loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16(
    void* stream,
    const void* h_norm_bf16,
    const float* splitk16_partial_f32,
    const float* down_row_scales_f32,
    int32_t down_stride,
    const void* up_fp8,
    const void* up_sf_f16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* tmp_ds_scratch,
    void* out_bf16,
    void* out_inj_bf16_opt);

/* Fused HC residual inject + RMSNorm(+1) + MXFP8 activation quantization (D=2048, eliminates 40 launches/step!). */
LOOM_CUDA_API int32_t loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16(
    void* stream,
    const void* sub_out_bf16,
    const void* raw_inj_bf16,
    int32_t inj_stride,
    const void* norm_weight_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    float eps,
    void* inout_h_bf16,
    void* out_hn_bf16,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Fused Shared-Gate Add + HC residual inject + next-layer RMSNorm(+1) + MXFP8 quant (D=2048, -39 launches/step!). */
LOOM_CUDA_API int32_t loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream,
    const void* routed_out_bf16,
    const void* shared_out_bf16,
    const void* shared_scalar_bf16,
    const void* raw_inj_bf16,
    int32_t inj_stride,
    const void* norm_weight_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    float eps,
    void* inout_h_bf16,
    void* out_hn_bf16,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Fused SwiGLU split ([T, 2*I] -> [gate, up]) + block-32 MXFP8 activation quant (0-ULP, eliminates 3 launches/L). */
LOOM_CUDA_API int32_t loom_dev_swiglu_split_mxfp8(
    void* stream,
    const void* gu_bf16,
    int32_t num_tokens,
    int32_t inter_dim,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Fused SwiGLU split ([T, 2*I] BF16 -> [T, I] BF16: silu(gate) * up, eliminates 2 copy_strided launches/L). */
LOOM_CUDA_API int32_t loom_dev_swiglu_split_bf16(
    void* stream,
    const void* gu_bf16,
    int32_t num_tokens,
    int32_t inter_dim,
    void* out_bf16);

/* Fused QSA QKV prep: split(Q,gate,K,V,idx_qk) + RMSNorm(+1)(Q,K) + NeoX RoPE(Q,K) + optional idx_k_raw scatter (-50 launches/step). */
LOOM_CUDA_API int32_t loom_dev_qsa_qkv_prep_bf16(
    void* stream,
    const void* fused_bf16,
    const void* q_norm_w_bf16,
    const void* k_norm_w_bf16,
    const int32_t* rope_pos_dev,
    const int32_t* slot_map_opt,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t idx_q_dim,
    int32_t idx_d,
    float rope_theta,
    float eps,
    void* q_out_bf16,
    void* gate_out_bf16,
    void* k_out_bf16,
    void* v_out_bf16,
    void* idx_qk_out_opt,
    void* idx_k_raw_dst_opt);

/* Fused DFlash2 QKVG prep + ring/linear KV scatter: 9 launches -> 1 launch/layer. */
LOOM_CUDA_API int32_t loom_dev_dflash_qkvg_prep_ring_bf16(
    void* stream,
    const void* fused_qkvg_bf16,
    const void* q_norm_w_bf16,
    const void* k_norm_w_bf16,
    const int32_t* pos_dev,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    float rope_theta,
    float eps,
    void* q_out_bf16,
    void* gate_out_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16);

/* Fused official DFlash2 QKV (no output gate) prep + plain/plus1 RMSNorm + NeoX RoPE + ring/linear KV scatter. */
LOOM_CUDA_API int32_t loom_dev_dflash_qkv_prep_ring_bf16(
    void* stream,
    const void* fused_qkv_bf16,
    const void* q_norm_w_bf16,
    const void* k_norm_w_bf16,
    const int32_t* pos_dev,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t ring_cap,
    int32_t norm_plus_one,
    float rope_theta,
    float eps,
    void* q_out_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16);

/* Fused GDN split_gdn_in + causal_conv1d(K=4, dil=1, apply_silu): 2 launches -> 1 launch/layer (-30 launches/step).
 * Optional qkv_save_opt writes pre-conv raw QKV rows for speculative rollback directly from registers! */
LOOM_CUDA_API int32_t loom_dev_split_gdn_conv1d_k4_bf16(
    void* stream,
    const void* fused_bf16,
    const void* conv_weight_bf16,
    void* conv_state_bf16,
    int32_t num_tokens,
    int32_t conv_dim,
    int32_t val_dim,
    int32_t num_v_heads,
    int32_t apply_silu,
    void* qkv_save_opt,
    void* qkv_conv_out_bf16,
    void* z_out_bf16,
    void* b_out_bf16,
    void* a_out_bf16);

/* V2Pools ping-pong variant of loom_dev_split_gdn_conv1d_k4_bf16 (num_seqs == 1, CUDA-Graph safe):
 * reads state_in_slots[0], writes state_out_slots[0] in conv_state_pool_bf16 over cu_tokens[0]..cu_tokens[1]. */
LOOM_CUDA_API int32_t loom_dev_split_gdn_conv1d_k4_pooled_bf16(
    void* stream,
    const void* fused_bf16,
    const void* conv_weight_bf16,
    void* conv_state_pool_bf16,
    const int32_t* state_in_slots,
    const int32_t* state_out_slots,
    const int32_t* cu_tokens,
    int32_t num_tokens,
    int32_t conv_dim,
    int32_t val_dim,
    int32_t num_v_heads,
    int32_t apply_silu,
    void* qkv_save_opt,
    void* qkv_conv_out_bf16,
    void* z_out_bf16,
    void* b_out_bf16,
    void* a_out_bf16);

/* Multi-layer batched GDN speculative rollback descriptor (all 30 linear layers in 2 launches instead of 60!). */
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

/* Batched multi-layer causal_conv1d(K=4, dil=1, SiLU) + state-only GDN rollback across all linear layers (0-ULP!). */
LOOM_CUDA_API int32_t loom_cuda_qwen4_multilayer_gdn_rollback_bf16(
    void* stream,
    const LoomQwen4GdnRollbackLayerDesc* layer_descs_dev,
    int32_t num_layers,
    const int32_t* state_slot_dev,
    const int32_t* cu_tokens_dev,
    int32_t conv_dim,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t key_head_dim,
    int32_t val_head_dim,
    float eps);

/* SM120 2-stage pre-quantized Split-K16 HC up-mix FP8-G32 + fused MXFP8 output quantize (eliminates 80 quant launches/step!). */
LOOM_CUDA_API int32_t loom_cuda_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16(
    void* stream,
    const void* h_norm_bf16,
    const float* splitk16_partial_f32,
    const float* down_row_scales_f32,
    int32_t down_stride,
    const void* up_fp8,
    const void* up_sf_f16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    int32_t lowrank_dim,
    void* tmp_ds_scratch,
    void* out_bf16,
    void* out_inj_bf16_opt,
    void* out_mxfp8_fp8_u8,
    void* out_mxfp8_sc_u8);

/* SM120 fused Router Softmax+TopK + NVFP4 activation quant + unique dedup + W4A4 NVFP4 MoE (eliminates 40 router launches/step!).
 * When out_partial_dev_opt is non-null, skips moe_reduce and writes the FP32 [T, K, D] partial pointer to *out_partial_dev_opt. */
LOOM_CUDA_API int32_t loom_cuda_nvfp4_moe_router_topk_bf16(
    void* stream,
    const void* x_bf16,
    const float* router_logits_f32,
    const LoomNvfp4ExpertPtrs* experts_host,
    int32_t num_experts_total,
    int32_t norm_prob,
    int32_t* topk_ids_dev,
    float* topk_weights_dev,
    int32_t num_tokens,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    void* out_bf16,
    const float** out_partial_dev_opt);

/* SM120 fused MoE partial FP32 reduction + Shared-Gate Add + HC Inject + RMSNorm(+1) + MXFP8 quant (D==2048). */
LOOM_CUDA_API int32_t loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream,
    const float* partial_out_f32,
    const int32_t* topk_ids_dev,
    int32_t top_k,
    const void* shared_out_bf16,
    const void* shared_scalar_bf16,
    const void* raw_inj_bf16,
    int32_t inj_stride,
    const void* norm_weight_bf16,
    int32_t num_tokens,
    int32_t hc_count,
    int32_t hidden_dim,
    float eps,
    void* inout_h_bf16,
    void* out_hn_bf16,
    void* out_fp8_u8,
    void* out_ue8m0_u8);

/* Mechanism #3 (0-ULP): Device-side greedy speculative verification + pipe_state packet (Metal 4 & CUDA SM120). */
typedef struct LoomSpecPipeState {
  int32_t accepted_count;     /* 1 .. draft_k + 1 */
  int32_t bonus_token;        /* target_argmax[accepted_count - 1] */
  int32_t next_pos;           /* start_pos + accepted_count */
  int32_t pad0;
  int32_t accepted_tokens[8]; /* emitted tokens [0 .. accepted_count - 1] */
  int32_t mtp_commit_toks[8]; /* [verify_toks[1..acc-1], bonus_token] */
} LoomSpecPipeState;

LOOM_CUDA_API int32_t loom_dev_spec_greedy_accept(
    void* stream,
    const int32_t* target_argmax_dev,
    const int32_t* verify_toks_dev,
    int32_t draft_k,
    int32_t start_pos,
    LoomSpecPipeState* out_pipe_state_dev);

/* Mechanism #2 (0-ULP): Metal UMA bounded atomic-spin gated command buffer pre-submission (no-op on CUDA/CPU). */
LOOM_CUDA_API int32_t loom_metal_gate_begin(
    void* stream,
    int32_t* out_token_id_dev,
    uint32_t* out_status_dev,
    uint32_t max_spin_iters);
LOOM_CUDA_API int32_t loom_metal_gate_release(void* stream, int32_t token_id);
LOOM_CUDA_API int32_t loom_metal_gate_settle(void* stream);

/* Explicit concurrent compute region hints (MTLDispatchTypeConcurrent + MTLBarrierScopeBuffers on Metal 4;
 * zero-overhead no-op returning 0 on CUDA/CPU). Supports nesting; callers must place a barrier between
 * dependent dispatches inside an active concurrent region. */
LOOM_CUDA_API int32_t loom_dev_concurrent_begin(void* stream);
LOOM_CUDA_API int32_t loom_dev_concurrent_barrier(void* stream);
LOOM_CUDA_API int32_t loom_dev_concurrent_end(void* stream);

/* Zero-Copy-Engine SM publish of 16B-aligned device packet into host-mapped UVA memory + system-scope
 * release increment on `flag_mapped_dev`. CUDA-Graph-capturable even when StreamMemOps=0 (WSL2 WDDM). */
LOOM_CUDA_API int32_t loom_dsv41_publish_pkt_and_signal(
    void* stream,
    const void* src_dev,
    void* dst_mapped_dev,
    size_t bytes,
    uint32_t* flag_mapped_dev);

/* Flush stream queue and spin on host-mapped signal counter until >= target_seq (with bounded fallback
 * to loom_cuda_stream_sync on timeout/error). Eliminates per-layer WDDM cudaStreamSynchronize traps. */
LOOM_CUDA_API int32_t loom_dev_wait_mapped_signal(
    void* stream,
    const uint32_t* host_flag,
    uint32_t target_seq,
    uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_DEVICE_OPS_H */
