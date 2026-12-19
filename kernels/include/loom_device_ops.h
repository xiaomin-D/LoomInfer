#ifndef LOOM_DEVICE_OPS_H
#define LOOM_DEVICE_OPS_H

#include "loom_runtime.h"
#include "loom_ops_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Loom Kernel Layer 2: Backend-Neutral Core Compute Primitives
 *
 * Shared across CUDA SM120 and Apple Silicon Metal 4 backends.
 * Model-specific and ISA-specific operations live in optional extension tables:
 *   - loom_ext_hy4.h   (loom_dev_get_ext_hy4)
 *   - loom_ext_dsv41.h (loom_dev_get_ext_dsv41)
 *   - loom_ext_qwen4.h (loom_dev_get_ext_qwen4)
 *   - loom_ext_muse.h  (loom_dev_get_ext_muse)
 * ============================================================================ */

/* Two-tier L1 (VRAM) + L2 (host pinned UVA / UMA) paged KV pool view. */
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

/* Scale-factor layout helpers (NVFP4 block-16 E4M3). */
LOOM_DEVICE_API size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim);
LOOM_DEVICE_API int32_t loom_cuda_swizzle_e4m3_scales(
    void* stream, const void* src_linear_sf, void* dst_swizzled_sf, int32_t rows, int32_t k_dim);
LOOM_DEVICE_API int32_t loom_cuda_swizzle_e4m3_scales_grouped(
    void* stream, const void* src_linear_sf, void* dst_swizzled_sf,
    const int32_t* h_rows_per_group, int32_t num_groups, int32_t k_dim);
LOOM_DEVICE_API int32_t loom_cuda_swizzle_e4m3_scales_inplace_batch(
    void* stream, void* const* h_sf_ptrs, int32_t num_tensors, int32_t rows, int32_t k_dim);

/* Returns 1 when hardware SM120 MXFP8 block-scaled tensor cores are active, 0 otherwise. */
LOOM_DEVICE_API int32_t loom_cuda_has_sm120_mxfp8(void);

/* Core BF16 GEMM (A[m,k] x B[n,k]^T + optional bias). */
LOOM_DEVICE_API int32_t loom_cuda_gemm_bf16(
    void* stream, const void* a_bf16, const void* b_bf16, const void* bias_bf16,
    int32_t m, int32_t n, int32_t k, float alpha, float beta, void* c_bf16);
LOOM_DEVICE_API int32_t loom_cuda_gemm_bf16_f32out(
    void* stream, const void* a_bf16, const void* b_bf16,
    int32_t m, int32_t n, int32_t k, float alpha, float beta, float* c_f32);

/* Core elementwise, norm, embedding, sampling & row-movement ops. */
LOOM_DEVICE_API int32_t loom_cuda_rmsnorm_bf16(
    void* stream, const void* x_bf16, const void* weight_bf16,
    int32_t rows, int32_t dim, float eps, void* out_bf16);
LOOM_DEVICE_API int32_t loom_cuda_sigmoid_gate_mul_bf16(
    void* stream, void* y_inout_bf16, const void* gate_bf16, int64_t num_elems);
LOOM_DEVICE_API int32_t loom_cuda_swiglu_bf16(
    void* stream, const void* gate_bf16, const void* up_bf16,
    int64_t num_elems, float limit, void* out_bf16);
LOOM_DEVICE_API int32_t loom_cuda_embed_lookup_ihc(
    void* stream, const void* embed_bf16, const int32_t* token_ids_dev,
    int32_t num_tokens, int32_t vocab_size, int32_t hidden_dim,
    int32_t hc_count, void* out_h_bf16);
LOOM_DEVICE_API int32_t loom_cuda_broadcast_rows_ihc(
    void* stream, const void* src_rows_bf16, int32_t num_tokens,
    int32_t hidden_dim, int32_t hc_mult, void* out_residual_bf16);
LOOM_DEVICE_API int32_t loom_cuda_add_bf16(
    void* stream, const void* a_bf16, const void* b_bf16, int64_t num_elems, void* out_bf16);
LOOM_DEVICE_API int32_t loom_cuda_argmax_f32(
    void* stream, const float* logits_f32, int32_t num_tokens, int32_t vocab_size,
    int32_t* out_ids_dev);
LOOM_DEVICE_API int32_t loom_cuda_argmax_prob_f32(
    void* stream, const float* logits_f32, int32_t num_tokens, int32_t vocab_size,
    int32_t* out_ids_dev, float* out_probs_dev);
LOOM_DEVICE_API int32_t loom_cuda_copy_strided_bf16(
    void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_off,
    void* dst_bf16, int32_t dst_stride, int32_t dst_col_off, int32_t rows, int32_t cols);
LOOM_DEVICE_API int32_t loom_dev_topk_f32(
    void* stream, const float* logits_f32, int32_t num_tokens, int32_t vocab_size,
    int32_t k, int32_t* out_ids_dev, float* out_vals_dev);
LOOM_DEVICE_API int32_t loom_dev_scatter_rows_bf16(
    void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_off,
    void* dst_bf16, int32_t dst_stride, const int32_t* dst_rows_dev,
    int32_t num_rows, int32_t cols);

/* Copy one physical KV page between L1/L2 tiers in a LoomKvShuttleView. */
LOOM_DEVICE_API int32_t loom_dev_copy_kv_page_shuttle(
    void* stream, const LoomKvShuttleView* shuttle,
    void* idx_k_grp_pool_opt, void* idx_k_raw_pool_opt,
    int32_t src_page_id, int32_t dst_page_id,
    int32_t num_kv_heads, int32_t head_dim,
    int32_t idx_head_dim, int32_t idx_compress_ratio, int32_t fp8_kv);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_DEVICE_OPS_H */
