/*
 * Unsupported-op stubs for CUDA-only (HY4 MLA / SM120 NVFP4) symbols on Metal.
 * Kept separate from metal_ops.mm so Metal runtime implementations stay clean and readable.
 */
#include "loom_device_ops.h"

extern "C" {

int32_t loom_cuda_quantize_bf16_to_nvfp4(void*, const void*, int32_t, int32_t, float, void*, void*) { return -1; }
int32_t loom_cuda_nvfp4_gemm(void*, const void*, const void*, const void*, const void*,
                             int32_t, int32_t, int32_t, float, void*) { return -1; }
int32_t loom_cuda_nvfp4_grouped_gemm(void*, const void*, const void*, const void*, const void*,
                                     const float*, const int32_t*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_nvfp4_grouped_gemm_ptrs(void*, const void*, const void*, const void* const*,
                                          const void* const*, const float*, const int32_t*,
                                          int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_hisparse_resolve(void*, const int32_t*, int32_t, int32_t*, uint64_t*, int32_t*,
                                   int32_t, uint64_t, int32_t*, int32_t*, int32_t*, int32_t*) { return -1; }
int32_t loom_cuda_engram_lookup_norm(void*, const void*, const void*, const uint8_t*, const void*,
                                     int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_engram_gated_update(void*, const void*, const void*, const uint8_t*, const void*,
                                      const void*, const void*, const void*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_gemm_bf16_f32w_f32out(void*, const void*, const float*, int32_t, int32_t, int32_t, float*) { return -1; }
int32_t loom_cuda_gemm_strided_batched_bf16(void*, const void*, int64_t, int64_t, const void*, int64_t, int64_t,
                                            bool, int32_t, int32_t, int32_t, int32_t, void*, int64_t, int64_t) { return -1; }
int32_t loom_cuda_rmsnorm_strided_bf16(void*, const void*, int32_t, const void*, int32_t, int32_t, float, void*, int32_t) { return -1; }
int32_t loom_cuda_ihc_pre(void*, const void*, const float*, const float*, const float*,
                          int32_t, int32_t, int32_t, float, float, float, void*, float*) { return -1; }
int32_t loom_cuda_ihc_post(void*, const void*, const float*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_ihc_head(void*, const void*, const float*, const float*, const float*,
                           int32_t, int32_t, int32_t, float, float, void*) { return -1; }
int32_t loom_cuda_rope_interleaved_bf16(void*, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t,
                                        int32_t, int32_t, float) { return -1; }
int32_t loom_cuda_mla_absorbed_attn_bf16(void*, const void*, const void*, int32_t, int32_t,
                                         const void*, const void*, const int32_t*, const float*,
                                         int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*) { return -1; }
int32_t loom_cuda_moe_router_sigmoid_topk(void*, const float*, const float*, int32_t, int32_t, int32_t,
                                          bool, float, int32_t*, float*) { return -1; }
int32_t loom_cuda_gather_rows_bf16(void*, const void*, const int32_t*, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_quantize_bf16_to_nvfp4_grouped(void*, const void*, const int32_t*, const float*,
                                                 int32_t, int32_t, void*, void*) { return -1; }
int32_t loom_cuda_scatter_weighted_add_bf16_to_f32(void*, const void*, const int32_t*, const float*,
                                                   int32_t, int32_t, float*) { return -1; }
int32_t loom_cuda_add_f32_to_bf16(void*, const float*, const float*, int64_t, void*) { return -1; }
int32_t loom_cuda_hisparse_scatter_kv(void*, const void*, const void*, const int32_t*,
                                      int32_t, int32_t, int32_t, void*, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_sparse_attn_bf16(void*, const void*, const void*, int32_t, int32_t,
                                                const void*, const void*, const int32_t*, int32_t,
                                                const float*, int32_t, int32_t, int32_t, int32_t,
                                                int32_t, int32_t, float, void*) { return -1; }
int32_t loom_cuda_indexer_pool_groups_bf16(void*, const void*, const float*, const float*, const float*,
                                           const void*, const int32_t*, int32_t, int32_t, float, float,
                                           void*) { return -1; }
int32_t loom_cuda_indexer_score_topk(void*, const void*, const float*, const void*, const int32_t*,
                                     int32_t, int32_t, int32_t, int32_t, int32_t, float*, int32_t*) { return -1; }
int32_t loom_cuda_gated_residual_add_bf16(void*, const void*, const void*, const void*, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_dfly_attn_bf16(void*, const void*, const void*, int32_t, int32_t,
                                              const void*, const void*, const int32_t*, int32_t, int32_t,
                                              const void*, const void*, const float*, int32_t, int32_t,
                                              int32_t, int32_t, bool, float, void*) { return -1; }
int32_t loom_cuda_scatter_weighted_add_bf16_to_f64(void*, const void*, const int32_t*, const float*,
                                                   int32_t, int32_t, double*) { return -1; }
int32_t loom_cuda_scatter_weighted_set_bf16_to_f64(void*, const void*, const int32_t*, const float*,
                                                   int32_t, int32_t, int32_t, double*) { return -1; }
int32_t loom_cuda_add_f64_to_bf16(void*, const double*, const double*, int64_t, void*) { return -1; }
int32_t loom_cuda_ihc_pre_rmsnorm(void*, const void*, const float*, const float*, const float*,
                                  const void*, int32_t, int32_t, int32_t, float, float, float,
                                  void*, void*, float*) { return -1; }
int32_t loom_cuda_mla_absorbed_dfly_attn_bf16_devlen(void*, const void*, const void*, int32_t, int32_t,
                                                     const void*, const void*, const int32_t*, const int32_t*, int32_t,
                                                     const void*, const void*, const float*, int32_t, int32_t,
                                                     int32_t, int32_t, bool, float, void*) { return -1; }
int32_t loom_cuda_kv_norm_rope_write_devpos(void*, const void*, const void*, const int32_t*, const int32_t*,
                                            int32_t, int32_t, int32_t, float, float, void*, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_attn_bf16_devlen(void*, const void*, const void*, int32_t, int32_t,
                                                const void*, const void*, const int32_t*, const float*,
                                                int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t,
                                                float, void*) { return -1; }
int32_t loom_cuda_quantize_bf16_to_fp8_rowwise(void*, const void*, int32_t, int32_t, void*, float*) { return -1; }
int32_t loom_cuda_dequant_fp8_rowwise_to_bf16(void*, const void*, const float*, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_gemm_fp8_w8a16_bf16(void*, const void*, const void*, const float*, const void*,
                                      int32_t, int32_t, int32_t, float, float, void*, void*) { return -1; }
int32_t loom_cuda_gemm_fp8_w8a16_dual_bf16(void*, const void*, const void*, const float*, int32_t, void*,
                                           const void*, const float*, int32_t, void*, int32_t, int32_t) { return -1; }
int32_t loom_cuda_gemm_fp8_w8a16_f32out(void*, const void*, const void*, const float*,
                                        int32_t, int32_t, int32_t, float, float, float*, void*) { return -1; }
int32_t loom_cuda_gemm_strided_batched_fp8_w8a16_bf16(void*, const void*, int64_t, int64_t, const void*, const float*,
                                                      int32_t, int32_t, int32_t, int32_t, void*, int64_t, int64_t, void*) { return -1; }
int32_t loom_cuda_kv_norm_rope_write_mxfp8_devpos(void*, const void*, const void*, const int32_t*, const int32_t*,
                                                  int32_t, int32_t, int32_t, int32_t, float, float, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_attn_mxfp8_devlen(void*, const void*, const void*, int32_t, int32_t,
                                                 const void*, const int32_t*, const float*, int32_t,
                                                 const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
                                                 int32_t, float, void*) { return -1; }
int32_t loom_cuda_hisparse_scatter_kv_mxfp8(void*, const void*, const int32_t*, int32_t, int32_t, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_sparse_attn_mxfp8(void*, const void*, const void*, int32_t, int32_t,
                                                 const void*, const int32_t*, int32_t, const float*,
                                                 int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                                 float, void*) { return -1; }
int32_t loom_cuda_mla_absorbed_dfly_attn_mxfp8_devlen(void*, const void*, const void*, int32_t, int32_t,
                                                      const void*, const int32_t*, const int32_t*, int32_t, int32_t,
                                                      const void*, const float*, int32_t, int32_t, int32_t, int32_t,
                                                      bool, float, void*) { return -1; }
int32_t loom_cuda_indexer_pool_groups_mxfp4(void*, const void*, const float*, const float*, const float*,
                                            const void*, const int32_t*, int32_t, int32_t, float, float,
                                            void*, void*) { return -1; }
int32_t loom_cuda_indexer_score_topk_mxfp4(void*, const void*, const float*, const void*, const void*,
                                           const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
                                           float*, int32_t*) { return -1; }
int32_t loom_cuda_hisparse_map_slots_gpu(void*, const int32_t*, const int32_t*, int32_t, int32_t,
                                         int32_t*, int32_t*) { return -1; }
int32_t loom_cuda_hisparse_update_slot_map_gpu(void*, int32_t*, const int32_t*, const int32_t*,
                                               int32_t, int32_t) { return -1; }
int32_t loom_cuda_nvfp4_mlp_small_m(void*, const void*, int32_t, int32_t, int32_t,
                                    const void*, const void*, float, float,
                                    const void*, const void*, float, float,
                                    const void*, const void*, float, float,
                                    float, void*, void*, void*, void*) { return -1; }
int32_t loom_cuda_nvfp4_decode_moe_f64(void*, const void*, const LoomNvfp4DecodeExpertDesc*,
                                       int32_t, const int32_t*, const float*,
                                       int32_t, int32_t, int32_t, float,
                                       void*, void*, void*, void*, double*) { return -1; }
int32_t loom_cuda_nvfp4_decode_moe_set_f64(void*, const void*, const LoomNvfp4DecodeExpertDesc*,
                                           int32_t, const int32_t*, const float*,
                                           int32_t, int32_t, int32_t, int32_t, float,
                                           void*, void*, void*, void*, double*) { return -1; }
int32_t loom_cuda_topk_prob_f32(void*, const float*, int32_t, int32_t, int32_t, int32_t*, float*) { return -1; }
int32_t loom_cuda_mla_absorbed_attn_mxfp8_tree(void*, const void*, const void*, int32_t, int32_t,
                                               const void*, const int32_t*, const float*, int32_t,
                                               const int32_t*, int32_t, int32_t, int32_t, int32_t,
                                               int32_t, int32_t, float, const uint64_t*, void*) { return -1; }
int32_t loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled(void*, const void*, int32_t, int32_t, float, void*, void*) { return -1; }
int32_t loom_cuda_nvfp4_gemv_f32out(void*, const void*, const void*, const void*, float, int32_t, int32_t, int32_t,
                                    float*, void*) { return -1; }
int32_t loom_cuda_quantize_bf16_to_mxfp8(void*, const void*, int32_t, int32_t, void*, void*) { return -1; }
int32_t loom_cuda_sigmoid_gate_mul_mxfp8(void*, const void*, const void*, int32_t, int32_t, void*, void*) { return -1; }
int32_t loom_cuda_gemm_mxfp8_decode_bf16(void*, const void*, const void*, const void*, const float*, const void*,
                                         int32_t, int32_t, int32_t, float, float, void*) { return -1; }
int32_t loom_cuda_gemm_mxfp8_decode_dual_bf16(void*, const void*, const void*,
                                              const void*, const float*, int32_t, void*,
                                              const void*, const float*, int32_t, void*,
                                              int32_t, int32_t) { return -1; }
int32_t loom_dev_shared_swiglu_mxfp8(void*, const void*, int32_t, int32_t, void*, void*, void*) { return -1; }

int32_t loom_dsv41_act_quant_mxfp8(void*, const void*, int32_t, int32_t, void*, void*) { return -1; }
int32_t loom_dsv41_act_quant_inplace_bf16(void*, void*, int32_t, int32_t, int32_t) { return -1; }
int32_t loom_dsv41_fp8_b32_gemm_bf16(void*, const void*, const void*, const void*, const void*,
                                     int32_t, int32_t, int32_t, float, void*) { return -1; }
int32_t loom_dsv41_wo_a_grouped_mxfp8_bf16(void*, const void*, const void*, const void*, const void*,
                                           int32_t, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_mxfp4_moe_assigns_bf16_ex(void*, const void*, const void*, const LoomMxfp4ExpertPtrs*, int32_t,
                                             const int32_t*, const int32_t*, const int32_t*, const float*,
                                             int32_t, int32_t, int32_t, float, uint32_t, void*, void*, void*, void*) { return -1; }
int32_t loom_dsv41_mxfp4_moe_assigns_bf16(void*, const void*, const void*, const LoomMxfp4ExpertPtrs*, int32_t,
                                          const int32_t*, const int32_t*, const int32_t*, const float*,
                                          int32_t, int32_t, int32_t, float, void*, void*, void*, void*) { return -1; }
int32_t loom_dsv41_reduce_moe_slots_bf16(void*, const void*, const void*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_reduce_moe_hc_post_bf16(void*, const void*, const void*, const void*, const float*, const float*,
                                           int32_t, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_clamped_swiglu_bf16(void*, const void*, const void*, int64_t, float, void*) { return -1; }
int32_t loom_dsv41_hc_mixes(void*, const void*, const float*, const float*, const float*,
                            int32_t, int32_t, int32_t, float, int32_t, float, float*, float*, float*, float*) { return -1; }
int32_t loom_dsv41_hc_pre_bf16(void*, const void*, const float*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_hc_pre_rmsnorm_bf16(void*, const void*, const float*, const void*, int32_t, int32_t, int32_t, float, void*, void*, void*, void*) { return -1; }
int32_t loom_dsv41_hc_post_bf16(void*, const void*, const void*, const float*, const float*,
                                int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_hc_mean_bf16(void*, const void*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_rope_tail_complex_bf16(void*, void*, const int32_t*, int32_t, int32_t, int32_t, int32_t,
                                          const float*, const float*, int32_t) { return -1; }
int32_t loom_dsv41_gate_sqrtsoftplus_topk(void*, const float*, const float*, int32_t, int32_t, int32_t,
                                          float, float, int32_t*, float*) { return -1; }
int32_t loom_dsv41_engram_dequant_mxfp8_bf16(void*, const void*, const void*, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_engram_gate_add_bf16(void*, void*, const void*, const float*, int32_t, int32_t, int32_t, float) { return -1; }
int32_t loom_dsv41_compressor_ratio2_pool(void*, const float*, const float*, float*, float*,
                                          int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_indexer_score_topk(void*, const void*, const void*, const void*,
                                      int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                      int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*) { return -1; }
int32_t loom_dsv41_sparse_attn_bf16(void*, const void*, const void*, int32_t, const void*, const void*,
                                    const float*, const int32_t*, int32_t, const int32_t*, int32_t,
                                    int32_t, int32_t, int32_t, float, void*) { return -1; }
int32_t loom_dsv41_dspark_markov_step(void*, float*, const void*, const void*, const int32_t*,
                                      int32_t, int32_t, void*, int32_t*) { return -1; }
int32_t loom_dsv41_build_win_idxs_devpos(void*, const int32_t*, int32_t, int32_t, int32_t, int32_t*) { return -1; }
int32_t loom_dsv41_compressor_ratio2_pool_devpos(void*, const float*, const float*, float*, float*,
                                                 const int32_t*, int32_t, int32_t, int32_t, void*, int32_t*) { return -1; }
int32_t loom_dsv41_dspark_confidence_probs(void*, const void*, const void*, const float*,
                                           int32_t, int32_t, int32_t, float*) { return -1; }
int32_t loom_dsv41_quant_pack_mxfp8_kv(void*, const void*, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_quant_pack_nvfp4_kv(void*, const void*, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_quant_pack_nvfp4_kv_devpos(void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_quant_pack_mxfp4_kv(void*, const void*, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_quant_pack_mxfp4_kv_devpos(void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_write_ring_kv_bytes_devpos(void*, const void*, const int32_t*, int32_t, int32_t, int32_t, void*) { return -1; }
int32_t loom_dsv41_commit_verify_kv_batch(void*, const void* const*, void* const*, int32_t, int32_t, int32_t,
                                          int32_t, int32_t, const void* const*, void* const*, int32_t, int32_t) { return -1; }
int32_t loom_dsv41_indexer_score_topk_mxfp4(void*, const void*, const void*, const void*,
                                            int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                            int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*) { return -1; }
int32_t loom_dsv41_indexer_score_topk_mxfp4_devpos(void*, const void*, const void*, const void*, const int32_t*,
                                                   int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                                   int32_t, int32_t, int32_t, int32_t, float*, uint8_t*, int32_t*) { return -1; }
int32_t loom_dsv41_sparse_attn_packed(void*, const void*, const void*, int32_t, const void*, const void*,
                                      const float*, const int32_t*, int32_t, const int32_t*, int32_t,
                                      int32_t, int32_t, int32_t, float, void*) { return -1; }
int32_t loom_dev_gqa_attn_dflash_ring_tc_splitk_bf16(void* s, const void* q, const void* k, const void* v,
                                                     const int32_t* qpos, int32_t T, int32_t kv_len,
                                                     int32_t kv_ring_cap, int32_t swa_window,
                                                     int32_t Hq, int32_t Hkv, int32_t D, float scale,
                                                     int32_t, float*, void* out) {
  return loom_dev_gqa_attn_dflash_ring_bf16(s, q, k, v, qpos, T, kv_len, kv_ring_cap, swa_window,
                                            Hq, Hkv, D, scale, out);
}
int32_t loom_dev_gqa_attn_paged_splitk_shuttle(void* s, const void* q, const LoomKvShuttleView* sh,
                                               const int32_t* rpt, const int32_t* rslots,
                                               const int32_t* t2s, const int32_t* qpos,
                                               const int32_t* topk, int32_t topk_w, int32_t budget,
                                               int32_t max_pps, int32_t T, int32_t Hq, int32_t Hkv,
                                               int32_t D, float scale, int32_t fp8_kv, int32_t,
                                               float*, void* out) {
  return fp8_kv
             ? loom_dev_gqa_attn_paged_fp8_shuttle(s, q, sh, rpt, rslots, t2s, qpos, topk, topk_w, budget,
                                                   max_pps, T, Hq, Hkv, D, scale, out)
             : loom_dev_gqa_attn_paged_bf16_shuttle(s, q, sh, rpt, rslots, t2s, qpos, topk, topk_w, budget,
                                                    max_pps, T, Hq, Hkv, D, scale, out);
}
int32_t loom_dev_gqa_attn_paged_mixed_splitk_shuttle(void* s, const void* q, const LoomKvShuttleView* sh,
                                                     const int32_t* rpt, const int32_t* rslots,
                                                     const int32_t* t2s, const int32_t* qpos,
                                                     const int32_t* topk, int32_t topk_w, int32_t budget,
                                                     int32_t max_pps, int32_t T, int32_t Hq, int32_t Hkv,
                                                     int32_t D, float scale, int32_t fp8_kv, int32_t split_k,
                                                     float* ws, void* out) {
  return loom_dev_gqa_attn_paged_splitk_shuttle(s, q, sh, rpt, rslots, t2s, qpos, topk, topk_w, budget,
                                                max_pps, T, Hq, Hkv, D, scale, fp8_kv, split_k, ws, out);
}

}  // extern "C"
