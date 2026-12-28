#include "cuda_internal_ops.h"

/*
 * CUDA SM120 Backend Extension Table Wiring.
 *
 * Pure C++20 translation unit (ZERO CUDA headers) that adapts high-arity
 * internal .cu entrypoints into flat POD descriptor calls and exposes the
 * three optional extension tables:
 *   - loom_dev_get_ext_hy4()
 *   - loom_dev_get_ext_dsv41()
 *   - loom_dev_get_ext_qwen4()
 */

namespace {

/* --------------------------------------------------------------------------
 * Hy4 POD descriptor adapters
 * -------------------------------------------------------------------------- */
int32_t wrap_mla_absorbed_attn_bf16(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_attn_bf16(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->k_pe_cache, d->q_positions_dev, d->sinks_f32, d->num_q_tokens,
      d->kv_len, d->num_heads, d->kv_lora_rank, d->qk_rope_dim, d->sliding_window,
      d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_attn_bf16_devlen(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_attn_bf16_devlen(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->k_pe_cache, d->q_positions_dev, d->sinks_f32, d->num_q_tokens,
      d->kv_len_dev, d->num_heads, d->kv_lora_rank, d->qk_rope_dim, d->sliding_window,
      d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_attn_mxfp8_devlen(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_attn_mxfp8_devlen(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->q_positions_dev, d->sinks_f32, d->num_q_tokens, d->kv_len_dev,
      d->kv_len, d->capacity, d->num_heads, d->kv_lora_rank, d->qk_rope_dim,
      d->sliding_window, d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_attn_mxfp8_tree(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_attn_mxfp8_tree(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->q_positions_dev, d->sinks_f32, d->num_q_tokens, d->kv_len_dev,
      d->kv_len, d->capacity, d->num_heads, d->kv_lora_rank, d->qk_rope_dim,
      d->sliding_window, d->attn_scale, d->tree_mask_dev, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_sparse_attn_bf16(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_sparse_attn_bf16(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->k_pe_cache, d->slots_dev, d->slots_row_stride, d->sinks_f32,
      d->num_q_tokens, d->kv_len, d->capacity, d->num_heads, d->kv_lora_rank,
      d->qk_rope_dim, d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_sparse_attn_mxfp8(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_sparse_attn_mxfp8(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->slots_dev, d->slots_row_stride, d->sinks_f32, d->num_q_tokens,
      d->kv_len, d->capacity, d->num_heads, d->kv_lora_rank, d->qk_rope_dim,
      d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_dfly_attn_bf16(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_dfly_attn_bf16(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->k_pe_cache, d->slots_dev, d->kv_len, d->capacity,
      d->draft_kv_c, d->draft_k_pe, d->sinks_f32, d->num_q_tokens, d->num_heads,
      d->kv_lora_rank, d->qk_rope_dim, d->causal_draft, d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_dfly_attn_bf16_devlen(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_dfly_attn_bf16_devlen(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->k_pe_cache, d->slots_dev, d->kv_len_dev, d->capacity,
      d->draft_kv_c, d->draft_k_pe, d->sinks_f32, d->num_q_tokens, d->num_heads,
      d->kv_lora_rank, d->qk_rope_dim, d->causal_draft, d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_mla_absorbed_dfly_attn_mxfp8_devlen(void* stream, const LoomMlaAttnDesc* d) {
  if (!d) return -1;
  return loom_cuda_mla_absorbed_dfly_attn_mxfp8_devlen(
      stream, d->q_absorbed_bf16, d->q_pe_bf16, d->q_pe_head_stride, d->q_pe_token_stride,
      d->kv_c_cache, d->slots_dev, d->kv_len_dev, d->kv_len, d->capacity,
      d->draft_kv_c, d->sinks_f32, d->num_q_tokens, d->num_heads, d->kv_lora_rank,
      d->qk_rope_dim, d->causal_draft, d->attn_scale, d->out_latent_bf16);
}

int32_t wrap_nvfp4_mlp_small_m(void* stream, const LoomNvfp4MlpSmallMDesc* d) {
  if (!d) return -1;
  return loom_cuda_nvfp4_mlp_small_m(
      stream, d->x_bf16, d->m, d->hidden_dim, d->inter_dim,
      d->gate_w, d->gate_sf, d->gate_input_scale, d->gate_alpha,
      d->up_w, d->up_sf, d->up_input_scale, d->up_alpha,
      d->down_w, d->down_sf, d->down_input_scale, d->down_alpha,
      d->swiglu_limit, d->scratch_x_q_bf16, d->scratch_x_q_up_bf16,
      d->scratch_mid_bf16, d->out_bf16);
}

int32_t wrap_nvfp4_decode_moe_f64(void* stream, const LoomNvfp4DecodeMoeDesc* d) {
  if (!d) return -1;
  return loom_cuda_nvfp4_decode_moe_f64(
      stream, d->x_lat_bf16, d->h_experts, d->num_experts, d->h_row_to_tok,
      d->h_row_weights, d->total_rows, d->hidden_dim, d->inter_dim, d->swiglu_limit,
      d->scratch_x_q_bf16, d->scratch_x_q_up_bf16, d->scratch_mid_bf16,
      d->scratch_down_bf16, d->out_acc_f64);
}

int32_t wrap_nvfp4_decode_moe_set_f64(void* stream, const LoomNvfp4DecodeMoeDesc* d) {
  if (!d) return -1;
  return loom_cuda_nvfp4_decode_moe_set_f64(
      stream, d->x_lat_bf16, d->h_experts, d->num_experts, d->h_row_to_tok,
      d->h_row_weights, d->total_rows, d->num_tokens, d->hidden_dim, d->inter_dim,
      d->swiglu_limit, d->scratch_x_q_bf16, d->scratch_x_q_up_bf16,
      d->scratch_mid_bf16, d->scratch_down_bf16, d->out_acc_f64);
}

/* --------------------------------------------------------------------------
 * DSV4.1 POD descriptor adapters
 * -------------------------------------------------------------------------- */
int32_t wrap_dsv41_mxfp4_moe_assigns_bf16(void* stream, const LoomRoutedMoeDesc* d) {
  if (!d) return -1;
  return loom_dsv41_mxfp4_moe_assigns_bf16_ex(
      stream, d->act_ptr, d->act_scale_ptr,
      static_cast<const LoomMxfp4ExpertPtrs*>(d->expert_ptrs), d->num_experts,
      d->assign_toks, d->assign_slots, d->assign_eids, d->assign_weights,
      d->num_assigns, d->hidden_dim, d->inter_dim, d->swiglu_limit, d->flags,
      d->mid_bf16, d->mid_q, d->mid_scale, d->out_slots_bf16);
}

int32_t wrap_dsv41_indexer_score_topk(void* stream, const LoomDsv41IndexerDesc* d) {
  if (!d) return -1;
  return loom_dsv41_indexer_score_topk(
      stream, d->q_bf16, d->k_cache, d->weights_bf16, d->start_pos, d->num_tokens,
      d->compress_ratio, d->compress_total, d->index_n_heads, d->index_head_dim,
      d->index_topk, d->is_candidate_source, d->uses_candidates,
      d->candidate_topk_blocks, d->candidate_block_size, d->scratch_scores_f32,
      d->candidates_mask_u8, d->out_topk_idxs);
}

int32_t wrap_dsv41_indexer_score_topk_mxfp4(void* stream, const LoomDsv41IndexerDesc* d) {
  if (!d) return -1;
  return loom_dsv41_indexer_score_topk_mxfp4(
      stream, d->q_bf16, d->k_cache, d->weights_bf16, d->start_pos, d->num_tokens,
      d->compress_ratio, d->compress_total, d->index_n_heads, d->index_head_dim,
      d->index_topk, d->is_candidate_source, d->uses_candidates,
      d->candidate_topk_blocks, d->candidate_block_size, d->scratch_scores_f32,
      d->candidates_mask_u8, d->out_topk_idxs);
}

int32_t wrap_dsv41_indexer_score_topk_mxfp4_devpos(void* stream, const LoomDsv41IndexerDesc* d) {
  if (!d) return -1;
  return loom_dsv41_indexer_score_topk_mxfp4_devpos(
      stream, d->q_bf16, d->k_cache, d->weights_bf16, d->start_pos_dev, d->num_tokens,
      d->compress_ratio, d->compress_total, d->index_n_heads, d->index_head_dim,
      d->index_topk, d->is_candidate_source, d->uses_candidates,
      d->candidate_topk_blocks, d->candidate_block_size, d->scratch_scores_f32,
      d->candidates_mask_u8, d->out_topk_idxs);
}

int32_t wrap_dsv41_sparse_attn_bf16(void* stream, const LoomDsv41SparseAttnDesc* d) {
  if (!d) return -1;
  return loom_dsv41_sparse_attn_bf16(
      stream, d->q_bf16, d->kv_win, d->win_len, d->kv_new, d->kv_comp, d->attn_sink_f32,
      d->win_idxs_dev, d->win_k, d->comp_idxs_dev, d->comp_k, d->num_tokens,
      d->num_heads, d->head_dim, d->softmax_scale, d->out_bf16);
}

int32_t wrap_dsv41_sparse_attn_packed(void* stream, const LoomDsv41SparseAttnDesc* d) {
  if (!d) return -1;
  return loom_dsv41_sparse_attn_packed(
      stream, d->q_bf16, d->kv_win, d->win_len, d->kv_new, d->kv_comp, d->attn_sink_f32,
      d->win_idxs_dev, d->win_k, d->comp_idxs_dev, d->comp_k, d->num_tokens,
      d->num_heads, d->head_dim, d->softmax_scale, d->out_bf16);
}

/* --------------------------------------------------------------------------
 * Qwen4 POD descriptor adapters
 * -------------------------------------------------------------------------- */
int32_t wrap_gqa_attn_staged_l2(void* stream, const LoomGqaStagedL2Desc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_staged_l2(
      stream, d->q_bf16, d->l2_k, d->l2_k_sf_opt, d->l2_v, d->l2_v_sf_opt,
      d->q_positions_dev, d->topk_indices_dev, d->topk_width, d->num_q_tokens,
      d->kv_len, d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale,
      d->fp8_kv, d->stage_k_l1, d->stage_k_sf_l1_opt, d->stage_v_l1,
      d->stage_v_sf_l1_opt, d->stage_remap_u32, d->stage_remap_cap,
      d->stage_uniq_groups, d->max_stage_groups, d->stage_meta_u32,
      d->stage_topk_i32, d->epoch_tag, d->out_bf16);
}

int32_t wrap_gqa_attn_paged_fp8(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_fp8(
      stream, d->q_bf16, d->k_pool, d->k_sf_pool, d->v_pool, d->v_sf_pool,
      d->req_page_table, d->req_slots, d->token_to_seq, d->q_positions_dev,
      d->topk_indices_opt, d->topk_width, d->sparse_budget, d->max_pages_per_seq,
      d->page_size, d->num_q_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_paged_bf16(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_bf16(
      stream, d->q_bf16, d->k_pool, d->v_pool, d->req_page_table, d->req_slots,
      d->token_to_seq, d->q_positions_dev, d->topk_indices_opt, d->topk_width,
      d->sparse_budget, d->max_pages_per_seq, d->page_size, d->num_q_tokens,
      d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_paged_fp8_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_fp8_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_paged_bf16_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_bf16_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_paged_splitk_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_splitk_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->fp8_kv, d->split_k, d->split_workspace_f32,
      d->out_bf16);
}

int32_t wrap_gqa_attn_paged_mixed_splitk_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_mixed_splitk_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->fp8_kv, d->split_k, d->split_workspace_f32,
      d->out_bf16);
}

int32_t wrap_gather_kv_pages_to_contiguous_shuttle(void* stream, const LoomKvShuttleGatherDesc* d) {
  if (!d) return -1;
  return loom_dev_gather_kv_pages_to_contiguous_shuttle(
      stream, d->shuttle, d->idx_k_grp_pool_bf16, d->idx_k_raw_pool_bf16,
      d->req_page_table_dev, d->req_slot, d->max_pages_per_seq, d->num_tokens,
      d->num_kv_heads, d->head_dim, d->idx_head_dim, d->idx_compress_ratio,
      d->fp8_kv, d->dst_k, d->dst_k_sf, d->dst_v, d->dst_v_sf, d->dst_idx_k_raw,
      d->dst_idx_k_grp);
}

int32_t wrap_gqa_attn_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->topk_indices_opt,
      d->topk_width, d->num_q_tokens, d->kv_len, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_fp8(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_fp8(
      stream, d->q_bf16, d->k_cache, d->k_sf_cache, d->v_cache, d->v_sf_cache,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->num_q_tokens,
      d->kv_len, d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale,
      d->out_bf16);
}

int32_t wrap_gqa_attn_dflash_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->swa_window, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_dflash_ring_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_ring_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->kv_ring_cap, d->swa_window, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_dflash_ring_ex_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_ring_ex_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->kv_ring_cap, d->swa_window, d->is_causal, d->num_q_heads,
      d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t wrap_gqa_attn_dflash_ring_tc_splitk_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_ring_tc_splitk_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->kv_ring_cap, d->swa_window, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->split_k, d->split_workspace_f32, d->out_bf16);
}

int32_t wrap_qsa_qkv_prep_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_qkv_prep_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->slot_map_opt, d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->rotary_dim, d->idx_q_dim, d->idx_d, d->rope_theta, d->eps, d->q_out_bf16,
      d->gate_out_bf16, d->k_out_bf16, d->v_out_bf16, d->idx_qk_out_opt,
      d->idx_k_raw_dst_opt);
}

int32_t wrap_dflash_qkvg_prep_ring_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_dflash_qkvg_prep_ring_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
      d->ring_cap, d->rope_theta, d->eps, d->q_out_bf16, d->gate_out_bf16,
      d->k_out_bf16, d->v_out_bf16);
}

int32_t wrap_dflash_qkv_prep_ring_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_dflash_qkv_prep_ring_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
      d->ring_cap, d->norm_plus_one, d->rope_theta, d->eps, d->q_out_bf16,
      d->k_out_bf16, d->v_out_bf16);
}

int32_t wrap_qsa_compress_groups_paged_bf16(void* stream, const LoomQsaCompressPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_compress_groups_paged_bf16(
      stream, d->idx_k_raw_pool, d->k_norm_w_bf16, d->req_page_table, d->req_slots,
      d->token_to_seq, d->positions_dev, d->g0, d->num_groups_or_tokens,
      d->max_pages_per_seq, d->page_size, d->compress_ratio, d->head_dim,
      d->rotary_dim, d->rope_theta, d->rope_pos_offset, d->eps, d->idx_k_grp_pool);
}

int32_t wrap_qsa_indexer_score_topk_paged(void* stream, const LoomQsaIndexerPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_indexer_score_topk_paged(
      stream, d->q_idx_bf16, d->k_grp_pool_bf16, d->req_page_table, d->req_slots,
      d->token_to_seq, d->q_positions_dev, d->max_pages_per_seq, d->page_size,
      d->num_q_tokens, d->max_groups_cap, d->index_n_heads, d->index_head_dim,
      d->compress_ratio, d->token_budget, d->keys_scratch_dev, d->out_topk_indices);
}

int32_t wrap_split_gdn_conv1d_k4_pooled_bf16(void* stream, const LoomSplitGdnConvDesc* d) {
  if (!d) return -1;
  return loom_dev_split_gdn_conv1d_k4_pooled_bf16(
      stream, d->fused_bf16, d->conv_weight_bf16, d->conv_state_bf16,
      d->state_in_slots, d->state_out_slots, d->cu_tokens, d->num_tokens,
      d->conv_dim, d->val_dim, d->num_v_heads, d->apply_silu, d->qkv_save_opt,
      d->qkv_conv_out_bf16, d->z_out_bf16, d->b_out_bf16, d->a_out_bf16);
}

int32_t wrap_split_gdn_conv1d_k4_bf16(void* stream, const LoomSplitGdnConvDesc* d) {
  if (!d) return -1;
  return loom_dev_split_gdn_conv1d_k4_bf16(
      stream, d->fused_bf16, d->conv_weight_bf16, d->conv_state_bf16,
      d->num_tokens, d->conv_dim, d->val_dim, d->num_v_heads, d->apply_silu,
      d->qkv_save_opt, d->qkv_conv_out_bf16, d->z_out_bf16, d->b_out_bf16,
      d->a_out_bf16);
}

int32_t wrap_gated_delta_rule_batched_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_batched_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_f32, d->state_in_slots, d->state_out_slots, d->cu_tokens,
      d->num_tokens_or_seqs, d->num_k_heads, d->num_v_heads, d->head_k_dim,
      d->head_v_dim, d->eps, d->out_bf16);
}

int32_t wrap_gated_delta_rule_out_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_out_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_in_f32, d->state_f32, d->num_tokens_or_seqs, d->num_k_heads,
      d->num_v_heads, d->head_k_dim, d->head_v_dim, d->eps, d->out_bf16);
}

int32_t wrap_gated_delta_rule_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_f32, d->num_tokens_or_seqs, d->num_k_heads, d->num_v_heads,
      d->head_k_dim, d->head_v_dim, d->eps, d->out_bf16);
}

int32_t wrap_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16(void* stream, const LoomHcUpMixSplitkDesc* d) {
  if (!d) return -1;
  return loom_cuda_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16(
      stream, d->h_norm_bf16, d->splitk16_partial_f32, d->down_row_scales_f32,
      d->down_stride, d->up_fp8, d->up_sf_f16, d->num_tokens, d->hc_count,
      d->hidden_dim, d->lowrank_dim, d->tmp_ds_scratch, d->out_bf16,
      d->out_inj_bf16_opt, d->out_mxfp8_fp8_u8, d->out_mxfp8_sc_u8);
}

int32_t wrap_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const LoomMoePartialHcInjectDesc* d) {
  if (!d) return -1;
  return loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
      stream, d->partial_out_f32, d->topk_ids_dev, d->top_k, d->shared_out_bf16,
      d->shared_scalar_bf16, d->raw_inj_bf16, d->inj_stride, d->norm_weight_bf16,
      d->num_tokens, d->hc_count, d->hidden_dim, d->eps, d->inout_h_bf16,
      d->out_hn_bf16, d->out_fp8_u8, d->out_ue8m0_u8);
}

const LoomExtHy4Ops kCudaHy4Ops = {
    .struct_size = sizeof(LoomExtHy4Ops),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .quantize_bf16_to_nvfp4 = loom_cuda_quantize_bf16_to_nvfp4,
    .nvfp4_gemm = loom_cuda_nvfp4_gemm,
    .nvfp4_grouped_gemm = loom_cuda_nvfp4_grouped_gemm,
    .nvfp4_grouped_gemm_ptrs = loom_cuda_nvfp4_grouped_gemm_ptrs,
    .hisparse_resolve = loom_cuda_hisparse_resolve,
    .engram_lookup_norm = loom_cuda_engram_lookup_norm,
    .engram_gated_update = loom_cuda_engram_gated_update,
    .gemm_bf16_f32w_f32out = loom_cuda_gemm_bf16_f32w_f32out,
    .gemm_strided_batched_bf16 = loom_cuda_gemm_strided_batched_bf16,
    .rmsnorm_strided_bf16 = loom_cuda_rmsnorm_strided_bf16,
    .ihc_pre = loom_cuda_ihc_pre,
    .ihc_post = loom_cuda_ihc_post,
    .ihc_head = loom_cuda_ihc_head,
    .rope_interleaved_bf16 = loom_cuda_rope_interleaved_bf16,
    .moe_router_sigmoid_topk = loom_cuda_moe_router_sigmoid_topk,
    .gather_rows_bf16 = loom_cuda_gather_rows_bf16,
    .quantize_bf16_to_nvfp4_grouped = loom_cuda_quantize_bf16_to_nvfp4_grouped,
    .scatter_weighted_add_bf16_to_f32 = loom_cuda_scatter_weighted_add_bf16_to_f32,
    .add_f32_to_bf16 = loom_cuda_add_f32_to_bf16,
    .scatter_weighted_add_bf16_to_f64 = loom_cuda_scatter_weighted_add_bf16_to_f64,
    .add_f64_to_bf16 = loom_cuda_add_f64_to_bf16,
    .hisparse_scatter_kv = loom_cuda_hisparse_scatter_kv,
    .indexer_pool_groups_bf16 = loom_cuda_indexer_pool_groups_bf16,
    .indexer_score_topk = loom_cuda_indexer_score_topk,
    .gated_residual_add_bf16 = loom_cuda_gated_residual_add_bf16,
    .ihc_pre_rmsnorm = loom_cuda_ihc_pre_rmsnorm,
    .kv_norm_rope_write_devpos = loom_cuda_kv_norm_rope_write_devpos,
    .quantize_bf16_to_fp8_rowwise = loom_cuda_quantize_bf16_to_fp8_rowwise,
    .dequant_fp8_rowwise_to_bf16 = loom_cuda_dequant_fp8_rowwise_to_bf16,
    .gemm_fp8_w8a16_bf16 = loom_cuda_gemm_fp8_w8a16_bf16,
    .gemm_fp8_w8a16_f32out = loom_cuda_gemm_fp8_w8a16_f32out,
    .gemm_strided_batched_fp8_w8a16_bf16 = loom_cuda_gemm_strided_batched_fp8_w8a16_bf16,
    .gemm_fp8_w8a16_dual_bf16 = loom_cuda_gemm_fp8_w8a16_dual_bf16,
    .kv_norm_rope_write_mxfp8_devpos = loom_cuda_kv_norm_rope_write_mxfp8_devpos,
    .hisparse_scatter_kv_mxfp8 = loom_cuda_hisparse_scatter_kv_mxfp8,
    .indexer_pool_groups_mxfp4 = loom_cuda_indexer_pool_groups_mxfp4,
    .indexer_score_topk_mxfp4 = loom_cuda_indexer_score_topk_mxfp4,
    .topk_prob_f32 = loom_cuda_topk_prob_f32,
    .hisparse_map_slots_gpu = loom_cuda_hisparse_map_slots_gpu,
    .hisparse_update_slot_map_gpu = loom_cuda_hisparse_update_slot_map_gpu,
    .quantize_bf16_to_nvfp4_weights_swizzled = loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled,
    .nvfp4_gemv_f32out = loom_cuda_nvfp4_gemv_f32out,
    .quantize_bf16_to_mxfp8 = loom_cuda_quantize_bf16_to_mxfp8,
    .sigmoid_gate_mul_mxfp8 = loom_cuda_sigmoid_gate_mul_mxfp8,
    .gemm_mxfp8_decode_bf16 = loom_cuda_gemm_mxfp8_decode_bf16,
    .gemm_mxfp8_decode_dual_bf16 = loom_cuda_gemm_mxfp8_decode_dual_bf16,
    .mla_absorbed_attn_bf16 = wrap_mla_absorbed_attn_bf16,
    .mla_absorbed_attn_bf16_devlen = wrap_mla_absorbed_attn_bf16_devlen,
    .mla_absorbed_attn_mxfp8_devlen = wrap_mla_absorbed_attn_mxfp8_devlen,
    .mla_absorbed_attn_mxfp8_tree = wrap_mla_absorbed_attn_mxfp8_tree,
    .mla_absorbed_sparse_attn_bf16 = wrap_mla_absorbed_sparse_attn_bf16,
    .mla_absorbed_sparse_attn_mxfp8 = wrap_mla_absorbed_sparse_attn_mxfp8,
    .mla_absorbed_dfly_attn_bf16 = wrap_mla_absorbed_dfly_attn_bf16,
    .mla_absorbed_dfly_attn_bf16_devlen = wrap_mla_absorbed_dfly_attn_bf16_devlen,
    .mla_absorbed_dfly_attn_mxfp8_devlen = wrap_mla_absorbed_dfly_attn_mxfp8_devlen,
    .nvfp4_mlp_small_m = wrap_nvfp4_mlp_small_m,
    .nvfp4_decode_moe_f64 = wrap_nvfp4_decode_moe_f64,
    .nvfp4_decode_moe_set_f64 = wrap_nvfp4_decode_moe_set_f64,
    .engram_lookup_norm_bf16 = loom_cuda_engram_lookup_norm_bf16,
    .dequant_fp8_block128_to_bf16 = loom_cuda_dequant_fp8_block128_to_bf16,
    .gemm_fp8_block128_bf16 = loom_cuda_gemm_fp8_block128_bf16,
    .gemm_fp8_block128_f32out = loom_cuda_gemm_fp8_block128_f32out,
    .dequant_int4_g128_to_bf16 = loom_cuda_dequant_int4_g128_to_bf16,
    .int4_g128_gemm_bf16 = loom_cuda_int4_g128_gemm_bf16,
    .int4_g128_gemm_f32out = loom_cuda_int4_g128_gemm_f32out,
    .int4_g128_decode_moe_f64 = loom_cuda_int4_g128_decode_moe_f64,
    .int4_g128_decode_moe_set_f64 = loom_cuda_int4_g128_decode_moe_set_f64,
    .dfly_confidence_sigmoid_bf16 = loom_cuda_dfly_confidence_sigmoid_bf16,
    .int4_g128_decode_layer_f64 = loom_cuda_int4_g128_decode_layer_f64,
    .vit_add_pos_embed_bilinear_bf16 = loom_cuda_vit_add_pos_embed_bilinear_bf16,
    .vit_layernorm_bf16 = loom_cuda_vit_layernorm_bf16,
    .vit_gelu_exact_bf16 = loom_cuda_vit_gelu_exact_bf16,
    .vit_bidirectional_attn_bf16 = loom_cuda_vit_bidirectional_attn_bf16,
    .vit_patch_merge_2x2_bf16 = loom_cuda_vit_patch_merge_2x2_bf16,
    .vit_append_image_newline_bf16 = loom_cuda_vit_append_image_newline_bf16,
    .rope_mrope_interleaved_bf16 = loom_cuda_rope_mrope_interleaved_bf16,
    .kv_norm_mrope_write_devpos = loom_cuda_kv_norm_mrope_write_devpos,
    .kv_norm_mrope_write_mxfp8_devpos = loom_cuda_kv_norm_mrope_write_mxfp8_devpos,
    .indexer_pool_groups_mrope_bf16 = loom_cuda_indexer_pool_groups_mrope_bf16,
    .indexer_pool_groups_mrope_mxfp4 = loom_cuda_indexer_pool_groups_mrope_mxfp4,
};

const LoomExtDsv41Ops kCudaDsv41Ops = {
    .struct_size = sizeof(LoomExtDsv41Ops),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .act_quant_mxfp8 = loom_dsv41_act_quant_mxfp8,
    .act_quant_inplace_bf16 = loom_dsv41_act_quant_inplace_bf16,
    .fp8_b32_gemm_bf16 = loom_dsv41_fp8_b32_gemm_bf16,
    .wo_a_grouped_mxfp8_bf16 = loom_dsv41_wo_a_grouped_mxfp8_bf16,
    .reduce_moe_slots_bf16 = loom_dsv41_reduce_moe_slots_bf16,
    .reduce_moe_hc_post_bf16 = loom_dsv41_reduce_moe_hc_post_bf16,
    .clamped_swiglu_bf16 = loom_dsv41_clamped_swiglu_bf16,
    .hc_mixes = loom_dsv41_hc_mixes,
    .hc_pre_bf16 = loom_dsv41_hc_pre_bf16,
    .hc_pre_rmsnorm_bf16 = loom_dsv41_hc_pre_rmsnorm_bf16,
    .hc_post_bf16 = loom_dsv41_hc_post_bf16,
    .hc_mean_bf16 = loom_dsv41_hc_mean_bf16,
    .rope_tail_complex_bf16 = loom_dsv41_rope_tail_complex_bf16,
    .gate_sqrtsoftplus_topk = loom_dsv41_gate_sqrtsoftplus_topk,
    .engram_dequant_mxfp8_bf16 = loom_dsv41_engram_dequant_mxfp8_bf16,
    .engram_gate_add_bf16 = loom_dsv41_engram_gate_add_bf16,
    .compressor_ratio2_pool = loom_dsv41_compressor_ratio2_pool,
    .dspark_markov_step = loom_dsv41_dspark_markov_step,
    .build_win_idxs_devpos = loom_dsv41_build_win_idxs_devpos,
    .compressor_ratio2_pool_devpos = loom_dsv41_compressor_ratio2_pool_devpos,
    .dspark_confidence_probs = loom_dsv41_dspark_confidence_probs,
    .quant_pack_mxfp8_kv = loom_dsv41_quant_pack_mxfp8_kv,
    .quant_pack_nvfp4_kv = loom_dsv41_quant_pack_nvfp4_kv,
    .quant_pack_nvfp4_kv_devpos = loom_dsv41_quant_pack_nvfp4_kv_devpos,
    .quant_pack_mxfp4_kv = loom_dsv41_quant_pack_mxfp4_kv,
    .quant_pack_mxfp4_kv_devpos = loom_dsv41_quant_pack_mxfp4_kv_devpos,
    .write_ring_kv_bytes_devpos = loom_dsv41_write_ring_kv_bytes_devpos,
    .commit_verify_kv_batch = loom_dsv41_commit_verify_kv_batch,
    .gemm_bf16_f32w_f32out = loom_cuda_gemm_bf16_f32w_f32out,
    .gemm_strided_batched_bf16 = loom_cuda_gemm_strided_batched_bf16,
    .mxfp4_moe_assigns_bf16 = wrap_dsv41_mxfp4_moe_assigns_bf16,
    .indexer_score_topk = wrap_dsv41_indexer_score_topk,
    .indexer_score_topk_mxfp4 = wrap_dsv41_indexer_score_topk_mxfp4,
    .indexer_score_topk_mxfp4_devpos = wrap_dsv41_indexer_score_topk_mxfp4_devpos,
    .sparse_attn_bf16 = wrap_dsv41_sparse_attn_bf16,
    .sparse_attn_packed = wrap_dsv41_sparse_attn_packed,
};

const LoomExtQwen4Ops kCudaQwen4Ops = {
    .struct_size = sizeof(LoomExtQwen4Ops),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .rmsnorm_plus1_bf16 = loom_dev_rmsnorm_plus1_bf16,
    .rmsnorm_gated_bf16 = loom_dev_rmsnorm_gated_bf16,
    .hc_up_mix_bf16 = loom_dev_hc_up_mix_bf16,
    .hc_inject_bf16 = loom_dev_hc_inject_bf16,
    .causal_conv1d_bf16 = loom_dev_causal_conv1d_bf16,
    .split_q_gate_bf16 = loom_dev_split_q_gate_bf16,
    .rope_neox_partial_bf16 = loom_dev_rope_neox_partial_bf16,
    .qsa_indexer_score_topk = loom_dev_qsa_indexer_score_topk,
    .qsa_indexer_score_topk_global = loom_dev_qsa_indexer_score_topk_global,
    .qsa_indexer_gemm_topk_global = loom_dev_qsa_indexer_gemm_topk_global,
    .qsa_indexer_relu_sum_global = loom_dev_qsa_indexer_relu_sum_global,
    .qsa_indexer_radix_select_global = loom_dev_qsa_indexer_radix_select_global,
    .moe_router_softmax_topk = loom_dev_moe_router_softmax_topk,
    .ple_dequant_fp8_bf16 = loom_dev_ple_dequant_fp8_bf16,
    .ple_gate_bf16 = loom_dev_ple_gate_bf16,
    .shared_gate_add_bf16 = loom_dev_shared_gate_add_bf16,
    .hc_inject_shared_strided_bf16 = loom_dev_hc_inject_shared_strided_bf16,
    .nvfp4_moe_topk_bf16 = loom_dev_nvfp4_moe_topk_bf16,
    .bf16_moe_topk_bf16 = loom_dev_bf16_moe_topk_bf16,
    .nvfp4_linear_bf16 = loom_dev_nvfp4_linear_bf16,
    .nvfp4_linear_f32out = loom_dev_nvfp4_linear_f32out,
    .fp8_g32_linear_bf16 = loom_dev_fp8_g32_linear_bf16,
    .fp8_g32_linear_f32out = loom_dev_fp8_g32_linear_f32out,
    .hc_up_mix_fp8_bf16 = loom_dev_hc_up_mix_fp8_bf16,
    .nvfp4_moe_topk_split_bf16 = loom_dev_nvfp4_moe_topk_split_bf16,
    .fp8_moe_topk_bf16 = loom_dev_fp8_moe_topk_bf16,
    .fp8_moe_topk_split_bf16 = loom_dev_fp8_moe_topk_split_bf16,
    .dflash_grouped_conv_bf16 = loom_dev_dflash_grouped_conv_bf16,
    .dflash_grouped_conv_add_bf16 = loom_dev_dflash_grouped_conv_add_bf16,
    .clamp_bf16 = loom_dev_clamp_bf16,
    .scatter_rows_ring_bf16 = loom_dev_scatter_rows_ring_bf16,
    .split_gdn_in_bf16 = loom_dev_split_gdn_in_bf16,
    .split_qsa_in_bf16 = loom_dev_split_qsa_in_bf16,
    .shared_swiglu_split_bf16 = loom_dev_shared_swiglu_split_bf16,
    .hc_inject_strided_bf16 = loom_dev_hc_inject_strided_bf16,
    .quantize_scatter_kv_fp8 = loom_dev_quantize_scatter_kv_fp8,
    .qsa_compress_groups_bf16 = loom_dev_qsa_compress_groups_bf16,
    .qsa_compress_tail_groups_bf16 = loom_dev_qsa_compress_tail_groups_bf16,
    .qsa_compress_groups_ring_bf16 = loom_dev_qsa_compress_groups_ring_bf16,
    .qsa_compress_tail_groups_ring_bf16 = loom_dev_qsa_compress_tail_groups_ring_bf16,
    .causal_conv1d_batched_bf16 = loom_dev_causal_conv1d_batched_bf16,
    .quantize_scatter_kv_fp8_shuttle = loom_dev_quantize_scatter_kv_fp8_shuttle,
    .scatter_kv_bf16_shuttle = loom_dev_scatter_kv_bf16_shuttle,
    .hc_inject_rmsnorm_plus1_mxfp8_bf16 = loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16,
    .hc_inject_shared_rmsnorm_plus1_mxfp8_bf16 = loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16,
    .swiglu_split_bf16 = loom_dev_swiglu_split_bf16,
    .nvfp4_moe_router_topk_bf16 = loom_cuda_nvfp4_moe_router_topk_bf16,
    .spec_greedy_accept = loom_dev_spec_greedy_accept,
    .gqa_attn_staged_l2 = wrap_gqa_attn_staged_l2,
    .gqa_attn_paged_fp8 = wrap_gqa_attn_paged_fp8,
    .gqa_attn_paged_bf16 = wrap_gqa_attn_paged_bf16,
    .gqa_attn_paged_fp8_shuttle = wrap_gqa_attn_paged_fp8_shuttle,
    .gqa_attn_paged_bf16_shuttle = wrap_gqa_attn_paged_bf16_shuttle,
    .gqa_attn_paged_splitk_shuttle = wrap_gqa_attn_paged_splitk_shuttle,
    .gqa_attn_paged_mixed_splitk_shuttle = wrap_gqa_attn_paged_mixed_splitk_shuttle,
    .gather_kv_pages_to_contiguous_shuttle = wrap_gather_kv_pages_to_contiguous_shuttle,
    .gqa_attn_bf16 = wrap_gqa_attn_bf16,
    .gqa_attn_fp8 = wrap_gqa_attn_fp8,
    .gqa_attn_dflash_bf16 = wrap_gqa_attn_dflash_bf16,
    .gqa_attn_dflash_ring_bf16 = wrap_gqa_attn_dflash_ring_bf16,
    .gqa_attn_dflash_ring_ex_bf16 = wrap_gqa_attn_dflash_ring_ex_bf16,
    .gqa_attn_dflash_ring_tc_splitk_bf16 = wrap_gqa_attn_dflash_ring_tc_splitk_bf16,
    .qsa_qkv_prep_bf16 = wrap_qsa_qkv_prep_bf16,
    .dflash_qkvg_prep_ring_bf16 = wrap_dflash_qkvg_prep_ring_bf16,
    .dflash_qkv_prep_ring_bf16 = wrap_dflash_qkv_prep_ring_bf16,
    .qsa_compress_groups_paged_bf16 = wrap_qsa_compress_groups_paged_bf16,
    .qsa_indexer_score_topk_paged = wrap_qsa_indexer_score_topk_paged,
    .split_gdn_conv1d_k4_pooled_bf16 = wrap_split_gdn_conv1d_k4_pooled_bf16,
    .gated_delta_rule_batched_bf16 = wrap_gated_delta_rule_batched_bf16,
    .gated_delta_rule_out_bf16 = wrap_gated_delta_rule_out_bf16,
    .gated_delta_rule_bf16 = wrap_gated_delta_rule_bf16,
    .moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16 = wrap_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16,
    .gemm_bf16_grid_splitk16_partial = loom_cuda_gemm_bf16_grid_splitk16_partial,
    .gemm_fp8_w8a16_bf16 = loom_cuda_gemm_fp8_w8a16_bf16,
    .gemm_fp8_w8a16_f32out = loom_cuda_gemm_fp8_w8a16_f32out,
    .gemm_mxfp8_decode_bf16 = loom_cuda_gemm_mxfp8_decode_bf16,
    .gemm_mxfp8_decode_grid_splitk16_partial = loom_cuda_gemm_mxfp8_decode_grid_splitk16_partial,
    .nvfp4_gemv_f32out = loom_cuda_nvfp4_gemv_f32out,
    .quantize_bf16_to_mxfp8 = loom_cuda_quantize_bf16_to_mxfp8,
    .quantize_bf16_to_nvfp4_weights_swizzled = loom_cuda_quantize_bf16_to_nvfp4_weights_swizzled,
    .multilayer_gdn_rollback_bf16 = loom_cuda_qwen4_multilayer_gdn_rollback_bf16,
    .sigmoid_gate_mul_mxfp8 = loom_cuda_sigmoid_gate_mul_mxfp8,
    .fp8_moe_topk_devptrs_bf16 = loom_dev_fp8_moe_topk_devptrs_bf16,
    .hc_up_mix_bf16_splitk16 = loom_dev_hc_up_mix_bf16_splitk16,
    .hc_up_mix_fp8_splitk16_bf16 = loom_dev_hc_up_mix_fp8_splitk16_bf16,
    .hc_up_mix_fp8_splitk16_prequant_bf16 = loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16,
    .nvfp4_moe_topk_devptrs_bf16 = loom_dev_nvfp4_moe_topk_devptrs_bf16,
    .rmsnorm_gated_mxfp8_bf16 = loom_dev_rmsnorm_gated_mxfp8_bf16,
    .rmsnorm_plus1_mxfp8_bf16 = loom_dev_rmsnorm_plus1_mxfp8_bf16,
    .shared_swiglu_mxfp8 = loom_dev_shared_swiglu_mxfp8,
    .swiglu_split_mxfp8 = loom_dev_swiglu_split_mxfp8,
    .split_gdn_conv1d_k4_bf16 = wrap_split_gdn_conv1d_k4_bf16,
    .hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16 = wrap_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16,
    .vit_add_pos_embed_qwen4_bf16 = loom_dev_vit_add_pos_embed_qwen4_bf16,
    .vit_layernorm_bf16 = loom_cuda_vit_layernorm_bf16,
    .vit_gelu_bf16 = loom_dev_vit_gelu_bf16,
    .vit_qkv_split_rope2d_bf16 = loom_dev_vit_qkv_split_rope2d_bf16,
    .vit_bidirectional_attn_bf16 = loom_cuda_vit_bidirectional_attn_bf16,
    .rope_neox_partial_mrope_bf16 = loom_dev_rope_neox_partial_mrope_bf16,
    .qsa_qkv_prep_mrope_bf16 = loom_dev_qsa_qkv_prep_mrope_bf16,
    .qsa_compress_groups_mrope_bf16 = loom_dev_qsa_compress_groups_mrope_bf16,
    .qsa_compress_groups_paged_mrope_bf16 = loom_dev_qsa_compress_groups_paged_mrope_bf16,
};

const LoomExtMuseOps kCudaMuseOps = {
    .struct_size = sizeof(LoomExtMuseOps),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .nvfp4_embed_lookup_bf16 = loom_dev_muse_nvfp4_embed_lookup_bf16,
    .muse_qkvg_prep_bf16 = loom_dev_muse_qkvg_prep_bf16,
    .rmsnorm_plus1_add_bf16 = loom_dev_muse_rmsnorm_plus1_add_bf16,
    .logit_scale_softcap_f32 = loom_dev_muse_logit_scale_softcap_f32,
    .rmsnorm_plus1_add_prenorm_bf16 = loom_dev_muse_rmsnorm_plus1_add_prenorm_bf16,
    .gqa_attn_d128_splitk_bf16 = loom_dev_muse_gqa_attn_d128_splitk_bf16,
    .nvfp4_w4a16_linear_sk = loom_dev_muse_nvfp4_w4a16_linear_sk,
    .nvfp4_w4a4_linear_sk_bf16 = loom_dev_muse_nvfp4_w4a4_linear_sk_bf16,
    .swiglu_split_quant_nvfp4_bf16 = loom_dev_muse_swiglu_split_quant_nvfp4_bf16,
    .bf16_gemm_m16_sk_bf16 = loom_dev_muse_bf16_gemm_m16_sk_bf16,
};

}  // namespace

extern "C" {

const LoomExtHy4Ops* loom_dev_get_ext_hy4(void) { return &kCudaHy4Ops; }
const LoomExtDsv41Ops* loom_dev_get_ext_dsv41(void) { return &kCudaDsv41Ops; }
const LoomExtQwen4Ops* loom_dev_get_ext_qwen4(void) { return &kCudaQwen4Ops; }
const LoomExtMuseOps* loom_dev_get_ext_muse(void) { return &kCudaMuseOps; }

}  // extern "C"
