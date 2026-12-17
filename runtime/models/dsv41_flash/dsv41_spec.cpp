#include "models/dsv41_flash/dsv41_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace loom {

LoomStatus Dsv41FlashModel::ensure_verify_staging(Dsv41SequenceState& seq, int32_t max_verify_t) {
  const int32_t alloc_t = std::max(max_verify_t, 8);
  const size_t win_bytes =
      static_cast<size_t>(alloc_t) * loom_dsv41_mxfp8_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim));
  if (seq.verify_staged_win_kv.size() < active_num_layers_) {
    seq.verify_staged_win_kv.resize(active_num_layers_);
  }
  bool synced_graphs = false;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (seq.verify_staged_win_kv[l].bytes < win_bytes) {
      if (!synced_graphs && seq.verify_staged_win_kv[l].ptr != nullptr) {
        if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
        invalidate_seq_graphs(seq);
        synced_graphs = true;
      }
      if (!seq.verify_staged_win_kv[l].alloc(win_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    }
  }
  const size_t n_ks = seq.kv_sources.size();
  const size_t comp_bytes = static_cast<size_t>(alloc_t) * cfg_.head_dim * 4;
  const size_t st_bytes = static_cast<size_t>(cfg_.head_dim) * 4;
  if (seq.verify_staged_comp_kv.size() < n_ks) {
    seq.verify_staged_comp_kv.resize(n_ks);
    seq.verify_staged_comp_gate.resize(n_ks);
    seq.verify_tmp_comp_state_kv.resize(n_ks);
    seq.verify_tmp_comp_state_sc.resize(n_ks);
  }
  for (size_t i = 0; i < n_ks; ++i) {
    if (seq.kv_sources[i].compress_ratio <= 1) continue;
    if (seq.verify_staged_comp_kv[i].bytes < comp_bytes) {
      if (!seq.verify_staged_comp_kv[i].alloc(comp_bytes, &vram_used_bytes_) ||
          !seq.verify_staged_comp_gate[i].alloc(comp_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
    if (seq.verify_tmp_comp_state_kv[i].bytes < st_bytes) {
      if (!seq.verify_tmp_comp_state_kv[i].alloc(st_bytes, &vram_used_bytes_) ||
          !seq.verify_tmp_comp_state_sc[i].alloc(st_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::commit_verify_state(Dsv41SequenceState& seq,
                                                int32_t start_pos,
                                                int32_t accepted_count) {
  if (accepted_count <= 0) return LOOM_OK;
  const int32_t W = static_cast<int32_t>(cfg_.sliding_window);
  const int32_t HD = static_cast<int32_t>(cfg_.head_dim);
  const size_t win_row_b = loom_dsv41_mxfp8_kv_row_bytes(HD);
  const int32_t new_end = start_pos + accepted_count;
  const size_t row_f32_bytes = static_cast<size_t>(HD) * 4;

  const void* win_srcs[64];
  void* win_dsts[64];
  const void* comp_srcs[64];
  void* comp_dsts[64];
  int32_t n_win = 0;
  int32_t n_comp = 0;
  const bool can_batch_win = (active_num_layers_ <= 64u);
  if (can_batch_win) {
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      win_srcs[n_win] = seq.verify_staged_win_kv[l].ptr;
      win_dsts[n_win] = seq.window_kv[l].ptr;
      ++n_win;
    }
  } else {
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      write_ring_window_kv(compute_stream_, seq.verify_staged_win_kv[l].ptr,
                           accepted_count, start_pos, W, win_row_b, seq.window_kv[l].ptr);
    }
  }
  for (size_t i = 0; i < seq.kv_sources.size(); ++i) {
    auto& ks = seq.kv_sources[i];
    const int32_t ratio = static_cast<int32_t>(ks.compress_ratio);
    ks.valid_slots = new_end / ratio;
    if (ratio == 2 && (new_end & 1) != 0) {
      /* Trailing odd token is `accepted_count - 1`: restore its exact FP32 partial state! */
      const size_t off = static_cast<size_t>(accepted_count - 1) * row_f32_bytes;
      const void* src_kv = static_cast<const uint8_t*>(seq.verify_staged_comp_kv[i].ptr) + off;
      const void* src_sc = static_cast<const uint8_t*>(seq.verify_staged_comp_gate[i].ptr) + off;
      if (n_comp + 2 <= 64) {
        comp_srcs[n_comp] = src_kv;
        comp_dsts[n_comp] = ks.comp_state_kv.ptr;
        ++n_comp;
        comp_srcs[n_comp] = src_sc;
        comp_dsts[n_comp] = ks.comp_state_sc.ptr;
        ++n_comp;
      } else {
        loom_cuda_memcpy_d2d(compute_stream_, ks.comp_state_kv.ptr, src_kv, row_f32_bytes);
        loom_cuda_memcpy_d2d(compute_stream_, ks.comp_state_sc.ptr, src_sc, row_f32_bytes);
      }
    }
  }
  if (n_win > 0 || n_comp > 0) {
    if (loom_dsv41_commit_verify_kv_batch(compute_stream_,
                                          n_win > 0 ? win_srcs : nullptr,
                                          n_win > 0 ? win_dsts : nullptr,
                                          n_win, accepted_count, start_pos, W, static_cast<int32_t>(win_row_b),
                                          n_comp > 0 ? comp_srcs : nullptr,
                                          n_comp > 0 ? comp_dsts : nullptr,
                                          n_comp, static_cast<int32_t>(row_f32_bytes)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::capture_dspark_target_hidden(uint32_t l, int32_t T) {
  const int32_t n_targets = static_cast<int32_t>(cfg_.dspark_target_layer_ids.size());
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_mult);
  for (int32_t ti = 0; ti < n_targets; ++ti) {
    if (cfg_.dspark_target_layer_ids[static_cast<size_t>(ti)] == l) {
      return (loom_dsv41_hc_mean_bf16(compute_stream_, d_h_hc_.ptr, T, HC, D, d_sub_in_.ptr) == 0 &&
              loom_cuda_copy_strided_bf16(compute_stream_, d_sub_in_.ptr, D, 0,
                                          d_main_hidden_.ptr, n_targets * D, ti * D, T, D) == 0)
                 ? LOOM_OK
                 : LOOM_ERR_CUDA;
    }
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::sample_token_from_row(const Dsv41SequenceState& seq,
                                                  const float* logits_dev_row,
                                                  const LoomSamplingParams& sampling,
                                                  uint64_t step_seed,
                                                  int32_t* out_tok,
                                                  const int32_t* extra_tokens,
                                                  size_t extra_len,
                                                  LoomTokenLogprob* out_lp) {
  if (!out_tok) return LOOM_ERR_INVALID_ARG;
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  size_t mask_words = 0;
  const uint64_t* mask_ptr = get_sequence_logit_mask(seq.seq_id, &mask_words);
  const bool has_mask = (mask_ptr != nullptr && mask_words > 0);
  const bool need_lp = (out_lp != nullptr) && sampling::want_logprobs(sampling);
  const bool has_penalties = sampling::has_logit_penalties(sampling);
  if (sampling.temperature <= 0.0f && !has_penalties && !has_mask && !need_lp) {
    if (loom_cuda_argmax_f32(compute_stream_, logits_dev_row, 1, V,
                             static_cast<int32_t*>(d_argmax_i32_.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (!h_target_toks_pin_.ensure(sizeof(int32_t))) return LOOM_ERR_OOM_HOST;
    int32_t* tok_p = h_target_toks_pin_.as<int32_t>();
    *tok_p = cfg_.eos_token_id;
    if (loom_cuda_memcpy_d2h(compute_stream_, tok_p, d_argmax_i32_.ptr, sizeof(int32_t)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    *out_tok = *tok_p;
    return LOOM_OK;
  }

  const uint64_t rng_seed = sampling::derive_step_seed(sampling, seq.rng_seed, step_seed);

  /* Unified exact sampling via runtime/sampling/sampler (fast GPU top-k when !has_penalties && !has_mask && !need_lp && 1 <= tk <= 64,
   * full O(V) zero-sort CPU sampler otherwise -> 100% bit-identical to decode_verify_dspark!). */
  const int32_t tk = (sampling.top_k > 0 && sampling.top_k < V) ? sampling.top_k : V;
  if (sampling.temperature > 0.0f && !has_penalties && !has_mask && !need_lp && tk <= 64 &&
      d_sample_topk_ids_.ptr && d_sample_topk_vals_.ptr &&
      h_sample_topk_ids_pin_.ensure(static_cast<size_t>(tk) * sizeof(int32_t)) &&
      h_sample_topk_vals_pin_.ensure(static_cast<size_t>(tk) * sizeof(float)) &&
      loom_dev_topk_f32(compute_stream_, logits_dev_row, 1, V, tk,
                        static_cast<int32_t*>(d_sample_topk_ids_.ptr),
                        static_cast<float*>(d_sample_topk_vals_.ptr)) == 0 &&
      loom_cuda_memcpy_d2h(compute_stream_, h_sample_topk_ids_pin_.data(), d_sample_topk_ids_.ptr,
                           static_cast<size_t>(tk) * sizeof(int32_t)) == 0 &&
      loom_cuda_memcpy_d2h(compute_stream_, h_sample_topk_vals_pin_.data(), d_sample_topk_vals_.ptr,
                           static_cast<size_t>(tk) * sizeof(float)) == 0 &&
      loom_cuda_stream_sync(compute_stream_) == 0) {
    *out_tok = sampling::sample_from_sorted_topk(
        h_sample_topk_ids_pin_.as<int32_t>(), h_sample_topk_vals_pin_.as<float>(), tk, sampling, rng_seed);
    return LOOM_OK;
  }

  h_logits_f32_.resize(static_cast<size_t>(V));
  if (loom_cuda_memcpy_d2h(compute_stream_, h_logits_f32_.data(), logits_dev_row,
                           static_cast<size_t>(V) * sizeof(float)) != 0 ||
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  bool all_masked = false;
  const int32_t tok = sampling::sample_from_logits_row(
      h_logits_f32_.data(), V, sampling, rng_seed,
      seq.token_history.data(), seq.token_history.size(), extra_tokens, extra_len, sampler_ws_,
      mask_ptr, mask_words, need_lp ? out_lp : nullptr, &all_masked);
  if (all_masked || tok < 0) return LOOM_ERR_INVALID_ARG;
  *out_tok = tok;
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::seed_and_save_dspark_hidden(Dsv41SequenceState& seq, int32_t start_pos, int32_t chunk) {
  if (active_mtp_layers_ == 0) return LOOM_OK;
  const size_t mh_row_bytes = std::max<size_t>(cfg_.dspark_target_layer_ids.size(), 1) * cfg_.hidden_size * 2;
  if (seq.dspark_ready && seq.dspark_main_pos == start_pos - 1) {
    LoomStatus st = dspark_seed_batch(seq, seq.dspark_last_main_hidden.ptr, seq.dspark_main_pos, 1);
    if (st != LOOM_OK) return st;
  }
  if (chunk > 1) {
    LoomStatus st = dspark_seed_batch(seq, d_main_hidden_.ptr, start_pos, chunk - 1);
    if (st != LOOM_OK) return st;
  }
  const uint8_t* last_mh = static_cast<const uint8_t*>(d_main_hidden_.ptr) +
                           static_cast<size_t>(chunk - 1) * mh_row_bytes;
  if (loom_cuda_memcpy_d2d(compute_stream_, seq.dspark_last_main_hidden.ptr, last_mh, mh_row_bytes) != 0) {
    return LOOM_ERR_CUDA;
  }
  seq.dspark_main_pos = start_pos + chunk - 1;
  seq.dspark_ready = true;
  return LOOM_OK;
}

}  // namespace loom
