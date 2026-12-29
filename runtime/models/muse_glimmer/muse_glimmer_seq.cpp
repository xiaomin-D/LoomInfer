#include "models/muse_glimmer/muse_glimmer_internal.hpp"

#include <algorithm>
#include <unordered_set>

namespace loom {

LoomStatus MuseGlimmerModel::ensure_seq_kv_capacity(MuseSeqState& seq, int32_t needed_len) {
  if (seq.kv_caches.size() != active_num_layers_) {
    seq.kv_caches.resize(active_num_layers_);
  }
  bool any_grow = false;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    const auto& c = seq.kv_caches[l];
    if (layers_[l].is_local) {
      if (c.cap == 0) any_grow = true;
    } else if (needed_len > c.cap) {
      any_grow = true;
    }
  }
  if (!any_grow) return LOOM_OK;

  const size_t kv_row_bytes = static_cast<size_t>(cfg_.kv_dim()) * 2u;
  std::vector<DevBuf> new_k(active_num_layers_);
  std::vector<DevBuf> new_v(active_num_layers_);
  std::vector<int32_t> new_caps(active_num_layers_, 0);
  std::vector<int32_t> new_rings(active_num_layers_, 0);
  std::vector<bool> grew(active_num_layers_, false);

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    auto& c = seq.kv_caches[l];
    if (layers_[l].is_local) {
      if (c.cap > 0) continue;
      /* Power-of-two ring buffer >= sliding_window + 512 (4096 for SWA=2048 -> 4 MiB/layer = 156 MiB total). */
      int32_t rcap = 2048;
      const int32_t min_ring = static_cast<int32_t>(cfg_.sliding_window) + 512;
      while (rcap < min_ring) rcap *= 2;
      if (!new_k[l].alloc(static_cast<size_t>(rcap) * kv_row_bytes, &vram_used_bytes_) ||
          !new_v[l].alloc(static_cast<size_t>(rcap) * kv_row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      new_caps[l] = rcap;
      new_rings[l] = rcap;
      grew[l] = true;
    } else {
      if (needed_len <= c.cap) continue;
      int32_t ncap = std::max<int32_t>(2048, c.cap);
      if (needed_len <= 16384) {
        while (ncap < needed_len) ncap *= 2;
      } else {
        const int32_t slab = (needed_len <= 131072) ? 16384 : 32768;
        ncap = std::max<int32_t>(ncap, ((needed_len + slab - 1) / slab) * slab);
        ncap = std::min<int32_t>(ncap, static_cast<int32_t>(max_context_len_));
      }
      if (!new_k[l].alloc(static_cast<size_t>(ncap) * kv_row_bytes, &vram_used_bytes_) ||
          !new_v[l].alloc(static_cast<size_t>(ncap) * kv_row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      if (seq.seq_len > 0 && c.cap > 0) {
        const size_t used = static_cast<size_t>(std::min<int32_t>(seq.seq_len, c.cap)) * kv_row_bytes;
        if (loom_cuda_memcpy_d2d(stream_, new_k[l].ptr, c.k_cache.ptr, used) != 0 ||
            loom_cuda_memcpy_d2d(stream_, new_v[l].ptr, c.v_cache.ptr, used) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      new_caps[l] = ncap;
      new_rings[l] = 0;
      grew[l] = true;
    }
  }

  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  seq.target_graphs.clear();
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (!grew[l]) continue;
    seq.kv_caches[l].k_cache = std::move(new_k[l]);
    seq.kv_caches[l].v_cache = std::move(new_v[l]);
    seq.kv_caches[l].cap = new_caps[l];
    seq.kv_caches[l].ring_cap = new_rings[l];
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::ensure_dflash2_kv_capacity(MuseSeqState& seq, int32_t needed_len) {
  if (!dflash2_.enabled) return LOOM_OK;
  if (seq.dflash2_kv_caches.size() != dflash2_.num_layers) {
    seq.dflash2_kv_caches.resize(dflash2_.num_layers);
  }
  bool any_grow = false;
  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    const auto& c = seq.dflash2_kv_caches[dl];
    if (dflash2_.layers[dl].swa_window > 0) {
      if (c.cap == 0) any_grow = true;
    } else if (needed_len > c.cap) {
      any_grow = true;
    }
  }
  if (!any_grow) return LOOM_OK;

  const size_t kv_row_bytes = static_cast<size_t>(dflash2_.num_key_value_heads) * dflash2_.head_dim * 2u;
  std::vector<DevBuf> new_k(dflash2_.num_layers);
  std::vector<DevBuf> new_v(dflash2_.num_layers);
  std::vector<int32_t> new_caps(dflash2_.num_layers, 0);
  std::vector<int32_t> new_rings(dflash2_.num_layers, 0);
  std::vector<bool> grew(dflash2_.num_layers, false);

  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    const int32_t swa = dflash2_.layers[dl].swa_window;
    auto& c = seq.dflash2_kv_caches[dl];
    if (swa > 0) {
      if (c.cap > 0) continue;
      int32_t rcap = 2048;
      while (rcap < swa + dflash2_.block_size + 512) rcap *= 2;
      if (!new_k[dl].alloc(static_cast<size_t>(rcap) * kv_row_bytes, &vram_used_bytes_) ||
          !new_v[dl].alloc(static_cast<size_t>(rcap) * kv_row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      new_caps[dl] = rcap;
      new_rings[dl] = rcap;
      grew[dl] = true;
    } else {
      if (needed_len <= c.cap) continue;
      int32_t ncap = std::max<int32_t>(2048, c.cap);
      while (ncap < needed_len) ncap *= 2;
      ncap = std::min<int32_t>(ncap, static_cast<int32_t>(max_context_len_));
      if (!new_k[dl].alloc(static_cast<size_t>(ncap) * kv_row_bytes, &vram_used_bytes_) ||
          !new_v[dl].alloc(static_cast<size_t>(ncap) * kv_row_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      if (seq.dflash2_ctx_len > 0 && c.cap > 0) {
        const size_t used = static_cast<size_t>(std::min<int32_t>(seq.dflash2_ctx_len, c.cap)) * kv_row_bytes;
        if (loom_cuda_memcpy_d2d(stream_, new_k[dl].ptr, c.k_cache.ptr, used) != 0 ||
            loom_cuda_memcpy_d2d(stream_, new_v[dl].ptr, c.v_cache.ptr, used) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      new_caps[dl] = ncap;
      new_rings[dl] = 0;
      grew[dl] = true;
    }
  }

  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  seq.dflash2_commit_graphs.clear();
  seq.dflash2_draft_graph.reset();
  seq.dflash2_graph_warm = false;
  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    if (!grew[dl]) continue;
    seq.dflash2_kv_caches[dl].k_cache = std::move(new_k[dl]);
    seq.dflash2_kv_caches[dl].v_cache = std::move(new_v[dl]);
    seq.dflash2_kv_caches[dl].cap = new_caps[dl];
    seq.dflash2_kv_caches[dl].ring_cap = new_rings[dl];
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::create_sequence(uint64_t seq_id,
                                             const uint64_t* prefix_block_hashes,
                                             uint32_t num_prefix_blocks,
                                             uint32_t* out_matched_prefix_tokens) {
  (void)prefix_block_hashes;
  (void)num_prefix_blocks;
  if (out_matched_prefix_tokens) *out_matched_prefix_tokens = 0u;
  if (!loaded_) return LOOM_ERR_INTERNAL;
  if (seqs_.find(seq_id) != seqs_.end()) return LOOM_ERR_INVALID_ARG;
  if (seqs_.size() >= capabilities().max_active_seqs) return LOOM_ERR_CAPACITY;

  MuseSeqState s;
  s.seq_id = seq_id;
  s.rng_seed = sampling::make_seq_seed(seq_id);
  seqs_.emplace(seq_id, std::move(s));
  return LOOM_OK;
}

void MuseGlimmerModel::release_sequence(uint64_t seq_id, bool keep_as_prefix) {
  (void)keep_as_prefix;
  clear_sequence_logit_mask(seq_id);
  auto it = seqs_.find(seq_id);
  if (it != seqs_.end()) {
    if (stream_) loom_cuda_stream_sync(stream_);
    it->second.destroy_graphs();
    seqs_.erase(it);
  }
}

bool MuseGlimmerModel::has_sequence(uint64_t seq_id) const {
  return seqs_.find(seq_id) != seqs_.end();
}

bool MuseGlimmerModel::sequence_is_at_start(uint64_t seq_id) const {
  auto it = seqs_.find(seq_id);
  return it != seqs_.end() && it->second.seq_len == 0;
}

LoomStatus MuseGlimmerModel::prefill_chunk(const LoomPrefillBatchDesc& batch,
                                           const LoomSamplingParams& sampling,
                                           int32_t* out_first_tokens) {
  if (!loaded_) return LOOM_ERR_INTERNAL;
  if (batch.num_seqs == 0u) return LOOM_OK;
  if (!batch.seq_ids || !batch.cu_seqlens || !batch.pos_offsets || !batch.token_ids || !out_first_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }
  if (batch.cu_seqlens[0] != 0u || batch.cu_seqlens[batch.num_seqs] != batch.total_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }

  std::unordered_set<uint64_t> seen;
  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    if (!seen.insert(batch.seq_ids[i]).second) return LOOM_ERR_INVALID_ARG;
    auto it = seqs_.find(batch.seq_ids[i]);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (batch.cu_seqlens[i + 1] < batch.cu_seqlens[i]) return LOOM_ERR_INVALID_ARG;
    const uint32_t len = batch.cu_seqlens[i + 1] - batch.cu_seqlens[i];
    if (static_cast<int32_t>(batch.pos_offsets[i]) != it->second.seq_len) return LOOM_ERR_INVALID_ARG;
    if (len == 0u || batch.pos_offsets[i] + len > max_context_len_) return LOOM_ERR_INVALID_ARG;
    for (uint32_t j = batch.cu_seqlens[i]; j < batch.cu_seqlens[i + 1]; ++j) {
      if (batch.token_ids[j] < 0 || batch.token_ids[j] >= static_cast<int32_t>(cfg_.vocab_size)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
  }

  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    auto& seq = seqs_.at(batch.seq_ids[i]);
    const uint32_t off = batch.cu_seqlens[i];
    const int32_t len = static_cast<int32_t>(batch.cu_seqlens[i + 1] - off);
    LoomStatus st = forward_tokens_commit(seq, batch.token_ids + off, len,
                                          /*emit_next_token=*/true, sampling,
                                          &out_first_tokens[i], nullptr);
    if (st != LOOM_OK) return st;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::decode_verify(const LoomDecodeBatchDesc& batch,
                                           LoomStepOutput* out_tokens) {
  if (!loaded_) return LOOM_ERR_INTERNAL;
  if (batch.num_seqs == 0u) return LOOM_OK;
  if (!batch.seq_ids || !batch.last_token_ids || !batch.draft_k || !batch.sampling ||
      !out_tokens || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }

  std::unordered_set<uint64_t> seen;
  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    if (!seen.insert(batch.seq_ids[i]).second) return LOOM_ERR_INVALID_ARG;
    auto it = seqs_.find(batch.seq_ids[i]);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (it->second.seq_len + 1 > static_cast<int32_t>(max_context_len_)) return LOOM_ERR_INVALID_ARG;
    if (batch.last_token_ids[i] < 0 || batch.last_token_ids[i] >= static_cast<int32_t>(cfg_.vocab_size)) {
      return LOOM_ERR_INVALID_ARG;
    }
  }

  const uint32_t stride = capabilities().max_draft_k + 1u;
  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    auto& seq = seqs_.at(batch.seq_ids[i]);
    int32_t* tok_out = out_tokens->accepted_tokens + static_cast<size_t>(i) * stride;
    LoomTokenLogprob* lp_out = out_tokens->token_logprobs
        ? (out_tokens->token_logprobs + static_cast<size_t>(i) * stride)
        : nullptr;
    uint32_t acc = 0u;
    LoomStatus st = decode_verify_dflash2(seq, batch.last_token_ids[i], batch.draft_k[i],
                                          batch.sampling[i], &acc, tok_out, lp_out);
    if (st != LOOM_OK) return st;
    out_tokens->accepted_counts[i] = acc;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::step_unified(const LoomUnifiedBatchDesc& batch,
                                          LoomStepOutput* out_tokens) {
  if (!loaded_) return LOOM_ERR_INTERNAL;
  if (batch.num_seqs == 0u) return LOOM_OK;
  if (!batch.seqs || !batch.token_ids || !out_tokens ||
      !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
    return LOOM_ERR_INVALID_ARG;
  }

  std::unordered_set<uint64_t> seen;
  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    const auto& sl = batch.seqs[i];
    if (!seen.insert(sl.seq_id).second) return LOOM_ERR_INVALID_ARG;
    auto it = seqs_.find(sl.seq_id);
    if (it == seqs_.end()) return LOOM_ERR_NOT_FOUND;
    if (it->second.corrupt) return LOOM_ERR_SEQ_CORRUPT;
    if (sl.num_tokens == 0u ||
        (!sl.is_prefill_chunk && sl.num_tokens != 1u) ||
        sl.token_offset > batch.total_input_tokens ||
        sl.num_tokens > batch.total_input_tokens - sl.token_offset) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (static_cast<int32_t>(sl.pos_offset) != it->second.seq_len) return LOOM_ERR_INVALID_ARG;
    if (sl.pos_offset + sl.num_tokens > max_context_len_) return LOOM_ERR_INVALID_ARG;
    for (uint32_t j = 0; j < sl.num_tokens; ++j) {
      const int32_t tid = batch.token_ids[sl.token_offset + j];
      if (tid < 0 || tid >= static_cast<int32_t>(cfg_.vocab_size)) return LOOM_ERR_INVALID_ARG;
    }
  }

  const uint32_t stride = capabilities().max_draft_k + 1u;
  for (uint32_t i = 0; i < batch.num_seqs; ++i) {
    const auto& sl = batch.seqs[i];
    auto& seq = seqs_.at(sl.seq_id);
    int32_t* tok_out = out_tokens->accepted_tokens + static_cast<size_t>(i) * stride;
    LoomTokenLogprob* lp_out = out_tokens->token_logprobs
        ? (out_tokens->token_logprobs + static_cast<size_t>(i) * stride)
        : nullptr;

    if (sl.is_prefill_chunk) {
      const bool emit = sl.emit_next_token;
      int32_t first_tok = cfg_.eos_token_id;
      LoomStatus st = forward_tokens_commit(seq, batch.token_ids + sl.token_offset,
                                            static_cast<int32_t>(sl.num_tokens), emit,
                                            sl.sampling, emit ? &first_tok : nullptr,
                                            emit ? lp_out : nullptr);
      if (st != LOOM_OK) return st;
      if (emit) {
        tok_out[0] = first_tok;
        out_tokens->accepted_counts[i] = 1u;
      } else {
        out_tokens->accepted_counts[i] = 0u;
      }
    } else {
      const int32_t last_tok = batch.token_ids[sl.token_offset];
      uint32_t acc = 0u;
      LoomStatus st = decode_verify_dflash2(seq, last_tok, sl.draft_k, sl.sampling,
                                            &acc, tok_out, lp_out);
      if (st != LOOM_OK) return st;
      out_tokens->accepted_counts[i] = acc;
    }
  }
  return LOOM_OK;
}

}  // namespace loom
