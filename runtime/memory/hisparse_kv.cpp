#include "memory/hisparse_kv.hpp"
#include "runtime/gpu_types.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace loom::blocks {

namespace {
inline uint8_t* ptr_off(void* p, size_t bytes) { return static_cast<uint8_t*>(p) + bytes; }
inline const uint8_t* cptr_off(const void* p, size_t bytes) { return static_cast<const uint8_t*>(p) + bytes; }
}  // namespace

bool HiSparseKvPool::init(int32_t kv_lora_rank,
                          int32_t qk_rope_dim,
                          int32_t hot_capacity,
                          int32_t hisparse_threshold,
                          int32_t compress_ratio,
                          int32_t group_budget,
                          uint64_t* vram_tracker,
                          uint64_t* host_kv_tracker,
                          bool lowbit_mxfp8) {
  reset();
  hy4_ops_ = loom_dev_get_ext_hy4();
  if (hy4_ops_ && (hy4_ops_->abi_version != LOOM_KERNEL_ABI_VERSION ||
                   hy4_ops_->struct_size < LOOM_EXT_HY4_V2_LEGACY_SIZE)) {
    hy4_ops_ = nullptr;
    return false;
  }
  if (kv_lora_rank <= 0 || qk_rope_dim <= 0 || hot_capacity <= 0 || compress_ratio <= 0 || group_budget <= 0) {
    return false;
  }

  lowbit_mxfp8_ = lowbit_mxfp8;
  kv_lora_rank_ = kv_lora_rank;
  qk_rope_dim_ = qk_rope_dim;
  row_bytes_mxfp8_ = lowbit_mxfp8_ ? loom_mxfp8_kv_row_bytes(kv_lora_rank_, qk_rope_dim_) : 0ULL;
  if (lowbit_mxfp8_ && row_bytes_mxfp8_ == 0ULL) return false;
  hot_capacity_ = hot_capacity;
  hisparse_threshold_ = std::min(hisparse_threshold, hot_capacity);
  compress_ratio_ = compress_ratio;
  group_budget_ = group_budget;
  topk_width_ = (group_budget_ + 1) * compress_ratio_;
  if (topk_width_ > hot_capacity_) hot_capacity_ = topk_width_;
  miss_cap_ = std::min<int32_t>(hot_capacity_, std::max<int32_t>(topk_width_, 4096));
  vram_tracker_ = vram_tracker;
  host_kv_tracker_ = host_kv_tracker;

  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2;
  const int32_t init_q_cap = 8;
  const size_t active_bytes = static_cast<size_t>(init_q_cap) * topk_width_ * sizeof(int32_t);
  const size_t miss_idx_bytes = static_cast<size_t>(miss_cap_) * sizeof(int32_t);
  const size_t patch_bytes = static_cast<size_t>(miss_cap_) * 2 * sizeof(int32_t);
  const size_t pref_idx_bytes = static_cast<size_t>(kPrefetchCap) * sizeof(int32_t);
  const size_t pref_patch_bytes = static_cast<size_t>(kPrefetchCap) * 2 * sizeof(int32_t);

  bool dev_ok = alloc_dev(dev_[kActiveSlots], active_bytes) &&
                alloc_dev(dev_[kMissSlots], miss_idx_bytes) &&
                alloc_dev(dev_[kTailKeys], static_cast<size_t>(compress_ratio_) * 128 * 2) &&
                alloc_dev(dev_[kTailRing], static_cast<size_t>(kTailRingCap) * 128 * 2);
  if (dev_ok) {
    dev_ok = lowbit_mxfp8_
        ? (alloc_dev(dev_[kHotKvMxfp8], static_cast<size_t>(hot_capacity_) * row_bytes_mxfp8_) &&
           alloc_dev(dev_[kMissKvMxfp8], static_cast<size_t>(miss_cap_) * row_bytes_mxfp8_) &&
           alloc_dev(dev_[kPatchPos], patch_bytes) && alloc_dev(dev_[kPatchSlot], patch_bytes) &&
           alloc_dev(dev_[kPrefSlots], pref_idx_bytes) &&
           alloc_dev(dev_[kPrefKvMxfp8], static_cast<size_t>(kPrefetchCap) * row_bytes_mxfp8_) &&
           alloc_dev(dev_[kPrefPatchPos], pref_patch_bytes) && alloc_dev(dev_[kPrefPatchSlot], pref_patch_bytes))
        : (alloc_dev(dev_[kHotKvC], static_cast<size_t>(hot_capacity_) * kvc_row) &&
           alloc_dev(dev_[kHotKPe], static_cast<size_t>(hot_capacity_) * kpe_row) &&
           alloc_dev(dev_[kMissKvC], static_cast<size_t>(miss_cap_) * kvc_row) &&
           alloc_dev(dev_[kMissKPe], static_cast<size_t>(miss_cap_) * kpe_row));
  }
  if (!dev_ok) { reset(); return false; }
  active_slots_q_cap_ = init_q_cap;

  if (lowbit_mxfp8_) {
    void* hm = nullptr;
    void* dm = nullptr;
    if (loom_cuda_host_alloc_mapped(&hm, &dm, sizeof(int32_t)) == 0 && hm && dm) {
      h_mapped_miss_cnt_ = static_cast<int32_t*>(hm);
      d_mapped_miss_cnt_ = dm;
      *h_mapped_miss_cnt_ = 0;
    }
    if (loom_cuda_event_create(&ev_map_done_) != 0) ev_map_done_ = nullptr;
  }

  bool host_ok = alloc_host(host_[kHTopkLogical], active_bytes) &&
                 alloc_host(host_[kHActiveSlots], active_bytes) &&
                 alloc_host(host_[kHMissSlots], miss_idx_bytes);
  if (host_ok) {
    host_ok = lowbit_mxfp8_
        ? (alloc_host(host_[kHMissKvMxfp8], static_cast<size_t>(miss_cap_) * row_bytes_mxfp8_) &&
           alloc_host(host_[kHPatchPos], patch_bytes) && alloc_host(host_[kHPatchSlot], patch_bytes) &&
           alloc_host(host_[kHPrefSlots], pref_idx_bytes) &&
           alloc_host(host_[kHPrefKvMxfp8], static_cast<size_t>(kPrefetchCap) * row_bytes_mxfp8_) &&
           alloc_host(host_[kHPrefPatchPos], pref_patch_bytes) && alloc_host(host_[kHPrefPatchSlot], pref_patch_bytes))
        : (alloc_host(host_[kHMissKvC], static_cast<size_t>(miss_cap_) * kvc_row) &&
           alloc_host(host_[kHMissKPe], static_cast<size_t>(miss_cap_) * kpe_row));
  }
  if (!host_ok) { reset(); return false; }

  h_slot_last_used_.assign(static_cast<size_t>(hot_capacity_), 0ULL);
  h_slot_logical_pos_.assign(static_cast<size_t>(hot_capacity_), -1);
  sub_hit_pos_.reserve(static_cast<size_t>(hot_capacity_));
  sub_miss_pos_.reserve(static_cast<size_t>(hot_capacity_));
  victims_.reserve(static_cast<size_t>(hot_capacity_));

  if (!reset_sequence_state(nullptr)) { reset(); return false; }
  initialized_ = true;
  return true;
}

bool HiSparseKvPool::reset_sequence_state(void* /*stream*/) {
  kv_len_ = 0;
  num_complete_groups_ = 0;
  tail_len_ = 0;
  lru_step_ = 1;
  entered_sparse_mode_ = false;
  identity_resident_ = true;
  dev_map_dirty_ = true;
  std::fill(h_slot_last_used_.begin(), h_slot_last_used_.end(), 0ULL);
  std::fill(h_slot_logical_pos_.begin(), h_slot_logical_pos_.end(), -1);
  std::fill(h_logical_to_slot_.begin(), h_logical_to_slot_.end(), -1);
  return true;
}

bool HiSparseKvPool::capture_prefix_block(void* stream, int32_t block_idx, int32_t block_tokens,
                                          void* dst_kvc, void* dst_kpe, void* dst_grp_keys) const {
  if (!capture_prefix_range(stream, block_idx, 1, block_tokens, dst_grp_keys)) return false;
  copy_host_kv_block(block_idx, block_tokens, dst_kvc, dst_kpe);
  return true;
}

bool HiSparseKvPool::capture_prefix_range(void* stream, int32_t first_block_idx, int32_t num_blocks,
                                          int32_t block_tokens, void* dst_gk_contiguous) const {
  if (!initialized_ || first_block_idx < 0 || num_blocks <= 0 || block_tokens <= 0 ||
      (block_tokens % compress_ratio_) != 0) {
    return false;
  }
  const int32_t pos0 = first_block_idx * block_tokens;
  if (pos0 + num_blocks * block_tokens > kv_len_ || !host_[kHostKvC].data() || !host_[kHostKPe].data()) return false;
  const int32_t g_per_blk = block_tokens / compress_ratio_;
  const int32_t g0 = first_block_idx * g_per_blk;
  const int32_t total_g = num_blocks * g_per_blk;
  if (g0 + total_g <= num_complete_groups_ && dev_[kGroupKeys].ptr && dst_gk_contiguous) {
    if (loom_cuda_memcpy_d2h(stream, dst_gk_contiguous,
                             cptr_off(dev_[kGroupKeys].ptr, static_cast<size_t>(g0) * 256ULL),
                             static_cast<size_t>(total_g) * 256ULL) != 0) {
      return false;
    }
  }
  return true;
}

void HiSparseKvPool::copy_host_kv_block(int32_t block_idx, int32_t block_tokens, void* dst_kvc, void* dst_kpe) const {
  const int32_t pos0 = block_idx * block_tokens;
  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2ULL;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2ULL;
  std::memcpy(dst_kvc, host_[kHostKvC].data() + static_cast<size_t>(pos0) * kvc_row,
              static_cast<size_t>(block_tokens) * kvc_row);
  std::memcpy(dst_kpe, host_[kHostKPe].data() + static_cast<size_t>(pos0) * kpe_row,
              static_cast<size_t>(block_tokens) * kpe_row);
}

bool HiSparseKvPool::capture_prefix_range_lowbit(void* stream, int32_t first_block_idx, int32_t num_blocks,
                                                 int32_t block_tokens, void* dst_gk_fp4_contig,
                                                 void* dst_gk_ue_contig) const {
  if (!initialized_ || !lowbit_mxfp8_ || first_block_idx < 0 || num_blocks <= 0 || block_tokens <= 0 ||
      (block_tokens % compress_ratio_) != 0) {
    return false;
  }
  const int32_t pos0 = first_block_idx * block_tokens;
  if (pos0 + num_blocks * block_tokens > kv_len_ || !host_[kHostKvMxfp8].data()) return false;
  const int32_t g_per_blk = block_tokens / compress_ratio_;
  const int32_t g0 = first_block_idx * g_per_blk;
  const int32_t total_g = num_blocks * g_per_blk;
  if (g0 + total_g <= num_complete_groups_ && dev_[kGroupFp4].ptr && dev_[kGroupUe].ptr &&
      dst_gk_fp4_contig && dst_gk_ue_contig) {
    if (loom_cuda_memcpy_d2h(stream, dst_gk_fp4_contig,
                             cptr_off(dev_[kGroupFp4].ptr, static_cast<size_t>(g0) * LOOM_IDX_MXFP4_DATA_BYTES),
                             static_cast<size_t>(total_g) * LOOM_IDX_MXFP4_DATA_BYTES) != 0 ||
        loom_cuda_memcpy_d2h(stream, dst_gk_ue_contig,
                             cptr_off(dev_[kGroupUe].ptr, static_cast<size_t>(g0) * LOOM_IDX_MXFP4_SCALE_BYTES),
                             static_cast<size_t>(total_g) * LOOM_IDX_MXFP4_SCALE_BYTES) != 0) {
      return false;
    }
  }
  return true;
}

void HiSparseKvPool::copy_host_kv_block_mxfp8(int32_t block_idx, int32_t block_tokens, void* dst_mxfp8) const {
  const int32_t pos0 = block_idx * block_tokens;
  std::memcpy(dst_mxfp8, host_[kHostKvMxfp8].data() + static_cast<size_t>(pos0) * row_bytes_mxfp8_,
              static_cast<size_t>(block_tokens) * row_bytes_mxfp8_);
}

bool HiSparseKvPool::restore_prefix_blocks_lowbit(void* stream,
                                                  const std::vector<const uint8_t*>& mxfp8_blocks,
                                                  const std::vector<const uint8_t*>& gk_fp4_blocks,
                                                  const std::vector<const uint8_t*>& gk_ue_blocks,
                                                  int32_t block_tokens) {
  const int32_t num_blocks = static_cast<int32_t>(mxfp8_blocks.size());
  if (!initialized_ || !lowbit_mxfp8_ || num_blocks <= 0 || block_tokens <= 0 ||
      (block_tokens % compress_ratio_) != 0 ||
      gk_fp4_blocks.size() != mxfp8_blocks.size() || gk_ue_blocks.size() != mxfp8_blocks.size()) {
    return false;
  }
  const int32_t matched_tokens = num_blocks * block_tokens;
  if (!reset_sequence_state(stream) || !ensure_capacity(stream, matched_tokens)) return false;

  const size_t kv_blk = static_cast<size_t>(block_tokens) * row_bytes_mxfp8_;
  const int32_t g_per_blk = block_tokens / compress_ratio_;
  const size_t fp4_blk = static_cast<size_t>(g_per_blk) * LOOM_IDX_MXFP4_DATA_BYTES;
  const size_t ue_blk = static_cast<size_t>(g_per_blk) * LOOM_IDX_MXFP4_SCALE_BYTES;
  std::vector<uint8_t> fp4_stage(static_cast<size_t>(num_blocks) * fp4_blk);
  std::vector<uint8_t> ue_stage(static_cast<size_t>(num_blocks) * ue_blk);
  for (int32_t b = 0; b < num_blocks; ++b) {
    const auto bi = static_cast<size_t>(b);
    std::memcpy(host_[kHostKvMxfp8].data() + bi * kv_blk, mxfp8_blocks[bi], kv_blk);
    std::memcpy(fp4_stage.data() + bi * fp4_blk, gk_fp4_blocks[bi], fp4_blk);
    std::memcpy(ue_stage.data() + bi * ue_blk, gk_ue_blocks[bi], ue_blk);
  }
  if (dev_[kGroupFp4].ptr && !fp4_stage.empty()) {
    if (loom_cuda_memcpy_h2d(stream, dev_[kGroupFp4].ptr, fp4_stage.data(), fp4_stage.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, dev_[kGroupUe].ptr, ue_stage.data(), ue_stage.size()) != 0) {
      return false;
    }
  }

  const int32_t hot_n = std::min(matched_tokens, hot_capacity_);
  const int32_t start_p = matched_tokens - hot_n;
  if (loom_cuda_memcpy_h2d(stream, dev_[kHotKvMxfp8].ptr,
                           host_[kHostKvMxfp8].data() + static_cast<size_t>(start_p) * row_bytes_mxfp8_,
                           static_cast<size_t>(hot_n) * row_bytes_mxfp8_) != 0) {
    return false;
  }
  seed_hot_window(start_p, 0, hot_n);
  identity_resident_ = (matched_tokens <= hot_capacity_);
  entered_sparse_mode_ = (matched_tokens > hisparse_threshold_) || !identity_resident_;
  kv_len_ = matched_tokens;
  num_complete_groups_ = matched_tokens / compress_ratio_;
  tail_len_ = 0;
  dev_map_dirty_ = true;
  return loom_cuda_stream_sync(stream) == 0;
}

bool HiSparseKvPool::restore_prefix_blocks(void* stream,
                                           const std::vector<const uint8_t*>& kvc_blocks,
                                           const std::vector<const uint8_t*>& kpe_blocks,
                                           const std::vector<const uint8_t*>& gk_blocks,
                                           int32_t block_tokens) {
  const int32_t num_blocks = static_cast<int32_t>(kvc_blocks.size());
  if (!initialized_ || num_blocks <= 0 || block_tokens <= 0 || (block_tokens % compress_ratio_) != 0 ||
      kpe_blocks.size() != kvc_blocks.size() || gk_blocks.size() != kvc_blocks.size()) {
    return false;
  }
  const int32_t matched_tokens = num_blocks * block_tokens;
  if (!reset_sequence_state(stream) || !ensure_capacity(stream, matched_tokens)) return false;

  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2ULL;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2ULL;
  const size_t kvc_blk = static_cast<size_t>(block_tokens) * kvc_row;
  const size_t kpe_blk = static_cast<size_t>(block_tokens) * kpe_row;
  const size_t gk_blk = static_cast<size_t>(block_tokens / compress_ratio_) * 256ULL;
  std::vector<uint8_t> gk_stage(static_cast<size_t>(num_blocks) * gk_blk);
  for (int32_t b = 0; b < num_blocks; ++b) {
    const auto bi = static_cast<size_t>(b);
    std::memcpy(host_[kHostKvC].data() + bi * kvc_blk, kvc_blocks[bi], kvc_blk);
    std::memcpy(host_[kHostKPe].data() + bi * kpe_blk, kpe_blocks[bi], kpe_blk);
    std::memcpy(gk_stage.data() + bi * gk_blk, gk_blocks[bi], gk_blk);
  }
  if (dev_[kGroupKeys].ptr && !gk_stage.empty() &&
      loom_cuda_memcpy_h2d(stream, dev_[kGroupKeys].ptr, gk_stage.data(), gk_stage.size()) != 0) {
    return false;
  }

  const int32_t hot_n = std::min(matched_tokens, hot_capacity_);
  const int32_t start_p = matched_tokens - hot_n;
  if (loom_cuda_memcpy_h2d(stream, dev_[kHotKvC].ptr,
                           host_[kHostKvC].data() + static_cast<size_t>(start_p) * kvc_row,
                           static_cast<size_t>(hot_n) * kvc_row) != 0 ||
      loom_cuda_memcpy_h2d(stream, dev_[kHotKPe].ptr,
                           host_[kHostKPe].data() + static_cast<size_t>(start_p) * kpe_row,
                           static_cast<size_t>(hot_n) * kpe_row) != 0) {
    return false;
  }
  seed_hot_window(start_p, 0, hot_n);
  entered_sparse_mode_ = !(matched_tokens <= hisparse_threshold_ && matched_tokens <= hot_capacity_);
  kv_len_ = matched_tokens;
  num_complete_groups_ = matched_tokens / compress_ratio_;
  tail_len_ = 0;
  return loom_cuda_stream_sync(stream) == 0;
}

void HiSparseKvPool::reset() {
  for (auto& d : dev_) free_dev(d);
  if (h_mapped_miss_cnt_) {
    loom_cuda_host_free(h_mapped_miss_cnt_);
    h_mapped_miss_cnt_ = nullptr;
    d_mapped_miss_cnt_ = nullptr;
  }
  if (ev_map_done_) {
    loom_cuda_event_destroy(ev_map_done_);
    ev_map_done_ = nullptr;
  }
  if (host_kv_tracker_ && *host_kv_tracker_ >= host_kv_bytes_) *host_kv_tracker_ -= host_kv_bytes_;
  for (auto& h : host_) free_host(h);
  h_tmp_grp_pos_cap_ = 0;
  host_kv_bytes_ = 0;

  h_logical_to_slot_.clear();
  h_slot_last_used_.clear();
  h_slot_logical_pos_.clear();
  h_pos_seen_mark_.clear();
  sub_hit_pos_.clear();
  sub_miss_pos_.clear();
  victims_.clear();
  seen_epoch_ = 1;
  host_cap_ = active_slots_q_cap_ = group_cap_ = kv_len_ = num_complete_groups_ = tail_len_ = 0;
  lru_step_ = 1;
  entered_sparse_mode_ = false;
  identity_resident_ = true;
  lowbit_mxfp8_ = false;
  row_bytes_mxfp8_ = 0;
  initialized_ = false;
}

bool HiSparseKvPool::ensure_capacity(void* stream, int32_t needed_tokens) {
  if (!initialized_ || needed_tokens <= 0) return initialized_;

  if (needed_tokens > host_cap_) {
    const int32_t new_cap = next_token_cap(host_cap_, needed_tokens);
    const uint64_t old_bytes = host_kv_bytes_;
    if (lowbit_mxfp8_) {
      /* Allocate/grow device logical-to-slot mapping FIRST before releasing/mutating host buffers
       * or bumping host_cap_ so a VRAM OOM leaves host_cap_ and existing KV 100% intact! */
      DevSpan new_l2s{};
      if (!alloc_dev(new_l2s, static_cast<size_t>(new_cap) * sizeof(int32_t))) {
        return false;
      }
      if (kv_len_ == 0 && host_[kHostKvMxfp8].data()) {
        if (loom_cuda_stream_sync(stream) != 0) {
          free_dev(new_l2s);
          return false;
        }
        free_host(host_[kHostKvMxfp8]);
        host_kv_bytes_ = 0;
        host_cap_ = 0;
        if (host_kv_tracker_) {
          if (*host_kv_tracker_ >= old_bytes) *host_kv_tracker_ -= old_bytes;
          else *host_kv_tracker_ = 0;
        }
      }
      const uint64_t rem_old_bytes = host_kv_bytes_;
      HostBuf new_mx{};
      if (!alloc_host(new_mx, static_cast<size_t>(new_cap) * row_bytes_mxfp8_)) {
        free_host(new_mx);
        free_dev(new_l2s);
        return false;
      }
      if (kv_len_ > 0 && host_[kHostKvMxfp8].data()) {
        if (loom_cuda_stream_sync(stream) != 0) {
          free_host(new_mx);
          free_dev(new_l2s);
          return false;
        }
        std::memcpy(new_mx.data(), host_[kHostKvMxfp8].data(), static_cast<size_t>(kv_len_) * row_bytes_mxfp8_);
      }
      free_dev(dev_[kLogicalToSlot]);
      dev_[kLogicalToSlot] = std::move(new_l2s);
      dev_map_dirty_ = true;
      free_host(host_[kHostKvMxfp8]);
      host_[kHostKvMxfp8] = std::move(new_mx);
      host_kv_bytes_ = static_cast<uint64_t>(new_cap) * row_bytes_mxfp8_;
      if (host_kv_tracker_) {
        if (*host_kv_tracker_ >= rem_old_bytes) *host_kv_tracker_ -= rem_old_bytes;
        *host_kv_tracker_ += host_kv_bytes_;
      }
    } else {
      const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2;
      const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2;
      HostBuf new_kvc{}, new_kpe{};
      if (!alloc_host(new_kvc, static_cast<size_t>(new_cap) * kvc_row) ||
          !alloc_host(new_kpe, static_cast<size_t>(new_cap) * kpe_row)) {
        free_host(new_kvc); free_host(new_kpe); return false;
      }
      if (kv_len_ > 0 && host_[kHostKvC].data() && host_[kHostKPe].data()) {
        if (loom_cuda_stream_sync(stream) != 0) { free_host(new_kvc); free_host(new_kpe); return false; }
        std::memcpy(new_kvc.data(), host_[kHostKvC].data(), static_cast<size_t>(kv_len_) * kvc_row);
        std::memcpy(new_kpe.data(), host_[kHostKPe].data(), static_cast<size_t>(kv_len_) * kpe_row);
      }
      free_host(host_[kHostKvC]); free_host(host_[kHostKPe]);
      host_[kHostKvC] = std::move(new_kvc); host_[kHostKPe] = std::move(new_kpe);
      host_kv_bytes_ = static_cast<uint64_t>(new_cap) * (kvc_row + kpe_row);
      if (host_kv_tracker_) {
        if (*host_kv_tracker_ >= old_bytes) *host_kv_tracker_ -= old_bytes;
        *host_kv_tracker_ += host_kv_bytes_;
      }
    }
    host_cap_ = new_cap;
    h_logical_to_slot_.resize(static_cast<size_t>(new_cap), -1);
    h_pos_seen_mark_.resize(static_cast<size_t>(new_cap), 0u);
  }

  const int32_t needed_groups = needed_tokens / compress_ratio_;
  if (needed_groups > group_cap_) {
    const int32_t new_gcap = next_group_cap(group_cap_, needed_groups);
    if (lowbit_mxfp8_) {
      if (num_complete_groups_ == 0 && (dev_[kGroupFp4].ptr || dev_[kGroupUe].ptr)) {
        free_dev(dev_[kGroupFp4]);
        free_dev(dev_[kGroupUe]);
        group_cap_ = 0;
      }
      DevSpan new_fp4{}, new_ue{};
      if (!alloc_dev(new_fp4, static_cast<size_t>(new_gcap) * LOOM_IDX_MXFP4_DATA_BYTES) ||
          !alloc_dev(new_ue, static_cast<size_t>(new_gcap) * LOOM_IDX_MXFP4_SCALE_BYTES)) {
        free_dev(new_fp4); free_dev(new_ue); return false;
      }
      if (num_complete_groups_ > 0 && dev_[kGroupFp4].ptr && dev_[kGroupUe].ptr) {
        if (loom_cuda_memcpy_d2d(stream, new_fp4.ptr, dev_[kGroupFp4].ptr,
                                 static_cast<size_t>(num_complete_groups_) * LOOM_IDX_MXFP4_DATA_BYTES) != 0 ||
            loom_cuda_memcpy_d2d(stream, new_ue.ptr, dev_[kGroupUe].ptr,
                                 static_cast<size_t>(num_complete_groups_) * LOOM_IDX_MXFP4_SCALE_BYTES) != 0 ||
            loom_cuda_stream_sync(stream) != 0) {
          (void)loom_cuda_stream_sync(stream);
          free_dev(new_fp4); free_dev(new_ue); return false;
        }
      }
      free_dev(dev_[kGroupFp4]); free_dev(dev_[kGroupUe]);
      dev_[kGroupFp4] = std::move(new_fp4); dev_[kGroupUe] = std::move(new_ue);
    } else if (!grow_dev(stream, dev_[kGroupKeys], static_cast<size_t>(new_gcap) * 256ULL,
                         static_cast<size_t>(num_complete_groups_) * 256ULL)) {
      return false;
    }
    group_cap_ = new_gcap;
  }
  return true;
}

bool HiSparseKvPool::append_kv_mxfp8(void* stream, int32_t pos0, int32_t num_tokens, const void* d_new_kv_mxfp8) {
  if (!initialized_ || !lowbit_mxfp8_ || pos0 < 0 || num_tokens <= 0 || !d_new_kv_mxfp8) return false;
  const int32_t new_len = pos0 + num_tokens;
  if (!ensure_capacity(stream, new_len)) return false;

  if (loom_cuda_memcpy_d2h(stream, host_[kHostKvMxfp8].data() + static_cast<size_t>(pos0) * row_bytes_mxfp8_,
                           d_new_kv_mxfp8, static_cast<size_t>(num_tokens) * row_bytes_mxfp8_) != 0) {
    return false;
  }
  if (identity_resident_ && new_len <= hot_capacity_) {
    if (loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKvMxfp8].ptr, static_cast<size_t>(pos0) * row_bytes_mxfp8_),
                             d_new_kv_mxfp8, static_cast<size_t>(num_tokens) * row_bytes_mxfp8_) != 0) {
      return false;
    }
    seed_hot_window(pos0, pos0, num_tokens);
    dev_map_dirty_ = true;
  } else if (entered_sparse_mode_ && num_tokens <= 8 && dev_[kHotKvMxfp8].ptr &&
             dev_[kMissSlots].ptr && host_[kHMissSlots].data()) {
    identity_resident_ = false;
    ++lru_step_;
    if (select_coldest_victims(num_tokens, /*skip_current_lru_step=*/false) >= num_tokens) {
      auto* slots_h = reinterpret_cast<int32_t*>(host_[kHMissSlots].data());
      const bool patch_dev = (dev_[kLogicalToSlot].ptr && !dev_map_dirty_ && host_[kHPatchPos].data() &&
                              host_[kHPatchSlot].data() && dev_[kPatchPos].ptr && dev_[kPatchSlot].ptr);
      auto* pp = patch_dev ? reinterpret_cast<int32_t*>(host_[kHPatchPos].data()) : nullptr;
      auto* ps = patch_dev ? reinterpret_cast<int32_t*>(host_[kHPatchSlot].data()) : nullptr;
      const int32_t n_patches = assign_victims_and_patches(num_tokens, nullptr, pos0, slots_h, pp, ps, nullptr);
      if (!hy4_ops_ || loom_cuda_memcpy_h2d(stream, dev_[kMissSlots].ptr, slots_h,
                               static_cast<size_t>(num_tokens) * sizeof(int32_t)) != 0 ||
          hy4_ops_->hisparse_scatter_kv_mxfp8(stream, d_new_kv_mxfp8, static_cast<const int32_t*>(dev_[kMissSlots].ptr), num_tokens, static_cast<int32_t>(row_bytes_mxfp8_), dev_[kHotKvMxfp8].ptr) != 0) {
        return false;
      }
      if (patch_dev && n_patches > 0) {
        apply_slot_map_patches(stream, dev_[kPatchPos], dev_[kPatchSlot], pp, ps, n_patches);
      }
    } else {
      dev_map_dirty_ = true;
    }
  } else if (dev_[kLogicalToSlot].ptr && !dev_map_dirty_) {
    identity_resident_ = false;
    dev_map_dirty_ = true;
  } else if (new_len > hot_capacity_) {
    identity_resident_ = false;
  }
  kv_len_ = std::max(kv_len_, new_len);
  return true;
}

bool HiSparseKvPool::append_kv(void* stream, int32_t pos0, int32_t num_tokens,
                               const void* d_new_kv_c, const void* d_new_k_pe) {
  if (!initialized_ || pos0 < 0 || num_tokens <= 0 || !d_new_kv_c || !d_new_k_pe) return false;
  const int32_t new_len = pos0 + num_tokens;
  if (!ensure_capacity(stream, new_len)) return false;

  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2;
  if (loom_cuda_memcpy_d2h(stream, host_[kHostKvC].data() + static_cast<size_t>(pos0) * kvc_row,
                           d_new_kv_c, static_cast<size_t>(num_tokens) * kvc_row) != 0 ||
      loom_cuda_memcpy_d2h(stream, host_[kHostKPe].data() + static_cast<size_t>(pos0) * kpe_row,
                           d_new_k_pe, static_cast<size_t>(num_tokens) * kpe_row) != 0) {
    return false;
  }
  if (!entered_sparse_mode_ && new_len <= hisparse_threshold_ && new_len <= hot_capacity_) {
    if (loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKvC].ptr, static_cast<size_t>(pos0) * kvc_row),
                             d_new_kv_c, static_cast<size_t>(num_tokens) * kvc_row) != 0 ||
        loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKPe].ptr, static_cast<size_t>(pos0) * kpe_row),
                             d_new_k_pe, static_cast<size_t>(num_tokens) * kpe_row) != 0) {
      return false;
    }
    seed_hot_window(pos0, pos0, num_tokens);
  }
  kv_len_ = std::max(kv_len_, new_len);
  return true;
}

bool HiSparseKvPool::update_indexer_groups(void* stream, int32_t pos0, int32_t num_tokens,
                                           const void* d_tok_keys_bf16, const CompressedIndexerWeightsView& w,
                                           float eps, float rope_theta,
                                           void* d_raw_groups_scratch, void* d_group_pos_scratch,
                                           const int32_t* h_grp_mrope_pos3_opt,
                                           int32_t mrope_s1, int32_t mrope_s2) {
  if (!initialized_ || pos0 < 0 || num_tokens <= 0 || !d_tok_keys_bf16) return false;
  const int32_t R = compress_ratio_;
  const int32_t old_groups = pos0 / R, old_tail = pos0 % R;
  const int32_t new_len = pos0 + num_tokens;
  const int32_t new_groups = new_len / R, new_tail = new_len % R;
  const int32_t n_new_groups = new_groups - old_groups;
  constexpr size_t row_bytes = 256ULL;

  if (dev_[kTailRing].ptr && num_tokens > 0) {
    const int32_t copy_n = std::min<int32_t>(num_tokens, kTailRingCap);
    const int32_t src_off = num_tokens - copy_n;
    if (!copy_tail_ring(stream, /*to_ring=*/true, (pos0 + src_off) % kTailRingCap, copy_n,
                        const_cast<uint8_t*>(cptr_off(d_tok_keys_bf16, static_cast<size_t>(src_off) * row_bytes)))) {
      return false;
    }
  }

  if (n_new_groups > 0) {
    if (!ensure_capacity(stream, new_len) || !d_raw_groups_scratch || !d_group_pos_scratch) return false;
    if (old_tail > 0 && loom_cuda_memcpy_d2d(stream, d_raw_groups_scratch, dev_[kTailKeys].ptr,
                                             static_cast<size_t>(old_tail) * row_bytes) != 0) {
      return false;
    }
    const int32_t take_from_new = n_new_groups * R - old_tail;
    if (take_from_new > 0 &&
        loom_cuda_memcpy_d2d(stream, ptr_off(d_raw_groups_scratch, static_cast<size_t>(old_tail) * row_bytes),
                             d_tok_keys_bf16, static_cast<size_t>(take_from_new) * row_bytes) != 0) {
      return false;
    }

    if (!hy4_ops_) return false;
    int32_t pool_rc = 0;
    if (h_grp_mrope_pos3_opt) {
      if (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_VISION_SIZE ||
          !hy4_ops_->indexer_pool_groups_mrope_bf16 ||
          !hy4_ops_->indexer_pool_groups_mrope_mxfp4) {
        return false;
      }
      if (loom_cuda_memcpy_h2d(stream, d_group_pos_scratch, h_grp_mrope_pos3_opt,
                               static_cast<size_t>(n_new_groups) * 3ULL * sizeof(int32_t)) != 0) {
        return false;
      }
      pool_rc = lowbit_mxfp8_
          ? hy4_ops_->indexer_pool_groups_mrope_mxfp4(
                stream, d_raw_groups_scratch, w.key_val_proj, w.key_gate_proj, w.intra_group_ape, w.key_norm,
                static_cast<const int32_t*>(d_group_pos_scratch), n_new_groups, R, mrope_s1, mrope_s2, eps, rope_theta,
                ptr_off(dev_[kGroupFp4].ptr, static_cast<size_t>(old_groups) * LOOM_IDX_MXFP4_DATA_BYTES),
                ptr_off(dev_[kGroupUe].ptr, static_cast<size_t>(old_groups) * LOOM_IDX_MXFP4_SCALE_BYTES))
          : hy4_ops_->indexer_pool_groups_mrope_bf16(
                stream, d_raw_groups_scratch, w.key_val_proj, w.key_gate_proj, w.intra_group_ape, w.key_norm,
                static_cast<const int32_t*>(d_group_pos_scratch), n_new_groups, R, mrope_s1, mrope_s2, eps, rope_theta,
                ptr_off(dev_[kGroupKeys].ptr, static_cast<size_t>(old_groups) * row_bytes));
    } else {
      const int32_t need_grp = old_groups + n_new_groups;
      if (h_tmp_grp_pos_cap_ < need_grp) {
        if (host_[kHTmpGrpPos].pinned && loom_cuda_stream_sync(stream) != 0) return false;
        const int32_t ncap = std::max<int32_t>(need_grp * 2, 2048);
        if (!alloc_host(host_[kHTmpGrpPos], static_cast<size_t>(ncap) * sizeof(int32_t))) return false;
        auto* h_all = reinterpret_cast<int32_t*>(host_[kHTmpGrpPos].data());
        for (int32_t g = 0; g < ncap; ++g) h_all[g] = g * R;
        h_tmp_grp_pos_cap_ = ncap;
      }
      const auto* h_grp_pos = reinterpret_cast<const int32_t*>(host_[kHTmpGrpPos].data()) + old_groups;
      if (loom_cuda_memcpy_h2d(stream, d_group_pos_scratch, h_grp_pos,
                               static_cast<size_t>(n_new_groups) * sizeof(int32_t)) != 0) {
        return false;
      }
      pool_rc = lowbit_mxfp8_
          ? hy4_ops_->indexer_pool_groups_mxfp4(stream, d_raw_groups_scratch, w.key_val_proj, w.key_gate_proj, w.intra_group_ape, w.key_norm, static_cast<const int32_t*>(d_group_pos_scratch), n_new_groups, R, eps, rope_theta, ptr_off(dev_[kGroupFp4].ptr, static_cast<size_t>(old_groups) * LOOM_IDX_MXFP4_DATA_BYTES), ptr_off(dev_[kGroupUe].ptr, static_cast<size_t>(old_groups) * LOOM_IDX_MXFP4_SCALE_BYTES))
          : hy4_ops_->indexer_pool_groups_bf16(stream, d_raw_groups_scratch, w.key_val_proj, w.key_gate_proj, w.intra_group_ape, w.key_norm, static_cast<const int32_t*>(d_group_pos_scratch), n_new_groups, R, eps, rope_theta, ptr_off(dev_[kGroupKeys].ptr, static_cast<size_t>(old_groups) * row_bytes));
    }
    if (pool_rc != 0) return false;

    if (new_tail > 0 &&
        loom_cuda_memcpy_d2d(stream, dev_[kTailKeys].ptr,
                             cptr_off(d_tok_keys_bf16, static_cast<size_t>(num_tokens - new_tail) * row_bytes),
                             static_cast<size_t>(new_tail) * row_bytes) != 0) {
      return false;
    }
  } else if (num_tokens > 0 &&
             loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kTailKeys].ptr, static_cast<size_t>(old_tail) * row_bytes),
                                  d_tok_keys_bf16, static_cast<size_t>(num_tokens) * row_bytes) != 0) {
    return false;
  }

  num_complete_groups_ = new_groups;
  tail_len_ = new_tail;
  return true;
}

bool HiSparseKvPool::attend_sparse_full_streaming(void* stream, int32_t pos0, int32_t num_q_tokens,
                                                  const void* d_new_kv_c, const void* d_new_k_pe,
                                                  void* d_temp_kv_c, void* d_temp_k_pe,
                                                  const void* q_absorbed_bf16, const void* q_pe_bf16,
                                                  int32_t q_pe_head_stride, int32_t q_pe_token_stride,
                                                  const int32_t* d_topk_logical_dev, const float* sinks_f32,
                                                  int32_t num_heads, float attn_scale, void* out_latent_bf16) {
  if (!initialized_ || num_q_tokens <= 0 || pos0 < 0 || !d_new_kv_c || !d_new_k_pe ||
      !d_temp_kv_c || !d_temp_k_pe || !d_topk_logical_dev) {
    return false;
  }
  const int32_t total_kv = pos0 + num_q_tokens;
  if (total_kv > host_cap_) return false;
  entered_sparse_mode_ = true;

  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2;
  if (pos0 > 0 && (loom_cuda_memcpy_h2d(stream, d_temp_kv_c, host_[kHostKvC].data(),
                                        static_cast<size_t>(pos0) * kvc_row) != 0 ||
                   loom_cuda_memcpy_h2d(stream, d_temp_k_pe, host_[kHostKPe].data(),
                                        static_cast<size_t>(pos0) * kpe_row) != 0)) {
    return false;
  }
  if (loom_cuda_memcpy_d2d(stream, ptr_off(d_temp_kv_c, static_cast<size_t>(pos0) * kvc_row),
                           d_new_kv_c, static_cast<size_t>(num_q_tokens) * kvc_row) != 0 ||
      loom_cuda_memcpy_d2d(stream, ptr_off(d_temp_k_pe, static_cast<size_t>(pos0) * kpe_row),
                           d_new_k_pe, static_cast<size_t>(num_q_tokens) * kpe_row) != 0) {
    return false;
  }
  if (!hy4_ops_) return false;
  return loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = q_absorbed_bf16, .q_pe_bf16 = q_pe_bf16, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = d_temp_kv_c, .k_pe_cache = d_temp_k_pe, .slots_dev = d_topk_logical_dev, .sinks_f32 = sinks_f32, .num_q_tokens = num_q_tokens, .kv_len = topk_width_, .capacity = total_kv, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_latent_bf16}) == 0;
}

bool HiSparseKvPool::attend_sparse_full_streaming_mxfp8(void* stream, int32_t pos0, int32_t num_q_tokens,
                                                        const void* d_new_kv_mxfp8, void* d_temp_kv_mxfp8,
                                                        const void* q_absorbed_bf16, const void* q_pe_bf16,
                                                        int32_t q_pe_head_stride, int32_t q_pe_token_stride,
                                                        const int32_t* d_topk_logical_dev, const float* sinks_f32,
                                                        int32_t num_heads, float attn_scale, void* out_latent_bf16) {
  if (!initialized_ || !lowbit_mxfp8_ || num_q_tokens <= 0 || pos0 < 0 || !d_new_kv_mxfp8 ||
      !d_temp_kv_mxfp8 || !d_topk_logical_dev) {
    return false;
  }
  const int32_t total_kv = pos0 + num_q_tokens;
  if (total_kv > host_cap_) return false;
  entered_sparse_mode_ = true;

  if (pos0 > 0 && loom_cuda_memcpy_h2d(stream, d_temp_kv_mxfp8, host_[kHostKvMxfp8].data(),
                                       static_cast<size_t>(pos0) * row_bytes_mxfp8_) != 0) {
    return false;
  }
  if (loom_cuda_memcpy_d2d(stream, ptr_off(d_temp_kv_mxfp8, static_cast<size_t>(pos0) * row_bytes_mxfp8_),
                           d_new_kv_mxfp8, static_cast<size_t>(num_q_tokens) * row_bytes_mxfp8_) != 0) {
    return false;
  }
  if (!hy4_ops_) return false;
  return loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_mxfp8, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = q_absorbed_bf16, .q_pe_bf16 = q_pe_bf16, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = d_temp_kv_mxfp8, .slots_dev = d_topk_logical_dev, .sinks_f32 = sinks_f32, .num_q_tokens = num_q_tokens, .kv_len = topk_width_, .capacity = total_kv, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_latent_bf16}) == 0;
}

bool HiSparseKvPool::resolve_and_attend_sparse(void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16,
                                               int32_t q_pe_head_stride, int32_t q_pe_token_stride,
                                               const int32_t* d_topk_logical_dev, const float* sinks_f32,
                                               int32_t num_q_tokens, int32_t num_heads, float attn_scale,
                                               void* out_latent_bf16, uint64_t* out_lookups, uint64_t* out_hits,
                                               bool allow_gpu_fastpath) {
  if (!initialized_ || num_q_tokens <= 0) return initialized_;
  if (!hy4_ops_) return false;
  entered_sparse_mode_ = true;
  const size_t total_entries = static_cast<size_t>(num_q_tokens) * static_cast<size_t>(topk_width_);

  auto record_fastpath_hit = [&]() {
    ++fastpath_hits_;
    total_lookups_ += total_entries;
    total_hits_ += total_entries;
    if (out_lookups) *out_lookups = total_entries;
    if (out_hits) *out_hits = total_entries;
  };

  /* Zero-sync identity-resident sparse fast path (kept above ensure_active_slots_capacity). */
  if (is_identity_resident()) {
    if (loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_mxfp8, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = q_absorbed_bf16, .q_pe_bf16 = q_pe_bf16, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = dev_[kHotKvMxfp8].ptr, .slots_dev = d_topk_logical_dev, .sinks_f32 = sinks_f32, .num_q_tokens = num_q_tokens, .kv_len = topk_width_, .capacity = hot_capacity_, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_latent_bf16}) != 0) {
      return false;
    }
    record_fastpath_hit();
    return true;
  }

  if (!ensure_active_slots_capacity(stream, num_q_tokens)) return false;

  bool topk_already_synced = false;
  if (allow_gpu_fastpath && lowbit_mxfp8_ && num_q_tokens <= 8 &&
      dev_[kLogicalToSlot].ptr && h_mapped_miss_cnt_ && d_mapped_miss_cnt_ && ev_map_done_ && kv_len_ > 0) {
    if (!sync_dev_slot_map_if_dirty(stream)) return false;
    if (hy4_ops_->hisparse_map_slots_gpu(stream, d_topk_logical_dev, static_cast<const int32_t*>(dev_[kLogicalToSlot].ptr), static_cast<int32_t>(total_entries), kv_len_, static_cast<int32_t*>(dev_[kActiveSlots].ptr), static_cast<int32_t*>(d_mapped_miss_cnt_)) != 0 ||
        loom_cuda_memcpy_d2h(stream, host_[kHTopkLogical].data(), d_topk_logical_dev,
                             total_entries * sizeof(int32_t)) != 0 ||
        loom_cuda_event_record(ev_map_done_, stream) != 0 ||
        loom_cuda_event_sync(ev_map_done_) != 0) {
      return false;
    }
    if (*h_mapped_miss_cnt_ == 0) {
      if (loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_mxfp8, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = q_absorbed_bf16, .q_pe_bf16 = q_pe_bf16, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = dev_[kHotKvMxfp8].ptr, .slots_dev = static_cast<const int32_t*>(dev_[kActiveSlots].ptr), .sinks_f32 = sinks_f32, .num_q_tokens = num_q_tokens, .kv_len = topk_width_, .capacity = hot_capacity_, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_latent_bf16}) != 0) {
        return false;
      }
      record_fastpath_hit();
      return true;
    }
    ++fastpath_fallbacks_;
    topk_already_synced = true;
  }

  if (!topk_already_synced &&
      (loom_cuda_memcpy_d2h(stream, host_[kHTopkLogical].data(), d_topk_logical_dev,
                            total_entries * sizeof(int32_t)) != 0 ||
       loom_cuda_stream_sync(stream) != 0)) {
    return false;
  }

  const auto* topk_host = reinterpret_cast<const int32_t*>(host_[kHTopkLogical].data());
  auto* active_host = reinterpret_cast<int32_t*>(host_[kHActiveSlots].data());
  uint64_t batch_lookups = 0, batch_hits = 0;
  bool miss_h2d_in_flight = false;

  for (int32_t t_beg = 0; t_beg < num_q_tokens;) {
    next_seen_epoch();
    sub_hit_pos_.clear();
    sub_miss_pos_.clear();

    int32_t t_end = t_beg;
    uint64_t sub_valid_entries = 0;
    while (t_end < num_q_tokens) {
      const int32_t* row = topk_host + static_cast<size_t>(t_end) * topk_width_;
      if (t_end > t_beg) {
        const uint32_t probe_epoch = seen_epoch_ + 1u;
        int32_t added_uniq = 0;
        for (int32_t i = 0; i < topk_width_; ++i) {
          const int32_t p = row[i];
          if (p >= 0 && p < host_cap_) {
            const uint32_t m = h_pos_seen_mark_[static_cast<size_t>(p)];
            if (m != seen_epoch_ && m != probe_epoch) {
              h_pos_seen_mark_[static_cast<size_t>(p)] = probe_epoch;
              ++added_uniq;
            }
          }
        }
        if (static_cast<int32_t>(sub_hit_pos_.size() + sub_miss_pos_.size()) + added_uniq > hot_capacity_ ||
            static_cast<int32_t>(sub_miss_pos_.size()) + added_uniq > miss_cap_) {
          seen_epoch_ = probe_epoch;
          break;
        }
      }
      for (int32_t i = 0; i < topk_width_; ++i) {
        const int32_t p = row[i];
        if (p >= 0 && p < host_cap_) {
          ++sub_valid_entries;
          if (h_pos_seen_mark_[static_cast<size_t>(p)] != seen_epoch_) {
            h_pos_seen_mark_[static_cast<size_t>(p)] = seen_epoch_;
            (h_logical_to_slot_[static_cast<size_t>(p)] >= 0 ? sub_hit_pos_ : sub_miss_pos_).push_back(p);
          }
        }
      }
      ++t_end;
    }
    if (t_end == t_beg) return false;

    const int32_t miss_count = static_cast<int32_t>(sub_miss_pos_.size());
    batch_lookups += sub_valid_entries;
    batch_hits += (sub_valid_entries > static_cast<uint64_t>(miss_count))
                      ? (sub_valid_entries - static_cast<uint64_t>(miss_count)) : 0ULL;
    if (miss_h2d_in_flight && miss_count > 0) {
      if (loom_cuda_stream_sync(stream) != 0) return false;
      miss_h2d_in_flight = false;
    }
    if (!resolve_subbatch_on_host_and_upload_misses(stream)) return false;
    if (miss_count > 0) miss_h2d_in_flight = true;

    const int32_t sub_t = t_end - t_beg;
    for (int32_t t = t_beg; t < t_end; ++t) {
      const int32_t* src_row = topk_host + static_cast<size_t>(t) * topk_width_;
      int32_t* dst_row = active_host + static_cast<size_t>(t) * topk_width_;
      for (int32_t i = 0; i < topk_width_; ++i) {
        const int32_t p = src_row[i];
        dst_row[i] = (p >= 0 && p < host_cap_) ? h_logical_to_slot_[static_cast<size_t>(p)] : -1;
      }
    }
    int32_t* d_slots_sub = static_cast<int32_t*>(dev_[kActiveSlots].ptr) + static_cast<size_t>(t_beg) * topk_width_;
    if (loom_cuda_memcpy_h2d(stream, d_slots_sub, active_host + static_cast<size_t>(t_beg) * topk_width_,
                             static_cast<size_t>(sub_t) * topk_width_ * sizeof(int32_t)) != 0) {
      return false;
    }

    const size_t q_off = static_cast<size_t>(t_beg) * num_heads * kv_lora_rank_ * 2;
    const void* qa_sub = cptr_off(q_absorbed_bf16, q_off);
    const void* qp_sub = cptr_off(q_pe_bf16, static_cast<size_t>(t_beg) * q_pe_token_stride * 2);
    void* out_sub = ptr_off(out_latent_bf16, q_off);
    const int32_t attn_rc = lowbit_mxfp8_
        ? loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_mxfp8, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = qa_sub, .q_pe_bf16 = qp_sub, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = dev_[kHotKvMxfp8].ptr, .slots_dev = d_slots_sub, .sinks_f32 = sinks_f32, .num_q_tokens = sub_t, .kv_len = topk_width_, .capacity = hot_capacity_, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_sub})
        : loom::runtime::call_desc(hy4_ops_->mla_absorbed_sparse_attn_bf16, stream, LoomMlaAttnDesc{.q_absorbed_bf16 = qa_sub, .q_pe_bf16 = qp_sub, .q_pe_head_stride = q_pe_head_stride, .q_pe_token_stride = q_pe_token_stride, .kv_c_cache = dev_[kHotKvC].ptr, .k_pe_cache = dev_[kHotKPe].ptr, .slots_dev = d_slots_sub, .sinks_f32 = sinks_f32, .num_q_tokens = sub_t, .kv_len = topk_width_, .capacity = hot_capacity_, .slots_row_stride = topk_width_, .num_heads = num_heads, .kv_lora_rank = kv_lora_rank_, .qk_rope_dim = qk_rope_dim_, .attn_scale = attn_scale, .out_latent_bf16 = out_sub});
    if (attn_rc != 0) return false;
    t_beg = t_end;
  }

  total_lookups_ += batch_lookups;
  total_hits_ += batch_hits;
  if (out_lookups) *out_lookups = batch_lookups;
  if (out_hits) *out_hits = batch_hits;
  return true;
}

bool HiSparseKvPool::enqueue_topk_d2h_single(void* stream, const int32_t* d_topk_logical_dev) {
  if (!initialized_ || !d_topk_logical_dev || !ensure_active_slots_capacity(stream, 1)) return false;
  return loom_cuda_memcpy_d2h(stream, host_[kHTopkLogical].data(), d_topk_logical_dev,
                              static_cast<size_t>(topk_width_) * sizeof(int32_t)) == 0;
}

bool HiSparseKvPool::finish_resolve_slots_single(void* stream, const int32_t** out_gpu_slots_dev) {
  if (!initialized_ || !out_gpu_slots_dev) return false;
  const auto* topk_host = reinterpret_cast<const int32_t*>(host_[kHTopkLogical].data());
  auto* active_host = reinterpret_cast<int32_t*>(host_[kHActiveSlots].data());

  next_seen_epoch();
  sub_hit_pos_.clear();
  sub_miss_pos_.clear();
  for (int32_t i = 0; i < topk_width_; ++i) {
    const int32_t p = topk_host[i];
    if (p >= 0 && p < host_cap_ && h_pos_seen_mark_[static_cast<size_t>(p)] != seen_epoch_) {
      h_pos_seen_mark_[static_cast<size_t>(p)] = seen_epoch_;
      (h_logical_to_slot_[static_cast<size_t>(p)] >= 0 ? sub_hit_pos_ : sub_miss_pos_).push_back(p);
    }
  }
  if (!resolve_subbatch_on_host_and_upload_misses(stream)) return false;

  for (int32_t i = 0; i < topk_width_; ++i) {
    const int32_t p = topk_host[i];
    active_host[i] = (p >= 0 && p < host_cap_) ? h_logical_to_slot_[static_cast<size_t>(p)] : -1;
  }
  if (loom_cuda_memcpy_h2d(stream, dev_[kActiveSlots].ptr, active_host,
                           static_cast<size_t>(topk_width_) * sizeof(int32_t)) != 0) {
    return false;
  }
  *out_gpu_slots_dev = static_cast<const int32_t*>(dev_[kActiveSlots].ptr);
  return true;
}

bool HiSparseKvPool::resolve_slots_only(void* stream, const int32_t* d_topk_logical_dev,
                                        const int32_t** out_gpu_slots_dev) {
  if (is_identity_resident() && d_topk_logical_dev && out_gpu_slots_dev) {
    *out_gpu_slots_dev = d_topk_logical_dev;
    return true;
  }
  return enqueue_topk_d2h_single(stream, d_topk_logical_dev) &&
         loom_cuda_stream_sync(stream) == 0 &&
         finish_resolve_slots_single(stream, out_gpu_slots_dev);
}

bool HiSparseKvPool::warm_seed_from_topk_dev(void* stream, const int32_t* d_topk_single_row) {
  if (!initialized_ || !lowbit_mxfp8_ || !d_topk_single_row || kv_len_ <= hisparse_threshold_) return true;
  entered_sparse_mode_ = true;
  if (is_identity_resident()) return true;
  const int32_t* dummy_slots = nullptr;
  if (!resolve_slots_only(stream, d_topk_single_row, &dummy_slots)) return false;
  dev_map_dirty_ = true;
  return true;
}

uint32_t HiSparseKvPool::prefetch_topk_logical_async(void* copy_stream, void* done_event,
                                                     const int32_t* h_pred_topk, int32_t num_rows) {
  if (is_identity_resident()) return 0;
  if (!initialized_ || !lowbit_mxfp8_ || !entered_sparse_mode_ || !h_pred_topk || num_rows <= 0 || kv_len_ <= 0 ||
      !dev_[kPrefSlots].ptr || !dev_[kPrefKvMxfp8].ptr || !host_[kHostKvMxfp8].data()) {
    return 0;
  }
  if (!sync_dev_slot_map_if_dirty(copy_stream)) return 0;

  next_seen_epoch();
  sub_hit_pos_.clear();
  sub_miss_pos_.clear();
  const int32_t max_pref = std::min<int32_t>(kPrefetchCap, std::max<int32_t>(1, hot_capacity_ - topk_width_));
  const int32_t total = num_rows * topk_width_;
  for (int32_t i = 0; i < total; ++i) {
    const int32_t p = h_pred_topk[i];
    if (p >= 0 && p < kv_len_ && p < host_cap_ && h_pos_seen_mark_[static_cast<size_t>(p)] != seen_epoch_) {
      h_pos_seen_mark_[static_cast<size_t>(p)] = seen_epoch_;
      if (h_logical_to_slot_[static_cast<size_t>(p)] >= 0) {
        sub_hit_pos_.push_back(p);
      } else if (static_cast<int32_t>(sub_miss_pos_.size()) < max_pref) {
        sub_miss_pos_.push_back(p);
      }
    }
  }

  ++lru_step_;
  for (int32_t p : sub_hit_pos_) {
    const int32_t s = h_logical_to_slot_[static_cast<size_t>(p)];
    if (s >= 0 && s < hot_capacity_) h_slot_last_used_[static_cast<size_t>(s)] = lru_step_;
  }
  const int32_t n_pref = static_cast<int32_t>(sub_miss_pos_.size());
  if (n_pref == 0) return 0;
  const int32_t actual = select_coldest_victims(n_pref, /*skip_current_lru_step=*/true);
  if (actual <= 0) return 0;

  auto* slots_h = reinterpret_cast<int32_t*>(host_[kHPrefSlots].data());
  uint8_t* dst_mx = host_[kHPrefKvMxfp8].data();
  auto* patch_p = reinterpret_cast<int32_t*>(host_[kHPrefPatchPos].data());
  auto* patch_s = reinterpret_cast<int32_t*>(host_[kHPrefPatchSlot].data());
  const int32_t n_patches =
      assign_victims_and_patches(actual, sub_miss_pos_.data(), 0, slots_h, patch_p, patch_s, dst_mx);

  if (!hy4_ops_ || loom_cuda_memcpy_h2d(copy_stream, dev_[kPrefSlots].ptr, slots_h, static_cast<size_t>(actual) * sizeof(int32_t)) != 0 ||
      loom_cuda_memcpy_h2d(copy_stream, dev_[kPrefKvMxfp8].ptr, dst_mx, static_cast<size_t>(actual) * row_bytes_mxfp8_) != 0 ||
      hy4_ops_->hisparse_scatter_kv_mxfp8(copy_stream, dev_[kPrefKvMxfp8].ptr, static_cast<const int32_t*>(dev_[kPrefSlots].ptr), actual, static_cast<int32_t>(row_bytes_mxfp8_), dev_[kHotKvMxfp8].ptr) != 0) {
    dev_map_dirty_ = true;
    return 0;
  }
  if (dev_[kLogicalToSlot].ptr && n_patches > 0) {
    apply_slot_map_patches(copy_stream, dev_[kPrefPatchPos], dev_[kPrefPatchSlot], patch_p, patch_s, n_patches);
  }
  if (done_event) loom_cuda_event_record(done_event, copy_stream);
  loom_cuda_stream_query(copy_stream);
  kv_prefetched_rows_ += static_cast<uint64_t>(actual);
  return static_cast<uint32_t>(actual);
}

bool HiSparseKvPool::rollback_to(void* stream, int32_t commit_len) {
  if (!initialized_) return false;
  if (commit_len < 0) commit_len = 0;
  if (commit_len >= kv_len_) return true;

  invalidate_logical_tail(commit_len);
  const int32_t R = compress_ratio_;
  const int32_t commit_groups = commit_len / R;
  const int32_t commit_tail = commit_len % R;
  if (commit_tail > 0 && dev_[kTailRing].ptr && dev_[kTailKeys].ptr) {
    if (!copy_tail_ring(stream, /*to_ring=*/false, (commit_groups * R) % kTailRingCap,
                        commit_tail, dev_[kTailKeys].ptr)) {
      return false;
    }
  }
  num_complete_groups_ = commit_groups;
  tail_len_ = commit_tail;
  kv_len_ = commit_len;
  dev_map_dirty_ = true;
  return true;
}

bool HiSparseKvPool::compact_tree_rows(void* stream, int32_t base_pos, const int32_t* path_indices,
                                       int32_t accepted_len, int32_t total_tree_len, bool indexer_deferred) {
  if (!initialized_ || base_pos < 0 || !path_indices || accepted_len <= 0 || total_tree_len < accepted_len) {
    return false;
  }
  const bool dense_mirror =
      (lowbit_mxfp8_ ? identity_resident_
                     : (!entered_sparse_mode_ && (base_pos + total_tree_len <= hisparse_threshold_))) &&
      (base_pos + total_tree_len <= hot_capacity_);
  for (int32_t m = 0; m < accepted_len; ++m) {
    const int32_t src_idx = path_indices[m];
    if (src_idx < m || src_idx >= total_tree_len) return false;
    if (src_idx == m) continue;
    const int32_t dst_p = base_pos + m, src_p = base_pos + src_idx;
    if (!dense_mirror && dst_p < static_cast<int32_t>(h_logical_to_slot_.size())) {
      const int32_t old_slot = h_logical_to_slot_[static_cast<size_t>(dst_p)];
      if (old_slot >= 0 && old_slot < hot_capacity_) {
        h_slot_logical_pos_[static_cast<size_t>(old_slot)] = -1;
        h_slot_last_used_[static_cast<size_t>(old_slot)] = 0ULL;
      }
      h_logical_to_slot_[static_cast<size_t>(dst_p)] = -1;
    }
    if (lowbit_mxfp8_) {
      std::memcpy(host_[kHostKvMxfp8].data() + static_cast<size_t>(dst_p) * row_bytes_mxfp8_,
                  host_[kHostKvMxfp8].data() + static_cast<size_t>(src_p) * row_bytes_mxfp8_, row_bytes_mxfp8_);
      if (dense_mirror && dev_[kHotKvMxfp8].ptr &&
          loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKvMxfp8].ptr, static_cast<size_t>(dst_p) * row_bytes_mxfp8_),
                               cptr_off(dev_[kHotKvMxfp8].ptr, static_cast<size_t>(src_p) * row_bytes_mxfp8_),
                               row_bytes_mxfp8_) != 0) {
        return false;
      }
    } else {
      const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2ULL;
      const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2ULL;
      std::memcpy(host_[kHostKvC].data() + static_cast<size_t>(dst_p) * kvc_row,
                  host_[kHostKvC].data() + static_cast<size_t>(src_p) * kvc_row, kvc_row);
      std::memcpy(host_[kHostKPe].data() + static_cast<size_t>(dst_p) * kpe_row,
                  host_[kHostKPe].data() + static_cast<size_t>(src_p) * kpe_row, kpe_row);
      if (dense_mirror && dev_[kHotKvC].ptr && dev_[kHotKPe].ptr &&
          (loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKvC].ptr, static_cast<size_t>(dst_p) * kvc_row),
                                cptr_off(dev_[kHotKvC].ptr, static_cast<size_t>(src_p) * kvc_row), kvc_row) != 0 ||
           loom_cuda_memcpy_d2d(stream, ptr_off(dev_[kHotKPe].ptr, static_cast<size_t>(dst_p) * kpe_row),
                                cptr_off(dev_[kHotKPe].ptr, static_cast<size_t>(src_p) * kpe_row), kpe_row) != 0)) {
        return false;
      }
    }
  }
  const int32_t commit_len = base_pos + accepted_len;
  if (!indexer_deferred) return rollback_to(stream, commit_len);
  invalidate_logical_tail(commit_len);
  kv_len_ = commit_len;
  dev_map_dirty_ = true;
  return true;
}

void HiSparseKvPool::next_seen_epoch() {
  if (seen_epoch_ >= 0xFFFFFFF0u) {
    std::fill(h_pos_seen_mark_.begin(), h_pos_seen_mark_.end(), 0u);
    seen_epoch_ = 1u;
  } else {
    seen_epoch_ += 2u;
  }
}

void HiSparseKvPool::seed_hot_window(int32_t start_p, int32_t slot0, int32_t count) {
  for (int32_t i = 0; i < count; ++i) {
    const int32_t p = start_p + i;
    const int32_t slot = slot0 + i;
    h_logical_to_slot_[static_cast<size_t>(p)] = slot;
    h_slot_logical_pos_[static_cast<size_t>(slot)] = p;
    h_slot_last_used_[static_cast<size_t>(slot)] = lru_step_;
  }
}

void HiSparseKvPool::invalidate_logical_tail(int32_t from_pos) {
  const int32_t lim = std::min<int32_t>(kv_len_, static_cast<int32_t>(h_logical_to_slot_.size()));
  for (int32_t p = from_pos; p < lim; ++p) {
    const int32_t s = h_logical_to_slot_[static_cast<size_t>(p)];
    if (s >= 0 && s < hot_capacity_) {
      h_slot_logical_pos_[static_cast<size_t>(s)] = -1;
      h_slot_last_used_[static_cast<size_t>(s)] = 0ULL;
    }
    h_logical_to_slot_[static_cast<size_t>(p)] = -1;
  }
}

int32_t HiSparseKvPool::select_coldest_victims(int32_t count, bool skip_current_lru_step) {
  victims_.clear();
  for (int32_t s = 0; s < hot_capacity_; ++s) {
    if (skip_current_lru_step && h_slot_last_used_[static_cast<size_t>(s)] == lru_step_) continue;
    victims_.push_back({h_slot_logical_pos_[static_cast<size_t>(s)] >= 0 ? uint8_t{1} : uint8_t{0},
                        h_slot_last_used_[static_cast<size_t>(s)], s});
  }
  const int32_t actual = std::min<int32_t>(count, static_cast<int32_t>(victims_.size()));
  if (actual <= 0) return 0;
  auto cmp = [](const SlotVictim& a, const SlotVictim& b) {
    if (a.occ != b.occ) return a.occ < b.occ;
    if (a.ts != b.ts) return a.ts < b.ts;
    return a.slot < b.slot;
  };
  if (actual < static_cast<int32_t>(victims_.size())) {
    std::partial_sort(victims_.begin(), victims_.begin() + actual, victims_.end(), cmp);
  } else {
    std::sort(victims_.begin(), victims_.end(), cmp);
  }
  return actual;
}

int32_t HiSparseKvPool::assign_victims_and_patches(int32_t count, const int32_t* logical_pos, int32_t pos0_seq,
                                                   int32_t* slots_out, int32_t* patch_p, int32_t* patch_s,
                                                   uint8_t* stage_mxfp8) {
  const uint8_t* src_mx_base = stage_mxfp8 ? host_[kHostKvMxfp8].data() : nullptr;
  int32_t n_patches = 0;
  for (int32_t m = 0; m < count; ++m) {
    const int32_t p = logical_pos ? logical_pos[m] : (pos0_seq + m);
    const int32_t dst_slot = victims_[static_cast<size_t>(m)].slot;
    const int32_t old_p = h_slot_logical_pos_[static_cast<size_t>(dst_slot)];
    if (old_p >= 0 && old_p < static_cast<int32_t>(h_logical_to_slot_.size())) {
      h_logical_to_slot_[static_cast<size_t>(old_p)] = -1;
      if (patch_p) { patch_p[n_patches] = old_p; patch_s[n_patches] = -1; ++n_patches; }
    }
    h_slot_logical_pos_[static_cast<size_t>(dst_slot)] = p;
    h_slot_last_used_[static_cast<size_t>(dst_slot)] = lru_step_;
    h_logical_to_slot_[static_cast<size_t>(p)] = dst_slot;
    if (patch_p) { patch_p[n_patches] = p; patch_s[n_patches] = dst_slot; ++n_patches; }
    slots_out[m] = dst_slot;
    if (stage_mxfp8) {
      std::memcpy(stage_mxfp8 + static_cast<size_t>(m) * row_bytes_mxfp8_,
                  src_mx_base + static_cast<size_t>(p) * row_bytes_mxfp8_, row_bytes_mxfp8_);
    }
  }
  return n_patches;
}

bool HiSparseKvPool::apply_slot_map_patches(void* stream, DevSpan& d_pos, DevSpan& d_slot,
                                            const int32_t* h_pos, const int32_t* h_slot, int32_t n_patches) {
  const size_t bytes = static_cast<size_t>(n_patches) * sizeof(int32_t);
  if (!hy4_ops_ || loom_cuda_memcpy_h2d(stream, d_pos.ptr, h_pos, bytes) != 0 ||
      loom_cuda_memcpy_h2d(stream, d_slot.ptr, h_slot, bytes) != 0 ||
      hy4_ops_->hisparse_update_slot_map_gpu(stream, static_cast<int32_t*>(dev_[kLogicalToSlot].ptr), static_cast<const int32_t*>(d_pos.ptr), static_cast<const int32_t*>(d_slot.ptr), n_patches, host_cap_) != 0) {
    dev_map_dirty_ = true;
    return false;
  }
  return true;
}

bool HiSparseKvPool::copy_tail_ring(void* stream, bool to_ring, int32_t ring_start, int32_t count, void* linear_buf) {
  constexpr size_t row_bytes = 256ULL;
  const int32_t first_chunk = std::min<int32_t>(count, kTailRingCap - ring_start);
  const int32_t second_chunk = count - first_chunk;
  void* ring_off = ptr_off(dev_[kTailRing].ptr, static_cast<size_t>(ring_start) * row_bytes);
  void* lin_off = ptr_off(linear_buf, static_cast<size_t>(first_chunk) * row_bytes);
  if (loom_cuda_memcpy_d2d(stream, to_ring ? ring_off : linear_buf, to_ring ? linear_buf : ring_off,
                           static_cast<size_t>(first_chunk) * row_bytes) != 0) {
    return false;
  }
  if (second_chunk > 0 &&
      loom_cuda_memcpy_d2d(stream, to_ring ? dev_[kTailRing].ptr : lin_off,
                           to_ring ? lin_off : dev_[kTailRing].ptr,
                           static_cast<size_t>(second_chunk) * row_bytes) != 0) {
    return false;
  }
  return true;
}

bool HiSparseKvPool::ensure_active_slots_capacity(void* stream, int32_t needed_q) {
  if (needed_q <= active_slots_q_cap_) return true;
  if (dev_[kActiveSlots].ptr && loom_cuda_stream_sync(stream) != 0) return false;
  const int32_t new_q = std::max<int32_t>(needed_q, std::max<int32_t>(8, active_slots_q_cap_ * 2));
  const size_t bytes = static_cast<size_t>(new_q) * static_cast<size_t>(topk_width_) * sizeof(int32_t);
  DevSpan new_dev{};
  if (!alloc_dev(new_dev, bytes)) return false;
  HostBuf new_topk{}, new_act{};
  if (!alloc_host(new_topk, bytes) || !alloc_host(new_act, bytes)) {
    free_dev(new_dev); free_host(new_topk); free_host(new_act); return false;
  }
  free_dev(dev_[kActiveSlots]); dev_[kActiveSlots] = std::move(new_dev);
  free_host(host_[kHTopkLogical]); free_host(host_[kHActiveSlots]);
  host_[kHTopkLogical] = std::move(new_topk); host_[kHActiveSlots] = std::move(new_act);
  active_slots_q_cap_ = new_q;
  return true;
}

bool HiSparseKvPool::sync_dev_slot_map_if_dirty(void* stream) {
  if (!dev_map_dirty_ || !dev_[kLogicalToSlot].ptr || kv_len_ <= 0) return true;
  const int32_t n = std::min<int32_t>(kv_len_, static_cast<int32_t>(h_logical_to_slot_.size()));
  if (n > 0 && loom_cuda_memcpy_h2d(stream, dev_[kLogicalToSlot].ptr, h_logical_to_slot_.data(),
                                    static_cast<size_t>(n) * sizeof(int32_t)) != 0) {
    return false;
  }
  dev_map_dirty_ = false;
  return true;
}

bool HiSparseKvPool::resolve_subbatch_on_host_and_upload_misses(void* stream) {
  ++lru_step_;
  for (int32_t p : sub_hit_pos_) {
    const int32_t s = h_logical_to_slot_[static_cast<size_t>(p)];
    if (s >= 0 && s < hot_capacity_) h_slot_last_used_[static_cast<size_t>(s)] = lru_step_;
  }
  const int32_t miss_count = static_cast<int32_t>(sub_miss_pos_.size());
  if (miss_count == 0) return true;
  if (select_coldest_victims(miss_count, /*skip_current_lru_step=*/true) < miss_count) return false;

  auto* miss_slots_h = reinterpret_cast<int32_t*>(host_[kHMissSlots].data());
  if (!hy4_ops_) return false;
  if (lowbit_mxfp8_) {
    uint8_t* dst_mx = host_[kHMissKvMxfp8].data();
    const bool patch_dev = (dev_[kLogicalToSlot].ptr && !dev_map_dirty_ && host_[kHPatchPos].data() &&
                            host_[kHPatchSlot].data() && dev_[kPatchPos].ptr && dev_[kPatchSlot].ptr);
    auto* pp = patch_dev ? reinterpret_cast<int32_t*>(host_[kHPatchPos].data()) : nullptr;
    auto* ps = patch_dev ? reinterpret_cast<int32_t*>(host_[kHPatchSlot].data()) : nullptr;
    const int32_t n_patches =
        assign_victims_and_patches(miss_count, sub_miss_pos_.data(), 0, miss_slots_h, pp, ps, dst_mx);
    if (loom_cuda_memcpy_h2d(stream, dev_[kMissSlots].ptr, miss_slots_h,
                             static_cast<size_t>(miss_count) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream, dev_[kMissKvMxfp8].ptr, dst_mx,
                             static_cast<size_t>(miss_count) * row_bytes_mxfp8_) != 0 ||
        hy4_ops_->hisparse_scatter_kv_mxfp8(stream, dev_[kMissKvMxfp8].ptr, static_cast<const int32_t*>(dev_[kMissSlots].ptr), miss_count, static_cast<int32_t>(row_bytes_mxfp8_), dev_[kHotKvMxfp8].ptr) != 0) {
      return false;
    }
    if (patch_dev && n_patches > 0) {
      apply_slot_map_patches(stream, dev_[kPatchPos], dev_[kPatchSlot], pp, ps, n_patches);
    }
    return true;
  }

  const size_t kvc_row = static_cast<size_t>(kv_lora_rank_) * 2;
  const size_t kpe_row = static_cast<size_t>(qk_rope_dim_) * 2;
  uint8_t* dst_kvc = host_[kHMissKvC].data();
  uint8_t* dst_kpe = host_[kHMissKPe].data();
  assign_victims_and_patches(miss_count, sub_miss_pos_.data(), 0, miss_slots_h, nullptr, nullptr, nullptr);
  for (int32_t m = 0; m < miss_count; ++m) {
    const int32_t p = sub_miss_pos_[static_cast<size_t>(m)];
    std::memcpy(dst_kvc + static_cast<size_t>(m) * kvc_row,
                host_[kHostKvC].data() + static_cast<size_t>(p) * kvc_row, kvc_row);
    std::memcpy(dst_kpe + static_cast<size_t>(m) * kpe_row,
                host_[kHostKPe].data() + static_cast<size_t>(p) * kpe_row, kpe_row);
  }
  return loom_cuda_memcpy_h2d(stream, dev_[kMissSlots].ptr, miss_slots_h,
                              static_cast<size_t>(miss_count) * sizeof(int32_t)) == 0 &&
         loom_cuda_memcpy_h2d(stream, dev_[kMissKvC].ptr, dst_kvc, static_cast<size_t>(miss_count) * kvc_row) == 0 &&
         loom_cuda_memcpy_h2d(stream, dev_[kMissKPe].ptr, dst_kpe, static_cast<size_t>(miss_count) * kpe_row) == 0 &&
         hy4_ops_->hisparse_scatter_kv(stream, dev_[kMissKvC].ptr, dev_[kMissKPe].ptr, static_cast<const int32_t*>(dev_[kMissSlots].ptr), miss_count, kv_lora_rank_, qk_rope_dim_, dev_[kHotKvC].ptr, dev_[kHotKPe].ptr) == 0;
}

bool HiSparseKvPool::alloc_dev(DevSpan& span, size_t bytes) {
  if (bytes == 0) return true;
  if (dev_alloc_limit_bytes_ > 0 && bytes > dev_alloc_limit_bytes_) {
    span.ptr = nullptr;
    span.bytes = 0;
    return false;
  }
  if (loom_cuda_malloc(&span.ptr, bytes) != 0) { span.ptr = nullptr; span.bytes = 0; return false; }
  span.bytes = bytes;
  if (vram_tracker_) *vram_tracker_ += bytes;
  return true;
}

void HiSparseKvPool::free_dev(DevSpan& span) {
  if (span.ptr) {
    loom_cuda_free(span.ptr);
    if (vram_tracker_ && *vram_tracker_ >= span.bytes) *vram_tracker_ -= span.bytes;
    span.ptr = nullptr;
    span.bytes = 0;
  }
}

bool HiSparseKvPool::grow_dev(void* stream, DevSpan& span, size_t new_bytes, size_t copy_bytes, bool sync_existing) {
  DevSpan next{};
  if (!alloc_dev(next, new_bytes)) return false;
  if (span.ptr && (copy_bytes > 0 || sync_existing)) {
    if ((copy_bytes > 0 && loom_cuda_memcpy_d2d(stream, next.ptr, span.ptr, copy_bytes) != 0) ||
        loom_cuda_stream_sync(stream) != 0) {
      free_dev(next);
      return false;
    }
  }
  free_dev(span);
  span = std::move(next);
  return true;
}

bool HiSparseKvPool::alloc_host(HostBuf& b, size_t bytes) {
  free_host(b);
  if (bytes == 0) return true;
  if (loom_cuda_host_alloc(&b.pinned, bytes) == 0 && b.pinned) return true;
  b.pinned = nullptr;
  b.fallback.resize(bytes);
  return true;
}

void HiSparseKvPool::free_host(HostBuf& b) {
  if (b.pinned) { loom_cuda_host_free(b.pinned); b.pinned = nullptr; }
  b.fallback.clear();
}

void HiSparseKvPool::move_from(HiSparseKvPool& o) noexcept {
  initialized_ = std::exchange(o.initialized_, false);
  hy4_ops_ = std::exchange(o.hy4_ops_, nullptr);
  lowbit_mxfp8_ = std::exchange(o.lowbit_mxfp8_, false);
  row_bytes_mxfp8_ = std::exchange(o.row_bytes_mxfp8_, 0);
  entered_sparse_mode_ = o.entered_sparse_mode_;
  identity_resident_ = o.identity_resident_;
  kv_lora_rank_ = o.kv_lora_rank_;
  qk_rope_dim_ = o.qk_rope_dim_;
  hot_capacity_ = o.hot_capacity_;
  miss_cap_ = o.miss_cap_;
  hisparse_threshold_ = o.hisparse_threshold_;
  compress_ratio_ = o.compress_ratio_;
  group_budget_ = o.group_budget_;
  topk_width_ = o.topk_width_;
  vram_tracker_ = o.vram_tracker_;
  host_kv_tracker_ = o.host_kv_tracker_;
  host_cap_ = o.host_cap_;
  active_slots_q_cap_ = o.active_slots_q_cap_;
  group_cap_ = o.group_cap_;
  kv_len_ = o.kv_len_;
  num_complete_groups_ = o.num_complete_groups_;
  tail_len_ = o.tail_len_;
  lru_step_ = o.lru_step_;
  host_kv_bytes_ = std::exchange(o.host_kv_bytes_, 0);
  for (int i = 0; i < kNumDev; ++i) dev_[i] = std::move(o.dev_[i]);
  for (int i = 0; i < kNumHost; ++i) host_[i] = std::move(o.host_[i]);
  h_mapped_miss_cnt_ = std::exchange(o.h_mapped_miss_cnt_, nullptr);
  d_mapped_miss_cnt_ = std::exchange(o.d_mapped_miss_cnt_, nullptr);
  ev_map_done_ = std::exchange(o.ev_map_done_, nullptr);
  dev_map_dirty_ = o.dev_map_dirty_;
  h_tmp_grp_pos_cap_ = std::exchange(o.h_tmp_grp_pos_cap_, 0);
  h_logical_to_slot_ = std::move(o.h_logical_to_slot_);
  h_slot_last_used_ = std::move(o.h_slot_last_used_);
  h_slot_logical_pos_ = std::move(o.h_slot_logical_pos_);
  h_pos_seen_mark_ = std::move(o.h_pos_seen_mark_);
  seen_epoch_ = o.seen_epoch_;
  sub_hit_pos_ = std::move(o.sub_hit_pos_);
  sub_miss_pos_ = std::move(o.sub_miss_pos_);
  victims_ = std::move(o.victims_);
  total_lookups_ = o.total_lookups_;
  total_hits_ = o.total_hits_;
  fastpath_hits_ = o.fastpath_hits_;
  fastpath_fallbacks_ = o.fastpath_fallbacks_;
  kv_prefetched_rows_ = o.kv_prefetched_rows_;
}

}  // namespace loom::blocks
