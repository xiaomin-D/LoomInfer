#ifndef LOOM_HISPARSE_KV_POOL_HPP
#define LOOM_HISPARSE_KV_POOL_HPP

#include "loom_device_ops.h"
#include "loom_ext_hy4.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace loom::blocks {

struct CompressedIndexerWeightsView {
  const void* token_key_proj = nullptr;    /* BF16 [128, hidden_size] */
  const void* token_key_norm = nullptr;    /* BF16 [128] */
  const float* key_val_proj = nullptr;     /* F32 [128, 128] */
  const float* key_gate_proj = nullptr;    /* F32 [128, 128] */
  const float* intra_group_ape = nullptr;  /* F32 [ratio, 128] */
  const void* key_norm = nullptr;          /* BF16 [128] */
  const void* query_proj = nullptr;        /* BF16 [num_heads * 128, q_lora_rank] */
  const void* head_weight_proj = nullptr;  /* BF16 [num_heads, hidden_size] */
  int32_t num_heads = 16;
  int32_t head_dim = 128;
  int32_t ratio = 4;
};

/*
 * HiSparse Long-Context KV Pool + Compressed Indexer State (Pure C++20, zero CUDA headers).
 *
 * One instance per DSA layer per sequence:
 *   - Authoritative full compressed KV lives in Host Pinned RAM (both legacy BF16 and OCP MXFP8, strictly >= FP8).
 *   - Fixed O(1) GPU Hot KV Buffer managed via zero-sync identity residency (up to hot_capacity)
 *     and L1-resident Host-Mirrored Batched O(1) LRU beyond hot_capacity.
 *   - Supports transactional speculative rollback, non-linear tree compaction, prefix capture/restore,
 *     single-sync GPU slot-map fast-path, and 1-layer-ahead async MXFP8 KV prefetch.
 */
class HiSparseKvPool {
 public:
  HiSparseKvPool() = default;
  ~HiSparseKvPool() { reset(); }

  HiSparseKvPool(const HiSparseKvPool&) = delete;
  HiSparseKvPool& operator=(const HiSparseKvPool&) = delete;
  HiSparseKvPool(HiSparseKvPool&& o) noexcept { move_from(o); }
  HiSparseKvPool& operator=(HiSparseKvPool&& o) noexcept {
    if (this != &o) {
      reset();
      move_from(o);
    }
    return *this;
  }

  bool init(int32_t kv_lora_rank,
            int32_t qk_rope_dim,
            int32_t hot_capacity,
            int32_t hisparse_threshold,
            int32_t compress_ratio,
            int32_t group_budget,
            uint64_t* vram_tracker = nullptr,
            uint64_t* host_kv_tracker = nullptr,
            bool lowbit_mxfp8 = false);

  bool reset_sequence_state(void* stream);
  void reset();
  bool ensure_capacity(void* stream, int32_t needed_tokens);
  int32_t host_cap() const { return host_cap_; }
  int32_t group_cap() const { return group_cap_; }
  void set_dev_alloc_limit_for_test(size_t max_bytes) { dev_alloc_limit_bytes_ = max_bytes; }
  /* Stepped 1M-safe capacity growth: doubles up to 64K tokens (16K groups), then steps linearly
   * (+32K tokens / +8K groups) so crossing 525K or 1M never doubles into a 2M OOM explosion! */
  static int32_t next_token_cap(int32_t cur_cap, int32_t needed_tokens) {
    if (needed_tokens <= cur_cap) return cur_cap;
    const int32_t grown = (cur_cap >= 65536) ? (cur_cap + 32768) : std::max<int32_t>(256, cur_cap * 2);
    return std::max<int32_t>(needed_tokens, grown);
  }
  static int32_t next_group_cap(int32_t cur_gcap, int32_t needed_groups) {
    if (needed_groups <= cur_gcap) return cur_gcap;
    const int32_t grown = (cur_gcap >= 16384) ? (cur_gcap + 8192) : std::max<int32_t>(64, cur_gcap * 2);
    return std::max<int32_t>(needed_groups, grown);
  }

  /* Prefix cache capture / restore (legacy BF16 + low-bit MXFP8/MXFP4) */
  bool capture_prefix_block(void* stream,
                            int32_t block_idx,
                            int32_t block_tokens,
                            void* dst_kvc,
                            void* dst_kpe,
                            void* dst_grp_keys) const;

  bool capture_prefix_range(void* stream,
                            int32_t first_block_idx,
                            int32_t num_blocks,
                            int32_t block_tokens,
                            void* dst_gk_contiguous) const;

  void copy_host_kv_block(int32_t block_idx, int32_t block_tokens, void* dst_kvc, void* dst_kpe) const;

  bool capture_prefix_range_lowbit(void* stream,
                                   int32_t first_block_idx,
                                   int32_t num_blocks,
                                   int32_t block_tokens,
                                   void* dst_gk_fp4_contig,
                                   void* dst_gk_ue_contig) const;

  void copy_host_kv_block_mxfp8(int32_t block_idx, int32_t block_tokens, void* dst_mxfp8) const;

  bool restore_prefix_blocks_lowbit(void* stream,
                                    const std::vector<const uint8_t*>& mxfp8_blocks,
                                    const std::vector<const uint8_t*>& gk_fp4_blocks,
                                    const std::vector<const uint8_t*>& gk_ue_blocks,
                                    int32_t block_tokens);

  bool restore_prefix_blocks(void* stream,
                             const std::vector<const uint8_t*>& kvc_blocks,
                             const std::vector<const uint8_t*>& kpe_blocks,
                             const std::vector<const uint8_t*>& gk_blocks,
                             int32_t block_tokens);

  /* KV append + Compressed Indexer group pooling */
  bool append_kv_mxfp8(void* stream, int32_t pos0, int32_t num_tokens, const void* d_new_kv_mxfp8);
  bool append_kv(void* stream, int32_t pos0, int32_t num_tokens, const void* d_new_kv_c, const void* d_new_k_pe);

  bool update_indexer_groups(void* stream,
                             int32_t pos0,
                             int32_t num_tokens,
                             const void* d_tok_keys_bf16,
                             const CompressedIndexerWeightsView& w,
                             float eps,
                             float rope_theta,
                             void* d_raw_groups_scratch,
                             void* d_group_pos_scratch,
                             const int32_t* h_grp_mrope_pos3_opt = nullptr,
                             int32_t mrope_s1 = 0,
                             int32_t mrope_s2 = 0);

  /* Sparse MLA attention (streaming prefill + batched LRU / zero-sync identity decode) */
  bool attend_sparse_full_streaming(void* stream,
                                    int32_t pos0,
                                    int32_t num_q_tokens,
                                    const void* d_new_kv_c,
                                    const void* d_new_k_pe,
                                    void* d_temp_kv_c,
                                    void* d_temp_k_pe,
                                    const void* q_absorbed_bf16,
                                    const void* q_pe_bf16,
                                    int32_t q_pe_head_stride,
                                    int32_t q_pe_token_stride,
                                    const int32_t* d_topk_logical_dev,
                                    const float* sinks_f32,
                                    int32_t num_heads,
                                    float attn_scale,
                                    void* out_latent_bf16);

  bool attend_sparse_full_streaming_mxfp8(void* stream,
                                          int32_t pos0,
                                          int32_t num_q_tokens,
                                          const void* d_new_kv_mxfp8,
                                          void* d_temp_kv_mxfp8,
                                          const void* q_absorbed_bf16,
                                          const void* q_pe_bf16,
                                          int32_t q_pe_head_stride,
                                          int32_t q_pe_token_stride,
                                          const int32_t* d_topk_logical_dev,
                                          const float* sinks_f32,
                                          int32_t num_heads,
                                          float attn_scale,
                                          void* out_latent_bf16);

  bool resolve_and_attend_sparse(void* stream,
                                 const void* q_absorbed_bf16,
                                 const void* q_pe_bf16,
                                 int32_t q_pe_head_stride,
                                 int32_t q_pe_token_stride,
                                 const int32_t* d_topk_logical_dev,
                                 const float* sinks_f32,
                                 int32_t num_q_tokens,
                                 int32_t num_heads,
                                 float attn_scale,
                                 void* out_latent_bf16,
                                 uint64_t* out_lookups = nullptr,
                                 uint64_t* out_hits = nullptr,
                                 bool allow_gpu_fastpath = true);

  /* Single-row slot resolution (DFly2 drafter), warm-seeding, and 1LA async KV prefetch */
  bool enqueue_topk_d2h_single(void* stream, const int32_t* d_topk_logical_dev);
  bool finish_resolve_slots_single(void* stream, const int32_t** out_gpu_slots_dev);
  bool resolve_slots_only(void* stream, const int32_t* d_topk_logical_dev, const int32_t** out_gpu_slots_dev);
  bool warm_seed_from_topk_dev(void* stream, const int32_t* d_topk_single_row);
  uint32_t prefetch_topk_logical_async(void* copy_stream,
                                       void* done_event,
                                       const int32_t* h_pred_topk,
                                       int32_t num_rows);

  /* Transactional speculative rollback & tree compaction */
  bool rollback_to(void* stream, int32_t commit_len);
  bool compact_tree_rows(void* stream,
                         int32_t base_pos,
                         const int32_t* path_indices,
                         int32_t accepted_len,
                         int32_t total_tree_len,
                         bool indexer_deferred = false);

  bool initialized() const { return initialized_; }
  bool lowbit_mode() const { return lowbit_mxfp8_; }
  size_t mxfp8_row_bytes() const { return row_bytes_mxfp8_; }
  bool entered_sparse_mode() const { return entered_sparse_mode_; }
  bool is_identity_resident() const { return identity_resident_ && lowbit_mxfp8_ && (kv_len_ <= hot_capacity_); }
  bool should_use_sparse(int32_t new_kv_len) const {
    return entered_sparse_mode_ || (new_kv_len > hisparse_threshold_);
  }
  int32_t tail_len() const { return tail_len_; }
  int32_t kv_len() const { return kv_len_; }
  int32_t hot_capacity() const { return hot_capacity_; }
  int32_t hisparse_threshold() const { return hisparse_threshold_; }
  int32_t compress_ratio() const { return compress_ratio_; }
  int32_t group_budget() const { return group_budget_; }
  int32_t topk_width() const { return topk_width_; }
  int32_t num_complete_groups() const { return num_complete_groups_; }
  const void* hot_kv_c_dev() const { return dev_[kHotKvC].ptr; }
  const void* hot_k_pe_dev() const { return dev_[kHotKPe].ptr; }
  const void* hot_kv_mxfp8_dev() const { return dev_[kHotKvMxfp8].ptr; }
  const void* group_keys_dev() const { return dev_[kGroupKeys].ptr; }
  const void* group_keys_fp4_dev() const { return dev_[kGroupFp4].ptr; }
  const void* group_keys_ue8m0_dev() const { return dev_[kGroupUe].ptr; }
  uint64_t host_kv_bytes() const { return host_kv_bytes_; }
  uint64_t gpu_hot_kv_bytes() const {
    return lowbit_mxfp8_ ? dev_[kHotKvMxfp8].bytes : (dev_[kHotKvC].bytes + dev_[kHotKPe].bytes);
  }
  uint64_t total_lookups() const { return total_lookups_; }
  uint64_t total_hits() const { return total_hits_; }
  uint64_t fastpath_hits() const { return fastpath_hits_; }
  uint64_t fastpath_fallbacks() const { return fastpath_fallbacks_; }
  uint64_t kv_prefetched_rows() const { return kv_prefetched_rows_; }
  double hit_rate() const {
    return (total_lookups_ > 0) ? (static_cast<double>(total_hits_) / static_cast<double>(total_lookups_)) : 0.0;
  }

 private:
  struct DevSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevSpan() = default;
    DevSpan(const DevSpan&) = delete;
    DevSpan& operator=(const DevSpan&) = delete;
    DevSpan(DevSpan&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DevSpan& operator=(DevSpan&& o) noexcept {
      if (this != &o) { ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
      return *this;
    }
  };

  struct HostBuf {
    void* pinned = nullptr;
    std::vector<uint8_t> fallback;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    HostBuf(HostBuf&& o) noexcept : pinned(o.pinned), fallback(std::move(o.fallback)) { o.pinned = nullptr; }
    HostBuf& operator=(HostBuf&& o) noexcept {
      if (this != &o) { pinned = o.pinned; fallback = std::move(o.fallback); o.pinned = nullptr; }
      return *this;
    }
    uint8_t* data() { return pinned ? static_cast<uint8_t*>(pinned) : fallback.data(); }
    const uint8_t* data() const { return pinned ? static_cast<const uint8_t*>(pinned) : fallback.data(); }
  };

  enum DevId : int {
    kHotKvC, kHotKPe, kHotKvMxfp8, kActiveSlots, kMissSlots, kMissKvC, kMissKPe, kMissKvMxfp8,
    kTailKeys, kTailRing, kGroupKeys, kGroupFp4, kGroupUe, kLogicalToSlot,
    kPatchPos, kPatchSlot, kPrefSlots, kPrefKvMxfp8, kPrefPatchPos, kPrefPatchSlot, kNumDev
  };
  enum HostId : int {
    kHostKvC, kHostKPe, kHostKvMxfp8, kHTopkLogical, kHActiveSlots, kHMissSlots,
    kHMissKvC, kHMissKPe, kHMissKvMxfp8, kHPatchPos, kHPatchSlot,
    kHPrefSlots, kHPrefKvMxfp8, kHPrefPatchPos, kHPrefPatchSlot, kHTmpGrpPos, kNumHost
  };

  struct SlotVictim {
    uint8_t occ = 0;
    uint64_t ts = 0;
    int32_t slot = -1;
  };

  void next_seen_epoch();
  void seed_hot_window(int32_t start_p, int32_t slot0, int32_t count);
  void invalidate_logical_tail(int32_t from_pos);
  int32_t select_coldest_victims(int32_t count, bool skip_current_lru_step);
  int32_t assign_victims_and_patches(int32_t count, const int32_t* logical_pos, int32_t pos0_seq,
                                     int32_t* slots_out, int32_t* patch_p, int32_t* patch_s,
                                     uint8_t* stage_mxfp8);
  bool apply_slot_map_patches(void* stream, DevSpan& d_pos, DevSpan& d_slot,
                              const int32_t* h_pos, const int32_t* h_slot, int32_t n_patches);
  bool copy_tail_ring(void* stream, bool to_ring, int32_t ring_start, int32_t count, void* linear_buf);
  bool ensure_active_slots_capacity(void* stream, int32_t needed_q);
  bool sync_dev_slot_map_if_dirty(void* stream);
  bool resolve_subbatch_on_host_and_upload_misses(void* stream);

  bool alloc_dev(DevSpan& span, size_t bytes);
  void free_dev(DevSpan& span);
  bool grow_dev(void* stream, DevSpan& span, size_t new_bytes, size_t copy_bytes, bool sync_existing = false);
  static bool alloc_host(HostBuf& b, size_t bytes);
  static void free_host(HostBuf& b);
  void move_from(HiSparseKvPool& o) noexcept;

  static constexpr int32_t kTailRingCap = 32;
  static constexpr int32_t kPrefetchCap = 512;

  bool initialized_ = false;
  bool lowbit_mxfp8_ = false;
  size_t row_bytes_mxfp8_ = 0;
  bool entered_sparse_mode_ = false;
  bool identity_resident_ = true;
  int32_t kv_lora_rank_ = 512;
  int32_t qk_rope_dim_ = 64;
  int32_t hot_capacity_ = 3072;
  int32_t miss_cap_ = 3072;
  int32_t hisparse_threshold_ = 2048;
  int32_t compress_ratio_ = 4;
  int32_t group_budget_ = 511;
  int32_t topk_width_ = 2048;
  uint64_t* vram_tracker_ = nullptr;
  uint64_t* host_kv_tracker_ = nullptr;
  size_t dev_alloc_limit_bytes_ = 0;

  int32_t host_cap_ = 0;
  int32_t active_slots_q_cap_ = 0;
  int32_t group_cap_ = 0;
  int32_t kv_len_ = 0;
  int32_t num_complete_groups_ = 0;
  int32_t tail_len_ = 0;
  uint64_t lru_step_ = 1;
  uint64_t host_kv_bytes_ = 0;

  DevSpan dev_[kNumDev]{};
  HostBuf host_[kNumHost]{};
  int32_t* h_mapped_miss_cnt_ = nullptr;
  void* d_mapped_miss_cnt_ = nullptr;
  void* ev_map_done_ = nullptr;
  bool dev_map_dirty_ = true;
  int32_t h_tmp_grp_pos_cap_ = 0;

  std::vector<int32_t> h_logical_to_slot_;
  std::vector<uint64_t> h_slot_last_used_;
  std::vector<int32_t> h_slot_logical_pos_;
  std::vector<uint32_t> h_pos_seen_mark_;
  uint32_t seen_epoch_ = 1;
  std::vector<int32_t> sub_hit_pos_;
  std::vector<int32_t> sub_miss_pos_;
  std::vector<SlotVictim> victims_;

  uint64_t total_lookups_ = 0;
  uint64_t total_hits_ = 0;
  uint64_t fastpath_hits_ = 0;
  uint64_t fastpath_fallbacks_ = 0;
  uint64_t kv_prefetched_rows_ = 0;
  const LoomExtHy4Ops* hy4_ops_ = nullptr;
};

}  // namespace loom::blocks

#endif /* LOOM_HISPARSE_KV_POOL_HPP */
