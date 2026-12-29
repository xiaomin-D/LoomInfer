#ifndef LOOM_GPU_EXPERT_CACHE_HPP
#define LOOM_GPU_EXPERT_CACHE_HPP

#include "execution/workspace.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom_device_ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace loom::blocks {

struct GpuExpertView {
  const void* gate_w = nullptr;
  const void* gate_sf = nullptr;
  float gate_scale_2 = 1.0f;
  float gate_input_scale = 1.0f;

  const void* up_w = nullptr;
  const void* up_sf = nullptr;
  float up_scale_2 = 1.0f;
  float up_input_scale = 1.0f;

  const void* down_w = nullptr;
  const void* down_sf = nullptr;
  float down_scale_2 = 1.0f;
  float down_input_scale = 1.0f;

  int32_t slot_id = -1;

  constexpr bool valid() const noexcept {
    return gate_w != nullptr && up_w != nullptr && down_w != nullptr;
  }
};

/*
 * Elastic Global Marginal-Gain VRAM Hot Expert Cache (Pure C++20, zero CUDA headers).
 *
 * Manages an elastic 16-slot-chunk VRAM pool shared across ALL MoE layers with non-uniform global
 * Recency-LFU competition, between-step async Copy-Engine promotion, zero-thrash 1LA transient
 * lookahead scratch, and double-buffered Path B prefill staging.
 */
class GpuExpertCache {
 public:
  GpuExpertCache() = default;
  ~GpuExpertCache() { reset(); }

  GpuExpertCache(const GpuExpertCache&) = delete;
  GpuExpertCache& operator=(const GpuExpertCache&) = delete;

  static constexpr uint32_t kSlotsPerChunk = 16u;      /* ~60.6 MiB per elastic L1 chunk on Hy4-Flash */
  static constexpr uint32_t kSlotsPerChunkLarge = 4u;  /* ~71.7 MiB per elastic L1 chunk on DSV4.1 MXFP4 */
  static constexpr uint32_t slots_per_chunk_for_bytes(uint64_t slot_bytes) {
    return (slot_bytes >= (12ULL << 20)) ? kSlotsPerChunkLarge : kSlotsPerChunk;
  }
  /* Compute exact 256B-aligned per-slot GPU VRAM size matching GpuExpertCache::init(); returns 0 on invalid args. */
  static uint64_t compute_slot_bytes(int32_t hidden_dim, int32_t inter_dim, ExpertQuantFormat quant_format);
  uint32_t slots_per_chunk() const { return slots_per_chunk_; }

  using ExpertResolverFn = std::function<bool(uint32_t layer_id,
                                              uint32_t expert_id,
                                              const uint8_t*& out_host_slab,
                                              PackedExpertSlot& out_slot)>;
  using L1InstallCallback = std::function<void(uint32_t layer_id, uint32_t expert_id)>;
  using L1EvictCallback = std::function<void(uint32_t layer_id, uint32_t expert_id, float old_score)>;
  using HasL2CopyFn = std::function<bool(uint32_t layer_id, uint32_t expert_id)>;
  using PreShrinkDrainFn = std::function<void()>;

  struct HotnessEntry {
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    float score = 0.0f;
  };

  struct PendingSwizzle {
    uint8_t* dst = nullptr;
    int32_t gate_n = 0, gate_k = 0;
    int32_t up_n = 0, up_k = 0;
    int32_t down_n = 0, down_k = 0;
  };

  void set_l1_install_callback(L1InstallCallback cb) { on_l1_install_ = std::move(cb); }
  void set_l1_evict_callback(L1EvictCallback cb) { on_l1_evict_ = std::move(cb); }
  void set_has_l2_copy_callback(HasL2CopyFn fn) { has_l2_copy_fn_ = std::move(fn); }
  void set_pre_shrink_drain_callback(PreShrinkDrainFn cb) { pre_shrink_drain_fn_ = std::move(cb); }
  void mark_async_promote_drained() {
    async_promote_pending_ = false;
    last_async_promote_event_ = nullptr;
    last_async_copy_stream_ = nullptr;
  }
  void set_decay_skip_layer_begin(uint32_t begin_lid) { decay_skip_layer_begin_ = begin_lid; }

  float expert_score(uint32_t layer_id, uint32_t expert_id) const {
    if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return 0.0f;
    return meta_[static_cast<size_t>(make_gid(layer_id, expert_id))].score;
  }

  void set_expert_score(uint32_t layer_id, uint32_t expert_id, float score) {
    if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return;
    if (!std::isfinite(score) || score < 0.0f) return;
    meta_[static_cast<size_t>(make_gid(layer_id, expert_id))].score = score;
  }

  static uint64_t align_up(uint64_t v, uint64_t a) { return execution::align_up(v, a); }

  bool init(uint32_t num_layers,
            uint32_t experts_per_layer,
            int32_t hidden_dim,
            int32_t inter_dim,
            size_t total_packed_experts,
            uint64_t* vram_tracker = nullptr,
            int32_t explicit_slots = -1,
            uint64_t headroom_bytes = 4ULL * 1024 * 1024 * 1024,
            bool is_mxfp4 = false);

  bool init(uint32_t num_layers,
            uint32_t experts_per_layer,
            int32_t hidden_dim,
            int32_t inter_dim,
            size_t total_packed_experts,
            uint64_t* vram_tracker,
            int32_t explicit_slots,
            uint64_t headroom_bytes,
            ExpertQuantFormat quant_format);

  uint64_t shrink_by_bytes(uint64_t need_bytes, void* stream);
  /* Grow capacity by whole chunks (plus at most one final partial tail chunk to reach `max_total_slots`).
   * Callers should keep `max_total_slots` non-increasing once a partial tail chunk exists. */
  uint32_t grow_by_bytes(uint64_t avail_bytes, uint32_t max_total_slots = 0);

  // alloc_dual_scratch releases both old halves before allocating new ones.
  uint64_t prefill_staging_growth_bytes(uint32_t experts_per_half) const {
    if (experts_per_half <= staging_half_cap_) return 0;
    return 2ULL * (experts_per_half - staging_half_cap_) * slot_bytes_;
  }
  bool ensure_prefill_staging(uint32_t experts_per_half = 32);
  void release_prefill_staging();

  bool ensure_lookahead_scratch(uint32_t experts_per_half = 4,
                                uint64_t min_free_vram_bytes = 1200ULL * 1024 * 1024);
  void release_lookahead_scratch();

  void reset();

  void begin_step(bool prepare_lookahead_victims = false, uint32_t max_cold_victims = 192u);

  bool lookup_and_touch(uint32_t layer_id,
                        uint32_t expert_id,
                        GpuExpertView* out_view,
                        bool record_stats = true,
                        float touch_weight = 1.0f);

  bool lookup_readonly(uint32_t layer_id,
                       uint32_t expert_id,
                       GpuExpertView* out_view,
                       bool record_stats = true);

  void commit_touch(uint32_t layer_id, uint32_t expert_id, float touch_weight = 1.0f);

  bool is_resident(uint32_t layer_id, uint32_t expert_id) const {
    if (layer_id >= num_layers_ || expert_id >= experts_per_layer_) return false;
    return meta_[static_cast<size_t>(make_gid(layer_id, expert_id))].slot >= 0;
  }

  bool upload_expert_to_dev_ptr(const uint8_t* host_slab,
                                const PackedExpertSlot& host_slot,
                                void* dst_dev_slot,
                                int32_t slot_id,
                                void* stream,
                                GpuExpertView& out_view,
                                std::vector<PendingSwizzle>* pending_swizzles = nullptr,
                                uint64_t dst_cap_bytes = 0) const;

  bool stage_prefill_expert(int half,
                            uint32_t slot_in_half,
                            const uint8_t* host_slab,
                            const PackedExpertSlot& host_slot,
                            void* stream,
                            GpuExpertView& out_view,
                            std::vector<PendingSwizzle>* deferred_swizzles = nullptr) const;

  bool promote_explicit(uint32_t layer_id,
                        uint32_t expert_id,
                        const SafetensorsLoader& loader,
                        void* stream);

  /* Zero-Copy Direct-to-L1 Dual-Bus Promotion:
   * Installs a missed L2 expert directly into an empty or cold L1 VRAM slot using the exact
   * PCIe 5.0 H2D DMA that Dual-Bus Split-L2 is already performing (0 ms / 0 extra PCIe bytes!). */
  bool try_promote_dualbus_inplace(uint32_t layer_id,
                                   uint32_t expert_id,
                                   float projected_bonus,
                                   const uint8_t* host_slab,
                                   const PackedExpertSlot& host_slot,
                                   void* copy_stream,
                                   GpuExpertView& out_view,
                                   uint32_t protect_layer_begin = UINT32_MAX,
                                   std::vector<PendingSwizzle>* deferred_swizzles = nullptr);
  uint32_t step_dualbus_promotes() const { return step_dualbus_promotes_; }

  uint32_t end_step_promote_async(const SafetensorsLoader& loader,
                                  void* copy_stream,
                                  void* done_event,
                                  bool is_prefill = false,
                                  uint32_t max_promote_steady = 0,
                                  uint32_t max_promote_fill = 0,
                                  bool defer_swizzle = false);

  uint32_t end_step_promote_async_with_resolver(const ExpertResolverFn& resolver,
                                                void* copy_stream,
                                                void* done_event,
                                                bool is_prefill = false,
                                                uint32_t max_promote_steady = 0,
                                                uint32_t max_promote_fill = 0,
                                                bool defer_swizzle = false);

  uint32_t prefetch_layer_lookahead_async(
      uint32_t layer_id,
      const int32_t* cand_eids,
      uint32_t num_cands,
      const ExpertResolverFn& resolver,
      void* copy_stream,
      void* done_event,
      int transient_half,
      float cold_victim_max_score,
      std::vector<std::pair<int32_t, GpuExpertView>>& out_transient_views,
      bool* out_used_transient = nullptr,
      bool* out_installed_l1 = nullptr);

  bool flush_swizzle_list(void* compute_stream, std::vector<PendingSwizzle>& list) const;
  bool flush_pending_swizzles(void* compute_stream) { return flush_swizzle_list(compute_stream, pending_swizzles_); }
  bool flush_lookahead_swizzles(void* compute_stream) { return flush_swizzle_list(compute_stream, lookahead_swizzles_); }
  void clear_lookahead_swizzles() { lookahead_swizzles_.clear(); }
  size_t pending_swizzle_count() const { return pending_swizzles_.size(); }
  size_t lookahead_swizzle_count() const { return lookahead_swizzles_.size(); }
  bool has_async_promote_pending() const { return async_promote_pending_; }
  bool is_direct_h2d_layout() const { return direct_h2d_layout_; }

  uint32_t end_step_promote(const SafetensorsLoader& loader,
                            void* stream,
                            uint32_t max_promote_steady = 0,
                            uint32_t max_promote_fill = 0,
                            bool is_prefill = false);

  bool save_hotness_profile(const std::string& path) const;
  bool read_hotness_profile_entries(const std::string& path, std::vector<HotnessEntry>& out_entries) const;
  bool preload_expert_from_host(uint32_t layer_id,
                                uint32_t expert_id,
                                float score,
                                const uint8_t* host_slab,
                                const PackedExpertSlot& host_slot,
                                void* stream,
                                std::vector<PendingSwizzle>* batch_swizzles = nullptr);
  uint32_t preload_hotness_profile(const std::string& path,
                                   const SafetensorsLoader& loader,
                                   void* stream);

  uint32_t resident_count_for_layer(uint32_t layer_id) const;

  void set_decay_params(uint64_t interval_steps, float factor) {
    decay_interval_ = interval_steps > 0 ? interval_steps : 1;
    decay_factor_ = factor;
  }
  void set_hysteresis_margin(float margin) {
    if (std::isfinite(margin) && margin >= 0.0f) hysteresis_margin_ = margin;
  }
  void set_default_promote_steady(uint32_t k) { default_promote_steady_ = k; }
  void set_default_prefill_swap(uint32_t k) { default_prefill_swap_ = k; }
  void apply_topic_decay(float factor);

  void record_lookahead_hit(uint64_t n = 1) { total_lookahead_hits_ += n; }
  uint64_t total_lookahead_prefetches() const { return total_lookahead_prefetches_; }
  uint64_t total_lookahead_l1_promotes() const { return total_lookahead_l1_promotes_; }
  uint64_t total_lookahead_transient() const { return total_lookahead_transient_; }
  uint64_t total_lookahead_hits() const { return total_lookahead_hits_; }

  uint64_t decay_interval() const { return decay_interval_; }
  float decay_factor() const { return decay_factor_; }
  float hysteresis_margin() const { return hysteresis_margin_; }
  uint32_t default_promote_steady() const { return default_promote_steady_; }
  uint32_t default_prefill_swap() const { return default_prefill_swap_; }

  void reset_stats() {
    total_hits_ = 0;
    total_misses_ = 0;
  }

  uint32_t capacity_slots() const { return capacity_slots_; }
  uint32_t used_slots() const { return used_slots_; }
  uint32_t staging_half_capacity() const { return staging_half_cap_; }
  uint64_t slot_bytes() const { return slot_bytes_; }
  uint64_t vram_bytes() const { return slab_bytes_ + promote_tmp_bytes_ + staging_total_bytes_ + lookahead_total_bytes_; }
  uint64_t total_hits() const { return total_hits_; }
  uint64_t total_misses() const { return total_misses_; }
  uint64_t total_promotions() const { return total_promotions_; }
  uint64_t total_evictions() const { return total_evictions_; }
  uint64_t last_promoted_layer_mask() const { return last_promoted_layer_mask_; }
  uint64_t elastic_shrink_ops() const { return elastic_shrink_ops_; }
  uint64_t elastic_grow_ops() const { return elastic_grow_ops_; }
  uint64_t elastic_reclaimed_bytes() const { return elastic_reclaimed_bytes_; }
  size_t num_chunks() const { return chunks_.size(); }
  double hit_rate() const {
    const uint64_t tot = total_hits_ + total_misses_;
    return (tot > 0) ? (static_cast<double>(total_hits_) / static_cast<double>(tot)) : 0.0;
  }
  double step_hit_rate() const {
    const uint64_t tot = step_hits_total_ + step_misses_total_;
    return (tot > 0) ? (static_cast<double>(step_hits_total_) / static_cast<double>(tot)) : 0.0;
  }

 private:
  static constexpr uint32_t kHotnessProfileMagic = 0x4C4F4D50u; /* "LOMP" */
  static constexpr uint32_t kHotnessProfileVersion = 1u;

  struct HotnessProfileHeader {
    uint32_t magic = kHotnessProfileMagic;
    uint32_t version = kHotnessProfileVersion;
    uint32_t num_layers = 0;
    uint32_t experts_per_layer = 0;
    uint32_t num_entries = 0;
    uint32_t reserved = 0;
  };

  struct HotnessProfileEntry {
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    float score = 0.0f;
  };

  struct ExpertMeta {
    int32_t slot = -1;
    float score = 0.0f;
    uint64_t last_step = 0;
    uint64_t last_read_step = 0;
    uint32_t step_hits = 0;
    bool in_miss_list = false;
  };

  struct VictimEntry {
    float score = 0.0f;
    uint64_t last_step = 0;
    int32_t slot = -1;
  };

  struct L1Chunk {
    void* dev_ptr = nullptr;
    uint32_t slots = 0;
    uint64_t bytes = 0;
  };

  bool ensure_promote_tmp();
  void* slot_dev_ptr(int32_t slot_id) const;
  bool alloc_dual_scratch(void* (&bufs)[2], uint32_t& half_cap, uint64_t& total_bytes,
                          uint32_t want_cap, bool allow_halve);
  void free_dual_scratch(void* (&bufs)[2], uint32_t& half_cap, uint64_t& total_bytes);
  float evict_slot_meta(int32_t slot);
  void install_slot_meta(int32_t slot, int32_t gid, const GpuExpertView& view, bool mark_read, bool notify = true);
  void collect_cold_victims(std::vector<VictimEntry>& out, bool skip_prev_read_step,
                            bool skip_curr_last_step, size_t max_keep) const;
  bool swizzle_expert_inplace(void* stream, uint8_t* dst, int32_t gn, int32_t gk,
                              int32_t un, int32_t uk, int32_t dn, int32_t dk) const;
  static ExpertResolverFn make_loader_resolver(const SafetensorsLoader& loader);
  int32_t make_gid(uint32_t layer_id, uint32_t expert_id) const {
    return static_cast<int32_t>(layer_id * experts_per_layer_ + expert_id);
  }
  uint32_t promote_core(const ExpertResolverFn& resolver,
                        void* stream,
                        bool is_prefill,
                        uint32_t max_promote_steady,
                        uint32_t max_promote_fill,
                        bool defer_swizzle = false);
  void maybe_decay_scores(float override_factor = -1.0f);
  void notify_installed(int32_t gid) const;
  void notify_evicted(int32_t gid, float old_score) const;

  uint32_t num_layers_ = 0;
  uint32_t experts_per_layer_ = 0;
  int32_t hidden_dim_ = 0;
  int32_t inter_dim_ = 0;
  uint64_t* vram_tracker_ = nullptr;

  uint64_t gate_w_bytes_ = 0, gate_lin_sf_bytes_ = 0, gate_swiz_sf_bytes_ = 0;
  uint64_t up_w_bytes_ = 0, up_lin_sf_bytes_ = 0, up_swiz_sf_bytes_ = 0;
  uint64_t down_w_bytes_ = 0, down_lin_sf_bytes_ = 0, down_swiz_sf_bytes_ = 0;
  uint64_t gate_w_off_ = 0, gate_sf_off_ = 0;
  uint64_t up_w_off_ = 0, up_sf_off_ = 0;
  uint64_t down_w_off_ = 0, down_sf_off_ = 0;
  uint64_t slot_bytes_ = 0;
  uint32_t slots_per_chunk_ = kSlotsPerChunk;
  bool direct_h2d_layout_ = false;
  ExpertQuantFormat quant_format_ = ExpertQuantFormat::kNvfp4;
  bool needs_swizzle() const { return quant_format_ == ExpertQuantFormat::kNvfp4; }

  std::vector<L1Chunk> chunks_;
  uint64_t slab_bytes_ = 0;
  void* d_promote_tmp_ = nullptr;
  uint64_t promote_tmp_bytes_ = 0;
  void* d_staging_[2] = {nullptr, nullptr};
  uint32_t staging_half_cap_ = 0;
  uint64_t staging_total_bytes_ = 0;
  void* d_lookahead_[2] = {nullptr, nullptr};
  uint32_t lookahead_half_cap_ = 0;
  uint64_t lookahead_total_bytes_ = 0;

  uint32_t capacity_slots_ = 0;
  uint32_t used_slots_ = 0;
  uint32_t default_promote_steady_ = 64;
  bool custom_promote_steady_ = false;
  uint32_t default_promote_fill_ = 256;
  uint32_t default_prefill_swap_ = 512;
  bool custom_prefill_swap_ = false;
  uint64_t decay_interval_ = 1;
  float decay_factor_ = 0.95f;
  bool custom_decay_ = false;
  float hysteresis_margin_ = 0.05f;
  float no_l2_evict_penalty_ = 6.0f;
  uint32_t decay_skip_layer_begin_ = UINT32_MAX;
  uint64_t current_step_ = 0;

  uint64_t total_hits_ = 0;
  uint64_t total_misses_ = 0;
  uint64_t step_hits_total_ = 0;
  uint64_t step_misses_total_ = 0;
  uint64_t total_promotions_ = 0;
  uint64_t total_evictions_ = 0;
  uint64_t elastic_shrink_ops_ = 0;
  uint64_t elastic_grow_ops_ = 0;
  uint64_t elastic_reclaimed_bytes_ = 0;
  uint64_t total_lookahead_prefetches_ = 0;
  uint64_t total_lookahead_l1_promotes_ = 0;
  uint64_t total_lookahead_transient_ = 0;
  uint64_t total_lookahead_hits_ = 0;
  uint64_t last_promoted_layer_mask_ = 0;
  uint32_t step_dualbus_promotes_ = 0;

  std::vector<ExpertMeta> meta_;
  std::vector<int32_t> slot_to_gid_;
  std::vector<GpuExpertView> slot_views_;
  std::vector<int32_t> step_missed_gids_;
  std::vector<VictimEntry> victim_scratch_;
  std::vector<VictimEntry> step_cold_victims_;
  size_t step_cold_vic_cursor_ = 0;

  std::vector<PendingSwizzle> pending_swizzles_;
  std::vector<PendingSwizzle> lookahead_swizzles_;
  L1InstallCallback on_l1_install_{};
  L1EvictCallback on_l1_evict_{};
  HasL2CopyFn has_l2_copy_fn_{};
  PreShrinkDrainFn pre_shrink_drain_fn_{};
  void* last_async_promote_event_ = nullptr;
  void* last_async_copy_stream_ = nullptr;
  bool async_promote_pending_ = false;
};

}  // namespace loom::blocks

#endif /* LOOM_GPU_EXPERT_CACHE_HPP */
