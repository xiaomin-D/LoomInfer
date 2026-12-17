#ifndef LOOM_MEMORY_SHUTTLE_HOTSET_STORE_HPP
#define LOOM_MEMORY_SHUTTLE_HOTSET_STORE_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "memory/expert_cache.hpp"

namespace loom::memory {

/*
 * Persistent Zipfian Expert Hot-Set (Always-Warm Boot Preload, "LMHS0001"):
 *   - Compact binary file (<model_dir>/.loom_shuttle_hotset.bin, ~66 KB for DSV4.1 43x384).
 *   - O(k) lazy-scaled EMA tracking on committed decode tokens (<1 us/step, 0 GPU syncs).
 *   - Atomic crash-safe persistence via PAL (tmp + fsync + rename_replace) with IEEE CRC32.
 */
struct HotSetRouteRecord {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  int32_t tok_idx = 0;
};

class HotSetTracker {
 public:
  static constexpr char kMagic[8] = {'L', 'M', 'H', 'S', '0', '0', '0', '1'};
  static constexpr uint32_t kVersion = 1u;

  struct Header {
    char magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t header_bytes;
    uint64_t total_tokens;
    uint32_t crc32;
    uint32_t reserved;
  };
  static_assert(sizeof(Header) == 40u, "HotSetTracker::Header must be packed 40 bytes");

  void init(uint32_t num_layers, uint32_t num_experts, std::string path, bool enabled = true);
  void reset();

  bool enabled() const { return enabled_ && num_layers_ > 0 && num_experts_ > 0; }
  const std::string& path() const { return path_; }
  uint32_t num_layers() const { return num_layers_; }
  uint32_t num_experts() const { return num_experts_; }
  uint64_t total_tokens() const { return total_tokens_; }
  uint64_t tokens_since_save() const { return tokens_since_save_; }
  uint32_t active_experts() const;
  bool dirty() const { return dirty_; }

  /* Load & validate CRC32 + geometry from disk (returns false cleanly if missing or corrupt). */
  bool load();
  bool load_from(const std::string& path);

  /* Atomic crash-safe save (tmp + sync_file + rename_replace); no-op if disabled or path empty. */
  bool save();
  bool save_to(const std::string& path);

  /* O(k) committed decode update: ONLY tokens with 0 <= tok_idx < accepted_tokens are recorded! */
  void record_committed_step(uint32_t accepted_tokens,
                             const std::vector<HotSetRouteRecord>& records,
                             uint32_t periodic_save_interval = 256u);

  /* Equal-weight cold-start batched prefill warmup recording (no exponential decay across domains). */
  void record_warmup_batch(uint32_t num_tokens, const std::vector<HotSetRouteRecord>& records);

  /* Export all positive-heat experts sorted strictly descending by heat (deterministic gid tie-break). */
  void export_ranked(std::vector<blocks::GpuExpertCache::HotnessEntry>& out_entries,
                     uint32_t layer_begin = 0u,
                     uint32_t layer_end = UINT32_MAX) const;

  /* Skew-aware global heat-ranked tiered plan for [layer_begin, layer_end):
   *   1) Guarantees up to `min_l1_per_layer` L1 slots per layer so flat layers are never starved.
   *   2) Allocates remaining `l1_budget` strictly by global descending heat (rewarding skewed layers).
   *   3) Guarantees up to `min_l2_per_layer` L2 slots per layer from remaining non-L1 experts.
   *   4) Allocates remaining `l2_budget` strictly by global descending heat, followed by tail priors.
   * Output order is `[L1_desc | L2_desc | tail_desc]` matching ShuttlePager::prewarm_3tier_from_entries(). */
  void export_skew_aware(std::vector<blocks::GpuExpertCache::HotnessEntry>& out_entries,
                         uint32_t layer_begin,
                         uint32_t layer_end,
                         uint32_t l1_budget,
                         uint32_t l2_budget,
                         uint32_t min_l1_per_layer = 12u,
                         uint32_t min_l2_per_layer = 24u) const;

  /* Raw heat readback (normalized) for unit tests. */
  float expert_heat(uint32_t layer_id, uint32_t expert_id) const;

  static uint32_t compute_crc32(const void* data, size_t bytes, uint32_t seed = 0u);

 private:
  void renormalize_locked();

  bool enabled_ = false;
  bool dirty_ = false;
  uint32_t num_layers_ = 0;
  uint32_t num_experts_ = 0;
  uint64_t total_tokens_ = 0;
  uint64_t tokens_since_save_ = 0;
  double inv_scale_ = 1.0;
  std::string path_;
  std::vector<float> heat_;
};

}  // namespace loom::memory

#endif /* LOOM_MEMORY_SHUTTLE_HOTSET_STORE_HPP */
