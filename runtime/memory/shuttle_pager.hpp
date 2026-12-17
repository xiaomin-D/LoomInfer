#ifndef LOOM_SHUTTLE_PAGER_HPP
#define LOOM_SHUTTLE_PAGER_HPP

#include "loader/safetensors_loader.hpp"
#include "loom_device_ops.h"
#include "memory/expert_cache.hpp"
#include "memory/pal.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace loom::memory {

/*
 * Loom Shuttle — ShuttlePaging 3-Tier Heterogeneous Virtual Memory Engine
 * (L1 VRAM <-> L2 Host RAM <-> L3 NVMe SSD).
 *
 * Pure C++20 with ZERO CUDA/CUTLASS headers (strict compile firewall via loom_cuda_ops.h + pal.hpp).
 *
 * Core Invariant — Unhideable Expected Stall Value per Byte:
 *   Phi(p, tier) = E[ max(0, t_miss(p, tier) - t_hide(H_p)) * lambda_p ] / Size(p)
 *
 * Key ShuttlePaging Mechanisms (Universal Consumer Hardware — 8G..32G VRAM x 32G..128G+ RAM):
 *   1. Startup Micro-Calibrator (<50 ms): measures real PCIe H2D, CPU DDR, and NVMe O_DIRECT bandwidths
 *      and auto-scales L1/L2/L3 budgets, Dense/MoE Phi split, and L2->L1 / L3->L2 prefetch depths.
 *   2. Lazy-Exclusive 3-Tier MoE Pool (Clean Shadow L2): experts promoted to L1 keep a zero-cost
 *      Clean Shadow in L2 until L2 needs a frame, reclaiming highest-L1-score core shadows FIRST so
 *      churning L1-edge experts are rescued in L2 RAM (0 NVMe bounce thrashing, 100% exclusive capacity!).
 *   3. Unified 1-Layer-Ahead Cross-Tier Shuttle: Layer L-1 zero-param router drives BOTH L2->L1 PCIe
 *      lookahead (in Layer L Attention idle-IMC window) AND L3->L2 O_DIRECT NVMe prefetch (overlapped
 *      with Layer L-1 CPU MoE + Layer L Attention!).
 *   4. Coalesced Range O_DIRECT Reads: merges contiguous scale/weight tensors (6 -> 2 syscalls/expert)
 *      with O(1)-amortized per-step L2 victim selection.
 *   5. Dual-Tier Startup Hotness Prewarm: restores persisted hotness rankings into BOTH L1 VRAM and
 *      L2 HugePage RAM on boot so constrained 16G/64G & 12G/32G consumer PCs skip cold-boot NVMe storms.
 */

enum class Tier : uint8_t {
  kL1Vram = 0,
  kL2HostRam = 1,
  kL3Nvme = 2,
  kUnmapped = 3,
};

enum class ObjectClass : uint8_t {
  kDenseLayer = 0,
  kKvBlock = 1,
  kMoEExpert = 2,
  kPrefixBlock = 3,
  kEngramTable = 4,
  kScratch = 5,
};

enum class HorizonKind : uint8_t {
  kZero = 0,       /* Decode routed MoE: unpredictable until router finishes */
  kIntraLayer = 1, /* Sparse KV: predictable after indexer within same layer */
  kCrossLayer = 2, /* DenseLayer / 1LA Shuttle: predictable >=1 layer ahead */
  kRequestPre = 3, /* Radix Prefix: predictable at sequence admission */
  kInfinite = 4,   /* Engram: predictable at Layer 0 for entire forward pass */
};

enum class ComputeAffinity : uint8_t {
  kGpuDirect = 0,   /* Execute directly on GPU from L1 VRAM */
  kCpuNearData = 1, /* Execute in-place on CPU AVX-512 from L2 RAM (0 PCIe traffic!) */
  kGpuStaged = 2,   /* Stream from L2/L3 into L1 ping-pong staging and run on GPU */
};

struct ShuttleProfile {
  uint64_t l1_total_bytes = 0;         /* Physical GPU VRAM */
  uint64_t l1_budget_bytes = 0;        /* Effective L1 cap (auto WDDM-safe or LOOM_VRAM_BUDGET_GIB) */
  uint64_t l1_safety_reserve = 768ULL * 1024 * 1024;
  uint64_t l2_total_bytes = 0;         /* Physical Host RAM */
  uint64_t l2_budget_bytes = 0;        /* Effective L2 cap (auto or LOOM_RAM_BUDGET_GIB) */
  uint64_t l2_expert_budget_bytes = 0; /* 0 = auto from l2_budget_bytes; else LOOM_L2_EXPERT_GIB */
  uint64_t l3_prefix_budget_bytes = 8ULL * 1024 * 1024 * 1024;
  uint64_t prewarm_l2_budget_bytes = 16ULL * 1024 * 1024 * 1024; /* Cap sync L2 prewarm at boot */
  uint32_t l3_io_threads = 16;
  uint32_t force_l2_layers = 0;        /* LOOM_FORCE_L2_LAYERS: force last N layers to L2 for testing */
  uint32_t force_l3_layers = 0;        /* LOOM_FORCE_L3_LAYERS: force last N layers to L3 NVMe */
  bool exclusive_l1_l2 = true;         /* LOOM_EXCLUSIVE_L1_L2 (default 1: Lazy-Exclusive Clean Shadow L2!) */
  bool lazy_exclusive = true;          /* LOOM_SHUTTLE_LAZY_EXCLUSIVE (default 1: zero L1->L3 bounce!) */
  bool enable_auto_calibrate = true;   /* LOOM_SHUTTLE_CALIBRATE (default 1: <50 ms real bus probe!) */
  bool simulated_vram_cap = false;
  bool simulated_ram_cap = false;
  bool unified_memory = false;         /* True on Apple Silicon UMA (2-Tier: L1==L2 Wired UMA <-> L3 NVMe) */
  std::string l3_cache_dir;            /* LOOM_L3_CACHE_DIR */

  /* Real-hardware calibrated (or default fallback) bus constants. */
  bool buses_calibrated = false;
  double bw_l1_gbps = 954.0;
  double bw_l2_pcie_gbps = 44.5;
  double bw_l2_cpu_gbps = 42.0;
  double bw_l3_nvme_gbps = 5.52;
  double layer_compute_ms = 0.65;

  /* Auto-derived ShuttlePaging depths (overridable via env vars). */
  uint32_t auto_l2_to_l1_k = 3u;
  uint32_t auto_l3_to_l2_k = 4u;
};

struct LayerLease {
  uint32_t layer_id = 0;
  void* l1_ptr = nullptr;
  int32_t ring_slot = -1; /* -1 = permanent L1 resident; 0/1 = L1 ping-pong staging slot */
  bool rebound = false;   /* true when caller must rebind Hy4LayerGpu borrowed views to l1_ptr */
  bool ok = false;
};

struct L2ExpertHandle {
  const uint8_t* slab_base = nullptr;      /* Base pointer for PackedExpertSlot relative offsets */
  blocks::PackedExpertSlot slot_desc{};    /* Exact PackedExpertSlot layout (256B aligned) */
  int32_t l2_frame_id = -1;                /* >=0 in 3-tier L2+L3 mode; -1 in full-L2 passthrough */
  bool from_l3 = false;                    /* true if freshly paged from L3 NVMe in this step */
  bool valid() const { return slab_base != nullptr; }
};

struct ShuttleStats {
  uint32_t layers_l1 = 0;
  uint32_t layers_l2 = 0;
  uint32_t layers_l3 = 0;
  uint64_t layers_l1_bytes = 0;
  uint64_t layers_l2_bytes = 0;
  uint64_t layers_l3_bytes = 0;
  uint64_t layer_ring_vram_bytes = 0;
  uint64_t layer_l2_pageins = 0;
  uint64_t layer_l3_pageins = 0;

  bool experts_l3_tiered = false;
  bool exclusive_l1_l2 = true;
  bool lazy_exclusive = true;
  uint32_t experts_l2_capacity = 0;
  uint32_t experts_l2_used = 0;
  uint32_t experts_l2_shadow_count = 0;
  uint64_t experts_l2_bytes = 0;
  uint64_t experts_l2_pinned_bytes = 0;
  uint64_t expert_l2_hits = 0;
  uint64_t expert_l3_pageins = 0;
  uint64_t expert_l2_evictions = 0;
  uint64_t expert_exclusive_releases = 0;
  uint64_t expert_shadow_rescues = 0;
  uint64_t expert_spec_demotions = 0;
  uint64_t expert_l3_prefetches = 0;
  uint64_t expert_l3_prefetch_hits = 0;
  uint32_t expert_prewarmed_l1 = 0;
  uint32_t expert_prewarmed_l2 = 0;
  uint64_t l3_coalesced_reads = 0;
  uint64_t l3_raw_slices = 0;
  double expert_l3_read_ms_total = 0.0;
  double expert_l3_prefetch_ms_total = 0.0;

  uint64_t l1_elastic_reclaims = 0;
  uint64_t l1_elastic_reclaimed_bytes = 0;
  uint64_t l1_elastic_expansions = 0;
};

class ShuttlePager {
 public:
  ShuttlePager() = default;
  ~ShuttlePager();

  ShuttlePager(const ShuttlePager&) = delete;
  ShuttlePager& operator=(const ShuttlePager&) = delete;

  using L1ScoreFn = std::function<float(uint32_t layer_id, uint32_t expert_id)>;

  /* Probe physical L1/L2 capacities & parse LOOM_VRAM_BUDGET_GIB / LOOM_RAM_BUDGET_GIB / LOOM_SHUTTLE_* env vars. */
  static ShuttleProfile probe_hardware_from_env();

  /*
   * Unified Physical Invariant Phi(p, tier) in microseconds of unhideable stall saved per MiB per step
   * if object `p` is kept in `target_tier` instead of demoting one tier down (`target_tier + 1`).
   */
  static double compute_phi(ObjectClass cls,
                            HorizonKind horizon,
                            Tier target_tier,
                            uint64_t size_bytes,
                            double access_rate_lambda,
                            const ShuttleProfile& hw);

  /* Tier-aware compute affinity router (hidden inside ShuttlePager so top-level control flow stays uniform). */
  static ComputeAffinity compute_affinity(ObjectClass cls,
                                          Tier current_tier,
                                          int32_t batch_tokens,
                                          int32_t path_b_min_t);

  /* Initialize Loom Shuttle with hardware profile (call once before loading weights). */
  void init(const ShuttleProfile& hw);
  void reset();

  /*
   * Startup <50 ms Hardware Bus Micro-Calibrator:
   *   - Measures real PCIe H2D bandwidth (16 MiB 2MHP -> GPU) and real CPU DDR read bandwidth (128 MiB).
   *   - Auto-derives `auto_l2_to_l1_k` and `auto_l3_to_l2_k` for arbitrary consumer hardware!
   */
  void calibrate_buses(void* copy_stream = nullptr);

  /* Optional <5 ms NVMe O_DIRECT probe once SafetensorsLoader has opened model shards. */
  void calibrate_nvme_bus(const blocks::SafetensorsLoader& loader);

  const ShuttleProfile& hw() const { return hw_; }
  const ShuttleStats& stats() const { return stats_; }

  /* Compute OS host-RAM headroom reserved before sizing L2 pinned expert/KV budgets.
   * On discrete GPUs (non-UMA), cudaHostAlloc / cudaHostRegister pins unevictable kernel RAM,
   * so reserve 22% clamped [6 GiB, 26 GiB] to guarantee >=20 GiB free OS headroom on 110 GiB WSL2! */
  static uint64_t compute_os_ram_reserve_bytes(uint64_t total_ram_bytes, bool unified_memory);

  /*
   * Compute recommended L2 RAM budget to pass to SafetensorsLoader (0 = Full-L2 slab, >0 = 3-tier L3 mode).
   * Accounts for whether Dense backbone fits in L1 VRAM (avoiding unnecessary 6-8 GiB RAM waste on 16G+64G!).
   */
  uint64_t recommended_loader_expert_ram_budget(uint64_t estimated_backbone_bytes,
                                                uint64_t estimated_total_expert_bytes = 0) const;

  /* Compute optimal L1/L2 Dense Layer budgets via Phi(DenseLayer) vs Phi(Ultra-Hot MoE). */
  void plan_dense_layer_budgets(uint32_t num_layers,
                                uint64_t current_vram_used,
                                uint64_t estimated_backbone_bytes,
                                uint64_t estimated_max_layer_bytes,
                                uint64_t reserved_kv_scratch_bytes,
                                uint64_t& out_l1_layer_budget,
                                uint64_t& out_l2_layer_budget,
                                bool& out_prefer_spill_dsa_first) const;

  /* ==========================================================================
   * 1. 3-Tier Dense/Attention Layer Pager (L1 VRAM <-> L2 2MHP <-> L3 O_DIRECT)
   * ========================================================================== */
  bool init_layer_pager(uint32_t num_layers,
                        uint64_t l1_layer_budget_bytes,
                        uint64_t l2_layer_budget_bytes,
                        bool prefer_spill_dsa_first,
                        uint64_t* vram_tracker);

  bool register_dense_layer(uint32_t layer_id,
                            bool is_swa,
                            const void* host_blob,
                            size_t blob_bytes,
                            void** out_permanent_l1_ptr);

  bool finalize_layer_pager();

  Tier layer_tier(uint32_t layer_id) const {
    return (layer_id < layers_.size()) ? layers_[layer_id].tier : Tier::kUnmapped;
  }
  bool has_paged_layers() const { return has_paged_layers_; }

  void begin_forward_step(void* copy_stream);
  LayerLease acquire_layer(uint32_t layer_id, void* compute_stream, void* copy_stream);
  void release_layer(const LayerLease& lease, void* compute_stream);

  /* ==========================================================================
   * 2. ShuttlePaging 3-Tier Lazy-Exclusive L1+L2+L3 O_DIRECT MoE Expert Pager
   * ========================================================================== */
  bool init_expert_pager(const blocks::SafetensorsLoader& loader,
                         uint32_t num_layers,
                         uint32_t experts_per_layer,
                         uint64_t l2_expert_budget_bytes);

  bool is_experts_l3_tiered() const { return l3_expert_mode_; }
  uint64_t expert_l2_pinned_bytes() const { return stats_.experts_l2_pinned_bytes; }

  /* O(1) residency check in L2 RAM (always true in Full-L2 mode). */
  bool is_expert_in_l2(uint32_t layer_id, uint32_t expert_id) const;

  /* Register optional L1 score callback so Lazy-Exclusive reclaims highest-L1-score core shadows first! */
  void set_l1_score_provider(L1ScoreFn fn) { l1_score_fn_ = std::move(fn); }

  /* Protect layers >= layer_begin (e.g. small MTP drafter layers) from cold L2 eviction! */
  void set_l2_protect_layer_begin(uint32_t layer_begin) { l2_protect_layer_begin_ = layer_begin; }

  /* Bulk Direct-DMA L2 prewarm for a contiguous layer range (e.g. DSpark 3-layer MTP drafter). */
  uint32_t prewarm_layer_range_l2(uint32_t layer_begin,
                                  uint32_t layer_end,
                                  uint32_t experts_per_layer_count);

  /* Decay L2 scores and build O(1)-amortized per-step L2 cold-victim list once per step! */
  void begin_expert_step(uint32_t skip_decay_layer_begin = UINT32_MAX);

  /* Lazy-Exclusive hooks called by GpuExpertCache on L1 install / L1 eviction. */
  void notify_expert_installed_in_l1(uint32_t layer_id, uint32_t expert_id);
  void notify_expert_evicted_from_l1(uint32_t layer_id, uint32_t expert_id, float evicted_l1_score);

  /* Speculative Cache Isolation: demote L2 frames loaded exclusively for rejected draft tokens
   * to Priority-1B immediate eviction victims (prevents rejected drafts from polluting warm L2!). */
  void demote_rejected_l2_experts(const std::vector<std::pair<uint32_t, uint32_t>>& layer_expert_pairs);

  /*
   * 3-Tier Intra-Layer Concurrent MoE Partitioning:
   *   - Drains any prior L3->L2 prefetch batch cleanly first.
   *   - Splits `missed_l1_eids` into L2 hits (ready immediately) & L3 misses (launched via coalesced O_DIRECT).
   */
  bool prepare_layer_experts(uint32_t layer_id,
                             const int32_t* missed_l1_eids,
                             size_t count,
                             std::vector<size_t>& out_l2_hit_indices,
                             std::vector<L2ExpertHandle>& out_l2_handles,
                             std::vector<size_t>& out_l3_miss_indices,
                             const float* expert_weights = nullptr,
                             bool prefill_transient = false);

  bool wait_layer_l3_experts(std::vector<L2ExpertHandle>& out_l3_handles);
  /*
   * Streaming L3->Compute delivery: blocks until >= 1 newly completed L3 expert is ready (or the
   * entire batch finishes), draining `(job_idx_in_l3_miss_indices, L2ExpertHandle)` into `out_ready`.
   * On any I/O error, drains all remaining workers before returning false so `unpin_layer_experts()`
   * is always 100% race-free.
   */
  bool wait_next_l3_experts(std::vector<std::pair<size_t, L2ExpertHandle>>& out_ready,
                            bool& out_all_done);
  /* Zero-allocation noexcept drain for abort/exception unwind paths while L3 O_DIRECT I/O is active. */
  void drain_layer_l3_noexcept() noexcept;
  void unpin_layer_experts();

  /*
   * M14 ShuttlePaging 1-Layer-Ahead L3->L2 NVMe Prefetch:
   *   - Dispatches non-blocking coalesced O_DIRECT reads for Layer `layer_id` predicted experts
   *     that are currently on L3 NVMe (neither L1 nor L2).
   *   - Overlaps with Layer `layer_id - 1` CPU MoE + Layer `layer_id` GPU Attention!
   */
  uint32_t prefetch_layer_l3_async(uint32_t layer_id,
                                   const int32_t* cand_eids,
                                   size_t count);

  /* Non-blocking completion poll (0 us if finished; clears kPinL3Prefetch so L2->L1 lookahead can use them!). */
  bool poll_l3_prefetch_done();

  /* Blocking drain of any in-flight L3->L2 prefetch batch (safe to call redundantly). */
  void drain_l3_prefetch();

  /*
   * Dual-Tier Startup Hotness Prewarm for 3-Tier L3 Mode:
   *   - Reads persisted profile (`shuttle_experts.prof` or legacy `horizon_experts.prof`), restores
   *     scores into both L1 cache and L2 pager, warms Top-L1 slots via batched O_DIRECT->H2D, and
   *     populates top L2 working-set frames so Token #1 skips cold-boot NVMe storms!
   */
  bool prewarm_3tier_from_profile(const std::string& profile_path,
                                  blocks::GpuExpertCache& expert_cache,
                                  void* copy_stream,
                                  uint32_t* out_l1_loaded = nullptr,
                                  uint32_t* out_l2_loaded = nullptr);

  /*
   * Direct Dual-Tier Always-Warm Preload from ranked Zipfian HotSet entries (`~/.cache/loominfer/hotset/`):
   *   - Restores persistent `base_heat` + S3-FIFO protected queue status into L1 and L2.
   *   - Parallel zero-copy Direct-DMA O_DIRECT preload of top L1 VRAM slots + top L2 RAM frames!
   *   - `max_l2_fill_frac` (e.g. 0.85f) fills up to 85% of free L2 frames unless LOOM_SHUTTLE_PREWARM_GIB overrides.
   */
  bool prewarm_3tier_from_entries(const std::vector<blocks::GpuExpertCache::HotnessEntry>& entries,
                                  blocks::GpuExpertCache& expert_cache,
                                  void* copy_stream,
                                  uint32_t* out_l1_loaded = nullptr,
                                  uint32_t* out_l2_loaded = nullptr,
                                  float max_l2_fill_frac = 0.0f);

  /* Release unprotected L2 frames (layer_id < l2_protect_layer_begin_) back to free_l2_frames_,
   * preserving protected layers (e.g., DSpark MTP) and optionally any global expert IDs marked
   * non-zero in `keep_gids` so post-warmup 3-tier preload reuses hot L2 frames with 0 NVMe re-read! */
  void evict_unprotected_l2_frames(const std::vector<uint8_t>* keep_gids = nullptr);

  /* Total L2 frames available to unprotected backbone layers (excludes protected DSpark MTP frames). */
  uint32_t unprotected_l2_capacity() const;

  /* Current count of free L2 frames (invariant: free + experts_l2_used == l2_total_frames_). */
  size_t free_l2_frame_count() const { return free_l2_frames_.size(); }

  /* Pin L2 frame (`bit 1`) for between-step async L2->L1 PCIe promotion. */
  bool pin_expert_for_l1_promote(uint32_t layer_id,
                                 uint32_t expert_id,
                                 const uint8_t*& out_slab_base,
                                 blocks::PackedExpertSlot& out_slot);

  /*
   * Called after `ev_promote_done_` completes:
   *   - Clears `bit 1` DMA pin.
   *   - In Lazy-Exclusive mode: marks frame as Clean Shadow (`frame_in_l1_shadow_ = 1`) instead of
   *     destroying it eagerly (reclaimed on demand only when L2 needs space!).
   *   - In strict non-lazy Exclusive mode: releases L2 frame immediately.
   */
  void finish_l1_promote_batch();

  /* Inline Lookahead L2 pin (`bit 2`): keeps L2 frame pinned during Attention-window H2D. */
  bool pin_expert_for_lookahead(uint32_t layer_id,
                                uint32_t expert_id,
                                const uint8_t*& out_slab_base,
                                blocks::PackedExpertSlot& out_slot);
  void finish_lookahead_batch();

  /* Deferred Dual-Bus H2D L2 pin ring (`bits 4..7`, 4 slots): keeps Layer l's gpu_l2/gpu_l3 frames
   * pinned across 4 subsequent layers so the host skips per-layer ev_l2_copy_done_ event_sync! */
  static constexpr int kDualBusDmaRingSlots = 4;
  void pin_frames_for_dualbus_dma(int slot, const std::vector<L2ExpertHandle>& handles);
  void finish_dualbus_dma_batch(int slot);

  /* ==========================================================================
   * 3. Elastic L1 VRAM Arbiter (KV / Scratch <-> Hot MoE Expert Chunks)
   * ========================================================================== */
  int32_t compute_initial_expert_l1_slots(uint64_t current_vram_used,
                                          uint64_t slot_bytes,
                                          size_t total_experts) const;

  bool ensure_l1_capacity(uint64_t need_bytes,
                          ObjectClass requester,
                          blocks::GpuExpertCache& expert_cache,
                          void* compute_stream,
                          uint64_t* vram_used_bytes);

  uint32_t reclaim_idle_l1_to_experts(blocks::GpuExpertCache& expert_cache,
                                      uint64_t vram_used_bytes,
                                      uint32_t max_total_experts);

  /* Test-only deterministic concurrency hooks for Shuttle L3 worker scheduling (zero overhead when null). */
  using IoTestHookFn = void (*)(void*);
  void set_io_test_hooks(IoTestHookFn before_wait_fn, IoTestHookFn on_job_fn, void* ctx) {
    io_test_before_wait_hook_.store(before_wait_fn, std::memory_order_release);
    io_test_on_job_hook_.store(on_job_fn, std::memory_order_release);
    io_test_hook_ctx_.store(ctx, std::memory_order_release);
  }
  bool has_bg_prefetch_pending() const { return io_bg_prefetch_ != nullptr; }

 private:
  static constexpr uint64_t kAlign256 = 256ULL;
  static constexpr uint64_t kAlign4K = 4096ULL;
  static constexpr uint64_t kHugePageBytes = 2ULL * 1024 * 1024;
  static constexpr uint64_t kL2ChunkBytes = 2ULL * 1024 * 1024 * 1024; /* 2 GiB WSL2 WDDM pin limit */
  static constexpr uint8_t kPinLayer = 1u;
  static constexpr uint8_t kPinPromote = 2u;
  static constexpr uint8_t kPinLookahead = 4u;
  static constexpr uint8_t kPinL3Prefetch = 8u;
  static constexpr uint8_t kPinDualBusDmaBase = 16u; /* Bits 4..7: 4-slot Deferred Dual-Bus DMA ring */

  struct LayerRecord {
    uint32_t layer_id = 0;
    bool is_swa = false;
    Tier tier = Tier::kUnmapped;
    size_t blob_bytes = 0;
    void* l1_ptr = nullptr;
    void* l2_huge_ptr = nullptr;
    size_t l2_alloc_bytes = 0;
    bool l2_pinned = false;
    uint64_t l3_file_offset = 0;
    size_t l3_io_bytes = 0;
  };

  struct L2SlabChunk {
    void* base = nullptr;
    uint64_t alloc_bytes = 0;
    bool cuda_pinned = false;
    uint32_t frame_start = 0;
    uint32_t frame_count = 0;
  };

  struct ExpertL2Meta {
    int32_t l2_frame = -1;
    float score = 0.0f;
    float base_heat = 0.0f;      /* Persistent Zipfian prior (never decays to 0; thrash protection!) */
    uint64_t last_step = 0;
    uint8_t prefetched_flag = 0;
    uint8_t tier_queue = 0;      /* S3-FIFO: 0=probationary (1st miss), 1=protected (2nd hit / hotset preload) */
  };

  struct L3ReadJob {
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    int32_t frame_id = -1;
    const blocks::ExpertL3Source* src = nullptr;
    L2ExpertHandle handle{};
  };

  struct L2VictimCand {
    uint8_t tier_queue = 0;
    float score = 0.0f;
    uint64_t last_step = 0;
    int32_t frame = -1;
  };

  int32_t next_paged_after(uint32_t layer_id) const;
  bool prefetch_layer_into_slot(uint32_t layer_id, int slot, void* copy_stream);
  bool read_l3_layer_into_host(const LayerRecord& rec, void* dst_4k_aligned);

  struct DirectFrameLayout {
    uint64_t rel_w[3] = {0, 0, 0}; /* 0=gate, 1=up, 2=down */
    uint64_t rel_s[3] = {0, 0, 0};
    bool active = false;
  };

  void start_io_workers(uint32_t num_threads);
  void stop_io_workers();
  void io_worker_loop(uint32_t worker_id);
  bool read_l3_expert_into_frame(const blocks::ExpertL3Source& src,
                                 uint8_t* frame_ptr,
                                 uint8_t* bounce_4k,
                                 size_t bounce_cap,
                                 uint64_t* out_reads = nullptr,
                                 uint64_t* out_slices = nullptr,
                                 DirectFrameLayout* out_direct_layout = nullptr) const;
  L2ExpertHandle build_l2_handle(int32_t frame_id, const blocks::ExpertL3Source& src, bool from_l3) const;
  uint8_t* l2_frame_ptr(int32_t frame_id, const uint8_t*& out_chunk_base, uint64_t& out_local_off) const;

  /* Allocate `count` L2 frames using Lazy-Exclusive priority: Free -> Highest-L1-Score Shadow -> Cold L2. */
  bool allocate_l2_frames(size_t count, std::vector<int32_t>& out_frames);
  void mark_frame_shadow(int32_t fid);
  void unmark_frame_shadow(int32_t fid);
  void refresh_auto_lookahead_depths();

  ShuttleProfile hw_{};
  ShuttleStats stats_{};

  /* 1. Dense Layer Pager State */
  uint64_t* vram_tracker_ = nullptr;
  uint64_t l1_layer_budget_ = 0;
  uint64_t l2_layer_budget_ = 0;
  bool prefer_spill_dsa_first_ = false;
  bool has_paged_layers_ = false;
  size_t max_paged_layer_bytes_ = 0;
  std::vector<LayerRecord> layers_;

  void* d_layer_ring_[2] = {nullptr, nullptr};
  size_t d_layer_ring_bytes_ = 0;
  void* h_layer_stage_[2] = {nullptr, nullptr};
  size_t h_layer_stage_bytes_ = 0;
  bool h_layer_stage_pinned_[2] = {false, false};
  void* ev_layer_ready_[2] = {nullptr, nullptr};
  void* ev_layer_consumed_[2] = {nullptr, nullptr};
  int32_t ring_layer_[2] = {-1, -1};
  bool ring_in_use_[2] = {false, false};
  bool ring_has_consumer_event_[2] = {false, false};
  int32_t next_ring_slot_ = 0;

  pal::FileHandle l3_layers_wr_fd_ = pal::kInvalidFileHandle;
  pal::FileHandle l3_layers_direct_fd_ = pal::kInvalidFileHandle;
  std::string l3_layers_path_;
  uint64_t l3_layers_cursor_ = 0;
  void* layer_l3_bounce_ = nullptr;
  size_t layer_l3_bounce_cap_ = 0;

  /* 2. ShuttlePaging 3-Tier Lazy-Exclusive MoE Expert Pager State */
  const blocks::SafetensorsLoader* loader_ = nullptr;
  L1ScoreFn l1_score_fn_{};
  bool l3_expert_mode_ = false;
  bool direct_dma_enabled_ = false;
  uint32_t num_moe_layers_ = 0;
  uint32_t experts_per_layer_ = 0;
  uint64_t expert_frame_stride_ = 0;
  uint32_t l2_frames_per_chunk_ = 0;
  uint32_t l2_total_frames_ = 0;
  uint32_t l2_protect_layer_begin_ = UINT32_MAX;
  uint64_t expert_step_ = 0;

  std::vector<L2SlabChunk> l2_chunks_;
  std::vector<ExpertL2Meta> expert_meta_;
  std::vector<int32_t> frame_to_gid_;
  std::vector<DirectFrameLayout> frame_direct_layout_;
  std::vector<uint8_t> frame_pin_mask_;
  std::vector<uint8_t> frame_in_l1_shadow_;
  std::vector<uint8_t> frame_is_rejected_;
  std::vector<uint8_t> frame_is_transient_;
  std::vector<int32_t> free_l2_frames_;
  std::vector<int32_t> transient_l2_frames_;
  std::vector<int32_t> rejected_l2_frames_;
  std::vector<int32_t> shadow_l2_frames_;
  std::vector<L2VictimCand> step_l2_victims_;
  size_t step_l2_vic_cursor_ = 0;
  struct ShadowCand {
    float l1_score = 0.0f;
    int32_t frame = -1;
  };
  std::vector<int32_t> alloc_frame_scratch_;
  std::vector<L2VictimCand> fallback_vic_scratch_;
  std::vector<ShadowCand> shadow_ready_scratch_;
  std::vector<int32_t> shadow_pinned_scratch_;
  std::vector<DirectFrameLayout> dma_layouts_scratch_;
  std::vector<uint32_t> dma_counts_scratch_;

  std::vector<int32_t> layer_pinned_frames_;
  std::vector<int32_t> layer_transient_l2_frames_; /* Path B prefill L3 loads -> immediate reclaim on unpin! */
  std::vector<int32_t> promote_pinned_frames_;
  std::vector<int32_t> lookahead_pinned_frames_;
  std::vector<int32_t> l3_prefetch_pinned_frames_;
  std::vector<int32_t> dualbus_dma_pinned_frames_[kDualBusDmaRingSlots];

  /* Parallel O_DIRECT I/O Worker Pool (shared by demand misses & 1LA L3->L2 prefetch!)
   * Each batch owns its own immutable job list & atomics via shared_ptr<IoBatch> so late-waking
   * workers from batch G can NEVER race on or corrupt batch G+1's jobs or remaining counter!
   * For large Direct-to-Frame MXFP4 experts (e.g. DSV4.1 17.93 MiB), `plan_direct_dma_batch`
   * splits each coalesced 4K-aligned span into ~4.7 MiB sub-chunks ordered by `job_idx` so
   * multiple IO threads gang-read Expert 0 first (QD>=4 even on 1-miss layers: 3.97 -> 3.42 ms)
   * and stream completed experts into Zen 5 CPU MoE while remaining experts finish NVMe DMA! */
  struct DirectIoChunk {
    pal::FileHandle fd = pal::kInvalidFileHandle;
    uint8_t* dst = nullptr;
    size_t need_io = 0;
    size_t min_valid = 0;
    uint64_t al_off = 0;
    uint32_t job_idx = 0;
  };
  struct IoBatch {
    std::vector<L3ReadJob> jobs;
    std::vector<DirectIoChunk> direct_chunks;
    std::unique_ptr<std::atomic<uint32_t>[]> job_chunks_rem;
    std::unique_ptr<std::atomic<uint8_t>[]> job_failed;
    std::vector<uint8_t> job_published;
    std::vector<uint32_t> ready_queue;
    size_t ready_cursor = 0;
    std::atomic<size_t> next_job{0};
    std::atomic<size_t> remaining{0}; /* Counts remaining JOBS (never chunks!), decremented only after ready_queue push */
    std::atomic<bool> failed{false};
    std::atomic<bool> cancelled{false};
    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> slices{0};
    uint64_t t0_ns = 0;
    bool adopted_from_prefetch = false;
    bool prefill_transient = false;
    std::vector<int32_t> job_to_miss_idx;
  };
  void finalize_adopted_prefetch(const std::shared_ptr<IoBatch>& batch, bool failed);
  void retire_prefetch_to_bg(bool block_until_done) noexcept;
  bool poll_bg_prefetch_done();
  void drain_bg_prefetch() noexcept;
  void publish_completed_l3_job(const L3ReadJob& job, bool prefill_transient);
  void release_failed_l3_frame(int32_t fid, size_t gid);
  int32_t find_inflight_prefetch_frame(size_t gid) const;
  int32_t find_batch_gid_frame(const std::shared_ptr<IoBatch>& batch, size_t gid) const;
  bool plan_direct_dma_batch(IoBatch& batch);
  void publish_and_wake_io_batch(std::shared_ptr<IoBatch> batch, bool* committed_flag = nullptr);
  std::vector<std::thread> io_workers_;
  std::vector<void*> io_bounces_;
  size_t io_bounce_cap_ = 4608ULL * 1024ULL; /* 4.5 MiB: fits full coalesced 3.375 MiB NVFP4 expert in 1 pread! */
  std::mutex io_mu_;
  std::condition_variable io_cv_;
  std::condition_variable io_done_cv_;
  bool io_stop_ = false;
  uint64_t io_batch_gen_ = 0;
  std::atomic<bool> io_stop_atom_{false};
  std::atomic<uint64_t> io_batch_gen_atom_{0};
  std::atomic<uint32_t> io_wake_seq_{0};
  std::atomic<uint32_t> io_sleeping_count_{0};
  bool io_batch_active_ = false;
  bool io_batch_is_prefetch_ = false;
  uint64_t io_batch_t0_ns_ = 0;
  std::vector<L3ReadJob> io_jobs_;
  std::vector<uint32_t> l3_newly_ready_scratch_;
  std::vector<std::pair<size_t, size_t>> adopted_gid_miss_scratch_;
  std::shared_ptr<IoBatch> io_cur_batch_;
  std::shared_ptr<IoBatch> io_bg_prefetch_;
  std::atomic<IoTestHookFn> io_test_before_wait_hook_{nullptr};
  std::atomic<IoTestHookFn> io_test_on_job_hook_{nullptr};
  std::atomic<void*> io_test_hook_ctx_{nullptr};
};

/* Exact Minimax Dual-Bus Split: picks k in [1, n_l2] minimizing max(k / frac, rem_cpu_w(k) / (1 - frac)),
 * where expert_cpu_weights[0..n_l2-1] are ordered GPU-first (e.g. descending multi-token count then heat).
 * Strict `<` tie-break avoids shifting an extra expert onto PCIe when makespan is identical. */
inline size_t shuttle_minimax_dualbus_split(const double* expert_cpu_weights, size_t n_l2, double frac) {
  if (n_l2 == 0u || !expert_cpu_weights) return 0u;
  if (n_l2 == 1u) return 1u;
  const double f = std::clamp(frac, 0.05, 0.95);
  double total_cpu_w = 0.0;
  for (size_t k = 0; k < n_l2; ++k) {
    total_cpu_w += std::max(0.0, expert_cpu_weights[k]);
  }
  double best_makespan = total_cpu_w / (1.0 - f);
  size_t best_gpu = 0u;
  double rem_cpu_w = total_cpu_w;
  for (size_t k = 0; k < n_l2; ++k) {
    rem_cpu_w -= std::max(0.0, expert_cpu_weights[k]);
    if (rem_cpu_w < 0.0) rem_cpu_w = 0.0;
    const double gpu_t = static_cast<double>(k + 1u) / f;
    const double cpu_t = rem_cpu_w / (1.0 - f);
    const double makespan = std::max(gpu_t, cpu_t);
    if (makespan + 1e-12 < best_makespan) {
      best_makespan = makespan;
      best_gpu = k + 1u;
    }
  }
  return std::max<size_t>(1u, best_gpu);
}

}  // namespace loom::memory

#endif /* LOOM_SHUTTLE_PAGER_HPP */
