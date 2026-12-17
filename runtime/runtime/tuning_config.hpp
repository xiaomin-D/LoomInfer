#ifndef LOOM_RUNTIME_TUNING_CONFIG_HPP
#define LOOM_RUNTIME_TUNING_CONFIG_HPP

#include "runtime/loom_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace loom::runtime {

/* Classification tier for every LOOM_* runtime/kernel tuning knob (single source of truth for docs/TUNING.md). */
enum class TuningCategory : uint8_t {
  kStable = 0,       /* Supported user-facing runtime & TOML configuration */
  kExperimental = 1, /* Research / ablation / algorithm-tuning knobs */
  kDebug = 2,        /* Diagnostics, profiling, dumps, and test-only hooks */
};

struct TuningVarMeta {
  const char* name;
  TuningCategory category;
  const char* default_value;
  const char* toml_key;
  const char* scope;
  const char* description;
};

/*
 * Parsed-once, immutable-per-engine-init runtime tuning configuration.
 *
 * Strict precedence everywhere:
 *   CLI / OS Environment Variable > LoomTomlConfig (loom.toml) > Built-in Default.
 *
 * Built at engine initialization (`loom_engine_init*`) and bound for the engine's lifetime
 * via `ScopedTuningConfig` so hot paths never invoke `std::getenv()`.
 */
struct TuningConfig {
  /* Engine & Loader */
  int32_t cuda_device = 0;
  bool pin_driver_thread = false;
  int32_t loader_threads = 8;
  std::string cache_dir;
  std::optional<int32_t> max_active_seqs;
  std::optional<int32_t> max_seq_len;
  std::optional<double> prefix_cache_gib;
  std::optional<int32_t> prefix_cache_mb;
  std::optional<int64_t> prefix_checkpoint_interval;
  bool cuda_graph = true;

  /* ShuttlePaging / Memory Hierarchy */
  std::optional<double> vram_budget_gib;
  std::optional<double> ram_budget_gib;
  std::optional<int32_t> vram_headroom_mib;
  std::optional<double> l2_expert_gib;
  double l3_prefix_gib = 8.0;
  double shuttle_prewarm_gib = 16.0;
  bool shuttle_prewarm_gib_explicit = false;
  std::optional<int32_t> l3_io_threads;
  uint32_t force_l2_layers = 0u;
  uint32_t force_l3_layers = 0u;
  std::optional<bool> exclusive_l1_l2;
  std::optional<bool> shuttle_lazy_exclusive;
  std::optional<bool> shuttle_calibrate;
  std::string l3_cache_dir;
  std::optional<int32_t> l3_lookahead_k;
  std::string shuttle_profile;
  std::string expert_profile;
  std::string expert_profile_path;
  bool auto_warmup = true;
  int32_t warmup_tokens = 512;
  bool hotset = true;
  std::string hotset_path;

  /* L1 Expert Cache Policy */
  std::optional<int32_t> vram_expert_cache_slots;
  std::optional<double> vram_expert_cache_gib;
  std::optional<uint32_t> cache_promote_k;
  std::optional<uint32_t> cache_promote_fill;
  std::optional<uint32_t> cache_prefill_swap;
  std::optional<float> cache_decay;
  std::optional<float> cache_hysteresis;
  std::optional<float> cache_no_l2_penalty;
  int32_t cache_touch_mode = 2;

  /* Engram Static Lookup */
  std::optional<int32_t> engram_cache_mb;
  std::optional<int32_t> engram_io_threads;
  bool skip_engram = false;

  /* Shared MoE / Speculative Dispatch */
  std::optional<int32_t> path_b_min_t;
  std::optional<int32_t> l2_gpu_split;
  std::optional<bool> tier_spec;
  bool tier_spec_marginal = true;
  double tier_spec_rej_floor = 2.0;
  std::optional<int32_t> spec_cache_isolation;
  float mtp_touch_mult = 2.5f;
  std::optional<bool> dualbus_l1_promote;

  /* Shared Diagnostics */
  bool profile = false;
  bool profile_layers = false;

  /* DeepSeek-V4.1-Flash */
  std::optional<int32_t> dsv41_1la;
  int32_t dsv41_1la_t1 = 1;
  int32_t dsv41_1la_t1_min_conf = 2;
  int32_t dsv41_1la_min_conf2 = 5;
  std::optional<bool> dsv41_1la_l1_promote;
  bool dsv41_1la_stats = false;
  std::optional<int32_t> dsv41_l3_1la;
  std::optional<int32_t> dsv41_l3_lookahead_k;
  float dsv41_l3_lookahead_min_w = 0.25f;
  std::optional<float> dsv41_conf_thresh;
  std::optional<bool> dsv41_tier_spec;
  bool dsv41_disable_dspark = false;
  bool dsv41_skip_mtp = false;
  bool dsv41_force_mtp = false;
  bool dsv41_prewarm_mtp_l2 = true;
  bool dsv41_l2_single_gpu = false;
  bool dsv41_profile = false;
  bool dsv41_fastprof = false;
  std::string dsv41_dump_logits;

  /* Hy4-Flash & DFly2 Drafter */
  bool dfly2_fp8 = true;
  bool dfly2_lm_head_nvfp4 = true;
  std::optional<int32_t> hisparse_threshold;
  std::optional<int32_t> hisparse_hot_cap;
  std::string layer_major_prefill;
  bool hy4_disable_dfly2 = false;
  bool hy4_lowbit_kv = true;
  std::optional<bool> kv_lowbit;
  bool hy4_profile = false;
  std::optional<int32_t> hy4_dualbus_pct;
  bool cpu_emulate_w4a4 = true;
  bool lm_head_f32 = false;
  bool lm_head_fp8 = false;
  bool backbone_fp8 = true;
  bool kv_b_fp8 = true;
  bool embed_vram = false;
  bool adaptive_k = true;
  bool conf_adaptive_k = true;
  bool tree_spec = true;
  std::optional<bool> lookahead_moe;
  std::optional<int32_t> lookahead_k;
  bool kv_prefetch = true;
  bool batch_adaptive_k = true;
  bool decode_nvfp4_moe = true;

  /* Qwen4-MoE, MTP & DFlash2 */
  std::string qwen4_dense_quant;
  std::string qwen4_lmhead_quant;
  std::string dflash2_dir;
  std::string qwen4_dflash2_dir;
  std::string draft_model_dir;
  bool disable_dflash2 = false;
  bool qwen4_disable_dflash2 = false;
  bool qwen4_disable_mtp = false;
  bool qwen4_mtp = true;
  std::optional<int32_t> qwen4_batch_min_b;
  std::optional<int32_t> qwen4_dflash2_max_ctx;
  std::optional<double> qwen4_dflash2_min_prob;
  std::string qwen4_dflash2_dense_quant;
  bool qwen4_dflash2_bf16_lmhead = false;
  bool qwen4_dflash2_nvfp4_lmhead = false;
  bool qwen4_kv_fp8 = true;
  bool qwen4_profile = false;
  std::optional<bool> qwen4_cuda_graph;
  bool qwen4_sm120_mxfp8 = true;
  bool qwen4_shuttle_kv = false;
  bool qwen4_v2_pools = true;
  bool qwen4_l1_indirect = true;
  bool qwen4_force_l1_cache = false;
  bool qwen4_embed_in_ram = false;
  std::string qwen4_ple_tier;
  bool qwen4_ple_prefault = true;
  std::optional<bool> ple_direct_io;
  std::optional<int32_t> ple_cache_mb;
  std::optional<int32_t> qwen4_l3_lookahead;
  std::optional<float> qwen4_l3_lookahead_minw;
  std::optional<int64_t> shuttle_kv_l2_pages;
  bool qwen4_mtp_verbose = false;
  std::optional<int32_t> qwen4_mtp_pos_offset;
  std::optional<float> qwen4_mtp_min_prob;
  bool qwen4_mtp_bf16 = false;
  bool qwen4_mtp_bf16_lmhead = false;
  bool qwen4_mtp_nvfp4_lmhead = false;
  bool qwen4_sm120_nvfp4_draft_lmhead = true;

  /* Parse once from OS environment + optional LoomTomlConfig (or active ScopedTomlConfig if toml == nullptr). */
  static TuningConfig from_env_and_toml(const LoomTomlConfig* toml = nullptr);

  /* Deterministic pure parser for unit tests (strictly: env_overrides > toml > built-in defaults). */
  static TuningConfig from_overrides(const std::unordered_map<std::string, std::string>& env_overrides,
                                     const LoomTomlConfig* toml = nullptr);

  /* Authoritative registry of all LOOM_* tuning variables (runtime + kernels). */
  static const TuningVarMeta* registry(size_t* out_count);
  static const TuningVarMeta* find_meta(const char* env_name);
  static const char* category_name(TuningCategory cat);
};

/* Thread-safe reference-counted handle to active engine's immutable TuningConfig (nullptr outside engine lifetime). */
std::shared_ptr<const TuningConfig> try_active_tuning_config();

/* Lock-free fast-path accessor for per-layer hot-path cache touch mode (returns false if no engine config is bound). */
bool try_active_cache_touch_mode(int32_t& out_mode) noexcept;

/* Returns active engine TuningConfig if bound; otherwise parses current env + active TOML (for standalone tests). */
TuningConfig current_tuning_config();

/* RAII guard binding an immutable TuningConfig for an engine lifetime. */
class ScopedTuningConfig {
 public:
  ScopedTuningConfig() = default;
  explicit ScopedTuningConfig(const TuningConfig& cfg);
  ~ScopedTuningConfig();

  ScopedTuningConfig(const ScopedTuningConfig&) = delete;
  ScopedTuningConfig& operator=(const ScopedTuningConfig&) = delete;
  ScopedTuningConfig(ScopedTuningConfig&& other) noexcept;
  ScopedTuningConfig& operator=(ScopedTuningConfig&& other) noexcept;

  void reset();

 private:
  uint64_t token_ = 0;
};

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_TUNING_CONFIG_HPP */
