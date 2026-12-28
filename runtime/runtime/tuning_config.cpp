#include "runtime/tuning_config.hpp"

#include "runtime/env_util.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

namespace loom::runtime {

namespace {

constexpr double kMaxSafeGib = 1048576.0; /* 1 PiB cap prevents uint64_t overflow in gib * 1024^3 */
constexpr int64_t kTouchModeUnset = std::numeric_limits<int64_t>::min();

struct ActiveTuningSlot {
  uint64_t token = 0;
  std::shared_ptr<const TuningConfig> cfg;
};

std::mutex& active_tuning_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<ActiveTuningSlot>& active_tuning_stack() {
  static std::vector<ActiveTuningSlot> stack;
  return stack;
}

uint64_t& next_tuning_token() {
  static uint64_t tok = 1;
  return tok;
}

std::atomic<bool>& active_tuning_present() {
  static std::atomic<bool> present{false};
  return present;
}

std::atomic<int64_t>& active_touch_mode_atom() {
  static std::atomic<int64_t> mode{kTouchModeUnset};
  return mode;
}

std::string trim_copy(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string lower_copy(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

bool parse_override_list_str(const std::string& raw,
                             std::unordered_map<std::string, std::string>& dst,
                             std::string& err) {
  if (raw.empty()) return true;
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t comma = raw.find(',', pos);
    if (comma == std::string::npos) comma = raw.size();
    const std::string item = trim_copy(raw.substr(pos, comma - pos));
    if (item.empty()) {
      err = "LOOM_OVERRIDES contains an empty entry (expected comma-separated key=value pairs)";
      return false;
    }
    const size_t eq = item.find('=');
    if (eq == std::string::npos || eq == 0u) {
      err = "LOOM_OVERRIDES entry '" + item + "' must have form key=value";
      return false;
    }
    const std::string key = lower_copy(trim_copy(item.substr(0, eq)));
    const std::string val = trim_copy(item.substr(eq + 1));
    if (key.empty() || val.empty()) {
      err = "LOOM_OVERRIDES entry '" + item + "' has empty key or value";
      return false;
    }
    dst[key] = val;
    if (comma == raw.size()) break;
    pos = comma + 1;
  }
  return true;
}

bool apply_internal_override(const std::string& key,
                             const std::string& val,
                             TuningConfig& tc,
                             std::string& err) {
  auto parse_b = [&](bool& dst) -> bool {
    if (!try_parse_bool(val, dst)) {
      err = "override '" + key + "' expects a boolean (0/1/true/false/yes/no/on/off), got '" + val + "'";
      return false;
    }
    return true;
  };
  auto parse_opt_b = [&](std::optional<bool>& dst) -> bool {
    bool b = false;
    if (!parse_b(b)) return false;
    dst = b;
    return true;
  };
  auto parse_i32 = [&](int32_t& dst, int32_t lo, int32_t hi) -> bool {
    int32_t v = 0;
    if (!try_parse_int32(val, v) || v < lo || v > hi) {
      err = "override '" + key + "' expects an integer in [" + std::to_string(lo) + ", " +
            std::to_string(hi) + "], got '" + val + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto parse_opt_i32 = [&](std::optional<int32_t>& dst, int32_t lo, int32_t hi) -> bool {
    int32_t v = 0;
    if (!parse_i32(v, lo, hi)) return false;
    dst = v;
    return true;
  };
  auto parse_opt_u32 = [&](std::optional<uint32_t>& dst, int32_t lo, int32_t hi) -> bool {
    int32_t v = 0;
    if (!parse_i32(v, lo, hi)) return false;
    dst = static_cast<uint32_t>(v);
    return true;
  };
  auto parse_opt_i64 = [&](std::optional<int64_t>& dst, int64_t lo, int64_t hi) -> bool {
    int64_t v = 0;
    if (!try_parse_int64(val, v) || v < lo || v > hi) {
      err = "override '" + key + "' expects an integer in [" + std::to_string(lo) + ", " +
            std::to_string(hi) + "], got '" + val + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto parse_f32 = [&](float& dst, float lo, bool strict_lo, float hi, bool strict_hi) -> bool {
    float v = 0.0f;
    if (!try_parse_float(val, v) ||
        (strict_lo ? (v <= lo) : (v < lo)) ||
        (strict_hi ? (v >= hi) : (v > hi))) {
      err = "override '" + key + "' out of range, got '" + val + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto parse_opt_f32 = [&](std::optional<float>& dst, float lo, bool strict_lo, float hi, bool strict_hi) -> bool {
    float v = 0.0f;
    if (!parse_f32(v, lo, strict_lo, hi, strict_hi)) return false;
    dst = v;
    return true;
  };
  auto parse_f64 = [&](double& dst, double lo, bool strict_lo, double hi) -> bool {
    double v = 0.0;
    if (!try_parse_double(val, v) || (strict_lo ? (v <= lo) : (v < lo)) || v > hi) {
      err = "override '" + key + "' out of range, got '" + val + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto parse_opt_f64 = [&](std::optional<double>& dst, double lo, bool strict_lo, double hi) -> bool {
    double v = 0.0;
    if (!parse_f64(v, lo, strict_lo, hi)) return false;
    dst = v;
    return true;
  };

  constexpr int32_t kI32Max = std::numeric_limits<int32_t>::max();
  constexpr float kF32Max = std::numeric_limits<float>::max();

  /* Engine / Prefix / Shuttle internal */
  if (key == "prefix_cache_mb") return parse_opt_i32(tc.prefix_cache_mb, 0, kI32Max);
  if (key == "prefix_checkpoint_interval") return parse_opt_i64(tc.prefix_checkpoint_interval, 0, std::numeric_limits<int64_t>::max());
  if (key == "force_l2_layers") {
    int32_t v = 0;
    if (!parse_i32(v, 0, 1024)) return false;
    tc.force_l2_layers = static_cast<uint32_t>(v);
    return true;
  }
  if (key == "force_l3_layers") {
    int32_t v = 0;
    if (!parse_i32(v, 0, 1024)) return false;
    tc.force_l3_layers = static_cast<uint32_t>(v);
    return true;
  }
  if (key == "exclusive_l1_l2") return parse_opt_b(tc.exclusive_l1_l2);
  if (key == "shuttle_calibrate") return parse_opt_b(tc.shuttle_calibrate);
  if (key == "l3_lookahead_k") return parse_opt_i32(tc.l3_lookahead_k, 0, 16);

  /* L1 Expert Cache Policy */
  if (key == "vram_expert_cache_slots") return parse_opt_i32(tc.vram_expert_cache_slots, 0, kI32Max);
  if (key == "vram_expert_cache_gib") return parse_opt_f64(tc.vram_expert_cache_gib, 0.0, false, kMaxSafeGib);
  if (key == "cache_promote_k") return parse_opt_u32(tc.cache_promote_k, 0, kI32Max);
  if (key == "cache_promote_fill") return parse_opt_u32(tc.cache_promote_fill, 0, kI32Max);
  if (key == "cache_prefill_swap") return parse_opt_u32(tc.cache_prefill_swap, 0, kI32Max);
  if (key == "cache_decay") return parse_opt_f32(tc.cache_decay, 0.0f, true, 1.0f, false);
  if (key == "cache_hysteresis") return parse_opt_f32(tc.cache_hysteresis, 0.0f, false, kF32Max, false);
  if (key == "cache_no_l2_penalty") return parse_opt_f32(tc.cache_no_l2_penalty, 1.0f, false, kF32Max, false);
  if (key == "cache_touch_mode") return parse_i32(tc.cache_touch_mode, 0, 2);

  /* Engram / Shared MoE / Speculative */
  if (key == "engram") return parse_b(tc.engram);
  if (key == "path_b_min_t") return parse_opt_i32(tc.path_b_min_t, 1, kI32Max);
  if (key == "l2_gpu_split") return parse_opt_i32(tc.l2_gpu_split, 0, 80);
  if (key == "tier_spec") return parse_opt_b(tc.tier_spec);
  if (key == "tier_spec_marginal") return parse_b(tc.tier_spec_marginal);
  if (key == "tier_spec_rej_floor") return parse_f64(tc.tier_spec_rej_floor, 0.0, false, std::numeric_limits<double>::max());
  if (key == "spec_cache_isolation") return parse_opt_i32(tc.spec_cache_isolation, 0, 3);
  if (key == "mtp_touch_mult") return parse_f32(tc.mtp_touch_mult, 0.0f, true, kF32Max, false);
  if (key == "dualbus_l1_promote") return parse_opt_b(tc.dualbus_l1_promote);
  if (key == "profile_layers") return parse_b(tc.profile_layers);

  /* DeepSeek-V4.1 internal */
  if (key == "dsv41_1la_t1") return parse_i32(tc.dsv41_1la_t1, 0, 16);
  if (key == "dsv41_1la_t1_min_conf") return parse_i32(tc.dsv41_1la_t1_min_conf, 1, kI32Max);
  if (key == "dsv41_1la_min_conf2") return parse_i32(tc.dsv41_1la_min_conf2, 1, kI32Max);
  if (key == "dsv41_1la_l1_promote") return parse_opt_b(tc.dsv41_1la_l1_promote);
  if (key == "dsv41_1la_stats") return parse_b(tc.dsv41_1la_stats);
  if (key == "dsv41_l3_1la") return parse_opt_i32(tc.dsv41_l3_1la, 0, 4);
  if (key == "dsv41_l3_lookahead_min_w") return parse_f32(tc.dsv41_l3_lookahead_min_w, 0.0f, false, kF32Max, false);
  if (key == "dsv41_conf_thresh") return parse_opt_f32(tc.dsv41_conf_thresh, 0.0f, false, 1.0f, true);
  if (key == "dsv41_force_mtp") return parse_b(tc.dsv41_force_mtp);
  if (key == "dsv41_prewarm_mtp_l2") return parse_b(tc.dsv41_prewarm_mtp_l2);
  if (key == "dsv41_l2_single_gpu") return parse_b(tc.dsv41_l2_single_gpu);
  if (key == "dsv41_fastprof") return parse_b(tc.dsv41_fastprof);
  if (key == "dsv41_dump_logits") {
    tc.dsv41_dump_logits = val;
    return true;
  }

  /* Hy4-Flash & DFly2 internal */
  if (key == "dfly2_fp8") return parse_b(tc.dfly2_fp8);
  if (key == "dfly2_lm_head_nvfp4") return parse_b(tc.dfly2_lm_head_nvfp4);
  if (key == "hisparse_threshold") return parse_opt_i32(tc.hisparse_threshold, 0, kI32Max);
  if (key == "hisparse_hot_cap") return parse_opt_i32(tc.hisparse_hot_cap, 0, kI32Max);
  if (key == "layer_major_prefill") {
    const std::string lo = lower_copy(val);
    if (lo != "0" && lo != "1" && lo != "auto" && lo != "full") {
      err = "override 'layer_major_prefill' must be one of 0/1/auto/full, got '" + val + "'";
      return false;
    }
    tc.layer_major_prefill = lo;
    return true;
  }
  if (key == "hy4_dualbus_pct") return parse_opt_i32(tc.hy4_dualbus_pct, 0, 90);
  if (key == "cpu_emulate_w4a4") return parse_b(tc.cpu_emulate_w4a4);
  if (key == "lm_head_f32") return parse_b(tc.lm_head_f32);
  if (key == "lm_head_fp8") return parse_b(tc.lm_head_fp8);
  if (key == "backbone_fp8") return parse_b(tc.backbone_fp8);
  if (key == "kv_b_fp8") return parse_b(tc.kv_b_fp8);
  if (key == "embed_vram") return parse_b(tc.embed_vram);
  if (key == "adaptive_k") return parse_b(tc.adaptive_k);
  if (key == "conf_adaptive_k") return parse_b(tc.conf_adaptive_k);
  if (key == "tree_spec") return parse_b(tc.tree_spec);
  if (key == "lookahead_moe") return parse_opt_b(tc.lookahead_moe);
  if (key == "lookahead_k") return parse_opt_i32(tc.lookahead_k, 0, 4);
  if (key == "kv_prefetch") return parse_b(tc.kv_prefetch);
  if (key == "batch_adaptive_k") return parse_b(tc.batch_adaptive_k);
  if (key == "decode_nvfp4_moe") return parse_b(tc.decode_nvfp4_moe);

  /* Qwen4 internal */
  if (key == "qwen4_lmhead_quant") {
    const std::string lo = lower_copy(val);
    if (lo != "auto" && lo != "bf16" && lo != "fp8") {
      err = "override 'qwen4_lmhead_quant' must be auto/bf16/fp8, got '" + val + "'";
      return false;
    }
    tc.qwen4_lmhead_quant = lo;
    return true;
  }
  if (key == "qwen4_dflash2_dense_quant") {
    const std::string lo = lower_copy(val);
    if (lo != "auto" && lo != "bf16" && lo != "fp8" && lo != "mxfp8") {
      err = "override 'qwen4_dflash2_dense_quant' must be auto/bf16/fp8/mxfp8, got '" + val + "'";
      return false;
    }
    tc.qwen4_dflash2_dense_quant = lo;
    return true;
  }
  if (key == "qwen4_dflash2_bf16_lmhead") return parse_b(tc.qwen4_dflash2_bf16_lmhead);
  if (key == "qwen4_dflash2_nvfp4_lmhead") return parse_b(tc.qwen4_dflash2_nvfp4_lmhead);
  if (key == "qwen4_cuda_graph") return parse_opt_b(tc.qwen4_cuda_graph);
  if (key == "qwen4_sm120_mxfp8") return parse_b(tc.qwen4_sm120_mxfp8);
  if (key == "qwen4_shuttle_kv") return parse_b(tc.qwen4_shuttle_kv);
  if (key == "qwen4_v2_pools") return parse_b(tc.qwen4_v2_pools);
  if (key == "qwen4_l1_indirect") return parse_b(tc.qwen4_l1_indirect);
  if (key == "qwen4_force_l1_cache") return parse_b(tc.qwen4_force_l1_cache);
  if (key == "qwen4_embed_in_ram") return parse_b(tc.qwen4_embed_in_ram);
  if (key == "qwen4_ple_tier") {
    const std::string lo = lower_copy(val);
    if (lo != "auto" && lo != "ram" && lo != "l2" && lo != "1" && lo != "nvme" && lo != "l3" && lo != "0") {
      err = "override 'qwen4_ple_tier' must be auto/ram/l2/nvme/l3, got '" + val + "'";
      return false;
    }
    tc.qwen4_ple_tier = lo;
    return true;
  }
  if (key == "qwen4_ple_prefault") return parse_b(tc.qwen4_ple_prefault);
  if (key == "ple_direct_io") return parse_opt_b(tc.ple_direct_io);
  if (key == "ple_cache_mb") return parse_opt_i32(tc.ple_cache_mb, 0, kI32Max);
  if (key == "qwen4_l3_lookahead") return parse_opt_i32(tc.qwen4_l3_lookahead, 0, 64);
  if (key == "qwen4_l3_lookahead_minw") return parse_opt_f32(tc.qwen4_l3_lookahead_minw, 0.0f, false, kF32Max, false);
  if (key == "shuttle_kv_l2_pages") return parse_opt_i64(tc.shuttle_kv_l2_pages, 0, 32768);
  if (key == "qwen4_mtp_verbose") return parse_b(tc.qwen4_mtp_verbose);
  if (key == "qwen4_mtp_pos_offset") return parse_opt_i32(tc.qwen4_mtp_pos_offset, -1024, 1024);
  if (key == "qwen4_mtp_min_prob") return parse_opt_f32(tc.qwen4_mtp_min_prob, 0.0f, false, 1.0f, false);
  if (key == "qwen4_mtp_bf16") return parse_b(tc.qwen4_mtp_bf16);
  if (key == "qwen4_mtp_bf16_lmhead") return parse_b(tc.qwen4_mtp_bf16_lmhead);
  if (key == "qwen4_mtp_nvfp4_lmhead") return parse_b(tc.qwen4_mtp_nvfp4_lmhead);
  if (key == "qwen4_sm120_nvfp4_draft_lmhead") return parse_b(tc.qwen4_sm120_nvfp4_draft_lmhead);

  /* Kernel ablation switches (pushed via LoomKernelConfig) */
  if (key == "dsv41_strict_tc") return parse_i32(tc.kernel_cfg.dsv41_strict_tc, 0, 2);
  if (key == "bf16_tc_decode") return parse_b(tc.kernel_cfg.bf16_tc_decode);
  if (key == "bf16_tc_gsk") return parse_b(tc.kernel_cfg.bf16_tc_gsk);
  if (key == "bf16_tc_lmhead") return parse_b(tc.kernel_cfg.bf16_tc_lmhead);
  if (key == "ihc_split") return parse_b(tc.kernel_cfg.ihc_split);
  if (key == "qwen4_fp8_moe_tc") return parse_b(tc.kernel_cfg.qwen4_fp8_moe_tc);
  if (key == "qwen4_moe_w4a4") return parse_b(tc.kernel_cfg.qwen4_moe_w4a4);
  if (key == "sm120_fp4_tc_decode") return parse_b(tc.kernel_cfg.sm120_fp4_tc_decode);
  if (key == "sm120_fp8_prefill_tc") return parse_b(tc.kernel_cfg.sm120_fp8_prefill_tc);
  if (key == "sm120_mxfp8_decode") return parse_b(tc.kernel_cfg.sm120_mxfp8_decode);

  err = "unknown internal override key '" + key + "'";
  return false;
}

template <typename EnvLookupFn>
bool parse_tuning_strict(EnvLookupFn&& resolve_env,
                         const LoomTomlConfig* toml,
                         const LoomEngineConfig* cli_cfg,
                         bool allow_active_toml_fallback,
                         TuningConfig& out,
                         std::string& err) {
  TuningConfig tc{};
  std::string s;

  auto resolve = [&](const char* name, std::string& val_out) -> bool {
    val_out.clear();
    if (resolve_env(name, val_out)) return true;
    if (toml != nullptr) {
      auto it = toml->env_defaults.find(name);
      if (it != toml->env_defaults.end() && !it->second.empty()) {
        val_out = it->second;
        return true;
      }
      return false;
    }
    return allow_active_toml_fallback ? lookup_active_toml_env(name, val_out) : false;
  };

  auto req_bool = [&](const char* name, bool& dst) -> bool {
    if (!resolve(name, s)) return true;
    if (!try_parse_bool(s, dst)) {
      err = std::string(name) + " expects a boolean (0/1/true/false/yes/no/on/off), got '" + s + "'";
      return false;
    }
    return true;
  };
  auto req_opt_bool = [&](const char* name, std::optional<bool>& dst) -> bool {
    if (!resolve(name, s)) return true;
    bool b = false;
    if (!try_parse_bool(s, b)) {
      err = std::string(name) + " expects a boolean (0/1/true/false/yes/no/on/off), got '" + s + "'";
      return false;
    }
    dst = b;
    return true;
  };
  auto req_i32 = [&](const char* name, int32_t& dst, int32_t lo, int32_t hi) -> bool {
    if (!resolve(name, s)) return true;
    int32_t v = 0;
    if (!try_parse_int32(s, v) || v < lo || v > hi) {
      err = std::string(name) + " expects an integer in [" + std::to_string(lo) + ", " +
            std::to_string(hi) + "], got '" + s + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto req_opt_i32 = [&](const char* name, std::optional<int32_t>& dst, int32_t lo, int32_t hi) -> bool {
    if (!resolve(name, s)) return true;
    int32_t v = 0;
    if (!try_parse_int32(s, v) || v < lo || v > hi) {
      err = std::string(name) + " expects an integer in [" + std::to_string(lo) + ", " +
            std::to_string(hi) + "], got '" + s + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto req_f64 = [&](const char* name, double& dst, double lo, bool strict_lo, double hi) -> bool {
    if (!resolve(name, s)) return true;
    double v = 0.0;
    if (!try_parse_double(s, v) || (strict_lo ? (v <= lo) : (v < lo)) || v > hi) {
      err = std::string(name) + " expects a finite number " + (strict_lo ? "> " : ">= ") +
            std::to_string(lo) + " and <= " + std::to_string(hi) + ", got '" + s + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto req_opt_f64 = [&](const char* name, std::optional<double>& dst, double lo, bool strict_lo, double hi) -> bool {
    if (!resolve(name, s)) return true;
    double v = 0.0;
    if (!try_parse_double(s, v) || (strict_lo ? (v <= lo) : (v < lo)) || v > hi) {
      err = std::string(name) + " expects a finite number " + (strict_lo ? "> " : ">= ") +
            std::to_string(lo) + " and <= " + std::to_string(hi) + ", got '" + s + "'";
      return false;
    }
    dst = v;
    return true;
  };
  auto get_str = [&](const char* name) -> std::string {
    return resolve(name, s) ? s : std::string();
  };

  constexpr int32_t kI32Max = std::numeric_limits<int32_t>::max();

  /* 1. Engine & Loader (Stable) */
  if (!req_i32("LOOM_CUDA_DEVICE", tc.cuda_device, 0, 1024)) return false;
  if (!req_bool("LOOM_PIN_DRIVER_THREAD", tc.pin_driver_thread)) return false;
  if (!req_i32("LOOM_LOADER_THREADS", tc.loader_threads, 1, 32)) return false;
  tc.cache_dir = get_str("LOOM_CACHE_DIR");
  if (!req_opt_i32("LOOM_MAX_ACTIVE_SEQS", tc.max_active_seqs, 1, 1024)) return false;
  if (!req_opt_i32("LOOM_MAX_SEQ_LEN", tc.max_seq_len, 256, kI32Max)) return false;
  if (!req_opt_f64("LOOM_PREFIX_CACHE_GIB", tc.prefix_cache_gib, 0.0, false, kMaxSafeGib)) return false;
  if (!req_bool("LOOM_CUDA_GRAPH", tc.cuda_graph)) return false;

  /* 2. ShuttlePaging / Memory Hierarchy (Stable) */
  if (!req_opt_f64("LOOM_VRAM_BUDGET_GIB", tc.vram_budget_gib, 0.0, true, kMaxSafeGib)) return false;
  if (!req_opt_f64("LOOM_RAM_BUDGET_GIB", tc.ram_budget_gib, 0.0, true, kMaxSafeGib)) return false;
  if (!req_opt_i32("LOOM_VRAM_HEADROOM_MIB", tc.vram_headroom_mib, 256, kI32Max)) return false;
  if (!req_opt_f64("LOOM_L2_EXPERT_GIB", tc.l2_expert_gib, 0.0, true, kMaxSafeGib)) return false;
  if (!req_f64("LOOM_L3_PREFIX_GIB", tc.l3_prefix_gib, 0.0, false, kMaxSafeGib)) return false;
  if (resolve("LOOM_SHUTTLE_PREWARM_GIB", s)) {
    double pw = 0.0;
    if (!try_parse_double(s, pw) || pw < 0.0 || pw > kMaxSafeGib) {
      err = "LOOM_SHUTTLE_PREWARM_GIB expects a finite number in [0, 1048576], got '" + s + "'";
      return false;
    }
    tc.shuttle_prewarm_gib_explicit = true;
    tc.shuttle_prewarm_gib = pw;
  }
  if (!req_opt_i32("LOOM_L3_IO_THREADS", tc.l3_io_threads, 1, 32)) return false;
  if (!req_opt_bool("LOOM_SHUTTLE_LAZY_EXCLUSIVE", tc.shuttle_lazy_exclusive)) return false;
  tc.l3_cache_dir = get_str("LOOM_L3_CACHE_DIR");
  tc.shuttle_profile = get_str("LOOM_SHUTTLE_HOTSET_PROFILE");
  if (!req_bool("LOOM_AUTO_WARMUP", tc.auto_warmup)) return false;
  if (!req_i32("LOOM_WARMUP_TOKENS", tc.warmup_tokens, 128, 1024)) return false;
  if (!req_bool("LOOM_HOTSET", tc.hotset)) return false;
  tc.hotset_path = get_str("LOOM_HOTSET_PATH");

  /* 3. Engram (Stable) */
  if (!req_opt_i32("LOOM_ENGRAM_CACHE_MB", tc.engram_cache_mb, 0, kI32Max)) return false;
  if (!req_opt_i32("LOOM_ENGRAM_IO_THREADS", tc.engram_io_threads, 1, 64)) return false;

  /* 4. DeepSeek-V4.1-Flash (Stable + Debug) */
  if (!req_opt_i32("LOOM_DSV41_1LA", tc.dsv41_1la, 0, 16)) return false;
  if (!req_opt_i32("LOOM_DSV41_L3_LOOKAHEAD_K", tc.dsv41_l3_lookahead_k, 0, 16)) return false;
  if (!req_opt_bool("LOOM_DSV41_TIER_SPEC", tc.dsv41_tier_spec)) return false;
  if (!req_bool("LOOM_DSV41_DSPARK", tc.dsv41_dspark)) return false;
  if (!req_bool("LOOM_DSV41_STEP_PROFILING", tc.dsv41_profile)) return false;

  /* 5. Hy4-Flash (Stable + Debug) */
  if (!req_bool("LOOM_HY4_DFLY2", tc.hy4_dfly2)) return false;
  if (!req_bool("LOOM_HY4_LOWBIT_KV", tc.hy4_lowbit_kv)) return false;
  if (!req_bool("LOOM_HY4_VISION", tc.hy4_vision)) return false;
  if (!req_bool("LOOM_HY4_STEP_PROFILING", tc.hy4_profile)) return false;

  /* 6. Qwen4-MoE (Stable + Debug) */
  tc.qwen4_dense_quant = lower_copy(trim_copy(get_str("LOOM_QWEN4_DENSE_QUANT")));
  if (!tc.qwen4_dense_quant.empty() && tc.qwen4_dense_quant != "bf16" && tc.qwen4_dense_quant != "fp8") {
    err = "LOOM_QWEN4_DENSE_QUANT must be 'bf16' or 'fp8', got '" + tc.qwen4_dense_quant + "'";
    return false;
  }
  tc.dflash2_dir = get_str("LOOM_DFLASH2_DIR");
  if (!req_bool("LOOM_QWEN4_DFLASH2", tc.qwen4_dflash2)) return false;
  if (!req_bool("LOOM_QWEN4_MTP", tc.qwen4_mtp)) return false;
  if (!req_opt_i32("LOOM_QWEN4_BATCH_MIN_B", tc.qwen4_batch_min_b, 2, 32)) return false;
  if (!req_opt_i32("LOOM_QWEN4_DFLASH2_MAX_CTX", tc.qwen4_dflash2_max_ctx, 2048, 1048576)) return false;
  if (!req_opt_f64("LOOM_QWEN4_DFLASH2_MIN_PROB", tc.qwen4_dflash2_min_prob, 0.0, false, 1.0)) return false;
  if (!req_bool("LOOM_QWEN4_KV_FP8", tc.qwen4_kv_fp8)) return false;
  if (!req_bool("LOOM_QWEN4_VISION", tc.qwen4_vision)) return false;
  if (!req_bool("LOOM_QWEN4_STEP_PROFILING", tc.qwen4_profile)) return false;

  /* 7. Shared Diagnostics (Debug) */
  if (!req_bool("LOOM_PROFILE", tc.profile)) return false;

  /* 7b. Retired v0.1.0 Tier-1 env vars: emit explicit deprecation warnings and preserve fallback
   *     semantics when the canonical replacement variable is not set. */
  auto apply_deprecated_disable = [&](const char* old_var, const char* new_var, bool& target) -> bool {
    std::string old_val;
    if (!resolve_env(old_var, old_val)) return true;
    bool disabled = false;
    if (!try_parse_bool(old_val, disabled)) {
      err = std::string(old_var) + " expects a boolean (0/1/true/false), got '" + old_val + "'";
      return false;
    }
    std::fprintf(stderr,
                 "[Loom][Config] DEPRECATED: %s is deprecated; use %s=%d instead.\n",
                 old_var, new_var, disabled ? 0 : 1);
    std::string canonical_val;
    if (!resolve_env(new_var, canonical_val)) {
      target = !disabled;
    }
    return true;
  };
  if (!apply_deprecated_disable("LOOM_DISABLE_DFLASH2", "LOOM_QWEN4_DFLASH2", tc.qwen4_dflash2)) return false;
  if (!apply_deprecated_disable("LOOM_QWEN4_DISABLE_DFLASH2", "LOOM_QWEN4_DFLASH2", tc.qwen4_dflash2)) return false;
  if (!apply_deprecated_disable("LOOM_QWEN4_DISABLE_MTP", "LOOM_QWEN4_MTP", tc.qwen4_mtp)) return false;
  if (!apply_deprecated_disable("LOOM_DSV41_DISABLE_DSPARK", "LOOM_DSV41_DSPARK", tc.dsv41_dspark)) return false;
  if (!apply_deprecated_disable("LOOM_HY4_DISABLE_DFLY2", "LOOM_HY4_DFLY2", tc.hy4_dfly2)) return false;
  if (resolve_env("LOOM_PREFIX_CACHE_MB", s)) {
    double mb = 0.0;
    if (!try_parse_double(s, mb) || mb < 0.0 || mb > kMaxSafeGib * 1024.0) {
      err = "LOOM_PREFIX_CACHE_MB expects a finite number >= 0, got '" + s + "'";
      return false;
    }
    std::fprintf(stderr,
                 "[Loom][Config] DEPRECATED: LOOM_PREFIX_CACHE_MB is deprecated; use LOOM_PREFIX_CACHE_GIB instead.\n");
    std::string canonical_val;
    if (!resolve_env("LOOM_PREFIX_CACHE_GIB", canonical_val)) {
      tc.prefix_cache_gib = mb / 1024.0;
    }
  }
  if (resolve_env("LOOM_SHUTTLE_PROFILE", s)) {
    std::fprintf(stderr,
                 "[Loom][Config] DEPRECATED: LOOM_SHUTTLE_PROFILE='%s' is retired; hardware budgets are "
                 "auto-calibrated (override with LOOM_VRAM_BUDGET_GIB / LOOM_RAM_BUDGET_GIB).\n",
                 s.c_str());
  }

  /* 8. Internal Overrides (strict precedence: CLI overrides[] > OS Env LOOM_OVERRIDES > TOML [overrides]) */
  std::unordered_map<std::string, std::string> merged_overrides;
  if (toml != nullptr) {
    for (const auto& kv : toml->internal_overrides) {
      merged_overrides[kv.first] = kv.second;
    }
  }
  if (resolve_env("LOOM_OVERRIDES", s)) {
    if (!parse_override_list_str(s, merged_overrides, err)) return false;
  }
  bool cli_set_tier_spec = false;
  if (cli_cfg != nullptr && cli_cfg->num_overrides > 0u) {
    if (!cli_cfg->overrides) {
      err = "LoomEngineConfig.overrides must be non-NULL when num_overrides > 0";
      return false;
    }
    for (uint32_t i = 0; i < cli_cfg->num_overrides; ++i) {
      const auto& ov = cli_cfg->overrides[i];
      if (!ov.key || ov.key[0] == '\0' || !ov.value || ov.value[0] == '\0') {
        err = "LoomEngineConfig.overrides[" + std::to_string(i) + "] must have non-empty key and value";
        return false;
      }
      const std::string k = lower_copy(trim_copy(ov.key));
      if (k == "tier_spec") cli_set_tier_spec = true;
      merged_overrides[k] = trim_copy(ov.value);
    }
  }
  for (const auto& kv : merged_overrides) {
    if (!apply_internal_override(kv.first, kv.second, tc, err)) return false;
  }
  if (cli_set_tier_spec && tc.tier_spec.has_value()) {
    tc.dsv41_tier_spec = tc.tier_spec;
  }

  /* 9. Explicit CLI overrides from LoomEngineConfig (highest precedence: CLI > Env > TOML > Default) */
  if (cli_cfg != nullptr) {
    const uint32_t f = cli_cfg->set_flags;
    if ((f & LOOM_CFG_HAS_DEVICE_ID) != 0u) {
      if (cli_cfg->device_id < 0 || cli_cfg->device_id > 1024) {
        err = "CLI device_id must be in [0, 1024], got " + std::to_string(cli_cfg->device_id);
        return false;
      }
      tc.cuda_device = cli_cfg->device_id;
    }
    if ((f & LOOM_CFG_HAS_VRAM_BUDGET) != 0u) {
      if (!std::isfinite(cli_cfg->vram_budget_gib) || cli_cfg->vram_budget_gib <= 0.0 ||
          cli_cfg->vram_budget_gib > kMaxSafeGib) {
        err = "CLI vram_budget_gib must be finite in (0, 1048576]";
        return false;
      }
      tc.vram_budget_gib = cli_cfg->vram_budget_gib;
    }
    if ((f & LOOM_CFG_HAS_RAM_BUDGET) != 0u) {
      if (!std::isfinite(cli_cfg->ram_budget_gib) || cli_cfg->ram_budget_gib <= 0.0 ||
          cli_cfg->ram_budget_gib > kMaxSafeGib) {
        err = "CLI ram_budget_gib must be finite in (0, 1048576]";
        return false;
      }
      tc.ram_budget_gib = cli_cfg->ram_budget_gib;
    }
    if ((f & LOOM_CFG_HAS_DENSE_QUANT) != 0u) {
      if (!cli_cfg->dense_quant || cli_cfg->dense_quant[0] == '\0') {
        err = "CLI dense_quant must be non-empty when LOOM_CFG_HAS_DENSE_QUANT is set";
        return false;
      }
      const std::string dq = lower_copy(trim_copy(cli_cfg->dense_quant));
      if (dq != "bf16" && dq != "fp8") {
        err = "CLI dense_quant must be 'bf16' or 'fp8', got '" + dq + "'";
        return false;
      }
      tc.qwen4_dense_quant = dq;
    }
    if ((f & LOOM_CFG_HAS_DRAFT_DIR) != 0u) {
      if (!cli_cfg->draft_model_dir || cli_cfg->draft_model_dir[0] == '\0') {
        err = "CLI draft_model_dir must be non-empty when LOOM_CFG_HAS_DRAFT_DIR is set";
        return false;
      }
      tc.dflash2_dir = cli_cfg->draft_model_dir;
    }
    if ((f & LOOM_CFG_HAS_AUTO_WARMUP) != 0u) {
      tc.auto_warmup = cli_cfg->auto_warmup;
    }
  }

  out = std::move(tc);
  return true;
}

/* Authoritative registry of all public LOOM_* runtime environment variables.
 * Every entry MUST be documented in docs/TUNING.md (enforced by scripts/perf_lint.py). */
constexpr TuningVarMeta kTuningRegistry[] = {
    /* ==================== Tier 1: Stable (TOML + Supported Runtime Env) ==================== */
    {"LOOM_AUTO_WARMUP", TuningCategory::kStable, "1", "shuttle.auto_warmup", "shuttle",
     "Run automatic multi-domain warmup on cold start when no hotset profile exists."},
    {"LOOM_CACHE_DIR", TuningCategory::kStable, "auto", "", "engine",
     "Override user cache root directory for persistent hotset and Engram map files (never falls back to /tmp)."},
    {"LOOM_CUDA_DEVICE", TuningCategory::kStable, "0", "engine.device_id", "engine",
     "Select GPU device index (overridden by CLI --device)."},
    {"LOOM_CUDA_GRAPH", TuningCategory::kStable, "1", "engine.cuda_graph", "engine",
     "Enable CUDA Graph capture/replay for decode and drafter paths (0 disables)."},
    {"LOOM_DFLASH2_DIR", TuningCategory::kStable, "auto", "qwen4.dflash2_dir", "qwen4, muse",
     "Explicit directory path for a Qwen4 or Muse Glimmer 1.5 DFlash2 speculative draft model."},
    {"LOOM_DSV41_1LA", TuningCategory::kStable, "auto", "dsv41.l1_lookahead", "dsv41",
     "Maximum 1-layer-ahead L2-to-L1 expert prefetch width (0..16) for DeepSeek-V4.1."},
    {"LOOM_DSV41_DSPARK", TuningCategory::kStable, "1", "dsv41.dspark", "dsv41",
     "Enable DeepSeek-V4.1 DSpark speculative drafter (0 disables)."},
    {"LOOM_DSV41_L3_LOOKAHEAD_K", TuningCategory::kStable, "auto", "dsv41.l3_lookahead_k", "dsv41",
     "Number of experts prefetched per layer from L3 NVMe into L2 RAM for DeepSeek-V4.1 (0..16)."},
    {"LOOM_DSV41_TIER_SPEC", TuningCategory::kStable, "1", "dsv41.tier_spec", "dsv41",
     "Enable tier-aware speculative prefix controller for DeepSeek-V4.1."},
    {"LOOM_ENGRAM_CACHE_MB", TuningCategory::kStable, "auto", "", "engram",
     "Host RAM LRU cache budget in MiB for Engram static embedding tables (0 disables cache)."},
    {"LOOM_ENGRAM_IO_THREADS", TuningCategory::kStable, "8/16", "", "engram",
     "Worker thread count (1..64) for parallel Engram NVMe table lookups."},
    {"LOOM_HOTSET", TuningCategory::kStable, "1", "", "shuttle",
     "Enable persistent Zipfian expert hotset tracking across restarts."},
    {"LOOM_HOTSET_PATH", TuningCategory::kStable, "auto", "", "shuttle",
     "Explicit file path for persistent expert hotset profile."},
    {"LOOM_HY4_DFLY2", TuningCategory::kStable, "1", "hy4.dfly2", "hy4",
     "Enable Hy4-Flash DFly2 speculative drafter (0 disables)."},
    {"LOOM_HY4_LOWBIT_KV", TuningCategory::kStable, "1", "hy4.lowbit_kv", "hy4",
     "Enable OCP MXFP8 KV cache compression for Hy4-Flash."},
    {"LOOM_HY4_VISION", TuningCategory::kStable, "1", "hy4.vision", "hy4",
     "Enable native Hy4 / Hy4.1-Flash vision encoder for multimodal image inputs (0 disables)."},
    {"LOOM_L2_EXPERT_GIB", TuningCategory::kStable, "auto", "", "shuttle",
     "Explicit L2 pinned host RAM budget in GiB for MoE experts."},
    {"LOOM_L3_CACHE_DIR", TuningCategory::kStable, "", "shuttle.l3_cache_dir", "shuttle",
     "Directory for persistent L3 Radix KV cache and expert profile files."},
    {"LOOM_L3_IO_THREADS", TuningCategory::kStable, "auto", "", "shuttle",
     "Number of O_DIRECT worker threads (1..32) for Shuttle L3 NVMe expert reads."},
    {"LOOM_L3_PREFIX_GIB", TuningCategory::kStable, "8.0", "", "shuttle",
     "Persistent L3 NVMe capacity budget in GiB for spilled Radix KV prefix blocks."},
    {"LOOM_LOADER_THREADS", TuningCategory::kStable, "8", "", "engine",
     "Parallel host thread count (1..32) for safetensors loading and packing."},
    {"LOOM_MAX_ACTIVE_SEQS", TuningCategory::kStable, "8/32", "", "engine",
     "Maximum concurrent active sequences supported by the engine (1..1024)."},
    {"LOOM_MAX_SEQ_LEN", TuningCategory::kStable, "auto", "", "engine",
     "Cap maximum sequence context length (>=256, clamped to model maximum)."},
    {"LOOM_PIN_DRIVER_THREAD", TuningCategory::kStable, "0", "", "engine",
     "Opt in to pinning the caller driver thread to core 0 on Linux."},
    {"LOOM_PREFIX_CACHE_GIB", TuningCategory::kStable, "auto", "engine.prefix_cache_gib", "engine",
     "Host RAM budget in GiB for the Radix KV prefix cache (0 disables)."},
    {"LOOM_QWEN4_BATCH_MIN_B", TuningCategory::kStable, "4", "qwen4.batch_min_b", "qwen4",
     "Minimum active batch size to enter Qwen4 batched decode path (2..32)."},
    {"LOOM_QWEN4_DENSE_QUANT", TuningCategory::kStable, "bf16", "qwen4.dense_quant", "qwen4",
     "Dense backbone precision for Qwen4 (bf16 or fp8)."},
    {"LOOM_QWEN4_DFLASH2", TuningCategory::kStable, "1", "qwen4.dflash2", "qwen4, muse",
     "Enable Qwen4 and Muse Glimmer 1.5 DFlash2 speculative drafter auto-discovery/loading (0 disables)."},
    {"LOOM_QWEN4_DFLASH2_MAX_CTX", TuningCategory::kStable, "auto", "qwen4.dflash2_max_ctx", "qwen4",
     "Maximum context length (2048..1048576) for Qwen4 DFlash2 draft KV cache."},
    {"LOOM_QWEN4_DFLASH2_MIN_PROB", TuningCategory::kStable, "auto", "qwen4.dflash2_min_prob", "qwen4",
     "Minimum cumulative draft probability cutoff [0, 1] for Qwen4 DFlash2."},
    {"LOOM_QWEN4_KV_FP8", TuningCategory::kStable, "1", "qwen4.kv_fp8", "qwen4",
     "Enable FP8 QSA KV cache storage for Qwen4."},
    {"LOOM_QWEN4_MTP", TuningCategory::kStable, "1", "qwen4.mtp", "qwen4",
     "Enable Qwen4 built-in MTP speculative head (0 disables)."},
    {"LOOM_QWEN4_VISION", TuningCategory::kStable, "1", "qwen4.vision", "qwen4",
     "Enable native Qwen4 vision encoder for multimodal image inputs (0 disables)."},
    {"LOOM_RAM_BUDGET_GIB", TuningCategory::kStable, "auto", "shuttle.ram_budget_gib", "shuttle",
     "Cap total Shuttle L2 host RAM budget in GiB."},
    {"LOOM_SHUTTLE_HOTSET_PROFILE", TuningCategory::kStable, "", "shuttle.hotset_profile_path", "shuttle",
     "Path to a saved Shuttle hot-expert heat profile for prewarm."},
    {"LOOM_SHUTTLE_LAZY_EXCLUSIVE", TuningCategory::kStable, "auto", "shuttle.lazy_exclusive", "shuttle",
     "Enable lazy-exclusive L1/L2 eviction policy under ShuttlePaging."},
    {"LOOM_SHUTTLE_PREWARM_GIB", TuningCategory::kStable, "16.0", "", "shuttle",
     "Budget in GiB for initial L3-to-L2 expert prewarm on startup."},
    {"LOOM_VRAM_BUDGET_GIB", TuningCategory::kStable, "auto", "shuttle.vram_budget_gib", "shuttle",
     "Cap Shuttle L1 GPU VRAM budget in GiB."},
    {"LOOM_VRAM_HEADROOM_MIB", TuningCategory::kStable, "auto", "", "shuttle",
     "Minimum free GPU VRAM headroom in MiB (>=256) reserved by BusCalibrator."},
    {"LOOM_WARMUP_TOKENS", TuningCategory::kStable, "512", "", "shuttle",
     "Token budget (128..1024, clamped to model max_seq_len) for automatic startup warmup."},

    /* ==================== Tier 2: Internal Overrides Escape Hatch ==================== */
    {"LOOM_OVERRIDES", TuningCategory::kExperimental, "", "overrides.*", "engine",
     "Comma-separated key=value internal/ablation/kernel overrides (validated against strict allowlist)."},

    /* ==================== Tier 3: Debug (Profiling & Test Hooks) ==================== */
    {"LOOM_DSV41_STEP_PROFILING", TuningCategory::kDebug, "0", "dsv41.enable_step_profiling", "debug",
     "Enable per-step microsecond breakdown logging in DeepSeek-V4.1."},
    {"LOOM_HY4_STEP_PROFILING", TuningCategory::kDebug, "0", "hy4.enable_step_profiling", "debug",
     "Enable per-step microsecond breakdown logging in Hy4-Flash."},
    {"LOOM_PROFILE", TuningCategory::kDebug, "0", "", "debug",
     "Enable per-step microsecond profiling across supported models."},
    {"LOOM_QWEN4_STEP_PROFILING", TuningCategory::kDebug, "0", "qwen4.enable_step_profiling", "debug",
     "Enable per-step stage profiling in Qwen4."},
    {"LOOM_TEST_FAULT_INJECT", TuningCategory::kDebug, "", "", "debug",
     "Test-only deterministic fault injection hook (compiled only when LOOM_ENABLE_TEST_HOOKS=1)."},
};

/* Authoritative allowlist of validated internal override keys accepted via LOOM_OVERRIDES,
 * TOML [overrides], and LoomEngineConfig.overrides[]. */
constexpr InternalOverrideMeta kInternalOverrides[] = {
    /* Engine / Prefix / Shuttle */
    {"exclusive_l1_l2", "bool", "auto", "shuttle", "Enforce strict exclusive residency between L1 VRAM and L2 RAM."},
    {"force_l2_layers", "int", "0", "shuttle", "Force at least N dense layers into L2 host RAM for paging ablation."},
    {"force_l3_layers", "int", "0", "shuttle", "Force at least N dense layers to spill to L3 NVMe for paging ablation."},
    {"l3_lookahead_k", "int", "auto", "shuttle", "Override BusCalibrator automatic L3-to-L2 lookahead width (0..16)."},
    {"prefix_cache_mb", "int", "auto", "qwen4", "Host RAM budget in MiB for Qwen4 prefix checkpoint cache."},
    {"prefix_checkpoint_interval", "int64", "2048", "qwen4", "Token interval between Qwen4 prefix cache checkpoints (0 disables)."},
    {"shuttle_calibrate", "bool", "1", "shuttle", "Run startup PCIe/DDR bus bandwidth micro-calibration."},
    /* L1 Expert Cache Policy */
    {"cache_decay", "float", "0.95", "cache", "Exponential decay factor (0, 1] for L1 VRAM expert cache heat scores."},
    {"cache_hysteresis", "float", "0.05", "cache", "Minimum heat margin (>=0) required before evicting an L1 expert slot."},
    {"cache_no_l2_penalty", "float", "6.0", "cache", "Eviction penalty multiplier (>=1) for L1 experts not backed in L2 RAM."},
    {"cache_prefill_swap", "int", "512", "cache", "Max L1 expert cache swaps permitted per prefill chunk."},
    {"cache_promote_fill", "int", "256", "cache", "Max L1 expert promotions per step while filling empty VRAM slots."},
    {"cache_promote_k", "int", "64", "cache", "Max steady-state L1 expert promotions per decode step."},
    {"cache_touch_mode", "int", "2", "cache", "Expert cache heat touch weighting mode (0=unit, 1=unique, 2=token-weighted)."},
    {"vram_expert_cache_gib", "float", "auto", "cache", "Explicit L1 VRAM expert cache budget in GiB (0 disables)."},
    {"vram_expert_cache_slots", "int", "auto", "cache", "Explicit L1 VRAM expert cache capacity in slots (overrides GiB)."},
    /* Engram / Shared MoE / Speculative / Diagnostics */
    {"dualbus_l1_promote", "bool", "1", "dsv41", "Allow dual-bus GPU-streamed L2 experts to promote into L1 VRAM."},
    {"engram", "bool", "1", "dsv41", "Enable loading Engram static lookup tables (0 disables for ablation)."},
    {"l2_gpu_split", "int", "auto", "dsv41", "Explicit percentage (0..80) of L2 MoE work dispatched to GPU."},
    {"mtp_touch_mult", "float", "2.5", "dsv41", "L1 cache heat multiplier applied to MTP expert touches."},
    {"path_b_min_t", "int", "24", "engine", "Minimum token count T to switch MoE dispatch to bulk Path B staging."},
    {"profile_layers", "bool", "0", "debug", "Enable per-layer breakdown telemetry in Hy4-Flash."},
    {"spec_cache_isolation", "int", "1", "dsv41", "Speculative draft cache isolation mode (0=none, 1=L1+L2, 2=L2, 3=L1)."},
    {"tier_spec", "bool", "1", "dsv41", "Global override for tier-aware speculative controller."},
    {"tier_spec_marginal", "bool", "1", "dsv41", "Treat DSpark confidence head outputs as marginal probabilities."},
    {"tier_spec_rej_floor", "float", "2.0", "speculative", "Warm L3 tail risk floor (>=0) for rejected draft tokens."},
    /* DeepSeek-V4.1 internal */
    {"dsv41_1la_l1_promote", "bool", "1", "dsv41", "Allow 1-layer-ahead prefetched experts to promote directly into L1."},
    {"dsv41_1la_min_conf2", "int", "5", "dsv41", "Minimum router confidence score for slot-2 1-layer-ahead prefetch."},
    {"dsv41_1la_stats", "bool", "0", "debug", "Print DeepSeek-V4.1 1-layer-ahead prefetch precision stats on shutdown."},
    {"dsv41_1la_t1", "int", "1", "dsv41", "Maximum 1-layer-ahead prefetch width when T=1 in DeepSeek-V4.1."},
    {"dsv41_1la_t1_min_conf", "int", "2", "dsv41", "Minimum confidence score for T=1 1-layer-ahead prefetch."},
    {"dsv41_conf_thresh", "float", "auto", "dsv41", "Static confidence threshold in [0, 1) for DSpark draft pruning."},
    {"dsv41_dump_logits", "string", "", "debug", "File prefix for dumping DeepSeek-V4.1 raw FP32 logits per step."},
    {"dsv41_fastprof", "bool", "0", "debug", "Enable lightweight stage profiling in DeepSeek-V4.1."},
    {"dsv41_force_mtp", "bool", "0", "dsv41", "Force loading DeepSeek-V4.1 MTP/DSpark weights with truncated max_layers."},
    {"dsv41_l2_single_gpu", "bool", "0", "dsv41", "Disable dual-bus L2 split and route all L2 experts to GPU."},
    {"dsv41_l3_1la", "int", "auto", "dsv41", "1-layer-ahead L3 NVMe prefetch width (0..4) for DeepSeek-V4.1."},
    {"dsv41_l3_lookahead_min_w", "float", "0.25", "dsv41", "Minimum router weight threshold for L3 lookahead prefetch."},
    {"dsv41_prewarm_mtp_l2", "bool", "1", "dsv41", "Prewarm DeepSeek-V4.1 MTP experts into L2 RAM on startup."},
    /* Hy4-Flash & DFly2 internal */
    {"adaptive_k", "bool", "1", "hy4", "Enable adaptive speculative draft length selection in Hy4-Flash."},
    {"backbone_fp8", "bool", "1", "hy4", "Use FP8 weights for Hy4-Flash dense backbone projections."},
    {"batch_adaptive_k", "bool", "1", "hy4", "Enable batch-size-aware adaptive draft length in Hy4-Flash."},
    {"conf_adaptive_k", "bool", "1", "hy4", "Use drafter token confidence to prune speculative tree depth."},
    {"cpu_emulate_w4a4", "bool", "1", "hy4", "For NVFP4, emulate GPU W4A4 on CPU. For Hy4.1 INT4 routed experts, use W4A8 on both CPU and GPU (1, cross-tier 0-ULP); 0 switches both tiers to approximate W4A16 (BF16 activations) ablation mode without a cross-tier 0-ULP guarantee."},
    {"decode_nvfp4_moe", "bool", "1", "hy4", "Enable fused SM120 NVFP4 small-M decode MoE kernel in Hy4-Flash."},
    {"dfly2_fp8", "bool", "1", "speculative", "Enable FP8 dense projections in DFly2 speculative drafter."},
    {"dfly2_lm_head_nvfp4", "bool", "1", "speculative", "Enable NVFP4 draft LM head for DFly2 speculative drafter."},
    {"embed_vram", "bool", "0", "hy4", "Place Hy4-Flash embedding table in GPU VRAM instead of pinned host UVA."},
    {"hisparse_hot_cap", "int", "auto", "hy4", "Maximum hot KV token capacity in Hy4-Flash HiSparse attention."},
    {"hisparse_threshold", "int", "2048", "hy4", "Sequence length threshold to activate HiSparse sparse KV selection."},
    {"hy4_dualbus_pct", "int", "auto", "hy4", "Explicit percentage (0..90) of L2 MoE experts offloaded to GPU."},
    {"kv_b_fp8", "bool", "1", "hy4", "Use FP8 KV-B projection weights in Hy4-Flash."},
    {"kv_prefetch", "bool", "1", "hy4", "Enable asynchronous host-to-device KV prefetch in Hy4-Flash."},
    {"layer_major_prefill", "string", "auto", "hy4", "Control layer-major prefill scheduling (0/1/auto/full)."},
    {"lm_head_f32", "bool", "0", "hy4", "Compute Hy4-Flash LM head in FP32 for precision ablation."},
    {"lm_head_fp8", "bool", "0", "hy4", "Compute Hy4-Flash LM head in FP8 for throughput ablation."},
    {"lookahead_k", "int", "auto", "hy4", "Explicit 1-layer-ahead MoE prefetch width (0..4) in Hy4-Flash."},
    {"lookahead_moe", "bool", "1", "hy4", "Enable 1-layer-ahead MoE expert prefetch in Hy4-Flash."},
    {"tree_spec", "bool", "1", "hy4", "Enable speculative tree verification in Hy4-Flash."},
    /* Qwen4 internal */
    {"ple_cache_mb", "int", "auto", "qwen4", "Host LRU cache budget in MiB for Qwen4 per-layer embeddings (PLE)."},
    {"ple_direct_io", "bool", "auto", "qwen4", "Use O_DIRECT unbuffered reads for Qwen4 L3 PLE lookups."},
    {"qwen4_cuda_graph", "bool", "auto", "qwen4", "Enable CUDA Graph capture/replay for Qwen4 decode."},
    {"qwen4_dflash2_bf16_lmhead", "bool", "0", "qwen4", "Force BF16 LM head for Qwen4 DFlash2 draft steps."},
    {"qwen4_dflash2_dense_quant", "string", "auto", "qwen4", "Override dense precision for Qwen4 DFlash2 (auto/bf16/fp8/mxfp8)."},
    {"qwen4_dflash2_nvfp4_lmhead", "bool", "0", "qwen4", "Opt in to NVFP4 draft LM head for Qwen4 DFlash2."},
    {"qwen4_embed_in_ram", "bool", "0", "qwen4", "Keep Qwen4 embedding table in host RAM instead of L3 on-demand reads."},
    {"qwen4_force_l1_cache", "bool", "0", "qwen4", "Force Qwen4 L1 VRAM expert cache path even when full model fits."},
    {"qwen4_l1_indirect", "bool", "1", "qwen4", "Enable GPU-indirect L1 expert slot indirection table for Qwen4."},
    {"qwen4_l3_lookahead", "int", "auto", "qwen4", "Number of experts prefetched from L3 NVMe per layer for Qwen4."},
    {"qwen4_l3_lookahead_minw", "float", "auto", "qwen4", "Minimum router weight threshold for Qwen4 L3 lookahead prefetch."},
    {"qwen4_lmhead_quant", "string", "auto", "qwen4", "Override Qwen4 target LM head precision (auto/bf16/fp8)."},
    {"qwen4_mtp_bf16", "bool", "0", "qwen4", "Force BF16 weights for Qwen4 MTP drafter layers."},
    {"qwen4_mtp_bf16_lmhead", "bool", "0", "qwen4", "Force BF16 LM head for Qwen4 MTP drafter."},
    {"qwen4_mtp_min_prob", "float", "auto", "qwen4", "Minimum cumulative probability threshold [0, 1] for Qwen4 MTP."},
    {"qwen4_mtp_nvfp4_lmhead", "bool", "0", "qwen4", "Opt in to NVFP4 draft LM head for Qwen4 MTP."},
    {"qwen4_mtp_pos_offset", "int", "auto", "qwen4", "Debug position offset override for Qwen4 MTP drafting."},
    {"qwen4_mtp_verbose", "bool", "0", "debug", "Emit verbose Qwen4 MTP and DFlash2 drafting diagnostics."},
    {"qwen4_ple_prefault", "bool", "1", "qwen4", "Prefault Qwen4 L2 PLE pages at load time."},
    {"qwen4_ple_tier", "string", "auto", "qwen4", "Explicit memory tier for Qwen4 PLE table (auto/ram/l2/nvme/l3)."},
    {"qwen4_shuttle_kv", "bool", "0", "qwen4", "Force Shuttle paged L2 KV pool in Qwen4 even when VRAM is plentiful."},
    {"qwen4_sm120_mxfp8", "bool", "1", "qwen4", "Enable SM120 MXFP8 decode GEMM fast path in Qwen4."},
    {"qwen4_sm120_nvfp4_draft_lmhead", "bool", "1", "qwen4", "Enable SM120 NVFP4 draft-only LM head quantization in Qwen4."},
    {"qwen4_v2_pools", "bool", "1", "qwen4", "Enable Qwen4 V2 paged KV and recurrent state pools for batched decode."},
    {"shuttle_kv_l2_pages", "int64", "auto", "qwen4", "Explicit L2 host page count (0..32768) for Qwen4 Shuttle KV pool."},
    /* Kernel ablation switches (pushed into LoomKernelConfig at engine init) */
    {"bf16_tc_decode", "bool", "1", "kernels", "Enable BF16 TensorCore small-M decode GEMM kernel."},
    {"bf16_tc_gsk", "bool", "1", "kernels", "Enable BF16 TensorCore grid split-K decode GEMM path."},
    {"bf16_tc_lmhead", "bool", "0", "kernels", "Opt in to BF16 TensorCore decode GEMM for LM head projection."},
    {"dsv41_strict_tc", "int", "1", "kernels", "DeepSeek-V4.1 MXFP4 TensorCore mode (0=scalar, 1=TC+DoubleSingle, 2=TC+FP64)."},
    {"ihc_split", "bool", "1", "kernels", "Enable split-16 IHC fused norm+RoPE kernel variant."},
    {"qwen4_fp8_moe_tc", "bool", "1", "kernels", "Enable FP8 small-M MoE BF16-TC kernel for Qwen4."},
    {"qwen4_moe_w4a4", "bool", "1", "kernels", "Enable W4A4 quantized MoE decode kernel for Qwen4."},
    {"sm120_fp4_tc_decode", "bool", "1", "kernels", "Enable SM120 FP4 TensorCore decode MoE kernel."},
    {"sm120_fp8_prefill_tc", "bool", "1", "kernels", "Enable SM120 FP8 cuBLASLt prefill TensorCore path."},
    {"sm120_mxfp8_decode", "bool", "1", "kernels", "Enable SM120 MXFP8 decode GEMM kernel."},
};

}  // namespace

bool TuningConfig::parse(const LoomEngineConfig* cli_cfg,
                         const LoomTomlConfig* toml,
                         TuningConfig& out,
                         std::string& err) {
  return parse_tuning_strict(
      [](const char* name, std::string& val_out) -> bool {
        if (const char* s = env_raw(name); s != nullptr) {
          val_out = s;
          return true;
        }
        return false;
      },
      toml, cli_cfg, /*allow_active_toml_fallback=*/true, out, err);
}

bool TuningConfig::parse_overrides(
    const std::unordered_map<std::string, std::string>& env_overrides,
    const LoomTomlConfig* toml,
    TuningConfig& out,
    std::string& err,
    const LoomEngineConfig* cli_cfg) {
  return parse_tuning_strict(
      [&env_overrides](const char* name, std::string& val_out) -> bool {
        if (!name || name[0] == '\0') return false;
        auto it = env_overrides.find(name);
        if (it != env_overrides.end() && !it->second.empty()) {
          val_out = it->second;
          return true;
        }
        return false;
      },
      toml, cli_cfg, /*allow_active_toml_fallback=*/false, out, err);
}

TuningConfig TuningConfig::from_env_and_toml(const LoomTomlConfig* toml) {
  TuningConfig tc{};
  std::string err;
  if (!parse(nullptr, toml, tc, err)) {
    std::fprintf(stderr, "[Loom][Config] Error parsing tuning config: %s\n", err.c_str());
    return TuningConfig{};
  }
  return tc;
}

const TuningVarMeta* TuningConfig::registry(size_t* out_count) {
  constexpr size_t kCount = sizeof(kTuningRegistry) / sizeof(kTuningRegistry[0]);
  if (out_count) *out_count = kCount;
  return kTuningRegistry;
}

const TuningVarMeta* TuningConfig::find_meta(const char* env_name) {
  if (!env_name || env_name[0] == '\0') return nullptr;
  size_t n = 0;
  const TuningVarMeta* reg = registry(&n);
  for (size_t i = 0; i < n; ++i) {
    if (std::strcmp(reg[i].name, env_name) == 0) {
      return &reg[i];
    }
  }
  return nullptr;
}

const char* TuningConfig::category_name(TuningCategory cat) {
  switch (cat) {
    case TuningCategory::kStable: return "Stable";
    case TuningCategory::kExperimental: return "Experimental";
    case TuningCategory::kDebug: return "Debug";
  }
  return "Unknown";
}

const InternalOverrideMeta* TuningConfig::override_registry(size_t* out_count) {
  constexpr size_t kCount = sizeof(kInternalOverrides) / sizeof(kInternalOverrides[0]);
  if (out_count) *out_count = kCount;
  return kInternalOverrides;
}

const InternalOverrideMeta* TuningConfig::find_override_meta(const char* key) {
  if (!key || key[0] == '\0') return nullptr;
  size_t n = 0;
  const InternalOverrideMeta* reg = override_registry(&n);
  for (size_t i = 0; i < n; ++i) {
    if (std::strcmp(reg[i].key, key) == 0) {
      return &reg[i];
    }
  }
  return nullptr;
}

std::shared_ptr<const TuningConfig> try_active_tuning_config() {
  if (!active_tuning_present().load(std::memory_order_acquire)) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(active_tuning_mutex());
  const auto& stack = active_tuning_stack();
  return stack.empty() ? nullptr : stack.back().cfg;
}

bool try_active_cache_touch_mode(int32_t& out_mode) noexcept {
  const int64_t v = active_touch_mode_atom().load(std::memory_order_acquire);
  if (v == kTouchModeUnset) return false;
  out_mode = static_cast<int32_t>(v);
  return true;
}

TuningConfig current_tuning_config() {
  if (auto active = try_active_tuning_config()) {
    return *active;
  }
  return TuningConfig::from_env_and_toml(nullptr);
}

ScopedTuningConfig::ScopedTuningConfig(const TuningConfig& cfg) {
  auto shared = std::make_shared<const TuningConfig>(cfg);
  std::lock_guard<std::mutex> lk(active_tuning_mutex());
  token_ = next_tuning_token()++;
  ActiveTuningSlot slot{};
  slot.token = token_;
  slot.cfg = std::move(shared);
  auto& stack = active_tuning_stack();
  stack.push_back(std::move(slot));
  active_touch_mode_atom().store(static_cast<int64_t>(stack.back().cfg->cache_touch_mode),
                                 std::memory_order_release);
  active_tuning_present().store(true, std::memory_order_release);
}

ScopedTuningConfig::~ScopedTuningConfig() {
  reset();
}

ScopedTuningConfig::ScopedTuningConfig(ScopedTuningConfig&& other) noexcept : token_(other.token_) {
  other.token_ = 0;
}

ScopedTuningConfig& ScopedTuningConfig::operator=(ScopedTuningConfig&& other) noexcept {
  if (this != &other) {
    reset();
    token_ = other.token_;
    other.token_ = 0;
  }
  return *this;
}

void ScopedTuningConfig::reset() {
  if (token_ == 0) return;
  std::shared_ptr<const TuningConfig> retired;
  {
    std::lock_guard<std::mutex> lk(active_tuning_mutex());
    auto& stack = active_tuning_stack();
    for (auto it = stack.begin(); it != stack.end(); ++it) {
      if (it->token == token_) {
        retired = std::move(it->cfg);
        stack.erase(it);
        break;
      }
    }
    if (stack.empty()) {
      active_touch_mode_atom().store(kTouchModeUnset, std::memory_order_release);
      active_tuning_present().store(false, std::memory_order_release);
    } else {
      active_touch_mode_atom().store(static_cast<int64_t>(stack.back().cfg->cache_touch_mode),
                                     std::memory_order_release);
      active_tuning_present().store(true, std::memory_order_release);
    }
    token_ = 0;
  }
}

}  // namespace loom::runtime
