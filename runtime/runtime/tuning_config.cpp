#include "runtime/tuning_config.hpp"

#include "runtime/env_util.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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

enum class LookupSource { kNone, kToml, kEnv };

template <typename LookupFn>
TuningConfig parse_tuning_impl(LookupFn&& resolve_src) {
  TuningConfig tc{};
  std::string s;

  auto resolve = [&](const char* name, std::string& out) -> bool {
    return resolve_src(name, out) != LookupSource::kNone;
  };
  auto get_str = [&](const char* name) -> std::string {
    s.clear();
    return resolve(name, s) ? s : std::string();
  };
  auto get_str_alias = [&](const char* primary, const char* legacy) -> std::string {
    std::string a, b;
    const LookupSource sa = resolve_src(primary, a);
    const LookupSource sb = resolve_src(legacy, b);
    if (sa == LookupSource::kEnv && sb == LookupSource::kEnv && a != b) {
      std::fprintf(stderr,
                   "[Loom][Config] Warning: conflicting env vars %s='%s' and %s='%s'; using %s\n",
                   primary, a.c_str(), legacy, b.c_str(), primary);
    }
    if (sa == LookupSource::kEnv) return a;
    if (sb == LookupSource::kEnv) return b;
    if (sa == LookupSource::kToml) return a;
    if (sb == LookupSource::kToml) return b;
    return std::string();
  };
  auto get_bool = [&](const char* name, bool def) -> bool {
    s.clear();
    return resolve(name, s) ? parse_bool_str(s) : def;
  };
  auto get_bool_alias = [&](const char* primary, const char* legacy, bool def) -> bool {
    std::string a, b;
    const LookupSource sa = resolve_src(primary, a);
    const LookupSource sb = resolve_src(legacy, b);
    if (sa == LookupSource::kEnv && sb == LookupSource::kEnv &&
        parse_bool_str(a) != parse_bool_str(b)) {
      std::fprintf(stderr,
                   "[Loom][Config] Warning: conflicting env vars %s=%s and %s=%s; using %s\n",
                   primary, a.c_str(), legacy, b.c_str(), primary);
    }
    if (sa == LookupSource::kEnv) return parse_bool_str(a);
    if (sb == LookupSource::kEnv) return parse_bool_str(b);
    if (sa == LookupSource::kToml) return parse_bool_str(a);
    if (sb == LookupSource::kToml) return parse_bool_str(b);
    return def;
  };
  auto get_pos_or_dis = [&](const char* pos_env, const char* dis_env, const char* dis_env2,
                            bool default_enabled) -> bool {
    std::string vp, vd1, vd2;
    const LookupSource sp = resolve_src(pos_env, vp);
    const LookupSource sd1 = resolve_src(dis_env, vd1);
    const LookupSource sd2 = dis_env2 ? resolve_src(dis_env2, vd2) : LookupSource::kNone;
    if (sp == LookupSource::kEnv) {
      const bool enabled = parse_bool_str(vp);
      if (sd1 == LookupSource::kEnv && enabled != !parse_bool_str(vd1)) {
        std::fprintf(stderr,
                     "[Loom][Config] Warning: conflicting env vars %s=%s and %s=%s; using %s\n",
                     pos_env, vp.c_str(), dis_env, vd1.c_str(), pos_env);
      }
      if (sd2 == LookupSource::kEnv && enabled != !parse_bool_str(vd2)) {
        std::fprintf(stderr,
                     "[Loom][Config] Warning: conflicting env vars %s=%s and %s=%s; using %s\n",
                     pos_env, vp.c_str(), dis_env2, vd2.c_str(), pos_env);
      }
      return enabled;
    }
    if (sd1 == LookupSource::kEnv) {
      const bool disabled = parse_bool_str(vd1);
      if (sd2 == LookupSource::kEnv && disabled != parse_bool_str(vd2)) {
        std::fprintf(stderr,
                     "[Loom][Config] Warning: conflicting env vars %s=%s and %s=%s; using %s\n",
                     dis_env, vd1.c_str(), dis_env2, vd2.c_str(), dis_env);
      }
      return !disabled;
    }
    if (sd2 == LookupSource::kEnv) return !parse_bool_str(vd2);
    if (sp == LookupSource::kToml) return parse_bool_str(vp);
    if (sd1 == LookupSource::kToml) return !parse_bool_str(vd1);
    if (sd2 == LookupSource::kToml) return !parse_bool_str(vd2);
    return default_enabled;
  };
  auto get_opt_bool = [&](const char* name) -> std::optional<bool> {
    s.clear();
    if (!resolve(name, s)) return std::nullopt;
    return parse_bool_str(s);
  };
  auto get_int = [&](const char* name, int32_t def) -> int32_t {
    s.clear();
    int32_t v = 0;
    return (resolve(name, s) && try_parse_int32(s, v)) ? v : def;
  };
  auto get_opt_int = [&](const char* name) -> std::optional<int32_t> {
    s.clear();
    int32_t v = 0;
    if (!resolve(name, s) || !try_parse_int32(s, v)) return std::nullopt;
    return v;
  };
  auto get_opt_long = [&](const char* name) -> std::optional<int64_t> {
    s.clear();
    int64_t v = 0;
    if (!resolve(name, s) || !try_parse_int64(s, v)) return std::nullopt;
    return v;
  };
  auto get_double_nonneg = [&](const char* name, double def, double max_val = std::numeric_limits<double>::max()) -> double {
    s.clear();
    double v = 0.0;
    if (!resolve(name, s) || !try_parse_double(s, v)) return def;
    return (v >= 0.0 && v <= max_val) ? v : def;
  };
  auto get_opt_double_pos = [&](const char* name, double max_val = std::numeric_limits<double>::max()) -> std::optional<double> {
    s.clear();
    double v = 0.0;
    if (!resolve(name, s) || !try_parse_double(s, v)) return std::nullopt;
    if (v > 0.0 && v <= max_val) return v;
    return std::nullopt;
  };
  auto get_opt_double_nonneg = [&](const char* name, double max_val = std::numeric_limits<double>::max()) -> std::optional<double> {
    s.clear();
    double v = 0.0;
    if (!resolve(name, s) || !try_parse_double(s, v)) return std::nullopt;
    if (v >= 0.0 && v <= max_val) return v;
    return std::nullopt;
  };
  auto get_opt_gib_signed = [&](const char* name) -> std::optional<double> {
    s.clear();
    double v = 0.0;
    if (!resolve(name, s) || !try_parse_double(s, v)) return std::nullopt;
    if (v <= kMaxSafeGib) return v;
    return std::nullopt;
  };
  auto get_opt_float = [&](const char* name) -> std::optional<float> {
    s.clear();
    float v = 0.0f;
    if (!resolve(name, s) || !try_parse_float(s, v)) return std::nullopt;
    return v;
  };

  /* Engine & Loader */
  tc.cuda_device = get_int("LOOM_CUDA_DEVICE", 0);
  tc.pin_driver_thread = get_bool("LOOM_PIN_DRIVER_THREAD", false);
  if (auto lt = get_opt_int("LOOM_LOADER_THREADS"); lt.has_value() && *lt >= 1) {
    tc.loader_threads = std::min<int32_t>(*lt, 32);
  }
  tc.cache_dir = get_str("LOOM_CACHE_DIR");
  tc.max_active_seqs = get_opt_int("LOOM_MAX_ACTIVE_SEQS");
  tc.max_seq_len = get_opt_int("LOOM_MAX_SEQ_LEN");
  tc.prefix_cache_gib = get_opt_double_nonneg("LOOM_PREFIX_CACHE_GIB", kMaxSafeGib);
  tc.prefix_cache_mb = get_opt_int("LOOM_PREFIX_CACHE_MB");
  tc.prefix_checkpoint_interval = get_opt_long("LOOM_PREFIX_CHECKPOINT_INTERVAL");
  tc.cuda_graph = get_bool("LOOM_CUDA_GRAPH", true);

  /* ShuttlePaging / Memory Hierarchy */
  tc.vram_budget_gib = get_opt_double_pos("LOOM_VRAM_BUDGET_GIB", kMaxSafeGib);
  tc.ram_budget_gib = get_opt_double_pos("LOOM_RAM_BUDGET_GIB", kMaxSafeGib);
  tc.vram_headroom_mib = get_opt_int("LOOM_VRAM_HEADROOM_MIB");
  tc.l2_expert_gib = get_opt_double_pos("LOOM_L2_EXPERT_GIB", kMaxSafeGib);
  tc.l3_prefix_gib = get_double_nonneg("LOOM_L3_PREFIX_GIB", 8.0, kMaxSafeGib);
  if (auto pw = get_opt_double_nonneg("LOOM_SHUTTLE_PREWARM_GIB", kMaxSafeGib); pw.has_value()) {
    tc.shuttle_prewarm_gib_explicit = true;
    tc.shuttle_prewarm_gib = *pw;
  }
  tc.l3_io_threads = get_opt_int("LOOM_L3_IO_THREADS");
  tc.force_l2_layers = static_cast<uint32_t>(std::max<int32_t>(0, get_int("LOOM_FORCE_L2_LAYERS", 0)));
  tc.force_l3_layers = static_cast<uint32_t>(std::max<int32_t>(0, get_int("LOOM_FORCE_L3_LAYERS", 0)));
  tc.exclusive_l1_l2 = get_opt_bool("LOOM_EXCLUSIVE_L1_L2");
  tc.shuttle_lazy_exclusive = get_opt_bool("LOOM_SHUTTLE_LAZY_EXCLUSIVE");
  tc.shuttle_calibrate = get_opt_bool("LOOM_SHUTTLE_CALIBRATE");
  tc.l3_cache_dir = get_str("LOOM_L3_CACHE_DIR");
  tc.l3_lookahead_k = get_opt_int("LOOM_L3_LOOKAHEAD_K");
  tc.shuttle_profile = get_str_alias("LOOM_SHUTTLE_HOTSET_PROFILE", "LOOM_SHUTTLE_PROFILE");
  tc.expert_profile = get_str("LOOM_EXPERT_PROFILE");
  tc.expert_profile_path = get_str("LOOM_EXPERT_PROFILE_PATH");
  tc.auto_warmup = get_bool("LOOM_AUTO_WARMUP", true);
  tc.warmup_tokens = get_int("LOOM_WARMUP_TOKENS", 512);
  tc.hotset = get_bool("LOOM_HOTSET", true);
  tc.hotset_path = get_str("LOOM_HOTSET_PATH");

  /* L1 Expert Cache Policy */
  if (auto sl = get_opt_int("LOOM_VRAM_EXPERT_CACHE_SLOTS"); sl.has_value()) {
    tc.vram_expert_cache_slots = std::max<int32_t>(0, *sl);
  }
  tc.vram_expert_cache_gib = get_opt_gib_signed("LOOM_VRAM_EXPERT_CACHE_GIB");
  if (auto pk = get_opt_int("LOOM_CACHE_PROMOTE_K"); pk.has_value()) {
    tc.cache_promote_k = static_cast<uint32_t>(std::max<int32_t>(0, *pk));
  }
  if (auto pf = get_opt_int("LOOM_CACHE_PROMOTE_FILL"); pf.has_value()) {
    tc.cache_promote_fill = static_cast<uint32_t>(std::max<int32_t>(0, *pf));
  }
  if (auto ps = get_opt_int("LOOM_CACHE_PREFILL_SWAP"); ps.has_value()) {
    tc.cache_prefill_swap = static_cast<uint32_t>(std::max<int32_t>(0, *ps));
  }
  if (auto dec = get_opt_float("LOOM_CACHE_DECAY");
      dec.has_value() && std::isfinite(*dec) && *dec > 0.0f && *dec <= 1.0f) {
    tc.cache_decay = *dec;
  }
  if (auto hyst = get_opt_float("LOOM_CACHE_HYSTERESIS");
      hyst.has_value() && std::isfinite(*hyst) && *hyst >= 0.0f) {
    tc.cache_hysteresis = *hyst;
  }
  if (auto nl2 = get_opt_float("LOOM_CACHE_NO_L2_PENALTY");
      nl2.has_value() && std::isfinite(*nl2) && *nl2 >= 1.0f) {
    tc.cache_no_l2_penalty = *nl2;
  }
  tc.cache_touch_mode = get_int("LOOM_CACHE_TOUCH_MODE", 2);

  /* Engram */
  tc.engram_cache_mb = get_opt_int("LOOM_ENGRAM_CACHE_MB");
  tc.engram_io_threads = get_opt_int("LOOM_ENGRAM_IO_THREADS");
  s.clear();
  tc.skip_engram = (resolve("LOOM_SKIP_ENGRAM", s) && s == "1");

  /* Shared MoE / Speculative Dispatch */
  if (auto pb = get_opt_int("LOOM_PATH_B_MIN_T"); pb.has_value() && *pb >= 1) {
    tc.path_b_min_t = *pb;
  }
  if (auto sp = get_opt_int("LOOM_L2_GPU_SPLIT"); sp.has_value()) {
    tc.l2_gpu_split = std::clamp<int32_t>(*sp, 0, 80);
  }
  tc.tier_spec = get_opt_bool("LOOM_TIER_SPEC");
  s.clear();
  if (resolve("LOOM_TIER_SPEC_MARGINAL", s)) {
    tc.tier_spec_marginal = (s != "0");
  }
  tc.tier_spec_rej_floor = get_double_nonneg("LOOM_TIER_SPEC_REJ_FLOOR", 2.0);
  tc.spec_cache_isolation = get_opt_int("LOOM_SPEC_CACHE_ISOLATION");
  if (auto mm = get_opt_float("LOOM_MTP_TOUCH_MULT"); mm.has_value() && std::isfinite(*mm) && *mm > 0.0f) {
    tc.mtp_touch_mult = *mm;
  }
  s.clear();
  if (resolve("LOOM_DUALBUS_L1_PROMOTE", s)) {
    tc.dualbus_l1_promote = (s != "0");
  }

  /* Shared Diagnostics */
  tc.profile = get_bool("LOOM_PROFILE", false);
  tc.profile_layers = get_bool("LOOM_PROFILE_LAYERS", false);

  /* DeepSeek-V4.1-Flash */
  tc.dsv41_1la = get_opt_int("LOOM_DSV41_1LA");
  tc.dsv41_1la_t1 = get_int("LOOM_DSV41_1LA_T1", 1);
  tc.dsv41_1la_t1_min_conf = std::max<int32_t>(1, get_int("LOOM_DSV41_1LA_T1_MIN_CONF", 2));
  tc.dsv41_1la_min_conf2 = std::max<int32_t>(1, get_int("LOOM_DSV41_1LA_MIN_CONF2", 5));
  s.clear();
  if (resolve("LOOM_DSV41_1LA_L1_PROMOTE", s)) {
    tc.dsv41_1la_l1_promote = (s != "0");
  }
  s.clear();
  tc.dsv41_1la_stats = (resolve("LOOM_DSV41_1LA_STATS", s) && !s.empty() && s[0] == '1');
  tc.dsv41_l3_1la = get_opt_int("LOOM_DSV41_L3_1LA");
  tc.dsv41_l3_lookahead_k = get_opt_int("LOOM_DSV41_L3_LOOKAHEAD_K");
  if (auto mw = get_opt_float("LOOM_DSV41_L3_LOOKAHEAD_MIN_W"); mw.has_value()) {
    tc.dsv41_l3_lookahead_min_w = *mw;
  }
  if (auto ct = get_opt_float("LOOM_DSV41_CONF_THRESH");
      ct.has_value() && std::isfinite(*ct) && *ct >= 0.0f && *ct < 1.0f) {
    tc.dsv41_conf_thresh = *ct;
  }
  tc.dsv41_tier_spec = get_opt_bool("LOOM_DSV41_TIER_SPEC");
  const bool dsv41_dspark_en =
      get_pos_or_dis("LOOM_DSV41_DSPARK", "LOOM_DSV41_DISABLE_DSPARK", "LOOM_DSV41_SKIP_MTP", true);
  tc.dsv41_disable_dspark = !dsv41_dspark_en;
  tc.dsv41_skip_mtp = false;
  tc.dsv41_force_mtp = get_bool("LOOM_DSV41_FORCE_MTP", false);
  tc.dsv41_prewarm_mtp_l2 = get_bool("LOOM_DSV41_PREWARM_MTP_L2", true);
  tc.dsv41_l2_single_gpu = get_bool("LOOM_DSV41_L2_SINGLE_GPU", false);
  tc.dsv41_profile = get_bool_alias("LOOM_DSV41_STEP_PROFILING", "LOOM_DSV41_PROFILE", false);
  tc.dsv41_fastprof = get_bool("LOOM_DSV41_FASTPROF", false);
  tc.dsv41_dump_logits = get_str("LOOM_DSV41_DUMP_LOGITS");

  /* Hy4-Flash & DFly2 */
  tc.dfly2_fp8 = get_bool("LOOM_DFLY2_FP8", true);
  s.clear();
  if (resolve("LOOM_DFLY2_LM_HEAD_NVFP4", s)) {
    tc.dfly2_lm_head_nvfp4 = (s != "0");
  }
  tc.hisparse_threshold = get_opt_int("LOOM_HISPARSE_THRESHOLD");
  tc.hisparse_hot_cap = get_opt_int("LOOM_HISPARSE_HOT_CAP");
  tc.layer_major_prefill = get_str("LOOM_LAYER_MAJOR_PREFILL");
  tc.hy4_disable_dfly2 = !get_pos_or_dis("LOOM_HY4_DFLY2", "LOOM_HY4_DISABLE_DFLY2", nullptr, true);
  tc.hy4_lowbit_kv = get_bool("LOOM_HY4_LOWBIT_KV", true);
  tc.kv_lowbit = get_opt_bool("LOOM_KV_LOWBIT");
  tc.hy4_profile = get_bool_alias("LOOM_HY4_STEP_PROFILING", "LOOM_HY4_PROFILE", false);
  if (auto dp = get_opt_int("LOOM_HY4_DUALBUS_PCT"); dp.has_value()) {
    tc.hy4_dualbus_pct = std::clamp<int32_t>(*dp, 0, 90);
  }
  tc.cpu_emulate_w4a4 = get_bool("LOOM_CPU_EMULATE_W4A4", true);
  tc.lm_head_f32 = get_bool("LOOM_LM_HEAD_F32", false);
  tc.lm_head_fp8 = get_bool("LOOM_LM_HEAD_FP8", false);
  tc.backbone_fp8 = get_bool("LOOM_BACKBONE_FP8", true);
  tc.kv_b_fp8 = get_bool("LOOM_KV_B_FP8", true);
  tc.embed_vram = get_bool("LOOM_EMBED_VRAM", false);
  tc.adaptive_k = get_bool("LOOM_ADAPTIVE_K", true);
  tc.conf_adaptive_k = get_bool("LOOM_CONF_ADAPTIVE_K", true);
  tc.tree_spec = get_bool("LOOM_TREE_SPEC", true);
  tc.lookahead_moe = get_opt_bool("LOOM_LOOKAHEAD_MOE");
  if (auto lk = get_opt_int("LOOM_LOOKAHEAD_K"); lk.has_value()) {
    tc.lookahead_k = std::clamp<int32_t>(*lk, 0, 4);
  }
  tc.kv_prefetch = get_bool("LOOM_KV_PREFETCH", true);
  tc.batch_adaptive_k = get_bool("LOOM_BATCH_ADAPTIVE_K", true);
  tc.decode_nvfp4_moe = get_bool("LOOM_DECODE_NVFP4_MOE", true);

  /* Qwen4-MoE, MTP & DFlash2 */
  tc.qwen4_dense_quant = get_str("LOOM_QWEN4_DENSE_QUANT");
  tc.qwen4_lmhead_quant = get_str("LOOM_QWEN4_LMHEAD_QUANT");
  tc.dflash2_dir = get_str("LOOM_DFLASH2_DIR");
  tc.qwen4_dflash2_dir = get_str("LOOM_QWEN4_DFLASH2_DIR");
  tc.draft_model_dir = get_str("LOOM_DRAFT_MODEL_DIR");
  const bool qwen4_dflash2_en =
      get_pos_or_dis("LOOM_QWEN4_DFLASH2", "LOOM_DISABLE_DFLASH2", "LOOM_QWEN4_DISABLE_DFLASH2", true);
  tc.disable_dflash2 = !qwen4_dflash2_en;
  tc.qwen4_disable_dflash2 = false;
  const bool qwen4_mtp_en = get_pos_or_dis("LOOM_QWEN4_MTP", "LOOM_QWEN4_DISABLE_MTP", nullptr, true);
  tc.qwen4_mtp = qwen4_mtp_en;
  tc.qwen4_disable_mtp = !qwen4_mtp_en;
  tc.qwen4_batch_min_b = get_opt_int("LOOM_QWEN4_BATCH_MIN_B");
  tc.qwen4_dflash2_max_ctx = get_opt_int("LOOM_QWEN4_DFLASH2_MAX_CTX");
  tc.qwen4_dflash2_min_prob = get_opt_double_nonneg("LOOM_QWEN4_DFLASH2_MIN_PROB");
  tc.qwen4_dflash2_dense_quant = get_str("LOOM_QWEN4_DFLASH2_DENSE_QUANT");
  tc.qwen4_dflash2_bf16_lmhead = get_bool("LOOM_QWEN4_DFLASH2_BF16_LMHEAD", false);
  tc.qwen4_dflash2_nvfp4_lmhead = get_bool("LOOM_QWEN4_DFLASH2_NVFP4_LMHEAD", false);
  tc.qwen4_kv_fp8 = get_bool("LOOM_QWEN4_KV_FP8", true);
  tc.qwen4_profile = get_bool_alias("LOOM_QWEN4_STEP_PROFILING", "LOOM_QWEN4_PROFILE", false);
  tc.qwen4_cuda_graph = get_opt_bool("LOOM_QWEN4_CUDA_GRAPH");
  tc.qwen4_sm120_mxfp8 = get_bool("LOOM_QWEN4_SM120_MXFP8", true);
  tc.qwen4_shuttle_kv = get_bool("LOOM_QWEN4_SHUTTLE_KV", false);
  tc.qwen4_v2_pools = get_bool("LOOM_QWEN4_V2_POOLS", true);
  tc.qwen4_l1_indirect = get_bool("LOOM_QWEN4_L1_INDIRECT", true);
  tc.qwen4_force_l1_cache = get_bool("LOOM_QWEN4_FORCE_L1_CACHE", false);
  tc.qwen4_embed_in_ram = get_bool("LOOM_QWEN4_EMBED_IN_RAM", false);
  tc.qwen4_ple_tier = get_str("LOOM_QWEN4_PLE_TIER");
  tc.qwen4_ple_prefault = get_bool("LOOM_QWEN4_PLE_PREFAULT", true);
  tc.ple_direct_io = get_opt_bool("LOOM_PLE_DIRECT_IO");
  tc.ple_cache_mb = get_opt_int("LOOM_PLE_CACHE_MB");
  if (auto lk = get_opt_int("LOOM_QWEN4_L3_LOOKAHEAD"); lk.has_value()) {
    tc.qwen4_l3_lookahead = std::max<int32_t>(0, *lk);
  }
  tc.qwen4_l3_lookahead_minw = get_opt_float("LOOM_QWEN4_L3_LOOKAHEAD_MINW");
  tc.shuttle_kv_l2_pages = get_opt_long("LOOM_SHUTTLE_KV_L2_PAGES");
  tc.qwen4_mtp_verbose = get_bool("LOOM_QWEN4_MTP_VERBOSE", false);
  tc.qwen4_mtp_pos_offset = get_opt_int("LOOM_QWEN4_MTP_POS_OFFSET");
  tc.qwen4_mtp_min_prob = get_opt_float("LOOM_QWEN4_MTP_MIN_PROB");
  tc.qwen4_mtp_bf16 = get_bool("LOOM_QWEN4_MTP_BF16", false);
  tc.qwen4_mtp_bf16_lmhead = get_bool("LOOM_QWEN4_MTP_BF16_LMHEAD", false);
  tc.qwen4_mtp_nvfp4_lmhead = get_bool("LOOM_QWEN4_MTP_NVFP4_LMHEAD", false);
  tc.qwen4_sm120_nvfp4_draft_lmhead = get_bool("LOOM_QWEN4_SM120_NVFP4_DRAFT_LMHEAD", true);

  return tc;
}

/* Complete authoritative registry of all LOOM_* runtime and kernel tuning knobs.
 * Every entry MUST be documented in docs/TUNING.md (enforced by scripts/perf_lint.py). */
constexpr TuningVarMeta kTuningRegistry[] = {
    /* ==================== Stable (TOML + Supported Runtime Env) ==================== */
    {"LOOM_AUTO_WARMUP", TuningCategory::kStable, "1", "shuttle.auto_warmup", "shuttle",
     "Run automatic multi-domain warmup on cold start when no hotset profile exists."},
    {"LOOM_CACHE_DIR", TuningCategory::kStable, "auto", "", "engine",
     "Override user cache root directory for persistent hotset and Engram map files (never falls back to /tmp)."},
    {"LOOM_CUDA_DEVICE", TuningCategory::kStable, "0", "engine.device_id", "engine",
     "Select GPU device index (overridden by CLI --device)."},
    {"LOOM_DFLASH2_DIR", TuningCategory::kStable, "auto", "qwen4.dflash2_dir", "qwen4",
     "Explicit directory path for a Qwen4 DFlash2 speculative draft model."},
    {"LOOM_DISABLE_DFLASH2", TuningCategory::kStable, "0", "qwen4.disable_dflash2", "qwen4",
     "Legacy alias for LOOM_QWEN4_DFLASH2=0 to disable Qwen4 DFlash2 speculative drafter."},
    {"LOOM_DSV41_1LA", TuningCategory::kStable, "auto", "dsv41.l1_lookahead", "dsv41",
     "Maximum 1-layer-ahead L2-to-L1 expert prefetch width (0..3) for DeepSeek-V4.1."},
    {"LOOM_DSV41_DISABLE_DSPARK", TuningCategory::kStable, "0", "dsv41.disable_dspark", "dsv41",
     "Legacy alias for LOOM_DSV41_DSPARK=0 to disable DeepSeek-V4.1 DSpark drafter."},
    {"LOOM_DSV41_DSPARK", TuningCategory::kStable, "1", "dsv41.dspark", "dsv41",
     "Enable DeepSeek-V4.1 DSpark speculative drafter (0 disables)."},
    {"LOOM_DSV41_L3_LOOKAHEAD_K", TuningCategory::kStable, "auto", "dsv41.l3_lookahead_k", "dsv41",
     "Number of experts prefetched per layer from L3 NVMe into L2 RAM for DeepSeek-V4.1."},
    {"LOOM_DSV41_TIER_SPEC", TuningCategory::kStable, "1", "dsv41.tier_spec", "dsv41",
     "Enable tier-aware speculative prefix controller for DeepSeek-V4.1."},
    {"LOOM_ENGRAM_CACHE_MB", TuningCategory::kStable, "auto", "", "engram",
     "Host RAM LRU cache budget in MiB for Engram static embedding tables (0 disables cache)."},
    {"LOOM_ENGRAM_IO_THREADS", TuningCategory::kStable, "8/16", "", "engram",
     "Worker thread count for parallel Engram NVMe table lookups."},
    {"LOOM_HOTSET", TuningCategory::kStable, "1", "", "shuttle",
     "Enable persistent Zipfian expert hotset tracking across restarts."},
    {"LOOM_HOTSET_PATH", TuningCategory::kStable, "auto", "", "shuttle",
     "Explicit file path for persistent expert hotset profile."},
    {"LOOM_HY4_DFLY2", TuningCategory::kStable, "1", "hy4.dfly2", "hy4",
     "Enable Hy4-Flash DFly2 speculative drafter (0 disables)."},
    {"LOOM_HY4_DISABLE_DFLY2", TuningCategory::kStable, "0", "hy4.disable_dfly2", "hy4",
     "Legacy alias for LOOM_HY4_DFLY2=0 to disable Hy4-Flash DFly2 drafter."},
    {"LOOM_HY4_LOWBIT_KV", TuningCategory::kStable, "1", "hy4.lowbit_kv", "hy4",
     "Enable OCP MXFP8 KV cache compression for Hy4-Flash."},
    {"LOOM_L2_EXPERT_GIB", TuningCategory::kStable, "auto", "", "shuttle",
     "Explicit L2 pinned host RAM budget in GiB for MoE experts."},
    {"LOOM_L3_CACHE_DIR", TuningCategory::kStable, "", "shuttle.l3_cache_dir", "shuttle",
     "Directory for persistent L3 Radix KV cache and expert profile files."},
    {"LOOM_L3_IO_THREADS", TuningCategory::kStable, "auto", "", "shuttle",
     "Number of O_DIRECT worker threads for Shuttle L3 NVMe expert reads."},
    {"LOOM_L3_PREFIX_GIB", TuningCategory::kStable, "8.0", "", "shuttle",
     "Persistent L3 NVMe capacity budget in GiB for spilled Radix KV prefix blocks."},
    {"LOOM_LOADER_THREADS", TuningCategory::kStable, "8", "", "engine",
     "Parallel host thread count (1..32) for safetensors loading and packing."},
    {"LOOM_MAX_ACTIVE_SEQS", TuningCategory::kStable, "8/32", "", "engine",
     "Maximum concurrent active sequences supported by the engine."},
    {"LOOM_MAX_SEQ_LEN", TuningCategory::kStable, "auto", "", "engine",
     "Cap maximum sequence context length (>=256, clamped to model maximum)."},
    {"LOOM_PIN_DRIVER_THREAD", TuningCategory::kStable, "0", "", "engine",
     "Opt in to pinning the caller driver thread to core 0 on Linux."},
    {"LOOM_PREFIX_CACHE_GIB", TuningCategory::kStable, "auto", "engine.prefix_cache_gib", "engine",
     "Host RAM budget in GiB for the Radix KV prefix cache (0 disables)."},
    {"LOOM_PREFIX_CACHE_MB", TuningCategory::kStable, "auto", "", "qwen4",
     "Host RAM budget in MiB for Qwen4 prefix checkpoint cache (overrides GiB if set)."},
    {"LOOM_QWEN4_BATCH_MIN_B", TuningCategory::kStable, "4", "qwen4.batch_min_b", "qwen4",
     "Minimum active batch size to enter Qwen4 batched decode path (2..32)."},
    {"LOOM_QWEN4_DENSE_QUANT", TuningCategory::kStable, "bf16", "qwen4.dense_quant", "qwen4",
     "Dense backbone precision for Qwen4 (bf16 or fp8)."},
    {"LOOM_QWEN4_DFLASH2", TuningCategory::kStable, "1", "qwen4.dflash2", "qwen4",
     "Enable Qwen4 DFlash2 speculative drafter auto-discovery/loading (0 disables)."},
    {"LOOM_QWEN4_DFLASH2_MAX_CTX", TuningCategory::kStable, "auto", "qwen4.dflash2_max_ctx", "qwen4",
     "Maximum context length for Qwen4 DFlash2 draft KV cache."},
    {"LOOM_QWEN4_DFLASH2_MIN_PROB", TuningCategory::kStable, "auto", "qwen4.dflash2_min_prob", "qwen4",
     "Minimum cumulative draft probability cutoff for Qwen4 DFlash2."},
    {"LOOM_QWEN4_DISABLE_MTP", TuningCategory::kStable, "0", "qwen4.disable_mtp", "qwen4",
     "Legacy alias for LOOM_QWEN4_MTP=0 to disable Qwen4 built-in MTP head."},
    {"LOOM_QWEN4_KV_FP8", TuningCategory::kStable, "1", "qwen4.kv_fp8", "qwen4",
     "Enable FP8 QSA KV cache storage for Qwen4."},
    {"LOOM_QWEN4_MTP", TuningCategory::kStable, "1", "qwen4.mtp", "qwen4",
     "Enable Qwen4 built-in MTP speculative head (0 disables)."},
    {"LOOM_RAM_BUDGET_GIB", TuningCategory::kStable, "auto", "shuttle.ram_budget_gib", "shuttle",
     "Cap total Shuttle L2 host RAM budget in GiB."},
    {"LOOM_SHUTTLE_HOTSET_PROFILE", TuningCategory::kStable, "", "shuttle.hotset_profile_path", "shuttle",
     "Path to a saved Shuttle hot-expert heat profile for prewarm."},
    {"LOOM_SHUTTLE_LAZY_EXCLUSIVE", TuningCategory::kStable, "auto", "shuttle.lazy_exclusive", "shuttle",
     "Enable lazy-exclusive L1/L2 eviction policy under ShuttlePaging."},
    {"LOOM_SHUTTLE_PREWARM_GIB", TuningCategory::kStable, "16.0", "", "shuttle",
     "Budget in GiB for initial L3-to-L2 expert prewarm on startup."},
    {"LOOM_SHUTTLE_PROFILE", TuningCategory::kStable, "", "shuttle.profile_path", "shuttle",
     "Legacy alias for LOOM_SHUTTLE_HOTSET_PROFILE."},
    {"LOOM_VRAM_BUDGET_GIB", TuningCategory::kStable, "auto", "shuttle.vram_budget_gib", "shuttle",
     "Cap Shuttle L1 GPU VRAM budget in GiB."},
    {"LOOM_VRAM_HEADROOM_MIB", TuningCategory::kStable, "auto", "", "shuttle",
     "Minimum free GPU VRAM headroom in MiB reserved by BusCalibrator."},
    {"LOOM_WARMUP_TOKENS", TuningCategory::kStable, "512", "", "shuttle",
     "Token budget (128..1024, clamped to model max_seq_len) for automatic startup warmup when enabled."},

    /* ==================== Experimental (Ablation / Algorithm Tuning) ==================== */
    {"LOOM_ADAPTIVE_K", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable adaptive speculative draft length selection in Hy4-Flash."},
    {"LOOM_BACKBONE_FP8", TuningCategory::kExperimental, "1", "", "hy4",
     "Use FP8 weights for Hy4-Flash dense backbone projections."},
    {"LOOM_BATCH_ADAPTIVE_K", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable batch-size-aware adaptive draft length in Hy4-Flash."},
    {"LOOM_BF16_TC_DECODE", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable BF16 TensorCore small-M decode GEMM kernel (0 falls back to scalar/legacy)."},
    {"LOOM_BF16_TC_GSK", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable BF16 TensorCore grid split-K decode GEMM path."},
    {"LOOM_BF16_TC_LMHEAD", TuningCategory::kExperimental, "0", "", "kernels",
     "Opt in to BF16 TensorCore decode GEMM for LM head projection."},
    {"LOOM_CACHE_DECAY", TuningCategory::kExperimental, "0.95", "", "cache",
     "Exponential decay factor (0, 1] for L1 VRAM expert cache heat scores."},
    {"LOOM_CACHE_HYSTERESIS", TuningCategory::kExperimental, "0.05", "", "cache",
     "Minimum heat margin (>=0) required before evicting an L1 expert slot."},
    {"LOOM_CACHE_NO_L2_PENALTY", TuningCategory::kExperimental, "6.0", "", "cache",
     "Eviction penalty multiplier (>=1) for L1 experts not backed in L2 RAM."},
    {"LOOM_CACHE_PREFILL_SWAP", TuningCategory::kExperimental, "512", "", "cache",
     "Max L1 expert cache swaps permitted per prefill chunk."},
    {"LOOM_CACHE_PROMOTE_FILL", TuningCategory::kExperimental, "256", "", "cache",
     "Max L1 expert promotions per step while filling empty VRAM slots."},
    {"LOOM_CACHE_PROMOTE_K", TuningCategory::kExperimental, "64", "", "cache",
     "Max steady-state L1 expert promotions per decode step."},
    {"LOOM_CACHE_TOUCH_MODE", TuningCategory::kExperimental, "2", "", "cache",
     "Expert cache heat touch weighting mode (0=unit, 1=unique, 2=token-weighted)."},
    {"LOOM_CONF_ADAPTIVE_K", TuningCategory::kExperimental, "1", "", "hy4",
     "Use drafter token confidence to prune speculative tree depth in Hy4-Flash."},
    {"LOOM_CPU_EMULATE_W4A4", TuningCategory::kExperimental, "1", "", "hy4",
     "Emulate GPU W4A4 quantization on CPU AVX-512 MoE path for 0-ULP parity."},
    {"LOOM_CUDA_GRAPH", TuningCategory::kExperimental, "1", "", "engine",
     "Enable CUDA Graph capture/replay for decode and drafter paths (0 disables)."},
    {"LOOM_DECODE_NVFP4_MOE", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable fused SM120 NVFP4 small-M decode MoE kernel in Hy4-Flash."},
    {"LOOM_DFLY2_FP8", TuningCategory::kExperimental, "1", "", "speculative",
     "Enable FP8 dense projections in DFly2 speculative drafter."},
    {"LOOM_DFLY2_LM_HEAD_NVFP4", TuningCategory::kExperimental, "1", "", "speculative",
     "Enable NVFP4 draft LM head for DFly2 speculative drafter."},
    {"LOOM_DRAFT_MODEL_DIR", TuningCategory::kExperimental, "", "", "qwen4",
     "Legacy alias for LOOM_DFLASH2_DIR specifying draft model directory."},
    {"LOOM_DSV41_1LA_L1_PROMOTE", TuningCategory::kExperimental, "1", "", "dsv41",
     "Allow 1-layer-ahead prefetched experts to promote directly into L1 VRAM."},
    {"LOOM_DSV41_1LA_MIN_CONF2", TuningCategory::kExperimental, "5", "", "dsv41",
     "Minimum router confidence score for slot-2 1-layer-ahead prefetch in DeepSeek-V4.1."},
    {"LOOM_DSV41_1LA_T1", TuningCategory::kExperimental, "1", "", "dsv41",
     "Maximum 1-layer-ahead prefetch width when T=1 in DeepSeek-V4.1."},
    {"LOOM_DSV41_1LA_T1_MIN_CONF", TuningCategory::kExperimental, "2", "", "dsv41",
     "Minimum confidence score for T=1 1-layer-ahead prefetch in DeepSeek-V4.1."},
    {"LOOM_DSV41_CONF_THRESH", TuningCategory::kExperimental, "auto", "", "dsv41",
     "Static confidence threshold in [0, 1) for DSpark draft pruning."},
    {"LOOM_DSV41_FORCE_MTP", TuningCategory::kExperimental, "0", "", "dsv41",
     "Force loading DeepSeek-V4.1 MTP/DSpark weights even with truncated max_layers."},
    {"LOOM_DSV41_L2_SINGLE_GPU", TuningCategory::kExperimental, "0", "", "dsv41",
     "Disable dual-bus L2 CPU/GPU split and route all L2 experts to GPU in DeepSeek-V4.1."},
    {"LOOM_DSV41_L3_1LA", TuningCategory::kExperimental, "auto", "", "dsv41",
     "1-layer-ahead L3 NVMe prefetch width (0..4) for DeepSeek-V4.1."},
    {"LOOM_DSV41_L3_LOOKAHEAD_MIN_W", TuningCategory::kExperimental, "0.25", "", "dsv41",
     "Minimum router weight threshold for L3 lookahead prefetch in DeepSeek-V4.1."},
    {"LOOM_DSV41_PREWARM_MTP_L2", TuningCategory::kExperimental, "1", "", "dsv41",
     "Prewarm DeepSeek-V4.1 MTP experts into L2 RAM on startup."},
    {"LOOM_DSV41_SKIP_MTP", TuningCategory::kExperimental, "0", "", "dsv41",
     "Alias for LOOM_DSV41_DISABLE_DSPARK to skip loading MTP weights."},
    {"LOOM_DSV41_STRICT_TC", TuningCategory::kExperimental, "1", "", "kernels",
     "DeepSeek-V4.1 MXFP4 TensorCore mode (0=scalar, 1=TC+DoubleSingle, 2=TC+FP64)."},
    {"LOOM_DUALBUS_L1_PROMOTE", TuningCategory::kExperimental, "1", "", "dsv41",
     "Allow dual-bus GPU-streamed L2 experts to promote into L1 VRAM."},
    {"LOOM_EMBED_VRAM", TuningCategory::kExperimental, "0", "", "hy4",
     "Place Hy4-Flash embedding table in GPU VRAM instead of pinned host UVA."},
    {"LOOM_EXCLUSIVE_L1_L2", TuningCategory::kExperimental, "auto", "", "shuttle",
     "Enforce strict exclusive residency between L1 VRAM and L2 RAM expert caches."},
    {"LOOM_EXPERT_PROFILE", TuningCategory::kExperimental, "", "", "shuttle",
     "Alias for LOOM_SHUTTLE_PROFILE specifying expert heat profile file."},
    {"LOOM_EXPERT_PROFILE_PATH", TuningCategory::kExperimental, "", "", "hy4",
     "Alias for LOOM_SHUTTLE_PROFILE specifying expert heat profile file in Hy4-Flash."},
    {"LOOM_FORCE_L2_LAYERS", TuningCategory::kExperimental, "0", "", "shuttle",
     "Force at least N dense layers into L2 host RAM for paging ablation."},
    {"LOOM_FORCE_L3_LAYERS", TuningCategory::kExperimental, "0", "", "shuttle",
     "Force at least N dense layers to spill to L3 NVMe for paging ablation."},
    {"LOOM_HISPARSE_HOT_CAP", TuningCategory::kExperimental, "auto", "", "hy4",
     "Maximum hot KV token capacity in Hy4-Flash HiSparse attention."},
    {"LOOM_HISPARSE_THRESHOLD", TuningCategory::kExperimental, "2048", "", "hy4",
     "Sequence length threshold to activate HiSparse sparse KV selection."},
    {"LOOM_HY4_DUALBUS_PCT", TuningCategory::kExperimental, "auto", "", "hy4",
     "Explicit percentage (0..90) of L2 MoE experts offloaded to GPU over PCIe in Hy4-Flash."},
    {"LOOM_IHC_SPLIT", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable split-16 IHC fused norm+RoPE kernel variant."},
    {"LOOM_KV_B_FP8", TuningCategory::kExperimental, "1", "", "hy4",
     "Use FP8 KV-B projection weights in Hy4-Flash."},
    {"LOOM_KV_LOWBIT", TuningCategory::kExperimental, "1", "", "hy4",
     "Alias overriding LOOM_HY4_LOWBIT_KV for OCP MXFP8 KV cache compression."},
    {"LOOM_KV_PREFETCH", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable asynchronous host-to-device KV prefetch in Hy4-Flash."},
    {"LOOM_L2_GPU_SPLIT", TuningCategory::kExperimental, "auto", "", "dsv41",
     "Explicit percentage (0..80) of L2 MoE work dispatched to GPU in DeepSeek-V4.1."},
    {"LOOM_L3_LOOKAHEAD_K", TuningCategory::kExperimental, "auto", "", "shuttle",
     "Override BusCalibrator automatic L3-to-L2 lookahead width (0..16)."},
    {"LOOM_LAYER_MAJOR_PREFILL", TuningCategory::kExperimental, "auto", "", "hy4",
     "Control layer-major prefill scheduling in Hy4-Flash (0=off, full=force)."},
    {"LOOM_LM_HEAD_F32", TuningCategory::kExperimental, "0", "", "hy4",
     "Compute Hy4-Flash LM head in FP32 for precision ablation."},
    {"LOOM_LM_HEAD_FP8", TuningCategory::kExperimental, "0", "", "hy4",
     "Compute Hy4-Flash LM head in FP8 for throughput ablation."},
    {"LOOM_LOOKAHEAD_K", TuningCategory::kExperimental, "auto", "", "hy4",
     "Explicit 1-layer-ahead MoE prefetch width (0..4) in Hy4-Flash."},
    {"LOOM_LOOKAHEAD_MOE", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable 1-layer-ahead MoE expert prefetch in Hy4-Flash."},
    {"LOOM_MTP_TOUCH_MULT", TuningCategory::kExperimental, "2.5", "", "dsv41",
     "L1 cache heat multiplier applied to MTP expert touches in DeepSeek-V4.1."},
    {"LOOM_PATH_B_MIN_T", TuningCategory::kExperimental, "24", "", "engine",
     "Minimum token count T to switch MoE dispatch to bulk Path B staging."},
    {"LOOM_PLE_CACHE_MB", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Host LRU cache budget in MiB for Qwen4 per-layer embeddings (PLE)."},
    {"LOOM_PLE_DIRECT_IO", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Use O_DIRECT unbuffered reads for Qwen4 L3 PLE lookups."},
    {"LOOM_PREFIX_CHECKPOINT_INTERVAL", TuningCategory::kExperimental, "2048", "", "qwen4",
     "Token interval between Qwen4 recurrent/KV prefix cache checkpoints (0 disables)."},
    {"LOOM_QWEN4_CUDA_GRAPH", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Enable CUDA Graph capture/replay for Qwen4 decode (auto=on on discrete CUDA)."},
    {"LOOM_QWEN4_DFLASH2_BF16_LMHEAD", TuningCategory::kExperimental, "0", "", "qwen4",
     "Force BF16 LM head for Qwen4 DFlash2 draft steps."},
    {"LOOM_QWEN4_DFLASH2_DENSE_QUANT", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Override dense weight precision for Qwen4 DFlash2 draft model."},
    {"LOOM_QWEN4_DFLASH2_DIR", TuningCategory::kExperimental, "", "", "qwen4",
     "Alias for LOOM_DFLASH2_DIR specifying Qwen4 DFlash2 draft directory."},
    {"LOOM_QWEN4_DFLASH2_NVFP4_LMHEAD", TuningCategory::kExperimental, "0", "", "qwen4",
     "Opt in to NVFP4 draft LM head for Qwen4 DFlash2."},
    {"LOOM_QWEN4_DISABLE_DFLASH2", TuningCategory::kExperimental, "0", "", "qwen4",
     "Alias for LOOM_DISABLE_DFLASH2 to disable Qwen4 DFlash2."},
    {"LOOM_QWEN4_EMBED_IN_RAM", TuningCategory::kExperimental, "0", "", "qwen4",
     "Keep Qwen4 embedding table in host RAM rather than L3 on-demand reads."},
    {"LOOM_QWEN4_FORCE_L1_CACHE", TuningCategory::kExperimental, "0", "", "qwen4",
     "Force Qwen4 L1 VRAM expert cache path even when full model fits in VRAM."},
    {"LOOM_QWEN4_FP8_MOE_TC", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable FP8 small-M MoE BF16-TC kernel for Qwen4."},
    {"LOOM_QWEN4_L1_INDIRECT", TuningCategory::kExperimental, "1", "", "qwen4",
     "Enable GPU-indirect L1 expert slot indirection table for Qwen4."},
    {"LOOM_QWEN4_L3_LOOKAHEAD", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Number of experts prefetched from L3 NVMe per layer for Qwen4."},
    {"LOOM_QWEN4_L3_LOOKAHEAD_MINW", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Minimum router weight threshold for Qwen4 L3 lookahead prefetch."},
    {"LOOM_QWEN4_LMHEAD_QUANT", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Override Qwen4 target LM head precision (bf16 or fp8)."},
    {"LOOM_QWEN4_MOE_W4A4", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable W4A4 quantized MoE decode kernel for Qwen4."},
    {"LOOM_QWEN4_MTP_BF16", TuningCategory::kExperimental, "0", "", "qwen4",
     "Force BF16 weights for Qwen4 MTP drafter layers."},
    {"LOOM_QWEN4_MTP_BF16_LMHEAD", TuningCategory::kExperimental, "0", "", "qwen4",
     "Force BF16 LM head for Qwen4 MTP drafter."},
    {"LOOM_QWEN4_MTP_MIN_PROB", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Minimum cumulative probability threshold for Qwen4 MTP drafting."},
    {"LOOM_QWEN4_MTP_NVFP4_LMHEAD", TuningCategory::kExperimental, "0", "", "qwen4",
     "Opt in to NVFP4 draft LM head for Qwen4 MTP."},
    {"LOOM_QWEN4_MTP_POS_OFFSET", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Debug position offset override for Qwen4 MTP drafting."},
    {"LOOM_QWEN4_PLE_PREFAULT", TuningCategory::kExperimental, "1", "", "qwen4",
     "Prefault Qwen4 L2 PLE pages at load time."},
    {"LOOM_QWEN4_PLE_TIER", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Explicit memory tier for Qwen4 PLE table (ram/l2/1 or nvme/l3/0)."},
    {"LOOM_QWEN4_SHUTTLE_KV", TuningCategory::kExperimental, "0", "", "qwen4",
     "Force Shuttle paged L2 KV pool in Qwen4 even when VRAM is plentiful."},
    {"LOOM_QWEN4_SM120_MXFP8", TuningCategory::kExperimental, "1", "", "qwen4",
     "Enable SM120 MXFP8 decode GEMM fast path in Qwen4."},
    {"LOOM_QWEN4_SM120_NVFP4_DRAFT_LMHEAD", TuningCategory::kExperimental, "1", "", "qwen4",
     "Enable SM120 NVFP4 draft-only LM head quantization in Qwen4."},
    {"LOOM_QWEN4_V2_POOLS", TuningCategory::kExperimental, "1", "", "qwen4",
     "Enable Qwen4 V2 paged KV and recurrent state pools for batched decode."},
    {"LOOM_SHUTTLE_CALIBRATE", TuningCategory::kExperimental, "1", "", "shuttle",
     "Run startup PCIe/DDR bus bandwidth micro-calibration in BusCalibrator."},
    {"LOOM_SHUTTLE_KV_L2_PAGES", TuningCategory::kExperimental, "auto", "", "qwen4",
     "Explicit L2 host page count (0..32768) for Qwen4 Shuttle KV pool."},
    {"LOOM_SKIP_ENGRAM", TuningCategory::kExperimental, "0", "", "dsv41",
     "Skip loading Engram tables in DeepSeek-V4.1 for ablation."},
    {"LOOM_SM120_FP4_TC_DECODE", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable SM120 FP4 TensorCore decode MoE kernel (0 falls back)."},
    {"LOOM_SM120_FP8_PREFILL_TC", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable SM120 FP8 cuBLASLt prefill TensorCore path (0 disables)."},
    {"LOOM_SM120_MXFP8_DECODE", TuningCategory::kExperimental, "1", "", "kernels",
     "Enable SM120 MXFP8 decode GEMM kernel (0 disables)."},
    {"LOOM_SPEC_CACHE_ISOLATION", TuningCategory::kExperimental, "1", "", "dsv41",
     "Speculative draft cache isolation mode (0=none, 1=L1+L2, 2=L2-only, 3=L1-only)."},
    {"LOOM_TIER_SPEC", TuningCategory::kExperimental, "1", "", "dsv41",
     "Global override for tier-aware speculative controller."},
    {"LOOM_TIER_SPEC_MARGINAL", TuningCategory::kExperimental, "1", "", "dsv41",
     "Treat DSpark confidence head outputs as marginal probabilities (0=conditional)."},
    {"LOOM_TIER_SPEC_REJ_FLOOR", TuningCategory::kExperimental, "2.0", "", "speculative",
     "Warm L3 tail risk floor (>=0) for rejected draft tokens in TierAwareSpecController."},
    {"LOOM_TREE_SPEC", TuningCategory::kExperimental, "1", "", "hy4",
     "Enable speculative tree verification in Hy4-Flash."},
    {"LOOM_VRAM_EXPERT_CACHE_GIB", TuningCategory::kExperimental, "auto", "", "cache",
     "Explicit L1 VRAM expert cache budget in GiB (0 disables L1 expert cache)."},
    {"LOOM_VRAM_EXPERT_CACHE_SLOTS", TuningCategory::kExperimental, "auto", "", "cache",
     "Explicit L1 VRAM expert cache capacity in slots (overrides GiB)."},

    /* ==================== Debug (Diagnostics / Profiling / Test Hooks) ==================== */
    {"LOOM_DSV41_1LA_STATS", TuningCategory::kDebug, "0", "", "debug",
     "Print DeepSeek-V4.1 1-layer-ahead prefetch precision statistics on shutdown."},
    {"LOOM_DSV41_DUMP_LOGITS", TuningCategory::kDebug, "", "", "debug",
     "File prefix for dumping DeepSeek-V4.1 raw FP32 logits per step."},
    {"LOOM_DSV41_FASTPROF", TuningCategory::kDebug, "0", "", "debug",
     "Enable lightweight stage profiling in DeepSeek-V4.1."},
    {"LOOM_DSV41_PROFILE", TuningCategory::kDebug, "0", "dsv41.profile", "debug",
     "Legacy alias for LOOM_DSV41_STEP_PROFILING."},
    {"LOOM_DSV41_STEP_PROFILING", TuningCategory::kDebug, "0", "dsv41.enable_step_profiling", "debug",
     "Enable per-step microsecond breakdown logging in DeepSeek-V4.1."},
    {"LOOM_HY4_PROFILE", TuningCategory::kDebug, "0", "hy4.profile", "debug",
     "Legacy alias for LOOM_HY4_STEP_PROFILING."},
    {"LOOM_HY4_STEP_PROFILING", TuningCategory::kDebug, "0", "hy4.enable_step_profiling", "debug",
     "Enable per-step microsecond breakdown logging in Hy4-Flash."},
    {"LOOM_PROFILE", TuningCategory::kDebug, "0", "", "debug",
     "Enable per-step microsecond profiling across supported models."},
    {"LOOM_PROFILE_LAYERS", TuningCategory::kDebug, "0", "", "debug",
     "Enable per-layer breakdown telemetry in Hy4-Flash."},
    {"LOOM_QWEN4_MTP_VERBOSE", TuningCategory::kDebug, "0", "", "debug",
     "Emit verbose Qwen4 MTP and DFlash2 drafting diagnostics."},
    {"LOOM_QWEN4_PROFILE", TuningCategory::kDebug, "0", "qwen4.profile", "debug",
     "Legacy alias for LOOM_QWEN4_STEP_PROFILING."},
    {"LOOM_QWEN4_STEP_PROFILING", TuningCategory::kDebug, "0", "qwen4.enable_step_profiling", "debug",
     "Enable per-step stage profiling in Qwen4."},
    {"LOOM_TEST_FAULT_INJECT", TuningCategory::kDebug, "", "", "debug",
     "Test-only deterministic fault injection hook (active strictly under dummy weights)."},
};

}  // namespace

TuningConfig TuningConfig::from_env_and_toml(const LoomTomlConfig* toml) {
  return parse_tuning_impl([toml](const char* name, std::string& out) -> LookupSource {
    if (const char* s = env_raw(name); s != nullptr) {
      out = s;
      return LookupSource::kEnv;
    }
    if (toml != nullptr) {
      auto it = toml->env_defaults.find(name);
      if (it != toml->env_defaults.end() && !it->second.empty()) {
        out = it->second;
        return LookupSource::kToml;
      }
      return LookupSource::kNone;
    }
    return lookup_active_toml_env(name, out) ? LookupSource::kToml : LookupSource::kNone;
  });
}

TuningConfig TuningConfig::from_overrides(
    const std::unordered_map<std::string, std::string>& env_overrides,
    const LoomTomlConfig* toml) {
  return parse_tuning_impl([&env_overrides, toml](const char* name, std::string& out) -> LookupSource {
    if (name != nullptr && name[0] != '\0') {
      auto it = env_overrides.find(name);
      if (it != env_overrides.end() && !it->second.empty()) {
        out = it->second;
        return LookupSource::kEnv;
      }
      if (toml != nullptr) {
        auto tit = toml->env_defaults.find(name);
        if (tit != toml->env_defaults.end() && !tit->second.empty()) {
          out = tit->second;
          return LookupSource::kToml;
        }
      }
    }
    return LookupSource::kNone;
  });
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
  /* `retired` releases outside the mutex only when all concurrent readers drop their shared_ptr. */
}

}  // namespace loom::runtime
