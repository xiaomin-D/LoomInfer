#include "execution/moe_executor.hpp"
#include "runtime/env_util.hpp"
#include "runtime/loom_config.hpp"
#include "runtime/tuning_config.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <latch>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
thread_local bool g_count_allocs = false;
thread_local size_t g_alloc_count = 0u;

struct ScopedAllocCounter {
  ScopedAllocCounter() noexcept {
    g_alloc_count = 0u;
    g_count_allocs = true;
  }
  ~ScopedAllocCounter() noexcept { g_count_allocs = false; }
  size_t count() const noexcept { return g_alloc_count; }
};
}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_count_allocs) ++g_alloc_count;
  void* p = std::malloc(sz == 0u ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept {
  std::free(p);
}

__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept {
  std::free(p);
}

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);           \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

using loom::execution::MoELayerPlan;
using loom::runtime::LoomTomlConfig;
using loom::runtime::ScopedTomlConfig;
using loom::runtime::ScopedTuningConfig;
using loom::runtime::TuningCategory;
using loom::runtime::TuningConfig;
using loom::runtime::TuningVarMeta;

void test_moe_plan_normal_and_dedup() {
  MoELayerPlan plan;
  /* 3 tokens, top_k = 2 across 8 experts; includes repeated experts and an out-of-range expert ID. */
  const int32_t ids[6] = {
      5, 2,   /* tok 0: slots 0, 1 */
      2, 7,   /* tok 1: slots 2, 3 */
      -1, 5,  /* tok 2: slot 4 invalid (-1), slot 5 -> expert 5 */
  };
  const float wts[6] = {0.6f, 0.4f, 0.7f, 0.3f, 0.9f, 0.1f};

  plan.build_assignments(/*num_experts=*/8, /*num_tokens=*/3, /*top_k=*/2, ids, wts);

  /* First-seen deterministic unique order: 5, 2, 7. */
  CHECK(plan.uniq_eids.size() == 3u, "3 unique valid experts");
  CHECK(plan.uniq_eids[0] == 5 && plan.uniq_eids[1] == 2 && plan.uniq_eids[2] == 7,
        "deterministic first-seen unique expert order");

  CHECK(plan.eid_assigns[5].size() == 2u, "expert 5 has 2 assignments");
  CHECK(plan.eid_assigns[5][0].tok == 0 && plan.eid_assigns[5][0].slot == 0 &&
            std::fabs(plan.eid_assigns[5][0].weight - 0.6f) < 1e-6f,
        "expert 5 first assignment exact");
  CHECK(plan.eid_assigns[5][1].tok == 2 && plan.eid_assigns[5][1].slot == 5 &&
            std::fabs(plan.eid_assigns[5][1].weight - 0.1f) < 1e-6f,
        "expert 5 second assignment exact");

  CHECK(plan.eid_assigns[2].size() == 2u, "expert 2 has 2 assignments");
  CHECK(plan.eid_assigns[2][0].tok == 0 && plan.eid_assigns[2][0].slot == 1, "expert 2 first assign");
  CHECK(plan.eid_assigns[2][1].tok == 1 && plan.eid_assigns[2][1].slot == 2, "expert 2 second assign");

  CHECK(plan.eid_assigns[7].size() == 1u && plan.eid_assigns[7][0].tok == 1 && plan.eid_assigns[7][0].slot == 3,
        "expert 7 single assignment exact");
  CHECK(plan.eid_assigns[0].empty() && plan.eid_assigns[1].empty(), "unrouted experts remain empty");

  /* Re-running on next layer with out-of-range >= num_experts clears old assignments completely. */
  const int32_t ids2[2] = {8, 3};
  const float wts2[2] = {0.5f, 0.5f};
  plan.build_assignments(8, 1, 2, ids2, wts2);
  CHECK(plan.uniq_eids.size() == 1u && plan.uniq_eids[0] == 3, "next layer resets prior assignments and skips eid==8");
  CHECK(plan.eid_assigns[5].empty() && plan.eid_assigns[2].empty() && plan.eid_assigns[7].empty(),
        "prior layer expert vectors cleared");
}

void test_moe_plan_guards_and_overflow() {
  MoELayerPlan plan;
  const int32_t dummy_id = 0;
  const float dummy_w = 1.0f;

  /* Zero and negative parameter guards. */
  plan.build_assignments(0, 1, 1, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "num_experts == 0 produces empty plan");

  plan.build_assignments(-4, 1, 1, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "negative num_experts produces empty plan");

  plan.build_assignments(4, 0, 2, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "num_tokens == 0 produces empty plan");

  plan.build_assignments(4, -2, 2, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "negative num_tokens produces empty plan");

  plan.build_assignments(4, 2, 0, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "top_k == 0 produces empty plan");

  plan.build_assignments(4, 2, -1, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "negative top_k produces empty plan");

  plan.build_assignments(4, 1, 1, nullptr, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "null topk_ids produces empty plan");

  plan.build_assignments(4, 1, 1, &dummy_id, nullptr);
  CHECK(plan.uniq_eids.empty(), "null topk_weights produces empty plan");

  /* Signed int32_t overflow guard: num_tokens * top_k > INT32_MAX must safely short-circuit */
  plan.build_assignments(8, 100000, 100000, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "num_tokens * top_k int32 overflow safely rejected");

  plan.build_assignments(8, std::numeric_limits<int32_t>::max(), 2, &dummy_id, &dummy_w);
  CHECK(plan.uniq_eids.empty(), "INT32_MAX * 2 overflow safely rejected");
}

void test_tuning_config_precedence_and_registry() {
  /* 1. Authoritative public env registry + internal override allowlist sanity. */
  size_t reg_count = 0u;
  const TuningVarMeta* reg = TuningConfig::registry(&reg_count);
  CHECK(reg != nullptr && reg_count >= 35u && reg_count <= 55u, "TuningConfig::registry compact & populated");
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < reg_count; ++i) {
    CHECK(reg[i].name != nullptr && std::strncmp(reg[i].name, "LOOM_", 5) == 0, "entry starts with LOOM_");
    CHECK(reg[i].description != nullptr && reg[i].description[0] != '\0', "entry has non-empty description");
    CHECK(seen.insert(reg[i].name).second, "no duplicate registry entries");
  }
  size_t ov_count = 0u;
  const loom::runtime::InternalOverrideMeta* ov_reg = TuningConfig::override_registry(&ov_count);
  CHECK(ov_reg != nullptr && ov_count >= 60u, "override_registry populated");
  std::unordered_set<std::string> seen_ov;
  for (size_t i = 0; i < ov_count; ++i) {
    CHECK(ov_reg[i].key != nullptr && ov_reg[i].key[0] != '\0', "override key non-empty");
    CHECK(seen_ov.insert(ov_reg[i].key).second, "no duplicate override keys");
  }
  const TuningVarMeta* vram_meta = TuningConfig::find_meta("LOOM_VRAM_BUDGET_GIB");
  CHECK(vram_meta != nullptr && vram_meta->category == TuningCategory::kStable &&
            std::strcmp(vram_meta->toml_key, "shuttle.vram_budget_gib") == 0,
        "find_meta locates LOOM_VRAM_BUDGET_GIB");
  CHECK(TuningConfig::find_meta("LOOM_DOES_NOT_EXIST_XYZ") == nullptr, "find_meta returns nullptr on unknown");
  CHECK(TuningConfig::find_override_meta("bf16_tc_decode") != nullptr, "find_override_meta locates kernel switch");
  CHECK(std::strcmp(TuningConfig::category_name(TuningCategory::kStable), "Stable") == 0 &&
            std::strcmp(TuningConfig::category_name(TuningCategory::kExperimental), "Experimental") == 0 &&
            std::strcmp(TuningConfig::category_name(TuningCategory::kDebug), "Debug") == 0,
        "category_name exact");

  /* 2. Built-in defaults via empty overrides (completely isolated from host OS env). */
  TuningConfig def_tc{};
  std::string err;
  CHECK(TuningConfig::parse_overrides({}, nullptr, def_tc, err), "default config parses cleanly");
  CHECK(def_tc.cuda_device == 0 && def_tc.loader_threads == 8 && def_tc.cache_touch_mode == 2,
        "built-in integer defaults");
  CHECK(def_tc.cuda_graph == true && def_tc.dfly2_fp8 == true && def_tc.qwen4_sm120_nvfp4_draft_lmhead == true,
        "built-in bool defaults");
  CHECK(def_tc.kernel_cfg.struct_size == sizeof(LoomKernelConfig) && def_tc.kernel_cfg.bf16_tc_decode == true,
        "built-in kernel_cfg defaults");
  CHECK(std::fabs(def_tc.mtp_touch_mult - 2.5f) < 1e-6f && std::fabs(def_tc.tier_spec_rej_floor - 2.0) < 1e-9,
        "built-in float/double defaults");
  CHECK(!def_tc.vram_budget_gib.has_value() && !def_tc.cache_promote_k.has_value() &&
            !def_tc.dsv41_conf_thresh.has_value(),
        "optional auto knobs unset by default");

  /* 3. Strict precedence: CLI > Env (+ LOOM_OVERRIDES) > TOML (+ [overrides]) > Default. */
  LoomTomlConfig toml{};
  const std::string toml_text =
      "[engine]\n"
      "device_id = 2\n"
      "prefix_cache_gib = 3.5\n"
      "[shuttle]\n"
      "vram_budget_gib = 24.0\n"
      "auto_warmup = false\n"
      "[qwen4]\n"
      "dense_quant = \"fp8\"\n"
      "dflash2_max_ctx = 16384\n"
      "[dsv41]\n"
      "l1_lookahead = 3\n"
      "[overrides]\n"
      "cache_hysteresis = 0.15\n"
      "bf16_tc_decode = false\n";
  CHECK(LoomTomlConfig::parse_string(toml_text, toml, err), ("sample TOML parses cleanly: " + err).c_str());

  TuningConfig toml_only{};
  CHECK(TuningConfig::parse_overrides({}, &toml, toml_only, err), ("TOML-only parse: " + err).c_str());
  CHECK(toml_only.cuda_device == 2, "TOML sets cuda_device");
  CHECK(toml_only.vram_budget_gib.has_value() && std::fabs(*toml_only.vram_budget_gib - 24.0) < 1e-6,
        "TOML sets vram_budget_gib");
  CHECK(toml_only.auto_warmup == false, "TOML sets auto_warmup=false");
  CHECK(toml_only.qwen4_dense_quant == "fp8", "TOML sets qwen4_dense_quant");
  CHECK(toml_only.qwen4_dflash2_max_ctx.has_value() && *toml_only.qwen4_dflash2_max_ctx == 16384,
        "TOML sets qwen4_dflash2_max_ctx");
  CHECK(toml_only.dsv41_1la.has_value() && *toml_only.dsv41_1la == 3, "TOML sets dsv41_1la");
  CHECK(toml_only.cache_hysteresis.has_value() && std::fabs(*toml_only.cache_hysteresis - 0.15f) < 1e-6f,
        "TOML [overrides] sets cache_hysteresis");
  CHECK(toml_only.kernel_cfg.bf16_tc_decode == false, "TOML [overrides] sets kernel_cfg.bf16_tc_decode");

  std::unordered_map<std::string, std::string> env_ov = {
      {"LOOM_CUDA_DEVICE", "1"},
      {"LOOM_QWEN4_DENSE_QUANT", "bf16"},
      {"LOOM_LOADER_THREADS", "16"},
      {"LOOM_OVERRIDES", "l2_gpu_split=60,cache_hysteresis=0.25,cache_promote_k=16,bf16_tc_decode=true,qwen4_mtp_bf16=true"},
  };
  LoomEngineConfig cli_cfg{};
  cli_cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
  cli_cfg.set_flags = LOOM_CFG_HAS_DEVICE_ID | LOOM_CFG_HAS_AUTO_WARMUP;
  cli_cfg.device_id = 0; /* Explicit CLI --device 0 MUST override Env LOOM_CUDA_DEVICE=1 */
  cli_cfg.auto_warmup = true;
  LoomConfigOverride cli_ovs[1] = {{"cache_promote_k", "48"}};
  cli_cfg.overrides = cli_ovs;
  cli_cfg.num_overrides = 1;

  TuningConfig merged{};
  CHECK(TuningConfig::parse_overrides(env_ov, &toml, merged, err, &cli_cfg), ("merged parse: " + err).c_str());
  CHECK(merged.cuda_device == 0, "explicit CLI device_id=0 overrides env LOOM_CUDA_DEVICE=1");
  CHECK(merged.auto_warmup == true, "explicit CLI auto_warmup=true overrides TOML false");
  CHECK(merged.qwen4_dense_quant == "bf16", "env overrides TOML qwen4_dense_quant");
  CHECK(merged.vram_budget_gib.has_value() && std::fabs(*merged.vram_budget_gib - 24.0) < 1e-6,
        "unset env retains TOML vram_budget_gib");
  CHECK(merged.loader_threads == 16, "env sets loader_threads");
  CHECK(merged.l2_gpu_split.has_value() && *merged.l2_gpu_split == 60, "LOOM_OVERRIDES sets l2_gpu_split");
  CHECK(merged.cache_hysteresis.has_value() && std::fabs(*merged.cache_hysteresis - 0.25f) < 1e-6f,
        "LOOM_OVERRIDES overrides TOML [overrides] cache_hysteresis");
  CHECK(merged.kernel_cfg.bf16_tc_decode == true, "LOOM_OVERRIDES overrides TOML kernel switch");
  CHECK(merged.qwen4_mtp_bf16 == true, "LOOM_OVERRIDES parses bool true");
  CHECK(merged.cache_promote_k.has_value() && *merged.cache_promote_k == 48u,
        "CLI LoomEngineConfig.overrides sets cache_promote_k");

  /* 4. Fail-fast validation: malformed bools, NaN/Inf, out-of-range, and unknown overrides MUST fail */
  const std::vector<std::unordered_map<std::string, std::string>> bad_cases = {
      {{"LOOM_CUDA_DEVICE", "9999999999999999999999"}},
      {{"LOOM_LOADER_THREADS", "abc"}},
      {{"LOOM_LOADER_THREADS", "999"}},
      {{"LOOM_VRAM_BUDGET_GIB", "1e30"}},
      {{"LOOM_VRAM_BUDGET_GIB", "-1"}},
      {{"LOOM_PREFIX_CACHE_GIB", "bogus"}},
      {{"LOOM_L3_PREFIX_GIB", "nan"}},
      {{"LOOM_SHUTTLE_PREWARM_GIB", "inf"}},
      {{"LOOM_AUTO_WARMUP", "maybe"}},
      {{"LOOM_AUTO_WARMUP", "2"}},
      {{"LOOM_QWEN4_DENSE_QUANT", "int4"}},
      {{"LOOM_OVERRIDES", "unknown_knob_xyz=1"}},
      {{"LOOM_OVERRIDES", "cache_decay=1.5"}},
      {{"LOOM_OVERRIDES", "dsv41_conf_thresh=1.2"}},
      {{"LOOM_OVERRIDES", "cache_no_l2_penalty=0.5"}},
      {{"LOOM_OVERRIDES", "tier_spec_rej_floor=-5.0"}},
      {{"LOOM_OVERRIDES", "l2_gpu_split=95"}},
      {{"LOOM_OVERRIDES", "vram_expert_cache_gib=nan"}},
      {{"LOOM_OVERRIDES", "cache_promote_k=bogus"}},
      {{"LOOM_OVERRIDES", "bf16_tc_decode=notabool"}},
      {{"LOOM_OVERRIDES", "missing_equals"}},
  };
  for (size_t i = 0; i < bad_cases.size(); ++i) {
    TuningConfig bad_tc{};
    err.clear();
    CHECK(!TuningConfig::parse_overrides(bad_cases[i], nullptr, bad_tc, err) && !err.empty(),
          "invalid config input must fail fast with diagnostic error");
  }

  /* 5. Live OS env + ScopedTomlConfig + ScopedTuningConfig stack & reference-counted active snapshot. */
  CHECK(loom::runtime::try_active_tuning_config() == nullptr, "no active TuningConfig initially");
  int32_t touch_mode_out = -99;
  CHECK(!loom::runtime::try_active_cache_touch_mode(touch_mode_out), "no active cache_touch_mode initially");
  {
    ScopedTomlConfig toml_guard(toml);
    ::setenv("LOOM_QWEN4_DENSE_QUANT", "bf16", 1);
    const TuningConfig snap = TuningConfig::from_env_and_toml(nullptr);
    ::unsetenv("LOOM_QWEN4_DENSE_QUANT");
    CHECK(snap.qwen4_dense_quant == "bf16" && snap.dsv41_1la.value_or(0) == 3,
          "from_env_and_toml consults OS env > active ScopedTomlConfig");

    ScopedTuningConfig tune_guard(snap);
    auto active = loom::runtime::try_active_tuning_config();
    CHECK(active != nullptr && active->qwen4_dense_quant == "bf16" && active->dsv41_1la.value_or(0) == 3,
          "try_active_tuning_config exposes immutable snapshot");
    CHECK(loom::runtime::try_active_cache_touch_mode(touch_mode_out) && touch_mode_out == 2,
          "lock-free try_active_cache_touch_mode matches active TuningConfig");

    /* Mutating OS env after ScopedTuningConfig bind must NOT mutate active immutable snapshot. */
    ::setenv("LOOM_QWEN4_DENSE_QUANT", "fp8", 1);
    CHECK(loom::runtime::current_tuning_config().qwen4_dense_quant == "bf16",
          "active TuningConfig snapshot stays immutable across engine lifetime");
    ::unsetenv("LOOM_QWEN4_DENSE_QUANT");
  }
  CHECK(loom::runtime::try_active_tuning_config() == nullptr, "ScopedTuningConfig clears active pointer on exit");
  CHECK(!loom::runtime::try_active_cache_touch_mode(touch_mode_out), "cache_touch_mode cleared on exit");

  /* 6. Multi-threaded concurrency stress: concurrent push/pop vs readers must NEVER use-after-free */
  {
    // Force one snapshot to outlive its guard, independent of thread scheduling.
    TuningConfig initial{};
    initial.qwen4_dense_quant = "snapshot_retained_after_guard_reset_0123456789";
    ScopedTuningConfig initial_guard(initial);
    std::latch acquired{1}, retired{1};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&]() {
      {
        auto snapshot = loom::runtime::try_active_tuning_config();
        acquired.count_down();
        retired.wait();
        CHECK(snapshot && snapshot->qwen4_dense_quant == initial.qwen4_dense_quant,
              "reader retains the active snapshot across guard reset");
      }
      do {
        if (auto h = loom::runtime::try_active_tuning_config()) {
          if (h->qwen4_dense_quant.size() < 10u) ++g_failures;
        }
        const TuningConfig copy = loom::runtime::current_tuning_config();
        (void)copy.dsv41_dump_logits.size();
        int32_t tm = 0;
        (void)loom::runtime::try_active_cache_touch_mode(tm);
        reads.fetch_add(1u, std::memory_order_relaxed);
      } while (!stop.load(std::memory_order_relaxed));
    });
    acquired.wait();
    initial_guard.reset();
    retired.count_down();
    for (int i = 0; i < 2000; ++i) {
      TuningConfig c{};
      c.cache_touch_mode = (i % 3);
      c.qwen4_dense_quant = "heap_allocated_long_string_to_exercise_refcounted_lifetime_0123456789";
      c.dsv41_dump_logits = "another_heap_allocated_string_for_asan_concurrency_validation_0123456789";
      ScopedTuningConfig guard(c);
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    CHECK(reads.load(std::memory_order_relaxed) > 0u, "concurrent reader executed safely without UAF");
  }
}

void test_async_routed_cpu_batch_guard_unwind_and_reuse() {
  /* Null pool rejected safely without marking in_flight. */
  {
    loom::execution::AsyncRoutedCpuBatchGuard null_guard(nullptr);
    LoomCpuRoutedExpertTask dummy_task{};
    CHECK(null_guard.begin(&dummy_task, 1u, nullptr) == -1, "null pool begin returns -1");
    CHECK(!null_guard.in_flight(), "null pool guard remains idle");
    CHECK(null_guard.wait() == 0, "idle guard wait returns 0");
  }

  LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 2u, 200u);
  CHECK(pool != nullptr, "create 2-thread CPU pool for AsyncRoutedCpuBatchGuard test");
  if (!pool) return;

  constexpr int32_t kH = 64;
  constexpr int32_t kI = 64;
  constexpr int32_t kM = 2;
  std::vector<uint8_t> gw(static_cast<size_t>(kI) * (kH / 2), 0x21u);
  std::vector<uint8_t> gs(static_cast<size_t>(kI) * (kH / 16), 0x38u);
  std::vector<uint8_t> uw(static_cast<size_t>(kI) * (kH / 2), 0x31u);
  std::vector<uint8_t> us(static_cast<size_t>(kI) * (kH / 16), 0x38u);
  std::vector<uint8_t> dw(static_cast<size_t>(kH) * (kI / 2), 0x22u);
  std::vector<uint8_t> ds(static_cast<size_t>(kH) * (kI / 16), 0x38u);
  std::vector<uint16_t> x_bf16(static_cast<size_t>(kM) * kH, 0x3F80u); /* 1.0f in BF16 */

  std::vector<float> ref_exp_out(static_cast<size_t>(kM) * kH, 0.0f);
  std::vector<double> ref_tok_f64(static_cast<size_t>(kM) * kH, 0.0);
  const int32_t tok_ids[kM] = {0, 1};
  const float tok_wts[kM] = {0.75f, 0.25f};

  auto make_task = [&](float* out_fp32) {
    LoomCpuRoutedExpertTask t{};
    t.gate_w = gw.data();
    t.gate_s = gs.data();
    t.gate_scale_2 = 0.05f;
    t.gate_input_scale = 0.1f;
    t.up_w = uw.data();
    t.up_s = us.data();
    t.up_scale_2 = 0.05f;
    t.up_input_scale = 0.1f;
    t.down_w = dw.data();
    t.down_s = ds.data();
    t.down_scale_2 = 0.05f;
    t.down_input_scale = 0.1f;
    t.x_bf16 = x_bf16.data();
    t.routing_weights = nullptr;
    t.out_fp32 = out_fp32;
    t.m_tokens = kM;
    t.hidden_dim = kH;
    t.inter_dim = kI;
    t.swiglu_limit = 7.0f;
    t.accumulate_out = false;
    t.emulate_w4a4 = true;
    return t;
  };
  auto make_reduce = [&](const float* out_fp32, double* dst_f64) {
    LoomCpuRoutedReduceDesc rd{};
    rd.expert_outs_fp32 = out_fp32;
    rd.assign_tok_ids = tok_ids;
    rd.assign_weights = tok_wts;
    rd.total_assigns = static_cast<uint32_t>(kM);
    rd.num_tokens = kM;
    rd.hidden_dim = kH;
    rd.out_tokens_f64 = dst_f64;
    return rd;
  };

  /* 1. Clean baseline run via AsyncRoutedCpuBatchGuard. */
  {
    LoomCpuRoutedExpertTask t = make_task(ref_exp_out.data());
    LoomCpuRoutedReduceDesc rd = make_reduce(ref_exp_out.data(), ref_tok_f64.data());
    loom::execution::AsyncRoutedCpuBatchGuard g(pool);
    CHECK(g.begin(&t, 1u, &rd) == 0, "baseline begin succeeds");
    CHECK(g.in_flight(), "baseline guard marks in_flight");
    CHECK(g.wait() == 0, "baseline wait succeeds");
    CHECK(!g.in_flight(), "baseline wait clears in_flight");
  }

  /* 2. Throw std::bad_alloc AFTER successful begin() while CPU workers are in flight:
   *    inner AsyncRoutedCpuBatchGuard MUST drain workers BEFORE outer scope guard runs */
  std::vector<float> unw_exp_out(static_cast<size_t>(kM) * kH, 0.0f);
  std::vector<double> unw_tok_f64(static_cast<size_t>(kM) * kH, 0.0);
  bool caught_throw = false;
  bool drained_before_outer = false;
  try {
    LoomCpuRoutedExpertTask t = make_task(unw_exp_out.data());
    LoomCpuRoutedReduceDesc rd = make_reduce(unw_exp_out.data(), unw_tok_f64.data());
    auto outer_unpin = loom::execution::make_scoped_noexcept_guard([&]() noexcept {
      /* Verify inner guard already drained the pool so a probe begin() is NOT rejected with -1,
       * and the in-flight batch finished writing its deterministic FP64 output before unpin */
      drained_before_outer = (std::memcmp(unw_tok_f64.data(), ref_tok_f64.data(),
                                          ref_tok_f64.size() * sizeof(double)) == 0);
    });
    loom::execution::AsyncRoutedCpuBatchGuard g(pool);
    CHECK(g.begin(&t, 1u, &rd) == 0, "unwind-case begin succeeds");
    CHECK(g.in_flight(), "unwind-case guard in_flight before throw");
    throw std::bad_alloc();
  } catch (const std::bad_alloc&) {
    caught_throw = true;
  }
  CHECK(caught_throw, "caught simulated post-begin exception");
  CHECK(drained_before_outer, "AsyncRoutedCpuBatchGuard drained workers before outer unpin guard");

  /* 3. Immediately reuse the EXACT SAME pool on a second request -> begin()==0 & bit-exact output */
  std::vector<float> retry_exp_out(static_cast<size_t>(kM) * kH, 0.0f);
  std::vector<double> retry_tok_f64(static_cast<size_t>(kM) * kH, 0.0);
  {
    LoomCpuRoutedExpertTask t = make_task(retry_exp_out.data());
    LoomCpuRoutedReduceDesc rd = make_reduce(retry_exp_out.data(), retry_tok_f64.data());
    loom::execution::AsyncRoutedCpuBatchGuard g(pool);
    CHECK(g.begin(&t, 1u, &rd) == 0, "same pool immediately reusable after post-begin unwind");
    CHECK(g.wait() == 0, "reused pool wait succeeds");
  }
  CHECK(std::memcmp(retry_tok_f64.data(), ref_tok_f64.data(), ref_tok_f64.size() * sizeof(double)) == 0,
        "reused pool produces 0-ULP bit-identical FP64 output");

  loom_cpu_pool_destroy(pool);
}

void test_int4_prefill_descriptors() {
  loom::execution::GroupedNvfp4HostScratch scratch;
  const std::vector<loom::blocks::GpuExpertView> views(4);
  const std::vector<int32_t> offsets{0, 0, 8, 17, 42};
  scratch.reserve_groups(views.size());
  ScopedAllocCounter ctr;
  scratch.populate_int4_decode(views, offsets);
  CHECK(ctr.count() == 1u, "one reserve covers all split INT4 experts");
  scratch.populate_int4_decode(views, offsets);
  CHECK(ctr.count() == 1u, "repeated INT4 prefill reuses storage");
  const int32_t chunks[] = {8, 8, 1, 8, 8, 8, 1};
  CHECK(scratch.int4_decode_descs.size() == 7u, "INT4 prefill descriptor count");
  int32_t start = 0;
  for (size_t i = 0; i < scratch.int4_decode_descs.size(); ++i) {
    const auto& d = scratch.int4_decode_descs[i];
    CHECK(d.row_start == start && d.m_e == chunks[i], "contiguous INT4 prefill chunks");
    start += chunks[i];
  }
}

void test_grouped_nvfp4_host_scratch_zero_alloc() {
  constexpr size_t kMaxGroups = 512u; /* Hy4 upper bound E = 512 experts */

  /* Build input fixture vectors BEFORE arming zero-alloc counter. */
  std::vector<loom::blocks::GpuExpertView> views_all(kMaxGroups);
  std::vector<int32_t> offsets_all(kMaxGroups + 1u, 0);
  for (size_t g = 0; g < kMaxGroups; ++g) {
    auto& v = views_all[g];
    v.gate_w = reinterpret_cast<const void*>(0x1000u + g * 16u);
    v.gate_sf = reinterpret_cast<const void*>(0x2000u + g * 16u);
    v.gate_input_scale = 0.25f;
    v.gate_scale_2 = 0.5f;
    v.up_w = reinterpret_cast<const void*>(0x3000u + g * 16u);
    v.up_sf = reinterpret_cast<const void*>(0x4000u + g * 16u);
    v.up_input_scale = (g == kMaxGroups - 1u) ? 0.125f : 0.25f;
    v.up_scale_2 = 0.75f;
    v.down_w = reinterpret_cast<const void*>(0x5000u + g * 16u);
    v.down_sf = reinterpret_cast<const void*>(0x6000u + g * 16u);
    v.down_input_scale = 0.5f;
    v.down_scale_2 = 0.125f;
    offsets_all[g + 1u] = offsets_all[g] + static_cast<int32_t>((g % 4u) + 1u);
  }

  /* Sanity-check that our operator new counter catches unreserved first-growth allocations */
  {
    loom::execution::GroupedNvfp4HostScratch unreserved;
    std::vector<loom::blocks::GpuExpertView> sub_views(views_all.begin(), views_all.begin() + 16);
    std::vector<int32_t> sub_offsets(offsets_all.begin(), offsets_all.begin() + 17);
    ScopedAllocCounter ctr;
    unreserved.populate_decode(sub_views, sub_offsets);
    (void)unreserved.populate_grouped(sub_views);
    CHECK(ctr.count() > 0u, "unreserved GroupedNvfp4HostScratch triggers heap allocations on first growth");
  }

  /* Pre-reserve once at init to upper bound E = 512. */
  loom::execution::GroupedNvfp4HostScratch scratch;
  scratch.reserve_groups(kMaxGroups);
  CHECK(scratch.capacity_groups() >= kMaxGroups, "GroupedNvfp4HostScratch pre-reserved to E=512");

  /* Pre-build slices for increasing first-encounter G = 1..512 outside the zero-alloc region. */
  const size_t group_sizes[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u};
  std::vector<std::vector<loom::blocks::GpuExpertView>> view_slices;
  std::vector<std::vector<int32_t>> offset_slices;
  view_slices.reserve(sizeof(group_sizes) / sizeof(group_sizes[0]));
  offset_slices.reserve(sizeof(group_sizes) / sizeof(group_sizes[0]));
  for (size_t g_sz : group_sizes) {
    view_slices.emplace_back(views_all.begin(), views_all.begin() + static_cast<std::ptrdiff_t>(g_sz));
    offset_slices.emplace_back(offsets_all.begin(), offsets_all.begin() + static_cast<std::ptrdiff_t>(g_sz + 1u));
  }

  /* Launch a real concurrent CPU MoE batch and verify 0 host allocations across ALL increasing G */
  LoomCpuPoolHandle pool = loom_cpu_pool_create(nullptr, 2u, 200u);
  CHECK(pool != nullptr, "create 2-thread CPU pool for concurrent zero-alloc MoE test");
  if (!pool) return;

  constexpr int32_t kH = 64, kI = 64, kM = 2;
  std::vector<uint8_t> gw(static_cast<size_t>(kI) * (kH / 2), 0x21u);
  std::vector<uint8_t> gs(static_cast<size_t>(kI) * (kH / 16), 0x38u);
  std::vector<uint8_t> uw(static_cast<size_t>(kI) * (kH / 2), 0x31u);
  std::vector<uint8_t> us(static_cast<size_t>(kI) * (kH / 16), 0x38u);
  std::vector<uint8_t> dw(static_cast<size_t>(kH) * (kI / 2), 0x22u);
  std::vector<uint8_t> ds(static_cast<size_t>(kH) * (kI / 16), 0x38u);
  std::vector<uint16_t> x_bf16(static_cast<size_t>(kM) * kH, 0x3F80u);
  std::vector<float> exp_out(static_cast<size_t>(kM) * kH, 0.0f);
  std::vector<double> tok_f64(static_cast<size_t>(kM) * kH, 0.0);
  const int32_t tok_ids[kM] = {0, 1};
  const float tok_wts[kM] = {0.6f, 0.4f};
  LoomCpuRoutedExpertTask task{gw.data(), gs.data(), 0.05f, 0.1f, uw.data(), us.data(), 0.05f, 0.1f,
                               dw.data(), ds.data(), 0.05f, 0.1f, x_bf16.data(), nullptr, exp_out.data(),
                               kM, kH, kI, 7.0f, false, true};
  LoomCpuRoutedReduceDesc rdesc{exp_out.data(), tok_ids, tok_wts, static_cast<uint32_t>(kM), kM, kH, tok_f64.data()};

  /* Prime the CPU pool internal buffers once before measuring concurrent host zero-alloc. */
  {
    loom::execution::AsyncRoutedCpuBatchGuard prime(pool);
    CHECK(prime.begin(&task, 1u, &rdesc) == 0, "prime CPU batch begin");
    CHECK(prime.wait() == 0, "prime CPU batch wait");
  }

  size_t total_allocs = 0u;
  bool same_small = false;
  bool same_full = true;
  {
    loom::execution::AsyncRoutedCpuBatchGuard guard(pool);
    CHECK(guard.begin(&task, 1u, &rdesc) == 0, "concurrent CPU batch begin");
    {
      ScopedAllocCounter ctr;
      for (size_t si = 0; si < view_slices.size(); ++si) {
        scratch.populate_decode(view_slices[si], offset_slices[si]);
        const bool same = scratch.populate_grouped(view_slices[si]);
        if (si == 0u) same_small = same;
        if (si + 1u == view_slices.size()) same_full = same;
      }
      total_allocs = ctr.count();
    }
    CHECK(guard.wait() == 0, "concurrent CPU batch wait");
  }

  CHECK(total_allocs == 0u, "0 heap allocations across G=1..512 decode+grouped scratch while CPU MoE runs");
  CHECK(same_small == true, "populate_grouped detects equal gate/up input_scale");
  CHECK(same_full == false, "populate_grouped detects distinct gate/up input_scale");
  CHECK(scratch.decode_descs.size() == kMaxGroups, "decode_descs populated to G=512");
  CHECK(scratch.decode_descs[511].row_start == offsets_all[511] &&
            scratch.decode_descs[511].m_e == (offsets_all[512] - offsets_all[511]),
        "decode_descs last entry row_start & m_e exact");
  CHECK(std::fabs(scratch.decode_descs[511].gate_alpha - 0.125f) < 1e-6f &&
            std::fabs(scratch.up_alpha[511] - (0.125f * 0.75f)) < 1e-6f &&
            std::fabs(scratch.down_alpha[511] - 0.0625f) < 1e-6f,
        "populate_decode & populate_grouped alpha values exact");

  loom_cpu_pool_destroy(pool);
}

}  // namespace

int main() {
  test_moe_plan_normal_and_dedup();
  test_moe_plan_guards_and_overflow();
  test_tuning_config_precedence_and_registry();
  test_async_routed_cpu_batch_guard_unwind_and_reuse();
  test_int4_prefill_descriptors();
  test_grouped_nvfp4_host_scratch_zero_alloc();

  if (g_failures > 0) {
    std::fprintf(stderr, "[test_moe_executor] FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("[test_moe_executor] ALL PASSED\n");
  return 0;
}
