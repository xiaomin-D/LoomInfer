#include "kernel_env.h"
#include "loom_runtime.h"

#include <atomic>
#include <cstddef>

namespace loom::kernels {

namespace {

constexpr size_t kNumKnobs = static_cast<size_t>(KernelKnob::kCount);

struct KnobFallbackMeta {
  const char* env_name;
  int default_val;
  bool is_bool;
};

constexpr KnobFallbackMeta kKnobMeta[kNumKnobs] = {
    {"LOOM_DSV41_STRICT_TC", 1, false},
    {"LOOM_BF16_TC_DECODE", 1, true},
    {"LOOM_BF16_TC_GSK", 1, true},
    {"LOOM_BF16_TC_LMHEAD", 0, true},
    {"LOOM_IHC_SPLIT", 1, true},
    {"LOOM_QWEN4_FP8_MOE_TC", 1, true},
    {"LOOM_QWEN4_MOE_W4A4", 1, true},
    {"LOOM_SM120_FP4_TC_DECODE", 1, true},
    {"LOOM_SM120_FP8_PREFILL_TC", 1, true},
    {"LOOM_SM120_MXFP8_DECODE", 1, true},
};

std::atomic<bool> g_kernel_cfg_set{false};
std::atomic<int32_t> g_knobs[kNumKnobs] = {
    1, 1, 1, 0, 1, 1, 1, 1, 1, 1,
};

}  // namespace

int kernel_knob_int(KernelKnob knob) noexcept {
  const size_t idx = static_cast<size_t>(knob);
  if (idx >= kNumKnobs) return 0;
  if (g_kernel_cfg_set.load(std::memory_order_acquire)) {
    return g_knobs[idx].load(std::memory_order_relaxed);
  }
  const auto& meta = kKnobMeta[idx];
  const char* raw = kernel_env_raw(meta.env_name);
  if (!raw) return meta.default_val;
  if (meta.is_bool) {
    bool b = (meta.default_val != 0);
    if (kernel_env_try_bool(raw, b)) return b ? 1 : 0;
    int parsed = 0;
    return kernel_env_try_int(raw, parsed) ? (parsed != 0 ? 1 : 0) : meta.default_val;
  }
  int parsed = 0;
  return kernel_env_try_int(raw, parsed) ? parsed : meta.default_val;
}

}  // namespace loom::kernels

extern "C" {

int32_t loom_device_set_kernel_config(const LoomKernelConfig* cfg) {
  if (!cfg) {
    loom::kernels::g_kernel_cfg_set.store(false, std::memory_order_release);
    return 0;
  }
  if (cfg->struct_size != sizeof(LoomKernelConfig)) return -1;
  if (cfg->dsv41_strict_tc < 0 || cfg->dsv41_strict_tc > 2) return -1;
  using K = loom::kernels::KernelKnob;
  auto store = [](K k, int32_t v) {
    loom::kernels::g_knobs[static_cast<size_t>(k)].store(v, std::memory_order_relaxed);
  };
  store(K::kDsv41StrictTc, cfg->dsv41_strict_tc);
  store(K::kBf16TcDecode, cfg->bf16_tc_decode ? 1 : 0);
  store(K::kBf16TcGsk, cfg->bf16_tc_gsk ? 1 : 0);
  store(K::kBf16TcLmhead, cfg->bf16_tc_lmhead ? 1 : 0);
  store(K::kIhcSplit, cfg->ihc_split ? 1 : 0);
  store(K::kQwen4Fp8MoeTc, cfg->qwen4_fp8_moe_tc ? 1 : 0);
  store(K::kQwen4MoeW4A4, cfg->qwen4_moe_w4a4 ? 1 : 0);
  store(K::kSm120Fp4TcDecode, cfg->sm120_fp4_tc_decode ? 1 : 0);
  store(K::kSm120Fp8PrefillTc, cfg->sm120_fp8_prefill_tc ? 1 : 0);
  store(K::kSm120Mxfp8Decode, cfg->sm120_mxfp8_decode ? 1 : 0);
  loom::kernels::g_kernel_cfg_set.store(true, std::memory_order_release);
  return 0;
}

}  // extern "C"
