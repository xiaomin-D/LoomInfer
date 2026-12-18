#include "loom.h"
#include "loom_cpu_ops.h"
#include "loom_cuda_ops.h"
#include "loom_device_ops.h"
#include "memory/pal.hpp"
#include "models/model.hpp"
#include "models/registry.hpp"
#include "runtime/env_util.hpp"
#include "runtime/loom_config.hpp"
#include "runtime/mini_json.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <vector>

/* Complete compile-time C ABI layout firewall mirroring server/ffi/src/lib.rs. */
static_assert(sizeof(LoomStatus) == 4 && alignof(LoomStatus) == 4, "LoomStatus ABI mismatch");
static_assert(LOOM_OK == 0 && LOOM_ERR_INVALID_ARG == -1 && LOOM_ERR_OOM_VRAM == -2 &&
                  LOOM_ERR_OOM_HOST == -3 && LOOM_ERR_IO == -4 && LOOM_ERR_CUDA == -5 &&
                  LOOM_ERR_UNSUPPORTED_MODEL == -6 && LOOM_ERR_CAPACITY == -7 &&
                  LOOM_ERR_NOT_FOUND == -8 && LOOM_ERR_SEQ_CORRUPT == -9 &&
                  LOOM_ERR_INTERNAL == -10,
              "LoomStatus enum values must remain ABI-stable");
static_assert(sizeof(LoomDrafterKind) == 4 && alignof(LoomDrafterKind) == 4, "LoomDrafterKind ABI mismatch");
static_assert(sizeof(LoomModelCapabilities) == 48 && alignof(LoomModelCapabilities) == 4,
              "LoomModelCapabilities ABI mismatch");
static_assert(offsetof(LoomModelCapabilities, num_layers) == 0 &&
                  offsetof(LoomModelCapabilities, hidden_size) == 4 &&
                  offsetof(LoomModelCapabilities, vocab_size) == 8 &&
                  offsetof(LoomModelCapabilities, max_context_len) == 12 &&
                  offsetof(LoomModelCapabilities, max_active_seqs) == 16 &&
                  offsetof(LoomModelCapabilities, kv_bytes_per_token_host) == 20 &&
                  offsetof(LoomModelCapabilities, has_engram) == 24 &&
                  offsetof(LoomModelCapabilities, num_engram_layers) == 28 &&
                  offsetof(LoomModelCapabilities, engram_n_hashes) == 32 &&
                  offsetof(LoomModelCapabilities, drafter_kind) == 36 &&
                  offsetof(LoomModelCapabilities, max_draft_k) == 40 &&
                  offsetof(LoomModelCapabilities, supports_stream_mem_ops) == 44,
              "LoomModelCapabilities offset mismatch");
static_assert(sizeof(LoomEngineConfig) == 56 && alignof(LoomEngineConfig) == 8, "LoomEngineConfig ABI mismatch");
static_assert(offsetof(LoomEngineConfig, hf_model_dir) == 0 &&
                  offsetof(LoomEngineConfig, config_toml_path) == 8 &&
                  offsetof(LoomEngineConfig, max_layers_override) == 16 &&
                  offsetof(LoomEngineConfig, dummy_weights) == 20 &&
                  offsetof(LoomEngineConfig, enable_trace) == 21 &&
                  offsetof(LoomEngineConfig, cpu_compute_cores) == 24 &&
                  offsetof(LoomEngineConfig, pinned_budget_bytes) == 32 &&
                  offsetof(LoomEngineConfig, device_id) == 40 &&
                  offsetof(LoomEngineConfig, reserved_pad) == 44 &&
                  offsetof(LoomEngineConfig, struct_size) == 48 &&
                  offsetof(LoomEngineConfig, reserved_abi_pad) == 52,
              "LoomEngineConfig offset mismatch");
static_assert(sizeof(LoomPrefillBatchDesc) == 56 && alignof(LoomPrefillBatchDesc) == 8,
              "LoomPrefillBatchDesc ABI mismatch");
static_assert(offsetof(LoomPrefillBatchDesc, total_tokens) == 32 &&
                  offsetof(LoomPrefillBatchDesc, token_ids) == 40 &&
                  offsetof(LoomPrefillBatchDesc, engram_hashes) == 48,
              "LoomPrefillBatchDesc offset mismatch");
static_assert(sizeof(LoomLogprobEntry) == 8 && alignof(LoomLogprobEntry) == 4, "LoomLogprobEntry ABI mismatch");
static_assert(sizeof(LoomTokenLogprob) == 176 && alignof(LoomTokenLogprob) == 4, "LoomTokenLogprob ABI mismatch");
static_assert(offsetof(LoomTokenLogprob, token_id) == 0 &&
                  offsetof(LoomTokenLogprob, logprob) == 4 &&
                  offsetof(LoomTokenLogprob, num_top_logprobs) == 8 &&
                  offsetof(LoomTokenLogprob, reserved_pad) == 12 &&
                  offsetof(LoomTokenLogprob, top_logprobs) == 16,
              "LoomTokenLogprob offset mismatch");
static_assert(sizeof(LoomSamplingParams) == 48 && alignof(LoomSamplingParams) == 8,
              "LoomSamplingParams ABI mismatch");
static_assert(offsetof(LoomSamplingParams, temperature) == 0 &&
                  offsetof(LoomSamplingParams, top_p) == 4 &&
                  offsetof(LoomSamplingParams, top_k) == 8 &&
                  offsetof(LoomSamplingParams, seed) == 16 &&
                  offsetof(LoomSamplingParams, min_p) == 24 &&
                  offsetof(LoomSamplingParams, repetition_penalty) == 28 &&
                  offsetof(LoomSamplingParams, frequency_penalty) == 32 &&
                  offsetof(LoomSamplingParams, presence_penalty) == 36 &&
                  offsetof(LoomSamplingParams, top_logprobs) == 40 &&
                  offsetof(LoomSamplingParams, return_logprobs) == 44,
              "LoomSamplingParams offset mismatch");
static_assert(sizeof(LoomDecodeBatchDesc) == 48 && alignof(LoomDecodeBatchDesc) == 8,
              "LoomDecodeBatchDesc ABI mismatch");
static_assert(offsetof(LoomDecodeBatchDesc, sampling) == 40, "LoomDecodeBatchDesc offset mismatch");
static_assert(sizeof(LoomStepOutput) == 32 && alignof(LoomStepOutput) == 8, "LoomStepOutput ABI mismatch");
static_assert(offsetof(LoomStepOutput, accepted_tokens) == 16 &&
                  offsetof(LoomStepOutput, token_logprobs) == 24,
              "LoomStepOutput offset mismatch");
static_assert(sizeof(LoomUnifiedSeqDesc) == 80 && alignof(LoomUnifiedSeqDesc) == 8,
              "LoomUnifiedSeqDesc ABI mismatch");
static_assert(offsetof(LoomUnifiedSeqDesc, is_prefill_chunk) == 24 &&
                  offsetof(LoomUnifiedSeqDesc, emit_next_token) == 25 &&
                  offsetof(LoomUnifiedSeqDesc, sampling) == 32,
              "LoomUnifiedSeqDesc offset mismatch");
static_assert(sizeof(LoomUnifiedBatchDesc) == 32 && alignof(LoomUnifiedBatchDesc) == 8,
              "LoomUnifiedBatchDesc ABI mismatch");
static_assert(offsetof(LoomUnifiedBatchDesc, seqs) == 8 &&
                  offsetof(LoomUnifiedBatchDesc, total_input_tokens) == 16 &&
                  offsetof(LoomUnifiedBatchDesc, token_ids) == 24,
              "LoomUnifiedBatchDesc offset mismatch");
static_assert(sizeof(LoomTelemetrySnapshot) == 168 && alignof(LoomTelemetrySnapshot) == 8,
              "LoomTelemetrySnapshot ABI mismatch");
static_assert(offsetof(LoomTelemetrySnapshot, vram_used_bytes) == 48 &&
                  offsetof(LoomTelemetrySnapshot, gpu_expert_hits) == 72 &&
                  offsetof(LoomTelemetrySnapshot, gpu_expert_cache_slots) == 88 &&
                  offsetof(LoomTelemetrySnapshot, engram_prefetch_wait_us) == 96 &&
                  offsetof(LoomTelemetrySnapshot, prefix_cache_hits) == 104 &&
                  offsetof(LoomTelemetrySnapshot, prefix_cache_bytes_used) == 128 &&
                  offsetof(LoomTelemetrySnapshot, vram_total_bytes) == 136 &&
                  offsetof(LoomTelemetrySnapshot, is_unified_memory) == 144 &&
                  offsetof(LoomTelemetrySnapshot, reserved_pad) == 148 &&
                  offsetof(LoomTelemetrySnapshot, hotset_preloaded_l1) == 152 &&
                  offsetof(LoomTelemetrySnapshot, hotset_preloaded_l2) == 156 &&
                  offsetof(LoomTelemetrySnapshot, hotset_tokens_observed) == 160,
              "LoomTelemetrySnapshot offset mismatch");
static_assert(sizeof(LoomEffectiveConfig) == 64 &&
                  sizeof(LoomEffectiveConfig) >= LOOM_EFFECTIVE_CONFIG_V1_SIZE &&
                  alignof(LoomEffectiveConfig) == 8,
              "LoomEffectiveConfig ABI mismatch");
static_assert(offsetof(LoomEffectiveConfig, struct_size) == 0 &&
                  offsetof(LoomEffectiveConfig, reserved_pad) == 4 &&
                  offsetof(LoomEffectiveConfig, device_id) == 8 &&
                  offsetof(LoomEffectiveConfig, cpu_compute_cores) == 12 &&
                  offsetof(LoomEffectiveConfig, cpu_pool_threads) == 16 &&
                  offsetof(LoomEffectiveConfig, max_layers_override) == 20 &&
                  offsetof(LoomEffectiveConfig, pinned_budget_bytes) == 24 &&
                  offsetof(LoomEffectiveConfig, vram_budget_gib) == 32 &&
                  offsetof(LoomEffectiveConfig, ram_budget_gib) == 40 &&
                  offsetof(LoomEffectiveConfig, dense_quant) == 48,
              "LoomEffectiveConfig offset mismatch");

namespace {

/* Explicit single-engine-per-process guard (kernel/device scratch pools are process-scoped). */
std::atomic<bool> g_engine_active{false};
std::atomic<bool> g_nondefault_device_used{false};

/* Zero-allocation thread-local diagnostic buffer for loom_last_error() (noexcept even on OOM). */
thread_local char g_last_error[512] = "";

inline void clear_last_error() noexcept {
  g_last_error[0] = '\0';
}

inline void set_last_error(const char* msg) noexcept {
  if (!msg || msg[0] == '\0') {
    g_last_error[0] = '\0';
    return;
  }
  std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
inline void set_last_errorf(const char* fmt, ...) noexcept {
  if (!fmt) {
    g_last_error[0] = '\0';
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
  va_end(ap);
}

/* Unified C++ exception firewall for every extern "C" status-returning entry point. */
template <typename Fn>
LoomStatus loom_ffi_guard(const char* api_name, Fn&& fn) noexcept {
  clear_last_error();
  try {
    const LoomStatus st = fn();
    if (st == LOOM_OK) {
      clear_last_error();
    } else if (g_last_error[0] == '\0') {
      set_last_errorf("%s failed with status %d", api_name, static_cast<int>(st));
    }
    return st;
  } catch (const std::bad_alloc& e) {
    set_last_errorf("%s: host memory allocation failed (%s)", api_name,
                    (e.what() && e.what()[0] != '\0') ? e.what() : "std::bad_alloc");
    return LOOM_ERR_OOM_HOST;
  } catch (const std::exception& e) {
    set_last_errorf("%s: uncaught C++ exception: %s", api_name,
                    (e.what() && e.what()[0] != '\0') ? e.what() : "std::exception");
    return LOOM_ERR_INTERNAL;
  } catch (...) {
    set_last_errorf("%s: uncaught non-standard C++ exception", api_name);
    return LOOM_ERR_INTERNAL;
  }
}

inline bool validate_token_ids(const int32_t* token_ids, uint32_t count, uint32_t vocab_size) {
  if (count == 0u) return true;
  if (!token_ids || vocab_size == 0u) {
    set_last_error("invalid token_ids pointer or zero vocab_size");
    return false;
  }
  const int32_t v = static_cast<int32_t>(vocab_size);
  for (uint32_t i = 0u; i < count; ++i) {
    if (token_ids[i] < 0 || token_ids[i] >= v) {
      set_last_errorf("token_ids[%u]=%d out of range [0, %u)", i, token_ids[i], vocab_size);
      return false;
    }
  }
  return true;
}

inline bool has_duplicate_seq_ids(const uint64_t* seq_ids, uint32_t count) {
  for (uint32_t i = 0u; i < count; ++i) {
    for (uint32_t j = i + 1u; j < count; ++j) {
      if (seq_ids[i] == seq_ids[j]) {
        set_last_errorf("duplicate seq_id %llu in batch", static_cast<unsigned long long>(seq_ids[i]));
        return true;
      }
    }
  }
  return false;
}

inline bool validate_sampling_params(const LoomSamplingParams& sp) {
  if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) {
    set_last_error("invalid sampling temperature (expected finite >= 0)");
    return false;
  }
  if (!std::isfinite(sp.top_p) || sp.top_p < 0.0f || sp.top_p > 1.0f) {
    set_last_error("invalid sampling top_p (expected finite in [0, 1])");
    return false;
  }
  if (sp.top_k < 0) {
    set_last_error("invalid sampling top_k (expected >= 0)");
    return false;
  }
  if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
    set_last_error("invalid sampling min_p (expected finite in [0, 1])");
    return false;
  }
  if (!std::isfinite(sp.repetition_penalty) || sp.repetition_penalty < 0.0f) {
    set_last_error("invalid sampling repetition_penalty (expected finite >= 0)");
    return false;
  }
  if (!std::isfinite(sp.frequency_penalty) || !std::isfinite(sp.presence_penalty)) {
    set_last_error("invalid sampling frequency/presence penalty (expected finite)");
    return false;
  }
  if (sp.top_logprobs > LOOM_MAX_TOP_LOGPROBS) {
    set_last_errorf("invalid sampling top_logprobs %u > LOOM_MAX_TOP_LOGPROBS (%u)",
                    sp.top_logprobs, LOOM_MAX_TOP_LOGPROBS);
    return false;
  }
  if (sp.return_logprobs > 1u) {
    set_last_errorf("invalid sampling return_logprobs %u (expected 0 or 1)", sp.return_logprobs);
    return false;
  }
  return true;
}

LoomStatus detect_hf_arch(const char* hf_model_dir, std::string& out_arch) {
  out_arch.clear();
  if (!hf_model_dir || hf_model_dir[0] == '\0') {
    set_last_error("empty model directory path");
    std::fprintf(stderr, "[Loom] ERROR: Empty model directory path\n");
    return LOOM_ERR_INVALID_ARG;
  }
  std::error_code ec;
  const std::filesystem::path dir(hf_model_dir);
  if (!std::filesystem::exists(dir, ec)) {
    set_last_errorf("model directory '%s' does not exist", hf_model_dir);
    std::fprintf(stderr, "[Loom] ERROR: Model directory '%s' does not exist\n", hf_model_dir);
    return LOOM_ERR_IO;
  }
  if (!std::filesystem::is_directory(dir, ec)) {
    set_last_errorf("model path '%s' is not a directory", hf_model_dir);
    std::fprintf(stderr,
                 "[Loom] ERROR: Model path '%s' is not a directory (expected a Hugging Face checkpoint directory)\n",
                 hf_model_dir);
    return LOOM_ERR_IO;
  }
  const std::filesystem::path cfg_path = dir / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path, ec)) {
    set_last_errorf("missing config.json in model directory '%s'", hf_model_dir);
    std::fprintf(stderr,
                 "[Loom] ERROR: Missing config.json in model directory '%s' "
                 "(expected a Hugging Face safetensors checkpoint)\n",
                 hf_model_dir);
    return LOOM_ERR_IO;
  }
  std::ifstream ifs(cfg_path, std::ios::binary);
  if (!ifs) {
    set_last_errorf("unable to read '%s'", cfg_path.string().c_str());
    std::fprintf(stderr, "[Loom] ERROR: Unable to read '%s'\n", cfg_path.string().c_str());
    return LOOM_ERR_IO;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string json_str = ss.str();
  loom::runtime::JsonVal root;
  loom::runtime::MiniJsonParser parser(json_str);
  if (!parser.parse(root) || !root.is_obj()) {
    set_last_errorf("malformed JSON in '%s'", cfg_path.string().c_str());
    std::fprintf(stderr, "[Loom] ERROR: Malformed JSON in '%s'\n", cfg_path.string().c_str());
    return LOOM_ERR_INVALID_ARG;
  }
  if (const auto* archs = root.get("architectures"); archs && archs->is_arr() &&
      !archs->arr().empty() && archs->arr()[0].is_str()) {
    out_arch = archs->arr()[0].str();
    return LOOM_OK;
  }
  if (const auto* mt = root.get("model_type"); mt && mt->is_str()) {
    out_arch = mt->str();
    return LOOM_OK;
  }
  set_last_errorf("'%s' is missing 'architectures' and 'model_type' fields", cfg_path.string().c_str());
  std::fprintf(stderr,
               "[Loom] ERROR: '%s' is missing 'architectures' and 'model_type' fields\n",
               cfg_path.string().c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

}  // namespace

struct LoomEngine {
  LoomCudaDeviceInfo gpu_info{};
  LoomCpuPoolHandle cpu_pool = nullptr;
  std::unique_ptr<loom::ILoomModel> model;
  LoomTelemetrySnapshot telemetry{};
  LoomEffectiveConfig effective_config{};
  loom::runtime::ScopedTomlConfig scoped_toml;
  loom::runtime::TuningConfig tuning{};
  loom::runtime::ScopedTuningConfig scoped_tuning;
  int32_t device_id = 0;
  uint32_t driver_core_id = 0;
  bool pin_driver_core = false;
  bool owns_process_slot = false;

  void bind_device() const {
    if (device_id > 0 || g_nondefault_device_used.load(std::memory_order_acquire)) {
      (void)loom_cuda_set_device(device_id);
    }
  }

  void maybe_pin_driver_thread() const {
    if (!pin_driver_core) return;
    static thread_local uint32_t s_pinned_core = 0xFFFFFFFFu;
    if (s_pinned_core != driver_core_id) {
      loom::pal::pin_current_thread_to_core(driver_core_id);
      s_pinned_core = driver_core_id;
    }
  }

  ~LoomEngine() {
    bind_device();
    model.reset();
    scoped_tuning.reset();
    scoped_toml.reset();
    if (cpu_pool) {
      loom_cpu_pool_destroy(cpu_pool);
      cpu_pool = nullptr;
    }
    if (owns_process_slot) {
      bind_device();
      (void)loom_cuda_release_scratch();
      owns_process_slot = false;
      /* Release the process-wide single-engine slot LAST, after full GPU/CPU teardown completes. */
      g_engine_active.store(false, std::memory_order_release);
    }
  }
};

/* Shared internal init body operating strictly on a sanitized, fully copied LoomEngineConfig
 * (v1 callers never have offsets >= 48 read from their input pointer!). */
static LoomStatus engine_init_sanitized(const LoomEngineConfig& in_cfg,
                                        LoomEngineHandle* out_handle,
                                        LoomModelCapabilities* out_caps) {
  if (!in_cfg.dummy_weights && (!in_cfg.hf_model_dir || in_cfg.hf_model_dir[0] == '\0')) {
    set_last_error("hf_model_dir must be non-empty when dummy_weights is false");
    return LOOM_ERR_INVALID_ARG;
  }
  if (in_cfg.device_id < 0) {
    set_last_errorf("invalid device_id %d (expected >= 0)", in_cfg.device_id);
    return LOOM_ERR_INVALID_ARG;
  }
  if (in_cfg.reserved_pad != 0u) {
    set_last_errorf("LoomEngineConfig.reserved_pad must be 0 (got %u)", in_cfg.reserved_pad);
    return LOOM_ERR_INVALID_ARG;
  }

  /* Allocate handle shell first so CAS + owns_process_slot=true is strictly noexcept! */
  auto engine = std::make_unique<LoomEngine>();
  bool expected_inactive = false;
  if (!g_engine_active.compare_exchange_strong(expected_inactive, true, std::memory_order_acq_rel)) {
    set_last_error(
        "single-engine-per-process contract violated: an active LoomEngine already exists "
        "(call loom_engine_shutdown before initializing another engine)");
    return LOOM_ERR_CAPACITY;
  }
  /* RAII ownership ensures g_engine_active is ALWAYS released on any early error or exception! */
  engine->owns_process_slot = true;

  /* Validate model directory & architecture early before spinning up GPU/CPU pools.
   * Synthetic test aliases ("mock", "dummy") are strictly forbidden for real checkpoints! */
  std::string arch = "mock";
  if (!in_cfg.dummy_weights) {
    LoomStatus ast = detect_hf_arch(in_cfg.hf_model_dir, arch);
    if (ast != LOOM_OK) return ast;
    if (loom::ModelRegistry::is_synthetic_arch(arch) ||
        !loom::ModelRegistry::instance().has_arch(arch)) {
      set_last_errorf("unsupported model architecture '%s' in '%s/config.json'", arch.c_str(), in_cfg.hf_model_dir);
      std::fprintf(stderr,
                   "[Loom] ERROR: Unsupported model architecture '%s' in '%s/config.json' "
                   "(supported: Qwen4Moe, HYV4Flash, DeepseekV41)\n",
                   arch.c_str(), in_cfg.hf_model_dir);
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
  }

  /* 1. Optional TOML config file (strict precedence: CLI > Env > TOML > Auto). */
  loom::runtime::LoomTomlConfig toml_cfg{};
  const bool has_toml = (in_cfg.config_toml_path && in_cfg.config_toml_path[0] != '\0');
  if (has_toml) {
    std::string cfg_err;
    LoomStatus tst = loom::runtime::LoomTomlConfig::load_file(in_cfg.config_toml_path, toml_cfg, cfg_err);
    if (tst != LOOM_OK) {
      set_last_errorf("TOML config error: %s", cfg_err.c_str());
      std::fprintf(stderr, "[Loom][Config] ERROR: %s\n", cfg_err.c_str());
      return tst;
    }
    toml_cfg.log_summary();
    engine->scoped_toml = loom::runtime::ScopedTomlConfig(toml_cfg);
  }
  engine->tuning = loom::runtime::TuningConfig::from_env_and_toml(has_toml ? &toml_cfg : nullptr);
  engine->scoped_tuning = loom::runtime::ScopedTuningConfig(engine->tuning);

  LoomEngineConfig effective_cfg = in_cfg;
  if (effective_cfg.max_layers_override == 0u && toml_cfg.max_layers.has_value()) {
    effective_cfg.max_layers_override = *toml_cfg.max_layers;
  }
  if (effective_cfg.cpu_compute_cores == 0u && toml_cfg.cpu_compute_cores.has_value()) {
    effective_cfg.cpu_compute_cores = *toml_cfg.cpu_compute_cores;
  }
  if (effective_cfg.pinned_budget_bytes == 0ULL && toml_cfg.pinned_budget_bytes.has_value()) {
    effective_cfg.pinned_budget_bytes = *toml_cfg.pinned_budget_bytes;
  }
  if (!effective_cfg.enable_trace && toml_cfg.enable_trace.has_value()) {
    effective_cfg.enable_trace = *toml_cfg.enable_trace;
  }

  /* 2. GPU device selection (CLI device_id > Env LOOM_CUDA_DEVICE > TOML [engine].device_id > 0). */
  int32_t selected_dev = effective_cfg.device_id;
  if (selected_dev == 0) {
    selected_dev = engine->tuning.cuda_device;
  }
  if (selected_dev < 0) {
    set_last_errorf("invalid resolved GPU device_id %d (expected >= 0)", selected_dev);
    return LOOM_ERR_INVALID_ARG;
  }
  if (loom_cuda_set_device(selected_dev) != 0) {
    if (loom_device_backend_kind() != LOOM_DEVICE_BACKEND_CPU_STUB || selected_dev != 0) {
      set_last_errorf("failed to select GPU device %d", selected_dev);
      std::fprintf(stderr, "[Loom] ERROR: Failed to select GPU device %d\n", selected_dev);
      return LOOM_ERR_INVALID_ARG;
    }
  }
  if (selected_dev > 0) {
    g_nondefault_device_used.store(true, std::memory_order_release);
  }
  engine->device_id = selected_dev;
  effective_cfg.device_id = selected_dev;

  loom_cuda_probe_device(selected_dev, &engine->gpu_info);
  std::fprintf(stderr, "[Loom] GPU[%d]: %s (SM %d.%d, %.2f GiB, StreamMemOps=%d)\n",
               selected_dev,
               engine->gpu_info.name,
               engine->gpu_info.sm_major,
               engine->gpu_info.sm_minor,
               static_cast<double>(engine->gpu_info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
               engine->gpu_info.can_use_stream_mem_ops ? 1 : 0);

  /* Auto-pin distinct physical cores for internal CPU MoE workers, leaving core 0 (and 1 OS core
   * on >=16-core hosts) unpinned for the driver/OS. NEVER silently pin the caller's thread unless
   * explicitly opted in via LOOM_PIN_DRIVER_THREAD=1! */
  const std::vector<uint32_t> phys_cores = loom::pal::detect_physical_core_ids();
  const uint32_t auto_cores =
      (phys_cores.size() >= 16u)
          ? std::min<uint32_t>(static_cast<uint32_t>(phys_cores.size() - 2u), 14u)
          : ((phys_cores.size() > 1u) ? static_cast<uint32_t>(phys_cores.size() - 1u) : 1u);
  uint32_t n_cores = effective_cfg.cpu_compute_cores > 0 ? effective_cfg.cpu_compute_cores : auto_cores;
  std::vector<uint32_t> core_ids;
  core_ids.reserve(n_cores);
  const size_t start_idx = (phys_cores.size() > n_cores) ? 1 : 0;
  for (uint32_t i = 0; i < n_cores; ++i) {
    core_ids.push_back(phys_cores[(start_idx + i) % phys_cores.size()]);
  }
  const bool opt_in_pin_driver = engine->tuning.pin_driver_thread;
  if (phys_cores.size() > n_cores) {
    engine->driver_core_id = phys_cores[0];
    engine->pin_driver_core = opt_in_pin_driver;
  }
  engine->cpu_pool = loom_cpu_pool_create(core_ids.data(), n_cores, 5000);
  std::fprintf(stderr, "[Loom] CPU Pool: %u pinned threads (AVX512-BF16=%d, driver_core=%u, caller_pin=%s)\n",
               n_cores, loom_cpu_has_avx512_bf16() ? 1 : 0, engine->driver_core_id,
               engine->pin_driver_core ? "opt-in" : "off");

  std::fprintf(stderr, "[Loom] Detected HF architecture: %s\n", arch.c_str());
  engine->model = loom::create_model_by_arch(arch);
  if (!engine->model) {
    set_last_errorf("no registered model factory for architecture '%s'", arch.c_str());
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  engine->model->set_cpu_pool(engine->cpu_pool);

  LoomStatus st = engine->model->load(effective_cfg);
  if (st != LOOM_OK) {
    if (g_last_error[0] == '\0') {
      set_last_errorf("model->load('%s') failed with status %d", arch.c_str(), static_cast<int>(st));
    }
    return st;
  }

  engine->telemetry.host_pinned_bytes = engine->model->host_pinned_bytes();
  engine->telemetry.vram_used_bytes = engine->model->vram_used_bytes();
  engine->telemetry.vram_total_bytes = engine->gpu_info.total_vram_bytes;
  engine->telemetry.is_unified_memory = loom_device_is_unified_memory() ? 1u : 0u;

  /* Snapshot finalized runtime config (CLI > Env > TOML > Default) for control-plane telemetry. */
  engine->effective_config = LoomEffectiveConfig{};
  engine->effective_config.struct_size = static_cast<uint32_t>(sizeof(LoomEffectiveConfig));
  engine->effective_config.reserved_pad = 0u;
  engine->effective_config.device_id = engine->device_id;
  engine->effective_config.cpu_compute_cores = effective_cfg.cpu_compute_cores;
  engine->effective_config.cpu_pool_threads = n_cores;
  engine->effective_config.max_layers_override = effective_cfg.max_layers_override;
  engine->effective_config.pinned_budget_bytes = effective_cfg.pinned_budget_bytes;
  engine->effective_config.vram_budget_gib = engine->tuning.vram_budget_gib.value_or(0.0);
  engine->effective_config.ram_budget_gib = engine->tuning.ram_budget_gib.value_or(0.0);
  {
    std::string dq;
    for (char ch : engine->tuning.qwen4_dense_quant) {
      if (!std::isspace(static_cast<unsigned char>(ch))) {
        dq.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      }
    }
    if (dq.empty()) dq = "auto";
    std::snprintf(engine->effective_config.dense_quant, sizeof(engine->effective_config.dense_quant),
                  "%s", dq.c_str());
  }

  *out_caps = engine->model->capabilities();
  out_caps->supports_stream_mem_ops = engine->gpu_info.can_use_stream_mem_ops;
  *out_handle = engine.release();
  return LOOM_OK;
}

extern "C" {

uint32_t loom_abi_version(void) {
  return LOOM_ABI_VERSION;
}

const char* loom_last_error(void) {
  return g_last_error;
}

LoomStatus loom_engine_init(const LoomEngineConfig* cfg,
                            LoomEngineHandle* out_handle,
                            LoomModelCapabilities* out_caps) {
  return loom_ffi_guard("loom_engine_init", [&]() -> LoomStatus {
    if (!cfg || !out_handle || !out_caps) {
      set_last_error("cfg, out_handle, and out_caps must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    /* Binary-compatible v1 path: copy ONLY the 48-byte v1 prefix (offsets 0..47) and NEVER read
     * v2 tail fields (struct_size / reserved_abi_pad) so legacy v1 callers have zero OOB reads! */
    constexpr size_t kEngineConfigV1Bytes = offsetof(LoomEngineConfig, struct_size);
    static_assert(kEngineConfigV1Bytes == 48, "LoomEngineConfig v1 prefix must stay exactly 48 bytes");
    LoomEngineConfig sanitized{};
    std::memcpy(&sanitized, cfg, kEngineConfigV1Bytes);
    sanitized.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
    sanitized.reserved_abi_pad = 0u;
    return engine_init_sanitized(sanitized, out_handle, out_caps);
  });
}

LoomStatus loom_engine_init_v2(const LoomEngineConfig* cfg,
                               LoomEngineHandle* out_handle,
                               LoomModelCapabilities* out_caps) {
  return loom_ffi_guard("loom_engine_init_v2", [&]() -> LoomStatus {
    if (!cfg || !out_handle || !out_caps) {
      set_last_error("cfg, out_handle, and out_caps must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (cfg->struct_size != sizeof(LoomEngineConfig)) {
      set_last_errorf(
          "LoomEngineConfig.struct_size mismatch: got %u, expected %zu "
          "(use loom_engine_init for unversioned v1 structs)",
          cfg->struct_size, sizeof(LoomEngineConfig));
      return LOOM_ERR_INVALID_ARG;
    }
    if (cfg->reserved_abi_pad != 0u) {
      set_last_errorf("LoomEngineConfig.reserved_abi_pad must be 0 (got %u)", cfg->reserved_abi_pad);
      return LOOM_ERR_INVALID_ARG;
    }
    return engine_init_sanitized(*cfg, out_handle, out_caps);
  });
}

void loom_engine_shutdown(LoomEngineHandle handle) {
  try {
    delete handle;
  } catch (...) {
    /* Never unwind across the C ABI boundary on shutdown. */
    g_engine_active.store(false, std::memory_order_release);
  }
}

LoomStatus loom_seq_create(LoomEngineHandle handle,
                           uint64_t seq_id,
                           const uint64_t* prefix_block_hashes,
                           uint32_t num_prefix_blocks,
                           uint32_t* out_matched_prefix_tokens) {
  return loom_ffi_guard("loom_seq_create", [&]() -> LoomStatus {
    if (!handle || !out_matched_prefix_tokens) {
      set_last_error("handle and out_matched_prefix_tokens must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (num_prefix_blocks > 0 && !prefix_block_hashes) {
      set_last_error("prefix_block_hashes must be non-NULL when num_prefix_blocks > 0");
      return LOOM_ERR_INVALID_ARG;
    }
    handle->bind_device();
    handle->maybe_pin_driver_thread();
    if (handle->model) {
      LoomStatus st = handle->model->create_sequence(seq_id, prefix_block_hashes, num_prefix_blocks,
                                                     out_matched_prefix_tokens);
      if (st == LOOM_OK) {
        handle->model->clear_sequence_logit_mask(seq_id);
      }
      return st;
    }
    *out_matched_prefix_tokens = 0;
    return LOOM_OK;
  });
}

LoomStatus loom_seq_release(LoomEngineHandle handle, uint64_t seq_id, bool keep_as_prefix) {
  return loom_ffi_guard("loom_seq_release", [&]() -> LoomStatus {
    if (!handle) {
      set_last_error("handle must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    handle->bind_device();
    if (handle->model) {
      handle->model->clear_sequence_logit_mask(seq_id);
      handle->model->release_sequence(seq_id, keep_as_prefix);
    }
    return LOOM_OK;
  });
}

LoomStatus loom_seq_set_logit_mask(LoomEngineHandle handle,
                                   uint64_t seq_id,
                                   const uint64_t* allowed_bitset,
                                   uint32_t num_words) {
  return loom_ffi_guard("loom_seq_set_logit_mask", [&]() -> LoomStatus {
    if (!handle || !handle->model) {
      set_last_error("handle must be non-NULL and initialized");
      return LOOM_ERR_INVALID_ARG;
    }
    if (num_words > 0u && !allowed_bitset) {
      set_last_error("allowed_bitset must be non-NULL when num_words > 0");
      return LOOM_ERR_INVALID_ARG;
    }
    handle->model->clear_last_error_detail();
    const LoomStatus st = handle->model->set_sequence_logit_mask(seq_id, allowed_bitset, num_words);
    if (st != LOOM_OK && handle->model->last_error_detail()[0] != '\0') {
      set_last_error(handle->model->last_error_detail());
    }
    return st;
  });
}

LoomStatus loom_step_prefill(LoomEngineHandle handle,
                             const LoomPrefillBatchDesc* batch,
                             const LoomSamplingParams* sampling,
                             int32_t* out_first_tokens) {
  return loom_ffi_guard("loom_step_prefill", [&]() -> LoomStatus {
    if (!handle || !handle->model || !batch || !sampling) {
      set_last_error("handle, batch, and sampling must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (!validate_sampling_params(*sampling)) return LOOM_ERR_INVALID_ARG;
    if (batch->num_seqs == 0u) {
      if (batch->total_tokens != 0u) {
        set_last_error("total_tokens must be 0 when num_seqs == 0");
        return LOOM_ERR_INVALID_ARG;
      }
      return LOOM_OK;
    }
    if (!out_first_tokens || !batch->seq_ids || !batch->cu_seqlens || !batch->pos_offsets) {
      set_last_error("prefill batch descriptor arrays and out_first_tokens must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (batch->total_tokens > 0u && !batch->token_ids) {
      set_last_error("token_ids must be non-NULL when total_tokens > 0");
      return LOOM_ERR_INVALID_ARG;
    }
    if (batch->cu_seqlens[0] != 0u) {
      set_last_error("cu_seqlens[0] must be 0");
      return LOOM_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < batch->num_seqs; ++i) {
      if (batch->cu_seqlens[i + 1] < batch->cu_seqlens[i]) {
        set_last_error("cu_seqlens must be non-decreasing");
        return LOOM_ERR_INVALID_ARG;
      }
    }
    if (batch->cu_seqlens[batch->num_seqs] != batch->total_tokens) {
      set_last_error("cu_seqlens[num_seqs] must equal total_tokens");
      return LOOM_ERR_INVALID_ARG;
    }
    if (has_duplicate_seq_ids(batch->seq_ids, batch->num_seqs)) return LOOM_ERR_INVALID_ARG;
    const uint32_t vocab_size = handle->model->capabilities().vocab_size;
    if (!validate_token_ids(batch->token_ids, batch->total_tokens, vocab_size)) {
      return LOOM_ERR_INVALID_ARG;
    }
    handle->bind_device();
    handle->maybe_pin_driver_thread();
    handle->model->clear_last_error_detail();
    const LoomStatus st = handle->model->prefill_chunk(*batch, *sampling, out_first_tokens);
    if (st != LOOM_OK && handle->model->last_error_detail()[0] != '\0') {
      set_last_error(handle->model->last_error_detail());
    }
    return st;
  });
}

LoomStatus loom_step_decode_verify(LoomEngineHandle handle,
                                   const LoomDecodeBatchDesc* batch,
                                   LoomStepOutput* out_tokens) {
  return loom_ffi_guard("loom_step_decode_verify", [&]() -> LoomStatus {
    if (!handle || !handle->model || !batch || !out_tokens) {
      set_last_error("handle, batch, and out_tokens must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (batch->num_seqs == 0u) {
      out_tokens->num_seqs = 0u;
      return LOOM_OK;
    }
    if (!batch->seq_ids || !batch->last_token_ids || !batch->sampling ||
        !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
      set_last_error("decode batch descriptor arrays and out_tokens buffers must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (has_duplicate_seq_ids(batch->seq_ids, batch->num_seqs)) return LOOM_ERR_INVALID_ARG;
    const uint32_t vocab_size = handle->model->capabilities().vocab_size;
    if (!validate_token_ids(batch->last_token_ids, batch->num_seqs, vocab_size)) {
      return LOOM_ERR_INVALID_ARG;
    }
    for (uint32_t s = 0; s < batch->num_seqs; ++s) {
      if (!validate_sampling_params(batch->sampling[s])) return LOOM_ERR_INVALID_ARG;
    }
    handle->bind_device();
    handle->maybe_pin_driver_thread();
    handle->model->clear_last_error_detail();
    const LoomStatus st = handle->model->decode_verify(*batch, out_tokens);
    if (st != LOOM_OK && handle->model->last_error_detail()[0] != '\0') {
      set_last_error(handle->model->last_error_detail());
    }
    return st;
  });
}

LoomStatus loom_step_unified(LoomEngineHandle handle,
                             const LoomUnifiedBatchDesc* batch,
                             LoomStepOutput* out_tokens) {
  return loom_ffi_guard("loom_step_unified", [&]() -> LoomStatus {
    if (!handle || !handle->model || !batch || !out_tokens) {
      set_last_error("handle, batch, and out_tokens must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (batch->num_seqs == 0u) {
      out_tokens->num_seqs = 0u;
      return LOOM_OK;
    }
    if (!batch->seqs || !out_tokens->accepted_counts || !out_tokens->accepted_tokens) {
      set_last_error("unified batch seqs and out_tokens buffers must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (batch->total_input_tokens > 0u && !batch->token_ids) {
      set_last_error("token_ids must be non-NULL when total_input_tokens > 0");
      return LOOM_ERR_INVALID_ARG;
    }
    const uint32_t vocab_size = handle->model->capabilities().vocab_size;
    for (uint32_t s = 0; s < batch->num_seqs; ++s) {
      const auto& sd = batch->seqs[s];
      if (!validate_sampling_params(sd.sampling)) return LOOM_ERR_INVALID_ARG;
      for (uint32_t j = s + 1u; j < batch->num_seqs; ++j) {
        if (batch->seqs[j].seq_id == sd.seq_id) {
          set_last_errorf("duplicate seq_id %llu in unified batch", static_cast<unsigned long long>(sd.seq_id));
          return LOOM_ERR_INVALID_ARG;
        }
      }
      if (sd.num_tokens > 0u && !batch->token_ids) {
        set_last_error("token_ids must be non-NULL when slice num_tokens > 0");
        return LOOM_ERR_INVALID_ARG;
      }
      const uint64_t end_off = static_cast<uint64_t>(sd.token_offset) + static_cast<uint64_t>(sd.num_tokens);
      if (end_off > static_cast<uint64_t>(batch->total_input_tokens)) {
        set_last_errorf("unified slice %u token range [%u, %llu) exceeds total_input_tokens %u",
                        s, sd.token_offset, static_cast<unsigned long long>(end_off), batch->total_input_tokens);
        return LOOM_ERR_INVALID_ARG;
      }
      if (sd.num_tokens > 0u &&
          !validate_token_ids(batch->token_ids + sd.token_offset, sd.num_tokens, vocab_size)) {
        return LOOM_ERR_INVALID_ARG;
      }
    }
    handle->bind_device();
    handle->maybe_pin_driver_thread();
    handle->model->clear_last_error_detail();
    const LoomStatus st = handle->model->step_unified(*batch, out_tokens);
    if (st != LOOM_OK && handle->model->last_error_detail()[0] != '\0') {
      set_last_error(handle->model->last_error_detail());
    }
    return st;
  });
}

LoomStatus loom_get_telemetry(LoomEngineHandle handle, LoomTelemetrySnapshot* out_stats) {
  return loom_ffi_guard("loom_get_telemetry", [&]() -> LoomStatus {
    if (!handle || !out_stats) {
      set_last_error("handle and out_stats must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    handle->bind_device();
    if (handle->model) {
      handle->model->fill_telemetry(handle->telemetry);
    }
    handle->telemetry.vram_total_bytes = handle->gpu_info.total_vram_bytes;
    handle->telemetry.is_unified_memory = loom_device_is_unified_memory() ? 1u : 0u;
    *out_stats = handle->telemetry;
    return LOOM_OK;
  });
}

LoomStatus loom_engine_get_effective_config(LoomEngineHandle handle, LoomEffectiveConfig* out_cfg) {
  return loom_ffi_guard("loom_engine_get_effective_config", [&]() -> LoomStatus {
    if (!handle || !out_cfg) {
      set_last_error("handle and out_cfg must be non-NULL");
      return LOOM_ERR_INVALID_ARG;
    }
    if (out_cfg->struct_size < LOOM_EFFECTIVE_CONFIG_V1_SIZE) {
      set_last_errorf("LoomEffectiveConfig.struct_size too small: got %u, minimum %u",
                      out_cfg->struct_size, LOOM_EFFECTIVE_CONFIG_V1_SIZE);
      return LOOM_ERR_INVALID_ARG;
    }
    if (out_cfg->reserved_pad != 0u) {
      set_last_errorf("LoomEffectiveConfig.reserved_pad must be 0 (got %u)", out_cfg->reserved_pad);
      return LOOM_ERR_INVALID_ARG;
    }
    const size_t copy_bytes =
        std::min<size_t>(static_cast<size_t>(out_cfg->struct_size), sizeof(LoomEffectiveConfig));
    std::memcpy(out_cfg, &handle->effective_config, copy_bytes);
    out_cfg->struct_size = static_cast<uint32_t>(copy_bytes);
    return LOOM_OK;
  });
}

}  // extern "C"
