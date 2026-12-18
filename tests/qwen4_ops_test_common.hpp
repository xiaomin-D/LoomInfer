#ifndef LOOM_TESTS_QWEN4_OPS_TEST_COMMON_HPP
#define LOOM_TESTS_QWEN4_OPS_TEST_COMMON_HPP

#include "loom_device_ops.h"
#include "loom_ext_qwen4.h"
#include "memory/pal.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "speculative/speculative_step.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using loom::runtime::DevBuf;
using loom::runtime::bf16_to_f32_host;
using loom::runtime::f32_to_bf16_rn_host;

namespace {

int g_fail = 0;

[[maybe_unused]] void check_close(const char* name, float got, float ref, float tol = 2e-2f) {
  const float err = std::fabs(got - ref);
  if (!std::isfinite(got) || err > tol) {
    std::fprintf(stderr, "FAIL [%s]: got=%.6f ref=%.6f err=%.6f (tol=%.6f)\n", name, got, ref, err, tol);
    ++g_fail;
  }
}

[[maybe_unused]] uint8_t encode_fp8_e4m3_simple(float v) {
  if (v == 0.0f) return 0u;
  uint8_t s = (v < 0.0f) ? 0x80u : 0u;
  float a = std::fabs(v);
  int exp2 = static_cast<int>(std::floor(std::log2(a)));
  int e = std::clamp(exp2 + 7, 1, 14);
  float base = std::ldexp(1.0f, e - 7);
  int m = std::clamp(static_cast<int>(std::lround((a / base - 1.0f) * 8.0f)), 0, 7);
  return static_cast<uint8_t>(s | (static_cast<uint32_t>(e) << 3) | static_cast<uint32_t>(m));
}

[[maybe_unused]] float decode_fp8_e4m3_ref(uint8_t bits) {
  const uint32_t s = (bits >> 7) & 1u;
  const uint32_t e = (bits >> 3) & 0xFu;
  const uint32_t m = bits & 0x7u;
  float val = (e == 0u) ? (static_cast<float>(m) / 512.0f) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return s ? -val : val;
}

/* Returns 0 on ready, 1 on skip (no GPU), -1 on fatal init error. */
int init_qwen4_test_stream(const char* suite_name, void** out_stream) {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || !loom_dev_get_ext_qwen4()) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] %s: No GPU available (LOOM_REQUIRE_GPU=1)\n", suite_name);
      return -1;
    }
    std::printf("[SKIP] %s: No GPU available (backend=%d); skipping.\n",
                suite_name, loom_device_backend_kind());
    return 1;
  }
  std::printf("[Test][%s] Device: %s | backend=%d | UMA=%d | linear_sf=%d | VRAM=%.2f GiB\n",
              suite_name, info.name, loom_device_backend_kind(),
              loom_device_is_unified_memory(), loom_device_nvfp4_scales_are_linear(),
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
  if (loom_cuda_stream_create(out_stream) != 0 || !*out_stream) {
    std::fprintf(stderr, "FAIL [%s]: stream create\n", suite_name);
    return -1;
  }
  return 0;
}

int finish_qwen4_test_stream(const char* suite_name, void* stream) {
  loom_cuda_stream_destroy(stream);
  if (g_fail > 0) {
    std::fprintf(stderr, "FAILED [%s] with %d mismatches\n", suite_name, g_fail);
    return 1;
  }
  std::printf("[Test] ALL %s checks PASSED!\n", suite_name);
  return 0;
}

}  // namespace

#endif  // LOOM_TESTS_QWEN4_OPS_TEST_COMMON_HPP
