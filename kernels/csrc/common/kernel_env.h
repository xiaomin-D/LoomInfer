#ifndef LOOM_KERNELS_COMMON_KERNEL_ENV_H
#define LOOM_KERNELS_COMMON_KERNEL_ENV_H

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/*
 * Kernel configuration lookup helper (standalone within kernels/; zero dependency on runtime/).
 * Prefers O(1) enum-indexed engine-pushed LoomKernelConfig (via loom_device_set_kernel_config),
 * falling back to strict environment parsing only in standalone kernel unit tests.
 */
namespace loom::kernels {

enum class KernelKnob : uint32_t {
  kDsv41StrictTc = 0,
  kBf16TcDecode = 1,
  kBf16TcGsk = 2,
  kBf16TcLmhead = 3,
  kIhcSplit = 4,
  kQwen4Fp8MoeTc = 5,
  kQwen4MoeW4A4 = 6,
  kSm120Fp4TcDecode = 7,
  kSm120Fp8PrefillTc = 8,
  kSm120Mxfp8Decode = 9,
  kCount = 10,
};

int kernel_knob_int(KernelKnob knob) noexcept;

inline bool kernel_knob_bool(KernelKnob knob) noexcept {
  return kernel_knob_int(knob) != 0;
}

inline const char* kernel_env_raw(const char* name) {
  if (!name || name[0] == '\0') return nullptr;
  return std::getenv(name);
}

inline bool kernel_env_try_int(const char* v, int& out) {
  if (!v) return false;
  while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
  if (*v == '\0') return false;
  errno = 0;
  char* endp = nullptr;
  const long val = std::strtol(v, &endp, 10);
  if (endp == v || errno == ERANGE || val < INT_MIN || val > INT_MAX) return false;
  while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
  if (*endp != '\0') return false;
  out = static_cast<int>(val);
  return true;
}

inline bool kernel_env_try_bool(const char* v, bool& out) {
  if (!v) return false;
  while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
  const char* end = v + std::strlen(v);
  while (end > v && std::isspace(static_cast<unsigned char>(end[-1]))) --end;
  const size_t n = static_cast<size_t>(end - v);
  if (n == 0 || n >= 16) return false;
  char lower[16];
  for (size_t i = 0; i < n; ++i) {
    lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[i])));
  }
  lower[n] = '\0';
  if (std::strcmp(lower, "1") == 0 || std::strcmp(lower, "true") == 0 ||
      std::strcmp(lower, "yes") == 0 || std::strcmp(lower, "on") == 0) {
    out = true;
    return true;
  }
  if (std::strcmp(lower, "0") == 0 || std::strcmp(lower, "false") == 0 ||
      std::strcmp(lower, "no") == 0 || std::strcmp(lower, "off") == 0) {
    out = false;
    return true;
  }
  return false;
}

}  // namespace loom::kernels

#endif /* LOOM_KERNELS_COMMON_KERNEL_ENV_H */
