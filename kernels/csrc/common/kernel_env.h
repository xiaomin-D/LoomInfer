#ifndef LOOM_KERNELS_COMMON_KERNEL_ENV_H
#define LOOM_KERNELS_COMMON_KERNEL_ENV_H

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>

/*
 * Centralized kernel-side environment lookup helper (standalone within kernels/;
 * zero dependency on runtime/).
 *
 * All kernel ablation/override knobs route through this single `std::getenv` call site
 * so kernels/ remains 100% standalone while keeping process environment access centralized.
 */
namespace loom::kernels {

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

/* Enabled by default; disabled only when explicitly set to "0". */
inline bool kernel_env_enabled_unless_zero(const char* name) {
  const char* v = kernel_env_raw(name);
  return !(v && std::strcmp(v, "0") == 0);
}

/* Disabled by default; enabled only when explicitly set to "1". */
inline bool kernel_env_enabled_if_one(const char* name) {
  const char* v = kernel_env_raw(name);
  return (v && std::strcmp(v, "1") == 0);
}

/* Boolean knob parsed via strict integer != 0 with explicit default when unset, empty, or malformed. */
inline bool kernel_env_nonzero(const char* name, bool default_val) {
  const char* v = kernel_env_raw(name);
  int parsed = 0;
  return kernel_env_try_int(v, parsed) ? (parsed != 0) : default_val;
}

/* Integer knob parsed strictly with explicit default when unset, empty, or malformed. */
inline int kernel_env_int(const char* name, int default_val) {
  const char* v = kernel_env_raw(name);
  int parsed = 0;
  return kernel_env_try_int(v, parsed) ? parsed : default_val;
}

}  // namespace loom::kernels

#endif /* LOOM_KERNELS_COMMON_KERNEL_ENV_H */
