#ifndef LOOM_RUNTIME_ENV_UTIL_HPP
#define LOOM_RUNTIME_ENV_UTIL_HPP

#include "runtime/loom_config.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace loom::runtime {

/* Single centralized OS environment lookup in runtime/. */
inline const char* env_raw(const char* name) {
  if (!name || name[0] == '\0') return nullptr;
  const char* s = std::getenv(name);
  return (s != nullptr && s[0] != '\0') ? s : nullptr;
}

inline bool env_resolve(const char* name, std::string& out) {
  if (const char* s = env_raw(name); s != nullptr) {
    out = s;
    return true;
  }
  return lookup_active_toml_env(name, out);
}

inline bool env_is_set(const char* name) {
  std::string tmp;
  return env_resolve(name, tmp);
}

/* Strict canonical boolean parser (case-insensitive, trimmed):
 *   true  <- "1", "true", "yes", "on"
 *   false <- "0", "false", "no", "off"
 * Returns false on any unrecognized token so callers can fail fast. */
inline bool try_parse_bool(const std::string& s, bool& out) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  if (a == b || (b - a) > 8) return false;
  std::string lower;
  lower.reserve(b - a);
  for (size_t i = a; i < b; ++i) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
  }
  if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
    out = true;
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
    out = false;
    return true;
  }
  return false;
}

inline bool try_parse_int64(const std::string& s, int64_t& out) {
  const char* p = s.c_str();
  while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
  if (*p == '\0') return false;
  errno = 0;
  char* endp = nullptr;
  const long long v = std::strtoll(p, &endp, 10);
  if (endp == p || errno == ERANGE) return false;
  while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
  if (*endp != '\0') return false;
  out = static_cast<int64_t>(v);
  return true;
}

inline bool try_parse_int32(const std::string& s, int32_t& out) {
  int64_t v = 0;
  if (!try_parse_int64(s, v)) return false;
  if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) return false;
  out = static_cast<int32_t>(v);
  return true;
}

inline bool try_parse_double(const std::string& s, double& out) {
  const char* p = s.c_str();
  while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
  if (*p == '\0') return false;
  errno = 0;
  char* endp = nullptr;
  const double v = std::strtod(p, &endp);
  if (endp == p || errno == ERANGE || !std::isfinite(v)) return false;
  while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
  if (*endp != '\0') return false;
  out = v;
  return true;
}

inline bool try_parse_float(const std::string& s, float& out) {
  double dv = 0.0;
  if (!try_parse_double(s, dv)) return false;
  if (std::fabs(dv) > static_cast<double>(std::numeric_limits<float>::max())) return false;
  const float fv = static_cast<float>(dv);
  if (!std::isfinite(fv)) return false;
  out = fv;
  return true;
}

inline bool env_bool(const char* name, bool default_val) {
  std::string s;
  if (!env_resolve(name, s)) return default_val;
  bool parsed = default_val;
  return try_parse_bool(s, parsed) ? parsed : default_val;
}

inline int env_int(const char* name, int default_val) {
  std::string s;
  if (!env_resolve(name, s)) return default_val;
  int32_t v = 0;
  return try_parse_int32(s, v) ? static_cast<int>(v) : default_val;
}

inline std::string env_string(const char* name, const char* default_val = "") {
  std::string s;
  if (env_resolve(name, s)) return s;
  return std::string(default_val);
}

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_ENV_UTIL_HPP */
