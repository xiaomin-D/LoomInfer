#include "runtime/loom_config.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace loom::runtime {

namespace {

constexpr double kMaxSafeGib = 1048576.0; /* 1 PiB cap prevents uint64_t overflow in gib * 1024^3 */

struct ActiveConfigSlot {
  uint64_t token = 0;
  std::unordered_map<std::string, std::string> env_defaults;
};

std::mutex& active_cfg_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<ActiveConfigSlot>& active_cfg_stack() {
  static std::vector<ActiveConfigSlot> stack;
  return stack;
}

uint64_t& next_cfg_token() {
  static uint64_t tok = 1;
  return tok;
}

std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

/* Strip inline `#` comment while respecting single- and double-quoted strings. */
std::string strip_toml_comment(const std::string& line) {
  bool in_double = false;
  bool in_single = false;
  bool escaped = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (in_double) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_double = false;
      }
    } else if (in_single) {
      if (c == '\'') in_single = false;
    } else {
      if (c == '"') in_double = true;
      else if (c == '\'') in_single = true;
      else if (c == '#') return line.substr(0, i);
    }
  }
  return line;
}

enum class TomlKind { kString, kBool, kNumber };

struct TomlVal {
  TomlKind kind = TomlKind::kString;
  std::string str_val;
  bool bool_val = false;
  double num_val = 0.0;
  int64_t int_val = 0;
  bool is_integer = false;
};

bool parse_toml_value(const std::string& raw, TomlVal& out, std::string& err) {
  if (raw.empty()) {
    err = "empty value";
    return false;
  }
  if (raw.front() == '"') {
    if (raw.size() < 2 || raw.back() != '"') {
      err = "unterminated double-quoted string";
      return false;
    }
    std::string res;
    res.reserve(raw.size() - 2);
    for (size_t i = 1; i + 1 < raw.size(); ++i) {
      if (raw[i] == '\\') {
        if (i + 2 >= raw.size()) {
          err = "invalid escape sequence";
          return false;
        }
        const char esc = raw[++i];
        switch (esc) {
          case '"': res.push_back('"'); break;
          case '\\': res.push_back('\\'); break;
          case 'n': res.push_back('\n'); break;
          case 't': res.push_back('\t'); break;
          case 'r': res.push_back('\r'); break;
          default:
            err = std::string("unsupported escape '\\") + esc + "'";
            return false;
        }
      } else if (raw[i] == '"') {
        err = "unexpected quote inside string";
        return false;
      } else {
        res.push_back(raw[i]);
      }
    }
    out.kind = TomlKind::kString;
    out.str_val = std::move(res);
    return true;
  }
  if (raw.front() == '\'') {
    if (raw.size() < 2 || raw.back() != '\'') {
      err = "unterminated single-quoted string";
      return false;
    }
    const std::string inner = raw.substr(1, raw.size() - 2);
    if (inner.find('\'') != std::string::npos) {
      err = "unexpected single quote inside literal string";
      return false;
    }
    out.kind = TomlKind::kString;
    out.str_val = inner;
    return true;
  }
  if (raw == "true" || raw == "false") {
    out.kind = TomlKind::kBool;
    out.bool_val = (raw == "true");
    out.str_val = raw;
    return true;
  }

  /* Strip TOML numeric underscores (e.g. 1_048_576). */
  std::string cleaned;
  cleaned.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '_') {
      if (i == 0 || i + 1 >= raw.size() ||
          !std::isdigit(static_cast<unsigned char>(raw[i - 1])) ||
          !std::isdigit(static_cast<unsigned char>(raw[i + 1]))) {
        err = "invalid underscore in number: " + raw;
        return false;
      }
      continue;
    }
    cleaned.push_back(raw[i]);
  }
  const bool looks_float = (cleaned.find('.') != std::string::npos ||
                            cleaned.find('e') != std::string::npos ||
                            cleaned.find('E') != std::string::npos);
  if (!looks_float) {
    errno = 0;
    char* endp = nullptr;
    const long long iv = std::strtoll(cleaned.c_str(), &endp, 10);
    if (errno == 0 && endp && *endp == '\0' && endp != cleaned.c_str()) {
      out.kind = TomlKind::kNumber;
      out.is_integer = true;
      out.int_val = static_cast<int64_t>(iv);
      out.num_val = static_cast<double>(iv);
      out.str_val = cleaned;
      return true;
    }
    if (errno == ERANGE) {
      err = "integer out of 64-bit range: " + raw;
      return false;
    }
  }
  errno = 0;
  char* endp = nullptr;
  const double dv = std::strtod(cleaned.c_str(), &endp);
  if (errno == 0 && endp && *endp == '\0' && endp != cleaned.c_str() && std::isfinite(dv)) {
    out.kind = TomlKind::kNumber;
    out.is_integer = false;
    out.num_val = dv;
    out.int_val = 0;
    out.str_val = cleaned;
    return true;
  }
  err = "invalid TOML value: " + raw;
  return false;
}

bool valid_key_ident(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-')) return false;
  }
  return true;
}

bool is_known_section(const std::string& s) {
  return s == "engine" || s == "shuttle" || s == "qwen4" || s == "dsv41" || s == "hy4" || s == "overrides";
}

}  // namespace

bool LoomTomlConfig::parse_string(const std::string& toml_text, LoomTomlConfig& out, std::string& err) {
  out = LoomTomlConfig{};
  std::istringstream iss(toml_text);
  std::string line;
  std::string section;
  int lineno = 0;
  std::unordered_set<std::string> seen_qks;

  auto record_env = [&](const std::string& qk, const std::string& env_name, const std::string& val,
                        const char* display = nullptr) -> bool {
    out.env_defaults[env_name] = val;
    out.entries.push_back({qk, display ? display : val, env_name});
    return true;
  };

  while (std::getline(iss, line)) {
    ++lineno;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string body = trim(strip_toml_comment(line));
    if (body.empty()) continue;

    if (body.front() == '[') {
      if (body.back() != ']' || body.size() < 3) {
        err = "line " + std::to_string(lineno) + ": malformed section header '" + body + "'";
        return false;
      }
      section = to_lower_ascii(trim(body.substr(1, body.size() - 2)));
      if (!valid_key_ident(section)) {
        err = "line " + std::to_string(lineno) + ": invalid section name '" + section + "'";
        return false;
      }
      if (!is_known_section(section)) {
        err = "line " + std::to_string(lineno) + ": unknown section '[" + section +
              "]' (expected engine, shuttle, qwen4, dsv41, hy4, or overrides)";
        return false;
      }
      continue;
    }

    if (section.empty()) {
      err = "line " + std::to_string(lineno) + ": key outside section header";
      return false;
    }

    const size_t eq = body.find('=');
    if (eq == std::string::npos) {
      err = "line " + std::to_string(lineno) + ": expected 'key = value'";
      return false;
    }
    const std::string key = to_lower_ascii(trim(body.substr(0, eq)));
    const std::string raw_val = trim(body.substr(eq + 1));
    if (!valid_key_ident(key)) {
      err = "line " + std::to_string(lineno) + ": invalid key '" + key + "'";
      return false;
    }
    TomlVal v{};
    std::string verr;
    if (!parse_toml_value(raw_val, v, verr)) {
      err = "line " + std::to_string(lineno) + ": " + verr;
      return false;
    }

    std::string qk_key = key;
    if (section == "overrides") {
      for (char& ch : qk_key) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
    }
    const std::string qk = section + "." + qk_key;
    if (!seen_qks.insert(qk).second) {
      err = "line " + std::to_string(lineno) + ": duplicate key '" + qk + "'";
      return false;
    }

    auto expect_bool = [&](bool& dst) -> bool {
      if (v.kind != TomlKind::kBool) {
        err = "line " + std::to_string(lineno) + ": '" + qk + "' expects a boolean (true/false)";
        return false;
      }
      dst = v.bool_val;
      return true;
    };
    auto expect_int = [&](int64_t& dst, int64_t lo, int64_t hi) -> bool {
      if (v.kind != TomlKind::kNumber || !v.is_integer || v.int_val < lo || v.int_val > hi) {
        err = "line " + std::to_string(lineno) + ": '" + qk + "' expects an integer in [" +
              std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return false;
      }
      dst = v.int_val;
      return true;
    };
    auto expect_num = [&](double& dst, double lo, bool strict_lo,
                          double hi = std::numeric_limits<double>::infinity()) -> bool {
      if (v.kind != TomlKind::kNumber || !std::isfinite(v.num_val) ||
          (strict_lo ? (v.num_val <= lo) : (v.num_val < lo)) || v.num_val > hi) {
        std::ostringstream oss;
        oss << "line " << lineno << ": '" << qk << "' expects a finite number "
            << (strict_lo ? "> " : ">= ") << lo;
        if (std::isfinite(hi)) {
          oss << " and <= " << hi;
        }
        err = oss.str();
        return false;
      }
      dst = v.num_val;
      return true;
    };
    auto expect_str = [&](std::string& dst) -> bool {
      if (v.kind != TomlKind::kString) {
        err = "line " + std::to_string(lineno) + ": '" + qk + "' expects a string";
        return false;
      }
      dst = v.str_val;
      return true;
    };

    if (section == "engine") {
      if (key == "device_id") {
        int64_t d = 0;
        if (!expect_int(d, 0, 1024)) return false;
        out.device_id = static_cast<int32_t>(d);
        record_env(qk, "LOOM_CUDA_DEVICE", std::to_string(d));
      } else if (key == "cpu_compute_cores") {
        int64_t c = 0;
        if (!expect_int(c, 0, 1024)) return false;
        out.cpu_compute_cores = static_cast<uint32_t>(c);
        out.entries.push_back({qk, std::to_string(c), ""});
      } else if (key == "pinned_budget_gib") {
        double g = 0.0;
        if (!expect_num(g, 0.0, false, kMaxSafeGib)) return false;
        out.pinned_budget_bytes = static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0);
        out.entries.push_back({qk, v.str_val + " GiB", ""});
      } else if (key == "max_layers") {
        int64_t l = 0;
        if (!expect_int(l, 0, 1024)) return false;
        out.max_layers = static_cast<uint32_t>(l);
        out.entries.push_back({qk, std::to_string(l), ""});
      } else if (key == "prefix_cache_gib") {
        double g = 0.0;
        if (!expect_num(g, 0.0, false, kMaxSafeGib)) return false;
        record_env(qk, "LOOM_PREFIX_CACHE_GIB", v.str_val);
      } else if (key == "cuda_graph") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_CUDA_GRAPH", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "enable_trace") {
        bool b = false;
        if (!expect_bool(b)) return false;
        std::fprintf(stderr,
                     "[Loom][Config] DEPRECATED: 'engine.enable_trace' is deprecated and ignored; "
                     "remove it from loom.toml.\n");
      } else {
        err = "line " + std::to_string(lineno) + ": unknown key '" + qk + "'";
        return false;
      }
    } else if (section == "shuttle") {
      if (key == "vram_budget_gib") {
        double g = 0.0;
        if (!expect_num(g, 0.0, true, kMaxSafeGib)) return false;
        record_env(qk, "LOOM_VRAM_BUDGET_GIB", v.str_val);
      } else if (key == "ram_budget_gib") {
        double g = 0.0;
        if (!expect_num(g, 0.0, true, kMaxSafeGib)) return false;
        record_env(qk, "LOOM_RAM_BUDGET_GIB", v.str_val);
      } else if (key == "l3_cache_dir") {
        std::string s;
        if (!expect_str(s)) return false;
        record_env(qk, "LOOM_L3_CACHE_DIR", s);
      } else if (key == "hotset_profile_path") {
        std::string s;
        if (!expect_str(s)) return false;
        record_env(qk, "LOOM_SHUTTLE_HOTSET_PROFILE", s);
      } else if (key == "lazy_exclusive") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_SHUTTLE_LAZY_EXCLUSIVE", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "auto_warmup") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_AUTO_WARMUP", b ? "1" : "0", b ? "true" : "false");
      } else {
        err = "line " + std::to_string(lineno) + ": unknown key '" + qk + "'";
        return false;
      }
    } else if (section == "qwen4") {
      if (key == "dense_quant") {
        std::string s;
        if (!expect_str(s)) return false;
        s = to_lower_ascii(s);
        if (s != "bf16" && s != "fp8") {
          err = "line " + std::to_string(lineno) + ": qwen4.dense_quant must be 'bf16' or 'fp8'";
          return false;
        }
        record_env(qk, "LOOM_QWEN4_DENSE_QUANT", s);
      } else if (key == "dflash2_dir") {
        std::string s;
        if (!expect_str(s)) return false;
        record_env(qk, "LOOM_DFLASH2_DIR", s);
      } else if (key == "dflash2") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_QWEN4_DFLASH2", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "mtp") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_QWEN4_MTP", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "batch_min_b") {
        int64_t b = 0;
        if (!expect_int(b, 2, 32)) return false;
        record_env(qk, "LOOM_QWEN4_BATCH_MIN_B", std::to_string(b));
      } else if (key == "dflash2_max_ctx") {
        int64_t c = 0;
        if (!expect_int(c, 2048, 1048576)) return false;
        record_env(qk, "LOOM_QWEN4_DFLASH2_MAX_CTX", std::to_string(c));
      } else if (key == "dflash2_min_prob") {
        double p = 0.0;
        if (!expect_num(p, 0.0, false, 1.0)) return false;
        record_env(qk, "LOOM_QWEN4_DFLASH2_MIN_PROB", v.str_val);
      } else if (key == "kv_fp8") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_QWEN4_KV_FP8", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "vision") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_QWEN4_VISION", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "enable_step_profiling") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_QWEN4_STEP_PROFILING", b ? "1" : "0", b ? "true" : "false");
      } else {
        err = "line " + std::to_string(lineno) + ": unknown key '" + qk + "'";
        return false;
      }
    } else if (section == "dsv41") {
      if (key == "l1_lookahead") {
        int64_t n = 0;
        if (!expect_int(n, 0, 16)) return false;
        record_env(qk, "LOOM_DSV41_1LA", std::to_string(n));
      } else if (key == "dspark") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_DSV41_DSPARK", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "tier_spec") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_DSV41_TIER_SPEC", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "l3_lookahead_k") {
        int64_t k = 0;
        if (!expect_int(k, 0, 16)) return false;
        record_env(qk, "LOOM_DSV41_L3_LOOKAHEAD_K", std::to_string(k));
      } else if (key == "enable_step_profiling") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_DSV41_STEP_PROFILING", b ? "1" : "0", b ? "true" : "false");
      } else {
        err = "line " + std::to_string(lineno) + ": unknown key '" + qk + "'";
        return false;
      }
    } else if (section == "hy4") {
      if (key == "dfly2") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_HY4_DFLY2", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "lowbit_kv") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_HY4_LOWBIT_KV", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "vision") {
        bool b = true;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_HY4_VISION", b ? "1" : "0", b ? "true" : "false");
      } else if (key == "enable_step_profiling") {
        bool b = false;
        if (!expect_bool(b)) return false;
        record_env(qk, "LOOM_HY4_STEP_PROFILING", b ? "1" : "0", b ? "true" : "false");
      } else {
        err = "line " + std::to_string(lineno) + ": unknown key '" + qk + "'";
        return false;
      }
    } else if (section == "overrides") {
      std::string lower_key = key;
      for (char& ch : lower_key) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      const auto* meta = TuningConfig::find_override_meta(lower_key.c_str());
      if (!meta) {
        err = "line " + std::to_string(lineno) + ": unknown override key 'overrides." + key + "'";
        return false;
      }
      const std::string tname = meta->type_name ? meta->type_name : "";
      if (tname == "bool" && v.kind != TomlKind::kBool) {
        err = "line " + std::to_string(lineno) + ": 'overrides." + key + "' expects a boolean";
        return false;
      }
      if ((tname == "int" || tname == "int64") && (v.kind != TomlKind::kNumber || !v.is_integer)) {
        err = "line " + std::to_string(lineno) + ": 'overrides." + key + "' expects an integer";
        return false;
      }
      if (tname == "float" && v.kind != TomlKind::kNumber) {
        err = "line " + std::to_string(lineno) + ": 'overrides." + key + "' expects a number";
        return false;
      }
      if (tname == "string" && v.kind != TomlKind::kString) {
        err = "line " + std::to_string(lineno) + ": 'overrides." + key + "' expects a string";
        return false;
      }
      const std::string normalized =
          (v.kind == TomlKind::kBool) ? (v.bool_val ? "1" : "0") : v.str_val;
      out.internal_overrides[lower_key] = normalized;
      out.entries.push_back({"overrides." + lower_key, v.str_val, "LOOM_OVERRIDES"});
    }
  }
  return true;
}

LoomStatus LoomTomlConfig::load_file(const std::string& path, LoomTomlConfig& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "unable to open config file: " + path;
    return LOOM_ERR_IO;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  if (!parse_string(ss.str(), out, err)) {
    return LOOM_ERR_INVALID_ARG;
  }
  out.source_path = path;
  return LOOM_OK;
}

std::string LoomTomlConfig::format_summary() const {
  if (entries.empty()) {
    return "[Loom][Config] Loaded " + source_path + " (0 overrides)\n";
  }
  std::ostringstream oss;
  oss << "[Loom][Config] Loaded " << source_path << " (" << entries.size() << " key"
      << (entries.size() == 1 ? "" : "s") << "):";
  for (const auto& e : entries) {
    const char* win_env_name = nullptr;
    const char* win_env_val = nullptr;
    if (!e.env_name.empty() && e.env_name != "LOOM_OVERRIDES") {
      const char* v = env_raw(e.env_name.c_str());
      if (v && v[0] != '\0') {
        win_env_name = e.env_name.c_str();
        win_env_val = v;
      }
    }
    if (win_env_name && win_env_val) {
      oss << " " << e.qualified_key << "=" << e.value << "[overridden by " << win_env_name << "="
          << win_env_val << "]";
    } else {
      oss << " " << e.qualified_key << "=" << e.value;
    }
  }
  oss << "\n";
  return oss.str();
}

void LoomTomlConfig::log_summary() const {
  const std::string summary = format_summary();
  std::fwrite(summary.data(), 1, summary.size(), stderr);
}

bool lookup_active_toml_env(const char* env_name, std::string& out_val) {
  if (!env_name || env_name[0] == '\0') return false;
  std::lock_guard<std::mutex> lk(active_cfg_mutex());
  const auto& stack = active_cfg_stack();
  for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
    auto f = it->env_defaults.find(env_name);
    if (f != it->env_defaults.end() && !f->second.empty()) {
      out_val = f->second;
      return true;
    }
  }
  return false;
}

ScopedTomlConfig::ScopedTomlConfig(const LoomTomlConfig& cfg) {
  std::lock_guard<std::mutex> lk(active_cfg_mutex());
  token_ = next_cfg_token()++;
  ActiveConfigSlot slot{};
  slot.token = token_;
  slot.env_defaults = cfg.env_defaults;
  active_cfg_stack().push_back(std::move(slot));
}

ScopedTomlConfig::~ScopedTomlConfig() {
  reset();
}

ScopedTomlConfig::ScopedTomlConfig(ScopedTomlConfig&& other) noexcept : token_(other.token_) {
  other.token_ = 0;
}

ScopedTomlConfig& ScopedTomlConfig::operator=(ScopedTomlConfig&& other) noexcept {
  if (this != &other) {
    reset();
    token_ = other.token_;
    other.token_ = 0;
  }
  return *this;
}

void ScopedTomlConfig::reset() {
  if (token_ == 0) return;
  std::lock_guard<std::mutex> lk(active_cfg_mutex());
  auto& stack = active_cfg_stack();
  for (auto it = stack.begin(); it != stack.end(); ++it) {
    if (it->token == token_) {
      stack.erase(it);
      break;
    }
  }
  token_ = 0;
}

}  // namespace loom::runtime
