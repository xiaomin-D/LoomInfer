#ifndef LOOM_RUNTIME_LOOM_CONFIG_HPP
#define LOOM_RUNTIME_LOOM_CONFIG_HPP

#include "loom.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace loom::runtime {

/* Parsed zero-dependency Loom TOML configuration:
 *   [engine], [shuttle], [qwen4], [dsv41], [hy4], [overrides].
 * Precedence everywhere is strictly: CLI > Environment Variables > TOML > Built-in Auto Defaults.
 * Unknown sections, unknown keys, duplicate keys, and type/range violations fail fast. */
struct LoomTomlConfig {
  std::string source_path;
  std::optional<int32_t> device_id;
  std::optional<uint32_t> cpu_compute_cores;
  std::optional<uint64_t> pinned_budget_bytes;
  std::optional<uint32_t> max_layers;

  /* Mapped canonical LOOM_* fallback values consulted when the corresponding OS env var is unset. */
  std::unordered_map<std::string, std::string> env_defaults;
  /* Validated internal override key/value pairs from the optional [overrides] section. */
  std::unordered_map<std::string, std::string> internal_overrides;

  /* Ordered (section.key, display_value, mapped_env_name) tuples for concise startup logging. */
  struct EntrySummary {
    std::string qualified_key;
    std::string value;
    std::string env_name;
  };
  std::vector<EntrySummary> entries;

  static bool parse_string(const std::string& toml_text, LoomTomlConfig& out, std::string& err);
  static LoomStatus load_file(const std::string& path, LoomTomlConfig& out, std::string& err);

  std::string format_summary() const;
  void log_summary() const;
};

/* Thread-safe lookup of active TOML fallback for `env_name` (used by env_util.hpp). */
bool lookup_active_toml_env(const char* env_name, std::string& out_val);

/* RAII guard binding a parsed LoomTomlConfig to the active config stack (zero global setenv pollution). */
class ScopedTomlConfig {
 public:
  ScopedTomlConfig() = default;
  explicit ScopedTomlConfig(const LoomTomlConfig& cfg);
  ~ScopedTomlConfig();

  ScopedTomlConfig(const ScopedTomlConfig&) = delete;
  ScopedTomlConfig& operator=(const ScopedTomlConfig&) = delete;
  ScopedTomlConfig(ScopedTomlConfig&& other) noexcept;
  ScopedTomlConfig& operator=(ScopedTomlConfig&& other) noexcept;

  void reset();

 private:
  uint64_t token_ = 0;
};

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_LOOM_CONFIG_HPP */
