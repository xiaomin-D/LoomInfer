#include "loom.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LOOM_VERSION_STRING
#define LOOM_VERSION_STRING "0.1.0"
#endif

namespace {

const char* loom_status_name(LoomStatus st) {
  switch (st) {
    case LOOM_OK: return "LOOM_OK";
    case LOOM_ERR_INVALID_ARG: return "LOOM_ERR_INVALID_ARG";
    case LOOM_ERR_OOM_VRAM: return "LOOM_ERR_OOM_VRAM";
    case LOOM_ERR_OOM_HOST: return "LOOM_ERR_OOM_HOST";
    case LOOM_ERR_IO: return "LOOM_ERR_IO";
    case LOOM_ERR_CUDA: return "LOOM_ERR_CUDA";
    case LOOM_ERR_UNSUPPORTED_MODEL: return "LOOM_ERR_UNSUPPORTED_MODEL";
    case LOOM_ERR_CAPACITY: return "LOOM_ERR_CAPACITY";
    case LOOM_ERR_NOT_FOUND: return "LOOM_ERR_NOT_FOUND";
    case LOOM_ERR_SEQ_CORRUPT: return "LOOM_ERR_SEQ_CORRUPT";
    case LOOM_ERR_INTERNAL: return "LOOM_ERR_INTERNAL";
    default: return "LOOM_ERR_UNKNOWN";
  }
}

uint32_t float_ulp_distance(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return UINT32_MAX;
  if (a == b) return 0u; /* Handles +0.0f vs -0.0f */
  int32_t ia = 0;
  int32_t ib = 0;
  std::memcpy(&ia, &a, sizeof(ia));
  std::memcpy(&ib, &b, sizeof(ib));
  if (ia < 0) ia = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ia));
  if (ib < 0) ib = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ib));
  const int64_t diff = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
  return static_cast<uint32_t>(diff < 0 ? -diff : diff);
}

struct LogitParityStats {
  size_t tokens_checked = 0;
  size_t entries_checked = 0;
  double max_abs_diff = 0.0;
  uint32_t max_ulp = 0;
  size_t top_id_mismatches = 0;
};

LogitParityStats compare_token_logprobs(const std::vector<LoomTokenLogprob>& ref_lps,
                                        const std::vector<LoomTokenLogprob>& cand_lps) {
  LogitParityStats s{};
  const size_t n = std::min(ref_lps.size(), cand_lps.size());
  s.tokens_checked = n;
  for (size_t i = 0; i < n; ++i) {
    const auto& r = ref_lps[i];
    const auto& c = cand_lps[i];
    const double d0 = std::fabs(static_cast<double>(r.logprob) - static_cast<double>(c.logprob));
    const uint32_t u0 = float_ulp_distance(r.logprob, c.logprob);
    if (d0 > s.max_abs_diff) s.max_abs_diff = d0;
    if (u0 > s.max_ulp) s.max_ulp = u0;
    ++s.entries_checked;
    const uint32_t m = std::min(r.num_top_logprobs, c.num_top_logprobs);
    for (uint32_t k = 0; k < m; ++k) {
      if (r.top_logprobs[k].token_id != c.top_logprobs[k].token_id) {
        ++s.top_id_mismatches;
      }
      const double dk =
          std::fabs(static_cast<double>(r.top_logprobs[k].logprob) - static_cast<double>(c.top_logprobs[k].logprob));
      const uint32_t uk = float_ulp_distance(r.top_logprobs[k].logprob, c.top_logprobs[k].logprob);
      if (dk > s.max_abs_diff) s.max_abs_diff = dk;
      if (uk > s.max_ulp) s.max_ulp = uk;
      ++s.entries_checked;
    }
  }
  return s;
}

bool parse_i32_checked(const char* s, int32_t& out) {
  if (!s || s[0] == '\0' || std::isspace(static_cast<unsigned char>(s[0]))) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
  out = static_cast<int32_t>(v);
  return true;
}

bool parse_u32_checked(const char* s, uint32_t& out) {
  if (!s || s[0] == '\0' || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0' || v > UINT32_MAX) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool parse_u64_checked(const char* s, uint64_t& out) {
  if (!s || s[0] == '\0' || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0') return false;
  out = static_cast<uint64_t>(v);
  return true;
}

bool parse_f32_checked(const char* s, float& out) {
  if (!s || s[0] == '\0' || std::isspace(static_cast<unsigned char>(s[0]))) return false;
  errno = 0;
  char* end = nullptr;
  const float v = std::strtof(s, &end);
  if (errno == ERANGE || end == s || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

bool parse_csv_i32_checked(const std::string& s, std::vector<int32_t>& out, std::string& err) {
  out.clear();
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    int32_t v = 0;
    if (!parse_i32_checked(tok.c_str(), v)) {
      err = "invalid integer token '" + tok + "' in CSV token list";
      return false;
    }
    out.push_back(v);
  }
  if (out.empty()) {
    err = "empty CSV token list";
    return false;
  }
  return true;
}

bool load_tokens_from_file(const char* path, std::vector<int32_t>& out, std::string& err) {
  out.clear();
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    err = std::string("failed to open prompt file: ") + path;
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (ifs.bad()) {
    err = std::string("I/O error reading prompt file: ") + path;
    return false;
  }
  const char* p = content.c_str();
  const char* end = p + content.size();
  while (p < end) {
    while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',' || *p == '[' || *p == ']')) {
      ++p;
    }
    if (p >= end) break;
    errno = 0;
    char* next = nullptr;
    long val = std::strtol(p, &next, 10);
    if (next == p || errno == ERANGE || val < INT32_MIN || val > INT32_MAX) {
      err = std::string("invalid integer token in prompt file ") + path + " near '" +
            std::string(p, std::min<size_t>(16, static_cast<size_t>(end - p))) + "'";
      return false;
    }
    if (next < end && !std::isspace(static_cast<unsigned char>(*next)) && *next != ',' && *next != ']') {
      err = std::string("unexpected trailing character in prompt file ") + path + " near '" +
            std::string(p, std::min<size_t>(16, static_cast<size_t>(end - p))) + "'";
      return false;
    }
    out.push_back(static_cast<int32_t>(val));
    p = next;
  }
  if (out.empty()) {
    err = std::string("prompt file contains no token IDs: ") + path;
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  LoomEngineConfig cfg{};
  cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
  cfg.dummy_weights = true;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 4;

  bool cpu_cores_explicit = false;
  bool max_layers_explicit = false;
  bool draft_k_explicit = false;
  uint32_t cli_draft_k = 0;
  bool verify_spec_exact = false;
  bool check_logits = false;
  uint32_t batch_decode_size = 0;
  bool verify_batch_parity = false;
  bool verify_batch_recovery = false;
  const char* dflash2_dir_arg = nullptr;
  std::vector<int32_t> prompt_tokens;
  uint32_t gen_steps = 0;
  std::vector<int32_t> prompt2_tokens;
  uint32_t gen2_steps = 0;

  LoomSamplingParams cli_sampling{};
  cli_sampling.temperature = 0.0f;
  cli_sampling.top_p = 1.0f;
  cli_sampling.top_k = 1;
  cli_sampling.seed = 0ULL;
  cli_sampling.min_p = 0.0f;
  cli_sampling.repetition_penalty = 1.0f;
  cli_sampling.frequency_penalty = 0.0f;
  cli_sampling.presence_penalty = 0.0f;
  bool top_k_explicit = false;

  auto print_usage = [](FILE* out) {
    std::fprintf(out,
                 "Usage: loom-verify [OPTIONS]\n"
                 "  --model-dir <PATH>          Native Hugging Face safetensors directory (default: dummy 2L)\n"
                 "  --config <FILE>             Optional Loom TOML configuration file\n"
                 "  --device <N>                GPU device index (default: 0)\n"
                 "  --max-layers <N>            Truncate layers (0 = all layers; default: 0 with --model-dir, 2 dummy)\n"
                 "  --pinned-budget-gib <N>     Pinned RAM cap in GiB (0 = auto)\n"
                 "  --cpu-cores <N>             Physical compute cores for CPU MoE (0 = auto)\n"
                 "  --prompt-tokens <CSV>       Comma-separated prompt token IDs\n"
                 "  --prompt-file <PATH>        File containing CSV/whitespace/JSON-array prompt token IDs (no MAX_ARG_STRLEN cap)\n"
                 "  --gen-steps, --steps <N>    Number of tokens to generate (default: 0)\n"
                 "  --prompt2-tokens <CSV>      Optional second prompt token IDs\n"
                 "  --prompt2-file <PATH>       Optional second prompt token IDs file\n"
                 "  --gen2-steps <N>            Number of tokens for second prompt\n"
                 "  --draft-k <N>               Speculative draft depth (default: 0, or model max with --verify-spec-exact)\n"
                 "  --dflash2-dir <PATH>        Optional Qwen4 official DFlash2 drafter directory\n"
                 "  --no-warmup                 Disable cold-start self-warmup on tiered MoE models\n"
                 "  --temperature <F>           Sampling temperature (default: 0.0 = greedy)\n"
                 "  --top-p <F>                 Nucleus sampling top_p (default: 1.0)\n"
                 "  --top-k <N>                 Top-K truncation (0 = full vocab; default: 1 greedy / 0 sampled)\n"
                 "  --min-p <F>                 Min-P probability floor in [0, 1] (default: 0.0)\n"
                 "  --repetition-penalty <F>    Repetition penalty (>0; default: 1.0 = off)\n"
                 "  --frequency-penalty <F>     Frequency penalty in [-2, 2] (default: 0.0)\n"
                 "  --presence-penalty <F>      Presence penalty in [-2, 2] (default: 0.0)\n"
                 "  --seed <N>                  Deterministic sampling seed (default: 0)\n"
                 "  --verify-spec-exact         Tier 1: verify draft_k=0 vs draft_k>0 exact token-sequence match\n"
                 "  --check-logits              Tier 2: also compare per-token + top-20 logprobs (max_abs_diff & max_ulp)\n"
                 "  --batch-decode <B>          Benchmark B concurrent decode sequences in parallel\n"
                 "  --verify-batch-parity       Tier 1: verify B=1 vs B-seq seq-0 exact token-sequence parity\n"
                 "  --verify-batch-recovery     Tier 1: verify B->1 speculative recovery exact token-sequence parity\n"
                 "                              (Tier 3 post-rollback / fault consistency is verified via CTests)\n"
                 "  -V, --version               Print version and exit\n"
                 "  -h, --help                  Show this help message\n");
  };

  auto require_val = [&](int& idx, const char* flag, const char*& out_val) -> bool {
    if (idx + 1 >= argc) {
      std::fprintf(stderr, "[loom-verify] missing value for %s\n", flag);
      return false;
    }
    out_val = argv[++idx];
    return true;
  };

  for (int i = 1; i < argc; ++i) {
    const char* flag = argv[i];
    const char* val = nullptr;
    if (std::strcmp(flag, "-h") == 0 || std::strcmp(flag, "--help") == 0) {
      print_usage(stdout);
      return 0;
    } else if (std::strcmp(flag, "-V") == 0 || std::strcmp(flag, "--version") == 0) {
      std::printf("loom-verify %s\n", LOOM_VERSION_STRING);
      return 0;
    } else if (std::strcmp(flag, "--model-dir") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (val[0] == '\0') {
        std::fprintf(stderr, "[loom-verify] --model-dir path cannot be empty\n");
        return 2;
      }
      cfg.hf_model_dir = val;
      cfg.dummy_weights = false;
    } else if (std::strcmp(flag, "--config") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (val[0] == '\0') {
        std::fprintf(stderr, "[loom-verify] --config path cannot be empty\n");
        return 2;
      }
      cfg.config_toml_path = val;
    } else if (std::strcmp(flag, "--device") == 0) {
      if (!require_val(i, flag, val)) return 2;
      int32_t dev = -1;
      if (!parse_i32_checked(val, dev) || dev < 0) {
        std::fprintf(stderr, "[loom-verify] invalid --device: '%s' (expected integer >= 0)\n", val);
        return 2;
      }
      cfg.device_id = dev;
      cfg.set_flags |= LOOM_CFG_HAS_DEVICE_ID;
    } else if (std::strcmp(flag, "--max-layers") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, cfg.max_layers_override)) {
        std::fprintf(stderr, "[loom-verify] invalid --max-layers: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
      cfg.set_flags |= LOOM_CFG_HAS_MAX_LAYERS;
      max_layers_explicit = true;
    } else if (std::strcmp(flag, "--pinned-budget-gib") == 0) {
      if (!require_val(i, flag, val)) return 2;
      uint64_t gib = 0;
      constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
      if (!parse_u64_checked(val, gib) || gib > UINT64_MAX / kGiB) {
        std::fprintf(stderr, "[loom-verify] invalid --pinned-budget-gib: '%s' (expected unsigned integer in GiB)\n",
                     val);
        return 2;
      }
      cfg.pinned_budget_bytes = gib * kGiB;
      cfg.set_flags |= LOOM_CFG_HAS_PINNED_BUD;
    } else if (std::strcmp(flag, "--cpu-cores") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, cfg.cpu_compute_cores)) {
        std::fprintf(stderr, "[loom-verify] invalid --cpu-cores: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
      cfg.set_flags |= LOOM_CFG_HAS_CPU_CORES;
      cpu_cores_explicit = true;
    } else if (std::strcmp(flag, "--prompt-tokens") == 0) {
      if (!require_val(i, flag, val)) return 2;
      std::string perr;
      if (!parse_csv_i32_checked(val, prompt_tokens, perr)) {
        std::fprintf(stderr, "[loom-verify] invalid --prompt-tokens: %s\n", perr.c_str());
        return 2;
      }
    } else if (std::strcmp(flag, "--prompt-file") == 0) {
      if (!require_val(i, flag, val)) return 2;
      std::string ferr;
      if (!load_tokens_from_file(val, prompt_tokens, ferr)) {
        std::fprintf(stderr, "[loom-verify] %s\n", ferr.c_str());
        return 2;
      }
    } else if (std::strcmp(flag, "--gen-steps") == 0 || std::strcmp(flag, "--steps") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, gen_steps)) {
        std::fprintf(stderr, "[loom-verify] invalid %s: '%s' (expected unsigned integer)\n", flag, val);
        return 2;
      }
    } else if (std::strcmp(flag, "--prompt2-tokens") == 0) {
      if (!require_val(i, flag, val)) return 2;
      std::string perr;
      if (!parse_csv_i32_checked(val, prompt2_tokens, perr)) {
        std::fprintf(stderr, "[loom-verify] invalid --prompt2-tokens: %s\n", perr.c_str());
        return 2;
      }
    } else if (std::strcmp(flag, "--prompt2-file") == 0) {
      if (!require_val(i, flag, val)) return 2;
      std::string ferr;
      if (!load_tokens_from_file(val, prompt2_tokens, ferr)) {
        std::fprintf(stderr, "[loom-verify] %s\n", ferr.c_str());
        return 2;
      }
    } else if (std::strcmp(flag, "--gen2-steps") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, gen2_steps)) {
        std::fprintf(stderr, "[loom-verify] invalid --gen2-steps: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--draft-k") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, cli_draft_k)) {
        std::fprintf(stderr, "[loom-verify] invalid --draft-k: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
      draft_k_explicit = true;
    } else if (std::strcmp(flag, "--dflash2-dir") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (val[0] == '\0') {
        std::fprintf(stderr, "[loom-verify] --dflash2-dir path cannot be empty\n");
        return 2;
      }
      dflash2_dir_arg = val;
      cfg.draft_model_dir = val;
      cfg.set_flags |= LOOM_CFG_HAS_DRAFT_DIR;
    } else if (std::strcmp(flag, "--no-warmup") == 0) {
      cfg.auto_warmup = false;
      cfg.set_flags |= LOOM_CFG_HAS_AUTO_WARMUP;
    } else if (std::strcmp(flag, "--temperature") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.temperature) || cli_sampling.temperature < 0.0f) {
        std::fprintf(stderr, "[loom-verify] invalid --temperature: '%s' (expected finite float >= 0)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--top-p") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.top_p) || cli_sampling.top_p < 0.0f || cli_sampling.top_p > 1.0f) {
        std::fprintf(stderr, "[loom-verify] invalid --top-p: '%s' (expected float in [0, 1])\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--top-k") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_i32_checked(val, cli_sampling.top_k) || cli_sampling.top_k < 0) {
        std::fprintf(stderr, "[loom-verify] invalid --top-k: '%s' (expected integer >= 0)\n", val);
        return 2;
      }
      top_k_explicit = true;
    } else if (std::strcmp(flag, "--min-p") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.min_p) || cli_sampling.min_p < 0.0f || cli_sampling.min_p > 1.0f) {
        std::fprintf(stderr, "[loom-verify] invalid --min-p: '%s' (expected float in [0, 1])\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--repetition-penalty") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.repetition_penalty) || cli_sampling.repetition_penalty <= 0.0f) {
        std::fprintf(stderr, "[loom-verify] invalid --repetition-penalty: '%s' (expected float > 0)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--frequency-penalty") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.frequency_penalty)) {
        std::fprintf(stderr, "[loom-verify] invalid --frequency-penalty: '%s' (expected finite float)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--presence-penalty") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_f32_checked(val, cli_sampling.presence_penalty)) {
        std::fprintf(stderr, "[loom-verify] invalid --presence-penalty: '%s' (expected finite float)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--seed") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u64_checked(val, cli_sampling.seed)) {
        std::fprintf(stderr, "[loom-verify] invalid --seed: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--verify-spec-exact") == 0) {
      verify_spec_exact = true;
    } else if (std::strcmp(flag, "--check-logits") == 0) {
      check_logits = true;
    } else if (std::strcmp(flag, "--batch-decode") == 0) {
      if (!require_val(i, flag, val)) return 2;
      if (!parse_u32_checked(val, batch_decode_size)) {
        std::fprintf(stderr, "[loom-verify] invalid --batch-decode: '%s' (expected unsigned integer)\n", val);
        return 2;
      }
    } else if (std::strcmp(flag, "--verify-batch-parity") == 0) {
      verify_batch_parity = true;
    } else if (std::strcmp(flag, "--verify-batch-recovery") == 0) {
      verify_batch_recovery = true;
    } else {
      std::fprintf(stderr, "[loom-verify] unknown option: %s\n", flag);
      print_usage(stderr);
      return 2;
    }
  }
  if (cfg.config_toml_path && cfg.config_toml_path[0] != '\0') {
    std::error_code ec;
    const std::filesystem::path p(cfg.config_toml_path);
    if (!std::filesystem::exists(p, ec)) {
      std::fprintf(stderr, "[loom-verify] --config file '%s' does not exist\n", cfg.config_toml_path);
      return 1;
    }
    if (std::filesystem::is_directory(p, ec)) {
      std::fprintf(stderr, "[loom-verify] --config path '%s' is a directory, expected a TOML file\n",
                   cfg.config_toml_path);
      return 1;
    }
  }
  if (dflash2_dir_arg && dflash2_dir_arg[0] != '\0') {
    std::error_code ec;
    const std::filesystem::path dp(dflash2_dir_arg);
    if (!std::filesystem::exists(dp, ec)) {
      std::fprintf(stderr, "[loom-verify] --dflash2-dir '%s' does not exist\n", dflash2_dir_arg);
      return 1;
    }
    if (!std::filesystem::is_directory(dp, ec)) {
      std::fprintf(stderr, "[loom-verify] --dflash2-dir '%s' is not a directory\n", dflash2_dir_arg);
      return 1;
    }
  }
  if (!cfg.dummy_weights && cfg.hf_model_dir) {
    std::error_code ec;
    const std::filesystem::path mdir(cfg.hf_model_dir);
    if (!std::filesystem::exists(mdir, ec)) {
      std::fprintf(stderr, "[loom-verify] --model-dir '%s' does not exist\n", cfg.hf_model_dir);
      return 1;
    }
    if (!std::filesystem::is_directory(mdir, ec)) {
      std::fprintf(stderr, "[loom-verify] --model-dir '%s' is not a directory\n", cfg.hf_model_dir);
      return 1;
    }
    if (!std::filesystem::is_regular_file(mdir / "config.json", ec)) {
      std::fprintf(stderr,
                   "[loom-verify] missing config.json in --model-dir '%s' "
                   "(expected a Hugging Face safetensors checkpoint)\n",
                   cfg.hf_model_dir);
      return 1;
    }
  }
  if (cli_sampling.temperature > 0.0f && !top_k_explicit) {
    cli_sampling.top_k = 0;
  }
  if (verify_spec_exact && cli_sampling.temperature > 0.0f && cli_sampling.seed == 0ULL) {
    cli_sampling.seed = 42ULL;
  }

  if (cfg.dummy_weights) {
    if (!max_layers_explicit) {
      cfg.max_layers_override = 2;
      cfg.set_flags |= LOOM_CFG_HAS_MAX_LAYERS;
    }
    if (!cpu_cores_explicit) {
      cfg.cpu_compute_cores = 4;
      cfg.set_flags |= LOOM_CFG_HAS_CPU_CORES;
    }
  } else {
    if (!max_layers_explicit) {
      cfg.max_layers_override = 0; /* Load full model unless --max-layers was explicitly passed. */
    }
    if (!cpu_cores_explicit) {
      cfg.cpu_compute_cores = 0; /* Auto-detect optimal physical compute cores. */
    }
  }
  if (gen_steps > 0 && prompt_tokens.empty()) {
    prompt_tokens = {100, 101, 102, 103, 104, 105};
  }

  LoomEngineHandle engine = nullptr;
  LoomModelCapabilities caps{};
  LoomStatus st = loom_engine_init(&cfg, &engine, &caps);
  if (st != LOOM_OK) {
    const char* detail = loom_last_error();
    std::fprintf(stderr, "[loom-verify] engine init failed: %s (%d)%s%s\n",
                 loom_status_name(st), static_cast<int>(st),
                 (detail && detail[0] != '\0') ? ": " : "",
                 (detail && detail[0] != '\0') ? detail : "");
    return 1;
  }

  LoomTelemetrySnapshot snap{};
  loom_get_telemetry(engine, &snap);

  std::printf("[loom-verify] OK: layers=%u hidden=%u vocab=%u engram=%d drafter=%d max_draft_k=%u stream_mem_ops=%d "
              "vram=%.2f GiB host_pinned=%.2f MiB\n",
              caps.num_layers, caps.hidden_size, caps.vocab_size,
              caps.has_engram ? 1 : 0, static_cast<int>(caps.drafter_kind), caps.max_draft_k,
              caps.supports_stream_mem_ops ? 1 : 0,
              static_cast<double>(snap.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(snap.host_pinned_bytes) / (1024.0 * 1024.0));

  auto run_prompt = [&](const char* tag,
                        uint64_t seq_id,
                        const std::vector<int32_t>& ptoks,
                        uint32_t target_gen_tokens,
                        uint32_t draft_k_val,
                        std::vector<int32_t>* out_generated,
                        std::vector<LoomTokenLogprob>* out_decode_logprobs = nullptr) -> int {
    uint32_t matched = 0;
    LoomStatus rst = loom_seq_create(engine, seq_id, nullptr, 0, &matched);
    if (rst != LOOM_OK) {
      std::fprintf(stderr, "[loom-verify][%s] seq_create failed: %s (%d): %s\n",
                   tag, loom_status_name(rst), static_cast<int>(rst), loom_last_error());
      return 1;
    }

    LoomSamplingParams sampling = cli_sampling;
    const bool collect_lp = (out_decode_logprobs != nullptr);
    if (collect_lp) {
      out_decode_logprobs->clear();
      sampling.return_logprobs = 1u;
      sampling.top_logprobs = LOOM_MAX_TOP_LOGPROBS;
    }

    const uint32_t out_stride = caps.max_draft_k + 1;
    std::vector<int32_t> accepted_buf(out_stride, 0);
    std::vector<LoomTokenLogprob> logprob_buf(collect_lp ? out_stride : 0u);
    uint32_t accepted_count = 0;

    LoomUnifiedSeqDesc pseq{};
    pseq.seq_id = seq_id;
    pseq.token_offset = 0u;
    pseq.num_tokens = static_cast<uint32_t>(ptoks.size());
    pseq.pos_offset = 0u;
    pseq.draft_k = 0u;
    pseq.is_prefill_chunk = true;
    pseq.emit_next_token = true;
    pseq.sampling = sampling;
    LoomUnifiedBatchDesc pbatch{};
    pbatch.num_seqs = 1;
    pbatch.seqs = &pseq;
    pbatch.total_input_tokens = static_cast<uint32_t>(ptoks.size());
    pbatch.token_ids = ptoks.data();
    LoomStepOutput pout{};
    pout.num_seqs = 1;
    pout.accepted_counts = &accepted_count;
    pout.accepted_tokens = accepted_buf.data();
    pout.token_logprobs = collect_lp ? logprob_buf.data() : nullptr;

    const auto tp0 = std::chrono::steady_clock::now();
    rst = loom_step_unified(engine, &pbatch, &pout);
    const auto tp1 = std::chrono::steady_clock::now();
    if (rst != LOOM_OK || accepted_count == 0u) {
      std::fprintf(stderr, "[loom-verify][%s] prefill failed: %s (%d): %s\n",
                   tag, loom_status_name(rst), static_cast<int>(rst), loom_last_error());
      return 1;
    }
    const int32_t first_tok = accepted_buf[0];
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::vector<int32_t> generated;
    if (target_gen_tokens > 0) {
      generated.push_back(first_tok);
    }

    uint32_t cur_pos = static_cast<uint32_t>(ptoks.size());
    uint32_t draft_k = draft_k_val;

    double decode_total_ms = 0.0;
    std::vector<double> step_ms;
    std::vector<uint32_t> step_acc;
    LoomTelemetrySnapshot snap_start{}, snap_mid{};
    loom_get_telemetry(engine, &snap_start);
    bool have_mid = false;
    const uint32_t mid_tok_threshold = (target_gen_tokens > 1) ? (target_gen_tokens / 2) : 0;
    size_t mid_step_idx = 0;
    uint32_t decode_emitted_total = 0;
    uint32_t decode_accepted_raw = 0;

    int32_t cur_tok = first_tok;
    while (generated.size() < target_gen_tokens) {
      if (!have_mid && target_gen_tokens >= 16 && generated.size() >= mid_tok_threshold) {
        loom_get_telemetry(engine, &snap_mid);
        mid_step_idx = step_ms.size();
        have_mid = true;
      }

      LoomUnifiedSeqDesc dseq{};
      dseq.seq_id = seq_id;
      dseq.token_offset = 0u;
      dseq.num_tokens = 1u;
      dseq.pos_offset = cur_pos;
      dseq.draft_k = draft_k;
      dseq.is_prefill_chunk = false;
      dseq.emit_next_token = true;
      dseq.sampling = sampling;
      LoomUnifiedBatchDesc dbatch{};
      dbatch.num_seqs = 1;
      dbatch.seqs = &dseq;
      dbatch.total_input_tokens = 1u;
      dbatch.token_ids = &cur_tok;

      LoomStepOutput out{};
      out.num_seqs = 1;
      out.accepted_counts = &accepted_count;
      out.accepted_tokens = accepted_buf.data();
      out.token_logprobs = collect_lp ? logprob_buf.data() : nullptr;

      const auto td0 = std::chrono::steady_clock::now();
      rst = loom_step_unified(engine, &dbatch, &out);
      const auto td1 = std::chrono::steady_clock::now();
      if (rst != LOOM_OK) {
        std::fprintf(stderr, "[loom-verify][%s] decode step %zu failed: %s (%d): %s\n",
                     tag, step_ms.size(), loom_status_name(rst), static_cast<int>(rst), loom_last_error());
        return 1;
      }
      if (accepted_count == 0 || accepted_count > out_stride) {
        std::fprintf(stderr, "[loom-verify][%s] invalid accepted_count=%u (stride=%u)\n", tag, accepted_count,
                     out_stride);
        return 1;
      }

      const double dt = std::chrono::duration<double, std::milli>(td1 - td0).count();
      step_ms.push_back(dt);
      step_acc.push_back(accepted_count);
      decode_total_ms += dt;
      decode_accepted_raw += accepted_count;
      cur_pos += accepted_count;

      for (uint32_t j = 0; j < accepted_count && generated.size() < target_gen_tokens; ++j) {
        generated.push_back(accepted_buf[j]);
        if (collect_lp) {
          out_decode_logprobs->push_back(logprob_buf[j]);
        }
        ++decode_emitted_total;
      }
      cur_tok = accepted_buf[accepted_count - 1];
    }

    /* Read telemetry before releasing sequence so host_kv_used_bytes reflects peak active KV. */
    loom_get_telemetry(engine, &snap);
    loom_seq_release(engine, seq_id, false);

    const uint64_t run_hits = snap.gpu_expert_hits - snap_start.gpu_expert_hits;
    const uint64_t run_misses = snap.gpu_expert_misses - snap_start.gpu_expert_misses;
    const double run_hit_pct = (run_hits + run_misses > 0)
                                   ? (100.0 * static_cast<double>(run_hits) / static_cast<double>(run_hits + run_misses))
                                   : 0.0;

    std::printf("[loom-verify][%s] Prefill %zu tokens in %.1f ms (%.2f tok/s) [draft_k=%u]\n",
                tag, ptoks.size(), prefill_ms,
                (prefill_ms > 0.0) ? (1000.0 * static_cast<double>(ptoks.size()) / prefill_ms) : 0.0,
                draft_k_val);
    if (!step_ms.empty()) {
      const double avg_acc = static_cast<double>(decode_accepted_raw) / static_cast<double>(step_ms.size());
      const double ms_per_tok = decode_total_ms / static_cast<double>(decode_accepted_raw);
      const double ms_per_step = decode_total_ms / static_cast<double>(step_ms.size());
      std::printf("[loom-verify][%s] Decode %u emitted (%u raw accepted in %zu steps, G_Spec=%.2f) in %.1f ms "
                  "(avg %.1f ms/step, %.1f ms/tok, %.2f tok/s, decode_hit=%.1f%%)\n",
                  tag, decode_emitted_total, decode_accepted_raw, step_ms.size(), avg_acc,
                  decode_total_ms, ms_per_step, ms_per_tok, 1000.0 / ms_per_tok, run_hit_pct);
      if (have_mid && mid_step_idx < step_ms.size()) {
        double late_ms = 0.0;
        uint32_t late_toks = 0;
        for (size_t i = mid_step_idx; i < step_ms.size(); ++i) {
          late_ms += step_ms[i];
          late_toks += step_acc[i];
        }
        const double warm_ms_per_tok = late_ms / static_cast<double>(std::max<uint32_t>(1u, late_toks));
        const double warm_g_spec =
            static_cast<double>(late_toks) / static_cast<double>(step_ms.size() - mid_step_idx);
        double warm_hit_pct = run_hit_pct;
        const uint64_t dh = snap.gpu_expert_hits - snap_mid.gpu_expert_hits;
        const uint64_t dm = snap.gpu_expert_misses - snap_mid.gpu_expert_misses;
        if (dh + dm > 0) warm_hit_pct = 100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm);
        std::printf("[loom-verify][%s] Warm steady-state (steps %zu..%zu): %.1f ms/tok (%.2f tok/s, "
                    "G_Spec=%.2f, steady_hit=%.1f%%)\n",
                    tag, mid_step_idx, step_ms.size() - 1, warm_ms_per_tok,
                    1000.0 / warm_ms_per_tok, warm_g_spec, warm_hit_pct);
      }
    }
    std::printf("[loom-verify][%s] Telemetry: gpu_expert_cache=%.1f%% (%llu hits / %llu misses, slots=%u/%u) | "
                "engram_prefetch_ready=%.1f%% (avg_wait=%.1f us) | "
                "hisparse_kv=%.1f%% (host_kv=%.2f MiB) | avg_draft_accept_len=%.2f\n",
                tag,
                snap.gpu_expert_hit_rate * 100.0,
                static_cast<unsigned long long>(snap.gpu_expert_hits),
                static_cast<unsigned long long>(snap.gpu_expert_misses),
                snap.gpu_expert_cache_used, snap.gpu_expert_cache_slots,
                snap.engram_prefetch_ready_rate * 100.0,
                snap.engram_prefetch_wait_us,
                snap.hisparse_kv_hit_rate * 100.0,
                static_cast<double>(snap.host_kv_used_bytes) / (1024.0 * 1024.0),
                snap.avg_draft_accept_len);
    std::printf("[loom-verify][%s] Generated token IDs (%zu): [", tag, generated.size());
    for (size_t i = 0; i < generated.size(); ++i) {
      std::printf("%s%d", (i == 0) ? "" : ", ", generated[i]);
    }
    std::printf("]\n");
    std::printf("[loom-verify][%s] Post-run VRAM: %.2f GiB\n",
                tag, static_cast<double>(snap.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0));
    if (out_generated) *out_generated = std::move(generated);
    return 0;
  };

  auto check_spec_exact = [&](const char* label,
                              uint64_t base_seq_id,
                              const std::vector<int32_t>& ptoks,
                              uint32_t steps) -> int {
    const uint32_t spec_k = draft_k_explicit ? std::min<uint32_t>(cli_draft_k, caps.max_draft_k) : caps.max_draft_k;
    if (spec_k == 0u) {
      std::printf("[loom-verify][%s] [Tier 1 — Token-Level SPEC-EXACT] SKIP: model reports max_draft_k=0 (no active drafter)\n",
                  label);
      return 0;
    }
    std::vector<int32_t> ref_toks, spec_toks;
    std::vector<LoomTokenLogprob> ref_lps, spec_lps;
    std::string tag_ref = std::string(label) + "_K0";
    std::string tag_spec = std::string(label) + "_K" + std::to_string(spec_k);
    if (run_prompt(tag_ref.c_str(), base_seq_id, ptoks, steps, 0u, &ref_toks,
                   check_logits ? &ref_lps : nullptr) != 0) {
      return 1;
    }
    if (run_prompt(tag_spec.c_str(), base_seq_id + 1000, ptoks, steps, spec_k, &spec_toks,
                   check_logits ? &spec_lps : nullptr) != 0) {
      return 1;
    }

    if (ref_toks.size() != spec_toks.size()) {
      std::fprintf(stderr, "[loom-verify][%s] [Tier 1 — Token-Level SPEC-EXACT] FAIL: length mismatch (%zu vs %zu)\n",
                   label, ref_toks.size(), spec_toks.size());
      return 2;
    }
    for (size_t i = 0; i < ref_toks.size(); ++i) {
      if (ref_toks[i] != spec_toks[i]) {
        std::fprintf(stderr,
                     "[loom-verify][%s] [Tier 1 — Token-Level SPEC-EXACT] FAIL at token %zu: "
                     "ref(draft_k=0)=%d != spec(draft_k=%u)=%d\n",
                     label, i, ref_toks[i], spec_k, spec_toks[i]);
        return 2;
      }
    }
    std::printf("[loom-verify][%s] [Tier 1 — Token-Level SPEC-EXACT] PASS: %zu/%zu tokens identical "
                "(draft_k=0 vs draft_k=%u%s)\n",
                label, ref_toks.size(), spec_toks.size(), spec_k,
                check_logits ? "" : "; token-level check only — pass --check-logits for Tier 2 float parity");
    if (check_logits) {
      const LogitParityStats lp = compare_token_logprobs(ref_lps, spec_lps);
      std::printf("[loom-verify][%s] [Tier 2 — Logit/Float Parity] %zu decode tokens (%zu logprob entries) | "
                  "max_abs_diff=%.6g | max_ulp=%u | top_id_mismatches=%zu\n",
                  label, lp.tokens_checked, lp.entries_checked, lp.max_abs_diff, lp.max_ulp,
                  lp.top_id_mismatches);
    }
    return 0;
  };

  auto run_batch_decode = [&](const char* tag,
                              uint64_t base_seq_id,
                              uint32_t B,
                              const std::vector<int32_t>& base_prompt,
                              uint32_t decode_steps,
                              bool drain_to_b1_recovery,
                              std::vector<int32_t>* out_seq0_generated) -> int {
    if (B == 0) return 0;
    std::vector<uint64_t> seq_ids(B);
    std::vector<int32_t> cur_toks(B, 0);
    std::vector<std::vector<int32_t>> seq_gens(B);
    LoomSamplingParams sampling = cli_sampling;
    const uint32_t out_stride = caps.max_draft_k + 1u;

    std::vector<uint32_t> cur_pos(B, 0u);
    for (uint32_t b = 0; b < B; ++b) {
      seq_ids[b] = base_seq_id + b;
      uint32_t matched = 0;
      LoomStatus rst = loom_seq_create(engine, seq_ids[b], nullptr, 0, &matched);
      if (rst != LOOM_OK) {
        std::fprintf(stderr, "[loom-verify][%s] seq_create(%u) failed: %d\n", tag, b, static_cast<int>(rst));
        return 1;
      }
      /* Seq 0 keeps base_prompt verbatim (for 0-ULP parity); seqs 1..B-1 vary tokens & length. */
      std::vector<int32_t> p = base_prompt;
      if (b > 0) {
        for (size_t k = 0; k < p.size(); ++k) {
          p[k] = static_cast<int32_t>((static_cast<uint64_t>(std::max(1, p[k])) + b * 17u + k * 3u) %
                                      std::max<uint32_t>(caps.vocab_size, 1000u));
        }
        for (uint32_t extra = 0; extra < (b % 3u); ++extra) {
          p.push_back(static_cast<int32_t>((500u + b * 31u + extra * 7u) % std::max<uint32_t>(caps.vocab_size, 1000u)));
        }
      }
      uint32_t ac_pre = 0;
      std::vector<int32_t> pre_buf(out_stride, 0);
      LoomUnifiedSeqDesc pseq{};
      pseq.seq_id = seq_ids[b];
      pseq.token_offset = 0u;
      pseq.num_tokens = static_cast<uint32_t>(p.size());
      pseq.pos_offset = 0u;
      pseq.draft_k = 0u;
      pseq.is_prefill_chunk = true;
      pseq.emit_next_token = true;
      pseq.sampling = sampling;
      LoomUnifiedBatchDesc pbatch{};
      pbatch.num_seqs = 1;
      pbatch.seqs = &pseq;
      pbatch.total_input_tokens = static_cast<uint32_t>(p.size());
      pbatch.token_ids = p.data();
      LoomStepOutput pout{};
      pout.num_seqs = 1;
      pout.accepted_counts = &ac_pre;
      pout.accepted_tokens = pre_buf.data();
      rst = loom_step_unified(engine, &pbatch, &pout);
      if (rst != LOOM_OK || ac_pre == 0u) {
        std::fprintf(stderr, "[loom-verify][%s] prefill(%u) failed: %d\n", tag, b, static_cast<int>(rst));
        return 1;
      }
      cur_toks[b] = pre_buf[0];
      cur_pos[b] = static_cast<uint32_t>(p.size());
      seq_gens[b].push_back(pre_buf[0]);
    }

      std::vector<uint32_t> acc_counts(B, 0u);
      std::vector<int32_t> acc_toks(static_cast<size_t>(B) * out_stride, 0);
      std::vector<LoomUnifiedSeqDesc> dseqs(B);

      LoomTelemetrySnapshot snap_b0{}, snap_bmid{}, snap_bend{};
      loom_get_telemetry(engine, &snap_b0);
      double total_ms = 0.0;
      double warm_ms = 0.0;
      uint32_t total_toks = 0;
      uint32_t warm_toks = 0;
      const uint32_t mid_step = decode_steps / 2u;

      for (uint32_t step = 0; step < decode_steps; ++step) {
        if (step == mid_step) loom_get_telemetry(engine, &snap_bmid);
        for (uint32_t b = 0; b < B; ++b) {
          dseqs[b] = LoomUnifiedSeqDesc{};
          dseqs[b].seq_id = seq_ids[b];
          dseqs[b].token_offset = b;
          dseqs[b].num_tokens = 1u;
          dseqs[b].pos_offset = cur_pos[b];
          dseqs[b].draft_k = 0u;
          dseqs[b].is_prefill_chunk = false;
          dseqs[b].emit_next_token = true;
          dseqs[b].sampling = sampling;
        }
        LoomUnifiedBatchDesc dbatch{};
        dbatch.num_seqs = B;
        dbatch.seqs = dseqs.data();
        dbatch.total_input_tokens = B;
        dbatch.token_ids = cur_toks.data();

        LoomStepOutput out{};
        out.num_seqs = B;
        out.accepted_counts = acc_counts.data();
        out.accepted_tokens = acc_toks.data();

        const auto t0 = std::chrono::steady_clock::now();
        LoomStatus rst = loom_step_unified(engine, &dbatch, &out);
        const auto t1 = std::chrono::steady_clock::now();
        if (rst != LOOM_OK) {
          std::fprintf(stderr, "[loom-verify][%s] B=%u decode step %u failed: %d\n",
                       tag, B, step, static_cast<int>(rst));
          return 1;
        }
        const double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += dt;
        uint32_t step_emitted = 0;
        for (uint32_t b = 0; b < B; ++b) {
          const uint32_t ac = acc_counts[b];
          if (ac == 0u || ac > out_stride) {
            std::fprintf(stderr,
                         "[loom-verify][%s] B=%u decode step %u slice %u invalid accepted_count=%u (stride=%u)\n",
                         tag, B, step, b, ac, out_stride);
            return 1;
          }
          step_emitted += ac;
          cur_pos[b] += ac;
          for (uint32_t j = 0; j < ac; ++j) {
            const int32_t tok = acc_toks[static_cast<size_t>(b) * out_stride + j];
            seq_gens[b].push_back(tok);
            cur_toks[b] = tok;
          }
        }
        total_toks += step_emitted;
        if (step >= mid_step) {
          warm_ms += dt;
          warm_toks += step_emitted;
        }
      }

      loom_get_telemetry(engine, &snap_bend);
      const uint64_t dh = snap_bend.gpu_expert_hits - snap_b0.gpu_expert_hits;
      const uint64_t dm = snap_bend.gpu_expert_misses - snap_b0.gpu_expert_misses;
      const double hit_pct = (dh + dm > 0) ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm)) : 0.0;
      const uint64_t wh = snap_bend.gpu_expert_hits - snap_bmid.gpu_expert_hits;
      const uint64_t wm = snap_bend.gpu_expert_misses - snap_bmid.gpu_expert_misses;
      const double warm_hit_pct = (wh + wm > 0) ? (100.0 * static_cast<double>(wh) / static_cast<double>(wh + wm)) : hit_pct;
      const double agg_tps = (total_ms > 0.0) ? (1000.0 * static_cast<double>(total_toks) / total_ms) : 0.0;
      const double warm_agg_tps = (warm_ms > 0.0) ? (1000.0 * static_cast<double>(warm_toks) / warm_ms) : 0.0;
      std::printf("[loom-verify][%s] Batched Decode B=%u (%u steps, %u tok): %.1f ms/step | "
                  "agg=%.2f tok/s (per-user=%.2f tok/s, hit=%.1f%%) | "
                  "warm(steps %u..%u): agg=%.2f tok/s (per-user=%.2f tok/s, hit=%.1f%%) | peak VRAM=%.2f GiB\n",
                  tag, B, decode_steps, total_toks,
                  (decode_steps > 0) ? (total_ms / static_cast<double>(decode_steps)) : 0.0,
                  agg_tps, agg_tps / static_cast<double>(B), hit_pct,
                  mid_step, decode_steps > 0 ? decode_steps - 1 : 0,
                  warm_agg_tps, warm_agg_tps / static_cast<double>(B), warm_hit_pct,
                  static_cast<double>(snap_bend.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0));

      /* Optional B -> 1 speculative recovery verification on seq 0. */
      if (drain_to_b1_recovery) {
        for (uint32_t b = 1; b < B; ++b) {
          loom_seq_release(engine, seq_ids[b], false);
        }
        if (caps.max_draft_k == 0u) {
          std::printf("[loom-verify][%s] B=%u->B=1 Spec Recovery: SKIP (model reports max_draft_k=0; no active drafter)\n",
                      tag, B);
          loom_seq_release(engine, seq_ids[0], false);
        } else {
          const uint32_t spec_k = draft_k_explicit ? std::min<uint32_t>(cli_draft_k, caps.max_draft_k) : caps.max_draft_k;
          uint32_t rec_steps = 0;
          uint32_t rec_acc_total = 0;
          double rec_ms = 0.0;
          const size_t target_len = seq_gens[0].size() + decode_steps;
          std::vector<uint32_t> rec_per_step_acc;
          while (seq_gens[0].size() < target_len) {
            uint32_t ac = 0;
            LoomUnifiedSeqDesc rseq{};
            rseq.seq_id = seq_ids[0];
            rseq.token_offset = 0u;
            rseq.num_tokens = 1u;
            rseq.pos_offset = cur_pos[0];
            rseq.draft_k = spec_k;
            rseq.is_prefill_chunk = false;
            rseq.emit_next_token = true;
            rseq.sampling = sampling;
            LoomUnifiedBatchDesc db{};
            db.num_seqs = 1;
            db.seqs = &rseq;
            db.total_input_tokens = 1u;
            db.token_ids = &cur_toks[0];
            LoomStepOutput out{};
            out.num_seqs = 1;
            out.accepted_counts = &ac;
            out.accepted_tokens = acc_toks.data();
            const auto t0 = std::chrono::steady_clock::now();
            LoomStatus rst = loom_step_unified(engine, &db, &out);
            const auto t1 = std::chrono::steady_clock::now();
            if (rst != LOOM_OK || ac == 0u || ac > out_stride) {
              std::fprintf(stderr, "[loom-verify][%s] B->1 recovery step failed: %d (ac=%u, stride=%u)\n",
                           tag, static_cast<int>(rst), ac, out_stride);
              return 1;
            }
            rec_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++rec_steps;
            rec_acc_total += ac;
            cur_pos[0] += ac;
            rec_per_step_acc.push_back(ac);
            for (uint32_t j = 0; j < ac && seq_gens[0].size() < target_len; ++j) {
              seq_gens[0].push_back(acc_toks[j]);
            }
            cur_toks[0] = acc_toks[ac - 1];
          }
          const double rec_g = static_cast<double>(rec_acc_total) / static_cast<double>(std::max(1u, rec_steps));
          const double rec_tps = (rec_ms > 0.0) ? (1000.0 * static_cast<double>(rec_acc_total) / rec_ms) : 0.0;
          std::printf("[loom-verify][%s] B=%u->B=1 Spec Recovery (draft_k=%u): %u acc in %u steps "
                      "(G_Spec=%.2f, %.2f tok/s, per-step acc=[",
                      tag, B, spec_k, rec_acc_total, rec_steps, rec_g, rec_tps);
          for (size_t k = 0; k < rec_per_step_acc.size(); ++k) {
            std::printf("%s%u", k == 0 ? "" : ",", rec_per_step_acc[k]);
          }
          std::printf("])\n");
          loom_seq_release(engine, seq_ids[0], false);
        }
      } else {
      for (uint32_t b = 0; b < B; ++b) {
        loom_seq_release(engine, seq_ids[b], false);
      }
    }

    if (out_seq0_generated) *out_seq0_generated = std::move(seq_gens[0]);
    return 0;
  };

  if (verify_batch_parity || verify_batch_recovery || batch_decode_size > 0) {
    const uint32_t B = (batch_decode_size > 0) ? batch_decode_size : 4u;
    const uint32_t steps = (gen_steps > 0) ? gen_steps : 16u;
    if (prompt_tokens.empty()) {
      prompt_tokens = {100, 101, 102, 103, 104, 105};
    }
    if (verify_batch_parity || verify_batch_recovery) {
      const bool do_recovery = verify_batch_recovery && caps.max_draft_k > 0u;
      if (verify_batch_recovery && caps.max_draft_k == 0u) {
        std::printf("[loom-verify] [Tier 1 — Token-Level BATCH RECOVERY] SKIP: model reports max_draft_k=0 (no active drafter)\n");
        if (!verify_batch_parity) {
          loom_engine_shutdown(engine);
          return 0;
        }
      }
      const uint32_t total_ref_tokens = do_recovery ? (1u + 2u * steps) : (1u + steps);
      std::vector<int32_t> ref_b1, batch_seq0;
      if (run_prompt("REF_B1_K0", 9000, prompt_tokens, total_ref_tokens, 0u, &ref_b1) != 0) {
        loom_engine_shutdown(engine);
        return 1;
      }
      if (run_batch_decode(do_recovery ? "BATCH_RECOVER" : "BATCH_PARITY",
                           9100, B, prompt_tokens, steps, do_recovery, &batch_seq0) != 0) {
        loom_engine_shutdown(engine);
        return 1;
      }
      const size_t cmp_n = std::min(ref_b1.size(), batch_seq0.size());
      if (ref_b1.size() != batch_seq0.size()) {
        std::fprintf(stderr, "[loom-verify] BATCH PARITY FAIL: length mismatch (%zu vs %zu)\n",
                     ref_b1.size(), batch_seq0.size());
        loom_engine_shutdown(engine);
        return 2;
      }
      for (size_t i = 0; i < cmp_n; ++i) {
        if (ref_b1[i] != batch_seq0[i]) {
          std::fprintf(stderr, "[loom-verify] BATCH PARITY FAIL at token %zu: B=1(%d) != B=%u seq0(%d)\n",
                       i, ref_b1[i], B, batch_seq0[i]);
          loom_engine_shutdown(engine);
          return 2;
        }
      }
      std::printf("[loom-verify] [Tier 1 — Token-Level BATCH PARITY] PASS: %zu/%zu tokens identical "
                  "(B=1 vs B=%u%s; token-level check only — see CTests for Tier 2/3 kernel & fault parity)\n",
                  cmp_n, ref_b1.size(), B, do_recovery ? " + B->1 spec recovery" : "");
    } else {
      if (run_batch_decode("BATCH", 9200, B, prompt_tokens, steps, false, nullptr) != 0) {
        loom_engine_shutdown(engine);
        return 1;
      }
    }
  } else if (!prompt_tokens.empty()) {
    const int rc = verify_spec_exact ? check_spec_exact("P1", 1, prompt_tokens, gen_steps)
                                     : run_prompt("P1", 1, prompt_tokens, gen_steps, cli_draft_k, nullptr);
    if (rc != 0) {
      loom_engine_shutdown(engine);
      return rc;
    }
  }
  if (!prompt2_tokens.empty()) {
    const int rc = verify_spec_exact ? check_spec_exact("P2", 2, prompt2_tokens, gen2_steps)
                                     : run_prompt("P2", 2, prompt2_tokens, gen2_steps, cli_draft_k, nullptr);
    if (rc != 0) {
      loom_engine_shutdown(engine);
      return rc;
    }
  }

  loom_engine_shutdown(engine);
  return 0;
}
