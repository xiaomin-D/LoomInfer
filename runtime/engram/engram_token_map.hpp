#ifndef LOOM_CORE_ENGRAM_ENGRAM_TOKEN_MAP_HPP
#define LOOM_CORE_ENGRAM_ENGRAM_TOKEN_MAP_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace loom::engram {

struct TokenMapResult {
  uint32_t vocab_size = 0;
  uint32_t compressed_vocab_size = 0;
  std::vector<int32_t> lookup;
  std::string source_desc; /* e.g., "model-dir", "cache:<path>", "native-built (cached)" */
  double build_ms = 0.0;
};

/* Pure C++20 Unicode normalizer matching HuggingFace tokenizers Sequence:
 *   NFKC -> NFD -> StripAccents(Mn|Mc|Me) -> Lowercase -> [ \t\r\n]+ -> " "
 *   -> (^ $ -> \ue000) -> Strip(White_Space) -> (\ue000 -> " "). */
std::string normalize_engram_token_utf8(const std::string& utf8_text);

/* Serialize a compressed Engram token map into the exact DSV41TM\0 binary format. */
std::vector<uint8_t> serialize_engram_token_map(uint32_t vocab_size,
                                                uint32_t compressed_vocab_size,
                                                const std::vector<int32_t>& lookup);

/* Read and validate a DSV41TM\0 binary file from disk (read-only). */
bool load_engram_token_map_file(const std::string& path,
                                uint32_t expected_vocab_size,
                                int64_t expected_comp_vocab_size,
                                TokenMapResult& out);

/* Generate compressed Engram token map natively in pure C++20 from <model_dir>/tokenizer.json
 * (zero Python runtime). Matches build_dsv41_engram_map.py byte-for-byte. */
bool build_engram_token_map_from_model_dir(const std::string& model_dir,
                                           uint32_t min_vocab_size,
                                           TokenMapResult& out,
                                           std::string* out_error = nullptr);

/* Turnkey 3-tier lookup (NEVER writes to <model_dir>):
 *   1. Read-only <model_dir>/.loom_engram_token_map.bin if present and valid.
 *   2. Read ~/.cache/loominfer/engram/<model_hash>.bin if present and valid.
 *   3. Build natively from <model_dir>/tokenizer.json in <0.3s and atomically cache
 *      to ~/.cache/loominfer/engram/<model_hash>.bin (continuing in-memory if unwritable). */
bool load_or_build_engram_token_map(const std::string& model_dir,
                                    uint32_t expected_vocab_size,
                                    int64_t expected_comp_vocab_size,
                                    TokenMapResult& out,
                                    std::string* out_error = nullptr);

/* Tokenize a rich built-in multi-domain corpus (C++/Rust/Python code + EN/ZH prose + math/reasoning)
 * using <model_dir>/tokenizer.json natively in C++20 for cold-start MoE hot-expert self-warmup.
 * Returns true if at least 64 valid tokens were produced (clamped to target_tokens in [128, 1024]). */
bool build_multidomain_warmup_tokens(const std::string& model_dir,
                                     uint32_t vocab_size,
                                     uint32_t target_tokens,
                                     std::vector<int32_t>& out_tokens);

}  // namespace loom::engram

#endif /* LOOM_CORE_ENGRAM_ENGRAM_TOKEN_MAP_HPP */
