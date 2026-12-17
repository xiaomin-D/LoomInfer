#include "engram/engram_token_map.hpp"

#include "engram/unicode_nfkd_tables.hpp"
#include "memory/cache_paths.hpp"
#include "memory/pal.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace loom::engram {

namespace {

/* ---------------- UTF-8 Codec (RFC-3629 maximal-subpart U+FFFD replacement) ---------------- */

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    append_utf8(out, 0xFFFDu);
  }
}

/* Decode raw bytes as UTF-8, replacing any ill-formed subsequence with U+FFFD.
 * Sets *out_had_replacement = true if any U+FFFD was emitted (from invalid bytes or literal U+FFFD). */
void decode_utf8_lossy(const uint8_t* data, size_t len, std::vector<uint32_t>& cps, bool* out_had_fffd) {
  size_t i = 0;
  while (i < len) {
    const uint8_t b0 = data[i];
    if (b0 < 0x80u) {
      cps.push_back(b0);
      ++i;
      continue;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1 < len && (data[i + 1] & 0xC0u) == 0x80u) {
        cps.push_back(((b0 & 0x1Fu) << 6) | (data[i + 1] & 0x3Fu));
        i += 2;
        continue;
      }
      cps.push_back(0xFFFDu);
      if (out_had_fffd) *out_had_fffd = true;
      ++i;
      continue;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
      const uint8_t lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
      const uint8_t hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
      if (i + 1 < len && data[i + 1] >= lo1 && data[i + 1] <= hi1) {
        if (i + 2 < len && (data[i + 2] & 0xC0u) == 0x80u) {
          const uint32_t cp = ((b0 & 0x0Fu) << 12) | ((data[i + 1] & 0x3Fu) << 6) | (data[i + 2] & 0x3Fu);
          cps.push_back(cp);
          if (cp == 0xFFFDu && out_had_fffd) *out_had_fffd = true;
          i += 3;
          continue;
        }
        cps.push_back(0xFFFDu);
        if (out_had_fffd) *out_had_fffd = true;
        i += 2;
        continue;
      }
      cps.push_back(0xFFFDu);
      if (out_had_fffd) *out_had_fffd = true;
      ++i;
      continue;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
      const uint8_t lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
      const uint8_t hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
      if (i + 1 < len && data[i + 1] >= lo1 && data[i + 1] <= hi1) {
        if (i + 2 < len && (data[i + 2] & 0xC0u) == 0x80u) {
          if (i + 3 < len && (data[i + 3] & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x07u) << 18) | ((data[i + 1] & 0x3Fu) << 12) |
                                ((data[i + 2] & 0x3Fu) << 6) | (data[i + 3] & 0x3Fu);
            cps.push_back(cp);
            i += 4;
            continue;
          }
          cps.push_back(0xFFFDu);
          if (out_had_fffd) *out_had_fffd = true;
          i += 3;
          continue;
        }
        cps.push_back(0xFFFDu);
        if (out_had_fffd) *out_had_fffd = true;
        i += 2;
        continue;
      }
      cps.push_back(0xFFFDu);
      if (out_had_fffd) *out_had_fffd = true;
      ++i;
      continue;
    }
    cps.push_back(0xFFFDu);
    if (out_had_fffd) *out_had_fffd = true;
    ++i;
  }
}

/* ---------------- Full Unicode NFKD / CCC / Mark / Lowercase / White_Space ---------------- */

uint8_t lookup_ccc(uint32_t cp) {
  using namespace unicode_tables;
  size_t lo = 0, hi = sizeof(kCccTable) / sizeof(kCccTable[0]);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (kCccTable[mid].cp < cp) lo = mid + 1;
    else hi = mid;
  }
  if (lo < sizeof(kCccTable) / sizeof(kCccTable[0]) && kCccTable[lo].cp == cp) {
    return kCccTable[lo].ccc;
  }
  return 0u;
}

bool is_unicode_mark(uint32_t cp) {
  using namespace unicode_tables;
  if (cp < 0x0300u) return false;
  size_t lo = 0, hi = sizeof(kMarkRanges) / sizeof(kMarkRanges[0]);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (kMarkRanges[mid].hi < cp) lo = mid + 1;
    else hi = mid;
  }
  return lo < sizeof(kMarkRanges) / sizeof(kMarkRanges[0]) && cp >= kMarkRanges[lo].lo && cp <= kMarkRanges[lo].hi;
}

void append_nfkd_cp(uint32_t cp, std::vector<uint32_t>& out) {
  using namespace unicode_tables;
  if (cp < 0x80u) {
    out.push_back(cp);
    return;
  }
  if (cp >= 0xAC00u && cp <= 0xD7A3u) {
    const uint32_t s_idx = cp - 0xAC00u;
    out.push_back(0x1100u + (s_idx / 588u));
    out.push_back(0x1161u + ((s_idx % 588u) / 28u));
    const uint32_t t = s_idx % 28u;
    if (t != 0u) out.push_back(0x11A7u + t);
    return;
  }
  size_t lo = 0, hi = sizeof(kNfkdIndex) / sizeof(kNfkdIndex[0]);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (kNfkdIndex[mid].cp < cp) lo = mid + 1;
    else hi = mid;
  }
  if (lo < sizeof(kNfkdIndex) / sizeof(kNfkdIndex[0]) && kNfkdIndex[lo].cp == cp) {
    const uint16_t off = kNfkdIndex[lo].off;
    const uint8_t len = kNfkdIndex[lo].len;
    for (uint8_t k = 0; k < len; ++k) {
      out.push_back(kNfkdPayload[off + k]);
    }
    return;
  }
  out.push_back(cp);
}

void canonical_order_ccc(std::vector<uint32_t>& cps) {
  const size_t n = cps.size();
  size_t i = 0;
  while (i < n) {
    if (lookup_ccc(cps[i]) == 0u) {
      ++i;
      continue;
    }
    size_t j = i + 1;
    while (j < n && lookup_ccc(cps[j]) != 0u) ++j;
    /* Stable insertion sort by ascending CCC on [i, j). */
    for (size_t a = i + 1; a < j; ++a) {
      const uint32_t key = cps[a];
      const uint8_t key_ccc = lookup_ccc(key);
      size_t b = a;
      while (b > i && lookup_ccc(cps[b - 1]) > key_ccc) {
        cps[b] = cps[b - 1];
        --b;
      }
      cps[b] = key;
    }
    i = j;
  }
}

void append_lowercase_cp(uint32_t cp, std::vector<uint32_t>& out) {
  using namespace unicode_tables;
  if (cp < 0x80u) {
    out.push_back((cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp);
    return;
  }
  if (cp == kLowerMultiSrc) {
    out.push_back(kLowerMultiDst[0]);
    out.push_back(kLowerMultiDst[1]);
    return;
  }
  size_t lo = 0, hi = sizeof(kLowerTable) / sizeof(kLowerTable[0]);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (kLowerTable[mid].cp < cp) lo = mid + 1;
    else hi = mid;
  }
  if (lo < sizeof(kLowerTable) / sizeof(kLowerTable[0]) && kLowerTable[lo].cp == cp) {
    out.push_back(kLowerTable[lo].lo);
  } else {
    out.push_back(cp);
  }
}

/* Exact Rust char::is_whitespace() (Unicode White_Space property, 25 codepoints). */
bool is_unicode_whitespace(uint32_t cp) {
  if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du)) return true;
  if (cp < 0x85u) return false;
  if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u) return true;
  if (cp >= 0x2000u && cp <= 0x200Au) return true;
  return cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

/* ---------------- GPT-2 ByteLevel Inverse Table ---------------- */

struct ByteLevelTables {
  std::array<int16_t, 512> cp_to_byte{};
  std::array<uint32_t, 256> byte_to_cp{};

  ByteLevelTables() {
    cp_to_byte.fill(-1);
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
    uint32_t extra = 256u;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra++;
      byte_to_cp[static_cast<size_t>(b)] = cp;
      if (cp < cp_to_byte.size()) {
        cp_to_byte[cp] = static_cast<int16_t>(b);
      }
    }
  }
};

const ByteLevelTables& byte_level_tables() {
  static const ByteLevelTables kTbl;
  return kTbl;
}

/* ---------------- Fast Streaming tokenizer.json Reader (Zero DOM Overhead) ---------------- */

struct TokenizerVocabData {
  std::string decoder_type = "ByteLevel";
  std::vector<std::string> id_to_token;
  std::vector<uint8_t> is_added_token;
  uint32_t max_id_plus_1 = 0;
};

class FastJsonScanner {
 public:
  FastJsonScanner(const char* data, size_t len) : p_(data), end_(data + len) {}

  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
  }

  bool eof() const { return p_ >= end_; }
  char peek() const { return p_ < end_ ? *p_ : '\0'; }
  void advance() { if (p_ < end_) ++p_; }

  bool match_char(char c) {
    skip_ws();
    if (p_ < end_ && *p_ == c) { ++p_; return true; }
    return false;
  }

  static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  }

  bool parse_hex4(uint32_t& out) {
    if (end_ - p_ < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const int h = hex_val(p_[i]);
      if (h < 0) return false;
      v = (v << 4) | static_cast<uint32_t>(h);
    }
    p_ += 4;
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (p_ >= end_ || *p_ != '"') return false;
    ++p_;
    out.clear();
    while (p_ < end_) {
      const char c = *p_++;
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (p_ >= end_) return false;
      const char e = *p_++;
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t u1 = 0;
          if (!parse_hex4(u1)) return false;
          if (u1 >= 0xD800u && u1 <= 0xDBFFu && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
            p_ += 2;
            uint32_t u2 = 0;
            if (!parse_hex4(u2)) return false;
            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
              const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
              append_utf8(out, cp);
            } else {
              append_utf8(out, 0xFFFDu);
              append_utf8(out, u2);
            }
          } else {
            append_utf8(out, (u1 >= 0xD800u && u1 <= 0xDFFFu) ? 0xFFFDu : u1);
          }
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool parse_int64(int64_t& out) {
    skip_ws();
    if (p_ >= end_) return false;
    bool neg = false;
    if (*p_ == '-') { neg = true; ++p_; }
    if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
    uint64_t val = 0;
    while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
      val = val * 10u + static_cast<uint64_t>(*p_ - '0');
      ++p_;
    }
    out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
    return true;
  }

  bool skip_string() {
    if (p_ >= end_ || *p_ != '"') return false;
    ++p_;
    while (p_ < end_) {
      const char c = *p_++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p_ >= end_) return false;
        ++p_;
      }
    }
    return false;
  }

  bool skip_value() {
    skip_ws();
    if (p_ >= end_) return false;
    const char c = *p_;
    if (c == '"') return skip_string();
    if (c == '{' || c == '[') {
      int depth = 1;
      ++p_;
      while (p_ < end_ && depth > 0) {
        const char ch = *p_++;
        if (ch == '"') {
          --p_;
          if (!skip_string()) return false;
        } else if (ch == '{' || ch == '[') {
          ++depth;
        } else if (ch == '}' || ch == ']') {
          --depth;
        }
      }
      return depth == 0;
    }
    /* Primitive: number, true, false, null */
    while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
           *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
      ++p_;
    }
    return true;
  }

 private:
  const char* p_;
  const char* end_;
};

std::string find_tokenizer_json_path(const std::string& model_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const std::string direct = model_dir + "/tokenizer.json";
  if (fs::is_regular_file(direct, ec)) return direct;
  const std::string compat = model_dir + "/tokenizer-compat/tokenizer.json";
  if (fs::is_regular_file(compat, ec)) return compat;
  return {};
}

bool parse_tokenizer_json(const std::string& tok_path, TokenizerVocabData& out, std::string* out_err) {
  std::ifstream ifs(tok_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    if (out_err) *out_err = "Failed to open " + tok_path;
    return false;
  }
  const std::streamoff sz = ifs.tellg();
  if (sz <= 0) {
    if (out_err) *out_err = "Empty tokenizer file: " + tok_path;
    return false;
  }
  std::string raw(static_cast<size_t>(sz), '\0');
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(raw.data(), sz)) {
    if (out_err) *out_err = "Failed to read " + tok_path;
    return false;
  }

  FastJsonScanner sc(raw.data(), raw.size());
  if (!sc.match_char('{')) {
    if (out_err) *out_err = "Invalid JSON object in " + tok_path;
    return false;
  }

  std::vector<std::pair<int32_t, std::string>> base_entries;
  std::vector<std::pair<int32_t, std::string>> added_entries;
  base_entries.reserve(131072u);
  int32_t max_id = -1;

  std::string key;
  while (!sc.eof()) {
    sc.skip_ws();
    if (sc.match_char('}')) break;
    if (!sc.parse_string(key) || !sc.match_char(':')) {
      if (out_err) *out_err = "Malformed top-level key in " + tok_path;
      return false;
    }

    if (key == "decoder") {
      sc.skip_ws();
      if (sc.peek() == '{') {
        sc.advance();
        std::string dk;
        while (!sc.eof()) {
          sc.skip_ws();
          if (sc.match_char('}')) break;
          if (!sc.parse_string(dk) || !sc.match_char(':')) return false;
          if (dk == "type") {
            std::string dtype;
            if (!sc.parse_string(dtype)) return false;
            out.decoder_type = dtype;
          } else if (!sc.skip_value()) {
            return false;
          }
          sc.match_char(',');
        }
      } else if (!sc.skip_value()) {
        return false;
      }
    } else if (key == "added_tokens") {
      if (!sc.match_char('[')) {
        if (!sc.skip_value()) return false;
      } else {
        while (!sc.eof()) {
          sc.skip_ws();
          if (sc.match_char(']')) break;
          if (!sc.match_char('{')) return false;
          int64_t tid = -1;
          std::string content;
          bool has_id = false, has_content = false;
          std::string ak;
          while (!sc.eof()) {
            sc.skip_ws();
            if (sc.match_char('}')) break;
            if (!sc.parse_string(ak) || !sc.match_char(':')) return false;
            if (ak == "id") {
              if (!sc.parse_int64(tid)) return false;
              has_id = true;
            } else if (ak == "content") {
              if (!sc.parse_string(content)) return false;
              has_content = true;
            } else if (!sc.skip_value()) {
              return false;
            }
            sc.match_char(',');
          }
          if (has_id && has_content && tid >= 0 && tid <= 10000000) {
            const int32_t id32 = static_cast<int32_t>(tid);
            added_entries.emplace_back(id32, std::move(content));
            if (id32 > max_id) max_id = id32;
          }
          sc.match_char(',');
        }
      }
    } else if (key == "model") {
      if (!sc.match_char('{')) return false;
      std::string mk;
      while (!sc.eof()) {
        sc.skip_ws();
        if (sc.match_char('}')) break;
        if (!sc.parse_string(mk) || !sc.match_char(':')) return false;
        if (mk == "vocab") {
          if (!sc.match_char('{')) return false;
          std::string tok_str;
          while (!sc.eof()) {
            sc.skip_ws();
            if (sc.match_char('}')) break;
            int64_t tid = -1;
            if (!sc.parse_string(tok_str) || !sc.match_char(':') || !sc.parse_int64(tid)) {
              if (out_err) *out_err = "Malformed model.vocab entry in " + tok_path;
              return false;
            }
            if (tid >= 0 && tid <= 10000000) {
              const int32_t id32 = static_cast<int32_t>(tid);
              base_entries.emplace_back(id32, std::move(tok_str));
              if (id32 > max_id) max_id = id32;
            }
            sc.match_char(',');
          }
        } else if (!sc.skip_value()) {
          return false;
        }
        sc.match_char(',');
      }
    } else if (!sc.skip_value()) {
      return false;
    }
    sc.match_char(',');
  }

  if (max_id < 0) {
    if (out_err) *out_err = "No vocabulary entries found in " + tok_path;
    return false;
  }

  out.max_id_plus_1 = static_cast<uint32_t>(max_id + 1);
  out.id_to_token.assign(out.max_id_plus_1, std::string());
  out.is_added_token.assign(out.max_id_plus_1, 0u);
  for (auto& kv : base_entries) {
    out.id_to_token[static_cast<size_t>(kv.first)] = std::move(kv.second);
  }
  for (auto& kv : added_entries) {
    out.id_to_token[static_cast<size_t>(kv.first)] = std::move(kv.second);
    out.is_added_token[static_cast<size_t>(kv.first)] = 1u;
  }
  return true;
}

uint32_t read_config_vocab_size(const std::string& model_dir) {
  std::ifstream ifs(model_dir + "/config.json", std::ios::binary);
  if (!ifs.is_open()) return 0u;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string raw = ss.str();
  runtime::JsonVal root;
  runtime::MiniJsonParser parser(raw);
  if (!parser.parse(root) || !root.is_obj()) return 0u;
  const runtime::JsonVal* tc = root.get("text_config");
  const runtime::JsonVal* src = (tc && tc->is_obj()) ? tc : &root;
  const runtime::JsonVal* vs = src->get("vocab_size");
  if (vs && vs->is_num() && vs->num() > 0.0) {
    return static_cast<uint32_t>(vs->num());
  }
  return 0u;
}

/* Decode one token ID exactly like HuggingFace Tokenizer.decode([tid], skip_special_tokens=False). */
std::string decode_single_token(const TokenizerVocabData& data, uint32_t tid, bool* out_had_fffd) {
  if (out_had_fffd) *out_had_fffd = false;
  if (tid >= data.id_to_token.size()) return {};
  const std::string& tok = data.id_to_token[tid];
  if (tok.empty()) return {};

  /* Added tokens bypass the ByteLevel decoder verbatim. */
  if (data.is_added_token[tid] != 0u || data.decoder_type != "ByteLevel") {
    std::vector<uint32_t> cps;
    cps.reserve(tok.size());
    decode_utf8_lossy(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), cps, out_had_fffd);
    if (data.decoder_type == "Metaspace" && data.is_added_token[tid] == 0u) {
      std::string s;
      s.reserve(tok.size());
      for (uint32_t cp : cps) {
        append_utf8(s, (cp == 0x2581u) ? static_cast<uint32_t>(' ') : cp);
      }
      return s;
    }
    return tok;
  }

  /* ByteLevel decoder: map GPT-2 unicode characters back to raw bytes, then UTF-8 decode with replacement. */
  const auto& bl = byte_level_tables();
  std::vector<uint32_t> tok_cps;
  tok_cps.reserve(tok.size());
  decode_utf8_lossy(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), tok_cps, nullptr);

  std::vector<uint8_t> byte_buf;
  byte_buf.reserve(tok_cps.size());
  std::vector<uint32_t> out_cps;
  out_cps.reserve(tok_cps.size());

  auto flush_bytes = [&]() {
    if (!byte_buf.empty()) {
      decode_utf8_lossy(byte_buf.data(), byte_buf.size(), out_cps, out_had_fffd);
      byte_buf.clear();
    }
  };

  for (uint32_t cp : tok_cps) {
    if (cp < bl.cp_to_byte.size() && bl.cp_to_byte[cp] >= 0) {
      byte_buf.push_back(static_cast<uint8_t>(bl.cp_to_byte[cp]));
    } else {
      flush_bytes();
      if (cp == 0xFFFDu && out_had_fffd) *out_had_fffd = true;
      out_cps.push_back(cp);
    }
  }
  flush_bytes();

  std::string decoded;
  decoded.reserve(out_cps.size() * 2u);
  for (uint32_t cp : out_cps) append_utf8(decoded, cp);
  return decoded;
}

}  // namespace

std::string normalize_engram_token_utf8(const std::string& utf8_text) {
  std::vector<uint32_t> in_cps;
  in_cps.reserve(utf8_text.size());
  decode_utf8_lossy(reinterpret_cast<const uint8_t*>(utf8_text.data()), utf8_text.size(), in_cps, nullptr);

  /* 1 & 2. NFKC -> NFD is mathematically identical to NFKD across all 1,114,112 Unicode scalar values. */
  std::vector<uint32_t> nfkd;
  nfkd.reserve(in_cps.size() * 2u);
  for (uint32_t cp : in_cps) append_nfkd_cp(cp, nfkd);
  canonical_order_ccc(nfkd);

  /* 3 & 4. StripAccents (Unicode Mark: Mn | Mc | Me) + Lowercase. */
  std::vector<uint32_t> lowered;
  lowered.reserve(nfkd.size());
  for (uint32_t cp : nfkd) {
    if (is_unicode_mark(cp)) continue;
    append_lowercase_cp(cp, lowered);
  }

  /* 5. Regex [ \t\r\n]+ -> " " */
  std::vector<uint32_t> collapsed;
  collapsed.reserve(lowered.size());
  bool in_ascii_ws = false;
  for (uint32_t cp : lowered) {
    if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') {
      if (!in_ascii_ws) {
        collapsed.push_back(' ');
        in_ascii_ws = true;
      }
    } else {
      collapsed.push_back(cp);
      in_ascii_ws = false;
    }
  }

  /* 6. Regex ^ $ -> \ue000 (sentinel preserves single space token across Strip). */
  if (collapsed.size() == 1u && collapsed[0] == ' ') {
    collapsed[0] = 0xE000u;
  }

  /* 7. Strip leading & trailing Unicode White_Space. */
  size_t beg = 0, end = collapsed.size();
  while (beg < end && is_unicode_whitespace(collapsed[beg])) ++beg;
  while (end > beg && is_unicode_whitespace(collapsed[end - 1])) --end;

  /* 8. Replace sentinel \ue000 -> " " and encode UTF-8. */
  std::string out;
  out.reserve((end - beg) * 2u);
  for (size_t i = beg; i < end; ++i) {
    append_utf8(out, (collapsed[i] == 0xE000u) ? static_cast<uint32_t>(' ') : collapsed[i]);
  }
  return out;
}

namespace {

uint32_t engram_crc32_bytes(const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    crc ^= p[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
  }
  return ~crc;
}

}  // namespace

std::vector<uint8_t> serialize_engram_token_map(uint32_t vocab_size,
                                                uint32_t compressed_vocab_size,
                                                const std::vector<int32_t>& lookup) {
  const size_t body_bytes = 16u + static_cast<size_t>(vocab_size) * sizeof(int32_t);
  std::vector<uint8_t> buf(body_bytes + sizeof(uint32_t), 0u);
  std::memcpy(buf.data(), "DSV41TM2", 8u);
  std::memcpy(buf.data() + 8u, &vocab_size, 4u);
  std::memcpy(buf.data() + 12u, &compressed_vocab_size, 4u);
  if (vocab_size > 0u && lookup.size() >= vocab_size) {
    std::memcpy(buf.data() + 16u, lookup.data(), static_cast<size_t>(vocab_size) * sizeof(int32_t));
  }
  const uint32_t crc = engram_crc32_bytes(buf.data(), body_bytes);
  std::memcpy(buf.data() + body_bytes, &crc, sizeof(crc));
  return buf;
}

bool load_engram_token_map_file(const std::string& path,
                                uint32_t expected_vocab_size,
                                int64_t expected_comp_vocab_size,
                                TokenMapResult& out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamoff fsz = ifs.tellg();
  if (fsz < 16) return false;
  ifs.seekg(0, std::ios::beg);
  char magic[8] = {};
  uint32_t file_vocab = 0, file_comp = 0;
  ifs.read(magic, 8);
  ifs.read(reinterpret_cast<char*>(&file_vocab), 4);
  ifs.read(reinterpret_cast<char*>(&file_comp), 4);
  if (!ifs.good()) return false;
  const bool is_v2 = (std::memcmp(magic, "DSV41TM2", 8) == 0);
  const bool is_v1 = (!is_v2 && std::memcmp(magic, "DSV41TM\0", 8) == 0);
  if (!is_v2 && !is_v1) return false;
  if (file_vocab == 0u || file_vocab > 10000000u || file_comp == 0u || file_comp > file_vocab) return false;
  if (expected_vocab_size > 0u && file_vocab != expected_vocab_size) return false;
  if (expected_comp_vocab_size > 0 && static_cast<int64_t>(file_comp) != expected_comp_vocab_size) return false;
  const uint64_t body_bytes = 16ULL + static_cast<uint64_t>(file_vocab) * sizeof(int32_t);
  const uint64_t expected_bytes = body_bytes + (is_v2 ? sizeof(uint32_t) : 0ULL);
  if (static_cast<uint64_t>(fsz) != expected_bytes) return false;

  std::vector<int32_t> table(file_vocab);
  ifs.read(reinterpret_cast<char*>(table.data()), static_cast<std::streamsize>(file_vocab * sizeof(int32_t)));
  if (!ifs.good()) return false;
  if (is_v2) {
    uint32_t stored_crc = 0u;
    ifs.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc));
    if (!ifs.good()) return false;
    uint8_t hdr[16];
    std::memcpy(hdr, magic, 8u);
    std::memcpy(hdr + 8u, &file_vocab, 4u);
    std::memcpy(hdr + 12u, &file_comp, 4u);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < sizeof(hdr); ++i) {
      crc ^= hdr[i];
      for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    const auto* tp = reinterpret_cast<const uint8_t*>(table.data());
    const size_t tbytes = static_cast<size_t>(file_vocab) * sizeof(int32_t);
    for (size_t i = 0; i < tbytes; ++i) {
      crc ^= tp[i];
      for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    if (~crc != stored_crc) return false;
  }
  for (int32_t v : table) {
    if (v < 0 || static_cast<uint32_t>(v) >= file_comp) return false;
  }

  out.vocab_size = file_vocab;
  out.compressed_vocab_size = file_comp;
  out.lookup = std::move(table);
  out.build_ms = 0.0;
  return true;
}

bool build_engram_token_map_from_model_dir(const std::string& model_dir,
                                           uint32_t min_vocab_size,
                                           TokenMapResult& out,
                                           std::string* out_error) {
  const uint64_t t0 = pal::monotonic_ns();
  const std::string tok_path = find_tokenizer_json_path(model_dir);
  if (tok_path.empty()) {
    if (out_error) *out_error = "Missing tokenizer.json in " + model_dir;
    return false;
  }

  TokenizerVocabData vdata;
  if (!parse_tokenizer_json(tok_path, vdata, out_error)) {
    return false;
  }

  uint32_t vocab_size = std::max(vdata.max_id_plus_1, min_vocab_size);
  const uint32_t cfg_vocab = read_config_vocab_size(model_dir);
  if (cfg_vocab > vocab_size) vocab_size = cfg_vocab;

  std::unordered_map<std::string, int32_t> key_to_new;
  key_to_new.reserve(static_cast<size_t>(vocab_size));
  std::vector<int32_t> lookup(vocab_size, 0);

  for (uint32_t tid = 0; tid < vocab_size; ++tid) {
    bool had_fffd = false;
    const std::string text = decode_single_token(vdata, tid, &had_fffd);
    std::string key;
    if (had_fffd) {
      key = (tid < vdata.id_to_token.size()) ? vdata.id_to_token[tid] : std::string();
    } else {
      std::string norm = normalize_engram_token_utf8(text);
      key = norm.empty() ? text : std::move(norm);
    }
    auto [it, inserted] = key_to_new.emplace(std::move(key), static_cast<int32_t>(key_to_new.size()));
    lookup[tid] = it->second;
  }

  out.vocab_size = vocab_size;
  out.compressed_vocab_size = static_cast<uint32_t>(key_to_new.size());
  out.lookup = std::move(lookup);
  out.build_ms = static_cast<double>(pal::monotonic_ns() - t0) / 1e6;
  out.source_desc = "native-built";
  return true;
}

bool load_or_build_engram_token_map(const std::string& model_dir,
                                    uint32_t expected_vocab_size,
                                    int64_t expected_comp_vocab_size,
                                    TokenMapResult& out,
                                    std::string* out_error) {
  /* 1. Read-only pre-existing <model_dir>/.loom_engram_token_map.bin (never write to <model_dir>!). */
  const std::string model_map = model_dir + "/.loom_engram_token_map.bin";
  if (load_engram_token_map_file(model_map, expected_vocab_size, expected_comp_vocab_size, out)) {
    out.source_desc = "model-dir:" + model_map;
    return true;
  }

  /* 2. Check user cache ~/.cache/loominfer/engram/<model_hash>.bin. */
  const std::string cache_path = memory::engram_cache_path(model_dir);
  if (!cache_path.empty() &&
      load_engram_token_map_file(cache_path, expected_vocab_size, expected_comp_vocab_size, out)) {
    out.source_desc = "cache:" + cache_path;
    return true;
  }

  /* 3. Build natively in pure C++20 from <model_dir>/tokenizer.json (<0.3s) and atomically cache. */
  if (!build_engram_token_map_from_model_dir(model_dir, expected_vocab_size, out, out_error)) {
    return false;
  }
  if (expected_vocab_size > 0u && out.vocab_size != expected_vocab_size) {
    if (out_error) {
      *out_error = "Generated vocab_size mismatch (" + std::to_string(out.vocab_size) +
                   " != " + std::to_string(expected_vocab_size) + ")";
    }
    return false;
  }
  if (expected_comp_vocab_size > 0 &&
      static_cast<int64_t>(out.compressed_vocab_size) != expected_comp_vocab_size) {
    if (out_error) {
      *out_error = "Generated compressed_vocab_size mismatch (" +
                   std::to_string(out.compressed_vocab_size) +
                   " != " + std::to_string(expected_comp_vocab_size) + ")";
    }
    return false;
  }

  if (!cache_path.empty()) {
    const auto bytes = serialize_engram_token_map(out.vocab_size, out.compressed_vocab_size, out.lookup);
    if (memory::atomic_write_cache_file(cache_path, bytes.data(), bytes.size())) {
      out.source_desc = "native-built->cache:" + cache_path;
    } else {
      out.source_desc = "native-built (in-memory; cache unwritable)";
    }
  } else {
    out.source_desc = "native-built (in-memory)";
  }
  return true;
}

bool build_multidomain_warmup_tokens(const std::string& model_dir,
                                     uint32_t vocab_size,
                                     uint32_t target_tokens,
                                     std::vector<int32_t>& out_tokens) {
  out_tokens.clear();
  const std::string tok_path = find_tokenizer_json_path(model_dir);
  if (tok_path.empty()) return false;

  TokenizerVocabData vdata;
  if (!parse_tokenizer_json(tok_path, vdata, nullptr)) return false;

  /* Four explicit domain corpora so every warmup length in [128..1024] gets balanced ~25% coverage
   * across Systems Code, English Prose, Chinese Prose, and Math/Reasoning (never truncating off ZH/Math!). */
  static constexpr const char* kDomains[4] = {
      /* Domain 0: Systems C++20, Python, Rust, and SQL code */
      "/* Domain 1: Systems C++20, Rust, and Python implementation */\n"
      "#include <atomic>\n#include <cstddef>\n#include <cstdint>\n#include <vector>\n"
      "template <typename T, size_t Capacity>\n"
      "class LockFreeRingBuffer {\n"
      "  static_assert((Capacity & (Capacity - 1)) == 0, \"power of two\");\n"
      "  alignas(64) std::atomic<size_t> head_{0};\n"
      "  alignas(64) std::atomic<size_t> tail_{0};\n"
      "  T slots_[Capacity];\n"
      " public:\n"
      "  bool try_push(const T& item) {\n"
      "    const size_t t = tail_.load(std::memory_order_relaxed);\n"
      "    const size_t next = (t + 1) & (Capacity - 1);\n"
      "    if (next == head_.load(std::memory_order_acquire)) return false;\n"
      "    slots_[t] = item;\n"
      "    tail_.store(next, std::memory_order_release);\n"
      "    return true;\n"
      "  }\n"
      "};\n"
      "def dijkstra(graph, source):\n"
      "    import heapq\n"
      "    dist = {source: 0}\n"
      "    pq = [(0, source)]\n"
      "    while pq:\n"
      "        d, u = heapq.heappop(pq)\n"
      "        if d > dist.get(u, float('inf')):\n"
      "            continue\n"
      "        for v, w in graph[u]:\n"
      "            nd = d + w\n"
      "            if nd < dist.get(v, float('inf')):\n"
      "                dist[v] = nd\n"
      "                heapq.heappush(pq, (nd, v))\n"
      "    return dist\n"
      "pub struct TokenBucket { capacity: f64, tokens: f64, refill_per_sec: f64 }\n"
      "impl TokenBucket {\n"
      "  pub fn try_acquire(&mut self, cost: f64, dt_sec: f64) -> bool {\n"
      "    self.tokens = (self.tokens + dt_sec * self.refill_per_sec).min(self.capacity);\n"
      "    if self.tokens >= cost { self.tokens -= cost; true } else { false }\n"
      "  }\n"
      "}\n"
      "SELECT region, COUNT(*) AS orders, AVG(latency_ms) AS p50_ms\n"
      "FROM telemetry_events WHERE status = 200 AND ts >= NOW() - INTERVAL '1 hour'\n"
      "GROUP BY region HAVING COUNT(*) > 100 ORDER BY p50_ms ASC LIMIT 10;\n\n",

      /* Domain 1: Technical English Prose & Systems Architecture */
      "Technical English Prose & Systems Architecture.\n"
      "Modern Mixture-of-Experts language models activate only a sparse subset of parameters per token, "
      "shifting inference from compute-bound matrix multiplication to memory-bandwidth-bound weight streaming. "
      "Across PCIe Gen5, host DDR5, and NVMe SSDs, hierarchical caching exploits the strong Zipfian skew of "
      "expert routing distributions: a small core of syntax, punctuation, and high-frequency reasoning experts "
      "accounts for the majority of layer activations across diverse prompts, while specialized domain experts "
      "are fetched asynchronously via double-buffered direct I/O without polluting the operating system page cache. "
      "Deterministic floating-point reduction order guarantees bit-exact equivalence between standard autoregressive "
      "decoding and speculative multi-token verification across CUDA, Metal, and AVX-512 backends.\n"
      "Consensus protocols such as Raft and Paxos replicate state machines across unreliable networks by "
      "requiring quorum agreement on append-only logs before committing mutations. In parallel, modern compilers "
      "perform static single assignment transformations, loop invariant code motion, and register allocation "
      "to eliminate redundant memory traffic and maximize instruction-level parallelism on wide vector pipelines.\n"
      "Virtual memory subsystems pair multi-level radix page tables with translation lookaside buffers so "
      "processes observe contiguous address spaces while physical frames are mapped lazily on demand.\n\n",

      /* Domain 2: Chinese Technical Prose & General Q&A */
      "中文技术说明与通用问答。\n"
      "在大规模稀疏混合专家（MoE）语言模型的本地推理场景中，单张消费级显卡的显存容量通常远小于模型总参数体积。"
      "为了在有限的显存与内存预算下获得流畅的交互体验，推理引擎需要将高频激活的热专家常驻显存（L1），"
      "次高频专家固定在锁页内存（L2），而长尾冷专家保留在高速固态硬盘（L3）中按需通过零页缓存直读加载。"
      "由于自然语言与代码生成过程中的路由分布呈现显著的长尾幂律特征，系统在冷启动时执行一次短促的多领域批量预填充，"
      "即可在每个专家层采样数千次路由激活，快速识别跨中英文、代码和数学推理共享的核心热专家并立即晋升至高速层级，"
      "随后在真实用户请求流中继续平滑地进行在线指数滑动平均适配。\n"
      "问：为什么操作系统在虚拟内存中同时使用多级页表和快表（TLB）？\n"
      "答：单级线性页表在 64 位地址空间下会占用海量连续物理内存，而多级页表按需分配叶子节点大幅节省空间；"
      "与此同时，CPU 内置的高速相联缓存 TLB 保存最常访问的虚拟页到物理页帧映射，使绝大多数访存只需单周期完成地址翻译。\n"
      "问：分布式存储系统如何兼顾吞吐与一致性？答：通常通过分片复制、日志顺序写入与多数派共识协议实现高可用与强一致。\n\n",

      /* Domain 3: Mathematics, Probability, Linear Algebra & Step-by-Step Reasoning */
      "Mathematics, Probability, and Step-by-Step Reasoning.\n"
      "Problem: Let f(x) = x^3 - 6x^2 + 11x - 6. Find all real roots, compute the definite integral from 0 to 3, "
      "and prove that the sum of the first n odd integers equals n^2 by mathematical induction.\n"
      "Solution: First, test x = 1: f(1) = 1 - 6 + 11 - 6 = 0, so (x - 1) is a factor. "
      "Factoring gives f(x) = (x - 1)(x^2 - 5x + 6) = (x - 1)(x - 2)(x - 3), yielding real roots x = 1, 2, 3. "
      "Next, the antiderivative is F(x) = x^4/4 - 2x^3 + (11/2)x^2 - 6x, so F(3) - F(0) = 81/4 - 54 + 99/2 - 18 = -9/4. "
      "For induction, the base case n = 1 holds since 1 = 1^2. Assuming sum_{k=1..n} (2k - 1) = n^2, adding the "
      "(n + 1)-th odd term gives n^2 + (2n + 1) = (n + 1)^2, completing the proof Q.E.D. "
      "Furthermore, if a fair six-sided die is rolled three times independently, the probability that the sum is "
      "strictly greater than 14 equals (1 + 3 + 6 + 10) / 216 = 20 / 216 = 5 / 54, and the expected value of the "
      "maximum of two independent uniform [0, 1] variables is integral_0^1 2x^2 dx = 2/3.\n"
      "For a symmetric positive definite matrix A in R^{n x n}, all eigenvalues are strictly positive and "
      "Cholesky factorization A = L L^T runs in O(n^3 / 3) floating-point operations without pivoting. "
      "By the Master Theorem, T(n) = 2 T(n/2) + O(n) yields T(n) = O(n log n), while binary search over a sorted "
      "array of size N performs at most ceil(log2(N + 1)) comparisons in the worst case.\n",
  };

  /* Build fast token->id map (excluding special/added tokens) & ByteLevel-encode each domain slice. */
  std::unordered_map<std::string, int32_t> tok_to_id;
  tok_to_id.reserve(vdata.id_to_token.size());
  size_t max_tok_bytes = 1u;
  for (uint32_t id = 0; id < vdata.id_to_token.size(); ++id) {
    if (vocab_size > 0u && id >= vocab_size) break;
    if (vdata.is_added_token[id] != 0u) continue;
    const std::string& t = vdata.id_to_token[id];
    if (!t.empty()) {
      tok_to_id.emplace(t, static_cast<int32_t>(id));
      if (t.size() > max_tok_bytes && t.size() <= 48u) max_tok_bytes = t.size();
    }
  }
  if (tok_to_id.empty()) return false;

  const uint32_t cap = std::clamp<uint32_t>(target_tokens, 128u, 1024u);
  auto encode_domain = [&](const char* raw_text, uint32_t limit) -> std::vector<int32_t> {
    std::string encoded;
    const size_t raw_len = std::strlen(raw_text);
    if (vdata.decoder_type == "ByteLevel") {
      const auto& bl = byte_level_tables();
      encoded.reserve(raw_len * 2u);
      for (size_t i = 0; i < raw_len; ++i) {
        append_utf8(encoded, bl.byte_to_cp[static_cast<uint8_t>(raw_text[i])]);
      }
    } else {
      encoded.assign(raw_text, raw_len);
    }

    std::vector<int32_t> toks;
    toks.reserve(limit);
    size_t pos = 0;
    while (pos < encoded.size() && toks.size() < limit) {
      const size_t max_len = std::min<size_t>(max_tok_bytes, encoded.size() - pos);
      bool matched = false;
      for (size_t len = max_len; len >= 1u; --len) {
        /* Avoid splitting a multi-byte UTF-8 sequence mid-character. */
        if (pos + len < encoded.size() &&
            (static_cast<uint8_t>(encoded[pos + len]) & 0xC0u) == 0x80u) {
          continue;
        }
        auto it = tok_to_id.find(encoded.substr(pos, len));
        if (it != tok_to_id.end()) {
          toks.push_back(it->second);
          pos += len;
          matched = true;
          break;
        }
      }
      if (!matched) {
        ++pos;
        while (pos < encoded.size() &&
               (static_cast<uint8_t>(encoded[pos]) & 0xC0u) == 0x80u) {
          ++pos;
        }
      }
    }
    return toks;
  };

  std::array<std::vector<int32_t>, 4> dom_toks;
  for (size_t d = 0; d < 4u; ++d) {
    dom_toks[d] = encode_domain(kDomains[d], cap);
  }

  /* Allocate balanced ~25% quota per domain and redistribute any shortfall cleanly. */
  std::array<size_t, 4> take{0, 0, 0, 0};
  size_t total_taken = 0;
  for (size_t d = 0; d < 4u; ++d) {
    const size_t quota = static_cast<size_t>(cap / 4u) + ((d < (cap % 4u)) ? 1u : 0u);
    take[d] = std::min(dom_toks[d].size(), quota);
    total_taken += take[d];
  }
  while (total_taken < cap) {
    bool progressed = false;
    for (size_t d = 0; d < 4u && total_taken < cap; ++d) {
      if (take[d] < dom_toks[d].size()) {
        ++take[d];
        ++total_taken;
        progressed = true;
      }
    }
    if (!progressed) break;
  }

  out_tokens.reserve(total_taken);
  for (size_t d = 0; d < 4u; ++d) {
    out_tokens.insert(out_tokens.end(), dom_toks[d].begin(),
                      dom_toks[d].begin() + static_cast<std::ptrdiff_t>(take[d]));
  }
  return out_tokens.size() >= 64u;
}

}  // namespace loom::engram
