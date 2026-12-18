#ifndef LOOM_RUNTIME_JSON_CURSOR_HPP
#define LOOM_RUNTIME_JSON_CURSOR_HPP

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace loom::runtime {

/* Validate and advance past one RFC 3629 UTF-8 codepoint starting at pos (rejects < 0x20 controls). */
inline bool advance_valid_json_utf8(std::string_view src, size_t& pos) noexcept {
  if (pos >= src.size()) return false;
  const unsigned char b0 = static_cast<unsigned char>(src[pos]);
  if (b0 < 0x20u) return false;
  if (b0 < 0x80u) {
    ++pos;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u) {
    if (pos + 2 > src.size()) return false;
    const unsigned char b1 = static_cast<unsigned char>(src[pos + 1]);
    if ((b1 & 0xC0u) != 0x80u) return false;
    const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
    if (cp < 0x80u) return false;
    pos += 2;
    return true;
  }
  if ((b0 & 0xF0u) == 0xE0u) {
    if (pos + 3 > src.size()) return false;
    const unsigned char b1 = static_cast<unsigned char>(src[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(src[pos + 2]);
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
    const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                        ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
                        static_cast<uint32_t>(b2 & 0x3Fu);
    if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
    pos += 3;
    return true;
  }
  if ((b0 & 0xF8u) == 0xF0u) {
    if (pos + 4 > src.size()) return false;
    const unsigned char b1 = static_cast<unsigned char>(src[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(src[pos + 2]);
    const unsigned char b3 = static_cast<unsigned char>(src[pos + 3]);
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
    const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                        ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                        ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
                        static_cast<uint32_t>(b3 & 0x3Fu);
    if (cp < 0x10000u || cp > 0x10FFFFu) return false;
    pos += 4;
    return true;
  }
  return false;
}

inline void append_utf8(std::string& out, uint32_t cp) {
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

/* Lightweight zero-DOM RFC 8259 streaming JSON cursor over std::string_view. */
class JsonCursor {
 public:
  static constexpr int kDefaultMaxDepth = 64;

  explicit JsonCursor(std::string_view src, bool lenient_surrogates = false)
      : src_(src), pos_(0), lenient_surrogates_(lenient_surrogates) {}

  void skip_ws() {
    while (pos_ < src_.size()) {
      char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool eof() const { return pos_ >= src_.size(); }
  char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
  size_t pos() const { return pos_; }
  void advance() {
    if (pos_ < src_.size()) ++pos_;
  }

  bool consume(char expected) {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_hex4(uint32_t& out) {
    if (pos_ + 4 > src_.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = src_[pos_++];
      uint32_t d = 0;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + (c - 'A'));
      else return false;
      v = (v << 4) | d;
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (pos_ >= src_.size() || src_[pos_] != '"') return false;
    ++pos_;
    out.clear();

    const size_t start = pos_;
    while (pos_ < src_.size()) {
      unsigned char uc = static_cast<unsigned char>(src_[pos_]);
      if (uc == '"') {
        out.assign(src_.data() + start, pos_ - start);
        ++pos_;
        return true;
      }
      if (uc == '\\') {
        out.assign(src_.data() + start, pos_ - start);
        return parse_string_escaped(out);
      }
      if (!advance_valid_json_utf8(src_, pos_)) return false;
    }
    return false;
  }

  bool parse_uint64(uint64_t& out) {
    skip_ws();
    if (pos_ >= src_.size()) return false;
    const size_t start = pos_;
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') return false;
      out = 0;
      return true;
    }
    if (src_[pos_] < '1' || src_[pos_] > '9') return false;
    while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    auto [ptr, ec] = std::from_chars(src_.data() + start, src_.data() + pos_, out);
    return ec == std::errc{} && ptr == src_.data() + pos_;
  }

  bool parse_int64(int64_t& out) {
    skip_ws();
    if (pos_ >= src_.size()) return false;
    const size_t start = pos_;
    if (src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size()) return false;
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') return false;
    } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    } else {
      return false;
    }
    auto [ptr, ec] = std::from_chars(src_.data() + start, src_.data() + pos_, out);
    return ec == std::errc{} && ptr == src_.data() + pos_;
  }

  template <typename Fn>
  bool parse_delimited(char open_ch, char close_ch, Fn&& elem_fn) {
    if (!consume(open_ch)) return false;
    skip_ws();
    if (peek() == close_ch) {
      ++pos_;
      return true;
    }
    while (true) {
      if (!elem_fn()) return false;
      skip_ws();
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      if (peek() == close_ch) {
        ++pos_;
        return true;
      }
      return false;
    }
  }

  bool parse_number_token(std::string_view& out_tok, bool& is_int_token) {
    skip_ws();
    if (pos_ >= src_.size()) return false;
    const size_t start = pos_;
    if (!skip_number()) return false;
    out_tok = src_.substr(start, pos_ - start);
    is_int_token = (out_tok.find('.') == std::string_view::npos &&
                    out_tok.find('e') == std::string_view::npos &&
                    out_tok.find('E') == std::string_view::npos);
    return true;
  }

  static bool parse_double_locale_independent(std::string_view tok, double& out) noexcept {
    if (tok.empty()) return false;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    double d = 0.0;
    auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), d);
    if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(d)) return false;
    out = d;
    return true;
#else
    std::string tmp(tok);
    char* end = nullptr;
    const double d = std::strtod(tmp.c_str(), &end);
    if (!end || end != tmp.c_str() + tmp.size() || !std::isfinite(d)) return false;
    out = d;
    return true;
#endif
  }

  bool parse_number(double& out) {
    std::string_view tok;
    bool is_int = false;
    if (!parse_number_token(tok, is_int)) return false;
    return parse_double_locale_independent(tok, out);
  }

  bool skip_value(int depth = 0) {
    if (depth > kDefaultMaxDepth) return false;
    skip_ws();
    if (pos_ >= src_.size()) return false;
    const char c = src_[pos_];
    if (c == '"') return skip_string();
    if (c == '{') {
      return parse_delimited('{', '}', [&]() {
        return skip_string() && consume(':') && skip_value(depth + 1);
      });
    }
    if (c == '[') {
      return parse_delimited('[', ']', [&]() { return skip_value(depth + 1); });
    }
    if (c == 't' && src_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return true;
    }
    if (c == 'f' && src_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return true;
    }
    if (c == 'n' && src_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return true;
    }
    return (c == '-' || (c >= '0' && c <= '9')) ? skip_number() : false;
  }

 private:
  bool parse_string_escaped(std::string& out) {
    while (pos_ < src_.size()) {
      unsigned char uc = static_cast<unsigned char>(src_[pos_]);
      if (uc == '"') {
        ++pos_;
        return true;
      }
      if (uc == '\\') {
        ++pos_;
        if (pos_ >= src_.size()) return false;
        char esc = src_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp)) return false;
            if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              if (!lenient_surrogates_) return false;
              append_utf8(out, 0xFFFDu);
              break;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                const size_t saved_pos = pos_;
                pos_ += 2;
                uint32_t low = 0;
                if (!parse_hex4(low)) return false;
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                  append_utf8(out, cp);
                } else if (lenient_surrogates_) {
                  // Rewind so a following high surrogate can pair with its own low surrogate.
                  pos_ = saved_pos;
                  append_utf8(out, 0xFFFDu);
                } else {
                  return false;
                }
              } else if (lenient_surrogates_) {
                append_utf8(out, 0xFFFDu);
              } else {
                return false;
              }
              break;
            }
            append_utf8(out, cp);
            break;
          }
          default:
            return false;
        }
        continue;
      }
      const size_t ch_start = pos_;
      if (!advance_valid_json_utf8(src_, pos_)) return false;
      out.append(src_.data() + ch_start, pos_ - ch_start);
    }
    return false;
  }

  bool skip_string() {
    skip_ws();
    if (pos_ >= src_.size() || src_[pos_] != '"') return false;
    ++pos_;
    while (pos_ < src_.size()) {
      unsigned char uc = static_cast<unsigned char>(src_[pos_]);
      if (uc == '"') {
        ++pos_;
        return true;
      }
      if (uc == '\\') {
        ++pos_;
        if (pos_ >= src_.size()) return false;
        char esc = src_[pos_++];
        if (esc == 'u') {
          uint32_t cp = 0;
          if (!parse_hex4(cp)) return false;
          if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            if (!lenient_surrogates_) return false;
          } else if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
              const size_t saved_pos = pos_;
              pos_ += 2;
              uint32_t low = 0;
              if (!parse_hex4(low)) return false;
              if (low < 0xDC00u || low > 0xDFFFu) {
                if (!lenient_surrogates_) return false;
                pos_ = saved_pos;
              }
            } else if (!lenient_surrogates_) {
              return false;
            }
          }
        } else if (esc != '"' && esc != '\\' && esc != '/' && esc != 'b' &&
                   esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
          return false;
        }
      } else {
        if (!advance_valid_json_utf8(src_, pos_)) return false;
      }
    }
    return false;
  }

  bool skip_number() {
    if (src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size()) return false;
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') return false;
    } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    } else {
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    return true;
  }

  std::string_view src_;
  size_t pos_;
  bool lenient_surrogates_;
};

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_JSON_CURSOR_HPP */
