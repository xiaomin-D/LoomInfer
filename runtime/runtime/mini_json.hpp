#ifndef LOOM_RUNTIME_MINI_JSON_HPP
#define LOOM_RUNTIME_MINI_JSON_HPP

#include <cstddef>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace loom::runtime {

/* ============================================================================
 * Minimal Self-Contained RFC 8259 JSON Value Parser for HuggingFace config.json
 * ============================================================================ */
struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;

struct JsonVal {
  std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> v;

  bool is_obj() const { return std::holds_alternative<JsonObj>(v); }
  bool is_arr() const { return std::holds_alternative<JsonArr>(v); }
  bool is_num() const { return std::holds_alternative<double>(v); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }

  const JsonObj& obj() const { return std::get<JsonObj>(v); }
  const JsonArr& arr() const { return std::get<JsonArr>(v); }
  double num() const { return std::get<double>(v); }
  bool boolean() const { return std::get<bool>(v); }
  const std::string& str() const { return std::get<std::string>(v); }

  const JsonVal* get(const std::string& k) const {
    if (!is_obj()) return nullptr;
    auto it = obj().find(k);
    return it == obj().end() ? nullptr : &it->second;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const std::string& s) : s_(s) {}
  explicit MiniJsonParser(std::string&&) = delete;

  bool parse(JsonVal& out) {
    skip_ws();
    return parse_val(out, 0);
  }

 private:
  void skip_ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
  }

  bool parse_val(JsonVal& out, int depth) {
    if (depth > 64) return false;
    skip_ws();
    if (p_ >= s_.size()) return false;
    char c = s_[p_];
    if (c == '{') return parse_obj(out, depth + 1);
    if (c == '[') return parse_arr(out, depth + 1);
    if (c == '"') {
      std::string st;
      if (!parse_str(st)) return false;
      out.v = std::move(st);
      return true;
    }
    if (c == 't' && s_.compare(p_, 4, "true") == 0) {
      p_ += 4;
      out.v = true;
      return true;
    }
    if (c == 'f' && s_.compare(p_, 5, "false") == 0) {
      p_ += 5;
      out.v = false;
      return true;
    }
    if (c == 'n' && s_.compare(p_, 4, "null") == 0) {
      p_ += 4;
      out.v = nullptr;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      char* end = nullptr;
      double d = std::strtod(s_.c_str() + p_, &end);
      if (!end || end == s_.c_str() + p_) return false;
      p_ = static_cast<size_t>(end - s_.c_str());
      out.v = d;
      return true;
    }
    return false;
  }

  bool parse_str(std::string& out) {
    skip_ws();
    if (p_ >= s_.size() || s_[p_] != '"') return false;
    ++p_;
    out.clear();
    while (p_ < s_.size()) {
      char c = s_[p_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p_ >= s_.size()) return false;
        char e = s_[p_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_arr(JsonVal& out, int depth) {
    ++p_;
    JsonArr arr;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == ']') {
      ++p_;
      out.v = std::move(arr);
      return true;
    }
    while (p_ < s_.size()) {
      JsonVal elem;
      if (!parse_val(elem, depth)) return false;
      arr.push_back(std::move(elem));
      skip_ws();
      if (p_ < s_.size() && s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (p_ < s_.size() && s_[p_] == ']') {
        ++p_;
        out.v = std::move(arr);
        return true;
      }
      return false;
    }
    return false;
  }

  bool parse_obj(JsonVal& out, int depth) {
    ++p_;
    JsonObj obj;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == '}') {
      ++p_;
      out.v = std::move(obj);
      return true;
    }
    while (p_ < s_.size()) {
      std::string k;
      if (!parse_str(k)) return false;
      skip_ws();
      if (p_ >= s_.size() || s_[p_] != ':') return false;
      ++p_;
      JsonVal val;
      if (!parse_val(val, depth)) return false;
      obj.emplace(std::move(k), std::move(val));
      skip_ws();
      if (p_ < s_.size() && s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (p_ < s_.size() && s_[p_] == '}') {
        ++p_;
        out.v = std::move(obj);
        return true;
      }
      return false;
    }
    return false;
  }

  const std::string& s_;
  size_t p_ = 0;
};

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_MINI_JSON_HPP */
