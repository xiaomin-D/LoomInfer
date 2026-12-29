#ifndef LOOM_RUNTIME_MINI_JSON_HPP
#define LOOM_RUNTIME_MINI_JSON_HPP

#include "runtime/json_cursor.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace loom::runtime {

/* Minimal self-contained RFC 8259 JSON DOM built on top of JsonCursor. */
struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;

struct JsonVal {
  std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, JsonArr, JsonObj> v;

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
  bool is_obj() const { return std::holds_alternative<JsonObj>(v); }
  bool is_arr() const { return std::holds_alternative<JsonArr>(v); }
  bool is_num() const {
    return std::holds_alternative<int64_t>(v) || std::holds_alternative<uint64_t>(v) ||
           std::holds_alternative<double>(v);
  }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }

  const JsonObj& obj() const { return std::get<JsonObj>(v); }
  const JsonArr& arr() const { return std::get<JsonArr>(v); }
  double num() const {
    if (const auto* i = std::get_if<int64_t>(&v)) return static_cast<double>(*i);
    if (const auto* u = std::get_if<uint64_t>(&v)) return static_cast<double>(*u);
    return std::get<double>(v);
  }
  bool boolean() const { return std::get<bool>(v); }
  const std::string& str() const { return std::get<std::string>(v); }

  const JsonVal* get(const std::string& k) const {
    if (!is_obj()) return nullptr;
    auto it = obj().find(k);
    return it == obj().end() ? nullptr : &it->second;
  }

  static bool checked_u32(double d, uint32_t& out) noexcept {
    if (!std::isfinite(d) || std::trunc(d) != d || d < 0.0 ||
        d > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
    out = static_cast<uint32_t>(d);
    return true;
  }
  static bool checked_u64(double d, uint64_t& out) noexcept {
    if (!std::isfinite(d) || std::trunc(d) != d || d < 0.0 || d >= 18446744073709551616.0) return false;
    out = static_cast<uint64_t>(d);
    return true;
  }
  static bool checked_i32(double d, int32_t& out) noexcept {
    if (!std::isfinite(d) || std::trunc(d) != d ||
        d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    out = static_cast<int32_t>(d);
    return true;
  }
  static bool checked_i64(double d, int64_t& out) noexcept {
    if (!std::isfinite(d) || std::trunc(d) != d || d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
      return false;
    }
    out = static_cast<int64_t>(d);
    return true;
  }

  bool as_u32(uint32_t& out) const noexcept {
    if (const auto* i = std::get_if<int64_t>(&v)) {
      if (*i < 0 || static_cast<uint64_t>(*i) > std::numeric_limits<uint32_t>::max()) return false;
      out = static_cast<uint32_t>(*i);
      return true;
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
      if (*u > std::numeric_limits<uint32_t>::max()) return false;
      out = static_cast<uint32_t>(*u);
      return true;
    }
    if (const auto* d = std::get_if<double>(&v)) return checked_u32(*d, out);
    return false;
  }
  bool as_u64(uint64_t& out) const noexcept {
    if (const auto* i = std::get_if<int64_t>(&v)) {
      if (*i < 0) return false;
      out = static_cast<uint64_t>(*i);
      return true;
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
      out = *u;
      return true;
    }
    if (const auto* d = std::get_if<double>(&v)) return checked_u64(*d, out);
    return false;
  }
  bool as_i32(int32_t& out) const noexcept {
    if (const auto* i = std::get_if<int64_t>(&v)) {
      if (*i < std::numeric_limits<int32_t>::min() || *i > std::numeric_limits<int32_t>::max()) return false;
      out = static_cast<int32_t>(*i);
      return true;
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
      if (*u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
      out = static_cast<int32_t>(*u);
      return true;
    }
    if (const auto* d = std::get_if<double>(&v)) return checked_i32(*d, out);
    return false;
  }
  bool as_i64(int64_t& out) const noexcept {
    if (const auto* i = std::get_if<int64_t>(&v)) {
      out = *i;
      return true;
    }
    if (const auto* u = std::get_if<uint64_t>(&v)) {
      if (*u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
      out = static_cast<int64_t>(*u);
      return true;
    }
    if (const auto* d = std::get_if<double>(&v)) return checked_i64(*d, out);
    return false;
  }

  uint32_t u32_or(const char* k, uint32_t def) const {
    uint32_t v_out = def;
    if (const auto* x = get(k); x && x->as_u32(v_out)) return v_out;
    return def;
  }
  int32_t i32_or(const char* k, int32_t def) const {
    int32_t v_out = def;
    if (const auto* x = get(k); x) {
      if (x->as_i32(v_out)) return v_out;
      if (x->is_arr() && !x->arr().empty() && x->arr()[0].as_i32(v_out)) {
        return v_out;
      }
    }
    return def;
  }
  float f32_or(const char* k, float def) const {
    if (const auto* x = get(k); x && x->is_num() && std::isfinite(x->num())) {
      const float f = static_cast<float>(x->num());
      if (std::isfinite(f)) return f;
    }
    return def;
  }
  bool bool_or(const char* k, bool def) const {
    if (const auto* x = get(k); x && x->is_bool()) return x->boolean();
    return def;
  }

  void read_u32(const char* k, uint32_t& dst) const {
    uint32_t v_out = 0;
    if (const auto* x = get(k); x && x->as_u32(v_out)) dst = v_out;
  }
  void read_u64(const char* k, uint64_t& dst) const {
    uint64_t v_out = 0;
    if (const auto* x = get(k); x && x->as_u64(v_out)) dst = v_out;
  }
  void read_i32(const char* k, int32_t& dst) const {
    int32_t v_out = 0;
    if (const auto* x = get(k); x && x->as_i32(v_out)) dst = v_out;
  }
  void read_i64(const char* k, int64_t& dst) const {
    int64_t v_out = 0;
    if (const auto* x = get(k); x && x->as_i64(v_out)) dst = v_out;
  }
  void read_f32(const char* k, float& dst) const {
    if (const auto* x = get(k); x && x->is_num() && std::isfinite(x->num())) {
      const float f = static_cast<float>(x->num());
      if (std::isfinite(f)) dst = f;
    }
  }
  void read_bool(const char* k, bool& dst) const {
    if (const auto* x = get(k); x && x->is_bool()) dst = x->boolean();
  }
  bool read_u32_vec(const char* k, std::vector<uint32_t>& dst) const {
    const auto* x = get(k);
    if (!x) return true;
    if (!x->is_arr()) return false;
    std::vector<uint32_t> parsed;
    parsed.reserve(x->arr().size());
    for (const auto& elem : x->arr()) {
      uint32_t v_out = 0;
      if (!elem.as_u32(v_out)) return false;
      parsed.push_back(v_out);
    }
    dst = std::move(parsed);
    return true;
  }
  bool read_i64_vec(const char* k, std::vector<int64_t>& dst) const {
    const auto* x = get(k);
    if (!x) return true;
    if (!x->is_arr()) return false;
    std::vector<int64_t> parsed;
    parsed.reserve(x->arr().size());
    for (const auto& elem : x->arr()) {
      int64_t v_out = 0;
      if (!elem.as_i64(v_out)) return false;
      parsed.push_back(v_out);
    }
    dst = std::move(parsed);
    return true;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const std::string& s) : s_(s), cur_(s, /*lenient_surrogates=*/true) {}
  explicit MiniJsonParser(std::string&&) = delete;

  bool parse(JsonVal& out) {
    cur_.skip_ws();
    if (!parse_val(out, 0)) return false;
    cur_.skip_ws();
    return cur_.eof();
  }

 private:
  bool parse_val(JsonVal& out, int depth) {
    if (depth > JsonCursor::kDefaultMaxDepth) return false;
    cur_.skip_ws();
    if (cur_.eof()) return false;
    const char c = cur_.peek();
    if (c == '{') return parse_obj(out, depth + 1);
    if (c == '[') return parse_arr(out, depth + 1);
    if (c == '"') {
      std::string st;
      if (!cur_.parse_string(st)) return false;
      out.v = std::move(st);
      return true;
    }
    const size_t pos = cur_.pos();
    if (c == 't' && s_.compare(pos, 4, "true") == 0) {
      for (int i = 0; i < 4; ++i) cur_.advance();
      out.v = true;
      return true;
    }
    if (c == 'f' && s_.compare(pos, 5, "false") == 0) {
      for (int i = 0; i < 5; ++i) cur_.advance();
      out.v = false;
      return true;
    }
    if (c == 'n' && s_.compare(pos, 4, "null") == 0) {
      for (int i = 0; i < 4; ++i) cur_.advance();
      out.v = nullptr;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      std::string_view tok;
      bool is_int = false;
      if (!cur_.parse_number_token(tok, is_int)) return false;
      if (is_int) {
        if (!tok.empty() && tok[0] != '-') {
          uint64_t u = 0;
          auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), u);
          if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
            out.v = u;
            return true;
          }
        } else {
          int64_t i = 0;
          auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), i);
          if (ec == std::errc{} && ptr == tok.data() + tok.size()) {
            out.v = i;
            return true;
          }
        }
      }
      double d = 0.0;
      if (!JsonCursor::parse_double_locale_independent(tok, d)) return false;
      out.v = d;
      return true;
    }
    return false;
  }

  bool parse_arr(JsonVal& out, int depth) {
    JsonArr arr;
    const bool ok = cur_.parse_delimited('[', ']', [&]() {
      JsonVal elem;
      if (!parse_val(elem, depth)) return false;
      arr.push_back(std::move(elem));
      return true;
    });
    if (!ok) return false;
    out.v = std::move(arr);
    return true;
  }

  bool parse_obj(JsonVal& out, int depth) {
    JsonObj obj;
    const bool ok = cur_.parse_delimited('{', '}', [&]() {
      std::string k;
      if (!cur_.parse_string(k) || !cur_.consume(':')) return false;
      JsonVal val;
      if (!parse_val(val, depth)) return false;
      obj[std::move(k)] = std::move(val);
      return true;
    });
    if (!ok) return false;
    out.v = std::move(obj);
    return true;
  }

  const std::string& s_;
  JsonCursor cur_;
};

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_MINI_JSON_HPP */
