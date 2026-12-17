#include "loader/safetensors_loader.hpp"

#include "execution/workspace.hpp"
#include "runtime/tuning_config.hpp"
#include "loom_cuda_ops.h"
#include "loom_device_ops.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>

namespace loom::blocks {

namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 512ULL * 1024 * 1024;
constexpr uint64_t kExpertAlign = 256ULL;
constexpr uint64_t kHugePageSize = 2ULL * 1024 * 1024;
constexpr uint64_t kPinChunkBytes = 2ULL * 1024 * 1024 * 1024;
constexpr int kMaxJsonDepth = 64;

inline uint64_t align_up(uint64_t v, uint64_t a) {
  return execution::align_up(v, a);
}

inline uint64_t read_le_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}

inline float read_le_f32(const uint8_t* p) {
  uint32_t bits = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                  (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

bool is_safe_relative_filename(std::string_view name) {
  if (name.empty()) return false;
  if (name.front() == '/' || name.front() == '\\') return false;
  if (name.find('\\') != std::string_view::npos) return false;
  size_t pos = 0;
  while (pos < name.size()) {
    size_t slash = name.find('/', pos);
    std::string_view part =
        (slash == std::string_view::npos) ? name.substr(pos) : name.substr(pos, slash - pos);
    if (part == ".." || part.empty()) return false;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return true;
}

bool parse_u32_strict(std::string_view sv, uint32_t& out) {
  if (sv.empty()) return false;
  for (char c : sv) {
    if (c < '0' || c > '9') return false;
  }
  uint32_t v = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
  if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
  out = v;
  return true;
}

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
  }
}

/* Lightweight, zero-dependency, RFC 8259 streaming JSON cursor over string_view. */
class JsonCursor {
 public:
  explicit JsonCursor(std::string_view src) : src_(src), pos_(0) {}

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
      if (uc < 0x20) return false; /* Unescaped control char is invalid JSON */
      ++pos_;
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
    if (peek() == close_ch) { ++pos_; return true; }
    while (true) {
      if (!elem_fn()) return false;
      skip_ws();
      if (peek() == ',') { ++pos_; continue; }
      if (peek() == close_ch) { ++pos_; return true; }
      return false;
    }
  }

  bool skip_value(int depth = 0) {
    if (depth > kMaxJsonDepth) return false;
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
    if (c == 't' && src_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
    if (c == 'f' && src_.substr(pos_, 5) == "false") { pos_ += 5; return true; }
    if (c == 'n' && src_.substr(pos_, 4) == "null") { pos_ += 4; return true; }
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
            if (cp >= 0xDC00u && cp <= 0xDFFFu) return false; /* Unpaired low surrogate */
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') return false;
              pos_ += 2;
              uint32_t low = 0;
              if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) return false;
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            }
            append_utf8(out, cp);
            break;
          }
          default:
            return false;
        }
        continue;
      }
      if (uc < 0x20) return false;
      out.push_back(static_cast<char>(uc));
      ++pos_;
    }
    return false;
  }

  bool skip_string() {
    skip_ws();
    if (pos_ >= src_.size() || src_[pos_] != '"') return false;
    ++pos_;
    while (pos_ < src_.size()) {
      unsigned char uc = static_cast<unsigned char>(src_[pos_++]);
      if (uc == '"') return true;
      if (uc == '\\') {
        if (pos_ >= src_.size()) return false;
        char esc = src_[pos_++];
        if (esc == 'u') {
          uint32_t dummy = 0;
          if (!parse_hex4(dummy)) return false;
        } else if (esc != '"' && esc != '\\' && esc != '/' && esc != 'b' &&
                   esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
          return false;
        }
      } else if (uc < 0x20) {
        return false;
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
};

enum class ExpertProjKind : uint8_t { kNone = 0, kGate, kUp, kDown };
enum class ExpertLeafKind : uint8_t { kNone = 0, kWeight, kWeightScale, kWeightScale2, kInputScale };

struct ParsedExpertTensor {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  ExpertProjKind proj = ExpertProjKind::kNone;
  ExpertLeafKind leaf = ExpertLeafKind::kNone;
};

bool strip_layer_prefix(std::string_view name, uint32_t mtp_layer_base,
                        uint32_t& out_layer, std::string_view& out_rest) {
  std::string_view rest;
  bool is_mtp = false;
  if (name.starts_with("model.layers.")) rest = name.substr(13);
  else if (name.starts_with("model.language_model.layers.")) rest = name.substr(28);
  else if (name.starts_with("layers.")) rest = name.substr(7);
  else if (mtp_layer_base != UINT32_MAX && name.starts_with("mtp.")) { rest = name.substr(4); is_mtp = true; }
  else return false;
  const size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return false;
  uint32_t raw_layer = 0;
  if (!parse_u32_strict(rest.substr(0, dot), raw_layer)) return false;
  out_layer = is_mtp ? (mtp_layer_base + raw_layer) : raw_layer;
  out_rest = rest.substr(dot + 1);
  return true;
}

bool strip_experts_mid(std::string_view& rest) {
  if (rest.starts_with("mlp.experts.")) { rest = rest.substr(12); return true; }
  if (rest.starts_with("ffn.experts.")) { rest = rest.substr(12); return true; }
  return false;
}

bool parse_routed_expert_name(std::string_view name, uint32_t mtp_layer_base, ParsedExpertTensor& out) {
  std::string_view rest;
  if (!strip_layer_prefix(name, mtp_layer_base, out.layer_id, rest) || !strip_experts_mid(rest)) return false;
  const size_t dot2 = rest.find('.');
  if (dot2 == std::string_view::npos || !parse_u32_strict(rest.substr(0, dot2), out.expert_id)) return false;
  rest = rest.substr(dot2 + 1);
  const size_t dot3 = rest.find('.');
  if (dot3 == std::string_view::npos) return false;
  const std::string_view proj_sv = rest.substr(0, dot3), leaf_sv = rest.substr(dot3 + 1);
  if (proj_sv == "gate_proj" || proj_sv == "w1") out.proj = ExpertProjKind::kGate;
  else if (proj_sv == "up_proj" || proj_sv == "w3") out.proj = ExpertProjKind::kUp;
  else if (proj_sv == "down_proj" || proj_sv == "w2") out.proj = ExpertProjKind::kDown;
  else return false;
  if (leaf_sv == "weight") out.leaf = ExpertLeafKind::kWeight;
  else if (leaf_sv == "weight_scale" || leaf_sv == "weight_scale_inv" || leaf_sv == "scale") out.leaf = ExpertLeafKind::kWeightScale;
  else if (leaf_sv == "weight_scale_2") out.leaf = ExpertLeafKind::kWeightScale2;
  else if (leaf_sv == "input_scale") out.leaf = ExpertLeafKind::kInputScale;
  else return false;
  return true;
}

struct ParsedStackedExpertTensor {
  uint32_t layer_id = 0;
  bool is_down = false;
  bool is_scale = false;
};

bool parse_stacked_expert_name(std::string_view name, uint32_t mtp_layer_base, ParsedStackedExpertTensor& out) {
  std::string_view rest;
  if (!strip_layer_prefix(name, mtp_layer_base, out.layer_id, rest) || !strip_experts_mid(rest)) return false;
  if (rest == "gate_up_proj" || rest == "gate_up_proj.weight") { out.is_down = false; out.is_scale = false; return true; }
  if (rest == "gate_up_proj_scale_inv" || rest == "gate_up_proj.weight_scale_inv" ||
      rest == "gate_up_proj_scale" || rest == "gate_up_proj.weight_scale") { out.is_down = false; out.is_scale = true; return true; }
  if (rest == "down_proj" || rest == "down_proj.weight") { out.is_down = true; out.is_scale = false; return true; }
  if (rest == "down_proj_scale_inv" || rest == "down_proj.weight_scale_inv" ||
      rest == "down_proj_scale" || rest == "down_proj.weight_scale") { out.is_down = true; out.is_scale = true; return true; }
  return false;
}

struct DtypeEntry { SafetensorDType dt; const char* name; size_t size; };
constexpr DtypeEntry kDtypeTable[] = {
    {SafetensorDType::kBF16, "BF16", 2},       {SafetensorDType::kF16, "F16", 2},
    {SafetensorDType::kF32, "F32", 4},         {SafetensorDType::kF64, "F64", 8},
    {SafetensorDType::kF8_E4M3, "F8_E4M3", 1}, {SafetensorDType::kF8_E5M2, "F8_E5M2", 1},
    {SafetensorDType::kF8_E8M0, "F8_E8M0", 1}, {SafetensorDType::kU8, "U8", 1},
    {SafetensorDType::kI8, "I8", 1},           {SafetensorDType::kI16, "I16", 2},
    {SafetensorDType::kU16, "U16", 2},         {SafetensorDType::kI32, "I32", 4},
    {SafetensorDType::kU32, "U32", 4},         {SafetensorDType::kI64, "I64", 8},
    {SafetensorDType::kU64, "U64", 8},         {SafetensorDType::kBool, "BOOL", 1},
};

bool should_skip_tensor_by_opts(std::string_view name, const LoaderOptions& opts, LoaderStats& stats) {
  if (opts.skip_vision && SafetensorsLoader::is_vision_tensor(name)) {
    ++stats.skipped_vision_tensors;
    return true;
  }
  if (opts.skip_engram && (SafetensorsLoader::is_engram_embedding_tensor(name) ||
                           name.find(".engram.") != std::string_view::npos)) {
    ++stats.skipped_layer_tensors;
    return true;
  }
  if (opts.skip_mtp && (name.starts_with("mtp.") || name.starts_with("model.mtp."))) {
    ++stats.skipped_layer_tensors;
    return true;
  }
  if (opts.max_layers_override > 0) {
    uint32_t layer_idx = 0;
    if (SafetensorsLoader::parse_layer_index(name, layer_idx) && layer_idx >= opts.max_layers_override) {
      ++stats.skipped_layer_tensors;
      return true;
    }
  }
  return false;
}

inline float decode_bf16_u16_le(uint16_t raw) {
  const uint32_t bits = static_cast<uint32_t>(raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline float decode_f16_u16_le(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  if (exp == 0u) {
    if (mant == 0u) return sign ? -0.0f : 0.0f;
    const float v = std::ldexp(static_cast<float>(mant), -24);
    return sign ? -v : v;
  }
  if (exp == 31u) return sign ? -65504.0f : 65504.0f;
  const uint32_t fb = sign | ((exp + 112u) << 23) | (mant << 13);
  float out = 0.0f;
  std::memcpy(&out, &fb, sizeof(out));
  return out;
}

inline void expand_16bit_scales_to_f32_inplace(uint8_t* buf, uint64_t raw_bytes, SafetensorDType dt) {
  const int64_t n = static_cast<int64_t>(raw_bytes / 2u);
  auto* dst = reinterpret_cast<float*>(buf);
  const auto* src = reinterpret_cast<const uint16_t*>(buf);
  if (dt == SafetensorDType::kBF16) {
    for (int64_t i = n - 1; i >= 0; --i) dst[i] = decode_bf16_u16_le(src[i]);
  } else if (dt == SafetensorDType::kF16) {
    for (int64_t i = n - 1; i >= 0; --i) dst[i] = decode_f16_u16_le(src[i]);
  }
}

}  // namespace

size_t safetensor_dtype_size(SafetensorDType dtype) {
  for (const auto& e : kDtypeTable) if (e.dt == dtype) return e.size;
  return 0;
}

SafetensorDType parse_safetensor_dtype(std::string_view s) {
  for (const auto& e : kDtypeTable) if (s == e.name) return e.dt;
  return SafetensorDType::kUnknown;
}

const char* safetensor_dtype_name(SafetensorDType dtype) {
  for (const auto& e : kDtypeTable) if (e.dt == dtype) return e.name;
  return "UNKNOWN";
}

bool SafetensorsLoader::is_vision_tensor(std::string_view name) {
  return name.starts_with("vision_tower.") || name.starts_with("model.vision_tower.") ||
         name.starts_with("vit.") || name.starts_with("model.vit.") ||
         name.starts_with("visual.") || name.starts_with("model.visual.") ||
         name.starts_with("vision.") || name.starts_with("model.vision.") ||
         name.starts_with("aligner.") || name.starts_with("model.aligner.") ||
         name == "image_start" || name == "image_end" || name == "image_newline" ||
         name.starts_with("vision_model.") || name.starts_with("multi_modal_projector.");
}

bool SafetensorsLoader::is_engram_embedding_tensor(std::string_view name) {
  return name.find(".engram_layer.multi_head_embedding.") != std::string_view::npos ||
         name.find(".ple.ple_embedding.ngram_embedding.shard_") != std::string_view::npos ||
         name.find(".engram.embed.") != std::string_view::npos;
}

bool SafetensorsLoader::parse_layer_index(std::string_view name, uint32_t& out_layer) {
  std::string_view rest;
  return strip_layer_prefix(name, UINT32_MAX, out_layer, rest);
}

SafetensorsLoader::~SafetensorsLoader() { reset(); }

SafetensorsLoader::SafetensorsLoader(SafetensorsLoader&& other) noexcept { *this = std::move(other); }

SafetensorsLoader& SafetensorsLoader::operator=(SafetensorsLoader&& other) noexcept {
  if (this == &other) return *this;
  reset();
  shards_ = std::move(other.shards_);
  tensors_ = std::move(other.tensors_);
  engram_shards_ = std::move(other.engram_shards_);
  packed_experts_ = std::move(other.packed_experts_);
  expert_lookup_ = std::move(other.expert_lookup_);
  expert_l3_sources_ = std::move(other.expert_l3_sources_);
  expert_l3_lookup_ = std::move(other.expert_l3_lookup_);
  expert_slab_ = std::exchange(other.expert_slab_, nullptr);
  expert_slab_bytes_ = std::exchange(other.expert_slab_bytes_, 0);
  expert_slab_alloc_bytes_ = std::exchange(other.expert_slab_alloc_bytes_, 0);
  expert_slab_pinned_bytes_ = std::exchange(other.expert_slab_pinned_bytes_, 0);
  expert_slab_pinned_ = std::exchange(other.expert_slab_pinned_, false);
  pinned_chunks_ = std::move(other.pinned_chunks_);
  stats_ = other.stats_;
  last_error_ = std::move(other.last_error_);
  other.pinned_chunks_.clear();
  other.shards_.clear();
  return *this;
}

void SafetensorsLoader::release_all_mmaps_keep_fds() {
  for (auto& shard : shards_) {
    if (shard.mmap.ptr && shard.mmap.size > 0) {
      loom::pal::munmap_keep_fd(shard.mmap);
    }
  }
  /* Clear unmapped mmap pointers on Engram views so I/O error fallbacks never dereference unmapped VMAs. */
  for (auto& view : engram_shards_) {
    if (view.shard_id < shards_.size() && shards_[view.shard_id].mmap.ptr == nullptr) {
      view.weight_ptr = nullptr;
    }
    if (view.scale_inv_shard_id < shards_.size() && shards_[view.scale_inv_shard_id].mmap.ptr == nullptr) {
      view.scale_inv_ptr = nullptr;
    }
  }
}

void SafetensorsLoader::reset() {
  if (expert_slab_) {
    for (auto it = pinned_chunks_.rbegin(); it != pinned_chunks_.rend(); ++it) {
      loom_cuda_host_unregister(it->first);
    }
    pinned_chunks_.clear();
    expert_slab_pinned_ = false;
    expert_slab_pinned_bytes_ = 0;
    loom::pal::free_hugepages_2mb(expert_slab_, static_cast<size_t>(expert_slab_alloc_bytes_));
    expert_slab_ = nullptr;
  }
  expert_slab_bytes_ = 0;
  expert_slab_alloc_bytes_ = 0;
  expert_slab_pinned_bytes_ = 0;
  expert_slab_pinned_ = false;
  pinned_chunks_.clear();

  for (auto& shard : shards_) {
    loom::pal::close_fd(shard.direct_fd);
    shard.direct_fd = loom::pal::kInvalidFileHandle;
    loom::pal::munmap_readonly(shard.mmap);
  }
  shards_.clear();
  tensors_.clear();
  engram_shards_.clear();
  packed_experts_.clear();
  expert_lookup_.clear();
  expert_l3_sources_.clear();
  expert_l3_lookup_.clear();
  stats_ = {};
  last_error_.clear();
}

LoomStatus SafetensorsLoader::parse_index_json(
    const std::string& index_path,
    const LoaderOptions& opts,
    std::vector<std::pair<std::string, std::string>>& out_weight_map) {
  loom::pal::MmapRegion region{};
  if (!loom::pal::mmap_readonly(index_path, /*random_access=*/false, region)) {
    last_error_ = "Failed to mmap index file: " + index_path;
    return LOOM_ERR_IO;
  }
  struct MmapGuard { loom::pal::MmapRegion& r; ~MmapGuard() { loom::pal::munmap_readonly(r); } } mg{region};

  JsonCursor cur(std::string_view(static_cast<const char*>(region.ptr), region.size));
  bool found_weight_map = false;
  LoomStatus err_st = LOOM_ERR_IO;
  std::string key, tensor_name, shard_name;

  const bool ok = cur.parse_delimited('{', '}', [&]() {
    if (!cur.parse_string(key) || !cur.consume(':')) {
      last_error_ = "Invalid index JSON: expected root key ':'";
      return false;
    }
    if (key != "weight_map") {
      if (!cur.skip_value()) { last_error_ = "Invalid index JSON: failed to skip key " + key; return false; }
      return true;
    }
    found_weight_map = true;
    return cur.parse_delimited('{', '}', [&]() {
      if (!cur.parse_string(tensor_name) || !cur.consume(':') || !cur.parse_string(shard_name)) {
        last_error_ = "Invalid index JSON: malformed weight_map entry";
        return false;
      }
      ++stats_.total_tensors_in_index;
      if (!should_skip_tensor_by_opts(tensor_name, opts, stats_)) {
        if (!is_safe_relative_filename(shard_name)) {
          last_error_ = "Unsafe shard filename in weight_map: " + shard_name;
          err_st = LOOM_ERR_INVALID_ARG;
          return false;
        }
        out_weight_map.emplace_back(tensor_name, shard_name);
      }
      return true;
    });
  });
  if (!ok) {
    if (last_error_.empty()) last_error_ = "Invalid index JSON syntax";
    return err_st;
  }
  cur.skip_ws();
  if (!cur.eof()) { last_error_ = "Invalid index JSON: trailing data after root object"; return LOOM_ERR_IO; }
  if (!found_weight_map) { last_error_ = "Invalid index JSON: missing weight_map field"; return LOOM_ERR_IO; }
  return LOOM_OK;
}

LoomStatus SafetensorsLoader::parse_shard_header(
    ShardFile& shard,
    const LoaderOptions& opts,
    const std::unordered_map<std::string, uint32_t>* allowed_tensors) {
  if (!shard.mmap.ptr || shard.mmap.size < 8) {
    last_error_ = "Safetensors file too small (<8 bytes): " + shard.filename;
    return LOOM_ERR_IO;
  }

  const auto* base = static_cast<const uint8_t*>(shard.mmap.ptr);
  const uint64_t hdr_len = read_le_u64(base);
  if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > shard.mmap.size - 8ULL) {
    last_error_ = "Corrupt safetensors header length in " + shard.filename;
    return LOOM_ERR_IO;
  }

  shard.header_len = hdr_len;
  shard.data_base = 8ULL + hdr_len;
  const uint64_t data_region_bytes = shard.mmap.size - shard.data_base;

  std::string_view hdr_view(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hdr_len));
  JsonCursor cur(hdr_view);
  std::string tname, field_key, dtype_str;

  const bool parsed_ok = cur.parse_delimited('{', '}', [&]() {
    if (!cur.parse_string(tname) || !cur.consume(':')) {
      last_error_ = "Malformed tensor entry key in header of " + shard.filename;
      return false;
    }
    if (tname == "__metadata__") {
      if (!cur.skip_value()) { last_error_ = "Malformed __metadata__ in " + shard.filename; return false; }
      return true;
    }
    bool keep = true;
    if (allowed_tensors != nullptr) {
      auto it = allowed_tensors->find(tname);
      keep = (it != allowed_tensors->end() && it->second == shard.id);
    } else {
      ++stats_.total_tensors_in_index;
      keep = !should_skip_tensor_by_opts(tname, opts, stats_);
    }
    if (!keep) {
      if (!cur.skip_value()) { last_error_ = "Malformed skipped tensor entry " + tname + " in " + shard.filename; return false; }
      return true;
    }
    TensorMeta meta{};
    meta.name = tname;
    meta.shard_id = shard.id;
    bool has_dtype = false, has_shape = false, has_offsets = false;
    const bool obj_ok = cur.parse_delimited('{', '}', [&]() {
      if (!cur.parse_string(field_key) || !cur.consume(':')) {
        last_error_ = "Malformed field in tensor " + tname;
        return false;
      }
      if (field_key == "dtype") {
        if (!cur.parse_string(dtype_str)) { last_error_ = "Invalid dtype string for " + tname; return false; }
        meta.dtype = parse_safetensor_dtype(dtype_str);
        has_dtype = true;
      } else if (field_key == "shape") {
        if (!cur.parse_delimited('[', ']', [&]() {
              int64_t dim = 0;
              if (!cur.parse_int64(dim) || dim < 0) { last_error_ = "Invalid shape dimension for " + tname; return false; }
              meta.shape.push_back(dim);
              return true;
            })) {
          if (last_error_.empty()) last_error_ = "Malformed shape array for " + tname;
          return false;
        }
        has_shape = true;
      } else if (field_key == "data_offsets") {
        if (!cur.consume('[') || !cur.parse_uint64(meta.data_offset_begin) ||
            !cur.consume(',') || !cur.parse_uint64(meta.data_offset_end) || !cur.consume(']')) {
          last_error_ = "Invalid data_offsets for " + tname;
          return false;
        }
        has_offsets = true;
      } else if (!cur.skip_value()) {
        last_error_ = "Malformed extra field " + field_key + " in " + tname;
        return false;
      }
      return true;
    });
    if (!obj_ok) {
      if (last_error_.empty()) last_error_ = "Malformed tensor metadata object for " + tname;
      return false;
    }
    if (!has_dtype || !has_shape || !has_offsets) {
      last_error_ = "Incomplete tensor metadata (missing dtype/shape/data_offsets) for " + tname;
      return false;
    }
    const size_t elem_bytes = safetensor_dtype_size(meta.dtype);
    if (elem_bytes == 0) { last_error_ = "Unsupported tensor dtype for " + tname; return false; }
    if (meta.data_offset_end < meta.data_offset_begin || meta.data_offset_end > data_region_bytes) {
      last_error_ = "Out-of-bounds data_offsets for " + tname + " in " + shard.filename;
      return false;
    }
    meta.nbytes = meta.data_offset_end - meta.data_offset_begin;
    meta.file_offset = shard.data_base + meta.data_offset_begin;
    uint64_t expected_bytes = elem_bytes;
    for (int64_t d : meta.shape) {
      const uint64_t ud = static_cast<uint64_t>(d);
      if (ud != 0 && expected_bytes > std::numeric_limits<uint64_t>::max() / ud) {
        last_error_ = "Shape byte-size overflow for " + tname;
        return false;
      }
      expected_bytes *= ud;
    }
    if (expected_bytes != meta.nbytes) {
      last_error_ = "Tensor byte length mismatch for " + tname + " (expected " +
                    std::to_string(expected_bytes) + ", got " + std::to_string(meta.nbytes) + ")";
      return false;
    }
    if (is_engram_embedding_tensor(meta.name)) shard.is_engram_shard = true;
    auto [it, inserted] = tensors_.emplace(meta.name, std::move(meta));
    if (!inserted) { last_error_ = "Duplicate tensor entry across shards: " + tname; return false; }
    return true;
  });
  if (!parsed_ok) {
    if (last_error_.empty()) last_error_ = "Malformed safetensors header root object in " + shard.filename;
    return LOOM_ERR_IO;
  }
  cur.skip_ws();
  if (!cur.eof()) {
    last_error_ = "Trailing bytes in safetensors header JSON of " + shard.filename;
    return LOOM_ERR_IO;
  }
  return LOOM_OK;
}

LoomStatus SafetensorsLoader::build_engram_views() {
  std::map<uint32_t, EngramShardView> by_layer;

  for (const auto& [name, meta] : tensors_) {
    if (!is_engram_embedding_tensor(name)) continue;
    uint32_t layer_id = 0;
    if (!parse_layer_index(name, layer_id)) continue;

    const ShardFile& shard = shards_[meta.shard_id];
    const void* ptr = static_cast<const uint8_t*>(shard.mmap.ptr) + meta.file_offset;

    EngramShardView& view = by_layer[layer_id];
    view.layer_id = layer_id;

    if (name.ends_with(".embedding.weight") || name.ends_with(".engram.embed.weight")) {
      view.shard_id = meta.shard_id;
      view.fd = shard.mmap.fd;
      view.emb_file_offset = meta.file_offset;
      view.weight_ptr = ptr;
      view.weight_bytes = meta.nbytes;
      view.weight_dtype = meta.dtype;
      if (meta.shape.size() >= 2) {
        view.num_rows = meta.shape[0];
        view.embed_dim = meta.shape[1];
      } else if (meta.shape.size() == 1) {
        view.num_rows = meta.shape[0];
        view.embed_dim = 1;
      }
    } else if (name.ends_with(".embedding.weight_scale_inv") || name.ends_with(".engram.embed.scale")) {
      view.scale_inv_shard_id = meta.shard_id;
      view.scale_inv_fd = shard.mmap.fd;
      view.scale_file_offset = meta.file_offset;
      view.scale_inv_ptr = ptr;
      view.scale_inv_bytes = meta.nbytes;
      view.scale_inv_dtype = meta.dtype;
      view.scale_inv_cols = (meta.shape.size() >= 2) ? meta.shape[1] : 1;
    }
  }

  std::unordered_set<uint32_t> engram_shard_ids;
  engram_shards_.clear();
  for (auto& [layer_id, view] : by_layer) {
    if (!view.weight_ptr) continue;
    engram_shard_ids.insert(view.shard_id);
    if (view.scale_inv_ptr) {
      engram_shard_ids.insert(view.scale_inv_shard_id);
    }
    stats_.engram_bytes_mmapped += view.weight_bytes + view.scale_inv_bytes;
    engram_shards_.push_back(view);
  }
  for (uint32_t sid : engram_shard_ids) {
    if (!loom::pal::is_valid_file(shards_[sid].direct_fd)) {
      /* Open unbuffered O_DIRECT / F_NOCACHE handle for 63-203 GiB Engram shards so random
       * pread() lookups NEVER pollute Linux OS page cache or trigger kswapd live-locks! */
      shards_[sid].direct_fd = loom::pal::open_readonly_direct(shards_[sid].full_path);
    }
    if (loom::pal::is_valid_file(shards_[sid].mmap.fd)) {
      /* Disable kernel VFS readahead on fallback buffered handles as well. */
      loom::pal::advise_fd_random(shards_[sid].mmap.fd);
    }
  }
  for (auto& view : engram_shards_) {
    view.direct_fd = shards_[view.shard_id].direct_fd;
    if (view.scale_inv_ptr || loom::pal::is_valid_file(view.scale_inv_fd)) {
      view.scale_inv_direct_fd = shards_[view.scale_inv_shard_id].direct_fd;
    }
  }
  stats_.engram_shards_mmapped = engram_shard_ids.size();
  return LOOM_OK;
}

LoomStatus SafetensorsLoader::pack_routed_experts(const LoaderOptions& opts) {
  struct PendingProj {
    const TensorMeta* weight = nullptr;
    const TensorMeta* weight_scale = nullptr;
    const TensorMeta* weight_scale_2 = nullptr;
    const TensorMeta* input_scale = nullptr;
    /* Optional byte-slice overrides for stacked 3D FP8 expert tensors [E, M, K]. */
    bool sliced = false;
    uint64_t w_file_offset = 0;
    uint64_t w_nbytes = 0;
    int64_t w_shape0 = 0;
    int64_t w_shape1 = 0;
    uint64_t s_file_offset = 0;
    uint64_t s_nbytes = 0;
    int64_t s_shape0 = 0;
    int64_t s_shape1 = 0;
  };
  struct PendingExpert {
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    PendingProj gate{};
    PendingProj up{};
    PendingProj down{};
  };
  struct PendingStackedLayer {
    const TensorMeta* gu_w = nullptr;
    const TensorMeta* gu_s = nullptr;
    const TensorMeta* dn_w = nullptr;
    const TensorMeta* dn_s = nullptr;
  };

  std::map<uint64_t, PendingExpert> pending;
  std::map<uint32_t, PendingStackedLayer> stacked_layers;
  std::unordered_set<std::string_view> packed_tensor_names;

  for (const auto& [name, meta] : tensors_) {
    ParsedExpertTensor parsed{};
    if (parse_routed_expert_name(name, opts.mtp_expert_layer_base, parsed)) {
      uint64_t key = expert_key(parsed.layer_id, parsed.expert_id);
      auto& pe = pending[key];
      pe.layer_id = parsed.layer_id;
      pe.expert_id = parsed.expert_id;

      PendingProj* proj = nullptr;
      if (parsed.proj == ExpertProjKind::kGate) proj = &pe.gate;
      else if (parsed.proj == ExpertProjKind::kUp) proj = &pe.up;
      else if (parsed.proj == ExpertProjKind::kDown) proj = &pe.down;

      if (parsed.leaf == ExpertLeafKind::kWeight) proj->weight = &meta;
      else if (parsed.leaf == ExpertLeafKind::kWeightScale) proj->weight_scale = &meta;
      else if (parsed.leaf == ExpertLeafKind::kWeightScale2) proj->weight_scale_2 = &meta;
      else if (parsed.leaf == ExpertLeafKind::kInputScale) proj->input_scale = &meta;

      packed_tensor_names.insert(name);
      continue;
    }

    ParsedStackedExpertTensor st_parsed{};
    if (parse_stacked_expert_name(name, opts.mtp_expert_layer_base, st_parsed) &&
        ((!st_parsed.is_scale && meta.dtype == SafetensorDType::kF8_E4M3 && meta.shape.size() == 3) ||
         (st_parsed.is_scale && (meta.dtype == SafetensorDType::kF32 || meta.dtype == SafetensorDType::kBF16 ||
                                 meta.dtype == SafetensorDType::kF16) && meta.shape.size() == 3))) {
      auto& sl = stacked_layers[st_parsed.layer_id];
      if (!st_parsed.is_down && !st_parsed.is_scale) sl.gu_w = &meta;
      else if (!st_parsed.is_down && st_parsed.is_scale) sl.gu_s = &meta;
      else if (st_parsed.is_down && !st_parsed.is_scale) sl.dn_w = &meta;
      else sl.dn_s = &meta;
      packed_tensor_names.insert(name);
      continue;
    }

    shards_[meta.shard_id].has_non_packed_tensors = true;
  }

  /* Expand stacked 3D FP8 layers into per-expert byte slices (compatible with Full-Slab AND L3 O_DIRECT!). */
  if (pending.empty() && !stacked_layers.empty()) {
    for (const auto& [layer_id, sl] : stacked_layers) {
      if (!sl.gu_w || !sl.gu_s || !sl.dn_w || !sl.dn_s) continue;
      const int64_t E = sl.gu_w->shape[0];
      const int64_t two_I = sl.gu_w->shape[1];
      const int64_t D = sl.gu_w->shape[2];
      if (E <= 0 || (two_I & 1) != 0 || D <= 0 || sl.dn_w->shape[0] != E ||
          sl.dn_w->shape[1] != D || sl.dn_w->shape[2] != (two_I / 2)) {
        last_error_ = "Invalid stacked 3D FP8 expert shape in layer " + std::to_string(layer_id);
        return LOOM_ERR_IO;
      }
      const int64_t I = two_I / 2;
      if (sl.gu_s->shape[0] != E || sl.dn_s->shape[0] != E || (sl.gu_s->shape[1] & 1) != 0) {
        last_error_ = "Invalid stacked 3D FP8 expert scale shape in layer " + std::to_string(layer_id);
        return LOOM_ERR_IO;
      }
      const int64_t sI = sl.gu_s->shape[1] / 2;
      const int64_t sD_gu = sl.gu_s->shape[2];
      const int64_t sD_dn = sl.dn_s->shape[1];
      const int64_t sI_dn = sl.dn_s->shape[2];
      const uint64_t s_elem_gu = safetensor_dtype_size(sl.gu_s->dtype);
      const uint64_t s_elem_dn = safetensor_dtype_size(sl.dn_s->dtype);
      const uint64_t w_gu_slice = static_cast<uint64_t>(I * D);
      const uint64_t s_gu_slice = static_cast<uint64_t>(sI * sD_gu) * s_elem_gu;
      const uint64_t w_dn_slice = static_cast<uint64_t>(D * I);
      const uint64_t s_dn_slice = static_cast<uint64_t>(sD_dn * sI_dn) * s_elem_dn;

      auto set_slice = [](PendingProj& p, const TensorMeta* wm, const TensorMeta* sm,
                          uint64_t w_off, uint64_t w_nb, int64_t w0, int64_t w1,
                          uint64_t s_off, uint64_t s_nb, int64_t s0, int64_t s1) {
        p = {wm, sm, nullptr, nullptr, true, w_off, w_nb, w0, w1, s_off, s_nb, s0, s1};
      };
      for (int64_t e = 0; e < E; ++e) {
        const auto eu = static_cast<uint64_t>(e);
        auto& pe = pending[expert_key(layer_id, static_cast<uint32_t>(e))];
        pe.layer_id = layer_id;
        pe.expert_id = static_cast<uint32_t>(e);
        const uint64_t gw_off = sl.gu_w->file_offset + eu * (2u * w_gu_slice);
        const uint64_t gs_off = sl.gu_s->file_offset + eu * (2u * s_gu_slice);
        set_slice(pe.gate, sl.gu_w, sl.gu_s, gw_off, w_gu_slice, I, D, gs_off, s_gu_slice, sI, sD_gu);
        set_slice(pe.up, sl.gu_w, sl.gu_s, gw_off + w_gu_slice, w_gu_slice, I, D, gs_off + s_gu_slice, s_gu_slice, sI, sD_gu);
        set_slice(pe.down, sl.dn_w, sl.dn_s, sl.dn_w->file_offset + eu * w_dn_slice, w_dn_slice, D, I,
                  sl.dn_s->file_offset + eu * s_dn_slice, s_dn_slice, sD_dn, sI_dn);
      }
    }
  }

  if (pending.empty()) {
    return LOOM_OK;
  }

  struct CopyOp {
    uint32_t shard_id = 0;
    uint64_t src_file_offset = 0;
    uint64_t dst_slab_offset = 0;
    uint64_t nbytes = 0;
    size_t scalar_expert_idx = 0;
    uint8_t scalar_proj_idx = 0;  /* 0=gate, 1=up, 2=down */
    uint8_t scalar_kind = 0;      /* 0=slab tensor, 1=weight_scale_2, 2=input_scale */
    SafetensorDType expand_to_f32_dtype = SafetensorDType::kUnknown;
  };
  std::vector<CopyOp> copy_ops;
  copy_ops.reserve(pending.size() * 12);

  uint64_t cursor = 0;
  uint64_t max_slot_bytes = 0;
  packed_experts_.reserve(pending.size());
  expert_l3_sources_.reserve(pending.size());

  auto plan_proj = [&](size_t expert_idx, uint8_t proj_idx, uint64_t slot_start, const PendingProj& src,
                       PackedProjView& dst, ExpertProjL3& dst_l3) -> LoomStatus {
    if (!src.weight && !src.weight_scale) {
      if (src.weight_scale_2 || src.input_scale) {
        last_error_ = "Incomplete expert projection (orphaned scalar scale without weight/weight_scale)";
        return LOOM_ERR_IO;
      }
      dst.present = false;
      dst_l3.present = false;
      return LOOM_OK;
    }
    if (!src.weight || !src.weight_scale) {
      last_error_ = "Incomplete expert projection (missing weight or weight_scale)";
      return LOOM_ERR_IO;
    }
    const bool is_nvfp4 = (src.weight->dtype == SafetensorDType::kU8 &&
                           src.weight_scale->dtype == SafetensorDType::kF8_E4M3);
    const bool is_mxfp4 = ((src.weight->dtype == SafetensorDType::kI8 || src.weight->dtype == SafetensorDType::kU8) &&
                           src.weight_scale->dtype == SafetensorDType::kF8_E8M0);
    const bool is_fp8 = (src.weight->dtype == SafetensorDType::kF8_E4M3 &&
                         (src.weight_scale->dtype == SafetensorDType::kF32 ||
                          src.weight_scale->dtype == SafetensorDType::kBF16 ||
                          src.weight_scale->dtype == SafetensorDType::kF16));
    if (!is_nvfp4 && !is_mxfp4 && !is_fp8) {
      last_error_ = "Unsupported expert dtype (expected NVFP4 U8+E4M3, MXFP4 I8/U8+E8M0, or FP8 E4M3+F32/BF16/F16): " +
                    src.weight->name;
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }

    const uint64_t w_file_off = src.sliced ? src.w_file_offset : src.weight->file_offset;
    const uint64_t w_nbytes = src.sliced ? src.w_nbytes : src.weight->nbytes;
    const uint64_t s_file_off = src.sliced ? src.s_file_offset : src.weight_scale->file_offset;
    const uint64_t s_raw_bytes = src.sliced ? src.s_nbytes : src.weight_scale->nbytes;

    int64_t out_n = 0;
    int64_t in_k = 0;
    int32_t scale_bm = 1;
    int32_t scale_bk = 16;
    uint64_t s_slab_bytes = s_raw_bytes;
    SafetensorDType expand_dt = SafetensorDType::kUnknown;
    ExpertQuantFormat qfmt = ExpertQuantFormat::kNvfp4;

    if (is_fp8) {
      int64_t s_n = 1;
      int64_t s_k = 1;
      if (src.sliced) {
        out_n = src.w_shape0;
        in_k = src.w_shape1;
        s_n = src.s_shape0;
        s_k = src.s_shape1;
      } else {
        if (src.weight->shape.size() != 2) {
          last_error_ = "Expected 2D weight tensor for FP8 expert projection: " + src.weight->name;
          return LOOM_ERR_IO;
        }
        out_n = src.weight->shape[0];
        in_k = src.weight->shape[1];
        if (src.weight_scale->shape.empty()) {
          s_n = 1; s_k = 1;
        } else if (src.weight_scale->shape.size() == 1) {
          if (src.weight_scale->shape[0] == 1) { s_n = 1; s_k = 1; }
          else if (src.weight_scale->shape[0] == out_n) { s_n = out_n; s_k = 1; }
          else {
            last_error_ = "Unsupported 1D FP8 scale shape for " + src.weight->name;
            return LOOM_ERR_IO;
          }
        } else if (src.weight_scale->shape.size() == 2) {
          s_n = src.weight_scale->shape[0];
          s_k = src.weight_scale->shape[1];
        } else {
          last_error_ = "Expected <=2D FP8 scale tensor for " + src.weight->name;
          return LOOM_ERR_IO;
        }
      }
      if (out_n <= 0 || in_k <= 0 || s_n <= 0 || s_k <= 0 ||
          out_n > std::numeric_limits<int32_t>::max() || in_k > std::numeric_limits<int32_t>::max() ||
          (out_n & 15) != 0 || (in_k & 15) != 0) {
        last_error_ = "Invalid FP8 expert dimensions for " + src.weight->name;
        return LOOM_ERR_IO;
      }
      const int64_t bm = (out_n + s_n - 1) / s_n;
      const int64_t bk = (in_k + s_k - 1) / s_k;
      if ((out_n + bm - 1) / bm != s_n || (in_k + bk - 1) / bk != s_k || bk < 16 || (bk & 15) != 0) {
        last_error_ = "Mismatched FP8 block scale dimensions for " + src.weight->name;
        return LOOM_ERR_IO;
      }
      scale_bm = static_cast<int32_t>(bm);
      scale_bk = static_cast<int32_t>(bk);
      qfmt = ExpertQuantFormat::kFp8Block;
      s_slab_bytes = static_cast<uint64_t>(s_n * s_k) * sizeof(float);
      if (src.weight_scale->dtype == SafetensorDType::kBF16 || src.weight_scale->dtype == SafetensorDType::kF16) {
        expand_dt = src.weight_scale->dtype;
      }
    } else {
      if (src.weight->shape.size() != 2 || src.weight_scale->shape.size() != 2) {
        last_error_ = "Expected 2D tensors for FP4 expert projection: " + src.weight->name;
        return LOOM_ERR_IO;
      }
      out_n = src.weight->shape[0];
      const int64_t packed_k = src.weight->shape[1];
      if (out_n <= 0 || packed_k <= 0 ||
          out_n > std::numeric_limits<int32_t>::max() ||
          packed_k > std::numeric_limits<int32_t>::max() / 2) {
        last_error_ = "Invalid FP4 weight dimensions for " + src.weight->name;
        return LOOM_ERR_IO;
      }
      in_k = packed_k * 2;
      const int64_t group_sz = is_mxfp4 ? 32 : 16;
      if ((in_k % group_sz) != 0 ||
          src.weight_scale->shape[0] != out_n || src.weight_scale->shape[1] != (in_k / group_sz)) {
        last_error_ = "Mismatched FP4 weight/scale shapes for " + src.weight->name;
        return LOOM_ERR_IO;
      }
      scale_bm = 1;
      scale_bk = static_cast<int32_t>(group_sz);
      qfmt = is_mxfp4 ? ExpertQuantFormat::kMxfp4 : ExpertQuantFormat::kNvfp4;
    }

    dst.present = true;
    dst.out_features = static_cast<int32_t>(out_n);
    dst.in_features = static_cast<int32_t>(in_k);
    dst.scale_block_m = scale_bm;
    dst.scale_block_k = scale_bk;
    dst.quant_format = qfmt;
    dst_l3.present = true;
    dst_l3.out_features = static_cast<int32_t>(out_n);
    dst_l3.in_features = static_cast<int32_t>(in_k);
    dst_l3.scale_block_m = scale_bm;
    dst_l3.scale_block_k = scale_bk;
    dst_l3.raw_scale_dtype = src.weight_scale->dtype;
    dst_l3.quant_format = qfmt;

    cursor = align_up(cursor, kExpertAlign);
    dst.weight_offset = cursor;
    dst.weight_bytes = w_nbytes;
    dst_l3.w_shard_id = src.weight->shard_id;
    dst_l3.w_file_offset = w_file_off;
    dst_l3.w_bytes = w_nbytes;
    dst_l3.rel_weight_offset = cursor - slot_start;
    copy_ops.push_back({src.weight->shard_id, w_file_off, dst.weight_offset,
                        dst.weight_bytes, 0, 0, 0, SafetensorDType::kUnknown});
    cursor += dst.weight_bytes;

    cursor = align_up(cursor, kExpertAlign);
    dst.scale_offset = cursor;
    dst.scale_bytes = s_slab_bytes;
    dst_l3.s_shard_id = src.weight_scale->shard_id;
    dst_l3.s_file_offset = s_file_off;
    dst_l3.s_bytes = s_raw_bytes;
    dst_l3.s_slab_bytes = s_slab_bytes;
    dst_l3.rel_scale_offset = cursor - slot_start;
    copy_ops.push_back({src.weight_scale->shard_id, s_file_off, dst.scale_offset,
                        s_raw_bytes, 0, 0, 0, expand_dt});
    cursor += dst.scale_bytes;

    if (src.weight_scale_2) {
      if (src.weight_scale_2->dtype != SafetensorDType::kF32 || src.weight_scale_2->nbytes != 4) {
        last_error_ = "Invalid weight_scale_2 scalar for " + src.weight_scale_2->name;
        return LOOM_ERR_IO;
      }
      copy_ops.push_back({src.weight_scale_2->shard_id, src.weight_scale_2->file_offset, 0, 4,
                          expert_idx, proj_idx, 1, SafetensorDType::kUnknown});
    }
    if (src.input_scale) {
      if (src.input_scale->dtype != SafetensorDType::kF32 || src.input_scale->nbytes != 4) {
        last_error_ = "Invalid input_scale scalar for " + src.input_scale->name;
        return LOOM_ERR_IO;
      }
      copy_ops.push_back({src.input_scale->shard_id, src.input_scale->file_offset, 0, 4,
                          expert_idx, proj_idx, 2, SafetensorDType::kUnknown});
    }
    return LOOM_OK;
  };

  for (const auto& [key, pe] : pending) {
    cursor = align_up(cursor, kExpertAlign);
    /* Never let a PackedExpertSlot straddle a 2 GiB cudaHostRegister chunk boundary (WSL2 WDDM requirement). */
    auto proj_span = [](const PendingProj& p) -> uint64_t {
      uint64_t s = 0;
      const uint64_t wb = p.sliced ? p.w_nbytes : (p.weight ? p.weight->nbytes : 0u);
      uint64_t sb = p.sliced ? p.s_nbytes : (p.weight_scale ? p.weight_scale->nbytes : 0u);
      if (p.weight && p.weight->dtype == SafetensorDType::kF8_E4M3 && p.weight_scale &&
          (p.weight_scale->dtype == SafetensorDType::kBF16 || p.weight_scale->dtype == SafetensorDType::kF16)) {
        sb *= 2u;
      }
      if (wb > 0) s = align_up(s + wb, kExpertAlign);
      if (sb > 0) s = align_up(s + sb, kExpertAlign);
      return s;
    };
    const uint64_t est_span = proj_span(pe.gate) + proj_span(pe.up) + proj_span(pe.down);
    if (est_span > 0 && est_span <= kPinChunkBytes) {
      const uint64_t next_chunk = (cursor / kPinChunkBytes + 1ULL) * kPinChunkBytes;
      if (cursor + est_span > next_chunk) {
        cursor = next_chunk;
      }
    }

    const size_t expert_idx = packed_experts_.size();
    PackedExpertSlot slot{};
    slot.layer_id = pe.layer_id;
    slot.expert_id = pe.expert_id;
    slot.slab_offset = cursor;

    ExpertL3Source l3src{};
    l3src.layer_id = pe.layer_id;
    l3src.expert_id = pe.expert_id;

    LoomStatus st = plan_proj(expert_idx, 0, slot.slab_offset, pe.gate, slot.gate_proj, l3src.gate_proj);
    if (st != LOOM_OK) return st;
    st = plan_proj(expert_idx, 1, slot.slab_offset, pe.up, slot.up_proj, l3src.up_proj);
    if (st != LOOM_OK) return st;
    st = plan_proj(expert_idx, 2, slot.slab_offset, pe.down, slot.down_proj, l3src.down_proj);
    if (st != LOOM_OK) return st;

    cursor = align_up(cursor, kExpertAlign);
    slot.total_bytes = cursor - slot.slab_offset;
    slot.quant_format = slot.gate_proj.present ? slot.gate_proj.quant_format : ExpertQuantFormat::kNvfp4;
    l3src.total_bytes = slot.total_bytes;
    l3src.quant_format = slot.quant_format;
    stats_.expert_quant_format = slot.quant_format;
    if (slot.total_bytes > max_slot_bytes) max_slot_bytes = slot.total_bytes;

    expert_lookup_[key] = expert_idx;
    packed_experts_.push_back(slot);
    expert_l3_lookup_[key] = expert_idx;
    expert_l3_sources_.push_back(l3src);
  }

  expert_slab_bytes_ = cursor;
  if (expert_slab_bytes_ == 0) {
    return LOOM_OK;
  }

  const uint64_t alloc_bytes = align_up(expert_slab_bytes_, kHugePageSize);
  const bool use_l3_tiered = (opts.expert_ram_budget_bytes > 0 && alloc_bytes > opts.expert_ram_budget_bytes);

  if (!use_l3_tiered) {
    if (!opts.allow_partial_pinning && opts.pinned_budget_bytes > 0 && alloc_bytes > opts.pinned_budget_bytes) {
      last_error_ = "NVFP4 expert slab (" + std::to_string(alloc_bytes) +
                    " bytes) exceeds pinned_budget_bytes (" + std::to_string(opts.pinned_budget_bytes) + ")";
      return LOOM_ERR_OOM_HOST;
    }

    expert_slab_ = loom::pal::alloc_hugepages_2mb(static_cast<size_t>(alloc_bytes));
    if (!expert_slab_) {
      last_error_ = "Failed to allocate 2MB HugePage slab (" + std::to_string(alloc_bytes) + " bytes)";
      return LOOM_ERR_OOM_HOST;
    }
    expert_slab_alloc_bytes_ = alloc_bytes;
  } else {
    /* HorizonVM 3-Tier L2+L3 O_DIRECT Mode: read ONLY tiny F32 scalars (~492 KiB total); defer bulk weights to L3! */
    std::vector<CopyOp> scalar_ops;
    scalar_ops.reserve(pending.size() * 6);
    for (const auto& op : copy_ops) {
      if (op.scalar_kind != 0) scalar_ops.push_back(op);
    }
    copy_ops.swap(scalar_ops);
    expert_slab_bytes_ = 0;
    expert_slab_alloc_bytes_ = 0;
  }

  /* Sort copy operations by (shard_id, src_file_offset) for strictly sequential NVMe reads. */
  std::sort(copy_ops.begin(), copy_ops.end(), [](const CopyOp& a, const CopyOp& b) {
    if (a.shard_id != b.shard_id) return a.shard_id < b.shard_id;
    return a.src_file_offset < b.src_file_offset;
  });

  /* Partition sorted copy_ops into per-shard sequential batches (~16 MiB or <=64 ops each) for parallel pread(). */
  struct OpBatch {
    uint32_t shard_id = 0;
    size_t begin = 0;
    size_t end = 0;
  };
  constexpr uint64_t kBatchTargetBytes = 16ULL * 1024 * 1024;
  constexpr size_t kBatchMaxOps = 64;

  std::vector<OpBatch> batches;
  auto shard_remaining = std::make_unique<std::atomic<uint32_t>[]>(shards_.size());
  for (size_t s = 0; s < shards_.size(); ++s) {
    shard_remaining[s].store(0, std::memory_order_relaxed);
  }

  size_t op_i = 0;
  while (op_i < copy_ops.size()) {
    const uint32_t sid = copy_ops[op_i].shard_id;
    const size_t b_start = op_i;
    uint64_t b_bytes = 0;
    while (op_i < copy_ops.size() && copy_ops[op_i].shard_id == sid &&
           (op_i == b_start || (b_bytes < kBatchTargetBytes && (op_i - b_start) < kBatchMaxOps))) {
      b_bytes += copy_ops[op_i].nbytes;
      ++op_i;
    }
    batches.push_back({sid, b_start, op_i});
    shard_remaining[sid].fetch_add(1, std::memory_order_relaxed);
  }

  size_t num_workers = static_cast<size_t>(runtime::current_tuning_config().loader_threads);
  num_workers = std::min<size_t>(num_workers, std::max<size_t>(1, batches.size()));

  auto* dst_base = static_cast<uint8_t*>(expert_slab_);
  std::atomic<size_t> next_batch{0};
  std::atomic<bool> io_failed{false};
  std::mutex err_mu;
  std::string worker_err;

  auto run_worker = [&]() {
    while (!io_failed.load(std::memory_order_relaxed)) {
      const size_t bi = next_batch.fetch_add(1, std::memory_order_relaxed);
      if (bi >= batches.size()) break;
      const OpBatch& batch = batches[bi];
      const ShardFile& shard = shards_[batch.shard_id];
      const loom::pal::FileHandle fd = shard.mmap.fd;
      const auto* mmap_base = static_cast<const uint8_t*>(shard.mmap.ptr);

      for (size_t idx = batch.begin; idx < batch.end; ++idx) {
        const CopyOp& op = copy_ops[idx];
        if (op.scalar_kind == 0) {
          uint8_t* dst = dst_base + op.dst_slab_offset;
          if (loom::pal::is_valid_file(fd)) {
            if (!loom::pal::pread_exact(fd, dst, static_cast<size_t>(op.nbytes), op.src_file_offset)) {
              io_failed.store(true, std::memory_order_relaxed);
              std::lock_guard<std::mutex> lk(err_mu);
              if (worker_err.empty()) {
                worker_err = "pread() failed while packing expert from shard " + shard.filename;
              }
              return;
            }
          } else if (mmap_base) {
            std::memcpy(dst, mmap_base + op.src_file_offset, static_cast<size_t>(op.nbytes));
          }
          if (op.expand_to_f32_dtype == SafetensorDType::kBF16 ||
              op.expand_to_f32_dtype == SafetensorDType::kF16) {
            expand_16bit_scales_to_f32_inplace(dst, op.nbytes, op.expand_to_f32_dtype);
          }
        } else {
          uint8_t raw4[4] = {0, 0, 0, 0};
          if (loom::pal::is_valid_file(fd)) {
            if (!loom::pal::pread_exact(fd, raw4, 4, op.src_file_offset)) {
              io_failed.store(true, std::memory_order_relaxed);
              std::lock_guard<std::mutex> lk(err_mu);
              if (worker_err.empty()) {
                worker_err = "pread() failed while reading NVFP4 scalar from shard " + shard.filename;
              }
              return;
            }
          } else if (mmap_base) {
            std::memcpy(raw4, mmap_base + op.src_file_offset, 4);
          }
          const float val = read_le_f32(raw4);
          PackedExpertSlot& slot = packed_experts_[op.scalar_expert_idx];
          PackedProjView* pv = (op.scalar_proj_idx == 0)
                                   ? &slot.gate_proj
                                   : ((op.scalar_proj_idx == 1) ? &slot.up_proj : &slot.down_proj);
          if (op.scalar_kind == 1) pv->weight_scale_2 = val;
          else pv->input_scale = val;

          ExpertL3Source& l3s = expert_l3_sources_[op.scalar_expert_idx];
          ExpertProjL3* l3p = (op.scalar_proj_idx == 0)
                                  ? &l3s.gate_proj
                                  : ((op.scalar_proj_idx == 1) ? &l3s.up_proj : &l3s.down_proj);
          if (op.scalar_kind == 1) l3p->weight_scale_2 = val;
          else l3p->input_scale = val;
        }
      }

      /* Evict clean file page cache of finished shard immediately to avoid 2x RAM pressure on WSL2. */
      if (shard_remaining[batch.shard_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (!shard.is_engram_shard) {
          loom::pal::advise_dontneed_file(shard.mmap);
        }
      }
    }
  };

  if (num_workers <= 1) {
    run_worker();
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_workers);
    for (size_t t = 0; t < num_workers; ++t) {
      threads.emplace_back(run_worker);
    }
    for (auto& th : threads) th.join();
  }

  if (io_failed.load(std::memory_order_relaxed)) {
    last_error_ = worker_err.empty() ? "Parallel pread() failed during NVFP4 expert packing" : worker_err;
    return LOOM_ERR_IO;
  }

  /* Release pure-expert shards after packing to keep OS page cache / VMA footprint minimal. */
  if (use_l3_tiered) {
    /* Open O_DIRECT fds for all expert-containing shards and release pure-expert VMAs while keeping fds open! */
    std::vector<uint8_t> shard_has_expert(shards_.size(), 0u);
    for (const auto& s : expert_l3_sources_) {
      if (s.gate_proj.present) {
        shard_has_expert[s.gate_proj.w_shard_id] = 1u;
        shard_has_expert[s.gate_proj.s_shard_id] = 1u;
      }
      if (s.up_proj.present) {
        shard_has_expert[s.up_proj.w_shard_id] = 1u;
        shard_has_expert[s.up_proj.s_shard_id] = 1u;
      }
      if (s.down_proj.present) {
        shard_has_expert[s.down_proj.w_shard_id] = 1u;
        shard_has_expert[s.down_proj.s_shard_id] = 1u;
      }
    }
    for (size_t sid = 0; sid < shards_.size(); ++sid) {
      if (shard_has_expert[sid]) {
        shards_[sid].direct_fd = loom::pal::open_readonly_direct(shards_[sid].full_path);
      }
      if (!shards_[sid].is_engram_shard && !shards_[sid].has_non_packed_tensors) {
        loom::pal::munmap_keep_fd(shards_[sid].mmap);
      }
    }
    packed_experts_.clear();
    expert_lookup_.clear();
    stats_.experts_l3_tiered = true;
    stats_.l3_tiered_experts_count = expert_l3_sources_.size();
    stats_.l3_expert_slot_bytes = max_slot_bytes;
    stats_.packed_experts_count = 0;
    stats_.expert_slab_bytes = 0;
    stats_.expert_slab_allocated_bytes = 0;
    stats_.expert_slab_pinned_bytes = 0;
    stats_.expert_slab_cuda_pinned = false;
    stats_.expert_slab_fully_pinned = false;
    stats_.anon_hugepages_bytes_after = loom::pal::probe_anon_hugepages_bytes();
    return LOOM_OK;
  }

  if (opts.release_expert_only_shards) {
    for (auto& shard : shards_) {
      if (!shard.is_engram_shard && !shard.has_non_packed_tensors) {
        loom::pal::munmap_readonly(shard.mmap);
      }
    }
  }

  /*
   * Register the 2MB-HugePage slab in 2 GiB chunks so WSL2 WDDM pinned-memory caps degrade
   * gracefully (retaining all pinned hot chunks) rather than failing all-or-nothing to 0 pinned bytes.
   */
  if (opts.pin_for_cuda) {
    uint64_t pin_limit = expert_slab_alloc_bytes_;
    if (opts.pinned_budget_bytes > 0) {
      const uint64_t aligned_budget = opts.pinned_budget_bytes & ~(kHugePageSize - 1ULL);
      pin_limit = std::min(pin_limit, aligned_budget);
    }

    uint64_t pinned_off = 0;
    /* On Unified Memory (Apple Silicon Metal UMA), register the entire slab as ONE contiguous
     * zero-copy GPU buffer so all experts across all layers share a single MTLBuffer handle! */
    if (loom_device_is_unified_memory() != 0 && pin_limit > kPinChunkBytes) {
      if (loom_cuda_host_register(expert_slab_, static_cast<size_t>(pin_limit)) == 0) {
        pinned_chunks_.emplace_back(expert_slab_, pin_limit);
        pinned_off = pin_limit;
      }
    }
    while (pinned_off < pin_limit) {
      const uint64_t chunk = std::min(kPinChunkBytes, pin_limit - pinned_off);
      void* chunk_ptr = static_cast<uint8_t*>(expert_slab_) + pinned_off;
      int32_t rc = loom_cuda_host_register(chunk_ptr, static_cast<size_t>(chunk));
      if (rc != 0) {
        break;
      }
      pinned_chunks_.emplace_back(chunk_ptr, chunk);
      pinned_off += chunk;
    }
    expert_slab_pinned_bytes_ = pinned_off;
    expert_slab_pinned_ = (expert_slab_pinned_bytes_ > 0);
  }

  stats_.packed_experts_count = packed_experts_.size();
  stats_.expert_slab_bytes = expert_slab_bytes_;
  stats_.expert_slab_allocated_bytes = expert_slab_alloc_bytes_;
  stats_.expert_slab_pinned_bytes = expert_slab_pinned_bytes_;
  stats_.expert_slab_cuda_pinned = expert_slab_pinned_;
  stats_.expert_slab_fully_pinned = (expert_slab_pinned_bytes_ == expert_slab_alloc_bytes_ &&
                                     expert_slab_alloc_bytes_ > 0);
  stats_.anon_hugepages_bytes_after = loom::pal::probe_anon_hugepages_bytes();
  return LOOM_OK;
}

LoomStatus SafetensorsLoader::load_directory(const std::string& model_dir, const LoaderOptions& opts) {
  reset();
  auto fail_preserving_error = [&](LoomStatus st, std::string msg = {}) -> LoomStatus {
    if (!msg.empty()) last_error_ = std::move(msg);
    std::string err = last_error_;
    reset();
    last_error_ = std::move(err);
    return st;
  };

  if (model_dir.empty()) {
    return fail_preserving_error(LOOM_ERR_INVALID_ARG, "Empty model_dir");
  }

  const uint64_t t0_ns = loom::pal::monotonic_ns();
  namespace fs = std::filesystem;

  fs::path dir(model_dir);
  if (!fs::exists(dir) || !fs::is_directory(dir)) {
    return fail_preserving_error(LOOM_ERR_IO, "Model directory does not exist: " + model_dir);
  }

  fs::path index_path = dir / "model.safetensors.index.json";
  fs::path single_path = dir / "model.safetensors";

  if (fs::exists(index_path)) {
    std::vector<std::pair<std::string, std::string>> weight_map;
    LoomStatus st = parse_index_json(index_path.string(), opts, weight_map);
    if (st != LOOM_OK) {
      return fail_preserving_error(st);
    }

    /* Deduplicate active shards and pre-classify Engram shards so mmap uses MADV_RANDOM from byte 0. */
    std::unordered_map<std::string, uint32_t> shard_name_to_id;
    std::unordered_map<std::string, uint32_t> allowed_tensors;
    allowed_tensors.reserve(weight_map.size());

    for (const auto& [tname, sname] : weight_map) {
      auto [it, inserted] = shard_name_to_id.emplace(sname, static_cast<uint32_t>(shards_.size()));
      if (inserted) {
        ShardFile sf{};
        sf.id = it->second;
        sf.filename = sname;
        sf.full_path = (dir / sname).string();
        shards_.push_back(std::move(sf));
      }
      uint32_t sid = it->second;
      if (is_engram_embedding_tensor(tname)) {
        shards_[sid].is_engram_shard = true;
      }
      auto [tit, tinserted] = allowed_tensors.emplace(tname, sid);
      if (!tinserted) {
        return fail_preserving_error(LOOM_ERR_IO,
                                     "Duplicate tensor key in model.safetensors.index.json: " + tname);
      }
    }

    tensors_.reserve(allowed_tensors.size());

    for (auto& shard : shards_) {
      if (!loom::pal::mmap_readonly(shard.full_path, /*random_access=*/shard.is_engram_shard, shard.mmap)) {
        return fail_preserving_error(LOOM_ERR_IO, "Failed to mmap shard file: " + shard.full_path);
      }
      ++stats_.total_shards_opened;
      st = parse_shard_header(shard, opts, &allowed_tensors);
      if (st != LOOM_OK) {
        return fail_preserving_error(st);
      }
    }

    /* Verify every non-skipped tensor listed in index.json was actually present in its shard header. */
    if (tensors_.size() != allowed_tensors.size()) {
      for (const auto& [tname, sid] : allowed_tensors) {
        if (tensors_.find(tname) == tensors_.end()) {
          return fail_preserving_error(LOOM_ERR_IO, "Tensor listed in index.json missing from shard " +
                                                        shards_[sid].filename + ": " + tname);
        }
      }
    }
  } else if (fs::exists(single_path)) {
    ShardFile sf{};
    sf.id = 0;
    sf.filename = "model.safetensors";
    sf.full_path = single_path.string();
    if (!loom::pal::mmap_readonly(sf.full_path, /*random_access=*/false, sf.mmap)) {
      return fail_preserving_error(LOOM_ERR_IO, "Failed to mmap model.safetensors: " + sf.full_path);
    }
    shards_.push_back(std::move(sf));
    stats_.total_shards_opened = 1;

    LoomStatus st = parse_shard_header(shards_[0], opts, nullptr);
    if (st != LOOM_OK) {
      return fail_preserving_error(st);
    }
    if (shards_[0].is_engram_shard) {
      loom::pal::advise_random(shards_[0].mmap);
    }
  } else {
    return fail_preserving_error(
        LOOM_ERR_IO, "Neither model.safetensors.index.json nor model.safetensors found in " + model_dir);
  }

  stats_.active_tensors = tensors_.size();

  LoomStatus st = build_engram_views();
  if (st != LOOM_OK) {
    return fail_preserving_error(st);
  }

  if (opts.pack_nvfp4_experts) {
    st = pack_routed_experts(opts);
    if (st != LOOM_OK) {
      return fail_preserving_error(st);
    }
  }

  const uint64_t t1_ns = loom::pal::monotonic_ns();
  stats_.load_time_ms = static_cast<double>(t1_ns - t0_ns) / 1e6;
  return LOOM_OK;
}

const TensorMeta* SafetensorsLoader::find_tensor(const std::string& name) const {
  auto it = tensors_.find(name);
  return it != tensors_.end() ? &it->second : nullptr;
}

const void* SafetensorsLoader::tensor_mmap_ptr(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) return nullptr;
  const ShardFile& shard = shards_[it->second.shard_id];
  if (!shard.mmap.ptr) return nullptr;
  return static_cast<const uint8_t*>(shard.mmap.ptr) + it->second.file_offset;
}

const EngramShardView* SafetensorsLoader::find_engram_layer(uint32_t layer_id) const {
  for (const auto& view : engram_shards_) {
    if (view.layer_id == layer_id) return &view;
  }
  return nullptr;
}

const PackedExpertSlot* SafetensorsLoader::find_packed_expert(uint32_t layer_id, uint32_t expert_id) const {
  auto it = expert_lookup_.find(expert_key(layer_id, expert_id));
  if (it == expert_lookup_.end()) return nullptr;
  return &packed_experts_[it->second];
}

const ExpertL3Source* SafetensorsLoader::find_expert_l3_source(uint32_t layer_id, uint32_t expert_id) const {
  auto it = expert_l3_lookup_.find(expert_key(layer_id, expert_id));
  if (it == expert_l3_lookup_.end()) return nullptr;
  return &expert_l3_sources_[it->second];
}

}  // namespace loom::blocks
