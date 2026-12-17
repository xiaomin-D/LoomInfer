#include "memory/cache_paths.hpp"

#include "memory/pal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace loom::memory {

namespace {

/* Compact pure C++20 FIPS 180-4 SHA-256 for deterministic model cache keys. */
class Sha256 {
 public:
  void update(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    while (len > 0) {
      const size_t take = std::min<size_t>(64u - buf_len_, len);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64u) {
        compress(buf_);
        buf_len_ = 0u;
      }
    }
  }

  std::array<uint8_t, 32> finalize() {
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56u) {
      while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
      compress(buf_);
      buf_len_ = 0u;
    }
    while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
    }
    compress(buf_);
    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 8; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
      out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
      out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
      out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) | (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) | static_cast<uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf_[64] = {};
  size_t buf_len_ = 0u;
  uint64_t total_bits_ = 0ULL;
};

bool hash_file_sample(Sha256& hasher, const std::string& path, const char* tag) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamoff sz_off = ifs.tellg();
  if (sz_off < 0) return false;
  const uint64_t sz = static_cast<uint64_t>(sz_off);
  hasher.update(tag, std::strlen(tag));
  hasher.update(&sz, sizeof(sz));

  constexpr uint64_t kMaxFull = 256ULL * 1024ULL;
  constexpr uint64_t kEdge = 64ULL * 1024ULL;
  std::vector<char> buf;
  if (sz <= kMaxFull) {
    buf.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && ifs.read(buf.data(), static_cast<std::streamsize>(sz))) {
      hasher.update(buf.data(), buf.size());
    }
  } else {
    buf.resize(static_cast<size_t>(kEdge));
    ifs.seekg(0, std::ios::beg);
    if (ifs.read(buf.data(), static_cast<std::streamsize>(kEdge))) {
      hasher.update(buf.data(), buf.size());
    }
    ifs.seekg(static_cast<std::streamoff>(sz - kEdge), std::ios::beg);
    if (ifs.read(buf.data(), static_cast<std::streamsize>(kEdge))) {
      hasher.update(buf.data(), buf.size());
    }
  }
  return true;
}

}  // namespace

std::string loom_cache_root() {
  if (std::string c = runtime::current_tuning_config().cache_dir; !c.empty()) {
    return c;
  }
  if (const char* xdg = runtime::env_raw("XDG_CACHE_HOME"); xdg != nullptr) {
    return std::string(xdg) + "/loominfer";
  }
  if (const char* home = runtime::env_raw("HOME"); home != nullptr) {
    return std::string(home) + "/.cache/loominfer";
  }
  /* Never fall back silently to shared /tmp when user cache roots are unset. */
  return {};
}

std::string compute_model_cache_hash(const std::string& model_dir) {
  Sha256 h;
  const bool got_cfg = hash_file_sample(h, model_dir + "/config.json", "cfg:");
  const bool got_tok = hash_file_sample(h, model_dir + "/tokenizer.json", "tok:");
  if (!got_cfg && !got_tok) {
    std::error_code ec;
    auto p = std::filesystem::weakly_canonical(std::filesystem::path(model_dir), ec);
    const std::string s = ec ? model_dir : p.string();
    h.update("path:", 5);
    h.update(s.data(), s.size());
  }
  const auto digest = h.finalize();
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(16u, '0');
  for (size_t i = 0; i < 8u; ++i) {
    out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xFu];
    out[i * 2 + 1] = kHex[digest[i] & 0xFu];
  }
  return out;
}

std::string engram_cache_path(const std::string& model_dir) {
  const std::string root = loom_cache_root();
  if (root.empty()) return {};
  return root + "/engram/" + compute_model_cache_hash(model_dir) + ".bin";
}

std::string hotset_cache_path(const std::string& model_dir) {
  const std::string root = loom_cache_root();
  if (root.empty()) return {};
  return root + "/hotset/" + compute_model_cache_hash(model_dir) + ".bin";
}

bool ensure_cache_parent_dir(const std::string& path) {
  if (path.empty()) return false;
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    const auto parent = p.parent_path();
    const bool existed = std::filesystem::exists(parent, ec);
    ec.clear();
    std::filesystem::create_directories(parent, ec);
    if (ec) return false;
    if (!existed) {
      pal::set_dir_mode_private(parent.string());
    }
    return true;
  }
  return true;
}

bool atomic_write_cache_file(const std::string& path, const void* data, size_t nbytes) {
  if (path.empty() || !ensure_cache_parent_dir(path)) return false;
  static std::atomic<uint64_t> s_tmp_seq{0};
  const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
  const std::string tmp_path =
      path + ".tmp." + std::to_string(pal::current_pid()) + "." + std::to_string(seq);
  pal::FileHandle fd = pal::open_readwrite(tmp_path, /*truncate=*/true);
  if (!pal::is_valid_file(fd)) return false;
  const bool ok = (nbytes == 0u) || pal::pwrite_exact(fd, data, nbytes, 0ULL);
  if (ok) pal::sync_file(fd);
  pal::close_file(fd);
  if (!ok) {
    (void)std::remove(tmp_path.c_str());
    return false;
  }
  if (!pal::rename_replace(tmp_path, path)) {
    (void)std::remove(tmp_path.c_str());
    return false;
  }
  return true;
}

}  // namespace loom::memory
