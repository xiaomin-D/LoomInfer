#ifndef LOOM_RUNTIME_CHECKSUM_HPP
#define LOOM_RUNTIME_CHECKSUM_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace loom::runtime {

/* Table-driven IEEE 802.3 CRC32 (polynomial 0xEDB88320). */
inline const std::array<uint32_t, 256>& crc32_table() noexcept {
  static constexpr auto kTable = []() constexpr {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int b = 0; b < 8; ++b) {
        c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
      }
      t[i] = c;
    }
    return t;
  }();
  return kTable;
}

inline uint32_t crc32_update(uint32_t crc, const void* data, size_t n) noexcept {
  if (!data || n == 0u) return crc;
  const auto& table = crc32_table();
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t c = ~crc;
  for (size_t i = 0; i < n; ++i) {
    c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
  }
  return ~c;
}

inline uint32_t crc32_bytes(const void* data, size_t n) noexcept {
  return crc32_update(0u, data, n);
}

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_CHECKSUM_HPP */
