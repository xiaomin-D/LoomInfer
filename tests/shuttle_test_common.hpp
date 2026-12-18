#ifndef LOOM_TESTS_SHUTTLE_TEST_COMMON_HPP
#define LOOM_TESTS_SHUTTLE_TEST_COMMON_HPP

#include "engram/engram_hash.hpp"
#include "engram/engram_prefetcher.hpp"
#include "engram/engram_row_cache.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom_device_ops.h"
#include "memory/cache_paths.hpp"
#include "memory/expert_cache.hpp"
#include "memory/hisparse_kv.hpp"
#include "memory/pal.hpp"
#include "memory/radix_cache.hpp"
#include "memory/shuttle/hotset_store.hpp"
#include "memory/shuttle_pager.hpp"
#include "speculative/tier_spec_controller.hpp"

#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#define CHECK(cond)                                                                                   \
  do {                                                                                                \
    if (!(cond)) {                                                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond);        \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

namespace loom_test_shuttle {

inline void write_synthetic_moe_safetensors(const std::string& dir, uint32_t num_layers, uint32_t num_experts,
                                            int32_t hidden_dim, int32_t inter_dim) {
  std::filesystem::create_directories(dir);
  struct TSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
  };
  std::vector<TSpec> specs;

  auto add_proj = [&](uint32_t l, uint32_t e, const char* pname, int32_t out_n, int32_t in_k, uint32_t seed) {
    const std::string base = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + pname;
    const size_t w_b = static_cast<size_t>(out_n) * static_cast<size_t>(in_k / 2);
    const size_t s_b = static_cast<size_t>(out_n) * static_cast<size_t>(in_k / 16);
    std::vector<uint8_t> w(w_b), s(s_b), s2(4), isc(4);
    for (size_t i = 0; i < w_b; ++i) w[i] = static_cast<uint8_t>((seed * 31u + i * 17u) & 0xFFu);
    for (size_t i = 0; i < s_b; ++i) s[i] = static_cast<uint8_t>(0x38u + ((seed + i) & 0x07u));
    float f_s2 = 0.25f + 0.01f * static_cast<float>((seed % 19) + 1);
    float f_in = 1.50f + 0.02f * static_cast<float>((seed % 11) + 1);
    std::memcpy(s2.data(), &f_s2, 4);
    std::memcpy(isc.data(), &f_in, 4);

    specs.push_back({base + ".weight", "U8", {out_n, in_k / 2}, std::move(w)});
    specs.push_back({base + ".weight_scale", "F8_E4M3", {out_n, in_k / 16}, std::move(s)});
    specs.push_back({base + ".weight_scale_2", "F32", {1}, std::move(s2)});
    specs.push_back({base + ".input_scale", "F32", {1}, std::move(isc)});
  };

  for (uint32_t l = 0; l < num_layers; ++l) {
    for (uint32_t e = 0; e < num_experts; ++e) {
      const uint32_t seed = l * 1000u + e * 13u + 1u;
      add_proj(l, e, "gate_proj", inter_dim, hidden_dim, seed);
      add_proj(l, e, "up_proj", inter_dim, hidden_dim, seed + 1);
      add_proj(l, e, "down_proj", hidden_dim, inter_dim, seed + 2);
    }
  }

  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < specs.size(); ++i) {
    if (i > 0) hdr += ",";
    const uint64_t beg = off;
    const uint64_t end = off + specs[i].data.size();
    off = end;
    hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[";
    for (size_t d = 0; d < specs[i].shape.size(); ++d) {
      if (d > 0) hdr += ",";
      hdr += std::to_string(specs[i].shape[d]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(end) + "]}";
  }
  hdr += "}";

  const uint64_t hlen = hdr.size();
  std::ofstream ofs(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
  CHECK(ofs.is_open());
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hdr.data(), static_cast<std::streamsize>(hlen));
  for (const auto& sp : specs) {
    ofs.write(reinterpret_cast<const char*>(sp.data.data()), static_cast<std::streamsize>(sp.data.size()));
  }
  CHECK(ofs.good());
}

}  // namespace loom_test_shuttle

#endif  // LOOM_TESTS_SHUTTLE_TEST_COMMON_HPP
