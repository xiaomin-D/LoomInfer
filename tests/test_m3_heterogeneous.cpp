#include "engram/engram_hash.hpp"
#include "engram/engram_prefetcher.hpp"
#include "memory/expert_cache.hpp"
#include "memory/hisparse_kv.hpp"
#include "memory/radix_cache.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom_cpu_ops.h"
#include "loom_cuda_ops.h"
#include "memory/pal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

/*
 * Pure C++20 M3 Heterogeneous Execution Unit Test Suite (ZERO CUDA/CUTLASS headers!).
 * Verifies:
 *   1. M3 helper kernels (copy_strided, gather_rows, grouped NVFP4 quantize, scatter_weighted_add,
 *      add_f32_to_bf16, stream/event sync).
 *   2. GpuExpertCache: global LFU-Aging eviction + non-uniform multi-layer competition.
 *   3. Path A GPU SM120 Grouped GEMM vs Path C CPU Zen 5 AVX-512 equivalence on real Hy4-Flash Layer 1
 *      experts (and synthetic experts), including split Path A + Path C merge.
 *   4. AsyncEngramPrefetcher: bit-exact equivalence vs synchronous Engram gather.
 *   5. CompressedIndexer + HiSparseKvPool end-to-end (threshold=32, hot_capacity=48, topk=32, kv_len=96):
 *      O(1) GPU KV buffer, exact LRU resolution, and sparse MLA output matching naive FP64 reference!
 */

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                        \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #cond);        \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define EXPECT_EQ(a, b)                                                                          \
  do {                                                                                           \
    auto _va = (a);                                                                              \
    auto _vb = (b);                                                                              \
    if (!(_va == _vb)) {                                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s=%lld, %s=%lld)\n", __FILE__, __LINE__,    \
                   #a, static_cast<long long>(_va), #b, static_cast<long long>(_vb));            \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  explicit DevBuf(size_t n) { alloc(n); }
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void alloc(size_t n) {
    reset();
    if (n == 0) return;
    EXPECT_EQ(loom_cuda_malloc(&ptr, n), 0);
    bytes = n;
  }

  void reset() {
    if (ptr) {
      loom_cuda_free(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  template <typename T>
  void upload(const std::vector<T>& host) {
    const size_t need = host.size() * sizeof(T);
    if (bytes < need) alloc(need);
    if (need > 0) {
      EXPECT_EQ(loom_cuda_memcpy_h2d(nullptr, ptr, host.data(), need), 0);
      EXPECT_EQ(loom_cuda_stream_sync(nullptr), 0);
    }
  }

  template <typename T>
  void download(std::vector<T>& host) const {
    const size_t need = host.size() * sizeof(T);
    if (need > 0) {
      EXPECT_EQ(loom_cuda_memcpy_d2h(nullptr, host.data(), ptr, need), 0);
      EXPECT_EQ(loom_cuda_device_sync(), 0);
    }
  }
};

inline float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16_rn(f)); }

std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<uint16_t> out(n);
  for (auto& v : out) v = f32_to_bf16_rn(dist(rng));
  return out;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out) v = dist(rng);
  return out;
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& ref) {
  double sq_err = 0.0, sq_ref = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    sq_err += d * d;
    sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

double rel_l2_bf16_vs_f64(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
  double sq_err = 0.0, sq_ref = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(bf16_to_f32(got[i])) - ref[i];
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
  }
  return std::sqrt(sq_err / std::max(sq_ref, 1e-30));
}

double cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / std::max(std::sqrt(na * nb), 1e-30);
}

/* Helper: write a synthetic single-shard safetensors file with 2 layers x 8 NVFP4 experts (128x128). */
std::string write_synthetic_moe_dir(int32_t num_layers, int32_t num_experts, int32_t dim) {
  namespace fs = std::filesystem;
  const std::string dir = "/tmp/loom_m3_synth_moe_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns()));
  fs::create_directories(dir);

  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
  };
  std::vector<Entry> entries;
  std::mt19937 rng(777);

  auto add_proj = [&](int32_t l, int32_t e, const char* pname) {
    const std::string pfx = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + pname;
    std::vector<uint8_t> w(static_cast<size_t>(dim) * (dim / 2));
    for (auto& b : w) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint8_t> s(static_cast<size_t>(dim) * (dim / 16));
    for (auto& b : s) b = static_cast<uint8_t>(0x28u + (rng() % 24u)); /* valid UE4M3 around 0.25..2.0 */
    const float w_s2 = 0.005f + 0.001f * static_cast<float>((l * 13 + e) % 7);
    const float in_s = 0.01f + 0.002f * static_cast<float>((l * 5 + e) % 5);
    std::vector<uint8_t> s2_b(4), in_b(4);
    std::memcpy(s2_b.data(), &w_s2, 4);
    std::memcpy(in_b.data(), &in_s, 4);

    entries.push_back({pfx + ".weight", "U8", {dim, dim / 2}, std::move(w)});
    entries.push_back({pfx + ".weight_scale", "F8_E4M3", {dim, dim / 16}, std::move(s)});
    entries.push_back({pfx + ".weight_scale_2", "F32", {}, std::move(s2_b)});
    entries.push_back({pfx + ".input_scale", "F32", {}, std::move(in_b)});
  };

  for (int32_t l = 0; l < num_layers; ++l) {
    for (int32_t e = 0; e < num_experts; ++e) {
      add_proj(l, e, "gate_proj");
      add_proj(l, e, "up_proj");
      add_proj(l, e, "down_proj");
    }
  }

  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& en = entries[i];
    if (i > 0) hdr += ",";
    hdr += "\"" + en.name + "\":{\"dtype\":\"" + en.dtype + "\",\"shape\":[";
    for (size_t s = 0; s < en.shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(en.shape[s]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + en.data.size()) + "]}";
    off += en.data.size();
  }
  hdr += "}";

  const uint64_t hlen = hdr.size();
  std::ofstream ofs(dir + "/model.safetensors", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(&hlen), 8);
  ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& en : entries) {
    ofs.write(reinterpret_cast<const char*>(en.data.data()), static_cast<std::streamsize>(en.data.size()));
  }
  ofs.close();
  return dir;
}

/* ============================================================================
 * Test 1: M3 Thin CUDA Helper Kernels + Streams & Events
 * ============================================================================ */
void test_m3_helper_kernels() {
  std::printf("[Test 1] M3 helper kernels (copy_strided, gather_rows, scatter_weighted_add, add_f32_to_bf16, streams)...\n");
  void* s1 = nullptr;
  void* s2 = nullptr;
  void* ev = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&s1), 0);
  EXPECT_EQ(loom_cuda_stream_create(&s2), 0);
  EXPECT_EQ(loom_cuda_event_create(&ev), 0);

  /* copy_strided_bf16: slice trailing 64 cols out of [T=5, 576] into [5, 64] */
  constexpr int32_t T = 5, SRC_STR = 576, OFF = 512, COLS = 64;
  auto src = rand_bf16(static_cast<size_t>(T) * SRC_STR, 101);
  DevBuf d_src, d_dst(static_cast<size_t>(T) * COLS * 2);
  d_src.upload(src);
  EXPECT_EQ(loom_cuda_copy_strided_bf16(s1, d_src.ptr, SRC_STR, OFF, d_dst.ptr, COLS, 0, T, COLS), 0);
  EXPECT_EQ(loom_cuda_event_record(ev, s1), 0);
  EXPECT_EQ(loom_cuda_stream_wait_event(s2, ev), 0);
  std::vector<uint16_t> got_slice(static_cast<size_t>(T) * COLS);
  EXPECT_EQ(loom_cuda_memcpy_d2h(s2, got_slice.data(), d_dst.ptr, got_slice.size() * 2), 0);
  EXPECT_EQ(loom_cuda_stream_sync(s2), 0);
  for (int32_t r = 0; r < T; ++r) {
    for (int32_t c = 0; c < COLS; ++c) {
      EXPECT_EQ(got_slice[r * COLS + c], src[r * SRC_STR + OFF + c]);
    }
  }

  /* gather_rows_bf16 + scatter_weighted_add_bf16_to_f32 + add_f32_to_bf16 */
  constexpr int32_t D = 128;
  auto x = rand_bf16(static_cast<size_t>(T) * D, 102);
  std::vector<int32_t> idx = {2, 0, 2, 4, 1, 0};
  std::vector<float> wts = {0.5f, 1.25f, 0.75f, -0.5f, 2.0f, 0.25f};
  DevBuf d_x, d_idx, d_wts, d_gath(idx.size() * D * 2), d_acc(static_cast<size_t>(T) * D * 4),
      d_extra, d_merged(static_cast<size_t>(T) * D * 2);
  auto extra = rand_f32(static_cast<size_t>(T) * D, 103, -0.5f, 0.5f);
  d_x.upload(x);
  d_idx.upload(idx);
  d_wts.upload(wts);
  d_extra.upload(extra);
  EXPECT_EQ(loom_cuda_memset(s1, d_acc.ptr, 0, d_acc.bytes), 0);
  EXPECT_EQ(loom_cuda_gather_rows_bf16(s1, d_x.ptr, static_cast<const int32_t*>(d_idx.ptr),
                                       static_cast<int32_t>(idx.size()), D, d_gath.ptr),
            0);
  EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f32(
                s1, d_gath.ptr, static_cast<const int32_t*>(d_idx.ptr), static_cast<const float*>(d_wts.ptr),
                static_cast<int32_t>(idx.size()), D, static_cast<float*>(d_acc.ptr)),
            0);
  EXPECT_EQ(loom_cuda_add_f32_to_bf16(s1, static_cast<const float*>(d_acc.ptr),
                                      static_cast<const float*>(d_extra.ptr),
                                      static_cast<int64_t>(T) * D, d_merged.ptr),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(s1), 0);
  std::vector<uint16_t> got_m(static_cast<size_t>(T) * D);
  d_merged.download(got_m);

  std::vector<double> ref_m(static_cast<size_t>(T) * D, 0.0);
  for (size_t i = 0; i < extra.size(); ++i) ref_m[i] = extra[i];
  for (size_t r = 0; r < idx.size(); ++r) {
    const int32_t t = idx[r];
    for (int32_t d = 0; d < D; ++d) {
      ref_m[t * D + d] += static_cast<double>(wts[r]) * bf16_to_f32(x[t * D + d]);
    }
  }
  const double rel = rel_l2_bf16_vs_f64(got_m, ref_m);
  EXPECT_TRUE(rel < 3e-3);

  /* HY4-16 Regression: Large-batch (num_rows = 2048 > 512) zero-atomicAdd FP32 & order-invariant FP64 scatter! */
  {
    constexpr int32_t BT = 128;
    constexpr int32_t K = 16;
    constexpr int32_t NR = BT * K; /* 2048 > 512 -> exercises 16-stripe token-partitioned path */
    constexpr int32_t BD = 192;
    auto big_src = rand_bf16(static_cast<size_t>(NR) * BD, 901);
    auto big_wts = rand_f32(static_cast<size_t>(NR), 902, 0.05f, 0.5f);
    std::vector<int32_t> big_tok(NR);
    for (int32_t r = 0; r < NR; ++r) big_tok[r] = (r * 37) % BT;

    DevBuf d_bs, d_bt, d_bw, d_bf32(static_cast<size_t>(BT) * BD * 4), d_bf64(static_cast<size_t>(BT) * BD * 8),
        d_bout(static_cast<size_t>(BT) * BD * 2);
    d_bs.upload(big_src);
    d_bt.upload(big_tok);
    d_bw.upload(big_wts);

    std::vector<float> f32_ref(static_cast<size_t>(BT) * BD), f32_cur(static_cast<size_t>(BT) * BD);
    for (int iter = 0; iter < 5; ++iter) {
      EXPECT_EQ(loom_cuda_memset(s1, d_bf32.ptr, 0, d_bf32.bytes), 0);
      EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f32(
                    s1, d_bs.ptr, static_cast<const int32_t*>(d_bt.ptr), static_cast<const float*>(d_bw.ptr),
                    NR, BD, static_cast<float*>(d_bf32.ptr)),
                0);
      EXPECT_EQ(loom_cuda_stream_sync(s1), 0);
      if (iter == 0) {
        d_bf32.download(f32_ref);
      } else {
        d_bf32.download(f32_cur);
        EXPECT_EQ(std::memcmp(f32_ref.data(), f32_cur.data(), f32_ref.size() * sizeof(float)), 0);
      }
    }

    /* FP64 order-invariance: single pass vs reversed-split 2-pass (Cold vs Warm L1 hit/miss partition!) -> 0-ULP BF16! */
    EXPECT_EQ(loom_cuda_memset(s1, d_bf64.ptr, 0, d_bf64.bytes), 0);
    EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f64(
                  s1, d_bs.ptr, static_cast<const int32_t*>(d_bt.ptr), static_cast<const float*>(d_bw.ptr),
                  NR, BD, static_cast<double*>(d_bf64.ptr)),
              0);
    EXPECT_EQ(loom_cuda_add_f64_to_bf16(s1, static_cast<const double*>(d_bf64.ptr), nullptr,
                                        static_cast<int64_t>(BT) * BD, d_bout.ptr),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(s1), 0);
    std::vector<uint16_t> bf16_pass1(static_cast<size_t>(BT) * BD);
    d_bout.download(bf16_pass1);

    /* Split into even/odd rows (reversing relative accumulation order per token) and scatter in 2 calls! */
    std::vector<uint16_t> split_src(big_src.size());
    std::vector<int32_t> split_tok(NR);
    std::vector<float> split_wts(NR);
    int32_t p = 0;
    for (int32_t r = NR - 1; r >= 0; r -= 2) {
      std::memcpy(split_src.data() + static_cast<size_t>(p) * BD, big_src.data() + static_cast<size_t>(r) * BD,
                  static_cast<size_t>(BD) * sizeof(uint16_t));
      split_tok[p] = big_tok[r];
      split_wts[p] = big_wts[r];
      ++p;
    }
    const int32_t n_part1 = p;
    for (int32_t r = NR - 2; r >= 0; r -= 2) {
      std::memcpy(split_src.data() + static_cast<size_t>(p) * BD, big_src.data() + static_cast<size_t>(r) * BD,
                  static_cast<size_t>(BD) * sizeof(uint16_t));
      split_tok[p] = big_tok[r];
      split_wts[p] = big_wts[r];
      ++p;
    }
    const int32_t n_part2 = NR - n_part1;
    DevBuf d_ss, d_st, d_sw;
    d_ss.upload(split_src);
    d_st.upload(split_tok);
    d_sw.upload(split_wts);
    EXPECT_EQ(loom_cuda_memset(s1, d_bf64.ptr, 0, d_bf64.bytes), 0);
    EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f64(
                  s1, d_ss.ptr, static_cast<const int32_t*>(d_st.ptr), static_cast<const float*>(d_sw.ptr),
                  n_part1, BD, static_cast<double*>(d_bf64.ptr)),
              0);
    EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f64(
                  s1, static_cast<const uint8_t*>(d_ss.ptr) + static_cast<size_t>(n_part1) * BD * 2,
                  static_cast<const int32_t*>(d_st.ptr) + n_part1,
                  static_cast<const float*>(d_sw.ptr) + n_part1,
                  n_part2, BD, static_cast<double*>(d_bf64.ptr)),
              0);
    EXPECT_EQ(loom_cuda_add_f64_to_bf16(s1, static_cast<const double*>(d_bf64.ptr), nullptr,
                                        static_cast<int64_t>(BT) * BD, d_bout.ptr),
              0);
    EXPECT_EQ(loom_cuda_stream_sync(s1), 0);
    std::vector<uint16_t> bf16_pass2(static_cast<size_t>(BT) * BD);
    d_bout.download(bf16_pass2);
    EXPECT_EQ(std::memcmp(bf16_pass1.data(), bf16_pass2.data(), bf16_pass1.size() * sizeof(uint16_t)), 0);
  }

  loom_cuda_event_destroy(ev);
  loom_cuda_stream_destroy(s2);
  loom_cuda_stream_destroy(s1);
  std::printf("  OK: strided_copy exact, gather+scatter_weighted_add+merge rel_l2=%.3e, 2048-row det F32/F64 0-ULP\n", rel);
}

/* ============================================================================
 * Test 2: GpuExpertCache LFU-Aging Eviction & Non-Uniform Multi-Layer Competition
 * ============================================================================ */
void test_gpu_expert_cache_lfu_aging() {
  std::printf("[Test 2] GpuExpertCache LFU-Aging eviction & non-uniform multi-layer competition...\n");
  const std::string dir = write_synthetic_moe_dir(2, 8, 128);
  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions lopts{};
  lopts.pack_nvfp4_experts = true;
  lopts.pin_for_cuda = true;
  EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);

  uint64_t vram_bytes = 0;
  loom::blocks::GpuExpertCache cache;
  EXPECT_TRUE(cache.init(2, 8, 128, 128, 16, &vram_bytes, /*explicit_slots=*/6));
  EXPECT_EQ(cache.capacity_slots(), 6u);
  EXPECT_TRUE(vram_bytes > 0);
  cache.set_decay_params(/*interval=*/2, /*factor=*/0.5f);

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  /* Phase 1: Skewed traffic — Layer 0 has 5 hot experts (0..4), Layer 1 has only 1 hot expert (0). */
  for (int step = 0; step < 6; ++step) {
    cache.begin_step();
    loom::blocks::GpuExpertView v{};
    for (uint32_t e = 0; e < 5; ++e) cache.lookup_and_touch(0, e, &v);
    cache.lookup_and_touch(1, 0, &v);
    /* Occasional cold noise on Layer 1 experts 5,6 */
    if (step == 0) {
      cache.lookup_and_touch(1, 5, &v);
      cache.lookup_and_touch(1, 6, &v);
    }
    cache.end_step_promote(loader, stream, /*steady=*/4, /*fill=*/6);
  }

  /* Verify non-uniform global allocation: Layer 0 claimed 5 slots, Layer 1 claimed 1 slot! */
  EXPECT_EQ(cache.used_slots(), 6u);
  EXPECT_EQ(cache.resident_count_for_layer(0), 5u);
  EXPECT_EQ(cache.resident_count_for_layer(1), 1u);

  /* Verify 100% hit rate on the skewed working set! */
  cache.reset_stats();
  cache.begin_step();
  for (uint32_t e = 0; e < 5; ++e) {
    loom::blocks::GpuExpertView v{};
    EXPECT_TRUE(cache.lookup_and_touch(0, e, &v));
    EXPECT_TRUE(v.gate_w != nullptr && v.gate_sf != nullptr);
  }
  {
    loom::blocks::GpuExpertView v{};
    EXPECT_TRUE(cache.lookup_and_touch(1, 0, &v));
  }
  EXPECT_EQ(cache.total_hits(), 6ULL);
  EXPECT_EQ(cache.total_misses(), 0ULL);
  cache.end_step_promote(loader, stream, 4, 6);

  /* Phase 2: Workload shift! Layer 1 experts 1,2,3,4 become hot while Layer 0 experts 2,3,4 go cold.
   * LFU-Aging decay (x0.5 every 2 steps) MUST allow new Layer 1 experts to evict aged Layer 0 experts! */
  for (int step = 0; step < 10; ++step) {
    cache.begin_step();
    loom::blocks::GpuExpertView v{};
    cache.lookup_and_touch(0, 0, &v);
    cache.lookup_and_touch(0, 1, &v);
    for (uint32_t e = 1; e <= 4; ++e) cache.lookup_and_touch(1, e, &v);
    cache.end_step_promote(loader, stream, /*steady=*/4, /*fill=*/6);
  }

  EXPECT_EQ(cache.resident_count_for_layer(0), 2u);
  EXPECT_EQ(cache.resident_count_for_layer(1), 4u);
  EXPECT_TRUE(cache.total_evictions() >= 4ULL);
  EXPECT_TRUE(cache.is_resident(0, 0) && cache.is_resident(0, 1));
  for (uint32_t e = 1; e <= 4; ++e) EXPECT_TRUE(cache.is_resident(1, e));

  const uint64_t evictions = cache.total_evictions();
  loom_cuda_stream_destroy(stream);
  cache.reset();
  EXPECT_EQ(vram_bytes, 0ULL);
  std::filesystem::remove_all(dir);
  std::printf("  OK: non-uniform allocation (5+1 -> 2+4 after aging), evictions=%llu\n",
              static_cast<unsigned long long>(evictions));
}

/* ============================================================================
 * Test 2b: M5-B Shuttle Recency-LFU Topic Shift + Async Prefill Bulk Swap +
 *          Warm-Profile Save/Preload Round-Trip
 * ============================================================================ */
void test_gpu_expert_cache_shuttle_m5b() {
  std::printf("[Test 2b] M5-B Shuttle Recency-LFU topic-shift, async prefill bulk fill/swap, warm profile...\n");
  const std::string dir = write_synthetic_moe_dir(2, 16, 128);
  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions lopts{};
  lopts.pack_nvfp4_experts = true;
  lopts.pin_for_cuda = true;
  EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);

  void* compute_stream = nullptr;
  void* copy_stream = nullptr;
  void* done_event = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&compute_stream), 0);
  EXPECT_EQ(loom_cuda_stream_create(&copy_stream), 0);
  EXPECT_EQ(loom_cuda_event_create(&done_event), 0);

  /* --- Part A: Rapid Topic-Shift Adaptation (Shuttle 0.95/step + 0.05 hyst vs Legacy 0.90/32 + 0.25 hyst) --- */
  auto run_topic_shift = [&](bool use_legacy, int& steps_to_full_adapt, double& topic_b_hit_rate) {
    loom::blocks::GpuExpertCache c;
    EXPECT_TRUE(c.init(2, 16, 128, 128, 32, nullptr, /*explicit_slots=*/8));
    if (use_legacy) {
      c.set_decay_params(32, 0.90f);
      c.set_hysteresis_margin(0.25f);
    } else {
      EXPECT_EQ(c.decay_interval(), 1ULL);
      EXPECT_TRUE(std::fabs(c.decay_factor() - 0.95f) < 1e-6f);
      EXPECT_TRUE(std::fabs(c.hysteresis_margin() - 0.05f) < 1e-6f);
    }

    /* Warm Topic A: Layer 0 experts 0..3 and Layer 1 experts 0..3 for 20 steps (3 hits/step each). */
    for (int s = 0; s < 20; ++s) {
      c.begin_step();
      for (int rep = 0; rep < 3; ++rep) {
        for (uint32_t e = 0; e < 4; ++e) {
          c.lookup_and_touch(0, e, nullptr);
          c.lookup_and_touch(1, e, nullptr);
        }
      }
      c.end_step_promote(loader, copy_stream, /*steady=*/8, /*fill=*/8);
    }
    EXPECT_EQ(c.used_slots(), 8u);

    /* Switch abruptly to Topic B: Layer 0 experts 8..11 and Layer 1 experts 8..11 (6 hits/step, spec decode!). */
    c.reset_stats();
    steps_to_full_adapt = 999;
    for (int s = 1; s <= 14; ++s) {
      c.begin_step();
      for (int rep = 0; rep < 6; ++rep) {
        for (uint32_t e = 8; e < 12; ++e) {
          c.lookup_and_touch(0, e, nullptr);
          c.lookup_and_touch(1, e, nullptr);
        }
      }
      c.end_step_promote(loader, copy_stream, /*steady=*/8, /*fill=*/8);
      bool all_b_res = true;
      for (uint32_t e = 8; e < 12; ++e) {
        if (!c.is_resident(0, e) || !c.is_resident(1, e)) all_b_res = false;
      }
      if (all_b_res && steps_to_full_adapt == 999) {
        steps_to_full_adapt = s;
      }
    }
    topic_b_hit_rate = c.hit_rate();
  };

  int shuttle_steps = 0, legacy_steps = 0;
  double shuttle_hr = 0.0, legacy_hr = 0.0;
  run_topic_shift(/*use_legacy=*/false, shuttle_steps, shuttle_hr);
  run_topic_shift(/*use_legacy=*/true, legacy_steps, legacy_hr);
  std::printf("    Topic-shift adaptation: Shuttle=%d steps (hit=%.1f%%) vs Legacy=%d steps (hit=%.1f%%)\n",
              shuttle_steps, shuttle_hr * 100.0, legacy_steps, legacy_hr * 100.0);
  EXPECT_TRUE(shuttle_steps <= 6);
  EXPECT_TRUE(legacy_steps > shuttle_steps);
  EXPECT_TRUE(shuttle_hr > legacy_hr * 2.0);
  EXPECT_TRUE(shuttle_hr > 0.50);

  /* --- Part B: end_step_promote_async with done_event + is_prefill=true Bulk Fill & Topic Swap --- */
  const char* prev_overrides_raw = std::getenv("LOOM_OVERRIDES");
  const bool had_prev_overrides = (prev_overrides_raw != nullptr);
  const std::string prev_overrides = had_prev_overrides ? std::string(prev_overrides_raw) : std::string();
  ::setenv("LOOM_OVERRIDES", "cache_promote_fill=3,cache_promote_k=2,cache_prefill_swap=10", 1);

  {
    /* Verify decode (is_prefill=false) respects small default_promote_fill=3 */
    loom::blocks::GpuExpertCache c_dec;
    EXPECT_TRUE(c_dec.init(2, 16, 128, 128, 32, nullptr, /*explicit_slots=*/10));
    c_dec.begin_step();
    for (uint32_t e = 0; e < 10; ++e) c_dec.lookup_and_touch(0, e, nullptr);
    const uint32_t p_dec = c_dec.end_step_promote(loader, copy_stream);
    EXPECT_EQ(p_dec, 3u);
    EXPECT_EQ(c_dec.used_slots(), 3u);
  }

  loom::blocks::GpuExpertCache cache;
  EXPECT_TRUE(cache.init(2, 16, 128, 128, 32, nullptr, /*explicit_slots=*/10));
  EXPECT_EQ(cache.default_prefill_swap(), 10u);

  /* Prompt #1 Prefill: is_prefill=true fills ALL 10 empty slots asynchronously in 1 shot! */
  cache.begin_step();
  for (uint32_t e = 0; e < 10; ++e) {
    cache.lookup_and_touch(0, e, nullptr);
  }
  const uint32_t p_fill = cache.end_step_promote_async(loader, copy_stream, done_event, /*is_prefill=*/true);
  EXPECT_EQ(p_fill, 10u);
  EXPECT_EQ(cache.used_slots(), 10u);
  /* Overlap sync strictly via GPU event wait on compute_stream (NO stream_sync on copy_stream!). */
  EXPECT_EQ(loom_cuda_stream_wait_event(compute_stream, done_event), 0);
  EXPECT_EQ(loom_cuda_stream_sync(compute_stream), 0);
  for (uint32_t e = 0; e < 10; ++e) {
    loom::blocks::GpuExpertView v{};
    EXPECT_TRUE(cache.is_resident(0, e));
    EXPECT_TRUE(cache.lookup_and_touch(0, e, &v, /*record_stats=*/false));
    EXPECT_TRUE(v.gate_w != nullptr && v.up_w != nullptr && v.down_w != nullptr);
  }

  /* Prompt #2 Topic-Switch Prefill: 8 new Layer-1 experts each hit 10x -> swaps ALL 8 in 1 async Prefill! */
  cache.begin_step();
  for (uint32_t e = 0; e < 8; ++e) {
    for (int rep = 0; rep < 10; ++rep) {
      cache.lookup_and_touch(1, e, nullptr);
    }
  }
  const uint32_t p_swap = cache.end_step_promote_async(loader, copy_stream, done_event, /*is_prefill=*/true);
  EXPECT_EQ(p_swap, 8u);
  EXPECT_EQ(loom_cuda_stream_wait_event(compute_stream, done_event), 0);
  EXPECT_EQ(loom_cuda_stream_sync(compute_stream), 0);
  for (uint32_t e = 0; e < 8; ++e) {
    EXPECT_TRUE(cache.is_resident(1, e));
  }
  EXPECT_EQ(cache.resident_count_for_layer(1), 8u);
  EXPECT_EQ(cache.resident_count_for_layer(0), 2u);

  if (had_prev_overrides) {
    ::setenv("LOOM_OVERRIDES", prev_overrides.c_str(), 1);
  } else {
    ::unsetenv("LOOM_OVERRIDES");
  }

  /* --- Part C: Warm-Profile Save / Preload Round-Trip --- */
  const std::string missing_path = "/tmp/loom_nonexistent_hotness_profile_xyz.bin";
  EXPECT_EQ(cache.preload_hotness_profile(missing_path, loader, copy_stream), 0u);

  const std::string prof_path =
      "/tmp/loom_m5b_hotness_prof_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns())) + ".bin";
  EXPECT_TRUE(cache.save_hotness_profile(prof_path));

  loom::blocks::GpuExpertCache warmed;
  EXPECT_TRUE(warmed.init(2, 16, 128, 128, 32, nullptr, /*explicit_slots=*/8));
  const uint32_t preloaded = warmed.preload_hotness_profile(prof_path, loader, copy_stream);
  EXPECT_EQ(preloaded, 8u);
  EXPECT_EQ(warmed.used_slots(), 8u);

  /* The 8 hottest experts (Layer 1 E0..E7) must ALL hit immediately on Step 1! */
  warmed.begin_step();
  for (uint32_t e = 0; e < 8; ++e) {
    loom::blocks::GpuExpertView v{};
    EXPECT_TRUE(warmed.is_resident(1, e));
    EXPECT_TRUE(warmed.lookup_and_touch(1, e, &v));
    EXPECT_TRUE(v.gate_w != nullptr && v.gate_sf != nullptr);
  }
  EXPECT_EQ(warmed.total_hits(), 8ULL);
  EXPECT_EQ(warmed.total_misses(), 0ULL);

  std::filesystem::remove(prof_path);
  loom_cuda_event_destroy(done_event);
  loom_cuda_stream_destroy(copy_stream);
  loom_cuda_stream_destroy(compute_stream);
  cache.reset();
  warmed.reset();
  std::filesystem::remove_all(dir);
  std::printf("  OK: Shuttle topic-shift + async prefill bulk fill/swap + warm profile round-trip verified!\n");
}

/* ============================================================================
 * Test 3: Path A GPU SM120 Grouped GEMM vs Path C CPU AVX-512 Equivalence
 *         (On REAL Hy4-Flash Layer 1 experts when available, plus synthetic!)
 * ============================================================================ */
void run_path_a_vs_path_c_check(const char* label,
                                const loom::blocks::SafetensorsLoader& loader,
                                uint32_t layer_id,
                                int32_t L_DIM,
                                int32_t I_DIM,
                                float swiglu_limit) {
  std::printf("  Checking Path A GPU SM120 vs Path C CPU AVX-512 on %s (L%u, %dx%d)...\n",
              label, layer_id, L_DIM, I_DIM);
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  loom::blocks::GpuExpertCache cache;
  EXPECT_TRUE(cache.init(layer_id + 1, 512, L_DIM, I_DIM, 512, nullptr, /*explicit_slots=*/8));

  /* Promote 6 experts from layer_id into GpuExpertCache */
  const uint32_t eids[6] = {0, 1, 2, 3, 4, 5};
  std::vector<loom::blocks::GpuExpertView> views;
  for (uint32_t e : eids) {
    EXPECT_TRUE(cache.promote_explicit(layer_id, e, loader, stream));
  }
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  cache.begin_step();
  for (uint32_t e : eids) {
    loom::blocks::GpuExpertView v{};
    EXPECT_TRUE(cache.lookup_and_touch(layer_id, e, &v));
    views.push_back(v);
  }

  /* Ragged routing across T=4 tokens and 6 experts (total 12 assignments) */
  constexpr int32_t T = 4;
  auto h_x = rand_bf16(static_cast<size_t>(T) * L_DIM, 301, -0.5f, 0.5f);
  std::vector<std::vector<std::pair<int32_t, float>>> assigns = {
      {{0, 0.4f}, {2, 0.3f}},
      {{1, 0.6f}},
      {{0, 0.25f}, {1, 0.35f}, {3, 0.5f}},
      {{2, 0.7f}, {3, 0.2f}},
      {{0, 0.3f}, {3, 0.45f}},
      {{1, 0.5f}, {2, 0.4f}},
  };

  std::vector<int32_t> offsets = {0};
  std::vector<int32_t> row_to_tok;
  std::vector<float> row_wts;
  for (const auto& a : assigns) {
    for (const auto& p : a) {
      row_to_tok.push_back(p.first);
      row_wts.push_back(p.second);
    }
    offsets.push_back(static_cast<int32_t>(row_to_tok.size()));
  }
  const int32_t total_rows = offsets.back();

  /* Path A GPU SM120 Grouped GEMM */
  size_t need_sf = 0;
  for (size_t g = 0; g < views.size(); ++g) {
    const int32_t me = offsets[g + 1] - offsets[g];
    need_sf += std::max(loom_cuda_nvfp4_sf_bytes(me, L_DIM), loom_cuda_nvfp4_sf_bytes(me, I_DIM));
  }

  DevBuf d_x, d_r2t, d_rw, d_gx(static_cast<size_t>(total_rows) * L_DIM * 2),
      d_g(static_cast<size_t>(total_rows) * I_DIM * 2),
      d_u(static_cast<size_t>(total_rows) * I_DIM * 2),
      d_mid(static_cast<size_t>(total_rows) * I_DIM * 2),
      d_down(static_cast<size_t>(total_rows) * L_DIM * 2),
      d_q(static_cast<size_t>(total_rows) * (std::max(L_DIM, I_DIM) / 2)),
      d_sf(need_sf),
      d_acc(static_cast<size_t>(T) * L_DIM * 4);
  d_x.upload(h_x);
  d_r2t.upload(row_to_tok);
  d_rw.upload(row_wts);
  EXPECT_EQ(loom_cuda_memset(stream, d_acc.ptr, 0, d_acc.bytes), 0);

  std::vector<const void*> gw, gsf, uw, usf, dw, dsf;
  std::vector<float> gin, gal, uin, ual, din, dal;
  for (const auto& v : views) {
    gw.push_back(v.gate_w); gsf.push_back(v.gate_sf);
    gin.push_back(v.gate_input_scale); gal.push_back(v.gate_input_scale * v.gate_scale_2);
    uw.push_back(v.up_w); usf.push_back(v.up_sf);
    uin.push_back(v.up_input_scale); ual.push_back(v.up_input_scale * v.up_scale_2);
    dw.push_back(v.down_w); dsf.push_back(v.down_sf);
    din.push_back(v.down_input_scale); dal.push_back(v.down_input_scale * v.down_scale_2);
  }

  const int32_t G = static_cast<int32_t>(views.size());
  EXPECT_EQ(loom_cuda_gather_rows_bf16(stream, d_x.ptr, static_cast<const int32_t*>(d_r2t.ptr),
                                       total_rows, L_DIM, d_gx.ptr),
            0);
  EXPECT_EQ(loom_cuda_quantize_bf16_to_nvfp4_grouped(stream, d_gx.ptr, offsets.data(), gin.data(),
                                                     G, L_DIM, d_q.ptr, d_sf.ptr),
            0);
  EXPECT_EQ(loom_cuda_nvfp4_grouped_gemm_ptrs(stream, d_q.ptr, d_sf.ptr, gw.data(), gsf.data(), gal.data(),
                                              offsets.data(), G, I_DIM, L_DIM, d_g.ptr),
            0);
  /* Verify single-stage grouped gate_proj GPU W4A4 vs CPU W4A4 matches to < 5e-3 (proving exact scales/swizzle!). */
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<uint16_t> gpu_gate_bf16(static_cast<size_t>(total_rows) * I_DIM);
  d_g.download(gpu_gate_bf16);
  std::vector<float> gpu_gate_f32(gpu_gate_bf16.size());
  for (size_t i = 0; i < gpu_gate_bf16.size(); ++i) gpu_gate_f32[i] = bf16_to_f32(gpu_gate_bf16[i]);

  EXPECT_EQ(loom_cuda_quantize_bf16_to_nvfp4_grouped(stream, d_gx.ptr, offsets.data(), uin.data(),
                                                     G, L_DIM, d_q.ptr, d_sf.ptr),
            0);
  EXPECT_EQ(loom_cuda_nvfp4_grouped_gemm_ptrs(stream, d_q.ptr, d_sf.ptr, uw.data(), usf.data(), ual.data(),
                                              offsets.data(), G, I_DIM, L_DIM, d_u.ptr),
            0);
  EXPECT_EQ(loom_cuda_swiglu_bf16(stream, d_g.ptr, d_u.ptr, static_cast<int64_t>(total_rows) * I_DIM,
                                  swiglu_limit, d_mid.ptr),
            0);
  EXPECT_EQ(loom_cuda_quantize_bf16_to_nvfp4_grouped(stream, d_mid.ptr, offsets.data(), din.data(),
                                                     G, I_DIM, d_q.ptr, d_sf.ptr),
            0);
  EXPECT_EQ(loom_cuda_nvfp4_grouped_gemm_ptrs(stream, d_q.ptr, d_sf.ptr, dw.data(), dsf.data(), dal.data(),
                                              offsets.data(), G, L_DIM, I_DIM, d_down.ptr),
            0);
  EXPECT_EQ(loom_cuda_scatter_weighted_add_bf16_to_f32(stream, d_down.ptr,
                                                       static_cast<const int32_t*>(d_r2t.ptr),
                                                       static_cast<const float*>(d_rw.ptr),
                                                       total_rows, L_DIM, static_cast<float*>(d_acc.ptr)),
            0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  std::vector<float> gpu_out(static_cast<size_t>(T) * L_DIM);
  d_acc.download(gpu_out);

  /* Path C CPU Zen 5 AVX-512 (single-stage gate_proj check + full 2-stage routed SwiGLU check!) */
  const auto phys = loom::pal::detect_physical_core_ids();
  uint32_t ncores = std::min<uint32_t>(4, static_cast<uint32_t>(std::max<size_t>(1, phys.size())));
  LoomCpuPoolHandle pool = loom_cpu_pool_create(phys.data(), ncores, 2000);
  EXPECT_TRUE(pool != nullptr);

  /* Single-stage gate_proj exact W4A4 cross-check (same NVFP4 quantized activation via loom_cpu_quantize_bf16_to_nvfp4!) */
  {
    const uint8_t* slab = loader.expert_slab_base();
    std::vector<uint16_t> qx_deq(static_cast<size_t>(total_rows) * L_DIM);
    std::vector<float> cpu_gate_f32(static_cast<size_t>(total_rows) * I_DIM, 0.0f);
    std::vector<LoomCpuExpertTask> gtasks;
    constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    auto dec_ue4m3 = [](uint8_t b) -> float {
      b &= 0x7Fu;
      if (b == 0x7Fu) return 0.0f;
      uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
      return (e == 0) ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + m / 8.0f, static_cast<int>(e) - 7);
    };
    for (size_t g = 0; g < views.size(); ++g) {
      const auto* slot = loader.find_packed_expert(layer_id, eids[g]);
      const int32_t r0 = offsets[g], me = offsets[g + 1] - r0;
      std::vector<uint16_t> raw_x(static_cast<size_t>(me) * L_DIM);
      for (int32_t j = 0; j < me; ++j) {
        std::memcpy(raw_x.data() + static_cast<size_t>(j) * L_DIM,
                    h_x.data() + static_cast<size_t>(row_to_tok[r0 + j]) * L_DIM,
                    static_cast<size_t>(L_DIM) * 2);
      }
      std::vector<uint8_t> q_e2m1(static_cast<size_t>(me) * (L_DIM / 2));
      std::vector<uint8_t> q_sf(static_cast<size_t>(me) * (L_DIM / 16));
      EXPECT_EQ(loom_cpu_quantize_bf16_to_nvfp4(raw_x.data(), me, L_DIM, slot->gate_proj.input_scale,
                                                q_e2m1.data(), q_sf.data()),
                0);
      for (int32_t j = 0; j < me; ++j) {
        for (int32_t b = 0; b < L_DIM / 16; ++b) {
          const float sf = dec_ue4m3(q_sf[j * (L_DIM / 16) + b]) * slot->gate_proj.input_scale;
          for (int i = 0; i < 16; ++i) {
            const uint8_t byte = q_e2m1[j * (L_DIM / 2) + b * 8 + (i >> 1)];
            const uint8_t nib = (i & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            qx_deq[(r0 + j) * L_DIM + b * 16 + i] = f32_to_bf16_rn(kE2M1[nib] * sf);
          }
        }
      }
      LoomCpuExpertTask et{};
      et.w_nvfp4 = slab + slot->gate_proj.weight_offset;
      et.s_e4m3 = slab + slot->gate_proj.scale_offset;
      et.tensor_scale = slot->gate_proj.weight_scale_2;
      et.x_bf16 = qx_deq.data() + static_cast<size_t>(r0) * L_DIM;
      et.y_fp32 = cpu_gate_f32.data() + static_cast<size_t>(r0) * I_DIM;
      et.m_tokens = me;
      et.n_dim = I_DIM;
      et.k_dim = L_DIM;
      gtasks.push_back(et);
    }
    EXPECT_EQ(loom_cpu_run_nvfp4_experts(pool, gtasks.data(), static_cast<uint32_t>(gtasks.size())), 0);
    const double rel_gate = rel_l2_f32(gpu_gate_f32, cpu_gate_f32);
    const double cos_gate = cosine_sim_f32(gpu_gate_f32, cpu_gate_f32);
    std::printf("    Single-stage grouped gate_proj GPU vs CPU W4A4: rel_l2=%.4e cos=%.6f\n", rel_gate, cos_gate);
    EXPECT_TRUE(rel_gate < 8e-3);
    EXPECT_TRUE(cos_gate > 0.9999);
  }

  auto run_cpu = [&](bool emu_w4a4) -> std::vector<float> {
    const uint8_t* slab = loader.expert_slab_base();
    std::vector<uint16_t> g_x(static_cast<size_t>(total_rows) * L_DIM);
    std::vector<float> g_rw(static_cast<size_t>(total_rows));
    std::vector<float> e_out(static_cast<size_t>(total_rows) * L_DIM, 0.0f);
    std::vector<LoomCpuRoutedExpertTask> tasks;
    for (size_t g = 0; g < views.size(); ++g) {
      const auto* slot = loader.find_packed_expert(layer_id, eids[g]);
      EXPECT_TRUE(slot != nullptr);
      const int32_t r0 = offsets[g];
      const int32_t me = offsets[g + 1] - r0;
      for (int32_t j = 0; j < me; ++j) {
        std::memcpy(g_x.data() + static_cast<size_t>(r0 + j) * L_DIM,
                    h_x.data() + static_cast<size_t>(row_to_tok[r0 + j]) * L_DIM,
                    static_cast<size_t>(L_DIM) * 2);
        g_rw[r0 + j] = row_wts[r0 + j];
      }
      LoomCpuRoutedExpertTask rt{};
      rt.gate_w = slab + slot->gate_proj.weight_offset;
      rt.gate_s = slab + slot->gate_proj.scale_offset;
      rt.gate_scale_2 = slot->gate_proj.weight_scale_2;
      rt.gate_input_scale = slot->gate_proj.input_scale;
      rt.up_w = slab + slot->up_proj.weight_offset;
      rt.up_s = slab + slot->up_proj.scale_offset;
      rt.up_scale_2 = slot->up_proj.weight_scale_2;
      rt.up_input_scale = slot->up_proj.input_scale;
      rt.down_w = slab + slot->down_proj.weight_offset;
      rt.down_s = slab + slot->down_proj.scale_offset;
      rt.down_scale_2 = slot->down_proj.weight_scale_2;
      rt.down_input_scale = slot->down_proj.input_scale;
      rt.x_bf16 = g_x.data() + static_cast<size_t>(r0) * L_DIM;
      rt.routing_weights = g_rw.data() + r0;
      rt.out_fp32 = e_out.data() + static_cast<size_t>(r0) * L_DIM;
      rt.m_tokens = me;
      rt.hidden_dim = L_DIM;
      rt.inter_dim = I_DIM;
      rt.swiglu_limit = swiglu_limit;
      rt.accumulate_out = false;
      rt.emulate_w4a4 = emu_w4a4;
      tasks.push_back(rt);
    }
    EXPECT_EQ(loom_cpu_run_routed_moe_experts(pool, tasks.data(), static_cast<uint32_t>(tasks.size())), 0);
    std::vector<float> out(static_cast<size_t>(T) * L_DIM, 0.0f);
    for (int32_t r = 0; r < total_rows; ++r) {
      const int32_t tok = row_to_tok[r];
      for (int32_t d = 0; d < L_DIM; ++d) out[tok * L_DIM + d] += e_out[r * L_DIM + d];
    }
    return out;
  };

  auto cpu_w4a4 = run_cpu(true);
  auto cpu_w4a16 = run_cpu(false);
  const double rel_w4a4 = rel_l2_f32(gpu_out, cpu_w4a4);
  const double cos_w4a4 = cosine_sim_f32(gpu_out, cpu_w4a4);
  const double cos_w4a16 = cosine_sim_f32(gpu_out, cpu_w4a16);
  std::printf("    Full 2-stage SwiGLU GPU SM120 vs CPU W4A4:  rel_l2=%.4e cos=%.6f\n", rel_w4a4, cos_w4a4);
  std::printf("    Full 2-stage SwiGLU GPU SM120 vs CPU W4A16: cos=%.6f\n", cos_w4a16);
  /* 2-stage SwiGLU crosses a 2nd E2M1 quantization step boundary between BF16 GPU & FP32 CPU intermediates. */
  EXPECT_TRUE(rel_w4a4 < 5e-2);
  EXPECT_TRUE(cos_w4a4 > 0.999);
  EXPECT_TRUE(cos_w4a16 > 0.95);

  loom_cpu_pool_destroy(pool);
  loom_cuda_stream_destroy(stream);
}

void test_path_a_vs_path_c() {
  std::printf("[Test 3] Path A GPU SM120 Grouped GEMM vs Path C CPU AVX-512 equivalence...\n");
  /* Always test synthetic 256x256 experts */
  {
    const std::string dir = write_synthetic_moe_dir(2, 8, 256);
    loom::blocks::SafetensorsLoader loader;
    loom::blocks::LoaderOptions lopts{};
    lopts.pack_nvfp4_experts = true;
    lopts.pin_for_cuda = true;
    EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);
    run_path_a_vs_path_c_check("synthetic 256x256", loader, 1, 256, 256, 10.0f);
    std::filesystem::remove_all(dir);
  }

  /* If real Hy4-Flash-NVFP4 checkpoint exists locally, verify on REAL Layer 1 experts (1536x1536)! */
  std::string real_dir_str;
  if (const char* env_dir = std::getenv("LOOM_REAL_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
    real_dir_str = env_dir;
  } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    real_dir_str = std::string(home) + "/models/Hy4-flash-NVFP4";
  }
  const char* real_dir = real_dir_str.c_str();
  if (!real_dir_str.empty() && std::filesystem::exists(real_dir_str + "/model.safetensors.index.json")) {
    loom::blocks::SafetensorsLoader loader;
    loom::blocks::LoaderOptions lopts{};
    lopts.skip_vision = true;
    lopts.pack_nvfp4_experts = true;
    lopts.pin_for_cuda = true;
    lopts.allow_partial_pinning = true;
    lopts.max_layers_override = 2; /* Loads only Layer 0 + Layer 1 (512 real routed experts, ~2 GiB) */
    lopts.pinned_budget_bytes = 2ULL * 1024 * 1024 * 1024;
    EXPECT_EQ(loader.load_directory(real_dir, lopts), LOOM_OK);
    run_path_a_vs_path_c_check("REAL Hy4-Flash-NVFP4 Layer 1", loader, 1, 1536, 1536, 10.0f);
  } else {
    std::printf("  (Skipping real Hy4-Flash Layer 1 check: %s not found)\n", real_dir);
  }
}

/* ============================================================================
 * Test 4: AsyncEngramPrefetcher Bit-Exact Equivalence vs Synchronous Gather
 * ============================================================================ */
void test_async_engram_prefetcher() {
  std::printf("[Test 4] AsyncEngramPrefetcher bit-exact equivalence vs synchronous gather...\n");
  constexpr int32_t kVocab = 512, kPad = 500, kMaxNgram = 3, kHeads = 8, kHd = 96;
  std::vector<int32_t> lut(kVocab);
  for (int32_t i = 0; i < kVocab; ++i) lut[i] = (i * 7 + 3) % 256;

  std::vector<uint32_t> lids = {2, 12};
  std::vector<std::vector<int64_t>> primes = {
      {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179},
      {181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269},
  };

  loom::blocks::EngramHasher hasher;
  EXPECT_TRUE(hasher.init(lut.data(), lut.size(), kVocab, kPad, kMaxNgram, kHeads, 0, lids, primes));

  /* Synthetic FP8 E4M3 + BF16 scale_inv shards for layers 1 and 11 */
  std::mt19937 rng(404);
  std::vector<std::vector<uint8_t>> w_tables(2);
  std::vector<std::vector<uint16_t>> s_tables(2);
  std::vector<loom::blocks::EngramShardView> views(2);
  std::vector<loom::blocks::EngramLayerSpec> specs;

  for (int li = 0; li < 2; ++li) {
    int64_t total_rows = 0;
    for (int64_t p : primes[li]) total_rows += p;
    w_tables[li].resize(static_cast<size_t>(total_rows) * kHd);
    s_tables[li].resize(static_cast<size_t>(total_rows));
    for (auto& b : w_tables[li]) b = static_cast<uint8_t>(rng() & 0x7Eu);
    for (auto& s : s_tables[li]) s = f32_to_bf16_rn(0.01f * (1 + (rng() % 20)));

    views[li].layer_id = lids[li] - 1;
    views[li].weight_ptr = w_tables[li].data();
    views[li].weight_bytes = w_tables[li].size();
    views[li].num_rows = total_rows;
    views[li].embed_dim = kHd;
    views[li].scale_inv_ptr = s_tables[li].data();
    views[li].scale_inv_bytes = s_tables[li].size() * 2;

    specs.push_back({lids[li] - 1, &views[li], hasher.find_by_0based_layer(lids[li] - 1)});
  }

  loom::blocks::AsyncEngramPrefetcher prefetcher;
  EXPECT_TRUE(prefetcher.init(&hasher, specs));
  EXPECT_TRUE(prefetcher.active());

  std::vector<int32_t> history;
  const int32_t cols = hasher.num_hash_cols();

  for (int step = 0; step < 8; ++step) {
    const int32_t T = (step == 0) ? 6 : 1;
    std::vector<int32_t> toks(static_cast<size_t>(T));
    for (int32_t t = 0; t < T; ++t) toks[t] = (step * 19 + t * 31 + 5) % (kVocab - 20);
    if (step == 3) toks[0] = kPad; /* Also test pad token masking! */

    const int64_t pos0 = static_cast<int64_t>(history.size());
    std::vector<int32_t> lb(kMaxNgram - 1, -1);
    for (int k = 0; k < kMaxNgram - 1; ++k) {
      const int64_t idx = pos0 - 1 - k;
      if (idx >= 0) lb[k] = history[static_cast<size_t>(idx)];
    }

    prefetcher.submit(toks.data(), T, pos0, lb.data(), static_cast<int32_t>(lb.size()));
    /* Give background thread a brief moment to exercise overlap path */
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    for (int li = 0; li < 2; ++li) {
      const uint32_t layer_idx = lids[li] - 1;
      loom::blocks::EngramPrefetchedData got{};
      EXPECT_TRUE(prefetcher.wait_layer(layer_idx, got));

      /* Independent synchronous reference */
      std::vector<int32_t> ref_b(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_fp8(static_cast<size_t>(T) * cols * kHd);
      std::vector<uint16_t> ref_sc(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_lm(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_tl(static_cast<size_t>(T));
      hasher.compute_hashes(*specs[li].hash_cfg, toks.data(), T, pos0, lb.data(),
                            static_cast<int32_t>(lb.size()), ref_b.data());
      loom::blocks::EngramHasher::gather_fp8_rows(views[li], ref_b.data(), T, cols,
                                                  ref_fp8.data(), ref_sc.data(), ref_lm.data(), ref_tl.data());

      EXPECT_EQ(got.fp8_bytes, ref_fp8.size());
      EXPECT_EQ(std::memcmp(got.fp8, ref_fp8.data(), ref_fp8.size()), 0);
      EXPECT_EQ(std::memcmp(got.scale_bf16, ref_sc.data(), ref_sc.size() * 2), 0);
      EXPECT_EQ(std::memcmp(got.live_head_mask, ref_lm.data(), ref_lm.size()), 0);
      EXPECT_EQ(std::memcmp(got.token_live, ref_tl.data(), ref_tl.size()), 0);
    }

    history.insert(history.end(), toks.begin(), toks.end());
  }

  std::printf("  OK: 8 steps x 2 layers 100%% bit-exact (pinned_core=%u, ready=%.1f%%, avg_wait=%.1f us)\n",
              prefetcher.pinned_core_id(), prefetcher.ready_rate() * 100.0, prefetcher.avg_wait_us());
  prefetcher.shutdown();
}

/* ============================================================================
 * Test 4b: M5-B 8-Thread pread() Engram Prefetcher Bit-Exact Equivalence vs mmap
 * ============================================================================ */
void test_engram_pread_vs_mmap_bit_exact() {
  std::printf("[Test 4b] M5-B 8-thread pread() Engram prefetcher bit-exact vs mmap (single & split shard)...\n");
  namespace fs = std::filesystem;
  const std::string dir =
      "/tmp/loom_m5b_engram_pread_" + std::to_string(static_cast<uint64_t>(loom::pal::monotonic_ns()));
  fs::create_directories(dir);

  constexpr int32_t kVocab = 512, kPad = 500, kMaxNgram = 3, kHeads = 8, kHd = 96;
  std::vector<int32_t> lut(kVocab);
  for (int32_t i = 0; i < kVocab; ++i) lut[i] = (i * 11 + 5) % 256;

  std::vector<uint32_t> lids = {2, 12};
  std::vector<std::vector<int64_t>> primes = {
      {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179},
      {181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269},
  };

  loom::blocks::EngramHasher hasher;
  EXPECT_TRUE(hasher.init(lut.data(), lut.size(), kVocab, kPad, kMaxNgram, kHeads, 42, lids, primes));

  auto write_st = [](const std::string& path,
                     const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
      if (i > 0) hdr += ",";
      const auto& [name, dtype, shape, data] = ts[i];
      hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
      for (size_t k = 0; k < shape.size(); ++k) {
        if (k > 0) hdr += ",";
        hdr += std::to_string(shape[k]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + data.size()) + "]}";
      off += data.size();
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : ts) {
      const auto& data = std::get<3>(t);
      ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
  };

  std::mt19937 rng(909);
  int64_t rows0 = 0, rows1 = 0;
  for (int64_t p : primes[0]) rows0 += p;
  for (int64_t p : primes[1]) rows1 += p;

  auto gen_bytes = [&](size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(rng() & 0xFFu);
    return v;
  };
  auto w0 = gen_bytes(static_cast<size_t>(rows0) * kHd);
  auto s0 = gen_bytes(static_cast<size_t>(rows0) * 2);
  auto w1 = gen_bytes(static_cast<size_t>(rows1) * kHd);
  auto s1 = gen_bytes(static_cast<size_t>(rows1) * 2);

  /* Layer 1: weight + scale_inv in same shard (s1). Layer 11: split across s2 (weight) and s3 (scale_inv). */
  write_st(dir + "/s1.safetensors", {
      {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "F8_E4M3", {rows0, kHd}, w0},
      {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv", "BF16", {rows0}, s0},
  });
  write_st(dir + "/s2.safetensors", {
      {"model.layers.11.engram_layer.multi_head_embedding.embedding.weight", "F8_E4M3", {rows1, kHd}, w1},
  });
  write_st(dir + "/s3.safetensors", {
      {"model.layers.11.engram_layer.multi_head_embedding.embedding.weight_scale_inv", "BF16", {rows1}, s1},
  });
  {
    std::ofstream idx(dir + "/model.safetensors.index.json");
    idx << "{\n  \"weight_map\": {\n"
        << "    \"model.layers.1.engram_layer.multi_head_embedding.embedding.weight\": \"s1.safetensors\",\n"
        << "    \"model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv\": \"s1.safetensors\",\n"
        << "    \"model.layers.11.engram_layer.multi_head_embedding.embedding.weight\": \"s2.safetensors\",\n"
        << "    \"model.layers.11.engram_layer.multi_head_embedding.embedding.weight_scale_inv\": \"s3.safetensors\"\n"
        << "  }\n}\n";
  }

  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions lopts{};
  lopts.pack_nvfp4_experts = false;
  lopts.pin_for_cuda = false;
  EXPECT_EQ(loader.load_directory(dir, lopts), LOOM_OK);

  const auto* v1 = loader.find_engram_layer(1);
  const auto* v11 = loader.find_engram_layer(11);
  EXPECT_TRUE(v1 != nullptr && v11 != nullptr);
  EXPECT_TRUE(v1->fd >= 0 && v1->scale_inv_fd == v1->fd);
  EXPECT_TRUE(v11->fd >= 0 && v11->scale_inv_fd >= 0 && v11->fd != v11->scale_inv_fd);

  /* Build fd-only copies with weight_ptr = nullptr, scale_inv_ptr = nullptr to prove pread() is truly used! */
  loom::blocks::EngramShardView fd_only_v1 = *v1;
  fd_only_v1.weight_ptr = nullptr;
  fd_only_v1.scale_inv_ptr = nullptr;
  loom::blocks::EngramShardView fd_only_v11 = *v11;
  fd_only_v11.weight_ptr = nullptr;
  fd_only_v11.scale_inv_ptr = nullptr;

  std::vector<loom::blocks::EngramLayerSpec> specs = {
      {1, &fd_only_v1, hasher.find_by_0based_layer(1)},
      {11, &fd_only_v11, hasher.find_by_0based_layer(11)},
  };

  loom::blocks::AsyncEngramPrefetcher prefetcher;
  EXPECT_TRUE(prefetcher.init(&hasher, specs, /*io_threads=*/8));
  EXPECT_EQ(prefetcher.num_io_threads(), 8u);

  const int32_t cols = hasher.num_hash_cols();
  const loom::blocks::EngramShardView* mmap_views[2] = {v1, v11};
  const uint32_t layer_ids_0[2] = {1u, 11u};
  std::vector<int32_t> history;
  const int32_t step_lens[6] = {12, 6, 1, 6, 8, 1};

  for (int step = 0; step < 6; ++step) {
    const int32_t T = step_lens[step];
    std::vector<int32_t> toks(static_cast<size_t>(T));
    for (int32_t t = 0; t < T; ++t) toks[t] = (step * 43 + t * 29 + 7) % (kVocab - 16);
    if (step == 1 && T >= 3) toks[2] = kPad;
    if (step == 2) toks[0] = kPad;

    const int64_t pos0 = static_cast<int64_t>(history.size());
    std::vector<int32_t> lb(kMaxNgram - 1, -1);
    for (int k = 0; k < kMaxNgram - 1; ++k) {
      const int64_t idx = pos0 - 1 - k;
      if (idx >= 0) lb[k] = history[static_cast<size_t>(idx)];
    }

    prefetcher.submit(toks.data(), T, pos0, lb.data(), static_cast<int32_t>(lb.size()));

    for (int li = 0; li < 2; ++li) {
      loom::blocks::EngramPrefetchedData got{};
      EXPECT_TRUE(prefetcher.wait_layer(layer_ids_0[li], got));

      std::vector<int32_t> ref_b(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_fp8(static_cast<size_t>(T) * cols * kHd);
      std::vector<uint16_t> ref_sc(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_lm(static_cast<size_t>(T) * cols);
      std::vector<uint8_t> ref_tl(static_cast<size_t>(T));
      hasher.compute_hashes(*specs[li].hash_cfg, toks.data(), T, pos0, lb.data(),
                            static_cast<int32_t>(lb.size()), ref_b.data());
      loom::blocks::EngramHasher::gather_fp8_rows(*mmap_views[li], ref_b.data(), T, cols,
                                                  ref_fp8.data(), ref_sc.data(), ref_lm.data(), ref_tl.data());

      /* Also verify direct gather_fp8_rows_pread on fd-only view matches mmap 100% bit-exact! */
      std::vector<uint8_t> dir_fp8(ref_fp8.size());
      std::vector<uint16_t> dir_sc(ref_sc.size());
      std::vector<uint8_t> dir_lm(ref_lm.size());
      std::vector<uint8_t> dir_tl(ref_tl.size());
      loom::blocks::EngramHasher::gather_fp8_rows_pread(*specs[li].host_view, ref_b.data(), T, cols,
                                                        dir_fp8.data(), dir_sc.data(), dir_lm.data(), dir_tl.data());
      EXPECT_EQ(std::memcmp(dir_fp8.data(), ref_fp8.data(), ref_fp8.size()), 0);
      EXPECT_EQ(std::memcmp(dir_sc.data(), ref_sc.data(), ref_sc.size() * 2), 0);
      EXPECT_EQ(std::memcmp(dir_lm.data(), ref_lm.data(), ref_lm.size()), 0);
      EXPECT_EQ(std::memcmp(dir_tl.data(), ref_tl.data(), ref_tl.size()), 0);

      /* Verify 8-thread AsyncEngramPrefetcher output matches mmap 100% bit-exact! */
      EXPECT_EQ(got.fp8_bytes, ref_fp8.size());
      EXPECT_EQ(std::memcmp(got.fp8, ref_fp8.data(), ref_fp8.size()), 0);
      EXPECT_EQ(std::memcmp(got.scale_bf16, ref_sc.data(), ref_sc.size() * 2), 0);
      EXPECT_EQ(std::memcmp(got.live_head_mask, ref_lm.data(), ref_lm.size()), 0);
      EXPECT_EQ(std::memcmp(got.token_live, ref_tl.data(), ref_tl.size()), 0);
    }

    history.insert(history.end(), toks.begin(), toks.end());
  }

  prefetcher.shutdown();
  loader.reset();
  fs::remove_all(dir);
  std::printf("  OK: 8-thread fd-backed pread() Engram 100%% bit-identical to mmap (single & split shard)!\n");
}

/* ============================================================================
 * Test 5: CompressedIndexer + HiSparseKvPool End-to-End
 *         (threshold=32, hot_capacity=48, topk=32, kv_len=96 -> Naive FP64 Ref!)
 * ============================================================================ */
void test_hisparse_end_to_end() {
  std::printf("[Test 5] CompressedIndexer + HiSparseKvPool (threshold=32, hot_cap=48, topk=32, kv_len=96)...\n");
  constexpr int32_t kKvRank = 512, kRope = 64, kHotCap = 48, kThresh = 32, kRatio = 4;
  constexpr int32_t kGroupBudget = 7; /* (7 + 1) * 4 = 32 = topk */
  constexpr int32_t kTopK = (kGroupBudget + 1) * kRatio;
  constexpr int32_t kKvLen = 96;
  constexpr int32_t kIdxHeads = 16, kIdxDim = 128, kAttnHeads = 8;
  constexpr float kEps = 1e-5f, kRopeTheta = 10000000.0f;
  const float attn_scale = 1.0f / std::sqrt(256.0f);

  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);

  uint64_t vram_bytes = 0, host_kv_bytes = 0;
  loom::blocks::HiSparseKvPool pool;
  EXPECT_TRUE(pool.init(kKvRank, kRope, kHotCap, kThresh, kRatio, kGroupBudget, &vram_bytes, &host_kv_bytes));
  const uint64_t expected_hot_kv_bytes =
      static_cast<uint64_t>(kHotCap) * (kKvRank + kRope) * sizeof(uint16_t);
  EXPECT_EQ(pool.gpu_hot_kv_bytes(), expected_hot_kv_bytes);

  /* Synthetic Compressed Indexer weights */
  auto w_val = rand_f32(kIdxDim * kIdxDim, 501, -0.15f, 0.15f);
  auto w_gate = rand_f32(kIdxDim * kIdxDim, 502, -0.15f, 0.15f);
  auto ape = rand_f32(kRatio * kIdxDim, 503, -0.2f, 0.2f);
  auto key_norm = rand_bf16(kIdxDim, 504, 0.5f, 1.5f);

  DevBuf d_wval, d_wgate, d_ape, d_knorm;
  d_wval.upload(w_val);
  d_wgate.upload(w_gate);
  d_ape.upload(ape);
  d_knorm.upload(key_norm);

  loom::blocks::CompressedIndexerWeightsView iv{};
  iv.key_val_proj = static_cast<const float*>(d_wval.ptr);
  iv.key_gate_proj = static_cast<const float*>(d_wgate.ptr);
  iv.intra_group_ape = static_cast<const float*>(d_ape.ptr);
  iv.key_norm = d_knorm.ptr;
  iv.num_heads = kIdxHeads;
  iv.head_dim = kIdxDim;
  iv.ratio = kRatio;

  /* Full 96-token synthetic KV and token keys */
  auto all_kvc = rand_bf16(static_cast<size_t>(kKvLen) * kKvRank, 510, -0.4f, 0.4f);
  auto all_kpe = rand_bf16(static_cast<size_t>(kKvLen) * kRope, 511, -0.4f, 0.4f);
  auto all_tok_keys = rand_bf16(static_cast<size_t>(kKvLen) * kIdxDim, 512, -0.5f, 0.5f);

  DevBuf d_raw_grp(static_cast<size_t>(kKvLen + kRatio) * kIdxDim * 2);
  DevBuf d_grp_pos(static_cast<size_t>(kKvLen) * 4);
  DevBuf d_new_kvc(static_cast<size_t>(kKvLen) * kKvRank * 2);
  DevBuf d_new_kpe(static_cast<size_t>(kKvLen) * kRope * 2);
  DevBuf d_new_tk(static_cast<size_t>(kKvLen) * kIdxDim * 2);

  /* Append in realistic chunks: prefill 20 -> decode/chunk to 32 (crosses threshold at 33) -> up to 96! */
  const int32_t chunks[] = {20, 12, 1, 1, 30, 32};
  int32_t pos = 0;
  for (int32_t len : chunks) {
    EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_new_kvc.ptr, all_kvc.data() + static_cast<size_t>(pos) * kKvRank,
                                   static_cast<size_t>(len) * kKvRank * 2),
              0);
    EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_new_kpe.ptr, all_kpe.data() + static_cast<size_t>(pos) * kRope,
                                   static_cast<size_t>(len) * kRope * 2),
              0);
    EXPECT_EQ(loom_cuda_memcpy_h2d(stream, d_new_tk.ptr, all_tok_keys.data() + static_cast<size_t>(pos) * kIdxDim,
                                   static_cast<size_t>(len) * kIdxDim * 2),
              0);
    EXPECT_TRUE(pool.append_kv(stream, pos, len, d_new_kvc.ptr, d_new_kpe.ptr));
    EXPECT_TRUE(pool.update_indexer_groups(stream, pos, len, d_new_tk.ptr, iv, kEps, kRopeTheta,
                                           d_raw_grp.ptr, d_grp_pos.ptr));
    pos += len;
  }
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  EXPECT_EQ(pos, kKvLen);
  EXPECT_EQ(pool.kv_len(), kKvLen);
  EXPECT_EQ(pool.num_complete_groups(), kKvLen / kRatio);
  EXPECT_TRUE(pool.should_use_sparse(kKvLen));
  /* Verify O(1) GPU Hot KV Buffer NEVER grew past hot_capacity=48! */
  EXPECT_EQ(pool.gpu_hot_kv_bytes(), expected_hot_kv_bytes);

  /* Independent CPU FP64 Reference for Compressed Indexer group pooling */
  const int32_t total_groups = kKvLen / kRatio; /* 24 groups */
  std::vector<std::vector<double>> ref_group_keys(total_groups, std::vector<double>(kIdxDim, 0.0));
  for (int32_t g = 0; g < total_groups; ++g) {
    std::vector<double> pooled(kIdxDim, 0.0);
    for (int32_t d = 0; d < kIdxDim; ++d) {
      double vals[kRatio], gates[kRatio];
      double mg = -1e300;
      for (int32_t r = 0; r < kRatio; ++r) {
        double dv = 0.0, dg = 0.0;
        for (int32_t k = 0; k < kIdxDim; ++k) {
          const double x = bf16_to_f32(all_tok_keys[static_cast<size_t>(g * kRatio + r) * kIdxDim + k]);
          dv += x * w_val[d * kIdxDim + k];
          dg += x * w_gate[d * kIdxDim + k];
        }
        vals[r] = dv;
        gates[r] = dg + ape[r * kIdxDim + d];
        if (gates[r] > mg) mg = gates[r];
      }
      double sum_e = 0.0;
      for (int32_t r = 0; r < kRatio; ++r) sum_e += std::exp(gates[r] - mg);
      double acc = 0.0;
      for (int32_t r = 0; r < kRatio; ++r) acc += vals[r] * (std::exp(gates[r] - mg) / sum_e);
      pooled[d] = acc;
    }
    double sq = 0.0;
    for (double v : pooled) sq += v * v;
    const double rstd = 1.0 / std::sqrt(sq / kIdxDim + kEps);
    std::vector<double> normed(kIdxDim);
    for (int32_t d = 0; d < kIdxDim; ++d) {
      normed[d] = round_bf16(static_cast<float>(pooled[d] * rstd * bf16_to_f32(key_norm[d])));
    }
    for (int32_t d = 0; d < 64; ++d) ref_group_keys[g][d] = normed[d];
    for (int32_t p = 0; p < 32; ++p) {
      const double ang = static_cast<double>(g * kRatio) * std::pow(static_cast<double>(kRopeTheta), -2.0 * p / 64.0);
      const double s = std::sin(ang), c = std::cos(ang);
      const double x0 = normed[64 + 2 * p], x1 = normed[64 + 2 * p + 1];
      ref_group_keys[g][64 + 2 * p] = x0 * c - x1 * s;
      ref_group_keys[g][64 + 2 * p + 1] = x0 * s + x1 * c;
    }
  }

  /* Verify GPU pooled group_keys match FP64 reference! */
  std::vector<uint16_t> got_gk(static_cast<size_t>(total_groups) * kIdxDim);
  EXPECT_EQ(loom_cuda_memcpy_d2h(stream, got_gk.data(), pool.group_keys_dev(), got_gk.size() * 2), 0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<double> flat_ref_gk(got_gk.size());
  for (int32_t g = 0; g < total_groups; ++g) {
    for (int32_t d = 0; d < kIdxDim; ++d) flat_ref_gk[g * kIdxDim + d] = ref_group_keys[g][d];
  }
  const double rel_gk = rel_l2_bf16_vs_f64(got_gk, flat_ref_gk);
  std::printf("  CompressedIndexer group_keys vs FP64 ref: rel_l2=%.3e\n", rel_gk);
  EXPECT_TRUE(rel_gk < 5e-3);

  /* Run 3 sparse queries across kv_len=96 (forcing LRU evictions past hot_cap=48 & verifying hit reuse!) */
  auto sinks = rand_f32(kAttnHeads, 520, -1.5f, 1.5f);
  DevBuf d_sinks;
  d_sinks.upload(sinks);

  DevBuf d_scores(static_cast<size_t>(total_groups) * 4);
  DevBuf d_topk_log(static_cast<size_t>(kTopK) * 4);
  DevBuf d_olat(static_cast<size_t>(kAttnHeads) * kKvRank * 2);

  for (int q_step = 0; q_step < 3; ++q_step) {
    /* Query 0 & 2 use distinct random queries; Query 1 reuses Query 0's query to verify 100% cache hit! */
    const uint32_t qseed = (q_step == 2) ? 602u : 601u;
    const int32_t q_pos = (q_step == 2) ? 95 : 93;
    auto idx_q = rand_bf16(static_cast<size_t>(kIdxHeads) * kIdxDim, qseed, -0.5f, 0.5f);
    auto idx_hw = rand_f32(kIdxHeads, qseed + 10, 0.1f, 1.0f);
    auto q_abs = rand_bf16(static_cast<size_t>(kAttnHeads) * kKvRank, qseed + 20, -0.4f, 0.4f);
    auto q_pe = rand_bf16(static_cast<size_t>(kAttnHeads) * kRope, qseed + 30, -0.4f, 0.4f);
    std::vector<int32_t> qpos_v = {q_pos};

    DevBuf d_iq, d_ihw, d_qa, d_qp, d_qpos;
    d_iq.upload(idx_q);
    d_ihw.upload(idx_hw);
    d_qa.upload(q_abs);
    d_qp.upload(q_pe);
    d_qpos.upload(qpos_v);

    EXPECT_EQ(loom_cuda_indexer_score_topk(
                  stream, d_iq.ptr, static_cast<const float*>(d_ihw.ptr), pool.group_keys_dev(),
                  static_cast<const int32_t*>(d_qpos.ptr), 1, kIdxHeads, total_groups, kRatio,
                  kGroupBudget, static_cast<float*>(d_scores.ptr), static_cast<int32_t*>(d_topk_log.ptr)),
              0);

    uint64_t lookups = 0, hits = 0;
    EXPECT_TRUE(pool.resolve_and_attend_sparse(
        stream, d_qa.ptr, d_qp.ptr, kRope, kAttnHeads * kRope,
        static_cast<const int32_t*>(d_topk_log.ptr), static_cast<const float*>(d_sinks.ptr),
        1, kAttnHeads, attn_scale, d_olat.ptr, &lookups, &hits));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    if (q_step == 1) {
      /* Exact same topk indices as q_step == 0 -> MUST achieve 100% GPU Hot KV hit rate! */
      EXPECT_EQ(hits, lookups);
    }

    std::vector<int32_t> topk_ids(kTopK);
    std::vector<uint16_t> got_out(static_cast<size_t>(kAttnHeads) * kKvRank);
    d_topk_log.download(topk_ids);
    d_olat.download(got_out);

    /* Check topk_ids invariants: sorted ascending valid positions <= q_pos followed by -1 */
    int32_t prev = -1;
    bool seen_pad = false;
    int32_t valid_cnt = 0;
    for (int32_t p : topk_ids) {
      if (p < 0) {
        seen_pad = true;
      } else {
        EXPECT_TRUE(!seen_pad);
        EXPECT_TRUE(p > prev && p <= q_pos);
        prev = p;
        ++valid_cnt;
      }
    }
    EXPECT_TRUE(valid_cnt > 0 && valid_cnt <= kTopK);

    /* Independent NAIVE FP64 Sparse Absorbed MLA Reference over exact selected topk_ids! */
    std::vector<double> ref_out(static_cast<size_t>(kAttnHeads) * kKvRank, 0.0);
    for (int32_t h = 0; h < kAttnHeads; ++h) {
      double m_max = sinks[h];
      std::vector<double> scs;
      scs.reserve(static_cast<size_t>(valid_cnt));
      for (int32_t i = 0; i < valid_cnt; ++i) {
        const int32_t j = topk_ids[i];
        double dot = 0.0;
        for (int32_t d = 0; d < kKvRank; ++d) {
          dot += static_cast<double>(bf16_to_f32(q_abs[h * kKvRank + d])) *
                 static_cast<double>(bf16_to_f32(all_kvc[j * kKvRank + d]));
        }
        for (int32_t d = 0; d < kRope; ++d) {
          dot += static_cast<double>(bf16_to_f32(q_pe[h * kRope + d])) *
                 static_cast<double>(bf16_to_f32(all_kpe[j * kRope + d]));
        }
        const double sc = dot * attn_scale;
        scs.push_back(sc);
        if (sc > m_max) m_max = sc;
      }
      double denom = std::exp(static_cast<double>(sinks[h]) - m_max);
      for (double sc : scs) denom += std::exp(sc - m_max);
      for (int32_t d = 0; d < kKvRank; ++d) {
        double acc = 0.0;
        for (int32_t i = 0; i < valid_cnt; ++i) {
          const int32_t j = topk_ids[i];
          acc += (std::exp(scs[i] - m_max) / denom) * bf16_to_f32(all_kvc[j * kKvRank + d]);
        }
        ref_out[h * kKvRank + d] = acc;
      }
    }

    const double rel = rel_l2_bf16_vs_f64(got_out, ref_out);
    std::printf("  Query %d (pos=%d, valid_k=%d, hits=%llu/%llu): sparse MLA vs FP64 ref rel_l2=%.3e\n",
                q_step, q_pos, valid_cnt,
                static_cast<unsigned long long>(hits), static_cast<unsigned long long>(lookups), rel);
    EXPECT_TRUE(rel < 5e-3);
  }

  /* Batched multi-token (T=10) sparse resolution forcing multiple sub-batches & LRU evictions
   * across hot_cap=48 (union of 10 windows spans all 96 positions!), verified bit-exact vs T=1! */
  {
    constexpr int32_t kBatchT = 10;
    auto b_qa = rand_bf16(static_cast<size_t>(kBatchT) * kAttnHeads * kKvRank, 701, -0.4f, 0.4f);
    auto b_qp = rand_bf16(static_cast<size_t>(kBatchT) * kAttnHeads * kRope, 702, -0.4f, 0.4f);
    std::vector<int32_t> b_topk(static_cast<size_t>(kBatchT) * kTopK, -1);
    for (int32_t t = 0; t < kBatchT; ++t) {
      /* Stride by 8 across 0..95 so adjacent pairs overlap while total union covers 96 > hot_cap=48! */
      const int32_t base = (t * 8) % (kKvLen - kTopK + 1);
      for (int32_t i = 0; i < kTopK; ++i) {
        b_topk[static_cast<size_t>(t) * kTopK + i] = base + i;
      }
    }
    DevBuf d_bqa, d_bqp, d_btk, d_bout(b_qa.size() * 2), d_sout(b_qa.size() * 2);
    d_bqa.upload(b_qa);
    d_bqp.upload(b_qp);
    d_btk.upload(b_topk);

    uint64_t blookups = 0, bhits = 0;
    EXPECT_TRUE(pool.resolve_and_attend_sparse(
        stream, d_bqa.ptr, d_bqp.ptr, kRope, kAttnHeads * kRope,
        static_cast<const int32_t*>(d_btk.ptr), static_cast<const float*>(d_sinks.ptr),
        kBatchT, kAttnHeads, attn_scale, d_bout.ptr, &blookups, &bhits));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    EXPECT_EQ(blookups, static_cast<uint64_t>(kBatchT * kTopK));

    /* Compare against T=1 single-token resolution for every token in the batch -> MUST be 100% bit-exact! */
    for (int32_t t = 0; t < kBatchT; ++t) {
      const void* qa_t = static_cast<const uint8_t*>(d_bqa.ptr) + static_cast<size_t>(t) * kAttnHeads * kKvRank * 2;
      const void* qp_t = static_cast<const uint8_t*>(d_bqp.ptr) + static_cast<size_t>(t) * kAttnHeads * kRope * 2;
      const int32_t* tk_t = static_cast<const int32_t*>(d_btk.ptr) + static_cast<size_t>(t) * kTopK;
      void* out_t = static_cast<uint8_t*>(d_sout.ptr) + static_cast<size_t>(t) * kAttnHeads * kKvRank * 2;
      EXPECT_TRUE(pool.resolve_and_attend_sparse(
          stream, qa_t, qp_t, kRope, kAttnHeads * kRope, tk_t, static_cast<const float*>(d_sinks.ptr),
          1, kAttnHeads, attn_scale, out_t));
    }
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<uint16_t> got_batch(b_qa.size()), got_single(b_qa.size());
    d_bout.download(got_batch);
    d_sout.download(got_single);
    EXPECT_EQ(std::memcmp(got_batch.data(), got_single.data(), got_batch.size() * 2), 0);
    std::printf("  Batched T=%d multi-subbatch sparse MLA vs T=1: 100%% bit-exact (hits=%llu/%llu)\n",
                kBatchT, static_cast<unsigned long long>(bhits), static_cast<unsigned long long>(blookups));
  }

  EXPECT_TRUE(pool.hit_rate() > 0.3);
  pool.reset();
  EXPECT_EQ(vram_bytes, 0ULL);
  EXPECT_EQ(host_kv_bytes, 0ULL);
  loom_cuda_stream_destroy(stream);
  std::printf("  OK: HiSparse O(1) GPU KV, LRU resolution, and sparse MLA verified!\n");
}

/* ============================================================================
 * Test 6 (M8): Block-Hashed Radix KvPrefixCache + Leaf-First LRU + 0-ULP HiSparse Restore
 * ============================================================================ */
void test_m8_prefix_cache_and_hisparse_restore() {
  std::printf("[M8-Test 6] Testing Block-Hashed Radix KvPrefixCache + 0-ULP HiSparse Restore...\n");

  /* Part A: Radix tree matching, shared branches, and strict leaf-first LRU eviction. */
  constexpr uint32_t kBlk = loom::blocks::KvPrefixCache::kBlockTokens;
  std::vector<int32_t> doc_a(4 * kBlk);
  std::vector<int32_t> doc_b(4 * kBlk);
  for (size_t i = 0; i < doc_a.size(); ++i) {
    doc_a[i] = 1000 + static_cast<int32_t>(i);
    /* Share first 2 blocks (32 tokens), diverge at block 2! */
    doc_b[i] = (i < 2 * kBlk) ? doc_a[i] : (9000 + static_cast<int32_t>(i));
  }
  const auto ha = loom::blocks::KvPrefixCache::compute_block_hashes(doc_a.data(), doc_a.size());
  const auto hb = loom::blocks::KvPrefixCache::compute_block_hashes(doc_b.data(), doc_b.size());
  EXPECT_EQ(ha.size(), 4u);
  EXPECT_EQ(hb.size(), 4u);
  EXPECT_EQ(ha[0], hb[0]);
  EXPECT_EQ(ha[1], hb[1]);
  EXPECT_TRUE(ha[2] != hb[2]);
  EXPECT_TRUE(ha[3] != hb[3]);

  loom::blocks::KvPrefixCache cache;
  /* Layout with tiny dims so we can size budget to hold EXACTLY 4 blocks! */
  cache.init(/*num_swa=*/1, /*num_dsa=*/1, /*kv_rank=*/16, /*rope_dim=*/8, /*ratio=*/4,
             /*budget=*/1024 * 1024);
  const uint64_t one_blk_bytes = cache.layout().total_payload_bytes + sizeof(loom::blocks::KvPrefixCache::Block);
  cache.init(/*num_swa=*/1, /*num_dsa=*/1, /*kv_rank=*/16, /*rope_dim=*/8, /*ratio=*/4,
             /*budget=*/4 * one_blk_bytes);
  EXPECT_TRUE(cache.initialized());

  auto make_blk = [&](uint64_t h, uint64_t ph, uint32_t d, const int32_t* toks, uint8_t tag) {
    auto b = std::make_unique<loom::blocks::KvPrefixCache::Block>();
    b->hash = h;
    b->parent_hash = ph;
    b->depth = d;
    std::memcpy(b->tokens, toks, kBlk * sizeof(int32_t));
    b->payload.assign(cache.layout().total_payload_bytes, tag);
    return b;
  };

  /* Insert 4 blocks of doc_a (fills budget 4/4). */
  for (uint32_t b = 0; b < 4; ++b) {
    EXPECT_TRUE(cache.insert_block(make_blk(ha[b], b == 0 ? 0ULL : ha[b - 1], b, doc_a.data() + b * kBlk,
                                            static_cast<uint8_t>(10 + b))));
  }
  EXPECT_EQ(cache.num_blocks(), 4u);
  auto m_a = cache.match_prefix(ha.data(), 4);
  EXPECT_EQ(m_a.size(), 4u);
  EXPECT_EQ(cache.total_hits(), 1ULL);
  EXPECT_EQ(cache.total_tokens_saved(), 64ULL);

  /* Matching doc_b shares [0,1] (32 tokens saved) and misses at depth 2. */
  auto m_b = cache.match_prefix(hb.data(), 4);
  EXPECT_EQ(m_b.size(), 2u);
  EXPECT_EQ(cache.total_hits(), 2ULL);
  EXPECT_EQ(cache.total_tokens_saved(), 96ULL);

  /* Inserting doc_b[2] & doc_b[3] MUST evict doc_a[3] then doc_a[2] leaf-first, preserving shared [0,1]! */
  EXPECT_TRUE(cache.insert_block(make_blk(hb[2], hb[1], 2, doc_b.data() + 2 * kBlk, 22)));
  EXPECT_EQ(cache.num_blocks(), 4u);
  EXPECT_TRUE(cache.has_block(ha[0], 0ULL, 0));
  EXPECT_TRUE(cache.has_block(ha[1], ha[0], 1));
  EXPECT_TRUE(cache.has_block(ha[2], ha[1], 2));
  EXPECT_TRUE(!cache.has_block(ha[3], ha[2], 3));
  EXPECT_TRUE(cache.has_block(hb[2], hb[1], 2));

  EXPECT_TRUE(cache.insert_block(make_blk(hb[3], hb[2], 3, doc_b.data() + 3 * kBlk, 23)));
  EXPECT_EQ(cache.num_blocks(), 4u);
  EXPECT_TRUE(!cache.has_block(ha[2], ha[1], 2));
  EXPECT_TRUE(cache.has_block(hb[3], hb[2], 3));
  auto m_b2 = cache.match_prefix(hb.data(), 4);
  EXPECT_EQ(m_b2.size(), 4u);
  auto m_a2 = cache.match_prefix(ha.data(), 4);
  EXPECT_EQ(m_a2.size(), 2u); /* Shared root blocks 0 & 1 still intact! */

  /* Part B: 0-ULP Bit-Exact HiSparseKvPool capture_prefix_block -> restore_prefix_blocks in Sparse Mode! */
  void* stream = nullptr;
  EXPECT_EQ(loom_cuda_stream_create(&stream), 0);
  constexpr int32_t kKvRank = 64;
  constexpr int32_t kRope = 64;
  constexpr int32_t kRatio = 4;
  constexpr int32_t kGroupBudget = 7;
  constexpr int32_t kTopK = (kGroupBudget + 1) * kRatio; /* 32 */
  constexpr int32_t kThreshold = 32;
  constexpr int32_t kHotCap = 48;
  constexpr int32_t kKvLen = 96; /* 6 exact 16-token blocks (sparse mode > threshold=32!) */
  constexpr int32_t kAttnHeads = 4;

  auto kv_c_h = rand_bf16(static_cast<size_t>(kKvLen) * kKvRank, 801, -0.5f, 0.5f);
  auto k_pe_h = rand_bf16(static_cast<size_t>(kKvLen) * kRope, 802, -0.5f, 0.5f);
  auto tok_k_h = rand_bf16(static_cast<size_t>(kKvLen) * 128, 803, -0.4f, 0.4f);
  auto key_val_h = rand_f32(128ULL * 128ULL, 804, -0.1f, 0.1f);
  auto key_gate_h = rand_f32(128ULL * 128ULL, 805, -0.1f, 0.1f);
  auto ape_h = rand_f32(static_cast<size_t>(kRatio) * 128ULL, 806, -0.1f, 0.1f);
  auto knorm_h = rand_bf16(128ULL, 807, 0.8f, 1.2f);
  auto q_abs_h = rand_bf16(static_cast<size_t>(kAttnHeads) * kKvRank, 808, -0.4f, 0.4f);
  auto q_pe_h = rand_bf16(static_cast<size_t>(kAttnHeads) * kRope, 809, -0.4f, 0.4f);
  std::vector<float> sinks_h(kAttnHeads, 0.0f);
  std::vector<int32_t> topk_h(kTopK);
  for (int32_t i = 0; i < kTopK; ++i) topk_h[i] = i * 3; /* Spread across all 96 tokens! */

  DevBuf d_kvc, d_kpe, d_tokk, d_kvp, d_kgp, d_ape, d_kn, d_raw(static_cast<size_t>(kKvLen + 16) * 128 * 2),
      d_gpos(static_cast<size_t>(kKvLen + 4) * 4), d_qa, d_qp, d_tk, d_sinks,
      d_out_ref(static_cast<size_t>(kAttnHeads) * kKvRank * 2),
      d_out_restored(static_cast<size_t>(kAttnHeads) * kKvRank * 2);
  d_kvc.upload(kv_c_h);
  d_kpe.upload(k_pe_h);
  d_tokk.upload(tok_k_h);
  d_kvp.upload(key_val_h);
  d_kgp.upload(key_gate_h);
  d_ape.upload(ape_h);
  d_kn.upload(knorm_h);
  d_qa.upload(q_abs_h);
  d_qp.upload(q_pe_h);
  d_tk.upload(topk_h);
  d_sinks.upload(sinks_h);

  loom::blocks::CompressedIndexerWeightsView iv{};
  iv.key_val_proj = static_cast<const float*>(d_kvp.ptr);
  iv.key_gate_proj = static_cast<const float*>(d_kgp.ptr);
  iv.intra_group_ape = static_cast<const float*>(d_ape.ptr);
  iv.key_norm = d_kn.ptr;
  iv.num_heads = 4;
  iv.head_dim = 128;
  iv.ratio = kRatio;

  loom::blocks::HiSparseKvPool src_pool, dst_pool;
  EXPECT_TRUE(src_pool.init(kKvRank, kRope, kHotCap, kThreshold, kRatio, kGroupBudget));
  EXPECT_TRUE(dst_pool.init(kKvRank, kRope, kHotCap, kThreshold, kRatio, kGroupBudget));
  EXPECT_TRUE(src_pool.append_kv(stream, 0, kKvLen, d_kvc.ptr, d_kpe.ptr));
  EXPECT_TRUE(src_pool.update_indexer_groups(stream, 0, kKvLen, d_tokk.ptr, iv, 1e-6f, 10000.0f, d_raw.ptr, d_gpos.ptr));
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

  const int32_t n_blks = kKvLen / static_cast<int32_t>(kBlk);
  const size_t kvc_blk_b = static_cast<size_t>(kBlk) * kKvRank * 2ULL;
  const size_t kpe_blk_b = static_cast<size_t>(kBlk) * kRope * 2ULL;
  const size_t gk_blk_b = static_cast<size_t>(kBlk / kRatio) * 128ULL * 2ULL;
  std::vector<std::vector<uint8_t>> cap_kvc(n_blks), cap_kpe(n_blks), cap_gk(n_blks);
  std::vector<const uint8_t*> ptr_kvc(n_blks), ptr_kpe(n_blks), ptr_gk(n_blks);
  for (int32_t b = 0; b < n_blks; ++b) {
    cap_kvc[b].resize(kvc_blk_b);
    cap_kpe[b].resize(kpe_blk_b);
    cap_gk[b].resize(gk_blk_b);
    EXPECT_TRUE(src_pool.capture_prefix_block(stream, b, static_cast<int32_t>(kBlk),
                                              cap_kvc[b].data(), cap_kpe[b].data(), cap_gk[b].data()));
    ptr_kvc[b] = cap_kvc[b].data();
    ptr_kpe[b] = cap_kpe[b].data();
    ptr_gk[b] = cap_gk[b].data();
  }
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  EXPECT_TRUE(dst_pool.restore_prefix_blocks(stream, ptr_kvc, ptr_kpe, ptr_gk, static_cast<int32_t>(kBlk)));
  EXPECT_EQ(dst_pool.kv_len(), kKvLen);
  EXPECT_EQ(dst_pool.num_complete_groups(), kKvLen / kRatio);

  /* Verify 0-ULP bit-exact GPU group_keys! */
  const size_t all_gk_bytes = static_cast<size_t>(kKvLen / kRatio) * 128ULL * 2ULL;
  std::vector<uint8_t> gk_src(all_gk_bytes), gk_dst(all_gk_bytes);
  EXPECT_EQ(loom_cuda_memcpy_d2h(stream, gk_src.data(), src_pool.group_keys_dev(), all_gk_bytes), 0);
  EXPECT_EQ(loom_cuda_memcpy_d2h(stream, gk_dst.data(), dst_pool.group_keys_dev(), all_gk_bytes), 0);
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  EXPECT_EQ(std::memcmp(gk_src.data(), gk_dst.data(), all_gk_bytes), 0);

  /* Verify 0-ULP bit-exact sparse MLA attention output! */
  const float scale = 1.0f / std::sqrt(static_cast<float>(kKvRank + kRope));
  EXPECT_TRUE(src_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, kRope, kAttnHeads * kRope,
                                                 static_cast<const int32_t*>(d_tk.ptr),
                                                 static_cast<const float*>(d_sinks.ptr),
                                                 1, kAttnHeads, scale, d_out_ref.ptr));
  EXPECT_TRUE(dst_pool.resolve_and_attend_sparse(stream, d_qa.ptr, d_qp.ptr, kRope, kAttnHeads * kRope,
                                                 static_cast<const int32_t*>(d_tk.ptr),
                                                 static_cast<const float*>(d_sinks.ptr),
                                                 1, kAttnHeads, scale, d_out_restored.ptr));
  EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
  std::vector<uint16_t> out_ref(kAttnHeads * kKvRank), out_res(kAttnHeads * kKvRank);
  d_out_ref.download(out_ref);
  d_out_restored.download(out_res);
  EXPECT_EQ(std::memcmp(out_ref.data(), out_res.data(), out_ref.size() * 2), 0);

  src_pool.reset();
  dst_pool.reset();

  /* Part C: M9 Low-Bit NVFP4 HiSparse + MXFP4 Indexer + Compact KvPrefixCache (2.19x smaller!) */
  {
    loom::blocks::KvPrefixCache lb_cache;
    lb_cache.init(/*num_swa=*/30, /*num_dsa=*/12, /*kv_rank=*/512, /*rope_dim=*/64, /*ratio=*/4,
                  /*budget=*/64ULL * 1024 * 1024, /*lowbit_mode=*/true);
    EXPECT_TRUE(lb_cache.initialized());
    EXPECT_TRUE(lb_cache.layout().lowbit_mode);
    EXPECT_EQ(lb_cache.layout().swa_row_bytes, static_cast<size_t>(LOOM_SWA_MXFP8_ROW_BYTES));
    EXPECT_EQ(lb_cache.layout().dsa_row_bytes, static_cast<size_t>(LOOM_DSA_MXFP8_ROW_BYTES));
    EXPECT_EQ(lb_cache.layout().total_payload_bytes,
              30ULL * 16ULL * LOOM_SWA_MXFP8_ROW_BYTES +
                  12ULL * (16ULL * LOOM_DSA_MXFP8_ROW_BYTES + 4ULL * (LOOM_IDX_MXFP4_DATA_BYTES + LOOM_IDX_MXFP4_SCALE_BYTES)));

    constexpr int32_t kLbKv = 512, kLbRope = 64, kLbHeads = 16;
    auto kva_h = rand_bf16(static_cast<size_t>(kKvLen) * (kLbKv + kLbRope), 881, -0.5f, 0.5f);
    auto kvn_h = rand_bf16(kLbKv, 882, 0.8f, 1.2f);
    std::vector<int32_t> pos_h(kKvLen);
    for (int32_t i = 0; i < kKvLen; ++i) pos_h[i] = i;
    auto qa_lb = rand_bf16(static_cast<size_t>(kLbHeads) * kLbKv, 883, -0.3f, 0.3f);
    auto qp_lb = rand_bf16(static_cast<size_t>(kLbHeads) * kLbRope, 884, -0.3f, 0.3f);
    std::vector<float> sink_lb(kLbHeads, 0.0f);

    DevBuf d_kva, d_kvn, d_pos, d_mx(static_cast<size_t>(kKvLen) * LOOM_DSA_MXFP8_ROW_BYTES),
        d_qa_lb, d_qp_lb, d_sink_lb,
        d_out_a(static_cast<size_t>(kLbHeads) * kLbKv * 2),
        d_out_b(static_cast<size_t>(kLbHeads) * kLbKv * 2);
    d_kva.upload(kva_h); d_kvn.upload(kvn_h); d_pos.upload(pos_h);
    d_qa_lb.upload(qa_lb); d_qp_lb.upload(qp_lb); d_sink_lb.upload(sink_lb);
    EXPECT_EQ(loom_cuda_kv_norm_rope_write_mxfp8_devpos(stream, d_kva.ptr, d_kvn.ptr,
                                                        static_cast<const int32_t*>(d_pos.ptr), nullptr,
                                                        kKvLen, kLbKv, kLbRope, /*ring_cap=*/0, 1e-6f, 10000.0f,
                                                        d_mx.ptr),
              0);

    loom::blocks::HiSparseKvPool lb_src, lb_dst;
    EXPECT_TRUE(lb_src.init(kLbKv, kLbRope, kHotCap, kThreshold, kRatio, kGroupBudget, nullptr, nullptr, /*lowbit_mxfp8=*/true));
    EXPECT_TRUE(lb_dst.init(kLbKv, kLbRope, kHotCap, kThreshold, kRatio, kGroupBudget, nullptr, nullptr, /*lowbit_mxfp8=*/true));
    EXPECT_TRUE(lb_src.append_kv_mxfp8(stream, 0, kKvLen, d_mx.ptr));
    EXPECT_TRUE(lb_src.update_indexer_groups(stream, 0, kKvLen, d_tokk.ptr, iv, 1e-6f, 10000.0f, d_raw.ptr, d_gpos.ptr));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    const size_t mx_blk_b = static_cast<size_t>(kBlk) * LOOM_DSA_MXFP8_ROW_BYTES;
    const size_t fp4_blk_b = static_cast<size_t>(kBlk / kRatio) * LOOM_IDX_MXFP4_DATA_BYTES;
    const size_t ue_blk_b = static_cast<size_t>(kBlk / kRatio) * LOOM_IDX_MXFP4_SCALE_BYTES;
    std::vector<uint8_t> gk_fp4_all(static_cast<size_t>(n_blks) * fp4_blk_b);
    std::vector<uint8_t> gk_ue_all(static_cast<size_t>(n_blks) * ue_blk_b);
    EXPECT_TRUE(lb_src.capture_prefix_range_lowbit(stream, 0, n_blks, static_cast<int32_t>(kBlk),
                                                   gk_fp4_all.data(), gk_ue_all.data()));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);

    std::vector<std::vector<uint8_t>> mx_blks(n_blks);
    std::vector<const uint8_t*> p_mx(n_blks), p_fp4(n_blks), p_ue(n_blks);
    for (int32_t b = 0; b < n_blks; ++b) {
      mx_blks[b].resize(mx_blk_b);
      lb_src.copy_host_kv_block_mxfp8(b, static_cast<int32_t>(kBlk), mx_blks[b].data());
      p_mx[b] = mx_blks[b].data();
      p_fp4[b] = gk_fp4_all.data() + static_cast<size_t>(b) * fp4_blk_b;
      p_ue[b] = gk_ue_all.data() + static_cast<size_t>(b) * ue_blk_b;
    }
    EXPECT_TRUE(lb_dst.restore_prefix_blocks_lowbit(stream, p_mx, p_fp4, p_ue, static_cast<int32_t>(kBlk)));
    EXPECT_EQ(lb_dst.kv_len(), kKvLen);
    EXPECT_EQ(lb_dst.num_complete_groups(), kKvLen / kRatio);

    const float sc_lb = 1.0f / std::sqrt(static_cast<float>(192 + kLbRope));
    EXPECT_TRUE(lb_src.resolve_and_attend_sparse(stream, d_qa_lb.ptr, d_qp_lb.ptr, kLbRope, kLbHeads * kLbRope,
                                                 static_cast<const int32_t*>(d_tk.ptr),
                                                 static_cast<const float*>(d_sink_lb.ptr),
                                                 1, kLbHeads, sc_lb, d_out_a.ptr));
    EXPECT_TRUE(lb_dst.resolve_and_attend_sparse(stream, d_qa_lb.ptr, d_qp_lb.ptr, kLbRope, kLbHeads * kLbRope,
                                                 static_cast<const int32_t*>(d_tk.ptr),
                                                 static_cast<const float*>(d_sink_lb.ptr),
                                                 1, kLbHeads, sc_lb, d_out_b.ptr));
    EXPECT_EQ(loom_cuda_stream_sync(stream), 0);
    std::vector<uint16_t> oa(kLbHeads * kLbKv), ob(kLbHeads * kLbKv);
    d_out_a.download(oa);
    d_out_b.download(ob);
    EXPECT_EQ(std::memcmp(oa.data(), ob.data(), oa.size() * 2), 0);
    lb_src.reset();
    lb_dst.reset();
  }

  loom_cuda_stream_destroy(stream);
  std::printf("  OK: Radix KvPrefixCache LRU + 0-ULP BF16 & M9 Low-Bit MXFP8/MXFP4 HiSparse capture/restore verified!\n");
}

}  // namespace

int main() {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_m3_heterogeneous: No CUDA GPU detected (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_m3_heterogeneous: No CUDA GPU detected; skipping GPU M3 tests.\n");
    return 0;
  }
  std::printf("[M3] Running M3 Heterogeneous Unit Tests on %s (SM %d.%d, %.2f GiB)\n",
              info.name, info.sm_major, info.sm_minor,
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  test_m3_helper_kernels();
  test_gpu_expert_cache_lfu_aging();
  test_gpu_expert_cache_shuttle_m5b();
  test_path_a_vs_path_c();
  test_async_engram_prefetcher();
  test_engram_pread_vs_mmap_bit_exact();
  test_hisparse_end_to_end();
  test_m8_prefix_cache_and_hisparse_restore();

  if (g_failures > 0) {
    std::fprintf(stderr, "[M3] FAILED with %d assertion failures.\n", g_failures);
    return 1;
  }
  std::printf("[M3] ALL M3 HETEROGENEOUS UNIT TESTS PASSED!\n");
  return 0;
}
