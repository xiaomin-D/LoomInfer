#include "loader/safetensors_loader.hpp"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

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

#define CUDA_CHECK(expr)                                                                         \
  do {                                                                                           \
    cudaError_t _e = (expr);                                                                     \
    if (_e != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,           \
                   cudaGetErrorString(_e));                                                      \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

/* Independent CPU FP4 E2M1 decoder (4-bit nibble -> float). */
inline float decode_fp4_e2m1(uint8_t nibble) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nibble & 0x0Fu];
}

/* Independent CPU OCP FP8 UE4M3 / positive E4M3 decoder (bias=7, no inf, 0x7F/0xFF=NaN). */
inline float decode_ue4m3(uint8_t bits) {
  uint32_t exp = (bits >> 3) & 0x0Fu;
  uint32_t mant = bits & 0x07u;
  if (bits == 0x7Fu || bits == 0xFFu) return NAN;
  /* Positive E4M3 has sign bit 0 (0..126); UE4M3 uses bit 7 == 0 for [0, 448]. */
  if (exp == 0) {
    return std::ldexp(static_cast<float>(mant), -9); /* 2^-6 * (mant / 8) */
  }
  return std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

/* Exact power-of-two / clean E4M3 scale encodings (strictly finite positive, no NaN). */
uint8_t encode_clean_ue4m3(int idx) {
  static constexpr uint8_t kScales[12] = {
      0x20, /* 0.125 */
      0x28, /* 0.25  */
      0x2C, /* 0.375 */
      0x30, /* 0.5   */
      0x34, /* 0.75  */
      0x38, /* 1.0   */
      0x3A, /* 1.25  */
      0x3C, /* 1.5   */
      0x40, /* 2.0   */
      0x44, /* 3.0   */
      0x48, /* 4.0   */
      0x50, /* 8.0   */
  };
  return kScales[idx % 12];
}

inline float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

inline __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

/* Independent CPU reference for Sm1xxBlkScaledConfig swizzle offset. */
size_t cpu_swizzle_offset(int32_t row, int32_t k_sf, int32_t k_tiles) {
  const int32_t m_tile = row / 128;
  const int32_t m_rem = row % 128;
  const int32_t r0 = m_rem % 32;
  const int32_t r1 = m_rem / 32;
  const int32_t k_tile = k_sf / 4;
  const int32_t k_in = k_sf % 4;
  return (static_cast<size_t>(m_tile) * static_cast<size_t>(k_tiles) + static_cast<size_t>(k_tile)) * 512ULL +
         static_cast<size_t>(r0) * 16ULL + static_cast<size_t>(r1) * 4ULL + static_cast<size_t>(k_in);
}

/* Independent CPU reference: D[m, n] = bf16(alpha * sum_k (A[m,k] * sA[m,k/16]) * (W[n,k] * sW[n,k/16])). */
void cpu_nvfp4_gemm_ref(
    const uint8_t* A_packed,
    const uint8_t* sA_linear,
    const uint8_t* W_packed,
    const uint8_t* sW_linear,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    std::vector<float>& out_f32) {
  out_f32.assign(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0f);
  const int32_t k_bytes = k / 2;
  const int32_t k_sf = k / 16;

  /* Pre-dequantize A and W rows to FP32 so large K=1536 reference runs fast on CPU. */
  std::vector<float> A_deq(static_cast<size_t>(m) * static_cast<size_t>(k));
  for (int32_t i = 0; i < m; ++i) {
    const uint8_t* a_row = A_packed + static_cast<size_t>(i) * k_bytes;
    const uint8_t* sa_row = sA_linear + static_cast<size_t>(i) * k_sf;
    float* dst = A_deq.data() + static_cast<size_t>(i) * k;
    for (int32_t blk = 0; blk < k_sf; ++blk) {
      const float sc = decode_ue4m3(sa_row[blk]);
      for (int32_t b = 0; b < 8; ++b) {
        const uint8_t byte = a_row[blk * 8 + b];
        dst[blk * 16 + b * 2 + 0] = decode_fp4_e2m1(byte & 0x0Fu) * sc;
        dst[blk * 16 + b * 2 + 1] = decode_fp4_e2m1((byte >> 4) & 0x0Fu) * sc;
      }
    }
  }

  std::vector<float> W_deq(static_cast<size_t>(n) * static_cast<size_t>(k));
  for (int32_t j = 0; j < n; ++j) {
    const uint8_t* w_row = W_packed + static_cast<size_t>(j) * k_bytes;
    const uint8_t* sw_row = sW_linear + static_cast<size_t>(j) * k_sf;
    float* dst = W_deq.data() + static_cast<size_t>(j) * k;
    for (int32_t blk = 0; blk < k_sf; ++blk) {
      const float sc = decode_ue4m3(sw_row[blk]);
      for (int32_t b = 0; b < 8; ++b) {
        const uint8_t byte = w_row[blk * 8 + b];
        dst[blk * 16 + b * 2 + 0] = decode_fp4_e2m1(byte & 0x0Fu) * sc;
        dst[blk * 16 + b * 2 + 1] = decode_fp4_e2m1((byte >> 4) & 0x0Fu) * sc;
      }
    }
  }

  for (int32_t i = 0; i < m; ++i) {
    const float* a_row = A_deq.data() + static_cast<size_t>(i) * k;
    for (int32_t j = 0; j < n; ++j) {
      const float* w_row = W_deq.data() + static_cast<size_t>(j) * k;
      double acc = 0.0;
      for (int32_t p = 0; p < k; ++p) {
        acc += static_cast<double>(a_row[p]) * static_cast<double>(w_row[p]);
      }
      out_f32[static_cast<size_t>(i) * n + j] = static_cast<float>(acc) * alpha;
    }
  }
}

void fill_random_nvfp4(std::vector<uint8_t>& packed,
                       std::vector<uint8_t>& scales,
                       int32_t rows,
                       int32_t k,
                       uint32_t seed) {
  std::mt19937 rng(seed);
  packed.resize(static_cast<size_t>(rows) * static_cast<size_t>(k / 2));
  scales.resize(static_cast<size_t>(rows) * static_cast<size_t>(k / 16));
  for (auto& b : packed) {
    uint8_t lo = static_cast<uint8_t>(rng() & 0x0Fu);
    uint8_t hi = static_cast<uint8_t>(rng() & 0x0Fu);
    b = static_cast<uint8_t>(lo | (hi << 4));
  }
  for (auto& s : scales) {
    s = encode_clean_ue4m3(static_cast<int>(rng() % 12));
  }
}

struct ErrorMetrics {
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  int max_bf16_ulp = 0;
  size_t exact_bf16_matches = 0;
  size_t total = 0;
};

ErrorMetrics compare_bf16_output(const std::vector<__nv_bfloat16>& gpu_out,
                                 const std::vector<float>& ref_f32) {
  ErrorMetrics m{};
  m.total = ref_f32.size();
  for (size_t i = 0; i < ref_f32.size(); ++i) {
    float g = bf16_to_f32(gpu_out[i]);
    float r = bf16_to_f32(f32_to_bf16(ref_f32[i]));
    float abs_err = std::fabs(g - ref_f32[i]);
    float denom = std::max(std::fabs(ref_f32[i]), 1.0f);
    float rel_err = abs_err / denom;
    if (abs_err > m.max_abs_err) m.max_abs_err = abs_err;
    if (rel_err > m.max_rel_err) m.max_rel_err = rel_err;

    uint16_t gb = 0, rb = 0;
    __nv_bfloat16 rbf = f32_to_bf16(ref_f32[i]);
    std::memcpy(&gb, &gpu_out[i], 2);
    std::memcpy(&rb, &rbf, 2);
    if (gb == rb || (g == 0.0f && r == 0.0f)) {
      ++m.exact_bf16_matches;
    } else if ((gb & 0x8000u) == (rb & 0x8000u)) {
      int ulp = std::abs(static_cast<int>(gb) - static_cast<int>(rb));
      if (ulp > m.max_bf16_ulp) m.max_bf16_ulp = ulp;
    } else {
      /* Opposite signs near zero: measure ULP distance through 0. */
      int ulp = static_cast<int>(gb & 0x7FFFu) + static_cast<int>(rb & 0x7FFFu);
      if (ulp > m.max_bf16_ulp) m.max_bf16_ulp = ulp;
    }
  }
  return m;
}

/* ==========================================================================
 * Test 1: E4M3 Scale Swizzle (2D fast u32 + generic fallback + grouped)
 * ========================================================================== */
void test_swizzle_correctness() {
  std::printf("[Test 1] E4M3 Scale Swizzle (2D u32 + generic + zero-padded tails + grouped)...\n");
  struct Case { int32_t rows; int32_t k; };
  Case cases[] = {
      {1, 32},      /* k_sf=2 (non-multiple of 4 -> generic path), padded 127 rows + 2 cols */
      {13, 48},     /* k_sf=3 -> generic path */
      {127, 64},    /* k_sf=4 -> fast u32 path, 1 tail row */
      {128, 96},    /* k_sf=6 -> generic path */
      {129, 128},   /* k_sf=8 -> fast u32 path, crosses 128 boundary */
      {1536, 1536}, /* Hy4-Flash LatentMoE expert exact shape: k_sf=96, fast u32 path */
      {1536, 3072}, /* Shared expert exact shape */
  };

  for (const auto& c : cases) {
    const int32_t k_sf = c.k / 16;
    const int32_t k_tiles = (k_sf + 3) / 4;
    const size_t lin_bytes = static_cast<size_t>(c.rows) * static_cast<size_t>(k_sf);
    const size_t swz_bytes = loom_cuda_nvfp4_sf_bytes(c.rows, c.k);
    EXPECT_TRUE(swz_bytes > 0);

    std::vector<uint8_t> h_lin(lin_bytes);
    for (size_t i = 0; i < lin_bytes; ++i) {
      h_lin[i] = static_cast<uint8_t>((i * 29u + 7u) & 0x7Eu);
      if (h_lin[i] == 0) h_lin[i] = 1;
    }

    std::vector<uint8_t> h_ref(swz_bytes, 0);
    for (int32_t r = 0; r < c.rows; ++r) {
      for (int32_t ks = 0; ks < k_sf; ++ks) {
        h_ref[cpu_swizzle_offset(r, ks, k_tiles)] = h_lin[static_cast<size_t>(r) * k_sf + ks];
      }
    }

    void *d_lin = nullptr, *d_swz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_lin, lin_bytes));
    CUDA_CHECK(cudaMalloc(&d_swz, swz_bytes));
    /* Poison output buffer with 0xAA to prove padded tails are explicitly zero-filled! */
    CUDA_CHECK(cudaMemset(d_swz, 0xAA, swz_bytes));
    CUDA_CHECK(cudaMemcpy(d_lin, h_lin.data(), lin_bytes, cudaMemcpyHostToDevice));

    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_lin, d_swz, c.rows, c.k), 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_got(swz_bytes);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_swz, swz_bytes, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), swz_bytes), 0);

    CUDA_CHECK(cudaFree(d_lin));
    CUDA_CHECK(cudaFree(d_swz));
  }

  /* Grouped swizzle test with ragged offsets including empty groups */
  const int32_t k_dim = 1536;
  const int32_t k_sf = k_dim / 16;
  const int32_t k_tiles = k_sf / 4;
  std::vector<int32_t> offsets = {0, 1, 1, 17, 145, 145, 400};
  const int32_t num_groups = static_cast<int32_t>(offsets.size()) - 1;
  const int32_t total_rows = offsets.back();

  std::vector<uint8_t> h_lin(static_cast<size_t>(total_rows) * k_sf);
  for (size_t i = 0; i < h_lin.size(); ++i) {
    h_lin[i] = static_cast<uint8_t>(((i * 53u + 11u) & 0x7Eu) | 1u);
  }

  size_t total_swz_bytes = 0;
  for (int32_t g = 0; g < num_groups; ++g) {
    int32_t m_g = offsets[g + 1] - offsets[g];
    if (m_g > 0) total_swz_bytes += loom_cuda_nvfp4_sf_bytes(m_g, k_dim);
  }
  std::vector<uint8_t> h_ref(total_swz_bytes, 0);
  size_t cursor = 0;
  for (int32_t g = 0; g < num_groups; ++g) {
    int32_t r0 = offsets[g];
    int32_t m_g = offsets[g + 1] - r0;
    if (m_g == 0) continue;
    for (int32_t r = 0; r < m_g; ++r) {
      for (int32_t ks = 0; ks < k_sf; ++ks) {
        h_ref[cursor + cpu_swizzle_offset(r, ks, k_tiles)] =
            h_lin[static_cast<size_t>(r0 + r) * k_sf + ks];
      }
    }
    cursor += loom_cuda_nvfp4_sf_bytes(m_g, k_dim);
  }

  void *d_lin = nullptr, *d_swz = nullptr;
  CUDA_CHECK(cudaMalloc(&d_lin, h_lin.size()));
  CUDA_CHECK(cudaMalloc(&d_swz, total_swz_bytes));
  CUDA_CHECK(cudaMemset(d_swz, 0xCC, total_swz_bytes));
  CUDA_CHECK(cudaMemcpy(d_lin, h_lin.data(), h_lin.size(), cudaMemcpyHostToDevice));

  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_grouped(nullptr, d_lin, d_swz, offsets.data(), num_groups, k_dim),
            0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> h_got(total_swz_bytes);
  CUDA_CHECK(cudaMemcpy(h_got.data(), d_swz, total_swz_bytes, cudaMemcpyDeviceToHost));
  EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), total_swz_bytes), 0);

  CUDA_CHECK(cudaFree(d_lin));
  CUDA_CHECK(cudaFree(d_swz));

  /* Unaligned pointer safety (+1/+2/+3 byte offsets) + grouped non-multiple-of-4 k_sf (k=48, k_sf=3) */
  {
    const int32_t uk = 48; /* k_sf=3 -> exercises non-u32 generic path */
    const int32_t uk_sf = uk / 16;
    const int32_t uk_tiles = (uk_sf + 3) / 4;
    const int32_t urows = 135;
    const size_t ulin_sz = static_cast<size_t>(urows) * uk_sf;
    const size_t uswz_sz = loom_cuda_nvfp4_sf_bytes(urows, uk);
    std::vector<uint8_t> h_ulin(ulin_sz);
    for (size_t i = 0; i < ulin_sz; ++i) h_ulin[i] = static_cast<uint8_t>(((i * 19u + 3u) & 0x7Eu) | 1u);

    std::vector<uint8_t> h_uref(uswz_sz, 0);
    for (int32_t r = 0; r < urows; ++r) {
      for (int32_t ks = 0; ks < uk_sf; ++ks) {
        h_uref[cpu_swizzle_offset(r, ks, uk_tiles)] = h_ulin[static_cast<size_t>(r) * uk_sf + ks];
      }
    }

    uint8_t *d_u_in = nullptr, *d_u_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u_in, ulin_sz + 16));
    CUDA_CHECK(cudaMalloc(&d_u_out, uswz_sz + 16));
    CUDA_CHECK(cudaMemcpy(d_u_in + 1, h_ulin.data(), ulin_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_out, 0xEE, uswz_sz + 16));

    /* Unaligned +1 input, +2 output must succeed bit-exact with zero GPU fault! */
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_u_in + 1, d_u_out + 2, urows, uk), 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ugot(uswz_sz);
    CUDA_CHECK(cudaMemcpy(h_ugot.data(), d_u_out + 2, uswz_sz, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_ugot.data(), h_uref.data(), uswz_sz), 0);

    /* Grouped swizzle with k=48 (k_sf=3) AND unaligned +3 output pointer */
    std::vector<int32_t> goff = {0, 5, 5, 135};
    size_t gswz_sz = loom_cuda_nvfp4_sf_bytes(5, uk) + loom_cuda_nvfp4_sf_bytes(130, uk);
    std::vector<uint8_t> h_gref(gswz_sz, 0);
    for (int32_t r = 0; r < 5; ++r) {
      for (int32_t ks = 0; ks < uk_sf; ++ks) {
        h_gref[cpu_swizzle_offset(r, ks, uk_tiles)] = h_ulin[static_cast<size_t>(r) * uk_sf + ks];
      }
    }
    const size_t g1_off = loom_cuda_nvfp4_sf_bytes(5, uk);
    for (int32_t r = 0; r < 130; ++r) {
      for (int32_t ks = 0; ks < uk_sf; ++ks) {
        h_gref[g1_off + cpu_swizzle_offset(r, ks, uk_tiles)] =
            h_ulin[static_cast<size_t>(5 + r) * uk_sf + ks];
      }
    }
    uint8_t* d_ug_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ug_out, gswz_sz + 16));
    CUDA_CHECK(cudaMemset(d_ug_out, 0xDD, gswz_sz + 16));
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_grouped(nullptr, d_u_in + 1, d_ug_out + 3,
                                                    goff.data(), 3, uk),
              0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_uggot(gswz_sz);
    CUDA_CHECK(cudaMemcpy(h_uggot.data(), d_ug_out + 3, gswz_sz, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_uggot.data(), h_gref.data(), gswz_sz), 0);

    CUDA_CHECK(cudaFree(d_u_in));
    CUDA_CHECK(cudaFree(d_u_out));
    CUDA_CHECK(cudaFree(d_ug_out));
  }

  /* 1-launch in-place batched E4M3 scale swizzle (12 x 1536x1536 tensors) bit-exact vs 2D swizzle */
  {
    constexpr int32_t kNum = 12, kR = 1536, kK = 1536;
    const size_t sz = loom_cuda_nvfp4_sf_bytes(kR, kK);
    std::vector<uint8_t*> d_batch(kNum, nullptr);
    uint8_t *d_ref_in = nullptr, *d_ref_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_in, sz));
    CUDA_CHECK(cudaMalloc(&d_ref_out, sz));
    std::vector<std::vector<uint8_t>> h_inputs(kNum);
    std::vector<void*> ptrs(kNum);
    for (int32_t i = 0; i < kNum; ++i) {
      h_inputs[i].resize(sz);
      for (size_t j = 0; j < sz; ++j) h_inputs[i][j] = static_cast<uint8_t>((i * 37 + j * 13 + 7) & 0x7E);
      CUDA_CHECK(cudaMalloc(&d_batch[i], sz));
      CUDA_CHECK(cudaMemcpy(d_batch[i], h_inputs[i].data(), sz, cudaMemcpyHostToDevice));
      ptrs[i] = d_batch[i];
    }
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_inplace_batch(nullptr, ptrs.data(), kNum, kR, kK), 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_got(sz), h_ref(sz);
    for (int32_t i = 0; i < kNum; ++i) {
      CUDA_CHECK(cudaMemcpy(d_ref_in, h_inputs[i].data(), sz, cudaMemcpyHostToDevice));
      EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_ref_in, d_ref_out, kR, kK), 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_got.data(), d_batch[i], sz, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_out, sz, cudaMemcpyDeviceToHost));
      EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), sz), 0);
      CUDA_CHECK(cudaFree(d_batch[i]));
    }
    CUDA_CHECK(cudaFree(d_ref_in));
    CUDA_CHECK(cudaFree(d_ref_out));
  }
  /* Verify inline __grid_constant__ fast path (1, 48, 192) and DMA fallback boundary (193)
   * across multi-tile shapes (m_tiles > 1, k_tiles > 1), including immediate host pointer-array
   * clobber right after async submission and grid.y > 65535 rejection. */
  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_inplace_batch(nullptr, nullptr, 0, 128, 64), 0);
  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_inplace_batch(nullptr, nullptr, 1, 128, 64), -1);
  {
    void* dummy_ptr = nullptr;
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_inplace_batch(nullptr, &dummy_ptr, 65536, 128, 64), -2);
  }
  for (int32_t count : {1, 48, 192, 193}) {
    const int32_t rows = (count == 48) ? 1536 : 256;
    const int32_t k = (count == 48) ? 1536 : 128;
    const size_t stride = loom_cuda_nvfp4_sf_bytes(rows, k);
    const size_t bytes = static_cast<size_t>(count) * stride;
    uint8_t* dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, bytes));
    std::vector<void*> ptrs(static_cast<size_t>(count));
    std::vector<uint8_t> input(bytes), expected(bytes), got(bytes);
    std::mt19937 rng(37u + static_cast<uint32_t>(count));
    for (int32_t i = 0; i < count; ++i) {
      const size_t base = static_cast<size_t>(i) * stride;
      ptrs[static_cast<size_t>(i)] = dev + base;
      for (int32_t row = 0; row < rows; ++row) {
        for (int32_t col = 0; col < k / 16; ++col) {
          const auto value = static_cast<uint8_t>(rng());
          input[base + static_cast<size_t>(row) * static_cast<size_t>(k / 16) + static_cast<size_t>(col)] = value;
          expected[base + cpu_swizzle_offset(row, col, k / 64)] = value;
        }
      }
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync(dev, input.data(), bytes, cudaMemcpyHostToDevice, stream));
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_inplace_batch(stream, ptrs.data(), count, rows, k), 0);
    std::fill(ptrs.begin(), ptrs.end(), nullptr);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dev, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(std::memcmp(got.data(), expected.data(), bytes), 0);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(dev));
  }
  std::printf("  OK: 2D + generic + grouped + unaligned + in-place inline/DMA batch swizzle bit-exact.\n");
}

/* ==========================================================================
 * Test 2: Single NVFP4 GEMM Accuracy (Impulse + Decode + Boundary + Prefill)
 * ========================================================================== */
void run_single_gemm_accuracy_case(int32_t m, int32_t n, int32_t k, float alpha, uint32_t seed, bool impulse) {
  std::vector<uint8_t> h_A, h_sA, h_W, h_sW;
  if (impulse) {
    h_A.assign(static_cast<size_t>(m) * (k / 2), 0);
    h_W.assign(static_cast<size_t>(n) * (k / 2), 0);
    h_sA.assign(static_cast<size_t>(m) * (k / 16), 0x38); /* 1.0 */
    h_sW.assign(static_cast<size_t>(n) * (k / 16), 0x38); /* 1.0 */
    /* Row 0: even k=0 -> +3.0 (code 5), odd k=1 -> -2.0 (code 12) */
    h_A[0] = static_cast<uint8_t>(5u | (12u << 4));
    /* Row 0 of W: even k=0 -> +2.0 (code 4), odd k=1 -> +1.5 (code 3) -> dot = 3*2 + (-2)*1.5 = 3.0 */
    h_W[0] = static_cast<uint8_t>(4u | (3u << 4));
    /* Scale block 0: sA = 2.0 (0x40), sW = 1.5 (0x3C) -> 3.0 * 2.0 * 1.5 = 9.0, * alpha */
    h_sA[0] = 0x40;
    h_sW[0] = 0x3C;
    /* Also test block 1 (k=16): odd k=17 */
    if (k >= 32 && n >= 2) {
      h_A[8] = static_cast<uint8_t>(0u | (6u << 4)); /* k=17 -> +4.0 */
      h_W[static_cast<size_t>(k / 2) + 8] = static_cast<uint8_t>(0u | (14u << 4)); /* W[1, 17] -> -4.0 */
      h_sA[1] = 0x30; /* 0.5 */
      h_sW[static_cast<size_t>(k / 16) + 1] = 0x48; /* 4.0 -> 4 * (-4) * 0.5 * 4 = -32.0 */
    }
  } else {
    fill_random_nvfp4(h_A, h_sA, m, k, seed);
    fill_random_nvfp4(h_W, h_sW, n, k, seed + 1000);
  }

  std::vector<float> ref_f32;
  cpu_nvfp4_gemm_ref(h_A.data(), h_sA.data(), h_W.data(), h_sW.data(), m, n, k, alpha, ref_f32);

  const size_t sfa_bytes = loom_cuda_nvfp4_sf_bytes(m, k);
  const size_t sfb_bytes = loom_cuda_nvfp4_sf_bytes(n, k);
  const size_t out_bytes = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(__nv_bfloat16);

  void *d_A = nullptr, *d_W = nullptr, *d_sA_lin = nullptr, *d_sW_lin = nullptr;
  void *d_sA = nullptr, *d_sW = nullptr, *d_D = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
  CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
  CUDA_CHECK(cudaMalloc(&d_sA_lin, h_sA.size()));
  CUDA_CHECK(cudaMalloc(&d_sW_lin, h_sW.size()));
  CUDA_CHECK(cudaMalloc(&d_sA, sfa_bytes));
  CUDA_CHECK(cudaMalloc(&d_sW, sfb_bytes));
  CUDA_CHECK(cudaMalloc(&d_D, out_bytes));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sA_lin, h_sA.data(), h_sA.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sW_lin, h_sW.data(), h_sW.size(), cudaMemcpyHostToDevice));

  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_sA_lin, d_sA, m, k), 0);
  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_sW_lin, d_sW, n, k), 0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_A, d_sA, d_W, d_sW, m, n, k, alpha, d_D), 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_D(static_cast<size_t>(m) * static_cast<size_t>(n));
  CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, out_bytes, cudaMemcpyDeviceToHost));

  ErrorMetrics em = compare_bf16_output(h_D, ref_f32);
  std::printf("  GEMM (%4d x %4d x %4d, alpha=%.4f%s): max_abs=%.5f max_rel=%.6f max_bf16_ulp=%d exact=%zu/%zu\n",
              m, n, k, alpha, impulse ? ", impulse" : "",
              em.max_abs_err, em.max_rel_err, em.max_bf16_ulp, em.exact_bf16_matches, em.total);
  EXPECT_TRUE(em.max_bf16_ulp <= 1);
  EXPECT_TRUE(em.max_rel_err < 1e-2f);

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_sA_lin));
  CUDA_CHECK(cudaFree(d_sW_lin));
  CUDA_CHECK(cudaFree(d_sA));
  CUDA_CHECK(cudaFree(d_sW));
  CUDA_CHECK(cudaFree(d_D));
}

void test_single_gemm_accuracy() {
  std::printf("[Test 2] CUTLASS SM120 Single NVFP4 GEMM accuracy vs CPU FP32 reference...\n");
  run_single_gemm_accuracy_case(1, 1536, 1536, 0.5f, 1, true);     /* Bit-exact impulse test */
  run_single_gemm_accuracy_case(1, 1536, 1536, 1.0f, 101, false);  /* Decode M=1 */
  run_single_gemm_accuracy_case(4, 1536, 1536, 0.25f, 102, false); /* Decode M=4 */
  run_single_gemm_accuracy_case(7, 1536, 1536, 1.75f, 103, false); /* Non-power-of-two M=7 */
  run_single_gemm_accuracy_case(16, 1536, 1536, 0.03125f, 104, false); /* Decode M=16, small alpha */
  run_single_gemm_accuracy_case(64, 1536, 1536, 1.0f, 105, false); /* Decode boundary M=64 */
  run_single_gemm_accuracy_case(129, 1536, 1536, 1.0f, 106, false);/* Crosses 128 tile -> LargeM */
  run_single_gemm_accuracy_case(256, 1536, 1536, 0.5f, 107, false);/* Prefill M=256 */
  run_single_gemm_accuracy_case(16, 3072, 1536, 1.0f, 108, false); /* Shared expert down shape */
  run_single_gemm_accuracy_case(16, 1536, 3072, 1.0f, 109, false); /* Shared expert gate/up shape */
  /* Non-tile-multiple legal shapes (k%32==0, n%8==0) + edge alphas (0, negative, tiny Hy4 alpha) */
  run_single_gemm_accuracy_case(1, 8, 32, 1.0f, 110, false);
  run_single_gemm_accuracy_case(64, 120, 96, -1.5f, 111, false);
  run_single_gemm_accuracy_case(65, 136, 160, 0.0f, 112, false);
  run_single_gemm_accuracy_case(129, 136, 320, 7.02821247e-9f, 113, false);
}

/* ==========================================================================
 * Test 3: Grouped NVFP4 GEMM Accuracy (Ragged experts + empty groups + alphas)
 * ========================================================================== */
void test_grouped_gemm_accuracy() {
  std::printf("[Test 3] CUTLASS SM120 Grouped NVFP4 GEMM accuracy (ragged M_g + empty groups + per-expert alphas)...\n");
  const int32_t n_dim = 1536;
  const int32_t k_dim = 1536;
  const std::vector<int32_t> counts = {1, 0, 7, 16, 32, 0, 128, 129, 3, 64, 0, 48};
  const int32_t num_experts = static_cast<int32_t>(counts.size());

  std::vector<int32_t> offsets(num_experts + 1, 0);
  std::vector<float> alphas(num_experts, 1.0f);
  for (int32_t e = 0; e < num_experts; ++e) {
    offsets[e + 1] = offsets[e] + counts[e];
    alphas[e] = 0.0625f * static_cast<float>((e % 7) + 1);
  }
  const int32_t total_tokens = offsets.back();

  std::vector<uint8_t> h_A, h_sA_lin;
  fill_random_nvfp4(h_A, h_sA_lin, total_tokens, k_dim, 777);

  const size_t w_stride = static_cast<size_t>(n_dim) * (k_dim / 2);
  const size_t sw_lin_stride = static_cast<size_t>(n_dim) * (k_dim / 16);
  const size_t sw_swz_stride = loom_cuda_nvfp4_sf_bytes(n_dim, k_dim);

  std::vector<uint8_t> h_W(static_cast<size_t>(num_experts) * w_stride);
  std::vector<uint8_t> h_sW_lin(static_cast<size_t>(num_experts) * sw_lin_stride);
  for (int32_t e = 0; e < num_experts; ++e) {
    std::vector<uint8_t> we, swe;
    fill_random_nvfp4(we, swe, n_dim, k_dim, 2000u + static_cast<uint32_t>(e));
    std::memcpy(h_W.data() + e * w_stride, we.data(), w_stride);
    std::memcpy(h_sW_lin.data() + e * sw_lin_stride, swe.data(), sw_lin_stride);
  }

  /* Compute CPU FP32 reference per expert */
  std::vector<float> ref_all(static_cast<size_t>(total_tokens) * n_dim, 0.0f);
  for (int32_t e = 0; e < num_experts; ++e) {
    int32_t m_e = counts[e];
    if (m_e == 0) continue;
    int32_t r0 = offsets[e];
    std::vector<float> ref_e;
    cpu_nvfp4_gemm_ref(
        h_A.data() + static_cast<size_t>(r0) * (k_dim / 2),
        h_sA_lin.data() + static_cast<size_t>(r0) * (k_dim / 16),
        h_W.data() + static_cast<size_t>(e) * w_stride,
        h_sW_lin.data() + static_cast<size_t>(e) * sw_lin_stride,
        m_e, n_dim, k_dim, alphas[e], ref_e);
    std::memcpy(ref_all.data() + static_cast<size_t>(r0) * n_dim, ref_e.data(),
                ref_e.size() * sizeof(float));
  }

  size_t total_sfa_bytes = 0;
  for (int32_t e = 0; e < num_experts; ++e) {
    if (counts[e] > 0) total_sfa_bytes += loom_cuda_nvfp4_sf_bytes(counts[e], k_dim);
  }

  void *d_A = nullptr, *d_sA_lin = nullptr, *d_sA = nullptr;
  void *d_W = nullptr, *d_sW_lin = nullptr, *d_sW = nullptr, *d_D = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
  CUDA_CHECK(cudaMalloc(&d_sA_lin, h_sA_lin.size()));
  CUDA_CHECK(cudaMalloc(&d_sA, total_sfa_bytes));
  CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
  CUDA_CHECK(cudaMalloc(&d_sW_lin, h_sW_lin.size()));
  CUDA_CHECK(cudaMalloc(&d_sW, static_cast<size_t>(num_experts) * sw_swz_stride));
  CUDA_CHECK(cudaMalloc(&d_D, static_cast<size_t>(total_tokens) * n_dim * sizeof(__nv_bfloat16)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sA_lin, h_sA_lin.data(), h_sA_lin.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sW_lin, h_sW_lin.data(), h_sW_lin.size(), cudaMemcpyHostToDevice));

  /* Swizzle A scales in one grouped launch, and swizzle each expert's B scales */
  EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_grouped(nullptr, d_sA_lin, d_sA, offsets.data(), num_experts, k_dim),
            0);
  for (int32_t e = 0; e < num_experts; ++e) {
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(
                  nullptr,
                  static_cast<const uint8_t*>(d_sW_lin) + static_cast<size_t>(e) * sw_lin_stride,
                  static_cast<uint8_t*>(d_sW) + static_cast<size_t>(e) * sw_swz_stride,
                  n_dim, k_dim),
              0);
  }

  /* Run contiguous grouped GEMM */
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, d_A, d_sA, d_W, d_sW, alphas.data(), offsets.data(), num_experts, n_dim, k_dim, d_D),
            0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_D(static_cast<size_t>(total_tokens) * n_dim);
  CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, h_D.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  ErrorMetrics em = compare_bf16_output(h_D, ref_all);
  std::printf("  Grouped GEMM (12 experts, 9 active, total_tokens=%d, 1536x1536): "
              "max_abs=%.5f max_rel=%.6f max_bf16_ulp=%d exact=%zu/%zu\n",
              total_tokens, em.max_abs_err, em.max_rel_err, em.max_bf16_ulp, em.exact_bf16_matches, em.total);
  EXPECT_TRUE(em.max_bf16_ulp <= 1);
  EXPECT_TRUE(em.max_rel_err < 1e-2f);

  /* Also verify pointer-array variant with non-contiguous/reversed expert slot pointers! */
  CUDA_CHECK(cudaMemset(d_D, 0, h_D.size() * sizeof(__nv_bfloat16)));
  std::vector<const void*> w_ptrs(num_experts), sf_ptrs(num_experts);
  for (int32_t e = 0; e < num_experts; ++e) {
    w_ptrs[e] = static_cast<const uint8_t*>(d_W) + static_cast<size_t>(e) * w_stride;
    sf_ptrs[e] = static_cast<const uint8_t*>(d_sW) + static_cast<size_t>(e) * sw_swz_stride;
  }
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm_ptrs(nullptr, d_A, d_sA, w_ptrs.data(), sf_ptrs.data(), alphas.data(), offsets.data(), num_experts, n_dim, k_dim, d_D),
            0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, h_D.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  ErrorMetrics em_ptrs = compare_bf16_output(h_D, ref_all);
  EXPECT_TRUE(em_ptrs.max_bf16_ulp <= 1);

  /* Verify alphas == nullptr defaults cleanly to 1.0f across all active groups */
  std::vector<float> ref_unit(static_cast<size_t>(total_tokens) * n_dim, 0.0f);
  for (int32_t e = 0; e < num_experts; ++e) {
    int32_t m_e = counts[e];
    if (m_e == 0) continue;
    int32_t r0 = offsets[e];
    std::vector<float> ref_e;
    cpu_nvfp4_gemm_ref(
        h_A.data() + static_cast<size_t>(r0) * (k_dim / 2),
        h_sA_lin.data() + static_cast<size_t>(r0) * (k_dim / 16),
        h_W.data() + static_cast<size_t>(e) * w_stride,
        h_sW_lin.data() + static_cast<size_t>(e) * sw_lin_stride,
        m_e, n_dim, k_dim, 1.0f, ref_e);
    std::memcpy(ref_unit.data() + static_cast<size_t>(r0) * n_dim, ref_e.data(),
                ref_e.size() * sizeof(float));
  }
  CUDA_CHECK(cudaMemset(d_D, 0, h_D.size() * sizeof(__nv_bfloat16)));
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, d_A, d_sA, d_W, d_sW, nullptr, offsets.data(), num_experts, n_dim, k_dim, d_D),
            0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, h_D.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  ErrorMetrics em_unit = compare_bf16_output(h_D, ref_unit);
  EXPECT_TRUE(em_unit.max_bf16_ulp <= 1);

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_sA_lin));
  CUDA_CHECK(cudaFree(d_sA));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_sW_lin));
  CUDA_CHECK(cudaFree(d_sW));
  CUDA_CHECK(cudaFree(d_D));

  /* Verify GroupedLargeGemm (128x128x256 Cooperative: max_m>=128, total_m>=1024, k>=256) accuracy */
  {
    const int32_t ln = 256, lk = 512;
    const std::vector<int32_t> lcounts = {128, 0, 256, 192, 512}; /* total_m=1088, max_m=512 */
    const int32_t lE = static_cast<int32_t>(lcounts.size());
    std::vector<int32_t> loff(lE + 1, 0);
    std::vector<float> lalphas = {0.5f, 1.0f, -0.75f, 0.0f, 1.25f};
    for (int32_t e = 0; e < lE; ++e) loff[e + 1] = loff[e] + lcounts[e];
    const int32_t ltot = loff.back();

    std::vector<uint8_t> lA, lsA;
    fill_random_nvfp4(lA, lsA, ltot, lk, 991);
    const size_t lw_str = static_cast<size_t>(ln) * (lk / 2);
    const size_t lsw_lin_str = static_cast<size_t>(ln) * (lk / 16);
    const size_t lsw_swz_str = loom_cuda_nvfp4_sf_bytes(ln, lk);
    std::vector<uint8_t> lW(static_cast<size_t>(lE) * lw_str);
    std::vector<uint8_t> lsW_lin(static_cast<size_t>(lE) * lsw_lin_str);
    for (int32_t e = 0; e < lE; ++e) {
      std::vector<uint8_t> we, swe;
      fill_random_nvfp4(we, swe, ln, lk, 3000u + static_cast<uint32_t>(e));
      std::memcpy(lW.data() + e * lw_str, we.data(), lw_str);
      std::memcpy(lsW_lin.data() + e * lsw_lin_str, swe.data(), lsw_lin_str);
    }

    std::vector<float> lref(static_cast<size_t>(ltot) * ln, 0.0f);
    size_t lsfa_tot = 0;
    for (int32_t e = 0; e < lE; ++e) {
      if (lcounts[e] == 0) continue;
      lsfa_tot += loom_cuda_nvfp4_sf_bytes(lcounts[e], lk);
      std::vector<float> ref_e;
      cpu_nvfp4_gemm_ref(
          lA.data() + static_cast<size_t>(loff[e]) * (lk / 2),
          lsA.data() + static_cast<size_t>(loff[e]) * (lk / 16),
          lW.data() + static_cast<size_t>(e) * lw_str,
          lsW_lin.data() + static_cast<size_t>(e) * lsw_lin_str,
          lcounts[e], ln, lk, lalphas[e], ref_e);
      std::memcpy(lref.data() + static_cast<size_t>(loff[e]) * ln, ref_e.data(),
                  ref_e.size() * sizeof(float));
    }

    void *dlA, *dlsA_lin, *dlsA, *dlW, *dlsW_lin, *dlsW, *dlD;
    CUDA_CHECK(cudaMalloc(&dlA, lA.size()));
    CUDA_CHECK(cudaMalloc(&dlsA_lin, lsA.size()));
    CUDA_CHECK(cudaMalloc(&dlsA, lsfa_tot));
    CUDA_CHECK(cudaMalloc(&dlW, lW.size()));
    CUDA_CHECK(cudaMalloc(&dlsW_lin, lsW_lin.size()));
    CUDA_CHECK(cudaMalloc(&dlsW, static_cast<size_t>(lE) * lsw_swz_str));
    CUDA_CHECK(cudaMalloc(&dlD, static_cast<size_t>(ltot) * ln * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(dlA, lA.data(), lA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlsA_lin, lsA.data(), lsA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlW, lW.data(), lW.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlsW_lin, lsW_lin.data(), lsW_lin.size(), cudaMemcpyHostToDevice));

    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_grouped(nullptr, dlsA_lin, dlsA, loff.data(), lE, lk), 0);
    for (int32_t e = 0; e < lE; ++e) {
      EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(
                    nullptr, static_cast<const uint8_t*>(dlsW_lin) + e * lsw_lin_str,
                    static_cast<uint8_t*>(dlsW) + e * lsw_swz_str, ln, lk),
                0);
    }
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, dlA, dlsA, dlW, dlsW, lalphas.data(), loff.data(), lE, ln, lk, dlD),
              0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hlD(static_cast<size_t>(ltot) * ln);
    CUDA_CHECK(cudaMemcpy(hlD.data(), dlD, hlD.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    ErrorMetrics eml = compare_bf16_output(hlD, lref);
    std::printf("  GroupedLarge Cooperative (5 experts, total_tokens=%d, 256x512): "
                "max_bf16_ulp=%d exact=%zu/%zu\n",
                ltot, eml.max_bf16_ulp, eml.exact_bf16_matches, eml.total);
    EXPECT_TRUE(eml.max_bf16_ulp <= 1);

    CUDA_CHECK(cudaFree(dlA));
    CUDA_CHECK(cudaFree(dlsA_lin));
    CUDA_CHECK(cudaFree(dlsA));
    CUDA_CHECK(cudaFree(dlW));
    CUDA_CHECK(cudaFree(dlsW_lin));
    CUDA_CHECK(cudaFree(dlsW));
    CUDA_CHECK(cudaFree(dlD));
  }
}

/* ==========================================================================
 * Test 4: Error / Boundary Handling
 * ========================================================================== */
void test_edge_and_error_cases() {
  std::printf("[Test 4] Boundary & invalid-argument checks...\n");
  EXPECT_EQ(loom_cuda_nvfp4_sf_bytes(0, 1536), 0u);
  EXPECT_EQ(loom_cuda_nvfp4_sf_bytes(16, 15), 0u);
  EXPECT_EQ(loom_cuda_nvfp4_sf_bytes(1536, 1536), 1536ULL * 96ULL);

  /* m=0 and num_experts=0 are clean no-ops */
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1536, 1536, 1.0f, nullptr), 0);
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1536, 1536, nullptr),
            0);

  /* Invalid alignment / negative / non-monotonic offsets rejected */
  int dummy = 0;
  EXPECT_TRUE(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, &dummy, &dummy, &dummy, &dummy, 16, 1536, 48, 1.0f, &dummy) != 0);
  EXPECT_TRUE(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, &dummy, &dummy, &dummy, &dummy, 16, 12, 64, 1.0f, &dummy) != 0);
  EXPECT_TRUE(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, nullptr, &dummy, &dummy, &dummy, 16, 1536, 1536, 1.0f, &dummy) != 0);

  int32_t bad_offsets[3] = {0, 10, 5};
  EXPECT_TRUE(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, &dummy, &dummy, &dummy, &dummy, nullptr, bad_offsets, 2, 1536, 1536, &dummy) != 0);
  int32_t zero_offsets[3] = {0, 0, 0};
  EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, &dummy, &dummy, &dummy, &dummy, nullptr, zero_offsets, 2, 1536, 1536, &dummy),
            0);

  /* Misaligned device pointers (<16B aligned) must be rejected cleanly without corrupting CUDA context */
  {
    const int32_t m = 16, n = 128, k = 128;
    const size_t sfa = loom_cuda_nvfp4_sf_bytes(m, k);
    const size_t sfb = loom_cuda_nvfp4_sf_bytes(n, k);
    uint8_t *dA, *dW, *dSFA, *dSFB, *dD;
    CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(m) * (k / 2) + 32));
    CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(n) * (k / 2) + 32));
    CUDA_CHECK(cudaMalloc(&dSFA, sfa + 32));
    CUDA_CHECK(cudaMalloc(&dSFB, sfb + 32));
    CUDA_CHECK(cudaMalloc(&dD, static_cast<size_t>(m) * n * 2 + 32));
    CUDA_CHECK(cudaMemset(dA, 0x22, static_cast<size_t>(m) * (k / 2)));
    CUDA_CHECK(cudaMemset(dW, 0x22, static_cast<size_t>(n) * (k / 2)));
    CUDA_CHECK(cudaMemset(dSFA, 0x38, sfa));
    CUDA_CHECK(cudaMemset(dSFB, 0x38, sfb));

    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, dA + 8, dSFA, dW, dSFB, m, n, k, 1.0f, dD), -2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, dA, dSFA + 4, dW, dSFB, m, n, k, 1.0f, dD), -2);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, dA, dSFA, dW, dSFB, m, n, k, 1.0f, dD + 8), -2);
    int32_t off1[2] = {0, m};
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, dA + 8, dSFA, dW, dSFB, nullptr, off1, 1, n, k, dD),
              -2);
    const void* bad_w[1] = {dW + 8};
    const void* ok_sf[1] = {dSFB};
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm_ptrs(nullptr, dA, dSFA, bad_w, ok_sf, nullptr, off1, 1, n, k, dD),
              -2);

    /* Confirm CUDA context is completely healthy after rejected misaligned calls */
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, dA, dSFA, dW, dSFB, m, n, k, 1.0f, dD), 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    __nv_bfloat16 val0{};
    CUDA_CHECK(cudaMemcpy(&val0, dD, sizeof(val0), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::fabs(bf16_to_f32(val0) - static_cast<float>(k)) < 1e-2f);

    /* Failed loom_cuda_host_register must NOT leave a sticky CUDA error that poisons later ops */
    int stack_var = 0;
    EXPECT_TRUE(loom_cuda_host_register(&stack_var, 1ULL << 50) != 0);
    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, dSFA, dSFB, m, k), 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dSFA));
    CUDA_CHECK(cudaFree(dSFB));
    CUDA_CHECK(cudaFree(dD));
  }
  std::printf("  OK: all invalid dims/nulls/misaligned/sticky-error/zero-group cases handled cleanly.\n");
}

/* ==========================================================================
 * Test 5: Deep Async & Multi-Stream / Multi-Thread Ring Concurrency Stress
 * ========================================================================== */
void test_async_ring_concurrency() {
  std::printf("[Test 5] Async >64 pipelined & multi-stream / multi-thread ring buffer stress...\n");

  /* 5a: 80 async grouped GEMMs (>64 ring slots!) on 1 stream with growing group counts (32 -> 96) */
  {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    const int32_t N = 512, K = 512, max_E = 96, M_per = 8;
    const int32_t total_M = max_E * M_per;
    const size_t sfa_per = loom_cuda_nvfp4_sf_bytes(M_per, K);
    const size_t sfb_per = loom_cuda_nvfp4_sf_bytes(N, K);
    const size_t w_per = static_cast<size_t>(N) * (K / 2);

    void *d_A, *d_sA, *d_W, *d_sW;
    CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(total_M) * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_sA, static_cast<size_t>(max_E) * sfa_per));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(max_E) * w_per));
    CUDA_CHECK(cudaMalloc(&d_sW, static_cast<size_t>(max_E) * sfb_per));
    CUDA_CHECK(cudaMemset(d_A, 0x22, static_cast<size_t>(total_M) * (K / 2))); /* 1.0 */
    CUDA_CHECK(cudaMemset(d_sA, 0x38, static_cast<size_t>(max_E) * sfa_per)); /* 1.0 */
    CUDA_CHECK(cudaMemset(d_W, 0x22, static_cast<size_t>(max_E) * w_per));    /* 1.0 */
    CUDA_CHECK(cudaMemset(d_sW, 0x38, static_cast<size_t>(max_E) * sfb_per)); /* 1.0 */

    constexpr int kCalls = 80;
    std::vector<void*> d_Ds(kCalls);
    for (int i = 0; i < kCalls; ++i) {
      CUDA_CHECK(cudaMalloc(&d_Ds[i], static_cast<size_t>(total_M) * N * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemset(d_Ds[i], 0, static_cast<size_t>(total_M) * N * sizeof(__nv_bfloat16)));
    }
    for (int i = 0; i < kCalls; ++i) {
      int32_t E = (i < 40) ? 32 : 96; /* Wave 2 forces slot metadata realloc across wraparound */
      std::vector<int32_t> off(E + 1);
      for (int e = 0; e <= E; ++e) off[e] = e * M_per;
      std::vector<float> alphas(E, static_cast<float>(i + 1) * 0.25f);
      EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(s, d_A, d_sA, d_W, d_sW, alphas.data(), off.data(), E, N, K, d_Ds[i]),
                0);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int i = 0; i < kCalls; ++i) {
      __nv_bfloat16 v0{};
      CUDA_CHECK(cudaMemcpy(&v0, d_Ds[i], sizeof(v0), cudaMemcpyDeviceToHost));
      float exp = static_cast<float>(K) * static_cast<float>(i + 1) * 0.25f;
      EXPECT_TRUE(std::fabs(bf16_to_f32(v0) - exp) <= 16.0f);
    }
    for (void* p : d_Ds) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_sA));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_sW));
    CUDA_CHECK(cudaStreamDestroy(s));
  }

  /* 5b: 96 async grouped swizzles + 96 async grouped GEMMs (>64 ring slots!) across 4 threads & streams */
  {
    constexpr int kThreads = 4;
    constexpr int kPerThread = 24; /* 96 concurrent launches (> 64 ring slots!) */
    const int32_t N = 512, K = 512, E = 32, M_per = 16;
    const int32_t total_M = E * M_per;
    const int32_t k_sf = K / 16;
    const size_t sfa_per = loom_cuda_nvfp4_sf_bytes(M_per, K);
    const size_t sfb_per = loom_cuda_nvfp4_sf_bytes(N, K);
    const size_t w_per = static_cast<size_t>(N) * (K / 2);

    std::vector<uint8_t> h_sA_lin(static_cast<size_t>(total_M) * k_sf, 0x38); /* 1.0 */
    void *d_A, *d_sA_lin, *d_W, *d_sW;
    CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(total_M) * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_sA_lin, h_sA_lin.size()));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(E) * w_per));
    CUDA_CHECK(cudaMalloc(&d_sW, static_cast<size_t>(E) * sfb_per));
    CUDA_CHECK(cudaMemset(d_A, 0x22, static_cast<size_t>(total_M) * (K / 2)));
    CUDA_CHECK(cudaMemcpy(d_sA_lin, h_sA_lin.data(), h_sA_lin.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_W, 0x22, static_cast<size_t>(E) * w_per));
    CUDA_CHECK(cudaMemset(d_sW, 0x38, static_cast<size_t>(E) * sfb_per));

    std::atomic<int> thread_errs{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t]() {
        cudaStream_t st;
        if (cudaStreamCreate(&st) != cudaSuccess) {
          thread_errs.fetch_add(1);
          return;
        }
        std::vector<void*> d_sAs(kPerThread), d_Ds(kPerThread);
        std::vector<int32_t> off(E + 1);
        for (int e = 0; e <= E; ++e) off[e] = e * M_per;
        for (int j = 0; j < kPerThread; ++j) {
          cudaMalloc(&d_sAs[j], static_cast<size_t>(E) * sfa_per);
          cudaMalloc(&d_Ds[j], static_cast<size_t>(total_M) * N * sizeof(__nv_bfloat16));
          cudaMemsetAsync(d_Ds[j], 0, static_cast<size_t>(total_M) * N * sizeof(__nv_bfloat16), st);
          float alpha = static_cast<float>(t * kPerThread + j + 1) * 0.25f;
          std::vector<float> alphas(E, alpha);
          if (loom_cuda_swizzle_e4m3_scales_grouped(st, d_sA_lin, d_sAs[j], off.data(), E, K) != 0) {
            thread_errs.fetch_add(1);
          }
          if (loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(st, d_A, d_sAs[j], d_W, d_sW, alphas.data(), off.data(), E, N, K, d_Ds[j]) != 0) {
            thread_errs.fetch_add(1);
          }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) {
          thread_errs.fetch_add(1);
        } else {
          for (int j = 0; j < kPerThread; ++j) {
            __nv_bfloat16 v0{};
            cudaMemcpy(&v0, d_Ds[j], sizeof(v0), cudaMemcpyDeviceToHost);
            float exp = static_cast<float>(K) * static_cast<float>(t * kPerThread + j + 1) * 0.25f;
            if (std::fabs(bf16_to_f32(v0) - exp) > 16.0f) {
              thread_errs.fetch_add(1);
            }
          }
        }
        for (int j = 0; j < kPerThread; ++j) {
          cudaFree(d_sAs[j]);
          cudaFree(d_Ds[j]);
        }
        cudaStreamDestroy(st);
      });
    }
    for (auto& w : workers) w.join();
    EXPECT_EQ(thread_errs.load(), 0);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_sA_lin));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_sW));
  }
  std::printf("  OK: 80-deep single-stream realloc + 4-thread 96-launch concurrent ring stress 100%% exact.\n");
}

/* ==========================================================================
 * Test 6 (Optional --real-dir): End-to-End SafetensorsLoader -> SM120 NVFP4
 *   Verifies real Hy4-flash-NVFP4 Layer 1 Experts 0..3 (gate/up/down)
 *   through SafetensorsLoader -> Swizzle -> Single & Grouped GEMM vs CPU ref.
 * ========================================================================== */
void test_real_hy4_e2e(const std::string& model_dir) {
  std::printf("\n[Test Real E2E] SafetensorsLoader -> SM120 NVFP4 on %s (Layer 1 Experts 0..3)...\n",
              model_dir.c_str());
  loom::blocks::SafetensorsLoader loader;
  loom::blocks::LoaderOptions opts{};
  opts.skip_vision = true;
  opts.pack_nvfp4_experts = true;
  opts.pin_for_cuda = true;
  opts.max_layers_override = 2; /* Dense L0 + MoE L1 (512 experts) */

  LoomStatus st = loader.load_directory(model_dir, opts);
  EXPECT_EQ(st, LOOM_OK);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "  Real E2E load failed: %s\n", loader.last_error().c_str());
    return;
  }

  const uint8_t* slab = loader.expert_slab_base();
  EXPECT_TRUE(slab != nullptr);

  /* Single GEMM check on Layer 1 Expert 0: gate_proj, up_proj, down_proj */
  const auto* e0 = loader.find_packed_expert(1, 0);
  EXPECT_TRUE(e0 != nullptr);
  if (e0) {
    struct ProjItem { const char* name; const loom::blocks::PackedProjView* pv; };
    ProjItem items[3] = {
        {"gate_proj", &e0->gate_proj},
        {"up_proj", &e0->up_proj},
        {"down_proj", &e0->down_proj},
    };
    const int32_t m = 8;
    for (int p = 0; p < 3; ++p) {
      const auto& pv = *items[p].pv;
      EXPECT_TRUE(pv.present);
      const int32_t n = pv.out_features;
      const int32_t k = pv.in_features;
      const float alpha = pv.input_scale * pv.weight_scale_2;

      std::vector<uint8_t> h_A, h_sA_lin;
      fill_random_nvfp4(h_A, h_sA_lin, m, k, 500u + static_cast<uint32_t>(p));

      const uint8_t* h_W = slab + pv.weight_offset;
      const uint8_t* h_sW_lin = slab + pv.scale_offset;

      std::vector<float> ref_f32;
      cpu_nvfp4_gemm_ref(h_A.data(), h_sA_lin.data(), h_W, h_sW_lin, m, n, k, alpha, ref_f32);

      const size_t sfa_sz = loom_cuda_nvfp4_sf_bytes(m, k);
      const size_t sfb_sz = loom_cuda_nvfp4_sf_bytes(n, k);
      void *d_A, *d_sA_lin, *d_sA, *d_W, *d_sW_lin, *d_sW, *d_D;
      CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
      CUDA_CHECK(cudaMalloc(&d_sA_lin, h_sA_lin.size()));
      CUDA_CHECK(cudaMalloc(&d_sA, sfa_sz));
      CUDA_CHECK(cudaMalloc(&d_W, pv.weight_bytes));
      CUDA_CHECK(cudaMalloc(&d_sW_lin, pv.scale_bytes));
      CUDA_CHECK(cudaMalloc(&d_sW, sfb_sz));
      CUDA_CHECK(cudaMalloc(&d_D, static_cast<size_t>(m) * n * sizeof(__nv_bfloat16)));

      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_sA_lin, h_sA_lin.data(), h_sA_lin.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_W, h_W, pv.weight_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_sW_lin, h_sW_lin, pv.scale_bytes, cudaMemcpyHostToDevice));

      EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_sA_lin, d_sA, m, k), 0);
      EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(nullptr, d_sW_lin, d_sW, n, k), 0);
      EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(nullptr, d_A, d_sA, d_W, d_sW, m, n, k, alpha, d_D), 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<__nv_bfloat16> h_D(static_cast<size_t>(m) * n);
      CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, h_D.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      ErrorMetrics em = compare_bf16_output(h_D, ref_f32);
      std::printf("  Real L1.E0.%-9s (%dx%dx%d, alpha=%.6e): max_bf16_ulp=%d exact=%zu/%zu\n",
                  items[p].name, m, n, k, alpha, em.max_bf16_ulp, em.exact_bf16_matches, em.total);
      EXPECT_TRUE(em.max_bf16_ulp <= 1);

      CUDA_CHECK(cudaFree(d_A));
      CUDA_CHECK(cudaFree(d_sA_lin));
      CUDA_CHECK(cudaFree(d_sA));
      CUDA_CHECK(cudaFree(d_W));
      CUDA_CHECK(cudaFree(d_sW_lin));
      CUDA_CHECK(cudaFree(d_sW));
      CUDA_CHECK(cudaFree(d_D));
    }
  }

  /* Grouped GEMM check on Real Layer 1 Experts 0..3 gate_proj */
  {
    const int32_t E = 4, n = 1536, k = 1536;
    const std::vector<int32_t> counts = {1, 6, 17, 64};
    std::vector<int32_t> offsets(E + 1, 0);
    std::vector<float> alphas(E, 1.0f);
    for (int32_t e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];
    const int32_t total_m = offsets.back();

    std::vector<uint8_t> h_A, h_sA_lin;
    fill_random_nvfp4(h_A, h_sA_lin, total_m, k, 888);

    const size_t w_sz = static_cast<size_t>(n) * (k / 2);
    const size_t sw_lin_sz = static_cast<size_t>(n) * (k / 16);
    const size_t sw_swz_sz = loom_cuda_nvfp4_sf_bytes(n, k);
    size_t sfa_tot = 0;
    for (int32_t e = 0; e < E; ++e) sfa_tot += loom_cuda_nvfp4_sf_bytes(counts[e], k);

    void *d_A, *d_sA_lin, *d_sA, *d_W, *d_sW_lin, *d_sW, *d_D;
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_sA_lin, h_sA_lin.size()));
    CUDA_CHECK(cudaMalloc(&d_sA, sfa_tot));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(E) * w_sz));
    CUDA_CHECK(cudaMalloc(&d_sW_lin, static_cast<size_t>(E) * sw_lin_sz));
    CUDA_CHECK(cudaMalloc(&d_sW, static_cast<size_t>(E) * sw_swz_sz));
    CUDA_CHECK(cudaMalloc(&d_D, static_cast<size_t>(total_m) * n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sA_lin, h_sA_lin.data(), h_sA_lin.size(), cudaMemcpyHostToDevice));

    std::vector<float> ref_all(static_cast<size_t>(total_m) * n, 0.0f);
    for (int32_t e = 0; e < E; ++e) {
      const auto* slot = loader.find_packed_expert(1, static_cast<uint32_t>(e));
      EXPECT_TRUE(slot != nullptr);
      const auto& pv = slot->gate_proj;
      alphas[e] = pv.input_scale * pv.weight_scale_2;
      const uint8_t* h_W = slab + pv.weight_offset;
      const uint8_t* h_sW = slab + pv.scale_offset;
      CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(d_W) + e * w_sz, h_W, w_sz, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(d_sW_lin) + e * sw_lin_sz, h_sW, sw_lin_sz,
                            cudaMemcpyHostToDevice));
      EXPECT_EQ(loom_cuda_swizzle_e4m3_scales(
                    nullptr, static_cast<const uint8_t*>(d_sW_lin) + e * sw_lin_sz,
                    static_cast<uint8_t*>(d_sW) + e * sw_swz_sz, n, k),
                0);
      std::vector<float> ref_e;
      cpu_nvfp4_gemm_ref(
          h_A.data() + static_cast<size_t>(offsets[e]) * (k / 2),
          h_sA_lin.data() + static_cast<size_t>(offsets[e]) * (k / 16),
          h_W, h_sW, counts[e], n, k, alphas[e], ref_e);
      std::memcpy(ref_all.data() + static_cast<size_t>(offsets[e]) * n, ref_e.data(),
                  ref_e.size() * sizeof(float));
    }

    EXPECT_EQ(loom_cuda_swizzle_e4m3_scales_grouped(nullptr, d_sA_lin, d_sA, offsets.data(), E, k), 0);
    EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(nullptr, d_A, d_sA, d_W, d_sW, alphas.data(), offsets.data(), E, n, k, d_D),
              0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_D(static_cast<size_t>(total_m) * n);
    CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, h_D.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    ErrorMetrics em = compare_bf16_output(h_D, ref_all);
    std::printf("  Real L1.E0..3 Grouped gate_proj (total_M=%d, 1536x1536): max_bf16_ulp=%d exact=%zu/%zu\n",
                total_m, em.max_bf16_ulp, em.exact_bf16_matches, em.total);
    EXPECT_TRUE(em.max_bf16_ulp <= 1);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_sA_lin));
    CUDA_CHECK(cudaFree(d_sA));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_sW_lin));
    CUDA_CHECK(cudaFree(d_sW));
    CUDA_CHECK(cudaFree(d_D));
  }
}

/* ==========================================================================
 * Benchmark: RTX 5090 Real Latency & TFLOPS for Hy4-Flash LatentMoE 1536x1536
 * ========================================================================== */
void run_5090_benchmarks() {
  std::printf("\n================ RTX 5090 M1 NVFP4 BENCHMARKS (Hy4-Flash 1536x1536) ================\n");
  LoomCudaDeviceInfo info{};
  loom_cuda_probe_device(0, &info);
  std::printf("GPU: %s (SM %d.%d, %.2f GiB VRAM)\n\n",
              info.name, info.sm_major, info.sm_minor,
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  /* 1. E4M3 Scale Swizzle Latency */
  {
    const int32_t rows = 1536, k = 1536;
    const size_t bytes = loom_cuda_nvfp4_sf_bytes(rows, k);
    void *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes * 16));
    CUDA_CHECK(cudaMalloc(&d_out, bytes * 16));
    CUDA_CHECK(cudaMemset(d_in, 0x38, bytes * 16));

    /* Single expert 1536x96 (144 KiB) */
    for (int i = 0; i < 100; ++i) loom_cuda_swizzle_e4m3_scales(stream, d_in, d_out, rows, k);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int kIters = 2000;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < kIters; ++i) {
      loom_cuda_swizzle_e4m3_scales(stream, d_in, d_out, rows, k);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double us = (ms * 1000.0) / kIters;
    double gbps = (2.0 * static_cast<double>(bytes)) / (us * 1e3);
    std::printf("[Swizzle 1x Expert 1536x96  (144 KiB)] avg = %6.3f us | eff BW = %7.1f GB/s\n", us, gbps);

    /* 16 experts batch 24576x96 (2.25 MiB) */
    for (int i = 0; i < 50; ++i) loom_cuda_swizzle_e4m3_scales(stream, d_in, d_out, rows * 16, k);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int kIters16 = 500;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < kIters16; ++i) {
      loom_cuda_swizzle_e4m3_scales(stream, d_in, d_out, rows * 16, k);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double us16 = (ms * 1000.0) / kIters16;
    double gbps16 = (2.0 * static_cast<double>(bytes * 16)) / (us16 * 1e3);
    std::printf("[Swizzle 16x Experts (2.25 MiB)      ] avg = %6.3f us (%.3f us/exp) | eff BW = %7.1f GB/s\n\n",
                us16, us16 / 16.0, gbps16);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
  }

  /* 2. Single NVFP4 GEMM (Decode small-M & Prefill large-M) for Hy4-Flash 1536x1536 */
  {
    std::printf("--- Single NVFP4 GEMM (N=1536, K=1536, BF16 output) ---\n");
    const int32_t n = 1536, k = 1536, max_m = 4096;
    void *d_A = nullptr, *d_sA = nullptr, *d_W = nullptr, *d_sW = nullptr, *d_D = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(max_m) * (k / 2)));
    CUDA_CHECK(cudaMalloc(&d_sA, loom_cuda_nvfp4_sf_bytes(max_m, k)));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(n) * (k / 2)));
    CUDA_CHECK(cudaMalloc(&d_sW, loom_cuda_nvfp4_sf_bytes(n, k)));
    CUDA_CHECK(cudaMalloc(&d_D, static_cast<size_t>(max_m) * n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_A, 0x33, static_cast<size_t>(max_m) * (k / 2)));
    CUDA_CHECK(cudaMemset(d_sA, 0x38, loom_cuda_nvfp4_sf_bytes(max_m, k)));
    CUDA_CHECK(cudaMemset(d_W, 0x24, static_cast<size_t>(n) * (k / 2)));
    CUDA_CHECK(cudaMemset(d_sW, 0x38, loom_cuda_nvfp4_sf_bytes(n, k)));

    int32_t ms_list[] = {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    for (int32_t m : ms_list) {
      for (int w = 0; w < 20; ++w) {
        EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_gemm(stream, d_A, d_sA, d_W, d_sW, m, n, k, 1.0f, d_D), 0);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const int iters = (m <= 256) ? 500 : 200;
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      for (int it = 0; it < iters; ++it) {
        loom_dev_get_ext_hy4()->nvfp4_gemm(stream, d_A, d_sA, d_W, d_sW, m, n, k, 1.0f, d_D);
      }
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      double us = (ms * 1000.0) / iters;
      double flops = 2.0 * static_cast<double>(m) * n * k;
      double tflops = flops / (us * 1e6);
      std::printf("  M=%4d | latency = %7.2f us | throughput = %7.2f TFLOPS\n", m, us, tflops);
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_sA));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_sW));
    CUDA_CHECK(cudaFree(d_D));
  }

  /* 3. Grouped NVFP4 GEMM (Decode Top-16 & Prefill Batched LatentMoE 1536x1536) */
  {
    std::printf("\n--- Grouped NVFP4 GEMM (N=1536, K=1536, BF16 output, single kernel launch) ---\n");
    struct GroupBench { const char* label; int32_t experts; int32_t m_per_exp; };
    GroupBench benches[] = {
        {"Decode Top-16 (M_g=1)      ", 16, 1},
        {"Decode DFly2 K=6 (M_g=6)   ", 16, 6},
        {"Prefill 16e x 128          ", 16, 128},
        {"Prefill 64e x 128          ", 64, 128},
        {"Prefill 128e x 64          ", 128, 64},
        {"Prefill 16e x 512          ", 16, 512},
    };
    const int32_t n = 1536, k = 1536;
    for (const auto& b : benches) {
      const int32_t total_m = b.experts * b.m_per_exp;
      std::vector<int32_t> offsets(b.experts + 1, 0);
      for (int32_t e = 0; e < b.experts; ++e) offsets[e + 1] = (e + 1) * b.m_per_exp;

      const size_t sfa_per = loom_cuda_nvfp4_sf_bytes(b.m_per_exp, k);
      const size_t sfb_per = loom_cuda_nvfp4_sf_bytes(n, k);
      const size_t w_per = static_cast<size_t>(n) * (k / 2);

      void *d_A = nullptr, *d_sA = nullptr, *d_W = nullptr, *d_sW = nullptr, *d_D = nullptr;
      CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(total_m) * (k / 2)));
      CUDA_CHECK(cudaMalloc(&d_sA, static_cast<size_t>(b.experts) * sfa_per));
      CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(b.experts) * w_per));
      CUDA_CHECK(cudaMalloc(&d_sW, static_cast<size_t>(b.experts) * sfb_per));
      CUDA_CHECK(cudaMalloc(&d_D, static_cast<size_t>(total_m) * n * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemset(d_A, 0x33, static_cast<size_t>(total_m) * (k / 2)));
      CUDA_CHECK(cudaMemset(d_sA, 0x38, static_cast<size_t>(b.experts) * sfa_per));
      CUDA_CHECK(cudaMemset(d_W, 0x24, static_cast<size_t>(b.experts) * w_per));
      CUDA_CHECK(cudaMemset(d_sW, 0x38, static_cast<size_t>(b.experts) * sfb_per));

      for (int w = 0; w < 10; ++w) {
        EXPECT_EQ(loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(stream, d_A, d_sA, d_W, d_sW, nullptr, offsets.data(), b.experts, n, k, d_D),
                  0);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const int iters = 100;
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      for (int it = 0; it < iters; ++it) {
        loom_dev_get_ext_hy4()->nvfp4_grouped_gemm(stream, d_A, d_sA, d_W, d_sW, nullptr, offsets.data(), b.experts, n, k, d_D);
      }
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      double us = (ms * 1000.0) / iters;
      double flops = 2.0 * static_cast<double>(total_m) * n * k;
      double tflops = flops / (us * 1e6);
      std::printf("  %s | total_M=%5d | latency = %7.2f us | throughput = %7.2f TFLOPS\n",
                  b.label, total_m, us, tflops);

      CUDA_CHECK(cudaFree(d_A));
      CUDA_CHECK(cudaFree(d_sA));
      CUDA_CHECK(cudaFree(d_W));
      CUDA_CHECK(cudaFree(d_sW));
      CUDA_CHECK(cudaFree(d_D));
    }
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("===================================================================================\n");
}

}  // namespace

int main(int argc, char** argv) {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0 || info.sm_major == 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_cuda_nvfp4_gemm: No CUDA GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_cuda_nvfp4_gemm: No CUDA GPU available; skipping GPU GEMM tests.\n");
    return 0;
  }
  std::printf("Detected GPU: %s (SM %d.%d)\n", info.name, info.sm_major, info.sm_minor);

  std::string real_dir;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--real-dir") == 0 && i + 1 < argc) {
      real_dir = argv[++i];
    }
  }

  test_swizzle_correctness();
  test_single_gemm_accuracy();
  test_grouped_gemm_accuracy();
  test_edge_and_error_cases();
  test_async_ring_concurrency();
  if (!real_dir.empty()) {
    test_real_hy4_e2e(real_dir);
  }
  run_5090_benchmarks();

  if (g_failures > 0) {
    std::fprintf(stderr, "=== test_cuda_nvfp4_gemm FAILED (%d failures) ===\n", g_failures);
    return 1;
  }
  std::printf("=== test_cuda_nvfp4_gemm PASSED ===\n");
  return 0;
}
