#include "models/qwen4_moe/qwen4_internal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

namespace loom {

namespace {

bool read_file_to_string(const std::string& path, std::string& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

uint32_t json_u32(const runtime::JsonVal* obj, const char* key, uint32_t def_val) {
  return obj ? obj->u32_or(key, def_val) : def_val;
}
int32_t json_i32(const runtime::JsonVal* obj, const char* key, int32_t def_val) {
  return obj ? obj->i32_or(key, def_val) : def_val;
}
float json_f32(const runtime::JsonVal* obj, const char* key, float def_val) {
  return obj ? obj->f32_or(key, def_val) : def_val;
}
bool json_bool(const runtime::JsonVal* obj, const char* key, bool def_val) {
  return obj ? obj->bool_or(key, def_val) : def_val;
}

bool parse_dense_quant_str(const char* s, Qwen4DenseQuant* out) {
  if (!s || !s[0] || !out) return false;
  std::string lower;
  for (const char* p = s; *p; ++p) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
  }
  if (lower == "bf16" || lower == "none" || lower == "0" || lower == "off") {
    *out = Qwen4DenseQuant::kBF16;
    return true;
  }
  if (lower == "fp8" || lower == "fp8_g32" || lower == "w8a16" || lower == "8") {
    *out = Qwen4DenseQuant::kFP8;
    return true;
  }
  return false;
}

struct Fp8PosDecodeTable {
  float vals[128];
  Fp8PosDecodeTable() {
    for (uint32_t bits = 0; bits < 127u; ++bits) {
      const uint32_t e = (bits >> 3) & 0xFu;
      const uint32_t m = bits & 0x7u;
      if (e == 0u) {
        vals[bits] = static_cast<float>(m) * (1.0f / 512.0f);
      } else {
        const uint32_t fbits = ((e + 120u) << 23) | (m << 20);
        float f = 0.0f;
        std::memcpy(&f, &fbits, sizeof(f));
        vals[bits] = f;
      }
    }
    vals[127] = 448.0f;
  }
};

inline const Fp8PosDecodeTable& fp8_pos_dec_table() {
  static const Fp8PosDecodeTable kTab;
  return kTab;
}

inline uint8_t encode_fp8_e4m3_signed_fast(float x) {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const uint32_t ab = bits & 0x7FFFFFFFu;
  if (ab >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ab < 0x3C800000u) {
    const float scaled = std::fabs(x) * 512.0f;
    uint32_t q = static_cast<uint32_t>(scaled);
    const float frac = scaled - static_cast<float>(q);
    if (frac > 0.5f || (frac == 0.5f && (q & 1u))) ++q;
    if (q == 0u) return 0u;
    return static_cast<uint8_t>(sign | q);
  }
  const uint32_t e_fp8 = (ab >> 23) - 120u;
  const uint32_t mant = ab & 0x7FFFFFu;
  const uint32_t top3 = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  uint32_t code = (e_fp8 << 3) | top3;
  if (rem > 0x80000u || (rem == 0x80000u && (top3 & 1u))) {
    ++code;
    if (code > 0x7Eu) code = 0x7Eu;
  }
  return static_cast<uint8_t>(sign | code);
}

inline uint8_t encode_fp8_e4m3_pos_fast(float x, float* out_decoded) {
  if (x <= 0.0f) {
    *out_decoded = 0.0f;
    return 0u;
  }
  const uint8_t code = encode_fp8_e4m3_signed_fast(x) & 0x7Fu;
  *out_decoded = fp8_pos_dec_table().vals[code];
  return code;
}

inline uint8_t encode_e2m1_fast(float x) {
  const uint8_t s = (x < 0.0f) ? 8u : 0u;
  const float a = std::fabs(x);
  uint8_t m = 0u;
  if (a >= 5.0f) m = 7u;
  else if (a >= 3.5f) m = 6u;
  else if (a >= 2.5f) m = 5u;
  else if (a >= 1.75f) m = 4u;
  else if (a >= 1.25f) m = 3u;
  else if (a >= 0.75f) m = 2u;
  else if (a >= 0.25f) m = 1u;
  return static_cast<uint8_t>(s | m);
}

struct Bf16RowSlice {
  const uint16_t* ptr = nullptr;
  int64_t rows = 0;
};

template <typename Fn>
void run_parallel(int nt, Fn&& fn) {
  if (nt <= 1) { fn(0); return; }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t) ths.emplace_back(fn, t);
  for (auto& th : ths) th.join();
}

LoomFp8ExpertPtrs pack_fp8_ep(const uint8_t* base, uint64_t rel, const blocks::PackedExpertSlot& d) {
  return LoomFp8ExpertPtrs{base + (d.gate_proj.weight_offset - rel), base + (d.gate_proj.scale_offset - rel),
                           base + (d.up_proj.weight_offset - rel), base + (d.up_proj.scale_offset - rel),
                           base + (d.down_proj.weight_offset - rel), base + (d.down_proj.scale_offset - rel)};
}

LoomNvfp4ExpertPtrs pack_nvfp4_ep(const uint8_t* base, uint64_t rel, const blocks::PackedExpertSlot& d) {
  LoomNvfp4ExpertPtrs ep{};
  ep.gate_w = base + (d.gate_proj.weight_offset - rel);
  ep.gate_sf = base + (d.gate_proj.scale_offset - rel);
  ep.gate_scale2 = d.gate_proj.weight_scale_2;
  ep.gate_input_scale = d.gate_proj.input_scale;
  ep.up_w = base + (d.up_proj.weight_offset - rel);
  ep.up_sf = base + (d.up_proj.scale_offset - rel);
  ep.up_scale2 = d.up_proj.weight_scale_2;
  ep.up_input_scale = d.up_proj.input_scale;
  ep.down_w = base + (d.down_proj.weight_offset - rel);
  ep.down_sf = base + (d.down_proj.scale_offset - rel);
  ep.down_scale2 = d.down_proj.weight_scale_2;
  ep.down_input_scale = d.down_proj.input_scale;
  return ep;
}

void quantize_bf16_slices_to_fp8_g32(const std::vector<Bf16RowSlice>& slices,
                                     int64_t total_N,
                                     int64_t K,
                                     uint8_t* dst_w,
                                     uint16_t* dst_sf_f16_x256,
                                     int num_threads) {
  const int64_t ng = K / 32;
  const int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(total_N)));
  std::vector<int64_t> row_starts(slices.size() + 1, 0);
  for (size_t s = 0; s < slices.size(); ++s) row_starts[s + 1] = row_starts[s] + slices[s].rows;

  auto worker = [&](int tid) {
    const int64_t r0 = (total_N * tid) / nt;
    const int64_t r1 = (total_N * (tid + 1)) / nt;
    size_t si = 0;
    while (si + 1 < slices.size() && row_starts[si + 1] <= r0) ++si;
    for (int64_t r = r0; r < r1; ++r) {
      while (r >= row_starts[si + 1]) ++si;
      const uint16_t* srow = slices[si].ptr + (r - row_starts[si]) * K;
      uint8_t* wrow = dst_w + r * K;
      uint16_t* sfrow = dst_sf_f16_x256 + r * ng;
      for (int64_t g = 0; g < ng; ++g) {
        float gv[32];
        float gmax = 0.0f;
        const int64_t k0 = g * 32;
        for (int i = 0; i < 32; ++i) {
          const float v = runtime::bf16_to_f32_host(srow[k0 + i]);
          gv[i] = v;
          const float av = std::fabs(v);
          if (av > gmax) gmax = av;
        }
        /* Store scale * 256.0 in IEEE FP16 to keep scales dead-center in FP16 normal range
         * and cancel the 2^-8 shift inside Metal's branchless FP8->FP16 decoder! */
        const float sf_x256_f = gmax * (256.0f / 448.0f);
        const uint16_t sf_h = qwen4_f32_to_f16_rn(sf_x256_f);
        sfrow[g] = sf_h;
        const float eff_scale = qwen4_f16_to_f32(sf_h) * (1.0f / 256.0f);
        const float inv_s = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;
        uint8_t* wg = wrow + k0;
        for (int i = 0; i < 32; ++i) {
          wg[i] = encode_fp8_e4m3_signed_fast(gv[i] * inv_s);
        }
      }
    }
  };
  run_parallel(nt, worker);
}

float quantize_bf16_slices_to_nvfp4(const std::vector<Bf16RowSlice>& slices,
                                    int64_t total_N,
                                    int64_t K,
                                    uint8_t* dst_w,
                                    uint8_t* dst_sf,
                                    int num_threads) {
  const int64_t nblk = K / 16;
  const int64_t w_stride = K / 2;
  const int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(total_N)));
  std::vector<int64_t> row_starts(slices.size() + 1, 0);
  for (size_t s = 0; s < slices.size(); ++s) row_starts[s + 1] = row_starts[s] + slices[s].rows;

  std::vector<float> amaxes(static_cast<size_t>(nt), 0.0f);
  auto find_amax = [&](int tid) {
    const int64_t r0 = (total_N * tid) / nt;
    const int64_t r1 = (total_N * (tid + 1)) / nt;
    size_t si = 0;
    while (si + 1 < slices.size() && row_starts[si + 1] <= r0) ++si;
    float mx = 0.0f;
    for (int64_t r = r0; r < r1; ++r) {
      while (r >= row_starts[si + 1]) ++si;
      const uint16_t* row = slices[si].ptr + (r - row_starts[si]) * K;
      for (int64_t k = 0; k < K; ++k) {
        const float v = std::fabs(runtime::bf16_to_f32_host(row[k]));
        if (v > mx) mx = v;
      }
    }
    amaxes[static_cast<size_t>(tid)] = mx;
  };
  run_parallel(nt, find_amax);
  float g_amax = 0.0f;
  for (float a : amaxes) g_amax = std::max(g_amax, a);
  const float scale2 = std::max(g_amax / (6.0f * 448.0f), 1e-12f);
  const float inv_6_s2 = 1.0f / (6.0f * scale2);

  auto quant_range = [&](int tid) {
    const int64_t r0 = (total_N * tid) / nt;
    const int64_t r1 = (total_N * (tid + 1)) / nt;
    size_t si = 0;
    while (si + 1 < slices.size() && row_starts[si + 1] <= r0) ++si;
    for (int64_t r = r0; r < r1; ++r) {
      while (r >= row_starts[si + 1]) ++si;
      const uint16_t* srow = slices[si].ptr + (r - row_starts[si]) * K;
      uint8_t* wrow = dst_w + r * w_stride;
      uint8_t* sfrow = dst_sf + r * nblk;
      for (int64_t b = 0; b < nblk; ++b) {
        float bv[16];
        float bmax = 0.0f;
        const int64_t k0 = b * 16;
        for (int i = 0; i < 16; ++i) {
          const float v = runtime::bf16_to_f32_host(srow[k0 + i]);
          bv[i] = v;
          const float av = std::fabs(v);
          if (av > bmax) bmax = av;
        }
        float fp8_dec = 0.0f;
        const uint8_t sf_code = encode_fp8_e4m3_pos_fast(bmax * inv_6_s2, &fp8_dec);
        sfrow[b] = sf_code;
        const float eff = fp8_dec * scale2;
        const float inv_eff = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t* wb = wrow + b * 8;
        for (int j = 0; j < 8; ++j) {
          const uint8_t lo = encode_e2m1_fast(bv[2 * j] * inv_eff);
          const uint8_t hi = encode_e2m1_fast(bv[2 * j + 1] * inv_eff);
          wb[j] = static_cast<uint8_t>((hi << 4) | lo);
        }
      }
    }
  };
  run_parallel(nt, quant_range);
  return scale2;
}

struct Fp8ScaleInfo {
  const blocks::TensorMeta* meta = nullptr;
  const void* ptr = nullptr;
  int64_t s_rows = 1, s_cols = 1, bm = 1, bk = 1;
  float read(int64_t sr, int64_t sc) const {
    const int64_t idx = sr * s_cols + sc;
    switch (meta->dtype) {
      case blocks::SafetensorDType::kF32: return static_cast<const float*>(ptr)[idx];
      case blocks::SafetensorDType::kBF16: return runtime::bf16_to_f32_host(static_cast<const uint16_t*>(ptr)[idx]);
      case blocks::SafetensorDType::kF16: return qwen4_f16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
      default: return 1.0f;
    }
  }
};

bool find_fp8_scale(const blocks::SafetensorsLoader& ldr, const std::string& name,
                    int64_t rows, int64_t cols, Fp8ScaleInfo& out) {
  const std::string base = (name.size() > 7 && name.ends_with(".weight")) ? name.substr(0, name.size() - 7) : name;
  const blocks::TensorMeta* sm = ldr.find_tensor(base + ".weight_scale_inv");
  if (!sm) sm = ldr.find_tensor(base + ".weight_scale");
  if (!sm) sm = ldr.find_tensor(name + "_scale_inv");
  const void* sp = sm ? ldr.tensor_mmap_ptr(sm->name) : nullptr;
  if (!sm || !sp) return false;
  out.meta = sm;
  out.ptr = sp;
  if (sm->shape.size() == 2) { out.s_rows = sm->shape[0]; out.s_cols = sm->shape[1]; }
  else if (sm->shape.size() == 1 && sm->shape[0] == rows) { out.s_rows = rows; out.s_cols = 1; }
  else { out.s_rows = 1; out.s_cols = 1; }
  out.bm = std::max<int64_t>(1, (rows + out.s_rows - 1) / out.s_rows);
  out.bk = std::max<int64_t>(1, (cols + out.s_cols - 1) / out.s_cols);
  return true;
}

void dequant_fp8_rows_to_bf16(const uint8_t* w8, int64_t rows, int64_t cols,
                              const Fp8ScaleInfo& sc, std::vector<uint16_t>& out) {
  out.resize(static_cast<size_t>(rows * cols));
  const auto& fp8tab = fp8_pos_dec_table().vals;
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t sr = r / sc.bm;
    for (int64_t c = 0; c < cols; ++c) {
      const uint8_t b = w8[r * cols + c];
      const float v = ((b & 0x80u) ? -fp8tab[b & 0x7Fu] : fp8tab[b & 0x7Fu]) * sc.read(sr, c / sc.bk);
      out[static_cast<size_t>(r * cols + c)] = runtime::f32_to_bf16_rn_host(v);
    }
  }
}

LoomStatus upload_bf16_tensor_impl(const blocks::SafetensorsLoader& ldr, const std::string& name,
                                   DevBuf& dst, bool required, uint64_t* vram_used) {
  const auto* meta = ldr.find_tensor(name);
  if (!meta) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][Qwen4] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  const void* ptr = ldr.tensor_mmap_ptr(name);
  if (!ptr) {
    std::fprintf(stderr, "[Loom][Qwen4] Tensor %s not mapped\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    return dst.upload(ptr, static_cast<size_t>(meta->nbytes), vram_used) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    const size_t n = static_cast<size_t>(meta->nbytes / sizeof(float));
    std::vector<uint16_t> tmp(n);
    const auto* f = static_cast<const float*>(ptr);
    for (size_t i = 0; i < n; ++i) tmp[i] = runtime::f32_to_bf16_rn_host(f[i]);
    return dst.upload(tmp.data(), tmp.size() * sizeof(uint16_t), vram_used) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  if (meta->dtype == blocks::SafetensorDType::kF8_E4M3 && meta->shape.size() == 2) {
    Fp8ScaleInfo sc{};
    if (!find_fp8_scale(ldr, name, meta->shape[0], meta->shape[1], sc)) {
      std::fprintf(stderr, "[Loom][Qwen4] Missing FP8 scale tensor for %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    std::vector<uint16_t> tmp;
    dequant_fp8_rows_to_bf16(static_cast<const uint8_t*>(ptr), meta->shape[0], meta->shape[1], sc, tmp);
    return dst.upload(tmp.data(), tmp.size() * sizeof(uint16_t), vram_used) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  std::fprintf(stderr, "[Loom][Qwen4] Unsupported dtype %s for dense tensor %s\n",
               blocks::safetensor_dtype_name(meta->dtype), name.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

}  // namespace

uint16_t qwen4_f32_to_f16_rn(float x) {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;
  if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7BFFu);
  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (unbiased < -24) return static_cast<uint16_t>(sign);
  if (unbiased < -14) {
    const uint32_t full_m = 0x800000u | mant;
    const int32_t shift = -14 - unbiased + 13;
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t m16 = full_m >> shift;
    const uint32_t rem = full_m & ((1u << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (m16 & 1u))) ++m16;
    return static_cast<uint16_t>(sign | m16);
  }
  const uint32_t e16 = static_cast<uint32_t>(unbiased + 15);
  uint32_t m16 = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (m16 & 1u))) {
    ++m16;
    if (m16 == 0x400u) {
      if (e16 + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
      return static_cast<uint16_t>(sign | ((e16 + 1u) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (e16 << 10) | m16);
}

float qwen4_f16_to_f32(uint16_t h) {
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

void qwen4_quantize_bf16_to_fp8_g32(const uint16_t* src_bf16,
                                    int64_t N,
                                    int64_t K,
                                    uint8_t* dst_w,
                                    uint16_t* dst_sf_f16_x256,
                                    int num_threads) {
  std::vector<Bf16RowSlice> slices = {{src_bf16, N}};
  quantize_bf16_slices_to_fp8_g32(slices, N, K, dst_w, dst_sf_f16_x256, num_threads);
}

float qwen4_quantize_bf16_to_nvfp4(const uint16_t* src_bf16,
                                   int64_t N,
                                   int64_t K,
                                   uint8_t* dst_w,
                                   uint8_t* dst_sf,
                                   int num_threads) {
  std::vector<Bf16RowSlice> slices = {{src_bf16, N}};
  return quantize_bf16_slices_to_nvfp4(slices, N, K, dst_w, dst_sf, num_threads);
}

Qwen4FlashModel::~Qwen4FlashModel() {
  if (stream_) (void)loom_cuda_stream_sync(stream_);
  if (h2d_stream_) (void)loom_cuda_stream_sync(h2d_stream_);
  if (aux_stream_) (void)loom_cuda_stream_sync(aux_stream_);
  if (rollback_stream_) (void)loom_cuda_stream_sync(rollback_stream_);
  if (mtp_verify_steps_ > 0 || prefix_cache_hits_ > 0) {
    const double avg_acc =
        (mtp_verify_steps_ > 0) ? (static_cast<double>(mtp_total_accepted_) / static_cast<double>(mtp_verify_steps_)) : 0.0;
    const uint64_t l1_tot = l1_hits_ + l1_misses_;
    const double l1_pct = (l1_tot > 0) ? (100.0 * static_cast<double>(l1_hits_) / static_cast<double>(l1_tot)) : 100.0;
    std::fprintf(stderr,
                 "[Loom:perf] summary verify_steps=%llu avg_accept=%.2f prefix_hits=%llu "
                 "prefix_saved_tok=%llu l1_hit=%.1f%%\n",
                 static_cast<unsigned long long>(mtp_verify_steps_), avg_acc,
                 static_cast<unsigned long long>(prefix_cache_hits_),
                 static_cast<unsigned long long>(prefix_cache_tokens_saved_), l1_pct);
  }
  if (experts_l1_cached_) {
    const uint64_t tot = l1_hits_ + l1_misses_;
    const double hit_pct = (tot > 0) ? (100.0 * static_cast<double>(l1_hits_) / tot) : 100.0;
    std::fprintf(stderr,
                 "[Loom][Qwen4][ShuttleL1Summary] L1_hits=%llu L1_misses=%llu hit_rate=%.1f%% "
                 "H2D=%.2f GiB L1_slots=%u/%u (%.2f GiB VRAM)\n",
                 static_cast<unsigned long long>(l1_hits_),
                 static_cast<unsigned long long>(l1_misses_),
                 hit_pct,
                 static_cast<double>(l1_h2d_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 l1_used_, l1_capacity_,
                 static_cast<double>(l1_capacity_) * static_cast<double>(l1_slot_stride_) /
                     (1024.0 * 1024.0 * 1024.0));
  }
  if (experts_l3_tiered_) {
    const auto& st = shuttle_.stats();
    const uint64_t total_acc = st.expert_l2_hits + st.expert_l3_pageins;
    const double hit_pct = (total_acc > 0) ? (100.0 * static_cast<double>(st.expert_l2_hits) / total_acc) : 100.0;
    const double l3_gb = static_cast<double>(st.expert_l3_pageins) *
                         static_cast<double>(loader_.l3_expert_slot_bytes()) / 1e9;
    const double eff_gbps = (st.expert_l3_read_ms_total > 0.0) ? (l3_gb / (st.expert_l3_read_ms_total * 1e-3)) : 0.0;
    std::fprintf(stderr,
                 "[Loom][Qwen4][ShuttleSummary] L2_hits=%llu L3_pageins=%llu hit_rate=%.1f%% "
                 "L3_read_ms=%.1f (eff=%.2f GB/s) prefetches=%llu pre_hits=%llu (%.1f%%, pre_ms=%.1f) "
                 "L2_frames=%u/%u (%.2f GiB)\n",
                 static_cast<unsigned long long>(st.expert_l2_hits),
                 static_cast<unsigned long long>(st.expert_l3_pageins),
                 hit_pct,
                 st.expert_l3_read_ms_total,
                 eff_gbps,
                 static_cast<unsigned long long>(st.expert_l3_prefetches),
                 static_cast<unsigned long long>(st.expert_l3_prefetch_hits),
                 st.expert_l3_prefetches > 0
                     ? (100.0 * static_cast<double>(st.expert_l3_prefetch_hits) / st.expert_l3_prefetches)
                     : 0.0,
                 st.expert_l3_prefetch_ms_total,
                 st.experts_l2_used,
                 st.experts_l2_capacity,
                 static_cast<double>(st.experts_l2_bytes) / (1024.0 * 1024.0 * 1024.0));
  }
  shuttle_.reset();
  graph_runner_.clear();
  rb_graph_runner_.clear();
  for (auto& kv : seqs_) {
    if (!kv.second) continue;
    for (auto& b : kv.second->delta_states) { if (b.borrowed) b.reset(); }
    for (auto& b : kv.second->delta_conv_states) { if (b.borrowed) b.reset(); }
    if (kv.second->ple_conv_state.borrowed) kv.second->ple_conv_state.reset();
  }
  seqs_.clear();
  recycled_seqs_.clear();
  vision_encoder_.reset();
  stop_async_host_reaper();
  kv_pool_.reset();
  rpool_.reset();
  layers_.clear();
  rollback_ = Qwen4RollbackScratch{};
  dflash2_ = Qwen4Dflash2Gpu{};
  mtp_ = Qwen4MtpGpu{};
  d_expert_hits_.reset();
  d_expert_slab_.reset();
  embed_tokens_.reset();
  lm_head_.reset();
  if (host_ple_pinned_) { loom_cuda_host_free(host_ple_pinned_); host_ple_pinned_ = nullptr; host_ple_pinned_cap_ = 0; }
  if (embed_bounce_4k_) { pal::free_aligned_4k(embed_bounce_4k_); embed_bounce_4k_ = nullptr; }
  for (void** ev : {&moe_fork_ev_, &moe_join_ev_, &dflash2_commit_start_ev_, &dflash2_commit_done_ev_,
                    &rollback_done_ev_, &l3_router_ev_, &h2d_done_ev_, &l1_moe_done_ev_}) {
    if (*ev) { loom_cuda_event_destroy(*ev); *ev = nullptr; }
  }
  for (void** st : {&aux_stream_, &rollback_stream_, &h2d_stream_, &stream_}) {
    if (*st) { loom_cuda_stream_destroy(*st); *st = nullptr; }
  }
}

LoomStatus Qwen4FlashModel::parse_config(const std::string& model_dir) {
  std::string raw;
  const std::string path = model_dir + "/config.json";
  if (!read_file_to_string(path, raw)) {
    std::fprintf(stderr, "[Loom][Qwen4] Failed to read %s\n", path.c_str());
    return LOOM_ERR_IO;
  }
  runtime::JsonVal root;
  runtime::MiniJsonParser parser(raw);
  if (!parser.parse(root) || !root.is_obj()) {
    std::fprintf(stderr, "[Loom][Qwen4] Failed to parse %s\n", path.c_str());
    return LOOM_ERR_IO;
  }

  const runtime::JsonVal* tc = root.get("text_config");
  if (!tc || !tc->is_obj()) tc = &root;

  cfg_.hidden_size = json_u32(tc, "hidden_size", 2048);
  cfg_.hc_count = json_u32(tc, "hc_count", 4);
  cfg_.hc_lowrank = json_u32(tc, "hc_lowrank", 256);
  cfg_.num_hidden_layers = json_u32(tc, "num_hidden_layers", 40);
  cfg_.vocab_size = json_u32(tc, "vocab_size", 248320);
  cfg_.max_position_embeddings = json_u32(tc, "max_position_embeddings", 1048576);
  cfg_.bos_token_id = json_i32(tc, "bos_token_id", 248044);
  cfg_.eos_token_id = json_i32(tc, "eos_token_id", 248044);
  cfg_.rms_norm_eps = json_f32(tc, "rms_norm_eps", 1e-6f);
  cfg_.tie_word_embeddings = json_bool(tc, "tie_word_embeddings", false);

  cfg_.linear_num_key_heads = json_u32(tc, "linear_num_key_heads", 16);
  cfg_.linear_key_head_dim = json_u32(tc, "linear_key_head_dim", 128);
  cfg_.linear_num_value_heads = json_u32(tc, "linear_num_value_heads", 32);
  cfg_.linear_value_head_dim = json_u32(tc, "linear_value_head_dim", 128);
  cfg_.linear_conv_kernel_dim = json_u32(tc, "linear_conv_kernel_dim", 4);

  cfg_.num_attention_heads = json_u32(tc, "num_attention_heads", 16);
  cfg_.num_key_value_heads = json_u32(tc, "num_key_value_heads", 2);
  cfg_.head_dim = json_u32(tc, "head_dim", 256);
  cfg_.partial_rotary_factor = json_f32(tc, "partial_rotary_factor", 0.25f);
  cfg_.rope_theta = json_f32(tc, "rope_theta", 10000000.0f);
  bool mrope_supported = true;
  std::string mrope_err;
  if (const auto* rp = tc->get("rope_parameters"); rp && rp->is_obj()) {
    cfg_.partial_rotary_factor = json_f32(rp, "partial_rotary_factor", cfg_.partial_rotary_factor);
    cfg_.rope_theta = json_f32(rp, "rope_theta", cfg_.rope_theta);
    if (const auto* ms = rp->get("mrope_section")) {
      if (!ms->is_arr() || ms->arr().size() != 3) {
        mrope_supported = false;
        mrope_err = "mrope_section must be a 3-element integer array";
      } else {
        for (size_t i = 0; i < 3; ++i) {
          const auto& v = ms->arr()[i];
          const double d = v.is_num() ? v.num() : -1.0;
          if (!v.is_num() || !std::isfinite(d) || std::floor(d) != d || d < 0.0 ||
              d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
            mrope_supported = false;
            mrope_err = "mrope_section contains non-integral or out-of-range element";
            break;
          }
          cfg_.mrope_section[i] = static_cast<int32_t>(d);
        }
      }
    }
    if (const auto* mi = rp->get("mrope_interleaved")) {
      if (!mi->is_bool()) {
        mrope_supported = false;
        mrope_err = "mrope_interleaved must be boolean";
      } else if (!mi->boolean()) {
        mrope_supported = false;
        mrope_err = "non-interleaved MRoPE (mrope_interleaved=false) is not supported";
      }
    }
  }
  cfg_.rotary_dim = static_cast<uint32_t>(std::lround(static_cast<double>(cfg_.head_dim) * cfg_.partial_rotary_factor));
  {
    const int64_t mrope_sum = static_cast<int64_t>(cfg_.mrope_section[0]) +
                              static_cast<int64_t>(cfg_.mrope_section[1]) +
                              static_cast<int64_t>(cfg_.mrope_section[2]);
    if (mrope_sum != static_cast<int64_t>(cfg_.rotary_dim / 2u)) {
      mrope_supported = false;
      mrope_err = "sum(mrope_section) does not match rotary_dim / 2";
    }
  }

  cfg_.indexer_n_heads = json_u32(tc, "indexer_n_heads", 4);
  cfg_.indexer_kv_heads = json_u32(tc, "indexer_kv_heads", 1);
  cfg_.indexer_head_dim = json_u32(tc, "indexer_head_dim", 128);
  cfg_.indexer_budget = json_u32(tc, "indexer_budget", 2048);
  cfg_.indexer_compress_ratio = json_u32(tc, "indexer_compress_ratio", 4);

  cfg_.num_experts = json_u32(tc, "num_experts", 256);
  cfg_.num_experts_per_tok = json_u32(tc, "num_experts_per_tok", 8);
  cfg_.moe_intermediate_size = json_u32(tc, "moe_intermediate_size", 512);
  cfg_.shared_expert_intermediate_size = json_u32(tc, "shared_expert_intermediate_size", 512);
  cfg_.norm_topk_prob = json_bool(tc, "norm_topk_prob", true);

  cfg_.ple_embed_dim = json_u32(tc, "ple_embed_dim", 2048);
  cfg_.ngram_size = json_u32(tc, "ngram_size", 3);
  cfg_.heads_per_ngram = json_u32(tc, "heads_per_ngram", 8);
  cfg_.ple_conv_kernel_size = json_u32(tc, "ple_conv_kernel_size", 4);
  cfg_.split_ngram_parts = json_u32(tc, "split_ngram_parts", 128);
  cfg_.ple_layer_ids.clear();
  if (const auto* pls = tc->get("ple_layer_ids"); pls && pls->is_arr()) {
    for (const auto& elem : pls->arr()) {
      if (elem.is_num()) cfg_.ple_layer_ids.push_back(static_cast<uint32_t>(elem.num()));
    }
  }

  cfg_.mtp_num_hidden_layers = json_u32(tc, "mtp_num_hidden_layers", 0);

  cfg_.checkpoint_is_fp8 = false;
  cfg_.checkpoint_fp8_block_m = 128;
  cfg_.checkpoint_fp8_block_k = 128;
  const runtime::JsonVal* qc = root.get("quantization_config");
  if (!qc || !qc->is_obj()) qc = tc->get("quantization_config");
  if (qc && qc->is_obj()) {
    if (const auto* qm = qc->get("quant_method"); qm && qm->is_str()) {
      std::string lower = qm->str();
      for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (lower.find("fp8") != std::string::npos) {
        cfg_.checkpoint_is_fp8 = true;
      }
    }
    if (const auto* wbs = qc->get("weight_block_size"); wbs && wbs->is_arr() && wbs->arr().size() >= 2 &&
        wbs->arr()[0].is_num() && wbs->arr()[1].is_num()) {
      const int32_t bm = static_cast<int32_t>(wbs->arr()[0].num());
      const int32_t bk = static_cast<int32_t>(wbs->arr()[1].num());
      if (bm > 0 && bk > 0) {
        cfg_.checkpoint_fp8_block_m = bm;
        cfg_.checkpoint_fp8_block_k = bk;
      }
    }
  }

  cfg_.layer_is_full_attn.assign(cfg_.num_hidden_layers, false);
  const uint32_t full_interval = json_u32(tc, "full_attention_interval", 4);
  if (const auto* lt = tc->get("layer_types"); lt && lt->is_arr() && lt->arr().size() == cfg_.num_hidden_layers) {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      if (lt->arr()[i].is_str()) {
        const std::string& s = lt->arr()[i].str();
        cfg_.layer_is_full_attn[i] = (s == "full_attention" || s == "indexed_attention");
      }
    }
  } else {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      cfg_.layer_is_full_attn[i] = (((i + 1u) % full_interval) == 0u);
    }
  }

  /* Parse native multimodal vision_config + special vision token IDs + preprocessor_config.json. */
  cfg_.has_vision = false;
  cfg_.vision_cfg = vision::Qwen4VisionConfig{};
  if (const auto* vc = root.get("vision_config"); vc && vc->is_obj()) {
    cfg_.has_vision = true;
    auto& vcfg = cfg_.vision_cfg;
    auto read_i32_opt = [](const runtime::JsonVal& obj, const char* k, int32_t& dst) -> bool {
      const auto* v = obj.get(k);
      return v != nullptr && v->as_i32(dst);
    };
    vc->read_i32("hidden_size", vcfg.hidden_size);
    vc->read_i32("intermediate_size", vcfg.intermediate_size);
    if (!read_i32_opt(*vc, "depth", vcfg.depth)) {
      vc->read_i32("num_hidden_layers", vcfg.depth);
    }
    if (!read_i32_opt(*vc, "num_heads", vcfg.num_heads)) {
      vc->read_i32("num_attention_heads", vcfg.num_heads);
    }
    if (!read_i32_opt(*vc, "in_channels", vcfg.in_channels)) {
      vc->read_i32("num_channels", vcfg.in_channels);
    }
    vc->read_i32("patch_size", vcfg.patch_size);
    vc->read_i32("temporal_patch_size", vcfg.temporal_patch_size);
    vc->read_i32("spatial_merge_size", vcfg.spatial_merge_size);
    vc->read_i32("num_position_embeddings", vcfg.num_position_embeddings);
    vc->read_i32("out_hidden_size", vcfg.out_hidden_size);
    vc->read_f32("layer_norm_eps", vcfg.layer_norm_eps);
    if (const auto* ha = vc->get("hidden_act"); ha && ha->is_str()) {
      vcfg.hidden_act = ha->str();
    }
    if (const auto* ds = vc->get("deepstack_visual_indexes"); ds && ds->is_arr() && !ds->arr().empty()) {
      vcfg.has_deepstack = true;
    }
    if (vcfg.out_hidden_size <= 0) vcfg.out_hidden_size = static_cast<int32_t>(cfg_.hidden_size);

    auto read_tok_id = [&](const char* k1, const char* k2, int32_t& dst) {
      if (read_i32_opt(root, k1, dst)) return;
      if (k2 && read_i32_opt(root, k2, dst)) return;
      if (tc && tc != &root) {
        if (read_i32_opt(*tc, k1, dst)) return;
        if (k2) read_i32_opt(*tc, k2, dst);
      }
    };
    read_tok_id("vision_start_token_id", "image_start_token_id", vcfg.vision_start_token_id);
    read_tok_id("vision_end_token_id", "image_end_token_id", vcfg.vision_end_token_id);
    read_tok_id("image_token_id", nullptr, vcfg.image_token_id);

    bool proc_cfg_valid = true;
    std::string proc_cfg_err;
    auto parse_rgb_f32 = [&](const runtime::JsonVal& obj, const char* key, float dst[3]) -> bool {
      const auto* arr = obj.get(key);
      if (!arr || arr->is_null()) return true;
      if (!arr->is_arr() || arr->arr().size() != 3) {
        proc_cfg_err = std::string(key) + " must be a 3-element numeric array";
        return false;
      }
      for (size_t i = 0; i < 3; ++i) {
        if (!arr->arr()[i].is_num()) {
          proc_cfg_err = std::string(key) + " contains non-numeric element";
          return false;
        }
        const float f = static_cast<float>(arr->arr()[i].num());
        if (!std::isfinite(f)) {
          proc_cfg_err = std::string(key) + " contains non-finite or overflowing float32 element";
          return false;
        }
        dst[i] = f;
      }
      return true;
    };
    auto parse_opt_i32 = [&](const runtime::JsonVal& obj, const char* key, int32_t& dst) -> bool {
      const auto* v = obj.get(key);
      if (!v || v->is_null()) return true;
      if (!v->as_i32(dst)) {
        proc_cfg_err = std::string(key) + " must be a finite integer in int32 range";
        return false;
      }
      return true;
    };
    auto parse_opt_max_pixels = [&](const runtime::JsonVal& obj, const char* key, int32_t& dst) -> bool {
      const auto* v = obj.get(key);
      if (!v || v->is_null()) return true;
      int64_t val = 0;
      if (!v->as_i64(val)) {
        proc_cfg_err = std::string(key) + " must be a finite integer";
        return false;
      }
      if (val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        dst = std::numeric_limits<int32_t>::max();
      } else if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min())) {
        proc_cfg_err = std::string(key) + " must be a finite integer in int32 range";
        return false;
      } else {
        dst = static_cast<int32_t>(val);
      }
      return true;
    };
    for (const char* proc_fn : {"preprocessor_config.json", "processor_config.json"}) {
      const std::filesystem::path pp = std::filesystem::path(model_dir) / proc_fn;
      std::error_code ec;
      if (!std::filesystem::exists(pp, ec) || ec) continue;
      std::string pstr;
      if (!read_file_to_string(pp.string(), pstr)) {
        proc_cfg_valid = false;
        proc_cfg_err = std::string("failed to read ") + proc_fn;
        break;
      }
      runtime::JsonVal proot;
      runtime::MiniJsonParser pparser(pstr);
      if (!pparser.parse(proot) || !proot.is_obj()) {
        proc_cfg_valid = false;
        proc_cfg_err = std::string("failed to parse JSON object in ") + proc_fn;
        break;
      }
      const runtime::JsonVal* ip = proot.get("image_processor");
      if (ip && !ip->is_null() && !ip->is_obj()) {
        proc_cfg_valid = false;
        proc_cfg_err = std::string("image_processor must be an object in ") + proc_fn;
        break;
      }
      const runtime::JsonVal& pj = (ip && !ip->is_null()) ? *ip : proot;
      if (const auto* sz = pj.get("size"); sz && !sz->is_null()) {
        if (!sz->is_obj() ||
            !parse_opt_i32(*sz, "shortest_edge", vcfg.min_pixels) ||
            !parse_opt_max_pixels(*sz, "longest_edge", vcfg.max_pixels)) {
          proc_cfg_valid = false;
          if (proc_cfg_err.empty()) {
            proc_cfg_err = std::string("size must be an object in ") + proc_fn;
          } else {
            proc_cfg_err += std::string(" in ") + proc_fn;
          }
          break;
        }
      }
      if (!parse_opt_i32(pj, "min_pixels", vcfg.min_pixels) ||
          !parse_opt_max_pixels(pj, "max_pixels", vcfg.max_pixels) ||
          !parse_rgb_f32(pj, "image_mean", vcfg.image_mean) ||
          !parse_rgb_f32(pj, "image_std", vcfg.image_std)) {
        proc_cfg_valid = false;
        proc_cfg_err += std::string(" in ") + proc_fn;
        break;
      }
    }

    /* Cap effective max_pixels to 4,194,304 (2048x2048 -> <=16,384 patches, <=4,096 visual tokens)
     * so high-res 4K/12MP inputs smoothly smart_resize inside the ViT work budget instead of 400-rejecting! */
    constexpr int32_t kSafeMaxPixels = 4194304;
    if (proc_cfg_valid && vcfg.max_pixels > kSafeMaxPixels) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] Clamping vision max_pixels %d -> %d (<=2048x2048) to fit ViT work budget\n",
                   vcfg.max_pixels, kSafeMaxPixels);
      vcfg.max_pixels = kSafeMaxPixels;
    }

    std::string verr;
    const int32_t vocab_i32 = static_cast<int32_t>(cfg_.vocab_size);
    if (!proc_cfg_valid) {
      std::fprintf(stderr, "[Loom][Qwen4] Disabling vision: malformed processor config (%s)\n",
                   proc_cfg_err.c_str());
      cfg_.has_vision = false;
    } else if (!mrope_supported) {
      std::fprintf(stderr, "[Loom][Qwen4] Disabling vision: unsupported MRoPE config (%s)\n", mrope_err.c_str());
      cfg_.has_vision = false;
    } else if (!vision::Qwen4VisionEncoder::validate_config(vcfg, &verr)) {
      std::fprintf(stderr, "[Loom][Qwen4] Disabling vision: invalid vision_config (%s)\n", verr.c_str());
      cfg_.has_vision = false;
    } else if (vcfg.out_hidden_size != static_cast<int32_t>(cfg_.hidden_size)) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] Disabling vision: vision out_hidden_size (%d) != text hidden_size (%u)\n",
                   vcfg.out_hidden_size, cfg_.hidden_size);
      cfg_.has_vision = false;
    } else if (vcfg.vision_start_token_id < 0 || vcfg.vision_start_token_id >= vocab_i32 ||
               vcfg.vision_end_token_id < 0 || vcfg.vision_end_token_id >= vocab_i32 ||
               vcfg.image_token_id < 0 || vcfg.image_token_id >= vocab_i32) {
      std::fprintf(stderr, "[Loom][Qwen4] Disabling vision: special image token IDs out of vocab range\n");
      cfg_.has_vision = false;
    }
  }

  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::upload_bf16_tensor(const std::string& name, DevBuf& dst, bool required) {
  return upload_bf16_tensor_impl(loader_, name, dst, required, &vram_used_bytes_);
}

LoomStatus Qwen4FlashModel::upload_bf16_concat(const std::vector<std::string>& names, DevBuf& dst) {
  size_t total_bytes = 0;
  std::vector<const blocks::TensorMeta*> metas;
  std::vector<const void*> ptrs;
  metas.reserve(names.size());
  ptrs.reserve(names.size());
  for (const auto& name : names) {
    const auto* m = loader_.find_tensor(name);
    const void* p = loader_.tensor_mmap_ptr(name);
    if (!m || !p || m->dtype != blocks::SafetensorDType::kBF16) {
      std::fprintf(stderr, "[Loom][Qwen4] Missing or non-BF16 concat tensor: %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    metas.push_back(m);
    ptrs.push_back(p);
    total_bytes += static_cast<size_t>(m->nbytes);
  }
  if (!dst.alloc(total_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  size_t off = 0;
  for (size_t i = 0; i < metas.size(); ++i) {
    const size_t nb = static_cast<size_t>(metas[i]->nbytes);
    if (loom_cuda_memcpy_h2d(stream_, static_cast<uint8_t*>(dst.ptr) + off, ptrs[i], nb) != 0) {
      return LOOM_ERR_CUDA;
    }
    off += nb;
  }
  return loom_cuda_stream_sync(stream_) == 0 ? LOOM_OK : LOOM_ERR_CUDA;
}

LoomStatus Qwen4FlashModel::upload_dense_concat_from(const blocks::SafetensorsLoader& ldr,
                                                     const std::vector<std::string>& names,
                                                     Qwen4DenseQuant q,
                                                     Qwen4DenseMat& dst) {
  dst.reset();
  if (names.empty()) return LOOM_ERR_INVALID_ARG;
  struct DenseSlice {
    const void* ptr = nullptr;
    Fp8ScaleInfo sc{};
    int64_t rows = 0;
    bool is_fp8 = false;
  };
  std::vector<DenseSlice> dslices;
  dslices.reserve(names.size());
  int64_t total_rows = 0;
  int64_t cols = -1;
  bool any_fp8_src = false;
  for (const auto& name : names) {
    const auto* m = ldr.find_tensor(name);
    const void* p = ldr.tensor_mmap_ptr(name);
    if (!m || !p || m->shape.size() != 2 ||
        (m->dtype != blocks::SafetensorDType::kBF16 && m->dtype != blocks::SafetensorDType::kF8_E4M3)) {
      std::fprintf(stderr, "[Loom][Qwen4] Missing or invalid 2D BF16/FP8 dense tensor: %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    const int64_t r = m->shape[0];
    const int64_t c = m->shape[1];
    if (cols < 0) cols = c;
    if (c != cols) {
      std::fprintf(stderr, "[Loom][Qwen4] Mismatched cols in dense concat: %s (%lld vs %lld)\n",
                   name.c_str(), static_cast<long long>(c), static_cast<long long>(cols));
      return LOOM_ERR_INVALID_ARG;
    }
    DenseSlice sl{};
    sl.ptr = p;
    sl.rows = r;
    sl.is_fp8 = (m->dtype == blocks::SafetensorDType::kF8_E4M3);
    if (sl.is_fp8) {
      any_fp8_src = true;
      if (!find_fp8_scale(ldr, name, r, c, sl.sc)) {
        std::fprintf(stderr, "[Loom][Qwen4] Missing FP8 scale tensor for dense weight: %s\n", name.c_str());
        return LOOM_ERR_IO;
      }
    }
    dslices.push_back(sl);
    total_rows += r;
  }

  /* Guard quantization against unsupported backends or unaligned K. */
  if (q == Qwen4DenseQuant::kRowFP8 &&
      ((cols & 127) != 0 || unified_memory_ || loom_cuda_has_sm120_mxfp8() == 0)) {
    q = dense_quant_;
  }
  if (q == Qwen4DenseQuant::kFP8 && ((cols & 31) != 0 || loom_device_nvfp4_scales_are_linear() == 0)) {
    q = Qwen4DenseQuant::kBF16;
  }

  dst.quant = q;
  dst.rows = static_cast<int32_t>(total_rows);
  dst.cols = static_cast<int32_t>(cols);

  const int nthreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const auto& fp8tab = fp8_pos_dec_table().vals;

  if (q == Qwen4DenseQuant::kRowFP8) {
    const size_t w_bytes = static_cast<size_t>(total_rows * cols);
    const size_t sc_bytes = static_cast<size_t>(total_rows) * sizeof(float);
    std::vector<uint8_t> h_w(w_bytes);
    std::vector<float> h_sc(static_cast<size_t>(total_rows), 1.0f);
    std::vector<int64_t> row_starts(dslices.size() + 1, 0);
    for (size_t s = 0; s < dslices.size(); ++s) row_starts[s + 1] = row_starts[s] + dslices[s].rows;
    const int nt = std::max(1, std::min<int>(nthreads, static_cast<int>(total_rows)));
    auto worker = [&](int tid) {
      const int64_t r0 = (total_rows * tid) / nt;
      const int64_t r1 = (total_rows * (tid + 1)) / nt;
      size_t si = 0;
      while (si + 1 < dslices.size() && row_starts[si + 1] <= r0) ++si;
      std::vector<float> row_f(static_cast<size_t>(cols));
      for (int64_t r = r0; r < r1; ++r) {
        while (r >= row_starts[si + 1]) ++si;
        const auto& sl = dslices[si];
        const int64_t lr = r - row_starts[si];
        float amax = 0.0f;
        if (!sl.is_fp8) {
          const auto* srow = static_cast<const uint16_t*>(sl.ptr) + lr * cols;
          for (int64_t c = 0; c < cols; ++c) {
            const float v = runtime::bf16_to_f32_host(srow[c]);
            row_f[static_cast<size_t>(c)] = v;
            amax = std::max(amax, std::fabs(v));
          }
        } else {
          const auto* w8 = static_cast<const uint8_t*>(sl.ptr) + lr * cols;
          const int64_t sr = lr / sl.sc.bm;
          for (int64_t c = 0; c < cols; ++c) {
            const uint8_t b = w8[c];
            const float v = ((b & 0x80u) ? -fp8tab[b & 0x7Fu] : fp8tab[b & 0x7Fu]) * sl.sc.read(sr, c / sl.sc.bk);
            row_f[static_cast<size_t>(c)] = v;
            amax = std::max(amax, std::fabs(v));
          }
        }
        const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        h_sc[static_cast<size_t>(r)] = sc;
        uint8_t* wrow = h_w.data() + static_cast<size_t>(r * cols);
        for (int64_t c = 0; c < cols; ++c) wrow[c] = encode_fp8_e4m3_signed_fast(row_f[static_cast<size_t>(c)] * inv);
      }
    };
    run_parallel(nt, worker);
    if (!dst.data.upload(h_w.data(), w_bytes, &vram_used_bytes_) ||
        !dst.scales.upload(h_sc.data(), sc_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  }

  if (q == Qwen4DenseQuant::kBF16) {
    const size_t total_bf16_bytes = static_cast<size_t>(total_rows * cols) * sizeof(uint16_t);
    if (!dst.data.alloc(total_bf16_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    size_t off = 0;
    std::vector<uint16_t> tmp;
    for (const auto& sl : dslices) {
      const size_t nb = static_cast<size_t>(sl.rows * cols) * sizeof(uint16_t);
      const void* src_p = sl.ptr;
      if (sl.is_fp8) {
        dequant_fp8_rows_to_bf16(static_cast<const uint8_t*>(sl.ptr), sl.rows, cols, sl.sc, tmp);
        src_p = tmp.data();
      }
      if (loom_cuda_memcpy_h2d(stream_, static_cast<uint8_t*>(dst.data.ptr) + off, src_p, nb) != 0) {
        return LOOM_ERR_CUDA;
      }
      off += nb;
    }
    return loom_cuda_stream_sync(stream_) == 0 ? LOOM_OK : LOOM_ERR_CUDA;
  }

  const size_t w_bytes = static_cast<size_t>(total_rows * cols);
  const int64_t ng = cols / 32;
  const size_t sf_bytes = static_cast<size_t>(total_rows * ng) * sizeof(uint16_t);

  auto fill_fp8_g32 = [&](uint8_t* dst_w, uint16_t* dst_sf) {
    if (!any_fp8_src) {
      std::vector<Bf16RowSlice> b_slices;
      b_slices.reserve(dslices.size());
      for (const auto& sl : dslices) {
        b_slices.push_back(Bf16RowSlice{static_cast<const uint16_t*>(sl.ptr), sl.rows});
      }
      quantize_bf16_slices_to_fp8_g32(b_slices, total_rows, cols, dst_w, dst_sf, nthreads);
      return;
    }
    int64_t row_off = 0;
    std::vector<uint16_t> tmp;
    for (const auto& sl : dslices) {
      uint8_t* sw = dst_w + row_off * cols;
      uint16_t* ssf = dst_sf + row_off * ng;
      if (!sl.is_fp8) {
        qwen4_quantize_bf16_to_fp8_g32(static_cast<const uint16_t*>(sl.ptr), sl.rows, cols, sw, ssf, nthreads);
      } else {
        /* Lossless native FP8 pass-through when bk is a multiple of 32 and scales fit in FP16*256! */
        bool lossless_ok = ((sl.sc.bk & 31) == 0);
        for (int64_t sr = 0; sr < sl.sc.s_rows && lossless_ok; ++sr) {
          for (int64_t sc = 0; sc < sl.sc.s_cols && lossless_ok; ++sc) {
            if (std::fabs(sl.sc.read(sr, sc)) > 250.0f) lossless_ok = false;
          }
        }
        if (lossless_ok) {
          std::memcpy(sw, sl.ptr, static_cast<size_t>(sl.rows * cols));
          for (int64_t r = 0; r < sl.rows; ++r) {
            const int64_t sr = r / sl.sc.bm;
            uint16_t* sfrow = ssf + r * ng;
            for (int64_t g = 0; g < ng; ++g) {
              sfrow[g] = qwen4_f32_to_f16_rn(sl.sc.read(sr, (g * 32) / sl.sc.bk) * 256.0f);
            }
          }
        } else {
          dequant_fp8_rows_to_bf16(static_cast<const uint8_t*>(sl.ptr), sl.rows, cols, sl.sc, tmp);
          qwen4_quantize_bf16_to_fp8_g32(tmp.data(), sl.rows, cols, sw, ssf, nthreads);
        }
      }
      row_off += sl.rows;
    }
  };

  if (unified_memory_) {
    if (!dst.data.alloc(w_bytes, &vram_used_bytes_) ||
        !dst.scales.alloc(sf_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    fill_fp8_g32(static_cast<uint8_t*>(dst.data.ptr), static_cast<uint16_t*>(dst.scales.ptr));
    return LOOM_OK;
  }
  std::vector<uint8_t> h_w(w_bytes);
  std::vector<uint16_t> h_sf(static_cast<size_t>(total_rows * ng));
  fill_fp8_g32(h_w.data(), h_sf.data());
  if (!dst.data.upload(h_w.data(), h_w.size(), &vram_used_bytes_) ||
      !dst.scales.upload(h_sf.data(), sf_bytes, &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::upload_dense_mat_from(const blocks::SafetensorsLoader& ldr,
                                                  const std::string& name,
                                                  Qwen4DenseQuant q,
                                                  Qwen4DenseMat& dst) {
  return upload_dense_concat_from(ldr, {name}, q, dst);
}

LoomStatus Qwen4FlashModel::upload_dense_mat(const std::string& name, Qwen4DenseQuant q, Qwen4DenseMat& dst) {
  return upload_dense_mat_from(loader_, name, q, dst);
}

LoomStatus Qwen4FlashModel::upload_dense_concat(const std::vector<std::string>& names,
                                                Qwen4DenseQuant q,
                                                Qwen4DenseMat& dst) {
  return upload_dense_concat_from(loader_, names, q, dst);
}

LoomStatus Qwen4FlashModel::upload_hc_weights_from(const blocks::SafetensorsLoader& ldr,
                                                   const std::string& prefix,
                                                   bool has_inject,
                                                   Qwen4HcWeights& out) {
  out.has_inject = has_inject;
  LoomStatus st = upload_bf16_tensor_impl(ldr, prefix + ".hc_norm.weight", out.hc_norm, true, &vram_used_bytes_);
  if (st != LOOM_OK) return st;
  if (has_inject) {
    st = upload_dense_concat_from(ldr,
                                  {prefix + ".input_mix_weight_down.weight", prefix + ".block_inject_weight.weight"},
                                  dense_proj_quant_, out.down_and_inj);
  } else {
    st = upload_dense_mat_from(ldr, prefix + ".input_mix_weight_down.weight", dense_proj_quant_, out.down_and_inj);
  }
  if (st != LOOM_OK) return st;
  return upload_dense_mat_from(ldr, prefix + ".input_mix_weight_up.weight", hc_quant_, out.up);
}

LoomStatus Qwen4FlashModel::upload_hc_weights(const std::string& prefix, bool has_inject, Qwen4HcWeights& out) {
  return upload_hc_weights_from(loader_, prefix, has_inject, out);
}

LoomStatus Qwen4FlashModel::init_ple_layer(uint32_t layer_idx, std::unique_ptr<Qwen4PleWeights>& out_ple) {
  const std::string p = "model.language_model.layers." + std::to_string(layer_idx) + ".ple";
  auto ple = std::make_unique<Qwen4PleWeights>();
  ple->layer_idx = layer_idx;

  LoomStatus st = upload_bf16_tensor(p + ".key_proj.weight", ple->key_proj);
  if (st != LOOM_OK) return st;
  st = upload_bf16_tensor(p + ".value_proj.weight", ple->value_proj);
  if (st != LOOM_OK) return st;
  st = upload_bf16_tensor(p + ".norm_key.weight", ple->norm_key);
  if (st != LOOM_OK) return st;
  st = upload_bf16_tensor(p + ".norm_query.weight", ple->norm_query);
  if (st != LOOM_OK) return st;
  st = upload_bf16_tensor(p + ".norm_conv.weight", ple->norm_conv);
  if (st != LOOM_OK) return st;
  st = upload_bf16_tensor(p + ".conv1d.weight", ple->conv1d_w);
  if (st != LOOM_OK) return st;

  /* Read scalar weight_scale & I64 hash metadata tensors (F32 in NVFP4 checkpoints, BF16/F16 in FP8 checkpoints). */
  const std::string pe = p + ".ple_embedding";
  if (const auto* ms = loader_.find_tensor(pe + ".ngram_embedding.weight_scale")) {
    const void* ptr = loader_.tensor_mmap_ptr(ms->name);
    if (ptr && ms->dtype == blocks::SafetensorDType::kF32 && ms->nbytes >= 4) {
      std::memcpy(&ple->weight_scale, ptr, sizeof(float));
    } else if (ptr && ms->dtype == blocks::SafetensorDType::kBF16 && ms->nbytes >= 2) {
      uint16_t raw = 0;
      std::memcpy(&raw, ptr, sizeof(raw));
      ple->weight_scale = runtime::bf16_to_f32_host(raw);
    } else if (ptr && ms->dtype == blocks::SafetensorDType::kF16 && ms->nbytes >= 2) {
      uint16_t raw = 0;
      std::memcpy(&raw, ptr, sizeof(raw));
      ple->weight_scale = qwen4_f16_to_f32(raw);
    } else {
      std::fprintf(stderr, "[Loom][Qwen4][PLE] WARNING: Unsupported ngram_embedding.weight_scale dtype=%s nbytes=%llu\n",
                   blocks::safetensor_dtype_name(ms->dtype), static_cast<unsigned long long>(ms->nbytes));
    }
  }
  auto read_i64_vec = [&](const std::string& tname, std::vector<int64_t>& dst) -> bool {
    const auto* m = loader_.find_tensor(tname);
    const void* ptr = loader_.tensor_mmap_ptr(tname);
    if (!m || !ptr || m->dtype != blocks::SafetensorDType::kI64) return false;
    const size_t n = static_cast<size_t>(m->nbytes / sizeof(int64_t));
    dst.resize(n);
    std::memcpy(dst.data(), ptr, n * sizeof(int64_t));
    return true;
  };
  if (!read_i64_vec(pe + ".layer_multipliers", ple->layer_multipliers) ||
      !read_i64_vec(pe + ".ngram_heads_offsets", ple->ngram_heads_offsets) ||
      !read_i64_vec(pe + ".ngram_heads_vocab_sizes", ple->ngram_heads_vocab_sizes)) {
    std::fprintf(stderr, "[Loom][Qwen4][PLE] Missing I64 n-gram metadata tensors for layer %u\n", layer_idx);
    return LOOM_ERR_IO;
  }

  /* Discover all split FP8 E4M3 shards (shard_0 .. shard_{N-1}) and decide ShuttlePaging tier:
   *   - Tier 2 L2-RAM (zero NVMe stall!): auto-promoted when total Host RAM has >= 16 GiB headroom
   *     above expert slab + PLE table (e.g., 64-128 GiB PCs), or forced via LOOM_QWEN4_PLE_TIER=ram.
   *   - Tier 3 L3-NVMe (0 GiB RAM!): automatic on 16-48 GiB hosts or LOOM_QWEN4_PLE_TIER=nvme. */
  int64_t total_ple_rows_est = 0;
  int64_t ple_dim_est = 128;
  for (uint32_t s = 0; s < cfg_.split_ngram_parts; ++s) {
    const std::string sname = pe + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
    const auto* m = loader_.find_tensor(sname);
    if (!m || m->shape.size() != 2 || m->dtype != blocks::SafetensorDType::kF8_E4M3) {
      std::fprintf(stderr, "[Loom][Qwen4][PLE] Missing or invalid FP8 shard tensor: %s\n", sname.c_str());
      return LOOM_ERR_IO;
    }
    total_ple_rows_est += m->shape[0];
    ple_dim_est = m->shape[1];
  }
  const uint64_t ple_bytes_est = static_cast<uint64_t>(total_ple_rows_est) * static_cast<uint64_t>(ple_dim_est);
  const uint64_t total_host_ram = pal::probe_total_host_ram_bytes();
  const auto tc = runtime::current_tuning_config();
  bool promote_ple_l2 = false;
  if (!tc.qwen4_ple_tier.empty()) {
    std::string low = tc.qwen4_ple_tier;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (low == "ram" || low == "l2" || low == "1") promote_ple_l2 = true;
    else if (low == "nvme" || low == "l3" || low == "0") promote_ple_l2 = false;
  } else if (!unified_memory_ && !experts_l3_tiered_ && shuttle_expert_budget_bytes_ == 0) {
    const uint64_t need_ram = est_expert_bytes_ + ple_bytes_est + 16ULL * 1024 * 1024 * 1024;
    if (total_host_ram >= need_ram) {
      promote_ple_l2 = true;
    }
  }

  std::unordered_map<uint32_t, pal::FileHandle> direct_fd_by_shard_id;
  std::unordered_map<uint32_t, const uint8_t*> mmap_base_by_shard_id;
  if (promote_ple_l2) {
    bool all_ok = true;
    for (uint32_t s = 0; s < cfg_.split_ngram_parts; ++s) {
      const std::string sname = pe + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
      const auto* m = loader_.find_tensor(sname);
      if (mmap_base_by_shard_id.find(m->shard_id) != mmap_base_by_shard_id.end()) continue;
      const std::string& spath = loader_.shard_path(m->shard_id);
      pal::MmapRegion reg{};
      if (spath.empty() || !pal::mmap_readonly(spath, /*random_access=*/false, reg) || !reg.ptr) {
        all_ok = false;
        break;
      }
      mmap_base_by_shard_id[m->shard_id] = static_cast<const uint8_t*>(reg.ptr);
      ple->owned_l2_mmaps.push_back(reg);
    }
    if (!all_ok) {
      for (auto& reg : ple->owned_l2_mmaps) pal::munmap_readonly(reg);
      ple->owned_l2_mmaps.clear();
      mmap_base_by_shard_id.clear();
      promote_ple_l2 = false;
    }
  }

  /* On macOS UMA, buffered pread with F_RDAHEAD=0 avoids APFS F_NOCACHE flash stalls (2-5ms -> <0.5ms cold,
   * ~30us warm) while letting macOS automatically reclaim buffer-cache pages under memory pressure (0 wired RAM). */
  const bool default_direct_ple_io = !promote_ple_l2 && !unified_memory_;
  const bool use_direct_ple_io =
      !promote_ple_l2 && tc.ple_direct_io.value_or(default_direct_ple_io);
  int64_t running_row = 0;
  ple->shards.reserve(cfg_.split_ngram_parts);
  for (uint32_t s = 0; s < cfg_.split_ngram_parts; ++s) {
    const std::string sname = pe + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
    const auto* m = loader_.find_tensor(sname);
    pal::FileHandle dfd = pal::kInvalidFileHandle;
    pal::FileHandle bfd = loader_.shard_fd(m->shard_id);
    if (!promote_ple_l2) {
      auto it = direct_fd_by_shard_id.find(m->shard_id);
      pal::FileHandle owned = pal::kInvalidFileHandle;
      if (it != direct_fd_by_shard_id.end()) {
        owned = it->second;
      } else {
        const std::string& spath = loader_.shard_path(m->shard_id);
        if (!spath.empty()) {
          owned = use_direct_ple_io ? pal::open_readonly_direct(spath) : pal::open_readonly_random(spath);
          if (pal::is_valid_file(owned)) {
            ple->owned_direct_fds.push_back(owned);
          }
        }
        direct_fd_by_shard_id[m->shard_id] = owned;
      }
      if (use_direct_ple_io) dfd = owned;
      else if (pal::is_valid_file(owned)) bfd = owned;
    }
    Qwen4PleShardSlice sl{};
    sl.direct_fd = dfd;
    sl.fallback_fd = bfd;
    if (promote_ple_l2) {
      sl.ram_ptr = mmap_base_by_shard_id[m->shard_id] + m->file_offset;
    }
    sl.file_offset = m->file_offset;
    sl.start_row = running_row;
    sl.num_rows = m->shape[0];
    sl.embed_dim = m->shape[1];
    running_row += sl.num_rows;
    ple->shards.push_back(sl);
  }
  ple->total_rows = running_row;
  ple->l2_ram_resident = promote_ple_l2;

  if (promote_ple_l2) {
    const uint64_t tw0 = pal::monotonic_ns();
    /* Pre-fault all L2-RAM PLE shards in parallel (sequential NVMe sweep -> ~2s, 0 page faults at runtime!). */
    const bool prefault = tc.qwen4_ple_prefault;
    if (prefault && !ple->owned_l2_mmaps.empty()) {
      std::vector<std::thread> ths;
      ths.reserve(ple->owned_l2_mmaps.size());
      for (const auto& reg : ple->owned_l2_mmaps) {
        ths.emplace_back([reg]() {
          pal::advise_willneed(reg.ptr, reg.size);
        });
      }
      for (auto& th : ths) th.join();
    }
    const double warm_ms = static_cast<double>(pal::monotonic_ns() - tw0) * 1e-6;
    std::fprintf(stderr,
                 "[Loom][Qwen4][PLE] Layer %u: %zu FP8 shards (%lld rows x %lldB = %.2f GiB promoted to Shuttle L2-RAM, "
                 "warmed in %.0f ms, scale=%.6g)\n",
                 layer_idx, ple->shards.size(), static_cast<long long>(ple->total_rows),
                 static_cast<long long>(ple->shards.empty() ? 0 : ple->shards[0].embed_dim),
                 static_cast<double>(ple->total_rows) * static_cast<double>(ple_dim_est) / (1024.0 * 1024.0 * 1024.0),
                 warm_ms, ple->weight_scale);
  } else {
    ple->bounce_bufs.reserve(Qwen4PleWeights::kNumBounceSlots);
    for (uint32_t i = 0; i < Qwen4PleWeights::kNumBounceSlots; ++i) {
      auto* b = static_cast<uint8_t*>(pal::alloc_aligned_4k(Qwen4PleWeights::kBounceBytes));
      if (!b) return LOOM_ERR_OOM_HOST;
      ple->bounce_bufs.push_back(b);
    }
    ple->start_io_pool();
    const int base_ple_mb = std::max(1, 128 / static_cast<int>(std::max<size_t>(1u, cfg_.ple_layer_ids.size())));
    const int default_ple_cache_mb =
        unified_memory_ ? blocks::EngramRowCache::recommended_default_mb(shuttle_.hw().l2_total_bytes, base_ple_mb) : 0;
    const size_t ple_cache_mb = static_cast<size_t>(
        std::max<int>(0, tc.ple_cache_mb.value_or(default_ple_cache_mb)));
    ple->init_row_cache(ple_cache_mb, static_cast<size_t>(cfg_.ple_head_dim()));
    std::fprintf(stderr,
                 "[Loom][Qwen4][PLE] Layer %u: %zu FP8 shards (%lld rows x %lldB = %.2f GiB on NVMe, "
                 "%.1f MiB 4-way LRU row cache/%zu entries, scale=%.6g, direct_fds=%zu)\n",
                 layer_idx, ple->shards.size(), static_cast<long long>(ple->total_rows),
                 static_cast<long long>(ple->shards.empty() ? 0 : ple->shards[0].embed_dim),
                 static_cast<double>(ple->total_rows) * static_cast<double>(ple_dim_est) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(ple->row_cache.memory_bytes()) / (1024.0 * 1024.0),
                 ple->row_cache.capacity_entries(),
                 ple->weight_scale, ple->owned_direct_fds.size());
  }
  out_ple = std::move(ple);
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::bind_nvfp4_experts() {
  const uint64_t total_experts = static_cast<uint64_t>(active_num_layers_) * cfg_.num_experts;
  const auto qfmt = loader_.stats().expert_quant_format;
  moe_is_fp8_ = (qfmt == blocks::ExpertQuantFormat::kFp8Block || qfmt == blocks::ExpertQuantFormat::kFp8G32);
  moe_fp8_scale_f16_x256_ = (qfmt == blocks::ExpertQuantFormat::kFp8G32);
  if (moe_is_fp8_) {
    if (!loader_.expert_l3_sources().empty() && loader_.expert_l3_sources()[0].gate_proj.present) {
      moe_fp8_block_m_ = loader_.expert_l3_sources()[0].gate_proj.scale_block_m;
      moe_fp8_block_k_ = loader_.expert_l3_sources()[0].gate_proj.scale_block_k;
    } else if (!loader_.packed_experts().empty() && loader_.packed_experts()[0].gate_proj.present) {
      moe_fp8_block_m_ = loader_.packed_experts()[0].gate_proj.scale_block_m;
      moe_fp8_block_k_ = loader_.packed_experts()[0].gate_proj.scale_block_k;
    }
  }
  const std::string moe_tag = moe_is_fp8_
                                  ? ("FP8-B" + std::to_string(moe_fp8_block_m_) + "x" +
                                     std::to_string(moe_fp8_block_k_))
                                  : std::string("NVFP4");

  if (loader_.is_experts_l3_tiered()) {
    if (!shuttle_.init_expert_pager(loader_, active_num_layers_, cfg_.num_experts, shuttle_expert_budget_bytes_)) {
      std::fprintf(stderr, "[Loom][Qwen4] ERROR: Failed to initialize ShuttlePaging L3 expert pager\n");
      return LOOM_ERR_OOM_HOST;
    }
    const auto& st = shuttle_.stats();
    if (unified_memory_ && st.experts_l2_pinned_bytes != st.experts_l2_bytes) {
      std::fprintf(stderr, "[Loom][Qwen4] ERROR: UMA L3 expert pool registration incomplete\n");
      return LOOM_ERR_OOM_VRAM;
    }
    experts_l3_tiered_ = true;
    /* Auto-calibrated 1-layer-ahead zero-sync L3->L2 NVMe prefetch depth (overridable via LOOM_QWEN4_L3_LOOKAHEAD):
     *   - BF16 dense (~0.65 ms/layer GPU window): K=3 experts (~52% precision, 100% hidden behind GDN/QSA!)
     *   - FP8  dense (~0.45 ms/layer GPU window): K=2 experts (~40% precision, +5..15% on 16GB k0/MTP5/DFlash2!) */
    const auto tc_l3 = runtime::current_tuning_config();
    l3_lookahead_k_ = (dense_quant_ == Qwen4DenseQuant::kBF16) ? 3u : 2u;
    if (tc_l3.qwen4_l3_lookahead.has_value()) {
      l3_lookahead_k_ = static_cast<uint32_t>(*tc_l3.qwen4_l3_lookahead);
    }
    if (tc_l3.qwen4_l3_lookahead_minw.has_value()) {
      l3_lookahead_min_w_ = *tc_l3.qwen4_l3_lookahead_minw;
    }
    host_pinned_bytes_ = st.experts_l2_pinned_bytes;
    if (unified_memory_) {
      vram_used_bytes_ += st.experts_l2_bytes;
      std::fprintf(stderr,
                   "[Loom][Qwen4] ShuttlePaging 2-Tier UMA+NVMe %s Expert Cache: %.2f GiB "
                   "(%u / %llu experts resident = %.1f%%, slot=%.2f MiB, NVMe=%.2f GB/s)\n",
                   moe_tag.c_str(),
                   static_cast<double>(st.experts_l2_bytes) / (1024.0 * 1024.0 * 1024.0),
                   st.experts_l2_capacity,
                   static_cast<unsigned long long>(total_experts),
                   total_experts > 0 ? (100.0 * static_cast<double>(st.experts_l2_capacity) / total_experts) : 0.0,
                   static_cast<double>(loader_.l3_expert_slot_bytes()) / (1024.0 * 1024.0),
                   shuttle_.hw().bw_l3_nvme_gbps);
      return LOOM_OK;
    }
    /* Discrete GPU with L3-tiered host L2 RAM: fall through to allocate L1 VRAM hot cache! */
  }

  const uint8_t* slab_base = nullptr;
  const uint64_t slab_bytes = loader_.expert_slab_bytes();
  if (!experts_l3_tiered_ && slab_bytes == 0) {
    std::fprintf(stderr, "[Loom][Qwen4] ERROR: No packed %s experts found in checkpoint\n", moe_tag.c_str());
    return LOOM_ERR_IO;
  }

  if (unified_memory_) {
    /* Apple Silicon UMA: ZERO-COPY! Experts live directly in the single MTLBuffer-registered slab. */
    if (!loader_.is_expert_slab_pinned()) {
      std::fprintf(stderr, "[Loom][Qwen4] ERROR: UMA expert slab registration failed\n");
      return LOOM_ERR_OOM_VRAM;
    }
    slab_base = loader_.expert_slab_base();
    vram_used_bytes_ += loader_.expert_slab_pinned_bytes();
    host_pinned_bytes_ = loader_.expert_slab_pinned_bytes();
    std::fprintf(stderr, "[Loom][Qwen4] UMA Zero-Copy %s expert slab: %.2f GiB (0 extra copy)\n",
                 moe_tag.c_str(),
                 static_cast<double>(slab_bytes) / (1024.0 * 1024.0 * 1024.0));
  } else {
    const auto tc_bind = runtime::current_tuning_config();
    const uint64_t l1_budget = shuttle_.hw().l1_budget_bytes;
    const uint64_t scratch_wddm_reserve = std::clamp<uint64_t>(
        l1_budget / 10ULL, 512ULL * 1024 * 1024, 1536ULL * 1024 * 1024);
    const uint64_t post_reserve = est_post_expert_vram_bytes_ + scratch_wddm_reserve;
    const bool force_l1_cache = tc_bind.qwen4_force_l1_cache;
    const bool fits_full_vram = !experts_l3_tiered_ && !force_l1_cache &&
                                (vram_used_bytes_ + slab_bytes + post_reserve <= l1_budget);

    if (fits_full_vram) {
      /* Discrete high-VRAM CUDA GPU: upload full expert slab contiguously to VRAM. */
      if (!d_expert_slab_.alloc(static_cast<size_t>(slab_bytes), &vram_used_bytes_)) {
        std::fprintf(stderr, "[Loom][Qwen4] ERROR: Failed to allocate %.2f GiB GPU VRAM for %s experts\n",
                     static_cast<double>(slab_bytes) / (1024.0 * 1024.0 * 1024.0), moe_tag.c_str());
        return LOOM_ERR_OOM_VRAM;
      }
      const size_t kChunk = 256ULL * 1024 * 1024;
      for (uint64_t off = 0; off < slab_bytes; off += kChunk) {
        const size_t len = static_cast<size_t>(std::min<uint64_t>(kChunk, slab_bytes - off));
        if (loom_cuda_memcpy_h2d(stream_, static_cast<uint8_t*>(d_expert_slab_.ptr) + off,
                                 loader_.expert_slab_base() + off, len) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
      slab_base = static_cast<const uint8_t*>(d_expert_slab_.ptr);
      host_pinned_bytes_ = loader_.expert_slab_pinned_bytes();
      std::fprintf(stderr, "[Loom][Qwen4] Discrete GPU Full-VRAM %s expert slab uploaded: %.2f GiB VRAM\n",
                   moe_tag.c_str(), static_cast<double>(slab_bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
      /* Discrete GPU where expert slab exceeds VRAM: use ShuttlePaging L1 VRAM hot pool. */
      size_t max_slot = 0;
      if (experts_l3_tiered_) {
        max_slot = static_cast<size_t>(loader_.l3_expert_slot_bytes());
      } else {
        for (uint32_t l = 0; l < active_num_layers_; ++l) {
          for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
            const auto* slot = loader_.find_packed_expert(l, e);
            if (!slot || !slot->gate_proj.present || !slot->up_proj.present || !slot->down_proj.present) {
              std::fprintf(stderr, "[Loom][Qwen4] Missing packed %s expert L%u E%u\n", moe_tag.c_str(), l, e);
              return LOOM_ERR_IO;
            }
            max_slot = std::max<size_t>(max_slot, static_cast<size_t>(slot->total_bytes));
          }
        }
        host_pinned_bytes_ = loader_.expert_slab_pinned_bytes();
      }
      l1_slot_stride_ = (max_slot + 255u) & ~size_t(255u);
      if (l1_slot_stride_ == 0) return LOOM_ERR_IO;

      const bool want_indirect =
          !experts_l3_tiered_ && loader_.is_expert_slab_pinned() &&
          tc_bind.qwen4_l1_indirect;
      void* l2_dev_slab = nullptr;
      const bool indirect_ok =
          want_indirect &&
          (loom_cuda_host_get_device_ptr(loader_.expert_slab_base(), &l2_dev_slab) == 0) &&
          (l2_dev_slab != nullptr);

      /* Reserve extra +768 MiB KV headroom in L1-cached mode AND clamp against real driver free_vram
       * so WSL2/WDDM never demotes d_expert_slab_ into Shared System Memory over PCIe! */
      const uint64_t kv_headroom_reserve = 768ULL * 1024 * 1024;
      const uint64_t eff_post_reserve = post_reserve + kv_headroom_reserve;
      const uint64_t min_l1_bytes = static_cast<uint64_t>(cfg_.num_experts) * l1_slot_stride_;
      uint64_t avail_l1_bytes =
          (l1_budget > vram_used_bytes_ + eff_post_reserve + min_l1_bytes)
              ? (l1_budget - vram_used_bytes_ - eff_post_reserve)
              : min_l1_bytes;
      uint64_t real_free_vram = 0, real_total_vram = 0;
      if (loom_cuda_mem_get_info(&real_free_vram, &real_total_vram) == 0 && real_free_vram > 0) {
        /* Reserve +1024 MiB when V2Pools are enabled so ShuttleGPU-LRU FP8 ALSO activates fixed V2Pools
         * (Ping-Pong O(1) commit + zero per-seq VRAM growth + B=4/8 parallel batched decode, 0 WDDM spill!). */
        const uint64_t v2_extra =
            (indirect_ok && tc_bind.qwen4_v2_pools) ? (1024ULL * 1024 * 1024) : 0ULL;
        const uint64_t wddm_safe_reserve = est_post_expert_vram_bytes_ + 2560ULL * 1024 * 1024 + v2_extra;
        const uint64_t real_avail =
            (real_free_vram > wddm_safe_reserve + min_l1_bytes)
                ? (real_free_vram - wddm_safe_reserve)
                : min_l1_bytes;
        avail_l1_bytes = std::min<uint64_t>(avail_l1_bytes, real_avail);
      }
      l1_capacity_ = static_cast<uint32_t>(std::min<uint64_t>(
          total_experts, std::max<uint64_t>(cfg_.num_experts, avail_l1_bytes / l1_slot_stride_)));
      const size_t l1_pool_bytes = static_cast<size_t>(l1_capacity_) * l1_slot_stride_;
      if (!d_expert_slab_.alloc(l1_pool_bytes, &vram_used_bytes_)) {
        std::fprintf(stderr, "[Loom][Qwen4] ERROR: Failed to allocate %.2f GiB L1 VRAM expert cache\n",
                     static_cast<double>(l1_pool_bytes) / (1024.0 * 1024.0 * 1024.0));
        return LOOM_ERR_OOM_VRAM;
      }
      if (loom_cuda_stream_create(&h2d_stream_) != 0 || !h2d_stream_ ||
          loom_cuda_event_create(&h2d_done_ev_) != 0 || !h2d_done_ev_ ||
          loom_cuda_event_create(&l1_moe_done_ev_) != 0 || !l1_moe_done_ev_) {
        return LOOM_ERR_CUDA;
      }
      l1_key_to_slot_.assign(static_cast<size_t>(total_experts), -1);
      l1_slot_key_.assign(l1_capacity_, -1);
      l1_slot_score_.assign(l1_capacity_, 0.0f);
      l1_slot_pin_gen_.assign(l1_capacity_, 0u);
      if (moe_is_fp8_) l1_slot_fp8_ptrs_.assign(l1_capacity_, LoomFp8ExpertPtrs{});
      else l1_slot_ptrs_.assign(l1_capacity_, LoomNvfp4ExpertPtrs{});
      l1_used_ = 0;
      l1_clock_hand_ = 0;
      l1_pin_gen_ = 0;
      experts_l1_cached_ = true;

      if (indirect_ok) {
        const size_t hits_bytes = static_cast<size_t>(total_experts) * sizeof(uint32_t);
        if (!d_expert_hits_.alloc(hits_bytes, &vram_used_bytes_) ||
            loom_cuda_memset(stream_, d_expert_hits_.ptr, 0, hits_bytes) != 0) {
          return LOOM_ERR_OOM_VRAM;
        }
        h_expert_hits_.assign(static_cast<size_t>(total_experts), 0u);
        l1_all_scores_.assign(static_cast<size_t>(total_experts), 0.0f);

        const uint32_t base_per_layer =
            std::min<uint32_t>(cfg_.num_experts, l1_capacity_ / active_num_layers_);
        const uint32_t rem_slots =
            (l1_capacity_ > base_per_layer * active_num_layers_)
                ? (l1_capacity_ - base_per_layer * active_num_layers_)
                : 0u;
        const uint8_t* h_slab = loader_.expert_slab_base();
        const auto* l2_dev = static_cast<const uint8_t*>(l2_dev_slab);
        auto* l1_dev = static_cast<uint8_t*>(d_expert_slab_.ptr);

        auto seed_l1_slot = [&](uint32_t l, uint32_t e, const blocks::PackedExpertSlot& desc,
                                uint8_t** out_dst) -> int32_t {
          const uint32_t slot = l1_used_++;
          const int32_t gkey = static_cast<int32_t>(l * cfg_.num_experts + e);
          uint8_t* dst = l1_dev + static_cast<size_t>(slot) * l1_slot_stride_;
          if (loom_cuda_memcpy_h2d(h2d_stream_, dst, h_slab + desc.slab_offset,
                                   static_cast<size_t>(desc.total_bytes)) != 0) {
            return -1;
          }
          l1_slot_key_[slot] = gkey;
          l1_slot_score_[slot] = 0.01f;
          l1_key_to_slot_[static_cast<size_t>(gkey)] = static_cast<int32_t>(slot);
          l1_all_scores_[static_cast<size_t>(gkey)] = 0.01f;
          *out_dst = dst;
          return static_cast<int32_t>(slot);
        };

        for (uint32_t l = 0; l < active_num_layers_; ++l) {
          auto& lg = layers_[l];
          const uint32_t fill_n = std::min<uint32_t>(
              cfg_.num_experts, base_per_layer + (l < rem_slots ? 1u : 0u));
          if (moe_is_fp8_) {
            lg.fp8_experts.resize(cfg_.num_experts);
            std::vector<LoomFp8ExpertPtrs> init_tab(cfg_.num_experts);
            for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
              const auto* desc = loader_.find_packed_expert(l, e);
              if (!desc) return LOOM_ERR_IO;
              const LoomFp8ExpertPtrs l2_ep = pack_fp8_ep(l2_dev, 0, *desc);
              lg.fp8_experts[e] = l2_ep;
              if (e < fill_n && l1_used_ < l1_capacity_) {
                uint8_t* dst = nullptr;
                const int32_t slot = seed_l1_slot(l, e, *desc, &dst);
                if (slot < 0) return LOOM_ERR_CUDA;
                init_tab[e] = l1_slot_fp8_ptrs_[static_cast<size_t>(slot)] = pack_fp8_ep(dst, desc->slab_offset, *desc);
              } else {
                init_tab[e] = l2_ep;
              }
            }
            if (!lg.d_fp8_experts.upload(init_tab.data(), init_tab.size() * sizeof(LoomFp8ExpertPtrs), &vram_used_bytes_)) {
              return LOOM_ERR_OOM_VRAM;
            }
          } else {
            lg.experts.resize(cfg_.num_experts);
            std::vector<LoomNvfp4ExpertPtrs> init_tab(cfg_.num_experts);
            bool all_w4a4 = true;
            float ref_gate_in_sc = -1.0f;
            for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
              const auto* desc = loader_.find_packed_expert(l, e);
              if (!desc) return LOOM_ERR_IO;
              const LoomNvfp4ExpertPtrs l2_ep = pack_nvfp4_ep(l2_dev, 0, *desc);
              lg.experts[e] = l2_ep;
              if (l2_ep.gate_input_scale <= 0.0f || l2_ep.up_input_scale <= 0.0f ||
                  l2_ep.down_input_scale <= 0.0f || l2_ep.gate_input_scale != l2_ep.up_input_scale ||
                  (ref_gate_in_sc >= 0.0f && l2_ep.gate_input_scale != ref_gate_in_sc)) {
                all_w4a4 = false;
              } else if (ref_gate_in_sc < 0.0f) {
                ref_gate_in_sc = l2_ep.gate_input_scale;
              }
              if (e < fill_n && l1_used_ < l1_capacity_) {
                uint8_t* dst = nullptr;
                const int32_t slot = seed_l1_slot(l, e, *desc, &dst);
                if (slot < 0) return LOOM_ERR_CUDA;
                init_tab[e] = l1_slot_ptrs_[static_cast<size_t>(slot)] = pack_nvfp4_ep(dst, desc->slab_offset, *desc);
              } else {
                init_tab[e] = l2_ep;
              }
            }
            lg.nvfp4_w4a4_uniform = (all_w4a4 && ref_gate_in_sc > 0.0f) ? 1 : 0;
            lg.nvfp4_uniform_gate_in_scale = (lg.nvfp4_w4a4_uniform != 0) ? ref_gate_in_sc : 0.0f;
            if (!lg.d_nvfp4_experts.upload(init_tab.data(), init_tab.size() * sizeof(LoomNvfp4ExpertPtrs), &vram_used_bytes_)) {
              return LOOM_ERR_OOM_VRAM;
            }
          }
        }
        if (loom_cuda_stream_sync(h2d_stream_) != 0 || loom_cuda_stream_sync(stream_) != 0) {
          return LOOM_ERR_CUDA;
        }
        experts_l1_indirect_ = true;
        std::fprintf(stderr,
                     "[Loom][Qwen4] ShuttleGPU-LRU Indirect Fixed-Address %s Expert Table: %.2f GiB L1 "
                     "(%u / %llu experts = %.1f%%) + Zero-Copy L2 Mapped RAM -> Full CUDA Graph ENABLED!\n",
                     moe_tag.c_str(),
                     static_cast<double>(l1_pool_bytes) / (1024.0 * 1024.0 * 1024.0),
                     l1_used_, static_cast<unsigned long long>(total_experts),
                     total_experts > 0 ? (100.0 * static_cast<double>(l1_used_) / total_experts) : 0.0);
        return LOOM_OK;
      }

      std::fprintf(stderr,
                   "[Loom][Qwen4] ShuttlePaging 3-Tier Discrete L1 VRAM %s Expert Pool: %.2f GiB "
                   "(%u / %llu experts = %.1f%%, slot=%.2f MiB, backing=%s, PCIe=%.1f GB/s)\n",
                   moe_tag.c_str(),
                   static_cast<double>(l1_pool_bytes) / (1024.0 * 1024.0 * 1024.0),
                   l1_capacity_, static_cast<unsigned long long>(total_experts),
                   total_experts > 0 ? (100.0 * static_cast<double>(l1_capacity_) / total_experts) : 0.0,
                   static_cast<double>(l1_slot_stride_) / (1024.0 * 1024.0),
                   experts_l3_tiered_ ? "L2-RAM+L3-NVMe" : "Full-L2-Pinned-RAM",
                   shuttle_.hw().bw_l2_pcie_gbps);
      return LOOM_OK;
    }
  }

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    auto& lg = layers_[l];
    if (moe_is_fp8_) lg.fp8_experts.resize(cfg_.num_experts);
    else lg.experts.resize(cfg_.num_experts);
    for (uint32_t e = 0; e < cfg_.num_experts; ++e) {
      const auto* slot = loader_.find_packed_expert(l, e);
      if (!slot || !slot->gate_proj.present || !slot->up_proj.present || !slot->down_proj.present) {
        std::fprintf(stderr, "[Loom][Qwen4] Missing packed %s expert L%u E%u\n", moe_tag.c_str(), l, e);
        return LOOM_ERR_IO;
      }
      if (moe_is_fp8_) lg.fp8_experts[e] = pack_fp8_ep(slab_base, 0, *slot);
      else lg.experts[e] = pack_nvfp4_ep(slab_base, 0, *slot);
    }
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_scratch(int32_t T) {
  if (T <= scratch_.max_tokens) return LOOM_OK;
  /* Audit Round 14: drain all active streams & invalidate captured CUDA graphs BEFORE freeing/reallocating
   * scratch_ buffers (prevents ABA pointer-reuse graph UAF and async rollback/DFlash stream UAF!). */
  if (scratch_.max_tokens > 0) {
    if (stream_) (void)loom_cuda_stream_sync(stream_);
    if (rollback_stream_) (void)loom_cuda_stream_sync(rollback_stream_);
    if (aux_stream_) (void)loom_cuda_stream_sync(aux_stream_);
    rollback_inflight_ = false;
    dflash2_commit_inflight_ = false;
    graph_runner_.clear_graphs();
    rb_graph_runner_.clear_graphs();
    for (auto& kv : seqs_) {
      if (kv.second) {
        kv.second->destroy_backbone_graphs();
      }
    }
    for (auto& rseq : recycled_seqs_) {
      if (rseq) rseq->destroy_backbone_graphs();
    }
  }
  const int32_t cap = std::max(T, std::max(16, scratch_.max_tokens * 2));
  const size_t c = static_cast<size_t>(cap);
  const size_t D = cfg_.hidden_size;
  const size_t HCD = cfg_.hc_hidden_size();
  const size_t HC = cfg_.hc_count;
  const size_t HCLR = cfg_.hc_lowrank;
  const size_t CD = cfg_.linear_conv_dim();
  const size_t VD = cfg_.linear_val_dim();
  const size_t Hv = cfg_.linear_num_value_heads;
  const size_t Q_DIM = cfg_.num_attention_heads * cfg_.head_dim;
  const size_t KV_DIM = cfg_.num_key_value_heads * cfg_.head_dim;
  const size_t IDX_Q = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
  const size_t IDX_K = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
  const size_t IDX_QK = IDX_Q + IDX_K;
  const size_t TOPK_W = cfg_.indexer_budget + cfg_.indexer_compress_ratio - 1u;
  const size_t E = cfg_.num_experts;
  const size_t K = cfg_.num_experts_per_tok;
  const size_t IS = cfg_.shared_expert_intermediate_size;
  const size_t PLE_D = cfg_.ple_embed_dim;

  auto ok = [&](DevBuf& b, size_t bytes) -> bool {
    return b.alloc(bytes, &vram_used_bytes_);
  };

  const size_t FUSED_ATTN = std::max(CD + VD + 2 * Hv, Q_DIM * 2 + 2 * KV_DIM + IDX_QK);

  if (!ok(scratch_.token_ids, c * sizeof(int32_t)) ||
      !ok(scratch_.positions, c * sizeof(int32_t)) ||
      !ok(scratch_.h, c * HCD * 2) ||
      !ok(scratch_.h_norm, c * HCD * 2) ||
      !ok(scratch_.hc_down_inj, c * (HCLR + HC) * 2) ||
      !ok(scratch_.hc_down, c * HCLR * 2) ||
      !ok(scratch_.hc_up, c * HCD * 2) ||
      !ok(scratch_.hc_inj, c * HC * 2) ||
      !ok(scratch_.sub_in, c * D * 2) ||
      !ok(scratch_.sub_out, c * D * 2) ||
      !ok(scratch_.fused_proj, c * FUSED_ATTN * 2) ||
      !ok(scratch_.qkv, c * std::max(CD, Q_DIM * 2) * 2) ||
      !ok(scratch_.qkv_conv, c * CD * 2) ||
      !ok(scratch_.z_or_gate, c * std::max(VD, Q_DIM) * 2) ||
      !ok(scratch_.gdn_a, c * Hv * 2) ||
      !ok(scratch_.gdn_b, c * Hv * 2) ||
      !ok(scratch_.attn_q, c * Q_DIM * 2) ||
      !ok(scratch_.attn_k, c * KV_DIM * 2) ||
      !ok(scratch_.attn_v, c * KV_DIM * 2) ||
      !ok(scratch_.attn_out, c * std::max(VD, Q_DIM) * 2) ||
      !ok(scratch_.idx_qk, c * IDX_QK * 2) ||
      !ok(scratch_.idx_q, c * IDX_Q * 2) ||
      !ok(scratch_.idx_k, c * IDX_K * 2) ||
      !ok(scratch_.idx_topk, c * TOPK_W * sizeof(int32_t)) ||
      !ok(scratch_.router_logits, c * E * sizeof(float)) ||
      !ok(scratch_.topk_ids, c * K * sizeof(int32_t)) ||
      !ok(scratch_.topk_ids_remapped, c * K * sizeof(int32_t)) ||
      !ok(scratch_.topk_ids_miss, c * K * sizeof(int32_t)) ||
      !ok(scratch_.topk_weights, c * K * sizeof(float)) ||
      !ok(scratch_.lookahead_topk_ids, c * K * sizeof(int32_t)) ||
      !ok(scratch_.lookahead_topk_wts, c * K * sizeof(float)) ||
      !ok(scratch_.shared_gu_s_out, c * (2 * IS + 1) * 2) ||
      !ok(scratch_.shared_gate, c * IS * 2) ||
      !ok(scratch_.shared_up, c * IS * 2) ||
      !ok(scratch_.shared_out, c * D * 2) ||
      !ok(scratch_.shared_scalar, c * 2) ||
      !ok(scratch_.embed_tmp, c * D * 2) ||
      !ok(scratch_.ple_fp8, c * PLE_D) ||
      !ok(scratch_.ple_emb, c * PLE_D * 2) ||
      !ok(scratch_.ple_k, c * HCD * 2) ||
      !ok(scratch_.ple_k_norm, c * HCD * 2) ||
      !ok(scratch_.ple_q_norm, c * HCD * 2) ||
      !ok(scratch_.ple_v, c * D * 2) ||
      !ok(scratch_.ple_gv, c * HCD * 2) ||
      !ok(scratch_.ple_gv_norm, c * HCD * 2) ||
      !ok(scratch_.ple_conv_out, c * HCD * 2)) {
    return LOOM_ERR_OOM_VRAM;
  }

  const size_t max_verify = std::max<size_t>(static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u), 32u);
  if (!ok(scratch_.final_h, max_verify * D * 2) ||
      !ok(scratch_.logits_f32, max_verify * cfg_.vocab_size * sizeof(float)) ||
      !ok(scratch_.argmax_id, max_verify * sizeof(int32_t)) ||
      !ok(scratch_.argmax_prob, max_verify * sizeof(float)) ||
      !ok(scratch_.sample_topk_ids, max_verify * 64ULL * sizeof(int32_t)) ||
      !ok(scratch_.sample_topk_vals, max_verify * 64ULL * sizeof(float)) ||
      !ok(scratch_.v2_slot_mapping, c * sizeof(int32_t)) ||
      !ok(scratch_.v2_tok_to_seq, c * sizeof(int32_t)) ||
      !ok(scratch_.v2_req_slots, sizeof(int32_t)) ||
      !ok(scratch_.shifted_rope_pos, c * sizeof(int32_t)) ||
      !ok(scratch_.spec_pipe_state, sizeof(LoomSpecPipeState)) ||
      loom_cuda_memset(stream_, scratch_.v2_tok_to_seq.ptr, 0, c * sizeof(int32_t)) != 0) {
    return LOOM_ERR_OOM_VRAM;
  }

  if (mtp_.enabled) {
    const size_t z_bytes = c * HC * 2;
    if (!ok(scratch_.mtp_emb_tmp, c * D * 2) ||
        !ok(scratch_.mtp_emb_proj, c * D * 2) ||
        !ok(scratch_.mtp_h_norm, c * HCD * 2) ||
        !ok(scratch_.mtp_h_in, c * HCD * 2) ||
        !ok(scratch_.mtp_zero_inj, z_bytes) ||
        !ok(scratch_.mtp_step_h, HCD * 2) ||
        !h_mtp_draft_pin_.ensure(64) ||
        loom_cuda_memset(stream_, scratch_.mtp_zero_inj.ptr, 0, z_bytes) != 0 ||
        loom_cuda_stream_sync(stream_) != 0) {
      return LOOM_ERR_OOM_VRAM;
    }
  }

  if (dflash2_.enabled) {
    const size_t B = static_cast<size_t>(dflash2_.block_size);
    const size_t n_aux = dflash2_.target_layer_ids.size();
    const size_t Q_DF = static_cast<size_t>(dflash2_.num_attention_heads) * dflash2_.head_dim;
    const size_t KV_DF = static_cast<size_t>(dflash2_.num_key_value_heads) * dflash2_.head_dim;
    const size_t I_DF = static_cast<size_t>(dflash2_.intermediate_size);
    const size_t CONV_N = static_cast<size_t>(2 * dflash2_.conv_taps * (D / dflash2_.conv_group_size));
    const size_t RANK = static_cast<size_t>(dflash2_.selector_rank);
    const size_t PROPS = static_cast<size_t>(dflash2_.num_proposals);
    const size_t TOPK = static_cast<size_t>(dflash2_.selector_top_k);
    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t ids_b = align64(PROPS * TOPK * sizeof(int32_t));
    const size_t vals_b = align64(PROPS * TOPK * sizeof(float));
    const size_t proj_b = align64(PROPS * RANK * 2);
    scratch_.dflash2_sel_vals_off = ids_b;
    scratch_.dflash2_sel_proj_off = ids_b + vals_b;
    scratch_.dflash2_sel_pkt_bytes = ids_b + vals_b + proj_b;
    if (!ok(scratch_.dflash2_aux_h, c * n_aux * D * 2) ||
        (dflash2_.needs_final_layer_aux && !ok(scratch_.dflash2_final_h_all, c * D * 2)) ||
        !ok(scratch_.dflash2_ctx, c * D * 2) ||
        !ok(scratch_.dflash2_ctx_kv, c * 2 * KV_DF * 2) ||
        !ok(scratch_.dflash2_h, B * D * 2) ||
        !ok(scratch_.dflash2_norm, B * D * 2) ||
        !ok(scratch_.dflash2_qkv, B * (Q_DF + 2 * KV_DF) * 2) ||
        !ok(scratch_.dflash2_conv_delta, B * CONV_N * 2) ||
        !ok(scratch_.dflash2_conv_in, B * D * 2) ||
        !ok(scratch_.dflash2_mlp_gu, B * 2 * I_DF * 2) ||
        !ok(scratch_.dflash2_mlp_gate, B * I_DF * 2) ||
        !ok(scratch_.dflash2_mlp_up, B * I_DF * 2) ||
        !ok(scratch_.dflash2_draft_h, B * D * 2) ||
        !ok(scratch_.dflash2_sel_pkt, scratch_.dflash2_sel_pkt_bytes) ||
        !h_dflash2_sel_pin_.ensure(scratch_.dflash2_sel_pkt_bytes) ||
        !h_aux_pos_pin_.ensure(8ULL * 32ULL) ||
        !ok(scratch_.dflash2_commit_pos, B * sizeof(int32_t)) ||
        !ok(scratch_.dflash2_commit_k, B * KV_DF * 2)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (!h_main_io_pin_.ensure(8ULL * 1024ULL) || !h_verify_argmax_pin_.ensure(64ULL) ||
      !h_rb_meta_pin_.ensure(8ULL * 16ULL)) {
    return LOOM_ERR_OOM_HOST;
  }
  if (!unified_memory_ && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA && !use_mapped_step_signal_) {
    const size_t mapped_pkt_b =
        (std::max<size_t>(scratch_.dflash2_sel_pkt_bytes, 256u) + 255u) & ~size_t(255u);
    if (d_step_pkt_mapped_.alloc_host_mapped(mapped_pkt_b, nullptr) &&
        d_step_flag_mapped_.alloc_host_mapped(64u, nullptr)) {
      *static_cast<uint32_t*>(d_step_flag_mapped_.host_ptr) = 0u;
      step_signal_seq_ = 0u;
      use_mapped_step_signal_ = true;
    } else {
      d_step_pkt_mapped_.reset();
      d_step_flag_mapped_.reset();
      use_mapped_step_signal_ = false;
    }
  }

  if (!unified_memory_ && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
    if (!ok(scratch_.hc_splitk16_partial, 16ULL * 32ULL * (HCLR + HC) * sizeof(float))) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  const bool need_mxfp8_scratch =
      sm120_mxfp8_active_ || (dflash2_.enabled && dflash2_.dense_quant == Qwen4DenseQuant::kRowFP8);
  if (need_mxfp8_scratch) {
    const size_t df_i = dflash2_.enabled ? static_cast<size_t>(dflash2_.intermediate_size) : 0ULL;
    const size_t max_k = std::max<size_t>({HCD, 5ULL * D, df_i});
    const size_t max_deq_elems = std::max<size_t>(
        {FUSED_ATTN * D, 5ULL * D * D, HCD * (HCLR + HC), std::max(VD, Q_DIM) * D, 2ULL * df_i * D});
    if (!ok(scratch_.mxfp8_act_fp8, 32ULL * max_k) ||
        !ok(scratch_.mxfp8_act_sc, 32ULL * (max_k / 32ULL)) ||
        !ok(scratch_.mxfp8_sh_act_fp8, 32ULL * D) ||
        !ok(scratch_.mxfp8_sh_act_sc, 32ULL * (D / 32ULL)) ||
        !ok(scratch_.dflash2_commit_mxfp8_fp8, 8ULL * max_k) ||
        !ok(scratch_.dflash2_commit_mxfp8_sc, 8ULL * (max_k / 32ULL)) ||
        !ok(scratch_.fp8_dequant_scratch, max_deq_elems * sizeof(uint16_t))) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (mtp_.use_sm120_nvfp4_lm_head) {
    if (!ok(scratch_.nvfp4_lm_act_scratch, 32768ULL)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (!unified_memory_ && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA &&
      cfg_.head_dim == 256u && cfg_.num_attention_heads == cfg_.num_key_value_heads * 8u) {
    /* Fixed Split-K=16 workspace covering T<=16 decode/verify/DFlash2 (16*16*16*258*4B = 4.23 MiB). */
    const size_t split_ws_bytes =
        16ULL * static_cast<size_t>(cfg_.num_attention_heads) * 16ULL * 258ULL * sizeof(float);
    if (!ok(scratch_.attn_split_ws, split_ws_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }

  scratch_.max_tokens = cap;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_vision_mrope_scratch(int32_t num_tokens, int32_t num_groups) {
  if (num_tokens > scratch_.mrope_pos_cap || !scratch_.mrope_positions.ptr) {
    const int32_t ncap = std::max<int32_t>({512, num_tokens, scratch_.max_tokens});
    if (scratch_.mrope_positions.ptr && stream_) {
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
    }
    if (!scratch_.mrope_positions.alloc(static_cast<size_t>(ncap) * 3ULL * sizeof(int32_t), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    scratch_.mrope_pos_cap = ncap;
  }
  if (num_groups > scratch_.idx_grp_mrope_cap || !scratch_.idx_grp_mrope_pos.ptr) {
    const int32_t gcap = std::max<int32_t>(256, num_groups);
    if (scratch_.idx_grp_mrope_pos.ptr && stream_) {
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
    }
    if (!scratch_.idx_grp_mrope_pos.alloc(static_cast<size_t>(gcap) * 3ULL * sizeof(int32_t), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    scratch_.idx_grp_mrope_cap = gcap;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_idx_keys_global(size_t num_u32) {
  if (num_u32 <= scratch_.idx_keys_global_elems && scratch_.idx_keys_global.ptr) return LOOM_OK;
  if (scratch_.idx_keys_global.ptr) {
    if (stream_) (void)loom_cuda_stream_sync(stream_);
    graph_runner_.clear_graphs();
    for (auto& kv : seqs_) {
      if (kv.second) kv.second->destroy_backbone_graphs();
    }
    for (auto& rseq : recycled_seqs_) {
      if (rseq) rseq->destroy_backbone_graphs();
    }
    scratch_.idx_keys_global.reset();
    scratch_.idx_keys_global_elems = 0;
  }
  /* Allocate at least 4M uint32s (16 MiB = covers T=8 at 2M tokens!) so pointer stays stable for CUDA Graphs. */
  const size_t target_elems = std::max<size_t>(num_u32, 4194304ULL);
  if (!scratch_.idx_keys_global.alloc(target_elems * sizeof(uint32_t), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  scratch_.idx_keys_global_elems = target_elems;
  return LOOM_OK;
}

void Qwen4FlashModel::enqueue_async_host_free(std::vector<runtime::DevBuf::DetachedHostBuf>&& batch) {
  if (batch.empty()) return;
  uint64_t batch_bytes = 0;
  for (const auto& b : batch) {
    if (b.host_ptr) batch_bytes += b.bytes;
  }
  if (batch_bytes == 0) return;

  {
    std::lock_guard<std::mutex> lk(host_reaper_mu_);
    if (!host_reaper_thread_.joinable() && !host_reaper_stop_) {
      int32_t dev_id = 0;
      (void)loom_cuda_get_device(&dev_id);
      host_reaper_device_id_ = dev_id;
      host_reaper_thread_ = std::thread([this]() {
        (void)loom_cuda_set_device(host_reaper_device_id_);
        for (;;) {
          std::vector<runtime::DevBuf::DetachedHostBuf> work;
          {
            std::unique_lock<std::mutex> ul(host_reaper_mu_);
            host_reaper_cv_.wait(ul, [this]() { return host_reaper_stop_ || !host_reaper_queue_.empty(); });
            if (host_reaper_queue_.empty() && host_reaper_stop_) break;
            work.swap(host_reaper_queue_);
            host_reaper_busy_ = true;
          }
          for (const auto& item : work) {
            if (item.host_ptr) {
              (void)loom_cuda_host_free(item.host_ptr);
              host_reaper_pending_bytes_.fetch_sub(item.bytes, std::memory_order_relaxed);
            }
          }
          {
            std::lock_guard<std::mutex> dl(host_reaper_mu_);
            host_reaper_busy_ = false;
            if (host_reaper_queue_.empty()) {
              host_reaper_done_cv_.notify_all();
            }
          }
        }
      });
    }
    host_reaper_pending_bytes_.fetch_add(batch_bytes, std::memory_order_relaxed);
    for (const auto& b : batch) {
      if (b.host_ptr) host_reaper_queue_.push_back(b);
    }
  }
  host_reaper_cv_.notify_one();
}

void Qwen4FlashModel::drain_async_host_reaper() {
  std::unique_lock<std::mutex> lk(host_reaper_mu_);
  if (!host_reaper_thread_.joinable()) return;
  host_reaper_done_cv_.wait(lk, [this]() { return host_reaper_queue_.empty() && !host_reaper_busy_; });
}

void Qwen4FlashModel::stop_async_host_reaper() {
  {
    std::lock_guard<std::mutex> lk(host_reaper_mu_);
    host_reaper_stop_ = true;
  }
  host_reaper_cv_.notify_all();
  if (host_reaper_thread_.joinable()) {
    host_reaper_thread_.join();
  }
  std::lock_guard<std::mutex> lk(host_reaper_mu_);
  for (const auto& item : host_reaper_queue_) {
    if (item.host_ptr) {
      (void)loom_cuda_host_free(item.host_ptr);
      host_reaper_pending_bytes_.fetch_sub(item.bytes, std::memory_order_relaxed);
    }
  }
  host_reaper_queue_.clear();
}

void Qwen4FlashModel::release_qsa_l1_stage() {
  const bool has_any =
      scratch_.qsa_stage_k.ptr || scratch_.qsa_stage_v.ptr ||
      scratch_.qsa_stage_k_sf.ptr || scratch_.qsa_stage_v_sf.ptr ||
      scratch_.qsa_stage_remap.ptr || scratch_.qsa_stage_uniq.ptr ||
      scratch_.qsa_stage_meta.ptr || scratch_.qsa_stage_topk.ptr;
  if (has_any && stream_) {
    (void)loom_cuda_stream_sync(stream_);
  }
  scratch_.qsa_stage_k.reset();
  scratch_.qsa_stage_v.reset();
  scratch_.qsa_stage_k_sf.reset();
  scratch_.qsa_stage_v_sf.reset();
  scratch_.qsa_stage_remap.reset();
  scratch_.qsa_stage_uniq.reset();
  scratch_.qsa_stage_meta.reset();
  scratch_.qsa_stage_topk.reset();
  scratch_.qsa_stage_cap_groups = 0;
  scratch_.qsa_stage_remap_cap = 0;
  scratch_.qsa_stage_topk_elems = 0;
  scratch_.qsa_stage_epoch = 0;
  scratch_.qsa_stage_fp8 = false;
}

bool Qwen4FlashModel::ensure_qsa_l1_stage(int32_t max_groups, int32_t topk_w, bool fp8_kv, int32_t* out_sub_t) {
  if (unified_memory_ || max_groups <= 0 || topk_w <= 0 || !out_sub_t) return false;
  /* Zero-overflow guaranteed L1 staging tiers (each 4-tok aligned top-k row touches <= g_per_tok groups):
   *   32832 groups (sub_t=64, ~142 MiB VRAM) -> 16448 (sub_t=32, ~71 MiB) -> 8256 (sub_t=16, ~36 MiB). */
  const int32_t max_g_per_tok =
      (cfg_.indexer_compress_ratio == 4u && topk_w == static_cast<int32_t>(cfg_.indexer_budget + 3u))
          ? std::max<int32_t>(1, static_cast<int32_t>(cfg_.indexer_budget / 4u) + 1)
          : std::max<int32_t>(1, topk_w);
  const size_t kv_stride =
      static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (fp8_kv ? 1ULL : 2ULL);
  const size_t sf_stride =
      fp8_kv ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;

  if (scratch_.qsa_stage_cap_groups == 0 || scratch_.qsa_stage_fp8 != fp8_kv || !scratch_.qsa_stage_k.ptr) {
    static constexpr int32_t kTierGroups[3] = {32832, 16448, 8256};
    int32_t picked_g = 0;
    for (int32_t cap_g : kTierGroups) {
      const int32_t stage_toks = cap_g * 4;
      const size_t kv_bytes = static_cast<size_t>(stage_toks) * kv_stride;
      const size_t sf_bytes = static_cast<size_t>(stage_toks) * sf_stride;
      if (scratch_.qsa_stage_k.alloc(kv_bytes, &vram_used_bytes_) &&
          scratch_.qsa_stage_v.alloc(kv_bytes, &vram_used_bytes_) &&
          (!fp8_kv || (scratch_.qsa_stage_k_sf.alloc(sf_bytes, &vram_used_bytes_) &&
                       scratch_.qsa_stage_v_sf.alloc(sf_bytes, &vram_used_bytes_))) &&
          scratch_.qsa_stage_uniq.alloc(static_cast<size_t>(cap_g) * sizeof(int32_t), &vram_used_bytes_) &&
          scratch_.qsa_stage_meta.alloc(4ULL * sizeof(uint32_t), &vram_used_bytes_)) {
        picked_g = cap_g;
        break;
      }
      scratch_.qsa_stage_k.reset();
      scratch_.qsa_stage_v.reset();
      scratch_.qsa_stage_k_sf.reset();
      scratch_.qsa_stage_v_sf.reset();
      scratch_.qsa_stage_uniq.reset();
      scratch_.qsa_stage_meta.reset();
    }
    if (picked_g == 0) {
      scratch_.qsa_stage_cap_groups = 0;
      return false;
    }
    scratch_.qsa_stage_cap_groups = picked_g;
    scratch_.qsa_stage_fp8 = fp8_kv;
    std::fprintf(stderr,
                 "[Loom][Qwen4][ShuttleKV] Chunk-Union L1 Staging active (cap=%d groups = %d toks, zero-overflow sub_t=%d)\n",
                 picked_g, picked_g * 4, std::max<int32_t>(1, std::min<int32_t>(64, picked_g / max_g_per_tok)));
  }
  const int32_t sub_t = std::max<int32_t>(1, std::min<int32_t>(64, scratch_.qsa_stage_cap_groups / max_g_per_tok));
  if (scratch_.qsa_stage_remap_cap < max_groups || !scratch_.qsa_stage_remap.ptr) {
    const int32_t target_g = std::max<int32_t>(max_groups, 65536);
    if (!scratch_.qsa_stage_remap.alloc(static_cast<size_t>(target_g) * sizeof(uint32_t), &vram_used_bytes_) ||
        loom_cuda_memset(stream_, scratch_.qsa_stage_remap.ptr, 0,
                         static_cast<size_t>(target_g) * sizeof(uint32_t)) != 0) {
      scratch_.qsa_stage_remap.reset();
      scratch_.qsa_stage_remap_cap = 0;
      scratch_.qsa_stage_epoch = 0;
      return false;
    }
    scratch_.qsa_stage_remap_cap = target_g;
    scratch_.qsa_stage_epoch = 0;
  }
  const int32_t need_tk = sub_t * topk_w;
  if (scratch_.qsa_stage_topk_elems < need_tk || !scratch_.qsa_stage_topk.ptr) {
    if (!scratch_.qsa_stage_topk.alloc(static_cast<size_t>(need_tk) * sizeof(int32_t), &vram_used_bytes_)) {
      scratch_.qsa_stage_topk.reset();
      scratch_.qsa_stage_topk_elems = 0;
      return false;
    }
    scratch_.qsa_stage_topk_elems = need_tk;
  }
  *out_sub_t = sub_t;
  return true;
}

int32_t Qwen4FlashModel::next_qsa_kv_slab_cap(int32_t cur_cap, int32_t needed_len, int32_t max_ctx, int32_t align_r) {
  int32_t new_cap = std::max<int32_t>(2048, cur_cap);
  if (needed_len <= 16384) {
    while (new_cap < needed_len) new_cap *= 2;
  } else {
    const int32_t slab = (needed_len <= 131072) ? 32768 : ((needed_len <= 524288) ? 65536 : 131072);
    int32_t rounded = ((needed_len + slab - 1) / slab) * slab;
    if (max_ctx > 0 && needed_len <= max_ctx && rounded > max_ctx) {
      rounded = max_ctx;
    }
    /* Leave >= 1024 tokens of decode slack when landing right on a slab/max_ctx boundary
     * (e.g. exact 64K/512K/1M prompts) so Decode Step 0 never triggers a 20+ GiB KV reallocation stall! */
    if (rounded - needed_len < 1024) {
      rounded = needed_len + 1024;
    }
    new_cap = std::max<int32_t>(new_cap, rounded);
  }
  if (align_r > 1) {
    new_cap = ((new_cap + align_r - 1) / align_r) * align_r;
  }
  return new_cap;
}

LoomStatus Qwen4FlashModel::ensure_qsa_cache_capacity(Qwen4QsaSeqCache& c, int32_t cur_len, int32_t needed_len,
                                                      bool force_host_kv) {
  if (needed_len <= c.cap) return LOOM_OK;
  const int32_t max_ctx = static_cast<int32_t>(std::min<uint32_t>(cfg_.max_position_embeddings, 1048576u));
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t new_cap = next_qsa_kv_slab_cap(c.cap, needed_len, max_ctx, R);

  const bool use_fp8 = qsa_kv_fp8_;
  const size_t kv_stride = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (use_fp8 ? 1ULL : 2ULL);
  const size_t sf_stride = use_fp8 ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;
  const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;
  const int32_t new_grp_cap = new_cap / R;

  /* Ring-buffer idx_k_raw (4096 rows) whenever contiguous KV exceeds 4K:
   * idx_k_raw holds only uncompressed tail tokens (< R) plus the current chunk (<= 512). */
  const int32_t new_raw_ring_cap = (new_cap > 4096 && (4096 % R) == 0) ? 4096 : 0;
  const int32_t raw_rows = (new_raw_ring_cap > 0) ? new_raw_ring_cap : new_cap;
  const bool reuse_existing_raw =
      (new_raw_ring_cap > 0 && c.idx_raw_ring_cap == new_raw_ring_cap && c.idx_k_raw.ptr != nullptr);

  const size_t kv_bytes = static_cast<size_t>(new_cap) * kv_stride;
  const size_t sf_bytes = static_cast<size_t>(new_cap) * sf_stride;
  const size_t raw_bytes = static_cast<size_t>(raw_rows) * idx_stride;
  const size_t grp_bytes = static_cast<size_t>(new_grp_cap) * idx_stride;

  /* ShuttleKV Tiering (Discrete GPUs):
   *   - Compressed indexer group keys (idx_k_grp, only 640 MiB at 1M ctx!) ALWAYS stay in L1 VRAM for GDDR7-speed top-2048 scoring!
   *   - Ring-buffered raw indexer keys (idx_k_raw, only 10 MiB total across 10 layers!) stay in L1 VRAM!
   *   - K/V/SF stay in L1 VRAM while headroom allows, then transparently tier to L2 mapped host-pinned RAM
   *     (sparse top-2048 reads only a small slice per step over PCIe, enabling 1M context on a single GPU). */
  bool use_host_kv = (!unified_memory_ && (force_shuttle_kv_ || force_host_kv || c.kv_host_mapped));
  if (!unified_memory_ && !use_host_kv) {
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
      const size_t layer_need = 2ULL * kv_bytes + 2ULL * sf_bytes + grp_bytes;
      const uint64_t reserve = 1024ULL * 1024ULL * 1024ULL; /* Keep >=1 GiB VRAM headroom */
      if (free_vram < layer_need + reserve) {
        use_host_kv = true;
      }
    }
  }
  const bool use_host_raw = (!unified_memory_ && new_raw_ring_cap == 0 && (use_host_kv || new_cap > 32768));

  if (use_host_kv && host_reaper_pending_bytes_.load(std::memory_order_relaxed) > 0 &&
      (2ULL * kv_bytes + 2ULL * sf_bytes) >= 64ULL * 1024ULL * 1024ULL) {
    /* Wait for any previous sequence's async host-mapped teardown before pinning another large slab. */
    drain_async_host_reaper();
  }
  DevBuf nk, nv, nksf, nvsf, nraw, ngrp;
  if (!ngrp.alloc(grp_bytes, &vram_used_bytes_)) {
    if (unified_memory_ || !ngrp.alloc_host_mapped(grp_bytes, &host_pinned_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  auto alloc_kv_set = [&](bool host_tier) -> bool {
    if (host_tier) {
      return nk.alloc_host_mapped(kv_bytes, &host_pinned_bytes_) &&
             nv.alloc_host_mapped(kv_bytes, &host_pinned_bytes_) &&
             (!use_fp8 || (nksf.alloc_host_mapped(sf_bytes, &host_pinned_bytes_) &&
                           nvsf.alloc_host_mapped(sf_bytes, &host_pinned_bytes_)));
    }
    return nk.alloc(kv_bytes, &vram_used_bytes_) &&
           nv.alloc(kv_bytes, &vram_used_bytes_) &&
           (!use_fp8 || (nksf.alloc(sf_bytes, &vram_used_bytes_) &&
                         nvsf.alloc(sf_bytes, &vram_used_bytes_)));
  };
  if (!alloc_kv_set(use_host_kv)) {
    if (!unified_memory_ && !use_host_kv) {
      nk.reset(); nv.reset(); nksf.reset(); nvsf.reset();
      use_host_kv = true;
      if (host_reaper_pending_bytes_.load(std::memory_order_relaxed) > 0) {
        drain_async_host_reaper();
      }
      if (!alloc_kv_set(true)) return LOOM_ERR_OOM_VRAM;
    } else if (use_host_kv && host_reaper_pending_bytes_.load(std::memory_order_relaxed) > 0) {
      nk.reset(); nv.reset(); nksf.reset(); nvsf.reset();
      drain_async_host_reaper();
      if (!alloc_kv_set(true)) return LOOM_ERR_OOM_VRAM;
    } else {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (!reuse_existing_raw) {
    if (use_host_raw) {
      if (!nraw.alloc_host_mapped(raw_bytes, &host_pinned_bytes_)) return LOOM_ERR_OOM_HOST;
    } else if (!nraw.alloc(raw_bytes, &vram_used_bytes_)) {
      if (unified_memory_ || !nraw.alloc_host_mapped(raw_bytes, &host_pinned_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
  }
  if (use_host_kv && !shuttle_kv_logged_) {
    shuttle_kv_logged_ = true;
    std::fprintf(stderr,
                 "[Loom][Qwen4][ShuttleKV] L2 Host-Mapped KV tier activated (cap=%d, idx_k_grp resident in L1 VRAM)\n",
                 new_cap);
  }

  if (cur_len > 0 && c.cap > 0) {
    const size_t used_kv = static_cast<size_t>(cur_len) * kv_stride;
    const size_t used_sf = static_cast<size_t>(cur_len) * sf_stride;
    const size_t copy_raw_rows =
        reuse_existing_raw ? 0ULL : static_cast<size_t>(std::min<int32_t>(cur_len, raw_rows));
    const size_t used_raw = copy_raw_rows * idx_stride;
    const size_t used_grp = static_cast<size_t>(c.num_compressed_groups) * idx_stride;
    const bool both_host_kv = c.kv_host_mapped && use_host_kv &&
                              c.k_cache.host_ptr && nk.host_ptr && c.v_cache.host_ptr && nv.host_ptr;
    if (both_host_kv) {
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
      std::memcpy(nk.host_ptr, c.k_cache.host_ptr, used_kv);
      std::memcpy(nv.host_ptr, c.v_cache.host_ptr, used_kv);
      if (use_fp8 && c.k_sf_cache.host_ptr && nksf.host_ptr && c.v_sf_cache.host_ptr && nvsf.host_ptr) {
        std::memcpy(nksf.host_ptr, c.k_sf_cache.host_ptr, used_sf);
        std::memcpy(nvsf.host_ptr, c.v_sf_cache.host_ptr, used_sf);
      }
      if ((used_raw > 0 && loom_cuda_memcpy_d2d(stream_, nraw.ptr, c.idx_k_raw.ptr, used_raw) != 0) ||
          (used_grp > 0 && loom_cuda_memcpy_d2d(stream_, ngrp.ptr, c.idx_k_grp.ptr, used_grp) != 0) ||
          loom_cuda_stream_sync(stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
    } else {
      if (loom_cuda_memcpy_d2d(stream_, nk.ptr, c.k_cache.ptr, used_kv) != 0 ||
          loom_cuda_memcpy_d2d(stream_, nv.ptr, c.v_cache.ptr, used_kv) != 0 ||
          (use_fp8 && (loom_cuda_memcpy_d2d(stream_, nksf.ptr, c.k_sf_cache.ptr, used_sf) != 0 ||
                       loom_cuda_memcpy_d2d(stream_, nvsf.ptr, c.v_sf_cache.ptr, used_sf) != 0)) ||
          (used_raw > 0 && loom_cuda_memcpy_d2d(stream_, nraw.ptr, c.idx_k_raw.ptr, used_raw) != 0) ||
          (used_grp > 0 && loom_cuda_memcpy_d2d(stream_, ngrp.ptr, c.idx_k_grp.ptr, used_grp) != 0)) {
        return LOOM_ERR_CUDA;
      }
      if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
    }
  } else if (c.cap > 0) {
    if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  }
  c.k_cache = std::move(nk);
  c.v_cache = std::move(nv);
  c.k_sf_cache = std::move(nksf);
  c.v_sf_cache = std::move(nvsf);
  if (!reuse_existing_raw) {
    c.idx_k_raw = std::move(nraw);
  }
  c.idx_k_grp = std::move(ngrp);
  c.cap = new_cap;
  c.idx_raw_ring_cap = new_raw_ring_cap;
  c.fp8_kv = use_fp8;
  c.kv_host_mapped = use_host_kv;

  /* Lazily ensure global indexer key scratch once any cache exceeds SMEM group cap (>512 CUDA / >6144 Metal). */
  const int32_t smem_max_groups = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 512 : 6144;
  if (new_grp_cap > smem_max_groups) {
    const size_t need_u32 = static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u) * static_cast<size_t>(new_grp_cap);
    LoomStatus ist = ensure_idx_keys_global(need_u32);
    if (ist != LOOM_OK) return ist;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_seq_qsa_capacity(Qwen4SeqState& seq, int32_t needed_len) {
  if (seq.uses_v2_kv && kv_pool_.ready() && seq.kv_req_slot > 0) {
    const int32_t ps = kv_pool_.page_size();
    const int32_t needed_pages = (needed_len + ps - 1) / ps;
    if (needed_pages <= kv_pool_.max_pages_per_seq() &&
        kv_pool_.ensure_pages(stream_, seq.kv_req_slot, std::max<int32_t>(1, needed_pages))) {
      const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
      const int32_t smem_max_groups = (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) ? 8192 : 6144;
      const int32_t needed_groups = needed_len / R;
      const bool want_global_idx =
          (needed_groups > smem_max_groups) ||
          (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA &&
           needed_len > static_cast<int32_t>(cfg_.indexer_budget));
      if (want_global_idx) {
        const size_t max_g = static_cast<size_t>(kv_pool_.max_pages_per_seq()) * static_cast<size_t>(ps / R);
        const size_t max_rows = std::max<size_t>(
            static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u),
            static_cast<size_t>(runtime::LoomStepMeta::kMaxBatch));
        const size_t need_u32 = max_rows * max_g;
        LoomStatus ist = ensure_idx_keys_global(need_u32);
        if (ist != LOOM_OK) return ist;
      }
      return LOOM_OK;
    }
    /* Exceeded L1 ShuttleKvPool capacity (e.g., >64K -> 1M ShuttleKV): migrate cleanly to contiguous tier! */
    return migrate_seq_kv_to_contiguous(seq, needed_len);
  }
  if (seq.qsa_caches.empty() || needed_len <= seq.qsa_caches[0].cap) return LOOM_OK;
  if (rollback_inflight_ && rollback_stream_) {
    if (loom_cuda_stream_sync(rollback_stream_) != 0) return LOOM_ERR_CUDA;
    rollback_inflight_ = false;
  }
  seq.destroy_backbone_graphs();

  /* Decide L1-VRAM vs ShuttleKV L2-HostMapped uniformly across all QSA layers to prevent half-filled VRAM OOM. */
  bool batch_host_kv = (!unified_memory_ && (force_shuttle_kv_ || seq.qsa_caches[0].kv_host_mapped));
  if (!unified_memory_ && !batch_host_kv) {
    const int32_t max_ctx = static_cast<int32_t>(std::min<uint32_t>(cfg_.max_position_embeddings, 1048576u));
    const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
    const int32_t next_cap = next_qsa_kv_slab_cap(seq.qsa_caches[0].cap, needed_len, max_ctx, R);
    const size_t kv_stride = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (qsa_kv_fp8_ ? 1ULL : 2ULL);
    const size_t sf_stride = qsa_kv_fp8_ ? (static_cast<size_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 2ULL) : 0ULL;
    const size_t idx_stride = static_cast<size_t>(cfg_.indexer_head_dim) * 2ULL;
    const uint64_t per_layer_new = static_cast<uint64_t>(next_cap) * (2ULL * kv_stride + 2ULL * sf_stride) +
                                   static_cast<uint64_t>(next_cap / R) * idx_stride;
    const uint64_t per_layer_old = seq.qsa_caches[0].kv_host_mapped
                                       ? 0ULL
                                       : static_cast<uint64_t>(seq.qsa_caches[0].cap) * (2ULL * kv_stride + 2ULL * sf_stride);
    const uint64_t num_layers_est = static_cast<uint64_t>(seq.qsa_caches.size()) + (mtp_.enabled ? 1ULL : 0ULL);
    /* Peak VRAM during layer-by-layer reallocation = (num_layers_est * new - (num_layers_est - 1) * old) + 1.5 GiB reserve. */
    const uint64_t peak_delta =
        (num_layers_est * per_layer_new > (num_layers_est - 1ULL) * per_layer_old)
            ? (num_layers_est * per_layer_new - (num_layers_est - 1ULL) * per_layer_old)
            : per_layer_new;
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
      if (free_vram < peak_delta + 1536ULL * 1024ULL * 1024ULL) {
        batch_host_kv = true;
      }
    }
    const uint64_t l1_budget = shuttle_.hw().l1_budget_bytes;
    if (l1_budget > 0 && vram_used_bytes_ + peak_delta + 512ULL * 1024ULL * 1024ULL > l1_budget) {
      batch_host_kv = true;
    }
  }

  for (auto& c : seq.qsa_caches) {
    LoomStatus st = ensure_qsa_cache_capacity(c, seq.seq_len, needed_len, batch_host_kv);
    if (st != LOOM_OK) return st;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::init_v2_pools() {
  v2_pools_active_ = false;
  verify_scratch_slot_ = -1;
  const auto tc_v2 = runtime::current_tuning_config();
  batch_min_b_ = 4u;
  if (tc_v2.qwen4_batch_min_b.has_value()) {
    const int v = *tc_v2.qwen4_batch_min_b;
    if (v >= 2 && v <= 32) batch_min_b_ = static_cast<uint32_t>(v);
  }
  if (!tc_v2.qwen4_v2_pools || experts_l3_tiered_ ||
      num_linear_layers_ == 0u || num_full_layers_ == 0u || force_shuttle_kv_) {
    return LOOM_OK;
  }

  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
  const size_t ple_conv_bytes = !cfg_.ple_layer_ids.empty()
                                    ? static_cast<size_t>(cfg_.hc_hidden_size()) *
                                          cfg_.ple_conv_state_len() * sizeof(uint16_t)
                                    : 0u;
  const size_t slot_bytes = static_cast<size_t>(num_linear_layers_) * (delta_bytes + conv_bytes) + ple_conv_bytes;
  if (slot_bytes == 0u) return LOOM_OK;

  uint64_t avail_bytes = 0;
  if (unified_memory_) {
    uint64_t total_ram = pal::probe_total_host_ram_bytes();
    if (shuttle_.hw().l2_budget_bytes > 0 && shuttle_.hw().l2_budget_bytes < total_ram) {
      total_ram = shuttle_.hw().l2_budget_bytes;
    }
    const uint64_t reserve = std::min<uint64_t>(8ULL * 1024 * 1024 * 1024, total_ram / 4ULL);
    if (total_ram > vram_used_bytes_ + reserve) {
      avail_bytes = total_ram - vram_used_bytes_ - reserve;
    }
  } else {
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0) {
      /* Preserve >= 1.4 GiB WDDM/runtime/MTP/DFlash2 headroom on discrete GPUs. */
      const uint64_t reserve = 1400ULL * 1024 * 1024;
      if (free_vram > reserve) {
        avail_bytes = free_vram - reserve;
      }
    }
    /* Strictly honor explicit --vram-budget / LOOM_VRAM_BUDGET_GIB (Shuttle L1 cap). */
    const uint64_t l1_budget = shuttle_.hw().l1_budget_bytes;
    if (l1_budget > 0) {
      const uint64_t budget_reserve = std::min<uint64_t>(768ULL * 1024 * 1024, l1_budget / 10ULL);
      const uint64_t budget_avail =
          (l1_budget > vram_used_bytes_ + budget_reserve) ? (l1_budget - vram_used_bytes_ - budget_reserve) : 0ULL;
      avail_bytes = (avail_bytes > 0) ? std::min<uint64_t>(avail_bytes, budget_avail) : budget_avail;
    }
  }

  memory::ShuttleKvPoolConfig kcfg{};
  kcfg.num_layers = num_full_layers_;
  kcfg.num_kv_heads = cfg_.num_key_value_heads;
  kcfg.head_dim = cfg_.head_dim;
  kcfg.idx_head_dim = cfg_.indexer_head_dim;
  kcfg.idx_compress_ratio = cfg_.indexer_compress_ratio;
  kcfg.page_size = 16;
  kcfg.fp8_kv = qsa_kv_fp8_;
  kcfg.idx_raw_host_mapped = !unified_memory_;
  const size_t per_page_bytes = memory::ShuttleKvPool::bytes_per_page_vram(kcfg);

  /* Minimum viable V2 pool: 4 recurrent slots (Sink + Ping-Pong verify + 2 seqs) + 2048 pages (32K tokens). */
  const uint64_t min_kv_bytes = 2048ULL * per_page_bytes;
  if (avail_bytes < 4ULL * slot_bytes + min_kv_bytes) {
    return LOOM_OK;
  }

  /* Budget ~30-65% of available headroom (capped at 18 slots = 16 concurrent seqs) for RecurrentStatePool,
   * and L1 VRAM pages + optional Phase C L2 Host-Mapped Tier pages (up to 256K fixed-address tokens!). */
  const int32_t max_rslots = std::min<int32_t>(static_cast<int32_t>(max_active_seqs_) + 2, 18);
  int32_t rslots = static_cast<int32_t>(std::min<uint64_t>(
      static_cast<uint64_t>(max_rslots),
      std::max<uint64_t>(4ULL, ((avail_bytes - min_kv_bytes) * 65ULL / 100ULL) / slot_bytes)));
  const uint64_t rpool_bytes = static_cast<uint64_t>(rslots) * slot_bytes;
  const uint64_t rem_for_kv = (avail_bytes > rpool_bytes) ? (avail_bytes - rpool_bytes) : 0ULL;

  /* Phase C Two-Tier Page-Level ShuttleKV: on discrete GPUs with >= 24 GiB Host RAM,
   * pair hot L1 VRAM pages with fixed-address L2 Host-Mapped UVA pages (idx_k_grp stays in L1 VRAM
   * at only 10 KiB/page -> 128K..256K ctx with 0 CUDA Graph recaptures & 0-copy L1/L2 Radix sharing!). */
  int32_t l2_num_pages = 0;
  if (!unified_memory_) {
    const uint64_t total_ram = pal::probe_total_host_ram_bytes();
    if (total_ram >= 64ULL * 1024 * 1024 * 1024) {
      l2_num_pages = 16384; /* 262,144 tokens (256K) */
    } else if (total_ram >= 32ULL * 1024 * 1024 * 1024) {
      l2_num_pages = 8192;  /* 131,072 tokens (128K) */
    } else if (total_ram >= 20ULL * 1024 * 1024 * 1024) {
      l2_num_pages = 4096;  /* 65,536 tokens (64K) */
    }
    if (tc_v2.shuttle_kv_l2_pages.has_value()) {
      const long v = static_cast<long>(*tc_v2.shuttle_kv_l2_pages);
      l2_num_pages = (v <= 0) ? 0 : static_cast<int32_t>(std::min<long>(v, 32768L));
    }
    if (l2_num_pages > 0) {
      l2_num_pages = memory::ShuttleKvPool::clamp_l2_pages_for_budget(
          kcfg, l2_num_pages, total_ram, shuttle_.hw().l2_budget_bytes,
          host_pinned_bytes_, rem_for_kv, min_kv_bytes);
    }
  }

  kcfg.l2_num_pages = l2_num_pages;
  const uint64_t l2_vram_overhead =
      static_cast<uint64_t>(l2_num_pages) * memory::ShuttleKvPool::bytes_per_l2_page_vram_overhead(kcfg);
  const uint64_t rem_for_l1_kv = (rem_for_kv > l2_vram_overhead) ? (rem_for_kv - l2_vram_overhead) : 0ULL;
  int32_t num_pages = static_cast<int32_t>(std::min<uint64_t>(8192ULL, rem_for_l1_kv / per_page_bytes));
  if (num_pages < 2048) num_pages = 2048;

  kcfg.num_pages = num_pages;
  kcfg.max_reqs = std::max<int32_t>(rslots + 2, 18);
  const int32_t total_usable_pages = (num_pages - 1) + l2_num_pages;
  kcfg.max_pages_per_seq = std::min<int32_t>(16384, total_usable_pages);

  const uint64_t vram_before = vram_used_bytes_;
  const uint64_t host_before = host_pinned_bytes_;
  auto fail_v2 = [&](LoomStatus rc) {
    graph_runner_.clear();
    kv_pool_.reset();
    rpool_.reset();
    return rc;
  };
  if (!rpool_.init(stream_, num_linear_layers_, delta_bytes, conv_bytes, ple_conv_bytes, rslots, &vram_used_bytes_)) {
    return fail_v2(LOOM_OK);
  }
  if (!kv_pool_.init(stream_, kcfg, &vram_used_bytes_, &host_pinned_bytes_)) {
    /* If L2 host-mapped allocation failed under tight pinned limits, fall back cleanly to L1-only V2 pool! */
    bool ok_l1 = false;
    if (kcfg.l2_num_pages > 0) {
      kcfg.l2_num_pages = 0;
      kcfg.max_pages_per_seq = std::min<int32_t>(4096, kcfg.num_pages - 1);
      ok_l1 = kv_pool_.init(stream_, kcfg, &vram_used_bytes_, &host_pinned_bytes_);
    }
    if (!ok_l1) return fail_v2(LOOM_OK);
  }
  saved_kv_pool_cfg_ = kcfg;
  kv_pool_reclaimed_ = false;
  saved_rpool_slots_ = rslots;
  saved_rpool_delta_bytes_ = delta_bytes;
  saved_rpool_conv_bytes_ = conv_bytes;
  saved_rpool_ple_conv_bytes_ = ple_conv_bytes;
  rpool_shrunk_for_long_ctx_ = false;
  if (!graph_runner_.init_meta(&vram_used_bytes_)) return fail_v2(LOOM_OK);
  verify_scratch_slot_ = rpool_.alloc_slot(stream_, /*zero_init=*/true);
  if (verify_scratch_slot_ <= 0) return fail_v2(LOOM_OK);
  if (loom_cuda_stream_sync(stream_) != 0) return fail_v2(LOOM_ERR_CUDA);

  v2_pools_active_ = true;
  const double pool_gib = static_cast<double>(vram_used_bytes_ - vram_before) / (1024.0 * 1024.0 * 1024.0);
  const double host_gib = static_cast<double>(host_pinned_bytes_ - host_before) / (1024.0 * 1024.0 * 1024.0);
  std::fprintf(stderr,
               "[Loom][Qwen4][V2Pools] Fixed-Address Pools Active (+%.2f GiB VRAM, +%.2f GiB L2 Host): "
               "RecurrentPool=%d slots (Ping-Pong O(1) commit + %d concurrent seqs) | "
               "ShuttleKvPool=L1:%d + L2:%d pages (%d shared tokens, page=%d, max_seq=%d, batch_min_b=%u)\n",
               pool_gib, host_gib, rslots, std::max<int32_t>(1, rslots - 2),
               kcfg.num_pages, kcfg.l2_num_pages,
               ((kcfg.num_pages - 1) + kcfg.l2_num_pages) * kcfg.page_size, kcfg.page_size,
               kcfg.max_pages_per_seq * kcfg.page_size, batch_min_b_);
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::load(const LoomEngineConfig& cfg) {
  if (!cfg.hf_model_dir || cfg.hf_model_dir[0] == '\0') {
    std::fprintf(stderr, "[Loom][Qwen4] hf_model_dir is required\n");
    return LOOM_ERR_INVALID_ARG;
  }
  qwen4_ops_ = loom_dev_get_ext_qwen4();
  if (!qwen4_ops_ || qwen4_ops_->abi_version != LOOM_KERNEL_ABI_VERSION ||
      qwen4_ops_->struct_size < LOOM_EXT_QWEN4_V1_BASE_SIZE) {
    std::fprintf(stderr,
                 "[Loom][Qwen4] Model requires compatible GPU kernel extension ABI v%u (unavailable on active backend)\n",
                 LOOM_KERNEL_ABI_VERSION);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  const uint64_t t0_ns = pal::monotonic_ns();
  const auto tc = runtime::current_tuning_config();
  unified_memory_ = (loom_device_is_unified_memory() != 0);
  cuda_graph_enabled_ =
      tc.cuda_graph &&
      tc.qwen4_cuda_graph.value_or(!unified_memory_ &&
                                   loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA);
  profile_stages_ = tc.qwen4_profile;

  LoomStatus st = parse_config(cfg.hf_model_dir);
  if (st != LOOM_OK) return st;

  active_num_layers_ = cfg_.num_hidden_layers;
  if (cfg.max_layers_override > 0 && cfg.max_layers_override < active_num_layers_) {
    active_num_layers_ = cfg.max_layers_override;
  }

  if (loom_cuda_stream_create(&stream_) != 0 || !stream_) {
    std::fprintf(stderr, "[Loom][Qwen4] Failed to create device stream\n");
    return LOOM_ERR_CUDA;
  }
  if (!unified_memory_ && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA) {
    if (loom_cuda_stream_create(&rollback_stream_) != 0 || !rollback_stream_ ||
        loom_cuda_event_create(&rollback_done_ev_) != 0 || !rollback_done_ev_ ||
        loom_cuda_stream_create(&aux_stream_) != 0 || !aux_stream_ ||
        loom_cuda_event_create(&moe_fork_ev_) != 0 || !moe_fork_ev_ ||
        loom_cuda_event_create(&moe_join_ev_) != 0 || !moe_join_ev_ ||
        loom_cuda_event_create(&dflash2_commit_start_ev_) != 0 || !dflash2_commit_start_ev_ ||
        loom_cuda_event_create(&dflash2_commit_done_ev_) != 0 || !dflash2_commit_done_ev_) {
      return LOOM_ERR_CUDA;
    }
  }

  /* Dense & lm_head precision policy (BF16 default; opt-in Group-32 FP8 via --quant fp8
   * or LOOM_QWEN4_DENSE_QUANT=fp8; lm_head defaults to dense_quant_ unless overridden via
   * LOOM_OVERRIDES=qwen4_lmhead_quant=bf16|fp8). Lossy 4-bit dense/lm_head quantization
   * is intentionally unsupported. */
  dense_quant_ = Qwen4DenseQuant::kBF16;
  if (!tc.qwen4_dense_quant.empty() && tc.qwen4_dense_quant != "auto") {
    if (!parse_dense_quant_str(tc.qwen4_dense_quant.c_str(), &dense_quant_)) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] WARNING: Unsupported dense quant '%s' (supported: bf16, fp8); using bf16\n",
                   tc.qwen4_dense_quant.c_str());
      dense_quant_ = Qwen4DenseQuant::kBF16;
    }
  }
  lm_head_quant_ = dense_quant_;
  if (!tc.qwen4_lmhead_quant.empty() && tc.qwen4_lmhead_quant != "auto") {
    Qwen4DenseQuant parsed_lm = lm_head_quant_;
    if (!parse_dense_quant_str(tc.qwen4_lmhead_quant.c_str(), &parsed_lm)) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] WARNING: Unsupported qwen4_lmhead_quant='%s' (supported: auto, bf16, fp8); keeping %s\n",
                   tc.qwen4_lmhead_quant.c_str(), qwen4_dense_quant_name(lm_head_quant_));
    } else {
      lm_head_quant_ = parsed_lm;
    }
  }
  const bool linear_nvfp4_backend = (loom_device_nvfp4_scales_are_linear() != 0);
  if (!linear_nvfp4_backend &&
      (dense_quant_ != Qwen4DenseQuant::kBF16 || lm_head_quant_ != Qwen4DenseQuant::kBF16)) {
    std::fprintf(stderr,
                 "[Loom][Qwen4] Backend does not support linear-scale Metal FP8 dense kernels; falling back to bf16\n");
    dense_quant_ = Qwen4DenseQuant::kBF16;
    lm_head_quant_ = Qwen4DenseQuant::kBF16;
  }
  hc_quant_ = dense_quant_;
  sm120_mxfp8_active_ =
      !unified_memory_ && dense_quant_ == Qwen4DenseQuant::kFP8 &&
      loom_cuda_has_sm120_mxfp8() != 0 &&
      tc.qwen4_sm120_mxfp8;
  dense_proj_quant_ = sm120_mxfp8_active_ ? Qwen4DenseQuant::kRowFP8 : dense_quant_;
  /* Group-32 FP8 E4M3 QSA KV Cache + FP8 Attention (decoupled from dense weights: 1.88x smaller KV, ~2x decode KV BW,
   * fits long contexts in compact memory on both UMA and discrete GPUs; opt out with LOOM_QWEN4_KV_FP8=0 for BF16 KV). */
  qsa_kv_fp8_ = tc.qwen4_kv_fp8 && ((cfg_.head_dim & 31u) == 0u);

  /* Run ShuttlePaging hardware profile calibration (auto-selects 2-Tier UMA vs 3-Tier Discrete). */
  int32_t active_dev_id = 0;
  (void)loom_cuda_get_device(&active_dev_id);
  LoomCudaDeviceInfo dev_info{};
  loom_cuda_probe_device(active_dev_id, &dev_info);
  total_vram_bytes_ = dev_info.total_vram_bytes;
  const auto shuttle_prof = memory::ShuttlePager::probe_hardware_from_env();
  shuttle_.init(shuttle_prof);

  /* Configure 1M Context ShuttleKV, DFlash2 max full-attn ctx, max active sequences, & Prefix Cache budget. */
  const uint64_t total_ram = pal::probe_total_host_ram_bytes();
  force_shuttle_kv_ = tc.qwen4_shuttle_kv;
  dflash2_max_ctx_len_ = (dev_info.total_vram_bytes >= 44ULL * 1024 * 1024 * 1024) ? 262144 : 131072;
  if (tc.qwen4_dflash2_max_ctx.has_value()) {
    const int v = *tc.qwen4_dflash2_max_ctx;
    if (v >= 2048) dflash2_max_ctx_len_ = std::min<int32_t>(v, 1048576);
  }
  max_active_seqs_ = 32u;
  if (tc.max_active_seqs.has_value()) {
    const int v = *tc.max_active_seqs;
    if (v >= 1 && v <= 128) max_active_seqs_ = static_cast<uint32_t>(v);
  }
  uint64_t default_prefix_mib = (total_ram >= 48ULL * 1024 * 1024 * 1024)
                                    ? 4096ULL
                                    : ((total_ram >= 24ULL * 1024 * 1024 * 1024) ? 1024ULL : 256ULL);
  prefix_cache_budget_bytes_ = default_prefix_mib * 1024ULL * 1024ULL;
  prefix_checkpoint_interval_ = 2048;
  if (tc.prefix_checkpoint_interval.has_value()) {
    const long v = static_cast<long>(*tc.prefix_checkpoint_interval);
    if (v <= 0) {
      prefix_checkpoint_interval_ = 0;
    } else {
      prefix_checkpoint_interval_ = static_cast<int32_t>(std::max<long>(16L, (v / 16L) * 16L));
    }
  }
  if (tc.prefix_cache_mb.has_value()) {
    const int v = *tc.prefix_cache_mb;
    prefix_cache_budget_bytes_ = (v <= 0) ? 0ULL : (static_cast<uint64_t>(v) * 1024ULL * 1024ULL);
  } else if (tc.prefix_cache_gib.has_value()) {
    const double v = *tc.prefix_cache_gib;
    prefix_cache_budget_bytes_ = (v <= 0.0) ? 0ULL : static_cast<uint64_t>(v * 1024.0 * 1024.0 * 1024.0);
  }

  const uint64_t embed_bytes_est = static_cast<uint64_t>(cfg_.vocab_size) * cfg_.hidden_size * 2ULL;
  uint64_t lm_head_bytes_est = embed_bytes_est;
  if (lm_head_quant_ == Qwen4DenseQuant::kFP8) {
    lm_head_bytes_est = static_cast<uint64_t>(cfg_.vocab_size) * (cfg_.hidden_size + (cfg_.hidden_size / 32u) * 2u);
  }
  const uint64_t est_embed_head = cfg_.tie_word_embeddings ? lm_head_bytes_est : (embed_bytes_est + lm_head_bytes_est);

  const uint64_t per_layer_dense_mib = (dense_quant_ == Qwen4DenseQuant::kFP8) ? 45ULL : 85ULL;
  const uint64_t est_layers_dense = static_cast<uint64_t>(active_num_layers_) * (per_layer_dense_mib * 1024ULL * 1024ULL);
  const bool mtp_enabled_est =
      (cfg_.mtp_num_hidden_layers > 0) &&
      tc.qwen4_mtp;
  const bool mtp_force_bf16_lm =
      tc.qwen4_mtp_bf16_lmhead ||
      tc.qwen4_mtp_bf16;
  const bool mtp_optin_nvfp4_lm = tc.qwen4_mtp_nvfp4_lmhead;
  const bool mtp_shares_target_lm =
      (lm_head_quant_ == Qwen4DenseQuant::kFP8 && !mtp_optin_nvfp4_lm) || mtp_force_bf16_lm;
  uint64_t mtp_mib = (dense_quant_ == Qwen4DenseQuant::kFP8) ? 840ULL : 880ULL;
  /* Zero-copy shared target lm_head (default whenever lm_head_ is FP8) avoids the 273 MiB NVFP4 draft copy! */
  if (mtp_shares_target_lm && mtp_mib > 275ULL) mtp_mib -= 275ULL;
  const uint64_t est_mtp_bytes = mtp_enabled_est ? (mtp_mib * 1024ULL * 1024ULL) : 0ULL;

  const bool dflash2_enabled_est = tc.qwen4_dflash2;
  const uint64_t dflash2_mib = (dense_quant_ == Qwen4DenseQuant::kFP8) ? 320ULL : 520ULL;
  const uint64_t est_dflash2_bytes = dflash2_enabled_est ? (dflash2_mib * 1024ULL * 1024ULL) : 0ULL;
  est_post_expert_vram_bytes_ = std::max<uint64_t>(
      est_mtp_bytes, est_dflash2_bytes + (mtp_shares_target_lm ? 0ULL : 275ULL * 1024ULL * 1024ULL));
  const uint64_t est_backbone_bytes = est_embed_head + est_layers_dense + est_post_expert_vram_bytes_;
  const uint64_t per_expert_bytes_est =
      cfg_.checkpoint_is_fp8
          ? (3ULL * cfg_.hidden_size * cfg_.moe_intermediate_size + 4096ULL)
          : ((3ULL * cfg_.hidden_size * cfg_.moe_intermediate_size * 9ULL) / 16ULL + 2048ULL);
  const bool qwen4_vision_ops_ready =
      (qwen4_ops_->struct_size >= LOOM_EXT_QWEN4_V2_VISION_SIZE) &&
      (qwen4_ops_->vit_add_pos_embed_qwen4_bf16 != nullptr) &&
      (qwen4_ops_->vit_layernorm_bf16 != nullptr) &&
      (qwen4_ops_->vit_gelu_bf16 != nullptr) &&
      (qwen4_ops_->vit_qkv_split_rope2d_bf16 != nullptr) &&
      (qwen4_ops_->vit_bidirectional_attn_bf16 != nullptr) &&
      (qwen4_ops_->rope_neox_partial_mrope_bf16 != nullptr) &&
      (qwen4_ops_->qsa_qkv_prep_mrope_bf16 != nullptr) &&
      (qwen4_ops_->qsa_compress_groups_mrope_bf16 != nullptr) &&
      (qwen4_ops_->qsa_compress_groups_paged_mrope_bf16 != nullptr);
  bool want_vision = tc.qwen4_vision && cfg_.has_vision && qwen4_vision_ops_ready;
  if (tc.qwen4_vision && cfg_.has_vision && !qwen4_vision_ops_ready) {
    std::fprintf(stderr,
                 "[Loom][Qwen4] Native vision requested (LOOM_QWEN4_VISION=1) but active device backend "
                 "does not provide Qwen4 vision callbacks; continuing in text-only mode "
                 "(set LOOM_QWEN4_VISION=0 to silence)\n");
  }
  if (want_vision) {
    bool has_vision_tensors = false;
    if (blocks::SafetensorsLoader::directory_has_tensor_prefix(
            cfg.hf_model_dir, "model.visual.", has_vision_tensors) == LOOM_OK &&
        !has_vision_tensors) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] Checkpoint retains vision_config but omits model.visual.* weights; "
                   "continuing in text-only mode (set LOOM_QWEN4_VISION=0 to silence)\n");
      want_vision = false;
    }
  }
  const uint64_t est_vision_host_bytes =
      want_vision ? vision::Qwen4VisionEncoder::estimate_host_weight_bytes(cfg_.vision_cfg) : 0ULL;

  const uint64_t est_expert_bytes =
      static_cast<uint64_t>(active_num_layers_) * static_cast<uint64_t>(cfg_.num_experts) * per_expert_bytes_est;
  est_expert_bytes_ = est_expert_bytes;
  shuttle_expert_budget_bytes_ = shuttle_.recommended_loader_expert_ram_budget(
      est_backbone_bytes, est_expert_bytes, est_vision_host_bytes);

  /* In memory-constrained L3-tiered mode (16GB/24GB Mac) OR small discrete GPUs (<=12 GiB VRAM),
   * stream embed_tokens (~970 MiB) on-demand via F_NOCACHE/O_DIRECT + 8 MiB host cache, reclaiming
   * +960 MiB (~+540 hot expert frames!) for the L1/L2 expert pool! */
  const bool allow_embed_l3 = !tc.qwen4_embed_in_ram;
  const bool small_discrete_vram = (!unified_memory_ && shuttle_prof.l1_budget_bytes <= 12ULL * 1024 * 1024 * 1024);
  if ((shuttle_expert_budget_bytes_ > 0 || small_discrete_vram) && !cfg_.tie_word_embeddings && allow_embed_l3) {
    embed_l3_ondemand_ = true;
    if (shuttle_expert_budget_bytes_ > 0) {
      const uint64_t reclaimed_backbone =
          (est_backbone_bytes > embed_bytes_est) ? (est_backbone_bytes - embed_bytes_est + 8ULL * 1024 * 1024) : est_backbone_bytes;
      shuttle_expert_budget_bytes_ = shuttle_.recommended_loader_expert_ram_budget(
          reclaimed_backbone, est_expert_bytes, est_vision_host_bytes);
    }
  }

  std::fprintf(stderr,
               "[Loom][Qwen4] ShuttleProfile: %s | GPU=%.2f GiB | Host=%.2f GiB | Layers=%u/%u "
               "(D=%u, HC=%u, E=%u, Top-%u, V=%u) | Dense=%s HC=%s LMHead=%s KV=%s | ExpertBudget=%s\n",
               shuttle_prof.unified_memory ? "2-Tier UMA (B_PCIe->inf)" : "3-Tier Discrete",
               static_cast<double>(dev_info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(pal::probe_total_host_ram_bytes()) / (1024.0 * 1024.0 * 1024.0),
               active_num_layers_, cfg_.num_hidden_layers,
               cfg_.hidden_size, cfg_.hc_count, cfg_.num_experts, cfg_.num_experts_per_tok, cfg_.vocab_size,
               qwen4_dense_quant_name(dense_proj_quant_), qwen4_dense_quant_name(hc_quant_),
               qwen4_dense_quant_name(lm_head_quant_), qsa_kv_fp8_ ? "fp8" : "bf16",
               shuttle_expert_budget_bytes_ == 0
                   ? "Full-Resident"
                   : (std::to_string(static_cast<int>(shuttle_expert_budget_bytes_ / (1024ULL * 1024))) + " MiB (L3-Tiered)").c_str());

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = !want_vision;
  lopts.pack_nvfp4_experts = true;
  lopts.pin_for_cuda = true;
  lopts.allow_partial_pinning = false;
  lopts.release_expert_only_shards = true;
  lopts.max_layers_override = cfg.max_layers_override;
  lopts.pinned_budget_bytes = cfg.pinned_budget_bytes;
  lopts.expert_ram_budget_bytes = shuttle_expert_budget_bytes_;

  st = loader_.load_directory(cfg.hf_model_dir, lopts);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "[Loom][Qwen4] SafetensorsLoader failed: %s\n", loader_.last_error().c_str());
    return st;
  }

  /* Load native ViT weights into Host RAM BEFORE release_all_mmaps_keep_fds() (0 B permanent VRAM!).
   * Stripped text-only checkpoints without any `model.visual.*` tensors already downgraded `want_vision`
   * before expert RAM budgeting above; partial/corrupted vision towers still fail hard here. */
  if (want_vision) {
    const LoomStatus vst = vision_encoder_.load(loader_, cfg_.vision_cfg);
    if (vst != LOOM_OK) {
      std::fprintf(stderr,
                   "[Loom][Qwen4] ERROR: Vision tower load failed (%d) with LOOM_QWEN4_VISION=1 "
                   "(pass LOOM_QWEN4_VISION=0 / [qwen4] vision = false to start in text-only mode)\n",
                   static_cast<int>(vst));
      vision_encoder_.reset();
      return vst;
    }
    std::fprintf(stderr,
                 "[Loom][Qwen4][Vision] Loaded native %d-layer ViT + 2D RoPE + Merger "
                 "(+%.2f GiB Host RAM, 0 B permanent VRAM, max_pixels=%d)\n",
                 cfg_.vision_cfg.depth,
                 static_cast<double>(vision_encoder_.host_weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 cfg_.vision_cfg.max_pixels);
  }

  /* Upload global dense tensors (or bind on-demand F_NOCACHE embed_tokens in 16GB/24GB L3-tiered mode). */
  if (embed_l3_ondemand_) {
    const auto* em = loader_.find_tensor("model.language_model.embed_tokens.weight");
    if (!em || em->dtype != blocks::SafetensorDType::kBF16) {
      std::fprintf(stderr, "[Loom][Qwen4] Missing BF16 embed_tokens.weight for on-demand streaming\n");
      return LOOM_ERR_IO;
    }
    embed_shard_id_ = em->shard_id;
    embed_file_offset_ = em->file_offset;
    embed_bounce_4k_ = static_cast<uint8_t*>(pal::alloc_aligned_4k(65536));
    if (!embed_bounce_4k_) return LOOM_ERR_OOM_HOST;
    embed_cache_tags_.assign(kEmbedCacheSlots, -1);
    embed_cache_data_.assign(kEmbedCacheSlots * static_cast<size_t>(cfg_.hidden_size), 0u);
    std::fprintf(stderr,
                 "[Loom][Qwen4][ShuttleEmbed] On-demand F_NOCACHE embed_tokens active (freed %.2f GiB -> L2 expert pool, 8 MiB host cache)\n",
                 static_cast<double>(em->nbytes) / (1024.0 * 1024.0 * 1024.0));
  } else {
    st = upload_bf16_tensor("model.language_model.embed_tokens.weight", embed_tokens_);
    if (st != LOOM_OK) return st;
  }
  if (cfg_.tie_word_embeddings) {
    st = upload_dense_mat("model.language_model.embed_tokens.weight", lm_head_quant_, lm_head_);
  } else {
    st = upload_dense_mat("lm_head.weight", lm_head_quant_, lm_head_);
  }
  if (st != LOOM_OK) return st;
  st = upload_hc_weights("model.language_model.hyper_connection_mixer", /*has_inject=*/false, final_hc_);
  if (st != LOOM_OK) return st;

  /* Upload per-layer dense weights (DeltaNet or QSA + HC + Router + Shared Expert + optional PLE). */
  layers_.resize(active_num_layers_);
  num_linear_layers_ = 0;
  num_full_layers_ = 0;

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    auto& lg = layers_[l];
    lg.layer_idx = l;
    lg.is_full_attn = cfg_.layer_is_full_attn[l];
    const std::string lp = "model.language_model.layers." + std::to_string(l);

    st = upload_hc_weights(lp + ".attn_hyper_connection", /*has_inject=*/true, lg.attn_hc);
    if (st != LOOM_OK) return st;
    st = upload_hc_weights(lp + ".mlp_hyper_connection", /*has_inject=*/true, lg.mlp_hc);
    if (st != LOOM_OK) return st;

    if (!lg.is_full_attn) {
      lg.linear_idx = static_cast<int32_t>(num_linear_layers_++);
      const std::string la = lp + ".linear_attn";
      if ((st = upload_dense_concat({la + ".in_proj_qkv.weight", la + ".in_proj_z.weight",
                                     la + ".in_proj_b.weight", la + ".in_proj_a.weight"},
                                    dense_proj_quant_, lg.in_proj_all)) != LOOM_OK ||
          (st = upload_bf16_tensor(la + ".conv1d.weight", lg.conv1d_w)) != LOOM_OK ||
          (st = upload_bf16_tensor(la + ".A_log", lg.a_log)) != LOOM_OK ||
          (st = upload_bf16_tensor(la + ".dt_bias", lg.dt_bias)) != LOOM_OK ||
          (st = upload_bf16_tensor(la + ".norm.weight", lg.gdn_norm)) != LOOM_OK ||
          (st = upload_dense_mat(la + ".out_proj.weight", dense_proj_quant_, lg.out_proj)) != LOOM_OK) {
        return st;
      }
    } else {
      lg.full_idx = static_cast<int32_t>(num_full_layers_++);
      const std::string sa = lp + ".self_attn";
      if ((st = upload_dense_concat({sa + ".q_proj.weight", sa + ".k_proj.weight",
                                     sa + ".v_proj.weight", sa + ".indexer.index_qk_proj.weight"},
                                    dense_proj_quant_, lg.qkv_idx_proj)) != LOOM_OK ||
          (st = upload_dense_mat(sa + ".o_proj.weight", dense_proj_quant_, lg.o_proj)) != LOOM_OK ||
          (st = upload_bf16_tensor(sa + ".q_norm.weight", lg.q_norm)) != LOOM_OK ||
          (st = upload_bf16_tensor(sa + ".k_norm.weight", lg.k_norm)) != LOOM_OK ||
          (st = upload_bf16_tensor(sa + ".indexer.q_layernorm.weight", lg.indexer_q_norm)) != LOOM_OK ||
          (st = upload_bf16_tensor(sa + ".indexer.k_layernorm.weight", lg.indexer_k_norm)) != LOOM_OK) {
        return st;
      }
    }

    const std::string mlp = lp + ".mlp";
    if ((st = upload_bf16_tensor(mlp + ".gate.weight", lg.router_w)) != LOOM_OK ||
        (st = upload_dense_concat({mlp + ".shared_expert.gate_proj.weight",
                                   mlp + ".shared_expert.up_proj.weight",
                                   mlp + ".shared_expert_gate.weight"},
                                  dense_proj_quant_, lg.shared_gu_s)) != LOOM_OK ||
        (st = upload_dense_mat(mlp + ".shared_expert.down_proj.weight", dense_proj_quant_, lg.shared_down)) != LOOM_OK) {
      return st;
    }

    /* Check if this layer has PLE (config.json ple_layer_ids is 1-indexed!). */
    const bool has_ple = std::find(cfg_.ple_layer_ids.begin(), cfg_.ple_layer_ids.end(), l + 1u) !=
                         cfg_.ple_layer_ids.end();
    if (has_ple) {
      st = init_ple_layer(l, lg.ple);
      if (st != LOOM_OK) return st;
    }
  }

  /* Bind NVFP4 routed experts (zero-copy UMA slab or contiguous VRAM upload). */
  st = bind_nvfp4_experts();
  if (st != LOOM_OK) return st;

  /* Load optional official 5-layer DFlash2 drafter (auto-discovered in sibling ../Qwen4-35B-A3B-Dflash2). */
  st = init_dflash2_drafter(cfg.hf_model_dir);
  if (st != LOOM_OK) return st;

  /* Fall back to native built-in 1-layer Qwen4 MTP drafter when DFlash2 is absent/disabled (or capped below 1M). */
  if (!dflash2_.enabled || dflash2_.has_full_attn_layer || dflash2_max_ctx_len_ < 1048576) {
    st = init_mtp_drafter();
    if (st != LOOM_OK) return st;
  }

  if (experts_l3_tiered_ || experts_l1_cached_) {
    if (loom_cuda_event_create(&l3_router_ev_) != 0 || !l3_router_ev_) {
      return LOOM_ERR_CUDA;
    }
    l3_active_experts_.reserve(cfg_.num_experts);
  }

  /* Drop all dense shard virtual mappings & clean file page cache while preserving fds for PLE/L3 I/O! */
  loader_.release_all_mmaps_keep_fds();

  /* Pre-allocate scratch for max prefill chunk (512 on Full-Resident CUDA & UMA GPUs, 128 on L1/L3 tiered)
   * so subsequent prefills never reallocate scratch pointers baked into captured decode CUDA graphs! */
  const int32_t init_scratch_t =
      (!experts_l1_cached_ && !experts_l3_tiered_) ? 512 : 128;
  st = ensure_scratch(init_scratch_t);
  if (st != LOOM_OK) return st;

  /* Initialize Loom V2 Global Fixed-Address Pools (RecurrentStatePool + ShuttleKvPool + LoomGraphRunner). */
  st = init_v2_pools();
  if (st != LOOM_OK) return st;

  loaded_ = true;
  const double load_ms = static_cast<double>(pal::monotonic_ns() - t0_ns) * 1e-6;
  std::fprintf(stderr,
               "[Loom][Qwen4] Ready in %.1f ms | %u linear + %u QSA layers | DeviceMem=%.2f GiB\n",
               load_ms, num_linear_layers_, num_full_layers_,
               static_cast<double>(vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0));
  std::fprintf(stderr,
               "[Loom:perf] model=Qwen4-35B-A3B backend=%s(SM%d.%d) dense=%s hc=%s lm_head=%s kv=%s "
               "drafter=%s graph=%d vram=%.2fGiB host_pin=%.2fGiB prefix_budget=%lluMiB max_ctx=%u\n",
               unified_memory_ ? "Metal-UMA" : "CUDA", dev_info.sm_major, dev_info.sm_minor,
               qwen4_dense_quant_name(dense_proj_quant_), qwen4_dense_quant_name(hc_quant_),
               qwen4_dense_quant_name(lm_head_quant_), qsa_kv_fp8_ ? "fp8" : "bf16",
               dflash2_.enabled ? "DFlash2(k=7)" : (mtp_.enabled ? "MTP(k=7)" : "none"),
               cuda_graph_enabled_ ? 1 : 0,
               static_cast<double>(vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(host_pinned_bytes_) / (1024.0 * 1024.0 * 1024.0),
               static_cast<unsigned long long>(prefix_cache_budget_bytes_ / (1024ULL * 1024ULL)),
               std::min<uint32_t>(cfg_.max_position_embeddings, 1048576u));
  return LOOM_OK;
}

LoomVisionConfig Qwen4FlashModel::vision_config() const {
  LoomVisionConfig out{};
  out.struct_size = LOOM_VISION_CONFIG_V1_SIZE;
  out.image_start_token_id = -1;
  out.image_end_token_id = -1;
  out.image_token_id = -1;
  if (!vision_encoder_.loaded()) {
    out.enabled = 0u;
    return out;
  }
  const auto& vc = vision_encoder_.config();
  out.enabled = 1u;
  out.patch_size = static_cast<uint32_t>(vc.patch_size);
  out.merge_size = static_cast<uint32_t>(vc.spatial_merge_size);
  out.min_pixels = static_cast<uint32_t>(vc.min_pixels);
  out.max_pixels = static_cast<uint32_t>(vc.max_pixels);
  out.use_image_newline = 0u;
  out.image_start_token_id = vc.vision_start_token_id;
  out.image_end_token_id = vc.vision_end_token_id;
  out.image_token_id = vc.image_token_id;
  return out;
}

LoomStatus Qwen4FlashModel::set_sequence_images(uint64_t seq_id,
                                                const LoomImageInput* images,
                                                uint32_t num_images) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end() || !it->second) return LOOM_ERR_NOT_FOUND;
  Qwen4SeqState& seq = *it->second;
  if (seq.corrupt) return LOOM_ERR_SEQ_CORRUPT;
  if (!sequence_is_at_start(seq_id)) return LOOM_ERR_INVALID_ARG;

  if (num_images == 0u) {
    seq.vision_spans.clear();
    seq.mrope_position_delta = 0;
    return LOOM_OK;
  }
  if (!images) return LOOM_ERR_INVALID_ARG;
  if (!vision_encoder_.loaded()) return LOOM_ERR_UNSUPPORTED_MODEL;

  const uint32_t max_ctx = capabilities().max_context_len;
  const auto& vcfg = vision_encoder_.config();
  uint64_t prev_end = 0;
  uint64_t max_vit_vram = 0;
  std::vector<vision::Qwen4VisionImageGeometry> geoms(num_images);
  for (uint32_t i = 0; i < num_images; ++i) {
    const auto& img = images[i];
    if (!img.rgb_bytes || img.width == 0u || img.height == 0u || img.num_tokens == 0u) {
      return LOOM_ERR_INVALID_ARG;
    }
    const uint64_t span_begin = img.token_offset;
    const uint64_t span_end = span_begin + static_cast<uint64_t>(img.num_tokens);
    if (i > 0u && span_begin < prev_end) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (span_end > static_cast<uint64_t>(max_ctx) || span_end > static_cast<uint64_t>(INT32_MAX)) {
      return LOOM_ERR_INVALID_ARG;
    }
    if (!vision::Qwen4VisionEncoder::compute_image_geometry(img.width, img.height, vcfg, geoms[i]) ||
        geoms[i].num_tokens != static_cast<int32_t>(img.num_tokens)) {
      return LOOM_ERR_INVALID_ARG;
    }
    max_vit_vram = std::max(max_vit_vram, vision_encoder_.estimate_transient_vram_bytes(geoms[i]));
    prev_end = span_end;
  }

  if (LoomStatus wst = wait_async_backbone_barriers(); wst != LOOM_OK) {
    return wst;
  }
  if (!unified_memory_ && max_vit_vram > 0u) {
    uint64_t free_vram = 0, total_vram = 0;
    if (loom_cuda_mem_get_info(&free_vram, &total_vram) == 0 && total_vram > 0u && free_vram < max_vit_vram) {
      set_last_error_detail("insufficient free GPU VRAM for transient Qwen4 vision encoder workspace");
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (LoomStatus mst = ensure_vision_mrope_scratch(std::max<int32_t>(512, scratch_.max_tokens), 256); mst != LOOM_OK) {
    return mst;
  }

  std::vector<Qwen4SeqState::VisionSpan> new_spans;
  new_spans.reserve(num_images);
  int32_t delta = 0;
  for (uint32_t i = 0; i < num_images; ++i) {
    const auto& img = images[i];
    Qwen4SeqState::VisionSpan sp{};
    sp.token_offset = static_cast<int32_t>(img.token_offset);
    sp.num_tokens = static_cast<int32_t>(img.num_tokens);
    vision::Qwen4VisionImageGeometry geom{};
    const LoomStatus est = vision_encoder_.encode_image(
        stream_, img.rgb_bytes, img.width, img.height, qwen4_ops_, sp.embeddings_bf16, geom);
    if (est != LOOM_OK) return est;
    if (geom.num_tokens != sp.num_tokens ||
        sp.embeddings_bf16.size() != static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(cfg_.hidden_size)) {
      return LOOM_ERR_INTERNAL;
    }
    sp.grid_rows = geom.merged_h;
    sp.grid_cols = geom.merged_w;
    delta += std::max(sp.grid_rows, sp.grid_cols) - sp.num_tokens;
    new_spans.push_back(std::move(sp));
  }

  seq.vision_spans = std::move(new_spans);
  seq.mrope_position_delta = delta;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::validate_vision_chunk(const Qwen4SeqState& seq,
                                                  const int32_t* toks,
                                                  int32_t pos0,
                                                  int32_t T,
                                                  bool is_prefill,
                                                  bool emit_next) const {
  if (!seq.has_vision()) return LOOM_OK;
  const int32_t img_tok = cfg_.vision_cfg.image_token_id;
  const int32_t chunk_end = pos0 + T;
  if (!is_prefill) {
    for (const auto& sp : seq.vision_spans) {
      if (sp.token_offset + sp.num_tokens > pos0) return LOOM_ERR_INVALID_ARG;
    }
    return LOOM_OK;
  }
  if (T > 0 && !toks) return LOOM_ERR_INVALID_ARG;
  for (const auto& sp : seq.vision_spans) {
    if (emit_next && sp.token_offset + sp.num_tokens > chunk_end) return LOOM_ERR_INVALID_ARG;
  }
  /* Enforce exact 1-to-1 coverage: tokens inside declared vision spans MUST equal image_token_id,
   * and tokens outside declared spans MUST NOT equal image_token_id (spans are sorted & disjoint). */
  size_t si = 0;
  while (si < seq.vision_spans.size() &&
         seq.vision_spans[si].token_offset + seq.vision_spans[si].num_tokens <= pos0) {
    ++si;
  }
  for (int32_t i = 0; i < T; ++i) {
    const int32_t p = pos0 + i;
    while (si < seq.vision_spans.size() &&
           seq.vision_spans[si].token_offset + seq.vision_spans[si].num_tokens <= p) {
      ++si;
    }
    const bool in_span = (si < seq.vision_spans.size() && p >= seq.vision_spans[si].token_offset &&
                          p < seq.vision_spans[si].token_offset + seq.vision_spans[si].num_tokens);
    const bool is_img_tok = (toks[i] == img_tok);
    if (in_span != is_img_tok) return LOOM_ERR_INVALID_ARG;
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::inject_vision_embeddings(const Qwen4SeqState& seq,
                                                     int32_t pos0,
                                                     int32_t T,
                                                     int32_t hc_mult,
                                                     void* dst_ptr) {
  if (!seq.has_vision() || T <= 0) return LOOM_OK;
  if (!dst_ptr || hc_mult <= 0) return LOOM_ERR_INVALID_ARG;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t chunk_end = pos0 + T;
  for (const auto& sp : seq.vision_spans) {
    const int32_t sp_end = sp.token_offset + sp.num_tokens;
    const int32_t ov_beg = std::max(pos0, sp.token_offset);
    const int32_t ov_end = std::min(chunk_end, sp_end);
    if (ov_beg >= ov_end) continue;
    const size_t expected_elems = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(D);
    if (sp.embeddings_bf16.size() < expected_elems) return LOOM_ERR_INVALID_ARG;
    const int32_t ov_n = ov_end - ov_beg;
    const int32_t src_row = ov_beg - sp.token_offset;
    const int32_t dst_row = ov_beg - pos0;
    const size_t copy_bytes = static_cast<size_t>(ov_n) * static_cast<size_t>(D) * sizeof(uint16_t);
    const uint16_t* src_ptr = sp.embeddings_bf16.data() + static_cast<size_t>(src_row) * static_cast<size_t>(D);
    uint8_t* dst_h = static_cast<uint8_t*>(dst_ptr) +
                     static_cast<size_t>(dst_row) * static_cast<size_t>(hc_mult) * static_cast<size_t>(D) *
                         sizeof(uint16_t);
    if (hc_mult == 1) {
      if (loom_cuda_memcpy_h2d(stream_, dst_h, src_ptr, copy_bytes) != 0) return LOOM_ERR_CUDA;
    } else {
      if (loom_cuda_memcpy_h2d(stream_, scratch_.embed_tmp.ptr, src_ptr, copy_bytes) != 0 ||
          loom_cuda_broadcast_rows_ihc(stream_, scratch_.embed_tmp.ptr, ov_n, D, hc_mult, dst_h) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::upload_mrope_positions(const Qwen4SeqState& seq,
                                                   int32_t start_pos,
                                                   int32_t T,
                                                   int32_t pos_extra,
                                                   int32_t min_grp_cap,
                                                   const int32_t*& out_d_mrope) {
  LoomStatus mst = ensure_vision_mrope_scratch(T, std::max<int32_t>(1, min_grp_cap));
  if (mst != LOOM_OK) return mst;
  host_mrope_positions_.resize(static_cast<size_t>(T) * 3ULL);
  for (int32_t i = 0; i < T; ++i) {
    int32_t* dst3 = host_mrope_positions_.data() + static_cast<size_t>(i) * 3ULL;
    seq.mrope_pos_for(start_pos + i, dst3);
    if (pos_extra != 0) {
      dst3[0] += pos_extra;
      dst3[1] += pos_extra;
      dst3[2] += pos_extra;
    }
  }
  if (loom_cuda_memcpy_h2d(stream_, scratch_.mrope_positions.ptr, host_mrope_positions_.data(),
                           host_mrope_positions_.size() * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }
  out_d_mrope = static_cast<const int32_t*>(scratch_.mrope_positions.ptr);
  return LOOM_OK;
}

LoomModelCapabilities Qwen4FlashModel::capabilities() const {
  LoomModelCapabilities caps{};
  caps.num_layers = active_num_layers_;
  caps.hidden_size = cfg_.hidden_size;
  caps.vocab_size = cfg_.vocab_size;
  caps.max_context_len = std::min<uint32_t>(cfg_.max_position_embeddings, 1048576u);
  caps.max_active_seqs = max_active_seqs_;
  caps.kv_bytes_per_token_host = num_full_layers_ * cfg_.num_key_value_heads * cfg_.head_dim * (qsa_kv_fp8_ ? 2u : 4u);
  caps.has_engram = !cfg_.ple_layer_ids.empty();
  caps.num_engram_layers = static_cast<uint32_t>(cfg_.ple_layer_ids.size());
  caps.engram_n_hashes = cfg_.ple_num_heads();
  caps.drafter_kind = dflash2_.enabled ? LOOM_DRAFTER_DFLY2 : (mtp_.enabled ? LOOM_DRAFTER_MTP : LOOM_DRAFTER_NONE);
  caps.max_draft_k = (dflash2_.enabled || mtp_.enabled) ? Qwen4SeqState::kMaxDraftK : 0u;
  caps.supports_stream_mem_ops = true;
  return caps;
}

void Qwen4FlashModel::fill_telemetry(LoomTelemetrySnapshot& out) const {
  out.vram_used_bytes = vram_used_bytes_;
  out.host_pinned_bytes = host_pinned_bytes_ + host_reaper_pending_bytes_.load(std::memory_order_relaxed);
  if (experts_l1_cached_) {
    out.gpu_expert_hits = l1_hits_;
    out.gpu_expert_misses = l1_misses_;
    out.gpu_expert_cache_slots = l1_capacity_;
    out.gpu_expert_cache_used = l1_used_;
    out.gpu_expert_hit_rate =
        (l1_hits_ + l1_misses_ > 0)
            ? (static_cast<double>(l1_hits_) / static_cast<double>(l1_hits_ + l1_misses_))
            : 1.0;
    if (experts_l3_tiered_) {
      const auto& st = shuttle_.stats();
      out.l3_prefetch_hit_rate =
          (st.expert_l3_prefetches > 0)
              ? (static_cast<double>(st.expert_l3_prefetch_hits) / static_cast<double>(st.expert_l3_prefetches))
              : 1.0;
    } else {
      out.l3_prefetch_hit_rate = 1.0;
    }
  } else if (experts_l3_tiered_) {
    const auto& st = shuttle_.stats();
    const uint64_t hits = st.expert_l2_hits;
    const uint64_t misses = st.expert_l3_pageins;
    out.gpu_expert_hits = hits;
    out.gpu_expert_misses = misses;
    out.gpu_expert_cache_slots = st.experts_l2_capacity;
    out.gpu_expert_cache_used = st.experts_l2_used;
    out.gpu_expert_hit_rate =
        (hits + misses > 0) ? (static_cast<double>(hits) / static_cast<double>(hits + misses)) : 1.0;
    out.l3_prefetch_hit_rate =
        (st.expert_l3_prefetches > 0)
            ? (static_cast<double>(st.expert_l3_prefetch_hits) / static_cast<double>(st.expert_l3_prefetches))
            : 1.0;
  } else {
    out.gpu_expert_hit_rate = 1.0;
    out.l3_prefetch_hit_rate = 1.0;
  }
  out.measured_imc_gbps = shuttle_.hw().bw_l2_cpu_gbps;
  uint64_t pool_l2_used_bytes = 0;
  if (kv_pool_.ready()) {
    const auto kst = kv_pool_.stats();
    const uint64_t l1_pages = static_cast<uint64_t>(std::max<int32_t>(0, kst.active_l1_pages + kst.cached_l1_pages));
    const uint64_t l2_pages = static_cast<uint64_t>(std::max<int32_t>(0, kst.active_l2_pages + kst.cached_l2_pages));
    out.hisparse_kv_hit_rate =
        (l1_pages + l2_pages > 0) ? (static_cast<double>(l1_pages) / static_cast<double>(l1_pages + l2_pages)) : 1.0;
    const uint64_t kv_tok_b = static_cast<uint64_t>(cfg_.num_key_value_heads) * cfg_.head_dim * (qsa_kv_fp8_ ? 2ULL : 4ULL);
    const uint64_t sf_tok_b = qsa_kv_fp8_ ? (static_cast<uint64_t>(cfg_.num_key_value_heads) * (cfg_.head_dim / 32u) * 4ULL) : 0ULL;
    pool_l2_used_bytes = l2_pages * static_cast<uint64_t>(kv_pool_.page_size()) *
                         static_cast<uint64_t>(num_full_layers_) * (kv_tok_b + sf_tok_b);
  } else {
    out.hisparse_kv_hit_rate = 1.0;
  }
  out.engram_prefetch_ready_rate = 1.0;
  out.engram_prefetch_wait_us =
      (ple_pread_calls_ > 0) ? (ple_pread_total_us_ / static_cast<double>(ple_pread_calls_)) : 0.0;
  out.avg_draft_accept_len =
      (mtp_verify_steps_ > 0) ? (static_cast<double>(mtp_total_accepted_) / static_cast<double>(mtp_verify_steps_)) : 0.0;
  out.prefix_cache_hits = prefix_cache_hits_;
  out.prefix_cache_misses = prefix_cache_misses_;
  out.prefix_cache_tokens_saved = prefix_cache_tokens_saved_;
  out.prefix_cache_bytes_used = prefix_cache_used_bytes_;
  out.host_kv_used_bytes = prefix_cache_used_bytes_ + pool_l2_used_bytes;
}

std::unique_ptr<ILoomModel> create_qwen4_moe_model() {
  return std::make_unique<Qwen4FlashModel>();
}

}  // namespace loom
