#include "vision/hy4_vision_encoder.hpp"

#include "runtime/gpu_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace loom::vision {

namespace {

constexpr double kMaxAspectRatio = 200.0;

inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) {
  if (b > std::numeric_limits<size_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline bool align256_checked(size_t v, size_t& out) {
  if (v > std::numeric_limits<size_t>::max() - 255ULL) return false;
  out = (v + 255ULL) & ~255ULL;
  return true;
}

inline uint8_t clamp_round_u8_pillow(float v) {
  if (v <= 0.0f) return 0u;
  if (v >= 255.0f) return 255u;
  return static_cast<uint8_t>(std::floor(v + 0.5f));
}

/* Exact Python round() (round-half-to-even) independent of host FPU rounding mode. */
inline int64_t round_half_to_even(double x) {
  const double fl = std::floor(x);
  const double diff = x - fl;
  if (diff < 0.5) return static_cast<int64_t>(fl);
  if (diff > 0.5) return static_cast<int64_t>(fl) + 1;
  const int64_t i = static_cast<int64_t>(fl);
  return ((i & 1LL) == 0LL) ? i : (i + 1);
}

/* Keys bicubic filter kernel (a = -0.5), matching PILImageResampling.BICUBIC / torchvision. */
inline double bicubic_weight(double x) {
  x = std::fabs(x);
  if (x < 1.0) {
    return ((1.5 * x - 2.5) * x) * x + 1.0;
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

struct AxisWeights {
  int32_t out_len = 0;
  int32_t max_taps = 0;
  std::vector<int32_t> starts;
  std::vector<int32_t> counts;
  std::vector<float> weights; /* [out_len * max_taps] */
};

/* Antialiased separable bicubic filter matching Pillow ImagingResample / torchvision resize(..., antialias=True). */
AxisWeights build_bicubic_axis_weights(int32_t in_len, int32_t out_len) {
  AxisWeights aw{};
  aw.out_len = out_len;
  const double ratio = static_cast<double>(in_len) / static_cast<double>(out_len);
  const double filter_scale = (ratio > 1.0) ? ratio : 1.0;
  const double support = 2.0 * filter_scale;
  const double inv_scale = 1.0 / filter_scale;
  aw.max_taps = static_cast<int32_t>(std::ceil(support)) * 2 + 2;
  aw.starts.resize(static_cast<size_t>(out_len), 0);
  aw.counts.resize(static_cast<size_t>(out_len), 0);
  aw.weights.assign(static_cast<size_t>(out_len) * static_cast<size_t>(aw.max_taps), 0.0f);

  std::vector<double> tmp(static_cast<size_t>(aw.max_taps), 0.0);
  for (int32_t i = 0; i < out_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * ratio;
    int32_t xmin = static_cast<int32_t>(std::floor(center - support + 0.5));
    if (xmin < 0) xmin = 0;
    int32_t xmax = static_cast<int32_t>(std::floor(center + support + 0.5));
    if (xmax > in_len) xmax = in_len;
    if (xmax <= xmin) {
      xmin = std::clamp<int32_t>(static_cast<int32_t>(std::floor(center)), 0, in_len - 1);
      xmax = xmin + 1;
    }
    const int32_t count = xmax - xmin;
    double sum = 0.0;
    for (int32_t k = 0; k < count; ++k) {
      const double dist = (static_cast<double>(xmin + k) + 0.5 - center) * inv_scale;
      const double w = bicubic_weight(dist);
      tmp[static_cast<size_t>(k)] = w;
      sum += w;
    }
    aw.starts[static_cast<size_t>(i)] = xmin;
    aw.counts[static_cast<size_t>(i)] = count;
    float* dst = aw.weights.data() + static_cast<size_t>(i) * static_cast<size_t>(aw.max_taps);
    if (sum != 0.0) {
      const double inv_sum = 1.0 / sum;
      for (int32_t k = 0; k < count; ++k) {
        dst[k] = static_cast<float>(tmp[static_cast<size_t>(k)] * inv_sum);
      }
    } else {
      dst[0] = 1.0f;
      aw.counts[static_cast<size_t>(i)] = 1;
    }
  }
  return aw;
}

bool shape_matches(const std::vector<int64_t>& actual,
                   const std::vector<int64_t>& expected_a,
                   const std::vector<int64_t>& expected_b = {}) {
  if (actual == expected_a) return true;
  if (!expected_b.empty() && actual == expected_b) return true;
  return false;
}

bool copy_bf16_tensor(const blocks::SafetensorsLoader& loader,
                      const std::string& name,
                      const std::vector<int64_t>& expected_shape,
                      size_t expected_elems,
                      uint8_t* dst,
                      size_t skip_elems = 0,
                      const std::vector<int64_t>& alt_shape = {}) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Hy4Vision] Missing required tensor: %s\n", name.c_str());
    return false;
  }
  if (meta->dtype != blocks::SafetensorDType::kBF16) {
    std::fprintf(stderr, "[Loom][Hy4Vision] Expected BF16 tensor for %s (got %s)\n",
                 name.c_str(), blocks::safetensor_dtype_name(meta->dtype));
    return false;
  }
  if (!shape_matches(meta->shape, expected_shape, alt_shape)) {
    std::fprintf(stderr, "[Loom][Hy4Vision] Tensor %s shape mismatch (rank=%zu)\n",
                 name.c_str(), meta->shape.size());
    return false;
  }
  size_t total_elems = 0;
  size_t total_bytes = 0;
  size_t skip_bytes = 0;
  size_t copy_bytes = 0;
  if (!checked_add_size(expected_elems, skip_elems, total_elems) ||
      !checked_mul_size(total_elems, sizeof(uint16_t), total_bytes) ||
      !checked_mul_size(skip_elems, sizeof(uint16_t), skip_bytes) ||
      !checked_mul_size(expected_elems, sizeof(uint16_t), copy_bytes)) {
    return false;
  }
  if (meta->nbytes != static_cast<uint64_t>(total_bytes)) {
    std::fprintf(stderr, "[Loom][Hy4Vision] Tensor %s size mismatch: got %llu bytes, expected %zu bytes\n",
                 name.c_str(), static_cast<unsigned long long>(meta->nbytes), total_bytes);
    return false;
  }
  std::memcpy(dst, static_cast<const uint8_t*>(ptr) + skip_bytes, copy_bytes);
  return true;
}

inline uint8_t* dev_off(void* base, size_t byte_off) {
  return static_cast<uint8_t*>(base) + byte_off;
}

}  // namespace

bool Hy4VisionEncoder::validate_config(const Hy4VisionConfig& cfg, std::string* err) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  if (cfg.hidden_size <= 0 || cfg.hidden_size > 16384) return fail("invalid hidden_size");
  if (cfg.intermediate_size <= 0 || cfg.intermediate_size > 65536) return fail("invalid intermediate_size");
  if (cfg.num_hidden_layers <= 0 || cfg.num_hidden_layers > 128) return fail("invalid num_hidden_layers");
  if (cfg.num_attention_heads <= 0 || cfg.num_attention_heads > 256 ||
      (cfg.hidden_size % cfg.num_attention_heads) != 0) {
    return fail("invalid num_attention_heads");
  }
  const int32_t head_dim = cfg.hidden_size / cfg.num_attention_heads;
  if (head_dim <= 0 || head_dim > 256) return fail("unsupported head_dim (> 256)");
  if (cfg.num_channels != 3) return fail("only 3-channel RGB vision inputs are supported");
  if (cfg.patch_size <= 0 || cfg.patch_size > 128) return fail("invalid patch_size");
  if (cfg.spatial_merge_size <= 0 || cfg.spatial_merge_size > 8) return fail("invalid spatial_merge_size");
  const int64_t factor = static_cast<int64_t>(cfg.patch_size) * static_cast<int64_t>(cfg.spatial_merge_size);
  if (factor <= 0 || factor > 1024) return fail("invalid patch*merge factor");
  if (cfg.max_image_size <= 0 || cfg.max_image_size > 16384 || (cfg.max_image_size % cfg.patch_size) != 0) {
    return fail("invalid max_image_size");
  }
  if (cfg.out_hidden_size <= 0 || cfg.out_hidden_size > 32768) return fail("invalid out_hidden_size");
  const int64_t p_inter = cfg.effective_perceive_inter_i64();
  if (p_inter <= 0 || p_inter > 65536) return fail("invalid perceive_intermediate_size");
  if (cfg.min_pixels <= 0 || cfg.max_pixels < cfg.min_pixels || cfg.max_pixels > 16777216) {
    return fail("invalid min_pixels/max_pixels");
  }
  if (!std::isfinite(cfg.rms_norm_eps) || !(cfg.rms_norm_eps > 0.0f)) {
    return fail("rms_norm_eps must be finite and positive");
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(cfg.image_mean[c]) || !std::isfinite(cfg.image_std[c]) || !(cfg.image_std[c] > 0.0f)) {
      return fail("image_mean/image_std must be finite with positive image_std");
    }
  }
  if (cfg.projector_type != "rmsnorm_mlp_adapter") return fail("unsupported projector_type");
  if (cfg.use_2d_rope || cfg.cat_extra_token) return fail("use_2d_rope/cat_extra_token not supported");
  if (!cfg.hidden_act.empty() && cfg.hidden_act != "gelu") return fail("only exact gelu hidden_act is supported");
  if (!cfg.interpolate_mode.empty() && cfg.interpolate_mode != "bilinear") {
    return fail("only bilinear interpolate_mode is supported");
  }
  return true;
}

bool Hy4VisionEncoder::smart_resize(int32_t height,
                                    int32_t width,
                                    int32_t factor,
                                    int32_t min_pixels,
                                    int32_t max_pixels,
                                    int32_t& out_h,
                                    int32_t& out_w) {
  if (height <= 0 || width <= 0 || factor <= 0 || min_pixels <= 0 || max_pixels < min_pixels) {
    return false;
  }
  const double max_dim = static_cast<double>(std::max(height, width));
  const double min_dim = static_cast<double>(std::min(height, width));
  if (max_dim / min_dim > kMaxAspectRatio) {
    return false;
  }
  int64_t h = round_half_to_even(static_cast<double>(height) / static_cast<double>(factor)) * factor;
  int64_t w = round_half_to_even(static_cast<double>(width) / static_cast<double>(factor)) * factor;
  if (h * w > static_cast<int64_t>(max_pixels)) {
    const double scale = std::sqrt(
        (static_cast<double>(height) * static_cast<double>(width)) / static_cast<double>(max_pixels));
    h = std::max<int64_t>(
        factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / scale / factor)) * factor);
    w = std::max<int64_t>(
        factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / scale / factor)) * factor);
  } else if (h * w < static_cast<int64_t>(min_pixels)) {
    const double scale = std::sqrt(
        static_cast<double>(min_pixels) / (static_cast<double>(height) * static_cast<double>(width)));
    h = static_cast<int64_t>(std::ceil(static_cast<double>(height) * scale / factor)) * factor;
    w = static_cast<int64_t>(std::ceil(static_cast<double>(width) * scale / factor)) * factor;
  }
  h = std::max<int64_t>(h, factor);
  w = std::max<int64_t>(w, factor);
  if (h * w > static_cast<int64_t>(max_pixels) || h > INT32_MAX || w > INT32_MAX) {
    return false;
  }
  out_h = static_cast<int32_t>(h);
  out_w = static_cast<int32_t>(w);
  return true;
}

bool Hy4VisionEncoder::compute_image_geometry(uint32_t width,
                                              uint32_t height,
                                              const Hy4VisionConfig& cfg,
                                              Hy4VisionImageGeometry& out_geom) {
  if (width == 0 || height == 0 || width > static_cast<uint32_t>(INT32_MAX) ||
      height > static_cast<uint32_t>(INT32_MAX) || cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0) {
    return false;
  }
  const int64_t factor64 = static_cast<int64_t>(cfg.patch_size) * static_cast<int64_t>(cfg.spatial_merge_size);
  if (factor64 <= 0 || factor64 > INT32_MAX) return false;
  const int32_t factor = static_cast<int32_t>(factor64);
  int32_t rh = 0, rw = 0;
  if (!smart_resize(static_cast<int32_t>(height), static_cast<int32_t>(width), factor,
                    cfg.min_pixels, cfg.max_pixels, rh, rw)) {
    return false;
  }
  out_geom.resized_height = rh;
  out_geom.resized_width = rw;
  out_geom.grid_h = rh / cfg.patch_size;
  out_geom.grid_w = rw / cfg.patch_size;
  out_geom.merged_h = out_geom.grid_h / cfg.spatial_merge_size;
  out_geom.merged_w = out_geom.grid_w / cfg.spatial_merge_size;
  out_geom.token_rows = out_geom.merged_h;
  out_geom.token_cols = out_geom.merged_w + (cfg.use_image_newline_token ? 1 : 0);
  const int64_t ntok = static_cast<int64_t>(out_geom.token_rows) * static_cast<int64_t>(out_geom.token_cols);
  if (ntok <= 0 || ntok > INT32_MAX) return false;
  out_geom.num_tokens = static_cast<int32_t>(ntok);
  return true;
}

bool Hy4VisionEncoder::preprocess_rgb_to_patches_bf16(const uint8_t* rgb_bytes,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      const Hy4VisionConfig& cfg,
                                                      std::vector<uint16_t>& out_patches_bf16,
                                                      Hy4VisionImageGeometry& out_geom) {
  if (!rgb_bytes || !validate_config(cfg)) return false;
  if (!compute_image_geometry(width, height, cfg, out_geom)) return false;

  const int32_t in_w = static_cast<int32_t>(width);
  const int32_t in_h = static_cast<int32_t>(height);
  const int32_t out_w = out_geom.resized_width;
  const int32_t out_h = out_geom.resized_height;
  const int32_t P = cfg.patch_size;

  /* 1. Separable antialiased bicubic resize with uint8 intermediate rounding & saturation between
   *    horizontal and vertical passes, matching Pillow ImagingResample RGB8 preprocessing. */
  std::vector<uint8_t> resized(static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3ULL);
  if (in_w == out_w && in_h == out_h) {
    std::memcpy(resized.data(), rgb_bytes, resized.size());
  } else {
    const AxisWeights wx = build_bicubic_axis_weights(in_w, out_w);
    const AxisWeights wy = build_bicubic_axis_weights(in_h, out_h);

    std::vector<uint8_t> tmp(static_cast<size_t>(in_h) * static_cast<size_t>(out_w) * 3ULL);
    for (int32_t y = 0; y < in_h; ++y) {
      const uint8_t* src_row = rgb_bytes + static_cast<size_t>(y) * static_cast<size_t>(in_w) * 3ULL;
      uint8_t* dst_row = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3ULL;
      for (int32_t ox = 0; ox < out_w; ++ox) {
        const int32_t x0 = wx.starts[static_cast<size_t>(ox)];
        const int32_t cnt = wx.counts[static_cast<size_t>(ox)];
        const float* wptr = wx.weights.data() + static_cast<size_t>(ox) * static_cast<size_t>(wx.max_taps);
        float r = 0.0f, g = 0.0f, b = 0.0f;
        for (int32_t k = 0; k < cnt; ++k) {
          const float wt = wptr[k];
          const uint8_t* px = src_row + static_cast<size_t>(x0 + k) * 3ULL;
          r += wt * static_cast<float>(px[0]);
          g += wt * static_cast<float>(px[1]);
          b += wt * static_cast<float>(px[2]);
        }
        dst_row[static_cast<size_t>(ox) * 3ULL + 0] = clamp_round_u8_pillow(r);
        dst_row[static_cast<size_t>(ox) * 3ULL + 1] = clamp_round_u8_pillow(g);
        dst_row[static_cast<size_t>(ox) * 3ULL + 2] = clamp_round_u8_pillow(b);
      }
    }

    for (int32_t oy = 0; oy < out_h; ++oy) {
      const int32_t y0 = wy.starts[static_cast<size_t>(oy)];
      const int32_t cnt = wy.counts[static_cast<size_t>(oy)];
      const float* wptr = wy.weights.data() + static_cast<size_t>(oy) * static_cast<size_t>(wy.max_taps);
      uint8_t* dst_row = resized.data() + static_cast<size_t>(oy) * static_cast<size_t>(out_w) * 3ULL;
      for (int32_t ox = 0; ox < out_w; ++ox) {
        float r = 0.0f, g = 0.0f, b = 0.0f;
        for (int32_t k = 0; k < cnt; ++k) {
          const float wt = wptr[k];
          const uint8_t* src = tmp.data() + (static_cast<size_t>(y0 + k) * static_cast<size_t>(out_w) + ox) * 3ULL;
          r += wt * static_cast<float>(src[0]);
          g += wt * static_cast<float>(src[1]);
          b += wt * static_cast<float>(src[2]);
        }
        dst_row[static_cast<size_t>(ox) * 3ULL + 0] = clamp_round_u8_pillow(r);
        dst_row[static_cast<size_t>(ox) * 3ULL + 1] = clamp_round_u8_pillow(g);
        dst_row[static_cast<size_t>(ox) * 3ULL + 2] = clamp_round_u8_pillow(b);
      }
    }
  }

  /* 2. Rescale (1/255) + normalize + patchify into [grid_h * grid_w, 3 * P * P] BF16 in (c, py, px) order. */
  const int32_t gh = out_geom.grid_h;
  const int32_t gw = out_geom.grid_w;
  const int32_t pp = P * P;
  const int32_t patch_dim = 3 * pp;
  out_patches_bf16.resize(static_cast<size_t>(gh) * static_cast<size_t>(gw) * static_cast<size_t>(patch_dim));

  float lut[3][256];
  for (int c = 0; c < 3; ++c) {
    const float inv_std = 1.0f / cfg.image_std[c];
    for (int v = 0; v < 256; ++v) {
      lut[c][v] = (static_cast<float>(v) * (1.0f / 255.0f) - cfg.image_mean[c]) * inv_std;
    }
  }

  for (int32_t pr = 0; pr < gh; ++pr) {
    for (int32_t pc = 0; pc < gw; ++pc) {
      uint16_t* dst = out_patches_bf16.data() +
                      (static_cast<size_t>(pr) * static_cast<size_t>(gw) + pc) * static_cast<size_t>(patch_dim);
      for (int32_t py = 0; py < P; ++py) {
        const uint8_t* img_row = resized.data() +
                                 (static_cast<size_t>(pr * P + py) * static_cast<size_t>(out_w) +
                                  static_cast<size_t>(pc * P)) *
                                     3ULL;
        for (int32_t px = 0; px < P; ++px) {
          const int32_t spatial_off = py * P + px;
          dst[0 * pp + spatial_off] = runtime::f32_to_bf16_rn_host(lut[0][img_row[px * 3 + 0]]);
          dst[1 * pp + spatial_off] = runtime::f32_to_bf16_rn_host(lut[1][img_row[px * 3 + 1]]);
          dst[2 * pp + spatial_off] = runtime::f32_to_bf16_rn_host(lut[2][img_row[px * 3 + 2]]);
        }
      }
    }
  }
  return true;
}

uint64_t Hy4VisionEncoder::estimate_transient_vram_bytes(const Hy4VisionImageGeometry& geom) const {
  const uint64_t N = static_cast<uint64_t>(std::max<int32_t>(1, geom.grid_h)) *
                     static_cast<uint64_t>(std::max<int32_t>(1, geom.grid_w));
  const uint64_t D = static_cast<uint64_t>(cfg_.hidden_size);
  const uint64_t I = static_cast<uint64_t>(cfg_.intermediate_size);
  const uint64_t patch_in = static_cast<uint64_t>(cfg_.num_channels) *
                            static_cast<uint64_t>(cfg_.patch_size) *
                            static_cast<uint64_t>(cfg_.patch_size);
  const uint64_t M = static_cast<uint64_t>(std::max<int32_t>(1, geom.merged_h)) *
                     static_cast<uint64_t>(std::max<int32_t>(1, geom.merged_w));
  const uint64_t merge_in = D * static_cast<uint64_t>(cfg_.spatial_merge_size) *
                            static_cast<uint64_t>(cfg_.spatial_merge_size);
  const uint64_t P_inter = static_cast<uint64_t>(cfg_.effective_perceive_inter());
  const uint64_t D_out = static_cast<uint64_t>(cfg_.out_hidden_size);
  const uint64_t ntok = static_cast<uint64_t>(std::max<int32_t>(1, geom.num_tokens));

  const uint64_t act_hidden = N * D * 2ULL;
  const uint64_t act_normed = N * D * 2ULL;
  const uint64_t act_work =
      std::max<uint64_t>({N * patch_in, uint64_t{3} * N * D, N * I, M * std::max(merge_in, D_out)}) * 2ULL;
  const uint64_t act_extra = std::max<uint64_t>({M * P_inter, ntok * D_out}) * 2ULL;
  const uint64_t weight_stage = std::max<uint64_t>(
      {layer_layout_.total_bytes, perceive_layout_.total_bytes,
       pos_emb_table_.size() + patch_emb_w_.size() + patch_emb_b_.size()});
  return act_hidden + act_normed + act_work + act_extra + weight_stage + (16ULL << 20);
}

LoomStatus Hy4VisionEncoder::load(const blocks::SafetensorsLoader& loader, const Hy4VisionConfig& cfg) {
  reset();
  std::string cfg_err;
  if (!validate_config(cfg, &cfg_err)) {
    std::fprintf(stderr, "[Loom][Hy4Vision] Unsupported/invalid vision config: %s\n", cfg_err.c_str());
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  cfg_ = cfg;

  const size_t D = static_cast<size_t>(cfg_.hidden_size);
  const size_t I = static_cast<size_t>(cfg_.intermediate_size);
  const size_t P = static_cast<size_t>(cfg_.patch_size);
  const size_t patch_in = static_cast<size_t>(cfg_.num_channels) * P * P;
  const size_t pos_edge = static_cast<size_t>(cfg_.position_edge());
  const size_t pos_rows = pos_edge * pos_edge;
  const size_t merge = static_cast<size_t>(cfg_.spatial_merge_size);
  const size_t merge_in = D * merge * merge;
  const size_t P_inter = static_cast<size_t>(cfg_.effective_perceive_inter());
  const size_t D_out = static_cast<size_t>(cfg_.out_hidden_size);

  const int64_t Di = static_cast<int64_t>(D);
  const int64_t Ii = static_cast<int64_t>(I);
  const int64_t Pi = static_cast<int64_t>(P);
  const int64_t Mi = static_cast<int64_t>(merge);
  const int64_t PIi = static_cast<int64_t>(P_inter);
  const int64_t DOi = static_cast<int64_t>(D_out);

  /* 1. Patch & position embeddings (validate both exact shape and BF16 dtype/size). */
  patch_emb_w_.resize(D * patch_in * 2ULL);
  patch_emb_b_.resize(D * 2ULL);
  pos_emb_table_.resize(pos_rows * D * 2ULL);
  if (!copy_bf16_tensor(loader, "vit.embeddings.patch_embedding.weight",
                        {Di, 3, Pi, Pi}, D * patch_in, patch_emb_w_.data(), 0,
                        {Di, static_cast<int64_t>(patch_in)}) ||
      !copy_bf16_tensor(loader, "vit.embeddings.patch_embedding.bias",
                        {Di}, D, patch_emb_b_.data()) ||
      !copy_bf16_tensor(loader, "vit.embeddings.position_embedding.weight",
                        {static_cast<int64_t>(pos_rows + 1ULL), Di}, pos_rows * D,
                        pos_emb_table_.data(), /*skip_elems=*/D)) {
    reset();
    return LOOM_ERR_IO;
  }

  /* 2. Build 256B-aligned per-layer packed host blobs (1 H2D per ViT layer during encode_image). */
  size_t off = 0;
  bool layout_ok = true;
  auto slot = [&](size_t elems) -> size_t {
    const size_t cur = off;
    size_t bytes = 0;
    size_t next = 0;
    if (!checked_mul_size(elems, sizeof(uint16_t), bytes) ||
        !checked_add_size(off, bytes, next) ||
        !align256_checked(next, off)) {
      layout_ok = false;
      return 0;
    }
    return cur;
  };
  layer_layout_.in_ln_w = slot(D);
  layer_layout_.in_ln_b = slot(D);
  layer_layout_.q_w = slot(D * D);
  layer_layout_.q_b = slot(D);
  layer_layout_.k_w = slot(D * D);
  layer_layout_.k_b = slot(D);
  layer_layout_.v_w = slot(D * D);
  layer_layout_.v_b = slot(D);
  layer_layout_.o_w = slot(D * D);
  layer_layout_.o_b = slot(D);
  layer_layout_.post_ln_w = slot(D);
  layer_layout_.post_ln_b = slot(D);
  layer_layout_.fc1_w = slot(I * D);
  layer_layout_.fc1_b = slot(I);
  layer_layout_.fc2_w = slot(D * I);
  layer_layout_.fc2_b = slot(D);
  layer_layout_.total_bytes = off;
  if (!layout_ok || layer_layout_.total_bytes == 0) {
    reset();
    return LOOM_ERR_INVALID_ARG;
  }

  layer_blobs_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    auto& blob = layer_blobs_[static_cast<size_t>(l)];
    blob.assign(layer_layout_.total_bytes, 0u);
    const std::string pfx = "vit.layers." + std::to_string(l) + ".";
    const bool ok =
        copy_bf16_tensor(loader, pfx + "input_layernorm.weight", {Di}, D, blob.data() + layer_layout_.in_ln_w) &&
        copy_bf16_tensor(loader, pfx + "input_layernorm.bias", {Di}, D, blob.data() + layer_layout_.in_ln_b) &&
        copy_bf16_tensor(loader, pfx + "self_attn.q_proj.weight", {Di, Di}, D * D, blob.data() + layer_layout_.q_w) &&
        copy_bf16_tensor(loader, pfx + "self_attn.q_proj.bias", {Di}, D, blob.data() + layer_layout_.q_b) &&
        copy_bf16_tensor(loader, pfx + "self_attn.k_proj.weight", {Di, Di}, D * D, blob.data() + layer_layout_.k_w) &&
        copy_bf16_tensor(loader, pfx + "self_attn.k_proj.bias", {Di}, D, blob.data() + layer_layout_.k_b) &&
        copy_bf16_tensor(loader, pfx + "self_attn.v_proj.weight", {Di, Di}, D * D, blob.data() + layer_layout_.v_w) &&
        copy_bf16_tensor(loader, pfx + "self_attn.v_proj.bias", {Di}, D, blob.data() + layer_layout_.v_b) &&
        copy_bf16_tensor(loader, pfx + "self_attn.o_proj.weight", {Di, Di}, D * D, blob.data() + layer_layout_.o_w) &&
        copy_bf16_tensor(loader, pfx + "self_attn.o_proj.bias", {Di}, D, blob.data() + layer_layout_.o_b) &&
        copy_bf16_tensor(loader, pfx + "post_attention_layernorm.weight", {Di}, D,
                         blob.data() + layer_layout_.post_ln_w) &&
        copy_bf16_tensor(loader, pfx + "post_attention_layernorm.bias", {Di}, D,
                         blob.data() + layer_layout_.post_ln_b) &&
        copy_bf16_tensor(loader, pfx + "mlp.dense_h_to_4h.weight", {Ii, Di}, I * D,
                         blob.data() + layer_layout_.fc1_w) &&
        copy_bf16_tensor(loader, pfx + "mlp.dense_h_to_4h.bias", {Ii}, I, blob.data() + layer_layout_.fc1_b) &&
        copy_bf16_tensor(loader, pfx + "mlp.dense_4h_to_h.weight", {Di, Ii}, D * I,
                         blob.data() + layer_layout_.fc2_w) &&
        copy_bf16_tensor(loader, pfx + "mlp.dense_4h_to_h.bias", {Di}, D, blob.data() + layer_layout_.fc2_b);
    if (!ok) {
      reset();
      return LOOM_ERR_IO;
    }
  }

  /* 3. Perceive (rmsnorm_mlp_adapter) packed host blob */
  off = 0;
  perceive_layout_.norm_w = slot(D);
  perceive_layout_.proj0_w = slot(P_inter * merge_in);
  perceive_layout_.proj0_b = slot(P_inter);
  perceive_layout_.proj2_w = slot(D_out * P_inter);
  perceive_layout_.proj2_b = slot(D_out);
  perceive_layout_.image_newline = cfg_.use_image_newline_token ? slot(D_out) : 0;
  perceive_layout_.total_bytes = off;
  if (!layout_ok || perceive_layout_.total_bytes == 0) {
    reset();
    return LOOM_ERR_INVALID_ARG;
  }

  perceive_blob_.assign(perceive_layout_.total_bytes, 0u);
  const bool pok =
      copy_bf16_tensor(loader, "vit.perceive.norm.weight", {Di}, D, perceive_blob_.data() + perceive_layout_.norm_w) &&
      copy_bf16_tensor(loader, "vit.perceive.proj.0.weight",
                       {PIi, Di, Mi, Mi}, P_inter * merge_in,
                       perceive_blob_.data() + perceive_layout_.proj0_w, 0,
                       {PIi, static_cast<int64_t>(merge_in)}) &&
      copy_bf16_tensor(loader, "vit.perceive.proj.0.bias", {PIi}, P_inter,
                       perceive_blob_.data() + perceive_layout_.proj0_b) &&
      copy_bf16_tensor(loader, "vit.perceive.proj.2.weight",
                       {DOi, PIi, 1, 1}, D_out * P_inter,
                       perceive_blob_.data() + perceive_layout_.proj2_w, 0,
                       {DOi, PIi}) &&
      copy_bf16_tensor(loader, "vit.perceive.proj.2.bias", {DOi}, D_out,
                       perceive_blob_.data() + perceive_layout_.proj2_b) &&
      (!cfg_.use_image_newline_token ||
       copy_bf16_tensor(loader, "vit.perceive.image_newline", {DOi}, D_out,
                        perceive_blob_.data() + perceive_layout_.image_newline));
  if (!pok) {
    reset();
    return LOOM_ERR_IO;
  }

  host_weight_bytes_ = patch_emb_w_.size() + patch_emb_b_.size() + pos_emb_table_.size() +
                       static_cast<uint64_t>(layer_blobs_.size()) * layer_layout_.total_bytes +
                       perceive_blob_.size();
  loaded_ = true;
  return LOOM_OK;
}

void Hy4VisionEncoder::reset() {
  loaded_ = false;
  host_weight_bytes_ = 0;
  patch_emb_w_.clear();
  patch_emb_w_.shrink_to_fit();
  patch_emb_b_.clear();
  patch_emb_b_.shrink_to_fit();
  pos_emb_table_.clear();
  pos_emb_table_.shrink_to_fit();
  layer_blobs_.clear();
  layer_blobs_.shrink_to_fit();
  perceive_blob_.clear();
  perceive_blob_.shrink_to_fit();
}

LoomStatus Hy4VisionEncoder::encode_image(void* stream,
                                          const uint8_t* rgb_bytes,
                                          uint32_t width,
                                          uint32_t height,
                                          const LoomExtHy4Ops* hy4_ops,
                                          std::vector<uint16_t>& out_embeds_bf16,
                                          Hy4VisionImageGeometry& out_geom) const {
  if (!loaded_) return LOOM_ERR_UNSUPPORTED_MODEL;
  if (!rgb_bytes || !hy4_ops || hy4_ops->struct_size < LOOM_EXT_HY4_V2_VISION_SIZE ||
      !hy4_ops->vit_add_pos_embed_bilinear_bf16 || !hy4_ops->vit_layernorm_bf16 ||
      !hy4_ops->vit_gelu_exact_bf16 || !hy4_ops->vit_bidirectional_attn_bf16 ||
      !hy4_ops->vit_patch_merge_2x2_bf16 || !hy4_ops->vit_append_image_newline_bf16) {
    return LOOM_ERR_INVALID_ARG;
  }

  /* 1. CPU preprocess: smart_resize -> bicubic resize -> normalize -> patchify BF16 */
  std::vector<uint16_t> h_patches;
  if (!preprocess_rgb_to_patches_bf16(rgb_bytes, width, height, cfg_, h_patches, out_geom)) {
    return LOOM_ERR_INVALID_ARG;
  }

  const int32_t N = out_geom.grid_h * out_geom.grid_w;
  const int32_t D = cfg_.hidden_size;
  const int32_t I = cfg_.intermediate_size;
  const int32_t H = cfg_.num_attention_heads;
  const int32_t Dh = D / H;
  const int32_t patch_in = cfg_.num_channels * cfg_.patch_size * cfg_.patch_size;
  const int32_t M = out_geom.merged_h * out_geom.merged_w;
  const int32_t merge_in = D * cfg_.spatial_merge_size * cfg_.spatial_merge_size;
  const int32_t P_inter = cfg_.effective_perceive_inter();
  const int32_t D_out = cfg_.out_hidden_size;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

  /* Sync before freeing transient GPU buffers on ANY exit path (success or error). */
  struct StreamSyncOnExit {
    void* stream = nullptr;
    ~StreamSyncOnExit() {
      if (stream) (void)loom_cuda_stream_sync(stream);
      else (void)loom_cuda_device_sync();
    }
  };

  /* All DevBufs are local RAII objects -> 0 B permanent VRAM retention! */
  runtime::DevBuf d_hidden;
  runtime::DevBuf d_normed;
  runtime::DevBuf d_work;
  StreamSyncOnExit sync_guard{stream};

  const size_t hidden_bytes = static_cast<size_t>(N) * static_cast<size_t>(D) * 2ULL;
  const size_t work_elems = std::max<size_t>(
      {static_cast<size_t>(N) * static_cast<size_t>(patch_in),
       3ULL * static_cast<size_t>(N) * static_cast<size_t>(D),
       static_cast<size_t>(N) * static_cast<size_t>(I),
       static_cast<size_t>(M) * static_cast<size_t>(std::max(merge_in, D_out))});
  if (!d_hidden.alloc(hidden_bytes) ||
      !d_normed.alloc(hidden_bytes) ||
      !d_work.alloc(work_elems * 2ULL)) {
    return LOOM_ERR_OOM_VRAM;
  }

  /* 2. Patch Embedding + Bilinear Position Embedding (free embed GPU weights right after!) */
  {
    runtime::DevBuf d_patch_w, d_patch_b, d_pos_table;
    StreamSyncOnExit stage_sync{stream};
    if (!d_patch_w.alloc(patch_emb_w_.size()) ||
        !d_patch_b.alloc(patch_emb_b_.size()) ||
        !d_pos_table.alloc(pos_emb_table_.size())) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(stream, d_work.ptr, h_patches.data(), h_patches.size() * 2ULL) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_patch_w.ptr, patch_emb_w_.data(), patch_emb_w_.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_patch_b.ptr, patch_emb_b_.data(), patch_emb_b_.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_pos_table.ptr, pos_emb_table_.data(), pos_emb_table_.size()) != 0 ||
        loom_cuda_gemm_bf16(stream, d_work.ptr, d_patch_w.ptr, d_patch_b.ptr,
                            N, D, patch_in, 1.0f, 0.0f, d_hidden.ptr) != 0 ||
        hy4_ops->vit_add_pos_embed_bilinear_bf16(
            stream, d_hidden.ptr, d_pos_table.ptr, cfg_.position_edge(),
            out_geom.grid_h, out_geom.grid_w, D) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 3. 27 ViT Transformer Blocks — stream 1 packed layer (~30.5 MiB) onto GPU at a time! */
  {
    runtime::DevBuf d_layer;
    StreamSyncOnExit stage_sync{stream};
    if (!d_layer.alloc(layer_layout_.total_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
    void* d_q = d_work.ptr;
    void* d_k = dev_off(d_work.ptr, hidden_bytes);
    void* d_v = dev_off(d_work.ptr, 2ULL * hidden_bytes);

    for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
      const auto& blob = layer_blobs_[static_cast<size_t>(l)];
      if (loom_cuda_memcpy_h2d(stream, d_layer.ptr, blob.data(), blob.size()) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* Self-Attention block */
      if (hy4_ops->vit_layernorm_bf16(stream, d_hidden.ptr,
                                      dev_off(d_layer.ptr, layer_layout_.in_ln_w),
                                      dev_off(d_layer.ptr, layer_layout_.in_ln_b),
                                      N, D, cfg_.rms_norm_eps, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_layer.ptr, layer_layout_.q_w),
                              dev_off(d_layer.ptr, layer_layout_.q_b), N, D, D, 1.0f, 0.0f, d_q) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_layer.ptr, layer_layout_.k_w),
                              dev_off(d_layer.ptr, layer_layout_.k_b), N, D, D, 1.0f, 0.0f, d_k) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_layer.ptr, layer_layout_.v_w),
                              dev_off(d_layer.ptr, layer_layout_.v_b), N, D, D, 1.0f, 0.0f, d_v) != 0 ||
          hy4_ops->vit_bidirectional_attn_bf16(stream, d_q, d_k, d_v, N, H, Dh, attn_scale, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_layer.ptr, layer_layout_.o_w),
                              dev_off(d_layer.ptr, layer_layout_.o_b), N, D, D, 1.0f, 0.0f, d_q) != 0 ||
          loom_cuda_add_bf16(stream, d_hidden.ptr, d_q, static_cast<int64_t>(N) * D, d_hidden.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* MLP block (exact erf GELU) */
      if (hy4_ops->vit_layernorm_bf16(stream, d_hidden.ptr,
                                      dev_off(d_layer.ptr, layer_layout_.post_ln_w),
                                      dev_off(d_layer.ptr, layer_layout_.post_ln_b),
                                      N, D, cfg_.rms_norm_eps, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_layer.ptr, layer_layout_.fc1_w),
                              dev_off(d_layer.ptr, layer_layout_.fc1_b), N, I, D, 1.0f, 0.0f, d_work.ptr) != 0 ||
          hy4_ops->vit_gelu_exact_bf16(stream, d_work.ptr, static_cast<int64_t>(N) * I) != 0 ||
          loom_cuda_gemm_bf16(stream, d_work.ptr, dev_off(d_layer.ptr, layer_layout_.fc2_w),
                              dev_off(d_layer.ptr, layer_layout_.fc2_b), N, D, I, 1.0f, 0.0f, d_normed.ptr) != 0 ||
          loom_cuda_add_bf16(stream, d_hidden.ptr, d_normed.ptr, static_cast<int64_t>(N) * D, d_hidden.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 4. Perceive Patch Merger (RMSNorm -> 2x2 merge -> Conv2d(4608) -> GELU -> Conv2d(3072) -> image_newline) */
  {
    runtime::DevBuf d_perceive, d_out;
    StreamSyncOnExit stage_sync{stream};
    const size_t out_elems = std::max<size_t>(
        static_cast<size_t>(M) * static_cast<size_t>(P_inter),
        static_cast<size_t>(out_geom.num_tokens) * static_cast<size_t>(D_out));
    if (!d_perceive.alloc(perceive_layout_.total_bytes) ||
        !d_out.alloc(out_elems * 2ULL)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(stream, d_perceive.ptr, perceive_blob_.data(), perceive_blob_.size()) != 0 ||
        loom_cuda_rmsnorm_bf16(stream, d_hidden.ptr, dev_off(d_perceive.ptr, perceive_layout_.norm_w),
                               N, D, cfg_.rms_norm_eps, d_normed.ptr) != 0 ||
        hy4_ops->vit_patch_merge_2x2_bf16(stream, d_normed.ptr, out_geom.grid_h, out_geom.grid_w,
                                          D, cfg_.spatial_merge_size, d_work.ptr) != 0 ||
        loom_cuda_gemm_bf16(stream, d_work.ptr, dev_off(d_perceive.ptr, perceive_layout_.proj0_w),
                            dev_off(d_perceive.ptr, perceive_layout_.proj0_b),
                            M, P_inter, merge_in, 1.0f, 0.0f, d_out.ptr) != 0 ||
        hy4_ops->vit_gelu_exact_bf16(stream, d_out.ptr, static_cast<int64_t>(M) * P_inter) != 0 ||
        loom_cuda_gemm_bf16(stream, d_out.ptr, dev_off(d_perceive.ptr, perceive_layout_.proj2_w),
                            dev_off(d_perceive.ptr, perceive_layout_.proj2_b),
                            M, D_out, P_inter, 1.0f, 0.0f, d_work.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    const void* final_dev = d_work.ptr;
    if (cfg_.use_image_newline_token) {
      if (hy4_ops->vit_append_image_newline_bf16(
              stream, d_work.ptr, dev_off(d_perceive.ptr, perceive_layout_.image_newline),
              out_geom.merged_h, out_geom.merged_w, D_out, d_out.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
      final_dev = d_out.ptr;
    }

    const size_t total_out_elems = static_cast<size_t>(out_geom.num_tokens) * static_cast<size_t>(D_out);
    out_embeds_bf16.resize(total_out_elems);
    if (loom_cuda_memcpy_d2h(stream, out_embeds_bf16.data(), final_dev, total_out_elems * 2ULL) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  return LOOM_OK;
}

}  // namespace loom::vision
