#ifndef LOOM_VISION_IMAGE_OPS_HPP
#define LOOM_VISION_IMAGE_OPS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace loom::vision::detail {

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
inline AxisWeights build_bicubic_axis_weights(int32_t in_len, int32_t out_len) {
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

/* Exact port of Qwen2VL / HYV4VL smart_resize() (round-half-to-even, max aspect ratio 200). */
inline bool smart_resize_impl(int32_t height,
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

/* Separable antialiased bicubic RGB8 resize with uint8 intermediate rounding & saturation
 * matching Pillow ImagingResample RGB8 preprocessing. */
inline void resize_rgb_bicubic_pillow(const uint8_t* rgb_bytes,
                                      int32_t in_w,
                                      int32_t in_h,
                                      int32_t out_w,
                                      int32_t out_h,
                                      std::vector<uint8_t>& out_resized) {
  out_resized.resize(static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3ULL);
  if (in_w == out_w && in_h == out_h) {
    std::memcpy(out_resized.data(), rgb_bytes, out_resized.size());
    return;
  }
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
    uint8_t* dst_row = out_resized.data() + static_cast<size_t>(oy) * static_cast<size_t>(out_w) * 3ULL;
    for (int32_t ox = 0; ox < out_w; ++ox) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int32_t k = 0; k < cnt; ++k) {
        const float wt = wptr[k];
        const uint8_t* src =
            tmp.data() + (static_cast<size_t>(y0 + k) * static_cast<size_t>(out_w) + ox) * 3ULL;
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

}  // namespace loom::vision::detail

#endif /* LOOM_VISION_IMAGE_OPS_HPP */
