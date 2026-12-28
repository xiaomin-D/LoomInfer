#include "vision/qwen4_vision_encoder.hpp"
#include "vision/vision_image_ops.hpp"

#include "runtime/gpu_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace loom::vision {

namespace {

bool shape_matches(const std::vector<int64_t>& actual,
                   const std::vector<int64_t>& expected_a,
                   const std::vector<int64_t>& expected_b = {}) {
  if (actual == expected_a) return true;
  if (!expected_b.empty() && actual == expected_b) return true;
  return false;
}

bool copy_bf16_or_f32_tensor(const blocks::SafetensorsLoader& loader,
                             const std::string& name,
                             const std::vector<int64_t>& expected_shape,
                             size_t expected_elems,
                             uint8_t* dst,
                             const std::vector<int64_t>& alt_shape = {}) {
  const auto* meta = loader.find_tensor(name);
  const void* ptr = loader.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Qwen4Vision] Missing required tensor: %s\n", name.c_str());
    return false;
  }
  if (!shape_matches(meta->shape, expected_shape, alt_shape)) {
    std::fprintf(stderr, "[Loom][Qwen4Vision] Tensor %s shape mismatch (rank=%zu)\n",
                 name.c_str(), meta->shape.size());
    return false;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    size_t copy_bytes = 0;
    if (!detail::checked_mul_size(expected_elems, sizeof(uint16_t), copy_bytes)) return false;
    if (meta->nbytes != static_cast<uint64_t>(copy_bytes)) {
      std::fprintf(stderr, "[Loom][Qwen4Vision] Tensor %s size mismatch: got %llu bytes, expected %zu bytes\n",
                   name.c_str(), static_cast<unsigned long long>(meta->nbytes), copy_bytes);
      return false;
    }
    std::memcpy(dst, ptr, copy_bytes);
    return true;
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    size_t src_bytes = 0;
    if (!detail::checked_mul_size(expected_elems, sizeof(float), src_bytes)) return false;
    if (meta->nbytes != static_cast<uint64_t>(src_bytes)) {
      std::fprintf(stderr, "[Loom][Qwen4Vision] Tensor %s F32 size mismatch: got %llu bytes, expected %zu bytes\n",
                   name.c_str(), static_cast<unsigned long long>(meta->nbytes), src_bytes);
      return false;
    }
    const auto* src_f = static_cast<const float*>(ptr);
    auto* dst_bf = reinterpret_cast<uint16_t*>(dst);
    for (size_t i = 0; i < expected_elems; ++i) {
      dst_bf[i] = runtime::f32_to_bf16_rn_host(src_f[i]);
    }
    return true;
  }
  std::fprintf(stderr, "[Loom][Qwen4Vision] Expected BF16/F32 tensor for %s (got %s)\n",
               name.c_str(), blocks::safetensor_dtype_name(meta->dtype));
  return false;
}

inline uint8_t* dev_off(void* base, size_t byte_off) {
  return static_cast<uint8_t*>(base) + byte_off;
}

}  // namespace

bool Qwen4VisionEncoder::validate_config(const Qwen4VisionConfig& cfg, std::string* err) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  if (cfg.hidden_size <= 0 || cfg.hidden_size > 16384) return fail("invalid hidden_size");
  if (cfg.intermediate_size <= 0 || cfg.intermediate_size > 65536) return fail("invalid intermediate_size");
  if (cfg.depth <= 0 || cfg.depth > 128) return fail("invalid depth");
  if (cfg.num_heads <= 0 || cfg.num_heads > 256 || (cfg.hidden_size % cfg.num_heads) != 0) {
    return fail("invalid num_heads");
  }
  const int32_t head_dim = cfg.hidden_size / cfg.num_heads;
  if (head_dim <= 0 || head_dim > 256 || (head_dim % 4) != 0) {
    return fail("unsupported head_dim (must be <= 256 and divisible by 4 for 2D RoPE)");
  }
  if (cfg.in_channels != 3) return fail("only 3-channel RGB vision inputs are supported");
  if (cfg.patch_size <= 0 || cfg.patch_size > 128) return fail("invalid patch_size");
  if (cfg.temporal_patch_size <= 0 || cfg.temporal_patch_size > 8) return fail("invalid temporal_patch_size");
  if (cfg.spatial_merge_size <= 0 || cfg.spatial_merge_size > 8) return fail("invalid spatial_merge_size");
  const int64_t factor = static_cast<int64_t>(cfg.patch_size) * static_cast<int64_t>(cfg.spatial_merge_size);
  if (factor <= 0 || factor > 1024) return fail("invalid patch*merge factor");
  const int32_t side = cfg.num_grid_per_side();
  if (side <= 0 || side > 256) return fail("num_position_embeddings must be a positive square <= 256^2");
  if (cfg.out_hidden_size <= 0 || cfg.out_hidden_size > 32768) return fail("invalid out_hidden_size");
  const int64_t merge_in = cfg.merge_in_dim_i64();
  if (merge_in <= 0 || merge_in > 65536) return fail("invalid spatial merge input dimension");
  if (cfg.min_pixels <= 0 || cfg.max_pixels < cfg.min_pixels || cfg.max_pixels > 16777216) {
    return fail("invalid min_pixels/max_pixels");
  }
  if (!std::isfinite(cfg.layer_norm_eps) || !(cfg.layer_norm_eps > 0.0f)) {
    return fail("layer_norm_eps must be finite and positive");
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(cfg.image_mean[c]) || !std::isfinite(cfg.image_std[c]) || !(cfg.image_std[c] > 0.0f)) {
      return fail("image_mean/image_std must be finite with positive image_std");
    }
  }
  if (cfg.has_deepstack) return fail("deepstack_visual_indexes is not supported");
  if (!cfg.hidden_act.empty() && cfg.hidden_act != "gelu_pytorch_tanh" && cfg.hidden_act != "gelu") {
    return fail("unsupported hidden_act (expected gelu_pytorch_tanh or gelu)");
  }
  return true;
}

bool Qwen4VisionEncoder::smart_resize(int32_t height,
                                      int32_t width,
                                      int32_t factor,
                                      int32_t min_pixels,
                                      int32_t max_pixels,
                                      int32_t& out_h,
                                      int32_t& out_w) {
  return detail::smart_resize_impl(height, width, factor, min_pixels, max_pixels, out_h, out_w);
}

bool Qwen4VisionEncoder::compute_image_geometry(uint32_t width,
                                                uint32_t height,
                                                const Qwen4VisionConfig& cfg,
                                                Qwen4VisionImageGeometry& out_geom) {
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
  const int64_t ntok = static_cast<int64_t>(out_geom.merged_h) * static_cast<int64_t>(out_geom.merged_w);
  if (ntok <= 0 || ntok > INT32_MAX) return false;
  out_geom.num_tokens = static_cast<int32_t>(ntok);
  return true;
}

bool Qwen4VisionEncoder::preprocess_rgb_to_patches_bf16(const uint8_t* rgb_bytes,
                                                        uint32_t width,
                                                        uint32_t height,
                                                        const Qwen4VisionConfig& cfg,
                                                        std::vector<uint16_t>& out_patches_bf16,
                                                        Qwen4VisionImageGeometry& out_geom) {
  if (!rgb_bytes || !validate_config(cfg)) return false;
  if (!compute_image_geometry(width, height, cfg, out_geom)) return false;

  const int32_t in_w = static_cast<int32_t>(width);
  const int32_t in_h = static_cast<int32_t>(height);
  const int32_t out_w = out_geom.resized_width;
  const int32_t out_h = out_geom.resized_height;
  const int32_t P = cfg.patch_size;
  const int32_t Tp = cfg.temporal_patch_size;
  const int32_t M = cfg.spatial_merge_size;

  std::vector<uint8_t> resized;
  detail::resize_rgb_bicubic_pillow(rgb_bytes, in_w, in_h, out_w, out_h, resized);

  const int32_t pp = P * P;
  const int32_t patch_in = 3 * Tp * pp;
  const size_t total_patches = static_cast<size_t>(out_geom.grid_h) * static_cast<size_t>(out_geom.grid_w);
  out_patches_bf16.resize(total_patches * static_cast<size_t>(patch_in));

  uint16_t lut_bf16[3][256];
  for (int c = 0; c < 3; ++c) {
    const float inv_std = 1.0f / cfg.image_std[c];
    for (int v = 0; v < 256; ++v) {
      const float norm_v = (static_cast<float>(v) * (1.0f / 255.0f) - cfg.image_mean[c]) * inv_std;
      lut_bf16[c][v] = runtime::f32_to_bf16_rn_host(norm_v);
    }
  }

  /* Patch rows ordered by (merged_h, merged_w, sy, sx); each patch vector laid out as (c, tp, py, px),
   * matching Qwen2VLImageProcessorFast and model.visual.patch_embed.proj.weight [D, 3, Tp, P, P]. */
  size_t row = 0;
  for (int32_t mh = 0; mh < out_geom.merged_h; ++mh) {
    for (int32_t mw = 0; mw < out_geom.merged_w; ++mw) {
      for (int32_t sy = 0; sy < M; ++sy) {
        const int32_t pr = mh * M + sy;
        for (int32_t sx = 0; sx < M; ++sx) {
          const int32_t pc = mw * M + sx;
          uint16_t* dst = out_patches_bf16.data() + row * static_cast<size_t>(patch_in);
          for (int32_t py = 0; py < P; ++py) {
            const uint8_t* img_row = resized.data() +
                                     (static_cast<size_t>(pr * P + py) * static_cast<size_t>(out_w) +
                                      static_cast<size_t>(pc * P)) *
                                         3ULL;
            for (int32_t px = 0; px < P; ++px) {
              const uint16_t r_bf = lut_bf16[0][img_row[px * 3 + 0]];
              const uint16_t g_bf = lut_bf16[1][img_row[px * 3 + 1]];
              const uint16_t b_bf = lut_bf16[2][img_row[px * 3 + 2]];
              const int32_t spatial_off = py * P + px;
              for (int32_t tp = 0; tp < Tp; ++tp) {
                dst[(0 * Tp + tp) * pp + spatial_off] = r_bf;
                dst[(1 * Tp + tp) * pp + spatial_off] = g_bf;
                dst[(2 * Tp + tp) * pp + spatial_off] = b_bf;
              }
            }
          }
          ++row;
        }
      }
    }
  }
  return true;
}

bool Qwen4VisionEncoder::build_rot_pos_emb_f32(const Qwen4VisionImageGeometry& geom,
                                               const Qwen4VisionConfig& cfg,
                                               std::vector<float>& out_cos_f32,
                                               std::vector<float>& out_sin_f32) {
  if (geom.grid_h <= 0 || geom.grid_w <= 0 || geom.merged_h <= 0 || geom.merged_w <= 0 ||
      cfg.spatial_merge_size <= 0 || cfg.hidden_size <= 0 ||
      cfg.num_heads <= 0 || (cfg.hidden_size % cfg.num_heads) != 0) {
    return false;
  }
  const int32_t M = cfg.spatial_merge_size;
  if (static_cast<int64_t>(geom.merged_h) * static_cast<int64_t>(M) != static_cast<int64_t>(geom.grid_h) ||
      static_cast<int64_t>(geom.merged_w) * static_cast<int64_t>(M) != static_cast<int64_t>(geom.grid_w)) {
    return false;
  }
  const int32_t head_dim = cfg.hidden_size / cfg.num_heads;
  if (head_dim <= 0 || (head_dim % 4) != 0) return false;
  const int32_t half_d = head_dim / 2;
  const int32_t quarter_d = head_dim / 4;
  size_t N = 0;
  size_t out_elems = 0;
  if (!detail::checked_mul_size(static_cast<size_t>(geom.grid_h), static_cast<size_t>(geom.grid_w), N) ||
      !detail::checked_mul_size(N, static_cast<size_t>(half_d), out_elems)) {
    return false;
  }

  std::vector<double> inv_freq(static_cast<size_t>(quarter_d));
  for (int32_t k = 0; k < quarter_d; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0 / std::pow(10000.0, (2.0 * static_cast<double>(k)) / static_cast<double>(half_d));
  }

  out_cos_f32.resize(out_elems);
  out_sin_f32.resize(out_elems);

  size_t row = 0;
  for (int32_t mh = 0; mh < geom.merged_h; ++mh) {
    for (int32_t mw = 0; mw < geom.merged_w; ++mw) {
      for (int32_t sy = 0; sy < M; ++sy) {
        const double pr = static_cast<double>(mh * M + sy);
        for (int32_t sx = 0; sx < M; ++sx) {
          const double pc = static_cast<double>(mw * M + sx);
          float* cos_row = out_cos_f32.data() + row * static_cast<size_t>(half_d);
          float* sin_row = out_sin_f32.data() + row * static_cast<size_t>(half_d);
          for (int32_t k = 0; k < quarter_d; ++k) {
            const double ah = pr * inv_freq[static_cast<size_t>(k)];
            const double aw = pc * inv_freq[static_cast<size_t>(k)];
            cos_row[k] = static_cast<float>(std::cos(ah));
            sin_row[k] = static_cast<float>(std::sin(ah));
            cos_row[quarter_d + k] = static_cast<float>(std::cos(aw));
            sin_row[quarter_d + k] = static_cast<float>(std::sin(aw));
          }
          ++row;
        }
      }
    }
  }
  return true;
}

uint64_t Qwen4VisionEncoder::estimate_host_weight_bytes(const Qwen4VisionConfig& cfg) {
  if (!validate_config(cfg)) return 0ULL;
  const uint64_t D = static_cast<uint64_t>(cfg.hidden_size);
  const uint64_t I = static_cast<uint64_t>(cfg.intermediate_size);
  const uint64_t patch_in = static_cast<uint64_t>(cfg.in_channels) *
                            static_cast<uint64_t>(cfg.temporal_patch_size) *
                            static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.patch_size);
  const uint64_t merge_in = static_cast<uint64_t>(cfg.merge_in_dim_i64());
  const uint64_t D_out = static_cast<uint64_t>(cfg.out_hidden_size);
  const uint64_t patch_elems = D * patch_in + D;
  const uint64_t pos_elems = static_cast<uint64_t>(cfg.num_position_embeddings) * D;
  /* Per block: norm1 (2D) + qkv (3D^2 + 3D) + proj (D^2 + D) + norm2 (2D) + fc1 (I*D + I) + fc2 (D*I + D) */
  const uint64_t block_elems = 4ULL * D * D + 2ULL * D * I + 9ULL * D + I;
  const uint64_t merger_elems = 2ULL * D + merge_in * merge_in + merge_in + D_out * merge_in + D_out;
  const uint64_t total_elems = patch_elems + pos_elems + static_cast<uint64_t>(cfg.depth) * block_elems + merger_elems;
  return total_elems * sizeof(uint16_t) + (32ULL << 20); /* +32 MiB alignment/overhead margin */
}

uint64_t Qwen4VisionEncoder::estimate_transient_vram_bytes(const Qwen4VisionImageGeometry& geom) const {
  const uint64_t N = static_cast<uint64_t>(std::max<int32_t>(1, geom.grid_h)) *
                     static_cast<uint64_t>(std::max<int32_t>(1, geom.grid_w));
  const uint64_t D = static_cast<uint64_t>(cfg_.hidden_size);
  const uint64_t I = static_cast<uint64_t>(cfg_.intermediate_size);
  const uint64_t Dh = (cfg_.num_heads > 0) ? (D / static_cast<uint64_t>(cfg_.num_heads)) : 72ULL;
  const uint64_t patch_in = static_cast<uint64_t>(cfg_.in_channels) *
                            static_cast<uint64_t>(cfg_.temporal_patch_size) *
                            static_cast<uint64_t>(cfg_.patch_size) *
                            static_cast<uint64_t>(cfg_.patch_size);
  const uint64_t M = static_cast<uint64_t>(std::max<int32_t>(1, geom.num_tokens));
  const uint64_t merge_in = static_cast<uint64_t>(cfg_.merge_in_dim_i64());
  const uint64_t D_out = static_cast<uint64_t>(cfg_.out_hidden_size);

  const uint64_t act_hidden = N * D * 2ULL;
  const uint64_t act_normed = N * D * 2ULL;
  const uint64_t act_work_a =
      std::max<uint64_t>({N * patch_in, 3ULL * N * D, N * I, M * merge_in}) * 2ULL;
  const uint64_t act_work_b =
      std::max<uint64_t>({3ULL * N * D, M * D_out}) * 2ULL;
  const uint64_t rot_bytes = 2ULL * N * (Dh / 2ULL) * sizeof(float);
  const uint64_t weight_stage = std::max<uint64_t>(
      {block_layout_.total_bytes, merger_layout_.total_bytes,
       pos_emb_table_.size() + patch_emb_w_.size() + patch_emb_b_.size()});
  return act_hidden + act_normed + act_work_a + act_work_b + rot_bytes + weight_stage + (16ULL << 20);
}

LoomStatus Qwen4VisionEncoder::load(const blocks::SafetensorsLoader& loader, const Qwen4VisionConfig& cfg) {
  reset();
  std::string cfg_err;
  if (!validate_config(cfg, &cfg_err)) {
    std::fprintf(stderr, "[Loom][Qwen4Vision] Unsupported/invalid vision config: %s\n", cfg_err.c_str());
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  cfg_ = cfg;

  const size_t D = static_cast<size_t>(cfg_.hidden_size);
  const size_t I = static_cast<size_t>(cfg_.intermediate_size);
  const size_t P = static_cast<size_t>(cfg_.patch_size);
  const size_t Tp = static_cast<size_t>(cfg_.temporal_patch_size);
  const size_t patch_in = static_cast<size_t>(cfg_.in_channels) * Tp * P * P;
  const size_t pos_rows = static_cast<size_t>(cfg_.num_position_embeddings);
  const size_t merge_in = static_cast<size_t>(cfg_.merge_in_dim_i64());
  const size_t D_out = static_cast<size_t>(cfg_.out_hidden_size);

  const int64_t Di = static_cast<int64_t>(D);
  const int64_t Ii = static_cast<int64_t>(I);
  const int64_t Pi = static_cast<int64_t>(P);
  const int64_t Tpi = static_cast<int64_t>(Tp);
  const int64_t MIi = static_cast<int64_t>(merge_in);
  const int64_t DOi = static_cast<int64_t>(D_out);

  /* 1. Patch & position embeddings. */
  patch_emb_w_.resize(D * patch_in * 2ULL);
  patch_emb_b_.resize(D * 2ULL);
  pos_emb_table_.resize(pos_rows * D * 2ULL);
  if (!copy_bf16_or_f32_tensor(loader, "model.visual.patch_embed.proj.weight",
                               {Di, 3, Tpi, Pi, Pi}, D * patch_in, patch_emb_w_.data(),
                               {Di, static_cast<int64_t>(patch_in)}) ||
      !copy_bf16_or_f32_tensor(loader, "model.visual.patch_embed.proj.bias",
                               {Di}, D, patch_emb_b_.data()) ||
      !copy_bf16_or_f32_tensor(loader, "model.visual.pos_embed.weight",
                               {static_cast<int64_t>(pos_rows), Di}, pos_rows * D, pos_emb_table_.data())) {
    reset();
    return LOOM_ERR_IO;
  }

  /* 2. Build 256B-aligned per-block packed host blobs (1 H2D per ViT layer during encode_image). */
  size_t off = 0;
  bool layout_ok = true;
  auto slot = [&](size_t elems) -> size_t {
    const size_t cur = off;
    size_t bytes = 0;
    size_t next = 0;
    if (!detail::checked_mul_size(elems, sizeof(uint16_t), bytes) ||
        !detail::checked_add_size(off, bytes, next) ||
        !detail::align256_checked(next, off)) {
      layout_ok = false;
      return 0;
    }
    return cur;
  };
  block_layout_.norm1_w = slot(D);
  block_layout_.norm1_b = slot(D);
  block_layout_.qkv_w = slot(3ULL * D * D);
  block_layout_.qkv_b = slot(3ULL * D);
  block_layout_.proj_w = slot(D * D);
  block_layout_.proj_b = slot(D);
  block_layout_.norm2_w = slot(D);
  block_layout_.norm2_b = slot(D);
  block_layout_.fc1_w = slot(I * D);
  block_layout_.fc1_b = slot(I);
  block_layout_.fc2_w = slot(D * I);
  block_layout_.fc2_b = slot(D);
  block_layout_.total_bytes = off;
  if (!layout_ok || block_layout_.total_bytes == 0) {
    reset();
    return LOOM_ERR_INVALID_ARG;
  }

  block_blobs_.resize(static_cast<size_t>(cfg_.depth));
  for (int32_t l = 0; l < cfg_.depth; ++l) {
    auto& blob = block_blobs_[static_cast<size_t>(l)];
    blob.assign(block_layout_.total_bytes, 0u);
    const std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
    const bool ok =
        copy_bf16_or_f32_tensor(loader, pfx + "norm1.weight", {Di}, D, blob.data() + block_layout_.norm1_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "norm1.bias", {Di}, D, blob.data() + block_layout_.norm1_b) &&
        copy_bf16_or_f32_tensor(loader, pfx + "attn.qkv.weight", {3 * Di, Di}, 3ULL * D * D,
                                blob.data() + block_layout_.qkv_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "attn.qkv.bias", {3 * Di}, 3ULL * D,
                                blob.data() + block_layout_.qkv_b) &&
        copy_bf16_or_f32_tensor(loader, pfx + "attn.proj.weight", {Di, Di}, D * D,
                                blob.data() + block_layout_.proj_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "attn.proj.bias", {Di}, D,
                                blob.data() + block_layout_.proj_b) &&
        copy_bf16_or_f32_tensor(loader, pfx + "norm2.weight", {Di}, D, blob.data() + block_layout_.norm2_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "norm2.bias", {Di}, D, blob.data() + block_layout_.norm2_b) &&
        copy_bf16_or_f32_tensor(loader, pfx + "mlp.linear_fc1.weight", {Ii, Di}, I * D,
                                blob.data() + block_layout_.fc1_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "mlp.linear_fc1.bias", {Ii}, I,
                                blob.data() + block_layout_.fc1_b) &&
        copy_bf16_or_f32_tensor(loader, pfx + "mlp.linear_fc2.weight", {Di, Ii}, D * I,
                                blob.data() + block_layout_.fc2_w) &&
        copy_bf16_or_f32_tensor(loader, pfx + "mlp.linear_fc2.bias", {Di}, D,
                                blob.data() + block_layout_.fc2_b);
    if (!ok) {
      reset();
      return LOOM_ERR_IO;
    }
  }

  /* 3. Spatial Patch Merger packed host blob (use_postshuffle_norm = false). */
  off = 0;
  merger_layout_.norm_w = slot(D);
  merger_layout_.norm_b = slot(D);
  merger_layout_.fc1_w = slot(merge_in * merge_in);
  merger_layout_.fc1_b = slot(merge_in);
  merger_layout_.fc2_w = slot(D_out * merge_in);
  merger_layout_.fc2_b = slot(D_out);
  merger_layout_.total_bytes = off;
  if (!layout_ok || merger_layout_.total_bytes == 0) {
    reset();
    return LOOM_ERR_INVALID_ARG;
  }

  merger_blob_.assign(merger_layout_.total_bytes, 0u);
  const bool mok =
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.norm.weight", {Di}, D,
                              merger_blob_.data() + merger_layout_.norm_w) &&
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.norm.bias", {Di}, D,
                              merger_blob_.data() + merger_layout_.norm_b) &&
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.linear_fc1.weight", {MIi, MIi}, merge_in * merge_in,
                              merger_blob_.data() + merger_layout_.fc1_w) &&
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.linear_fc1.bias", {MIi}, merge_in,
                              merger_blob_.data() + merger_layout_.fc1_b) &&
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.linear_fc2.weight", {DOi, MIi}, D_out * merge_in,
                              merger_blob_.data() + merger_layout_.fc2_w) &&
      copy_bf16_or_f32_tensor(loader, "model.visual.merger.linear_fc2.bias", {DOi}, D_out,
                              merger_blob_.data() + merger_layout_.fc2_b);
  if (!mok) {
    reset();
    return LOOM_ERR_IO;
  }

  host_weight_bytes_ = patch_emb_w_.size() + patch_emb_b_.size() + pos_emb_table_.size() +
                       static_cast<uint64_t>(block_blobs_.size()) * block_layout_.total_bytes +
                       merger_blob_.size();
  loaded_ = true;
  return LOOM_OK;
}

void Qwen4VisionEncoder::reset() {
  loaded_ = false;
  host_weight_bytes_ = 0;
  patch_emb_w_.clear();
  patch_emb_w_.shrink_to_fit();
  patch_emb_b_.clear();
  patch_emb_b_.shrink_to_fit();
  pos_emb_table_.clear();
  pos_emb_table_.shrink_to_fit();
  block_blobs_.clear();
  block_blobs_.shrink_to_fit();
  merger_blob_.clear();
  merger_blob_.shrink_to_fit();
}

LoomStatus Qwen4VisionEncoder::encode_image(void* stream,
                                            const uint8_t* rgb_bytes,
                                            uint32_t width,
                                            uint32_t height,
                                            const LoomExtQwen4Ops* qwen4_ops,
                                            std::vector<uint16_t>& out_embeds_bf16,
                                            Qwen4VisionImageGeometry& out_geom) const {
  if (!loaded_) return LOOM_ERR_UNSUPPORTED_MODEL;
  if (!rgb_bytes || !qwen4_ops || qwen4_ops->struct_size < LOOM_EXT_QWEN4_V2_VISION_SIZE ||
      !qwen4_ops->vit_add_pos_embed_qwen4_bf16 || !qwen4_ops->vit_layernorm_bf16 ||
      !qwen4_ops->vit_gelu_bf16 || !qwen4_ops->vit_qkv_split_rope2d_bf16 ||
      !qwen4_ops->vit_bidirectional_attn_bf16) {
    return LOOM_ERR_INVALID_ARG;
  }

  /* 1. CPU preprocess: smart_resize -> bicubic resize -> normalize -> (mh, mw, sy, sx) patchify + 2D RoPE table. */
  std::vector<uint16_t> h_patches;
  if (!preprocess_rgb_to_patches_bf16(rgb_bytes, width, height, cfg_, h_patches, out_geom)) {
    return LOOM_ERR_INVALID_ARG;
  }
  std::vector<float> h_cos, h_sin;
  if (!build_rot_pos_emb_f32(out_geom, cfg_, h_cos, h_sin)) {
    return LOOM_ERR_INVALID_ARG;
  }

  const int32_t N = out_geom.grid_h * out_geom.grid_w;
  const int32_t D = cfg_.hidden_size;
  const int32_t I = cfg_.intermediate_size;
  const int32_t H = cfg_.num_heads;
  const int32_t Dh = D / H;
  const int32_t patch_in = cfg_.in_channels * cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size;
  const int32_t M = out_geom.num_tokens;
  const int32_t merge_in = static_cast<int32_t>(cfg_.merge_in_dim_i64());
  const int32_t D_out = cfg_.out_hidden_size;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  const int32_t block_approx_tanh = (cfg_.hidden_act == "gelu") ? 0 : 1;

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
  runtime::DevBuf d_work_a;
  runtime::DevBuf d_work_b;
  runtime::DevBuf d_rot_cos;
  runtime::DevBuf d_rot_sin;
  StreamSyncOnExit sync_guard{stream};

  const size_t hidden_bytes = static_cast<size_t>(N) * static_cast<size_t>(D) * 2ULL;
  const size_t work_a_elems = std::max<size_t>(
      {static_cast<size_t>(N) * static_cast<size_t>(patch_in),
       3ULL * static_cast<size_t>(N) * static_cast<size_t>(D),
       static_cast<size_t>(N) * static_cast<size_t>(I),
       static_cast<size_t>(M) * static_cast<size_t>(merge_in)});
  const size_t work_b_elems = std::max<size_t>(
      {3ULL * static_cast<size_t>(N) * static_cast<size_t>(D),
       static_cast<size_t>(M) * static_cast<size_t>(D_out)});
  const size_t rot_bytes = h_cos.size() * sizeof(float);

  if (!d_hidden.alloc(hidden_bytes) ||
      !d_normed.alloc(hidden_bytes) ||
      !d_work_a.alloc(work_a_elems * 2ULL) ||
      !d_work_b.alloc(work_b_elems * 2ULL) ||
      !d_rot_cos.alloc(rot_bytes) ||
      !d_rot_sin.alloc(rot_bytes)) {
    return LOOM_ERR_OOM_VRAM;
  }

  /* 2. Patch Embedding + fast_pos_embed_interpolate + 2D RoPE upload (free embed GPU weights right after!). */
  {
    runtime::DevBuf d_patch_w, d_patch_b, d_pos_table;
    StreamSyncOnExit stage_sync{stream};
    if (!d_patch_w.alloc(patch_emb_w_.size()) ||
        !d_patch_b.alloc(patch_emb_b_.size()) ||
        !d_pos_table.alloc(pos_emb_table_.size())) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(stream, d_work_a.ptr, h_patches.data(), h_patches.size() * 2ULL) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_patch_w.ptr, patch_emb_w_.data(), patch_emb_w_.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_patch_b.ptr, patch_emb_b_.data(), patch_emb_b_.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_pos_table.ptr, pos_emb_table_.data(), pos_emb_table_.size()) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_rot_cos.ptr, h_cos.data(), rot_bytes) != 0 ||
        loom_cuda_memcpy_h2d(stream, d_rot_sin.ptr, h_sin.data(), rot_bytes) != 0 ||
        loom_cuda_gemm_bf16(stream, d_work_a.ptr, d_patch_w.ptr, d_patch_b.ptr,
                            N, D, patch_in, 1.0f, 0.0f, d_hidden.ptr) != 0 ||
        qwen4_ops->vit_add_pos_embed_qwen4_bf16(
            stream, d_hidden.ptr, d_pos_table.ptr, cfg_.num_grid_per_side(),
            out_geom.grid_h, out_geom.grid_w, cfg_.spatial_merge_size, D) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 3. 27 ViT Transformer Blocks — stream 1 packed block (~31 MiB) onto GPU at a time! */
  {
    runtime::DevBuf d_block;
    StreamSyncOnExit stage_sync{stream};
    if (!d_block.alloc(block_layout_.total_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
    void* d_q = d_work_b.ptr;
    void* d_k = dev_off(d_work_b.ptr, hidden_bytes);
    void* d_v = dev_off(d_work_b.ptr, 2ULL * hidden_bytes);

    for (int32_t l = 0; l < cfg_.depth; ++l) {
      const auto& blob = block_blobs_[static_cast<size_t>(l)];
      if (loom_cuda_memcpy_h2d(stream, d_block.ptr, blob.data(), blob.size()) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* Self-Attention block with 2D NeoX Vision RoPE */
      if (qwen4_ops->vit_layernorm_bf16(stream, d_hidden.ptr,
                                        dev_off(d_block.ptr, block_layout_.norm1_w),
                                        dev_off(d_block.ptr, block_layout_.norm1_b),
                                        N, D, cfg_.layer_norm_eps, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_block.ptr, block_layout_.qkv_w),
                              dev_off(d_block.ptr, block_layout_.qkv_b), N, 3 * D, D, 1.0f, 0.0f, d_work_a.ptr) != 0 ||
          qwen4_ops->vit_qkv_split_rope2d_bf16(stream, d_work_a.ptr,
                                               static_cast<const float*>(d_rot_cos.ptr),
                                               static_cast<const float*>(d_rot_sin.ptr),
                                               N, H, Dh, d_q, d_k, d_v) != 0 ||
          qwen4_ops->vit_bidirectional_attn_bf16(stream, d_q, d_k, d_v, N, H, Dh, attn_scale, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_block.ptr, block_layout_.proj_w),
                              dev_off(d_block.ptr, block_layout_.proj_b), N, D, D, 1.0f, 0.0f, d_work_a.ptr) != 0 ||
          loom_cuda_add_bf16(stream, d_hidden.ptr, d_work_a.ptr, static_cast<int64_t>(N) * D, d_hidden.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* MLP block (gelu_pytorch_tanh) */
      if (qwen4_ops->vit_layernorm_bf16(stream, d_hidden.ptr,
                                        dev_off(d_block.ptr, block_layout_.norm2_w),
                                        dev_off(d_block.ptr, block_layout_.norm2_b),
                                        N, D, cfg_.layer_norm_eps, d_normed.ptr) != 0 ||
          loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_block.ptr, block_layout_.fc1_w),
                              dev_off(d_block.ptr, block_layout_.fc1_b), N, I, D, 1.0f, 0.0f, d_work_a.ptr) != 0 ||
          qwen4_ops->vit_gelu_bf16(stream, d_work_a.ptr, static_cast<int64_t>(N) * I, block_approx_tanh) != 0 ||
          loom_cuda_gemm_bf16(stream, d_work_a.ptr, dev_off(d_block.ptr, block_layout_.fc2_w),
                              dev_off(d_block.ptr, block_layout_.fc2_b), N, D, I, 1.0f, 0.0f, d_normed.ptr) != 0 ||
          loom_cuda_add_bf16(stream, d_hidden.ptr, d_normed.ptr, static_cast<int64_t>(N) * D, d_hidden.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 4. Spatial Patch Merger: LayerNorm(D) -> zero-copy view [M, merge_in] -> fc1 -> exact GELU -> fc2 -> [M, D_out]. */
  {
    runtime::DevBuf d_merger;
    StreamSyncOnExit stage_sync{stream};
    if (!d_merger.alloc(merger_layout_.total_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(stream, d_merger.ptr, merger_blob_.data(), merger_blob_.size()) != 0 ||
        qwen4_ops->vit_layernorm_bf16(stream, d_hidden.ptr,
                                      dev_off(d_merger.ptr, merger_layout_.norm_w),
                                      dev_off(d_merger.ptr, merger_layout_.norm_b),
                                      N, D, cfg_.layer_norm_eps, d_normed.ptr) != 0 ||
        loom_cuda_gemm_bf16(stream, d_normed.ptr, dev_off(d_merger.ptr, merger_layout_.fc1_w),
                            dev_off(d_merger.ptr, merger_layout_.fc1_b),
                            M, merge_in, merge_in, 1.0f, 0.0f, d_work_a.ptr) != 0 ||
        qwen4_ops->vit_gelu_bf16(stream, d_work_a.ptr, static_cast<int64_t>(M) * merge_in, /*approx_tanh=*/0) != 0 ||
        loom_cuda_gemm_bf16(stream, d_work_a.ptr, dev_off(d_merger.ptr, merger_layout_.fc2_w),
                            dev_off(d_merger.ptr, merger_layout_.fc2_b),
                            M, D_out, merge_in, 1.0f, 0.0f, d_work_b.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    const size_t total_out_elems = static_cast<size_t>(M) * static_cast<size_t>(D_out);
    out_embeds_bf16.resize(total_out_elems);
    if (loom_cuda_memcpy_d2h(stream, out_embeds_bf16.data(), d_work_b.ptr, total_out_elems * 2ULL) != 0 ||
        loom_cuda_stream_sync(stream) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  return LOOM_OK;
}

}  // namespace loom::vision
