#ifndef LOOM_VISION_HY4_VISION_ENCODER_HPP
#define LOOM_VISION_HY4_VISION_ENCODER_HPP

#include "loader/safetensors_loader.hpp"
#include "loom.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace loom::vision {

struct Hy4VisionConfig {
  int32_t hidden_size = 1152;
  int32_t intermediate_size = 4304;
  int32_t num_hidden_layers = 27;
  int32_t num_attention_heads = 16;
  int32_t num_channels = 3;
  int32_t patch_size = 16;
  int32_t spatial_merge_size = 2;
  int32_t out_hidden_size = 3072;
  int32_t perceive_intermediate_size = 0; /* 0 -> hidden_size * spatial_merge_size^2 */
  int32_t max_image_size = 2048;          /* position_edge = max_image_size / patch_size */
  int32_t min_pixels = 4096;
  int32_t max_pixels = 4194304;
  float rms_norm_eps = 1e-5f;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  bool use_image_newline_token = true;
  bool use_2d_rope = false;
  bool cat_extra_token = false;
  std::string projector_type = "rmsnorm_mlp_adapter";
  std::string hidden_act = "gelu";
  std::string interpolate_mode = "bilinear";

  int32_t image_start_token_id = 120118;
  int32_t image_end_token_id = 120119;
  int32_t image_token_id = 120120;
  int32_t image_newline_token_id = 120121;
  int32_t video_start_token_id = 120122;
  int32_t video_end_token_id = 120123;
  int32_t video_token_id = 120124;

  int64_t effective_perceive_inter_i64() const {
    if (perceive_intermediate_size > 0) return static_cast<int64_t>(perceive_intermediate_size);
    if (hidden_size <= 0 || spatial_merge_size <= 0) return 0;
    return static_cast<int64_t>(hidden_size) * static_cast<int64_t>(spatial_merge_size) *
           static_cast<int64_t>(spatial_merge_size);
  }
  int32_t effective_perceive_inter() const {
    const int64_t v = effective_perceive_inter_i64();
    return (v > 0 && v <= INT32_MAX) ? static_cast<int32_t>(v) : 0;
  }
  int32_t position_edge() const {
    return (patch_size > 0 && max_image_size > 0) ? (max_image_size / patch_size) : 0;
  }
};

struct Hy4VisionImageGeometry {
  int32_t resized_height = 0;
  int32_t resized_width = 0;
  int32_t grid_h = 0;      /* resized_height / patch_size */
  int32_t grid_w = 0;      /* resized_width / patch_size */
  int32_t merged_h = 0;    /* grid_h / spatial_merge_size */
  int32_t merged_w = 0;    /* grid_w / spatial_merge_size */
  int32_t token_rows = 0;  /* merged_h */
  int32_t token_cols = 0;  /* merged_w + (use_image_newline_token ? 1 : 0) */
  int32_t num_tokens = 0;  /* token_rows * token_cols */
};

/*
 * Native Hy4 / Hy4.1-Flash SigLIP2-So400m Vision Tower + RMSNorm-MLP Patch Merger.
 *
 * Pure C++20 with ZERO GPU SDK headers and ZERO permanent VRAM retention:
 *   - All 441 BF16 `vit.*` tensors (~0.87 GiB) live in pageable Host RAM.
 *   - `encode_image()` streams 1 ViT layer (~30.5 MiB) onto GPU at a time and frees
 *     100% of transient GPU scratch before returning.
 */
class Hy4VisionEncoder {
 public:
  Hy4VisionEncoder() = default;
  ~Hy4VisionEncoder() = default;

  Hy4VisionEncoder(const Hy4VisionEncoder&) = delete;
  Hy4VisionEncoder& operator=(const Hy4VisionEncoder&) = delete;

  /* Validate all vision configuration dimensions, numerical parameters, and supported modes. */
  static bool validate_config(const Hy4VisionConfig& cfg, std::string* err = nullptr);

  /* Exact port of HYV4VLImageProcessor smart_resize() (round-half-to-even, max aspect ratio 200). */
  static bool smart_resize(int32_t height,
                           int32_t width,
                           int32_t factor,
                           int32_t min_pixels,
                           int32_t max_pixels,
                           int32_t& out_h,
                           int32_t& out_w);

  static bool compute_image_geometry(uint32_t width,
                                     uint32_t height,
                                     const Hy4VisionConfig& cfg,
                                     Hy4VisionImageGeometry& out_geom);

  /* CPU RGB8 -> antialias bicubic resize -> rescale/normalize -> BF16 [grid_h*grid_w, 3*P*P]. */
  static bool preprocess_rgb_to_patches_bf16(const uint8_t* rgb_bytes,
                                             uint32_t width,
                                             uint32_t height,
                                             const Hy4VisionConfig& cfg,
                                             std::vector<uint16_t>& out_patches_bf16,
                                             Hy4VisionImageGeometry& out_geom);

  /* Estimate peak transient GPU scratch bytes needed by encode_image() for this image size. */
  uint64_t estimate_transient_vram_bytes(const Hy4VisionImageGeometry& geom) const;

  /* Validate and copy all 441 BF16 `vit.*` tensors into Host RAM (0 B permanent VRAM). */
  LoomStatus load(const blocks::SafetensorsLoader& loader, const Hy4VisionConfig& cfg);
  void reset();

  /* Run patch_embed + 27-layer ViT (layer-streamed) + perceive merger -> BF16 [num_tokens, out_hidden_size]. */
  LoomStatus encode_image(void* stream,
                          const uint8_t* rgb_bytes,
                          uint32_t width,
                          uint32_t height,
                          const LoomExtHy4Ops* hy4_ops,
                          std::vector<uint16_t>& out_embeds_bf16,
                          Hy4VisionImageGeometry& out_geom) const;

  bool loaded() const { return loaded_; }
  const Hy4VisionConfig& config() const { return cfg_; }
  uint64_t host_weight_bytes() const { return host_weight_bytes_; }

 private:
  struct LayerLayout {
    size_t in_ln_w = 0;
    size_t in_ln_b = 0;
    size_t q_w = 0;
    size_t q_b = 0;
    size_t k_w = 0;
    size_t k_b = 0;
    size_t v_w = 0;
    size_t v_b = 0;
    size_t o_w = 0;
    size_t o_b = 0;
    size_t post_ln_w = 0;
    size_t post_ln_b = 0;
    size_t fc1_w = 0;
    size_t fc1_b = 0;
    size_t fc2_w = 0;
    size_t fc2_b = 0;
    size_t total_bytes = 0;
  };

  struct PerceiveLayout {
    size_t norm_w = 0;
    size_t proj0_w = 0;
    size_t proj0_b = 0;
    size_t proj2_w = 0;
    size_t proj2_b = 0;
    size_t image_newline = 0;
    size_t total_bytes = 0;
  };

  bool loaded_ = false;
  Hy4VisionConfig cfg_{};
  uint64_t host_weight_bytes_ = 0;

  std::vector<uint8_t> patch_emb_w_;   /* BF16 [D, 3*P*P] */
  std::vector<uint8_t> patch_emb_b_;   /* BF16 [D] */
  std::vector<uint8_t> pos_emb_table_; /* BF16 [pos_edge*pos_edge, D] (row 0 stripped) */

  LayerLayout layer_layout_{};
  std::vector<std::vector<uint8_t>> layer_blobs_;

  PerceiveLayout perceive_layout_{};
  std::vector<uint8_t> perceive_blob_;
};

}  // namespace loom::vision

#endif /* LOOM_VISION_HY4_VISION_ENCODER_HPP */
