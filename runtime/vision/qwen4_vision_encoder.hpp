#ifndef LOOM_VISION_QWEN4_VISION_ENCODER_HPP
#define LOOM_VISION_QWEN4_VISION_ENCODER_HPP

#include "loader/safetensors_loader.hpp"
#include "loom.h"
#include "loom_device_ops.h"
#include "loom_ext_qwen4.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace loom::vision {

struct Qwen4VisionConfig {
  int32_t hidden_size = 1152;
  int32_t intermediate_size = 4304;
  int32_t depth = 27;
  int32_t num_heads = 16;
  int32_t in_channels = 3;
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;
  int32_t spatial_merge_size = 2;
  int32_t num_position_embeddings = 2304; /* 48 * 48 */
  int32_t out_hidden_size = 2048;
  int32_t min_pixels = 65536;
  int32_t max_pixels = 4194304;
  float layer_norm_eps = 1e-6f;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  std::string hidden_act = "gelu_pytorch_tanh";
  bool has_deepstack = false;

  int32_t vision_start_token_id = -1;
  int32_t vision_end_token_id = -1;
  int32_t image_token_id = -1;

  int32_t num_grid_per_side() const {
    if (num_position_embeddings <= 0) return 0;
    const int32_t s = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(num_position_embeddings))));
    return (s > 0 && static_cast<int64_t>(s) * s == static_cast<int64_t>(num_position_embeddings)) ? s : 0;
  }

  int64_t merge_in_dim_i64() const {
    if (hidden_size <= 0 || spatial_merge_size <= 0) return 0;
    return static_cast<int64_t>(hidden_size) * static_cast<int64_t>(spatial_merge_size) *
           static_cast<int64_t>(spatial_merge_size);
  }
};

struct Qwen4VisionImageGeometry {
  int32_t resized_height = 0;
  int32_t resized_width = 0;
  int32_t grid_h = 0;      /* resized_height / patch_size */
  int32_t grid_w = 0;      /* resized_width / patch_size */
  int32_t merged_h = 0;    /* grid_h / spatial_merge_size */
  int32_t merged_w = 0;    /* grid_w / spatial_merge_size */
  int32_t num_tokens = 0;  /* merged_h * merged_w (use_image_newline = false) */
};

/*
 * Native Qwen4 (Qwen3VLVisionModel) 27-Layer ViT + 2D Vision RoPE + Spatial Merger.
 *
 * Dual-platform pure C++20 with ZERO GPU SDK headers and ZERO permanent VRAM retention:
 *   - All 333 BF16 `model.visual.*` tensors (~0.85 GiB) live in pageable Host RAM.
 *   - `encode_image()` streams 1 ViT block (~31 MiB) onto CUDA SM120 or Apple Metal 4 at a time
 *     and frees 100% of transient GPU scratch before returning.
 */
class Qwen4VisionEncoder {
 public:
  Qwen4VisionEncoder() = default;
  ~Qwen4VisionEncoder() = default;

  Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
  Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

  static bool validate_config(const Qwen4VisionConfig& cfg, std::string* err = nullptr);

  static bool smart_resize(int32_t height,
                           int32_t width,
                           int32_t factor,
                           int32_t min_pixels,
                           int32_t max_pixels,
                           int32_t& out_h,
                           int32_t& out_w);

  static bool compute_image_geometry(uint32_t width,
                                     uint32_t height,
                                     const Qwen4VisionConfig& cfg,
                                     Qwen4VisionImageGeometry& out_geom);

  /* CPU RGB8 -> antialias bicubic resize -> normalize -> duplicate T=temporal_patch_size ->
   * BF16 [grid_h*grid_w, 3*T*P*P] ordered by (merged_h, merged_w, sy, sx). */
  static bool preprocess_rgb_to_patches_bf16(const uint8_t* rgb_bytes,
                                             uint32_t width,
                                             uint32_t height,
                                             const Qwen4VisionConfig& cfg,
                                             std::vector<uint16_t>& out_patches_bf16,
                                             Qwen4VisionImageGeometry& out_geom);

  /* Exact 2D Vision RoPE cos/sin table [grid_h*grid_w, head_dim/2] FP32 in (merged_h, merged_w, sy, sx) order. */
  static bool build_rot_pos_emb_f32(const Qwen4VisionImageGeometry& geom,
                                    const Qwen4VisionConfig& cfg,
                                    std::vector<float>& out_cos_f32,
                                    std::vector<float>& out_sin_f32);

  static uint64_t estimate_host_weight_bytes(const Qwen4VisionConfig& cfg);
  uint64_t estimate_transient_vram_bytes(const Qwen4VisionImageGeometry& geom) const;

  /* Validate and copy all 333 BF16 `model.visual.*` tensors into Host RAM (0 B permanent VRAM). */
  LoomStatus load(const blocks::SafetensorsLoader& loader, const Qwen4VisionConfig& cfg);
  void reset();

  /* Run patch_embed + fast_pos_embed_interpolate + 27-layer ViT (2D RoPE, layer-streamed) + merger
   * -> BF16 [num_tokens, out_hidden_size]. */
  LoomStatus encode_image(void* stream,
                          const uint8_t* rgb_bytes,
                          uint32_t width,
                          uint32_t height,
                          const LoomExtQwen4Ops* qwen4_ops,
                          std::vector<uint16_t>& out_embeds_bf16,
                          Qwen4VisionImageGeometry& out_geom) const;

  bool loaded() const { return loaded_; }
  const Qwen4VisionConfig& config() const { return cfg_; }
  uint64_t host_weight_bytes() const { return host_weight_bytes_; }

 private:
  struct BlockLayout {
    size_t norm1_w = 0;
    size_t norm1_b = 0;
    size_t qkv_w = 0;
    size_t qkv_b = 0;
    size_t proj_w = 0;
    size_t proj_b = 0;
    size_t norm2_w = 0;
    size_t norm2_b = 0;
    size_t fc1_w = 0;
    size_t fc1_b = 0;
    size_t fc2_w = 0;
    size_t fc2_b = 0;
    size_t total_bytes = 0;
  };

  struct MergerLayout {
    size_t norm_w = 0;
    size_t norm_b = 0;
    size_t fc1_w = 0;
    size_t fc1_b = 0;
    size_t fc2_w = 0;
    size_t fc2_b = 0;
    size_t total_bytes = 0;
  };

  bool loaded_ = false;
  Qwen4VisionConfig cfg_{};
  uint64_t host_weight_bytes_ = 0;

  std::vector<uint8_t> patch_emb_w_;   /* BF16 [D, 3*T*P*P] */
  std::vector<uint8_t> patch_emb_b_;   /* BF16 [D] */
  std::vector<uint8_t> pos_emb_table_; /* BF16 [num_position_embeddings, D] */

  BlockLayout block_layout_{};
  std::vector<std::vector<uint8_t>> block_blobs_;

  MergerLayout merger_layout_{};
  std::vector<uint8_t> merger_blob_;
};

}  // namespace loom::vision

#endif /* LOOM_VISION_QWEN4_VISION_ENCODER_HPP */
