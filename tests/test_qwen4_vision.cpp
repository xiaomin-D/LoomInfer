#include "loom_device_ops.h"
#include "loom_ext_qwen4.h"
#include "models/qwen4_moe/qwen4_internal.hpp"
#include "runtime/gpu_types.hpp"
#include "vision/qwen4_vision_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using loom::runtime::DevBuf;
using loom::runtime::bf16_to_f32_host;
using loom::runtime::call_desc;
using loom::runtime::f32_to_bf16_rn_host;

int g_fail = 0;

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
    return false;
  }
  return true;
}

void check_close(const char* name, float got, float ref, float tol) {
  const float err = std::fabs(got - ref);
  if (!std::isfinite(got) || err > tol) {
    std::fprintf(stderr, "FAIL [%s]: got=%.6f ref=%.6f err=%.6f (tol=%.6f)\n", name, got, ref, err, tol);
    ++g_fail;
  }
}

int32_t mrope_select_pos_ref(int32_t p0, int32_t p1, int32_t p2, int32_t pair, int32_t s1, int32_t s2) {
  const int32_t rem = pair % 3;
  if (rem == 1 && pair < s1 * 3) return p1;
  if (rem == 2 && pair < s2 * 3) return p2;
  return p0;
}

void rope_sincos_ref(int32_t pos, float theta, int32_t pair, int32_t rot, float& out_s, float& out_c) {
  const double inv_freq =
      1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * pair) / static_cast<double>(rot));
  const double ang = static_cast<double>(pos) * inv_freq;
  out_s = static_cast<float>(std::sin(ang));
  out_c = static_cast<float>(std::cos(ang));
}

/* ============================================================================
 * 1. CPU Unit Tests (Smart Resize, Geometry, Patchify, 2D RoPE, Validation, MRoPE)
 * ============================================================================ */

bool test_smart_resize_and_geometry() {
  using loom::vision::Qwen4VisionConfig;
  using loom::vision::Qwen4VisionEncoder;
  using loom::vision::Qwen4VisionImageGeometry;

  Qwen4VisionConfig cfg{}; /* patch=16, merge=2 -> factor=32, min=65536, max=4194304 */
  struct Case {
    int32_t h;
    int32_t w;
    bool ok;
    int32_t exp_h;
    int32_t exp_w;
    int32_t exp_tokens;
    const char* name;
  };
  const Case cases[] = {
      {256, 256, true, 256, 256, 64, "exact 256x256"},
      {64, 64, true, 256, 256, 64, "upscale 64x64 -> 256x256 (min_pixels=65536)"},
      {512, 256, true, 512, 256, 128, "portrait 512x256"},
      {256, 512, true, 256, 512, 128, "landscape 256x512"},
      {4096, 4096, true, 2048, 2048, 4096, "downscale 4096x4096 -> 2048x2048"},
      {300, 200, true, 320, 224, 70, "non-multiple 300x200 -> 320x224 (min_pixels upscale)"},
      {10, 2001, false, 0, 0, 0, "reject >200 aspect ratio"},
      {0, 256, false, 0, 0, 0, "reject zero height"},
  };

  for (const auto& tc : cases) {
    int32_t rh = 0, rw = 0;
    const bool got = Qwen4VisionEncoder::smart_resize(tc.h, tc.w, 32, cfg.min_pixels, cfg.max_pixels, rh, rw);
    if (!check(got == tc.ok, tc.name)) return false;
    if (tc.ok) {
      Qwen4VisionImageGeometry g{};
      if (!check(rh == tc.exp_h && rw == tc.exp_w &&
                     Qwen4VisionEncoder::compute_image_geometry(static_cast<uint32_t>(tc.w),
                                                                static_cast<uint32_t>(tc.h), cfg, g) &&
                     g.resized_height == tc.exp_h && g.resized_width == tc.exp_w &&
                     g.grid_h == tc.exp_h / 16 && g.grid_w == tc.exp_w / 16 &&
                     g.merged_h == tc.exp_h / 32 && g.merged_w == tc.exp_w / 32 &&
                     g.num_tokens == tc.exp_tokens,
                 tc.name)) {
        return false;
      }
    }
  }
  return true;
}

bool test_preprocess_rgb_to_patches() {
  using loom::vision::Qwen4VisionConfig;
  using loom::vision::Qwen4VisionEncoder;
  using loom::vision::Qwen4VisionImageGeometry;

  Qwen4VisionConfig cfg{};
  const uint32_t W = 256, H = 256;
  const int32_t P = cfg.patch_size;
  const int32_t Tp = cfg.temporal_patch_size;
  const size_t pp = static_cast<size_t>(P) * static_cast<size_t>(P);
  const size_t patch_elems = static_cast<size_t>(cfg.in_channels) * static_cast<size_t>(Tp) * pp;

  /* 1. Spatial (merged_h, merged_w, sy, sx) ordering + T=2 temporal duplication check. */
  std::vector<uint8_t> img(static_cast<size_t>(W) * H * 3u, 0u);
  auto paint_patch = [&](int32_t pr, int32_t pc, uint8_t r, uint8_t g, uint8_t b) {
    for (int32_t py = 0; py < P; ++py) {
      for (int32_t px = 0; px < P; ++px) {
        const size_t off = (static_cast<size_t>(pr * P + py) * W + static_cast<size_t>(pc * P + px)) * 3u;
        img[off + 0] = r;
        img[off + 1] = g;
        img[off + 2] = b;
      }
    }
  };
  paint_patch(0, 0, 255u, 0u, 0u);     /* row 0: (mh=0, mw=0, sy=0, sx=0) -> R=+1, G=-1, B=-1 */
  paint_patch(0, 1, 0u, 255u, 0u);     /* row 1: (mh=0, mw=0, sy=0, sx=1) -> R=-1, G=+1, B=-1 */
  paint_patch(1, 0, 0u, 0u, 255u);     /* row 2: (mh=0, mw=0, sy=1, sx=0) -> R=-1, G=-1, B=+1 */
  paint_patch(1, 1, 255u, 255u, 0u);   /* row 3: (mh=0, mw=0, sy=1, sx=1) -> R=+1, G=+1, B=-1 */
  paint_patch(0, 2, 0u, 255u, 255u);   /* row 4: (mh=0, mw=1, sy=0, sx=0) -> R=-1, G=+1, B=+1 */

  std::vector<uint16_t> patches;
  Qwen4VisionImageGeometry geom{};
  if (!check(Qwen4VisionEncoder::preprocess_rgb_to_patches_bf16(img.data(), W, H, cfg, patches, geom),
             "preprocess 256x256 spatial-merge order")) {
    return false;
  }
  if (!check(patches.size() == static_cast<size_t>(geom.grid_h) * static_cast<size_t>(geom.grid_w) * patch_elems,
             "patches element count")) {
    return false;
  }

  auto verify_patch_row = [&](size_t row, float exp_r, float exp_g, float exp_b, const char* tag) -> bool {
    const uint16_t* p = patches.data() + row * patch_elems;
    for (int32_t tp = 0; tp < Tp; ++tp) {
      for (size_t k = 0; k < pp; ++k) {
        const uint16_t r_u16 = p[(0 * Tp + tp) * pp + k];
        const uint16_t g_u16 = p[(1 * Tp + tp) * pp + k];
        const uint16_t b_u16 = p[(2 * Tp + tp) * pp + k];
        if (tp > 0) {
          if (r_u16 != p[0 * pp + k] || g_u16 != p[(1 * Tp) * pp + k] || b_u16 != p[(2 * Tp) * pp + k]) {
            return check(false, "temporal duplication bit-exact mismatch");
          }
        }
        if (std::fabs(bf16_to_f32_host(r_u16) - exp_r) > 1e-2f ||
            std::fabs(bf16_to_f32_host(g_u16) - exp_g) > 1e-2f ||
            std::fabs(bf16_to_f32_host(b_u16) - exp_b) > 1e-2f) {
          return check(false, tag);
        }
      }
    }
    return true;
  };
  if (!verify_patch_row(0, 1.0f, -1.0f, -1.0f, "row 0 (pr=0,pc=0)") ||
      !verify_patch_row(1, -1.0f, 1.0f, -1.0f, "row 1 (pr=0,pc=1)") ||
      !verify_patch_row(2, -1.0f, -1.0f, 1.0f, "row 2 (pr=1,pc=0)") ||
      !verify_patch_row(3, 1.0f, 1.0f, -1.0f, "row 3 (pr=1,pc=1)") ||
      !verify_patch_row(4, -1.0f, 1.0f, 1.0f, "row 4 (pr=0,pc=2)")) {
    return false;
  }

  /* 2. Downscale horizontal gradient polarity check (600x400 -> 608x416). */
  const uint32_t W2 = 600, H2 = 400;
  std::vector<uint8_t> grad(static_cast<size_t>(W2) * H2 * 3u);
  for (uint32_t y = 0; y < H2; ++y) {
    for (uint32_t x = 0; x < W2; ++x) {
      const uint8_t v = static_cast<uint8_t>((x * 255u) / (W2 - 1u));
      grad[(static_cast<size_t>(y) * W2 + x) * 3u + 0u] = v;
      grad[(static_cast<size_t>(y) * W2 + x) * 3u + 1u] = v;
      grad[(static_cast<size_t>(y) * W2 + x) * 3u + 2u] = v;
    }
  }
  patches.clear();
  if (!check(Qwen4VisionEncoder::preprocess_rgb_to_patches_bf16(grad.data(), W2, H2, cfg, patches, geom),
             "preprocess gradient 600x400")) {
    return false;
  }
  const float left_val = bf16_to_f32_host(patches[0]);
  /* Rightmost top patch is (mh=0, mw=merged_w-1, sy=0, sx=1) -> row = (merged_w-1)*4 + 1 */
  const size_t right_row = static_cast<size_t>(geom.merged_w - 1) * 4u + 1u;
  const float right_val = bf16_to_f32_host(patches[right_row * patch_elems + static_cast<size_t>(P - 1)]);
  if (!check(left_val < -0.85f && right_val > 0.85f, "bicubic gradient left/right polarity")) return false;

  /* 3. Pillow uint8 intermediate saturation check (2x2 impulse -> 64x64 with custom min_pixels=4096). */
  Qwen4VisionConfig cfg_small = cfg;
  cfg_small.min_pixels = 4096;
  std::vector<uint8_t> imp(2u * 2u * 3u, 0u);
  imp[0] = 255u;
  imp[1] = 255u;
  imp[2] = 255u;
  patches.clear();
  if (!check(Qwen4VisionEncoder::preprocess_rgb_to_patches_bf16(imp.data(), 2u, 2u, cfg_small, patches, geom),
             "preprocess 2x2 impulse -> 64x64")) {
    return false;
  }
  /* Pixel (x=0, y=21) -> patch (pr=1, pc=0) -> (mh=0, mw=0, sy=1, sx=0) -> row = 2, py=5, px=0 */
  const float norm_y21 = bf16_to_f32_host(patches[2u * patch_elems + 5u * static_cast<size_t>(P)]);
  const float u8_y21 = (norm_y21 * 0.5f + 0.5f) * 255.0f;
  if (!check(u8_y21 > 210.0f && u8_y21 < 235.0f,
             "bicubic 2x2 impulse matches Pillow uint8 intermediate saturation (~222)")) {
    return false;
  }
  return true;
}

bool test_build_rot_pos_emb() {
  using loom::vision::Qwen4VisionConfig;
  using loom::vision::Qwen4VisionEncoder;
  using loom::vision::Qwen4VisionImageGeometry;

  Qwen4VisionConfig cfg{}; /* hidden=1152, heads=16 -> head_dim=72, half=36, quarter=18 */
  Qwen4VisionImageGeometry geom{};
  geom.grid_h = 6;
  geom.grid_w = 8;
  geom.merged_h = 3;
  geom.merged_w = 4;
  geom.num_tokens = 12;

  std::vector<float> cos_f32, sin_f32;
  if (!check(Qwen4VisionEncoder::build_rot_pos_emb_f32(geom, cfg, cos_f32, sin_f32), "build_rot_pos_emb_f32")) {
    return false;
  }
  const size_t N = 48u;
  const int32_t half_d = 36;
  const int32_t quarter_d = 18;
  if (!check(cos_f32.size() == N * static_cast<size_t>(half_d) &&
                 sin_f32.size() == N * static_cast<size_t>(half_d),
             "rot_pos_emb shape [48, 36]")) {
    return false;
  }
  size_t row = 0;
  for (int32_t mh = 0; mh < geom.merged_h; ++mh) {
    for (int32_t mw = 0; mw < geom.merged_w; ++mw) {
      for (int32_t sy = 0; sy < 2; ++sy) {
        for (int32_t sx = 0; sx < 2; ++sx) {
          const int32_t pr = mh * 2 + sy;
          const int32_t pc = mw * 2 + sx;
          for (int32_t k = 0; k < quarter_d; ++k) {
            const double inv_f = 1.0 / std::pow(10000.0, (2.0 * static_cast<double>(k)) / static_cast<double>(half_d));
            const float exp_ch = static_cast<float>(std::cos(static_cast<double>(pr) * inv_f));
            const float exp_sh = static_cast<float>(std::sin(static_cast<double>(pr) * inv_f));
            const float exp_cw = static_cast<float>(std::cos(static_cast<double>(pc) * inv_f));
            const float exp_sw = static_cast<float>(std::sin(static_cast<double>(pc) * inv_f));
            check_close("rot_pos_cos_h", cos_f32[row * half_d + k], exp_ch, 1e-6f);
            check_close("rot_pos_sin_h", sin_f32[row * half_d + k], exp_sh, 1e-6f);
            check_close("rot_pos_cos_w", cos_f32[row * half_d + quarter_d + k], exp_cw, 1e-6f);
            check_close("rot_pos_sin_w", sin_f32[row * half_d + quarter_d + k], exp_sw, 1e-6f);
          }
          ++row;
        }
      }
    }
  }
  /* Mismatched grid vs merged dimensions MUST be rejected cleanly without OOB writes. */
  {
    Qwen4VisionImageGeometry bad = geom;
    bad.grid_h = 2;
    bad.grid_w = 2;
    bad.merged_h = 1;
    bad.merged_w = 2;
    std::vector<float> tmp_c, tmp_s;
    if (!check(!Qwen4VisionEncoder::build_rot_pos_emb_f32(bad, cfg, tmp_c, tmp_s),
               "build_rot_pos_emb_f32 rejects grid/merged mismatch")) {
      return false;
    }
  }
  return g_fail == 0;
}

bool test_validate_config() {
  using loom::vision::Qwen4VisionConfig;
  using loom::vision::Qwen4VisionEncoder;

  Qwen4VisionConfig good{};
  if (!check(Qwen4VisionEncoder::validate_config(good), "default Qwen4VisionConfig valid")) return false;

  {
    Qwen4VisionConfig bad = good;
    bad.num_position_embeddings = 2305; /* non-square */
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject non-square num_position_embeddings")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.hidden_size = 1000;
    bad.num_heads = 8; /* head_dim = 125, not divisible by 4 */
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject head_dim % 4 != 0")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.has_deepstack = true;
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject deepstack_visual_indexes")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.hidden_act = "silu";
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject unsupported hidden_act")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.layer_norm_eps = 0.0f;
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject zero layer_norm_eps")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.image_std[2] = -0.5f;
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject non-positive image_std")) return false;
  }
  {
    Qwen4VisionConfig bad = good;
    bad.in_channels = 4;
    if (!check(!Qwen4VisionEncoder::validate_config(bad), "reject 4-channel input")) return false;
  }
  return true;
}

bool test_mrope_geometry_and_aligned_end() {
  loom::Qwen4SeqState seq{};
  loom::Qwen4SeqState::VisionSpan sp0{};
  sp0.token_offset = 5;
  sp0.num_tokens = 6;
  sp0.grid_rows = 2;
  sp0.grid_cols = 3;
  sp0.embeddings_bf16.assign(6u * 8u, 1u);

  loom::Qwen4SeqState::VisionSpan sp1{};
  sp1.token_offset = 15;
  sp1.num_tokens = 6;
  sp1.grid_rows = 3;
  sp1.grid_cols = 2;
  sp1.embeddings_bf16.assign(6u * 8u, 2u);

  seq.vision_spans = {sp0, sp1};
  seq.mrope_position_delta = (std::max(2, 3) - 6) + (std::max(3, 2) - 6); /* -3 + -3 = -6 */

  if (!check(seq.has_vision() && seq.last_vision_end() == 21 && seq.aligned_vision_end(4) == 24,
             "last_vision_end=21 and aligned_vision_end(4)=24")) {
    return false;
  }

  int32_t p3[3] = {};
  seq.mrope_pos_for(4, p3);
  if (!check(p3[0] == 4 && p3[1] == 4 && p3[2] == 4, "pos 4 before img0")) return false;

  seq.mrope_pos_for(5, p3);
  if (!check(p3[0] == 5 && p3[1] == 5 && p3[2] == 5, "img0 (0,0)")) return false;

  seq.mrope_pos_for(10, p3); /* rel=5 -> row 1, col 2 */
  if (!check(p3[0] == 5 && p3[1] == 6 && p3[2] == 7, "img0 (1,2)")) return false;

  seq.mrope_pos_for(11, p3); /* shift=-3 -> 8 */
  if (!check(p3[0] == 8 && p3[1] == 8 && p3[2] == 8, "pos 11 after img0")) return false;

  seq.mrope_pos_for(15, p3); /* base=15-3=12, (0,0) */
  if (!check(p3[0] == 12 && p3[1] == 12 && p3[2] == 12, "img1 (0,0)")) return false;

  seq.mrope_pos_for(20, p3); /* rel=5 -> row 2, col 1 */
  if (!check(p3[0] == 12 && p3[1] == 14 && p3[2] == 13, "img1 (2,1)")) return false;

  seq.mrope_pos_for(21, p3); /* shift=-6 -> 15 (= 12 + max(3,2)) */
  if (!check(p3[0] == 15 && p3[1] == 15 && p3[2] == 15, "pos 21 after img1")) return false;

  seq.mrope_pos_for(40, p3);
  if (!check(p3[0] == 34 && p3[1] == 34 && p3[2] == 34 && 40 + seq.mrope_position_delta == 34,
             "decode pos 40 matches pos + mrope_position_delta")) {
    return false;
  }

  /* Verify lazy embedding release once prefill passes each span. */
  seq.seq_len = 12;
  seq.release_consumed_vision_embeddings();
  if (!check(seq.vision_spans[0].embeddings_bf16.empty() && !seq.vision_spans[1].embeddings_bf16.empty(),
             "release_consumed_vision_embeddings frees sp0 only at seq_len=12")) {
    return false;
  }
  /* Verify MTP chunk-boundary span overlap math (MTP token[i] sits at prompt pos `start_pos + 1 + i`):
   * - Chunk 0 [0..17] (T_chunk=18): MTP covers start_pos=0, T_mtp=17 -> tok_pos [1..18), overlapping sp1 [15..21)
   *   at [15..18) (3 rows: sp1 rows 0..2, dst rows 14..16), while sp1 stays alive because seq_len(18) < 21.
   * - Chunk 1 boundary MTP step at start_pos=17, T_mtp=1 -> tok_pos [18..19), overlapping sp1 row 3 at dst row 0.
   * - Chunk 1 main MTP step at start_pos=18, T_mtp=5 -> tok_pos [19..24), overlapping sp1 rows 4..5 at dst rows 0..1. */
  auto check_mtp_overlap = [&](int32_t mtp_start, int32_t mtp_T, int32_t exp_src_row, int32_t exp_dst_row,
                               int32_t exp_n, const char* tag) -> bool {
    const int32_t tok_pos0 = mtp_start + 1;
    const int32_t tok_end = tok_pos0 + mtp_T;
    const auto& sp = seq.vision_spans[1];
    const int32_t ov_beg = std::max(tok_pos0, sp.token_offset);
    const int32_t ov_end = std::min(tok_end, sp.token_offset + sp.num_tokens);
    const int32_t got_n = std::max<int32_t>(0, ov_end - ov_beg);
    return check(got_n == exp_n && (exp_n == 0 || (ov_beg - sp.token_offset == exp_src_row &&
                                                   ov_beg - tok_pos0 == exp_dst_row)),
                 tag);
  };
  if (!check_mtp_overlap(0, 17, 0, 14, 3, "MTP chunk 0 partial overlap with sp1") ||
      !check_mtp_overlap(17, 1, 3, 0, 1, "MTP chunk 1 boundary single-token overlap with sp1") ||
      !check_mtp_overlap(18, 5, 4, 0, 2, "MTP chunk 1 tail overlap with sp1") ||
      !check_mtp_overlap(21, 4, 0, 0, 0, "MTP post-vision decode has zero vision overlap")) {
    return false;
  }
  seq.seq_len = 18;
  seq.release_consumed_vision_embeddings();
  if (!check(!seq.vision_spans[1].embeddings_bf16.empty(),
             "sp1 remains retained across chunk boundary when seq_len(18) < sp1_end(21)")) {
    return false;
  }
  seq.seq_len = 21;
  seq.release_consumed_vision_embeddings();
  if (!check(seq.vision_spans[1].embeddings_bf16.empty(),
             "release_consumed_vision_embeddings frees sp1 at seq_len=21")) {
    return false;
  }
  return true;
}

/* ============================================================================
 * 2. Live Dual-Platform GPU Kernel Parity Tests (CUDA SM120 & Apple Metal 4)
 *    Returns: 0 = pass, 77 = skip (no GPU & LOOM_REQUIRE_GPU != 1), 1 = fail.
 * ============================================================================ */

int test_gpu_kernels() {
  LoomCudaDeviceInfo info{};
  const LoomExtQwen4Ops* ops = loom_dev_get_ext_qwen4();
  if (loom_cuda_probe_device(0, &info) != 0 || !ops) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "FAIL: No GPU available (LOOM_REQUIRE_GPU=1)\n");
      ++g_fail;
      return 1;
    }
    std::printf("[SKIP] test_qwen4_vision GPU parity: no GPU available (backend=%d)\n", loom_device_backend_kind());
    return 77;
  }

  std::printf("[Test][qwen4_vision] GPU parity on %s (backend=%d)\n", info.name, loom_device_backend_kind());
  if (!check(ops->struct_size >= LOOM_EXT_QWEN4_V2_VISION_SIZE &&
                 ops->vit_add_pos_embed_qwen4_bf16 != nullptr &&
                 ops->vit_layernorm_bf16 != nullptr &&
                 ops->vit_gelu_bf16 != nullptr &&
                 ops->vit_qkv_split_rope2d_bf16 != nullptr &&
                 ops->vit_bidirectional_attn_bf16 != nullptr &&
                 ops->rope_neox_partial_mrope_bf16 != nullptr &&
                 ops->qsa_qkv_prep_mrope_bf16 != nullptr &&
                 ops->qsa_compress_groups_mrope_bf16 != nullptr &&
                 ops->qsa_compress_groups_paged_mrope_bf16 != nullptr,
             "LoomExtQwen4Ops V2 vision table populated")) {
    return 1;
  }

  void* stream = nullptr;
  if (!check(loom_cuda_stream_create(&stream) == 0 && stream != nullptr, "create stream")) return 1;

  /* 2.1 vit_add_pos_embed_qwen4_bf16 */
  {
    const int32_t S = 48, GH = 6, GW = 8, M = 2, D = 288;
    const size_t N = static_cast<size_t>(GH) * static_cast<size_t>(GW);
    std::vector<uint16_t> h_patches(N * D), h_table(static_cast<size_t>(S) * S * D);
    for (size_t i = 0; i < h_patches.size(); ++i) h_patches[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.031f * i));
    for (size_t i = 0; i < h_table.size(); ++i) h_table[i] = f32_to_bf16_rn_host(0.4f * std::cos(0.017f * i + 0.2f));

    DevBuf d_patches, d_table;
    d_patches.upload(h_patches.data(), h_patches.size() * 2u);
    d_table.upload(h_table.data(), h_table.size() * 2u);
    if (!check(ops->vit_add_pos_embed_qwen4_bf16(stream, d_patches.ptr, d_table.ptr, S, GH, GW, M, D) == 0,
               "vit_add_pos_embed_qwen4_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> h_got(N * D);
    if (!check(loom_cuda_memcpy_d2h(stream, h_got.data(), d_patches.ptr, h_got.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "vit_add_pos_embed_qwen4 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    const int32_t merged_w = GW / M;
    for (int32_t row = 0; row < static_cast<int32_t>(N); ++row) {
      const int32_t blk = row / (M * M);
      const int32_t sub = row % (M * M);
      const int32_t r = (blk / merged_w) * M + (sub / M);
      const int32_t c = (blk % merged_w) * M + (sub % M);
      const double h_idx = static_cast<double>(r) * static_cast<double>(S - 1) / static_cast<double>(GH - 1);
      const double w_idx = static_cast<double>(c) * static_cast<double>(S - 1) / static_cast<double>(GW - 1);
      const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(h_idx)), 0, S - 1);
      const int32_t y1 = std::min(y0 + 1, S - 1);
      const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(w_idx)), 0, S - 1);
      const int32_t x1 = std::min(x0 + 1, S - 1);
      const float dh = static_cast<float>(h_idx - y0);
      const float dw = static_cast<float>(w_idx - x0);
      const float w00 = (1.0f - dh) * (1.0f - dw), w01 = (1.0f - dh) * dw, w10 = dh * (1.0f - dw), w11 = dh * dw;
      for (int32_t d = 0; d < D; ++d) {
        const float p00 = bf16_to_f32_host(h_table[(static_cast<size_t>(y0) * S + x0) * D + d]);
        const float p01 = bf16_to_f32_host(h_table[(static_cast<size_t>(y0) * S + x1) * D + d]);
        const float p10 = bf16_to_f32_host(h_table[(static_cast<size_t>(y1) * S + x0) * D + d]);
        const float p11 = bf16_to_f32_host(h_table[(static_cast<size_t>(y1) * S + x1) * D + d]);
        const float interp = bf16_to_f32_host(f32_to_bf16_rn_host(w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11));
        const float ref = bf16_to_f32_host(h_patches[static_cast<size_t>(row) * D + d]) + interp;
        check_close("vit_add_pos_embed_qwen4", bf16_to_f32_host(h_got[static_cast<size_t>(row) * D + d]), ref, 2e-2f);
      }
    }
  }

  /* 2.2 vit_layernorm_bf16 (with bias and without bias, dim=1152) */
  {
    const int32_t ROWS = 12, D = 1152;
    const float eps = 1e-6f;
    std::vector<uint16_t> hx(ROWS * D), hw(D), hb(D);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.6f * std::sin(0.019f * i) + 0.3f);
    for (int32_t d = 0; d < D; ++d) {
      hw[d] = f32_to_bf16_rn_host(0.9f + 0.2f * std::cos(0.05f * d));
      hb[d] = f32_to_bf16_rn_host(0.15f * std::sin(0.07f * d));
    }
    DevBuf dx, dw, db, dout;
    dx.upload(hx.data(), hx.size() * 2u);
    dw.upload(hw.data(), hw.size() * 2u);
    db.upload(hb.data(), hb.size() * 2u);
    dout.alloc(hx.size() * 2u);
    for (int with_bias : {1, 0}) {
      if (!check(ops->vit_layernorm_bf16(stream, dx.ptr, dw.ptr, with_bias ? db.ptr : nullptr,
                                         ROWS, D, eps, dout.ptr) == 0,
                 "vit_layernorm_bf16 exec")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      std::vector<uint16_t> hgot(ROWS * D);
      if (!check(loom_cuda_memcpy_d2h(stream, hgot.data(), dout.ptr, hgot.size() * 2u) == 0 &&
                     loom_cuda_stream_sync(stream) == 0,
                 "vit_layernorm_bf16 D2H + sync")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      for (int32_t r = 0; r < ROWS; ++r) {
        double mean = 0.0;
        for (int32_t d = 0; d < D; ++d) mean += bf16_to_f32_host(hx[static_cast<size_t>(r) * D + d]);
        mean /= static_cast<double>(D);
        double var = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          const double diff = bf16_to_f32_host(hx[static_cast<size_t>(r) * D + d]) - mean;
          var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(D)) + eps);
        for (int32_t d = 0; d < D; ++d) {
          const float v = (bf16_to_f32_host(hx[static_cast<size_t>(r) * D + d]) - static_cast<float>(mean)) * inv;
          const float ref = v * bf16_to_f32_host(hw[d]) + (with_bias ? bf16_to_f32_host(hb[d]) : 0.0f);
          check_close(with_bias ? "vit_layernorm_bias" : "vit_layernorm_nobias",
                      bf16_to_f32_host(hgot[static_cast<size_t>(r) * D + d]), ref, 2e-2f);
        }
      }
    }
  }

  /* 2.3 vit_gelu_bf16: approx_tanh=1 (513 pts) + exhaustive approx_tanh=0 across 64,770 non-FTZ BF16 inputs */
  {
    const int32_t N = 513;
    std::vector<uint16_t> hin(N);
    for (int32_t i = 0; i < N; ++i) {
      const float x = -10.0f + 20.0f * static_cast<float>(i) / static_cast<float>(N - 1);
      hin[i] = f32_to_bf16_rn_host(x);
    }
    {
      DevBuf d;
      d.upload(hin.data(), hin.size() * 2u);
      if (!check(ops->vit_gelu_bf16(stream, d.ptr, N, 1) == 0, "vit_gelu_bf16 tanh exec")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      std::vector<uint16_t> hgot(N);
      if (!check(loom_cuda_memcpy_d2h(stream, hgot.data(), d.ptr, hgot.size() * 2u) == 0 &&
                     loom_cuda_stream_sync(stream) == 0,
                 "vit_gelu_bf16 tanh D2H + sync")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      for (int32_t i = 0; i < N; ++i) {
        const float x = bf16_to_f32_host(hin[i]);
        const float ref =
            0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * (x + 0.044715f * x * x * x)));
        const float tol = std::max(2e-2f, std::fabs(ref) * 2e-2f);
        check_close("vit_gelu_tanh", bf16_to_f32_host(hgot[i]), ref, tol);
      }
    }

    /* Exhaustive check on exact erf GELU across all 64,770 non-FTZ normal + zero finite BF16 inputs
     * (excluding subnormal-intermediate outputs with |ref| < 1e-36, GPU FTZ) against cancellation-free
     * IEEE FP64 reference (0.5 * x * erfc(-x/sqrt(2)) for x < 0): 0-ULP on CUDA SM120 & Metal 4! */
    std::vector<uint16_t> all_bf16;
    all_bf16.reserve(64770);
    for (uint32_t b = 0; b < 65536u; ++b) {
      const uint32_t exp_bits = b & 0x7F80u;
      if (exp_bits == 0x7F80u) continue;                      /* skip Inf/NaN */
      if (exp_bits == 0u && (b & 0x007Fu) != 0u) continue;    /* skip subnormals (<1.18e-38, FTZ on GPU) */
      if (exp_bits == 0x0080u) continue;                      /* 0.5*x is subnormal (<1.18e-38, FTZ on GPU) */
      all_bf16.push_back(static_cast<uint16_t>(b));
    }
    DevBuf dall;
    dall.upload(all_bf16.data(), all_bf16.size() * 2u);
    std::vector<uint16_t> hgot_all(all_bf16.size());
    if (!check(ops->vit_gelu_bf16(stream, dall.ptr, static_cast<int64_t>(all_bf16.size()), 0) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hgot_all.data(), dall.ptr, hgot_all.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "vit_gelu_bf16 exhaustive erf exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    int erf_ulp_bad = 0;
    for (size_t i = 0; i < all_bf16.size(); ++i) {
      const float x = bf16_to_f32_host(all_bf16[i]);
      const double xd = static_cast<double>(x);
      const double zd = xd * 0.70710678118654752440;
      const float ref = static_cast<float>(0.5 * xd * ((xd < 0.0) ? std::erfc(-zd) : (1.0 + std::erf(zd))));
      const uint16_t exp_u16 = f32_to_bf16_rn_host(ref);
      /* Skip outputs where output or intermediate erfc(|z|) is subnormal (<1e-36, GPU FTZ). */
      if (ref != 0.0f && std::fabs(ref) < 1e-36f) continue;
      if (hgot_all[i] != exp_u16) {
        if (++erf_ulp_bad <= 5) {
          std::fprintf(stderr, "FAIL [vit_gelu_erf_0ulp]: x=%.6f got=0x%04x exp=0x%04x\n",
                       x, hgot_all[i], exp_u16);
        }
      }
    }
    if (!check(erf_ulp_bad == 0,
               "vit_gelu_bf16 exact erf 0-ULP across non-FTZ finite BF16 inputs (|ref| >= 1e-36)")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    /* Staged H2D wrap-around regression: queue 24 x 256 KiB (= 6 MiB > Metal 4 MiB staging ring)
     * into ONE active GPU stream before syncing, ensuring earlier staged blits are never clobbered! */
    {
      constexpr int32_t kChunks = 24;
      constexpr size_t kChunkBytes = 256ULL * 1024ULL;
      DevBuf d_wrap;
      d_wrap.alloc(static_cast<size_t>(kChunks) * kChunkBytes);
      /* Enqueue a tiny GPU op first so the Metal command buffer is active when H2D copies arrive. */
      if (!check(ops->vit_gelu_bf16(stream, d_wrap.ptr, 16, 1) == 0, "prime active GPU stream for staging test")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      std::vector<uint8_t> h_pat(kChunkBytes);
      for (int32_t c = 0; c < kChunks; ++c) {
        std::memset(h_pat.data(), static_cast<int>(0x20 + c), kChunkBytes);
        if (!check(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(d_wrap.ptr) + static_cast<size_t>(c) * kChunkBytes,
                                        h_pat.data(), kChunkBytes) == 0,
                   "queued 256 KiB H2D copy")) {
          loom_cuda_stream_destroy(stream);
          return 1;
        }
      }
      std::vector<uint8_t> h_verify(static_cast<size_t>(kChunks) * kChunkBytes);
      if (!check(loom_cuda_memcpy_d2h(stream, h_verify.data(), d_wrap.ptr, h_verify.size()) == 0 &&
                     loom_cuda_stream_sync(stream) == 0,
                 "staged H2D wrap-around D2H + sync")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
      for (int32_t c = 0; c < kChunks; ++c) {
        const uint8_t exp_b = static_cast<uint8_t>(0x20 + c);
        const uint8_t* p = h_verify.data() + static_cast<size_t>(c) * kChunkBytes;
        if (!check(p[0] == exp_b && p[kChunkBytes / 2] == exp_b && p[kChunkBytes - 1] == exp_b,
                   "staged H2D >4 MiB wrap-around preserves every queued chunk")) {
          loom_cuda_stream_destroy(stream);
          return 1;
        }
      }
    }

    /* Empty-workload no-op & invalid-parameter parity across CUDA & Metal. */
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    if (!check(ops->vit_layernorm_bf16(stream, nullptr, nullptr, nullptr, 0, 1152, 1e-6f, nullptr) == 0 &&
                   ops->vit_gelu_bf16(stream, nullptr, 0, 1) == 0 &&
                   ops->vit_qkv_split_rope2d_bf16(stream, nullptr, nullptr, nullptr, 0, 16, 72,
                                                  nullptr, nullptr, nullptr) == 0 &&
                   ops->vit_bidirectional_attn_bf16(stream, nullptr, nullptr, nullptr, 0, 16, 72, 0.1f, nullptr) == 0,
               "empty vision workloads succeed as no-ops") ||
        !check(ops->vit_layernorm_bf16(stream, dall.ptr, dall.ptr, nullptr, 1, 16, 0.0f, dall.ptr) != 0 &&
                   ops->vit_layernorm_bf16(stream, dall.ptr, dall.ptr, nullptr, 1, 16, nan_f, dall.ptr) != 0 &&
                   ops->vit_bidirectional_attn_bf16(stream, dall.ptr, dall.ptr, dall.ptr, 1, 1, 16, nan_f, dall.ptr) != 0 &&
                   ops->vit_bidirectional_attn_bf16(stream, dall.ptr, dall.ptr, dall.ptr, 1, 1, 16, inf_f, dall.ptr) != 0,
               "reject non-positive/non-finite eps and non-finite attn scale")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
  }

  /* 2.4 vit_qkv_split_rope2d_bf16 */
  {
    const int32_t N = 16, H = 16, D = 72, HALF = D / 2;
    const size_t hd = static_cast<size_t>(H) * D;
    std::vector<uint16_t> hqkv(N * 3u * hd);
    std::vector<float> hcos(N * HALF), hsin(N * HALF);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.023f * i));
    for (size_t i = 0; i < hcos.size(); ++i) {
      const float a = 0.13f * static_cast<float>(i);
      hcos[i] = std::cos(a);
      hsin[i] = std::sin(a);
    }
    DevBuf dqkv, dcos, dsin, dq, dk, dv;
    dqkv.upload(hqkv.data(), hqkv.size() * 2u);
    dcos.upload(hcos.data(), hcos.size() * sizeof(float));
    dsin.upload(hsin.data(), hsin.size() * sizeof(float));
    dq.alloc(N * hd * 2u);
    dk.alloc(N * hd * 2u);
    dv.alloc(N * hd * 2u);
    if (!check(ops->vit_qkv_split_rope2d_bf16(stream, dqkv.ptr, static_cast<const float*>(dcos.ptr),
                                              static_cast<const float*>(dsin.ptr), N, H, D,
                                              dq.ptr, dk.ptr, dv.ptr) == 0,
               "vit_qkv_split_rope2d_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hq(N * hd), hk(N * hd), hv(N * hd);
    if (!check(loom_cuda_memcpy_d2h(stream, hq.data(), dq.ptr, hq.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hk.data(), dk.ptr, hk.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hv.data(), dv.ptr, hv.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "vit_qkv_split_rope2d_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    for (int32_t n = 0; n < N; ++n) {
      for (int32_t h = 0; h < H; ++h) {
        const size_t src_base = static_cast<size_t>(n) * 3u * hd + static_cast<size_t>(h) * D;
        const size_t dst_base = static_cast<size_t>(n) * hd + static_cast<size_t>(h) * D;
        for (int32_t j = 0; j < HALF; ++j) {
          const float c = hcos[static_cast<size_t>(n) * HALF + j];
          const float s = hsin[static_cast<size_t>(n) * HALF + j];
          const float q0 = bf16_to_f32_host(hqkv[src_base + j]);
          const float q1 = bf16_to_f32_host(hqkv[src_base + j + HALF]);
          check_close("vit_rope2d_q0", bf16_to_f32_host(hq[dst_base + j]), q0 * c - q1 * s, 2e-2f);
          check_close("vit_rope2d_q1", bf16_to_f32_host(hq[dst_base + j + HALF]), q1 * c + q0 * s, 2e-2f);

          const float k0 = bf16_to_f32_host(hqkv[src_base + hd + j]);
          const float k1 = bf16_to_f32_host(hqkv[src_base + hd + j + HALF]);
          check_close("vit_rope2d_k0", bf16_to_f32_host(hk[dst_base + j]), k0 * c - k1 * s, 2e-2f);
          check_close("vit_rope2d_k1", bf16_to_f32_host(hk[dst_base + j + HALF]), k1 * c + k0 * s, 2e-2f);

          if (!check(hv[dst_base + j] == hqkv[src_base + 2u * hd + j] &&
                         hv[dst_base + j + HALF] == hqkv[src_base + 2u * hd + j + HALF],
                     "vit_rope2d_v exact copy")) {
            loom_cuda_stream_destroy(stream);
            return 1;
          }
        }
      }
    }
  }

  /* 2.5 vit_bidirectional_attn_bf16 (tiled Dh=72 fast path AND generic Dh=144 path) */
  for (int32_t D : {72, 144}) {
    const int32_t N = (D == 72) ? 64 : 32;
    const int32_t H = (D == 72) ? 4 : 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t total = static_cast<size_t>(N) * H * D;
    std::vector<uint16_t> hq(total), hk(total), hv(total);
    for (size_t i = 0; i < total; ++i) {
      hq[i] = f32_to_bf16_rn_host(0.35f * std::sin(0.017f * i + 0.1f));
      hk[i] = f32_to_bf16_rn_host(0.35f * std::cos(0.021f * i + 0.2f));
      hv[i] = f32_to_bf16_rn_host(0.45f * std::sin(0.029f * i - 0.3f));
    }
    DevBuf dq, dk, dv, dout;
    dq.upload(hq.data(), total * 2u);
    dk.upload(hk.data(), total * 2u);
    dv.upload(hv.data(), total * 2u);
    dout.alloc(total * 2u);
    if (!check(ops->vit_bidirectional_attn_bf16(stream, dq.ptr, dk.ptr, dv.ptr, N, H, D, scale, dout.ptr) == 0,
               "vit_bidirectional_attn_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hgot(total);
    if (!check(loom_cuda_memcpy_d2h(stream, hgot.data(), dout.ptr, total * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "vit_bidirectional_attn_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    std::vector<float> scores(N);
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t qi = 0; qi < N; ++qi) {
        float max_s = -1e30f;
        for (int32_t ki = 0; ki < N; ++ki) {
          float dot = 0.0f;
          for (int32_t d = 0; d < D; ++d) {
            dot += bf16_to_f32_host(hq[(static_cast<size_t>(qi) * H + h) * D + d]) *
                   bf16_to_f32_host(hk[(static_cast<size_t>(ki) * H + h) * D + d]);
          }
          scores[ki] = dot * scale;
          if (scores[ki] > max_s) max_s = scores[ki];
        }
        float sum_e = 0.0f;
        for (int32_t ki = 0; ki < N; ++ki) {
          scores[ki] = std::exp(scores[ki] - max_s);
          sum_e += scores[ki];
        }
        const float inv_e = 1.0f / sum_e;
        for (int32_t d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (int32_t ki = 0; ki < N; ++ki) {
            acc += (scores[ki] * inv_e) * bf16_to_f32_host(hv[(static_cast<size_t>(ki) * H + h) * D + d]);
          }
          check_close(D == 72 ? "vit_attn_d72" : "vit_attn_d144",
                      bf16_to_f32_host(hgot[(static_cast<size_t>(qi) * H + h) * D + d]), acc, 2e-2f);
        }
      }
    }
  }

  /* 2.6 rope_neox_partial_mrope_bf16 (3D ref + 0-ULP bit-exact parity vs 1D rope_neox_partial_bf16) */
  {
    const int32_t T = 5, H = 4, D = 256, ROT = 64, S1 = 11, S2 = 10;
    const float theta = 10000000.0f;
    std::vector<uint16_t> hx(T * H * D);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_host(0.5f * std::sin(0.013f * i + 0.1f));

    /* (a) Distinct 3D (T, H, W) positions */
    const int32_t h_pos3[T * 3] = {
        4, 4, 4,
        5, 5, 5,
        5, 6, 8,
        5, 11, 14,
        131072, 131075, 131080,
    };
    DevBuf dx, dpos3;
    dx.upload(hx.data(), hx.size() * 2u);
    dpos3.upload(h_pos3, sizeof(h_pos3));
    if (!check(ops->rope_neox_partial_mrope_bf16(stream, dx.ptr, static_cast<const int32_t*>(dpos3.ptr),
                                                 T, H, D, ROT, S1, S2, theta) == 0,
               "rope_neox_partial_mrope_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hgot(hx.size());
    if (!check(loom_cuda_memcpy_d2h(stream, hgot.data(), dx.ptr, hgot.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "rope_neox_partial_mrope_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    for (int32_t t = 0; t < T; ++t) {
      for (int32_t h = 0; h < H; ++h) {
        const size_t base = (static_cast<size_t>(t) * H + h) * D;
        for (int32_t i = 0; i < ROT / 2; ++i) {
          const int32_t pos = mrope_select_pos_ref(h_pos3[t * 3 + 0], h_pos3[t * 3 + 1], h_pos3[t * 3 + 2], i, S1, S2);
          float s = 0.0f, c = 1.0f;
          rope_sincos_ref(pos, theta, i, ROT, s, c);
          const float x0 = bf16_to_f32_host(hx[base + i]);
          const float x1 = bf16_to_f32_host(hx[base + i + ROT / 2]);
          check_close("mrope_3d_0", bf16_to_f32_host(hgot[base + i]), x0 * c - x1 * s, 2e-2f);
          check_close("mrope_3d_1", bf16_to_f32_host(hgot[base + i + ROT / 2]), x1 * c + x0 * s, 2e-2f);
        }
        for (int32_t d = ROT; d < D; ++d) {
          if (!check(hgot[base + d] == hx[base + d], "mrope passthrough dims bit-exact")) {
            loom_cuda_stream_destroy(stream);
            return 1;
          }
        }
      }
    }

    /* (b) 0-ULP bit-exact parity vs 1D rope_neox_partial_bf16 when p0 == p1 == p2 */
    const int32_t h_pos1[T] = {0, 17, 1023, 65537, 262145};
    int32_t h_pos3_eq[T * 3];
    for (int32_t t = 0; t < T; ++t) {
      h_pos3_eq[t * 3 + 0] = h_pos1[t];
      h_pos3_eq[t * 3 + 1] = h_pos1[t];
      h_pos3_eq[t * 3 + 2] = h_pos1[t];
    }
    DevBuf dx1, dx3, dpos1, dpos3eq;
    dx1.upload(hx.data(), hx.size() * 2u);
    dx3.upload(hx.data(), hx.size() * 2u);
    dpos1.upload(h_pos1, sizeof(h_pos1));
    dpos3eq.upload(h_pos3_eq, sizeof(h_pos3_eq));
    if (!check(ops->rope_neox_partial_bf16(stream, dx1.ptr, static_cast<const int32_t*>(dpos1.ptr),
                                           T, H, D, ROT, theta) == 0 &&
                   ops->rope_neox_partial_mrope_bf16(stream, dx3.ptr, static_cast<const int32_t*>(dpos3eq.ptr),
                                                     T, H, D, ROT, S1, S2, theta) == 0,
               "rope 1D vs MRoPE exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> h1(hx.size()), h3(hx.size());
    if (!check(loom_cuda_memcpy_d2h(stream, h1.data(), dx1.ptr, h1.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, h3.data(), dx3.ptr, h3.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "rope 1D vs MRoPE D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    if (!check(h1 == h3, "rope_neox_partial_mrope 0-ULP bit-exact parity with 1D rope")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
  }

  /* 2.7 qsa_qkv_prep_mrope_bf16 (3D ref + 0-ULP bit-exact parity vs qsa_qkv_prep_bf16) */
  {
    const int32_t T = 4, Hq = 4, Hkv = 2, HD = 256, ROT = 64, S1 = 11, S2 = 10;
    const int32_t IDX_Q = 512, IDX_D = 128, IDX_QK = IDX_Q + IDX_D;
    const int32_t Q_DIM = Hq * HD, KV_DIM = Hkv * HD;
    const int32_t ALL_QSA = 2 * Q_DIM + 2 * KV_DIM + IDX_QK;
    const float theta = 10000000.0f, eps = 1e-6f;
    std::vector<uint16_t> h_fused(T * ALL_QSA), h_qn(HD), h_kn(HD);
    for (size_t i = 0; i < h_fused.size(); ++i) h_fused[i] = f32_to_bf16_rn_host(0.3f * std::sin(0.011f * i + 0.1f));
    for (int32_t d = 0; d < HD; ++d) {
      h_qn[d] = f32_to_bf16_rn_host(0.15f * std::cos(0.07f * d));
      h_kn[d] = f32_to_bf16_rn_host(0.12f * std::sin(0.09f * d));
    }
    const int32_t h_slots[T] = {2, 5, 1, 7};
    const int32_t h_pos3[T * 3] = {5, 5, 5, 5, 6, 7, 5, 7, 6, 12, 12, 12};

    DevBuf df, dqn, dkn, dpos3, dslots, dq, dg, dk, dv, didx, draw;
    df.upload(h_fused.data(), h_fused.size() * 2u);
    dqn.upload(h_qn.data(), h_qn.size() * 2u);
    dkn.upload(h_kn.data(), h_kn.size() * 2u);
    dpos3.upload(h_pos3, sizeof(h_pos3));
    dslots.upload(h_slots, sizeof(h_slots));
    dq.alloc(T * Q_DIM * 2u);
    dg.alloc(T * Q_DIM * 2u);
    dk.alloc(T * KV_DIM * 2u);
    dv.alloc(T * KV_DIM * 2u);
    didx.alloc(T * IDX_QK * 2u);
    draw.alloc(16u * IDX_D * 2u);
    if (!check(loom_cuda_memset(stream, draw.ptr, 0, 16u * IDX_D * 2u) == 0,
               "qsa_qkv_prep_mrope_bf16 memset")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    if (!check(call_desc(ops->qsa_qkv_prep_mrope_bf16, stream,
                         LoomQkvPrepMropeDesc{
                             .fused_bf16 = df.ptr,
                             .q_norm_w_bf16 = dqn.ptr,
                             .k_norm_w_bf16 = dkn.ptr,
                             .mrope_pos3_dev = static_cast<const int32_t*>(dpos3.ptr),
                             .slot_map_opt = static_cast<const int32_t*>(dslots.ptr),
                             .num_tokens = T,
                             .num_q_heads = Hq,
                             .num_kv_heads = Hkv,
                             .head_dim = HD,
                             .rotary_dim = ROT,
                             .mrope_s1 = S1,
                             .mrope_s2 = S2,
                             .idx_q_dim = IDX_Q,
                             .idx_d = IDX_D,
                             .rope_theta = theta,
                             .eps = eps,
                             .q_out_bf16 = dq.ptr,
                             .gate_out_bf16 = dg.ptr,
                             .k_out_bf16 = dk.ptr,
                             .v_out_bf16 = dv.ptr,
                             .idx_qk_out_opt = didx.ptr,
                             .idx_k_raw_dst_opt = draw.ptr,
                         }) == 0,
               "qsa_qkv_prep_mrope_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    std::vector<uint16_t> hq(T * Q_DIM), hg(T * Q_DIM), hk(T * KV_DIM), hv(T * KV_DIM), hidx(T * IDX_QK),
        hraw(16u * IDX_D);
    if (!check(loom_cuda_memcpy_d2h(stream, hq.data(), dq.ptr, hq.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hg.data(), dg.ptr, hg.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hk.data(), dk.ptr, hk.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hv.data(), dv.ptr, hv.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hidx.data(), didx.ptr, hidx.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hraw.data(), draw.ptr, hraw.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_qkv_prep_mrope_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    auto ref_head = [&](const uint16_t* src, const uint16_t* nw, int32_t p0, int32_t p1, int32_t p2,
                        std::vector<float>& out) {
      out.resize(HD);
      double sq = 0.0;
      for (int32_t d = 0; d < HD; ++d) {
        const double v = bf16_to_f32_host(src[d]);
        sq += v * v;
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(sq / HD) + eps);
      std::vector<float> tmp(HD);
      for (int32_t d = 0; d < HD; ++d) {
        tmp[d] = bf16_to_f32_host(f32_to_bf16_rn_host(bf16_to_f32_host(src[d]) * inv * (1.0f + bf16_to_f32_host(nw[d]))));
        out[d] = tmp[d];
      }
      for (int32_t i = 0; i < ROT / 2; ++i) {
        const int32_t pos = mrope_select_pos_ref(p0, p1, p2, i, S1, S2);
        float s = 0.0f, c = 1.0f;
        rope_sincos_ref(pos, theta, i, ROT, s, c);
        out[i] = tmp[i] * c - tmp[i + ROT / 2] * s;
        out[i + ROT / 2] = tmp[i + ROT / 2] * c + tmp[i] * s;
      }
    };

    std::vector<float> ref_v;
    for (int32_t t = 0; t < T; ++t) {
      const uint16_t* row = h_fused.data() + static_cast<size_t>(t) * ALL_QSA;
      for (int32_t h = 0; h < Hq; ++h) {
        ref_head(row + static_cast<size_t>(h) * (2 * HD), h_qn.data(), h_pos3[t * 3 + 0], h_pos3[t * 3 + 1],
                 h_pos3[t * 3 + 2], ref_v);
        for (int32_t d = 0; d < HD; ++d) {
          check_close("qsa_prep_mrope_q", bf16_to_f32_host(hq[(static_cast<size_t>(t) * Hq + h) * HD + d]), ref_v[d],
                      2e-2f);
          if (!check(hg[(static_cast<size_t>(t) * Hq + h) * HD + d] == row[static_cast<size_t>(h) * (2 * HD) + HD + d],
                     "qsa_prep_mrope gate exact")) {
            loom_cuda_stream_destroy(stream);
            return 1;
          }
        }
      }
      for (int32_t h = 0; h < Hkv; ++h) {
        ref_head(row + 2 * Q_DIM + static_cast<size_t>(h) * HD, h_kn.data(), h_pos3[t * 3 + 0], h_pos3[t * 3 + 1],
                 h_pos3[t * 3 + 2], ref_v);
        for (int32_t d = 0; d < HD; ++d) {
          check_close("qsa_prep_mrope_k", bf16_to_f32_host(hk[(static_cast<size_t>(t) * Hkv + h) * HD + d]), ref_v[d],
                      2e-2f);
          if (!check(hv[(static_cast<size_t>(t) * Hkv + h) * HD + d] ==
                         row[2 * Q_DIM + KV_DIM + static_cast<size_t>(h) * HD + d],
                     "qsa_prep_mrope v exact")) {
            loom_cuda_stream_destroy(stream);
            return 1;
          }
        }
      }
      for (int32_t c = 0; c < IDX_QK; ++c) {
        const uint16_t exp = row[2 * Q_DIM + 2 * KV_DIM + c];
        if (!check(hidx[static_cast<size_t>(t) * IDX_QK + c] == exp, "qsa_prep_mrope idx_qk exact")) {
          loom_cuda_stream_destroy(stream);
          return 1;
        }
        if (c >= IDX_Q) {
          if (!check(hraw[static_cast<size_t>(h_slots[t]) * IDX_D + (c - IDX_Q)] == exp,
                     "qsa_prep_mrope idx_k_raw scatter exact")) {
            loom_cuda_stream_destroy(stream);
            return 1;
          }
        }
      }
    }

    /* 0-ULP parity with 1D qsa_qkv_prep_bf16 when p0 == p1 == p2 */
    const int32_t h_pos1[T] = {10, 42, 4096, 65539};
    int32_t h_pos3_eq[T * 3];
    for (int32_t t = 0; t < T; ++t) h_pos3_eq[t * 3 + 0] = h_pos3_eq[t * 3 + 1] = h_pos3_eq[t * 3 + 2] = h_pos1[t];
    DevBuf dpos1, dpos3eq, dq1, dg1, dk1, dv1;
    dpos1.upload(h_pos1, sizeof(h_pos1));
    dpos3eq.upload(h_pos3_eq, sizeof(h_pos3_eq));
    dq1.alloc(T * Q_DIM * 2u);
    dg1.alloc(T * Q_DIM * 2u);
    dk1.alloc(T * KV_DIM * 2u);
    dv1.alloc(T * KV_DIM * 2u);
    if (!check(call_desc(ops->qsa_qkv_prep_bf16, stream,
                         LoomQkvPrepDesc{.fused_bf16 = df.ptr,
                                         .q_norm_w_bf16 = dqn.ptr,
                                         .k_norm_w_bf16 = dkn.ptr,
                                         .pos_dev = static_cast<const int32_t*>(dpos1.ptr),
                                         .num_tokens = T,
                                         .num_q_heads = Hq,
                                         .num_kv_heads = Hkv,
                                         .head_dim = HD,
                                         .rotary_dim = ROT,
                                         .idx_q_dim = IDX_Q,
                                         .idx_d = IDX_D,
                                         .rope_theta = theta,
                                         .eps = eps,
                                         .q_out_bf16 = dq1.ptr,
                                         .gate_out_bf16 = dg1.ptr,
                                         .k_out_bf16 = dk1.ptr,
                                         .v_out_bf16 = dv1.ptr}) == 0 &&
                   call_desc(ops->qsa_qkv_prep_mrope_bf16, stream,
                             LoomQkvPrepMropeDesc{.fused_bf16 = df.ptr,
                                                  .q_norm_w_bf16 = dqn.ptr,
                                                  .k_norm_w_bf16 = dkn.ptr,
                                                  .mrope_pos3_dev = static_cast<const int32_t*>(dpos3eq.ptr),
                                                  .num_tokens = T,
                                                  .num_q_heads = Hq,
                                                  .num_kv_heads = Hkv,
                                                  .head_dim = HD,
                                                  .rotary_dim = ROT,
                                                  .mrope_s1 = S1,
                                                  .mrope_s2 = S2,
                                                  .idx_q_dim = IDX_Q,
                                                  .idx_d = IDX_D,
                                                  .rope_theta = theta,
                                                  .eps = eps,
                                                  .q_out_bf16 = dq.ptr,
                                                  .gate_out_bf16 = dg.ptr,
                                                  .k_out_bf16 = dk.ptr,
                                                  .v_out_bf16 = dv.ptr}) == 0,
               "qsa_qkv_prep 1D vs MRoPE exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hq1(T * Q_DIM), hk1(T * KV_DIM);
    if (!check(loom_cuda_memcpy_d2h(stream, hq1.data(), dq1.ptr, hq1.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hk1.data(), dk1.ptr, hk1.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hq.data(), dq.ptr, hq.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hk.data(), dk.ptr, hk.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_qkv_prep 1D vs MRoPE D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    if (!check(hq == hq1 && hk == hk1, "qsa_qkv_prep_mrope 0-ULP bit-exact parity with 1D qsa_qkv_prep")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    /* Negative bounds check: signed int32 overflow in idx_q_dim + idx_d MUST be rejected cleanly. */
    if (!check(call_desc(ops->qsa_qkv_prep_mrope_bf16, stream,
                         LoomQkvPrepMropeDesc{.fused_bf16 = df.ptr,
                                              .q_norm_w_bf16 = dqn.ptr,
                                              .k_norm_w_bf16 = dkn.ptr,
                                              .mrope_pos3_dev = static_cast<const int32_t*>(dpos3eq.ptr),
                                              .num_tokens = 1,
                                              .num_q_heads = Hq,
                                              .num_kv_heads = Hkv,
                                              .head_dim = HD,
                                              .rotary_dim = ROT,
                                              .mrope_s1 = S1,
                                              .mrope_s2 = S2,
                                              .idx_q_dim = std::numeric_limits<int32_t>::max(),
                                              .idx_d = 1,
                                              .rope_theta = theta,
                                              .eps = eps,
                                              .q_out_bf16 = dq.ptr,
                                              .gate_out_bf16 = dg.ptr,
                                              .k_out_bf16 = dk.ptr,
                                              .v_out_bf16 = dv.ptr}) != 0,
               "reject idx_q_dim + idx_d int32 overflow in qsa_qkv_prep_mrope_bf16")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
  }

  /* 2.8 & 2.9 qsa_compress_groups_mrope_bf16 (linear + ring) AND qsa_compress_groups_paged_mrope_bf16 */
  {
    const int32_t R = 4, D = 128, ROT = 64, S1 = 11, S2 = 10, PAGE_SZ = 16, GPP = PAGE_SZ / R;
    const int32_t G0 = 2, NG = 6; /* spans across page 0 (g=2,3) and page 1 (g=4,5,6,7) */
    const float theta = 10000000.0f, eps = 1e-6f;
    const int32_t TOTAL_RAW = (G0 + NG) * R;
    std::vector<uint16_t> h_raw(TOTAL_RAW * D), h_kn(D);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = f32_to_bf16_rn_host(0.4f * std::sin(0.019f * i + 0.3f));
    for (int32_t d = 0; d < D; ++d) h_kn[d] = f32_to_bf16_rn_host(0.1f * std::cos(0.05f * d));

    int32_t h_grp_p3[NG * 3] = {
        5, 6, 7,
        5, 8, 9,
        5, 10, 12,
        14, 14, 14,
        18, 18, 18,
        22, 22, 22,
    };

    /* Reference helper */
    auto ref_compress_group = [&](int32_t raw_tok0, int32_t p0, int32_t p1, int32_t p2, std::vector<float>& out) {
      out.resize(D);
      std::vector<float> pooled(D);
      double sq = 0.0;
      for (int32_t d = 0; d < D; ++d) {
        float sum = 0.0f;
        for (int32_t r = 0; r < R; ++r) sum += bf16_to_f32_host(h_raw[static_cast<size_t>(raw_tok0 + r) * D + d]);
        pooled[d] = bf16_to_f32_host(f32_to_bf16_rn_host(sum / static_cast<float>(R)));
        sq += static_cast<double>(pooled[d]) * static_cast<double>(pooled[d]);
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
      std::vector<float> normed(D);
      for (int32_t d = 0; d < D; ++d) {
        normed[d] = bf16_to_f32_host(f32_to_bf16_rn_host(pooled[d] * inv * (1.0f + bf16_to_f32_host(h_kn[d]))));
        out[d] = normed[d];
      }
      for (int32_t i = 0; i < ROT / 2; ++i) {
        const int32_t pos = mrope_select_pos_ref(p0, p1, p2, i, S1, S2);
        float s = 0.0f, c = 1.0f;
        rope_sincos_ref(pos, theta, i, ROT, s, c);
        out[i] = normed[i] * c - normed[i + ROT / 2] * s;
        out[i + ROT / 2] = normed[i + ROT / 2] * c + normed[i] * s;
      }
    };

    /* Contiguous linear MRoPE compress */
    DevBuf draw, dkn, dgp3, dgrp;
    draw.upload(h_raw.data(), h_raw.size() * 2u);
    dkn.upload(h_kn.data(), h_kn.size() * 2u);
    dgp3.upload(h_grp_p3, sizeof(h_grp_p3));
    dgrp.alloc(static_cast<size_t>(G0 + NG) * D * 2u);
    if (!check(loom_cuda_memset(stream, dgrp.ptr, 0, static_cast<size_t>(G0 + NG) * D * 2u) == 0,
               "qsa_compress_groups_mrope_bf16 memset")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    if (!check(ops->qsa_compress_groups_mrope_bf16(stream, draw.ptr, dkn.ptr,
                                                   static_cast<const int32_t*>(dgp3.ptr),
                                                   G0, NG, R, D, ROT, S1, S2, theta, eps, 0, dgrp.ptr) == 0,
               "qsa_compress_groups_mrope_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hgrp(static_cast<size_t>(G0 + NG) * D);
    if (!check(loom_cuda_memcpy_d2h(stream, hgrp.data(), dgrp.ptr, hgrp.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_compress_groups_mrope_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<float> ref_g;
    for (int32_t gi = 0; gi < NG; ++gi) {
      const int32_t g = G0 + gi;
      ref_compress_group(g * R, h_grp_p3[gi * 3 + 0], h_grp_p3[gi * 3 + 1], h_grp_p3[gi * 3 + 2], ref_g);
      for (int32_t d = 0; d < D; ++d) {
        check_close("qsa_compress_mrope", bf16_to_f32_host(hgrp[static_cast<size_t>(g) * D + d]), ref_g[d], 2e-2f);
      }
    }

    /* Paged MRoPE compress with scrambled physical pages {3, 1} */
    const int32_t NUM_PHYS_PAGES = 4, MAX_PAGES = 4;
    const int32_t pt[MAX_PAGES] = {3, 1, 0, 2};
    const int32_t req_slot[1] = {0};
    std::vector<uint16_t> h_raw_pool(NUM_PHYS_PAGES * PAGE_SZ * D, 0u);
    for (int32_t g = G0; g < G0 + NG; ++g) {
      const int32_t phys_p = pt[g / GPP];
      const int32_t g_in_p = g % GPP;
      std::memcpy(h_raw_pool.data() + static_cast<size_t>(phys_p * PAGE_SZ + g_in_p * R) * D,
                  h_raw.data() + static_cast<size_t>(g * R) * D,
                  static_cast<size_t>(R) * D * 2u);
    }
    DevBuf draw_pool, dpt, dreq, dgrp_pool;
    draw_pool.upload(h_raw_pool.data(), h_raw_pool.size() * 2u);
    dpt.upload(pt, sizeof(pt));
    dreq.upload(req_slot, sizeof(req_slot));
    dgrp_pool.alloc(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u);
    if (!check(loom_cuda_memset(stream, dgrp_pool.ptr, 0, static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u) == 0,
               "qsa_compress_groups_paged_mrope_bf16 memset")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    if (!check(call_desc(ops->qsa_compress_groups_paged_mrope_bf16, stream,
                         LoomQsaCompressPagedMropeDesc{
                             .idx_k_raw_pool = draw_pool.ptr,
                             .k_norm_w_bf16 = dkn.ptr,
                             .req_page_table = static_cast<const int32_t*>(dpt.ptr),
                             .req_slots = static_cast<const int32_t*>(dreq.ptr),
                             .grp_mrope_pos3_dev = static_cast<const int32_t*>(dgp3.ptr),
                             .g0 = G0,
                             .num_groups = NG,
                             .max_pages_per_seq = MAX_PAGES,
                             .page_size = PAGE_SZ,
                             .compress_ratio = R,
                             .head_dim = D,
                             .rotary_dim = ROT,
                             .mrope_s1 = S1,
                             .mrope_s2 = S2,
                             .rope_theta = theta,
                             .eps = eps,
                             .idx_k_grp_pool = dgrp_pool.ptr,
                         }) == 0,
               "qsa_compress_groups_paged_mrope_bf16 exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hgrp_pool(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D);
    if (!check(loom_cuda_memcpy_d2h(stream, hgrp_pool.data(), dgrp_pool.ptr, hgrp_pool.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_compress_groups_paged_mrope_bf16 D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    /* Paged MRoPE MUST match contiguous MRoPE 0-ULP bit-exact! */
    for (int32_t gi = 0; gi < NG; ++gi) {
      const int32_t g = G0 + gi;
      const int32_t phys_p = pt[g / GPP];
      const int32_t g_in_p = g % GPP;
      const size_t src_off = static_cast<size_t>(g) * D;
      const size_t dst_off = static_cast<size_t>(phys_p * GPP + g_in_p) * D;
      if (!check(std::memcmp(hgrp.data() + src_off, hgrp_pool.data() + dst_off, static_cast<size_t>(D) * 2u) == 0,
                 "qsa_compress_groups_paged_mrope 0-ULP parity vs contiguous mrope")) {
        loom_cuda_stream_destroy(stream);
        return 1;
      }
    }

    /* 0-ULP parity vs 1D qsa_compress_groups_ring_bf16 and qsa_compress_groups_paged_bf16 when p0==p1==p2 */
    const int32_t rope_off = -6;
    int32_t h_grp_p3_eq[NG * 3];
    for (int32_t gi = 0; gi < NG; ++gi) {
      const int32_t p = (G0 + gi) * R + rope_off;
      h_grp_p3_eq[gi * 3 + 0] = p;
      h_grp_p3_eq[gi * 3 + 1] = p;
      h_grp_p3_eq[gi * 3 + 2] = p;
    }
    DevBuf dgp3_eq, dgrp_1d, dgrp_m, dgrp_pool_1d, dgrp_pool_m;
    dgp3_eq.upload(h_grp_p3_eq, sizeof(h_grp_p3_eq));
    dgrp_1d.alloc(static_cast<size_t>(G0 + NG) * D * 2u);
    dgrp_m.alloc(static_cast<size_t>(G0 + NG) * D * 2u);
    dgrp_pool_1d.alloc(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u);
    dgrp_pool_m.alloc(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u);
    if (!check(loom_cuda_memset(stream, dgrp_1d.ptr, 0, static_cast<size_t>(G0 + NG) * D * 2u) == 0 &&
                   loom_cuda_memset(stream, dgrp_m.ptr, 0, static_cast<size_t>(G0 + NG) * D * 2u) == 0 &&
                   loom_cuda_memset(stream, dgrp_pool_1d.ptr, 0, static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u) == 0 &&
                   loom_cuda_memset(stream, dgrp_pool_m.ptr, 0, static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D * 2u) == 0,
               "qsa_compress 1D vs MRoPE memset")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    if (!check(ops->qsa_compress_groups_ring_bf16(stream, draw.ptr, dkn.ptr, G0, NG, R, D, ROT, theta, rope_off, eps,
                                                  0, dgrp_1d.ptr) == 0 &&
                   ops->qsa_compress_groups_mrope_bf16(stream, draw.ptr, dkn.ptr,
                                                       static_cast<const int32_t*>(dgp3_eq.ptr), G0, NG, R, D, ROT, S1,
                                                       S2, theta, eps, 0, dgrp_m.ptr) == 0 &&
                   call_desc(ops->qsa_compress_groups_paged_bf16, stream,
                             LoomQsaCompressPagedDesc{.idx_k_raw_pool = draw_pool.ptr,
                                                      .k_norm_w_bf16 = dkn.ptr,
                                                      .req_page_table = static_cast<const int32_t*>(dpt.ptr),
                                                      .req_slots = static_cast<const int32_t*>(dreq.ptr),
                                                      .g0 = G0,
                                                      .num_groups_or_tokens = NG,
                                                      .max_pages_per_seq = MAX_PAGES,
                                                      .page_size = PAGE_SZ,
                                                      .compress_ratio = R,
                                                      .head_dim = D,
                                                      .rotary_dim = ROT,
                                                      .rope_theta = theta,
                                                      .rope_pos_offset = rope_off,
                                                      .eps = eps,
                                                      .idx_k_grp_pool = dgrp_pool_1d.ptr}) == 0 &&
                   call_desc(ops->qsa_compress_groups_paged_mrope_bf16, stream,
                             LoomQsaCompressPagedMropeDesc{.idx_k_raw_pool = draw_pool.ptr,
                                                           .k_norm_w_bf16 = dkn.ptr,
                                                           .req_page_table = static_cast<const int32_t*>(dpt.ptr),
                                                           .req_slots = static_cast<const int32_t*>(dreq.ptr),
                                                           .grp_mrope_pos3_dev = static_cast<const int32_t*>(dgp3_eq.ptr),
                                                           .g0 = G0,
                                                           .num_groups = NG,
                                                           .max_pages_per_seq = MAX_PAGES,
                                                           .page_size = PAGE_SZ,
                                                           .compress_ratio = R,
                                                           .head_dim = D,
                                                           .rotary_dim = ROT,
                                                           .mrope_s1 = S1,
                                                           .mrope_s2 = S2,
                                                           .rope_theta = theta,
                                                           .eps = eps,
                                                           .idx_k_grp_pool = dgrp_pool_m.ptr}) == 0,
               "qsa_compress 1D vs MRoPE exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> h1d(static_cast<size_t>(G0 + NG) * D), hm(static_cast<size_t>(G0 + NG) * D);
    std::vector<uint16_t> hp1d(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D),
        hpm(static_cast<size_t>(NUM_PHYS_PAGES) * GPP * D);
    if (!check(loom_cuda_memcpy_d2h(stream, h1d.data(), dgrp_1d.ptr, h1d.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hm.data(), dgrp_m.ptr, hm.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hp1d.data(), dgrp_pool_1d.ptr, hp1d.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hpm.data(), dgrp_pool_m.ptr, hpm.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_compress D2H + sync")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    if (!check(h1d == hm, "qsa_compress_groups_mrope 0-ULP parity vs 1D linear compress") ||
        !check(hp1d == hpm, "qsa_compress_groups_paged_mrope 0-ULP parity vs 1D paged compress")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }

    /* Real wrapped ring-buffer test (raw_ring_cap = 16 -> wraps g=4,5,6,7 back into physical slots 0..15!). */
    const int32_t RING_CAP = 16; /* 4 groups of R=4; G0=3, NG=3 covers g=3 (slots 12..15), g=4 (0..3), g=5 (4..7) */
    const int32_t RG0 = 3, RNG = 3;
    std::vector<uint16_t> h_ring_raw(static_cast<size_t>(RING_CAP) * D, 0u);
    for (int32_t gi = 0; gi < RNG; ++gi) {
      const int32_t g = RG0 + gi;
      const int32_t phys_tok0 = (g * R) % RING_CAP;
      std::memcpy(h_ring_raw.data() + static_cast<size_t>(phys_tok0) * D,
                  h_raw.data() + static_cast<size_t>(g * R) * D,
                  static_cast<size_t>(R) * D * 2u);
    }
    int32_t h_ring_p3[RNG * 3];
    for (int32_t gi = 0; gi < RNG; ++gi) {
      const int32_t p = (RG0 + gi) * R + rope_off;
      h_ring_p3[gi * 3 + 0] = p;
      h_ring_p3[gi * 3 + 1] = p;
      h_ring_p3[gi * 3 + 2] = p;
    }
    DevBuf dring_raw, dring_p3, dring_1d, dring_m;
    dring_raw.upload(h_ring_raw.data(), h_ring_raw.size() * 2u);
    dring_p3.upload(h_ring_p3, sizeof(h_ring_p3));
    dring_1d.alloc(static_cast<size_t>(RG0 + RNG) * D * 2u);
    dring_m.alloc(static_cast<size_t>(RG0 + RNG) * D * 2u);
    if (!check(loom_cuda_memset(stream, dring_1d.ptr, 0, static_cast<size_t>(RG0 + RNG) * D * 2u) == 0 &&
                   loom_cuda_memset(stream, dring_m.ptr, 0, static_cast<size_t>(RG0 + RNG) * D * 2u) == 0,
               "qsa_compress wrapped ring memset")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    if (!check(ops->qsa_compress_groups_ring_bf16(stream, dring_raw.ptr, dkn.ptr, RG0, RNG, R, D, ROT, theta,
                                                  rope_off, eps, RING_CAP, dring_1d.ptr) == 0 &&
                   ops->qsa_compress_groups_mrope_bf16(stream, dring_raw.ptr, dkn.ptr,
                                                       static_cast<const int32_t*>(dring_p3.ptr), RG0, RNG, R, D, ROT,
                                                       S1, S2, theta, eps, RING_CAP, dring_m.ptr) == 0,
               "qsa_compress wrapped ring exec")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    std::vector<uint16_t> hr1d(static_cast<size_t>(RG0 + RNG) * D), hrm(static_cast<size_t>(RG0 + RNG) * D);
    if (!check(loom_cuda_memcpy_d2h(stream, hr1d.data(), dring_1d.ptr, hr1d.size() * 2u) == 0 &&
                   loom_cuda_memcpy_d2h(stream, hrm.data(), dring_m.ptr, hrm.size() * 2u) == 0 &&
                   loom_cuda_stream_sync(stream) == 0,
               "qsa_compress wrapped ring D2H + sync") ||
        !check(hr1d == hrm, "qsa_compress_groups_mrope wrapped ring 0-ULP parity vs 1D ring")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
    for (int32_t gi = 0; gi < RNG; ++gi) {
      const int32_t g = RG0 + gi;
      ref_compress_group(g * R, h_ring_p3[gi * 3 + 0], h_ring_p3[gi * 3 + 1], h_ring_p3[gi * 3 + 2], ref_g);
      for (int32_t d = 0; d < D; ++d) {
        check_close("qsa_compress_wrapped_ring_ref", bf16_to_f32_host(hrm[static_cast<size_t>(g) * D + d]), ref_g[d],
                    2e-2f);
      }
    }

    /* Negative bounds validation: invalid g0, unaligned raw_ring_cap, and out-of-range paged groups MUST fail! */
    if (!check(ops->qsa_compress_groups_mrope_bf16(stream, draw.ptr, dkn.ptr,
                                                   static_cast<const int32_t*>(dgp3.ptr), -1, 1, R, D, ROT, S1, S2,
                                                   theta, eps, 0, dgrp.ptr) != 0,
               "reject negative g0 in qsa_compress_groups_mrope") ||
        !check(ops->qsa_compress_groups_mrope_bf16(stream, draw.ptr, dkn.ptr,
                                                   static_cast<const int32_t*>(dgp3.ptr), 1, 1, R, D, ROT, S1, S2,
                                                   theta, eps, 6, dgrp.ptr) != 0,
               "reject unaligned raw_ring_cap in qsa_compress_groups_mrope") ||
        !check(call_desc(ops->qsa_compress_groups_paged_mrope_bf16, stream,
                         LoomQsaCompressPagedMropeDesc{.idx_k_raw_pool = draw_pool.ptr,
                                                       .k_norm_w_bf16 = dkn.ptr,
                                                       .req_page_table = static_cast<const int32_t*>(dpt.ptr),
                                                       .req_slots = static_cast<const int32_t*>(dreq.ptr),
                                                       .grp_mrope_pos3_dev = static_cast<const int32_t*>(dgp3.ptr),
                                                       .g0 = MAX_PAGES * GPP,
                                                       .num_groups = 1,
                                                       .max_pages_per_seq = MAX_PAGES,
                                                       .page_size = PAGE_SZ,
                                                       .compress_ratio = R,
                                                       .head_dim = D,
                                                       .rotary_dim = ROT,
                                                       .mrope_s1 = S1,
                                                       .mrope_s2 = S2,
                                                       .rope_theta = theta,
                                                       .eps = eps,
                                                       .idx_k_grp_pool = dgrp_pool.ptr}) != 0,
               "reject out-of-bounds paged group range in qsa_compress_groups_paged_mrope")) {
      loom_cuda_stream_destroy(stream);
      return 1;
    }
  }

  loom_cuda_stream_destroy(stream);
  return (g_fail == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  bool run_unit = true;
  bool run_gpu = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--unit-only") == 0) {
      run_unit = true;
      run_gpu = false;
    } else if (std::strcmp(argv[i], "--gpu-only") == 0) {
      run_unit = false;
      run_gpu = true;
    }
  }
  if (run_unit) {
    if (!test_smart_resize_and_geometry()) return 1;
    if (!test_preprocess_rgb_to_patches()) return 1;
    if (!test_build_rot_pos_emb()) return 1;
    if (!test_validate_config()) return 1;
    if (!test_mrope_geometry_and_aligned_end()) return 1;
  }
  if (run_gpu) {
    const int gpu_rc = test_gpu_kernels();
    if (gpu_rc == 77 && !run_unit) return 77;
    if (gpu_rc != 0 && gpu_rc != 77) return 1;
  }
  if (g_fail > 0) {
    std::fprintf(stderr, "FAILED [test_qwen4_vision] with %d failures\n", g_fail);
    return 1;
  }
  std::printf("[Test] ALL Qwen4 vision & 3D MRoPE checks PASSED!\n");
  return 0;
}
