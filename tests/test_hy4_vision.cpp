#include "engram/engram_hash.hpp"
#include "loom.h"
#include "memory/kv_prefix_cache.hpp"
#include "memory/shuttle_pager.hpp"
#include "models/hy4_flash/hy4_internal.hpp"
#include "models/model.hpp"
#include "runtime/gpu_types.hpp"
#include "vision/hy4_vision_encoder.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using loom::runtime::bf16_to_f32_host;

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
  }
  return true;
}

bool test_smart_resize_and_geometry() {
  using loom::vision::Hy4VisionConfig;
  using loom::vision::Hy4VisionEncoder;
  using loom::vision::Hy4VisionImageGeometry;

  // Parity matrix mirrored verbatim in `server/api/src/vision.rs::smart_resize_matches_hy4_reference_cases`.
  struct SmartResizeCase {
    int32_t h;
    int32_t w;
    bool ok;
    int32_t exp_h;
    int32_t exp_w;
    int32_t exp_tok_nl;
    const char* name;
  };
  const SmartResizeCase cases[] = {
      {64, 64, true, 64, 64, 6, "exact 64x64"},
      {48, 80, true, 64, 64, 6, "tie-to-even 48x80 -> 64x64"},
      {112, 112, true, 128, 128, 20, "tie-to-even 112x112 -> 128x128"},
      {16, 16, true, 64, 64, 6, "upscale 16x16 -> 64x64"},
      {4096, 4096, true, 2048, 2048, 4160, "downscale 4096x4096 -> 2048x2048"},
      {224, 224, true, 224, 224, 56, "exact 224x224"},
      {128, 64, true, 128, 64, 12, "portrait 128x64"},
      {64, 128, true, 64, 128, 10, "landscape 64x128"},
      {10, 2001, false, 0, 0, 0, "reject >200 aspect ratio"},
      {0, 64, false, 0, 0, 0, "reject zero dim"},
  };

  Hy4VisionConfig cfg{};
  for (const auto& tc : cases) {
    int32_t rh = 0, rw = 0;
    const bool got = Hy4VisionEncoder::smart_resize(tc.h, tc.w, 32, 4096, 4194304, rh, rw);
    if (!check(got == tc.ok, tc.name)) return false;
    if (tc.ok) {
      Hy4VisionImageGeometry g{};
      if (!check(rh == tc.exp_h && rw == tc.exp_w &&
                     Hy4VisionEncoder::compute_image_geometry(tc.w, tc.h, cfg, g) &&
                     g.resized_height == tc.exp_h && g.resized_width == tc.exp_w &&
                     g.num_tokens == tc.exp_tok_nl,
                 tc.name)) {
        return false;
      }
    }
  }

  Hy4VisionImageGeometry g{};
  if (!check(Hy4VisionEncoder::compute_image_geometry(224, 224, cfg, g) &&
                 g.grid_h == 14 && g.grid_w == 14 && g.merged_h == 7 && g.merged_w == 7 &&
                 g.token_rows == 7 && g.token_cols == 8 && g.num_tokens == 56,
             "224x224 geometry with image_newline")) return false;

  cfg.use_image_newline_token = false;
  if (!check(Hy4VisionEncoder::compute_image_geometry(224, 224, cfg, g) &&
                 g.token_rows == 7 && g.token_cols == 7 && g.num_tokens == 49,
             "224x224 geometry without image_newline")) return false;
  return true;
}

bool test_preprocess_rgb_to_patches() {
  using loom::vision::Hy4VisionConfig;
  using loom::vision::Hy4VisionEncoder;
  using loom::vision::Hy4VisionImageGeometry;

  Hy4VisionConfig cfg{};
  // Constant RGB image: R=255 -> +1.0, G=128 -> ~0.00392, B=0 -> -1.0
  const uint32_t W = 64, H = 64;
  std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
  for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
    rgb[i * 3u + 0u] = 255u;
    rgb[i * 3u + 1u] = 128u;
    rgb[i * 3u + 2u] = 0u;
  }
  std::vector<uint16_t> patches;
  Hy4VisionImageGeometry geom{};
  if (!check(Hy4VisionEncoder::preprocess_rgb_to_patches_bf16(rgb.data(), W, H, cfg, patches, geom),
             "preprocess constant 64x64")) return false;
  const size_t patch_elems = static_cast<size_t>(cfg.num_channels) * cfg.patch_size * cfg.patch_size;
  if (!check(patches.size() == static_cast<size_t>(geom.grid_h) * geom.grid_w * patch_elems,
             "patches element count")) return false;
  const size_t plane = static_cast<size_t>(cfg.patch_size) * cfg.patch_size;
  for (size_t p = 0; p < static_cast<size_t>(geom.grid_h) * geom.grid_w; ++p) {
    const uint16_t* row = patches.data() + p * patch_elems;
    for (size_t k = 0; k < plane; ++k) {
      const float r = bf16_to_f32_host(row[0 * plane + k]);
      const float g = bf16_to_f32_host(row[1 * plane + k]);
      const float b = bf16_to_f32_host(row[2 * plane + k]);
      if (!check(std::fabs(r - 1.0f) < 1e-2f &&
                     std::fabs(g - ((128.0f / 255.0f - 0.5f) / 0.5f)) < 2e-2f &&
                     std::fabs(b - (-1.0f)) < 1e-2f,
                 "constant RGB channel-major (c, py, px) values")) return false;
    }
  }

  // Non-trivial downscale (192x128 -> 192x128 or 300x200 -> 288x192) horizontal gradient monotonicity
  const uint32_t W2 = 300, H2 = 200;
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
  if (!check(Hy4VisionEncoder::preprocess_rgb_to_patches_bf16(grad.data(), W2, H2, cfg, patches, geom),
             "preprocess gradient 300x200")) return false;
  // Leftmost patch pixel should be close to -1.0, rightmost patch pixel close to +1.0
  const float left_val = bf16_to_f32_host(patches[0]);
  const size_t right_patch_idx = static_cast<size_t>(geom.grid_w - 1);
  const float right_val = bf16_to_f32_host(patches[right_patch_idx * patch_elems + (cfg.patch_size - 1)]);
  if (!check(left_val < -0.85f && right_val > 0.85f, "bicubic gradient left/right polarity")) return false;

  // Pillow-exact intermediate uint8 saturation check: 2x2 impulse [255, 0; 0, 0] -> 64x64.
  // Without horizontal uint8 clamping, bicubic overshoot (~286.6) yields pixel (0, 21) ~= 250;
  // with Pillow uint8 intermediate saturation, pixel (0, 21) ~= 222 (~0.74 normalized).
  std::vector<uint8_t> imp(2u * 2u * 3u, 0u);
  imp[0] = 255u; imp[1] = 255u; imp[2] = 255u;
  patches.clear();
  if (!check(Hy4VisionEncoder::preprocess_rgb_to_patches_bf16(imp.data(), 2u, 2u, cfg, patches, geom),
             "preprocess 2x2 impulse -> 64x64")) return false;
  // Pixel (x=0, y=21) -> patch row 1 (y=16..31), patch col 0, py=5, px=0
  const size_t p_idx = static_cast<size_t>(1) * geom.grid_w + 0;
  const float norm_y21 = bf16_to_f32_host(patches[p_idx * patch_elems + 5 * cfg.patch_size + 0]);
  const float u8_y21 = (norm_y21 * 0.5f + 0.5f) * 255.0f;
  if (!check(u8_y21 > 210.0f && u8_y21 < 235.0f,
             "bicubic 2x2 impulse matches Pillow uint8 intermediate saturation (~222)")) return false;

  // validate_config rejects malformed/overflowing/unsupported vision configs
  {
    Hy4VisionConfig bad = cfg;
    bad.rms_norm_eps = 0.0f;
    if (!check(!Hy4VisionEncoder::validate_config(bad), "reject zero rms_norm_eps")) return false;
    bad = cfg;
    bad.image_std[1] = 0.0f;
    if (!check(!Hy4VisionEncoder::validate_config(bad), "reject zero image_std")) return false;
    bad = cfg;
    bad.spatial_merge_size = 65536;
    if (!check(!Hy4VisionEncoder::validate_config(bad), "reject huge spatial_merge_size")) return false;
    bad = cfg;
    bad.hidden_act = "silu";
    if (!check(!Hy4VisionEncoder::validate_config(bad), "reject unsupported hidden_act")) return false;
    bad = cfg;
    bad.interpolate_mode = "bicubic";
    if (!check(!Hy4VisionEncoder::validate_config(bad), "reject unsupported interpolate_mode")) return false;
  }
  return true;
}

bool test_engram_visual_token_masking() {
  using loom::blocks::EngramHasher;

  EngramHasher hasher;
  std::vector<int32_t> lut(2048);
  for (size_t i = 0; i < lut.size(); ++i) lut[i] = static_cast<int32_t>(i + 1);
  const std::vector<uint32_t> layer_ids = {2u};
  const std::vector<std::vector<int64_t>> primes = {
      {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049},
  };
  if (!check(hasher.init(lut.data(), lut.size(), /*vocab_size=*/2048, /*pad_token_id=*/0,
                         /*max_ngram=*/3, /*n_heads=*/4, /*seed=*/42, layer_ids, primes),
             "EngramHasher init")) return false;
  hasher.set_visual_token_ids(/*image_token_id=*/1200, /*video_token_id=*/1201);
  const auto* lcfg = hasher.find_by_0based_layer(1u);
  if (!check(lcfg != nullptr, "find_by_0based_layer")) return false;

  // Sequence: [10, 20, 1200 (img), 1200 (img), 1201 (vid), 30, 40]
  const int32_t tokens[] = {10, 20, 1200, 1200, 1201, 30, 40};
  const int32_t T = 7;
  const int32_t cols = hasher.num_hash_cols();
  std::vector<int32_t> buckets(static_cast<size_t>(T) * cols, 0);
  hasher.compute_hashes(*lcfg, tokens, T, /*chunk_start_pos=*/0, nullptr, 0, buckets.data());

  // Visual tokens (indices 2, 3, 4) MUST all be masked to -1
  for (int32_t t : {2, 3, 4}) {
    for (int32_t c = 0; c < cols; ++c) {
      if (!check(buckets[static_cast<size_t>(t) * cols + c] == -1, "visual token masked to -1"))
        return false;
    }
  }
  // Subsequent text token (index 5 = token 30) MUST still hash using the real preceding visual tokens
  // (compare against a fresh hasher without visual masking!)
  EngramHasher plain_hasher;
  if (!check(plain_hasher.init(lut.data(), lut.size(), 2048, 0, 3, 4, 42, layer_ids, primes),
             "plain EngramHasher init")) return false;
  const auto* plain_lcfg = plain_hasher.find_by_0based_layer(1u);
  std::vector<int32_t> plain_buckets(static_cast<size_t>(T) * cols, 0);
  plain_hasher.compute_hashes(*plain_lcfg, tokens, T, 0, nullptr, 0, plain_buckets.data());
  for (int32_t t : {0, 1, 5, 6}) {
    for (int32_t c = 0; c < cols; ++c) {
      if (!check(buckets[static_cast<size_t>(t) * cols + c] ==
                     plain_buckets[static_cast<size_t>(t) * cols + c],
                 "text token hash parity with visual tokens in history")) return false;
    }
  }
  return true;
}

bool test_mrope_geometry_multi_image() {
  loom::SeqState seq{};
  // Prompt layout:
  //   0..3  : text (4 tokens) + <image_start> at pos 4
  //   5..10 : Image 0 (2 rows x 3 cols = 6 tokens)
  //   11..13: <image_end> (11), text (12), <image_start> (13)
  //   14..25: Image 1 (4 rows x 3 cols = 12 tokens)
  //   26..29: <image_end> (26), text (27..29)
  loom::SeqState::VisionSpan sp0{};
  sp0.token_offset = 5;
  sp0.num_tokens = 6;
  sp0.grid_rows = 2;
  sp0.grid_cols = 3;
  loom::SeqState::VisionSpan sp1{};
  sp1.token_offset = 14;
  sp1.num_tokens = 12;
  sp1.grid_rows = 4;
  sp1.grid_cols = 3;
  seq.vision_spans = {sp0, sp1};
  seq.mrope_position_delta = (std::max(2, 3) - 6) + (std::max(4, 3) - 12);  // -3 + -8 = -11

  int32_t p3[3] = {};
  // Before Image 0
  seq.mrope_pos_for(4, p3);
  if (!check(p3[0] == 4 && p3[1] == 4 && p3[2] == 4, "pos 4 before img0")) return false;
  // Inside Image 0: base=5, rows=2, cols=3
  seq.mrope_pos_for(5, p3);
  if (!check(p3[0] == 5 && p3[1] == 5 && p3[2] == 5, "img0 (0,0)")) return false;
  seq.mrope_pos_for(7, p3);  // rel=2 -> row 0, col 2 (newline)
  if (!check(p3[0] == 5 && p3[1] == 5 && p3[2] == 7, "img0 (0,2)")) return false;
  seq.mrope_pos_for(10, p3);  // rel=5 -> row 1, col 2
  if (!check(p3[0] == 5 && p3[1] == 6 && p3[2] == 7, "img0 (1,2)")) return false;
  // Between Image 0 and Image 1: shift = -3, so pos 11 -> 8 (= 5 + max(2,3))
  seq.mrope_pos_for(11, p3);
  if (!check(p3[0] == 8 && p3[1] == 8 && p3[2] == 8, "pos 11 after img0")) return false;
  seq.mrope_pos_for(13, p3);
  if (!check(p3[0] == 10 && p3[1] == 10 && p3[2] == 10, "pos 13 before img1")) return false;
  // Inside Image 1: base = 14 + (-3) = 11, rows=4, cols=3
  seq.mrope_pos_for(14, p3);
  if (!check(p3[0] == 11 && p3[1] == 11 && p3[2] == 11, "img1 (0,0)")) return false;
  seq.mrope_pos_for(25, p3);  // rel=11 -> row 3, col 2
  if (!check(p3[0] == 11 && p3[1] == 14 && p3[2] == 13, "img1 (3,2)")) return false;
  // After Image 1: shift = -11, so pos 26 -> 15 (= 11 + max(4,3))
  seq.mrope_pos_for(26, p3);
  if (!check(p3[0] == 15 && p3[1] == 15 && p3[2] == 15, "pos 26 after img1")) return false;
  // Decode pos 30 -> 30 + mrope_position_delta = 19
  seq.mrope_pos_for(30, p3);
  if (!check(p3[0] == 19 && p3[1] == 19 && p3[2] == 19 && 30 + seq.mrope_position_delta == 19,
             "decode pos 30 matches pos + mrope_position_delta")) return false;
  return true;
}

bool test_c_api_vision_validation() {
  LoomEngineConfig cfg{};
  cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
  cfg.set_flags = LOOM_CFG_HAS_MAX_LAYERS | LOOM_CFG_HAS_CPU_CORES;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 2;
  cfg.dummy_weights = true;

  LoomEngineHandle handle = nullptr;
  LoomModelCapabilities caps{};
  if (!check(loom_engine_init(&cfg, &handle, &caps) == LOOM_OK && handle != nullptr,
             "dummy loom_engine_init")) return false;

  // 1. Bad struct_size rejected
  LoomVisionConfig vcfg{};
  vcfg.struct_size = 8u;
  if (!check(loom_engine_get_vision_config(handle, &vcfg) == LOOM_ERR_INVALID_ARG,
             "vision_config rejects too-small struct_size")) {
    loom_engine_shutdown(handle);
    return false;
  }
  // 2. Valid struct_size succeeds and reports disabled on mock engine
  vcfg.struct_size = LOOM_VISION_CONFIG_V1_SIZE;
  if (!check(loom_engine_get_vision_config(handle, &vcfg) == LOOM_OK &&
                 vcfg.struct_size == LOOM_VISION_CONFIG_V1_SIZE && vcfg.enabled == 0u,
             "vision_config reports disabled on dummy engine")) {
    loom_engine_shutdown(handle);
    return false;
  }
  // 3. Unknown seq_id rejected with LOOM_ERR_NOT_FOUND
  if (!check(loom_seq_set_images(handle, 9999u, nullptr, 0u) == LOOM_ERR_NOT_FOUND,
             "set_images rejects unknown seq_id")) {
    loom_engine_shutdown(handle);
    return false;
  }
  // 4. Live sequence: clear succeeds, non-empty rejected on non-vision engine, NULL+nonzero rejected
  uint32_t matched = 0;
  if (!check(loom_seq_create(handle, 1u, nullptr, 0u, &matched) == LOOM_OK, "loom_seq_create")) {
    loom_engine_shutdown(handle);
    return false;
  }
  if (!check(loom_seq_set_images(handle, 1u, nullptr, 0u) == LOOM_OK, "set_images clear no-op") ||
      !check(loom_seq_set_images(handle, 1u, nullptr, 1u) == LOOM_ERR_INVALID_ARG,
             "set_images NULL with num_images>0 rejected")) {
    loom_engine_shutdown(handle);
    return false;
  }
  std::vector<uint8_t> rgb(32u * 32u * 3u, 128u);
  LoomImageInput img{};
  img.rgb_bytes = rgb.data();
  img.width = 32u;
  img.height = 32u;
  img.token_offset = 1u;
  img.num_tokens = 6u;
  const LoomStatus st = loom_seq_set_images(handle, 1u, &img, 1u);
  if (!check(st == LOOM_ERR_UNSUPPORTED_MODEL || st == LOOM_ERR_INVALID_ARG,
             "set_images rejects non-empty on dummy non-vision engine")) {
    loom_engine_shutdown(handle);
    return false;
  }

  // 5. After advancing sequence past pos 0, even clearing images MUST fail with LOOM_ERR_INVALID_ARG.
  const int32_t prompt_tok = 42;
  LoomUnifiedSeqDesc sd{};
  sd.seq_id = 1u;
  sd.token_offset = 0u;
  sd.num_tokens = 1u;
  sd.pos_offset = 0u;
  sd.is_prefill_chunk = true;
  sd.emit_next_token = true;
  sd.sampling.top_p = 1.0f;
  sd.sampling.top_k = 1;
  LoomUnifiedBatchDesc ubatch{};
  ubatch.num_seqs = 1u;
  ubatch.seqs = &sd;
  ubatch.total_input_tokens = 1u;
  ubatch.token_ids = &prompt_tok;
  uint32_t acc_cnt = 0u;
  std::vector<int32_t> acc_toks(static_cast<size_t>(caps.max_draft_k) + 1u, 0);
  LoomStepOutput step_out{};
  step_out.num_seqs = 1u;
  step_out.accepted_counts = &acc_cnt;
  step_out.accepted_tokens = acc_toks.data();
  if (!check(loom_step_unified(handle, &ubatch, &step_out) == LOOM_OK, "step_unified advances mock seq") ||
      !check(loom_seq_set_images(handle, 1u, nullptr, 0u) == LOOM_ERR_INVALID_ARG,
             "set_images rejects pos > 0 even when clearing")) {
    loom_engine_shutdown(handle);
    return false;
  }

  // 6. Prefix-cache match advances kv_len > 0 at creation; set_images MUST reject immediately.
  {
    uint32_t m0 = 0;
    if (!check(loom_seq_create(handle, 2u, nullptr, 0u, &m0) == LOOM_OK, "create seq2 for prefix")) {
      loom_engine_shutdown(handle);
      return false;
    }
    constexpr uint32_t kBlk = loom::blocks::KvPrefixCache::kBlockTokens;
    std::vector<int32_t> pblk(kBlk, 7);
    LoomUnifiedSeqDesc sd2{};
    sd2.seq_id = 2u;
    sd2.token_offset = 0u;
    sd2.num_tokens = kBlk;
    sd2.pos_offset = 0u;
    sd2.is_prefill_chunk = true;
    sd2.emit_next_token = true;
    sd2.sampling.top_p = 1.0f;
    sd2.sampling.top_k = 1;
    LoomUnifiedBatchDesc ub2{};
    ub2.num_seqs = 1u;
    ub2.seqs = &sd2;
    ub2.total_input_tokens = kBlk;
    ub2.token_ids = pblk.data();
    uint32_t ac2 = 0u;
    LoomStepOutput so2{};
    so2.num_seqs = 1u;
    so2.accepted_counts = &ac2;
    so2.accepted_tokens = acc_toks.data();
    if (!check(loom_step_unified(handle, &ub2, &so2) == LOOM_OK, "prefill seq2")) {
      loom_engine_shutdown(handle);
      return false;
    }
    loom_seq_release(handle, 2u, true);

    const auto hashes = loom::blocks::KvPrefixCache::compute_block_hashes(pblk.data(), pblk.size());
    uint32_t m3 = 0;
    if (!check(!hashes.empty() &&
                   loom_seq_create(handle, 3u, hashes.data(), static_cast<uint32_t>(hashes.size()),
                                   &m3) == LOOM_OK &&
                   m3 == kBlk,
               "seq3 hits published prefix block") ||
        !check(loom_seq_set_images(handle, 3u, nullptr, 0u) == LOOM_ERR_INVALID_ARG,
               "set_images rejects sequence with matched prefix (kv_len > 0)")) {
      loom_engine_shutdown(handle);
      return false;
    }
    loom_seq_release(handle, 3u, false);
  }

  loom_seq_release(handle, 1u, false);
  loom_engine_shutdown(handle);
  return true;
}

class TextOnlyProbeModel final : public loom::ILoomModel {
 public:
  LoomStatus load(const LoomEngineConfig&) override { return LOOM_OK; }
  LoomModelCapabilities capabilities() const override { return {}; }
  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t*,
                             uint32_t,
                             uint32_t* out_matched) override {
    if (out_matched) *out_matched = 0;
    seq_kv_len_ = 0;
    active_seq_ = seq_id;
    has_seq_ = true;
    return LOOM_OK;
  }
  void release_sequence(uint64_t seq_id, bool) override {
    if (has_seq_ && active_seq_ == seq_id) has_seq_ = false;
  }
  bool has_sequence(uint64_t seq_id) const override { return has_seq_ && active_seq_ == seq_id; }
  bool sequence_is_at_start(uint64_t seq_id) const override {
    return has_sequence(seq_id) && seq_kv_len_ == 0;
  }
  LoomStatus prefill_chunk(const LoomPrefillBatchDesc&,
                           const LoomSamplingParams&,
                           int32_t*) override {
    seq_kv_len_ += 4;
    return LOOM_OK;
  }
  LoomStatus decode_verify(const LoomDecodeBatchDesc&, LoomStepOutput*) override {
    seq_kv_len_ += 1;
    return LOOM_OK;
  }
  LoomStatus step_unified(const LoomUnifiedBatchDesc&, LoomStepOutput*) override {
    seq_kv_len_ += 4;
    return LOOM_OK;
  }
  void advance_kv(int32_t delta) { seq_kv_len_ += delta; }

 private:
  bool has_seq_ = false;
  uint64_t active_seq_ = 0;
  int32_t seq_kv_len_ = 0;
};

bool test_base_model_set_sequence_images_and_shuttle_host_reserve() {
  // 1. Direct verification of base ILoomModel::set_sequence_images contract on a text-only model.
  TextOnlyProbeModel text_model;
  LoomImageInput dummy_img{};
  if (!check(text_model.set_sequence_images(1u, nullptr, 0u) == LOOM_ERR_NOT_FOUND,
             "base ILoomModel rejects unknown seq_id")) return false;
  uint32_t matched = 0;
  if (!check(text_model.create_sequence(1u, nullptr, 0u, &matched) == LOOM_OK,
             "TextOnlyProbeModel create_sequence")) return false;
  if (!check(text_model.set_sequence_images(1u, nullptr, 0u) == LOOM_OK,
             "base ILoomModel allows clear at pos == 0")) return false;
  if (!check(text_model.set_sequence_images(1u, &dummy_img, 1u) == LOOM_ERR_UNSUPPORTED_MODEL,
             "base ILoomModel rejects image attachment on text-only model at pos == 0")) return false;
  text_model.advance_kv(8);
  if (!check(text_model.set_sequence_images(1u, nullptr, 0u) == LOOM_ERR_INVALID_ARG,
             "base ILoomModel rejects clear after prefill (pos > 0)")) return false;
  if (!check(text_model.set_sequence_images(1u, &dummy_img, 1u) == LOOM_ERR_INVALID_ARG,
             "base ILoomModel rejects image attachment after prefill (pos > 0)")) return false;

  // 2. Verify ShuttlePager deducts extra_host_reserve_bytes unconditionally from discrete-GPU
  //    host RAM budget even when the dense backbone fits completely inside L1 VRAM.
  loom::memory::ShuttleProfile hw{};
  hw.unified_memory = false;
  hw.l1_total_bytes = 32ULL * 1024 * 1024 * 1024;
  hw.l1_budget_bytes = 24ULL * 1024 * 1024 * 1024;
  hw.l2_total_bytes = 96ULL * 1024 * 1024 * 1024;
  hw.l2_budget_bytes = 64ULL * 1024 * 1024 * 1024;
  loom::memory::ShuttlePager pager;
  pager.init(hw);

  const uint64_t backbone = 6ULL * 1024 * 1024 * 1024;    // fits cleanly in 24 GiB L1 -> spilled=0
  const uint64_t experts = 120ULL * 1024 * 1024 * 1024;   // requires 3-tier L2+L3 budget
  const uint64_t vision_host = 960ULL * 1024 * 1024;      // ~0.94 GiB host-resident ViT weights
  const uint64_t base_ram = pager.recommended_loader_expert_ram_budget(backbone, experts, 0ULL);
  const uint64_t with_vis_ram =
      pager.recommended_loader_expert_ram_budget(backbone, experts, vision_host);
  if (!check(base_ram > with_vis_ram && (base_ram - with_vis_ram) == vision_host,
             "discrete GPU ShuttlePager deducts extra_host_reserve_bytes even when backbone fits in L1")) {
    return false;
  }

  // 3. Low-budget fallback MUST stay clamped to remaining L2 capacity after all reserves (never
  //    returning more than l2_budget - non_expert_reserve when >= 512 MiB remains).
  loom::memory::ShuttleProfile tight_hw{};
  tight_hw.unified_memory = false;
  tight_hw.l1_total_bytes = 8ULL * 1024 * 1024 * 1024;
  tight_hw.l1_budget_bytes = 8ULL * 1024 * 1024 * 1024;
  tight_hw.l2_total_bytes = 8ULL * 1024 * 1024 * 1024;
  tight_hw.l2_budget_bytes = 6ULL * 1024 * 1024 * 1024;
  loom::memory::ShuttlePager tight_pager;
  tight_pager.init(tight_hw);
  // Backbone 5 GiB on 8 GiB L1 -> fits (5 + 2.2 <= 8 GiB) => spilled=0; kv_reserve=2 GiB;
  // extra_host_reserve=3 GiB => remaining = 6 - 5 = 1 GiB (<= 2 GiB fallback threshold).
  const uint64_t tight_extra = 3ULL * 1024 * 1024 * 1024;
  const uint64_t tight_budget =
      tight_pager.recommended_loader_expert_ram_budget(5ULL * 1024 * 1024 * 1024, experts, tight_extra);
  if (!check(tight_budget == (1ULL * 1024 * 1024 * 1024),
             "low-budget fallback clamps strictly to remaining L2 after extra_host_reserve_bytes")) {
    return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!test_smart_resize_and_geometry()) return 1;
  if (!test_preprocess_rgb_to_patches()) return 1;
  if (!test_engram_visual_token_masking()) return 1;
  if (!test_mrope_geometry_multi_image()) return 1;
  if (!test_c_api_vision_validation()) return 1;
  if (!test_base_model_set_sequence_images_and_shuttle_host_reserve()) return 1;
  std::printf("PASS: test_hy4_vision (6/6 suites)\n");
  return 0;
}
