#include "models/muse_glimmer/muse_glimmer_internal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace loom {

namespace {

bool read_file_str(const std::string& path, std::string& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

template <typename T>
T j_num(const runtime::JsonVal* obj, const char* key, T def_v) {
  if (!obj) return def_v;
  const auto* v = obj->get(key);
  return (v && v->is_num()) ? static_cast<T>(v->num()) : def_v;
}

bool j_bool(const runtime::JsonVal* obj, const char* key, bool def_v) {
  if (!obj) return def_v;
  const auto* v = obj->get(key);
  return (v && v->is_bool()) ? v->boolean() : def_v;
}

float read_f32_scalar_meta(const blocks::SafetensorsLoader& ldr, const std::string& name, bool* out_found = nullptr) {
  if (out_found) *out_found = false;
  const auto* meta = ldr.find_tensor(name);
  const void* ptr = ldr.tensor_mmap_ptr(name);
  if (!meta || !ptr) return 0.0f;
  if (out_found) *out_found = true;
  if (meta->dtype == blocks::SafetensorDType::kF32 && meta->nbytes >= sizeof(float)) {
    float v = 0.0f;
    std::memcpy(&v, ptr, sizeof(float));
    return v;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16 && meta->nbytes >= sizeof(uint16_t)) {
    uint16_t u = 0;
    std::memcpy(&u, ptr, sizeof(uint16_t));
    return runtime::bf16_to_f32_host(u);
  }
  if (meta->dtype == blocks::SafetensorDType::kF64 && meta->nbytes >= sizeof(double)) {
    double d = 0.0;
    std::memcpy(&d, ptr, sizeof(double));
    return static_cast<float>(d);
  }
  return 0.0f;
}

bool same_f32(float a, float b) {
  return std::fabs(a - b) <= 1e-12f * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}

std::string resolve_muse_dflash2_dir(const std::string& target_model_dir) {
  const auto tc = runtime::current_tuning_config();
  if (!tc.dflash2_dir.empty()) return tc.dflash2_dir;

  namespace fs = std::filesystem;
  std::error_code ec;
  auto strip_trailing = [](const fs::path& in) -> fs::path {
    fs::path p = in.lexically_normal();
    while (!p.empty() && p.filename().empty() && p.has_parent_path() && p.parent_path() != p) {
      p = p.parent_path();
    }
    return p;
  };
  auto is_valid_assistant = [&](const fs::path& dir) -> bool {
    return fs::exists(dir / "config.json", ec) &&
           (fs::exists(dir / "model.safetensors", ec) ||
            fs::exists(dir / "model.safetensors.index.json", ec));
  };

  const fs::path logical = strip_trailing(fs::path(target_model_dir));
  const fs::path canon = strip_trailing(fs::weakly_canonical(fs::path(target_model_dir), ec));
  std::vector<fs::path> candidates;
  auto push_for = [&](const fs::path& base) {
    if (base.empty()) return;
    candidates.push_back(fs::path(base.string() + "-assistant"));
    const fs::path par = base.parent_path();
    if (!par.empty()) {
      candidates.push_back(par / "Muse-Glimmer-1.5-30B-NVFP4-assistant");
      candidates.push_back(par / "Muse-Glimmer-1.5-30B-assistant");
    }
  };
  push_for(logical);
  if (!ec && !canon.empty() && canon != logical) push_for(canon);

  for (const auto& c : candidates) {
    if (is_valid_assistant(c)) return c.string();
  }
  return {};
}

bool validate_nvfp4_tensor_meta(const blocks::TensorMeta* wm,
                                const blocks::TensorMeta* sm,
                                const std::string& prefix) {
  if (!wm || !sm || wm->shape.size() != 2 || sm->shape.size() != 2) {
    std::fprintf(stderr, "[Loom][MuseGlimmer] Incomplete NVFP4 tensor: %s\n", prefix.c_str());
    return false;
  }
  if (wm->dtype != blocks::SafetensorDType::kU8 ||
      (sm->dtype != blocks::SafetensorDType::kF8_E4M3 && sm->dtype != blocks::SafetensorDType::kU8)) {
    std::fprintf(stderr, "[Loom][MuseGlimmer] Invalid NVFP4 dtypes (%s / %s) for %s\n",
                 blocks::safetensor_dtype_name(wm->dtype),
                 blocks::safetensor_dtype_name(sm->dtype),
                 prefix.c_str());
    return false;
  }
  if (wm->shape[0] <= 0 || wm->shape[1] <= 0 || (wm->shape[1] % 8) != 0 ||
      sm->shape[0] != wm->shape[0] || sm->shape[1] != (wm->shape[1] / 8)) {
    std::fprintf(stderr, "[Loom][MuseGlimmer] Mismatched NVFP4 shape for %s\n", prefix.c_str());
    return false;
  }
  const uint64_t expect_w = static_cast<uint64_t>(wm->shape[0]) * static_cast<uint64_t>(wm->shape[1]);
  const uint64_t expect_s = static_cast<uint64_t>(sm->shape[0]) * static_cast<uint64_t>(sm->shape[1]);
  if (wm->nbytes != expect_w || sm->nbytes != expect_s) {
    std::fprintf(stderr, "[Loom][MuseGlimmer] Invalid NVFP4 byte size for %s (got %llu/%llu, expect %llu/%llu)\n",
                 prefix.c_str(),
                 static_cast<unsigned long long>(wm->nbytes),
                 static_cast<unsigned long long>(sm->nbytes),
                 static_cast<unsigned long long>(expect_w),
                 static_cast<unsigned long long>(expect_s));
    return false;
  }
  return true;
}

}  // namespace

MuseGlimmerModel::~MuseGlimmerModel() {
  if (stream_) {
    loom_cuda_stream_sync(stream_);
  }
  for (auto& kv : seqs_) kv.second.destroy_graphs();
  seqs_.clear();
  if (stream_) {
    loom_cuda_stream_destroy(stream_);
    stream_ = nullptr;
  }
}

LoomStatus MuseGlimmerModel::parse_config(const std::string& model_dir) {
  std::string raw;
  if (!read_file_str(model_dir + "/config.json", raw)) {
    set_last_error_detail("failed to read config.json");
    return LOOM_ERR_IO;
  }
  runtime::JsonVal root;
  runtime::MiniJsonParser parser(raw);
  if (!parser.parse(root) || !root.is_obj()) {
    set_last_error_detail("malformed config.json");
    return LOOM_ERR_INVALID_ARG;
  }
  const runtime::JsonVal* tc = root.get("text_config");
  if (!tc || !tc->is_obj()) tc = &root;

  cfg_.vocab_size = j_num<uint32_t>(tc, "vocab_size", 202048);
  cfg_.hidden_size = j_num<uint32_t>(tc, "hidden_size", 6656);
  cfg_.intermediate_size = j_num<uint32_t>(tc, "intermediate_size", 19968);
  cfg_.num_hidden_layers = j_num<uint32_t>(tc, "num_hidden_layers", 52);
  cfg_.num_attention_heads = j_num<uint32_t>(tc, "num_attention_heads", 32);
  cfg_.num_key_value_heads = j_num<uint32_t>(tc, "num_key_value_heads", 2);
  cfg_.head_dim = j_num<uint32_t>(tc, "head_dim", 128);
  cfg_.sliding_window = j_num<uint32_t>(tc, "sliding_window", 2048);
  cfg_.max_position_embeddings = j_num<uint32_t>(tc, "max_position_embeddings", 1048576);
  cfg_.rms_norm_eps = j_num<float>(tc, "rms_norm_eps", 1e-5f);
  cfg_.post_norm_eps = j_num<float>(tc, "post_norm_eps", 1e-8f);
  cfg_.qk_scale_factor = j_num<float>(tc, "qk_scale_factor", 3.87f);
  cfg_.output_multiplier = j_num<float>(tc, "output_multiplier", 0.19611613513818404f);
  cfg_.final_logit_softcapping = j_num<float>(tc, "final_logit_softcapping", 20.0f);
  cfg_.bos_token_id = j_num<int32_t>(tc, "bos_token_id", 200000);
  cfg_.pad_token_id = j_num<int32_t>(tc, "pad_token_id", 200018);

  if (const auto* eos = tc->get("eos_token_id")) {
    if (eos->is_num()) cfg_.eos_token_id = static_cast<int32_t>(eos->num());
    else if (eos->is_arr() && !eos->arr().empty() && eos->arr()[0].is_num()) {
      cfg_.eos_token_id = static_cast<int32_t>(eos->arr()[0].num());
    }
  }
  if (const auto* rp = tc->get("rope_parameters"); rp && rp->is_obj()) {
    cfg_.rope_theta = j_num<float>(rp, "rope_theta", 500000.0f);
  } else {
    cfg_.rope_theta = j_num<float>(tc, "rope_theta", 500000.0f);
  }

  cfg_.is_local_layer.assign(cfg_.num_hidden_layers, true);
  cfg_.layer_rope_theta.assign(cfg_.num_hidden_layers, cfg_.rope_theta);
  if (const auto* lt = tc->get("layer_types"); lt && lt->is_arr()) {
    for (size_t i = 0; i < lt->arr().size() && i < cfg_.num_hidden_layers; ++i) {
      if (lt->arr()[i].is_str()) {
        cfg_.is_local_layer[i] = (lt->arr()[i].str() == "sliding_attention");
      }
    }
  } else {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      cfg_.is_local_layer[i] = ((i % 4u) != 3u);
    }
  }
  if (const auto* lrt = tc->get("layer_rope_theta"); lrt && lrt->is_arr()) {
    for (size_t i = 0; i < lrt->arr().size() && i < cfg_.num_hidden_layers; ++i) {
      if (lrt->arr()[i].is_num()) {
        cfg_.layer_rope_theta[i] = static_cast<float>(lrt->arr()[i].num());
      }
    }
  } else {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      cfg_.layer_rope_theta[i] = cfg_.is_local_layer[i] ? cfg_.rope_theta : 0.0f;
    }
  }

  if (cfg_.head_dim != 128u || (cfg_.hidden_size & 31u) != 0u || (cfg_.intermediate_size & 31u) != 0u) {
    set_last_error_detail("unsupported MuseGlimmer geometry (requires head_dim=128 and D/I multiples of 32)");
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::upload_bf16(const blocks::SafetensorsLoader& ldr,
                                         const std::string& name,
                                         DevBuf& dst) {
  const auto* meta = ldr.find_tensor(name);
  const void* ptr = ldr.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][MuseGlimmer] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    return dst.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    const size_t n = static_cast<size_t>(meta->nbytes / sizeof(float));
    std::vector<uint16_t> tmp(n);
    const auto* f = static_cast<const float*>(ptr);
    for (size_t i = 0; i < n; ++i) tmp[i] = runtime::f32_to_bf16_rn_host(f[i]);
    return dst.upload(tmp.data(), tmp.size() * sizeof(uint16_t), &vram_used_bytes_) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  std::fprintf(stderr, "[Loom][MuseGlimmer] Unsupported dtype %s for %s\n",
               blocks::safetensor_dtype_name(meta->dtype), name.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

LoomStatus MuseGlimmerModel::upload_nvfp4_mat(const blocks::SafetensorsLoader& ldr,
                                              const std::string& prefix,
                                              bool allow_w4a4,
                                              MuseNvfp4Mat& dst) {
  const auto* wm = ldr.find_tensor(prefix + ".weight");
  const auto* sm = ldr.find_tensor(prefix + ".weight_scale");
  const void* wp = ldr.tensor_mmap_ptr(prefix + ".weight");
  const void* sp = ldr.tensor_mmap_ptr(prefix + ".weight_scale");
  bool has_s2 = false;
  const float s2 = read_f32_scalar_meta(ldr, prefix + ".weight_scale_2", &has_s2);
  bool has_in = false;
  const float in_sc = read_f32_scalar_meta(ldr, prefix + ".input_scale", &has_in);

  if (!wp || !sp || !has_s2 || !validate_nvfp4_tensor_meta(wm, sm, prefix)) {
    return LOOM_ERR_IO;
  }
  dst.rows = static_cast<int32_t>(wm->shape[0]);
  dst.cols = static_cast<int32_t>(wm->shape[1] * 2);
  dst.scale2 = s2;
  dst.input_scale = (allow_w4a4 && has_in && in_sc > 0.0f) ? in_sc : 0.0f;
  dst.use_w4a4 = false;
  dst.allow_w4a4_decode = (allow_w4a4 && use_sm120_w4a4_decode_ && dst.input_scale > 0.0f);

  if (!dst.weight.upload(wp, static_cast<size_t>(wm->nbytes), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (!dst.scale_linear.upload(sp, static_cast<size_t>(sm->nbytes), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (allow_w4a4 && use_w4a4_mlp_ && dst.input_scale > 0.0f && hy4_ops_ != nullptr &&
      (dst.cols % 32) == 0 && (dst.rows % 8) == 0) {
    const size_t swiz_bytes = loom_cuda_nvfp4_sf_bytes(dst.rows, dst.cols);
    if (!dst.scale_swizzled.alloc(swiz_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    if (loom_cuda_swizzle_e4m3_scales(nullptr, dst.scale_linear.ptr, dst.scale_swizzled.ptr, dst.rows, dst.cols) != 0 ||
        loom_cuda_device_sync() != 0) {
      return LOOM_ERR_CUDA;
    }
    dst.use_w4a4 = true;
  }
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::upload_nvfp4_concat(const blocks::SafetensorsLoader& ldr,
                                                 const std::vector<std::string>& prefixes,
                                                 bool allow_w4a4,
                                                 bool* out_fused,
                                                 MuseNvfp4Mat& dst) {
  if (out_fused) *out_fused = false;
  if (prefixes.empty()) return LOOM_ERR_INVALID_ARG;

  int32_t total_rows = 0;
  int32_t cols = 0;
  float common_s2 = 0.0f;
  float common_in = 0.0f;
  bool any_in = false;
  size_t total_w_bytes = 0;
  size_t total_s_bytes = 0;

  for (size_t i = 0; i < prefixes.size(); ++i) {
    const auto* wm = ldr.find_tensor(prefixes[i] + ".weight");
    const auto* sm = ldr.find_tensor(prefixes[i] + ".weight_scale");
    bool has_s2 = false;
    const float s2 = read_f32_scalar_meta(ldr, prefixes[i] + ".weight_scale_2", &has_s2);
    bool has_in = false;
    const float in_sc = read_f32_scalar_meta(ldr, prefixes[i] + ".input_scale", &has_in);
    if (!has_s2 || !validate_nvfp4_tensor_meta(wm, sm, prefixes[i])) return LOOM_ERR_IO;
    const int32_t c = static_cast<int32_t>(wm->shape[1] * 2);
    if (i == 0) {
      cols = c;
      common_s2 = s2;
      any_in = allow_w4a4 && has_in && (in_sc > 0.0f);
      common_in = any_in ? in_sc : 0.0f;
    } else {
      if (c != cols || !same_f32(s2, common_s2)) {
        return LOOM_OK; /* Caller checks *out_fused == false and loads separate matrices */
      }
      if (allow_w4a4 && (use_w4a4_mlp_ || use_sm120_w4a4_decode_)) {
        const bool cur_in = has_in && (in_sc > 0.0f);
        if (cur_in != any_in || (cur_in && !same_f32(in_sc, common_in))) {
          return LOOM_OK;
        }
      }
    }
    total_rows += static_cast<int32_t>(wm->shape[0]);
    total_w_bytes += static_cast<size_t>(wm->nbytes);
    total_s_bytes += static_cast<size_t>(sm->nbytes);
  }

  std::vector<uint8_t> h_w(total_w_bytes);
  std::vector<uint8_t> h_s(total_s_bytes);
  size_t w_off = 0, s_off = 0;
  for (const auto& p : prefixes) {
    const auto* wm = ldr.find_tensor(p + ".weight");
    const auto* sm = ldr.find_tensor(p + ".weight_scale");
    const void* wp = ldr.tensor_mmap_ptr(p + ".weight");
    const void* sp = ldr.tensor_mmap_ptr(p + ".weight_scale");
    if (!wp || !sp) return LOOM_ERR_IO;
    std::memcpy(h_w.data() + w_off, wp, static_cast<size_t>(wm->nbytes));
    std::memcpy(h_s.data() + s_off, sp, static_cast<size_t>(sm->nbytes));
    w_off += static_cast<size_t>(wm->nbytes);
    s_off += static_cast<size_t>(sm->nbytes);
  }

  dst.rows = total_rows;
  dst.cols = cols;
  dst.scale2 = common_s2;
  dst.input_scale = allow_w4a4 ? common_in : 0.0f;
  dst.use_w4a4 = false;
  dst.allow_w4a4_decode = (allow_w4a4 && use_sm120_w4a4_decode_ && dst.input_scale > 0.0f);

  if (!dst.weight.upload(h_w.data(), h_w.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  if (!dst.scale_linear.upload(h_s.data(), h_s.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  if (allow_w4a4 && use_w4a4_mlp_ && dst.input_scale > 0.0f && hy4_ops_ != nullptr &&
      (dst.cols % 32) == 0 && (dst.rows % 8) == 0) {
    const size_t swiz_bytes = loom_cuda_nvfp4_sf_bytes(dst.rows, dst.cols);
    if (!dst.scale_swizzled.alloc(swiz_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    if (loom_cuda_swizzle_e4m3_scales(nullptr, dst.scale_linear.ptr, dst.scale_swizzled.ptr, dst.rows, dst.cols) != 0 ||
        loom_cuda_device_sync() != 0) {
      return LOOM_ERR_CUDA;
    }
    dst.use_w4a4 = true;
  }
  if (out_fused) *out_fused = true;
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::load(const LoomEngineConfig& cfg) {
  if (!cfg.hf_model_dir || cfg.hf_model_dir[0] == '\0') {
    set_last_error_detail("empty hf_model_dir");
    return LOOM_ERR_INVALID_ARG;
  }
  const uint64_t t0 = pal::monotonic_ns();
  const auto tc = runtime::current_tuning_config();
  device_id_ = static_cast<int32_t>(cfg.device_id);

  if (loom_cuda_set_device(device_id_) != 0) {
    set_last_error_detail("failed to initialize device backend");
    return LOOM_ERR_CUDA;
  }
  if (loom_cuda_stream_create(&stream_) != 0 || !stream_) {
    set_last_error_detail("failed to create device stream");
    return LOOM_ERR_CUDA;
  }

  qwen4_ops_ = loom_dev_get_ext_qwen4();
  hy4_ops_ = loom_dev_get_ext_hy4();
  muse_ops_ = loom_dev_get_ext_muse();
  if (!qwen4_ops_ || !muse_ops_) {
    set_last_error_detail("MuseGlimmer requires CUDA SM120 or Apple Metal 4 device ops");
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  LoomBackendCaps bcaps{};
  loom_device_query_caps(&bcaps);
  unified_memory_ = (bcaps.cap_flags & LOOM_CAP_UNIFIED_MEMORY) != 0ULL;
  cuda_graph_enabled_ = !unified_memory_ && ((bcaps.cap_flags & LOOM_CAP_CUDA_GRAPH) != 0ULL) && tc.cuda_graph;

  /* Default to CUTLASS SM120 NVFP4 W4A4 for target MLP when >= 22 GiB VRAM is available
   * (swizzled scales add ~1.2 GiB on top of linear scales retained for M<=16 W4A16). */
  uint64_t vram_free = 0, vram_total = 0;
  loom_cuda_mem_get_info(&vram_free, &vram_total);
  uint64_t effective_vram = vram_total;
  const double cfg_cap_gib =
      tc.vram_budget_gib.has_value()
          ? *tc.vram_budget_gib
          : (((cfg.set_flags & LOOM_CFG_HAS_VRAM_BUDGET) != 0u && cfg.vram_budget_gib > 0.0)
                 ? cfg.vram_budget_gib
                 : 0.0);
  if (cfg_cap_gib > 0.0) {
    const uint64_t cap = static_cast<uint64_t>(cfg_cap_gib * 1024.0 * 1024.0 * 1024.0);
    effective_vram = (effective_vram == 0u) ? cap : std::min(effective_vram, cap);
  }
  constexpr uint64_t kMinW4A4VramBytes = 22ULL * 1024ULL * 1024ULL * 1024ULL;
  use_w4a4_mlp_ = (!unified_memory_ && hy4_ops_ != nullptr &&
                   ((bcaps.cap_flags & LOOM_CAP_CUTLASS_NVFP4) != 0ULL) &&
                   effective_vram >= kMinW4A4VramBytes);
  use_sm120_w4a4_decode_ = (!unified_memory_ &&
                            muse_ops_->nvfp4_w4a4_linear_sk_bf16 != nullptr &&
                            ((bcaps.cap_flags & LOOM_CAP_SM120_MXFP4_TC) != 0ULL));

  const std::string model_dir(cfg.hf_model_dir);
  LoomStatus st = parse_config(model_dir);
  if (st != LOOM_OK) return st;

  active_num_layers_ = (cfg.max_layers_override > 0 && cfg.max_layers_override < cfg_.num_hidden_layers)
                           ? cfg.max_layers_override
                           : cfg_.num_hidden_layers;
  max_context_len_ = cfg_.max_position_embeddings;

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = true;
  lopts.pack_nvfp4_experts = false;
  lopts.pin_for_cuda = false;
  lopts.release_expert_only_shards = false;
  lopts.max_layers_override = (active_num_layers_ < cfg_.num_hidden_layers) ? active_num_layers_ : 0u;
  st = loader_.load_directory(model_dir, lopts);
  if (st != LOOM_OK) {
    set_last_error_detail(loader_.last_error().c_str());
    return st;
  }

  /* Detect prefix: "model.language_model." (VLM checkpoint) vs "model." (text-only checkpoint). */
  const std::string lm_pfx = loader_.find_tensor("model.language_model.embed_tokens.weight")
                                 ? "model.language_model."
                                 : "model.";

  if ((st = upload_nvfp4_mat(loader_, lm_pfx + "embed_tokens", /*allow_w4a4=*/false, embed_tokens_)) != LOOM_OK ||
      (st = upload_bf16(loader_, lm_pfx + "norm.weight", final_norm_)) != LOOM_OK ||
      (st = upload_nvfp4_mat(loader_, "lm_head", /*allow_w4a4=*/false, lm_head_)) != LOOM_OK) {
    return st;
  }

  layers_.resize(active_num_layers_);
  uint32_t fused_qkvg_cnt = 0;
  uint32_t fused_mlp_cnt = 0;
  uint32_t w4a4_mlp_cnt = 0;
  for (uint32_t i = 0; i < active_num_layers_; ++i) {
    auto& lg = layers_[i];
    lg.layer_idx = i;
    lg.is_local = cfg_.is_local_layer[i];
    lg.rope_theta = cfg_.layer_rope_theta[i];
    const std::string lp = lm_pfx + "layers." + std::to_string(i);
    const std::string sa = lp + ".self_attn";
    const std::string mlp = lp + ".mlp";

    if ((st = upload_bf16(loader_, lp + ".input_layernorm.weight", lg.input_layernorm)) != LOOM_OK ||
        (st = upload_bf16(loader_, lp + ".post_attention_layernorm.weight", lg.post_attention_layernorm)) != LOOM_OK ||
        (st = upload_bf16(loader_, lp + ".pre_feedforward_layernorm.weight", lg.pre_feedforward_layernorm)) != LOOM_OK ||
        (st = upload_bf16(loader_, lp + ".post_feedforward_layernorm.weight", lg.post_feedforward_layernorm)) != LOOM_OK) {
      return st;
    }

    st = upload_nvfp4_concat(loader_,
                             {sa + ".q_proj", sa + ".k_proj", sa + ".v_proj", sa + ".gate_proj"},
                             /*allow_w4a4=*/false, &lg.qkvg_fused, lg.qkvg_proj);
    if (st != LOOM_OK) return st;
    if (lg.qkvg_fused) {
      ++fused_qkvg_cnt;
    } else {
      if ((st = upload_nvfp4_mat(loader_, sa + ".q_proj", false, lg.q_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(loader_, sa + ".k_proj", false, lg.k_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(loader_, sa + ".v_proj", false, lg.v_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(loader_, sa + ".gate_proj", false, lg.gate_proj)) != LOOM_OK) {
        return st;
      }
    }
    if ((st = upload_nvfp4_mat(loader_, sa + ".o_proj", false, lg.o_proj)) != LOOM_OK) return st;

    st = upload_nvfp4_concat(loader_,
                             {mlp + ".gate_proj", mlp + ".up_proj"},
                             /*allow_w4a4=*/true, &lg.gate_up_fused, lg.gate_up_proj);
    if (st != LOOM_OK) return st;
    if (lg.gate_up_fused) {
      ++fused_mlp_cnt;
      if (lg.gate_up_proj.use_w4a4 || lg.gate_up_proj.allow_w4a4_decode) ++w4a4_mlp_cnt;
    } else {
      if ((st = upload_nvfp4_mat(loader_, mlp + ".gate_proj", true, lg.mlp_gate_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(loader_, mlp + ".up_proj", true, lg.mlp_up_proj)) != LOOM_OK) {
        return st;
      }
      if (lg.mlp_gate_proj.use_w4a4 || lg.mlp_gate_proj.allow_w4a4_decode) ++w4a4_mlp_cnt;
    }
    if ((st = upload_nvfp4_mat(loader_, mlp + ".down_proj", true, lg.mlp_down_proj)) != LOOM_OK) return st;
  }

  /* Optional DFlash-2 NVFP4 drafter auto-discovery (only on full layer stack). */
  if (active_num_layers_ == cfg_.num_hidden_layers) {
    st = init_dflash2(model_dir);
    if (st != LOOM_OK) return st;
  }

  /* Release target safetensors mmap handles after all GPU uploads complete (saves host RSS). */
  loader_.reset();

  st = ensure_scratch(dflash2_.enabled ? std::max<int32_t>(32, dflash2_.block_size) : 32);
  if (st != LOOM_OK) return st;

  const size_t max_verify = dflash2_.enabled ? static_cast<size_t>(dflash2_.block_size) : 1u;
  if (!h_logits_pin_.ensure(max_verify * static_cast<size_t>(cfg_.vocab_size) * sizeof(float)) ||
      !h_meta_pin_.ensure(4096u)) {
    return LOOM_ERR_OOM_HOST;
  }
  host_pinned_bytes_ += h_logits_pin_.cap + h_meta_pin_.cap;

  loaded_ = true;
  const double load_ms = static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
  const double vram_gib = static_cast<double>(vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0);
  std::fprintf(stderr,
               "[Loom][MuseGlimmer] Ready in %.1f ms | %u/%u layers (D=%u, I=%u, Q=%u, KV=%u, HD=%u, V=%u) | "
               "FusedQKVG=%u FusedMLP=%u W4A4-MLP=%u | DFlash2=%s(k=%d) | Graph=%d | DeviceMem=%.2f GiB\n",
               load_ms, active_num_layers_, cfg_.num_hidden_layers, cfg_.hidden_size, cfg_.intermediate_size,
               cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, cfg_.vocab_size,
               fused_qkvg_cnt, fused_mlp_cnt, w4a4_mlp_cnt,
               dflash2_.enabled ? "ON" : "OFF", dflash2_.enabled ? dflash2_.num_proposals : 0,
               cuda_graph_enabled_ ? 1 : 0, vram_gib);
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::init_dflash2(const std::string& model_dir) {
  dflash2_.enabled = false;
  const auto tc = runtime::current_tuning_config();
  if (!tc.qwen4_dflash2) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Disabled via TuningConfig\n");
    return LOOM_OK;
  }
  const std::string df_dir = resolve_muse_dflash2_dir(model_dir);
  if (df_dir.empty()) return LOOM_OK;

  std::string raw;
  if (!read_file_str(df_dir + "/config.json", raw)) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Failed to read %s/config.json\n", df_dir.c_str());
    return LOOM_ERR_IO;
  }
  runtime::JsonVal root;
  runtime::MiniJsonParser parser(raw);
  if (!parser.parse(root) || !root.is_obj()) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Malformed %s/config.json\n", df_dir.c_str());
    return LOOM_ERR_IO;
  }
  const runtime::JsonVal* dc = root.get("dflash_config");
  if (!dc || !dc->is_obj()) return LOOM_ERR_UNSUPPORTED_MODEL;

  const uint64_t t0 = pal::monotonic_ns();
  const uint64_t vram_before = vram_used_bytes_;

  dflash2_.num_layers = j_num<uint32_t>(&root, "num_hidden_layers", 5);
  dflash2_.hidden_size = j_num<uint32_t>(&root, "hidden_size", cfg_.hidden_size);
  dflash2_.intermediate_size = j_num<uint32_t>(&root, "intermediate_size", cfg_.intermediate_size);
  dflash2_.num_attention_heads = j_num<uint32_t>(&root, "num_attention_heads", 32);
  dflash2_.num_key_value_heads = j_num<uint32_t>(&root, "num_key_value_heads", 8);
  dflash2_.head_dim = j_num<uint32_t>(&root, "head_dim", 128);
  dflash2_.rms_norm_eps = j_num<float>(&root, "rms_norm_eps", 1e-5f);
  dflash2_.use_gemma_norm = j_bool(&root, "use_gemma_norm", false);
  dflash2_.is_causal = j_bool(&root, "is_causal", false);
  if (const auto* rp = root.get("rope_parameters"); rp && rp->is_obj()) {
    dflash2_.rope_theta = j_num<float>(rp, "rope_theta", cfg_.rope_theta);
  } else {
    dflash2_.rope_theta = j_num<float>(&root, "rope_theta", cfg_.rope_theta);
  }

  dflash2_.block_size = j_num<int32_t>(dc, "block_size", 16);
  dflash2_.num_proposals = dflash2_.block_size - 1;
  dflash2_.mask_token_id = j_num<int32_t>(dc, "mask_token_id", 201818);
  dflash2_.conv_taps = j_num<int32_t>(dc, "conv_kernel_size", 2);
  dflash2_.conv_group_size = j_num<int32_t>(dc, "conv_group_size", 16);
  dflash2_.selector_rank = j_num<int32_t>(dc, "selector_rank", 256);
  dflash2_.selector_top_k = j_num<int32_t>(dc, "selector_top_k", 16);

  const int32_t swa_win = j_num<int32_t>(&root, "sliding_window", 2048);
  std::vector<bool> is_full(dflash2_.num_layers, false);
  if (const auto* lt = root.get("layer_types"); lt && lt->is_arr()) {
    for (size_t i = 0; i < lt->arr().size() && i < dflash2_.num_layers; ++i) {
      if (lt->arr()[i].is_str() && lt->arr()[i].str() == "full_attention") is_full[i] = true;
    }
  } else if (!j_bool(&root, "use_sliding_window", true)) {
    std::fill(is_full.begin(), is_full.end(), true);
  }

  dflash2_.target_layer_ids.clear();
  if (const auto* tids = dc->get("target_layer_ids"); tids && tids->is_arr()) {
    for (const auto& elem : tids->arr()) {
      if (elem.is_num()) dflash2_.target_layer_ids.push_back(static_cast<uint32_t>(elem.num()));
    }
  }
  if (dflash2_.target_layer_ids.empty()) {
    dflash2_.target_layer_ids = {1u, 13u, 25u, 37u, 49u};
  }

  bool target_ids_valid = !dflash2_.target_layer_ids.empty();
  for (uint32_t tid : dflash2_.target_layer_ids) {
    if (tid >= active_num_layers_) {
      target_ids_valid = false;
      break;
    }
  }
  if (dflash2_.num_layers == 0u ||
      dflash2_.hidden_size != cfg_.hidden_size ||
      dflash2_.head_dim != 128u ||
      dflash2_.num_attention_heads == 0u ||
      dflash2_.num_key_value_heads == 0u ||
      (dflash2_.num_attention_heads % dflash2_.num_key_value_heads) != 0u ||
      (dflash2_.intermediate_size & 31u) != 0u ||
      dflash2_.conv_taps <= 0 ||
      dflash2_.conv_group_size <= 0 ||
      (cfg_.hidden_size % static_cast<uint32_t>(dflash2_.conv_group_size)) != 0u ||
      !target_ids_valid ||
      dflash2_.block_size < 2 || dflash2_.block_size > static_cast<int32_t>(MuseSeqState::kMaxDraftK + 1u) ||
      dflash2_.selector_top_k <= 0 || dflash2_.selector_top_k > 32 ||
      dflash2_.selector_rank <= 0 || dflash2_.selector_rank > 512) {
    std::fprintf(stderr,
                 "[Loom][MuseGlimmer][DFlash2] Incompatible DFlash2 geometry "
                 "(L=%u D=%u HD=%u conv_taps=%d conv_grp=%d block=%d topk=%d rank=%d)\n",
                 dflash2_.num_layers, dflash2_.hidden_size, dflash2_.head_dim,
                 dflash2_.conv_taps, dflash2_.conv_group_size,
                 dflash2_.block_size, dflash2_.selector_top_k, dflash2_.selector_rank);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = false;
  lopts.pack_nvfp4_experts = false;
  lopts.pin_for_cuda = false;
  lopts.release_expert_only_shards = false;
  LoomStatus st = dflash2_.loader.load_directory(df_dir, lopts);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Loader failed: %s\n", dflash2_.loader.last_error().c_str());
    return st;
  }

  if ((st = upload_nvfp4_mat(dflash2_.loader, "fc", /*allow_w4a4=*/false, dflash2_.fc)) != LOOM_OK ||
      (st = upload_bf16(dflash2_.loader, "hidden_norm.weight", dflash2_.hidden_norm)) != LOOM_OK ||
      (st = upload_bf16(dflash2_.loader, "norm.weight", dflash2_.final_norm)) != LOOM_OK ||
      (st = upload_bf16(dflash2_.loader, "candidate_selector.hidden_projection.weight", dflash2_.sel_hidden_proj)) != LOOM_OK) {
    return st;
  }
  const int32_t expect_fc_cols = static_cast<int32_t>(dflash2_.target_layer_ids.size() * cfg_.hidden_size);
  if (dflash2_.fc.rows != static_cast<int32_t>(cfg_.hidden_size) || dflash2_.fc.cols != expect_fc_cols) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Incompatible fc shape [%d, %d] (expected [%u, %d])\n",
                 dflash2_.fc.rows, dflash2_.fc.cols, cfg_.hidden_size, expect_fc_cols);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  dflash2_.layers.resize(dflash2_.num_layers);
  for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
    auto& dl = dflash2_.layers[i];
    dl.layer_idx = i;
    dl.swa_window = is_full[i] ? 0 : swa_win;
    const std::string lp = "layers." + std::to_string(i);
    const std::string sa = lp + ".self_attn";
    const std::string mlp = lp + ".mlp";
    if ((st = upload_bf16(dflash2_.loader, lp + ".input_layernorm.weight", dl.input_layernorm)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, lp + ".post_attention_layernorm.weight", dl.post_attention_layernorm)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, lp + ".attention_conv.base_kernel", dl.attn_conv.base_kernel)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, lp + ".attention_conv.kernel_projection.weight", dl.attn_conv.kernel_projection)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, lp + ".mlp_conv.base_kernel", dl.mlp_conv.base_kernel)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, lp + ".mlp_conv.kernel_projection.weight", dl.mlp_conv.kernel_projection)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, sa + ".q_norm.weight", dl.q_norm)) != LOOM_OK ||
        (st = upload_bf16(dflash2_.loader, sa + ".k_norm.weight", dl.k_norm)) != LOOM_OK) {
      return st;
    }

    st = upload_nvfp4_concat(dflash2_.loader,
                             {sa + ".q_proj", sa + ".k_proj", sa + ".v_proj"},
                             /*allow_w4a4=*/false, &dl.qkv_fused, dl.qkv_proj);
    if (st != LOOM_OK) return st;
    if (!dl.qkv_fused) {
      if ((st = upload_nvfp4_mat(dflash2_.loader, sa + ".q_proj", false, dl.q_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(dflash2_.loader, sa + ".k_proj", false, dl.k_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(dflash2_.loader, sa + ".v_proj", false, dl.v_proj)) != LOOM_OK) {
        return st;
      }
    }
    if ((st = upload_nvfp4_mat(dflash2_.loader, sa + ".o_proj", false, dl.o_proj)) != LOOM_OK) return st;

    st = upload_nvfp4_concat(dflash2_.loader,
                             {mlp + ".gate_proj", mlp + ".up_proj"},
                             /*allow_w4a4=*/false, &dl.gate_up_fused, dl.gate_up_proj);
    if (st != LOOM_OK) return st;
    if (!dl.gate_up_fused) {
      if ((st = upload_nvfp4_mat(dflash2_.loader, mlp + ".gate_proj", false, dl.gate_proj)) != LOOM_OK ||
          (st = upload_nvfp4_mat(dflash2_.loader, mlp + ".up_proj", false, dl.up_proj)) != LOOM_OK) {
        return st;
      }
    }
    if ((st = upload_nvfp4_mat(dflash2_.loader, mlp + ".down_proj", false, dl.down_proj)) != LOOM_OK) return st;
  }

  const auto* m_pred = dflash2_.loader.find_tensor("candidate_selector.predecessor_codebook");
  const auto* m_succ = dflash2_.loader.find_tensor("candidate_selector.successor_codebook");
  dflash2_.pred_codebook_bf16 = static_cast<const uint16_t*>(dflash2_.loader.tensor_mmap_ptr("candidate_selector.predecessor_codebook"));
  dflash2_.succ_codebook_bf16 = static_cast<const uint16_t*>(dflash2_.loader.tensor_mmap_ptr("candidate_selector.successor_codebook"));
  const uint64_t min_cb_bytes =
      static_cast<uint64_t>(cfg_.vocab_size) * static_cast<uint64_t>(dflash2_.selector_rank) * sizeof(uint16_t);
  if (!m_pred || !m_succ || !dflash2_.pred_codebook_bf16 || !dflash2_.succ_codebook_bf16 ||
      m_pred->dtype != blocks::SafetensorDType::kBF16 || m_succ->dtype != blocks::SafetensorDType::kBF16 ||
      m_pred->nbytes < min_cb_bytes || m_succ->nbytes < min_cb_bytes) {
    std::fprintf(stderr, "[Loom][MuseGlimmer][DFlash2] Missing/invalid candidate_selector codebooks\n");
    return LOOM_ERR_IO;
  }
  pal::advise_willneed(dflash2_.pred_codebook_bf16, static_cast<size_t>(m_pred->nbytes));
  pal::advise_willneed(dflash2_.succ_codebook_bf16, static_cast<size_t>(m_succ->nbytes));
  /* Explicitly fault the ~207 MB selector codebooks into RAM once at load time: madvise(WILLNEED)
   * is advisory and leaves pages unmapped under WSL2, causing 0.8+ ms/step major page-fault stalls
   * during random Top-16 CandidateSelector lookups. */
  {
    auto prefault_pages = [](const void* base, size_t nbytes) {
      const auto* p = static_cast<const volatile uint8_t*>(base);
      uint64_t sink = 0;
      for (size_t off = 0; off < nbytes; off += 4096u) {
        sink += p[off];
      }
      if (nbytes > 0u) sink += p[nbytes - 1u];
      (void)sink;
    };
    prefault_pages(dflash2_.pred_codebook_bf16, static_cast<size_t>(m_pred->nbytes));
    prefault_pages(dflash2_.succ_codebook_bf16, static_cast<size_t>(m_succ->nbytes));
  }

  dflash2_.enabled = true;
  const double df_gib = static_cast<double>(vram_used_bytes_ - vram_before) / (1024.0 * 1024.0 * 1024.0);
  const double load_ms = static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
  std::fprintf(stderr,
               "[Loom][MuseGlimmer][DFlash2] Loaded %uL NVFP4 DFlash2+Selector from %s (+%.2f GiB GPU + mmap codebooks in %.0f ms | "
               "block=%d proposals=%d topk=%d swa=%d causal=%d)\n",
               dflash2_.num_layers, df_dir.c_str(), df_gib, load_ms, dflash2_.block_size, dflash2_.num_proposals,
               dflash2_.selector_top_k, swa_win, dflash2_.is_causal ? 1 : 0);
  return LOOM_OK;
}

LoomStatus MuseGlimmerModel::ensure_scratch(int32_t need_t) {
  const int32_t want_t = std::max<int32_t>(need_t, dflash2_.enabled ? dflash2_.block_size : 1);
  if (scratch_.max_t >= want_t) return LOOM_OK;
  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  for (auto& kv : seqs_) kv.second.destroy_graphs();

  const int32_t cap_t = std::max<int32_t>(want_t, std::max<int32_t>(32, scratch_.max_t * 2));
  /* Invalidate cached capacity before freeing/re-allocating so partial OOM never leaves
   * stale max_t with null scratch pointers on a subsequent smaller retry. */
  scratch_.max_t = 0;
  scratch_.attn_split_ws_elems = 0;
  scratch_.gemm_split_ws_elems = 0;
  scratch_.nvfp4_act_lin_max_k = 0;
  const size_t D = cfg_.hidden_size;
  const size_t I = cfg_.intermediate_size;
  const size_t Q_DIM = cfg_.q_dim();
  const size_t QKVG_DIM = cfg_.qkvg_dim();
  const size_t V = cfg_.vocab_size;
  const size_t max_verify = dflash2_.enabled ? static_cast<size_t>(dflash2_.block_size) : 1u;

  auto alloc_buf = [&](DevBuf& b, size_t bytes) -> bool {
    return b.alloc(bytes, &vram_used_bytes_);
  };

  if (!alloc_buf(scratch_.token_ids, static_cast<size_t>(cap_t) * sizeof(int32_t)) ||
      !alloc_buf(scratch_.positions, static_cast<size_t>(cap_t) * sizeof(int32_t)) ||
      !alloc_buf(scratch_.h, static_cast<size_t>(cap_t) * D * 2u) ||
      !alloc_buf(scratch_.h_norm, static_cast<size_t>(cap_t) * D * 2u) ||
      !alloc_buf(scratch_.qkvg, static_cast<size_t>(cap_t) * QKVG_DIM * 2u) ||
      !alloc_buf(scratch_.attn_q, static_cast<size_t>(cap_t) * Q_DIM * 2u) ||
      !alloc_buf(scratch_.attn_gate, static_cast<size_t>(cap_t) * Q_DIM * 2u) ||
      !alloc_buf(scratch_.attn_out, static_cast<size_t>(cap_t) * Q_DIM * 2u) ||
      !alloc_buf(scratch_.sub_out, static_cast<size_t>(cap_t) * D * 2u) ||
      !alloc_buf(scratch_.mlp_gu, static_cast<size_t>(cap_t) * 2u * I * 2u) ||
      !alloc_buf(scratch_.mlp_mid, static_cast<size_t>(cap_t) * I * 2u) ||
      !alloc_buf(scratch_.logits_f32, max_verify * V * sizeof(float)) ||
      !alloc_buf(scratch_.argmax_id, max_verify * sizeof(int32_t))) {
    return LOOM_ERR_OOM_VRAM;
  }

  const size_t max_hq = std::max<size_t>(
      cfg_.num_attention_heads, dflash2_.enabled ? static_cast<size_t>(dflash2_.num_attention_heads) : 0u);
  const size_t attn_ws_elems = 16u * max_hq * 8u * 130u;
  const size_t max_sk_n = std::max<size_t>(std::max<size_t>(D, QKVG_DIM), size_t(10240));
  const size_t max_gu_n = std::max<size_t>(2u * I, dflash2_.enabled ? 2u * static_cast<size_t>(dflash2_.intermediate_size) : 0u);
  const size_t gemm_ws_elems = std::max<size_t>(8u * 16u * max_sk_n, 2u * 16u * max_gu_n);
  if (!alloc_buf(scratch_.attn_split_ws, attn_ws_elems * sizeof(float)) ||
      !alloc_buf(scratch_.gemm_split_ws, gemm_ws_elems * sizeof(float))) {
    return LOOM_ERR_OOM_VRAM;
  }
  scratch_.attn_split_ws_elems = attn_ws_elems;
  scratch_.gemm_split_ws_elems = gemm_ws_elems;

  const int32_t max_k = static_cast<int32_t>(std::max(D, I));
  if (use_w4a4_mlp_) {
    const size_t sf_bytes = loom_cuda_nvfp4_sf_bytes(cap_t, max_k);
    if (!alloc_buf(scratch_.nvfp4_act_q, static_cast<size_t>(cap_t) * static_cast<size_t>(max_k / 2)) ||
        !alloc_buf(scratch_.nvfp4_act_sf, sf_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (use_sm120_w4a4_decode_) {
    if (!alloc_buf(scratch_.nvfp4_act_q_lin, 16u * static_cast<size_t>(max_k / 2)) ||
        !alloc_buf(scratch_.nvfp4_act_sf_lin, 16u * static_cast<size_t>(max_k / 16))) {
      return LOOM_ERR_OOM_VRAM;
    }
    scratch_.nvfp4_act_lin_max_k = max_k;
  }

  if (dflash2_.enabled) {
    const size_t B = static_cast<size_t>(dflash2_.block_size);
    const size_t PROPS = static_cast<size_t>(dflash2_.num_proposals);
    const size_t n_tgt = dflash2_.target_layer_ids.size();
    const size_t df_q = static_cast<size_t>(dflash2_.num_attention_heads) * dflash2_.head_dim;
    const size_t df_kv = static_cast<size_t>(dflash2_.num_key_value_heads) * dflash2_.head_dim;
    const size_t df_I = dflash2_.intermediate_size;
    const size_t conv_n = static_cast<size_t>(2 * dflash2_.conv_taps) * (D / static_cast<size_t>(dflash2_.conv_group_size));

    const size_t ids_bytes = PROPS * static_cast<size_t>(dflash2_.selector_top_k) * sizeof(int32_t);
    const size_t vals_off = (ids_bytes + 15u) & ~size_t(15u);
    const size_t vals_bytes = PROPS * static_cast<size_t>(dflash2_.selector_top_k) * sizeof(float);
    const size_t proj_off = (vals_off + vals_bytes + 15u) & ~size_t(15u);
    const size_t proj_bytes = PROPS * static_cast<size_t>(dflash2_.selector_rank) * sizeof(uint16_t);
    const size_t pkt_bytes = (proj_off + proj_bytes + 15u) & ~size_t(15u);

    scratch_.dflash2_sel_vals_off = vals_off;
    scratch_.dflash2_sel_proj_off = proj_off;
    scratch_.dflash2_sel_pkt_bytes = pkt_bytes;

    if (!alloc_buf(scratch_.dflash2_aux_h, static_cast<size_t>(cap_t) * n_tgt * D * 2u) ||
        !alloc_buf(scratch_.dflash2_ctx, static_cast<size_t>(cap_t) * D * 2u) ||
        !alloc_buf(scratch_.dflash2_ctx_k, static_cast<size_t>(cap_t) * df_kv * 2u) ||
        !alloc_buf(scratch_.dflash2_ctx_v, static_cast<size_t>(cap_t) * df_kv * 2u) ||
        !alloc_buf(scratch_.dflash2_h, B * D * 2u) ||
        !alloc_buf(scratch_.dflash2_norm, B * D * 2u) ||
        !alloc_buf(scratch_.dflash2_conv_delta, B * conv_n * 2u) ||
        !alloc_buf(scratch_.dflash2_conv_in, B * D * 2u) ||
        !alloc_buf(scratch_.dflash2_qkv, B * (df_q + 2u * df_kv) * 2u) ||
        !alloc_buf(scratch_.dflash2_q, B * df_q * 2u) ||
        !alloc_buf(scratch_.dflash2_attn_out, B * df_q * 2u) ||
        !alloc_buf(scratch_.dflash2_mlp_gu, B * 2u * df_I * 2u) ||
        !alloc_buf(scratch_.dflash2_mlp_mid, B * df_I * 2u) ||
        !alloc_buf(scratch_.dflash2_draft_h, B * D * 2u) ||
        !alloc_buf(scratch_.dflash2_sel_pkt, pkt_bytes)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (!h_dflash2_sel_pin_.ensure(pkt_bytes)) return LOOM_ERR_OOM_HOST;
    if (h_dflash2_sel_pin_.cap > h_dflash2_sel_pin_accounted_) {
      host_pinned_bytes_ += (h_dflash2_sel_pin_.cap - h_dflash2_sel_pin_accounted_);
      h_dflash2_sel_pin_accounted_ = h_dflash2_sel_pin_.cap;
    }
  }

  scratch_.max_t = cap_t;
  return LOOM_OK;
}

LoomModelCapabilities MuseGlimmerModel::capabilities() const {
  LoomModelCapabilities c{};
  c.max_context_len = max_context_len_;
  c.max_active_seqs = 16;
  c.hidden_size = cfg_.hidden_size;
  c.vocab_size = cfg_.vocab_size;
  c.num_layers = active_num_layers_;
  c.has_engram = false;
  c.drafter_kind = dflash2_.enabled ? LOOM_DRAFTER_DFLY2 : LOOM_DRAFTER_NONE;
  c.engram_n_hashes = 0;
  c.supports_stream_mem_ops = false;
  c.max_draft_k = dflash2_.enabled ? static_cast<uint32_t>(dflash2_.num_proposals) : 0u;
  return c;
}

void MuseGlimmerModel::fill_telemetry(LoomTelemetrySnapshot& out) const {
  out.host_pinned_bytes = host_pinned_bytes_;
  out.vram_used_bytes = vram_used_bytes_;
  out.gpu_expert_hit_rate = 1.0;
  out.engram_prefetch_ready_rate = 1.0;
  out.hisparse_kv_hit_rate = 1.0;
  out.avg_draft_accept_len = (total_spec_verify_steps_ > 0)
                                 ? (static_cast<double>(total_spec_accepted_) /
                                    static_cast<double>(total_spec_verify_steps_))
                                 : 0.0;
}

std::unique_ptr<ILoomModel> create_muse_glimmer_model() {
  return std::make_unique<MuseGlimmerModel>();
}

}  // namespace loom
