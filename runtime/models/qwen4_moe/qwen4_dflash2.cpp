#include "models/qwen4_moe/qwen4_internal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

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

inline int32_t scatter_dflash2_kv_rows(void* stream, const void* src, int32_t src_stride, int32_t src_off,
                                       void* dst, size_t linear_off_bytes, const int32_t* d_pos,
                                       int32_t count, int32_t kv_dim, int32_t ring_cap, bool graph_mode) {
  if (ring_cap > 0) {
    return loom_dev_scatter_rows_ring_bf16(stream, src, src_stride, src_off, dst, kv_dim, d_pos, count, kv_dim, ring_cap);
  }
  if (graph_mode) {
    return loom_dev_scatter_rows_bf16(stream, src, src_stride, src_off, dst, kv_dim, d_pos, count, kv_dim);
  }
  return loom_cuda_copy_strided_bf16(stream, src, src_stride, src_off,
                                     static_cast<uint8_t*>(dst) + linear_off_bytes, kv_dim, 0, count, kv_dim);
}

LoomStatus upload_bf16_from(const blocks::SafetensorsLoader& ldr,
                            const std::string& name,
                            DevBuf& dst,
                            uint64_t* vram_tracker) {
  const auto* meta = ldr.find_tensor(name);
  const void* ptr = ldr.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    return dst.upload(ptr, static_cast<size_t>(meta->nbytes), vram_tracker) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    const size_t n = static_cast<size_t>(meta->nbytes / sizeof(float));
    std::vector<uint16_t> tmp(n);
    const auto* f = static_cast<const float*>(ptr);
    for (size_t i = 0; i < n; ++i) tmp[i] = runtime::f32_to_bf16_rn_host(f[i]);
    return dst.upload(tmp.data(), tmp.size() * sizeof(uint16_t), vram_tracker) ? LOOM_OK : LOOM_ERR_OOM_VRAM;
  }
  std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Unsupported dtype %s for %s\n",
               blocks::safetensor_dtype_name(meta->dtype), name.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

std::string resolve_dflash2_dir(const std::string& target_model_dir) {
  const auto tc = runtime::current_tuning_config();
  if (!tc.dflash2_dir.empty()) return tc.dflash2_dir;
  if (!tc.qwen4_dflash2_dir.empty()) return tc.qwen4_dflash2_dir;
  if (!tc.draft_model_dir.empty()) return tc.draft_model_dir;
  namespace fs = std::filesystem;
  std::error_code ec;
  auto strip_trailing_sep = [](const fs::path& in) -> fs::path {
    fs::path p = in.lexically_normal();
    while (!p.empty() && p.filename().empty() && p.has_parent_path() && p.parent_path() != p) {
      p = p.parent_path();
    }
    return p;
  };
  const fs::path raw_p(target_model_dir);
  const fs::path logical = strip_trailing_sep(raw_p);
  const fs::path canon = strip_trailing_sep(fs::weakly_canonical(raw_p, ec));
  std::vector<fs::path> parents;
  auto push_parent = [&](const fs::path& dir) {
    if (dir.empty() || dir == "." || dir == "..") return;
    fs::path par = dir.parent_path();
    for (const auto& existing : parents) {
      if (existing == par) return;
    }
    parents.push_back(std::move(par));
  };
  push_parent(logical);
  if (!ec && !canon.empty()) push_parent(canon);
  for (const fs::path& parent : parents) {
    for (const char* name : {"Qwen4-35B-A3B-Dflash2", "Qwen4-35B-A3B-DFlash2"}) {
      fs::path cand = parent.empty() ? fs::path(name) : (parent / name);
      if (fs::exists(cand / "config.json", ec) && fs::exists(cand / "model.safetensors", ec)) {
        return cand.string();
      }
    }
  }
  return {};
}

}  // namespace

LoomStatus Qwen4FlashModel::init_dflash2_drafter(const std::string& target_model_dir) {
  dflash2_.enabled = false;
  if (active_num_layers_ < cfg_.num_hidden_layers) {
    return LOOM_OK;
  }
  const auto tc = runtime::current_tuning_config();
  if (tc.disable_dflash2 || tc.qwen4_disable_dflash2) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Disabled via LOOM_DISABLE_DFLASH2\n");
    return LOOM_OK;
  }
  if (tc.qwen4_mtp_verbose) {
    mtp_verbose_ = true;
  }

  const std::string dflash2_dir = resolve_dflash2_dir(target_model_dir);
  if (dflash2_dir.empty()) {
    return LOOM_OK;
  }

  std::string raw_cfg;
  if (!read_file_str(dflash2_dir + "/config.json", raw_cfg)) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Failed to read %s/config.json\n", dflash2_dir.c_str());
    return LOOM_ERR_IO;
  }
  runtime::JsonVal root;
  runtime::MiniJsonParser parser(raw_cfg);
  if (!parser.parse(root) || !root.is_obj()) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Failed to parse %s/config.json\n", dflash2_dir.c_str());
    return LOOM_ERR_IO;
  }
  const runtime::JsonVal* dc = root.get("dflash_config");
  if (!dc || !dc->is_obj()) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Missing dflash_config in %s/config.json\n", dflash2_dir.c_str());
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  const uint64_t t0 = pal::monotonic_ns();
  const uint64_t vram_before = vram_used_bytes_;

  dflash2_.num_layers = j_num<uint32_t>(&root, "num_hidden_layers", 5);
  dflash2_.hidden_size = j_num<uint32_t>(&root, "hidden_size", cfg_.hidden_size);
  dflash2_.intermediate_size = j_num<uint32_t>(&root, "intermediate_size", 6144);
  dflash2_.num_attention_heads = j_num<uint32_t>(&root, "num_attention_heads", 16);
  dflash2_.num_key_value_heads = j_num<uint32_t>(&root, "num_key_value_heads", 2);
  dflash2_.head_dim = j_num<uint32_t>(&root, "head_dim", 128);
  const float rot_frac = j_num<float>(&root, "partial_rotary_factor", 1.0f);
  dflash2_.rotary_dim = static_cast<uint32_t>(std::lround(static_cast<double>(dflash2_.head_dim) * rot_frac));
  dflash2_.rope_theta = j_num<float>(&root, "rope_theta", 10000000.0f);
  dflash2_.rms_norm_eps = j_num<float>(&root, "rms_norm_eps", 1e-6f);
  dflash2_.use_gemma_norm = j_bool(&root, "use_gemma_norm", false);
  dflash2_.is_causal = j_bool(&root, "is_causal", true);
  dflash2_.block_size = j_num<int32_t>(dc, "block_size", j_num<int32_t>(&root, "block_size", 8));
  dflash2_.num_proposals = dflash2_.block_size - 1;
  dflash2_.mask_token_id = j_num<int32_t>(dc, "mask_token_id", 248077);
  dflash2_.conv_taps = j_num<int32_t>(dc, "conv_kernel_size", 2);
  dflash2_.conv_group_size = j_num<int32_t>(dc, "conv_group_size", 16);
  dflash2_.selector_rank = j_num<int32_t>(dc, "selector_rank", 256);
  dflash2_.selector_top_k = j_num<int32_t>(dc, "selector_top_k", 16);

  const int32_t swa_win = j_num<int32_t>(&root, "sliding_window",
                                         j_num<int32_t>(dc, "swa_window_size", 2048));
  std::vector<bool> is_full(dflash2_.num_layers, false);
  if (const auto* ltypes = root.get("layer_types"); ltypes && ltypes->is_arr()) {
    for (size_t i = 0; i < ltypes->arr().size() && i < dflash2_.num_layers; ++i) {
      if (ltypes->arr()[i].is_str() && ltypes->arr()[i].str() == "full_attention") {
        is_full[i] = true;
      }
    }
  } else if (!j_bool(&root, "use_sliding_window", true)) {
    std::fill(is_full.begin(), is_full.end(), true);
  }
  dflash2_.has_full_attn_layer = false;
  for (bool f : is_full) {
    if (f) dflash2_.has_full_attn_layer = true;
  }

  dflash2_.target_layer_ids.clear();
  if (const auto* tids = dc->get("target_layer_ids"); tids && tids->is_arr()) {
    for (const auto& elem : tids->arr()) {
      if (elem.is_num()) dflash2_.target_layer_ids.push_back(static_cast<uint32_t>(elem.num()));
    }
  }
  if (dflash2_.target_layer_ids.empty()) {
    dflash2_.target_layer_ids = {19u, 23u, 27u, 31u, 35u};
  }
  dflash2_.needs_final_layer_aux = false;
  for (uint32_t lid : dflash2_.target_layer_ids) {
    if (lid == active_num_layers_ - 1u) dflash2_.needs_final_layer_aux = true;
  }

  if (dflash2_.hidden_size != cfg_.hidden_size ||
      dflash2_.block_size < 2 || dflash2_.block_size > static_cast<int32_t>(Qwen4SeqState::kMaxDraftK + 1u) ||
      dflash2_.selector_top_k <= 0 || dflash2_.selector_top_k > 32 ||
      dflash2_.selector_rank <= 0 || dflash2_.selector_rank > 512) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Incompatible DFlash2 geometry (D=%u block=%d topk=%d rank=%d)\n",
                 dflash2_.hidden_size, dflash2_.block_size, dflash2_.selector_top_k, dflash2_.selector_rank);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  /* When ALL DFlash2 layers are sliding_attention (e.g. RadixArk/Qwen4-35B-A3B-Dflash2: 5x SWA=2048),
   * KV cache is a constant 20 MiB ring buffer even at 1M context -> allow full 1M context unless capped! */
  if (!dflash2_.has_full_attn_layer && !tc.qwen4_dflash2_max_ctx.has_value()) {
    dflash2_max_ctx_len_ = 1048576;
  }

  /* Use NVFP4 draft lm_head on full-resident CUDA & Metal UMA (target lm_head stays 100% native BF16!):
   * On Apple M5 Pro, NVFP4 M=7 draft lm_head cuts DFlash2 draft latency by ~2.5 ms/step with identical G_Spec
   * while skipping L3-tiered low-RAM Macs to save ~270 MiB (opt out via LOOM_QWEN4_DFLASH2_BF16_LMHEAD=1). */
  const bool want_nvfp4_draft_lm =
      (!experts_l3_tiered_ && !tc.qwen4_dflash2_bf16_lmhead) ||
      tc.qwen4_dflash2_nvfp4_lmhead;
  if (want_nvfp4_draft_lm) {
    LoomStatus lm_st = init_draft_nvfp4_lm_head();
    if (lm_st != LOOM_OK) return lm_st;
  }
  dflash2_.use_bf16_lm_head = !(want_nvfp4_draft_lm && mtp_.use_nvfp4_lm_head);
  const double default_min_prob =
      (!experts_l3_tiered_ && (!experts_l1_cached_ || experts_l1_indirect_)) ? 0.0 : 0.15;
  dflash2_.min_cum_prob = static_cast<float>(tc.qwen4_dflash2_min_prob.value_or(default_min_prob));

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = false;
  lopts.pack_nvfp4_experts = false;
  lopts.pin_for_cuda = false;
  lopts.release_expert_only_shards = false;
  LoomStatus st = dflash2_.loader.load_directory(dflash2_dir, lopts);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Loader failed: %s\n", dflash2_.loader.last_error().c_str());
    return st;
  }

  /* Default DFlash2's 5 small draft layers to 8-bit (MXFP8 on SM120 CUDA: -200 MiB / -0.20 ms; FP8-G32 on
   * Apple Silicon Metal 4: -230 MiB UMA / -2.3 ms with identical G_Spec; target stays 100% native BF16 0-ULP;
   * opt out via LOOM_QWEN4_DFLASH2_DENSE_QUANT=bf16). */
  if (!unified_memory_ && loom_cuda_has_sm120_mxfp8() != 0) {
    dflash2_.dense_quant = Qwen4DenseQuant::kRowFP8;
  } else if (unified_memory_ && loom_device_nvfp4_scales_are_linear() != 0) {
    dflash2_.dense_quant = Qwen4DenseQuant::kFP8;
  } else {
    dflash2_.dense_quant = dense_proj_quant_;
  }
  if (const std::string& dq = tc.qwen4_dflash2_dense_quant; !dq.empty()) {
    if (dq == "bf16" || dq == "BF16") {
      dflash2_.dense_quant = Qwen4DenseQuant::kBF16;
    } else if ((dq == "mxfp8" || dq == "MXFP8") && !unified_memory_ && loom_cuda_has_sm120_mxfp8() != 0) {
      dflash2_.dense_quant = Qwen4DenseQuant::kRowFP8;
    } else if ((dq == "fp8" || dq == "FP8") && loom_device_nvfp4_scales_are_linear() != 0) {
      dflash2_.dense_quant = Qwen4DenseQuant::kFP8;
    }
  }
  const Qwen4DenseQuant df_q = dflash2_.dense_quant;

  if ((st = upload_dense_mat_from(dflash2_.loader, "fc.weight", df_q, dflash2_.fc)) != LOOM_OK ||
      (st = upload_bf16_from(dflash2_.loader, "hidden_norm.weight", dflash2_.hidden_norm, &vram_used_bytes_)) != LOOM_OK ||
      (st = upload_bf16_from(dflash2_.loader, "norm.weight", dflash2_.final_norm, &vram_used_bytes_)) != LOOM_OK ||
      (st = upload_bf16_from(dflash2_.loader, "candidate_selector.hidden_projection.weight", dflash2_.sel_hidden_proj, &vram_used_bytes_)) != LOOM_OK) {
    return st;
  }

  dflash2_.layers.resize(dflash2_.num_layers);
  for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
    auto& dl = dflash2_.layers[i];
    dl.layer_idx = i;
    dl.swa_window = is_full[i] ? 0 : swa_win;
    const std::string lp = "layers." + std::to_string(i);
    const std::string sa = lp + ".self_attn";
    const std::string mlp = lp + ".mlp";
    if ((st = upload_bf16_from(dflash2_.loader, lp + ".input_layernorm.weight", dl.input_layernorm, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, lp + ".post_attention_layernorm.weight", dl.post_attention_layernorm, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, lp + ".attention_conv.base_kernel", dl.attn_conv.base_kernel, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, lp + ".attention_conv.kernel_projection.weight", dl.attn_conv.kernel_projection, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, lp + ".mlp_conv.base_kernel", dl.mlp_conv.base_kernel, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, lp + ".mlp_conv.kernel_projection.weight", dl.mlp_conv.kernel_projection, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_dense_concat_from(dflash2_.loader,
                                       {sa + ".q_proj.weight", sa + ".k_proj.weight", sa + ".v_proj.weight"},
                                       df_q, dl.qkv_proj)) != LOOM_OK ||
        (st = upload_dense_mat_from(dflash2_.loader, sa + ".o_proj.weight", df_q, dl.o_proj)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, sa + ".q_norm.weight", dl.q_norm, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_bf16_from(dflash2_.loader, sa + ".k_norm.weight", dl.k_norm, &vram_used_bytes_)) != LOOM_OK ||
        (st = upload_dense_concat_from(dflash2_.loader,
                                       {mlp + ".gate_proj.weight", mlp + ".up_proj.weight"},
                                       df_q, dl.gate_up_proj)) != LOOM_OK ||
        (st = upload_dense_mat_from(dflash2_.loader, mlp + ".down_proj.weight", df_q, dl.down_proj)) != LOOM_OK) {
      return st;
    }
  }

  /* Bind zero-copy host mmap pointers for [V, 256] candidate selector codebooks (0 extra VRAM!). */
  const auto* m_pred = dflash2_.loader.find_tensor("candidate_selector.predecessor_codebook");
  const auto* m_succ = dflash2_.loader.find_tensor("candidate_selector.successor_codebook");
  dflash2_.pred_codebook_bf16 = static_cast<const uint16_t*>(dflash2_.loader.tensor_mmap_ptr("candidate_selector.predecessor_codebook"));
  dflash2_.succ_codebook_bf16 = static_cast<const uint16_t*>(dflash2_.loader.tensor_mmap_ptr("candidate_selector.successor_codebook"));
  if (!m_pred || !m_succ || !dflash2_.pred_codebook_bf16 || !dflash2_.succ_codebook_bf16 ||
      m_pred->dtype != blocks::SafetensorDType::kBF16 || m_succ->dtype != blocks::SafetensorDType::kBF16) {
    std::fprintf(stderr, "[Loom][Qwen4][DFlash2] Missing/invalid candidate_selector codebooks\n");
    return LOOM_ERR_IO;
  }
  if (!experts_l3_tiered_) {
    pal::advise_willneed(dflash2_.pred_codebook_bf16, static_cast<size_t>(m_pred->nbytes));
    pal::advise_willneed(dflash2_.succ_codebook_bf16, static_cast<size_t>(m_succ->nbytes));
    auto touch_pages = [](const void* base, size_t nbytes) {
      const auto* p = static_cast<const uint8_t*>(base);
      uint64_t acc = 0;
      for (size_t off = 0; off < nbytes; off += 4096) acc += p[off];
      volatile uint64_t sink = acc;
      (void)sink;
    };
    touch_pages(dflash2_.pred_codebook_bf16, static_cast<size_t>(m_pred->nbytes));
    touch_pages(dflash2_.succ_codebook_bf16, static_cast<size_t>(m_succ->nbytes));
  }

  dflash2_.enabled = true;
  const double df_gib = static_cast<double>(vram_used_bytes_ - vram_before) / (1024.0 * 1024.0 * 1024.0);
  const double load_ms = static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
  std::fprintf(stderr,
               "[Loom][Qwen4][DFlash2] Loaded official 5L DFlash2+Selector drafter from %s (+%.2f GiB GPU + mmap codebooks in %.0f ms | "
               "block=%d proposals=%d topk=%d swa=%d causal=%d dense=%s lm_head=%s)\n",
               dflash2_dir.c_str(), df_gib, load_ms, dflash2_.block_size, dflash2_.num_proposals, dflash2_.selector_top_k,
               swa_win, dflash2_.is_causal ? 1 : 0,
               qwen4_dense_quant_name(dflash2_.dense_quant),
               (!dflash2_.use_bf16_lm_head && mtp_.use_sm120_nvfp4_lm_head)
                   ? "SM120-NVFP4-draft"
                   : ((!dflash2_.use_bf16_lm_head && mtp_.use_nvfp4_lm_head) ? "NVFP4-draft"
                                                                             : qwen4_dense_quant_name(lm_head_.quant)));
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_dflash2_kv_capacity(Qwen4SeqState& seq, int32_t needed_len) {
  if (!dflash2_.enabled || seq.dflash2_disabled_for_long_ctx) return LOOM_OK;
  if (LoomStatus wst = wait_dflash2_commit_on_main_stream(); wst != LOOM_OK) return wst;
  if (seq.dflash2_kv_caches.size() != dflash2_.num_layers) {
    seq.dflash2_kv_caches.resize(dflash2_.num_layers);
  }
  const int32_t full_needed = std::min<int32_t>(needed_len, dflash2_max_ctx_len_);
  bool any_grow = false;
  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    const int32_t swa = dflash2_.layers[dl].swa_window;
    const auto& c = seq.dflash2_kv_caches[dl];
    if (swa > 0) {
      if (c.cap == 0) any_grow = true;
    } else if (full_needed > c.cap) {
      any_grow = true;
    }
  }
  if (!any_grow) return LOOM_OK;

  const size_t kv_stride = static_cast<size_t>(dflash2_.num_key_value_heads) * dflash2_.head_dim * 2ULL;
  std::vector<DevBuf> new_k(dflash2_.num_layers);
  std::vector<DevBuf> new_v(dflash2_.num_layers);
  std::vector<int32_t> new_caps(dflash2_.num_layers, 0);
  std::vector<int32_t> new_rings(dflash2_.num_layers, 0);
  std::vector<bool> did_grow(dflash2_.num_layers, false);

  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    const int32_t swa = dflash2_.layers[dl].swa_window;
    auto& c = seq.dflash2_kv_caches[dl];
    if (swa > 0) {
      if (c.cap > 0) continue;
      /* Power-of-two ring buffer >= swa_window + block_size + 512 (4096 for SWA=2048 -> 4 MiB/layer = 20 MiB total!). */
      int32_t rcap = 2048;
      while (rcap < swa + dflash2_.block_size + 512) rcap *= 2;
      if (!new_k[dl].alloc(static_cast<size_t>(rcap) * kv_stride, &vram_used_bytes_) ||
          !new_v[dl].alloc(static_cast<size_t>(rcap) * kv_stride, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      new_caps[dl] = rcap;
      new_rings[dl] = rcap;
      did_grow[dl] = true;
      continue;
    }
    if (full_needed <= c.cap) continue;
    int32_t ncap = std::max<int32_t>(2048, c.cap);
    if (full_needed <= 16384) {
      while (ncap < full_needed) ncap *= 2;
    } else {
      const int32_t slab = (full_needed <= 131072) ? 32768 : 65536;
      ncap = std::max<int32_t>(ncap, ((full_needed + slab - 1) / slab) * slab);
      if (ncap > dflash2_max_ctx_len_) ncap = dflash2_max_ctx_len_;
    }
    if (!new_k[dl].alloc(static_cast<size_t>(ncap) * kv_stride, &vram_used_bytes_) ||
        !new_v[dl].alloc(static_cast<size_t>(ncap) * kv_stride, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (seq.dflash2_ctx_len > 0 && c.cap > 0) {
      const size_t used = static_cast<size_t>(std::min<int32_t>(seq.dflash2_ctx_len, c.cap)) * kv_stride;
      if (loom_cuda_memcpy_d2d(stream_, new_k[dl].ptr, c.k_cache.ptr, used) != 0 ||
          loom_cuda_memcpy_d2d(stream_, new_v[dl].ptr, c.v_cache.ptr, used) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    new_caps[dl] = ncap;
    new_rings[dl] = 0;
    did_grow[dl] = true;
  }
  if (loom_cuda_stream_sync(stream_) != 0) return LOOM_ERR_CUDA;
  seq.destroy_dflash2_graphs();
  for (uint32_t dl = 0; dl < dflash2_.num_layers; ++dl) {
    if (!did_grow[dl]) continue;
    auto& c = seq.dflash2_kv_caches[dl];
    c.k_cache = std::move(new_k[dl]);
    c.v_cache = std::move(new_v[dl]);
    c.cap = new_caps[dl];
    c.ring_cap = new_rings[dl];
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::wait_dflash2_commit_on_main_stream() {
  if (!dflash2_commit_inflight_ || !dflash2_commit_done_ev_) return LOOM_OK;
  if (loom_cuda_stream_wait_event(stream_, dflash2_commit_done_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }
  dflash2_commit_inflight_ = false;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::dflash2_commit_context_kv(Qwen4SeqState& seq,
                                                      int32_t start_pos,
                                                      int32_t count,
                                                      bool async_aux_stream,
                                                      bool stream_already_idle) {
  if (!dflash2_.enabled || count <= 0) return LOOM_OK;
  if (seq.dflash2_disabled_for_long_ctx || start_pos + count > dflash2_max_ctx_len_) {
    release_seq_dflash2_kv(seq);
    return LOOM_OK;
  }
  LoomStatus st = wait_dflash2_commit_on_main_stream();
  if (st != LOOM_OK) return st;
  st = ensure_scratch(count);
  if (st != LOOM_OK) return st;
  st = ensure_dflash2_kv_capacity(seq, start_pos + count + dflash2_.block_size);
  if (st != LOOM_OK) return st;

  const int32_t D = static_cast<int32_t>(dflash2_.hidden_size);
  const int32_t Hq = static_cast<int32_t>(dflash2_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(dflash2_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(dflash2_.head_dim);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t ROT = static_cast<int32_t>(dflash2_.rotary_dim);

  const bool df_needs_mxfp8 = (sm120_mxfp8_active_ || dflash2_.dense_quant == Qwen4DenseQuant::kRowFP8);
  const bool use_aux =
      (async_aux_stream && !unified_memory_ && count <= 8 &&
       aux_stream_ != nullptr && dflash2_commit_start_ev_ != nullptr && dflash2_commit_done_ev_ != nullptr &&
       scratch_.dflash2_commit_pos.ptr != nullptr && scratch_.dflash2_commit_k.ptr != nullptr &&
       (!df_needs_mxfp8 || (scratch_.dflash2_commit_mxfp8_fp8.ptr != nullptr && scratch_.dflash2_commit_mxfp8_sc.ptr != nullptr)));
  void* exec_stream = use_aux ? aux_stream_ : stream_;
  void* pos_dev_ptr = use_aux ? scratch_.dflash2_commit_pos.ptr : scratch_.positions.ptr;
  void* k_dev_ptr = use_aux ? scratch_.dflash2_commit_k.ptr : scratch_.attn_k.ptr;
  void* mxfp8_fp8_ptr = use_aux ? scratch_.dflash2_commit_mxfp8_fp8.ptr : scratch_.mxfp8_act_fp8.ptr;
  void* mxfp8_sc_ptr = use_aux ? scratch_.dflash2_commit_mxfp8_sc.ptr : scratch_.mxfp8_act_sc.ptr;

  if (use_aux) {
    if (!stream_already_idle &&
        (loom_cuda_event_record(dflash2_commit_start_ev_, stream_) != 0 ||
         loom_cuda_stream_wait_event(aux_stream_, dflash2_commit_start_ev_) != 0)) {
      return LOOM_ERR_CUDA;
    }
    int32_t* commit_pos = h_aux_pos_pin_.as<int32_t>() + static_cast<size_t>(aux_pos_ring_) * 8u;
    aux_pos_ring_ = (aux_pos_ring_ + 1u) & 7u;
    for (int32_t i = 0; i < count; ++i) commit_pos[i] = start_pos + i;
    if (loom_cuda_memcpy_h2d(exec_stream, pos_dev_ptr, commit_pos,
                             static_cast<size_t>(count) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else if (count <= 64) {
    int32_t* h_pos = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
    main_io_ring_ = (main_io_ring_ + 1u) & 7u;
    for (int32_t i = 0; i < count; ++i) h_pos[i] = start_pos + i;
    if (loom_cuda_memcpy_h2d(exec_stream, pos_dev_ptr, h_pos,
                             static_cast<size_t>(count) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  } else {
    host_positions_.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) host_positions_[static_cast<size_t>(i)] = start_pos + i;
    if (loom_cuda_memcpy_h2d(exec_stream, pos_dev_ptr, host_positions_.data(),
                             static_cast<size_t>(count) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  auto run_linear_slice_on = [&](const Qwen4DenseMat& w, int32_t row_off, int32_t num_rows,
                                 const void* a_bf16, int32_t m, void* out_bf16) -> LoomStatus {
    return run_dense_linear_slice_on(exec_stream, w, row_off, num_rows, a_bf16, m, out_bf16,
                                     0.0f, false, mxfp8_fp8_ptr, mxfp8_sc_ptr);
  };

  auto finish_commit = [&]() -> LoomStatus {
    if (use_aux) {
      if (loom_cuda_event_record(dflash2_commit_done_ev_, aux_stream_) != 0) return LOOM_ERR_CUDA;
      dflash2_commit_inflight_ = true;
    }
    seq.dflash2_ctx_len = start_pos + count;
    return LOOM_OK;
  };

  const int32_t* d_pos = static_cast<const int32_t*>(pos_dev_ptr);
  auto run_commit_body = [&](bool graph_mode) -> LoomStatus {
    LoomStatus lst = run_linear_slice_on(dflash2_.fc, 0, dflash2_.fc.rows, scratch_.dflash2_aux_h.ptr, count, scratch_.dflash2_ctx.ptr);
    if (lst != LOOM_OK) return lst;
    const int32_t norm_rc = dflash2_.use_gemma_norm
                                ? loom_dev_rmsnorm_plus1_bf16(exec_stream, scratch_.dflash2_ctx.ptr, dflash2_.hidden_norm.ptr,
                                                              count, D, 1, dflash2_.rms_norm_eps, scratch_.dflash2_ctx.ptr)
                                : loom_cuda_rmsnorm_bf16(exec_stream, scratch_.dflash2_ctx.ptr, dflash2_.hidden_norm.ptr,
                                                         count, D, dflash2_.rms_norm_eps, scratch_.dflash2_ctx.ptr);
    if (norm_rc != 0) return LOOM_ERR_CUDA;

    const size_t kv_dst_off = static_cast<size_t>(start_pos) * static_cast<size_t>(KV_DIM) * 2ULL;
    for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
      const auto& dl = dflash2_.layers[i];
      auto& kv = seq.dflash2_kv_caches[i];
      if ((lst = run_linear_slice_on(dl.qkv_proj, Q_DIM, 2 * KV_DIM,
                                     scratch_.dflash2_ctx.ptr, count, scratch_.dflash2_ctx_kv.ptr)) != LOOM_OK) {
        return lst;
      }
      if (loom_cuda_copy_strided_bf16(exec_stream, scratch_.dflash2_ctx_kv.ptr, 2 * KV_DIM, 0,
                                      k_dev_ptr, KV_DIM, 0, count, KV_DIM) != 0 ||
          scatter_dflash2_kv_rows(exec_stream, scratch_.dflash2_ctx_kv.ptr, 2 * KV_DIM, KV_DIM,
                                  kv.v_cache.ptr, kv_dst_off, d_pos, count, KV_DIM, kv.ring_cap, graph_mode) != 0) {
        return LOOM_ERR_CUDA;
      }
      const int32_t kn_rc = dflash2_.use_gemma_norm
                                ? loom_dev_rmsnorm_plus1_bf16(exec_stream, k_dev_ptr, dl.k_norm.ptr,
                                                              count * Hkv, HD, 1, dflash2_.rms_norm_eps, k_dev_ptr)
                                : loom_cuda_rmsnorm_bf16(exec_stream, k_dev_ptr, dl.k_norm.ptr,
                                                         count * Hkv, HD, dflash2_.rms_norm_eps, k_dev_ptr);
      if (kn_rc != 0 ||
          loom_dev_rope_neox_partial_bf16(exec_stream, k_dev_ptr, d_pos,
                                          count, Hkv, HD, ROT, dflash2_.rope_theta) != 0 ||
          scatter_dflash2_kv_rows(exec_stream, k_dev_ptr, KV_DIM, 0,
                                  kv.k_cache.ptr, kv_dst_off, d_pos, count, KV_DIM, kv.ring_cap, graph_mode) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };

  if (cuda_graph_enabled_ && !unified_memory_ && count >= 1 && count <= 8 && !seq.dflash2_kv_caches.empty()) {
    const uint64_t kv_sig = seq.dflash2_kv_sig();
    const void* aux_h = scratch_.dflash2_aux_h.ptr;
    for (const auto& g : seq.dflash2_commit_graphs) {
      if (g.exec && g.count == count && g.kv_sig == kv_sig && g.aux_h_ptr == aux_h && g.on_aux_stream == use_aux) {
        if (loom_cuda_graph_launch(g.exec, exec_stream) != 0) return LOOM_ERR_CUDA;
        return finish_commit();
      }
    }
    void* exec = nullptr;
    if (capture_and_launch_graph(exec_stream, nullptr, [&]() { return run_commit_body(true); }, exec)) {
      seq.dflash2_commit_graphs.push_back({exec, count, kv_sig, aux_h, use_aux});
      if (loom_cuda_graph_launch(exec, exec_stream) != 0) return LOOM_ERR_CUDA;
      return finish_commit();
    }
  }
  st = run_commit_body(/*graph_mode=*/false);
  return (st == LOOM_OK) ? finish_commit() : st;
}

LoomStatus Qwen4FlashModel::decode_verify_dflash2(Qwen4SeqState& seq,
                                                  int32_t last_token,
                                                  uint32_t draft_k,
                                                  const LoomSamplingParams& sampling,
                                                  uint32_t* out_accepted_count,
                                                  int32_t* out_accepted_tokens,
                                                  LoomTokenLogprob* out_logprobs) {
  const int32_t max_ctx_len = static_cast<int32_t>(capabilities().max_context_len);
  const int32_t start_pos = seq.seq_len;
  if (start_pos < 0 || start_pos + 1 > max_ctx_len) return LOOM_ERR_INVALID_ARG;
  const uint32_t K = clamp_draft_k_to_context(
      draft_k, static_cast<uint32_t>(dflash2_.num_proposals),
      static_cast<uint32_t>(start_pos), capabilities().max_context_len);
  const int32_t B = dflash2_.block_size;        /* 8 */
  const int32_t PROPS = dflash2_.num_proposals; /* 7 */
  const int32_t TOPK = dflash2_.selector_top_k; /* 16 */
  const int32_t RANK = dflash2_.selector_rank;  /* 256 */
  int32_t actual_k = static_cast<int32_t>(K);
  int32_t actual_T = actual_k + 1;
  const float min_dflash2_cum_prob = dflash2_.min_cum_prob;
  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t Hq = static_cast<int32_t>(dflash2_.num_attention_heads);
  const int32_t Hkv = static_cast<int32_t>(dflash2_.num_key_value_heads);
  const int32_t HD = static_cast<int32_t>(dflash2_.head_dim);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t QKV_DIM = Q_DIM + 2 * KV_DIM;
  const int32_t I_df = static_cast<int32_t>(dflash2_.intermediate_size);
  const int32_t ROT = static_cast<int32_t>(dflash2_.rotary_dim);
  const int32_t CONV_N = 2 * dflash2_.conv_taps * (D / dflash2_.conv_group_size);

  if (start_pos + B > dflash2_max_ctx_len_ || start_pos + B > max_ctx_len || seq.dflash2_ctx_len != start_pos) {
    if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx && seq.has_last_backbone_h) {
      return decode_verify_mtp(seq, last_token, draft_k, sampling, out_accepted_count, out_accepted_tokens, out_logprobs);
    }
    int32_t next_tok = cfg_.eos_token_id;
    LoomStatus fst = forward_tokens(seq, &last_token, 1, /*emit_next_token=*/true, /*sync_mtp_cache=*/false,
                                    sampling, &next_tok, false, out_logprobs);
    if (fst != LOOM_OK) return fst;
    *out_accepted_count = 1u;
    out_accepted_tokens[0] = next_tok;
    return LOOM_OK;
  }
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  LoomStatus st = ensure_scratch(std::max<int32_t>(B, actual_T));
  if (st != LOOM_OK) return st;
  st = ensure_rollback_scratch();
  if (st != LOOM_OK) return st;
  st = ensure_seq_qsa_capacity(seq, start_pos + actual_T);
  if (st != LOOM_OK) return st;
  st = ensure_dflash2_kv_capacity(seq, start_pos + B);
  if (st != LOOM_OK) return st;
  reserve_token_history(seq.token_history, static_cast<size_t>(actual_T));

  const bool prof = profile_stages_;
  uint64_t tp0 = prof ? pal::monotonic_ns() : 0;
  double ms_dflash = 0, ms_sel = 0, ms_ple = 0, ms_verify = 0, ms_lm = 0, ms_post = 0;

  /* 1. Start non-blocking async PLE pread for anchor token immediately (overlaps behind 5L DFlash2!). */
  const Qwen4PleWeights* single_ple = find_single_ple_layer();
  const bool overlap_ple = (single_ple != nullptr && !single_ple->l2_ram_resident);
  const bool l2_ple = (single_ple != nullptr && single_ple->l2_ram_resident);
  const std::vector<int32_t> old_ple_prev = seq.ple_prev_tokens;
  const size_t ple_n_heads = static_cast<size_t>(cfg_.ple_num_heads());
  const size_t ple_tok_bytes = static_cast<size_t>(cfg_.ple_embed_dim);
  uint8_t* ple_hbuf = (overlap_ple || l2_ple) ? ensure_host_ple_buf(static_cast<size_t>(actual_T) * ple_tok_bytes) : nullptr;
  std::vector<int64_t> ple_step_rows;
  std::atomic<bool> ple_io_ok{true};
  bool ple_inflight = false;
  /* Ensure ANY pre-verify failure restores seq.ple_prev_tokens and drains async PLE I/O so retries stay 0-ULP! */
  struct PreVerifyPleGuard {
    Qwen4SeqState& s;
    const std::vector<int32_t>& saved_ple;
    const Qwen4PleWeights* ple_w;
    bool& inflight;
    bool armed = true;
    ~PreVerifyPleGuard() {
      if (armed) {
        if (inflight && ple_w) {
          ple_w->wait_parallel_io();
          inflight = false;
        }
        s.ple_prev_tokens = saved_ple;
      }
    }
  } pre_verify_ple_guard{seq, old_ple_prev, single_ple, ple_inflight, true};
  if (overlap_ple && ple_hbuf) {
    compute_ple_ngram_rows(*single_ple, seq.ple_prev_tokens, &last_token, 1, ple_step_rows);
    start_ple_pread_async(*single_ple, ple_step_rows.data(), ple_n_heads, ple_hbuf, ple_io_ok);
    ple_inflight = true;
  }

  int32_t verify_toks[Qwen4SeqState::kMaxDraftK + 1];
  verify_toks[0] = last_token;

  /* 2. Parallel 5-Layer Official DFlash2 Forward (block = [anchor, MASK*7]) + Rank-256 Top-16 Candidate Selector -> [T1..T7]. */
  if (actual_k >= 1) {
    if (LoomStatus wst = wait_dflash2_commit_on_main_stream(); wst != LOOM_OK) {
      if (ple_inflight) single_ple->wait_parallel_io();
      return wst;
    }
    int32_t* io_slot = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
    main_io_ring_ = (main_io_ring_ + 1u) & 7u;
    int32_t* block_ids = io_slot;
    int32_t* block_pos = io_slot + 16;
    block_ids[0] = last_token;
    for (int32_t i = 1; i < B; ++i) block_ids[i] = dflash2_.mask_token_id;
    for (int32_t i = 0; i < B; ++i) block_pos[i] = start_pos + i;

    if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, block_ids, static_cast<size_t>(B) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, block_pos, static_cast<size_t>(B) * sizeof(int32_t)) != 0) {
      if (ple_inflight) single_ple->wait_parallel_io();
      return LOOM_ERR_CUDA;
    }

    const int32_t* d_pos = static_cast<const int32_t*>(scratch_.positions.ptr);
    const size_t kv_blk_off = static_cast<size_t>(start_pos) * static_cast<size_t>(KV_DIM) * 2ULL;
    /* Slot 0 aligns with the anchor token; slots [1..block_size-1] predict the 7 parallel proposals. */
    const void* scored_h = static_cast<const uint8_t*>(scratch_.dflash2_draft_h.ptr) + static_cast<size_t>(D) * 2ULL;
    const bool use_nvfp4_head = (!dflash2_.use_bf16_lm_head && mtp_.use_nvfp4_lm_head);
    const int32_t norm_plus1 = dflash2_.use_gemma_norm ? 1 : 0;
    const int32_t causal_flag = dflash2_.is_causal ? 1 : 0;

    auto run_norm = [&](const void* src, const void* w, int32_t rows, int32_t dim, void* dst) -> int32_t {
      return dflash2_.use_gemma_norm
                 ? loom_dev_rmsnorm_plus1_bf16(stream_, src, w, rows, dim, 1, dflash2_.rms_norm_eps, dst)
                 : loom_cuda_rmsnorm_bf16(stream_, src, w, rows, dim, dflash2_.rms_norm_eps, dst);
    };

    auto run_dflash2_and_score = [&](bool graph_mode) -> LoomStatus {
      if (embed_lookup_tokens(block_ids, B, /*hc_mult=*/1, scratch_.dflash2_h.ptr) != LOOM_OK) {
        return LOOM_ERR_CUDA;
      }

      for (uint32_t i = 0; i < dflash2_.num_layers; ++i) {
        const auto& dl = dflash2_.layers[i];
        auto& kv = seq.dflash2_kv_caches[i];

        /* 2a. Attention sublayer: RMSNorm -> attn_conv.prepare -> QKV + RoPE + SWA GQA -> o_proj -> attn_conv.finish -> residual add */
        if (run_norm(scratch_.dflash2_h.ptr, dl.input_layernorm.ptr, B, D, scratch_.dflash2_norm.ptr) != 0 ||
            loom_cuda_gemm_bf16(stream_, scratch_.dflash2_norm.ptr, dl.attn_conv.kernel_projection.ptr, nullptr,
                                B, CONV_N, D, 1.0f, 0.0f, scratch_.dflash2_conv_delta.ptr) != 0 ||
            loom_dev_dflash_grouped_conv_bf16(stream_, scratch_.dflash2_norm.ptr, scratch_.dflash2_conv_delta.ptr,
                                              dl.attn_conv.base_kernel.ptr, B, D, B, dflash2_.conv_taps,
                                              dflash2_.conv_group_size, /*side=*/0, scratch_.dflash2_conv_in.ptr) != 0 ||
            run_dense_linear_bf16(dl.qkv_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_qkv.ptr) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (ROT <= 256 && (ROT & 1) == 0 && ROT <= HD) {
          if (loom_dev_dflash_qkv_prep_ring_bf16(
                  stream_, scratch_.dflash2_qkv.ptr, dl.q_norm.ptr, dl.k_norm.ptr,
                  d_pos, B, Hq, Hkv, HD, ROT, kv.ring_cap, norm_plus1, dflash2_.rope_theta, dflash2_.rms_norm_eps,
                  scratch_.attn_q.ptr, kv.k_cache.ptr, kv.v_cache.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else if (loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_qkv.ptr, QKV_DIM, 0,
                                               scratch_.attn_q.ptr, Q_DIM, 0, B, Q_DIM) != 0 ||
                   loom_cuda_copy_strided_bf16(stream_, scratch_.dflash2_qkv.ptr, QKV_DIM, Q_DIM,
                                               scratch_.attn_k.ptr, KV_DIM, 0, B, KV_DIM) != 0 ||
                   scatter_dflash2_kv_rows(stream_, scratch_.dflash2_qkv.ptr, QKV_DIM, Q_DIM + KV_DIM,
                                           kv.v_cache.ptr, kv_blk_off, d_pos, B, KV_DIM, kv.ring_cap, graph_mode) != 0 ||
                   run_norm(scratch_.attn_q.ptr, dl.q_norm.ptr, B * Hq, HD, scratch_.attn_q.ptr) != 0 ||
                   run_norm(scratch_.attn_k.ptr, dl.k_norm.ptr, B * Hkv, HD, scratch_.attn_k.ptr) != 0 ||
                   loom_dev_rope_neox_partial_bf16(stream_, scratch_.attn_q.ptr, d_pos,
                                                   B, Hq, HD, ROT, dflash2_.rope_theta) != 0 ||
                   loom_dev_rope_neox_partial_bf16(stream_, scratch_.attn_k.ptr, d_pos,
                                                   B, Hkv, HD, ROT, dflash2_.rope_theta) != 0 ||
                   scatter_dflash2_kv_rows(stream_, scratch_.attn_k.ptr, KV_DIM, 0,
                                           kv.k_cache.ptr, kv_blk_off, d_pos, B, KV_DIM, kv.ring_cap, graph_mode) != 0) {
          return LOOM_ERR_CUDA;
        }

        if (loom_dev_gqa_attn_dflash_ring_ex_bf16(
                stream_, scratch_.attn_q.ptr, kv.k_cache.ptr, kv.v_cache.ptr, d_pos, B,
                graph_mode ? 0 : (start_pos + B), kv.ring_cap, dl.swa_window, causal_flag,
                Hq, Hkv, HD, attn_scale, scratch_.attn_out.ptr) != 0 ||
            run_dense_linear_bf16(dl.o_proj, scratch_.attn_out.ptr, B, scratch_.dflash2_conv_in.ptr) != LOOM_OK ||
            loom_dev_dflash_grouped_conv_add_bf16(stream_, scratch_.dflash2_conv_in.ptr, scratch_.dflash2_conv_delta.ptr,
                                                  dl.attn_conv.base_kernel.ptr, B, D, B, dflash2_.conv_taps,
                                                  dflash2_.conv_group_size, /*side=*/1, scratch_.dflash2_h.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }

        /* 2b. Dense SwiGLU MLP sublayer: RMSNorm -> mlp_conv.prepare -> gate_up + SwiGLU + down -> mlp_conv.finish + residual add */
        if (run_norm(scratch_.dflash2_h.ptr, dl.post_attention_layernorm.ptr, B, D, scratch_.dflash2_norm.ptr) != 0 ||
            loom_cuda_gemm_bf16(stream_, scratch_.dflash2_norm.ptr, dl.mlp_conv.kernel_projection.ptr, nullptr,
                                B, CONV_N, D, 1.0f, 0.0f, scratch_.dflash2_conv_delta.ptr) != 0 ||
            loom_dev_dflash_grouped_conv_bf16(stream_, scratch_.dflash2_norm.ptr, scratch_.dflash2_conv_delta.ptr,
                                              dl.mlp_conv.base_kernel.ptr, B, D, B, dflash2_.conv_taps,
                                              dflash2_.conv_group_size, /*side=*/0, scratch_.dflash2_conv_in.ptr) != 0 ||
            run_dense_linear_bf16(dl.gate_up_proj, scratch_.dflash2_conv_in.ptr, B, scratch_.dflash2_mlp_gu.ptr) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (!unified_memory_ && dl.down_proj.quant == Qwen4DenseQuant::kRowFP8 && B <= 32 &&
            (I_df & 127) == 0 && scratch_.mxfp8_act_fp8.ptr && scratch_.mxfp8_act_sc.ptr) {
          if (loom_dev_swiglu_split_mxfp8(stream_, scratch_.dflash2_mlp_gu.ptr, B, I_df,
                                          scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr) != 0 ||
              loom_cuda_gemm_mxfp8_decode_bf16(stream_, scratch_.mxfp8_act_fp8.ptr, scratch_.mxfp8_act_sc.ptr,
                                               dl.down_proj.data.ptr, static_cast<const float*>(dl.down_proj.scales.ptr),
                                               nullptr, B, dl.down_proj.rows, dl.down_proj.cols, 1.0f, 0.0f,
                                               scratch_.dflash2_conv_in.ptr) != 0) {
            return LOOM_ERR_CUDA;
          }
        } else if (loom_dev_swiglu_split_bf16(stream_, scratch_.dflash2_mlp_gu.ptr, B, I_df,
                                              scratch_.dflash2_mlp_gate.ptr) != 0 ||
                   run_dense_linear_bf16(dl.down_proj, scratch_.dflash2_mlp_gate.ptr, B, scratch_.dflash2_conv_in.ptr) != LOOM_OK) {
          return LOOM_ERR_CUDA;
        }
        if (loom_dev_dflash_grouped_conv_add_bf16(stream_, scratch_.dflash2_conv_in.ptr, scratch_.dflash2_conv_delta.ptr,
                                                  dl.mlp_conv.base_kernel.ptr, B, D, B, dflash2_.conv_taps,
                                                  dflash2_.conv_group_size, /*side=*/1, scratch_.dflash2_h.ptr) != 0) {
          return LOOM_ERR_CUDA;
        }
      }

      /* Final RMSNorm -> draft_h [8, 2048]. */
      if (run_norm(scratch_.dflash2_h.ptr, dflash2_.final_norm.ptr, B, D, scratch_.dflash2_draft_h.ptr) != 0) {
        return LOOM_ERR_CUDA;
      }

      /* 3. Batched M=7 lm_head on scored proposal slots + GPU Top-16 + hidden_projection + zero-copy mapped signal! */
      const bool dflash_mapped =
          (!unified_memory_ && use_mapped_step_signal_ && d_step_pkt_mapped_.ptr != nullptr &&
           d_step_flag_mapped_.ptr != nullptr && scratch_.dflash2_sel_pkt_bytes > 0u &&
           (scratch_.dflash2_sel_pkt_bytes & 15u) == 0u &&
           scratch_.dflash2_sel_pkt_bytes <= d_step_pkt_mapped_.bytes);
      LoomStatus lst = run_draft_lm_head_f32out(scored_h, PROPS, use_nvfp4_head);
      if (lst != LOOM_OK) return lst;
      if (loom_dev_topk_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                            PROPS, V, TOPK,
                            static_cast<int32_t*>(scratch_.dflash2_topk_ids_ptr()),
                            static_cast<float*>(scratch_.dflash2_topk_vals_ptr())) != 0 ||
          loom_cuda_gemm_bf16(stream_, scored_h, dflash2_.sel_hidden_proj.ptr, nullptr,
                              PROPS, RANK, D, 1.0f, 0.0f, scratch_.dflash2_sel_proj_ptr()) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (dflash_mapped) {
        if (publish_mapped_step_signal(scratch_.dflash2_sel_pkt.ptr, scratch_.dflash2_sel_pkt_bytes) != 0) {
          return LOOM_ERR_CUDA;
        }
      } else if (!unified_memory_ &&
                 loom_cuda_memcpy_d2h(stream_, h_dflash2_sel_pin_.data(), scratch_.dflash2_sel_pkt.ptr,
                                      scratch_.dflash2_sel_pkt_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    };

    last_step_used_mapped_signal_ = false;
    const bool dflash_mapped_sig =
        (!unified_memory_ && use_mapped_step_signal_ && d_step_pkt_mapped_.ptr != nullptr &&
         d_step_flag_mapped_.ptr != nullptr && scratch_.dflash2_sel_pkt_bytes > 0u &&
         (scratch_.dflash2_sel_pkt_bytes & 15u) == 0u &&
         scratch_.dflash2_sel_pkt_bytes <= d_step_pkt_mapped_.bytes);
    const bool eligible_dflash_graph =
        cuda_graph_enabled_ && !unified_memory_ && !embed_l3_ondemand_ && !seq.dflash2_kv_caches.empty();
    if (eligible_dflash_graph) {
      const uint64_t kv_sig = seq.dflash2_kv_sig();
      const void* dh_ptr = scratch_.dflash2_h.ptr;
      const void* sel_dev_ptr = scratch_.dflash2_sel_pkt.ptr;
      const void* sel_host_ptr = dflash_mapped_sig ? d_step_pkt_mapped_.host_ptr : h_dflash2_sel_pin_.data();
      bool launched = false;
      for (const auto& g : seq.dflash2_graphs) {
        if (g.exec && g.kv_sig == kv_sig && g.dflash2_h_ptr == dh_ptr &&
            g.dflash2_sel_pkt_ptr == sel_dev_ptr && g.h_dflash2_sel_ptr == sel_host_ptr) {
          if (loom_cuda_graph_launch(g.exec, stream_) != 0) {
            if (ple_inflight) single_ple->wait_parallel_io();
            return LOOM_ERR_CUDA;
          }
          if (dflash_mapped_sig) note_mapped_step_signal_submitted();
          launched = true;
          break;
        }
      }
      if (!launched) {
        if (!seq.dflash2_graph_warm) {
          st = run_dflash2_and_score(/*graph_mode=*/true);
          if (st != LOOM_OK) { if (ple_inflight) single_ple->wait_parallel_io(); return st; }
          seq.dflash2_graph_warm = true;
        } else {
          bool can_cache = true;
          try {
            seq.dflash2_graphs.reserve(seq.dflash2_graphs.size() + 1u);
          } catch (const std::bad_alloc&) {
            can_cache = false;
          }
          void* exec = nullptr;
          bool captured = false;
          if (can_cache) {
            GraphCaptureScope cap_scope{graph_capturing_};
            captured = capture_and_launch_graph(stream_, "dflash2", [&]() { return run_dflash2_and_score(true); }, exec);
          }
          if (captured) {
            seq.dflash2_graphs.push_back({exec, kv_sig, dh_ptr, sel_dev_ptr, sel_host_ptr});
            if (loom_cuda_graph_launch(exec, stream_) != 0) {
              if (ple_inflight) single_ple->wait_parallel_io();
              return LOOM_ERR_CUDA;
            }
            if (dflash_mapped_sig) note_mapped_step_signal_submitted();
          } else if ((st = run_dflash2_and_score(/*graph_mode=*/false)) != LOOM_OK) {
            if (ple_inflight) single_ple->wait_parallel_io();
            return st;
          }
        }
      }
    } else if ((st = run_dflash2_and_score(/*graph_mode=*/false)) != LOOM_OK) {
      if (ple_inflight) single_ple->wait_parallel_io();
      return st;
    }

    const uint8_t* h_sel_base = nullptr;
    if (dflash_mapped_sig && last_step_used_mapped_signal_) {
      if (loom_dev_wait_mapped_signal(stream_, static_cast<const uint32_t*>(d_step_flag_mapped_.host_ptr),
                                      step_signal_seq_, /*timeout_ms=*/2000u) != 0) {
        if (ple_inflight) single_ple->wait_parallel_io();
        return LOOM_ERR_CUDA;
      }
      h_sel_base = static_cast<const uint8_t*>(d_step_pkt_mapped_.host_ptr);
    } else {
      if (loom_cuda_stream_sync(stream_) != 0) {
        if (ple_inflight) single_ple->wait_parallel_io();
        return LOOM_ERR_CUDA;
      }
      h_sel_base =
          unified_memory_ ? static_cast<const uint8_t*>(scratch_.dflash2_sel_pkt.ptr) : h_dflash2_sel_pin_.data();
    }
    const int32_t* h_cand_ids = reinterpret_cast<const int32_t*>(h_sel_base);
    const float* h_unary = reinterpret_cast<const float*>(h_sel_base + scratch_.dflash2_sel_vals_off);
    const uint16_t* h_proj_bf16 = reinterpret_cast<const uint16_t*>(h_sel_base + scratch_.dflash2_sel_proj_off);
    if (prof) {
      const uint64_t now = pal::monotonic_ns();
      ms_dflash = static_cast<double>(now - tp0) * 1e-6;
      tp0 = now;
    }

    /* Greedy left-to-right CandidateSelector walk anchored on last_token (~8 microseconds on CPU!). */
    const int32_t num_emit = std::min<int32_t>(PROPS, actual_k);
    {
      int32_t pred = last_token;
      float qvec[512];
      float cand_scores[32];
      float cum_prob = 1.0f;
      int32_t kept_k = 0;
      for (int32_t e = 0; e < num_emit; ++e) {
        const uint16_t* pred_row = (pred >= 0 && pred < V)
                                       ? (dflash2_.pred_codebook_bf16 + static_cast<size_t>(pred) * static_cast<size_t>(RANK))
                                       : nullptr;
        const uint16_t* ph_row = h_proj_bf16 + static_cast<size_t>(e) * static_cast<size_t>(RANK);
        if (pred_row) {
          for (int32_t r = 0; r < RANK; ++r) {
            qvec[r] = runtime::bf16_to_f32_host(pred_row[r]) * runtime::bf16_to_f32_host(ph_row[r]);
          }
        } else {
          std::memset(qvec, 0, static_cast<size_t>(RANK) * sizeof(float));
        }

        int32_t best_tok = h_cand_ids[e * TOPK];
        float best_score = -std::numeric_limits<float>::infinity();
        for (int32_t c = 0; c < TOPK; ++c) {
          const int32_t cid = h_cand_ids[e * TOPK + c];
          if (cid < 0 || cid >= V) {
            cand_scores[c] = -std::numeric_limits<float>::infinity();
            continue;
          }
          const uint16_t* succ_row = dflash2_.succ_codebook_bf16 + static_cast<size_t>(cid) * static_cast<size_t>(RANK);
          float dot = 0.0f;
          for (int32_t r = 0; r < RANK; ++r) {
            dot += qvec[r] * runtime::bf16_to_f32_host(succ_row[r]);
          }
          const float sc = h_unary[e * TOPK + c] + dot;
          cand_scores[c] = sc;
          if (sc > best_score) {
            best_score = sc;
            best_tok = cid;
          }
        }
        verify_toks[1 + e] = best_tok;
        pred = best_tok;
        kept_k = 1 + e;

        if (min_dflash2_cum_prob > 0.0f) {
          float sum_exp = 0.0f;
          for (int32_t c = 0; c < TOPK; ++c) {
            if (std::isfinite(cand_scores[c])) sum_exp += std::exp(cand_scores[c] - best_score);
          }
          const float slot_prob = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          cum_prob *= slot_prob;
          if (cum_prob < min_dflash2_cum_prob) {
            break;
          }
        }
      }
      actual_k = kept_k;
      actual_T = actual_k + 1;
    }
    if (prof) {
      const uint64_t now = pal::monotonic_ns();
      ms_sel = static_cast<double>(now - tp0) * 1e-6;
      tp0 = now;
    }
  }

  /* 3. Stage PLE rows (inline ~1.5 us L2-RAM gather OR overlapped NVMe pread behind conv backup + L0)! */
  if (l2_ple && ple_hbuf) {
    if ((st = stage_l2_ple_rows(*single_ple, seq.ple_prev_tokens, verify_toks, actual_T, ple_hbuf, ple_step_rows)) != LOOM_OK) {
      return st;
    }
  } else if (overlap_ple && ple_hbuf) {
    if (ple_inflight) {
      single_ple->wait_parallel_io();
      ple_inflight = false;
      if (!ple_io_ok.load(std::memory_order_relaxed)) return LOOM_ERR_IO;
    }
    const int32_t ple_rem = actual_T - 1;
    if (ple_rem > 0) {
      compute_ple_ngram_rows(*single_ple, seq.ple_prev_tokens, verify_toks + 1, ple_rem, ple_step_rows);
      start_ple_pread_async(*single_ple, ple_step_rows.data(),
                            static_cast<size_t>(ple_rem) * ple_n_heads,
                            ple_hbuf + ple_tok_bytes, ple_io_ok);
      ple_inflight = true;
    }
  }

  /* 4. Ensure any async rollback from the previous step completed before target verify reads DeltaNet/PLE state! */
  if (LoomStatus wst = wait_rollback_on_main_stream(); wst != LOOM_OK) {
    if (ple_inflight) single_ple->wait_parallel_io();
    return wst;
  }

  /* 5. Unified 1-Launch Verify Graph + 0-ULP SPEC-EXACT target verification! */
  const bool has_penalties = sampling::has_logit_penalties(sampling);
  const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sampling);
  const bool greedy = (sampling.temperature <= 0.0f) && !has_penalties && !need_lp;
  const int32_t sample_k =
      (sampling.temperature > 0.0f && !has_penalties && !need_lp)
          ? ((sampling.top_k > 0 && sampling.top_k < V) ? sampling.top_k : V)
          : 0;
  const bool can_fuse_lm = greedy || (!has_penalties && !need_lp && sample_k > 0 && sample_k <= 64 &&
                                      scratch_.sample_topk_ids.ptr && scratch_.sample_topk_vals.ptr);
  const bool defer_ple_to_l1 = (overlap_ple && ple_inflight);
  const bool fused_verify_lm =
      (can_fuse_lm && !prof && !defer_ple_to_l1 && cuda_graph_enabled_ && !unified_memory_ &&
       (!experts_l1_cached_ || experts_l1_indirect_) && !experts_l3_tiered_ && !embed_l3_ondemand_ &&
       actual_T >= 1 && actual_T <= 8);
  const int32_t fused_lm_mode = fused_verify_lm ? (greedy ? -1 : sample_k) : 0;

  if (!fused_verify_lm) {
    st = backup_conv_states(seq, will_use_v2_pingpong(seq, actual_T));
    if (st != LOOM_OK) {
      if (ple_inflight) single_ple->wait_parallel_io();
      return st;
    }
    if (prof) {
      const uint64_t now = pal::monotonic_ns();
      ms_ple = static_cast<double>(now - tp0) * 1e-6;
      tp0 = now;
    }
  }

  if (overlap_ple && !defer_ple_to_l1 && ple_hbuf) {
    if (loom_cuda_memcpy_h2d(stream_, scratch_.ple_fp8.ptr, ple_hbuf,
                             static_cast<size_t>(actual_T) * ple_tok_bytes) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  pre_verify_ple_guard.armed = false;
  bool mutated = true;
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };
  return run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    st = run_backbone_tokens(seq, verify_toks, start_pos, actual_T, /*save_verify_inputs=*/true,
                             /*profile_step=*/false,
                             /*ple_already_staged=*/(l2_ple || (overlap_ple && !defer_ple_to_l1)),
                             /*capture_dflash2_aux=*/true, /*ple_async_inflight=*/defer_ple_to_l1, &ple_io_ok,
                             /*include_lm_mode=*/fused_lm_mode);
    ple_inflight = false;
    if (st != LOOM_OK) return fail_corrupt();
    if (prof) {
      if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
      const uint64_t now = pal::monotonic_ns();
      ms_verify = static_cast<double>(now - tp0) * 1e-6;
      tp0 = now;
    }

    const int32_t* d_verify_toks =
        last_step_used_v2_pingpong_
            ? graph_runner_.d_token_ids()
            : static_cast<const int32_t*>(scratch_.token_ids.ptr);
    const bool ran_fused_lm = last_step_ran_fused_lm_;
    const bool use_dev_spec_accept =
        (greedy && !ran_fused_lm && scratch_.spec_pipe_state.ptr != nullptr && d_verify_toks != nullptr);

    if (!ran_fused_lm) {
      st = run_hc_pre(final_hc_, scratch_.h.ptr, actual_T, scratch_.final_h.ptr, scratch_.h_norm.ptr, nullptr);
      if (st != LOOM_OK) return fail_corrupt();

      if (dflash2_.needs_final_layer_aux) {
        st = copy_dflash2_aux_if_target(active_num_layers_ - 1u, scratch_.final_h.ptr, actual_T);
        if (st != LOOM_OK) return fail_corrupt();
      }

      st = run_dense_linear_f32out(lm_head_, scratch_.final_h.ptr, actual_T,
                                   static_cast<float*>(scratch_.logits_f32.ptr));
      if (st != LOOM_OK) return fail_corrupt();
      if (greedy) {
        if (loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                                 actual_T, V, static_cast<int32_t*>(scratch_.argmax_id.ptr)) != 0) {
          return fail_corrupt();
        }
        if (use_dev_spec_accept &&
            loom_dev_spec_greedy_accept(stream_, static_cast<const int32_t*>(scratch_.argmax_id.ptr),
                                        d_verify_toks, actual_k, start_pos,
                                        static_cast<LoomSpecPipeState*>(scratch_.spec_pipe_state.ptr)) != 0) {
          return fail_corrupt();
        }
      }
    }

    /* Stage accepted tokens locally — NEVER publish *out_accepted_count, seq.seq_len, or seq.token_history
     * until all fallible post-verify commits and DeltaNet/PLE/QSA rollbacks succeed! */
    uint32_t accepted = 1u;
    int32_t local_acc_tokens[Qwen4SeqState::kMaxDraftK + 1] = {};
    int32_t* target_toks = nullptr;
    if (greedy) {
      if (use_dev_spec_accept) {
        const LoomSpecPipeState* ps = nullptr;
        if (unified_memory_) {
          if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
          ps = static_cast<const LoomSpecPipeState*>(scratch_.spec_pipe_state.ptr);
          target_toks = static_cast<int32_t*>(scratch_.argmax_id.ptr);
        } else {
          auto* h_ps = reinterpret_cast<LoomSpecPipeState*>(
              h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u);
          main_io_ring_ = (main_io_ring_ + 1u) & 7u;
          if (loom_cuda_memcpy_d2h(stream_, h_ps, scratch_.spec_pipe_state.ptr, sizeof(LoomSpecPipeState)) != 0 ||
              loom_cuda_stream_sync(stream_) != 0) {
            return fail_corrupt();
          }
          ps = h_ps;
        }
        accepted = static_cast<uint32_t>(std::max<int32_t>(1, std::min<int32_t>(ps->accepted_count, actual_T)));
        for (uint32_t j = 0; j < accepted; ++j) {
          local_acc_tokens[j] = ps->accepted_tokens[j];
        }
      } else {
        if (ran_fused_lm && last_step_used_mapped_signal_) {
          if (loom_dev_wait_mapped_signal(stream_, static_cast<const uint32_t*>(d_step_flag_mapped_.host_ptr),
                                          step_signal_seq_, /*timeout_ms=*/2000u) != 0) {
            return fail_corrupt();
          }
          target_toks = static_cast<int32_t*>(d_step_pkt_mapped_.host_ptr);
        } else if (ran_fused_lm && h_verify_argmax_pin_.data() &&
                   static_cast<size_t>(actual_T) * sizeof(int32_t) <= h_verify_argmax_pin_.cap) {
          target_toks = h_verify_argmax_pin_.as<int32_t>();
          if (loom_cuda_stream_sync(stream_) != 0) {
            return fail_corrupt();
          }
        } else {
          target_toks = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
          main_io_ring_ = (main_io_ring_ + 1u) & 7u;
          if (loom_cuda_memcpy_d2h(stream_, target_toks, scratch_.argmax_id.ptr,
                                   static_cast<size_t>(actual_T) * sizeof(int32_t)) != 0 ||
              loom_cuda_stream_sync(stream_) != 0) {
            return fail_corrupt();
          }
        }
        local_acc_tokens[0] = target_toks[0];
        for (int32_t j = 0; j < actual_k; ++j) {
          if (target_toks[j] == verify_toks[j + 1]) {
            local_acc_tokens[accepted++] = target_toks[j + 1];
          } else {
            break;
          }
        }
      }
    } else {
      st = verify_spec_logits_sampling(seq, sampling, start_pos, actual_k, verify_toks, &accepted,
                                       local_acc_tokens, /*topk_already_computed=*/ran_fused_lm,
                                       out_logprobs);
      if (st != LOOM_OK) return fail_corrupt();
    }
    if (prof) {
      const uint64_t now = pal::monotonic_ns();
      ms_lm = static_cast<double>(now - tp0) * 1e-6;
      tp0 = now;
    }

    if (experts_l1_indirect_) {
      st = maintain_indirect_l1_experts();
      if (st != LOOM_OK) return fail_corrupt();
    }

    /* 6. Commit accepted target features into 5L DFlash2 SWA KV + DeltaNet/PLE/QSA commit/rollback BEFORE
     *    advancing seq.seq_len, seq.token_history, or publishing *out_accepted_count! */
    if (mtp_.enabled && !seq.mtp_disabled_for_long_ctx) {
      const void* last_ok_h = static_cast<const uint8_t*>(scratch_.h.ptr) +
                              static_cast<size_t>(accepted - 1u) * static_cast<size_t>(HCD) * 2ULL;
      if (loom_cuda_copy_strided_bf16(stream_, last_ok_h, HCD, 0, seq.last_backbone_h.ptr, HCD, 0, 1, HCD) != 0) {
        return fail_corrupt();
      }
      seq.has_last_backbone_h = true;
    }

    /* Commit accepted target context features [0..accepted-1] asynchronously on aux_stream_ (0 ms stall!). */
    st = dflash2_commit_context_kv(seq, start_pos, static_cast<int32_t>(accepted),
                                   /*async_aux_stream=*/true, /*stream_already_idle=*/true);
    if (st != LOOM_OK) return fail_corrupt();

    /* 7. Commit or rollback DeltaNet/PLE/QSA states (overlaps behind next step's 5L DFlash2!). */
    if (accepted == static_cast<uint32_t>(actual_T)) {
      st = commit_delta_states(seq, /*async_rollback_stream=*/true);
      if (st != LOOM_OK) return fail_corrupt();
    } else {
      st = rollback_verify_state(seq, start_pos, static_cast<int32_t>(accepted), old_ple_prev, verify_toks,
                                 /*async_rollback_stream=*/true);
      if (st != LOOM_OK) return fail_corrupt();
    }

    if (prof) {
      if (loom_cuda_stream_sync(stream_) != 0) return fail_corrupt();
      ms_post = static_cast<double>(pal::monotonic_ns() - tp0) * 1e-6;
      const double tot = ms_dflash + ms_sel + ms_ple + ms_verify + ms_lm + ms_post;
      std::fprintf(stderr,
                   "[Loom][Qwen4][DFlash2-Prof pos=%d acc=%u/%d] tot=%.2fms | dflash=%.2f sel=%.2f "
                   "ple_bk=%.2f verify=%.2f lm=%.2f post=%.2f\n",
                   start_pos, accepted, actual_T, tot, ms_dflash, ms_sel, ms_ple, ms_verify, ms_lm, ms_post);
    }

    /* All post-verify commits and rollbacks succeeded -> atomically publish sequence metadata & output! */
    ++mtp_verify_steps_;
    mtp_total_accepted_ += accepted;
    if (mtp_verbose_) {
      log_spec_verify("DFlash2", start_pos, actual_k, -1, 1.0f, greedy, verify_toks, target_toks, local_acc_tokens, accepted);
    }
    seq.seq_len = start_pos + static_cast<int32_t>(accepted);
    seq.token_history.insert(seq.token_history.end(), verify_toks, verify_toks + accepted);
    for (uint32_t j = 0; j < accepted; ++j) {
      out_accepted_tokens[j] = local_acc_tokens[j];
    }
    *out_accepted_count = accepted;
    mutated = false;
    return LOOM_OK;
  });
}

}  // namespace loom
