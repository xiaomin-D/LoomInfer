#include "models/qwen4_moe/qwen4_internal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/tuning_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace loom {

namespace {

inline size_t align_up_256(size_t v) { return static_cast<size_t>(execution::align_up(v, 256ULL)); }

}  // namespace

LoomStatus Qwen4FlashModel::init_mtp_drafter() {
  mtp_.enabled = false;
  const auto tc = runtime::current_tuning_config();
  if (!tc.qwen4_mtp) {
    std::fprintf(stderr, "[Loom][Qwen4][MTP] Disabled via configuration (LOOM_QWEN4_MTP=0 / qwen4.mtp=false)\n");
    return LOOM_OK;
  }
  if (tc.qwen4_mtp_verbose) {
    mtp_verbose_ = true;
  }
  if (tc.qwen4_mtp_pos_offset.has_value()) {
    mtp_pos_offset_ = *tc.qwen4_mtp_pos_offset;
  }
  if (tc.qwen4_mtp_min_prob.has_value()) {
    mtp_min_cum_prob_ = *tc.qwen4_mtp_min_prob;
  }
  if (cfg_.mtp_num_hidden_layers == 0 || active_num_layers_ < cfg_.num_hidden_layers) {
    return LOOM_OK;
  }
  const bool has_stacked_mtp_experts =
      (loader_.find_tensor("mtp.layers.0.mlp.experts.gate_up_proj") != nullptr &&
       loader_.find_tensor("mtp.layers.0.mlp.experts.down_proj") != nullptr);
  const bool has_per_expert_mtp =
      (loader_.find_tensor("mtp.layers.0.mlp.experts.0.gate_proj.weight") != nullptr &&
       loader_.find_tensor("mtp.layers.0.mlp.experts.0.up_proj.weight") != nullptr &&
       loader_.find_tensor("mtp.layers.0.mlp.experts.0.down_proj.weight") != nullptr);
  if (!loader_.find_tensor("mtp.pre_fc_norm_embedding.weight") ||
      (!has_stacked_mtp_experts && !has_per_expert_mtp)) {
    return LOOM_OK;
  }

  const uint64_t t0 = pal::monotonic_ns();
  const uint64_t vram_before = vram_used_bytes_;
  LoomStatus st = LOOM_OK;
  if ((st = upload_bf16_tensor("mtp.pre_fc_norm_embedding.weight", mtp_.pre_fc_norm_embedding)) != LOOM_OK ||
      (st = upload_bf16_tensor("mtp.pre_fc_norm_hidden.weight", mtp_.pre_fc_norm_hidden)) != LOOM_OK ||
      (st = upload_bf16_tensor("mtp.fc_embedding.weight", mtp_.fc_embedding)) != LOOM_OK ||
      (st = upload_bf16_tensor("mtp.fc_hidden.weight", mtp_.fc_hidden)) != LOOM_OK ||
      (st = upload_hc_weights("mtp.hyper_connection_mixer", /*has_inject=*/false, mtp_.final_hc)) != LOOM_OK) {
    return st;
  }

  const std::string lp = "mtp.layers.0";
  const std::string sa = lp + ".self_attn";
  const std::string mlp = lp + ".mlp";
  mtp_.layer.layer_idx = 0;
  mtp_.layer.is_full_attn = true;
  mtp_.layer.full_idx = 0;

  if ((st = upload_hc_weights(lp + ".attn_hyper_connection", /*has_inject=*/true, mtp_.layer.attn_hc)) != LOOM_OK ||
      (st = upload_hc_weights(lp + ".mlp_hyper_connection", /*has_inject=*/true, mtp_.layer.mlp_hc)) != LOOM_OK ||
      (st = upload_dense_concat({sa + ".q_proj.weight", sa + ".k_proj.weight",
                                 sa + ".v_proj.weight", sa + ".indexer.index_qk_proj.weight"},
                                dense_proj_quant_, mtp_.layer.qkv_idx_proj)) != LOOM_OK ||
      (st = upload_dense_mat(sa + ".o_proj.weight", dense_proj_quant_, mtp_.layer.o_proj)) != LOOM_OK ||
      (st = upload_bf16_tensor(sa + ".q_norm.weight", mtp_.layer.q_norm)) != LOOM_OK ||
      (st = upload_bf16_tensor(sa + ".k_norm.weight", mtp_.layer.k_norm)) != LOOM_OK ||
      (st = upload_bf16_tensor(sa + ".indexer.q_layernorm.weight", mtp_.layer.indexer_q_norm)) != LOOM_OK ||
      (st = upload_bf16_tensor(sa + ".indexer.k_layernorm.weight", mtp_.layer.indexer_k_norm)) != LOOM_OK ||
      (st = upload_bf16_tensor(mlp + ".gate.weight", mtp_.layer.router_w)) != LOOM_OK ||
      (st = upload_dense_concat({mlp + ".shared_expert.gate_proj.weight",
                                 mlp + ".shared_expert.up_proj.weight",
                                 mlp + ".shared_expert_gate.weight"},
                                dense_proj_quant_, mtp_.layer.shared_gu_s)) != LOOM_OK ||
      (st = upload_dense_mat(mlp + ".shared_expert.down_proj.weight", dense_proj_quant_, mtp_.layer.shared_down)) != LOOM_OK) {
    return st;
  }

  const bool linear_nvfp4 = (loom_device_nvfp4_scales_are_linear() != 0);
  const bool force_bf16_mtp = tc.qwen4_mtp_bf16;
  const int nthreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  /* When backend supports linear-scale NVFP4 (e.g. Metal 4), quantize MTP routed experts (1.50 -> 0.42 GiB)
   * AND a draft-only NVFP4 copy of lm_head (1.02 -> 0.27 GiB) in parallel at load!
   * Target verify ALWAYS uses the 100% unmodified BF16 lm_head_ -> 100% 0-ULP SPEC-EXACT! */
  const auto* gu_meta = loader_.find_tensor(mlp + ".experts.gate_up_proj");
  const auto* dn_meta = loader_.find_tensor(mlp + ".experts.down_proj");
  const auto* gu_ptr = gu_meta ? static_cast<const uint16_t*>(loader_.tensor_mmap_ptr(mlp + ".experts.gate_up_proj")) : nullptr;
  const auto* dn_ptr = dn_meta ? static_cast<const uint16_t*>(loader_.tensor_mmap_ptr(mlp + ".experts.down_proj")) : nullptr;

  auto copy_sc_f32 = [](float* dst_f, const void* src_p, blocks::SafetensorDType dt, size_t off_elems, size_t n) {
    if (dt == blocks::SafetensorDType::kF32) {
      std::memcpy(dst_f, static_cast<const float*>(src_p) + off_elems, n * sizeof(float));
    } else if (dt == blocks::SafetensorDType::kBF16) {
      const auto* s16 = static_cast<const uint16_t*>(src_p) + off_elems;
      for (size_t i = 0; i < n; ++i) dst_f[i] = runtime::bf16_to_f32_host(s16[i]);
    } else if (dt == blocks::SafetensorDType::kF16) {
      const auto* s16 = static_cast<const uint16_t*>(src_p) + off_elems;
      for (size_t i = 0; i < n; ++i) dst_f[i] = qwen4_f16_to_f32(s16[i]);
    }
  };

  auto finalize_fp8_mtp_slab = [&](int64_t E, size_t per_exp, size_t gu_w_sz, size_t gu_s_sz,
                                   size_t dn_w_sz, const std::vector<uint8_t>& h_slab) -> LoomStatus {
    if (!mtp_.fp8_expert_slab.upload(h_slab.data(), h_slab.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    const auto* d_base = static_cast<const uint8_t*>(mtp_.fp8_expert_slab.ptr);
    mtp_.fp8_experts.resize(static_cast<size_t>(E));
    for (int64_t e = 0; e < E; ++e) {
      const uint8_t* b = d_base + static_cast<size_t>(e) * per_exp;
      mtp_.fp8_experts[static_cast<size_t>(e)] = {
          b, b + gu_w_sz, b + gu_w_sz + gu_s_sz, b + 2u * gu_w_sz + gu_s_sz,
          b + 2u * (gu_w_sz + gu_s_sz), b + 2u * (gu_w_sz + gu_s_sz) + dn_w_sz};
    }
    mtp_.use_fp8_experts = true;
    mtp_.use_nvfp4_experts = false;
    return LOOM_OK;
  };

  if (gu_meta && dn_meta && gu_ptr && dn_ptr &&
      gu_meta->dtype == blocks::SafetensorDType::kF8_E4M3 && dn_meta->dtype == blocks::SafetensorDType::kF8_E4M3) {
    /* Native FP8 stacked 3D MTP experts. */
    const auto* gus_meta = loader_.find_tensor(mlp + ".experts.gate_up_proj_scale_inv");
    if (!gus_meta) gus_meta = loader_.find_tensor(mlp + ".experts.gate_up_proj.weight_scale_inv");
    const auto* dns_meta = loader_.find_tensor(mlp + ".experts.down_proj_scale_inv");
    if (!dns_meta) dns_meta = loader_.find_tensor(mlp + ".experts.down_proj.weight_scale_inv");
    const void* gus_ptr = gus_meta ? loader_.tensor_mmap_ptr(gus_meta->name) : nullptr;
    const void* dns_ptr = dns_meta ? loader_.tensor_mmap_ptr(dns_meta->name) : nullptr;
    if (!gus_meta || !dns_meta || !gus_ptr || !dns_ptr || gus_meta->shape.size() != 3 || dns_meta->shape.size() != 3) {
      return LOOM_ERR_IO;
    }
    const int64_t E = cfg_.num_experts, I = cfg_.moe_intermediate_size, D = cfg_.hidden_size;
    const int64_t sI = gus_meta->shape[1] / 2, sD_gu = gus_meta->shape[2];
    const int64_t sD_dn = dns_meta->shape[1], sI_dn = dns_meta->shape[2];
    mtp_.fp8_block_m = static_cast<int32_t>((I + sI - 1) / sI);
    mtp_.fp8_block_k = static_cast<int32_t>((D + sD_gu - 1) / sD_gu);
    const size_t gu_w_sz = align_up_256(static_cast<size_t>(I * D));
    const size_t gu_s_sz = align_up_256(static_cast<size_t>(sI * sD_gu) * sizeof(float));
    const size_t dn_w_sz = align_up_256(static_cast<size_t>(D * I));
    const size_t dn_s_sz = align_up_256(static_cast<size_t>(sD_dn * sI_dn) * sizeof(float));
    const size_t per_exp = 2u * (gu_w_sz + gu_s_sz) + (dn_w_sz + dn_s_sz);
    std::vector<uint8_t> h_slab(static_cast<size_t>(E) * per_exp, 0);
    const auto* gu8 = reinterpret_cast<const uint8_t*>(gu_ptr);
    const auto* dn8 = reinterpret_cast<const uint8_t*>(dn_ptr);
    for (int64_t e = 0; e < E; ++e) {
      uint8_t* base = h_slab.data() + static_cast<size_t>(e) * per_exp;
      const size_t gu_off = static_cast<size_t>(e) * static_cast<size_t>(2 * I * D);
      const size_t gus_off = static_cast<size_t>(e) * static_cast<size_t>(2 * sI * sD_gu);
      std::memcpy(base, gu8 + gu_off, static_cast<size_t>(I * D));
      copy_sc_f32(reinterpret_cast<float*>(base + gu_w_sz), gus_ptr, gus_meta->dtype, gus_off, static_cast<size_t>(sI * sD_gu));
      std::memcpy(base + gu_w_sz + gu_s_sz, gu8 + gu_off + static_cast<size_t>(I * D), static_cast<size_t>(I * D));
      copy_sc_f32(reinterpret_cast<float*>(base + 2u * gu_w_sz + gu_s_sz), gus_ptr, gus_meta->dtype,
                  gus_off + static_cast<size_t>(sI * sD_gu), static_cast<size_t>(sI * sD_gu));
      std::memcpy(base + 2u * (gu_w_sz + gu_s_sz), dn8 + static_cast<size_t>(e) * static_cast<size_t>(D * I),
                  static_cast<size_t>(D * I));
      copy_sc_f32(reinterpret_cast<float*>(base + 2u * (gu_w_sz + gu_s_sz) + dn_w_sz), dns_ptr, dns_meta->dtype,
                  static_cast<size_t>(e) * static_cast<size_t>(sD_dn * sI_dn), static_cast<size_t>(sD_dn * sI_dn));
    }
    if ((st = finalize_fp8_mtp_slab(E, per_exp, gu_w_sz, gu_s_sz, dn_w_sz, h_slab)) != LOOM_OK) return st;
  } else if (has_per_expert_mtp) {
    /* Native per-expert 2D FP8 MTP experts (official Qwen4-35B-A3B-FP8 checkpoint layout). */
    const auto* g0_meta = loader_.find_tensor(mlp + ".experts.0.gate_proj.weight");
    const auto* gs0_meta = loader_.find_tensor(mlp + ".experts.0.gate_proj.weight_scale_inv");
    if (!gs0_meta) gs0_meta = loader_.find_tensor(mlp + ".experts.0.gate_proj.weight_scale");
    const auto* ds0_meta = loader_.find_tensor(mlp + ".experts.0.down_proj.weight_scale_inv");
    if (!ds0_meta) ds0_meta = loader_.find_tensor(mlp + ".experts.0.down_proj.weight_scale");
    if (!g0_meta || g0_meta->dtype != blocks::SafetensorDType::kF8_E4M3 ||
        !gs0_meta || !ds0_meta || gs0_meta->shape.size() != 2 || ds0_meta->shape.size() != 2) {
      std::fprintf(stderr, "[Loom][Qwen4][MTP] Unsupported per-expert MTP format (expected F8_E4M3 + 2D scale_inv)\n");
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    const int64_t E = cfg_.num_experts, I = cfg_.moe_intermediate_size, D = cfg_.hidden_size;
    const int64_t sI = gs0_meta->shape[0], sD_gu = gs0_meta->shape[1];
    const int64_t sD_dn = ds0_meta->shape[0], sI_dn = ds0_meta->shape[1];
    mtp_.fp8_block_m = static_cast<int32_t>((I + sI - 1) / sI);
    mtp_.fp8_block_k = static_cast<int32_t>((D + sD_gu - 1) / sD_gu);
    const size_t gu_w_sz = align_up_256(static_cast<size_t>(I * D));
    const size_t gu_s_sz = align_up_256(static_cast<size_t>(sI * sD_gu) * sizeof(float));
    const size_t dn_w_sz = align_up_256(static_cast<size_t>(D * I));
    const size_t dn_s_sz = align_up_256(static_cast<size_t>(sD_dn * sI_dn) * sizeof(float));
    const size_t per_exp = 2u * (gu_w_sz + gu_s_sz) + (dn_w_sz + dn_s_sz);
    std::vector<uint8_t> h_slab(static_cast<size_t>(E) * per_exp, 0);
    for (int64_t e = 0; e < E; ++e) {
      const std::string epref = mlp + ".experts." + std::to_string(e) + ".";
      auto find_scale = [&](const std::string& p) -> const blocks::TensorMeta* {
        const auto* m = loader_.find_tensor(epref + p + ".weight_scale_inv");
        return m ? m : loader_.find_tensor(epref + p + ".weight_scale");
      };
      const void* gw_p = loader_.tensor_mmap_ptr(epref + "gate_proj.weight");
      const void* uw_p = loader_.tensor_mmap_ptr(epref + "up_proj.weight");
      const void* dw_p = loader_.tensor_mmap_ptr(epref + "down_proj.weight");
      const auto* gs_m = find_scale("gate_proj"), *us_m = find_scale("up_proj"), *ds_m = find_scale("down_proj");
      const void* gs_p = gs_m ? loader_.tensor_mmap_ptr(gs_m->name) : nullptr;
      const void* us_p = us_m ? loader_.tensor_mmap_ptr(us_m->name) : nullptr;
      const void* ds_p = ds_m ? loader_.tensor_mmap_ptr(ds_m->name) : nullptr;
      if (!gw_p || !uw_p || !dw_p || !gs_p || !us_p || !ds_p) {
        std::fprintf(stderr, "[Loom][Qwen4][MTP] Missing per-expert FP8 tensor for MTP expert %lld\n", static_cast<long long>(e));
        return LOOM_ERR_IO;
      }
      uint8_t* base = h_slab.data() + static_cast<size_t>(e) * per_exp;
      std::memcpy(base, gw_p, static_cast<size_t>(I * D));
      copy_sc_f32(reinterpret_cast<float*>(base + gu_w_sz), gs_p, gs_m->dtype, 0, static_cast<size_t>(sI * sD_gu));
      std::memcpy(base + gu_w_sz + gu_s_sz, uw_p, static_cast<size_t>(I * D));
      copy_sc_f32(reinterpret_cast<float*>(base + 2u * gu_w_sz + gu_s_sz), us_p, us_m->dtype, 0, static_cast<size_t>(sI * sD_gu));
      std::memcpy(base + 2u * (gu_w_sz + gu_s_sz), dw_p, static_cast<size_t>(D * I));
      copy_sc_f32(reinterpret_cast<float*>(base + 2u * (gu_w_sz + gu_s_sz) + dn_w_sz), ds_p, ds_m->dtype, 0, static_cast<size_t>(sD_dn * sI_dn));
    }
    if ((st = finalize_fp8_mtp_slab(E, per_exp, gu_w_sz, gu_s_sz, dn_w_sz, h_slab)) != LOOM_OK) return st;
  } else if (linear_nvfp4 && !force_bf16_mtp && gu_meta && dn_meta && gu_ptr && dn_ptr &&
      gu_meta->dtype == blocks::SafetensorDType::kBF16 && dn_meta->dtype == blocks::SafetensorDType::kBF16) {
    const int64_t E = static_cast<int64_t>(cfg_.num_experts);
    const int64_t I = static_cast<int64_t>(cfg_.moe_intermediate_size);
    const int64_t D = static_cast<int64_t>(cfg_.hidden_size);
    const size_t gu_w_sz = align_up_256(static_cast<size_t>(I * (D / 2)));
    const size_t gu_sf_sz = align_up_256(static_cast<size_t>(I * (D / 16)));
    const size_t dn_w_sz = align_up_256(static_cast<size_t>(D * (I / 2)));
    const size_t dn_sf_sz = align_up_256(static_cast<size_t>(D * (I / 16)));
    const size_t per_exp = 2u * (gu_w_sz + gu_sf_sz) + (dn_w_sz + dn_sf_sz);
    const size_t slab_bytes = static_cast<size_t>(E) * per_exp;

    std::vector<uint8_t> h_slab;
    uint8_t* slab_dst = nullptr;
    if (unified_memory_) {
      if (!mtp_.nvfp4_expert_slab.alloc(slab_bytes, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      slab_dst = static_cast<uint8_t*>(mtp_.nvfp4_expert_slab.ptr);
      std::memset(slab_dst, 0, slab_bytes);
    } else {
      h_slab.assign(slab_bytes, 0);
      slab_dst = h_slab.data();
    }
    std::vector<float> s2_gate(static_cast<size_t>(E), 1.0f);
    std::vector<float> s2_up(static_cast<size_t>(E), 1.0f);
    std::vector<float> s2_dn(static_cast<size_t>(E), 1.0f);

    const int nt = std::min<int>(nthreads, static_cast<int>(E));
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(nt));
    for (int tid = 0; tid < nt; ++tid) {
      ths.emplace_back([&, tid]() {
        const int64_t e0 = (E * tid) / nt;
        const int64_t e1 = (E * (tid + 1)) / nt;
        for (int64_t e = e0; e < e1; ++e) {
          uint8_t* base = slab_dst + static_cast<size_t>(e) * per_exp;
          const uint16_t* g_src = gu_ptr + e * (2 * I * D);
          const uint16_t* u_src = g_src + (I * D);
          const uint16_t* d_src = dn_ptr + e * (D * I);
          uint8_t* gw = base;
          uint8_t* gs = gw + gu_w_sz;
          uint8_t* uw = gs + gu_sf_sz;
          uint8_t* us = uw + gu_w_sz;
          uint8_t* dw = us + gu_sf_sz;
          uint8_t* ds = dw + dn_w_sz;
          s2_gate[static_cast<size_t>(e)] = qwen4_quantize_bf16_to_nvfp4(g_src, I, D, gw, gs, 1);
          s2_up[static_cast<size_t>(e)] = qwen4_quantize_bf16_to_nvfp4(u_src, I, D, uw, us, 1);
          s2_dn[static_cast<size_t>(e)] = qwen4_quantize_bf16_to_nvfp4(d_src, D, I, dw, ds, 1);
        }
      });
    }
    for (auto& th : ths) th.join();

    if (!unified_memory_ && !mtp_.nvfp4_expert_slab.upload(h_slab.data(), slab_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    const auto* d_base = static_cast<const uint8_t*>(mtp_.nvfp4_expert_slab.ptr);
    mtp_.nvfp4_experts.resize(static_cast<size_t>(E));
    for (int64_t e = 0; e < E; ++e) {
      const uint8_t* base = d_base + static_cast<size_t>(e) * per_exp;
      LoomNvfp4ExpertPtrs ep{};
      ep.gate_w = base;
      ep.gate_sf = base + gu_w_sz;
      ep.gate_scale2 = s2_gate[static_cast<size_t>(e)];
      ep.up_w = base + gu_w_sz + gu_sf_sz;
      ep.up_sf = base + 2u * gu_w_sz + gu_sf_sz;
      ep.up_scale2 = s2_up[static_cast<size_t>(e)];
      ep.down_w = base + 2u * (gu_w_sz + gu_sf_sz);
      ep.down_sf = base + 2u * (gu_w_sz + gu_sf_sz) + dn_w_sz;
      ep.down_scale2 = s2_dn[static_cast<size_t>(e)];
      mtp_.nvfp4_experts[static_cast<size_t>(e)] = ep;
    }
    mtp_.use_nvfp4_experts = true;
  } else {
    if ((st = upload_bf16_tensor(mlp + ".experts.gate_up_proj", mtp_.experts_gate_up_bf16)) != LOOM_OK ||
        (st = upload_bf16_tensor(mlp + ".experts.down_proj", mtp_.experts_down_bf16)) != LOOM_OK) {
      return st;
    }
    mtp_.use_nvfp4_experts = false;
  }

  /* Draft lm_head selection:
   * - When target lm_head_ is FP8-G32, zero-copy share target lm_head_ directly in BOTH MTP & DFlash2!
   * - When target lm_head_ is BF16, build the optional draft-only NVFP4 copy (verified 0-ULP by BF16 target). */
  if ((st = init_draft_nvfp4_lm_head()) != LOOM_OK) {
    return st;
  }

  mtp_.enabled = true;
  const double mtp_gib = static_cast<double>(vram_used_bytes_ - vram_before) / (1024.0 * 1024.0 * 1024.0);
  const double quant_ms = static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
  const char* lm_tag = mtp_.use_sm120_nvfp4_lm_head
                           ? "SM120-NVFP4-draft"
                           : (mtp_.use_nvfp4_lm_head
                                  ? "NVFP4-draft"
                                  : (lm_head_.quant == Qwen4DenseQuant::kFP8 ? "FP8-shared" : "BF16-shared"));
  std::fprintf(stderr,
               "[Loom][Qwen4][MTP] Loaded native 1-layer drafter (+%.2f GiB in %.0f ms | moe=%s lm_head=%s "
               "max_draft_k=%u pos_off=%d)\n",
               mtp_gib, quant_ms,
               mtp_.use_fp8_experts ? "FP8" : (mtp_.use_nvfp4_experts ? "NVFP4" : "BF16"),
               lm_tag,
               Qwen4SeqState::kMaxDraftK, mtp_pos_offset_);
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::init_draft_nvfp4_lm_head() {
  if (draft_lm_head_inited_) return LOOM_OK;
  draft_lm_head_inited_ = true;
  const auto tc = runtime::current_tuning_config();
  const int nthreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const bool force_bf16_mtp = tc.qwen4_mtp_bf16;
  const bool force_bf16_lm = tc.qwen4_mtp_bf16_lmhead || tc.qwen4_dflash2_bf16_lmhead;
  const bool optin_nvfp4_lm = tc.qwen4_mtp_nvfp4_lmhead || tc.qwen4_dflash2_nvfp4_lmhead;
  const bool linear_nvfp4 = (loom_device_nvfp4_scales_are_linear() != 0);
  const bool has_gpu_bf16_lm =
      (lm_head_.quant == Qwen4DenseQuant::kBF16 && lm_head_.data.ptr != nullptr &&
       lm_head_.rows == static_cast<int32_t>(cfg_.vocab_size) &&
       lm_head_.cols == static_cast<int32_t>(cfg_.hidden_size));
  const bool sm120_draft_nvfp4_lm =
      !unified_memory_ && (has_gpu_bf16_lm || !experts_l1_cached_) && loom_cuda_has_sm120_mxfp8() != 0 &&
      !force_bf16_mtp && !force_bf16_lm && (cfg_.hidden_size & 63u) == 0u &&
      tc.qwen4_sm120_nvfp4_draft_lmhead;
  const bool share_target_fp8_lm = (lm_head_.quant == Qwen4DenseQuant::kFP8 && !optin_nvfp4_lm);
  mtp_.use_nvfp4_lm_head = false;
  mtp_.use_sm120_nvfp4_lm_head = false;
  if (sm120_draft_nvfp4_lm) {
    const std::string lm_name = cfg_.tie_word_embeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight";
    const auto* lm_meta = loader_.find_tensor(lm_name);
    const auto* lm_ptr = static_cast<const uint16_t*>(loader_.tensor_mmap_ptr(lm_name));
    if (lm_meta && lm_ptr && lm_meta->dtype == blocks::SafetensorDType::kBF16) {
      const int64_t V = static_cast<int64_t>(cfg_.vocab_size);
      const int64_t D = static_cast<int64_t>(cfg_.hidden_size);
      const int nt_lm = std::max(1, std::min<int>(nthreads, static_cast<int>(V)));
      std::vector<float> amaxes(static_cast<size_t>(nt_lm), 0.0f);
      std::vector<std::thread> ths;
      ths.reserve(static_cast<size_t>(nt_lm));
      for (int tid = 0; tid < nt_lm; ++tid) {
        ths.emplace_back([&, tid]() {
          const int64_t r0 = (V * tid) / nt_lm;
          const int64_t r1 = (V * (tid + 1)) / nt_lm;
          float mx = 0.0f;
          for (int64_t r = r0; r < r1; ++r) {
            const uint16_t* row = lm_ptr + r * D;
            for (int64_t c = 0; c < D; ++c) {
              const float av = std::fabs(runtime::bf16_to_f32_host(row[c]));
              if (av > mx) mx = av;
            }
          }
          amaxes[static_cast<size_t>(tid)] = mx;
        });
      }
      for (auto& th : ths) th.join();
      float g_amax = 0.0f;
      for (float a : amaxes) g_amax = std::max(g_amax, a);
      const float scale2 = std::max(g_amax / (6.0f * 448.0f), 1e-12f);

      DevBuf tmp_bf16;
      const void* src_bf16_gpu = has_gpu_bf16_lm ? lm_head_.data.ptr : nullptr;
      const size_t w_bytes = static_cast<size_t>(V * (D / 2));
      const size_t sf_bytes = loom_cuda_nvfp4_sf_bytes(static_cast<int32_t>(V), static_cast<int32_t>(D));
      if ((src_bf16_gpu != nullptr ||
           (tmp_bf16.upload(lm_ptr, static_cast<size_t>(V * D) * sizeof(uint16_t), nullptr) &&
            (src_bf16_gpu = tmp_bf16.ptr) != nullptr)) &&
          mtp_.lm_head_nvfp4_w.alloc(w_bytes, &vram_used_bytes_) &&
          mtp_.lm_head_nvfp4_sf.alloc(sf_bytes, &vram_used_bytes_) &&
          (qwen4_ops_->quantize_bf16_to_nvfp4_weights_swizzled ? qwen4_ops_->quantize_bf16_to_nvfp4_weights_swizzled(stream_, src_bf16_gpu, static_cast<int32_t>(V), static_cast<int32_t>(D), scale2, mtp_.lm_head_nvfp4_w.ptr, mtp_.lm_head_nvfp4_sf.ptr) : -1) == 0 &&
          loom_cuda_stream_sync(stream_) == 0) {
        mtp_.lm_head_nvfp4_scale2 = scale2;
        mtp_.use_nvfp4_lm_head = true;
        mtp_.use_sm120_nvfp4_lm_head = true;
      } else {
        mtp_.lm_head_nvfp4_w.reset();
        mtp_.lm_head_nvfp4_sf.reset();
      }
    }
  } else if (linear_nvfp4 && !force_bf16_mtp && !force_bf16_lm && !share_target_fp8_lm) {
    const std::string lm_name = cfg_.tie_word_embeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight";
    const auto* lm_meta = loader_.find_tensor(lm_name);
    const auto* lm_ptr = static_cast<const uint16_t*>(loader_.tensor_mmap_ptr(lm_name));
    if (lm_meta && lm_ptr && lm_meta->dtype == blocks::SafetensorDType::kBF16 && (cfg_.hidden_size & 15u) == 0u) {
      const int64_t V = static_cast<int64_t>(cfg_.vocab_size);
      const int64_t D = static_cast<int64_t>(cfg_.hidden_size);
      const size_t w_bytes = static_cast<size_t>(V * (D / 2));
      const size_t sf_bytes = static_cast<size_t>(V * (D / 16));
      if (unified_memory_) {
        if (!mtp_.lm_head_nvfp4_w.alloc(w_bytes, &vram_used_bytes_) ||
            !mtp_.lm_head_nvfp4_sf.alloc(sf_bytes, &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
        mtp_.lm_head_nvfp4_scale2 = qwen4_quantize_bf16_to_nvfp4(
            lm_ptr, V, D, static_cast<uint8_t*>(mtp_.lm_head_nvfp4_w.ptr),
            static_cast<uint8_t*>(mtp_.lm_head_nvfp4_sf.ptr), nthreads);
      } else {
        std::vector<uint8_t> h_w(w_bytes);
        std::vector<uint8_t> h_sf(sf_bytes);
        mtp_.lm_head_nvfp4_scale2 = qwen4_quantize_bf16_to_nvfp4(lm_ptr, V, D, h_w.data(), h_sf.data(), nthreads);
        if (!mtp_.lm_head_nvfp4_w.upload(h_w.data(), h_w.size(), &vram_used_bytes_) ||
            !mtp_.lm_head_nvfp4_sf.upload(h_sf.data(), h_sf.size(), &vram_used_bytes_)) {
          return LOOM_ERR_OOM_VRAM;
        }
      }
      mtp_.use_nvfp4_lm_head = true;
    }
  }
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::ensure_rollback_scratch() {
  if (rollback_.ready) return LOOM_OK;
  const size_t max_t = static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u);
  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
  const size_t qkv_save_bytes = max_t * static_cast<size_t>(cfg_.linear_conv_dim()) * sizeof(uint16_t);
  const size_t ab_save_bytes = max_t * static_cast<size_t>(cfg_.linear_num_value_heads) * sizeof(uint16_t);

  rollback_.delta_backup.resize(num_linear_layers_);
  rollback_.delta_conv_backup.resize(num_linear_layers_);
  rollback_.verify_qkv_save.resize(num_linear_layers_);
  rollback_.verify_a_save.resize(num_linear_layers_);
  rollback_.verify_b_save.resize(num_linear_layers_);
  for (uint32_t i = 0; i < num_linear_layers_; ++i) {
    if (!rollback_.delta_backup[i].alloc(delta_bytes, &vram_used_bytes_) ||
        !rollback_.delta_conv_backup[i].alloc(conv_bytes, &vram_used_bytes_) ||
        !rollback_.verify_qkv_save[i].alloc(qkv_save_bytes, &vram_used_bytes_) ||
        !rollback_.verify_a_save[i].alloc(ab_save_bytes, &vram_used_bytes_) ||
        !rollback_.verify_b_save[i].alloc(ab_save_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (!cfg_.ple_layer_ids.empty()) {
    const size_t ple_conv_bytes = static_cast<size_t>(cfg_.hc_hidden_size()) *
                                  cfg_.ple_conv_state_len() * sizeof(uint16_t);
    const size_t ple_gv_bytes = max_t * static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(uint16_t);
    if (!rollback_.ple_conv_backup.alloc(ple_conv_bytes, &vram_used_bytes_) ||
        !rollback_.ple_gv_norm_save.alloc(ple_gv_bytes, &vram_used_bytes_) ||
        !rollback_.ple_conv_out_tmp.alloc(ple_gv_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
  }
  if (!rollback_.qkv_conv_tmp.alloc(qkv_save_bytes, &vram_used_bytes_) ||
      !rollback_.d_rb_meta.alloc(3u * sizeof(int32_t), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  if (num_linear_layers_ > 0 && v2_pools_active_) {
    const size_t multi_bytes = static_cast<size_t>(num_linear_layers_) * qkv_save_bytes;
    if (rollback_.qkv_conv_tmp_multi.alloc(multi_bytes, &vram_used_bytes_) && !unified_memory_) {
      const size_t desc_bytes = static_cast<size_t>(num_linear_layers_) * sizeof(LoomQwen4GdnRollbackLayerDesc);
      if (rollback_.d_rb_layer_descs.alloc(desc_bytes, &vram_used_bytes_)) {
        rollback_.rb_multi_ready = false; /* populated lazily once rpool_ pointers are live */
      }
    }
  }
  rollback_.ready = true;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::run_v2_multilayer_rollback_body(int32_t state_slot,
                                                            int32_t accepted_input_tokens,
                                                            void* rb_stream) {
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t CD = static_cast<int32_t>(cfg_.linear_conv_dim());
  const int32_t Hk = static_cast<int32_t>(cfg_.linear_num_key_heads);
  const int32_t Hv = static_cast<int32_t>(cfg_.linear_num_value_heads);
  const int32_t Dk = static_cast<int32_t>(cfg_.linear_key_head_dim);
  const int32_t Dv = static_cast<int32_t>(cfg_.linear_value_head_dim);
  const int32_t K = static_cast<int32_t>(cfg_.linear_conv_kernel_dim);
  const bool use_async = (rb_stream == rollback_stream_ && rollback_stream_ != nullptr);
  void* ple_conv_out = (use_async && rollback_.ple_conv_out_tmp.ptr) ? rollback_.ple_conv_out_tmp.ptr : scratch_.ple_conv_out.ptr;
  void* qkv_conv_out = use_async ? rollback_.qkv_conv_tmp.ptr : scratch_.qkv_conv.ptr;
  /* Rollback only needs the updated recurrent delta state (out_bf16=nullptr skips Q*S output compute & writes!). */
  void* gdn_out_opt = nullptr;
  const size_t ple_conv_bytes = !cfg_.ple_layer_ids.empty()
                                    ? static_cast<size_t>(HCD) * cfg_.ple_conv_state_len() * sizeof(uint16_t)
                                    : 0u;

  int32_t* rb_meta = h_rb_meta_pin_.as<int32_t>() + static_cast<size_t>(rb_meta_ring_) * 4u;
  rb_meta_ring_ = (rb_meta_ring_ + 1u) & 7u;
  rb_meta[0] = state_slot;
  rb_meta[1] = 0;
  rb_meta[2] = accepted_input_tokens;
  if (loom_cuda_memcpy_h2d(rb_stream, rollback_.d_rb_meta.ptr, rb_meta, 3u * sizeof(int32_t)) != 0) {
    return LOOM_ERR_CUDA;
  }
  const int32_t* d_slot = static_cast<const int32_t*>(rollback_.d_rb_meta.ptr);
  const int32_t* d_cu = d_slot + 1;
  auto run_v2_rb = [&]() -> LoomStatus {
    if (ple_conv_bytes > 0) {
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        if (layers_[l].ple) {
          if (qwen4_ops_->causal_conv1d_batched_bf16(rb_stream, rollback_.ple_gv_norm_save.ptr, layers_[l].ple->conv1d_w.ptr, rpool_.ple_conv_pool_ptr(), d_slot, d_slot, d_cu, /*num_seqs=*/1, HCD, static_cast<int32_t>(cfg_.ple_conv_kernel_size), static_cast<int32_t>(cfg_.ple_conv_dilation()), /*apply_silu=*/1, ple_conv_out) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      }
    }
    if (rollback_.rb_multi_ready &&
        (qwen4_ops_->multilayer_gdn_rollback_bf16 ? qwen4_ops_->multilayer_gdn_rollback_bf16(rb_stream, static_cast<const LoomQwen4GdnRollbackLayerDesc*>(rollback_.d_rb_layer_descs.ptr), static_cast<int32_t>(num_linear_layers_), d_slot, d_cu, CD, Hk, Hv, Dk, Dv, cfg_.rms_norm_eps) : -1) == 0) {
      return LOOM_OK;
    }
    if (rollback_.qkv_conv_tmp_multi.ptr != nullptr) {
      /* 2-Wave Concurrent Multi-Layer Rollback (Metal 4 MTLDispatchTypeConcurrent):
       * Wave 1: all 30 GDN conv1d into private qkv_conv_tmp_multi[lin] -> 1 barrier -> Wave 2: all 30 GDN state updates! */
      const size_t layer_qkv_stride =
          static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u) * static_cast<size_t>(CD) * sizeof(uint16_t);
      if (loom_dev_concurrent_begin(rb_stream) != 0) return LOOM_ERR_CUDA;
      auto rb_conc_fail = [&]() -> LoomStatus {
        (void)loom_dev_concurrent_end(rb_stream);
        return LOOM_ERR_CUDA;
      };
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        const auto& lg = layers_[l];
        if (lg.is_full_attn) continue;
        const uint32_t lin = static_cast<uint32_t>(lg.linear_idx);
        void* layer_qkv_out =
            static_cast<uint8_t*>(rollback_.qkv_conv_tmp_multi.ptr) + static_cast<size_t>(lin) * layer_qkv_stride;
        if (qwen4_ops_->causal_conv1d_batched_bf16(rb_stream, rollback_.verify_qkv_save[lin].ptr, lg.conv1d_w.ptr, rpool_.conv_pool_ptr(lin), d_slot, d_slot, d_cu, /*num_seqs=*/1, CD, K, /*dilation=*/1, /*apply_silu=*/1, layer_qkv_out) != 0) {
          return rb_conc_fail();
        }
      }
      if (loom_dev_concurrent_barrier(rb_stream) != 0) return rb_conc_fail();
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        const auto& lg = layers_[l];
        if (lg.is_full_attn) continue;
        const uint32_t lin = static_cast<uint32_t>(lg.linear_idx);
        const void* layer_qkv_out =
            static_cast<const uint8_t*>(rollback_.qkv_conv_tmp_multi.ptr) + static_cast<size_t>(lin) * layer_qkv_stride;
        if (loom::runtime::call_desc(qwen4_ops_->gated_delta_rule_batched_bf16, rb_stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = layer_qkv_out, .a_bf16 = rollback_.verify_a_save[lin].ptr, .b_bf16 = rollback_.verify_b_save[lin].ptr, .a_log_bf16 = lg.a_log.ptr, .dt_bias_bf16 = lg.dt_bias.ptr, .state_f32 = static_cast<float*>(rpool_.delta_pool_ptr(lin)), .state_in_slots = d_slot, .state_out_slots = d_slot, .cu_tokens = d_cu, .num_tokens_or_seqs = /*num_seqs=*/1, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = cfg_.rms_norm_eps, .out_bf16 = gdn_out_opt}) != 0) {
          return rb_conc_fail();
        }
      }
      return (loom_dev_concurrent_end(rb_stream) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
    }
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      const auto& lg = layers_[l];
      if (lg.is_full_attn) continue;
      const uint32_t lin = static_cast<uint32_t>(lg.linear_idx);
      if (qwen4_ops_->causal_conv1d_batched_bf16(rb_stream, rollback_.verify_qkv_save[lin].ptr, lg.conv1d_w.ptr, rpool_.conv_pool_ptr(lin), d_slot, d_slot, d_cu, /*num_seqs=*/1, CD, K, /*dilation=*/1, /*apply_silu=*/1, qkv_conv_out) != 0 ||
          loom::runtime::call_desc(qwen4_ops_->gated_delta_rule_batched_bf16, rb_stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = qkv_conv_out, .a_bf16 = rollback_.verify_a_save[lin].ptr, .b_bf16 = rollback_.verify_b_save[lin].ptr, .a_log_bf16 = lg.a_log.ptr, .dt_bias_bf16 = lg.dt_bias.ptr, .state_f32 = static_cast<float*>(rpool_.delta_pool_ptr(lin)), .state_in_slots = d_slot, .state_out_slots = d_slot, .cu_tokens = d_cu, .num_tokens_or_seqs = /*num_seqs=*/1, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = cfg_.rms_norm_eps, .out_bf16 = gdn_out_opt}) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };
  const bool use_rb_graph =
      (cuda_graph_enabled_ && !unified_memory_ && accepted_input_tokens >= 1 && accepted_input_tokens <= 8);
  const uint64_t rb_key = use_async ? 1ULL : 0ULL;
  return rb_graph_runner_.run_or_capture(rb_key, rb_stream, use_rb_graph, run_v2_rb,
                                         nullptr, /*skip_warmup=*/true);
}

LoomStatus Qwen4FlashModel::wait_rollback_on_main_stream() {
  if (!rollback_inflight_ || !rollback_done_ev_) return LOOM_OK;
  if (loom_cuda_stream_wait_event(stream_, rollback_done_ev_) != 0) {
    return LOOM_ERR_CUDA;
  }
  rollback_inflight_ = false;
  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::backup_conv_states(Qwen4SeqState& seq, bool will_pingpong) {
  LoomStatus wst = wait_rollback_on_main_stream();
  if (wst != LOOM_OK) return wst;
  /* V2 Fixed-Address Ping-Pong writes conv & DeltaNet out-of-place to verify_scratch_slot_ -> 0-byte backup!
   * Must ONLY skip backup when run_backbone_tokens() will actually run the V2 ping-pong path! */
  if (will_pingpong) {
    return LOOM_OK;
  }
  const size_t conv_bytes = static_cast<size_t>(cfg_.linear_conv_dim()) *
                            (cfg_.linear_conv_kernel_dim - 1u) * sizeof(uint16_t);
  const size_t ple_conv_bytes = !cfg_.ple_layer_ids.empty()
                                    ? static_cast<size_t>(cfg_.hc_hidden_size()) *
                                          cfg_.ple_conv_state_len() * sizeof(uint16_t)
                                    : 0u;
  auto run_copies = [&]() -> LoomStatus {
    for (uint32_t i = 0; i < num_linear_layers_; ++i) {
      if (loom_cuda_memcpy_d2d(stream_, rollback_.delta_conv_backup[i].ptr,
                               seq.delta_conv_states[i].ptr, conv_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (ple_conv_bytes > 0) {
      if (loom_cuda_memcpy_d2d(stream_, rollback_.ple_conv_backup.ptr,
                               seq.ple_conv_state.ptr, ple_conv_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };

  if (cuda_graph_enabled_ && !unified_memory_) {
    const void* dc0 = seq.delta_conv_states.empty() ? nullptr : seq.delta_conv_states[0].ptr;
    const void* pc = seq.ple_conv_state.ptr;
    if (seq.conv_backup_graph && seq.conv_backup_dc0_ptr == dc0 && seq.conv_backup_ple_ptr == pc) {
      return (loom_cuda_graph_launch(seq.conv_backup_graph, stream_) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
    }
    void* exec = nullptr;
    if (capture_and_launch_graph(stream_, "conv_backup", run_copies, exec)) {
      if (seq.conv_backup_graph) loom_cuda_graph_destroy(seq.conv_backup_graph);
      seq.conv_backup_graph = exec;
      seq.conv_backup_dc0_ptr = dc0;
      seq.conv_backup_ple_ptr = pc;
      return (loom_cuda_graph_launch(exec, stream_) == 0) ? LOOM_OK : LOOM_ERR_CUDA;
    }
  }
  return run_copies();
}

LoomStatus Qwen4FlashModel::commit_delta_states(Qwen4SeqState& seq, bool async_rollback_stream) {
  /* V2 Fixed-Address Ping-Pong O(1) Commit: swap slot IDs ONLY when verify actually ran V2 ping-pong! */
  if (last_step_used_v2_pingpong_ && v2_pools_active_ && seq.uses_v2_kv &&
      seq.state_slot > 0 && verify_scratch_slot_ > 0) {
    std::swap(seq.state_slot, verify_scratch_slot_);
    sync_seq_state_views(seq);
    return LOOM_OK;
  }
  /* Never std::swap borrowed rpool_ views (seq.state_slot > 0) with owned rollback_.delta_backup buffers! */
  if ((!cuda_graph_enabled_ || unified_memory_) && seq.state_slot <= 0) {
    for (uint32_t i = 0; i < num_linear_layers_; ++i) {
      std::swap(seq.delta_states[i], rollback_.delta_backup[i]);
    }
    return LOOM_OK;
  }
  /* On discrete CUDA with CUDA Graphs, copy rollback_.delta_backup -> seq.delta_states via a 1-launch
   * D2D graph on rollback_stream_ (overlaps behind dflash2_commit + next dflash2 = 0 ms stall!). */
  const bool use_async = (!unified_memory_ && async_rollback_stream && rollback_stream_ != nullptr && rollback_done_ev_ != nullptr);
  void* dst_stream = use_async ? rollback_stream_ : stream_;
  const size_t delta_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_key_head_dim * cfg_.linear_value_head_dim * sizeof(float);
  auto run_copies = [&]() -> LoomStatus {
    for (uint32_t i = 0; i < num_linear_layers_; ++i) {
      if (loom_cuda_memcpy_d2d(dst_stream, seq.delta_states[i].ptr,
                               rollback_.delta_backup[i].ptr, delta_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };
  auto finish = [&]() -> LoomStatus {
    if (use_async) {
      if (loom_cuda_event_record(rollback_done_ev_, rollback_stream_) != 0) return LOOM_ERR_CUDA;
      rollback_inflight_ = true;
    }
    return LOOM_OK;
  };
  if (cuda_graph_enabled_ && !unified_memory_) {
    const void* d0 = seq.delta_states.empty() ? nullptr : seq.delta_states[0].ptr;
    if (seq.delta_commit_graph && seq.delta_commit_d0_ptr == d0) {
      if (loom_cuda_graph_launch(seq.delta_commit_graph, dst_stream) != 0) return LOOM_ERR_CUDA;
      return finish();
    }
    void* exec = nullptr;
    if (capture_and_launch_graph(dst_stream, nullptr, run_copies, exec)) {
      if (seq.delta_commit_graph) loom_cuda_graph_destroy(seq.delta_commit_graph);
      seq.delta_commit_graph = exec;
      seq.delta_commit_d0_ptr = d0;
      if (loom_cuda_graph_launch(exec, dst_stream) != 0) return LOOM_ERR_CUDA;
      return finish();
    }
  }
  LoomStatus st = run_copies();
  return (st == LOOM_OK) ? finish() : st;
}

LoomStatus Qwen4FlashModel::run_mtp_step(Qwen4SeqState& seq,
                                         const void* d_prev_h_4stream,
                                         const int32_t* host_tokens,
                                         int32_t start_pos,
                                         int32_t T,
                                         bool emit_last_draft,
                                         void* d_out_h_last,
                                         int32_t* out_draft_token,
                                         float* out_draft_prob,
                                         void* d_out_final_h_last,
                                         bool async_no_sync) {
  if (!mtp_.enabled || seq.mtp_disabled_for_long_ctx || T <= 0) return LOOM_OK;

  LoomStatus st = ensure_scratch(T);
  if (st != LOOM_OK) return st;
  const uint64_t old_mtp_sig = seq.mtp_qsa_sig();
  const bool mtp_host_kv = (!seq.qsa_caches.empty() && seq.qsa_caches[0].kv_host_mapped);
  st = ensure_qsa_cache_capacity(seq.mtp_qsa_cache, seq.mtp_seq_len, start_pos + T, mtp_host_kv);
  if (st != LOOM_OK) return st;
  if (seq.mtp_qsa_sig() != old_mtp_sig) {
    seq.destroy_mtp_graphs();
  }

  const int32_t D = static_cast<int32_t>(cfg_.hidden_size);
  const int32_t HC = static_cast<int32_t>(cfg_.hc_count);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);
  const int32_t E = static_cast<int32_t>(cfg_.num_experts);
  const int32_t K = static_cast<int32_t>(cfg_.num_experts_per_tok);
  const int32_t I_moe = static_cast<int32_t>(cfg_.moe_intermediate_size);

  const bool do_emit = (emit_last_draft && (out_draft_token != nullptr || async_no_sync));
  const bool want_prob = (do_emit && out_draft_prob != nullptr);
  const bool sparse_mtp_qsa = (start_pos + T > static_cast<int32_t>(cfg_.indexer_budget));
  const bool eligible_mtp_graph =
      cuda_graph_enabled_ && !unified_memory_ && !embed_l3_ondemand_ && !seq.has_vision() && T >= 1 && T <= 8;

  if (T <= 64) {
    int32_t* io_slot = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
    main_io_ring_ = (main_io_ring_ + 1u) & 7u;
    int32_t* h_toks = io_slot;
    int32_t* h_pos = io_slot + 64;
    std::memcpy(h_toks, host_tokens, static_cast<size_t>(T) * sizeof(int32_t));
    for (int32_t i = 0; i < T; ++i) h_pos[i] = start_pos + i;
    if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, h_toks,
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, h_pos,
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (eligible_mtp_graph && mtp_pos_offset_ != 0) {
      int32_t* h_rpos = io_slot + 128;
      for (int32_t i = 0; i < T; ++i) h_rpos[i] = start_pos + i + mtp_pos_offset_;
      if (loom_cuda_memcpy_h2d(stream_, scratch_.mtp_rope_pos.ptr, h_rpos,
                               static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
  } else {
    host_positions_.resize(static_cast<size_t>(T));
    for (int32_t i = 0; i < T; ++i) host_positions_[static_cast<size_t>(i)] = start_pos + i;
    if (loom_cuda_memcpy_h2d(stream_, scratch_.token_ids.ptr, host_tokens,
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0 ||
        loom_cuda_memcpy_h2d(stream_, scratch_.positions.ptr, host_positions_.data(),
                             static_cast<size_t>(T) * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  const int32_t R_idx = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  const int32_t eff_mtp_rope_offset = mtp_pos_offset_ + (seq.has_vision() ? seq.mrope_position_delta : 0);
  const bool mtp_need_mrope = seq.has_vision() && (start_pos < seq.aligned_vision_end(R_idx));
  const int32_t* mtp_d_mrope = nullptr;
  if (mtp_need_mrope) {
    st = ensure_vision_mrope_scratch(T, 1);
    if (st != LOOM_OK) return st;
    host_mrope_positions_.resize(static_cast<size_t>(T) * 3ULL);
    for (int32_t i = 0; i < T; ++i) {
      int32_t p3[3];
      seq.mrope_pos_for(start_pos + i, p3);
      host_mrope_positions_[static_cast<size_t>(i) * 3ULL + 0] = p3[0] + mtp_pos_offset_;
      host_mrope_positions_[static_cast<size_t>(i) * 3ULL + 1] = p3[1] + mtp_pos_offset_;
      host_mrope_positions_[static_cast<size_t>(i) * 3ULL + 2] = p3[2] + mtp_pos_offset_;
    }
    if (loom_cuda_memcpy_h2d(stream_, scratch_.mrope_positions.ptr, host_mrope_positions_.data(),
                             host_mrope_positions_.size() * sizeof(int32_t)) != 0) {
      return LOOM_ERR_CUDA;
    }
    mtp_d_mrope = static_cast<const int32_t*>(scratch_.mrope_positions.ptr);
  }
  if (eligible_mtp_graph && sparse_mtp_qsa && seq.mtp_qsa_cache.num_compressed_groups < start_pos / R_idx) {
    st = compress_pending_qsa_groups(mtp_.layer, seq.mtp_qsa_cache, start_pos, eff_mtp_rope_offset,
                                     seq.has_vision() ? &seq : nullptr);
    if (st != LOOM_OK) return st;
  }

  auto run_mtp_body = [&](bool graph_mode) -> LoomStatus {
    /* 1. Fuse normalized token embedding + normalized 4-stream previous hidden state. */
    if (embed_lookup_tokens(host_tokens, T, /*hc_mult=*/1, scratch_.mtp_emb_tmp.ptr) != LOOM_OK) {
      return LOOM_ERR_CUDA;
    }
    /* When prefill/sync spans visual placeholder tokens (`host_tokens[i]` is prompt position `start_pos + 1 + i`),
     * overlay the exact encoded visual embeddings so MTP QSA state stays aligned with the target backbone. */
    if (seq.has_vision()) {
      const int32_t tok_pos0 = start_pos + 1;
      const int32_t tok_end = tok_pos0 + T;
      for (const auto& sp : seq.vision_spans) {
        if (sp.embeddings_bf16.empty()) continue;
        const int32_t ov_beg = std::max(tok_pos0, sp.token_offset);
        const int32_t ov_end = std::min(tok_end, sp.token_offset + sp.num_tokens);
        if (ov_beg >= ov_end) continue;
        const int32_t ov_n = ov_end - ov_beg;
        const uint16_t* src_ptr =
            sp.embeddings_bf16.data() + static_cast<size_t>(ov_beg - sp.token_offset) * static_cast<size_t>(D);
        uint8_t* dst_ptr = static_cast<uint8_t*>(scratch_.mtp_emb_tmp.ptr) +
                           static_cast<size_t>(ov_beg - tok_pos0) * static_cast<size_t>(D) * sizeof(uint16_t);
        if (loom_cuda_memcpy_h2d(stream_, dst_ptr, src_ptr,
                                 static_cast<size_t>(ov_n) * static_cast<size_t>(D) * sizeof(uint16_t)) != 0) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    if (qwen4_ops_->rmsnorm_plus1_bf16(stream_, scratch_.mtp_emb_tmp.ptr, mtp_.pre_fc_norm_embedding.ptr, T, D, 1, cfg_.rms_norm_eps, scratch_.mtp_emb_tmp.ptr) != 0 ||
        loom_cuda_gemm_bf16(stream_, scratch_.mtp_emb_tmp.ptr, mtp_.fc_embedding.ptr, nullptr,
                            T, D, D, 1.0f, 0.0f, scratch_.mtp_emb_proj.ptr) != 0 ||
        qwen4_ops_->rmsnorm_plus1_bf16(stream_, d_prev_h_4stream, mtp_.pre_fc_norm_hidden.ptr, T * HC, D, HC, cfg_.rms_norm_eps, scratch_.mtp_h_norm.ptr) != 0 ||
        loom_cuda_gemm_bf16(stream_, scratch_.mtp_h_norm.ptr, mtp_.fc_hidden.ptr, nullptr,
                            T * HC, D, D, 1.0f, 0.0f, scratch_.mtp_h_in.ptr) != 0 ||
        qwen4_ops_->hc_inject_bf16(stream_, scratch_.mtp_emb_proj.ptr, scratch_.mtp_zero_inj.ptr, T, HC, D, scratch_.mtp_h_in.ptr) != 0) {
      return LOOM_ERR_CUDA;
    }

    /* 2. MTP Layer 0: QSA Full Attention with Hyper-Connection gated residual. */
    void* inj_ptr = nullptr;
    int32_t inj_stride = HC;
    LoomStatus lst = run_hc_pre(mtp_.layer.attn_hc, scratch_.mtp_h_in.ptr, T,
                                scratch_.sub_in.ptr, scratch_.h_norm.ptr, &inj_ptr, &inj_stride);
    if (lst != LOOM_OK) return lst;
    lst = run_qsa_layer(mtp_.layer, seq.mtp_qsa_cache, start_pos, T, eff_mtp_rope_offset, graph_mode,
                        mtp_d_mrope, seq.has_vision() ? &seq : nullptr);
    if (lst != LOOM_OK) return lst;
    if ((lst = run_hc_inject_only(inj_ptr, inj_stride, T, scratch_.mtp_h_in.ptr)) != LOOM_OK) return lst;

    /* 3. MTP Layer 0: Routed MoE (NVFP4 or BF16) + Shared Expert with Hyper-Connection gated residual. */
    lst = run_hc_pre(mtp_.layer.mlp_hc, scratch_.mtp_h_in.ptr, T,
                     scratch_.sub_in.ptr, scratch_.h_norm.ptr, &inj_ptr, &inj_stride);
    if (lst != LOOM_OK) return lst;
    if (loom_cuda_gemm_bf16_f32out(stream_, scratch_.sub_in.ptr, mtp_.layer.router_w.ptr,
                                   T, E, D, 1.0f, 0.0f,
                                   static_cast<float*>(scratch_.router_logits.ptr)) != 0 ||
        qwen4_ops_->moe_router_softmax_topk(stream_, static_cast<const float*>(scratch_.router_logits.ptr), T, E, K, cfg_.norm_topk_prob, static_cast<int32_t*>(scratch_.topk_ids.ptr), static_cast<float*>(scratch_.topk_weights.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    const int32_t moe_rc =
        mtp_.use_fp8_experts
            ? qwen4_ops_->fp8_moe_topk_bf16(stream_, scratch_.sub_in.ptr, mtp_.fp8_experts.data(), E, static_cast<const int32_t*>(scratch_.topk_ids.ptr), static_cast<const float*>(scratch_.topk_weights.ptr), T, K, D, I_moe, mtp_.fp8_block_m, mtp_.fp8_block_k, 0, scratch_.sub_out.ptr)
            : (mtp_.use_nvfp4_experts
                   ? qwen4_ops_->nvfp4_moe_topk_bf16(stream_, scratch_.sub_in.ptr, mtp_.nvfp4_experts.data(), E, static_cast<const int32_t*>(scratch_.topk_ids.ptr), static_cast<const float*>(scratch_.topk_weights.ptr), T, K, D, I_moe, scratch_.sub_out.ptr)
                   : qwen4_ops_->bf16_moe_topk_bf16(stream_, scratch_.sub_in.ptr, mtp_.experts_gate_up_bf16.ptr, mtp_.experts_down_bf16.ptr, static_cast<const int32_t*>(scratch_.topk_ids.ptr), static_cast<const float*>(scratch_.topk_weights.ptr), T, K, D, I_moe, scratch_.sub_out.ptr));
    if (moe_rc != 0) return LOOM_ERR_CUDA;

    lst = run_shared_expert(mtp_.layer, T);
    if (lst != LOOM_OK) return lst;
    if ((lst = run_hc_inject_only(inj_ptr, inj_stride, T, scratch_.mtp_h_in.ptr)) != LOOM_OK) return lst;

    const void* last_h = static_cast<const uint8_t*>(scratch_.mtp_h_in.ptr) +
                         static_cast<size_t>(T - 1) * static_cast<size_t>(HCD) * 2;
    if (d_out_h_last &&
        loom_cuda_copy_strided_bf16(stream_, last_h, HCD, 0, d_out_h_last, HCD, 0, 1, HCD) != 0) {
      return LOOM_ERR_CUDA;
    }

    if (do_emit) {
      void* final_h_dst = d_out_final_h_last ? d_out_final_h_last : scratch_.final_h.ptr;
      lst = run_hc_pre(mtp_.final_hc, last_h, 1, final_h_dst, scratch_.h_norm.ptr, nullptr);
      if (lst != LOOM_OK) return lst;
      lst = run_draft_lm_head_f32out(final_h_dst, 1, /*allow_nvfp4=*/true);
      if (lst != LOOM_OK) return lst;
      const int32_t arg_rc =
          want_prob
              ? loom_cuda_argmax_prob_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                                          1, V, static_cast<int32_t*>(scratch_.argmax_id.ptr),
                                          static_cast<float*>(scratch_.argmax_prob.ptr))
              : loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                                     1, V, static_cast<int32_t*>(scratch_.argmax_id.ptr));
      if (arg_rc != 0) return LOOM_ERR_CUDA;
      if (!unified_memory_) {
        int32_t* hp_id = h_mtp_draft_pin_.as<int32_t>();
        if (loom_cuda_memcpy_d2h(stream_, hp_id, scratch_.argmax_id.ptr, sizeof(int32_t)) != 0 ||
            (want_prob && loom_cuda_memcpy_d2h(stream_, reinterpret_cast<float*>(hp_id + 1),
                                               scratch_.argmax_prob.ptr, sizeof(float)) != 0)) {
          return LOOM_ERR_CUDA;
        }
      }
    }
    return LOOM_OK;
  };

  if (eligible_mtp_graph) {
    const uint64_t qsa_sig = seq.mtp_qsa_sig();
    const void* h_ptr = scratch_.h.ptr;
    const void* h_draft_ptr = h_mtp_draft_pin_.data();
    bool launched = false;
    for (const auto& g : seq.mtp_graphs) {
      if (g.exec && g.T == T && g.emit_last_draft == do_emit && g.want_prob == want_prob &&
          g.sparse_qsa == sparse_mtp_qsa && g.prev_h_ptr == d_prev_h_4stream &&
          g.out_h_ptr == d_out_h_last && g.out_final_h_ptr == d_out_final_h_last &&
          g.qsa_sig == qsa_sig && g.h_ptr == h_ptr && g.h_draft_ptr == h_draft_ptr) {
        if (loom_cuda_graph_launch(g.exec, stream_) != 0) return LOOM_ERR_CUDA;
        launched = true;
        break;
      }
    }
    if (!launched) {
      const uint32_t warm_bit = (T == 1) ? 1u : 2u;
      if ((mtp_warm_mask_ & warm_bit) == 0u) {
        if ((st = run_mtp_body(/*graph_mode=*/true)) != LOOM_OK) return st;
        mtp_warm_mask_ |= warm_bit;
      } else {
        void* exec = nullptr;
        if (capture_and_launch_graph(stream_, "mtp", [&]() { return run_mtp_body(true); }, exec)) {
          seq.mtp_graphs.push_back({exec, T, do_emit, want_prob, sparse_mtp_qsa, d_prev_h_4stream,
                                    d_out_h_last, d_out_final_h_last, qsa_sig, h_ptr, h_draft_ptr});
          if (loom_cuda_graph_launch(exec, stream_) != 0) return LOOM_ERR_CUDA;
        } else if ((st = run_mtp_body(/*graph_mode=*/false)) != LOOM_OK) {
          return st;
        }
      }
    }
    if (sparse_mtp_qsa) {
      seq.mtp_qsa_cache.num_compressed_groups =
          std::max<int32_t>(seq.mtp_qsa_cache.num_compressed_groups, (start_pos + T) / R_idx);
    }
  } else {
    if ((st = run_mtp_body(/*graph_mode=*/false)) != LOOM_OK) return st;
    if (T == 1) mtp_warm_mask_ |= 1u;
    else if (T <= 8) mtp_warm_mask_ |= 2u;
  }

  seq.mtp_seq_len = start_pos + T;

  if (do_emit) {
    if (!async_no_sync) {
      if (loom_cuda_stream_sync(stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (unified_memory_) {
        if (out_draft_token) *out_draft_token = *static_cast<const int32_t*>(scratch_.argmax_id.ptr);
        if (out_draft_prob) *out_draft_prob = want_prob ? *static_cast<const float*>(scratch_.argmax_prob.ptr) : 1.0f;
      } else {
        const int32_t* hp_id = h_mtp_draft_pin_.as<int32_t>();
        if (out_draft_token) *out_draft_token = *hp_id;
        if (out_draft_prob) *out_draft_prob = want_prob ? *reinterpret_cast<const float*>(hp_id + 1) : 1.0f;
      }
    }
  }

  return LOOM_OK;
}

LoomStatus Qwen4FlashModel::rollback_verify_state(Qwen4SeqState& seq,
                                                  int32_t start_pos,
                                                  int32_t accepted_input_tokens,
                                                  const std::vector<int32_t>& old_ple_prev,
                                                  const int32_t* verify_tokens,
                                                  bool async_rollback_stream) {
  rollback_qsa_ple_meta(seq, start_pos, accepted_input_tokens, old_ple_prev, verify_tokens);

  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t CD = static_cast<int32_t>(cfg_.linear_conv_dim());
  const int32_t Hk = static_cast<int32_t>(cfg_.linear_num_key_heads);
  const int32_t Hv = static_cast<int32_t>(cfg_.linear_num_value_heads);
  const int32_t Dk = static_cast<int32_t>(cfg_.linear_key_head_dim);
  const int32_t Dv = static_cast<int32_t>(cfg_.linear_value_head_dim);
  const int32_t K = static_cast<int32_t>(cfg_.linear_conv_kernel_dim);
  const size_t conv_bytes = static_cast<size_t>(CD) * static_cast<size_t>(K - 1) * sizeof(uint16_t);
  const size_t ple_conv_bytes = !cfg_.ple_layer_ids.empty()
                                    ? static_cast<size_t>(HCD) * cfg_.ple_conv_state_len() * sizeof(uint16_t)
                                    : 0u;

  /* When running on dedicated rollback_stream_, use private conv scratch + state-only GDN (out=nullptr)
   * so rollback overlaps 100% concurrently behind dflash2_commit + next dflash2 (0 ms stall!). */
  const bool use_async = (async_rollback_stream && !unified_memory_ &&
                          rollback_stream_ != nullptr && rollback_done_ev_ != nullptr &&
                          rollback_.qkv_conv_tmp.ptr != nullptr);
  void* rb_stream = use_async ? rollback_stream_ : stream_;
  void* ple_conv_out = (use_async && rollback_.ple_conv_out_tmp.ptr) ? rollback_.ple_conv_out_tmp.ptr : scratch_.ple_conv_out.ptr;
  void* qkv_conv_out = use_async ? rollback_.qkv_conv_tmp.ptr : scratch_.qkv_conv.ptr;
  /* Rollback only needs the updated recurrent delta state (out_bf16=nullptr skips Q*S output compute & writes!). */
  void* gdn_out_opt = nullptr;

  auto run_gpu_rollback = [&]() -> LoomStatus {
    if (ple_conv_bytes > 0) {
      if (loom_cuda_memcpy_d2d(rb_stream, seq.ple_conv_state.ptr, rollback_.ple_conv_backup.ptr, ple_conv_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        if (layers_[l].ple) {
          if (qwen4_ops_->causal_conv1d_bf16(rb_stream, rollback_.ple_gv_norm_save.ptr, layers_[l].ple->conv1d_w.ptr, seq.ple_conv_state.ptr, accepted_input_tokens, HCD, static_cast<int32_t>(cfg_.ple_conv_kernel_size), static_cast<int32_t>(cfg_.ple_conv_dilation()), /*apply_silu=*/1, ple_conv_out) != 0) {
            return LOOM_ERR_CUDA;
          }
        }
      }
    }
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      const auto& lg = layers_[l];
      if (lg.is_full_attn) continue;
      const size_t lin = static_cast<size_t>(lg.linear_idx);
      if (loom_cuda_memcpy_d2d(rb_stream, seq.delta_conv_states[lin].ptr,
                               rollback_.delta_conv_backup[lin].ptr, conv_bytes) != 0 ||
          qwen4_ops_->causal_conv1d_bf16(rb_stream, rollback_.verify_qkv_save[lin].ptr, lg.conv1d_w.ptr, seq.delta_conv_states[lin].ptr, accepted_input_tokens, CD, K, /*dilation=*/1, /*apply_silu=*/1, qkv_conv_out) != 0 ||
          loom::runtime::call_desc(qwen4_ops_->gated_delta_rule_bf16, rb_stream, LoomGatedDeltaRuleDesc{.mixed_qkv_bf16 = qkv_conv_out, .a_bf16 = rollback_.verify_a_save[lin].ptr, .b_bf16 = rollback_.verify_b_save[lin].ptr, .a_log_bf16 = lg.a_log.ptr, .dt_bias_bf16 = lg.dt_bias.ptr, .state_f32 = static_cast<float*>(seq.delta_states[lin].ptr), .num_tokens_or_seqs = accepted_input_tokens, .num_k_heads = Hk, .num_v_heads = Hv, .head_k_dim = Dk, .head_v_dim = Dv, .eps = cfg_.rms_norm_eps, .out_bf16 = gdn_out_opt}) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    return LOOM_OK;
  };

  auto finish = [&]() -> LoomStatus {
    if (use_async) {
      if (loom_cuda_event_record(rollback_done_ev_, rollback_stream_) != 0) return LOOM_ERR_CUDA;
      rollback_inflight_ = true;
    }
    return LOOM_OK;
  };

  /* V2 Fixed-Address Ping-Pong Rollback: ONLY valid when verify actually ran V2 ping-pong (so seq.state_slot
   * still holds untouched pre-verify Delta+Conv+PLE states)! Otherwise restore conv backups and replay! */
  if (last_step_used_v2_pingpong_ && v2_pools_active_ && seq.uses_v2_kv &&
      seq.state_slot > 0 && rollback_.d_rb_meta.ptr) {
    if (!rollback_.rb_multi_ready && rollback_.d_rb_layer_descs.ptr && rollback_.qkv_conv_tmp_multi.ptr &&
        num_linear_layers_ > 0 && K == 4 && Dk == 128 && Dv == 128) {
      const size_t max_t = static_cast<size_t>(Qwen4SeqState::kMaxDraftK + 1u);
      const size_t qkv_layer_bytes = max_t * static_cast<size_t>(CD) * sizeof(uint16_t);
      std::vector<LoomQwen4GdnRollbackLayerDesc> h_descs(num_linear_layers_);
      for (uint32_t l = 0; l < active_num_layers_; ++l) {
        const auto& lg = layers_[l];
        if (lg.is_full_attn) continue;
        const uint32_t lin = static_cast<uint32_t>(lg.linear_idx);
        auto& d = h_descs[lin];
        d.verify_qkv_save = rollback_.verify_qkv_save[lin].ptr;
        d.verify_a_save = rollback_.verify_a_save[lin].ptr;
        d.verify_b_save = rollback_.verify_b_save[lin].ptr;
        d.conv1d_w = lg.conv1d_w.ptr;
        d.a_log = lg.a_log.ptr;
        d.dt_bias = lg.dt_bias.ptr;
        d.conv_pool = rpool_.conv_pool_ptr(lin);
        d.delta_pool = static_cast<float*>(rpool_.delta_pool_ptr(lin));
        d.qkv_conv_tmp = static_cast<uint8_t*>(rollback_.qkv_conv_tmp_multi.ptr) +
                         static_cast<size_t>(lin) * qkv_layer_bytes;
      }
      if (loom_cuda_memcpy_h2d(rb_stream, rollback_.d_rb_layer_descs.ptr, h_descs.data(),
                               h_descs.size() * sizeof(LoomQwen4GdnRollbackLayerDesc)) == 0 &&
          loom_cuda_stream_sync(rb_stream) == 0) {
        rollback_.rb_multi_ready = true;
      }
    }
    LoomStatus st = run_v2_multilayer_rollback_body(seq.state_slot, accepted_input_tokens, rb_stream);
    if (st != LOOM_OK) return st;
    return finish();
  }

  if (cuda_graph_enabled_ && !unified_memory_ && accepted_input_tokens >= 1 && accepted_input_tokens <= 8) {
    const void* d0 = seq.delta_states.empty() ? nullptr : seq.delta_states[0].ptr;
    for (const auto& g : seq.rollback_graphs) {
      if (g.exec && g.accepted == accepted_input_tokens && g.delta0_ptr == d0) {
        if (loom_cuda_graph_launch(g.exec, rb_stream) != 0) return LOOM_ERR_CUDA;
        return finish();
      }
    }
    void* exec = nullptr;
    if (capture_and_launch_graph(rb_stream, "rollback", run_gpu_rollback, exec)) {
      seq.rollback_graphs.push_back({exec, accepted_input_tokens, d0});
      if (loom_cuda_graph_launch(exec, rb_stream) != 0) return LOOM_ERR_CUDA;
      return finish();
    }
  }
  LoomStatus st = run_gpu_rollback();
  return (st == LOOM_OK) ? finish() : st;
}

LoomStatus Qwen4FlashModel::decode_verify_mtp(Qwen4SeqState& seq,
                                              int32_t last_token,
                                              uint32_t draft_k,
                                              const LoomSamplingParams& sampling,
                                              uint32_t* out_accepted_count,
                                              int32_t* out_accepted_tokens,
                                              LoomTokenLogprob* out_logprobs) {
  if (LoomStatus wst = wait_rollback_on_main_stream(); wst != LOOM_OK) return wst;
  const int32_t start_pos = seq.seq_len;
  const int32_t max_ctx_len = static_cast<int32_t>(capabilities().max_context_len);
  if (start_pos < 0 || start_pos + 1 > max_ctx_len) return LOOM_ERR_INVALID_ARG;
  const uint32_t K = clamp_draft_k_to_context(
      draft_k, std::min<uint32_t>(capabilities().max_draft_k, Qwen4SeqState::kMaxDraftK),
      static_cast<uint32_t>(start_pos), capabilities().max_context_len);
  const int32_t T = static_cast<int32_t>(K + 1u);
  const int32_t HCD = static_cast<int32_t>(cfg_.hc_hidden_size());
  const int32_t V = static_cast<int32_t>(cfg_.vocab_size);

  LoomStatus st = ensure_scratch(T);
  if (st != LOOM_OK) return st;
  st = ensure_rollback_scratch();
  if (st != LOOM_OK) return st;
  st = ensure_seq_qsa_capacity(seq, start_pos + T);
  if (st != LOOM_OK) return st;
  reserve_token_history(seq.token_history, static_cast<size_t>(T));
  /* Pre-reserve MTP QSA cache BEFORE running target verify so post-verify MTP sync cannot OOM! */
  {
    const bool mtp_host_kv = (!seq.qsa_caches.empty() && seq.qsa_caches[0].kv_host_mapped);
    const int32_t old_mtp_cap = seq.mtp_qsa_cache.cap;
    st = ensure_qsa_cache_capacity(seq.mtp_qsa_cache, seq.mtp_seq_len, start_pos + T + 1, mtp_host_kv);
    if (st != LOOM_OK) return st;
    if (seq.mtp_qsa_cache.cap != old_mtp_cap) seq.destroy_mtp_graphs();
  }

  /* Locate single PLE layer (layer_idx == 1) for async NVMe pread overlap during MTP drafting! */
  const Qwen4PleWeights* single_ple = find_single_ple_layer();
  const bool overlap_ple = (single_ple != nullptr && !single_ple->l2_ram_resident);
  const bool l2_ple = (single_ple != nullptr && single_ple->l2_ram_resident);
  const std::vector<int32_t> old_ple_prev = seq.ple_prev_tokens;
  const int32_t old_mtp_seq_len = seq.mtp_seq_len;
  const bool old_mtp_has_prefetched = seq.mtp_has_prefetched_t1;
  const int32_t old_mtp_num_groups = seq.mtp_qsa_cache.num_compressed_groups;
  const size_t ple_n_heads = static_cast<size_t>(cfg_.ple_num_heads());
  const size_t ple_tok_bytes = static_cast<size_t>(cfg_.ple_embed_dim);
  uint8_t* ple_hbuf = (overlap_ple || l2_ple) ? ensure_host_ple_buf(static_cast<size_t>(T) * ple_tok_bytes) : nullptr;
  std::vector<int64_t> ple_step_rows;
  std::atomic<bool> ple_io_ok{true};
  bool ple_inflight = false;
  /* Ensure ANY pre-verify failure restores PLE & MTP host state and drains async PLE I/O for 0-ULP retry! */
  struct PreVerifyMtpGuard {
    Qwen4SeqState& s;
    const std::vector<int32_t>& saved_ple;
    int32_t saved_mtp_len;
    bool saved_mtp_prefetch;
    int32_t saved_mtp_groups;
    const Qwen4PleWeights* ple_w;
    bool& inflight;
    bool armed = true;
    ~PreVerifyMtpGuard() {
      if (armed) {
        if (inflight && ple_w) {
          ple_w->wait_parallel_io();
          inflight = false;
        }
        s.ple_prev_tokens = saved_ple;
        s.mtp_seq_len = saved_mtp_len;
        s.mtp_has_prefetched_t1 = saved_mtp_prefetch;
        s.mtp_qsa_cache.num_compressed_groups = saved_mtp_groups;
      }
    }
  } pre_verify_mtp_guard{seq, old_ple_prev, old_mtp_seq_len, old_mtp_has_prefetched,
                         old_mtp_num_groups, single_ple, ple_inflight, true};
  /* 1. Confidence-gated autoregressive drafting up to K tokens while overlapping NVMe F_NOCACHE PLE preads!
   *    If the previous step already fused committed-only MTP sync + T1 prefetch, k=0 costs 0.00 ms! */
  int32_t verify_toks[Qwen4SeqState::kMaxDraftK + 1];
  verify_toks[0] = last_token;

  uint32_t actual_k = 0u;
  float cum_prob = 1.0f;
  int32_t cur_tok = last_token;
  const void* cur_h = seq.last_backbone_h.ptr;
  uint32_t k_start = 0u;

  const bool use_prefetched_t1 = (seq.mtp_has_prefetched_t1 && seq.mtp_seq_len == start_pos &&
                                  seq.mtp_prefetched_anchor == last_token);
  if (use_prefetched_t1) {
    verify_toks[1] = seq.mtp_prefetched_t1;
    actual_k = 1u;
    cum_prob = seq.mtp_prefetched_t1_prob;
    cur_tok = verify_toks[1];
    cur_h = seq.mtp_prefetched_h.ptr;
    seq.mtp_has_prefetched_t1 = false;
    k_start = 1u;
  }

  if (overlap_ple && ple_hbuf) {
    const int32_t init_cnt = use_prefetched_t1 ? 2 : 1;
    compute_ple_ngram_rows(*single_ple, seq.ple_prev_tokens, verify_toks, init_cnt, ple_step_rows);
    start_ple_pread_async(*single_ple, ple_step_rows.data(),
                          static_cast<size_t>(init_cnt) * ple_n_heads, ple_hbuf, ple_io_ok);
    ple_inflight = true;
  }

  const int32_t mtp_base_len = use_prefetched_t1 ? (start_pos - 1) : seq.mtp_seq_len; /* == start_pos - 1 */
  const bool stop_early = (use_prefetched_t1 && mtp_min_cum_prob_ > 0.0f && cum_prob < mtp_min_cum_prob_);
  if (!stop_early) {
    for (uint32_t k = k_start; k < K; ++k) {
      int32_t draft_tok = cfg_.eos_token_id;
      float draft_prob = 1.0f;
      st = run_mtp_step(seq, cur_h, &cur_tok, mtp_base_len + static_cast<int32_t>(k), /*T=*/1,
                        /*emit_last_draft=*/true, scratch_.mtp_step_h.ptr, &draft_tok,
                        (mtp_min_cum_prob_ > 0.0f) ? &draft_prob : nullptr);
      if (st != LOOM_OK) {
        if (ple_inflight) single_ple->wait_parallel_io();
        return st;
      }
      verify_toks[k + 1] = draft_tok;
      actual_k = k + 1u;
      cur_h = scratch_.mtp_step_h.ptr;
      cur_tok = draft_tok;
      cum_prob *= draft_prob;

      if (overlap_ple && ple_hbuf) {
        if (ple_inflight) {
          single_ple->wait_parallel_io();
          ple_inflight = false;
          if (!ple_io_ok.load(std::memory_order_relaxed)) return LOOM_ERR_IO;
        }
        compute_ple_ngram_rows(*single_ple, seq.ple_prev_tokens, &draft_tok, 1, ple_step_rows);
        start_ple_pread_async(*single_ple, ple_step_rows.data(), ple_n_heads,
                              ple_hbuf + static_cast<size_t>(k + 1u) * ple_tok_bytes, ple_io_ok);
        ple_inflight = true;
      }

      if (mtp_min_cum_prob_ > 0.0f && cum_prob < mtp_min_cum_prob_) {
        break;
      }
    }
  }
  const int32_t actual_T = static_cast<int32_t>(actual_k + 1u);

  if (l2_ple && ple_hbuf) {
    if ((st = stage_l2_ple_rows(*single_ple, seq.ple_prev_tokens, verify_toks, actual_T, ple_hbuf, ple_step_rows)) != LOOM_OK) {
      return st;
    }
  }

  /* Keep exact committed MTP slot mtp_base_len ((h_{L-1}, last_token)); discard speculative slots > mtp_base_len. */
  seq.mtp_seq_len = mtp_base_len + 1;
  const int32_t R = static_cast<int32_t>(cfg_.indexer_compress_ratio);
  seq.mtp_qsa_cache.num_compressed_groups =
      std::min<int32_t>(seq.mtp_qsa_cache.num_compressed_groups, seq.mtp_seq_len / R);

  /* 2. Backup tiny conv states only (~1.5 MiB via 1-launch CUDA Graph)! */
  st = backup_conv_states(seq, will_use_v2_pingpong(seq, actual_T));
  if (st != LOOM_OK) {
    if (ple_inflight) single_ple->wait_parallel_io();
    return st;
  }

  /* 3. Single batched actual_T = actual_k + 1 target backbone verify pass (0-ULP bit-identical to T=1!),
   *    overlapping final draft token's PLE NVMe pread directly behind Layer-0 GPU compute! */
  auto fail_corrupt = [&]() noexcept -> LoomStatus {
    seq.corrupt = true;
    return LOOM_ERR_SEQ_CORRUPT;
  };
  const bool defer_ple_to_l1 = (overlap_ple && ple_inflight);
  pre_verify_mtp_guard.armed = false;
  bool mutated = true;
  return run_post_mutation_guarded(this, mutated, fail_corrupt, [&]() -> LoomStatus {
    st = run_backbone_tokens(seq, verify_toks, start_pos, actual_T, /*save_verify_inputs=*/true,
                             /*profile_step=*/false, /*ple_already_staged=*/(l2_ple || (overlap_ple && !defer_ple_to_l1)),
                             /*capture_dflash2_aux=*/false, /*ple_async_inflight=*/defer_ple_to_l1, &ple_io_ok);
    ple_inflight = false;
    if (st != LOOM_OK) return fail_corrupt();

    /* 4. Batched Final HC + Target LM Head + Argmax across all actual_T positions. */
    st = run_hc_pre(final_hc_, scratch_.h.ptr, actual_T, scratch_.final_h.ptr, scratch_.h_norm.ptr, nullptr);
    if (st != LOOM_OK) return fail_corrupt();

    st = run_dense_linear_f32out(lm_head_, scratch_.final_h.ptr, actual_T,
                                 static_cast<float*>(scratch_.logits_f32.ptr));
    if (st != LOOM_OK) return fail_corrupt();

    /* Stage accepted tokens locally — NEVER publish *out_accepted_count, seq.seq_len, or seq.token_history
     * until DeltaNet/PLE/QSA commit/rollback AND committed MTP sync ALL succeed! */
    uint32_t accepted = 1u;
    int32_t local_acc_tokens[Qwen4SeqState::kMaxDraftK + 1] = {};
    const bool need_lp = (out_logprobs != nullptr) && sampling::want_logprobs(sampling);
    const bool fast_gpu_greedy = (sampling.temperature <= 0.0f) && !sampling::has_logit_penalties(sampling) && !need_lp;
    int32_t* target_toks = nullptr;
    if (fast_gpu_greedy) {
      target_toks = h_main_io_pin_.as<int32_t>() + static_cast<size_t>(main_io_ring_) * 256u;
      main_io_ring_ = (main_io_ring_ + 1u) & 7u;
      if (loom_cuda_argmax_f32(stream_, static_cast<const float*>(scratch_.logits_f32.ptr),
                               actual_T, V, static_cast<int32_t*>(scratch_.argmax_id.ptr)) != 0 ||
          loom_cuda_memcpy_d2h(stream_, target_toks, scratch_.argmax_id.ptr,
                               static_cast<size_t>(actual_T) * sizeof(int32_t)) != 0 ||
          loom_cuda_stream_sync(stream_) != 0) {
        return fail_corrupt();
      }
      /* 5. Exact greedy speculative acceptance verification. */
      local_acc_tokens[0] = target_toks[0];
      for (uint32_t j = 0; j < actual_k; ++j) {
        if (target_toks[j] == verify_toks[j + 1]) {
          local_acc_tokens[accepted++] = target_toks[j + 1];
        } else {
          break;
        }
      }
    } else {
      /* 5. Exact unified inverse-CDF / penalized verification (100% target distribution & 0-ULP k=0 exact!). */
      st = verify_spec_logits_sampling(seq, sampling, start_pos, static_cast<int32_t>(actual_k),
                                       verify_toks, &accepted, local_acc_tokens,
                                       /*topk_already_computed=*/false, out_logprobs);
      if (st != LOOM_OK) return fail_corrupt();
    }

    if (experts_l1_indirect_) {
      st = maintain_indirect_l1_experts();
      if (st != LOOM_OK) return fail_corrupt();
    }

    /* 6. Save exact backbone hidden state h_{start_pos + accepted - 1} for next MTP step. */
    const void* last_ok_h = static_cast<const uint8_t*>(scratch_.h.ptr) +
                            static_cast<size_t>(accepted - 1u) * static_cast<size_t>(HCD) * 2;
    if (loom_cuda_copy_strided_bf16(stream_, last_ok_h, HCD, 0, seq.last_backbone_h.ptr, HCD, 0, 1, HCD) != 0) {
      return fail_corrupt();
    }
    seq.has_last_backbone_h = true;

    /* 7. Commit/rollback DeltaNet states asynchronously on rollback_stream_ behind run_mtp_step! */
    if (accepted == static_cast<uint32_t>(actual_T)) {
      st = commit_delta_states(seq, /*async_rollback_stream=*/true);
      if (st != LOOM_OK) return fail_corrupt();
    } else {
      st = rollback_verify_state(seq, start_pos, static_cast<int32_t>(accepted), old_ple_prev, verify_toks,
                                 /*async_rollback_stream=*/true);
      if (st != LOOM_OK) return fail_corrupt();
    }

    /* 8. Fused Committed-Only MTP KV sync + next-step T1 prefetch in ONE single call!
     *    Feeds (h[0..accepted-1], local_acc_tokens[0..accepted-1]) -> advances mtp_seq_len to start_pos + accepted
     *    and yields next step's k=0 draft token (T1, prob, h) with ZERO extra MTP dispatch or sync! */
    int32_t next_t1 = cfg_.eos_token_id;
    float next_t1_prob = 1.0f;
    st = run_mtp_step(seq, scratch_.h.ptr, local_acc_tokens, start_pos,
                      static_cast<int32_t>(accepted), /*emit_last_draft=*/true,
                      seq.mtp_prefetched_h.ptr, &next_t1,
                      (mtp_min_cum_prob_ > 0.0f) ? &next_t1_prob : nullptr);
    if (st != LOOM_OK) return fail_corrupt();

    /* All post-verify commits, rollbacks, and MTP sync succeeded -> publish metadata & outputs atomically! */
    ++mtp_verify_steps_;
    mtp_total_accepted_ += accepted;
    if (mtp_verbose_) {
      log_spec_verify("MTP", start_pos, static_cast<int32_t>(actual_k), static_cast<int32_t>(K),
                      cum_prob, fast_gpu_greedy, verify_toks, target_toks, local_acc_tokens, accepted);
    }
    seq.seq_len = start_pos + static_cast<int32_t>(accepted);
    seq.token_history.insert(seq.token_history.end(), verify_toks, verify_toks + accepted);
    seq.mtp_prefetched_t1 = next_t1;
    seq.mtp_prefetched_t1_prob = next_t1_prob;
    seq.mtp_prefetched_anchor = local_acc_tokens[accepted - 1u];
    seq.mtp_has_prefetched_t1 = true;
    for (uint32_t j = 0; j < accepted; ++j) {
      out_accepted_tokens[j] = local_acc_tokens[j];
    }
    *out_accepted_count = accepted;
    mutated = false;
    return LOOM_OK;
  });
}

}  // namespace loom
