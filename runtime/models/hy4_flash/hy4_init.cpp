#include "models/hy4_flash/hy4_internal.hpp"
#include "runtime/env_util.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace loom {

using runtime::JsonArr;
using runtime::JsonObj;
using runtime::JsonVal;
using runtime::MiniJsonParser;

LoomStatus Hy4Config::validate_routed_experts(const blocks::SafetensorsLoader& loader) const {
  const auto format = loader.stats().expert_quant_format;
  if (format != blocks::ExpertQuantFormat::kNvfp4 && format != blocks::ExpertQuantFormat::kInt4G128) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Routed experts require NVFP4 or INT4-g128 (got format %u)\n",
                 static_cast<unsigned>(format));
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  // Both tiers retain these descriptors. The loader already checked gate/up/down consistency.
  for (const auto& ex : loader.expert_l3_sources()) {
    if (ex.gate_proj.in_features != routed_expert_hidden_size || ex.gate_proj.out_features != moe_intermediate_size) {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] Routed expert L%u E%u shape mismatch: got [%d, %d], expected [%d, %d]\n",
                   ex.layer_id, ex.expert_id, ex.gate_proj.out_features, ex.gate_proj.in_features,
                   moe_intermediate_size, routed_expert_hidden_size);
      return LOOM_ERR_IO;
    }
  }
  return LOOM_OK;
}

Hy4FlashModel::~Hy4FlashModel() {
  drain_pending_promote();
  if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
  if (aux_stream_) loom_cuda_stream_sync(aux_stream_);
  if (copy_stream_) loom_cuda_stream_sync(copy_stream_);
  if (!expert_profile_path_.empty() &&
      (expert_cache_.capacity_slots() > 0 || (expert_cache_.total_hits() + expert_cache_.total_misses()) > 0)) {
    expert_cache_.save_hotness_profile(expert_profile_path_);
  }
  if (prefix_cache_.l3_enabled()) {
    prefix_cache_.flush_l3();
  }
  engram_prefetcher_.shutdown();
  invalidate_all_seq_graphs();
  release_recycled_swa_ring();
  seqs_.clear();
  dfly_drafter_.reset();
  d_l2_dualbus_buf_.reset();
  expert_cache_.reset();
  layers_.clear();
  shuttle_.reset();
  if (ev_promote_done_) loom_cuda_event_destroy(ev_promote_done_);
  if (ev_lookahead_done_) loom_cuda_event_destroy(ev_lookahead_done_);
  if (ev_kv_idx_done_) loom_cuda_event_destroy(ev_kv_idx_done_);
  if (ev_kv_prefetch_done_) loom_cuda_event_destroy(ev_kv_prefetch_done_);
  if (ev_router_ready_) loom_cuda_event_destroy(ev_router_ready_);
  if (ev_d2h_done_) loom_cuda_event_destroy(ev_d2h_done_);
  for (int i = 0; i < 2; ++i) {
    if (ev_stage_ready_[i]) loom_cuda_event_destroy(ev_stage_ready_[i]);
    if (ev_stage_consumed_[i]) loom_cuda_event_destroy(ev_stage_consumed_[i]);
    if (ev_lookahead_consumed_[i]) loom_cuda_event_destroy(ev_lookahead_consumed_[i]);
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_graph_fork_[i]) loom_cuda_event_destroy(ev_graph_fork_[i]);
    if (ev_graph_join_[i]) loom_cuda_event_destroy(ev_graph_join_[i]);
    if (ev_l2_copy_done_[i]) loom_cuda_event_destroy(ev_l2_copy_done_[i]);
    if (ev_l2_compute_done_[i]) loom_cuda_event_destroy(ev_l2_compute_done_[i]);
  }
  for (int i = 0; i < 4; ++i) {
    if (ev_eng_done_[i]) loom_cuda_event_destroy(ev_eng_done_[i]);
  }
  if (aux_stream_) loom_cuda_stream_destroy(aux_stream_);
  if (copy_stream_) loom_cuda_stream_destroy(copy_stream_);
  if (compute_stream_) loom_cuda_stream_destroy(compute_stream_);
}

LoomStatus Hy4FlashModel::load(const LoomEngineConfig& cfg) {
  hy4_ops_ = loom_dev_get_ext_hy4();
  if (!hy4_ops_ || hy4_ops_->abi_version != LOOM_KERNEL_ABI_VERSION ||
      hy4_ops_->struct_size < LOOM_EXT_HY4_V2_LEGACY_SIZE) {
    std::fprintf(stderr,
                 "[Loom][Hy4] Model requires compatible CUDA SM120 kernel extension ABI v%u (unavailable on active backend)\n",
                 LOOM_KERNEL_ABI_VERSION);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  const auto tc = runtime::current_tuning_config();
  // For Hy4.1 INT4, true runs cross-tier 0-ULP W4A8 on both CPU and GPU;
  // false switches both tiers to the approximate W4A16 ablation mode (no cross-tier 0-ULP guarantee).
  cpu_emulate_w4a4_ = tc.cpu_emulate_w4a4;
  use_f32_lm_head_ = tc.lm_head_f32;
  use_fp8_backbone_ = tc.backbone_fp8;
  use_kv_b_fp8_ = tc.kv_b_fp8;
  use_embed_uva_ = !tc.embed_vram;
  use_fp8_lm_head_ = tc.lm_head_fp8;
  adaptive_k_enabled_ = tc.adaptive_k;
  conf_adaptive_k_enabled_ = tc.conf_adaptive_k;
  tree_spec_enabled_ = tc.tree_spec;
  if (tc.lookahead_moe.has_value()) {
    lookahead_explicit_ = true;
    lookahead_moe_enabled_ = *tc.lookahead_moe;
  }
  if (tc.lookahead_k.has_value()) {
    const int k = *tc.lookahead_k;
    lookahead_k_shallow_ = static_cast<uint32_t>(k);
    lookahead_k_deep_ = static_cast<uint32_t>(k);
    lookahead_k_explicit_ = true;
    lookahead_explicit_ = true;
    if (k == 0) lookahead_moe_enabled_ = false;
  }
  kv_prefetch_enabled_ = tc.kv_prefetch;
  batch_adaptive_k_enabled_ = tc.batch_adaptive_k;
  cuda_graphs_enabled_ = tc.cuda_graph;
  use_lowbit_kv_ = tc.hy4_lowbit_kv;
  use_decode_nvfp4_moe_ = tc.decode_nvfp4_moe;
  use_mxfp8_decode_ = use_fp8_backbone_ && (loom_cuda_has_sm120_mxfp8() != 0);
  profile_enabled_ = tc.profile || tc.hy4_profile;
  profile_layers_ = tc.profile_layers;
  if (tc.path_b_min_t.has_value()) {
    path_b_min_t_ = *tc.path_b_min_t;
  }
  if (tc.hy4_dualbus_pct.has_value()) {
    dualbus_pct_ = *tc.hy4_dualbus_pct;
  }
  if (!tc.shuttle_profile.empty()) {
    expert_profile_path_ = tc.shuttle_profile;
  }
  layer_major_prefill_ = tc.layer_major_prefill;

  if (!cfg.hf_model_dir || std::strlen(cfg.hf_model_dir) == 0) {
    return LOOM_ERR_INVALID_ARG;
  }

  LoomStatus st = parse_config_json(cfg.hf_model_dir);
  if (st != LOOM_OK) return st;

  const uint32_t active_layers = (cfg.max_layers_override > 0 && cfg.max_layers_override < cfg_.num_hidden_layers)
                                     ? cfg.max_layers_override
                                     : cfg_.num_hidden_layers;
  active_num_layers_ = active_layers;

  /* Configure HiSparse long-context threshold + effective group budget / O(1) GPU hot KV slots. */
  hisparse_threshold_ = cfg_.compressed_indexer_candidate_topk; /* default 2048 */
  if (tc.hisparse_threshold.has_value()) {
    hisparse_threshold_ = std::max(cfg_.compressed_indexer_compress_ratio, *tc.hisparse_threshold);
  }
  const int32_t R = std::max(1, cfg_.compressed_indexer_compress_ratio);
  if (hisparse_threshold_ >= cfg_.compressed_indexer_candidate_topk) {
    hisparse_group_budget_ = std::max(1, cfg_.compressed_indexer_group_topk - 1);
    hisparse_hot_capacity_ = 3072;
  } else {
    const int32_t eff_groups = std::max(2, (hisparse_threshold_ + R - 1) / R);
    hisparse_group_budget_ = eff_groups - 1;
    const int32_t eff_topk = eff_groups * R;
    hisparse_hot_capacity_ = std::max(eff_topk + eff_topk / 2, eff_topk + R);
  }

  caps_.num_layers = active_num_layers_;
  caps_.hidden_size = static_cast<uint32_t>(cfg_.hidden_size);
  caps_.vocab_size = static_cast<uint32_t>(cfg_.vocab_size);
  caps_.max_context_len = 1048576;
  caps_.max_active_seqs = 8;
  if (tc.max_active_seqs.has_value()) {
    caps_.max_active_seqs = static_cast<uint32_t>(std::clamp(*tc.max_active_seqs, 1, 64));
  }
  caps_.kv_bytes_per_token_host = use_lowbit_kv_
                                      ? static_cast<uint32_t>(12ULL * loom_mxfp8_kv_row_bytes(cfg_.kv_lora_rank, cfg_.qk_rope_head_dim))
                                      : (12 * 1024);
  caps_.has_engram = !cfg_.engram_layer_ids.empty();
  caps_.num_engram_layers = static_cast<uint32_t>(cfg_.engram_layer_ids.size());
  caps_.engram_n_hashes = static_cast<uint32_t>(cfg_.engram_n_head_per_ngram);
  caps_.drafter_kind = LOOM_DRAFTER_NONE;
  caps_.max_draft_k = 0;

  if (loom_cuda_stream_create(&compute_stream_) != 0 ||
      loom_cuda_stream_create(&copy_stream_) != 0 ||
      loom_cuda_stream_create(&aux_stream_) != 0 ||
      loom_cuda_event_create(&ev_router_ready_) != 0 ||
      loom_cuda_event_create(&ev_d2h_done_) != 0 ||
      loom_cuda_event_create(&ev_promote_done_) != 0 ||
      loom_cuda_event_create(&ev_lookahead_done_) != 0 ||
      loom_cuda_event_create(&ev_kv_idx_done_) != 0 ||
      loom_cuda_event_create(&ev_kv_prefetch_done_) != 0 ||
      loom_cuda_event_create(&ev_stage_ready_[0]) != 0 ||
      loom_cuda_event_create(&ev_stage_ready_[1]) != 0 ||
      loom_cuda_event_create(&ev_stage_consumed_[0]) != 0 ||
      loom_cuda_event_create(&ev_stage_consumed_[1]) != 0 ||
      loom_cuda_event_create(&ev_lookahead_consumed_[0]) != 0 ||
      loom_cuda_event_create(&ev_lookahead_consumed_[1]) != 0) {
    return LOOM_ERR_CUDA;
  }
  for (int i = 0; i < 2; ++i) {
    if (loom_cuda_event_create(&ev_graph_fork_[i]) != 0 ||
        loom_cuda_event_create(&ev_graph_join_[i]) != 0 ||
        loom_cuda_event_create(&ev_l2_copy_done_[i]) != 0 ||
        loom_cuda_event_create(&ev_l2_compute_done_[i]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (loom_cuda_event_create(&ev_eng_done_[i]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* Initialize Loom Shuttle (ShuttlePaging): probe physical L1/L2 capacities + <50 ms real bus calibration! */
  const auto vm_hw = memory::ShuttlePager::probe_hardware_from_env();
  shuttle_.init(vm_hw);
  shuttle_.calibrate_buses(copy_stream_);
  if (dualbus_pct_ < 0) {
    const double pcie = shuttle_.hw().bw_l2_pcie_gbps;
    const double cpu = shuttle_.hw().bw_l2_cpu_gbps;
    if (pcie > 5.0 && cpu > 1.0) {
      /* With exact Minimax Dual-Bus Split + Zen 5 AVX-512 NVFP4 (62 GB/s) and PCIe 5.0 H2D
       * (~51 GB/s + batched E4M3 swizzle), 1.12 * pcie / (1.12 * pcie + cpu) clamped to [34, 47]
       * lands squarely in the empirically verified 45-47% shared-IMC peak across P1 & P2! */
      const double eff_pcie = 1.12 * pcie;
      dualbus_pct_ = std::clamp(static_cast<int32_t>(std::lround(100.0 * eff_pcie / (eff_pcie + cpu))), 34, 47);
    } else {
      dualbus_pct_ = 46;
    }
  }
  if (!lookahead_k_explicit_) {
    lookahead_k_shallow_ = shuttle_.hw().auto_l2_to_l1_k;
    lookahead_k_deep_ = shuttle_.hw().auto_l2_to_l1_k;
  }
  l3_lookahead_k_ = shuttle_.hw().auto_l3_to_l2_k;
  if (hisparse_threshold_ >= cfg_.compressed_indexer_candidate_topk) {
    const uint64_t l1_gib = shuttle_.hw().l1_budget_bytes / (1024ULL * 1024 * 1024);
    if (l1_gib >= 20ULL) {
      hisparse_hot_capacity_ = 16384; /* ~119 MiB across 12 DSA layers (MXFP8) -> Zero-Sync Identity Sparse up to 16K! */
    } else if (l1_gib >= 12ULL) {
      hisparse_hot_capacity_ = 8192;  /* ~60 MiB across 12 DSA layers (MXFP8) -> Zero-Sync Identity Sparse up to 8K! */
    }
    if (tc.hisparse_hot_cap.has_value()) {
      hisparse_hot_capacity_ = std::max(hisparse_threshold_, *tc.hisparse_hot_cap);
    }
  }

  const uint64_t est_backbone_bytes =
      static_cast<uint64_t>(active_num_layers_) * (135ULL * 1024 * 1024);
  uint32_t est_moe_layers = 0;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (!cfg_.is_dense_mlp_layer[l]) ++est_moe_layers;
  }
  const uint64_t est_one_expert_bytes =
      (cfg_.routed_expert_hidden_size > 0 && cfg_.moe_intermediate_size > 0)
          ? ((3ULL * static_cast<uint64_t>(cfg_.moe_intermediate_size) *
              static_cast<uint64_t>(cfg_.routed_expert_hidden_size) * 9ULL) /
                 16ULL +
             1536ULL)
          : 3974144ULL;
  const uint64_t est_total_expert_bytes =
      static_cast<uint64_t>(est_moe_layers) * static_cast<uint64_t>(cfg_.n_routed_experts) * est_one_expert_bytes;

  const bool hy4_vision_ops_ready =
      (hy4_ops_->struct_size >= LOOM_EXT_HY4_V2_VISION_SIZE) &&
      (hy4_ops_->vit_add_pos_embed_bilinear_bf16 != nullptr) &&
      (hy4_ops_->vit_layernorm_bf16 != nullptr) &&
      (hy4_ops_->vit_gelu_exact_bf16 != nullptr) &&
      (hy4_ops_->vit_bidirectional_attn_bf16 != nullptr) &&
      (hy4_ops_->vit_patch_merge_2x2_bf16 != nullptr) &&
      (hy4_ops_->vit_append_image_newline_bf16 != nullptr) &&
      (hy4_ops_->rope_mrope_interleaved_bf16 != nullptr) &&
      (hy4_ops_->kv_norm_mrope_write_devpos != nullptr) &&
      (hy4_ops_->kv_norm_mrope_write_mxfp8_devpos != nullptr) &&
      (hy4_ops_->indexer_pool_groups_mrope_bf16 != nullptr) &&
      (hy4_ops_->indexer_pool_groups_mrope_mxfp4 != nullptr);
  const bool want_vision = tc.hy4_vision && cfg_.has_vision && hy4_vision_ops_ready;
  if (tc.hy4_vision && cfg_.has_vision && !hy4_vision_ops_ready) {
    std::fprintf(stderr,
                 "[Loom][Hy4Flash] Native vision requested (LOOM_HY4_VISION=1) but active device backend "
                 "does not provide CUDA Hy4 vision callbacks; continuing in text-only mode "
                 "(set LOOM_HY4_VISION=0 to silence)\n");
  }
  const uint64_t est_vision_host_bytes = want_vision ? (960ULL * 1024 * 1024) : 0ULL;

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = !want_vision;
  lopts.pack_nvfp4_experts = true;
  lopts.pin_for_cuda = true;
  lopts.allow_partial_pinning = true;
  lopts.max_layers_override = cfg.max_layers_override;
  lopts.pinned_budget_bytes = cfg.pinned_budget_bytes;
  lopts.expert_ram_budget_bytes = shuttle_.recommended_loader_expert_ram_budget(
      est_backbone_bytes, est_total_expert_bytes, est_vision_host_bytes);

  st = loader_.load_directory(cfg.hf_model_dir, lopts);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "[Loom][Hy4Flash] SafetensorsLoader failed (%d): %s\n",
                 static_cast<int>(st), loader_.last_error().c_str());
    return st;
  }
  st = cfg_.validate_routed_experts(loader_);
  if (st != LOOM_OK) return st;
  is_int4_moe_ = (loader_.stats().expert_quant_format == blocks::ExpertQuantFormat::kInt4G128);
  if (is_int4_moe_ && (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE || !hy4_ops_->int4_g128_gemm_bf16)) {
    std::fprintf(stderr, "[Loom][Hy4Flash] INT4-g128 MoE requires Hy4.1 extension callbacks in libloom_device_ops\n");
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }

  const uint64_t t_gpu0 = pal::monotonic_ns();
  st = init_engram_hasher();
  if (st != LOOM_OK) return st;
  if (cfg_.has_vision && engram_hasher_.initialized()) {
    engram_hasher_.set_visual_token_ids(cfg_.vision_cfg.image_token_id, cfg_.vision_cfg.video_token_id);
  }

  /* Load native ViT weights into Host RAM BEFORE release_all_mmaps_keep_fds() (0 B permanent VRAM!). */
  if (want_vision) {
    const LoomStatus vst = vision_encoder_.load(loader_, cfg_.vision_cfg);
    if (vst != LOOM_OK) {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] ERROR: Vision tower load failed (%d) with LOOM_HY4_VISION=1 "
                   "(pass LOOM_HY4_VISION=0 / [hy4] vision = false to start in text-only mode)\n",
                   static_cast<int>(vst));
      vision_encoder_.reset();
      return vst;
    }
  }

  const bool can_load_dfly_precheck =
      tc.hy4_dfly2 &&
      (cfg_.dfly_num_hidden_layers > 0) &&
      (active_num_layers_ == cfg_.num_hidden_layers) &&
      (static_cast<int32_t>(cfg_.dfly_target_kv_layers.size()) == cfg_.dfly_num_hidden_layers) &&
      (vm_hw.l1_budget_bytes == 0 || vm_hw.l1_budget_bytes >= 2560ULL * 1024 * 1024);

  st = upload_backbone_weights(can_load_dfly_precheck);
  if (st != LOOM_OK) return st;

  const uint64_t backbone_vram = vram_used_bytes_;

  /* Load DFly2 5-layer drafter BEFORE GpuExpertCache auto-sizing so remaining VRAM is sized cleanly! */
  dfly_target_layer_slot_.assign(active_num_layers_, -1);
  const bool can_load_dfly = can_load_dfly_precheck;
  if (can_load_dfly) {
    bool target_layers_valid = true;
    for (uint32_t tl : cfg_.dfly_target_kv_layers) {
      if (tl >= active_num_layers_ || cfg_.is_swa_layer[tl]) {
        target_layers_valid = false;
        break;
      }
    }
    if (target_layers_valid) {
      blocks::DFly2Config dcfg{};
      dcfg.num_layers = cfg_.dfly_num_hidden_layers;
      dcfg.num_speculative_tokens = cfg_.dfly_num_speculative_tokens;
      dcfg.enable_logit_correction = cfg_.dfly_enable_logit_correction;
      dcfg.logit_correction_rank = cfg_.dfly_logit_correction_rank;
      dcfg.logit_correction_intermediate_size = cfg_.dfly_logit_correction_intermediate_size;
      dcfg.logit_correction_num_slots = cfg_.dfly_logit_correction_num_slots;
      dcfg.block_size = cfg_.dfly_block_size;
      dcfg.sample_from_anchor = cfg_.dfly_sample_from_anchor;
      dcfg.has_own_lm_head = cfg_.dfly_has_own_lm_head;
      dcfg.use_mtp_fuse012 = cfg_.dfly_use_mtp_fuse012;
      dcfg.enable_confidence_head = cfg_.dfly_enable_confidence_head;
      dcfg.confidence_head_with_lc = cfg_.dfly_confidence_head_with_lc;
      dcfg.dfly_intermediate_size = cfg_.dfly_intermediate_size;
      dcfg.hidden_size = cfg_.hidden_size;
      dcfg.vocab_size = cfg_.vocab_size;
      dcfg.q_lora_rank = cfg_.q_lora_rank;
      dcfg.kv_lora_rank = cfg_.kv_lora_rank;
      dcfg.num_heads = cfg_.num_attention_heads;
      dcfg.qk_nope_dim = cfg_.qk_nope_head_dim;
      dcfg.qk_rope_dim = cfg_.qk_rope_head_dim;
      dcfg.v_head_dim = cfg_.v_head_dim;
      dcfg.mask_token_id = cfg_.dfly_mask_token_id;
      dcfg.rms_norm_eps = cfg_.rms_norm_eps;
      dcfg.rope_theta = cfg_.rope_theta_dsa;
      dcfg.target_kv_layers = cfg_.dfly_target_kv_layers;
      dcfg.target_index_layers = cfg_.dfly_target_index_layers.empty()
                                     ? cfg_.dfly_target_kv_layers
                                     : cfg_.dfly_target_index_layers;
      const LoomStatus dst = dfly_drafter_.load(loader_, dcfg, &vram_used_bytes_);
      if (dst == LOOM_OK) {
        caps_.drafter_kind = LOOM_DRAFTER_DFLY2;
        caps_.max_draft_k = static_cast<uint32_t>(dfly_drafter_.max_draft_k());
        for (size_t di = 0; di < dcfg.target_index_layers.size(); ++di) {
          const uint32_t tl = dcfg.target_index_layers[di];
          if (tl < active_num_layers_) {
            dfly_target_layer_slot_[tl] = static_cast<int32_t>(di);
          }
        }
        /* Only the shared-head drafter needs a separate NVFP4 copy of the target head. */
        if (!dfly_drafter_.has_own_lm_head() && lm_head_bf16_.ptr &&
            (vm_hw.l1_budget_bytes == 0 || vm_hw.l1_budget_bytes >= 12ULL * 1024 * 1024 * 1024)) {
          dfly_drafter_.init_nvfp4_lm_head_from_bf16(lm_head_bf16_.ptr);
        }
      } else {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] WARNING: DFly2 drafter load failed (%d); continuing with draft_k=0\n",
                     static_cast<int>(dst));
      }
    }
  }

  if (loom_cuda_device_sync() != 0) return LOOM_ERR_CUDA;
  const double gpu_ms = static_cast<double>(pal::monotonic_ns() - t_gpu0) / 1e6;

  /* Release all shard VMAs & drop boot-time dense-shard page cache (~14 GiB on Linux) while
   * keeping buffered fds + O_DIRECT direct_fds open for Engram & L3 expert demand paging! */
  loader_.release_all_mmaps_keep_fds();

  /* Start Parallel QD=16 Async Engram Prefetcher (default 16 I/O threads for ~3ms/layer NVMe gather!). */
  if (engram_hasher_.initialized()) {
    std::vector<blocks::EngramLayerSpec> especs;
    for (uint32_t l = 0; l < active_num_layers_; ++l) {
      if (layers_[l].engram.present) {
        especs.push_back({l, layers_[l].engram.host_view, layers_[l].engram.hash_cfg});
      }
    }
    if (!especs.empty()) {
      uint32_t engram_io_threads = 16u;
      if (tc.engram_io_threads.has_value() && *tc.engram_io_threads >= 1) {
        engram_io_threads = static_cast<uint32_t>(*tc.engram_io_threads);
      }
      engram_prefetcher_.init(&engram_hasher_, especs, engram_io_threads);
    }
  }

  /* Initialize Loom Shuttle 3-Tier Lazy-Exclusive L1+L2+L3 MoE Expert Pager + Elastic L1 Expert Cache! */
  const auto& ls = loader_.stats();
  const size_t total_moe_experts =
      ls.experts_l3_tiered ? ls.l3_tiered_experts_count : ls.packed_experts_count;
  if (total_moe_experts > 0) {
    if (!shuttle_.init_expert_pager(loader_, active_num_layers_,
                                    static_cast<uint32_t>(cfg_.n_routed_experts),
                                    lopts.expert_ram_budget_bytes)) {
      std::fprintf(stderr, "[Loom][Shuttle] ERROR: Failed to initialize L2/L3 Expert Pager\n");
      return LOOM_ERR_OOM_HOST;
    }
    l3_lookahead_k_ = shuttle_.hw().auto_l3_to_l2_k;

    /* Compute exact 256B-aligned GPU per-slot VRAM size matching GpuExpertCache::init()
     * so Loom Shuttle sizes elastic L1 MoE chunks accurately without overshooting WSL2 headroom! */
    auto align256 = [](uint64_t v) { return (v + 255ULL) & ~255ULL; };
    uint64_t exact_gpu_slot_bytes = 0;
    const bool dims_valid = cfg_.routed_expert_hidden_size > 0 && cfg_.moe_intermediate_size > 0 &&
                            (!is_int4_moe_ ||
                             ((cfg_.routed_expert_hidden_size & 127) == 0 && (cfg_.moe_intermediate_size & 127) == 0));
    if (dims_valid) {
      const uint64_t gu_w_b = static_cast<uint64_t>(cfg_.moe_intermediate_size) *
                              static_cast<uint64_t>(cfg_.routed_expert_hidden_size / 2);
      const uint64_t gu_sf_b = is_int4_moe_
                                   ? (static_cast<uint64_t>(cfg_.moe_intermediate_size) *
                                      static_cast<uint64_t>(cfg_.routed_expert_hidden_size / 128) * sizeof(uint16_t))
                                   : loom_cuda_nvfp4_sf_bytes(cfg_.moe_intermediate_size, cfg_.routed_expert_hidden_size);
      const uint64_t dn_w_b = static_cast<uint64_t>(cfg_.routed_expert_hidden_size) *
                              static_cast<uint64_t>(cfg_.moe_intermediate_size / 2);
      const uint64_t dn_sf_b = is_int4_moe_
                                   ? (static_cast<uint64_t>(cfg_.routed_expert_hidden_size) *
                                      static_cast<uint64_t>(cfg_.moe_intermediate_size / 128) * sizeof(uint16_t))
                                   : loom_cuda_nvfp4_sf_bytes(cfg_.routed_expert_hidden_size, cfg_.moe_intermediate_size);
      exact_gpu_slot_bytes =
          align256(align256(align256(align256(align256(align256(gu_w_b) + gu_sf_b) + gu_w_b) + gu_sf_b) + dn_w_b) +
                   dn_sf_b);
    }
    const uint64_t est_slot_bytes =
        (exact_gpu_slot_bytes > 0)
            ? exact_gpu_slot_bytes
            : ((ls.l3_expert_slot_bytes > 0)
                   ? ls.l3_expert_slot_bytes
                   : ((!loader_.packed_experts().empty() && loader_.packed_experts()[0].total_bytes > 0)
                          ? loader_.packed_experts()[0].total_bytes
                          : 3974144ULL));

    /* Reserve both double-buffered Dual-Bus DMA halves BEFORE initial L1 expert sizing so
     * Shuttle accounts for their VRAM footprint when computing L1 expert slots. */
    if (dualbus_pct_ > 0 && copy_stream_ && est_slot_bytes > 0) {
      const size_t pair_bytes = 2u * static_cast<size_t>(est_slot_bytes);
      const size_t narrow_bytes = static_cast<size_t>(kHy4DualBusWave) * pair_bytes;
      bool dualbus_ok = false;
      if (can_use_int4_layer_w4a8()) {
        const size_t wide_bytes = static_cast<size_t>(kHy4Int4Wave) * pair_bytes;
        dualbus_ok = d_l2_dualbus_buf_.alloc(wide_bytes, &vram_used_bytes_);
        if (!dualbus_ok) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] WARNING: Wide Dual-Bus DMA buffer alloc (%.1f MiB) failed; "
                       "falling back to %d-expert waves\n",
                       static_cast<double>(wide_bytes) / (1024.0 * 1024.0), kHy4DualBusWave);
        }
      }
      if (!dualbus_ok) {
        dualbus_ok = d_l2_dualbus_buf_.alloc(narrow_bytes, &vram_used_bytes_);
        if (!dualbus_ok) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] WARNING: Dual-Bus DMA buffer alloc (%.1f MiB) failed; "
                       "disabling Dual-Bus (DualBus=0%%)\n",
                       static_cast<double>(narrow_bytes) / (1024.0 * 1024.0));
          dualbus_pct_ = 0;
        }
      }
    }

    const int32_t vm_slots =
        shuttle_.compute_initial_expert_l1_slots(vram_used_bytes_, est_slot_bytes, total_moe_experts);
    if (!expert_cache_.init(active_num_layers_, static_cast<uint32_t>(cfg_.n_routed_experts),
                            cfg_.routed_expert_hidden_size, cfg_.moe_intermediate_size,
                            total_moe_experts, &vram_used_bytes_, vm_slots,
                            shuttle_.hw().l1_safety_reserve, ls.expert_quant_format)) {
      std::fprintf(stderr, "[Loom][Hy4Flash] WARNING: GpuExpertCache init failed; falling back to CPU-only MoE\n");
      d_l2_dualbus_buf_.reset();
      dualbus_pct_ = 0;
    } else {
      initial_expert_slots_ = expert_cache_.capacity_slots();
      if (d_l2_dualbus_buf_.ptr &&
          (expert_cache_.slot_bytes() == 0 ||
           d_l2_dualbus_buf_.bytes < 2ULL * static_cast<uint64_t>(kHy4DualBusWave) * expert_cache_.slot_bytes())) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] WARNING: Dual-Bus DMA buffer size mismatch (%llu < %llu bytes); "
                     "disabling Dual-Bus (DualBus=0%%)\n",
                     static_cast<unsigned long long>(d_l2_dualbus_buf_.bytes),
                     static_cast<unsigned long long>(2ULL * static_cast<uint64_t>(kHy4DualBusWave) *
                                                     expert_cache_.slot_bytes()));
        d_l2_dualbus_buf_.reset();
        dualbus_pct_ = 0;
      }
      /* Wire Lazy-Exclusive Clean Shadow L2 callbacks between GpuExpertCache and Loom Shuttle! */
      shuttle_.set_l1_score_provider([this](uint32_t lid, uint32_t eid) -> float {
        return expert_cache_.expert_score(lid, eid);
      });
      expert_cache_.set_l1_install_callback([this](uint32_t lid, uint32_t eid) {
        shuttle_.notify_expert_installed_in_l1(lid, eid);
      });
      expert_cache_.set_l1_evict_callback([this](uint32_t lid, uint32_t eid, float old_score) {
        shuttle_.notify_expert_evicted_from_l1(lid, eid, old_score);
      });
      expert_cache_.set_pre_shrink_drain_callback([this]() { drain_pending_promote(); });

      if (!tc.cache_promote_k.has_value()) {
        expert_cache_.set_default_promote_steady(32u);
      }
      if (!tc.cache_prefill_swap.has_value() && expert_cache_.capacity_slots() >= 5000u) {
        expert_cache_.set_default_prefill_swap(1024u);
      }
      /* M16 Hardware-Aware Tree Cost Prior + Zero-Thrash Adaptive Lookahead:
       * Keep Lookahead ON across all tiers (zero-thrash transient-only, zero-stall wait, early-launch
       * right after cpu_moe, and dynamically throttled to K=0 when L1 hit >= 89%!). */
      verify_cost_model_.configure_priors(shuttle_.is_experts_l3_tiered(), expert_cache_.capacity_slots());
      if (engram_prefetcher_.active() && !shuttle_.is_experts_l3_tiered() &&
          shuttle_.hw().l2_total_bytes >= 48ULL * 1024ULL * 1024ULL * 1024ULL) {
        engram_prefetcher_.warm_first_layer_scales_async();
      }
      if (lookahead_moe_enabled_ && expert_cache_.capacity_slots() > 0) {
        const uint32_t la_slots =
            std::clamp<uint32_t>(std::max(lookahead_k_shallow_, lookahead_k_deep_) + 1u, 2u, 4u);
        const uint64_t la_need = 2ULL * static_cast<uint64_t>(la_slots) * est_slot_bytes;
        const bool fits_l1_cap = (shuttle_.hw().l1_budget_bytes == 0) ||
                                 (vram_used_bytes_ + la_need + (256ULL * 1024 * 1024) <=
                                  shuttle_.hw().l1_budget_bytes);
        if (fits_l1_cap) {
          expert_cache_.ensure_lookahead_scratch(la_slots, 256ULL * 1024 * 1024);
        }
      }
      if (expert_profile_path_.empty() && !shuttle_.hw().l3_cache_dir.empty()) {
        expert_profile_path_ = shuttle_.hw().l3_cache_dir + "/shuttle_experts.prof";
      }
      if (!expert_profile_path_.empty()) {
        std::string load_prof_path = expert_profile_path_;
        if (!shuttle_.hw().l3_cache_dir.empty() &&
            expert_profile_path_ == shuttle_.hw().l3_cache_dir + "/shuttle_experts.prof") {
          std::error_code f_ec;
          const std::string legacy_prof = shuttle_.hw().l3_cache_dir + "/horizon_experts.prof";
          if (!std::filesystem::exists(load_prof_path, f_ec) &&
              std::filesystem::exists(legacy_prof, f_ec)) {
            std::fprintf(stderr,
                         "[Loom][Shuttle] DEPRECATED: reading legacy v0.1.0 hotset profile '%s' "
                         "(future writes save to '%s').\n",
                         legacy_prof.c_str(), expert_profile_path_.c_str());
            load_prof_path = legacy_prof;
          }
        }
        if (!shuttle_.is_experts_l3_tiered()) {
          const uint64_t tp0 = pal::monotonic_ns();
          const uint32_t preloaded = expert_cache_.preload_hotness_profile(load_prof_path, loader_, copy_stream_);
          if (preloaded > 0) {
            loom_cuda_stream_sync(copy_stream_);
            const double p_ms = static_cast<double>(pal::monotonic_ns() - tp0) / 1e6;
            std::fprintf(stderr, "[Loom][Shuttle] Prewarmed %u hot L1 experts from %s in %.1f ms\n",
                         preloaded, load_prof_path.c_str(), p_ms);
          }
        } else {
          const uint64_t tp0 = pal::monotonic_ns();
          uint32_t pre_l1 = 0, pre_l2 = 0;
          if (shuttle_.prewarm_3tier_from_profile(load_prof_path, expert_cache_, copy_stream_, &pre_l1, &pre_l2)) {
            const double p_ms = static_cast<double>(pal::monotonic_ns() - tp0) / 1e6;
            std::fprintf(stderr,
                         "[Loom][Shuttle] 3-Tier Prewarmed L1=%u + L2=%u hot experts from %s in %.1f ms\n",
                         pre_l1, pre_l2, load_prof_path.c_str(), p_ms);
          }
        }
      }
    }
  }

  /* Initialize M8/M11 3-Tier Block-Hashed Radix Prefix KV Cache (L2 Host RAM <-> L3 NVMe Persistent!). */
  swa_layer_ids_.clear();
  dsa_layer_ids_.clear();
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (layers_[l].is_swa) swa_layer_ids_.push_back(l);
    else dsa_layer_ids_.push_back(l);
  }
  double prefix_gib = std::min(4.0, std::max(0.5, static_cast<double>(shuttle_.hw().l2_budget_bytes) /
                                                      (16.0 * 1024.0 * 1024.0 * 1024.0)));
  if (tc.prefix_cache_gib.has_value()) {
    prefix_gib = *tc.prefix_cache_gib;
  }
  const uint64_t prefix_budget = static_cast<uint64_t>(prefix_gib * 1024.0 * 1024.0 * 1024.0);
  if (prefix_budget > 0) {
    prefix_cache_.init(static_cast<uint32_t>(swa_layer_ids_.size()),
                       static_cast<uint32_t>(dsa_layer_ids_.size()),
                       static_cast<uint32_t>(cfg_.kv_lora_rank),
                       static_cast<uint32_t>(cfg_.qk_rope_head_dim),
                       static_cast<uint32_t>(cfg_.compressed_indexer_compress_ratio),
                       prefix_budget,
                       use_lowbit_kv_);
    if (!shuttle_.hw().l3_cache_dir.empty() && shuttle_.hw().l3_prefix_budget_bytes > 0) {
      const uint64_t model_tag =
          (static_cast<uint64_t>(active_num_layers_) * 1000003ULL) ^
          (static_cast<uint64_t>(cfg_.vocab_size) * 2654435761ULL) ^
          (static_cast<uint64_t>(cfg_.hidden_size) << 17);
      prefix_cache_.enable_l3_persistence(shuttle_.hw().l3_cache_dir,
                                          shuttle_.hw().l3_prefix_budget_bytes,
                                          model_tag);
    }
  }

  /* Pre-reserve all MoE descriptor/fallback/wave host vectors to upper bound E so the
   * concurrent CPU+GPU MoE region performs 0 heap allocations even on first larger G. */
  reserve_moe_host_scratch();

  const auto& hvs = shuttle_.stats();
  size_t engram_direct_fds = 0;
  size_t engram_active_layers = 0;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (layers_[l].engram.present && layers_[l].engram.host_view) {
      ++engram_active_layers;
      if (pal::is_valid_file(layers_[l].engram.host_view->direct_fd)) ++engram_direct_fds;
    }
  }
  const char* lm_head_mode = lm_head_fp8_.is_fp8() ? "FP8" : (lm_head_bf16_.ptr ? "BF16" : "F32");
  std::fprintf(stderr,
               "[Loom][Hy4Flash] Loaded %s (%u/%u layers) in %.1f ms (GPU upload %.1f ms, "
               "Backbone=%.2f GiB [%s,lm_head=%s], MoE=%s, KV=%s, DFly2=%s/%.2f GiB/maxK=%u, Vision=%s/%.2f GiB Host, ExpertCache=%u slots / %.2f GiB, "
               "TotalVRAM=%.2f GiB, CudaGraph=%s, AdaptiveK=%s, DualBus=%d%%): "
               "engram_shards=%zu (%.2f GiB NVMe, direct_fds=%zu/%zu, io_threads=%u, row_cache=%.0f MiB) | experts=%zu (%s, L2=%.2f GiB / pinned=%.2f GiB) | "
               "hisparse(thresh=%d, hot_cap=%d, topk=%d)\n",
               cfg.hf_model_dir, active_num_layers_, cfg_.num_hidden_layers,
               ls.load_time_ms, gpu_ms,
               static_cast<double>(backbone_vram) / (1024.0 * 1024.0 * 1024.0),
               use_fp8_backbone_ ? "FP8" : "BF16",
               lm_head_mode,
               is_int4_moe_ ? "INT4-g128" : "NVFP4",
               use_lowbit_kv_ ? "MXFP8-SWA-Ring+MXFP8-DSA+MXFP4-Idx+FP8TC" : "BF16-Legacy",
               dfly_drafter_.loaded() ? "ON" : "OFF",
               static_cast<double>(dfly_drafter_.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
               caps_.max_draft_k,
               vision_encoder_.loaded() ? "ON" : "OFF",
               static_cast<double>(vision_encoder_.host_weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
               expert_cache_.capacity_slots(),
               static_cast<double>(expert_cache_.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0),
               cuda_graphs_enabled_ ? "ON" : "OFF",
               adaptive_k_enabled_ ? "ON" : "OFF",
               dualbus_pct_,
               ls.engram_shards_mmapped,
               static_cast<double>(ls.engram_bytes_mmapped) / (1024.0 * 1024.0 * 1024.0),
               engram_direct_fds, engram_active_layers,
               engram_prefetcher_.active() ? engram_prefetcher_.num_io_threads() : 0u,
               static_cast<double>(engram_prefetcher_.row_cache_bytes()) / (1024.0 * 1024.0),
               total_moe_experts,
               hvs.experts_l3_tiered ? "L1+L2+L3-ShuttlePaging" : "Full-L2-HugePage",
               static_cast<double>(hvs.experts_l2_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(hvs.experts_l2_pinned_bytes) / (1024.0 * 1024.0 * 1024.0),
               hisparse_threshold_, hisparse_hot_capacity_, (hisparse_group_budget_ + 1) * R);
  const char* bus_state =
      (shuttle_.hw().l2_cpu_calibrated &&
       (shuttle_.hw().unified_memory || shuttle_.hw().pcie_calibrated) &&
       shuttle_.hw().nvme_calibrated)
          ? "calibrated"
          : (shuttle_.hw().buses_calibrated ? "partial" : "default");
  std::fprintf(stderr,
               "[Loom][Shuttle] Buses(%s: PCIe_H2D=%.1f GB/s, CPU_DDR=%.1f GB/s, NVMe_L3=%.2f GB/s) | "
               "ShuttlePaging(L2->L1 K=%u, L3->L2 K=%u) | Budgets(L1=%.2f GiB%s, L2=%.2f GiB%s) | "
               "DenseLayers(L1=%u/%.2fG, L2=%u/%.2fG, L3=%u/%.2fG, Ring=%.2fG) | "
               "MoE(L1=%u elastic %zu chunks, L2=%u/%zu %s, %s) | L3Prefix=%s (%llu blks)\n",
               bus_state,
               shuttle_.hw().bw_l2_pcie_gbps, shuttle_.hw().bw_l2_cpu_gbps, shuttle_.hw().bw_l3_nvme_gbps,
               lookahead_k_deep_, l3_lookahead_k_,
               static_cast<double>(shuttle_.hw().l1_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
               shuttle_.hw().simulated_vram_cap ? " SIM" : "",
               static_cast<double>(shuttle_.hw().l2_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
               shuttle_.hw().simulated_ram_cap ? " SIM" : "",
               hvs.layers_l1, static_cast<double>(hvs.layers_l1_bytes) / (1024.0 * 1024.0 * 1024.0),
               hvs.layers_l2, static_cast<double>(hvs.layers_l2_bytes) / (1024.0 * 1024.0 * 1024.0),
               hvs.layers_l3, static_cast<double>(hvs.layers_l3_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(hvs.layer_ring_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
               expert_cache_.capacity_slots(), expert_cache_.num_chunks(),
               hvs.experts_l2_capacity, total_moe_experts,
               hvs.experts_l3_tiered ? "L3-Tiered" : "Full-L2",
               hvs.lazy_exclusive ? "LazyExclusive=ON" : (hvs.exclusive_l1_l2 ? "Exclusive=ON" : "Exclusive=OFF"),
               prefix_cache_.l3_enabled() ? "ON" : "OFF",
               static_cast<unsigned long long>(prefix_cache_.l3_persisted_blocks()));
  return LOOM_OK;
}

void Hy4FlashModel::fill_telemetry(LoomTelemetrySnapshot& out) const {
  out.gpu_expert_hits = expert_cache_.total_hits();
  out.gpu_expert_misses = expert_cache_.total_misses();
  out.gpu_expert_hit_rate = expert_cache_.hit_rate();
  out.gpu_expert_cache_slots = expert_cache_.capacity_slots();
  out.gpu_expert_cache_used = expert_cache_.used_slots();
  out.engram_prefetch_ready_rate = engram_prefetcher_.ready_rate();
  out.engram_prefetch_wait_us = engram_prefetcher_.avg_wait_us();
  const auto& hvs = shuttle_.stats();
  const uint64_t l2_tot = hvs.expert_l2_hits + hvs.expert_l3_pageins;
  out.l3_prefetch_hit_rate = (l2_tot > 0) ? (static_cast<double>(hvs.expert_l2_hits) / static_cast<double>(l2_tot)) : 1.0;
  out.measured_imc_gbps = shuttle_.hw().bw_l2_cpu_gbps;
  out.hisparse_kv_hit_rate = (hisparse_total_lookups_ > 0)
                                 ? (static_cast<double>(hisparse_total_hits_) /
                                    static_cast<double>(hisparse_total_lookups_))
                                 : 0.0;
  out.avg_draft_accept_len = (spec_total_steps_ > 0)
                                 ? (static_cast<double>(spec_total_accepted_) /
                                    static_cast<double>(spec_total_steps_))
                                 : 0.0;
  out.vram_used_bytes = vram_used_bytes_;
  out.host_kv_used_bytes = host_kv_used_bytes_;
  out.host_pinned_bytes = shuttle_.expert_l2_pinned_bytes() + host_kv_used_bytes_;
  out.prefix_cache_hits = prefix_cache_.total_hits();
  out.prefix_cache_misses = prefix_cache_.total_misses();
  out.prefix_cache_tokens_saved = prefix_cache_.total_tokens_saved();
  out.prefix_cache_bytes_used = prefix_cache_.used_bytes();
}

LoomStatus Hy4FlashModel::parse_config_json(const std::string& model_dir) {
  const std::filesystem::path p = std::filesystem::path(model_dir) / "config.json";
  std::ifstream ifs(p);
  if (!ifs) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Missing config.json at %s\n", p.c_str());
    return LOOM_ERR_IO;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string content = ss.str();

  JsonVal root;
  MiniJsonParser parser(content);
  if (!parser.parse(root) || !root.is_obj()) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Failed to parse config.json\n");
    return LOOM_ERR_IO;
  }
  const JsonVal* tc = root.get("text_config");
  const JsonVal& j = (tc && tc->is_obj()) ? *tc : root;

  auto get_i32 = [&](const char* k, int32_t& d) { j.read_i32(k, d); };
  auto get_u32 = [&](const char* k, uint32_t& d) { j.read_u32(k, d); };
  auto get_u64 = [&](const char* k, uint64_t& d) { j.read_u64(k, d); };
  auto get_f32 = [&](const char* k, float& d) { j.read_f32(k, d); };
  auto get_bool = [&](const char* k, bool& d) { j.read_bool(k, d); };

  get_u32("num_hidden_layers", cfg_.num_hidden_layers);
  get_i32("hidden_size", cfg_.hidden_size);
  get_i32("vocab_size", cfg_.vocab_size);
  get_i32("intermediate_size", cfg_.intermediate_size);
  get_i32("moe_intermediate_size", cfg_.moe_intermediate_size);
  get_i32("routed_expert_hidden_size", cfg_.routed_expert_hidden_size);
  get_i32("n_routed_experts", cfg_.n_routed_experts);
  get_i32("n_shared_experts", cfg_.n_shared_experts);
  get_i32("num_experts_per_tok", cfg_.num_experts_per_tok);
  get_bool("norm_topk_prob", cfg_.norm_topk_prob);
  get_f32("routed_scaling_factor", cfg_.routed_scaling_factor);
  get_f32("swiglu_limit", cfg_.swiglu_limit);
  get_f32("rms_norm_eps", cfg_.rms_norm_eps);
  get_i32("hc_mult", cfg_.hc_mult);
  get_f32("hc_magnitude", cfg_.hc_magnitude);
  get_f32("hc_eps", cfg_.hc_eps);
  get_i32("q_lora_rank", cfg_.q_lora_rank);
  get_i32("kv_lora_rank", cfg_.kv_lora_rank);
  get_i32("num_attention_heads", cfg_.num_attention_heads);
  get_i32("qk_nope_head_dim", cfg_.qk_nope_head_dim);
  get_i32("qk_rope_head_dim", cfg_.qk_rope_head_dim);
  get_i32("v_head_dim", cfg_.v_head_dim);
  get_i32("swa_num_attention_heads", cfg_.swa_num_attention_heads);
  get_i32("swa_qk_nope_head_dim", cfg_.swa_qk_nope_head_dim);
  get_i32("swa_qk_rope_head_dim", cfg_.swa_qk_rope_head_dim);
  get_i32("swa_v_head_dim", cfg_.swa_v_head_dim);
  get_i32("sliding_window", cfg_.sliding_window);
  get_bool("sandwich_norm", cfg_.sandwich_norm);
  get_bool("dsa_skip_attn_post_norm", cfg_.dsa_skip_attn_post_norm);

  get_i32("engram_max_ngram_size", cfg_.engram_max_ngram_size);
  get_i32("engram_n_head_per_ngram", cfg_.engram_n_head_per_ngram);
  get_i32("engram_n_embed_per_ngram", cfg_.engram_n_embed_per_ngram);
  get_i32("engram_pad_id", cfg_.engram_pad_id);
  get_u64("engram_seed", cfg_.engram_seed);

  get_i32("compressed_indexer_compress_ratio", cfg_.compressed_indexer_compress_ratio);
  get_i32("compressed_indexer_num_attention_heads", cfg_.compressed_indexer_num_attention_heads);
  get_i32("compressed_indexer_head_dim", cfg_.compressed_indexer_head_dim);
  get_i32("compressed_indexer_group_topk", cfg_.compressed_indexer_group_topk);
  get_i32("compressed_indexer_candidate_topk", cfg_.compressed_indexer_candidate_topk);

  bool mrope_supported = true;
  std::string mrope_err;
  if (const auto* rp = j.get("rope_parameters"); rp && rp->is_obj()) {
    struct ParsedMRoPE {
      bool has_section = false;
      int32_t section[3] = {0, 0, 0};
      bool has_interleaved = false;
      bool interleaved = true;
    };
    auto read_checked_i32 = [](const JsonVal& v, int32_t& out) -> bool {
      if (!v.is_num()) return false;
      const double d = v.num();
      if (!std::isfinite(d) || std::floor(d) != d) return false;
      if (d < 0.0 || d > static_cast<double>(std::numeric_limits<int32_t>::max())) return false;
      out = static_cast<int32_t>(d);
      return true;
    };
    auto parse_mrope = [&](const JsonVal& obj, ParsedMRoPE& dst) {
      if (const auto* ms = obj.get("mrope_section")) {
        if (!ms->is_arr() || ms->arr().size() != 3) {
          mrope_supported = false;
          mrope_err = "mrope_section must be a 3-element integer array";
        } else {
          int32_t tmp[3] = {0, 0, 0};
          if (!read_checked_i32(ms->arr()[0], tmp[0]) ||
              !read_checked_i32(ms->arr()[1], tmp[1]) ||
              !read_checked_i32(ms->arr()[2], tmp[2])) {
            mrope_supported = false;
            mrope_err = "mrope_section contains non-integral or out-of-range element";
          } else {
            dst.has_section = true;
            dst.section[0] = tmp[0];
            dst.section[1] = tmp[1];
            dst.section[2] = tmp[2];
          }
        }
      }
      if (const auto* mi = obj.get("mrope_interleaved")) {
        if (!mi->is_bool()) {
          mrope_supported = false;
          mrope_err = "mrope_interleaved must be boolean";
        } else {
          dst.has_interleaved = true;
          dst.interleaved = mi->boolean();
        }
      }
    };
    ParsedMRoPE root_mr{}, swa_mr{}, dsa_mr{};
    parse_mrope(*rp, root_mr);
    if (const auto* swa = rp->get("sliding_attention"); swa && swa->is_obj()) {
      if (const auto* th = swa->get("rope_theta"); th && th->is_num()) {
        cfg_.rope_theta_swa = static_cast<float>(th->num());
      }
      parse_mrope(*swa, swa_mr);
    }
    for (const char* k : {"deepseek_sparse_attention", "indexed_attention", "sparse_attention"}) {
      if (const auto* dsa = rp->get(k); dsa && dsa->is_obj()) {
        if (const auto* th = dsa->get("rope_theta"); th && th->is_num()) {
          cfg_.rope_theta_dsa = static_cast<float>(th->num());
        }
        parse_mrope(*dsa, dsa_mr);
      }
    }
    auto apply_mr = [&](const ParsedMRoPE& src) {
      if (src.has_section) {
        cfg_.mrope_section[0] = src.section[0];
        cfg_.mrope_section[1] = src.section[1];
        cfg_.mrope_section[2] = src.section[2];
      }
      if (src.has_interleaved) {
        cfg_.mrope_interleaved = src.interleaved;
      }
    };
    apply_mr(root_mr);
    apply_mr(swa_mr);
    apply_mr(dsa_mr);
    if (swa_mr.has_section && dsa_mr.has_section &&
        (swa_mr.section[0] != dsa_mr.section[0] ||
         swa_mr.section[1] != dsa_mr.section[1] ||
         swa_mr.section[2] != dsa_mr.section[2])) {
      mrope_supported = false;
      mrope_err = "distinct SWA and DSA mrope_section layouts are not supported";
    }
    if ((root_mr.has_interleaved && !root_mr.interleaved) ||
        (swa_mr.has_interleaved && !swa_mr.interleaved) ||
        (dsa_mr.has_interleaved && !dsa_mr.interleaved) ||
        !cfg_.mrope_interleaved) {
      mrope_supported = false;
      mrope_err = "non-interleaved MRoPE (mrope_interleaved=false) is not supported";
    }
  }
  const int64_t mrope_sum = static_cast<int64_t>(cfg_.mrope_section[0]) +
                            static_cast<int64_t>(cfg_.mrope_section[1]) +
                            static_cast<int64_t>(cfg_.mrope_section[2]);
  if (mrope_sum != static_cast<int64_t>(cfg_.qk_rope_head_dim / 2)) {
    mrope_supported = false;
    mrope_err = "sum(mrope_section) does not match qk_rope_head_dim / 2";
  }

  cfg_.is_swa_layer.assign(cfg_.num_hidden_layers, false);
  if (const auto* lt = j.get("layer_types"); lt && lt->is_arr() && lt->arr().size() == cfg_.num_hidden_layers) {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      cfg_.is_swa_layer[i] = lt->arr()[i].is_str() && lt->arr()[i].str() == "sliding_attention";
    }
  }

  cfg_.is_dense_mlp_layer.assign(cfg_.num_hidden_layers, false);
  if (const auto* mt = j.get("mlp_layer_types"); mt && mt->is_arr() && mt->arr().size() == cfg_.num_hidden_layers) {
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      cfg_.is_dense_mlp_layer[i] = mt->arr()[i].is_str() && mt->arr()[i].str() == "dense";
    }
  } else if (cfg_.num_hidden_layers > 0) {
    cfg_.is_dense_mlp_layer[0] = true;
  }

  cfg_.engram_layer_ids.clear();
  cfg_.engram_layer_primes.clear();
  if (const auto* eids = j.get("engram_layer_ids"); eids && eids->is_arr()) {
    const auto* evs = j.get("engram_layer_head_vocab_sizes");
    for (const auto& idv : eids->arr()) {
      if (!idv.is_num()) continue;
      const uint32_t lid = static_cast<uint32_t>(idv.num());
      cfg_.engram_layer_ids.push_back(lid);
      std::vector<int64_t> flat;
      if (evs && evs->is_obj()) {
        if (const auto* grp = evs->get(std::to_string(lid)); grp && grp->is_arr()) {
          for (const auto& order : grp->arr()) {
            if (!order.is_arr()) continue;
            for (const auto& pval : order.arr()) {
              if (pval.is_num()) flat.push_back(static_cast<int64_t>(pval.num()));
            }
          }
        }
      }
      cfg_.engram_layer_primes.push_back(std::move(flat));
    }
  }

  /* Parse checkpoint-native DFly2 speculative decoding config (root-level in Hy4-Flash config.json). */
  auto get_root_or_text = [&](const char* k) -> const JsonVal* {
    if (const auto* rv = root.get(k)) return rv;
    return j.get(k);
  };
  auto dfly_bool = [&](const char* key, bool& dst) {
    const auto* v = get_root_or_text(key);
    dst = v && v->is_bool() && v->boolean();
  };
  auto dfly_int = [&](const char* key, int32_t& dst) {
    const auto* v = get_root_or_text(key);
    if (v && v->is_num() && std::isfinite(v->num()) &&
        v->num() >= static_cast<double>(std::numeric_limits<int32_t>::min()) &&
        v->num() <= static_cast<double>(std::numeric_limits<int32_t>::max())) {
      dst = static_cast<int32_t>(v->num());
    } else {
      dst = 0;
    }
  };
  dfly_bool("dfly_enable_logit_correction", cfg_.dfly_enable_logit_correction);
  dfly_int("dfly_logit_correction_rank", cfg_.dfly_logit_correction_rank);
  dfly_int("dfly_logit_correction_intermediate_size", cfg_.dfly_logit_correction_intermediate_size);
  dfly_int("dfly_logit_correction_num_slots", cfg_.dfly_logit_correction_num_slots);
  dfly_int("dfly_block_size", cfg_.dfly_block_size);
  dfly_bool("dfly_sample_from_anchor", cfg_.dfly_sample_from_anchor);
  dfly_bool("dfly_has_own_lm_head", cfg_.dfly_has_own_lm_head);
  dfly_bool("dfly_use_mtp_fuse012", cfg_.dfly_use_mtp_fuse012);
  dfly_bool("dfly_enable_confidence_head", cfg_.dfly_enable_confidence_head);
  dfly_bool("dfly_confidence_head_with_lc", cfg_.dfly_confidence_head_with_lc);
  dfly_int("dfly_intermediate_size", cfg_.dfly_intermediate_size);
  if (const auto* f = get_root_or_text("dfly_mtp_fusion"); f && f->is_str() && f->str() == "fuse012") {
    cfg_.dfly_use_mtp_fuse012 = true;
  }
  // Hy4.1 omits speculative_config. An explicit token count still takes precedence.
  cfg_.dfly_num_speculative_tokens = 5;
  if (cfg_.dfly_logit_correction_num_slots > 0) {
    cfg_.dfly_num_speculative_tokens = cfg_.dfly_logit_correction_num_slots;
  } else if (cfg_.dfly_block_size > 1) {
    cfg_.dfly_num_speculative_tokens = cfg_.dfly_block_size - 1;
  }
  if (const auto* sc = get_root_or_text("speculative_config"); sc && sc->is_obj()) {
    if (const auto* m = sc->get("method"); m && m->is_str()) cfg_.dfly_method = m->str();
    if (const auto* n = sc->get("num_speculative_tokens"); n && n->is_num()) {
      cfg_.dfly_num_speculative_tokens = static_cast<int32_t>(n->num());
    }
  }
  if (const auto* v = get_root_or_text("dfly_num_hidden_layers"); v && v->is_num()) {
    cfg_.dfly_num_hidden_layers = static_cast<int32_t>(v->num());
  }
  if (const auto* v = get_root_or_text("dfly_mask_token_id"); v && v->is_num()) {
    cfg_.dfly_mask_token_id = static_cast<int32_t>(v->num());
  }
  if (const auto* v = get_root_or_text("dfly_enable_hidden_correction"); v && v->is_bool()) {
    cfg_.dfly_enable_hidden_correction = v->boolean();
  }
  cfg_.dfly_target_kv_layers.clear();
  if (const auto* arr = get_root_or_text("dfly_target_kv_layers"); arr && arr->is_arr()) {
    for (const auto& elem : arr->arr()) {
      if (elem.is_num()) cfg_.dfly_target_kv_layers.push_back(static_cast<uint32_t>(elem.num()));
    }
  }
  cfg_.dfly_target_index_layers.clear();
  if (const auto* idxv = get_root_or_text("dfly_target_index_layer")) {
    if (idxv->is_arr()) {
      for (const auto& elem : idxv->arr()) {
        if (elem.is_num()) cfg_.dfly_target_index_layers.push_back(static_cast<uint32_t>(elem.num()));
      }
    } else if (idxv->is_num() && cfg_.dfly_num_hidden_layers > 0) {
      cfg_.dfly_target_index_layers.assign(static_cast<size_t>(cfg_.dfly_num_hidden_layers),
                                           static_cast<uint32_t>(idxv->num()));
    }
  }
  /* Parse native multimodal vision_config + special image/video token IDs + processor_config.json. */
  cfg_.has_vision = false;
  cfg_.vision_cfg = vision::Hy4VisionConfig{};
  if (const auto* vc = root.get("vision_config"); vc && vc->is_obj()) {
    cfg_.has_vision = true;
    auto& vcfg = cfg_.vision_cfg;
    vc->read_i32("hidden_size", vcfg.hidden_size);
    vc->read_i32("intermediate_size", vcfg.intermediate_size);
    vc->read_i32("num_hidden_layers", vcfg.num_hidden_layers);
    vc->read_i32("num_attention_heads", vcfg.num_attention_heads);
    vc->read_i32("num_channels", vcfg.num_channels);
    vc->read_i32("patch_size", vcfg.patch_size);
    vc->read_i32("spatial_merge_size", vcfg.spatial_merge_size);
    vc->read_i32("out_hidden_size", vcfg.out_hidden_size);
    vc->read_i32("perceive_intermediate_size", vcfg.perceive_intermediate_size);
    vc->read_i32("max_image_size", vcfg.max_image_size);
    vc->read_f32("rms_norm_eps", vcfg.rms_norm_eps);
    vc->read_bool("use_image_newline_token", vcfg.use_image_newline_token);
    vc->read_bool("use_2d_rope", vcfg.use_2d_rope);
    if (const auto* ce = vc->get("cat_extra_token")) {
      if (ce->is_bool()) vcfg.cat_extra_token = ce->boolean();
      else if (ce->is_num()) vcfg.cat_extra_token = (ce->num() != 0.0);
    }
    if (const auto* pt = vc->get("projector_type"); pt && pt->is_str()) {
      vcfg.projector_type = pt->str();
    }
    if (const auto* ha = vc->get("hidden_act"); ha && ha->is_str()) {
      vcfg.hidden_act = ha->str();
    }
    if (const auto* im = vc->get("interpolate_mode"); im && im->is_str()) {
      vcfg.interpolate_mode = im->str();
    }
    if (vcfg.out_hidden_size <= 0) vcfg.out_hidden_size = cfg_.hidden_size;

    if (root.get("image_start_token_id")) {
      root.read_i32("image_start_token_id", vcfg.image_start_token_id);
    } else {
      root.read_i32("vision_start_token_id", vcfg.image_start_token_id);
    }
    if (root.get("image_end_token_id")) {
      root.read_i32("image_end_token_id", vcfg.image_end_token_id);
    } else {
      root.read_i32("vision_end_token_id", vcfg.image_end_token_id);
    }
    root.read_i32("image_token_id", vcfg.image_token_id);
    root.read_i32("video_token_id", vcfg.video_token_id);

    /* Load preprocessor_config.json defaults first, then override per valid field from processor_config.json. */
    for (const char* proc_fn : {"preprocessor_config.json", "processor_config.json"}) {
      const std::filesystem::path pp = std::filesystem::path(model_dir) / proc_fn;
      std::ifstream pifs(pp);
      if (!pifs) continue;
      std::stringstream pss;
      pss << pifs.rdbuf();
      const std::string pstr = pss.str();
      JsonVal proot;
      MiniJsonParser pparser(pstr);
      if (!pparser.parse(proot) || !proot.is_obj()) continue;
      const JsonVal* ip = proot.get("image_processor");
      const JsonVal& pj = (ip && ip->is_obj()) ? *ip : proot;
      if (const auto* sz = pj.get("size"); sz && sz->is_obj()) {
        sz->read_i32("shortest_edge", vcfg.min_pixels);
        sz->read_i32("longest_edge", vcfg.max_pixels);
      }
      pj.read_i32("min_pixels", vcfg.min_pixels);
      pj.read_i32("max_pixels", vcfg.max_pixels);
      if (const auto* arr = pj.get("image_mean"); arr && arr->is_arr() && arr->arr().size() == 3) {
        if (arr->arr()[0].is_num() && arr->arr()[1].is_num() && arr->arr()[2].is_num()) {
          for (size_t i = 0; i < 3; ++i) vcfg.image_mean[i] = static_cast<float>(arr->arr()[i].num());
        }
      }
      if (const auto* arr = pj.get("image_std"); arr && arr->is_arr() && arr->arr().size() == 3) {
        if (arr->arr()[0].is_num() && arr->arr()[1].is_num() && arr->arr()[2].is_num()) {
          for (size_t i = 0; i < 3; ++i) vcfg.image_std[i] = static_cast<float>(arr->arr()[i].num());
        }
      }
    }

    std::string verr;
    if (!mrope_supported) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Disabling vision: unsupported MRoPE config (%s)\n", mrope_err.c_str());
      cfg_.has_vision = false;
    } else if (!vision::Hy4VisionEncoder::validate_config(vcfg, &verr)) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Disabling vision: invalid vision_config (%s)\n", verr.c_str());
      cfg_.has_vision = false;
    } else if (vcfg.out_hidden_size != cfg_.hidden_size) {
      std::fprintf(stderr,
                   "[Loom][Hy4Flash] Disabling vision: vision out_hidden_size (%d) != text hidden_size (%d)\n",
                   vcfg.out_hidden_size, cfg_.hidden_size);
      cfg_.has_vision = false;
    } else if (vcfg.image_start_token_id < 0 || vcfg.image_start_token_id >= cfg_.vocab_size ||
               vcfg.image_end_token_id < 0 || vcfg.image_end_token_id >= cfg_.vocab_size ||
               vcfg.image_token_id < 0 || vcfg.image_token_id >= cfg_.vocab_size) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Disabling vision: special image token IDs out of vocab range\n");
      cfg_.has_vision = false;
    }
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::init_engram_hasher() {
  if (cfg_.engram_layer_ids.empty()) return LOOM_OK;
  const void* lut_ptr = nullptr;
  size_t lut_len = 0;
  for (uint32_t lid : cfg_.engram_layer_ids) {
    const uint32_t l0 = lid - 1;
    if (l0 >= active_num_layers_) continue;
    const std::string tname = "model.layers." + std::to_string(l0) + ".engram_layer.lookup_table";
    const auto* meta = loader_.find_tensor(tname);
    const void* ptr = loader_.tensor_mmap_ptr(tname);
    if (meta && ptr && meta->dtype == blocks::SafetensorDType::kI32) {
      lut_ptr = ptr;
      lut_len = static_cast<size_t>(meta->nbytes / sizeof(int32_t));
      break;
    }
  }
  if (!lut_ptr) {
    /* e.g. --max-layers 1 skips all Engram layers cleanly. */
    return LOOM_OK;
  }
  if (!engram_hasher_.init(static_cast<const int32_t*>(lut_ptr), lut_len,
                           cfg_.vocab_size, cfg_.engram_pad_id,
                           cfg_.engram_max_ngram_size, cfg_.engram_n_head_per_ngram,
                           cfg_.engram_seed, cfg_.engram_layer_ids, cfg_.engram_layer_primes)) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Failed to initialize EngramHasher\n");
    return LOOM_ERR_IO;
  }
  return LOOM_OK;
}


std::unique_ptr<ILoomModel> create_hy4_flash_model() {
  return std::make_unique<Hy4FlashModel>();
}

}  // namespace loom
