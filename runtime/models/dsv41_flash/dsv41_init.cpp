#include "models/dsv41_flash/dsv41_internal.hpp"
#include "engram/engram_token_map.hpp"
#include "memory/cache_paths.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace loom {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t f32_to_bf16_host(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

bool read_tensor_bytes(const blocks::SafetensorsLoader& loader,
                       const blocks::TensorMeta& meta,
                       std::vector<uint8_t>& out) {
  out.resize(static_cast<size_t>(meta.nbytes));
  if (meta.nbytes == 0) return true;
  if (const void* p = loader.tensor_mmap_ptr(meta.name)) {
    std::memcpy(out.data(), p, static_cast<size_t>(meta.nbytes));
    return true;
  }
  const pal::FileHandle fd = loader.shard_fd(meta.shard_id);
  if (pal::is_valid_file(fd)) {
    return pal::pread_exact(fd, out.data(), static_cast<size_t>(meta.nbytes), meta.file_offset);
  }
  return false;
}

}  // namespace

Dsv41FlashModel::~Dsv41FlashModel() {
  drain_pending_dualbus_dma();
  drain_pending_la();
  drain_pending_promote();
  if (la_launches_ > 0 && (profile_enabled_ || la_stats_enabled_)) {
    std::fprintf(stderr,
                 "[Loom][DSV4.1][1LA] Attention-Window Prefetch (K=%d): %llu/%llu hits (%.1f%% precision, L1-promoted=%llu | "
                 "slot0=%llu/%llu %.1f%%, slot1=%llu/%llu %.1f%%, slot2=%llu/%llu %.1f%%)\n",
                 la_max_k_,
                 static_cast<unsigned long long>(la_hits_),
                 static_cast<unsigned long long>(la_launches_),
                 100.0 * static_cast<double>(la_hits_) / static_cast<double>(la_launches_),
                 static_cast<unsigned long long>(la_l1_promotes_),
                 static_cast<unsigned long long>(la_slot_hits_[0]),
                 static_cast<unsigned long long>(la_slot_launches_[0]),
                 la_slot_launches_[0] ? (100.0 * static_cast<double>(la_slot_hits_[0]) / static_cast<double>(la_slot_launches_[0])) : 0.0,
                 static_cast<unsigned long long>(la_slot_hits_[1]),
                 static_cast<unsigned long long>(la_slot_launches_[1]),
                 la_slot_launches_[1] ? (100.0 * static_cast<double>(la_slot_hits_[1]) / static_cast<double>(la_slot_launches_[1])) : 0.0,
                 static_cast<unsigned long long>(la_slot_hits_[2]),
                 static_cast<unsigned long long>(la_slot_launches_[2]),
                 la_slot_launches_[2] ? (100.0 * static_cast<double>(la_slot_hits_[2]) / static_cast<double>(la_slot_launches_[2])) : 0.0);
  }
  if (hotset_.enabled() && hotset_.dirty()) {
    if (hotset_.save()) {
      std::fprintf(stderr, "[Loom][DSV4.1][HotSet] Saved %s (tokens=%llu, active=%u)\n",
                   hotset_.path().c_str(),
                   static_cast<unsigned long long>(hotset_.total_tokens()),
                   hotset_.active_experts());
    }
  }
  if (!expert_profile_path_.empty() && expert_cache_.used_slots() > 0) {
    if (expert_cache_.save_hotness_profile(expert_profile_path_)) {
      std::fprintf(stderr, "[Loom][DSV4.1][Shuttle] Saved hotness profile to %s\n",
                   expert_profile_path_.c_str());
    }
  }
  if (shuttle_.stats().expert_l3_prefetches > 0) {
    const auto& st = shuttle_.stats();
    const double prec = 100.0 * static_cast<double>(st.expert_l3_prefetch_hits) /
                        static_cast<double>(st.expert_l3_prefetches);
    std::fprintf(stderr,
                 "[Loom][DSV4.1][Shuttle] L3 pageins=%llu | L3 prefetch=%llu/%llu (%.1f%% precision) | "
                 "L2 hits=%llu | shadow_rescues=%llu\n",
                 static_cast<unsigned long long>(st.expert_l3_pageins),
                 static_cast<unsigned long long>(st.expert_l3_prefetch_hits),
                 static_cast<unsigned long long>(st.expert_l3_prefetches),
                 prec,
                 static_cast<unsigned long long>(st.expert_l2_hits),
                 static_cast<unsigned long long>(st.expert_shadow_rescues));
  }
  drain_pending_promote();
  if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
  if (aux_stream_) loom_cuda_stream_sync(aux_stream_);
  if (copy_stream_) loom_cuda_stream_sync(copy_stream_);
  engram_rt_.shutdown();
  seqs_.clear();
  prefix_blocks_.clear();
  prefix_cache_used_bytes_ = 0;
  expert_cache_.reset();
  shuttle_.reset();
  if (h_embed_bf16_) {
    if (h_embed_pinned_) loom_cuda_host_unregister(h_embed_bf16_);
    pal::free_hugepages_2mb(h_embed_bf16_, static_cast<size_t>(h_embed_alloc_bytes_));
    h_embed_bf16_ = nullptr;
    h_embed_alloc_bytes_ = 0;
    h_embed_pinned_ = false;
  }
  if (ev_compute_before_promote_) {
    loom_cuda_event_destroy(ev_compute_before_promote_);
    ev_compute_before_promote_ = nullptr;
  }
  if (ev_promote_done_) {
    loom_cuda_event_destroy(ev_promote_done_);
    ev_promote_done_ = nullptr;
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_graph_fork_[i]) {
      loom_cuda_event_destroy(ev_graph_fork_[i]);
      ev_graph_fork_[i] = nullptr;
    }
    if (ev_graph_join_[i]) {
      loom_cuda_event_destroy(ev_graph_join_[i]);
      ev_graph_join_[i] = nullptr;
    }
  }
  for (int i = 0; i < kDualBusDmaRingSlots; ++i) {
    if (ev_dualbus_dma_done_[i]) {
      loom_cuda_event_destroy(ev_dualbus_dma_done_[i]);
      ev_dualbus_dma_done_[i] = nullptr;
    }
  }
  for (int i = 0; i < kL2SplitSlots; ++i) {
    if (ev_l2_copy_done_[i]) {
      loom_cuda_event_destroy(ev_l2_copy_done_[i]);
      ev_l2_copy_done_[i] = nullptr;
    }
    if (ev_l2_compute_done_[i]) {
      loom_cuda_event_destroy(ev_l2_compute_done_[i]);
      ev_l2_compute_done_[i] = nullptr;
    }
    d_l2_split_buf_[i].reset();
  }
  if (copy_stream_) {
    loom_cuda_stream_destroy(copy_stream_);
    copy_stream_ = nullptr;
  }
  if (aux_stream_) {
    loom_cuda_stream_destroy(aux_stream_);
    aux_stream_ = nullptr;
  }
  if (compute_stream_) {
    loom_cuda_stream_destroy(compute_stream_);
    compute_stream_ = nullptr;
  }
}

uint64_t Dsv41FlashModel::host_pinned_bytes() const {
  return (h_embed_pinned_ ? h_embed_alloc_bytes_ : 0ULL) +
         loader_.expert_slab_pinned_bytes() +
         shuttle_.expert_l2_pinned_bytes();
}

void Dsv41FlashModel::fill_telemetry(LoomTelemetrySnapshot& out) const {
  out.host_pinned_bytes = host_pinned_bytes();
  out.vram_used_bytes = vram_used_bytes_;
  out.gpu_expert_hits = total_l1_hits_;
  out.gpu_expert_misses = total_l2_hits_ + total_l3_misses_;
  const uint64_t tot = out.gpu_expert_hits + out.gpu_expert_misses;
  out.gpu_expert_hit_rate = (tot > 0) ? (static_cast<double>(out.gpu_expert_hits) / static_cast<double>(tot)) : 0.0;
  out.gpu_expert_cache_slots = expert_cache_.capacity_slots();
  out.gpu_expert_cache_used = expert_cache_.used_slots();
  out.engram_prefetch_ready_rate = engram_rt_.prefetch_ready_rate();
  out.engram_prefetch_wait_us = engram_rt_.avg_wait_us();
  const auto& hvs = shuttle_.stats();
  const uint64_t l2_tot = hvs.expert_l2_hits + hvs.expert_l3_pageins;
  out.l3_prefetch_hit_rate =
      (l2_tot > 0) ? (static_cast<double>(hvs.expert_l2_hits) / static_cast<double>(l2_tot)) : 1.0;
  out.hisparse_kv_hit_rate = 1.0; /* 890 B/tok packed NVFP4+MXFP4 KV is 100% GPU VRAM resident */
  out.measured_imc_gbps = shuttle_.hw().bw_l2_cpu_gbps;
  if (total_decode_steps_ > 0) {
    out.avg_draft_accept_len =
        static_cast<double>(total_spec_accepted_tokens_) / static_cast<double>(total_decode_steps_);
  }
  out.prefix_cache_hits = prefix_cache_hits_;
  out.prefix_cache_misses = prefix_cache_misses_;
  out.prefix_cache_tokens_saved = prefix_cache_tokens_saved_;
  out.prefix_cache_bytes_used = prefix_cache_used_bytes_;
  out.host_kv_used_bytes = prefix_cache_used_bytes_;
  out.hotset_preloaded_l1 = hotset_preloaded_l1_;
  out.hotset_preloaded_l2 = hotset_preloaded_l2_;
  out.hotset_tokens_observed = hotset_.total_tokens();
}

LoomStatus Dsv41FlashModel::parse_config_json(const std::string& config_path) {
  std::ifstream ifs(config_path, std::ios::binary);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "[Loom][DSV4.1] Cannot open config.json: %s\n", config_path.c_str());
    return LOOM_ERR_IO;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();

  runtime::JsonVal root;
  runtime::MiniJsonParser parser(text);
  if (!parser.parse(root) || !root.is_obj()) {
    std::fprintf(stderr, "[Loom][DSV4.1] Failed to parse config.json\n");
    return LOOM_ERR_IO;
  }

  auto get_u32 = [](const runtime::JsonVal& obj, const char* k, uint32_t& dst) {
    if (const auto* v = obj.get(k); v && v->is_num()) dst = static_cast<uint32_t>(v->num());
  };
  auto get_i32 = [](const runtime::JsonVal& obj, const char* k, int32_t& dst) {
    if (const auto* v = obj.get(k); v && v->is_num()) dst = static_cast<int32_t>(v->num());
  };
  auto get_i64 = [](const runtime::JsonVal& obj, const char* k, int64_t& dst) {
    if (const auto* v = obj.get(k); v && v->is_num()) dst = static_cast<int64_t>(v->num());
  };
  auto get_f32 = [](const runtime::JsonVal& obj, const char* k, float& dst) {
    if (const auto* v = obj.get(k); v && v->is_num()) dst = static_cast<float>(v->num());
  };
  auto get_u32_vec = [](const runtime::JsonVal& obj, const char* k, std::vector<uint32_t>& dst) {
    if (const auto* v = obj.get(k); v && v->is_arr()) {
      dst.clear();
      for (const auto& elem : v->arr()) {
        if (elem.is_num()) dst.push_back(static_cast<uint32_t>(elem.num()));
      }
    }
  };
  auto get_i64_vec = [](const runtime::JsonVal& obj, const char* k, std::vector<int64_t>& dst) {
    if (const auto* v = obj.get(k); v && v->is_arr()) {
      dst.clear();
      for (const auto& elem : v->arr()) {
        if (elem.is_num()) dst.push_back(static_cast<int64_t>(elem.num()));
      }
    }
  };

  get_i32(root, "bos_token_id", cfg_.bos_token_id);
  get_i32(root, "eos_token_id", cfg_.eos_token_id);
  get_i32(root, "pad_token_id", cfg_.pad_token_id);

  const runtime::JsonVal& tc = (root.get("text_config") && root.get("text_config")->is_obj())
                                   ? *root.get("text_config")
                                   : root;
  get_u32(tc, "vocab_size", cfg_.vocab_size);
  get_u32(tc, "hidden_size", cfg_.hidden_size);
  get_u32(tc, "moe_intermediate_size", cfg_.moe_intermediate_size);
  get_u32(tc, "num_hidden_layers", cfg_.num_hidden_layers);
  get_u32(tc, "num_nextn_predict_layers", cfg_.num_nextn_predict_layers);
  get_u32(tc, "num_attention_heads", cfg_.num_attention_heads);
  get_u32(tc, "head_dim", cfg_.head_dim);
  get_u32(tc, "qk_rope_head_dim", cfg_.qk_rope_head_dim);
  get_u32(tc, "q_lora_rank", cfg_.q_lora_rank);
  get_u32(tc, "o_lora_rank", cfg_.o_lora_rank);
  get_u32(tc, "o_groups", cfg_.o_groups);
  get_f32(tc, "rms_norm_eps", cfg_.rms_norm_eps);
  get_u32(tc, "max_position_embeddings", cfg_.max_position_embeddings);
  get_f32(tc, "rope_theta", cfg_.rope_theta);
  get_f32(tc, "compress_rope_theta", cfg_.compress_rope_theta);
  if (const auto* rs = tc.get("rope_scaling"); rs && rs->is_obj()) {
    get_f32(*rs, "factor", cfg_.rope_factor);
    get_f32(*rs, "beta_fast", cfg_.beta_fast);
    get_f32(*rs, "beta_slow", cfg_.beta_slow);
    get_u32(*rs, "original_max_position_embeddings", cfg_.original_max_position_embeddings);
  }
  get_u32(tc, "n_routed_experts", cfg_.n_routed_experts);
  get_u32(tc, "n_shared_experts", cfg_.n_shared_experts);
  get_u32(tc, "num_experts_per_tok", cfg_.num_experts_per_tok);
  get_f32(tc, "routed_scaling_factor", cfg_.routed_scaling_factor);
  get_f32(tc, "swiglu_limit", cfg_.swiglu_limit);
  if (const auto* ntp = tc.get("norm_topk_prob"); ntp && ntp->is_bool()) cfg_.norm_topk_prob = ntp->boolean();

  get_u32(tc, "sliding_window", cfg_.sliding_window);
  get_u32_vec(tc, "compress_ratios", cfg_.compress_ratios);
  get_u32_vec(tc, "kv_source_layer_ids", cfg_.kv_source_layer_ids);
  get_u32_vec(tc, "index_source_layer_ids", cfg_.index_source_layer_ids);
  get_u32(tc, "index_n_heads", cfg_.index_n_heads);
  get_u32(tc, "index_head_dim", cfg_.index_head_dim);
  get_u32(tc, "index_topk", cfg_.index_topk);
  get_i32(tc, "candidate_source_layer_id", cfg_.candidate_source_layer_id);
  get_u32(tc, "candidate_topk_blocks", cfg_.candidate_topk_blocks);
  get_u32(tc, "candidate_block_size", cfg_.candidate_block_size);

  get_u32(tc, "hc_mult", cfg_.hc_mult);
  get_u32(tc, "hc_sinkhorn_iters", cfg_.hc_sinkhorn_iters);
  get_f32(tc, "hc_eps", cfg_.hc_eps);

  get_u32_vec(tc, "engram_layer_ids", cfg_.engram_layer_ids);
  get_i64_vec(tc, "engram_num_embeddings", cfg_.engram_num_embeddings);
  get_u32(tc, "engram_max_ngram_size", cfg_.engram_max_ngram_size);
  get_i64(tc, "engram_vocab_size", cfg_.engram_vocab_size);
  get_u32(tc, "engram_n_heads", cfg_.engram_n_heads);
  get_u32(tc, "engram_head_dim", cfg_.engram_head_dim);
  get_i32(tc, "engram_pad_token_id", cfg_.engram_pad_token_id);
  get_i64(tc, "engram_compressed_vocab_size", cfg_.engram_compressed_vocab_size);

  if (const auto* dv = tc.get("dspark_block_size"); dv != nullptr) {
    if (!dv->is_num()) {
      std::fprintf(stderr, "[Loom][DSV4.1] ERROR: dspark_block_size must be a JSON integer in [1, 8]\n");
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    const double raw = dv->num();
    if (!std::isfinite(raw) || std::floor(raw) != raw || raw < 1.0 || raw > 8.0) {
      std::fprintf(stderr,
                   "[Loom][DSV4.1] ERROR: unsupported dspark_block_size=%g (must be an integer in [1, 8])\n",
                   raw);
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    cfg_.dspark_block_size = static_cast<uint32_t>(raw);
  }
  if (cfg_.dspark_block_size < 1u || cfg_.dspark_block_size > 8u) {
    std::fprintf(stderr,
                 "[Loom][DSV4.1] ERROR: unsupported dspark_block_size=%u (must be in [1, 8])\n",
                 cfg_.dspark_block_size);
    return LOOM_ERR_UNSUPPORTED_MODEL;
  }
  get_i32(tc, "dspark_noise_token_id", cfg_.dspark_noise_token_id);
  get_u32_vec(tc, "dspark_target_layer_ids", cfg_.dspark_target_layer_ids);
  get_u32(tc, "dspark_markov_rank", cfg_.dspark_markov_rank);
  get_u32(tc, "dspark_n_routed_experts", cfg_.dspark_n_routed_experts);
  get_u32(tc, "dspark_num_experts_per_tok", cfg_.dspark_num_experts_per_tok);

  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::upload_bf16_buf(const std::string& name, DevBuf& out, bool required) {
  const auto* meta = loader_.find_tensor(name);
  if (!meta) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][DSV4.1] Missing required BF16 tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  std::vector<uint8_t> raw;
  if (!read_tensor_bytes(loader_, *meta, raw)) return LOOM_ERR_IO;

  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    if (!out.upload(raw.data(), raw.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    return LOOM_OK;
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    const size_t n = raw.size() / 4;
    std::vector<uint16_t> bf(n);
    const auto* f = reinterpret_cast<const float*>(raw.data());
    for (size_t i = 0; i < n; ++i) bf[i] = f32_to_bf16_host(f[i]);
    if (!out.upload(bf.data(), n * 2, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    return LOOM_OK;
  }
  std::fprintf(stderr, "[Loom][DSV4.1] Unexpected dtype %s for BF16 tensor %s\n",
               blocks::safetensor_dtype_name(meta->dtype), name.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

LoomStatus Dsv41FlashModel::upload_f32_buf(const std::string& name, DevBuf& out, bool required) {
  const auto* meta = loader_.find_tensor(name);
  if (!meta) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][DSV4.1] Missing required F32 tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  std::vector<uint8_t> raw;
  if (!read_tensor_bytes(loader_, *meta, raw)) return LOOM_ERR_IO;

  if (meta->dtype == blocks::SafetensorDType::kF32) {
    if (!out.upload(raw.data(), raw.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    return LOOM_OK;
  }
  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    const size_t n = raw.size() / 2;
    std::vector<float> fp(n);
    const auto* b = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) fp[i] = bf16_to_f32_host(b[i]);
    if (!out.upload(fp.data(), n * 4, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    return LOOM_OK;
  }
  std::fprintf(stderr, "[Loom][DSV4.1] Unexpected dtype %s for F32 tensor %s\n",
               blocks::safetensor_dtype_name(meta->dtype), name.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

LoomStatus Dsv41FlashModel::upload_linear_mat(const std::string& prefix, Dsv41LinearMat& out, bool required) {
  out.reset();
  const auto* wm = loader_.find_tensor(prefix + ".weight");
  if (!wm) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][DSV4.1] Missing linear weight: %s.weight\n", prefix.c_str());
    return LOOM_ERR_IO;
  }
  if (wm->shape.size() != 2) return LOOM_ERR_IO;
  out.rows = static_cast<int32_t>(wm->shape[0]);
  out.cols = static_cast<int32_t>(wm->shape[1]);

  std::vector<uint8_t> wraw;
  if (!read_tensor_bytes(loader_, *wm, wraw)) return LOOM_ERR_IO;

  if (wm->dtype == blocks::SafetensorDType::kF8_E4M3) {
    const auto* sm = loader_.find_tensor(prefix + ".scale");
    if (!sm) sm = loader_.find_tensor(prefix + ".weight_scale_inv");
    if (!sm || sm->dtype != blocks::SafetensorDType::kF8_E8M0) {
      std::fprintf(stderr, "[Loom][DSV4.1] Missing/invalid F8_E8M0 scale for %s\n", prefix.c_str());
      return LOOM_ERR_IO;
    }
    std::vector<uint8_t> sraw;
    if (!read_tensor_bytes(loader_, *sm, sraw)) return LOOM_ERR_IO;
    out.is_fp8 = true;
    if (!out.weight.upload(wraw.data(), wraw.size(), &vram_used_bytes_) ||
        !out.scale.upload(sraw.data(), sraw.size(), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  }

  if (wm->dtype == blocks::SafetensorDType::kBF16) {
    out.is_fp8 = false;
    if (!out.weight.upload(wraw.data(), wraw.size(), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  }
  std::fprintf(stderr, "[Loom][DSV4.1] Unsupported linear weight dtype %s for %s\n",
               blocks::safetensor_dtype_name(wm->dtype), prefix.c_str());
  return LOOM_ERR_UNSUPPORTED_MODEL;
}

LoomStatus Dsv41FlashModel::load_layer_weights(uint32_t layer_id, const std::string& prefix, Dsv41LayerGpu& dst) {
  const bool is_mtp = (layer_id >= active_num_layers_);
  dst.layer_id = layer_id;
  dst.compress_ratio = is_mtp ? 0u : cfg_.compress_ratio_for(layer_id);
  dst.num_routed_experts = is_mtp ? cfg_.dspark_n_routed_experts : cfg_.n_routed_experts;
  dst.num_experts_per_tok = is_mtp ? cfg_.dspark_num_experts_per_tok : cfg_.num_experts_per_tok;
  dst.cache_layer_id = layer_id;

  LoomStatus st = LOOM_OK;
  if ((st = upload_bf16_buf(prefix + ".attn_norm.weight", dst.attn_norm)) != LOOM_OK) return st;
  if ((st = upload_bf16_buf(prefix + ".ffn_norm.weight", dst.ffn_norm)) != LOOM_OK) return st;

  if ((st = upload_f32_buf(prefix + ".hc_attn_fn", dst.hc_attn_fn)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(prefix + ".hc_attn_base", dst.hc_attn_base)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(prefix + ".hc_attn_scale", dst.hc_attn_scale)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(prefix + ".hc_ffn_fn", dst.hc_ffn_fn)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(prefix + ".hc_ffn_base", dst.hc_ffn_base)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(prefix + ".hc_ffn_scale", dst.hc_ffn_scale)) != LOOM_OK) return st;

  const std::string ap = prefix + ".attn";
  if ((st = upload_f32_buf(ap + ".attn_sink", dst.attn_sink)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(ap + ".wq_a", dst.wq_a)) != LOOM_OK) return st;
  if ((st = upload_bf16_buf(ap + ".q_norm.weight", dst.q_norm)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(ap + ".wq_b", dst.wq_b)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(ap + ".wkv", dst.wkv)) != LOOM_OK) return st;
  if ((st = upload_bf16_buf(ap + ".kv_norm.weight", dst.kv_norm)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(ap + ".wo_a", dst.wo_a)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(ap + ".wo_b", dst.wo_b)) != LOOM_OK) return st;

  if (!is_mtp && cfg_.is_kv_source(layer_id)) {
    dst.compressor.present = true;
    dst.compressor.ratio = dst.compress_ratio;
    const std::string cp = ap + ".compressor";
    if ((st = upload_bf16_buf(cp + ".norm.weight", dst.compressor.norm_w)) != LOOM_OK) return st;
    if (dst.compress_ratio > 1) {
      if ((st = upload_f32_buf(cp + ".wkv.weight", dst.compressor.wkv_f32)) != LOOM_OK) return st;
      if ((st = upload_f32_buf(cp + ".wgate.weight", dst.compressor.wgate_f32)) != LOOM_OK) return st;
    } else {
      if ((st = upload_bf16_buf(cp + ".wkv.weight", dst.compressor.wkv_bf16)) != LOOM_OK) return st;
    }
  }

  if (!is_mtp && cfg_.is_index_source(layer_id)) {
    dst.indexer.present = true;
    dst.indexer.owns_k = cfg_.is_kv_source(layer_id);
    dst.indexer.is_candidate_source =
        (cfg_.candidate_source_layer_id >= 0 && static_cast<uint32_t>(cfg_.candidate_source_layer_id) == layer_id);
    dst.indexer.uses_candidates =
        (cfg_.candidate_source_layer_id >= 0 && static_cast<uint32_t>(cfg_.candidate_source_layer_id) < layer_id);
    const std::string ip = ap + ".indexer";
    if ((st = upload_linear_mat(ip + ".wq_b", dst.indexer.wq_b)) != LOOM_OK) return st;
    if ((st = upload_bf16_buf(ip + ".weights_proj.weight", dst.indexer.weights_proj_bf16)) != LOOM_OK) return st;
    if (dst.indexer.owns_k) {
      if ((st = upload_bf16_buf(ip + ".wk.weight", dst.indexer.wk_bf16)) != LOOM_OK) return st;
      if ((st = upload_bf16_buf(ip + ".k_norm.weight", dst.indexer.k_norm_bf16)) != LOOM_OK) return st;
    }
  }

  const std::string fp = prefix + ".ffn";
  if ((st = upload_bf16_buf(fp + ".gate.weight", dst.gate_weight)) != LOOM_OK) return st;
  if ((st = upload_f32_buf(fp + ".gate.bias", dst.gate_bias)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(fp + ".shared_experts.w1", dst.shared_w1)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(fp + ".shared_experts.w3", dst.shared_w3)) != LOOM_OK) return st;
  if ((st = upload_linear_mat(fp + ".shared_experts.w2", dst.shared_w2)) != LOOM_OK) return st;

  /* Optional Engram layer weights (layers 1 and 14) */
  if (!is_mtp) {
    const auto* ev = loader_.find_engram_layer(layer_id);
    const auto* wkv_meta = loader_.find_tensor(prefix + ".engram.wkv.weight");
    if (ev && wkv_meta) {
      dst.engram.present = true;
      dst.engram.layer_id = layer_id;
      dst.engram.host_view = *ev;
      if ((st = upload_linear_mat(prefix + ".engram.wkv", dst.engram.wkv)) != LOOM_OK) return st;
      /* Pre-multiply q_weight * k_weight in FP32 [4, 5120] (matches inference_model.py line 356!) */
      const auto* qm = loader_.find_tensor(prefix + ".engram.q_weight");
      const auto* km = loader_.find_tensor(prefix + ".engram.k_weight");
      if (!qm || !km) return LOOM_ERR_IO;
      std::vector<uint8_t> qraw, kraw;
      if (!read_tensor_bytes(loader_, *qm, qraw) || !read_tensor_bytes(loader_, *km, kraw)) return LOOM_ERR_IO;
      const size_t ne = static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size;
      std::vector<float> qkw(ne);
      for (size_t i = 0; i < ne; ++i) {
        const float qv = (qm->dtype == blocks::SafetensorDType::kF32)
                             ? reinterpret_cast<const float*>(qraw.data())[i]
                             : bf16_to_f32_host(reinterpret_cast<const uint16_t*>(qraw.data())[i]);
        const float kv = (km->dtype == blocks::SafetensorDType::kF32)
                             ? reinterpret_cast<const float*>(kraw.data())[i]
                             : bf16_to_f32_host(reinterpret_cast<const uint16_t*>(kraw.data())[i]);
        qkw[i] = qv * kv;
      }
      if (!dst.engram.qk_weight_f32.upload(qkw.data(), ne * 4, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    }
  }
  return LOOM_OK;
}

void Dsv41FlashModel::invalidate_seq_graphs(Dsv41SequenceState& seq) {
  for (int m = 0; m < 4; ++m) {
    for (int t = 0; t < 9; ++t) {
      seq.backbone_graphs[m][t].clear();
    }
  }
  seq.mtp_layer_graphs.clear();
  seq.mtp_tail_graph.reset();
}

void Dsv41FlashModel::invalidate_all_graphs() {
  for (auto& kv : seqs_) {
    if (kv.second) invalidate_seq_graphs(*kv.second);
  }
}

LoomStatus Dsv41FlashModel::init_rope_tables(int32_t max_pos) {
  const int32_t dim = static_cast<int32_t>(cfg_.qk_rope_head_dim);
  const int32_t half = dim / 2;

  auto build_table = [&](float base, uint32_t orig_len, DevBuf& out_cos, DevBuf& out_sin) -> LoomStatus {
    std::vector<double> freqs(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
      freqs[static_cast<size_t>(i)] =
          1.0 / std::pow(static_cast<double>(base), static_cast<double>(2 * i) / static_cast<double>(dim));
    }
    if (orig_len > 0) {
      constexpr double kTwoPi = 6.28318530717958647692;
      auto corr_dim = [&](float rot) -> double {
        return static_cast<double>(dim) * std::log(static_cast<double>(orig_len) / (rot * kTwoPi)) /
               (2.0 * std::log(static_cast<double>(base)));
      };
      const int32_t low = std::max<int32_t>(0, static_cast<int32_t>(std::floor(corr_dim(cfg_.beta_fast))));
      const int32_t high = std::min<int32_t>(dim - 1, static_cast<int32_t>(std::ceil(corr_dim(cfg_.beta_slow))));
      const double denom = std::max(static_cast<double>(high - low), 1e-3);
      for (int32_t i = 0; i < half; ++i) {
        const double ramp = std::clamp((static_cast<double>(i) - static_cast<double>(low)) / denom, 0.0, 1.0);
        const double smooth = 1.0 - ramp;
        const double f = freqs[static_cast<size_t>(i)];
        freqs[static_cast<size_t>(i)] = (f / static_cast<double>(cfg_.rope_factor)) * (1.0 - smooth) + f * smooth;
      }
    }
    std::vector<float> cos_t(static_cast<size_t>(max_pos) * static_cast<size_t>(half));
    std::vector<float> sin_t(static_cast<size_t>(max_pos) * static_cast<size_t>(half));
    for (int32_t p = 0; p < max_pos; ++p) {
      const size_t row_off = static_cast<size_t>(p) * static_cast<size_t>(half);
      const double pd = static_cast<double>(p);
      for (int32_t i = 0; i < half; ++i) {
        const double ang = pd * freqs[static_cast<size_t>(i)];
        cos_t[row_off + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
        sin_t[row_off + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
      }
    }
    /* Free previous RoPE buffers before uploading new size to avoid 2x transient VRAM peak (512 MiB -> 1 GiB at 1M!).
     * Reset rope_max_pos_ first so any OOM leaves metadata consistent instead of stale >0 with null GPU pointers! */
    rope_max_pos_ = 0;
    out_cos.reset();
    out_sin.reset();
    if (!out_cos.upload(cos_t.data(), cos_t.size() * sizeof(float), &vram_used_bytes_) ||
        !out_sin.upload(sin_t.data(), sin_t.size() * sizeof(float), &vram_used_bytes_)) {
      out_cos.reset();
      out_sin.reset();
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  };

  LoomStatus st = build_table(cfg_.rope_theta, 0u, rope_swa_cos_, rope_swa_sin_);
  if (st != LOOM_OK) return st;
  st = build_table(cfg_.compress_rope_theta, cfg_.original_max_position_embeddings, rope_comp_cos_, rope_comp_sin_);
  if (st != LOOM_OK) return st;
  rope_max_pos_ = max_pos;
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::ensure_rope_tables(int32_t needed_pos) {
  if (needed_pos <= rope_max_pos_) return LOOM_OK;
  const int32_t hard_cap = max_seq_len_ + 64;
  if (needed_pos > hard_cap) return LOOM_ERR_INVALID_ARG;
  const int32_t grown = (rope_max_pos_ >= 131072)
                            ? (rope_max_pos_ + 131072)
                            : std::max<int32_t>(16384, rope_max_pos_ * 2);
  const int32_t next_pos = std::min<int32_t>(hard_cap, std::max<int32_t>(needed_pos + 64, grown));

  drain_pending_dualbus_dma();
  drain_pending_la();
  drain_pending_promote();
  if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
  invalidate_all_graphs();

  const size_t half = static_cast<size_t>(cfg_.qk_rope_head_dim / 2);
  const uint64_t new_bytes = 4ULL * static_cast<uint64_t>(next_pos) * half * sizeof(float);
  const uint64_t old_bytes = rope_swa_cos_.bytes + rope_swa_sin_.bytes + rope_comp_cos_.bytes + rope_comp_sin_.bytes;
  if (new_bytes > old_bytes && expert_cache_.capacity_slots() > 0) {
    shuttle_.ensure_l1_capacity(new_bytes - old_bytes, memory::ObjectClass::kScratch,
                                expert_cache_, compute_stream_, &vram_used_bytes_);
  }
  return init_rope_tables(next_pos);
}

LoomStatus Dsv41FlashModel::ensure_workspace(int32_t max_tokens, int32_t max_comp_len) {
  const int32_t want_t = std::max(max_tokens, std::max<int32_t>(ws_max_tokens_, 8));
  const int32_t req_idx_t = std::max<int32_t>(max_tokens, 8);
  const int32_t want_c = std::max(max_comp_len, std::max<int32_t>(ws_max_comp_len_, 1024));
  const bool need_tok_grow = (want_t > ws_max_tokens_);
  const bool need_idx_realloc =
      !d_idx_scores_.ptr || !d_idx_cand_mask_.ptr ||
      (want_c > ws_max_comp_len_) || (req_idx_t > ws_idx_tokens_) ||
      (d_idx_scores_.bytes < static_cast<size_t>(req_idx_t) * static_cast<size_t>(want_c) * 4ULL);
  if (!need_tok_grow && !need_idx_realloc) return LOOM_OK;

  /* Invalidate all captured CUDA graphs before reallocating any workspace buffer (prevents ABA pointer-reuse UAF!). */
  if (ws_max_tokens_ > 0 || ws_max_comp_len_ > 0) {
    if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
    invalidate_all_graphs();
  }

  if (need_tok_grow) {
    const size_t T = static_cast<size_t>(want_t);
    const size_t D = cfg_.hidden_size;
    const size_t HC = cfg_.hc_mult;
    const size_t I = cfg_.moe_intermediate_size;
    const size_t K_top = cfg_.num_experts_per_tok;
    const size_t max_act_k = std::max<size_t>({D, static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim,
                                               static_cast<size_t>(cfg_.o_groups) * cfg_.o_lora_rank,
                                               static_cast<size_t>(cfg_.engram_num_hash_cols()) * cfg_.engram_head_dim});
    const size_t logits_rows = std::max<size_t>(cfg_.dspark_block_size + 1, 8u);
    const size_t want_logits_bytes = logits_rows * cfg_.vocab_size * sizeof(float);
    if (expert_cache_.capacity_slots() > 0 && want_t > 32) {
      drain_pending_dualbus_dma();
      drain_pending_la();
      drain_pending_promote();
      if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
      const uint64_t delta_t =
          (want_t > ws_max_tokens_) ? static_cast<uint64_t>(want_t - ws_max_tokens_) : 0ULL;
      const uint64_t est_ws = delta_t * 640ULL * 1024ULL +
                              (d_logits_f32_.bytes < want_logits_bytes ? want_logits_bytes : 0ULL);
      shuttle_.ensure_l1_capacity(est_ws, memory::ObjectClass::kScratch,
                                  expert_cache_, compute_stream_, &vram_used_bytes_);
    }
    auto alloc = [&](DevBuf& b, size_t bytes) -> bool {
      return b.alloc(bytes, &vram_used_bytes_);
    };
    if (!alloc(d_h_hc_, T * HC * D * 2) ||
        !alloc(d_h_hc_tmp_, T * HC * D * 2) ||
        !alloc(d_sub_in_, T * D * 2) ||
        !alloc(d_sub_norm_, T * D * 2) ||
        !alloc(d_sub_out_, T * D * 2) ||
        !alloc(d_hc_mixes_, T * (2 + HC) * HC * 4) ||
        !alloc(d_hc_pre_, T * HC * 4) ||
        !alloc(d_hc_pre_next_, T * HC * 4) ||
        !alloc(d_hc_post_, T * HC * 4) ||
        !alloc(d_hc_comb_, T * HC * HC * 4) ||
        !alloc(d_act_fp8_, T * max_act_k) ||
        !alloc(d_act_ue8m0_, T * (max_act_k / 32)) ||
        !alloc(d_qr_fp8_, T * cfg_.q_lora_rank) ||
        !alloc(d_qr_ue8m0_, T * (cfg_.q_lora_rank / 32)) ||
        !alloc(d_qr_, T * cfg_.q_lora_rank * 2) ||
        !alloc(d_q_, T * cfg_.num_attention_heads * cfg_.head_dim * 2) ||
        !alloc(d_kv_cur_, T * cfg_.head_dim * 2) ||
        !alloc(d_kv_cur_mxfp8_, T * loom_dsv41_mxfp8_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim))) ||
        !alloc(d_attn_o_, T * cfg_.num_attention_heads * cfg_.head_dim * 2) ||
        !alloc(d_wo_a_out_, T * cfg_.o_groups * cfg_.o_lora_rank * 2) ||
        !alloc(d_comp_kv_f32_, T * cfg_.head_dim * 4) ||
        !alloc(d_comp_gate_f32_, T * cfg_.head_dim * 4) ||
        !alloc(d_comp_latent_, T * cfg_.head_dim * 2) ||
        !alloc(d_idx_q_, T * cfg_.index_n_heads * cfg_.index_head_dim * 2) ||
        !alloc(d_idx_k_tmp_, T * cfg_.index_head_dim * 2) ||
        !alloc(d_idx_weights_, T * cfg_.index_n_heads * 2) ||
        !alloc(d_idx_topk_, T * cfg_.index_topk * 4) ||
        !alloc(d_win_idxs_, T * (cfg_.sliding_window + 32) * 4) ||
        !alloc(d_positions_, T * 4) ||
        !alloc(d_comp_positions_, T * 4) ||
        !alloc(d_start_pos_, 4) ||
        !alloc(d_router_pkt_, kRouterPktFp8Off + 8 * D) ||
        !alloc(d_gate_logits_, T * cfg_.n_routed_experts * 4) ||
        !alloc(d_topk_ids_, T * K_top * 4) ||
        !alloc(d_topk_weights_, T * K_top * 4) ||
        !alloc(d_shared_g_, T * I * 2) ||
        !alloc(d_shared_u_, T * I * 2) ||
        !alloc(d_shared_mid_, T * I * 2) ||
        !alloc(d_shared_out_, T * D * 2) ||
        !alloc(d_moe_mid_bf16_, T * K_top * I * 2) ||
        !alloc(d_moe_mid_fp8_, T * K_top * I) ||
        !alloc(d_moe_mid_sc_, T * K_top * (I / 32)) ||
        !alloc(d_moe_slots_bf16_, T * K_top * D * 2) ||
        !alloc(d_cpu_out_stage_, (T * K_top + 2) * D * 2) ||
        !alloc(d_cpu_slot_ids_, (T * K_top + 2) * 4) ||
        !alloc(d_eng_fp8_, T * cfg_.engram_num_hash_cols() * cfg_.engram_head_dim) ||
        !alloc(d_eng_ue8m0_, T * cfg_.engram_num_hash_cols() * (cfg_.engram_head_dim / 32)) ||
        !alloc(d_eng_emb_bf16_, T * cfg_.engram_num_hash_cols() * cfg_.engram_head_dim * 2) ||
        !alloc(d_eng_kv_bf16_, T * (HC + 1) * D * 2) ||
        (d_logits_f32_.bytes < want_logits_bytes && !alloc(d_logits_f32_, want_logits_bytes)) ||
        !alloc(d_argmax_i32_, std::max<size_t>(T, 16) * 4) ||
        !alloc(d_sample_topk_ids_, 16ULL * 64ULL * sizeof(int32_t)) ||
        !alloc(d_sample_topk_vals_, 16ULL * 64ULL * sizeof(float)) ||
        !alloc(d_draft_out_, 64) ||
        !alloc(d_main_hidden_, T * std::max<size_t>(cfg_.dspark_target_layer_ids.size(), 1) * D * 2) ||
        !alloc(d_main_x_, T * D * 2) ||
        !alloc(d_dspark_kv_new_, std::max<size_t>(cfg_.dspark_block_size, 8) * cfg_.head_dim * 2) ||
        !alloc(d_dspark_kv_new_mxfp8_,
               std::max<size_t>(cfg_.dspark_block_size, 8) *
                   loom_dsv41_mxfp8_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim))) ||
        !alloc(d_markov_emb_, std::max<size_t>(cfg_.dspark_block_size, 8) * cfg_.dspark_markov_rank * 2) ||
        !alloc(d_markov_tok_, 4)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (!h_router_pkt_pin_.ensure(router_pkt_bytes(8)) || !h_draft_out_pin_.ensure(64) ||
        !h_sample_topk_ids_pin_.ensure(16ULL * 64ULL * sizeof(int32_t)) ||
        !h_sample_topk_vals_pin_.ensure(16ULL * 64ULL * sizeof(float))) {
      return LOOM_ERR_OOM_HOST;
    }
    if (!shuttle_.hw().unified_memory && loom_device_backend_kind() == LOOM_DEVICE_BACKEND_CUDA &&
        !use_mapped_router_signal_) {
      const size_t mapped_pkt_bytes = (router_pkt_bytes(8) + 255u) & ~size_t(255u);
      if (d_router_pkt_mapped_.alloc_host_mapped(mapped_pkt_bytes, nullptr) &&
          d_router_flag_mapped_.alloc_host_mapped(64u, nullptr)) {
        *static_cast<uint32_t*>(d_router_flag_mapped_.host_ptr) = 0u;
        router_signal_seq_ = 0u;
        use_mapped_router_signal_ = true;
      } else {
        d_router_pkt_mapped_.reset();
        d_router_flag_mapped_.reset();
        use_mapped_router_signal_ = false;
      }
    }
    ws_max_tokens_ = want_t;
  }

  if (need_idx_realloc) {
    /* Size indexer score scratch for req_idx_t (NOT stale prefill ws_max_tokens_) when context is long,
     * keeping 1M-context VRAM bounded (~160 MiB for 64-tok prefill, ~20 MiB for 8-tok decode)! */
    const int32_t new_idx_t = (want_c > 8192) ? req_idx_t : std::max(req_idx_t, ws_max_tokens_);
    const int32_t grown_c = (want_c <= ws_max_comp_len_)
                                ? ws_max_comp_len_
                                : ((ws_max_comp_len_ >= 65536)
                                       ? std::max(want_c, ws_max_comp_len_ + 32768)
                                       : std::max(want_c, ws_max_comp_len_ * 2));
    const int32_t new_c = std::min<int32_t>(std::max<int32_t>(max_seq_len_, 1024), grown_c);
    const size_t elems = static_cast<size_t>(new_idx_t) * static_cast<size_t>(new_c);
    const uint64_t need_bytes = static_cast<uint64_t>(elems) * 5ULL;
    const uint64_t cur_bytes = d_idx_scores_.bytes + d_idx_cand_mask_.bytes;
    if (need_bytes > cur_bytes && (need_bytes - cur_bytes) >= (16ULL << 20) && expert_cache_.capacity_slots() > 0) {
      drain_pending_dualbus_dma();
      drain_pending_la();
      drain_pending_promote();
      if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
      shuttle_.ensure_l1_capacity(need_bytes - cur_bytes, memory::ObjectClass::kScratch,
                                  expert_cache_, compute_stream_, &vram_used_bytes_);
    }
    /* Free previous indexer scratch before reallocating to avoid 2x peak VRAM when scaling to 1M!
     * Reset ws_idx_tokens_/ws_max_comp_len_ first so any OOM never leaves stale capacity with null pointers! */
    ws_idx_tokens_ = 0;
    ws_max_comp_len_ = 0;
    d_idx_scores_.reset();
    d_idx_cand_mask_.reset();
    if (!d_idx_scores_.alloc(elems * 4ULL, &vram_used_bytes_) ||
        !d_idx_cand_mask_.alloc(elems, &vram_used_bytes_)) {
      d_idx_scores_.reset();
      d_idx_cand_mask_.reset();
      return LOOM_ERR_OOM_VRAM;
    }
    ws_idx_tokens_ = new_idx_t;
    ws_max_comp_len_ = new_c;
  }
  return LOOM_OK;
}

void Dsv41FlashModel::shrink_workspace_to_decode() {
  if (ws_max_tokens_ <= 8 && ws_idx_tokens_ <= 8) return;
  drain_pending_dualbus_dma();
  drain_pending_la();
  drain_pending_promote();
  if (compute_stream_) (void)loom_cuda_stream_sync(compute_stream_);
  invalidate_all_graphs();
  for (DevBuf* b : {&d_h_hc_, &d_h_hc_tmp_, &d_sub_in_, &d_sub_norm_, &d_sub_out_,
                    &d_hc_mixes_, &d_hc_pre_, &d_hc_pre_next_, &d_hc_post_, &d_hc_comb_,
                    &d_act_fp8_, &d_act_ue8m0_, &d_qr_fp8_, &d_qr_ue8m0_, &d_qr_, &d_q_, &d_kv_cur_, &d_kv_cur_mxfp8_,
                    &d_attn_o_, &d_wo_a_out_, &d_comp_kv_f32_, &d_comp_gate_f32_, &d_comp_latent_,
                    &d_idx_q_, &d_idx_k_tmp_, &d_idx_weights_, &d_idx_topk_, &d_win_idxs_,
                    &d_positions_, &d_comp_positions_, &d_gate_logits_, &d_topk_ids_, &d_topk_weights_,
                    &d_shared_g_, &d_shared_u_, &d_shared_mid_, &d_shared_out_,
                    &d_moe_mid_bf16_, &d_moe_mid_fp8_, &d_moe_mid_sc_, &d_moe_slots_bf16_,
                    &d_cpu_out_stage_, &d_cpu_slot_ids_, &d_eng_fp8_, &d_eng_ue8m0_,
                    &d_eng_emb_bf16_, &d_eng_kv_bf16_, &d_argmax_i32_, &d_main_hidden_, &d_main_x_,
                    &d_idx_scores_, &d_idx_cand_mask_}) {
    b->reset();
  }
  ws_max_tokens_ = 0;
  ws_idx_tokens_ = 0;
  ws_max_comp_len_ = 0;
  const int32_t init_comp_len = std::min<int32_t>(max_seq_len_, 4096);
  (void)ensure_workspace(8, init_comp_len);
}

LoomStatus Dsv41FlashModel::load(const LoomEngineConfig& cfg) {
  if (!cfg.hf_model_dir || cfg.hf_model_dir[0] == '\0') return LOOM_ERR_INVALID_ARG;
  model_dir_ = cfg.hf_model_dir;

  LoomStatus st = parse_config_json(model_dir_ + "/config.json");
  if (st != LOOM_OK) return st;

  active_num_layers_ = (cfg.max_layers_override > 0 && cfg.max_layers_override < cfg_.num_hidden_layers)
                           ? cfg.max_layers_override
                           : cfg_.num_hidden_layers;
  const auto tc = runtime::current_tuning_config();
  /* Lift max context to official model capacity up to 1M (1,048,576) with lazy dynamic KV/RoPE! */
  const uint32_t model_cap = std::min<uint32_t>(std::max<uint32_t>(cfg_.max_position_embeddings, 8192u), 1048576u);
  max_seq_len_ = static_cast<int32_t>(model_cap);
  if (tc.max_seq_len.has_value() && *tc.max_seq_len >= 256) {
    max_seq_len_ = std::min<int32_t>(*tc.max_seq_len, static_cast<int32_t>(model_cap));
  }
  if (tc.prefix_cache_gib.has_value()) {
    prefix_cache_budget_bytes_ = static_cast<uint64_t>(*tc.prefix_cache_gib * 1024.0 * 1024.0 * 1024.0);
  }
  if (tc.path_b_min_t.has_value()) {
    path_b_min_t_ = *tc.path_b_min_t;
  }
  bool explicit_tier_spec = false;
  if (tc.tier_spec.has_value()) {
    tier_spec_enabled_ = *tc.tier_spec;
    explicit_tier_spec = true;
  } else if (tc.dsv41_tier_spec.has_value()) {
    tier_spec_enabled_ = *tc.dsv41_tier_spec;
    explicit_tier_spec = true;
  }
  if (tc.spec_cache_isolation.has_value()) {
    const int mode = *tc.spec_cache_isolation;
    if (mode == 0) {
      spec_l1_isolation_ = false;
      spec_l2_isolation_ = false;
    } else if (mode == 2) {
      spec_l1_isolation_ = false;
      spec_l2_isolation_ = true;
    } else if (mode == 3) {
      spec_l1_isolation_ = true;
      spec_l2_isolation_ = false;
    } else {
      spec_l1_isolation_ = true;
      spec_l2_isolation_ = true;
    }
  }
  if (tc.dsv41_conf_thresh.has_value()) {
    dspark_conf_thresh_ = *tc.dsv41_conf_thresh;
    /* If static threshold is explicitly requested without LOOM_TIER_SPEC=1, honor static pruning! */
    if (!explicit_tier_spec) tier_spec_enabled_ = false;
  }
  if (!tc.expert_profile.empty()) {
    expert_profile_path_ = tc.expert_profile;
  } else if (!tc.shuttle_profile.empty()) {
    expert_profile_path_ = tc.shuttle_profile;
  }
  if (tc.profile || tc.dsv41_profile) {
    profile_enabled_ = true;
  } else if (tc.dsv41_fastprof) {
    fast_profile_enabled_ = true;
  }
  if (!tc.cuda_graph) {
    cuda_graphs_enabled_ = false;
  }
  if (tc.l2_gpu_split.has_value()) {
    l2_gpu_split_pct_ = *tc.l2_gpu_split;
    l2_gpu_split_explicit_ = true;
  }
  if (tc.dsv41_1la.has_value()) {
    la_max_k_ = std::clamp(*tc.dsv41_1la, 0, kL2MaxLa);
  }
  if (tc.dsv41_l3_1la.has_value()) {
    l3_la_k_ = std::clamp(*tc.dsv41_l3_1la, 0, 4);
  }
  la_enabled_ = (la_max_k_ > 0 || l3_la_k_ > 0);
  la_stats_enabled_ = tc.dsv41_1la_stats;
  if (tc.dsv41_l3_lookahead_k.has_value()) {
    l3_lookahead_k_cfg_ = static_cast<uint32_t>(std::max<int32_t>(0, *tc.dsv41_l3_lookahead_k));
  }
  l3_lookahead_min_w_ = tc.dsv41_l3_lookahead_min_w;
  dump_logits_prefix_ = tc.dsv41_dump_logits;
  mtp_touch_mult_ = tc.mtp_touch_mult;
  dualbus_l1_promote_ = tc.dualbus_l1_promote.value_or(true);
  l2_single_gpu_ = tc.dsv41_l2_single_gpu;
  la_max_t1_ = std::clamp(tc.dsv41_1la_t1, 0, kL2MaxLa);
  la_t1_min_conf_ = tc.dsv41_1la_t1_min_conf;
  la_l1_promote_ = tc.dsv41_1la_l1_promote.value_or(dualbus_l1_promote_);
  la_min_conf2_ = tc.dsv41_1la_min_conf2;

  if (loom_cuda_stream_create(&compute_stream_) != 0 ||
      loom_cuda_stream_create(&aux_stream_) != 0 ||
      loom_cuda_stream_create(&copy_stream_) != 0 ||
      loom_cuda_event_create(&ev_promote_done_) != 0 ||
      loom_cuda_event_create(&ev_compute_before_promote_) != 0) {
    return LOOM_ERR_CUDA;
  }
  for (int i = 0; i < 2; ++i) {
    if (loom_cuda_event_create(&ev_graph_fork_[i]) != 0 ||
        loom_cuda_event_create(&ev_graph_join_[i]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  for (int i = 0; i < kDualBusDmaRingSlots; ++i) {
    if (loom_cuda_event_create(&ev_dualbus_dma_done_[i]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }
  for (int i = 0; i < kL2SplitSlots; ++i) {
    if (loom_cuda_event_create(&ev_l2_copy_done_[i]) != 0 ||
        loom_cuda_event_create(&ev_l2_compute_done_[i]) != 0) {
      return LOOM_ERR_CUDA;
    }
  }

  /* 1. Probe hardware & calibrate PCIe/DDR buses with Loom Shuttle. */
  memory::ShuttleProfile hw = memory::ShuttlePager::probe_hardware_from_env();
  shuttle_.init(hw);
  shuttle_.calibrate_buses(copy_stream_);

  /* 2. Open safetensors shards & plan L2/L3 MXFP4 expert tiering. */
  const bool skip_mtp_env = tc.dsv41_disable_dspark;
  const bool force_mtp_env = tc.dsv41_force_mtp;
  const bool want_mtp = ((active_num_layers_ == cfg_.num_hidden_layers) || force_mtp_env) &&
                        (cfg_.num_nextn_predict_layers > 0) && !skip_mtp_env;
  const uint64_t est_dense_bytes =
      static_cast<uint64_t>(active_num_layers_) * (185ULL * 1024 * 1024) +
      (want_mtp ? (static_cast<uint64_t>(cfg_.num_nextn_predict_layers) * (260ULL * 1024 * 1024)) : 0ULL) +
      (2800ULL * 1024 * 1024);
  const uint64_t est_expert_bytes =
      static_cast<uint64_t>(active_num_layers_ + (want_mtp ? cfg_.num_nextn_predict_layers : 0u)) *
      cfg_.n_routed_experts * 18800640ULL;
  if (force_mtp_env && active_num_layers_ < cfg_.num_hidden_layers &&
      !cfg_.dspark_target_layer_ids.empty() && active_num_layers_ >= cfg_.dspark_target_layer_ids.size()) {
    const size_t nt = cfg_.dspark_target_layer_ids.size();
    for (size_t i = 0; i < nt; ++i) {
      cfg_.dspark_target_layer_ids[i] = active_num_layers_ - static_cast<uint32_t>(nt - i);
    }
  }
  const bool skip_engram_env = tc.skip_engram;

  blocks::LoaderOptions lopts{};
  lopts.skip_vision = true;
  lopts.skip_mtp = !want_mtp;
  lopts.skip_engram = skip_engram_env;
  lopts.max_layers_override = (active_num_layers_ < cfg_.num_hidden_layers) ? active_num_layers_ : 0u;
  lopts.mtp_expert_layer_base = want_mtp ? active_num_layers_ : UINT32_MAX;
  lopts.pinned_budget_bytes = cfg.pinned_budget_bytes;
  lopts.expert_ram_budget_bytes =
      shuttle_.recommended_loader_expert_ram_budget(est_dense_bytes, est_expert_bytes);

  st = loader_.load_directory(model_dir_, lopts);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "[Loom][DSV4.1] SafetensorsLoader failed (%d): %s\n",
                 static_cast<int>(st), loader_.last_error().c_str());
    return st;
  }

  /* 3. Load embed.weight into 2MB-HugePage pinned Host RAM (saves 1.23 GiB VRAM for +70 hot L1 experts!). */
  const auto* emb_meta = loader_.find_tensor("embed.weight");
  if (!emb_meta || emb_meta->dtype != blocks::SafetensorDType::kBF16) {
    std::fprintf(stderr, "[Loom][DSV4.1] Missing BF16 embed.weight\n");
    return LOOM_ERR_IO;
  }
  constexpr uint64_t kHuge = 2ULL * 1024 * 1024;
  h_embed_alloc_bytes_ = (emb_meta->nbytes + kHuge - 1ULL) & ~(kHuge - 1ULL);
  h_embed_bf16_ = pal::alloc_hugepages_2mb(static_cast<size_t>(h_embed_alloc_bytes_));
  if (!h_embed_bf16_) return LOOM_ERR_OOM_HOST;
  if (const void* p = loader_.tensor_mmap_ptr("embed.weight")) {
    std::memcpy(h_embed_bf16_, p, static_cast<size_t>(emb_meta->nbytes));
  } else {
    const pal::FileHandle fd = loader_.shard_fd(emb_meta->shard_id);
    if (!pal::pread_exact(fd, h_embed_bf16_, static_cast<size_t>(emb_meta->nbytes), emb_meta->file_offset)) {
      return LOOM_ERR_IO;
    }
  }
  h_embed_pinned_ = (loom_cuda_host_register(h_embed_bf16_, static_cast<size_t>(h_embed_alloc_bytes_)) == 0);

  /* 4. Upload final norm + LM head + all active backbone layers to GPU VRAM. */
  if ((st = upload_bf16_buf("norm.weight", final_norm_bf16_)) != LOOM_OK) return st;
  if ((st = upload_bf16_buf("head.weight", lm_head_bf16_)) != LOOM_OK) return st;

  layers_.resize(active_num_layers_);
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    st = load_layer_weights(l, "layers." + std::to_string(l), layers_[l]);
    if (st != LOOM_OK) return st;
  }

  /* 5. Optional 3-layer DSpark MTP drafter weights (mtp.0..2.*). */
  active_mtp_layers_ = 0;
  if (want_mtp &&
      loader_.find_tensor("mtp.0.main_proj.weight") != nullptr &&
      loader_.find_tensor("mtp.2.markov_head.head.weight") != nullptr) {
    active_mtp_layers_ = cfg_.num_nextn_predict_layers;
    mtp_layers_.resize(active_mtp_layers_);
    for (uint32_t m = 0; m < active_mtp_layers_; ++m) {
      const std::string mp = "mtp." + std::to_string(m);
      st = load_layer_weights(active_num_layers_ + m, mp, mtp_layers_[m].base);
      if (st != LOOM_OK) return st;
      if (m == 0) {
        if ((st = upload_linear_mat(mp + ".main_proj", mtp_layers_[m].main_proj)) != LOOM_OK) return st;
        if ((st = upload_bf16_buf(mp + ".main_norm.weight", mtp_layers_[m].main_norm)) != LOOM_OK) return st;
      }
      if (m + 1 == active_mtp_layers_) {
        if ((st = upload_bf16_buf(mp + ".norm.weight", mtp_layers_[m].final_norm)) != LOOM_OK) return st;
        /* Keep markov_head.embed (63.1 MiB; only 1 row = 512B read per draft token!) in pinned Host-Mapped
         * UVA on discrete GPUs -> frees 63.1 MiB VRAM for +3.5 hot L1 experts with <0.5us PCIe lookup & 0-ULP! */
        bool markov_emb_mapped_ok = false;
        if (!shuttle_.hw().unified_memory) {
          const auto* me_meta = loader_.find_tensor(mp + ".markov_head.embed.weight");
          if (me_meta && me_meta->dtype == blocks::SafetensorDType::kBF16 &&
              mtp_layers_[m].markov_embed_mapped.alloc(static_cast<size_t>(me_meta->nbytes))) {
            if (const void* p = loader_.tensor_mmap_ptr(mp + ".markov_head.embed.weight")) {
              std::memcpy(mtp_layers_[m].markov_embed_mapped.host_ptr, p, static_cast<size_t>(me_meta->nbytes));
              markov_emb_mapped_ok = true;
            } else {
              const pal::FileHandle fd = loader_.shard_fd(me_meta->shard_id);
              if (pal::pread_exact(fd, mtp_layers_[m].markov_embed_mapped.host_ptr,
                                   static_cast<size_t>(me_meta->nbytes), me_meta->file_offset)) {
                markov_emb_mapped_ok = true;
              }
            }
            if (!markov_emb_mapped_ok) mtp_layers_[m].markov_embed_mapped.reset();
          }
        }
        if (!markov_emb_mapped_ok) {
          if ((st = upload_bf16_buf(mp + ".markov_head.embed.weight", mtp_layers_[m].markov_embed)) != LOOM_OK) {
            return st;
          }
        }
        if ((st = upload_bf16_buf(mp + ".markov_head.head.weight", mtp_layers_[m].markov_head)) != LOOM_OK) return st;
        if ((st = upload_f32_buf(mp + ".confidence_head.proj.weight", mtp_layers_[m].confidence_proj_f32)) != LOOM_OK) {
          return st;
        }
        /* Keep lightweight 21 KiB host FP32 copy for <5us DSpark confidence scoring! */
        const size_t conf_dim = static_cast<size_t>(cfg_.hidden_size) + static_cast<size_t>(cfg_.dspark_markov_rank);
        if (mtp_layers_[m].confidence_proj_f32.bytes >= conf_dim * sizeof(float)) {
          mtp_layers_[m].h_confidence_proj_f32.resize(conf_dim);
          loom_cuda_memcpy_d2h(compute_stream_, mtp_layers_[m].h_confidence_proj_f32.data(),
                               mtp_layers_[m].confidence_proj_f32.ptr, conf_dim * sizeof(float));
        }
      }
    }
  }

  /* 6. Precompute compact initial RoPE tables (16K = 8 MiB; grows lazily up to 1M!) & initial workspace
   *    BEFORE sizing L1 expert cache so 1M context costs ZERO extra boot VRAM! */
  const int32_t init_rope_pos = std::min<int32_t>(max_seq_len_ + 64, 16384);
  const int32_t init_comp_len = std::min<int32_t>(max_seq_len_, 4096);
  if ((st = init_rope_tables(init_rope_pos)) != LOOM_OK) return st;
  if ((st = ensure_workspace(8, init_comp_len)) != LOOM_OK) return st;
  if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;

  /* 7. Release all shard VMAs & clean file page cache while keeping fds + direct_fds open! */
  loader_.release_all_mmaps_keep_fds();

  /* 8. Initialize Engram async NVMe prefetcher (if Engram shards loaded).
   *    32 IO threads + exact-count 1-hop futex wakeup + split weight/scale single-pread ops cut random 4KB
   *    O_DIRECT Layer-1 latency by ~20% on T=6 verify without over-waking idle threads on T=1 decode. */
  if (!skip_engram_env && !loader_.engram_shards().empty()) {
    uint32_t eng_thr = 32u;
    if (tc.engram_io_threads.has_value() && *tc.engram_io_threads >= 1) {
      eng_thr = static_cast<uint32_t>(*tc.engram_io_threads);
    }
    engram_rt_.init(model_dir_, cfg_, loader_.engram_shards(), eng_thr);
  }

  /* 9. Initialize 3-Tier Loom Shuttle L2 Pager + Elastic L1 MXFP4 GpuExpertCache! */
  const uint32_t total_moe_layers = active_num_layers_ + active_mtp_layers_;
  const uint64_t l2_exp_budget =
      shuttle_.recommended_loader_expert_ram_budget(est_dense_bytes, est_expert_bytes);
  if (!shuttle_.init_expert_pager(loader_, total_moe_layers, cfg_.n_routed_experts, l2_exp_budget)) {
    std::fprintf(stderr, "[Loom][DSV4.1] ShuttlePager::init_expert_pager failed\n");
    return LOOM_ERR_OOM_HOST;
  }

  const size_t total_experts =
      loader_.is_experts_l3_tiered() ? loader_.expert_l3_sources().size() : loader_.packed_experts().size();
  const uint64_t mxfp4_slot_bytes = 18800640ULL; /* Exact 256B-aligned MXFP4 expert size (17.93 MiB) */

  /* Allocate Dual-Bus Split-L2 ring VRAM staging (2 slots = 36 MiB when 1LA=0, up to 5 slots when 1LA>0)
   * BEFORE sizing L1 expert slots so freed 1LA slots convert directly into +3 hot L1 MXFP4 expert slots! */
  if (!shuttle_.hw().unified_memory && shuttle_.hw().bw_l2_pcie_gbps >= 20.0 && l2_gpu_split_pct_ > 0) {
    uint64_t free_v = 0, tot_v = 0;
    const int active_split_slots = std::clamp(kL2DualBusSlots + la_max_k_, kL2DualBusSlots, kL2SplitSlots);
    const size_t split_buf_bytes = static_cast<size_t>(mxfp4_slot_bytes + 65536ULL);
    const uint64_t need_room = static_cast<uint64_t>(active_split_slots) * split_buf_bytes + (512ULL << 20);
    const bool have_room = (loom_cuda_mem_get_info(&free_v, &tot_v) != 0) || (free_v >= need_room);
    bool all_ok = have_room;
    for (int i = 0; i < active_split_slots && all_ok; ++i) {
      all_ok = d_l2_split_buf_[i].alloc(split_buf_bytes, &vram_used_bytes_);
    }
    if (!all_ok) {
      for (int i = 0; i < kL2SplitSlots; ++i) d_l2_split_buf_[i].reset();
      l2_gpu_split_pct_ = 0;
    }
  } else {
    l2_gpu_split_pct_ = 0;
  }

  const int32_t init_l1_slots =
      shuttle_.compute_initial_expert_l1_slots(vram_used_bytes_, mxfp4_slot_bytes, total_experts);
  if (!expert_cache_.init(total_moe_layers, cfg_.n_routed_experts,
                          static_cast<int32_t>(cfg_.hidden_size),
                          static_cast<int32_t>(cfg_.moe_intermediate_size),
                          total_experts, &vram_used_bytes_, init_l1_slots,
                          /*headroom_bytes=*/2048ULL * 1024 * 1024, /*is_mxfp4=*/true)) {
    std::fprintf(stderr, "[Loom][DSV4.1] GpuExpertCache::init (MXFP4) failed\n");
    return LOOM_ERR_OOM_VRAM;
  }

  /* Initialize Tier-Aware Renewal-Reward Speculative Controller from ShuttlePager calibrated buses! */
  speculative::TierSpecConfig tsc{};
  tsc.is_l3_tiered = shuttle_.is_experts_l3_tiered();
  tsc.num_layers = active_num_layers_;
  tsc.top_k = cfg_.num_experts_per_tok;
  tsc.expert_bytes = mxfp4_slot_bytes;
  tsc.bw_l1_gbps = shuttle_.hw().bw_l1_gbps;
  tsc.bw_l2_gbps =
      (l2_gpu_split_pct_ > 0)
          ? std::max(shuttle_.hw().bw_l2_cpu_gbps,
                     0.66 * (shuttle_.hw().bw_l2_cpu_gbps + shuttle_.hw().bw_l2_pcie_gbps))
          : shuttle_.hw().bw_l2_cpu_gbps;
  tsc.bw_l3_gbps = shuttle_.hw().bw_l3_nvme_gbps;
  tsc.conf_is_marginal = tc.tier_spec_marginal;
  tsc.rej_floor = tc.tier_spec_rej_floor;
  tier_spec_.init(tsc);
  spec_l1_touches_.reserve(static_cast<size_t>(active_num_layers_) * cfg_.num_experts_per_tok * 8u);
  spec_l3_loads_.reserve(512u);
  spec_rejected_l2_scratch_.reserve(512u);

  /* Pre-reserve ALL Path C MoE scratch vectors once at init -> zero hot-path heap allocations
   * while async Zen 5 CPU pool / L3 O_DIRECT / Dual-Bus PCIe DMA work is in flight! */
  const size_t max_e_res = static_cast<size_t>(std::max<uint32_t>(cfg_.n_routed_experts, 384u));
  const size_t max_c_slots = static_cast<size_t>(std::max<int32_t>(path_b_min_t_, 16)) *
                             static_cast<size_t>(std::max<uint32_t>(cfg_.num_experts_per_tok, 6u));
  gpu_expert_ptrs_scratch_.reserve(max_e_res);
  cpu_moe_tasks_scratch_.reserve(max_e_res);
  cpu_l2_eids_scratch_.reserve(max_e_res);
  cpu_l2_handles_scratch_.reserve(max_e_res);
  gpu_l2_eids_scratch_.reserve(max_e_res);
  gpu_l2_handles_scratch_.reserve(max_e_res);
  l2_order_scratch_.reserve(max_e_res);
  split_weights_scratch_.reserve(max_e_res);
  l3_eids_scratch_.reserve(max_e_res);
  l3_handles_scratch_.reserve(max_e_res);
  l3_ready_scratch_.reserve(max_e_res);
  h_cpu_gather_fp8_.reserve(max_c_slots * static_cast<size_t>(cfg_.hidden_size));
  h_cpu_gather_sc_.reserve(max_c_slots * static_cast<size_t>(cfg_.hidden_size / 32u));
  h_cpu_gather_weights_.reserve(max_c_slots);

  /* Wire Lazy-Exclusive L1 <-> L2 Shuttle callbacks & shadow-aware L2 residency check! */
  shuttle_.set_l1_score_provider(
      [this](uint32_t l, uint32_t e) { return expert_cache_.expert_score(l, e); });
  expert_cache_.set_has_l2_copy_callback(
      [this](uint32_t l, uint32_t e) { return shuttle_.is_expert_in_l2(l, e); });
  expert_cache_.set_l1_install_callback(
      [this](uint32_t l, uint32_t e) { shuttle_.notify_expert_installed_in_l1(l, e); });
  expert_cache_.set_l1_evict_callback(
      [this](uint32_t l, uint32_t e, float sc) { shuttle_.notify_expert_evicted_from_l1(l, e, sc); });
  expert_cache_.set_pre_shrink_drain_callback([this]() {
    drain_pending_dualbus_dma();
    drain_pending_la();
    drain_pending_promote();
  });

  /* Prewarm & protect the tiny 3-layer DSpark MTP drafter (384 MXFP4 experts = 6.72 GiB) in L2 RAM
   * whenever L2 capacity has >= 4x headroom, eliminating 20-31 ms cold NVMe draft stalls on every
   * unseen prompt while leaving >92% of L2 for the 40-layer backbone! */
  if (active_mtp_layers_ > 0 && shuttle_.is_experts_l3_tiered() && tc.dsv41_prewarm_mtp_l2) {
    const uint32_t total_mtp_e = active_mtp_layers_ * cfg_.dspark_n_routed_experts;
    if (shuttle_.stats().experts_l2_capacity >= total_mtp_e * 4u) {
      const uint64_t tp_mtp0 = pal::monotonic_ns();
      const uint32_t mtp_loaded = shuttle_.prewarm_layer_range_l2(
          active_num_layers_, active_num_layers_ + active_mtp_layers_, cfg_.dspark_n_routed_experts);
      if (mtp_loaded > 0) {
        shuttle_.set_l2_protect_layer_begin(active_num_layers_);
        std::fprintf(stderr,
                     "[Loom][DSV4.1][Shuttle] Prewarmed %u DSpark MTP experts into protected L2 RAM in %.1f ms\n",
                     mtp_loaded, static_cast<double>(pal::monotonic_ns() - tp_mtp0) / 1e6);
      }
    }
  }

  /* Always-Warm Persistent Zipfian Hot-Set Boot Preload:
   *   - Default path: ~/.cache/loominfer/hotset/<model_hash>.bin (overridable via LOOM_HOTSET_PATH,
   *     disableable via LOOM_HOTSET=0); NEVER writes hidden files into <model_dir>!
   *   - Legacy <model_dir>/.loom_shuttle_hotset.bin is consulted read-only if no user cache exists yet.
   *   - When booting cold (no cached hotset), run_cold_start_self_warmup() probes 512–1,024 multi-domain
   *     tokens automatically to warm L1 VRAM & L2 Pinned RAM before the very first user request. */
  const bool truncated_debug_run = (active_num_layers_ < cfg_.num_hidden_layers);
  std::string hotset_path = tc.hotset_path;
  const bool explicit_hotset_path = !hotset_path.empty();
  const bool hotset_enabled = tc.hotset && (!truncated_debug_run || explicit_hotset_path);
  if (hotset_path.empty()) {
    hotset_path = memory::hotset_cache_path(model_dir_);
    if (!hotset_path.empty()) (void)memory::ensure_cache_parent_dir(hotset_path);
  }
  hotset_.init(total_moe_layers, cfg_.n_routed_experts, hotset_path, hotset_enabled);
  hotset_preloaded_l1_ = 0;
  hotset_preloaded_l2_ = 0;
  decode_step_routed_.reserve(static_cast<size_t>(active_num_layers_) * cfg_.num_experts_per_tok * 8u);

  bool hotset_loaded = false;
  if (hotset_.enabled()) {
    bool loaded_file = hotset_.load();
    std::string loaded_from = hotset_.path();
    if (!loaded_file && !explicit_hotset_path && !model_dir_.empty()) {
      const std::string legacy_path = model_dir_ + "/.loom_shuttle_hotset.bin";
      if (hotset_.load_from(legacy_path)) {
        loaded_file = true;
        loaded_from = legacy_path + " (read-only legacy)";
      }
    }
    if (loaded_file) {
      const uint64_t tp0 = pal::monotonic_ns();
      uint32_t pre_l1 = 0, pre_l2 = 0;
      if (apply_hotset_preload(pre_l1, pre_l2)) {
        hotset_loaded = true;
        hotset_preloaded_l1_ = pre_l1;
        hotset_preloaded_l2_ = pre_l2;
        std::fprintf(stderr,
                     "[Loom][DSV4.1][HotSet] Loaded %s (tokens=%llu, active=%u) -> preloaded L1=%u L2=%u in %.1f ms\n",
                     loaded_from.c_str(),
                     static_cast<unsigned long long>(hotset_.total_tokens()),
                     hotset_.active_experts(), pre_l1, pre_l2,
                     static_cast<double>(pal::monotonic_ns() - tp0) / 1e6);
      }
    }
  }

  /* Optional legacy 3-Tier Startup Hotness Prewarm fallback via LOOM_L3_CACHE_DIR or LOOM_EXPERT_PROFILE! */
  if (expert_profile_path_.empty() && !shuttle_.hw().l3_cache_dir.empty()) {
    expert_profile_path_ = shuttle_.hw().l3_cache_dir + "/shuttle_experts.prof";
  }
  if (!hotset_loaded && !expert_profile_path_.empty()) {
    std::error_code pec;
    if (std::filesystem::exists(expert_profile_path_, pec)) {
      const uint64_t tp0 = pal::monotonic_ns();
      if (!shuttle_.is_experts_l3_tiered()) {
        const uint32_t pre = expert_cache_.preload_hotness_profile(expert_profile_path_, loader_, copy_stream_);
        if (pre > 0) {
          loom_cuda_stream_sync(copy_stream_);
          std::fprintf(stderr, "[Loom][DSV4.1][Shuttle] Prewarmed %u hot L1 experts from %s in %.1f ms\n",
                       pre, expert_profile_path_.c_str(), static_cast<double>(pal::monotonic_ns() - tp0) / 1e6);
        }
      } else {
        uint32_t pre_l1 = 0, pre_l2 = 0;
        if (shuttle_.prewarm_3tier_from_profile(expert_profile_path_, expert_cache_, copy_stream_, &pre_l1, &pre_l2)) {
          std::fprintf(stderr,
                       "[Loom][DSV4.1][Shuttle] 3-Tier Prewarmed L1=%u + L2=%u hot experts from %s in %.1f ms\n",
                       pre_l1, pre_l2, expert_profile_path_.c_str(),
                       static_cast<double>(pal::monotonic_ns() - tp0) / 1e6);
        }
      }
    }
  }

  /* Populate capabilities */
  uint32_t max_active_seqs = 8u;
  if (tc.max_active_seqs.has_value() && *tc.max_active_seqs >= 1) {
    max_active_seqs = static_cast<uint32_t>(std::clamp(*tc.max_active_seqs, 1, 64));
  }
  caps_.vocab_size = cfg_.vocab_size;
  caps_.hidden_size = cfg_.hidden_size;
  caps_.num_layers = active_num_layers_;
  caps_.max_context_len = static_cast<uint32_t>(max_seq_len_);
  caps_.max_active_seqs = max_active_seqs;
  uint32_t global_kv_bpt = 0u;
  const size_t ckv_row_b = loom_dsv41_nvfp4_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim));
  const size_t ik_row_b = loom_dsv41_mxfp4_kv_row_bytes(static_cast<int32_t>(cfg_.index_head_dim));
  for (uint32_t lid : cfg_.kv_source_layer_ids) {
    if (lid >= active_num_layers_) continue;
    const uint32_t ratio = std::max<uint32_t>(cfg_.compress_ratio_for(lid), 1u);
    global_kv_bpt += static_cast<uint32_t>((ckv_row_b + ik_row_b) / ratio);
  }
  caps_.kv_bytes_per_token_host = global_kv_bpt; /* 890 B/tok exact for full 40L DeepSeek-V4.1! */
  caps_.has_engram = engram_rt_.active();
  caps_.num_engram_layers = static_cast<uint32_t>(cfg_.engram_layer_ids.size());
  caps_.engram_n_hashes = cfg_.engram_num_hash_cols();
  caps_.drafter_kind = (active_mtp_layers_ > 0) ? LOOM_DRAFTER_MTP : LOOM_DRAFTER_NONE;
  caps_.max_draft_k = (active_mtp_layers_ > 0) ? cfg_.dspark_block_size : 0u;
  loaded_ = true;

  std::fprintf(stderr,
               "[Loom][DSV4.1-Flash] Loaded %u/%u backbone + %u DSpark layers | "
               "KV=MXFP8-SWA(%zuB)+NVFP4-DSA(%zuB)+MXFP4-Idx(%zuB) (%u B/tok) | "
               "VRAM=%.2f GiB (L1 MXFP4=%u slots, %.2f GiB) | "
               "L2=%u MXFP4 frames (%.2f GiB, L3-tiered=%d) | Engram=%s\n",
               active_num_layers_, cfg_.num_hidden_layers, active_mtp_layers_,
               loom_dsv41_mxfp8_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim)),
               ckv_row_b, ik_row_b, global_kv_bpt,
               static_cast<double>(vram_used_bytes_) / (1024.0 * 1024.0 * 1024.0),
               expert_cache_.capacity_slots(),
               static_cast<double>(expert_cache_.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
               shuttle_.stats().experts_l2_capacity,
               static_cast<double>(shuttle_.stats().experts_l2_bytes) / (1024.0 * 1024.0 * 1024.0),
               shuttle_.is_experts_l3_tiered() ? 1 : 0,
               engram_rt_.active() ? "ACTIVE-NVMe" : "OFF");

  /* Cold-start automatic multi-domain prefill self-warmup (default ON for tiered MoE when no hotset cache yet;
   * skipped for truncated debug runs, unit tests, or --no-warmup / LOOM_AUTO_WARMUP=0). */
  if (!hotset_loaded && hotset_.enabled() && !truncated_debug_run &&
      (shuttle_.is_experts_l3_tiered() || expert_cache_.capacity_slots() > 0u) &&
      tc.auto_warmup) {
    run_cold_start_self_warmup();
  }
  return LOOM_OK;
}

bool Dsv41FlashModel::apply_hotset_preload(uint32_t& out_l1, uint32_t& out_l2) {
  out_l1 = 0;
  out_l2 = 0;
  std::vector<blocks::GpuExpertCache::HotnessEntry> ranked;
  constexpr float kHotsetL2FillFrac = 0.84f;
  const uint32_t l1_budget =
      (expert_cache_.capacity_slots() > expert_cache_.used_slots())
          ? (expert_cache_.capacity_slots() - expert_cache_.used_slots())
          : 0u;
  const uint32_t unprotected_l2 = shuttle_.unprotected_l2_capacity();
  const uint32_t l2_budget =
      shuttle_.is_experts_l3_tiered()
          ? static_cast<uint32_t>(std::floor(static_cast<double>(unprotected_l2) * kHotsetL2FillFrac))
          : 0u;
  hotset_.export_skew_aware(ranked, 0u, active_num_layers_, l1_budget, l2_budget,
                            /*min_l1_per_layer=*/12u, /*min_l2_per_layer=*/24u);
  if (ranked.empty()) return false;

  if (shuttle_.is_experts_l3_tiered()) {
    return shuttle_.prewarm_3tier_from_entries(
        ranked, expert_cache_, copy_stream_, &out_l1, &out_l2, /*max_l2_fill_frac=*/kHotsetL2FillFrac);
  }
  const uint8_t* slab = loader_.expert_slab_base();
  std::vector<blocks::GpuExpertCache::PendingSwizzle> swiz;
  for (const auto& e : ranked) {
    if (expert_cache_.used_slots() >= expert_cache_.capacity_slots()) break;
    const auto* ps = slab ? loader_.find_packed_expert(e.layer_id, e.expert_id) : nullptr;
    if (ps && expert_cache_.preload_expert_from_host(e.layer_id, e.expert_id, e.score, slab, *ps, copy_stream_, &swiz)) {
      ++out_l1;
    }
  }
  if (!swiz.empty()) expert_cache_.flush_swizzle_list(copy_stream_, swiz);
  loom_cuda_stream_sync(copy_stream_);
  return out_l1 > 0;
}

void Dsv41FlashModel::run_cold_start_self_warmup() {
  if (max_seq_len_ < 128) return;
  const uint64_t t0 = pal::monotonic_ns();
  const uint32_t max_allowed = static_cast<uint32_t>(std::min<int32_t>(max_seq_len_, 1024));
  const uint32_t target_toks =
      std::clamp<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(128, runtime::current_tuning_config().warmup_tokens)),
                           128u, max_allowed);
  std::vector<int32_t> probe_ids;
  if (!engram::build_multidomain_warmup_tokens(model_dir_, cfg_.vocab_size, target_toks, probe_ids)) {
    return;
  }

  constexpr uint64_t kWarmupSeqId = 0xFFFFFFFFFFFFFFFEULL;
  if (create_sequence(kWarmupSeqId, nullptr, 0, nullptr) != LOOM_OK) return;
  auto it = seqs_.find(kWarmupSeqId);
  if (it == seqs_.end() || !it->second) return;
  Dsv41SequenceState& seq = *it->second;

  const uint32_t total_len = static_cast<uint32_t>(probe_ids.size());
  if (ensure_rope_tables(static_cast<int32_t>(total_len)) != LOOM_OK ||
      ensure_seq_kv(seq, static_cast<int32_t>(total_len)) != LOOM_OK) {
    release_sequence(kWarmupSeqId, /*keep_as_prefix=*/false);
    return;
  }

  decode_step_routed_.clear();
  decode_step_routed_.reserve(static_cast<size_t>(active_num_layers_) * cfg_.num_experts_per_tok * total_len);
  warmup_track_hotset_ = true;
  struct WarmupGuard {
    bool& flag;
    ~WarmupGuard() { flag = false; }
  } guard{warmup_track_hotset_};

  LoomStatus st = LOOM_OK;
  uint32_t off = 0;
  while (off < total_len) {
    const int32_t chunk = static_cast<int32_t>(
        std::min<uint32_t>(static_cast<uint32_t>(adaptive_prefill_chunk(seq.seq_len)), total_len - off));
    const int32_t start_pos = seq.seq_len;
    st = run_backbone_forward(seq, probe_ids.data() + off, chunk, start_pos,
                              /*capture_dspark_hidden=*/false,
                              /*non_destructive_verify=*/false,
                              /*compute_logits=*/false,
                              /*full_logits=*/false);
    if (st != LOOM_OK) break;
    seq.token_history.insert(seq.token_history.end(), probe_ids.data() + off, probe_ids.data() + off + chunk);
    seq.seq_len = start_pos + chunk;
    if (loom_cuda_stream_sync(compute_stream_) != 0) {
      st = LOOM_ERR_CUDA;
      break;
    }
    off += static_cast<uint32_t>(chunk);
  }
  warmup_track_hotset_ = false;
  expert_cache_.release_prefill_staging();
  /* Always release warmup sequence completely (keep_as_prefix=false -> 0 KV & 0 prefix residue!),
   * then shrink temporary 512-token workspace back to decode size so elastic L1 reclaims full capacity! */
  release_sequence(kWarmupSeqId, /*keep_as_prefix=*/false);
  shrink_workspace_to_decode();
  if (expert_cache_.capacity_slots() > 0) {
    const uint32_t max_exp = (active_num_layers_ + active_mtp_layers_) * cfg_.n_routed_experts;
    shuttle_.reclaim_idle_l1_to_experts(expert_cache_, vram_used_bytes_, max_exp);
  }

  if (st != LOOM_OK || decode_step_routed_.empty()) {
    decode_step_routed_.clear();
    return;
  }

  hotset_.record_warmup_batch(total_len, decode_step_routed_);
  decode_step_routed_.clear();
  decode_step_routed_.shrink_to_fit();
  decode_step_routed_.reserve(static_cast<size_t>(active_num_layers_) * cfg_.num_experts_per_tok * 8u);

  /* Selectively retain already-resident L2 frames that belong to the newly chosen top L1+L2 hotset
   * (avoiding ~15-20 GiB of redundant NVMe re-reads!) while evicting cold warmup frames & keeping DSpark! */
  if (shuttle_.is_experts_l3_tiered()) {
    constexpr float kHotsetL2FillFrac = 0.84f;
    const uint32_t l1_budget =
        (expert_cache_.capacity_slots() > expert_cache_.used_slots())
            ? (expert_cache_.capacity_slots() - expert_cache_.used_slots())
            : 0u;
    const uint32_t unprotected_l2 = shuttle_.unprotected_l2_capacity();
    const uint32_t l2_budget =
        static_cast<uint32_t>(std::floor(static_cast<double>(unprotected_l2) * kHotsetL2FillFrac));
    std::vector<blocks::GpuExpertCache::HotnessEntry> plan;
    hotset_.export_skew_aware(plan, 0u, active_num_layers_, l1_budget, l2_budget, 12u, 24u);
    const size_t total_gids = static_cast<size_t>(active_num_layers_ + active_mtp_layers_) * cfg_.n_routed_experts;
    std::vector<uint8_t> keep_gids(total_gids, 0u);
    const size_t keep_n = std::min<size_t>(plan.size(), static_cast<size_t>(l1_budget) + l2_budget);
    for (size_t i = 0; i < keep_n; ++i) {
      const size_t gid = static_cast<size_t>(plan[i].layer_id) * cfg_.n_routed_experts + plan[i].expert_id;
      if (gid < keep_gids.size()) keep_gids[gid] = 1u;
    }
    shuttle_.evict_unprotected_l2_frames(&keep_gids);
  }

  uint32_t pre_l1 = 0, pre_l2 = 0;
  if (apply_hotset_preload(pre_l1, pre_l2)) {
    hotset_preloaded_l1_ = pre_l1;
    hotset_preloaded_l2_ = pre_l2;
  }
  (void)hotset_.save();

  /* Reset warmup probe counters so user traffic starts with pristine telemetry. */
  expert_cache_.reset_stats();
  total_l1_hits_ = 0;
  total_l2_hits_ = 0;
  total_l3_misses_ = 0;
  prefix_cache_hits_ = 0;
  prefix_cache_misses_ = 0;
  prefix_cache_tokens_saved_ = 0;

  const double elapsed_s = static_cast<double>(pal::monotonic_ns() - t0) / 1e9;
  std::fprintf(stderr,
               "[LoomInfer] Cold-start self-warmup: %u probe tokens -> promoted L1=%u L2=%u hot experts in %.1fs\n",
               total_len, pre_l1, pre_l2, elapsed_s);
}

LoomStatus Dsv41FlashModel::init_sequence_kv(Dsv41SequenceState& seq) {
  const size_t win_row_b = loom_dsv41_mxfp8_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim));
  const size_t ckv_row_b = loom_dsv41_nvfp4_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim));
  const size_t ik_row_b = loom_dsv41_mxfp4_kv_row_bytes(static_cast<int32_t>(cfg_.index_head_dim));
  const size_t win_bytes = static_cast<size_t>(cfg_.sliding_window) * win_row_b;
  /* Compute exact initial per-sequence packed KV footprint (~8.4 MiB vs 25.4 MiB BF16!) and proactively
   * shrink L1 expert cache if needed so VRAM stays strictly below the 29.2 GiB WDDM eviction cliff! */
  uint64_t est_seq_bytes =
      static_cast<uint64_t>(active_num_layers_ + active_mtp_layers_) * static_cast<uint64_t>(win_bytes);
  for (uint32_t lid : cfg_.kv_source_layer_ids) {
    if (lid >= active_num_layers_) continue;
    const uint32_t ratio = std::max<uint32_t>(cfg_.compress_ratio_for(lid), 1u);
    const int32_t max_slots = (max_seq_len_ + static_cast<int32_t>(ratio) - 1) / static_cast<int32_t>(ratio) + 16;
    const int32_t init_slots = std::min<int32_t>(max_slots, 4096);
    est_seq_bytes += static_cast<uint64_t>(init_slots) * static_cast<uint64_t>(ckv_row_b + ik_row_b);
    if (ratio > 1u) est_seq_bytes += static_cast<uint64_t>(cfg_.head_dim) * 8ULL;
  }
  if (active_mtp_layers_ > 0 && !cfg_.dspark_target_layer_ids.empty()) {
    est_seq_bytes += static_cast<uint64_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size * 2ULL;
  }
  if (est_seq_bytes > 0 && expert_cache_.capacity_slots() > 0) {
    drain_pending_dualbus_dma();
    drain_pending_la();
    drain_pending_promote();
    if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
    shuttle_.ensure_l1_capacity(est_seq_bytes, memory::ObjectClass::kKvBlock,
                                expert_cache_, compute_stream_, &vram_used_bytes_);
  }

  seq.window_kv.resize(active_num_layers_);
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    if (!seq.window_kv[l].alloc(win_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    loom_cuda_memset(compute_stream_, seq.window_kv[l].ptr, 0, win_bytes);
  }
  seq.mtp_window_kv.resize(active_mtp_layers_);
  for (uint32_t m = 0; m < active_mtp_layers_; ++m) {
    if (!seq.mtp_window_kv[m].alloc(win_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
    loom_cuda_memset(compute_stream_, seq.mtp_window_kv[m].ptr, 0, win_bytes);
  }

  seq.kv_sources.clear();
  for (uint32_t lid : cfg_.kv_source_layer_ids) {
    if (lid >= active_num_layers_) continue;
    Dsv41KvSourceState ks{};
    ks.layer_id = lid;
    ks.compress_ratio = cfg_.compress_ratio_for(lid);
    const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
    const int32_t max_slots = (max_seq_len_ + ratio - 1) / ratio + 16;
    /* Start compact (~5.6 MiB/seq = 8K tokens packed NVFP4+MXFP4!) and grow dynamically on demand up to 1M! */
    ks.cap_slots = std::min<int32_t>(max_slots, 4096);
    ks.valid_slots = 0;
    if (!ks.compress_kv.alloc(static_cast<size_t>(ks.cap_slots) * ckv_row_b, &vram_used_bytes_) ||
        !ks.index_k.alloc(static_cast<size_t>(ks.cap_slots) * ik_row_b, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (ks.compress_ratio > 1) {
      if (!ks.comp_state_kv.alloc(cfg_.head_dim * 4, &vram_used_bytes_) ||
          !ks.comp_state_sc.alloc(cfg_.head_dim * 4, &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      loom_cuda_memset(compute_stream_, ks.comp_state_kv.ptr, 0, cfg_.head_dim * 4);
      loom_cuda_memset(compute_stream_, ks.comp_state_sc.ptr, 0, cfg_.head_dim * 4);
    }
    seq.kv_sources.push_back(std::move(ks));
  }

  if (active_mtp_layers_ > 0 && !cfg_.dspark_target_layer_ids.empty()) {
    const size_t mh_bytes = cfg_.dspark_target_layer_ids.size() * cfg_.hidden_size * 2;
    if (!seq.dspark_last_main_hidden.alloc(mh_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  }
  return LOOM_OK;
}

LoomStatus Dsv41FlashModel::ensure_seq_kv(Dsv41SequenceState& seq, int32_t needed_pos) {
  if (needed_pos <= 0) return LOOM_OK;
  const size_t ckv_row = loom_dsv41_nvfp4_kv_row_bytes(static_cast<int32_t>(cfg_.head_dim));
  const size_t ik_row = loom_dsv41_mxfp4_kv_row_bytes(static_cast<int32_t>(cfg_.index_head_dim));
  uint64_t total_delta = 0;
  uint64_t max_copy_transient = 0;
  bool any_grow = false;
  for (const auto& ks : seq.kv_sources) {
    const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
    const int32_t need_slots = needed_pos / ratio + 16;
    if (need_slots > ks.cap_slots) {
      any_grow = true;
      const int32_t max_slots = (max_seq_len_ + ratio - 1) / ratio + 16;
      const int32_t grown = (ks.cap_slots >= 65536)
                                ? (ks.cap_slots + 65536)
                                : std::max<int32_t>(4096, ks.cap_slots * 2);
      const int32_t new_cap = std::min<int32_t>(max_slots, std::max<int32_t>(need_slots, grown));
      const uint64_t row_b = static_cast<uint64_t>(ckv_row + ik_row);
      total_delta += static_cast<uint64_t>(new_cap - ks.cap_slots) * row_b;
      if (ks.valid_slots > 0) {
        max_copy_transient = std::max(max_copy_transient, static_cast<uint64_t>(ks.cap_slots) * row_b);
      }
    }
  }
  if (!any_grow) return LOOM_OK;

  drain_pending_dualbus_dma();
  drain_pending_la();
  drain_pending_promote();
  if (compute_stream_) loom_cuda_stream_sync(compute_stream_);
  if (total_delta + max_copy_transient > 0 && expert_cache_.capacity_slots() > 0) {
    shuttle_.ensure_l1_capacity(total_delta + max_copy_transient, memory::ObjectClass::kKvBlock,
                                expert_cache_, compute_stream_, &vram_used_bytes_);
  }

  for (auto& ks : seq.kv_sources) {
    const int32_t ratio = static_cast<int32_t>(std::max<uint32_t>(ks.compress_ratio, 1u));
    const int32_t need_slots = needed_pos / ratio + 16;
    if (need_slots <= ks.cap_slots) continue;
    const int32_t max_slots = (max_seq_len_ + ratio - 1) / ratio + 16;
    if (need_slots > max_slots) return LOOM_ERR_INVALID_ARG;
    const int32_t grown = (ks.cap_slots >= 65536)
                              ? (ks.cap_slots + 65536)
                              : std::max<int32_t>(4096, ks.cap_slots * 2);
    const int32_t new_cap = std::min<int32_t>(max_slots, std::max<int32_t>(need_slots, grown));

    /* When empty (fresh 1M prefill), release old small buffers BEFORE allocating to eliminate 2x peak! */
    if (ks.valid_slots == 0) {
      ks.compress_kv.reset();
      ks.index_k.reset();
      ks.cap_slots = 0;
    }
    DevBuf new_ckv, new_ik;
    if (!new_ckv.alloc(static_cast<size_t>(new_cap) * ckv_row, &vram_used_bytes_) ||
        !new_ik.alloc(static_cast<size_t>(new_cap) * ik_row, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (ks.valid_slots > 0) {
      const size_t copy_slots = static_cast<size_t>(ks.valid_slots);
      if (loom_cuda_memcpy_d2d(compute_stream_, new_ckv.ptr, ks.compress_kv.ptr, copy_slots * ckv_row) != 0 ||
          loom_cuda_memcpy_d2d(compute_stream_, new_ik.ptr, ks.index_k.ptr, copy_slots * ik_row) != 0) {
        return LOOM_ERR_CUDA;
      }
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    ks.compress_kv = std::move(new_ckv);
    ks.index_k = std::move(new_ik);
    ks.cap_slots = new_cap;
  }

  /* Old compress_kv / index_k pointers were captured inside per-layer CUDA Graphs -> recapture cleanly! */
  invalidate_seq_graphs(seq);
  return LOOM_OK;
}

std::unique_ptr<ILoomModel> create_dsv41_flash_model() {
  return std::make_unique<Dsv41FlashModel>();
}

}  // namespace loom
