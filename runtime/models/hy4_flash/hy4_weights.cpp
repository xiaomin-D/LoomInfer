#include "models/hy4_flash/hy4_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace loom {

using runtime::f32_to_bf16_rn_host;
using runtime::read_f32_scalar;

namespace {

template <typename Fn>
void for_each_layer_devbuf(Hy4LayerGpu& lg, Fn&& fn) {
  fn(lg.engram.lookup_norm);
  fn(lg.engram.proj_weight.bf16);
  fn(lg.engram.proj_weight.fp8);
  fn(lg.engram.proj_weight.fp8_scales);
  fn(lg.engram.proj_bias);
  fn(lg.engram.key_norm);
  fn(lg.engram.query_norm);
  fn(lg.engram.hc_scales);
  fn(lg.engram.pre_gamma);

  fn(lg.hc_attn.hc_fn);
  fn(lg.hc_attn.hc_scale);
  fn(lg.hc_attn.hc_base);
  fn(lg.hc_mlp.hc_fn);
  fn(lg.hc_mlp.hc_scale);
  fn(lg.hc_mlp.hc_base);
  fn(lg.input_layernorm);
  fn(lg.post_attention_layernorm);

  fn(lg.q_a_proj.bf16);
  fn(lg.q_a_proj.fp8);
  fn(lg.q_a_proj.fp8_scales);
  fn(lg.q_a_layernorm);
  fn(lg.q_b_proj.bf16);
  fn(lg.q_b_proj.fp8);
  fn(lg.q_b_proj.fp8_scales);
  fn(lg.kv_a_proj.bf16);
  fn(lg.kv_a_proj.fp8);
  fn(lg.kv_a_proj.fp8_scales);
  fn(lg.kv_a_layernorm);
  fn(lg.kv_b_proj.bf16);
  fn(lg.kv_b_proj.w_uk_t_fp8);
  fn(lg.kv_b_proj.w_uk_t_scales);
  fn(lg.kv_b_proj.w_uv_fp8);
  fn(lg.kv_b_proj.w_uv_scales);
  fn(lg.learnable_sink);
  fn(lg.linear_gate.bf16);
  fn(lg.linear_gate.fp8);
  fn(lg.linear_gate.fp8_scales);
  fn(lg.o_proj.bf16);
  fn(lg.o_proj.fp8);
  fn(lg.o_proj.fp8_scales);
  fn(lg.post_proj_norm);

  fn(lg.indexer.token_key_proj);
  fn(lg.indexer.token_key_norm);
  fn(lg.indexer.key_val_proj);
  fn(lg.indexer.key_gate_proj);
  fn(lg.indexer.intra_group_ape);
  fn(lg.indexer.key_norm);
  fn(lg.indexer.query_proj);
  fn(lg.indexer.head_weight_proj);

  fn(lg.dense_gate.weight);
  fn(lg.dense_gate.scale_swizzled);
  fn(lg.dense_up.weight);
  fn(lg.dense_up.scale_swizzled);
  fn(lg.dense_down.weight);
  fn(lg.dense_down.scale_swizzled);
  fn(lg.dense_gate_lin.bf16);
  fn(lg.dense_gate_lin.fp8);
  fn(lg.dense_gate_lin.fp8_scales);
  fn(lg.dense_up_lin.bf16);
  fn(lg.dense_up_lin.fp8);
  fn(lg.dense_up_lin.fp8_scales);
  fn(lg.dense_down_lin.bf16);
  fn(lg.dense_down_lin.fp8);
  fn(lg.dense_down_lin.fp8_scales);
  fn(lg.post_fc2_norm);

  fn(lg.router_weight);
  fn(lg.router_bias);
  fn(lg.routed_down_proj.bf16);
  fn(lg.routed_down_proj.fp8);
  fn(lg.routed_down_proj.fp8_scales);
  fn(lg.routed_up_proj.bf16);
  fn(lg.routed_up_proj.fp8);
  fn(lg.routed_up_proj.fp8_scales);
  fn(lg.shared_gate.weight);
  fn(lg.shared_gate.scale_swizzled);
  fn(lg.shared_up.weight);
  fn(lg.shared_up.scale_swizzled);
  fn(lg.shared_down.weight);
  fn(lg.shared_down.scale_swizzled);
  fn(lg.shared_gate_lin.bf16);
  fn(lg.shared_gate_lin.fp8);
  fn(lg.shared_gate_lin.fp8_scales);
  fn(lg.shared_up_lin.bf16);
  fn(lg.shared_up_lin.fp8);
  fn(lg.shared_up_lin.fp8_scales);
  fn(lg.shared_down_lin.bf16);
  fn(lg.shared_down_lin.fp8);
  fn(lg.shared_down_lin.fp8_scales);
  fn(lg.combine_output_norm);
}

}  // namespace

LoomStatus Hy4FlashModel::upload_tensor(const std::string& name, DevBuf& dst, bool required) {
  const auto* meta = loader_.find_tensor(name);
  const void* ptr = loader_.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    if (!required) return LOOM_OK;
    std::fprintf(stderr, "[Loom][Hy4Flash] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (!dst.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_)) {
    std::fprintf(stderr, "[Loom][Hy4Flash] VRAM alloc/upload failed for %s (%llu bytes)\n",
                 name.c_str(), static_cast<unsigned long long>(meta->nbytes));
    return LOOM_ERR_OOM_VRAM;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_nvfp4_proj(const std::string& prefix, Nvfp4GpuWeight& dst) {
  const auto* wm = loader_.find_tensor(prefix + ".weight");
  const auto* sm = loader_.find_tensor(prefix + ".weight_scale");
  const auto* s2m = loader_.find_tensor(prefix + ".weight_scale_2");
  const auto* inm = loader_.find_tensor(prefix + ".input_scale");
  const void* wp = loader_.tensor_mmap_ptr(prefix + ".weight");
  const void* sp = loader_.tensor_mmap_ptr(prefix + ".weight_scale");
  const void* s2p = loader_.tensor_mmap_ptr(prefix + ".weight_scale_2");
  const void* inp = loader_.tensor_mmap_ptr(prefix + ".input_scale");
  if (!wm || !sm || !s2m || !inm || !wp || !sp || !s2p || !inp || wm->shape.size() != 2 ||
      wm->shape[0] <= 0 || wm->shape[0] > INT32_MAX ||
      wm->shape[1] <= 0 || wm->shape[1] > INT32_MAX / 2 ||
      wm->dtype != blocks::SafetensorDType::kU8 ||
      sm->dtype != blocks::SafetensorDType::kF8_E4M3 ||
      s2m->dtype != blocks::SafetensorDType::kF32 || s2m->nbytes != sizeof(float) ||
      inm->dtype != blocks::SafetensorDType::kF32 || inm->nbytes != sizeof(float)) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Incomplete or invalid NVFP4 projection: %s\n", prefix.c_str());
    return LOOM_ERR_IO;
  }
  dst.out_n = static_cast<int32_t>(wm->shape[0]);
  dst.in_k = static_cast<int32_t>(wm->shape[1] * 2);
  if ((dst.in_k % 16) != 0 || sm->shape.size() != 2 ||
      sm->shape[0] != dst.out_n || sm->shape[1] != dst.in_k / 16 ||
      wm->nbytes != static_cast<uint64_t>(dst.out_n) * static_cast<uint64_t>(wm->shape[1]) ||
      sm->nbytes != static_cast<uint64_t>(dst.out_n) * static_cast<uint64_t>(dst.in_k / 16)) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Invalid NVFP4 weight/scale shape: %s\n", prefix.c_str());
    return LOOM_ERR_IO;
  }
  dst.weight_scale_2 = read_f32_scalar(s2p);
  dst.input_scale = read_f32_scalar(inp);

  if (!dst.weight.upload(wp, static_cast<size_t>(wm->nbytes), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  DevBuf tmp_lin;
  if (!tmp_lin.upload(sp, static_cast<size_t>(sm->nbytes))) return LOOM_ERR_OOM_VRAM;
  const size_t swiz_bytes = loom_cuda_nvfp4_sf_bytes(dst.out_n, dst.in_k);
  if (!dst.scale_swizzled.alloc(swiz_bytes, &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  if (loom_cuda_swizzle_e4m3_scales(nullptr, tmp_lin.ptr, dst.scale_swizzled.ptr, dst.out_n, dst.in_k) != 0) {
    return LOOM_ERR_CUDA;
  }
  if (loom_cuda_device_sync() != 0) return LOOM_ERR_CUDA;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_stacked_bf16(const std::vector<std::string>& names, DevBuf& dst) {
  std::vector<uint8_t> host;
  for (const auto& n : names) {
    const auto* meta = loader_.find_tensor(n);
    const void* ptr = loader_.tensor_mmap_ptr(n);
    if (!meta || !ptr) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Missing stacked tensor: %s\n", n.c_str());
      return LOOM_ERR_IO;
    }
    const size_t old_sz = host.size();
    host.resize(old_sz + static_cast<size_t>(meta->nbytes));
    std::memcpy(host.data() + old_sz, ptr, static_cast<size_t>(meta->nbytes));
  }
  if (!dst.upload(host.data(), host.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_mlp_proj(const std::string& prefix,
                                          Nvfp4GpuWeight& nvfp4_dst,
                                          DenseLinearWeight& lin_dst,
                                          DevBuf& tmp_stage) {
  if (loader_.find_tensor(prefix + ".weight_scale_2") != nullptr) {
    return upload_nvfp4_proj(prefix, nvfp4_dst);
  }
  return upload_dense_linear(prefix + ".weight", lin_dst, tmp_stage);
}

LoomStatus Hy4FlashModel::upload_dense_linear(const std::string& name, DenseLinearWeight& dst, DevBuf& tmp_stage) {
  dst.fp8_block128 = false;
  const auto* meta = loader_.find_tensor(name);
  const void* ptr = loader_.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (meta->shape.size() == 2) {
    if (meta->shape[0] <= 0 || meta->shape[0] > INT32_MAX ||
        meta->shape[1] <= 0 || meta->shape[1] > INT32_MAX) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Invalid 2D matrix dimensions for %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    dst.out_n = static_cast<int32_t>(meta->shape[0]);
    dst.in_k = static_cast<int32_t>(meta->shape[1]);
  }
  /* Native block-128x128 FP8 E4M3 weights (Hy4.1-Flash compressed-tensors: F8_E4M3 + BF16 .weight_scale). */
  if (meta->dtype == blocks::SafetensorDType::kF8_E4M3 && meta->shape.size() == 2) {
    if (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE || !hy4_ops_->gemm_fp8_block128_bf16) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Missing FP8 block-128 GEMM for %s\n", name.c_str());
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    if (meta->nbytes != static_cast<uint64_t>(dst.out_n) * static_cast<uint64_t>(dst.in_k)) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Invalid FP8 byte size for %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    const std::string pfx = (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0)
                                ? name.substr(0, name.size() - 7)
                                : name;
    const auto* smeta = loader_.find_tensor(pfx + ".weight_scale");
    const void* sptr = loader_.tensor_mmap_ptr(pfx + ".weight_scale");
    if (!smeta || !sptr) {
      smeta = loader_.find_tensor(pfx + ".weight_scale_inv");
      sptr = loader_.tensor_mmap_ptr(pfx + ".weight_scale_inv");
    }
    const int64_t sn = (static_cast<int64_t>(dst.out_n) + 127) / 128;
    const int64_t sk = (static_cast<int64_t>(dst.in_k) + 127) / 128;
    if (!smeta || !sptr || smeta->shape.size() != 2 || smeta->shape[0] != sn || smeta->shape[1] != sk ||
        smeta->nbytes != static_cast<uint64_t>(sn) * static_cast<uint64_t>(sk) *
                             blocks::safetensor_dtype_size(smeta->dtype)) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Missing or invalid block-128 scale for FP8 tensor: %s\n", name.c_str());
      return LOOM_ERR_IO;
    }
    if (!dst.fp8.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (smeta->dtype == blocks::SafetensorDType::kBF16) {
      if (!dst.fp8_scales.upload(sptr, static_cast<size_t>(smeta->nbytes), &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    } else if (smeta->dtype == blocks::SafetensorDType::kF32) {
      const size_t n_sc = static_cast<size_t>(sn) * static_cast<size_t>(sk);
      std::vector<uint16_t> bf16_sc(n_sc);
      const auto* fsrc = static_cast<const float*>(sptr);
      for (size_t i = 0; i < n_sc; ++i) bf16_sc[i] = f32_to_bf16_rn_host(fsrc[i]);
      if (!dst.fp8_scales.upload(bf16_sc.data(), n_sc * sizeof(uint16_t), &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
    } else {
      std::fprintf(stderr, "[Loom][Hy4Flash] Unsupported FP8 block-128 scale dtype for %s\n", name.c_str());
      return LOOM_ERR_UNSUPPORTED_MODEL;
    }
    dst.fp8_block128 = true;
    return LOOM_OK;
  }
  if (!meta->is_bf16_matrix()) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Expected BF16 matrix for %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (use_fp8_backbone_ && dst.out_n >= 128 && dst.in_k >= 128 && (dst.in_k & 15) == 0) {
    if (tmp_stage.bytes < static_cast<size_t>(meta->nbytes)) {
      if (!tmp_stage.alloc(static_cast<size_t>(meta->nbytes))) return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(compute_stream_, tmp_stage.ptr, ptr, static_cast<size_t>(meta->nbytes)) != 0) {
      return LOOM_ERR_CUDA;
    }
    const size_t fp8_bytes = static_cast<size_t>(dst.out_n) * static_cast<size_t>(dst.in_k);
    const size_t sc_bytes = static_cast<size_t>(dst.out_n) * sizeof(float);
    if (!dst.fp8.alloc(fp8_bytes, &vram_used_bytes_) || !dst.fp8_scales.alloc(sc_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (hy4_ops_->quantize_bf16_to_fp8_rowwise(compute_stream_, tmp_stage.ptr, dst.out_n, dst.in_k, dst.fp8.ptr, static_cast<float*>(dst.fp8_scales.ptr)) != 0) {
      return LOOM_ERR_CUDA;
    }
    if (loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;
    return LOOM_OK;
  }
  if (!dst.bf16.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_stacked_dense_linear(const std::vector<std::string>& names,
                                                       int32_t rows_per_matrix,
                                                       int32_t common_k,
                                                       DenseLinearWeight& dst,
                                                       DevBuf& tmp_stage) {
  if (rows_per_matrix <= 0 || common_k <= 0 || names.empty() ||
      names.size() > static_cast<size_t>(INT32_MAX / rows_per_matrix)) return LOOM_ERR_IO;
  const int32_t total_n = static_cast<int32_t>(names.size()) * rows_per_matrix;
  std::vector<uint8_t> host;
  for (const auto& n : names) {
    const auto* meta = loader_.find_tensor(n);
    const void* ptr = loader_.tensor_mmap_ptr(n);
    if (!meta || !ptr) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Missing stacked tensor: %s\n", n.c_str());
      return LOOM_ERR_IO;
    }
    if (!meta->is_bf16_matrix() || meta->shape[0] != rows_per_matrix || meta->shape[1] != common_k) {
      std::fprintf(stderr, "[Loom][Hy4Flash] Invalid stacked BF16 matrix: %s\n", n.c_str());
      return LOOM_ERR_IO;
    }
    if (host.empty()) host.reserve(names.size() * meta->nbytes);
    const size_t old_sz = host.size();
    host.resize(old_sz + static_cast<size_t>(meta->nbytes));
    std::memcpy(host.data() + old_sz, ptr, static_cast<size_t>(meta->nbytes));
  }
  dst.out_n = total_n;
  dst.in_k = common_k;
  if (use_fp8_backbone_ && total_n >= 128 && common_k >= 128 && (common_k & 15) == 0) {
    if (tmp_stage.bytes < host.size()) {
      if (!tmp_stage.alloc(host.size())) return LOOM_ERR_OOM_VRAM;
    }
    if (loom_cuda_memcpy_h2d(compute_stream_, tmp_stage.ptr, host.data(), host.size()) != 0) {
      return LOOM_ERR_CUDA;
    }
    const size_t fp8_bytes = static_cast<size_t>(total_n) * static_cast<size_t>(common_k);
    const size_t sc_bytes = static_cast<size_t>(total_n) * sizeof(float);
    if (!dst.fp8.alloc(fp8_bytes, &vram_used_bytes_) || !dst.fp8_scales.alloc(sc_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (hy4_ops_->quantize_bf16_to_fp8_rowwise(compute_stream_, tmp_stage.ptr, total_n, common_k, dst.fp8.ptr, static_cast<float*>(dst.fp8_scales.ptr)) != 0 ||
        loom_cuda_stream_sync(compute_stream_) != 0) {
      return LOOM_ERR_CUDA;
    }
    return LOOM_OK;
  }
  if (!dst.bf16.upload(host.data(), host.size(), &vram_used_bytes_)) return LOOM_ERR_OOM_VRAM;
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_kv_b_proj(const std::string& name,
                            int32_t num_heads,
                            int32_t qk_nope_dim,
                            int32_t v_head_dim,
                            int32_t kv_rank,
                            KvBProjWeight& dst,
                            DevBuf& tmp_stage) {
  const auto* meta = loader_.find_tensor(name);
  const void* ptr = loader_.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (num_heads <= 0 || qk_nope_dim <= 0 || v_head_dim <= 0 || kv_rank <= 0) {
    return LOOM_ERR_INVALID_ARG;
  }
  const int64_t expected_rows =
      static_cast<int64_t>(num_heads) * (static_cast<int64_t>(qk_nope_dim) + static_cast<int64_t>(v_head_dim));
  const int64_t expected_cols = static_cast<int64_t>(kv_rank);
  if (!meta->is_bf16_matrix() || meta->shape[0] != expected_rows || meta->shape[1] != expected_cols) {
    std::fprintf(stderr,
                 "[Loom][Hy4Flash] Invalid BF16 KV projection %s: expected 2D BF16 [%lld, %lld]\n",
                 name.c_str(), static_cast<long long>(expected_rows), static_cast<long long>(expected_cols));
    return LOOM_ERR_IO;
  }
  const bool can_fp8 = use_fp8_backbone_ && use_kv_b_fp8_ &&
                       ((qk_nope_dim & 15) == 0) && ((kv_rank & 15) == 0);
  if (!can_fp8) {
    if (!dst.bf16.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  }

  const auto* src = static_cast<const uint16_t*>(ptr);
  const size_t head_stride = static_cast<size_t>(qk_nope_dim + v_head_dim) * static_cast<size_t>(kv_rank);

  /* 1. Pack & pre-transpose W_uk^T [H, KV_RANK, NOPE] -> row-wise FP8 E4M3. */
  const size_t uk_elems = static_cast<size_t>(num_heads) * static_cast<size_t>(kv_rank) * static_cast<size_t>(qk_nope_dim);
  std::vector<uint16_t> h_uk_t(uk_elems);
  for (int32_t h = 0; h < num_heads; ++h) {
    const uint16_t* s_h = src + static_cast<size_t>(h) * head_stride;
    uint16_t* d_h = h_uk_t.data() + static_cast<size_t>(h) * kv_rank * qk_nope_dim;
    for (int32_t r = 0; r < qk_nope_dim; ++r) {
      const uint16_t* s_row = s_h + static_cast<size_t>(r) * kv_rank;
      for (int32_t c = 0; c < kv_rank; ++c) {
        d_h[static_cast<size_t>(c) * qk_nope_dim + r] = s_row[c];
      }
    }
  }
  const size_t uk_bf16_bytes = uk_elems * sizeof(uint16_t);
  if (tmp_stage.bytes < uk_bf16_bytes) {
    if (!tmp_stage.alloc(uk_bf16_bytes)) return LOOM_ERR_OOM_VRAM;
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, tmp_stage.ptr, h_uk_t.data(), uk_bf16_bytes) != 0 ||
      !dst.w_uk_t_fp8.alloc(uk_elems, &vram_used_bytes_) ||
      !dst.w_uk_t_scales.alloc(static_cast<size_t>(num_heads) * kv_rank * sizeof(float), &vram_used_bytes_) ||
      hy4_ops_->quantize_bf16_to_fp8_rowwise(compute_stream_, tmp_stage.ptr, num_heads * kv_rank, qk_nope_dim, dst.w_uk_t_fp8.ptr, static_cast<float*>(dst.w_uk_t_scales.ptr)) != 0 ||
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }

  /* 2. Pack contiguous W_uv [H, VDIM, KV_RANK] -> row-wise FP8 E4M3. */
  const size_t uv_elems = static_cast<size_t>(num_heads) * static_cast<size_t>(v_head_dim) * static_cast<size_t>(kv_rank);
  std::vector<uint16_t> h_uv(uv_elems);
  const size_t uv_head_elems = static_cast<size_t>(v_head_dim) * static_cast<size_t>(kv_rank);
  for (int32_t h = 0; h < num_heads; ++h) {
    const uint16_t* s_h = src + static_cast<size_t>(h) * head_stride + static_cast<size_t>(qk_nope_dim) * kv_rank;
    uint16_t* d_h = h_uv.data() + static_cast<size_t>(h) * uv_head_elems;
    std::memcpy(d_h, s_h, uv_head_elems * sizeof(uint16_t));
  }
  const size_t uv_bf16_bytes = uv_elems * sizeof(uint16_t);
  if (tmp_stage.bytes < uv_bf16_bytes) {
    if (!tmp_stage.alloc(uv_bf16_bytes)) return LOOM_ERR_OOM_VRAM;
  }
  if (loom_cuda_memcpy_h2d(compute_stream_, tmp_stage.ptr, h_uv.data(), uv_bf16_bytes) != 0 ||
      !dst.w_uv_fp8.alloc(uv_elems, &vram_used_bytes_) ||
      !dst.w_uv_scales.alloc(static_cast<size_t>(num_heads) * v_head_dim * sizeof(float), &vram_used_bytes_) ||
      hy4_ops_->quantize_bf16_to_fp8_rowwise(compute_stream_, tmp_stage.ptr, num_heads * v_head_dim, kv_rank, dst.w_uv_fp8.ptr, static_cast<float*>(dst.w_uv_scales.ptr)) != 0 ||
      loom_cuda_stream_sync(compute_stream_) != 0) {
    return LOOM_ERR_CUDA;
  }
  return LOOM_OK;
}

LoomStatus Hy4FlashModel::upload_lm_head(DevBuf& tmp_stage) {
  const std::string name = "lm_head.weight";
  const auto* meta = loader_.find_tensor(name);
  const void* ptr = loader_.tensor_mmap_ptr(name);
  if (!meta || !ptr) {
    std::fprintf(stderr, "[Loom][Hy4Flash] Missing required tensor: %s\n", name.c_str());
    return LOOM_ERR_IO;
  }
  if (use_f32_lm_head_) {
    if (!lm_head_.upload(ptr, static_cast<size_t>(meta->nbytes), &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  }
  const bool want_fp8 = use_fp8_lm_head_ && meta->shape.size() == 2 &&
                        meta->shape[0] >= 128 && meta->shape[1] >= 128 && ((meta->shape[1] & 15) == 0);
  auto finalize_bf16_buf = [&](const void* bf16_host, size_t bf16_bytes) -> LoomStatus {
    if (want_fp8) {
      const int32_t vn = static_cast<int32_t>(meta->shape[0]);
      const int32_t vk = static_cast<int32_t>(meta->shape[1]);
      lm_head_fp8_.out_n = vn;
      lm_head_fp8_.in_k = vk;
      if (tmp_stage.bytes < bf16_bytes) {
        if (!tmp_stage.alloc(bf16_bytes)) return LOOM_ERR_OOM_VRAM;
      }
      if (loom_cuda_memcpy_h2d(compute_stream_, tmp_stage.ptr, bf16_host, bf16_bytes) != 0) {
        return LOOM_ERR_CUDA;
      }
      if (!lm_head_fp8_.fp8.alloc(static_cast<size_t>(vn) * static_cast<size_t>(vk), &vram_used_bytes_) ||
          !lm_head_fp8_.fp8_scales.alloc(static_cast<size_t>(vn) * sizeof(float), &vram_used_bytes_)) {
        return LOOM_ERR_OOM_VRAM;
      }
      if (hy4_ops_->quantize_bf16_to_fp8_rowwise(compute_stream_, tmp_stage.ptr, vn, vk, lm_head_fp8_.fp8.ptr, static_cast<float*>(lm_head_fp8_.fp8_scales.ptr)) != 0 ||
          loom_cuda_stream_sync(compute_stream_) != 0) {
        return LOOM_ERR_CUDA;
      }
      return LOOM_OK;
    }
    if (!lm_head_bf16_.upload(bf16_host, bf16_bytes, &vram_used_bytes_)) {
      return LOOM_ERR_OOM_VRAM;
    }
    return LOOM_OK;
  };

  if (meta->dtype == blocks::SafetensorDType::kBF16) {
    return finalize_bf16_buf(ptr, static_cast<size_t>(meta->nbytes));
  }
  if (meta->dtype == blocks::SafetensorDType::kF32) {
    const size_t n_elems = static_cast<size_t>(meta->nbytes / sizeof(float));
    std::vector<uint16_t> bf16(n_elems);
    const auto* src = static_cast<const float*>(ptr);
    constexpr size_t kThreads = 8;
    std::vector<std::thread> ths;
    ths.reserve(kThreads);
    for (size_t t = 0; t < kThreads; ++t) {
      const size_t beg = (n_elems * t) / kThreads;
      const size_t end = (n_elems * (t + 1)) / kThreads;
      ths.emplace_back([src, &bf16, beg, end]() {
        for (size_t i = beg; i < end; ++i) {
          bf16[i] = f32_to_bf16_rn_host(src[i]);
        }
      });
    }
    for (auto& th : ths) th.join();
    return finalize_bf16_buf(bf16.data(), bf16.size() * sizeof(uint16_t));
  }
  return upload_tensor(name, lm_head_);
}

void Hy4FlashModel::bind_layer_blob(uint32_t layer_id, void* l1_base) {
  if (layer_id >= layers_.size() || layer_id >= layer_blob_fields_.size()) return;
  const auto& fields = layer_blob_fields_[layer_id];
  size_t idx = 0;
  for_each_layer_devbuf(layers_[layer_id], [&](DevBuf& b) {
    if (idx < fields.size()) {
      const auto [off, nbytes] = fields[idx++];
      if (nbytes > 0) {
        b.bind_borrowed(l1_base, off, nbytes);
      } else {
        b.reset();
      }
    }
  });
}

LoomStatus Hy4FlashModel::upload_backbone_weights(bool reserve_for_dfly) {
  LoomStatus st = LOOM_OK;
  DevBuf tmp_fp8_stage; /* Reusable temporary BF16 staging buffer freed automatically at function exit! */
  /* Offload embed_tokens (708 MiB BF16) to zero-copy mapped pinned Host RAM -> frees +190 GPU expert slots
   * at 0-ULP exactness (2.7 us T=1 / 4.4 us T=6 over PCIe 5.0 UVA, 100% CUDA Graph compatible)! */
  bool embed_mapped_ok = false;
  if (use_embed_uva_) {
    const auto* emeta = loader_.find_tensor("model.embed_tokens.weight");
    const void* eptr = loader_.tensor_mmap_ptr("model.embed_tokens.weight");
    if (emeta && eptr && embed_tokens_mapped_.alloc(static_cast<size_t>(emeta->nbytes))) {
      std::memcpy(embed_tokens_mapped_.host_ptr, eptr, static_cast<size_t>(emeta->nbytes));
      embed_mapped_ok = true;
    }
  }
  if (!embed_mapped_ok) {
    if ((st = upload_tensor("model.embed_tokens.weight", embed_tokens_)) != LOOM_OK) return st;
  }
  if ((st = upload_tensor("model.hc_head.hc_head_fn", hc_head_fn_)) != LOOM_OK) return st;
  if ((st = upload_tensor("model.hc_head.hc_head_scale", hc_head_scale_)) != LOOM_OK) return st;
  if ((st = upload_tensor("model.hc_head.hc_head_base", hc_head_base_)) != LOOM_OK) return st;
  if ((st = upload_tensor("model.norm.weight", final_norm_)) != LOOM_OK) return st;
  if ((st = upload_lm_head(tmp_fp8_stage)) != LOOM_OK) return st;
  /* Release huge lm_head staging (~708 MiB) immediately so per-layer staging stays tiny (<=48 MiB). */
  tmp_fp8_stage.reset();

  /* Plan 3-tier Dense/Attention layer placement inside Loom Shuttle before building per-layer blobs! */
  uint64_t est_layers_bytes = 0;
  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    est_layers_bytes += cfg_.is_swa_layer[l] ? (152ULL * 1024 * 1024) : (96ULL * 1024 * 1024);
  }
  uint64_t reserved_for_dfly_kv_scratch = 512ULL << 20;
  if (reserve_for_dfly) {
    reserved_for_dfly_kv_scratch += 860ULL << 20;
    // load_heads also detects a private vocabulary head when the config flag is absent.
    if (const auto* head = loader_.find_tensor("model.dfly_layers.lm_head.weight")) {
      reserved_for_dfly_kv_scratch += head->nbytes;
      if (head->dtype == blocks::SafetensorDType::kF8_E4M3) {
        const uint64_t blocks_n = (static_cast<uint64_t>(cfg_.vocab_size) + 127) / 128;
        const uint64_t blocks_k = (static_cast<uint64_t>(cfg_.hidden_size) + 127) / 128;
        reserved_for_dfly_kv_scratch += blocks_n * blocks_k * sizeof(uint16_t);
      }
    }
  }
  uint64_t l1_layer_budget = 0, l2_layer_budget = 0;
  bool prefer_spill_dsa = false;
  shuttle_.plan_dense_layer_budgets(active_num_layers_, vram_used_bytes_, est_layers_bytes,
                                    192ULL * 1024 * 1024, reserved_for_dfly_kv_scratch,
                                    l1_layer_budget, l2_layer_budget, prefer_spill_dsa);
  if (!shuttle_.init_layer_pager(active_num_layers_, l1_layer_budget, l2_layer_budget,
                                 prefer_spill_dsa, &vram_used_bytes_)) {
    return LOOM_ERR_OOM_VRAM;
  }

  layers_.clear();
  layers_.resize(active_num_layers_);
  layer_blob_fields_.clear();
  layer_blob_fields_.resize(active_num_layers_);
  std::vector<uint8_t> host_layer_blob;

  for (uint32_t l = 0; l < active_num_layers_; ++l) {
    Hy4LayerGpu& lg = layers_[l];
    lg.layer_idx = l;
    lg.is_swa = cfg_.is_swa_layer[l];
    lg.is_dense_mlp = cfg_.is_dense_mlp_layer[l];
    lg.num_heads = lg.is_swa ? cfg_.swa_num_attention_heads : cfg_.num_attention_heads;
    lg.qk_nope_dim = lg.is_swa ? cfg_.swa_qk_nope_head_dim : cfg_.qk_nope_head_dim;
    lg.qk_rope_dim = lg.is_swa ? cfg_.swa_qk_rope_head_dim : cfg_.qk_rope_head_dim;
    lg.v_head_dim = lg.is_swa ? cfg_.swa_v_head_dim : cfg_.v_head_dim;
    lg.sliding_window = lg.is_swa ? cfg_.sliding_window : 0;
    lg.rope_theta = lg.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;

    const std::string pfx = "model.layers." + std::to_string(l);

    /* Optional Engram layer */
    if (engram_hasher_.initialized()) {
      const auto* hcfg = engram_hasher_.find_by_0based_layer(l);
      const auto* eview = loader_.find_engram_layer(l);
      if (hcfg && eview) {
        const int32_t expected_hd =
            (cfg_.engram_n_head_per_ngram > 0) ? (cfg_.engram_n_embed_per_ngram / cfg_.engram_n_head_per_ngram) : 0;
        if (expected_hd <= 0 || eview->embed_dim != expected_hd) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] Layer %u Engram head dim mismatch: checkpoint=%lld config=%d\n",
                       l, static_cast<long long>(eview->embed_dim), expected_hd);
          return LOOM_ERR_IO;
        }
        if (eview->weight_dtype == blocks::SafetensorDType::kBF16 &&
            (hy4_ops_->struct_size < LOOM_EXT_HY4_V2_INT4_SIZE || !hy4_ops_->engram_lookup_norm_bf16)) {
          std::fprintf(stderr, "[Loom][Hy4Flash] Missing BF16 Engram lookup for layer %u\n", l);
          return LOOM_ERR_UNSUPPORTED_MODEL;
        }
        lg.engram.present = true;
        lg.engram.host_view = eview;
        lg.engram.hash_cfg = hcfg;
        const std::string ep = pfx + ".engram_layer";
        std::vector<std::string> lnorms, pweights, pbiases, knorms, qnorms, hcs;
        for (int h = 0; h < engram_hasher_.num_hash_cols(); ++h) {
          lnorms.push_back(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight");
        }
        for (int c = 0; c < cfg_.hc_mult; ++c) {
          pweights.push_back(ep + ".key_projs." + std::to_string(c) + ".weight");
          pbiases.push_back(ep + ".key_projs." + std::to_string(c) + ".bias");
          knorms.push_back(ep + ".norm_key." + std::to_string(c) + ".weight");
          qnorms.push_back(ep + ".norm_query." + std::to_string(c) + ".weight");
          hcs.push_back(ep + ".unified_per_hc_scales." + std::to_string(c));
        }
        pweights.push_back(ep + ".value_proj.weight");
        pbiases.push_back(ep + ".value_proj.bias");

        if ((st = upload_stacked_bf16(lnorms, lg.engram.lookup_norm)) != LOOM_OK) return st;
        const int32_t eng_width = engram_hasher_.num_hash_cols() * expected_hd;
        st = upload_stacked_dense_linear(pweights, cfg_.hidden_size, eng_width, lg.engram.proj_weight, tmp_fp8_stage);
        if (st != LOOM_OK) return st;
        if ((st = upload_stacked_bf16(pbiases, lg.engram.proj_bias)) != LOOM_OK) return st;
        if ((st = upload_stacked_bf16(knorms, lg.engram.key_norm)) != LOOM_OK) return st;
        if ((st = upload_stacked_bf16(qnorms, lg.engram.query_norm)) != LOOM_OK) return st;
        if ((st = upload_stacked_bf16(hcs, lg.engram.hc_scales)) != LOOM_OK) return st;
        if ((st = upload_tensor(ep + ".unified_pre_gamma", lg.engram.pre_gamma)) != LOOM_OK) return st;
      }
    }

    /* iHC pre weights */
    if ((st = upload_tensor(pfx + ".hc_attn_layer.hc_pre.hc_fn", lg.hc_attn.hc_fn)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".hc_attn_layer.hc_pre.hc_scale", lg.hc_attn.hc_scale)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".hc_attn_layer.hc_pre.hc_base", lg.hc_attn.hc_base)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".hc_mlp_layer.hc_pre.hc_fn", lg.hc_mlp.hc_fn)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".hc_mlp_layer.hc_pre.hc_scale", lg.hc_mlp.hc_scale)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".hc_mlp_layer.hc_pre.hc_base", lg.hc_mlp.hc_base)) != LOOM_OK) return st;

    /* Layer norms */
    if ((st = upload_tensor(pfx + ".input_layernorm.weight", lg.input_layernorm)) != LOOM_OK) return st;
    if ((st = upload_tensor(pfx + ".post_attention_layernorm.weight", lg.post_attention_layernorm)) != LOOM_OK)
      return st;

    /* Self-Attention */
    auto check_linear_dims = [&](const DenseLinearWeight& w, int32_t exp_n, int32_t exp_k, const char* label) -> LoomStatus {
      if (w.out_n != exp_n || w.in_k != exp_k) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] Layer %u %s shape mismatch: got [%d, %d], expected [%d, %d]\n",
                     l, label, w.out_n, w.in_k, exp_n, exp_k);
        return LOOM_ERR_IO;
      }
      return LOOM_OK;
    };
    const int32_t QK = lg.qk_nope_dim + lg.qk_rope_dim;
    const std::string ap = pfx + ".self_attn";
    if ((st = upload_dense_linear(ap + ".q_a_proj.weight", lg.q_a_proj, tmp_fp8_stage)) != LOOM_OK) return st;
    if ((st = check_linear_dims(lg.q_a_proj, cfg_.q_lora_rank, cfg_.hidden_size, "q_a_proj")) != LOOM_OK) return st;
    if ((st = upload_tensor(ap + ".q_a_layernorm.weight", lg.q_a_layernorm)) != LOOM_OK) return st;
    if ((st = upload_dense_linear(ap + ".q_b_proj.weight", lg.q_b_proj, tmp_fp8_stage)) != LOOM_OK) return st;
    if ((st = check_linear_dims(lg.q_b_proj, lg.num_heads * QK, cfg_.q_lora_rank, "q_b_proj")) != LOOM_OK) return st;
    if ((st = upload_dense_linear(ap + ".kv_a_proj_with_mqa.weight", lg.kv_a_proj, tmp_fp8_stage)) != LOOM_OK)
      return st;
    if ((st = check_linear_dims(lg.kv_a_proj, cfg_.kv_lora_rank + lg.qk_rope_dim, cfg_.hidden_size, "kv_a_proj")) != LOOM_OK)
      return st;
    if ((st = upload_tensor(ap + ".kv_a_layernorm.weight", lg.kv_a_layernorm)) != LOOM_OK) return st;
    if ((st = upload_kv_b_proj(ap + ".kv_b_proj.weight", lg.num_heads, lg.qk_nope_dim, lg.v_head_dim,
                               cfg_.kv_lora_rank, lg.kv_b_proj, tmp_fp8_stage)) != LOOM_OK) return st;
    if ((st = upload_tensor(ap + ".learnable_sink_param", lg.learnable_sink)) != LOOM_OK) return st;
    if ((st = upload_dense_linear(ap + ".linear_gate.weight", lg.linear_gate, tmp_fp8_stage)) != LOOM_OK) return st;
    if ((st = check_linear_dims(lg.linear_gate, lg.num_heads * lg.v_head_dim, cfg_.hidden_size, "linear_gate")) != LOOM_OK)
      return st;
    if ((st = upload_dense_linear(ap + ".o_proj.weight", lg.o_proj, tmp_fp8_stage)) != LOOM_OK) return st;
    if ((st = check_linear_dims(lg.o_proj, cfg_.hidden_size, lg.num_heads * lg.v_head_dim, "o_proj")) != LOOM_OK)
      return st;
    const bool has_post_norm = cfg_.sandwich_norm && (lg.is_swa || !cfg_.dsa_skip_attn_post_norm);
    if (has_post_norm) {
      if ((st = upload_tensor(ap + ".post_proj_norm.weight", lg.post_proj_norm)) != LOOM_OK) return st;
    }

    /* Compressed Indexer weights for DSA layers (12 layers total, ~62 MiB VRAM). */
    if (!lg.is_swa) {
      const std::string ip = ap + ".compressed_indexer";
      if (loader_.find_tensor(ip + ".token_key_projection.weight")) {
        lg.indexer.present = true;
        lg.indexer.num_heads = cfg_.compressed_indexer_num_attention_heads;
        lg.indexer.head_dim = cfg_.compressed_indexer_head_dim;
        lg.indexer.ratio = cfg_.compressed_indexer_compress_ratio;
        if ((st = upload_tensor(ip + ".token_key_projection.weight", lg.indexer.token_key_proj)) != LOOM_OK)
          return st;
        if ((st = upload_tensor(ip + ".token_key_norm.weight", lg.indexer.token_key_norm)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".key_value_projection.weight", lg.indexer.key_val_proj)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".key_gate_projection.weight", lg.indexer.key_gate_proj)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".intra_group_ape", lg.indexer.intra_group_ape)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".key_norm.weight", lg.indexer.key_norm)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".query_projection.weight", lg.indexer.query_proj)) != LOOM_OK) return st;
        if ((st = upload_tensor(ip + ".head_weight_projection.weight", lg.indexer.head_weight_proj)) != LOOM_OK)
          return st;
      }
    }

    /* MLP: Dense (Layer 0) vs LatentMoE (Layers 1..41); auto-selects NVFP4 (Hy4.0) vs BF16/FP8 (Hy4.1) */
    const int32_t max_inter = std::max(cfg_.intermediate_size, cfg_.moe_intermediate_size);
    auto check_mlp_triplet = [&](const Nvfp4GpuWeight& gate_nv, const Nvfp4GpuWeight& up_nv,
                                 const Nvfp4GpuWeight& down_nv, const DenseLinearWeight& gate_lin,
                                 const DenseLinearWeight& up_lin, const DenseLinearWeight& down_lin,
                                 int32_t exp_i, const char* block_label) -> LoomStatus {
      const bool gate_is_nvfp4 = (gate_nv.weight.ptr != nullptr);
      const bool up_is_nvfp4 = (up_nv.weight.ptr != nullptr);
      const bool down_is_nvfp4 = (down_nv.weight.ptr != nullptr);
      if (up_is_nvfp4 != gate_is_nvfp4 || down_is_nvfp4 != gate_is_nvfp4) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] Layer %u %s mixed projection formats (gate=%s, up=%s, down=%s)\n",
                     l, block_label,
                     gate_is_nvfp4 ? "NVFP4" : "dense",
                     up_is_nvfp4 ? "NVFP4" : "dense",
                     down_is_nvfp4 ? "NVFP4" : "dense");
        return LOOM_ERR_IO;
      }
      const int32_t gn = gate_is_nvfp4 ? gate_nv.out_n : gate_lin.out_n;
      const int32_t gk = gate_is_nvfp4 ? gate_nv.in_k : gate_lin.in_k;
      const int32_t un = gate_is_nvfp4 ? up_nv.out_n : up_lin.out_n;
      const int32_t uk = gate_is_nvfp4 ? up_nv.in_k : up_lin.in_k;
      const int32_t dn = gate_is_nvfp4 ? down_nv.out_n : down_lin.out_n;
      const int32_t dk = gate_is_nvfp4 ? down_nv.in_k : down_lin.in_k;
      const int32_t want_i = (exp_i >= 0) ? exp_i : gn;
      if (want_i <= 0 || want_i > max_inter) {
        std::fprintf(stderr,
                     "[Loom][Hy4Flash] Layer %u %s.gate_proj intermediate dim out of range: got %d, expected in [1, %d]\n",
                     l, block_label, want_i, max_inter);
        return LOOM_ERR_IO;
      }
      auto check_proj = [&](int32_t got_n, int32_t got_k, int32_t en, int32_t ek, const char* suffix) -> LoomStatus {
        if (got_n != en || got_k != ek) {
          std::fprintf(stderr,
                       "[Loom][Hy4Flash] Layer %u %s.%s shape mismatch: got [%d, %d], expected [%d, %d]\n",
                       l, block_label, suffix, got_n, got_k, en, ek);
          return LOOM_ERR_IO;
        }
        return LOOM_OK;
      };
      LoomStatus cst = LOOM_OK;
      if ((cst = check_proj(gn, gk, want_i, cfg_.hidden_size, "gate_proj")) != LOOM_OK ||
          (cst = check_proj(un, uk, want_i, cfg_.hidden_size, "up_proj")) != LOOM_OK ||
          (cst = check_proj(dn, dk, cfg_.hidden_size, want_i, "down_proj")) != LOOM_OK) {
        return cst;
      }
      return LOOM_OK;
    };
    const std::string mp = pfx + ".mlp";
    if (lg.is_dense_mlp) {
      if ((st = upload_mlp_proj(mp + ".gate_proj", lg.dense_gate, lg.dense_gate_lin, tmp_fp8_stage)) != LOOM_OK)
        return st;
      if ((st = upload_mlp_proj(mp + ".up_proj", lg.dense_up, lg.dense_up_lin, tmp_fp8_stage)) != LOOM_OK) return st;
      if ((st = upload_mlp_proj(mp + ".down_proj", lg.dense_down, lg.dense_down_lin, tmp_fp8_stage)) != LOOM_OK)
        return st;
      if ((st = check_mlp_triplet(lg.dense_gate, lg.dense_up, lg.dense_down,
                                  lg.dense_gate_lin, lg.dense_up_lin, lg.dense_down_lin,
                                  cfg_.intermediate_size, "dense")) != LOOM_OK) {
        return st;
      }
      if (cfg_.sandwich_norm) {
        if ((st = upload_tensor(mp + ".post_fc2_norm.weight", lg.post_fc2_norm)) != LOOM_OK) return st;
      }
    } else {
      if ((st = upload_tensor(mp + ".gate.weight", lg.router_weight)) != LOOM_OK) return st;
      if ((st = upload_tensor(mp + ".gate.e_score_correction_bias", lg.router_bias)) != LOOM_OK) return st;
      if ((st = upload_dense_linear(mp + ".routed_expert_down_proj.weight", lg.routed_down_proj, tmp_fp8_stage)) !=
          LOOM_OK)
        return st;
      if ((st = check_linear_dims(lg.routed_down_proj, cfg_.routed_expert_hidden_size, cfg_.hidden_size, "routed_down_proj")) != LOOM_OK)
        return st;
      if ((st = upload_dense_linear(mp + ".routed_expert_up_proj.weight", lg.routed_up_proj, tmp_fp8_stage)) !=
          LOOM_OK)
        return st;
      if ((st = check_linear_dims(lg.routed_up_proj, cfg_.hidden_size, cfg_.routed_expert_hidden_size, "routed_up_proj")) != LOOM_OK)
        return st;
      if ((st = upload_mlp_proj(mp + ".shared_experts.gate_proj", lg.shared_gate, lg.shared_gate_lin,
                                tmp_fp8_stage)) != LOOM_OK)
        return st;
      if ((st = upload_mlp_proj(mp + ".shared_experts.up_proj", lg.shared_up, lg.shared_up_lin, tmp_fp8_stage)) !=
          LOOM_OK)
        return st;
      if ((st = upload_mlp_proj(mp + ".shared_experts.down_proj", lg.shared_down, lg.shared_down_lin,
                                tmp_fp8_stage)) != LOOM_OK)
        return st;
      if ((st = check_mlp_triplet(lg.shared_gate, lg.shared_up, lg.shared_down,
                                  lg.shared_gate_lin, lg.shared_up_lin, lg.shared_down_lin,
                                  /*exp_i=*/-1, "shared")) != LOOM_OK) {
        return st;
      }
      if (cfg_.sandwich_norm) {
        if ((st = upload_tensor(mp + ".combine_output_norm.weight", lg.combine_output_norm)) != LOOM_OK) return st;
      }
    }

    /* Pack layer `l`'s quantized/swizzled GPU weights into ONE contiguous 256B-aligned LayerBlob
     * and hand tier placement (L1 Resident vs L2 2MHP vs L3 NVMe O_DIRECT) to ShuttlePager. */
    auto& fields = layer_blob_fields_[l];
    fields.clear();
    size_t cursor = 0;
    for_each_layer_devbuf(lg, [&](DevBuf& b) {
      if (b.ptr && b.bytes > 0) {
        cursor = (cursor + 255ULL) & ~255ULL;
        fields.emplace_back(cursor, b.bytes);
        cursor += b.bytes;
      } else {
        fields.emplace_back(0ULL, 0ULL);
      }
    });
    if (loom_cuda_device_sync() != 0) return LOOM_ERR_CUDA;
    const size_t blob_bytes = (cursor + 255ULL) & ~255ULL;
    host_layer_blob.assign(blob_bytes, 0u);
    size_t fidx = 0;
    bool d2h_ok = true;
    for_each_layer_devbuf(lg, [&](DevBuf& b) {
      const auto [off, nbytes] = fields[fidx++];
      if (nbytes > 0 && b.ptr && d2h_ok) {
        if (loom_cuda_memcpy_d2h(compute_stream_, host_layer_blob.data() + off, b.ptr, nbytes) != 0) {
          d2h_ok = false;
        }
      }
    });
    if (!d2h_ok || loom_cuda_stream_sync(compute_stream_) != 0) return LOOM_ERR_CUDA;

    /* Release per-tensor temporary GPU allocations before registering LayerBlob in ShuttlePager. */
    for_each_layer_devbuf(lg, [](DevBuf& b) { b.reset(); });

    void* perm_l1_ptr = nullptr;
    if (!shuttle_.register_dense_layer(l, lg.is_swa, host_layer_blob.data(), blob_bytes, &perm_l1_ptr)) {
      return LOOM_ERR_OOM_VRAM;
    }
    if (perm_l1_ptr) {
      bind_layer_blob(l, perm_l1_ptr);
    }
  }
  tmp_fp8_stage.reset();
  if (!shuttle_.finalize_layer_pager()) {
    return LOOM_ERR_OOM_VRAM;
  }
  return LOOM_OK;
}


}  // namespace loom
