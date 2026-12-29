#ifndef LOOM_SAFETENSORS_LOADER_HPP
#define LOOM_SAFETENSORS_LOADER_HPP

#include "loom.h"
#include "memory/pal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace loom::blocks {

enum class SafetensorDType : uint8_t {
  kUnknown = 0,
  kF64,
  kF32,
  kF16,
  kBF16,
  kF8_E4M3,
  kF8_E5M2,
  kF8_E8M0,
  kI64,
  kI32,
  kI16,
  kI8,
  kU64,
  kU32,
  kU16,
  kU8,
  kBool,
};

size_t safetensor_dtype_size(SafetensorDType dtype);
SafetensorDType parse_safetensor_dtype(std::string_view s);
const char* safetensor_dtype_name(SafetensorDType dtype);

inline std::string format_tensor_shape(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

enum class ExpertQuantFormat : uint8_t {
  kNvfp4 = 0,    /* ModelOpt NVFP4: U8 E2M1 + F8_E4M3 block-16 + F32 weight_scale_2 / input_scale */
  kMxfp4 = 1,    /* OCP MXFP4 (DeepSeek-V4.1): I8/U8 E2M1 + F8_E8M0 block-32 (power-of-2 scale) */
  kFp8Block = 2, /* HF Fine-Grained FP8 (Qwen4-FP8 / DeepSeek-FP8): F8_E4M3 + F32 [ceil(N/bm), ceil(K/bk)] scale_inv */
  kFp8G32 = 3,   /* Loom Group-32 FP8: F8_E4M3 + FP16 (scale * 256.0) [N, K/32] */
  kInt4G128 = 4, /* Compressed-Tensors pack-quantized uint4b8 I32 [N, K/8] + BF16 [N, K/128] group-128 scales */
};

struct TensorMeta {
  std::string name;
  uint32_t shard_id = 0;
  SafetensorDType dtype = SafetensorDType::kUnknown;
  std::vector<int64_t> shape;
  uint64_t data_offset_begin = 0;
  uint64_t data_offset_end = 0;
  uint64_t file_offset = 0; /* 8 + header_len + data_offset_begin */
  uint64_t nbytes = 0;

  bool is_bf16_matrix() const {
    return dtype == SafetensorDType::kBF16 && shape.size() == 2 &&
           shape[0] > 0 && shape[0] <= INT32_MAX && shape[1] > 0 && shape[1] <= INT32_MAX &&
           nbytes == static_cast<uint64_t>(shape[0]) * shape[1] * sizeof(uint16_t);
  }
};

struct EngramShardView {
  uint32_t layer_id = 0;
  uint32_t shard_id = 0;
  uint32_t scale_inv_shard_id = 0;
  const void* weight_ptr = nullptr;      /* Zero-copy mmap pointer (FP8 E4M3 or BF16) */
  uint64_t weight_bytes = 0;
  SafetensorDType weight_dtype = SafetensorDType::kUnknown;
  int64_t num_rows = 0;
  int64_t embed_dim = 0;
  const void* scale_inv_ptr = nullptr;   /* Optional per-row or block-32 scale_inv zero-copy mmap ptr */
  uint64_t scale_inv_bytes = 0;
  SafetensorDType scale_inv_dtype = SafetensorDType::kUnknown;
  int64_t scale_inv_cols = 1;            /* 1 = per-row scale (Hy4); >1 = per-block-32 cols (DSV4.1: 8) */
  loom::pal::FileHandle fd = loom::pal::kInvalidFileHandle;                  /* Read-only shard handle for weight pread (owned by ShardFile) */
  loom::pal::FileHandle scale_inv_fd = loom::pal::kInvalidFileHandle;        /* Read-only shard handle for scale_inv pread (may equal fd) */
  loom::pal::FileHandle direct_fd = loom::pal::kInvalidFileHandle;           /* O_DIRECT / F_NOCACHE handle for weight pread (owned by ShardFile) */
  loom::pal::FileHandle scale_inv_direct_fd = loom::pal::kInvalidFileHandle; /* O_DIRECT / F_NOCACHE handle for scale_inv pread (may equal direct_fd) */
  uint64_t emb_file_offset = 0;          /* Exact file byte offset of embedding.weight */
  uint64_t scale_file_offset = 0;        /* Exact file byte offset of embedding.weight_scale_inv */
};

/* Contiguous slice inside the 2MB-HugePage pinned host expert slab for one expert projection. */
struct PackedProjView {
  uint64_t weight_offset = 0; /* Byte offset from expert_slab_base(), 256B aligned */
  uint64_t weight_bytes = 0;  /* Packed 2x FP4/INT4 [N, K/2] or FP8 E4M3 [N, K] */
  uint64_t scale_offset = 0;  /* Byte offset from expert_slab_base(), 256B aligned */
  uint64_t scale_bytes = 0;   /* E4M3 (NVFP4), UE8M0 (MXFP4), BF16 (INT4), or F32 (FP8 block) */
  float weight_scale_2 = 1.0f;
  float input_scale = 1.0f;
  int32_t out_features = 0;
  int32_t in_features = 0;
  int32_t scale_block_m = 1;
  int32_t scale_block_k = 16;
  ExpertQuantFormat quant_format = ExpertQuantFormat::kNvfp4;
  bool present = false;
};

/* One routed expert (gate/w1 + up/w3 + down/w2) packed contiguously for single-DMA / AVX-512 reads. */
struct PackedExpertSlot {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  uint64_t slab_offset = 0; /* Start offset in 2MB-HugePage slab (256B aligned) */
  uint64_t total_bytes = 0; /* Contiguous byte span covering gate/up/down weights + scales */
  ExpertQuantFormat quant_format = ExpertQuantFormat::kNvfp4;
  PackedProjView gate_proj{};
  PackedProjView up_proj{};
  PackedProjView down_proj{};
};

/* L3 NVMe backing descriptor for one expert projection inside an open safetensors shard. */
struct ExpertProjL3 {
  uint32_t w_shard_id = 0;
  uint64_t w_file_offset = 0;
  uint64_t w_bytes = 0;
  uint32_t s_shard_id = 0;
  uint64_t s_file_offset = 0;
  uint64_t s_bytes = 0;      /* Raw bytes on disk for scale tensor */
  uint64_t s_slab_bytes = 0; /* Bytes in packed slab (may be 2x s_bytes when BF16/F16 FP8 scales normalize to F32) */
  uint64_t rel_weight_offset = 0; /* Byte offset inside a 256B-aligned PackedExpertSlot frame */
  uint64_t rel_scale_offset = 0;
  float weight_scale_2 = 1.0f;
  float input_scale = 1.0f;
  int32_t out_features = 0;
  int32_t in_features = 0;
  int32_t scale_block_m = 1;
  int32_t scale_block_k = 16;
  SafetensorDType raw_scale_dtype = SafetensorDType::kUnknown;
  ExpertQuantFormat quant_format = ExpertQuantFormat::kNvfp4;
  bool present = false;
};

/* L3 NVMe backing descriptor for one complete routed expert (zero-copy O_DIRECT pread into any L2 frame). */
struct ExpertL3Source {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  uint64_t total_bytes = 0;
  ExpertQuantFormat quant_format = ExpertQuantFormat::kNvfp4;
  ExpertProjL3 gate_proj{};
  ExpertProjL3 up_proj{};
  ExpertProjL3 down_proj{};
};

struct LoaderOptions {
  bool skip_vision = true;            /* V1 Pure-Text mode: skip vision_tower.* / vit.* / visual.* / vision.* / aligner.* */
  bool skip_mtp = false;              /* Optional: skip mtp.* tensors (useful for --max-layers partial-shard bringup) */
  bool skip_engram = false;           /* Optional: skip engram embedding shards (bringup only) */
  bool pack_nvfp4_experts = true;     /* Load-Time 2MB HugePage packing for routed experts */
  bool pin_for_cuda = true;           /* Call loom_cuda_host_register() in 2 GiB chunks on the slab */
  bool allow_partial_pinning = false; /* If true, pin up to pinned_budget_bytes/WDDM cap instead of OOM */
  bool release_expert_only_shards = true; /* Munmap shards that only hold packed routed experts */
  uint32_t max_layers_override = 0;   /* 0 = all layers; N = skip {model.}layers.{L>=N}.* */
  uint32_t mtp_expert_layer_base = UINT32_MAX; /* If != UINT32_MAX, pack mtp.{M}.ffn.experts.* under layer_id = base + M */
  uint64_t pinned_budget_bytes = 0;   /* 0 = unlimited; else cap pinned bytes (or hard slab cap if !allow_partial_pinning) */
  uint64_t expert_ram_budget_bytes = 0; /* 0 = unlimited (full L2 slab); >0 & < total -> L3 O_DIRECT mode */
};

struct LoaderStats {
  size_t total_tensors_in_index = 0;
  size_t active_tensors = 0;
  size_t skipped_vision_tensors = 0;
  size_t skipped_layer_tensors = 0;
  size_t total_shards_opened = 0;
  size_t engram_shards_mmapped = 0;
  uint64_t engram_bytes_mmapped = 0;
  size_t packed_experts_count = 0;
  uint64_t expert_slab_bytes = 0;
  uint64_t expert_slab_allocated_bytes = 0;
  uint64_t expert_slab_pinned_bytes = 0;
  bool expert_slab_cuda_pinned = false;
  bool expert_slab_fully_pinned = false;
  bool experts_l3_tiered = false;
  ExpertQuantFormat expert_quant_format = ExpertQuantFormat::kNvfp4;
  size_t l3_tiered_experts_count = 0;
  uint64_t l3_expert_slot_bytes = 0;
  uint64_t anon_hugepages_bytes_after = 0;
  double load_time_ms = 0.0;
};

/*
 * Native Hugging Face Safetensors Zero-Conversion Loader (Pure C++20, zero CUDA/CUTLASS headers).
 *
 * Responsibilities:
 *   1. Parse model.safetensors.index.json (or single model.safetensors) + binary safetensors headers.
 *   2. Skip V1 out-of-scope vision tensors (vision_tower.*, vit.*, visual.*).
 *   3. Keep Engram embedding shards zero-copy mmap'd (MADV_RANDOM) with zero host RAM copy.
 *   4. Pack scattered ModelOpt NVFP4 routed expert tensors (gate/up/down weight + E4M3 scale + F32
 *      weight_scale_2 / input_scale) into a contiguous 2MB-HugePage pinned host slab for single-DMA
 *      PCIe transfers and sequential AVX-512 decode reads.
 */
class SafetensorsLoader {
 public:
  SafetensorsLoader() = default;
  ~SafetensorsLoader();

  SafetensorsLoader(const SafetensorsLoader&) = delete;
  SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;
  SafetensorsLoader(SafetensorsLoader&& other) noexcept;
  SafetensorsLoader& operator=(SafetensorsLoader&& other) noexcept;

  LoomStatus load_directory(const std::string& model_dir, const LoaderOptions& opts = {});
  /* Drop virtual mappings & clean file page cache on all shards while keeping fds & direct_fds open for L3/PLE I/O. */
  void release_all_mmaps_keep_fds();
  void reset();

  const std::string& last_error() const { return last_error_; }
  const LoaderStats& stats() const { return stats_; }

  /* Metadata lookup for any non-skipped tensor. */
  const TensorMeta* find_tensor(const std::string& name) const;
  const std::unordered_map<std::string, TensorMeta>& tensors() const { return tensors_; }

  /* Zero-copy mmap pointer for any tensor whose shard remains mapped (Engram, Attn, Norms, etc.). */
  const void* tensor_mmap_ptr(const std::string& name) const;
  bool matches_weight_shape(const TensorMeta& meta, int64_t n, int64_t k) const;

  /* Zero-copy mmap views for Engram multi-head embedding tables. */
  const std::vector<EngramShardView>& engram_shards() const { return engram_shards_; }
  const EngramShardView* find_engram_layer(uint32_t layer_id) const;

  /* Contiguous 2MB-HugePage pinned host slab for packed routed experts. */
  const uint8_t* expert_slab_base() const { return static_cast<const uint8_t*>(expert_slab_); }
  uint64_t expert_slab_bytes() const { return expert_slab_bytes_; }
  uint64_t expert_slab_pinned_bytes() const { return expert_slab_pinned_bytes_; }
  bool is_expert_slab_pinned() const { return expert_slab_pinned_; }
  bool is_slab_range_pinned(uint64_t offset, uint64_t bytes) const {
    return bytes > 0 && offset <= expert_slab_pinned_bytes_ && bytes <= expert_slab_pinned_bytes_ - offset;
  }

  const std::vector<PackedExpertSlot>& packed_experts() const { return packed_experts_; }
  const PackedExpertSlot* find_packed_expert(uint32_t layer_id, uint32_t expert_id) const;

  /* L3 NVMe tiered expert accessors (active when total experts exceed expert_ram_budget_bytes). */
  bool is_experts_l3_tiered() const { return stats_.experts_l3_tiered; }
  uint64_t l3_expert_slot_bytes() const { return stats_.l3_expert_slot_bytes; }
  const std::vector<ExpertL3Source>& expert_l3_sources() const { return expert_l3_sources_; }
  const ExpertL3Source* find_expert_l3_source(uint32_t layer_id, uint32_t expert_id) const;
  /* Non-native INT4 scales only. BF16 takes the ordinary byte-copy path in both tiers. */
  bool read_int4_scales_as_bf16(uint32_t shard_id, uint64_t offset, uint64_t raw_bytes,
                                SafetensorDType dtype, uint8_t* dst,
                                uint8_t* bounce = nullptr, size_t bounce_cap = 0) const;
  loom::pal::FileHandle shard_fd(uint32_t shard_id) const {
    return (shard_id < shards_.size()) ? shards_[shard_id].mmap.fd : loom::pal::kInvalidFileHandle;
  }
  loom::pal::FileHandle shard_direct_fd(uint32_t shard_id) const {
    return (shard_id < shards_.size()) ? shards_[shard_id].direct_fd : loom::pal::kInvalidFileHandle;
  }
  const uint8_t* shard_mmap_base(uint32_t shard_id) const {
    return (shard_id < shards_.size()) ? static_cast<const uint8_t*>(shards_[shard_id].mmap.ptr) : nullptr;
  }
  const std::string& shard_path(uint32_t shard_id) const {
    static const std::string kEmpty;
    return (shard_id < shards_.size()) ? shards_[shard_id].full_path : kEmpty;
  }

  /* Lightweight pre-load check: inspect model.safetensors.index.json (or single model.safetensors header)
   * without mapping all shards or allocating expert slabs to detect if any tensor starts with `prefix`. */
  static LoomStatus directory_has_tensor_prefix(const std::string& model_dir,
                                                std::string_view prefix,
                                                bool& out_found);

  /* Helper predicate exposed for unit tests and model loaders. */
  static bool is_vision_tensor(std::string_view name);
  static bool is_engram_embedding_tensor(std::string_view name);
  static bool parse_layer_index(std::string_view name, uint32_t& out_layer);

 private:
  struct ShardFile {
    uint32_t id = 0;
    std::string filename;
    std::string full_path;
    loom::pal::MmapRegion mmap{};
    loom::pal::FileHandle direct_fd = loom::pal::kInvalidFileHandle; /* Optional direct read-only handle for L3 NVMe demand paging */
    uint64_t header_len = 0;
    uint64_t data_base = 0; /* 8 + header_len */
    bool is_engram_shard = false;
    bool has_non_packed_tensors = false;
  };

  LoomStatus parse_index_json(const std::string& index_path,
                              const LoaderOptions& opts,
                              std::vector<std::pair<std::string, std::string>>& out_weight_map);
  LoomStatus parse_shard_header(ShardFile& shard,
                                const LoaderOptions& opts,
                                const std::unordered_map<std::string, uint32_t>* allowed_tensors);
  LoomStatus build_engram_views();
  LoomStatus pack_routed_experts(const LoaderOptions& opts);

  static uint64_t expert_key(uint32_t layer_id, uint32_t expert_id) {
    return (static_cast<uint64_t>(layer_id) << 32) | static_cast<uint64_t>(expert_id);
  }

  std::vector<ShardFile> shards_;
  std::unordered_map<std::string, TensorMeta> tensors_;
  std::vector<EngramShardView> engram_shards_;
  std::vector<PackedExpertSlot> packed_experts_;
  std::unordered_map<uint64_t, size_t> expert_lookup_;
  std::vector<ExpertL3Source> expert_l3_sources_;
  std::unordered_map<uint64_t, size_t> expert_l3_lookup_;

  void* expert_slab_ = nullptr;
  uint64_t expert_slab_bytes_ = 0;
  uint64_t expert_slab_alloc_bytes_ = 0;
  uint64_t expert_slab_pinned_bytes_ = 0;
  bool expert_slab_pinned_ = false;
  std::vector<std::pair<void*, uint64_t>> pinned_chunks_;

  LoaderStats stats_{};
  std::string last_error_;
};

}  // namespace loom::blocks

#endif /* LOOM_SAFETENSORS_LOADER_HPP */
