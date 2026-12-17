#ifndef LOOM_MODELS_DSV41_FLASH_INTERNAL_HPP
#define LOOM_MODELS_DSV41_FLASH_INTERNAL_HPP

#include "engram/engram_hash.hpp"
#include "engram/engram_row_cache.hpp"
#include "execution/moe_executor.hpp"
#include "loader/expert_view.hpp"
#include "loader/safetensors_loader.hpp"
#include "loom.h"
#include "loom_cpu_ops.h"
#include "loom_cuda_ops.h"
#include "loom_device_ops.h"
#include "memory/expert_cache.hpp"
#include "memory/kv_prefix_cache.hpp"
#include "memory/pal.hpp"
#include "memory/radix_cache.hpp"
#include "memory/shuttle_pager.hpp"
#include "memory/shuttle/hotset_store.hpp"
#include "models/model.hpp"
#include "runtime/env_util.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/tuning_config.hpp"
#include "runtime/mini_json.hpp"
#include "sampling/sampler.hpp"
#include "speculative/tier_spec_controller.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace loom {

using runtime::DevBuf;

/* Parsed native HuggingFace config.json for DeepSeek-V4.1-Flash (748B MXFP4 + MXFP8). */
struct Dsv41Config {
  uint32_t vocab_size = 129280;
  uint32_t hidden_size = 5120;
  uint32_t moe_intermediate_size = 2304;
  uint32_t num_hidden_layers = 40;
  uint32_t num_nextn_predict_layers = 3;

  uint32_t num_attention_heads = 64;
  uint32_t head_dim = 512;
  uint32_t qk_rope_head_dim = 64;
  uint32_t q_lora_rank = 1280;
  uint32_t o_lora_rank = 1024;
  uint32_t o_groups = 8;
  float rms_norm_eps = 1e-20f;

  int32_t bos_token_id = 0;
  int32_t eos_token_id = 1;
  int32_t pad_token_id = 2;

  /* RoPE (plain theta=10000 for pure SWA layers; YaRN theta=160000 for compressed layers) */
  uint32_t max_position_embeddings = 1048576;
  uint32_t original_max_position_embeddings = 65536;
  float rope_theta = 10000.0f;
  float compress_rope_theta = 160000.0f;
  float rope_factor = 16.0f;
  float beta_fast = 32.0f;
  float beta_slow = 1.0f;

  /* MoE */
  uint32_t n_routed_experts = 384;
  uint32_t n_shared_experts = 1;
  uint32_t num_experts_per_tok = 6;
  float gate_temp = 1.0f;
  float routed_scaling_factor = 1.5f;
  float swiglu_limit = 10.0f;
  bool norm_topk_prob = true;

  /* CSA2 Sparse Attention */
  uint32_t sliding_window = 128;
  std::vector<uint32_t> compress_ratios;
  std::vector<uint32_t> kv_source_layer_ids;
  std::vector<uint32_t> index_source_layer_ids;
  uint32_t index_n_heads = 32;
  uint32_t index_head_dim = 128;
  uint32_t index_topk = 512;
  int32_t candidate_source_layer_id = 20;
  uint32_t candidate_topk_blocks = 2048;
  uint32_t candidate_block_size = 8;

  /* mHC */
  uint32_t hc_mult = 4;
  uint32_t hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  /* Engram */
  std::vector<uint32_t> engram_layer_ids;
  std::vector<int64_t> engram_num_embeddings;
  uint32_t engram_max_ngram_size = 4;
  int64_t engram_vocab_size = 16000000;
  uint32_t engram_n_heads = 8;
  uint32_t engram_head_dim = 256;
  int32_t engram_pad_token_id = 2;
  int64_t engram_compressed_vocab_size = 99092;

  /* DSpark 3-layer Drafter */
  uint32_t dspark_block_size = 5;
  int32_t dspark_noise_token_id = 128799;
  std::vector<uint32_t> dspark_target_layer_ids;
  uint32_t dspark_markov_rank = 256;
  uint32_t dspark_n_routed_experts = 128;
  uint32_t dspark_num_experts_per_tok = 3;

  uint32_t engram_num_hash_cols() const {
    return (engram_max_ngram_size > 1u ? engram_max_ngram_size - 1u : 0u) * engram_n_heads;
  }
  uint32_t compress_ratio_for(uint32_t layer_id) const {
    return (layer_id < compress_ratios.size()) ? compress_ratios[layer_id] : 0u;
  }
  bool is_kv_source(uint32_t layer_id) const {
    for (uint32_t x : kv_source_layer_ids) if (x == layer_id) return true;
    return false;
  }
  bool is_index_source(uint32_t layer_id) const {
    for (uint32_t x : index_source_layer_ids) if (x == layer_id) return true;
    return false;
  }
  bool is_dspark_target(uint32_t layer_id) const {
    for (uint32_t x : dspark_target_layer_ids) if (x == layer_id) return true;
    return false;
  }
};

/* Native linear weight on GPU: either MXFP8 32x32 (F8_E4M3 + F8_E8M0) or BF16. */
struct Dsv41LinearMat {
  bool is_fp8 = false;
  int32_t rows = 0;
  int32_t cols = 0;
  DevBuf weight; /* F8_E4M3 [rows, cols] or BF16 [rows, cols] */
  DevBuf scale;  /* F8_E8M0 [ceil(rows/32), ceil(cols/32)] when is_fp8 */

  void reset() {
    is_fp8 = false;
    rows = 0;
    cols = 0;
    weight.reset();
    scale.reset();
  }

  loader::QuantizedWeightSlice as_slice() const noexcept {
    loader::QuantizedWeightSlice s{};
    s.data = weight.ptr;
    s.scales = is_fp8 ? scale.ptr : nullptr;
    s.data_bytes = weight.bytes;
    s.scale_bytes = is_fp8 ? scale.bytes : 0ULL;
    s.out_features = rows;
    s.in_features = cols;
    s.quant_dtype = is_fp8 ? loader::QuantDtype::kMxfp8E4M3 : loader::QuantDtype::kBf16;
    return s;
  }
};

struct Dsv41CompressorGpu {
  bool present = false;
  uint32_t ratio = 0;
  DevBuf norm_w;    /* BF16 [head_dim] */
  DevBuf wkv_f32;   /* FP32 [head_dim, hidden_size] when ratio == 2 */
  DevBuf wgate_f32; /* FP32 [head_dim, hidden_size] when ratio == 2 */
  DevBuf wkv_bf16;  /* BF16 [head_dim, hidden_size] when ratio == 1 */
};

struct Dsv41IndexerGpu {
  bool present = false;
  bool owns_k = false;
  bool is_candidate_source = false;
  bool uses_candidates = false;
  Dsv41LinearMat wq_b;     /* FP8 [index_n_heads * index_head_dim, q_lora_rank] */
  DevBuf weights_proj_bf16;/* BF16 [index_n_heads, hidden_size] */
  DevBuf wk_bf16;          /* BF16 [index_head_dim, head_dim] when owns_k */
  DevBuf k_norm_bf16;      /* BF16 [index_head_dim] when owns_k */
};

struct Dsv41EngramLayerGpu {
  bool present = false;
  uint32_t layer_id = 0;
  uint32_t engram_idx = 0; /* Index into engram_layer_ids */
  Dsv41LinearMat wkv;      /* FP8 [25600, 6144] */
  DevBuf qk_weight_f32;    /* Pre-multiplied q_weight * k_weight FP32 [4, 5120] */
  blocks::EngramShardView host_view{};
};

struct Dsv41LayerGpu {
  uint32_t layer_id = 0;
  uint32_t compress_ratio = 0;
  uint32_t num_routed_experts = 384;
  uint32_t num_experts_per_tok = 6;
  uint32_t cache_layer_id = 0; /* layer_id for backbone 0..39; 40..42 for DSpark MTP */

  DevBuf attn_norm;    /* BF16 [5120] */
  DevBuf ffn_norm;     /* BF16 [5120] */

  /* Single-Pass mHC parameters (FP32) */
  DevBuf hc_attn_fn;   /* FP32 [24, 20480] */
  DevBuf hc_attn_base; /* FP32 [24] */
  DevBuf hc_attn_scale;/* FP32 [3] */
  DevBuf hc_ffn_fn;    /* FP32 [24, 20480] */
  DevBuf hc_ffn_base;  /* FP32 [24] */
  DevBuf hc_ffn_scale; /* FP32 [3] */

  /* CSA2 Attention weights */
  DevBuf attn_sink;    /* FP32 [64] */
  Dsv41LinearMat wq_a; /* FP8 [1280, 5120] */
  DevBuf q_norm;       /* BF16 [1280] */
  Dsv41LinearMat wq_b; /* FP8 [32768, 1280] */
  Dsv41LinearMat wkv;  /* FP8 [512, 5120] */
  DevBuf kv_norm;      /* BF16 [512] */
  Dsv41LinearMat wo_a; /* Native FP8 [8192, 4096] + UE8M0 [256, 128] (saves 1.34 GiB VRAM!) */
  Dsv41LinearMat wo_b; /* FP8 [5120, 8192] */
  Dsv41CompressorGpu compressor;
  Dsv41IndexerGpu indexer;

  /* MoE Gate + Shared Expert (Routed MXFP4 experts live in 3-tier ShuttlePager + GpuExpertCache!) */
  DevBuf gate_weight;  /* BF16 [E, 5120] */
  DevBuf gate_bias;    /* FP32 [E] */
  Dsv41LinearMat shared_w1; /* FP8 [2304, 5120] */
  Dsv41LinearMat shared_w3; /* FP8 [2304, 5120] */
  Dsv41LinearMat shared_w2; /* FP8 [5120, 2304] */

  Dsv41EngramLayerGpu engram;
};

struct Dsv41MtpLayerGpu {
  Dsv41LayerGpu base;
  /* Stage 0 only: */
  Dsv41LinearMat main_proj;  /* [5120, 15360] */
  DevBuf main_norm;          /* BF16 [5120] */
  /* Last stage (stage 2) only: */
  DevBuf final_norm;         /* BF16 [5120] */
  DevBuf markov_embed;       /* BF16 [129280, 256] (UMA/fallback VRAM) */
  runtime::MappedHostBuf markov_embed_mapped; /* Pinned UVA Host-Mapped BF16 [129280, 256] (saves 63.1 MiB VRAM -> +3.5 L1 slots!) */
  DevBuf markov_head;        /* BF16 [129280, 256] */
  DevBuf confidence_proj_f32;/* FP32 [5376] */
  std::vector<float> h_confidence_proj_f32; /* Host copy FP32 [5376] for <5us DSpark confidence head! */

  const void* markov_embed_dev_ptr() const {
    return markov_embed_mapped.dev_ptr ? markov_embed_mapped.dev_ptr : markov_embed.ptr;
  }
};

/* ============================================================================
 * DeepSeek-V4.1 Native MXFP8 Engram Hasher + Async Parallel NVMe Prefetcher
 * ============================================================================ */
struct Dsv41EngramLayerHash {
  uint32_t layer_id = 0;
  std::vector<int64_t> multipliers; /* [max_ngram_size = 4] */
  std::vector<int64_t> primes;      /* [24] */
  std::vector<int64_t> offsets;     /* [24] */
  int64_t total_rows = 0;
};

class Dsv41EngramRuntime {
 public:
  Dsv41EngramRuntime() = default;
  ~Dsv41EngramRuntime() { shutdown(); }

  Dsv41EngramRuntime(const Dsv41EngramRuntime&) = delete;
  Dsv41EngramRuntime& operator=(const Dsv41EngramRuntime&) = delete;

  bool init(const std::string& model_dir,
            const Dsv41Config& cfg,
            const std::vector<blocks::EngramShardView>& views,
            uint32_t num_io_threads = 16u);
  void shutdown();

  bool active() const { return active_; }
  bool row_cache_active() const { return row_cache_.active(); }
  bool has_layer(uint32_t layer_id) const;

  /* Launch async background NVMe gather for all active Engram layers (call BEFORE Layer 0!). */
  void prefetch_async(const int32_t* input_ids,
                      int32_t num_tokens,
                      int32_t start_pos,
                      const std::vector<int32_t>& seq_history);

  /* Launch async background NVMe gather for a multi-sequence decode batch (B sequences, 1 token each). */
  void prefetch_async_batched(const int32_t* input_ids,
                              const int32_t* start_pos,
                              const std::vector<const std::vector<int32_t>*>& seq_histories);

  /* Wait for `layer_id`'s pread batch and return host buffers:
   *   out_fp8:   [num_tokens * 24, 256] uint8_t (F8_E4M3)
   *   out_ue8m0: [num_tokens * 24, 8]   uint8_t (F8_E8M0) */
  bool wait_layer(uint32_t layer_id, const uint8_t*& out_fp8, const uint8_t*& out_ue8m0);

  uint32_t num_io_threads() const { return static_cast<uint32_t>(workers_.size()); }
  double prefetch_ready_rate() const {
    return (wait_calls_ > 0) ? (static_cast<double>(ready_hits_) / static_cast<double>(wait_calls_)) : 0.0;
  }
  double avg_wait_us() const {
    return (wait_calls_ > 0) ? (total_wait_us_ / static_cast<double>(wait_calls_)) : 0.0;
  }
  size_t last_batch_misses() const { return last_batch_misses_; }

  /* Deterministic test hook (set BEFORE init(), cleared AFTER shutdown()) for reverse-order split verification. */
  using SplitTestHookFn = void (*)(void* ctx, uint32_t miss_idx, uint8_t is_scale, uint8_t stage);
  void set_split_test_hook(SplitTestHookFn fn, void* ctx) {
    split_test_hook_ctx_.store(ctx, std::memory_order_release);
    split_test_hook_.store(fn, std::memory_order_release);
  }

 private:
  static constexpr size_t kMaxEngramSlots = 8;
  static constexpr size_t kMaxMissListCap = 512;
  static constexpr size_t kEngramBatchPoolSize = 4;
  struct LayerSlot {
    uint32_t layer_id = 0;
    Dsv41EngramLayerHash hash{};
    blocks::EngramShardView view{};
  };

  struct MissItem {
    uint32_t si = 0;
    size_t ri = 0;
    int64_t row = -1;
  };
  struct MissOp {
    uint32_t miss_idx = 0;
    uint8_t is_scale = 0;
  };
  struct DupCopy {
    size_t src_ri = 0;
    size_t dst_ri = 0;
  };

  struct EngramBatch {
    size_t items_per_slot = 0;
    size_t total_items = 0;
    bool miss_list_mode = false;
    std::atomic<size_t> next_item{0};
    std::atomic<size_t> remaining{0};
    std::atomic<uint32_t> active_workers{0};
    std::atomic<size_t> slot_remaining[kMaxEngramSlots];
    std::vector<std::vector<int64_t>> buckets;
    std::vector<std::vector<uint8_t>> h_fp8;
    std::vector<std::vector<uint8_t>> h_ue8m0;
    std::vector<MissItem> misses;
    std::vector<MissOp> miss_ops;
    std::unique_ptr<std::atomic<uint8_t>[]> miss_parts_rem;
    std::unique_ptr<std::atomic<uint8_t>[]> miss_ok_mask;
    std::vector<std::vector<DupCopy>> dup_copies;
    std::vector<uint8_t> dup_applied;
  };

  void worker_loop();
  std::shared_ptr<EngramBatch> make_batch_template() const;
  std::shared_ptr<EngramBatch> acquire_free_batch();
  void dispatch_prepared_batch(std::shared_ptr<EngramBatch> b);
  void wait_active_batch();
  void compute_layer_buckets(const Dsv41EngramLayerHash& h,
                             const int32_t* input_ids,
                             int32_t num_tokens,
                             int32_t start_pos,
                             const std::vector<int32_t>& seq_history,
                             std::vector<int64_t>& out_buckets) const;

  bool active_ = false;
  int32_t vocab_size_ = 0;
  int32_t pad_id_compressed_ = 2;
  uint32_t max_ngram_size_ = 4;
  uint32_t n_heads_ = 8;
  uint32_t head_dim_ = 256;
  uint32_t scale_cols_ = 8;
  uint32_t num_hash_cols_ = 24;
  std::vector<int32_t> token_map_;
  std::vector<LayerSlot> slots_;
  blocks::EngramRowCache row_cache_;

  /* Parallel NVMe I/O thread pool with reusable pooled batches & exact-count 1-hop futex wakeup. */
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  bool stop_ = false;
  std::atomic<bool> stop_atom_{false};
  uint64_t gen_ = 0;
  std::atomic<uint64_t> gen_atom_{0};
  std::atomic<uint32_t> wake_seq_{0};
  std::atomic<uint32_t> sleeping_workers_{0};
  std::vector<std::shared_ptr<EngramBatch>> batch_pool_;
  std::shared_ptr<EngramBatch> cur_batch_;
  std::shared_ptr<EngramBatch> active_batch_;
  bool has_batch_ = false;
  uint64_t wait_calls_ = 0;
  uint64_t ready_hits_ = 0;
  double total_wait_us_ = 0.0;
  size_t last_batch_misses_ = 0;
  std::atomic<SplitTestHookFn> split_test_hook_{nullptr};
  std::atomic<void*> split_test_hook_ctx_{nullptr};
};

/* ============================================================================
 * Per-Sequence KV, Compressor, Indexer, Engram History, and DSpark State
 * ============================================================================ */
struct Dsv41KvSourceState {
  uint32_t layer_id = 0;
  uint32_t compress_ratio = 2;
  int32_t cap_slots = 0;
  int32_t valid_slots = 0;
  DevBuf compress_kv;   /* Packed NVFP4 [cap_slots, 288 B] (256B E2M1 + 32B E4M3 per-16, no scale_2, post-RoPE) */
  DevBuf index_k;       /* Packed OCP MXFP4 [cap_slots, 68 B] (64B E2M1 + 4B UE8M0 per-32, post-RoPE) */
  DevBuf comp_state_kv; /* FP32 [512] persistent odd-token state when ratio == 2 */
  DevBuf comp_state_sc; /* FP32 [512] */
};

/* Pure-C RAII wrapper for a captured CUDA Graph executable (zero <cuda_runtime.h> headers!). */
struct Dsv41GraphExec {
  void* exec = nullptr;
  Dsv41GraphExec() = default;
  ~Dsv41GraphExec() { reset(); }
  Dsv41GraphExec(const Dsv41GraphExec&) = delete;
  Dsv41GraphExec& operator=(const Dsv41GraphExec&) = delete;
  Dsv41GraphExec(Dsv41GraphExec&& o) noexcept : exec(o.exec) { o.exec = nullptr; }
  Dsv41GraphExec& operator=(Dsv41GraphExec&& o) noexcept {
    if (this != &o) {
      reset();
      exec = o.exec;
      o.exec = nullptr;
    }
    return *this;
  }
  void reset() {
    if (exec) {
      loom_cuda_graph_destroy(exec);
      exec = nullptr;
    }
  }
};

struct Dsv41GraphEntry {
  Dsv41GraphExec graph;
  const void* h_hc_ptr = nullptr;
  const void* router_pkt_ptr = nullptr;
  const void* h_router_pkt_ptr = nullptr;
  const void* idx_scores_ptr = nullptr;
  const void* aux_ptr = nullptr;
  int32_t scores_stride = 0;

  bool valid_for(const void* h, const void* rp, const void* hrp, const void* is, const void* aux, int32_t ss) const {
    return graph.exec != nullptr && h_hc_ptr == h && router_pkt_ptr == rp &&
           h_router_pkt_ptr == hrp && idx_scores_ptr == is && aux_ptr == aux && scores_stride == ss;
  }
  void reset() {
    graph.reset();
    h_hc_ptr = nullptr;
    router_pkt_ptr = nullptr;
    h_router_pkt_ptr = nullptr;
    idx_scores_ptr = nullptr;
    aux_ptr = nullptr;
    scores_stride = 0;
  }
};

struct Dsv41SequenceState {
  uint64_t seq_id = 0;
  uint64_t rng_seed = 0;
  int32_t seq_len = 0;
  int32_t last_token = -1;
  bool has_last_token = false;
  bool corrupt = false;
  uint32_t cached_prefix_blocks = 0;
  std::vector<int32_t> token_history; /* Raw token IDs for exact Engram N-gram lookback */

  /* Per-layer 128-slot sliding-window ring buffers (Packed OCP MXFP8 [128, 528 B] = 66 KiB/layer!) */
  std::vector<DevBuf> window_kv;     /* [active_layers] */
  std::vector<DevBuf> mtp_window_kv; /* [active_mtp_layers] */

  /* Shared compressed KV (NVFP4 288 B) + Indexer K (MXFP4 68 B) for kv_source_layers {2, 8, 14, 20} -> 890 B/tok! */
  std::vector<Dsv41KvSourceState> kv_sources;

  /* DSpark last committed main_hidden [1, 15360] BF16 for next draft step! */
  DevBuf dspark_last_main_hidden;
  int32_t dspark_main_pos = -1;
  bool dspark_ready = false;

  /* Lazily allocated non-destructive speculative verify rollback staging (~240 KiB/seq). */
  std::vector<DevBuf> verify_staged_win_kv;       /* [active_num_layers] Packed MXFP8 [8, 528 B] */
  std::vector<DevBuf> verify_staged_comp_kv;      /* [kv_sources.size()] FP32 [8, 512] */
  std::vector<DevBuf> verify_staged_comp_gate;    /* [kv_sources.size()] FP32 [8, 512] */
  std::vector<DevBuf> verify_tmp_comp_state_kv;   /* [kv_sources.size()] FP32 [512] */
  std::vector<DevBuf> verify_tmp_comp_state_sc;   /* [kv_sources.size()] FP32 [512] */

  /* Zero-Recapture Per-Layer CUDA Graphs:
   *   backbone_graphs[mode][T][layer]:
   *     mode = (non_destructive_verify ? 2 : 0) | (capture_dspark_hidden ? 1 : 0), T in 1..8
   *   mtp_layer_graphs[m]: DSpark block m=0..2 (fixed B=5); mtp_tail_graph: final norm + lm_head + 5-step Markov + conf */
  std::vector<Dsv41GraphEntry> backbone_graphs[4][9];
  std::vector<Dsv41GraphEntry> mtp_layer_graphs;
  Dsv41GraphEntry mtp_tail_graph;
};

/* ============================================================================
 * DeepSeek-V4.1-Flash Model Implementation (Flat, Zero CUDA/OS Headers)
 * ============================================================================ */
class Dsv41FlashModel final : public ILoomModel {
 public:
  Dsv41FlashModel() = default;
  ~Dsv41FlashModel() override;

  void set_cpu_pool(LoomCpuPoolHandle pool) override { cpu_pool_ = pool; }
  LoomStatus load(const LoomEngineConfig& cfg) override;
  LoomModelCapabilities capabilities() const override { return caps_; }
  uint64_t host_pinned_bytes() const override;
  uint64_t vram_used_bytes() const override { return vram_used_bytes_; }
  void fill_telemetry(LoomTelemetrySnapshot& out) const override;

  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t* prefix_block_hashes,
                             uint32_t num_prefix_blocks,
                             uint32_t* out_matched_prefix_tokens) override;
  void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) override;

  LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                           const LoomSamplingParams& sampling,
                           int32_t* out_first_tokens) override;
  LoomStatus decode_verify(const LoomDecodeBatchDesc& batch,
                           LoomStepOutput* out_tokens) override;
  LoomStatus step_unified(const LoomUnifiedBatchDesc& batch,
                          LoomStepOutput* out_tokens) override;

 private:
  /* Init helpers (dsv41_init.cpp) */
  LoomStatus parse_config_json(const std::string& config_path);
  LoomStatus upload_linear_mat(const std::string& prefix, Dsv41LinearMat& out, bool required = true);
  LoomStatus upload_bf16_buf(const std::string& name, DevBuf& out, bool required = true);
  LoomStatus upload_f32_buf(const std::string& name, DevBuf& out, bool required = true);
  LoomStatus load_layer_weights(uint32_t layer_id, const std::string& prefix, Dsv41LayerGpu& dst);
  LoomStatus init_rope_tables(int32_t max_pos);
  LoomStatus ensure_rope_tables(int32_t needed_pos);
  LoomStatus ensure_workspace(int32_t max_tokens, int32_t max_comp_len);
  void shrink_workspace_to_decode();
  LoomStatus init_sequence_kv(Dsv41SequenceState& seq);
  LoomStatus ensure_seq_kv(Dsv41SequenceState& seq, int32_t needed_pos);
  void invalidate_seq_graphs(Dsv41SequenceState& seq);
  void invalidate_all_graphs();
  static int32_t adaptive_prefill_chunk(int32_t cur_pos);
  void publish_seq_prefix_blocks(Dsv41SequenceState& seq);
  void evict_prefix_blocks_to_fit(size_t need_bytes);

  LoomStatus ensure_verify_staging(Dsv41SequenceState& seq, int32_t max_verify_t);
  void drain_pending_promote(bool already_synced = false);
  bool apply_hotset_preload(uint32_t& out_l1, uint32_t& out_l2);
  void run_cold_start_self_warmup();
  LoomStatus sample_token_from_row(const Dsv41SequenceState& seq,
                                   const float* logits_dev_row,
                                   const LoomSamplingParams& sampling,
                                   uint64_t step_seed,
                                   int32_t* out_tok,
                                   const int32_t* extra_tokens = nullptr,
                                   size_t extra_len = 0u,
                                   LoomTokenLogprob* out_lp = nullptr);

  /* Forward helpers (dsv41_forward.cpp) */
  LoomStatus run_linear(const Dsv41LinearMat& mat,
                        const void* x_bf16,
                        const void* x_fp8_prequant,
                        const void* x_ue8m0_prequant,
                        int32_t T,
                        void* out_bf16,
                        float beta = 0.0f,
                        void* stream_opt = nullptr);
  LoomStatus run_attention_impl(Dsv41SequenceState& seq,
                                const Dsv41LayerGpu& layer,
                                bool use_devpos,
                                int32_t start_pos,
                                Dsv41KvSourceState* kv_src,
                                size_t kv_src_idx,
                                const void* x_bf16,
                                int32_t T,
                                void* out_bf16,
                                DevBuf* staged_win_kv_out,
                                bool non_destructive,
                                bool act_already_quantized = false,
                                bool use_aux_dag = false);
  LoomStatus run_attention(Dsv41SequenceState& seq,
                           const Dsv41LayerGpu& layer,
                           const void* x_bf16,
                           int32_t T,
                           int32_t start_pos,
                           void* out_bf16,
                           DevBuf* staged_win_kv_out,
                           bool non_destructive) {
    return run_attention_impl(seq, layer, /*use_devpos=*/false, start_pos, nullptr, 0,
                              x_bf16, T, out_bf16, staged_win_kv_out, non_destructive);
  }
  /* Single-packet router+act D2H layout (256B-aligned, T <= 8):
   *   [0..256): topk_ids | [256..512): topk_weights | [512..1792): act_ue8m0
   *   [1792..2048): 1LA next-layer predicted topk_ids (0 extra D2H bytes!) | [2048..2048+T*D): act_fp8 */
  static constexpr size_t kRouterPktIdsOff = 0u;
  static constexpr size_t kRouterPktWtsOff = 256u;
  static constexpr size_t kRouterPktScOff = 512u;
  static constexpr size_t kRouterPktPredIdsOff = 1792u;
  static constexpr size_t kRouterPktFp8Off = 2048u;
  size_t router_pkt_bytes(int32_t T) const {
    return kRouterPktFp8Off + static_cast<size_t>(T) * static_cast<size_t>(cfg_.hidden_size);
  }
  bool can_use_router_pkt(int32_t T) const {
    return T >= 1 && T <= 8 && d_router_pkt_.ptr != nullptr &&
           d_router_pkt_.bytes >= router_pkt_bytes(T);
  }

  LoomStatus run_attn_qkv_proj(const Dsv41LayerGpu& layer, const void* x_bf16, const int32_t* pos_dev,
                               int32_t T, void* cur_win_kv_ptr, const float* cos_tbl, const float* sin_tbl,
                               bool act_already_quantized, bool use_aux_dag = false);
  LoomStatus run_attn_out_proj(const Dsv41LayerGpu& layer, const int32_t* pos_dev, int32_t T,
                               const float* cos_tbl, const float* sin_tbl, void* out_bf16);
  LoomStatus run_engram_injection(const Dsv41LayerGpu& layer, uint32_t l, int32_t T);
  LoomStatus capture_dspark_target_hidden(uint32_t l, int32_t T);
  LoomStatus run_hc_mix_pre_norm(const void* h_ptr, const float* pre_in,
                                 const DevBuf& fn, const DevBuf& scale, const DevBuf& base,
                                 const DevBuf& norm_w, int32_t T,
                                 float* pre_next_out, void* sub_in_opt,
                                 void* fp8_out = nullptr, void* sc_out = nullptr);
  LoomStatus run_ffn_mhc_and_router_pkt(const Dsv41LayerGpu& layer, uint32_t l, int32_t T, bool use_pkt,
                                        bool use_mapped_signal = false, bool include_shared_expert = false,
                                        bool use_aux_dag = false);
  LoomStatus seed_and_save_dspark_hidden(Dsv41SequenceState& seq, int32_t start_pos, int32_t chunk);
  LoomStatus run_chunked_seq_forward(Dsv41SequenceState& seq, const int32_t* token_ids, uint32_t total_len,
                                     bool is_prefill, bool emit_last, const LoomSamplingParams& sampling,
                                     int32_t* out_next_tok, LoomTokenLogprob* lp_out);
  LoomStatus decode_single_seq(Dsv41SequenceState& seq, int32_t tok, uint32_t dk, const LoomSamplingParams& sp,
                               uint32_t* out_acc, int32_t* out_toks, LoomTokenLogprob* lp_out);
  LoomStatus run_attention_devpos(Dsv41SequenceState& seq,
                                  const Dsv41LayerGpu& layer,
                                  Dsv41KvSourceState* kv_src,
                                  size_t kv_src_idx,
                                  const void* x_bf16,
                                  int32_t T,
                                  void* out_bf16,
                                  DevBuf* staged_win_kv_out,
                                  bool non_destructive,
                                  bool act_already_quantized = false,
                                  bool use_aux_dag = false) {
    return run_attention_impl(seq, layer, /*use_devpos=*/true, 0, kv_src, kv_src_idx,
                              x_bf16, T, out_bf16, staged_win_kv_out, non_destructive,
                              act_already_quantized, use_aux_dag);
  }
  LoomStatus run_moe(const Dsv41LayerGpu& layer,
                     const void* x_bf16,
                     int32_t T,
                     void* out_bf16,
                     bool router_already_d2h = false,
                     const void* hc_residual_bf16 = nullptr,
                     const float* hc_post_f32 = nullptr,
                     const float* hc_comb_f32 = nullptr,
                     void* hc_out_x_bf16 = nullptr,
                     bool router_mapped_signal = false,
                     bool shared_already_launched = false);
  LoomStatus run_block(Dsv41SequenceState& seq,
                       const Dsv41LayerGpu& layer,
                       void* inout_h_bf16,
                       float* inout_pre_mix_f32,
                       int32_t T,
                       int32_t start_pos,
                       DevBuf* staged_win_kv_out,
                       bool non_destructive);
  LoomStatus run_backbone_forward(Dsv41SequenceState& seq,
                                  const int32_t* input_ids,
                                  int32_t T,
                                  int32_t start_pos,
                                  bool capture_dspark_hidden,
                                  bool non_destructive_verify,
                                  bool compute_logits,
                                  bool full_logits,
                                  bool begin_cache_step = true,
                                  bool engram_already_prefetched = false);
  LoomStatus run_batched_decode_chunk(const std::vector<Dsv41SequenceState*>& batch_seqs,
                                      const std::vector<int32_t>& batch_toks,
                                      const std::vector<LoomSamplingParams>& batch_samplings,
                                      std::vector<int32_t>& out_next_toks,
                                      std::vector<LoomTokenLogprob*>& out_logprobs);
  LoomStatus run_batched_decode(const std::vector<Dsv41SequenceState*>& batch_seqs,
                                const std::vector<int32_t>& batch_toks,
                                const std::vector<LoomSamplingParams>& batch_samplings,
                                std::vector<int32_t>& out_next_toks,
                                std::vector<LoomTokenLogprob*>& out_logprobs,
                                size_t* out_completed_count = nullptr,
                                LoomStepOutput* out_tokens = nullptr,
                                const uint32_t* slot_indices = nullptr,
                                uint32_t stride = 0u);
  LoomStatus lookup_embed_to_hc(const int32_t* token_ids, int32_t T, void* out_h_hc_bf16);
  LoomStatus commit_verify_state(Dsv41SequenceState& seq, int32_t start_pos, int32_t accepted_count);
  void trigger_async_promote(bool is_prefill);
  void ensure_promote_ready_for_layer(uint32_t cache_lid);
  void drain_pending_la(bool already_synced = false);
  void drain_dualbus_dma_slot(int slot, bool already_synced = false);
  void drain_pending_dualbus_dma(bool already_synced = false);
  const uint8_t* active_router_pkt_host(bool mapped_signal) const {
    return (mapped_signal && d_router_pkt_mapped_.host_ptr)
               ? static_cast<const uint8_t*>(d_router_pkt_mapped_.host_ptr)
               : h_router_pkt_pin_.data();
  }

  /* DSpark 3-layer speculative drafter helpers (dsv41_dspark.cpp) */
  LoomStatus dspark_seed_batch(Dsv41SequenceState& seq,
                               const void* main_hidden_bf16,
                               int32_t start_pos,
                               int32_t count);
  LoomStatus dspark_seed_batched_decode(const std::vector<Dsv41SequenceState*>& ready_seqs,
                                        const std::vector<int32_t>& ready_positions);
  LoomStatus dspark_draft_block(Dsv41SequenceState& seq,
                                int32_t last_tok,
                                int32_t main_pos,
                                std::vector<int32_t>& out_draft_ids,
                                std::vector<float>* out_conf_probs = nullptr);
  LoomStatus run_dspark_attn(Dsv41SequenceState& seq,
                             uint32_t mtp_idx,
                             const Dsv41LayerGpu& layer,
                             const void* x_bf16,
                             const void* main_x_bf16,
                             int32_t block_size,
                             int32_t main_pos,
                             void* out_bf16,
                             bool use_devpos = false,
                             bool act_already_quantized = false);
  LoomStatus decode_verify_dspark(Dsv41SequenceState& seq,
                                  int32_t last_tok,
                                  uint32_t draft_k,
                                  const LoomSamplingParams& sampling,
                                  uint32_t* out_accepted_count,
                                  int32_t* out_accepted_tokens,
                                  LoomTokenLogprob* out_logprobs = nullptr);

  void launch_moe_1la_prefetch(uint32_t cache_lid,
                               int32_t T,
                               int32_t total_slots,
                               int32_t K,
                               bool router_already_d2h,
                               bool use_path_c_cpu,
                               bool& la_launched_next);
  void launch_moe_l3_1la_prefetch(uint32_t cache_lid,
                                  int32_t total_slots,
                                  int32_t K,
                                  bool router_already_d2h,
                                  bool use_path_c_cpu,
                                  bool& l3_la_launched_next);

  static inline void write_ring_window_kv(void* stream,
                                          const void* src_rows,
                                          int32_t T,
                                          int32_t start_pos,
                                          int32_t win,
                                          size_t row_bytes,
                                          void* dst_ring_rows) {
    if (T <= 0) return;
    const int32_t keep = std::min(T, win);
    const int32_t src_off = T - keep;
    const int32_t first_pos = start_pos + src_off;
    const int32_t ring_start = first_pos % win;
    const int32_t part1 = std::min(keep, win - ring_start);
    const uint8_t* src = static_cast<const uint8_t*>(src_rows);
    uint8_t* dst = static_cast<uint8_t*>(dst_ring_rows);
    loom_cuda_memcpy_d2d(stream, dst + static_cast<size_t>(ring_start) * row_bytes,
                         src + static_cast<size_t>(src_off) * row_bytes,
                         static_cast<size_t>(part1) * row_bytes);
    if (part1 < keep) {
      const int32_t part2 = keep - part1;
      loom_cuda_memcpy_d2d(stream, dst,
                           src + static_cast<size_t>(src_off + part1) * row_bytes,
                           static_cast<size_t>(part2) * row_bytes);
    }
  }

  Dsv41Config cfg_{};
  LoomModelCapabilities caps_{};
  std::string model_dir_;
  std::string expert_profile_path_;
  uint32_t active_num_layers_ = 0;
  uint32_t active_mtp_layers_ = 0;
  int32_t max_seq_len_ = 1048576;
  int32_t path_b_min_t_ = 12;
  float dspark_conf_thresh_ = 0.12f;
  bool tier_spec_enabled_ = true;
  /* Empirically validated 2x2 ablation on 48G & 128G: reactive L1/L2 eviction after NVMe I/O is
   * paid degrades throughput (-3.5% to -11.7%) because rejected DSpark drafts act as semantic
   * lookahead prefetches; keep opt-in via LOOM_SPEC_CACHE_ISOLATION={1,2,3} for reproducibility. */
  bool spec_l1_isolation_ = false;
  bool spec_l2_isolation_ = false;
  bool cuda_graphs_enabled_ = true;
  bool profile_enabled_ = false;
  bool fast_profile_enabled_ = false;
  bool loaded_ = false;

  blocks::SafetensorsLoader loader_;
  memory::ShuttlePager shuttle_;
  blocks::GpuExpertCache expert_cache_;
  Dsv41EngramRuntime engram_rt_;
  speculative::TierAwareSpecController tier_spec_;
  LoomCpuPoolHandle cpu_pool_ = nullptr;

  static constexpr int kL2DualBusSlots = 4; /* Slots 0..3: double-buffered 2-expert Dual-Bus waves (half 0={0,1}, half 1={2,3}) */
  static constexpr int kL2LaSlotBase = 4;
  static constexpr int kL2MaxLa = 3;
  static constexpr int kL2SplitSlots = kL2DualBusSlots + kL2MaxLa;
  static constexpr int kDualBusDmaRingSlots = memory::ShuttlePager::kDualBusDmaRingSlots;
  void* compute_stream_ = nullptr;
  void* aux_stream_ = nullptr; /* Secondary CUDA Graph DAG fork/join stream (overlaps hc_mixes/wkv/comp/shared_w3!) */
  void* copy_stream_ = nullptr;
  void* ev_graph_fork_[2] = {};
  void* ev_graph_join_[2] = {};
  void* ev_promote_done_ = nullptr;
  void* ev_compute_before_promote_ = nullptr;
  void* ev_l2_copy_done_[kL2SplitSlots] = {};
  void* ev_l2_compute_done_[kL2SplitSlots] = {};
  void* ev_dualbus_dma_done_[kDualBusDmaRingSlots] = {};
  bool dualbus_dma_in_flight_[kDualBusDmaRingSlots] = {};
  int dualbus_dma_ring_cur_ = 0;
  bool dualbus_half_used_scratch_[2] = {false, false};
  DevBuf d_l2_split_buf_[kL2SplitSlots];
  int32_t l2_gpu_split_pct_ = 44;
  bool l2_gpu_split_explicit_ = false;
  int32_t la_max_k_ = 0; /* Disabled by default: 1LA H2D (427us) stalls compute_stream_ (+4.5ms gsync/step on B=1); enable via LOOM_DSV41_1LA=1..3. */
  int32_t l3_la_k_ = 0;  /* L3->L2 NVMe 1-Layer-Ahead prefetch budget (LOOM_DSV41_L3_1LA=0..4; 0 PCIe H2D stall!). */
  bool la_enabled_ = false;
  int32_t la_count_ = 0;
  uint32_t la_layer_id_ = UINT32_MAX;
  int32_t la_eids_[kL2MaxLa] = {-1, -1, -1};
  bool la_installed_l1_[kL2MaxLa] = {false, false, false};
  bool la_used_scratch_[kL2MaxLa] = {false, false, false};
  blocks::GpuExpertView la_views_[kL2MaxLa]{};
  uint64_t la_launches_ = 0;
  uint64_t la_hits_ = 0;
  uint64_t la_l1_promotes_ = 0;
  uint64_t la_slot_launches_[kL2MaxLa] = {0, 0, 0};
  uint64_t la_slot_hits_[kL2MaxLa] = {0, 0, 0};
  bool promote_in_flight_ = false;
  bool promote_gpu_waited_ = false;
  uint64_t promote_layer_mask_ = 0ULL;
  uint64_t vram_used_bytes_ = 0;

  /* Host-pinned embed table (saves 1.23 GiB VRAM for +70 hot L1 MXFP4 experts!) */
  void* h_embed_bf16_ = nullptr;
  uint64_t h_embed_alloc_bytes_ = 0;
  bool h_embed_pinned_ = false;

  /* GPU backbone weights */
  DevBuf final_norm_bf16_;
  DevBuf lm_head_bf16_;
  std::vector<Dsv41LayerGpu> layers_;
  std::vector<Dsv41MtpLayerGpu> mtp_layers_;

  /* Precomputed RoPE tables on GPU */
  int32_t rope_max_pos_ = 0;
  DevBuf rope_swa_cos_;   /* FP32 [rope_max_pos, 32] */
  DevBuf rope_swa_sin_;
  DevBuf rope_comp_cos_;  /* FP32 [rope_max_pos, 32] (YaRN theta=160000) */
  DevBuf rope_comp_sin_;

  /* Dynamic per-step workspace on GPU */
  int32_t ws_max_tokens_ = 0;
  int32_t ws_idx_tokens_ = 0;
  int32_t ws_max_comp_len_ = 0;
  DevBuf d_h_hc_;          /* BF16 [T, 4, 5120] */
  DevBuf d_h_hc_tmp_;      /* BF16 [T, 4, 5120] */
  DevBuf d_sub_in_;        /* BF16 [T, 5120] */
  DevBuf d_sub_norm_;      /* BF16 [T, 5120] */
  DevBuf d_sub_out_;       /* BF16 [T, 5120] */
  DevBuf d_hc_mixes_;      /* FP32 [T, 24] */
  DevBuf d_hc_pre_;        /* FP32 [T, 4] */
  DevBuf d_hc_pre_next_;   /* FP32 [T, 4] */
  DevBuf d_hc_post_;       /* FP32 [T, 4] */
  DevBuf d_hc_comb_;       /* FP32 [T, 16] */
  DevBuf d_act_fp8_;       /* U8 [T, max_act_k] */
  DevBuf d_act_ue8m0_;     /* U8 [T, max_act_k / 32] */
  DevBuf d_qr_fp8_;        /* U8 [T, 1280] disjoint Q-LoRA MXFP8 scratch for parallel wkv || wq_a+wq_b DAG! */
  DevBuf d_qr_ue8m0_;      /* U8 [T, 40] */
  DevBuf d_qr_;            /* BF16 [T, 1280] */
  DevBuf d_q_;             /* BF16 [T, 64, 512] */
  DevBuf d_kv_cur_;        /* BF16 [T, 512] */
  DevBuf d_kv_cur_mxfp8_;  /* Packed OCP MXFP8 [T, 528 B] */
  DevBuf d_attn_o_;        /* BF16 [T, 64, 512] */
  DevBuf d_wo_a_out_;      /* BF16 [T, 8192] */
  DevBuf d_comp_kv_f32_;   /* FP32 [T, 512] */
  DevBuf d_comp_gate_f32_; /* FP32 [T, 512] */
  DevBuf d_comp_latent_;   /* BF16 [T, 512] */
  DevBuf d_idx_q_;         /* BF16 [T, 32, 128] */
  DevBuf d_idx_k_tmp_;     /* BF16 [T, 128] */
  DevBuf d_idx_weights_;   /* BF16 [T, 32] */
  DevBuf d_idx_scores_;    /* FP32 [T, ws_max_comp_len] */
  DevBuf d_idx_cand_mask_; /* U8   [T, ws_max_comp_len] */
  DevBuf d_idx_topk_;      /* I32  [T, 512] */
  DevBuf d_win_idxs_;      /* I32  [T, 128 + 16] */
  DevBuf d_positions_;     /* I32  [T] */
  DevBuf d_comp_positions_;/* I32  [T] */
  DevBuf d_start_pos_;     /* I32  [1] device-driven step start_pos / main_pos for Zero-Recapture CUDA Graphs */
  DevBuf d_router_pkt_;    /* U8   [2048 + 8 * 5120] contiguous single-packet router + MXFP8 act D2H buffer */
  DevBuf d_router_pkt_mapped_;  /* Host-mapped UVA router+act packet (zero Copy-Engine D2H!) */
  DevBuf d_router_flag_mapped_; /* Host-mapped UVA uint32_t completion sequence counter */
  uint32_t router_signal_seq_ = 0u;
  bool use_mapped_router_signal_ = false;
  bool last_router_pkt_mapped_ = false;

  /* MoE scratch */
  DevBuf d_gate_logits_;   /* FP32 [T, 384] */
  DevBuf d_topk_ids_;      /* I32  [T, 6] */
  DevBuf d_topk_weights_;  /* FP32 [T, 6] */
  DevBuf d_shared_g_;      /* BF16 [T, 2304] */
  DevBuf d_shared_u_;      /* BF16 [T, 2304] */
  DevBuf d_shared_mid_;    /* BF16 [T, 2304] */
  DevBuf d_shared_out_;    /* BF16 [T, 5120] */
  DevBuf d_moe_mid_bf16_;  /* BF16 [T * 6, 2304] */
  DevBuf d_moe_mid_fp8_;   /* U8   [T * 6, 2304] */
  DevBuf d_moe_mid_sc_;    /* U8   [T * 6, 72] */
  DevBuf d_moe_slots_bf16_;/* BF16 [T * 6, 5120] */
  DevBuf d_cpu_out_stage_; /* BF16 [T * 6, 5120] contiguous H2D stage for 1-call GPU scatter (fallback) */
  DevBuf d_cpu_slot_ids_;  /* I32  [T * 6] target slot indices for GPU scatter (fallback) */
  DevBuf d_cpu_out_mapped_[2];   /* Double-buffered UVA mapped CPU MoE output -> 0 Copy-Engine H2D stall! */
  DevBuf d_cpu_slots_mapped_[2]; /* Double-buffered UVA mapped CPU MoE target slot IDs */

  /* Engram scratch */
  DevBuf d_eng_fp8_;       /* U8   [T * 24, 256] */
  DevBuf d_eng_ue8m0_;     /* U8   [T * 24, 8] */
  DevBuf d_eng_fp8_mapped_[2];   /* UVA mapped Engram FP8 stage -> 0 Copy-Engine H2D stall behind 1LA! */
  DevBuf d_eng_ue8m0_mapped_[2]; /* UVA mapped Engram UE8M0 stage */
  DevBuf d_eng_emb_bf16_;  /* BF16 [T, 6144] */
  DevBuf d_eng_kv_bf16_;   /* BF16 [T, 25600] */

  /* Logits & DSpark scratch */
  DevBuf d_logits_f32_;    /* FP32 [max(8, dspark_block_size + 1), 129280] (~4.1 MiB; grows on demand if full_logits && T > 8) */
  DevBuf d_argmax_i32_;    /* I32  [max(T, 16)] */
  DevBuf d_sample_topk_ids_;  /* I32  [16, 64] GPU top-k sampling scratch (avoids 517 KiB D2H/token!) */
  DevBuf d_sample_topk_vals_; /* FP32 [16, 64] */
  DevBuf d_draft_out_;     /* U8   [64]: [0..32) = draft_ids I32[8], [32..64) = conf_probs F32[8] (1-pkt D2H!) */
  DevBuf d_main_hidden_;   /* BF16 [T, 15360] */
  DevBuf d_main_x_;        /* BF16 [T, 5120] */
  DevBuf d_dspark_kv_new_;       /* BF16 [8, 512] */
  DevBuf d_dspark_kv_new_mxfp8_; /* Packed OCP MXFP8 [8, 528 B] */
  DevBuf d_markov_emb_;    /* BF16 [8, 256] */
  DevBuf d_markov_tok_;    /* I32  [1] */

  /* Shared attention state passed across layers within one forward step */
  Dsv41KvSourceState* shared_kv_src_ = nullptr;
  int32_t shared_comp_k_ = 0;

  /* Reusable pinned & scratch host buffers (zero steady-state heap churn / zero pageable DMA bounce!) */
  runtime::PinnedHostBuf h_act_fp8_pin_;
  runtime::PinnedHostBuf h_act_ue8m0_pin_;
  runtime::PinnedHostBuf h_topk_ids_pin_;
  runtime::PinnedHostBuf h_topk_weights_pin_;
  runtime::PinnedHostBuf h_router_pkt_pin_;
  runtime::PinnedHostBuf h_embed_stage_pin_;
  runtime::PinnedHostBuf h_step_pos_pin_;
  runtime::PinnedHostBuf h_step_pre_pin_;
  runtime::PinnedHostBuf h_step_scalar_pin_;
  runtime::PinnedHostBuf h_draft_out_pin_;
  runtime::PinnedHostBuf h_target_toks_pin_;
  runtime::PinnedHostBuf h_sample_topk_ids_pin_;
  runtime::PinnedHostBuf h_sample_topk_vals_pin_;
  runtime::PinnedHostBuf h_cpu_gather_out_pin_;
  runtime::PinnedHostBuf h_cpu_target_slots_pin_;
  std::vector<uint16_t> h_cpu_slot_outs_;
  std::vector<int32_t> h_win_idxs_;
  std::vector<int32_t> h_comp_positions_;
  std::vector<float> h_logits_f32_;
  sampling::SamplerWorkspace sampler_ws_;
  std::vector<uint8_t> h_cpu_gather_fp8_;
  std::vector<uint8_t> h_cpu_gather_sc_;
  std::vector<float> h_cpu_gather_weights_;
  std::vector<LoomMxfp4ExpertPtrs> gpu_expert_ptrs_scratch_;
  std::vector<LoomCpuMxfp4RoutedExpertTask> cpu_moe_tasks_scratch_;
  std::vector<int32_t> cpu_l2_eids_scratch_;
  std::vector<memory::L2ExpertHandle> cpu_l2_handles_scratch_;
  std::vector<int32_t> gpu_l2_eids_scratch_;
  std::vector<memory::L2ExpertHandle> gpu_l2_handles_scratch_;
  std::vector<size_t> l2_order_scratch_;
  std::vector<double> split_weights_scratch_;
  std::vector<int32_t> l3_eids_scratch_;
  std::vector<memory::L2ExpertHandle> l3_handles_scratch_;
  std::vector<std::pair<size_t, memory::L2ExpertHandle>> l3_ready_scratch_;

  std::unordered_map<uint64_t, std::unique_ptr<Dsv41SequenceState>> seqs_;

  /* Cross-Session Block-Hashed Radix Prefix KV Cache (Host-RAM backed, 0 VRAM overhead, 0-ULP exact!).
   * Block size = 16 tokens (exact multiple of ratio-2 compressor -> zero odd-token boundary state!). */
  static constexpr uint32_t kPrefixBlockTokens = blocks::KvPrefixCache::kBlockTokens;
  struct Dsv41PrefixBlock {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint32_t depth = 0;
    uint32_t children_count = 0;
    uint64_t last_access_tick = 0;
    int32_t tokens[kPrefixBlockTokens]{};
    std::vector<uint8_t> comp_kv_payload; /* Per kv_source: [slots_per_blk * HD * 2] + [slots_per_blk * ID * 2] */
    std::vector<uint8_t> win_kv_payload;  /* Optional tail window KV: [active_layers * 16 * HD * 2] */
    std::vector<uint8_t> mtp_win_kv_payload; /* Optional DSpark tail window KV: [active_mtp_layers * 16 * HD * 2] */
    bool has_window_kv = false;
    bool has_mtp_window_kv = false;
    size_t mem_bytes() const {
      return sizeof(*this) + comp_kv_payload.size() + win_kv_payload.size() + mtp_win_kv_payload.size();
    }
  };
  std::unordered_map<uint64_t, Dsv41PrefixBlock> prefix_blocks_;
  uint64_t prefix_cache_budget_bytes_ = 2ULL * 1024 * 1024 * 1024; /* LOOM_PREFIX_CACHE_GIB (default 2 GiB) */
  uint64_t prefix_cache_used_bytes_ = 0;
  uint64_t prefix_access_tick_ = 0;
  uint64_t prefix_cache_hits_ = 0;
  uint64_t prefix_cache_misses_ = 0;
  uint64_t prefix_cache_tokens_saved_ = 0;

  /* Telemetry counters */
  uint64_t total_decode_steps_ = 0;
  uint64_t total_spec_draft_tokens_ = 0;
  uint64_t total_spec_accepted_tokens_ = 0;
  uint64_t total_l1_hits_ = 0;
  uint64_t total_l2_hits_ = 0;
  uint64_t total_l3_misses_ = 0;

  /* Speculative I/O Amplification tracking & shared TieredMoEExecutor scratch (0 extra syncs!) */
  struct StepSpecTierCounts {
    uint32_t u1_total = 0;
    uint32_t l2_by_min_tok[16] = {};
    uint32_t l3_by_min_tok[16] = {};
    double unhidden_l3_ms = 0.0;
  };
  bool spec_verify_active_ = false;
  StepSpecTierCounts spec_tier_counts_{};
  blocks::MoELayerPlan moe_plan_scratch_{};
  std::vector<blocks::MoESpecL1Touch> spec_l1_touches_;
  std::vector<blocks::MoESpecL3Load> spec_l3_loads_;
  std::vector<std::pair<uint32_t, uint32_t>> spec_rejected_l2_scratch_;

  /* Always-Warm Persistent Zipfian Expert Hot-Set (~/.cache/loominfer/hotset/<model_hash>.bin) */
  memory::HotSetTracker hotset_{};
  bool decode_step_track_hotset_ = false;
  bool warmup_track_hotset_ = false;
  uint32_t hotset_preloaded_l1_ = 0;
  uint32_t hotset_preloaded_l2_ = 0;
  std::vector<memory::HotSetRouteRecord> decode_step_routed_;

  /* Optional per-step microsecond profiler (active only when LOOM_PROFILE=1). */
  struct StepProf {
    double promote_us = 0.0;
    double attn_us = 0.0;
    double moe_gate_us = 0.0;
    double moe_l1_us = 0.0;
    double moe_l2_us = 0.0;
    double moe_l3_us = 0.0;
    double moe_red_us = 0.0;
    double lm_head_us = 0.0;
    uint32_t l1_e = 0;
    uint32_t l2_e = 0;
    uint32_t l3_e = 0;
  };
  StepProf prof_{};

  /* Zero-sync host-clock profiler (LOOM_DSV41_FASTPROF=1): ZERO extra cudaStreamSynchronize calls! */
  struct FastProf {
    double prep_us = 0.0;
    double engram_us = 0.0;
    double graph_sync_us = 0.0;
    double plan_l1_us = 0.0;
    double l2_wait_us = 0.0;
    double l2_cpu_us = 0.0;
    double l2_gpu_us = 0.0;
    double l3_wait_us = 0.0;
    double red_enq_us = 0.0;
    double lm_enq_us = 0.0;
    uint32_t u1_e = 0;
    uint32_t u2_cpu = 0;
    uint32_t u2_gpu = 0;
    uint32_t u2_la = 0;
    uint32_t u3_e = 0;
    uint32_t l3_layers = 0;
    uint32_t l3_waves = 0;
  };
  FastProf fprof_{};

  /* Engine-init tuning fields parsed once from TuningConfig */
  bool la_stats_enabled_ = false;
  uint32_t l3_lookahead_k_cfg_ = 0u;
  float l3_lookahead_min_w_ = 0.25f;
  std::string dump_logits_prefix_;
  float mtp_touch_mult_ = 2.5f;
  bool dualbus_l1_promote_ = true;
  bool l2_single_gpu_ = false;
  int32_t la_max_t1_ = 1;
  int32_t la_t1_min_conf_ = 2;
  bool la_l1_promote_ = true;
  int32_t la_min_conf2_ = 5;
};

}  // namespace loom

#endif /* LOOM_MODELS_DSV41_FLASH_INTERNAL_HPP */
