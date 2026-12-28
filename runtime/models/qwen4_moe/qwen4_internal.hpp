#ifndef LOOM_MODELS_QWEN4_MOE_INTERNAL_HPP
#define LOOM_MODELS_QWEN4_MOE_INTERNAL_HPP

#include "loom.h"
#include "loom_cpu_ops.h"
#include "loom_device_ops.h"
#include "loom_ext_qwen4.h"
#include "engram/engram_row_cache.hpp"
#include "execution/workspace.hpp"
#include "loader/safetensors_loader.hpp"
#include "memory/kv_prefix_cache.hpp"
#include "memory/pal.hpp"
#include "memory/radix_cache.hpp"
#include "memory/shuttle_kv_pool.hpp"
#include "memory/shuttle_pager.hpp"
#include "models/model.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"
#include "runtime/mini_json.hpp"
#include "sampling/sampler.hpp"
#include "vision/qwen4_vision_encoder.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace loom {

using runtime::DevBuf;

/* Parsed native HuggingFace config.json (text_config) for Qwen4-MoE (e.g. Qwen4-35B-A3B-NVFP4). */
struct Qwen4Config {
  uint32_t hidden_size = 2048;
  uint32_t hc_count = 4;
  uint32_t hc_lowrank = 256;
  uint32_t num_hidden_layers = 40;
  uint32_t vocab_size = 248320;
  uint32_t max_position_embeddings = 1048576;
  int32_t bos_token_id = 248044;
  int32_t eos_token_id = 248044;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = false;

  /* Hybrid layer schedule: true = QSA full_attention, false = Gated DeltaNet linear_attention. */
  std::vector<bool> layer_is_full_attn;

  /* Gated DeltaNet (linear_attention) */
  uint32_t linear_num_key_heads = 16;
  uint32_t linear_key_head_dim = 128;
  uint32_t linear_num_value_heads = 32;
  uint32_t linear_value_head_dim = 128;
  uint32_t linear_conv_kernel_dim = 4;

  /* QSA Full Attention + Compressed Indexer */
  uint32_t num_attention_heads = 16;
  uint32_t num_key_value_heads = 2;
  uint32_t head_dim = 256;
  float partial_rotary_factor = 0.25f;
  uint32_t rotary_dim = 64;
  float rope_theta = 10000000.0f;
  uint32_t indexer_n_heads = 4;
  uint32_t indexer_kv_heads = 1;
  uint32_t indexer_head_dim = 128;
  uint32_t indexer_budget = 2048;
  uint32_t indexer_compress_ratio = 4;

  /* MoE (Routed NVFP4 + Shared BF16) */
  uint32_t num_experts = 256;
  uint32_t num_experts_per_tok = 8;
  uint32_t moe_intermediate_size = 512;
  uint32_t shared_expert_intermediate_size = 512;
  bool norm_topk_prob = true;

  /* PLE / N-gram Embedding (1-indexed layer IDs in config.json -> layer_idx = id - 1) */
  std::vector<uint32_t> ple_layer_ids;
  uint32_t ple_embed_dim = 2048;
  uint32_t ngram_size = 3;
  uint32_t heads_per_ngram = 8;
  uint32_t ple_conv_kernel_size = 4;
  uint32_t split_ngram_parts = 128;

  /* MTP (Multi-Token Prediction) */
  uint32_t mtp_num_hidden_layers = 0;

  /* Checkpoint quantization hint parsed from config.json quantization_config */
  bool checkpoint_is_fp8 = false;
  int32_t checkpoint_fp8_block_m = 128;
  int32_t checkpoint_fp8_block_k = 128;

  /* Native multimodal vision + Interleaved 3D MRoPE config */
  vision::Qwen4VisionConfig vision_cfg{};
  bool has_vision = false;
  int32_t mrope_section[3] = {11, 11, 10};

  uint32_t hc_hidden_size() const { return hc_count * hidden_size; }
  uint32_t linear_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
  uint32_t linear_val_dim() const { return linear_num_value_heads * linear_value_head_dim; }
  uint32_t linear_conv_dim() const { return 2u * linear_key_dim() + linear_val_dim(); }
  uint32_t ple_num_heads() const { return (ngram_size > 1u ? ngram_size - 1u : 0u) * heads_per_ngram; }
  uint32_t ple_head_dim() const { return ple_num_heads() > 0u ? (ple_embed_dim / ple_num_heads()) : 0u; }
  uint32_t ple_conv_dilation() const { return ngram_size; }
  uint32_t ple_conv_state_len() const { return (ple_conv_kernel_size - 1u) * ple_conv_dilation(); }
};

/* Precision mode for Qwen4 dense backbone projections & lm_head.
 * Loom defaults to pure official checkpoint native BF16 and optionally supports
 * near-lossless Group-32 FP8 W8A16; lossy load-time 4-bit dense re-quantization
 * is intentionally excluded to preserve model accuracy. */
enum class Qwen4DenseQuant : uint8_t {
  kBF16 = 0,
  kFP8 = 1,
  kRowFP8 = 2,
};

inline const char* qwen4_dense_quant_name(Qwen4DenseQuant q) {
  switch (q) {
    case Qwen4DenseQuant::kFP8: return "fp8";
    case Qwen4DenseQuant::kRowFP8: return "mxfp8";
    default: return "bf16";
  }
}

/* Dense 2D projection matrix [rows, cols] stored as native BF16 or Group-32 FP8 W8A16. */
struct Qwen4DenseMat {
  Qwen4DenseQuant quant = Qwen4DenseQuant::kBF16;
  int32_t rows = 0;
  int32_t cols = 0;
  DevBuf data;   /* BF16 [rows, cols] or FP8 E4M3 [rows, cols] */
  DevBuf scales; /* Empty (BF16) or FP16 sf*256 [rows, cols/32] (FP8) */

  void reset() {
    quant = Qwen4DenseQuant::kBF16;
    rows = 0;
    cols = 0;
    data.reset();
    scales.reset();
  }
};

/* Shared host-side parallel quantizers & portable IEEE-754 FP16 helpers (implemented in qwen4_init.cpp). */
uint16_t qwen4_f32_to_f16_rn(float x);
float qwen4_f16_to_f32(uint16_t h);
void qwen4_quantize_bf16_to_fp8_g32(const uint16_t* src_bf16,
                                    int64_t N,
                                    int64_t K,
                                    uint8_t* dst_w,
                                    uint16_t* dst_sf_f16_x256,
                                    int num_threads);
float qwen4_quantize_bf16_to_nvfp4(const uint16_t* src_bf16,
                                   int64_t N,
                                   int64_t K,
                                   uint8_t* dst_w,
                                   uint8_t* dst_sf,
                                   int num_threads);

/* Hyper-Connection GatedResidual weights (pre-mix + optional fused down+inject). */
struct Qwen4HcWeights {
  DevBuf hc_norm;             /* BF16 [hc_count * D] */
  Qwen4DenseMat down_and_inj; /* [hc_lowrank + (has_inject ? hc_count : 0), hc_count * D] */
  Qwen4DenseMat up;           /* [hc_count * D, hc_lowrank] (BF16 or FP8-G32) */
  bool has_inject = false;
};

/* Per-shard NVMe / L2-RAM slice descriptor for FP8 E4M3 PLE embedding table. */
struct Qwen4PleShardSlice {
  pal::FileHandle direct_fd = pal::kInvalidFileHandle;   /* Unbuffered direct handle (non-owning, stored in owner vector) */
  pal::FileHandle fallback_fd = pal::kInvalidFileHandle; /* Buffered shard handle from SafetensorsLoader */
  const uint8_t* ram_ptr = nullptr;                      /* Non-null when ShuttlePaging promoted PLE to L2 Host RAM */
  uint64_t file_offset = 0;
  int64_t start_row = 0;
  int64_t num_rows = 0;
  int64_t embed_dim = 0;  /* 128 bytes per FP8 row */
};

/* PLE (Per-Layer Embedding) layer weights + adaptive L2-RAM / L3-NVMe FP8 N-gram table. */
struct Qwen4PleWeights {
  uint32_t layer_idx = 0;
  float weight_scale = 1.0f;
  std::vector<int64_t> layer_multipliers;       /* [ngram_size] */
  std::vector<int64_t> ngram_heads_offsets;     /* [16] */
  std::vector<int64_t> ngram_heads_vocab_sizes; /* [16] */
  std::vector<Qwen4PleShardSlice> shards;       /* [128] sorted by start_row */
  std::vector<pal::FileHandle> owned_direct_fds; /* Unique direct handles to close on dtor */
  std::vector<pal::MmapRegion> owned_l2_mmaps;   /* Read-only L2 RAM mmaps when l2_ram_resident */
  bool l2_ram_resident = false;
  int64_t total_rows = 0;

  /* 4K-aligned per-worker bounce buffers & persistent 16-thread hybrid spin-then-sleep NVMe I/O pool. */
  static constexpr uint32_t kNumBounceSlots = 16;
  static constexpr size_t kBounceBytes = 16384; /* 16 KiB per slot, 4K aligned */
  std::vector<uint8_t*> bounce_bufs;

  mutable std::mutex io_mu;
  mutable std::condition_variable io_cv;
  mutable std::condition_variable io_done_cv;
  std::vector<std::thread> io_workers;
  mutable std::function<void(uint32_t)> io_jobs[4];
  mutable std::atomic<uint64_t> io_state_atom{0};
  mutable std::atomic<uint32_t> io_pending_atom{0};
  std::atomic<bool> io_stop_atom{false};
  mutable uint64_t io_gen = 0;
  mutable uint32_t io_pending = 0;
  bool io_stop = false;

  /* Strictly-lossless fixed-cap 4-way LRU exact-byte FP8 row cache (0 precision change; eliminates NVMe pread!). */
  size_t row_cache_stride = 0;
  mutable blocks::EngramRowCache row_cache;
  mutable std::vector<std::pair<size_t, int64_t>> pending_misses;
  mutable std::vector<std::pair<size_t, size_t>> pending_dups;
  mutable uint8_t* pending_dst = nullptr;
  mutable const std::atomic<bool>* pending_ok_ptr = nullptr;
  mutable uint64_t cache_hits = 0;
  mutable uint64_t cache_lookups = 0;

  void init_row_cache(size_t cache_mb, size_t head_dim_bytes);
  void start_io_pool();
  void run_parallel_io(uint32_t num_tasks, const std::function<void(uint32_t)>& fn) const;
  void start_parallel_io_async(uint32_t num_tasks, const std::function<void(uint32_t)>& fn) const;
  void wait_parallel_io() const;
  bool has_pending_io() const { return io_pending_atom.load(std::memory_order_acquire) > 0u; }

  /* GPU projection / norm / dilated conv weights. */
  DevBuf key_proj;    /* BF16 [4*D, ple_embed_dim] */
  DevBuf value_proj;  /* BF16 [D, ple_embed_dim] */
  DevBuf norm_key;    /* BF16 [4*D] */
  DevBuf norm_query;  /* BF16 [4*D] */
  DevBuf norm_conv;   /* BF16 [4*D] */
  DevBuf conv1d_w;    /* BF16 [4*D, ple_conv_kernel_size] */

  ~Qwen4PleWeights();
};

/* One Qwen4 decoder layer on device (either Gated DeltaNet or QSA Full Attention + NVFP4 MoE). */
struct Qwen4LayerGpu {
  uint32_t layer_idx = 0;
  bool is_full_attn = false;
  int32_t linear_idx = -1; /* Index into seq.delta_states [0..29] */
  int32_t full_idx = -1;   /* Index into seq.qsa_caches [0..9] */

  Qwen4HcWeights attn_hc;
  Qwen4HcWeights mlp_hc;

  /* Gated DeltaNet weights (valid when !is_full_attn): fused qkv+z+b+a into 1 matrix! */
  Qwen4DenseMat in_proj_all; /* [8192 + 4096 + 32 + 32 = 12352, 2048] */
  DevBuf conv1d_w;           /* BF16 [8192, 4] */
  DevBuf a_log;              /* BF16 [32] */
  DevBuf dt_bias;            /* BF16 [32] */
  DevBuf gdn_norm;           /* BF16 [128] */
  Qwen4DenseMat out_proj;    /* [2048, 4096] */

  /* QSA Full Attention weights (valid when is_full_attn): fused q+k+v+idx into 1 matrix! */
  Qwen4DenseMat qkv_idx_proj; /* [8192 + 512 + 512 + 640 = 9856, 2048] */
  Qwen4DenseMat o_proj;       /* [2048, 4096] */
  DevBuf q_norm;              /* BF16 [256] */
  DevBuf k_norm;              /* BF16 [256] */
  DevBuf indexer_q_norm;      /* BF16 [128] */
  DevBuf indexer_k_norm;      /* BF16 [128] */

  /* MoE weights (all layers): fused shared gate+up+scalar into 1 matrix! */
  DevBuf router_w;           /* BF16 [256, 2048] (always BF16 for exact top-8 routing) */
  Qwen4DenseMat shared_gu_s; /* [512 + 512 + 1 = 1025, 2048] */
  Qwen4DenseMat shared_down; /* [2048, 512] */

  /* Routed expert descriptor table (256 entries pointing into UMA or VRAM slab: NVFP4 or native FP8).
   * In ShuttleGPU-LRU indirect mode, fp8_experts/experts hold L2 Host-Mapped fallback descriptors while
   * d_fp8_experts/d_nvfp4_experts hold the fixed-address GPU pointer table patched live between steps! */
  std::vector<LoomNvfp4ExpertPtrs> experts;
  std::vector<LoomFp8ExpertPtrs> fp8_experts;
  DevBuf d_nvfp4_experts;
  DevBuf d_fp8_experts;
  int32_t nvfp4_w4a4_uniform = 0;
  float nvfp4_uniform_gate_in_scale = 0.0f;

  /* Optional PLE layer (layer_idx == 1 for Qwen4-35B-A3B). */
  std::unique_ptr<Qwen4PleWeights> ple;
};

/* Optional 1-layer Qwen4 native MTP (Multi-Token Prediction) speculative drafter. */
struct Qwen4MtpGpu {
  bool enabled = false;
  DevBuf pre_fc_norm_embedding; /* BF16 [D] (1+w) */
  DevBuf pre_fc_norm_hidden;    /* BF16 [4*D] (group_size=D, 1+w) */
  DevBuf fc_embedding;          /* BF16 [D, D] */
  DevBuf fc_hidden;             /* BF16 [D, D] */
  Qwen4LayerGpu layer;          /* 1 QSA Full Attention + MoE layer */
  DevBuf experts_gate_up_bf16;  /* BF16 [E, 2*I, D] (used when !use_nvfp4_experts) */
  DevBuf experts_down_bf16;     /* BF16 [E, D, I]   (used when !use_nvfp4_experts) */
  DevBuf nvfp4_expert_slab;     /* Contiguous NVFP4 expert slab (saves 1.07 GiB & 5x faster draft MoE!) */
  std::vector<LoomNvfp4ExpertPtrs> nvfp4_experts;
  bool use_nvfp4_experts = false;
  DevBuf fp8_expert_slab;       /* Optional native FP8 MTP expert slab (for FP8 checkpoints) */
  std::vector<LoomFp8ExpertPtrs> fp8_experts;
  int32_t fp8_block_m = 128;
  int32_t fp8_block_k = 128;
  bool use_fp8_experts = false;
  /* Optional draft-only NVFP4 copy of lm_head (used only when target lm_head_ is BF16;
   * when target lm_head_ is FP8-G32, MTP & DFlash2 zero-copy share lm_head_ directly!). */
  DevBuf lm_head_nvfp4_w;       /* U8 [V, D/2] */
  DevBuf lm_head_nvfp4_sf;      /* U8 [V, D/16] (linear on Metal) or swizzled (SM120) */
  float lm_head_nvfp4_scale2 = 1.0f;
  bool use_nvfp4_lm_head = false;
  bool use_sm120_nvfp4_lm_head = false;
  Qwen4HcWeights final_hc;      /* mtp.hyper_connection_mixer (use_combine=False) */
};

/* Per-layer QSA KV + Compressed Indexer cache inside a sequence. */
struct Qwen4QsaSeqCache {
  DevBuf k_cache;    /* BF16 [cap, Hkv, D] or FP8 U8 [cap, Hkv, D] when fp8_kv */
  DevBuf v_cache;    /* BF16 [cap, Hkv, D] or FP8 U8 [cap, Hkv, D] when fp8_kv */
  DevBuf k_sf_cache; /* Empty (BF16) or FP16 (scale*256) [cap, Hkv, D/32] when fp8_kv */
  DevBuf v_sf_cache; /* Empty (BF16) or FP16 (scale*256) [cap, Hkv, D/32] when fp8_kv */
  DevBuf idx_k_raw;  /* BF16 [cap, D_idx] raw pre-norm/pre-rope indexer keys */
  DevBuf idx_k_grp;  /* BF16 [cap / compress_ratio, D_idx] compressed + normed + RoPE'd group keys */
  int32_t cap = 0;
  int32_t num_compressed_groups = 0;
  int32_t idx_raw_ring_cap = 0; /* 0 = linear [cap]; >0 (4096) = ring modulo idx_raw_ring_cap (-2.50 GiB at 1M!) */
  bool fp8_kv = false;
  bool kv_host_mapped = false;
};

/* Optional 5-layer official DFlash2 (Parallel Block-Diffusion + Grouped Dynamic Conv + Candidate Selector) drafter. */
struct Qwen4Dflash2ConvWeights {
  DevBuf base_kernel;       /* BF16 [2, 2, D] (identity folded) */
  DevBuf kernel_projection; /* BF16 [2 * 2 * num_groups = 512, D] */
};

struct Qwen4Dflash2LayerGpu {
  uint32_t layer_idx = 0;
  int32_t swa_window = 0; /* >0 for sliding_attention (2048), 0 for full_attention */
  DevBuf input_layernorm;          /* BF16 [D] */
  DevBuf post_attention_layernorm; /* BF16 [D] */
  Qwen4Dflash2ConvWeights attn_conv;
  Qwen4Dflash2ConvWeights mlp_conv;
  /* Fused [q_proj(Hq*HD), k_proj(Hkv*HD), v_proj(Hkv*HD)] -> [2560, D]
   * Context KV write slices [k_proj, v_proj] directly at row offset Hq*HD (0 extra VRAM!). */
  Qwen4DenseMat qkv_proj;
  Qwen4DenseMat o_proj; /* [D, Hq*HD] */
  DevBuf q_norm;        /* BF16 [HD] */
  DevBuf k_norm;        /* BF16 [HD] */
  /* Fused dense SwiGLU [gate_proj(I), up_proj(I)] -> [2*I, D] + down_proj [D, I] */
  Qwen4DenseMat gate_up_proj;
  Qwen4DenseMat down_proj;
};

struct Qwen4Dflash2KvCache {
  DevBuf k_cache; /* BF16 [cap, Hkv, HD] */
  DevBuf v_cache; /* BF16 [cap, Hkv, HD] */
  int32_t cap = 0;
  int32_t ring_cap = 0; /* >0 for SWA layers (fixed 4096-slot ring -> 4 MiB/layer even at 1M ctx!) */
};

struct Qwen4Dflash2Gpu {
  bool enabled = false;
  uint32_t num_layers = 5;
  uint32_t hidden_size = 2048;
  uint32_t intermediate_size = 6144;
  uint32_t num_attention_heads = 16;
  uint32_t num_key_value_heads = 2;
  uint32_t head_dim = 128;
  uint32_t rotary_dim = 128;
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;
  bool use_gemma_norm = false;
  bool is_causal = true;
  bool has_full_attn_layer = false;
  bool needs_final_layer_aux = false;
  int32_t block_size = 8;
  int32_t num_proposals = 7; /* 1 anchor + 7 parallel proposals */
  int32_t mask_token_id = 248077;
  int32_t conv_taps = 2;
  int32_t conv_group_size = 16;
  int32_t selector_rank = 256;
  int32_t selector_top_k = 16;
  std::vector<uint32_t> target_layer_ids; /* [19, 23, 27, 31, 35] */
  Qwen4DenseQuant dense_quant = Qwen4DenseQuant::kBF16;
  bool use_bf16_lm_head = true;
  float min_cum_prob = 0.0f;

  /* Context projector: concat(5 * D) -> D */
  Qwen4DenseMat fc;   /* [D, 5*D] */
  DevBuf hidden_norm; /* BF16 [D] */
  DevBuf final_norm;  /* BF16 [D] */

  std::vector<Qwen4Dflash2LayerGpu> layers;

  /* Candidate selector: hidden_projection on GPU; [V, 256] codebooks stay zero-copy mmap on host! */
  DevBuf sel_hidden_proj; /* BF16 [rank, D] */
  blocks::SafetensorsLoader loader;
  const uint16_t* pred_codebook_bf16 = nullptr; /* mmap [V, rank] */
  const uint16_t* succ_codebook_bf16 = nullptr; /* mmap [V, rank] */
};

/* Per-sequence recurrent + KV + PLE + optional MTP/DFlash2 speculative rollback state. */
struct Qwen4SeqState {
  static constexpr uint32_t kMaxDraftK = 7;
  uint64_t seq_id = 0;
  uint64_t rng_seed = 42ULL;
  int32_t seq_len = 0;
  bool corrupt = false;
  std::vector<int32_t> token_history; /* Committed token IDs [0..seq_len-1] for block-16 prefix hashing */

  /* 30 Gated DeltaNet layers: FP32 [Hv, Dk, Dv] + BF16 [conv_dim, K-1]
   * When state_slot > 0, these DevBufs borrow fixed slots inside RecurrentStatePool (O(1) Ping-Pong swap!). */
  int32_t state_slot = -1;
  std::vector<DevBuf> delta_states;
  std::vector<DevBuf> delta_conv_states;

  /* 10 QSA Full Attention layers (contiguous fallback OR global ShuttleKvPool when uses_v2_kv == true). */
  int32_t kv_req_slot = -1;
  bool uses_v2_kv = false;
  std::vector<Qwen4QsaSeqCache> qsa_caches;

  /* PLE state (for each PLE layer, typically 1 at layer_idx=1) */
  std::vector<int32_t> ple_prev_tokens; /* [ngram_size - 1], initialized to eos_token_id */
  DevBuf ple_conv_state;                /* BF16 [4*D, (K-1)*dilation] */

  /* MTP speculative drafter per-sequence KV cache, last committed backbone hidden state,
   * and fused committed-only next-step T1 prefetch (eliminates 1 full MTP step + 1 sync/round!). */
  Qwen4QsaSeqCache mtp_qsa_cache;
  int32_t mtp_seq_len = 0;
  DevBuf last_backbone_h;  /* BF16 [1, 4*D] hidden state after final backbone layer for last committed tok */
  bool has_last_backbone_h = false;
  DevBuf mtp_prefetched_h; /* BF16 [1, 4*D] post-MTP hidden state for next step's k=1! */
  float mtp_prefetched_t1_prob = 1.0f;
  int32_t mtp_prefetched_t1 = -1;
  int32_t mtp_prefetched_anchor = -1;
  bool mtp_has_prefetched_t1 = false;
  bool mtp_disabled_for_long_ctx = false;
  bool dflash2_disabled_for_long_ctx = false;

  /* Official 5-layer DFlash2 per-sequence SWA context KV caches (committed positions [0..dflash2_ctx_len-1]). */
  std::vector<Qwen4Dflash2KvCache> dflash2_kv_caches;
  int32_t dflash2_ctx_len = 0;

  /* Bounded lazy staging buffers keeping MTP & DFlash2 KV caches continuously synced across
   * B >= 2 batched decode steps so draining back to B = 1 seamlessly resumes DFlash2 k = 7! */
  static constexpr int32_t kBatchSpecFlush = 16;
  DevBuf batch_mtp_h;              /* BF16 [kBatchSpecFlush, 4*D] (256 KiB lazy) */
  std::vector<int32_t> batch_mtp_toks;
  int32_t batch_mtp_start_pos = 0;
  DevBuf batch_dflash2_aux_h;      /* BF16 [kBatchSpecFlush, 5*D] (320 KiB lazy) */
  int32_t batch_dflash2_count = 0;
  int32_t batch_dflash2_start_pos = 0;

  /* Per-sequence multimodal visual spans & 3D MRoPE coordinate geometry.
   * Heavy `embeddings_bf16` host buffers are released as soon as prefill advances past each span,
   * while lightweight span metadata stays for exact MRoPE & straddling QSA indexer groups. */
  struct VisionSpan {
    int32_t token_offset = 0;
    int32_t num_tokens = 0;
    int32_t grid_rows = 0;
    int32_t grid_cols = 0;
    std::vector<uint16_t> embeddings_bf16;
  };
  std::vector<VisionSpan> vision_spans;
  int32_t mrope_position_delta = 0;

  bool has_vision() const { return !vision_spans.empty(); }
  int32_t last_vision_end() const {
    return vision_spans.empty()
               ? 0
               : (vision_spans.back().token_offset + vision_spans.back().num_tokens);
  }
  int32_t aligned_vision_end(int32_t compress_ratio) const {
    const int32_t ve = last_vision_end();
    if (ve <= 0 || compress_ratio <= 1) return ve;
    return ((ve + compress_ratio - 1) / compress_ratio) * compress_ratio;
  }
  void mrope_pos_for(int32_t pos, int32_t out_pos3[3]) const {
    int32_t shift = 0;
    for (const auto& sp : vision_spans) {
      if (pos < sp.token_offset) {
        const int32_t p = pos + shift;
        out_pos3[0] = p;
        out_pos3[1] = p;
        out_pos3[2] = p;
        return;
      }
      if (pos < sp.token_offset + sp.num_tokens) {
        const int32_t base = sp.token_offset + shift;
        const int32_t rel = pos - sp.token_offset;
        out_pos3[0] = base;
        out_pos3[1] = base + (rel / sp.grid_cols);
        out_pos3[2] = base + (rel % sp.grid_cols);
        return;
      }
      shift += std::max(sp.grid_rows, sp.grid_cols) - sp.num_tokens;
    }
    const int32_t p = pos + shift;
    out_pos3[0] = p;
    out_pos3[1] = p;
    out_pos3[2] = p;
  }
  void release_consumed_vision_embeddings() {
    for (auto& sp : vision_spans) {
      if (!sp.embeddings_bf16.empty() && seq_len >= sp.token_offset + sp.num_tokens) {
        sp.embeddings_bf16.clear();
        sp.embeddings_bf16.shrink_to_fit();
      }
    }
  }

  /* Zero-recapture Split Backbone CUDA Graph caches (L0 + L1..39 so Layer-1 PLE NVMe overlaps L0!). */
  struct BackboneGraphEntry {
    void* exec_l0 = nullptr;
    void* exec_l1 = nullptr;
    int32_t T = 0;
    bool save_verify = false;
    bool capture_dflash2 = false;
    bool sparse_qsa = false;
    const void* delta0_ptr = nullptr;
    const void* delta_conv0_ptr = nullptr;
    const void* ple_conv_ptr = nullptr;
    const void* qsa0_k_ptr = nullptr;
    const void* h_ptr = nullptr;
    const void* rollback_delta0_ptr = nullptr;
    bool single_graph = false;
    int32_t include_lm_mode = 0; /* 0=none, -1=greedy argmax, k>0=GPU topk(k) */
    bool emit_mapped = false;
    bool mixed_sparse_qsa = false;
  };
  std::vector<BackboneGraphEntry> backbone_graphs;
  uint32_t graph_warm_mask = 0;

  void* conv_backup_graph = nullptr;
  const void* conv_backup_dc0_ptr = nullptr;
  const void* conv_backup_ple_ptr = nullptr;

  void* delta_commit_graph = nullptr;
  const void* delta_commit_d0_ptr = nullptr;

  struct RollbackGraphEntry {
    void* exec = nullptr;
    int32_t accepted = 0;
    const void* delta0_ptr = nullptr;
  };
  std::vector<RollbackGraphEntry> rollback_graphs;

  struct MtpGraphEntry {
    void* exec = nullptr;
    int32_t T = 0;
    bool emit_last_draft = false;
    bool want_prob = false;
    bool sparse_qsa = false;
    const void* prev_h_ptr = nullptr;
    const void* out_h_ptr = nullptr;
    const void* out_final_h_ptr = nullptr;
    uint64_t qsa_sig = 0;
    const void* h_ptr = nullptr;
    const void* h_draft_ptr = nullptr;
  };
  std::vector<MtpGraphEntry> mtp_graphs;
  uint32_t mtp_graph_warm_mask = 0;

  struct Dflash2CommitGraphEntry {
    void* exec = nullptr;
    int32_t count = 0;
    uint64_t kv_sig = 0;
    const void* aux_h_ptr = nullptr;
    bool on_aux_stream = false;
  };
  std::vector<Dflash2CommitGraphEntry> dflash2_commit_graphs;

  struct Dflash2GraphEntry {
    void* exec = nullptr;
    uint64_t kv_sig = 0;
    const void* dflash2_h_ptr = nullptr;
    const void* dflash2_sel_pkt_ptr = nullptr;
    const void* h_dflash2_sel_ptr = nullptr;
  };
  std::vector<Dflash2GraphEntry> dflash2_graphs;
  bool dflash2_graph_warm = false;

  static uint64_t mix_sig(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
  uint64_t mtp_qsa_sig() const {
    uint64_t h = 0x517cc1b727220a95ULL;
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.k_cache.ptr));
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.v_cache.ptr));
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.k_sf_cache.ptr));
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.v_sf_cache.ptr));
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.idx_k_grp.ptr));
    h = mix_sig(h, reinterpret_cast<uintptr_t>(mtp_qsa_cache.idx_k_raw.ptr));
    h = mix_sig(h, static_cast<uint64_t>(mtp_qsa_cache.cap));
    return h;
  }
  uint64_t dflash2_kv_sig() const {
    uint64_t h = 0x2545f4914f6cdd1dULL;
    for (const auto& kv : dflash2_kv_caches) {
      h = mix_sig(h, reinterpret_cast<uintptr_t>(kv.k_cache.ptr));
      h = mix_sig(h, reinterpret_cast<uintptr_t>(kv.v_cache.ptr));
      h = mix_sig(h, static_cast<uint64_t>(kv.cap));
      h = mix_sig(h, static_cast<uint64_t>(kv.ring_cap));
    }
    return h;
  }
  template <typename Vec>
  static void destroy_graph_vec(Vec& vec) {
    for (auto& g : vec) {
      if (g.exec) {
        loom_cuda_graph_destroy(g.exec);
        g.exec = nullptr;
      }
    }
    vec.clear();
  }
  void destroy_mtp_graphs() { destroy_graph_vec(mtp_graphs); }
  void destroy_dflash2_graphs() {
    destroy_graph_vec(dflash2_commit_graphs);
    destroy_graph_vec(dflash2_graphs);
  }
  void destroy_backbone_graphs() {
    for (auto& g : backbone_graphs) {
      if (g.exec_l0) loom_cuda_graph_destroy(g.exec_l0);
      if (g.exec_l1) loom_cuda_graph_destroy(g.exec_l1);
      g.exec_l0 = g.exec_l1 = nullptr;
    }
    backbone_graphs.clear();
    if (conv_backup_graph) { loom_cuda_graph_destroy(conv_backup_graph); conv_backup_graph = nullptr; }
    if (delta_commit_graph) { loom_cuda_graph_destroy(delta_commit_graph); delta_commit_graph = nullptr; }
    destroy_graph_vec(rollback_graphs);
    destroy_mtp_graphs();
    destroy_dflash2_graphs();
  }
  ~Qwen4SeqState() { destroy_backbone_graphs(); }
};

/* Model-level reusable rollback workspace for exact 0-ULP speculative verification (allocated lazily once). */
struct Qwen4RollbackScratch {
  bool ready = false;
  std::vector<DevBuf> delta_backup;      /* [30] FP32 [Hv, Dk, Dv] pre-verify backup */
  std::vector<DevBuf> delta_conv_backup; /* [30] BF16 [conv_dim, K-1] pre-verify backup */
  std::vector<DevBuf> verify_qkv_save;   /* [30] BF16 [kMaxDraftK+1, conv_dim] saved pre-conv qkv */
  std::vector<DevBuf> verify_a_save;     /* [30] BF16 [kMaxDraftK+1, Hv] */
  std::vector<DevBuf> verify_b_save;     /* [30] BF16 [kMaxDraftK+1, Hv] */
  DevBuf ple_conv_backup;                /* BF16 [4*D, ple_conv_state_len] */
  DevBuf ple_gv_norm_save;               /* BF16 [kMaxDraftK+1, 4*D] */
  /* Dedicated rollback-stream conv scratch (ZERO aliasing with main stream_ during async overlap!). */
  DevBuf ple_conv_out_tmp;               /* BF16 [kMaxDraftK+1, 4*D] */
  DevBuf qkv_conv_tmp;                   /* BF16 [kMaxDraftK+1, conv_dim] */
  DevBuf qkv_conv_tmp_multi;             /* BF16 [30, kMaxDraftK+1, conv_dim] for 1-launch 30L rollback */
  DevBuf d_rb_layer_descs;               /* LoomQwen4GdnRollbackLayerDesc [30] */
  bool rb_multi_ready = false;
  DevBuf d_rb_meta;                      /* I32 [3] = {state_slot, 0, accepted} for 1-copy V2 rollback graph */
};

/* High-water-mark reusable GPU activation workspace (zero steady-state mallocs). */
struct Qwen4Scratch {
  int32_t max_tokens = 0;
  DevBuf token_ids;    /* I32 [T] */
  DevBuf positions;    /* I32 [T] */
  DevBuf h;            /* BF16 [T, 4*D] */
  DevBuf h_norm;       /* BF16 [T, 4*D] */
  DevBuf hc_down_inj;  /* BF16 [T, hc_lowrank + hc_count] fused HC down + inject output */
  DevBuf hc_splitk16_partial; /* F32 [16, 32, hc_lowrank + hc_count] SM120 fused HC down+up_mix */
  DevBuf hc_down;      /* BF16 [T, hc_lowrank] */
  DevBuf hc_up;        /* BF16 [T, 4*D] */
  DevBuf hc_inj;       /* BF16 [T, 4] */
  DevBuf sub_in;       /* BF16 [T, D] */
  DevBuf sub_out;      /* BF16 [T, D] */

  /* Fused attention / DeltaNet projection output [T, max(12352, 9856)] */
  DevBuf fused_proj;
  /* DeltaNet & QSA shared scratch */
  DevBuf qkv;          /* BF16 [T, 8192] (also q_and_gate [T, 8192]) */
  DevBuf qkv_conv;     /* BF16 [T, 8192] */
  DevBuf z_or_gate;    /* BF16 [T, 4096] */
  DevBuf gdn_a;        /* BF16 [T, 32] */
  DevBuf gdn_b;        /* BF16 [T, 32] */
  DevBuf attn_q;       /* BF16 [T, 4096] */
  DevBuf attn_k;       /* BF16 [T, 512] */
  DevBuf attn_v;       /* BF16 [T, 512] */
  DevBuf attn_out;     /* BF16 [T, 4096] */
  DevBuf idx_qk;       /* BF16 [T, 640] */
  DevBuf idx_q;        /* BF16 [T, 512] */
  DevBuf idx_k;        /* BF16 [T, 128] */
  DevBuf idx_topk;     /* I32  [T, budget + compress_ratio - 1] */
  DevBuf idx_keys_global; /* U32 [chunk_T, max_groups] allocated for >2K CUDA tiled-8 / >32K global indexer */
  size_t idx_keys_global_elems = 0;
  DevBuf attn_split_ws; /* F32 [16, Hq, 16, 258] fixed Split-K=16 workspace for QSA GQA-8 + DFlash2 TC */
  DevBuf idx_grp_tmp;  /* BF16 [max_grp_batch, 128] */
  DevBuf idx_grp_pos;  /* I32  [max_grp_batch] */

  /* MoE scratch */
  DevBuf router_logits;      /* F32  [T, E] */
  DevBuf topk_ids;           /* I32  [T, K] */
  DevBuf topk_ids_remapped;  /* I32  [T, K] remapped [0..U-1] (or hit slots) for L3-tiered ShuttlePaging MoE */
  DevBuf topk_ids_miss;      /* I32  [T, K] remapped miss slots for Hit-First/Miss-Second L3 overlap */
  DevBuf topk_weights;       /* F32  [T, K] */
  DevBuf lookahead_topk_ids; /* I32  [T, K] 1-layer-ahead router lookahead for 16GB/24GB Shuttle L3 prefetch */
  DevBuf lookahead_topk_wts; /* F32  [T, K] */
  DevBuf shared_gu_s_out; /* BF16 [T, 2*I_shared + 1] fused shared gate+up+scalar output */
  DevBuf shared_gate;   /* BF16 [T, I_shared] */
  DevBuf shared_up;     /* BF16 [T, I_shared] */
  DevBuf shared_out;    /* BF16 [T, D] */
  DevBuf shared_scalar; /* BF16 [T, 1] */
  DevBuf embed_tmp;     /* BF16 [T, D] staging for on-demand NVMe embed_tokens */

  /* PLE scratch */
  DevBuf ple_fp8;       /* U8   [T, 2048] */
  DevBuf ple_emb;       /* BF16 [T, 2048] */
  DevBuf ple_k;         /* BF16 [T, 4*D] */
  DevBuf ple_k_norm;    /* BF16 [T, 4*D] */
  DevBuf ple_q_norm;    /* BF16 [T, 4*D] */
  DevBuf ple_v;         /* BF16 [T, D] */
  DevBuf ple_gv;        /* BF16 [T, 4*D] */
  DevBuf ple_gv_norm;   /* BF16 [T, 4*D] */
  DevBuf ple_conv_out;  /* BF16 [T, 4*D] */

  /* Final logits & argmax (supports up to kMaxDraftK + 1 tokens for speculative verify!) */
  DevBuf final_h;       /* BF16 [kMaxDraftK+1, D] */
  DevBuf logits_f32;    /* F32  [kMaxDraftK+1, vocab_size] */
  DevBuf argmax_id;     /* I32  [kMaxDraftK+1] */
  DevBuf argmax_prob;   /* F32  [kMaxDraftK+1] */
  DevBuf sample_topk_ids;  /* I32  [kMaxDraftK+1, 32] GPU top-k for exact T>0 Leviathan verify */
  DevBuf sample_topk_vals; /* F32  [kMaxDraftK+1, 32] */

  /* MTP drafter scratch (sized for T tokens so prefill & decode share 0 extra per-seq allocs) */
  DevBuf mtp_emb_tmp;   /* BF16 [T, D] */
  DevBuf mtp_emb_proj;  /* BF16 [T, D] */
  DevBuf mtp_h_norm;    /* BF16 [T, 4*D] */
  DevBuf mtp_h_in;      /* BF16 [T, 4*D] */
  DevBuf mtp_zero_inj;  /* BF16 [T, 4] all-zeros (2*sigmoid(0)=1.0 broadcast add) */
  DevBuf mtp_step_h;    /* BF16 [1, 4*D] working hidden for autoregressive MTP chain */
  DevBuf shifted_rope_pos;  /* I32  [T] shifted 1D RoPE positions (MTP pos_offset and/or vision mrope_position_delta) */

  /* Official DFlash2 (+ Candidate Selector) scratch */
  DevBuf dflash2_aux_h;         /* BF16 [T, 5*D] captured target hidden features */
  DevBuf dflash2_final_h_all;   /* BF16 [T, D] optional final_hc output if target_layer_ids includes last layer */
  DevBuf dflash2_ctx;           /* BF16 [T, D] projected target context = hidden_norm(fc(aux_h)) */
  DevBuf dflash2_ctx_kv;        /* BF16 [T, 2*Hkv*HD] fused K+V projection of context tokens */
  DevBuf dflash2_h;             /* BF16 [8, D] single-stream draft block hidden states */
  DevBuf dflash2_norm;          /* BF16 [8, D] normalized draft block hidden states */
  DevBuf dflash2_qkv;           /* BF16 [8, Q_DIM + 2*KV_DIM] fused QKV projection */
  DevBuf dflash2_conv_delta;    /* BF16 [8, 512] grouped conv kernel projection */
  DevBuf dflash2_conv_in;       /* BF16 [8, D] grouped conv input/output */
  DevBuf dflash2_mlp_gu;        /* BF16 [8, 2*I_df] fused gate+up projection (I_df=6144) */
  DevBuf dflash2_mlp_gate;      /* BF16 [8, I_df] MLP gate/SwiGLU buffer */
  DevBuf dflash2_mlp_up;        /* BF16 [8, I_df] MLP up buffer */
  DevBuf dflash2_draft_h;       /* BF16 [8, D] final DFlash2 hidden states after norm */
  DevBuf dflash2_sel_pkt;       /* Contiguous 1-D2H packet: [topk_ids | topk_vals | sel_proj_h] */
  size_t dflash2_sel_vals_off = 0;
  size_t dflash2_sel_proj_off = 0;
  size_t dflash2_sel_pkt_bytes = 0;
  void* dflash2_topk_ids_ptr() const { return dflash2_sel_pkt.ptr; }
  void* dflash2_topk_vals_ptr() const {
    return dflash2_sel_pkt.ptr ? (static_cast<uint8_t*>(dflash2_sel_pkt.ptr) + dflash2_sel_vals_off) : nullptr;
  }
  void* dflash2_sel_proj_ptr() const {
    return dflash2_sel_pkt.ptr ? (static_cast<uint8_t*>(dflash2_sel_pkt.ptr) + dflash2_sel_proj_off) : nullptr;
  }

  /* SM120 Native MXFP8 decode activation quant + FP8 prefill cuBLASLt scratch + NVFP4 draft lm_head scratch */
  DevBuf mxfp8_act_fp8;           /* U8   [8, max(4*D, 5*D)] */
  DevBuf mxfp8_act_sc;            /* U8   [8, max(4*D, 5*D)/32] */
  DevBuf mxfp8_sh_act_fp8;        /* U8   [8, D] private MXFP8 activation scratch for aux_stream_ Fork-Join Shared Expert */
  DevBuf mxfp8_sh_act_sc;         /* U8   [8, D/32] private MXFP8 scale scratch for aux_stream_ */
  DevBuf dflash2_commit_pos;      /* I32  [8] private positions scratch for async aux_stream_ dflash2_commit_context_kv */
  DevBuf dflash2_commit_k;        /* BF16 [8, Hkv*HD] private K scratch for async aux_stream_ dflash2_commit_context_kv */
  DevBuf dflash2_commit_mxfp8_fp8;/* U8   [8, 5*D] private MXFP8 activation scratch for async dflash2_commit_context_kv */
  DevBuf dflash2_commit_mxfp8_sc; /* U8   [8, 5*D/32] private MXFP8 scale scratch for async dflash2_commit_context_kv */
  DevBuf fp8_dequant_scratch;  /* BF16 [max_dense_n * max_dense_k] for M > 8 cuBLASLt / BF16 TC prefill */
  DevBuf nvfp4_lm_act_scratch; /* U8   [32 KiB] CUDA-Graph-safe dynamic activation quant for SM120 NVFP4 lm_head */
  DevBuf v2_slot_mapping;      /* I32  [T] physical KV slot indices for V2 paged prefill */
  DevBuf v2_tok_to_seq;        /* I32  [T] sequence index per token (all 0s for single-seq prefill) */
  DevBuf v2_req_slots;         /* I32  [1] single-seq req_slot for V2 paged prefill */
  DevBuf spec_pipe_state;      /* LoomSpecPipeState [1] device-side greedy verify + pipe_state packet */

  /* Lazy 0-ULP Chunk-Union L1 Staging Cache for Host-Mapped ShuttleKV Prefill (discrete GPU, ~35.5 MiB VRAM) */
  DevBuf qsa_stage_k;
  DevBuf qsa_stage_v;
  DevBuf qsa_stage_k_sf;
  DevBuf qsa_stage_v_sf;
  DevBuf qsa_stage_remap;      /* U32  [qsa_stage_remap_cap] epoch-tagged group -> stage slot map */
  DevBuf qsa_stage_uniq;       /* I32  [qsa_stage_cap_groups] unique 4-token group IDs */
  DevBuf qsa_stage_meta;       /* U32  [4] {num_uniq, overflow, 0, 0} */
  DevBuf qsa_stage_topk;       /* I32  [64 * topk_w] remapped stage token indices */
  int32_t qsa_stage_cap_groups = 0;
  int32_t qsa_stage_remap_cap = 0;
  int32_t qsa_stage_topk_elems = 0;
  uint32_t qsa_stage_epoch = 0;
  bool qsa_stage_fp8 = false;

  /* Lazy multimodal 3D MRoPE scratch (0 B allocated for text-only workloads). */
  DevBuf mrope_positions;   /* I32 [mrope_pos_cap, 3] */
  int32_t mrope_pos_cap = 0;
  DevBuf idx_grp_mrope_pos; /* I32 [idx_grp_mrope_cap, 3] */
  int32_t idx_grp_mrope_cap = 0;
};

class Qwen4FlashModel final : public ILoomModel {
 public:
  Qwen4FlashModel() = default;
  ~Qwen4FlashModel() override;

  void set_cpu_pool(LoomCpuPoolHandle pool) override { cpu_pool_ = pool; }
  LoomStatus load(const LoomEngineConfig& cfg) override;
  LoomModelCapabilities capabilities() const override;
  LoomVisionConfig vision_config() const override;
  LoomStatus set_sequence_images(uint64_t seq_id,
                                 const LoomImageInput* images,
                                 uint32_t num_images) override;
  uint64_t host_pinned_bytes() const override {
    return host_pinned_bytes_ + host_reaper_pending_bytes_.load(std::memory_order_relaxed);
  }
  uint64_t vram_used_bytes() const override { return vram_used_bytes_; }
  void fill_telemetry(LoomTelemetrySnapshot& out) const override;

  LoomStatus create_sequence(uint64_t seq_id,
                             const uint64_t* prefix_block_hashes,
                             uint32_t num_prefix_blocks,
                             uint32_t* out_matched_prefix_tokens) override;
  void release_sequence(uint64_t seq_id, bool keep_as_prefix = false) override;
  bool has_sequence(uint64_t seq_id) const override {
    return seqs_.find(seq_id) != seqs_.end();
  }
  bool sequence_is_at_start(uint64_t seq_id) const override {
    auto it = seqs_.find(seq_id);
    return it != seqs_.end() && it->second && it->second->seq_len == 0;
  }

  LoomStatus prefill_chunk(const LoomPrefillBatchDesc& batch,
                           const LoomSamplingParams& sampling,
                           int32_t* out_first_tokens) override;
  LoomStatus decode_verify(const LoomDecodeBatchDesc& batch,
                           LoomStepOutput* out_tokens) override;
  LoomStatus step_unified(const LoomUnifiedBatchDesc& batch,
                          LoomStepOutput* out_tokens) override;

 private:
  /* qwen4_init.cpp */
  LoomStatus parse_config(const std::string& model_dir);
  LoomStatus upload_bf16_tensor(const std::string& name, DevBuf& dst, bool required = true);
  LoomStatus upload_bf16_concat(const std::vector<std::string>& names, DevBuf& dst);
  LoomStatus upload_dense_mat_from(const blocks::SafetensorsLoader& ldr,
                                   const std::string& name,
                                   Qwen4DenseQuant q,
                                   Qwen4DenseMat& dst);
  LoomStatus upload_dense_concat_from(const blocks::SafetensorsLoader& ldr,
                                      const std::vector<std::string>& names,
                                      Qwen4DenseQuant q,
                                      Qwen4DenseMat& dst);
  LoomStatus upload_hc_weights_from(const blocks::SafetensorsLoader& ldr,
                                    const std::string& prefix,
                                    bool has_inject,
                                    Qwen4HcWeights& out);
  LoomStatus upload_dense_mat(const std::string& name, Qwen4DenseQuant q, Qwen4DenseMat& dst);
  LoomStatus upload_dense_concat(const std::vector<std::string>& names, Qwen4DenseQuant q, Qwen4DenseMat& dst);
  LoomStatus upload_hc_weights(const std::string& prefix, bool has_inject, Qwen4HcWeights& out);
  LoomStatus init_ple_layer(uint32_t layer_idx, std::unique_ptr<Qwen4PleWeights>& out_ple);
  LoomStatus init_draft_nvfp4_lm_head();
  LoomStatus init_mtp_drafter();
  LoomStatus init_dflash2_drafter(const std::string& target_model_dir);
  LoomStatus bind_nvfp4_experts();
  LoomStatus ensure_scratch(int32_t T);
  LoomStatus ensure_vision_mrope_scratch(int32_t num_tokens, int32_t num_groups);
  LoomStatus validate_vision_chunk(const Qwen4SeqState& seq,
                                   const int32_t* toks,
                                   int32_t pos0,
                                   int32_t T,
                                   bool is_prefill,
                                   bool emit_next) const;
  LoomStatus inject_vision_embeddings(const Qwen4SeqState& seq,
                                      int32_t pos0,
                                      int32_t T,
                                      int32_t hc_mult,
                                      void* dst_ptr);
  LoomStatus upload_mrope_positions(const Qwen4SeqState& seq,
                                    int32_t start_pos,
                                    int32_t T,
                                    int32_t pos_extra,
                                    int32_t min_grp_cap,
                                    const int32_t*& out_d_mrope);
  LoomStatus ensure_idx_keys_global(size_t num_u32);
  bool ensure_qsa_l1_stage(int32_t max_groups, int32_t topk_w, bool fp8_kv, int32_t* out_sub_t);
  void release_qsa_l1_stage();
  void enqueue_async_host_free(std::vector<runtime::DevBuf::DetachedHostBuf>&& batch);
  void drain_async_host_reaper();
  void stop_async_host_reaper();
  LoomStatus ensure_qsa_cache_capacity(Qwen4QsaSeqCache& c, int32_t cur_len, int32_t needed_len,
                                       bool force_host_kv = false);
  LoomStatus ensure_seq_qsa_capacity(Qwen4SeqState& seq, int32_t needed_len);
  LoomStatus ensure_dflash2_kv_capacity(Qwen4SeqState& seq, int32_t needed_len);
  LoomStatus ensure_rollback_scratch();
  LoomStatus init_v2_pools();
  void reclaim_kv_pool_for_long_ctx();
  void restore_reclaimed_kv_pool();
  LoomStatus shrink_rpool_for_long_ctx_uma(Qwen4SeqState& seq);
  void release_seq_dflash2_kv(Qwen4SeqState& seq);
  void disable_seq_mtp_for_long_ctx(Qwen4SeqState& seq);
  static int32_t next_qsa_kv_slab_cap(int32_t cur_cap, int32_t needed_len, int32_t max_ctx, int32_t align_r);
  void sync_seq_state_views(Qwen4SeqState& seq);
  LoomStatus migrate_seq_kv_to_contiguous(Qwen4SeqState& seq, int32_t needed_len);

  /* Cross-session block-16 Radix Prefix Cache (Host-RAM LRU, 0 extra VRAM, 0-ULP bit-exact restore!) */
  struct Qwen4PrefixQsaSlice {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> k_sf;
    std::vector<uint8_t> v_sf;
    std::vector<uint8_t> idx_k_grp;
    std::vector<uint8_t> idx_k_raw_tail;
    int32_t num_compressed_groups = 0;
    int32_t raw_tail_start = 0;
    int32_t raw_tail_count = 0;
  };
  struct Qwen4PrefixDflash2Slice {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    int32_t ring_cap = 0;
    int32_t len = 0; /* Full length if ring_cap==0, else live ring buffer rows [0..min(dflash2_ctx_len, ring_cap)-1] */
  };
  struct Qwen4PrefixEntry {
    uint64_t hash = 0;
    int32_t num_tokens = 0;
    int32_t mtp_seq_len = 0;
    int32_t dflash2_ctx_len = 0;
    uint64_t last_access_tick = 0;
    size_t bytes = 0;
    bool fp8_kv = false;
    bool has_last_backbone_h = false;
    bool v2_radix_only = false; /* True for lightweight periodic GDN+Conv+PLE checkpoints backed by ShuttleKvPool L1/L2 Radix */
    std::vector<int32_t> tokens;
    std::vector<int32_t> ple_prev_tokens;
    std::vector<uint8_t> delta_states_buf;
    std::vector<uint8_t> delta_conv_buf;
    std::vector<uint8_t> ple_conv_buf;
    std::vector<uint8_t> last_backbone_h_buf;
    std::vector<Qwen4PrefixQsaSlice> qsa_layers;
    bool has_mtp_qsa = false;
    Qwen4PrefixQsaSlice mtp_qsa;
    std::vector<Qwen4PrefixDflash2Slice> dflash2_layers;
  };
  void evict_prefix_cache_to_fit(size_t extra_bytes);
  LoomStatus save_prefix_snapshot(Qwen4SeqState& seq, bool radix_only_checkpoint = false);
  LoomStatus restore_prefix_snapshot(Qwen4SeqState& seq, const Qwen4PrefixEntry& entry,
                                     bool v2_kv_already_matched = false);

  /* qwen4_ple.cpp */
  uint8_t* ensure_host_ple_buf(size_t bytes);
  void compute_ple_ngram_rows(const Qwen4PleWeights& ple,
                              std::vector<int32_t>& prev_tokens,
                              const int32_t* input_ids,
                              int32_t num_tokens,
                              std::vector<int64_t>& out_rows) const;
  bool gather_ple_fp8_l2(const Qwen4PleWeights& ple,
                         const int64_t* rows,
                         size_t num_lookups,
                         uint8_t* dst_fp8) const;
  bool pread_ple_fp8_rows(const Qwen4PleWeights& ple,
                          const std::vector<int64_t>& rows,
                          uint8_t* dst_fp8) const;
  void start_ple_pread_async(const Qwen4PleWeights& ple,
                             const int64_t* rows,
                             size_t num_lookups,
                             uint8_t* dst_fp8,
                             std::atomic<bool>& ok_flag) const;
  LoomStatus prefetch_ple_fp8(const Qwen4PleWeights& ple,
                              Qwen4SeqState& seq,
                              const int32_t* host_token_ids,
                              int32_t T);
  LoomStatus run_ple_layer(const Qwen4PleWeights& ple,
                           Qwen4SeqState& seq,
                           int32_t T,
                           bool save_verify_gv_norm = false);

  /* qwen4_forward.cpp */
  LoomStatus run_dense_linear_slice_on(void* exec_stream,
                                       const Qwen4DenseMat& w,
                                       int32_t row_offset,
                                       int32_t num_rows,
                                       const void* a_bf16,
                                       int32_t m,
                                       void* out_bf16,
                                       float beta = 0.0f,
                                       bool mxfp8_preq = false,
                                       void* mxfp8_fp8 = nullptr,
                                       void* mxfp8_sc = nullptr);
  LoomStatus run_dense_linear_bf16(const Qwen4DenseMat& w,
                                   const void* a_bf16,
                                   int32_t m,
                                   void* out_bf16,
                                   float beta = 0.0f,
                                   bool mxfp8_act_prequantized = false);
  LoomStatus run_dense_linear_bf16_slice(const Qwen4DenseMat& w,
                                         int32_t row_offset,
                                         int32_t num_rows,
                                         const void* a_bf16,
                                         int32_t m,
                                         void* out_bf16);
  LoomStatus run_gated_attn_out_proj(const Qwen4DenseMat& proj, const void* z_ptr, const void* gdn_norm_w,
                                     int32_t T, int32_t n_heads, int32_t head_dim, bool is_gdn);
  LoomStatus run_dense_linear_f32out(const Qwen4DenseMat& w,
                                     const void* a_bf16,
                                     int32_t m,
                                     float* out_f32);
  LoomStatus run_hc_pre(const Qwen4HcWeights& hc,
                        const void* d_h,
                        int32_t T,
                        void* d_out_mixed,
                        void* d_out_hn,
                        void** out_raw_inj_ptr,
                        int32_t* out_inj_stride = nullptr,
                        bool skip_norm_quant = false,
                        void* out_mxfp8_fp8 = nullptr,
                        void* out_mxfp8_sc = nullptr,
                        bool* out_mxfp8_emitted = nullptr);
  LoomStatus run_deltanet_layer(const Qwen4LayerGpu& lg,
                                Qwen4SeqState& seq,
                                int32_t T,
                                bool save_verify_inputs = false);
  LoomStatus compress_pending_qsa_groups(const Qwen4LayerGpu& lg,
                                         Qwen4QsaSeqCache& cache,
                                         int32_t total_kv_len,
                                         int32_t rope_pos_offset = 0,
                                         const Qwen4SeqState* mrope_seq = nullptr);
  LoomStatus run_qsa_layer(const Qwen4LayerGpu& lg,
                           Qwen4QsaSeqCache& cache,
                           int32_t start_pos,
                           int32_t T,
                           int32_t rope_pos_offset = 0,
                           bool graph_mode = false,
                           const int32_t* d_mrope_pos3 = nullptr,
                           const Qwen4SeqState* mrope_seq = nullptr);
  LoomStatus run_qsa_layer_v2_paged(const Qwen4LayerGpu& lg,
                                    int32_t T,
                                    const int32_t* d_pos,
                                    const int32_t* d_slot_mapping,
                                    const int32_t* d_req_slots,
                                    const int32_t* d_tok_to_seq,
                                    bool sparse_qsa,
                                    bool use_global_idx,
                                    bool sub_in_mxfp8_ready = false,
                                    bool mixed_sparse_qsa = false,
                                    const int32_t* d_rope_pos = nullptr,
                                    int32_t rope_pos_offset = 0,
                                    const int32_t* d_mrope_pos3 = nullptr,
                                    int32_t mrope_grp_g0 = 0,
                                    int32_t mrope_grp_ng = 0,
                                    const int32_t* d_grp_mrope_pos3 = nullptr);
  LoomStatus copy_dflash2_aux_if_target(uint32_t layer_idx, const void* src_bf16, int32_t T);
  LoomStatus run_hc_inject_only(const void* inj_ptr, int32_t inj_stride, int32_t T, void* h_inout = nullptr);
  LoomStatus run_hc_inject_or_norm(const Qwen4HcWeights& next_hc, const void* inj_ptr,
                                   int32_t inj_stride, int32_t T, bool* out_fused, void* h_inout = nullptr);
  const Qwen4PleWeights* find_single_ple_layer() const;
  static inline const Qwen4PleWeights* find_single_l1_ple(const std::vector<Qwen4LayerGpu>& layers,
                                                          uint32_t active_n) {
    if (active_n <= 1u || layers[0].ple || !layers[1].ple) return nullptr;
    for (uint32_t l = 2u; l < active_n; ++l) {
      if (layers[l].ple) return nullptr;
    }
    return layers[1].ple.get();
  }
  LoomStatus stage_l2_ple_rows(const Qwen4PleWeights& ple, std::vector<int32_t>& ple_prev,
                               const int32_t* tokens, int32_t T, uint8_t* ple_hbuf,
                               std::vector<int64_t>& step_rows);
  void rollback_qsa_ple_meta(Qwen4SeqState& seq, int32_t start_pos, int32_t accepted_tokens,
                             const std::vector<int32_t>& old_ple_prev, const int32_t* verify_tokens);
  LoomStatus run_draft_lm_head_f32out(const void* h_bf16, int32_t m, bool allow_nvfp4);
  void log_spec_verify(const char* tag, int32_t start_pos, int32_t actual_k, int32_t max_k,
                       float cum_prob, bool greedy, const int32_t* verify_toks,
                       const int32_t* target_toks, const int32_t* accepted_toks, uint32_t accepted) const;
  const void* select_next_fused_hc_norm(uint32_t next_layer, uint32_t end_layer, bool allow_final) const;
  LoomStatus dedup_host_topk_experts(size_t tk_count);
  int32_t dispatch_host_moe_topk(const LoomFp8ExpertPtrs* fp8_e, const LoomNvfp4ExpertPtrs* nv_e,
                                 int32_t num_e, const int32_t* topk_dev, int32_t T, int32_t phase);
  int32_t dispatch_indirect_moe_topk(const Qwen4LayerGpu& lg, int32_t T);
  LoomStatus wait_async_backbone_barriers();
  LoomStatus run_final_lm_head(int32_t T, bool prev_norm_fused, bool capture_dflash2_aux,
                               int32_t lm_mode, bool d2h_argmax);
  LoomStatus dispatch_v2_batched_subset(const std::vector<uint32_t>& v2_idxs,
                                        const std::vector<Qwen4SeqState*>& v2_seqs,
                                        const std::vector<int32_t>& v2_toks,
                                        const std::vector<LoomSamplingParams>& v2_samps,
                                        uint32_t stride, LoomStepOutput* out_tokens,
                                        std::vector<uint8_t>& handled);
  LoomStatus try_decode_verify_spec(Qwen4SeqState& seq, int32_t tok, uint32_t dk,
                                    const LoomSamplingParams& sampling, uint32_t* out_acc,
                                    int32_t* out_toks, LoomTokenLogprob* lp_slot, bool* out_handled);
  LoomStatus run_v2_backbone_layers(int32_t num_seqs,
                                    int32_t T,
                                    bool save_verify_inputs,
                                    bool capture_dflash2_aux,
                                    bool sparse_qsa,
                                    bool use_global_idx,
                                    bool has_final_lm,
                                    bool* out_prev_norm_fused,
                                    const std::function<LoomStatus()>& before_layer1 = {},
                                    bool mixed_sparse_qsa = false,
                                    int32_t rope_pos_offset = 0);
  LoomStatus run_backbone_v2_single(Qwen4SeqState& seq,
                                    const int32_t* host_token_ids,
                                    int32_t start_pos,
                                    int32_t T,
                                    bool save_verify_inputs,
                                    bool capture_dflash2_aux,
                                    int32_t include_lm_mode,
                                    bool eligible_cuda_graph,
                                    const std::function<LoomStatus()>& before_layer1 = {});
  LoomStatus run_batched_decode_v2(const std::vector<Qwen4SeqState*>& batch_seqs,
                                   const std::vector<int32_t>& batch_last_toks,
                                   const std::vector<LoomSamplingParams>& batch_samplings,
                                   std::vector<int32_t>& out_next_toks,
                                   std::vector<LoomTokenLogprob>* out_logprobs = nullptr);
  LoomStatus run_shared_expert_compute(const Qwen4LayerGpu& lg, int32_t T, const void** out_scalar_ptr);
  LoomStatus run_shared_expert(const Qwen4LayerGpu& lg, int32_t T);
  LoomStatus embed_lookup_tokens(const int32_t* host_token_ids, int32_t T, int32_t hc_mult, void* dst_dev);
  LoomStatus run_moe_layer(const Qwen4LayerGpu& lg, int32_t T);
  LoomStatus run_moe_and_inject_parallel(const Qwen4LayerGpu& lg,
                                         int32_t T,
                                         const void* inj_ptr,
                                         int32_t inj_stride,
                                         void* h_inout,
                                         const void* next_hc_norm_w = nullptr,
                                         bool* out_fused_next_norm = nullptr,
                                         bool sub_in_mxfp8_ready = false);
  LoomStatus run_backbone_tokens(Qwen4SeqState& seq,
                                 const int32_t* host_token_ids,
                                 int32_t start_pos,
                                 int32_t T,
                                 bool save_verify_inputs,
                                 bool profile_step,
                                 bool ple_already_staged = false,
                                 bool capture_dflash2_aux = false,
                                 bool ple_async_inflight = false,
                                 std::atomic<bool>* ple_async_ok = nullptr,
                                 int32_t include_lm_mode = 0);
  LoomStatus forward_tokens(Qwen4SeqState& seq,
                            const int32_t* host_token_ids,
                            int32_t T,
                            bool emit_next_token,
                            bool sync_mtp_cache,
                            const LoomSamplingParams& sampling,
                            int32_t* out_next_token,
                            bool ple_already_staged = false,
                            LoomTokenLogprob* out_logprob = nullptr);
  LoomStatus forward_prefill_chunks(Qwen4SeqState& seq,
                                    const int32_t* host_token_ids,
                                    uint32_t len,
                                    bool emit_last,
                                    bool sync_mtp_cache,
                                    const LoomSamplingParams& sampling,
                                    int32_t* out_next_token,
                                    LoomTokenLogprob* out_logprob = nullptr);
  LoomStatus prefill_with_prefix_cache(Qwen4SeqState& seq,
                                       const int32_t* token_ids,
                                       uint32_t len,
                                       bool emit_last,
                                       const LoomSamplingParams& sampling,
                                       int32_t* out_next_token,
                                       LoomTokenLogprob* out_logprob = nullptr);
  LoomStatus stage_batch_spec_row(Qwen4SeqState& seq,
                                  int32_t pos,
                                  int32_t tok_in,
                                  const void* new_h_ptr,
                                  const void* dflash2_aux_row_ptr);
  LoomStatus flush_batch_spec_sync(Qwen4SeqState& seq);
  LoomStatus sample_from_logits(const Qwen4SeqState& seq,
                                const LoomSamplingParams& sampling,
                                uint64_t step_salt,
                                int32_t* out_tok,
                                const int32_t* extra_tokens = nullptr,
                                size_t extra_len = 0u,
                                LoomTokenLogprob* out_logprob = nullptr);
  LoomStatus verify_spec_logits_sampling(const Qwen4SeqState& seq,
                                         const LoomSamplingParams& sampling,
                                         int32_t start_pos,
                                         int32_t actual_k,
                                         const int32_t* verify_toks,
                                         uint32_t* out_accepted_count,
                                         int32_t* out_accepted_tokens,
                                         bool topk_already_computed = false,
                                         LoomTokenLogprob* out_logprobs = nullptr);

  /* qwen4_mtp.cpp */
  LoomStatus wait_rollback_on_main_stream();
  struct GraphCaptureScope {
    bool& flag;
    explicit GraphCaptureScope(bool& f) noexcept : flag(f) { flag = true; }
    ~GraphCaptureScope() noexcept { flag = false; }
  };
  void note_mapped_step_signal_submitted() noexcept {
    ++step_signal_seq_;
    last_step_used_mapped_signal_ = true;
  }
  int32_t publish_mapped_step_signal(const void* src_dev, size_t pkt_bytes) noexcept {
    const int32_t rc = loom_dev_publish_pkt_and_signal(
        stream_, src_dev, d_step_pkt_mapped_.ptr, pkt_bytes,
        static_cast<uint32_t*>(d_step_flag_mapped_.ptr));
    if (rc == 0 && !graph_capturing_ && !graph_runner_.is_capturing()) {
      note_mapped_step_signal_submitted();
    }
    return rc;
  }
  template <typename Fn>
  static bool capture_and_launch_graph(void* stream, const char* tag, Fn&& body, void*& out_exec) {
    if (runtime::capture_graph_guarded(stream, std::forward<Fn>(body), out_exec)) {
      return true;
    }
    if (tag) {
      std::fprintf(stderr, "[Loom][Qwen4][Graph] %s capture failed\n", tag);
    }
    return false;
  }
  LoomStatus run_v2_multilayer_rollback_body(int32_t state_slot, int32_t accepted_input_tokens, void* rb_stream);
  bool will_use_v2_pingpong(const Qwen4SeqState& seq, int32_t T) const noexcept;
  LoomStatus backup_conv_states(Qwen4SeqState& seq, bool will_pingpong);
  LoomStatus commit_delta_states(Qwen4SeqState& seq, bool async_rollback_stream = false);
  LoomStatus run_mtp_step(Qwen4SeqState& seq,
                          const void* d_prev_h_4stream,
                          const int32_t* host_tokens,
                          int32_t start_pos,
                          int32_t T,
                          bool emit_last_draft,
                          void* d_out_h_last,
                          int32_t* out_draft_token,
                          float* out_draft_prob = nullptr,
                          void* d_out_final_h_last = nullptr,
                          bool async_no_sync = false);
  LoomStatus decode_verify_mtp(Qwen4SeqState& seq,
                               int32_t last_token,
                               uint32_t draft_k,
                               const LoomSamplingParams& sampling,
                               uint32_t* out_accepted_count,
                               int32_t* out_accepted_tokens,
                               LoomTokenLogprob* out_logprobs = nullptr);
  LoomStatus rollback_verify_state(Qwen4SeqState& seq,
                                   int32_t start_pos,
                                   int32_t accepted_input_tokens,
                                   const std::vector<int32_t>& old_ple_prev,
                                   const int32_t* verify_tokens,
                                   bool async_rollback_stream = false);

  /* qwen4_dflash2.cpp */
  LoomStatus wait_dflash2_commit_on_main_stream();
  LoomStatus dflash2_commit_context_kv(Qwen4SeqState& seq,
                                       int32_t start_pos,
                                       int32_t count,
                                       bool async_aux_stream = false,
                                       bool stream_already_idle = false);
  LoomStatus decode_verify_dflash2(Qwen4SeqState& seq,
                                   int32_t last_token,
                                   uint32_t draft_k,
                                   const LoomSamplingParams& sampling,
                                   uint32_t* out_accepted_count,
                                   int32_t* out_accepted_tokens,
                                   LoomTokenLogprob* out_logprobs = nullptr);

  Qwen4Config cfg_{};
  uint32_t active_num_layers_ = 0;
  uint32_t num_linear_layers_ = 0;
  uint32_t num_full_layers_ = 0;
  bool loaded_ = false;
  bool unified_memory_ = false;
  bool cuda_graph_enabled_ = false;
  uint32_t decode_warm_mask_ = 0; /* bit 0: T==1 warmed, bit 1: T in [2..8] warmed */
  uint32_t mtp_warm_mask_ = 0;    /* bit 0: T==1 warmed, bit 1: T in [2..8] warmed */
  bool profile_stages_ = false;

  LoomCpuPoolHandle cpu_pool_ = nullptr;
  void* stream_ = nullptr;
  void* aux_stream_ = nullptr;
  void* moe_fork_ev_ = nullptr;
  void* moe_join_ev_ = nullptr;
  void* rollback_stream_ = nullptr;
  void* rollback_done_ev_ = nullptr;
  bool rollback_inflight_ = false;
  void* dflash2_commit_start_ev_ = nullptr;
  void* dflash2_commit_done_ev_ = nullptr;
  bool dflash2_commit_inflight_ = false;
  uint64_t est_expert_bytes_ = 0;
  blocks::SafetensorsLoader loader_{};
  memory::ShuttlePager shuttle_{};
  uint64_t shuttle_expert_budget_bytes_ = 0;
  bool experts_l3_tiered_ = false;
  bool l3_layer_pinned_ = false;
  uint32_t l3_lookahead_k_ = 0; /* 0 = off, >0 = max 1-layer-ahead L3 prefetch experts/layer */
  float l3_lookahead_min_w_ = 0.0f;
  std::vector<int32_t> l3_host_topk_ids_;
  std::vector<int32_t> l3_host_lookahead_ids_;
  std::vector<float> l3_host_lookahead_wts_;
  std::vector<int32_t> l3_lookahead_cands_;
  std::vector<int32_t> l3_unique_eids_;
  std::vector<float> l3_unique_weights_;
  std::vector<int32_t> l3_remapped_topk_;
  std::vector<int32_t> l3_hit_topk_;
  std::vector<int32_t> l3_miss_topk_;
  std::vector<size_t> l3_hit_idx_;
  std::vector<size_t> l3_miss_idx_;
  std::vector<memory::L2ExpertHandle> l3_hit_handles_;
  std::vector<memory::L2ExpertHandle> l3_miss_handles_;
  std::vector<LoomNvfp4ExpertPtrs> l3_active_experts_;
  std::vector<LoomNvfp4ExpertPtrs> l3_hit_experts_;
  std::vector<LoomNvfp4ExpertPtrs> l3_miss_experts_;
  std::vector<LoomFp8ExpertPtrs> l3_active_fp8_experts_;
  std::vector<LoomFp8ExpertPtrs> l3_hit_fp8_experts_;
  std::vector<LoomFp8ExpertPtrs> l3_miss_fp8_experts_;

  bool moe_is_fp8_ = false;
  int32_t moe_fp8_block_m_ = 128;
  int32_t moe_fp8_block_k_ = 128;
  bool moe_fp8_scale_f16_x256_ = false;

  void* l3_router_ev_ = nullptr;

  /* On-demand NVMe F_NOCACHE embed_tokens streaming for 16GB/24GB L3-tiered mode:
   * frees ~970 MiB of UMA RAM (+570 hot expert frames!) using an 8 MiB direct-mapped host cache. */
  static constexpr size_t kEmbedCacheSlots = 2048;
  bool embed_l3_ondemand_ = false;
  uint32_t embed_shard_id_ = 0;
  uint64_t embed_file_offset_ = 0;
  uint8_t* embed_bounce_4k_ = nullptr;
  std::vector<int32_t> embed_cache_tags_;
  std::vector<uint16_t> embed_cache_data_;
  std::vector<uint16_t> host_embed_rows_;

  /* Discrete-GPU-only device copy of NVFP4 expert slab (full resident OR L1 hot cache pool). */
  DevBuf d_expert_slab_{};
  uint64_t est_post_expert_vram_bytes_ = 0;

  /* Discrete-GPU ShuttlePaging L1 VRAM hot expert cache (activated when the expert slab
   * exceeds L1 VRAM, backed by L2 pinned RAM / L3 NVMe). When L2 host memory is pinned and
   * mapped, ShuttleGPU-LRU uses fixed-address indirect GPU tables for single-launch CUDA Graph capture. */
  bool experts_l1_cached_ = false;
  bool experts_l1_indirect_ = false;
  uint32_t l1_capacity_ = 0;
  uint32_t l1_used_ = 0;
  size_t l1_slot_stride_ = 0;
  uint32_t l1_clock_hand_ = 0;
  uint64_t l1_pin_gen_ = 0;
  uint64_t l1_layer_calls_ = 0;
  uint64_t l1_hits_ = 0;
  uint64_t l1_misses_ = 0;
  uint64_t l1_h2d_bytes_ = 0;
  uint64_t l1_indirect_steps_ = 0;
  bool l1_moe_ev_recorded_ = false;
  bool l1_h2d_ev_recorded_ = false;
  bool l1_promote_inflight_ = false;
  void* h2d_stream_ = nullptr;
  void* h2d_done_ev_ = nullptr;
  void* l1_moe_done_ev_ = nullptr;
  DevBuf d_expert_hits_{};
  runtime::PinnedHostBuf h_expert_hits_pin_;
  runtime::PinnedHostBuf h_l1_promote_pin_;
  std::vector<uint32_t> h_expert_hits_;
  std::vector<float> l1_all_scores_;
  std::vector<int32_t> l1_key_to_slot_; /* [active_num_layers_ * E] -> slot or -1 */
  std::vector<int32_t> l1_slot_key_;    /* [l1_capacity_] -> global expert key or -1 */
  std::vector<float> l1_slot_score_;    /* [l1_capacity_] decaying LFU score */
  std::vector<uint64_t> l1_slot_pin_gen_;
  std::vector<LoomNvfp4ExpertPtrs> l1_slot_ptrs_;
  std::vector<LoomFp8ExpertPtrs> l1_slot_fp8_ptrs_;
  LoomStatus run_moe_layer_l1_cached(const Qwen4LayerGpu& lg, int32_t T);
  LoomStatus wait_l1_promote_on_main_stream();
  LoomStatus maintain_indirect_l1_experts(bool force_now = false);

  /* Global dense weights */
  Qwen4DenseQuant dense_quant_ = Qwen4DenseQuant::kBF16;
  Qwen4DenseQuant dense_proj_quant_ = Qwen4DenseQuant::kBF16;
  Qwen4DenseQuant hc_quant_ = Qwen4DenseQuant::kBF16;
  Qwen4DenseQuant lm_head_quant_ = Qwen4DenseQuant::kBF16;
  bool sm120_mxfp8_active_ = false;
  bool qsa_kv_fp8_ = false;
  DevBuf embed_tokens_{};
  Qwen4DenseMat lm_head_{};
  Qwen4HcWeights final_hc_{};
  std::vector<Qwen4LayerGpu> layers_;
  Qwen4MtpGpu mtp_{};
  Qwen4Dflash2Gpu dflash2_{};
  bool draft_lm_head_inited_ = false;

  /* Active sequences, recycled graph-warm sequence pool, cross-session prefix cache & reusable scratch */
  memory::RecurrentStatePool rpool_{};
  int32_t saved_rpool_slots_ = 0;
  size_t saved_rpool_delta_bytes_ = 0;
  size_t saved_rpool_conv_bytes_ = 0;
  size_t saved_rpool_ple_conv_bytes_ = 0;
  bool rpool_shrunk_for_long_ctx_ = false;
  uint64_t total_vram_bytes_ = 0;
  memory::ShuttleKvPool kv_pool_{};
  memory::ShuttleKvPoolConfig saved_kv_pool_cfg_{};
  bool kv_pool_reclaimed_ = false;
  runtime::LoomGraphRunner graph_runner_{};
  runtime::LoomGraphRunner rb_graph_runner_{};
  int32_t verify_scratch_slot_ = -1;
  bool v2_pools_active_ = false;
  uint32_t batch_min_b_ = 4u;
  std::vector<int32_t> host_slot_mapping_;
  std::unordered_map<uint64_t, std::unique_ptr<Qwen4SeqState>> seqs_;
  std::vector<std::unique_ptr<Qwen4SeqState>> recycled_seqs_;
  int32_t dflash2_max_ctx_len_ = 131072;
  uint32_t max_active_seqs_ = 32u;
  bool force_shuttle_kv_ = false;
  bool shuttle_kv_logged_ = false;
  uint64_t prefix_cache_budget_bytes_ = 0;
  uint64_t prefix_cache_used_bytes_ = 0;
  uint64_t prefix_cache_tick_ = 0;
  uint64_t prefix_cache_hits_ = 0;
  uint64_t prefix_cache_misses_ = 0;
  uint64_t prefix_cache_tokens_saved_ = 0;
  int32_t prefix_checkpoint_interval_ = 2048; /* Periodic GDN+Conv+PLE Radix checkpoint interval (tokens, 0=off) */
  std::unordered_map<uint64_t, std::unique_ptr<Qwen4PrefixEntry>> prefix_cache_;
  Qwen4Scratch scratch_{};
  Qwen4RollbackScratch rollback_{};
  std::vector<uint8_t> host_ple_fp8_;
  uint8_t* host_ple_pinned_ = nullptr;
  size_t host_ple_pinned_cap_ = 0;
  std::vector<int64_t> host_ple_rows_;
  std::vector<int32_t> host_positions_;
  std::vector<int32_t> host_rope_positions_;
  std::vector<int32_t> host_mrope_positions_;
  std::vector<int32_t> host_grp_mrope_positions_;
  vision::Qwen4VisionEncoder vision_encoder_{};
  std::vector<float> host_logits_;
  runtime::PinnedHostBuf h_dflash2_sel_pin_;
  runtime::PinnedHostBuf h_mtp_draft_pin_;
  runtime::PinnedHostBuf h_main_io_pin_;
  runtime::PinnedHostBuf h_verify_argmax_pin_;
  runtime::PinnedHostBuf h_aux_pos_pin_;
  runtime::PinnedHostBuf h_rb_meta_pin_;
  DevBuf d_step_pkt_mapped_;
  DevBuf d_step_flag_mapped_;
  uint32_t step_signal_seq_ = 0u;
  bool use_mapped_step_signal_ = false;
  bool last_step_ran_fused_lm_ = false;
  bool last_step_used_v2_pingpong_ = false;
  bool last_step_used_mapped_signal_ = false;
  bool graph_capturing_ = false;
  uint32_t main_io_ring_ = 0;
  uint32_t aux_pos_ring_ = 0;
  uint32_t rb_meta_ring_ = 0;
  sampling::SamplerWorkspace sampler_ws_;

  /* Telemetry */
  uint64_t vram_used_bytes_ = 0;
  uint64_t host_pinned_bytes_ = 0;
  /* Background reaper for async large host-mapped KV teardown (>= 256 MiB, zero release_sequence() tail stall!) */
  std::mutex host_reaper_mu_;
  std::condition_variable host_reaper_cv_;
  std::condition_variable host_reaper_done_cv_;
  std::vector<runtime::DevBuf::DetachedHostBuf> host_reaper_queue_;
  std::thread host_reaper_thread_;
  bool host_reaper_stop_ = false;
  bool host_reaper_busy_ = false;
  int32_t host_reaper_device_id_ = 0;
  std::atomic<uint64_t> host_reaper_pending_bytes_{0};
  mutable uint64_t ple_pread_calls_ = 0;
  mutable double ple_pread_total_us_ = 0.0;
  uint64_t mtp_verify_steps_ = 0;
  uint64_t mtp_total_accepted_ = 0;
  bool mtp_verbose_ = false;
  int32_t mtp_pos_offset_ = 0; /* Configurable diagnostic offset (default 0) */
  float mtp_min_cum_prob_ = 0.25f; /* Confidence-gated MTP early-stop threshold */
  const LoomExtQwen4Ops* qwen4_ops_ = nullptr;
};

}  // namespace loom

#endif /* LOOM_MODELS_QWEN4_MOE_INTERNAL_HPP */
