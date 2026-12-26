#ifndef LOOM_C_API_H
#define LOOM_C_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_API __attribute__((visibility("default")))

#define LOOM_ABI_VERSION 4u
#define LOOM_PREFIX_BLOCK_TOKENS 16u
#define LOOM_MAX_TOP_LOGPROBS 20u
#define LOOM_EFFECTIVE_CONFIG_V1_SIZE 64u
#define LOOM_VISION_CONFIG_V1_SIZE 40u

typedef struct LoomEngine* LoomEngineHandle;

typedef enum LoomStatus {
  LOOM_OK = 0,
  LOOM_ERR_INVALID_ARG = -1,
  LOOM_ERR_OOM_VRAM = -2,
  LOOM_ERR_OOM_HOST = -3,
  LOOM_ERR_IO = -4,
  LOOM_ERR_CUDA = -5,
  LOOM_ERR_UNSUPPORTED_MODEL = -6,
  LOOM_ERR_CAPACITY = -7,    /* Retryable / queueable resource capacity exhaustion */
  LOOM_ERR_NOT_FOUND = -8,   /* Unknown seq_id (sequences are never implicitly created) */
  LOOM_ERR_SEQ_CORRUPT = -9, /* Non-retryable: sequence state partially mutated after unrecoverable error */
  LOOM_ERR_INTERNAL = -10,   /* Internal invariant violation */
} LoomStatus;

typedef enum LoomDrafterKind {
  LOOM_DRAFTER_NONE = 0,
  LOOM_DRAFTER_MTP = 1,
  LOOM_DRAFTER_DFLY2 = 2,
} LoomDrafterKind;

/* Explicit presence bitmask for LoomEngineConfig scalar/string fields.
 * Eliminates zero-sentinel ambiguity so CLI values like `--device 0` or `--no-warmup`
 * deterministically override OS environment variables and loom.toml. */
typedef enum LoomConfigFlags {
  LOOM_CFG_NONE             = 0u,
  LOOM_CFG_HAS_DEVICE_ID    = (1u << 0),
  LOOM_CFG_HAS_CPU_CORES    = (1u << 1),
  LOOM_CFG_HAS_PINNED_BUD   = (1u << 2),
  LOOM_CFG_HAS_MAX_LAYERS   = (1u << 3),
  LOOM_CFG_HAS_VRAM_BUDGET  = (1u << 4),
  LOOM_CFG_HAS_RAM_BUDGET   = (1u << 5),
  LOOM_CFG_HAS_DENSE_QUANT  = (1u << 6),
  LOOM_CFG_HAS_DRAFT_DIR    = (1u << 7),
  LOOM_CFG_HAS_AUTO_WARMUP  = (1u << 8),
} LoomConfigFlags;

#define LOOM_CFG_ALL_VALID_MASK 0x1FFu

/* Key/value override entry for validated internal runtime and kernel knobs. */
typedef struct LoomConfigOverride {
  const char* key;
  const char* value;
} LoomConfigOverride;

/* Read-only capabilities reported once at startup so the control plane stays model-agnostic. */
typedef struct LoomModelCapabilities {
  uint32_t num_layers;
  uint32_t hidden_size;
  uint32_t vocab_size;
  uint32_t max_context_len;
  uint32_t max_active_seqs;
  uint32_t kv_bytes_per_token_host;
  bool has_engram;
  uint32_t num_engram_layers;
  uint32_t engram_n_hashes;
  LoomDrafterKind drafter_kind;
  uint32_t max_draft_k;
  bool supports_stream_mem_ops;
} LoomModelCapabilities;

/* Strictly versioned C11 engine initialization descriptor (96 bytes, zero implicit padding).
 * Precedence:
 *   - device_id, vram_budget_gib, ram_budget_gib, dense_quant, draft_model_dir, auto_warmup,
 *     and overrides[]: CLI (set_flags / overrides[]) > OS Environment > loom.toml > Auto Defaults.
 *   - cpu_compute_cores, pinned_budget_bytes, max_layers_override: CLI (set_flags) > loom.toml > Auto Defaults
 *     (these three scalar engine knobs have no separate OS environment variable layer). */
typedef struct LoomEngineConfig {
  uint32_t struct_size;                 /* Must equal sizeof(LoomEngineConfig) (96) */
  uint32_t set_flags;                   /* Bitmask of LoomConfigFlags indicating explicit caller values */
  const char* hf_model_dir;             /* Native Hugging Face safetensors directory */
  const char* config_toml_path;         /* Optional tuning config file path (NULL if none) */
  const char* dense_quant;              /* Optional dense precision ("bf16" or "fp8") when HAS_DENSE_QUANT */
  const char* draft_model_dir;          /* Optional speculative draft model dir when HAS_DRAFT_DIR */
  uint64_t pinned_budget_bytes;         /* Optional pinned host RAM cap when HAS_PINNED_BUD */
  double vram_budget_gib;               /* Optional L1 VRAM budget in GiB (> 0) when HAS_VRAM_BUDGET */
  double ram_budget_gib;                /* Optional L2 host RAM budget in GiB (> 0) when HAS_RAM_BUDGET */
  int32_t device_id;                    /* GPU device index (>= 0) when HAS_DEVICE_ID */
  uint32_t cpu_compute_cores;           /* Physical cores for CPU MoE pool (0 = auto) when HAS_CPU_CORES */
  uint32_t max_layers_override;         /* Dev switch: 0 = all layers, N = truncate when HAS_MAX_LAYERS */
  bool dummy_weights;                   /* Dev/test switch: synthetic mock engine without model weights */
  bool auto_warmup;                     /* Enable cold-start auto warmup when HAS_AUTO_WARMUP */
  uint8_t reserved_pad[2];              /* Explicit alignment padding (must be 0) */
  const LoomConfigOverride* overrides;  /* Optional [num_overrides] validated internal overrides */
  uint32_t num_overrides;               /* Number of entries in overrides[] */
  uint32_t reserved_abi_pad;            /* Explicit tail padding for 8-byte alignment (must be 0) */
} LoomEngineConfig;

typedef struct LoomSamplingParams {
  float temperature;
  float top_p;
  int32_t top_k;
  uint64_t seed;
  /* Extended sampling controls (neutral defaults: min_p=0.0, repetition_penalty=1.0 or 0.0,
   * frequency_penalty=0.0, presence_penalty=0.0). */
  float min_p;
  float repetition_penalty;
  float frequency_penalty;
  float presence_penalty;
  /* Optional logprobs controls (zero-init = disabled with zero overhead). */
  uint32_t top_logprobs;    /* 0..=LOOM_MAX_TOP_LOGPROBS: top-N alternative logprobs to return */
  uint32_t return_logprobs; /* 0 = off, 1 = return chosen logprob (+ top_logprobs) */
} LoomSamplingParams;

/* Single candidate (token_id, logprob) entry returned when top_logprobs > 0. */
typedef struct LoomLogprobEntry {
  int32_t token_id;
  float logprob;
} LoomLogprobEntry;

/* Per-emitted-token logprob summary (valid when LoomStepOutput.token_logprobs != NULL
 * and sequence requested logprobs via LoomSamplingParams.return_logprobs != 0 or top_logprobs > 0). */
typedef struct LoomTokenLogprob {
  int32_t token_id;
  float logprob;
  uint32_t num_top_logprobs;
  uint32_t reserved_pad;
  LoomLogprobEntry top_logprobs[LOOM_MAX_TOP_LOGPROBS];
} LoomTokenLogprob;

/* Output tokens accepted for each sequence in a Unified step. */
typedef struct LoomStepOutput {
  uint32_t num_seqs;
  uint32_t* accepted_counts; /* [num_seqs], each in [0, max_draft_k + 1] */
  int32_t* accepted_tokens;  /* [num_seqs * (max_draft_k + 1)] stride-packed */
  /* Optional logprobs output buffer (NULL = disabled).
   * When non-NULL, stride-packed [num_seqs * (max_draft_k + 1)] matching accepted_tokens. */
  LoomTokenLogprob* token_logprobs;
} LoomStepOutput;

/* Per-sequence slice inside a Unified (mixed Prefill + Decode) step. */
typedef struct LoomUnifiedSeqDesc {
  uint64_t seq_id;
  uint32_t token_offset;     /* Start index inside batch.token_ids */
  uint32_t num_tokens;       /* Prefill chunk length (>=1) or 1 (last committed token for decode) */
  uint32_t pos_offset;       /* Starting KV position for this sequence slice */
  uint32_t draft_k;          /* 0 for prefill or non-spec decode; >0 for speculative decode */
  bool is_prefill_chunk;     /* true = prefill chunk; false = decode/spec-verify */
  bool emit_next_token;      /* true = emit sampled/verified token(s); false = intermediate prefill chunk */
  LoomSamplingParams sampling;
} LoomUnifiedSeqDesc;

/* Single-pass ragged mixed batch (no separate Prefill vs Decode phase boundary). */
typedef struct LoomUnifiedBatchDesc {
  uint32_t num_seqs;
  const LoomUnifiedSeqDesc* seqs; /* [num_seqs] */
  uint32_t total_input_tokens;
  const int32_t* token_ids;       /* [total_input_tokens] */
} LoomUnifiedBatchDesc;

/* L1 zero-overhead telemetry snapshot. */
typedef struct LoomTelemetrySnapshot {
  double gpu_expert_hit_rate;
  double hisparse_kv_hit_rate;
  double engram_prefetch_ready_rate;
  double l3_prefetch_hit_rate;
  double avg_draft_accept_len;
  double measured_imc_gbps;
  uint64_t vram_used_bytes;
  uint64_t host_pinned_bytes;
  uint64_t host_kv_used_bytes;
  uint64_t gpu_expert_hits;
  uint64_t gpu_expert_misses;
  uint32_t gpu_expert_cache_slots;
  uint32_t gpu_expert_cache_used;
  double engram_prefetch_wait_us;
  uint64_t prefix_cache_hits;
  uint64_t prefix_cache_misses;
  uint64_t prefix_cache_tokens_saved;
  uint64_t prefix_cache_bytes_used;
  uint64_t vram_total_bytes;
  uint32_t is_unified_memory;
  uint32_t reserved_pad;
  uint32_t hotset_preloaded_l1;
  uint32_t hotset_preloaded_l2;
  uint64_t hotset_tokens_observed;
} LoomTelemetrySnapshot;

/* Effective resolved runtime configuration reported by a live engine after merging
 * CLI > OS Environment > loom.toml > Built-in Defaults.
 * Callers set struct_size >= LOOM_EFFECTIVE_CONFIG_V1_SIZE; the engine copies
 * min(struct_size, sizeof(LoomEffectiveConfig)) bytes and writes back the copied size. */
typedef struct LoomEffectiveConfig {
  uint32_t struct_size;         /* In: caller buffer size (>= 64); Out: copied byte count */
  uint32_t reserved_pad;        /* Caller MUST set 0 */
  int32_t device_id;            /* Effective resolved GPU device index */
  uint32_t cpu_compute_cores;   /* Configured CPU compute cores (0 = auto) */
  uint32_t cpu_pool_threads;    /* Actual spawned CPU MoE worker thread count */
  uint32_t max_layers_override; /* Effective layer cap (0 = all layers) */
  uint64_t pinned_budget_bytes; /* Effective pinned RAM cap (0 = auto) */
  double vram_budget_gib;       /* > 0.0 when explicitly set, 0.0 when auto/unset */
  double ram_budget_gib;        /* > 0.0 when explicitly set, 0.0 when auto/unset */
  char dense_quant[16];         /* NUL-terminated effective dense quant ("auto", "bf16", "fp8") */
} LoomEffectiveConfig;

/* Versioned read-only multimodal vision capabilities reported by a live engine (40 bytes).
 * Callers set struct_size >= LOOM_VISION_CONFIG_V1_SIZE; the engine copies
 * min(struct_size, sizeof(LoomVisionConfig)) bytes and writes back the copied size. */
typedef struct LoomVisionConfig {
  uint32_t struct_size;          /* In: caller buffer size (>= 40); Out: copied byte count */
  uint32_t enabled;              /* 1 if active model supports native image vision, 0 otherwise */
  uint32_t patch_size;           /* ViT patch size in pixels (e.g. 16) */
  uint32_t merge_size;           /* Spatial merge factor (e.g. 2) */
  uint32_t min_pixels;           /* smart_resize minimum pixel budget (e.g. 4096) */
  uint32_t max_pixels;           /* smart_resize maximum pixel budget (e.g. 4194304) */
  uint32_t use_image_newline;    /* 1 if per-row image_newline token is appended */
  int32_t image_start_token_id;  /* Special <image_start> token ID (e.g. 120118) */
  int32_t image_end_token_id;    /* Special <image_end> token ID (e.g. 120119) */
  int32_t image_token_id;        /* Special <image_pad> token ID (e.g. 120120) */
} LoomVisionConfig;

/* Single decoded RGB8 image span bound to a sequence before its first prefill step (24 bytes). */
typedef struct LoomImageInput {
  const uint8_t* rgb_bytes;      /* Packed RGB8 [height * width * 3] bytes (borrowed for call duration) */
  uint32_t width;                /* Source image width in pixels (> 0) */
  uint32_t height;               /* Source image height in pixels (> 0) */
  uint32_t token_offset;         /* Starting token offset of image_token_id span in prompt */
  uint32_t num_tokens;           /* Expected vision token count for this image (> 0) */
} LoomImageInput;

/* === Step-Granularity Lifecycle & Execution Entry Points (12 LOOM_API symbols) ===
 *
 * Process, Threading & Exception Firewall Contract:
 *   - Single-Engine-Per-Process: at most ONE live LoomEngineHandle may exist
 *     in a process at a time (device/kernel scratch pools are process-scoped).
 *     Attempting a concurrent second loom_engine_init returns LOOM_ERR_CAPACITY
 *     until loom_engine_shutdown completes.
 *   - Single-Thread Ownership: all calls on a live LoomEngineHandle
 *     (create/release/set_logit_mask/step/telemetry/shutdown) MUST be serialized
 *     by the caller on one owning engine thread (no internal hot-path mutex).
 *   - Caller Thread Affinity Hygiene: Loom NEVER silently alters the calling
 *     thread's CPU affinity mask unless explicitly opted in via LOOM_PIN_DRIVER_THREAD=1.
 *   - C++ Exception Firewall: NO C++ exception ever unwinds across this C ABI.
 *     std::bad_alloc maps to LOOM_ERR_OOM_HOST; other exceptions map to
 *     LOOM_ERR_INTERNAL with diagnostic text retrievable via loom_last_error().
 *
 * Step-Level Transactional Failure Semantics (All-or-Nothing Per Sequence):
 *   - Unknown seq_id returns LOOM_ERR_NOT_FOUND (no implicit sequence creation).
 *   - pos_offset is a strict invariant assertion: it MUST equal the sequence's
 *     committed KV length in the engine, or LOOM_ERR_INVALID_ARG is returned.
 *   - All input token IDs MUST satisfy 0 <= id < vocab_size (LOOM_ERR_INVALID_ARG).
 *   - A batch MUST NOT contain duplicate seq_id entries (LOOM_ERR_INVALID_ARG).
 *   - Pre-commit errors (LOOM_ERR_INVALID_ARG, LOOM_ERR_CAPACITY, LOOM_ERR_OOM_VRAM,
 *     LOOM_ERR_OOM_HOST) leave the sequence's committed KV/recurrent state untouched
 *     so callers may retry or abort cleanly.
 *   - Unrecoverable errors AFTER irreversible GPU/recurrent state mutation poison the
 *     sequence and return LOOM_ERR_SEQ_CORRUPT (non-retryable): callers MUST abort
 *     the request and call loom_seq_release(handle, seq_id, false). Any subsequent
 *     step on a poisoned sequence immediately returns LOOM_ERR_SEQ_CORRUPT, and
 *     poisoned sequences are NEVER snapshotted into the prefix cache.
 *   - Partial-completion observation & commit ordering: callers may pre-fill
 *     out_tokens->accepted_counts[i] with UINT32_MAX before loom_step_unified.
 *     Models commit slices in batch index order `0..num_seqs-1` and NEVER write
 *     accepted_counts[i] or advance seq_len until all post-verify state commits and
 *     rollbacks for sequence i succeed. On failure after partial commits, the first
 *     index `k` whose accepted_counts[k] remains UINT32_MAX is the failing slice, and
 *     subsequent slices `k+1..` remain pre-commit and retryable unless the engine
 *     explicitly poisoned them. */

/* 1. Return the runtime C ABI version (LOOM_ABI_VERSION). */
LOOM_API uint32_t loom_abi_version(void);

/* 2. Return the last error diagnostic message for the calling thread.
 * Never returns NULL (returns "" when the last Loom C API call on this thread
 * succeeded with LOOM_OK). Valid until the next Loom C API call on the same thread. */
LOOM_API const char* loom_last_error(void);

/* 3. Strictly versioned engine initializer: validates cfg->struct_size == sizeof(LoomEngineConfig),
 * reserved_pad == 0, reserved_abi_pad == 0, and valid set_flags/overrides. */
LOOM_API LoomStatus loom_engine_init(const LoomEngineConfig* cfg,
                                     LoomEngineHandle* out_handle,
                                     LoomModelCapabilities* out_caps);

/* 4. Shut down and free a live engine handle (NULL is a safe no-op). */
LOOM_API void loom_engine_shutdown(LoomEngineHandle handle);

/* 5. Allocate a sequence slot, optionally matching cached KV prefix blocks. */
LOOM_API LoomStatus loom_seq_create(LoomEngineHandle handle,
                                    uint64_t seq_id,
                                    const uint64_t* prefix_block_hashes,
                                    uint32_t num_prefix_blocks,
                                    uint32_t* out_matched_prefix_tokens);

/* 6. Release a sequence slot, optionally retaining its KV blocks in the prefix cache.
 * Idempotent: releasing an unknown or already-released seq_id is a safe no-op returning LOOM_OK. */
LOOM_API LoomStatus loom_seq_release(LoomEngineHandle handle,
                                     uint64_t seq_id,
                                     bool keep_as_prefix);

/* 7. Set or clear an optional per-sequence allowed-token bitset mask for structured decoding.
 *   seq_id:         MUST identify a live sequence created via loom_seq_create (otherwise returns
 *                   LOOM_ERR_NOT_FOUND).
 *   allowed_bitset: [num_words] uint64_t words where bit (tok & 63) of word (tok >> 6) == 1
 *                   means token `tok` is allowed; 0 masks its logit to -INFINITY before sampling.
 *   Validation: num_words MUST be <= (vocab_size + 63) / 64, and at least one bit in [0, vocab_size)
 *               MUST be set (returns LOOM_ERR_INVALID_ARG otherwise; masks are never silently dropped).
 *   Pass allowed_bitset == NULL and num_words == 0 to clear any active mask. */
LOOM_API LoomStatus loom_seq_set_logit_mask(LoomEngineHandle handle,
                                            uint64_t seq_id,
                                            const uint64_t* allowed_bitset,
                                            uint32_t num_words);

/* 8. Execute one unified ragged step (mixed chunked prefill + decode / speculative verify). */
LOOM_API LoomStatus loom_step_unified(LoomEngineHandle handle,
                                      const LoomUnifiedBatchDesc* batch,
                                      LoomStepOutput* out_tokens);

/* 9. Snapshot live engine telemetry counters. */
LOOM_API LoomStatus loom_get_telemetry(LoomEngineHandle handle,
                                       LoomTelemetrySnapshot* out_stats);

/* 10. Query the effective resolved engine configuration (versioned via out_cfg->struct_size). */
LOOM_API LoomStatus loom_engine_get_effective_config(LoomEngineHandle handle,
                                                     LoomEffectiveConfig* out_cfg);

/* 11. Query multimodal vision capabilities of the loaded model (versioned via out_cfg->struct_size). */
LOOM_API LoomStatus loom_engine_get_vision_config(LoomEngineHandle handle,
                                                  LoomVisionConfig* out_cfg);

/* 12. Attach RGB8 images to a live sequence before its first prefill step.
 *   Encodes each image through the model's native vision tower (with zero permanent VRAM retention)
 *   and stores per-span visual embeddings and 3D MRoPE geometry on the sequence.
 *   Preconditions:
 *     - seq_id MUST identify a live sequence at committed pos == 0 (otherwise returns
 *       LOOM_ERR_NOT_FOUND or LOOM_ERR_INVALID_ARG).
 *     - images MUST be sorted by strictly non-overlapping ascending token_offset.
 *     - Every image's smart_resize vision token count MUST equal image.num_tokens.
 *   Passing images == NULL and num_images == 0 clears any pending images on the sequence. */
LOOM_API LoomStatus loom_seq_set_images(LoomEngineHandle handle,
                                        uint64_t seq_id,
                                        const LoomImageInput* images,
                                        uint32_t num_images);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_C_API_H */
