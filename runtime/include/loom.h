#ifndef LOOM_C_API_H
#define LOOM_C_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_API __attribute__((visibility("default")))

#define LOOM_ABI_VERSION 2u
#define LOOM_PREFIX_BLOCK_TOKENS 16u
#define LOOM_MAX_TOP_LOGPROBS 20u
#define LOOM_EFFECTIVE_CONFIG_V1_SIZE 64u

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

/* Read-only capabilities reported once at startup so Rust control plane stays 100% model-agnostic. */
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

typedef struct LoomEngineConfig {
  /* === v1 binary-compatible prefix (offsets 0..47; NEVER shift existing field offsets!) === */
  const char* hf_model_dir;      /* Native Hugging Face safetensors directory */
  const char* config_toml_path;  /* Optional tuning config path (NULL for defaults) */
  uint32_t max_layers_override;  /* Dev switch: 0 = all layers, N = truncate to N layers */
  bool dummy_weights;            /* Dev switch: 1s boot with synthetic weights (0 disk I/O) */
  bool enable_trace;             /* Enable L2 Perfetto Ring Buffer */
  uint32_t cpu_compute_cores;    /* Physical cores pinned for Path C AVX-512 (default 12-14) */
  uint64_t pinned_budget_bytes;  /* WSL2 safe pinned RAM cap (default ~96 GiB) */
  int32_t device_id;             /* GPU device index (0 = default/LOOM_CUDA_DEVICE/TOML, >0 = explicit) */
  uint32_t reserved_pad;         /* Reserved for future ABI flags (must be 0) */
  /* === v2 extension (offsets 48..55; read ONLY by loom_engine_init_v2, NEVER by v1 loom_engine_init!) === */
  uint32_t struct_size;          /* Must equal sizeof(LoomEngineConfig) (56) when calling loom_engine_init_v2 */
  uint32_t reserved_abi_pad;     /* Explicit tail padding for 8-byte alignment (must be 0 for v2) */
} LoomEngineConfig;

/* Ragged 1D prefill batch descriptor (no padding). */
typedef struct LoomPrefillBatchDesc {
  uint32_t num_seqs;
  const uint64_t* seq_ids;       /* [num_seqs] */
  const uint32_t* cu_seqlens;    /* [num_seqs + 1] cumulative token offsets */
  const uint32_t* pos_offsets;   /* [num_seqs] starting KV position per seq */
  uint32_t total_tokens;
  const int32_t* token_ids;      /* [total_tokens] */
  const uint64_t* engram_hashes; /* Optional [total_tokens * engram_n_hashes], NULL if !has_engram */
} LoomPrefillBatchDesc;

typedef struct LoomSamplingParams {
  float temperature;
  float top_p;
  int32_t top_k;
  uint64_t seed;
  /* Extended sampling controls (appended for backward-compatible C11 struct layout;
   * zero-init or neutral defaults: min_p=0.0, repetition_penalty=1.0 (or 0.0),
   * frequency_penalty=0.0, presence_penalty=0.0). */
  float min_p;
  float repetition_penalty;
  float frequency_penalty;
  float presence_penalty;
  /* Optional logprobs controls (appended for backward-compatible C11 struct layout;
   * zero-init = disabled with 0 overhead!). */
  uint32_t top_logprobs;    /* 0..=LOOM_MAX_TOP_LOGPROBS: top-N alternative logprobs to return */
  uint32_t return_logprobs; /* 0 = off (0 overhead), 1 = return chosen logprob (+ top_logprobs) */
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

/* Decode + Speculative Verify step descriptor. */
typedef struct LoomDecodeBatchDesc {
  uint32_t num_seqs;
  const uint64_t* seq_ids;            /* [num_seqs] */
  const int32_t* last_token_ids;      /* [num_seqs] */
  const uint32_t* draft_k;            /* [num_seqs] adaptive K per seq (0 = no draft) */
  const uint64_t* engram_last_hashes; /* Optional [num_seqs * engram_n_hashes] */
  const LoomSamplingParams* sampling; /* [num_seqs] */
} LoomDecodeBatchDesc;

/* Output tokens accepted for each sequence in a Decode+Verify or Unified step. */
typedef struct LoomStepOutput {
  uint32_t num_seqs;
  uint32_t* accepted_counts; /* [num_seqs], each in [0, max_draft_k + 1] */
  int32_t* accepted_tokens;  /* [num_seqs * (max_draft_k + 1)] stride-packed */
  /* Optional logprobs output buffer (NULL = disabled, 0 overhead!).
   * When non-NULL, stride-packed [num_seqs * (max_draft_k + 1)] matching accepted_tokens. */
  LoomTokenLogprob* token_logprobs;
} LoomStepOutput;

/* Per-sequence slice inside a vLLM V1-style Unified (mixed Prefill + Decode) step. */
typedef struct LoomUnifiedSeqDesc {
  uint64_t seq_id;
  uint32_t token_offset;     /* Start index inside batch.token_ids */
  uint32_t num_tokens;       /* Prefill chunk length (>=1) or 1 (last committed token for decode) */
  uint32_t pos_offset;       /* Starting KV position for this sequence slice */
  uint32_t draft_k;          /* 0 for prefill or non-spec decode; >0 for DFly2 speculative decode */
  bool is_prefill_chunk;     /* true = prefill chunk; false = decode/spec-verify */
  bool emit_next_token;      /* true = emit sampled/verified token(s); false = intermediate prefill chunk */
  LoomSamplingParams sampling;
} LoomUnifiedSeqDesc;

/* Single-pass ragged mixed batch (no separate Prefill vs Decode phase boundary!). */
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
  /* M3 extended counters (appended for backward-compatible C11 struct layout). */
  uint64_t gpu_expert_hits;
  uint64_t gpu_expert_misses;
  uint32_t gpu_expert_cache_slots;
  uint32_t gpu_expert_cache_used;
  double engram_prefetch_wait_us;
  /* M8 Radix KV prefix cache counters (appended for backward-compatible C11 layout). */
  uint64_t prefix_cache_hits;
  uint64_t prefix_cache_misses;
  uint64_t prefix_cache_tokens_saved;
  uint64_t prefix_cache_bytes_used;
  /* V2 device memory metadata (appended for backward-compatible C11 layout). */
  uint64_t vram_total_bytes;
  uint32_t is_unified_memory;
  uint32_t reserved_pad;
  /* Always-Warm Persistent HotSet boot preload telemetry (appended for backward-compatible C11 layout). */
  uint32_t hotset_preloaded_l1;
  uint32_t hotset_preloaded_l2;
  uint64_t hotset_tokens_observed;
} LoomTelemetrySnapshot;

/* Effective resolved runtime configuration reported by a live engine after merging
 * CLI > OS Environment > loom.toml > Built-in Defaults.
 * Forward/backward compatible prefix protocol: callers set struct_size >= LOOM_EFFECTIVE_CONFIG_V1_SIZE;
 * the engine copies min(struct_size, sizeof(LoomEffectiveConfig)) bytes and writes back the copied size. */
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

/* === Step-Granularity Lifecycle & Execution Entry Points ===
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
 *   - Partial-completion observation: callers may pre-fill out_tokens->accepted_counts[i]
 *     with UINT32_MAX before loom_step_unified / loom_step_decode_verify. Models NEVER
 *     write accepted_counts[i] or advance seq_len until all post-verify state commits
 *     and rollbacks for sequence i succeed. */

/* Return the runtime C ABI version (LOOM_ABI_VERSION). */
LOOM_API uint32_t loom_abi_version(void);

/* Return the last error diagnostic message for the calling thread.
 * Never returns NULL (returns "" when the last Loom C API call on this thread
 * succeeded with LOOM_OK). Valid until the next Loom C API call on the same thread. */
LOOM_API const char* loom_last_error(void);

/* Binary-compatible v1 engine initializer: reads ONLY the 48-byte v1 prefix of LoomEngineConfig
 * (offsets 0..47) and NEVER reads v2 tail fields (struct_size / reserved_abi_pad). */
LOOM_API LoomStatus loom_engine_init(const LoomEngineConfig* cfg,
                                     LoomEngineHandle* out_handle,
                                     LoomModelCapabilities* out_caps);

/* Strictly versioned v2 engine initializer: validates cfg->struct_size == sizeof(LoomEngineConfig)
 * and cfg->reserved_abi_pad == 0 (rejecting truncated/unknown sizes with LOOM_ERR_INVALID_ARG). */
LOOM_API LoomStatus loom_engine_init_v2(const LoomEngineConfig* cfg,
                                        LoomEngineHandle* out_handle,
                                        LoomModelCapabilities* out_caps);

LOOM_API void loom_engine_shutdown(LoomEngineHandle handle);

LOOM_API LoomStatus loom_seq_create(LoomEngineHandle handle,
                                    uint64_t seq_id,
                                    const uint64_t* prefix_block_hashes,
                                    uint32_t num_prefix_blocks,
                                    uint32_t* out_matched_prefix_tokens);

LOOM_API LoomStatus loom_seq_release(LoomEngineHandle handle,
                                     uint64_t seq_id,
                                     bool keep_as_prefix);

/* Set or clear an optional per-sequence allowed-token bitset mask for structured decoding.
 *   allowed_bitset: [num_words] uint64_t words where bit (tok & 63) of word (tok >> 6) == 1
 *                   means token `tok` is allowed; 0 masks its logit to -INFINITY before sampling.
 *   Validation: num_words MUST be <= (vocab_size + 63) / 64, and at least one bit in [0, vocab_size)
 *               MUST be set (returns LOOM_ERR_INVALID_ARG otherwise; masks are never silently dropped).
 *   Pass allowed_bitset == NULL and num_words == 0 to clear any active mask (0 overhead!). */
LOOM_API LoomStatus loom_seq_set_logit_mask(LoomEngineHandle handle,
                                            uint64_t seq_id,
                                            const uint64_t* allowed_bitset,
                                            uint32_t num_words);

LOOM_API LoomStatus loom_step_prefill(LoomEngineHandle handle,
                                      const LoomPrefillBatchDesc* batch,
                                      const LoomSamplingParams* sampling,
                                      int32_t* out_first_tokens);

LOOM_API LoomStatus loom_step_decode_verify(LoomEngineHandle handle,
                                            const LoomDecodeBatchDesc* batch,
                                            LoomStepOutput* out_tokens);

LOOM_API LoomStatus loom_step_unified(LoomEngineHandle handle,
                                      const LoomUnifiedBatchDesc* batch,
                                      LoomStepOutput* out_tokens);

LOOM_API LoomStatus loom_get_telemetry(LoomEngineHandle handle,
                                       LoomTelemetrySnapshot* out_stats);

/* Query the effective resolved engine configuration (strictly versioned via out_cfg->struct_size). */
LOOM_API LoomStatus loom_engine_get_effective_config(LoomEngineHandle handle,
                                                     LoomEffectiveConfig* out_cfg);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_C_API_H */
