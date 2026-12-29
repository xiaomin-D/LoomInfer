#ifndef LOOM_CPU_OPS_H
#define LOOM_CPU_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_CPU_API __attribute__((visibility("default")))

/*
 * Portable pure-C CPU Kernel Package ABI (libloom_cpu_ops.so).
 * Targets x86_64 AVX-512-BF16 (runtime CPUID dispatched) + Dual-CCD SpinPool.
 */

typedef struct LoomCpuPool* LoomCpuPoolHandle;

typedef struct LoomCpuExpertTask {
  const uint8_t* w_nvfp4;      /* Linear K-contiguous [N, K/2] packed E2M1 */
  const uint8_t* s_e4m3;       /* Linear [N, K/16] UE4M3 block scales */
  float tensor_scale;          /* Per-tensor FP32 scale (weight_scale_2 for BF16 input) */
  const uint16_t* x_bf16;      /* Input activation [M, K] in BF16 */
  float* y_fp32;               /* Output accumulator [M, N] in FP32 */
  int32_t m_tokens;
  int32_t n_dim;
  int32_t k_dim;
} LoomCpuExpertTask;

/*
 * Fused full routed SwiGLU expert task (gate_proj + up_proj -> clamped SwiGLU -> down_proj).
 * All weight/scale pointers point directly into SafetensorsLoader's 2MB-HugePage host slab.
 */
typedef struct LoomCpuRoutedExpertTask {
  const uint8_t* gate_w;
  const uint8_t* gate_s;
  float gate_scale_2;          /* ModelOpt weight_scale_2 */
  float gate_input_scale;      /* ModelOpt input_scale (used only if emulate_w4a4=true) */

  const uint8_t* up_w;
  const uint8_t* up_s;
  float up_scale_2;
  float up_input_scale;

  const uint8_t* down_w;
  const uint8_t* down_s;
  float down_scale_2;
  float down_input_scale;

  const uint16_t* x_bf16;      /* Input [m_tokens, hidden_dim] in BF16 (latent 1536 for Hy4-Flash) */
  const float* routing_weights;/* Optional [m_tokens] routing weights (NULL => 1.0f) */
  float* out_fp32;             /* Output [m_tokens, hidden_dim] in FP32 */
  int32_t m_tokens;
  int32_t hidden_dim;          /* 1536 for Hy4-Flash LatentMoE */
  int32_t inter_dim;           /* 1536 for Hy4-Flash LatentMoE */
  float swiglu_limit;          /* 10.0f for Hy4-Flash routed experts; <= 0 disables clamp */
  bool accumulate_out;         /* If true, add weighted output into out_fp32; else overwrite */
  bool emulate_w4a4;           /* If true, quantize activations to NVFP4 to match SM120 W4A4 */
} LoomCpuRoutedExpertTask;

/*
 * Deterministic FP64 weighted token reduction descriptor for routed MoE outputs.
 * Workers partition `hidden_dim` into cache-line-aligned column stripes and accumulate
 * `out_tokens_f64[tok, d] += (double)weight * (double)expert_outs_fp32[a, d]` in exact ascending
 * `a = 0 .. total_assigns - 1` order -> zero atomics and 100% bit-exact parity with serial FP64.
 */
typedef struct LoomCpuRoutedReduceDesc {
  const float* expert_outs_fp32;   /* Flat [total_assigns, hidden_dim] output from routed tasks */
  const int32_t* assign_tok_ids;   /* [total_assigns], each in [0, num_tokens) */
  const float* assign_weights;     /* [total_assigns], routing weights */
  uint32_t total_assigns;
  int32_t num_tokens;
  int32_t hidden_dim;
  double* out_tokens_f64;          /* [num_tokens, hidden_dim], zero-initialized & accumulated in exact ascending assign order! */
} LoomCpuRoutedReduceDesc;

LOOM_CPU_API LoomCpuPoolHandle loom_cpu_pool_create(const uint32_t* core_ids,
                                                    uint32_t num_threads,
                                                    uint32_t spin_backoff_us);

LOOM_CPU_API void loom_cpu_pool_destroy(LoomCpuPoolHandle pool);

/* Wait for any in-flight async operation (e.g. L3 prefetch) to finish. */
LOOM_CPU_API void loom_cpu_pool_wait(LoomCpuPoolHandle pool);

/* Execute batch of Decode/Verify Miss NVFP4 linear projections exclusively on AM5 DDR5 IMC. */
LOOM_CPU_API int32_t loom_cpu_run_nvfp4_experts(LoomCpuPoolHandle pool,
                                                const LoomCpuExpertTask* tasks,
                                                uint32_t num_tasks);

/* Execute batch of fused SwiGLU routed experts (gate/up -> SwiGLU -> down) on CPU. */
LOOM_CPU_API int32_t loom_cpu_run_routed_moe_experts(LoomCpuPoolHandle pool,
                                                     const LoomCpuRoutedExpertTask* tasks,
                                                     uint32_t num_tasks);

/*
 * Non-blocking asynchronous launch of batched routed NVFP4 MoE experts across the Dual-CCD spin pool.
 * Wakes workers ONCE and executes all internal stages (QuantX -> GateUp -> Down -> optional FP64 reduce)
 * autonomously inside the worker pool with zero round-trips to the calling thread.
 * Caller MUST NOT modify `tasks` or buffers referenced by `tasks` / `reduce_opt` until
 * `loom_cpu_wait_routed_moe_experts(pool)` returns. Returns -1 if an async routed op is already in flight.
 */
LOOM_CPU_API int32_t loom_cpu_begin_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuRoutedExpertTask* tasks,
    uint32_t num_tasks,
    const LoomCpuRoutedReduceDesc* reduce_opt);

/* Wait for an in-flight `loom_cpu_begin_routed_moe_experts` call to complete all stages. */
LOOM_CPU_API int32_t loom_cpu_wait_routed_moe_experts(LoomCpuPoolHandle pool);

/* Parallel deterministic AVX-512 FP64 weighted token reduction across the Dual-CCD spin pool. */
LOOM_CPU_API int32_t loom_cpu_reduce_routed_moe_f64(
    LoomCpuPoolHandle pool,
    const LoomCpuRoutedReduceDesc* desc);

/* Pre-attention speculative L3 cache prefetch for upcoming experts (zero accuracy loss). */
LOOM_CPU_API void loom_cpu_prefetch_experts_l3(LoomCpuPoolHandle pool,
                                               const void* const* expert_ptrs,
                                               const size_t* expert_bytes,
                                               uint32_t num_experts);

/* Pure-C helper: quantize BF16 [M, K] -> NVFP4 (E2M1 + UE4M3 group-16) matching ModelOpt/SM120. */
LOOM_CPU_API int32_t loom_cpu_quantize_bf16_to_nvfp4(const uint16_t* x_bf16,
                                                     int32_t m_tokens,
                                                     int32_t k_dim,
                                                     float input_scale,
                                                     uint8_t* out_e2m1,
                                                     uint8_t* out_ue4m3);

LOOM_CPU_API bool loom_cpu_has_avx512_bf16(void);

/*
 * Native OCP MXFP4 (E2M1 + UE8M0 block-32, DeepSeek-V4.1) routed expert task on Zen 5 AVX-512.
 * Exact parity with GPU SM120:
 *   act_quant(x, 32, ue8m0) -> w1 & w3 -> BF16 -> clamped SwiGLU(limit) * routing_weight
 *   -> BF16 -> act_quant(mid, 32, ue8m0) -> w2 -> out_bf16[m_tokens, hidden_dim].
 */
typedef struct LoomCpuMxfp4RoutedExpertTask {
  const uint8_t* w1_fp4;       /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const uint8_t* w1_scale;     /* [inter_dim, hidden_dim / 32] UE8M0 */
  const uint8_t* w3_fp4;       /* [inter_dim, hidden_dim / 2] packed E2M1 */
  const uint8_t* w3_scale;     /* [inter_dim, hidden_dim / 32] UE8M0 */
  const uint8_t* w2_fp4;       /* [hidden_dim, inter_dim / 2] packed E2M1 */
  const uint8_t* w2_scale;     /* [hidden_dim, inter_dim / 32] UE8M0 */
  const uint8_t* x_fp8;        /* Pre-quantized MXFP8 input [m_tokens, hidden_dim] (E4M3) */
  const uint8_t* x_ue8m0;      /* Pre-quantized MXFP8 input scales [m_tokens, hidden_dim / 32] */
  const float* routing_weights;/* [m_tokens] routing weights multiplied BEFORE w2! */
  uint16_t* out_bf16;          /* Output [m_tokens, hidden_dim] in BF16 */
  int32_t m_tokens;
  int32_t hidden_dim;          /* 5120 for DeepSeek-V4.1-Flash */
  int32_t inter_dim;           /* 2304 for DeepSeek-V4.1-Flash */
  float swiglu_limit;          /* 10.0f */
} LoomCpuMxfp4RoutedExpertTask;

/* Pure-C helper: quantize BF16 [m_tokens, k_dim] -> MXFP8 (E4M3 + UE8M0 block-32, amax floor 1e-4). */
LOOM_CPU_API int32_t loom_cpu_quantize_bf16_to_mxfp8(const uint16_t* x_bf16,
                                                    int32_t m_tokens,
                                                    int32_t k_dim,
                                                    uint8_t* out_fp8,
                                                    uint8_t* out_ue8m0);

/* Execute batch of MXFP4 routed experts synchronously on Zen 5 Dual-CCD SpinPool. */
LOOM_CPU_API int32_t loom_cpu_run_mxfp4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuMxfp4RoutedExpertTask* tasks,
    uint32_t num_tasks);

/* Async non-blocking MXFP4 routed experts (overlaps L2/L3 CPU MoE with GPU L1 MoE!). */
LOOM_CPU_API int32_t loom_cpu_begin_mxfp4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuMxfp4RoutedExpertTask* tasks,
    uint32_t num_tasks);

LOOM_CPU_API int32_t loom_cpu_wait_mxfp4_routed_moe_experts(LoomCpuPoolHandle pool);

/*
 * Native packed uint4b8 INT4 group-128 (Hy4.1-Flash W4A8) routed expert task.
 * Weights are stored as I32 [N, K/8] (8 nibbles per uint32_t, q = nibble - 8 in [-8, +7])
 * with native BF16 [N, K/128] group-128 scales.
 */
typedef struct LoomCpuInt4RoutedExpertTask {
  const uint32_t* gate_w;      /* [inter_dim, hidden_dim / 8] packed uint4b8 */
  const uint16_t* gate_s;      /* [inter_dim, hidden_dim / 128] BF16 scales */
  const uint32_t* up_w;        /* [inter_dim, hidden_dim / 8] packed uint4b8 */
  const uint16_t* up_s;        /* [inter_dim, hidden_dim / 128] BF16 scales */
  const uint32_t* down_w;      /* [hidden_dim, inter_dim / 8] packed uint4b8 */
  const uint16_t* down_s;      /* [hidden_dim, inter_dim / 128] BF16 scales */

  const uint16_t* x_bf16;      /* Input [m_tokens, hidden_dim] in BF16 */
  const float* routing_weights;/* Optional [m_tokens] routing weights (NULL => 1.0f) */
  float* out_fp32;             /* Output [m_tokens, hidden_dim] in FP32 */
  int32_t m_tokens;
  int32_t hidden_dim;          /* Multiple of 128 (1536 for Hy4.1-Flash LatentMoE) */
  int32_t inter_dim;           /* Multiple of 128 (1536 for Hy4.1-Flash LatentMoE) */
  float swiglu_limit;          /* 10.0f for Hy4.1-Flash routed experts; <= 0 disables clamp */
  bool accumulate_out;         /* If true, add weighted output into out_fp32; else overwrite */
  bool emulate_w4a8;           /* If true, dynamic per-token FP8 E4M3 activation quantization */
} LoomCpuInt4RoutedExpertTask;

/* Execute batch of INT4-g128 routed experts synchronously on Dual-CCD SpinPool. */
LOOM_CPU_API int32_t loom_cpu_run_int4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuInt4RoutedExpertTask* tasks,
    uint32_t num_tasks);

/*
 * Asynchronous launch of INT4-g128 routed experts with optional deterministic FP64 reduction.
 * Small W4A8 input batches (total unique quantized elements <= 65536) run Stage-0 per-token
 * FP8 activation quantization synchronously on the caller thread before waking workers (avoiding
 * an extra cross-CCD worker barrier per layer); larger batches execute Stage-0 on the worker pool.
 * All expert GEMV, SwiGLU, accumulation, and FP64 reduction stages run asynchronously on the
 * worker pool until `loom_cpu_wait_int4_routed_moe_experts(pool)` returns.
 * Caller MUST NOT modify/free `tasks` or any buffers referenced by `tasks` / `reduce_opt`, nor
 * read `out_fp32` / `reduce_opt` outputs, until `loom_cpu_wait_int4_routed_moe_experts(pool)`
 * returns. Returns 0 on success, -1 for null pool/task pointers or if an async routed op is
 * already in flight, -2 for invalid dimensions, or -3 on internal allocation failure.
 */
LOOM_CPU_API int32_t loom_cpu_begin_int4_routed_moe_experts(
    LoomCpuPoolHandle pool,
    const LoomCpuInt4RoutedExpertTask* tasks,
    uint32_t num_tasks,
    const LoomCpuRoutedReduceDesc* reduce_opt);

LOOM_CPU_API int32_t loom_cpu_wait_int4_routed_moe_experts(LoomCpuPoolHandle pool);

#ifdef __cplusplus
}
#endif

#endif /* LOOM_CPU_OPS_H */
