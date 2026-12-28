# LoomInfer Configuration & Tuning Reference

All runtime and kernel tuning knobs are converged into `loom::runtime::TuningConfig`
(`runtime/runtime/tuning_config.hpp` / `runtime/runtime/tuning_config.cpp`), parsed once and
strictly validated at engine initialization (`loom_engine_init`), with strict precedence:

```text
CLI Flags (LoomEngineConfig set_flags / overrides[])  >  OS Environment Variables  >  loom.toml  >  Built-in Auto Defaults
```

**Fail-Fast Validation Policy:** Invalid booleans (environment and override strings accept
`1/true/yes/on` vs `0/false/no/off`, case-insensitive; `loom.toml` requires native TOML
`true`/`false`), malformed numbers, out-of-range values, unknown `loom.toml` sections/keys, and
unknown override keys fail immediately at `loom_engine_init` with `LOOM_ERR_INVALID_ARG` and a
diagnostic message in `loom_last_error()`.

**Public Stability Policy:** **Server HTTP Environment Variables** and **Tier 1 (Stable)** below
are the supported user-facing configuration interfaces. Internal algorithmic, cache-policy, and
kernel ablation switches are routed through a single validated escape hatch (`LOOM_OVERRIDES`,
`[overrides]` in `loom.toml`, or `LoomEngineConfig.overrides[]`).

Kernel switches are pushed once at engine init via `loom_device_set_kernel_config()` (defined in
`kernels/include/loom_runtime.h`), while `kernels/csrc/common/kernel_env.h` retains an env fallback
for standalone kernel test builds (`cmake -S kernels`).

> **Drift Guard:** `scripts/perf_lint.py` enforces raw `getenv("LOOM_` hygiene, forbids production
> `env::set_var` in `server/`, verifies every `kernel_env_*` name is registered, and enforces
> exact parity between `TuningConfig::registry()` / `TuningConfig::override_registry()` and the
> tables below.

## Persistent Cache Hygiene

Persistent runtime cache artifacts (`hotset`, L3 Radix KV store, and Engram token maps) obey three
invariants:

1. **Restrictive permissions:** Created with POSIX `0600` file mode (and `0700` for newly created cache directories).
2. **Explicit cache root:** When `LOOM_CACHE_DIR`, `XDG_CACHE_HOME`, and `HOME` are all unset, optional caches disable persistence and L3 dense-layer spill requires `LOOM_L3_CACHE_DIR`. Spill files are unlinked immediately after open where supported by the filesystem (retried on close/reset for filesystems such as WSL2 DrvFS or NFS that reject unlinking an open file).
3. **Integrity validation on load:** Magic bytes, version, tensor/layout geometry, and CRC32 checksums are verified before trusting any cached file; mismatches cleanly rebuild.

## Server HTTP Environment Variables

The Rust `loom-server` frontend also reads three optional HTTP security defaults when the
corresponding CLI flags are omitted:

| Variable | CLI Equivalent | Default | Purpose |
| --- | --- | --- | --- |
| `LOOM_API_KEY` | `--api-key` | *(unset / disabled)* | Require Bearer or `x-api-key` authentication on `/v1/*`, `/metrics`, `/system`, `/hardware`. |
| `LOOM_CORS_ALLOW_ORIGIN` | `--cors-allow-origin` | *(unset / off)* | Comma-separated CORS origin allowlist. |
| `LOOM_ALLOWED_HOSTS` | `--allowed-hosts` | *(localhost only)* | Comma-separated extra allowed `Host` header values. |

## Tier 1: Stable (TOML + Supported Runtime Env) (39)

User-facing runtime configuration backed by `loom.toml` and/or supported environment overrides.

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_AUTO_WARMUP` | `shuttle` | `1` | `shuttle.auto_warmup` | Run automatic multi-domain warmup on cold start when no hotset profile exists. |
| `LOOM_CACHE_DIR` | `engine` | `auto` | — | Override user cache root directory for persistent hotset and Engram map files (never falls back to /tmp). |
| `LOOM_CUDA_DEVICE` | `engine` | `0` | `engine.device_id` | Select GPU device index (overridden by CLI `--device`). |
| `LOOM_CUDA_GRAPH` | `engine` | `1` | `engine.cuda_graph` | Enable CUDA Graph capture/replay for decode and drafter paths (`0` disables). |
| `LOOM_DFLASH2_DIR` | `qwen4`, `muse` | `auto` | `qwen4.dflash2_dir` | Explicit directory path for a Qwen4 or Muse Glimmer 1.5 DFlash2 speculative draft model. |
| `LOOM_DSV41_1LA` | `dsv41` | `auto` | `dsv41.l1_lookahead` | Maximum 1-layer-ahead L2-to-L1 expert prefetch width (0..16, clamped to 3 active slots at runtime) for DeepSeek-V4.1. |
| `LOOM_DSV41_DSPARK` | `dsv41` | `1` | `dsv41.dspark` | Enable DeepSeek-V4.1 DSpark speculative drafter (`0` disables). |
| `LOOM_DSV41_L3_LOOKAHEAD_K` | `dsv41` | `auto` | `dsv41.l3_lookahead_k` | Number of experts prefetched per layer from L3 NVMe into L2 RAM for DeepSeek-V4.1 (0..16). |
| `LOOM_DSV41_TIER_SPEC` | `dsv41` | `1` | `dsv41.tier_spec` | Enable tier-aware speculative prefix controller for DeepSeek-V4.1. |
| `LOOM_ENGRAM_CACHE_MB` | `engram` | `auto` | — | Host RAM LRU cache budget in MiB for Engram static embedding tables (`0` disables cache). |
| `LOOM_ENGRAM_IO_THREADS` | `engram` | `8/16` | — | Worker thread count (1..64) for parallel Engram NVMe table lookups. |
| `LOOM_HOTSET` | `shuttle` | `1` | — | Enable persistent Zipfian expert hotset tracking across restarts. |
| `LOOM_HOTSET_PATH` | `shuttle` | `auto` | — | Explicit file path for persistent expert hotset profile. |
| `LOOM_HY4_DFLY2` | `hy4` | `1` | `hy4.dfly2` | Enable Hy4-Flash DFly2 speculative drafter (`0` disables). |
| `LOOM_HY4_LOWBIT_KV` | `hy4` | `1` | `hy4.lowbit_kv` | Enable OCP MXFP8 KV cache compression for Hy4-Flash. |
| `LOOM_HY4_VISION` | `hy4` | `1` | `hy4.vision` | Enable native Hy4/Hy4.1-Flash multimodal vision tower (`0` disables vision weight loading). |
| `LOOM_L2_EXPERT_GIB` | `shuttle` | `auto` | — | Explicit L2 pinned host RAM budget in GiB for MoE experts. |
| `LOOM_L3_CACHE_DIR` | `shuttle` | *(empty)* | `shuttle.l3_cache_dir` | Directory for persistent L3 Radix KV cache and expert profile files. |
| `LOOM_L3_IO_THREADS` | `shuttle` | `auto` | — | Number of O_DIRECT worker threads (1..32) for Shuttle L3 NVMe expert reads. |
| `LOOM_L3_PREFIX_GIB` | `shuttle` | `8.0` | — | Persistent L3 NVMe capacity budget in GiB for spilled Radix KV prefix blocks. |
| `LOOM_LOADER_THREADS` | `engine` | `8` | — | Parallel host thread count (1..32) for safetensors loading and packing. |
| `LOOM_MAX_ACTIVE_SEQS` | `engine` | `8/32` | — | Maximum concurrent active sequences supported by the engine (1..1024). |
| `LOOM_MAX_SEQ_LEN` | `engine` | `auto` | — | Cap maximum sequence context length (>=256, clamped to model maximum). |
| `LOOM_PIN_DRIVER_THREAD` | `engine` | `0` | — | Opt in to pinning the caller driver thread to core 0 on Linux. |
| `LOOM_PREFIX_CACHE_GIB` | `engine` | `auto` | `engine.prefix_cache_gib` | Host RAM budget in GiB for the Radix KV prefix cache (`0` disables). |
| `LOOM_QWEN4_BATCH_MIN_B` | `qwen4` | `4` | `qwen4.batch_min_b` | Minimum active batch size to enter Qwen4 batched decode path (2..32). |
| `LOOM_QWEN4_DENSE_QUANT` | `qwen4` | `bf16` | `qwen4.dense_quant` | Dense backbone precision for Qwen4 (`bf16` or `fp8`). |
| `LOOM_QWEN4_DFLASH2` | `qwen4`, `muse` | `1` | `qwen4.dflash2` | Enable Qwen4 and Muse Glimmer 1.5 DFlash2 speculative drafter auto-discovery/loading (`0` disables). |
| `LOOM_QWEN4_DFLASH2_MAX_CTX` | `qwen4` | `auto` | `qwen4.dflash2_max_ctx` | Maximum context length (2048..1048576) for Qwen4 DFlash2 draft KV cache. |
| `LOOM_QWEN4_DFLASH2_MIN_PROB` | `qwen4` | `auto` | `qwen4.dflash2_min_prob` | Minimum cumulative draft probability cutoff [0, 1] for Qwen4 DFlash2. |
| `LOOM_QWEN4_KV_FP8` | `qwen4` | `1` | `qwen4.kv_fp8` | Enable FP8 QSA KV cache storage for Qwen4. |
| `LOOM_QWEN4_MTP` | `qwen4` | `1` | `qwen4.mtp` | Enable Qwen4 built-in MTP speculative head (`0` disables). |
| `LOOM_QWEN4_VISION` | `qwen4` | `1` | `qwen4.vision` | Enable native Qwen4 multimodal vision tower (`0` disables vision weight loading). |
| `LOOM_RAM_BUDGET_GIB` | `shuttle` | `auto` | `shuttle.ram_budget_gib` | Cap total Shuttle L2 host RAM budget in GiB. |
| `LOOM_SHUTTLE_HOTSET_PROFILE` | `shuttle` | *(empty)* | `shuttle.hotset_profile_path` | Path to a saved Shuttle hot-expert heat profile for prewarm. |
| `LOOM_SHUTTLE_LAZY_EXCLUSIVE` | `shuttle` | `auto` | `shuttle.lazy_exclusive` | Enable lazy-exclusive L1/L2 eviction policy under ShuttlePaging. |
| `LOOM_SHUTTLE_PREWARM_GIB` | `shuttle` | `16.0` | — | Budget in GiB for initial L3-to-L2 expert prewarm on startup. |
| `LOOM_VRAM_BUDGET_GIB` | `shuttle` | `auto` | `shuttle.vram_budget_gib` | Cap Shuttle L1 GPU VRAM budget in GiB. |
| `LOOM_VRAM_HEADROOM_MIB` | `shuttle` | `auto` | — | Minimum free GPU VRAM headroom in MiB (>=256) reserved by BusCalibrator. |
| `LOOM_WARMUP_TOKENS` | `shuttle` | `512` | — | Token budget (128..1024, clamped to model max_seq_len) for automatic startup warmup. |

## Tier 2: Experimental Escape Hatch (`LOOM_OVERRIDES`)

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_OVERRIDES` | `engine` | *(empty)* | `overrides.*` | Comma-separated `key=value` internal/ablation/kernel overrides validated against the allowlist below. |

Example usage:

```bash
LOOM_OVERRIDES="cache_promote_k=32,qwen4_v2_pools=1,bf16_tc_decode=0" ./bin/loom-server /path/to/model
```

Or in `loom.toml`:

```toml
[overrides]
cache_promote_k = 32
qwen4_v2_pools = true
bf16_tc_decode = false
```

### Internal Override Keys (Allowlist)

> **Not a stable public interface.** Defaults are auto-calibrated per hardware tier. Names and semantics may change or be removed without notice; unknown keys fail fast at engine startup.

<details>
<summary>Show validated internal override keys</summary>

| Override Key | Type | Default | Scope | Description |
| --- | --- | --- | --- | --- |
| `adaptive_k` | `bool` | `1` | `hy4` | Enable adaptive speculative draft length selection in Hy4-Flash. |
| `backbone_fp8` | `bool` | `1` | `hy4` | Use FP8 weights for Hy4-Flash dense backbone projections. |
| `batch_adaptive_k` | `bool` | `1` | `hy4` | Enable batch-size-aware adaptive draft length in Hy4-Flash. |
| `bf16_tc_decode` | `bool` | `1` | `kernels` | Enable BF16 TensorCore small-M decode GEMM kernel. |
| `bf16_tc_gsk` | `bool` | `1` | `kernels` | Enable BF16 TensorCore grid split-K decode GEMM path. |
| `bf16_tc_lmhead` | `bool` | `0` | `kernels` | Opt in to BF16 TensorCore decode GEMM for LM head projection. |
| `cache_decay` | `float` | `0.95` | `cache` | Exponential decay factor (0, 1] for L1 VRAM expert cache heat scores. |
| `cache_hysteresis` | `float` | `0.05` | `cache` | Minimum heat margin (>=0) required before evicting an L1 expert slot. |
| `cache_no_l2_penalty` | `float` | `6.0` | `cache` | Eviction penalty multiplier (>=1) for L1 experts not backed in L2 RAM. |
| `cache_prefill_swap` | `int` | `512` | `cache` | Max L1 expert cache swaps permitted per prefill chunk. |
| `cache_promote_fill` | `int` | `256` | `cache` | Max L1 expert promotions per step while filling empty VRAM slots. |
| `cache_promote_k` | `int` | `64` | `cache` | Max steady-state L1 expert promotions per decode step. |
| `cache_touch_mode` | `int` | `2` | `cache` | Expert cache heat touch weighting mode (0=unit, 1=unique, 2=token-weighted). |
| `conf_adaptive_k` | `bool` | `1` | `hy4` | Use drafter token confidence to prune speculative tree depth. |
| `cpu_emulate_w4a4` | `bool` | `1` | `hy4` | For NVFP4, emulate GPU W4A4 on CPU. For Hy4.1 INT4 routed experts, use W4A8 on both CPU and GPU (`1`, cross-tier `0-ULP`); `0` switches both tiers to approximate `W4A16` (BF16 activations) ablation mode without a cross-tier `0-ULP` guarantee. |
| `decode_nvfp4_moe` | `bool` | `1` | `hy4` | Enable fused SM120 NVFP4 small-M decode MoE kernel in Hy4-Flash. |
| `dfly2_fp8` | `bool` | `1` | `speculative` | Enable FP8 dense projections in DFly2 speculative drafter. |
| `dfly2_lm_head_nvfp4` | `bool` | `1` | `speculative` | Enable NVFP4 draft LM head for DFly2 speculative drafter. |
| `dsv41_1la_l1_promote` | `bool` | `1` | `dsv41` | Allow 1-layer-ahead prefetched experts to promote directly into L1. |
| `dsv41_1la_min_conf2` | `int` | `5` | `dsv41` | Minimum router confidence score for slot-2 1-layer-ahead prefetch. |
| `dsv41_1la_stats` | `bool` | `0` | `debug` | Print DeepSeek-V4.1 1-layer-ahead prefetch precision stats on shutdown. |
| `dsv41_1la_t1` | `int` | `1` | `dsv41` | Maximum 1-layer-ahead prefetch width when T=1 in DeepSeek-V4.1. |
| `dsv41_1la_t1_min_conf` | `int` | `2` | `dsv41` | Minimum confidence score for T=1 1-layer-ahead prefetch. |
| `dsv41_conf_thresh` | `float` | `auto` | `dsv41` | Static confidence threshold in [0, 1) for DSpark draft pruning. |
| `dsv41_dump_logits` | `string` | *(empty)* | `debug` | File prefix for dumping DeepSeek-V4.1 raw FP32 logits per step. |
| `dsv41_fastprof` | `bool` | `0` | `debug` | Enable lightweight stage profiling in DeepSeek-V4.1. |
| `dsv41_force_mtp` | `bool` | `0` | `dsv41` | Force loading DeepSeek-V4.1 MTP/DSpark weights with truncated max_layers. |
| `dsv41_l2_single_gpu` | `bool` | `0` | `dsv41` | Disable dual-bus L2 split and route all L2 experts to GPU. |
| `dsv41_l3_1la` | `int` | `auto` | `dsv41` | 1-layer-ahead L3 NVMe prefetch width (0..4) for DeepSeek-V4.1. |
| `dsv41_l3_lookahead_min_w` | `float` | `0.25` | `dsv41` | Minimum router weight threshold for L3 lookahead prefetch. |
| `dsv41_prewarm_mtp_l2` | `bool` | `1` | `dsv41` | Prewarm DeepSeek-V4.1 MTP experts into L2 RAM on startup. |
| `dsv41_strict_tc` | `int` | `1` | `kernels` | DeepSeek-V4.1 MXFP4 TensorCore mode (0=scalar, 1=TC+DoubleSingle, 2=TC+FP64). |
| `dualbus_l1_promote` | `bool` | `1` | `dsv41` | Allow dual-bus GPU-streamed L2 experts to promote into L1 VRAM. |
| `embed_vram` | `bool` | `0` | `hy4` | Place Hy4-Flash embedding table in GPU VRAM instead of pinned host UVA. |
| `engram` | `bool` | `1` | `dsv41` | Enable loading Engram static lookup tables (`0` disables for ablation). |
| `exclusive_l1_l2` | `bool` | `auto` | `shuttle` | Enforce strict exclusive residency between L1 VRAM and L2 RAM. |
| `force_l2_layers` | `int` | `0` | `shuttle` | Force at least N dense layers into L2 host RAM for paging ablation. |
| `force_l3_layers` | `int` | `0` | `shuttle` | Force at least N dense layers to spill to L3 NVMe for paging ablation. |
| `hisparse_hot_cap` | `int` | `auto` | `hy4` | Maximum hot KV token capacity in Hy4-Flash HiSparse attention. |
| `hisparse_threshold` | `int` | `2048` | `hy4` | Sequence length threshold to activate HiSparse sparse KV selection. |
| `hy4_dualbus_pct` | `int` | `auto` | `hy4` | Explicit percentage (0..90) of L2 MoE experts offloaded to GPU. |
| `ihc_split` | `bool` | `1` | `kernels` | Enable split-16 IHC fused norm+RoPE kernel variant. |
| `kv_b_fp8` | `bool` | `1` | `hy4` | Use FP8 KV-B projection weights in Hy4-Flash. |
| `kv_prefetch` | `bool` | `1` | `hy4` | Enable asynchronous host-to-device KV prefetch in Hy4-Flash. |
| `l2_gpu_split` | `int` | `auto` | `dsv41` | Explicit percentage (0..80) of L2 MoE work dispatched to GPU. |
| `l3_lookahead_k` | `int` | `auto` | `shuttle` | Override BusCalibrator automatic L3-to-L2 lookahead width (0..16). |
| `layer_major_prefill` | `string` | `auto` | `hy4` | Control layer-major prefill scheduling (`0`/`1`/`auto`/`full`). |
| `lm_head_f32` | `bool` | `0` | `hy4` | Compute Hy4-Flash LM head in FP32 for precision ablation. |
| `lm_head_fp8` | `bool` | `0` | `hy4` | Compute Hy4-Flash LM head in FP8 for throughput ablation. |
| `lookahead_k` | `int` | `auto` | `hy4` | Explicit 1-layer-ahead MoE prefetch width (0..4) in Hy4-Flash. |
| `lookahead_moe` | `bool` | `1` | `hy4` | Enable 1-layer-ahead MoE expert prefetch in Hy4-Flash. |
| `mtp_touch_mult` | `float` | `2.5` | `dsv41` | L1 cache heat multiplier applied to MTP expert touches. |
| `path_b_min_t` | `int` | `24` | `engine` | Minimum token count T to switch MoE dispatch to bulk Path B staging. |
| `ple_cache_mb` | `int` | `auto` | `qwen4` | Host LRU cache budget in MiB for Qwen4 per-layer embeddings (PLE). |
| `ple_direct_io` | `bool` | `auto` | `qwen4` | Use O_DIRECT unbuffered reads for Qwen4 L3 PLE lookups. |
| `prefix_cache_mb` | `int` | `auto` | `qwen4` | Host RAM budget in MiB for Qwen4 prefix checkpoint cache. |
| `prefix_checkpoint_interval` | `int64` | `2048` | `qwen4` | Token interval between Qwen4 prefix cache checkpoints (`0` disables). |
| `profile_layers` | `bool` | `0` | `debug` | Enable per-layer breakdown telemetry in Hy4-Flash. |
| `qwen4_cuda_graph` | `bool` | `auto` | `qwen4` | Enable CUDA Graph capture/replay for Qwen4 decode. |
| `qwen4_dflash2_bf16_lmhead` | `bool` | `0` | `qwen4` | Force BF16 LM head for Qwen4 DFlash2 draft steps. |
| `qwen4_dflash2_dense_quant` | `string` | `auto` | `qwen4` | Override dense precision for Qwen4 DFlash2 (`auto`/`bf16`/`fp8`/`mxfp8`). |
| `qwen4_dflash2_nvfp4_lmhead` | `bool` | `0` | `qwen4` | Opt in to NVFP4 draft LM head for Qwen4 DFlash2. |
| `qwen4_embed_in_ram` | `bool` | `0` | `qwen4` | Keep Qwen4 embedding table in host RAM instead of L3 on-demand reads. |
| `qwen4_force_l1_cache` | `bool` | `0` | `qwen4` | Force Qwen4 L1 VRAM expert cache path even when full model fits. |
| `qwen4_fp8_moe_tc` | `bool` | `1` | `kernels` | Enable FP8 small-M MoE BF16-TC kernel for Qwen4. |
| `qwen4_l1_indirect` | `bool` | `1` | `qwen4` | Enable GPU-indirect L1 expert slot indirection table for Qwen4. |
| `qwen4_l3_lookahead` | `int` | `auto` | `qwen4` | Number of experts prefetched from L3 NVMe per layer for Qwen4. |
| `qwen4_l3_lookahead_minw` | `float` | `auto` | `qwen4` | Minimum router weight threshold for Qwen4 L3 lookahead prefetch. |
| `qwen4_lmhead_quant` | `string` | `auto` | `qwen4` | Override Qwen4 target LM head precision (`auto`/`bf16`/`fp8`). |
| `qwen4_moe_w4a4` | `bool` | `1` | `kernels` | Enable W4A4 quantized MoE decode kernel for Qwen4. |
| `qwen4_mtp_bf16` | `bool` | `0` | `qwen4` | Force BF16 weights for Qwen4 MTP drafter layers. |
| `qwen4_mtp_bf16_lmhead` | `bool` | `0` | `qwen4` | Force BF16 LM head for Qwen4 MTP drafter. |
| `qwen4_mtp_min_prob` | `float` | `auto` | `qwen4` | Minimum cumulative probability threshold [0, 1] for Qwen4 MTP. |
| `qwen4_mtp_nvfp4_lmhead` | `bool` | `0` | `qwen4` | Opt in to NVFP4 draft LM head for Qwen4 MTP. |
| `qwen4_mtp_pos_offset` | `int` | `auto` | `qwen4` | Debug position offset override for Qwen4 MTP drafting. |
| `qwen4_mtp_verbose` | `bool` | `0` | `debug` | Emit verbose Qwen4 MTP and DFlash2 drafting diagnostics. |
| `qwen4_ple_prefault` | `bool` | `1` | `qwen4` | Prefault Qwen4 L2 PLE pages at load time. |
| `qwen4_ple_tier` | `string` | `auto` | `qwen4` | Explicit memory tier for Qwen4 PLE table (`auto`/`ram`/`l2`/`nvme`/`l3`). |
| `qwen4_shuttle_kv` | `bool` | `0` | `qwen4` | Force Shuttle paged L2 KV pool in Qwen4 even when VRAM is plentiful. |
| `qwen4_sm120_mxfp8` | `bool` | `1` | `qwen4` | Enable SM120 MXFP8 decode GEMM fast path in Qwen4. |
| `qwen4_sm120_nvfp4_draft_lmhead` | `bool` | `1` | `qwen4` | Enable SM120 NVFP4 draft-only LM head quantization in Qwen4. |
| `qwen4_v2_pools` | `bool` | `1` | `qwen4` | Enable Qwen4 V2 paged KV and recurrent state pools for batched decode. |
| `shuttle_calibrate` | `bool` | `1` | `shuttle` | Run startup PCIe/DDR bus bandwidth micro-calibration. |
| `shuttle_kv_l2_pages` | `int64` | `auto` | `qwen4` | Explicit L2 host page count (0..32768) for Qwen4 Shuttle KV pool. |
| `sm120_fp4_tc_decode` | `bool` | `1` | `kernels` | Enable SM120 FP4 TensorCore decode MoE kernel. |
| `sm120_fp8_prefill_tc` | `bool` | `1` | `kernels` | Enable SM120 FP8 cuBLASLt prefill TensorCore path. |
| `sm120_mxfp8_decode` | `bool` | `1` | `kernels` | Enable SM120 MXFP8 decode GEMM kernel. |
| `spec_cache_isolation` | `int` | `1` | `dsv41` | Speculative draft cache isolation mode (0=none, 1=L1+L2, 2=L2, 3=L1). |
| `tier_spec` | `bool` | `1` | `dsv41` | Global override for tier-aware speculative controller. |
| `tier_spec_marginal` | `bool` | `1` | `dsv41` | Treat DSpark confidence head outputs as marginal probabilities. |
| `tier_spec_rej_floor` | `float` | `2.0` | `speculative` | Warm L3 tail risk floor (>=0) for rejected draft tokens. |
| `tree_spec` | `bool` | `1` | `hy4` | Enable speculative tree verification in Hy4-Flash. |
| `vram_expert_cache_gib` | `float` | `auto` | `cache` | Explicit L1 VRAM expert cache budget in GiB (`0` disables). |
| `vram_expert_cache_slots` | `int` | `auto` | `cache` | Explicit L1 VRAM expert cache capacity in slots (overrides GiB). |

</details>

## Tier 3: Debug (Diagnostics / Profiling / Test Hooks) (5)

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_DSV41_STEP_PROFILING` | `debug` | `0` | `dsv41.enable_step_profiling` | Enable per-step microsecond breakdown logging in DeepSeek-V4.1. |
| `LOOM_HY4_STEP_PROFILING` | `debug` | `0` | `hy4.enable_step_profiling` | Enable per-step microsecond breakdown logging in Hy4-Flash. |
| `LOOM_PROFILE` | `debug` | `0` | — | Enable per-step microsecond profiling across supported models. |
| `LOOM_QWEN4_STEP_PROFILING` | `debug` | `0` | `qwen4.enable_step_profiling` | Enable per-step stage profiling in Qwen4. |
| `LOOM_TEST_FAULT_INJECT` | `debug` | *(empty)* | — | Test-only deterministic fault injection hook (compiled only when `LOOM_ENABLE_TEST_HOOKS=1`). |
