# LoomInfer Configuration & Tuning Reference

All runtime and kernel tuning knobs are converged into `loom::runtime::TuningConfig`
(`runtime/runtime/tuning_config.hpp` / `runtime/runtime/tuning_config.cpp`), parsed once at
engine initialization (`loom_engine_init` / `loom_engine_init_v2`), with strict precedence:

```text
CLI Flags  >  OS Environment Variables  >  loom.toml  >  Built-in Auto Defaults
```

**Public Stability Policy:** Only **Server HTTP Environment Variables** and **Tier 1 (Stable)**
below are supported user-facing configuration interfaces. Tier 2 (Experimental) and Tier 3 (Debug)
are internal research/ablation switches collapsed at the bottom of this page with **no backward
compatibility guarantee** — they may change or be removed without notice.

Standalone CUDA/Metal kernel ablation switches are routed through `kernels/csrc/common/kernel_env.h`
so `kernels/` stays independently buildable (`cmake -S kernels`) without depending on `runtime/`.

> **Drift Guard:** `scripts/perf_lint.py` enforces both raw `getenv("LOOM_` hygiene (`<= 10`
> across `runtime/`, `kernels/`, `server/`) and parity between `TuningConfig::registry()`
> and the tiered registry tables below.

## Persistent Cache Hygiene

Persistent runtime cache artifacts (`hotset`, L3 Radix KV store `horizon_prefix_l3.bin`, and
Engram token maps) obey three invariants:

1. **Restrictive permissions:** Created with POSIX `0600` file mode (and `0700` for newly created cache directories).
2. **No silent `/tmp` fallback:** When `LOOM_CACHE_DIR`, `XDG_CACHE_HOME`, and `HOME` are all unset, persistent caching is safely skipped rather than writing to shared `/tmp`.
3. **Integrity validation on load:** Magic bytes, version, tensor/layout geometry, and CRC32 checksums are verified before trusting any cached file; mismatches cleanly rebuild.

## Server HTTP Environment Variables

The pure-Rust `loom-server` frontend also reads three optional HTTP security defaults when the
corresponding CLI flags are omitted:

| Variable | CLI Equivalent | Default | Purpose |
| --- | --- | --- | --- |
| `LOOM_API_KEY` | `--api-key` | *(unset / disabled)* | Require Bearer or `x-api-key` authentication on `/v1/*`, `/metrics`, `/system`, `/hardware`. |
| `LOOM_CORS_ALLOW_ORIGIN` | `--cors-allow-origin` | *(unset / off)* | Comma-separated CORS origin allowlist. |
| `LOOM_ALLOWED_HOSTS` | `--allowed-hosts` | *(localhost only)* | Comma-separated extra allowed `Host` header values. |

## Tier 1: Stable (TOML + Supported Runtime Env) (43)

User-facing runtime configuration backed by `loom.toml` and/or supported environment overrides.

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_AUTO_WARMUP` | `shuttle` | `1` | `shuttle.auto_warmup` | Run automatic multi-domain warmup on cold start when no hotset profile exists. |
| `LOOM_CACHE_DIR` | `engine` | `auto` | — | Override user cache root directory for persistent hotset and Engram map files (never falls back to /tmp). |
| `LOOM_CUDA_DEVICE` | `engine` | `0` | `engine.device_id` | Select GPU device index (overridden by CLI --device). |
| `LOOM_DFLASH2_DIR` | `qwen4` | `auto` | `qwen4.dflash2_dir` | Explicit directory path for a Qwen4 DFlash2 speculative draft model. |
| `LOOM_DISABLE_DFLASH2` | `qwen4` | `0` | `qwen4.disable_dflash2` | Legacy alias for `LOOM_QWEN4_DFLASH2=0` to disable Qwen4 DFlash2 speculative drafter. |
| `LOOM_DSV41_1LA` | `dsv41` | `auto` | `dsv41.l1_lookahead` | Maximum 1-layer-ahead L2-to-L1 expert prefetch width (0..3) for DeepSeek-V4.1. |
| `LOOM_DSV41_DISABLE_DSPARK` | `dsv41` | `0` | `dsv41.disable_dspark` | Legacy alias for `LOOM_DSV41_DSPARK=0` to disable DeepSeek-V4.1 DSpark drafter. |
| `LOOM_DSV41_DSPARK` | `dsv41` | `1` | `dsv41.dspark` | Enable DeepSeek-V4.1 DSpark speculative drafter (`0` disables). |
| `LOOM_DSV41_L3_LOOKAHEAD_K` | `dsv41` | `auto` | `dsv41.l3_lookahead_k` | Number of experts prefetched per layer from L3 NVMe into L2 RAM for DeepSeek-V4.1. |
| `LOOM_DSV41_TIER_SPEC` | `dsv41` | `1` | `dsv41.tier_spec` | Enable tier-aware speculative prefix controller for DeepSeek-V4.1. |
| `LOOM_ENGRAM_CACHE_MB` | `engram` | `auto` | — | Host RAM LRU cache budget in MiB for Engram static embedding tables (0 disables cache). |
| `LOOM_ENGRAM_IO_THREADS` | `engram` | `8/16` | — | Worker thread count for parallel Engram NVMe table lookups. |
| `LOOM_HOTSET` | `shuttle` | `1` | — | Enable persistent Zipfian expert hotset tracking across restarts. |
| `LOOM_HOTSET_PATH` | `shuttle` | `auto` | — | Explicit file path for persistent expert hotset profile. |
| `LOOM_HY4_DFLY2` | `hy4` | `1` | `hy4.dfly2` | Enable Hy4-Flash DFly2 speculative drafter (`0` disables). |
| `LOOM_HY4_DISABLE_DFLY2` | `hy4` | `0` | `hy4.disable_dfly2` | Legacy alias for `LOOM_HY4_DFLY2=0` to disable Hy4-Flash DFly2 drafter. |
| `LOOM_HY4_LOWBIT_KV` | `hy4` | `1` | `hy4.lowbit_kv` | Enable OCP MXFP8 KV cache compression for Hy4-Flash. |
| `LOOM_L2_EXPERT_GIB` | `shuttle` | `auto` | — | Explicit L2 pinned host RAM budget in GiB for MoE experts. |
| `LOOM_L3_CACHE_DIR` | `shuttle` | *(empty)* | `shuttle.l3_cache_dir` | Directory for persistent L3 Radix KV cache and expert profile files. |
| `LOOM_L3_IO_THREADS` | `shuttle` | `auto` | — | Number of O_DIRECT worker threads for Shuttle L3 NVMe expert reads. |
| `LOOM_L3_PREFIX_GIB` | `shuttle` | `8.0` | — | Persistent L3 NVMe capacity budget in GiB for spilled Radix KV prefix blocks. |
| `LOOM_LOADER_THREADS` | `engine` | `8` | — | Parallel host thread count (1..32) for safetensors loading and packing. |
| `LOOM_MAX_ACTIVE_SEQS` | `engine` | `8/32` | — | Maximum concurrent active sequences supported by the engine. |
| `LOOM_MAX_SEQ_LEN` | `engine` | `auto` | — | Cap maximum sequence context length (>=256, clamped to model maximum). |
| `LOOM_PIN_DRIVER_THREAD` | `engine` | `0` | — | Opt in to pinning the caller driver thread to core 0 on Linux. |
| `LOOM_PREFIX_CACHE_GIB` | `engine` | `auto` | `engine.prefix_cache_gib` | Host RAM budget in GiB for the Radix KV prefix cache (0 disables). |
| `LOOM_PREFIX_CACHE_MB` | `qwen4` | `auto` | — | Host RAM budget in MiB for Qwen4 prefix checkpoint cache (overrides GiB if set). |
| `LOOM_QWEN4_BATCH_MIN_B` | `qwen4` | `4` | `qwen4.batch_min_b` | Minimum active batch size to enter Qwen4 batched decode path (2..32). |
| `LOOM_QWEN4_DENSE_QUANT` | `qwen4` | `bf16` | `qwen4.dense_quant` | Dense backbone precision for Qwen4 (bf16 or fp8). |
| `LOOM_QWEN4_DFLASH2` | `qwen4` | `1` | `qwen4.dflash2` | Enable Qwen4 DFlash2 speculative drafter auto-discovery/loading (`0` disables). |
| `LOOM_QWEN4_DFLASH2_MAX_CTX` | `qwen4` | `auto` | `qwen4.dflash2_max_ctx` | Maximum context length for Qwen4 DFlash2 draft KV cache. |
| `LOOM_QWEN4_DFLASH2_MIN_PROB` | `qwen4` | `auto` | `qwen4.dflash2_min_prob` | Minimum cumulative draft probability cutoff for Qwen4 DFlash2. |
| `LOOM_QWEN4_DISABLE_MTP` | `qwen4` | `0` | `qwen4.disable_mtp` | Legacy alias for `LOOM_QWEN4_MTP=0` to disable Qwen4 built-in MTP head. |
| `LOOM_QWEN4_KV_FP8` | `qwen4` | `1` | `qwen4.kv_fp8` | Enable FP8 QSA KV cache storage for Qwen4. |
| `LOOM_QWEN4_MTP` | `qwen4` | `1` | `qwen4.mtp` | Enable Qwen4 built-in MTP speculative head (`0` disables). |
| `LOOM_RAM_BUDGET_GIB` | `shuttle` | `auto` | `shuttle.ram_budget_gib` | Cap total Shuttle L2 host RAM budget in GiB. |
| `LOOM_SHUTTLE_HOTSET_PROFILE` | `shuttle` | *(empty)* | `shuttle.hotset_profile_path` | Path to a saved Shuttle hot-expert heat profile for prewarm. |
| `LOOM_SHUTTLE_LAZY_EXCLUSIVE` | `shuttle` | `auto` | `shuttle.lazy_exclusive` | Enable lazy-exclusive L1/L2 eviction policy under ShuttlePaging. |
| `LOOM_SHUTTLE_PREWARM_GIB` | `shuttle` | `16.0` | — | Budget in GiB for initial L3-to-L2 expert prewarm on startup. |
| `LOOM_SHUTTLE_PROFILE` | `shuttle` | *(empty)* | `shuttle.profile_path` | Legacy alias for `LOOM_SHUTTLE_HOTSET_PROFILE`. |
| `LOOM_VRAM_BUDGET_GIB` | `shuttle` | `auto` | `shuttle.vram_budget_gib` | Cap Shuttle L1 GPU VRAM budget in GiB. |
| `LOOM_VRAM_HEADROOM_MIB` | `shuttle` | `auto` | — | Minimum free GPU VRAM headroom in MiB reserved by BusCalibrator. |
| `LOOM_WARMUP_TOKENS` | `shuttle` | `512` | — | Token budget (128..1024, clamped to model max_seq_len) for automatic startup warmup when enabled. |

## Tier 2: Experimental (Internal — Unstable, No Compatibility Guarantee) (96)

> **Not a stable public interface.** Defaults are auto-calibrated per hardware tier. These internal algorithmic and kernel ablation switches are listed solely for transparency and CI registry parity; names and semantics may change or be removed in any release without notice.

<details>
<summary>Show 96 internal experimental switches (unstable)</summary>

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_ADAPTIVE_K` | `hy4` | `1` | — | Enable adaptive speculative draft length selection in Hy4-Flash. |
| `LOOM_BACKBONE_FP8` | `hy4` | `1` | — | Use FP8 weights for Hy4-Flash dense backbone projections. |
| `LOOM_BATCH_ADAPTIVE_K` | `hy4` | `1` | — | Enable batch-size-aware adaptive draft length in Hy4-Flash. |
| `LOOM_BF16_TC_DECODE` | `kernels` | `1` | — | Enable BF16 TensorCore small-M decode GEMM kernel (0 falls back to scalar/legacy). |
| `LOOM_BF16_TC_GSK` | `kernels` | `1` | — | Enable BF16 TensorCore grid split-K decode GEMM path. |
| `LOOM_BF16_TC_LMHEAD` | `kernels` | `0` | — | Opt in to BF16 TensorCore decode GEMM for LM head projection. |
| `LOOM_CACHE_DECAY` | `cache` | `0.95` | — | Exponential decay factor (0, 1] for L1 VRAM expert cache heat scores. |
| `LOOM_CACHE_HYSTERESIS` | `cache` | `0.05` | — | Minimum heat margin (>=0) required before evicting an L1 expert slot. |
| `LOOM_CACHE_NO_L2_PENALTY` | `cache` | `6.0` | — | Eviction penalty multiplier (>=1) for L1 experts not backed in L2 RAM. |
| `LOOM_CACHE_PREFILL_SWAP` | `cache` | `512` | — | Max L1 expert cache swaps permitted per prefill chunk. |
| `LOOM_CACHE_PROMOTE_FILL` | `cache` | `256` | — | Max L1 expert promotions per step while filling empty VRAM slots. |
| `LOOM_CACHE_PROMOTE_K` | `cache` | `64` | — | Max steady-state L1 expert promotions per decode step. |
| `LOOM_CACHE_TOUCH_MODE` | `cache` | `2` | — | Expert cache heat touch weighting mode (0=unit, 1=unique, 2=token-weighted). |
| `LOOM_CONF_ADAPTIVE_K` | `hy4` | `1` | — | Use drafter token confidence to prune speculative tree depth in Hy4-Flash. |
| `LOOM_CPU_EMULATE_W4A4` | `hy4` | `1` | — | Emulate GPU W4A4 quantization on CPU AVX-512 MoE path for 0-ULP parity. |
| `LOOM_CUDA_GRAPH` | `engine` | `1` | — | Enable CUDA Graph capture/replay for decode and drafter paths (0 disables). |
| `LOOM_DECODE_NVFP4_MOE` | `hy4` | `1` | — | Enable fused SM120 NVFP4 small-M decode MoE kernel in Hy4-Flash. |
| `LOOM_DFLY2_FP8` | `speculative` | `1` | — | Enable FP8 dense projections in DFly2 speculative drafter. |
| `LOOM_DFLY2_LM_HEAD_NVFP4` | `speculative` | `1` | — | Enable NVFP4 draft LM head for DFly2 speculative drafter. |
| `LOOM_DRAFT_MODEL_DIR` | `qwen4` | *(empty)* | — | Legacy alias for LOOM_DFLASH2_DIR specifying draft model directory. |
| `LOOM_DSV41_1LA_L1_PROMOTE` | `dsv41` | `1` | — | Allow 1-layer-ahead prefetched experts to promote directly into L1 VRAM. |
| `LOOM_DSV41_1LA_MIN_CONF2` | `dsv41` | `5` | — | Minimum router confidence score for slot-2 1-layer-ahead prefetch in DeepSeek-V4.1. |
| `LOOM_DSV41_1LA_T1` | `dsv41` | `1` | — | Maximum 1-layer-ahead prefetch width when T=1 in DeepSeek-V4.1. |
| `LOOM_DSV41_1LA_T1_MIN_CONF` | `dsv41` | `2` | — | Minimum confidence score for T=1 1-layer-ahead prefetch in DeepSeek-V4.1. |
| `LOOM_DSV41_CONF_THRESH` | `dsv41` | `auto` | — | Static confidence threshold in [0, 1) for DSpark draft pruning. |
| `LOOM_DSV41_FORCE_MTP` | `dsv41` | `0` | — | Force loading DeepSeek-V4.1 MTP/DSpark weights even with truncated max_layers. |
| `LOOM_DSV41_L2_SINGLE_GPU` | `dsv41` | `0` | — | Disable dual-bus L2 CPU/GPU split and route all L2 experts to GPU in DeepSeek-V4.1. |
| `LOOM_DSV41_L3_1LA` | `dsv41` | `auto` | — | 1-layer-ahead L3 NVMe prefetch width (0..4) for DeepSeek-V4.1. |
| `LOOM_DSV41_L3_LOOKAHEAD_MIN_W` | `dsv41` | `0.25` | — | Minimum router weight threshold for L3 lookahead prefetch in DeepSeek-V4.1. |
| `LOOM_DSV41_PREWARM_MTP_L2` | `dsv41` | `1` | — | Prewarm DeepSeek-V4.1 MTP experts into L2 RAM on startup. |
| `LOOM_DSV41_SKIP_MTP` | `dsv41` | `0` | — | Alias for LOOM_DSV41_DISABLE_DSPARK to skip loading MTP weights. |
| `LOOM_DSV41_STRICT_TC` | `kernels` | `1` | — | DeepSeek-V4.1 MXFP4 TensorCore mode (0=scalar, 1=TC+DoubleSingle, 2=TC+FP64). |
| `LOOM_DUALBUS_L1_PROMOTE` | `dsv41` | `1` | — | Allow dual-bus GPU-streamed L2 experts to promote into L1 VRAM. |
| `LOOM_EMBED_VRAM` | `hy4` | `0` | — | Place Hy4-Flash embedding table in GPU VRAM instead of pinned host UVA. |
| `LOOM_EXCLUSIVE_L1_L2` | `shuttle` | `auto` | — | Enforce strict exclusive residency between L1 VRAM and L2 RAM expert caches. |
| `LOOM_EXPERT_PROFILE` | `shuttle` | *(empty)* | — | Alias for LOOM_SHUTTLE_PROFILE specifying expert heat profile file. |
| `LOOM_EXPERT_PROFILE_PATH` | `hy4` | *(empty)* | — | Alias for LOOM_SHUTTLE_PROFILE specifying expert heat profile file in Hy4-Flash. |
| `LOOM_FORCE_L2_LAYERS` | `shuttle` | `0` | — | Force at least N dense layers into L2 host RAM for paging ablation. |
| `LOOM_FORCE_L3_LAYERS` | `shuttle` | `0` | — | Force at least N dense layers to spill to L3 NVMe for paging ablation. |
| `LOOM_HISPARSE_HOT_CAP` | `hy4` | `auto` | — | Maximum hot KV token capacity in Hy4-Flash HiSparse attention. |
| `LOOM_HISPARSE_THRESHOLD` | `hy4` | `2048` | — | Sequence length threshold to activate HiSparse sparse KV selection. |
| `LOOM_HY4_DUALBUS_PCT` | `hy4` | `auto` | — | Explicit percentage (0..90) of L2 MoE experts offloaded to GPU over PCIe in Hy4-Flash. |
| `LOOM_IHC_SPLIT` | `kernels` | `1` | — | Enable split-16 IHC fused norm+RoPE kernel variant. |
| `LOOM_KV_B_FP8` | `hy4` | `1` | — | Use FP8 KV-B projection weights in Hy4-Flash. |
| `LOOM_KV_LOWBIT` | `hy4` | `1` | — | Alias overriding LOOM_HY4_LOWBIT_KV for OCP MXFP8 KV cache compression. |
| `LOOM_KV_PREFETCH` | `hy4` | `1` | — | Enable asynchronous host-to-device KV prefetch in Hy4-Flash. |
| `LOOM_L2_GPU_SPLIT` | `dsv41` | `auto` | — | Explicit percentage (0..80) of L2 MoE work dispatched to GPU in DeepSeek-V4.1. |
| `LOOM_L3_LOOKAHEAD_K` | `shuttle` | `auto` | — | Override BusCalibrator automatic L3-to-L2 lookahead width (0..16). |
| `LOOM_LAYER_MAJOR_PREFILL` | `hy4` | `auto` | — | Control layer-major prefill scheduling in Hy4-Flash (0=off, full=force). |
| `LOOM_LM_HEAD_F32` | `hy4` | `0` | — | Compute Hy4-Flash LM head in FP32 for precision ablation. |
| `LOOM_LM_HEAD_FP8` | `hy4` | `0` | — | Compute Hy4-Flash LM head in FP8 for throughput ablation. |
| `LOOM_LOOKAHEAD_K` | `hy4` | `auto` | — | Explicit 1-layer-ahead MoE prefetch width (0..4) in Hy4-Flash. |
| `LOOM_LOOKAHEAD_MOE` | `hy4` | `1` | — | Enable 1-layer-ahead MoE expert prefetch in Hy4-Flash. |
| `LOOM_MTP_TOUCH_MULT` | `dsv41` | `2.5` | — | L1 cache heat multiplier applied to MTP expert touches in DeepSeek-V4.1. |
| `LOOM_PATH_B_MIN_T` | `engine` | `24` | — | Minimum token count T to switch MoE dispatch to bulk Path B staging. |
| `LOOM_PLE_CACHE_MB` | `qwen4` | `auto` | — | Host LRU cache budget in MiB for Qwen4 per-layer embeddings (PLE). |
| `LOOM_PLE_DIRECT_IO` | `qwen4` | `auto` | — | Use O_DIRECT unbuffered reads for Qwen4 L3 PLE lookups. |
| `LOOM_PREFIX_CHECKPOINT_INTERVAL` | `qwen4` | `2048` | — | Token interval between Qwen4 recurrent/KV prefix cache checkpoints (0 disables). |
| `LOOM_QWEN4_CUDA_GRAPH` | `qwen4` | `auto` | — | Enable CUDA Graph capture/replay for Qwen4 decode (auto=on on discrete CUDA). |
| `LOOM_QWEN4_DFLASH2_BF16_LMHEAD` | `qwen4` | `0` | — | Force BF16 LM head for Qwen4 DFlash2 draft steps. |
| `LOOM_QWEN4_DFLASH2_DENSE_QUANT` | `qwen4` | `auto` | — | Override dense weight precision for Qwen4 DFlash2 draft model. |
| `LOOM_QWEN4_DFLASH2_DIR` | `qwen4` | *(empty)* | — | Alias for LOOM_DFLASH2_DIR specifying Qwen4 DFlash2 draft directory. |
| `LOOM_QWEN4_DFLASH2_NVFP4_LMHEAD` | `qwen4` | `0` | — | Opt in to NVFP4 draft LM head for Qwen4 DFlash2. |
| `LOOM_QWEN4_DISABLE_DFLASH2` | `qwen4` | `0` | — | Alias for LOOM_DISABLE_DFLASH2 to disable Qwen4 DFlash2. |
| `LOOM_QWEN4_EMBED_IN_RAM` | `qwen4` | `0` | — | Keep Qwen4 embedding table in host RAM rather than L3 on-demand reads. |
| `LOOM_QWEN4_FORCE_L1_CACHE` | `qwen4` | `0` | — | Force Qwen4 L1 VRAM expert cache path even when full model fits in VRAM. |
| `LOOM_QWEN4_FP8_MOE_TC` | `kernels` | `1` | — | Enable FP8 small-M MoE BF16-TC kernel for Qwen4. |
| `LOOM_QWEN4_L1_INDIRECT` | `qwen4` | `1` | — | Enable GPU-indirect L1 expert slot indirection table for Qwen4. |
| `LOOM_QWEN4_L3_LOOKAHEAD` | `qwen4` | `auto` | — | Number of experts prefetched from L3 NVMe per layer for Qwen4. |
| `LOOM_QWEN4_L3_LOOKAHEAD_MINW` | `qwen4` | `auto` | — | Minimum router weight threshold for Qwen4 L3 lookahead prefetch. |
| `LOOM_QWEN4_LMHEAD_QUANT` | `qwen4` | `auto` | — | Override Qwen4 target LM head precision (bf16 or fp8). |
| `LOOM_QWEN4_MOE_W4A4` | `kernels` | `1` | — | Enable W4A4 quantized MoE decode kernel for Qwen4. |
| `LOOM_QWEN4_MTP_BF16` | `qwen4` | `0` | — | Force BF16 weights for Qwen4 MTP drafter layers. |
| `LOOM_QWEN4_MTP_BF16_LMHEAD` | `qwen4` | `0` | — | Force BF16 LM head for Qwen4 MTP drafter. |
| `LOOM_QWEN4_MTP_MIN_PROB` | `qwen4` | `auto` | — | Minimum cumulative probability threshold for Qwen4 MTP drafting. |
| `LOOM_QWEN4_MTP_NVFP4_LMHEAD` | `qwen4` | `0` | — | Opt in to NVFP4 draft LM head for Qwen4 MTP. |
| `LOOM_QWEN4_MTP_POS_OFFSET` | `qwen4` | `auto` | — | Debug position offset override for Qwen4 MTP drafting. |
| `LOOM_QWEN4_PLE_PREFAULT` | `qwen4` | `1` | — | Prefault Qwen4 L2 PLE pages at load time. |
| `LOOM_QWEN4_PLE_TIER` | `qwen4` | `auto` | — | Explicit memory tier for Qwen4 PLE table (ram/l2/1 or nvme/l3/0). |
| `LOOM_QWEN4_SHUTTLE_KV` | `qwen4` | `0` | — | Force Shuttle paged L2 KV pool in Qwen4 even when VRAM is plentiful. |
| `LOOM_QWEN4_SM120_MXFP8` | `qwen4` | `1` | — | Enable SM120 MXFP8 decode GEMM fast path in Qwen4. |
| `LOOM_QWEN4_SM120_NVFP4_DRAFT_LMHEAD` | `qwen4` | `1` | — | Enable SM120 NVFP4 draft-only LM head quantization in Qwen4. |
| `LOOM_QWEN4_V2_POOLS` | `qwen4` | `1` | — | Enable Qwen4 V2 paged KV and recurrent state pools for batched decode. |
| `LOOM_SHUTTLE_CALIBRATE` | `shuttle` | `1` | — | Run startup PCIe/DDR bus bandwidth micro-calibration in BusCalibrator. |
| `LOOM_SHUTTLE_KV_L2_PAGES` | `qwen4` | `auto` | — | Explicit L2 host page count (0..32768) for Qwen4 Shuttle KV pool. |
| `LOOM_SKIP_ENGRAM` | `dsv41` | `0` | — | Skip loading Engram tables in DeepSeek-V4.1 for ablation. |
| `LOOM_SM120_FP4_TC_DECODE` | `kernels` | `1` | — | Enable SM120 FP4 TensorCore decode MoE kernel (0 falls back). |
| `LOOM_SM120_FP8_PREFILL_TC` | `kernels` | `1` | — | Enable SM120 FP8 cuBLASLt prefill TensorCore path (0 disables). |
| `LOOM_SM120_MXFP8_DECODE` | `kernels` | `1` | — | Enable SM120 MXFP8 decode GEMM kernel (0 disables). |
| `LOOM_SPEC_CACHE_ISOLATION` | `dsv41` | `1` | — | Speculative draft cache isolation mode (0=none, 1=L1+L2, 2=L2-only, 3=L1-only). |
| `LOOM_TIER_SPEC` | `dsv41` | `1` | — | Global override for tier-aware speculative controller. |
| `LOOM_TIER_SPEC_MARGINAL` | `dsv41` | `1` | — | Treat DSpark confidence head outputs as marginal probabilities (0=conditional). |
| `LOOM_TIER_SPEC_REJ_FLOOR` | `speculative` | `2.0` | — | Warm L3 tail risk floor (>=0) for rejected draft tokens in TierAwareSpecController. |
| `LOOM_TREE_SPEC` | `hy4` | `1` | — | Enable speculative tree verification in Hy4-Flash. |
| `LOOM_VRAM_EXPERT_CACHE_GIB` | `cache` | `auto` | — | Explicit L1 VRAM expert cache budget in GiB (0 disables L1 expert cache). |
| `LOOM_VRAM_EXPERT_CACHE_SLOTS` | `cache` | `auto` | — | Explicit L1 VRAM expert cache capacity in slots (overrides GiB). |

</details>

## Tier 3: Debug (Internal Diagnostics & Test Hooks — Unstable) (13)

> **Not a stable public interface.** Diagnostic profiling, logit dumps, and synthetic-weight test hooks (all off by default; subject to change without notice).

<details>
<summary>Show 13 internal debug switches (unstable)</summary>

| Variable | Scope | Default | `loom.toml` Key | Description |
| --- | --- | --- | --- | --- |
| `LOOM_DSV41_1LA_STATS` | `debug` | `0` | — | Print DeepSeek-V4.1 1-layer-ahead prefetch precision statistics on shutdown. |
| `LOOM_DSV41_DUMP_LOGITS` | `debug` | *(empty)* | — | File prefix for dumping DeepSeek-V4.1 raw FP32 logits per step. |
| `LOOM_DSV41_FASTPROF` | `debug` | `0` | — | Enable lightweight stage profiling in DeepSeek-V4.1. |
| `LOOM_DSV41_PROFILE` | `debug` | `0` | `dsv41.profile` | Legacy alias for `LOOM_DSV41_STEP_PROFILING`. |
| `LOOM_DSV41_STEP_PROFILING` | `debug` | `0` | `dsv41.enable_step_profiling` | Enable per-step microsecond breakdown logging in DeepSeek-V4.1. |
| `LOOM_HY4_PROFILE` | `debug` | `0` | `hy4.profile` | Legacy alias for `LOOM_HY4_STEP_PROFILING`. |
| `LOOM_HY4_STEP_PROFILING` | `debug` | `0` | `hy4.enable_step_profiling` | Enable per-step microsecond breakdown logging in Hy4-Flash. |
| `LOOM_PROFILE` | `debug` | `0` | — | Enable per-step microsecond profiling across supported models. |
| `LOOM_PROFILE_LAYERS` | `debug` | `0` | — | Enable per-layer breakdown telemetry in Hy4-Flash. |
| `LOOM_QWEN4_MTP_VERBOSE` | `debug` | `0` | — | Emit verbose Qwen4 MTP and DFlash2 drafting diagnostics. |
| `LOOM_QWEN4_PROFILE` | `debug` | `0` | `qwen4.profile` | Legacy alias for `LOOM_QWEN4_STEP_PROFILING`. |
| `LOOM_QWEN4_STEP_PROFILING` | `debug` | `0` | `qwen4.enable_step_profiling` | Enable per-step stage profiling in Qwen4. |
| `LOOM_TEST_FAULT_INJECT` | `debug` | *(empty)* | — | Test-only deterministic fault injection hook (active strictly under dummy weights). |

</details>
