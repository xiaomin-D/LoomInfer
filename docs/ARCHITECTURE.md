# LoomInfer Architecture Overview

[Documentation](README.md) · [Request lifecycle](REQUEST_FLOW.md)

**LoomInfer** is a single-node heterogeneous LLM inference engine built for consumer hardware — **Linux / WSL2 (NVIDIA SM120 GPUs + x86_64 CPU + DDR5 + NVMe)** and **macOS (Apple Silicon Metal 4 UMA + NVMe)** — with **no Python runtime dependency** and **zero offline weight conversion** (direct loading of unmodified safetensors checkpoints).

<div align="center">
  <img src="../assets/loom-architecture.svg" alt="Shared runtime, C11 interfaces, and independent hardware backends" width="100%" />
</div>

---

## 1. Repository Layout & Strict 3-Layer Compile Firewall

LoomInfer enforces a strict 3-layer separation behind pure-C11 headers compiled under `-std=c11 -Wall -Wextra -Werror -pedantic`:

```text
LoomInfer/
├── server/                     # Layer 1: Async Rust control plane (axum, tokio, serde, clap, tracing, image)
│   ├── common/                 #   Shared SamplingParams, prefix block hashing, validation constants
│   ├── api/                    #   loom-server: HTTP/1.1 + SSE (axum/tokio), OpenAI / Responses / Anthropic, multimodal image decode, /metrics, /system, /hardware
│   ├── scheduler/              #   Deterministic FSM, unified mixed batching, adaptive speculative draft K
│   ├── tokenizer/              #   Native HF BPE (O(N log N) heap merge), ChatDialect registry & stream parser, JSON-Schema DFA
│   └── ffi/                    #   Safe FFI bindings over pure-C11 runtime/include/loom.h (ABI v4)
├── runtime/                    # Layer 2: C++20 heterogeneous runtime -> libloom_runner (sealed LOOM_API C11 exports)
│   ├── include/loom.h          #   Component-owned pure-C11 engine ABI v4 (96B LoomEngineConfig, typed overrides, 1 FFI call/step)
│   ├── c_api.cpp               #   C ABI entry points, exception firewall, architecture dispatch
│   ├── execution/              #   Shared CPU/GPU-agnostic primitives: workspace.hpp (WorkspaceLedger), moe_executor.hpp
│   ├── memory/                 #   ShuttlePaging (L1/L2/L3), ShuttleKvPool, HiSparseKv, RadixCache, kv_prefix_cache.hpp, cache_paths.cpp, pal_posix.cpp
│   ├── engram/                 #   Pure-C++20 Unicode Engram token map generator (CRC32 v2) + O_DIRECT NVMe prefetcher + bounded 4-way LRU cache
│   ├── vision/                 #   Host-resident streaming vision encoders (Qwen4VisionEncoder, Hy4VisionEncoder: shared Pillow-style antialiased bicubic + layer-by-layer GPU streaming)
│   ├── models/                 #   Zero-inheritance native model implementations split by responsibility (init, seq, attention, moe, spec, forward):
│   │   ├── qwen4_moe/          #     qwen4_{init,ple,seq,attention,moe,spec,backbone,forward,mtp,dflash2}.cpp
│   │   ├── hy4_flash/          #     hy4_{init,weights,ops,moe,forward,prefill_lm,unified,prefix}.cpp
│   │   ├── dsv41_flash/        #     dsv41_{engram,init,seq,attention,moe,moe_prefetch,spec,batch,forward,dspark}.cpp
│   │   └── mock_model.cpp      #     Synthetic fast-boot model for API & scheduler testing
│   ├── speculative/            #   speculative_step.hpp (exception/chunk guards), TierAwareSpecController, DFly2 / DSpark / DFlash2 / MTP
│   ├── sampling/               #   Deterministic sampler (min_p, rep/freq/pres penalties, FP64 logprobs, bitset schema masking)
│   ├── loader/                 #   Parallel safetensors direct loader and weight layout descriptors
│   └── runtime/                #   loom_config.{hpp,cpp}, tuning_config.{hpp,cpp}, checksum.hpp, json_cursor.hpp, graph_runner.hpp
├── kernels/                    # Layer 3: Standalone portable kernel component -> libloom_{device,cpu}_ops
│   ├── include/                #   Pure-C11 kernel ABI: loom_runtime.h, loom_ops_core.h, loom_device_ops.h, loom_ext_{hy4,dsv41,qwen4}.h, loom_cpu_ops.h
│   └── csrc/                   #   CUDA SM120 Blackwell (incl. hy4/ & qwen4/ vision & MRoPE kernels), Apple Metal 4 (.metal shaders incl. Qwen4 vision), portable / AVX-512 CPU MoE, standalone common/kernel_env.h
├── tools/                      # Standalone CLI utilities (loom-verify, always built independently of LOOM_BUILD_TESTS)
├── docs/                       # Architecture, Benchmarks, Precision, CLI/API, Tuning, Roadmap
├── scripts/                    # doctor, serve, bench, smoke_api, perf_lint, install, package_release
└── tests/                      # Labeled C++ unit & GPU CTests (unit / gpu) and Python regression suites
```

### Dependency Direction & Key Firewall Guarantees

```text
server/ffi  ──calls──▶  runtime/include/loom.h  ──implemented by──  runtime/
runtime/    ──calls──▶  kernels/include/*.h     ──implemented by──  kernels/
```

- **Zero GPU SDK leakage in `runtime/`**: No `<cuda*>`, `<cutlass*>`, `<Metal*>`, or OS `#ifdef __APPLE__/__linux__/_WIN32` outside `runtime/memory/pal_posix.cpp` (enforced by `scripts/perf_lint.py`).
- **Sealed dynamic symbol boundaries**: `libloom_runner.{so,dylib}` exports only its `LOOM_API` C11 entry points (`LOOM_ABI_VERSION = 4`); `libloom_device_ops.{so,dylib}` exports only its core runtime/primitive C11 symbols plus the three optional per-model extension table queries (`loom_dev_get_ext_{hy4,dsv41,qwen4}`) backed by C11 POD descriptors; `libloom_cpu_ops` seals strictly to `loom_cpu_*`.
- **Fast incremental iteration**: Control-plane, scheduler, or model-graph edits rebuild `libloom_runner` without recompiling CUDA/CUTLASS or Metal kernels.
- **Standalone `kernels/`**: Independently buildable (`cmake -S kernels`) and exportable via `find_package(LoomKernel)` (`LoomKernel::device_ops`, `LoomKernel::cpu_ops`) with zero upward dependencies on `runtime/`.
- **Converged configuration & drift checks**: All runtime knobs parse once and validate fail-fast at engine initialization into `TuningConfig` (`CLI > OS Env > loom.toml > Auto`, passed directly through `LoomEngineConfig` with zero `setenv`/`env::set_var`); `scripts/perf_lint.py` guards C11 headers, platform isolation, Rust panic/env hygiene, `kernel_env_*` registration, and `docs/TUNING.md` registry parity.
- **Zero-spill CUDA & zero-warning Metal**: `scripts/perf_lint.py --cubin-audit` enforces `0` stack/local register spills and `0` uninitialized 64-bit uniform-register pairs across all custom CUDA kernels; macOS CI runs every CTest under `MTL_DEBUG_LAYER=1` with `0` warnings.

---

## 2. Core System Pillar: `ShuttlePaging`

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/loom-shuttle-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="../assets/loom-shuttle.svg" />
  <img src="../assets/loom-shuttle.svg" alt="LoomInfer ShuttlePaging 3-Tier Heterogeneous Memory Architecture" width="100%" />
</picture>
</div>

`ShuttlePaging` (`runtime/memory/shuttle_pager.hpp`, `runtime/memory/shuttle/*`) coordinates all five LLM tensor classes — **Dense Layers**, **Active KV Cache**, **Routed MoE Experts**, **Radix Prefix Cache**, and **Large NVMe Engram/PLE Tables** — across `L1 VRAM ↔ L2 Pinned 2MB-HugePage RAM ↔ L3 NVMe O_DIRECT` under a hardware-calibrated miss-cost policy:

1. **Startup `<50 ms` Bus Auto-Calibrator**:
   - Measures VRAM D2D, PCIe H2D, DDR, and NVMe `O_DIRECT` bandwidth at startup to size tier residency, Dual-Bus GPU/CPU split ratios, and speculative budgets on discrete GPU hosts and Apple Silicon Macs (which automatically simplify to 2-tier zero-copy UMA ↔ NVMe `F_NOCACHE`).
   - Reserves OS host headroom (`22%` clamped `[6, 26 GiB]` on discrete GPUs) before sizing unevictable pinned L2 slabs and enforces an elastic L1 VRAM reserve during large KV/scratch growth to avoid VRAM paging cliffs.
2. **Dynamic Online Hot-Expert Promotion & Cold-Start Self-Warmup (`~/.cache/loominfer/`)**:
   - On cold start (when no cached hotset exists yet), tiered MoE models automatically run a single **512–1,024-token multi-domain batched prefill probe**, sampling routed expert activations per layer, promoting hot experts into L1 VRAM and L2 Pinned RAM, and releasing the warmup sequence (`0` KV cache and `0` prefix cache residue) before the first user request.
   - Continues online EMA adaptation across live traffic and persists learned hotsets atomically to `~/.cache/loominfer/hotset/<model_hash>.bin` (respecting `XDG_CACHE_HOME` / `LOOM_CACHE_DIR` without writing to `<model_dir>`).
   - Separates long prefill traffic into transient L2 frames so large prompts do not evict warm decode experts.
3. **Long-Context Architecture (Qwen4 tested up to 1M Tokens)**:
   - 64-bit KV/indexer addressing, SM120 & Metal 4 2-pass Bitonic + 32-CTA Split-Histogram Radix Select, double-float Metal RoPE (`1.47e-6` max error), 4,096-row ring-buffered `idx_k_raw`, fixed-stride GQA-8 Split-K=16 over L2 Host-Mapped `ShuttleKvPool`, and background KV teardown cleanup (`0.1 ms` sequence-teardown tail, `0.00 GiB` leak on Qwen4 1M runs).
4. **Native C++20 Engram & `O_DIRECT` NVMe Streaming + Bounded 4-Way LRU `EngramRowCache`**:
   - Generates `DeepSeek-V4.1-Flash`'s compressed Engram token map natively in C++20 (`<0.3s`, no Python required) directly from `<model_dir>/tokenizer.json` with Unicode NFKD + Mark-stripping + Lowercase + ByteLevel decoding, caching atomically to `~/.cache/loominfer/engram/<model_hash>.bin`.
   - Streams `203 GiB` MXFP8 Engram (`DeepSeek-V4.1-Flash`), `63.5 GiB` Engram (`Hy4-Flash`), and `19.5 GiB` FP8 PLE (`Qwen4`) via 4KB-aligned `O_DIRECT` / `F_NOCACHE` with post-unmap `POSIX_FADV_DONTNEED`, avoiding Linux page-cache bloat over sustained sessions.
   - Fronted by a fixed-capacity 4-way set-associative LRU row cache (auto-scaled on `<= 32 GiB` hosts) that cuts Engram wait latency by **20×** (`232–460 µs → 9.6–14.3 µs`).
5. **Relocatable Prebuilt Packaging**:
   - `scripts/package_release.sh` builds portable, self-contained tarballs (`macos-arm64` via `@loader_path/../lib` + `minos <= 14.0` + runtime macOS 26+ Metal 4 detection + ad-hoc `codesign`; `linux-x86_64-cuda12` and `linux-x86_64-cpu` via `$ORIGIN/../lib` + `$ORIGIN` `DT_RUNPATH` with runtime CPUID-dispatched AVX-512-BF16 isolated inside `libloom_cpu_ops.so` and `0` leaks into portable code) that run from any extracted path without build tools, Python runtime, or library-path env vars.

---

## 3. Supported Model Families

| Model Family | Architecture & Native Formats | Core Subsystems |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B`** (`NVFP4` & `FP8-MoE`) | 40L hybrid `30× GDN + 10× QSA`, 4-stream iHC, 256 Top-8 MoE, NVMe PLE, 5-layer `DFlash2` (auto-discovered) with built-in `MTP` fallback | Fixed-address `RecurrentStatePool` + Two-Tier `1M` `ShuttleKvPool`, `LoomGraphRunner`, VRAM expert LRU cache, 32-CTA Split-Radix QSA, Metal 4 SWAR/MPP kernels, 5-layer SWA=2048 `DFlash2` |
| **`Hy4-Flash-NVFP4`** (`220B`) | 42L `30× SWA + 12× DSA MLA`, 4-stream iHC, 20,992 NVFP4 experts, 63.5B Engram, 5-layer `DFly2` dynamic tree | Batched 4-expert Dual-Bus waves, Direct-to-L1 NVFP4 promote, SM120 FP8-TC MXFP8 SWA/DSA + MXFP4 Indexer, 1-launch 21-node `DFly2` CUDA Graph |
| **`DeepSeek-V4.1-Flash`** (`748B`) | 40L `CSA2` + `mHC`, 552B MXFP4 MoE, 196B MXFP8 Engram (native C++20 token map), `890 B/tok` compressed KV (`MXFP8` SWA + `NVFP4` DSA + `MXFP4` Idx), 3-layer `DSpark` | SM120 exact int32 block dot-product + FP64 accumulation (strict cross-tier mode) & fast `mxf8f6f4` Tensor Core path, Dual-Bus Split-L2 + 1-layer-ahead Direct-to-L1 prefetch, `TierAwareSpecController`, cold-start self-warmup + online hot-expert promotion |

---

## 4. Further Reading

- [Precision Policy](PRECISION.md) — Checkpoint precision formats and consistency rules.
- [Benchmarks](BENCHMARKS.md) — Single-node RTX 5090, budget-simulated, and Apple Silicon measurements.
- [CLI & API Reference](CLI_AND_API.md) — CLI flags, `loom.toml` schema, HTTP endpoints, and coding-agent setup.
- [Tuning & Configuration](TUNING.md) — Stable configuration knobs and internal registry reference.
- [Roadmap](ROADMAP.md) — Completed foundations and near-term engineering priorities.
