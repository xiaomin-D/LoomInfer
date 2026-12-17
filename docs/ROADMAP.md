# LoomInfer Engineering Roadmap

This roadmap tracks LoomInfer's completed architectural foundations and planned engineering milestones across runtime architecture, hardware backends, model coverage, and operational tooling.

---

## Completed Foundations

- **3-Component Architecture (`runtime / kernels / server`)**:
  - Component-owned pure-C11 ABI headers (`runtime/include/loom.h`, `kernels/include/*.h`) with hidden-visibility symbol sealing (`13` exported C11 entry points in `libloom_runner`).
  - Independently buildable `kernels/` component (`cmake -S kernels`, `find_package(LoomKernel)`).
  - Ownership-clean shared runtime primitives (`execution/workspace.hpp`, `execution/moe_executor.hpp`, `loader/expert_view.hpp`, `memory/kv_prefix_cache.hpp`, `speculative/speculative_step.hpp`) and responsibility-split model forward modules.
- **Converged Configuration & Cache Hygiene**:
  - Parsed-once, immutable-per-engine-init `TuningConfig` (`CLI > OS Env > loom.toml > Auto`) with CI-enforced documentation parity in [Tuning & Configuration](TUNING.md).
  - Restrictive `0600` persistent cache files (`hotset`, L3 Radix KV, Engram maps), no silent `/tmp` fallback, and magic/geometry/CRC32 load validation.
- **Heterogeneous Memory & Consistency**:
  - `ShuttlePaging` 3-tier coordination (`L1 VRAM <-> L2 2MB-HugePage RAM <-> L3 NVMe O_DIRECT`) with `<50 ms` bus auto-calibration and 2-tier UMA simplification on Apple Silicon.
  - Long-context execution tested up to `1,048,576` tokens on Qwen4 (525K on Hy4, 64K on DeepSeek).
  - Scoped speculative parity verification across `DFlash2`, `MTP`, `DFly2`, `DSpark`, and same-host GPU/CPU/NVMe placement (see [Precision Policy](PRECISION.md)).
- **Zero-Dependency Serving & Agent Endpoints**:
  - Pure-Rust HTTP/1.1 Keep-Alive + SSE server exposing compatible OpenAI (`Chat`, `Completions`, `Responses`) and Anthropic (`Messages`) endpoints with JSON Schema constrained decoding and loopback security defaults.
  - Standalone zero-GPU orchestration CTest suite (`workspace_arena`, `kv_prefix_cache`, `moe_executor`, `spec_step`) alongside CUDA/Metal kernel and protocol integration tests.

---

## Near-Term Engineering Priorities

### 1. Hardware & Kernel Portability
- **Broader NVIDIA GPU Generation Coverage**: Extend prebuilt CUDA dispatch and fallback kernels across `SM 8.9` (Ada) and `SM 9.0` (Hopper) alongside primary `SM 12.0` (Blackwell) native `NVFP4`/`MXFP4`/`MXFP8` Tensor Core paths while preserving `0`-spill cubin invariants.
- **Apple Silicon Metal 4 Optimization**: Further optimize long-context QSA/GDN batched prefill, persistent buffer reuse, and multi-sequence decode throughput on Apple Silicon Macs.
- **Portable CPU Runtime Dispatch**: `AVX-512-BF16` runtime CPUID dispatch is shipped in `v0.1.0`; next add `AVX2` and `ARM Neon + DotProd` fast paths so x86_64 CPUs without AVX-512-BF16 (e.g. Intel desktop Raptor Lake / Arrow Lake) and ARM hosts avoid scalar fallback without source rebuilds.

### 2. Multi-Sequence Serving & Memory Efficiency
- **Cross-Model Continuous Batching**: Bring V2 paged KV + multi-sequence batched speculative verification to feature parity across all supported sparse MoE families under tight VRAM budgets.
- **Adaptive Prefix Cache Tiering**: Extend L3 NVMe persistent prefix caching with async write-back throttling and cross-request prefix-aware scheduling hints.
- **Structured Output Throughput**: Accelerate zero-dependency JSON Schema FSM mask construction for large vocabularies and parallel tool-call schemas.

### 3. Model Architecture Coverage
- **New Sparse & Hybrid Architectures**: Add new native model implementations under `runtime/models/<arch>/` behind `ModelRegistry` with zero changes to `server/` or `runtime/include/loom.h`.
- **Additional Speculative Drafters**: Expand native support for emerging multi-token / parallel draft heads while maintaining scoped speculative parity gates.

### 4. Developer Experience & CI Hardening
- **Sanitizer & Fuzzing Gates**: Expand ASan/UBSan coverage across loader parsers, TOML/JSON parsers, and C ABI boundary tests.
- **Automated Release Packaging Verification**: Keep relocatable binary tarballs (`macos-arm64`, `linux-x86_64-cuda12`, `linux-x86_64-cpu`) continuously audited for RPATH/loader-path cleanliness, portable ISA compliance, and self-contained documentation links.
