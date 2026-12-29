# LoomInfer Benchmarks

[Documentation](README.md) · [Request lifecycle](REQUEST_FLOW.md)

All measurements below were collected on real hardware using **unmodified safetensors checkpoints** (zero offline weight conversion; checkpoint tensor dtypes preserved as distributed; see [README](../README.md#supported-models) for checkpoint sources and licenses). Speculative parity checks use `loom-verify --verify-spec-exact` comparing speculative decoding (`draft_k > 0`) against `draft_k = 0` **on the same tested hardware, prompt, and configuration** (see [Precision Policy](PRECISION.md)).

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/loom-benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="../assets/loom-benchmarks.svg" />
  <img src="../assets/loom-benchmarks.svg" alt="LoomInfer Single-Node Benchmarks" width="100%" />
</picture>
</div>

### Reference Testbeds

- **Desktop GPU Host**: NVIDIA **RTX 5090 32 GB** (`SM 12.0`, PCIe Gen5 x16) + **AMD Ryzen 9 9950X** (16C/32T Zen 5) + **128 GB DDR5-6000** + Gen5 NVMe, running **WSL2 Ubuntu 24.04 on Windows 11** with CUDA 12.9 (`0/858` custom kernel register spills, `0` uninitialized 64-bit uniform-register pairs).
  - *OS & CPU ISA note*: All desktop measurements were collected under **WSL2**, not bare-metal Linux; virtualized storage and WDDM paging behavior can differ materially from native Linux for `O_DIRECT` NVMe reads and tight-VRAM runs. The portable binary's fast CPU-assisted MoE path requires **AVX-512-BF16** (e.g., AMD Zen 4/5, Intel Xeon Sapphire Rapids+); CPUs without AVX-512-BF16 (including Intel desktop Raptor Lake / Arrow Lake) fall back to scalar CPU kernels and will see significantly lower throughput on beyond-VRAM checkpoints (`Hy4` / `DeepSeek`).
- **Apple Silicon Laptop**: **Apple M5 Pro 48 GB UMA** (macOS 26, Metal 4; benchmarked with `MTL_DEBUG_LAYER=0` and separately validated under `MTL_DEBUG_LAYER=1` with `0` warnings; macOS 14/15 runs via the MSL 3.1 compatibility path and was not separately benchmarked).

---

## 1. Real-World 4-Task Coding Agent Streaming

Measured end-to-end with out-of-the-box `loom-server` release binaries (with runtime CPUID AVX-512-BF16 dispatch on `x86_64` and runtime macOS 26+ Metal 4.0 detection on Apple Silicon) via `POST /v1/chat/completions` (`stream: true`, `temperature: 0`, `max_tokens: 2048`, `chat_template_kwargs: {"enable_thinking": false}` direct code output, with 1 short warmup request discarded before timing). Each model generates **8,192 output tokens** across 4 complete coding tasks (`2,048` tokens each): pelican-on-a-bicycle SVG illustration, thread-safe Python LRU+TTL cache with `unittest` suite, single-file dark-mode Web GPU telemetry dashboard, and zero-dependency Rust SPSC ring buffer with unit tests.

| Model | Platform | Precision & Built-In Drafter | Coding Agent Avg (`min–max`) | Peak Memory Footprint | L1 Hit / Avg Accept |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`Qwen4-35B-A3B-NVFP4`** | RTX 5090 32 GB | `BF16` Dense + `NVFP4` MoE + `FP8` KV (`DFlash2 K=7`) | **`550.4 tok/s`** (`463.4–713.5`) | `25.63 GiB` VRAM + `20.48 GiB` RAM | `100%` / `4.68` |
| **`Qwen4-35B-A3B-FP8`** *(57 GB)* | RTX 5090 32 GB | `BF16` Dense + `FP8` MoE + `FP8` KV (`DFlash2 K=7`) | **`324.5 tok/s`** (`276.8–413.4`) | `28.40 GiB` VRAM + `33.51 GiB` RAM | `94.9%` / `4.71` |
| **`Muse-Glimmer-1.5-30B-NVFP4`** *(30B dense)* | RTX 5090 32 GB | `NVFP4` Dense (SM120 W4A4 MLP + HW-CVT W4A16) + `BF16` SWA/NoPE KV (`DFlash2 K=15`) | **`311.7 tok/s`** (`220.6–472.1`) | `17.67 GiB` VRAM | `100%` / `4.84` |
| **`Qwen4-35B-A3B-NVFP4`** | Apple M5 Pro 48 GB | `BF16` Dense + `NVFP4` MoE + `FP8` KV (`DFlash2 K=7`, Metal 4) | **`111.1 tok/s`** (`86.8–144.6`) | `25.73 GiB` UMA | `100%` / `4.69` |
| **`Hy4.1-Flash-INT4`** *(official INT4, ~215 GB)* | RTX 5090 32 GB | `INT4-g128` W4A8 MoE + `FP8 B128×128` Dense + `BF16` Engram (`DFly2.1 K=7`) | **`77.4 tok/s`** (`69.6–97.5`) | `27.23 GiB` VRAM + `71.43 GiB` RAM + `118.02 GiB` NVMe | `73.4%` / `4.85` |
| **`Hy4-Flash-NVFP4`** *(220B)* | RTX 5090 32 GB | `NVFP4` MoE + `MXFP8` SWA/DSA + `MXFP4` Idx (`DFly2 K=5`) | **`61.9 tok/s`** (`56.5–67.5`) | `26.89 GiB` VRAM + `77.89 GiB` RAM | `70.5%` / `3.96` |
| **`Muse-Glimmer-1.5-30B-NVFP4`** *(30B dense)* | Apple M5 Pro 48 GB | `NVFP4` Dense + `BF16` SWA/NoPE KV (`DFlash2 K=15`, Metal 4 MPP) | **`38.0 tok/s`** (`25.3–61.2`) | `16.18 GiB` UMA | `100%` / `4.72` |
| **`DeepSeek-V4.1-Flash-1214`** *(748B)* | RTX 5090 32 GB | `MXFP4` MoE + `MXFP8` Engram + `890 B/tok` KV (`DSpark K=5`) | **`12.7 tok/s`** (`9.4–17.6`) | `27.33 GiB` VRAM + `79.11 GiB` RAM + NVMe | `59.9%` / `3.87` |

*Speculative gain & parity*: Compared against `K = 0` on the same 4-task suite (`179.8`, `151.8`, `80.2`, `43.8`, `40.2`, `36.1`, and `9.1 tok/s` respectively), built-in drafters deliver **`3.06×`** (`Qwen4-NVFP4` 5090), **`2.14×`** (`Qwen4-FP8` 5090), **`3.89×`** (`Muse-Glimmer-1.5` 5090), **`2.54×`** (`Qwen4-NVFP4` M5 Pro), **`1.92×`** (`Hy4.1-Flash-INT4` 5090), **`1.71×`** (`Hy4-Flash-NVFP4` 5090), and **`4.18×`** (`Muse-Glimmer-1.5` M5 Pro) speedups — plus **`2.20×`** on DeepSeek 748B `svg_pelican` (`17.6` vs `8.0 tok/s`). All speculative drafters pass `loom-verify --verify-spec-exact --check-logits` (`0-ULP` logprob parity on tested checkpoints; `Muse-Glimmer-1.5` also matches `128/128` tokens cross-platform between RTX 5090 and M5 Pro; `Hy4.1-Flash-INT4` verified `0-ULP` across greedy 256-tok coding/reasoning/Chinese prompts, sampled `temp=0.7/top_p=0.9`, batch-2 decode, and simulated 16 GB VRAM + 48 GB RAM 3-tier L3 paging).

### Per-Task Breakdown (`tok/s`, out-of-the-box `/v1/chat/completions` SSE)

| Task (`2,048` output tokens each) | 5090 Qwen4 NVFP4 | 5090 Qwen4 FP8 | 5090 Muse 30B | M5 Pro Qwen4 NVFP4 | 5090 Hy4.1 INT4 | 5090 Hy4 NVFP4 | M5 Pro Muse 30B | 5090 DeepSeek 748B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Pelican-on-bicycle SVG (`svg_pelican`) | `713.5` | `413.4` | `472.1` | `144.6` | **`97.5`** | `67.5` | `61.2` | `17.6` |
| 2. Python LRU+TTL cache & tests (`python_cache`) | `552.0` | `317.3` | `298.1` | `120.8` | **`71.8`** | `62.2` | `35.8` | `11.6` |
| 3. Single-file Web telemetry UI (`web_telemetry`) | `527.3` | `318.2` | `353.6` | `107.9` | **`76.3`** | `62.6` | `46.8` | `15.1` |
| 4. Rust SPSC ring buffer & tests (`rust_ringbuf`) | `463.4` | `276.8` | `220.6` | `86.8` | **`69.6`** | `56.5` | `25.3` | `9.4` |
| **Weighted Avg (8,192 tok)** / **Median TTFT** | **`550.4`** / `95.6 ms` | **`324.5`** / `220.2 ms` | **`311.7`** / `115.2 ms` | **`111.1`** / `138.6 ms` | **`77.4`** / `641.9 ms` | **`61.9`** / `697.2 ms` | **`38.0`** / `779.0 ms` | **`12.7`** / `11.7 s` |

\* Weighted average is computed as total decoded tokens divided by total unrounded decode seconds across all 4 tasks (for DeepSeek 748B: `8,188 / 646.53 s = 12.66 → 12.7 tok/s`; `rust_ringbuf` raw rate `9.3504 → 9.4 tok/s`).

- **Notes on throughput variance**: Speculative acceptance depends on output structure, and beyond-VRAM models (`Hy4` 220B, `DeepSeek` 748B) additionally depend on expert cache locality. Structured markup/UI/SVG code keeps hot experts warm and sustains higher throughput (e.g. `15.1–17.6 tok/s` on 748B, `353.6–472.1 tok/s` on Muse 30B 5090); abrupt topic switches across unrelated domains on a 510 GB checkpoint incur more L3 NVMe `O_DIRECT` demand reads.
- **`DFlash2` auto-discovery & fallback**: Place [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`0.75 GB`, `K = 7`) next to your Qwen4 directory, or [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (`1.74 GB`, `K = 15`) next to your Muse Glimmer 1.5 directory (or pass `--dflash2-dir`), to enable 5-layer `DFlash2` drafting with constant sliding-window KV. When absent or disabled (`LOOM_QWEN4_DFLASH2=0`), Qwen4 falls back to its built-in `MTP` head (`273.3 tok/s` single-prompt steady on RTX 5090, `76.3 tok/s` on M5 Pro, token-identical to `K=0`) and Muse Glimmer 1.5 runs native `K = 0` (`80.2 tok/s` on RTX 5090, `9.1 tok/s` sustained on M5 Pro).

---

## 2. Long-Context & Sustained-Run Measurements

Long-context support varies by model architecture: Qwen4 was tested up to **1M tokens**, Hy4-Flash-NVFP4 up to **525K**, and DeepSeek up to **64K**.

| Model & Platform | Prompt Context | Prefill Throughput | Decode Throughput (`avg` / `steady`) | Memory & Cleanup Observation | Needle Recall |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`Qwen4-35B-A3B-NVFP4`** (RTX 5090) | **`1,048,576`** (1M) | `2,454.1 tok/s` (`427.3 s`) | **`177.6`** / `228.2 tok/s` | `0.00 GiB` leak · `0.1 ms` background KV teardown tail | ✅ Verbatim |
| **`Qwen4-35B-A3B-NVFP4`** (M5 Pro 48 GB) | **`1,047,842`** (1M) | `513.9 tok/s` | **`6.43 tok/s`** *(at 200K: `90.8 tok/s`)* | `37.37 / 37.44 GiB` Metal working set, `0` OOM | ✅ Verbatim |
| **`Hy4-Flash-NVFP4`** 220B (RTX 5090) | **`65,536`** (64K) | `951.4 tok/s` (`68.9 s`) | **`41.8`** / `52.2 tok/s` | `28.00 GiB` VRAM, `-149 MiB` page cache | ✅ Verbatim |
| **`Hy4-Flash-NVFP4`** 220B (RTX 5090) | **`524,548`** (525K) | `535.0 tok/s` | **`38.7 tok/s`** (`96`-tok gen) | `+3.62 GiB` stepped KV (no 2× spike) | ✅ Verbatim |
| **`DeepSeek-V4.1-Flash-1214`** 748B (RTX 5090) | **`65,900`** (64K) | `43.1 tok/s` | **`2.0 tok/s`** | `28.84 GiB` VRAM (`890 B/tok` compressed KV) | ✅ Verbatim |

**DeepSeek-V4.1-Flash sustained soak & Direct I/O note** (RTX 5090, WSL2 Ubuntu):
- Across a `10,347+`-token sustained generation run with native C++20 Engram token-map lookup (`32.8 ms` map build, `2.56×` faster time-to-first-token vs cold uncached NVMe Engram lookups), throughput held at `9.1–15.3 tok/s` (peak `35.7 tok/s`), Linux `Cached` page-cache growth stayed at `+0.0 MiB` (`0 B` swap), and `713/713` speculative parity checks matched.
- **Why DeepSeek-V4.1-Flash throughput varies across workloads (`12.7` vs `15.1–17.6` vs `2.0 tok/s`)**: Because the 748B checkpoint (~510 GB) spans VRAM, host RAM, and NVMe:
  - *4-task coding agent suite (`12.7 tok/s` weighted avg, range `9.4–17.6`, `59.9%` L1 hit)*: SVG and Web UI tasks sustain `15.1–17.6 tok/s`, while switching to fresh languages (`python_cache`, `rust_ringbuf`) pulls additional experts from L3 NVMe `O_DIRECT`.
  - *Sustained single-session soak (`9.1–15.3 tok/s`, peak `35.7`)*: longer runs within a narrower topic keep more active experts warm in L1 VRAM + L2 pinned RAM.
  - *64K long context (`2.0 tok/s`)*: attention over 64K compressed KV plus host-to-GPU KV traffic and tighter L1 VRAM headroom shift the bottleneck to attention compute and memory/NVMe bandwidth.

---

## 3. Constrained Memory Budgets (Budget-Simulated)

> **Simulation Notice**: Every row in this section was measured by applying `--vram-budget` / `--ram-budget` (or an engine memory cap) on our **RTX 5090 32 GB** or **Apple M5 Pro 48 GB** testbeds. These runs verify memory-footprint bounds and paging behavior under tighter budgets, **not** native speed on physical 8–16 GB GPUs (e.g., RTX 5060) or physical 16 GB Macs, which have lower memory bandwidth and fewer PCIe lanes.

### 3.1 Constrained Discrete GPU Budgets (Simulated on RTX 5090 32 GB Host)

| Model | Simulated Cap | Precision & Mode | `K = 0` | Speculative (`avg` / `steady`) | Measured Peak Footprint | Spec Parity |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **`Qwen4-35B-A3B-NVFP4`** | **16 GB VRAM cap** | Native `BF16` + `NVFP4` (`MTP`) | `60.3 tok/s` | **`165.4`** / `167.3 tok/s` | `14.65 GiB` VRAM (`82.8%` L1 hit) | ✅ |
| **`Qwen4-35B-A3B-NVFP4`** | **16 GB VRAM cap** | Optional `FP8-G32` dense (`MTP`) | `78.0 tok/s` | **`140.9`** / `162.7 tok/s` | `14.65 GiB` VRAM (`84.9%` L1 hit) | ✅ |
| **`Qwen4-35B-A3B-NVFP4`** | **12 GB VRAM cap** | Optional `FP8-G32` dense (`MTP`) | `67.9 tok/s` | **`132.5`** / `148.8 tok/s` | `10.95 GiB` VRAM (`83.1%` L1 hit) | ✅ |
| **`Qwen4-35B-A3B-NVFP4`** | **8 GB VRAM cap** | Optional `FP8-G32` dense (`MTP`) | `67.8 tok/s` | **`101.8`** / `109.9 tok/s` | `7.35 GiB` VRAM (`64.2%` L1 hit) | ✅ |
| **`Hy4.1-Flash-INT4`** *(official INT4)* | **16 GB VRAM + 48 GB RAM cap** | Native `INT4-g128` W4A8 + L3 `O_DIRECT` (`DFly2.1 K=7`, 32-tok verify) | `9.05 tok/s` | **`45.6 tok/s`** *(avg)* | `15.51 GiB` VRAM + `43.23 GiB` RAM + NVMe | ✅ |
| **`Hy4-Flash-NVFP4`** (220B) | **16 GB VRAM + 64 GB RAM cap** | Native `NVFP4` + L3 `O_DIRECT` (`DFly2 K=5`) | — | **`44.2`** / `60.1 tok/s` | `13.93 GiB` VRAM + `43.19 GiB` RAM | ✅ |
| **`Hy4-Flash-NVFP4`** (220B) | **8 GB VRAM + 32 GB RAM cap** | Native `NVFP4` + L3 `O_DIRECT` (`DFly2 K=5`) | `7.2 tok/s` | **`29.0`** / `39.9 tok/s` | `7.62–7.98 GiB` VRAM + `28.85 GiB` RAM | ✅ |
| **`DeepSeek-V4.1-Flash-1214`** (748B) | **14.5 GB VRAM + 48 GB RAM cap** | Native `MXFP4/8` + 3-Tier Prewarm (`DSpark K=5`) | `2.55 tok/s` | **`6.95`** / `7.64 tok/s` | `14.09 GiB` VRAM + `44.46 GiB` RAM | ✅ |

### 3.2 Constrained Apple Silicon Budget (10 GiB Cap Simulated on M5 Pro 48 GB)

Measured on Apple M5 Pro 48 GB with the engine memory cap set to `10 GiB` (simulating a `16 GB` Mac headroom envelope) using 2-tier UMA ↔ NVMe (`F_NOCACHE`, `0` swap):

| Simulated Cap & Precision | `K = 0` 3-Prompt Avg | Speculative Avg (`steady` / `peak`) | Peak Physical Memory | NVMe `F_NOCACHE` & Prefetch Stats | Spec Parity |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **10 GiB cap · Native `BF16` + `NVFP4`** (`MTP`) | `27.2 tok/s` | **`49.4 tok/s`** (`50.5` / `58.0`) | **`9.74 GiB`** (`0` swap) | `72.2%` RAM hit · `43.8%` 1-layer-ahead · `13.5 GB/s` NVMe | ✅ `36/36` |
| **10 GiB cap · `FP8-G32` dense + `NVFP4`** (`MTP`) | `34.1 tok/s` | **`66.4 tok/s`** (`68.4` / `82.7`) | **`9.77 GiB`** (`0` swap) | `80.9%` RAM hit · `35.2%` 1-layer-ahead · `12.3 GB/s` NVMe | ✅ `36/36` |

---

## 4. Reproducing HTTP Throughput & Speculative Parity

```bash
# 1. Start the server (auto-discovers sibling ../Qwen4-35B-A3B-Dflash2):
./bin/loom-server /path/to/Qwen4-35B-A3B-NVFP4 --port 8080

# 2. Measure streaming decode via /v1/chat/completions (Section 1 uses direct code output, temperature=0, max_tokens=2048, stream=true):
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Write a complete, production-ready Python 3.11 thread-safe LRU + TTL cache module with typing generics, hit/miss statistics, background expiration cleanup, and a comprehensive unittest suite."}],"temperature":0,"max_tokens":2048,"stream":true,"chat_template_kwargs":{"enable_thinking":false},"stream_options":{"include_usage":true}}'

# 3. Verify token-level speculative parity (K>0 vs K=0):
./bin/loom-verify --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --draft-k 7 --steps 64 --verify-spec-exact
./bin/loom-verify --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 --draft-k 15 --steps 128 --verify-spec-exact --check-logits
./scripts/bench.sh /path/to/Hy4.1-flash-INT4 --steps 128 --verify-spec-exact -- --check-logits
./scripts/bench.sh /path/to/Hy4-flash-NVFP4 --vram-budget 16 --ram-budget 64 --steps 48 --verify-spec-exact
./scripts/bench.sh /path/to/DeepSeek-V4.1-Flash-1214 --steps 48 --verify-spec-exact
```
