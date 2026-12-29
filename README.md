<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-hero.svg" />
  <img src="assets/loom-hero.svg" alt="LoomInfer" width="333" />
</picture>

<p><strong>High-speed inference engine for running frontier MoE LLMs beyond GPU memory on consumer hardware.</strong></p>

<p>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Install-Prebuilt_Package-059669?style=flat-square&labelColor=0F172A" alt="Prebuilt Package" /></a>
  <img src="https://img.shields.io/badge/Runtime-Rust_+_C++20_·_No_Python_Runtime-0284C7?style=flat-square&labelColor=0F172A" alt="Rust + C++20 No Python Runtime" />
  <img src="https://img.shields.io/badge/Backends-CUDA_SM120_·_Metal_4-059669?style=flat-square&labelColor=0F172A" alt="CUDA SM120 and Metal 4" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A" alt="Apache-2.0 License" /></a>
</p>

<p>
  <strong>English</strong> | <a href="README_zh.md">简体中文</a> &nbsp;·&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#supported-models"><strong>Models</strong></a> ·
  <a href="#benchmarks"><strong>Benchmarks</strong></a> ·
  <a href="#shuttlepaging-architecture"><strong>Architecture</strong></a> ·
  <a href="#coding-agents"><strong>Agents</strong></a> ·
  <a href="#documentation"><strong>Docs</strong></a>
</p>

</div>

---

**LoomInfer** is a Rust and C++20 inference engine (with zero Python runtime dependency) built to run large mixture-of-experts (MoE) models locally—even when checkpoints far exceed GPU memory.

- **Up to 748B MoE & 30B Dense on Consumer Hardware** — Runs **DeepSeek-V4.1-Flash (748B, 48–128 GB RAM + NVMe)**, **Hy4.1-Flash-INT4 (110–128 GB RAM + NVMe)**, **Hy4-Flash-NVFP4 (220B, 32–128 GB RAM + NVMe)**, **Qwen4-35B**, and **Muse Glimmer 1.5 (30B dense)** directly from unmodified safetensors (zero conversion), with built-in speculative decoding.
- **3-Tier Memory Paging (`ShuttlePaging`)** — Streams MoE experts, KV cache, and large lookup tables across VRAM, RAM, and NVMe (or Apple UMA + NVMe).
- **Long Context (Qwen4 up to 1M Tokens)** — Tested to **1,048,576 tokens** on Qwen4 (525K on Hy4-Flash-NVFP4, 64K on DeepSeek); Direct I/O (`O_DIRECT` / `F_NOCACHE`) avoids OS page-cache bloat while streaming weights.
- **Custom CUDA SM120 & Metal 4 Kernels** — Hand-tuned Blackwell Tensor Core kernels (with CUDA Graphs) and zero-copy Metal 4 shaders behind a pure-C11 ABI.
- **Prebuilt Agent Server** — Relocatable Rust server exposing compatible OpenAI (`Chat`, `Responses`) and Anthropic (`Messages`) endpoints with tool calling and JSON Schema decoding.

---

## Quickstart

```bash
# 1. Install prebuilt package (macOS Apple Silicon / Linux & WSL2 x86_64)
curl -fsSL https://raw.githubusercontent.com/xiaomin-D/LoomInfer/main/scripts/install.sh | bash

# 2. Verify installation without downloading weights (check /health in another terminal)
cd ~/.local/loominfer
./bin/loom-server --dummy-weights --port 8080

# 3. Stop the dummy server (Ctrl-C), then serve a local checkpoint on the same port
./bin/loom-server ~/models/Qwen4-35B-A3B-NVFP4 --port 8080

# 4. Send a chat request (in another terminal)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

For an always-on server, add [`--idle-timeout-secs 300`](docs/CLI_AND_API.md#keep-the-http-server-running-between-sessions) to unload the model after five idle minutes. The next inference request waits for it to reload. Graceful shutdown waits for any in-flight cold reload to finish.

Relocatable tarballs (`bin/loom-server` + bundled shared libraries) are also published on [GitHub Releases](https://github.com/xiaomin-D/LoomInfer/releases). See the [First Request Guide](docs/FIRST_REQUEST.md) for health checks and troubleshooting.

---

## Supported Models

| Model | Disk | Tested Hardware & Budgets | Checkpoint Source & License | Download |
| :--- | :---: | :--- | :--- | :---: |
| **`Qwen4-35B-A3B-NVFP4`** | ~44 GB* | RTX 5090 (32 GB; 8–16 GB sim.) · M5 Pro (48 GB; 10 GiB cap ≈ 16 GB Mac) | Community NVFP4 (`RadixArk`, Apache-2.0) | [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) |
| **`Qwen4-35B-A3B-Dflash2`** *(opt.)* | ~0.75 GB | +0.3–0.6 GB GPU (auto-detected sibling dir) | Community drafter (`RadixArk`, Apache-2.0) | [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **`Qwen4-35B-A3B-FP8`** | ~57 GB* | RTX 5090 (32 GB) + 64 GB RAM | Official (`Qwen`, Apache-2.0) | [HF](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [ModelScope](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) |
| **`Muse-Glimmer-1.5-30B-NVFP4`** *(30B dense)* | ~16.2 GB* | RTX 5090 (32 GB) · M5 Pro (48 GB) | Official (`meta-models`, Apache-2.0) | [HF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) |
| **`Muse-Glimmer-1.5-30B-NVFP4-assistant`** *(opt.)* | ~1.7 GB | +1.6 GiB GPU (auto-detected sibling dir) | Official drafter (`meta-models`, Apache-2.0) | [HF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) |
| **`Hy4.1-Flash-INT4`** *(official INT4)* | ~215 GB | RTX 5090 (32 GB; 16 GB VRAM + 48 GB RAM sim.) + 110–128 GB RAM + NVMe | Official (`Tencent-Hunyuan`, Tencent Hy License) | [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) |
| **`Hy4-Flash-NVFP4`** *(220B)* | ~145 GB | RTX 5090 (32 GB; 8–16 GB sim.) + 32–128 GB RAM + NVMe | Community ModelOpt (`atakans`, Tencent Hy 1.0) | [HF](https://huggingface.co/atakans/Hy4-flash-NVFP4) |
| **`DeepSeek-V4.1-Flash`** *(748B)* | ~510 GB | RTX 5090 (32 GB; 14.5 GB sim.) + 48–128 GB RAM + NVMe | Official (`deepseek-ai`, MIT) | [HF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) |

\* Qwen4 checkpoints include unmodified BF16 vision-tower weights (`~0.83 GiB`, loaded in Host RAM with `0 B` permanent GPU VRAM for native multimodal image inputs on both CUDA and Apple Metal 4; skipped when `LOOM_QWEN4_VISION=0`), plus BF16 dense layers and FP8 per-layer embeddings (~19.5 GiB). Muse Glimmer 1.5 checkpoints include vision-tower weights that are always skipped (multimodal image input is not currently supported). Weights are distributed separately under their own licenses.

`8–16 GB` GPU and `10 GiB cap (≈ 16 GB Mac)` tiers are **budget-simulated on RTX 5090 (32 GB) / M5 Pro (48 GB)** via memory caps; native lower-bandwidth hardware will see different throughput. On Apple Silicon, **macOS 26+** uses **Metal 4** automatically at runtime while **macOS 14 / 15** uses the **MSL 3.1** compatibility path (not separately benchmarked; supports Qwen4 NVFP4 and Muse Glimmer 1.5 NVFP4 + optional DFlash2). Hy4 and DeepSeek require Linux / WSL2 with CUDA 12.8+; their CPU-assisted MoE fast path requires **AVX-512-BF16** (AMD Zen 4/5, Intel Xeon Sapphire Rapids+), while CPUs without AVX-512-BF16 (e.g. Intel desktop Raptor Lake / Arrow Lake) fall back to scalar CPU compute with lower beyond-VRAM throughput.

---

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-benchmarks.svg" />
  <img src="assets/loom-benchmarks.svg" alt="LoomInfer Single-Node Benchmarks" width="100%" />
</picture>
</div>

Bars show out-of-the-box `POST /v1/chat/completions` streaming decode averages across **4 full coding agent tasks × 2,048 tokens** (`8,192` output tokens per model, direct code output, `temperature = 0`: pelican-on-bicycle SVG, Python LRU+TTL cache & tests, single-file Web telemetry UI, and Rust SPSC ring buffer & tests).

- **Per-task streaming range**: RTX 5090 `463.4–713.5 tok/s` (Qwen4 NVFP4), `276.8–413.4` (Qwen4 FP8), `220.6–472.1` (Muse Glimmer 1.5 30B), `69.6–97.5` (Hy4.1-Flash-INT4, avg `77.4 tok/s`), `56.5–67.5` (Hy4-Flash-NVFP4 220B), `9.4–17.6 tok/s` (DeepSeek 748B); Apple M5 Pro `86.8–144.6 tok/s` (Qwen4 NVFP4), `25.3–61.2 tok/s` (Muse Glimmer 1.5 30B).
- Full per-task breakdown, long-context runs, and budget-simulated tables live in [Benchmarks](docs/BENCHMARKS.md) and [Precision](docs/PRECISION.md).

---

## ShuttlePaging Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-shuttle-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-shuttle.svg" />
  <img src="assets/loom-shuttle.svg" alt="LoomInfer ShuttlePaging Memory Architecture" width="100%" />
</picture>
</div>

For tiered models (Hy4 and DeepSeek), LoomInfer probes VRAM D2D, PCIe H2D, system RAM, and NVMe Direct I/O bandwidth at startup, placing hot experts, KV cache, and lookup tables across VRAM, pinned RAM, and NVMe with zero-copy prefetching and a pure-C11 ABI boundary — see [Architecture](docs/ARCHITECTURE.md) and [Request Flow](docs/REQUEST_FLOW.md).

---

## Coding Agents

```bash
# Claude Code (Anthropic Messages API)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=loom claude

# Codex CLI & Pi (OpenAI Responses / Chat API)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom codex
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom pi
```

---

## Build from Source

Requires CMake 3.24+, Ninja, C++20, Rust 1.85+ (for Linux CUDA builds, also CUDA 12.8+ and CUTLASS `v4.0.0` at `kernels/third_party/cutlass`). Helper test and smoke scripts additionally require `python3`.

```bash
make doctor && make build && make serve-dummy
```

## Documentation

- **[Documentation Hub](docs/README.md)** — Overview and starting points
- **[Architecture](docs/ARCHITECTURE.md) & [Request Flow](docs/REQUEST_FLOW.md)** — `ShuttlePaging`, C11 ABI, and execution pipeline
- **[CLI & API Reference](docs/CLI_AND_API.md) & [Config Example](loom.toml.example)** — Flags, endpoints, and `loom.toml`
- **[Benchmarks](docs/BENCHMARKS.md), [Precision](docs/PRECISION.md) & [Tuning](docs/TUNING.md)** — Measurements, consistency rules, and configuration reference
- **[Contributing](CONTRIBUTING.md)** — Development workflow, quality gates, and PR checklist

## License

Apache License 2.0 — see [LICENSE](LICENSE).
