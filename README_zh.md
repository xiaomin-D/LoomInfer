<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-hero.svg" />
  <img src="assets/loom-hero.svg" alt="LoomInfer" width="333" />
</picture>

<p><strong>面向消费级硬件的高速推理引擎，突破显存上限本地运行前沿 MoE 大模型。</strong></p>

<p>
  <a href="#快速上手"><img src="https://img.shields.io/badge/安装-预构建压缩包-059669?style=flat-square&labelColor=0F172A" alt="预构建压缩包" /></a>
  <img src="https://img.shields.io/badge/运行时-Rust_+_C++20_·_无_Python_运行时-0284C7?style=flat-square&labelColor=0F172A" alt="Rust + C++20 无 Python 运行时" />
  <img src="https://img.shields.io/badge/后端-CUDA_SM120_·_Metal_4-059669?style=flat-square&labelColor=0F172A" alt="CUDA SM120 与 Metal 4" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/协议-Apache--2.0-475569?style=flat-square&labelColor=0F172A" alt="Apache-2.0 协议" /></a>
</p>

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong> &nbsp;·&nbsp;
  <a href="#快速上手"><strong>快速上手</strong></a> ·
  <a href="#支持模型"><strong>支持模型</strong></a> ·
  <a href="#实测速度"><strong>实测速度</strong></a> ·
  <a href="#架构设计"><strong>架构</strong></a> ·
  <a href="#接入编程工具"><strong>接入工具</strong></a> ·
  <a href="#文档目录"><strong>文档</strong></a>
</p>

</div>

---

**LoomInfer** 是使用 Rust 与 C++20 构建的本地推理引擎（运行时无 Python 依赖），专为在消费级显卡与 Apple Silicon 上运行超大混合专家（MoE）模型而设计。

- **消费级硬件直跑 30B 稠密至 748B MoE** — 消费级单卡搭配 **48–128 GB 内存与 NVMe** 即可免转换直跑 **DeepSeek-V4.1-Flash（748B）**，搭配 **110–128 GB 内存与 NVMe** 可运行 **Hy4.1-Flash-INT4**，搭配 **32–128 GB 内存与 NVMe** 可运行 **Hy4-Flash-NVFP4（220B）**，另支持 **Qwen4-35B** 与 **Muse Glimmer 1.5（30B 稠密）** 等未改动 safetensors 权重，内置投机解码加速。
- **三级异构内存调度（`ShuttlePaging`）** — 在显存、内存与 NVMe（或 Apple 统一内存与 NVMe）间动态编排专家权重、KV Cache 与查找表。
- **长上下文支持（Qwen4 最高 1M Tokens）** — Qwen4 已测至 **1,048,576 tokens**（Hy4-Flash-NVFP4 测至 525K、DeepSeek 测至 64K）；直读 I/O（`O_DIRECT` / `F_NOCACHE`）避免大权重流式加载挤占系统页缓存。
- **手写 CUDA SM120 与 Metal 4 算子** — 定制 Blackwell Tensor Core 算子（含 CUDA Graph）与 Apple 零拷贝着色器，纯 C11 接口隔离。
- **开箱即用 Agent 服务** — 可整体搬移的预构建 Rust 服务，提供兼容 OpenAI（`Chat` / `Responses`）与 Anthropic（`Messages`）的接口，支持工具调用与 JSON Schema 约束解码。

---

## 快速上手

```bash
# 1. 一键安装预构建包（macOS Apple Silicon / Linux & WSL2 x86_64）
curl -fsSL https://raw.githubusercontent.com/xiaomin-D/LoomInfer/main/scripts/install.sh | bash

# 2. 零权重验活（另开终端请求 /health 确认启动成功，无需先下载模型）
cd ~/.local/loominfer
./bin/loom-server --dummy-weights --port 8080

# 3. 按 Ctrl-C 停掉测试服务后，再加载本地模型权重启动
./bin/loom-server ~/models/Qwen4-35B-A3B-NVFP4 --port 8080

# 4. 另开终端发送请求
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"你好！"}],"max_tokens":128}'
```

想让服务常驻，可在启动命令末尾加上 [`--idle-timeout-secs 300`](docs/CLI_AND_API.md#keep-the-http-server-running-between-sessions)。空闲 5 分钟后自动卸载模型，下次推理请求会等待模型重新加载。优雅关闭时，会等待正在进行的冷加载完成后再退出。

也可直接从 [GitHub Releases](https://github.com/xiaomin-D/LoomInfer/releases) 下载对应平台压缩包（内含 `bin/loom-server` 与随附动态库）解压即用。健康检查与排错见 [首次请求指南](docs/FIRST_REQUEST.md)。

---

## 支持模型

| 模型 | 磁盘体积 | 已测硬件与内存预算 | 权重来源与协议 | 下载 |
| :--- | :---: | :--- | :--- | :---: |
| **`Qwen4-35B-A3B-NVFP4`** | ~44 GB* | RTX 5090（32 GB；8–16 GB 限额模拟）· M5 Pro（48 GB；10 GiB 限额 ≈ 16 GB Mac） | 社区量化（`RadixArk`，Apache-2.0） | [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) |
| **`Qwen4-35B-A3B-Dflash2`** *(可选)* | ~0.75 GB | +0.3–0.6 GB 显存（同级目录自动发现） | 社区草稿模型（`RadixArk`，Apache-2.0） | [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **`Qwen4-35B-A3B-FP8`** | ~57 GB* | RTX 5090（32 GB）+ 64 GB 内存 | 官方（`Qwen`，Apache-2.0） | [HF](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [ModelScope](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) |
| **`Muse-Glimmer-1.5-30B-NVFP4`** *(30B 稠密)* | ~16.2 GB* | RTX 5090（32 GB）· M5 Pro（48 GB） | 官方（`meta-models`，Apache-2.0） | [HF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) |
| **`Muse-Glimmer-1.5-30B-NVFP4-assistant`** *(可选)* | ~1.7 GB | +1.6 GiB 显存（同级目录自动发现） | 官方草稿模型（`meta-models`，Apache-2.0） | [HF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) |
| **`Hy4.1-Flash-INT4`** *(官方 INT4)* | ~215 GB | RTX 5090（32 GB；16 GB 显存 + 48 GB 内存模拟）+ 110–128 GB 内存 + NVMe | 官方（`Tencent-Hunyuan`，Tencent Hy License） | [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) |
| **`Hy4-Flash-NVFP4`** *(220B)* | ~145 GB | RTX 5090（32 GB；8–16 GB 模拟）+ 32–128 GB 内存 + NVMe | 社区 ModelOpt 量化（`atakans`，Tencent Hy 1.0） | [HF](https://huggingface.co/atakans/Hy4-flash-NVFP4) |
| **`DeepSeek-V4.1-Flash`** *(748B)* | ~510 GB | RTX 5090（32 GB；14.5 GB 模拟）+ 48–128 GB 内存 + NVMe | 官方（`deepseek-ai`，MIT） | [HF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) |

\* Qwen4 权重包含未裁剪的 BF16 视觉编码器权重（约 0.83 GiB，常驻主机内存、`0 B` 永久显存，已在 CUDA 与 Apple Metal 4 双端原生支持多模态图像输入；设置 `LOOM_QWEN4_VISION=0` 可关闭），另包含 BF16 稠密层与 FP8 逐层嵌入（PLE，约 19.5 GiB）。Muse Glimmer 1.5 权重中的视觉编码器当前始终跳过，暂不支持多模态图像输入。各权重文件单独分发并适用各自开源协议。

表中 `8–16 GB` 显卡与 `10 GiB 限额（≈ 16 GB Mac）` 数据均是在 **RTX 5090（32 GB）/ M5 Pro（48 GB）上通过预算上限模拟测得**，并非低带宽实体卡/16 GB 实机结果。macOS 端在 **macOS 26+** 运行时自动启用 **Metal 4**，在 **macOS 14 / 15** 自动回退 **MSL 3.1** 兼容路径（未单独测速；支持 Qwen4 NVFP4 与 Muse Glimmer 1.5 NVFP4 + 可选 DFlash2）。Hy4 与 DeepSeek 需 Linux / WSL2 + CUDA 12.8+；其 CPU 协同专家计算的快速路径需要 **AVX-512-BF16**（AMD Zen 4/5、Intel Xeon Sapphire Rapids+），不含该指令集的 CPU（如 Intel 桌面级 Raptor Lake / Arrow Lake）会回退标量路径，超显存模型实测速度会明显更低。

---

## 实测速度

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-benchmarks.svg" />
  <img src="assets/loom-benchmarks.svg" alt="LoomInfer 单机实测速度基准" width="100%" />
</picture>
</div>

柱状图为开箱默认配置下通过 `POST /v1/chat/completions` 流式 SSE 实测的 **4 项完整 Coding Agent 代码生成均值**（每题 `2,048 tokens`，每模型实测输出 `8,192 tokens`，直出代码 `enable_thinking=false`、`temperature = 0`，包含鹈鹕骑车 SVG、Python LRU+TTL 缓存与单测、单文件前端遥测看板、Rust 无锁环形缓冲与单测）。

- **单项任务实测速率区间**：RTX 5090 上 Qwen4 NVFP4 `463.4–713.5 tok/s`、Qwen4 FP8 `276.8–413.4`、Muse Glimmer 1.5 30B `220.6–472.1`、Hy4.1-Flash-INT4 `69.6–97.5`（均值 `77.4 tok/s`）、Hy4-Flash-NVFP4 220B `56.5–67.5`、DeepSeek 748B `9.4–17.6 tok/s`；M5 Pro 上 Qwen4 NVFP4 `86.8–144.6 tok/s`、Muse Glimmer 1.5 30B `25.3–61.2 tok/s`。
- 完整分题明细、长上下文实测、预算模拟数据与一致性说明见 [完整基准](docs/BENCHMARKS.md) 与 [精度说明](docs/PRECISION.md)。

---

## 架构设计

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/loom-shuttle-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/loom-shuttle.svg" />
  <img src="assets/loom-shuttle.svg" alt="LoomInfer ShuttlePaging 异构内存架构" width="100%" />
</picture>
</div>

针对分层卸载模型（Hy4 与 DeepSeek），引擎启动时自动探测显存 D2D、PCIe H2D、主机内存与 NVMe 直读带宽，在显存、锁页内存与 NVMe 之间动态编排热点专家、KV Cache 与查表层，并通过纯 C11 ABI 边界隔离 Rust 服务层与 C++20 算子内核 —— 详见 [架构设计](docs/ARCHITECTURE.md) 与 [请求生命周期](docs/REQUEST_FLOW.md)。

---

## 接入编程工具

```bash
# Claude Code（Anthropic Messages API）
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=loom claude

# Codex CLI 与 Pi（OpenAI Responses / Chat API）
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom codex
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom pi
```

---

## 源码构建

需要 CMake 3.24+、Ninja、C++20、Rust 1.85+（Linux CUDA 构建另需 CUDA 12.8+ 与位于 `kernels/third_party/cutlass` 的 CUTLASS `v4.0.0`）；测试与接口自检脚本额外需要 `python3`。

```bash
make doctor && make build && make serve-dummy
```

## 文档目录

- **[文档总览](docs/README.md)** — 快速导航与入门路径
- **[架构设计](docs/ARCHITECTURE.md) 与 [请求生命周期](docs/REQUEST_FLOW.md)** — `ShuttlePaging`、C11 边界与执行管线
- **[CLI 与 API 参考](docs/CLI_AND_API.md) 与 [配置样例](loom.toml.example)** — 启动参数、接口协议与 `loom.toml`
- **[完整基准](docs/BENCHMARKS.md)、[精度说明](docs/PRECISION.md) 与 [配置调优](docs/TUNING.md)** — 实测数据、一致性规则与配置参考
- **[贡献指南](CONTRIBUTING.md)** — 开发流程、质量门禁与 PR 检查项

## 开源协议

本项目基于 Apache License 2.0 开源，详见 [LICENSE](LICENSE)。
