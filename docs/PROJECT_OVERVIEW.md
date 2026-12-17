# LoomInfer

**Local inference, beyond GPU memory.**

**让本地推理，不止于显存。**

LoomInfer is a local inference engine that coordinates GPU memory, system RAM,
and NVMe storage for supported mixture-of-experts models. It loads supported
safetensors checkpoints without conversion and exposes HTTP APIs for applications.
The inference runtime uses Rust and C++ with CUDA and Metal backends, without Python.

LoomInfer 是一个本地推理引擎，通过协调显存、系统内存与 NVMe 存储运行支持的
混合专家模型。它直接加载支持的 safetensors 检查点，并向应用提供 HTTP API。
推理运行时使用 Rust、C++、CUDA 与 Metal，无需 Python。

## What to explore

- **Memory tiering:** ShuttlePaging places data across GPU memory, RAM, and NVMe
  on discrete GPU hosts. Apple Silicon uses unified memory and NVMe.
- **Native loading:** Start with a supported checkpoint and its original tensor
  formats. See the [precision guide](PRECISION.md) for defaults and optional modes.
- **Application integration:** Chat Completions, Responses, and Messages endpoints
  provide integration paths. Check the [API reference](CLI_AND_API.md) for supported
  fields and behavior.
- **Inspectable results:** Benchmark and parity tools help check a configuration
  on your own machine. Published measurements include hardware and memory conditions.

## Choose a starting point

| Platform | Starting path |
| --- | --- |
| Linux / WSL2 with an SM120 NVIDIA GPU | Qwen4, Hy4, or DeepSeek; check checkpoint size and host memory requirements first. |
| macOS on Apple Silicon | Qwen4 NVFP4 with the Metal backend. |
| CPU-only build | Synthetic service checks and development; GPU benchmark results do not describe this mode. |

The full [model table](../README.md), [first-request guide](FIRST_REQUEST.md), and
[architecture guide](ARCHITECTURE.md) cover setup and design.

## A short introduction to share

> LoomInfer brings GPU memory, RAM, and NVMe together for local MoE inference.
> Load supported safetensors checkpoints directly and serve applications over HTTP,
> with CUDA and Apple Silicon Metal backends. Start with one API request, then inspect
> memory use, throughput, and speculative decoding parity on your hardware.

> LoomInfer 让显存、内存和 NVMe 协同承担本地 MoE 推理：直接加载支持的
> safetensors 权重，通过 HTTP 接入应用，提供 CUDA 与 Apple Silicon Metal 后端。
> 从第一条 API 请求开始，再检查自己机器上的内存占用、吞吐与投机解码一致性。

## Reading performance claims

The [benchmark tables](BENCHMARKS.md) describe specific configurations, not universal
speed guarantees. Memory-budget simulations on one host are not measurements on
different physical GPUs. Short decode, sustained generation, and long-context
prefill are distinct workloads. A passing speculative parity check applies to the
tested configuration and input; it is not a general model-quality score.

基准数字应与模型、精度、硬件、上下文长度、预热和草稿配置一起阅读。
预算限制实验不等于对应容量设备的实机结果，短测峰值不等于持续吞吐。
投机一致性检查说明指定输入与配置下的结果，不代表模型能力评分。

Model weights are distributed separately and retain their own license terms.
The engine's license is available in [LICENSE](../LICENSE).
