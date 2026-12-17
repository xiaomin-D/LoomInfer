# LoomInfer documentation

![Abstract woven computation across memory tiers](../assets/loom-cover.png)

Run a model locally, connect a client, and understand how work moves through the runtime.

## Choose a starting point

| I want to… | Start here |
| :--- | :--- |
| Run a model or build from source | [Project quickstart](../README.md#quickstart) |
| Configure the server and connect an API client | [CLI and API reference](CLI_AND_API.md) |
| Understand the repository and hardware boundaries | [Architecture](ARCHITECTURE.md) |
| Follow one request through the system | [Request lifecycle](REQUEST_FLOW.md) |
| Check native precision and speculative parity | [Precision and verification](PRECISION.md) |
| Read measurements and reproduce a benchmark | [Benchmarks](BENCHMARKS.md) |
| Contribute a change | [Contribution guide](../CONTRIBUTING.md) |

## The system at a glance

![Shared Rust and C++ layers with C11 boundaries and specialized compute backends](../assets/loom-architecture.svg)

`server/` owns the API, tokenizer, scheduling, and FFI wrapper. `runtime/` owns model execution and sequence state. `kernels/` contains the hardware implementations and can be built independently.

The runtime uses the same placement policy across discrete GPUs and Apple Silicon. A discrete GPU has separate VRAM and host RAM; Apple Silicon exposes a shared memory pool. Both can read cold data from NVMe. See [the memory layout](ARCHITECTURE.md#2-core-system-pillar-shuttlepaging).

## Read benchmark results in context

Compare the same model, precision, prompt, generation length, speculative settings, memory budget, and warm state. Throughput depends on those choices. The [benchmark reference](BENCHMARKS.md) contains the reported conditions and reproduction commands; the diagrams here make no performance claims.
