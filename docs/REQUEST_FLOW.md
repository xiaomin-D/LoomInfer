# Request lifecycle

[Documentation](README.md) · [Architecture](ARCHITECTURE.md) · [CLI and API](CLI_AND_API.md) · [Precision](PRECISION.md)

![A request passes through tokenization, scheduling, the C11 ABI, execution, verification, sequence commit, and streaming](../assets/loom-request-flow.svg)

## From HTTP to a model step

The API parses the request and the tokenizer produces input tokens. The scheduler selects prefill and decode work for a step. The FFI wrapper passes that batch through `runtime/include/loom.h` to the shared C++ runtime. Model implementations call the device and CPU interfaces in `kernels/include/`.

Prefill consumes input chunks. Decode produces the next token or, when speculative decoding is enabled, proposes and verifies candidate tokens. The target model determines which candidates can be committed. Rejected draft state is rolled back before the accepted result is published.

## Completion belongs to each sequence

A batch may have completed sequences before another sequence fails. The output counts distinguish completed work from work that has not committed. Callers must preserve completed results rather than replaying the entire batch.

A failure after irreversible state mutation can poison a sequence. That sequence must be aborted and released; it must not be retried or saved as a reusable prefix. The API worker handles the resulting output and failure status before sending the HTTP or SSE response.

## Where to look

| Responsibility | Component |
| :--- | :--- |
| HTTP parsing, response formatting, and streaming | `server/api/` |
| Tokenization and structured output constraints | `server/tokenizer/` |
| Selecting work for each step | `server/scheduler/` |
| Rust bindings and output handling | `server/ffi/` |
| C entry points | `runtime/c_api.cpp` and `runtime/include/loom.h` |
| Model execution and speculative state | `runtime/models/` and `runtime/speculative/` |
| Hardware operations | `kernels/include/` and `kernels/csrc/` |

For endpoint examples, use the [API reference](CLI_AND_API.md). For token parity checks, use the [precision guide](PRECISION.md).
