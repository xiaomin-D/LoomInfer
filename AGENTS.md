# LoomInfer — Coding Agent Guide

Agent-focused quick reference for working in **LoomInfer**. For full architectural invariants, PR checklist, and licensing terms, read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## Codebase Map

| Directory | Responsibility | Boundary Rule |
| :--- | :--- | :--- |
| `runtime/` | Shared C++20 core (`c_api.cpp`, `include/loom.h`, `models/`, `vision/`, `memory/shuttle/`, `memory/pal_posix.cpp`, `loader/`, `speculative/`) | No OS `#ifdef` outside `pal_posix.cpp`; no CUDA/CUTLASS/Metal/ObjC headers anywhere |
| `kernels/` | Hardware backends behind pure-C11 `include/loom_device_ops.h`, optional model extension tables (`loom_ext_{hy4,dsv41,qwen4}.h`), and `loom_cpu_ops.h` (`csrc/{attention,gemm,moe,elementwise,qwen4,hy4,dsv41}/`, `csrc/metal/`, `csrc/cpu/`) | Standalone-buildable (`cmake -S kernels`); never mix CUDA and Metal in one file; keep `csrc/cpu/cuda_ops_stub.cpp` in sync with core Layer 1/2 symbols |
| `server/` | Rust control plane (`common/`, `tokenizer/`, `scheduler/`, `ffi/`, `api/`) built on `axum`, `tokio`, `serde`, `clap`, `tracing`, and `image` | No `.unwrap()` / `.expect()` / `env::set_var` outside `#[cfg(test)]`; native BPE & JSON-Schema DFA |
| `tools/` | Standalone CLI utilities (`tools/loom-verify/main.cpp`), always built independently of `LOOM_BUILD_TESTS` | Links only `libloom_runner` via `runtime/include/loom.h` |
| `tests/` | C++ / Metal / CUDA CTests (`unit` and `gpu` labels) and Python regression suites | `test_readme_quickstart.py` validates fenced `./bin/loom-server` commands in READMEs |
| `scripts/` | Build, doctor, serve, bench, API smoke (`smoke_api.sh`), static/cubin audit (`perf_lint.py`), install & release packaging | `perf_lint.py` enforces `docs/TUNING.md` parity with `TuningConfig::registry()` |

---

## Agent Editing Rules

1. **Query hardware traits via the C11 ABI**, never platform macros: use `loom_device_is_unified_memory()`, `loom_device_backend_kind()`, and `loom_device_nvfp4_scales_are_linear()`.
2. **Keep hot code flat and modular**: split model work by responsibility (`*_init`, `*_seq`, `*_attention`, `*_moe`, `*_spec`, `*_forward`); separate mechanical moves from logic or kernel changes.
3. **Preserve reference paths**: never delete BF16 KV or FP32 reference fallbacks when adding quantized or speculative fast paths.
4. **Config & env hygiene**: register new runtime knobs in `runtime/runtime/tuning_config.cpp` and document them in the matching tier of [docs/TUNING.md](docs/TUNING.md) (`perf_lint.py` blocks drift).
5. **Repo cleanliness**: never commit `build*`, `target/`, `dist/`, `.DS_Store`, `._*`, credentials, or local machine paths; verify all relative Markdown links before finishing.

---

## Verification Loop

```bash
./scripts/doctor.sh                                     # Check toolchain & backend
make pre-push                                           # Full gate: C11, perf_lint, clippy, CTest, Rust, scripts, standalone kernels
./scripts/smoke_api.sh                                  # Live 8/8 HTTP/SSE API compliance check (uses python3)
./scripts/bench.sh <MODEL_DIR> --verify-spec-exact      # Real-weight speculative parity (after model/kernel edits)
```

---

## Key References

- [CONTRIBUTING.md](CONTRIBUTING.md) — Shared invariants, CUDA/Metal gates, and PR checklist
- [Architecture](docs/ARCHITECTURE.md) · [Request Flow](docs/REQUEST_FLOW.md) · [Precision](docs/PRECISION.md)
- [Benchmarks](docs/BENCHMARKS.md) · [CLI & API](docs/CLI_AND_API.md) · [Tuning](docs/TUNING.md)
