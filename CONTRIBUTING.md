# Contributing to LoomInfer

Thank you for your interest in contributing to **LoomInfer**! For CLI, API, and architecture details, see [CLI & API Reference](docs/CLI_AND_API.md) and [Architecture](docs/ARCHITECTURE.md).

---

## Core Architectural Invariants

All pull requests must preserve these engineering invariants:

1. **Strict Pure-C11 Compile Firewall**:
   - `runtime/include/loom.h` and `kernels/include/*.h` must compile cleanly as strict C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`).
   - Zero OS `#ifdef __APPLE__`/`__linux__`/`_WIN32` and zero CUDA/CUTLASS/Metal/Objective-C headers inside `runtime/` (outside `runtime/memory/pal_posix.cpp`), `runtime/include/`, or `server/`.
   - `kernels/` must remain independently buildable (`cmake -S kernels -B <dir>`) with zero upward dependencies on `runtime/`.
2. **Curated Rust Control Plane & Zero Production Panics**:
   - `server/` (`loom-common`, `loom-ffi`, `loom-tokenizer`, `loom-scheduler`, `loom-server`) uses a lean, curated crate set (`axum`, `hyper`, `hyper-util`, `tokio`, `serde`/`serde_json`, `clap`, `tracing`/`tracing-subscriber`, `image`) alongside native BPE and JSON-Schema DFA engines.
   - No `.unwrap()`, `.expect()`, or `env::set_var` in production Rust code outside `#[cfg(test)]` (enforced by `scripts/perf_lint.py`).
   - Must compile cleanly with `RUSTFLAGS="-D warnings"` and `cargo clippy --workspace --all-targets -- -D warnings`.
3. **Native Precision & Consistency Discipline**:
   - Checkpoint weight & KV precisions remain unchanged by default (`Qwen4-NVFP4`, `Qwen4-FP8`, `DeepSeek-V4.1-Flash` `890 B/tok` compressed KV, `Hy4-Flash-NVFP4` `MXFP8` SWA/DSA + `MXFP4` indexer, target `lm_head` BF16).
   - Speculative decoding (`draft_k > 0` vs `draft_k = 0`), same-host CPU/GPU expert migration, and fixed-seed runs must remain consistent per [Precision](docs/PRECISION.md).
4. **Zero-Spill CUDA & Zero-Warning Metal Discipline**:
   - Linux/CUDA builds must pass `python3 scripts/perf_lint.py --cubin-audit build/libloom_device_ops.so` with **0 custom kernel stack/local spills** and **0 uninitialized 64-bit uniform-register pairs**.
   - macOS Metal builds must pass `make test-cpp` (`-DLOOM_BUILD_TESTS=ON` with `MTL_DEBUG_LAYER=1 ctest --test-dir build_mac --output-on-failure --no-tests=error`) with **0 Metal validation warnings** (using runtime MSL compilation without requiring full Xcode).
5. **Clean, Idiomatic, Portable Code**:
   - Keep C++20, CUDA, Metal, and Rust flat, readable, and modular.
   - Never commit build outputs (`build/`, `build_mac/`, `target/`, `dist/`), `.DS_Store`, `._*` AppleDouble files, personal paths, or private LAN IPs.
   - Public Linux release tarballs (`scripts/package_release.sh`) must remain portable x86_64: `%zmm` / `vdpbf16ps` instructions are permitted only inside runtime-CPUID-gated functions in `libloom_cpu_ops.so` (`0` leaks outside the gated dispatch unit and `0` in all other binaries/libraries).

---

## Development Workflow

```bash
# 1. Check local toolchain, GPU backend & models
./scripts/doctor.sh

# 2. Build C++/GPU runtime + pure-Rust loom-server
make build

# 3. Run full pre-push quality gate (C11 firewall + perf_lint + cubin-audit + clippy + CTest + Rust + script tests + standalone kernels)
make pre-push

# 4. Run live 8-point HTTP/SSE API compliance test (requires python3)
./scripts/smoke_api.sh

# 5. (Optional) Build a self-contained relocatable binary release tarball
./scripts/package_release.sh
```

---

## Pull Request Checklist

- [ ] `make pre-push` passes on your platform (macOS Metal 4 and/or Linux CUDA SM120 / CPU-only).
- [ ] `./scripts/smoke_api.sh` passes all 8/8 protocol compliance checks.
- [ ] New features or bug fixes include targeted unit/regression tests.
- [ ] Real-weight changes verified with `./scripts/bench.sh <MODEL_DIR> --verify-spec-exact`.
- [ ] Relevant documentation in `docs/` updated if behavior, architecture, or benchmarks changed.

---

## License

By contributing to LoomInfer, you agree that your contributions will be licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).
