# Loom Kernel Library (`kernels/`)

Standalone SM120 Blackwell CUDA (`NVFP4` / `FP8-TC` / `MXFP8` / `MXFP4`), Apple Silicon Metal 4 (`UMA` / `SWAR` / `MPP`), and Zen 5 AVX-512 kernel library for **Loom**, protected by a strict pure-C11 ABI firewall (`include/`) with zero Python dependencies and zero upward dependencies on `runtime/`.

## Layout

```text
kernels/
├── CMakeLists.txt
├── cmake/                      # LoomKernelConfig.cmake package export + Metal shader embedder
├── include/                    # Pure-C11 kernel ABI headers (zero CUDA/CUTLASS/Metal leakage)
│   ├── loom_cuda_ops.h
│   ├── loom_cpu_ops.h
│   ├── loom_device_ops.h
│   ├── loom_ops_core.h
│   └── loom_runtime.h
└── csrc/
    ├── common/                 # Shared device math helpers (`cuda_utils.cuh`) & op dispatch
    ├── attention/              # SWA/MLA BF16 + SM120 FP8-TC low-bit KV (MXFP8/NVFP4/MXFP4)
    ├── gemm/                   # CUTLASS 4.0 SM120 NVFP4 + Row-wise FP8 W8A16 + MXFP8 Decode
    ├── moe/                    # Native SM120 Decode NVFP4 fused MoE + Router TopK + Scale Swizzle
    ├── qwen4/                  # Native SM120 Qwen4 GDN + QSA + 1M Radix + NVFP4/FP8 MoE
    ├── dsv41/                  # Native SM120 DeepSeek-V4.1 MXFP4/MXFP8 Strict-TC + CSA2 + Engram
    ├── elementwise/            # RMSNorm, RoPE, iHC, Engram, SwiGLU, ArgmaxProb, CUDA Graph/Mem
    ├── metal/                  # Apple Silicon Metal 4 UMA runtime + 5 standalone .metal shaders
    └── cpu/                    # Portable / Zen 5 AVX-512 NVFP4/MXFP4 MoE + SpinPool + CUDA Stub
```

## Standalone Build & Install

```bash
cmake -S kernels -B build_kernels -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_kernels
cmake --install build_kernels --prefix /usr/local
```

Downstream CMake projects consume it via `find_package(LoomKernel REQUIRED)` and link `LoomKernel::cuda_ops` / `LoomKernel::cpu_ops`.
