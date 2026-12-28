# Precision Policy & Verification Scope

[Documentation](README.md) · [Request lifecycle](REQUEST_FLOW.md)

LoomInfer loads supported unmodified safetensors checkpoints directly with **zero offline weight conversion** and applies explicit precision and consistency rules across weights, KV caches, speculative drafters, and heterogeneous memory tiers.

---

## 1. Supported Checkpoint Precision & KV Matrix

| Model | Target `lm_head` & Router | Backbone & MoE Weights | Active KV Cache Format | Global KV Bytes / Token | Speculative Drafter |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`Qwen4-35B-A3B-NVFP4`** (40L) | **`BF16` / `FP32`** | `BF16` Dense + `NVFP4` (`E2M1 + UE4M3`) MoE + `FP8` NVMe PLE *(optional `--quant fp8`)* | `30× GDN` `FP32` linear state + `10× QSA` Group-32 `FP8` (`11.26 GiB @ 1M`; `LOOM_QWEN4_KV_FP8=0` -> `BF16`) | `11,520 B/tok` (`FP8`) / `21,120 B/tok` (`BF16`) | 5-layer **`DFlash2`** (`RadixArk/Qwen4-35B-A3B-Dflash2`, `K = 7`) or built-in **`MTP`** fallback |
| **`Qwen4-35B-A3B-FP8`** (57 GB, 40L) | **`BF16` / `FP32`** | `BF16` Dense + `FP8` (`B128×128`) MoE + `FP8` NVMe PLE | Same as `Qwen4-35B-A3B-NVFP4` | `11,520 B/tok` (`FP8`) | 5-layer **`DFlash2`** (`K = 7`) or built-in **`MTP`** fallback |
| **`Hy4.1-Flash-INT4`** (42L) | **`BF16` / `FP32`** | `INT4-g128` (`uint4b8`, W4A8) MoE + `FP8 B128×128` Dense + `BF16` shared experts (row-wise `FP8` with default `backbone_fp8=1`) + `BF16` 118 GiB NVMe Engram | `30× SWA` OCP `MXFP8` (`608 B/row`, ring buffer) + `12× DSA` OCP `MXFP8` (`608 B/row`) + `12×` Indexer OCP `MXFP4` (`68 B/grp`) | `7,296 B/tok` *(12×608 Host DSA)* | 5-layer `DFly2.1` (`K = 7`, `block_size = 8`, `FP8 B128×128` + `INT4-g128` logit correction + confidence head) |
| **`Hy4-Flash-NVFP4`** (220B, 42L) | **`BF16` / `FP32`** | `NVFP4` (`E2M1 + UE4M3`) MoE + `FP8`/`MXFP8` Dense + `FP8` 63.5B NVMe Engram | `30× SWA` OCP `MXFP8` (`608 B/row`, ring buffer) + `12× DSA` OCP `MXFP8` (`608 B/row`) + `12×` Indexer OCP `MXFP4` (`68 B/grp`) | `7,296 B/tok` *(12×608 Host DSA)* | 5-layer `DFly2` 21-node dynamic tree (`K = 5`) |
| **`DeepSeek-V4.1-Flash`** (748B, 40L) | **`BF16` / `FP32`** | `MXFP4` (`552B`) MoE + `MXFP8` Dense/Shared + `MXFP8` 203 GB NVMe Engram | Compressed KV layout: `MXFP8` SWA (`528 B`) + post-RoPE `NVFP4` DSA (`288 B`) + `MXFP4` Indexer (`68 B`) | **`890 B/tok`** | 3-layer `DSpark` (`K = 5`) + tier-aware spec controller |

**Hy4.1-Flash-INT4** uses the five-layer DFly2.1 drafter. It samples seven slots starting at the anchor and verifies up to eight tokens including the anchor. The draft layers and private vocabulary head use native block-scaled FP8 projections. Each slot adds an INT4 group-128 correction to its FP32 logits. The confidence head reads the slot hidden state and the scaled low-rank correction. Hy4.0 keeps its five-slot hidden correction, optional NVFP4 draft head and tree expansion.

**Native Qwen4-35B-A3B Vision Tower (`LOOM_QWEN4_VISION=1`, CUDA SM120 & Apple Metal 4)**: All 333 `model.visual.*` weights (`patch_embed` 3D conv with `T = 2` temporal patch duplication, 27-layer ViT with 2D Vision RoPE and `gelu_pytorch_tanh`, bilinear `pos_embed` interpolation, and 2×2 spatial `merger`) run natively in **`BF16`** (with FP32 softmax, LayerNorm, GELU, and bilinear position interpolation). Per-image `smart_resize` caps effective `max_pixels` at `4,194,304` (`2048×2048`, up to `4,096` visual tokens; checkpoints declaring `longest_edge = 16,777,216` are downscaled to this cap so 4K+ inputs stay within the ViT work budget). Vision weights reside in Host RAM (`~0.83 GiB`, `0 B` permanent vision-weight GPU VRAM; small per-token 3D MRoPE position scratch is allocated lazily on the first attached image, so text-only runs keep `0 B` vision VRAM), streaming one ViT block (`~31 MiB`) onto CUDA or Metal 4 per image prefill and releasing all transient GPU buffers immediately afterward. Language layers apply Interleaved 3D MRoPE (`mrope_section = [11, 11, 10]`, FP32/FP64 trig precision matching LoomInfer's 1D Qwen4 RoPE with `0-ULP` parity when `p0 == p1 == p2`) during vision prefill and straddling QSA indexer groups, then shift 1D positions by `mrope_position_delta` during subsequent decode and `DFlash2` / `MTP` speculative verification, preserving exact text-only parity when no images are attached.

**Native Hy4 / Hy4.1-Flash Vision Tower (`LOOM_HY4_VISION=1`, CUDA SM120)**: All 441 `vit.*` weights (`patch_embedding`, 27 ViT layers, bilinear `position_embedding`, `perceive` RMSNorm + 2×2 patch merger + `image_newline`) run natively in **`BF16`** (with FP32 softmax, LayerNorm, exact `erf` GELU, and bilinear position interpolation). Vision weights reside in Host RAM (`~0.87 GiB`, `0 B` permanent vision-weight GPU VRAM; small per-token MRoPE position scratch is allocated lazily on the first attached image, so text-only runs keep `0 B` vision VRAM), streaming one ViT layer (`~30.5 MiB`) onto GPU per image prefill and releasing all transient GPU buffers immediately afterward. Language layers apply Interleaved 3D MRoPE (`mrope_section = [12, 10, 10]`) during vision prefill and shift 1D positions by `mrope_position_delta` during subsequent decode and `DFly2` speculative verification, preserving exact text-only parity when no images are attached. Vision encoding currently requires the CUDA backend; non-CUDA backends automatically continue in text-only mode, and `LOOM_HY4_VISION=0` can be used to suppress the unsupported-vision warning.

### Sensitivity Protection Rules

- **Target `lm_head` is never silently downgraded**: Final vocabulary logits remain **`BF16 -> FP32`** across all supported models.
- **Routers, norms, and residual gates stay high precision**: MoE gating weights, `RMSNorm`, residual mixing, and attention softmax accumulate in `BF16` / `FP32`.
- **Drafter quantization never alters target verification**: Drafter-only optimizations (such as `DFlash2` or `DFly2` draft heads) only propose candidate tokens; acceptance is verified against the target model.

---

## 2. Consistency & Engineering Trade-Off Policy

LoomInfer separates user-visible consistency guarantees from internal kernel regression checks using six engineering rules:

1. **Speculative decoding invariance**: Toggling speculative decoding (`draft_k > 0` vs `draft_k = 0`) on the same backend, prompt, seed, and configuration must produce the **exact same generated token sequence**.
2. **CPU / GPU expert-placement consistency**: Migrating the same MoE expert between GPU VRAM (L1), host RAM (L2), and NVMe (L3) on the same host must produce consistent results.
3. **Deterministic reproducibility**: Re-running the same input, seed, and configuration on the same hardware must reproduce identical outputs.
4. **Equivalent-kernel optimization preference**: Fused or rescheduled implementations of mathematically equivalent operators prefer `0-ULP` parity against their unfused baseline on the same backend whenever practical.
5. **No blanket cross-hardware bit-identity requirement**: Different hardware architectures (for example, NVIDIA CUDA SM120 vs Apple Silicon Metal 4 vs CPU) are **not** required to match intermediate floating-point values bit-for-bit.
6. **Algorithmic differences evaluated by impact**: Distinct algorithms (such as different prefill vs decode attention schedules or optional quantization modes like `--quant fp8`) are evaluated by output correctness, generation quality, and performance rather than forced intermediate bit-identity.

---

## 3. Scoped `0-ULP` Checks & Mechanisms

Where `0-ULP` checks appear in LoomInfer tests and benchmark verification, they apply **strictly to the documented comparison pair on the same backend and configuration**, not as a universal cross-platform or cross-algorithm promise:

- **Speculative vs autoregressive decode (`draft_k > 0` vs `draft_k = 0`, same backend & config)**:
  - Per-token independent activation quantization (`MXFP8` / `NVFP4`) avoids cross-token scale coupling across `M = 1` vs `M = K + 1`.
  - Fixed-tree `Split-K` / `Split-D` / `Split-KV` reductions and deterministic inverse-CDF coupled sampling (`T > 0`) keep speculative verification aligned with `draft_k = 0` token-for-token.
- **Same-host heterogeneous expert placement (L1 GPU vs L2/L3 CPU on x86_64 + CUDA)**:
  - The CPU MoE path (`kernels/csrc/cpu/zen5_avx512_moe.cpp`) emulates `E2M1 × UE4M3` (for NVFP4) and exact integer-scaled `uint4b8 × FP8 E4M3FN` group-128 sums (for default Hy4.1 `W4A8`, `emulate_w4a8 = true`) and combines GPU hits with CPU misses using order-independent `FP64` accumulation so moving experts across budget tiers preserves `0-ULP` parity on the same machine. The optional `emulate_w4a8 = false` (`W4A16`) ablation mode is approximate and does not guarantee cross-tier `0-ULP` identity. Native `FP8 128×128` block-scale projections stay on exact small-M tiled arithmetic for `M <= 16` (preserving mixed-batch speculative parity) and switch to dequantized cuBLAS BF16 GEMM for large prefill (`M > 16`).
- **Equivalent kernel fusion tests (`tests/test_device_*`)**:
  - Unit tests compare fused kernels against their unfused single-backend reference (for example, `M = 1` linear decode vs paged decode on the same GPU) to catch silent numerical regressions during optimization.

---

## 4. Verifying Parity on Your Machine

Every release package ships with `loom-verify`, which compares `draft_k = 0` against speculative decoding (`draft_k > 0`) on your local hardware and configuration:

```bash
# Greedy speculative decoding parity (same model, prompt, and backend):
./bin/loom-verify --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --steps 64 --verify-spec-exact

# Non-greedy sampling with penalties + min_p and fixed seed:
./bin/loom-verify --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --steps 32 \
  --temperature 0.7 --top-p 0.92 --min-p 0.05 --seed 42 --verify-spec-exact

# Parallel batch parity verification on DeepSeek-V4.1-Flash:
./bin/loom-verify --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --batch-decode 4 --verify-batch-recovery --steps 16
```
