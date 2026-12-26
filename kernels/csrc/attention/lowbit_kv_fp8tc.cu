#include "../common/cuda_utils.cuh"
#include <cuda_fp4.h>

namespace {

/* ============================================================================
 * 1. Blackwell SM120 Native Low-Bit Primitives (OCP MXFP8 KV, OCP MXFP4 Indexer, FP8 MMA)
 * ============================================================================ */

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  float total = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
  if (warp == 0) {
    total = warp_reduce_sum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/* OCP Microscaling UE8M0 power-of-2 block scale (exact ceiling so amax / 2^(e-127) <= max_val). */
__device__ __forceinline__ uint8_t ue8m0_from_amax(float amax, float inv_max_val) {
  if (!(amax > 0.0f)) return 0u;
  const float raw = amax * inv_max_val;
  const uint32_t bits = __float_as_uint(raw);
  uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
  if (exp_u < 1u) exp_u = 1u;
  if (exp_u > 254u) exp_u = 254u;
  return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float ue8m0_to_inv_float(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

/* Native CUDA 12.9 SM120 FP8 E4M3 & FP4 E2M1 conversions. */
__device__ __forceinline__ uint8_t float_to_e4m3_u8(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t float2_to_e4m3x2_u16(float lo, float hi) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t float4_to_e4m3x4_u32(float f0, float f1, float f2, float f3) {
  const uint32_t lo = static_cast<uint32_t>(float2_to_e4m3x2_u16(f0, f1));
  const uint32_t hi = static_cast<uint32_t>(float2_to_e4m3x2_u16(f2, f3));
  return lo | (hi << 16);
}

__device__ __forceinline__ float e4m3_u8_to_float(uint8_t u) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u), __NV_E4M3);
  return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t float2_to_e2m1x2_u8(float lo, float hi) {
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
}

/* M15 Blackwell SM120 Native FlashInfer Primitives:
 *   - cp.async.cg.shared.global 16B 2-stage double-buffering
 *   - mxf8f6f4.block_scale.scale_vec::1X (hardware UE8M0 block-32 E4M3xE4M3 & E4M3xE2M1) */
__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
  *static_cast<uint4*>(smem_dst) = __ldg(static_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending));
#endif
}

__device__ __forceinline__ uint32_t fp4x4_to_b8_e2m1x4(uint8_t b0, uint8_t b1) {
  const uint32_t lo = ((static_cast<uint32_t>(b0) & 0x0Fu) << 2) |
                      ((static_cast<uint32_t>(b0) & 0xF0u) << 6);
  const uint32_t hi = ((static_cast<uint32_t>(b1) & 0x0Fu) << 18) |
                      ((static_cast<uint32_t>(b1) & 0xF0u) << 22);
  return lo | hi;
}

template <uint16_t kBid>
__device__ __forceinline__ void mma_mxf8_e4m3_e4m3_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, "
      "{%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(kBid), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(kBid), "h"(static_cast<uint16_t>(0)));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

template <uint16_t kBid>
__device__ __forceinline__ void mma_mxf8_e4m3_e2m1_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, "
      "{%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(kBid), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(kBid), "h"(static_cast<uint16_t>(0)));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}

/* ============================================================================
 * 2. Fused KV-A Split + RMSNorm + Interleaved RoPE -> OCP MXFP8 (SWA Ring & DSA Linear)
 * ============================================================================ */

/* Block = 256 threads, 1 block per token.
 * Row layout (row_bytes = loom_mxfp8_kv_row_bytes(kv_rank, rope_dim), 608 B for 512/64):
 *   [kv_c_e4m3: kv_rank B | k_pe_e4m3: rope_dim B | kv_c_ue8m0: kv_rank/32 B | k_pe_ue8m0: rope_dim/32 B | pad] */
template <bool kMRoPE>
__global__ void kv_norm_rope_write_mxfp8_devpos_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ d_pos0,
    int32_t num_tokens,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    int32_t ring_cap,
    size_t row_bytes,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float eps,
    float rope_theta,
    uint8_t* __restrict__ dst_rows) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) return;
  const int32_t pos0 = d_pos0 ? *d_pos0 : 0;
  if (pos0 < 0) return;

  const int64_t logical_row = static_cast<int64_t>(pos0) + static_cast<int64_t>(t);
  const int64_t dst_slot = (ring_cap > 0) ? (logical_row % static_cast<int64_t>(ring_cap)) : logical_row;
  const size_t kv_stride = static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(qk_rope_dim);
  const __nv_bfloat16* src_row = kv_a + static_cast<size_t>(t) * kv_stride;

  uint8_t* out_row = dst_rows + static_cast<size_t>(dst_slot) * row_bytes;
  uint8_t* out_kvc_e4m3 = out_row;
  uint8_t* out_kpe_e4m3 = out_row + kv_lora_rank;
  uint8_t* out_kvc_sf = out_kpe_e4m3 + qk_rope_dim;
  uint8_t* out_kpe_sf = out_kvc_sf + (kv_lora_rank >> 5);

  extern __shared__ float s_buf[]; /* [kv_lora_rank + qk_rope_dim + 32] */
  float* s_kvc = s_buf;
  float* s_kpe = s_kvc + kv_lora_rank;
  float* s_red = s_kpe + qk_rope_dim;

  /* 1. Compute RMSNorm of kv_c into shared memory. */
  float sum_sq = 0.0f;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
    const float v = __bfloat162float(src_row[d]);
    sum_sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, s_red) / static_cast<float>(kv_lora_rank) + eps);
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
    s_kvc[d] = __bfloat162float(src_row[d]) * inv_rms * __bfloat162float(kv_norm_w[d]);
  }

  /* 2. Compute Interleaved RoPE / 3D MRoPE of k_pe into shared memory. */
  const int32_t half_rope = qk_rope_dim >> 1;
  const int32_t p0 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 0] : positions[t];
  const int32_t p1 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 1] : p0;
  const int32_t p2 = kMRoPE ? positions[static_cast<size_t>(t) * 3 + 2] : p0;
  for (int32_t pair = threadIdx.x; pair < half_rope; pair += blockDim.x) {
    const int32_t pos_i = kMRoPE ? loom_kernel_cuda::mrope_select_pos(p0, p1, p2, pair, mrope_s1, mrope_s2) : p0;
    float s, c;
    loom_kernel_cuda::rope_sincos_f64_nospill(static_cast<double>(pos_i), rope_theta, pair, qk_rope_dim, &s, &c);
    const __nv_bfloat16* sp = src_row + kv_lora_rank + 2 * pair;
    const float x0 = __bfloat162float(sp[0]);
    const float x1 = __bfloat162float(sp[1]);
    s_kpe[2 * pair] = x0 * c - x1 * s;
    s_kpe[2 * pair + 1] = x0 * s + x1 * c;
  }
  __syncthreads();

  /* 3. OCP MXFP8 quantize (block = 32, E4M3 + UE8M0) in parallel across warps (1 warp per 32-elem block). */
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t num_warps = blockDim.x >> 5;
  const int32_t n_kvc_blks = kv_lora_rank >> 5;
  const int32_t n_kpe_blks = qk_rope_dim >> 5;

  for (int32_t b = warp_id; b < n_kvc_blks; b += num_warps) {
    const float v = s_kvc[b * 32 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const uint8_t ue = ue8m0_from_amax(amax, 1.0f / 448.0f);
    const float inv_sc = ue8m0_to_inv_float(ue);
    out_kvc_e4m3[b * 32 + lane] = float_to_e4m3_u8(v * inv_sc);
    if (lane == 0) out_kvc_sf[b] = ue;
  }
  for (int32_t b = warp_id; b < n_kpe_blks; b += num_warps) {
    const float v = s_kpe[b * 32 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const uint8_t ue = ue8m0_from_amax(amax, 1.0f / 448.0f);
    const float inv_sc = ue8m0_to_inv_float(ue);
    out_kpe_e4m3[b * 32 + lane] = float_to_e4m3_u8(v * inv_sc);
    if (lane == 0) out_kpe_sf[b] = ue;
  }
}

__global__ void hisparse_scatter_kv_mxfp8_kernel(
    const uint8_t* __restrict__ src_rows,
    const int32_t* __restrict__ miss_slots,
    int32_t miss_count,
    int32_t row_bytes,
    uint8_t* __restrict__ dst_hot_rows) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= miss_count) return;
  const int32_t slot = miss_slots[m];
  if (slot < 0) return;

  const uint8_t* src = src_rows + static_cast<size_t>(m) * row_bytes;
  uint8_t* dst = dst_hot_rows + static_cast<size_t>(slot) * row_bytes;
  const int32_t n_u4 = row_bytes >> 4;
  const uint4* sv = reinterpret_cast<const uint4*>(src);
  uint4* dv = reinterpret_cast<uint4*>(dst);
  for (int32_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
    dv[i] = sv[i];
  }
}

/* ============================================================================
 * 3. SM120 FP8 TensorCore (m16n8k32) 4-Warp Split-Dim Absorbed MLA Attention
 *    Unified OCP MXFP8 KV engine (608 B/row, strictly >= FP8 for ALL Hy4 SWA + DSA + DFly2!):
 *    Supports: Dense causal/SWA (Ring or Linear), Sparse indexed (HiSparse), and DFly2 2-Segment!
 * ============================================================================ */

enum class MlaAccessMode : int32_t {
  kDenseCausal = 0,
  kSparseSlots = 1,
  kDfly2Seg = 2,
};

/* Split-KV persistent workspace for Decode/Small-Batch (T <= 16, H <= 64):
 * 8.06 MiB total: [8*32*16 * 512 F32 partial_o] + [8*32*16 * 2 F32 partial_ml].
 * Allocated once outside CUDA Graph capture so every captured Decode Graph has a fixed address! */
static std::mutex g_splitkv_mu;
static float* g_splitkv_partial_o = nullptr;
static float* g_splitkv_partial_ml = nullptr;
static bool g_mla_smem_attrs_initialized = false;
static constexpr size_t kSplitKvMaxSlots = 4096ULL; /* covers T<=8,H<=32,S=16 | T<=8,H<=64,S=8 | T<=16,H<=32,S=8 | T<=16,H<=64,S=4 */

static constexpr size_t mla_sm120_smem_bytes(int32_t n_wgs) {
  const size_t row_stride = 624ULL;                     /* 16B-aligned & bank-conflict-free MXFP8! */
  const size_t kv_bytes = 2ULL * 32ULL * row_stride;    /* 2-stage cp.async double buffer */
  const size_t valid_bytes = 64ULL;                     /* 2 x 32 valid flags */
  const size_t sc_bytes = static_cast<size_t>(n_wgs) * 4ULL * 16ULL * 32ULL * sizeof(float);
  const size_t p_bytes = static_cast<size_t>(n_wgs) * 16ULL * 32ULL * sizeof(float);
  const size_t meta_bytes = static_cast<size_t>(n_wgs) * 48ULL * sizeof(float);
  return kv_bytes + valid_bytes + sc_bytes + p_bytes + meta_bytes;
}

template <MlaAccessMode kMode, bool kSplitKv, int32_t kWGs>
__launch_bounds__(kWGs * 128, (kWGs == 1 ? 2 : 1))
__global__ void mla_fp8_tc_512_64_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const uint8_t* __restrict__ kv_cache,        /* Dense/SWA/Sparse or DFly2 Segment 1 */
    const uint8_t* __restrict__ draft_kv_cache,  /* DFly2 Segment 2 only */
    const int32_t* __restrict__ q_positions,     /* Dense only */
    const int32_t* __restrict__ slots_dev,       /* Sparse or DFly2 sparse slots */
    int32_t slots_row_stride,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens,
    const int32_t* __restrict__ d_len_ptr,
    int32_t len_val,
    int32_t cap_val,        /* ring_cap (SWA) or hot_capacity (Sparse/DFly2) */
    int32_t num_heads,
    int32_t sliding_window,
    bool causal_draft,
    float attn_scale,
    int32_t num_splits,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_latent,
    const uint64_t* __restrict__ d_tree_mask_ptr);

static void init_mla_smem_attrs_once() {
  if (g_mla_smem_attrs_initialized) return;
  auto set_attr = [](auto* fn, int32_t wgs) {
    const int smem = static_cast<int>(mla_sm120_smem_bytes(wgs));
    if (smem > 48 * 1024) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
  };
  /* OCP MXFP8 (SWA + DSA + DFly2): kWGs=1 (49.25 KiB) & kWGs=2 (59.4 KiB) */
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kDenseCausal, false, 1>, 1);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kDenseCausal, true,  1>, 1);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kDenseCausal, false, 2>, 2);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kSparseSlots, false, 1>, 1);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kSparseSlots, true,  1>, 1);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kSparseSlots, false, 2>, 2);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kDfly2Seg,    false, 1>, 1);
  set_attr(&mla_fp8_tc_512_64_kernel<MlaAccessMode::kDfly2Seg,    true,  1>, 1);
  (void)cudaGetLastError();
  g_mla_smem_attrs_initialized = true;
}

static void ensure_splitkv_workspace_if_not_capturing(cudaStream_t cs) {
  if (g_splitkv_partial_o && g_splitkv_partial_ml && g_mla_smem_attrs_initialized) return;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
    return; /* Never allocate or set func attrs inside an active CUDA Graph capture! */
  }
  std::lock_guard<std::mutex> lk(g_splitkv_mu);
  if (g_splitkv_partial_o && g_splitkv_partial_ml && g_mla_smem_attrs_initialized) return;
  init_mla_smem_attrs_once();
  if (!g_splitkv_partial_o) {
    if (cudaMalloc(&g_splitkv_partial_o, kSplitKvMaxSlots * 512ULL * sizeof(float)) != cudaSuccess) {
      g_splitkv_partial_o = nullptr;
    }
  }
  if (!g_splitkv_partial_ml) {
    if (cudaMalloc(&g_splitkv_partial_ml, kSplitKvMaxSlots * 2ULL * sizeof(float)) != cudaSuccess) {
      g_splitkv_partial_ml = nullptr;
    }
  }
}

}  // namespace

namespace loom_kernel_cuda {

void release_lowbit_kv_scratch() {
  std::lock_guard<std::mutex> lk(g_splitkv_mu);
  if (g_splitkv_partial_o) {
    cudaFree(g_splitkv_partial_o);
    g_splitkv_partial_o = nullptr;
  }
  if (g_splitkv_partial_ml) {
    cudaFree(g_splitkv_partial_ml);
    g_splitkv_partial_ml = nullptr;
  }
  g_mla_smem_attrs_initialized = false;
  clear_cuda_err();
}

}  // namespace loom_kernel_cuda

namespace {

static int32_t pick_splitkv_splits(cudaStream_t cs, int32_t num_q_tokens, int32_t num_heads) {
  ensure_splitkv_workspace_if_not_capturing(cs);
  if (num_q_tokens <= 0 || num_q_tokens > 16 || num_heads <= 0 || num_heads > 64) return 1;
  int32_t s = 1;
  if (num_q_tokens <= 8) {
    s = (num_heads <= 32) ? 16 : 8;
  } else {
    s = (num_heads <= 32) ? 8 : 4;
  }
  if (!g_splitkv_partial_o || !g_splitkv_partial_ml) return 1;
  return s;
}

/* M15 FlashInfer-Grade SM120 Multi-Warp-Group + 2-Stage cp.async + Hardware Block-Scaled MLA Kernel:
 *   - kWGs = 1 (128 thr, 16 heads/CTA) for Decode / Split-KV (maximum SM spread + 0-ULP Tree Verify!)
 *   - kWGs = 2 (256 thr, 32 heads/CTA) for SWA/DSA Prefill (2x fewer KV loads, 0 spills!)
 *   - Unified OCP MXFP8 (SWA + DSA + DFly2): native `mxf8f6f4.block_scale.scale_vec::1X` (ZERO ue8m0_to_float / shfl / fmaf!) */
template <MlaAccessMode kMode, bool kSplitKv, int32_t kWGs>
__launch_bounds__(kWGs * 128, (kWGs == 1 ? 2 : 1))
__global__ void mla_fp8_tc_512_64_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const uint8_t* __restrict__ kv_cache,        /* Dense/SWA/Sparse or DFly2 Segment 1 */
    const uint8_t* __restrict__ draft_kv_cache,  /* DFly2 Segment 2 only */
    const int32_t* __restrict__ q_positions,     /* Dense only */
    const int32_t* __restrict__ slots_dev,       /* Sparse or DFly2 sparse slots */
    int32_t slots_row_stride,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens,
    const int32_t* __restrict__ d_len_ptr,
    int32_t len_val,
    int32_t cap_val,        /* ring_cap (SWA) or hot_capacity (Sparse/DFly2) */
    int32_t num_heads,
    int32_t sliding_window,
    bool causal_draft,
    float attn_scale,
    int32_t num_splits,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_latent,
    const uint64_t* __restrict__ d_tree_mask_ptr) {
  constexpr int32_t kRowBytes = static_cast<int32_t>(LOOM_SWA_MXFP8_ROW_BYTES);
  /* 16B-aligned AND zero-bank-conflict SMEM row stride:
   *  - MXFP8: 608 + 16 = 624 B (156 u32 words -> 156 mod 32 = 28 => 8 rows x 4 u32 = 32 distinct banks!) */
  constexpr int32_t kRowStride = 624;
  constexpr int32_t kRowU4 = kRowBytes / 16; /* 38 for MXFP8 */
  constexpr int32_t kTileN = 32;
  constexpr int32_t kTotalWarps = kWGs * 4;

  const int32_t head_groups = num_heads >> 4;
  const int32_t hg_blocks_per_tok = head_groups / kWGs;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  if (blk >= num_q_tokens * hg_blocks_per_tok) return;
  const int32_t split_id = kSplitKv ? static_cast<int32_t>(blockIdx.y) : 0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wg = (kWGs > 1) ? (tid >> 7) : 0;
  const int32_t local_tid = (kWGs > 1) ? (tid & 127) : tid;
  const int32_t warp_id = local_tid >> 5; /* 0..3: splits 512 dims into 4 x 128 dims */
  const int32_t lane = local_tid & 31;
  const int32_t groupID = lane >> 2; /* 0..7 */
  const int32_t tid_g = lane & 3;    /* 0..3 */
  const int32_t global_warp = tid >> 5;

  const int32_t t = blk / hg_blocks_per_tok;
  const int32_t h0 = ((blk % hg_blocks_per_tok) * kWGs + wg) << 4;

  /* 1. Determine total logical KV span for this query token t (identical across all kWGs warp-groups!). */
  int32_t k_start = 0;
  int32_t k_end = 0;
  int32_t hist_len = 0;
  int32_t draft_end = 0;
  uint64_t tree_mask = 0ULL;
  int32_t tree_base = 0;
  uint32_t tree_anc_packed = 0x76543210u;

  if constexpr (kMode == MlaAccessMode::kDenseCausal) {
    const int32_t kv_len = d_len_ptr ? *d_len_ptr : len_val;
    const int32_t q_pos = q_positions[t];
    tree_mask = (d_tree_mask_ptr && num_q_tokens <= 8) ? *d_tree_mask_ptr : 0ULL;
    tree_base = kv_len - num_q_tokens;
    if (tree_mask != 0ULL) {
      const uint32_t row_mask = static_cast<uint32_t>((tree_mask >> (t * 8)) & 0xFFu);
      uint32_t packed = 0u;
      int32_t n_anc = 0;
      for (int32_t tj = 0; tj < num_q_tokens; ++tj) {
        if ((row_mask >> tj) & 1u) {
          packed |= (static_cast<uint32_t>(tj & 0xF) << (n_anc * 4));
          ++n_anc;
        }
      }
      tree_anc_packed = packed;
      k_end = tree_base + n_anc;
    } else {
      k_end = min(kv_len, q_pos + 1);
    }
    if (sliding_window > 0 && q_pos >= sliding_window) {
      k_start = q_pos - sliding_window + 1;
    }
  } else if constexpr (kMode == MlaAccessMode::kSparseSlots) {
    k_start = 0;
    k_end = len_val; /* k_tokens */
  } else {
    hist_len = d_len_ptr ? *d_len_ptr : len_val;
    if (!kv_cache || cap_val <= 0 || hist_len < 0) hist_len = 0;
    if (!slots_dev) hist_len = min(hist_len, cap_val);
    draft_end = causal_draft ? (t + 1) : num_q_tokens;
    k_start = 0;
    k_end = hist_len + draft_end;
  }

  int32_t my_k_start = k_start;
  int32_t my_k_end = k_end;
  if constexpr (kSplitKv) {
    const int32_t k_total = max(0, k_end - k_start);
    const int32_t n_tiles_all = (k_total + kTileN - 1) / kTileN;
    const int32_t tiles_per_split = (n_tiles_all + num_splits - 1) / num_splits;
    const int32_t my_tile0 = split_id * tiles_per_split;
    const int32_t my_tile1 = min(n_tiles_all, my_tile0 + tiles_per_split);
    my_k_start = k_start + my_tile0 * kTileN;
    my_k_end = min(k_end, k_start + my_tile1 * kTileN);
    if (my_k_start >= my_k_end) {
      if (local_tid < 16) {
        const size_t ml_idx = (static_cast<size_t>(t * num_heads + (h0 + local_tid)) * num_splits + split_id) * 2ULL;
        partial_ml[ml_idx + 0] = -FLT_MAX;
        partial_ml[ml_idx + 1] = 0.0f;
      }
      return;
    }
  }

  /* 2. Preload & quantize Q_abs + Q_pe once into SM120 hardware OCP MXFP8 block-scaled registers! */
  uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
  uint32_t sfa_q0 = 0u; /* packs 4 ue8m0 block scales */

  const size_t q_base_r0 = (static_cast<size_t>(t) * num_heads + (h0 + groupID)) * 512 + warp_id * 128;
  const size_t q_base_r1 = (static_cast<size_t>(t) * num_heads + (h0 + groupID + 8)) * 512 + warp_id * 128;

  /* Quantize Q_abs into OCP MXFP8 (4 blocks of 32 dims -> packed 4 ue8m0 bytes in sfa_q0!). */
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int32_t col_lo = kb * 32 + tid_g * 4;
    const int32_t col_hi = col_lo + 16;
    float r_lo[4], r_hi[4];
    const __nv_bfloat16* p0 = q_absorbed + q_base_r0;
    float am0 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r_lo[i] = __bfloat162float(__ldg(p0 + col_lo + i));
      r_hi[i] = __bfloat162float(__ldg(p0 + col_hi + i));
      am0 = fmaxf(am0, fmaxf(fabsf(r_lo[i]), fabsf(r_hi[i])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    const uint8_t e0 = ue8m0_from_amax(am0, 1.0f / 448.0f);
    const float inv0 = ue8m0_to_inv_float(e0);
    qa0[kb] = float4_to_e4m3x4_u32(r_lo[0] * inv0, r_lo[1] * inv0, r_lo[2] * inv0, r_lo[3] * inv0);
    qa2[kb] = float4_to_e4m3x4_u32(r_hi[0] * inv0, r_hi[1] * inv0, r_hi[2] * inv0, r_hi[3] * inv0);

    const __nv_bfloat16* p1 = q_absorbed + q_base_r1;
    float am1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r_lo[i] = __bfloat162float(__ldg(p1 + col_lo + i));
      r_hi[i] = __bfloat162float(__ldg(p1 + col_hi + i));
      am1 = fmaxf(am1, fmaxf(fabsf(r_lo[i]), fabsf(r_hi[i])));
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const uint8_t e1 = ue8m0_from_amax(am1, 1.0f / 448.0f);
    const float inv1 = ue8m0_to_inv_float(e1);
    qa1[kb] = float4_to_e4m3x4_u32(r_lo[0] * inv1, r_lo[1] * inv1, r_lo[2] * inv1, r_lo[3] * inv1);
    qa3[kb] = float4_to_e4m3x4_u32(r_hi[0] * inv1, r_hi[1] * inv1, r_hi[2] * inv1, r_hi[3] * inv1);
    const uint32_t my_e = (tid_g == 0) ? static_cast<uint32_t>(e0)
                                       : ((tid_g == 1) ? static_cast<uint32_t>(e1) : 0u);
    sfa_q0 |= (my_e << (kb * 8));
  }

  /* Q_pe quantized in OCP MXFP8 (e4m3 + ue8m0) for exact RoPE phase fidelity in BOTH SWA and DSA! */
  uint32_t qp0 = 0u, qp1 = 0u, qp2 = 0u, qp3 = 0u, sfa_qp = 0u;
  if (warp_id < 2) {
    const int32_t p_off = warp_id * 32;
    const __nv_bfloat16* rp0 = q_pe + static_cast<size_t>(t) * q_pe_token_stride +
                               static_cast<size_t>(h0 + groupID) * q_pe_head_stride + p_off;
    const __nv_bfloat16* rp1 = q_pe + static_cast<size_t>(t) * q_pe_token_stride +
                               static_cast<size_t>(h0 + groupID + 8) * q_pe_head_stride + p_off;
    float r_lo[4], r_hi[4];
    float am0 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r_lo[i] = __bfloat162float(__ldg(rp0 + tid_g * 4 + i));
      r_hi[i] = __bfloat162float(__ldg(rp0 + 16 + tid_g * 4 + i));
      am0 = fmaxf(am0, fmaxf(fabsf(r_lo[i]), fabsf(r_hi[i])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    const uint8_t e0 = ue8m0_from_amax(am0, 1.0f / 448.0f);
    const float inv0 = ue8m0_to_inv_float(e0);
    qp0 = float4_to_e4m3x4_u32(r_lo[0] * inv0, r_lo[1] * inv0, r_lo[2] * inv0, r_lo[3] * inv0);
    qp2 = float4_to_e4m3x4_u32(r_hi[0] * inv0, r_hi[1] * inv0, r_hi[2] * inv0, r_hi[3] * inv0);

    float am1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r_lo[i] = __bfloat162float(__ldg(rp1 + tid_g * 4 + i));
      r_hi[i] = __bfloat162float(__ldg(rp1 + 16 + tid_g * 4 + i));
      am1 = fmaxf(am1, fmaxf(fabsf(r_lo[i]), fabsf(r_hi[i])));
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const uint8_t e1 = ue8m0_from_amax(am1, 1.0f / 448.0f);
    const float inv1 = ue8m0_to_inv_float(e1);
    qp1 = float4_to_e4m3x4_u32(r_lo[0] * inv1, r_lo[1] * inv1, r_lo[2] * inv1, r_lo[3] * inv1);
    qp3 = float4_to_e4m3x4_u32(r_hi[0] * inv1, r_hi[1] * inv1, r_hi[2] * inv1, r_hi[3] * inv1);
    sfa_qp = (tid_g == 0) ? static_cast<uint32_t>(e0)
                          : ((tid_g == 1) ? static_cast<uint32_t>(e1) : 0u);
  }

  /* 3. Dynamic Shared Memory Layout (2-stage cp.async KV double-buffer + per-WG scores/P/softmax!). */
  extern __shared__ uint8_t smem_raw[];
  uint8_t* s_kv_base = smem_raw;
  constexpr size_t kStageKvBytes = static_cast<size_t>(kTileN) * kRowStride;
  uint8_t* s_valid_base = s_kv_base + 2ULL * kStageKvBytes;
  float* s_scores_all = reinterpret_cast<float*>(s_valid_base + 64ULL);
  float* s_p_all = s_scores_all + static_cast<size_t>(kWGs) * 4ULL * 16ULL * kTileN;
  float* s_m_max = s_p_all + static_cast<size_t>(kWGs) * 16ULL * kTileN;
  float* s_l_sum = s_m_max + static_cast<size_t>(kWGs) * 16ULL;
  float* s_alpha = s_l_sum + static_cast<size_t>(kWGs) * 16ULL;

  float* my_scores = s_scores_all + static_cast<size_t>(wg) * 4ULL * 16ULL * kTileN;
  float* my_p = s_p_all + static_cast<size_t>(wg) * 16ULL * kTileN;
  float* my_m_max = s_m_max + static_cast<size_t>(wg) * 16ULL;
  float* my_l_sum = s_l_sum + static_cast<size_t>(wg) * 16ULL;
  float* my_alpha = s_alpha + static_cast<size_t>(wg) * 16ULL;

  if (local_tid < 16) {
    if constexpr (kSplitKv) {
      my_m_max[local_tid] = -FLT_MAX;
      my_l_sum[local_tid] = 0.0f;
    } else {
      my_m_max[local_tid] = sinks_f32 ? sinks_f32[h0 + local_tid] : -FLT_MAX;
      my_l_sum[local_tid] = sinks_f32 ? 1.0f : 0.0f;
    }
  }

  /* 4. Per-warp FP32 V accumulators: 16 N-chunks of 8 dims = 128 dims for rows groupID & groupID+8. */
  float acc0[16][2];
  float acc1[16][2];
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    acc0[c][0] = 0.0f; acc0[c][1] = 0.0f;
    acc1[c][0] = 0.0f; acc1[c][1] = 0.0f;
  }

  const int32_t* sparse_row = (kMode == MlaAccessMode::kSparseSlots)
                                  ? (slots_dev + static_cast<size_t>(t) * slots_row_stride)
                                  : slots_dev;

  auto issue_load_tile = [&](int stage, int32_t tile0) {
    const int32_t tile_n = min(kTileN, my_k_end - tile0);
    uint8_t* dst_stage = s_kv_base + static_cast<size_t>(stage) * kStageKvBytes;
    uint8_t* val_stage = s_valid_base + static_cast<size_t>(stage) * kTileN;
    for (int32_t n = global_warp; n < kTileN; n += kTotalWarps) {
      const uint8_t* src_row = nullptr;
      bool valid = false;
      if (n < tile_n) {
        const int32_t j = tile0 + n;
        if constexpr (kMode == MlaAccessMode::kDenseCausal) {
          const int32_t logical_j =
              (tree_mask != 0ULL && j >= tree_base)
                  ? (tree_base + static_cast<int32_t>((tree_anc_packed >> ((j - tree_base) * 4)) & 0xFu))
                  : j;
          const int32_t slot = (cap_val > 0) ? (logical_j % cap_val) : logical_j;
          src_row = kv_cache + static_cast<size_t>(slot) * kRowBytes;
          valid = true;
        } else if constexpr (kMode == MlaAccessMode::kSparseSlots) {
          const int32_t slot = sparse_row[j];
          if (slot >= 0 && slot < cap_val) {
            src_row = kv_cache + static_cast<size_t>(slot) * kRowBytes;
            valid = true;
          }
        } else {
          if (j < hist_len) {
            const int32_t slot = sparse_row ? sparse_row[j] : j;
            if (slot >= 0 && slot < cap_val) {
              src_row = kv_cache + static_cast<size_t>(slot) * kRowBytes;
              valid = true;
            }
          } else {
            const int32_t dj = j - hist_len;
            src_row = draft_kv_cache + static_cast<size_t>(dj) * kRowBytes;
            valid = true;
          }
        }
      }
      if (lane == 0) val_stage[n] = valid ? 1u : 0u;
      uint8_t* dst_row = dst_stage + static_cast<size_t>(n) * kRowStride;
      if (valid) {
        for (int32_t u = lane; u < kRowU4; u += 32) {
          cp_async_cg_16(dst_row + u * 16, src_row + u * 16);
        }
      } else {
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
        for (int32_t u = lane; u < kRowU4; u += 32) {
          dst_u4[u] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    cp_async_commit_group();
  };

  /* 5. Main 2-Stage Double-Buffered 32-KV-token Tile Loop! */
  const int32_t k_span = max(0, my_k_end - my_k_start);
  const int32_t n_tiles = (k_span + kTileN - 1) / kTileN;
  if (n_tiles > 0) {
    issue_load_tile(0, my_k_start);
  }

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int stage = ti & 1;
    const int32_t tile0 = my_k_start + ti * kTileN;
    const int32_t tile_n = min(kTileN, my_k_end - tile0);
    const bool has_next = (ti + 1 < n_tiles);
    if (has_next) {
      issue_load_tile(stage ^ 1, tile0 + kTileN);
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();

    const uint8_t* s_kv = s_kv_base + static_cast<size_t>(stage) * kStageKvBytes;
    const uint8_t* s_valid = s_valid_base + static_cast<size_t>(stage) * kTileN;

    /* 5b. Hardware Block-Scaled SM120 TensorCore QK^T (immediate per-nt SMEM store saves 12 regs!). */
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
      const uint8_t* krow = s_kv + static_cast<size_t>(nt * 8 + groupID) * kRowStride;
      const uint32_t sfb = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(krow + 576 + warp_id * 4) : 0u;
      const uint8_t* kw = krow + warp_id * 128 + tid_g * 4;
      mma_mxf8_e4m3_e4m3_acc<0>(s00, s01, s10, s11,
                                qa0[0], qa1[0], qa2[0], qa3[0],
                                *reinterpret_cast<const uint32_t*>(kw + 0),
                                *reinterpret_cast<const uint32_t*>(kw + 16), sfa_q0, sfb);
      mma_mxf8_e4m3_e4m3_acc<1>(s00, s01, s10, s11,
                                qa0[1], qa1[1], qa2[1], qa3[1],
                                *reinterpret_cast<const uint32_t*>(kw + 32),
                                *reinterpret_cast<const uint32_t*>(kw + 48), sfa_q0, sfb);
      mma_mxf8_e4m3_e4m3_acc<2>(s00, s01, s10, s11,
                                qa0[2], qa1[2], qa2[2], qa3[2],
                                *reinterpret_cast<const uint32_t*>(kw + 64),
                                *reinterpret_cast<const uint32_t*>(kw + 80), sfa_q0, sfb);
      mma_mxf8_e4m3_e4m3_acc<3>(s00, s01, s10, s11,
                                qa0[3], qa1[3], qa2[3], qa3[3],
                                *reinterpret_cast<const uint32_t*>(kw + 96),
                                *reinterpret_cast<const uint32_t*>(kw + 112), sfa_q0, sfb);
      if (warp_id < 2) {
        const uint32_t sfb_pe = (tid_g == 0) ? static_cast<uint32_t>(krow[592 + warp_id]) : 0u;
        const uint8_t* kw_pe = krow + 512 + warp_id * 32 + tid_g * 4;
        mma_mxf8_e4m3_e4m3_acc<0>(s00, s01, s10, s11,
                                  qp0, qp1, qp2, qp3,
                                  *reinterpret_cast<const uint32_t*>(kw_pe + 0),
                                  *reinterpret_cast<const uint32_t*>(kw_pe + 16), sfa_qp, sfb_pe);
      }
      const int32_t c0 = nt * 8 + tid_g * 2;
      my_scores[(warp_id * 16 + groupID) * kTileN + c0] = s00;
      my_scores[(warp_id * 16 + groupID) * kTileN + c0 + 1] = s01;
      my_scores[(warp_id * 16 + groupID + 8) * kTileN + c0] = s10;
      my_scores[(warp_id * 16 + groupID + 8) * kTileN + c0 + 1] = s11;
    }
    __syncthreads();

    /* 5c. Exact FP32 Cross-Warp Score Sum + Online Softmax (each warp owns 4 heads, 32 lanes = 32 KV tokens!). */
    const bool tok_ok = (lane < tile_n) && (s_valid[lane] != 0u);
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
      const int32_t h = warp_id * 4 + hi;
      const float score = tok_ok
                              ? ((my_scores[(0 * 16 + h) * kTileN + lane] +
                                  my_scores[(1 * 16 + h) * kTileN + lane] +
                                  my_scores[(2 * 16 + h) * kTileN + lane] +
                                  my_scores[(3 * 16 + h) * kTileN + lane]) *
                                 attn_scale)
                              : -FLT_MAX;
      const float tile_max = warp_reduce_max(score);
      const float prev_m = my_m_max[h];
      const float new_m = fmaxf(prev_m, tile_max);
      const float alpha = (prev_m > -FLT_MAX * 0.5f) ? __expf(prev_m - new_m) : 0.0f;
      const float p = (tok_ok && score > -FLT_MAX * 0.5f) ? __expf(score - new_m) : 0.0f;
      const float tile_l = warp_reduce_sum(p);
      my_p[h * kTileN + lane] = p;
      if (lane == 0) {
        my_m_max[h] = new_m;
        my_l_sum[h] = fmaf(my_l_sum[h], alpha, tile_l);
        my_alpha[h] = alpha;
      }
    }
    __syncthreads();

    /* 5d. Rescale running FP32 accumulators by online softmax alpha. */
    const float a_r0 = my_alpha[groupID];
    const float a_r1 = my_alpha[groupID + 8];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      acc0[c][0] *= a_r0; acc0[c][1] *= a_r0;
      acc1[c][0] *= a_r1; acc1[c][1] *= a_r1;
    }

    /* 5e. Zero-Bank-Conflict Warp-Transpose MXFP8 PV via SM120 Native Hardware MMA! */
    const int32_t half_g = groupID >> 2;
    const int32_t sub_r = groupID & 3;
    const int32_t k0 = tid_g * 4;
    const int32_t base_lane = (half_g << 4) + tid_g;
    const uint32_t sel_b = static_cast<uint32_t>(sub_r) | (static_cast<uint32_t>(sub_r + 4) << 4);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int32_t sf_idx = warp_id * 4 + kb;
      float p_lo[4], p_hi[4];
      float am0 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t k_lo = k0 + i;
        const int32_t k_hi = k_lo + 16;
        p_lo[i] = my_p[groupID * kTileN + k_lo] * ue8m0_to_float(s_kv[static_cast<size_t>(k_lo) * kRowStride + 576 + sf_idx]);
        p_hi[i] = my_p[groupID * kTileN + k_hi] * ue8m0_to_float(s_kv[static_cast<size_t>(k_hi) * kRowStride + 576 + sf_idx]);
        am0 = fmaxf(am0, fmaxf(fabsf(p_lo[i]), fabsf(p_hi[i])));
      }
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
      const uint8_t ep0 = ue8m0_from_amax(am0, 1.0f / 448.0f);
      const float ip0 = ue8m0_to_inv_float(ep0);
      const uint32_t pa0 = float4_to_e4m3x4_u32(p_lo[0] * ip0, p_lo[1] * ip0, p_lo[2] * ip0, p_lo[3] * ip0);
      const uint32_t pa2 = float4_to_e4m3x4_u32(p_hi[0] * ip0, p_hi[1] * ip0, p_hi[2] * ip0, p_hi[3] * ip0);

      float am1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t k_lo = k0 + i;
        const int32_t k_hi = k_lo + 16;
        p_lo[i] = my_p[(groupID + 8) * kTileN + k_lo] * ue8m0_to_float(s_kv[static_cast<size_t>(k_lo) * kRowStride + 576 + sf_idx]);
        p_hi[i] = my_p[(groupID + 8) * kTileN + k_hi] * ue8m0_to_float(s_kv[static_cast<size_t>(k_hi) * kRowStride + 576 + sf_idx]);
        am1 = fmaxf(am1, fmaxf(fabsf(p_lo[i]), fabsf(p_hi[i])));
      }
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
      const uint8_t ep1 = ue8m0_from_amax(am1, 1.0f / 448.0f);
      const float ip1 = ue8m0_to_inv_float(ep1);
      const uint32_t pa1 = float4_to_e4m3x4_u32(p_lo[0] * ip1, p_lo[1] * ip1, p_lo[2] * ip1, p_lo[3] * ip1);
      const uint32_t pa3 = float4_to_e4m3x4_u32(p_hi[0] * ip1, p_hi[1] * ip1, p_hi[2] * ip1, p_hi[3] * ip1);
      const uint32_t sfa_p = (tid_g == 0) ? static_cast<uint32_t>(ep0)
                                          : ((tid_g == 1) ? static_cast<uint32_t>(ep1) : 0u);
      constexpr uint32_t kSfbOne = 127u; /* UE8M0 1.0 */
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int32_t d_word_off = warp_id * 128 + kb * 32 + c * 8 + half_g * 4;
        const uint32_t w_lo = *reinterpret_cast<const uint32_t*>(
            s_kv + static_cast<size_t>(k0 + sub_r) * kRowStride + d_word_off);
        const uint32_t w_hi = *reinterpret_cast<const uint32_t*>(
            s_kv + static_cast<size_t>(k0 + 16 + sub_r) * kRowStride + d_word_off);

        const uint32_t l0 = __shfl_sync(0xFFFFFFFFu, w_lo, base_lane + 0);
        const uint32_t l1 = __shfl_sync(0xFFFFFFFFu, w_lo, base_lane + 4);
        const uint32_t l2 = __shfl_sync(0xFFFFFFFFu, w_lo, base_lane + 8);
        const uint32_t l3 = __shfl_sync(0xFFFFFFFFu, w_lo, base_lane + 12);
        const uint32_t vb0 = __byte_perm(__byte_perm(l0, l1, sel_b), __byte_perm(l2, l3, sel_b), 0x5410u);

        const uint32_t h0w = __shfl_sync(0xFFFFFFFFu, w_hi, base_lane + 0);
        const uint32_t h1w = __shfl_sync(0xFFFFFFFFu, w_hi, base_lane + 4);
        const uint32_t h2w = __shfl_sync(0xFFFFFFFFu, w_hi, base_lane + 8);
        const uint32_t h3w = __shfl_sync(0xFFFFFFFFu, w_hi, base_lane + 12);
        const uint32_t vb1 = __byte_perm(__byte_perm(h0w, h1w, sel_b), __byte_perm(h2w, h3w, sel_b), 0x5410u);

        const int32_t acc_idx = kb * 4 + c;
        mma_mxf8_e4m3_e4m3_acc<0>(acc0[acc_idx][0], acc0[acc_idx][1], acc1[acc_idx][0], acc1[acc_idx][1],
                                  pa0, pa1, pa2, pa3, vb0, vb1, sfa_p, kSfbOne);
      }
    }
    if (has_next) __syncthreads();
  }

  /* 6. Epilogue: either write Split-KV un-normalized F32 partials OR normalize & store final BF16. */
  if constexpr (kSplitKv) {
    if (local_tid < 16) {
      const size_t ml_idx = (static_cast<size_t>(t * num_heads + (h0 + local_tid)) * num_splits + split_id) * 2ULL;
      partial_ml[ml_idx + 0] = my_m_max[local_tid];
      partial_ml[ml_idx + 1] = my_l_sum[local_tid];
    }
    float* po0 = partial_o +
                 (static_cast<size_t>(t * num_heads + (h0 + groupID)) * num_splits + split_id) * 512ULL +
                 warp_id * 128;
    float* po1 = partial_o +
                 (static_cast<size_t>(t * num_heads + (h0 + groupID + 8)) * num_splits + split_id) * 512ULL +
                 warp_id * 128;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int32_t d = c * 8 + tid_g * 2;
      po0[d + 0] = acc0[c][0];
      po0[d + 1] = acc0[c][1];
      po1[d + 0] = acc1[c][0];
      po1[d + 1] = acc1[c][1];
    }
  } else {
    const float inv_l0 = (my_l_sum[groupID] > 0.0f) ? (1.0f / my_l_sum[groupID]) : 0.0f;
    const float inv_l1 = (my_l_sum[groupID + 8] > 0.0f) ? (1.0f / my_l_sum[groupID + 8]) : 0.0f;
    __nv_bfloat16* out_r0 = out_latent + (static_cast<size_t>(t) * num_heads + (h0 + groupID)) * 512 + warp_id * 128;
    __nv_bfloat16* out_r1 =
        out_latent + (static_cast<size_t>(t) * num_heads + (h0 + groupID + 8)) * 512 + warp_id * 128;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int32_t d = c * 8 + tid_g * 2;
      out_r0[d + 0] = __float2bfloat16_rn(acc0[c][0] * inv_l0);
      out_r0[d + 1] = __float2bfloat16_rn(acc0[c][1] * inv_l0);
      out_r1[d + 0] = __float2bfloat16_rn(acc1[c][0] * inv_l1);
      out_r1[d + 1] = __float2bfloat16_rn(acc1[c][1] * inv_l1);
    }
  }
}

/* Deterministic Split-KV Merge Kernel (1 block per (t, h), 256 threads = 2 dims/thread = 512 dims). */
__global__ void mla_splitkv_merge_512_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens,
    int32_t num_heads,
    int32_t num_splits,
    __nv_bfloat16* __restrict__ out_latent) {
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  if (th >= num_q_tokens * num_heads) return;
  const int32_t h = th % num_heads;
  const int32_t tid = static_cast<int32_t>(threadIdx.x); /* 0..255 */

  __shared__ float s_w[16];
  __shared__ float s_inv_l;

  if (tid == 0) {
    const size_t base_ml = static_cast<size_t>(th) * num_splits * 2ULL;
    float m_all = sinks_f32 ? sinks_f32[h] : -FLT_MAX;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = partial_ml[base_ml + static_cast<size_t>(s) * 2ULL + 1ULL];
      if (ls > 0.0f) {
        m_all = fmaxf(m_all, partial_ml[base_ml + static_cast<size_t>(s) * 2ULL]);
      }
    }
    float l_all = (sinks_f32 && m_all > -FLT_MAX * 0.5f) ? expf(sinks_f32[h] - m_all) : 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ms = partial_ml[base_ml + static_cast<size_t>(s) * 2ULL];
      const float ls = partial_ml[base_ml + static_cast<size_t>(s) * 2ULL + 1ULL];
      if (ls > 0.0f && m_all > -FLT_MAX * 0.5f) {
        const float w = expf(ms - m_all);
        s_w[s] = w;
        l_all = fmaf(ls, w, l_all);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  }
  __syncthreads();

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const float* base_o = partial_o + static_cast<size_t>(th) * num_splits * 512ULL;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      const float* po = base_o + static_cast<size_t>(s) * 512ULL;
      acc0 = fmaf(po[tid], w, acc0);
      acc1 = fmaf(po[tid + 256], w, acc1);
    }
  }
  const float inv_l = s_inv_l;
  __nv_bfloat16* dst = out_latent + static_cast<size_t>(th) * 512ULL;
  dst[tid] = __float2bfloat16_rn(acc0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv_l);
}

template <MlaAccessMode kMode>
static int32_t launch_mla_fp8_tc_512_64(
    cudaStream_t cs,
    const __nv_bfloat16* q_absorbed,
    const __nv_bfloat16* q_pe,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const uint8_t* kv_cache,
    const uint8_t* draft_kv_cache,
    const int32_t* q_positions,
    const int32_t* slots_dev,
    int32_t slots_row_stride,
    const float* sinks_f32,
    int32_t num_q_tokens,
    const int32_t* d_len_ptr,
    int32_t len_val,
    int32_t cap_val,
    int32_t num_heads,
    int32_t sliding_window,
    bool causal_draft,
    float attn_scale,
    __nv_bfloat16* out_latent,
    const uint64_t* d_tree_mask_ptr = nullptr) {
  const int32_t head_groups = num_heads / 16;
  const int32_t num_splits = pick_splitkv_splits(cs, num_q_tokens, num_heads);
  if (num_splits > 1) {
    const uint32_t blocks_x = static_cast<uint32_t>(num_q_tokens * head_groups);
    const dim3 grid(blocks_x, static_cast<uint32_t>(num_splits));
    const size_t smem = mla_sm120_smem_bytes(1);
    mla_fp8_tc_512_64_kernel<kMode, true, 1><<<grid, 128, smem, cs>>>(
        q_absorbed, q_pe, q_pe_head_stride, q_pe_token_stride,
        kv_cache, draft_kv_cache, q_positions, slots_dev, slots_row_stride, sinks_f32,
        num_q_tokens, d_len_ptr, len_val, cap_val, num_heads, sliding_window, causal_draft, attn_scale,
        num_splits, g_splitkv_partial_o, g_splitkv_partial_ml, out_latent, d_tree_mask_ptr);
    if (cudaGetLastError() != cudaSuccess) return -2;
    mla_splitkv_merge_512_kernel<<<static_cast<uint32_t>(num_q_tokens * num_heads), 256, 0, cs>>>(
        g_splitkv_partial_o, g_splitkv_partial_ml, sinks_f32, num_q_tokens, num_heads, num_splits, out_latent);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
  }
  /* M15 Multi-Warp-Group Prefill Dispatch (256 thr/block, 0 register spills, 2x fewer KV loads!):
   * Avoids kWGs=4 (512 thr -> 128-reg hardware ceiling forces STACK:48..72 local spills on SM120!). */
  if constexpr (kMode != MlaAccessMode::kDfly2Seg) {
    if (num_q_tokens >= 16 && (head_groups % 2) == 0) {
      const uint32_t blocks_x = static_cast<uint32_t>(num_q_tokens * (head_groups / 2));
      const size_t smem = mla_sm120_smem_bytes(2);
      mla_fp8_tc_512_64_kernel<kMode, false, 2><<<blocks_x, 256, smem, cs>>>(
          q_absorbed, q_pe, q_pe_head_stride, q_pe_token_stride,
          kv_cache, draft_kv_cache, q_positions, slots_dev, slots_row_stride, sinks_f32,
          num_q_tokens, d_len_ptr, len_val, cap_val, num_heads, sliding_window, causal_draft, attn_scale,
          1, nullptr, nullptr, out_latent, d_tree_mask_ptr);
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  const uint32_t blocks_x = static_cast<uint32_t>(num_q_tokens * head_groups);
  const size_t smem = mla_sm120_smem_bytes(1);
  mla_fp8_tc_512_64_kernel<kMode, false, 1><<<blocks_x, 128, smem, cs>>>(
      q_absorbed, q_pe, q_pe_head_stride, q_pe_token_stride,
      kv_cache, draft_kv_cache, q_positions, slots_dev, slots_row_stride, sinks_f32,
      num_q_tokens, d_len_ptr, len_val, cap_val, num_heads, sliding_window, causal_draft, attn_scale,
      1, nullptr, nullptr, out_latent, d_tree_mask_ptr);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

/* Generic FP8-Q x OCP-MXFP8 fallback for arbitrary unit-test shapes (kv_rank != 512 or H % 16 != 0). */
template <MlaAccessMode kMode>
__global__ void mla_lowbit_generic_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed,
    const __nv_bfloat16* __restrict__ q_pe,
    int32_t q_pe_head_stride,
    int32_t q_pe_token_stride,
    const uint8_t* __restrict__ kv_cache,
    const uint8_t* __restrict__ draft_kv_cache,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ slots_dev,
    int32_t slots_row_stride,
    const float* __restrict__ sinks_f32,
    int32_t num_q_tokens,
    const int32_t* __restrict__ d_len_ptr,
    int32_t len_val,
    int32_t cap_val,
    int32_t num_heads,
    int32_t kv_lora_rank,
    int32_t qk_rope_dim,
    size_t row_bytes,
    int32_t sliding_window,
    bool causal_draft,
    float attn_scale,
    __nv_bfloat16* __restrict__ out_latent,
    const uint64_t* __restrict__ d_tree_mask_ptr = nullptr) {
  const int32_t prog = static_cast<int32_t>(blockIdx.x);
  const int32_t t = prog / num_heads;
  const int32_t h = prog % num_heads;
  if (t >= num_q_tokens) return;

  int32_t k_start = 0, k_end = 0, hist_len = 0, draft_end = 0;
  uint64_t tree_mask = 0ULL;
  int32_t tree_base = 0;
  uint32_t tree_anc_packed = 0x76543210u;
  if constexpr (kMode == MlaAccessMode::kDenseCausal) {
    const int32_t kv_len = d_len_ptr ? *d_len_ptr : len_val;
    const int32_t q_pos = q_positions[t];
    tree_mask = (d_tree_mask_ptr && num_q_tokens <= 8) ? *d_tree_mask_ptr : 0ULL;
    tree_base = kv_len - num_q_tokens;
    if (tree_mask != 0ULL) {
      const uint32_t row_mask = static_cast<uint32_t>((tree_mask >> (t * 8)) & 0xFFu);
      uint32_t packed = 0u;
      int32_t n_anc = 0;
      for (int32_t tj = 0; tj < num_q_tokens; ++tj) {
        if ((row_mask >> tj) & 1u) {
          packed |= (static_cast<uint32_t>(tj & 0xF) << (n_anc * 4));
          ++n_anc;
        }
      }
      tree_anc_packed = packed;
      k_end = tree_base + n_anc;
    } else {
      k_end = min(kv_len, q_pos + 1);
    }
    if (sliding_window > 0 && q_pos >= sliding_window) k_start = q_pos - sliding_window + 1;
  } else if constexpr (kMode == MlaAccessMode::kSparseSlots) {
    k_end = len_val;
  } else {
    hist_len = d_len_ptr ? *d_len_ptr : len_val;
    if (!kv_cache || cap_val <= 0 || hist_len < 0) hist_len = 0;
    if (!slots_dev) hist_len = min(hist_len, cap_val);
    draft_end = causal_draft ? (t + 1) : num_q_tokens;
    k_end = hist_len + draft_end;
  }

  extern __shared__ float s_smem[];
  float* s_qa = s_smem;
  float* s_qp = s_qa + kv_lora_rank;
  float* s_acc = s_qp + qk_rope_dim;
  float* s_red = s_acc + kv_lora_rank;

  const __nv_bfloat16* qa_ptr = q_absorbed + (static_cast<size_t>(t) * num_heads + h) * kv_lora_rank;
  const __nv_bfloat16* qp_ptr = q_pe + static_cast<size_t>(t) * q_pe_token_stride +
                                static_cast<size_t>(h) * q_pe_head_stride;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
    s_qa[d] = __bfloat162float(qa_ptr[d]);
    s_acc[d] = 0.0f;
  }
  for (int32_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) {
    s_qp[d] = __bfloat162float(qp_ptr[d]);
  }
  __syncthreads();

  /* Round Q through per-32-block FP8 E4M3 so generic fallback matches FP8 compute semantics! */
  for (int32_t b = 0; b < (kv_lora_rank >> 5); ++b) {
    float amax = 0.0f;
    for (int32_t i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_qa[b * 32 + i]));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int32_t i = threadIdx.x; i < 32; i += blockDim.x) {
      s_qa[b * 32 + i] = e4m3_u8_to_float(float_to_e4m3_u8(s_qa[b * 32 + i] * inv)) * sc;
    }
  }
  for (int32_t b = 0; b < (qk_rope_dim >> 5); ++b) {
    float amax = 0.0f;
    for (int32_t i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_qp[b * 32 + i]));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int32_t i = threadIdx.x; i < 32; i += blockDim.x) {
      s_qp[b * 32 + i] = e4m3_u8_to_float(float_to_e4m3_u8(s_qp[b * 32 + i] * inv)) * sc;
    }
  }
  __syncthreads();

  auto decode_kvc = [&](const uint8_t* row, int32_t d) -> float {
    const float sf = ue8m0_to_float(row[kv_lora_rank + qk_rope_dim + (d >> 5)]);
    return e4m3_u8_to_float(row[d]) * sf;
  };
  auto decode_kpe = [&](const uint8_t* row, int32_t d) -> float {
    const float sf = ue8m0_to_float(row[kv_lora_rank + qk_rope_dim + (kv_lora_rank >> 5) + (d >> 5)]);
    return e4m3_u8_to_float(row[kv_lora_rank + d]) * sf;
  };

  float m_max = sinks_f32 ? sinks_f32[h] : -FLT_MAX;
  float l_sum = sinks_f32 ? 1.0f : 0.0f;
  const int32_t* sparse_row = (kMode == MlaAccessMode::kSparseSlots)
                                  ? (slots_dev + static_cast<size_t>(t) * slots_row_stride)
                                  : slots_dev;

  for (int32_t j = k_start; j < k_end; ++j) {
    const uint8_t* row = nullptr;
    if constexpr (kMode == MlaAccessMode::kDenseCausal) {
      const int32_t logical_j =
          (tree_mask != 0ULL && j >= tree_base)
              ? (tree_base + static_cast<int32_t>((tree_anc_packed >> ((j - tree_base) * 4)) & 0xFu))
              : j;
      const int32_t slot = (cap_val > 0) ? (logical_j % cap_val) : logical_j;
      row = kv_cache + static_cast<size_t>(slot) * row_bytes;
    } else if constexpr (kMode == MlaAccessMode::kSparseSlots) {
      const int32_t slot = sparse_row[j];
      if (slot < 0 || slot >= cap_val) continue;
      row = kv_cache + static_cast<size_t>(slot) * row_bytes;
    } else {
      if (j < hist_len) {
        const int32_t slot = sparse_row ? sparse_row[j] : j;
        if (slot < 0 || slot >= cap_val) continue;
        row = kv_cache + static_cast<size_t>(slot) * row_bytes;
      } else {
        row = draft_kv_cache + static_cast<size_t>(j - hist_len) * row_bytes;
      }
    }

    float partial = 0.0f;
    for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
      partial += s_qa[d] * decode_kvc(row, d);
    }
    for (int32_t d = threadIdx.x; d < qk_rope_dim; d += blockDim.x) {
      partial += s_qp[d] * decode_kpe(row, d);
    }
    const float score = block_reduce_sum(partial, s_red) * attn_scale;
    const float new_max = fmaxf(m_max, score);
    const float alpha = (m_max > -FLT_MAX * 0.5f) ? expf(m_max - new_max) : 0.0f;
    const float p = expf(score - new_max);
    l_sum = l_sum * alpha + p;
    m_max = new_max;
    for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
      s_acc[d] = s_acc[d] * alpha + p * decode_kvc(row, d);
    }
    __syncthreads();
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  __nv_bfloat16* out_ptr = out_latent + (static_cast<size_t>(t) * num_heads + h) * kv_lora_rank;
  for (int32_t d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
    out_ptr[d] = __float2bfloat16_rn(s_acc[d] * inv_l);
  }
}

/* ============================================================================
 * 4. Compressed Indexer OCP MXFP4 (64B FP4 E2M1 + 4B UE8M0) + SM120 FP8-Q Scoring
 * ============================================================================ */

// Small decode grids have too few CTAs to hide strided projection
// loads. Each warp stages one contiguous 32-column slice per iteration.
// Padding makes the transposed read conflict-free. Reuse both projections
// across the tokens, keeping each dot in its original ascending K order.
template <int R>
__device__ __forceinline__ float pool_indexer_tile(
    const float* val, const float* gate, const float* ape, const float (*raw)[128], int d) {
  __shared__ float sv[128][33], sg[128][33];
  float v[R]{}, gt[R]{};
#pragma unroll 1
  for (int k0 = 0; k0 < 128; k0 += 32) {
    if (k0 != 0) __syncthreads();
#pragma unroll 4
    for (int row = d >> 5; row < 128; row += 4) {
      const int col = d & 31;
      const int idx = row * 128 + k0 + col;
      sv[row][col] = val[idx];
      sg[row][col] = gate[idx];
    }
    __syncthreads();
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const float wv = sv[d][j], wg = sg[d][j];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float x = raw[r][k0 + j];
        v[r] = fmaf(x, wv, v[r]);
        gt[r] = fmaf(x, wg, gt[r]);
      }
    }
  }
  float max_g = -FLT_MAX;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    gt[r] += ape[r * 128 + d];
    max_g = fmaxf(max_g, gt[r]);
  }
  float sum_e = 0.f;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    gt[r] = expf(gt[r] - max_g);
    sum_e += gt[r];
  }
  const float inv_e = sum_e > 0.f ? 1.f / sum_e : 0.f;
  float pooled = 0.f;
#pragma unroll
  for (int r = 0; r < R; ++r) pooled = fmaf(v[r], gt[r] * inv_e, pooled);
  return pooled;
}

template <int R, bool kMRoPE>
__global__ void indexer_pool_groups_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ raw_token_keys, /* [num_groups, ratio, 128] */
    const float* __restrict__ key_val_proj,           /* [128, 128] */
    const float* __restrict__ key_gate_proj,          /* [128, 128] */
    const float* __restrict__ intra_group_ape,        /* [ratio, 128] */
    const __nv_bfloat16* __restrict__ key_norm,       /* [128] */
    const int32_t* __restrict__ group_positions,      /* [num_groups] or [num_groups, 3] */
    int32_t num_groups,
    int32_t ratio,
    int32_t mrope_s1,
    int32_t mrope_s2,
    float eps,
    float rope_theta,
    uint8_t* __restrict__ out_fp4,                    /* [num_groups, 64] */
    uint8_t* __restrict__ out_ue8m0) {                /* [num_groups, 4] */
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  if (g >= num_groups) return;
  const int32_t d = static_cast<int32_t>(threadIdx.x); /* 0..127 */

  __shared__ float s_raw[R ? R : 16][128];
  __shared__ float s_normed[128];
  __shared__ float s_rot[128];
  __shared__ float s_red[32];

  const __nv_bfloat16* grp_base = raw_token_keys + static_cast<size_t>(g) * ratio * 128;
  for (int32_t r = 0; r < ratio; ++r) {
    s_raw[r][d] = __bfloat162float(grp_base[static_cast<size_t>(r) * 128 + d]);
  }
  __syncthreads();

  float pooled = 0.f;
  if constexpr (R) {
    pooled = pool_indexer_tile<R>(key_val_proj, key_gate_proj, intra_group_ape, s_raw, d);
  } else {
    __shared__ float s_vals[16][128];
    __shared__ float s_gates[16][128];
    const float* wv = key_val_proj + static_cast<size_t>(d) * 128;
    const float* wg = key_gate_proj + static_cast<size_t>(d) * 128;
    float max_g = -FLT_MAX;
    for (int32_t r = 0; r < ratio; ++r) {
      float v = 0.0f, gt = 0.0f;
      for (int32_t k = 0; k < 128; ++k) {
        const float x = s_raw[r][k];
        v = fmaf(x, wv[k], v);
        gt = fmaf(x, wg[k], gt);
      }
      gt += intra_group_ape[static_cast<size_t>(r) * 128 + d];
      s_vals[r][d] = v;
      s_gates[r][d] = gt;
      max_g = fmaxf(max_g, gt);
    }
    float sum_e = 0.0f;
    for (int32_t r = 0; r < ratio; ++r) {
      const float w = expf(s_gates[r][d] - max_g);
      s_gates[r][d] = w;
      sum_e += w;
    }
    const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (int32_t r = 0; r < ratio; ++r) {
      pooled = fmaf(s_vals[r][d], s_gates[r][d] * inv_e, pooled);
    }
  }

  const float inv_rms = rsqrtf(block_reduce_sum(pooled * pooled, s_red) / 128.0f + eps);
  s_normed[d] = pooled * inv_rms * __bfloat162float(key_norm[d]);
  __syncthreads();

  if (d < 64) {
    s_rot[d] = s_normed[d];
  } else {
    const int32_t pair = (d - 64) >> 1;
    const bool is_odd = ((d - 64) & 1) != 0;
    int32_t pos_i = 0;
    if constexpr (kMRoPE) {
      const int32_t* p3 = group_positions + static_cast<size_t>(g) * 3;
      pos_i = loom_kernel_cuda::mrope_select_pos(p3[0], p3[1], p3[2], pair, mrope_s1, mrope_s2);
    } else {
      pos_i = group_positions[g];
    }
    float s, c;
    loom_kernel_cuda::rope_sincos_f64_nospill(static_cast<double>(pos_i), rope_theta, pair, 64, &s, &c);
    const float x0 = s_normed[64 + 2 * pair];
    const float x1 = s_normed[64 + 2 * pair + 1];
    s_rot[d] = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
  }
  __syncthreads();

  /* Quantize 128 dims into 4 OCP MXFP4 blocks (block=32, 1 warp per block = 4 warps total!). */
  const int32_t warp = d >> 5; /* 0..3 */
  const int32_t lane = d & 31;
  const float v = s_rot[d];
  const float amax = warp_reduce_max(fabsf(v));
  const uint8_t ue = ue8m0_from_amax(amax, 1.0f / 6.0f);
  const float inv_sc = ue8m0_to_inv_float(ue);
  const float qv = v * inv_sc;
  const float qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
  if ((lane & 1) == 0) {
    out_fp4[static_cast<size_t>(g) * 64 + warp * 16 + (lane >> 1)] = float2_to_e2m1x2_u8(qv, qv_hi);
  }
  if (lane == 0) {
    out_ue8m0[static_cast<size_t>(g) * 4 + warp] = ue;
  }
}

/* SM120 FP8-Q x OCP-MXFP4-K Compressed Indexer Scoring Kernel:
 * Quantizes Q[num_heads, 128] into FP8 E4M3 (per 32-elem block) in SMEM,
 * then scores 8 groups/warp with native `mma.sync.aligned.m16n8k32.e4m3.e4m3.f32` (for H%16==0)
 * or vectorized FP8-Q x MXFP4-K warp dots (for arbitrary num_heads like H=4 in unit tests)! */
__global__ void indexer_score_groups_mxfp4_tc_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,      /* [num_q, num_heads, 128] */
    const float* __restrict__ head_weights_f32,    /* [num_q, num_heads] */
    const uint8_t* __restrict__ group_keys_fp4,    /* [total_groups, 64] */
    const uint8_t* __restrict__ group_keys_ue8m0,  /* [total_groups, 4] */
    const int32_t* __restrict__ q_positions,       /* [num_q] */
    int32_t num_q,
    int32_t num_heads,
    int32_t total_groups,
    int32_t ratio,
    float* __restrict__ scores_out) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (t >= num_q) return;

  const int32_t q_pos = q_positions[t];
  const int32_t upper = (q_pos >= 0) ? min(total_groups, q_pos / ratio) : 0;
  if (static_cast<int32_t>(blockIdx.x) * 64 >= upper) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5; /* 0..7 -> 8 warps/block, each warp scores 8 groups = 64 groups/block! */
  const int32_t lane = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t g_step = static_cast<int32_t>(gridDim.x) * 64;

  extern __shared__ uint8_t s_raw_smem[];
  /* SMEM layout:
   *   s_q_e4m3[num_heads * 128] uint8_t  (8 KiB for H=64!)
   *   s_q_ue8m0[num_heads * 4]  uint8_t  (packed as uint32_t[num_heads] for native mxf8f6f4!)
   *   s_w[num_heads]            float    (256 B) */
  uint8_t* s_q_e4m3 = s_raw_smem;
  const size_t q_bytes = (static_cast<size_t>(num_heads) * 128ULL + 15ULL) & ~15ULL;
  uint8_t* s_q_ue8m0 = s_q_e4m3 + q_bytes;
  const size_t q_sf_bytes = (static_cast<size_t>(num_heads) * 4ULL + 15ULL) & ~15ULL;
  float* s_w = reinterpret_cast<float*>(s_q_ue8m0 + q_sf_bytes);

  const __nv_bfloat16* qt = q_bf16 + static_cast<size_t>(t) * num_heads * 128;
  const int32_t total_q_blks = num_heads * 4;
  for (int32_t qb = warp_id; qb < total_q_blks; qb += 8) {
    const float v = __bfloat162float(__ldg(qt + static_cast<size_t>(qb) * 32 + lane));
    const float amax = warp_reduce_max(fabsf(v));
    const uint8_t ue = ue8m0_from_amax(amax, 1.0f / 448.0f);
    const float inv = ue8m0_to_inv_float(ue);
    s_q_e4m3[static_cast<size_t>(qb) * 32 + lane] = float_to_e4m3_u8(v * inv);
    if (lane == 0) s_q_ue8m0[qb] = ue;
  }
  const float w_scale = rsqrtf(static_cast<float>(num_heads) * 128.0f);
  for (int32_t h = tid; h < num_heads; h += blockDim.x) {
    s_w[h] = head_weights_f32[static_cast<size_t>(t) * num_heads + h] * w_scale;
  }
  __syncthreads();

  const uint32_t* s_q_ue_u32 = reinterpret_cast<const uint32_t*>(s_q_ue8m0);
  /* Grid-stride over groups: quantizes & loads 8 KiB s_q ONCE per CTA instead of 4096x at 1M context! */
  for (int32_t g_base = static_cast<int32_t>(blockIdx.x) * 64 + warp_id * 8; g_base < upper; g_base += g_step) {
    /* M15 SM120 Native mxf8f6f4.block_scale.scale_vec::1X (E4M3 Q x E2M1 K + UE8M0 hardware scaling!):
     * Load 8 MXFP4 groups per warp -> ZERO LUT, ZERO ue8m0_to_float, ZERO scale shfls, ZERO fmaf! */
    const int32_t g_tok = g_base + groupID;
    uint32_t kb0[4], kb1[4];
    uint32_t sfb = 0u;
    if (g_tok < upper) {
      const uint8_t* g_fp4 = group_keys_fp4 + static_cast<size_t>(g_tok) * 64;
      if (tid_g == 0) {
        sfb = *reinterpret_cast<const uint32_t*>(group_keys_ue8m0 + static_cast<size_t>(g_tok) * 4);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int32_t off = b * 16 + tid_g * 2;
        kb0[b] = fp4x4_to_b8_e2m1x4(g_fp4[off], g_fp4[off + 1]);
        kb1[b] = fp4x4_to_b8_e2m1x4(g_fp4[off + 8], g_fp4[off + 9]);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        kb0[b] = 0u; kb1[b] = 0u;
      }
    }

    float acc_g[2] = {0.0f, 0.0f};
    for (int32_t h0 = 0; h0 < num_heads; h0 += 16) {
      float dot00 = 0.0f, dot01 = 0.0f, dot10 = 0.0f, dot11 = 0.0f;
      const int32_t r0 = h0 + groupID;
      const int32_t r1 = h0 + groupID + 8;
      const uint32_t sfa = (tid_g == 0) ? ((r0 < num_heads) ? s_q_ue_u32[r0] : 0u)
                                        : ((tid_g == 1) ? ((r1 < num_heads) ? s_q_ue_u32[r1] : 0u) : 0u);
      const uint8_t* qr0 = (r0 < num_heads) ? (s_q_e4m3 + static_cast<size_t>(r0) * 128 + tid_g * 4) : nullptr;
      const uint8_t* qr1 = (r1 < num_heads) ? (s_q_e4m3 + static_cast<size_t>(r1) * 128 + tid_g * 4) : nullptr;
      auto load_a = [&](int b, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
        a0 = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + b * 32) : 0u;
        a2 = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + b * 32 + 16) : 0u;
        a1 = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + b * 32) : 0u;
        a3 = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + b * 32 + 16) : 0u;
      };
      uint32_t a0, a1, a2, a3;
      load_a(0, a0, a1, a2, a3); mma_mxf8_e4m3_e2m1_acc<0>(dot00, dot01, dot10, dot11, a0, a1, a2, a3, kb0[0], kb1[0], sfa, sfb);
      load_a(1, a0, a1, a2, a3); mma_mxf8_e4m3_e2m1_acc<1>(dot00, dot01, dot10, dot11, a0, a1, a2, a3, kb0[1], kb1[1], sfa, sfb);
      load_a(2, a0, a1, a2, a3); mma_mxf8_e4m3_e2m1_acc<2>(dot00, dot01, dot10, dot11, a0, a1, a2, a3, kb0[2], kb1[2], sfa, sfb);
      load_a(3, a0, a1, a2, a3); mma_mxf8_e4m3_e2m1_acc<3>(dot00, dot01, dot10, dot11, a0, a1, a2, a3, kb0[3], kb1[3], sfa, sfb);

      const float w0 = (r0 < num_heads) ? s_w[r0] : 0.0f;
      const float w1 = (r1 < num_heads) ? s_w[r1] : 0.0f;
      acc_g[0] = fmaf(w0, fmaxf(0.0f, dot00), fmaf(w1, fmaxf(0.0f, dot10), acc_g[0]));
      acc_g[1] = fmaf(w0, fmaxf(0.0f, dot01), fmaf(w1, fmaxf(0.0f, dot11), acc_g[1]));
    }

    /* Reduce acc_g across the 8 groupID rows (lanes lane^4, lane^8, lane^16 share the same tid_g!). */
    acc_g[0] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[0], 4);
    acc_g[0] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[0], 8);
    acc_g[0] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[0], 16);
    acc_g[1] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[1], 4);
    acc_g[1] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[1], 8);
    acc_g[1] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[1], 16);

    if (groupID == 0) {
      const int32_t g0 = g_base + tid_g * 2;
      const int32_t g1 = g0 + 1;
      if (g0 < upper) scores_out[static_cast<size_t>(t) * total_groups + g0] = acc_g[0];
      if (g1 < upper) scores_out[static_cast<size_t>(t) * total_groups + g1] = acc_g[1];
    }
  }
}

/* Exact radix top-K + ascending bitonic sort group expansion (mirrors indexer_select_expand_kernel). */
__global__ void indexer_select_expand_mxfp4_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ q_positions,
    int32_t num_q,
    int32_t total_groups,
    int32_t ratio,
    int32_t group_budget,
    int32_t sort_p2,
    int32_t* __restrict__ out_topk_logical) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_q) return;

  const int32_t out_width = (group_budget + 1) * ratio;
  int32_t* out_row = out_topk_logical + static_cast<size_t>(t) * out_width;
  const int32_t q_pos = q_positions[t];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (q_pos < 0) {
    for (int32_t i = tid; i < out_width; i += blockDim.x) out_row[i] = -1;
    return;
  }

  const int32_t upper = min(total_groups, q_pos / ratio);
  if (upper <= group_budget) {
    const int32_t history_end = upper * ratio;
    const int32_t tail_start = (q_pos / ratio) * ratio;
    const int32_t tail_n = q_pos - tail_start + 1;
    const int32_t filled = history_end + tail_n;
    for (int32_t i = tid; i < out_width; i += blockDim.x) {
      if (i < history_end) out_row[i] = i;
      else if (i < filled) out_row[i] = tail_start + (i - history_end);
      else out_row[i] = -1;
    }
    return;
  }

  extern __shared__ int32_t s_sel_smem[];
  int32_t* s_selected = s_sel_smem;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int32_t s_rem_k;
  __shared__ int32_t s_count;

  const float* scores_row = scores + static_cast<size_t>(t) * total_groups;
  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  int32_t rem_k = group_budget;

  const int32_t lane = tid & 31;
  const int32_t up_aligned = (upper + 255) & ~255;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t base = 0; base < up_aligned; base += 256) {
      const int32_t g = base + tid;
      bool match = false;
      uint32_t bucket = 0u;
      if (g < upper) {
        const uint32_t key = float_to_sortable_u32(__ldg(scores_row + g));
        if ((key & mask) == prefix) {
          match = true;
          bucket = (key >> shift) & 0xFFu;
        }
      }
      const uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
      if (match) {
#if __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(active, bucket);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
          atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(peers)));
        }
#else
        (void)active;
        atomicAdd(&s_hist[bucket], 1u);
#endif
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (rem_k <= static_cast<int32_t>(c)) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        rem_k -= static_cast<int32_t>(c);
      }
      s_prefix = prefix | (chosen << shift);
      s_rem_k = rem_k;
    }
    __syncthreads();
    prefix = s_prefix;
    rem_k = s_rem_k;
    mask |= (0xFFu << shift);
  }

  const uint32_t threshold_key = prefix;
  if (tid == 0) s_count = 0;
  __syncthreads();
  for (int32_t g = tid; g < upper; g += blockDim.x) {
    if (float_to_sortable_u32(scores_row[g]) > threshold_key) {
      const int32_t pos = atomicAdd(&s_count, 1);
      if (pos < group_budget) s_selected[pos] = g;
    }
  }
  __syncthreads();
  /* Deterministic ascending-g tie-breaking at threshold_key (ZERO warp-race atomicAdd!). */
  for (int32_t base = 0; base < upper && s_count < group_budget; base += 256) {
    const int32_t g = base + tid;
    const bool match = (g < upper) && (float_to_sortable_u32(scores_row[g]) == threshold_key);
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, match);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    if (lane == 0) s_hist[warp] = static_cast<uint32_t>(__popc(wmask));
    __syncthreads();
    if (tid == 0) {
      uint32_t run = static_cast<uint32_t>(s_count);
      for (int w = 0; w < 8; ++w) {
        const uint32_t c = s_hist[w];
        s_hist[w] = run;
        run += c;
      }
      s_count = static_cast<int32_t>(run);
    }
    __syncthreads();
    if (match) {
      const int32_t pos = static_cast<int32_t>(s_hist[warp]) + __popc(wmask & ((1u << lane) - 1u));
      if (pos < group_budget) s_selected[pos] = g;
    }
    __syncthreads();
  }
  for (int32_t i = group_budget + tid; i < sort_p2; i += blockDim.x) s_selected[i] = 2147483647;
  __syncthreads();

  for (int32_t k = 2; k <= sort_p2; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < sort_p2; i += blockDim.x) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_selected[i];
          const int32_t b = s_selected[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            s_selected[i] = b;
            s_selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  const int32_t history_tokens = group_budget * ratio;
  for (int32_t i = tid; i < history_tokens; i += blockDim.x) {
    const int32_t g = s_selected[i / ratio];
    out_row[i] = (g >= 0 && g < upper) ? (g * ratio + (i % ratio)) : -1;
  }
  const int32_t tail_start = (q_pos / ratio) * ratio;
  const int32_t tail_n = q_pos - tail_start + 1;
  for (int32_t j = tid; j < ratio; j += blockDim.x) {
    out_row[history_tokens + j] = (j < tail_n) ? (tail_start + j) : -1;
  }
}

template <MlaAccessMode Mode>
static int32_t dispatch_mla_mxfp8_impl(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16,
    int32_t q_pe_head_stride, int32_t q_pe_token_stride,
    const void* kv0_mxfp8, const void* kv1_mxfp8,
    const int32_t* q_positions_dev, const int32_t* slots_dev, int32_t slots_row_stride,
    const float* sinks_f32, int32_t num_q_tokens, const int32_t* d_len, int32_t len_val,
    int32_t cap_or_ring, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t sliding_window, bool causal_draft, float attn_scale, void* out_latent_bf16,
    const uint64_t* d_tree_mask = nullptr) {
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (kv_lora_rank == 512 && qk_rope_dim == 64 && (num_heads % 16) == 0) {
    return launch_mla_fp8_tc_512_64<Mode>(
        cs, static_cast<const __nv_bfloat16*>(q_absorbed_bf16), static_cast<const __nv_bfloat16*>(q_pe_bf16),
        q_pe_head_stride, q_pe_token_stride, static_cast<const uint8_t*>(kv0_mxfp8),
        static_cast<const uint8_t*>(kv1_mxfp8), q_positions_dev, slots_dev, slots_row_stride, sinks_f32,
        num_q_tokens, d_len, len_val, cap_or_ring, num_heads, sliding_window, causal_draft, attn_scale,
        static_cast<__nv_bfloat16*>(out_latent_bf16), d_tree_mask);
  }
  ensure_splitkv_workspace_if_not_capturing(cs);
  const size_t row_bytes = loom_mxfp8_kv_row_bytes(kv_lora_rank, qk_rope_dim);
  const size_t smem = static_cast<size_t>(2 * kv_lora_rank + qk_rope_dim + 32) * sizeof(float);
  mla_lowbit_generic_kernel<Mode><<<static_cast<uint32_t>(num_q_tokens * num_heads), 128, smem, cs>>>(
      static_cast<const __nv_bfloat16*>(q_absorbed_bf16), static_cast<const __nv_bfloat16*>(q_pe_bf16),
      q_pe_head_stride, q_pe_token_stride, static_cast<const uint8_t*>(kv0_mxfp8),
      static_cast<const uint8_t*>(kv1_mxfp8), q_positions_dev, slots_dev, slots_row_stride, sinks_f32,
      num_q_tokens, d_len, len_val, cap_or_ring, num_heads, kv_lora_rank, qk_rope_dim, row_bytes,
      sliding_window, causal_draft, attn_scale, static_cast<__nv_bfloat16*>(out_latent_bf16), d_tree_mask);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

__global__ void hisparse_map_slots_gpu_kernel(
    const int32_t* __restrict__ topk_logical, const int32_t* __restrict__ logical_to_slot,
    int32_t num_entries, int32_t host_cap, int32_t* __restrict__ out_active_slots,
    int32_t* __restrict__ out_miss_count) {
  const int32_t tid = threadIdx.x;
  int32_t local_miss = 0;
  for (int32_t i = tid; i < num_entries; i += blockDim.x) {
    const int32_t p = topk_logical[i];
    if (p >= 0 && p < host_cap) {
      const int32_t s = logical_to_slot[p];
      out_active_slots[i] = s;
      if (s < 0) ++local_miss;
    } else {
      out_active_slots[i] = -1;
    }
  }
  constexpr unsigned mask = 0xFFFFFFFFu;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_miss += __shfl_down_sync(mask, local_miss, off);
  __shared__ int32_t s_warp[8];
  const int32_t lane = tid & 31, warp = tid >> 5;
  if (lane == 0) s_warp[warp] = local_miss;
  __syncthreads();
  if (warp == 0) {
    int32_t v = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
    if (lane == 0) out_miss_count[0] = v;
  }
}

__global__ void hisparse_update_slot_map_gpu_kernel(
    int32_t* __restrict__ logical_to_slot, const int32_t* __restrict__ patch_pos,
    const int32_t* __restrict__ patch_slot, int32_t num_patches, int32_t host_cap) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_patches) return;
  const int32_t p = patch_pos[i];
  if (p >= 0 && p < host_cap) logical_to_slot[p] = patch_slot[i];
}

}  // namespace

/* ============================================================================
 * 5. Internal CUDA Entry Points (wired via LoomExtHy4Ops)
 * ============================================================================ */

extern "C" {

int32_t loom_cuda_kv_norm_rope_write_mxfp8_devpos(
    void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* positions_dev,
    const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t ring_cap, float eps, float rope_theta, void* dst_mxfp8_rows) {
  if (!kv_a_bf16 || !kv_norm_w_bf16 || !positions_dev || !dst_mxfp8_rows ||
      num_tokens <= 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0 ||
      (kv_lora_rank % 32) != 0 || (qk_rope_dim % 32) != 0) return -1;
  ensure_splitkv_workspace_if_not_capturing(reinterpret_cast<cudaStream_t>(stream));
  const size_t row_bytes = loom_mxfp8_kv_row_bytes(kv_lora_rank, qk_rope_dim);
  const size_t smem = static_cast<size_t>(kv_lora_rank + qk_rope_dim + 32) * sizeof(float);
  kv_norm_rope_write_mxfp8_devpos_kernel<false><<<static_cast<uint32_t>(num_tokens), 256, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(kv_a_bf16), static_cast<const __nv_bfloat16*>(kv_norm_w_bf16),
      positions_dev, d_pos0, num_tokens, kv_lora_rank, qk_rope_dim, ring_cap, row_bytes,
      0, 0, eps, rope_theta, static_cast<uint8_t*>(dst_mxfp8_rows));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_kv_norm_mrope_write_mxfp8_devpos(
    void* stream, const void* kv_a_bf16, const void* kv_norm_w_bf16, const int32_t* mrope_pos3_dev,
    const int32_t* d_pos0, int32_t num_tokens, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t ring_cap, int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta,
    void* dst_mxfp8_rows) {
  if (!kv_a_bf16 || !kv_norm_w_bf16 || !mrope_pos3_dev || !dst_mxfp8_rows ||
      num_tokens <= 0 || kv_lora_rank <= 0 || qk_rope_dim <= 0 ||
      kv_lora_rank > 4096 || qk_rope_dim > 512 ||
      (kv_lora_rank % 32) != 0 || (qk_rope_dim % 32) != 0 ||
      ring_cap < 0 || (ring_cap > 0 && ring_cap < num_tokens) ||
      mrope_s1 < 0 || mrope_s2 < 0 ||
      !(eps > 0.0f) || !std::isfinite(eps) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return -1;
  ensure_splitkv_workspace_if_not_capturing(reinterpret_cast<cudaStream_t>(stream));
  const size_t row_bytes = loom_mxfp8_kv_row_bytes(kv_lora_rank, qk_rope_dim);
  const size_t smem = (static_cast<size_t>(kv_lora_rank) + static_cast<size_t>(qk_rope_dim) + 32ULL) * sizeof(float);
  kv_norm_rope_write_mxfp8_devpos_kernel<true><<<static_cast<uint32_t>(num_tokens), 256, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(kv_a_bf16), static_cast<const __nv_bfloat16*>(kv_norm_w_bf16),
      mrope_pos3_dev, d_pos0, num_tokens, kv_lora_rank, qk_rope_dim, ring_cap, row_bytes,
      mrope_s1, mrope_s2, eps, rope_theta, static_cast<uint8_t*>(dst_mxfp8_rows));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_mla_absorbed_attn_mxfp8_tree(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* kv_mxfp8_cache, const int32_t* q_positions_dev,
    const float* sinks_f32, int32_t num_q_tokens, const int32_t* d_kv_len, int32_t kv_len_val,
    int32_t ring_cap, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t sliding_window, float attn_scale, const uint64_t* d_tree_mask, void* out_latent_bf16) {
  if (!q_absorbed_bf16 || !q_pe_bf16 || !kv_mxfp8_cache || !q_positions_dev || !out_latent_bf16 ||
      num_q_tokens <= 0 || num_heads <= 0 || (kv_lora_rank % 32) != 0 || (qk_rope_dim % 32) != 0) return -1;
  return dispatch_mla_mxfp8_impl<MlaAccessMode::kDenseCausal>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride,
      kv_mxfp8_cache, nullptr, q_positions_dev, nullptr, 0, sinks_f32, num_q_tokens, d_kv_len,
      kv_len_val, ring_cap, num_heads, kv_lora_rank, qk_rope_dim, sliding_window, false, attn_scale,
      out_latent_bf16, d_tree_mask);
}

int32_t loom_cuda_mla_absorbed_attn_mxfp8_devlen(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* kv_mxfp8_cache, const int32_t* q_positions_dev,
    const float* sinks_f32, int32_t num_q_tokens, const int32_t* d_kv_len, int32_t kv_len_val,
    int32_t ring_cap, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    int32_t sliding_window, float attn_scale, void* out_latent_bf16) {
  return loom_cuda_mla_absorbed_attn_mxfp8_tree(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride, kv_mxfp8_cache,
      q_positions_dev, sinks_f32, num_q_tokens, d_kv_len, kv_len_val, ring_cap, num_heads,
      kv_lora_rank, qk_rope_dim, sliding_window, attn_scale, nullptr, out_latent_bf16);
}

int32_t loom_cuda_hisparse_scatter_kv_mxfp8(
    void* stream, const void* src_mxfp8_rows, const int32_t* miss_gpu_slots_dev,
    int32_t miss_count, int32_t row_bytes, void* dst_hot_mxfp8_rows) {
  if (miss_count <= 0) return 0;
  if (!src_mxfp8_rows || !miss_gpu_slots_dev || !dst_hot_mxfp8_rows || row_bytes <= 0 || (row_bytes % 16) != 0) return -1;
  hisparse_scatter_kv_mxfp8_kernel<<<static_cast<uint32_t>(miss_count), 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(src_mxfp8_rows), miss_gpu_slots_dev, miss_count, row_bytes,
      static_cast<uint8_t*>(dst_hot_mxfp8_rows));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_mla_absorbed_sparse_attn_mxfp8(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* gpu_hot_kv_mxfp8, const int32_t* active_gpu_slots_dev,
    int32_t slots_row_stride, const float* sinks_f32, int32_t num_q_tokens, int32_t k_tokens,
    int32_t hot_capacity, int32_t num_heads, int32_t kv_lora_rank, int32_t qk_rope_dim,
    float attn_scale, void* out_latent_bf16) {
  if (!q_absorbed_bf16 || !q_pe_bf16 || !gpu_hot_kv_mxfp8 || !active_gpu_slots_dev || !out_latent_bf16 ||
      num_q_tokens <= 0 || k_tokens <= 0 || hot_capacity <= 0 || num_heads <= 0 ||
      (kv_lora_rank % 32) != 0 || (qk_rope_dim % 32) != 0) return -1;
  return dispatch_mla_mxfp8_impl<MlaAccessMode::kSparseSlots>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride,
      gpu_hot_kv_mxfp8, nullptr, nullptr, active_gpu_slots_dev, slots_row_stride, sinks_f32,
      num_q_tokens, nullptr, k_tokens, hot_capacity, num_heads, kv_lora_rank, qk_rope_dim,
      0, false, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_mla_absorbed_dfly_attn_mxfp8_devlen(
    void* stream, const void* q_absorbed_bf16, const void* q_pe_bf16, int32_t q_pe_head_stride,
    int32_t q_pe_token_stride, const void* hist_kv_mxfp8, const int32_t* hist_slots_dev,
    const int32_t* d_hist_len, int32_t hist_len_val, int32_t hist_cap, const void* draft_kv_mxfp8,
    const float* sinks_f32, int32_t num_q_tokens, int32_t num_heads, int32_t kv_lora_rank,
    int32_t qk_rope_dim, bool causal_draft, float attn_scale, void* out_latent_bf16) {
  if (!q_absorbed_bf16 || !q_pe_bf16 || !draft_kv_mxfp8 || !out_latent_bf16 ||
      num_q_tokens <= 0 || num_heads <= 0 || (kv_lora_rank % 32) != 0 || (qk_rope_dim % 32) != 0) return -1;
  return dispatch_mla_mxfp8_impl<MlaAccessMode::kDfly2Seg>(
      stream, q_absorbed_bf16, q_pe_bf16, q_pe_head_stride, q_pe_token_stride,
      hist_kv_mxfp8, draft_kv_mxfp8, nullptr, hist_slots_dev, 0, sinks_f32,
      num_q_tokens, d_hist_len, hist_len_val, hist_cap, num_heads, kv_lora_rank, qk_rope_dim,
      0, causal_draft, attn_scale, out_latent_bf16);
}

int32_t loom_cuda_indexer_pool_groups_mxfp4(
    void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32,
    const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16,
    const int32_t* group_positions_dev, int32_t num_groups, int32_t ratio, float eps,
    float rope_theta, void* out_group_keys_fp4, void* out_group_keys_ue8m0) {
  if (num_groups <= 0) return 0;
  if (!raw_token_keys_bf16 || !key_val_proj_f32 || !key_gate_proj_f32 || !intra_group_ape_f32 ||
      !key_norm_bf16 || !group_positions_dev || !out_group_keys_fp4 || !out_group_keys_ue8m0 ||
      ratio <= 0 || ratio > 16) return -1;
  auto launch = [&]<int R>() {
    indexer_pool_groups_mxfp4_kernel<R, false><<<static_cast<uint32_t>(num_groups), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(raw_token_keys_bf16), key_val_proj_f32, key_gate_proj_f32,
        intra_group_ape_f32, static_cast<const __nv_bfloat16*>(key_norm_bf16), group_positions_dev,
        num_groups, ratio, 0, 0, eps, rope_theta, static_cast<uint8_t*>(out_group_keys_fp4),
        static_cast<uint8_t*>(out_group_keys_ue8m0));
  };
  if (num_groups <= 8 && ratio == 4) launch.template operator()<4>();
  else if (num_groups <= 8 && ratio == 8) launch.template operator()<8>();
  else launch.template operator()<0>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_indexer_pool_groups_mrope_mxfp4(
    void* stream, const void* raw_token_keys_bf16, const float* key_val_proj_f32,
    const float* key_gate_proj_f32, const float* intra_group_ape_f32, const void* key_norm_bf16,
    const int32_t* group_mrope_pos3_dev, int32_t num_groups, int32_t ratio,
    int32_t mrope_s1, int32_t mrope_s2, float eps, float rope_theta,
    void* out_group_keys_fp4, void* out_group_keys_ue8m0) {
  if (num_groups < 0 || ratio <= 0 || ratio > 16 || mrope_s1 < 0 || mrope_s2 < 0 ||
      !(eps > 0.0f) || !std::isfinite(eps) ||
      !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return -1;
  if (num_groups == 0) return 0;
  if (!raw_token_keys_bf16 || !key_val_proj_f32 || !key_gate_proj_f32 || !intra_group_ape_f32 ||
      !key_norm_bf16 || !group_mrope_pos3_dev || !out_group_keys_fp4 || !out_group_keys_ue8m0) return -1;
  auto launch = [&]<int R>() {
    indexer_pool_groups_mxfp4_kernel<R, true><<<static_cast<uint32_t>(num_groups), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(raw_token_keys_bf16), key_val_proj_f32, key_gate_proj_f32,
        intra_group_ape_f32, static_cast<const __nv_bfloat16*>(key_norm_bf16), group_mrope_pos3_dev,
        num_groups, ratio, mrope_s1, mrope_s2, eps, rope_theta, static_cast<uint8_t*>(out_group_keys_fp4),
        static_cast<uint8_t*>(out_group_keys_ue8m0));
  };
  if (num_groups <= 8 && ratio == 4) launch.template operator()<4>();
  else if (num_groups <= 8 && ratio == 8) launch.template operator()<8>();
  else launch.template operator()<0>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_indexer_score_topk_mxfp4(
    void* stream, const void* q_bf16, const float* head_weights_f32, const void* group_keys_fp4,
    const void* group_keys_ue8m0, const int32_t* q_positions_dev, int32_t num_q, int32_t num_heads,
    int32_t total_groups, int32_t ratio, int32_t group_budget, float* scores_scratch_f32,
    int32_t* out_topk_logical_dev) {
  if (!q_bf16 || !head_weights_f32 || !q_positions_dev || !out_topk_logical_dev ||
      num_q <= 0 || num_heads <= 0 || ratio <= 0 || group_budget <= 0) return -1;
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (total_groups > 0 && group_keys_fp4 && group_keys_ue8m0 && scores_scratch_f32) {
    const uint32_t gx = std::min<uint32_t>(512u, static_cast<uint32_t>((total_groups + 63) / 64));
    const dim3 grid(gx, static_cast<uint32_t>(num_q));
    const size_t q_bytes = (static_cast<size_t>(num_heads) * 128ULL + 15ULL) & ~15ULL;
    const size_t smem = q_bytes + (static_cast<size_t>(num_heads) * 5ULL) * sizeof(float);
    indexer_score_groups_mxfp4_tc_kernel<<<grid, 256, smem, cs>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), head_weights_f32, static_cast<const uint8_t*>(group_keys_fp4),
        static_cast<const uint8_t*>(group_keys_ue8m0), q_positions_dev, num_q, num_heads,
        total_groups, ratio, scores_scratch_f32);
    if (cudaGetLastError() != cudaSuccess) return -2;
  }
  int32_t sort_p2 = 1;
  while (sort_p2 < group_budget) sort_p2 <<= 1;
  indexer_select_expand_mxfp4_kernel<<<static_cast<uint32_t>(num_q), 256, static_cast<size_t>(sort_p2) * sizeof(int32_t), cs>>>(
      scores_scratch_f32, q_positions_dev, num_q, total_groups, ratio, group_budget, sort_p2, out_topk_logical_dev);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_hisparse_map_slots_gpu(
    void* stream, const int32_t* topk_logical, const int32_t* logical_to_slot, int32_t num_entries,
    int32_t host_cap, int32_t* out_active_slots, int32_t* out_miss_count_dev) {
  if (!topk_logical || !logical_to_slot || !out_active_slots || !out_miss_count_dev ||
      num_entries <= 0 || host_cap <= 0) return -1;
  hisparse_map_slots_gpu_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      topk_logical, logical_to_slot, num_entries, host_cap, out_active_slots, out_miss_count_dev);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t loom_cuda_hisparse_update_slot_map_gpu(
    void* stream, int32_t* logical_to_slot, const int32_t* patch_pos, const int32_t* patch_slot,
    int32_t num_patches, int32_t host_cap) {
  if (num_patches <= 0) return 0;
  if (!logical_to_slot || !patch_pos || !patch_slot || host_cap <= 0) return -1;
  hisparse_update_slot_map_gpu_kernel<<<static_cast<uint32_t>((num_patches + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      logical_to_slot, patch_pos, patch_slot, num_patches, host_cap);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
