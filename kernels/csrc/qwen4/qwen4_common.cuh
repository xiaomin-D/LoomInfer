#ifndef LOOM_KERNEL_QWEN4_COMMON_CUH
#define LOOM_KERNEL_QWEN4_COMMON_CUH

#include "../common/cuda_utils.cuh"
#include "../common/kernel_env.h"
#include "loom_device_ops.h"

#include <cuda_fp4.h>
#include <mutex>
#include <unordered_map>

namespace loom_kernel_qwen4 {

using namespace loom_kernel_cuda;

__device__ __forceinline__ float sigmoidf_dev(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_dev(float x) {
  return x * sigmoidf_dev(x);
}

__device__ __forceinline__ float softplusf_dev(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float2 unpack_fp4x2_e2m1_f32(uint8_t byte) {
  const __half2 h2 = static_cast<__half2>(
      __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  return __half22float2(h2);
}

/* Branchless 0-ULP exact E2M1 nibble -> BF16 (low 16 bits) + packed pair -> uint32_t bf16x2. */
__device__ __forceinline__ uint32_t e2m1_nib_to_bf16_u32(uint32_t nib) {
  const uint32_t mag = nib & 7u;
  const uint32_t sign = (nib & 8u) << 12;
  const uint32_t body = (mag <= 1u) ? (mag * 0x3F00u) : (0x3F00u + (mag << 6));
  return sign | body;
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_fast(uint32_t byte) {
  return e2m1_nib_to_bf16_u32(byte & 0xFu) | (e2m1_nib_to_bf16_u32((byte >> 4) & 0xFu) << 16);
}

__device__ __forceinline__ float decode_e4m3_dev(uint8_t raw) {
  const uint16_t raw2 = static_cast<uint16_t>(raw);
  return unpack_fp8x2_e4m3_f32(raw2).x;
}

__device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* ptr, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(ptr);
  const float2 a0 = unpack_bf16x2_u32(v.x);
  const float2 a1 = unpack_bf16x2_u32(v.y);
  const float2 a2 = unpack_bf16x2_u32(v.z);
  const float2 a3 = unpack_bf16x2_u32(v.w);
  out[0] = a0.x; out[1] = a0.y;
  out[2] = a1.x; out[3] = a1.y;
  out[4] = a2.x; out[5] = a2.y;
  out[6] = a3.x; out[7] = a3.y;
}

__device__ __forceinline__ void unpack_bf16x8_f32(const uint4 b_u4, float2 w[4]) {
  w[0] = unpack_bf16x2_u32(b_u4.x);
  w[1] = unpack_bf16x2_u32(b_u4.y);
  w[2] = unpack_bf16x2_u32(b_u4.z);
  w[3] = unpack_bf16x2_u32(b_u4.w);
}

__device__ __forceinline__ void unpack_fp8x8_f32(const uint2 w_u2, float2 w[4]) {
  w[0] = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(w_u2.x & 0xFFFFu));
  w[1] = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(w_u2.x >> 16));
  w[2] = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(w_u2.y & 0xFFFFu));
  w[3] = unpack_fp8x2_e4m3_f32(static_cast<uint16_t>(w_u2.y >> 16));
}

__device__ __forceinline__ void unpack_fp4x16_f32(const uint2 w_u2, float2 w_lo[4], float2 w_hi[4]) {
  const uint32_t w0 = w_u2.x;
  const uint32_t w1 = w_u2.y;
  w_lo[0] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w0 & 0xFFu));
  w_lo[1] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w0 >> 8) & 0xFFu));
  w_lo[2] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w0 >> 16) & 0xFFu));
  w_lo[3] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w0 >> 24) & 0xFFu));
  w_hi[0] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>(w1 & 0xFFu));
  w_hi[1] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w1 >> 8) & 0xFFu));
  w_hi[2] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w1 >> 16) & 0xFFu));
  w_hi[3] = unpack_fp4x2_e2m1_f32(static_cast<uint8_t>((w1 >> 24) & 0xFFu));
}

__device__ __forceinline__ float dot_bf16x8_f32x8(const uint4 a_u4, const float2 w[4]) {
  float sum = 0.0f;
  const float2 a0 = unpack_bf16x2_u32(a_u4.x);
  sum = fmaf(a0.x, w[0].x, sum);
  sum = fmaf(a0.y, w[0].y, sum);
  const float2 a1 = unpack_bf16x2_u32(a_u4.y);
  sum = fmaf(a1.x, w[1].x, sum);
  sum = fmaf(a1.y, w[1].y, sum);
  const float2 a2 = unpack_bf16x2_u32(a_u4.z);
  sum = fmaf(a2.x, w[2].x, sum);
  sum = fmaf(a2.y, w[2].y, sum);
  const float2 a3 = unpack_bf16x2_u32(a_u4.w);
  sum = fmaf(a3.x, w[3].x, sum);
  sum = fmaf(a3.y, w[3].y, sum);
  return sum;
}

__device__ __forceinline__ float dot_bf16x16_f32x16(
    const uint4 a_lo, const uint4 a_hi, const float2 w_lo[4], const float2 w_hi[4]) {
  float sum = 0.0f;
  const float2 av0 = unpack_bf16x2_u32(a_lo.x);
  sum = fmaf(av0.x, w_lo[0].x, sum);
  sum = fmaf(av0.y, w_lo[0].y, sum);
  const float2 av1 = unpack_bf16x2_u32(a_lo.y);
  sum = fmaf(av1.x, w_lo[1].x, sum);
  sum = fmaf(av1.y, w_lo[1].y, sum);
  const float2 av2 = unpack_bf16x2_u32(a_lo.z);
  sum = fmaf(av2.x, w_lo[2].x, sum);
  sum = fmaf(av2.y, w_lo[2].y, sum);
  const float2 av3 = unpack_bf16x2_u32(a_lo.w);
  sum = fmaf(av3.x, w_lo[3].x, sum);
  sum = fmaf(av3.y, w_lo[3].y, sum);
  const float2 av4 = unpack_bf16x2_u32(a_hi.x);
  sum = fmaf(av4.x, w_hi[0].x, sum);
  sum = fmaf(av4.y, w_hi[0].y, sum);
  const float2 av5 = unpack_bf16x2_u32(a_hi.y);
  sum = fmaf(av5.x, w_hi[1].x, sum);
  sum = fmaf(av5.y, w_hi[1].y, sum);
  const float2 av6 = unpack_bf16x2_u32(a_hi.z);
  sum = fmaf(av6.x, w_hi[2].x, sum);
  sum = fmaf(av6.y, w_hi[2].y, sum);
  const float2 av7 = unpack_bf16x2_u32(a_hi.w);
  sum = fmaf(av7.x, w_hi[3].x, sum);
  sum = fmaf(av7.y, w_hi[3].y, sum);
  return sum;
}

__device__ __forceinline__ float dot_bf16x16_fp4x16(
    const uint4 a_lo, const uint4 a_hi, const uint2 w_u2) {
  float2 w_lo[4], w_hi[4];
  unpack_fp4x16_f32(w_u2, w_lo, w_hi);
  return dot_bf16x16_f32x16(a_lo, a_hi, w_lo, w_hi);
}

__device__ __forceinline__ float dot_bf16x8_bf16x8(const uint4 a_u4, const uint4 b_u4) {
  float2 wf[4];
  unpack_bf16x8_f32(b_u4, wf);
  return dot_bf16x8_f32x8(a_u4, wf);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  (void)d0; (void)d1; (void)d2; (void)d3;
#endif
}


__device__ __forceinline__ void q4_cp_async_cg_16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src));
#else
  *static_cast<uint4*>(dst) = __ldg(static_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void q4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int kPending>
__device__ __forceinline__ void q4_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending));
#endif
}

__device__ __forceinline__ void q4_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

struct ExpertTableEntry {
  LoomNvfp4ExpertPtrs* d_ptrs = nullptr;
  int32_t count = 0;
  uint64_t ptr_hash = 0;
  bool w4a4_uniform = false;
  float uniform_gate_in_scale = 0.0f;
};

struct Fp8ExpertTableEntry {
  LoomFp8ExpertPtrs* d_ptrs = nullptr;
  int32_t count = 0;
  uint64_t ptr_hash = 0;
};

struct Qwen4CudaScratch {
  std::mutex mu;
  std::unordered_map<const LoomNvfp4ExpertPtrs*, ExpertTableEntry> static_tables;
  std::unordered_map<const LoomFp8ExpertPtrs*, Fp8ExpertTableEntry> static_fp8_tables;

  static constexpr int kRingSlots = 64;
  static constexpr int kRingMaxExperts = 256;
  LoomNvfp4ExpertPtrs* d_ring = nullptr;
  uint32_t ring_cursor = 0;
  LoomFp8ExpertPtrs* d_fp8_ring = nullptr;
  uint32_t fp8_ring_cursor = 0;

  /* Dedicated NEVER-reallocated small-batch decode scratch (T <= 32, K <= 8 -> 100% CUDA-Graph UAF-proof!). */
  __nv_bfloat16* d_dec_moe_mid = nullptr;
  size_t dec_moe_mid_cap_elems = 0;
  float* d_dec_moe_partial = nullptr;
  size_t dec_moe_partial_cap_elems = 0;
  uint8_t* d_dec_x_fp4 = nullptr;
  uint8_t* d_dec_x_sf = nullptr;
  uint8_t* d_dec_mid_fp4 = nullptr;
  uint8_t* d_dec_mid_sf = nullptr;
  size_t dec_x_fp4_cap = 0;
  size_t dec_x_sf_cap = 0;
  size_t dec_mid_fp4_cap = 0;
  size_t dec_mid_sf_cap = 0;
  int32_t* d_dec_grp_cnt = nullptr;
  int32_t* d_dec_grp_off = nullptr;
  uint32_t* d_dec_grp_pairs = nullptr;
  size_t dec_grp_pairs_cap = 0;

  /* Prefill-only growable MoE scratch (never referenced by captured decode CUDA graphs!). */
  __nv_bfloat16* d_moe_mid = nullptr;
  size_t moe_mid_cap_elems = 0;
  float* d_moe_partial = nullptr;
  size_t moe_partial_cap_elems = 0;

  /* SM120 NVFP4 mxf4nvf4.m16n8k64 prefill input & intermediate FP4 + UE4M3 scales scratch. */
  uint8_t* d_nvfp4_x_fp4 = nullptr;
  size_t nvfp4_x_fp4_cap = 0;
  uint8_t* d_nvfp4_x_sf = nullptr;
  size_t nvfp4_x_sf_cap = 0;
  uint8_t* d_nvfp4_mid_fp4 = nullptr;
  size_t nvfp4_mid_fp4_cap = 0;
  uint8_t* d_nvfp4_mid_sf = nullptr;
  size_t nvfp4_mid_sf_cap = 0;

  int32_t* d_grp_cnt = nullptr;
  int32_t* d_grp_off = nullptr;
  uint32_t* d_grp_pairs = nullptr;
  size_t grp_pairs_cap = 0;

  /* Small-batch (T <= 8, total <= 64) 0-ULP unique-expert grouping metadata (1 KiB, CUDA-Graph safe!). */
  int32_t* d_u_num = nullptr;
  int32_t* d_u_eids = nullptr;
  int32_t* d_u_cnt = nullptr;
  int32_t* d_u_off = nullptr;
  uint32_t* d_u_pairs = nullptr;

  /* Chunkwise Parallel WY TensorCore GDN prefill scratch (reused across all 30 linear layers). */
  void* d_gdn_wy_buf = nullptr;
  size_t gdn_wy_cap_bytes = 0;

  float* d_fp8_splitk = nullptr;
  size_t fp8_splitk_cap_elems = 0;

  int32_t* d_topk_ids = nullptr;
  float* d_topk_vals = nullptr;
  size_t topk_cap_elems = 0;

  LoomNvfp4ExpertPtrs* resolve_experts_dev(cudaStream_t stream,
                                           const LoomNvfp4ExpertPtrs* host_ptrs,
                                           int32_t num_experts,
                                           bool* out_w4a4_uniform = nullptr,
                                           float* out_gate_in_scale = nullptr);
  LoomFp8ExpertPtrs* resolve_fp8_experts_dev(cudaStream_t stream,
                                             const LoomFp8ExpertPtrs* host_ptrs,
                                             int32_t num_experts);
  bool ensure_decode_moe_scratch(size_t mid_elems, size_t partial_elems,
                                 __nv_bfloat16** out_mid, float** out_partial);
  bool ensure_decode_nvfp4_scratch(size_t x_fp4_bytes, size_t x_sf_bytes,
                                   size_t mid_fp4_bytes, size_t mid_sf_bytes,
                                   uint8_t** out_x_fp4, uint8_t** out_x_sf,
                                   uint8_t** out_mid_fp4, uint8_t** out_mid_sf);
  bool ensure_decode_grp_moe_scratch(size_t max_pairs,
                                     int32_t** out_cnt, int32_t** out_off, uint32_t** out_pairs);
  bool ensure_moe_scratch(size_t mid_elems, size_t partial_elems,
                          __nv_bfloat16** out_mid, float** out_partial);
  bool ensure_grp_moe_scratch(size_t max_pairs,
                              int32_t** out_cnt, int32_t** out_off, uint32_t** out_pairs);
  bool ensure_unique_moe_scratch(int32_t** out_num, int32_t** out_eids, int32_t** out_cnt,
                                 int32_t** out_off, uint32_t** out_pairs);
  bool ensure_nvfp4_x_scratch(size_t fp4_bytes, size_t sf_bytes,
                              uint8_t** out_fp4, uint8_t** out_sf);
  bool ensure_nvfp4_mid_scratch(size_t fp4_bytes, size_t sf_bytes,
                                uint8_t** out_fp4, uint8_t** out_sf);
  bool ensure_gdn_wy_scratch(size_t bytes, void** out_buf);
  bool ensure_fp8_splitk_scratch(size_t elems, float** out_buf);
  bool ensure_topk_scratch(size_t elems, int32_t** out_ids, float** out_vals);
  void release_all();
};

Qwen4CudaScratch& qwen4_scratch();

template <typename Fn>
static inline void dispatch_tm_1_8(int32_t m, Fn&& fn) {
  switch (m) {
    case 1: fn.template operator()<1>(); break;
    case 2: fn.template operator()<2>(); break;
    case 3: fn.template operator()<3>(); break;
    case 4: fn.template operator()<4>(); break;
    case 5: fn.template operator()<5>(); break;
    case 6: fn.template operator()<6>(); break;
    case 7: fn.template operator()<7>(); break;
    default: fn.template operator()<8>(); break;
  }
}

}  // namespace loom_kernel_qwen4

#endif /* LOOM_KERNEL_QWEN4_COMMON_CUH */
