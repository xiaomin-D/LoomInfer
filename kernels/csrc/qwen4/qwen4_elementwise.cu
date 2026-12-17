/*
 * Qwen4 SM120 CUDA Kernels: Elementwise, Norms, Hyper-Connections, PLE, Splits & 2-Pass Top-K.
 */
#include "qwen4_common.cuh"
#include <atomic>
#include <cstdlib>
#include <cstring>

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

namespace loom_kernel_qwen4 {

static inline uint64_t hash_nvfp4_experts(const LoomNvfp4ExpertPtrs* p, int32_t n,
                                          bool& out_w4a4_uniform, float& out_gate_in_scale) {
  uint64_t h = 14695981039346656037ULL;
  bool ok = (n > 0);
  const float g0 = (n > 0) ? p[0].gate_input_scale : 0.0f;
  if (!(g0 > 0.0f)) ok = false;
  for (int32_t i = 0; i < n; ++i) {
    h = (h ^ reinterpret_cast<uintptr_t>(p[i].gate_w)) * 1099511628211ULL;
    h = (h ^ reinterpret_cast<uintptr_t>(p[i].down_w)) * 1099511628211ULL;
    if (ok && (!(p[i].gate_input_scale == g0) || !(p[i].down_input_scale > 0.0f) ||
               !(p[i].gate_scale2 > 0.0f) || !(p[i].up_scale2 > 0.0f) || !(p[i].down_scale2 > 0.0f))) {
      ok = false;
    }
  }
  out_w4a4_uniform = ok;
  out_gate_in_scale = ok ? g0 : 0.0f;
  return h;
}

static inline uint64_t hash_fp8_experts(const LoomFp8ExpertPtrs* p, int32_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (int32_t i = 0; i < n; ++i) {
    h = (h ^ reinterpret_cast<uintptr_t>(p[i].gate_w)) * 1099511628211ULL;
    h = (h ^ reinterpret_cast<uintptr_t>(p[i].down_w)) * 1099511628211ULL;
  }
  return h;
}

template <typename T>
static inline bool grow_dev_buf(T*& ptr, size_t& cap_elems, size_t need_elems,
                                size_t floor_elems, bool sync_on_free = true) {
  if (need_elems <= cap_elems && ptr) return true;
  if (ptr) {
    if (sync_on_free) (void)cudaDeviceSynchronize();
    cudaFree(ptr);
    ptr = nullptr;
  }
  cap_elems = 0;
  const size_t alloc_e = std::max<size_t>(need_elems, floor_elems);
  const size_t elem_sz = std::is_same<T, void>::value ? 1u : sizeof(typename std::conditional<std::is_same<T, void>::value, uint8_t, T>::type);
  if (cudaMalloc(&ptr, alloc_e * elem_sz) != cudaSuccess) return false;
  cap_elems = alloc_e;
  return true;
}

template <typename PtrT, typename EntryT>
static inline PtrT* resolve_expert_table_common(cudaStream_t stream,
                                                std::unordered_map<const PtrT*, EntryT>& table,
                                                PtrT*& ring, uint32_t& cursor,
                                                const PtrT* host_ptrs, int32_t num_experts,
                                                uint64_t hval, bool* out_static_updated = nullptr) {
  const size_t bytes = static_cast<size_t>(num_experts) * sizeof(PtrT);
  if (num_experts >= 128) {
    auto& entry = table[host_ptrs];
    if (entry.d_ptrs && entry.count == num_experts && entry.ptr_hash == hval) return entry.d_ptrs;
    if (!entry.d_ptrs || entry.count < num_experts) {
      if (entry.d_ptrs) {
        (void)cudaDeviceSynchronize();
        cudaFree(entry.d_ptrs);
        entry.d_ptrs = nullptr;
      }
      if (cudaMalloc(&entry.d_ptrs, bytes) != cudaSuccess) return nullptr;
      entry.count = num_experts;
    }
    if (cudaMemcpyAsync(entry.d_ptrs, host_ptrs, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return nullptr;
    entry.ptr_hash = hval;
    if (out_static_updated) *out_static_updated = true;
    return entry.d_ptrs;
  }
  if (num_experts > Qwen4CudaScratch::kRingMaxExperts) return nullptr;
  if (!ring) {
    const size_t rb = static_cast<size_t>(Qwen4CudaScratch::kRingSlots) * Qwen4CudaScratch::kRingMaxExperts * sizeof(PtrT);
    if (cudaMalloc(&ring, rb) != cudaSuccess) return nullptr;
  }
  PtrT* dst = ring + static_cast<size_t>((cursor++) & (Qwen4CudaScratch::kRingSlots - 1u)) * Qwen4CudaScratch::kRingMaxExperts;
  return (cudaMemcpyAsync(dst, host_ptrs, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess) ? dst : nullptr;
}

LoomNvfp4ExpertPtrs* Qwen4CudaScratch::resolve_experts_dev(cudaStream_t stream,
                                                           const LoomNvfp4ExpertPtrs* host_ptrs,
                                                           int32_t num_experts,
                                                           bool* out_w4a4_uniform,
                                                           float* out_gate_in_scale) {
  if (!host_ptrs || num_experts <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  bool w4a4_u = false;
  float g_in = 0.0f;
  const uint64_t hval = hash_nvfp4_experts(host_ptrs, num_experts, w4a4_u, g_in);
  if (out_w4a4_uniform) *out_w4a4_uniform = w4a4_u;
  if (out_gate_in_scale) *out_gate_in_scale = g_in;
  bool updated = false;
  LoomNvfp4ExpertPtrs* d_ptrs = resolve_expert_table_common(
      stream, static_tables, d_ring, ring_cursor, host_ptrs, num_experts, hval, &updated);
  if (updated) {
    auto& entry = static_tables[host_ptrs];
    entry.w4a4_uniform = w4a4_u;
    entry.uniform_gate_in_scale = g_in;
  }
  return d_ptrs;
}

LoomFp8ExpertPtrs* Qwen4CudaScratch::resolve_fp8_experts_dev(cudaStream_t stream,
                                                             const LoomFp8ExpertPtrs* host_ptrs,
                                                             int32_t num_experts) {
  if (!host_ptrs || num_experts <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  const uint64_t hval = (num_experts >= 128) ? hash_fp8_experts(host_ptrs, num_experts) : 0ULL;
  return resolve_expert_table_common(
      stream, static_fp8_tables, d_fp8_ring, fp8_ring_cursor, host_ptrs, num_experts, hval);
}

bool Qwen4CudaScratch::ensure_decode_moe_scratch(size_t mid_elems, size_t partial_elems,
                                                 __nv_bfloat16** out_mid, float** out_partial) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_dec_moe_mid, dec_moe_mid_cap_elems, mid_elems, 32u * 8u * 2048u) ||
      !grow_dev_buf(d_dec_moe_partial, dec_moe_partial_cap_elems, partial_elems, 32u * 8u * 4096u)) return false;
  *out_mid = d_dec_moe_mid;
  *out_partial = d_dec_moe_partial;
  return true;
}

bool Qwen4CudaScratch::ensure_decode_nvfp4_scratch(size_t x_fp4_bytes, size_t x_sf_bytes,
                                                   size_t mid_fp4_bytes, size_t mid_sf_bytes,
                                                   uint8_t** out_x_fp4, uint8_t** out_x_sf,
                                                   uint8_t** out_mid_fp4, uint8_t** out_mid_sf) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_dec_x_fp4, dec_x_fp4_cap, x_fp4_bytes, 32u * 4096u) ||
      !grow_dev_buf(d_dec_x_sf, dec_x_sf_cap, x_sf_bytes, 32u * 512u) ||
      !grow_dev_buf(d_dec_mid_fp4, dec_mid_fp4_cap, mid_fp4_bytes, 256u * 1024u) ||
      !grow_dev_buf(d_dec_mid_sf, dec_mid_sf_cap, mid_sf_bytes, 256u * 128u)) return false;
  *out_x_fp4 = d_dec_x_fp4; *out_x_sf = d_dec_x_sf;
  *out_mid_fp4 = d_dec_mid_fp4; *out_mid_sf = d_dec_mid_sf;
  return true;
}

bool Qwen4CudaScratch::ensure_decode_grp_moe_scratch(size_t max_pairs, int32_t** out_cnt,
                                                     int32_t** out_off, uint32_t** out_pairs) {
  std::lock_guard<std::mutex> lk(mu);
  if ((!d_dec_grp_cnt && cudaMalloc(&d_dec_grp_cnt, 512 * sizeof(int32_t)) != cudaSuccess) ||
      (!d_dec_grp_off && cudaMalloc(&d_dec_grp_off, 512 * sizeof(int32_t)) != cudaSuccess) ||
      !grow_dev_buf(d_dec_grp_pairs, dec_grp_pairs_cap, max_pairs, 32u * 8u)) return false;
  *out_cnt = d_dec_grp_cnt; *out_off = d_dec_grp_off; *out_pairs = d_dec_grp_pairs;
  return true;
}

bool Qwen4CudaScratch::ensure_moe_scratch(size_t mid_elems, size_t partial_elems,
                                          __nv_bfloat16** out_mid, float** out_partial) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_moe_mid, moe_mid_cap_elems, mid_elems, 512u * 8u * 512u) ||
      !grow_dev_buf(d_moe_partial, moe_partial_cap_elems, partial_elems, 512u * 8u * 2048u)) return false;
  *out_mid = d_moe_mid;
  *out_partial = d_moe_partial;
  return true;
}

bool Qwen4CudaScratch::ensure_grp_moe_scratch(size_t max_pairs, int32_t** out_cnt,
                                              int32_t** out_off, uint32_t** out_pairs) {
  std::lock_guard<std::mutex> lk(mu);
  if ((!d_grp_cnt && cudaMalloc(&d_grp_cnt, 512 * sizeof(int32_t)) != cudaSuccess) ||
      (!d_grp_off && cudaMalloc(&d_grp_off, 512 * sizeof(int32_t)) != cudaSuccess) ||
      !grow_dev_buf(d_grp_pairs, grp_pairs_cap, max_pairs, 2048u, /*sync_on_free=*/false)) return false;
  *out_cnt = d_grp_cnt; *out_off = d_grp_off; *out_pairs = d_grp_pairs;
  return true;
}

bool Qwen4CudaScratch::ensure_unique_moe_scratch(int32_t** out_num, int32_t** out_eids,
                                                 int32_t** out_cnt, int32_t** out_off,
                                                 uint32_t** out_pairs) {
  std::lock_guard<std::mutex> lk(mu);
  if (!d_u_num &&
      (cudaMalloc(&d_u_num, sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc(&d_u_eids, 64 * sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc(&d_u_cnt, 64 * sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc(&d_u_off, 64 * sizeof(int32_t)) != cudaSuccess ||
       cudaMalloc(&d_u_pairs, 64 * sizeof(uint32_t)) != cudaSuccess)) {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_u_num); f(d_u_eids); f(d_u_cnt); f(d_u_off); f(d_u_pairs);
    return false;
  }
  *out_num = d_u_num; *out_eids = d_u_eids; *out_cnt = d_u_cnt;
  *out_off = d_u_off; *out_pairs = d_u_pairs;
  return true;
}

bool Qwen4CudaScratch::ensure_nvfp4_x_scratch(size_t fp4_bytes, size_t sf_bytes,
                                              uint8_t** out_fp4, uint8_t** out_sf) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_nvfp4_x_fp4, nvfp4_x_fp4_cap, fp4_bytes, 512u * 1024u) ||
      !grow_dev_buf(d_nvfp4_x_sf, nvfp4_x_sf_cap, sf_bytes, 512u * 128u)) return false;
  *out_fp4 = d_nvfp4_x_fp4; *out_sf = d_nvfp4_x_sf;
  return true;
}

bool Qwen4CudaScratch::ensure_nvfp4_mid_scratch(size_t fp4_bytes, size_t sf_bytes,
                                                uint8_t** out_fp4, uint8_t** out_sf) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_nvfp4_mid_fp4, nvfp4_mid_fp4_cap, fp4_bytes, 512u * 8u * 256u) ||
      !grow_dev_buf(d_nvfp4_mid_sf, nvfp4_mid_sf_cap, sf_bytes, 512u * 8u * 32u)) return false;
  *out_fp4 = d_nvfp4_mid_fp4; *out_sf = d_nvfp4_mid_sf;
  return true;
}

bool Qwen4CudaScratch::ensure_gdn_wy_scratch(size_t bytes, void** out_buf) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_gdn_wy_buf, gdn_wy_cap_bytes, bytes, 24u * 1024u * 1024u, false)) return false;
  *out_buf = d_gdn_wy_buf;
  return true;
}

bool Qwen4CudaScratch::ensure_fp8_splitk_scratch(size_t elems, float** out_buf) {
  std::lock_guard<std::mutex> lk(mu);
  if (!grow_dev_buf(d_fp8_splitk, fp8_splitk_cap_elems, elems, 2u * 1024u * 1024u, false)) return false;
  *out_buf = d_fp8_splitk;
  return true;
}

bool Qwen4CudaScratch::ensure_topk_scratch(size_t elems, int32_t** out_ids, float** out_vals) {
  std::lock_guard<std::mutex> lk(mu);
  if (elems > topk_cap_elems) {
    if (d_topk_ids) { cudaFree(d_topk_ids); d_topk_ids = nullptr; }
    if (d_topk_vals) { cudaFree(d_topk_vals); d_topk_vals = nullptr; }
    topk_cap_elems = 0;
    const size_t alloc_e = std::max<size_t>(elems, 32u * 128u * 32u);
    if (cudaMalloc(&d_topk_ids, alloc_e * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_topk_vals, alloc_e * sizeof(float)) != cudaSuccess) {
      if (d_topk_ids) { cudaFree(d_topk_ids); d_topk_ids = nullptr; }
      if (d_topk_vals) { cudaFree(d_topk_vals); d_topk_vals = nullptr; }
      return false;
    }
    topk_cap_elems = alloc_e;
  }
  *out_ids = d_topk_ids; *out_vals = d_topk_vals;
  return true;
}

void Qwen4CudaScratch::release_all() {
  std::lock_guard<std::mutex> lk(mu);
  auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  auto fpc = [&](auto*& p, size_t& c) { fp(p); c = 0; };
  for (auto& kv : static_tables) fp(kv.second.d_ptrs);
  static_tables.clear();
  for (auto& kv : static_fp8_tables) fp(kv.second.d_ptrs);
  static_fp8_tables.clear();
  fp(d_ring); ring_cursor = 0; fp(d_fp8_ring); fp8_ring_cursor = 0;
  fpc(d_dec_moe_mid, dec_moe_mid_cap_elems); fpc(d_dec_moe_partial, dec_moe_partial_cap_elems);
  fpc(d_dec_x_fp4, dec_x_fp4_cap); fpc(d_dec_x_sf, dec_x_sf_cap);
  fpc(d_dec_mid_fp4, dec_mid_fp4_cap); fpc(d_dec_mid_sf, dec_mid_sf_cap);
  fp(d_dec_grp_cnt); fp(d_dec_grp_off); fpc(d_dec_grp_pairs, dec_grp_pairs_cap);
  fpc(d_moe_mid, moe_mid_cap_elems); fpc(d_moe_partial, moe_partial_cap_elems);
  fpc(d_nvfp4_x_fp4, nvfp4_x_fp4_cap); fpc(d_nvfp4_x_sf, nvfp4_x_sf_cap);
  fpc(d_nvfp4_mid_fp4, nvfp4_mid_fp4_cap); fpc(d_nvfp4_mid_sf, nvfp4_mid_sf_cap);
  fp(d_grp_cnt); fp(d_grp_off); fpc(d_grp_pairs, grp_pairs_cap);
  fp(d_u_num); fp(d_u_eids); fp(d_u_cnt); fp(d_u_off); fp(d_u_pairs);
  fpc(d_gdn_wy_buf, gdn_wy_cap_bytes); fpc(d_fp8_splitk, fp8_splitk_cap_elems);
  fp(d_topk_ids); fpc(d_topk_vals, topk_cap_elems);
  clear_cuda_err();
}


Qwen4CudaScratch& qwen4_scratch() {
  static Qwen4CudaScratch* s = new Qwen4CudaScratch();
  return *s;
}

}  // namespace loom_kernel_qwen4

extern "C" int32_t loom_cuda_release_qwen4_scratch(void) {
  loom_kernel_qwen4::qwen4_scratch().release_all();
  return 0;
}

namespace {

/* ============================================================================
 * 2. Norms, Hyper-Connections (BF16 & FP8-G32), Conv1D, PLE, Clamp
 * ============================================================================ */

__device__ __forceinline__ void q4_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Single-warp vectorized RMSNorm(+1) for D == 128 (4 rows/CTA, 1 global read, 0 barriers!). */
__launch_bounds__(128)
__global__ void rmsnorm_plus1_bf16_d128_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t weight_groups,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (r >= rows) return;
  const int32_t g = (weight_groups > 1) ? (r % weight_groups) : 0;
  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * 128) + lane);
  const float2 x0 = unpack_bf16x2_u32(xv.x);
  const float2 x1 = unpack_bf16x2_u32(xv.y);
  float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
  sq = warp_reduce_sum(sq);
  const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * (1.0f / 128.0f) + eps), 0);
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + static_cast<size_t>(g) * 128) + lane);
  const float2 w0 = unpack_bf16x2_u32(wv.x);
  const float2 w1 = unpack_bf16x2_u32(wv.y);
  uint2 ov;
  ov.x = pack_float2_bf16x2_u32(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
  ov.y = pack_float2_bf16x2_u32(x1.x * inv * (1.0f + w1.x), x1.y * inv * (1.0f + w1.y));
  reinterpret_cast<uint2*>(out + static_cast<size_t>(r) * 128)[lane] = ov;
}

/* Single-warp vectorized RMSNorm(+1) for D == 256 (4 rows/CTA, 1 uint4 read, 0 barriers!). */
__launch_bounds__(128)
__global__ void rmsnorm_plus1_bf16_d256_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t weight_groups,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (r >= rows) return;
  const int32_t g = (weight_groups > 1) ? (r % weight_groups) : 0;
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * 256) + lane);
  const float2 x0 = unpack_bf16x2_u32(xv.x);
  const float2 x1 = unpack_bf16x2_u32(xv.y);
  const float2 x2 = unpack_bf16x2_u32(xv.z);
  const float2 x3 = unpack_bf16x2_u32(xv.w);
  float sq = 0.0f;
  sq = fmaf(x0.x, x0.x, sq); sq = fmaf(x0.y, x0.y, sq);
  sq = fmaf(x1.x, x1.x, sq); sq = fmaf(x1.y, x1.y, sq);
  sq = fmaf(x2.x, x2.x, sq); sq = fmaf(x2.y, x2.y, sq);
  sq = fmaf(x3.x, x3.x, sq); sq = fmaf(x3.y, x3.y, sq);
  sq = warp_reduce_sum(sq);
  const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * (1.0f / 256.0f) + eps), 0);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(g) * 256) + lane);
  const float2 w0 = unpack_bf16x2_u32(wv.x);
  const float2 w1 = unpack_bf16x2_u32(wv.y);
  const float2 w2 = unpack_bf16x2_u32(wv.z);
  const float2 w3 = unpack_bf16x2_u32(wv.w);
  uint4 ov;
  ov.x = pack_float2_bf16x2_u32(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
  ov.y = pack_float2_bf16x2_u32(x1.x * inv * (1.0f + w1.x), x1.y * inv * (1.0f + w1.y));
  ov.z = pack_float2_bf16x2_u32(x2.x * inv * (1.0f + w2.x), x2.y * inv * (1.0f + w2.y));
  ov.w = pack_float2_bf16x2_u32(x3.x * inv * (1.0f + w3.x), x3.y * inv * (1.0f + w3.y));
  reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * 256)[lane] = ov;
}

__device__ __forceinline__ uint8_t q4_mxfp8_ue8m0_from_amax(float amax) {
  if (!(amax > 0.0f)) return 0u;
  uint32_t eu = ((__float_as_uint(amax * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23) & 0xFFu;
  if (eu < 1u) eu = 1u;
  if (eu > 254u) eu = 254u;
  return static_cast<uint8_t>(eu);
}

__device__ __forceinline__ float q4_mxfp8_ue8m0_to_inv(uint8_t e) {
  return (e == 0u) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

/* Shared helper: single-pass register-resident RMSNorm(+1) + optional block-32 MXFP8 quant for D == 2048. */
template <bool kEmitMxfp8>
__device__ __forceinline__ void rmsnorm_plus1_d2048_finish(
    uint4 xv,
    const __nv_bfloat16* __restrict__ w,
    int32_t r,
    int32_t g,
    int tid,
    float eps,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float2 x0 = unpack_bf16x2_u32(xv.x);
  const float2 x1 = unpack_bf16x2_u32(xv.y);
  const float2 x2 = unpack_bf16x2_u32(xv.z);
  const float2 x3 = unpack_bf16x2_u32(xv.w);
  float sum = 0.0f;
  sum = fmaf(x0.x, x0.x, sum); sum = fmaf(x0.y, x0.y, sum);
  sum = fmaf(x1.x, x1.x, sum); sum = fmaf(x1.y, x1.y, sum);
  sum = fmaf(x2.x, x2.x, sum); sum = fmaf(x2.y, x2.y, sum);
  sum = fmaf(x3.x, x3.x, sum); sum = fmaf(x3.y, x3.y, sum);

  __shared__ float smem[8];
  sum = warp_reduce_sum(sum);
  if (lane == 0) smem[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(g) * 2048) + tid);
  const float2 w0 = unpack_bf16x2_u32(wv.x);
  const float2 w1 = unpack_bf16x2_u32(wv.y);
  const float2 w2 = unpack_bf16x2_u32(wv.z);
  const float2 w3 = unpack_bf16x2_u32(wv.w);
  uint4 ov;
  ov.x = pack_float2_bf16x2_u32(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
  ov.y = pack_float2_bf16x2_u32(x1.x * inv * (1.0f + w1.x), x1.y * inv * (1.0f + w1.y));
  ov.z = pack_float2_bf16x2_u32(x2.x * inv * (1.0f + w2.x), x2.y * inv * (1.0f + w2.y));
  ov.w = pack_float2_bf16x2_u32(x3.x * inv * (1.0f + w3.x), x3.y * inv * (1.0f + w3.y));
  reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(r) * 2048)[tid] = ov;

  if constexpr (kEmitMxfp8) {
    const float2 f0 = unpack_bf16x2_u32(ov.x);
    const float2 f1 = unpack_bf16x2_u32(ov.y);
    const float2 f2 = unpack_bf16x2_u32(ov.z);
    const float2 f3 = unpack_bf16x2_u32(ov.w);
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 4));
    const uint8_t e = q4_mxfp8_ue8m0_from_amax(am);
    const float qinv = q4_mxfp8_ue8m0_to_inv(e);
    uint2 qv;
    qv.x = pack_f32x4_to_fp8x4_e4m3(f0.x * qinv, f0.y * qinv, f1.x * qinv, f1.y * qinv);
    qv.y = pack_f32x4_to_fp8x4_e4m3(f2.x * qinv, f2.y * qinv, f3.x * qinv, f3.y * qinv);
    reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(r) * 2048)[tid] = qv;
    if ((tid & 3) == 0) {
      out_ue8m0[static_cast<size_t>(r) * 64 + (tid >> 2)] = e;
    }
  }
}

/* Single-pass register-resident uint4 RMSNorm(+1) [+ optional block-32 MXFP8 quant] for D == 2048. */
template <bool kEmitMxfp8>
__launch_bounds__(256)
__global__ void rmsnorm_plus1_bf16_d2048_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    int32_t weight_groups,
    float eps,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t g = (weight_groups > 1) ? (r % weight_groups) : 0;
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * 2048) + tid);
  rmsnorm_plus1_d2048_finish<kEmitMxfp8>(xv, w, r, g, tid, eps, out_bf16, out_fp8, out_ue8m0);
}

/* Fused [optional MoE Partial Reduce +] [optional Shared-Gate Add +] HC residual inject + RMSNorm(+1) [+ optional block-32 MXFP8 quant] for D == 2048. */
template <bool kHasShared, bool kFromPartial = false, bool kEmitMxfp8 = true>
__launch_bounds__(256)
__global__ void hc_inject_rmsnorm_plus1_d2048_mxfp8_vec_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ partial_out,
    const int32_t* __restrict__ topk_ids,
    int32_t top_k,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_sc,
    const __nv_bfloat16* __restrict__ raw_inj,
    int32_t inj_stride,
    const __nv_bfloat16* __restrict__ w,
    int32_t T,
    int32_t HC,
    float eps,
    __nv_bfloat16* __restrict__ inout_h,
    __nv_bfloat16* __restrict__ out_hn,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= T * HC) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t t = r / HC;
  const int32_t c = r - t * HC;

  uint4 sv;
  if constexpr (kFromPartial) {
    const float4* p4 = reinterpret_cast<const float4*>(partial_out);
    const int32_t* tids = topk_ids + static_cast<size_t>(t) * top_k;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      if (tids[k] >= 0) {
        const size_t base = (static_cast<size_t>(t) * top_k + k) * 512 + static_cast<size_t>(tid) * 2;
        const float4 a = __ldg(p4 + base);
        const float4 b = __ldg(p4 + base + 1);
        s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
        s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
      }
    }
    sv.x = pack_float2_bf16x2_u32(s0, s1);
    sv.y = pack_float2_bf16x2_u32(s2, s3);
    sv.z = pack_float2_bf16x2_u32(s4, s5);
    sv.w = pack_float2_bf16x2_u32(s6, s7);
  } else {
    sv = __ldg(reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(t) * 2048) + tid);
  }
  const float inj_w = 2.0f * sigmoidf_dev(
      __bfloat162float(__ldg(raw_inj + static_cast<size_t>(t) * inj_stride + c)) / static_cast<float>(HC));
  uint4* hp = reinterpret_cast<uint4*>(inout_h + static_cast<size_t>(r) * 2048) + tid;
  const uint4 rv = *hp;
  uint4 hv_new;
  if constexpr (kHasShared) {
    const float sg = sigmoidf_dev(__bfloat162float(__ldg(shared_sc + t)));
    const uint4 sh = __ldg(reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(t) * 2048) + tid);
    auto upd = [&](uint32_t hu, uint32_t ru, uint32_t su) -> uint32_t {
      const float2 hf = unpack_bf16x2_u32(hu), rf = unpack_bf16x2_u32(ru), sf = unpack_bf16x2_u32(su);
      const float m0 = __bfloat162float(__float2bfloat16_rn(fmaf(sg, sf.x, rf.x)));
      const float m1 = __bfloat162float(__float2bfloat16_rn(fmaf(sg, sf.y, rf.y)));
      return pack_float2_bf16x2_u32(fmaf(inj_w, m0, hf.x), fmaf(inj_w, m1, hf.y));
    };
    hv_new.x = upd(rv.x, sv.x, sh.x);
    hv_new.y = upd(rv.y, sv.y, sh.y);
    hv_new.z = upd(rv.z, sv.z, sh.z);
    hv_new.w = upd(rv.w, sv.w, sh.w);
  } else {
    auto upd = [&](uint32_t hu, uint32_t su) -> uint32_t {
      const float2 hf = unpack_bf16x2_u32(hu), sf = unpack_bf16x2_u32(su);
      return pack_float2_bf16x2_u32(fmaf(inj_w, sf.x, hf.x), fmaf(inj_w, sf.y, hf.y));
    };
    hv_new.x = upd(rv.x, sv.x);
    hv_new.y = upd(rv.y, sv.y);
    hv_new.z = upd(rv.z, sv.z);
    hv_new.w = upd(rv.w, sv.w);
  }
  *hp = hv_new;
  rmsnorm_plus1_d2048_finish<kEmitMxfp8>(hv_new, w, r, c, tid, eps, out_hn, out_fp8, out_ue8m0);
}

__device__ __forceinline__ float q4_block_reduce_sum(float v) {
  __shared__ float smem[32];
  v = warp_reduce_sum(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    s = warp_reduce_sum(s);
    if (lane == 0) smem[0] = s;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ uint4 q4_fma_pack_bf16x8(uint4 sv, uint4 rv, float w) {
  const float2 s0 = unpack_bf16x2_u32(sv.x), r0 = unpack_bf16x2_u32(rv.x);
  const float2 s1 = unpack_bf16x2_u32(sv.y), r1 = unpack_bf16x2_u32(rv.y);
  const float2 s2 = unpack_bf16x2_u32(sv.z), r2 = unpack_bf16x2_u32(rv.z);
  const float2 s3 = unpack_bf16x2_u32(sv.w), r3 = unpack_bf16x2_u32(rv.w);
  return make_uint4(pack_float2_bf16x2_u32(fmaf(w, s0.x, r0.x), fmaf(w, s0.y, r0.y)),
                    pack_float2_bf16x2_u32(fmaf(w, s1.x, r1.x), fmaf(w, s1.y, r1.y)),
                    pack_float2_bf16x2_u32(fmaf(w, s2.x, r2.x), fmaf(w, s2.y, r2.y)),
                    pack_float2_bf16x2_u32(fmaf(w, s3.x, r3.x), fmaf(w, s3.y, r3.y)));
}

__global__ void rmsnorm_plus1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int32_t rows, int32_t dim, int32_t weight_groups, float eps, __nv_bfloat16* __restrict__ out) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const int32_t g = (weight_groups > 1) ? (r % weight_groups) : 0;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  const __nv_bfloat16* wg = w + static_cast<size_t>(g) * dim;
  __nv_bfloat16* orow = out + static_cast<size_t>(r) * dim;
  float sum = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(xr[d]);
    sum = fmaf(v, v, sum);
  }
  const float inv = rsqrtf(q4_block_reduce_sum(sum) / static_cast<float>(dim) + eps);
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    orow[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv * (1.0f + __bfloat162float(wg[d])));
  }
}

/* Single-warp vectorized Gated RMSNorm [+ optional block-32 MXFP8 quant] for D == 128 (0 barriers!). */
template <bool kEmitMxfp8>
__launch_bounds__(128)
__global__ void rmsnorm_gated_bf16_d128_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w,
    int32_t rows,
    float eps,
    int32_t act_kind,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (r >= rows) return;

  const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * 128) + lane);
  const float2 x0 = unpack_bf16x2_u32(xv.x);
  const float2 x1 = unpack_bf16x2_u32(xv.y);
  float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
  sq = warp_reduce_sum(sq);
  const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * (1.0f / 128.0f) + eps), 0);

  const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate + static_cast<size_t>(r) * 128) + lane);
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w) + lane);
  const float2 g0 = unpack_bf16x2_u32(gv.x), g1 = unpack_bf16x2_u32(gv.y);
  const float2 w0 = unpack_bf16x2_u32(wv.x), w1 = unpack_bf16x2_u32(wv.y);

  auto eval_elem = [&](float xf, float wf, float gf) -> float {
    const float xn = __bfloat162float(__float2bfloat16_rn(xf * inv));
    const float ga = (act_kind == 0) ? sigmoidf_dev(gf) : siluf_dev(gf);
    return (wf * xn) * ga;
  };
  uint2 ov;
  ov.x = pack_float2_bf16x2_u32(eval_elem(x0.x, w0.x, g0.x), eval_elem(x0.y, w0.y, g0.y));
  ov.y = pack_float2_bf16x2_u32(eval_elem(x1.x, w1.x, g1.x), eval_elem(x1.y, w1.y, g1.y));
  if constexpr (kEmitMxfp8) {
    /* 8 consecutive lanes x 4 elems = 32 elems = 1 MXFP8 block -> 0-ULP bit-exact! */
    const float2 f0 = unpack_bf16x2_u32(ov.x), f1 = unpack_bf16x2_u32(ov.y);
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4, 8));
    const uint8_t e = q4_mxfp8_ue8m0_from_amax(am);
    const float qinv = q4_mxfp8_ue8m0_to_inv(e);
    reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(r) * 128)[lane] =
        pack_f32x4_to_fp8x4_e4m3(f0.x * qinv, f0.y * qinv, f1.x * qinv, f1.y * qinv);
    if ((lane & 7) == 0) out_ue8m0[static_cast<size_t>(r) * 4 + (lane >> 3)] = e;
  } else {
    reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(r) * 128)[lane] = ov;
  }
}

__global__ void rmsnorm_gated_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w, int32_t rows, int32_t dim, float eps,
    int32_t act_kind, __nv_bfloat16* __restrict__ out) {
  const int32_t r = blockIdx.x;
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
  const __nv_bfloat16* gr = gate + static_cast<size_t>(r) * dim;
  __nv_bfloat16* orow = out + static_cast<size_t>(r) * dim;
  float sum = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(xr[d]);
    sum = fmaf(v, v, sum);
  }
  const float inv = rsqrtf(q4_block_reduce_sum(sum) / static_cast<float>(dim) + eps);
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float xn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(xr[d]) * inv));
    const float gv = __bfloat162float(gr[d]);
    orow[d] = __float2bfloat16_rn((__bfloat162float(w[d]) * xn) * ((act_kind == 0) ? sigmoidf_dev(gv) : siluf_dev(gv)));
  }
}

__global__ void clamp_bf16_kernel(__nv_bfloat16* x, int64_t n, float min_v, float max_v) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __bfloat162float(x[i]);
  x[i] = __float2bfloat16_rn(fminf(fmaxf(v, min_v), max_v));
}

/* Zero-Spill 4-Warp (16 rows/CTA) 8-Thread Sub-Warp HC up+mix for LR == 256 (BF16 or Group-32 FP8). */
template <int TM, bool IS_FP8>
__launch_bounds__(128, 4)
__global__ void hc_up_mix_lr256_tm_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    int32_t down_stride,
    const __nv_bfloat16* __restrict__ up_w,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t hc,
    int32_t D,
    __nv_bfloat16* __restrict__ out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sw = tid >> 3;     /* 0..15 row within CTA (4 warps x 4 sub-warps) */
  const int sl = tid & 7;      /* 0..7 -> 32 elements / exact FP8-G32 group */
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 16 + sw;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * TM;
  if (t0 >= T) return;

  __shared__ __nv_bfloat16 ds[TM][256];
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int32_t t_end = min(TM, T - t0);
  for (int m = 0; m < t_end; ++m) {
    const __nv_bfloat16* drow = hc_down + static_cast<size_t>(t0 + m) * down_stride;
    ds[m][tid] = __float2bfloat16_rn(siluf_dev(__bfloat162float(drow[tid]) * inv_hc));
    ds[m][tid + 128] = __float2bfloat16_rn(siluf_dev(__bfloat162float(drow[tid + 128]) * inv_hc));
  }
  __syncthreads();
  if (d >= D) return;

  float mix_acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) mix_acc[m] = 0.0f;

  constexpr float kInv256 = 1.0f / 256.0f;
  for (int32_t c = 0; c < hc; ++c) {
    const size_t row_idx = static_cast<size_t>(c) * D + d;
    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    float sc = 1.0f;
    if constexpr (IS_FP8) {
      const uint4* wr16 = reinterpret_cast<const uint4*>(up_fp8 + row_idx * 256);
      sc = __half2float(__ldg(up_sf_f16 + row_idx * 8 + sl)) * kInv256;
      const uint4 wv0 = __ldg(wr16 + sl * 2);
      const uint4 wv1 = __ldg(wr16 + sl * 2 + 1);
      const uint2 q[4] = {
          make_uint2(wv0.x, wv0.y), make_uint2(wv0.z, wv0.w),
          make_uint2(wv1.x, wv1.y), make_uint2(wv1.z, wv1.w),
      };
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        float2 wf[4];
        unpack_fp8x8_f32(q[ch], wf);
        const int32_t j = sl * 4 + ch;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < t_end) acc[m] += dot_bf16x8_f32x8(reinterpret_cast<const uint4*>(ds[m])[j], wf);
        }
      }
    } else {
      const uint4* wr4 = reinterpret_cast<const uint4*>(up_w + row_idx * 256);
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        const int32_t j = sl * 4 + chunk;
        float2 wf[4];
        unpack_bf16x8_f32(__ldg(wr4 + j), wf);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < t_end) acc[m] += dot_bf16x8_f32x8(reinterpret_cast<const uint4*>(ds[m])[j], wf);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      float v = IS_FP8 ? (acc[m] * sc) : acc[m];
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
      if (sl == 0 && m < t_end) {
        const float u = __bfloat162float(__float2bfloat16_rn(v));
        const size_t hn_idx = (static_cast<size_t>(t0 + m) * hc + c) * D + d;
        mix_acc[m] = fmaf(sigmoidf_dev(u), __bfloat162float(h_norm[hn_idx]), mix_acc[m]);
      }
    }
  }
  if (sl == 0) {
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < t_end) out[static_cast<size_t>(t0 + m) * D + d] = __float2bfloat16_rn(mix_acc[m] * inv_hc);
    }
  }
}

/* 0-ULP T=1..8 multi-token fused HC up+mix (generic fallback for LR != 256, BF16 or Group-32 FP8). */
template <int TM, bool IS_FP8>
__global__ void hc_up_mix_tm_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    int32_t down_stride,
    const __nv_bfloat16* __restrict__ up_w,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t hc,
    int32_t D,
    int32_t LR,
    __nv_bfloat16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * TM;
  if (t0 >= T) return;

  __shared__ __nv_bfloat16 ds[TM][512];
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int32_t t_end = min(TM, T - t0);
  for (int m = 0; m < t_end; ++m) {
    const __nv_bfloat16* drow = hc_down + static_cast<size_t>(t0 + m) * down_stride;
    for (int32_t r = threadIdx.x; r < LR; r += blockDim.x) {
      ds[m][r] = __float2bfloat16_rn(siluf_dev(__bfloat162float(drow[r]) * inv_hc));
    }
  }
  __syncthreads();
  if (d >= D) return;

  float mix_acc[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) mix_acc[m] = 0.0f;

  const int32_t NG = LR >> 5;
  const int32_t LR8 = LR >> 3;
  constexpr float kInv256 = 1.0f / 256.0f;
  for (int32_t c = 0; c < hc; ++c) {
    const size_t row_idx = static_cast<size_t>(c) * D + d;
    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if constexpr (IS_FP8) {
      const uint2* wr2 = reinterpret_cast<const uint2*>(up_fp8 + row_idx * LR);
      const __half* sf_row = up_sf_f16 + row_idx * NG;
      for (int32_t g8 = lane; g8 < LR8; g8 += 32) {
        float2 wf[4];
        unpack_fp8x8_f32(__ldg(wr2 + g8), wf);
        const float sc = __half2float(__ldg(sf_row + (g8 >> 2))) * kInv256;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < t_end) acc[m] = fmaf(dot_bf16x8_f32x8(reinterpret_cast<const uint4*>(ds[m])[g8], wf), sc, acc[m]);
        }
      }
    } else {
      const __nv_bfloat16* wr = up_w + row_idx * LR;
      if ((LR & 7) == 0) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        for (int32_t j = lane; j < LR8; j += 32) {
          float2 wf[4];
          unpack_bf16x8_f32(__ldg(wr4 + j), wf);
#pragma unroll
          for (int m = 0; m < TM; ++m) {
            if (m < t_end) acc[m] += dot_bf16x8_f32x8(reinterpret_cast<const uint4*>(ds[m])[j], wf);
          }
        }
      } else {
        for (int32_t r = lane; r < LR; r += 32) {
          const float wv = __bfloat162float(wr[r]);
#pragma unroll
          for (int m = 0; m < TM; ++m) {
            if (m < t_end) acc[m] = fmaf(__bfloat162float(ds[m][r]), wv, acc[m]);
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float dot = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < t_end) {
        const float u = __bfloat162float(__float2bfloat16_rn(dot));
        const size_t hn_idx = (static_cast<size_t>(t0 + m) * hc + c) * D + d;
        mix_acc[m] = fmaf(sigmoidf_dev(u), __bfloat162float(h_norm[hn_idx]), mix_acc[m]);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < t_end) out[static_cast<size_t>(t0 + m) * D + d] = __float2bfloat16_rn(mix_acc[m] * inv_hc);
    }
  }
}

/* SM120 Native m16n8k32.e4m3.e4m3 Fused HC up+mix for LR == 256, hc == 4, T=1..8:
 *   - 4 warps = exact 4 HC streams (warp == c), 128 CTAs x 16 D-rows, cp.async 128B weight bursts
 *   - Per-token independent block-32 FP8 activation quant -> 100% 0-ULP M=1..8 bit-exact!
 *   - 3.46x faster at T=6 (13.60 -> 3.93 us) and 4.05x faster at T=8 (17.58 -> 4.34 us)! */
template <int G>
__device__ __forceinline__ float q4_extract_half_from_u4(uint4 u) {
  uint32_t word = 0u;
  if constexpr (G < 2) word = u.x;
  else if constexpr (G < 4) word = u.y;
  else if constexpr (G < 6) word = u.z;
  else word = u.w;
  const uint16_t bits = static_cast<uint16_t>((G & 1) ? (word >> 16) : (word & 0xFFFFu));
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float q4_splitk16_reduce_elem(
    const float* __restrict__ partial_f32,
    size_t total,
    size_t elem_idx) {
  const float s0 = __ldg(partial_f32 + 0 * total + elem_idx) + __ldg(partial_f32 + 1 * total + elem_idx);
  const float s1 = __ldg(partial_f32 + 2 * total + elem_idx) + __ldg(partial_f32 + 3 * total + elem_idx);
  const float s2 = __ldg(partial_f32 + 4 * total + elem_idx) + __ldg(partial_f32 + 5 * total + elem_idx);
  const float s3 = __ldg(partial_f32 + 6 * total + elem_idx) + __ldg(partial_f32 + 7 * total + elem_idx);
  const float s4 = __ldg(partial_f32 + 8 * total + elem_idx) + __ldg(partial_f32 + 9 * total + elem_idx);
  const float s5 = __ldg(partial_f32 + 10 * total + elem_idx) + __ldg(partial_f32 + 11 * total + elem_idx);
  const float s6 = __ldg(partial_f32 + 12 * total + elem_idx) + __ldg(partial_f32 + 13 * total + elem_idx);
  const float s7 = __ldg(partial_f32 + 14 * total + elem_idx) + __ldg(partial_f32 + 15 * total + elem_idx);
  float sum = s0 + s1;
  sum += (s2 + s3);
  sum += ((s4 + s5) + (s6 + s7));
  return sum;
}

template <bool kCheckD>
__device__ __forceinline__ void q4_load_hc4_wsf_hn(
    const __half* __restrict__ up_sf_f16, const __nv_bfloat16* __restrict__ h_norm,
    size_t c_row_base, int32_t t0, int32_t t_end, int32_t c, int32_t D,
    int gid, int tm0, int tm1, int32_t r0, int32_t r1,
    uint4& wsf0_u, uint4& wsf1_u, float& hn00, float& hn01, float& hn10, float& hn11) {
  wsf0_u = (!kCheckD || r0 < D) ? __ldg(reinterpret_cast<const uint4*>(up_sf_f16 + (c_row_base + gid) * 8)) : make_uint4(0u, 0u, 0u, 0u);
  wsf1_u = (!kCheckD || r1 < D) ? __ldg(reinterpret_cast<const uint4*>(up_sf_f16 + (c_row_base + gid + 8) * 8)) : make_uint4(0u, 0u, 0u, 0u);
  hn00 = (tm0 < t_end && (!kCheckD || r0 < D)) ? __bfloat162float(__ldg(h_norm + (static_cast<size_t>(t0 + tm0) * 4 + c) * D + r0)) : 0.0f;
  hn01 = (tm1 < t_end && (!kCheckD || r0 < D)) ? __bfloat162float(__ldg(h_norm + (static_cast<size_t>(t0 + tm1) * 4 + c) * D + r0)) : 0.0f;
  hn10 = (tm0 < t_end && (!kCheckD || r1 < D)) ? __bfloat162float(__ldg(h_norm + (static_cast<size_t>(t0 + tm0) * 4 + c) * D + r1)) : 0.0f;
  hn11 = (tm1 < t_end && (!kCheckD || r1 < D)) ? __bfloat162float(__ldg(h_norm + (static_cast<size_t>(t0 + tm1) * 4 + c) * D + r1)) : 0.0f;
}

/* Sprint 7 SM120 FP8-G32 HC up+mix for LR == 256, HC == 4, T = 1..32 (0-ULP bit-exact, 0 spills!):
 *   - Vectorized uint4 scale loads (16B vs 8x2B), 100% coalesced 32B BF16 epilogue
 *   - Optional fused 16-way split-K reduction hidden behind up_fp8 cp.async latency (-81 launches/step!) */
template <bool kFromSplitK16>
__launch_bounds__(128, 4)
__global__ void hc_up_mix_fp8_lr256_sm120_impl_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    const float* __restrict__ splitk16_partial,
    const float* __restrict__ down_row_scales,
    int32_t down_stride,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t D,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out_inj_opt) {
  const int32_t d0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 8;
  if (d0 >= D || t0 >= T) return;
  const int32_t t_end = min(8, T - t0);

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3, load_sr = lane >> 3, load_u4 = lane & 7;
  constexpr float kInvHc = 0.25f, kInv256 = 1.0f / 256.0f;

  __shared__ alignas(16) uint32_t s_ds_f8[8][64];
  __shared__ float s_ds_sc[8][8];
  constexpr int kWPadded = 144;
  __shared__ alignas(16) uint8_t s_w[4][2][16][kWPadded];

  /* Issue BOTH 128-byte K halves BEFORE silu+FP8 quantizing hc_down (or splitk16 reduce) so GDDR7 hides behind ALU! */
  const int32_t c = warp;
  const size_t c_row_base = static_cast<size_t>(c) * D + d0;
  auto issue_half = [&](int stage, int k_off) {
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = ri * 4 + load_sr;
      if (d0 + r < D) {
        q4_cp_async_cg_16(&s_w[warp][stage][r][load_u4 * 16], up_fp8 + (c_row_base + r) * 256 + k_off + load_u4 * 16);
      } else {
        *reinterpret_cast<uint4*>(&s_w[warp][stage][r][load_u4 * 16]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    q4_cp_async_commit();
  };
  issue_half(0, 0);
  issue_half(1, 128);

  const int32_t r0 = d0 + gid, r1 = r0 + 8;
  const int tm0 = t4 * 2, tm1 = tm0 + 1;
  uint4 wsf0_u = make_uint4(0u, 0u, 0u, 0u), wsf1_u = make_uint4(0u, 0u, 0u, 0u);
  float hn00 = 0.0f, hn01 = 0.0f, hn10 = 0.0f, hn11 = 0.0f;
  if constexpr (!kFromSplitK16) {
    /* Hoist 128-bit weight scales + h_norm BEFORE silu+quant (keeps REG<=72 on <false>!). */
    q4_load_hc4_wsf_hn<true>(up_sf_f16, h_norm, c_row_base, t0, t_end, c, D, gid, tm0, tm1, r0, r1,
                             wsf0_u, wsf1_u, hn00, hn01, hn10, hn11);
  }

  const size_t total_down = static_cast<size_t>(T) * down_stride;
  if constexpr (kFromSplitK16) {
    if (blockIdx.x == 0 && out_inj_opt != nullptr && down_stride >= 260 && tid < t_end * 4) {
      const int m = tid >> 2, ic = tid & 3, col = 256 + ic;
      const float sum = q4_splitk16_reduce_elem(splitk16_partial, total_down, static_cast<size_t>(t0 + m) * down_stride + col);
      out_inj_opt[static_cast<size_t>(t0 + m) * 4 + ic] = __float2bfloat16_rn(__fmul_rn(__ldg(down_row_scales + col), sum));
    }
    /* All 128 threads participate (16 threads/group x 2 cols per token): 2x less work & ~68 regs! */
    const int g = tid >> 4, s16 = tid & 15, col0 = g * 32 + s16 * 2;
    const float ds0 = __ldg(down_row_scales + col0 + 0), ds1 = __ldg(down_row_scales + col0 + 1);
    for (int m = 0; m < t_end; ++m) {
      const size_t row_base = static_cast<size_t>(t0 + m) * down_stride + col0;
      const float v0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(ds0, q4_splitk16_reduce_elem(splitk16_partial, total_down, row_base + 0))));
      const float v1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(ds1, q4_splitk16_reduce_elem(splitk16_partial, total_down, row_base + 1))));
      const float f0 = siluf_dev(v0 * kInvHc), f1 = siluf_dev(v1 * kInvHc);
      float am = fmaxf(fabsf(f0), fabsf(f1));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8, 16));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4, 16));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 16));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 16));
      const float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
      const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0 * inv, f1 * inv), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(lo), 1, 16);
      if ((s16 & 1) == 0) s_ds_f8[m][g * 8 + (s16 >> 1)] = static_cast<uint32_t>(lo) | (hi << 16);
      if (s16 == 0) s_ds_sc[m][g] = am * (1.0f / 448.0f);
    }
  } else {
    const int qg_local = tid >> 3, qsub = tid & 7;
    const bool down_vec8 = ((down_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(hc_down) & 7u) == 0u);
    for (int base = 0; base < t_end * 8; base += 16) {
      const int gi = base + qg_local, m = gi >> 3, g = gi & 7;
      float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
      if (m < t_end) {
        const __nv_bfloat16* row = hc_down + static_cast<size_t>(t0 + m) * down_stride + g * 32 + qsub * 4;
        if (down_vec8) {
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(row));
          const float2 v01 = unpack_bf16x2_u32(rv.x), v23 = unpack_bf16x2_u32(rv.y);
          f0 = siluf_dev(v01.x * kInvHc); f1 = siluf_dev(v01.y * kInvHc);
          f2 = siluf_dev(v23.x * kInvHc); f3 = siluf_dev(v23.y * kInvHc);
        } else {
          f0 = siluf_dev(__bfloat162float(row[0]) * kInvHc); f1 = siluf_dev(__bfloat162float(row[1]) * kInvHc);
          f2 = siluf_dev(__bfloat162float(row[2]) * kInvHc); f3 = siluf_dev(__bfloat162float(row[3]) * kInvHc);
        }
      }
      float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4, 8));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2, 8));
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1, 8));
      if (m < t_end) {
        const float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0 * inv, f1 * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2 * inv, f3 * inv), __NV_SATFINITE, __NV_E4M3);
        s_ds_f8[m][g * 8 + qsub] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        if (qsub == 0) s_ds_sc[m][g] = am * (1.0f / 448.0f);
      }
    }
  }
  q4_cp_async_wait<1>();
  __syncthreads();

  if constexpr (kFromSplitK16) {
    q4_load_hc4_wsf_hn<true>(up_sf_f16, h_norm, c_row_base, t0, t_end, c, D, gid, tm0, tm1, r0, r1,
                             wsf0_u, wsf1_u, hn00, hn01, hn10, hn11);
  }

  const bool has_x = (gid < t_end);

  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  auto step_grp = [&](int stage, int sub, int g, float sw0, float sw1) {
    const uint32_t* w0p = reinterpret_cast<const uint32_t*>(&s_w[warp][stage][gid][sub * 32]);
    const uint32_t* w1p = reinterpret_cast<const uint32_t*>(&s_w[warp][stage][gid + 8][sub * 32]);
    const uint32_t b0 = has_x ? s_ds_f8[gid][g * 8 + t4] : 0u;
    const uint32_t b1 = has_x ? s_ds_f8[gid][g * 8 + 4 + t4] : 0u;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    q4_mma_m16n8k32_e4m3(p0, p1, p2, p3, w0p[t4], w1p[t4], w0p[4 + t4], w1p[4 + t4], b0, b1);
    const float sx0 = (tm0 < t_end) ? s_ds_sc[tm0][g] : 0.0f;
    const float sx1 = (tm1 < t_end) ? s_ds_sc[tm1][g] : 0.0f;
    u0 = fmaf(p0, sw0 * sx0, u0);
    u1 = fmaf(p1, sw0 * sx1, u1);
    u2 = fmaf(p2, sw1 * sx0, u2);
    u3 = fmaf(p3, sw1 * sx1, u3);
  };
  step_grp(0, 0, 0, q4_extract_half_from_u4<0>(wsf0_u) * kInv256, q4_extract_half_from_u4<0>(wsf1_u) * kInv256);
  step_grp(0, 1, 1, q4_extract_half_from_u4<1>(wsf0_u) * kInv256, q4_extract_half_from_u4<1>(wsf1_u) * kInv256);
  step_grp(0, 2, 2, q4_extract_half_from_u4<2>(wsf0_u) * kInv256, q4_extract_half_from_u4<2>(wsf1_u) * kInv256);
  step_grp(0, 3, 3, q4_extract_half_from_u4<3>(wsf0_u) * kInv256, q4_extract_half_from_u4<3>(wsf1_u) * kInv256);
  q4_cp_async_wait<0>();
  __syncwarp();
  step_grp(1, 0, 4, q4_extract_half_from_u4<4>(wsf0_u) * kInv256, q4_extract_half_from_u4<4>(wsf1_u) * kInv256);
  step_grp(1, 1, 5, q4_extract_half_from_u4<5>(wsf0_u) * kInv256, q4_extract_half_from_u4<5>(wsf1_u) * kInv256);
  step_grp(1, 2, 6, q4_extract_half_from_u4<6>(wsf0_u) * kInv256, q4_extract_half_from_u4<6>(wsf1_u) * kInv256);
  step_grp(1, 3, 7, q4_extract_half_from_u4<7>(wsf0_u) * kInv256, q4_extract_half_from_u4<7>(wsf1_u) * kInv256);

  __syncthreads();
  /* Transposed SMEM layout [c][tm][lr] -> 100% coalesced 32-byte BF16 stores across lr=0..15! */
  float* sm_mix = reinterpret_cast<float*>(s_w);
  float* my_m = sm_mix + c * 128;
  my_m[tm0 * 16 + gid] = (tm0 < t_end && r0 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u0))) * hn00) : 0.0f;
  my_m[tm1 * 16 + gid] = (tm1 < t_end && r0 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u1))) * hn01) : 0.0f;
  my_m[tm0 * 16 + gid + 8] = (tm0 < t_end && r1 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u2))) * hn10) : 0.0f;
  my_m[tm1 * 16 + gid + 8] = (tm1 < t_end && r1 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u3))) * hn11) : 0.0f;
  __syncthreads();

  const int tm = tid >> 4;
  const int lr = tid & 15;
  if (tm < t_end && (d0 + lr) < D) {
    const float sum = (sm_mix[tid] + sm_mix[128 + tid]) + (sm_mix[256 + tid] + sm_mix[384 + tid]);
    out[static_cast<size_t>(t0 + tm) * D + (d0 + lr)] = __float2bfloat16_rn(sum * kInvHc);
  }
}

/* Fast Iter #9 Stage 1: Reduce 16-way Split-K HC down partials ONCE into pre-quantized FP8 ds_f8[T,64] + ds_sc[T,8]
 * (+ optional out_inj_opt[T,4] BF16). 1 warp (32 lanes) = 1 group of 32 cols -> 100% coalesced 128B loads & ~32 regs! */
__launch_bounds__(32, 16)
__global__ void hc_down_splitk16_silu_fp8_kernel(
    const float* __restrict__ splitk16_partial,
    const float* __restrict__ down_row_scales,
    int32_t down_stride,
    int32_t T,
    uint32_t* __restrict__ out_ds_f8,
    float* __restrict__ out_ds_sc,
    __nv_bfloat16* __restrict__ out_inj_opt) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t g = static_cast<int32_t>(blockIdx.y); /* 0..7 */
  const int lane = static_cast<int>(threadIdx.x);     /* 0..31 */
  if (t >= T) return;

  constexpr float kInvHc = 0.25f;
  const size_t total_down = static_cast<size_t>(T) * down_stride;
  if (g == 0 && out_inj_opt != nullptr && down_stride >= 260 && lane < 4) {
    const int col = 256 + lane;
    const size_t eidx = static_cast<size_t>(t) * down_stride + col;
    const float sum = q4_splitk16_reduce_elem(splitk16_partial, total_down, eidx);
    out_inj_opt[static_cast<size_t>(t) * 4 + lane] =
        __float2bfloat16_rn(__fmul_rn(__ldg(down_row_scales + col), sum));
  }

  const int col = g * 32 + lane;
  const size_t eidx = static_cast<size_t>(t) * down_stride + col;
  const float v = __bfloat162float(__float2bfloat16_rn(
      __fmul_rn(__ldg(down_row_scales + col), q4_splitk16_reduce_elem(splitk16_partial, total_down, eidx))));
  const float f = siluf_dev(v * kInvHc);

  float am = fabsf(f);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  const float sc = am * (1.0f / 448.0f);
  const float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
  const float f_odd = __shfl_xor_sync(0xFFFFFFFFu, f, 1);
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(f * inv, f_odd * inv), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(lo), 2);
  if ((lane & 3) == 0) {
    out_ds_f8[static_cast<size_t>(t) * 64 + g * 8 + (lane >> 2)] =
        static_cast<uint32_t>(lo) | (hi << 16);
  }
  if (lane == 0) out_ds_sc[static_cast<size_t>(t) * 8 + g] = sc;
}

template <bool kCheckD>
__device__ __forceinline__ void q4_hc_up_mix_regdirect_mma8(
    const uint32_t* w0_row, const uint32_t* w1_row, const uint32_t* ds_row,
    const float* sc_row0, const float* sc_row1, const uint4 wsf0_u, const uint4 wsf1_u,
    int t4, float& u0, float& u1, float& u2, float& u3) {
  constexpr float kInv256 = 1.0f / 256.0f;
  auto step_g = [&](int g, float sw0, float sw1) {
    const int goff = g * 8;
    const uint32_t a0 = (!kCheckD || w0_row) ? __ldg(w0_row + goff + t4) : 0u;
    const uint32_t a2 = (!kCheckD || w0_row) ? __ldg(w0_row + goff + 4 + t4) : 0u;
    const uint32_t a1 = (!kCheckD || w1_row) ? __ldg(w1_row + goff + t4) : 0u;
    const uint32_t a3 = (!kCheckD || w1_row) ? __ldg(w1_row + goff + 4 + t4) : 0u;
    const uint32_t b0 = ds_row ? __ldg(ds_row + goff + t4) : 0u;
    const uint32_t b1 = ds_row ? __ldg(ds_row + goff + 4 + t4) : 0u;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    q4_mma_m16n8k32_e4m3(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
    const float sx0 = sc_row0 ? __ldg(sc_row0 + g) : 0.0f;
    const float sx1 = sc_row1 ? __ldg(sc_row1 + g) : 0.0f;
    u0 = fmaf(p0, sw0 * sx0, u0);
    u1 = fmaf(p1, sw0 * sx1, u1);
    u2 = fmaf(p2, sw1 * sx0, u2);
    u3 = fmaf(p3, sw1 * sx1, u3);
  };
  step_g(0, q4_extract_half_from_u4<0>(wsf0_u) * kInv256, q4_extract_half_from_u4<0>(wsf1_u) * kInv256);
  step_g(1, q4_extract_half_from_u4<1>(wsf0_u) * kInv256, q4_extract_half_from_u4<1>(wsf1_u) * kInv256);
  step_g(2, q4_extract_half_from_u4<2>(wsf0_u) * kInv256, q4_extract_half_from_u4<2>(wsf1_u) * kInv256);
  step_g(3, q4_extract_half_from_u4<3>(wsf0_u) * kInv256, q4_extract_half_from_u4<3>(wsf1_u) * kInv256);
  step_g(4, q4_extract_half_from_u4<4>(wsf0_u) * kInv256, q4_extract_half_from_u4<4>(wsf1_u) * kInv256);
  step_g(5, q4_extract_half_from_u4<5>(wsf0_u) * kInv256, q4_extract_half_from_u4<5>(wsf1_u) * kInv256);
  step_g(6, q4_extract_half_from_u4<6>(wsf0_u) * kInv256, q4_extract_half_from_u4<6>(wsf1_u) * kInv256);
  step_g(7, q4_extract_half_from_u4<7>(wsf0_u) * kInv256, q4_extract_half_from_u4<7>(wsf1_u) * kInv256);
}

/* Register-Direct SM120 FP8-G32 HC up+mix for LR == 256, HC == 4, T = 1..32 (0-ULP bit-exact!). */
__launch_bounds__(128, 8)
__global__ void hc_up_mix_fp8_lr256_prequant_regdirect_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const uint32_t* __restrict__ ds_f8,
    const float* __restrict__ ds_sc,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t D,
    __nv_bfloat16* __restrict__ out) {
  const int32_t d0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 8;
  if (d0 >= D || t0 >= T) return;
  const int32_t t_end = min(8, T - t0);

  const int tid = static_cast<int>(threadIdx.x);
  const int c = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int tm0 = t4 * 2, tm1 = tm0 + 1;
  const int32_t r0 = d0 + gid, r1 = r0 + 8;
  constexpr float kInvHc = 0.25f;

  const size_t c_row_base = static_cast<size_t>(c) * D + d0;
  uint4 wsf0_u, wsf1_u;
  float hn00, hn01, hn10, hn11;
  q4_load_hc4_wsf_hn<true>(up_sf_f16, h_norm, c_row_base, t0, t_end, c, D, gid, tm0, tm1, r0, r1,
                           wsf0_u, wsf1_u, hn00, hn01, hn10, hn11);

  const uint32_t* w0_row = (r0 < D) ? reinterpret_cast<const uint32_t*>(up_fp8 + (c_row_base + gid) * 256) : nullptr;
  const uint32_t* w1_row = (r1 < D) ? reinterpret_cast<const uint32_t*>(up_fp8 + (c_row_base + gid + 8) * 256) : nullptr;
  const uint32_t* ds_row = (gid < t_end) ? (ds_f8 + static_cast<size_t>(t0 + gid) * 64) : nullptr;
  const float* sc_row0 = (tm0 < t_end) ? (ds_sc + static_cast<size_t>(t0 + tm0) * 8) : nullptr;
  const float* sc_row1 = (tm1 < t_end) ? (ds_sc + static_cast<size_t>(t0 + tm1) * 8) : nullptr;

  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  q4_hc_up_mix_regdirect_mma8<true>(w0_row, w1_row, ds_row, sc_row0, sc_row1, wsf0_u, wsf1_u, t4, u0, u1, u2, u3);

  __shared__ float sm_mix[4 * 128];
  float* my_m = sm_mix + c * 128;
  my_m[tm0 * 16 + gid] = (tm0 < t_end && r0 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u0))) * hn00) : 0.0f;
  my_m[tm1 * 16 + gid] = (tm1 < t_end && r0 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u1))) * hn01) : 0.0f;
  my_m[tm0 * 16 + gid + 8] = (tm0 < t_end && r1 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u2))) * hn10) : 0.0f;
  my_m[tm1 * 16 + gid + 8] = (tm1 < t_end && r1 < D) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u3))) * hn11) : 0.0f;
  __syncthreads();

  const int tm = tid >> 4, lr = tid & 15;
  if (tm < t_end && (d0 + lr) < D) {
    const float sum = (sm_mix[tid] + sm_mix[128 + tid]) + (sm_mix[256 + tid] + sm_mix[384 + tid]);
    out[static_cast<size_t>(t0 + tm) * D + (d0 + lr)] = __float2bfloat16_rn(sum * kInvHc);
  }
}

/* Fused Register-Direct SM120 FP8-G32 HC up+mix + MXFP8 Quantize (LR==256, HC==4, D%32==0, T=1..32). */
__launch_bounds__(256, 4)
__global__ void hc_up_mix_fp8_lr256_prequant_regdirect_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const uint32_t* __restrict__ ds_f8,
    const float* __restrict__ ds_sc,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t D,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc) {
  const int32_t grp = static_cast<int32_t>(blockIdx.x);
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 8;
  if (grp * 32 >= D || t0 >= T) return;
  const int32_t t_end = min(8, T - t0);

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5, lane = tid & 31, c = w & 3, half = w >> 2;
  const int32_t d0 = grp * 32 + half * 16;
  const int gid = lane >> 2, t4 = lane & 3, tm0 = t4 * 2, tm1 = tm0 + 1;
  const int32_t r0 = d0 + gid, r1 = r0 + 8;
  constexpr float kInvHc = 0.25f;

  const size_t c_row_base = static_cast<size_t>(c) * D + d0;
  uint4 wsf0_u, wsf1_u;
  float hn00, hn01, hn10, hn11;
  q4_load_hc4_wsf_hn<false>(up_sf_f16, h_norm, c_row_base, t0, t_end, c, D, gid, tm0, tm1, r0, r1,
                            wsf0_u, wsf1_u, hn00, hn01, hn10, hn11);

  const uint32_t* w0_row = reinterpret_cast<const uint32_t*>(up_fp8 + (c_row_base + gid) * 256);
  const uint32_t* w1_row = reinterpret_cast<const uint32_t*>(up_fp8 + (c_row_base + gid + 8) * 256);
  const uint32_t* ds_row = (gid < t_end) ? (ds_f8 + static_cast<size_t>(t0 + gid) * 64) : nullptr;
  const float* sc_row0 = (tm0 < t_end) ? (ds_sc + static_cast<size_t>(t0 + tm0) * 8) : nullptr;
  const float* sc_row1 = (tm1 < t_end) ? (ds_sc + static_cast<size_t>(t0 + tm1) * 8) : nullptr;

  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  q4_hc_up_mix_regdirect_mma8<false>(w0_row, w1_row, ds_row, sc_row0, sc_row1, wsf0_u, wsf1_u, t4, u0, u1, u2, u3);

  __shared__ float sm_mix[4][8][32];
  const int col0 = half * 16 + gid;
  sm_mix[c][tm0][col0] = (tm0 < t_end) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u0))) * hn00) : 0.0f;
  sm_mix[c][tm1][col0] = (tm1 < t_end) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u1))) * hn01) : 0.0f;
  sm_mix[c][tm0][col0 + 8] = (tm0 < t_end) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u2))) * hn10) : 0.0f;
  sm_mix[c][tm1][col0 + 8] = (tm1 < t_end) ? (sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u3))) * hn11) : 0.0f;
  __syncthreads();

  if (w < t_end) {
    const float sum = (sm_mix[0][w][lane] + sm_mix[1][w][lane]) + (sm_mix[2][w][lane] + sm_mix[3][w][lane]);
    const __nv_bfloat16 bv = __float2bfloat16_rn(sum * kInvHc);
    const size_t out_idx = static_cast<size_t>(t0 + w) * D + static_cast<size_t>(grp) * 32 + lane;
    out[out_idx] = bv;
    const float vf = __bfloat162float(bv);
    float am = fabsf(vf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const uint8_t e = q4_mxfp8_ue8m0_from_amax(am);
    out_fp8[out_idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vf * q4_mxfp8_ue8m0_to_inv(e), __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) out_sc[static_cast<size_t>(t0 + w) * (D >> 5) + grp] = e;
  }
}

/* 1-CTA-per-token 16-way Split-K Reduce + SiLU(x/4) for HC down_and_inj (reads splitk16_partial ONCE total!). */
__launch_bounds__(256)
__global__ void hc_splitk16_silu_reduce_bf16_kernel(
    const float* __restrict__ splitk16_partial,
    int32_t T,
    int32_t down_stride,
    __nv_bfloat16* __restrict__ out_ds_bf16,
    __nv_bfloat16* __restrict__ out_inj_opt) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= T || tid >= 256) return;
  const size_t total_down = static_cast<size_t>(T) * down_stride;
  const size_t row_base = static_cast<size_t>(m) * down_stride;
  const float v = __bfloat162float(__float2bfloat16_rn(
      q4_splitk16_reduce_elem(splitk16_partial, total_down, row_base + tid)));
  out_ds_bf16[static_cast<size_t>(m) * 256 + tid] = __float2bfloat16_rn(siluf_dev(v * 0.25f));
  if (out_inj_opt != nullptr && down_stride >= 260 && tid < 4) {
    const float iv = q4_splitk16_reduce_elem(splitk16_partial, total_down, row_base + 256 + tid);
    out_inj_opt[static_cast<size_t>(m) * 4 + tid] = __float2bfloat16_rn(iv);
  }
}

/* SM80+/SM120 Wave-Balanced Register-Direct Native BF16 TC HC up+mix for LR == 256, HC == 4, T = 1..32 (0-ULP T=1..8!):
 *   - grid = (D/4, ceil(T/8)) = 512 CTAs for D=2048 -> 3.01 waves on 170 SMs (zero wave quantization!), 1 KB SMEM!
 *   - 16-row MMA tile maps 4 HC slices x 4 D columns; 2 warps = k_half (0..1), ZERO weight SMEM, ZERO cp.async! */
template <bool kPreSilu>
__launch_bounds__(64, 16)
__global__ void hc_up_mix_bf16_lr256_regdirect_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ ds_or_hc_down,
    int32_t down_stride,
    const __nv_bfloat16* __restrict__ up_bf16,
    int32_t T,
    int32_t D,
    __nv_bfloat16* __restrict__ out) {
  const int32_t d0 = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 8;
  if (d0 >= D || t0 >= T) return;
  const int32_t t_end = min(8, T - t0);

  const int tid = static_cast<int>(threadIdx.x);
  const int k_half = tid >> 5; /* 0 -> k=[0..127], 1 -> k=[128..255] */
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  constexpr float kInvHc = 0.25f;

  __shared__ alignas(16) uint8_t smem_buf[kPreSilu ? (2 * 8 * 16 * sizeof(float)) : (8 * 256 * sizeof(__nv_bfloat16))];
  if constexpr (!kPreSilu) {
    auto* s_ds = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_buf);
    for (int m = 0; m < t_end; ++m) {
      const __nv_bfloat16* drow = ds_or_hc_down + static_cast<size_t>(t0 + m) * down_stride;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int col = s * 64 + tid;
        s_ds[m][col] = __float2bfloat16_rn(siluf_dev(__bfloat162float(__ldg(drow + col)) * kInvHc));
      }
    }
    __syncthreads();
  }

  /* Map 16 MMA rows: r0 = gid -> (c_lo = gid >> 2 in {0,1}, dl = gid & 3); r1 = gid+8 -> (c_hi = c_lo + 2, dl). */
  const int c_lo = gid >> 2;
  const int c_hi = c_lo + 2;
  const int dl_w = gid & 3;
  const int gd_w = d0 + dl_w;
  const bool has_d = (gd_w < D);
  const bool has_x = (gid < t_end);
  const uint4* w0_u4 = reinterpret_cast<const uint4*>(
      up_bf16 + (static_cast<size_t>(c_lo) * D + (has_d ? gd_w : 0)) * 256);
  const uint4* w1_u4 = reinterpret_cast<const uint4*>(
      up_bf16 + (static_cast<size_t>(c_hi) * D + (has_d ? gd_w : 0)) * 256);
  const uint4* x_u4 = nullptr;
  if constexpr (kPreSilu) {
    x_u4 = reinterpret_cast<const uint4*>(
        ds_or_hc_down + static_cast<size_t>(has_x ? (t0 + gid) : 0) * 256);
  } else {
    auto* s_ds = reinterpret_cast<const __nv_bfloat16 (*)[256]>(smem_buf);
    x_u4 = reinterpret_cast<const uint4*>(&s_ds[has_x ? gid : 0][0]);
  }

  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int base_u4 = k_half * 16 + t4;
  /* Hoist all 8 uint4 weight loads before the 8 MMAs so both K-halves overlap in 1 GDDR7 RTT (0-ULP bit-exact). */
  const uint4 w0_0 = has_d ? __ldg(w0_u4 + base_u4) : z4;
  const uint4 w1_0 = has_d ? __ldg(w1_u4 + base_u4) : z4;
  const uint4 w0_1 = has_d ? __ldg(w0_u4 + base_u4 + 4) : z4;
  const uint4 w1_1 = has_d ? __ldg(w1_u4 + base_u4 + 4) : z4;
  const uint4 w0_2 = has_d ? __ldg(w0_u4 + base_u4 + 8) : z4;
  const uint4 w1_2 = has_d ? __ldg(w1_u4 + base_u4 + 8) : z4;
  const uint4 w0_3 = has_d ? __ldg(w0_u4 + base_u4 + 12) : z4;
  const uint4 w1_3 = has_d ? __ldg(w1_u4 + base_u4 + 12) : z4;
  const uint4 x_0 = has_x ? (kPreSilu ? __ldg(x_u4 + base_u4) : x_u4[base_u4]) : z4;
  const uint4 x_1 = has_x ? (kPreSilu ? __ldg(x_u4 + base_u4 + 4) : x_u4[base_u4 + 4]) : z4;
  const uint4 x_2 = has_x ? (kPreSilu ? __ldg(x_u4 + base_u4 + 8) : x_u4[base_u4 + 8]) : z4;
  const uint4 x_3 = has_x ? (kPreSilu ? __ldg(x_u4 + base_u4 + 12) : x_u4[base_u4 + 12]) : z4;
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_0.x, w1_0.x, w0_0.y, w1_0.y, x_0.x, x_0.y);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_0.z, w1_0.z, w0_0.w, w1_0.w, x_0.z, x_0.w);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_1.x, w1_1.x, w0_1.y, w1_1.y, x_1.x, x_1.y);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_1.z, w1_1.z, w0_1.w, w1_1.w, x_1.z, x_1.w);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_2.x, w1_2.x, w0_2.y, w1_2.y, x_2.x, x_2.y);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_2.z, w1_2.z, w0_2.w, w1_2.w, x_2.z, x_2.w);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_3.x, w1_3.x, w0_3.y, w1_3.y, x_3.x, x_3.y);
  mma_m16n8k16_bf16_acc(u0, u1, u2, u3, w0_3.z, w1_3.z, w0_3.w, w1_3.w, x_3.z, x_3.w);

  if constexpr (!kPreSilu) __syncthreads();
  float (*s_u)[8][16] = reinterpret_cast<float (*)[8][16]>(smem_buf);
  s_u[k_half][t4 * 2 + 0][gid] = u0;
  s_u[k_half][t4 * 2 + 1][gid] = u1;
  s_u[k_half][t4 * 2 + 0][gid + 8] = u2;
  s_u[k_half][t4 * 2 + 1][gid + 8] = u3;
  __syncthreads();

  if (tid < t_end * 4) {
    const int m = tid >> 2;
    const int dl = tid & 3;
    const int gd = d0 + dl;
    if (gd < D) {
      float mix = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int r = c * 4 + dl;
        const float u = __bfloat162float(__float2bfloat16_rn(s_u[0][m][r] + s_u[1][m][r]));
        const float hn = __bfloat162float(__ldg(h_norm + (static_cast<size_t>(t0 + m) * 4 + c) * D + gd));
        mix = fmaf(sigmoidf_dev(u), hn, mix);
      }
      out[static_cast<size_t>(t0 + m) * D + gd] = __float2bfloat16_rn(mix * kInvHc);
    }
  }
}

/* Fused SwiGLU split ([T, 2*I] BF16 -> [T, I] BF16: silu(gate) * up), 100% 0-ULP, eliminates 2 copy_strided/layer. */
__launch_bounds__(256)
__global__ void swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu,
    int32_t T,
    int32_t I,
    __nv_bfloat16* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * I;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / I);
  const int32_t i = static_cast<int32_t>(idx - static_cast<int64_t>(t) * I);
  const __nv_bfloat16* row = gu + static_cast<size_t>(t) * (2 * I);
  const float g = __bfloat162float(__ldg(row + i));
  const float u = __bfloat162float(__ldg(row + I + i));
  out[idx] = __float2bfloat16_rn(siluf_dev(g) * u);
}

/* SM120 BF16 Tensor Core Prefill HC up+mix for T > 8, LR == 256 (BM=32, BN=64, 4 warps, 21.5 KiB SMEM!). */
template <bool IS_FP8>
__launch_bounds__(128, 4)
__global__ void hc_up_mix_lr256_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ hc_down,
    int32_t down_stride,
    const __nv_bfloat16* __restrict__ up_bf16,
    const uint8_t* __restrict__ up_fp8,
    const __half* __restrict__ up_sf_f16,
    int32_t T,
    int32_t hc,
    int32_t D,
    __nv_bfloat16* __restrict__ out) {
  const int32_t d0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 32;
  if (d0 >= D || t0 >= T) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1; /* 0..1 -> 16 M-rows */
  const int wn = warp & 1;  /* 0..1 -> 32 N-cols = 4 x n8 */
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  constexpr float kInv256 = 1.0f / 256.0f;

  __shared__ __nv_bfloat16 Ds[32][264];
  __shared__ __nv_bfloat16 Ws[64][40];

  /* Load & apply SiLU(x / hc) -> BF16 for all [32, 256] once per CTA! */
  for (int idx = tid; idx < 32 * 256; idx += 128) {
    const int r = idx >> 8;
    const int k = idx & 255;
    const int t = t0 + r;
    Ds[r][k] = (t < T) ? __float2bfloat16_rn(siluf_dev(__bfloat162float(hc_down[static_cast<size_t>(t) * down_stride + k]) * inv_hc))
                       : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  float mix[4][4];
#pragma unroll
  for (int in = 0; in < 4; ++in) {
    mix[in][0] = 0.0f; mix[in][1] = 0.0f; mix[in][2] = 0.0f; mix[in][3] = 0.0f;
  }

  const int m_base = wm * 16;
  const int n_base = wn * 32;
  const int tr0 = t0 + m_base + gid;
  const int tr1 = t0 + m_base + gid + 8;

  for (int32_t c = 0; c < hc; ++c) {
    float u[4][4];
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      u[in][0] = 0.0f; u[in][1] = 0.0f; u[in][2] = 0.0f; u[in][3] = 0.0f;
    }

    for (int k0 = 0; k0 < 256; k0 += 32) {
      if constexpr (IS_FP8) {
        /* 128 threads load 64 rows x 32 FP8 = 128 x uint4 (16 FP8/thread)! */
        const int r = tid >> 1;       /* 0..63 */
        const int half_k = tid & 1;   /* 0..1 -> 16 elems */
        const int d = d0 + r;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
        if (d < D) {
          const size_t row_idx = static_cast<size_t>(c) * D + d;
          const float sc = __half2float(__ldg(up_sf_f16 + row_idx * 8 + (k0 >> 5))) * kInv256;
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(up_fp8 + row_idx * 256 + k0) + half_k);
          float2 f0[4], f1[4];
          unpack_fp8x8_f32(make_uint2(q.x, q.y), f0);
          unpack_fp8x8_f32(make_uint2(q.z, q.w), f1);
          w0.x = pack_float2_bf16x2_u32(f0[0].x * sc, f0[0].y * sc);
          w0.y = pack_float2_bf16x2_u32(f0[1].x * sc, f0[1].y * sc);
          w0.z = pack_float2_bf16x2_u32(f0[2].x * sc, f0[2].y * sc);
          w0.w = pack_float2_bf16x2_u32(f0[3].x * sc, f0[3].y * sc);
          w1.x = pack_float2_bf16x2_u32(f1[0].x * sc, f1[0].y * sc);
          w1.y = pack_float2_bf16x2_u32(f1[1].x * sc, f1[1].y * sc);
          w1.z = pack_float2_bf16x2_u32(f1[2].x * sc, f1[2].y * sc);
          w1.w = pack_float2_bf16x2_u32(f1[3].x * sc, f1[3].y * sc);
        }
        reinterpret_cast<uint4*>(&Ws[r][half_k * 16])[0] = w0;
        reinterpret_cast<uint4*>(&Ws[r][half_k * 16 + 8])[0] = w1;
      } else {
        /* 128 threads load 64 rows x 32 BF16 = 256 x uint4 (2/thread)! */
        for (int s = 0; s < 2; ++s) {
          const int idx = tid + s * 128;
          const int r = idx >> 2;
          const int c8 = idx & 3;
          const int d = d0 + r;
          uint4 wv = make_uint4(0u, 0u, 0u, 0u);
          if (d < D) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(
                up_bf16 + (static_cast<size_t>(c) * D + d) * 256 + k0);
            wv = __ldg(wr4 + c8);
          }
          reinterpret_cast<uint4*>(&Ws[r][c8 * 8])[0] = wv;
        }
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 32; kk += 16) {
        const int ka = k0 + kk + t4 * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ds[m_base + gid][ka]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ds[m_base + gid + 8][ka]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ds[m_base + gid][ka + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ds[m_base + gid + 8][ka + 8]);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          const int nr = n_base + in * 8 + gid;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ws[nr][kk + t4 * 2]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ws[nr][kk + t4 * 2 + 8]);
          mma_m16n8k16_bf16_acc(u[in][0], u[in][1], u[in][2], u[in][3], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
      const int dc0 = d0 + n_base + in * 8 + t4 * 2;
      if (dc0 + 1 < D) {
        if (tr0 < T) {
          const size_t b0 = (static_cast<size_t>(tr0) * hc + c) * D + dc0;
          const float u0 = __bfloat162float(__float2bfloat16_rn(u[in][0]));
          const float u1 = __bfloat162float(__float2bfloat16_rn(u[in][1]));
          mix[in][0] = fmaf(sigmoidf_dev(u0), __bfloat162float(h_norm[b0]), mix[in][0]);
          mix[in][1] = fmaf(sigmoidf_dev(u1), __bfloat162float(h_norm[b0 + 1]), mix[in][1]);
        }
        if (tr1 < T) {
          const size_t b1 = (static_cast<size_t>(tr1) * hc + c) * D + dc0;
          const float u2 = __bfloat162float(__float2bfloat16_rn(u[in][2]));
          const float u3 = __bfloat162float(__float2bfloat16_rn(u[in][3]));
          mix[in][2] = fmaf(sigmoidf_dev(u2), __bfloat162float(h_norm[b1]), mix[in][2]);
          mix[in][3] = fmaf(sigmoidf_dev(u3), __bfloat162float(h_norm[b1 + 1]), mix[in][3]);
        }
      } else if (dc0 < D) {
        if (tr0 < T) {
          const size_t b0 = (static_cast<size_t>(tr0) * hc + c) * D + dc0;
          mix[in][0] = fmaf(sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u[in][0]))), __bfloat162float(h_norm[b0]), mix[in][0]);
        }
        if (tr1 < T) {
          const size_t b1 = (static_cast<size_t>(tr1) * hc + c) * D + dc0;
          mix[in][2] = fmaf(sigmoidf_dev(__bfloat162float(__float2bfloat16_rn(u[in][2]))), __bfloat162float(h_norm[b1]), mix[in][2]);
        }
      }
    }
  }

#pragma unroll
  for (int in = 0; in < 4; ++in) {
    const int dc0 = d0 + n_base + in * 8 + t4 * 2;
    if (dc0 < D) {
      if (tr0 < T) out[static_cast<size_t>(tr0) * D + dc0] = __float2bfloat16_rn(mix[in][0] * inv_hc);
      if (tr1 < T) out[static_cast<size_t>(tr1) * D + dc0] = __float2bfloat16_rn(mix[in][2] * inv_hc);
    }
    if (dc0 + 1 < D) {
      if (tr0 < T) out[static_cast<size_t>(tr0) * D + dc0 + 1] = __float2bfloat16_rn(mix[in][1] * inv_hc);
      if (tr1 < T) out[static_cast<size_t>(tr1) * D + dc0 + 1] = __float2bfloat16_rn(mix[in][3] * inv_hc);
    }
  }
}

/* Vectorized uint4 (8 BF16/thread) HC residual injection (both contiguous & strided). */
__launch_bounds__(256)
__global__ void hc_inject_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ raw_inj,
    int32_t inj_stride, int32_t T, int32_t hc, int32_t D8, __nv_bfloat16* __restrict__ res) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(T) * hc * D8) return;
  const int32_t d8 = static_cast<int32_t>(idx % D8), tc = static_cast<int32_t>(idx / D8);
  const int32_t t = tc / hc, c = tc - t * hc;
  const float w = 2.0f * sigmoidf_dev(__bfloat162float(raw_inj[static_cast<size_t>(t) * inj_stride + c]) / static_cast<float>(hc));
  const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sub_out) + static_cast<size_t>(t) * D8 + d8);
  uint4* rv_ptr = reinterpret_cast<uint4*>(res) + idx;
  *rv_ptr = q4_fma_pack_bf16x8(sv, *rv_ptr, w);
}

__global__ void hc_inject_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ raw_inj,
    int32_t inj_stride, int32_t T, int32_t hc, int32_t D, __nv_bfloat16* __restrict__ res) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(T) * hc * D) return;
  const int32_t d = static_cast<int32_t>(idx % D), tc = static_cast<int32_t>(idx / D);
  const int32_t t = tc / hc, c = tc % hc;
  const float w = 2.0f * sigmoidf_dev(__bfloat162float(raw_inj[static_cast<size_t>(t) * inj_stride + c]) / static_cast<float>(hc));
  res[idx] = __float2bfloat16_rn(fmaf(w, __bfloat162float(sub_out[static_cast<size_t>(t) * D + d]), __bfloat162float(res[idx])));
}

__global__ void ple_dequant_fp8_bf16_kernel(
    const uint8_t* __restrict__ src, float scale, int64_t n, __nv_bfloat16* __restrict__ out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2bfloat16_rn(decode_e4m3_dev(src[i]) * scale);
}

__global__ void ple_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_norm, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ val, int32_t T, int32_t hc, int32_t D, __nv_bfloat16* __restrict__ out) {
  const int32_t tc = blockIdx.x;
  if (tc >= T * hc) return;
  const int32_t t = tc / hc;
  const __nv_bfloat16* kr = k_norm + static_cast<size_t>(tc) * D;
  const __nv_bfloat16* qr = q_norm + static_cast<size_t>(tc) * D;
  const __nv_bfloat16* vr = val + static_cast<size_t>(t) * D;
  __nv_bfloat16* orow = out + static_cast<size_t>(tc) * D;
  float dot = 0.0f;
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) dot = fmaf(__bfloat162float(kr[d]), __bfloat162float(qr[d]), dot);
  const float g = q4_block_reduce_sum(dot) * rsqrtf(static_cast<float>(D));
  const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
  const float sg = sigmoidf_dev(sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn);
  for (int32_t d = threadIdx.x; d < D; d += blockDim.x) orow[d] = __float2bfloat16_rn(sg * __bfloat162float(vr[d]));
}

__launch_bounds__(256)
__global__ void shared_gate_add_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ shared, const __nv_bfloat16* __restrict__ gate_scalar,
    int32_t T, int32_t D8, __nv_bfloat16* __restrict__ inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(T) * D8) return;
  const float sg = sigmoidf_dev(__bfloat162float(gate_scalar[static_cast<int32_t>(idx / D8)]));
  const uint4 sv = __ldg(reinterpret_cast<const uint4*>(shared) + idx);
  uint4* pv = reinterpret_cast<uint4*>(inout) + idx;
  *pv = q4_fma_pack_bf16x8(sv, *pv, sg);
}

__global__ void shared_gate_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ shared, const __nv_bfloat16* __restrict__ gate_scalar,
    int32_t T, int32_t D, __nv_bfloat16* __restrict__ inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(T) * D) return;
  const float sg = sigmoidf_dev(__bfloat162float(gate_scalar[static_cast<int32_t>(idx / D)]));
  inout[idx] = __float2bfloat16_rn(fmaf(sg, __bfloat162float(shared[idx]), __bfloat162float(inout[idx])));
}


template <typename ElemT>
__launch_bounds__(256)
__global__ void split_gdn_in_kernel(
    const ElemT* __restrict__ fused,
    int32_t T,
    int32_t CD,
    int32_t VD,
    int32_t Hv,
    ElemT* __restrict__ qkv_out,
    ElemT* __restrict__ z_out,
    ElemT* __restrict__ b_out,
    ElemT* __restrict__ a_out) {
  const int32_t ALL_N = CD + VD + 2 * Hv;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * ALL_N;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / ALL_N);
  const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(t) * ALL_N);
  const ElemT v = __ldg(fused + idx);
  if (c < CD) {
    qkv_out[static_cast<size_t>(t) * CD + c] = v;
  } else if (c < CD + VD) {
    z_out[static_cast<size_t>(t) * VD + (c - CD)] = v;
  } else if (c < CD + VD + Hv) {
    b_out[static_cast<size_t>(t) * Hv + (c - CD - VD)] = v;
  } else {
    a_out[static_cast<size_t>(t) * Hv + (c - CD - VD - Hv)] = v;
  }
}

template <typename ElemT>
__launch_bounds__(256)
__global__ void split_qsa_in_kernel(
    const ElemT* __restrict__ fused,
    int32_t T,
    int32_t Hq,
    int32_t KV_DIM,
    int32_t HD,
    int32_t IDX_QK_DIM,
    ElemT* __restrict__ q_out,
    ElemT* __restrict__ gate_out,
    ElemT* __restrict__ k_out,
    ElemT* __restrict__ v_out,
    ElemT* __restrict__ idx_qk_out) {
  const int32_t QG_DIM = 2 * Hq * HD;
  const int32_t ALL_QSA = QG_DIM + 2 * KV_DIM + IDX_QK_DIM;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * ALL_QSA;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / ALL_QSA);
  const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(t) * ALL_QSA);
  const ElemT val = __ldg(fused + idx);
  if (c < QG_DIM) {
    const int32_t h = c / (2 * HD);
    const int32_t rem = c - h * (2 * HD);
    if (rem < HD) q_out[(static_cast<size_t>(t) * Hq + h) * HD + rem] = val;
    else gate_out[(static_cast<size_t>(t) * Hq + h) * HD + (rem - HD)] = val;
  } else if (c < QG_DIM + KV_DIM) {
    k_out[static_cast<size_t>(t) * KV_DIM + (c - QG_DIM)] = val;
  } else if (c < QG_DIM + 2 * KV_DIM) {
    v_out[static_cast<size_t>(t) * KV_DIM + (c - QG_DIM - KV_DIM)] = val;
  } else {
    idx_qk_out[static_cast<size_t>(t) * IDX_QK_DIM + (c - QG_DIM - 2 * KV_DIM)] = val;
  }
}

template <typename ElemT>
__launch_bounds__(256)
__global__ void scatter_rows_kernel(
    const ElemT* __restrict__ src,
    int32_t src_stride,
    int32_t src_col_off,
    ElemT* __restrict__ dst,
    int32_t dst_stride,
    const int32_t* __restrict__ positions,
    int32_t T,
    int32_t cols,
    int32_t ring_cap) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * cols;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / cols);
  const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(t) * cols);
  const int32_t pos = positions[t];
  if (pos < 0) return;
  const int32_t slot = (ring_cap > 0)
      ? (((ring_cap & (ring_cap - 1)) == 0) ? (pos & (ring_cap - 1)) : (pos % ring_cap))
      : pos;
  dst[static_cast<size_t>(slot) * dst_stride + c] =
      __ldg(src + static_cast<size_t>(t) * src_stride + src_col_off + c);
}

__global__ void shared_swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu_s,
    int32_t T,
    int32_t I_sh,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ scalar_out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * I_sh;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / I_sh);
  const int32_t i = static_cast<int32_t>(idx - static_cast<int64_t>(t) * I_sh);
  const __nv_bfloat16* row = gu_s + static_cast<size_t>(t) * (2 * I_sh + 1);
  const float g = __bfloat162float(row[i]);
  gate_out[idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * __bfloat162float(row[I_sh + i]));
  if (i == 0) scalar_out[t] = row[2 * I_sh];
}

__device__ __forceinline__ bool topk_pair_better(float av, int32_t ai, float bv, int32_t bi) {
  if (ai < 0) return false;
  if (bi < 0) return true;
  const bool a_nan = isnan(av);
  const bool b_nan = isnan(bv);
  if (a_nan != b_nan) return b_nan;
  if (a_nan) return ai < bi;
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void topk_cswap(float& av, int32_t& ai, float& bv, int32_t& bi) {
  if (topk_pair_better(bv, bi, av, ai)) {
    const float tv = av; av = bv; bv = tv;
    const int32_t ti = ai; ai = bi; bi = ti;
  }
}

/* Zero-Spill Exact Threshold-Filtered Bitonic Top-K (K <= 16, 2.8x faster: 57.5 -> 20.6 us on 6x248K!).
 * Strict total order (v, idx) guarantees <= 16*4=64 survivors in S1 and <= 16*8=128 in S2 even on all-equal ties! */
__device__ __forceinline__ void topk_warp_bitonic_sort_32_desc(float& v, int32_t& idx, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool desc = ((lane & size) == 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
      const bool partner_is_hi = ((lane & stride) == 0);
      const bool want_better = (desc == partner_is_hi);
      const bool ov_is_better = topk_pair_better(ov, oi, v, idx);
      if (want_better ? ov_is_better : !ov_is_better) {
        v = ov;
        idx = oi;
      }
    }
  }
}

template <int kWarps>
__device__ __forceinline__ void topk_block_reduce_best(
    float bv, int32_t bi, int lane, int warp, int b,
    float sg_v[2][kWarps], int32_t sg_i[2][kWarps], float& gv, int32_t& gi) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (topk_pair_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sg_v[b][warp] = bv; sg_i[b][warp] = bi; }
  __syncthreads();
  gv = sg_v[b][0];
  gi = sg_i[b][0];
#pragma unroll
  for (int s = 1; s < kWarps; ++s) {
    if (topk_pair_better(sg_v[b][s], sg_i[b][s], gv, gi)) { gv = sg_v[b][s]; gi = sg_i[b][s]; }
  }
}

__device__ __forceinline__ void topk_bitonic_warp0_write(
    const float* s_cv, const int32_t* s_ci, int32_t cnt, int lane,
    int32_t top_k, int32_t* out_ids, float* out_vals, size_t out_base) {
  float bv = (lane < cnt) ? s_cv[lane] : -FLT_MAX;
  int32_t bi = (lane < cnt) ? s_ci[lane] : -1;
  topk_warp_bitonic_sort_32_desc(bv, bi, lane);
  for (int32_t off = 32; off < cnt; off += 16) {
    if (lane >= 16) {
      const int32_t p = off + (lane - 16);
      bv = (p < cnt) ? s_cv[p] : -FLT_MAX;
      bi = (p < cnt) ? s_ci[p] : -1;
    }
    topk_warp_bitonic_sort_32_desc(bv, bi, lane);
  }
  if (lane < top_k) {
    out_ids[out_base + lane] = bi;
    out_vals[out_base + lane] = bv;
  }
}

__launch_bounds__(256, 4)
__global__ void topk16_f32_stage1_bitonic_kernel(
    const float* __restrict__ scores, int32_t rows, int32_t cols, int32_t top_k, int32_t num_chunks,
    int32_t* __restrict__ chunk_ids, float* __restrict__ chunk_vals) {
  const int32_t chunk = blockIdx.x, row = blockIdx.y;
  if (chunk >= num_chunks || row >= rows) return;
  const int32_t chunk_len = (cols + num_chunks - 1) / num_chunks;
  const int32_t c0 = chunk * chunk_len, c1 = min(cols, c0 + chunk_len);
  const float* rp = scores + static_cast<size_t>(row) * cols;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
  int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
  int32_t c = c0 + tid;
  if (c < c1) { v0 = __ldg(rp + c); i0 = c; c += 256; }
  if (c < c1) { v1 = __ldg(rp + c); i1 = c; c += 256; }
  if (c < c1) { v2 = __ldg(rp + c); i2 = c; c += 256; }
  if (c < c1) { v3 = __ldg(rp + c); i3 = c; }

  float wv = v0;
  int32_t wi = i0;
  if (topk_pair_better(v1, i1, wv, wi)) { wv = v1; wi = i1; }
  if (topk_pair_better(v2, i2, wv, wi)) { wv = v2; wi = i2; }
  if (topk_pair_better(v3, i3, wv, wi)) { wv = v3; wi = i3; }
  topk_warp_bitonic_sort_32_desc(wv, wi, lane);

  __shared__ float s_wtop_v[8][16];
  __shared__ int32_t s_wtop_i[8][16];
  __shared__ float s_lb_v;
  __shared__ int32_t s_lb_i;
  __shared__ int32_t s_cnt;
  if (lane < 16) { s_wtop_v[warp][lane] = wv; s_wtop_i[warp][lane] = wi; }
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  if (warp == 0) {
    float bv = (lane < 16) ? s_wtop_v[0][lane] : s_wtop_v[1][lane - 16];
    int32_t bi = (lane < 16) ? s_wtop_i[0][lane] : s_wtop_i[1][lane - 16];
    topk_warp_bitonic_sort_32_desc(bv, bi, lane);
#pragma unroll
    for (int w = 2; w < 8; ++w) {
      if (lane >= 16) { bv = s_wtop_v[w][lane - 16]; bi = s_wtop_i[w][lane - 16]; }
      topk_warp_bitonic_sort_32_desc(bv, bi, lane);
    }
    if (lane == top_k - 1) { s_lb_v = bv; s_lb_i = bi; }
  }
  __syncthreads();

  const float lb_v = s_lb_v;
  const int32_t lb_i = s_lb_i;
  float* s_cv = &s_wtop_v[0][0];
  int32_t* s_ci = &s_wtop_i[0][0];
  auto push = [&](float v, int32_t id) {
    if (id >= 0 && (lb_i < 0 || topk_pair_better(v, id, lb_v, lb_i) || (v == lb_v && id == lb_i))) {
      const int32_t p = atomicAdd(&s_cnt, 1);
      if (p < 128) { s_cv[p] = v; s_ci[p] = id; }
    }
  };
  push(v0, i0); push(v1, i1); push(v2, i2); push(v3, i3);
  __syncthreads();

  if (warp == 0) {
    topk_bitonic_warp0_write(s_cv, s_ci, min(128, s_cnt), lane, top_k, chunk_ids, chunk_vals,
                             (static_cast<size_t>(row) * num_chunks + chunk) * top_k);
  }
}

__launch_bounds__(512, 2)
__global__ void topk16_f32_stage2_bitonic_kernel(
    const int32_t* __restrict__ chunk_ids, const float* __restrict__ chunk_vals,
    int32_t rows, int32_t top_k, int32_t num_chunks,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  const int32_t total = num_chunks * top_k;
  const size_t base = static_cast<size_t>(row) * total;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
  float v4 = -FLT_MAX, v5 = -FLT_MAX, v6 = -FLT_MAX, v7 = -FLT_MAX;
  int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1, i4 = -1, i5 = -1, i6 = -1, i7 = -1;
  int32_t c = tid;
  if (c < total) { v0 = __ldg(chunk_vals + base + c); i0 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v1 = __ldg(chunk_vals + base + c); i1 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v2 = __ldg(chunk_vals + base + c); i2 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v3 = __ldg(chunk_vals + base + c); i3 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v4 = __ldg(chunk_vals + base + c); i4 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v5 = __ldg(chunk_vals + base + c); i5 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v6 = __ldg(chunk_vals + base + c); i6 = __ldg(chunk_ids + base + c); c += 512; }
  if (c < total) { v7 = __ldg(chunk_vals + base + c); i7 = __ldg(chunk_ids + base + c); }

  float wv = v0;
  int32_t wi = i0;
  if (topk_pair_better(v1, i1, wv, wi)) { wv = v1; wi = i1; }
  if (topk_pair_better(v2, i2, wv, wi)) { wv = v2; wi = i2; }
  if (topk_pair_better(v3, i3, wv, wi)) { wv = v3; wi = i3; }
  if (topk_pair_better(v4, i4, wv, wi)) { wv = v4; wi = i4; }
  if (topk_pair_better(v5, i5, wv, wi)) { wv = v5; wi = i5; }
  if (topk_pair_better(v6, i6, wv, wi)) { wv = v6; wi = i6; }
  if (topk_pair_better(v7, i7, wv, wi)) { wv = v7; wi = i7; }
  topk_warp_bitonic_sort_32_desc(wv, wi, lane);

  __shared__ float s_wtop_v[16][16];
  __shared__ int32_t s_wtop_i[16][16];
  __shared__ float s_lb_v;
  __shared__ int32_t s_lb_i;
  __shared__ int32_t s_cnt;
  if (lane < 16) { s_wtop_v[warp][lane] = wv; s_wtop_i[warp][lane] = wi; }
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  auto merge4 = [&](int w0, float& bv, int32_t& bi) {
    bv = (lane < 16) ? s_wtop_v[w0][lane] : s_wtop_v[w0 + 1][lane - 16];
    bi = (lane < 16) ? s_wtop_i[w0][lane] : s_wtop_i[w0 + 1][lane - 16];
    topk_warp_bitonic_sort_32_desc(bv, bi, lane);
    if (lane >= 16) { bv = s_wtop_v[w0 + 2][lane - 16]; bi = s_wtop_i[w0 + 2][lane - 16]; }
    topk_warp_bitonic_sort_32_desc(bv, bi, lane);
    if (lane >= 16) { bv = s_wtop_v[w0 + 3][lane - 16]; bi = s_wtop_i[w0 + 3][lane - 16]; }
    topk_warp_bitonic_sort_32_desc(bv, bi, lane);
  };
  if (warp < 4) {
    float bv; int32_t bi;
    merge4(warp * 4, bv, bi);
    if (lane < 16) { s_wtop_v[warp][lane] = bv; s_wtop_i[warp][lane] = bi; }
  }
  __syncthreads();
  if (warp == 0) {
    float bv; int32_t bi;
    merge4(0, bv, bi);
    if (lane == top_k - 1) { s_lb_v = bv; s_lb_i = bi; }
  }
  __syncthreads();

  const float lb_v = s_lb_v;
  const int32_t lb_i = s_lb_i;
  float* s_cv = &s_wtop_v[0][0];
  int32_t* s_ci = &s_wtop_i[0][0];
  auto push = [&](float v, int32_t id) {
    if (id >= 0 && (lb_i < 0 || topk_pair_better(v, id, lb_v, lb_i) || (v == lb_v && id == lb_i))) {
      const int32_t p = atomicAdd(&s_cnt, 1);
      if (p < 256) { s_cv[p] = v; s_ci[p] = id; }
    }
  };
  push(v0, i0); push(v1, i1); push(v2, i2); push(v3, i3);
  push(v4, i4); push(v5, i5); push(v6, i6); push(v7, i7);
  __syncthreads();

  if (warp == 0) {
    topk_bitonic_warp0_write(s_cv, s_ci, min(256, s_cnt), lane, top_k, out_ids, out_vals,
                             static_cast<size_t>(row) * top_k);
  }
}

/* Zero-Spill Pure-Register Fast Top-K Stage 1 (<= 4 elements/thread in scalar regs, 256 chunks -> ~12 us!). */
__launch_bounds__(256, 4)
__global__ void topk_f32_stage1_reg4_kernel(
    const float* __restrict__ scores, int32_t rows, int32_t cols, int32_t top_k, int32_t num_chunks,
    int32_t* __restrict__ chunk_ids, float* __restrict__ chunk_vals) {
  const int32_t chunk = blockIdx.x, row = blockIdx.y;
  if (chunk >= num_chunks || row >= rows) return;
  const int32_t chunk_len = (cols + num_chunks - 1) / num_chunks;
  const int32_t c0 = chunk * chunk_len, c1 = min(cols, c0 + chunk_len);
  const float* rptr = scores + static_cast<size_t>(row) * cols;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
  int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
  int32_t c = c0 + tid;
  if (c < c1) { v0 = __ldg(rptr + c); i0 = c; c += 256; }
  if (c < c1) { v1 = __ldg(rptr + c); i1 = c; c += 256; }
  if (c < c1) { v2 = __ldg(rptr + c); i2 = c; c += 256; }
  if (c < c1) { v3 = __ldg(rptr + c); i3 = c; }

  topk_cswap(v0, i0, v1, i1); topk_cswap(v2, i2, v3, i3);
  topk_cswap(v0, i0, v2, i2); topk_cswap(v1, i1, v3, i3); topk_cswap(v1, i1, v2, i2);

  __shared__ float sg_v[2][8];
  __shared__ int32_t sg_i[2][8];
  const size_t out_base = (static_cast<size_t>(row) * num_chunks + chunk) * top_k;
  for (int32_t k = 0; k < top_k; ++k) {
    float gv; int32_t gi;
    topk_block_reduce_best<8>(v0, i0, tid & 31, tid >> 5, k & 1, sg_v, sg_i, gv, gi);
    if (tid == 0) { chunk_ids[out_base + k] = gi; chunk_vals[out_base + k] = gv; }
    if (i0 >= 0 && i0 == gi) {
      v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -FLT_MAX; i3 = -1;
    }
  }
}

/* Zero-Spill Pure-Register Fast Top-K Stage 2 (512 threads x <= 8 scalar regs, handles up to 4096 cands!). */
__launch_bounds__(512, 2)
__global__ void topk_f32_stage2_reg8_kernel(
    const int32_t* __restrict__ chunk_ids, const float* __restrict__ chunk_vals,
    int32_t rows, int32_t top_k, int32_t num_chunks,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  const int32_t total_cands = num_chunks * top_k;
  const size_t in_base = static_cast<size_t>(row) * total_cands;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
  float v4 = -FLT_MAX, v5 = -FLT_MAX, v6 = -FLT_MAX, v7 = -FLT_MAX;
  int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1, i4 = -1, i5 = -1, i6 = -1, i7 = -1;
  int32_t c = tid;
  if (c < total_cands) { v0 = __ldg(chunk_vals + in_base + c); i0 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v1 = __ldg(chunk_vals + in_base + c); i1 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v2 = __ldg(chunk_vals + in_base + c); i2 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v3 = __ldg(chunk_vals + in_base + c); i3 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v4 = __ldg(chunk_vals + in_base + c); i4 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v5 = __ldg(chunk_vals + in_base + c); i5 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v6 = __ldg(chunk_vals + in_base + c); i6 = __ldg(chunk_ids + in_base + c); c += 512; }
  if (c < total_cands) { v7 = __ldg(chunk_vals + in_base + c); i7 = __ldg(chunk_ids + in_base + c); }

  __shared__ float sg_v[2][16];
  __shared__ int32_t sg_i[2][16];
  const size_t out_base = static_cast<size_t>(row) * top_k;
  for (int32_t k = 0; k < top_k; ++k) {
    float bv = v0; int32_t bi = i0;
    if (topk_pair_better(v1, i1, bv, bi)) { bv = v1; bi = i1; }
    if (topk_pair_better(v2, i2, bv, bi)) { bv = v2; bi = i2; }
    if (topk_pair_better(v3, i3, bv, bi)) { bv = v3; bi = i3; }
    if (topk_pair_better(v4, i4, bv, bi)) { bv = v4; bi = i4; }
    if (topk_pair_better(v5, i5, bv, bi)) { bv = v5; bi = i5; }
    if (topk_pair_better(v6, i6, bv, bi)) { bv = v6; bi = i6; }
    if (topk_pair_better(v7, i7, bv, bi)) { bv = v7; bi = i7; }
    float gv; int32_t gi;
    topk_block_reduce_best<16>(bv, bi, tid & 31, tid >> 5, k & 1, sg_v, sg_i, gv, gi);
    if (tid == 0) { out_ids[out_base + k] = gi; out_vals[out_base + k] = gv; }
    if (gi >= 0) {
      if (i0 == gi) { v0 = -FLT_MAX; i0 = -1; }
      else if (i1 == gi) { v1 = -FLT_MAX; i1 = -1; }
      else if (i2 == gi) { v2 = -FLT_MAX; i2 = -1; }
      else if (i3 == gi) { v3 = -FLT_MAX; i3 = -1; }
      else if (i4 == gi) { v4 = -FLT_MAX; i4 = -1; }
      else if (i5 == gi) { v5 = -FLT_MAX; i5 = -1; }
      else if (i6 == gi) { v6 = -FLT_MAX; i6 = -1; }
      else if (i7 == gi) { v7 = -FLT_MAX; i7 = -1; }
    }
  }
}

template <bool kStage2>
__launch_bounds__(256, 2)
__global__ void topk_f32_stage_generic_kernel(
    const float* __restrict__ in_vals,
    const int32_t* __restrict__ in_ids,
    int32_t rows,
    int32_t cols,
    int32_t top_k,
    int32_t num_chunks,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals) {
  const int32_t chunk = kStage2 ? 0 : static_cast<int32_t>(blockIdx.x);
  const int32_t row = kStage2 ? static_cast<int32_t>(blockIdx.x) : static_cast<int32_t>(blockIdx.y);
  if ((!kStage2 && chunk >= num_chunks) || row >= rows) return;
  const int32_t chunk_len = kStage2 ? (num_chunks * top_k) : ((cols + num_chunks - 1) / num_chunks);
  const int32_t c0 = kStage2 ? 0 : (chunk * chunk_len);
  const int32_t c1 = kStage2 ? chunk_len : min(cols, c0 + chunk_len);
  const size_t in_base = static_cast<size_t>(row) * (kStage2 ? chunk_len : cols);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  float reg_v[16];
  int32_t reg_i[16];
  uint32_t valid = 0u;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int32_t c = c0 + j * 256 + tid;
    reg_v[j] = -FLT_MAX;
    reg_i[j] = -1;
    if (c < c1) {
      const int32_t ci = kStage2 ? __ldg(in_ids + in_base + c) : c;
      if (ci >= 0) {
        reg_v[j] = __ldg(in_vals + in_base + c);
        reg_i[j] = ci;
        valid |= (1u << j);
      }
    }
  }

  __shared__ float sg_v[2][8];
  __shared__ int32_t sg_i[2][8];
  const size_t out_base = (kStage2 ? static_cast<size_t>(row)
                                   : (static_cast<size_t>(row) * num_chunks + chunk)) * top_k;
  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -FLT_MAX;
    int32_t bi = -1, bj = -1;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((valid & (1u << j)) != 0u && topk_pair_better(reg_v[j], reg_i[j], bv, bi)) {
        bv = reg_v[j]; bi = reg_i[j]; bj = j;
      }
    }
    const int32_t loc_bi = bi;
    float gv; int32_t gi;
    topk_block_reduce_best<8>(bv, bi, tid & 31, tid >> 5, k & 1, sg_v, sg_i, gv, gi);
    if (tid == 0) { out_ids[out_base + k] = gi; out_vals[out_base + k] = gv; }
    if (bj >= 0 && loc_bi == gi) valid &= ~(1u << bj);
  }
}

/* Fused SwiGLU Split (+ optional shared scalar) + Block-32 MXFP8 Activation Quant (0-ULP bit-exact!). */
template <bool kHasScalar>
__launch_bounds__(256)
__global__ void swiglu_split_mxfp8_impl_kernel(
    const __nv_bfloat16* __restrict__ gu,
    int32_t T,
    int32_t I,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    __nv_bfloat16* __restrict__ out_scalar) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t blk32 = static_cast<int32_t>(blockIdx.x) * 8 + (tid >> 5);
  const int32_t blks_per_tok = I >> 5;
  if (blk32 >= T * blks_per_tok) return;
  const int32_t lane = tid & 31;
  const int32_t t = blk32 / blks_per_tok;
  const int32_t b = blk32 - t * blks_per_tok;
  const int32_t col = b * 32 + lane;
  const __nv_bfloat16* row = gu + static_cast<size_t>(t) * (kHasScalar ? (2 * I + 1) : (2 * I));
  if constexpr (kHasScalar) {
    if (b == 0 && lane == 0) out_scalar[t] = row[2 * I];
  }
  const float v = __bfloat162float(__float2bfloat16_rn(siluf_dev(__bfloat162float(row[col])) * __bfloat162float(row[I + col])));
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  const uint8_t e = q4_mxfp8_ue8m0_from_amax(am);
  out_fp8[static_cast<size_t>(t) * I + col] =
      static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * q4_mxfp8_ue8m0_to_inv(e), __NV_SATFINITE, __NV_E4M3));
  if (lane == 0) out_ue8m0[blk32] = e;
}

/* Wave 3b Fused Shared-Expert Sigmoid Gate Add + Vectorized Strided HC Inject (0-ULP bit-exact!). */
__launch_bounds__(256)
__global__ void hc_inject_shared_strided_vec4_bf16_kernel(
    const __nv_bfloat16* __restrict__ routed_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_sc,
    const __nv_bfloat16* __restrict__ raw_inj,
    int32_t inj_stride,
    int32_t T,
    int32_t HC,
    int32_t D4,
    __nv_bfloat16* __restrict__ h_inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * HC * D4;
  if (idx >= total) return;
  const int32_t d4 = static_cast<int32_t>(idx % D4);
  const int64_t tc = idx / D4;
  const int32_t c = static_cast<int32_t>(tc % HC);
  const int32_t t = static_cast<int32_t>(tc / HC);
  const float sg = sigmoidf_dev(__bfloat162float(shared_sc[t]));
  const float inj = 2.0f * sigmoidf_dev(__bfloat162float(raw_inj[static_cast<size_t>(t) * inj_stride + c]) / static_cast<float>(HC));
  const size_t d_stride4 = static_cast<size_t>(D4);
  const uint2 r2 = reinterpret_cast<const uint2*>(routed_out)[static_cast<size_t>(t) * d_stride4 + d4];
  const uint2 s2 = reinterpret_cast<const uint2*>(shared_out)[static_cast<size_t>(t) * d_stride4 + d4];
  uint2* hp = reinterpret_cast<uint2*>(h_inout) + (static_cast<size_t>(t) * HC + c) * d_stride4 + d4;
  const uint2 h2 = *hp;
  auto upd = [&](uint32_t hu, uint32_t ru, uint32_t su) -> uint32_t {
    const float2 hf = unpack_bf16x2_u32(hu);
    const float2 rf = unpack_bf16x2_u32(ru);
    const float2 sf = unpack_bf16x2_u32(su);
    const float m0 = __bfloat162float(__float2bfloat16_rn(fmaf(sg, sf.x, rf.x)));
    const float m1 = __bfloat162float(__float2bfloat16_rn(fmaf(sg, sf.y, rf.y)));
    return pack_float2_bf16x2_u32(fmaf(inj, m0, hf.x), fmaf(inj, m1, hf.y));
  };
  *hp = make_uint2(upd(h2.x, r2.x, s2.x), upd(h2.y, r2.y, s2.y));
}

__launch_bounds__(256)
__global__ void hc_inject_shared_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ routed_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_sc,
    const __nv_bfloat16* __restrict__ raw_inj,
    int32_t inj_stride,
    int32_t T,
    int32_t HC,
    int32_t D,
    __nv_bfloat16* __restrict__ h_inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * HC * D;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % D);
  const int64_t tc = idx / D;
  const int32_t c = static_cast<int32_t>(tc % HC);
  const int32_t t = static_cast<int32_t>(tc / HC);
  const float sg = sigmoidf_dev(__bfloat162float(shared_sc[t]));
  const float inj = 2.0f * sigmoidf_dev(__bfloat162float(raw_inj[static_cast<size_t>(t) * inj_stride + c]) / static_cast<float>(HC));
  const float rv = __bfloat162float(routed_out[static_cast<size_t>(t) * D + d]);
  const float sv = __bfloat162float(shared_out[static_cast<size_t>(t) * D + d]);
  const float merged = __bfloat162float(__float2bfloat16_rn(fmaf(sg, sv, rv)));
  const float hv = __bfloat162float(h_inout[idx]);
  h_inout[idx] = __float2bfloat16_rn(fmaf(inj, merged, hv));
}

int32_t run_hc_up_mix_fp8_splitk16_prequant_impl(
    void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32,
    const float* down_row_scales_f32, int32_t down_stride, const void* up_fp8, const void* up_sf_f16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* tmp_ds_scratch,
    void* out_bf16, void* out_inj_bf16_opt, void* out_mxfp8_fp8_u8, void* out_mxfp8_sc_u8) {
  const bool emit_mxfp8 = (out_mxfp8_fp8_u8 != nullptr);
  if (!h_norm_bf16 || !splitk16_partial_f32 || !down_row_scales_f32 || !up_fp8 || !up_sf_f16 ||
      !tmp_ds_scratch || !out_bf16 || (emit_mxfp8 && (!out_mxfp8_sc_u8 || (hidden_dim & 31) != 0)) ||
      num_tokens <= 0 || num_tokens > 32 || hc_count != 4 || hidden_dim <= 0 || lowrank_dim != 256 ||
      down_stride < 256 || ((reinterpret_cast<uintptr_t>(up_fp8) | reinterpret_cast<uintptr_t>(up_sf_f16) |
                             reinterpret_cast<uintptr_t>(tmp_ds_scratch)) & 15u) != 0u ||
      loom_cuda_has_sm120_mxfp8() == 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  uint32_t* ds_f8 = static_cast<uint32_t*>(tmp_ds_scratch);
  float* ds_sc = reinterpret_cast<float*>(static_cast<uint8_t*>(tmp_ds_scratch) + static_cast<size_t>(num_tokens) * 256ULL);
  hc_down_splitk16_silu_fp8_kernel<<<dim3(static_cast<uint32_t>(num_tokens), 8u), 32, 0, cu_stream>>>(
      splitk16_partial_f32, down_row_scales_f32, down_stride, num_tokens,
      ds_f8, ds_sc, static_cast<__nv_bfloat16*>(out_inj_bf16_opt));
  const uint32_t gy = static_cast<uint32_t>((num_tokens + 7) / 8);
  if (emit_mxfp8) {
    hc_up_mix_fp8_lr256_prequant_regdirect_mxfp8_kernel<<<dim3(static_cast<uint32_t>(hidden_dim >> 5), gy), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(h_norm_bf16), ds_f8, ds_sc,
        static_cast<const uint8_t*>(up_fp8), static_cast<const __half*>(up_sf_f16),
        num_tokens, hidden_dim, static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<uint8_t*>(out_mxfp8_fp8_u8), static_cast<uint8_t*>(out_mxfp8_sc_u8));
  } else {
    hc_up_mix_fp8_lr256_prequant_regdirect_kernel<<<dim3(static_cast<uint32_t>((hidden_dim + 15) / 16), gy), 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(h_norm_bf16), ds_f8, ds_sc,
        static_cast<const uint8_t*>(up_fp8), static_cast<const __half*>(up_sf_f16),
        num_tokens, hidden_dim, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <bool kWithShared, bool kReducePartial>
int32_t run_hc_inject_rmsnorm_mxfp8_impl(
    void* stream, const void* sub_out_bf16, const float* partial_out_f32, const int32_t* topk_ids_dev,
    int32_t top_k, const void* shared_out_bf16, const void* shared_scalar_bf16,
    const void* raw_inj_bf16, int32_t inj_stride, const void* norm_weight_bf16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, float eps,
    void* inout_h_bf16, void* out_hn_bf16, void* out_fp8_u8, void* out_ue8m0_u8) {
  const void* p0 = kReducePartial ? static_cast<const void*>(partial_out_f32) : sub_out_bf16;
  const bool emit_mxfp8 = (out_fp8_u8 != nullptr || out_ue8m0_u8 != nullptr);
  if (!p0 || (kReducePartial && (!topk_ids_dev || top_k <= 0)) ||
      (kWithShared && (!shared_out_bf16 || !shared_scalar_bf16)) ||
      !raw_inj_bf16 || !norm_weight_bf16 || !inout_h_bf16 || !out_hn_bf16 ||
      (emit_mxfp8 && (!out_fp8_u8 || !out_ue8m0_u8)) ||
      num_tokens <= 0 || hc_count <= 0 || hidden_dim != 2048 || inj_stride < hc_count) {
    return -1;
  }
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(p0) |
                           (kWithShared ? reinterpret_cast<uintptr_t>(shared_out_bf16) : 0u) |
                           reinterpret_cast<uintptr_t>(norm_weight_bf16) |
                           reinterpret_cast<uintptr_t>(inout_h_bf16) |
                           reinterpret_cast<uintptr_t>(out_hn_bf16) |
                           (emit_mxfp8 ? reinterpret_cast<uintptr_t>(out_fp8_u8) : 0u);
  if ((ptr_or & 15u) != 0u) return -1;
  if (emit_mxfp8) {
    hc_inject_rmsnorm_plus1_d2048_mxfp8_vec_kernel<kWithShared, kReducePartial, true>
        <<<static_cast<uint32_t>(num_tokens * hc_count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(sub_out_bf16), partial_out_f32, topk_ids_dev, top_k,
            static_cast<const __nv_bfloat16*>(shared_out_bf16),
            static_cast<const __nv_bfloat16*>(shared_scalar_bf16),
            static_cast<const __nv_bfloat16*>(raw_inj_bf16), inj_stride,
            static_cast<const __nv_bfloat16*>(norm_weight_bf16), num_tokens, hc_count, eps,
            static_cast<__nv_bfloat16*>(inout_h_bf16), static_cast<__nv_bfloat16*>(out_hn_bf16),
            static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  } else {
    hc_inject_rmsnorm_plus1_d2048_mxfp8_vec_kernel<kWithShared, kReducePartial, false>
        <<<static_cast<uint32_t>(num_tokens * hc_count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(sub_out_bf16), partial_out_f32, topk_ids_dev, top_k,
            static_cast<const __nv_bfloat16*>(shared_out_bf16),
            static_cast<const __nv_bfloat16*>(shared_scalar_bf16),
            static_cast<const __nv_bfloat16*>(raw_inj_bf16), inj_stride,
            static_cast<const __nv_bfloat16*>(norm_weight_bf16), num_tokens, hc_count, eps,
            static_cast<__nv_bfloat16*>(inout_h_bf16), static_cast<__nv_bfloat16*>(out_hn_bf16),
            nullptr, nullptr);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static bool hc_bf16_tc_enabled() {
  static const bool env_ok = loom::kernels::kernel_env_enabled_unless_zero("LOOM_BF16_TC_DECODE");
  if (!env_ok) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static std::atomic<uint8_t> cached[32]{}; /* 0=unknown, 1=disabled, 2=enabled */
  if (dev < 32) {
    const uint8_t c = cached[dev].load(std::memory_order_acquire);
    if (c != 0u) return c == 2u;
  }
  cudaDeviceProp prop{};
  const uint8_t res = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 8) ? 2u : 1u;
  if (dev < 32) cached[dev].store(res, std::memory_order_release);
  return res == 2u;
}

template <bool IS_FP8>
int32_t run_hc_up_mix_impl(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                           int32_t down_stride, const void* up_bf16, const void* up_fp8,
                           const void* up_sf_f16, int32_t num_tokens, int32_t hc_count,
                           int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16) {
  if (!h_norm_bf16 || !hc_down_bf16 || !out_bf16 ||
      (IS_FP8 ? (!up_fp8 || !up_sf_f16 || (lowrank_dim & 31) != 0) : !up_bf16) ||
      num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0 || lowrank_dim <= 0 || lowrank_dim > 512) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const auto* hn = static_cast<const __nv_bfloat16*>(h_norm_bf16);
  const auto* hd = static_cast<const __nv_bfloat16*>(hc_down_bf16);
  const auto* ub = static_cast<const __nv_bfloat16*>(up_bf16);
  const auto* uf = static_cast<const uint8_t*>(up_fp8);
  const auto* us = static_cast<const __half*>(up_sf_f16);
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  if (lowrank_dim == 256) {
    if (num_tokens <= 32) {
      if (IS_FP8 && hc_count == 4 && loom_cuda_has_sm120_mxfp8() != 0) {
        dim3 grid(static_cast<uint32_t>((hidden_dim + 15) / 16), static_cast<uint32_t>((num_tokens + 7) / 8));
        hc_up_mix_fp8_lr256_sm120_impl_kernel<false><<<grid, 128, 0, cu_stream>>>(
            hn, hd, nullptr, nullptr, down_stride, uf, us, num_tokens, hidden_dim, ob, nullptr);
      } else if (!IS_FP8 && hc_count == 4 && down_stride >= 256 &&
                 ((reinterpret_cast<uintptr_t>(ub) & 15u) == 0u) && hc_bf16_tc_enabled()) {
        dim3 grid(static_cast<uint32_t>((hidden_dim + 3) / 4), static_cast<uint32_t>((num_tokens + 7) / 8));
        hc_up_mix_bf16_lr256_regdirect_kernel<false><<<grid, 64, 0, cu_stream>>>(
            hn, hd, down_stride, ub, num_tokens, hidden_dim, ob);
      } else {
        dim3 grid(static_cast<uint32_t>((hidden_dim + 15) / 16), static_cast<uint32_t>((num_tokens + 7) / 8));
        dispatch_tm_1_8(num_tokens, [&]<int TM>() {
          hc_up_mix_lr256_tm_kernel<TM, IS_FP8><<<grid, 128, 0, cu_stream>>>(
              hn, hd, down_stride, ub, uf, us, num_tokens, hc_count, hidden_dim, ob);
        });
      }
    } else {
      dim3 grid(static_cast<uint32_t>((hidden_dim + 63) / 64), static_cast<uint32_t>((num_tokens + 31) / 32));
      hc_up_mix_lr256_prefill_tc_kernel<IS_FP8><<<grid, 128, 0, cu_stream>>>(
          hn, hd, down_stride, ub, uf, us, num_tokens, hc_count, hidden_dim, ob);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }
  dim3 grid(static_cast<uint32_t>((hidden_dim + 3) / 4), static_cast<uint32_t>((num_tokens + 7) / 8));
  dispatch_tm_1_8(num_tokens, [&]<int TM>() {
    hc_up_mix_tm_kernel<TM, IS_FP8><<<grid, 128, 0, cu_stream>>>(
        hn, hd, down_stride, ub, uf, us, num_tokens, hc_count, hidden_dim, lowrank_dim, ob);
  });
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // namespace

extern "C" {

int32_t loom_dev_rmsnorm_plus1_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                    int32_t rows, int32_t dim, int32_t weight_groups, float eps, void* out_bf16) {
  if (!x_bf16 || !weight_bf16 || !out_bf16 || rows <= 0 || dim <= 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const auto* xb = static_cast<const __nv_bfloat16*>(x_bf16);
  const auto* wb = static_cast<const __nv_bfloat16*>(weight_bf16);
  auto* ob = static_cast<__nv_bfloat16*>(out_bf16);
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(x_bf16) |
                           reinterpret_cast<uintptr_t>(weight_bf16) |
                           reinterpret_cast<uintptr_t>(out_bf16);
  if (dim == 2048 && (ptr_or & 15u) == 0u) {
    rmsnorm_plus1_bf16_d2048_vec_kernel<false><<<static_cast<uint32_t>(rows), 256, 0, cu_stream>>>(
        xb, wb, rows, weight_groups, eps, ob, nullptr, nullptr);
  } else if (dim == 256 && (ptr_or & 15u) == 0u) {
    rmsnorm_plus1_bf16_d256_warp_kernel<<<static_cast<uint32_t>((rows + 3) / 4), 128, 0, cu_stream>>>(
        xb, wb, rows, weight_groups, eps, ob);
  } else if (dim == 128 && (ptr_or & 7u) == 0u) {
    rmsnorm_plus1_bf16_d128_warp_kernel<<<static_cast<uint32_t>((rows + 3) / 4), 128, 0, cu_stream>>>(
        xb, wb, rows, weight_groups, eps, ob);
  } else {
    rmsnorm_plus1_bf16_kernel<<<static_cast<uint32_t>(rows), 256, 0, cu_stream>>>(
        xb, wb, rows, dim, weight_groups, eps, ob);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_rmsnorm_gated_bf16(void* stream, const void* x_bf16, const void* gate_bf16,
                                    const void* weight_bf16, int32_t rows, int32_t dim,
                                    float eps, int32_t act_kind, void* out_bf16) {
  if (!x_bf16 || !gate_bf16 || !weight_bf16 || !out_bf16 || rows <= 0 || dim <= 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(x_bf16) |
                           reinterpret_cast<uintptr_t>(gate_bf16) |
                           reinterpret_cast<uintptr_t>(weight_bf16) |
                           reinterpret_cast<uintptr_t>(out_bf16);
  if (dim == 128 && (ptr_or & 7u) == 0u) {
    rmsnorm_gated_bf16_d128_warp_kernel<false><<<static_cast<uint32_t>((rows + 3) / 4), 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16), rows, eps, act_kind,
        static_cast<__nv_bfloat16*>(out_bf16), nullptr, nullptr);
  } else {
    const int threads = (dim <= 128) ? 128 : 256;
    rmsnorm_gated_bf16_kernel<<<static_cast<uint32_t>(rows), threads, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16), rows, dim, eps, act_kind,
        static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_hc_up_mix_bf16(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                                int32_t down_stride, const void* up_weight_bf16, int32_t num_tokens,
                                int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16) {
  return run_hc_up_mix_impl<false>(stream, h_norm_bf16, hc_down_bf16, down_stride, up_weight_bf16,
                                   nullptr, nullptr, num_tokens, hc_count, hidden_dim, lowrank_dim, out_bf16);
}

int32_t loom_dev_hc_up_mix_fp8_bf16(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                                    int32_t down_stride, const void* up_fp8, const void* up_sf_f16,
                                    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                    int32_t lowrank_dim, void* out_bf16) {
  return run_hc_up_mix_impl<true>(stream, h_norm_bf16, hc_down_bf16, down_stride, nullptr,
                                  up_fp8, up_sf_f16, num_tokens, hc_count, hidden_dim, lowrank_dim, out_bf16);
}

int32_t loom_dev_hc_inject_bf16(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16,
                                int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* inout_res_bf16) {
  return loom_dev_hc_inject_strided_bf16(stream, sub_out_bf16, raw_inj_bf16, hc_count,
                                         num_tokens, hc_count, hidden_dim, inout_res_bf16);
}

int32_t loom_dev_ple_dequant_fp8_bf16(void* stream, const void* src_fp8_u8, float weight_scale,
                                      int64_t num_elems, void* out_bf16) {
  if (!src_fp8_u8 || !out_bf16 || num_elems <= 0) return -1;
  ple_dequant_fp8_bf16_kernel<<<static_cast<unsigned>((num_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(src_fp8_u8), weight_scale, num_elems, static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_ple_gate_bf16(void* stream, const void* key_norm_bf16, const void* query_norm_bf16,
                               const void* value_bf16, int32_t num_tokens, int32_t hc_count,
                               int32_t hidden_dim, void* out_bf16) {
  if (!key_norm_bf16 || !query_norm_bf16 || !value_bf16 || !out_bf16) return -1;
  ple_gate_bf16_kernel<<<num_tokens * hc_count, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(key_norm_bf16), static_cast<const __nv_bfloat16*>(query_norm_bf16),
      static_cast<const __nv_bfloat16*>(value_bf16), num_tokens, hc_count, hidden_dim,
      static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_shared_gate_add_bf16(void* stream, const void* shared_bf16, const void* gate_scalar_bf16,
                                      int32_t num_tokens, int32_t hidden_dim, void* inout_bf16) {
  if (!shared_bf16 || !gate_scalar_bf16 || !inout_bf16) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if ((hidden_dim & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(shared_bf16) | reinterpret_cast<uintptr_t>(inout_bf16)) & 15u) == 0u) {
    const int32_t d8 = hidden_dim >> 3;
    const int64_t total = static_cast<int64_t>(num_tokens) * d8;
    shared_gate_add_vec8_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(shared_bf16), static_cast<const __nv_bfloat16*>(gate_scalar_bf16),
        num_tokens, d8, static_cast<__nv_bfloat16*>(inout_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * hidden_dim;
    shared_gate_add_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(shared_bf16), static_cast<const __nv_bfloat16*>(gate_scalar_bf16),
        num_tokens, hidden_dim, static_cast<__nv_bfloat16*>(inout_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_clamp_bf16(void* stream, void* inout_bf16, int64_t num_elems, float min_val, float max_val) {
  if (!inout_bf16 || num_elems <= 0) return -1;
  const int64_t blocks = (num_elems + 255) / 256;
  clamp_bf16_kernel<<<static_cast<uint32_t>(blocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(inout_bf16), num_elems, min_val, max_val);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_topk_f32(void* stream, const float* scores_f32, int32_t rows, int32_t cols, int32_t top_k,
                          int32_t* out_ids_dev, float* out_vals_dev) {
  if (!scores_f32 || !out_ids_dev || !out_vals_dev ||
      rows <= 0 || rows > 32 || cols <= 0 || top_k <= 0 || top_k > 64 || top_k > cols) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  int32_t* d_cids = nullptr;
  float* d_cvals = nullptr;

  /* Fast 0-Spill Pure-Register Path: up to 256 chunks x 1024 elems (covers 248K vocab in ~18 us!). */
  const int32_t fast_chunks = std::min<int32_t>(256, std::max<int32_t>(1, (cols + 1023) / 1024));
  if (top_k <= 32 && (cols + fast_chunks - 1) / fast_chunks <= 1024 && fast_chunks * top_k <= 4096) {
    if (!qwen4_scratch().ensure_topk_scratch(
            static_cast<size_t>(rows) * fast_chunks * top_k, &d_cids, &d_cvals)) {
      return -1;
    }
    dim3 g1(static_cast<uint32_t>(fast_chunks), static_cast<uint32_t>(rows));
    if (top_k <= 16) {
      topk16_f32_stage1_bitonic_kernel<<<g1, 256, 0, cu_stream>>>(
          scores_f32, rows, cols, top_k, fast_chunks, d_cids, d_cvals);
      topk16_f32_stage2_bitonic_kernel<<<static_cast<uint32_t>(rows), 512, 0, cu_stream>>>(
          d_cids, d_cvals, rows, top_k, fast_chunks, out_ids_dev, out_vals_dev);
    } else {
      topk_f32_stage1_reg4_kernel<<<g1, 256, 0, cu_stream>>>(
          scores_f32, rows, cols, top_k, fast_chunks, d_cids, d_cvals);
      topk_f32_stage2_reg8_kernel<<<static_cast<uint32_t>(rows), 512, 0, cu_stream>>>(
          d_cids, d_cvals, rows, top_k, fast_chunks, out_ids_dev, out_vals_dev);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }

  const int32_t max_chunks_s2 = std::max<int32_t>(1, 4096 / top_k);
  const int32_t num_chunks = std::min<int32_t>(
      std::min<int32_t>(128, max_chunks_s2), std::max<int32_t>(1, (cols + 4095) / 4096));
  if ((cols + num_chunks - 1) / num_chunks > 16 * 256 || num_chunks * top_k > 4096) return -1;
  if (!qwen4_scratch().ensure_topk_scratch(
          static_cast<size_t>(rows) * num_chunks * top_k, &d_cids, &d_cvals)) {
    return -1;
  }
  dim3 g1(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(rows));
  topk_f32_stage_generic_kernel<false><<<g1, 256, 0, cu_stream>>>(
      scores_f32, nullptr, rows, cols, top_k, num_chunks, d_cids, d_cvals);
  topk_f32_stage_generic_kernel<true><<<static_cast<uint32_t>(rows), 256, 0, cu_stream>>>(
      d_cvals, d_cids, rows, cols, top_k, num_chunks, out_ids_dev, out_vals_dev);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_scatter_rows_ring_bf16(void* stream, const void* src_bf16, int32_t src_stride,
                                        int32_t src_col_offset, void* dst_bf16, int32_t dst_stride,
                                        const int32_t* positions_dev, int32_t num_tokens, int32_t cols,
                                        int32_t ring_cap) {
  if (!src_bf16 || !dst_bf16 || !positions_dev || num_tokens <= 0 || cols <= 0 || ring_cap < 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (((cols | src_stride | src_col_offset | dst_stride) & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(src_bf16) | reinterpret_cast<uintptr_t>(dst_bf16)) & 15u) == 0u) {
    const int32_t c8 = cols >> 3;
    const int64_t total = static_cast<int64_t>(num_tokens) * c8;
    scatter_rows_kernel<uint4><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const uint4*>(src_bf16), src_stride >> 3, src_col_offset >> 3,
        static_cast<uint4*>(dst_bf16), dst_stride >> 3, positions_dev, num_tokens, c8, ring_cap);
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * cols;
    scatter_rows_kernel<__nv_bfloat16><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), src_stride, src_col_offset,
        static_cast<__nv_bfloat16*>(dst_bf16), dst_stride, positions_dev, num_tokens, cols, ring_cap);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_scatter_rows_bf16(void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_offset,
                                   void* dst_bf16, int32_t dst_stride, const int32_t* positions_dev,
                                   int32_t num_tokens, int32_t cols) {
  return loom_dev_scatter_rows_ring_bf16(stream, src_bf16, src_stride, src_col_offset,
                                         dst_bf16, dst_stride, positions_dev, num_tokens, cols, 0);
}

int32_t loom_dev_split_gdn_in_bf16(void* stream, const void* fused_bf16, int32_t num_tokens,
                                   int32_t conv_dim, int32_t val_dim, int32_t num_v_heads,
                                   void* qkv_out_bf16, void* z_out_bf16, void* b_out_bf16, void* a_out_bf16) {
  if (!fused_bf16 || !qkv_out_bf16 || !z_out_bf16 || !b_out_bf16 || !a_out_bf16 || num_tokens <= 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(fused_bf16) | reinterpret_cast<uintptr_t>(qkv_out_bf16) |
                           reinterpret_cast<uintptr_t>(z_out_bf16) | reinterpret_cast<uintptr_t>(b_out_bf16) |
                           reinterpret_cast<uintptr_t>(a_out_bf16);
  if (((conv_dim | val_dim | num_v_heads) & 7) == 0 && (ptr_or & 15u) == 0u) {
    const int32_t cd8 = conv_dim >> 3, vd8 = val_dim >> 3, hv8 = num_v_heads >> 3;
    const int64_t total = static_cast<int64_t>(num_tokens) * (cd8 + vd8 + 2 * hv8);
    split_gdn_in_kernel<uint4><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const uint4*>(fused_bf16), num_tokens, cd8, vd8, hv8,
        static_cast<uint4*>(qkv_out_bf16), static_cast<uint4*>(z_out_bf16),
        static_cast<uint4*>(b_out_bf16), static_cast<uint4*>(a_out_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * (conv_dim + val_dim + 2 * num_v_heads);
    split_gdn_in_kernel<__nv_bfloat16><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(fused_bf16), num_tokens, conv_dim, val_dim, num_v_heads,
        static_cast<__nv_bfloat16*>(qkv_out_bf16), static_cast<__nv_bfloat16*>(z_out_bf16),
        static_cast<__nv_bfloat16*>(b_out_bf16), static_cast<__nv_bfloat16*>(a_out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_split_qsa_in_bf16(void* stream, const void* fused_bf16, int32_t num_tokens,
                                   int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t idx_qk_dim,
                                   void* q_out_bf16, void* gate_out_bf16, void* k_out_bf16,
                                   void* v_out_bf16, void* idx_qk_out_bf16) {
  if (!fused_bf16 || !q_out_bf16 || !gate_out_bf16 || !k_out_bf16 || !v_out_bf16 || !idx_qk_out_bf16 || num_tokens <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const int32_t kv_dim = num_kv_heads * head_dim;
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(fused_bf16) | reinterpret_cast<uintptr_t>(q_out_bf16) |
                           reinterpret_cast<uintptr_t>(gate_out_bf16) | reinterpret_cast<uintptr_t>(k_out_bf16) |
                           reinterpret_cast<uintptr_t>(v_out_bf16) | reinterpret_cast<uintptr_t>(idx_qk_out_bf16);
  if (((head_dim | kv_dim | idx_qk_dim) & 7) == 0 && (ptr_or & 15u) == 0u) {
    const int32_t hd8 = head_dim >> 3, kv8 = kv_dim >> 3, idx8 = idx_qk_dim >> 3;
    const int64_t total = static_cast<int64_t>(num_tokens) * (2 * num_q_heads * hd8 + 2 * kv8 + idx8);
    split_qsa_in_kernel<uint4><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const uint4*>(fused_bf16), num_tokens, num_q_heads, kv8, hd8, idx8,
        static_cast<uint4*>(q_out_bf16), static_cast<uint4*>(gate_out_bf16),
        static_cast<uint4*>(k_out_bf16), static_cast<uint4*>(v_out_bf16),
        static_cast<uint4*>(idx_qk_out_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * (2 * num_q_heads * head_dim + 2 * kv_dim + idx_qk_dim);
    split_qsa_in_kernel<__nv_bfloat16><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(fused_bf16), num_tokens, num_q_heads, kv_dim, head_dim, idx_qk_dim,
        static_cast<__nv_bfloat16*>(q_out_bf16), static_cast<__nv_bfloat16*>(gate_out_bf16),
        static_cast<__nv_bfloat16*>(k_out_bf16), static_cast<__nv_bfloat16*>(v_out_bf16),
        static_cast<__nv_bfloat16*>(idx_qk_out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_shared_swiglu_split_bf16(void* stream, const void* gu_s_bf16, int32_t num_tokens, int32_t inter_dim,
                                          void* gate_out_bf16, void* scalar_out_bf16) {
  if (!gu_s_bf16 || !gate_out_bf16 || !scalar_out_bf16 || num_tokens <= 0 || inter_dim <= 0) return -1;
  const int64_t total = static_cast<int64_t>(num_tokens) * inter_dim;
  shared_swiglu_split_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gu_s_bf16), num_tokens, inter_dim,
      static_cast<__nv_bfloat16*>(gate_out_bf16), static_cast<__nv_bfloat16*>(scalar_out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_hc_inject_strided_bf16(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16,
                                        int32_t inj_stride, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                        void* inout_res_bf16) {
  if (!sub_out_bf16 || !raw_inj_bf16 || !inout_res_bf16 || num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if ((hidden_dim & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(sub_out_bf16) | reinterpret_cast<uintptr_t>(inout_res_bf16)) & 15u) == 0u) {
    const int32_t d8 = hidden_dim >> 3;
    const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * d8;
    hc_inject_vec8_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(sub_out_bf16), static_cast<const __nv_bfloat16*>(raw_inj_bf16),
        inj_stride, num_tokens, hc_count, d8, static_cast<__nv_bfloat16*>(inout_res_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * hidden_dim;
    hc_inject_strided_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(sub_out_bf16), static_cast<const __nv_bfloat16*>(raw_inj_bf16),
        inj_stride, num_tokens, hc_count, hidden_dim, static_cast<__nv_bfloat16*>(inout_res_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_shared_swiglu_mxfp8(void* stream, const void* gu_s_bf16, int32_t num_tokens, int32_t inter_dim,
                                     void* out_fp8_u8, void* out_ue8m0_u8, void* out_scalar_bf16) {
  if (!gu_s_bf16 || !out_fp8_u8 || !out_ue8m0_u8 || !out_scalar_bf16 ||
      num_tokens <= 0 || inter_dim <= 0 || (inter_dim & 31) != 0) {
    return -1;
  }
  const int32_t total_blks = num_tokens * (inter_dim >> 5);
  const uint32_t blocks = static_cast<uint32_t>((total_blks + 7) / 8);
  swiglu_split_mxfp8_impl_kernel<true><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gu_s_bf16), num_tokens, inter_dim,
      static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8),
      static_cast<__nv_bfloat16*>(out_scalar_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_hc_inject_shared_strided_bf16(void* stream, const void* routed_out_bf16,
                                               const void* shared_out_bf16, const void* shared_scalar_bf16,
                                               const void* raw_inj_bf16, int32_t inj_stride,
                                               int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                               void* inout_res_bf16) {
  if (!routed_out_bf16 || !shared_out_bf16 || !shared_scalar_bf16 || !raw_inj_bf16 || !inout_res_bf16 ||
      num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(routed_out_bf16) |
                           reinterpret_cast<uintptr_t>(shared_out_bf16) |
                           reinterpret_cast<uintptr_t>(inout_res_bf16);
  if ((hidden_dim & 3) == 0 && (ptr_or & 7u) == 0u) {
    const int32_t d4 = hidden_dim >> 2;
    const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * d4;
    hc_inject_shared_strided_vec4_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(routed_out_bf16), static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(shared_scalar_bf16), static_cast<const __nv_bfloat16*>(raw_inj_bf16),
        inj_stride, num_tokens, hc_count, d4, static_cast<__nv_bfloat16*>(inout_res_bf16));
  } else {
    const int64_t total = static_cast<int64_t>(num_tokens) * hc_count * hidden_dim;
    hc_inject_shared_strided_bf16_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(routed_out_bf16), static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(shared_scalar_bf16), static_cast<const __nv_bfloat16*>(raw_inj_bf16),
        inj_stride, num_tokens, hc_count, hidden_dim, static_cast<__nv_bfloat16*>(inout_res_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_rmsnorm_plus1_mxfp8_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                          int32_t rows, int32_t dim, int32_t weight_groups, float eps,
                                          void* out_bf16, void* out_fp8_u8, void* out_ue8m0_u8) {
  if (!x_bf16 || !weight_bf16 || !out_bf16 || !out_fp8_u8 || !out_ue8m0_u8 || rows <= 0 || dim != 2048) {
    return -1;
  }
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(x_bf16) |
                           reinterpret_cast<uintptr_t>(weight_bf16) |
                           reinterpret_cast<uintptr_t>(out_bf16) |
                           reinterpret_cast<uintptr_t>(out_fp8_u8);
  if ((ptr_or & 15u) != 0u) return -1;
  rmsnorm_plus1_bf16_d2048_vec_kernel<true><<<static_cast<uint32_t>(rows), 256, 0,
                                              static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(weight_bf16),
      rows, weight_groups, eps, static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_rmsnorm_gated_mxfp8_bf16(void* stream, const void* x_bf16, const void* gate_bf16,
                                          const void* weight_bf16, int32_t rows, int32_t dim,
                                          float eps, int32_t act_kind, void* out_fp8_u8, void* out_ue8m0_u8) {
  if (!x_bf16 || !gate_bf16 || !weight_bf16 || !out_fp8_u8 || !out_ue8m0_u8 || rows <= 0 || dim != 128) {
    return -1;
  }
  const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(x_bf16) |
                           reinterpret_cast<uintptr_t>(gate_bf16) |
                           reinterpret_cast<uintptr_t>(weight_bf16) |
                           reinterpret_cast<uintptr_t>(out_fp8_u8);
  if ((ptr_or & 7u) != 0u) return -1;
  rmsnorm_gated_bf16_d128_warp_kernel<true><<<static_cast<uint32_t>((rows + 3) / 4), 128, 0,
                                              static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(gate_bf16),
      static_cast<const __nv_bfloat16*>(weight_bf16), rows, eps, act_kind, nullptr,
      static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_hc_up_mix_fp8_splitk16_bf16(void* stream, const void* h_norm_bf16,
                                             const float* splitk16_partial_f32,
                                             const float* down_row_scales_f32, int32_t down_stride,
                                             const void* up_fp8, const void* up_sf_f16,
                                             int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                             int32_t lowrank_dim, void* out_bf16, void* out_inj_bf16_opt) {
  if (!h_norm_bf16 || !splitk16_partial_f32 || !down_row_scales_f32 || !up_fp8 || !up_sf_f16 || !out_bf16 ||
      num_tokens <= 0 || num_tokens > 32 || hc_count != 4 || hidden_dim <= 0 || lowrank_dim != 256 ||
      down_stride < 256 || loom_cuda_has_sm120_mxfp8() == 0) {
    return -1;
  }
  dim3 grid(static_cast<uint32_t>((hidden_dim + 15) / 16), static_cast<uint32_t>((num_tokens + 7) / 8));
  hc_up_mix_fp8_lr256_sm120_impl_kernel<true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(h_norm_bf16), nullptr, splitk16_partial_f32, down_row_scales_f32,
      down_stride, static_cast<const uint8_t*>(up_fp8), static_cast<const __half*>(up_sf_f16),
      num_tokens, hidden_dim, static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<__nv_bfloat16*>(out_inj_bf16_opt));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_hc_up_mix_fp8_splitk16_prequant_bf16(void* stream, const void* h_norm_bf16,
                                                      const float* splitk16_partial_f32,
                                                      const float* down_row_scales_f32, int32_t down_stride,
                                                      const void* up_fp8, const void* up_sf_f16,
                                                      int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                                      int32_t lowrank_dim, void* tmp_ds_scratch,
                                                      void* out_bf16, void* out_inj_bf16_opt) {
  return run_hc_up_mix_fp8_splitk16_prequant_impl(
      stream, h_norm_bf16, splitk16_partial_f32, down_row_scales_f32, down_stride, up_fp8, up_sf_f16,
      num_tokens, hc_count, hidden_dim, lowrank_dim, tmp_ds_scratch, out_bf16, out_inj_bf16_opt, nullptr, nullptr);
}

int32_t loom_cuda_hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16(
    void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32,
    const float* down_row_scales_f32, int32_t down_stride, const void* up_fp8, const void* up_sf_f16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* tmp_ds_scratch,
    void* out_bf16, void* out_inj_bf16_opt, void* out_mxfp8_fp8_u8, void* out_mxfp8_sc_u8) {
  if (!out_mxfp8_fp8_u8) return -1;
  return run_hc_up_mix_fp8_splitk16_prequant_impl(
      stream, h_norm_bf16, splitk16_partial_f32, down_row_scales_f32, down_stride, up_fp8, up_sf_f16,
      num_tokens, hc_count, hidden_dim, lowrank_dim, tmp_ds_scratch, out_bf16, out_inj_bf16_opt,
      out_mxfp8_fp8_u8, out_mxfp8_sc_u8);
}

int32_t loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16(void* stream, const void* sub_out_bf16,
                                                    const void* raw_inj_bf16, int32_t inj_stride,
                                                    const void* norm_weight_bf16, int32_t num_tokens,
                                                    int32_t hc_count, int32_t hidden_dim, float eps,
                                                    void* inout_h_bf16, void* out_hn_bf16,
                                                    void* out_fp8_u8, void* out_ue8m0_u8) {
  return run_hc_inject_rmsnorm_mxfp8_impl<false, false>(
      stream, sub_out_bf16, nullptr, nullptr, 0, nullptr, nullptr, raw_inj_bf16, inj_stride,
      norm_weight_bf16, num_tokens, hc_count, hidden_dim, eps, inout_h_bf16, out_hn_bf16, out_fp8_u8, out_ue8m0_u8);
}

int32_t loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const void* routed_out_bf16, const void* shared_out_bf16, const void* shared_scalar_bf16,
    const void* raw_inj_bf16, int32_t inj_stride, const void* norm_weight_bf16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, float eps,
    void* inout_h_bf16, void* out_hn_bf16, void* out_fp8_u8, void* out_ue8m0_u8) {
  return run_hc_inject_rmsnorm_mxfp8_impl<true, false>(
      stream, routed_out_bf16, nullptr, nullptr, 0, shared_out_bf16, shared_scalar_bf16, raw_inj_bf16, inj_stride,
      norm_weight_bf16, num_tokens, hc_count, hidden_dim, eps, inout_h_bf16, out_hn_bf16, out_fp8_u8, out_ue8m0_u8);
}

int32_t loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const float* partial_out_f32, const int32_t* topk_ids_dev, int32_t top_k,
    const void* shared_out_bf16, const void* shared_scalar_bf16, const void* raw_inj_bf16,
    int32_t inj_stride, const void* norm_weight_bf16, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_dim, float eps, void* inout_h_bf16, void* out_hn_bf16,
    void* out_fp8_u8, void* out_ue8m0_u8) {
  return run_hc_inject_rmsnorm_mxfp8_impl<true, true>(
      stream, nullptr, partial_out_f32, topk_ids_dev, top_k, shared_out_bf16, shared_scalar_bf16, raw_inj_bf16,
      inj_stride, norm_weight_bf16, num_tokens, hc_count, hidden_dim, eps, inout_h_bf16, out_hn_bf16,
      out_fp8_u8, out_ue8m0_u8);
}

int32_t loom_dev_hc_up_mix_bf16_splitk16(
    void* stream, const void* h_norm_bf16, const float* splitk16_partial_f32, int32_t down_stride,
    const void* up_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim,
    void* tmp_ds_scratch, void* out_bf16, void* out_inj_bf16_opt) {
  if (!h_norm_bf16 || !splitk16_partial_f32 || !up_bf16 || !tmp_ds_scratch || !out_bf16 ||
      num_tokens <= 0 || num_tokens > 32 || hc_count != 4 || hidden_dim <= 0 || lowrank_dim != 256 ||
      down_stride < 256 || !hc_bf16_tc_enabled() ||
      ((reinterpret_cast<uintptr_t>(up_bf16) | reinterpret_cast<uintptr_t>(tmp_ds_scratch)) & 15u) != 0u) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  hc_splitk16_silu_reduce_bf16_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, cu_stream>>>(
      splitk16_partial_f32, num_tokens, down_stride,
      static_cast<__nv_bfloat16*>(tmp_ds_scratch), static_cast<__nv_bfloat16*>(out_inj_bf16_opt));
  dim3 grid(static_cast<uint32_t>((hidden_dim + 3) / 4), static_cast<uint32_t>((num_tokens + 7) / 8));
  hc_up_mix_bf16_lr256_regdirect_kernel<true><<<grid, 64, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(h_norm_bf16), static_cast<const __nv_bfloat16*>(tmp_ds_scratch),
      256, static_cast<const __nv_bfloat16*>(up_bf16), num_tokens, hidden_dim,
      static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_swiglu_split_bf16(void* stream, const void* gu_bf16, int32_t num_tokens, int32_t inter_dim,
                                   void* out_bf16) {
  if (!gu_bf16 || !out_bf16 || num_tokens <= 0 || inter_dim <= 0) return -1;
  const int64_t total = static_cast<int64_t>(num_tokens) * inter_dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
  swiglu_split_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gu_bf16), num_tokens, inter_dim,
      static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_swiglu_split_mxfp8(void* stream, const void* gu_bf16, int32_t num_tokens, int32_t inter_dim,
                                    void* out_fp8_u8, void* out_ue8m0_u8) {
  if (!gu_bf16 || !out_fp8_u8 || !out_ue8m0_u8 || num_tokens <= 0 || inter_dim <= 0 || (inter_dim & 31) != 0) {
    return -1;
  }
  const int32_t total_blks = num_tokens * (inter_dim >> 5);
  const uint32_t blocks = static_cast<uint32_t>((total_blks + 7) / 8);
  swiglu_split_mxfp8_impl_kernel<false><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(gu_bf16), num_tokens, inter_dim,
      static_cast<uint8_t*>(out_fp8_u8), static_cast<uint8_t*>(out_ue8m0_u8), nullptr);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__global__ void spec_greedy_accept_kernel(
    const int32_t* __restrict__ target_argmax,
    const int32_t* __restrict__ verify_toks,
    int32_t draft_k,
    int32_t start_pos,
    LoomSpecPipeState* __restrict__ out_state) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int32_t k = (draft_k < 0) ? 0 : ((draft_k > 7) ? 7 : draft_k);
  int32_t acc = 1;
  out_state->accepted_tokens[0] = target_argmax[0];
  for (int32_t j = 0; j < k; ++j) {
    if (target_argmax[j] == verify_toks[j + 1]) {
      out_state->accepted_tokens[acc] = target_argmax[j + 1];
      ++acc;
    } else {
      break;
    }
  }
  const int32_t bonus = out_state->accepted_tokens[acc - 1];
  out_state->accepted_count = acc;
  out_state->bonus_token = bonus;
  out_state->next_pos = start_pos + acc;
  out_state->pad0 = 0;
  for (int32_t j = 0; j + 1 < acc; ++j) {
    out_state->mtp_commit_toks[j] = verify_toks[j + 1];
  }
  out_state->mtp_commit_toks[acc - 1] = bonus;
}

int32_t loom_dev_spec_greedy_accept(void* stream, const int32_t* target_argmax_dev,
                                    const int32_t* verify_toks_dev, int32_t draft_k,
                                    int32_t start_pos, LoomSpecPipeState* out_pipe_state_dev) {
  if (!target_argmax_dev || !verify_toks_dev || !out_pipe_state_dev || draft_k < 0 || draft_k > 7) {
    return -1;
  }
  spec_greedy_accept_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
      target_argmax_dev, verify_toks_dev, draft_k, start_pos, out_pipe_state_dev);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_metal_gate_begin(void*, int32_t*, uint32_t*, uint32_t) { return -1; }
int32_t loom_metal_gate_release(void*, int32_t) { return -1; }
int32_t loom_metal_gate_settle(void*) { return 0; }
int32_t loom_dev_concurrent_begin(void*) { return 0; }
int32_t loom_dev_concurrent_barrier(void*) { return 0; }
int32_t loom_dev_concurrent_end(void*) { return 0; }

}  // extern "C"
