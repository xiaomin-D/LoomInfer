#include "../common/cuda_internal_ops.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

#if defined(LOOM_HAS_CUTLASS_SM120)
  #include "cutlass/cutlass.h"
  #include "cute/tensor.hpp"
  #include "cutlass/detail/sm100_blockscaled_layout.hpp"
  #include "cutlass/epilogue/collective/collective_builder.hpp"
  #include "cutlass/epilogue/collective/default_epilogue.hpp"
  #include "cutlass/epilogue/thread/linear_combination.h"
  #include "cutlass/float8.h"
  #include "cutlass/float_subbyte.h"
  #include "cutlass/gemm/collective/collective_builder.hpp"
  #include "cutlass/gemm/device/gemm_universal_adapter.h"
  #include "cutlass/gemm/dispatch_policy.hpp"
  #include "cutlass/gemm/group_array_problem_shape.hpp"
  #include "cutlass/gemm/kernel/gemm_universal.hpp"
  #include "cutlass/gemm/kernel/tile_scheduler_params.h"
  #include "cutlass/util/packed_stride.hpp"
#endif

namespace loom_cuda_detail {

inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0;
}

inline void clear_cuda_error() {
  (void)cudaGetLastError();
}

inline size_t compute_sf_bytes(int32_t rows, int32_t k_dim) {
  if (rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) return 0;
  const size_t m_tiles = (static_cast<size_t>(rows) + 127ULL) / 128ULL;
  const size_t k_tiles = (static_cast<size_t>(k_dim / 16) + 3ULL) / 4ULL;
  return m_tiles * k_tiles * 512ULL;
}

/* ============================================================================
 * <1us E4M3 Scale Swizzle Kernels (Linear [rows, K/16] -> Sm1xxBlkScaledConfig)
 *
 * Exact Sm1xxBlockScaledBasicChunk<16, Major::K> layout:
 *   SfAtom = Layout<Shape<Shape<_32,_4>, Shape<_16,_4>>,
 *                   Stride<Stride<_16,_4>, Stride<_0,_1>>>
 *   tiled via tile_to_shape(SfAtom, (rows, K, 1), Step<_2, _1, _3>).
 *
 * Each (m_tile, k_tile) block is 128 rows x 4 scale cols = 512 bytes = 128 u32 words.
 * Word offset within a 128-word block: (r0 << 2) | r1, where r0 = (row%128)%32, r1 = (row%128)/32.
 * Each u32 word stores 4 contiguous K scale factors [k_tile*4 + 0..3], giving 100% coalesced
 * 128-byte stores and automatic zero-padding of tail rows & cols with zero extra cudaMemset.
 * ============================================================================ */

__device__ __forceinline__ void store_swizzled_word(
    uint8_t* __restrict__ swizzled_u8,
    uint64_t word_idx,
    uint32_t packed,
    bool aligned_out) {
  if (aligned_out) {
    reinterpret_cast<uint32_t*>(swizzled_u8)[word_idx] = packed;
  } else {
    uint8_t* out4 = swizzled_u8 + (word_idx << 2);
    out4[0] = static_cast<uint8_t>(packed & 0xFFu);
    out4[1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
    out4[2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
    out4[3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
  }
}

__global__ void swizzle_e4m3_scales_u32_kernel(
    const uint32_t* __restrict__ linear_u32,
    uint32_t* __restrict__ swizzled_u32,
    int32_t rows,
    int32_t k_tiles,
    uint32_t total_words) {
  const uint32_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (word_idx >= total_words) return;

  const uint32_t tile_idx = word_idx >> 7;
  const uint32_t in_tile = word_idx & 127u;
  const uint32_t m_tile = tile_idx / static_cast<uint32_t>(k_tiles);
  const uint32_t k_tile = tile_idx - m_tile * static_cast<uint32_t>(k_tiles);
  const uint32_t r0 = in_tile >> 2;
  const uint32_t r1 = in_tile & 3u;
  const int32_t row = static_cast<int32_t>((m_tile << 7) | (r1 << 5) | r0);

  uint32_t val = 0u;
  if (row < rows) {
    val = linear_u32[static_cast<size_t>(row) * static_cast<size_t>(k_tiles) + k_tile];
  }
  swizzled_u32[word_idx] = val;
}

__global__ void swizzle_e4m3_scales_generic_kernel(
    const uint8_t* __restrict__ linear_u8,
    uint8_t* __restrict__ swizzled_u8,
    int32_t rows,
    int32_t k_sf,
    int32_t k_tiles,
    uint32_t total_words,
    bool aligned_out) {
  const uint32_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (word_idx >= total_words) return;

  const uint32_t tile_idx = word_idx >> 7;
  const uint32_t in_tile = word_idx & 127u;
  const uint32_t m_tile = tile_idx / static_cast<uint32_t>(k_tiles);
  const uint32_t k_tile = tile_idx - m_tile * static_cast<uint32_t>(k_tiles);
  const uint32_t r0 = in_tile >> 2;
  const uint32_t r1 = in_tile & 3u;
  const int32_t row = static_cast<int32_t>((m_tile << 7) | (r1 << 5) | r0);

  uint32_t packed = 0u;
  if (row < rows) {
    const int32_t base_k = static_cast<int32_t>(k_tile) * 4;
    const uint8_t* row_ptr = linear_u8 + static_cast<size_t>(row) * static_cast<size_t>(k_sf);
    if (base_k + 0 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 0]);
    if (base_k + 1 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 1]) << 8;
    if (base_k + 2 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 2]) << 16;
    if (base_k + 3 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 3]) << 24;
  }
  store_swizzled_word(swizzled_u8, static_cast<uint64_t>(word_idx), packed, aligned_out);
}

struct GroupSwizzleDesc {
  int32_t row_start;
  int32_t num_rows;
  uint32_t out_word_count;
  uint32_t pad;
  uint64_t out_word_offset;
};

__global__ void swizzle_e4m3_scales_grouped_kernel(
    const uint8_t* __restrict__ linear_u8,
    uint8_t* __restrict__ swizzled_u8,
    const GroupSwizzleDesc* __restrict__ descs,
    int32_t k_sf,
    int32_t k_tiles,
    bool fast_in_u32,
    bool aligned_out) {
  const GroupSwizzleDesc desc = descs[blockIdx.y];
  const uint32_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (word_idx >= desc.out_word_count) return;

  const uint32_t tile_idx = word_idx >> 7;
  const uint32_t in_tile = word_idx & 127u;
  const uint32_t m_tile = tile_idx / static_cast<uint32_t>(k_tiles);
  const uint32_t k_tile = tile_idx - m_tile * static_cast<uint32_t>(k_tiles);
  const uint32_t r0 = in_tile >> 2;
  const uint32_t r1 = in_tile & 3u;
  const int32_t local_row = static_cast<int32_t>((m_tile << 7) | (r1 << 5) | r0);

  uint32_t packed = 0u;
  if (local_row < desc.num_rows) {
    const int32_t global_row = desc.row_start + local_row;
    if (fast_in_u32) {
      const auto* linear_u32 = reinterpret_cast<const uint32_t*>(linear_u8);
      packed = linear_u32[static_cast<size_t>(global_row) * static_cast<size_t>(k_tiles) + k_tile];
    } else {
      const int32_t base_k = static_cast<int32_t>(k_tile) * 4;
      const uint8_t* row_ptr = linear_u8 + static_cast<size_t>(global_row) * static_cast<size_t>(k_sf);
      if (base_k + 0 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 0]);
      if (base_k + 1 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 1]) << 8;
      if (base_k + 2 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 2]) << 16;
      if (base_k + 3 < k_sf) packed |= static_cast<uint32_t>(row_ptr[base_k + 3]) << 24;
    }
  }
  store_swizzled_word(swizzled_u8, desc.out_word_offset + static_cast<uint64_t>(word_idx), packed,
                      aligned_out);
}

/*
 * Event-tracked 64-slot pinned+device ring buffer for grouped swizzle descriptors.
 * Each slot owns a mutex + cudaEvent_t so >64 deep async launches across concurrent streams
 * or host threads never overwrite or reallocate in-flight host/device descriptor buffers.
 */
struct SwizzleSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  GroupSwizzleDesc* host_buf = nullptr;
  GroupSwizzleDesc* dev_buf = nullptr;
  size_t cap = 0;
  std::vector<GroupSwizzleDesc> scratch_descs;

  bool ensure(size_t count) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
    }
    if (cap >= count) return true;

    const size_t new_cap = std::max<size_t>(count, 64);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;

    if (cudaHostAlloc(&host_buf, new_cap * sizeof(GroupSwizzleDesc), cudaHostAllocDefault) != cudaSuccess) {
      clear_cuda_error();
      return false;
    }
    if (cudaMalloc(&dev_buf, new_cap * sizeof(GroupSwizzleDesc)) != cudaSuccess) {
      clear_cuda_error();
      cudaFreeHost(host_buf);
      host_buf = nullptr;
      return false;
    }
    cap = new_cap;
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    done_event = nullptr;
    event_recorded = false;
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;
  }
};

constexpr int32_t kInlineSwizzlePtrs = 64 * 3;  /* Gate, up and down for up to 64 experts per launch. */
struct InlineSwizzlePtrs {
  uint32_t* ptrs[kInlineSwizzlePtrs];
};
static_assert(sizeof(InlineSwizzlePtrs) <= 4096,
              "InlineSwizzlePtrs must fit within the 4 KiB CUDA kernel parameter limit");

__device__ __forceinline__ void swizzle_e4m3_scales_inplace_band(uint32_t* scales, int32_t k_tiles) {
  extern __shared__ uint32_t s_band[]; /* [128 * k_tiles] uint32s (12 KiB for k_dim=1536) */
  const uint32_t band_words = static_cast<uint32_t>(k_tiles) << 7;
  uint32_t* band = scales + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(band_words);

  for (uint32_t i = threadIdx.x; i < band_words; i += blockDim.x) {
    s_band[i] = band[i];
  }
  __syncthreads();

  for (uint32_t lw = threadIdx.x; lw < band_words; lw += blockDim.x) {
    const uint32_t k_tile = lw >> 7;
    const uint32_t in_tile = lw & 127u;
    const uint32_t r0 = in_tile >> 2;
    const uint32_t r1 = in_tile & 3u;
    const uint32_t local_row = (r1 << 5) | r0;
    band[lw] = s_band[local_row * static_cast<uint32_t>(k_tiles) + k_tile];
  }
}

__global__ void swizzle_e4m3_scales_inplace_batch_kernel(
    uint32_t* const* __restrict__ ptrs,
    int32_t k_tiles) {
  swizzle_e4m3_scales_inplace_band(ptrs[blockIdx.y], k_tiles);
}

__global__ void swizzle_e4m3_scales_inplace_batch_inline_kernel(
    const __grid_constant__ InlineSwizzlePtrs meta,
    int32_t k_tiles) {
  swizzle_e4m3_scales_inplace_band(meta.ptrs[blockIdx.y], k_tiles);
}

struct BatchSwizzlePtrSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  uint32_t** host_buf = nullptr;
  uint32_t** dev_buf = nullptr;
  size_t cap = 0;

  bool ensure(size_t count) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
    }
    if (cap >= count) return true;
    const size_t new_cap = std::max<size_t>(count, 256);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;
    if (cudaHostAlloc(&host_buf, new_cap * sizeof(uint32_t*), cudaHostAllocDefault) != cudaSuccess) {
      clear_cuda_error();
      return false;
    }
    if (cudaMalloc(&dev_buf, new_cap * sizeof(uint32_t*)) != cudaSuccess) {
      clear_cuda_error();
      cudaFreeHost(host_buf);
      host_buf = nullptr;
      return false;
    }
    cap = new_cap;
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    done_event = nullptr;
    event_recorded = false;
    host_buf = nullptr;
    dev_buf = nullptr;
    cap = 0;
  }
};

struct BatchSwizzlePtrRing {
  static constexpr uint32_t kSlots = 16;
  BatchSwizzlePtrSlot slots[kSlots];
  std::atomic<uint32_t> next_hint{0};

  ~BatchSwizzlePtrRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    BatchSwizzlePtrSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire() {
    /* MRU-first slot scan (0..kSlots-1) keeps active pinned buffers hot in Core 0 L1/L2 cache! */
    for (int attempt = 0; attempt < 32; ++attempt) {
      for (uint32_t i = 0; i < kSlots; ++i) {
        BatchSwizzlePtrSlot& s = slots[i];
        std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
        if (!lk.owns_lock()) continue;
        if (!s.event_recorded) return {&s, std::move(lk)};
        cudaError_t q = cudaEventQuery(s.done_event);
        if (q == cudaSuccess) {
          s.event_recorded = false;
          return {&s, std::move(lk)};
        }
        if (q != cudaErrorNotReady) clear_cuda_error();
      }
    }
    const uint32_t start = next_hint.fetch_add(1, std::memory_order_relaxed);
    BatchSwizzlePtrSlot& s = slots[start & (kSlots - 1)];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      cudaError_t err = cudaEventSynchronize(s.done_event);
      if (err != cudaSuccess) clear_cuda_error();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};

BatchSwizzlePtrRing& batch_swizzle_ptr_ring() {
  static BatchSwizzlePtrRing ring;
  return ring;
}

struct SwizzleScratchRing {
  static constexpr uint32_t kSlots = 64;
  SwizzleSlot slots[kSlots];
  std::atomic<uint32_t> next_hint{0};

  ~SwizzleScratchRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    SwizzleSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire() {
    /* MRU-first slot scan keeps hot staging buffers inside Core 0 L1/L2 cache during Decode. */
    for (int attempt = 0; attempt < 64; ++attempt) {
      for (uint32_t i = 0; i < kSlots; ++i) {
        SwizzleSlot& s = slots[i];
        std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
        if (!lk.owns_lock()) continue;
        if (!s.event_recorded) {
          return {&s, std::move(lk)};
        }
        cudaError_t q = cudaEventQuery(s.done_event);
        if (q == cudaSuccess) {
          s.event_recorded = false;
          return {&s, std::move(lk)};
        }
        if (q != cudaErrorNotReady) {
          clear_cuda_error();
        }
      }
    }
    const uint32_t start = next_hint.fetch_add(1, std::memory_order_relaxed);
    SwizzleSlot& s = slots[start & (kSlots - 1)];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      cudaError_t err = cudaEventSynchronize(s.done_event);
      if (err != cudaSuccess) clear_cuda_error();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};

SwizzleScratchRing& swizzle_ring() {
  static SwizzleScratchRing ring;
  return ring;
}

/* ============================================================================
 * CUTLASS 4.0 SM120 W4A4 NVFP4 Block-Scaled GEMM & Grouped GEMM
 * ============================================================================ */
#if defined(LOOM_HAS_CUTLASS_SM120) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

namespace nvfp4_sm120 {

using namespace cute;

using ElementPairA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementPairB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementDataA = typename ElementPairA::DataType;
using ElementDataB = typename ElementPairB::DataType;
using ElementSF = typename ElementPairA::ScaleFactorType; /* cutlass::float_ue4m3_t */
using ElementC = void;                                    /* Zero residual TMA load overhead */
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementCompute = float;

using LayoutATag = cutlass::layout::RowMajor;
using LayoutBTag = cutlass::layout::ColumnMajor; /* Row-major W[N, K] == ColMajor B[K, N] */
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;

constexpr int AlignmentA = 32; /* 32 x 4-bit = 16 bytes */
constexpr int AlignmentB = 32; /* 32 x 4-bit = 16 bytes */
constexpr int AlignmentC = 8;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value; /* 8 x BF16 = 16 bytes */

using ArchTag = cutlass::arch::Sm120;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ClusterShape = Shape<_1, _1, _1>; /* SM120 GeForce requires 1x1x1 cluster */

/* ---- Kernel 1a: Decode / Small-M Latency-Optimized (128x128x128 Pingpong) ---- */
using SingleSmallTileShape = Shape<_128, _128, _128>;
using SingleSmallEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    cutlass::arch::OpClassTensorOp,
    SingleSmallTileShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementCompute,
    ElementC,
    LayoutCTag,
    AlignmentC,
    ElementD,
    LayoutDTag,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using SingleSmallMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementPairA,
    LayoutATag,
    AlignmentA,
    ElementPairB,
    LayoutBTag,
    AlignmentB,
    ElementAccumulator,
    SingleSmallTileShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename SingleSmallEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;

using SingleSmallKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    SingleSmallMainloop,
    SingleSmallEpilogue,
    void>;
using SingleSmallGemm = cutlass::gemm::device::GemmUniversalAdapter<SingleSmallKernel>;

/* ---- Kernel 1b: Prefill / Large-M Throughput-Optimized (128x128x256 Cooperative) ---- */
using SingleLargeTileShape = Shape<_128, _128, _256>;
using SingleLargeEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    cutlass::arch::OpClassTensorOp,
    SingleLargeTileShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementCompute,
    ElementC,
    LayoutCTag,
    AlignmentC,
    ElementD,
    LayoutDTag,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using SingleLargeMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementPairA,
    LayoutATag,
    AlignmentA,
    ElementPairB,
    LayoutBTag,
    AlignmentB,
    ElementAccumulator,
    SingleLargeTileShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename SingleLargeEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;

using SingleLargeKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    SingleLargeMainloop,
    SingleLargeEpilogue,
    void>;
using SingleLargeGemm = cutlass::gemm::device::GemmUniversalAdapter<SingleLargeKernel>;

/* ---- Kernel 2a: Grouped GEMM Small-M / Decode (128x128x128 Pingpong) ---- */
using GroupedProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using GroupedSmallTileShape = Shape<_128, _128, _128>;

using GroupedSmallEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    cutlass::arch::OpClassTensorOp,
    GroupedSmallTileShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementCompute,
    ElementC,
    LayoutCTag*,
    AlignmentC,
    ElementD,
    LayoutDTag*,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using GroupedSmallMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementPairA,
    LayoutATag*,
    AlignmentA,
    ElementPairB,
    LayoutBTag*,
    AlignmentB,
    ElementAccumulator,
    GroupedSmallTileShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename GroupedSmallEpilogue::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong>::CollectiveOp;

using GroupedSmallKernel = cutlass::gemm::kernel::GemmUniversal<
    GroupedProblemShape,
    GroupedSmallMainloop,
    GroupedSmallEpilogue>;

using GroupedSmallGemm = cutlass::gemm::device::GemmUniversalAdapter<GroupedSmallKernel>;

/* ---- Kernel 2b: Grouped GEMM Large-M / Prefill (128x128x256 Cooperative) ---- */
using GroupedLargeTileShape = Shape<_128, _128, _256>;

using GroupedLargeEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    cutlass::arch::OpClassTensorOp,
    GroupedLargeTileShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementCompute,
    ElementC,
    LayoutCTag*,
    AlignmentC,
    ElementD,
    LayoutDTag*,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using GroupedLargeMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementPairA,
    LayoutATag*,
    AlignmentA,
    ElementPairB,
    LayoutBTag*,
    AlignmentB,
    ElementAccumulator,
    GroupedLargeTileShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename GroupedLargeEpilogue::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;

using GroupedLargeKernel = cutlass::gemm::kernel::GemmUniversal<
    GroupedProblemShape,
    GroupedLargeMainloop,
    GroupedLargeEpilogue>;

using GroupedLargeGemm = cutlass::gemm::device::GemmUniversalAdapter<GroupedLargeKernel>;

using GroupedStrideA = typename GroupedSmallKernel::InternalStrideA;
using GroupedStrideB = typename GroupedSmallKernel::InternalStrideB;
using GroupedStrideC = typename GroupedSmallKernel::InternalStrideC;
using GroupedStrideD = typename GroupedSmallKernel::InternalStrideD;
using GroupedLayoutSFA = typename GroupedSmallMainloop::InternalLayoutSFA;
using GroupedLayoutSFB = typename GroupedSmallMainloop::InternalLayoutSFB;
using GroupedBlkScaledConfig = typename GroupedSmallMainloop::Sm1xxBlkScaledConfig;

static_assert(std::is_same_v<GroupedStrideA, typename GroupedLargeKernel::InternalStrideA>);
static_assert(std::is_same_v<GroupedStrideB, typename GroupedLargeKernel::InternalStrideB>);
static_assert(std::is_same_v<GroupedStrideC, typename GroupedLargeKernel::InternalStrideC>);
static_assert(std::is_same_v<GroupedStrideD, typename GroupedLargeKernel::InternalStrideD>);
static_assert(std::is_same_v<GroupedLayoutSFA, typename GroupedLargeMainloop::InternalLayoutSFA>);
static_assert(std::is_same_v<GroupedLayoutSFB, typename GroupedLargeMainloop::InternalLayoutSFB>);

/* Cached GPU hardware info per device so hot-path GEMM never calls cudaGetDeviceProperties repeatedly. */
cutlass::KernelHardwareInfo get_cached_hw_info() {
  int dev = 0;
  cudaGetDevice(&dev);
  static std::mutex mu;
  static cutlass::KernelHardwareInfo infos[32] = {};
  static bool ready[32] = {};
  if (dev >= 0 && dev < 32 && ready[dev]) {
    return infos[dev];
  }
  cutlass::KernelHardwareInfo hw{};
  hw.device_id = dev;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
  if (dev >= 0 && dev < 32) {
    std::lock_guard<std::mutex> lk(mu);
    infos[dev] = hw;
    ready[dev] = true;
  }
  return hw;
}

/* Event-tracked single-GEMM workspace ring (unused when ws_size==0; safe across concurrent streams). */
struct SingleWorkspaceSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;
  void* ptr = nullptr;
  size_t bytes = 0;

  bool ensure(size_t need) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
    }
    if (bytes >= need) return true;
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
    if (cudaMalloc(&ptr, need) != cudaSuccess) {
      clear_cuda_error();
      return false;
    }
    bytes = need;
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (ptr) cudaFree(ptr);
    done_event = nullptr;
    event_recorded = false;
    ptr = nullptr;
    bytes = 0;
  }
};

struct SingleWorkspaceRing {
  static constexpr uint32_t kSlots = 8;
  SingleWorkspaceSlot slots[kSlots];
  std::atomic<uint32_t> next_hint{0};

  ~SingleWorkspaceRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    SingleWorkspaceSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire() {
    for (uint32_t i = 0; i < kSlots; ++i) {
      SingleWorkspaceSlot& s = slots[i];
      std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
      if (!lk.owns_lock()) continue;
      if (!s.event_recorded) return {&s, std::move(lk)};
      cudaError_t q = cudaEventQuery(s.done_event);
      if (q == cudaSuccess) {
        s.event_recorded = false;
        return {&s, std::move(lk)};
      }
      if (q != cudaErrorNotReady) clear_cuda_error();
    }
    const uint32_t start = next_hint.fetch_add(1, std::memory_order_relaxed);
    SingleWorkspaceSlot& s = slots[start & (kSlots - 1)];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      cudaError_t err = cudaEventSynchronize(s.done_event);
      if (err != cudaSuccess) clear_cuda_error();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};

SingleWorkspaceRing& single_workspace_ring() {
  static SingleWorkspaceRing ring;
  return ring;
}

template <typename GemmOp>
int32_t launch_single_gemm(
    cudaStream_t stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* weight_nvfp4,
    const void* weight_scales_swizzled,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    void* out_bf16) {
  using Kernel = typename GemmOp::GemmKernel;
  using StrideA = typename Kernel::StrideA;
  using StrideB = typename Kernel::StrideB;
  using StrideC = typename Kernel::StrideC;
  using StrideD = typename Kernel::StrideD;
  using BlkScaledConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

  auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1});
  auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});

  auto layout_SFA = BlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
  auto layout_SFB = BlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));

  typename GemmOp::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {
          static_cast<const ElementDataA*>(act_nvfp4),
          stride_A,
          static_cast<const ElementDataB*>(weight_nvfp4),
          stride_B,
          static_cast<const ElementSF*>(act_scales_swizzled),
          layout_SFA,
          static_cast<const ElementSF*>(weight_scales_swizzled),
          layout_SFB,
      },
      {
          {alpha, 0.0f},
          nullptr,
          stride_C,
          static_cast<ElementD*>(out_bf16),
          stride_D,
      },
      get_cached_hw_info(),
  };

  GemmOp gemm_op;
  cutlass::Status st = gemm_op.can_implement(args);
  if (st != cutlass::Status::kSuccess) {
    return -10;
  }

  const size_t ws_size = GemmOp::get_workspace_size(args);
  SingleWorkspaceRing::Lease ws_lease{};
  void* ws_ptr = nullptr;
  if (ws_size > 0) {
    ws_lease = single_workspace_ring().acquire();
    if (!ws_lease.slot->ensure(ws_size)) {
      return -11;
    }
    ws_ptr = ws_lease.slot->ptr;
  }

  st = gemm_op.initialize(args, ws_ptr, stream);
  if (st != cutlass::Status::kSuccess) {
    cudaError_t ce = cudaGetLastError();
    std::fprintf(stderr,
                 "[Loom][CUDA] SingleGemm initialize failed: cutlass=%s cuda=%s (m=%d n=%d k=%d smem=%d)\n",
                 cutlass::cutlassGetStatusString(st), cudaGetErrorString(ce), m, n, k,
                 static_cast<int>(Kernel::SharedStorageSize));
    return -12;
  }

  st = gemm_op.run(stream);
  if (ws_lease.slot && cudaEventRecord(ws_lease.slot->done_event, stream) == cudaSuccess) {
    ws_lease.slot->event_recorded = true;
  }
  if (st != cutlass::Status::kSuccess) {
    cudaError_t ce = cudaGetLastError();
    std::fprintf(stderr, "[Loom][CUDA] SingleGemm run failed: cutlass=%s cuda=%s\n",
                 cutlass::cutlassGetStatusString(st), cudaGetErrorString(ce));
    return -13;
  }
  return 0;
}

/*
 * Event-tracked 64-slot pinned-host + device metadata ring buffer for Grouped GEMM.
 * Each slot holds its own mutex, cudaEvent_t, pinned+device metadata staging, CUTLASS workspace,
 * and host scratch vectors — guaranteeing zero hot-path allocations AND zero data corruption under
 * deep async pipelining, concurrent CUDA streams, or multi-threaded host launches.
 */
struct GroupedSlot {
  std::mutex mu;
  cudaEvent_t done_event = nullptr;
  bool event_recorded = false;

  size_t cap_groups = 0;
  size_t host_bytes = 0;
  size_t dev_bytes = 0;
  size_t ws_bytes = 0;

  uint8_t* host_buf = nullptr;
  uint8_t* dev_buf = nullptr;
  uint8_t* ws_buf = nullptr;

  /* Preallocated host scratch vectors to avoid per-call heap allocations in the hot loop. */
  std::vector<int32_t> scratch_active_experts;
  std::vector<size_t> scratch_sfa_offsets;

  /* Byte offsets into host_buf / dev_buf (all 64B aligned). */
  size_t off_problem_sizes = 0;
  size_t off_ptr_A = 0;
  size_t off_ptr_B = 0;
  size_t off_ptr_SFA = 0;
  size_t off_ptr_SFB = 0;
  size_t off_ptr_D = 0;
  size_t off_stride_A = 0;
  size_t off_stride_B = 0;
  size_t off_stride_C = 0;
  size_t off_stride_D = 0;
  size_t off_layout_SFA = 0;
  size_t off_layout_SFB = 0;
  size_t off_alpha_vals = 0;
  size_t off_alpha_ptrs = 0;

  static size_t align64(size_t v) { return (v + 63ULL) & ~63ULL; }

  bool ensure(size_t groups, size_t need_ws) {
    if (!done_event) {
      if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
    }

    if (cap_groups < groups) {
      const size_t g = std::max<size_t>(groups, 64);
      size_t off = 0;
      auto alloc_arr = [&](size_t elem_sz) -> size_t {
        off = align64(off);
        size_t cur = off;
        off += g * elem_sz;
        return cur;
      };

      off_problem_sizes = alloc_arr(sizeof(typename GroupedProblemShape::UnderlyingProblemShape));
      off_ptr_A = alloc_arr(sizeof(const ElementDataA*));
      off_ptr_B = alloc_arr(sizeof(const ElementDataB*));
      off_ptr_SFA = alloc_arr(sizeof(const ElementSF*));
      off_ptr_SFB = alloc_arr(sizeof(const ElementSF*));
      off_ptr_D = alloc_arr(sizeof(ElementD*));
      off_stride_A = alloc_arr(sizeof(GroupedStrideA));
      off_stride_B = alloc_arr(sizeof(GroupedStrideB));
      off_stride_C = alloc_arr(sizeof(GroupedStrideC));
      off_stride_D = alloc_arr(sizeof(GroupedStrideD));
      off_layout_SFA = alloc_arr(sizeof(GroupedLayoutSFA));
      off_layout_SFB = alloc_arr(sizeof(GroupedLayoutSFB));
      off_alpha_vals = alloc_arr(sizeof(ElementCompute));
      off_alpha_ptrs = alloc_arr(sizeof(const ElementCompute*));
      const size_t total = align64(off);

      if (host_buf) cudaFreeHost(host_buf);
      if (dev_buf) cudaFree(dev_buf);
      host_buf = nullptr;
      dev_buf = nullptr;
      cap_groups = 0;
      host_bytes = 0;
      dev_bytes = 0;

      if (cudaHostAlloc(&host_buf, total, cudaHostAllocDefault) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
      if (cudaMalloc(&dev_buf, total) != cudaSuccess) {
        clear_cuda_error();
        cudaFreeHost(host_buf);
        host_buf = nullptr;
        return false;
      }
      cap_groups = g;
      host_bytes = total;
      dev_bytes = total;
    }

    if (ws_bytes < need_ws) {
      const size_t alloc_ws = std::max<size_t>(need_ws, 65536);
      if (ws_buf) cudaFree(ws_buf);
      ws_buf = nullptr;
      ws_bytes = 0;
      if (cudaMalloc(&ws_buf, alloc_ws) != cudaSuccess) {
        clear_cuda_error();
        return false;
      }
      ws_bytes = alloc_ws;
    }
    return true;
  }

  void destroy() {
    if (done_event) cudaEventDestroy(done_event);
    if (host_buf) cudaFreeHost(host_buf);
    if (dev_buf) cudaFree(dev_buf);
    if (ws_buf) cudaFree(ws_buf);
    done_event = nullptr;
    event_recorded = false;
    host_buf = nullptr;
    dev_buf = nullptr;
    ws_buf = nullptr;
    cap_groups = host_bytes = dev_bytes = ws_bytes = 0;
  }
};

struct GroupedRing {
  static constexpr uint32_t kSlots = 64;
  GroupedSlot slots[kSlots];
  std::atomic<uint32_t> next_hint{0};

  ~GroupedRing() {
    for (auto& s : slots) s.destroy();
  }

  struct Lease {
    GroupedSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;
  };

  Lease acquire(bool prefer_small_tier = false) {
    /* Two-tier MRU-first slot reuse:
     * - Decode (`active_groups <= 64`) stays in compact 64-group slots [0..7] (~18 KB each, 100% hot in Core 0 L1/L2
     *   cache -> eliminates 3.5x DDR5 contention with the 14 Zen 5 Path C workers!).
     * - Large Prefill (`> 64` groups) uses slots [8..63] so Prefill never bloats Decode's L2-hot slots! */
    const uint32_t tier_beg = prefer_small_tier ? 0u : 8u;
    const uint32_t tier_end = prefer_small_tier ? 8u : kSlots;
    for (int attempt = 0; attempt < 64; ++attempt) {
      const uint32_t beg = (attempt == 0) ? tier_beg : 0u;
      const uint32_t end = (attempt == 0) ? tier_end : kSlots;
      for (uint32_t i = beg; i < end; ++i) {
        GroupedSlot& s = slots[i];
        std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
        if (!lk.owns_lock()) continue;
        if (!s.event_recorded) {
          return {&s, std::move(lk)};
        }
        cudaError_t q = cudaEventQuery(s.done_event);
        if (q == cudaSuccess) {
          s.event_recorded = false;
          return {&s, std::move(lk)};
        }
        if (q != cudaErrorNotReady) {
          clear_cuda_error();
        }
      }
    }
    const uint32_t start = next_hint.fetch_add(1, std::memory_order_relaxed);
    GroupedSlot& s = slots[tier_beg + (start % (tier_end - tier_beg))];
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.event_recorded) {
      cudaError_t err = cudaEventSynchronize(s.done_event);
      if (err != cudaSuccess) clear_cuda_error();
      s.event_recorded = false;
    }
    return {&s, std::move(lk)};
  }
};

GroupedRing& grouped_ring() {
  static GroupedRing ring;
  return ring;
}

template <typename GroupedOp>
int32_t execute_grouped_gemm_op(
    cudaStream_t stream,
    GroupedSlot& slot,
    int32_t active_groups,
    bool has_alphas,
    const cutlass::KernelHardwareInfo& hw_info) {
  using ProblemTuple = typename GroupedProblemShape::UnderlyingProblemShape;
  auto* h_prob = reinterpret_cast<ProblemTuple*>(slot.host_buf + slot.off_problem_sizes);

  typename GroupedOp::Arguments args{};
  decltype(args.epilogue.thread) fusion_args{};
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  if (has_alphas) {
    fusion_args.alpha = 0.0f;
    fusion_args.alpha_ptr_array =
        reinterpret_cast<const ElementCompute* const*>(slot.dev_buf + slot.off_alpha_ptrs);
    fusion_args.dAlpha = {_0{}, _0{}, 1};
  } else {
    fusion_args.alpha = 1.0f;
    fusion_args.alpha_ptr_array = nullptr;
    fusion_args.dAlpha = {_0{}, _0{}, 0};
  }
  fusion_args.beta = 0.0f;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dBeta = {_0{}, _0{}, 0};

  args = typename GroupedOp::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {
          active_groups,
          reinterpret_cast<ProblemTuple*>(slot.dev_buf + slot.off_problem_sizes),
          h_prob,
      },
      {
          reinterpret_cast<const ElementDataA**>(slot.dev_buf + slot.off_ptr_A),
          reinterpret_cast<GroupedStrideA*>(slot.dev_buf + slot.off_stride_A),
          reinterpret_cast<const ElementDataB**>(slot.dev_buf + slot.off_ptr_B),
          reinterpret_cast<GroupedStrideB*>(slot.dev_buf + slot.off_stride_B),
          reinterpret_cast<const ElementSF**>(slot.dev_buf + slot.off_ptr_SFA),
          reinterpret_cast<GroupedLayoutSFA*>(slot.dev_buf + slot.off_layout_SFA),
          reinterpret_cast<const ElementSF**>(slot.dev_buf + slot.off_ptr_SFB),
          reinterpret_cast<GroupedLayoutSFB*>(slot.dev_buf + slot.off_layout_SFB),
      },
      {
          fusion_args,
          nullptr,
          reinterpret_cast<GroupedStrideC*>(slot.dev_buf + slot.off_stride_C),
          reinterpret_cast<ElementD**>(slot.dev_buf + slot.off_ptr_D),
          reinterpret_cast<GroupedStrideD*>(slot.dev_buf + slot.off_stride_D),
      },
      hw_info,
  };

  GroupedOp gemm_op;
  cutlass::Status st = gemm_op.can_implement(args);
  if (st != cutlass::Status::kSuccess) {
    return -10;
  }

  st = gemm_op.initialize(args, slot.ws_buf, stream);
  if (st != cutlass::Status::kSuccess) {
    clear_cuda_error();
    return -12;
  }

  st = gemm_op.run(stream);
  if (st != cutlass::Status::kSuccess) {
    clear_cuda_error();
    return -13;
  }
  return 0;
}

template <typename GetWeightPtrFn, typename GetScalePtrFn>
int32_t launch_grouped_gemm_impl(
    cudaStream_t stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    GetWeightPtrFn&& get_weight_ptr,
    GetScalePtrFn&& get_scale_ptr,
    const float* alphas,
    const int32_t* expert_offsets,
    int32_t num_experts,
    int32_t n_dim,
    int32_t k_dim,
    void* out_bf16) {
  if (num_experts < 0 || n_dim <= 0 || k_dim <= 0) return -1;
  if (num_experts == 0) return 0;
  if (!act_nvfp4 || !act_scales_swizzled || !expert_offsets || !out_bf16) {
    return -1;
  }
  if ((k_dim % 32) != 0 || (n_dim % 8) != 0) return -2;
  if (expert_offsets[0] != 0) return -1;

  GroupedRing::Lease lease = grouped_ring().acquire(/*prefer_small_tier=*/num_experts <= 64);
  GroupedSlot& slot = *lease.slot;

  slot.scratch_active_experts.clear();
  slot.scratch_sfa_offsets.resize(static_cast<size_t>(num_experts));
  size_t sfa_cursor = 0;
  int32_t max_m_e = 0;
  int64_t total_m = 0;

  for (int32_t e = 0; e < num_experts; ++e) {
    const int32_t m_e = expert_offsets[e + 1] - expert_offsets[e];
    if (m_e < 0) return -1;
    slot.scratch_sfa_offsets[static_cast<size_t>(e)] = sfa_cursor;
    if (m_e > 0) {
      const void* wp = get_weight_ptr(e);
      const void* sfp = get_scale_ptr(e);
      if (!wp || !sfp) return -1;
      if (!is_aligned_16(wp) || !is_aligned_16(sfp)) return -2;
      slot.scratch_active_experts.push_back(e);
      sfa_cursor += compute_sf_bytes(m_e, k_dim);
      if (m_e > max_m_e) max_m_e = m_e;
      total_m += m_e;
    }
  }

  const int32_t active_groups = static_cast<int32_t>(slot.scratch_active_experts.size());
  if (active_groups == 0) return 0;

  if (!is_aligned_16(act_nvfp4) || !is_aligned_16(act_scales_swizzled) || !is_aligned_16(out_bf16)) {
    return -2;
  }

  /* Dispatch Prefill large-M groups (>=2 M-tiles/expert) to 128x128x256 Cooperative, else 128x128x128 Pingpong. */
  const bool use_large = (max_m_e >= 256) && (total_m >= 1024) && (k_dim >= 256);

  const cutlass::KernelHardwareInfo hw_info = get_cached_hw_info();
  size_t ws_size = 0;
  if (use_large) {
    typename GroupedLargeGemm::Arguments probe_args{};
    probe_args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    probe_args.problem_shape = {active_groups, nullptr, nullptr};
    probe_args.hw_info = hw_info;
    ws_size = GroupedLargeGemm::get_workspace_size(probe_args);
  } else {
    typename GroupedSmallGemm::Arguments probe_args{};
    probe_args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    probe_args.problem_shape = {active_groups, nullptr, nullptr};
    probe_args.hw_info = hw_info;
    ws_size = GroupedSmallGemm::get_workspace_size(probe_args);
  }

  if (!slot.ensure(static_cast<size_t>(active_groups), ws_size)) {
    return -11;
  }

  using ProblemTuple = typename GroupedProblemShape::UnderlyingProblemShape;
  auto* h_prob = reinterpret_cast<ProblemTuple*>(slot.host_buf + slot.off_problem_sizes);
  auto* h_ptrA = reinterpret_cast<const ElementDataA**>(slot.host_buf + slot.off_ptr_A);
  auto* h_ptrB = reinterpret_cast<const ElementDataB**>(slot.host_buf + slot.off_ptr_B);
  auto* h_ptrSFA = reinterpret_cast<const ElementSF**>(slot.host_buf + slot.off_ptr_SFA);
  auto* h_ptrSFB = reinterpret_cast<const ElementSF**>(slot.host_buf + slot.off_ptr_SFB);
  auto* h_ptrD = reinterpret_cast<ElementD**>(slot.host_buf + slot.off_ptr_D);
  auto* h_sA = reinterpret_cast<GroupedStrideA*>(slot.host_buf + slot.off_stride_A);
  auto* h_sB = reinterpret_cast<GroupedStrideB*>(slot.host_buf + slot.off_stride_B);
  auto* h_sC = reinterpret_cast<GroupedStrideC*>(slot.host_buf + slot.off_stride_C);
  auto* h_sD = reinterpret_cast<GroupedStrideD*>(slot.host_buf + slot.off_stride_D);
  auto* h_lSFA = reinterpret_cast<GroupedLayoutSFA*>(slot.host_buf + slot.off_layout_SFA);
  auto* h_lSFB = reinterpret_cast<GroupedLayoutSFB*>(slot.host_buf + slot.off_layout_SFB);
  auto* h_alpha_vals = reinterpret_cast<ElementCompute*>(slot.host_buf + slot.off_alpha_vals);
  auto* h_alpha_ptrs = reinterpret_cast<const ElementCompute**>(slot.host_buf + slot.off_alpha_ptrs);

  auto* d_alpha_vals = reinterpret_cast<const ElementCompute*>(slot.dev_buf + slot.off_alpha_vals);

  const auto* act_u8 = static_cast<const uint8_t*>(act_nvfp4);
  const auto* sfa_u8 = static_cast<const uint8_t*>(act_scales_swizzled);
  auto* out_d = static_cast<ElementD*>(out_bf16);
  const size_t act_row_bytes = static_cast<size_t>(k_dim / 2);

  for (int32_t g = 0; g < active_groups; ++g) {
    const int32_t e = slot.scratch_active_experts[static_cast<size_t>(g)];
    const int32_t row_off = expert_offsets[e];
    const int32_t m_e = expert_offsets[e + 1] - row_off;

    h_prob[g] = ProblemTuple{m_e, n_dim, k_dim};
    h_ptrA[g] = reinterpret_cast<const ElementDataA*>(act_u8 + static_cast<size_t>(row_off) * act_row_bytes);
    h_ptrB[g] = static_cast<const ElementDataB*>(get_weight_ptr(e));
    h_ptrSFA[g] = reinterpret_cast<const ElementSF*>(sfa_u8 + slot.scratch_sfa_offsets[static_cast<size_t>(e)]);
    h_ptrSFB[g] = static_cast<const ElementSF*>(get_scale_ptr(e));
    h_ptrD[g] = out_d + static_cast<size_t>(row_off) * static_cast<size_t>(n_dim);

    h_sA[g] = cutlass::make_cute_packed_stride(GroupedStrideA{}, {m_e, k_dim, 1});
    h_sB[g] = cutlass::make_cute_packed_stride(GroupedStrideB{}, {n_dim, k_dim, 1});
    h_sC[g] = cutlass::make_cute_packed_stride(GroupedStrideC{}, {m_e, n_dim, 1});
    h_sD[g] = cutlass::make_cute_packed_stride(GroupedStrideD{}, {m_e, n_dim, 1});

    h_lSFA[g] = GroupedBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(m_e, n_dim, k_dim, 1));
    h_lSFB[g] = GroupedBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(m_e, n_dim, k_dim, 1));

    h_alpha_vals[g] = alphas ? alphas[e] : 1.0f;
    h_alpha_ptrs[g] = d_alpha_vals + g;
  }

  /* Single async H2D copy for all grouped metadata arrays. */
  if (cudaMemcpyAsync(slot.dev_buf, slot.host_buf, slot.host_bytes, cudaMemcpyHostToDevice, stream) !=
      cudaSuccess) {
    clear_cuda_error();
    return -14;
  }

  const int32_t rc = use_large
      ? execute_grouped_gemm_op<GroupedLargeGemm>(stream, slot, active_groups, alphas != nullptr, hw_info)
      : execute_grouped_gemm_op<GroupedSmallGemm>(stream, slot, active_groups, alphas != nullptr, hw_info);

  /* Always record event after enqueuing H2D/kernel work so slot buffers are never overwritten in-flight. */
  if (cudaEventRecord(slot.done_event, stream) == cudaSuccess) {
    slot.event_recorded = true;
  } else {
    clear_cuda_error();
  }
  return rc;
}

}  // namespace nvfp4_sm120
#endif /* LOOM_HAS_CUTLASS_SM120 && CUTLASS_ARCH_MMA_SM120_SUPPORTED */

}  // namespace loom_cuda_detail

using namespace loom_cuda_detail;

extern "C" {

int32_t loom_cuda_probe_device(int32_t device_id, LoomCudaDeviceInfo* out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->device_id = device_id;

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
    clear_cuda_error();
    return -2;
  }
  out_info->sm_major = prop.major;
  out_info->sm_minor = prop.minor;
  out_info->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
  std::snprintf(out_info->name, sizeof(out_info->name), "%.127s", prop.name);

  /* Probe WSL2 WDDM support for Stream Memory Operations (cuStreamWaitValue64). */
  int can_mem_ops = 0;
  if (cuInit(0) == CUDA_SUCCESS) {
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, device_id) == CUDA_SUCCESS) {
      cuDeviceGetAttribute(&can_mem_ops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, cu_dev);
    }
  }
  out_info->can_use_stream_mem_ops = (can_mem_ops != 0);
  return 0;
}

int32_t loom_cuda_host_register(void* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return -1;
  cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
  if (err != cudaSuccess) {
    clear_cuda_error();
    err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
      clear_cuda_error();
      return -static_cast<int32_t>(err);
    }
  }
  return 0;
}

int32_t loom_cuda_host_unregister(void* ptr) {
  if (!ptr) return 0;
  cudaError_t err = cudaHostUnregister(ptr);
  if (err != cudaSuccess) {
    clear_cuda_error();
    return -static_cast<int32_t>(err);
  }
  return 0;
}

int32_t loom_cuda_host_get_device_ptr(const void* host_ptr, void** out_dev_ptr) {
  if (!host_ptr || !out_dev_ptr) return -1;
  *out_dev_ptr = nullptr;
  cudaError_t err = cudaHostGetDevicePointer(out_dev_ptr, const_cast<void*>(host_ptr), 0);
  if (err != cudaSuccess) {
    clear_cuda_error();
    return -static_cast<int32_t>(err);
  }
  return 0;
}

size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim) {
  return compute_sf_bytes(rows, k_dim);
}

int32_t loom_cuda_swizzle_e4m3_scales(
    void* stream,
    const void* linear_scales,
    void* swizzled_scales,
    int32_t rows,
    int32_t k_dim) {
  if (!linear_scales || !swizzled_scales || rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) {
    return -1;
  }

  const int32_t k_sf = k_dim / 16;
  const int32_t k_tiles = (k_sf + 3) / 4;
  const size_t total_bytes = compute_sf_bytes(rows, k_dim);
  const size_t total_words_64 = total_bytes / 4ULL;
  if (total_words_64 == 0 || total_words_64 > std::numeric_limits<uint32_t>::max()) {
    return -2;
  }
  const uint32_t total_words = static_cast<uint32_t>(total_words_64);

  constexpr uint32_t kThreads = 256;
  const uint32_t blocks = (total_words + kThreads - 1u) / kThreads;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

  const bool aligned_in = ((reinterpret_cast<uintptr_t>(linear_scales) & 3ULL) == 0);
  const bool aligned_out = ((reinterpret_cast<uintptr_t>(swizzled_scales) & 3ULL) == 0);
  const bool fast_u32 = ((k_sf % 4) == 0) && aligned_in && aligned_out;

  if (fast_u32) {
    swizzle_e4m3_scales_u32_kernel<<<blocks, kThreads, 0, cu_stream>>>(
        static_cast<const uint32_t*>(linear_scales),
        static_cast<uint32_t*>(swizzled_scales),
        rows,
        k_tiles,
        total_words);
  } else {
    swizzle_e4m3_scales_generic_kernel<<<blocks, kThreads, 0, cu_stream>>>(
        static_cast<const uint8_t*>(linear_scales),
        static_cast<uint8_t*>(swizzled_scales),
        rows,
        k_sf,
        k_tiles,
        total_words,
        aligned_out);
  }

  cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_swizzle_e4m3_scales_grouped(
    void* stream,
    const void* linear_scales,
    void* swizzled_scales,
    const int32_t* group_offsets,
    int32_t num_groups,
    int32_t k_dim) {
  if (num_groups < 0 || k_dim <= 0 || (k_dim % 16) != 0) return -1;
  if (num_groups == 0) return 0;
  if (!linear_scales || !swizzled_scales || !group_offsets) return -1;
  if (group_offsets[0] != 0) return -1;

  const int32_t k_sf = k_dim / 16;
  const int32_t k_tiles = (k_sf + 3) / 4;

  SwizzleScratchRing::Lease lease = swizzle_ring().acquire();
  SwizzleSlot& slot = *lease.slot;
  slot.scratch_descs.clear();

  uint64_t out_word_cursor = 0;
  uint32_t max_words = 0;

  for (int32_t g = 0; g < num_groups; ++g) {
    const int32_t m_g = group_offsets[g + 1] - group_offsets[g];
    if (m_g < 0) return -1;
    if (m_g == 0) continue;
    const size_t words_64 = compute_sf_bytes(m_g, k_dim) / 4ULL;
    if (words_64 == 0 || words_64 > std::numeric_limits<uint32_t>::max()) return -2;
    const uint32_t words = static_cast<uint32_t>(words_64);
    slot.scratch_descs.push_back({group_offsets[g], m_g, words, 0u, out_word_cursor});
    out_word_cursor += words;
    if (words > max_words) max_words = words;
  }

  if (slot.scratch_descs.empty()) return 0;
  if (slot.scratch_descs.size() > 65535u) return -2;

  if (!slot.ensure(slot.scratch_descs.size())) {
    return -11;
  }
  const size_t copy_bytes = slot.scratch_descs.size() * sizeof(GroupSwizzleDesc);
  std::memcpy(slot.host_buf, slot.scratch_descs.data(), copy_bytes);

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  cudaError_t err = cudaMemcpyAsync(slot.dev_buf, slot.host_buf, copy_bytes, cudaMemcpyHostToDevice, cu_stream);
  if (err != cudaSuccess) {
    clear_cuda_error();
    return -static_cast<int32_t>(err);
  }

  constexpr uint32_t kThreads = 256;
  dim3 grid((max_words + kThreads - 1u) / kThreads, static_cast<uint32_t>(slot.scratch_descs.size()), 1);
  const bool aligned_in = ((reinterpret_cast<uintptr_t>(linear_scales) & 3ULL) == 0);
  const bool aligned_out = ((reinterpret_cast<uintptr_t>(swizzled_scales) & 3ULL) == 0);
  const bool fast_in_u32 = ((k_sf % 4) == 0) && aligned_in;

  swizzle_e4m3_scales_grouped_kernel<<<grid, kThreads, 0, cu_stream>>>(
      static_cast<const uint8_t*>(linear_scales),
      static_cast<uint8_t*>(swizzled_scales),
      slot.dev_buf,
      k_sf,
      k_tiles,
      fast_in_u32,
      aligned_out);

  err = cudaGetLastError();
  if (cudaEventRecord(slot.done_event, cu_stream) == cudaSuccess) {
    slot.event_recorded = true;
  } else {
    clear_cuda_error();
  }
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_swizzle_e4m3_scales_inplace_batch(
    void* stream,
    void* const* ptrs,
    int32_t num_ptrs,
    int32_t rows,
    int32_t k_dim) {
  if (num_ptrs < 0 || rows <= 0 || k_dim <= 0) return -1;
  if (num_ptrs == 0) return 0;
  if (!ptrs) return -1;
  if ((rows % 128) != 0 || (k_dim % 64) != 0) return -2;
  if (num_ptrs > 65535) return -2; /* Match CUDA maxGridSize.y limit before allocating/copying. */

  const int32_t m_tiles = rows / 128;
  const int32_t k_tiles = k_dim / 64;
  const size_t smem_bytes = static_cast<size_t>(k_tiles) * 128ULL * sizeof(uint32_t);
  if (smem_bytes > 48ULL * 1024ULL) return -2; /* Keep within guaranteed 48 KiB default smem. */

  for (int32_t i = 0; i < num_ptrs; ++i) {
    if (!ptrs[i] || ((reinterpret_cast<uintptr_t>(ptrs[i]) & 3ULL) != 0)) return -2;
  }

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  const dim3 grid(static_cast<uint32_t>(m_tiles), static_cast<uint32_t>(num_ptrs), 1);
  if (num_ptrs <= kInlineSwizzlePtrs) {
    /* Pass small pointer batches by value via __grid_constant__ so compute_stream never
     * serializes behind the H2D copy queue carrying concurrent expert weight transfers. */
    InlineSwizzlePtrs meta{};
    for (int32_t i = 0; i < num_ptrs; ++i) {
      meta.ptrs[i] = static_cast<uint32_t*>(ptrs[i]);
    }
    swizzle_e4m3_scales_inplace_batch_inline_kernel<<<grid, 256, smem_bytes, cu_stream>>>(meta, k_tiles);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
  }

  BatchSwizzlePtrRing::Lease lease = batch_swizzle_ptr_ring().acquire();
  BatchSwizzlePtrSlot& slot = *lease.slot;
  if (!slot.ensure(static_cast<size_t>(num_ptrs))) return -11;

  for (int32_t i = 0; i < num_ptrs; ++i) {
    slot.host_buf[i] = static_cast<uint32_t*>(ptrs[i]);
  }

  cudaError_t err = cudaMemcpyAsync(slot.dev_buf, slot.host_buf,
                                    static_cast<size_t>(num_ptrs) * sizeof(uint32_t*),
                                    cudaMemcpyHostToDevice, cu_stream);
  if (err != cudaSuccess) {
    clear_cuda_error();
    return -static_cast<int32_t>(err);
  }

  swizzle_e4m3_scales_inplace_batch_kernel<<<grid, 256, smem_bytes, cu_stream>>>(
      slot.dev_buf, k_tiles);
  err = cudaGetLastError();
  if (cudaEventRecord(slot.done_event, cu_stream) == cudaSuccess) {
    slot.event_recorded = true;
  } else {
    clear_cuda_error();
  }
  return (err == cudaSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t loom_cuda_nvfp4_gemm(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* weight_nvfp4,
    const void* weight_scales_swizzled,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    void* out_bf16) {
  if (m < 0 || n <= 0 || k <= 0) return -1;
  if (m == 0) return 0;
  if (!act_nvfp4 || !act_scales_swizzled || !weight_nvfp4 || !weight_scales_swizzled || !out_bf16) {
    return -1;
  }
  if ((k % 32) != 0 || (n % 8) != 0) {
    return -2;
  }
  if (!is_aligned_16(act_nvfp4) || !is_aligned_16(act_scales_swizzled) ||
      !is_aligned_16(weight_nvfp4) || !is_aligned_16(weight_scales_swizzled) ||
      !is_aligned_16(out_bf16)) {
    return -2;
  }

#if defined(LOOM_HAS_CUTLASS_SM120) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  if (m <= 64 || k < 256) {
    return nvfp4_sm120::launch_single_gemm<nvfp4_sm120::SingleSmallGemm>(
        cu_stream, act_nvfp4, act_scales_swizzled, weight_nvfp4, weight_scales_swizzled,
        m, n, k, alpha, out_bf16);
  }
  return nvfp4_sm120::launch_single_gemm<nvfp4_sm120::SingleLargeGemm>(
      cu_stream, act_nvfp4, act_scales_swizzled, weight_nvfp4, weight_scales_swizzled,
      m, n, k, alpha, out_bf16);
#else
  (void)stream;
  (void)alpha;
  return -99;
#endif
}

int32_t loom_cuda_nvfp4_grouped_gemm(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* weights_nvfp4,
    const void* weight_scales_swizzled,
    const float* alphas,
    const int32_t* expert_offsets,
    int32_t num_experts,
    int32_t n_dim,
    int32_t k_dim,
    void* out_bf16) {
  if (num_experts < 0 || n_dim <= 0 || k_dim <= 0) return -1;
  if (num_experts == 0) return 0;
  if (!weights_nvfp4 || !weight_scales_swizzled) return -1;
  if ((k_dim % 32) != 0 || (n_dim % 8) != 0) return -2;

#if defined(LOOM_HAS_CUTLASS_SM120) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  const size_t w_stride_bytes = static_cast<size_t>(n_dim) * static_cast<size_t>(k_dim / 2);
  const size_t sf_stride_bytes = compute_sf_bytes(n_dim, k_dim);
  if (sf_stride_bytes == 0) return -1;

  const auto* w_base = static_cast<const uint8_t*>(weights_nvfp4);
  const auto* sf_base = static_cast<const uint8_t*>(weight_scales_swizzled);

  return nvfp4_sm120::launch_grouped_gemm_impl(
      static_cast<cudaStream_t>(stream),
      act_nvfp4,
      act_scales_swizzled,
      [w_base, w_stride_bytes](int32_t e) -> const void* {
        return w_base + static_cast<size_t>(e) * w_stride_bytes;
      },
      [sf_base, sf_stride_bytes](int32_t e) -> const void* {
        return sf_base + static_cast<size_t>(e) * sf_stride_bytes;
      },
      alphas,
      expert_offsets,
      num_experts,
      n_dim,
      k_dim,
      out_bf16);
#else
  (void)stream;
  (void)act_nvfp4;
  (void)act_scales_swizzled;
  (void)alphas;
  (void)expert_offsets;
  (void)out_bf16;
  return -99;
#endif
}

int32_t loom_cuda_nvfp4_grouped_gemm_ptrs(
    void* stream,
    const void* act_nvfp4,
    const void* act_scales_swizzled,
    const void* const* weight_ptrs,
    const void* const* weight_scale_ptrs,
    const float* alphas,
    const int32_t* expert_offsets,
    int32_t num_experts,
    int32_t n_dim,
    int32_t k_dim,
    void* out_bf16) {
  if (num_experts < 0 || n_dim <= 0 || k_dim <= 0) return -1;
  if (num_experts == 0) return 0;
  if (!weight_ptrs || !weight_scale_ptrs) return -1;

#if defined(LOOM_HAS_CUTLASS_SM120) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  return nvfp4_sm120::launch_grouped_gemm_impl(
      static_cast<cudaStream_t>(stream),
      act_nvfp4,
      act_scales_swizzled,
      [weight_ptrs](int32_t e) -> const void* { return weight_ptrs[e]; },
      [weight_scale_ptrs](int32_t e) -> const void* { return weight_scale_ptrs[e]; },
      alphas,
      expert_offsets,
      num_experts,
      n_dim,
      k_dim,
      out_bf16);
#else
  (void)stream;
  (void)act_nvfp4;
  (void)act_scales_swizzled;
  (void)alphas;
  (void)expert_offsets;
  (void)out_bf16;
  return -99;
#endif
}

}  // extern "C"

namespace loom_kernel_cuda {

void release_cutlass_nvfp4_scratch() {
  for (auto& s : loom_cuda_detail::batch_swizzle_ptr_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
  for (auto& s : loom_cuda_detail::swizzle_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
#if defined(LOOM_HAS_CUTLASS_SM120) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  for (auto& s : loom_cuda_detail::nvfp4_sm120::single_workspace_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
  for (auto& s : loom_cuda_detail::nvfp4_sm120::grouped_ring().slots) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.destroy();
  }
#endif
  loom_cuda_detail::clear_cuda_error();
}

}  // namespace loom_kernel_cuda
