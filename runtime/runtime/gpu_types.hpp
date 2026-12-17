#ifndef LOOM_RUNTIME_GPU_TYPES_HPP
#define LOOM_RUNTIME_GPU_TYPES_HPP

#include "loader/expert_view.hpp"
#include "loom_cuda_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace loom::runtime {

/* ============================================================================
 * Pure-C11 CUDA RAII Buffer & Weight Primitives (Zero <cuda_runtime.h> headers!)
 * Model-agnostic runtime foundation shared across all Loom model implementations.
 * ============================================================================ */

struct DevBuf {
  void* ptr = nullptr;
  void* host_ptr = nullptr; /* Non-null when allocated via ShuttleKV mapped pinned host memory */
  size_t bytes = 0;
  uint64_t* tracker = nullptr;
  bool borrowed = false; /* True when pointing into a ShuttlePager LayerBlob (L1 permanent or ping-pong ring). */
  bool host_mapped = false;

  DevBuf() = default;
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  DevBuf(DevBuf&& o) noexcept
      : ptr(o.ptr), host_ptr(o.host_ptr), bytes(o.bytes), tracker(o.tracker),
        borrowed(o.borrowed), host_mapped(o.host_mapped) {
    o.ptr = nullptr;
    o.host_ptr = nullptr;
    o.bytes = 0;
    o.tracker = nullptr;
    o.borrowed = false;
    o.host_mapped = false;
  }

  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      host_ptr = o.host_ptr;
      bytes = o.bytes;
      tracker = o.tracker;
      borrowed = o.borrowed;
      host_mapped = o.host_mapped;
      o.ptr = nullptr;
      o.host_ptr = nullptr;
      o.bytes = 0;
      o.tracker = nullptr;
      o.borrowed = false;
      o.host_mapped = false;
    }
    return *this;
  }

  void reset() {
    if (ptr && !borrowed) {
      if (host_mapped) {
        loom_cuda_host_free(host_ptr ? host_ptr : ptr);
      } else {
        loom_cuda_free(ptr);
      }
      if (tracker && *tracker >= bytes) *tracker -= bytes;
    }
    ptr = nullptr;
    host_ptr = nullptr;
    bytes = 0;
    borrowed = false;
    host_mapped = false;
  }

  struct DetachedHostBuf {
    void* host_ptr = nullptr;
    size_t bytes = 0;
  };

  /* Transfer ownership of a host-mapped allocation out of DevBuf without synchronously
   * invoking loom_cuda_host_free() (caller must eventually call loom_cuda_host_free(host_ptr)). */
  DetachedHostBuf detach_host_mapped() noexcept {
    if (!ptr || borrowed || !host_mapped) return {};
    DetachedHostBuf out{host_ptr ? host_ptr : ptr, bytes};
    if (tracker && *tracker >= bytes) *tracker -= bytes;
    ptr = nullptr;
    host_ptr = nullptr;
    bytes = 0;
    tracker = nullptr;
    borrowed = false;
    host_mapped = false;
    return out;
  }

  void bind_borrowed(void* base, size_t offset, size_t nbytes) {
    if (ptr && !borrowed) {
      reset();
    }
    ptr = (base && nbytes > 0) ? (static_cast<uint8_t*>(base) + offset) : nullptr;
    host_ptr = nullptr;
    bytes = (base && nbytes > 0) ? nbytes : 0;
    tracker = nullptr;
    borrowed = true;
    host_mapped = false;
  }

  bool alloc(size_t n, uint64_t* vram_tracker = nullptr) {
    if (n == 0) {
      reset();
      return true;
    }
    if (ptr && !borrowed && !host_mapped && bytes >= n) return true;
    reset();
    if (loom_cuda_malloc(&ptr, n) != 0) {
      ptr = nullptr;
      bytes = 0;
      return false;
    }
    host_ptr = nullptr;
    bytes = n;
    tracker = vram_tracker;
    borrowed = false;
    host_mapped = false;
    if (tracker) *tracker += bytes;
    return true;
  }

  /* Zero-copy UVA mapped host-pinned allocation for ShuttleKV L2 spillover (1M+ ctx on 24/32GB GPUs!). */
  bool alloc_host_mapped(size_t n, uint64_t* host_tracker = nullptr) {
    if (n == 0) {
      reset();
      return true;
    }
    if (ptr && !borrowed && host_mapped && bytes >= n) return true;
    reset();
    void* hp = nullptr;
    void* dp = nullptr;
    if (loom_cuda_host_alloc_mapped(&hp, &dp, n) != 0 || !hp || !dp) {
      ptr = nullptr;
      host_ptr = nullptr;
      bytes = 0;
      return false;
    }
    host_ptr = hp;
    ptr = dp;
    bytes = n;
    tracker = host_tracker;
    borrowed = false;
    host_mapped = true;
    if (tracker) *tracker += bytes;
    return true;
  }

  bool upload(const void* src, size_t n, uint64_t* vram_tracker = nullptr) {
    if (!alloc(n, vram_tracker)) return false;
    if (n == 0) return true;
    return loom_cuda_memcpy_h2d(nullptr, ptr, src, n) == 0 && loom_cuda_stream_sync(nullptr) == 0;
  }
};

/* Pinned host buffer (automatic fallback to pageable vector in CPU-only builds). */
struct PinnedHostBuf {
  void* pinned = nullptr;
  size_t cap = 0;
  std::vector<uint8_t> fallback;

  PinnedHostBuf() = default;
  ~PinnedHostBuf() { reset(); }
  PinnedHostBuf(const PinnedHostBuf&) = delete;
  PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

  PinnedHostBuf(PinnedHostBuf&& o) noexcept
      : pinned(o.pinned), cap(o.cap), fallback(std::move(o.fallback)) {
    o.pinned = nullptr;
    o.cap = 0;
  }

  PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept {
    if (this != &o) {
      reset();
      pinned = o.pinned;
      cap = o.cap;
      fallback = std::move(o.fallback);
      o.pinned = nullptr;
      o.cap = 0;
    }
    return *this;
  }

  void reset() {
    if (pinned) {
      loom_cuda_host_free(pinned);
      pinned = nullptr;
      cap = 0;
    }
    fallback.clear();
  }

  bool ensure(size_t bytes) {
    if (bytes == 0) return true;
    if (pinned && cap >= bytes) return true;
    if (!pinned && fallback.size() >= bytes) return true;
    reset();
    const size_t alloc_b = std::max<size_t>(bytes, 4096);
    if (loom_cuda_host_alloc(&pinned, alloc_b) == 0 && pinned) {
      cap = alloc_b;
      return true;
    }
    pinned = nullptr;
    cap = 0;
    fallback.resize(alloc_b);
    return true;
  }

  uint8_t* data() { return pinned ? static_cast<uint8_t*>(pinned) : fallback.data(); }
  const uint8_t* data() const { return pinned ? static_cast<const uint8_t*>(pinned) : fallback.data(); }

  template <typename T>
  T* as() {
    return reinterpret_cast<T*>(pinned ? pinned : fallback.data());
  }

  template <typename T>
  const T* as() const {
    return reinterpret_cast<const T*>(pinned ? pinned : fallback.data());
  }
};

/* Zero-copy UVA mapped pinned host buffer (accessible directly by GPU kernels over PCIe). */
struct MappedHostBuf {
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  size_t bytes = 0;

  MappedHostBuf() = default;
  ~MappedHostBuf() { reset(); }
  MappedHostBuf(const MappedHostBuf&) = delete;
  MappedHostBuf& operator=(const MappedHostBuf&) = delete;

  MappedHostBuf(MappedHostBuf&& o) noexcept : host_ptr(o.host_ptr), dev_ptr(o.dev_ptr), bytes(o.bytes) {
    o.host_ptr = nullptr;
    o.dev_ptr = nullptr;
    o.bytes = 0;
  }

  MappedHostBuf& operator=(MappedHostBuf&& o) noexcept {
    if (this != &o) {
      reset();
      host_ptr = o.host_ptr;
      dev_ptr = o.dev_ptr;
      bytes = o.bytes;
      o.host_ptr = nullptr;
      o.dev_ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }

  void reset() {
    if (host_ptr) {
      loom_cuda_host_free(host_ptr);
      host_ptr = nullptr;
      dev_ptr = nullptr;
      bytes = 0;
    }
  }

  bool alloc(size_t nbytes) {
    reset();
    if (nbytes == 0) return true;
    if (loom_cuda_host_alloc_mapped(&host_ptr, &dev_ptr, nbytes) != 0) return false;
    bytes = nbytes;
    return true;
  }
};

/* Quantized NVFP4 GPU weight (4-bit data + Sm1xxBlkScaledConfig swizzled E4M3 scales). */
struct Nvfp4GpuWeight {
  DevBuf weight;
  DevBuf scale_swizzled;
  float weight_scale_2 = 1.0f;
  float input_scale = 1.0f;
  int32_t out_n = 0;
  int32_t in_k = 0;

  loader::QuantizedWeightSlice as_slice() const noexcept {
    loader::QuantizedWeightSlice s{};
    s.data = weight.ptr;
    s.scales = scale_swizzled.ptr;
    s.scale2 = weight_scale_2;
    s.input_scale = input_scale;
    s.data_bytes = weight.bytes;
    s.scale_bytes = scale_swizzled.bytes;
    s.out_features = out_n;
    s.in_features = in_k;
    s.quant_dtype = loader::QuantDtype::kNvfp4E2M1;
    return s;
  }
};

/* 2D Dense projection weight stored as BF16 or row-wise FP8 E4M3 (with per-row F32 scales). */
struct DenseLinearWeight {
  DevBuf bf16;
  DevBuf fp8;
  DevBuf fp8_scales;
  int32_t out_n = 0;
  int32_t in_k = 0;
  bool is_fp8() const { return fp8.ptr != nullptr; }

  loader::QuantizedWeightSlice as_slice() const noexcept {
    loader::QuantizedWeightSlice s{};
    if (is_fp8()) {
      s.data = fp8.ptr;
      s.scales = fp8_scales.ptr;
      s.data_bytes = fp8.bytes;
      s.scale_bytes = fp8_scales.bytes;
      s.quant_dtype = loader::QuantDtype::kFp8E4M3;
    } else {
      s.data = bf16.ptr;
      s.data_bytes = bf16.bytes;
      s.quant_dtype = loader::QuantDtype::kBf16;
    }
    s.out_features = out_n;
    s.in_features = in_k;
    return s;
  }
};

/* Absorbed MLA kv_b_proj: BF16 [H, NOPE+VDIM, KV_RANK] or split row-wise FP8 E4M3:
 *   w_uk_t_fp8: [H, KV_RANK, NOPE] (pre-transposed per head so q_nope @ W_uk is coalesced transB=true)
 *   w_uv_fp8:   [H, VDIM, KV_RANK] (coalesced transB=true for out_lat @ W_uv^T) */
struct KvBProjWeight {
  DevBuf bf16;
  DevBuf w_uk_t_fp8;
  DevBuf w_uk_t_scales;
  DevBuf w_uv_fp8;
  DevBuf w_uv_scales;
  bool is_fp8() const { return w_uk_t_fp8.ptr != nullptr && w_uv_fp8.ptr != nullptr; }
};

inline uint16_t f32_to_bf16_rn_host(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

inline float read_f32_scalar(const void* ptr) {
  float v = 1.0f;
  std::memcpy(&v, ptr, sizeof(float));
  return v;
}

}  // namespace loom::runtime

#endif /* LOOM_RUNTIME_GPU_TYPES_HPP */
