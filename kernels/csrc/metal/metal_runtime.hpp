#ifndef LOOM_KERNEL_METAL_RUNTIME_HPP
#define LOOM_KERNEL_METAL_RUNTIME_HPP

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "loom_device_ops.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom_kernel_metal {

struct BufferBinding {
  id<MTLBuffer> buffer = nil;
  NSUInteger offset = 0;
  size_t remaining = 0;
};

struct MetalStream {
  id<MTLCommandQueue> queue = nil;
  id<MTLCommandBuffer> cmd_buf = nil;
  id<MTLCommandBuffer> last_async_cmd = nil;
  id<MTLComputeCommandEncoder> compute_enc = nil;
  id<MTLComputePipelineState> last_pso = nil;
  id<MTLSharedEvent> shared_event = nil;
  uint64_t sync_val = 0;
  uint32_t encoded_ops = 0;
  uint32_t concurrent_depth = 0;
  bool concurrent_mode = false;
  bool need_barrier = false;

  /* Mechanism #2: Bounded UMA atomic-spin gate for pre-submitted command buffers. */
  id<MTLBuffer> gate_buf = nil;
  std::atomic<uint32_t>* gate_ptr = nullptr;
  uint32_t gate_gen = 0;
  bool gate_armed = false;

  /* Lazy internal workspace (~417 KiB) for multi-TG split-histogram QSA radix select (T<=16, ng>=8192). */
  id<MTLBuffer> qsa_radix_ws = nil;
  size_t qsa_radix_ws_bytes = 0;

  void init_sync_buffers(id<MTLDevice> dev);
  void release_sync_buffers();
  id<MTLBuffer> ensure_qsa_radix_ws(id<MTLDevice> dev, size_t bytes);
  void ensure_cmd_buf();
  id<MTLComputeCommandEncoder> ensure_compute_encoder();
  void end_compute_encoder();
  void before_dispatch(id<MTLComputeCommandEncoder> enc);
  void after_dispatch(id<MTLComputeCommandEncoder> enc);
  void concurrent_begin();
  void concurrent_barrier();
  void concurrent_end();
  void flush_async();
  int32_t sync();
};

struct MetalEvent {
  id<MTLCommandBuffer> tracked_cmd = nil;
  id<MTLSharedEvent> shared_event = nil;
  uint64_t target_val = 0;
  bool pending = false;
};

class MetalRuntime {
 public:
  static MetalRuntime& instance();

  bool ensure_initialized();
  id<MTLDevice> device() const { return device_; }
  bool has_mpp() const { return has_mpp_; }
  MetalStream* default_stream() { return &default_stream_; }

  /* Zero-copy shared UMA allocation & host pointer wrapping */
  void* alloc_shared(size_t bytes);
  void free_shared(void* ptr);
  bool register_host_nocopy(void* ptr, size_t bytes);
  void unregister_host_nocopy(void* ptr);

  /* Resolve any device/UMA pointer (including interior offsets) to (MTLBuffer, byte_offset). */
  bool resolve_ptr(const void* ptr, BufferBinding& out) const;

  /* Get compiled compute pipeline state by MSL kernel function name. */
  id<MTLComputePipelineState> pipeline(const char* name);

  /* Temporary shared staging ring for small host->device copies while GPU stream is active. */
  bool copy_h2d_staged(MetalStream* s, void* dst, const void* src, size_t bytes);

  /* Deferred buffer retirement for unretained command buffers (0 overhead on steady-state decode!). */
  void retire_buffer(id<MTLBuffer> buf);
  void on_cmd_buf_begin();
  void on_cmd_buf_sync_done(id<MTLCommandBuffer> cb, bool waited_cb = false);
  void on_cmd_buf_async_commit(id<MTLCommandBuffer> cb);
  bool has_retired() const { return has_retired_.load(std::memory_order_acquire); }

  uint64_t recommended_max_vram() const;
  uint64_t current_allocated_vram() const;
  std::string device_name() const;

 private:
  MetalRuntime() = default;
  ~MetalRuntime();

  struct AllocRec {
    id<MTLBuffer> buffer = nil;
    size_t size = 0;
    bool owned = true;
  };

  mutable std::shared_mutex alloc_mu_;
  std::map<uintptr_t, AllocRec> allocs_; /* base_addr -> AllocRec */
  std::atomic<uint64_t> alloc_epoch_{1};

  std::mutex init_mu_;
  bool initialized_ = false;
  bool init_failed_ = false;
  bool has_mpp_ = false;
  id<MTLDevice> device_ = nil;
  id<MTLLibrary> library_ = nil;
  MetalStream default_stream_{};

  std::mutex pipe_mu_;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
  std::unordered_map<const char*, id<MTLComputePipelineState>> ptr_pipelines_;

  /* Small circular staging buffer (4 MiB) for async small H2D copies inside active command buffers. */
  static constexpr size_t kStageBytes = 4ULL * 1024 * 1024;
  std::mutex stage_mu_;
  id<MTLBuffer> stage_buf_ = nil;
  size_t stage_off_ = 0;

  /* Safe deferred retirement of replaced/freed MTLBuffers while unretained command buffers are active. */
  std::mutex retire_mu_;
  std::vector<id<MTLBuffer>> retired_bufs_;
  std::vector<id<MTLCommandBuffer>> recent_synced_cbs_;
  std::atomic<bool> has_retired_{false};
  std::atomic<uint32_t> open_cmds_{0};
  std::atomic<uint32_t> inflight_async_{0};
  void try_drain_retired();
};

MetalStream* resolve_stream(void* stream_handle);
MetalStream* current_tls_encoder_stream();

}  // namespace loom_kernel_metal

#endif /* LOOM_KERNEL_METAL_RUNTIME_HPP */
