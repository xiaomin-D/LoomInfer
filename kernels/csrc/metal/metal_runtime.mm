#include "metal_runtime.hpp"
#include "metal_shaders_embed.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace loom_kernel_metal {

namespace {

static thread_local MetalStream* g_tls_enc_stream = nullptr;

inline size_t align_up_page(size_t n) {
  const size_t ps = static_cast<size_t>(::getpagesize());
  return (n + ps - 1ULL) & ~(ps - 1ULL);
}

}  // namespace

void MetalStream::init_sync_buffers(id<MTLDevice> dev) {
  if (!dev) return;
  if (!gate_buf) {
    gate_buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (gate_buf) {
      std::memset([gate_buf contents], 0, 256);
      gate_ptr = reinterpret_cast<std::atomic<uint32_t>*>([gate_buf contents]);
      gate_gen = 0;
      gate_armed = false;
    }
  }
}

void MetalStream::release_sync_buffers() {
  if (gate_armed && gate_ptr) {
    gate_ptr->store(gate_gen << 20, std::memory_order_release);
    gate_armed = false;
  }
  gate_ptr = nullptr;
  gate_buf = nil;
  if (qsa_radix_ws) {
    MetalRuntime::instance().retire_buffer(qsa_radix_ws);
    qsa_radix_ws = nil;
    qsa_radix_ws_bytes = 0;
  }
}

id<MTLBuffer> MetalStream::ensure_qsa_radix_ws(id<MTLDevice> dev, size_t bytes) {
  if (qsa_radix_ws && qsa_radix_ws_bytes >= bytes) return qsa_radix_ws;
  if (!dev || bytes == 0) return nil;
  if (qsa_radix_ws) {
    MetalRuntime::instance().retire_buffer(qsa_radix_ws);
    qsa_radix_ws = nil;
    qsa_radix_ws_bytes = 0;
  }
  qsa_radix_ws = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (qsa_radix_ws) qsa_radix_ws_bytes = bytes;
  return qsa_radix_ws;
}

void MetalStream::ensure_cmd_buf() {
  if (!cmd_buf && queue) {
    cmd_buf = [queue commandBufferWithUnretainedReferences];
    if (cmd_buf) {
      MetalRuntime::instance().on_cmd_buf_begin();
      encoded_ops = 0;
    }
  }
}

id<MTLComputeCommandEncoder> MetalStream::ensure_compute_encoder() {
  ensure_cmd_buf();
  if (!compute_enc && cmd_buf) {
    compute_enc = concurrent_mode
                      ? [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                      : [cmd_buf computeCommandEncoder];
    last_pso = nil;
    need_barrier = false;
  }
  if (compute_enc) g_tls_enc_stream = this;
  return compute_enc;
}

void MetalStream::end_compute_encoder() {
  if (compute_enc) {
    [compute_enc endEncoding];
    compute_enc = nil;
  }
  last_pso = nil;
  need_barrier = false;
  if (g_tls_enc_stream == this) g_tls_enc_stream = nullptr;
}

void MetalStream::before_dispatch(id<MTLComputeCommandEncoder>) {}

void MetalStream::after_dispatch(id<MTLComputeCommandEncoder>) {
  if (concurrent_mode) need_barrier = true;
}

void MetalStream::concurrent_begin() {
  if (++concurrent_depth > 1u) return;
  end_compute_encoder();
  concurrent_mode = true;
  (void)ensure_compute_encoder();
}

void MetalStream::concurrent_barrier() {
  if (concurrent_mode && compute_enc && need_barrier) {
    [compute_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    need_barrier = false;
  }
}

void MetalStream::concurrent_end() {
  if (concurrent_depth == 0u) return;
  if (--concurrent_depth == 0u) {
    end_compute_encoder();
    concurrent_mode = false;
  }
}

void MetalStream::flush_async() {
  end_compute_encoder();
  concurrent_depth = 0;
  concurrent_mode = false;
  if (cmd_buf) {
    id<MTLCommandBuffer> cb = cmd_buf;
    cmd_buf = nil;
    encoded_ops = 0;
    last_async_cmd = cb;
    MetalRuntime::instance().on_cmd_buf_async_commit(cb);
    [cb commit];
  }
}

int32_t MetalStream::sync() {
  if (gate_armed && gate_ptr) {
    gate_ptr->store(gate_gen << 20, std::memory_order_release);
    gate_armed = false;
  }
  if (cmd_buf) {
    end_compute_encoder();
    concurrent_depth = 0;
    concurrent_mode = false;
    id<MTLCommandBuffer> cb = cmd_buf;
    cmd_buf = nil;
    last_async_cmd = nil;
    encoded_ops = 0;
    auto& rt = MetalRuntime::instance();
    bool waited_cb = false;
    if (shared_event) {
      /* Hardware-coherent MTLSharedEvent signal flushes ALL Compute + Blit writes to CPU-visible UMA
       * BEFORE incrementing signaledValue! Wall-clock 60 ms yield spin catches 0.01..50 ms decode/verify
       * CBs in ~104 us without [cb waitUntilCompleted]'s Mach IPC wakeup (~246 us) and zero stale reads. */
      const uint64_t target = ++sync_val;
      [cb encodeSignalEvent:shared_event value:target];
      [cb commit];
      constexpr uint64_t kMaxSpinNs = 60000000ULL;
      const uint64_t t_spin0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      uint32_t iters = 0;
      while (shared_event.signaledValue < target) {
        if ((iters & 4095u) == 4095u) {
          if ([cb status] >= MTLCommandBufferStatusCompleted) break;
          if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_spin0 >= kMaxSpinNs) break;
        }
#if defined(__aarch64__) || defined(__arm64__)
        __asm__ volatile("yield");
#endif
        ++iters;
      }
      if (shared_event.signaledValue < target) {
        [cb waitUntilCompleted];
        waited_cb = true;
      }
    } else {
      [cb commit];
      [cb waitUntilCompleted];
      waited_cb = true;
    }
    rt.on_cmd_buf_sync_done(cb, waited_cb);
    if ([cb status] == MTLCommandBufferStatusError) {
      NSError* err = [cb error];
      std::fprintf(stderr, "[Loom][Metal] CommandBuffer error: %s\n",
                   err ? [[err localizedDescription] UTF8String] : "unknown");
      return -1;
    }
  } else if (last_async_cmd) {
    end_compute_encoder();
    id<MTLCommandBuffer> cb = last_async_cmd;
    last_async_cmd = nil;
    if ([cb status] < MTLCommandBufferStatusCompleted) {
      [cb waitUntilCompleted];
    }
    if ([cb status] == MTLCommandBufferStatusError) {
      NSError* err = [cb error];
      std::fprintf(stderr, "[Loom][Metal] Async CommandBuffer error: %s\n",
                   err ? [[err localizedDescription] UTF8String] : "unknown");
      return -1;
    }
  } else {
    end_compute_encoder();
  }
  return 0;
}

MetalRuntime& MetalRuntime::instance() {
  static MetalRuntime rt;
  return rt;
}

MetalRuntime::~MetalRuntime() {
  @autoreleasepool {
    default_stream_.sync();
    {
      std::vector<id<MTLCommandBuffer>> cbs;
      {
        std::lock_guard<std::mutex> lk(retire_mu_);
        cbs.swap(recent_synced_cbs_);
      }
      for (id<MTLCommandBuffer> cb : cbs) {
        if (cb) [cb waitUntilCompleted];
      }
      std::lock_guard<std::mutex> lk(retire_mu_);
      retired_bufs_.clear();
      has_retired_.store(false, std::memory_order_release);
    }
    pipelines_.clear();
    ptr_pipelines_.clear();
    stage_buf_ = nil;
    library_ = nil;
    default_stream_.release_sync_buffers();
    default_stream_.shared_event = nil;
    default_stream_.queue = nil;
    {
      std::unique_lock<std::shared_mutex> lk(alloc_mu_);
      allocs_.clear();
    }
    device_ = nil;
  }
}

bool MetalRuntime::ensure_initialized() {
  if (initialized_) return true;
  if (init_failed_) return false;
  std::lock_guard<std::mutex> lk(init_mu_);
  if (initialized_) return true;
  if (init_failed_) return false;

  @autoreleasepool {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: No Metal device available.\n");
      init_failed_ = true;
      return false;
    }

    default_stream_.queue = [device_ newCommandQueue];
    if (!default_stream_.queue) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: Failed to create MTLCommandQueue.\n");
      init_failed_ = true;
      return false;
    }
    default_stream_.shared_event = [device_ newSharedEvent];
    default_stream_.sync_val = 0;
    default_stream_.init_sync_buffers(device_);

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    bool try_metal4 = false;
    /* Runtime macOS 26+ Metal 4.0 detection (works even when built on macOS 14/15 SDK CI runners).
     * Apple's MTLLanguageVersion ABI is (major << 16) + minor, so 4.0 == (4u << 16). */
    const NSOperatingSystemVersion os_ver = [[NSProcessInfo processInfo] operatingSystemVersion];
    if (os_ver.majorVersion >= 26) {
      opts.languageVersion = static_cast<MTLLanguageVersion>(4u << 16);
      try_metal4 = true;
    } else {
#if defined(__MAC_14_0) || defined(MAC_OS_VERSION_14_0)
      opts.languageVersion = MTLLanguageVersion3_1;
#endif
    }
#if defined(__MAC_15_0) || defined(MAC_OS_VERSION_15_0)
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = NO;
#endif

    NSString* src = [NSString stringWithUTF8String:kLoomMetalShaderSource];
    NSError* err = nil;
    library_ = [device_ newLibraryWithSource:src options:opts error:&err];
    if (!library_ && try_metal4) {
      std::fprintf(stderr, "[Loom][Metal] WARN: MSL 4.0 compile failed (%s); falling back to MSL 3.1.\n",
                   err ? [[err localizedDescription] UTF8String] : "unknown");
#if defined(__MAC_14_0) || defined(MAC_OS_VERSION_14_0)
      opts.languageVersion = MTLLanguageVersion3_1;
#endif
      err = nil;
      library_ = [device_ newLibraryWithSource:src options:opts error:&err];
      try_metal4 = false;
    }
    if (!library_) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: Failed to compile MSL library: %s\n",
                   err ? [[err localizedDescription] UTF8String] : "unknown");
      init_failed_ = true;
      return false;
    }
    has_mpp_ = try_metal4;

    stage_buf_ = [device_ newBufferWithLength:kStageBytes options:MTLResourceStorageModeShared];
    stage_off_ = 0;

    /* Parallel Metal PSO pre-warm across all CPU cores (eliminates ~440ms cold PSO stall on step 1 & prefill!). */
    {
      std::vector<const char*> warm_names = {
          "rmsnorm_bf16_vec4_k", "rmsnorm_gated_bf16_vec4_k", "add_bf16_vec4_k", "swiglu_bf16_vec4_k",
          "sigmoid_gate_mul_bf16_vec4_k", "hc_inject_strided_vec4_k", "hc_inject_rmsnorm_plus1_bf16_k",
          "shared_gate_add_vec4_k", "split_gdn_in_bf16_k", "split_gdn_conv1d_k4_pooled_bf16_k",
          "hc_inject_shared_strided_vec4_k", "hc_inject_shared_rmsnorm_plus1_bf16_k",
          "moe_partial_hc_inject_shared_rmsnorm_plus1_bf16_k",
          "split_qsa_in_bf16_k", "shared_swiglu_split_bf16_k",
          "ple_dequant_fp8_bf16_k", "ple_gate_bf16_k", "embed_lookup_ihc_k",
          "rope_neox_partial_bf16_k",
          "quantize_scatter_kv_fp8_k", "gqa_attn_bf16_gqa2_k", "gqa_attn_fp8_gqa2_k", "gqa_attn_dflash_bf16_k",
          "gqa_attn_d256_gqa8_splitk_fp8_k", "gqa_attn_d256_gqa8_splitk_bf16_k", "gqa_attn_d256_splitk_reduce_k",
          "dflash_gqa_attn_ring_bf16_k",
          "moe_router_softmax_topk_k", "argmax_f32_stage1_k", "argmax_f32_stage2_k",
          "gemm_bf16_small_n_m1_k", "gemm_bf16_small_n_m6_k",
          "gemm_bf16_f32out_small_n_m1_k", "gemm_bf16_f32out_small_n_m6_k",
          "fp8_g32_m1_bf16_k", "fp8_g32_m2_bf16_k", "fp8_g32_m3_bf16_k", "fp8_g32_m4_bf16_k",
          "fp8_g32_m6_bf16_k", "fp8_g32_m1_f32out_k", "fp8_g32_m6_f32out_k",
          "fp8_g32_small_n_m1_bf16_k", "fp8_g32_small_n_m2_bf16_k", "fp8_g32_small_n_m3_bf16_k",
          "fp8_g32_small_n_m4_bf16_k", "fp8_g32_small_n_m6_bf16_k",
          "hc_up_mix_m1_bf16_k", "hc_up_mix_m6_bf16_k",
          "hc_up_mix_fp8_m1_bf16_k", "hc_up_mix_fp8_m2_bf16_k", "hc_up_mix_fp8_m3_bf16_k",
          "hc_up_mix_fp8_m4_bf16_k", "hc_up_mix_fp8_m6_bf16_k",
          "nvfp4_moe_gate_up_swiglu_k", "nvfp4_moe_gu_1row_k", "nvfp4_moe_dn_mlp4_k", "nvfp4_moe_reduce_vec4_k",
          "moe_small_t_dedup_k",
          "nvfp4_moe_uniq_gu_cnt1_k", "nvfp4_moe_uniq_gu_cnt2_k", "nvfp4_moe_uniq_gu_multi_k",
          "nvfp4_moe_uniq_dn_cnt1_k", "nvfp4_moe_uniq_dn_cnt2_k", "nvfp4_moe_uniq_dn_multi_k",
          "nvfp4_moe_group_sort_k", "bf16_moe_gate_up_swiglu_k", "bf16_moe_down_accum_k",
          "gemm_splitk_reduce_bf16_k", "gemm_splitk_reduce_f32_k",
          "causal_conv1d_bf16_k", "gated_delta_rule_reg_warp_bf16_k", "split_q_gate_bf16_k",
          "qsa_compress_groups_bf16_k", "copy_strided_bf16x4_k",
          "fp8_g32_small_n_m1_f32out_k", "fp8_g32_small_n_m6_f32out_k",
          "broadcast_rows_ihc_k", "clamp_bf16_k", "scatter_rows_ring_bf16_k", "copy_strided_bf16_k",
          "causal_conv1d_batched_bf16_k", "gated_delta_rule_batched_bf16_k",
          "gqa_attn_paged_bf16_k", "gqa_attn_paged_fp8_k",
          "gqa_attn_paged_d256_gqa8_splitk_fp8_k", "gqa_attn_paged_d256_gqa8_splitk_bf16_k",
          "dflash_grouped_conv_bf16_k", "dflash_grouped_conv_add_bf16_k",
          "swiglu_split_bf16_k",
          "topk_f32_stage1_k", "topk_f32_stage2_k", "topk_f32_stage1_loc8_k", "topk_f32_stage2_loc8_k",
          "qsa_compress_groups_paged_bf16_k", "qsa_indexer_score_topk_k", "qsa_indexer_score_topk_paged_smem_k",
          "gemm_bf16_1row_m1_k", "gemm_bf16_1row_m2_k", "gemm_bf16_1row_m3_k", "gemm_bf16_1row_m4_k",
          "gemm_bf16_1row_m5_k", "gemm_bf16_1row_m6_k", "gemm_bf16_1row_m7_k", "gemm_bf16_1row_m8_k",
          "gemm_bf16_f32out_1row_m1_k", "gemm_bf16_f32out_1row_m2_k", "gemm_bf16_f32out_1row_m3_k", "gemm_bf16_f32out_1row_m4_k",
          "gemm_bf16_f32out_1row_m5_k", "gemm_bf16_f32out_1row_m6_k", "gemm_bf16_f32out_1row_m7_k", "gemm_bf16_f32out_1row_m8_k",
          "gemm_bf16_f32out_m4_k", "gemm_bf16_f32out_m5_k", "gemm_bf16_f32out_m6_k", "gemm_bf16_f32out_m7_k", "gemm_bf16_f32out_m8_k",
          "gemm_bf16_small_n_m2_k", "gemm_bf16_small_n_m3_k", "gemm_bf16_small_n_m4_k", "gemm_bf16_small_n_m5_k", "gemm_bf16_small_n_m7_k", "gemm_bf16_small_n_m8_k",
          "gemm_bf16_f32out_small_n_m2_k", "gemm_bf16_f32out_small_n_m3_k", "gemm_bf16_f32out_small_n_m4_k", "gemm_bf16_f32out_small_n_m5_k", "gemm_bf16_f32out_small_n_m7_k", "gemm_bf16_f32out_small_n_m8_k",
          "fp8_g32_m5_bf16_k", "fp8_g32_m7_bf16_k", "fp8_g32_m8_bf16_k", "fp8_g32_m2_f32out_k", "fp8_g32_m5_f32out_k", "fp8_g32_m7_f32out_k", "fp8_g32_m8_f32out_k",
          "fp8_g32_small_n_m5_bf16_k", "fp8_g32_small_n_m7_bf16_k", "fp8_g32_small_n_m8_bf16_k", "fp8_g32_small_n_m5_f32out_k", "fp8_g32_small_n_m7_f32out_k", "fp8_g32_small_n_m8_f32out_k",
          "hc_up_mix_m2_bf16_k", "hc_up_mix_m3_bf16_k", "hc_up_mix_m4_bf16_k", "hc_up_mix_m5_bf16_k", "hc_up_mix_m7_bf16_k", "hc_up_mix_m8_bf16_k",
          "hc_up_mix_fp8_m5_bf16_k", "hc_up_mix_fp8_m7_bf16_k", "hc_up_mix_fp8_m8_bf16_k",
          "nvfp4_m1_f32out_k", "nvfp4_m2_f32out_k", "nvfp4_m3_f32out_k", "nvfp4_m4_f32out_k", "nvfp4_m5_f32out_k", "nvfp4_m6_f32out_k", "nvfp4_m7_f32out_k", "nvfp4_m8_f32out_k",
          "metal_gate_wait_k", "spec_greedy_accept_k",
          "dflash_qkvg_prep_ring_bf16_k", "dflash_qkv_prep_ring_bf16_k", "qsa_qkv_prep_bf16_k",
          "qsa_indexer_score_global_sg_h4d128_k", "qsa_indexer_score_global_paged_sg_h4d128_k",
          "qsa_radix_split_zero_k", "qsa_radix_split_hist0_k", "qsa_radix_split_scan0_k",
          "qsa_radix_split_hist1_k", "qsa_radix_split_scan1_k",
          "qsa_radix_split_collect_k", "qsa_radix_split_finish_k",
          "qsa_indexer_radix_select_global_k", "qsa_relu_sum_dots_to_keys_k",
          "qsa_compress_tail_groups_bf16_k",
          "gqa_attn_d256_prefill_bf16_k", "gqa_attn_d256_prefill_fp8_k",
          "hc_up_mix_prefill_bf16_k", "hc_up_mix_prefill_fp8_k",
          "gemm_bf16_small_m_k", "gemm_bf16_f32out_small_m_k",
          "nvfp4_moe_grouped_gate_up_swiglu_k", "nvfp4_moe_grouped_down_park_k",
      };
      if (has_mpp_) {
        const char* mpp_names[] = {
            "gemm_bf16_mpp_64x128_k", "gemm_bf16_mpp_32x64_k", "gemm_bf16_mpp_sk_k",
            "gemm_bf16_mpp_f32out_64x128_k", "gemm_bf16_mpp_f32out_32x64_k",
            "fp8_g32_mpp_64x64_bf16_k", "fp8_g32_mpp_32x64_bf16_k", "fp8_g32_mpp_sk_k",
            "fp8_g32_mpp_64x64_f32out_k", "fp8_g32_mpp_32x64_f32out_k",
            "fp8_g32_mpp_h_8x16x128_bf16_k", "fp8_g32_mpp_h_8x16x128_f32out_k",
            "nvfp4_mpp_h_8x16x128_f32out_k",
            "hc_up_mix_prefill_mpp_bf16_k", "hc_up_mix_prefill_mpp_fp8_k",
            "gqa_attn_d256_prefill_mpp_bf16_k", "gqa_attn_d256_prefill_mpp_fp8_k",
            "gqa_attn_d256_sparse_prefill_mpp_bf16_k", "gqa_attn_d256_sparse_prefill_mpp_fp8_k",
            "nvfp4_moe_grouped_gate_up_mpp_k", "nvfp4_moe_grouped_down_mpp_k",
        };
        for (const char* n : mpp_names) warm_names.push_back(n);
      }
      const size_t nwarm = warm_names.size();
      std::vector<id<MTLComputePipelineState>> psos(nwarm, nil);
      id<MTLDevice> dev = device_;
      id<MTLLibrary> lib = library_;
      const char* const* names_ptr = warm_names.data();
      __strong id<MTLComputePipelineState>* psos_ptr = psos.data();
      dispatch_apply(nwarm, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        @autoreleasepool {
          NSString* fn_name = [NSString stringWithUTF8String:names_ptr[i]];
          id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
          if (fn) {
            NSError* perr = nil;
            psos_ptr[i] = [dev newComputePipelineStateWithFunction:fn error:&perr];
          }
        }
      });
      std::lock_guard<std::mutex> plk(pipe_mu_);
      for (size_t i = 0; i < nwarm; ++i) {
        if (psos[i]) pipelines_[warm_names[i]] = psos[i];
      }
    }

    initialized_ = true;
    return true;
  }
}

void* MetalRuntime::alloc_shared(size_t bytes) {
  if (!ensure_initialized()) return nullptr;
  if (bytes == 0) return nullptr;
  const size_t alloc_sz = std::max<size_t>(bytes, 16ULL);
  @autoreleasepool {
    id<MTLBuffer> buf = [device_ newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!buf) return nullptr;
    void* ptr = [buf contents];
    if (!ptr) return nullptr;
    {
      std::unique_lock<std::shared_mutex> lk(alloc_mu_);
      allocs_[reinterpret_cast<uintptr_t>(ptr)] = AllocRec{buf, alloc_sz, /*owned=*/true};
      alloc_epoch_.fetch_add(1, std::memory_order_release);
    }
    return ptr;
  }
}

void MetalRuntime::free_shared(void* ptr) {
  if (!ptr) return;
  id<MTLBuffer> old_buf = nil;
  @autoreleasepool {
    {
      std::unique_lock<std::shared_mutex> lk(alloc_mu_);
      auto it = allocs_.find(reinterpret_cast<uintptr_t>(ptr));
      if (it != allocs_.end()) {
        old_buf = it->second.buffer;
        allocs_.erase(it);
        alloc_epoch_.fetch_add(1, std::memory_order_release);
      }
    }
    if (old_buf) retire_buffer(old_buf);
  }
}

bool MetalRuntime::register_host_nocopy(void* ptr, size_t bytes) {
  if (!ensure_initialized() || !ptr || bytes == 0) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const size_t ps = static_cast<size_t>(::getpagesize());
  if ((addr & (ps - 1ULL)) != 0) {
    /* Non-page-aligned host pointer cannot use newBufferWithBytesNoCopy; ignore gracefully. */
    return false;
  }
  const size_t aligned_len = align_up_page(bytes);
  @autoreleasepool {
    id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:ptr
                                                   length:aligned_len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
    if (!buf) return false;
    std::unique_lock<std::shared_mutex> lk(alloc_mu_);
    allocs_[addr] = AllocRec{buf, aligned_len, /*owned=*/false};
    alloc_epoch_.fetch_add(1, std::memory_order_release);
    return true;
  }
}

void MetalRuntime::unregister_host_nocopy(void* ptr) {
  if (!ptr) return;
  id<MTLBuffer> old_buf = nil;
  @autoreleasepool {
    {
      std::unique_lock<std::shared_mutex> lk(alloc_mu_);
      auto it = allocs_.find(reinterpret_cast<uintptr_t>(ptr));
      if (it != allocs_.end() && !it->second.owned) {
        old_buf = it->second.buffer;
        allocs_.erase(it);
        alloc_epoch_.fetch_add(1, std::memory_order_release);
      }
    }
    if (old_buf) retire_buffer(old_buf);
  }
}

void MetalRuntime::retire_buffer(id<MTLBuffer> buf) {
  if (!buf) return;
  std::vector<id<MTLCommandBuffer>> wait_cbs;
  {
    std::lock_guard<std::mutex> lk(retire_mu_);
    if (open_cmds_.load(std::memory_order_acquire) > 0 ||
        inflight_async_.load(std::memory_order_acquire) > 0) {
      retired_bufs_.push_back(buf);
      has_retired_.store(true, std::memory_order_release);
      return;
    }
    wait_cbs.swap(recent_synced_cbs_);
  }
  /* Always call waitUntilCompleted unconditionally on unwaited shared-event CBs so
   * Metal's driver/debug-layer post-completion reference teardown is 100% finished before dealloc! */
  for (id<MTLCommandBuffer> cb : wait_cbs) {
    if (cb) [cb waitUntilCompleted];
  }
}

void MetalRuntime::on_cmd_buf_begin() {
  open_cmds_.fetch_add(1, std::memory_order_acq_rel);
}

void MetalRuntime::try_drain_retired() {
  std::vector<id<MTLCommandBuffer>> wait_cbs;
  {
    std::lock_guard<std::mutex> lk(retire_mu_);
    if (open_cmds_.load(std::memory_order_acquire) != 0 ||
        inflight_async_.load(std::memory_order_acquire) != 0) {
      return;
    }
    if (retired_bufs_.empty()) {
      has_retired_.store(false, std::memory_order_release);
      return;
    }
    wait_cbs.swap(recent_synced_cbs_);
  }
  for (id<MTLCommandBuffer> cb : wait_cbs) {
    if (cb) [cb waitUntilCompleted];
  }
  std::vector<id<MTLBuffer>> to_release;
  {
    std::lock_guard<std::mutex> lk(retire_mu_);
    if (open_cmds_.load(std::memory_order_acquire) != 0 ||
        inflight_async_.load(std::memory_order_acquire) != 0) {
      return;
    }
    to_release.swap(retired_bufs_);
    has_retired_.store(false, std::memory_order_release);
  }
  /* to_release destroyed outside lock */
}

void MetalRuntime::on_cmd_buf_sync_done(id<MTLCommandBuffer> cb, bool waited_cb) {
  if (cb && !waited_cb && __builtin_expect(has_retired_.load(std::memory_order_acquire), 0)) {
    [cb waitUntilCompleted];
    waited_cb = true;
  }
  /* Record any unwaited shared-event CB BEFORE decrementing open_cmds_ so a concurrent
   * retire_buffer() seeing open_cmds_ == 0 is guaranteed to observe and wait on `cb`! */
  id<MTLCommandBuffer> overflow_cb = nil;
  if (cb && !waited_cb) {
    std::lock_guard<std::mutex> lk(retire_mu_);
    if (recent_synced_cbs_.size() >= 32u) {
      overflow_cb = recent_synced_cbs_.front();
      recent_synced_cbs_.erase(recent_synced_cbs_.begin());
    }
    recent_synced_cbs_.push_back(cb);
  }
  const uint32_t rem_open = open_cmds_.fetch_sub(1, std::memory_order_acq_rel) - 1;
  if (overflow_cb) [overflow_cb waitUntilCompleted];
  if (__builtin_expect(has_retired_.load(std::memory_order_acquire), 0) &&
      rem_open == 0 && inflight_async_.load(std::memory_order_acquire) == 0) {
    try_drain_retired();
  }
}

void MetalRuntime::on_cmd_buf_async_commit(id<MTLCommandBuffer> cb) {
  inflight_async_.fetch_add(1, std::memory_order_acq_rel);
  open_cmds_.fetch_sub(1, std::memory_order_acq_rel);
  [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
    const uint32_t rem = inflight_async_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (__builtin_expect(has_retired_.load(std::memory_order_acquire), 0) &&
        rem == 0 && open_cmds_.load(std::memory_order_acquire) == 0) {
      try_drain_retired();
    }
  }];
}

bool MetalRuntime::resolve_ptr(const void* ptr, BufferBinding& out) const {
  if (!ptr) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  /* Epoch-guarded lock-free TLS cache: 8-entry MRU for giant slabs/pools (interior offsets) +
   * 1024-entry direct-mapped hash table for all per-layer weight buffers (0 shared_mutex / 0 RB-tree on decode!). */
  struct TlsEntry {
    uintptr_t base = 0;
    size_t size = 0;
    __unsafe_unretained id<MTLBuffer> buffer = nil;
  };
  struct TlsCache {
    uint64_t epoch = 0;
    uint32_t mru_next = 0;
    TlsEntry mru[8]{};
    TlsEntry tab[1024]{};
  };
  static thread_local TlsCache tls{};
  const uint64_t cur_epoch = alloc_epoch_.load(std::memory_order_acquire);
  const size_t hslot = ((addr >> 12) ^ (addr >> 22)) & 1023u;
  if (tls.epoch == cur_epoch) {
    const auto& he = tls.tab[hslot];
    if (he.buffer != nil && addr >= he.base && addr < he.base + he.size) {
      out.buffer = he.buffer;
      out.offset = static_cast<NSUInteger>(addr - he.base);
      out.remaining = he.size - static_cast<size_t>(addr - he.base);
      return true;
    }
    for (int i = 0; i < 8; ++i) {
      const auto& e = tls.mru[i];
      if (e.buffer != nil && addr >= e.base && addr < e.base + e.size) {
        out.buffer = e.buffer;
        out.offset = static_cast<NSUInteger>(addr - e.base);
        out.remaining = e.size - static_cast<size_t>(addr - e.base);
        tls.tab[hslot] = e;
        return true;
      }
    }
  } else {
    for (int i = 0; i < 8; ++i) tls.mru[i].buffer = nil;
    for (int i = 0; i < 1024; ++i) tls.tab[i].buffer = nil;
    tls.epoch = cur_epoch;
    tls.mru_next = 0;
  }

  std::shared_lock<std::shared_mutex> lk(alloc_mu_);
  auto it = allocs_.upper_bound(addr);
  if (it == allocs_.begin()) return false;
  --it;
  const uintptr_t base = it->first;
  const size_t sz = it->second.size;
  if (addr < base || addr >= base + sz) return false;
  out.buffer = it->second.buffer;
  out.offset = static_cast<NSUInteger>(addr - base);
  out.remaining = sz - static_cast<size_t>(addr - base);
  if (alloc_epoch_.load(std::memory_order_acquire) == tls.epoch) {
    const TlsEntry ent{base, sz, it->second.buffer};
    tls.tab[hslot] = ent;
    if (sz >= (1ULL << 20)) {
      tls.mru[tls.mru_next & 7u] = ent;
      tls.mru_next = (tls.mru_next + 1u) & 7u;
    }
  }
  return true;
}

id<MTLComputePipelineState> MetalRuntime::pipeline(const char* name) {
  if (!ensure_initialized() || !name) return nil;
  /* Lock-free thread-local fast cache keyed by string-literal pointer (zero mutex / zero std::string on hot path!). */
  struct PipeCacheEntry {
    const char* key = nullptr;
    __unsafe_unretained id<MTLComputePipelineState> pso = nil;
  };
  static thread_local PipeCacheEntry tls_pipe[64]{};
  const size_t slot = (reinterpret_cast<uintptr_t>(name) >> 3) & 63u;
  if (tls_pipe[slot].key == name && tls_pipe[slot].pso != nil) {
    return tls_pipe[slot].pso;
  }
  {
    std::lock_guard<std::mutex> lk(pipe_mu_);
    auto pit = ptr_pipelines_.find(name);
    if (pit != ptr_pipelines_.end()) {
      tls_pipe[slot] = PipeCacheEntry{name, pit->second};
      return pit->second;
    }
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) {
      ptr_pipelines_[name] = it->second;
      tls_pipe[slot] = PipeCacheEntry{name, it->second};
      return it->second;
    }
  }
  @autoreleasepool {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
    if (!fn) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: Kernel function '%s' not found in MSL library.\n", name);
      return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: Failed to create pipeline '%s': %s\n", name,
                   err ? [[err localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    std::lock_guard<std::mutex> lk(pipe_mu_);
    pipelines_[name] = pso;
    ptr_pipelines_[name] = pso;
    tls_pipe[slot] = PipeCacheEntry{name, pso};
    return pso;
  }
}

bool MetalRuntime::copy_h2d_staged(MetalStream* s, void* dst, const void* src, size_t bytes) {
  if (!s || !dst || !src) return false;
  if (bytes == 0) return true;
  BufferBinding dst_b{};
  if (!resolve_ptr(dst, dst_b)) {
    /* Fallback: plain CPU memcpy if dst is regular host memory */
    std::memcpy(dst, src, bytes);
    return true;
  }
  /* Fast zero-overhead path when no GPU work is queued on this stream! */
  if (!s->cmd_buf) {
    std::memcpy(dst, src, bytes);
    return true;
  }
  /* If src is ALSO a registered Metal buffer, blit directly without CPU stall! */
  BufferBinding src_b{};
  if (resolve_ptr(src, src_b)) {
    s->end_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [s->cmd_buf blitCommandEncoder];
    [blit copyFromBuffer:src_b.buffer
            sourceOffset:src_b.offset
                toBuffer:dst_b.buffer
       destinationOffset:dst_b.offset
                    size:bytes];
    [blit endEncoding];
    return true;
  }
  /* Small async H2D via circular staging ring -> zero pipeline bubble! */
  if (stage_buf_ && bytes <= kStageBytes / 4) {
    size_t off = 0;
    {
      std::lock_guard<std::mutex> lk(stage_mu_);
      const size_t al_bytes = (bytes + 15ULL) & ~15ULL;
      if (stage_off_ + al_bytes > kStageBytes) {
        stage_off_ = 0;
      }
      off = stage_off_;
      stage_off_ += al_bytes;
    }
    std::memcpy(static_cast<uint8_t*>([stage_buf_ contents]) + off, src, bytes);
    s->end_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [s->cmd_buf blitCommandEncoder];
    [blit copyFromBuffer:stage_buf_
            sourceOffset:off
                toBuffer:dst_b.buffer
       destinationOffset:dst_b.offset
                    size:bytes];
    [blit endEncoding];
    return true;
  }
  /* Large H2D while GPU is busy: sync first, then direct UMA memcpy. */
  if (s->sync() != 0) return false;
  std::memcpy(dst, src, bytes);
  return true;
}

uint64_t MetalRuntime::recommended_max_vram() const {
  if (!device_) return 0;
  return static_cast<uint64_t>([device_ recommendedMaxWorkingSetSize]);
}

uint64_t MetalRuntime::current_allocated_vram() const {
  if (!device_) return 0;
  return static_cast<uint64_t>([device_ currentAllocatedSize]);
}

std::string MetalRuntime::device_name() const {
  if (!device_) return "Apple Metal (Uninitialized)";
  NSString* n = [device_ name];
  return n ? std::string([n UTF8String]) : "Apple Silicon Metal GPU";
}

MetalStream* resolve_stream(void* stream_handle) {
  auto& rt = MetalRuntime::instance();
  if (!rt.ensure_initialized()) return nullptr;
  return stream_handle ? static_cast<MetalStream*>(stream_handle) : rt.default_stream();
}

MetalStream* current_tls_encoder_stream() { return g_tls_enc_stream; }

}  // namespace loom_kernel_metal

using namespace loom_kernel_metal;

extern "C" {

int32_t loom_device_backend_kind(void) { return LOOM_DEVICE_BACKEND_METAL; }
int32_t loom_device_is_unified_memory(void) { return 1; }
int32_t loom_device_nvfp4_scales_are_linear(void) { return 1; }

int32_t loom_device_query_caps(LoomBackendCaps* out_caps) {
  if (!out_caps) return -1;
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->backend_kind = LOOM_DEVICE_BACKEND_METAL;
  out_caps->abi_version = LOOM_KERNEL_ABI_VERSION;
  out_caps->sm_major = 4;
  out_caps->sm_minor = 0;
  out_caps->cap_flags = static_cast<uint64_t>(LOOM_CAP_UNIFIED_MEMORY) |
                        static_cast<uint64_t>(LOOM_CAP_METAL4) |
                        static_cast<uint64_t>(LOOM_CAP_LINEAR_NVFP4_SCALES);
  std::snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "Apple Metal 4 UMA");
  return 0;
}

int32_t loom_cuda_set_device(int32_t device_id) {
  return (device_id == 0) ? 0 : -1;
}

int32_t loom_cuda_get_device(int32_t* out_device_id) {
  if (!out_device_id) return -1;
  *out_device_id = 0;
  return 0;
}

int32_t loom_cuda_release_scratch(void) {
  (void)loom_cuda_device_sync();
  (void)loom_cuda_release_qwen4_scratch();
  return 0;
}

int32_t loom_cuda_probe_device(int32_t device_id, LoomCudaDeviceInfo* out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->device_id = device_id;
  auto& rt = MetalRuntime::instance();
  if (!rt.ensure_initialized()) {
    std::snprintf(out_info->name, sizeof(out_info->name), "Apple Metal (Unavailable)");
    return -1;
  }
  out_info->sm_major = 4; /* Metal 4 / Apple10 family sentinel */
  out_info->sm_minor = 0;
  out_info->total_vram_bytes = rt.recommended_max_vram();
  out_info->can_use_stream_mem_ops = true;
  const std::string name = rt.device_name();
  std::snprintf(out_info->name, sizeof(out_info->name), "%s (Metal UMA)", name.c_str());
  return 0;
}

int32_t loom_cuda_host_register(void* ptr, size_t bytes) {
  auto& rt = MetalRuntime::instance();
  return rt.register_host_nocopy(ptr, bytes) ? 0 : -1;
}

int32_t loom_cuda_host_unregister(void* ptr) {
  MetalRuntime::instance().unregister_host_nocopy(ptr);
  return 0;
}

int32_t loom_cuda_host_get_device_ptr(const void* host_ptr, void** out_dev_ptr) {
  if (!host_ptr || !out_dev_ptr) return -1;
  *out_dev_ptr = const_cast<void*>(host_ptr); /* Unified Memory: host_ptr == dev_ptr */
  return 0;
}

int32_t loom_cuda_host_alloc(void** out_ptr, size_t bytes) {
  if (!out_ptr) return -1;
  *out_ptr = nullptr;
  if (bytes == 0) return 0;
  *out_ptr = MetalRuntime::instance().alloc_shared(bytes);
  return (*out_ptr != nullptr) ? 0 : -1;
}

int32_t loom_cuda_host_alloc_mapped(void** out_host_ptr, void** out_dev_ptr, size_t bytes) {
  if (!out_host_ptr || !out_dev_ptr) return -1;
  *out_host_ptr = nullptr;
  *out_dev_ptr = nullptr;
  if (bytes == 0) return 0;
  void* p = MetalRuntime::instance().alloc_shared(bytes);
  if (!p) return -1;
  *out_host_ptr = p;
  *out_dev_ptr = p; /* Zero-copy Unified Memory! */
  return 0;
}

int32_t loom_cuda_host_free(void* ptr) {
  MetalRuntime::instance().free_shared(ptr);
  return 0;
}

int32_t loom_cuda_mem_get_info(uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
  if (!out_free_bytes || !out_total_bytes) return -1;
  auto& rt = MetalRuntime::instance();
  if (!rt.ensure_initialized()) {
    *out_free_bytes = 0;
    *out_total_bytes = 0;
    return -1;
  }
  const uint64_t total = rt.recommended_max_vram();
  const uint64_t used = rt.current_allocated_vram();
  *out_total_bytes = total;
  *out_free_bytes = (total > used) ? (total - used) : 0;
  return 0;
}

int32_t loom_cuda_malloc(void** out_ptr, size_t bytes) {
  if (!out_ptr) return -1;
  *out_ptr = nullptr;
  if (bytes == 0) return 0;
  *out_ptr = MetalRuntime::instance().alloc_shared(bytes);
  return (*out_ptr != nullptr) ? 0 : -1;
}

int32_t loom_cuda_free(void* ptr) {
  MetalRuntime::instance().free_shared(ptr);
  return 0;
}

int32_t loom_cuda_memset(void* stream, void* ptr, int32_t value, size_t bytes) {
  if (!ptr || bytes == 0) return 0;
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  auto& rt = MetalRuntime::instance();
  BufferBinding b{};
  if (rt.resolve_ptr(ptr, b) && s->cmd_buf) {
    s->end_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [s->cmd_buf blitCommandEncoder];
    [blit fillBuffer:b.buffer range:NSMakeRange(b.offset, bytes) value:static_cast<uint8_t>(value)];
    [blit endEncoding];
    return 0;
  }
  std::memset(ptr, value, bytes);
  return 0;
}

int32_t loom_cuda_memcpy_h2d(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  return MetalRuntime::instance().copy_h2d_staged(s, dst, src, bytes) ? 0 : -1;
}

int32_t loom_cuda_memcpy_d2h(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  MetalStream* s = resolve_stream(stream);
  if (!s || !dst || !src) return -1;
  /* On UMA, if dst is a shared MTLBuffer we can blit async; otherwise sync and copy directly! */
  auto& rt = MetalRuntime::instance();
  BufferBinding src_b{}, dst_b{};
  if (s->cmd_buf && rt.resolve_ptr(src, src_b) && rt.resolve_ptr(dst, dst_b)) {
    s->end_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [s->cmd_buf blitCommandEncoder];
    [blit copyFromBuffer:src_b.buffer
            sourceOffset:src_b.offset
                toBuffer:dst_b.buffer
       destinationOffset:dst_b.offset
                    size:bytes];
    [blit endEncoding];
    return 0;
  }
  if (s->sync() != 0) return -1;
  std::memcpy(dst, src, bytes);
  return 0;
}

int32_t loom_cuda_memcpy_d2d(void* stream, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return 0;
  MetalStream* s = resolve_stream(stream);
  if (!s || !dst || !src) return -1;
  auto& rt = MetalRuntime::instance();
  BufferBinding src_b{}, dst_b{};
  if (rt.resolve_ptr(src, src_b) && rt.resolve_ptr(dst, dst_b)) {
    if (!s->cmd_buf && bytes < 65536ULL) {
      std::memmove(dst, src, bytes);
      return 0;
    }
    s->ensure_cmd_buf();
    s->end_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [s->cmd_buf blitCommandEncoder];
    [blit copyFromBuffer:src_b.buffer
            sourceOffset:src_b.offset
                toBuffer:dst_b.buffer
       destinationOffset:dst_b.offset
                    size:bytes];
    [blit endEncoding];
    return 0;
  }
  if (s->sync() != 0) return -1;
  std::memmove(dst, src, bytes);
  return 0;
}

int32_t loom_cuda_device_sync(void) {
  auto& rt = MetalRuntime::instance();
  if (!rt.ensure_initialized()) return 0;
  return rt.default_stream()->sync();
}

int32_t loom_cuda_stream_create(void** out_stream) {
  if (!out_stream) return -1;
  *out_stream = nullptr;
  auto& rt = MetalRuntime::instance();
  if (!rt.ensure_initialized()) return -1;
  auto* s = new MetalStream();
  s->queue = [rt.device() newCommandQueue];
  if (!s->queue) {
    delete s;
    return -1;
  }
  s->shared_event = [rt.device() newSharedEvent];
  s->sync_val = 0;
  s->init_sync_buffers(rt.device());
  *out_stream = s;
  return 0;
}

int32_t loom_cuda_stream_destroy(void* stream) {
  if (!stream) return 0;
  auto* s = static_cast<MetalStream*>(stream);
  s->sync();
  s->release_sync_buffers();
  s->shared_event = nil;
  s->queue = nil;
  delete s;
  return 0;
}

int32_t loom_cuda_stream_sync(void* stream) {
  MetalStream* s = resolve_stream(stream);
  return s ? s->sync() : -1;
}

int32_t loom_cuda_stream_query(void* stream) {
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  if (!s->cmd_buf) return 0;
  s->flush_async();
  return 1;
}

int32_t loom_dev_wait_mapped_signal(void* stream, const uint32_t*, uint32_t, uint32_t) {
  return loom_cuda_stream_sync(stream);
}

int32_t loom_cuda_event_create(void** out_event) {
  if (!out_event) return -1;
  auto& rt = MetalRuntime::instance();
  auto* e = new MetalEvent();
  if (rt.ensure_initialized()) {
    e->shared_event = [rt.device() newSharedEvent];
  }
  *out_event = e;
  return 0;
}

int32_t loom_cuda_event_destroy(void* event) {
  if (!event) return 0;
  (void)loom_cuda_event_sync(event);
  auto* e = static_cast<MetalEvent*>(event);
  e->tracked_cmd = nil;
  e->shared_event = nil;
  delete e;
  return 0;
}

int32_t loom_cuda_event_record(void* event, void* stream) {
  if (!event) return -1;
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  auto* e = static_cast<MetalEvent*>(event);
  s->end_compute_encoder();
  if (!s->cmd_buf && s->last_async_cmd && [s->last_async_cmd status] < MTLCommandBufferStatusCompleted) {
    /* Preserve ordering behind an already-flushed async command buffer in this FIFO queue. */
    s->ensure_cmd_buf();
  }
  if (s->cmd_buf) {
    id<MTLCommandBuffer> cb = s->cmd_buf;
    s->cmd_buf = nil;
    s->last_async_cmd = cb;
    s->encoded_ops = 0;
    e->tracked_cmd = cb;
    if (e->shared_event) {
      e->target_val += 1;
      [cb encodeSignalEvent:e->shared_event value:e->target_val];
      e->pending = true;
    } else {
      e->pending = false;
    }
    MetalRuntime::instance().on_cmd_buf_async_commit(cb);
    [cb commit];
  } else {
    s->last_async_cmd = nil;
    e->tracked_cmd = nil;
    e->pending = false;
  }
  return 0;
}

int32_t loom_cuda_stream_wait_event(void* stream, void* event) {
  if (!event) return 0;
  auto* e = static_cast<MetalEvent*>(event);
  if (!e->pending || !e->shared_event) return loom_cuda_event_sync(event);
  if (e->shared_event.signaledValue >= e->target_val) {
    e->pending = false;
    e->tracked_cmd = nil;
    return 0;
  }
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  s->ensure_cmd_buf();
  if (!s->cmd_buf) return loom_cuda_event_sync(event);
  s->end_compute_encoder();
  [s->cmd_buf encodeWaitForEvent:e->shared_event value:e->target_val];
  return 0;
}

int32_t loom_cuda_event_sync(void* event) {
  if (!event) return 0;
  auto* e = static_cast<MetalEvent*>(event);
  if (e->pending && e->shared_event) {
    constexpr int kMaxSpinIters = 200000;
    int iters = 0;
    while (e->shared_event.signaledValue < e->target_val && iters < kMaxSpinIters) {
#if defined(__aarch64__) || defined(__arm64__)
      __asm__ volatile("yield");
#endif
      ++iters;
    }
    if (e->shared_event.signaledValue < e->target_val && e->tracked_cmd) {
      [e->tracked_cmd waitUntilCompleted];
    }
    e->pending = false;
    e->tracked_cmd = nil;
  } else if (e->tracked_cmd) {
    [e->tracked_cmd waitUntilCompleted];
    e->tracked_cmd = nil;
  }
  return 0;
}

int32_t loom_cuda_event_query(void* event) {
  if (!event) return 0;
  auto* e = static_cast<MetalEvent*>(event);
  if (e->pending && e->shared_event) {
    if (e->shared_event.signaledValue >= e->target_val) {
      e->pending = false;
      e->tracked_cmd = nil;
      return 0;
    }
    return 1;
  }
  if (e->tracked_cmd) {
    if (e->tracked_cmd.status >= MTLCommandBufferStatusCompleted) {
      e->tracked_cmd = nil;
      return 0;
    }
    return 1;
  }
  return 0;
}

/* CUDA Graphs are CUDA-specific; Metal naturally batches an entire step into 1 MTLCommandBuffer! */
int32_t loom_cuda_graph_begin_capture(void*) { return -1; }
int32_t loom_cuda_graph_end_capture(void*, void** out_graph_exec) {
  if (out_graph_exec) *out_graph_exec = nullptr;
  return -1;
}
int32_t loom_cuda_graph_launch(void*, void*) { return -1; }
int32_t loom_cuda_graph_destroy(void*) { return 0; }

/* Metal uses linear row-major [rows, k_dim/16] E4M3 scales (zero CUTLASS swizzle padding!). */
size_t loom_cuda_nvfp4_sf_bytes(int32_t rows, int32_t k_dim) {
  if (rows <= 0 || k_dim <= 0 || (k_dim % 16) != 0) return 0;
  return static_cast<size_t>(rows) * static_cast<size_t>(k_dim / 16);
}

int32_t loom_cuda_swizzle_e4m3_scales(void* stream, const void* linear_scales, void* swizzled_scales,
                                      int32_t rows, int32_t k_dim) {
  const size_t bytes = loom_cuda_nvfp4_sf_bytes(rows, k_dim);
  if (bytes == 0 || !linear_scales || !swizzled_scales) return -1;
  if (linear_scales == swizzled_scales) return 0;
  return loom_cuda_memcpy_d2d(stream, swizzled_scales, linear_scales, bytes);
}

int32_t loom_cuda_swizzle_e4m3_scales_grouped(void*, const void*, void*, const int32_t*, int32_t, int32_t) {
  return 0; /* Identity on Metal linear scales */
}

int32_t loom_cuda_swizzle_e4m3_scales_inplace_batch(void*, void* const*, int32_t, int32_t, int32_t) {
  return 0; /* Identity on Metal linear scales */
}

int32_t loom_cuda_has_sm120_mxfp8(void) { return 0; }

int32_t loom_metal_gate_begin(void* stream, int32_t* out_token_id_dev, uint32_t* out_status_dev,
                              uint32_t max_spin_iters) {
  if (!out_token_id_dev || !out_status_dev) return -1;
  MetalStream* s = resolve_stream(stream);
  auto& rt = MetalRuntime::instance();
  if (!s || !s->gate_buf || !s->gate_ptr) return -1;
  if (s->gate_armed) {
    /* Settle any previously armed gate cleanly before re-arming with a new generation. */
    if (s->sync() != 0) return -1;
  }
  BufferBinding bt{}, bs{};
  if (!rt.resolve_ptr(out_token_id_dev, bt) || !rt.resolve_ptr(out_status_dev, bs)) return -1;
  id<MTLComputePipelineState> pso = rt.pipeline("metal_gate_wait_k");
  if (!pso) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc) return -1;
  s->gate_gen = (s->gate_gen >= 4095u) ? 1u : (s->gate_gen + 1u);
  struct MetalGateParams {
    uint32_t expected_gen_shifted;
    uint32_t max_spin_iters;
  } params{s->gate_gen << 20, max_spin_iters ? max_spin_iters : 5000000u};
  s->before_dispatch(enc);
  [enc setComputePipelineState:pso];
  s->last_pso = pso;
  [enc setBuffer:s->gate_buf offset:0 atIndex:0];
  [enc setBuffer:bt.buffer offset:bt.offset atIndex:1];
  [enc setBuffer:bs.buffer offset:bs.offset atIndex:2];
  [enc setBytes:&params length:sizeof(params) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  s->after_dispatch(enc);
  s->gate_armed = true;
  return 0;
}

int32_t loom_metal_gate_release(void* stream, int32_t token_id) {
  if (token_id < 0 || token_id >= (1 << 20)) return -1;
  MetalStream* s = resolve_stream(stream);
  if (!s || !s->gate_ptr) return -1;
  const uint32_t packed = (s->gate_gen << 20) | (static_cast<uint32_t>(token_id) & 0xFFFFFu);
  s->gate_ptr->store(packed, std::memory_order_release);
  s->gate_armed = false;
  return 0;
}

int32_t loom_metal_gate_settle(void* stream) {
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  if (s->gate_armed && s->gate_ptr) {
    s->gate_ptr->store(s->gate_gen << 20, std::memory_order_release);
    s->gate_armed = false;
  }
  return s->sync();
}

int32_t loom_dev_concurrent_begin(void* stream) {
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  s->concurrent_begin();
  return 0;
}

int32_t loom_dev_concurrent_barrier(void* stream) {
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  s->concurrent_barrier();
  return 0;
}

int32_t loom_dev_concurrent_end(void* stream) {
  MetalStream* s = resolve_stream(stream);
  if (!s) return -1;
  s->concurrent_end();
  return 0;
}

}  // extern "C"
