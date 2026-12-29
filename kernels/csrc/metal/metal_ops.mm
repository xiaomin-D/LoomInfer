#include "metal_runtime.hpp"
#include "loom_ext_hy4.h"
#include "loom_ext_dsv41.h"
#include "loom_ext_qwen4.h"
#include "loom_ext_muse.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace loom_kernel_metal;

namespace {

struct RmsNormParams { int32_t rows, dim, weight_groups; float eps; int32_t add_one; };
struct RmsNormGatedParams { int32_t rows, dim; float eps; int32_t act_kind; };
struct SwigluParams { int64_t n; float limit; };
struct EmbedParams { int32_t num_tokens, vocab_size, hidden_dim, hc_mult; };
struct HcParams { int32_t num_tokens, hc_count, hidden_dim; };
struct HcUpMixParams { int32_t num_tokens, hc_count, hidden_dim, lowrank_dim, down_stride; };
struct HcInjectStridedParams { int32_t T, hc, D, inj_stride; };
struct PleDequantParams { int64_t n; float scale; };
struct SharedGateParams { int32_t num_tokens, hidden_dim; };
struct Conv1dParams { int32_t T, C, K, dil, apply_silu; };
struct DeltaNetParams { int32_t T, Hk, Hv, Dk, Dv; float eps; };
struct SplitQGateParams { int32_t T, H, D; };
struct RopePartialParams { int32_t T, H, D, rot; float theta; };
struct GqaAttnParams { int32_t T, kv_len, Hq, Hkv, D, has_topk, topk_w; float scale; };
struct QuantScatterKvFp8Params { int32_t T, Hkv, D; };
struct QsaCompressParams { int32_t g0, ng, R, D, rot; float theta; int32_t rope_pos_offset; float eps; int32_t raw_ring_cap; };
struct GemmParams { int32_t M, N, K; float alpha, beta; int32_t has_bias; };
struct GemmSplitKParams { int32_t M, N, K, split_k; float alpha, beta; int32_t has_bias; };
struct Fp8G32LinearParams { int32_t M, N, K; float beta; };
struct Nvfp4LinearParams { int32_t M, N, K; float scale2; };
struct MetalExpertDesc {
  uint64_t gate_w_off, gate_sf_off; float gate_s2, pad0;
  uint64_t up_w_off, up_sf_off; float up_s2, pad1;
  uint64_t down_w_off, down_sf_off; float down_s2, pad2;
};
struct MetalFp8ExpertDesc {
  uint64_t gate_w_off, gate_sf_off, up_w_off, up_sf_off, down_w_off, down_sf_off;
};
struct MoeNvfp4Params { int32_t T, top_k, D, I; };
struct MoeFp8Params { int32_t T, top_k, D, I, bm, bk; };
struct MoeGroupParams { int32_t T, top_k, E, D, I; };
struct MoeFp8GroupParams { int32_t T, top_k, E, D, I, bm, bk; };
struct MoeSplitParams { int32_t T, top_k, D, I, phase; };
struct MoeDedupParams {
  int32_t total_slots, num_experts;
  int32_t gx_gu1, gx_dn1;
  int32_t gx_gu2, gx_dn2;
  int32_t gx_gum, gx_dnm;
};
struct MoeSmallTDedupLayout {
  int32_t num_uniq, num_cnt1, num_cnt2, num_multi;
  int32_t uniq_eid[64];
  int32_t uniq_cnt[64];
  uint8_t uniq_slots[64 * 8];
  uint8_t cnt1_u[64];
  uint8_t cnt2_u[64];
  uint8_t multi_u[64];
  uint32_t ind_gu_cnt1[4];
  uint32_t ind_dn_cnt1[4];
  uint32_t ind_gu_cnt2[4];
  uint32_t ind_dn_cnt2[4];
  uint32_t ind_gu_multi[4];
  uint32_t ind_dn_multi[4];
};
static_assert(sizeof(MoeSmallTDedupLayout) <= 2048u, "MoeSmallTDedup exceeds uniq_dedup_buf");
static_assert(offsetof(MoeSmallTDedupLayout, ind_gu_cnt1) == 1232u, "MoeSmallTDedup indirect offset drift");
struct RouterParams { int32_t T, E, K, norm_prob; };
struct ArgmaxParams { int32_t rows, vocab, emit_prob, num_chunks; };
struct StridedCopyParams { int32_t src_stride, src_col_off, dst_stride, dst_col_off, rows, cols; };
struct QsaIndexerParams { int32_t T, num_groups, H, D, compress_ratio, budget; };
struct QsaIndexerGlobalParams { int32_t T, num_groups, keys_stride, H, D, compress_ratio, budget; };
struct ScatterRowsRingParams { int32_t src_stride, src_col_offset, dst_stride, T, cols, ring_cap; };
struct DFlashConvParams { int32_t T, D, block_size, taps, group_size, num_groups, side; };
struct DFlashGqaParams { int32_t T, kv_len, kv_ring_cap, swa_window, is_causal, Hq, Hkv, D; float scale; };
struct ClampParams { int64_t n; float min_v, max_v; };
struct BroadcastIhcParams { int32_t T, D, hc_mult; };
struct TopkStage1Params { int32_t rows, cols, top_k, num_chunks; };
struct SplitGdnInParams { int32_t T, CD, VD, Hv; };
struct SplitQsaInParams { int32_t T, Hq, KV_DIM, HD, IDX_QK_DIM; };
struct SharedSwigluSplitParams { int32_t T, I_sh; };
struct Conv1dBatchedParams { int32_t B, C, K, dil, apply_silu; };
struct DeltaNetBatchedParams { int32_t B, Hk, Hv, emit_out; float eps; };
struct PagedGqaParams { int32_t T, Hq, Hkv, D, has_topk, topk_w, sparse_budget, max_pages, page_size; float scale; };
struct PagedGqaSplitKParams { int32_t T, Hq, Hkv, D, has_topk, topk_w, sparse_budget, max_pages, page_size, split_k; float scale; };
struct GqaSplitKParams { int32_t T, kv_len, Hq, Hkv, D, has_topk, topk_w, split_k; float scale; };
struct QsaCompressPagedParams {
  int32_t g0, count, has_pos, has_t2s, max_pages, page_size, R, D, rot;
  float theta; int32_t rope_pos_offset; float eps;
};
struct QsaIndexerPagedParams { int32_t T, max_pages, page_size, keys_stride, H, D, compress_ratio, budget; };
struct SpecAcceptParams { int32_t draft_k, start_pos; };
struct HcInjectRmsNormParams { int32_t num_tokens, hc_count, hidden_dim, inj_stride; float eps; };
struct HcPartialInjectRmsNormParams { int32_t num_tokens, hc_count, hidden_dim, inj_stride, top_k; float eps; };
struct MuseEmbedParams { int32_t num_tokens, vocab_size, hidden_dim, apply_rmsnorm, has_raw_out; float scale2, eps; };
struct MuseQkvgPrepParams { int32_t num_tokens, num_q_heads, num_kv_heads, head_dim, ring_cap; float rope_theta, qk_scale_factor, eps; };
struct MuseRmsNormAddParams { int32_t rows, dim, use_vec4; float eps; };
struct MuseRmsNormAddPrenormParams { int32_t rows, dim, use_vec4; float post_eps, pre_eps; };
struct MuseLogitSoftcapParams { int64_t total_elems; float output_multiplier, softcap; };
struct MuseAttnParams { int32_t T, kv_len, kv_ring_cap, swa_window, is_causal, Hq, Hkv, split_k; float scale; };
struct MuseNvfp4SkParams { int32_t M, N, K, split_k; float scale2; };
alignas(64) static const uint8_t kMetalMoePartialSentinel = 0;
struct SplitGdnConv1dK4Params { int32_t T, CD, VD, Hv, apply_silu, has_save; };
struct QsaQkvPrepParams {
  int32_t Hq, Hkv, HD, rot, idx_q_dim, idx_d;
  float rope_theta, eps;
  int32_t has_slot_map, has_idx_qk_out, has_idx_raw_dst;
};
struct DflashQkvgPrepParams {
  int32_t Hq, Hkv, HD, rot, ring_cap;
  float rope_theta, eps;
};
struct DflashQkvPrepParams {
  int32_t Hq, Hkv, HD, rot, ring_cap, plus_one;
  float rope_theta, eps;
};
struct Qwen4VitPosEmbedParams {
  int32_t num_grid_per_side, grid_h, grid_w, merge_size, hidden_dim;
};
struct Qwen4VitLayerNormParams {
  int32_t rows, dim, has_bias;
  float eps;
};
struct Qwen4VitGeluParams {
  int64_t num_elems;
  int32_t approx_tanh;
  int32_t pad0;
};
struct Qwen4VitQkvSplitRopeParams {
  int32_t seq_len, num_heads, head_dim;
};
struct Qwen4VitAttnParams {
  int32_t seq_len, num_heads, head_dim, smem_stride;
  float scale;
};
struct Qwen4RopeMropeParams {
  int32_t T, H, D, rot, mrope_s1, mrope_s2;
  float theta;
};
struct QsaQkvPrepMropeParams {
  int32_t Hq, Hkv, HD, rot, mrope_s1, mrope_s2, idx_q_dim, idx_d;
  float rope_theta, eps;
  int32_t has_slot_map, has_idx_qk_out, has_idx_raw_dst;
};
struct QsaCompressMropeParams {
  int32_t g0, ng, R, D, rot, mrope_s1, mrope_s2, raw_ring_cap;
  float theta, eps;
};
struct QsaCompressPagedMropeParams {
  int32_t g0, ng, max_pages_per_seq, page_size, R, D, rot, mrope_s1, mrope_s2;
  float theta, eps;
};

template <typename HostPtrT>
struct CachedTableT {
  id<MTLBuffer> slab_buf = nil;
  id<MTLBuffer> desc_buf = nil;
  int32_t num_experts = 0;
  std::vector<HostPtrT> ptrs;
};

struct MoeScratchState {
  std::mutex mu;
  std::unordered_map<const void*, CachedTableT<LoomNvfp4ExpertPtrs>> tables;
  std::unordered_map<const void*, CachedTableT<LoomFp8ExpertPtrs>> fp8_tables;
  static constexpr size_t kDynDescRingSize = 128;
  id<MTLBuffer> dyn_desc_ring[kDynDescRingSize] = {};
  size_t dyn_desc_caps[kDynDescRingSize] = {};
  size_t dyn_desc_cursor = 0;
  id<MTLBuffer> mid_buf = nil;
  size_t mid_bytes = 0;
  id<MTLBuffer> partial_out_buf = nil;
  size_t partial_out_bytes = 0;
  id<MTLBuffer> attn_splitk_buf = nil;
  size_t attn_splitk_bytes = 0;
  id<MTLBuffer> grp_cnt_buf = nil;
  id<MTLBuffer> grp_off_buf = nil;
  id<MTLBuffer> grp_pairs_buf = nil;
  size_t grp_pairs_cap = 0;
  id<MTLBuffer> uniq_dedup_buf = nil;
  id<MTLBuffer> topk_ids_tmp = nil;
  id<MTLBuffer> topk_vals_tmp = nil;
  size_t topk_tmp_elems = 0;

  static id<MTLBuffer> grow_buf(__strong id<MTLBuffer>& buf, size_t& cap_field, size_t need,
                                size_t min_cap, MTLResourceOptions opts) {
    if (buf && cap_field >= need) return buf;
    auto& rt = MetalRuntime::instance();
    if (buf) rt.retire_buffer(buf);
    const size_t cap = std::max<size_t>(need, min_cap);
    buf = [rt.device() newBufferWithLength:cap options:opts];
    cap_field = buf ? cap : 0;
    return buf;
  }

  bool ensure_topk_tmp(size_t need_elems) {
    if (topk_ids_tmp && topk_vals_tmp && topk_tmp_elems >= need_elems) return true;
    auto& rt = MetalRuntime::instance();
    if (topk_ids_tmp) rt.retire_buffer(topk_ids_tmp);
    if (topk_vals_tmp) rt.retire_buffer(topk_vals_tmp);
    const size_t cap = std::max<size_t>(need_elems, 32768ULL);
    topk_ids_tmp = [rt.device() newBufferWithLength:cap * sizeof(int32_t) options:MTLResourceStorageModeShared];
    topk_vals_tmp = [rt.device() newBufferWithLength:cap * sizeof(float) options:MTLResourceStorageModeShared];
    topk_tmp_elems = (topk_ids_tmp && topk_vals_tmp) ? cap : 0;
    return topk_tmp_elems >= need_elems;
  }

  id<MTLBuffer> next_dyn_desc(size_t need) {
    const size_t slot = dyn_desc_cursor++ % kDynDescRingSize;
    return grow_buf(dyn_desc_ring[slot], dyn_desc_caps[slot], need,
                    256ULL * sizeof(MetalExpertDesc), MTLResourceStorageModeShared);
  }
  id<MTLBuffer> ensure_mid(size_t need) {
    return grow_buf(mid_buf, mid_bytes, need, 4ULL * 1024 * 1024, MTLResourceStorageModePrivate);
  }
  id<MTLBuffer> ensure_partial_out(size_t need) {
    return grow_buf(partial_out_buf, partial_out_bytes, need, 512ULL * 1024, MTLResourceStorageModePrivate);
  }
  id<MTLBuffer> ensure_attn_splitk(size_t need) {
    return grow_buf(attn_splitk_buf, attn_splitk_bytes, need, 256ULL * 1024, MTLResourceStorageModePrivate);
  }
  bool ensure_grp_moe(size_t max_pairs) {
    auto dev = MetalRuntime::instance().device();
    if (!grp_cnt_buf) grp_cnt_buf = [dev newBufferWithLength:512ULL * sizeof(int32_t) options:MTLResourceStorageModePrivate];
    if (!grp_off_buf) grp_off_buf = [dev newBufferWithLength:512ULL * sizeof(int32_t) options:MTLResourceStorageModePrivate];
    size_t byte_cap = grp_pairs_cap * sizeof(uint32_t);
    grow_buf(grp_pairs_buf, byte_cap, max_pairs * sizeof(uint32_t), 2048ULL * sizeof(uint32_t), MTLResourceStorageModePrivate);
    grp_pairs_cap = byte_cap / sizeof(uint32_t);
    return grp_cnt_buf && grp_off_buf && grp_pairs_buf && grp_pairs_cap >= max_pairs;
  }
  id<MTLBuffer> ensure_uniq_dedup() {
    if (!uniq_dedup_buf) {
      uniq_dedup_buf = [MetalRuntime::instance().device() newBufferWithLength:2048ULL options:MTLResourceStorageModePrivate];
    }
    return uniq_dedup_buf;
  }
  void release_all() {
    std::lock_guard<std::mutex> lk(mu);
    auto& rt = MetalRuntime::instance();
    auto retire = [&](__strong id<MTLBuffer>& b) { if (b) { rt.retire_buffer(b); b = nil; } };
    for (auto& kv : tables) retire(kv.second.desc_buf);
    tables.clear();
    for (auto& kv : fp8_tables) retire(kv.second.desc_buf);
    fp8_tables.clear();
    for (size_t i = 0; i < kDynDescRingSize; ++i) { retire(dyn_desc_ring[i]); dyn_desc_caps[i] = 0; }
    dyn_desc_cursor = 0;
    retire(mid_buf); mid_bytes = 0;
    retire(partial_out_buf); partial_out_bytes = 0;
    retire(attn_splitk_buf); attn_splitk_bytes = 0;
    retire(grp_cnt_buf); retire(grp_off_buf); retire(grp_pairs_buf); grp_pairs_cap = 0;
    retire(uniq_dedup_buf); retire(topk_ids_tmp); retire(topk_vals_tmp); topk_tmp_elems = 0;
  }
};

MoeScratchState& moe_scratch() {
  static MoeScratchState st;
  return st;
}

/* Concise Metal encoder binding & dispatch helpers (zero extra overhead; identical command encoding). */
struct DescBinding { id<MTLBuffer> buf; const void* bytes; size_t len; };

inline void bind_one(id<MTLComputeCommandEncoder> enc, NSUInteger idx, const BufferBinding& b) {
  [enc setBuffer:b.buffer offset:b.offset atIndex:idx];
}
inline void bind_one(id<MTLComputeCommandEncoder> enc, NSUInteger idx, id<MTLBuffer> b) {
  [enc setBuffer:b offset:0 atIndex:idx];
}
inline void bind_one(id<MTLComputeCommandEncoder> enc, NSUInteger idx, const DescBinding& d) {
  if (d.bytes) [enc setBytes:d.bytes length:d.len atIndex:idx];
  else [enc setBuffer:d.buf offset:0 atIndex:idx];
}
inline void bind_seq(id<MTLComputeCommandEncoder>, NSUInteger) {}
template <typename T, typename... Rest>
inline void bind_seq(id<MTLComputeCommandEncoder> enc, NSUInteger idx, const T& first, const Rest&... rest) {
  bind_one(enc, idx, first);
  bind_seq(enc, idx + 1, rest...);
}

inline int32_t dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                           int64_t total_threads, uint32_t tg_size = 256u) {
  if (!enc || !pso || total_threads <= 0) return -1;
  const uint32_t tgs = std::min<uint32_t>(tg_size, static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]));
  const NSUInteger num_tg = static_cast<NSUInteger>((total_threads + tgs - 1) / tgs);
  [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
  return 0;
}

inline void enc_before_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso) {
  MetalStream* s = current_tls_encoder_stream();
  if (s && s->compute_enc == enc) {
    s->before_dispatch(enc);
    if (s->last_pso != pso) {
      [enc setComputePipelineState:pso];
      s->last_pso = pso;
    }
  } else {
    [enc setComputePipelineState:pso];
  }
}

inline void enc_after_dispatch(id<MTLComputeCommandEncoder> enc) {
  MetalStream* s = current_tls_encoder_stream();
  if (s && s->compute_enc == enc) s->after_dispatch(enc);
}

template <typename P, typename... Args>
inline int32_t run_tg(id<MTLComputeCommandEncoder> enc, const char* name,
                      MTLSize grid, MTLSize tg, const P& params, const Args&... bufs) {
  id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(name);
  if (!pso || !enc) return -1;
  enc_before_dispatch(enc, pso);
  bind_seq(enc, 0, bufs...);
  [enc setBytes:&params length:sizeof(params) atIndex:sizeof...(Args)];
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
  enc_after_dispatch(enc);
  return 0;
}

template <typename P, typename... Args>
inline int32_t run_tg_indirect(id<MTLComputeCommandEncoder> enc, const char* name,
                               id<MTLBuffer> ind_buf, NSUInteger ind_off, MTLSize tg,
                               const P& params, const Args&... bufs) {
  id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(name);
  if (!pso || !enc || !ind_buf) return -1;
  enc_before_dispatch(enc, pso);
  bind_seq(enc, 0, bufs...);
  [enc setBytes:&params length:sizeof(params) atIndex:sizeof...(Args)];
  [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:ind_off threadsPerThreadgroup:tg];
  enc_after_dispatch(enc);
  return 0;
}

template <typename P, typename... Args>
inline int32_t run_th(id<MTLComputeCommandEncoder> enc, const char* name,
                      MTLSize threads, MTLSize tg, const P& params, const Args&... bufs) {
  id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(name);
  if (!pso || !enc) return -1;
  enc_before_dispatch(enc, pso);
  bind_seq(enc, 0, bufs...);
  [enc setBytes:&params length:sizeof(params) atIndex:sizeof...(Args)];
  [enc dispatchThreads:threads threadsPerThreadgroup:tg];
  enc_after_dispatch(enc);
  return 0;
}

template <typename P, typename... Args>
inline int32_t run_1d(id<MTLComputeCommandEncoder> enc, const char* name,
                      int64_t total, uint32_t tg_size, const P& params, const Args&... bufs) {
  id<MTLComputePipelineState> pso = MetalRuntime::instance().pipeline(name);
  if (!pso || !enc) return -1;
  enc_before_dispatch(enc, pso);
  bind_seq(enc, 0, bufs...);
  [enc setBytes:&params length:sizeof(params) atIndex:sizeof...(Args)];
  const int32_t rc = dispatch_1d(enc, pso, total, tg_size);
  if (rc == 0) enc_after_dispatch(enc);
  return rc;
}

inline bool resolve_ptrs(MetalRuntime&) { return true; }
template <typename... Rest>
inline bool resolve_ptrs(MetalRuntime& rt, const void* ptr, BufferBinding& dst, Rest&&... rest) {
  return ptr && rt.resolve_ptr(ptr, dst) && resolve_ptrs(rt, std::forward<Rest>(rest)...);
}
template <typename... Pairs>
inline MetalStream* prep_stream(void* stream, Pairs&&... pairs) {
  MetalStream* s = resolve_stream(stream);
  return (s && resolve_ptrs(MetalRuntime::instance(), std::forward<Pairs>(pairs)...)) ? s : nullptr;
}
inline bool resolve_opt(const void* ptr, const BufferBinding& fallback, BufferBinding& dst) {
  if (!ptr) { dst = fallback; return true; }
  return MetalRuntime::instance().resolve_ptr(ptr, dst);
}

inline MTLSize sz3(int64_t x, int64_t y = 1, int64_t z = 1) {
  return MTLSizeMake(static_cast<NSUInteger>(x), static_cast<NSUInteger>(y), static_cast<NSUInteger>(z));
}

inline uint32_t f32_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

inline bool expert_ptrs_equal(const LoomNvfp4ExpertPtrs& a, const LoomNvfp4ExpertPtrs& b) {
  return a.gate_w == b.gate_w && a.gate_sf == b.gate_sf && f32_bits(a.gate_scale2) == f32_bits(b.gate_scale2) &&
         a.up_w == b.up_w && a.up_sf == b.up_sf && f32_bits(a.up_scale2) == f32_bits(b.up_scale2) &&
         a.down_w == b.down_w && a.down_sf == b.down_sf && f32_bits(a.down_scale2) == f32_bits(b.down_scale2);
}
inline bool expert_ptrs_equal(const LoomFp8ExpertPtrs& a, const LoomFp8ExpertPtrs& b) {
  return a.gate_w == b.gate_w && a.gate_sf == b.gate_sf && a.up_w == b.up_w &&
         a.up_sf == b.up_sf && a.down_w == b.down_w && a.down_sf == b.down_sf;
}
inline MetalExpertDesc make_metal_desc(const LoomNvfp4ExpertPtrs& e, const BufferBinding& gw, const BufferBinding& gs,
                                       const BufferBinding& uw, const BufferBinding& us,
                                       const BufferBinding& dw, const BufferBinding& ds) {
  return MetalExpertDesc{gw.offset, gs.offset, e.gate_scale2, 0.0f,
                         uw.offset, us.offset, e.up_scale2,   0.0f,
                         dw.offset, ds.offset, e.down_scale2, 0.0f};
}
inline MetalFp8ExpertDesc make_metal_desc(const LoomFp8ExpertPtrs&, const BufferBinding& gw, const BufferBinding& gs,
                                          const BufferBinding& uw, const BufferBinding& us,
                                          const BufferBinding& dw, const BufferBinding& ds) {
  return MetalFp8ExpertDesc{gw.offset, gs.offset, uw.offset, us.offset, dw.offset, ds.offset};
}

template <typename HostPtrT, typename DescT>
bool fill_slab_descs(MetalRuntime& rt, const HostPtrT* host, int32_t n, DescT* dst, __strong id<MTLBuffer>& out_slab) {
  BufferBinding b0{};
  if (!host[0].gate_w || !rt.resolve_ptr(host[0].gate_w, b0)) return false;
  for (int32_t e = 0; e < n; ++e) {
    BufferBinding gw{}, gs{}, uw{}, us{}, dw{}, ds{};
    if (!rt.resolve_ptr(host[e].gate_w, gw) || gw.buffer != b0.buffer ||
        !rt.resolve_ptr(host[e].gate_sf, gs) || gs.buffer != b0.buffer ||
        !rt.resolve_ptr(host[e].up_w, uw) || uw.buffer != b0.buffer ||
        !rt.resolve_ptr(host[e].up_sf, us) || us.buffer != b0.buffer ||
        !rt.resolve_ptr(host[e].down_w, dw) || dw.buffer != b0.buffer ||
        !rt.resolve_ptr(host[e].down_sf, ds) || ds.buffer != b0.buffer) {
      return false;
    }
    dst[e] = make_metal_desc(host[e], gw, gs, uw, us, dw, ds);
  }
  out_slab = b0.buffer;
  return true;
}

template <typename HostPtrT, typename DescT>
bool resolve_expert_table(MetalRuntime& rt, MoeScratchState& ms,
                          std::unordered_map<const void*, CachedTableT<HostPtrT>>& cache,
                          const HostPtrT* experts_host, int32_t num_experts,
                          DescT* inline_buf, int32_t max_inline, const char* tag,
                          __strong id<MTLBuffer>& out_slab, DescBinding& out_desc) {
  if (num_experts <= max_inline) {
    if (!fill_slab_descs(rt, experts_host, num_experts, inline_buf, out_slab)) {
      std::fprintf(stderr, "[Loom][Metal] ERROR: Multi-slab %s expert table requires contiguous slab.\n", tag);
      return false;
    }
    out_desc = DescBinding{nil, inline_buf, static_cast<size_t>(num_experts) * sizeof(DescT)};
    return true;
  }
  std::lock_guard<std::mutex> lk(ms.mu);
  const void* key = static_cast<const void*>(experts_host);
  auto it = cache.find(key);
  bool hit = (it != cache.end() && it->second.num_experts == num_experts &&
              it->second.ptrs.size() == static_cast<size_t>(num_experts));
  if (hit && std::memcmp(it->second.ptrs.data(), experts_host,
                         static_cast<size_t>(num_experts) * sizeof(HostPtrT)) != 0) {
    for (int32_t e = 0; hit && e < num_experts; ++e) {
      if (!expert_ptrs_equal(it->second.ptrs[static_cast<size_t>(e)], experts_host[e])) hit = false;
    }
  }
  if (hit) {
    out_slab = it->second.slab_buf;
    out_desc = DescBinding{it->second.desc_buf, nullptr, 0};
    return true;
  }
  std::vector<DescT> descs(static_cast<size_t>(num_experts));
  if (!fill_slab_descs(rt, experts_host, num_experts, descs.data(), out_slab)) {
    std::fprintf(stderr, "[Loom][Metal] ERROR: Multi-slab %s expert table requires contiguous slab.\n", tag);
    return false;
  }
  const size_t dbytes = descs.size() * sizeof(DescT);
  id<MTLBuffer> db = (it != cache.end())
                         ? ms.next_dyn_desc(dbytes)
                         : [rt.device() newBufferWithLength:dbytes options:MTLResourceStorageModeShared];
  if (!db) return false;
  std::memcpy([db contents], descs.data(), dbytes);
  if (it != cache.end() && it->second.desc_buf) rt.retire_buffer(it->second.desc_buf);
  std::vector<HostPtrT> saved(experts_host, experts_host + num_experts);
  cache[key] = CachedTableT<HostPtrT>{out_slab, db, num_experts, std::move(saved)};
  out_desc = DescBinding{db, nullptr, 0};
  return true;
}

int32_t dispatch_rmsnorm_impl(void* stream, const void* x_bf16, const void* weight_bf16,
                              int32_t rows, int32_t dim, int32_t weight_groups, float eps,
                              int32_t add_one, void* out_bf16) {
  BufferBinding bx{}, bw{}, bo{};
  MetalStream* s = (rows > 0 && dim > 0) ? prep_stream(stream, x_bf16, bx, weight_bf16, bw, out_bf16, bo) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((dim & 3) == 0 && ((bx.offset | bw.offset | bo.offset) & 7) == 0);
  const uint32_t tg = vec4 ? ((dim <= 128) ? 32u : 256u) : ((dim <= 128) ? 128u : 256u);
  RmsNormParams p{rows, dim, weight_groups, eps, add_one};
  return run_tg(s->ensure_compute_encoder(), vec4 ? "rmsnorm_bf16_vec4_k" : "rmsnorm_bf16_k",
                sz3(rows), sz3(tg), p, bx, bw, bo);
}

int32_t dispatch_hc_up_mix_impl(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                                int32_t down_stride, const void* up_w, const void* up_sf_opt,
                                int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                int32_t lowrank_dim, void* out_bf16) {
  const bool is_fp8 = (up_sf_opt != nullptr);
  BufferBinding bh{}, bd{}, bw{}, bs{}, bo{};
  MetalStream* s = (lowrank_dim > 0 && lowrank_dim <= 512 && (lowrank_dim & (is_fp8 ? 31 : 3)) == 0)
                       ? prep_stream(stream, h_norm_bf16, bh, hc_down_bf16, bd, up_w, bw, out_bf16, bo) : nullptr;
  if (!s || (is_fp8 && !MetalRuntime::instance().resolve_ptr(up_sf_opt, bs))) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  HcUpMixParams p{num_tokens, hc_count, hidden_dim, lowrank_dim, down_stride};
  auto emit = [&](const char* kname, MTLSize grid, MTLSize tg) {
    return is_fp8 ? run_tg(enc, kname, grid, tg, p, bh, bd, bw, bs, bo)
                  : run_tg(enc, kname, grid, tg, p, bh, bd, bw, bo);
  };
    if (num_tokens >= 1 && num_tokens <= 8 && lowrank_dim <= 256) {
      static constexpr const char* kBf16[8] = {
          "hc_up_mix_m1_bf16_k", "hc_up_mix_m2_bf16_k", "hc_up_mix_m3_bf16_k", "hc_up_mix_m4_bf16_k",
          "hc_up_mix_m5_bf16_k", "hc_up_mix_m6_bf16_k", "hc_up_mix_m7_bf16_k", "hc_up_mix_m8_bf16_k"};
      static constexpr const char* kFp8[8] = {
          "hc_up_mix_fp8_m1_bf16_k", "hc_up_mix_fp8_m2_bf16_k", "hc_up_mix_fp8_m3_bf16_k", "hc_up_mix_fp8_m4_bf16_k",
          "hc_up_mix_fp8_m5_bf16_k", "hc_up_mix_fp8_m6_bf16_k", "hc_up_mix_fp8_m7_bf16_k", "hc_up_mix_fp8_m8_bf16_k"};
      const bool lr256_32r = (!is_fp8 && hc_count == 4 && lowrank_dim == 256);
      return emit((is_fp8 ? kFp8 : kBf16)[num_tokens - 1],
                  sz3(lr256_32r ? ((hidden_dim + 31) / 32) : ((hidden_dim + 7) / 8)),
                  sz3(lr256_32r ? 256 : 128));
    }
  if (num_tokens > 8 && lowrank_dim <= 256 && (lowrank_dim & 31) == 0) {
    if (MetalRuntime::instance().has_mpp()) {
      return emit(is_fp8 ? "hc_up_mix_prefill_mpp_fp8_k" : "hc_up_mix_prefill_mpp_bf16_k",
                  sz3((hidden_dim + 63) / 64, (num_tokens + 31) / 32), sz3(64));
    }
    return emit(is_fp8 ? "hc_up_mix_prefill_fp8_k" : "hc_up_mix_prefill_bf16_k",
                sz3((hidden_dim + 31) / 32, (num_tokens + 31) / 32), sz3(128));
  }
  return emit(is_fp8 ? "hc_up_mix_fp8_bf16_k" : "hc_up_mix_bf16_k",
              sz3((hidden_dim + 15) / 16, num_tokens), sz3(128));
}

int32_t dispatch_gqa_attn_impl(void* stream, const void* q_bf16, const void* k_ptr, const void* k_sf_opt,
                               const void* v_ptr, const void* v_sf_opt, const int32_t* q_positions_dev,
                               const int32_t* topk_indices_opt, int32_t topk_width, int32_t num_q_tokens,
                               int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                               float attn_scale, void* out_bf16) {
  const bool fp8 = (k_sf_opt != nullptr);
  BufferBinding bq{}, bk{}, bks{}, bv{}, bvs{}, bp{}, btk{}, bo{};
  MetalStream* s = (head_dim > 0 && head_dim <= 256 && (!fp8 || (v_sf_opt && (head_dim & 31) == 0)))
                       ? prep_stream(stream, q_bf16, bq, k_ptr, bk, v_ptr, bv, q_positions_dev, bp, out_bf16, bo) : nullptr;
  auto& rt = MetalRuntime::instance();
  const bool has_tk = (topk_indices_opt != nullptr && topk_width > 0);
  if (!s || (fp8 && !resolve_ptrs(rt, k_sf_opt, bks, v_sf_opt, bvs)) ||
      !resolve_opt(has_tk ? topk_indices_opt : nullptr, bp, btk)) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  GqaAttnParams p{num_q_tokens, kv_len, num_q_heads, num_kv_heads, head_dim, has_tk ? 1 : 0, topk_width, attn_scale};
  if (num_q_tokens > 8 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    const bool mpp = rt.has_mpp();
    if (!has_tk) {
      const char* kn = fp8 ? (mpp ? "gqa_attn_d256_prefill_mpp_fp8_k" : "gqa_attn_d256_prefill_fp8_k")
                           : (mpp ? "gqa_attn_d256_prefill_mpp_bf16_k" : "gqa_attn_d256_prefill_bf16_k");
      return fp8 ? run_tg(enc, kn, sz3((num_q_tokens + 1) / 2, num_kv_heads), sz3(mpp ? 64 : 128), p, bq, bk, bks, bv, bvs, bp, bo)
                 : run_tg(enc, kn, sz3((num_q_tokens + 1) / 2, num_kv_heads), sz3(mpp ? 64 : 128), p, bq, bk, bv, bp, bo);
    }
    if (mpp) {
      const char* kn = fp8 ? "gqa_attn_d256_sparse_prefill_mpp_fp8_k" : "gqa_attn_d256_sparse_prefill_mpp_bf16_k";
      return fp8 ? run_tg(enc, kn, sz3(num_q_tokens, num_kv_heads), sz3(64), p, bq, bk, bks, bv, bvs, bp, btk, bo)
                 : run_tg(enc, kn, sz3(num_q_tokens, num_kv_heads), sz3(64), p, bq, bk, bv, bp, btk, bo);
    }
  }
  /* Metal 4 GQA-8 Split-K Decode Attention (T <= 8, D == 256, Hq == Hkv * 8, all kv_len & sparse/dense):
   * 4x fewer KV DRAM reads (8 Q heads share 1 TG load), fixed-stride wave partition (invariant to kv_len
   * and trailing topk=-1 -> strict 0-ULP T=1 == T=8 across every boundary!), and 16B-aligned 260-float WS. */
  if (num_q_tokens <= 8 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    constexpr int32_t kSplitK = 16;
    const size_t ws_bytes =
        static_cast<size_t>(num_q_tokens) * static_cast<size_t>(num_q_heads) * kSplitK * 260ULL * sizeof(float);
    id<MTLBuffer> ws_buf = nil;
    {
      auto& ms = moe_scratch();
      std::lock_guard<std::mutex> lk(ms.mu);
      ws_buf = ms.ensure_attn_splitk(ws_bytes);
    }
    const char* sk_kn = fp8 ? "gqa_attn_d256_gqa8_splitk_fp8_k" : "gqa_attn_d256_gqa8_splitk_bf16_k";
    if (ws_buf && rt.pipeline(sk_kn) && rt.pipeline("gqa_attn_d256_splitk_reduce_k")) {
      GqaSplitKParams sp{num_q_tokens, kv_len, num_q_heads, num_kv_heads, head_dim,
                         has_tk ? 1 : 0, topk_width, kSplitK, attn_scale};
      const int32_t rc1 = fp8 ? run_tg(enc, sk_kn, sz3(num_kv_heads, kSplitK, num_q_tokens), sz3(256),
                                       sp, bq, bk, bks, bv, bvs, bp, btk, ws_buf)
                              : run_tg(enc, sk_kn, sz3(num_kv_heads, kSplitK, num_q_tokens), sz3(256),
                                       sp, bq, bk, bv, bp, btk, ws_buf);
      if (rc1 != 0) return -1;
      if (s->concurrent_mode) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      return run_tg(enc, "gqa_attn_d256_splitk_reduce_k", sz3(num_q_heads, num_q_tokens), sz3(256), sp, ws_buf, bo);
    }
  }
  const bool gqa2 = (head_dim == 256 && num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0 &&
                     ((num_q_heads / num_kv_heads) & 1) == 0);
  const char* kn = fp8 ? (gqa2 ? "gqa_attn_fp8_gqa2_k" : "gqa_attn_fp8_k")
                       : (gqa2 ? "gqa_attn_bf16_gqa2_k" : "gqa_attn_bf16_k");
  const MTLSize grid = sz3(gqa2 ? (num_q_heads / 2) : num_q_heads, num_q_tokens);
  return fp8 ? run_tg(enc, kn, grid, sz3(256), p, bq, bk, bks, bv, bvs, bp, btk, bo)
             : run_tg(enc, kn, grid, sz3(256), p, bq, bk, bv, bp, btk, bo);
}

template <typename... Args>
int32_t try_mpp_splitk_reduce(MetalRuntime& rt, MetalStream* s, id<MTLComputeCommandEncoder> enc, const char* sk_kn,
                              int32_t m, int32_t n, int32_t k, float alpha, float beta, int32_t has_bias,
                              bool f32_out, const BufferBinding& bbias, const BufferBinding& bd,
                              int32_t tile_m, int32_t tile_n, int32_t sk_override, const Args&... mat_bufs) {
  const int32_t sk = (sk_override > 0) ? sk_override : ((k >= 4096) ? 8 : 4);
  id<MTLBuffer> pbuf = nil;
  { auto& ms = moe_scratch(); std::lock_guard<std::mutex> lk(ms.mu); pbuf = ms.ensure_partial_out(static_cast<size_t>(sk) * m * n * sizeof(float)); }
  const char* red_kn = f32_out ? "gemm_splitk_reduce_f32_k" : "gemm_splitk_reduce_bf16_k";
  if (!pbuf || !rt.pipeline(sk_kn) || !rt.pipeline(red_kn)) return 1;  /* fallback */
  GemmSplitKParams sp{m, n, k, sk, alpha, beta, has_bias};
  if (run_tg(enc, sk_kn, sz3((n + tile_n - 1) / tile_n, (m + tile_m - 1) / tile_m, sk), sz3(64), sp, mat_bufs..., pbuf) != 0) return -1;
  if (s && s->concurrent_mode) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  const MTLSize th = sz3(n, m), tg = sz3(std::min<int32_t>(n, 64), std::min<int32_t>(m, 4));
  return f32_out ? run_th(enc, red_kn, th, tg, sp, pbuf, bd)
                 : run_th(enc, red_kn, th, tg, sp, pbuf, bbias, bd);
}

int32_t dispatch_gemm_bf16_impl(void* stream, const void* a_bf16, const void* b_bf16, const void* bias_opt,
                                int32_t m, int32_t n, int32_t k, float alpha, float beta, bool f32_out, void* d_out) {
  BufferBinding ba{}, bb{}, bbias{}, bd{};
  MetalStream* s = (m > 0 && n > 0 && k > 0) ? prep_stream(stream, a_bf16, ba, b_bf16, bb, d_out, bd) : nullptr;
  const bool has_bias = (!f32_out && bias_opt != nullptr);
  if (!s || !resolve_opt(has_bias ? bias_opt : nullptr, bd, bbias)) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc) return -1;
  auto& rt = MetalRuntime::instance();
  GemmParams p{m, n, k, alpha, beta, has_bias ? 1 : 0};
  auto emit = [&](const char* kn, MTLSize grid, MTLSize tg) {
    return f32_out ? run_tg(enc, kn, grid, tg, p, ba, bb, bd) : run_tg(enc, kn, grid, tg, p, ba, bb, bbias, bd);
  };
  if (m <= 8) {
    if ((k & 3) == 0 && n <= 512 && k >= 4096) {
      static constexpr const char* kSnBf[8] = {
          "gemm_bf16_small_n_m1_k", "gemm_bf16_small_n_m2_k", "gemm_bf16_small_n_m3_k", "gemm_bf16_small_n_m4_k",
          "gemm_bf16_small_n_m5_k", "gemm_bf16_small_n_m6_k", "gemm_bf16_small_n_m7_k", "gemm_bf16_small_n_m8_k"};
      static constexpr const char* kSnF32[8] = {
          "gemm_bf16_f32out_small_n_m1_k", "gemm_bf16_f32out_small_n_m2_k", "gemm_bf16_f32out_small_n_m3_k", "gemm_bf16_f32out_small_n_m4_k",
          "gemm_bf16_f32out_small_n_m5_k", "gemm_bf16_f32out_small_n_m6_k", "gemm_bf16_f32out_small_n_m7_k", "gemm_bf16_f32out_small_n_m8_k"};
      return emit((f32_out ? kSnF32 : kSnBf)[m - 1], sz3(n), sz3(256));
    }
    if ((k & 3) == 0 && m >= 4 && n >= 16384) {
      static constexpr const char* k2rBf[8] = {
          "gemm_bf16_m1_k", "gemm_bf16_m2_k", "gemm_bf16_m3_k", "gemm_bf16_m4_k",
          "gemm_bf16_m5_k", "gemm_bf16_m6_k", "gemm_bf16_m7_k", "gemm_bf16_m8_k"};
      static constexpr const char* k2rF32[8] = {
          "gemm_bf16_f32out_m1_k", "gemm_bf16_f32out_m2_k", "gemm_bf16_f32out_m3_k", "gemm_bf16_f32out_m4_k",
          "gemm_bf16_f32out_m5_k", "gemm_bf16_f32out_m6_k", "gemm_bf16_f32out_m7_k", "gemm_bf16_f32out_m8_k"};
      return emit((f32_out ? k2rF32 : k2rBf)[m - 1], sz3((n + 7) / 8), sz3(128));
    }
    if ((k & 3) == 0) {
      static constexpr const char* k1rBf[8] = {
          "gemm_bf16_1row_m1_k", "gemm_bf16_1row_m2_k", "gemm_bf16_1row_m3_k", "gemm_bf16_1row_m4_k",
          "gemm_bf16_1row_m5_k", "gemm_bf16_1row_m6_k", "gemm_bf16_1row_m7_k", "gemm_bf16_1row_m8_k"};
      static constexpr const char* k1rF32[8] = {
          "gemm_bf16_f32out_1row_m1_k", "gemm_bf16_f32out_1row_m2_k", "gemm_bf16_f32out_1row_m3_k", "gemm_bf16_f32out_1row_m4_k",
          "gemm_bf16_f32out_1row_m5_k", "gemm_bf16_f32out_1row_m6_k", "gemm_bf16_f32out_1row_m7_k", "gemm_bf16_f32out_1row_m8_k"};
      return emit((f32_out ? k1rF32 : k1rBf)[m - 1], sz3((n + 3) / 4), sz3(128));
    }
    return emit(f32_out ? "gemm_bf16_f32out_small_m_k" : "gemm_bf16_small_m_k", sz3((n + 3) / 4), sz3(128));
  }
  if (rt.has_mpp()) {
    if ((n <= 1025 && k >= 2048) || (m <= 32 && n <= 2048 && k >= 4096)) {
      const int32_t sk_ov = (n > 1025) ? 4 : 0;
      const int32_t rc = try_mpp_splitk_reduce(rt, s, enc, "gemm_bf16_mpp_sk_k", m, n, k, alpha, beta, has_bias ? 1 : 0, f32_out, bbias, bd, 32, 64, sk_ov, ba, bb);
      if (rc <= 0) return rc;
    }
    const bool big = (m >= 64 && n >= 256);
    const char* kn = f32_out ? (big ? "gemm_bf16_mpp_f32out_64x128_k" : "gemm_bf16_mpp_f32out_32x64_k")
                             : (big ? "gemm_bf16_mpp_64x128_k" : "gemm_bf16_mpp_32x64_k");
    return emit(kn, sz3(big ? ((n + 127) / 128) : ((n + 63) / 64), big ? ((m + 63) / 64) : ((m + 31) / 32)), sz3(big ? 128 : 64));
  }
  return emit(f32_out ? "gemm_bf16_f32out_tiled_k" : "gemm_bf16_tiled_k", sz3((n + 63) / 64, (m + 31) / 32), sz3(128));
}

int32_t dispatch_fp8_g32_linear_impl(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16,
                                     int32_t m, int32_t n, int32_t k, float beta, bool f32_out, void* out_ptr) {
  BufferBinding ba{}, bw{}, bs{}, bo{};
  MetalStream* s = (m > 0 && n > 0 && k > 0 && (k & 31) == 0) ? prep_stream(stream, a_bf16, ba, b_fp8, bw, b_sf_f16, bs, out_ptr, bo) : nullptr;
  id<MTLComputeCommandEncoder> enc = s ? s->ensure_compute_encoder() : nil;
  if (!enc) return -1;
  auto& rt = MetalRuntime::instance();
  Fp8G32LinearParams p{m, n, k, beta};
  if (m <= 8) {
    if (n <= 512 && k >= 2048) {
      static constexpr const char* kSnBf16[8] = {
          "fp8_g32_small_n_m1_bf16_k", "fp8_g32_small_n_m2_bf16_k", "fp8_g32_small_n_m3_bf16_k", "fp8_g32_small_n_m4_bf16_k",
          "fp8_g32_small_n_m5_bf16_k", "fp8_g32_small_n_m6_bf16_k", "fp8_g32_small_n_m7_bf16_k", "fp8_g32_small_n_m8_bf16_k"};
      static constexpr const char* kSnF32[8] = {
          "fp8_g32_small_n_m1_f32out_k", "fp8_g32_small_n_m2_f32out_k", "fp8_g32_small_n_m3_f32out_k", "fp8_g32_small_n_m4_f32out_k",
          "fp8_g32_small_n_m5_f32out_k", "fp8_g32_small_n_m6_f32out_k", "fp8_g32_small_n_m7_f32out_k", "fp8_g32_small_n_m8_f32out_k"};
      return run_tg(enc, (f32_out ? kSnF32 : kSnBf16)[m - 1], sz3(n), sz3(256), p, ba, bw, bs, bo);
    }
    if (rt.has_mpp() && n >= 8192 && (k & 127) == 0 &&
        rt.pipeline(f32_out ? "fp8_g32_mpp_h_8x16x128_f32out_k" : "fp8_g32_mpp_h_8x16x128_bf16_k")) {
      return run_tg(enc, f32_out ? "fp8_g32_mpp_h_8x16x128_f32out_k" : "fp8_g32_mpp_h_8x16x128_bf16_k",
                    sz3((n + 15) / 16), sz3(64), p, ba, bw, bs, bo);
    }
    static constexpr const char* kBf16[8] = {
        "fp8_g32_m1_bf16_k", "fp8_g32_m2_bf16_k", "fp8_g32_m3_bf16_k", "fp8_g32_m4_bf16_k",
        "fp8_g32_m5_bf16_k", "fp8_g32_m6_bf16_k", "fp8_g32_m7_bf16_k", "fp8_g32_m8_bf16_k"};
    static constexpr const char* kF32[8] = {
        "fp8_g32_m1_f32out_k", "fp8_g32_m2_f32out_k", "fp8_g32_m3_f32out_k", "fp8_g32_m4_f32out_k",
        "fp8_g32_m5_f32out_k", "fp8_g32_m6_f32out_k", "fp8_g32_m7_f32out_k", "fp8_g32_m8_f32out_k"};
    return run_tg(enc, (f32_out ? kF32 : kBf16)[m - 1], sz3((n + 7) / 8), sz3(128), p, ba, bw, bs, bo);
  }
  if (rt.has_mpp()) {
    if (n <= 1025 && k >= 2048) {
      const int32_t rc = try_mpp_splitk_reduce(rt, s, enc, "fp8_g32_mpp_sk_k", m, n, k, 1.0f, beta, 0, f32_out, bo, bo, 32, 64, 0, ba, bw, bs);
      if (rc <= 0) return rc;
    }
    const bool use64 = (m > 32);
    const char* kn = use64 ? (f32_out ? "fp8_g32_mpp_64x64_f32out_k" : "fp8_g32_mpp_64x64_bf16_k")
                           : (f32_out ? "fp8_g32_mpp_32x64_f32out_k" : "fp8_g32_mpp_32x64_bf16_k");
    return run_tg(enc, kn, sz3((n + 63) / 64, use64 ? ((m + 63) / 64) : ((m + 31) / 32)), sz3(64), p, ba, bw, bs, bo);
  }
  return run_tg(enc, f32_out ? "fp8_g32_tiled_f32out_k" : "fp8_g32_tiled_bf16_k", sz3((n + 63) / 64, (m + 31) / 32), sz3(128), p, ba, bw, bs, bo);
}

int32_t dispatch_nvfp4_linear_impl(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf,
                                   float b_scale2, int32_t m, int32_t n, int32_t k, bool f32_out, void* out_ptr) {
  BufferBinding ba{}, bw{}, bs{}, bo{};
  MetalStream* s = (m > 0 && n > 0 && k > 0 && (k & 15) == 0) ? prep_stream(stream, a_bf16, ba, b_nvfp4, bw, b_sf, bs, out_ptr, bo) : nullptr;
  id<MTLComputeCommandEncoder> enc = s ? s->ensure_compute_encoder() : nil;
  if (!enc) return -1;
  auto& rt = MetalRuntime::instance();
  Nvfp4LinearParams p{m, n, k, b_scale2};
  const bool aligned_mpp = ((bw.offset & 15u) == 0u) && ((bs.offset & 1u) == 0u);
  const bool aligned_1row =
      ((ba.offset & 7u) == 0u) && ((bs.offset & 1u) == 0u) &&
      (((k & 31) == 0) ? ((bw.offset & 15u) == 0u) : ((bw.offset & 7u) == 0u));
  static constexpr const char* kSnBf16[8] = {
      "nvfp4_small_n_m1_bf16_k", "nvfp4_small_n_m2_bf16_k", "nvfp4_small_n_m3_bf16_k", "nvfp4_small_n_m4_bf16_k",
      "nvfp4_small_n_m5_bf16_k", "nvfp4_small_n_m6_bf16_k", "nvfp4_small_n_m7_bf16_k", "nvfp4_small_n_m8_bf16_k"};
  static constexpr const char* kSnF32[8] = {
      "nvfp4_small_n_m1_f32out_k", "nvfp4_small_n_m2_f32out_k", "nvfp4_small_n_m3_f32out_k", "nvfp4_small_n_m4_f32out_k",
      "nvfp4_small_n_m5_f32out_k", "nvfp4_small_n_m6_f32out_k", "nvfp4_small_n_m7_f32out_k", "nvfp4_small_n_m8_f32out_k"};
  static constexpr const char* kBf16[8] = {
      "nvfp4_m1_bf16_k", "nvfp4_m2_bf16_k", "nvfp4_m3_bf16_k", "nvfp4_m4_bf16_k",
      "nvfp4_m5_bf16_k", "nvfp4_m6_bf16_k", "nvfp4_m7_bf16_k", "nvfp4_m8_bf16_k"};
  static constexpr const char* kF32[8] = {
      "nvfp4_m1_f32out_k", "nvfp4_m2_f32out_k", "nvfp4_m3_f32out_k", "nvfp4_m4_f32out_k",
      "nvfp4_m5_f32out_k", "nvfp4_m6_f32out_k", "nvfp4_m7_f32out_k", "nvfp4_m8_f32out_k"};
  if (m <= 8) {
    if (rt.has_mpp() && n >= 4096 && k >= 4096 && (k & 127) == 0 && aligned_mpp) {
      const char* kn = f32_out ? "nvfp4_mpp_h_8x16x128_f32out_k" : "nvfp4_mpp_h_8x16x128_bf16_k";
      if (rt.pipeline(kn)) {
        return run_tg(enc, kn, sz3((n + 15) / 16), sz3(64), p, ba, bw, bs, bo);
      }
    }
    if (f32_out && m >= 3 && rt.has_mpp() && n >= 8192 && (k & 127) == 0 &&
        rt.pipeline("nvfp4_mpp_h_8x16x128_f32out_k")) {
      return run_tg(enc, "nvfp4_mpp_h_8x16x128_f32out_k", sz3((n + 15) / 16), sz3(64), p, ba, bw, bs, bo);
    }
    if (n <= 1025 && k >= 1024) {
      return run_tg(enc, (f32_out ? kSnF32 : kSnBf16)[m - 1], sz3(n), sz3(256), p, ba, bw, bs, bo);
    }
    if (aligned_1row) {
      return run_tg(enc, (f32_out ? kF32 : kBf16)[m - 1], sz3((n + 3) / 4), sz3(128), p, ba, bw, bs, bo);
    }
    return run_tg(enc, f32_out ? "nvfp4_tiled_f32out_k" : "nvfp4_tiled_bf16_k",
                  sz3((n + 31) / 32, (m + 31) / 32), sz3(128), p, ba, bw, bs, bo);
  }
  if (rt.has_mpp() && (k & 31) == 0) {
    if (m <= 16 && !(n >= 4096 && k >= 4096) && !(f32_out && n >= 8192)) {
      /* Preserve strict 0-ULP M<=8 vs M=9..16 invariance on shapes where m<=8 uses the SIMD path. */
      const bool use_small_n = (n <= 1025 && k >= 1024);
      if (use_small_n || aligned_1row) {
        const size_t out_elem_bytes = f32_out ? sizeof(float) : sizeof(uint16_t);
        for (int32_t m0 = 0; m0 < m; m0 += 8) {
          const int32_t cm = std::min<int32_t>(8, m - m0);
          const size_t a_off = static_cast<size_t>(m0) * static_cast<size_t>(k) * sizeof(uint16_t);
          const size_t o_off = static_cast<size_t>(m0) * static_cast<size_t>(n) * out_elem_bytes;
          BufferBinding ba_c{ba.buffer, ba.offset + a_off, (ba.remaining > a_off) ? (ba.remaining - a_off) : 0u};
          BufferBinding bo_c{bo.buffer, bo.offset + o_off, (bo.remaining > o_off) ? (bo.remaining - o_off) : 0u};
          Nvfp4LinearParams pc{cm, n, k, b_scale2};
          const int32_t rc = use_small_n
                                 ? run_tg(enc, (f32_out ? kSnF32 : kSnBf16)[cm - 1], sz3(n), sz3(256), pc, ba_c, bw, bs, bo_c)
                                 : run_tg(enc, (f32_out ? kF32 : kBf16)[cm - 1], sz3((n + 3) / 4), sz3(128), pc, ba_c, bw, bs, bo_c);
          if (rc != 0) return rc;
        }
        return 0;
      }
    }
    if (m <= 16 && (k & 127) == 0 && aligned_mpp) {
      if (n <= 2048 && rt.pipeline(f32_out ? "nvfp4_mpp_h_16x16x128_f32out_k" : "nvfp4_mpp_h_16x16x128_bf16_k")) {
        return run_tg(enc, f32_out ? "nvfp4_mpp_h_16x16x128_f32out_k" : "nvfp4_mpp_h_16x16x128_bf16_k",
                      sz3((n + 15) / 16, 1), sz3(64), p, ba, bw, bs, bo);
      }
      if (rt.pipeline(f32_out ? "nvfp4_mpp_h_16x32x128_f32out_k" : "nvfp4_mpp_h_16x32x128_bf16_k")) {
        return run_tg(enc, f32_out ? "nvfp4_mpp_h_16x32x128_f32out_k" : "nvfp4_mpp_h_16x32x128_bf16_k",
                      sz3((n + 31) / 32, 1), sz3(128), p, ba, bw, bs, bo);
      }
    }
    if ((k & 63) == 0 && aligned_mpp &&
        rt.pipeline(f32_out ? "nvfp4_mpp_h_32x64x64_f32out_k" : "nvfp4_mpp_h_32x64x64_bf16_k")) {
      return run_tg(enc, f32_out ? "nvfp4_mpp_h_32x64x64_f32out_k" : "nvfp4_mpp_h_32x64x64_bf16_k",
                    sz3((n + 63) / 64, (m + 31) / 32), sz3(128), p, ba, bw, bs, bo);
    }
    return run_tg(enc, f32_out ? "nvfp4_mpp_64x64_f32out_k" : "nvfp4_mpp_64x64_bf16_k", sz3((n + 63) / 64, (m + 63) / 64), sz3(64), p, ba, bw, bs, bo);
  }
  /* On MSL 3.1 (macOS 14/15 & Paravirtual GPU without Metal 4 MPP), chunk m=9..16 into <=8-row
   * slices with the exact same 32-lane SIMD K-reduction kernel as m=1..8 for 0-ULP M-invariance. */
  if (!rt.has_mpp() && m <= 16) {
    const bool use_small_n = (n <= 1025 && k >= 1024);
    if (use_small_n || aligned_1row) {
      const size_t out_elem_bytes = f32_out ? sizeof(float) : sizeof(uint16_t);
      for (int32_t m0 = 0; m0 < m; m0 += 8) {
        const int32_t cm = std::min<int32_t>(8, m - m0);
        const size_t a_off = static_cast<size_t>(m0) * static_cast<size_t>(k) * sizeof(uint16_t);
        const size_t o_off = static_cast<size_t>(m0) * static_cast<size_t>(n) * out_elem_bytes;
        BufferBinding ba_c{ba.buffer, ba.offset + a_off, (ba.remaining > a_off) ? (ba.remaining - a_off) : 0u};
        BufferBinding bo_c{bo.buffer, bo.offset + o_off, (bo.remaining > o_off) ? (bo.remaining - o_off) : 0u};
        Nvfp4LinearParams pc{cm, n, k, b_scale2};
        const int32_t rc = use_small_n
            ? run_tg(enc, (f32_out ? kSnF32 : kSnBf16)[cm - 1], sz3(n), sz3(256), pc, ba_c, bw, bs, bo_c)
            : run_tg(enc, (f32_out ? kF32 : kBf16)[cm - 1], sz3((n + 3) / 4), sz3(128), pc, ba_c, bw, bs, bo_c);
        if (rc != 0) return -1;
      }
      return 0;
    }
  }
  return run_tg(enc, f32_out ? "nvfp4_tiled_f32out_k" : "nvfp4_tiled_bf16_k", sz3((n + 31) / 32, (m + 31) / 32), sz3(128), p, ba, bw, bs, bo);
}

int32_t dispatch_moe_reduce(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> partial_buf,
                            const BufferBinding& bids, const BufferBinding& bwts, const BufferBinding& bo,
                            int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, int32_t red_phase) {
  const bool vec4_red = ((hidden_dim & 3) == 0 && (bo.offset & 7) == 0);
  const int32_t gx = vec4_red ? (hidden_dim >> 2) : hidden_dim;
  MoeSplitParams rp{num_tokens, top_k, hidden_dim, inter_dim, red_phase};
  return run_th(enc, vec4_red ? "nvfp4_moe_reduce_vec4_k" : "nvfp4_moe_reduce_k",
                sz3(gx, num_tokens), sz3(std::min<int32_t>(gx, 256)), rp, partial_buf, bids, bwts, bo);
}

/* Unified Metal MoE Top-K dispatcher for both NVFP4 (is_fp8=false) and FP8 (is_fp8=true). */
template <bool kIsFp8, typename HostPtrT, typename DescT, typename SmallParamsT, typename GroupParamsT>
int32_t dispatch_moe_common(void* stream, const void* x_bf16, const HostPtrT* experts_host,
                            int32_t num_experts_total, const int32_t* topk_ids_dev, const float* topk_weights_dev,
                            int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim,
                            int32_t phase, const SmallParamsT& sp, const GroupParamsT& gp,
                            const char* kn_grp_gu, const char* kn_grp_dn,
                            const char* kn_uniq_gu, const char* kn_uniq_dn,
                            const char* kn_t1_gu, const char* kn_t1_dn,
                            const char* kn_split_dn, const char* kn_acc_dn,
                            void* out_bf16, const float** out_partial_dev_opt = nullptr) {
  if (out_partial_dev_opt) *out_partial_dev_opt = nullptr;
  auto& rt = MetalRuntime::instance();
  MetalStream* s = resolve_stream(stream);
  BufferBinding bx{}, bids{}, bwts{}, bo{};
  if (!s || !rt.resolve_ptr(x_bf16, bx) || !rt.resolve_ptr(topk_ids_dev, bids) ||
      !rt.resolve_ptr(topk_weights_dev, bwts) ||
      !(out_partial_dev_opt ? resolve_opt(out_bf16, bx, bo) : rt.resolve_ptr(out_bf16, bo))) return -1;

  auto& ms = moe_scratch();
  static constexpr int32_t kMaxInline = static_cast<int32_t>(4096ULL / sizeof(DescT));
  DescT inline_descs[kMaxInline];
  id<MTLBuffer> slab_buf = nil;
  DescBinding desc_bind{};
  if constexpr (kIsFp8) {
    if (!resolve_expert_table(rt, ms, ms.fp8_tables, experts_host, num_experts_total,
                              inline_descs, 64, "FP8", slab_buf, desc_bind)) return -1;
  } else {
    if (!resolve_expert_table(rt, ms, ms.tables, experts_host, num_experts_total,
                              inline_descs, kMaxInline, "NVFP4", slab_buf, desc_bind)) return -1;
  }

  const bool is_split = (phase == 1 || phase == 2);
  const bool use_grouped = (phase == 0 && num_tokens >= 16 && num_experts_total <= 512 &&
                            top_k <= 255 && (hidden_dim & 31) == 0 && (inter_dim & 31) == 0);
  const bool use_uniq = (!use_grouped && num_tokens >= 2 && num_tokens <= 8 && num_tokens * top_k <= 64);
  const bool use_park = kIsFp8 ? (!use_grouped && !use_uniq) : (!use_grouped && !use_uniq && num_tokens == 1 && top_k <= 8);
  const bool need_partial = kIsFp8 || is_split || use_park || use_uniq || use_grouped;
  const bool skip_reduce = (out_partial_dev_opt != nullptr && phase == 0 && need_partial);
  if (!skip_reduce && !out_bf16) return -1;
  const size_t mid_need = static_cast<size_t>(num_tokens) * top_k * inter_dim * 2ULL;
  const size_t partial_need = need_partial ? (static_cast<size_t>(num_tokens) * top_k * hidden_dim * sizeof(float)) : 0ULL;

  id<MTLBuffer> mid_buf = nil, partial_buf = nil, grp_cnt = nil, grp_off = nil, grp_pairs = nil, uniq_buf = nil;
  {
    std::lock_guard<std::mutex> lk(ms.mu);
    mid_buf = ms.ensure_mid(mid_need);
    if (need_partial) partial_buf = ms.ensure_partial_out(partial_need);
    if (use_uniq) uniq_buf = ms.ensure_uniq_dedup();
    if (use_grouped) {
      if (!ms.ensure_grp_moe(static_cast<size_t>(num_tokens) * top_k)) return -1;
      grp_cnt = ms.grp_cnt_buf; grp_off = ms.grp_off_buf; grp_pairs = ms.grp_pairs_buf;
    }
  }
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc || !mid_buf || (need_partial && !partial_buf) || (use_uniq && !uniq_buf)) return -1;

  auto finish_partial = [&]() -> int32_t {
    if (skip_reduce) {
      *out_partial_dev_opt = reinterpret_cast<const float*>(&kMetalMoePartialSentinel);
      return 0;
    }
    if (phase == 1) return 0;
    if (s->concurrent_mode) s->concurrent_barrier();
    return dispatch_moe_reduce(s->ensure_compute_encoder(), partial_buf, bids, bwts, bo,
                               num_tokens, top_k, hidden_dim, inter_dim, phase);
  };

  if (use_grouped) {
    const bool mpp = rt.has_mpp();
    MoeGroupParams sort_p{num_tokens, top_k, num_experts_total, hidden_dim, inter_dim};
    if (run_tg(enc, "nvfp4_moe_group_sort_k", sz3(1), sz3(256), sort_p, bids, grp_cnt, grp_off, grp_pairs) != 0) return -1;
    if (s->concurrent_mode) s->concurrent_barrier();
    if (run_tg(enc, kn_grp_gu, sz3(mpp ? ((inter_dim + 63) / 64) : ((inter_dim + 31) / 32), num_experts_total),
               sz3(mpp ? 64 : 128), gp, bx, slab_buf, desc_bind, grp_cnt, grp_off, grp_pairs, mid_buf) != 0) return -1;
    if (s->concurrent_mode) s->concurrent_barrier();
    if (run_tg(enc, kn_grp_dn, sz3((hidden_dim + 63) / 64, num_experts_total),
               sz3(mpp ? 64 : 128), gp, mid_buf, slab_buf, desc_bind, grp_cnt, grp_off, grp_pairs, bwts, partial_buf) != 0) {
      return -1;
    }
    return finish_partial();
  }
  if (use_uniq) {
    const int32_t total_slots = num_tokens * top_k;
    const int32_t gx_gu1 = (inter_dim + 3) / 4;
    const int32_t gx_dn1 = (hidden_dim + 31) / 32;
    const int32_t gx_gu2 = (inter_dim + 3) / 4;
    const int32_t gx_dn2 = (hidden_dim + 31) / 32;
    const int32_t gx_gum = (inter_dim + 3) / 4;
    const int32_t gx_dnm = (hidden_dim + 15) / 16;
    MoeDedupParams dp{total_slots, num_experts_total, gx_gu1, gx_dn1, gx_gu2, gx_dn2, gx_gum, gx_dnm};
    if constexpr (!kIsFp8) {
      if (run_tg(enc, "moe_small_t_dedup_k", sz3(1), sz3(64), dp, bids, uniq_buf) != 0) return -1;
      /* Explicit buffer barrier guarantees indirect-dispatch args written by moe_small_t_dedup_k are visible. */
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      constexpr NSUInteger kOffGu1 = offsetof(MoeSmallTDedupLayout, ind_gu_cnt1);
      constexpr NSUInteger kOffDn1 = offsetof(MoeSmallTDedupLayout, ind_dn_cnt1);
      constexpr NSUInteger kOffGu2 = offsetof(MoeSmallTDedupLayout, ind_gu_cnt2);
      constexpr NSUInteger kOffDn2 = offsetof(MoeSmallTDedupLayout, ind_dn_cnt2);
      constexpr NSUInteger kOffGum = offsetof(MoeSmallTDedupLayout, ind_gu_multi);
      constexpr NSUInteger kOffDnm = offsetof(MoeSmallTDedupLayout, ind_dn_multi);
      if (run_tg_indirect(enc, "nvfp4_moe_uniq_gu_cnt1_k", uniq_buf, kOffGu1, sz3(128),
                          sp, bx, slab_buf, desc_bind, uniq_buf, mid_buf) != 0 ||
          run_tg_indirect(enc, "nvfp4_moe_uniq_gu_cnt2_k", uniq_buf, kOffGu2, sz3(128),
                          sp, bx, slab_buf, desc_bind, uniq_buf, mid_buf) != 0 ||
          run_tg_indirect(enc, "nvfp4_moe_uniq_gu_multi_k", uniq_buf, kOffGum, sz3(128),
                          sp, bx, slab_buf, desc_bind, uniq_buf, mid_buf) != 0) {
        return -1;
      }
      if (s->concurrent_mode) s->concurrent_barrier();
      if (run_tg_indirect(enc, "nvfp4_moe_uniq_dn_cnt1_k", uniq_buf, kOffDn1, sz3(128),
                          sp, mid_buf, slab_buf, desc_bind, uniq_buf, bwts, partial_buf) != 0 ||
          run_tg_indirect(enc, "nvfp4_moe_uniq_dn_cnt2_k", uniq_buf, kOffDn2, sz3(128),
                          sp, mid_buf, slab_buf, desc_bind, uniq_buf, bwts, partial_buf) != 0 ||
          run_tg_indirect(enc, "nvfp4_moe_uniq_dn_multi_k", uniq_buf, kOffDnm, sz3(128),
                          sp, mid_buf, slab_buf, desc_bind, uniq_buf, bwts, partial_buf) != 0) {
        return -1;
      }
    } else {
      if (run_tg(enc, "moe_small_t_dedup_k", sz3(1), sz3(64), dp, bids, uniq_buf) != 0) return -1;
      if (s->concurrent_mode) s->concurrent_barrier();
      if (run_tg(enc, kn_uniq_gu, sz3((inter_dim + 7) / 8, total_slots), sz3(128), sp, bx, slab_buf, desc_bind, uniq_buf, mid_buf) != 0) return -1;
      if (s->concurrent_mode) s->concurrent_barrier();
      if (run_tg(enc, kn_uniq_dn, sz3((hidden_dim + 15) / 16, total_slots), sz3(128), sp, mid_buf, slab_buf, desc_bind, uniq_buf, bwts, partial_buf) != 0) {
        return -1;
      }
    }
    return finish_partial();
  }
  if constexpr (!kIsFp8) {
    if (use_park) {
      if (run_tg(enc, "nvfp4_moe_gu_1row_k", sz3((inter_dim + 3) / 4, num_tokens, top_k), sz3(128),
                 sp, bx, slab_buf, desc_bind, bids, mid_buf) != 0) return -1;
      if (s->concurrent_mode) s->concurrent_barrier();
      if (run_tg(enc, "nvfp4_moe_dn_mlp4_k", sz3((hidden_dim + 31) / 32, num_tokens, top_k), sz3(128),
                 sp, mid_buf, slab_buf, desc_bind, bids, bwts, partial_buf) != 0) {
        return -1;
      }
      return finish_partial();
    }
  }
  if (run_tg(enc, use_park ? kn_t1_gu : "nvfp4_moe_gate_up_swiglu_k",
             sz3((inter_dim + 7) / 8, num_tokens, top_k), sz3(128), sp, bx, slab_buf, desc_bind, bids, mid_buf) != 0) {
    return -1;
  }
  if (s->concurrent_mode) s->concurrent_barrier();
  if (use_park) {
    if (run_tg(enc, kn_t1_dn, sz3((hidden_dim + 7) / 8, num_tokens, top_k), sz3(128),
               sp, mid_buf, slab_buf, desc_bind, bids, bwts, partial_buf) != 0) return -1;
    return finish_partial();
  }
  if (is_split) {
    MoeSplitParams msp{num_tokens, top_k, hidden_dim, inter_dim, phase};
    return run_tg(enc, kn_split_dn, sz3((hidden_dim + 7) / 8, num_tokens), sz3(128),
                  msp, mid_buf, slab_buf, desc_bind, bids, bwts, partial_buf, bo);
  }
  return run_tg(enc, kn_acc_dn, sz3((hidden_dim + 7) / 8, num_tokens), sz3(128),
                sp, mid_buf, slab_buf, desc_bind, bids, bwts, bo);
}

int32_t dispatch_argmax_f32_impl(void* stream, const float* logits_f32, int32_t num_rows, int32_t vocab_size,
                                 int32_t emit_prob, int32_t* out_ids_dev, float* out_probs_dev) {
  BufferBinding bl{}, bi{}, bp{};
  MetalStream* s = (num_rows > 0 && vocab_size > 0 && (!emit_prob || out_probs_dev))
                       ? prep_stream(stream, logits_f32, bl, out_ids_dev, bi) : nullptr;
  if (!s || !resolve_opt(emit_prob ? out_probs_dev : nullptr, bi, bp)) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc) return -1;
  if (vocab_size >= 8192) {
    constexpr int32_t kChunks = 64;
    id<MTLBuffer> tids = nil, tvals = nil;
    {
      auto& ms = moe_scratch();
      std::lock_guard<std::mutex> lk(ms.mu);
      if (!ms.ensure_topk_tmp(static_cast<size_t>(num_rows) * kChunks * 2u)) return -1;
      tids = ms.topk_ids_tmp; tvals = ms.topk_vals_tmp;
    }
    ArgmaxParams p{num_rows, vocab_size, emit_prob, kChunks};
    if (run_tg(enc, "argmax_f32_stage1_k", sz3(kChunks, num_rows), sz3(256), p, bl, tids, tvals) != 0) return -1;
    return run_tg(enc, "argmax_f32_stage2_k", sz3(num_rows), sz3(64), p, tids, tvals, bi, bp);
  }
  ArgmaxParams p{num_rows, vocab_size, emit_prob, 1};
  return run_tg(enc, "argmax_f32_k", sz3(num_rows), sz3(256), p, bl, bi, bp);
}

int32_t dispatch_gqa_attn_paged_impl(void* stream, const void* q_bf16, const void* k_pool, const void* k_sf_opt,
                                     const void* v_pool, const void* v_sf_opt, const int32_t* req_page_table,
                                     const int32_t* req_slots, const int32_t* token_to_seq,
                                     const int32_t* q_positions_dev, const int32_t* topk_indices_opt,
                                     int32_t topk_width, int32_t sparse_budget, int32_t max_pages_per_seq,
                                     int32_t page_size, int32_t num_q_tokens, int32_t num_q_heads,
                                     int32_t num_kv_heads, int32_t head_dim, float attn_scale, void* out_bf16) {
  const bool fp8 = (k_sf_opt != nullptr);
  BufferBinding bq{}, bk{}, bks{}, bv{}, bvs{}, bpt{}, brs{}, bt2s{}, bpos{}, btk{}, bo{};
  MetalStream* s = (num_q_tokens > 0 && head_dim == 256 && page_size > 0 && max_pages_per_seq > 0 && (!fp8 || v_sf_opt))
                       ? prep_stream(stream, q_bf16, bq, k_pool, bk, v_pool, bv, req_page_table, bpt,
                                     req_slots, brs, token_to_seq, bt2s, q_positions_dev, bpos, out_bf16, bo) : nullptr;
  const bool has_tk = (topk_indices_opt != nullptr && topk_width > 0);
  if (!s || (fp8 && !resolve_ptrs(MetalRuntime::instance(), k_sf_opt, bks, v_sf_opt, bvs)) ||
      !resolve_opt(has_tk ? topk_indices_opt : nullptr, bpos, btk)) return -1;
  PagedGqaParams p{num_q_tokens, num_q_heads, num_kv_heads, head_dim, has_tk ? 1 : 0,
                   topk_width, sparse_budget, max_pages_per_seq, page_size, attn_scale};
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  /* Use the exact same GQA-8 D256 Split-K(16) reduction topology as per-row (T=1) linear decode GQA attention for
   * ALL num_q_tokens >= 1, tiled in <=8-token chunks so scratch stays bounded (~2.5 MiB) and paged decode matches
   * per-row linear decode at 0-ULP across every batch size (including T=8->9 and T=16->17 boundaries) on all Apple
   * Silicon and Paravirtual Metal GPUs. (Note: T>8 linear prefill uses a distinct tiled prefill reduction order.) */
  if (head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    constexpr int32_t kSplitK = 16;
    constexpr int32_t kChunkT = 8;
    const int32_t max_chunk_t = std::min<int32_t>(num_q_tokens, kChunkT);
    const size_t ws_bytes =
        static_cast<size_t>(max_chunk_t) * static_cast<size_t>(num_q_heads) * kSplitK * 260ULL * sizeof(float);
    id<MTLBuffer> ws_buf = nil;
    {
      auto& ms = moe_scratch();
      std::lock_guard<std::mutex> lk(ms.mu);
      ws_buf = ms.ensure_attn_splitk(ws_bytes);
    }
    auto& rt = MetalRuntime::instance();
    const char* sk_kn = fp8 ? "gqa_attn_paged_d256_gqa8_splitk_fp8_k" : "gqa_attn_paged_d256_gqa8_splitk_bf16_k";
    if (ws_buf && rt.pipeline(sk_kn) && rt.pipeline("gqa_attn_d256_splitk_reduce_k")) {
      auto slice_b = [](const BufferBinding& b, size_t byte_off) -> BufferBinding {
        return BufferBinding{b.buffer, b.offset + byte_off,
                             (b.remaining > byte_off) ? (b.remaining - byte_off) : 0};
      };
      const size_t q_tok_bytes = static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim) * 2ULL;
      const size_t tk_tok_bytes = static_cast<size_t>(topk_width) * sizeof(int32_t);
      for (int32_t t0 = 0; t0 < num_q_tokens; t0 += kChunkT) {
        if (t0 > 0 && s->concurrent_mode) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const int32_t ct = std::min<int32_t>(kChunkT, num_q_tokens - t0);
        const BufferBinding bq_c = slice_b(bq, static_cast<size_t>(t0) * q_tok_bytes);
        const BufferBinding bt2s_c = slice_b(bt2s, static_cast<size_t>(t0) * sizeof(int32_t));
        const BufferBinding bpos_c = slice_b(bpos, static_cast<size_t>(t0) * sizeof(int32_t));
        const BufferBinding btk_c = has_tk ? slice_b(btk, static_cast<size_t>(t0) * tk_tok_bytes) : bpos_c;
        const BufferBinding bo_c = slice_b(bo, static_cast<size_t>(t0) * q_tok_bytes);
        PagedGqaSplitKParams psk{ct, num_q_heads, num_kv_heads, head_dim, has_tk ? 1 : 0,
                                 topk_width, sparse_budget, max_pages_per_seq, page_size, kSplitK, attn_scale};
        GqaSplitKParams rsk{ct, 0, num_q_heads, num_kv_heads, head_dim,
                            has_tk ? 1 : 0, topk_width, kSplitK, attn_scale};
        const int32_t rc1 = fp8 ? run_tg(enc, sk_kn, sz3(num_kv_heads, kSplitK, ct), sz3(256),
                                         psk, bq_c, bk, bks, bv, bvs, bpt, brs, bt2s_c, bpos_c, btk_c, ws_buf)
                                : run_tg(enc, sk_kn, sz3(num_kv_heads, kSplitK, ct), sz3(256),
                                         psk, bq_c, bk, bv, bpt, brs, bt2s_c, bpos_c, btk_c, ws_buf);
        if (rc1 != 0) return -1;
        if (s->concurrent_mode) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (run_tg(enc, "gqa_attn_d256_splitk_reduce_k", sz3(num_q_heads, ct), sz3(256), rsk, ws_buf, bo_c) != 0) {
          return -1;
        }
      }
      return 0;
    }
  }
  return fp8 ? run_tg(enc, "gqa_attn_paged_fp8_k", sz3(num_q_heads, num_q_tokens), sz3(256), p,
                      bq, bk, bks, bv, bvs, bpt, brs, bt2s, bpos, btk, bo)
             : run_tg(enc, "gqa_attn_paged_bf16_k", sz3(num_q_heads, num_q_tokens), sz3(256), p,
                      bq, bk, bv, bpt, brs, bt2s, bpos, btk, bo);
}

int32_t dispatch_nvfp4_moe_topk_impl(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host,
                                     int32_t num_experts_total, const int32_t* topk_ids_dev,
                                     const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                     int32_t hidden_dim, int32_t inter_dim, int32_t phase, void* out_bf16,
                                     const float** out_partial_dev_opt = nullptr) {
  if (!x_bf16 || !experts_host || num_experts_total <= 0 || !topk_ids_dev || !topk_weights_dev ||
      (!out_bf16 && !out_partial_dev_opt) || num_tokens <= 0 || top_k <= 0 || hidden_dim <= 0 || inter_dim <= 0 ||
      (hidden_dim & 15) != 0 || (inter_dim & 15) != 0) return -1;
  if (phase != 0 && (num_tokens > 8 || top_k > 8 || num_tokens * top_k > 64)) return -1;
  const bool mpp = (phase == 0 && MetalRuntime::instance().has_mpp());
  MoeNvfp4Params sp{num_tokens, top_k, hidden_dim, inter_dim};
  MoeGroupParams gp{num_tokens, top_k, num_experts_total, hidden_dim, inter_dim};
  return dispatch_moe_common<false, LoomNvfp4ExpertPtrs, MetalExpertDesc>(
      stream, x_bf16, experts_host, num_experts_total, topk_ids_dev, topk_weights_dev,
      num_tokens, top_k, hidden_dim, inter_dim, phase, sp, gp,
      mpp ? "nvfp4_moe_grouped_gate_up_mpp_k" : "nvfp4_moe_grouped_gate_up_swiglu_k",
      mpp ? "nvfp4_moe_grouped_down_mpp_k" : "nvfp4_moe_grouped_down_park_k",
      nullptr, nullptr,
      "nvfp4_moe_gate_up_swiglu_k", nullptr,
      "nvfp4_moe_down_split_k", "nvfp4_moe_down_accum_k", out_bf16, out_partial_dev_opt);
}

}  // namespace

extern "C" {

int32_t loom_cuda_rmsnorm_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                               int32_t rows, int32_t dim, float eps, void* out_bf16) {
  return dispatch_rmsnorm_impl(stream, x_bf16, weight_bf16, rows, dim, 1, eps, 0, out_bf16);
}

int32_t loom_dev_rmsnorm_plus1_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                    int32_t rows, int32_t dim, int32_t weight_groups, float eps, void* out_bf16) {
  return dispatch_rmsnorm_impl(stream, x_bf16, weight_bf16, rows, dim, weight_groups, eps, 1, out_bf16);
}

int32_t loom_dev_rmsnorm_gated_bf16(void* stream, const void* x_bf16, const void* gate_bf16,
                                    const void* weight_bf16, int32_t rows, int32_t dim,
                                    float eps, int32_t act_kind, void* out_bf16) {
  BufferBinding bx{}, bg{}, bw{}, bo{};
  MetalStream* s = (rows > 0 && dim > 0) ? prep_stream(stream, x_bf16, bx, gate_bf16, bg, weight_bf16, bw, out_bf16, bo) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((dim & 3) == 0 && ((bx.offset | bg.offset | bw.offset | bo.offset) & 7) == 0);
  const uint32_t tg = vec4 ? ((dim <= 128) ? 32u : 256u) : ((dim <= 128) ? 128u : 256u);
  RmsNormGatedParams p{rows, dim, eps, act_kind};
  return run_tg(s->ensure_compute_encoder(), vec4 ? "rmsnorm_gated_bf16_vec4_k" : "rmsnorm_gated_bf16_k",
                sz3(rows), sz3(tg), p, bx, bg, bw, bo);
}

int32_t loom_cuda_add_bf16(void* stream, const void* a_bf16, const void* b_bf16, int64_t num_elems, void* dst_bf16) {
  BufferBinding ba{}, bb{}, bd{};
  MetalStream* s = (num_elems > 0) ? prep_stream(stream, a_bf16, ba, b_bf16, bb, dst_bf16, bd) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((num_elems & 3) == 0 && ((ba.offset | bb.offset | bd.offset) & 7) == 0);
  const int64_t cnt = vec4 ? (num_elems >> 2) : num_elems;
  return run_1d(s->ensure_compute_encoder(), vec4 ? "add_bf16_vec4_k" : "add_bf16_k", cnt, 256u, cnt, ba, bb, bd);
}

int32_t loom_cuda_swiglu_bf16(void* stream, const void* gate_bf16, const void* up_bf16,
                              int64_t num_elems, float swiglu_limit, void* out_bf16) {
  BufferBinding bg{}, bu{}, bo{};
  MetalStream* s = (num_elems > 0) ? prep_stream(stream, gate_bf16, bg, up_bf16, bu, out_bf16, bo) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((num_elems & 3) == 0 && ((bg.offset | bu.offset | bo.offset) & 7) == 0);
  const int64_t cnt = vec4 ? (num_elems >> 2) : num_elems;
  SwigluParams p{cnt, swiglu_limit};
  return run_1d(s->ensure_compute_encoder(), vec4 ? "swiglu_bf16_vec4_k" : "swiglu_bf16_k", cnt, 256u, p, bg, bu, bo);
}

int32_t loom_cuda_sigmoid_gate_mul_bf16(void* stream, void* inout_bf16, const void* gate_bf16, int64_t num_elems) {
  BufferBinding bi{}, bg{};
  MetalStream* s = (num_elems > 0) ? prep_stream(stream, inout_bf16, bi, gate_bf16, bg) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((num_elems & 3) == 0 && ((bi.offset | bg.offset) & 7) == 0);
  const int64_t cnt = vec4 ? (num_elems >> 2) : num_elems;
  return run_1d(s->ensure_compute_encoder(), vec4 ? "sigmoid_gate_mul_bf16_vec4_k" : "sigmoid_gate_mul_bf16_k",
                cnt, 256u, cnt, bi, bg);
}

int32_t loom_cuda_embed_lookup_ihc(void* stream, const void* embed_table_bf16, const int32_t* token_ids_dev,
                                   int32_t num_tokens, int32_t vocab_size, int32_t hidden_dim,
                                   int32_t hc_mult, void* out_ihc_bf16) {
  BufferBinding bt{}, bi{}, bo{};
  MetalStream* s = (num_tokens > 0) ? prep_stream(stream, embed_table_bf16, bt, token_ids_dev, bi, out_ihc_bf16, bo) : nullptr;
  if (!s) return -1;
  EmbedParams p{num_tokens, vocab_size, hidden_dim, hc_mult};
  return run_1d(s->ensure_compute_encoder(), "embed_lookup_ihc_k",
                static_cast<int64_t>(num_tokens) * hc_mult * hidden_dim, 256u, p, bt, bi, bo);
}

int32_t loom_dev_hc_up_mix_bf16(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                                int32_t down_stride, const void* up_weight_bf16, int32_t num_tokens,
                                int32_t hc_count, int32_t hidden_dim, int32_t lowrank_dim, void* out_bf16) {
  return dispatch_hc_up_mix_impl(stream, h_norm_bf16, hc_down_bf16, down_stride, up_weight_bf16, nullptr,
                                 num_tokens, hc_count, hidden_dim, lowrank_dim, out_bf16);
}

int32_t loom_dev_hc_up_mix_fp8_bf16(void* stream, const void* h_norm_bf16, const void* hc_down_bf16,
                                    int32_t down_stride, const void* up_fp8, const void* up_sf_f16,
                                    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
                                    int32_t lowrank_dim, void* out_bf16) {
  return up_sf_f16 ? dispatch_hc_up_mix_impl(stream, h_norm_bf16, hc_down_bf16, down_stride, up_fp8, up_sf_f16,
                                             num_tokens, hc_count, hidden_dim, lowrank_dim, out_bf16) : -1;
}

int32_t loom_dev_hc_inject_strided_bf16(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16,
                                        int32_t inj_stride, int32_t num_tokens, int32_t hc_count,
                                        int32_t hidden_dim, void* inout_res_bf16) {
  BufferBinding bs{}, bi{}, br{};
  MetalStream* s = (inj_stride >= hc_count) ? prep_stream(stream, sub_out_bf16, bs, raw_inj_bf16, bi, inout_res_bf16, br) : nullptr;
  if (!s) return -1;
  const bool vec4 = ((hidden_dim & 3) == 0 && ((bs.offset | br.offset) & 7) == 0);
  HcInjectStridedParams p{num_tokens, hc_count, hidden_dim, inj_stride};
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (vec4) {
    const int32_t d4 = hidden_dim >> 2;
    return run_th(enc, "hc_inject_strided_vec4_k", sz3(d4, num_tokens * hc_count), sz3(std::min<int32_t>(d4, 256)), p, bs, bi, br);
  }
  return run_1d(enc, "hc_inject_strided_bf16_k", static_cast<int64_t>(num_tokens) * hc_count * hidden_dim, 256u, p, bs, bi, br);
}

int32_t loom_dev_hc_inject_bf16(void* stream, const void* sub_out_bf16, const void* raw_inj_bf16,
                                int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, void* inout_res_bf16) {
  return loom_dev_hc_inject_strided_bf16(stream, sub_out_bf16, raw_inj_bf16, hc_count, num_tokens, hc_count, hidden_dim, inout_res_bf16);
}

int32_t loom_dev_split_gdn_in_bf16(void* stream, const void* fused_bf16, int32_t num_tokens,
                                   int32_t conv_dim, int32_t val_dim, int32_t num_v_heads,
                                   void* qkv_out_bf16, void* z_out_bf16, void* b_out_bf16, void* a_out_bf16) {
  BufferBinding bf{}, bq{}, bz{}, bb{}, ba{};
  MetalStream* s = prep_stream(stream, fused_bf16, bf, qkv_out_bf16, bq, z_out_bf16, bz, b_out_bf16, bb, a_out_bf16, ba);
  if (!s) return -1;
  SplitGdnInParams p{num_tokens, conv_dim, val_dim, num_v_heads};
  return run_1d(s->ensure_compute_encoder(), "split_gdn_in_bf16_k",
                static_cast<int64_t>(num_tokens) * (conv_dim + val_dim + 2 * num_v_heads), 256u, p, bf, bq, bz, bb, ba);
}

int32_t loom_dev_split_qsa_in_bf16(void* stream, const void* fused_bf16, int32_t num_tokens,
                                   int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t idx_qk_dim,
                                   void* q_out_bf16, void* gate_out_bf16, void* k_out_bf16, void* v_out_bf16,
                                   void* idx_qk_out_bf16) {
  BufferBinding bf{}, bq{}, bg{}, bk{}, bv{}, bi{};
  MetalStream* s = prep_stream(stream, fused_bf16, bf, q_out_bf16, bq, gate_out_bf16, bg,
                               k_out_bf16, bk, v_out_bf16, bv, idx_qk_out_bf16, bi);
  if (!s) return -1;
  const int32_t kv_dim = num_kv_heads * head_dim;
  SplitQsaInParams p{num_tokens, num_q_heads, kv_dim, head_dim, idx_qk_dim};
  return run_1d(s->ensure_compute_encoder(), "split_qsa_in_bf16_k",
                static_cast<int64_t>(num_tokens) * (2 * num_q_heads * head_dim + 2 * kv_dim + idx_qk_dim),
                256u, p, bf, bq, bg, bk, bv, bi);
}

int32_t loom_dev_shared_swiglu_split_bf16(void* stream, const void* gu_s_bf16, int32_t num_tokens, int32_t inter_dim,
                                          void* gate_out_bf16, void* scalar_out_bf16) {
  BufferBinding bgus{}, bg{}, bs{};
  MetalStream* s = prep_stream(stream, gu_s_bf16, bgus, gate_out_bf16, bg, scalar_out_bf16, bs);
  if (!s) return -1;
  SharedSwigluSplitParams p{num_tokens, inter_dim};
  return run_1d(s->ensure_compute_encoder(), "shared_swiglu_split_bf16_k",
                static_cast<int64_t>(num_tokens) * inter_dim, 256u, p, bgus, bg, bs);
}

int32_t loom_dev_causal_conv1d_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                    void* conv_state_bf16, int32_t num_tokens, int32_t channels,
                                    int32_t kernel_size, int32_t dilation, int32_t apply_silu, void* out_bf16) {
  BufferBinding bx{}, bw{}, bst{}, bo{};
  MetalStream* s = (num_tokens > 0 && channels > 0 && kernel_size >= 1 && kernel_size <= 8 &&
                    dilation >= 1 && (kernel_size - 1) * dilation <= 16)
                       ? prep_stream(stream, x_bf16, bx, weight_bf16, bw, conv_state_bf16, bst, out_bf16, bo) : nullptr;
  if (!s) return -1;
  Conv1dParams p{num_tokens, channels, kernel_size, dilation, apply_silu};
  return run_1d(s->ensure_compute_encoder(), "causal_conv1d_bf16_k", channels, 256u, p, bx, bw, bst, bo);
}

int32_t loom_dev_gated_delta_rule_out_bf16(void* stream, const void* mixed_qkv_bf16, const void* a_bf16,
                                           const void* b_bf16, const void* a_log_bf16, const void* dt_bias_bf16,
                                           const float* state_in_f32, float* state_out_f32, int32_t num_tokens,
                                           int32_t num_k_heads, int32_t num_v_heads, int32_t head_k_dim,
                                           int32_t head_v_dim, float eps, void* out_bf16) {
  BufferBinding bqkv{}, ba{}, bb{}, bal{}, bdt{}, bst_in{}, bst_out{}, bo{};
  MetalStream* s = (head_k_dim == 128 && head_v_dim == 128)
                       ? prep_stream(stream, mixed_qkv_bf16, bqkv, a_bf16, ba, b_bf16, bb, a_log_bf16, bal,
                                     dt_bias_bf16, bdt, state_in_f32, bst_in, state_out_f32, bst_out, out_bf16, bo) : nullptr;
  if (!s) return -1;
  DeltaNetParams p{num_tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps};
  return run_tg(s->ensure_compute_encoder(), "gated_delta_rule_reg_warp_bf16_k",
                sz3(num_v_heads, 16), sz3(32), p, bqkv, ba, bb, bal, bdt, bst_in, bst_out, bo);
}

int32_t loom_dev_gated_delta_rule_bf16(void* stream, const void* mixed_qkv_bf16, const void* a_bf16,
                                       const void* b_bf16, const void* a_log_bf16, const void* dt_bias_bf16,
                                       float* state_f32, int32_t num_tokens, int32_t num_k_heads,
                                       int32_t num_v_heads, int32_t head_k_dim, int32_t head_v_dim,
                                       float eps, void* out_bf16) {
  return loom_dev_gated_delta_rule_out_bf16(stream, mixed_qkv_bf16, a_bf16, b_bf16, a_log_bf16, dt_bias_bf16,
                                            state_f32, state_f32, num_tokens, num_k_heads, num_v_heads,
                                            head_k_dim, head_v_dim, eps, out_bf16);
}

int32_t loom_dev_split_q_gate_bf16(void* stream, const void* q_and_gate_bf16, int32_t num_tokens,
                                   int32_t num_heads, int32_t head_dim, void* q_out_bf16, void* gate_out_bf16) {
  BufferBinding bs{}, bq{}, bg{};
  MetalStream* s = prep_stream(stream, q_and_gate_bf16, bs, q_out_bf16, bq, gate_out_bf16, bg);
  if (!s) return -1;
  SplitQGateParams p{num_tokens, num_heads, head_dim};
  return run_1d(s->ensure_compute_encoder(), "split_q_gate_bf16_k",
                static_cast<int64_t>(num_tokens) * num_heads * head_dim, 256u, p, bs, bq, bg);
}

int32_t loom_dev_rope_neox_partial_bf16(void* stream, void* x_bf16, const int32_t* positions_dev,
                                        int32_t num_tokens, int32_t num_heads, int32_t head_dim,
                                        int32_t rotary_dim, float rope_theta) {
  BufferBinding bx{}, bp{};
  MetalStream* s = (num_tokens > 0 && num_heads > 0 && rotary_dim > 0) ? prep_stream(stream, x_bf16, bx, positions_dev, bp) : nullptr;
  if (!s) return -1;
  RopePartialParams p{num_tokens, num_heads, head_dim, rotary_dim, rope_theta};
  return run_1d(s->ensure_compute_encoder(), "rope_neox_partial_bf16_k",
                static_cast<int64_t>(num_tokens) * num_heads * (rotary_dim / 2), 256u, p, bx, bp);
}

int32_t loom_dev_gqa_attn_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
                               const int32_t* q_positions_dev, const int32_t* topk_indices_opt, int32_t topk_width,
                               int32_t num_q_tokens, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
                               int32_t head_dim, float attn_scale, void* out_bf16) {
  return dispatch_gqa_attn_impl(stream, q_bf16, k_cache_bf16, nullptr, v_cache_bf16, nullptr,
                                q_positions_dev, topk_indices_opt, topk_width, num_q_tokens, kv_len,
                                num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_quantize_scatter_kv_fp8(void* stream, const void* k_bf16, const void* v_bf16,
                                         const int32_t* positions_dev, int32_t num_tokens,
                                         int32_t num_kv_heads, int32_t head_dim,
                                         void* k_fp8_cache, void* k_sf_f16_cache,
                                         void* v_fp8_cache, void* v_sf_f16_cache) {
  BufferBinding bk{}, bv{}, bp{}, bkf{}, bks{}, bvf{}, bvs{};
  MetalStream* s = (num_tokens > 0 && num_kv_heads > 0 && head_dim > 0 && (head_dim & 31) == 0)
                       ? prep_stream(stream, k_bf16, bk, v_bf16, bv, positions_dev, bp,
                                     k_fp8_cache, bkf, k_sf_f16_cache, bks, v_fp8_cache, bvf, v_sf_f16_cache, bvs) : nullptr;
  if (!s) return -1;
  QuantScatterKvFp8Params p{num_tokens, num_kv_heads, head_dim};
  return run_tg(s->ensure_compute_encoder(), "quantize_scatter_kv_fp8_k",
                sz3(head_dim >> 5, num_kv_heads, num_tokens), sz3(32), p, bk, bv, bp, bkf, bks, bvf, bvs);
}

int32_t loom_dev_gqa_attn_fp8(void* stream, const void* q_bf16, const void* k_fp8_cache,
                              const void* k_sf_f16_cache, const void* v_fp8_cache,
                              const void* v_sf_f16_cache, const int32_t* q_positions_dev,
                              const int32_t* topk_indices_opt, int32_t topk_width,
                              int32_t num_q_tokens, int32_t kv_len, int32_t num_q_heads,
                              int32_t num_kv_heads, int32_t head_dim, float attn_scale, void* out_bf16) {
  return (k_sf_f16_cache && v_sf_f16_cache)
             ? dispatch_gqa_attn_impl(stream, q_bf16, k_fp8_cache, k_sf_f16_cache, v_fp8_cache, v_sf_f16_cache,
                                      q_positions_dev, topk_indices_opt, topk_width, num_q_tokens, kv_len,
                                      num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16) : -1;
}

int32_t loom_dev_qsa_compress_groups_ring_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                               int32_t g0, int32_t num_new_groups, int32_t compress_ratio,
                                               int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                               int32_t rope_pos_offset, float eps, int32_t raw_ring_cap,
                                               void* idx_k_grp_bf16) {
  BufferBinding br{}, bw{}, bg{};
  MetalStream* s = (num_new_groups > 0 && compress_ratio > 0 && head_dim > 0 && head_dim <= 256 &&
                    raw_ring_cap >= 0 && (raw_ring_cap == 0 || (raw_ring_cap % compress_ratio) == 0))
                       ? prep_stream(stream, idx_k_raw_bf16, br, k_norm_w_bf16, bw, idx_k_grp_bf16, bg) : nullptr;
  if (!s) return -1;
  QsaCompressParams p{g0, num_new_groups, compress_ratio, head_dim, rotary_dim, rope_theta, rope_pos_offset, eps, raw_ring_cap};
  return run_tg(s->ensure_compute_encoder(), "qsa_compress_groups_bf16_k",
                sz3(num_new_groups), sz3(((head_dim + 31) / 32) * 32), p, br, bw, bg);
}

int32_t loom_dev_qsa_compress_groups_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                          int32_t g0, int32_t num_new_groups, int32_t compress_ratio,
                                          int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                          int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16) {
  return loom_dev_qsa_compress_groups_ring_bf16(stream, idx_k_raw_bf16, k_norm_w_bf16, g0, num_new_groups,
                                                compress_ratio, head_dim, rotary_dim, rope_theta,
                                                rope_pos_offset, eps, 0, idx_k_grp_bf16);
}

int32_t loom_dev_qsa_compress_tail_groups_ring_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                                    const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio,
                                                    int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                                    int32_t rope_pos_offset, float eps, int32_t raw_ring_cap,
                                                    void* idx_k_grp_bf16) {
  BufferBinding br{}, bw{}, bp{}, bg{};
  MetalStream* s = (num_tokens > 0 && compress_ratio > 0 && head_dim > 0 && head_dim <= 256 &&
                    raw_ring_cap >= 0 && (raw_ring_cap == 0 || (raw_ring_cap % compress_ratio) == 0))
                       ? prep_stream(stream, idx_k_raw_bf16, br, k_norm_w_bf16, bw, positions_dev, bp, idx_k_grp_bf16, bg) : nullptr;
  if (!s) return -1;
  QsaCompressParams p{0, num_tokens, compress_ratio, head_dim, rotary_dim, rope_theta, rope_pos_offset, eps, raw_ring_cap};
  return run_tg(s->ensure_compute_encoder(), "qsa_compress_tail_groups_bf16_k",
                sz3(num_tokens / compress_ratio + 2), sz3(((head_dim + 31) / 32) * 32), p, br, bw, bp, bg);
}

int32_t loom_dev_qsa_compress_tail_groups_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                               const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio,
                                               int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                               int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16) {
  return loom_dev_qsa_compress_tail_groups_ring_bf16(stream, idx_k_raw_bf16, k_norm_w_bf16, positions_dev,
                                                     num_tokens, compress_ratio, head_dim, rotary_dim, rope_theta,
                                                     rope_pos_offset, eps, 0, idx_k_grp_bf16);
}

int32_t loom_dev_qsa_indexer_score_topk(void* stream, const void* q_idx_bf16, const void* k_grp_bf16,
                                        const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups,
                                        int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio,
                                        int32_t token_budget, int32_t* out_topk_indices) {
  BufferBinding bq{}, bk{}, bp{}, bo{};
  MetalStream* s = prep_stream(stream, q_idx_bf16, bq, k_grp_bf16, bk, q_positions_dev, bp, out_topk_indices, bo);
  if (!s) return -1;
  QsaIndexerParams p{num_q_tokens, num_groups, index_n_heads, index_head_dim, compress_ratio, token_budget};
  return run_tg(s->ensure_compute_encoder(), "qsa_indexer_score_topk_k", sz3(num_q_tokens), sz3(256), p, bq, bk, bp, bo);
}

static int32_t dispatch_qsa_radix_select_global(MetalStream* s, id<MTLComputeCommandEncoder> enc,
                                                const QsaIndexerGlobalParams& p,
                                                const BufferBinding& bkeys, const BufferBinding& bp,
                                                const BufferBinding& bo) {
  const int32_t eff = (p.num_groups > 0 && p.num_groups < p.keys_stride) ? p.num_groups : p.keys_stride;
  constexpr int32_t kMaxSplitT = 16;
  struct QsaRadixSplitLayout {
    uint32_t hist[kMaxSplitT * 2048];
    uint32_t state[kMaxSplitT * 8];
    uint32_t cnt[kMaxSplitT * 2];
    int32_t gt_gi[kMaxSplitT * 512];
    int32_t eq_gi[kMaxSplitT * 2048];
    uint32_t eq_k[kMaxSplitT * 2048];
  };
  static_assert(offsetof(QsaRadixSplitLayout, state) % 64 == 0, "state aligned");
  static_assert(offsetof(QsaRadixSplitLayout, cnt) % 64 == 0, "cnt aligned");
  static_assert(offsetof(QsaRadixSplitLayout, gt_gi) % 64 == 0, "gt_gi aligned");
  static_assert(offsetof(QsaRadixSplitLayout, eq_gi) % 64 == 0, "eq_gi aligned");
  static_assert(offsetof(QsaRadixSplitLayout, eq_k) % 64 == 0, "eq_k aligned");
  if (p.T >= 1 && p.T <= kMaxSplitT && eff >= 8192) {
    id<MTLBuffer> ws = s->ensure_qsa_radix_ws(MetalRuntime::instance().device(), sizeof(QsaRadixSplitLayout));
    if (ws) {
      BufferBinding b_hist{ws, offsetof(QsaRadixSplitLayout, hist), sizeof(QsaRadixSplitLayout::hist)};
      BufferBinding b_state{ws, offsetof(QsaRadixSplitLayout, state), sizeof(QsaRadixSplitLayout::state)};
      BufferBinding b_cnt{ws, offsetof(QsaRadixSplitLayout, cnt), sizeof(QsaRadixSplitLayout::cnt)};
      BufferBinding b_gt{ws, offsetof(QsaRadixSplitLayout, gt_gi), sizeof(QsaRadixSplitLayout::gt_gi)};
      BufferBinding b_eq{ws, offsetof(QsaRadixSplitLayout, eq_gi), sizeof(QsaRadixSplitLayout::eq_gi)};
      BufferBinding b_eqk{ws, offsetof(QsaRadixSplitLayout, eq_k), sizeof(QsaRadixSplitLayout::eq_k)};
      const int32_t num_chunks = std::min<int32_t>(64, std::max<int32_t>(2, (eff + 4095) / 4096));
      if (run_tg(enc, "qsa_radix_split_zero_k", sz3(p.T), sz3(256), p, bp, bo, b_hist, b_state, b_cnt) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (run_tg(enc, "qsa_radix_split_hist0_k", sz3(num_chunks, p.T), sz3(256), p, bkeys, b_hist, b_state) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (run_tg(enc, "qsa_radix_split_scan0_k", sz3(p.T), sz3(256), p, b_hist, b_state) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (run_tg(enc, "qsa_radix_split_hist1_k", sz3(num_chunks, p.T), sz3(256), p, bkeys, b_hist, b_state) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (run_tg(enc, "qsa_radix_split_scan1_k", sz3(p.T), sz3(256), p, b_hist, b_state) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (run_tg(enc, "qsa_radix_split_collect_k", sz3(num_chunks, p.T), sz3(256), p, bkeys, b_state, b_cnt, b_gt, b_eq, b_eqk) != 0) return -1;
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      return run_tg(enc, "qsa_radix_split_finish_k", sz3(p.T), sz3(256), p, bkeys, bp, bo, b_state, b_cnt, b_gt, b_eq, b_eqk);
    }
  }
  return run_tg(enc, "qsa_indexer_radix_select_global_k", sz3(p.T), sz3(256), p, bkeys, bp, bo);
}

int32_t loom_dev_qsa_indexer_score_topk_global(void* stream, const void* q_idx_bf16, const void* k_grp_bf16,
                                               const int32_t* q_positions_dev, int32_t num_q_tokens,
                                               int32_t num_groups, int32_t max_groups_cap,
                                               int32_t index_n_heads, int32_t index_head_dim,
                                               int32_t compress_ratio, int32_t token_budget,
                                               uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  BufferBinding bq{}, bk{}, bp{}, bkeys{}, bo{};
  MetalStream* s = (num_q_tokens > 0 && max_groups_cap > 0 && compress_ratio > 0 && token_budget > 0)
                       ? prep_stream(stream, q_idx_bf16, bq, k_grp_bf16, bk, q_positions_dev, bp,
                                     keys_scratch_dev, bkeys, out_topk_indices, bo) : nullptr;
  if (!s) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  QsaIndexerGlobalParams p{num_q_tokens, num_groups, max_groups_cap, index_n_heads, index_head_dim,
                           compress_ratio, token_budget};
  const int32_t eff = (num_groups > 0 && num_groups < max_groups_cap) ? num_groups : max_groups_cap;
  if (index_n_heads == 4 && index_head_dim == 128) {
    const int32_t sg_blocks_x = std::min<int32_t>(2048, std::max<int32_t>(1, (eff + 31) / 32));
    if (run_tg(enc, "qsa_indexer_score_global_sg_h4d128_k",
               sz3(sg_blocks_x, (num_q_tokens + 7) / 8), sz3(256), p, bq, bk, bp, bkeys) != 0) return -1;
  } else {
    const int32_t blocks_x = std::min(1024, std::max(1, (eff + 255) / 256));
    if (run_tg(enc, "qsa_indexer_score_global_k", sz3(blocks_x, num_q_tokens), sz3(256), p, bq, bk, bp, bkeys) != 0) return -1;
  }
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  return dispatch_qsa_radix_select_global(s, enc, p, bkeys, bp, bo);
}

int32_t loom_dev_qsa_indexer_relu_sum_global(void* stream, const float* dots_f32,
                                             const int32_t* q_positions_dev, int32_t num_q_tokens,
                                             int32_t num_groups, int32_t keys_stride,
                                             int32_t index_n_heads, int32_t index_head_dim,
                                             int32_t compress_ratio, int32_t token_budget,
                                             uint32_t* keys_scratch_dev) {
  BufferBinding bdots{}, bp{}, bkeys{};
  MetalStream* s = (num_q_tokens > 0 && num_groups > 0 && keys_stride > 0 && num_groups <= keys_stride &&
                    index_n_heads > 0 && index_head_dim > 0 && compress_ratio > 0 && token_budget > 0)
                       ? prep_stream(stream, dots_f32, bdots, q_positions_dev, bp, keys_scratch_dev, bkeys) : nullptr;
  if (!s) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  QsaIndexerGlobalParams p{num_q_tokens, num_groups, keys_stride, index_n_heads, index_head_dim,
                           compress_ratio, token_budget};
  const int32_t eff = (num_groups > 0 && num_groups < keys_stride) ? num_groups : keys_stride;
  const int32_t blocks_x = std::min(1024, std::max(1, (eff + 255) / 256));
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  return run_tg(enc, "qsa_relu_sum_dots_to_keys_k", sz3(blocks_x, num_q_tokens), sz3(256), p, bdots, bp, bkeys);
}

int32_t loom_dev_qsa_indexer_radix_select_global(void* stream, const uint32_t* keys_scratch_dev,
                                                 const int32_t* q_positions_dev, int32_t num_q_tokens,
                                                 int32_t num_groups, int32_t keys_stride,
                                                 int32_t compress_ratio, int32_t token_budget,
                                                 int32_t* out_topk_indices) {
  BufferBinding bkeys{}, bp{}, bo{};
  MetalStream* s = (num_q_tokens > 0 && num_groups > 0 && keys_stride > 0 && num_groups <= keys_stride &&
                    compress_ratio > 0 && token_budget > 0)
                       ? prep_stream(stream, keys_scratch_dev, bkeys, q_positions_dev, bp, out_topk_indices, bo) : nullptr;
  if (!s) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  QsaIndexerGlobalParams p{num_q_tokens, num_groups, keys_stride, 1, 1, compress_ratio, token_budget};
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  return dispatch_qsa_radix_select_global(s, enc, p, bkeys, bp, bo);
}

int32_t loom_dev_qsa_indexer_gemm_topk_global(void* stream, const float* dots_f32,
                                              const int32_t* q_positions_dev, int32_t num_q_tokens,
                                              int32_t num_groups, int32_t keys_stride,
                                              int32_t index_n_heads, int32_t index_head_dim,
                                              int32_t compress_ratio, int32_t token_budget,
                                              uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  if (loom_dev_qsa_indexer_relu_sum_global(stream, dots_f32, q_positions_dev, num_q_tokens, num_groups, keys_stride,
                                           index_n_heads, index_head_dim, compress_ratio, token_budget,
                                           keys_scratch_dev) != 0) {
    return -1;
  }
  return loom_dev_qsa_indexer_radix_select_global(stream, keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups,
                                                  keys_stride, compress_ratio, token_budget, out_topk_indices);
}

int32_t loom_dev_gqa_attn_staged_l2(
    void* stream, const void* q_bf16,
    const void* l2_k, const void* l2_k_sf_opt, const void* l2_v, const void* l2_v_sf_opt,
    const int32_t* q_positions_dev, const int32_t* topk_indices_dev,
    int32_t topk_width, int32_t num_q_tokens, int32_t kv_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float attn_scale, int32_t fp8_kv,
    void*, void*, void*, void*, uint32_t*, int32_t, int32_t*, int32_t, uint32_t*, int32_t*, uint32_t, void* out_bf16) {
  /* UMA has zero PCIe boundary: dispatch directly to native Metal sparse GQA! */
  return fp8_kv
             ? loom_dev_gqa_attn_fp8(stream, q_bf16, l2_k, l2_k_sf_opt, l2_v, l2_v_sf_opt,
                                     q_positions_dev, topk_indices_dev, topk_width, num_q_tokens,
                                     kv_len, num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16)
             : loom_dev_gqa_attn_bf16(stream, q_bf16, l2_k, l2_v, q_positions_dev, topk_indices_dev,
                                      topk_width, num_q_tokens, kv_len, num_q_heads, num_kv_heads,
                                      head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_scatter_rows_ring_bf16(void* stream, const void* src_bf16, int32_t src_stride,
                                        int32_t src_col_offset, void* dst_bf16, int32_t dst_stride,
                                        const int32_t* positions_dev, int32_t num_tokens, int32_t cols,
                                        int32_t ring_cap) {
  BufferBinding bs{}, bd{}, bp{};
  MetalStream* s = (num_tokens > 0 && cols > 0 && ring_cap >= 0) ? prep_stream(stream, src_bf16, bs, dst_bf16, bd, positions_dev, bp) : nullptr;
  if (!s) return -1;
  ScatterRowsRingParams p{src_stride, src_col_offset, dst_stride, num_tokens, cols, ring_cap};
  return run_1d(s->ensure_compute_encoder(), "scatter_rows_ring_bf16_k", static_cast<int64_t>(num_tokens) * cols, 256u, p, bs, bd, bp);
}

int32_t loom_dev_scatter_rows_bf16(void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_offset,
                                   void* dst_bf16, int32_t dst_stride, const int32_t* positions_dev,
                                   int32_t num_tokens, int32_t cols) {
  return loom_dev_scatter_rows_ring_bf16(stream, src_bf16, src_stride, src_col_offset, dst_bf16, dst_stride, positions_dev, num_tokens, cols, 0);
}

int32_t loom_cuda_gemm_bf16(void* stream, const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                            int32_t m, int32_t n, int32_t k, float alpha, float beta, void* d_bf16) {
  return dispatch_gemm_bf16_impl(stream, a_bf16, b_bf16, bias_bf16, m, n, k, alpha, beta, false, d_bf16);
}

int32_t loom_cuda_gemm_bf16_f32out(void* stream, const void* a_bf16, const void* b_bf16,
                                   int32_t m, int32_t n, int32_t k, float alpha, float beta, float* d_f32) {
  return dispatch_gemm_bf16_impl(stream, a_bf16, b_bf16, nullptr, m, n, k, alpha, beta, true, d_f32);
}

int32_t loom_dev_fp8_g32_linear_bf16(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16,
                                     int32_t m, int32_t n, int32_t k, float beta, void* out_bf16) {
  return dispatch_fp8_g32_linear_impl(stream, a_bf16, b_fp8, b_sf_f16, m, n, k, beta, false, out_bf16);
}

int32_t loom_dev_fp8_g32_linear_f32out(void* stream, const void* a_bf16, const void* b_fp8, const void* b_sf_f16,
                                       int32_t m, int32_t n, int32_t k, float* out_f32) {
  return dispatch_fp8_g32_linear_impl(stream, a_bf16, b_fp8, b_sf_f16, m, n, k, 0.0f, true, out_f32);
}

int32_t loom_dev_nvfp4_linear_bf16(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf,
                                   float b_scale2, int32_t m, int32_t n, int32_t k, void* out_bf16) {
  return dispatch_nvfp4_linear_impl(stream, a_bf16, b_nvfp4, b_sf, b_scale2, m, n, k, false, out_bf16);
}

int32_t loom_dev_nvfp4_linear_f32out(void* stream, const void* a_bf16, const void* b_nvfp4, const void* b_sf,
                                     float b_scale2, int32_t m, int32_t n, int32_t k, float* out_f32) {
  return dispatch_nvfp4_linear_impl(stream, a_bf16, b_nvfp4, b_sf, b_scale2, m, n, k, true, out_f32);
}

int32_t loom_dev_nvfp4_moe_topk_bf16(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host,
                                     int32_t num_experts_total, const int32_t* topk_ids_dev,
                                     const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                     int32_t hidden_dim, int32_t inter_dim, void* out_bf16) {
  return dispatch_nvfp4_moe_topk_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                                      topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim, 0, out_bf16);
}

int32_t loom_dev_nvfp4_moe_topk_split_bf16(void* stream, const void* x_bf16, const LoomNvfp4ExpertPtrs* experts_host,
                                           int32_t num_experts_total, const int32_t* topk_ids_dev,
                                           const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                           int32_t hidden_dim, int32_t inter_dim, int32_t phase, void* out_bf16) {
  return (phase == 1 || phase == 2)
             ? dispatch_nvfp4_moe_topk_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                                            topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim, phase, out_bf16) : -1;
}

static int32_t dispatch_fp8_moe_topk_impl(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host,
                                          int32_t num_experts_total, const int32_t* topk_ids_dev,
                                          const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                          int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                          int32_t scale_block_k, int32_t scale_is_f16_x256, int32_t phase,
                                          void* out_bf16) {
  if (!x_bf16 || !experts_host || num_experts_total <= 0 || !topk_ids_dev || !topk_weights_dev || !out_bf16 ||
      num_tokens <= 0 || top_k <= 0 || (hidden_dim & 15) != 0 || (inter_dim & 15) != 0) return -1;
  if (phase != 0 && (num_tokens > 8 || top_k > 8 || num_tokens * top_k > 64)) return -1;
  const bool g32 = (scale_is_f16_x256 != 0);
  if (g32 ? (scale_block_m != 1 || scale_block_k != 32 || (hidden_dim & 31) != 0 || (inter_dim & 31) != 0)
          : (scale_block_m <= 0 || scale_block_k < 16 || (scale_block_k & 15) != 0)) return -1;
  const bool mpp = MetalRuntime::instance().has_mpp();
  MoeFp8Params sp{num_tokens, top_k, hidden_dim, inter_dim, scale_block_m, scale_block_k};
  MoeFp8GroupParams gp{num_tokens, top_k, num_experts_total, hidden_dim, inter_dim, scale_block_m, scale_block_k};
  return dispatch_moe_common<true, LoomFp8ExpertPtrs, MetalFp8ExpertDesc>(
      stream, x_bf16, experts_host, num_experts_total, topk_ids_dev, topk_weights_dev,
      num_tokens, top_k, hidden_dim, inter_dim, phase, sp, gp,
      mpp ? (g32 ? "fp8_moe_grouped_gate_up_mpp_g32_k" : "fp8_moe_grouped_gate_up_mpp_blk_k")
          : (g32 ? "fp8_moe_grouped_gate_up_g32_k" : "fp8_moe_grouped_gate_up_blk_k"),
      mpp ? (g32 ? "fp8_moe_grouped_down_mpp_g32_k" : "fp8_moe_grouped_down_mpp_blk_k")
          : (g32 ? "fp8_moe_grouped_down_g32_k" : "fp8_moe_grouped_down_blk_k"),
      g32 ? "fp8_moe_uniq_gate_up_g32_k" : "fp8_moe_uniq_gate_up_blk_k",
      g32 ? "fp8_moe_uniq_down_park_g32_k" : "fp8_moe_uniq_down_park_blk_k",
      g32 ? "fp8_moe_gate_up_swiglu_g32_k" : "fp8_moe_gate_up_swiglu_blk_k",
      g32 ? "fp8_moe_down_park_g32_k" : "fp8_moe_down_park_blk_k",
      nullptr, nullptr, out_bf16);
}

int32_t loom_dev_fp8_moe_topk_bf16(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host,
                                   int32_t num_experts_total, const int32_t* topk_ids_dev,
                                   const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                   int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                   int32_t scale_block_k, int32_t scale_is_f16_x256, void* out_bf16) {
  return dispatch_fp8_moe_topk_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                                    topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim,
                                    scale_block_m, scale_block_k, scale_is_f16_x256, 0, out_bf16);
}

int32_t loom_dev_fp8_moe_topk_split_bf16(void* stream, const void* x_bf16, const LoomFp8ExpertPtrs* experts_host,
                                         int32_t num_experts_total, const int32_t* topk_ids_dev,
                                         const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                         int32_t hidden_dim, int32_t inter_dim, int32_t scale_block_m,
                                         int32_t scale_block_k, int32_t scale_is_f16_x256, int32_t phase,
                                         void* out_bf16) {
  if (phase != 1 && phase != 2) return -1;
  return dispatch_fp8_moe_topk_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                                    topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim,
                                    scale_block_m, scale_block_k, scale_is_f16_x256, phase, out_bf16);
}

int32_t loom_dev_bf16_moe_topk_bf16(void* stream, const void* x_bf16, const void* gate_up_bf16,
                                    const void* down_bf16, const int32_t* topk_ids_dev,
                                    const float* topk_weights_dev, int32_t num_tokens, int32_t top_k,
                                    int32_t hidden_dim, int32_t inter_dim, void* out_bf16) {
  BufferBinding bx{}, bgu{}, bdn{}, bids{}, bwts{}, bo{};
  MetalStream* s = prep_stream(stream, x_bf16, bx, gate_up_bf16, bgu, down_bf16, bdn,
                               topk_ids_dev, bids, topk_weights_dev, bwts, out_bf16, bo);
  if (!s) return -1;
  id<MTLBuffer> mid_buf = nil;
  { auto& ms = moe_scratch(); std::lock_guard<std::mutex> lk(ms.mu); mid_buf = ms.ensure_mid(static_cast<size_t>(num_tokens) * top_k * inter_dim * 2ULL); }
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!mid_buf || !enc) return -1;
  MoeNvfp4Params p{num_tokens, top_k, hidden_dim, inter_dim};
  if (run_tg(enc, "bf16_moe_gate_up_swiglu_k", sz3((inter_dim + 7) / 8, top_k, num_tokens), sz3(128), p, bx, bgu, bids, mid_buf) != 0) return -1;
  return run_tg(enc, "bf16_moe_down_accum_k", sz3((hidden_dim + 7) / 8, num_tokens), sz3(128), p, mid_buf, bdn, bids, bwts, bo);
}

int32_t loom_dev_moe_router_softmax_topk(void* stream, const float* logits_f32, int32_t num_tokens,
                                         int32_t num_experts, int32_t top_k, bool norm_topk_prob,
                                         int32_t* out_topk_ids, float* out_topk_weights) {
  BufferBinding bl{}, bi{}, bw{};
  MetalStream* s = (num_experts <= 512) ? prep_stream(stream, logits_f32, bl, out_topk_ids, bi, out_topk_weights, bw) : nullptr;
  if (!s) return -1;
  RouterParams p{num_tokens, num_experts, top_k, norm_topk_prob ? 1 : 0};
  return run_tg(s->ensure_compute_encoder(), "moe_router_softmax_topk_k", sz3(num_tokens), sz3(32), p, bl, bi, bw);
}

int32_t loom_dev_ple_dequant_fp8_bf16(void* stream, const void* src_fp8_u8, float weight_scale,
                                      int64_t num_elems, void* out_bf16) {
  BufferBinding bs{}, bo{};
  MetalStream* s = (num_elems > 0) ? prep_stream(stream, src_fp8_u8, bs, out_bf16, bo) : nullptr;
  if (!s) return -1;
  PleDequantParams p{num_elems, weight_scale};
  return run_1d(s->ensure_compute_encoder(), "ple_dequant_fp8_bf16_k", num_elems, 256u, p, bs, bo);
}

int32_t loom_dev_ple_gate_bf16(void* stream, const void* key_norm_bf16, const void* query_norm_bf16,
                               const void* value_bf16, int32_t num_tokens, int32_t hc_count,
                               int32_t hidden_dim, void* out_bf16) {
  BufferBinding bk{}, bq{}, bv{}, bo{};
  MetalStream* s = prep_stream(stream, key_norm_bf16, bk, query_norm_bf16, bq, value_bf16, bv, out_bf16, bo);
  if (!s) return -1;
  HcParams p{num_tokens, hc_count, hidden_dim};
  return run_tg(s->ensure_compute_encoder(), "ple_gate_bf16_k", sz3(num_tokens * hc_count), sz3(256), p, bk, bq, bv, bo);
}

int32_t loom_dev_shared_gate_add_bf16(void* stream, const void* shared_bf16, const void* gate_scalar_bf16,
                                      int32_t num_tokens, int32_t hidden_dim, void* inout_bf16) {
  BufferBinding bs{}, bg{}, bi{};
  MetalStream* s = prep_stream(stream, shared_bf16, bs, gate_scalar_bf16, bg, inout_bf16, bi);
  if (!s) return -1;
  const bool vec4 = ((hidden_dim & 3) == 0 && ((bs.offset | bi.offset) & 7) == 0);
  SharedGateParams p{num_tokens, hidden_dim};
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (vec4) {
    const int32_t d4 = hidden_dim >> 2;
    return run_th(enc, "shared_gate_add_vec4_k", sz3(d4, num_tokens), sz3(std::min<int32_t>(d4, 256)), p, bs, bg, bi);
  }
  return run_1d(enc, "shared_gate_add_bf16_k", static_cast<int64_t>(num_tokens) * hidden_dim, 256u, p, bs, bg, bi);
}

int32_t loom_cuda_argmax_f32(void* stream, const float* logits_f32, int32_t num_rows,
                             int32_t vocab_size, int32_t* out_ids_dev) {
  return dispatch_argmax_f32_impl(stream, logits_f32, num_rows, vocab_size, 0, out_ids_dev, nullptr);
}

int32_t loom_cuda_argmax_prob_f32(void* stream, const float* logits_f32, int32_t num_rows,
                                  int32_t vocab_size, int32_t* out_ids_dev, float* out_probs_dev) {
  return dispatch_argmax_f32_impl(stream, logits_f32, num_rows, vocab_size, 1, out_ids_dev, out_probs_dev);
}

int32_t loom_cuda_copy_strided_bf16(void* stream, const void* src_bf16, int32_t src_stride, int32_t src_col_offset,
                                    void* dst_bf16, int32_t dst_stride, int32_t dst_col_offset,
                                    int32_t rows, int32_t cols) {
  BufferBinding bs{}, bd{};
  MetalStream* s = (rows > 0 && cols > 0) ? prep_stream(stream, src_bf16, bs, dst_bf16, bd) : nullptr;
  if (!s) return -1;
  const bool vec4 = (((src_stride | src_col_offset | dst_stride | dst_col_offset | cols) & 3) == 0 &&
                     ((bs.offset | bd.offset) & 7) == 0);
  StridedCopyParams p{src_stride, src_col_offset, dst_stride, dst_col_offset, rows, cols};
  const int64_t n = static_cast<int64_t>(rows) * (vec4 ? (cols >> 2) : cols);
  return run_1d(s->ensure_compute_encoder(), vec4 ? "copy_strided_bf16x4_k" : "copy_strided_bf16_k", n, 256u, p, bs, bd);
}

int32_t loom_cuda_broadcast_rows_ihc(void* stream, const void* x_bf16, int32_t num_tokens,
                                     int32_t hidden_dim, int32_t hc_mult, void* out_bf16) {
  BufferBinding bx{}, bo{};
  MetalStream* s = (num_tokens > 0 && hidden_dim > 0 && hc_mult > 0) ? prep_stream(stream, x_bf16, bx, out_bf16, bo) : nullptr;
  if (!s) return -1;
  BroadcastIhcParams p{num_tokens, hidden_dim, hc_mult};
  return run_1d(s->ensure_compute_encoder(), "broadcast_rows_ihc_k",
                static_cast<int64_t>(num_tokens) * hc_mult * hidden_dim, 256u, p, bx, bo);
}

int32_t loom_dev_dflash_grouped_conv_bf16(void* stream, const void* x_bf16, const void* delta_bf16,
                                          const void* base_bf16, int32_t num_tokens, int32_t hidden_dim,
                                          int32_t block_size, int32_t taps, int32_t group_size,
                                          int32_t side, void* out_bf16) {
  BufferBinding bx{}, bd{}, bb{}, bo{};
  MetalStream* s = (num_tokens > 0 && hidden_dim > 0 && block_size > 0 && taps > 0 && group_size > 0 &&
                    (hidden_dim % group_size) == 0 && (side == 0 || side == 1))
                       ? prep_stream(stream, x_bf16, bx, delta_bf16, bd, base_bf16, bb, out_bf16, bo) : nullptr;
  if (!s) return -1;
  DFlashConvParams p{num_tokens, hidden_dim, block_size, taps, group_size, hidden_dim / group_size, side};
  return run_1d(s->ensure_compute_encoder(), "dflash_grouped_conv_bf16_k",
                static_cast<int64_t>(num_tokens) * hidden_dim, 256u, p, bx, bd, bb, bo);
}

int32_t loom_dev_dflash_grouped_conv_add_bf16(void* stream, const void* x_bf16, const void* delta_bf16,
                                              const void* base_bf16, int32_t num_tokens, int32_t hidden_dim,
                                              int32_t block_size, int32_t taps, int32_t group_size,
                                              int32_t side, void* inout_res_bf16) {
  BufferBinding bx{}, bd{}, bb{}, br{};
  MetalStream* s = (num_tokens > 0 && hidden_dim > 0 && block_size > 0 && taps > 0 && group_size > 0 &&
                    (hidden_dim % group_size) == 0 && (side == 0 || side == 1))
                       ? prep_stream(stream, x_bf16, bx, delta_bf16, bd, base_bf16, bb, inout_res_bf16, br) : nullptr;
  if (!s) return -1;
  DFlashConvParams p{num_tokens, hidden_dim, block_size, taps, group_size, hidden_dim / group_size, side};
  return run_1d(s->ensure_compute_encoder(), "dflash_grouped_conv_add_bf16_k",
                static_cast<int64_t>(num_tokens) * hidden_dim, 256u, p, bx, bd, bb, br);
}

int32_t loom_dev_gqa_attn_dflash_ring_ex_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                              const void* v_cache_bf16, const int32_t* q_positions_dev,
                                              int32_t num_q_tokens, int32_t kv_len, int32_t kv_ring_cap,
                                              int32_t swa_window, int32_t is_causal,
                                              int32_t num_q_heads, int32_t num_kv_heads,
                                              int32_t head_dim, float attn_scale, void* out_bf16) {
  BufferBinding bq{}, bk{}, bv{}, bpos{}, bo{};
  MetalStream* s = (num_q_tokens > 0 && kv_ring_cap >= 0 && num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0)
                       ? prep_stream(stream, q_bf16, bq, k_cache_bf16, bk, v_cache_bf16, bv, q_positions_dev, bpos, out_bf16, bo) : nullptr;
  if (!s) return -1;
  DFlashGqaParams p{num_q_tokens, kv_len, kv_ring_cap, swa_window, is_causal, num_q_heads, num_kv_heads, head_dim, attn_scale};
  return run_tg(s->ensure_compute_encoder(), "gqa_attn_dflash_bf16_k", sz3(num_q_heads, num_q_tokens), sz3(256), p, bq, bk, bv, bpos, bo);
}

int32_t loom_dev_gqa_attn_dflash_ring_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                           const void* v_cache_bf16, const int32_t* q_positions_dev,
                                           int32_t num_q_tokens, int32_t kv_len, int32_t kv_ring_cap,
                                           int32_t swa_window, int32_t num_q_heads, int32_t num_kv_heads,
                                           int32_t head_dim, float attn_scale, void* out_bf16) {
  return loom_dev_gqa_attn_dflash_ring_ex_bf16(stream, q_bf16, k_cache_bf16, v_cache_bf16, q_positions_dev,
                                               num_q_tokens, kv_len, kv_ring_cap, swa_window, /*is_causal=*/0,
                                               num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_dflash_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                      const void* v_cache_bf16, const int32_t* q_positions_dev,
                                      int32_t num_q_tokens, int32_t kv_len, int32_t swa_window,
                                      int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                                      float attn_scale, void* out_bf16) {
  return loom_dev_gqa_attn_dflash_ring_bf16(stream, q_bf16, k_cache_bf16, v_cache_bf16, q_positions_dev,
                                            num_q_tokens, kv_len, 0, swa_window, num_q_heads, num_kv_heads,
                                            head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_clamp_bf16(void* stream, void* inout_bf16, int64_t num_elems, float min_val, float max_val) {
  BufferBinding bx{};
  MetalStream* s = (num_elems > 0) ? prep_stream(stream, inout_bf16, bx) : nullptr;
  if (!s) return -1;
  ClampParams p{num_elems, min_val, max_val};
  return run_1d(s->ensure_compute_encoder(), "clamp_bf16_k", num_elems, 256u, p, bx);
}

int32_t loom_dev_topk_f32(void* stream, const float* scores_f32, int32_t rows, int32_t cols,
                          int32_t top_k, int32_t* out_ids_dev, float* out_vals_dev) {
  BufferBinding bs{}, bi{}, bv{};
  MetalStream* s = (rows > 0 && cols > 0 && top_k > 0 && top_k <= 64 && top_k <= cols)
                       ? prep_stream(stream, scores_f32, bs, out_ids_dev, bi, out_vals_dev, bv) : nullptr;
  if (!s) return -1;
  const int32_t max_chunks_8 = std::max<int32_t>(1, 2048 / top_k);
  const int32_t nc8 = std::clamp<int32_t>((cols + 2047) / 2048, 1, max_chunks_8);
  const bool use_loc8 = (cols <= nc8 * 2048 && nc8 * top_k <= 2048);
  const int32_t max_chunks = std::max<int32_t>(1, 4096 / top_k);
  const int32_t num_chunks = use_loc8 ? nc8 : std::clamp<int32_t>((cols + 4095) / 4096, 1, max_chunks);
  if (!use_loc8 && cols > num_chunks * 4096) return -1;
  id<MTLBuffer> tids = nil, tvals = nil;
  {
    auto& ms = moe_scratch();
    std::lock_guard<std::mutex> lk(ms.mu);
    if (!ms.ensure_topk_tmp(static_cast<size_t>(rows) * num_chunks * top_k)) return -1;
    tids = ms.topk_ids_tmp; tvals = ms.topk_vals_tmp;
  }
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  TopkStage1Params p{rows, cols, top_k, num_chunks};
  if (run_tg(enc, use_loc8 ? "topk_f32_stage1_loc8_k" : "topk_f32_stage1_k",
             sz3(num_chunks, rows), sz3(256), p, bs, tids, tvals) != 0) return -1;
  return run_tg(enc, use_loc8 ? "topk_f32_stage2_loc8_k" : "topk_f32_stage2_k",
                sz3(rows), sz3(256), p, tids, tvals, bi, bv);
}

int32_t loom_dev_causal_conv1d_batched_bf16(void* stream, const void* x_bf16, const void* w_bf16,
                                            void* state_pool_bf16, const int32_t* state_in_slots,
                                            const int32_t* state_out_slots, const int32_t* cu_tokens,
                                            int32_t num_seqs, int32_t channels, int32_t kernel_size,
                                            int32_t dilation, int32_t apply_silu, void* out_bf16) {
  BufferBinding bx{}, bw{}, bs{}, bin{}, bout_s{}, bcu{}, bo{};
  MetalStream* s = (num_seqs > 0 && channels > 0 && kernel_size >= 1 && kernel_size <= 8 &&
                    dilation >= 1 && (kernel_size - 1) * dilation <= 16)
                       ? prep_stream(stream, x_bf16, bx, w_bf16, bw, state_pool_bf16, bs,
                                     state_in_slots, bin, state_out_slots, bout_s, cu_tokens, bcu, out_bf16, bo) : nullptr;
  if (!s) return -1;
  Conv1dBatchedParams p{num_seqs, channels, kernel_size, dilation, apply_silu};
  return run_th(s->ensure_compute_encoder(), "causal_conv1d_batched_bf16_k",
                sz3(channels, num_seqs), sz3(std::min<int32_t>(256, channels)), p, bx, bw, bs, bin, bout_s, bcu, bo);
}

int32_t loom_dev_gated_delta_rule_batched_bf16(void* stream, const void* mixed_qkv_bf16,
                                               const void* a_bf16, const void* b_bf16,
                                               const void* a_log_bf16, const void* dt_bias_bf16,
                                               float* state_pool_f32, const int32_t* state_in_slots,
                                               const int32_t* state_out_slots, const int32_t* cu_tokens,
                                               int32_t num_seqs, int32_t num_k_heads, int32_t num_v_heads,
                                               int32_t head_k_dim, int32_t head_v_dim, float eps, void* out_bf16) {
  BufferBinding bqkv{}, ba{}, bb{}, bal{}, bdt{}, bs{}, bin{}, bout_s{}, bcu{}, bo{};
  MetalStream* s = (num_seqs > 0 && head_k_dim == 128 && head_v_dim == 128)
                       ? prep_stream(stream, mixed_qkv_bf16, bqkv, a_bf16, ba, b_bf16, bb, a_log_bf16, bal,
                                     dt_bias_bf16, bdt, state_pool_f32, bs, state_in_slots, bin,
                                     state_out_slots, bout_s, cu_tokens, bcu) : nullptr;
  if (!s || !resolve_opt(out_bf16, bqkv, bo)) return -1;
  DeltaNetBatchedParams p{num_seqs, num_k_heads, num_v_heads, out_bf16 ? 1 : 0, eps};
  return run_tg(s->ensure_compute_encoder(), "gated_delta_rule_batched_bf16_k",
                sz3(num_v_heads, 16, num_seqs), sz3(32), p, bqkv, ba, bb, bal, bdt, bs, bin, bout_s, bcu, bo);
}

int32_t loom_dev_gqa_attn_paged_fp8(void* stream, const void* q_bf16, const void* k_fp8_pool,
                                    const void* k_sf_pool, const void* v_fp8_pool, const void* v_sf_pool,
                                    const int32_t* req_page_table, const int32_t* req_slots,
                                    const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                    const int32_t* topk_indices_opt, int32_t topk_width,
                                    int32_t sparse_budget, int32_t max_pages_per_seq, int32_t page_size,
                                    int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                    int32_t head_dim, float attn_scale, void* out_bf16) {
  return (k_sf_pool && v_sf_pool)
             ? dispatch_gqa_attn_paged_impl(stream, q_bf16, k_fp8_pool, k_sf_pool, v_fp8_pool, v_sf_pool,
                                            req_page_table, req_slots, token_to_seq, q_positions_dev,
                                            topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
                                            page_size, num_q_tokens, num_q_heads, num_kv_heads, head_dim,
                                            attn_scale, out_bf16) : -1;
}

int32_t loom_dev_gqa_attn_paged_bf16(void* stream, const void* q_bf16, const void* k_pool_bf16,
                                     const void* v_pool_bf16, const int32_t* req_page_table,
                                     const int32_t* req_slots, const int32_t* token_to_seq,
                                     const int32_t* q_positions_dev, const int32_t* topk_indices_opt,
                                     int32_t topk_width, int32_t sparse_budget, int32_t max_pages_per_seq,
                                     int32_t page_size, int32_t num_q_tokens, int32_t num_q_heads,
                                     int32_t num_kv_heads, int32_t head_dim, float attn_scale, void* out_bf16) {
  return dispatch_gqa_attn_paged_impl(stream, q_bf16, k_pool_bf16, nullptr, v_pool_bf16, nullptr,
                                      req_page_table, req_slots, token_to_seq, q_positions_dev,
                                      topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
                                      page_size, num_q_tokens, num_q_heads, num_kv_heads, head_dim,
                                      attn_scale, out_bf16);
}

int32_t loom_dev_qsa_compress_groups_paged_bf16(void* stream, const void* idx_k_raw_pool,
                                                const void* k_norm_w_bf16, const int32_t* req_page_table,
                                                const int32_t* req_slots, const int32_t* token_to_seq,
                                                const int32_t* positions_dev, int32_t g0,
                                                int32_t num_groups_or_tokens, int32_t max_pages_per_seq,
                                                int32_t page_size, int32_t compress_ratio, int32_t head_dim,
                                                int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset,
                                                float eps, void* idx_k_grp_pool) {
  BufferBinding br{}, bw{}, bpt{}, brs{}, bt2s{}, bpos{}, bg{};
  MetalStream* s = (num_groups_or_tokens > 0 && page_size > 0 && compress_ratio > 0 &&
                    (page_size % compress_ratio) == 0 && head_dim > 0 && head_dim <= 256)
                       ? prep_stream(stream, idx_k_raw_pool, br, k_norm_w_bf16, bw, req_page_table, bpt,
                                     req_slots, brs, idx_k_grp_pool, bg) : nullptr;
  if (!s || !resolve_opt(token_to_seq, brs, bt2s) || !resolve_opt(positions_dev, brs, bpos)) return -1;
  QsaCompressPagedParams p{g0, num_groups_or_tokens, positions_dev ? 1 : 0, token_to_seq ? 1 : 0,
                           max_pages_per_seq, page_size, compress_ratio, head_dim, rotary_dim,
                           rope_theta, rope_pos_offset, eps};
  return run_tg(s->ensure_compute_encoder(), "qsa_compress_groups_paged_bf16_k",
                sz3(num_groups_or_tokens), sz3(((head_dim + 31) / 32) * 32), p, br, bw, bpt, brs, bt2s, bpos, bg);
}

int32_t loom_dev_qsa_indexer_score_topk_paged(void* stream, const void* q_idx_bf16,
                                              const void* k_grp_pool_bf16, const int32_t* req_page_table,
                                              const int32_t* req_slots, const int32_t* token_to_seq,
                                              const int32_t* q_positions_dev, int32_t max_pages_per_seq,
                                              int32_t page_size, int32_t num_q_tokens, int32_t max_groups_cap,
                                              int32_t index_n_heads, int32_t index_head_dim,
                                              int32_t compress_ratio, int32_t token_budget,
                                              uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  BufferBinding bq{}, bk{}, bpt{}, brs{}, bt2s{}, bpos{}, bo{};
  MetalStream* s = (num_q_tokens > 0 && page_size > 0 && compress_ratio > 0 &&
                    (page_size % compress_ratio) == 0 && token_budget > 0)
                       ? prep_stream(stream, q_idx_bf16, bq, k_grp_pool_bf16, bk, req_page_table, bpt,
                                     req_slots, brs, token_to_seq, bt2s, q_positions_dev, bpos, out_topk_indices, bo) : nullptr;
  if (!s) return -1;
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!keys_scratch_dev || max_groups_cap <= 0) {
    QsaIndexerPagedParams p{num_q_tokens, max_pages_per_seq, page_size, 0, index_n_heads,
                            index_head_dim, compress_ratio, token_budget};
    return run_tg(enc, "qsa_indexer_score_topk_paged_smem_k", sz3(num_q_tokens), sz3(256), p, bq, bk, bpt, brs, bt2s, bpos, bo);
  }
  BufferBinding bkeys{};
  if (!MetalRuntime::instance().resolve_ptr(keys_scratch_dev, bkeys)) return -1;
  QsaIndexerPagedParams p1{num_q_tokens, max_pages_per_seq, page_size, max_groups_cap,
                           index_n_heads, index_head_dim, compress_ratio, token_budget};
  if (index_n_heads == 4 && index_head_dim == 128) {
    const int32_t sg_blocks_x = std::min<int32_t>(2048, std::max<int32_t>(1, (max_groups_cap + 31) / 32));
    if (run_tg(enc, "qsa_indexer_score_global_paged_sg_h4d128_k",
               sz3(sg_blocks_x, (num_q_tokens + 7) / 8), sz3(256), p1, bq, bk, bpt, brs, bt2s, bpos, bkeys) != 0) return -1;
  } else {
    const int32_t blocks_x = std::min<int32_t>(1024, std::max<int32_t>(1, (max_groups_cap + 255) / 256));
    if (run_tg(enc, "qsa_indexer_score_global_paged_k", sz3(blocks_x, num_q_tokens), sz3(256), p1, bq, bk, bpt, brs, bt2s, bpos, bkeys) != 0) return -1;
  }
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  QsaIndexerGlobalParams p2{num_q_tokens, 0, max_groups_cap, index_n_heads, index_head_dim, compress_ratio, token_budget};
  return dispatch_qsa_radix_select_global(s, enc, p2, bkeys, bpos, bo);
}

int32_t loom_dev_quantize_scatter_kv_fp8_shuttle(void* stream, const void* k_bf16, const void* v_bf16,
                                                 const int32_t* slot_mapping_dev, int32_t num_tokens,
                                                 int32_t num_kv_heads, int32_t head_dim,
                                                 const LoomKvShuttleView* shuttle) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->k_sf_l1 || !shuttle->v_l1 || !shuttle->v_sf_l1 ||
      shuttle->k_l2 || shuttle->v_l2 || shuttle->k_sf_l2 || shuttle->v_sf_l2) return -1;
  return loom_dev_quantize_scatter_kv_fp8(stream, k_bf16, v_bf16, slot_mapping_dev, num_tokens,
                                          num_kv_heads, head_dim, shuttle->k_l1, shuttle->k_sf_l1,
                                          shuttle->v_l1, shuttle->v_sf_l1);
}

int32_t loom_dev_scatter_kv_bf16_shuttle(void* stream, const void* k_bf16, const void* v_bf16,
                                         const int32_t* slot_mapping_dev, int32_t num_tokens,
                                         int32_t num_kv_heads, int32_t head_dim,
                                         const LoomKvShuttleView* shuttle) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || shuttle->k_l2 || shuttle->v_l2 ||
      num_kv_heads <= 0 || head_dim <= 0) return -1;
  const int32_t cols = num_kv_heads * head_dim;
  return (loom_dev_scatter_rows_bf16(stream, k_bf16, cols, 0, shuttle->k_l1, cols, slot_mapping_dev, num_tokens, cols) == 0 &&
          loom_dev_scatter_rows_bf16(stream, v_bf16, cols, 0, shuttle->v_l1, cols, slot_mapping_dev, num_tokens, cols) == 0) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_paged_fp8_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                            const int32_t* req_page_table, const int32_t* req_slots,
                                            const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                            const int32_t* topk_indices_opt, int32_t topk_width,
                                            int32_t sparse_budget, int32_t max_pages_per_seq,
                                            int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                            int32_t head_dim, float attn_scale, void* out_bf16) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->k_sf_l1 || !shuttle->v_l1 || !shuttle->v_sf_l1 ||
      shuttle->k_l2 || shuttle->v_l2 || shuttle->k_sf_l2 || shuttle->v_sf_l2) return -1;
  return loom_dev_gqa_attn_paged_fp8(stream, q_bf16, shuttle->k_l1, shuttle->k_sf_l1, shuttle->v_l1, shuttle->v_sf_l1,
                                     req_page_table, req_slots, token_to_seq, q_positions_dev, topk_indices_opt,
                                     topk_width, sparse_budget, max_pages_per_seq, shuttle->page_size,
                                     num_q_tokens, num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_bf16_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                             const int32_t* req_page_table, const int32_t* req_slots,
                                             const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                             const int32_t* topk_indices_opt, int32_t topk_width,
                                             int32_t sparse_budget, int32_t max_pages_per_seq,
                                             int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                             int32_t head_dim, float attn_scale, void* out_bf16) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || shuttle->k_l2 || shuttle->v_l2) return -1;
  return loom_dev_gqa_attn_paged_bf16(stream, q_bf16, shuttle->k_l1, shuttle->v_l1, req_page_table,
                                      req_slots, token_to_seq, q_positions_dev, topk_indices_opt,
                                      topk_width, sparse_budget, max_pages_per_seq, shuttle->page_size,
                                      num_q_tokens, num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_copy_kv_page_shuttle(void* stream, const LoomKvShuttleView* shuttle,
                                      void* idx_k_grp_pool_bf16, void* idx_k_raw_pool_bf16,
                                      int32_t src_page, int32_t dst_page, int32_t num_kv_heads, int32_t head_dim,
                                      int32_t idx_head_dim, int32_t idx_compress_ratio, int32_t fp8_kv) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || shuttle->page_size <= 0 || shuttle->l1_num_pages <= 0 ||
      src_page < 0 || dst_page < 0 || num_kv_heads <= 0 || head_dim <= 0) return -1;
  if (src_page == dst_page) return 0;
  const size_t ps = static_cast<size_t>(shuttle->page_size);
  const size_t kv_pb = ps * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * (fp8_kv ? 1ULL : 2ULL);
  const size_t sf_pb = fp8_kv ? (ps * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim / 32) * 2ULL) : 0ULL;
  const size_t grp_pb = (idx_k_grp_pool_bf16 && idx_compress_ratio > 0 && idx_head_dim > 0)
                            ? ((ps / static_cast<size_t>(idx_compress_ratio)) * static_cast<size_t>(idx_head_dim) * 2ULL) : 0ULL;
  const size_t raw_pb = (idx_k_raw_pool_bf16 && idx_head_dim > 0) ? (ps * static_cast<size_t>(idx_head_dim) * 2ULL) : 0ULL;
  const bool src_l2 = (src_page >= shuttle->l1_num_pages), dst_l2 = (dst_page >= shuttle->l1_num_pages);
  if ((src_l2 || dst_l2) && (!shuttle->k_l2 || !shuttle->v_l2 || (fp8_kv && (!shuttle->k_sf_l2 || !shuttle->v_sf_l2)))) return -1;
  const size_t sloc = static_cast<size_t>(src_l2 ? (src_page - shuttle->l1_num_pages) : src_page);
  const size_t dloc = static_cast<size_t>(dst_l2 ? (dst_page - shuttle->l1_num_pages) : dst_page);
  auto cp = [&](void* bd, size_t dl, const void* bs, size_t sl, size_t pb) {
    return (!bd || !bs || pb == 0) ||
           loom_cuda_memcpy_d2d(stream, static_cast<uint8_t*>(bd) + dl * pb, static_cast<const uint8_t*>(bs) + sl * pb, pb) == 0;
  };
  return (cp(dst_l2 ? shuttle->k_l2 : shuttle->k_l1, dloc, src_l2 ? shuttle->k_l2 : shuttle->k_l1, sloc, kv_pb) &&
          cp(dst_l2 ? shuttle->v_l2 : shuttle->v_l1, dloc, src_l2 ? shuttle->v_l2 : shuttle->v_l1, sloc, kv_pb) &&
          (!sf_pb || (cp(dst_l2 ? shuttle->k_sf_l2 : shuttle->k_sf_l1, dloc, src_l2 ? shuttle->k_sf_l2 : shuttle->k_sf_l1, sloc, sf_pb) &&
                      cp(dst_l2 ? shuttle->v_sf_l2 : shuttle->v_sf_l1, dloc, src_l2 ? shuttle->v_sf_l2 : shuttle->v_sf_l1, sloc, sf_pb))) &&
          cp(idx_k_grp_pool_bf16, static_cast<size_t>(dst_page), idx_k_grp_pool_bf16, static_cast<size_t>(src_page), grp_pb) &&
          cp(idx_k_raw_pool_bf16, static_cast<size_t>(dst_page), idx_k_raw_pool_bf16, static_cast<size_t>(src_page), raw_pb)) ? 0 : -1;
}

int32_t loom_dev_gather_kv_pages_to_contiguous_shuttle(
    void* stream, const LoomKvShuttleView* shuttle, const void* idx_k_grp_pool_bf16,
    const void* idx_k_raw_pool_bf16, const int32_t* req_page_table_dev, int32_t req_slot,
    int32_t max_pages_per_seq, int32_t num_tokens, int32_t num_kv_heads, int32_t head_dim,
    int32_t idx_head_dim, int32_t idx_compress_ratio, int32_t fp8_kv, void* dst_k, void* dst_k_sf,
    void* dst_v, void* dst_v_sf, void* dst_idx_k_raw, void* dst_idx_k_grp) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || !req_page_table_dev || !dst_k || !dst_v ||
      shuttle->page_size <= 0 || shuttle->l1_num_pages <= 0 || req_slot <= 0 || max_pages_per_seq <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0) return -1;
  if (num_tokens <= 0) return 0;
  const int32_t ps = shuttle->page_size, num_pages = (num_tokens + ps - 1) / ps;
  if (num_pages > max_pages_per_seq) return -1;
  std::vector<int32_t> h_pages(static_cast<size_t>(num_pages), 0);
  if (loom_cuda_memcpy_d2h(stream, h_pages.data(),
                           req_page_table_dev + static_cast<size_t>(req_slot) * static_cast<size_t>(max_pages_per_seq),
                           static_cast<size_t>(num_pages) * sizeof(int32_t)) != 0 ||
      loom_cuda_stream_sync(stream) != 0) return -1;
  const size_t kv_tok = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * (fp8_kv ? 1ULL : 2ULL);
  const size_t sf_tok = fp8_kv ? (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim / 32) * 2ULL) : 0ULL;
  const size_t idx_tok = (idx_head_dim > 0) ? (static_cast<size_t>(idx_head_dim) * 2ULL) : 0ULL;
  const int32_t gpp = (idx_compress_ratio > 0) ? (ps / idx_compress_ratio) : 0;
  const int32_t num_groups = (idx_compress_ratio > 0) ? (num_tokens / idx_compress_ratio) : 0;
  auto cp = [&](void* dst, size_t d_off, const void* src, size_t s_off, size_t nbytes) {
    return loom_cuda_memcpy_d2d(stream, static_cast<uint8_t*>(dst) + d_off, static_cast<const uint8_t*>(src) + s_off, nbytes) == 0;
  };
  for (int32_t p = 0; p < num_pages; ++p) {
    const int32_t phys_p = h_pages[static_cast<size_t>(p)];
    if (phys_p <= 0) return -1;
    const bool in_l2 = (phys_p >= shuttle->l1_num_pages);
    if (in_l2 && (!shuttle->k_l2 || !shuttle->v_l2 || (fp8_kv && (!shuttle->k_sf_l2 || !shuttle->v_sf_l2)))) return -1;
    const size_t src_kv = static_cast<size_t>(in_l2 ? (phys_p - shuttle->l1_num_pages) : phys_p) * static_cast<size_t>(ps);
    const size_t tok0 = static_cast<size_t>(p) * static_cast<size_t>(ps);
    const size_t ntok = static_cast<size_t>(std::min<int32_t>(ps, num_tokens - p * ps));
    if (!cp(dst_k, tok0 * kv_tok, in_l2 ? shuttle->k_l2 : shuttle->k_l1, src_kv * kv_tok, ntok * kv_tok) ||
        !cp(dst_v, tok0 * kv_tok, in_l2 ? shuttle->v_l2 : shuttle->v_l1, src_kv * kv_tok, ntok * kv_tok)) return -1;
    if (sf_tok > 0 && dst_k_sf && dst_v_sf &&
        (!cp(dst_k_sf, tok0 * sf_tok, in_l2 ? shuttle->k_sf_l2 : shuttle->k_sf_l1, src_kv * sf_tok, ntok * sf_tok) ||
         !cp(dst_v_sf, tok0 * sf_tok, in_l2 ? shuttle->v_sf_l2 : shuttle->v_sf_l1, src_kv * sf_tok, ntok * sf_tok))) return -1;
    if (idx_k_raw_pool_bf16 && dst_idx_k_raw && idx_tok > 0 &&
        !cp(dst_idx_k_raw, tok0 * idx_tok, idx_k_raw_pool_bf16, static_cast<size_t>(phys_p) * ps * idx_tok, ntok * idx_tok)) return -1;
    if (idx_k_grp_pool_bf16 && dst_idx_k_grp && gpp > 0 && idx_tok > 0) {
      const int32_t grp0 = p * gpp, ngrp = std::min<int32_t>(gpp, std::max<int32_t>(0, num_groups - grp0));
      if (ngrp > 0 && !cp(dst_idx_k_grp, static_cast<size_t>(grp0) * idx_tok, idx_k_grp_pool_bf16,
                          static_cast<size_t>(phys_p) * static_cast<size_t>(gpp) * idx_tok, static_cast<size_t>(ngrp) * idx_tok)) return -1;
    }
  }
  return 0;
}

int32_t loom_internal_release_qwen4_scratch(void) { moe_scratch().release_all(); return 0; }

int32_t loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const void* sub_out_bf16, const void* raw_inj_bf16, int32_t inj_stride,
    const void* norm_w_bf16, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
    float eps, void* residual_inout_bf16, void* h_norm_bf16, void* out_fp8_u8, void* out_sc_u8) {
  if (out_fp8_u8 != nullptr || out_sc_u8 != nullptr) return -1; /* MXFP8 output is SM120-only */
  if (num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 || inj_stride < hc_count) {
    return -1;
  }
  BufferBinding bs{}, bi{}, bw{}, br{}, bo{};
  MetalStream* s = prep_stream(stream, sub_out_bf16, bs, raw_inj_bf16, bi, norm_w_bf16, bw,
                               residual_inout_bf16, br, h_norm_bf16, bo);
  if (!s) return -1;
  if (((bs.offset | bw.offset | br.offset | bo.offset) & 7u) != 0u) return -1;
  /* Match dispatch_rmsnorm_impl's exact TG geometry (32 for dim<=128, 256 otherwise) for 0-ULP parity at all D! */
  const int32_t tg = (hidden_dim <= 128) ? 32 : 256;
  HcInjectRmsNormParams p{num_tokens, hc_count, hidden_dim, inj_stride, eps};
  return run_tg(s->ensure_compute_encoder(), "hc_inject_rmsnorm_plus1_bf16_k",
                sz3(num_tokens * hc_count), sz3(tg), p, bs, bi, bw, br, bo);
}
int32_t loom_dev_hc_inject_shared_strided_bf16(
    void* stream, const void* routed_out_bf16, const void* shared_out_bf16, const void* shared_scalar_bf16,
    const void* raw_inj_bf16, int32_t inj_stride, int32_t num_tokens, int32_t hc_count, int32_t hidden_dim,
    void* residual_inout_bf16) {
  if (num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 || inj_stride < hc_count) {
    return -1;
  }
  BufferBinding brout{}, bsh{}, bsc{}, binj{}, bres{};
  MetalStream* s = prep_stream(stream, routed_out_bf16, brout, shared_out_bf16, bsh, shared_scalar_bf16, bsc,
                               raw_inj_bf16, binj, residual_inout_bf16, bres);
  if (!s || ((brout.offset | bsh.offset | bres.offset) & 7u) != 0u) return -1;
  HcInjectStridedParams p{num_tokens, hc_count, hidden_dim, inj_stride};
  const int32_t d4 = hidden_dim >> 2;
  return run_th(s->ensure_compute_encoder(), "hc_inject_shared_strided_vec4_k",
                sz3(d4, num_tokens * hc_count), sz3(std::min<int32_t>(d4, 256)), p, brout, bsh, bsc, binj, bres);
}

int32_t loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const void* routed_out_bf16, const void* shared_out_bf16, const void* shared_scalar_bf16,
    const void* raw_inj_bf16, int32_t inj_stride, const void* norm_w_bf16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_dim, float eps,
    void* residual_inout_bf16, void* h_norm_bf16, void* out_fp8_u8, void* out_sc_u8) {
  if (out_fp8_u8 != nullptr || out_sc_u8 != nullptr) return -1; /* MXFP8 output is SM120-only */
  if (num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 || inj_stride < hc_count) {
    return -1;
  }
  BufferBinding brout{}, bsh{}, bsc{}, binj{}, bw{}, bres{}, bo{};
  MetalStream* s = prep_stream(stream, routed_out_bf16, brout, shared_out_bf16, bsh, shared_scalar_bf16, bsc,
                               raw_inj_bf16, binj, norm_w_bf16, bw, residual_inout_bf16, bres, h_norm_bf16, bo);
  if (!s || ((brout.offset | bsh.offset | bw.offset | bres.offset | bo.offset) & 7u) != 0u) return -1;
  const int32_t tg = (hidden_dim <= 128) ? 32 : 256;
  HcInjectRmsNormParams p{num_tokens, hc_count, hidden_dim, inj_stride, eps};
  return run_tg(s->ensure_compute_encoder(), "hc_inject_shared_rmsnorm_plus1_bf16_k",
                sz3(num_tokens * hc_count), sz3(tg), p, brout, bsh, bsc, binj, bw, bres, bo);
}
int32_t loom_dev_swiglu_split_bf16(void* stream, const void* gu_bf16, int32_t num_tokens, int32_t inter_dim,
                                   void* out_bf16) {
  BufferBinding bgu{}, bo{};
  MetalStream* s = (num_tokens > 0 && inter_dim > 0) ? prep_stream(stream, gu_bf16, bgu, out_bf16, bo) : nullptr;
  if (!s) return -1;
  struct SwigluSplitParams { int32_t T; int32_t I; } p{num_tokens, inter_dim};
  return run_1d(s->ensure_compute_encoder(), "swiglu_split_bf16_k",
                static_cast<int64_t>(num_tokens) * inter_dim, 256u, p, bgu, bo);
}
int32_t loom_dev_qsa_qkv_prep_bf16(void* stream, const void* fused_bf16, const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16, const int32_t* rope_pos_dev,
                                   const int32_t* slot_map_opt, int32_t num_tokens, int32_t num_q_heads,
                                   int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                   int32_t idx_q_dim, int32_t idx_d, float rope_theta, float eps,
                                   void* q_out_bf16, void* gate_out_bf16, void* k_out_bf16, void* v_out_bf16,
                                   void* idx_qk_out_opt, void* idx_k_raw_dst_opt) {
  BufferBinding bf{}, bqn{}, bkn{}, bpos{}, bsm{}, bq{}, bg{}, bk{}, bv{}, biq{}, bir{};
  MetalStream* s = (num_tokens > 0 && num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0 &&
                    rotary_dim > 0 && (rotary_dim & 1) == 0 && rotary_dim <= 256 && rotary_dim <= head_dim &&
                    idx_q_dim >= 0 && idx_d >= 0)
                       ? prep_stream(stream, fused_bf16, bf, q_norm_w_bf16, bqn, k_norm_w_bf16, bkn,
                                     rope_pos_dev, bpos, q_out_bf16, bq, gate_out_bf16, bg, k_out_bf16, bk,
                                     v_out_bf16, bv)
                       : nullptr;
  if (!s || !resolve_opt(slot_map_opt, bpos, bsm) ||
      !resolve_opt(idx_qk_out_opt, bv, biq) ||
      !resolve_opt(idx_k_raw_dst_opt, bv, bir)) {
    return -1;
  }
  const int32_t idx_qk_dim = idx_q_dim + idx_d;
  const int32_t idx_tgs = (idx_qk_out_opt || (idx_k_raw_dst_opt && slot_map_opt))
                              ? ((idx_qk_dim + 255) / 256)
                              : 0;
  QsaQkvPrepParams p{num_q_heads, num_kv_heads, head_dim, rotary_dim, idx_q_dim, idx_d,
                     rope_theta, eps, slot_map_opt ? 1 : 0, idx_qk_out_opt ? 1 : 0,
                     idx_k_raw_dst_opt ? 1 : 0};
  return run_tg(s->ensure_compute_encoder(), "qsa_qkv_prep_bf16_k",
                sz3(num_q_heads + 2 * num_kv_heads + idx_tgs, num_tokens), sz3(256), p,
                bf, bqn, bkn, bpos, bsm, bq, bg, bk, bv, biq, bir);
}

int32_t loom_dev_dflash_qkvg_prep_ring_bf16(void* stream, const void* fused_qkvg_bf16,
                                            const void* q_norm_w_bf16, const void* k_norm_w_bf16,
                                            const int32_t* pos_dev, int32_t num_tokens, int32_t num_q_heads,
                                            int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                            int32_t ring_cap, float rope_theta, float eps,
                                            void* q_out_bf16, void* gate_out_bf16,
                                            void* k_cache_bf16, void* v_cache_bf16) {
  BufferBinding bf{}, bqn{}, bkn{}, bpos{}, bq{}, bg{}, bk{}, bv{};
  MetalStream* s = (num_tokens > 0 && num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0 &&
                    rotary_dim > 0 && (rotary_dim & 1) == 0 && rotary_dim <= 256 && rotary_dim <= head_dim &&
                    ring_cap >= 0 && (ring_cap == 0 || (ring_cap & (ring_cap - 1)) == 0))
                       ? prep_stream(stream, fused_qkvg_bf16, bf, q_norm_w_bf16, bqn, k_norm_w_bf16, bkn,
                                     pos_dev, bpos, q_out_bf16, bq, gate_out_bf16, bg,
                                     k_cache_bf16, bk, v_cache_bf16, bv)
                       : nullptr;
  if (!s) return -1;
  DflashQkvgPrepParams p{num_q_heads, num_kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, eps};
  return run_tg(s->ensure_compute_encoder(), "dflash_qkvg_prep_ring_bf16_k",
                sz3(num_q_heads + 2 * num_kv_heads, num_tokens), sz3(256), p,
                bf, bqn, bkn, bpos, bq, bg, bk, bv);
}

int32_t loom_dev_dflash_qkv_prep_ring_bf16(void* stream, const void* fused_qkv_bf16,
                                           const void* q_norm_w_bf16, const void* k_norm_w_bf16,
                                           const int32_t* pos_dev, int32_t num_tokens, int32_t num_q_heads,
                                           int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                           int32_t ring_cap, int32_t norm_plus_one,
                                           float rope_theta, float eps,
                                           void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16) {
  BufferBinding bf{}, bqn{}, bkn{}, bpos{}, bq{}, bk{}, bv{};
  MetalStream* s = (num_tokens > 0 && num_q_heads > 0 && num_kv_heads > 0 && head_dim > 0 &&
                    rotary_dim > 0 && (rotary_dim & 1) == 0 && rotary_dim <= 256 && rotary_dim <= head_dim &&
                    ring_cap >= 0 && (ring_cap == 0 || (ring_cap & (ring_cap - 1)) == 0))
                       ? prep_stream(stream, fused_qkv_bf16, bf, q_norm_w_bf16, bqn, k_norm_w_bf16, bkn,
                                     pos_dev, bpos, q_out_bf16, bq, k_cache_bf16, bk, v_cache_bf16, bv)
                       : nullptr;
  if (!s) return -1;
  DflashQkvPrepParams p{num_q_heads, num_kv_heads, head_dim, rotary_dim, ring_cap, norm_plus_one, rope_theta, eps};
  return run_tg(s->ensure_compute_encoder(), "dflash_qkv_prep_ring_bf16_k",
                sz3(num_q_heads + 2 * num_kv_heads, num_tokens), sz3(256), p,
                bf, bqn, bkn, bpos, bq, bk, bv);
}

int32_t loom_dev_spec_greedy_accept(void* stream, const int32_t* target_argmax_dev,
                                    const int32_t* verify_toks_dev, int32_t draft_k,
                                    int32_t start_pos, LoomSpecPipeState* out_pipe_state_dev) {
  BufferBinding ba{}, bv{}, bo{};
  MetalStream* s = (draft_k >= 0 && draft_k <= 7)
                       ? prep_stream(stream, target_argmax_dev, ba, verify_toks_dev, bv, out_pipe_state_dev, bo)
                       : nullptr;
  if (!s) return -1;
  SpecAcceptParams p{draft_k, start_pos};
  return run_tg(s->ensure_compute_encoder(), "spec_greedy_accept_k", sz3(1), sz3(1), p, ba, bv, bo);
}
int32_t loom_dev_split_gdn_conv1d_k4_pooled_bf16(
    void* stream, const void* fused_bf16, const void* conv_weight_bf16, void* conv_state_pool_bf16,
    const int32_t* state_in_slots, const int32_t* state_out_slots, const int32_t* cu_tokens,
    int32_t num_tokens, int32_t conv_dim, int32_t val_dim, int32_t num_v_heads, int32_t apply_silu,
    void* qkv_save_opt, void* qkv_conv_out_bf16, void* z_out_bf16, void* b_out_bf16, void* a_out_bf16) {
  if (num_tokens <= 0 || conv_dim <= 0 || val_dim <= 0 || num_v_heads <= 0) return -1;
  BufferBinding bf{}, bw{}, bp{}, bin{}, bout{}, bcu{}, bsv{}, bqc{}, bz{}, bb{}, ba{};
  MetalStream* s = prep_stream(stream, fused_bf16, bf, conv_weight_bf16, bw, conv_state_pool_bf16, bp,
                               state_in_slots, bin, state_out_slots, bout, cu_tokens, bcu,
                               qkv_conv_out_bf16, bqc, z_out_bf16, bz, b_out_bf16, bb, a_out_bf16, ba);
  if (!s || !resolve_opt(qkv_save_opt, bqc, bsv)) return -1;
  const int32_t total_cols = conv_dim + val_dim + 2 * num_v_heads;
  SplitGdnConv1dK4Params p{num_tokens, conv_dim, val_dim, num_v_heads, apply_silu, qkv_save_opt ? 1 : 0};
  return run_th(s->ensure_compute_encoder(), "split_gdn_conv1d_k4_pooled_bf16_k",
                sz3(total_cols), sz3(64), p, bf, bw, bp, bin, bout, bcu, bsv, bqc, bz, bb, ba);
}
int32_t loom_cuda_nvfp4_moe_router_topk_bf16(
    void* stream, const void* x_bf16, const float* router_logits_f32, const LoomNvfp4ExpertPtrs* experts_host,
    int32_t num_experts_total, int32_t norm_prob, int32_t* topk_ids_dev, float* topk_weights_dev,
    int32_t num_tokens, int32_t top_k, int32_t hidden_dim, int32_t inter_dim, void* out_bf16,
    const float** out_partial_dev_opt) {
  if (router_logits_f32 != nullptr) {
    if (loom_dev_moe_router_softmax_topk(stream, router_logits_f32, num_tokens, num_experts_total, top_k,
                                         norm_prob != 0, topk_ids_dev, topk_weights_dev) != 0) {
      return -1;
    }
    MetalStream* s = resolve_stream(stream);
    if (s && s->concurrent_mode) s->concurrent_barrier();
  }
  return dispatch_nvfp4_moe_topk_impl(stream, x_bf16, experts_host, num_experts_total, topk_ids_dev,
                                      topk_weights_dev, num_tokens, top_k, hidden_dim, inter_dim, 0,
                                      out_bf16, out_partial_dev_opt);
}

int32_t loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const float* partial_out_f32, const int32_t* topk_ids_dev, int32_t top_k,
    const void* shared_out_bf16, const void* shared_scalar_bf16, const void* raw_inj_bf16,
    int32_t inj_stride, const void* norm_weight_bf16, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_dim, float eps, void* inout_h_bf16, void* out_hn_bf16,
    void* out_fp8_u8, void* out_ue8m0_u8) {
  if (out_fp8_u8 != nullptr || out_ue8m0_u8 != nullptr) return -1; /* MXFP8 output is SM120-only */
  if (!partial_out_f32 || top_k <= 0 || num_tokens <= 0 || hc_count <= 0 || hidden_dim <= 0 ||
      (hidden_dim & 3) != 0 || inj_stride < hc_count) {
    return -1;
  }
  BufferBinding bp{}, bids{}, bsh{}, bsc{}, binj{}, bw{}, bres{}, bo{};
  MetalStream* s = prep_stream(stream, topk_ids_dev, bids, shared_out_bf16, bsh, shared_scalar_bf16, bsc,
                               raw_inj_bf16, binj, norm_weight_bf16, bw, inout_h_bf16, bres, out_hn_bf16, bo);
  if (!s) return -1;
  if (partial_out_f32 == reinterpret_cast<const float*>(&kMetalMoePartialSentinel)) {
    auto& ms = moe_scratch();
    std::lock_guard<std::mutex> lk(ms.mu);
    if (!ms.partial_out_buf) return -1;
    bp.buffer = ms.partial_out_buf;
    bp.offset = 0;
    bp.remaining = ms.partial_out_bytes;
  } else if (!MetalRuntime::instance().resolve_ptr(partial_out_f32, bp)) {
    return -1;
  }
  if ((bp.offset & 15u) != 0u ||
      ((bsh.offset | bw.offset | bres.offset | bo.offset) & 7u) != 0u) {
    return -1;
  }
  const int32_t tg = (hidden_dim <= 128) ? 32 : 256;
  HcPartialInjectRmsNormParams p{num_tokens, hc_count, hidden_dim, inj_stride, top_k, eps};
  return run_tg(s->ensure_compute_encoder(), "moe_partial_hc_inject_shared_rmsnorm_plus1_bf16_k",
                sz3(num_tokens * hc_count), sz3(tg), p, bp, bids, bsh, bsc, binj, bw, bres, bo);
}

}  // extern "C"

namespace {

int32_t metal_wrap_gqa_attn_staged_l2(void* stream, const LoomGqaStagedL2Desc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_staged_l2(
      stream, d->q_bf16, d->l2_k, d->l2_k_sf_opt, d->l2_v, d->l2_v_sf_opt,
      d->q_positions_dev, d->topk_indices_dev, d->topk_width, d->num_q_tokens,
      d->kv_len, d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale,
      d->fp8_kv, d->stage_k_l1, d->stage_k_sf_l1_opt, d->stage_v_l1,
      d->stage_v_sf_l1_opt, d->stage_remap_u32, d->stage_remap_cap,
      d->stage_uniq_groups, d->max_stage_groups, d->stage_meta_u32,
      d->stage_topk_i32, d->epoch_tag, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_paged_fp8(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_fp8(
      stream, d->q_bf16, d->k_pool, d->k_sf_pool, d->v_pool, d->v_sf_pool,
      d->req_page_table, d->req_slots, d->token_to_seq, d->q_positions_dev,
      d->topk_indices_opt, d->topk_width, d->sparse_budget, d->max_pages_per_seq,
      d->page_size, d->num_q_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_paged_bf16(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_bf16(
      stream, d->q_bf16, d->k_pool, d->v_pool, d->req_page_table, d->req_slots,
      d->token_to_seq, d->q_positions_dev, d->topk_indices_opt, d->topk_width,
      d->sparse_budget, d->max_pages_per_seq, d->page_size, d->num_q_tokens,
      d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_paged_fp8_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_fp8_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_paged_bf16_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_paged_bf16_shuttle(
      stream, d->q_bf16, d->shuttle, d->req_page_table, d->req_slots, d->token_to_seq,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->sparse_budget,
      d->max_pages_per_seq, d->num_q_tokens, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_paged_splitk_shuttle(void* stream, const LoomGqaPagedDesc* d) {
  if (!d) return -1;
  return d->fp8_kv ? metal_wrap_gqa_attn_paged_fp8_shuttle(stream, d)
                   : metal_wrap_gqa_attn_paged_bf16_shuttle(stream, d);
}

int32_t metal_wrap_gather_kv_pages_to_contiguous_shuttle(void* stream, const LoomKvShuttleGatherDesc* d) {
  if (!d) return -1;
  return loom_dev_gather_kv_pages_to_contiguous_shuttle(
      stream, d->shuttle, d->idx_k_grp_pool_bf16, d->idx_k_raw_pool_bf16,
      d->req_page_table_dev, d->req_slot, d->max_pages_per_seq, d->num_tokens,
      d->num_kv_heads, d->head_dim, d->idx_head_dim, d->idx_compress_ratio,
      d->fp8_kv, d->dst_k, d->dst_k_sf, d->dst_v, d->dst_v_sf, d->dst_idx_k_raw,
      d->dst_idx_k_grp);
}

int32_t metal_wrap_gqa_attn_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->topk_indices_opt,
      d->topk_width, d->num_q_tokens, d->kv_len, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_fp8(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_fp8(
      stream, d->q_bf16, d->k_cache, d->k_sf_cache, d->v_cache, d->v_sf_cache,
      d->q_positions_dev, d->topk_indices_opt, d->topk_width, d->num_q_tokens,
      d->kv_len, d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale,
      d->out_bf16);
}

int32_t metal_wrap_gqa_attn_dflash_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->swa_window, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_dflash_ring_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_ring_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->kv_ring_cap, d->swa_window, d->num_q_heads, d->num_kv_heads,
      d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_gqa_attn_dflash_ring_ex_bf16(void* stream, const LoomGqaAttnDesc* d) {
  if (!d) return -1;
  return loom_dev_gqa_attn_dflash_ring_ex_bf16(
      stream, d->q_bf16, d->k_cache, d->v_cache, d->q_positions_dev, d->num_q_tokens,
      d->kv_len, d->kv_ring_cap, d->swa_window, d->is_causal, d->num_q_heads,
      d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
}

int32_t metal_wrap_qsa_qkv_prep_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_qkv_prep_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->slot_map_opt, d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim,
      d->rotary_dim, d->idx_q_dim, d->idx_d, d->rope_theta, d->eps, d->q_out_bf16,
      d->gate_out_bf16, d->k_out_bf16, d->v_out_bf16, d->idx_qk_out_opt,
      d->idx_k_raw_dst_opt);
}

int32_t metal_wrap_dflash_qkvg_prep_ring_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_dflash_qkvg_prep_ring_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
      d->ring_cap, d->rope_theta, d->eps, d->q_out_bf16, d->gate_out_bf16,
      d->k_out_bf16, d->v_out_bf16);
}

int32_t metal_wrap_dflash_qkv_prep_ring_bf16(void* stream, const LoomQkvPrepDesc* d) {
  if (!d) return -1;
  return loom_dev_dflash_qkv_prep_ring_bf16(
      stream, d->fused_bf16, d->q_norm_w_bf16, d->k_norm_w_bf16, d->pos_dev,
      d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
      d->ring_cap, d->norm_plus_one, d->rope_theta, d->eps, d->q_out_bf16,
      d->k_out_bf16, d->v_out_bf16);
}

int32_t metal_wrap_qsa_compress_groups_paged_bf16(void* stream, const LoomQsaCompressPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_compress_groups_paged_bf16(
      stream, d->idx_k_raw_pool, d->k_norm_w_bf16, d->req_page_table, d->req_slots,
      d->token_to_seq, d->positions_dev, d->g0, d->num_groups_or_tokens,
      d->max_pages_per_seq, d->page_size, d->compress_ratio, d->head_dim,
      d->rotary_dim, d->rope_theta, d->rope_pos_offset, d->eps, d->idx_k_grp_pool);
}

int32_t metal_wrap_qsa_indexer_score_topk_paged(void* stream, const LoomQsaIndexerPagedDesc* d) {
  if (!d) return -1;
  return loom_dev_qsa_indexer_score_topk_paged(
      stream, d->q_idx_bf16, d->k_grp_pool_bf16, d->req_page_table, d->req_slots,
      d->token_to_seq, d->q_positions_dev, d->max_pages_per_seq, d->page_size,
      d->num_q_tokens, d->max_groups_cap, d->index_n_heads, d->index_head_dim,
      d->compress_ratio, d->token_budget, d->keys_scratch_dev, d->out_topk_indices);
}

int32_t metal_wrap_split_gdn_conv1d_k4_pooled_bf16(void* stream, const LoomSplitGdnConvDesc* d) {
  if (!d) return -1;
  return loom_dev_split_gdn_conv1d_k4_pooled_bf16(
      stream, d->fused_bf16, d->conv_weight_bf16, d->conv_state_bf16,
      d->state_in_slots, d->state_out_slots, d->cu_tokens, d->num_tokens,
      d->conv_dim, d->val_dim, d->num_v_heads, d->apply_silu, d->qkv_save_opt,
      d->qkv_conv_out_bf16, d->z_out_bf16, d->b_out_bf16, d->a_out_bf16);
}

int32_t metal_wrap_gated_delta_rule_batched_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_batched_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_f32, d->state_in_slots, d->state_out_slots, d->cu_tokens,
      d->num_tokens_or_seqs, d->num_k_heads, d->num_v_heads, d->head_k_dim,
      d->head_v_dim, d->eps, d->out_bf16);
}

int32_t metal_wrap_gated_delta_rule_out_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_out_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_in_f32, d->state_f32, d->num_tokens_or_seqs, d->num_k_heads,
      d->num_v_heads, d->head_k_dim, d->head_v_dim, d->eps, d->out_bf16);
}

int32_t metal_wrap_gated_delta_rule_bf16(void* stream, const LoomGatedDeltaRuleDesc* d) {
  if (!d) return -1;
  return loom_dev_gated_delta_rule_bf16(
      stream, d->mixed_qkv_bf16, d->a_bf16, d->b_bf16, d->a_log_bf16, d->dt_bias_bf16,
      d->state_f32, d->num_tokens_or_seqs, d->num_k_heads, d->num_v_heads,
      d->head_k_dim, d->head_v_dim, d->eps, d->out_bf16);
}

int32_t metal_wrap_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
    void* stream, const LoomMoePartialHcInjectDesc* d) {
  if (!d) return -1;
  return loom_cuda_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16(
      stream, d->partial_out_f32, d->topk_ids_dev, d->top_k, d->shared_out_bf16,
      d->shared_scalar_bf16, d->raw_inj_bf16, d->inj_stride, d->norm_weight_bf16,
      d->num_tokens, d->hc_count, d->hidden_dim, d->eps, d->inout_h_bf16,
      d->out_hn_bf16, d->out_fp8_u8, d->out_ue8m0_u8);
}

int32_t metal_qwen4_vit_add_pos_embed_bf16(void* stream, void* inout_patches_bf16,
                                           const void* pos_embed_table_bf16,
                                           int32_t num_grid_per_side, int32_t grid_h,
                                           int32_t grid_w, int32_t merge_size,
                                           int32_t hidden_dim) {
  const int64_t num_rows = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  BufferBinding bio{}, bpos{};
  MetalStream* s = (num_grid_per_side > 0 && grid_h > 0 && grid_w > 0 && merge_size > 0 &&
                    (grid_h % merge_size) == 0 && (grid_w % merge_size) == 0 && hidden_dim > 0 &&
                    num_rows <= static_cast<int64_t>(INT32_MAX))
                       ? prep_stream(stream, inout_patches_bf16, bio, pos_embed_table_bf16, bpos)
                       : nullptr;
  if (!s) return -1;
  Qwen4VitPosEmbedParams p{num_grid_per_side, grid_h, grid_w, merge_size, hidden_dim};
  return run_tg(s->ensure_compute_encoder(), "qwen4_vit_add_pos_embed_bf16_k",
                sz3(num_rows), sz3(256), p, bio, bpos);
}

int32_t metal_qwen4_vit_layernorm_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                       const void* bias_bf16, int32_t rows, int32_t dim,
                                       float eps, void* out_bf16) {
  if (rows < 0 || dim <= 0 || !std::isfinite(eps) || !(eps > 0.0f)) return -1;
  if (rows == 0) return 0;
  BufferBinding bx{}, bw{}, bb{}, bo{};
  MetalStream* s = prep_stream(stream, x_bf16, bx, weight_bf16, bw, out_bf16, bo);
  if (!s || !resolve_opt(bias_bf16, bw, bb)) return -1;
  Qwen4VitLayerNormParams p{rows, dim, bias_bf16 ? 1 : 0, eps};
  return run_tg(s->ensure_compute_encoder(), "qwen4_vit_layernorm_bf16_k",
                sz3(rows), sz3(256), p, bx, bw, bb, bo);
}

int32_t metal_qwen4_vit_gelu_bf16(void* stream, void* inout_bf16, int64_t num_elems,
                                  int32_t approx_tanh) {
  if (num_elems < 0) return -1;
  if (num_elems == 0) return 0;
  BufferBinding bx{};
  MetalStream* s = prep_stream(stream, inout_bf16, bx);
  if (!s) return -1;
  Qwen4VitGeluParams p{num_elems, approx_tanh, 0};
  return run_1d(s->ensure_compute_encoder(), "qwen4_vit_gelu_bf16_k",
                std::min<int64_t>(num_elems, 4194304LL), 256u, p, bx);
}

int32_t metal_qwen4_vit_qkv_split_rope2d_bf16(void* stream, const void* qkv_bf16,
                                              const float* cos_f32, const float* sin_f32,
                                              int32_t seq_len, int32_t num_heads, int32_t head_dim,
                                              void* q_out_bf16, void* k_out_bf16,
                                              void* v_out_bf16) {
  if (seq_len < 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return -1;
  if (seq_len == 0) return 0;
  BufferBinding bqkv{}, bcos{}, bsin{}, bq{}, bk{}, bv{};
  MetalStream* s = prep_stream(stream, qkv_bf16, bqkv, cos_f32, bcos, sin_f32, bsin,
                               q_out_bf16, bq, k_out_bf16, bk, v_out_bf16, bv);
  if (!s) return -1;
  const int64_t total = static_cast<int64_t>(seq_len) * num_heads * (head_dim >> 1);
  Qwen4VitQkvSplitRopeParams p{seq_len, num_heads, head_dim};
  return run_1d(s->ensure_compute_encoder(), "qwen4_vit_qkv_split_rope2d_bf16_k",
                std::min<int64_t>(total, 4194304LL), 256u, p, bqkv, bcos, bsin, bq, bk, bv);
}

int32_t metal_qwen4_vit_bidirectional_attn_bf16(void* stream, const void* q_bf16,
                                                const void* k_bf16, const void* v_bf16,
                                                int32_t seq_len, int32_t num_heads,
                                                int32_t head_dim, float scale, void* out_bf16) {
  if (seq_len < 0 || num_heads <= 0 || num_heads > 65535 || head_dim <= 0 || head_dim > 256 ||
      !std::isfinite(scale)) {
    return -1;
  }
  if (seq_len == 0) return 0;
  BufferBinding bq{}, bk{}, bv{}, bo{};
  MetalStream* s = prep_stream(stream, q_bf16, bq, k_bf16, bk, v_bf16, bv, out_bf16, bo);
  if (!s) return -1;
  if (head_dim <= 128) {
    const int32_t smem_stride = ((head_dim + 7) / 8) * 8;
    Qwen4VitAttnParams p{seq_len, num_heads, head_dim, smem_stride, scale};
    return run_tg(s->ensure_compute_encoder(), "qwen4_vit_bidirectional_attn_bf16_k",
                  sz3((seq_len + 7) / 8, num_heads), sz3(256), p, bq, bk, bv, bo);
  }
  Qwen4VitAttnParams p{seq_len, num_heads, head_dim, head_dim, scale};
  return run_tg(s->ensure_compute_encoder(), "qwen4_vit_bidirectional_attn_generic_bf16_k",
                sz3(seq_len, num_heads), sz3(256), p, bq, bk, bv, bo);
}

int32_t metal_qwen4_rope_neox_partial_mrope_bf16(void* stream, void* x_bf16,
                                                 const int32_t* mrope_pos3_dev,
                                                 int32_t num_tokens, int32_t num_heads,
                                                 int32_t head_dim, int32_t rotary_dim,
                                                 int32_t mrope_s1, int32_t mrope_s2,
                                                 float rope_theta) {
  if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
      (rotary_dim & 1) != 0 || rotary_dim > head_dim || mrope_s1 < 0 || mrope_s2 < 0) {
    return -1;
  }
  if (num_tokens == 0) return 0;
  BufferBinding bx{}, bpos{};
  MetalStream* s = prep_stream(stream, x_bf16, bx, mrope_pos3_dev, bpos);
  if (!s) return -1;
  const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * (rotary_dim >> 1);
  Qwen4RopeMropeParams p{num_tokens, num_heads, head_dim, rotary_dim, mrope_s1, mrope_s2, rope_theta};
  return run_1d(s->ensure_compute_encoder(), "qwen4_rope_neox_partial_mrope_bf16_k",
                total, 256u, p, bx, bpos);
}

int32_t metal_qwen4_qsa_qkv_prep_mrope_bf16(void* stream, const LoomQkvPrepMropeDesc* d) {
  if (!d || d->num_tokens < 0 || d->num_tokens > 65535 || d->num_q_heads <= 0 || d->num_kv_heads <= 0 ||
      d->head_dim <= 0 || d->rotary_dim <= 0 || (d->rotary_dim & 1) != 0 || d->rotary_dim > 256 ||
      d->rotary_dim > d->head_dim || d->mrope_s1 < 0 || d->mrope_s2 < 0 || d->idx_q_dim < 0 || d->idx_d < 0) {
    return -1;
  }
  const uint64_t idx_qk_dim64 = static_cast<uint64_t>(d->idx_q_dim) + static_cast<uint64_t>(d->idx_d);
  const uint64_t qg_dim64 =
      2ULL * static_cast<uint64_t>(d->num_q_heads) * static_cast<uint64_t>(d->head_dim);
  const uint64_t kv2_dim64 =
      2ULL * static_cast<uint64_t>(d->num_kv_heads) * static_cast<uint64_t>(d->head_dim);
  if (idx_qk_dim64 > static_cast<uint64_t>(INT32_MAX) ||
      qg_dim64 > static_cast<uint64_t>(INT32_MAX) ||
      kv2_dim64 > static_cast<uint64_t>(INT32_MAX) ||
      qg_dim64 + kv2_dim64 + idx_qk_dim64 > static_cast<uint64_t>(INT32_MAX)) {
    return -1;
  }
  const uint64_t idx_tgs64 = (d->idx_qk_out_opt || (d->idx_k_raw_dst_opt && d->slot_map_opt))
                                 ? ((idx_qk_dim64 + 255ULL) / 256ULL)
                                 : 0ULL;
  const uint64_t grid_x64 = static_cast<uint64_t>(d->num_q_heads) +
                            2ULL * static_cast<uint64_t>(d->num_kv_heads) + idx_tgs64;
  if (grid_x64 == 0 || grid_x64 > static_cast<uint64_t>(INT32_MAX)) {
    return -1;
  }
  if (d->num_tokens == 0) return 0;
  BufferBinding bf{}, bqn{}, bkn{}, bpos{}, bsm{}, bq{}, bg{}, bk{}, bv{}, biq{}, bir{};
  MetalStream* s = prep_stream(stream, d->fused_bf16, bf, d->q_norm_w_bf16, bqn,
                               d->k_norm_w_bf16, bkn, d->mrope_pos3_dev, bpos,
                               d->q_out_bf16, bq, d->gate_out_bf16, bg,
                               d->k_out_bf16, bk, d->v_out_bf16, bv);
  if (!s || !resolve_opt(d->slot_map_opt, bpos, bsm) ||
      !resolve_opt(d->idx_qk_out_opt, bv, biq) ||
      !resolve_opt(d->idx_k_raw_dst_opt, bv, bir)) {
    return -1;
  }
  QsaQkvPrepMropeParams p{d->num_q_heads, d->num_kv_heads, d->head_dim, d->rotary_dim,
                          d->mrope_s1, d->mrope_s2, d->idx_q_dim, d->idx_d,
                          d->rope_theta, d->eps, d->slot_map_opt ? 1 : 0,
                          d->idx_qk_out_opt ? 1 : 0, d->idx_k_raw_dst_opt ? 1 : 0};
  return run_tg(s->ensure_compute_encoder(), "qwen4_qsa_qkv_prep_mrope_bf16_k",
                sz3(grid_x64, d->num_tokens), sz3(256), p,
                bf, bqn, bkn, bpos, bsm, bq, bg, bk, bv, biq, bir);
}

int32_t metal_qwen4_qsa_compress_groups_mrope_bf16(
    void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
    const int32_t* grp_mrope_pos3_dev, int32_t g0, int32_t num_new_groups,
    int32_t compress_ratio, int32_t head_dim, int32_t rotary_dim,
    int32_t mrope_s1, int32_t mrope_s2, float rope_theta, float eps,
    int32_t raw_ring_cap, void* idx_k_grp_bf16) {
  if (g0 < 0 || num_new_groups < 0 || compress_ratio <= 0 || head_dim <= 0 || head_dim > 256 ||
      rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim ||
      mrope_s1 < 0 || mrope_s2 < 0 || raw_ring_cap < 0 ||
      (raw_ring_cap > 0 && (raw_ring_cap % compress_ratio) != 0)) {
    return -1;
  }
  const int64_t g_end = static_cast<int64_t>(g0) + static_cast<int64_t>(num_new_groups);
  if (g_end > static_cast<int64_t>(INT32_MAX) ||
      g_end * static_cast<int64_t>(compress_ratio) > static_cast<int64_t>(INT32_MAX)) {
    return -1;
  }
  if (num_new_groups == 0) return 0;
  BufferBinding br{}, bw{}, bpos{}, bg{};
  MetalStream* s = prep_stream(stream, idx_k_raw_bf16, br, k_norm_w_bf16, bw,
                               grp_mrope_pos3_dev, bpos, idx_k_grp_bf16, bg);
  if (!s) return -1;
  QsaCompressMropeParams p{g0, num_new_groups, compress_ratio, head_dim, rotary_dim,
                           mrope_s1, mrope_s2, raw_ring_cap, rope_theta, eps};
  return run_tg(s->ensure_compute_encoder(), "qwen4_qsa_compress_groups_mrope_bf16_k",
                sz3(num_new_groups), sz3(((head_dim + 31) / 32) * 32), p, br, bw, bpos, bg);
}

int32_t metal_qwen4_qsa_compress_groups_paged_mrope_bf16(
    void* stream, const LoomQsaCompressPagedMropeDesc* d) {
  if (!d || d->g0 < 0 || d->num_groups < 0 || d->page_size <= 0 || d->compress_ratio <= 0 ||
      (d->page_size % d->compress_ratio) != 0 || d->max_pages_per_seq <= 0 ||
      d->head_dim <= 0 || d->head_dim > 256 || d->rotary_dim <= 0 ||
      (d->rotary_dim & 1) != 0 || d->rotary_dim > d->head_dim ||
      d->mrope_s1 < 0 || d->mrope_s2 < 0) {
    return -1;
  }
  const int64_t max_groups =
      static_cast<int64_t>(d->max_pages_per_seq) * static_cast<int64_t>(d->page_size / d->compress_ratio);
  const int64_t g_end = static_cast<int64_t>(d->g0) + static_cast<int64_t>(d->num_groups);
  if (g_end > max_groups || g_end > static_cast<int64_t>(INT32_MAX)) {
    return -1;
  }
  if (d->num_groups == 0) return 0;
  BufferBinding br{}, bw{}, bpt{}, brs{}, bpos{}, bg{};
  MetalStream* s = prep_stream(stream, d->idx_k_raw_pool, br, d->k_norm_w_bf16, bw,
                               d->req_page_table, bpt, d->req_slots, brs,
                               d->grp_mrope_pos3_dev, bpos, d->idx_k_grp_pool, bg);
  if (!s) return -1;
  QsaCompressPagedMropeParams p{d->g0, d->num_groups, d->max_pages_per_seq, d->page_size,
                                d->compress_ratio, d->head_dim, d->rotary_dim,
                                d->mrope_s1, d->mrope_s2, d->rope_theta, d->eps};
  return run_tg(s->ensure_compute_encoder(), "qwen4_qsa_compress_groups_paged_mrope_bf16_k",
                sz3(d->num_groups), sz3(((d->head_dim + 31) / 32) * 32), p,
                br, bw, bpt, brs, bpos, bg);
}

const LoomExtQwen4Ops kMetalQwen4Ops = {
    .struct_size = sizeof(LoomExtQwen4Ops),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .rmsnorm_plus1_bf16 = loom_dev_rmsnorm_plus1_bf16,
    .rmsnorm_gated_bf16 = loom_dev_rmsnorm_gated_bf16,
    .hc_up_mix_bf16 = loom_dev_hc_up_mix_bf16,
    .hc_inject_bf16 = loom_dev_hc_inject_bf16,
    .causal_conv1d_bf16 = loom_dev_causal_conv1d_bf16,
    .split_q_gate_bf16 = loom_dev_split_q_gate_bf16,
    .rope_neox_partial_bf16 = loom_dev_rope_neox_partial_bf16,
    .qsa_indexer_score_topk = loom_dev_qsa_indexer_score_topk,
    .qsa_indexer_score_topk_global = loom_dev_qsa_indexer_score_topk_global,
    .qsa_indexer_gemm_topk_global = loom_dev_qsa_indexer_gemm_topk_global,
    .qsa_indexer_relu_sum_global = loom_dev_qsa_indexer_relu_sum_global,
    .qsa_indexer_radix_select_global = loom_dev_qsa_indexer_radix_select_global,
    .moe_router_softmax_topk = loom_dev_moe_router_softmax_topk,
    .ple_dequant_fp8_bf16 = loom_dev_ple_dequant_fp8_bf16,
    .ple_gate_bf16 = loom_dev_ple_gate_bf16,
    .shared_gate_add_bf16 = loom_dev_shared_gate_add_bf16,
    .hc_inject_shared_strided_bf16 = loom_dev_hc_inject_shared_strided_bf16,
    .nvfp4_moe_topk_bf16 = loom_dev_nvfp4_moe_topk_bf16,
    .bf16_moe_topk_bf16 = loom_dev_bf16_moe_topk_bf16,
    .nvfp4_linear_bf16 = loom_dev_nvfp4_linear_bf16,
    .nvfp4_linear_f32out = loom_dev_nvfp4_linear_f32out,
    .fp8_g32_linear_bf16 = loom_dev_fp8_g32_linear_bf16,
    .fp8_g32_linear_f32out = loom_dev_fp8_g32_linear_f32out,
    .hc_up_mix_fp8_bf16 = loom_dev_hc_up_mix_fp8_bf16,
    .nvfp4_moe_topk_split_bf16 = loom_dev_nvfp4_moe_topk_split_bf16,
    .fp8_moe_topk_bf16 = loom_dev_fp8_moe_topk_bf16,
    .fp8_moe_topk_split_bf16 = loom_dev_fp8_moe_topk_split_bf16,
    .dflash_grouped_conv_bf16 = loom_dev_dflash_grouped_conv_bf16,
    .dflash_grouped_conv_add_bf16 = loom_dev_dflash_grouped_conv_add_bf16,
    .clamp_bf16 = loom_dev_clamp_bf16,
    .scatter_rows_ring_bf16 = loom_dev_scatter_rows_ring_bf16,
    .split_gdn_in_bf16 = loom_dev_split_gdn_in_bf16,
    .split_qsa_in_bf16 = loom_dev_split_qsa_in_bf16,
    .shared_swiglu_split_bf16 = loom_dev_shared_swiglu_split_bf16,
    .hc_inject_strided_bf16 = loom_dev_hc_inject_strided_bf16,
    .quantize_scatter_kv_fp8 = loom_dev_quantize_scatter_kv_fp8,
    .qsa_compress_groups_bf16 = loom_dev_qsa_compress_groups_bf16,
    .qsa_compress_tail_groups_bf16 = loom_dev_qsa_compress_tail_groups_bf16,
    .qsa_compress_groups_ring_bf16 = loom_dev_qsa_compress_groups_ring_bf16,
    .qsa_compress_tail_groups_ring_bf16 = loom_dev_qsa_compress_tail_groups_ring_bf16,
    .causal_conv1d_batched_bf16 = loom_dev_causal_conv1d_batched_bf16,
    .quantize_scatter_kv_fp8_shuttle = loom_dev_quantize_scatter_kv_fp8_shuttle,
    .scatter_kv_bf16_shuttle = loom_dev_scatter_kv_bf16_shuttle,
    .hc_inject_rmsnorm_plus1_mxfp8_bf16 = loom_dev_hc_inject_rmsnorm_plus1_mxfp8_bf16,
    .hc_inject_shared_rmsnorm_plus1_mxfp8_bf16 = loom_dev_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16,
    .swiglu_split_bf16 = loom_dev_swiglu_split_bf16,
    .nvfp4_moe_router_topk_bf16 = loom_cuda_nvfp4_moe_router_topk_bf16,
    .spec_greedy_accept = loom_dev_spec_greedy_accept,
    .gqa_attn_staged_l2 = metal_wrap_gqa_attn_staged_l2,
    .gqa_attn_paged_fp8 = metal_wrap_gqa_attn_paged_fp8,
    .gqa_attn_paged_bf16 = metal_wrap_gqa_attn_paged_bf16,
    .gqa_attn_paged_fp8_shuttle = metal_wrap_gqa_attn_paged_fp8_shuttle,
    .gqa_attn_paged_bf16_shuttle = metal_wrap_gqa_attn_paged_bf16_shuttle,
    .gqa_attn_paged_splitk_shuttle = metal_wrap_gqa_attn_paged_splitk_shuttle,
    .gqa_attn_paged_mixed_splitk_shuttle = metal_wrap_gqa_attn_paged_splitk_shuttle,
    .gather_kv_pages_to_contiguous_shuttle = metal_wrap_gather_kv_pages_to_contiguous_shuttle,
    .gqa_attn_bf16 = metal_wrap_gqa_attn_bf16,
    .gqa_attn_fp8 = metal_wrap_gqa_attn_fp8,
    .gqa_attn_dflash_bf16 = metal_wrap_gqa_attn_dflash_bf16,
    .gqa_attn_dflash_ring_bf16 = metal_wrap_gqa_attn_dflash_ring_bf16,
    .gqa_attn_dflash_ring_ex_bf16 = metal_wrap_gqa_attn_dflash_ring_ex_bf16,
    .gqa_attn_dflash_ring_tc_splitk_bf16 = metal_wrap_gqa_attn_dflash_ring_bf16,
    .qsa_qkv_prep_bf16 = metal_wrap_qsa_qkv_prep_bf16,
    .dflash_qkvg_prep_ring_bf16 = metal_wrap_dflash_qkvg_prep_ring_bf16,
    .dflash_qkv_prep_ring_bf16 = metal_wrap_dflash_qkv_prep_ring_bf16,
    .qsa_compress_groups_paged_bf16 = metal_wrap_qsa_compress_groups_paged_bf16,
    .qsa_indexer_score_topk_paged = metal_wrap_qsa_indexer_score_topk_paged,
    .split_gdn_conv1d_k4_pooled_bf16 = metal_wrap_split_gdn_conv1d_k4_pooled_bf16,
    .gated_delta_rule_batched_bf16 = metal_wrap_gated_delta_rule_batched_bf16,
    .gated_delta_rule_out_bf16 = metal_wrap_gated_delta_rule_out_bf16,
    .gated_delta_rule_bf16 = metal_wrap_gated_delta_rule_bf16,
    .moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16 = metal_wrap_moe_partial_hc_inject_shared_rmsnorm_plus1_mxfp8_bf16,
    .gemm_bf16_grid_splitk16_partial = nullptr,
    .gemm_fp8_w8a16_bf16 = nullptr,
    .gemm_fp8_w8a16_f32out = nullptr,
    .gemm_mxfp8_decode_bf16 = nullptr,
    .gemm_mxfp8_decode_grid_splitk16_partial = nullptr,
    .nvfp4_gemv_f32out = nullptr,
    .quantize_bf16_to_mxfp8 = nullptr,
    .quantize_bf16_to_nvfp4_weights_swizzled = nullptr,
    .multilayer_gdn_rollback_bf16 = nullptr,
    .sigmoid_gate_mul_mxfp8 = nullptr,
    .fp8_moe_topk_devptrs_bf16 = nullptr,
    .hc_up_mix_bf16_splitk16 = nullptr,
    .hc_up_mix_fp8_splitk16_bf16 = nullptr,
    .hc_up_mix_fp8_splitk16_prequant_bf16 = nullptr,
    .nvfp4_moe_topk_devptrs_bf16 = nullptr,
    .rmsnorm_gated_mxfp8_bf16 = nullptr,
    .rmsnorm_plus1_mxfp8_bf16 = nullptr,
    .shared_swiglu_mxfp8 = nullptr,
    .swiglu_split_mxfp8 = nullptr,
    .split_gdn_conv1d_k4_bf16 = nullptr,
    .hc_up_mix_fp8_splitk16_prequant_mxfp8_bf16 = nullptr,
    .vit_add_pos_embed_qwen4_bf16 = metal_qwen4_vit_add_pos_embed_bf16,
    .vit_layernorm_bf16 = metal_qwen4_vit_layernorm_bf16,
    .vit_gelu_bf16 = metal_qwen4_vit_gelu_bf16,
    .vit_qkv_split_rope2d_bf16 = metal_qwen4_vit_qkv_split_rope2d_bf16,
    .vit_bidirectional_attn_bf16 = metal_qwen4_vit_bidirectional_attn_bf16,
    .rope_neox_partial_mrope_bf16 = metal_qwen4_rope_neox_partial_mrope_bf16,
    .qsa_qkv_prep_mrope_bf16 = metal_qwen4_qsa_qkv_prep_mrope_bf16,
    .qsa_compress_groups_mrope_bf16 = metal_qwen4_qsa_compress_groups_mrope_bf16,
    .qsa_compress_groups_paged_mrope_bf16 = metal_qwen4_qsa_compress_groups_paged_mrope_bf16,
};

int32_t metal_muse_nvfp4_embed_lookup_bf16(
    void* stream,
    const void* embed_nvfp4,
    const void* embed_sf_linear,
    float embed_scale2,
    const int32_t* token_ids_dev,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t hidden_dim,
    int32_t apply_rmsnorm,
    float eps,
    void* out_bf16,
    void* out_raw_bf16_opt) {
  if (!embed_nvfp4 || !embed_sf_linear || !token_ids_dev || !out_bf16 ||
      num_tokens <= 0 || vocab_size <= 0 || hidden_dim <= 0 || (hidden_dim & 15) != 0) {
    return -1;
  }
  BufferBinding bw{}, bsf{}, btok{}, bout{}, braw{};
  const void* raw_bind = out_raw_bf16_opt ? out_raw_bf16_opt : out_bf16;
  MetalStream* s = prep_stream(stream, embed_nvfp4, bw, embed_sf_linear, bsf,
                               token_ids_dev, btok, out_bf16, bout, raw_bind, braw);
  if (!s) return -1;
  if (((bw.offset | bout.offset | braw.offset) & 7u) != 0u || (btok.offset & 3u) != 0u) {
    return -1;
  }
  MuseEmbedParams p{num_tokens, vocab_size, hidden_dim, apply_rmsnorm ? 1 : 0,
                    out_raw_bf16_opt ? 1 : 0, embed_scale2, eps};
  return run_tg(s->ensure_compute_encoder(), "muse_nvfp4_embed_lookup_bf16_k",
                MTLSizeMake(static_cast<NSUInteger>(num_tokens), 1, 1),
                MTLSizeMake(256, 1, 1), p, bw, bsf, btok, bout, braw);
}

int32_t metal_muse_qkvg_prep_bf16(void* stream, const LoomMuseQkvgPrepDesc* d) {
  if (!d || !d->fused_qkvg_bf16 || !d->pos_dev || !d->q_out_bf16 ||
      !d->gate_out_bf16 || !d->k_cache_bf16 || !d->v_cache_bf16 ||
      d->num_tokens <= 0 || d->num_q_heads <= 0 || d->num_kv_heads <= 0 ||
      d->head_dim != 128 || d->ring_cap < 0) {
    return -1;
  }
  BufferBinding bf{}, bpos{}, bq{}, bg{}, bk{}, bv{};
  MetalStream* s = prep_stream(stream, d->fused_qkvg_bf16, bf, d->pos_dev, bpos,
                               d->q_out_bf16, bq, d->gate_out_bf16, bg,
                               d->k_cache_bf16, bk, d->v_cache_bf16, bv);
  if (!s) return -1;
  if (((bf.offset | bq.offset | bg.offset | bk.offset | bv.offset) & 7u) != 0u ||
      (bpos.offset & 3u) != 0u) {
    return -1;
  }
  const int32_t total_units = 2 * d->num_q_heads + 2 * d->num_kv_heads;
  MuseQkvgPrepParams p{d->num_tokens, d->num_q_heads, d->num_kv_heads, d->head_dim,
                       d->ring_cap, d->rope_theta, d->qk_scale_factor, d->eps};
  return run_tg(s->ensure_compute_encoder(), "muse_qkvg_prep_d128_bf16_k",
                MTLSizeMake(static_cast<NSUInteger>((total_units + 3) / 4),
                            static_cast<NSUInteger>(d->num_tokens), 1),
                MTLSizeMake(128, 1, 1), p, bf, bpos, bq, bg, bk, bv);
}

int32_t metal_muse_rmsnorm_plus1_add_bf16(
    void* stream,
    const void* x_bf16,
    const void* weight_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    void* inout_res_bf16) {
  if (!x_bf16 || !weight_bf16 || !inout_res_bf16 || rows <= 0 || dim <= 0) return -1;
  BufferBinding bx{}, bw{}, br{};
  MetalStream* s = prep_stream(stream, x_bf16, bx, weight_bf16, bw, inout_res_bf16, br);
  if (!s || ((bx.offset | bw.offset | br.offset) & 1u) != 0u) return -1;
  const int32_t use_vec4 = (((dim & 3) == 0) && (((bx.offset | bw.offset | br.offset) & 7u) == 0u)) ? 1 : 0;
  MuseRmsNormAddParams p{rows, dim, use_vec4, eps};
  return run_tg(s->ensure_compute_encoder(), "muse_rmsnorm_plus1_add_bf16_k",
                MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                MTLSizeMake(256, 1, 1), p, bx, bw, br);
}

int32_t metal_muse_logit_scale_softcap_f32(
    void* stream,
    float* inout_logits_f32,
    int32_t rows,
    int32_t vocab_size,
    float output_multiplier,
    float softcap) {
  if (!inout_logits_f32 || rows <= 0 || vocab_size <= 0) return -1;
  BufferBinding bl{};
  MetalStream* s = prep_stream(stream, inout_logits_f32, bl);
  if (!s || (bl.offset & 3u) != 0u) return -1;
  const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(vocab_size);
  MuseLogitSoftcapParams p{total, output_multiplier, softcap};
  return run_1d(s->ensure_compute_encoder(), "muse_logit_scale_softcap_f32_k",
                total, 256u, p, bl);
}

int32_t metal_muse_rmsnorm_plus1_add_prenorm_bf16(
    void* stream,
    const void* x_bf16,
    const void* post_weight_bf16,
    float post_eps,
    void* inout_res_bf16,
    const void* pre_weight_bf16,
    float pre_eps,
    int32_t rows,
    int32_t dim,
    void* out_prenorm_bf16) {
  if (!x_bf16 || !post_weight_bf16 || !inout_res_bf16 || !pre_weight_bf16 || !out_prenorm_bf16 ||
      rows <= 0 || dim <= 0) {
    return -1;
  }
  BufferBinding bx{}, bpw{}, br{}, bnw{}, bo{};
  MetalStream* s = prep_stream(stream, x_bf16, bx, post_weight_bf16, bpw,
                               inout_res_bf16, br, pre_weight_bf16, bnw, out_prenorm_bf16, bo);
  if (!s || ((bx.offset | bpw.offset | br.offset | bnw.offset | bo.offset) & 1u) != 0u) return -1;
  const int32_t use_vec4 =
      (((dim & 3) == 0) && (((bx.offset | bpw.offset | br.offset | bnw.offset | bo.offset) & 7u) == 0u)) ? 1 : 0;
  MuseRmsNormAddPrenormParams p{rows, dim, use_vec4, post_eps, pre_eps};
  return run_tg(s->ensure_compute_encoder(), "muse_rmsnorm_plus1_add_prenorm_bf16_k",
                MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                MTLSizeMake(256, 1, 1), p, bx, bpw, br, bnw, bo);
}

int32_t metal_muse_gqa_attn_d128_splitk_bf16(void* stream, const LoomMuseGqaAttnDesc* d) {
  if (!d || !d->q_bf16 || !d->k_cache_bf16 || !d->v_cache_bf16 ||
      !d->q_positions_dev || !d->out_bf16 ||
      d->num_q_tokens <= 0 || d->kv_ring_cap < 0 ||
      d->num_q_heads <= 0 || d->num_kv_heads <= 0 || d->head_dim <= 0) {
    return -1;
  }
  auto& rt = MetalRuntime::instance();
  const bool div_gqa = (d->num_q_heads % d->num_kv_heads) == 0;
  const int32_t gqa = div_gqa ? (d->num_q_heads / d->num_kv_heads) : 0;
  int32_t sk = (d->split_k > 1 && d->split_workspace_f32 != nullptr) ? d->split_k : 1;
  const bool sk_pow2 = (sk >= 1) && ((sk & (sk - 1)) == 0);
  const bool ring_ok = (d->kv_ring_cap == 0) || ((d->kv_ring_cap & 31) == 0);
  const char* kn = (gqa == 16) ? "muse_gqa_d128_gqa16_direct_mpp_k" : "muse_gqa_d128_gqa4_direct_mpp_k";
  const bool mpp_ok = rt.has_mpp() && (d->head_dim == 128) && sk_pow2 && ring_ok &&
                      ((gqa == 16) || (gqa == 4 && d->is_causal == 0)) &&
                      (rt.pipeline(kn) != nil);
  if (!mpp_ok) {
    return loom_dev_gqa_attn_dflash_ring_ex_bf16(
        stream, d->q_bf16, d->k_cache_bf16, d->v_cache_bf16, d->q_positions_dev,
        d->num_q_tokens, d->kv_len, d->kv_ring_cap, d->swa_window, d->is_causal,
        d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
  }
  BufferBinding bq{}, bk{}, bv{}, bpos{}, bws{}, bo{};
  const void* ws_bind = (sk > 1) ? static_cast<const void*>(d->split_workspace_f32) : d->out_bf16;
  MetalStream* s = prep_stream(stream, d->q_bf16, bq, d->k_cache_bf16, bk, d->v_cache_bf16, bv,
                               d->q_positions_dev, bpos, ws_bind, bws, d->out_bf16, bo);
  if (!s) return -1;
  if (((bq.offset | bo.offset) & 7u) != 0u || ((bk.offset | bv.offset) & 1u) != 0u ||
      (bpos.offset & 3u) != 0u || (sk > 1 && (bws.offset & 3u) != 0u)) {
    return loom_dev_gqa_attn_dflash_ring_ex_bf16(
        stream, d->q_bf16, d->k_cache_bf16, d->v_cache_bf16, d->q_positions_dev,
        d->num_q_tokens, d->kv_len, d->kv_ring_cap, d->swa_window, d->is_causal,
        d->num_q_heads, d->num_kv_heads, d->head_dim, d->attn_scale, d->out_bf16);
  }
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc) return -1;
  MuseAttnParams p{d->num_q_tokens, d->kv_len, d->kv_ring_cap, d->swa_window, d->is_causal,
                   d->num_q_heads, d->num_kv_heads, sk, d->attn_scale};
  const int32_t t_blks = (gqa == 16) ? d->num_q_tokens : ((d->num_q_tokens + 3) / 4);
  if (run_tg(enc, kn, sz3(d->num_kv_heads, t_blks, sk), sz3(128), p, bq, bk, bv, bpos, bws, bo) != 0) {
    return -1;
  }
  if (sk > 1) {
    if (run_tg(enc, "muse_gqa_d128_splitk_reduce_k", sz3(d->num_q_heads, d->num_q_tokens), sz3(128), p, bws, bo) != 0) {
      return -1;
    }
  }
  return 0;
}

int32_t metal_muse_nvfp4_w4a16_linear_sk(
    void* stream,
    const void* a_bf16,
    const void* b_nvfp4,
    const void* b_sf_linear,
    float b_scale2,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t split_k,
    int32_t f32_out,
    float* split_ws_f32,
    void* out_ptr) {
  if (!a_bf16 || !b_nvfp4 || !b_sf_linear || !out_ptr || m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) {
    return -1;
  }
  auto& rt = MetalRuntime::instance();
  const char* kn = f32_out ? "muse_nvfp4_mpp_16x16x128_sk_f32_k" : "muse_nvfp4_mpp_16x16x128_sk_bf16_k";
  if (!rt.has_mpp() || m > 16 || k < 128 || (k & 127) != 0 || rt.pipeline(kn) == nil) {
    return dispatch_nvfp4_linear_impl(stream, a_bf16, b_nvfp4, b_sf_linear, b_scale2, m, n, k, f32_out != 0, out_ptr);
  }
  const int32_t num_tiles = k >> 7;
  int32_t sk = (split_k > 1 && split_ws_f32 != nullptr) ? split_k : 1;
  if (sk > num_tiles) sk = num_tiles;
  if (sk < 1) sk = 1;

  BufferBinding ba{}, bw{}, bs{}, bws{}, bo{};
  const void* ws_bind = (sk > 1) ? static_cast<const void*>(split_ws_f32) : out_ptr;
  MetalStream* s = prep_stream(stream, a_bf16, ba, b_nvfp4, bw, b_sf_linear, bs, ws_bind, bws, out_ptr, bo);
  if (!s) return -1;
  if ((ba.offset & 1u) != 0u || (bw.offset & 15u) != 0u || (bs.offset & 1u) != 0u ||
      (sk > 1 && (bws.offset & 3u) != 0u) || ((bo.offset & (f32_out ? 3u : 1u)) != 0u)) {
    return dispatch_nvfp4_linear_impl(stream, a_bf16, b_nvfp4, b_sf_linear, b_scale2, m, n, k, f32_out != 0, out_ptr);
  }
  id<MTLComputeCommandEncoder> enc = s->ensure_compute_encoder();
  if (!enc) return -1;
  MuseNvfp4SkParams p{m, n, k, sk, b_scale2};
  if (run_tg(enc, kn, sz3((n + 15) / 16, sk), sz3(64), p, ba, bw, bs, bws, bo) != 0) {
    return -1;
  }
  if (sk > 1) {
    const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
    const char* rkn = f32_out ? "muse_sk_reduce_f32_k" : "muse_sk_reduce_bf16_k";
    if (run_1d(enc, rkn, total, 256u, p, bws, bo) != 0) return -1;
  }
  return 0;
}

const LoomExtMuseOps kMetalMuseOps = {
    .struct_size = sizeof(LoomExtMuseOps),
    .abi_version = LOOM_KERNEL_ABI_VERSION,
    .nvfp4_embed_lookup_bf16 = metal_muse_nvfp4_embed_lookup_bf16,
    .muse_qkvg_prep_bf16 = metal_muse_qkvg_prep_bf16,
    .rmsnorm_plus1_add_bf16 = metal_muse_rmsnorm_plus1_add_bf16,
    .logit_scale_softcap_f32 = metal_muse_logit_scale_softcap_f32,
    .rmsnorm_plus1_add_prenorm_bf16 = metal_muse_rmsnorm_plus1_add_prenorm_bf16,
    .gqa_attn_d128_splitk_bf16 = metal_muse_gqa_attn_d128_splitk_bf16,
    .nvfp4_w4a16_linear_sk = metal_muse_nvfp4_w4a16_linear_sk,
    .nvfp4_w4a4_linear_sk_bf16 = nullptr,
    .swiglu_split_quant_nvfp4_bf16 = nullptr,
    .bf16_gemm_m16_sk_bf16 = nullptr,
};

}  // namespace

extern "C" {

const LoomExtHy4Ops* loom_dev_get_ext_hy4(void) { return nullptr; }
const LoomExtDsv41Ops* loom_dev_get_ext_dsv41(void) { return nullptr; }
const LoomExtQwen4Ops* loom_dev_get_ext_qwen4(void) { return &kMetalQwen4Ops; }
const LoomExtMuseOps* loom_dev_get_ext_muse(void) { return &kMetalMuseOps; }

}  // extern "C"
