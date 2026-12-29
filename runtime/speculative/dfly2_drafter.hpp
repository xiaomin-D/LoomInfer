#ifndef LOOM_DFLY2_DRAFTER_HPP
#define LOOM_DFLY2_DRAFTER_HPP

#include "loader/safetensors_loader.hpp"
#include "loom.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"
#include "memory/hisparse_kv.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace loom::blocks {

struct DFly2Config {
  int32_t num_layers = 5;
  int32_t num_speculative_tokens = 5;
  int32_t hidden_size = 3072;
  int32_t intermediate_size = 9216;
  int32_t hc_intermediate_size = 3072;
  int32_t vocab_size = 120832;
  int32_t q_lora_rank = 1024;
  int32_t kv_lora_rank = 512;
  int32_t num_heads = 32;
  int32_t qk_nope_dim = 192;
  int32_t qk_rope_dim = 64;
  int32_t v_head_dim = 256;
  int32_t mask_token_id = 120009;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 10000000.0f;
  std::vector<uint32_t> target_kv_layers = {25, 29, 33, 37, 41};
  std::vector<uint32_t> target_index_layers = {25, 29, 33, 37, 41};
  bool enable_logit_correction = false;
  int32_t logit_correction_rank = 0;
  int32_t logit_correction_intermediate_size = 0;
  int32_t logit_correction_num_slots = 0;
  int32_t block_size = 0;
  bool sample_from_anchor = false;
  bool has_own_lm_head = false;
  bool use_mtp_fuse012 = false;
  bool enable_confidence_head = false;
  bool confidence_head_with_lc = false;
  int32_t dfly_intermediate_size = 0;
};

/*
 * Hy4-Flash Checkpoint-Native DFly2 5-Layer Speculative Drafter (Pure C++20, zero CUDA headers).
 *
 * Exact match to vLLM HYV4DFlyModel / HYV4DFlyQueryModel / HYV4DFlySpeculator:
 *   1. Query block of width Q = K (sample from anchor) or K + 1:
 *        input_ids = [anchor_token, mask_token_id, ..., mask_token_id]
 *        positions = [anchor_pos, anchor_pos + 1, ..., anchor_pos + Q - 1]
 *   2. Slot-0 or fuse012 MTP Fusion (`model.dfly_layers.mtp_fusion`):
 *        h[0] = h[0] + gate * eh_proj(cat(enorm(h[0]), hnorm(target_hidden)))
 *   3. 5 Single-Stream Causal Absorbed Gated MLA + Dense SwiGLU Layers (`model.dfly_layers.{0..4}`):
 *        - Reuses target KV cache layers [25, 29, 33, 37, 41] directly via 2-segment attention
 *          (ZERO mutation of target KV cache; supports both dense and HiSparse long-context modes)
 *        - Applies learnable per-head sink (BF16 checkpoint weight upcast to F32 on load) + post_proj_norm
 *   4. Final RMSNorm (`model.dfly_layers.final_norm.weight`)
 *   5. DFly2.1: batched base logits, sequential logit correction and optional confidence.
 *      DFly2: Sequential Hidden Correction + shared Target lm_head + Argmax (linear) OR
 *      Batched-M 21-node Top-K Tree Expansion (captured in ONE static CUDA Graph).
 */
struct DFly2TreeCandidates {
  static constexpr int32_t kMaxCands = 21;
  static constexpr int32_t kMaxBatch = 3;
  int32_t num_cands = 0;
  int32_t token_ids[kMaxCands] = {};
  float probs[kMaxCands] = {};
  int32_t parent_idx[kMaxCands] = {}; /* -1 = child of root anchor, else index in [0..num_cands-1] */
  int32_t depth[kMaxCands] = {};      /* 1..5 */
};

class DFly2Drafter {
 public:
  DFly2Drafter() = default;
  ~DFly2Drafter() { reset(); }

  DFly2Drafter(const DFly2Drafter&) = delete;
  DFly2Drafter& operator=(const DFly2Drafter&) = delete;

  LoomStatus load(const SafetensorsLoader& loader,
                  const DFly2Config& cfg_in,
                  uint64_t* vram_tracker = nullptr);

  void reset();

  /* Optional SM120 NVFP4 Drafter-Only lm_head (~199 MiB vs 742 MiB BF16, 0 impact on Target BF16 accuracy). */
  bool init_nvfp4_lm_head_from_bf16(const void* d_lm_head_bf16);

  bool has_nvfp4_lm_head() const { return lm_head_nvfp4_.ptr != nullptr && lm_head_nvfp4_sf_.ptr != nullptr; }

  LoomStatus draft_tokens(void* stream,
                          int32_t anchor_pos,
                          int32_t anchor_token,
                          const void* d_target_hidden_bf16,
                          const void* d_embed_tokens_bf16,
                          const float* d_lm_head_f32,
                          std::vector<HiSparseKvPool>& target_hisparse,
                          const std::vector<const int32_t*>& sparse_hist_topk_dev,
                          int32_t k_draft,
                          int32_t* out_draft_tokens,
                          const void* d_lm_head_bf16 = nullptr,
                          const void* lm_head_fp8_u8 = nullptr,
                          const float* lm_head_fp8_scales = nullptr,
                          float* out_draft_probs = nullptr,
                          int32_t rope_pos_delta = 0);

  LoomStatus draft_tree(void* stream,
                        int32_t anchor_pos,
                        int32_t anchor_token,
                        const void* d_target_hidden_bf16,
                        const void* d_embed_tokens_bf16,
                        const float* d_lm_head_f32,
                        std::vector<HiSparseKvPool>& target_hisparse,
                        const std::vector<const int32_t*>& sparse_hist_topk_dev,
                        int32_t k_depth,
                        DFly2TreeCandidates& out_tree,
                        const void* d_lm_head_bf16 = nullptr,
                        const void* lm_head_fp8_u8 = nullptr,
                        const float* lm_head_fp8_scales = nullptr,
                        int32_t rope_pos_delta = 0);

  bool uses_logit_correction() const { return loaded_ && cfg_.enable_logit_correction; }
  bool has_own_lm_head() const { return own_lm_head_.bf16.ptr || own_lm_head_.is_fp8_block128; }
  bool has_confidence_head() const { return conf_proj_w_.ptr != nullptr; }
  bool loaded() const { return loaded_; }
  bool using_fp8() const { return loaded_ && use_fp8_; }
  int32_t max_draft_k() const { return loaded_ ? cfg_.num_speculative_tokens : 0; }
  int32_t num_layers() const { return loaded_ ? cfg_.num_layers : 0; }
  const DFly2Config& config() const { return cfg_; }
  uint64_t vram_bytes() const { return vram_bytes_; }
  bool last_used_cuda_graph() const { return last_used_cuda_graph_; }
  uint64_t graph_captures() const { return graph_captures_; }
  uint64_t graph_replays() const { return graph_replays_; }

 private:
  struct GraphSlot {
    void* exec = nullptr;
    void* stream = nullptr;
    bool lowbit_mxfp8 = false;
    const void* target_hidden = nullptr;
    const void* embed_tokens = nullptr;
    const float* lm_head_f32 = nullptr;
    const void* lm_head_bf16 = nullptr;
    const void* lm_head_fp8_u8 = nullptr;
    const float* lm_head_fp8_scales = nullptr;
    std::vector<const void*> hist_kvc;
    std::vector<const void*> hist_kpe;
    std::vector<const int32_t*> hist_slots;
    std::vector<int32_t> hist_cap;
  };

  struct Buf {
    void* ptr = nullptr;
    size_t bytes = 0;
  };

  struct Fp8Weight {
    Buf data;
    Buf scales;
    int32_t n = 0;
    int32_t k = 0;
  };

  struct LinearWeight {
    Buf bf16;
    Fp8Weight fp8;
    bool is_fp8 = false;
    bool is_fp8_block128 = false;
  };

  struct Int4Weight {
    Buf packed;
    Buf scales;
    int32_t n = 0;
    int32_t k = 0;
  };

  struct StagingGuard {
    void* ptr = nullptr;
    size_t bytes = 0;

    bool ensure(size_t need);
    void release();
    ~StagingGuard() { release(); }
  };

  struct HostBuf {
    void* pinned = nullptr;
    std::vector<uint8_t> fallback;

    template <typename T>
    T* as() {
      return reinterpret_cast<T*>(pinned ? pinned : fallback.data());
    }
    template <typename T>
    const T* as() const {
      return reinterpret_cast<const T*>(pinned ? pinned : fallback.data());
    }
  };

  struct LayerGpu {
    Buf input_layernorm;
    LinearWeight q_a_proj;
    Buf q_a_layernorm;
    LinearWeight q_b_proj;
    LinearWeight kv_a_proj;
    Buf kv_a_layernorm;
    Buf kv_b_proj;
    Buf w_uk_t_fp8;
    Buf w_uk_t_scales;
    Buf w_uv_fp8;
    Buf w_uv_scales;
    bool kv_b_is_fp8() const { return w_uk_t_fp8.ptr != nullptr && w_uv_fp8.ptr != nullptr; }
    Buf learnable_sink_f32;
    LinearWeight linear_gate;
    LinearWeight o_proj;
    Buf post_proj_norm;
    Buf post_attention_layernorm;
    LinearWeight mlp_gate_proj;
    LinearWeight mlp_up_proj;
    LinearWeight mlp_down_proj;
  };

  static void fill_tree_topology(int32_t K, DFly2TreeCandidates& out);

  int32_t query_width_for_k(int32_t k) const { return cfg_.sample_from_anchor ? k : k + 1; }
  int32_t max_query_width() const { return query_width_for_k(cfg_.num_speculative_tokens); }
  const int32_t* d_q_tokens_ptr() const { return static_cast<const int32_t*>(d_ctrl_.ptr); }
  const int32_t* d_q_positions_ptr() const {
    return static_cast<const int32_t*>(d_ctrl_.ptr) + max_query_width();
  }
  const int32_t* d_hist_len_ptr() const {
    return static_cast<const int32_t*>(d_ctrl_.ptr) + 2 * max_query_width();
  }

  /* Unified draft pipeline shared by draft_tokens() (linear) and draft_tree() (21-node tree). */
  LoomStatus run_draft_pipeline(void* stream,
                                int32_t anchor_pos,
                                int32_t anchor_token,
                                const void* d_target_hidden_bf16,
                                const void* d_embed_tokens_bf16,
                                const float* d_lm_head_f32,
                                const void* d_lm_head_bf16,
                                const void* lm_head_fp8_u8,
                                const float* lm_head_fp8_scales,
                                std::vector<HiSparseKvPool>& target_hisparse,
                                const std::vector<const int32_t*>& sparse_hist_topk_dev,
                                int32_t K,
                                bool tree_mode,
                                int32_t rope_pos_delta);

  LoomStatus enqueue_drafter_body(void* stream,
                                  int32_t K,
                                  int32_t anchor_pos,
                                  const void* d_target_hidden_bf16,
                                  const void* d_embed_tokens_bf16,
                                  const float* d_lm_head_f32,
                                  const void* d_lm_head_bf16,
                                  const void* lm_head_fp8_u8,
                                  const float* lm_head_fp8_scales,
                                  std::vector<HiSparseKvPool>& target_hisparse,
                                  const std::vector<const int32_t*>& sparse_hist_topk_dev,
                                  bool use_mxfp8_kv,
                                  bool use_dev_hist_len,
                                  const std::vector<const void*>* dense_hist_kvc,
                                  const std::vector<const void*>* dense_hist_kpe,
                                  const std::vector<const int32_t*>* graph_hist_slots,
                                  const std::vector<int32_t>* dense_hist_cap,
                                  bool tree_mode = false);

  int32_t gemm_linear(void* stream,
                      const void* a_bf16,
                      const LinearWeight& w,
                      int32_t m,
                      int32_t n,
                      int32_t k,
                      void* d_bf16,
                      float beta = 0.0f) const;

  int32_t gemm_dual_linear(void* stream,
                           const void* a_bf16,
                           const LinearWeight& w1,
                           int32_t n1,
                           void* d1_bf16,
                           const LinearWeight& w2,
                           int32_t n2,
                           void* d2_bf16,
                           int32_t m,
                           int32_t k,
                           bool* out_used_mxfp8 = nullptr) const;

  int32_t run_lm_head(void* stream,
                      const void* d_hidden_bf16,
                      int32_t m_batch,
                      const float* d_lm_head_f32,
                      const void* d_lm_head_bf16,
                      const void* lm_head_fp8_u8,
                      const float* lm_head_fp8_scales) const;

  void invalidate_graphs();
  void destroy_graphs();

  bool alloc_buf(Buf& b, size_t bytes);
  void free_buf(Buf& b);
  static bool alloc_host_buf(HostBuf& hb, size_t bytes);
  static void free_host_buf(HostBuf& hb);
  void free_linear_weight(LinearWeight& w);
  void free_int4_weight(Int4Weight& w);
  LoomStatus upload_int4_weight(const SafetensorsLoader& loader, const std::string& prefix, Int4Weight& dst);
  LoomStatus load_logit_correction(const SafetensorsLoader& loader);
  LoomStatus load_heads(const SafetensorsLoader& loader, StagingGuard& staging);
  LoomStatus correct_logits(void* stream, int32_t step, float* logits) const;

  LoomStatus upload_linear_weight(const SafetensorsLoader& loader,
                                  const std::string& name,
                                  LinearWeight& dst,
                                  StagingGuard& staging,
                                  bool use_fp8,
                                  int32_t expected_n,
                                  int32_t expected_k);
  LoomStatus upload_kv_b_proj(const SafetensorsLoader& loader,
                              const std::string& name,
                              int32_t num_heads,
                              int32_t qk_nope_dim,
                              int32_t v_head_dim,
                              int32_t kv_rank,
                              LayerGpu& dst,
                              StagingGuard& staging,
                              bool quantize_fp8);
  LoomStatus upload_bf16_1d(const SafetensorsLoader& loader,
                            const std::string& name,
                            Buf& dst,
                            int32_t expected_len,
                            bool required = true);
  LoomStatus upload_tensor(const SafetensorsLoader& loader,
                           const std::string& name,
                           Buf& dst,
                           bool required = true);
  LoomStatus upload_sink_f32(const SafetensorsLoader& loader,
                             const std::string& name,
                             Buf& dst,
                             int32_t expected_heads);
  void clear_layers();

  bool loaded_ = false;
  bool use_fp8_ = false;
  bool use_mxfp8_decode_ = false;
  DFly2Config cfg_{};
  uint64_t* vram_tracker_ = nullptr;
  uint64_t vram_bytes_ = 0;

  /* Weights */
  Buf mtp_enorm_{}, mtp_hnorm_{}, mtp_gate_{}, mtp_gate1_{}, mtp_gate2_{};
  LinearWeight mtp_eh_proj_{};
  Buf hc_hidden_norm_{}, hc_embed_norm_{};
  LinearWeight hc_gate_proj_{}, hc_up_proj_{}, hc_down_proj_{};
  Int4Weight lc_gate_proj_{}, lc_up_proj_{}, lc_down_proj_{}, lc_out_proj_{};
  std::vector<float> lc_slot_scales_;
  LinearWeight own_lm_head_{};
  Buf conf_proj_w_{}, conf_proj_b_{};
  Buf final_norm_{};
  std::vector<LayerGpu> layers_;

  /* Scratch buffers */
  Buf d_ctrl_{};
  Buf d_h_{}, d_h_final_{}, d_normed_{}, d_cat_{}, d_fused_{};
  Buf d_q_a_{}, d_q_c_{}, d_q_{}, d_kv_a_{}, d_draft_kv_c_{}, d_draft_k_pe_{}, d_draft_kv_mxfp8_{};
  Buf d_q_abs_{}, d_out_lat_{}, d_attn_out_{}, d_attn_gate_{}, d_o_out_{};
  Buf d_mlp_g_{}, d_mlp_u_{}, d_mlp_mid_{}, d_mlp_out_{};
  Buf d_prev_emb_{}, d_prev_emb_norm_{}, d_hc_hnorm_{}, d_hc_g_{}, d_hc_u_{}, d_hc_mid_{}, d_hc_delta_{}, d_corrected_{};
  Buf d_lc_low_{};
  Buf d_logits_{}, d_draft_tokens_{}, d_tree_step_prev_{}, d_tree_out_{}, d_lm_act_scratch_{};
  Buf d_mxfp8_norm_fp8_{}, d_mxfp8_norm_ue_{}, d_mxfp8_tmp_fp8_{}, d_mxfp8_tmp_ue_{};
  Buf lm_head_nvfp4_{}, lm_head_nvfp4_sf_{};
  float lm_head_nvfp4_scale2_ = 0.0f;

  HostBuf h_ctrl_{}, h_draft_tokens_{}, h_tree_out_{};

  /* Per-K captured CUDA Graph executables (indexed 1..num_speculative_tokens) */
  std::vector<GraphSlot> graphs_;
  std::vector<GraphSlot> tree_graphs_;
  std::vector<const void*> cur_hist_kvc_;
  std::vector<const void*> cur_hist_kpe_;
  std::vector<const int32_t*> cur_hist_slots_;
  std::vector<int32_t> cur_hist_cap_;
  bool bound_to_engine_ = false;
  bool cuda_graph_enabled_ = true;
  bool last_used_cuda_graph_ = false;
  uint64_t graph_captures_ = 0;
  uint64_t graph_replays_ = 0;
  const LoomExtHy4Ops* hy4_ops_ = nullptr;
};

}  // namespace loom::blocks

#endif /* LOOM_DFLY2_DRAFTER_HPP */
