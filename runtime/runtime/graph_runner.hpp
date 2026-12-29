#ifndef LOOM_GRAPH_RUNNER_HPP
#define LOOM_GRAPH_RUNNER_HPP

#include "loom.h"
#include "loom_device_ops.h"
#include "runtime/gpu_types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace loom::runtime {

/* Move-only RAII wrapper for a captured CUDA Graph executable (pure-C11 ABI boundary). */
struct GraphExec {
  void* exec = nullptr;

  GraphExec() = default;
  ~GraphExec() { reset(); }
  GraphExec(const GraphExec&) = delete;
  GraphExec& operator=(const GraphExec&) = delete;
  GraphExec(GraphExec&& o) noexcept : exec(o.exec) { o.exec = nullptr; }
  GraphExec& operator=(GraphExec&& o) noexcept {
    if (this != &o) {
      reset();
      exec = o.exec;
      o.exec = nullptr;
    }
    return *this;
  }

  void reset(void* new_exec = nullptr) noexcept {
    if (exec == new_exec) return;
    if (exec) {
      loom_cuda_graph_destroy(exec);
    }
    exec = new_exec;
  }

  explicit operator bool() const noexcept { return exec != nullptr; }
};

/* Exception-safe CUDA Graph capture helper: guarantees unconditional end_capture() on
 * any throw or early error, and destroys any leaked/partial executable on failure. */
template <typename RecordFn>
inline bool capture_graph_guarded(void* stream, RecordFn&& record_fn, void*& out_exec) {
  out_exec = nullptr;
  if (loom_cuda_graph_begin_capture(stream) != 0) return false;
  struct EndGuard {
    void* cu_stream;
    bool ended = false;
    ~EndGuard() noexcept {
      if (!ended) {
        void* leaked = nullptr;
        if (loom_cuda_graph_end_capture(cu_stream, &leaked) == 0 && leaked != nullptr) {
          loom_cuda_graph_destroy(leaked);
        }
      }
    }
  } guard{stream, false};
  const LoomStatus st = record_fn();
  void* captured = nullptr;
  const int32_t end_rc = loom_cuda_graph_end_capture(stream, &captured);
  guard.ended = true;
  if (st == LOOM_OK && end_rc == 0 && captured != nullptr) {
    out_exec = captured;
    return true;
  }
  if (captured) loom_cuda_graph_destroy(captured);
  return false;
}

template <typename RecordFn>
inline bool capture_graph_guarded(void* stream, RecordFn&& record_fn, GraphExec& out_graph) {
  void* captured = nullptr;
  if (!capture_graph_guarded(stream, std::forward<RecordFn>(record_fn), captured)) {
    return false;
  }
  out_graph.reset(captured);
  return true;
}

/*
 * Model-Level CUDA Graph Runner + Single-Copy StepMeta Indirection.
 *
 * Absorbs FlashInfer's plan()/run() split, SGLang's global CudaGraphRunner, and
 * vLLM V1's FULL_AND_PIECEWISE capture model with 100% original pure-C11 FFI:
 *   - Fixed GPU StepMeta (~1.8 KiB) updated in ONE async H2D copy per step.
 *   - Model-level graph cache keyed by (bucket_T, mode_flags, piece_id) — ZERO
 *     per-sequence graphs, ZERO recaptures across requests or context lengths!
 *   - Unconditional end_capture() guarantee on every capture path.
 */

struct alignas(16) LoomStepMeta {
  static constexpr int32_t kMaxBatch = 32;
  static constexpr int32_t kMaxTokens = 64;

  int32_t token_ids[kMaxTokens]{};
  int32_t positions[kMaxTokens]{};
  int32_t rope_positions[kMaxTokens]{};
  int32_t slot_mapping[kMaxTokens]{};
  int32_t token_to_seq[kMaxTokens]{};
  int32_t req_slots[kMaxBatch]{};
  int32_t state_in_slots[kMaxBatch]{};
  int32_t state_out_slots[kMaxBatch]{};
  int32_t cu_tokens[kMaxBatch + 1]{};

  void clear_to_sink() {
    std::memset(this, 0, sizeof(*this));
    for (int32_t i = 0; i < kMaxTokens; ++i) {
      positions[i] = -1;
      rope_positions[i] = -1;
    }
  }
};

class LoomGraphRunner {
 public:
  LoomGraphRunner() = default;
  ~LoomGraphRunner() { clear(); }

  LoomGraphRunner(const LoomGraphRunner&) = delete;
  LoomGraphRunner& operator=(const LoomGraphRunner&) = delete;

  bool init_meta(uint64_t* vram_counter) {
    if (!h_meta_pin_.ensure(kMetaRingSlots * sizeof(LoomStepMeta))) return false;
    if (d_meta_.ptr) return true;
    return d_meta_.alloc(sizeof(LoomStepMeta), vram_counter);
  }

  bool upload_meta(void* stream, const LoomStepMeta& host_meta) const {
    if (!d_meta_.ptr) return false;
    if (h_meta_pin_.ensure(kMetaRingSlots * sizeof(LoomStepMeta))) {
      LoomStepMeta* slot = h_meta_pin_.as<LoomStepMeta>() + meta_ring_idx_;
      meta_ring_idx_ = (meta_ring_idx_ + 1u) & (kMetaRingSlots - 1u);
      std::memcpy(slot, &host_meta, sizeof(LoomStepMeta));
      return loom_cuda_memcpy_h2d(stream, d_meta_.ptr, slot, sizeof(LoomStepMeta)) == 0;
    }
    return loom_cuda_memcpy_h2d(stream, d_meta_.ptr, &host_meta, sizeof(LoomStepMeta)) == 0;
  }

  /* Fixed GPU sub-pointers inside d_meta_ (constant for entire model lifetime!). */
  const int32_t* d_token_ids() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, token_ids));
  }
  const int32_t* d_positions() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, positions));
  }
  const int32_t* d_rope_positions() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, rope_positions));
  }
  const int32_t* d_slot_mapping() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, slot_mapping));
  }
  const int32_t* d_token_to_seq() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, token_to_seq));
  }
  const int32_t* d_req_slots() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, req_slots));
  }
  const int32_t* d_state_in_slots() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, state_in_slots));
  }
  const int32_t* d_state_out_slots() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, state_out_slots));
  }
  const int32_t* d_cu_tokens() const {
    return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(d_meta_.ptr) + offsetof(LoomStepMeta, cu_tokens));
  }

  void* d_meta_base() const { return d_meta_.ptr; }

  /* Select smallest standard CUDA Graph bucket >= actual_bs for batched B > 1 decode. */
  static int32_t select_batch_bucket(int32_t actual_bs) {
    if (actual_bs <= 1) return 1;
    if (actual_bs <= 2) return 2;
    if (actual_bs <= 4) return 4;
    if (actual_bs <= 8) return 8;
    if (actual_bs <= 16) return 16;
    if (actual_bs <= 32) return 32;
    return actual_bs;
  }

  bool is_capturing() const noexcept { return capturing_; }

  /* Execute or capture a Full or Piecewise CUDA Graph for `key` (warm once eagerly, capture on 2nd call!).
   * `record_fn` returns LoomStatus. Guarantees unconditional end_capture() on every capture attempt.
   * Best-effort warmup/graph-cache bookkeeping never throws std::bad_alloc after GPU submission and
   * never leaks a captured graph executable. `on_replay_fn` runs noexcept immediately after any
   * successful `loom_cuda_graph_launch` (cached replay or newly captured launch). */
  template <typename RecordFn, typename OnReplayFn>
  LoomStatus run_or_capture_with_replay_hook(uint64_t key,
                                             void* stream,
                                             bool enabled,
                                             RecordFn&& record_fn,
                                             OnReplayFn&& on_replay_fn,
                                             bool* out_replayed = nullptr,
                                             bool skip_warmup = false) {
    if (out_replayed) *out_replayed = false;
    if (!enabled) {
      return record_fn();
    }
    auto it = graphs_.find(key);
    if (it != graphs_.end() && it->second != nullptr) {
      if (loom_cuda_graph_launch(it->second, stream) != 0) return LOOM_ERR_CUDA;
      on_replay_fn();
      if (out_replayed) *out_replayed = true;
      ++replays_;
      return LOOM_OK;
    }
    if (!skip_warmup && warmed_.find(key) == warmed_.end()) {
      LoomStatus st = record_fn();
      if (st == LOOM_OK) {
        try {
          warmed_.insert(key);
        } catch (const std::bad_alloc&) {
          /* Best-effort warmup bookkeeping: never throw after an already-submitted GPU step! */
        }
      }
      return st;
    }
    if (loom_cuda_graph_begin_capture(stream) == 0) {
      struct CaptureGuard {
        bool& flag;
        void* cu_stream;
        bool ended = false;
        ~CaptureGuard() noexcept {
          if (!ended) {
            void* leaked = nullptr;
            if (loom_cuda_graph_end_capture(cu_stream, &leaked) == 0 && leaked != nullptr) {
              loom_cuda_graph_destroy(leaked);
            }
          }
          flag = false;
        }
      };
      capturing_ = true;
      LoomStatus st = LOOM_OK;
      void* exec = nullptr;
      int32_t end_rc = -1;
      {
        CaptureGuard guard{capturing_, stream, false};
        st = record_fn();
        end_rc = loom_cuda_graph_end_capture(stream, &exec);
        guard.ended = true;
      }
      if (st == LOOM_OK && end_rc == 0 && exec != nullptr) {
        bool cached = false;
        try {
          graphs_.emplace(key, exec);
          cached = true;
        } catch (const std::bad_alloc&) {
          cached = false;
        }
        if (cached) {
          ++captures_;
          if (loom_cuda_graph_launch(exec, stream) != 0) {
            graphs_.erase(key);
            loom_cuda_graph_destroy(exec);
            return LOOM_ERR_CUDA;
          }
          on_replay_fn();
          if (out_replayed) *out_replayed = true;
          return LOOM_OK;
        }
        /* OOM while inserting into graph cache before launch: destroy unlaunched graph and run eager. */
        loom_cuda_graph_destroy(exec);
        exec = nullptr;
      }
      if (exec) loom_cuda_graph_destroy(exec);
      if (st != LOOM_OK) return st;
    }
    return record_fn();
  }

  template <typename RecordFn>
  LoomStatus run_or_capture(uint64_t key,
                            void* stream,
                            bool enabled,
                            RecordFn&& record_fn,
                            bool* out_replayed = nullptr,
                            bool skip_warmup = false) {
    return run_or_capture_with_replay_hook(
        key, stream, enabled, std::forward<RecordFn>(record_fn), []() noexcept {}, out_replayed, skip_warmup);
  }

  void clear_graphs() {
    for (auto& kv : graphs_) {
      if (kv.second) loom_cuda_graph_destroy(kv.second);
    }
    graphs_.clear();
    warmed_.clear();
  }

  void clear() {
    clear_graphs();
    d_meta_.reset();
    h_meta_pin_.reset();
    meta_ring_idx_ = 0;
    captures_ = 0;
    replays_ = 0;
  }

  size_t num_captured_graphs() const { return graphs_.size(); }
  uint64_t total_captures() const { return captures_; }
  uint64_t total_replays() const { return replays_; }

 private:
  static constexpr uint32_t kMetaRingSlots = 4u;
  DevBuf d_meta_;
  mutable PinnedHostBuf h_meta_pin_;
  mutable uint32_t meta_ring_idx_ = 0;
  std::unordered_map<uint64_t, void*> graphs_;
  std::unordered_set<uint64_t> warmed_;
  uint64_t captures_ = 0;
  uint64_t replays_ = 0;
  bool capturing_ = false;
};

}  // namespace loom::runtime

#endif  // LOOM_GRAPH_RUNNER_HPP
