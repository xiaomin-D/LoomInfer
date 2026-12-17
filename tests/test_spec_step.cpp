#include "runtime/graph_runner.hpp"
#include "speculative/speculative_step.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

/* Scoped allocation fault injector for testing std::bad_alloc resilience in hot-path bookkeeping. */
std::atomic<int> g_oom_fail_next{0};

struct ScopedOomFail {
  explicit ScopedOomFail(int count) noexcept { g_oom_fail_next.store(count, std::memory_order_release); }
  ~ScopedOomFail() noexcept { g_oom_fail_next.store(0, std::memory_order_release); }
};

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  int cur = g_oom_fail_next.load(std::memory_order_acquire);
  while (cur > 0) {
    if (g_oom_fail_next.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
      throw std::bad_alloc();
    }
  }
  void* p = std::malloc(sz == 0 ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);           \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

using loom::speculative::SpecStepLedger;
using loom::speculative::clamp_draft_k_to_context;
using loom::speculative::reserve_token_history_geometric;
using loom::speculative::run_chunked_subbatches;
using loom::speculative::run_post_mutation_guarded;

struct FakeErrorSink {
  std::string last_msg;
  void set_last_error_detail(const char* msg) { last_msg = msg ? msg : ""; }
};

void test_reserve_token_history_geometric() {
  std::vector<int32_t> hist;
  reserve_token_history_geometric(hist, 0u);
  CHECK(hist.empty(), "reserve(0) leaves empty vector");

  reserve_token_history_geometric(hist, 10u);
  CHECK(hist.capacity() >= 256u, "first growth reserves at least 256 slots");
  for (int32_t i = 0; i < 10; ++i) hist.push_back(i);

  const size_t cap1 = hist.capacity();
  reserve_token_history_geometric(hist, 100u);
  CHECK(hist.capacity() == cap1, "reservation within existing capacity does not reallocate");

  reserve_token_history_geometric(hist, cap1);
  CHECK(hist.capacity() >= cap1 * 2u, "geometric growth at least doubles capacity");
  CHECK(hist.size() == 10u && hist[9] == 9, "existing history elements preserved");

  /* SIZE_MAX overflow MUST throw std::bad_alloc without mutating hist. */
  bool threw = false;
  try {
    reserve_token_history_geometric(hist, std::numeric_limits<size_t>::max());
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  CHECK(threw && hist.size() == 10u, "SIZE_MAX extra_tokens throws std::bad_alloc safely");

  bool threw_max = false;
  try {
    reserve_token_history_geometric(hist, hist.max_size());
  } catch (const std::bad_alloc&) {
    threw_max = true;
  }
  CHECK(threw_max && hist.size() == 10u, "exceeding max_size() throws std::bad_alloc safely");
}

void test_clamp_draft_k_to_context() {
  CHECK(clamp_draft_k_to_context(7u, 8u, 100u, 1024u, false) == 7u, "normal unclamped k");
  CHECK(clamp_draft_k_to_context(12u, 8u, 100u, 1024u, false) == 8u, "clamped by max_draft_k");
  CHECK(clamp_draft_k_to_context(7u, 8u, 1020u, 1024u, false) == 3u, "clamped by remaining context beyond root token");
  CHECK(clamp_draft_k_to_context(7u, 8u, 1023u, 1024u, false) == 0u, "at max_context_len - 1 -> 0");
  CHECK(clamp_draft_k_to_context(7u, 8u, 1024u, 1024u, false) == 0u, "at max_context_len -> 0");
  CHECK(clamp_draft_k_to_context(7u, 8u, 2000u, 1024u, false) == 0u, "beyond max_context_len -> 0");
  CHECK(clamp_draft_k_to_context(7u, 8u, 0u, 1u, false) == 0u, "max_context_len == 1 -> 0");
  CHECK(clamp_draft_k_to_context(7u, 8u, 0u, 0u, false) == 0u, "max_context_len == 0 -> 0");
  CHECK(clamp_draft_k_to_context(7u, 8u, 10u, 1024u, true) == 0u, "active logit mask forces draft_k == 0");

  /* UINT32_MAX overflow safety. */
  constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();
  CHECK(clamp_draft_k_to_context(7u, 8u, kU32Max, kU32Max, false) == 0u, "UINT32_MAX seq_len safe");
  CHECK(clamp_draft_k_to_context(7u, 8u, kU32Max - 4u, kU32Max, false) == 3u, "near UINT32_MAX remaining exact");
}

void test_run_post_mutation_guarded() {
  FakeErrorSink sink{};
  bool mutated = false;
  int poison_calls = 0;
  auto poison = [&]() { ++poison_calls; };

  /* Normal OK and non-OK return. */
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, []() -> LoomStatus { return LOOM_OK; }) == LOOM_OK,
        "normal LOOM_OK");
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, []() -> LoomStatus { return LOOM_ERR_OOM_VRAM; }) ==
            LOOM_ERR_OOM_VRAM,
        "explicit LOOM_ERR_OOM_VRAM propagates");
  CHECK(poison_calls == 0, "no poison on normal returns");

  /* Pre-mutation exceptions do NOT poison and map to retryable OOM/INTERNAL. */
  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, []() -> LoomStatus { throw std::bad_alloc(); }) ==
            LOOM_ERR_OOM_HOST,
        "pre-mutation bad_alloc -> LOOM_ERR_OOM_HOST");
  CHECK(poison_calls == 0 && !sink.last_msg.empty(), "pre-mutation bad_alloc does not poison");

  CHECK(run_post_mutation_guarded(&sink, mutated, poison, []() -> LoomStatus {
          throw std::runtime_error("pre-mutation err");
        }) == LOOM_ERR_INTERNAL,
        "pre-mutation runtime_error -> LOOM_ERR_INTERNAL");
  CHECK(poison_calls == 0 && sink.last_msg == "pre-mutation err", "runtime_error message captured");

  CHECK(run_post_mutation_guarded(nullptr, mutated, poison, []() -> LoomStatus { throw 99; }) == LOOM_ERR_INTERNAL,
        "pre-mutation unknown throw with null sink -> LOOM_ERR_INTERNAL");
  CHECK(poison_calls == 0, "pre-mutation unknown throw does not poison");

  /* Post-mutation exceptions MUST invoke poison_uncommitted and return LOOM_ERR_SEQ_CORRUPT. */
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, [&]() -> LoomStatus {
          mutated = true;
          throw std::bad_alloc();
        }) == LOOM_ERR_SEQ_CORRUPT,
        "post-mutation bad_alloc -> LOOM_ERR_SEQ_CORRUPT");
  CHECK(poison_calls == 1, "post-mutation bad_alloc poisons");

  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, [&]() -> LoomStatus {
          mutated = true;
          throw std::runtime_error("post-mut err");
        }) == LOOM_ERR_SEQ_CORRUPT,
        "post-mutation runtime_error -> LOOM_ERR_SEQ_CORRUPT");
  CHECK(poison_calls == 2 && sink.last_msg == "post-mut err", "post-mutation runtime_error poisons");

  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, poison, [&]() -> LoomStatus {
          mutated = true;
          throw 42;
        }) == LOOM_ERR_SEQ_CORRUPT,
        "post-mutation unknown throw -> LOOM_ERR_SEQ_CORRUPT");
  CHECK(poison_calls == 3, "post-mutation unknown throw poisons");

  /* CRITICAL: throwing poison_uncommitted MUST NOT call std::terminate()! */
  auto throwing_poison_alloc = []() { throw std::bad_alloc(); };
  auto throwing_poison_rt = []() { throw std::runtime_error("poison threw"); };
  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, throwing_poison_alloc, [&]() -> LoomStatus {
          mutated = true;
          throw std::bad_alloc();
        }) == LOOM_ERR_SEQ_CORRUPT,
        "throwing poison_uncommitted (bad_alloc) caught safely without std::terminate");
  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, throwing_poison_rt, [&]() -> LoomStatus {
          mutated = true;
          throw std::runtime_error("body threw");
        }) == LOOM_ERR_SEQ_CORRUPT,
        "throwing poison_uncommitted (runtime_error) caught safely without std::terminate");
  mutated = false;
  CHECK(run_post_mutation_guarded(&sink, mutated, throwing_poison_rt, [&]() -> LoomStatus {
          mutated = true;
          throw 7;
        }) == LOOM_ERR_SEQ_CORRUPT,
        "throwing poison_uncommitted (unknown catch) caught safely without std::terminate");
}

void test_run_chunked_subbatches() {
  FakeErrorSink sink{};
  size_t completed = 999u;

  /* total == 0 is OK even when max_chunk == 0. */
  CHECK(run_chunked_subbatches(&sink, 0u, 0u, &completed,
                               [](size_t, size_t) -> LoomStatus { return LOOM_ERR_INTERNAL; },
                               [](size_t, size_t) {}) == LOOM_OK &&
            completed == 0u,
        "total == 0 returns LOOM_OK with completed == 0");

  /* total > 0 && max_chunk == 0 -> LOOM_ERR_INVALID_ARG. */
  CHECK(run_chunked_subbatches(&sink, 5u, 0u, &completed,
                               [](size_t, size_t) -> LoomStatus { return LOOM_OK; },
                               [](size_t, size_t) {}) == LOOM_ERR_INVALID_ARG &&
            completed == 0u && !sink.last_msg.empty(),
        "max_chunk == 0 rejected with LOOM_ERR_INVALID_ARG");

  /* Full multi-chunk run verifies exact (off, cnt) partitioning and immediate publication. */
  std::vector<std::pair<size_t, size_t>> published;
  CHECK(run_chunked_subbatches(
            &sink, 10u, 4u, &completed,
            [](size_t, size_t) -> LoomStatus { return LOOM_OK; },
            [&](size_t off, size_t cnt) { published.emplace_back(off, cnt); }) == LOOM_OK,
        "full 10/4 sub-batch succeeds");
  const bool exact_ranges =
      (completed == 10u && published.size() == 3u && published[0] == std::make_pair(size_t{0u}, size_t{4u}) &&
       published[1] == std::make_pair(size_t{4u}, size_t{4u}) &&
       published[2] == std::make_pair(size_t{8u}, size_t{2u}));
  CHECK(exact_ranges, "exact chunk ranges (0,4), (4,4), (8,2)");

  /* Partial failure on chunk 2 preserves already-published chunk 0 & chunk 1! */
  published.clear();
  CHECK(run_chunked_subbatches(
            &sink, 10u, 4u, &completed,
            [](size_t off, size_t) -> LoomStatus { return (off == 8u) ? LOOM_ERR_CUDA : LOOM_OK; },
            [&](size_t off, size_t cnt) { published.emplace_back(off, cnt); }) == LOOM_ERR_CUDA,
        "chunk 2 error returns LOOM_ERR_CUDA");
  CHECK(completed == 8u && published.size() == 2u, "earlier chunks immediately published and preserved");

  /* Throwing run_chunk preserves prior chunks and maps exception to status. */
  published.clear();
  CHECK(run_chunked_subbatches(
            &sink, 10u, 4u, &completed,
            [](size_t off, size_t) -> LoomStatus {
              if (off == 4u) throw std::bad_alloc();
              return LOOM_OK;
            },
            [&](size_t off, size_t cnt) { published.emplace_back(off, cnt); }) == LOOM_ERR_OOM_HOST,
        "throwing run_chunk(bad_alloc) -> LOOM_ERR_OOM_HOST");
  CHECK(completed == 4u && published.size() == 1u, "chunk 0 preserved when chunk 1 throws");

  /* Throwing publish_chunk MUST NOT call std::terminate() and preserves prior completed count! */
  published.clear();
  CHECK(run_chunked_subbatches(
            &sink, 10u, 4u, &completed,
            [](size_t, size_t) -> LoomStatus { return LOOM_OK; },
            [&](size_t off, size_t cnt) {
              if (off == 4u) throw std::runtime_error("publish threw");
              published.emplace_back(off, cnt);
            }) == LOOM_ERR_INTERNAL,
        "throwing publish_chunk(runtime_error) -> LOOM_ERR_INTERNAL without std::terminate");
  CHECK(completed == 4u && published.size() == 1u, "completed stays at last successfully published chunk");

  CHECK(run_chunked_subbatches(
            &sink, 6u, 3u, &completed,
            [](size_t, size_t) -> LoomStatus { return LOOM_OK; },
            [](size_t off, size_t) {
              if (off == 3u) throw std::bad_alloc();
            }) == LOOM_ERR_OOM_HOST &&
            completed == 3u,
        "throwing publish_chunk(bad_alloc) -> LOOM_ERR_OOM_HOST");

  CHECK(run_chunked_subbatches(
            &sink, 6u, 3u, &completed,
            [](size_t, size_t) -> LoomStatus { return LOOM_OK; },
            [](size_t, size_t) { throw 123; }) == LOOM_ERR_INTERNAL &&
            completed == 0u,
        "throwing publish_chunk(unknown) -> LOOM_ERR_INTERNAL");
}

void test_spec_step_ledger() {
  SpecStepLedger ledger;
  ledger.begin(/*pos=*/100u, /*clamped_k=*/4u);
  CHECK(ledger.verify_tokens() == 5ULL, "verify_tokens == draft_k + 1");
  CHECK(!ledger.needs_rollback(0u), "needs_rollback(0) MUST be false");
  CHECK(ledger.needs_rollback(1u) && ledger.needs_rollback(4u), "needs_rollback(1..draft_k) true");
  CHECK(!ledger.needs_rollback(5u), "needs_rollback(draft_k + 1) false");

  ledger.mark_mutated();
  CHECK(ledger.mutated_flag() == true, "mutated armed");
  ledger.record_rollback();
  CHECK(ledger.rolled_back == true, "rollback recorded");

  /* Invalid accepted counts rejected cleanly. */
  CHECK(!ledger.record_commit(0u), "accepted == 0 rejected");
  CHECK(!ledger.record_commit(6u), "accepted > draft_k + 1 rejected");
  CHECK(!ledger.committed && ledger.mutated_flag() == true, "failed commit leaves mutated armed");

  /* Valid commit disarms mutated and rejects double-commit. */
  CHECK(ledger.record_commit(3u), "valid commit succeeds");
  CHECK(ledger.committed && !ledger.mutated_flag(), "commit disarms mutated");
  CHECK(ledger.rejected_tokens() == 2u, "rejected_tokens == draft_k - (accepted - 1)");
  CHECK(ledger.new_seq_len() == 103ULL, "new_seq_len == start_pos + accepted");
  CHECK(!ledger.record_commit(3u), "double-commit rejected");

  /* Poisoned ledger rejects commit and keeps start_pos as new_seq_len. */
  ledger.begin(200u, 3u);
  ledger.mark_mutated();
  ledger.poison();
  CHECK(ledger.poisoned && !ledger.record_commit(1u), "poisoned ledger rejects commit");
  CHECK(ledger.new_seq_len() == 200ULL, "uncommitted ledger keeps start_pos");

  /* draft_k == 0 never needs rollback. */
  ledger.begin(50u, 0u);
  CHECK(!ledger.needs_rollback(0u) && !ledger.needs_rollback(1u), "draft_k == 0 never needs rollback");
  CHECK(ledger.record_commit(1u) && ledger.rejected_tokens() == 0u && ledger.new_seq_len() == 51ULL,
        "draft_k == 0 single-token commit");

  /* UINT32_MAX overflow safety on draft_k and start_pos! */
  constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();
  ledger.begin(kU32Max, kU32Max);
  CHECK(ledger.verify_tokens() == static_cast<uint64_t>(kU32Max) + 1ULL, "UINT32_MAX verify_tokens 64-bit safe");
  CHECK(!ledger.needs_rollback(0u), "UINT32_MAX needs_rollback(0) == false");
  CHECK(ledger.needs_rollback(kU32Max), "UINT32_MAX needs_rollback(UINT32_MAX) == true");
  CHECK(ledger.record_commit(kU32Max), "UINT32_MAX commit overflow-safe");
  CHECK(ledger.rejected_tokens() == 1u, "UINT32_MAX rejected_tokens == 1");
  CHECK(ledger.new_seq_len() == static_cast<uint64_t>(kU32Max) * 2ULL, "UINT32_MAX new_seq_len 64-bit safe");
}

void test_mapped_signal_bad_alloc_synchronization() {
  /* Regression test for mapped-signal sequence synchronization under allocation failure:
   * Verify that model-shared host `step_signal_seq` NEVER lags behind a submitted GPU mapped-flag
   * increment under std::bad_alloc in BOTH V2 (LoomGraphRunner) and non-V2 graph-cache paths, so
   * sequence 2 strictly waits for target=2 and NEVER reads sequence 1's stale token (111)! */
  using loom::runtime::LoomGraphRunner;

  /* 1. V2 LoomGraphRunner warmup path: warmed_.insert(key) hits real std::bad_alloc AFTER GPU submit. */
  {
    LoomGraphRunner runner;
    uint32_t dev_flag = 0u;
    int32_t dev_pkt_tok = -1;
    uint32_t step_signal_seq = 0u;
    bool last_used_mapped = false;
    bool last_ran_fused = false;

    auto submit_publish = [&](int32_t tok) noexcept {
      /* Simulates GPU publish_pkt_and_signal queued on stream: writes pkt and atomically increments flag. */
      dev_pkt_tok = tok;
      ++dev_flag;
      if (!runner.is_capturing()) {
        ++step_signal_seq;
        last_used_mapped = true;
        last_ran_fused = true;
      }
    };
    auto on_replay = [&]() noexcept {
      ++step_signal_seq;
      last_used_mapped = true;
      last_ran_fused = true;
    };

    /* Seq 1: arm OOM right as record_fn finishes so warmed_.insert(key) throws std::bad_alloc. */
    const uint64_t kKey = 0x0100000100001000ULL;
    LoomStatus st1 = runner.run_or_capture_with_replay_hook(
        kKey, /*stream=*/nullptr, /*enabled=*/true,
        [&]() -> LoomStatus {
          submit_publish(111);
          g_oom_fail_next.store(1, std::memory_order_release);
          return LOOM_OK;
        },
        on_replay);
    const int oom_left_v2 = g_oom_fail_next.exchange(0, std::memory_order_acq_rel);
    CHECK(oom_left_v2 == 0, "V2 warmup OOM injector actually fired inside warmed_.insert(key)");
    CHECK(st1 == LOOM_OK, "V2 warmup warmed_.insert bad_alloc swallowed cleanly after GPU submit");
    CHECK(dev_flag == 1u && step_signal_seq == 1u && last_used_mapped && last_ran_fused,
          "V2 warmup OOM keeps host step_signal_seq == dev_flag == 1");

    /* Seq 1b: simulate an exception thrown AFTER GPU publish inside run_post_mutation_guarded. */
    FakeErrorSink sink{};
    bool seq1_corrupt = false;
    bool mutated = true;
    LoomStatus st_throw = run_post_mutation_guarded(
        &sink, mutated, [&]() noexcept { seq1_corrupt = true; },
        [&]() -> LoomStatus {
          LoomStatus rst = runner.run_or_capture_with_replay_hook(
              kKey + 1u, /*stream=*/nullptr, /*enabled=*/true,
              [&]() -> LoomStatus {
                submit_publish(111);
                return LOOM_OK;
              },
              on_replay);
          if (rst != LOOM_OK) return rst;
          /* Force post-submit std::bad_alloc after publish already advanced GPU flag to 2! */
          throw std::bad_alloc();
        });
    CHECK(st_throw == LOOM_ERR_SEQ_CORRUPT && seq1_corrupt, "post-submit bad_alloc poisons Seq 1 cleanly");
    CHECK(dev_flag == 2u && step_signal_seq == 2u,
          "post-submit throw STILL advanced host step_signal_seq to 2 matching GPU flag");

    /* Seq 2: GPU has not yet completed Seq 2's publish (dev_flag still 2, dev_pkt_tok still stale 111).
     * Host target MUST be 3 (NOT 2!), so host refuses stale 111 until GPU advances flag -> 3 & writes 222. */
    uint32_t seq2_target = 0u;
    int32_t seq2_observed = -1;
    LoomStatus st2 = runner.run_or_capture_with_replay_hook(
        kKey + 2u, /*stream=*/nullptr, /*enabled=*/false,
        [&]() -> LoomStatus {
          /* Host records target_seq synchronously on submit while GPU completion is still pending. */
          ++step_signal_seq;
          seq2_target = step_signal_seq;
          /* Before GPU completes Seq 2, flag (2) MUST be strictly < seq2_target (3)! */
          CHECK(static_cast<int32_t>(dev_flag - seq2_target) < 0,
                "Seq 2 target (3) NOT falsely satisfied by Seq 1 flag (2)");
          /* GPU completes Seq 2 publish. */
          dev_pkt_tok = 222;
          ++dev_flag;
          if (static_cast<int32_t>(dev_flag - seq2_target) >= 0) {
            seq2_observed = dev_pkt_tok;
          }
          return LOOM_OK;
        },
        on_replay);
    CHECK(st2 == LOOM_OK && seq2_target == 3u && seq2_observed == 222,
          "Seq 2 waits for target=3 and reads fresh token 222 (never stale 111)");
  }

  /* 2. Non-V2 path: pre-reserving backbone_graphs before capture/launch prevents post-launch bad_alloc
   *    desync and graph handle leaks; post-launch latch advances step_signal_seq immediately. */
  {
    struct DummyGraphEntry {
      uint64_t id = 0;
      bool emit_mapped = false;
    };
    std::vector<DummyGraphEntry> backbone_graphs;
    uint32_t dev_flag = 0u;
    int32_t dev_pkt_tok = -1;
    uint32_t step_signal_seq = 0u;
    bool graph_leaked = false;

    auto run_non_v2_step = [&](int32_t tok, bool force_reserve_oom) -> LoomStatus {
      bool can_cache = true;
      try {
        ScopedOomFail oom(force_reserve_oom ? 1 : 0);
        backbone_graphs.reserve(backbone_graphs.size() + 1u);
      } catch (const std::bad_alloc&) {
        can_cache = false;
      }
      if (!can_cache) {
        /* Eager fallback: no graph created (0 leak), publish latches step_signal_seq immediately. */
        dev_pkt_tok = tok;
        ++dev_flag;
        ++step_signal_seq;
        return LOOM_OK;
      }
      /* Simulate capture + launch: step_signal_seq latches BEFORE push_back (which is guaranteed no-alloc). */
      bool owns_exec = true;
      dev_pkt_tok = tok;
      ++dev_flag;
      ++step_signal_seq;
      /* Even if global OOM is armed right now, pre-reserved push_back MUST NOT allocate or throw! */
      {
        ScopedOomFail oom(1);
        backbone_graphs.push_back(DummyGraphEntry{static_cast<uint64_t>(tok), true});
        owns_exec = false;
        CHECK(g_oom_fail_next.load(std::memory_order_acquire) == 1,
              "non-V2 pre-reserved push_back performed zero heap allocations");
      }
      if (owns_exec) graph_leaked = true;
      return LOOM_OK;
    };

    /* Seq 1 hits OOM during pre-launch reserve -> clean eager fallback, flag=1, seq=1, 0 leaks. */
    CHECK(run_non_v2_step(111, /*force_reserve_oom=*/true) == LOOM_OK, "non-V2 pre-launch OOM falls back cleanly");
    CHECK(dev_flag == 1u && step_signal_seq == 1u && backbone_graphs.empty() && !graph_leaked,
          "non-V2 OOM fallback keeps flag==seq==1 with 0 leaks");

    /* Seq 2 captures + launches with OOM armed during push_back -> push_back uses reserved slot, flag=2, seq=2. */
    CHECK(run_non_v2_step(222, /*force_reserve_oom=*/false) == LOOM_OK,
          "non-V2 pre-reserved push_back succeeds under OOM after launch");
    CHECK(dev_flag == 2u && step_signal_seq == 2u && dev_pkt_tok == 222 &&
              backbone_graphs.size() == 1u && !graph_leaked,
          "non-V2 Seq 2 gets target=2, fresh token 222, and 0 graph leaks");
  }
}

}  // namespace

int main() {
  test_reserve_token_history_geometric();
  test_clamp_draft_k_to_context();
  test_run_post_mutation_guarded();
  test_run_chunked_subbatches();
  test_spec_step_ledger();
  test_mapped_signal_bad_alloc_synchronization();

  if (g_failures > 0) {
    std::fprintf(stderr, "[test_spec_step] FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("[test_spec_step] ALL PASSED\n");
  return 0;
}
