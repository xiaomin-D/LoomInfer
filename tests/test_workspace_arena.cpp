#include "execution/workspace.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);           \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

using loom::execution::ScratchSlice;
using loom::execution::WorkspaceLedger;
using loom::execution::align_up;
using loom::execution::try_align_up;

void test_align_helpers() {
  CHECK(align_up(0ULL, 256ULL) == 0ULL, "align_up(0, 256)");
  CHECK(align_up(1ULL, 256ULL) == 256ULL, "align_up(1, 256)");
  CHECK(align_up(256ULL, 256ULL) == 256ULL, "align_up(256, 256)");
  CHECK(align_up(257ULL, 256ULL) == 512ULL, "align_up(257, 256)");
  CHECK(align_up(10ULL, 1ULL) == 10ULL, "align_up(10, 1)");
  CHECK(align_up(10ULL, 0ULL) == 10ULL, "align_up(10, 0)");
  CHECK(align_up(10ULL, 24ULL) == 24ULL, "align_up non-pow2 (10, 24)");
  CHECK(align_up(24ULL, 24ULL) == 24ULL, "align_up non-pow2 exact");
  CHECK(align_up(25ULL, 24ULL) == 48ULL, "align_up non-pow2 next");

  uint64_t out = 123ULL;
  CHECK(!try_align_up(16ULL, 0ULL, out), "try_align_up rejects alignment == 0");
  CHECK(try_align_up(16ULL, 1ULL, out) && out == 16ULL, "try_align_up alignment == 1");
  CHECK(try_align_up(17ULL, 16ULL, out) && out == 32ULL, "try_align_up pow2");
  CHECK(try_align_up(17ULL, 12ULL, out) && out == 24ULL, "try_align_up non-pow2");

  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  CHECK(!try_align_up(kMax, 256ULL, out), "try_align_up pow2 overflow rejected");
  CHECK(!try_align_up(kMax - 5ULL, 16ULL, out), "try_align_up pow2 near-max overflow rejected");
  CHECK(!try_align_up(kMax, 24ULL, out), "try_align_up non-pow2 overflow rejected");
  CHECK(try_align_up(kMax, 1ULL, out) && out == kMax, "try_align_up max with align=1 succeeds");
}

void test_workspace_ledger() {
  WorkspaceLedger ledger(1024ULL);
  CHECK(ledger.capacity_bytes() == 1024ULL, "initial capacity");
  CHECK(ledger.used_bytes() == 0ULL && ledger.remaining_bytes() == 1024ULL, "initial used/remaining");
  CHECK(ledger.peak_bytes() == 0ULL && ledger.alloc_count() == 0ULL, "initial peak/count");

  uint64_t off = 999ULL;
  CHECK(!ledger.reserve(64ULL, 0ULL, &off), "alignment == 0 rejected");
  CHECK(ledger.used_bytes() == 0ULL && ledger.alloc_count() == 0ULL, "failed reserve leaves state intact");

  CHECK(ledger.reserve(100ULL, 64ULL, &off) && off == 0ULL, "first reservation at 0");
  CHECK(ledger.used_bytes() == 100ULL && ledger.peak_bytes() == 100ULL && ledger.alloc_count() == 1ULL,
        "accounting after first reserve");

  {
    WorkspaceLedger::ScopedMark m(ledger);
    CHECK(m.saved_mark() == 100ULL, "ScopedMark captures mark");
    ScratchSlice s = ledger.allocate(200ULL, 128ULL);
    CHECK(s.valid() && s.offset == 128ULL && s.bytes == 200ULL && s.end() == 328ULL,
          "aligned ScratchSlice inside ScopedMark");
    CHECK(ledger.used_bytes() == 328ULL && ledger.peak_bytes() == 328ULL, "peak updated");

    /* Overflow and over-capacity failures must leave ledger completely untouched. */
    CHECK(!ledger.reserve(std::numeric_limits<uint64_t>::max(), 16ULL), "UINT64_MAX reserve rejected");
    CHECK(!ledger.reserve(800ULL, 256ULL), "over-capacity reserve rejected");
    CHECK(ledger.used_bytes() == 328ULL, "failed reserves do not mutate used_bytes");
  }

  /* ScopedMark rewinds used_bytes while preserving peak_bytes. */
  CHECK(ledger.used_bytes() == 100ULL, "ScopedMark rewound used_bytes");
  CHECK(ledger.peak_bytes() == 328ULL, "peak_bytes preserved across rewind");

  /* Rewind to future mark is a no-op. */
  ledger.rewind(500ULL);
  CHECK(ledger.used_bytes() == 100ULL, "rewind above current used_bytes is no-op");

  /* Zero-byte allocate returns invalid slice without mutating count. */
  const uint64_t count_before = ledger.alloc_count();
  CHECK(!ledger.allocate(0ULL, 64ULL).valid(), "zero-byte allocate returns invalid slice");
  CHECK(ledger.alloc_count() == count_before, "zero-byte allocate does not bump alloc_count");

  ledger.reset();
  CHECK(ledger.used_bytes() == 0ULL && ledger.peak_bytes() == 328ULL, "reset preserves peak");

  ledger.reset_all(512ULL);
  CHECK(ledger.capacity_bytes() == 512ULL && ledger.used_bytes() == 0ULL &&
            ledger.peak_bytes() == 0ULL && ledger.alloc_count() == 0ULL,
        "reset_all clears capacity/used/peak/count");
}

}  // namespace

int main() {
  test_align_helpers();
  test_workspace_ledger();

  if (g_failures > 0) {
    std::fprintf(stderr, "[test_workspace_arena] FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("[test_workspace_arena] ALL PASSED\n");
  return 0;
}
