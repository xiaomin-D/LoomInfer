#include "execution/workspace.hpp"
#include "loader/expert_view.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);           \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

using loom::execution::ScratchArena;
using loom::execution::ScratchSlice;
using loom::execution::WorkspaceLedger;
using loom::execution::align_up;
using loom::execution::try_align_up;

struct alignas(16) Aligned16 {
  uint64_t a;
  uint64_t b;
};

struct DeleterRecorder {
  int calls = 0;
  void* last_ptr = nullptr;
};

void record_deleter(void* ptr, void* ctx) noexcept {
  auto* rec = static_cast<DeleterRecorder*>(ctx);
  ++rec->calls;
  rec->last_ptr = ptr;
}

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

void test_scratch_arena_borrowed_and_alignment() {
  static_assert(noexcept(std::declval<ScratchArena&>().release()), "ScratchArena::release must be noexcept");
  static_assert(std::is_nothrow_move_constructible_v<ScratchArena>, "ScratchArena move ctor noexcept");
  static_assert(std::is_nothrow_move_assignable_v<ScratchArena>, "ScratchArena move assign noexcept");

  /* Intentionally pass a misaligned base pointer (buf + 3) and verify returned pointers are truly aligned. */
  alignas(256) std::array<uint8_t, 4096> raw_buf{};
  uint8_t* misaligned_base = raw_buf.data() + 3u;
  ScratchArena arena = ScratchArena::from_borrowed(misaligned_base, 2048ULL);
  CHECK(arena.valid(), "from_borrowed valid");
  CHECK(arena.base() == misaligned_base, "borrowed base preserved");

  void* p64 = arena.allocate_bytes(32ULL, 64ULL);
  CHECK(p64 != nullptr, "allocate_bytes on misaligned base succeeds");
  CHECK((reinterpret_cast<uintptr_t>(p64) % 64ULL) == 0ULL, "returned pointer is genuinely 64B aligned");
  CHECK(static_cast<uint8_t*>(p64) >= misaligned_base &&
            static_cast<uint8_t*>(p64) + 32ULL <= misaligned_base + 2048ULL,
        "returned slice lies inside borrowed range");

  /* alignment == 0 rejected cleanly. */
  const uint64_t used_snapshot = arena.used_bytes();
  CHECK(arena.allocate_bytes(16ULL, 0ULL) == nullptr, "allocate_bytes rejects alignment == 0");
  CHECK(arena.allocate<uint32_t>(4u, 0ULL) == nullptr, "allocate<T> rejects alignment == 0");
  CHECK(arena.allocate<uint32_t>(0u, 16ULL) == nullptr, "allocate<T> rejects count == 0");
  CHECK(arena.used_bytes() == used_snapshot, "rejected allocations do not advance used_bytes");

  /* allocate<T> must honor lcm(alignment, alignof(T)): alignas(16) with alignment=24 -> lcm(24,16)=48! */
  Aligned16* p48 = arena.allocate<Aligned16>(2u, 24ULL);
  CHECK(p48 != nullptr, "allocate<Aligned16> with non-pow2 alignment=24 succeeds");
  CHECK((reinterpret_cast<uintptr_t>(p48) % 48ULL) == 0ULL,
        "allocate<Aligned16> enforces lcm(24, 16) == 48 alignment");

  /* Overflow guards in allocate<T>: huge count and lcm overflow must return nullptr. */
  CHECK(arena.allocate<Aligned16>(std::numeric_limits<size_t>::max(), 16ULL) == nullptr,
        "allocate<T> count * sizeof(T) overflow rejected");
  const uint64_t huge_odd = (std::numeric_limits<uint64_t>::max() / 2ULL) | 1ULL;
  CHECK(arena.allocate<Aligned16>(1u, huge_odd) == nullptr,
        "allocate<T> lcm(alignment, alignof(T)) overflow rejected");

  /* ScopedMark works on BOTH ScratchArena& and WorkspaceLedger&. */
  const uint64_t mark_before = arena.used_bytes();
  {
    ScratchArena::ScopedMark sm_arena(arena);
    CHECK(sm_arena.saved_mark() == mark_before, "ScratchArena::ScopedMark(ScratchArena&) mark");
    void* tmp1 = arena.allocate_bytes(128ULL, 64ULL);
    CHECK(tmp1 != nullptr && arena.used_bytes() > mark_before, "temp allocation inside arena ScopedMark");
    const uint64_t inner_mark = arena.used_bytes();
    {
      ScratchArena::ScopedMark sm_ledger(arena.ledger());
      CHECK(sm_ledger.saved_mark() == inner_mark, "ScratchArena::ScopedMark(WorkspaceLedger&) mark");
      void* tmp2 = arena.allocate_bytes(64ULL, 64ULL);
      CHECK(tmp2 != nullptr && arena.used_bytes() > inner_mark, "inner allocation inside ledger ScopedMark");
    }
    CHECK(arena.used_bytes() == inner_mark, "inner ScopedMark(WorkspaceLedger&) rewound");
  }
  CHECK(arena.used_bytes() == mark_before, "outer ScopedMark(ScratchArena&) rewound");

  /* Invalid borrowed inputs. */
  CHECK(!ScratchArena::from_borrowed(nullptr, 1024ULL).valid(), "null base invalid");
  CHECK(!ScratchArena::from_borrowed(raw_buf.data(), 0ULL).valid(), "zero capacity invalid");
}

void test_scratch_arena_host_and_owned() {
  /* create_host with non-pow2 and pow2 alignments + edge rejections. */
  CHECK(!ScratchArena::create_host(0ULL, 256ULL).valid(), "create_host zero capacity invalid");
  CHECK(!ScratchArena::create_host(256ULL, 0ULL).valid(), "create_host zero alignment invalid");
  CHECK(!ScratchArena::create_host(std::numeric_limits<size_t>::max(), 256ULL).valid(),
        "create_host capacity+pad overflow rejected");

  ScratchArena host = ScratchArena::create_host(2048ULL, 256ULL);
  CHECK(host.valid(), "create_host valid");
  CHECK((reinterpret_cast<uintptr_t>(host.base()) % 256ULL) == 0ULL, "create_host base 256B aligned");

  auto* floats = host.allocate<float>(64u, 64ULL);
  CHECK(floats != nullptr && (reinterpret_cast<uintptr_t>(floats) % 64ULL) == 0ULL,
        "create_host float allocation aligned");
  for (size_t i = 0; i < 64u; ++i) floats[i] = static_cast<float>(i);
  CHECK(floats[63] == 63.0f, "host scratch writable/readable");

  /* Move construction & release() transfer ownership cleanly. */
  ScratchArena moved = std::move(host);
  CHECK(!host.valid() && host.capacity_bytes() == 0ULL, "moved-from host arena empty");
  CHECK(moved.valid() && moved.capacity_bytes() == 2048ULL, "moved-to host arena valid");
  moved.release();
  CHECK(!moved.valid() && moved.capacity_bytes() == 0ULL && moved.used_bytes() == 0ULL,
        "release() clears arena");

  /* Custom deleter ownership (normal lifecycle + zero-capacity immediate cleanup). */
  DeleterRecorder rec{};
  uint8_t dummy_a = 0;
  uint8_t dummy_b = 0;
  {
    ScratchArena owned = ScratchArena::from_owned(&dummy_a, 128ULL, &record_deleter, &rec);
    CHECK(owned.valid() && rec.calls == 0, "owned arena defers deleter until release/dtor");
    ScratchArena moved_owned;
    moved_owned = std::move(owned);
    CHECK(rec.calls == 0 && moved_owned.valid() && !owned.valid(), "move-assign transfers custom deleter");
  }
  CHECK(rec.calls == 1 && rec.last_ptr == &dummy_a, "custom deleter invoked exactly once on scope exit");

  ScratchArena zero_owned = ScratchArena::from_owned(&dummy_b, 0ULL, &record_deleter, &rec);
  CHECK(!zero_owned.valid() && rec.calls == 2 && rec.last_ptr == &dummy_b,
        "from_owned with capacity==0 invokes deleter immediately and returns invalid arena");
}

void test_expert_weight_view() {
  using loom::blocks::ExpertQuantFormat;
  using loom::blocks::PackedExpertSlot;
  using loom::loader::ExpertWeightView;
  using loom::loader::QuantDtype;
  using loom::loader::QuantizedWeightSlice;

  std::array<uint8_t, 512> slab{};

  auto make_proj = [](uint64_t woff, uint64_t wbytes, uint64_t soff, uint64_t sbytes,
                      int32_t out_f, int32_t in_f, ExpertQuantFormat fmt) {
    loom::blocks::PackedProjView p{};
    p.weight_offset = woff;
    p.weight_bytes = wbytes;
    p.scale_offset = soff;
    p.scale_bytes = sbytes;
    p.weight_scale_2 = 0.5f;
    p.input_scale = 0.25f;
    p.out_features = out_f;
    p.in_features = in_f;
    p.quant_format = fmt;
    p.present = true;
    return p;
  };
  PackedExpertSlot slot{};
  slot.layer_id = 3u;
  slot.expert_id = 17u;
  slot.quant_format = ExpertQuantFormat::kNvfp4;
  slot.gate_proj = make_proj(0ULL, 64ULL, 64ULL, 16ULL, 128, 64, ExpertQuantFormat::kNvfp4);
  slot.up_proj = make_proj(80ULL, 64ULL, 144ULL, 16ULL, 128, 64, ExpertQuantFormat::kNvfp4);
  slot.down_proj = make_proj(160ULL, 64ULL, 224ULL, 16ULL, 64, 128, ExpertQuantFormat::kNvfp4);

  const ExpertWeightView nv = ExpertWeightView::from_packed_slot(slab.data(), slot, /*slot_id=*/9);
  CHECK(nv.valid(), "valid NVFP4 ExpertWeightView");
  CHECK(nv.quant_dtype == QuantDtype::kNvfp4E2M1, "NVFP4 dtype mapped");
  CHECK(nv.slot_id == 9 && nv.layer_id == 3u && nv.expert_id == 17u, "metadata preserved");
  CHECK(nv.gate.data == slab.data() && nv.gate.scales == slab.data() + 64u, "gate pointers exact");
  CHECK(nv.gate.has_scales() && nv.total_bytes() == 240ULL, "total_bytes exact (3 * 80)");

  /* Null slab rejected cleanly. */
  CHECK(!ExpertWeightView::from_packed_slot(nullptr, slot, 0).valid(), "null slab rejected");

  /* Unknown quant_format (invalid enum value -> QuantDtype::kUnknown) MUST be rejected! */
  PackedExpertSlot bad_slot = slot;
  bad_slot.quant_format = static_cast<ExpertQuantFormat>(255);
  const ExpertWeightView bad_view = ExpertWeightView::from_packed_slot(slab.data(), bad_slot, 0);
  CHECK(!bad_view.valid() && bad_view.quant_dtype == QuantDtype::kUnknown,
        "from_packed_slot rejects unknown quant_format");

  /* Missing down projection invalidates view. */
  PackedExpertSlot partial_slot = slot;
  partial_slot.down_proj.present = false;
  CHECK(!ExpertWeightView::from_packed_slot(slab.data(), partial_slot, 0).valid(),
        "missing projection yields invalid ExpertWeightView");

  /* total_bytes() saturates cleanly at UINT64_MAX without unsigned wraparound. */
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  QuantizedWeightSlice huge{};
  huge.data = slab.data();
  huge.data_bytes = kMax - 10ULL;
  huge.scale_bytes = 100ULL;
  huge.quant_dtype = QuantDtype::kMxfp4E2M1;
  CHECK(huge.total_bytes() == kMax, "QuantizedWeightSlice::total_bytes saturates");

  ExpertWeightView huge_ev{};
  huge_ev.gate = huge;
  huge_ev.up = huge;
  huge_ev.down = huge;
  CHECK(huge_ev.total_bytes() == kMax, "ExpertWeightView::total_bytes saturates");
}

}  // namespace

int main() {
  test_align_helpers();
  test_workspace_ledger();
  test_scratch_arena_borrowed_and_alignment();
  test_scratch_arena_host_and_owned();
  test_expert_weight_view();

  if (g_failures > 0) {
    std::fprintf(stderr, "[test_workspace_arena] FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("[test_workspace_arena] ALL PASSED\n");
  return 0;
}
