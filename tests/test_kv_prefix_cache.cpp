#include "engram/engram_token_map.hpp"
#include "memory/cache_paths.hpp"
#include "memory/expert_cache.hpp"
#include "memory/kv_prefix_cache.hpp"
#include "memory/pal.hpp"
#include "memory/radix_cache.hpp"
#include "memory/shuttle/hotset_store.hpp"
#include "runtime/tuning_config.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);           \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (0)

using loom::memory::PrefixBudgetLedger;
using loom::memory::PrefixPublishOutcome;
using loom::memory::ScopedSuppressFlag;
using loom::memory::publish_prefix_best_effort;
using loom::memory::publish_prefix_status_best_effort;

void test_scoped_suppress_flag() {
  bool flag = false;
  {
    ScopedSuppressFlag guard(flag);
    CHECK(flag == true && guard.previous() == false, "ScopedSuppressFlag sets flag and records previous");
    guard.set(false);
    CHECK(flag == false, "ScopedSuppressFlag::set mutates flag");
    {
      ScopedSuppressFlag inner(flag, true);
      CHECK(flag == true && inner.previous() == false, "nested ScopedSuppressFlag saves current value");
    }
    CHECK(flag == false, "nested ScopedSuppressFlag restores inner previous");
  }
  CHECK(flag == false, "outer ScopedSuppressFlag restores original false");

  /* Exception unwind MUST restore previous flag state. */
  flag = true;
  bool caught = false;
  try {
    ScopedSuppressFlag guard(flag, false);
    CHECK(flag == false && guard.previous() == true, "guard flips true -> false");
    throw std::runtime_error("forced unwind");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught && flag == true, "ScopedSuppressFlag restores previous value across exception unwind");
}

void test_publish_prefix_best_effort() {
  int invoked = 0;
  auto ok_res = publish_prefix_best_effort(/*seq_corrupt=*/false, /*suppressed=*/false, [&]() { ++invoked; });
  CHECK(ok_res == PrefixPublishOutcome::kPublished && invoked == 1, "normal publish executes and returns kPublished");

  /* Corrupt sequence must NEVER execute callback (even when suppressed is also true). */
  auto corrupt_res = publish_prefix_best_effort(/*seq_corrupt=*/true, /*suppressed=*/false, [&]() { ++invoked; });
  CHECK(corrupt_res == PrefixPublishOutcome::kSkippedCorrupt && invoked == 1, "corrupt sequence skipped");

  auto corrupt_and_sup = publish_prefix_best_effort(/*seq_corrupt=*/true, /*suppressed=*/true, [&]() { ++invoked; });
  CHECK(corrupt_and_sup == PrefixPublishOutcome::kSkippedCorrupt && invoked == 1,
        "corrupt takes precedence over suppressed");

  /* Suppressed call must not invoke callback. */
  auto sup_res = publish_prefix_best_effort(/*seq_corrupt=*/false, /*suppressed=*/true, [&]() { ++invoked; });
  CHECK(sup_res == PrefixPublishOutcome::kSkippedSuppressed && invoked == 1, "suppressed skipped");

  /* Host exceptions (bad_alloc, runtime_error, unknown) MUST be swallowed without std::terminate. */
  auto bad_alloc_res = publish_prefix_best_effort(false, false, []() { throw std::bad_alloc(); });
  CHECK(bad_alloc_res == PrefixPublishOutcome::kSuppressedException, "bad_alloc swallowed");

  auto rt_res = publish_prefix_best_effort(false, false, []() { throw std::runtime_error("host bookkeeping"); });
  CHECK(rt_res == PrefixPublishOutcome::kSuppressedException, "runtime_error swallowed");

  auto unk_res = publish_prefix_best_effort(false, false, []() { throw 12345; });
  CHECK(unk_res == PrefixPublishOutcome::kSuppressedException, "unknown exception swallowed");
}

void test_publish_prefix_status_best_effort() {
  int invoked = 0;
  CHECK(publish_prefix_status_best_effort(false, false, [&]() -> LoomStatus {
          ++invoked;
          return LOOM_OK;
        }) == LOOM_OK &&
            invoked == 1,
        "normal status publish returns LOOM_OK");

  /* Explicit device/stream errors MUST propagate cleanly. */
  CHECK(publish_prefix_status_best_effort(false, false, []() -> LoomStatus { return LOOM_ERR_CUDA; }) == LOOM_ERR_CUDA,
        "explicit LOOM_ERR_CUDA propagates");
  CHECK(publish_prefix_status_best_effort(false, false, []() -> LoomStatus { return LOOM_ERR_IO; }) == LOOM_ERR_IO,
        "explicit LOOM_ERR_IO propagates");

  /* Corrupt sequence immediately returns LOOM_ERR_SEQ_CORRUPT without calling callback. */
  CHECK(publish_prefix_status_best_effort(true, false, [&]() -> LoomStatus {
          ++invoked;
          return LOOM_OK;
        }) == LOOM_ERR_SEQ_CORRUPT &&
            invoked == 1,
        "corrupt sequence returns LOOM_ERR_SEQ_CORRUPT and skips callback");

  /* Suppressed call returns LOOM_OK without calling callback. */
  CHECK(publish_prefix_status_best_effort(false, true, [&]() -> LoomStatus {
          ++invoked;
          return LOOM_ERR_CUDA;
        }) == LOOM_OK &&
            invoked == 1,
        "suppressed returns LOOM_OK and skips callback");

  /* Host C++ exceptions are swallowed into LOOM_OK (best-effort invariant). */
  CHECK(publish_prefix_status_best_effort(false, false, []() -> LoomStatus { throw std::bad_alloc(); }) == LOOM_OK,
        "status bad_alloc swallowed into LOOM_OK");
  CHECK(publish_prefix_status_best_effort(false, false, []() -> LoomStatus {
          throw std::runtime_error("transient error");
        }) == LOOM_OK,
        "status runtime_error swallowed into LOOM_OK");
  CHECK(publish_prefix_status_best_effort(false, false, []() -> LoomStatus { throw 7; }) == LOOM_OK,
        "status unknown exception swallowed into LOOM_OK");
}

void test_prefix_budget_ledger() {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

  PrefixBudgetLedger zero(0ULL);
  CHECK(!zero.enabled(), "zero budget disabled");
  CHECK(!zero.fits_total(0ULL) && !zero.fits_without_eviction(0ULL), "disabled ledger never fits");

  PrefixBudgetLedger ledger(1000ULL);
  CHECK(ledger.enabled() && ledger.budget_bytes() == 1000ULL && ledger.used_bytes() == 0ULL, "budget initialized");
  CHECK(ledger.fits_total(1000ULL) && !ledger.fits_total(1001ULL), "fits_total boundary");
  CHECK(ledger.fits_without_eviction(1000ULL) && !ledger.fits_without_eviction(1001ULL),
        "fits_without_eviction empty boundary");

  ledger.charge(600ULL);
  CHECK(ledger.used_bytes() == 600ULL, "charge 600");
  CHECK(ledger.fits_without_eviction(400ULL) && !ledger.fits_without_eviction(401ULL),
        "fits_without_eviction after charge");

  /* Overflow saturation on charge and underflow clamp on release. */
  ledger.charge(kMax);
  CHECK(ledger.used_bytes() == kMax, "charge saturates at UINT64_MAX");
  CHECK(!ledger.fits_without_eviction(1ULL), "over-budget ledger reports no fit without eviction");
  ledger.release(kMax);
  CHECK(ledger.used_bytes() == 0ULL, "release exact max clears to 0");
  ledger.charge(50ULL);
  ledger.release(200ULL);
  CHECK(ledger.used_bytes() == 0ULL, "release beyond used_bytes clamps to 0");

  /* Monotonic ticks and saturating hit/tokens_saved counters. */
  CHECK(ledger.next_tick() == 1ULL && ledger.next_tick() == 2ULL, "monotonic ticks");
  ledger.record_hit(kMax - 5ULL);
  ledger.record_hit(100ULL);
  CHECK(ledger.hits() == 2ULL && ledger.tokens_saved() == kMax, "tokens_saved saturates cleanly");
  ledger.record_miss();
  CHECK(ledger.misses() == 1ULL, "miss recorded");
}

void test_persistent_cache_hygiene() {
  /* 1. When LOOM_CACHE_DIR, XDG_CACHE_HOME, and HOME are all unset, loom_cache_root() MUST return empty
   *    (never silently fall back to shared /tmp). */
  auto save_env = [](const char* k) -> std::pair<bool, std::string> {
    const char* v = std::getenv(k);
    return {v != nullptr, v ? std::string(v) : std::string()};
  };
  auto restore_env = [](const char* k, const std::pair<bool, std::string>& saved) {
    if (saved.first) ::setenv(k, saved.second.c_str(), 1);
    else ::unsetenv(k);
  };

  const auto saved_loom = save_env("LOOM_CACHE_DIR");
  const auto saved_xdg = save_env("XDG_CACHE_HOME");
  const auto saved_home = save_env("HOME");
  ::unsetenv("LOOM_CACHE_DIR");
  ::unsetenv("XDG_CACHE_HOME");
  ::unsetenv("HOME");
  CHECK(loom::memory::loom_cache_root().empty(),
        "loom_cache_root returns empty when LOOM_CACHE_DIR/XDG_CACHE_HOME/HOME are unset");
  {
    loom::runtime::TuningConfig tc{};
    tc.cache_dir = "/tmp/loom_scoped_cache_root_check";
    loom::runtime::ScopedTuningConfig guard(tc);
    CHECK(loom::memory::loom_cache_root() == "/tmp/loom_scoped_cache_root_check",
          "loom_cache_root honors active ScopedTuningConfig::cache_dir");
  }
  restore_env("LOOM_CACHE_DIR", saved_loom);
  restore_env("XDG_CACHE_HOME", saved_xdg);
  restore_env("HOME", saved_home);

  /* 2. Persistent hotset, radix L3, engram map, and expert hotness profile files MUST be created with
   *    restrictive 0600 permissions, private 0700 new parent dirs, and magic/geometry/CRC32 load validation. */
  const std::string base =
      loom::pal::temp_dir() + "/loom_test_cache_hygiene_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(base, ec);
  std::filesystem::create_directories(base, ec);

  /* 2a. HotSetTracker parent directory creation (0700) + 0600 file + CRC32 tamper rejection. */
  const std::string hs_dir = base + "/nested_hotset";
  const std::string hs_path = hs_dir + "/hotset.bin";
  CHECK(loom::memory::ensure_cache_parent_dir(hs_path), "ensure_cache_parent_dir creates nested dir");
  loom::memory::HotSetTracker ht;
  ht.init(2u, 4u, hs_path, true);
  ht.record_warmup_batch(4u, {{0u, 1u, 0}});
  CHECK(ht.save(), "hotset save succeeds");
  struct stat st{};
  CHECK(::stat(hs_dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700,
        "new hotset parent directory created with 0700 permissions");
  CHECK(::stat(hs_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
        "hotset cache file created with 0600 permissions");
  {
    loom::memory::HotSetTracker ht_ok;
    ht_ok.init(2u, 4u, hs_path, true);
    CHECK(ht_ok.load() && ht_ok.expert_heat(0u, 1u) > 0.0f, "valid hotset file loads cleanly");
    loom::memory::HotSetTracker ht_wrong_geom;
    ht_wrong_geom.init(3u, 4u, hs_path, true);
    CHECK(!ht_wrong_geom.load(), "hotset geometry mismatch rejected");
    std::fstream fs(hs_path, std::ios::binary | std::ios::in | std::ios::out);
    fs.seekp(0, std::ios::end);
    const auto end_pos = fs.tellp();
    fs.seekp(end_pos - std::streamoff{1});
    char b = 0;
    fs.read(&b, 1);
    b ^= 0x01;
    fs.seekp(end_pos - std::streamoff{1});
    fs.write(&b, 1);
    fs.flush();
    loom::memory::HotSetTracker ht_bad_crc;
    ht_bad_crc.init(2u, 4u, hs_path, true);
    CHECK(!ht_bad_crc.load(), "hotset payload CRC32 tamper rejected");
  }

  /* 2b. Engram token map v2: 0600 permissions + trailing CRC32 tamper rejection. */
  const std::string eng_path = base + "/engram/map.bin";
  const std::vector<int32_t> eng_lookup = {0, 1, 1, 0};
  const auto eng_bytes = loom::engram::serialize_engram_token_map(4u, 2u, eng_lookup);
  CHECK(loom::memory::atomic_write_cache_file(eng_path, eng_bytes.data(), eng_bytes.size()),
        "engram cache file written atomically");
  CHECK(::stat(eng_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
        "engram cache file created with 0600 permissions");
  {
    loom::engram::TokenMapResult loaded{};
    CHECK(loom::engram::load_engram_token_map_file(eng_path, 4u, 2, loaded) && loaded.lookup == eng_lookup,
          "valid v2 engram token map loads cleanly");
    std::fstream fs(eng_path, std::ios::binary | std::ios::in | std::ios::out);
    fs.seekp(16, std::ios::beg);
    uint8_t flipped = 0xFFu;
    fs.write(reinterpret_cast<const char*>(&flipped), 1);
    fs.flush();
    loom::engram::TokenMapResult bad_loaded{};
    CHECK(!loom::engram::load_engram_token_map_file(eng_path, 4u, 2, bad_loaded),
          "tampered v2 engram token map rejected by CRC32");
  }

  /* 2c. GpuExpertCache hotness profile: 0600 permissions + forged-size header rejection. */
  {
    const std::string prof_path = base + "/prof/shuttle_experts.prof";
    loom::blocks::GpuExpertCache ecache;
    CHECK(ecache.init(2u, 4u, 256, 256, 8u, nullptr, /*explicit_slots=*/0), "cpu-safe zero-slot GpuExpertCache init");
    ecache.commit_touch(0u, 2u, 3.0f);
    CHECK(ecache.save_hotness_profile(prof_path), "save_hotness_profile succeeds");
    CHECK(::stat(prof_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
          "hotness profile created with 0600 permissions");
    std::vector<loom::blocks::GpuExpertCache::HotnessEntry> entries;
    CHECK(ecache.read_hotness_profile_entries(prof_path, entries) && entries.size() == 1u &&
              entries[0].layer_id == 0u && entries[0].expert_id == 2u,
          "saved hotness profile round-trips cleanly");
    /* Truncate 1 byte off payload -> exact file size check rejects cleanly without OOM/UB. */
    std::filesystem::resize_file(prof_path, std::filesystem::file_size(prof_path) - 1u, ec);
    CHECK(!ecache.read_hotness_profile_entries(prof_path, entries),
          "truncated hotness profile rejected cleanly");
  }

  /* 2d. Radix L3 persistent store permissions + slot token-hash tamper + header CRC32 tampering detection. */
  const std::string l3_dir = base + "/radix_l3";
  loom::blocks::KvPrefixCache rcache;
  rcache.init(/*num_swa=*/1u, /*num_dsa=*/1u, /*kv_rank=*/32u, /*rope_dim=*/16u, /*compress_ratio=*/4u,
              /*budget_bytes=*/1024ULL * 1024ULL, /*lowbit_mode=*/false);
  CHECK(rcache.enable_l3_persistence(l3_dir, 1024ULL * 1024ULL, /*model_tag=*/0xCAFEBABEULL),
        "radix L3 persistence init");
  const std::string l3_file = l3_dir + "/shuttle_prefix_l3.bin";
  struct stat l3st{};
  CHECK(::stat(l3_file.c_str(), &l3st) == 0 && (l3st.st_mode & 0777) == 0600,
        "radix L3 cache file created with 0600 permissions");

  /* Insert one block and close, then tamper slot tokens -> slot hash validation rejects forged slot! */
  int32_t toks[16];
  for (int i = 0; i < 16; ++i) toks[i] = i + 1;
  const auto hashes = loom::blocks::KvPrefixCache::compute_block_hashes(toks, 16u);
  auto blk = std::make_unique<loom::blocks::KvPrefixCache::Block>();
  blk->hash = hashes[0];
  blk->parent_hash = 0ULL;
  blk->depth = 0u;
  for (int i = 0; i < 16; ++i) blk->tokens[i] = toks[i];
  blk->payload.assign(rcache.layout().total_payload_bytes, 0x5Au);
  CHECK(rcache.insert_block(std::move(blk)), "insert block into radix cache");
  rcache.flush_l3();
  rcache.reset();

  {
    /* Tamper tokens[0] inside slot 0 header (offset 4096 + 40) while leaving file header intact. */
    std::fstream fs(l3_file, std::ios::binary | std::ios::in | std::ios::out);
    CHECK(fs.is_open(), "open radix L3 file for slot token tamper");
    int32_t forged_tok = 99999;
    fs.seekp(4096 + 40, std::ios::beg);
    fs.write(reinterpret_cast<const char*>(&forged_tok), sizeof(forged_tok));
  }
  {
    loom::blocks::KvPrefixCache rcache_slot_check;
    rcache_slot_check.init(1u, 1u, 32u, 16u, 4u, 1024ULL * 1024ULL, false);
    CHECK(rcache_slot_check.enable_l3_persistence(l3_dir, 1024ULL * 1024ULL, 0xCAFEBABEULL),
          "radix L3 reopens with intact file header");
    CHECK(rcache_slot_check.l3_persisted_blocks() == 0ULL,
          "forged L3 slot header rejected by token-hash validation");
    rcache_slot_check.reset();
  }

  /* Now tamper header_crc32 and verify clean rebuild (0 restored blocks). */
  {
    std::fstream fs(l3_file, std::ios::binary | std::ios::in | std::ios::out);
    CHECK(fs.is_open(), "open radix L3 file for CRC tamper");
    uint32_t bad_crc = 0xDEADBEEFu;
    fs.seekp(12, std::ios::beg);
    fs.write(reinterpret_cast<const char*>(&bad_crc), sizeof(bad_crc));
  }
  loom::blocks::KvPrefixCache rcache2;
  rcache2.init(1u, 1u, 32u, 16u, 4u, 1024ULL * 1024ULL, false);
  CHECK(rcache2.enable_l3_persistence(l3_dir, 1024ULL * 1024ULL, 0xCAFEBABEULL),
        "corrupted header cleanly reinitializes radix L3 store");
  CHECK(rcache2.l3_persisted_blocks() == 0ULL, "tampered header_crc32 rejects stale L3 blocks");
  rcache2.reset();

  std::filesystem::remove_all(base, ec);
}

}  // namespace

int main() {
  test_scoped_suppress_flag();
  test_publish_prefix_best_effort();
  test_publish_prefix_status_best_effort();
  test_prefix_budget_ledger();
  test_persistent_cache_hygiene();

  if (g_failures > 0) {
    std::fprintf(stderr, "[test_kv_prefix_cache] FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("[test_kv_prefix_cache] ALL PASSED\n");
  return 0;
}
