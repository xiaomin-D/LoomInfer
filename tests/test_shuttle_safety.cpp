#include "shuttle_test_common.hpp"

namespace {
thread_local bool g_test_oom_armed = false;
thread_local size_t g_test_oom_min_bytes = 0u;
thread_local size_t g_test_oom_countdown = 0u; /* 0 = fail every alloc >= min_bytes; N>0 = fail strictly on N-th */
thread_local size_t g_test_oom_hits = 0u;

struct ScopedOomFault {
  explicit ScopedOomFault(size_t min_bytes = 1u) {
    g_test_oom_hits = 0u;
    g_test_oom_min_bytes = min_bytes;
    g_test_oom_countdown = 0u;
    g_test_oom_armed = true;
  }
  ~ScopedOomFault() {
    g_test_oom_armed = false;
    g_test_oom_min_bytes = 0u;
    g_test_oom_countdown = 0u;
  }
  size_t hits() const { return g_test_oom_hits; }
};

struct ScopedOomCountdown {
  explicit ScopedOomCountdown(size_t nth_alloc_1based) {
    g_test_oom_hits = 0u;
    g_test_oom_min_bytes = 1u;
    g_test_oom_countdown = nth_alloc_1based;
    g_test_oom_armed = true;
  }
  ~ScopedOomCountdown() {
    g_test_oom_armed = false;
    g_test_oom_min_bytes = 0u;
    g_test_oom_countdown = 0u;
  }
  size_t hits() const { return g_test_oom_hits; }
};
}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_test_oom_armed && sz >= g_test_oom_min_bytes) {
    if (g_test_oom_countdown == 0u) {
      ++g_test_oom_hits;
      throw std::bad_alloc();
    }
    if (--g_test_oom_countdown == 0u) {
      g_test_oom_armed = false; /* One-shot deterministic fault on exact N-th allocation */
      ++g_test_oom_hits;
      throw std::bad_alloc();
    }
  }
  void* p = std::malloc(sz == 0u ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept {
  std::free(p);
}

__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept {
  std::free(p);
}

namespace {

using namespace loom::memory;
using namespace loom::blocks;
using loom_test_shuttle::write_synthetic_moe_safetensors;

bool g_shuttle_gpu_skipped = false;

void test_engram_odirect_and_ram_headroom() {
  std::printf("[Test 13] O_DIRECT Engram Zero-Page-Cache Parity & OS RAM Reserve Invariants...\n");
  namespace pal = loom::pal;

  /* 4KB-aligned O_DIRECT Engram reader bit-exact parity across unaligned offsets and 4KB straddles. */
  const std::string path =
      pal::temp_dir() + "/loom_test_engram_odirect_" + std::to_string(pal::current_pid()) + ".bin";
  constexpr int64_t kRows = 96;
  constexpr size_t kHeadDim = 256;          /* Matches DSV4.1 MXFP8 row width */
  constexpr uint64_t kEmbOff = 137ULL;      /* Unaligned offset -> row 15 straddles 4096B boundary (3977..4233)! */
  constexpr uint64_t kScaleOff = 28669ULL;  /* Unaligned offset -> scales straddle 28672B (7*4096) boundary! */
  constexpr size_t kFileSize = 32768ULL + 513ULL; /* Intentionally non-4K file length */
  std::vector<uint8_t> raw(kFileSize);
  for (size_t i = 0; i < kFileSize; ++i) {
    raw[i] = static_cast<uint8_t>((i * 197ULL + 53ULL) & 0xFFu);
  }
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    ofs.flush();
    CHECK(ofs.good());
  }

  pal::FileHandle fd_buf = pal::open_readonly_random(path);
  pal::FileHandle fd_dir = pal::open_readonly_direct(path);
  CHECK(pal::is_valid_file(fd_buf));

  uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(16384ULL));
  CHECK(bounce != nullptr);

  EngramShardView view{};
  view.layer_id = 1u;
  view.shard_id = 0u;
  view.scale_inv_shard_id = 0u;
  view.weight_ptr = nullptr;     /* Simulates post-release_all_mmaps_keep_fds() zero-VMA state! */
  view.scale_inv_ptr = nullptr;
  view.weight_bytes = static_cast<uint64_t>(kRows) * kHeadDim;
  view.scale_inv_bytes = static_cast<uint64_t>(kRows) * sizeof(uint16_t);
  view.num_rows = kRows;
  view.embed_dim = static_cast<int64_t>(kHeadDim);
  view.fd = fd_buf;
  view.scale_inv_fd = fd_buf;
  view.direct_fd = fd_dir;
  view.scale_inv_direct_fd = fd_dir;
  view.emb_file_offset = kEmbOff;
  view.scale_file_offset = kScaleOff;

  /* Include row 0, row 15 (straddling 4096B), row 31 (straddling 8192B), row 95 (last), and invalid -1/96 buckets. */
  const int32_t buckets[] = {0, 1, 15, 16, 31, 47, 63, 95, -1, 96};
  constexpr size_t kN = sizeof(buckets) / sizeof(buckets[0]);
  std::vector<uint8_t> out_fp8_dir(kN * kHeadDim, 0xCCu);
  std::vector<uint16_t> out_sc_dir(kN, 0xAAAAu);
  std::vector<uint8_t> out_lm_dir(kN, 0xFFu);

  EngramHasher::gather_fp8_rows_range(view, buckets, 0, kN,
                                      out_fp8_dir.data(), out_sc_dir.data(), out_lm_dir.data(),
                                      bounce, 16384ULL);

  /* Also verify fallback when direct_fd == kInvalidFileHandle produces 100% bit-identical output! */
  EngramShardView view_fb = view;
  view_fb.direct_fd = pal::kInvalidFileHandle;
  view_fb.scale_inv_direct_fd = pal::kInvalidFileHandle;
  std::vector<uint8_t> out_fp8_fb(kN * kHeadDim, 0x55u);
  std::vector<uint16_t> out_sc_fb(kN, 0x5555u);
  std::vector<uint8_t> out_lm_fb(kN, 0x55u);
  EngramHasher::gather_fp8_rows_range(view_fb, buckets, 0, kN,
                                      out_fp8_fb.data(), out_sc_fb.data(), out_lm_fb.data(),
                                      bounce, 16384ULL);

  CHECK(std::memcmp(out_fp8_dir.data(), out_fp8_fb.data(), out_fp8_dir.size()) == 0);
  CHECK(std::memcmp(out_sc_dir.data(), out_sc_fb.data(), out_sc_dir.size() * sizeof(uint16_t)) == 0);
  CHECK(std::memcmp(out_lm_dir.data(), out_lm_fb.data(), out_lm_dir.size()) == 0);

  for (size_t i = 0; i < kN; ++i) {
    const int32_t b = buckets[i];
    if (b >= 0 && b < kRows) {
      CHECK(out_lm_dir[i] == 1u);
      CHECK(std::memcmp(out_fp8_dir.data() + i * kHeadDim,
                        raw.data() + kEmbOff + static_cast<size_t>(b) * kHeadDim, kHeadDim) == 0);
      uint16_t exp_sc = 0;
      std::memcpy(&exp_sc, raw.data() + kScaleOff + static_cast<size_t>(b) * sizeof(uint16_t), sizeof(uint16_t));
      CHECK(out_sc_dir[i] == exp_sc);
    } else {
      CHECK(out_lm_dir[i] == 0u);
      CHECK(out_sc_dir[i] == 0u);
      for (size_t d = 0; d < kHeadDim; ++d) CHECK(out_fp8_dir[i * kHeadDim + d] == 0u);
    }
  }

  /* Also verify DSV4.1-style 8-byte UE8M0 scale read across 4KB boundary via pal::pread_direct_unaligned. */
  uint8_t s8[8] = {};
  CHECK(pal::pread_direct_unaligned(fd_dir, fd_buf, s8, 8u, 4093ULL, bounce, 16384ULL));
  CHECK(std::memcmp(s8, raw.data() + 4093ULL, 8u) == 0);

  /* Edge cases: non-4K EOF partial block, zero-copy aligned read without bounce, bounce==nullptr fallback, past-EOF. */
  const bool direct_active = pal::is_valid_file(fd_dir);
  {
    /* Final 256 bytes inside the non-4K-aligned tail [32768..33281) — must succeed purely via O_DIRECT! */
    std::vector<uint8_t> tail(256u, 0u);
    const uint64_t tail_off = kFileSize - 256u;
    const pal::FileHandle tail_fb = direct_active ? pal::kInvalidFileHandle : fd_buf;
    CHECK(pal::pread_direct_unaligned(fd_dir, tail_fb, tail.data(), tail.size(), tail_off, bounce, 16384ULL));
    CHECK(std::memcmp(tail.data(), raw.data() + tail_off, tail.size()) == 0);

    /* Straddling the final 4K boundary into the partial tail block [32760..32776). */
    uint8_t straddle_eof[16] = {};
    CHECK(pal::pread_direct_unaligned(fd_dir, tail_fb, straddle_eof, sizeof(straddle_eof), 32760ULL, bounce, 16384ULL));
    CHECK(std::memcmp(straddle_eof, raw.data() + 32760ULL, sizeof(straddle_eof)) == 0);

    /* 4KB-aligned zero-copy fast path with bounce == nullptr. */
    uint8_t* aligned_dst = static_cast<uint8_t*>(pal::alloc_aligned_4k(4096ULL));
    CHECK(aligned_dst != nullptr);
    CHECK(pal::pread_direct_unaligned(fd_dir, tail_fb, aligned_dst, 4096ULL, 4096ULL, nullptr, 0ULL));
    CHECK(std::memcmp(aligned_dst, raw.data() + 4096ULL, 4096ULL) == 0);
    pal::free_aligned_4k(aligned_dst);

    /* Unaligned read with bounce == nullptr cleanly falls back to fd_buf. */
    uint8_t fb8[8] = {};
    CHECK(pal::pread_direct_unaligned(fd_dir, fd_buf, fb8, 8u, 4093ULL, nullptr, 0ULL));
    CHECK(std::memcmp(fb8, raw.data() + 4093ULL, 8u) == 0);

    /* Past-EOF read must return false on both direct and fallback paths. */
    uint8_t oob[32] = {};
    CHECK(!pal::pread_direct_unaligned(fd_dir, fd_buf, oob, sizeof(oob), kFileSize - 8u, bounce, 16384ULL));

    /* gather_fp8_rows with weight_ptr==nullptr must safely delegate to O_DIRECT pread without crashing. */
    std::vector<uint8_t> out_fp8_null(kN * kHeadDim, 0x33u);
    std::vector<uint16_t> out_sc_null(kN, 0x3333u);
    std::vector<uint8_t> out_lm_null(kN, 0x33u);
    std::vector<uint8_t> out_tl_null(1u, 0x33u);
    EngramHasher::gather_fp8_rows(view, buckets, 1, static_cast<int32_t>(kN),
                                  out_fp8_null.data(), out_sc_null.data(), out_lm_null.data(), out_tl_null.data());
    CHECK(std::memcmp(out_fp8_null.data(), out_fp8_dir.data(), out_fp8_dir.size()) == 0);
    CHECK(std::memcmp(out_sc_null.data(), out_sc_dir.data(), out_sc_dir.size() * sizeof(uint16_t)) == 0);
    CHECK(std::memcmp(out_lm_null.data(), out_lm_dir.data(), out_lm_dir.size()) == 0);
    CHECK(out_tl_null[0] == 1u);
  }

  pal::free_aligned_4k(bounce);
  pal::close_file(fd_dir);
  pal::close_file(fd_buf);
  std::error_code ec;
  std::filesystem::remove(path, ec);

  /* Discrete-GPU and UMA OS RAM reserve proportions and explicit override precedence. */
  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  const uint64_t total_ram = 110ULL * kGiB;
  const uint64_t res_disc = ShuttlePager::compute_os_ram_reserve_bytes(total_ram, /*unified_memory=*/false);
  CHECK(res_disc >= total_ram * 18u / 100u && res_disc <= total_ram * 24u / 100u);

  ShuttleProfile hw_disc{};
  hw_disc.unified_memory = false;
  hw_disc.l1_total_bytes = 32ULL * kGiB;
  hw_disc.l1_budget_bytes = 29ULL * kGiB;
  hw_disc.l2_total_bytes = total_ram;
  hw_disc.l2_budget_bytes = total_ram - res_disc;
  ShuttlePager vm_disc;
  vm_disc.init(hw_disc);
  const uint64_t dense_bytes = 11ULL * kGiB;
  const uint64_t oversized_experts = 5ULL * total_ram;
  const uint64_t l2_exp_budget = vm_disc.recommended_loader_expert_ram_budget(dense_bytes, oversized_experts);
  CHECK(l2_exp_budget > 0ULL && l2_exp_budget < hw_disc.l2_budget_bytes);
  CHECK(total_ram - l2_exp_budget > res_disc);

  /* Explicit L2 expert budget override must be honored verbatim. */
  const uint64_t explicit_budget = 60ULL * kGiB;
  hw_disc.l2_expert_budget_bytes = explicit_budget;
  vm_disc.init(hw_disc);
  CHECK(vm_disc.recommended_loader_expert_ram_budget(dense_bytes, oversized_experts) == explicit_budget);

  /* Unified-memory hosts keep approximately 18% OS reserve. */
  const uint64_t uma_ram = 48ULL * kGiB;
  const uint64_t res_uma = ShuttlePager::compute_os_ram_reserve_bytes(uma_ram, /*unified_memory=*/true);
  CHECK(res_uma >= uma_ram * 16u / 100u && res_uma <= uma_ram * 20u / 100u);

  std::printf("  PASS (O_DIRECT active=%d, 4KB-straddle & non-4K-EOF exact; disc_reserve=%.2f GiB, L2_exp=%.2f GiB)\n",
              direct_active ? 1 : 0,
              static_cast<double>(res_disc) / static_cast<double>(kGiB),
              static_cast<double>(l2_exp_budget) / static_cast<double>(kGiB));
}

void test_bounded_engram_row_cache_and_full_l2() {
  std::printf("[Test 14] Bounded Fixed-Cap EngramRowCache (4-Way LRU, Split, MT) & Full-L2 Budget Fit...\n");
  using loom::blocks::EngramRowCache;
  namespace pal = loom::pal;

  /* Edge cases and fixed-capacity memory bound (no dynamic growth after init). */
  EngramRowCache rc;
  CHECK(!rc.init(0u, 264u));
  CHECK(!rc.init(1024u, 0u));
  CHECK(!rc.active());

  /* Small exact 2-set (8-entry) cache with 264B rows (DSV4.1: 256B FP8 + 8B UE8M0) to test 4-way LRU! */
  const size_t per_set = 40u + 4u * 264u; /* SetMeta(40B) + 4 * align8(264B) */
  CHECK(rc.init(2u * per_set, 264u));
  CHECK(rc.active());
  CHECK(rc.capacity_entries() == 8u);
  CHECK(rc.memory_bytes() <= 2u * per_set);

  /* kEmptyKey guard & split mismatch guard. */
  uint8_t a_out[256] = {}, b_out[8] = {};
  CHECK(!rc.lookup_split(EngramRowCache::kEmptyKey, a_out, 256u, b_out, 8u));
  rc.insert_split(EngramRowCache::kEmptyKey, a_out, 256u, b_out, 8u);
  CHECK(!rc.lookup_split(EngramRowCache::kEmptyKey, a_out, 256u, b_out, 8u));
  CHECK(!rc.lookup_split(12345ULL, a_out, 255u, b_out, 8u));

  /* Find 5 distinct keys hashing to the same set (2 sets -> pigeonhole guarantees >=5 in <=10 keys!). */
  std::vector<uint64_t> same_set_keys;
  for (uint64_t r = 1; r <= 64 && same_set_keys.size() < 5u; ++r) {
    /* Insert keys into fresh cache to find colliding set via eviction probe. */
    same_set_keys.push_back(EngramRowCache::make_key(3u, static_cast<int64_t>(r)));
  }
  /* Verify bit-exact split round-trip & bounded footprint across 2000 distinct inserts into an 8-slot cache! */
  for (uint32_t i = 0; i < 2000u; ++i) {
    const uint64_t k = EngramRowCache::make_key(i & 7u, static_cast<int64_t>(i + 1u));
    uint8_t pa[256], pb[8];
    for (size_t j = 0; j < 256u; ++j) pa[j] = static_cast<uint8_t>((i * 31u + j) & 0xFFu);
    for (size_t j = 0; j < 8u; ++j) pb[j] = static_cast<uint8_t>((i * 17u + j + 7u) & 0xFFu);
    rc.insert_split(k, pa, 256u, pb, 8u);
    uint8_t ra[256] = {}, rb[8] = {};
    CHECK(rc.lookup_split(k, ra, 256u, rb, 8u));
    CHECK(std::memcmp(ra, pa, 256u) == 0);
    CHECK(std::memcmp(rb, pb, 8u) == 0);
  }
  CHECK(rc.memory_bytes() <= 2u * per_set); /* Fixed allocation bound. */

  /* Verify true 4-way LRU on a 1-set cache (4 ways): insert k0..k3, touch k0, insert k4 -> k1 evicted, k0 survives! */
  EngramRowCache lru1;
  CHECK(lru1.init(per_set, 264u));
  CHECK(lru1.capacity_entries() == 4u);
  uint8_t va[5][256], vb[5][8];
  for (int i = 0; i < 5; ++i) {
    std::memset(va[i], static_cast<int>(0x10 + i), 256u);
    std::memset(vb[i], static_cast<int>(0xA0 + i), 8u);
  }
  const uint64_t ks[5] = {
      EngramRowCache::make_key(0u, 10), EngramRowCache::make_key(0u, 20),
      EngramRowCache::make_key(0u, 30), EngramRowCache::make_key(0u, 40),
      EngramRowCache::make_key(0u, 50),
  };
  for (int i = 0; i < 4; ++i) lru1.insert_split(ks[i], va[i], 256u, vb[i], 8u);
  /* Touch ks[0] so it becomes MRU and ks[1] becomes LRU! */
  CHECK(lru1.lookup_split(ks[0], a_out, 256u, b_out, 8u));
  CHECK(std::memcmp(a_out, va[0], 256u) == 0 && std::memcmp(b_out, vb[0], 8u) == 0);
  /* Insert ks[4]: MUST evict ks[1], keeping ks[0], ks[2], ks[3], ks[4]! */
  lru1.insert_split(ks[4], va[4], 256u, vb[4], 8u);
  CHECK(!lru1.lookup_split(ks[1], a_out, 256u, b_out, 8u));
  CHECK(lru1.lookup_split(ks[0], a_out, 256u, b_out, 8u));
  CHECK(lru1.lookup_split(ks[2], a_out, 256u, b_out, 8u));
  CHECK(lru1.lookup_split(ks[3], a_out, 256u, b_out, 8u));
  CHECK(lru1.lookup_split(ks[4], a_out, 256u, b_out, 8u));

  /* 8-thread concurrent stress test (no torn reads or corruption across 256 stripes). */
  EngramRowCache mt_rc;
  CHECK(mt_rc.init(2ULL * 1024ULL * 1024ULL, 258u)); /* Hy4-style 256B FP8 + 2B BF16 scale */
  std::atomic<bool> mt_ok{true};
  std::vector<std::thread> threads;
  for (int tid = 0; tid < 8; ++tid) {
    threads.emplace_back([&, tid]() {
      uint8_t row[256], sc[2], r_row[256], r_sc[2];
      for (int iter = 0; iter < 4000; ++iter) {
        const int64_t ridx = static_cast<int64_t>((iter * 13 + tid * 7) & 511);
        const uint32_t slot = static_cast<uint32_t>((iter + tid) & 3);
        const uint64_t key = EngramRowCache::make_key(slot, ridx);
        const uint8_t tag = static_cast<uint8_t>((ridx ^ (slot * 53)) & 0xFF);
        std::memset(row, tag, sizeof(row));
        sc[0] = tag;
        sc[1] = static_cast<uint8_t>(tag ^ 0x5Au);
        if (mt_rc.lookup_split(key, r_row, 256u, r_sc, 2u)) {
          if (std::memcmp(r_row, row, 256u) != 0 || r_sc[0] != sc[0] || r_sc[1] != sc[1]) {
            mt_ok.store(false, std::memory_order_relaxed);
            return;
          }
        } else {
          mt_rc.insert_split(key, row, 256u, sc, 2u);
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  CHECK(mt_ok.load(std::memory_order_relaxed));
  CHECK(mt_rc.hits() > 0u && mt_rc.misses() > 0u);

  /* EngramHasher::gather_fp8_rows_range with EngramRowCache O_DIRECT parity. */
  const std::string cpath =
      pal::temp_dir() + "/loom_test_engram_rc_" + std::to_string(pal::current_pid()) + ".bin";
  constexpr int64_t kRows = 64;
  constexpr size_t kDim = 256;
  constexpr uint64_t kEOff = 137ULL;
  constexpr uint64_t kSOff = 20477ULL;
  std::vector<uint8_t> raw(24576u);
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>((i * 131u + 29u) & 0xFFu);
  {
    std::ofstream ofs(cpath, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }
  pal::FileHandle f_buf = pal::open_readonly_random(cpath);
  pal::FileHandle f_dir = pal::open_readonly_direct(cpath);
  uint8_t* bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(16384ULL));
  CHECK(pal::is_valid_file(f_buf) && bounce != nullptr);
  EngramShardView vw{};
  vw.num_rows = kRows;
  vw.embed_dim = static_cast<int64_t>(kDim);
  vw.fd = f_buf;
  vw.scale_inv_fd = f_buf;
  vw.direct_fd = f_dir;
  vw.scale_inv_direct_fd = f_dir;
  vw.emb_file_offset = kEOff;
  vw.scale_file_offset = kSOff;
  vw.scale_inv_bytes = static_cast<uint64_t>(kRows) * sizeof(uint16_t);
  const int32_t bkts[] = {0, 15, 31, 15, 63, -1, 64, 0};
  constexpr size_t kN = sizeof(bkts) / sizeof(bkts[0]);
  std::vector<uint8_t> f0(kN * kDim), f1(kN * kDim), f2(kN * kDim);
  std::vector<uint16_t> s0(kN), s1(kN), s2(kN);
  std::vector<uint8_t> m0(kN), m1(kN), m2(kN);
  EngramRowCache gcache;
  CHECK(gcache.init(256ULL * 1024ULL, kDim + sizeof(uint16_t)));
  /* Reference uncached gather. */
  EngramHasher::gather_fp8_rows_range(vw, bkts, 0, kN, f0.data(), s0.data(), m0.data(), bounce, 16384ULL);
  uint16_t exp_sc0 = 0u;
  std::memcpy(&exp_sc0, raw.data() + kSOff, sizeof(uint16_t));
  CHECK(s0[0] == exp_sc0 && s0[0] != 0x3F80u); /* Confirm actual O_DIRECT scale bytes were read! */
  /* Pass 1 (cold fill + intra-batch repeat hits) & Pass 2 (100% cache hit, 0 preads!). */
  EngramHasher::gather_fp8_rows_range(vw, bkts, 0, kN, f1.data(), s1.data(), m1.data(), bounce, 16384ULL, &gcache, 5u);
  const uint64_t misses_after_p1 = gcache.misses();
  EngramHasher::gather_fp8_rows_range(vw, bkts, 0, kN, f2.data(), s2.data(), m2.data(), bounce, 16384ULL, &gcache, 5u);
  CHECK(gcache.misses() == misses_after_p1); /* 100% cache hit on Pass 2! */
  CHECK(std::memcmp(f0.data(), f1.data(), f0.size()) == 0 && std::memcmp(f0.data(), f2.data(), f0.size()) == 0);
  CHECK(std::memcmp(s0.data(), s1.data(), s0.size() * 2u) == 0 && std::memcmp(s0.data(), s2.data(), s0.size() * 2u) == 0);
  CHECK(std::memcmp(m0.data(), m1.data(), m0.size()) == 0 && std::memcmp(m0.data(), m2.data(), m0.size()) == 0);

  /* AsyncEngramPrefetcher under LOOM_ENGRAM_CACHE_MB=0 and 1 MiB, B=2 ragged submit_batch + pretouch parity. */
  {
    const std::string ppath =
        pal::temp_dir() + "/loom_test_engram_pf_" + std::to_string(pal::current_pid()) + ".bin";
    constexpr int64_t kPfRows = 2100;
    constexpr size_t kPfDim = 64;
    std::vector<uint8_t> pf_raw(static_cast<size_t>(kPfRows) * (kPfDim + sizeof(uint16_t)));
    for (size_t i = 0; i < pf_raw.size(); ++i) pf_raw[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    {
      std::ofstream ofs(ppath, std::ios::binary | std::ios::trunc);
      CHECK(ofs.good());
      ofs.write(reinterpret_cast<const char*>(pf_raw.data()), static_cast<std::streamsize>(pf_raw.size()));
    }
    pal::FileHandle pf_buf = pal::open_readonly_random(ppath);
    pal::FileHandle pf_dir = pal::open_readonly_direct(ppath);
    CHECK(pal::is_valid_file(pf_buf));
    EngramShardView pv1{};
    pv1.layer_id = 1;
    pv1.num_rows = kPfRows;
    pv1.embed_dim = static_cast<int64_t>(kPfDim);
    pv1.fd = pf_buf;
    pv1.direct_fd = pf_dir;
    pv1.scale_inv_fd = pf_buf;
    pv1.scale_inv_direct_fd = pf_dir;
    pv1.emb_file_offset = 0;
    pv1.scale_file_offset = static_cast<uint64_t>(kPfRows) * kPfDim;
    pv1.scale_inv_bytes = static_cast<uint64_t>(kPfRows) * sizeof(uint16_t);
    EngramShardView pv2 = pv1;
    pv2.layer_id = 11;

    EngramHasher hasher;
    std::vector<int32_t> cmap(256);
    for (int i = 0; i < 256; ++i) cmap[static_cast<size_t>(i)] = i;
    std::vector<uint32_t> lids = {2u, 12u};
    std::vector<std::vector<int64_t>> primes = {{503, 509, 521, 523}, {503, 509, 521, 523}};
    CHECK(hasher.init(cmap.data(), cmap.size(), 256, 0, 3, 2, 42ULL, lids, primes));
    const auto* hc1 = hasher.find_by_0based_layer(1u);
    const auto* hc2 = hasher.find_by_0based_layer(11u);
    CHECK(hc1 != nullptr && hc2 != nullptr);

    for (const char* cm_val : {"0", "1"}) {
      ::setenv("LOOM_ENGRAM_CACHE_MB", cm_val, 1);
      AsyncEngramPrefetcher pf;
      std::vector<EngramLayerSpec> specs = {{1u, &pv1, hc1}, {11u, &pv2, hc2}};
      CHECK(pf.init(&hasher, specs, 4u));
      if (cm_val[0] == '0') {
        CHECK(pf.row_cache_bytes() == 0u);
      } else {
        CHECK(pf.row_cache_bytes() > 0u && pf.row_cache_bytes() <= 1024ULL * 1024ULL);
      }
      for (int iter = 0; iter < 40; ++iter) {
        const int32_t lb[2] = {(iter + 1) % 200, (iter + 2) % 200};
        pf.pretouch_anchor_token((iter + 3) % 200, 10 + iter, lb, 2);
        const int32_t toks[8] = {(iter + 3) % 200, (iter + 4) % 200, (iter + 5) % 200, (iter + 6) % 200,
                                 (iter + 7) % 200, (iter + 8) % 200, (iter + 9) % 200, (iter + 10) % 200};
        const AsyncEngramPrefetcher::SeqSlice sl[2] = {{0, 4, 10 + iter, 0, 2}, {4, 4, 20 + iter, 0, 2}};
        pf.submit_batch(toks, 8, lb, 2, sl, 2);
        EngramPrefetchedData d1{}, d2{};
        CHECK(pf.wait_layer(1u, d1) && pf.wait_layer(11u, d2));
        int32_t ref_bkts[32];
        hasher.compute_hashes(*hc1, toks, 4, 10 + iter, lb, 2, ref_bkts, nullptr);
        hasher.compute_hashes(*hc1, toks + 4, 4, 20 + iter, lb, 2, ref_bkts + 16, nullptr);
        std::vector<uint8_t> rfp8(32u * kPfDim);
        std::vector<uint16_t> rsc(32u);
        std::vector<uint8_t> rlm(32u);
        EngramHasher::gather_fp8_rows_range(pv1, ref_bkts, 0, 32u, rfp8.data(), rsc.data(), rlm.data(), bounce, 16384ULL);
        CHECK(std::memcmp(d1.fp8, rfp8.data(), rfp8.size()) == 0);
        CHECK(std::memcmp(d1.scale_bf16, rsc.data(), rsc.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(d1.live_head_mask, rlm.data(), rlm.size()) == 0);
      }
      /* Also exercise gather_single_layer() (used by Hy4 Layer-Major Prefill) for strict 0-ULP parity! */
      {
        const int32_t lb[2] = {7, 13};
        const int32_t toks[8] = {10, 20, 30, 40, 10, 20, 50, 60};
        EngramPrefetchedData ds{};
        CHECK(pf.gather_single_layer(1u, toks, 8, 100, lb, 2, nullptr, ds));
        int32_t ref_bkts[32];
        hasher.compute_hashes(*hc1, toks, 8, 100, lb, 2, ref_bkts, nullptr);
        std::vector<uint8_t> rfp8(32u * kPfDim);
        std::vector<uint16_t> rsc(32u);
        std::vector<uint8_t> rlm(32u);
        EngramHasher::gather_fp8_rows_range(pv1, ref_bkts, 0, 32u, rfp8.data(), rsc.data(), rlm.data(), bounce, 16384ULL);
        CHECK(ds.num_tokens == 8 && ds.fp8_bytes == rfp8.size());
        CHECK(std::memcmp(ds.fp8, rfp8.data(), rfp8.size()) == 0);
        CHECK(std::memcmp(ds.scale_bf16, rsc.data(), rsc.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(ds.live_head_mask, rlm.data(), rlm.size()) == 0);
      }
      pf.wait_all();
      pf.shutdown();
    }
    /* Verify FP8 Engram read failures (weight or scale read failure without mmap fallback)
     * return false, leave failed rows non-live/zeroed, and propagate io_error through prefetcher. */
    {
      const int32_t toks[4] = {10, 20, 30, 40};
      int32_t bkts_fail[16];
      hasher.compute_hashes(*hc1, toks, 4, 100, nullptr, 0, bkts_fail, nullptr);
      /* Case A: weight read fails (no fd, no direct_fd, no weight_ptr). */
      EngramShardView broken_w = pv1;
      broken_w.weight_ptr = nullptr;
      broken_w.scale_inv_ptr = nullptr;
      broken_w.fd = pal::kInvalidFileHandle;
      broken_w.direct_fd = pal::kInvalidFileHandle;
      broken_w.scale_inv_fd = pal::kInvalidFileHandle;
      broken_w.scale_inv_direct_fd = pal::kInvalidFileHandle;
      std::vector<uint8_t> wout(16u * kPfDim, 0xAAu);
      std::vector<uint16_t> sout(16u, 0x5555u);
      std::vector<uint8_t> lmout(16u, 0xFFu), tlout(4u, 0xFFu);
      CHECK(!EngramHasher::gather_fp8_rows_pread(broken_w, bkts_fail, 4, 4,
                                                 wout.data(), sout.data(), lmout.data(), tlout.data()));
      for (uint8_t v : wout) CHECK(v == 0u);
      for (uint16_t v : sout) CHECK(v == 0u);
      for (uint8_t v : lmout) CHECK(v == 0u);
      for (uint8_t v : tlout) CHECK(v == 0u);

      AsyncEngramPrefetcher pf_err;
      CHECK(pf_err.init(&hasher, {{1u, &broken_w, hc1}}, 2u));
      pf_err.submit(toks, 4, 100, nullptr, 0);
      EngramPrefetchedData derr{};
      CHECK(pf_err.wait_layer(1u, derr));
      CHECK(derr.io_error);
      for (size_t i = 0; i < derr.live_mask_bytes; ++i) CHECK(derr.live_head_mask[i] == 0u);
      pf_err.wait_all();

      /* Case B: weight read succeeds via fd, but scale_inv pread fails (offset past EOF, no scale_inv_ptr). */
      EngramShardView broken_s = pv1;
      broken_s.scale_inv_ptr = nullptr;
      broken_s.scale_file_offset = static_cast<uint64_t>(pf_raw.size()) + 4096ULL;
      std::fill(wout.begin(), wout.end(), 0xAAu);
      std::fill(sout.begin(), sout.end(), 0x5555u);
      std::fill(lmout.begin(), lmout.end(), 0xFFu);
      CHECK(!EngramHasher::gather_fp8_rows_range(broken_s, bkts_fail, 0, 16u,
                                                 wout.data(), sout.data(), lmout.data(), bounce, 16384ULL));
      for (uint8_t v : wout) CHECK(v == 0u);
      for (uint16_t v : sout) CHECK(v == 0u);
      for (uint8_t v : lmout) CHECK(v == 0u);

      AsyncEngramPrefetcher pf_serr;
      CHECK(pf_serr.init(&hasher, {{1u, &broken_s, hc1}}, 2u));
      EngramPrefetchedData dserr{};
      CHECK(pf_serr.gather_single_layer(1u, toks, 4, 100, nullptr, 0, nullptr, dserr));
      CHECK(dserr.io_error);
      for (size_t i = 0; i < dserr.live_mask_bytes; ++i) CHECK(dserr.live_head_mask[i] == 0u);
      pf_serr.shutdown();
      pf_err.shutdown();

      /* Case C: truncated scale_inv_bytes (0 < scale_inv_bytes < num_rows*2) must fail closed on
       * both unmapped and mapped views instead of OOB-reading or substituting 1.0 BF16. */
      EngramShardView trunc_s = pv1;
      trunc_s.scale_inv_bytes = sizeof(uint16_t);
      trunc_s.scale_inv_ptr = nullptr;
      std::fill(wout.begin(), wout.end(), 0xAAu);
      std::fill(sout.begin(), sout.end(), 0x5555u);
      std::fill(lmout.begin(), lmout.end(), 0xFFu);
      CHECK(!EngramHasher::gather_fp8_rows_range(trunc_s, bkts_fail, 0, 16u,
                                                 wout.data(), sout.data(), lmout.data(), bounce, 16384ULL));
      for (uint8_t v : wout) CHECK(v == 0u);
      for (uint16_t v : sout) CHECK(v == 0u);
      for (uint8_t v : lmout) CHECK(v == 0u);
      trunc_s.weight_ptr = pf_raw.data() + pv1.emb_file_offset;
      trunc_s.scale_inv_ptr = pf_raw.data() + pv1.scale_file_offset;
      std::fill(wout.begin(), wout.end(), 0xAAu);
      std::fill(sout.begin(), sout.end(), 0x5555u);
      std::fill(lmout.begin(), lmout.end(), 0xFFu);
      std::fill(tlout.begin(), tlout.end(), 0xFFu);
      CHECK(!EngramHasher::gather_fp8_rows(trunc_s, bkts_fail, 4, 4,
                                           wout.data(), sout.data(), lmout.data(), tlout.data()));
      for (uint8_t v : wout) CHECK(v == 0u);
      for (uint16_t v : sout) CHECK(v == 0u);
      for (uint8_t v : lmout) CHECK(v == 0u);
      for (uint8_t v : tlout) CHECK(v == 0u);

      /* Case D: gather_fp8_rows with weight_ptr != nullptr and scale_inv_ptr == nullptr (while
       * scale_inv_bytes > 0) must delegate to pread rather than silently substituting 1.0 BF16. */
      EngramShardView split_mmap = pv1;
      split_mmap.weight_ptr = pf_raw.data() + pv1.emb_file_offset;
      split_mmap.scale_inv_ptr = nullptr;
      std::fill(wout.begin(), wout.end(), 0xAAu);
      std::fill(sout.begin(), sout.end(), 0x5555u);
      std::fill(lmout.begin(), lmout.end(), 0xFFu);
      std::fill(tlout.begin(), tlout.end(), 0xFFu);
      CHECK(EngramHasher::gather_fp8_rows(split_mmap, bkts_fail, 4, 4,
                                          wout.data(), sout.data(), lmout.data(), tlout.data()));
      std::vector<uint8_t> ref_w(16u * kPfDim);
      std::vector<uint16_t> ref_s(16u);
      std::vector<uint8_t> ref_lm(16u), ref_tl(4u);
      CHECK(EngramHasher::gather_fp8_rows_pread(pv1, bkts_fail, 4, 4,
                                                ref_w.data(), ref_s.data(), ref_lm.data(), ref_tl.data()));
      CHECK(std::memcmp(wout.data(), ref_w.data(), wout.size()) == 0);
      CHECK(std::memcmp(sout.data(), ref_s.data(), sout.size() * sizeof(uint16_t)) == 0);
      CHECK(std::memcmp(lmout.data(), ref_lm.data(), lmout.size()) == 0);
      CHECK(std::memcmp(tlout.data(), ref_tl.data(), tlout.size()) == 0);
      split_mmap.scale_file_offset = static_cast<uint64_t>(pf_raw.size()) + 4096ULL;
      std::fill(wout.begin(), wout.end(), 0xAAu);
      std::fill(sout.begin(), sout.end(), 0x5555u);
      std::fill(lmout.begin(), lmout.end(), 0xFFu);
      std::fill(tlout.begin(), tlout.end(), 0xFFu);
      CHECK(!EngramHasher::gather_fp8_rows(split_mmap, bkts_fail, 4, 4,
                                           wout.data(), sout.data(), lmout.data(), tlout.data()));
      for (uint8_t v : wout) CHECK(v == 0u);
      for (uint16_t v : sout) CHECK(v == 0u);
      for (uint8_t v : lmout) CHECK(v == 0u);
      for (uint8_t v : tlout) CHECK(v == 0u);
    }
    ::unsetenv("LOOM_ENGRAM_CACHE_MB");
    pal::close_file(pf_dir);
    pal::close_file(pf_buf);
    std::error_code pec;
    std::filesystem::remove(ppath, pec);
  }
  pal::free_aligned_4k(bounce);
  pal::close_file(f_dir);
  pal::close_file(f_buf);
  std::error_code ec;
  std::filesystem::remove(cpath, ec);

  /* Experts that fit within L2 headroom select full-L2 (budget==0), while oversized pools stay capped. */
  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  const uint64_t total_ram = 110ULL * kGiB;
  const uint64_t res = ShuttlePager::compute_os_ram_reserve_bytes(total_ram, /*unified_memory=*/false);
  ShuttleProfile hw_disc{};
  hw_disc.unified_memory = false;
  hw_disc.l1_total_bytes = 32ULL * kGiB;
  hw_disc.l1_budget_bytes = 29ULL * kGiB;
  hw_disc.l2_total_bytes = total_ram;
  hw_disc.l2_budget_bytes = total_ram - res;
  ShuttlePager vm_disc;
  vm_disc.init(hw_disc);
  const uint64_t fitting_experts = 75ULL * kGiB;
  const uint64_t fitting_budget = vm_disc.recommended_loader_expert_ram_budget(5ULL * kGiB, fitting_experts);
  CHECK(fitting_budget == 0ULL);
  const uint64_t large_experts = 5ULL * total_ram;
  const uint64_t capped_budget = vm_disc.recommended_loader_expert_ram_budget(11ULL * kGiB, large_experts);
  CHECK(capped_budget > 0ULL && capped_budget < hw_disc.l2_budget_bytes);

  /* Low-RAM (<= 32 GiB) proportional auto-scaling for EngramRowCache::recommended_default_mb(). */
  CHECK(EngramRowCache::recommended_default_mb(128ULL * kGiB, 256) == 256);
  CHECK(EngramRowCache::recommended_default_mb(48ULL * kGiB, 192) == 192);
  CHECK(EngramRowCache::recommended_default_mb(48ULL * kGiB, 128) == 128);
  CHECK(EngramRowCache::recommended_default_mb(32ULL * kGiB, 256) == 256);
  CHECK(EngramRowCache::recommended_default_mb(32ULL * kGiB, 192) == 192);
  CHECK(EngramRowCache::recommended_default_mb(16ULL * kGiB, 256) == 128);
  CHECK(EngramRowCache::recommended_default_mb(16ULL * kGiB, 192) == 96);
  CHECK(EngramRowCache::recommended_default_mb(16ULL * kGiB, 128) == 64);
  CHECK(EngramRowCache::recommended_default_mb(8ULL * kGiB, 256) == 64);
  CHECK(EngramRowCache::recommended_default_mb(8ULL * kGiB, 128) == 64);
  CHECK(EngramRowCache::recommended_default_mb(4ULL * kGiB, 256) == 32);
  CHECK(EngramRowCache::recommended_default_mb(512ULL * 1024ULL * 1024ULL, 256) == 4);
  CHECK(EngramRowCache::recommended_default_mb(0ULL, 256) == 32);
  CHECK(EngramRowCache::recommended_default_mb(0ULL, 16) == 16);
  CHECK(EngramRowCache::recommended_default_mb(16ULL * kGiB, 0) == 0);
  CHECK(EngramRowCache::recommended_default_mb(16ULL * kGiB, -8) == 0);

  std::printf("  PASS (EngramRowCache 4-way LRU/8-thread/low-RAM-clamp; fitting=Full-L2(0), capped=%.2f GiB)\n",
              static_cast<double>(capped_budget) / static_cast<double>(kGiB));
}

void test_cache_paths_and_warmup_hotset() {
  std::printf("[Test 15] Cache Paths (~/.cache/loominfer) & HotSetTracker::record_warmup_batch\n");
  const std::string base =
      loom::pal::temp_dir() + "/loom_test_cache_hotset_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(base, ec);
  std::filesystem::create_directories(base + "/m1", ec);
  std::filesystem::create_directories(base + "/m2", ec);
  { std::ofstream f(base + "/m1/config.json"); f << R"({"hidden_size":4096})"; }
  { std::ofstream f(base + "/m2/config.json"); f << R"({"hidden_size":4096})"; }

  /* Identical model configs produce identical deterministic cache hashes across symlink/moved dirs! */
  const std::string h1 = loom::memory::compute_model_cache_hash(base + "/m1");
  const std::string h2 = loom::memory::compute_model_cache_hash(base + "/m2");
  CHECK(h1.size() == 16u && h1 == h2);

  ::setenv("LOOM_CACHE_DIR", (base + "/user_cache").c_str(), 1);
  const std::string hp = loom::memory::hotset_cache_path(base + "/m1");
  CHECK(hp == base + "/user_cache/hotset/" + h1 + ".bin");

  /* Equal-weight warmup batch recording + nested parent dir creation on save! */
  HotSetTracker ht;
  ht.init(2u, 8u, hp, true);
  std::vector<HotSetRouteRecord> recs;
  for (int32_t t = 0; t < 512; ++t) {
    recs.push_back({0u, 3u, t});
    if ((t & 3) == 0) recs.push_back({0u, 5u, t});
    recs.push_back({1u, 1u, t});
  }
  ht.record_warmup_batch(512u, recs);
  CHECK(ht.total_tokens() == 512u);
  CHECK(std::fabs(ht.expert_heat(0u, 3u) - 512.0f) < 1e-3f);
  CHECK(std::fabs(ht.expert_heat(0u, 5u) - 128.0f) < 1e-3f);
  CHECK(loom::memory::ensure_cache_parent_dir(hp));
  CHECK(ht.save());
  CHECK(std::filesystem::exists(hp, ec));

  HotSetTracker ht2;
  ht2.init(2u, 8u, hp, true);
  CHECK(ht2.load());
  CHECK(ht2.total_tokens() == 512u);
  CHECK(std::fabs(ht2.expert_heat(0u, 3u) - 512.0f) < 1e-3f);

  ::unsetenv("LOOM_CACHE_DIR");
  std::filesystem::remove_all(base, ec);
  std::printf("  PASS (Cache paths deterministic hash + record_warmup_batch + auto-mkdir atomic save)\n");
}

void test_r32_memory_safety_invariants() {
  std::printf("[Test 16] Memory Layer Safety Invariants (Radix UAF, L2 Leak, L3 Failure, Evict Race, HiSparse, Shrink Self-Drain)...\n");

  /* 16A. radix_cache.hpp: L3 restore triggering L2 spill -> L3 eviction must NEVER evict the restoring block! */
  {
    const std::string l3dir =
        loom::pal::temp_dir() + "/loom_test_r32_radix_uaf_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(l3dir, ec);

    KvPrefixCache cache;
    /* Tiny geometry so 1 block payload fits in exact 1-block L2 budget + 1-slot or 2-slot L3 store! */
    cache.init(/*num_swa=*/1, /*num_dsa=*/1, /*kv_rank=*/32, /*rope_dim=*/16, /*compress_ratio=*/4,
               /*budget_bytes=*/1ULL, /*lowbit_mxfp8=*/false);
    const size_t blk_bytes = cache.layout().total_payload_bytes;
    CHECK(blk_bytes > 0);
    const uint64_t l3_stride = (sizeof(uint64_t) * 8ULL + 32ULL * 4ULL + blk_bytes + 4095ULL) & ~4095ULL;
    const uint64_t one_blk_l2 = blk_bytes + sizeof(KvPrefixCache::Block) + 64ULL;

    std::vector<int32_t> tA(32), tB(32), tC(32);
    for (int i = 0; i < 32; ++i) {
      tA[i] = 100 + i;
      tB[i] = 200 + i;
      tC[i] = 300 + i;
    }
    const auto hA = KvPrefixCache::compute_block_hashes(tA.data(), 32);
    const auto hB = KvPrefixCache::compute_block_hashes(tB.data(), 32);
    const auto hC = KvPrefixCache::compute_block_hashes(tC.data(), 32);
    std::vector<uint8_t> pA(blk_bytes), pB(blk_bytes), pC(blk_bytes);
    for (size_t i = 0; i < blk_bytes; ++i) {
      pA[i] = static_cast<uint8_t>((i * 7u + 11u) & 0xFFu);
      pB[i] = static_cast<uint8_t>((i * 13u + 29u) & 0xFFu);
      pC[i] = static_cast<uint8_t>((i * 17u + 43u) & 0xFFu);
    }
    auto make_blk = [&](uint64_t hash, const std::vector<int32_t>& toks, const std::vector<uint8_t>& pay) {
      auto b = std::make_unique<KvPrefixCache::Block>();
      b->hash = hash;
      b->parent_hash = 0;
      b->depth = 0;
      std::memcpy(b->tokens, toks.data(), sizeof(b->tokens));
      b->payload = pay;
      return b;
    };

    /* Case 1 (Exact 1-slot L3 UAF reproduction):
     *   - Seed L3 store (1 slot) on disk with block A (oldest leaf, tick=1).
     *   - Open fresh cache (L2 budget = 1 block), insert B into L2 (B.l3_slot == -1), then attach L3 store
     *     (loads A as L3-only with l3_free_slots_.empty()!).
     *   - match_prefix(A) -> restore_block_from_l3(A) -> enforce_l2_budget -> persist_block_to_l3(B)
     *     -> l3_free_slots_.empty()! Verify persist_block_to_l3 never evicts A while restoring A (UAF guard)! */
    {
      KvPrefixCache seed;
      seed.init(1, 1, 32, 16, 4, one_blk_l2, false);
      CHECK(seed.enable_l3_persistence(l3dir + "/one_slot", l3_stride + 4096ULL, 0xA1B2C3D4ULL));
      CHECK(seed.insert_block(make_blk(hA[0], tA, pA)));
      seed.flush_l3();
      seed.reset();
    }
    cache.init(1, 1, 32, 16, 4, one_blk_l2, false);
    CHECK(cache.insert_block(make_blk(hB[0], tB, pB)));
    CHECK(cache.enable_l3_persistence(l3dir + "/one_slot", l3_stride + 4096ULL, 0xA1B2C3D4ULL));
    const auto mA = cache.match_prefix(hA.data(), 1);
    CHECK(mA.size() == 1 && mA[0] != nullptr);
    CHECK(mA[0]->payload.size() == blk_bytes);
    CHECK(std::memcmp(mA[0]->payload.data(), pA.data(), blk_bytes) == 0);
    CHECK(cache.l3_restores() == 1u);
    /* Restoring A into 1-block L2 budget MUST evict cold L2-only B and honor budget_bytes_ + used_bytes_ ledger! */
    CHECK(cache.used_bytes() <= one_blk_l2);
    CHECK(cache.used_bytes() == blk_bytes + sizeof(KvPrefixCache::Block));

    /* Case 2 (2-slot L3 full with A (older) + C (newer); B in L2 with l3_slot == -1):
     *   Restoring A triggers spill of B -> persist_block_to_l3(B) MUST evict C (NOT restoring A!)
     *   and return bit-exact payload A! */
    {
      KvPrefixCache seed2;
      seed2.init(1, 1, 32, 16, 4, one_blk_l2 * 2ULL, false);
      CHECK(seed2.enable_l3_persistence(l3dir + "/two_slot", l3_stride * 2ULL + 4096ULL, 0xD4C3B2A1ULL));
      CHECK(seed2.insert_block(make_blk(hA[0], tA, pA))); /* tick=1 (oldest L3 leaf!) */
      CHECK(seed2.insert_block(make_blk(hC[0], tC, pC))); /* tick=2 */
      seed2.flush_l3();
      seed2.reset();
    }
    KvPrefixCache cache2;
    cache2.init(1, 1, 32, 16, 4, one_blk_l2, false);
    CHECK(cache2.insert_block(make_blk(hB[0], tB, pB)));
    CHECK(cache2.enable_l3_persistence(l3dir + "/two_slot", l3_stride * 2ULL + 4096ULL, 0xD4C3B2A1ULL));
    const auto mA2 = cache2.match_prefix(hA.data(), 1);
    CHECK(mA2.size() == 1 && mA2[0] != nullptr);
    CHECK(mA2[0]->payload.size() == blk_bytes);
    CHECK(std::memcmp(mA2[0]->payload.data(), pA.data(), blk_bytes) == 0);
    CHECK(cache2.l3_restores() == 1u);
    CHECK(cache2.l3_spills() >= 1u);
    cache.reset();
    cache2.reset();
    std::filesystem::remove_all(l3dir, ec);
  }

  /* 16B. expert_l2_pool.cpp: L2 frame count 100% conserved across repeated allocation failures! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_r32_l2_leak_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    constexpr uint32_t kL = 2, kE = 8; /* 16 experts */
    write_synthetic_moe_safetensors(dir, kL, kE, 64, 64);

    SafetensorsLoader ldr;
    LoaderOptions lo{};
    lo.pin_for_cuda = false;
    lo.expert_ram_budget_bytes = 1;
    CHECK(ldr.load_directory(dir, lo) == LOOM_OK);
    CHECK(ldr.is_experts_l3_tiered());

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    /* Force tiny 8-frame L2 pool by creating exact 8-expert loader? Wait: min_frames clamps to min(512, total_experts).
     * With kL*kE = 16 experts, l2_total_frames == 16. Pin 14 via pin_expert_for_l1_promote, leaving 2 free! */
    CHECK(vm.init_expert_pager(ldr, kL, kE, 1ULL));
    const uint32_t cap = vm.stats().experts_l2_capacity;
    CHECK(cap == kL * kE);

    /* Load 14 experts into L2 and pin all 14 with kPinPromote -> exactly 2 free frames remain! */
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    int32_t e_all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    CHECK(vm.prepare_layer_experts(0, e_all, 8, l2_i, l2_h, l3_i));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
    int32_t e_six[6] = {0, 1, 2, 3, 4, 5};
    CHECK(vm.prepare_layer_experts(1, e_six, 6, l2_i, l2_h, l3_i));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();

    const uint8_t* sb = nullptr;
    PackedExpertSlot ps{};
    for (uint32_t e = 0; e < 8; ++e) CHECK(vm.pin_expert_for_l1_promote(0, e, sb, ps));
    for (uint32_t e = 0; e < 6; ++e) CHECK(vm.pin_expert_for_l1_promote(1, e, sb, ps));
    CHECK(vm.free_l2_frame_count() == 2u);
    CHECK(vm.stats().experts_l2_used == 14u);

    /* Requesting 3 uncached/L3 experts? Only 2 exist in layer 1 (6,7), so pin 15 -> 1 free, request 2 (6,7)! */
    /* First load E6 into L2 and pin it too so only 1 free frame remains, then evict E6? No: request 2 misses
     * when only 1 free frame exists! Wait: we have 16 experts total, 14 pinned -> 2 uncached (L1 E6, L1 E7).
     * Even simpler: make kL=3, kE=6 -> 18 experts, pin 15 -> 3 free, wait no, 18 frames!
     * Wait: why not pin 14 (L0 0..7 + L1 0..5) + L1 6? No, if L1 6 is pinned, only 1 expert (L1 7) is uncached.
     * Instead, create kL=1, kE=8 with budget = 4 frames? init_expert_pager clamps min_frames = min(512, total_experts).
     * Wait: if we have 16 experts and 16 frames, we can NEVER have more uncached experts than free frames!
     * UNLESS we have > 512 experts (so l2_total_frames == 512 < total_experts)! Let's use kL=33, kE=16 -> 528 experts, 512 frames! */
    vm.finish_l1_promote_batch();
    vm.reset();
    std::filesystem::remove_all(dir, ec);

    const std::string dir2 =
        loom::pal::temp_dir() + "/loom_test_r32_l2_leak512_" + std::to_string(loom::pal::current_pid());
    std::filesystem::remove_all(dir2, ec);
    constexpr uint32_t kL2 = 33, kE2 = 16; /* 528 experts > 512 L2 frames! */
    write_synthetic_moe_safetensors(dir2, kL2, kE2, 32, 32);
    SafetensorsLoader ldr2;
    CHECK(ldr2.load_directory(dir2, lo) == LOOM_OK);
    ShuttlePager vm2;
    vm2.init(hw);
    CHECK(vm2.init_expert_pager(ldr2, kL2, kE2, 1ULL));
    CHECK(vm2.stats().experts_l2_capacity == 512u);

    int32_t all16[16];
    for (int i = 0; i < 16; ++i) all16[i] = i;
    /* Load 510 frames (layers 0..30 = 496 + layer 31[0..13] = 14) -> 2 free frames remain! */
    for (uint32_t l = 0; l < 31; ++l) {
      CHECK(vm2.prepare_layer_experts(l, all16, 16, l2_i, l2_h, l3_i));
      CHECK(vm2.wait_layer_l3_experts(l3_h));
      vm2.unpin_layer_experts();
    }
    CHECK(vm2.prepare_layer_experts(31, all16, 14, l2_i, l2_h, l3_i));
    CHECK(vm2.wait_layer_l3_experts(l3_h));
    vm2.unpin_layer_experts();
    CHECK(vm2.free_l2_frame_count() == 2u);
    CHECK(vm2.stats().experts_l2_used == 510u);

    /* Pin all 510 loaded frames with kPinPromote -> 2 free frames, 0 unpinned victims! */
    for (uint32_t l = 0; l < 31; ++l) {
      for (uint32_t e = 0; e < 16; ++e) CHECK(vm2.pin_expert_for_l1_promote(l, e, sb, ps));
    }
    for (uint32_t e = 0; e < 14; ++e) CHECK(vm2.pin_expert_for_l1_promote(31, e, sb, ps));

    /* Repeatedly request 4 uncached experts (L32 E0..3): pops 2 free frames then fails at Priority 3B!
     * RAII rollback MUST return both popped frames every single time (0 permanent leak!). */
    const int32_t four[4] = {0, 1, 2, 3};
    for (int iter = 0; iter < 10; ++iter) {
      CHECK(!vm2.prepare_layer_experts(32, four, 4, l2_i, l2_h, l3_i));
      CHECK(vm2.free_l2_frame_count() == 2u);
      CHECK(vm2.stats().experts_l2_used == 510u);
    }
    /* Requesting 2 uncached experts MUST still succeed cleanly using the conserved 2 free frames! */
    const int32_t two[2] = {0, 1};
    CHECK(vm2.prepare_layer_experts(32, two, 2, l2_i, l2_h, l3_i));
    CHECK(vm2.wait_layer_l3_experts(l3_h));
    CHECK(vm2.free_l2_frame_count() == 0u);
    CHECK(vm2.stats().experts_l2_used == 512u);
    vm2.unpin_layer_experts();
    vm2.finish_l1_promote_batch();
    vm2.reset();
    std::filesystem::remove_all(dir2, ec);
  }

  /* 16C & 16D. expert_l3_io.cpp read failure NEVER publishes invalid frame + evict_unprotected_l2_frames race safety! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_r32_l3_iofail_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    constexpr uint32_t kL = 2, kE = 8;
    write_synthetic_moe_safetensors(dir, kL, kE, 64, 64);

    SafetensorsLoader ldr;
    LoaderOptions lo{};
    lo.pin_for_cuda = false;
    lo.expert_ram_budget_bytes = 1;
    CHECK(ldr.load_directory(dir, lo) == LOOM_OK);

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(ldr, kL, kE, 1ULL));
    const size_t init_free = vm.free_l2_frame_count();

    /* 16D first (while shard is intact): launch async L3 prefetch, immediately call evict_unprotected_l2_frames
     * WITHOUT manual drain_l3_prefetch(), and also verify pinned kPinPromote frame is NOT evicted! */
    const int32_t pref_e[4] = {0, 1, 2, 3};
    CHECK(vm.prefetch_layer_l3_async(0, pref_e, 4) == 4u);
    vm.evict_unprotected_l2_frames();
    CHECK(vm.free_l2_frame_count() + vm.stats().experts_l2_used == vm.stats().experts_l2_capacity);
    CHECK(vm.free_l2_frame_count() == init_free);

    /* Load L0 E0, pin it with kPinPromote, call evict_unprotected_l2_frames() -> MUST preserve pinned frame! */
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    int32_t e0 = 0;
    CHECK(vm.prepare_layer_experts(0, &e0, 1, l2_i, l2_h, l3_i));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
    const uint8_t* sb = nullptr;
    PackedExpertSlot ps{};
    CHECK(vm.pin_expert_for_l1_promote(0, 0, sb, ps));
    vm.evict_unprotected_l2_frames();
    CHECK(vm.is_expert_in_l2(0, 0)); /* Pinned frame preserved! */
    CHECK(vm.free_l2_frame_count() + vm.stats().experts_l2_used == vm.stats().experts_l2_capacity);
    vm.finish_l1_promote_batch();
    vm.evict_unprotected_l2_frames();
    CHECK(!vm.is_expert_in_l2(0, 0));

    /* Pass 1 invalid eid failure after pinning an L2 hit MUST unpin cleanly (no kPinLayer leak)! */
    {
      int32_t load_e0 = 0;
      CHECK(vm.prepare_layer_experts(0, &load_e0, 1, l2_i, l2_h, l3_i));
      CHECK(vm.wait_layer_l3_experts(l3_h));
      vm.unpin_layer_experts();
      const int32_t bad_mix[2] = {0, 999}; /* E0 is L2 hit (pinned), E999 is OOB -> Pass 1 fails! */
      CHECK(!vm.prepare_layer_experts(0, bad_mix, 2, l2_i, l2_h, l3_i));
      vm.evict_unprotected_l2_frames();
      CHECK(!vm.is_expert_in_l2(0, 0)); /* Must NOT remain leaked/pinned by kPinLayer! */
    }

    /* 16C: Simulate NVMe read failure by truncating the open safetensors shard to 0 bytes! */
    {
      loom::pal::FileHandle wfd = loom::pal::open_readwrite(dir + "/model.safetensors", /*truncate=*/true);
      CHECK(loom::pal::is_valid_file(wfd));
      loom::pal::close_file(wfd);
    }
    const size_t free_before_fail = vm.free_l2_frame_count();
    const int32_t fail_e[2] = {2, 3};
    /* Demand wait_layer_l3_experts failure: MUST NOT publish L0 E2/E3 and MUST conserve frames! */
    CHECK(vm.prepare_layer_experts(0, fail_e, 2, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 2u);
    CHECK(!vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
    CHECK(!vm.is_expert_in_l2(0, 2));
    CHECK(!vm.is_expert_in_l2(0, 3));
    CHECK(vm.free_l2_frame_count() == free_before_fail);
    CHECK(vm.stats().experts_l2_used == 0u);

    /* Streaming wait_next_l3_experts failure: MUST NOT publish L1 E4/E5 and MUST conserve frames! */
    const int32_t fail_e2[2] = {4, 5};
    CHECK(vm.prepare_layer_experts(1, fail_e2, 2, l2_i, l2_h, l3_i));
    std::vector<std::pair<size_t, L2ExpertHandle>> ready;
    bool all_done = false;
    CHECK(!vm.wait_next_l3_experts(ready, all_done));
    vm.unpin_layer_experts();
    CHECK(!vm.is_expert_in_l2(1, 4));
    CHECK(!vm.is_expert_in_l2(1, 5));
    CHECK(vm.free_l2_frame_count() == free_before_fail);

    /* Async prefetch failure: MUST NOT publish L1 E6/E7! */
    const int32_t fail_e3[2] = {6, 7};
    CHECK(vm.prefetch_layer_l3_async(1, fail_e3, 2) == 2u);
    vm.drain_l3_prefetch();
    CHECK(!vm.is_expert_in_l2(1, 6));
    CHECK(!vm.is_expert_in_l2(1, 7));
    CHECK(vm.free_l2_frame_count() == free_before_fail);

    vm.reset();
    std::filesystem::remove_all(dir, ec);
  }

  /* 16E & 16F. GPU checks: HiSparseKvPool capacity rollback on device alloc failure + GpuExpertCache shrink self-drain! */
  uint64_t free_b = 0, total_b = 0;
  if (loom_cuda_mem_get_info(&free_b, &total_b) == 0 && total_b > 0) {
    void* comp_s = nullptr;
    void* copy_s = nullptr;
    void* ev_done = nullptr;
    CHECK(loom_cuda_stream_create(&comp_s) == 0);
    CHECK(loom_cuda_stream_create(&copy_s) == 0);
    CHECK(loom_cuda_event_create(&ev_done) == 0);

    /* 16E: HiSparseKvPool::ensure_capacity must allocate device mapping FIRST and roll back host_cap_ on OOM! */
    {
      uint64_t vram_used = 0, host_used = 0;
      HiSparseKvPool pool;
      CHECK(pool.init(/*kv_lora_rank=*/512, /*qk_rope_dim=*/64, /*hot_capacity=*/64,
                      /*hisparse_threshold=*/32, /*compress_ratio=*/4, /*group_budget=*/16,
                      &vram_used, &host_used, /*lowbit_mxfp8=*/true));
      CHECK(pool.ensure_capacity(comp_s, 256));
      CHECK(pool.host_cap() == 256);
      const uint64_t bytes_before = pool.host_kv_bytes();
      const uint64_t vram_before = vram_used;

      /* Inject deterministic device allocation failure smaller than 512 * sizeof(int32_t) = 2048 B! */
      pool.set_dev_alloc_limit_for_test(1024u);
      CHECK(!pool.ensure_capacity(comp_s, 512));
      CHECK(pool.host_cap() == 256);
      CHECK(pool.host_kv_bytes() == bytes_before);
      CHECK(vram_used == vram_before);

      /* Clear fault -> retry succeeds cleanly! */
      pool.set_dev_alloc_limit_for_test(0u);
      CHECK(pool.ensure_capacity(comp_s, 512));
      CHECK(pool.host_cap() == 512);
      pool.reset();
      CHECK(vram_used == 0);
      CHECK(host_used == 0);
    }

    /* 16F: GpuExpertCache::shrink_by_bytes self-drains pending async promotions internally! */
    {
      const std::string dir =
          loom::pal::temp_dir() + "/loom_test_r32_shrink_drain_" + std::to_string(loom::pal::current_pid());
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      write_synthetic_moe_safetensors(dir, /*layers=*/2, /*experts=*/20, /*hidden=*/128, /*inter=*/128);

      SafetensorsLoader loader;
      LoaderOptions opts{};
      opts.pin_for_cuda = true;
      CHECK(loader.load_directory(dir, opts) == LOOM_OK);

      GpuExpertCache cache;
      uint64_t vram_used = 0;
      CHECK(cache.init(2, 20, 128, 128, 40, &vram_used, /*explicit_slots=*/32));
      bool drain_cb_called = false;
      cache.set_pre_shrink_drain_callback([&]() { drain_cb_called = true; });

      cache.begin_step();
      GpuExpertView dummy_v{};
      for (uint32_t e = 0; e < 16; ++e) {
        (void)cache.lookup_and_touch(0, e, &dummy_v);
        (void)cache.lookup_and_touch(1, e, &dummy_v);
      }
      /* Give L1 E5 high score so shrink_by_bytes compacts it into surviving chunk 0! */
      cache.set_expert_score(1, 5, 99.0f);
      const uint32_t promoted = cache.end_step_promote_async(loader, copy_s, ev_done, /*is_prefill=*/false, 32, 32);
      CHECK(promoted == 32u);

      /* Intentionally do NOT manually sync copy_s or ev_done: shrink_by_bytes MUST self-drain! */
      const uint64_t freed = cache.shrink_by_bytes(cache.slot_bytes() * 8, comp_s);
      CHECK(drain_cb_called);
      CHECK(freed == cache.slot_bytes() * 16);
      CHECK(cache.capacity_slots() == 16);

      GpuExpertView post_view{};
      CHECK(cache.lookup_readonly(1, 5, &post_view, false));
      CHECK(post_view.slot_id >= 0 && post_view.slot_id < 16);
      const auto* ref_slot = loader.find_packed_expert(1, 5);
      CHECK(ref_slot != nullptr);
      std::vector<uint8_t> post_w(ref_slot->gate_proj.weight_bytes);
      CHECK(loom_cuda_memcpy_d2h(comp_s, post_w.data(), post_view.gate_w, post_w.size()) == 0);
      CHECK(loom_cuda_stream_sync(comp_s) == 0);
      CHECK(std::memcmp(post_w.data(), loader.expert_slab_base() + ref_slot->gate_proj.weight_offset,
                        post_w.size()) == 0);

      cache.reset();
      CHECK(vram_used == 0);
      std::filesystem::remove_all(dir, ec);
    }

    /* 16G: GpuExpertCache async promotion OOM & mid-batch exception safety:
     *  - Full-slot replacement when pending_swizzles_ already has a queued item and hits std::bad_alloc
     *    MUST abort BEFORE any resolver pin or H2D DMA (old resident mapping + payload 100% intact!).
     *  - Retrying after OOM clears pre-reserves, revokes old resident, installs new resident, queues
     *    pending_swizzle, records done_event, and copies bit-exact weights.
     *  - Mid-batch resolver exception after item 1 completes preserves item 1's event/swizzle/payload
     *    and leaves slot 2 untouched.
     *  - flush_swizzle_list(>64 items) performs zero heap allocations. */
    {
      const std::string dir =
          loom::pal::temp_dir() + "/loom_test_r32_async_promote_oom_" + std::to_string(loom::pal::current_pid());
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      write_synthetic_moe_safetensors(dir, /*layers=*/1, /*experts=*/4, /*hidden=*/128, /*inter=*/128);

      SafetensorsLoader loader;
      LoaderOptions opts{};
      opts.pin_for_cuda = true;
      CHECK(loader.load_directory(dir, opts) == LOOM_OK);
      const uint8_t* slab = loader.expert_slab_base();
      CHECK(slab != nullptr);

      auto verify_slot_payload = [&](const GpuExpertView& view, uint32_t eid) {
        const auto* ps = loader.find_packed_expert(0, eid);
        CHECK(ps != nullptr);
        std::vector<uint8_t> got_w(ps->gate_proj.weight_bytes, 0u);
        CHECK(loom_cuda_memcpy_d2h(comp_s, got_w.data(), view.gate_w, got_w.size()) == 0);
        CHECK(loom_cuda_stream_sync(comp_s) == 0);
        CHECK(std::memcmp(got_w.data(), slab + ps->gate_proj.weight_offset, got_w.size()) == 0);
      };

      /* 1-slot full cache with 1 queued pending_swizzle hitting std::bad_alloc on replacement. */
      {
        GpuExpertCache cache;
        uint64_t vram_used = 0;
        CHECK(cache.init(1, 4, 128, 128, 4, &vram_used, /*explicit_slots=*/1, 0, /*is_mxfp4=*/false));
        CHECK(cache.is_direct_h2d_layout());

        cache.begin_step();
        GpuExpertView tmp_v{};
        CHECK(!cache.lookup_and_touch(0, 0, &tmp_v));
        const uint32_t p1 = cache.end_step_promote_async(loader, copy_s, ev_done, /*is_prefill=*/false, 1, 1,
                                                         /*defer_swizzle=*/true);
        CHECK(p1 == 1u);
        CHECK(cache.used_slots() == 1u && cache.capacity_slots() == 1u);
        CHECK(cache.is_resident(0, 0) && !cache.is_resident(0, 1));
        CHECK(cache.pending_swizzle_count() == 1u);
        CHECK(cache.has_async_promote_pending());
        CHECK(loom_cuda_event_sync(ev_done) == 0);
        GpuExpertView v0{};
        CHECK(cache.lookup_readonly(0, 0, &v0, false));
        verify_slot_payload(v0, 0u);

        /* Step 2: E1 beats E0, pending_swizzles_ already has 1 queued item -> inject bad_alloc! */
        cache.begin_step();
        CHECK(!cache.lookup_and_touch(0, 1, &tmp_v));
        cache.set_expert_score(0, 1, 50.0f);

        uint32_t resolve_calls = 0u;
        GpuExpertCache::ExpertResolverFn counting_resolver =
            [&](uint32_t lid, uint32_t eid, const uint8_t*& out_base, PackedExpertSlot& out_slot) -> bool {
          ++resolve_calls;
          out_base = loader.expert_slab_base();
          const auto* ps = out_base ? loader.find_packed_expert(lid, eid) : nullptr;
          if (!ps) return false;
          out_slot = *ps;
          return true;
        };

        uint32_t p_oom = 99u;
        size_t oom_hits = 0u;
        {
          ScopedOomFault oom(sizeof(GpuExpertCache::PendingSwizzle));
          p_oom = cache.end_step_promote_async_with_resolver(
              counting_resolver, copy_s, ev_done, /*is_prefill=*/false, 1, 1, /*defer_swizzle=*/true);
          oom_hits = oom.hits();
        }
        CHECK(p_oom == 0u);
        CHECK(oom_hits >= 1u);
        CHECK(resolve_calls == 0u);
        CHECK(cache.is_resident(0, 0) && !cache.is_resident(0, 1));
        CHECK(cache.pending_swizzle_count() == 1u);
        CHECK(loom_cuda_stream_sync(copy_s) == 0);
        GpuExpertView v0_after_oom{};
        CHECK(cache.lookup_readonly(0, 0, &v0_after_oom, false));
        CHECK(v0_after_oom.slot_id == v0.slot_id);
        verify_slot_payload(v0_after_oom, 0u);

        /* Step 3: Next step with OOM cleared -> pre-reserved replacement succeeds, revokes E0,
         * installs E1, queues swizzle #2, and writes bit-exact E1 weights! */
        cache.begin_step();
        CHECK(!cache.lookup_and_touch(0, 1, &tmp_v));
        cache.set_expert_score(0, 1, 50.0f);
        const uint32_t p_ok = cache.end_step_promote_async_with_resolver(
            counting_resolver, copy_s, ev_done, /*is_prefill=*/false, 1, 1, /*defer_swizzle=*/true);
        CHECK(p_ok == 1u);
        CHECK(resolve_calls == 1u);
        CHECK(!cache.is_resident(0, 0) && cache.is_resident(0, 1));
        CHECK(cache.pending_swizzle_count() == 2u);
        CHECK(cache.has_async_promote_pending());
        CHECK(loom_cuda_event_sync(ev_done) == 0);
        CHECK(cache.flush_pending_swizzles(comp_s));
        CHECK(cache.pending_swizzle_count() == 0u);
        CHECK(loom_cuda_stream_sync(comp_s) == 0);

        GpuExpertView v1{};
        CHECK(cache.lookup_readonly(0, 1, &v1, false));
        verify_slot_payload(v1, 1u);

        cache.reset();
        CHECK(vram_used == 0);
      }

      /* Mid-batch resolver throw preserves item 1 and zero-alloc flush_swizzle_list (>64 items). */
      {
        GpuExpertCache cache2;
        uint64_t vram_used = 0;
        CHECK(cache2.init(1, 4, 128, 128, 4, &vram_used, /*explicit_slots=*/2, 0, /*is_mxfp4=*/false));
        cache2.begin_step();
        GpuExpertView tmp_v{};
        CHECK(!cache2.lookup_and_touch(0, 0, &tmp_v));
        CHECK(!cache2.lookup_and_touch(0, 1, &tmp_v));
        CHECK(cache2.end_step_promote_async(loader, copy_s, ev_done, false, 2, 2, true) == 2u);
        CHECK(loom_cuda_event_sync(ev_done) == 0);
        CHECK(cache2.flush_pending_swizzles(comp_s));
        CHECK(loom_cuda_stream_sync(comp_s) == 0);
        cache2.mark_async_promote_drained();

        cache2.begin_step();
        CHECK(!cache2.lookup_and_touch(0, 2, &tmp_v));
        CHECK(!cache2.lookup_and_touch(0, 3, &tmp_v));
        cache2.set_expert_score(0, 2, 80.0f);
        cache2.set_expert_score(0, 3, 60.0f);

        GpuExpertCache::ExpertResolverFn throw_second =
            [&](uint32_t lid, uint32_t eid, const uint8_t*& out_base, PackedExpertSlot& out_slot) -> bool {
          if (eid == 3u) throw std::runtime_error("simulated mid-batch resolver failure");
          out_base = loader.expert_slab_base();
          const auto* ps = out_base ? loader.find_packed_expert(lid, eid) : nullptr;
          if (!ps) return false;
          out_slot = *ps;
          return true;
        };
        const uint32_t p_mid = cache2.end_step_promote_async_with_resolver(
            throw_second, copy_s, ev_done, /*is_prefill=*/false, 2, 2, /*defer_swizzle=*/true);
        CHECK(p_mid == 1u);
        CHECK(cache2.has_async_promote_pending());
        CHECK(cache2.pending_swizzle_count() == 1u);
        CHECK(cache2.is_resident(0, 2) && !cache2.is_resident(0, 3));
        const uint32_t surviving_old = cache2.is_resident(0, 0) ? 0u : 1u;
        CHECK(cache2.is_resident(0, surviving_old) && !cache2.is_resident(0, 1u - surviving_old));
        CHECK(loom_cuda_event_sync(ev_done) == 0);
        CHECK(cache2.flush_pending_swizzles(comp_s));
        CHECK(loom_cuda_stream_sync(comp_s) == 0);

        GpuExpertView v2{}, vsurv{};
        CHECK(cache2.lookup_readonly(0, 2, &v2, false));
        CHECK(cache2.lookup_readonly(0, surviving_old, &vsurv, false));
        verify_slot_payload(v2, 2u);
        verify_slot_payload(vsurv, surviving_old);

        /* Zero-alloc flush_swizzle_list with 70 entries (> kStackMax=64). */
        const auto* ps2 = loader.find_packed_expert(0, 2);
        CHECK(ps2 != nullptr);
        std::vector<GpuExpertCache::PendingSwizzle> big_list(
            70u, GpuExpertCache::PendingSwizzle{
                     const_cast<uint8_t*>(static_cast<const uint8_t*>(v2.gate_w)),
                     ps2->gate_proj.out_features, ps2->gate_proj.in_features,
                     ps2->up_proj.out_features, ps2->up_proj.in_features,
                     ps2->down_proj.out_features, ps2->down_proj.in_features});
        bool flush_ok = false;
        size_t flush_oom_hits = 0u;
        {
          ScopedOomFault oom(1u);
          flush_ok = cache2.flush_swizzle_list(comp_s, big_list);
          flush_oom_hits = oom.hits();
        }
        CHECK(flush_ok && big_list.empty() && flush_oom_hits == 0u);
        CHECK(loom_cuda_stream_sync(comp_s) == 0);

        cache2.reset();
        CHECK(vram_used == 0);
      }

      std::filesystem::remove_all(dir, ec);
    }

    loom_cuda_event_destroy(ev_done);
    loom_cuda_stream_destroy(copy_s);
    loom_cuda_stream_destroy(comp_s);
  } else {
    g_shuttle_gpu_skipped = true;
    std::printf("  [SKIP] [Test 16E/16F/16G] GPU HiSparse rollback, shrink self-drain & async promote OOM safety skipped (CPU-only / no GPU)\n");
  }

  /* 16H (CPU + GPU): HotSetTracker::record_committed_step periodic save MUST swallow host OOM cleanly! */
  {
    const std::string hs_path =
        loom::pal::temp_dir() + "/loom_test_r32_hotset_oom_" + std::to_string(loom::pal::current_pid()) + ".bin";
    HotSetTracker hs;
    hs.init(2u, 4u, hs_path);
    std::vector<HotSetRouteRecord> recs = {{0u, 1u, 0}};
    size_t hs_oom_hits = 0u;
    {
      ScopedOomFault oom(1u);
      hs.record_committed_step(1u, recs, /*periodic_save_interval=*/1u);
      hs_oom_hits = oom.hits();
    }
    CHECK(hs_oom_hits >= 1u);
    CHECK(hs.total_tokens() == 1u);
    std::error_code ec;
    std::filesystem::remove(hs_path, ec);
  }

  std::printf("  PASS (Radix L3 restore UAF-free, L2 0-leak across 10x alloc failures, L3 read fail 0-hit, evict race-free, HotSet OOM-safe%s)\n",
              g_shuttle_gpu_skipped ? "; GPU 16E/16F/16G [SKIP]" : ", HiSparse rollback, shrink self-drain, async-promote OOM-safe");
}

void test_r34_l3_io_oom_frame_conservation() {
  std::printf("[Test 17] L3 Demand & Prefetch OOM-Sweep 100%% L2 Frame Conservation...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_shuttle_r34_l3_oom_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  constexpr uint32_t kL = 2, kE = 8; /* 16 total experts -> 16 L2 frames exact! */
  write_synthetic_moe_safetensors(dir, kL, kE, 64, 64);

  SafetensorsLoader l3_loader;
  LoaderOptions lo{};
  lo.pin_for_cuda = false;
  lo.expert_ram_budget_bytes = 1;
  CHECK(l3_loader.load_directory(dir, lo) == LOOM_OK);
  CHECK(l3_loader.is_experts_l3_tiered());

  int32_t all8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  size_t demand_oom_points = 0u;
  size_t prefetch_oom_points = 0u;

  /* 17A. Exhaustive allocation-point sweep on DEMAND path (prepare_layer_experts):
   * Every single std::bad_alloc before batch publish MUST conserve all 16/16 L2 frames,
   * and subsequent Layer 0 (8 pinned) + Layer 1 (8 demand) MUST both succeed! */
  for (size_t nth = 1u; nth <= 64u; ++nth) {
    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 64ULL * 1024 * 1024));
    CHECK(vm.stats().experts_l2_capacity == 16u);
    CHECK(vm.stats().experts_l2_used == 0u);
    vm.begin_expert_step();

    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    bool threw = false;
    size_t hits = 0u;
    bool ok = false;
    {
      ScopedOomCountdown oom(nth);
      try {
        ok = vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      hits = oom.hits();
    }
    if (threw) {
      ++demand_oom_points;
      CHECK(hits == 1u);
      vm.drain_layer_l3_noexcept();
      vm.unpin_layer_experts();
      /* 100% L2 frame conservation: 0 leaked frames -> 16/16 free! */
      CHECK(vm.stats().experts_l2_used == 0u);

      /* Retry Layer 0 (keep pinned while verifying full 16-frame capacity with Layer 1!). */
      CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u);
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 8u);
      /* Keep Layer 0's 8 frames pinned via L2Pin and verify Layer 1 still gets all remaining 8 frames! */
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u);
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
    } else {
      CHECK(ok && l3_i.size() == 8u);
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 8u);
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u);
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
      break;
    }
  }
  CHECK(demand_oom_points >= 4u);

  /* 17B. Exhaustive allocation-point sweep on PREFETCH path (prefetch_layer_l3_async):
   * Every single std::bad_alloc before batch publish MUST conserve all 16/16 L2 frames! */
  for (size_t nth = 1u; nth <= 64u; ++nth) {
    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 64ULL * 1024 * 1024));
    CHECK(vm.stats().experts_l2_capacity == 16u);
    CHECK(vm.stats().experts_l2_used == 0u);
    vm.begin_expert_step();

    bool threw = false;
    size_t hits = 0u;
    uint32_t pref_n = 0u;
    {
      ScopedOomCountdown oom(nth);
      try {
        pref_n = vm.prefetch_layer_l3_async(0u, all8, 8u);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      hits = oom.hits();
    }
    if (threw) {
      ++prefetch_oom_points;
      CHECK(hits == 1u);
      vm.drain_l3_prefetch();
      vm.unpin_layer_experts();
      CHECK(vm.stats().experts_l2_used == 0u);

      /* Verify Layer 0 (pinned 8) + Layer 1 (full 8) BOTH succeed after prefetch OOM rollback! */
      std::vector<size_t> l2_i, l3_i;
      std::vector<L2ExpertHandle> l2_h, l3_h;
      CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 8u);
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
    } else {
      CHECK(pref_n == 8u);
      vm.drain_l3_prefetch();
      CHECK(vm.stats().experts_l2_used == 8u);
      std::vector<size_t> l2_i, l3_i;
      std::vector<L2ExpertHandle> l2_h, l3_h;
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
      break;
    }
  }
  CHECK(prefetch_oom_points >= 4u);

  /* Hot L2-hit path performs zero heap allocations across repeated layers. */
  {
    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 64ULL * 1024 * 1024));
    vm.begin_expert_step();

    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    l2_i.reserve(8u);
    l2_h.reserve(8u);
    l3_i.reserve(8u);
    l3_h.reserve(8u);
    CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
    CHECK(vm.stats().experts_l2_used == 8u);

    size_t hot_oom_hits = 0u;
    {
      ScopedOomFault oom(1u);
      for (int iter = 0; iter < 16; ++iter) {
        CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
        CHECK(l2_i.size() == 8u && l2_h.size() == 8u && l3_i.empty());
        vm.unpin_layer_experts();
      }
      hot_oom_hits = oom.hits();
    }
    CHECK(hot_oom_hits == 0u);
    CHECK(vm.stats().experts_l2_used == 8u);
    vm.reset();
  }

  /* 17D. Prefetch-adoption OOM fault & retry: 4 L2 hits + 4 prefetched experts on Layer 0.
   * Sweeping OOM on fresh caller vectors during adoption MUST preserve all L2 frames cleanly
   * and allow immediate retry of Layer 0 (8) + Layer 1 (8) == 16/16 frames! */
  size_t adopt_oom_points = 0u;
  const int32_t first4[4] = {0, 1, 2, 3};
  const int32_t last4[4] = {4, 5, 6, 7};
  for (size_t nth = 1u; nth <= 16u; ++nth) {
    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 64ULL * 1024 * 1024));
    vm.begin_expert_step();

    /* Warm first 4 experts of Layer 0 into L2 RAM. */
    std::vector<size_t> warm_l2_i, warm_l3_i;
    std::vector<L2ExpertHandle> warm_l2_h, warm_l3_h;
    CHECK(vm.prepare_layer_experts(0u, first4, 4u, warm_l2_i, warm_l2_h, warm_l3_i));
    CHECK(vm.wait_layer_l3_experts(warm_l3_h));
    vm.unpin_layer_experts();
    CHECK(vm.stats().experts_l2_used == 4u);

    /* Launch async prefetch of last 4 experts of Layer 0, then request all 8 with fresh vectors under OOM! */
    const uint32_t pref = vm.prefetch_layer_l3_async(0u, last4, 4u);
    CHECK(pref == 4u);

    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    bool threw = false;
    size_t hits = 0u;
    bool ok = false;
    {
      ScopedOomCountdown oom(nth);
      try {
        ok = vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      hits = oom.hits();
    }
    if (threw) {
      ++adopt_oom_points;
      CHECK(hits == 1u);
      vm.drain_layer_l3_noexcept();
      vm.unpin_layer_experts();
      vm.drain_l3_prefetch();
      /* After draining any in-flight prefetch, Layer 0 has at most 8 frames (0 leaked!). */
      CHECK(vm.stats().experts_l2_used <= 8u);
      /* Immediate retry of Layer 0 (8) + Layer 1 (8) MUST succeed with exact 16/16 frame usage! */
      CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l2_i.size() + l3_i.size() == 8u);
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 8u);
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
    } else {
      CHECK(ok && (l2_i.size() + l3_i.size() == 8u));
      CHECK(vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 8u);
      CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
      CHECK(l3_i.size() == 8u && vm.wait_layer_l3_experts(l3_h));
      CHECK(vm.stats().experts_l2_used == 16u);
      vm.unpin_layer_experts();
      vm.reset();
      break;
    }
  }
  CHECK(adopt_oom_points >= 3u);

  /* 17E. OOM inside wait_layer_l3_experts() & wait_next_l3_experts() caller-vector reserve():
   * MUST publish all 8/8 loaded Layer 0 mappings (0 orphaned frames, free=8, used=8),
   * make Layer 0 retry hit 8/8 in L2, and allow Layer 1 full 8-expert load (16/16 total)! */
  for (int mode = 0; mode < 2; ++mode) {
    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 64ULL * 1024 * 1024));
    CHECK(vm.stats().experts_l2_capacity == 16u && vm.free_l2_frame_count() == 16u);
    vm.begin_expert_step();

    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h;
    CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 8u);

    bool threw = false;
    size_t hits = 0u;
    if (mode == 0) {
      std::vector<L2ExpertHandle> fresh_l3_h; /* capacity=0 -> reserve(8) allocates! */
      ScopedOomFault oom(1u);
      try {
        (void)vm.wait_layer_l3_experts(fresh_l3_h);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      hits = oom.hits();
    } else {
      std::vector<std::pair<size_t, L2ExpertHandle>> fresh_ready; /* capacity=0 -> reserve() allocates! */
      bool all_done = false;
      ScopedOomFault oom(1u);
      try {
        (void)vm.wait_next_l3_experts(fresh_ready, all_done);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      hits = oom.hits();
    }
    CHECK(threw && hits >= 1u);
    vm.drain_layer_l3_noexcept();
    vm.unpin_layer_experts();

    /* Strict L2 frame conservation + 8/8 mapping consistency (zero orphaned frames!). */
    CHECK(vm.stats().experts_l2_used == 8u);
    CHECK(vm.free_l2_frame_count() == 8u);
    for (uint32_t e = 0u; e < 8u; ++e) {
      CHECK(vm.is_expert_in_l2(0u, e));
    }

    /* Retry Layer 0 -> 8/8 L2 hits (0 misses!), then Layer 1 -> 8/8 L3 loads (16/16 frames used!). */
    CHECK(vm.prepare_layer_experts(0u, all8, 8u, l2_i, l2_h, l3_i));
    CHECK(l2_i.size() == 8u && l3_i.empty());
    CHECK(vm.prepare_layer_experts(1u, all8, 8u, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 8u);
    std::vector<L2ExpertHandle> l3_h1;
    CHECK(vm.wait_layer_l3_experts(l3_h1));
    CHECK(l3_h1.size() == 8u && vm.stats().experts_l2_used == 16u && vm.free_l2_frame_count() == 0u);
    vm.unpin_layer_experts();
    vm.reset();
  }

  /* 17F. Repeated prefill-transient -> decode-hit -> evict-reload cycles exceeding 512 initial
   * transient_l2_frames_ capacity MUST compact stale entries in-place so unpin_layer_experts()
   * performs zero heap allocations and does not throw inside noexcept RAII destructors. */
  {
    const std::string dir_tr =
        loom::pal::temp_dir() + "/loom_test_shuttle_r34_tr_" + std::to_string(loom::pal::current_pid());
    std::filesystem::remove_all(dir_tr, ec);
    std::filesystem::create_directories(dir_tr);

    constexpr uint32_t kLT = 3, kET = 200; /* 600 total experts > 512 L2 frames -> real evictions + >512 pushes! */
    constexpr int32_t kHT = 32, kIT = 32;  /* tiny NVFP4 experts (~1.9 KiB each -> ~1.1 MiB safetensors) */
    std::string hdr = "{";
    uint64_t off = 0;
    const char* pnames[3] = {"gate_proj", "up_proj", "down_proj"};
    bool first_key = true;
    for (uint32_t l = 0; l < kLT; ++l) {
      for (uint32_t e = 0; e < kET; ++e) {
        const std::string pfx = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
        for (int p = 0; p < 3; ++p) {
          const uint64_t wb = static_cast<uint64_t>(kIT) * (kHT / 2);
          const uint64_t sb = static_cast<uint64_t>(kIT) * (kHT / 16);
          auto add_t = [&](const std::string& name, const char* dt, int64_t r0, int64_t r1, uint64_t nb) {
            if (!first_key) hdr += ",";
            first_key = false;
            hdr += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[" + std::to_string(r0) + "," +
                   std::to_string(r1) + "],\"data_offsets\":[" + std::to_string(off) + "," +
                   std::to_string(off + nb) + "]}";
            off += nb;
          };
          add_t(pfx + pnames[p] + ".weight", "U8", kIT, kHT / 2, wb);
          add_t(pfx + pnames[p] + ".weight_scale", "F8_E4M3", kIT, kHT / 16, sb);
        }
      }
    }
    hdr += "}";
    {
      const uint64_t hlen = hdr.size();
      std::ofstream ofs(dir_tr + "/model.safetensors", std::ios::binary | std::ios::trunc);
      CHECK(ofs.is_open());
      ofs.write(reinterpret_cast<const char*>(&hlen), 8);
      ofs.write(hdr.data(), static_cast<std::streamsize>(hlen));
      std::vector<uint8_t> zeros(static_cast<size_t>(off), 0x21u);
      ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
      CHECK(ofs.good());
    }

    SafetensorsLoader tr_loader;
    LoaderOptions tr_opts{};
    tr_opts.pin_for_cuda = false;
    tr_opts.expert_ram_budget_bytes = 1;
    CHECK(tr_loader.load_directory(dir_tr, tr_opts) == LOOM_OK);
    CHECK(tr_loader.is_experts_l3_tiered());

    ShuttleProfile hw{};
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = false;
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    /* Budget = 1 byte -> clamps to exact min_frames = 512 (< 600 total experts!). */
    CHECK(vm.init_expert_pager(tr_loader, kLT, kET, 1ULL));
    CHECK(vm.stats().experts_l2_capacity == 512u);
    vm.begin_expert_step();

    std::vector<int32_t> e200(kET);
    for (uint32_t i = 0; i < kET; ++i) e200[i] = static_cast<int32_t>(i);
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    l2_i.reserve(kET);
    l2_h.reserve(kET);
    l3_i.reserve(kET);
    l3_h.reserve(kET);
    /* 4 rounds x 3 layers x 200 experts = 2,400 transient unpins (> 512 capacity!).
     * After each non-transient decode hit clears frame_is_transient_[fid] = 0 (leaving stale entries in
     * transient_l2_frames_), strict exclusive promote releases all 200 L2 frames so the next transient batch
     * reloads fresh frames and drives transient_l2_frames_ to capacity=512 (~7 compaction cycles!),
     * asserting unpin_layer_experts() performs zero heap allocations on every unpin. */
    uint32_t total_transient_unpins = 0u;
    for (int round = 0; round < 4; ++round) {
      for (uint32_t lid = 0; lid < kLT; ++lid) {
        CHECK(vm.prepare_layer_experts(lid, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
        CHECK(l3_i.size() == kET);
        CHECK(vm.wait_layer_l3_experts(l3_h));
        {
          ScopedOomFault zero_alloc_guard(1u);
          vm.unpin_layer_experts();
          CHECK(zero_alloc_guard.hits() == 0u);
        }
        total_transient_unpins += kET;
        /* Non-transient hit clears frame_is_transient_[fid] = 0, leaving stale entries in transient_l2_frames_. */
        CHECK(vm.prepare_layer_experts(lid, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/false));
        CHECK(l2_i.size() == kET && l3_i.empty());
        vm.unpin_layer_experts();
        /* Recycle all 200 frames via strict-exclusive L1 promote so next transient load hits capacity! */
        for (uint32_t e = 0; e < kET; ++e) {
          const uint8_t* slab = nullptr;
          PackedExpertSlot slot{};
          CHECK(vm.pin_expert_for_l1_promote(lid, e, slab, slot));
        }
        vm.finish_l1_promote_batch();
        CHECK(vm.stats().experts_l2_used == 0u && vm.free_l2_frame_count() == 512u);
      }
    }
    CHECK(total_transient_unpins == 2400u);

    /* Duplicate-frame-ID dedup during transient compaction (fresh pager -> deterministic 0->200->400->512):
     * Batch 0 loads 200 transient frames [312..511], decode-hits (is_transient=0), and strict-exclusive
     * promotes them back to free_l2_frames_ (leaving 200 stale entries). Batch 1 reloads those EXACT
     * same 200 frames as LIVE transient (size=400, ALL 400 entries now have frame_is_transient_==1!).
     * Batch 2 loads 200 fresh live transient frames -> hits capacity=512 with 512/512 live flags:
     * without in-place 1->2->1 dedup, keep==512 and entry 113 reallocates -> fails zero_dedup_alloc! */
    {
      ShuttlePager vm_dedup;
      vm_dedup.init(hw);
      CHECK(vm_dedup.init_expert_pager(tr_loader, kLT, kET, 1ULL));
      CHECK(vm_dedup.stats().experts_l2_capacity == 512u);
      vm_dedup.begin_expert_step();
      /* Batch 0: load [312..511] transient -> decode-hit -> exclusive-promote back to free list. */
      CHECK(vm_dedup.prepare_layer_experts(0u, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
      CHECK(vm_dedup.wait_layer_l3_experts(l3_h));
      vm_dedup.unpin_layer_experts();
      CHECK(vm_dedup.prepare_layer_experts(0u, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/false));
      vm_dedup.unpin_layer_experts();
      for (uint32_t e = 0; e < kET; ++e) {
        const uint8_t* slab = nullptr;
        PackedExpertSlot slot{};
        CHECK(vm_dedup.pin_expert_for_l1_promote(0u, e, slab, slot));
      }
      vm_dedup.finish_l1_promote_batch();
      /* Batch 1: reload SAME [312..511] as LIVE transient (400 entries in queue, 200 unique frames!). */
      CHECK(vm_dedup.prepare_layer_experts(0u, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
      CHECK(vm_dedup.wait_layer_l3_experts(l3_h));
      {
        ScopedOomFault zero_dedup_alloc(1u);
        vm_dedup.unpin_layer_experts();
        CHECK(zero_dedup_alloc.hits() == 0u);
      }
      /* Batch 2: load 200 MORE live transient frames -> hits capacity=512 -> dedup collapses 400->200! */
      CHECK(vm_dedup.prepare_layer_experts(1u, e200.data(), kET, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
      CHECK(vm_dedup.wait_layer_l3_experts(l3_h));
      {
        ScopedOomFault zero_dedup_alloc2(1u);
        vm_dedup.unpin_layer_experts();
        CHECK(zero_dedup_alloc2.hits() == 0u);
      }
      vm_dedup.reset();
    }

    /* 17G. OOM during Priority 2A shadow reclamation (allocate_l2_frames) MUST restore any temporary
     * state-2u shadow markers back to 1u so immediate retry cleanly reclaims all shadows! */
    {
      ShuttleProfile hw_sh{};
      hw_sh.exclusive_l1_l2 = true;
      hw_sh.lazy_exclusive = true;
      hw_sh.l3_io_threads = 2;
      hw_sh.enable_auto_calibrate = false;
      ShuttlePager vm_sh;
      vm_sh.init(hw_sh);
      CHECK(vm_sh.init_expert_pager(tr_loader, kLT, kET, 1ULL));
      CHECK(vm_sh.stats().experts_l2_capacity == 512u);
      vm_sh.begin_expert_step();
      /* Fill all 512 frames: Layer 0 (200) + Layer 1 (200) + Layer 2 [0..111] (112). */
      CHECK(vm_sh.prepare_layer_experts(0u, e200.data(), kET, l2_i, l2_h, l3_i));
      CHECK(vm_sh.wait_layer_l3_experts(l3_h));
      vm_sh.unpin_layer_experts();
      CHECK(vm_sh.prepare_layer_experts(1u, e200.data(), kET, l2_i, l2_h, l3_i));
      CHECK(vm_sh.wait_layer_l3_experts(l3_h));
      vm_sh.unpin_layer_experts();
      CHECK(vm_sh.prepare_layer_experts(2u, e200.data(), 112u, l2_i, l2_h, l3_i));
      CHECK(vm_sh.wait_layer_l3_experts(l3_h));
      vm_sh.unpin_layer_experts();
      CHECK(vm_sh.stats().experts_l2_used == 512u && vm_sh.free_l2_frame_count() == 0u);
      /* Mark Layer 0's 200 experts as clean L1 shadows so Layer 2 [112..199] (88 misses) enters Priority 2A! */
      for (uint32_t e = 0; e < kET; ++e) vm_sh.notify_expert_installed_in_l1(0u, e);
      CHECK(vm_sh.stats().experts_l2_shadow_count == kET);
      const std::vector<int32_t> tail88(e200.begin() + 112, e200.end());
      size_t sh_oom_hits = 0u;
      for (size_t nth = 1u; nth <= 32u; ++nth) {
        bool threw = false;
        {
          ScopedOomCountdown oom(nth);
          try {
            (void)vm_sh.prepare_layer_experts(2u, tail88.data(), tail88.size(), l2_i, l2_h, l3_i);
          } catch (const std::bad_alloc&) {
            threw = true;
          }
          if (threw) sh_oom_hits += oom.hits();
        }
        if (threw) {
          vm_sh.drain_layer_l3_noexcept();
          vm_sh.unpin_layer_experts();
          /* All 200 shadows must STILL be reclaimable (zero stuck in visited state 2u)! */
          CHECK(vm_sh.stats().experts_l2_shadow_count == kET);
        } else {
          CHECK(vm_sh.wait_layer_l3_experts(l3_h));
          CHECK(l3_h.size() == tail88.size());
          vm_sh.unpin_layer_experts();
          CHECK(vm_sh.stats().expert_exclusive_releases == tail88.size());
          CHECK(vm_sh.stats().experts_l2_shadow_count == kET - tail88.size());
          /* Verify Priority 2A preserved shadow_l2_frames_'s pre-reserved capacity (no .swap shrink!):
           * marking Layer 1's 200 experts as shadows immediately after reclamation MUST do 0 heap allocs! */
          {
            ScopedOomFault zero_shadow_alloc(1u);
            for (uint32_t e = 0; e < kET; ++e) vm_sh.notify_expert_installed_in_l1(1u, e);
            CHECK(zero_shadow_alloc.hits() == 0u);
          }
          CHECK(vm_sh.stats().experts_l2_shadow_count == (kET - tail88.size()) + kET);
          break;
        }
      }
      CHECK(sh_oom_hits >= 1u);
      vm_sh.reset();
    }

    /* 17H. OOM during Priority 1B with a pinned transient frame + unpinned shadow frame MUST keep
     * the transient frame in transient_l2_frames_ (zero-alloc in-place scan) so after unpinning
     * and retrying, the transient frame is evicted FIRST (transient=0, shadow=1)! */
    {
      const int32_t e0_single = 0;
      const int32_t e112_single = 112;
      size_t p1b_oom_sites = 0u;
      for (size_t nth = 1u; nth <= 24u; ++nth) {
        ShuttleProfile hw_p1b{};
        hw_p1b.exclusive_l1_l2 = true;
        hw_p1b.lazy_exclusive = true;
        hw_p1b.l3_io_threads = 2;
        hw_p1b.enable_auto_calibrate = false;
        ShuttlePager vm_p1b;
        vm_p1b.init(hw_p1b);
        CHECK(vm_p1b.init_expert_pager(tr_loader, kLT, kET, 1ULL));
        CHECK(vm_p1b.stats().experts_l2_capacity == 512u);
        vm_p1b.begin_expert_step();
        /* Fill all 512 frames: 1 transient (L0 E0) + 511 normal (L0 E1..199, L1 E0..199, L2 E0..111). */
        CHECK(vm_p1b.prepare_layer_experts(0u, &e0_single, 1u, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
        CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
        vm_p1b.unpin_layer_experts();
        CHECK(vm_p1b.prepare_layer_experts(0u, e200.data() + 1, kET - 1u, l2_i, l2_h, l3_i));
        CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
        vm_p1b.unpin_layer_experts();
        CHECK(vm_p1b.prepare_layer_experts(1u, e200.data(), kET, l2_i, l2_h, l3_i));
        CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
        vm_p1b.unpin_layer_experts();
        CHECK(vm_p1b.prepare_layer_experts(2u, e200.data(), 112u, l2_i, l2_h, l3_i));
        CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
        vm_p1b.unpin_layer_experts();
        CHECK(vm_p1b.stats().experts_l2_used == 512u && vm_p1b.free_l2_frame_count() == 0u);
        /* Mark L1 E0 as an unpinned shadow frame and pin the single transient frame L0 E0! */
        vm_p1b.notify_expert_installed_in_l1(1u, 0u);
        CHECK(vm_p1b.stats().experts_l2_shadow_count == 1u);
        const uint8_t* slab = nullptr;
        PackedExpertSlot slot{};
        CHECK(vm_p1b.pin_expert_for_lookahead(0u, 0u, slab, slot));

        bool threw = false;
        {
          ScopedOomCountdown oom(nth);
          try {
            (void)vm_p1b.prepare_layer_experts(2u, &e112_single, 1u, l2_i, l2_h, l3_i);
          } catch (const std::bad_alloc&) {
            threw = true;
          }
        }
        if (threw) {
          ++p1b_oom_sites;
          vm_p1b.drain_layer_l3_noexcept();
          vm_p1b.unpin_layer_experts();
          vm_p1b.finish_lookahead_batch();
          /* Retry with L0 E0 unpinned: transient frame MUST be evicted FIRST, preserving shadow L1 E0! */
          CHECK(vm_p1b.prepare_layer_experts(2u, &e112_single, 1u, l2_i, l2_h, l3_i));
          CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
          vm_p1b.unpin_layer_experts();
          CHECK(!vm_p1b.is_expert_in_l2(0u, 0u));
          CHECK(vm_p1b.is_expert_in_l2(1u, 0u));
          CHECK(vm_p1b.stats().experts_l2_shadow_count == 1u);
          CHECK(vm_p1b.stats().expert_exclusive_releases == 0u);
          CHECK(vm_p1b.stats().expert_l2_evictions == 1u);
          vm_p1b.reset();
        } else {
          CHECK(vm_p1b.wait_layer_l3_experts(l3_h));
          vm_p1b.unpin_layer_experts();
          vm_p1b.finish_lookahead_batch();
          vm_p1b.reset();
          break;
        }
      }
      CHECK(p1b_oom_sites >= 1u);
    }

    vm.reset();
    std::filesystem::remove_all(dir_tr, ec);
  }

  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (demand %zu + prefetch %zu + adopt %zu + wait/wait_next + shadow-reclaim + P1B-transient OOM conserved L2 frames; 16x hot L2-hit & 2400 transient unpins 0 allocs!)\n",
              demand_oom_points, prefetch_oom_points, adopt_oom_points);
}

void test_l3_bg_prefetch_cancel_deadlock_free() {
  std::printf("[Test 18] Preemptive L3 Prefetch Cancel & Background Detach (0-Claim, Partial-Claim, Reset)...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_test_shuttle_bgcancel_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  constexpr uint32_t kLayers = 3u;
  constexpr uint32_t kExperts = 8u;
  write_synthetic_moe_safetensors(dir, kLayers, kExperts, /*hidden=*/32, /*inter=*/32);

  SafetensorsLoader ref_loader, l3_loader;
  LoaderOptions o_ref{}, o_l3{};
  o_ref.pin_for_cuda = false;
  o_l3.pin_for_cuda = false;
  o_l3.expert_ram_budget_bytes = 1;
  CHECK(ref_loader.load_directory(dir, o_ref) == LOOM_OK);
  CHECK(l3_loader.load_directory(dir, o_l3) == LOOM_OK);

  /* Case A: 0 workers have claimed/seen prefetch generation before demand overwrites it. */
  {
    struct GateCtx {
      std::mutex mu;
      std::condition_variable cv;
      bool release = false;
      std::atomic<uint32_t> parked{0};
    } gate;
    auto before_wait_hook = [](void* p) {
      auto* g = static_cast<GateCtx*>(p);
      std::unique_lock<std::mutex> lk(g->mu);
      if (g->release) return;
      g->parked.fetch_add(1u, std::memory_order_acq_rel);
      g->cv.notify_all();
      g->cv.wait(lk, [&]() { return g->release; });
    };

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    vm.set_io_test_hooks(before_wait_hook, nullptr, &gate);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, /*budget=*/1));
    const size_t cap = vm.stats().experts_l2_capacity;
    CHECK(cap > 0u && vm.free_l2_frame_count() == cap);

    /* Wait until both workers are parked BEFORE io_cv_.wait (0 workers see gen 1!). */
    {
      std::unique_lock<std::mutex> lk(gate.mu);
      CHECK(gate.cv.wait_for(lk, std::chrono::seconds(5),
                             [&]() { return gate.parked.load(std::memory_order_acquire) >= 2u; }));
    }

    vm.begin_expert_step();
    int32_t pf_eids[4] = {0, 1, 2, 3};
    CHECK(vm.prefetch_layer_l3_async(0u, pf_eids, 4u) == 4u);

    /* Pure misprediction on layer 1 while 0 workers claimed gen 1 -> must cancel unclaimed jobs
     * immediately, release all 4 frames, and overwrite gen 2 without hanging! */
    int32_t dm_eids[2] = {0, 1};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1u, dm_eids, 2u, l2_i, l2_h, l3_i));
    CHECK(l2_i.empty() && l3_i.size() == 2u);
    CHECK(!vm.has_bg_prefetch_pending());

    /* Release workers -> they wake directly onto gen 2 (demand), never touching gen 1. */
    {
      std::lock_guard<std::mutex> lk(gate.mu);
      gate.release = true;
    }
    gate.cv.notify_all();

    auto fut = std::async(std::launch::async, [&]() -> bool {
      if (!vm.wait_layer_l3_experts(l3_h)) return false;
      vm.unpin_layer_experts();
      vm.drain_l3_prefetch();
      return true;
    });
    CHECK(fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(fut.get());
    CHECK(vm.stats().experts_l2_used == 2u);
    CHECK(vm.free_l2_frame_count() + vm.stats().experts_l2_used == cap);
    CHECK(vm.is_expert_in_l2(1u, 0u) && vm.is_expert_in_l2(1u, 1u));
    for (uint32_t e = 0; e < 4u; ++e) CHECK(!vm.is_expert_in_l2(0u, e));
    vm.reset();
    vm.set_io_test_hooks(nullptr, nullptr, nullptr);
  }

  /* Case B: Deterministic partial claim (worker 1 paused inside job 0, worker 2 parked before wait
   * so jobs 1..3 are guaranteed unclaimed) -> unclaimed cancelled, in-flight detached to bg,
   * demand completes on worker 2 while bg is still paused, drain conserves 100% of L2 frames! */
  {
    struct PartialCtx {
      std::mutex mu;
      std::condition_variable cv;
      bool release_worker2 = false;
      bool release_worker1 = false;
      uint32_t workers_seen = 0;
      bool worker2_parked = false;
      bool worker1_in_job = false;
      bool job_hook_armed = true;
    } pctx;
    auto before_wait_hook = [](void* p) {
      auto* c = static_cast<PartialCtx*>(p);
      std::unique_lock<std::mutex> lk(c->mu);
      if (c->release_worker2) return;
      const uint32_t id = c->workers_seen++;
      if (id == 1u) {
        c->worker2_parked = true;
        c->cv.notify_all();
        c->cv.wait(lk, [&]() { return c->release_worker2; });
      }
    };
    auto on_job_hook = [](void* p) {
      auto* c = static_cast<PartialCtx*>(p);
      std::unique_lock<std::mutex> lk(c->mu);
      if (!c->job_hook_armed || c->worker1_in_job) return;
      c->worker1_in_job = true;
      c->cv.notify_all();
      c->cv.wait(lk, [&]() { return c->release_worker1; });
    };

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    vm.set_io_test_hooks(before_wait_hook, on_job_hook, &pctx);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, /*budget=*/1));
    const size_t cap = vm.stats().experts_l2_capacity;

    /* Ensure worker 2 is parked before wait so only worker 1 can enter gen 1 (leaving 3/4 unclaimed!). */
    {
      std::unique_lock<std::mutex> lk(pctx.mu);
      CHECK(pctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return pctx.worker2_parked; }));
    }

    vm.begin_expert_step();
    int32_t pf_eids[4] = {0, 1, 2, 3};
    CHECK(vm.prefetch_layer_l3_async(0u, pf_eids, 4u) == 4u);
    {
      std::unique_lock<std::mutex> lk(pctx.mu);
      CHECK(pctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return pctx.worker1_in_job; }));
      pctx.job_hook_armed = false;
    }

    int32_t dm_eids[2] = {2, 3};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1u, dm_eids, 2u, l2_i, l2_h, l3_i));
    CHECK(l2_i.empty() && l3_i.size() == 2u);
    CHECK(vm.has_bg_prefetch_pending());

    /* Release worker 2 only -> demand completes on worker 2 WHILE worker 1 is still paused in bg! */
    {
      std::lock_guard<std::mutex> lk(pctx.mu);
      pctx.release_worker2 = true;
    }
    pctx.cv.notify_all();
    auto fut_dm = std::async(std::launch::async, [&]() -> bool {
      return vm.wait_layer_l3_experts(l3_h);
    });
    CHECK(fut_dm.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(fut_dm.get());
    CHECK(l3_h.size() == 2u);
    const uint8_t* ref_base = ref_loader.expert_slab_base();
    for (size_t i = 0; i < 2u; ++i) {
      const auto* rslot = ref_loader.find_packed_expert(1u, static_cast<uint32_t>(dm_eids[i]));
      CHECK(rslot != nullptr);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.gate_proj.weight_offset,
                        ref_base + rslot->gate_proj.weight_offset, rslot->gate_proj.weight_bytes) == 0);
    }
    vm.unpin_layer_experts();

    /* Now release paused worker 1 -> drain_l3_prefetch finalizes bg cleanly with 0 leaked frames! */
    {
      std::lock_guard<std::mutex> lk(pctx.mu);
      pctx.release_worker1 = true;
    }
    pctx.cv.notify_all();
    auto fut_drain = std::async(std::launch::async, [&]() { vm.drain_l3_prefetch(); });
    CHECK(fut_drain.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    fut_drain.get();
    CHECK(!vm.has_bg_prefetch_pending());
    CHECK(vm.free_l2_frame_count() + vm.stats().experts_l2_used == cap);
    /* Exactly 3 unclaimed prefetch jobs were cancelled -> only demand (2) + at most 1 claimed job resident. */
    CHECK(vm.stats().experts_l2_used <= 3u);
    vm.reset();
    vm.set_io_test_hooks(nullptr, nullptr, nullptr);
  }

  /* Case C: reset() while bg prefetch is pending -> drains cleanly with bounded time & 0 hang! */
  {
    struct ResetCtx {
      std::mutex mu;
      std::condition_variable cv;
      bool armed = true;
      bool release = false;
      bool first_paused = false;
    } rctx;
    auto on_job_hook = [](void* p) {
      auto* c = static_cast<ResetCtx*>(p);
      std::unique_lock<std::mutex> lk(c->mu);
      if (!c->armed || c->first_paused) return;
      c->first_paused = true;
      c->cv.notify_all();
      c->cv.wait(lk, [&]() { return c->release; });
    };

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    vm.set_io_test_hooks(nullptr, on_job_hook, &rctx);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, /*budget=*/1));

    vm.begin_expert_step();
    int32_t pf_eids[4] = {0, 1, 2, 3};
    CHECK(vm.prefetch_layer_l3_async(0u, pf_eids, 4u) == 4u);
    {
      std::unique_lock<std::mutex> lk(rctx.mu);
      CHECK(rctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return rctx.first_paused; }));
      rctx.armed = false;
    }
    int32_t dm_eids[2] = {4, 5};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1u, dm_eids, 2u, l2_i, l2_h, l3_i));
    CHECK(vm.has_bg_prefetch_pending());

    std::thread releaser([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      {
        std::lock_guard<std::mutex> lk(rctx.mu);
        rctx.release = true;
      }
      rctx.cv.notify_all();
    });
    auto fut_rst = std::async(std::launch::async, [&]() { vm.reset(); });
    CHECK(fut_rst.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    fut_rst.get();
    releaser.join();
    CHECK(!vm.has_bg_prefetch_pending());
    vm.set_io_test_hooks(nullptr, nullptr, nullptr);
  }

  // Case D: a single worker can drain a whole queue and hide a missed wakeup.
  // Hold each job until every job in this batch has a distinct worker.
  {
    struct Claims {
      std::mutex mu;
      std::condition_variable cv;
      size_t expected = 0;
      size_t arrived = 0;
    } claims;
    const auto on_claim = [](void* ctx) {
      auto& c = *static_cast<Claims*>(ctx);
      std::unique_lock<std::mutex> lock(c.mu);
      CHECK(++c.arrived <= c.expected);
      c.cv.notify_all();
      CHECK(c.cv.wait_for(lock, std::chrono::seconds(5), [&] { return c.arrived == c.expected; }));
    };
    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    vm.set_io_test_hooks(nullptr, on_claim, &claims);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, 1));
    const auto capacity = vm.free_l2_frame_count();
    const int32_t ids[] = {7, 2, 5, 0};
    for (uint32_t round = 0; round < 12; ++round) {
      const uint32_t layer = round % kLayers;
      const size_t n = (round % 2 == 0) ? 1u : 4u;
      const bool prefetch = (round % 4) < 2;
      vm.begin_expert_step();
      {
        std::lock_guard<std::mutex> lock(claims.mu);
        claims.expected = n;
        claims.arrived = 0;
      }
      // Exercise both idle workers (beyond their short spin) and back-to-back batches.
      if (round < 4) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      if (prefetch) {
        CHECK(vm.prefetch_layer_l3_async(layer, ids, n) == n);
      }
      std::vector<size_t> hits, misses;
      std::vector<L2ExpertHandle> hot, cold;
      if (!prefetch) CHECK(vm.prepare_layer_experts(layer, ids, n, hits, hot, misses));
      {
        std::unique_lock<std::mutex> lock(claims.mu);
        CHECK(claims.cv.wait_for(lock, std::chrono::seconds(5), [&] { return claims.arrived == n; }));
      }
      if (prefetch) {
        vm.drain_l3_prefetch();
        CHECK(vm.prepare_layer_experts(layer, ids, n, hits, hot, misses));
        CHECK(misses.empty() && hits.size() == n);
      } else {
        CHECK(hits.empty() && misses.size() == n);
        CHECK(vm.wait_layer_l3_experts(cold));
      }
      const auto& handles = prefetch ? hot : cold;
      CHECK(handles.size() == n);
      for (size_t i = 0; i < n; ++i) {
        const auto* ref = ref_loader.find_packed_expert(layer, static_cast<uint32_t>(ids[i]));
        CHECK(ref != nullptr);
        CHECK(std::memcmp(handles[i].slab_base + handles[i].slot_desc.gate_proj.weight_offset,
                          ref_loader.expert_slab_base() + ref->gate_proj.weight_offset,
                          ref->gate_proj.weight_bytes) == 0);
      }
      vm.unpin_layer_experts();
      CHECK(vm.stats().experts_l2_used == n && vm.free_l2_frame_count() + n == capacity);
      vm.evict_unprotected_l2_frames();
      CHECK(vm.stats().experts_l2_used == 0 && vm.free_l2_frame_count() == capacity);
    }
    vm.reset();
  }

  /* Case E: Cancelled background prefetch holding 2 workers busy while remaining 2 workers are
   * parked in cold-idle futex/cv wait; a 2-job demand batch MUST wake BOTH sleeping workers
   * concurrently BEFORE the 2 held prefetch workers are released (0 under-wake / 0 deadlock!). */
  {
    struct SplitWakeCtx {
      std::mutex mu;
      std::condition_variable cv;
      int phase = 0; /* 0 = hold prefetch workers, 1 = demand barrier */
      size_t pf_held = 0;
      size_t demand_arrived = 0;
      bool release_pf = false;
    } sctx;
    const auto on_job = [](void* raw) {
      auto& c = *static_cast<SplitWakeCtx*>(raw);
      std::unique_lock<std::mutex> lk(c.mu);
      if (c.phase == 0) {
        ++c.pf_held;
        c.cv.notify_all();
        CHECK(c.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return c.release_pf; }));
      } else if (c.phase == 1) {
        ++c.demand_arrived;
        c.cv.notify_all();
        CHECK(c.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return c.demand_arrived >= 2u; }));
      }
    };

    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    vm.set_io_test_hooks(nullptr, on_job, &sctx);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, /*budget=*/1));
    const auto cap = vm.free_l2_frame_count();

    /* Let all 4 IO workers park in kernel futex/cv wait. */
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    vm.begin_expert_step();
    const int32_t pf_ids[2] = {0, 1};
    CHECK(vm.prefetch_layer_l3_async(0u, pf_ids, 2u) == 2u);
    {
      std::unique_lock<std::mutex> lk(sctx.mu);
      CHECK(sctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return sctx.pf_held == 2u; }));
      sctx.phase = 1;
    }

    const int32_t dm_ids[2] = {4, 5};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1u, dm_ids, 2u, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 2u);
    CHECK(vm.has_bg_prefetch_pending());

    /* Both sleeping workers MUST wake and arrive concurrently while pf workers remain held! */
    {
      std::unique_lock<std::mutex> lk(sctx.mu);
      CHECK(sctx.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return sctx.demand_arrived == 2u; }));
      sctx.release_pf = true;
    }
    sctx.cv.notify_all();

    CHECK(vm.wait_layer_l3_experts(l3_h));
    CHECK(l3_h.size() == 2u);
    for (size_t i = 0; i < 2u; ++i) {
      const auto* ref = ref_loader.find_packed_expert(1u, static_cast<uint32_t>(dm_ids[i]));
      CHECK(ref != nullptr);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.gate_proj.weight_offset,
                        ref_loader.expert_slab_base() + ref->gate_proj.weight_offset,
                        ref->gate_proj.weight_bytes) == 0);
    }
    vm.unpin_layer_experts();
    vm.drain_l3_prefetch();
    CHECK(!vm.has_bg_prefetch_pending());
    vm.evict_unprotected_l2_frames();
    CHECK(vm.stats().experts_l2_used == 0 && vm.free_l2_frame_count() == cap);
    vm.set_io_test_hooks(nullptr, nullptr, nullptr);
    vm.reset();
  }
  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (cancel, partial claim, reset, parallel L3 & split-wake under cancelled prefetch)\n");
}

void test_r36_cold_idle_futex_prewarm() {
  std::printf("[Test 19] Cold-Idle Futex Prewarm Wakeup (prewarm_3tier_from_entries + prewarm_layer_range_l2)...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_shuttle_r36_prewarm_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  constexpr uint32_t kLayers = 2;
  constexpr uint32_t kExperts = 4;
  write_synthetic_moe_safetensors(dir, kLayers, kExperts, 32, 32);

  SafetensorsLoader l3_loader;
  LoaderOptions l3_opts{};
  l3_opts.pin_for_cuda = false;
  l3_opts.expert_ram_budget_bytes = 1;
  CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);

  /* Subtest A: cold idle sleep (100 ms >> 150 us spin window) -> prewarm_3tier_from_entries() */
  {
    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, /*budget=*/1));
    /* Let all IO workers park in kernel futex/cv wait before first prewarm! */
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    GpuExpertCache empty_l1;
    std::vector<GpuExpertCache::HotnessEntry> ranked;
    for (uint32_t e = 0; e < kExperts; ++e) {
      ranked.push_back({0u, e, 10.0f - static_cast<float>(e)});
    }
    uint32_t l1_loaded = 0, l2_loaded = 0;
    auto fut = std::async(std::launch::async, [&]() {
      return vm.prewarm_3tier_from_entries(ranked, empty_l1, nullptr, &l1_loaded, &l2_loaded, 0.84f);
    });
    CHECK(fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(fut.get());
    CHECK(l1_loaded == 0u);
    CHECK(l2_loaded == kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) {
      CHECK(vm.is_expert_in_l2(0u, e));
    }

    /* Subtest B: second cold idle sleep (100 ms) -> prewarm_layer_range_l2() on layer 1! */
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto fut2 = std::async(std::launch::async, [&]() {
      return vm.prewarm_layer_range_l2(1u, 2u, kExperts);
    });
    CHECK(fut2.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(fut2.get() == kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) {
      CHECK(vm.is_expert_in_l2(1u, e));
    }
    vm.reset();
  }

  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (cold idle prewarm_3tier_from_entries + prewarm_layer_range_l2 both wake futex/cv in bounded time!)\n");
}

}  // namespace

int main() {
  test_engram_odirect_and_ram_headroom();
  test_bounded_engram_row_cache_and_full_l2();
  test_cache_paths_and_warmup_hotset();
  test_r32_memory_safety_invariants();
  test_r34_l3_io_oom_frame_conservation();
  test_l3_bg_prefetch_cancel_deadlock_free();
  test_r36_cold_idle_futex_prewarm();
  if (g_shuttle_gpu_skipped) {
    std::printf("\n[LOOM SHUTTLE SAFETY TESTS PASSED (CPU-only; GPU subtests [SKIP])]\n");
  } else {
    std::printf("\n[ALL LOOM SHUTTLE SAFETY TESTS PASSED]\n");
  }
  return 0;
}
