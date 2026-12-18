#include "loom_ext_qwen4.h"
#include "memory/shuttle_kv_pool.hpp"
#include "runtime/gpu_types.hpp"
#include "runtime/graph_runner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define LOOM_CHECK(cond)                                                               \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);           \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

int main() {
  LoomCudaDeviceInfo info{};
  if (loom_cuda_probe_device(0, &info) != 0) {
    const char* req = std::getenv("LOOM_REQUIRE_GPU");
    if (req && std::strcmp(req, "1") == 0) {
      std::fprintf(stderr, "[FAIL] test_shuttle_kv_pool: No GPU available (LOOM_REQUIRE_GPU=1)\n");
      return 1;
    }
    std::printf("[SKIP] test_shuttle_kv_pool: No GPU available; skipping GPU KV pool tests.\n");
    return 0;
  }
  void* stream = nullptr;
  LOOM_CHECK(loom_cuda_stream_create(&stream) == 0 && stream != nullptr);

  uint64_t vram = 0, host_pin = 0;

  /* 1. RecurrentStatePool: Slot 0 Sink + alloc/free + Ping-Pong swap. */
  {
    loom::memory::RecurrentStatePool rpool;
    LOOM_CHECK(rpool.init(stream, /*num_linear=*/2, /*delta=*/4096, /*conv=*/256, /*ple=*/512,
                          /*num_slots=*/4, &vram));
    LOOM_CHECK(rpool.ready());
    LOOM_CHECK(rpool.num_slots() == 4);
    LOOM_CHECK(rpool.free_slot_count() == 3); /* Slots 1, 2, 3 free; Slot 0 = Sink */

    const int32_t s1 = rpool.alloc_slot(stream, true);
    const int32_t s2 = rpool.alloc_slot(stream, true);
    const int32_t s3 = rpool.alloc_slot(stream, true);
    LOOM_CHECK(s1 >= 1 && s2 >= 1 && s3 >= 1);
    LOOM_CHECK(s1 != s2 && s2 != s3 && s1 != s3);
    LOOM_CHECK(rpool.alloc_slot(stream, false) == -1);
    LOOM_CHECK(rpool.delta_slot_ptr(0, s1) != rpool.delta_slot_ptr(0, 0));
    LOOM_CHECK(rpool.ple_conv_slot_ptr(s2) != rpool.ple_conv_slot_ptr(0));

    rpool.free_slot(0); /* Sink slot 0 must NEVER enter free list! */
    LOOM_CHECK(rpool.free_slot_count() == 0);
    rpool.free_slot(s2);
    rpool.free_slot(s2); /* Double-free must be a safe no-op! */
    LOOM_CHECK(rpool.free_slot_count() == 1);
    LOOM_CHECK(rpool.alloc_slot(stream, false) == s2);
    rpool.reset();
    LOOM_CHECK(vram == 0);
  }

  /* 2. ShuttleKvPool: Page 0 Sink + L1 Zero-Copy Radix Sharing + CoW + LRU Eviction. */
  {
    loom::memory::ShuttleKvPoolConfig cfg{};
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.idx_head_dim = 128;
    cfg.idx_compress_ratio = 4;
    cfg.page_size = 16;
    cfg.num_pages = 7; /* Page 0 Sink + 6 usable physical pages (1..6) */
    cfg.max_reqs = 5;  /* Req 0 Sink + 4 usable request slots (1..4) */
    cfg.max_pages_per_seq = 8;
    cfg.fp8_kv = true;

    loom::memory::ShuttleKvPool kpool;
    LOOM_CHECK(kpool.init(stream, cfg, &vram, &host_pin));
    LOOM_CHECK(kpool.ready());
    LOOM_CHECK(kpool.available_pages() == 6);

    const int32_t req_a = kpool.alloc_req_slot();
    LOOM_CHECK(req_a >= 1);
    LOOM_CHECK(kpool.ensure_pages(stream, req_a, 3));
    const int32_t pa0 = kpool.logical_to_phys_page(req_a, 0);
    const int32_t pa1 = kpool.logical_to_phys_page(req_a, 1);
    const int32_t pa2 = kpool.logical_to_phys_page(req_a, 2);
    LOOM_CHECK(pa0 >= 1 && pa1 >= 1 && pa2 >= 1);
    const uint64_t hashes_a[3] = {0x1111ULL, 0x2222ULL, 0x3333ULL};
    kpool.register_committed_pages(req_a, hashes_a, 3);

    /* Sequence B matches prefix [H0, H1, H999] WHILE Seq A is STILL ACTIVE -> zero-copy L1 share of pa0 & pa1! */
    const int32_t req_b = kpool.alloc_req_slot();
    LOOM_CHECK(req_b >= 1 && req_b != req_a);
    const uint64_t hashes_b[3] = {0x1111ULL, 0x2222ULL, 0x9999ULL};
    const int32_t matched_b = kpool.match_prefix_l1(stream, req_b, hashes_b, 3);
    LOOM_CHECK(matched_b == 2);
    LOOM_CHECK(kpool.logical_to_phys_page(req_b, 0) == pa0);
    LOOM_CHECK(kpool.logical_to_phys_page(req_b, 1) == pa1);

    /* CoW: Seq B appends logical page 2 -> MUST get a brand-new private page != pa2! */
    LOOM_CHECK(kpool.ensure_pages(stream, req_b, 3));
    const int32_t pb2 = kpool.logical_to_phys_page(req_b, 2);
    LOOM_CHECK(pb2 >= 1 && pb2 != pa0 && pb2 != pa1 && pb2 != pa2);
    LOOM_CHECK(kpool.available_pages() == 2);

    /* Release Seq A -> pa0 & pa1 STILL pinned by Seq B; pa2 moves to L1 Radix LRU! */
    kpool.free_req_slot(stream, req_a, true);
    auto st = kpool.stats();
    LOOM_CHECK(st.active_pages == 3);
    LOOM_CHECK(st.cached_l1_pages == 1);
    LOOM_CHECK(st.free_pages == 2);

    /* Sequence C allocates 3 pages -> takes 2 free + evicts LRU pa2 (NEVER evicting active pages!). */
    const int32_t req_c = kpool.alloc_req_slot();
    LOOM_CHECK(kpool.ensure_pages(stream, req_c, 3));
    st = kpool.stats();
    LOOM_CHECK(st.active_pages == 6);
    LOOM_CHECK(st.cached_l1_pages == 0);
    LOOM_CHECK(st.free_pages == 0);
    LOOM_CHECK(st.l1_radix_evictions == 1);
    LOOM_CHECK(st.l1_radix_page_hits == 2);

    /* Verify GPU d_req_page_table row for req_b matches [pa0, pa1, pb2] on device! */
    std::vector<int32_t> h_row(static_cast<size_t>(cfg.max_pages_per_seq), -1);
    const size_t row_off = static_cast<size_t>(req_b) * static_cast<size_t>(cfg.max_pages_per_seq) * sizeof(int32_t);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, h_row.data(),
                                    static_cast<const uint8_t*>(static_cast<const void*>(kpool.d_req_page_table())) + row_off,
                                    h_row.size() * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    LOOM_CHECK(h_row[0] == pa0 && h_row[1] == pa1 && h_row[2] == pb2 && h_row[3] == 0);

    kpool.free_req_slot(stream, req_b, false);
    kpool.free_req_slot(stream, req_b, false); /* Double-free must be a safe no-op! */
    kpool.free_req_slot(stream, req_c, false);
    /* Verify freed GPU d_req_page_table row was reset back to Sink Page 0. */
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, h_row.data(),
                                    static_cast<const uint8_t*>(static_cast<const void*>(kpool.d_req_page_table())) + row_off,
                                    h_row.size() * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    LOOM_CHECK(h_row[0] == 0 && h_row[1] == 0 && h_row[2] == 0);
    kpool.reset();
    LOOM_CHECK(vram == 0 && host_pin == 0);
  }

  /* 3. LoomGraphRunner: StepMeta upload + bucket selection. */
  {
    loom::runtime::LoomGraphRunner runner;
    LOOM_CHECK(runner.init_meta(&vram));
    loom::runtime::LoomStepMeta meta{};
    meta.clear_to_sink();
    LOOM_CHECK(meta.positions[0] == -1 && meta.positions[63] == -1);
    meta.positions[0] = 42;
    meta.req_slots[0] = 3;
    LOOM_CHECK(runner.upload_meta(stream, meta));
    int32_t pos0 = 0;
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, &pos0, runner.d_positions(), sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    LOOM_CHECK(pos0 == 42);
    LOOM_CHECK(loom::runtime::LoomGraphRunner::select_batch_bucket(1) == 1);
    LOOM_CHECK(loom::runtime::LoomGraphRunner::select_batch_bucket(3) == 4);
    LOOM_CHECK(loom::runtime::LoomGraphRunner::select_batch_bucket(5) == 8);
    LOOM_CHECK(loom::runtime::LoomGraphRunner::select_batch_bucket(12) == 16);
    LOOM_CHECK(loom::runtime::LoomGraphRunner::select_batch_bucket(25) == 32);
    runner.clear();
    LOOM_CHECK(vram == 0);
  }

  /* 4. Phase C Two-Tier ShuttleKvPool (L1 VRAM + L2 Host-Mapped):
   *    L1->L2 Radix demotion with device data integrity + L2 Radix hit + seamless L2 overflow! */
  {
    loom::memory::ShuttleKvPoolConfig cfg{};
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.idx_head_dim = 128;
    cfg.idx_compress_ratio = 4;
    cfg.page_size = 16;
    cfg.num_pages = 5;     /* Page 0 Sink + 4 usable L1 VRAM pages (1..4) */
    cfg.l2_num_pages = 6;  /* 6 usable L2 Host-Mapped pages (5..10) */
    cfg.max_reqs = 5;
    cfg.max_pages_per_seq = 12;
    cfg.fp8_kv = true;

    loom::memory::ShuttleKvPool kpool;
    LOOM_CHECK(kpool.init(stream, cfg, &vram, &host_pin));
    LOOM_CHECK(kpool.has_l2());
    LOOM_CHECK(kpool.available_pages() == 10);
    LOOM_CHECK(host_pin > 0);

    /* Allocate 2 L1 pages on Seq A, write recognizable bytes into Layer 0 K/V/idx_grp of page 0,
     * register Radix hashes, and release Seq A so pages move into L1 Radix LRU. */
    const int32_t req_a = kpool.alloc_req_slot();
    LOOM_CHECK(req_a >= 1);
    LOOM_CHECK(kpool.ensure_pages(stream, req_a, 2));
    const int32_t pa0 = kpool.logical_to_phys_page(req_a, 0);
    const int32_t pa1 = kpool.logical_to_phys_page(req_a, 1);
    LOOM_CHECK(pa0 >= 1 && pa0 < cfg.num_pages && pa1 >= 1 && pa1 < cfg.num_pages);

    const size_t kv_pb = static_cast<size_t>(cfg.page_size) * cfg.num_kv_heads * cfg.head_dim;
    const size_t grp_pb = static_cast<size_t>(cfg.page_size / cfg.idx_compress_ratio) * cfg.idx_head_dim * 2ULL;
    std::vector<uint8_t> k_pat(kv_pb, 0x5Au);
    std::vector<uint8_t> g_pat(grp_pb, 0xA5u);
    k_pat[0] = 0x13u;
    k_pat[kv_pb - 1] = 0x7Eu;
    g_pat[0] = 0x42u;
    g_pat[grp_pb - 1] = 0x99u;
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.k_pool_ptr(0)) + static_cast<size_t>(pa0) * kv_pb,
                                    k_pat.data(), kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_grp_pool_ptr(0)) + static_cast<size_t>(pa0) * grp_pb,
                                    g_pat.data(), grp_pb) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);

    const uint64_t hashes_a[2] = {0xAAAA1111ULL, 0xBBBB2222ULL};
    kpool.register_committed_pages(req_a, hashes_a, 2);
    kpool.free_req_slot(stream, req_a, true);
    auto st = kpool.stats();
    LOOM_CHECK(st.cached_l1_pages == 2 && st.free_l1_pages == 2 && st.free_l2_pages == 6);

    /* Allocate 7 pages on Seq B (> 4 L1 capacity!):
     *   - Takes 2 free L1 pages + demotes BOTH cached L1 pages (pa0, pa1) into L2 + overflows 3 pages into L2! */
    const int32_t req_b = kpool.alloc_req_slot();
    LOOM_CHECK(req_b >= 1);
    LOOM_CHECK(kpool.ensure_pages(stream, req_b, 7));
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    st = kpool.stats();
    LOOM_CHECK(st.active_pages == 7 && st.active_l1_pages == 4 && st.active_l2_pages == 3);
    LOOM_CHECK(st.l1_to_l2_demotions == 2 && st.l1_radix_evictions == 0);
    LOOM_CHECK(st.cached_l2_pages == 2 && st.free_l2_pages == 1);

    /* Sequence C matches [0xAAAA1111, 0xBBBB2222] -> ZERO-COPY L2 Radix Prefix Hit + intact device data! */
    const int32_t req_c = kpool.alloc_req_slot();
    LOOM_CHECK(req_c >= 1);
    LOOM_CHECK(kpool.match_prefix_l1(stream, req_c, hashes_a, 2) == 2);
    const int32_t pc0 = kpool.logical_to_phys_page(req_c, 0);
    const int32_t pc1 = kpool.logical_to_phys_page(req_c, 1);
    LOOM_CHECK(pc0 >= cfg.num_pages && pc1 >= cfg.num_pages && pc0 != pc1);
    st = kpool.stats();
    LOOM_CHECK(st.l2_radix_page_hits == 2 && st.active_l2_pages == 5);

    /* Verify exact byte-for-byte integrity of demoted L2 page pc0 (both K_l2 and idx_k_grp_pool[pc0])! */
    std::vector<uint8_t> k_read(kv_pb, 0u);
    std::vector<uint8_t> g_read(grp_pb, 0u);
    const size_t pc0_loc = static_cast<size_t>(pc0 - cfg.num_pages);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, k_read.data(),
                                    static_cast<const uint8_t*>(kpool.k_pool_l2_ptr(0)) + pc0_loc * kv_pb,
                                    kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, g_read.data(),
                                    static_cast<const uint8_t*>(kpool.idx_k_grp_pool_ptr(0)) + static_cast<size_t>(pc0) * grp_pb,
                                    grp_pb) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    LOOM_CHECK(k_read == k_pat);
    LOOM_CHECK(g_read == g_pat);

    kpool.free_req_slot(stream, req_b, false);
    kpool.free_req_slot(stream, req_c, false);
    kpool.reset();
    LOOM_CHECK(vram == 0 && host_pin == 0);
  }

  /* 5. Adversarial Round-2 Checks:
   *    (a) release_pages_from() zeroes GPU d_req_page_table tail immediately;
   *    (b) ensure_pages() suppresses pointless L1->L2 demote-then-overwrite thrashing under L2 pressure;
   *    (c) loom_dev_gather_kv_pages_to_contiguous_shuttle() gathers L1 + L2 pages byte-exact in 1 launch! */
  {
    loom::memory::ShuttleKvPoolConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.idx_head_dim = 128;
    cfg.idx_compress_ratio = 4;
    cfg.page_size = 16;
    cfg.num_pages = 4;    /* Page 0 Sink + 3 usable L1 pages (1..3) */
    cfg.l2_num_pages = 3; /* 3 usable L2 pages (4..6) */
    cfg.max_reqs = 4;
    cfg.max_pages_per_seq = 8;
    cfg.fp8_kv = true;

    loom::memory::ShuttleKvPool kpool;
    LOOM_CHECK(kpool.init(stream, cfg, &vram, &host_pin));

    /* (a) release_pages_from(stream, ...) must sync trimmed tail on GPU to Sink Page 0! */
    const int32_t req_t = kpool.alloc_req_slot();
    LOOM_CHECK(kpool.ensure_pages(stream, req_t, 5));
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    kpool.release_pages_from(stream, req_t, 2, false);
    std::vector<int32_t> h_row(static_cast<size_t>(cfg.max_pages_per_seq), -1);
    const size_t row_off = static_cast<size_t>(req_t) * static_cast<size_t>(cfg.max_pages_per_seq) * sizeof(int32_t);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, h_row.data(),
                                    static_cast<const uint8_t*>(static_cast<const void*>(kpool.d_req_page_table())) + row_off,
                                    h_row.size() * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    LOOM_CHECK(h_row[0] > 0 && h_row[1] > 0 && h_row[2] == 0 && h_row[3] == 0 && h_row[4] == 0);
    kpool.free_req_slot(stream, req_t, false);

    /* (b) Fill all 3 L1 pages with cached Radix pages, then allocate ALL 6 pages (3 L1 + 3 L2) on req_big:
     *     l2_overflow_need == 3 == l2_avail -> 0 demoted pages could survive -> MUST perform 0 demotions! */
    const int32_t req_r = kpool.alloc_req_slot();
    LOOM_CHECK(kpool.ensure_pages(stream, req_r, 3));
    const uint64_t hr[3] = {0xD1ULL, 0xD2ULL, 0xD3ULL};
    kpool.register_committed_pages(req_r, hr, 3);
    kpool.free_req_slot(stream, req_r, true);

    const int32_t req_big = kpool.alloc_req_slot();
    LOOM_CHECK(kpool.ensure_pages(stream, req_big, 6));
    auto st = kpool.stats();
    LOOM_CHECK(st.active_pages == 6 && st.active_l1_pages == 3 && st.active_l2_pages == 3);
    LOOM_CHECK(st.l1_to_l2_demotions == 0 && st.l1_radix_evictions == 3);

    /* (c) Populate page 0 (L1) and page 4 (L2) with distinct patterns, then gather 70 tokens (5 pages)
     *     into contiguous buffers via loom_dev_gather_kv_pages_to_contiguous_shuttle() and verify byte-exact! */
    const int32_t p_l1 = kpool.logical_to_phys_page(req_big, 0);
    const int32_t p_l2 = kpool.logical_to_phys_page(req_big, 4);
    LOOM_CHECK(p_l1 >= 1 && p_l1 < cfg.num_pages);
    LOOM_CHECK(p_l2 >= cfg.num_pages);

    const size_t kv_tok = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
    const size_t sf_tok = static_cast<size_t>(cfg.num_kv_heads) * (cfg.head_dim / 32u) * 2ULL;
    const size_t idx_tok = static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
    const size_t kv_pb = static_cast<size_t>(cfg.page_size) * kv_tok;
    const size_t sf_pb = static_cast<size_t>(cfg.page_size) * sf_tok;
    const size_t raw_pb = static_cast<size_t>(cfg.page_size) * idx_tok;
    const size_t grp_pb = static_cast<size_t>(cfg.page_size / cfg.idx_compress_ratio) * idx_tok;

    std::vector<uint8_t> k_p0(kv_pb, 0x31u), v_p0(kv_pb, 0x41u), sf_p0(sf_pb, 0x51u), raw_p0(raw_pb, 0x61u), grp_p0(grp_pb, 0x71u);
    std::vector<uint8_t> k_p4(kv_pb, 0x39u), v_p4(kv_pb, 0x49u), sf_p4(sf_pb, 0x59u), raw_p4(raw_pb, 0x69u), grp_p4(grp_pb, 0x79u);
    const size_t p4_loc = static_cast<size_t>(p_l2 - cfg.num_pages);

    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.k_pool_ptr(0)) + static_cast<size_t>(p_l1) * kv_pb, k_p0.data(), kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.v_pool_ptr(0)) + static_cast<size_t>(p_l1) * kv_pb, v_p0.data(), kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.k_sf_pool_ptr(0)) + static_cast<size_t>(p_l1) * sf_pb, sf_p0.data(), sf_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_raw_pool_ptr(0)) + static_cast<size_t>(p_l1) * raw_pb, raw_p0.data(), raw_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_grp_pool_ptr(0)) + static_cast<size_t>(p_l1) * grp_pb, grp_p0.data(), grp_pb) == 0);

    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.k_pool_l2_ptr(0)) + p4_loc * kv_pb, k_p4.data(), kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.v_pool_l2_ptr(0)) + p4_loc * kv_pb, v_p4.data(), kv_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.k_sf_pool_l2_ptr(0)) + p4_loc * sf_pb, sf_p4.data(), sf_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_raw_pool_ptr(0)) + static_cast<size_t>(p_l2) * raw_pb, raw_p4.data(), raw_pb) == 0);
    LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_grp_pool_ptr(0)) + static_cast<size_t>(p_l2) * grp_pb, grp_p4.data(), grp_pb) == 0);

    const int32_t n_tok = 70; /* 4 full pages (64) + 6 tail tokens on page 4 (L2)! */
    const int32_t n_grp = n_tok / static_cast<int32_t>(cfg.idx_compress_ratio); /* 17 groups (1 group on page 4) */
    void *dk = nullptr, *dksf = nullptr, *dv = nullptr, *dvsf = nullptr, *draw = nullptr, *dgrp = nullptr;
    LOOM_CHECK(loom_cuda_malloc(&dk, static_cast<size_t>(n_tok) * kv_tok) == 0);
    LOOM_CHECK(loom_cuda_malloc(&dv, static_cast<size_t>(n_tok) * kv_tok) == 0);
    LOOM_CHECK(loom_cuda_malloc(&dksf, static_cast<size_t>(n_tok) * sf_tok) == 0);
    LOOM_CHECK(loom_cuda_malloc(&dvsf, static_cast<size_t>(n_tok) * sf_tok) == 0);
    LOOM_CHECK(loom_cuda_malloc(&draw, static_cast<size_t>(n_tok) * idx_tok) == 0);
    LOOM_CHECK(loom_cuda_malloc(&dgrp, static_cast<size_t>(n_grp) * idx_tok) == 0);

    const LoomKvShuttleView sv = kpool.shuttle_view(0);
    LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gather_kv_pages_to_contiguous_shuttle, stream, LoomKvShuttleGatherDesc{.shuttle = &sv, .idx_k_grp_pool_bf16 = kpool.idx_k_grp_pool_ptr(0), .idx_k_raw_pool_bf16 = kpool.idx_k_raw_pool_ptr(0), .req_page_table_dev = kpool.d_req_page_table(), .req_slot = req_big, .max_pages_per_seq = cfg.max_pages_per_seq, .num_tokens = n_tok, .num_kv_heads = static_cast<int32_t>(cfg.num_kv_heads), .head_dim = static_cast<int32_t>(cfg.head_dim), .idx_head_dim = static_cast<int32_t>(cfg.idx_head_dim), .idx_compress_ratio = static_cast<int32_t>(cfg.idx_compress_ratio), .fp8_kv = 1, .dst_k = dk, .dst_k_sf = dksf, .dst_v = dv, .dst_v_sf = dvsf, .dst_idx_k_raw = draw, .dst_idx_k_grp = dgrp}) == 0);

    std::vector<uint8_t> out_k(static_cast<size_t>(n_tok) * kv_tok, 0u);
    std::vector<uint8_t> out_v(static_cast<size_t>(n_tok) * kv_tok, 0u);
    std::vector<uint8_t> out_ksf(static_cast<size_t>(n_tok) * sf_tok, 0u);
    std::vector<uint8_t> out_raw(static_cast<size_t>(n_tok) * idx_tok, 0u);
    std::vector<uint8_t> out_grp(static_cast<size_t>(n_grp) * idx_tok, 0u);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, out_k.data(), dk, out_k.size()) == 0);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, out_v.data(), dv, out_v.size()) == 0);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, out_ksf.data(), dksf, out_ksf.size()) == 0);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, out_raw.data(), draw, out_raw.size()) == 0);
    LOOM_CHECK(loom_cuda_memcpy_d2h(stream, out_grp.data(), dgrp, out_grp.size()) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);

    /* Verify Page 0 (L1, tokens 0..15) and Page 4 (L2, tail tokens 64..69 & group 16) are 100% byte-exact! */
    LOOM_CHECK(std::equal(k_p0.begin(), k_p0.end(), out_k.begin()));
    LOOM_CHECK(std::equal(v_p0.begin(), v_p0.end(), out_v.begin()));
    LOOM_CHECK(std::equal(sf_p0.begin(), sf_p0.end(), out_ksf.begin()));
    LOOM_CHECK(std::equal(raw_p0.begin(), raw_p0.end(), out_raw.begin()));
    LOOM_CHECK(std::equal(grp_p0.begin(), grp_p0.end(), out_grp.begin()));
    LOOM_CHECK(std::equal(k_p4.begin(), k_p4.begin() + static_cast<ptrdiff_t>(6u * kv_tok),
                          out_k.begin() + static_cast<ptrdiff_t>(64u * kv_tok)));
    LOOM_CHECK(std::equal(v_p4.begin(), v_p4.begin() + static_cast<ptrdiff_t>(6u * kv_tok),
                          out_v.begin() + static_cast<ptrdiff_t>(64u * kv_tok)));
    LOOM_CHECK(std::equal(sf_p4.begin(), sf_p4.begin() + static_cast<ptrdiff_t>(6u * sf_tok),
                          out_ksf.begin() + static_cast<ptrdiff_t>(64u * sf_tok)));
    LOOM_CHECK(std::equal(raw_p4.begin(), raw_p4.begin() + static_cast<ptrdiff_t>(6u * idx_tok),
                          out_raw.begin() + static_cast<ptrdiff_t>(64u * idx_tok)));
    LOOM_CHECK(std::equal(grp_p4.begin(), grp_p4.begin() + static_cast<ptrdiff_t>(idx_tok),
                          out_grp.begin() + static_cast<ptrdiff_t>(16u * idx_tok)));

    loom_cuda_free(dk);
    loom_cuda_free(dv);
    loom_cuda_free(dksf);
    loom_cuda_free(dvsf);
    loom_cuda_free(draw);
    loom_cuda_free(dgrp);

    kpool.free_req_slot(stream, req_big, false);
    kpool.reset();
    LOOM_CHECK(vram == 0 && host_pin == 0);
  }

  /* 6. Metal *_shuttle non-null L2 explicit -1 error guards + cross-backend shuttle bounds guards. */
  {
    void* d_k = nullptr;
    void* d_ksf = nullptr;
    void* d_v = nullptr;
    void* d_vsf = nullptr;
    void* d_l2_dummy = nullptr;
    void* d_q = nullptr;
    void* d_out = nullptr;
    void* d_slot_map = nullptr;
    void* d_req_pt = nullptr;
    void* d_req_slots = nullptr;
    void* d_tok_seq = nullptr;
    void* d_q_pos = nullptr;
    LOOM_CHECK(loom_cuda_malloc(&d_k, 16 * 2 * 256 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_ksf, 16 * 2 * 8 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_v, 16 * 2 * 256 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_vsf, 16 * 2 * 8 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_l2_dummy, 256) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_q, 2 * 256 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_out, 2 * 256 * 2) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_slot_map, 16 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_req_pt, 16 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_req_slots, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_tok_seq, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_malloc(&d_q_pos, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_memset(stream, d_slot_map, 0, 16 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_memset(stream, d_req_pt, 0, 16 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_memset(stream, d_req_slots, 0, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_memset(stream, d_tok_seq, 0, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_memset(stream, d_q_pos, 0, 4 * sizeof(int32_t)) == 0);
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);

    LoomKvShuttleView base_sv{};
    base_sv.k_l1 = d_k;
    base_sv.k_sf_l1 = d_ksf;
    base_sv.v_l1 = d_v;
    base_sv.v_sf_l1 = d_vsf;
    base_sv.l1_num_pages = 2;
    base_sv.page_size = 16;

    /* Cross-backend: L2 page index with null L2 pool MUST fail explicitly with -1! */
    LOOM_CHECK(loom_dev_copy_kv_page_shuttle(stream, &base_sv, nullptr, nullptr,
                                            /*src_page=*/1, /*dst_page=*/2,
                                            2, 256, 128, 4, 1) == -1);
    LOOM_CHECK(loom_dev_copy_kv_page_shuttle(stream, &base_sv, nullptr, nullptr,
                                            /*src_page=*/2, /*dst_page=*/1,
                                            2, 256, 128, 4, 0) == -1);
    LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gather_kv_pages_to_contiguous_shuttle, stream, LoomKvShuttleGatherDesc{.shuttle = nullptr, .idx_k_grp_pool_bf16 = nullptr, .idx_k_raw_pool_bf16 = nullptr, .req_page_table_dev = static_cast<const int32_t*>(d_req_pt), .req_slot = 1, .max_pages_per_seq = 4, .num_tokens = 16, .num_kv_heads = 2, .head_dim = 256, .idx_head_dim = 128, .idx_compress_ratio = 4, .fp8_kv = 1, .dst_k = d_k, .dst_k_sf = d_ksf, .dst_v = d_v, .dst_v_sf = d_vsf, .dst_idx_k_raw = nullptr, .dst_idx_k_grp = nullptr}) == -1);
    LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gather_kv_pages_to_contiguous_shuttle, stream, LoomKvShuttleGatherDesc{.shuttle = &base_sv, .idx_k_grp_pool_bf16 = nullptr, .idx_k_raw_pool_bf16 = nullptr, .req_page_table_dev = static_cast<const int32_t*>(d_req_pt), .req_slot = /*req_slot=*/0, .max_pages_per_seq = 4, .num_tokens = 16, .num_kv_heads = 2, .head_dim = 256, .idx_head_dim = 128, .idx_compress_ratio = 4, .fp8_kv = 1, .dst_k = d_k, .dst_k_sf = d_ksf, .dst_v = d_v, .dst_v_sf = d_vsf, .dst_idx_k_raw = nullptr, .dst_idx_k_grp = nullptr}) == -1);
    LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gather_kv_pages_to_contiguous_shuttle, stream, LoomKvShuttleGatherDesc{.shuttle = &base_sv, .idx_k_grp_pool_bf16 = nullptr, .idx_k_raw_pool_bf16 = nullptr, .req_page_table_dev = static_cast<const int32_t*>(d_req_pt), .req_slot = 1, .max_pages_per_seq = /*max_pages_per_seq=*/2, .num_tokens = /*num_tokens=*/48, .num_kv_heads = 2, .head_dim = 256, .idx_head_dim = 128, .idx_compress_ratio = 4, .fp8_kv = 1, .dst_k = d_k, .dst_k_sf = d_ksf, .dst_v = d_v, .dst_v_sf = d_vsf, .dst_idx_k_raw = nullptr, .dst_idx_k_grp = nullptr}) == -1);

    if (loom_device_backend_kind() == LOOM_DEVICE_BACKEND_METAL) {
      /* On Apple Silicon UMA Metal, EVERY *_shuttle scatter/attn entry point MUST reject non-null L2! */
      LoomKvShuttleView bad_k = base_sv;
      bad_k.k_l2 = d_l2_dummy;
      LoomKvShuttleView bad_v = base_sv;
      bad_v.v_l2 = d_l2_dummy;
      LoomKvShuttleView bad_ksf = base_sv;
      bad_ksf.k_sf_l2 = d_l2_dummy;
      LoomKvShuttleView bad_vsf = base_sv;
      bad_vsf.v_sf_l2 = d_l2_dummy;

      const LoomKvShuttleView* fp8_bads[4] = {&bad_k, &bad_v, &bad_ksf, &bad_vsf};
      for (const LoomKvShuttleView* sv : fp8_bads) {
        LOOM_CHECK(loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8_shuttle(stream, d_q, d_q, static_cast<const int32_t*>(d_slot_map), 1, 2, 256, sv) == -1);
        LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_fp8_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = d_q, .shuttle = sv, .req_page_table = static_cast<const int32_t*>(d_req_pt), .req_slots = static_cast<const int32_t*>(d_req_slots), .token_to_seq = static_cast<const int32_t*>(d_tok_seq), .q_positions_dev = static_cast<const int32_t*>(d_q_pos), .topk_indices_opt = nullptr, .topk_width = 0, .sparse_budget = 0, .max_pages_per_seq = 2, .num_q_tokens = 1, .num_q_heads = 2, .num_kv_heads = 2, .head_dim = 256, .attn_scale = 0.0625f, .out_bf16 = d_out}) == -1);
      }
      const LoomKvShuttleView* bf16_bads[2] = {&bad_k, &bad_v};
      for (const LoomKvShuttleView* sv : bf16_bads) {
        LOOM_CHECK(loom_dev_get_ext_qwen4()->scatter_kv_bf16_shuttle(stream, d_q, d_q, static_cast<const int32_t*>(d_slot_map), 1, 2, 256, sv) == -1);
        LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gqa_attn_paged_bf16_shuttle, stream, LoomGqaPagedDesc{.q_bf16 = d_q, .shuttle = sv, .req_page_table = static_cast<const int32_t*>(d_req_pt), .req_slots = static_cast<const int32_t*>(d_req_slots), .token_to_seq = static_cast<const int32_t*>(d_tok_seq), .q_positions_dev = static_cast<const int32_t*>(d_q_pos), .topk_indices_opt = nullptr, .topk_width = 0, .sparse_budget = 0, .max_pages_per_seq = 2, .num_q_tokens = 1, .num_q_heads = 2, .num_kv_heads = 2, .head_dim = 256, .attn_scale = 0.0625f, .out_bf16 = d_out}) == -1);
      }
      /* Positive control: null L2 succeeds cleanly on Metal! */
      LOOM_CHECK(loom_dev_get_ext_qwen4()->quantize_scatter_kv_fp8_shuttle(stream, d_q, d_q, static_cast<const int32_t*>(d_slot_map), 1, 2, 256, &base_sv) == 0);
      LOOM_CHECK(loom_dev_get_ext_qwen4()->scatter_kv_bf16_shuttle(stream, d_q, d_q, static_cast<const int32_t*>(d_slot_map), 1, 2, 256, &base_sv) == 0);
      LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);
    }

    loom_cuda_free(d_k);
    loom_cuda_free(d_ksf);
    loom_cuda_free(d_v);
    loom_cuda_free(d_vsf);
    loom_cuda_free(d_l2_dummy);
    loom_cuda_free(d_q);
    loom_cuda_free(d_out);
    loom_cuda_free(d_slot_map);
    loom_cuda_free(d_req_pt);
    loom_cuda_free(d_req_slots);
    loom_cuda_free(d_tok_seq);
    loom_cuda_free(d_q_pos);
  }

  /* 7. ShuttleKvPool::clamp_l2_pages_for_budget(): explicit --ram-budget, VRAM slack, & boundary clamping. */
  {
    loom::memory::ShuttleKvPoolConfig base{};
    base.num_layers = 10; /* Matches Qwen4-35B-A3B full-attention layer count */
    base.num_kv_heads = 2;
    base.head_dim = 256;
    base.idx_head_dim = 128;
    base.idx_compress_ratio = 4;
    base.page_size = 16;
    base.fp8_kv = true;
    base.max_reqs = 8;
    base.max_pages_per_seq = 1024;

    const size_t per_page_vram = loom::memory::ShuttleKvPool::bytes_per_page_vram(base);
    const size_t host_per_l2 = loom::memory::ShuttleKvPool::bytes_per_l2_page_host(base);
    const size_t vram_per_l2 = loom::memory::ShuttleKvPool::bytes_per_l2_page_vram_overhead(base);
    LOOM_CHECK(per_page_vram > 0 && host_per_l2 > 0 && vram_per_l2 > 0);

    const uint64_t GiB = 1024ULL * 1024 * 1024;
    const uint64_t MiB = 1024ULL * 1024;

    /* (a) Generous RAM + VRAM with no explicit --ram-budget (0): requested count preserved. */
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, /*requested=*/4000, /*total_ram=*/64ULL * GiB,
                   /*ram_budget=*/0ULL, /*host_pinned=*/0ULL,
                   /*rem_vram=*/4ULL * GiB, /*min_l1_vram=*/512ULL * MiB) == 4000);

    /* (b) Explicit tight --ram-budget clamps L2 pages strictly below requested count! */
    const uint64_t tight_ram_budget = 256ULL * MiB;
    const uint64_t already_pinned = 128ULL * MiB;
    const uint64_t rem_vram = 512ULL * MiB;
    const int32_t clamped_ram = loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
        base, /*requested=*/8192, /*total_ram=*/64ULL * GiB,
        tight_ram_budget, already_pinned, rem_vram, /*min_l1_vram=*/128ULL * MiB);
    loom::memory::ShuttleKvPoolConfig l1_probe = base;
    l1_probe.num_pages = static_cast<int32_t>(std::min<uint64_t>(8192ULL, rem_vram / per_page_vram));
    l1_probe.l2_num_pages = 8192;
    const uint64_t l1_raw_host = loom::memory::ShuttleKvPool::l1_idx_raw_host_bytes(l1_probe);
    const int32_t expected_ram =
        static_cast<int32_t>((tight_ram_budget - already_pinned - l1_raw_host) / host_per_l2);
    LOOM_CHECK(clamped_ram == expected_ram && clamped_ram > 0 && clamped_ram < 8192);

    /* (c) Exhausted --ram-budget (already_pinned >= ram_budget) clamps cleanly to 0 (no underflow!). */
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, 4096, 64ULL * GiB, 256ULL * MiB, 300ULL * MiB,
                   2ULL * GiB, 256ULL * MiB) == 0);

    /* (d) Tight VRAM slack clamps L2 pages by vram_per_l2 overhead without starving min_l1_vram. */
    const uint64_t vram_slack = 25ULL * vram_per_l2 + (vram_per_l2 / 2ULL);
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, 4096, 64ULL * GiB, 0ULL, 0ULL,
                   /*rem_vram=*/256ULL * MiB + vram_slack, /*min_l1_vram=*/256ULL * MiB) == 25);

    /* (e) Zero/negative VRAM slack or zero/negative request returns 0 cleanly. */
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, 4096, 64ULL * GiB, 0ULL, 0ULL,
                   128ULL * MiB, 256ULL * MiB) == 0);
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, 0, 64ULL * GiB, 0ULL, 0ULL, 4ULL * GiB, 256ULL * MiB) == 0);
    LOOM_CHECK(loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
                   base, -10, 64ULL * GiB, 0ULL, 0ULL, 4ULL * GiB, 256ULL * MiB) == 0);

    /* (f) Live ShuttleKvPool::init with budget-clamped L2 pages obeys the --ram-budget ceiling! */
    loom::memory::ShuttleKvPoolConfig live_cfg = base;
    live_cfg.num_layers = 2;
    const uint64_t live_ram_budget = 16ULL * MiB;
    const uint64_t live_pinned = 4ULL * MiB;
    const uint64_t live_rem_vram = 16ULL * MiB;
    const int32_t live_l2 = loom::memory::ShuttleKvPool::clamp_l2_pages_for_budget(
        live_cfg, /*requested=*/2048, /*total_ram=*/64ULL * GiB,
        live_ram_budget, live_pinned, live_rem_vram, /*min_l1_vram=*/4ULL * MiB);
    LOOM_CHECK(live_l2 > 0 && live_l2 < 2048);
    live_cfg.num_pages = 8;
    live_cfg.l2_num_pages = live_l2;
    loom::memory::ShuttleKvPool live_pool;
    LOOM_CHECK(live_pool.init(stream, live_cfg, &vram, &host_pin));
    LOOM_CHECK(live_pool.l2_num_pages() == live_l2);
    LOOM_CHECK(host_pin <= live_ram_budget - live_pinned);
    live_pool.reset();
    LOOM_CHECK(vram == 0 && host_pin == 0);
  }

  /* 8. Concurrent B >= 2 sequences sharing Radix prefix + private L1 & L2 pages triggering
   *    back-to-back migrate-to-contiguous gather + free_req_slot with 0 cross-seq corruption or leaks! */
  {
    loom::memory::ShuttleKvPoolConfig cfg{};
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.idx_head_dim = 128;
    cfg.idx_compress_ratio = 4;
    cfg.page_size = 16;
    cfg.num_pages = 6;     /* Page 0 Sink + 5 usable L1 pages (1..5) */
    cfg.l2_num_pages = 8;  /* 8 usable L2 pages (6..13) */
    cfg.max_reqs = 5;
    cfg.max_pages_per_seq = 10;
    cfg.fp8_kv = true;

    loom::memory::ShuttleKvPool kpool;
    LOOM_CHECK(kpool.init(stream, cfg, &vram, &host_pin));

    const size_t kv_tok = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
    const size_t sf_tok = static_cast<size_t>(cfg.num_kv_heads) * (cfg.head_dim / 32u) * 2ULL;
    const size_t idx_tok = static_cast<size_t>(cfg.idx_head_dim) * 2ULL;
    const size_t kv_pb = static_cast<size_t>(cfg.page_size) * kv_tok;
    const size_t sf_pb = static_cast<size_t>(cfg.page_size) * sf_tok;
    const size_t raw_pb = static_cast<size_t>(cfg.page_size) * idx_tok;
    const size_t grp_pb = static_cast<size_t>(cfg.page_size / cfg.idx_compress_ratio) * idx_tok;

    auto write_page_pattern = [&](uint32_t layer, int32_t phys_p, uint8_t tag) {
      std::vector<uint8_t> kb(kv_pb), vb(kv_pb), ksfb(sf_pb), vsfb(sf_pb), rb(raw_pb), gb(grp_pb);
      for (size_t i = 0; i < kv_pb; ++i) {
        kb[i] = static_cast<uint8_t>((tag * 7u + layer * 31u + i) & 0xFFu);
        vb[i] = static_cast<uint8_t>((tag * 13u + layer * 43u + i) & 0xFFu);
      }
      for (size_t i = 0; i < sf_pb; ++i) {
        ksfb[i] = static_cast<uint8_t>((tag * 17u + layer * 29u + i) & 0xFFu);
        vsfb[i] = static_cast<uint8_t>((tag * 19u + layer * 37u + i) & 0xFFu);
      }
      for (size_t i = 0; i < raw_pb; ++i) rb[i] = static_cast<uint8_t>((tag * 23u + layer * 53u + i) & 0xFFu);
      for (size_t i = 0; i < grp_pb; ++i) gb[i] = static_cast<uint8_t>((tag * 29u + layer * 59u + i) & 0xFFu);

      const bool is_l2 = (phys_p >= cfg.num_pages);
      const size_t loc = static_cast<size_t>(is_l2 ? (phys_p - cfg.num_pages) : phys_p);
      uint8_t* kp = static_cast<uint8_t*>(is_l2 ? kpool.k_pool_l2_ptr(layer) : kpool.k_pool_ptr(layer));
      uint8_t* vp = static_cast<uint8_t*>(is_l2 ? kpool.v_pool_l2_ptr(layer) : kpool.v_pool_ptr(layer));
      uint8_t* ksfp = static_cast<uint8_t*>(is_l2 ? kpool.k_sf_pool_l2_ptr(layer) : kpool.k_sf_pool_ptr(layer));
      uint8_t* vsfp = static_cast<uint8_t*>(is_l2 ? kpool.v_sf_pool_l2_ptr(layer) : kpool.v_sf_pool_ptr(layer));
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, kp + loc * kv_pb, kb.data(), kv_pb) == 0);
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, vp + loc * kv_pb, vb.data(), kv_pb) == 0);
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, ksfp + loc * sf_pb, ksfb.data(), sf_pb) == 0);
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, vsfp + loc * sf_pb, vsfb.data(), sf_pb) == 0);
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_raw_pool_ptr(layer)) + static_cast<size_t>(phys_p) * raw_pb, rb.data(), raw_pb) == 0);
      LOOM_CHECK(loom_cuda_memcpy_h2d(stream, static_cast<uint8_t*>(kpool.idx_k_grp_pool_ptr(layer)) + static_cast<size_t>(phys_p) * grp_pb, gb.data(), grp_pb) == 0);
    };

    /* Seq A allocates 4 L1 pages & registers 2-page shared Radix prefix [0xC001, 0xC002]. */
    const int32_t req_a = kpool.alloc_req_slot();
    LOOM_CHECK(req_a >= 1);
    LOOM_CHECK(kpool.ensure_pages(stream, req_a, 4));
    const uint64_t shared_h[2] = {0xC001ULL, 0xC002ULL};
    kpool.register_committed_pages(req_a, shared_h, 2);

    /* Concurrent Seq B shares pages 0..1 (ref_count==2!) + allocates 4 private pages (1 L1 + 3 L2)! */
    const int32_t req_b = kpool.alloc_req_slot();
    LOOM_CHECK(req_b >= 1 && req_b != req_a);
    LOOM_CHECK(kpool.match_prefix_l1(stream, req_b, shared_h, 2) == 2);
    LOOM_CHECK(kpool.ensure_pages(stream, req_b, 6));
    /* Seq A grows by 2 more pages -> overflows into 2 private L2 pages! */
    LOOM_CHECK(kpool.ensure_pages(stream, req_a, 6));

    LOOM_CHECK(kpool.logical_to_phys_page(req_a, 0) == kpool.logical_to_phys_page(req_b, 0));
    LOOM_CHECK(kpool.logical_to_phys_page(req_a, 1) == kpool.logical_to_phys_page(req_b, 1));
    bool a_has_l2 = false, b_has_l2 = false;
    for (int32_t lp = 0; lp < 6; ++lp) {
      if (kpool.logical_to_phys_page(req_a, lp) >= cfg.num_pages) a_has_l2 = true;
      if (kpool.logical_to_phys_page(req_b, lp) >= cfg.num_pages) b_has_l2 = true;
    }
    LOOM_CHECK(a_has_l2 && b_has_l2);

    /* Write distinct layer+page tags: shared prefix (tags 10, 11), Seq A private (22..25), Seq B private (52..55). */
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
      write_page_pattern(l, kpool.logical_to_phys_page(req_a, 0), 10u);
      write_page_pattern(l, kpool.logical_to_phys_page(req_a, 1), 11u);
      for (int32_t lp = 2; lp < 6; ++lp) {
        write_page_pattern(l, kpool.logical_to_phys_page(req_a, lp), static_cast<uint8_t>(20u + lp));
        write_page_pattern(l, kpool.logical_to_phys_page(req_b, lp), static_cast<uint8_t>(50u + lp));
      }
    }
    LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);

    auto gather_and_verify = [&](int32_t req_slot, int32_t n_tok, const uint8_t page_tags[6]) {
      const int32_t n_grp = n_tok / static_cast<int32_t>(cfg.idx_compress_ratio);
      for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        void *dk = nullptr, *dksf = nullptr, *dv = nullptr, *dvsf = nullptr, *draw = nullptr, *dgrp = nullptr;
        LOOM_CHECK(loom_cuda_malloc(&dk, static_cast<size_t>(n_tok) * kv_tok) == 0);
        LOOM_CHECK(loom_cuda_malloc(&dv, static_cast<size_t>(n_tok) * kv_tok) == 0);
        LOOM_CHECK(loom_cuda_malloc(&dksf, static_cast<size_t>(n_tok) * sf_tok) == 0);
        LOOM_CHECK(loom_cuda_malloc(&dvsf, static_cast<size_t>(n_tok) * sf_tok) == 0);
        LOOM_CHECK(loom_cuda_malloc(&draw, static_cast<size_t>(n_tok) * idx_tok) == 0);
        LOOM_CHECK(loom_cuda_malloc(&dgrp, static_cast<size_t>(n_grp) * idx_tok) == 0);

        const LoomKvShuttleView sv = kpool.shuttle_view(l);
        LOOM_CHECK(loom::runtime::call_desc(loom_dev_get_ext_qwen4()->gather_kv_pages_to_contiguous_shuttle, stream, LoomKvShuttleGatherDesc{.shuttle = &sv, .idx_k_grp_pool_bf16 = kpool.idx_k_grp_pool_ptr(l), .idx_k_raw_pool_bf16 = kpool.idx_k_raw_pool_ptr(l), .req_page_table_dev = kpool.d_req_page_table(), .req_slot = req_slot, .max_pages_per_seq = cfg.max_pages_per_seq, .num_tokens = n_tok, .num_kv_heads = static_cast<int32_t>(cfg.num_kv_heads), .head_dim = static_cast<int32_t>(cfg.head_dim), .idx_head_dim = static_cast<int32_t>(cfg.idx_head_dim), .idx_compress_ratio = static_cast<int32_t>(cfg.idx_compress_ratio), .fp8_kv = 1, .dst_k = dk, .dst_k_sf = dksf, .dst_v = dv, .dst_v_sf = dvsf, .dst_idx_k_raw = draw, .dst_idx_k_grp = dgrp}) == 0);

        std::vector<uint8_t> ok(static_cast<size_t>(n_tok) * kv_tok, 0u);
        std::vector<uint8_t> ov(static_cast<size_t>(n_tok) * kv_tok, 0u);
        std::vector<uint8_t> oksf(static_cast<size_t>(n_tok) * sf_tok, 0u);
        std::vector<uint8_t> ovsf(static_cast<size_t>(n_tok) * sf_tok, 0u);
        std::vector<uint8_t> oraw(static_cast<size_t>(n_tok) * idx_tok, 0u);
        std::vector<uint8_t> ogrp(static_cast<size_t>(n_grp) * idx_tok, 0u);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, ok.data(), dk, ok.size()) == 0);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, ov.data(), dv, ov.size()) == 0);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, oksf.data(), dksf, oksf.size()) == 0);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, ovsf.data(), dvsf, ovsf.size()) == 0);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, oraw.data(), draw, oraw.size()) == 0);
        LOOM_CHECK(loom_cuda_memcpy_d2h(stream, ogrp.data(), dgrp, ogrp.size()) == 0);
        LOOM_CHECK(loom_cuda_stream_sync(stream) == 0);

        for (int32_t t = 0; t < n_tok; ++t) {
          const int32_t lp = t / cfg.page_size;
          const int32_t off_t = t % cfg.page_size;
          const uint8_t tag = page_tags[lp];
          for (size_t j = 0; j < kv_tok; ++j) {
            const size_t pb_idx = static_cast<size_t>(off_t) * kv_tok + j;
            LOOM_CHECK(ok[static_cast<size_t>(t) * kv_tok + j] == static_cast<uint8_t>((tag * 7u + l * 31u + pb_idx) & 0xFFu));
            LOOM_CHECK(ov[static_cast<size_t>(t) * kv_tok + j] == static_cast<uint8_t>((tag * 13u + l * 43u + pb_idx) & 0xFFu));
          }
          for (size_t j = 0; j < sf_tok; ++j) {
            const size_t pb_idx = static_cast<size_t>(off_t) * sf_tok + j;
            LOOM_CHECK(oksf[static_cast<size_t>(t) * sf_tok + j] == static_cast<uint8_t>((tag * 17u + l * 29u + pb_idx) & 0xFFu));
            LOOM_CHECK(ovsf[static_cast<size_t>(t) * sf_tok + j] == static_cast<uint8_t>((tag * 19u + l * 37u + pb_idx) & 0xFFu));
          }
          for (size_t j = 0; j < idx_tok; ++j) {
            const size_t pb_idx = static_cast<size_t>(off_t) * idx_tok + j;
            LOOM_CHECK(oraw[static_cast<size_t>(t) * idx_tok + j] == static_cast<uint8_t>((tag * 23u + l * 53u + pb_idx) & 0xFFu));
          }
        }
        const int32_t gpp = cfg.page_size / static_cast<int32_t>(cfg.idx_compress_ratio);
        for (int32_t g = 0; g < n_grp; ++g) {
          const int32_t lp = g / gpp;
          const int32_t off_g = g % gpp;
          const uint8_t tag = page_tags[lp];
          for (size_t j = 0; j < idx_tok; ++j) {
            const size_t pb_idx = static_cast<size_t>(off_g) * idx_tok + j;
            LOOM_CHECK(ogrp[static_cast<size_t>(g) * idx_tok + j] == static_cast<uint8_t>((tag * 29u + l * 59u + pb_idx) & 0xFFu));
          }
        }

        loom_cuda_free(dk);
        loom_cuda_free(dv);
        loom_cuda_free(dksf);
        loom_cuda_free(dvsf);
        loom_cuda_free(draw);
        loom_cuda_free(dgrp);
      }
    };

    /* Back-to-back migration: Seq A migrates (90 tok) & frees slot FIRST while Seq B stays active,
     * then Seq B migrates (85 tok) & frees slot — ZERO corruption of shared prefix or L2 pages! */
    const uint8_t tags_a[6] = {10u, 11u, 22u, 23u, 24u, 25u};
    const uint8_t tags_b[6] = {10u, 11u, 52u, 53u, 54u, 55u};
    gather_and_verify(req_a, /*n_tok=*/90, tags_a);
    kpool.free_req_slot(stream, req_a, /*retain_radix_pages=*/false);

    /* Shared pages 0..1 MUST remain active for Seq B right after Seq A is freed! */
    auto st = kpool.stats();
    LOOM_CHECK(st.active_pages == 6 && st.cached_l1_pages == 0 && st.cached_l2_pages == 0);

    gather_and_verify(req_b, /*n_tok=*/85, tags_b);
    kpool.free_req_slot(stream, req_b, /*retain_radix_pages=*/false);

    /* Verify ZERO page/slot leaks after both back-to-back migrations! */
    st = kpool.stats();
    LOOM_CHECK(st.active_pages == 0 && st.active_l1_pages == 0 && st.active_l2_pages == 0);
    LOOM_CHECK(st.cached_l1_pages == 0 && st.cached_l2_pages == 0);
    LOOM_CHECK(st.free_l1_pages == 5 && st.free_l2_pages == 8 && kpool.available_pages() == 13);

    kpool.reset();
    LOOM_CHECK(vram == 0 && host_pin == 0);
  }

  loom_cuda_stream_destroy(stream);
  std::printf("[Test] ALL shuttle_kv_pool checks PASSED!\n");
  return 0;
}
