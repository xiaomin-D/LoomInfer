#include "shuttle_test_common.hpp"

namespace {

using namespace loom::memory;
using namespace loom::blocks;
using loom_test_shuttle::write_synthetic_moe_safetensors;

void test_phi_and_affinity() {
  std::printf("[Test 1] ShuttlePaging Phi(p, tier) Invariant & Universal Consumer Budgets...\n");
  ShuttleProfile hw{};
  hw.l1_total_bytes = 32ULL * 1024 * 1024 * 1024;
  hw.l1_budget_bytes = 8ULL * 1024 * 1024 * 1024;
  hw.l2_total_bytes = 128ULL * 1024 * 1024 * 1024;
  hw.l2_budget_bytes = 110ULL * 1024 * 1024 * 1024;
  hw.bw_l2_pcie_gbps = 44.5;
  hw.bw_l2_cpu_gbps = 42.0;
  hw.bw_l3_nvme_gbps = 5.5;

  /* 1. Engram (H = Infinite) must have Phi = 0.0 in L2 so it never pollutes RAM/VRAM. */
  const double phi_engram = ShuttlePager::compute_phi(
      ObjectClass::kEngramTable, HorizonKind::kInfinite, Tier::kL2HostRam, 16ULL * 1024 * 1024 * 1024, 1.0, hw);
  CHECK(phi_engram == 0.0);

  /* 2. Active KV must strictly outbid cold tail MoE experts in L1 VRAM. */
  const double phi_kv = ShuttlePager::compute_phi(
      ObjectClass::kKvBlock, HorizonKind::kIntraLayer, Tier::kL1Vram, 3600000ULL, 1.0, hw);
  const double phi_cold_moe = ShuttlePager::compute_phi(
      ObjectClass::kMoEExpert, HorizonKind::kZero, Tier::kL1Vram, 3974144ULL, 0.01, hw);
  CHECK(phi_kv > phi_cold_moe * 50.0);

  /* 3. Ultra-hot MoE (lambda=0.90) vs DSA DenseLayer (95 MiB) on 8 GiB VRAM. */
  const double phi_hot_moe = ShuttlePager::compute_phi(
      ObjectClass::kMoEExpert, HorizonKind::kZero, Tier::kL1Vram, 3974144ULL, 0.90, hw);
  const double phi_dsa = ShuttlePager::compute_phi(
      ObjectClass::kDenseLayer, HorizonKind::kCrossLayer, Tier::kL1Vram, 95ULL * 1024 * 1024, 1.0, hw);
  CHECK(phi_hot_moe > phi_dsa);

  /* 4. Universal consumer budget planner across 8G+32G, 12G+32G, 16G+64G, and 32G+128G! */
  const uint64_t kBackbone = 5700ULL * 1024 * 1024;
  const uint64_t kExperts78G = 78ULL * 1024 * 1024 * 1024;
  ShuttlePager vm;

  /* 8G VRAM + 32G RAM: spills DSA layers & allocates tight L2 expert pool */
  hw.l1_budget_bytes = 8ULL * 1024 * 1024 * 1024;
  hw.l2_total_bytes = 32ULL * 1024 * 1024 * 1024;
  hw.l2_budget_bytes = 26ULL * 1024 * 1024 * 1024;
  vm.init(hw);
  uint64_t l1_b = 0, l2_b = 0;
  bool spill_dsa = false;
  vm.plan_dense_layer_budgets(42, 700ULL * 1024 * 1024, kBackbone, 180ULL * 1024 * 1024,
                              1350ULL * 1024 * 1024, l1_b, l2_b, spill_dsa);
  CHECK(spill_dsa == true);
  CHECK(l1_b < kBackbone);
  const uint64_t exp_8g_32g = vm.recommended_loader_expert_ram_budget(kBackbone, kExperts78G);
  CHECK(exp_8g_32g >= 15ULL * 1024 * 1024 * 1024 && exp_8g_32g < 25ULL * 1024 * 1024 * 1024);

  /* 16G VRAM + 64G RAM: pins ALL Dense layers in L1 -> does NOT waste 5.7 GiB of L2 RAM on backbone! */
  hw.l1_budget_bytes = 14800ULL * 1024 * 1024;
  hw.l2_total_bytes = 64ULL * 1024 * 1024 * 1024;
  hw.l2_budget_bytes = 52ULL * 1024 * 1024 * 1024;
  vm.init(hw);
  vm.plan_dense_layer_budgets(42, 700ULL * 1024 * 1024, kBackbone, 180ULL * 1024 * 1024,
                              1350ULL * 1024 * 1024, l1_b, l2_b, spill_dsa);
  CHECK(spill_dsa == false);
  CHECK(l1_b >= kBackbone);
  const uint64_t exp_16g_64g = vm.recommended_loader_expert_ram_budget(kBackbone, kExperts78G);
  CHECK(exp_16g_64g >= 44ULL * 1024 * 1024 * 1024 && exp_16g_64g <= 48ULL * 1024 * 1024 * 1024);

  /* 32G VRAM + 128G RAM: Full-L2 passthrough (0 NVMe expert IO)! */
  hw.l1_budget_bytes = 29ULL * 1024 * 1024 * 1024;
  hw.l2_total_bytes = 128ULL * 1024 * 1024 * 1024;
  hw.l2_budget_bytes = 110ULL * 1024 * 1024 * 1024;
  vm.init(hw);
  CHECK(vm.recommended_loader_expert_ram_budget(kBackbone, kExperts78G) == 0ULL);

  std::printf("  PASS (phi_engram=%.2f, phi_kv=%.2f, phi_dsa=%.2f, phi_hot_moe=%.2f; 16G+64G L2=%.1f GiB)\n",
              phi_engram, phi_kv, phi_dsa, phi_hot_moe,
              static_cast<double>(exp_16g_64g) / (1024.0 * 1024.0 * 1024.0));
}

void test_odirect_unaligned_read() {
  std::printf("[Test 2] PAL O_DIRECT Arbitrary Unaligned Read...\n");
  const std::string path =
      loom::pal::temp_dir() + "/loom_test_odirect_" + std::to_string(loom::pal::current_pid()) + ".bin";
  constexpr size_t kTotal = 3ULL * 1024 * 1024 + 777;
  std::vector<uint8_t> ref(kTotal);
  for (size_t i = 0; i < kTotal; ++i) {
    ref[i] = static_cast<uint8_t>((i * 131ULL + 17ULL) & 0xFFu);
  }
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(ref.data()), static_cast<std::streamsize>(ref.size()));
    CHECK(ofs.good());
  }

  const loom::pal::FileHandle dfd = loom::pal::open_readonly_direct(path);
  const loom::pal::FileHandle bfd = loom::pal::open_readonly(path);
  CHECK(loom::pal::is_valid_file(bfd));

  void* bounce = loom::pal::alloc_aligned_4k(256ULL * 1024);
  CHECK(bounce != nullptr);

  const std::pair<uint64_t, size_t> cases[] = {
      {0, 17},
      {13, 4096},
      {4095, 8195},
      {4096, 65536},
      {1179655, 147456},
      {512111, 1179648},
      {kTotal - 103, 103},
  };
  for (const auto& [off, len] : cases) {
    std::vector<uint8_t> got(len, 0u);
    CHECK(loom::pal::pread_direct_unaligned(dfd, bfd, got.data(), len, off,
                                            static_cast<uint8_t*>(bounce), 256ULL * 1024));
    CHECK(std::memcmp(got.data(), ref.data() + off, len) == 0);
  }

  loom::pal::free_aligned_4k(bounce);
  loom::pal::close_file(dfd);
  loom::pal::close_file(bfd);
  {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
  std::printf("  PASS (direct_fd=%lld, 7 unaligned/aligned slices 100%% byte-exact)\n",
              static_cast<long long>(dfd));
}

void test_l3_persistent_radix_prefix() {
  std::printf("[Test 3] Loom Shuttle 3-Tier Persistent L3 NVMe Radix Prefix Store...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_test_shuttle_pfx_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);

  constexpr uint32_t kNumBlocks = 6;
  std::vector<int32_t> tokens(kNumBlocks * KvPrefixCache::kBlockTokens);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(1000 + i);
  const auto hashes = KvPrefixCache::compute_block_hashes(tokens.data(), tokens.size());
  CHECK(hashes.size() == kNumBlocks);

  std::vector<std::vector<uint8_t>> expected_payloads(kNumBlocks);
  size_t payload_bytes = 0;

  {
    KvPrefixCache pc;
    pc.init(/*num_swa=*/2, /*num_dsa=*/2, /*kv_rank=*/64, /*rope_dim=*/16, /*ratio=*/4,
            /*budget_bytes=*/1024ULL * 1024, /*lowbit_mode=*/false);
    payload_bytes = pc.layout().total_payload_bytes;
    CHECK(payload_bytes > 0);
    pc.init(2, 2, 64, 16, 4, payload_bytes * 2 + sizeof(KvPrefixCache::Block) * 8, false);
    CHECK(pc.enable_l3_persistence(dir, 16ULL * 1024 * 1024, /*model_tag=*/0x12345678ULL));

    uint64_t parent = 0;
    for (uint32_t b = 0; b < kNumBlocks; ++b) {
      auto blk = std::make_unique<KvPrefixCache::Block>();
      blk->hash = hashes[b];
      blk->parent_hash = parent;
      blk->depth = b;
      std::memcpy(blk->tokens, tokens.data() + b * KvPrefixCache::kBlockTokens,
                  KvPrefixCache::kBlockTokens * sizeof(int32_t));
      blk->payload.resize(payload_bytes);
      for (size_t j = 0; j < payload_bytes; ++j) {
        blk->payload[j] = static_cast<uint8_t>((b * 53ULL + j * 7ULL + 3ULL) & 0xFFu);
      }
      expected_payloads[b] = blk->payload;
      CHECK(pc.insert_block(std::move(blk)));
      parent = hashes[b];
    }
    pc.flush_l3();

    CHECK(pc.num_blocks() == kNumBlocks);
    CHECK(pc.l3_persisted_blocks() == kNumBlocks);
    CHECK(pc.l3_spills() >= 3);

    const auto matched = pc.match_prefix(hashes.data(), kNumBlocks);
    CHECK(matched.size() == kNumBlocks);
    CHECK(pc.l3_restores() >= 3);
    for (uint32_t b = 0; b < kNumBlocks; ++b) {
      CHECK(matched[b]->payload == expected_payloads[b]);
    }
  }

  {
    KvPrefixCache pc2;
    pc2.init(2, 2, 64, 16, 4, payload_bytes * 8 + sizeof(KvPrefixCache::Block) * 16, false);
    CHECK(pc2.enable_l3_persistence(dir, 16ULL * 1024 * 1024, /*model_tag=*/0x12345678ULL));
    CHECK(pc2.num_blocks() == kNumBlocks);
    CHECK(pc2.used_bytes() == 0);

    const auto matched2 = pc2.match_prefix(hashes.data(), kNumBlocks);
    CHECK(matched2.size() == kNumBlocks);
    CHECK(pc2.l3_restores() == kNumBlocks);
    for (uint32_t b = 0; b < kNumBlocks; ++b) {
      CHECK(matched2[b]->payload == expected_payloads[b]);
    }
  }

  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (L2->L3 spill, transparent restore, and full restart recovery 100%% byte-exact)\n");
}

void test_3tier_exclusive_and_lazy_shuttle() {
  std::printf("[Test 4] ShuttlePaging Coalesced O_DIRECT + Strict & Lazy-Exclusive Shadow Rescue + 1LA L3->L2 Prefetch...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_test_shuttle_moe_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);

  constexpr uint32_t kLayers = 2;
  constexpr uint32_t kExperts = 16;
  constexpr int32_t kHidden = 128;
  constexpr int32_t kInter = 128;
  write_synthetic_moe_safetensors(dir, kLayers, kExperts, kHidden, kInter);

  SafetensorsLoader ref_loader;
  LoaderOptions ref_opts{};
  ref_opts.pin_for_cuda = false;
  ref_opts.expert_ram_budget_bytes = 0;
  CHECK(ref_loader.load_directory(dir, ref_opts) == LOOM_OK);
  CHECK(!ref_loader.is_experts_l3_tiered());
  CHECK(ref_loader.packed_experts().size() == kLayers * kExperts);

  SafetensorsLoader l3_loader;
  LoaderOptions l3_opts{};
  l3_opts.pin_for_cuda = false;
  l3_opts.expert_ram_budget_bytes = 1;
  CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);
  CHECK(l3_loader.is_experts_l3_tiered());
  CHECK(l3_loader.expert_l3_sources().size() == kLayers * kExperts);

  /* 4A. Strict eager Exclusive (lazy_exclusive = false): immediate release verified! */
  {
    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = false;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, 64ULL * 1024 * 1024));
    CHECK(vm.is_experts_l3_tiered());

    int32_t eids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<size_t> l2_idxs, l3_idxs;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(0, eids, 8, l2_idxs, l2_h, l3_idxs));
    CHECK(l2_idxs.empty() && l3_idxs.size() == 8);
    CHECK(vm.wait_layer_l3_experts(l3_h));
    CHECK(l3_h.size() == 8);

    /* Coalesced O_DIRECT read MUST combine adjacent tensors (fewer syscalls than raw 6 slices/expert)! */
    CHECK(vm.stats().l3_raw_slices == 48);
    CHECK(vm.stats().l3_coalesced_reads < vm.stats().l3_raw_slices);

    const uint8_t* ref_base = ref_loader.expert_slab_base();
    for (size_t i = 0; i < 8; ++i) {
      const auto* rslot = ref_loader.find_packed_expert(0, static_cast<uint32_t>(eids[i]));
      CHECK(rslot != nullptr);
      const auto& h = l3_h[i];
      CHECK(h.valid() && h.from_l3);
      CHECK(h.slot_desc.gate_proj.weight_scale_2 == rslot->gate_proj.weight_scale_2);
      CHECK(h.slot_desc.down_proj.input_scale == rslot->down_proj.input_scale);
      CHECK(std::memcmp(h.slab_base + h.slot_desc.gate_proj.weight_offset,
                        ref_base + rslot->gate_proj.weight_offset, rslot->gate_proj.weight_bytes) == 0);
      CHECK(std::memcmp(h.slab_base + h.slot_desc.up_proj.scale_offset,
                        ref_base + rslot->up_proj.scale_offset, rslot->up_proj.scale_bytes) == 0);
      CHECK(std::memcmp(h.slab_base + h.slot_desc.down_proj.weight_offset,
                        ref_base + rslot->down_proj.weight_offset, rslot->down_proj.weight_bytes) == 0);
    }
    vm.unpin_layer_experts();

    /* Second access hits 8/8 in L2 RAM */
    CHECK(vm.prepare_layer_experts(0, eids, 8, l2_idxs, l2_h, l3_idxs));
    CHECK(l2_idxs.size() == 8 && l3_idxs.empty());
    vm.unpin_layer_experts();

    const uint8_t* pbase = nullptr;
    PackedExpertSlot pslot{};
    CHECK(vm.pin_expert_for_l1_promote(0, 0, pbase, pslot));
    CHECK(pbase != nullptr);
    vm.finish_l1_promote_batch();
    CHECK(vm.stats().expert_exclusive_releases == 1);

    int32_t e0 = 0;
    CHECK(vm.prepare_layer_experts(0, &e0, 1, l2_idxs, l2_h, l3_idxs));
    CHECK(l3_idxs.size() == 1);
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
  }

  /* 4B. Lazy-Exclusive Clean Shadow L2 + Priority Core-First Reclaim + 1LA L3->L2 NVMe Prefetch! */
  {
    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kLayers, kExperts, 64ULL * 1024 * 1024));
    /* Provide L1 scores: E0 is stable hot core (score=100), E1 is churning edge (score=1)! */
    vm.set_l1_score_provider([](uint32_t lid, uint32_t eid) -> float {
      if (lid == 0 && eid == 0) return 100.0f;
      if (lid == 0 && eid == 1) return 1.0f;
      return 5.0f;
    });

    vm.begin_expert_step();
    int32_t eids[4] = {0, 1, 2, 3};
    std::vector<size_t> l2_idxs, l3_idxs;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(0, eids, 4, l2_idxs, l2_h, l3_idxs));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();

    /* Promote E0 (core) & E1 (edge) to L1 -> Lazy-Exclusive marks them as Clean Shadows, NOT deleted! */
    const uint8_t* pb = nullptr;
    PackedExpertSlot ps{};
    CHECK(vm.pin_expert_for_l1_promote(0, 0, pb, ps));
    CHECK(vm.pin_expert_for_l1_promote(0, 1, pb, ps));
    vm.finish_l1_promote_batch();
    CHECK(vm.stats().experts_l2_shadow_count == 2);
    CHECK(vm.stats().expert_exclusive_releases == 0);

    /* Now L1 evicts churning edge E1 -> Lazy-Exclusive rescues E1 in L2 RAM (0 NVMe IO!)! */
    vm.notify_expert_evicted_from_l1(0, 1, 1.0f);
    CHECK(vm.stats().expert_shadow_rescues == 1);
    CHECK(vm.stats().experts_l2_shadow_count == 1);
    int32_t e1 = 1;
    CHECK(vm.prepare_layer_experts(0, &e1, 1, l2_idxs, l2_h, l3_idxs));
    CHECK(l2_idxs.size() == 1 && l3_idxs.empty());
    vm.unpin_layer_experts();

    /* 1-Layer-Ahead L3->L2 NVMe Prefetch for Layer 1 experts [0..3]! */
    int32_t next_eids[4] = {0, 1, 2, 3};
    CHECK(!vm.is_expert_in_l2(1, 0));
    const uint32_t np = vm.prefetch_layer_l3_async(1, next_eids, 4);
    CHECK(np == 4);
    /* Layer 1 arrives: prepare_layer_experts drains prefetch -> 4/4 INSTANT L2 HITS (0 demand L3 misses!) */
    CHECK(vm.prepare_layer_experts(1, next_eids, 4, l2_idxs, l2_h, l3_idxs));
    CHECK(l2_idxs.size() == 4 && l3_idxs.empty());
    CHECK(vm.stats().expert_l3_prefetches == 4);
    CHECK(vm.stats().expert_l3_prefetch_hits == 4);
    const uint8_t* ref_base = ref_loader.expert_slab_base();
    for (size_t i = 0; i < 4; ++i) {
      const auto* rslot = ref_loader.find_packed_expert(1, static_cast<uint32_t>(next_eids[i]));
      CHECK(rslot != nullptr);
      CHECK(std::memcmp(l2_h[i].slab_base + l2_h[i].slot_desc.gate_proj.weight_offset,
                        ref_base + rslot->gate_proj.weight_offset, rslot->gate_proj.weight_bytes) == 0);
    }
    vm.unpin_layer_experts();

    /* Stress test rapid back-to-back prefetch_layer_l3_async -> prepare_layer_experts -> wait_layer_l3_experts
     * across 8 workers to verify IoBatch generation isolation (zero race/deadlock under rapid transitions!). */
    for (int iter = 0; iter < 64; ++iter) {
      const uint32_t lid = static_cast<uint32_t>(iter % kLayers);
      int32_t pf[2] = {static_cast<int32_t>(iter % kExperts), static_cast<int32_t>((iter + 1) % kExperts)};
      int32_t dm[3] = {pf[0], static_cast<int32_t>((iter + 2) % kExperts), static_cast<int32_t>((iter + 3) % kExperts)};
      (void)vm.prefetch_layer_l3_async(lid, pf, 2);
      CHECK(vm.prepare_layer_experts(lid, dm, 3, l2_idxs, l2_h, l3_idxs));
      if (!l3_idxs.empty()) {
        CHECK(vm.wait_layer_l3_experts(l3_h));
      }
      vm.unpin_layer_experts();
    }

    /* 4B-2: Regression test for shadow_l2_frames_ deduplication when an expert is rescued & re-shadowed
     * multiple times before reclamation: reclaiming shadows for 2 concurrent L3 misses MUST yield
     * strictly distinct L2 frame IDs and 100% byte-exact expert weights! */
    {
      const std::string ddup_dir =
          loom::pal::temp_dir() + "/loom_test_shuttle_sdedup_" + std::to_string(loom::pal::current_pid());
      std::filesystem::remove_all(ddup_dir, ec);
      /* 33 layers x 16 experts = 528 experts > 512 min L2 frames -> forces shadow reclamation! */
      write_synthetic_moe_safetensors(ddup_dir, /*layers=*/33, /*experts=*/16, /*hidden=*/32, /*inter=*/32);

      SafetensorsLoader ref2, l3_2;
      LoaderOptions o_ref{}, o_l3{};
      o_ref.pin_for_cuda = false;
      o_l3.pin_for_cuda = false;
      o_l3.expert_ram_budget_bytes = 1;
      CHECK(ref2.load_directory(ddup_dir, o_ref) == LOOM_OK);
      CHECK(l3_2.load_directory(ddup_dir, o_l3) == LOOM_OK);

      ShuttleProfile hw2{};
      hw2.l3_io_threads = 4;
      hw2.exclusive_l1_l2 = true;
      hw2.lazy_exclusive = true;
      hw2.enable_auto_calibrate = false;
      ShuttlePager vm2;
      vm2.init(hw2);
      CHECK(vm2.init_expert_pager(l3_2, 33, 16, /*budget=*/1));
      CHECK(vm2.stats().experts_l2_capacity == 512);

      /* Fill all 512 L2 frames across layers 0..31 (32 * 16 = 512). */
      int32_t all16[16];
      for (int32_t i = 0; i < 16; ++i) all16[i] = i;
      for (uint32_t l = 0; l < 32; ++l) {
        CHECK(vm2.prepare_layer_experts(l, all16, 16, l2_idxs, l2_h, l3_idxs));
        CHECK(vm2.wait_layer_l3_experts(l3_h));
        vm2.unpin_layer_experts();
      }
      CHECK(vm2.stats().experts_l2_used == 512);

      /* Shadow -> rescue -> re-shadow L0 E0 three times BEFORE any reclamation (previously pushed 3 dup fids!). */
      for (int rep = 0; rep < 3; ++rep) {
        vm2.notify_expert_installed_in_l1(0, 0);
        if (rep < 2) vm2.notify_expert_evicted_from_l1(0, 0, 5.0f);
      }
      vm2.notify_expert_installed_in_l1(0, 1);
      CHECK(vm2.stats().experts_l2_shadow_count == 2);

      /* Now demand 2 brand-new L3 experts (L32 E0, L32 E1): MUST reclaim 2 DISTINCT frames! */
      int32_t pair2[2] = {0, 1};
      CHECK(vm2.prepare_layer_experts(32, pair2, 2, l2_idxs, l2_h, l3_idxs));
      CHECK(l3_idxs.size() == 2);
      CHECK(vm2.wait_layer_l3_experts(l3_h));
      CHECK(l3_h.size() == 2);
      CHECK(l3_h[0].l2_frame_id != l3_h[1].l2_frame_id);
      const uint8_t* rb2 = ref2.expert_slab_base();
      for (int k = 0; k < 2; ++k) {
        const auto* rs = ref2.find_packed_expert(32, static_cast<uint32_t>(k));
        CHECK(rs != nullptr);
        CHECK(std::memcmp(l3_h[k].slab_base + l3_h[k].slot_desc.gate_proj.weight_offset,
                          rb2 + rs->gate_proj.weight_offset, rs->gate_proj.weight_bytes) == 0);
      }
      vm2.unpin_layer_experts();
      vm2.reset();
      std::filesystem::remove_all(ddup_dir, ec);
    }
  }

  /* 4C. Auto-Calibrator smoke check (CPU DDR + optional PCIe H2D). */
  {
    ShuttleProfile hw = ShuttlePager::probe_hardware_from_env();
    hw.enable_auto_calibrate = true;
    ShuttlePager vm;
    vm.init(hw);
    vm.calibrate_buses(nullptr);
    CHECK(vm.hw().buses_calibrated);
    CHECK(vm.hw().bw_l2_cpu_gbps >= 5.0);
    CHECK(vm.hw().auto_l2_to_l1_k >= 1u && vm.hw().auto_l2_to_l1_k <= 3u);
    CHECK(vm.hw().auto_l3_to_l2_k >= 1u && vm.hw().auto_l3_to_l2_k <= 8u);
  }

  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (coalesced O_DIRECT, Lazy-Exclusive shadow rescue, 1LA L3->L2 prefetch=4/4, bus calibration OK)\n");
}

bool g_shuttle_gpu_skipped = false;

void test_cuda_layer_pager_elastic_and_3tier_prewarm() {
  uint64_t free_b = 0, total_b = 0;
  if (loom_cuda_mem_get_info(&free_b, &total_b) != 0 || total_b == 0) {
    g_shuttle_gpu_skipped = true;
    std::printf("[SKIP] [Test 5] ShuttlePaging GPU 3-Tier Layer Ping-Pong skipped (CPU-only build / no GPU)\n");
    return;
  }
  std::printf("[Test 5] ShuttlePaging GPU 3-Tier Layer Ping-Pong, Elastic L1 Compaction & 3-Tier Dual Prewarm...\n");

  void* comp_s = nullptr;
  void* copy_s = nullptr;
  CHECK(loom_cuda_stream_create(&comp_s) == 0);
  CHECK(loom_cuda_stream_create(&copy_s) == 0);

  /* 5A. 3-Tier Dense Layer Pager: L0=L1, L1=L2, L2=L2, L3=L3 NVMe O_DIRECT! */
  {
    const std::string l3dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_layers_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(l3dir, ec);

    ShuttleProfile hw{};
    hw.l1_budget_bytes = 2ULL * 1024 * 1024 * 1024;
    hw.l2_budget_bytes = 2ULL * 1024 * 1024 * 1024;
    hw.force_l3_layers = 1;
    hw.l3_cache_dir = l3dir;
    hw.enable_auto_calibrate = false;

    ShuttlePager vm;
    vm.init(hw);
    uint64_t vram_used = 0;
    constexpr size_t kBlobB = 256ULL * 1024;
    CHECK(vm.init_layer_pager(4, kBlobB, 4ULL * 1024 * 1024, false, &vram_used));

    std::vector<std::vector<uint8_t>> blobs(4, std::vector<uint8_t>(kBlobB));
    for (uint32_t l = 0; l < 4; ++l) {
      for (size_t i = 0; i < kBlobB; ++i) {
        blobs[l][i] = static_cast<uint8_t>((l * 73ULL + i * 19ULL + 5ULL) & 0xFFu);
      }
      void* perm = nullptr;
      CHECK(vm.register_dense_layer(l, (l != 2), blobs[l].data(), kBlobB, &perm));
      if (l == 0) CHECK(perm != nullptr);
      else CHECK(perm == nullptr);
    }
    CHECK(vm.finalize_layer_pager());
    CHECK(vm.layer_tier(0) == Tier::kL1Vram);
    CHECK(vm.layer_tier(1) == Tier::kL2HostRam);
    CHECK(vm.layer_tier(2) == Tier::kL2HostRam);
    CHECK(vm.layer_tier(3) == Tier::kL3Nvme);

    std::vector<uint8_t> readback(kBlobB);
    for (int step = 0; step < 3; ++step) {
      vm.begin_forward_step(copy_s);
      for (uint32_t l = 0; l < 4; ++l) {
        const auto lease = vm.acquire_layer(l, comp_s, copy_s);
        CHECK(lease.ok && lease.l1_ptr != nullptr);
        CHECK(loom_cuda_memcpy_d2h(comp_s, readback.data(), lease.l1_ptr, kBlobB) == 0);
        CHECK(loom_cuda_stream_sync(comp_s) == 0);
        CHECK(std::memcmp(readback.data(), blobs[l].data(), kBlobB) == 0);
        vm.release_layer(lease, comp_s);
      }
    }
    CHECK(vm.stats().layer_l2_pageins >= 6);
    CHECK(vm.stats().layer_l3_pageins >= 3);
    vm.reset();
    CHECK(vram_used == 0);
    std::filesystem::remove_all(l3dir, ec);
  }

  /* 5B. Elastic L1 GpuExpertCache Chunk Shrink + GDDR7 D2D Hot-Expert Compaction + Dual-Tier 3-Tier Prewarm! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_elastic_" + std::to_string(loom::pal::current_pid());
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
    CHECK(cache.capacity_slots() == 32);
    CHECK(cache.num_chunks() == 2);

    cache.begin_step();
    for (uint32_t e = 0; e < 16; ++e) CHECK(cache.promote_explicit(0, e, loader, comp_s));
    for (uint32_t e = 0; e < 16; ++e) CHECK(cache.promote_explicit(1, e, loader, comp_s));
    CHECK(loom_cuda_stream_sync(comp_s) == 0);

    GpuExpertView pre_view{};
    for (int k = 0; k < 50; ++k) CHECK(cache.lookup_and_touch(1, 5, &pre_view));
    /* Give first 16 L0 experts high scores (10..25) and E16..19 medium scores (1..4) so 3-tier prewarm
     * cleanly places top-16 in L1 VRAM and next-tier E16..19 in L2 RAM! */
    for (uint32_t e = 0; e < 16; ++e) {
      cache.set_expert_score(0, e, 10.0f + static_cast<float>(e));
    }
    for (uint32_t e = 16; e < 20; ++e) {
      cache.set_expert_score(0, e, 1.0f + static_cast<float>(e - 16));
      cache.set_expert_score(1, e, 1.0f + static_cast<float>(e - 16));
    }

    CHECK(pre_view.slot_id >= 16);
    const auto* ref_slot = loader.find_packed_expert(1, 5);
    CHECK(ref_slot != nullptr);
    std::vector<uint8_t> pre_w(ref_slot->gate_proj.weight_bytes);
    CHECK(loom_cuda_memcpy_d2h(comp_s, pre_w.data(), pre_view.gate_w, pre_w.size()) == 0);
    CHECK(loom_cuda_stream_sync(comp_s) == 0);

    const uint64_t freed = cache.shrink_by_bytes(cache.slot_bytes() * 8, comp_s);
    CHECK(freed == cache.slot_bytes() * 16);
    CHECK(cache.capacity_slots() == 16);
    CHECK(cache.num_chunks() == 1);

    GpuExpertView post_view{};
    CHECK(cache.lookup_readonly(1, 5, &post_view, false));
    CHECK(post_view.slot_id >= 0 && post_view.slot_id < 16);
    std::vector<uint8_t> post_w(ref_slot->gate_proj.weight_bytes);
    CHECK(loom_cuda_memcpy_d2h(comp_s, post_w.data(), post_view.gate_w, post_w.size()) == 0);
    CHECK(loom_cuda_stream_sync(comp_s) == 0);
    CHECK(post_w == pre_w);

    const std::string prof_path = dir + "/shuttle_experts.prof";
    CHECK(cache.save_hotness_profile(prof_path));

    const uint64_t before_staging = vram_used;
    CHECK(cache.prefill_staging_growth_bytes(8) == 16 * cache.slot_bytes());
    CHECK(cache.ensure_prefill_staging(8));
    CHECK(cache.prefill_staging_growth_bytes(8) == 0);
    CHECK(cache.prefill_staging_growth_bytes(16) == 16 * cache.slot_bytes());
    CHECK(vram_used == before_staging + 16 * cache.slot_bytes());
    cache.release_prefill_staging();
    CHECK(vram_used == before_staging);

    // Decode growth leaves the KV margin plus hysteresis and only restores whole chunks.
    ShuttleProfile decode_hw{};
    decode_hw.unified_memory = true;
    decode_hw.l1_safety_reserve = 0;
    decode_hw.l1_budget_bytes = vram_used + (1ULL << 30) + (320ULL << 20) + freed;
    ShuttlePager decode_vm;
    decode_vm.init(decode_hw);
    CHECK(decode_vm.reclaim_idle_l1_to_experts(cache, vram_used + (320ULL << 20), 32, true) == 0);
    CHECK(decode_vm.reclaim_idle_l1_to_experts(cache, vram_used + 1, 32, true) == 0);
    CHECK(decode_vm.reclaim_idle_l1_to_experts(cache, vram_used, 16, true) == 0);
    const uint32_t added = decode_vm.reclaim_idle_l1_to_experts(cache, vram_used, 32, true);
    CHECK(added == 16 && cache.capacity_slots() == 32 && cache.num_chunks() == 2);
    cache.reset();
    CHECK(vram_used == 0);

    /* Non-chunk-aligned capacity (20 = 16 + 4) must regrow its partial tail chunk after elastic shrink! */
    {
      GpuExpertCache tail_cache;
      uint64_t tail_vram = 0;
      CHECK(tail_cache.init(2, 20, 128, 128, 40, &tail_vram, /*explicit_slots=*/20));
      CHECK(tail_cache.capacity_slots() == 20 && tail_cache.num_chunks() == 2);
      const uint64_t sb = tail_cache.slot_bytes();
      const uint64_t tail_freed = tail_cache.shrink_by_bytes(sb * 2, comp_s);
      CHECK(tail_freed == sb * 4 && tail_cache.capacity_slots() == 16 && tail_cache.num_chunks() == 1);

      ShuttleProfile tail_hw{};
      tail_hw.unified_memory = true;
      tail_hw.l1_safety_reserve = 0;
      tail_hw.l1_budget_bytes = tail_vram + sb * 4;
      ShuttlePager tail_vm;
      tail_vm.init(tail_hw);
      /* Surplus of 3 slots (< 4-slot tail) does not grow; exact 4-slot surplus regrows back to 20! */
      CHECK(tail_vm.reclaim_idle_l1_to_experts(tail_cache, tail_vram + sb, 20, false) == 0);
      CHECK(tail_vm.reclaim_idle_l1_to_experts(tail_cache, tail_vram, 20, false) == 4);
      CHECK(tail_cache.capacity_slots() == 20 && tail_cache.num_chunks() == 2);

      /* Full shrink to 0 and full regrowth back to 20 (16 + 4) preserves slot 19 usability. */
      CHECK(tail_cache.shrink_by_bytes(sb * 20, comp_s) == sb * 20);
      CHECK(tail_cache.capacity_slots() == 0 && tail_cache.num_chunks() == 0);
      CHECK(tail_cache.grow_by_bytes(sb * 20, 20) == 20);
      CHECK(tail_cache.capacity_slots() == 20 && tail_cache.num_chunks() == 2);
      tail_cache.begin_step();
      for (uint32_t e = 0; e < 20; ++e) CHECK(tail_cache.promote_explicit(0, e, loader, comp_s));
      CHECK(loom_cuda_stream_sync(comp_s) == 0);
      GpuExpertView v19{};
      CHECK(tail_cache.lookup_readonly(0, 19, &v19, false) && v19.slot_id == 19);
      tail_cache.reset();
      CHECK(tail_vram == 0);
    }

    /* 5C. Verify 3-Tier Dual Startup Prewarm (L1 VRAM + L2 RAM Exclusive split from profile!) */
    SafetensorsLoader l3_loader;
    LoaderOptions l3_opts{};
    l3_opts.pin_for_cuda = false;
    l3_opts.expert_ram_budget_bytes = 1;
    CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);

    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.enable_auto_calibrate = false;
    hw.prewarm_l2_budget_bytes = 64ULL * 1024 * 1024;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, 2, 20, 64ULL * 1024 * 1024));

    GpuExpertCache cache2;
    uint64_t vram2 = 0;
    CHECK(cache2.init(2, 20, 128, 128, 40, &vram2, /*explicit_slots=*/16));
    uint32_t pre_l1 = 0, pre_l2 = 0;
    CHECK(vm.prewarm_3tier_from_profile(prof_path, cache2, copy_s, &pre_l1, &pre_l2));
    CHECK(pre_l1 == 16);
    CHECK(pre_l2 > 0);
    /* Top-ranked L1 E5 must be prewarmed into L1 VRAM and NOT duplicated in L2! */
    CHECK(cache2.is_resident(1, 5));
    CHECK(!vm.is_expert_in_l2(1, 5));
    /* Non-L1 ranked expert L0 E19 must be prewarmed into L2 RAM! */
    CHECK(!cache2.is_resident(0, 19));
    CHECK(vm.is_expert_in_l2(0, 19));

    cache2.reset();
    vm.reset();
    CHECK(vram2 == 0);
    std::filesystem::remove_all(dir, ec);
  }

  loom_cuda_stream_destroy(comp_s);
  loom_cuda_stream_destroy(copy_s);
  std::printf("  PASS (Layer Ping-Pong, Elastic L1 Compaction, & 3-Tier L1+L2 Dual Prewarm 100%% bit-exact)\n");
}

void test_tier_spec_controller_and_cache_isolation() {
  std::printf("[Test 6] TierAwareSpecController (L1/L2/L3 regimes) + Speculative L2 Cache Isolation...\n");
  using namespace loom::speculative;

  /* 6A. Same marginal confidence vector across 3 hardware regimes MUST adapt k* monotonically! */
  const float conf[5] = {0.85f, 0.72f, 0.45f, 0.25f, 0.12f};

  /* Regime 1: L1-resident (Qwen4-35B on 32G: L2=0, L3=0) -> keeps high k*! */
  TierAwareSpecController ctrl_l1;
  TierSpecConfig cfg1{};
  cfg1.is_l3_tiered = false;
  cfg1.num_layers = 40;
  cfg1.top_k = 8;
  cfg1.expert_bytes = 2359296ULL;
  cfg1.bw_l1_gbps = 954.0;
  cfg1.bw_l2_gbps = 52.0;
  cfg1.bw_l3_gbps = 6.1;
  ctrl_l1.init(cfg1);
  for (int s = 0; s < 5; ++s) {
    TierSpecObservation o{};
    o.k_verified = 5;
    o.accepted = 4;
    o.pred_cal_matched = 2.4;
    o.draft_ms = 2.0;
    o.verify_ms = 12.0;
    o.u1_total = 320;
    ctrl_l1.update(o);
  }
  const auto d_l1 = ctrl_l1.select_optimal_k(5, conf, 5);

  /* Regime 3: L3-NVMe-bound (748B on 128G: high rejected L3 I/O amplification!) -> prunes uncertain tail! */
  TierAwareSpecController ctrl_l3;
  TierSpecConfig cfg3{};
  cfg3.is_l3_tiered = true;
  cfg3.num_layers = 40;
  cfg3.top_k = 6;
  cfg3.expert_bytes = 18800640ULL;
  cfg3.bw_l1_gbps = 954.0;
  cfg3.bw_l2_gbps = 52.0;
  cfg3.bw_l3_gbps = 6.1;
  ctrl_l3.init(cfg3);
  for (int s = 0; s < 5; ++s) {
    TierSpecObservation o{};
    o.k_verified = 5;
    o.accepted = 3;
    o.pred_cal_matched = 2.4;
    o.draft_ms = 10.0;
    o.verify_ms = 350.0;
    o.u1_total = 700;
    o.u2_base = 60;
    o.u2_acc_sum = 100;
    o.u2_rej_sum = 180;
    o.u3_base = 20;
    o.u3_acc_sum = 10;
    o.u3_rej_sum = 90; /* 30 cold L3 misses per rejected draft token! */
    ctrl_l3.update(o);
  }
  const auto d_l3 = ctrl_l3.select_optimal_k(5, conf, 5);
  const float low_conf[5] = {0.22f, 0.12f, 0.08f, 0.05f, 0.03f};
  const auto d_l3_low = ctrl_l3.select_optimal_k(5, low_conf, 5);

  CHECK(d_l1.k_opt >= 4u);
  CHECK(d_l3.k_opt <= 3u);
  CHECK(d_l3.k_opt < d_l1.k_opt);
  CHECK(d_l3_low.k_opt == 0u); /* Must drop to k*=0 when L3 rejection risk destroys throughput! */

  /* Verify Tree-topology budget generalization (DFly2 / DFlash2 / Eagle-3) + Layer-1 BackendCaps query! */
  const float tree_probs[8] = {0.92f, 0.78f, 0.62f, 0.45f, 0.30f, 0.18f, 0.10f, 0.05f};
  const auto t_l1 = ctrl_l1.select_optimal_tree_budget(8, tree_probs, 8);
  const auto t_l3 = ctrl_l3.select_optimal_tree_budget(8, tree_probs, 8);
  CHECK(t_l1.k_opt > t_l3.k_opt);

  /* Cold-L3 off-manifold rejection-amplification invariant & warm-shift decay:
   *  - Cold step 0 (u3_base=18, 0 rejected) initializes mu_l3_rej >= 1.45*u3_base so cold unseen
   *    prompts do not under-price speculative L3 blowups before the first rejection.
   *  - Subsequent warm u3==0 steps still decay mu_l3_rej cleanly toward rej_floor (no warm choke).
   *  - A sudden cold rejection spike lifts mu_l3_rej rapidly in 1 step. */
  {
    TierAwareSpecController ctrl_cold;
    ctrl_cold.init(cfg3);
    TierSpecObservation s0{};
    s0.k_verified = 0;
    s0.accepted = 1;
    s0.draft_ms = 12.0;
    s0.verify_ms = 98.0;
    s0.l3_io_ms = 56.0;
    s0.u1_total = 155;
    s0.u2_base = 67;
    s0.u3_base = 18;
    ctrl_cold.update(s0);
    CHECK(ctrl_cold.mu_l3_rej() >= 1.44 * 18.0);
    CHECK(ctrl_cold.mu_l3_acc() >= 0.69 * 18.0);
    for (int w = 0; w < 8; ++w) {
      TierSpecObservation sw{};
      sw.k_verified = 5;
      sw.accepted = 6;
      sw.draft_ms = 3.0;
      sw.verify_ms = 35.0;
      sw.u1_total = 525;
      sw.u2_base = 20;
      sw.u2_acc_sum = 40;
      ctrl_cold.update(sw);
    }
    CHECK(ctrl_cold.mu_l3_rej() <= 6.0);
    TierSpecObservation spike{};
    spike.k_verified = 4;
    spike.accepted = 1;
    spike.draft_ms = 5.0;
    spike.verify_ms = 550.0;
    spike.l3_io_ms = 480.0;
    spike.u1_total = 350;
    spike.u2_base = 50;
    spike.u3_base = 18;
    spike.u3_rej_sum = 200; /* 50/tok */
    ctrl_cold.update(spike);
    CHECK(ctrl_cold.mu_l3_rej() >= 20.0);
  }
  LoomBackendCaps bcaps{};
  CHECK(loom_device_query_caps(&bcaps) == 0);
  CHECK(bcaps.abi_version == LOOM_KERNEL_ABI_VERSION);
  CHECK(bcaps.backend_kind == loom_device_backend_kind());

  /* 6B. Verify ShuttlePager::demote_rejected_l2_experts() reclaims rejected frames BEFORE warm L2! */
  const std::string dir =
      loom::pal::temp_dir() + "/loom_shuttle_test_spec_iso_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  constexpr uint32_t kL = 33, kE = 16; /* 528 experts > 512 min L2 frames -> exercises eviction! */
  write_synthetic_moe_safetensors(dir, kL, kE, 32, 32);

  SafetensorsLoader l3_loader;
  LoaderOptions l3_opts{};
  l3_opts.pin_for_cuda = false;
  l3_opts.expert_ram_budget_bytes = 1;
  CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);

  ShuttleProfile hw{};
  hw.l3_io_threads = 4;
  hw.exclusive_l1_l2 = true;
  hw.lazy_exclusive = true;
  hw.enable_auto_calibrate = false;
  ShuttlePager vm;
  vm.init(hw);
  CHECK(vm.init_expert_pager(l3_loader, kL, kE, 1ULL));
  CHECK(vm.stats().experts_l2_capacity == 512);

  vm.begin_expert_step();
  int32_t all16[16];
  for (int i = 0; i < 16; ++i) all16[i] = i;
  std::vector<size_t> l2_i, l3_i;
  std::vector<L2ExpertHandle> l2_h, l3_h;
  for (uint32_t l = 0; l < 32; ++l) {
    CHECK(vm.prepare_layer_experts(l, all16, 16, l2_i, l2_h, l3_i));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
  }
  CHECK(vm.stats().experts_l2_used == 512);

  /* Mark L0 E13 as an L1 Clean Shadow (Priority 2A) and demote L0 E14 & E15 as rejected drafts (Priority 2B)! */
  vm.notify_expert_installed_in_l1(0u, 13u);
  CHECK(vm.stats().experts_l2_shadow_count == 1);
  vm.demote_rejected_l2_experts({{0u, 14u}, {0u, 15u}});
  CHECK(vm.stats().expert_spec_demotions == 2);

  /* Touch L0 E14 again before eviction -> MUST rescue it from rejected queue! */
  int32_t e14 = 14;
  CHECK(vm.prepare_layer_experts(0, &e14, 1, l2_i, l2_h, l3_i));
  CHECK(l2_i.size() == 1 && l3_i.empty());
  vm.unpin_layer_experts();

  /* Load L32 E0 -> Priority 2A MUST release redundant L1 shadow L0 E13 FIRST (0 data lost!), preserving L0 E15! */
  int32_t e0 = 0;
  CHECK(vm.prepare_layer_experts(32, &e0, 1, l2_i, l2_h, l3_i));
  CHECK(l3_i.size() == 1);
  CHECK(vm.wait_layer_l3_experts(l3_h));
  vm.unpin_layer_experts();
  CHECK(!vm.is_expert_in_l2(0, 13)); /* Redundant L1 shadow reclaimed first (Lazy-Exclusive preserved)! */
  CHECK(vm.is_expert_in_l2(0, 15));  /* Rejected L2 frame still alive until shadows are exhausted! */

  /* Load L32 E1 -> Shadows exhausted -> Priority 2B MUST evict rejected L0 E15 BEFORE rescued L0 E14 & warm L0 E0! */
  int32_t e1 = 1;
  CHECK(vm.prepare_layer_experts(32, &e1, 1, l2_i, l2_h, l3_i));
  CHECK(l3_i.size() == 1);
  CHECK(vm.wait_layer_l3_experts(l3_h));
  vm.unpin_layer_experts();

  CHECK(!vm.is_expert_in_l2(0, 15)); /* Demoted rejected frame evicted before warm L2! */
  CHECK(vm.is_expert_in_l2(0, 14));  /* Rescued by real hit -> preserved! */
  CHECK(vm.is_expert_in_l2(0, 0));   /* Warm L2 frame -> preserved! */

  vm.reset();
  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (L1 k*=%u > L3 k*=%u, L3 low-conf k*=%u, Priority-2A shadow -> Priority-2B rejected L2 exact)\n",
              d_l1.k_opt, d_l3.k_opt, d_l3_low.k_opt);
}

void test_fp8_moe_loader_and_l3_shuttle() {
  std::printf("[Test 7] Native FP8-MoE (Per-Expert 2D F32/BF16 + Stacked 3D) Loader & L3 O_DIRECT ShuttlePaging...\n");
  constexpr uint32_t kL = 2, kE = 8;
  constexpr int32_t kD = 256, kI = 256, kBM = 128, kBK = 128;
  constexpr int32_t sD = kD / kBK, sI = kI / kBM;

  auto write_st = [](const std::string& dir, const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& specs) {
    std::filesystem::create_directories(dir);
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
      if (i > 0) hdr += ",";
      const auto& [name, dtype, shape, data] = specs[i];
      const uint64_t beg = off;
      const uint64_t end = off + data.size();
      off = end;
      hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
      for (size_t d = 0; d < shape.size(); ++d) {
        if (d > 0) hdr += ",";
        hdr += std::to_string(shape[d]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(end) + "]}";
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream ofs(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hlen));
    for (const auto& sp : specs) {
      const auto& data = std::get<3>(sp);
      ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    CHECK(ofs.good());
  };

  /* 7A. Per-expert 2D FP8-Block128 with BF16 weight_scale_inv (verifies in-place BF16->F32 in BOTH Full-Slab & L3!) */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_fp8_2d_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> specs;
    for (uint32_t l = 0; l < kL; ++l) {
      for (uint32_t e = 0; e < kE; ++e) {
        const char* pnames[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int pi = 0; pi < 3; ++pi) {
          const std::string base = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + "." + pnames[pi];
          std::vector<uint8_t> w(static_cast<size_t>(kD) * kI);
          for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>((l * 97 + e * 31 + pi * 13 + i) & 0x7Eu);
          std::vector<uint8_t> s(static_cast<size_t>(sD) * sI * 2u);
          for (int i = 0; i < sD * sI; ++i) {
            const float f = 0.0625f * static_cast<float>((l + e + pi + i) % 7 + 1);
            uint32_t fb = 0;
            std::memcpy(&fb, &f, 4);
            const uint16_t bf = static_cast<uint16_t>(fb >> 16);
            std::memcpy(s.data() + static_cast<size_t>(i) * 2u, &bf, 2);
          }
          specs.push_back({base + ".weight", "F8_E4M3", {kD, kI}, std::move(w)});
          specs.push_back({base + ".weight_scale_inv", "BF16", {sD, sI}, std::move(s)});
        }
      }
    }
    write_st(dir, specs);

    SafetensorsLoader ref_ldr, l3_ldr;
    LoaderOptions ro{}; ro.pin_for_cuda = false; ro.expert_ram_budget_bytes = 0;
    CHECK(ref_ldr.load_directory(dir, ro) == LOOM_OK);
    CHECK(ref_ldr.stats().expert_quant_format == ExpertQuantFormat::kFp8Block);
    CHECK(ref_ldr.packed_experts().size() == kL * kE);

    LoaderOptions lo{}; lo.pin_for_cuda = false; lo.expert_ram_budget_bytes = 1;
    CHECK(l3_ldr.load_directory(dir, lo) == LOOM_OK);
    CHECK(l3_ldr.is_experts_l3_tiered());
    CHECK(l3_ldr.stats().expert_quant_format == ExpertQuantFormat::kFp8Block);

    ShuttleProfile hw{};
    hw.l3_io_threads = 2; hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_ldr, kL, kE, 64ULL * 1024 * 1024));
    int32_t eids[4] = {0, 3, 5, 7};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1, eids, 4, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 4 && vm.wait_layer_l3_experts(l3_h));
    for (size_t i = 0; i < 4; ++i) {
      const auto* rs = ref_ldr.find_packed_expert(1, static_cast<uint32_t>(eids[i]));
      CHECK(rs != nullptr);
      CHECK(rs->gate_proj.scale_block_m == kBM && rs->gate_proj.scale_block_k == kBK);
      CHECK(l3_h[i].slot_desc.gate_proj.scale_block_m == kBM && l3_h[i].slot_desc.gate_proj.scale_block_k == kBK);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.gate_proj.weight_offset,
                        ref_ldr.expert_slab_base() + rs->gate_proj.weight_offset, rs->gate_proj.weight_bytes) == 0);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.gate_proj.scale_offset,
                        ref_ldr.expert_slab_base() + rs->gate_proj.scale_offset, rs->gate_proj.scale_bytes) == 0);
      const float* sf = reinterpret_cast<const float*>(l3_h[i].slab_base + l3_h[i].slot_desc.gate_proj.scale_offset);
      CHECK(sf[0] > 0.05f && sf[0] < 0.50f);
    }
    vm.unpin_layer_experts();
    vm.reset();
    std::filesystem::remove_all(dir, ec);
  }

  /* 7B. Stacked 3D FP8-Block128 (gate_up_proj [E, 2*I, D] + down_proj [E, D, I]) Full-Slab & L3 O_DIRECT! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_fp8_3d_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> specs;
    for (uint32_t l = 0; l < kL; ++l) {
      const std::string base = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
      std::vector<uint8_t> gu_w(static_cast<size_t>(kE) * (2 * kI) * kD);
      std::vector<uint8_t> dn_w(static_cast<size_t>(kE) * kD * kI);
      for (size_t i = 0; i < gu_w.size(); ++i) gu_w[i] = static_cast<uint8_t>((l * 53 + i * 7) & 0x7Eu);
      for (size_t i = 0; i < dn_w.size(); ++i) dn_w[i] = static_cast<uint8_t>((l * 41 + i * 11) & 0x7Eu);
      std::vector<uint8_t> gu_s(static_cast<size_t>(kE) * (2 * sI) * sD * sizeof(float));
      std::vector<uint8_t> dn_s(static_cast<size_t>(kE) * sD * sI * sizeof(float));
      for (size_t i = 0; i < gu_s.size() / 4u; ++i) {
        const float f = 0.02f + 0.005f * static_cast<float>((l + i) % 9);
        std::memcpy(gu_s.data() + i * 4u, &f, 4);
      }
      for (size_t i = 0; i < dn_s.size() / 4u; ++i) {
        const float f = 0.03f + 0.004f * static_cast<float>((l + i) % 11);
        std::memcpy(dn_s.data() + i * 4u, &f, 4);
      }
      specs.push_back({base + "gate_up_proj", "F8_E4M3", {kE, 2 * kI, kD}, std::move(gu_w)});
      specs.push_back({base + "gate_up_proj_scale_inv", "F32", {kE, 2 * sI, sD}, std::move(gu_s)});
      specs.push_back({base + "down_proj", "F8_E4M3", {kE, kD, kI}, std::move(dn_w)});
      specs.push_back({base + "down_proj_scale_inv", "F32", {kE, sD, sI}, std::move(dn_s)});
    }
    write_st(dir, specs);

    SafetensorsLoader ref_ldr, l3_ldr;
    LoaderOptions ro{}; ro.pin_for_cuda = false; ro.expert_ram_budget_bytes = 0;
    CHECK(ref_ldr.load_directory(dir, ro) == LOOM_OK);
    CHECK(ref_ldr.stats().expert_quant_format == ExpertQuantFormat::kFp8Block);
    CHECK(ref_ldr.packed_experts().size() == kL * kE);

    LoaderOptions lo{}; lo.pin_for_cuda = false; lo.expert_ram_budget_bytes = 1;
    CHECK(l3_ldr.load_directory(dir, lo) == LOOM_OK);
    CHECK(l3_ldr.is_experts_l3_tiered());
    CHECK(l3_ldr.expert_l3_sources().size() == kL * kE);

    ShuttleProfile hw{};
    hw.l3_io_threads = 2; hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_ldr, kL, kE, 64ULL * 1024 * 1024));
    int32_t eids[4] = {1, 2, 4, 6};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(0, eids, 4, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 4 && vm.wait_layer_l3_experts(l3_h));
    for (size_t i = 0; i < 4; ++i) {
      const auto* rs = ref_ldr.find_packed_expert(0, static_cast<uint32_t>(eids[i]));
      CHECK(rs != nullptr);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.up_proj.weight_offset,
                        ref_ldr.expert_slab_base() + rs->up_proj.weight_offset, rs->up_proj.weight_bytes) == 0);
      CHECK(std::memcmp(l3_h[i].slab_base + l3_h[i].slot_desc.down_proj.scale_offset,
                        ref_ldr.expert_slab_base() + rs->down_proj.scale_offset, rs->down_proj.scale_bytes) == 0);
    }
    vm.unpin_layer_experts();
    vm.reset();
    std::filesystem::remove_all(dir, ec);
  }
  std::printf("  PASS (Per-expert 2D BF16->F32 & Stacked 3D FP8-Block128 100%% byte-exact across Full-Slab & L3 O_DIRECT)\n");
}

void test_prewarm_tight_l2_and_shadow_cutoff() {
  uint64_t free_b = 0, total_b = 0;
  if (loom_cuda_mem_get_info(&free_b, &total_b) != 0 || total_b == 0) {
    g_shuttle_gpu_skipped = true;
    std::printf("[SKIP] [Test 8] ShuttlePaging GPU tight-L2 prewarm skipped (CPU-only build / no GPU)\n");
    return;
  }
  std::printf("[Test 8] ShuttlePaging Tight-L2 Prewarm (l2<16 & DSV-12 Direct-DMA Exact Shadow Cutoff)...\n");

  void* copy_s = nullptr;
  CHECK(loom_cuda_stream_create(&copy_s) == 0);

  /* 8A. Tiny pool (total_experts = 12 < 16) with 4 pre-occupied L2 frames (free_l2 = 8 < 16):
   *     Verifies init_expert_pager has no std::clamp(lo>hi) UB AND prewarm Stage 1 clamps want to
   *     free_l2_frames_.size() instead of aborting early and dropping top profile entries! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_tiny_prewarm_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    constexpr uint32_t kL = 2, kE = 6; /* 12 total experts < 16 */
    write_synthetic_moe_safetensors(dir, kL, kE, 128, 128);

    SafetensorsLoader l3_loader;
    LoaderOptions l3_opts{};
    l3_opts.pin_for_cuda = false;
    l3_opts.expert_ram_budget_bytes = 1;
    CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);
    CHECK(l3_loader.is_experts_l3_tiered());

    /* Build a persisted profile ranking all 12 experts strictly descending. */
    const std::string prof_path = dir + "/shuttle_experts.prof";
    {
      GpuExpertCache scache;
      uint64_t v = 0;
      CHECK(scache.init(kL, kE, 128, 128, kL * kE, &v, /*explicit_slots=*/12));
      for (uint32_t l = 0; l < kL; ++l) {
        for (uint32_t e = 0; e < kE; ++e) {
          scache.set_expert_score(l, e, 100.0f - static_cast<float>(l * kE + e));
        }
      }
      CHECK(scache.save_hotness_profile(prof_path));
      scache.reset();
      CHECK(v == 0);
    }

    ShuttleProfile hw{};
    hw.l3_io_threads = 2;
    hw.enable_auto_calibrate = false;
    hw.prewarm_l2_budget_bytes = 64ULL * 1024 * 1024;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 1ULL));
    CHECK(vm.stats().experts_l2_capacity == kL * kE);

    /* Pre-occupy 4 cold L2 frames so free_l2_frames_.size() == 8 < 10 (l1_cap)! */
    int32_t cold4[4] = {2, 3, 4, 5};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1, cold4, 4, l2_i, l2_h, l3_i));
    CHECK(l3_i.size() == 4 && vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();

    GpuExpertCache cache;
    uint64_t vram = 0;
    CHECK(cache.init(kL, kE, 128, 128, kL * kE, &vram, /*explicit_slots=*/10));
    uint32_t pre_l1 = 0, pre_l2 = 0;
    CHECK(vm.prewarm_3tier_from_profile(prof_path, cache, copy_s, &pre_l1, &pre_l2));
    CHECK(pre_l1 == 10); /* Must NOT abort when free_l2 (8) < l1_cap (10): completes in 2 waves (8 + 2)! */
    CHECK(pre_l2 == 0);  /* Remaining 2 lowest-ranked experts (L1 E4, E5) were already resident in L2! */
    CHECK(cache.is_resident(0, 0) && cache.is_resident(1, 3));

    cache.reset();
    vm.reset();
    CHECK(vram == 0);
    std::filesystem::remove_all(dir, ec);
  }

  /* 8B. Direct-DMA MXFP4 (>= 8 MiB/expert) Exact DSV-12 Mid-Stage-1 Clean Shadow Cutoff Boundary:
   *     20 experts (8.35 MiB each -> direct_dma_enabled_=true), l2_total=20, l1_cap=12, max_l2_prewarm=14,
   *     shadow_reserve=14 -> Stage 1 MUST load 12/12 L1, retain EXACTLY 20-14=6 top shadows, release the
   *     other 6 staging frames, and Stage 2 MUST load 8/8 (100%) remaining non-L1 experts with 0 crowd-out! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_dsv12_cutoff_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    constexpr uint32_t kL = 2, kE = 10; /* 20 total experts */
    constexpr int32_t kH = 2048, kI = 2688; /* 3*(2688*1024 + 2688*64) = 8,773,632 B (8.37 MiB) >= 8 MiB! */
    struct Spec { std::string name; std::string dtype; std::vector<int64_t> shape; uint64_t nbytes; uint8_t seed; };
    std::vector<Spec> specs;
    specs.reserve(kL * kE * 6u);
    for (uint32_t l = 0; l < kL; ++l) {
      for (uint32_t e = 0; e < kE; ++e) {
        const std::string pfx = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e);
        const std::pair<const char*, std::pair<int64_t, int64_t>> projs[3] = {
            {"w1", {kI, kH}}, {"w3", {kI, kH}}, {"w2", {kH, kI}}};
        for (int p = 0; p < 3; ++p) {
          const int64_t out_n = projs[p].second.first;
          const int64_t in_k = projs[p].second.second;
          const uint8_t seed = static_cast<uint8_t>((l * 53u + e * 11u + static_cast<uint32_t>(p) * 7u + 1u) & 0x7Fu);
          specs.push_back({pfx + "." + projs[p].first + ".weight", "I8", {out_n, in_k / 2},
                           static_cast<uint64_t>(out_n * (in_k / 2)), seed});
          specs.push_back({pfx + "." + projs[p].first + ".scale", "F8_E8M0", {out_n, in_k / 32},
                           static_cast<uint64_t>(out_n * (in_k / 32)), static_cast<uint8_t>(seed + 100u)});
        }
      }
    }
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
      if (i > 0) hdr += ",";
      const uint64_t beg = off;
      const uint64_t end = off + specs[i].nbytes;
      off = end;
      hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[" +
             std::to_string(specs[i].shape[0]) + "," + std::to_string(specs[i].shape[1]) +
             "],\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(end) + "]}";
    }
    hdr += "}";
    {
      const uint64_t hlen = hdr.size();
      std::ofstream ofs(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
      CHECK(ofs.is_open());
      ofs.write(reinterpret_cast<const char*>(&hlen), 8);
      ofs.write(hdr.data(), static_cast<std::streamsize>(hlen));
      std::vector<uint8_t> buf;
      for (const auto& sp : specs) {
        buf.assign(static_cast<size_t>(sp.nbytes), sp.seed);
        if (!buf.empty()) buf[0] = static_cast<uint8_t>(sp.seed ^ 0x5Au);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
      }
      CHECK(ofs.good());
    }

    SafetensorsLoader l3_loader;
    LoaderOptions l3_opts{};
    l3_opts.pin_for_cuda = false;
    l3_opts.expert_ram_budget_bytes = 1;
    CHECK(l3_loader.load_directory(dir, l3_opts) == LOOM_OK);
    CHECK(l3_loader.is_experts_l3_tiered());
    CHECK(l3_loader.l3_expert_slot_bytes() >= (8ULL << 20));

    const std::string prof_path = dir + "/shuttle_experts.prof";
    {
      GpuExpertCache scache;
      uint64_t v = 0;
      CHECK(scache.init(kL, kE, kH, kI, kL * kE, &v, /*explicit_slots=*/1, 0, /*is_mxfp4=*/true));
      for (uint32_t l = 0; l < kL; ++l) {
        for (uint32_t e = 0; e < kE; ++e) {
          scache.set_expert_score(l, e, 200.0f - static_cast<float>(l * kE + e));
        }
      }
      CHECK(scache.save_hotness_profile(prof_path));
      scache.reset();
      CHECK(v == 0);
    }

    const uint64_t frame_stride = ((l3_loader.l3_expert_slot_bytes() + 6ULL * 4096ULL + 4095ULL) & ~4095ULL);
    ShuttleProfile hw{};
    hw.unified_memory = false; /* Force discrete Direct-to-Frame O_DIRECT path for exact DSV-12 check! */
    hw.exclusive_l1_l2 = true;
    hw.lazy_exclusive = true;
    hw.l3_io_threads = 4;
    hw.enable_auto_calibrate = false;
    hw.prewarm_l2_budget_bytes = 14ULL * frame_stride; /* max_l2_prewarm = 14 -> shadow_reserve = 14 */

    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_loader, kL, kE, 20ULL * frame_stride));
    CHECK(vm.stats().experts_l2_capacity == 20);

    GpuExpertCache cache;
    uint64_t vram = 0;
    CHECK(cache.init(kL, kE, kH, kI, kL * kE, &vram, /*explicit_slots=*/12, 0, /*is_mxfp4=*/true));
    uint32_t pre_l1 = 0, pre_l2 = 0;
    CHECK(vm.prewarm_3tier_from_profile(prof_path, cache, copy_s, &pre_l1, &pre_l2));

    CHECK(pre_l1 == 12);                             /* All 12 L1 slots filled (L0 E0..9 + L1 E0..1)! */
    CHECK(vm.stats().experts_l2_shadow_count == 6);  /* Exact mid-Stage-1 cutoff: 20 - 14 = 6 top shadows! */
    CHECK(pre_l2 == 8);                              /* Stage 2 loaded 100% of remaining 8 non-L1 experts! */
    CHECK(vm.stats().experts_l2_used == 14);         /* 6 Clean Shadows + 8 non-L1 hot L2 = 14 <= 20! */
    /* Top-6 ranked (L0 E0..5) retained as L1+L2 Clean Shadows; L0 E6..9 & L1 E0..1 in L1 only (no shadow)! */
    for (uint32_t e = 0; e < 6; ++e) {
      CHECK(cache.is_resident(0, e) && vm.is_expert_in_l2(0, e));
    }
    for (uint32_t e = 6; e < 10; ++e) {
      CHECK(cache.is_resident(0, e) && !vm.is_expert_in_l2(0, e));
    }
    CHECK(cache.is_resident(1, 0) && !vm.is_expert_in_l2(1, 0));
    CHECK(cache.is_resident(1, 1) && !vm.is_expert_in_l2(1, 1));
    /* All 8 non-L1 experts (L1 E2..9) prewarmed into L2 RAM with zero crowd-out and byte-exact payload! */
    for (uint32_t e = 2; e < 10; ++e) {
      CHECK(!cache.is_resident(1, e) && vm.is_expert_in_l2(1, e));
    }
    int32_t check_e = 9;
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h, l3_h;
    CHECK(vm.prepare_layer_experts(1, &check_e, 1, l2_i, l2_h, l3_i));
    CHECK(l2_i.size() == 1 && l3_i.empty() && l2_h[0].valid());
    const uint8_t exp_seed = static_cast<uint8_t>((1u * 53u + 9u * 11u + 1u) & 0x7Fu);
    const uint8_t* w1_ptr = l2_h[0].slab_base + l2_h[0].slot_desc.gate_proj.weight_offset;
    CHECK(w1_ptr[0] == static_cast<uint8_t>(exp_seed ^ 0x5Au) && w1_ptr[1] == exp_seed);
    vm.unpin_layer_experts();

    cache.reset();
    vm.reset();
    CHECK(vram == 0);
    std::filesystem::remove_all(dir, ec);
  }

  loom_cuda_stream_destroy(copy_s);
  std::printf("  PASS (l2<16 clamp & DSV-12 Direct-DMA exact cutoff: L1=12, shadows=6/6, L2=8/8 100%% byte-exact)\n");
}

void test_streaming_l3_and_parallel_direct_chunks() {
  std::printf("[Test 9] ShuttlePaging Streaming wait_next_l3_experts & Parallel Sub-Chunk Direct-DMA O_DIRECT...\n");

  /* 9A. Small NVFP4 bounce-read streaming delivery across 6 experts. */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_stream_nvfp4_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    constexpr uint32_t kL = 2, kE = 8;
    write_synthetic_moe_safetensors(dir, kL, kE, 128, 128);

    SafetensorsLoader ref_ldr, l3_ldr;
    LoaderOptions ro{};
    ro.pin_for_cuda = false;
    ro.expert_ram_budget_bytes = 0;
    CHECK(ref_ldr.load_directory(dir, ro) == LOOM_OK);
    LoaderOptions lo{};
    lo.pin_for_cuda = false;
    lo.expert_ram_budget_bytes = 1;
    CHECK(l3_ldr.load_directory(dir, lo) == LOOM_OK);
    CHECK(l3_ldr.is_experts_l3_tiered());

    ShuttleProfile hw{};
    hw.l3_io_threads = 4;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_ldr, kL, kE, 64ULL * 1024 * 1024));

    const int32_t eids[6] = {0, 2, 3, 5, 6, 7};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h;
    CHECK(vm.prepare_layer_experts(1, eids, 6, l2_i, l2_h, l3_i));
    CHECK(l2_i.empty() && l3_i.size() == 6);

    std::vector<uint8_t> seen(6, 0u);
    size_t total_delivered = 0;
    bool all_done = false;
    std::vector<std::pair<size_t, L2ExpertHandle>> ready;
    while (!all_done) {
      CHECK(vm.wait_next_l3_experts(ready, all_done));
      for (const auto& [jidx, h] : ready) {
        CHECK(jidx < 6u && seen[jidx] == 0u && h.valid() && h.from_l3);
        seen[jidx] = 1u;
        ++total_delivered;
        const auto* rs = ref_ldr.find_packed_expert(1, static_cast<uint32_t>(eids[l3_i[jidx]]));
        CHECK(rs != nullptr);
        CHECK(std::memcmp(h.slab_base + h.slot_desc.gate_proj.weight_offset,
                          ref_ldr.expert_slab_base() + rs->gate_proj.weight_offset,
                          rs->gate_proj.weight_bytes) == 0);
        CHECK(std::memcmp(h.slab_base + h.slot_desc.up_proj.weight_offset,
                          ref_ldr.expert_slab_base() + rs->up_proj.weight_offset,
                          rs->up_proj.weight_bytes) == 0);
        CHECK(std::memcmp(h.slab_base + h.slot_desc.down_proj.scale_offset,
                          ref_ldr.expert_slab_base() + rs->down_proj.scale_offset,
                          rs->down_proj.scale_bytes) == 0);
      }
    }
    CHECK(total_delivered == 6u);
    CHECK(vm.stats().expert_l3_pageins == 6u);
    vm.unpin_layer_experts();
    vm.reset();
    std::filesystem::remove_all(dir, ec);
  }

  /* 9B. Large MXFP4 (>= 8 MiB/expert) Parallel Sub-Chunk Direct-to-Frame O_DIRECT streaming!
   *     Verifies plan_direct_dma_batch splits each 8.37 MiB expert into >=2 4K-aligned DirectIoChunks
   *     and wait_next_l3_experts streams all 4 experts 100% byte-exact on weights AND scales! */
  {
    const std::string dir =
        loom::pal::temp_dir() + "/loom_test_shuttle_stream_mxfp4_" + std::to_string(loom::pal::current_pid());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    constexpr uint32_t kL = 1, kE = 5; /* 5 experts in 4 L2 frames -> exercises eviction + Direct-DMA reuse! */
    constexpr int32_t kH = 2048, kI = 2688; /* 8.37 MiB/expert -> >= 2 sub-chunks/expert! */
    struct Spec { std::string name; std::string dtype; std::vector<int64_t> shape; uint64_t nbytes; uint8_t seed; };
    std::vector<Spec> specs;
    specs.reserve(kL * kE * 6u);
    for (uint32_t e = 0; e < kE; ++e) {
      const std::string pfx = "layers.0.ffn.experts." + std::to_string(e);
      const std::pair<const char*, std::pair<int64_t, int64_t>> projs[3] = {
          {"w1", {kI, kH}}, {"w3", {kI, kH}}, {"w2", {kH, kI}}};
      for (int p = 0; p < 3; ++p) {
        const int64_t out_n = projs[p].second.first;
        const int64_t in_k = projs[p].second.second;
        const uint8_t seed = static_cast<uint8_t>((e * 29u + static_cast<uint32_t>(p) * 13u + 5u) & 0x7Fu);
        specs.push_back({pfx + "." + projs[p].first + ".weight", "I8", {out_n, in_k / 2},
                         static_cast<uint64_t>(out_n * (in_k / 2)), seed});
        specs.push_back({pfx + "." + projs[p].first + ".scale", "F8_E8M0", {out_n, in_k / 32},
                         static_cast<uint64_t>(out_n * (in_k / 32)), static_cast<uint8_t>(seed + 80u)});
      }
    }
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
      if (i > 0) hdr += ",";
      const uint64_t beg = off;
      const uint64_t end = off + specs[i].nbytes;
      off = end;
      hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[" +
             std::to_string(specs[i].shape[0]) + "," + std::to_string(specs[i].shape[1]) +
             "],\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(end) + "]}";
    }
    hdr += "}";
    std::vector<std::vector<uint8_t>> expected_payloads;
    expected_payloads.reserve(specs.size());
    {
      const uint64_t hlen = hdr.size();
      std::ofstream ofs(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
      CHECK(ofs.is_open());
      ofs.write(reinterpret_cast<const char*>(&hlen), 8);
      ofs.write(hdr.data(), static_cast<std::streamsize>(hlen));
      for (const auto& sp : specs) {
        std::vector<uint8_t> buf(static_cast<size_t>(sp.nbytes));
        for (size_t k = 0; k < buf.size(); ++k) {
          buf[k] = static_cast<uint8_t>((sp.seed + (k >> 12) * 3u + (k & 0x1Fu)) & 0xFFu);
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        expected_payloads.push_back(std::move(buf));
      }
      CHECK(ofs.good());
    }

    SafetensorsLoader l3_ldr;
    LoaderOptions lo{};
    lo.pin_for_cuda = false;
    lo.expert_ram_budget_bytes = 1;
    CHECK(l3_ldr.load_directory(dir, lo) == LOOM_OK);
    CHECK(l3_ldr.is_experts_l3_tiered());

    const uint64_t frame_stride = ((l3_ldr.l3_expert_slot_bytes() + 6ULL * 4096ULL + 4095ULL) & ~4095ULL);
    ShuttleProfile hw{};
    hw.unified_memory = false; /* Exercise discrete Direct-to-Frame parallel sub-chunk O_DIRECT path! */
    hw.l3_io_threads = 8;
    hw.enable_auto_calibrate = false;
    ShuttlePager vm;
    vm.init(hw);
    CHECK(vm.init_expert_pager(l3_ldr, kL, kE, 4ULL * frame_stride));

    const int32_t eids[4] = {0, 1, 2, 3};
    std::vector<size_t> l2_i, l3_i;
    std::vector<L2ExpertHandle> l2_h;
    CHECK(vm.prepare_layer_experts(0, eids, 4, l2_i, l2_h, l3_i));
    CHECK(l2_i.empty() && l3_i.size() == 4);

    std::vector<uint8_t> seen(4, 0u);
    size_t delivered = 0;
    size_t waves = 0;
    bool all_done = false;
    std::vector<std::pair<size_t, L2ExpertHandle>> ready;
    while (!all_done) {
      CHECK(vm.wait_next_l3_experts(ready, all_done));
      if (!ready.empty()) ++waves;
      for (const auto& [jidx, h] : ready) {
        CHECK(jidx < 4u && seen[jidx] == 0u && h.valid() && h.from_l3);
        seen[jidx] = 1u;
        ++delivered;
        const uint32_t e = static_cast<uint32_t>(eids[l3_i[jidx]]);
        const PackedProjView* pvs[3] = {&h.slot_desc.gate_proj, &h.slot_desc.up_proj, &h.slot_desc.down_proj};
        for (int p = 0; p < 3; ++p) {
          const size_t w_idx = static_cast<size_t>(e) * 6u + static_cast<size_t>(p) * 2u;
          const size_t s_idx = w_idx + 1u;
          CHECK(pvs[p]->weight_bytes == expected_payloads[w_idx].size());
          CHECK(pvs[p]->scale_bytes == expected_payloads[s_idx].size());
          CHECK(std::memcmp(h.slab_base + pvs[p]->weight_offset,
                            expected_payloads[w_idx].data(), pvs[p]->weight_bytes) == 0);
          CHECK(std::memcmp(h.slab_base + pvs[p]->scale_offset,
                            expected_payloads[s_idx].data(), pvs[p]->scale_bytes) == 0);
        }
      }
    }
    CHECK(delivered == 4u);
    CHECK(vm.stats().expert_l3_pageins == 4u);
    /* When shard_direct_fd is valid (O_DIRECT/F_NOCACHE), 4 x 8.37 MiB experts split into >= 8 chunks! */
    if (loom::pal::is_valid_file(l3_ldr.shard_direct_fd(0))) {
      CHECK(vm.stats().l3_coalesced_reads >= 8u);
    }
    vm.unpin_layer_experts();

    /* Regression check (Bug #14-2): evict one Direct-DMA frame and reuse it for E4, verifying 100% byte-exact! */
    const int32_t eid4 = 4;
    CHECK(vm.prepare_layer_experts(0, &eid4, 1, l2_i, l2_h, l3_i));
    CHECK(l2_i.empty() && l3_i.size() == 1);
    std::vector<L2ExpertHandle> l3_h4;
    CHECK(vm.wait_layer_l3_experts(l3_h4));
    CHECK(l3_h4.size() == 1 && l3_h4[0].valid() && l3_h4[0].from_l3);
    const PackedProjView* pvs4[3] = {
        &l3_h4[0].slot_desc.gate_proj, &l3_h4[0].slot_desc.up_proj, &l3_h4[0].slot_desc.down_proj};
    for (int p = 0; p < 3; ++p) {
      const size_t w_idx = 4u * 6u + static_cast<size_t>(p) * 2u;
      const size_t s_idx = w_idx + 1u;
      CHECK(pvs4[p]->weight_bytes == expected_payloads[w_idx].size());
      CHECK(pvs4[p]->scale_bytes == expected_payloads[s_idx].size());
      CHECK(std::memcmp(l3_h4[0].slab_base + pvs4[p]->weight_offset,
                        expected_payloads[w_idx].data(), pvs4[p]->weight_bytes) == 0);
      CHECK(std::memcmp(l3_h4[0].slab_base + pvs4[p]->scale_offset,
                        expected_payloads[s_idx].data(), pvs4[p]->scale_bytes) == 0);
    }
    vm.unpin_layer_experts();
    vm.reset();
    std::filesystem::remove_all(dir, ec);
    std::printf("  PASS (NVFP4 6/6 & Direct-DMA MXFP4 5/5 eviction+sub-chunk streamed in %zu waves, 100%% byte-exact)\n", waves);
  }
}

void test_hotset_store_and_corruption() {
  std::printf("[Test 10] Always-Warm HotSetTracker (LMHS0001 binary round-trip, CRC32 corruption, committed-only EMA)...\n");
  const std::string path =
      loom::pal::temp_dir() + "/loom_test_hotset_" + std::to_string(loom::pal::current_pid()) + ".bin";
  std::error_code ec;
  std::filesystem::remove(path, ec);

  constexpr uint32_t kL = 4, kE = 16;
  HotSetTracker tr;
  tr.init(kL, kE, path, /*enabled=*/true);
  CHECK(tr.enabled() && tr.total_tokens() == 0 && tr.active_experts() == 0);

  /* Record 3 steps where tok_idx >= accepted MUST be strictly ignored (rejected speculative drafts!). */
  std::vector<HotSetRouteRecord> recs = {
      {0, 5, 0}, {1, 3, 0}, {2, 7, 1}, {3, 15, 2}, /* tok_idx=2 rejected when accepted=2! */
  };
  for (int s = 0; s < 5; ++s) {
    tr.record_committed_step(/*accepted_tokens=*/2u, recs, /*periodic_save_interval=*/0u);
  }
  /* Add a hotter expert (L0 E2) in recent steps to test EMA ordering! */
  std::vector<HotSetRouteRecord> hot_rec = {{0, 2, 0}};
  for (int s = 0; s < 12; ++s) {
    tr.record_committed_step(1u, hot_rec, 0u);
  }
  CHECK(tr.total_tokens() == 22u);
  CHECK(tr.expert_heat(3, 15) == 0.0f); /* Rejected draft tok_idx=2 NEVER recorded! */
  CHECK(tr.expert_heat(0, 2) > tr.expert_heat(0, 5));
  CHECK(tr.active_experts() == 4u);
  CHECK(tr.save());
  CHECK(!tr.dirty());

  /* Reload into fresh tracker -> exact values & ranked ordering! */
  HotSetTracker loaded;
  loaded.init(kL, kE, path, true);
  CHECK(loaded.load());
  CHECK(loaded.total_tokens() == 22u);
  CHECK(loaded.active_experts() == 4u);
  std::vector<GpuExpertCache::HotnessEntry> ranked;
  loaded.export_ranked(ranked);
  CHECK(ranked.size() == 4u);
  CHECK(ranked[0].layer_id == 0 && ranked[0].expert_id == 2);
  CHECK(ranked[1].score <= ranked[0].score && ranked[3].score > 0.0f);

  /* Geometry mismatch MUST be rejected cleanly! */
  HotSetTracker wrong_geom;
  wrong_geom.init(kL + 1, kE, path, true);
  CHECK(!wrong_geom.load());

  /* Corrupt 1 payload byte -> CRC32 MUST reject cleanly! */
  {
    std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(fs.is_open());
    fs.seekg(static_cast<std::streamoff>(sizeof(HotSetTracker::Header) + 4));
    char b = 0;
    fs.read(&b, 1);
    b ^= static_cast<char>(0x55);
    fs.seekp(static_cast<std::streamoff>(sizeof(HotSetTracker::Header) + 4));
    fs.write(&b, 1);
    fs.flush();
  }
  HotSetTracker corrupt_chk;
  corrupt_chk.init(kL, kE, path, true);
  CHECK(!corrupt_chk.load());

  /* Truncated & 0-byte files MUST be rejected cleanly! */
  {
    std::ofstream trunc_fs(path, std::ios::binary | std::ios::trunc);
    trunc_fs.write("LMHS0001", 8);
  }
  CHECK(!corrupt_chk.load());
  {
    std::ofstream empty_fs(path, std::ios::binary | std::ios::trunc);
  }
  CHECK(!corrupt_chk.load());

  /* Valid-CRC32 file containing NaN / +Inf / -Inf / negative floats MUST sanitize cleanly to 0.0f! */
  {
    std::vector<float> bad_vals(static_cast<size_t>(kL) * kE, 0.0f);
    bad_vals[0] = std::numeric_limits<float>::quiet_NaN();
    bad_vals[1] = std::numeric_limits<float>::infinity();
    bad_vals[2] = -std::numeric_limits<float>::infinity();
    bad_vals[3] = -42.0f;
    bad_vals[4] = 3.5f;
    HotSetTracker::Header hdr{};
    std::memcpy(hdr.magic, HotSetTracker::kMagic, sizeof(HotSetTracker::kMagic));
    hdr.version = HotSetTracker::kVersion;
    hdr.num_layers = kL;
    hdr.num_experts = kE;
    hdr.header_bytes = sizeof(HotSetTracker::Header);
    hdr.total_tokens = 17u;
    hdr.crc32 = 0u;
    uint32_t crc = HotSetTracker::compute_crc32(&hdr, sizeof(hdr), 0u);
    crc = HotSetTracker::compute_crc32(bad_vals.data(), bad_vals.size() * sizeof(float), crc);
    hdr.crc32 = crc;
    std::ofstream bf(path, std::ios::binary | std::ios::trunc);
    bf.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    bf.write(reinterpret_cast<const char*>(bad_vals.data()),
             static_cast<std::streamsize>(bad_vals.size() * sizeof(float)));
  }
  HotSetTracker san_chk;
  san_chk.init(kL, kE, path, true);
  CHECK(san_chk.load());
  CHECK(san_chk.expert_heat(0, 0) == 0.0f && san_chk.expert_heat(0, 1) == 0.0f &&
        san_chk.expert_heat(0, 2) == 0.0f && san_chk.expert_heat(0, 3) == 0.0f);
  CHECK(san_chk.expert_heat(0, 4) > 3.4f && san_chk.active_experts() == 1u);

  /* Save to non-existent directory MUST fail cleanly without leaving orphan .tmp files! */
  CHECK(!san_chk.save_to(path + "_no_such_dir/hotset.bin"));

  std::filesystem::remove(path, ec);
  std::printf("  PASS (LMHS0001 round-trip, committed-only filter, NaN/Inf/trunc/CRC32 & geometry rejection exact)\n");
}

void test_always_warm_boot_and_prefill_l2_protection() {
  std::printf("[Test 11] Always-Warm 3-Tier HotSet Preload + S3-FIFO + Prefill-vs-Decode L2 Eviction Protection...\n");
  const std::string dir =
      loom::pal::temp_dir() + "/loom_shuttle_hotset_prot_" + std::to_string(loom::pal::current_pid());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  constexpr uint32_t kL = 36, kE = 16; /* 576 experts > 512 L2 frames -> forces eviction pressure! */
  write_synthetic_moe_safetensors(dir, kL, kE, 32, 32);

  SafetensorsLoader l3_ldr;
  LoaderOptions opts{};
  opts.pin_for_cuda = false;
  opts.expert_ram_budget_bytes = 1;
  CHECK(l3_ldr.load_directory(dir, opts) == LOOM_OK);

  ShuttleProfile hw{};
  hw.l3_io_threads = 4;
  hw.exclusive_l1_l2 = true;
  hw.lazy_exclusive = true;
  hw.enable_auto_calibrate = false;
  ShuttlePager vm;
  vm.init(hw);
  CHECK(vm.init_expert_pager(l3_ldr, kL, kE, 1ULL));
  CHECK(vm.stats().experts_l2_capacity == 512);

  /* Protect top 2 layers (L34..35 = 32 experts, modeling DSpark MTP) first! */
  CHECK(vm.prewarm_layer_range_l2(34, 36, kE) == 32u);
  vm.set_l2_protect_layer_begin(34);

  /* Build a synthetic HotSet ranking the hottest 400 backbone experts (L0..24) in descending heat order! */
  std::vector<GpuExpertCache::HotnessEntry> ranked;
  for (uint32_t l = 0; l < 25; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      const float sc = 1000.0f - static_cast<float>(l * kE + e);
      ranked.push_back({l, e, sc});
    }
  }
  GpuExpertCache dummy_l1; /* 0 L1 slots (works on CPU-only CTest too!) -> tests pure L2 boot preload! */
  uint32_t pre_l1 = 0, pre_l2 = 0;
  CHECK(vm.prewarm_3tier_from_entries(ranked, dummy_l1, nullptr, &pre_l1, &pre_l2, /*max_l2_fill_frac=*/0.80f));
  /* Free frames before Stage 2 = 512 - 32 = 480 -> 80% = 384 hottest backbone experts preloaded in L2! */
  CHECK(pre_l2 == 384u);
  /* Verify top-ranked experts (L0..L23) are L2-resident while cold L24 E0..15 were NOT preloaded yet! */
  CHECK(vm.is_expert_in_l2(0, 0));
  CHECK(vm.is_expert_in_l2(23, 15));
  CHECK(!vm.is_expert_in_l2(24, 0));
  /* Verify DSpark protected layers 34..35 remain 100% resident! */
  CHECK(vm.is_expert_in_l2(34, 0) && vm.is_expert_in_l2(35, 15));

  /* Now simulate a multi-layer Path B prefill storm (`prefill_transient=true`) across L24..33 (160 cold experts > 96 free frames!).
   * With Addendum #1 Priority-1B transient recycling, Layer l+1 MUST reuse Layer l's 16 transient frames and evict ZERO hot decode frames! */
  int32_t all16[16];
  for (int i = 0; i < 16; ++i) all16[i] = i;
  std::vector<size_t> l2_i, l3_i;
  std::vector<L2ExpertHandle> l2_h, l3_h;
  vm.begin_expert_step(34);
  for (uint32_t l = 24; l < 34; ++l) {
    CHECK(vm.prepare_layer_experts(l, all16, 16, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
    CHECK(vm.wait_layer_l3_experts(l3_h));
    vm.unpin_layer_experts();
  }

  /* Verify 100% (384/384!) of the hot-set preloaded decode experts AND all 32 protected experts SURVIVED the prefill storm! */
  uint32_t survived = 0;
  for (uint32_t l = 0; l < 24; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      if (vm.is_expert_in_l2(l, e)) ++survived;
    }
  }
  CHECK(survived == 384u);
  CHECK(vm.is_expert_in_l2(34, 0) && vm.is_expert_in_l2(35, 15));

  /* Verify pinned transient frame is preserved (NOT dropped/orphaned) during Priority-1B reclamation,
   * and is cleanly reclaimed once unpinned without evicting warm decode L2 experts! */
  const uint8_t* la_slab = nullptr;
  PackedExpertSlot la_slot{};
  CHECK(vm.is_expert_in_l2(33, 0));
  CHECK(vm.pin_expert_for_lookahead(33, 0, la_slab, la_slot));
  CHECK(vm.prepare_layer_experts(24, all16, 16, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
  CHECK(vm.wait_layer_l3_experts(l3_h));
  vm.unpin_layer_experts();
  /* Pinned (L33, E0) MUST still be L2-resident while pinned! */
  CHECK(vm.is_expert_in_l2(33, 0));
  vm.finish_lookahead_batch();
  /* Now that (L33, E0) is unpinned, next transient wave reclaims it cleanly without evicting any warm L0..23 expert! */
  CHECK(vm.prepare_layer_experts(25, all16, 16, l2_i, l2_h, l3_i, nullptr, /*prefill_transient=*/true));
  CHECK(vm.wait_layer_l3_experts(l3_h));
  vm.unpin_layer_experts();
  survived = 0;
  for (uint32_t l = 0; l < 24; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      if (vm.is_expert_in_l2(l, e)) ++survived;
    }
  }
  CHECK(survived == 384u);
  CHECK(vm.is_expert_in_l2(34, 0) && vm.is_expert_in_l2(35, 15));

  /* Verify selective post-warmup L2 retention + zero-NVMe in-place reuse in prewarm_3tier_from_entries! */
  CHECK(vm.unprotected_l2_capacity() == vm.stats().experts_l2_capacity - 32u);
  std::vector<uint8_t> keep_gids(static_cast<size_t>(kL) * kE, 0u);
  for (uint32_t e = 0; e < kE; ++e) keep_gids[e] = 1u; /* Retain Layer 0 only */
  // A deferred copy holds its source after the layer pin is dropped.
  CHECK(vm.prepare_layer_experts(1, all16, 16, l2_i, l2_h, l3_i));
  CHECK(l2_h.size() == 16u);
  vm.pin_frames_for_dualbus_dma(0, l2_h);
  vm.unpin_layer_experts();
  vm.evict_unprotected_l2_frames(&keep_gids);
  CHECK(vm.is_expert_in_l2(1, 0) && vm.is_expert_in_l2(1, 15));
  vm.finish_dualbus_dma_batch(0);
  vm.evict_unprotected_l2_frames(&keep_gids);
  for (uint32_t e = 0; e < kE; ++e) CHECK(vm.is_expert_in_l2(0, e));
  CHECK(!vm.is_expert_in_l2(1, 0) && !vm.is_expert_in_l2(23, 15));
  CHECK(vm.is_expert_in_l2(34, 0) && vm.is_expert_in_l2(35, 15));
  CHECK(vm.stats().experts_l2_used == kE + 32u);

  const uint64_t reads_before = vm.stats().l3_coalesced_reads;
  uint32_t re_l1 = 0, re_l2 = 0;
  std::vector<GpuExpertCache::HotnessEntry> reuse_entries;
  for (uint32_t e = 0; e < kE; ++e) reuse_entries.push_back({0u, e, 200.0f - static_cast<float>(e)});
  CHECK(vm.prewarm_3tier_from_entries(reuse_entries, dummy_l1, nullptr, &re_l1, &re_l2, 0.80f));
  CHECK(re_l2 == kE);
  CHECK(vm.stats().l3_coalesced_reads == reads_before); /* 0 NVMe reads for already-resident Layer 0! */

  vm.reset();
  std::filesystem::remove_all(dir, ec);
  std::printf("  PASS (HotSet L2=%u + 32 protected; 160-expert prefill storm + pinned-transient test evicted 0/384 warm L2!)\n",
              pre_l2);
}

void test_hotset_skew_aware_allocation() {
  std::printf("[Test 12] HotSet Skew-Aware Global Heat-Ranked L1 & L2 Allocation (Per-Layer Floor + DSpark Protection)...\n");
  constexpr uint32_t kTotalL = 6; /* L0..3 backbone, L4..5 DSpark protected */
  constexpr uint32_t kBackboneL = 4;
  constexpr uint32_t kE = 32;
  HotSetTracker hs;
  hs.init(kTotalL, kE, "", /*enabled=*/true);

  /* Construct realistic Zipfian skew:
   *   - L0: flat layer (all 32 experts hit once -> low individual scores)
   *   - L1: heavily skewed middle layer (experts 0..19 hit 20x each -> huge scores)
   *   - L2 & L3: moderately skewed (experts 0..9 hit 8x each, rest 1x)
   *   - L4 & L5: DSpark layers (hit 50x each -> MUST be excluded by [0..kBackboneL)!) */
  std::vector<HotSetRouteRecord> recs;
  for (uint32_t e = 0; e < kE; ++e) recs.push_back({0u, e, 0});
  for (int rep = 0; rep < 20; ++rep) {
    for (uint32_t e = 0; e < 20; ++e) recs.push_back({1u, e, 0});
  }
  for (uint32_t e = 20; e < kE; ++e) recs.push_back({1u, e, 0});
  for (uint32_t l : {2u, 3u}) {
    for (int rep = 0; rep < 8; ++rep) {
      for (uint32_t e = 0; e < 10; ++e) recs.push_back({l, e, 0});
    }
    for (uint32_t e = 10; e < kE; ++e) recs.push_back({l, e, 0});
  }
  for (uint32_t l : {4u, 5u}) {
    for (int rep = 0; rep < 50; ++rep) {
      for (uint32_t e = 0; e < 8; ++e) recs.push_back({l, e, 0});
    }
  }
  hs.record_committed_step(/*accepted_tokens=*/1u, recs, /*periodic_save_interval=*/0u);

  constexpr uint32_t kL1Cap = 32;
  constexpr uint32_t kL2Cap = 40;
  constexpr uint32_t kMinL1 = 4;
  constexpr uint32_t kMinL2 = 6;
  std::vector<GpuExpertCache::HotnessEntry> plan;
  hs.export_skew_aware(plan, 0u, kBackboneL, kL1Cap, kL2Cap, kMinL1, kMinL2);
  CHECK(plan.size() == kBackboneL * kE);

  uint32_t l1_cnt[kBackboneL] = {};
  uint32_t l2_cnt[kBackboneL] = {};
  for (size_t i = 0; i < plan.size(); ++i) {
    /* DSpark layers 4..5 MUST NEVER appear in backbone HotSet plan! */
    CHECK(plan[i].layer_id < kBackboneL);
    if (i < kL1Cap) {
      ++l1_cnt[plan[i].layer_id];
      if (i > 0) CHECK(plan[i - 1].score >= plan[i].score);
    } else if (i < kL1Cap + kL2Cap) {
      ++l2_cnt[plan[i].layer_id];
      if (i > kL1Cap) CHECK(plan[i - 1].score >= plan[i].score);
    }
  }
  /* Flat layer L0 MUST receive at least kMinL1 L1 slots & kMinL2 L2 slots (never starved!). */
  CHECK(l1_cnt[0] == kMinL1);
  CHECK(l2_cnt[0] >= kMinL2);
  /* Heavily skewed layer L1 MUST capture ALL 20 of its super-hot experts in L1 (far above uniform 8)! */
  CHECK(l1_cnt[1] == 20u);
  /* Moderately skewed L2 & L3 capture their floors cleanly and fill the remaining 8 L1 slots. */
  CHECK(l1_cnt[2] >= kMinL1 && l1_cnt[3] >= kMinL1);
  CHECK(l1_cnt[0] + l1_cnt[1] + l1_cnt[2] + l1_cnt[3] == kL1Cap);
  CHECK(l2_cnt[0] + l2_cnt[1] + l2_cnt[2] + l2_cnt[3] == kL2Cap);
  for (uint32_t l = 0; l < kBackboneL; ++l) {
    CHECK(l2_cnt[l] >= kMinL2);
  }

  /* Edge cases: huge budget (UINT32_MAX must not OOM), l1_budget=0 & l2_budget>0, l1_budget < n_layers! */
  {
    std::vector<GpuExpertCache::HotnessEntry> edge_plan;
    hs.export_skew_aware(edge_plan, 0u, kBackboneL, UINT32_MAX, UINT32_MAX, 100u, 100u);
    CHECK(edge_plan.size() == kBackboneL * kE);
    hs.export_skew_aware(edge_plan, 0u, kBackboneL, 0u, 24u, 4u, 6u);
    CHECK(edge_plan.size() == kBackboneL * kE);
    hs.export_skew_aware(edge_plan, 0u, kBackboneL, 2u, 12u, 4u, 6u);
    CHECK(edge_plan.size() == kBackboneL * kE);
  }

  /* Minimax Dual-Bus Split exhaustive verification against brute-force makespan minimization! */
  {
    CHECK(shuttle_minimax_dualbus_split(nullptr, 0u, 0.48) == 0u);
    double w1[1] = {1.0};
    CHECK(shuttle_minimax_dualbus_split(w1, 1u, 0.48) == 1u);
    /* Verify even n_l2 = 4, frac = 0.48 picks k=2 (NOT conservative floor k=1!) */
    double w4[4] = {1.0, 1.0, 1.0, 1.0};
    CHECK(shuttle_minimax_dualbus_split(w4, 4u, 0.48) == 2u);
    /* Verify skewed multi-token weights + extreme fractions against brute-force argmin! */
    const double test_fracs[] = {0.05, 0.25, 0.48, 0.50, 0.67, 0.95};
    const std::vector<std::vector<double>> cases = {
        {1.0, 1.0},
        {2.25, 1.0},
        {2.25, 2.25},
        {1.75, 1.50, 1.25, 1.0, 1.0, 1.0},
        {2.50, 2.00, 1.50, 1.25, 1.0, 1.0, 1.0, 1.0},
    };
    for (double f : test_fracs) {
      for (const auto& ws : cases) {
        const size_t got = shuttle_minimax_dualbus_split(ws.data(), ws.size(), f);
        CHECK(got >= 1u && got <= ws.size());
        double tot = 0.0;
        for (double v : ws) tot += v;
        double best_m = tot / (1.0 - f);
        size_t exp_k = 0u;
        double rem = tot;
        for (size_t k = 0; k < ws.size(); ++k) {
          rem -= ws[k];
          const double m = std::max(static_cast<double>(k + 1u) / f, rem / (1.0 - f));
          if (m + 1e-12 < best_m) {
            best_m = m;
            exp_k = k + 1u;
          }
        }
        if (exp_k == 0u) exp_k = 1u;
        CHECK(got == exp_k);
      }
    }
  }
  std::printf("  PASS (L1=[%u,%u,%u,%u] L2=[%u,%u,%u,%u], DSpark L4..5 excluded, floors, skew & minimax split exact!)\n",
              l1_cnt[0], l1_cnt[1], l1_cnt[2], l1_cnt[3], l2_cnt[0], l2_cnt[1], l2_cnt[2], l2_cnt[3]);
}

}  // namespace

int main() {
  test_phi_and_affinity();
  test_odirect_unaligned_read();
  test_l3_persistent_radix_prefix();
  test_3tier_exclusive_and_lazy_shuttle();
  test_cuda_layer_pager_elastic_and_3tier_prewarm();
  test_tier_spec_controller_and_cache_isolation();
  test_fp8_moe_loader_and_l3_shuttle();
  test_prewarm_tight_l2_and_shadow_cutoff();
  test_streaming_l3_and_parallel_direct_chunks();
  test_hotset_store_and_corruption();
  test_always_warm_boot_and_prefill_l2_protection();
  test_hotset_skew_aware_allocation();
  if (g_shuttle_gpu_skipped) {
    std::printf("\n[LOOM SHUTTLE PAGING TESTS PASSED (CPU-only; GPU subtests [SKIP])]\n");
  } else {
    std::printf("\n[ALL LOOM SHUTTLE PAGING TESTS PASSED]\n");
  }
  return 0;
}
