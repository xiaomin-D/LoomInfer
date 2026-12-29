#include "shuttle_test_common.hpp"
#include "models/hy4_flash/hy4_internal.hpp"

#include <array>
#include <numeric>

namespace {

using namespace loom::blocks;
using namespace loom::memory;
namespace pal = loom::pal;
namespace fs = std::filesystem;

constexpr auto kFormat = ExpertQuantFormat::kInt4G128;
constexpr size_t kWeight = 256 * 32 * 4;
constexpr size_t kScale = 256 * 2 * 2;
constexpr size_t kSlot = 3 * (kWeight + kScale);
using Bytes = std::vector<uint8_t>;

Bytes pattern(size_t bytes, uint32_t seed) {
  Bytes data(bytes);
  for (auto& v : data) {
    seed = seed * 1664525u + 1013904223u;
    v = static_cast<uint8_t>(seed >> 24);
  }
  return data;
}

struct Tensor {
  std::string name, dtype, shape;
  const Bytes& data;
};

uint64_t write_shard(const fs::path& path, std::initializer_list<Tensor> tensors, std::string* index = nullptr) {
  std::string header = "{";
  size_t off = 0;
  for (const auto& t : tensors) {
    if (index) *index += ",\"" + t.name + "\":\"" + path.filename().string() + "\"";
    if (off) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape +
              ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
    off += t.data.size();
  }
  header += "}";
  while (header.size() % 8) header += " ";
  const uint64_t n = header.size();
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&n), sizeof(n));
  file.write(header.data(), n);
  for (const auto& t : tensors) file.write(reinterpret_cast<const char*>(t.data.data()), t.data.size());
  file.close();
  CHECK(file.good());
  return sizeof(n) + n;
}

struct Fixture {
  const Bytes gu = pattern(8 * kWeight, 1), gs = pattern(8 * kScale, 2);
  const Bytes dw = pattern(4 * kWeight, 3), ds = pattern(4 * kScale, 4);
  const Bytes table = pattern(64 * 96 * 2, 5);
  uint64_t gu_base = 0, dn_base = 0, emb_base = 0;

  explicit Fixture(const fs::path& dir) {
    // Skipped vision files deliberately do not exist.
    std::string index = R"({"weight_map":{"visual.blocks.0.weight":"v.safetensors","vit.pos":"v.safetensors")";
    for (int layer = 1; layer <= 41; ++layer) {
      const auto id = std::to_string(layer);
      const std::string prefix = "model.layers." + id + ".mlp.experts.";
      const auto a = write_shard(dir / ("gu" + id + ".safetensors"),
                                 {{prefix + "gate_up_proj_packed", "I32", "[4,512,32]", gu},
                                  {prefix + "gate_up_proj_scale", "BF16", "[4,512,2]", gs}}, &index);
      const auto b = write_shard(dir / ("dn" + id + ".safetensors"),
                                 {{prefix + "down_proj_packed", "I32", "[4,256,32]", dw},
                                  {prefix + "down_proj_scale", "BF16", "[4,256,2]", ds}}, &index);
      if (layer == 1) {
        gu_base = a;
        dn_base = b;
      }
    }
    emb_base = write_shard(dir / "engram.safetensors",
                           {{"model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
                             "BF16", "[64,96]", table}}, &index);
    std::ofstream(dir / "model.safetensors.index.json") << index << "}}";
  }

  void check_slot(const uint8_t* slab, const PackedExpertSlot& slot) const {
    CHECK(slab && slot.quant_format == kFormat && slot.total_bytes == kSlot && slot.slab_offset % 256 == 0);
    const PackedProjView* projs[] = {&slot.gate_proj, &slot.up_proj, &slot.down_proj};
    for (size_t i = 0; i < 3; ++i) {
      const auto& p = *projs[i];
      CHECK(p.present && p.quant_format == kFormat && p.in_features == 256 && p.out_features == 256);
      CHECK(p.scale_block_m == 1 && p.scale_block_k == 128 && p.weight_scale_2 == 1 && p.input_scale == 1);
      CHECK(p.weight_bytes == kWeight && p.scale_bytes == kScale);
      CHECK(p.weight_offset == slot.slab_offset + i * (kWeight + kScale));
      CHECK(p.scale_offset == p.weight_offset + kWeight);
      const size_t slice = i < 2 ? 2 * slot.expert_id + i : slot.expert_id;
      CHECK(std::memcmp(slab + p.weight_offset, (i < 2 ? gu : dw).data() + slice * kWeight, kWeight) == 0);
      CHECK(std::memcmp(slab + p.scale_offset, (i < 2 ? gs : ds).data() + slice * kScale, kScale) == 0);
    }
  }
};

void check_device(const SafetensorsLoader& loader) {
  GpuExpertCache cache;
  CHECK(cache.init(42, 512, 1536, 1536, 41 * 512, nullptr, 0, 0, kFormat));
  CHECK(cache.slot_bytes() == 3649536);
  CHECK(!cache.init(2, 4, 192, 256, 4, nullptr, 0, 0, kFormat));
  uint64_t free_bytes = 0, total = 0;
  if (loom_cuda_mem_get_info(&free_bytes, &total) != 0 || !total) {
    std::puts("Device unavailable, skipping staging and promotion");
    return;
  }
  CHECK(cache.init(2, 4, 256, 256, 4, nullptr, 1, 0, kFormat));
  CHECK(cache.slot_bytes() == kSlot && cache.vram_bytes() == kSlot);
  CHECK(cache.ensure_prefill_staging(4));
  void* stream = nullptr;
  CHECK(loom_cuda_stream_create(&stream) == 0);
  const auto& slot = *loader.find_packed_expert(1, 3);
  GpuExpertView view{};
  auto verify = [&]() {
    const auto* base = static_cast<const uint8_t*>(view.gate_w);
    CHECK(view.gate_sf == base + kWeight && view.up_w == base + kWeight + kScale);
    CHECK(view.up_sf == base + 2 * kWeight + kScale && view.down_w == base + 2 * (kWeight + kScale));
    CHECK(view.down_sf == base + kSlot - kScale && !cache.pending_swizzle_count());
    Bytes got(kSlot);
    CHECK(loom_cuda_memcpy_d2h(stream, got.data(), base, kSlot) == 0);
    CHECK(loom_cuda_stream_sync(stream) == 0);
    CHECK(std::memcmp(got.data(), loader.expert_slab_base() + slot.slab_offset, kSlot) == 0);
  };
  std::vector<GpuExpertCache::PendingSwizzle> pending;
  CHECK(cache.stage_prefill_expert(1, 2, loader.expert_slab_base(), slot, stream, view, &pending));
  CHECK(pending.empty());
  verify();
  CHECK(cache.promote_explicit(1, 3, loader, stream));
  CHECK(cache.lookup_readonly(1, 3, &view));
  verify();
  /* Partial-tail INT4-g128 cache regrowth: non-chunk-aligned 20 = 16 + 4 slots. */
  CHECK(cache.init(42, 4, 256, 256, 41 * 4, nullptr, 20, 0, kFormat));
  CHECK(cache.capacity_slots() == 20 && cache.num_chunks() == 2);
  CHECK(cache.shrink_by_bytes(kSlot, stream) == 4 * kSlot);
  CHECK(cache.capacity_slots() == 16 && cache.num_chunks() == 1);
  CHECK(cache.grow_by_bytes(4 * kSlot, 20) == 4);
  CHECK(cache.capacity_slots() == 20 && cache.num_chunks() == 2);
  CHECK(loom_cuda_stream_destroy(stream) == 0);
}

void check_experts(const Fixture& f, const SafetensorsLoader& loader, bool tiered) {
  CHECK(loader.stats().expert_quant_format == kFormat && loader.is_experts_l3_tiered() == tiered);
  CHECK(loader.stats().skipped_vision_tensors == 2 && loader.stats().total_shards_opened == 83);
  CHECK(loader.stats().engram_bytes_mmapped == f.table.size());
  for (const auto& [name, meta] : loader.tensors()) {
    if (name.find(".mlp.experts.") == std::string::npos) continue;
    CHECK(!loader.shard_mmap_base(meta.shard_id));
    if (tiered) {
      CHECK(pal::is_valid_file(loader.shard_fd(meta.shard_id)) ||
            pal::is_valid_file(loader.shard_direct_fd(meta.shard_id)));
    }
  }
  loom::Hy4Config cfg{};
  cfg.routed_expert_hidden_size = cfg.moe_intermediate_size = 256;
  cfg.n_routed_experts = 4;
  cfg.is_dense_mlp_layer.assign(42, false);
  cfg.is_dense_mlp_layer[0] = true;
  CHECK(cfg.validate_routed_experts(loader) == LOOM_OK);
  // Missing expert in an active MoE layer, excess expert ID, non-positive count, or missing later layer must fail.
  cfg.n_routed_experts = 5;
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_IO);
  cfg.n_routed_experts = 3; // fixture has experts 0..3 -> E3 exceeds n_routed_experts
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_IO);
  cfg.n_routed_experts = 0;
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_IO);
  cfg.n_routed_experts = 4;
  cfg.num_hidden_layers = 43;
  cfg.is_dense_mlp_layer.assign(43, false);
  cfg.is_dense_mlp_layer[0] = true;
  CHECK(cfg.validate_routed_experts(loader, 42) == LOOM_OK);
  CHECK(cfg.validate_routed_experts(loader, 0) == LOOM_ERR_IO);
  cfg.num_hidden_layers = 42;
  cfg.is_dense_mlp_layer.assign(42, false);
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_IO);
  cfg.is_dense_mlp_layer[0] = true;
  cfg.moe_intermediate_size = 128;
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_IO);
  if (!tiered) {
    CHECK(loader.packed_experts().size() == 41 * 4);
    for (const auto& slot : loader.packed_experts()) f.check_slot(loader.expert_slab_base(), slot);
    check_device(loader);
    return;
  }
  CHECK(!loader.expert_slab_base() && loader.l3_expert_slot_bytes() == kSlot);
  CHECK(loader.expert_l3_sources().size() == 41 * 4);
  for (uint32_t e = 0; e < 4; ++e) {
    const auto* src = loader.find_expert_l3_source(1, e);
    CHECK(src && src->quant_format == kFormat && src->total_bytes == kSlot);
    const ExpertProjL3* projs[] = {&src->gate_proj, &src->up_proj, &src->down_proj};
    for (size_t i = 0; i < 3; ++i) {
      const auto& p = *projs[i];
      const size_t slice = i < 2 ? 2 * e + i : e;
      const size_t base = i < 2 ? f.gu_base : f.dn_base;
      CHECK(p.quant_format == kFormat && p.raw_scale_dtype == SafetensorDType::kBF16);
      CHECK(p.w_shard_id == p.s_shard_id && p.w_file_offset == base + slice * kWeight);
      CHECK(p.s_file_offset == base + (i < 2 ? f.gu.size() : f.dw.size()) + slice * kScale);
      CHECK(p.w_bytes == kWeight && p.s_bytes == kScale && p.s_slab_bytes == kScale);
      CHECK(p.rel_weight_offset == i * (kWeight + kScale) && p.rel_scale_offset == p.rel_weight_offset + kWeight);
    }
  }
  ShuttleProfile hw{};
  hw.enable_auto_calibrate = false;
  hw.l3_io_threads = 2;
  ShuttlePager pager;
  pager.init(hw);
  CHECK(pager.init_expert_pager(loader, 42, 4, 1));
  const int32_t ids[] = {3, 1, 0, 2};
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<size_t> hits, misses;
    std::vector<L2ExpertHandle> cached, loaded;
    CHECK(pager.prepare_layer_experts(1, ids, 4, hits, cached, misses));
    CHECK(misses.size() == (pass ? 0u : 4u));
    if (!pass) CHECK(pager.wait_layer_l3_experts(loaded));
    const auto& handles = pass ? cached : loaded;
    CHECK(handles.size() == 4);
    for (const auto& h : handles) {
      CHECK(h.valid() && h.slot_desc.layer_id == 1);
      f.check_slot(h.slab_base, h.slot_desc);
    }
    pager.unpin_layer_experts();
  }
}

void check_bf16_matrix() {
  TensorMeta meta{};
  meta.dtype = SafetensorDType::kBF16;
  meta.shape = {128, 256};
  meta.nbytes = 128 * 256 * sizeof(uint16_t);
  CHECK(meta.is_bf16_matrix());
  meta.dtype = SafetensorDType::kF16;
  CHECK(!meta.is_bf16_matrix());
  meta.dtype = SafetensorDType::kBF16;
  meta.shape = {128 * 256};
  CHECK(!meta.is_bf16_matrix());
  meta.shape = {128, 128};
  CHECK(!meta.is_bf16_matrix());
}

void check_mlp_triplet_validation() {
  loom::Hy4Config cfg{};
  cfg.hidden_size = 256;
  cfg.intermediate_size = 512;
  cfg.moe_intermediate_size = 384;

  auto make_lin = [](int32_t out_n, int32_t in_k) {
    loom::DenseLinearWeight w{};
    w.out_n = out_n;
    w.in_k = in_k;
    return w;
  };
  auto make_nv = [](void* sentinel, int32_t out_n, int32_t in_k) {
    loom::Nvfp4GpuWeight w{};
    w.weight.bind_borrowed(sentinel, 0, 16);
    w.out_n = out_n;
    w.in_k = in_k;
    return w;
  };

  uint8_t dummy = 0;
  loom::Nvfp4GpuWeight empty_nv{};
  loom::DenseLinearWeight empty_lin{};

  /* Valid dense BF16/FP8 triplet & valid shared auto-width triplet (exp_i = -1). */
  CHECK(cfg.validate_mlp_triplet(0, empty_nv, empty_nv, empty_nv,
                                 make_lin(512, 256), make_lin(512, 256), make_lin(256, 512),
                                 cfg.intermediate_size, "dense") == LOOM_OK);
  CHECK(cfg.validate_mlp_triplet(1, empty_nv, empty_nv, empty_nv,
                                 make_lin(384, 256), make_lin(384, 256), make_lin(256, 384),
                                 -1, "shared") == LOOM_OK);
  /* Valid NVFP4 triplet. */
  CHECK(cfg.validate_mlp_triplet(0, make_nv(&dummy, 512, 256), make_nv(&dummy, 512, 256), make_nv(&dummy, 256, 512),
                                 empty_lin, empty_lin, empty_lin,
                                 cfg.intermediate_size, "dense") == LOOM_OK);
  /* Reject mixed NVFP4 / dense formats. */
  CHECK(cfg.validate_mlp_triplet(0, make_nv(&dummy, 512, 256), empty_nv, make_nv(&dummy, 256, 512),
                                 empty_lin, make_lin(512, 256), empty_lin,
                                 cfg.intermediate_size, "dense") == LOOM_ERR_IO);
  /* Reject out-of-range shared intermediate width (> max(intermediate_size, moe_intermediate_size)). */
  CHECK(cfg.validate_mlp_triplet(1, empty_nv, empty_nv, empty_nv,
                                 make_lin(640, 256), make_lin(640, 256), make_lin(256, 640),
                                 -1, "shared") == LOOM_ERR_IO);
  /* Reject transposed down_proj & mismatched up_proj. */
  CHECK(cfg.validate_mlp_triplet(0, empty_nv, empty_nv, empty_nv,
                                 make_lin(512, 256), make_lin(512, 256), make_lin(512, 256),
                                 cfg.intermediate_size, "dense") == LOOM_ERR_IO);
  CHECK(cfg.validate_mlp_triplet(1, empty_nv, empty_nv, empty_nv,
                                 make_lin(384, 256), make_lin(256, 256), make_lin(256, 384),
                                 -1, "shared") == LOOM_ERR_IO);
}

void check_variants(const fs::path& dir) {
  CHECK(fs::create_directory(dir));
  const auto path = dir / "model.safetensors";
  const std::string p = "model.layers.1.mlp.experts.";
  const Bytes w = pattern(kWeight, 7);
  Bytes f16(kScale), f32(kScale * 2);
  for (size_t i = 0; i < kScale / 2; ++i) {
    f16[2 * i + 1] = 0x3c;  // 1.0
    f32[4 * i + 3] = 0x40;  // 2.0
  }
  const Bytes shape32{0, 1, 0, 0, 0, 1, 0, 0};
  const Bytes shape64{0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0};
  auto write_unfused = [&](const Tensor& gate_shape) {
    write_shard(path, {{p + "0.gate_proj.weight_packed", "I32", "[256,32]", w},
                       {p + "0.gate_proj.weight_scale", "F16", "[256,2]", f16},
                       gate_shape,
                       {p + "0.up_proj.weight_packed", "I32", "[256,32]", w},
                       {p + "0.up_proj.weight_scale", "F32", "[256,2]", f32},
                       {p + "0.up_proj.weight_shape", "I32", "[2]", shape32},
                       {p + "0.down_proj.weight_packed", "I32", "[256,32]", w},
                       {p + "0.down_proj.weight_scale", "F32", "[256,2]", f32}});
  };
  const auto gate_shape = p + "0.gate_proj.weight_shape";
  write_unfused({gate_shape, "I64", "[2]", shape64});
  LoaderOptions opts{};
  opts.pin_for_cuda = false;
  for (bool tiered : {false, true}) {
    opts.expert_ram_budget_bytes = tiered ? 1 : 0;
    SafetensorsLoader loader;
    CHECK(loader.load_directory(dir.string(), opts) == LOOM_OK);
    CHECK(loader.is_experts_l3_tiered() == tiered);
    // A non-packed classification would retain this entire expert-only mapping.
    const auto* shape = loader.find_tensor(gate_shape);
    CHECK(shape && !loader.shard_mmap_base(shape->shard_id));
    CHECK(pal::is_valid_file(loader.shard_fd(shape->shard_id)) == tiered);
    ShuttleProfile hw{};
    hw.enable_auto_calibrate = false;
    hw.l3_io_threads = 1;
    ShuttlePager pager;
    pager.init(hw);
    CHECK(pager.init_expert_pager(loader, 2, 1, 1));
    const int32_t id = 0;
    std::vector<size_t> hits, misses;
    std::vector<L2ExpertHandle> handles;
    CHECK(pager.prepare_layer_experts(1, &id, 1, hits, handles, misses));
    if (tiered) CHECK(pager.wait_layer_l3_experts(handles));
    CHECK(handles.size() == 1 && handles.front().valid());
    const auto& h = handles.front();
    const auto& slot = h.slot_desc;
    CHECK(slot.quant_format == kFormat && slot.total_bytes == kSlot);
    for (const auto* proj : {&slot.gate_proj, &slot.up_proj, &slot.down_proj}) {
      CHECK(std::memcmp(h.slab_base + proj->weight_offset, w.data(), w.size()) == 0);
      const uint16_t expected = proj == &slot.gate_proj ? 0x3f80 : 0x4000;
      const auto* scale = reinterpret_cast<const uint16_t*>(h.slab_base + proj->scale_offset);
      CHECK(proj->scale_bytes == kScale);
      for (size_t i = 0; i < kScale / 2; ++i) CHECK(scale[i] == expected);
    }
    pager.unpin_layer_experts();
  }

  // Check logical [N,K] against packed [N,K/8]. Reject wrong axes, dtype and rank in either tier.
  const Bytes packed_shape{0, 1, 0, 0, 32, 0, 0, 0};
  const Bytes wrong_n{128, 0, 0, 0, 0, 1, 0, 0};
  for (const auto& bad : {Tensor{gate_shape, "I32", "[2]", packed_shape},
                          Tensor{gate_shape, "I32", "[2]", wrong_n},
                          Tensor{gate_shape, "F32", "[2]", shape32},
                          Tensor{gate_shape, "I64", "[1,2]", shape64}}) {
    write_unfused(bad);
    for (bool tiered : {false, true}) {
      opts.expert_ram_budget_bytes = tiered ? 1 : 0;
      SafetensorsLoader invalid;
      CHECK(invalid.load_directory(dir.string(), opts) == LOOM_ERR_IO);
      CHECK(invalid.last_error().find("weight_shape") != std::string::npos);
    }
  }

  // Same byte counts, wrong scale axes. A byte-only check would silently accept this.
  const Bytes gu = pattern(2 * kWeight, 8);
  write_shard(path, {{p + "gate_up_proj_packed", "I32", "[1,512,32]", gu},
                     {p + "gate_up_proj_scale", "BF16", "[1,256,4]", f32},
                     {p + "down_proj_packed", "I32", "[1,256,32]", w},
                     {p + "down_proj_scale", "BF16", "[1,256,2]", f16}});
  SafetensorsLoader loader;
  CHECK(loader.load_directory(dir.string(), opts) == LOOM_ERR_IO);
  CHECK(loader.last_error().find("scale") != std::string::npos);

  // Regression for the shared slicing code. FP8 still expands its BF16 block scales to F32.
  const Bytes fp8_scales{0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40};
  const Bytes down_scales{0x80, 0x3f, 0x00, 0x40};
  write_shard(path, {{p + "gate_up_proj", "F8_E4M3", "[1,512,128]", gu},
                     {p + "gate_up_proj_scale_inv", "BF16", "[1,4,1]", fp8_scales},
                     {p + "down_proj", "F8_E4M3", "[1,128,256]", w},
                     {p + "down_proj_scale_inv", "BF16", "[1,1,2]", down_scales}});
  opts.expert_ram_budget_bytes = 0;
  CHECK(loader.load_directory(dir.string(), opts) == LOOM_OK);
  const auto* slot = loader.find_packed_expert(1, 0);
  CHECK(slot && slot->quant_format == ExpertQuantFormat::kFp8Block);
  CHECK(slot->up_proj.scale_bytes == 2 * sizeof(float) && slot->down_proj.in_features == 256);
  const auto* up = reinterpret_cast<const float*>(loader.expert_slab_base() + slot->up_proj.scale_offset);
  CHECK(up[0] == 3.0f && up[1] == 4.0f);
  loom::Hy4Config cfg{};
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_UNSUPPORTED_MODEL);

  // The shared loader also supports MXFP4. Hy4 must reject it before dispatching NVFP4.
  const Bytes mx_scales = pattern(256 * 8, 9);
  write_shard(path, {{p + "0.gate_proj.weight", "U8", "[256,128]", w},
                     {p + "0.gate_proj.weight_scale", "F8_E8M0", "[256,8]", mx_scales},
                     {p + "0.up_proj.weight", "U8", "[256,128]", w},
                     {p + "0.up_proj.weight_scale", "F8_E8M0", "[256,8]", mx_scales},
                     {p + "0.down_proj.weight", "U8", "[256,128]", w},
                     {p + "0.down_proj.weight_scale", "F8_E8M0", "[256,8]", mx_scales}});
  opts.expert_ram_budget_bytes = 1;
  CHECK(loader.load_directory(dir.string(), opts) == LOOM_OK);
  CHECK(loader.is_experts_l3_tiered() && loader.stats().expert_quant_format == ExpertQuantFormat::kMxfp4);
  CHECK(cfg.validate_routed_experts(loader) == LOOM_ERR_UNSUPPORTED_MODEL);

  // Full MoE checkpoint missing routed experts or invalid n_routed_experts<=0 must fail; dense-only partial loads pass.
  SafetensorsLoader empty_loader;
  loom::Hy4Config moe_cfg{};
  moe_cfg.num_hidden_layers = 2;
  moe_cfg.n_routed_experts = 4;
  moe_cfg.is_dense_mlp_layer = {true, false};
  CHECK(moe_cfg.validate_routed_experts(empty_loader, 2) == LOOM_ERR_IO);
  CHECK(moe_cfg.validate_routed_experts(empty_loader, 1) == LOOM_OK);
  moe_cfg.n_routed_experts = 0;
  CHECK(moe_cfg.validate_routed_experts(empty_loader, 2) == LOOM_ERR_IO);
  CHECK(moe_cfg.validate_routed_experts(empty_loader, 1) == LOOM_OK);
}

void check_engram(const Fixture& f, const SafetensorsLoader& loader) {
  const auto* v = loader.find_engram_layer(1);
  CHECK(v && v->weight_dtype == SafetensorDType::kBF16 && v->num_rows == 64 && v->embed_dim == 96);
  CHECK(v->weight_ptr && v->weight_bytes == f.table.size() && v->emb_file_offset == f.emb_base);
  CHECK(!v->scale_inv_ptr && !v->scale_inv_bytes && !pal::is_valid_file(v->scale_inv_fd));
  CHECK(pal::is_valid_file(v->fd));
  const bool has_direct_io = pal::is_valid_file(v->direct_fd);

  EngramHasher hasher;
  std::array<int32_t, 32> map{};
  std::iota(map.begin(), map.end(), 0);
  // The last two hash columns are outside the table. Token 0 is padding.
  CHECK(hasher.init(map.data(), map.size(), 32, 0, 3, 2, 0, {2}, {{31, 37, 17, 19}}));
  const auto* cfg = hasher.find_by_0based_layer(1);
  CHECK(cfg);
  const int32_t tokens[] = {7, 5, 0, 3, 8, 9, 11, 12};
  int32_t buckets[32];
  hasher.compute_hashes(*cfg, tokens, 8, 0, nullptr, 0, buckets);
  auto verify = [&](const EngramPrefetchedData& data) {
    CHECK(data.is_bf16 && data.bf16 && data.bf16_bytes == 32 * 192);
    CHECK(!data.fp8 && !data.fp8_bytes && !data.scale_bf16 && !data.scale_bytes);
    CHECK(data.num_tokens == 8 && data.num_cols == 4 && data.head_dim == 96);
    CHECK(data.live_mask_bytes == 32 && data.token_live_bytes == 8);
    const uint8_t zeros[192]{};
    for (int i = 0; i < 32; ++i) {
      const auto row = buckets[i];
      const bool live = row >= 0 && row < 64;
      CHECK(data.live_head_mask[i] == live && data.token_live[i / 4] == (tokens[i / 4] != 0));
      CHECK(std::memcmp(data.bf16 + i * 96, live ? f.table.data() + row * 192 : zeros, 192) == 0);
    }
  };

  for (int mode = 0; mode < 3; ++mode) {
    if (mode == 2 && !has_direct_io) {
      std::puts("[test_hy41_int4_loader] SKIP direct-only Engram mode (O_DIRECT unsupported on temp fs)");
      continue;
    }
    auto view = *v;
    if (mode != 0) view.weight_ptr = nullptr;
    if (mode != 1) view.fd = pal::kInvalidFileHandle;
    if (mode != 2) view.direct_fd = pal::kInvalidFileHandle;
    AsyncEngramPrefetcher pf;
    CHECK(pf.init(&hasher, {{1, &view, cfg}, {11, &view, cfg}}, mode == 1 ? 1 : 4));
    CHECK((pf.row_cache_entries() != 0) == (mode != 0));
    pf.warm_first_layer_scales_async();
    pf.pretouch_anchor_token(7, 0, nullptr, 0);
    pf.wait_all();
    EngramPrefetchedData data{};
    for (int pass = 0; pass < 2; ++pass) {
      pf.submit(tokens, 8, 0, nullptr, 0);
      bool immediate = false;
      CHECK(pf.wait_layer(1, data, nullptr, &immediate));
      CHECK(!data.io_error);
      verify(data);
      CHECK(pf.wait_layer(11, data));
      CHECK(!data.io_error);
      verify(data);
      pf.wait_all();
      // Remove every I/O source. The next fetch must complete entirely from cache.
      if (mode) {
        if (pass) CHECK(immediate);
        view.fd = view.direct_fd = pal::kInvalidFileHandle;
      }
    }
    CHECK(pf.gather_single_layer(1, tokens, 8, 0, nullptr, 0, nullptr, data));
    CHECK(!data.io_error);
    verify(data);
  }

  /* Verify genuine I/O failure on a valid BF16 bucket propagates as an error instead of silent padding. */
  {
    auto broken = *v;
    broken.weight_ptr = nullptr;
    broken.fd = pal::kInvalidFileHandle;
    broken.direct_fd = pal::kInvalidFileHandle;
    std::vector<uint16_t> out_bf16(32 * 96, 0);
    std::vector<uint8_t> lmask(32, 0), tlive(8, 0);
    CHECK(!EngramHasher::gather_bf16_rows_pread(broken, buckets, 8, 4, out_bf16.data(), lmask.data(), tlive.data()));
    AsyncEngramPrefetcher pf;
    CHECK(pf.init(&hasher, {{1, &broken, cfg}}, 1));
    pf.submit(tokens, 8, 0, nullptr, 0);
    EngramPrefetchedData data{};
    CHECK(pf.wait_layer(1, data));
    CHECK(data.io_error);
    pf.wait_all();
  }
}

}  // namespace

int main() {
  const auto dir = fs::temp_directory_path() / ("loom_hy41_" + std::to_string(pal::current_pid()));
  CHECK(fs::create_directory(dir));
  auto config = loom::runtime::current_tuning_config();
  config.engram_cache_mb = 1;
  loom::runtime::ScopedTuningConfig tuning(config);
  Fixture f(dir);
  for (bool tiered : {false, true}) {
    LoaderOptions opts{};
    opts.pin_for_cuda = false;
    opts.expert_ram_budget_bytes = tiered ? 1 : 0;
    SafetensorsLoader loader;
    CHECK(loader.load_directory(dir.string(), opts) == LOOM_OK);
    check_experts(f, loader, tiered);
    if (!tiered) check_engram(f, loader);
  }
  check_bf16_matrix();
  check_mlp_triplet_validation();
  check_variants(dir / "variants");
  fs::remove_all(dir);
  std::puts("Hy4.1 INT4 loader, Shuttle, cache and BF16 Engram passed");
}
