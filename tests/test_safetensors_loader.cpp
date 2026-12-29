#include "loader/safetensors_loader.hpp"
#include "memory/pal.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace loom::blocks;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                        \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #cond);        \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define EXPECT_EQ(a, b)                                                                          \
  do {                                                                                           \
    auto _va = (a);                                                                              \
    auto _vb = (b);                                                                              \
    if (!(_va == _vb)) {                                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s, %s)\n", __FILE__, __LINE__, #a, #b);     \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

struct RawTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

void write_safetensors_file(const fs::path& path,
                            const std::vector<RawTensorSpec>& tensors,
                            const std::string& extra_metadata = "\"format\":\"pt\"") {
  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  if (!extra_metadata.empty()) {
    hdr << "\"__metadata__\":{" << extra_metadata << "}";
    first = false;
  }

  uint64_t offset = 0;
  for (const auto& t : tensors) {
    if (!first) hdr << ",";
    first = false;
    uint64_t begin = offset;
    uint64_t end = begin + t.data.size();
    offset = end;

    hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) hdr << ",";
      hdr << t.shape[i];
    }
    hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
  }
  hdr << "}";

  std::string hdr_str = hdr.str();
  uint64_t hdr_len = hdr_str.size();

  std::ofstream out(path, std::ios::binary);
  uint8_t len_le[8];
  for (int i = 0; i < 8; ++i) len_le[i] = static_cast<uint8_t>((hdr_len >> (8 * i)) & 0xFFu);
  out.write(reinterpret_cast<const char*>(len_le), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    if (!t.data.empty()) {
      out.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
    }
  }
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
  std::vector<uint8_t> buf(n);
  for (size_t i = 0; i < n; ++i) {
    buf[i] = static_cast<uint8_t>((seed * 31u + i * 17u + (i >> 8)) & 0xFFu);
  }
  return buf;
}

std::vector<uint8_t> f32_bytes(float v) {
  std::vector<uint8_t> b(4);
  std::memcpy(b.data(), &v, 4);
  return b;
}

void append_expert_tensors(std::vector<RawTensorSpec>& shard_tensors,
                           std::vector<std::pair<std::string, std::string>>& weight_map,
                           const std::string& shard_name,
                           uint32_t layer_id,
                           uint32_t expert_id,
                           int64_t n_dim,
                           int64_t k_dim,
                           uint8_t seed_base) {
  const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
  /* Deliberately scatter scalars, scales, and weights across different offsets like real ModelOpt shards. */
  for (int p = 0; p < 3; ++p) {
    std::string prefix = "model.layers." + std::to_string(layer_id) + ".mlp.experts." +
                         std::to_string(expert_id) + "." + projs[p];
    float ws2 = 0.015625f * static_cast<float>(layer_id + expert_id + p + 1);
    float in_s = 0.03125f * static_cast<float>(layer_id + expert_id + p + 2);
    shard_tensors.push_back({prefix + ".weight_scale_2", "F32", {}, f32_bytes(ws2)});
    shard_tensors.push_back({prefix + ".input_scale", "F32", {}, f32_bytes(in_s)});
    weight_map.emplace_back(prefix + ".weight_scale_2", shard_name);
    weight_map.emplace_back(prefix + ".input_scale", shard_name);
  }
  for (int p = 0; p < 3; ++p) {
    std::string prefix = "model.layers." + std::to_string(layer_id) + ".mlp.experts." +
                         std::to_string(expert_id) + "." + projs[p];
    shard_tensors.push_back({prefix + ".weight_scale", "F8_E4M3", {n_dim, k_dim / 16},
                             make_pattern(static_cast<size_t>(n_dim * (k_dim / 16)),
                                          static_cast<uint8_t>(seed_base + p * 7 + 1))});
    weight_map.emplace_back(prefix + ".weight_scale", shard_name);
  }
  for (int p = 0; p < 3; ++p) {
    std::string prefix = "model.layers." + std::to_string(layer_id) + ".mlp.experts." +
                         std::to_string(expert_id) + "." + projs[p];
    shard_tensors.push_back({prefix + ".weight", "U8", {n_dim, k_dim / 2},
                             make_pattern(static_cast<size_t>(n_dim * (k_dim / 2)),
                                          static_cast<uint8_t>(seed_base + p * 13 + 3))});
    weight_map.emplace_back(prefix + ".weight", shard_name);
  }
}

void write_index_json(const fs::path& path,
                      const std::vector<std::pair<std::string, std::string>>& weight_map) {
  std::ofstream out(path);
  out << "{\n  \"metadata\": {\"total_parameters\": 123456, \"total_size\": 999999},\n  \"weight_map\": {\n";
  for (size_t i = 0; i < weight_map.size(); ++i) {
    out << "    \"" << weight_map[i].first << "\": \"" << weight_map[i].second << "\"";
    if (i + 1 < weight_map.size()) out << ",";
    out << "\n";
  }
  out << "  }\n}\n";
}

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& tag) {
    path = fs::temp_directory_path() / ("loom_st_test_" + tag + "_" + std::to_string(std::rand()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }
};

/* ==========================================================================
 * Test 1: Sharded Hy4-Flash-like checkpoint (Engram mmap + HugePage NVFP4
 *         packing + vision_tower/vit skip + expert-only shard release)
 * ========================================================================== */
void test_sharded_hy4_layout() {
  std::printf("[Test 1] Sharded Hy4-Flash layout (Engram mmap + 2MB HugePage packing + vision skip)...\n");
  TempDir tmp("sharded");
  std::vector<std::pair<std::string, std::string>> wm;

  /* Shard 1: Pure Engram shard (layer 1) */
  auto engram_w = make_pattern(4096ULL * 96ULL, 0xA1);
  auto engram_s = make_pattern(4096ULL * 2ULL, 0x5B);
  std::vector<RawTensorSpec> s1 = {
      {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "F8_E4M3", {4096, 96}, engram_w},
      {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv", "BF16", {4096}, engram_s},
  };
  write_safetensors_file(tmp.path / "model-00001-of-00004.safetensors", s1);
  for (const auto& t : s1) wm.emplace_back(t.name, "model-00001-of-00004.safetensors");

  /* Shard 2: Mixed non-expert + Hy4-Flash realistic [1536, 768] NVFP4 experts (L1 E0, L1 E1) + L2 E0 */
  auto attn_w = make_pattern(64ULL * 64ULL * 2ULL, 0x33);
  std::vector<RawTensorSpec> s2 = {
      {"model.embed_tokens.weight", "BF16", {64, 64}, attn_w},
      {"model.layers.0.self_attn.q_a_proj.weight", "BF16", {64, 64}, make_pattern(64 * 64 * 2, 0x44)},
  };
  wm.emplace_back("model.embed_tokens.weight", "model-00002-of-00004.safetensors");
  wm.emplace_back("model.layers.0.self_attn.q_a_proj.weight", "model-00002-of-00004.safetensors");
  append_expert_tensors(s2, wm, "model-00002-of-00004.safetensors", 1, 0, 1536, 1536, 10);
  append_expert_tensors(s2, wm, "model-00002-of-00004.safetensors", 1, 1, 1536, 1536, 40);
  append_expert_tensors(s2, wm, "model-00002-of-00004.safetensors", 2, 0, 128, 128, 70);
  write_safetensors_file(tmp.path / "model-00002-of-00004.safetensors", s2);

  /* Shard 3: Pure routed-expert shard (should be munmapped after packing!) */
  std::vector<RawTensorSpec> s3;
  append_expert_tensors(s3, wm, "model-00003-of-00004.safetensors", 1, 2, 256, 256, 99);
  write_safetensors_file(tmp.path / "model-00003-of-00004.safetensors", s3);

  /* Shard 4: Pure vision shard (NOT even created on disk to prove skipped shards are never opened!) */
  wm.emplace_back("vision_tower.vision_model.embeddings.patch_embedding.weight", "model-00004-of-00004.safetensors");
  wm.emplace_back("vit.layers.0.mlp.dense_h_to_4h.weight", "model-00004-of-00004.safetensors");
  wm.emplace_back("visual.merger.mlp.0.weight", "model-00004-of-00004.safetensors");

  write_index_json(tmp.path / "model.safetensors.index.json", wm);

  SafetensorsLoader loader;
  LoaderOptions opts{};
  opts.skip_vision = true;
  opts.pack_nvfp4_experts = true;
  opts.pin_for_cuda = true;
  opts.release_expert_only_shards = true;

  LoomStatus st = loader.load_directory(tmp.path.string(), opts);
  EXPECT_EQ(st, LOOM_OK);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "  Error: %s\n", loader.last_error().c_str());
    return;
  }

  const auto& ls = loader.stats();
  EXPECT_EQ(ls.skipped_vision_tensors, 3u);
  EXPECT_EQ(ls.total_shards_opened, 3u);
  EXPECT_EQ(ls.engram_shards_mmapped, 1u);
  EXPECT_EQ(ls.engram_bytes_mmapped, engram_w.size() + engram_s.size());
  EXPECT_EQ(ls.packed_experts_count, 4u);
  EXPECT_TRUE(loader.find_tensor("vision_tower.vision_model.embeddings.patch_embedding.weight") == nullptr);
  EXPECT_TRUE(loader.find_tensor("vit.layers.0.mlp.dense_h_to_4h.weight") == nullptr);
  EXPECT_TRUE(loader.find_tensor("visual.merger.mlp.0.weight") == nullptr);

  /* Verify zero-copy Engram mmap pointers, shard fds, file offsets & pread() bit-exact content. */
  const EngramShardView* eng = loader.find_engram_layer(1);
  EXPECT_TRUE(eng != nullptr);
  if (eng) {
    EXPECT_EQ(eng->num_rows, 4096);
    EXPECT_EQ(eng->embed_dim, 96);
    EXPECT_EQ(eng->weight_dtype, SafetensorDType::kF8_E4M3);
    EXPECT_EQ(eng->scale_inv_dtype, SafetensorDType::kBF16);
    EXPECT_EQ(eng->weight_ptr,
              loader.tensor_mmap_ptr("model.layers.1.engram_layer.multi_head_embedding.embedding.weight"));
    EXPECT_EQ(std::memcmp(eng->weight_ptr, engram_w.data(), engram_w.size()), 0);
    EXPECT_EQ(std::memcmp(eng->scale_inv_ptr, engram_s.data(), engram_s.size()), 0);

    EXPECT_TRUE(eng->fd >= 0);
    EXPECT_EQ(eng->scale_inv_fd, eng->fd);
    EXPECT_TRUE(eng->emb_file_offset > 0);
    EXPECT_TRUE(eng->scale_file_offset > 0);
    std::vector<uint8_t> pread_w(engram_w.size());
    std::vector<uint8_t> pread_s(engram_s.size());
    EXPECT_EQ(::pread(eng->fd, pread_w.data(), pread_w.size(), static_cast<off_t>(eng->emb_file_offset)),
              static_cast<ssize_t>(pread_w.size()));
    EXPECT_EQ(::pread(eng->scale_inv_fd, pread_s.data(), pread_s.size(), static_cast<off_t>(eng->scale_file_offset)),
              static_cast<ssize_t>(pread_s.size()));
    EXPECT_EQ(std::memcmp(pread_w.data(), engram_w.data(), engram_w.size()), 0);
    EXPECT_EQ(std::memcmp(pread_s.data(), engram_s.data(), engram_s.size()), 0);
  }

  /* Verify non-expert tensor zero-copy mmap. */
  const void* emb_ptr = loader.tensor_mmap_ptr("model.embed_tokens.weight");
  EXPECT_TRUE(emb_ptr != nullptr);
  if (emb_ptr) {
    EXPECT_EQ(std::memcmp(emb_ptr, attn_w.data(), attn_w.size()), 0);
  }

  /* Verify pure-expert shard 3 was released after packing. */
  EXPECT_TRUE(loader.tensor_mmap_ptr("model.layers.1.mlp.experts.2.gate_proj.weight") == nullptr);

  /* Verify 2MB HugePage slab packing & byte-for-byte integrity for L1 E0 (1536x1536). */
  EXPECT_TRUE(loader.expert_slab_base() != nullptr);
  EXPECT_EQ(ls.expert_slab_allocated_bytes % (2ULL * 1024 * 1024), 0u);
  const PackedExpertSlot* slot = loader.find_packed_expert(1, 0);
  EXPECT_TRUE(slot != nullptr);
  if (slot) {
    EXPECT_EQ(slot->slab_offset % 256ULL, 0u);
    EXPECT_TRUE(slot->gate_proj.present && slot->up_proj.present && slot->down_proj.present);
    EXPECT_EQ(slot->gate_proj.out_features, 1536);
    EXPECT_EQ(slot->gate_proj.in_features, 1536);
    EXPECT_EQ(slot->gate_proj.weight_bytes, 1536ULL * 768ULL);
    EXPECT_EQ(slot->gate_proj.scale_bytes, 1536ULL * 96ULL);
    EXPECT_EQ(slot->gate_proj.weight_offset % 256ULL, 0u);
    EXPECT_EQ(slot->gate_proj.scale_offset % 256ULL, 0u);

    auto exp_gate_w = make_pattern(1536ULL * 768ULL, static_cast<uint8_t>(10 + 0 * 13 + 3));
    auto exp_gate_s = make_pattern(1536ULL * 96ULL, static_cast<uint8_t>(10 + 0 * 7 + 1));
    auto exp_down_w = make_pattern(1536ULL * 768ULL, static_cast<uint8_t>(10 + 2 * 13 + 3));
    EXPECT_EQ(std::memcmp(loader.expert_slab_base() + slot->gate_proj.weight_offset,
                          exp_gate_w.data(), exp_gate_w.size()),
              0);
    EXPECT_EQ(std::memcmp(loader.expert_slab_base() + slot->gate_proj.scale_offset,
                          exp_gate_s.data(), exp_gate_s.size()),
              0);
    EXPECT_EQ(std::memcmp(loader.expert_slab_base() + slot->down_proj.weight_offset,
                          exp_down_w.data(), exp_down_w.size()),
              0);
    EXPECT_TRUE(std::fabs(slot->gate_proj.weight_scale_2 - (0.015625f * 2.0f)) < 1e-7f);
    EXPECT_TRUE(std::fabs(slot->gate_proj.input_scale - (0.03125f * 3.0f)) < 1e-7f);
  }

  /* Verify L1 E2 packed from released shard 3 still has exact bytes in HugePage slab. */
  const PackedExpertSlot* slot_e2 = loader.find_packed_expert(1, 2);
  EXPECT_TRUE(slot_e2 != nullptr);
  if (slot_e2) {
    auto exp_up_w = make_pattern(256ULL * 128ULL, static_cast<uint8_t>(99 + 1 * 13 + 3));
    EXPECT_EQ(std::memcmp(loader.expert_slab_base() + slot_e2->up_proj.weight_offset,
                          exp_up_w.data(), exp_up_w.size()),
              0);
  }

  std::printf("  OK: load=%.2f ms, slab=%.2f MiB (alloc=%.2f MiB), cuda_pinned=%d, AnonHugePages=%.1f MiB\n",
              ls.load_time_ms,
              static_cast<double>(ls.expert_slab_bytes) / (1024.0 * 1024.0),
              static_cast<double>(ls.expert_slab_allocated_bytes) / (1024.0 * 1024.0),
              ls.expert_slab_cuda_pinned ? 1 : 0,
              static_cast<double>(ls.anon_hugepages_bytes_after) / (1024.0 * 1024.0));

  /* Test 1b: max_layers_override = 2 skips layer 2 experts */
  LoaderOptions opts_trunc = opts;
  opts_trunc.max_layers_override = 2;
  SafetensorsLoader loader2;
  EXPECT_EQ(loader2.load_directory(tmp.path.string(), opts_trunc), LOOM_OK);
  EXPECT_EQ(loader2.stats().packed_experts_count, 3u);
  EXPECT_TRUE(loader2.find_packed_expert(2, 0) == nullptr);
  EXPECT_TRUE(loader2.find_packed_expert(1, 0) != nullptr);

  /* Test 1c: strict pinned_budget_bytes cap returns LOOM_ERR_OOM_HOST cleanly */
  LoaderOptions opts_oom = opts;
  opts_oom.pinned_budget_bytes = 1024;
  opts_oom.allow_partial_pinning = false;
  SafetensorsLoader loader_oom;
  EXPECT_EQ(loader_oom.load_directory(tmp.path.string(), opts_oom), LOOM_ERR_OOM_HOST);
  EXPECT_TRUE(!loader_oom.last_error().empty());

  /* Test 1c2: allow_partial_pinning caps pinned prefix cleanly instead of failing */
  LoaderOptions opts_partial = opts;
  opts_partial.pinned_budget_bytes = 2ULL * 1024 * 1024; /* 2 MiB out of 8 MiB slab */
  opts_partial.allow_partial_pinning = true;
  SafetensorsLoader loader_partial;
  EXPECT_EQ(loader_partial.load_directory(tmp.path.string(), opts_partial), LOOM_OK);
  EXPECT_EQ(loader_partial.stats().packed_experts_count, 4u);
  EXPECT_EQ(loader_partial.stats().expert_slab_allocated_bytes, 8ULL * 1024 * 1024);
  if (loader_partial.is_expert_slab_pinned()) {
    EXPECT_EQ(loader_partial.expert_slab_pinned_bytes(), 2ULL * 1024 * 1024);
    EXPECT_TRUE(!loader_partial.stats().expert_slab_fully_pinned);
    EXPECT_TRUE(loader_partial.is_slab_range_pinned(0, 1024));
    EXPECT_TRUE(!loader_partial.is_slab_range_pinned(2ULL * 1024 * 1024, 1024));
  }

  /* Test 1d: Move semantics preserve slab & pointers without double-free */
  const uint8_t* orig_base = loader.expert_slab_base();
  const uint64_t orig_pinned = loader.expert_slab_pinned_bytes();
  SafetensorsLoader moved(std::move(loader));
  EXPECT_EQ(moved.expert_slab_base(), orig_base);
  EXPECT_EQ(moved.expert_slab_pinned_bytes(), orig_pinned);
  EXPECT_TRUE(loader.expert_slab_base() == nullptr);
  EXPECT_EQ(loader.expert_slab_pinned_bytes(), 0u);
  EXPECT_TRUE(moved.find_packed_expert(1, 0) != nullptr);
}

/* ==========================================================================
 * Test 2: Single-file model.safetensors + escaped strings + 0-dim tensor
 * ========================================================================== */
void test_single_file_and_edge_tensors() {
  std::printf("[Test 2] Single-file model.safetensors + scalar + zero-dim + vision skip...\n");
  TempDir tmp("single");

  std::vector<RawTensorSpec> tensors = {
      {"model.norm.weight", "F32", {4}, make_pattern(16, 0x11)},
      {"model.scalar_eps", "F32", {}, f32_bytes(1e-5f)},
      {"model.empty_tensor", "BF16", {0, 16}, {}},
      {"vision_tower.unused", "F32", {2}, make_pattern(8, 0x22)},
  };
  write_safetensors_file(tmp.path / "model.safetensors", tensors, "\"note\":\"hello\\n\\\"world\\\"\\u0041\"");

  SafetensorsLoader loader;
  EXPECT_EQ(loader.load_directory(tmp.path.string()), LOOM_OK);
  EXPECT_EQ(loader.stats().active_tensors, 3u);
  EXPECT_EQ(loader.stats().skipped_vision_tensors, 1u);
  EXPECT_TRUE(loader.find_tensor("vision_tower.unused") == nullptr);
  EXPECT_TRUE(loader.find_tensor("model.scalar_eps") != nullptr);
  EXPECT_EQ(loader.find_tensor("model.scalar_eps")->nbytes, 4u);
  EXPECT_TRUE(loader.find_tensor("model.empty_tensor") != nullptr);
  EXPECT_EQ(loader.find_tensor("model.empty_tensor")->nbytes, 0u);
}

/* ==========================================================================
 * Test 3: Corrupt, truncated, adversarial, and boundary error paths
 * ========================================================================== */
void test_error_paths() {
  std::printf("[Test 3] Adversarial & corrupt input error paths...\n");

  /* 3a: Empty path / nonexistent dir */
  {
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(""), LOOM_ERR_INVALID_ARG);
    EXPECT_TRUE(!l.last_error().empty());
    EXPECT_EQ(l.load_directory("/nonexistent_loom_dir_xyz"), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3b: Truncated safetensors (<8 bytes) */
  {
    TempDir tmp("trunc");
    std::ofstream f(tmp.path / "model.safetensors", std::ios::binary);
    f.write("abc", 3);
    f.close();
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3c: Header length exceeds file size */
  {
    TempDir tmp("badhdrlen");
    std::ofstream f(tmp.path / "model.safetensors", std::ios::binary);
    uint64_t bogus = 999999;
    f.write(reinterpret_cast<const char*>(&bogus), 8);
    f.write("{}", 2);
    f.close();
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3d: Out-of-bounds data_offsets */
  {
    TempDir tmp("oob");
    std::string hdr = "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    uint64_t hlen = hdr.size();
    std::ofstream f(tmp.path / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write("1234", 4); /* Only 4 bytes instead of 16 */
    f.close();
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3e: Shape / nbytes mismatch */
  {
    TempDir tmp("mismatch");
    std::string hdr = "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}";
    uint64_t hlen = hdr.size();
    std::ofstream f(tmp.path / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    char zeros[16]{};
    f.write(zeros, 16);
    f.close();
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3f: Path traversal in model.safetensors.index.json */
  {
    TempDir tmp("traversal");
    write_index_json(tmp.path / "model.safetensors.index.json",
                     {{"model.norm.weight", "../escape.safetensors"}});
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_INVALID_ARG);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3g: Duplicate tensor key in index.json */
  {
    TempDir tmp("dup");
    write_index_json(tmp.path / "model.safetensors.index.json",
                     {{"model.a", "s1.safetensors"}, {"model.a", "s1.safetensors"}});
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3h: Incomplete NVFP4 expert (missing weight_scale) */
  {
    TempDir tmp("badexp");
    std::vector<RawTensorSpec> s = {
        {"model.layers.1.mlp.experts.0.gate_proj.weight", "U8", {16, 16}, make_pattern(256, 1)},
    };
    write_safetensors_file(tmp.path / "model.safetensors", s);
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3i: Orphaned expert scalar scale without weight/weight_scale must fail, not insert empty slot */
  {
    TempDir tmp("orphan_scale");
    std::vector<RawTensorSpec> s = {
        {"model.layers.1.mlp.experts.0.gate_proj.input_scale", "F32", {}, f32_bytes(0.125f)},
    };
    write_safetensors_file(tmp.path / "model.safetensors", s);
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3j: Unpaired UTF-16 low surrogate in JSON string must be rejected */
  {
    TempDir tmp("bad_surrogate");
    std::string hdr = "{\"bad\\uDC00name\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    uint64_t hlen = hdr.size();
    std::ofstream f(tmp.path / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    char zeros[4]{};
    f.write(zeros, 4);
    f.close();
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_ERR_IO);
    EXPECT_TRUE(!l.last_error().empty());
  }

  /* 3k: Multi-shard Engram (weight and scale_inv in different shards) counts both shards accurately */
  {
    TempDir tmp("split_engram");
    auto ew = make_pattern(64ULL * 16ULL, 0x3A);
    auto es = make_pattern(64ULL * 2ULL, 0x7C);
    write_safetensors_file(tmp.path / "s1.safetensors",
                           {{"model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
                             "F8_E4M3", {64, 16}, ew}});
    write_safetensors_file(tmp.path / "s2.safetensors",
                           {{"model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv",
                             "BF16", {64}, es}});
    write_index_json(tmp.path / "model.safetensors.index.json",
                     {{"model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "s1.safetensors"},
                      {"model.layers.1.engram_layer.multi_head_embedding.embedding.weight_scale_inv", "s2.safetensors"}});
    SafetensorsLoader l;
    EXPECT_EQ(l.load_directory(tmp.path.string()), LOOM_OK);
    EXPECT_EQ(l.stats().engram_shards_mmapped, 2u);
    const EngramShardView* v = l.find_engram_layer(1);
    EXPECT_TRUE(v != nullptr);
    if (v) {
      EXPECT_TRUE(v->shard_id != v->scale_inv_shard_id);
      EXPECT_TRUE(loom::pal::is_valid_file(v->fd));
      EXPECT_TRUE(loom::pal::is_valid_file(v->scale_inv_fd));
      EXPECT_TRUE(v->fd != v->scale_inv_fd);
      EXPECT_EQ(std::memcmp(v->weight_ptr, ew.data(), ew.size()), 0);
      EXPECT_EQ(std::memcmp(v->scale_inv_ptr, es.data(), es.size()), 0);
      std::vector<uint8_t> pw(ew.size()), ps(es.size());
      EXPECT_TRUE(loom::pal::pread_exact(v->fd, pw.data(), pw.size(), v->emb_file_offset));
      EXPECT_TRUE(loom::pal::pread_exact(v->scale_inv_fd, ps.data(), ps.size(), v->scale_file_offset));
      EXPECT_EQ(std::memcmp(pw.data(), ew.data(), ew.size()), 0);
      EXPECT_EQ(std::memcmp(ps.data(), es.data(), es.size()), 0);
    }
    const loom::pal::FileHandle saved_fd = v ? v->fd : loom::pal::kInvalidFileHandle;
    l.reset();
    if (loom::pal::is_valid_file(saved_fd)) {
      errno = 0;
      EXPECT_EQ(::fcntl(static_cast<int>(saved_fd), F_GETFD), -1);
      EXPECT_EQ(errno, EBADF);
    }
  }

  /* 3l: PAL alloc_hugepages_2mb guaranteed alignment + overflow guard */
  {
    EXPECT_TRUE(loom::pal::alloc_hugepages_2mb(0) == nullptr);
    EXPECT_TRUE(loom::pal::alloc_hugepages_2mb(std::numeric_limits<size_t>::max()) == nullptr);
    constexpr size_t k2MB = 2ULL * 1024 * 1024;
    std::vector<void*> huges;
    std::vector<void*> frags;
    for (int i = 0; i < 6; ++i) {
      void* f4k = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (f4k != MAP_FAILED) frags.push_back(f4k);
      void* hp = loom::pal::alloc_hugepages_2mb(k2MB);
      EXPECT_TRUE(hp != nullptr);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(hp) & (k2MB - 1), 0u);
      huges.push_back(hp);
    }
    for (void* hp : huges) loom::pal::free_hugepages_2mb(hp, k2MB);
    for (void* f4k : frags) ::munmap(f4k, 4096);
  }

  std::printf("  OK: all adversarial/error cases rejected cleanly.\n");
}

/* ==========================================================================
 * Test 4: Parallel 8-Thread pread() NVFP4 Packing Equivalence vs 1-Thread
 * ========================================================================== */
void test_parallel_nvfp4_packing() {
  std::printf("[Test 4] Parallel 8-thread pread() NVFP4 expert packing equivalence vs 1-thread...\n");
  TempDir tmp("parallel_pack");
  std::vector<std::pair<std::string, std::string>> wm;

  constexpr uint32_t kNumShards = 4;
  constexpr uint32_t kExpertsPerShard = 16;
  for (uint32_t s = 0; s < kNumShards; ++s) {
    std::string sname = "model-0000" + std::to_string(s + 1) + "-of-00004.safetensors";
    std::vector<RawTensorSpec> stensors;
    for (uint32_t e = 0; e < kExpertsPerShard; ++e) {
      const uint32_t layer_id = s / 2;
      const uint32_t expert_id = (s % 2) * kExpertsPerShard + e;
      append_expert_tensors(stensors, wm, sname, layer_id, expert_id, 256, 256,
                            static_cast<uint8_t>((s * 37 + e * 11) & 0xFFu));
    }
    write_safetensors_file(tmp.path / sname, stensors);
  }
  write_index_json(tmp.path / "model.safetensors.index.json", wm);

  LoaderOptions opts{};
  opts.skip_vision = true;
  opts.pack_nvfp4_experts = true;
  opts.pin_for_cuda = false;
  opts.release_expert_only_shards = true;

  ::setenv("LOOM_LOADER_THREADS", "1", 1);
  SafetensorsLoader loader_1t;
  EXPECT_EQ(loader_1t.load_directory(tmp.path.string(), opts), LOOM_OK);

  ::setenv("LOOM_LOADER_THREADS", "8", 1);
  SafetensorsLoader loader_8t;
  EXPECT_EQ(loader_8t.load_directory(tmp.path.string(), opts), LOOM_OK);
  ::unsetenv("LOOM_LOADER_THREADS");

  EXPECT_EQ(loader_1t.stats().packed_experts_count, static_cast<size_t>(kNumShards * kExpertsPerShard));
  EXPECT_EQ(loader_8t.stats().packed_experts_count, loader_1t.stats().packed_experts_count);
  EXPECT_EQ(loader_8t.expert_slab_bytes(), loader_1t.expert_slab_bytes());
  EXPECT_EQ(std::memcmp(loader_8t.expert_slab_base(), loader_1t.expert_slab_base(),
                        static_cast<size_t>(loader_1t.expert_slab_bytes())),
            0);

  for (uint32_t l = 0; l < 2; ++l) {
    for (uint32_t e = 0; e < 2 * kExpertsPerShard; ++e) {
      const PackedExpertSlot* a = loader_1t.find_packed_expert(l, e);
      const PackedExpertSlot* b = loader_8t.find_packed_expert(l, e);
      EXPECT_TRUE(a != nullptr && b != nullptr);
      if (a && b) {
        EXPECT_EQ(a->slab_offset, b->slab_offset);
        EXPECT_EQ(a->total_bytes, b->total_bytes);
        EXPECT_TRUE(std::fabs(a->gate_proj.weight_scale_2 - b->gate_proj.weight_scale_2) < 1e-7f);
        EXPECT_TRUE(std::fabs(a->gate_proj.input_scale - b->gate_proj.input_scale) < 1e-7f);
        EXPECT_TRUE(std::fabs(a->up_proj.weight_scale_2 - b->up_proj.weight_scale_2) < 1e-7f);
        EXPECT_TRUE(std::fabs(a->up_proj.input_scale - b->up_proj.input_scale) < 1e-7f);
        EXPECT_TRUE(std::fabs(a->down_proj.weight_scale_2 - b->down_proj.weight_scale_2) < 1e-7f);
        EXPECT_TRUE(std::fabs(a->down_proj.input_scale - b->down_proj.input_scale) < 1e-7f);
      }
    }
  }
  std::printf("  OK: 64 packed experts 100%% bit-identical (1-thread=%.2f ms, 8-thread=%.2f ms)\n",
              loader_1t.stats().load_time_ms, loader_8t.stats().load_time_ms);
}

void test_real_checkpoint(const std::string& dir, uint32_t max_layers, uint64_t pinned_budget_bytes,
                          bool allow_partial_pinning) {
  std::printf("[Test Real] Loading native HF dir=%s (max_layers=%u, budget=%.2f GiB, partial=%d)...\n",
              dir.c_str(), max_layers,
              static_cast<double>(pinned_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
              allow_partial_pinning ? 1 : 0);
  SafetensorsLoader loader;
  LoaderOptions opts{};
  opts.skip_vision = true;
  opts.pack_nvfp4_experts = true;
  opts.pin_for_cuda = true;
  opts.allow_partial_pinning = allow_partial_pinning;
  opts.pinned_budget_bytes = pinned_budget_bytes;
  opts.max_layers_override = max_layers;

  LoomStatus st = loader.load_directory(dir, opts);
  EXPECT_EQ(st, LOOM_OK);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "  Real load failed: %s\n", loader.last_error().c_str());
    return;
  }
  const auto& ls = loader.stats();
  std::printf("  REAL LOAD OK in %.1f ms:\n"
              "    total_index=%zu active=%zu skipped_vision=%zu skipped_layers=%zu\n"
              "    shards_opened=%zu engram_shards=%zu (%.2f GiB zero-copy mmap)\n"
              "    packed_experts=%zu slab=%.2f MiB (alloc=%.2f MiB) pinned=%.2f MiB (full=%d) AnonHugePages=%.1f MiB\n",
              ls.load_time_ms, ls.total_tensors_in_index, ls.active_tensors,
              ls.skipped_vision_tensors, ls.skipped_layer_tensors, ls.total_shards_opened,
              ls.engram_shards_mmapped,
              static_cast<double>(ls.engram_bytes_mmapped) / (1024.0 * 1024.0 * 1024.0),
              ls.packed_experts_count,
              static_cast<double>(ls.expert_slab_bytes) / (1024.0 * 1024.0),
              static_cast<double>(ls.expert_slab_allocated_bytes) / (1024.0 * 1024.0),
              static_cast<double>(ls.expert_slab_pinned_bytes) / (1024.0 * 1024.0),
              ls.expert_slab_fully_pinned ? 1 : 0,
              static_cast<double>(ls.anon_hugepages_bytes_after) / (1024.0 * 1024.0));
}

void test_dsv41_mxfp4_and_engram() {
  std::printf("[Test 5] DeepSeek-V4.1 MXFP4 experts + MXFP8 Engram + MTP + vision skipping\n");
  TempDir tmp("dsv41");
  std::vector<std::pair<std::string, std::string>> wm;

  /* Shard 1: embed + layers.0 MXFP4 expert 0 + mtp.0 MXFP4 expert 0 */
  std::vector<RawTensorSpec> s1;
  auto emb_data = make_pattern(64 * 128 * 2, 11);
  s1.push_back({"embed.weight", "BF16", {64, 128}, emb_data});
  wm.emplace_back("embed.weight", "model-00001-of-00003.safetensors");

  auto add_mxfp4_expert = [&](const std::string& pfx, uint8_t seed) {
    const int64_t H = 128, I = 64;
    const std::pair<const char*, std::pair<int64_t, int64_t>> projs[3] = {
        {"w1", {I, H}}, {"w3", {I, H}}, {"w2", {H, I}}};
    for (int p = 0; p < 3; ++p) {
      const int64_t out_n = projs[p].second.first;
      const int64_t in_k = projs[p].second.second;
      auto w = make_pattern(static_cast<size_t>(out_n * (in_k / 2)), static_cast<uint8_t>(seed + p * 7));
      auto s = make_pattern(static_cast<size_t>(out_n * (in_k / 32)), static_cast<uint8_t>(seed + p * 11 + 120));
      std::string wn = pfx + "." + projs[p].first + ".weight";
      std::string sn = pfx + "." + projs[p].first + ".scale";
      s1.push_back({wn, "I8", {out_n, in_k / 2}, w});
      s1.push_back({sn, "F8_E8M0", {out_n, in_k / 32}, s});
      wm.emplace_back(wn, "model-00001-of-00003.safetensors");
      wm.emplace_back(sn, "model-00001-of-00003.safetensors");
    }
  };
  add_mxfp4_expert("layers.0.ffn.experts.0", 21);
  add_mxfp4_expert("mtp.0.ffn.experts.0", 51);
  write_safetensors_file(tmp.path / "model-00001-of-00003.safetensors", s1);

  /* Shard 2: layers.1 MXFP8 Engram (F8_E4M3 [1024, 256] + F8_E8M0 [1024, 8]) */
  std::vector<RawTensorSpec> s2;
  auto eng_w = make_pattern(1024 * 256, 77);
  auto eng_s = make_pattern(1024 * 8, 127);
  s2.push_back({"layers.1.engram.embed.weight", "F8_E4M3", {1024, 256}, eng_w});
  s2.push_back({"layers.1.engram.embed.scale", "F8_E8M0", {1024, 8}, eng_s});
  wm.emplace_back("layers.1.engram.embed.weight", "model-00002-of-00003.safetensors");
  wm.emplace_back("layers.1.engram.embed.scale", "model-00002-of-00003.safetensors");
  write_safetensors_file(tmp.path / "model-00002-of-00003.safetensors", s2);

  /* Shard 3: pure vision/aligner shard (not created on disk -> must never be opened!) */
  wm.emplace_back("vision.blocks.0.attn.wo.weight", "model-00003-of-00003.safetensors");
  wm.emplace_back("aligner.w1.weight", "model-00003-of-00003.safetensors");
  wm.emplace_back("image_start", "model-00003-of-00003.safetensors");

  write_index_json(tmp.path / "model.safetensors.index.json", wm);

  SafetensorsLoader loader;
  LoaderOptions opts{};
  opts.skip_vision = true;
  opts.mtp_expert_layer_base = 40;
  LoomStatus st = loader.load_directory(tmp.path.string(), opts);
  EXPECT_EQ(st, LOOM_OK);
  if (st != LOOM_OK) {
    std::fprintf(stderr, "  DSV4.1 loader error: %s\n", loader.last_error().c_str());
    return;
  }
  EXPECT_EQ(loader.stats().skipped_vision_tensors, 3u);
  EXPECT_EQ(loader.stats().total_shards_opened, 2u);
  EXPECT_EQ(loader.stats().packed_experts_count, 2u);
  EXPECT_EQ(static_cast<int>(loader.stats().expert_quant_format), static_cast<int>(ExpertQuantFormat::kMxfp4));

  const PackedExpertSlot* e0 = loader.find_packed_expert(0, 0);
  const PackedExpertSlot* mtp0 = loader.find_packed_expert(40, 0);
  EXPECT_TRUE(e0 != nullptr && mtp0 != nullptr);
  if (e0) {
    EXPECT_EQ(static_cast<int>(e0->quant_format), static_cast<int>(ExpertQuantFormat::kMxfp4));
    EXPECT_EQ(e0->gate_proj.out_features, 64);
    EXPECT_EQ(e0->gate_proj.in_features, 128);
    EXPECT_EQ(e0->gate_proj.scale_bytes, 64ULL * 4ULL);
    EXPECT_EQ(e0->down_proj.out_features, 128);
    EXPECT_EQ(e0->down_proj.in_features, 64);
    EXPECT_EQ(e0->down_proj.scale_bytes, 128ULL * 2ULL);
  }
  const EngramShardView* eng = loader.find_engram_layer(1);
  EXPECT_TRUE(eng != nullptr);
  if (eng) {
    EXPECT_EQ(eng->num_rows, 1024);
    EXPECT_EQ(eng->embed_dim, 256);
    EXPECT_EQ(eng->scale_inv_cols, 8);
    EXPECT_EQ(eng->weight_dtype, SafetensorDType::kF8_E4M3);
    EXPECT_EQ(eng->scale_inv_dtype, SafetensorDType::kF8_E8M0);
  }
  std::printf("  OK: DSV4.1 MXFP4 + MXFP8 Engram + MTP + vision skip verified!\n");
}

void test_directory_has_tensor_prefix() {
  std::printf("[Test 6] SafetensorsLoader::directory_has_tensor_prefix (index, single, corrupt)...\n");
  TempDir base("loom_test_prefix_probe");
  const auto dummy = make_pattern(4, 1);

  /* 1. Sharded index.json with and without model.visual.* */
  const auto idx_vis = base.path / "idx_vis";
  const auto idx_text = base.path / "idx_text";
  std::filesystem::create_directories(idx_vis);
  std::filesystem::create_directories(idx_text);
  write_index_json(idx_vis / "model.safetensors.index.json",
                   {{"model.language_model.embed_tokens.weight", "a.safetensors"},
                    {"model.visual.patch_embed.proj.weight", "b.safetensors"}});
  write_index_json(idx_text / "model.safetensors.index.json",
                   {{"model.language_model.embed_tokens.weight", "a.safetensors"}});

  bool found = false;
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(idx_vis.string(), "model.visual.", found), LOOM_OK);
  EXPECT_TRUE(found);
  found = true;
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(idx_text.string(), "model.visual.", found), LOOM_OK);
  EXPECT_TRUE(!found);

  /* 2. Single model.safetensors with and without model.visual.* */
  const auto st_vis = base.path / "st_vis";
  const auto st_text = base.path / "st_text";
  std::filesystem::create_directories(st_vis);
  std::filesystem::create_directories(st_text);
  write_safetensors_file(st_vis / "model.safetensors",
                         {{"model.visual.patch_embed.proj.weight", "BF16", {2}, dummy}});
  write_safetensors_file(st_text / "model.safetensors",
                         {{"model.language_model.embed_tokens.weight", "BF16", {2}, dummy}});

  found = false;
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(st_vis.string(), "model.visual.", found), LOOM_OK);
  EXPECT_TRUE(found);
  found = true;
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(st_text.string(), "model.visual.", found), LOOM_OK);
  EXPECT_TRUE(!found);

  /* 3. Error paths: missing dir, empty prefix, corrupt index JSON, missing weight_map, corrupt header */
  EXPECT_TRUE(SafetensorsLoader::directory_has_tensor_prefix((base.path / "missing").string(), "model.visual.", found) !=
              LOOM_OK);
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(idx_vis.string(), "", found), LOOM_ERR_INVALID_ARG);

  const auto bad_idx = base.path / "bad_idx";
  const auto no_wm = base.path / "no_wm";
  const auto bad_st = base.path / "bad_st";
  std::filesystem::create_directories(bad_idx);
  std::filesystem::create_directories(no_wm);
  std::filesystem::create_directories(bad_st);
  {
    std::ofstream f(bad_idx / "model.safetensors.index.json", std::ios::binary);
    f << "{not valid json";
  }
  {
    std::ofstream f(no_wm / "model.safetensors.index.json", std::ios::binary);
    f << R"({"metadata":{"total_size":0}})";
  }
  {
    std::ofstream f(bad_st / "model.safetensors", std::ios::binary);
    const uint64_t bogus_len = 999999ULL;
    f.write(reinterpret_cast<const char*>(&bogus_len), sizeof(bogus_len));
    f << "{}";
  }
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(bad_idx.string(), "model.visual.", found), LOOM_ERR_IO);
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(no_wm.string(), "model.visual.", found), LOOM_ERR_IO);
  EXPECT_EQ(SafetensorsLoader::directory_has_tensor_prefix(bad_st.string(), "model.visual.", found), LOOM_ERR_IO);
  std::printf("  OK: directory_has_tensor_prefix verified across valid & error layouts!\n");
}

}  // namespace

int main(int argc, char** argv) {
  test_sharded_hy4_layout();
  test_single_file_and_edge_tensors();
  test_error_paths();
  test_parallel_nvfp4_packing();
  test_dsv41_mxfp4_and_engram();
  test_directory_has_tensor_prefix();

  std::string real_dir;
  uint32_t max_layers = 2;
  uint64_t pinned_budget_bytes = 0;
  bool allow_partial_pinning = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--real-dir") == 0 && i + 1 < argc) {
      real_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
      max_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (std::strcmp(argv[i], "--pinned-budget-gib") == 0 && i + 1 < argc) {
      pinned_budget_bytes = static_cast<uint64_t>(std::stoull(argv[++i])) * 1024ULL * 1024ULL * 1024ULL;
    } else if (std::strcmp(argv[i], "--strict-budget") == 0) {
      allow_partial_pinning = false;
    }
  }
  if (!real_dir.empty()) {
    test_real_checkpoint(real_dir, max_layers, pinned_budget_bytes, allow_partial_pinning);
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "=== test_safetensors_loader FAILED (%d failures) ===\n", g_failures);
    return 1;
  }
  std::printf("=== test_safetensors_loader PASSED ===\n");
  return 0;
}
