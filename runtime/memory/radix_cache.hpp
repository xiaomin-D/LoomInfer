#ifndef LOOM_KV_PREFIX_CACHE_HPP
#define LOOM_KV_PREFIX_CACHE_HPP

#include "loom.h"
#include "loom_device_ops.h"
#include "loom_ext_hy4.h"
#include "memory/pal.hpp"
#include "runtime/checksum.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom::blocks {

/*
 * Production Block-Hashed Radix Prefix KV Cache (Host-Memory Backed, 0 VRAM Overhead!).
 *
 * Key architecture properties:
 *  1. Block granularity = 16 tokens (`kBlockTokens`, exact multiple of CompressedIndexer R=4 ->
 *     ZERO partial group-key tail splitting and 100% 0-ULP bit-exact restore!).
 *  2. Exact SplitMix64 chained rolling block hash matching `loom_tokenizer::compute_prefix_block_hashes`.
 *  3. Each cached block stores:
 *       - 16 exact `int32_t` token IDs (for Engram N-gram lookback restoration + collision safety)
 *       - 30x SWA KV slices (`[16, kv_rank]` + `[16, rope]` BF16)
 *       - 12x DSA Authoritative KV slices (`[16, kv_rank]` + `[16, rope]` BF16)
 *       - 12x DSA Compressed Indexer group keys (`[4, 128]` BF16)
 *  4. Strict leaf-first LRU eviction under configurable host budget (`LOOM_PREFIX_CACHE_GIB`, default 4 GiB
 *     = ~87,000 cached tokens on 42L Hy4-Flash with 0 bytes of VRAM overhead!).
 */
class KvPrefixCache {
 public:
  static constexpr uint32_t kBlockTokens = LOOM_PREFIX_BLOCK_TOKENS;
  static_assert(kBlockTokens == 16u, "Radix KV cache block granularity must remain 16 tokens");
  static constexpr uint32_t kIdxDim = 128u;
  static constexpr uint64_t kHashInit = 0x9e3779b97f4a7c15ULL;

  ~KvPrefixCache() { reset(); }

  struct Block {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint32_t depth = 0;
    uint32_t children_count = 0;
    uint64_t last_access_tick = 0;
    int32_t tokens[kBlockTokens]{};
    std::vector<uint8_t> payload;
    bool in_l2 = true;     /* false when payload was spilled to L3 NVMe (metadata stays in Radix tree) */
    int64_t l3_slot = -1;  /* >=0 when persisted in Shuttle L3 NVMe store */
    uint32_t payload_crc32 = 0;
  };

  struct Layout {
    bool lowbit_mode = false;
    uint32_t num_swa = 0;
    uint32_t num_dsa = 0;
    uint32_t kv_rank = 512;
    uint32_t rope_dim = 64;
    uint32_t compress_ratio = 4;
    size_t swa_row_bytes = 0;       /* lowbit_mode: 608 B OCP MXFP8 */
    size_t dsa_row_bytes = 0;       /* lowbit_mode: 608 B OCP MXFP8 (strictly >= FP8) */
    size_t swa_kvc_blk_bytes = 0;   /* legacy BF16 kvc; lowbit_mode: swa MXFP8 blk bytes */
    size_t swa_kpe_blk_bytes = 0;   /* legacy BF16 kpe; lowbit_mode: 0 */
    size_t dsa_kvc_blk_bytes = 0;   /* legacy BF16 kvc; lowbit_mode: dsa MXFP8 blk bytes */
    size_t dsa_kpe_blk_bytes = 0;   /* legacy BF16 kpe; lowbit_mode: 0 */
    size_t dsa_gk_blk_bytes = 0;    /* legacy BF16 gk;  lowbit_mode: gk FP4 data blk bytes */
    size_t dsa_gk_ue_blk_bytes = 0; /* lowbit_mode: gk UE8M0 scale blk bytes */
    size_t off_swa_kvc = 0;
    size_t off_swa_kpe = 0;
    size_t off_dsa_kvc = 0;
    size_t off_dsa_kpe = 0;
    size_t off_dsa_gk = 0;
    size_t off_dsa_gk_ue = 0;
    size_t total_payload_bytes = 0;

    const uint8_t* swa_kvc_ptr(const Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kvc + static_cast<size_t>(swa_idx) * swa_kvc_blk_bytes;
    }
    const uint8_t* swa_kpe_ptr(const Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kpe + static_cast<size_t>(swa_idx) * swa_kpe_blk_bytes;
    }
    const uint8_t* dsa_kvc_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kvc + static_cast<size_t>(dsa_idx) * dsa_kvc_blk_bytes;
    }
    const uint8_t* dsa_kpe_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kpe + static_cast<size_t>(dsa_idx) * dsa_kpe_blk_bytes;
    }
    const uint8_t* dsa_gk_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk + static_cast<size_t>(dsa_idx) * dsa_gk_blk_bytes;
    }
    const uint8_t* swa_mxfp8_ptr(const Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kvc + static_cast<size_t>(swa_idx) * swa_kvc_blk_bytes;
    }
    const uint8_t* dsa_mxfp8_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kvc + static_cast<size_t>(dsa_idx) * dsa_kvc_blk_bytes;
    }
    const uint8_t* dsa_gk_fp4_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk + static_cast<size_t>(dsa_idx) * dsa_gk_blk_bytes;
    }
    const uint8_t* dsa_gk_ue_ptr(const Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk_ue + static_cast<size_t>(dsa_idx) * dsa_gk_ue_blk_bytes;
    }
    uint8_t* swa_kvc_mut(Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kvc + static_cast<size_t>(swa_idx) * swa_kvc_blk_bytes;
    }
    uint8_t* swa_kpe_mut(Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kpe + static_cast<size_t>(swa_idx) * swa_kpe_blk_bytes;
    }
    uint8_t* dsa_kvc_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kvc + static_cast<size_t>(dsa_idx) * dsa_kvc_blk_bytes;
    }
    uint8_t* dsa_kpe_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kpe + static_cast<size_t>(dsa_idx) * dsa_kpe_blk_bytes;
    }
    uint8_t* dsa_gk_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk + static_cast<size_t>(dsa_idx) * dsa_gk_blk_bytes;
    }
    uint8_t* swa_mxfp8_mut(Block& b, uint32_t swa_idx) const {
      return b.payload.data() + off_swa_kvc + static_cast<size_t>(swa_idx) * swa_kvc_blk_bytes;
    }
    uint8_t* dsa_mxfp8_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_kvc + static_cast<size_t>(dsa_idx) * dsa_kvc_blk_bytes;
    }
    uint8_t* dsa_gk_fp4_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk + static_cast<size_t>(dsa_idx) * dsa_gk_blk_bytes;
    }
    uint8_t* dsa_gk_ue_mut(Block& b, uint32_t dsa_idx) const {
      return b.payload.data() + off_dsa_gk_ue + static_cast<size_t>(dsa_idx) * dsa_gk_ue_blk_bytes;
    }
  };

  static inline uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  static uint64_t compute_single_block_hash(uint64_t parent_hash,
                                            uint32_t depth,
                                            const int32_t tokens[kBlockTokens]) {
    uint64_t state = (depth == 0u) ? kHashInit : parent_hash;
    for (uint32_t i = 0; i < kBlockTokens; ++i) {
      state = mix64(state ^ static_cast<uint64_t>(static_cast<int64_t>(tokens[i])));
    }
    return state;
  }

  /* Exact bit-for-bit match with Rust `loom_tokenizer::compute_prefix_block_hashes(tokens, 16)`. */
  static std::vector<uint64_t> compute_block_hashes(const int32_t* tokens, size_t n_tokens) {
    std::vector<uint64_t> out;
    if (!tokens || n_tokens < kBlockTokens) return out;
    const size_t n_blocks = n_tokens / kBlockTokens;
    out.reserve(n_blocks);
    uint64_t state = kHashInit;
    for (size_t b = 0; b < n_blocks; ++b) {
      const int32_t* blk = tokens + b * kBlockTokens;
      for (uint32_t i = 0; i < kBlockTokens; ++i) {
        state = mix64(state ^ static_cast<uint64_t>(static_cast<int64_t>(blk[i])));
      }
      out.push_back(state);
    }
    return out;
  }

  void init(uint32_t num_swa,
            uint32_t num_dsa,
            uint32_t kv_rank,
            uint32_t rope_dim,
            uint32_t compress_ratio,
            uint64_t budget_bytes,
            bool lowbit_mode = false) {
    reset();
    layout_ = Layout{};
    layout_.lowbit_mode = lowbit_mode;
    layout_.num_swa = num_swa;
    layout_.num_dsa = num_dsa;
    layout_.kv_rank = kv_rank;
    layout_.rope_dim = rope_dim;
    layout_.compress_ratio = (compress_ratio > 0 && (kBlockTokens % compress_ratio) == 0) ? compress_ratio : 4u;

    const uint32_t groups_per_blk = kBlockTokens / layout_.compress_ratio;
    if (lowbit_mode) {
      layout_.swa_row_bytes = loom_mxfp8_kv_row_bytes(static_cast<int32_t>(kv_rank), static_cast<int32_t>(rope_dim));
      layout_.dsa_row_bytes = loom_mxfp8_kv_row_bytes(static_cast<int32_t>(kv_rank), static_cast<int32_t>(rope_dim));
      layout_.swa_kvc_blk_bytes = static_cast<size_t>(kBlockTokens) * layout_.swa_row_bytes;
      layout_.swa_kpe_blk_bytes = 0;
      layout_.dsa_kvc_blk_bytes = static_cast<size_t>(kBlockTokens) * layout_.dsa_row_bytes;
      layout_.dsa_kpe_blk_bytes = 0;
      layout_.dsa_gk_blk_bytes = static_cast<size_t>(groups_per_blk) * LOOM_IDX_MXFP4_DATA_BYTES;
      layout_.dsa_gk_ue_blk_bytes = static_cast<size_t>(groups_per_blk) * LOOM_IDX_MXFP4_SCALE_BYTES;
    } else {
      layout_.swa_row_bytes = static_cast<size_t>(kv_rank + rope_dim) * 2ULL;
      layout_.dsa_row_bytes = static_cast<size_t>(kv_rank + rope_dim) * 2ULL;
      layout_.swa_kvc_blk_bytes = static_cast<size_t>(kBlockTokens) * kv_rank * 2ULL;
      layout_.swa_kpe_blk_bytes = static_cast<size_t>(kBlockTokens) * rope_dim * 2ULL;
      layout_.dsa_kvc_blk_bytes = static_cast<size_t>(kBlockTokens) * kv_rank * 2ULL;
      layout_.dsa_kpe_blk_bytes = static_cast<size_t>(kBlockTokens) * rope_dim * 2ULL;
      layout_.dsa_gk_blk_bytes = static_cast<size_t>(groups_per_blk) * kIdxDim * 2ULL;
      layout_.dsa_gk_ue_blk_bytes = 0;
    }

    size_t off = 0;
    layout_.off_swa_kvc   = off; off += static_cast<size_t>(num_swa) * layout_.swa_kvc_blk_bytes;
    layout_.off_swa_kpe   = off; off += static_cast<size_t>(num_swa) * layout_.swa_kpe_blk_bytes;
    layout_.off_dsa_kvc   = off; off += static_cast<size_t>(num_dsa) * layout_.dsa_kvc_blk_bytes;
    layout_.off_dsa_kpe   = off; off += static_cast<size_t>(num_dsa) * layout_.dsa_kpe_blk_bytes;
    layout_.off_dsa_gk    = off; off += static_cast<size_t>(num_dsa) * layout_.dsa_gk_blk_bytes;
    layout_.off_dsa_gk_ue = off; off += static_cast<size_t>(num_dsa) * layout_.dsa_gk_ue_blk_bytes;
    layout_.total_payload_bytes = off;

    budget_bytes_ = budget_bytes;
    initialized_ = (budget_bytes_ > 0 && layout_.total_payload_bytes > 0);
  }

  void reset() {
    close_l3();
    nodes_.clear();
    l3_slot_to_hash_.clear();
    l3_free_slots_.clear();
    used_bytes_ = 0;
    access_tick_ = 0;
    total_hits_ = 0;
    total_misses_ = 0;
    total_tokens_saved_ = 0;
    l3_spills_ = 0;
    l3_restores_ = 0;
    l3_persisted_blocks_ = 0;
    restoring_hash_ = 0;
    initialized_ = false;
  }

  /*
   * Enable Shuttle L3 NVMe persistent backing for Radix Prefix blocks.
   * Cold evicted blocks keep their 128B Radix index in RAM while spilling payloads to NVMe,
   * AND cached prefixes survive full engine restarts with layout-fingerprint + CRC32 validation!
   */
  bool enable_l3_persistence(const std::string& l3_dir,
                             uint64_t l3_budget_bytes,
                             uint64_t model_tag = 0) {
    if (!initialized_ || l3_dir.empty() || l3_budget_bytes == 0 || layout_.total_payload_bytes == 0) {
      return false;
    }
    close_l3();

    std::error_code ec;
    const bool dir_existed = std::filesystem::exists(l3_dir, ec);
    ec.clear();
    std::filesystem::create_directories(l3_dir, ec);
    if (ec) return false;
    if (!dir_existed) {
      pal::set_dir_mode_private(l3_dir);
    }
    l3_path_ = l3_dir + "/shuttle_prefix_l3.bin";
    {
      const std::string legacy_path = l3_dir + "/horizon_prefix_l3.bin";
      std::error_code f_ec;
      if (!std::filesystem::exists(l3_path_, f_ec) &&
          std::filesystem::exists(legacy_path, f_ec)) {
        std::fprintf(stderr,
                     "[Loom][RadixCache] DEPRECATED: opening legacy v0.1.0 L3 cache '%s' "
                     "(new caches use '%s'); rename it to silence this warning.\n",
                     legacy_path.c_str(), l3_path_.c_str());
        l3_path_ = legacy_path;
      }
    }

    l3_record_stride_ = (sizeof(L3SlotHeader) + layout_.total_payload_bytes + 4095ULL) & ~4095ULL;
    l3_capacity_slots_ = l3_budget_bytes / l3_record_stride_;
    if (l3_capacity_slots_ == 0) return false;

    l3_fingerprint_ = compute_layout_fingerprint(model_tag);
    l3_fd_ = pal::open_readwrite(l3_path_, /*truncate=*/false);
    if (!pal::is_valid_file(l3_fd_)) return false;

    l3_bounce_cap_ = std::max<size_t>(l3_record_stride_, 64ULL * 1024);
    l3_bounce_ = pal::alloc_aligned_4k(l3_bounce_cap_);

    L3FileHeader fhdr{};
    bool valid_existing = false;
    const int64_t existing_sz = pal::file_size_bytes(l3_fd_);
    if (existing_sz >= static_cast<int64_t>(kL3HeaderBytes) &&
        pread_fd(l3_fd_, &fhdr, sizeof(fhdr), 0) &&
        fhdr.magic == kL3FileMagic && fhdr.version == kL3FileVersion &&
        fhdr.layout_fingerprint == l3_fingerprint_ &&
        fhdr.payload_bytes == layout_.total_payload_bytes &&
        fhdr.record_stride == l3_record_stride_ &&
        fhdr.capacity_slots > 0) {
      L3FileHeader fhdr_check = fhdr;
      fhdr_check.header_crc32 = 0u;
      if (loom::runtime::crc32_bytes(&fhdr_check, sizeof(fhdr_check)) == fhdr.header_crc32) {
        valid_existing = true;
        l3_capacity_slots_ = std::min(l3_capacity_slots_, fhdr.capacity_slots);
      }
    }

    l3_slot_to_hash_.assign(static_cast<size_t>(l3_capacity_slots_), 0ULL);
    l3_free_slots_.clear();

    if (valid_existing) {
      /* Scan existing slot headers and rebuild L3-resident Radix index (0 bytes of L2 RAM until hit!). */
      struct DiskRec {
        int64_t slot = -1;
        L3SlotHeader hdr{};
      };
      std::vector<DiskRec> found;
      for (uint64_t s = 0; s < l3_capacity_slots_; ++s) {
        L3SlotHeader sh{};
        const uint64_t off = kL3HeaderBytes + s * l3_record_stride_;
        if (pread_fd(l3_fd_, &sh, sizeof(sh), off) && sh.magic == kL3SlotMagic && sh.hash != 0) {
          found.push_back({static_cast<int64_t>(s), sh});
        } else {
          l3_free_slots_.push_back(static_cast<int64_t>(s));
        }
      }
      /* Insert sorted by ascending depth so rooted parent-child links are always valid. */
      std::sort(found.begin(), found.end(), [](const DiskRec& a, const DiskRec& b) {
        if (a.hdr.depth != b.hdr.depth) return a.hdr.depth < b.hdr.depth;
        return a.hdr.last_access_tick > b.hdr.last_access_tick;
      });
      uint64_t restored = 0;
      for (const auto& dr : found) {
        if (nodes_.find(dr.hdr.hash) != nodes_.end()) {
          l3_free_slots_.push_back(dr.slot);
          continue;
        }
        if (dr.hdr.depth == 0u) {
          if (dr.hdr.parent_hash != 0ULL) {
            l3_free_slots_.push_back(dr.slot);
            continue;
          }
        }
        if (compute_single_block_hash(dr.hdr.parent_hash, dr.hdr.depth, dr.hdr.tokens) != dr.hdr.hash) {
          l3_free_slots_.push_back(dr.slot);
          continue;
        }
        if (dr.hdr.depth > 0) {
          auto pit = nodes_.find(dr.hdr.parent_hash);
          if (pit == nodes_.end() || pit->second->depth + 1 != dr.hdr.depth) {
            l3_free_slots_.push_back(dr.slot);
            continue;
          }
          ++pit->second->children_count;
        }
        auto blk = std::make_unique<Block>();
        blk->hash = dr.hdr.hash;
        blk->parent_hash = dr.hdr.parent_hash;
        blk->depth = dr.hdr.depth;
        blk->last_access_tick = dr.hdr.last_access_tick;
        std::memcpy(blk->tokens, dr.hdr.tokens, sizeof(blk->tokens));
        blk->in_l2 = false;
        blk->l3_slot = dr.slot;
        blk->payload_crc32 = dr.hdr.payload_crc32;
        if (blk->last_access_tick > access_tick_) access_tick_ = blk->last_access_tick;
        l3_slot_to_hash_[static_cast<size_t>(dr.slot)] = blk->hash;
        nodes_.emplace(blk->hash, std::move(blk));
        ++restored;
      }
      l3_persisted_blocks_ = restored;
      if (restored > 0) {
        std::fprintf(stderr,
                     "[Loom][Shuttle][L3Prefix] Restored %llu persistent Radix blocks (%llu tokens) from %s\n",
                     static_cast<unsigned long long>(restored),
                     static_cast<unsigned long long>(restored * kBlockTokens),
                     l3_path_.c_str());
      }
    } else {
      if (!pal::truncate_file(l3_fd_, 0)) {
        close_l3();
        return false;
      }
      fhdr = L3FileHeader{};
      fhdr.magic = kL3FileMagic;
      fhdr.version = kL3FileVersion;
      fhdr.header_crc32 = 0u;
      fhdr.layout_fingerprint = l3_fingerprint_;
      fhdr.payload_bytes = layout_.total_payload_bytes;
      fhdr.record_stride = l3_record_stride_;
      fhdr.capacity_slots = l3_capacity_slots_;
      fhdr.header_crc32 = loom::runtime::crc32_bytes(&fhdr, sizeof(fhdr));
      std::vector<uint8_t> hdr_page(kL3HeaderBytes, 0u);
      std::memcpy(hdr_page.data(), &fhdr, sizeof(fhdr));
      if (!pwrite_fd(l3_fd_, hdr_page.data(), hdr_page.size(), 0)) {
        close_l3();
        return false;
      }
      pal::sync_fd(l3_fd_);
      l3_free_slots_.reserve(static_cast<size_t>(std::min<uint64_t>(l3_capacity_slots_, 65536ULL)));
      for (int64_t s = static_cast<int64_t>(l3_capacity_slots_) - 1; s >= 0; --s) {
        l3_free_slots_.push_back(s);
      }
    }

    l3_direct_fd_ = pal::open_readonly_direct(l3_path_);
    l3_enabled_ = true;
    return true;
  }

  void flush_l3() {
    if (l3_enabled_ && pal::is_valid_file(l3_fd_)) {
      pal::sync_file(l3_fd_);
    }
  }

  bool l3_enabled() const { return l3_enabled_; }
  uint64_t l3_spills() const { return l3_spills_; }
  uint64_t l3_restores() const { return l3_restores_; }
  uint64_t l3_persisted_blocks() const { return l3_persisted_blocks_; }

  bool initialized() const { return initialized_; }
  const Layout& layout() const { return layout_; }
  uint64_t used_bytes() const { return used_bytes_; }
  uint64_t budget_bytes() const { return budget_bytes_; }
  size_t num_blocks() const { return nodes_.size(); }
  uint64_t total_hits() const { return total_hits_; }
  uint64_t total_misses() const { return total_misses_; }
  uint64_t total_tokens_saved() const { return total_tokens_saved_; }

  bool has_block(uint64_t hash, uint64_t parent_hash, uint32_t depth) const {
    auto it = nodes_.find(hash);
    if (it == nodes_.end()) return false;
    const Block& b = *it->second;
    return (b.parent_hash == parent_hash && b.depth == depth);
  }

  /* Match the longest contiguous prefix chain [0 .. m-1] from the Radix Tree (restoring L3 NVMe hits transparently). */
  std::vector<const Block*> match_prefix(const uint64_t* block_hashes, uint32_t num_blocks) {
    std::vector<const Block*> matched;
    if (!initialized_ || !block_hashes || num_blocks == 0) {
      if (num_blocks > 0) ++total_misses_;
      return matched;
    }
    matched.reserve(num_blocks);
    uint64_t prev_hash = 0;
    const uint64_t tick = ++access_tick_;
    for (uint32_t depth = 0; depth < num_blocks; ++depth) {
      const uint64_t h = block_hashes[depth];
      auto it = nodes_.find(h);
      if (it == nodes_.end()) break;
      Block& b = *it->second;
      if (b.parent_hash != prev_hash || b.depth != depth) break;
      if (!b.in_l2) {
        if (!restore_block_from_l3(b, tick)) break;
      }
      b.last_access_tick = tick;
      matched.push_back(&b);
      prev_hash = h;
    }
    if (!matched.empty()) {
      ++total_hits_;
      total_tokens_saved_ += static_cast<uint64_t>(matched.size()) * kBlockTokens;
    } else {
      ++total_misses_;
    }
    return matched;
  }

  /*
   * Insert a newly captured block (or refresh LRU if already cached).
   * Enforces L2 RAM budget by spilling coldest payloads to L3 NVMe (when enabled) or leaf-first LRU eviction.
   */
  bool insert_block(std::unique_ptr<Block> blk) {
    if (!initialized_ || !blk || blk->payload.size() != layout_.total_payload_bytes) return false;
    const uint64_t h = blk->hash;
    const uint64_t tick = ++access_tick_;

    auto existing = nodes_.find(h);
    if (existing != nodes_.end()) {
      existing->second->last_access_tick = tick;
      if (!existing->second->in_l2) {
        const uint64_t add_bytes = static_cast<uint64_t>(blk->payload.size()) + sizeof(Block);
        existing->second->payload = std::move(blk->payload);
        existing->second->in_l2 = true;
        used_bytes_ += add_bytes;
        enforce_l2_budget(h, existing->second->parent_hash);
      }
      return true;
    }

    /* Require valid parent for depth > 0 so radix tree stays strictly rooted and acyclic. */
    if (blk->depth > 0) {
      auto pit = nodes_.find(blk->parent_hash);
      if (pit == nodes_.end() || pit->second->depth + 1 != blk->depth) {
        return false;
      }
    }

    const uint64_t payload_bytes = static_cast<uint64_t>(blk->payload.size());
    const uint64_t blk_bytes = payload_bytes + sizeof(Block);
    if (blk_bytes > budget_bytes_) return false;

    blk->last_access_tick = tick;
    blk->in_l2 = true;
    blk->payload_crc32 = loom::runtime::crc32_bytes(blk->payload.data(), blk->payload.size());

    /* Write-through to L3 NVMe persistent store when enabled so cached prefixes survive restarts! */
    if (l3_enabled_) {
      persist_block_to_l3(*blk);
    }

    if (!enforce_l2_budget(h, blk->parent_hash, blk_bytes)) {
      if (blk->l3_slot >= 0) {
        free_l3_slot(blk->l3_slot);
      }
      return false;
    }

    if (blk->depth > 0) {
      auto pit = nodes_.find(blk->parent_hash);
      if (pit == nodes_.end()) return false;
      ++pit->second->children_count;
      pit->second->last_access_tick = tick;
    }
    used_bytes_ += blk_bytes;
    nodes_.emplace(h, std::move(blk));
    return true;
  }

 private:
  static constexpr uint64_t kL3FileMagic = 0x315846504D56484CULL; /* "LHVMPFX1" */
  static constexpr uint32_t kL3FileVersion = 2u;
  static constexpr uint64_t kL3SlotMagic = 0x524458424C4B3130ULL; /* "01KLBXDR" */
  static constexpr uint64_t kL3HeaderBytes = 4096ULL;

  struct L3FileHeader {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t header_crc32 = 0;
    uint64_t layout_fingerprint = 0;
    uint64_t payload_bytes = 0;
    uint64_t record_stride = 0;
    uint64_t capacity_slots = 0;
  };

  struct L3SlotHeader {
    uint64_t magic = 0;
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint32_t depth = 0;
    uint32_t payload_crc32 = 0;
    uint64_t last_access_tick = 0;
    int32_t tokens[kBlockTokens]{};
    uint8_t pad[24]{};
  };

  static bool pread_fd(pal::FileHandle fd, void* dst, size_t n, uint64_t off) {
    return pal::pread_exact(fd, dst, n, off);
  }

  static bool pwrite_fd(pal::FileHandle fd, const void* src, size_t n, uint64_t off) {
    return pal::pwrite_exact(fd, src, n, off);
  }

  uint64_t compute_layout_fingerprint(uint64_t model_tag) const {
    uint64_t h = kHashInit ^ model_tag;
    h = mix64(h ^ (layout_.lowbit_mode ? 1ULL : 0ULL));
    h = mix64(h ^ layout_.num_swa);
    h = mix64(h ^ layout_.num_dsa);
    h = mix64(h ^ layout_.kv_rank);
    h = mix64(h ^ layout_.rope_dim);
    h = mix64(h ^ layout_.compress_ratio);
    h = mix64(h ^ layout_.total_payload_bytes);
    return h;
  }

  void close_l3() {
    if (pal::is_valid_file(l3_direct_fd_)) {
      pal::close_file(l3_direct_fd_);
      l3_direct_fd_ = pal::kInvalidFileHandle;
    }
    if (pal::is_valid_file(l3_fd_)) {
      pal::close_file(l3_fd_);
      l3_fd_ = pal::kInvalidFileHandle;
    }
    if (l3_bounce_) {
      pal::free_aligned_4k(l3_bounce_);
      l3_bounce_ = nullptr;
      l3_bounce_cap_ = 0;
    }
    l3_enabled_ = false;
  }

  void free_l3_slot(int64_t slot) {
    if (!l3_enabled_ || slot < 0 || static_cast<uint64_t>(slot) >= l3_capacity_slots_) return;
    uint64_t zero_magic = 0;
    const uint64_t off = kL3HeaderBytes + static_cast<uint64_t>(slot) * l3_record_stride_;
    pwrite_fd(l3_fd_, &zero_magic, sizeof(zero_magic), off);
    l3_slot_to_hash_[static_cast<size_t>(slot)] = 0ULL;
    l3_free_slots_.push_back(slot);
    if (l3_persisted_blocks_ > 0) --l3_persisted_blocks_;
  }

  bool persist_block_to_l3(Block& blk,
                           uint64_t protect_hash = 0,
                           uint64_t protect_parent = 0,
                           uint64_t protect_tick = 0) {
    if (!l3_enabled_ || !pal::is_valid_file(l3_fd_) || blk.payload.size() != layout_.total_payload_bytes) return false;
    int64_t slot = blk.l3_slot;
    if (slot < 0) {
      if (l3_free_slots_.empty()) {
        /* Evict oldest unprotected leaf block from L3 store to reclaim an NVMe slot.
         * Never evict `blk`, its parent, an in-flight restore target (`restoring_hash_`),
         * or any block belonging to the active protect hash/parent/tick chain! */
        uint64_t vic_hash = 0;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (const auto& kv : nodes_) {
          const Block& c = *kv.second;
          if (c.children_count != 0 || c.l3_slot < 0) continue;
          if (c.hash == blk.hash || c.hash == blk.parent_hash) continue;
          if (restoring_hash_ != 0 && c.hash == restoring_hash_) continue;
          if (protect_hash != 0 && c.hash == protect_hash) continue;
          if (protect_parent != 0 && c.hash == protect_parent) continue;
          if (protect_tick > 0 && c.last_access_tick == protect_tick) continue;
          if (c.last_access_tick < oldest) {
            oldest = c.last_access_tick;
            vic_hash = c.hash;
          }
        }
        if (vic_hash == 0) return false;
        evict_leaf(vic_hash);
      }
      if (l3_free_slots_.empty()) return false;
      slot = l3_free_slots_.back();
      l3_free_slots_.pop_back();
    }

    L3SlotHeader sh{};
    sh.magic = kL3SlotMagic;
    sh.hash = blk.hash;
    sh.parent_hash = blk.parent_hash;
    sh.depth = blk.depth;
    sh.payload_crc32 = blk.payload_crc32;
    sh.last_access_tick = blk.last_access_tick;
    std::memcpy(sh.tokens, blk.tokens, sizeof(sh.tokens));

    const bool allocated_new_slot = (blk.l3_slot < 0);
    const uint64_t off = kL3HeaderBytes + static_cast<uint64_t>(slot) * l3_record_stride_;
    std::vector<uint8_t> aligned_rec(static_cast<size_t>(l3_record_stride_), 0u);
    std::memcpy(aligned_rec.data(), &sh, sizeof(sh));
    std::memcpy(aligned_rec.data() + sizeof(sh), blk.payload.data(), blk.payload.size());
    if (!pwrite_fd(l3_fd_, aligned_rec.data(), aligned_rec.size(), off)) {
      if (allocated_new_slot) {
        l3_free_slots_.push_back(slot);
      }
      return false;
    }
    if (blk.l3_slot < 0) {
      blk.l3_slot = slot;
      l3_slot_to_hash_[static_cast<size_t>(slot)] = blk.hash;
      ++l3_persisted_blocks_;
    }
    return true;
  }

  bool restore_block_from_l3(Block& blk, uint64_t tick) {
    if (!l3_enabled_ || blk.l3_slot < 0) return false;
    const uint64_t off = kL3HeaderBytes + static_cast<uint64_t>(blk.l3_slot) * l3_record_stride_;
    const size_t total_rec = sizeof(L3SlotHeader) + layout_.total_payload_bytes;
    std::vector<uint8_t> tmp(total_rec);
    if (!pal::pread_direct_unaligned(l3_direct_fd_, l3_fd_, tmp.data(), total_rec, off,
                                     static_cast<uint8_t*>(l3_bounce_), l3_bounce_cap_)) {
      return false;
    }
    L3SlotHeader sh{};
    std::memcpy(&sh, tmp.data(), sizeof(sh));
    if (sh.magic != kL3SlotMagic || sh.hash != blk.hash ||
        sh.parent_hash != blk.parent_hash || sh.depth != blk.depth) {
      return false;
    }
    const uint32_t crc = loom::runtime::crc32_bytes(tmp.data() + sizeof(L3SlotHeader), layout_.total_payload_bytes);
    if (crc != sh.payload_crc32) return false;

    const uint64_t prev_restoring = restoring_hash_;
    restoring_hash_ = blk.hash;
    struct RestoringGuard {
      uint64_t& slot;
      uint64_t prev;
      ~RestoringGuard() { slot = prev; }
    } restore_guard{restoring_hash_, prev_restoring};

    const uint64_t restore_bytes = static_cast<uint64_t>(layout_.total_payload_bytes) + sizeof(Block);
    enforce_l2_budget(blk.hash, blk.parent_hash, restore_bytes, tick);
    blk.payload.assign(tmp.data() + sizeof(L3SlotHeader),
                       tmp.data() + sizeof(L3SlotHeader) + layout_.total_payload_bytes);
    blk.in_l2 = true;
    blk.last_access_tick = tick;
    used_bytes_ += restore_bytes;
    ++l3_restores_;
    return true;
  }

  bool enforce_l2_budget(uint64_t protect_hash,
                         uint64_t protect_parent,
                         uint64_t incoming_bytes = 0,
                         uint64_t protect_tick = 0) {
    while (used_bytes_ + incoming_bytes > budget_bytes_ && !nodes_.empty()) {
      /* 1. If L3 is enabled, spill coldest L2 payload to L3 while KEEPING its Radix node alive! */
      if (l3_enabled_) {
        Block* spill_vic = nullptr;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (const auto& kv : nodes_) {
          Block& c = *kv.second;
          if (!c.in_l2 || c.hash == protect_hash || c.hash == protect_parent) continue;
          if (restoring_hash_ != 0 && c.hash == restoring_hash_) continue;
          if (protect_tick > 0 && c.last_access_tick == protect_tick) continue;
          if (c.last_access_tick < oldest) {
            oldest = c.last_access_tick;
            spill_vic = &c;
          }
        }
        if (spill_vic) {
          if (spill_vic->l3_slot < 0) {
            persist_block_to_l3(*spill_vic, protect_hash, protect_parent, protect_tick);
          }
          if (spill_vic->l3_slot >= 0) {
            const uint64_t freed = static_cast<uint64_t>(spill_vic->payload.size()) + sizeof(Block);
            std::vector<uint8_t>().swap(spill_vic->payload);
            spill_vic->in_l2 = false;
            used_bytes_ = (used_bytes_ >= freed) ? (used_bytes_ - freed) : 0;
            ++l3_spills_;
            continue;
          }
        }
      }

      /* 2. Fallback (no L3 or L3 full): strict leaf-first LRU eviction (still skips L3-only nodes,
       *    restoring_hash_, and active match_prefix chain protect_tick!). */
      uint64_t victim_hash = 0;
      uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
      for (const auto& kv : nodes_) {
        const Block& cand = *kv.second;
        if (cand.children_count != 0) continue;
        if (l3_enabled_ && !cand.in_l2) continue; /* Already spilled to L3; evicting wouldn't free L2 payload! */
        if (cand.hash == protect_hash || cand.hash == protect_parent) continue;
        if (restoring_hash_ != 0 && cand.hash == restoring_hash_) continue;
        if (protect_tick > 0 && cand.last_access_tick == protect_tick) continue;
        if (cand.last_access_tick < oldest_tick) {
          oldest_tick = cand.last_access_tick;
          victim_hash = cand.hash;
        }
      }
      if (victim_hash == 0) break;
      evict_leaf(victim_hash);
    }
    return (used_bytes_ + incoming_bytes <= budget_bytes_);
  }

  void evict_leaf(uint64_t hash) {
    if (restoring_hash_ != 0 && hash == restoring_hash_) return;
    auto it = nodes_.find(hash);
    if (it == nodes_.end()) return;
    const uint64_t parent = it->second->parent_hash;
    const uint32_t depth = it->second->depth;
    const uint64_t bytes =
        it->second->in_l2 ? (static_cast<uint64_t>(it->second->payload.size()) + sizeof(Block)) : 0ULL;
    if (it->second->l3_slot >= 0) {
      free_l3_slot(it->second->l3_slot);
    }
    nodes_.erase(it);
    if (used_bytes_ >= bytes) used_bytes_ -= bytes;
    else used_bytes_ = 0;
    if (depth > 0) {
      auto pit = nodes_.find(parent);
      if (pit != nodes_.end() && pit->second->children_count > 0) {
        --pit->second->children_count;
      }
    }
  }

  bool initialized_ = false;
  Layout layout_{};
  uint64_t budget_bytes_ = 0;
  uint64_t used_bytes_ = 0;
  uint64_t restoring_hash_ = 0;
  uint64_t access_tick_ = 0;
  uint64_t total_hits_ = 0;
  uint64_t total_misses_ = 0;
  uint64_t total_tokens_saved_ = 0;
  std::unordered_map<uint64_t, std::unique_ptr<Block>> nodes_;

  /* Shuttle L3 NVMe persistent prefix state */
  bool l3_enabled_ = false;
  std::string l3_path_;
  pal::FileHandle l3_fd_ = pal::kInvalidFileHandle;
  pal::FileHandle l3_direct_fd_ = pal::kInvalidFileHandle;
  void* l3_bounce_ = nullptr;
  size_t l3_bounce_cap_ = 0;
  uint64_t l3_fingerprint_ = 0;
  uint64_t l3_record_stride_ = 0;
  uint64_t l3_capacity_slots_ = 0;
  uint64_t l3_spills_ = 0;
  uint64_t l3_restores_ = 0;
  uint64_t l3_persisted_blocks_ = 0;
  std::vector<uint64_t> l3_slot_to_hash_;
  std::vector<int64_t> l3_free_slots_;
};

}  // namespace loom::blocks

#endif /* LOOM_KV_PREFIX_CACHE_HPP */
