#ifndef LOOM_ENGRAM_HASH_HPP
#define LOOM_ENGRAM_HASH_HPP

#include "engram/engram_row_cache.hpp"
#include "loader/safetensors_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace loom::blocks {

/*
 * Exact pure-C++20 port of NumPy's SeedSequence + PCG64 + Generator.integers(0, bound, dtype=np.int64).
 * Guarantees 100% bit-for-bit identical Engram rolling-XOR multipliers to FlashEngramLayout (engram.py)
 * with ZERO Python or NumPy runtime dependencies.
 */
class NumpyPcg64 {
 public:
  explicit NumpyPcg64(uint64_t seed) {
    /* 1. NumPy SeedSequence(seed) -> 4-word uint32 pool -> 4 x uint64 state words. */
    constexpr uint32_t kInitA = 0x43b0d7e5u;
    constexpr uint32_t kMultA = 0x931e8875u;
    constexpr uint32_t kInitB = 0x8b51f9ddu;
    constexpr uint32_t kMultB = 0x58f38dedu;
    constexpr uint32_t kMixMultL = 0xca01f9ddu;
    constexpr uint32_t kMixMultR = 0x4973f715u;
    constexpr uint32_t kXShift = 16u;

    uint32_t entropy[2] = {static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
                           static_cast<uint32_t>(seed >> 32)};
    const size_t entropy_len = (seed > 0xFFFFFFFFULL) ? 2u : 1u;

    auto hashmix = [&](uint32_t value, uint32_t& hash_const) -> uint32_t {
      value ^= hash_const;
      hash_const *= kMultA;
      value *= hash_const;
      value ^= (value >> kXShift);
      return value;
    };
    auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
      uint32_t res = kMixMultL * x - kMixMultR * y;
      res ^= (res >> kXShift);
      return res;
    };

    uint32_t pool[4] = {0u, 0u, 0u, 0u};
    uint32_t hash_const = kInitA;
    for (size_t i = 0; i < 4; ++i) {
      pool[i] = hashmix((i < entropy_len) ? entropy[i] : 0u, hash_const);
    }
    for (size_t src = 0; src < 4; ++src) {
      for (size_t dst = 0; dst < 4; ++dst) {
        if (src != dst) {
          pool[dst] = mix(pool[dst], hashmix(pool[src], hash_const));
        }
      }
    }

    uint32_t out32[8];
    uint32_t gen_const = kInitB;
    for (int i = 0; i < 8; ++i) {
      uint32_t dv = pool[i & 3];
      dv ^= gen_const;
      gen_const *= kMultB;
      dv *= gen_const;
      dv ^= (dv >> kXShift);
      out32[i] = dv;
    }

    uint64_t val[4];
    for (int i = 0; i < 4; ++i) {
      val[i] = static_cast<uint64_t>(out32[2 * i]) | (static_cast<uint64_t>(out32[2 * i + 1]) << 32);
    }

    /* 2. PCG64 (pcg_setseq_128_srandom_r): initstate=(val[0]<<64)|val[1], initseq=(val[2]<<64)|val[3]. */
    const U128 initstate{val[0], val[1]};
    const U128 initseq{val[2], val[3]};
    state_ = {0, 0};
    inc_ = {(initseq.hi << 1) | (initseq.lo >> 63), (initseq.lo << 1) | 1ULL};
    step();
    state_ = add128(state_, initstate);
    step();
  }

  uint64_t next_u64() {
    step();
    const uint64_t x = state_.hi ^ state_.lo;
    const uint32_t rot = static_cast<uint32_t>(state_.hi >> 58);
    return (x >> rot) | (x << ((0u - rot) & 63u));
  }

  /* Exact NumPy Generator.integers(0, bound, dtype=np.int64) using Lemire rejection sampling. */
  int64_t integers_i64(int64_t bound) {
    if (bound <= 1) return 0;
    const uint64_t range = static_cast<uint64_t>(bound);
    uint64_t x = next_u64();
    U128 m = mul64_128(x, range);
    uint64_t l = m.lo;
    if (l < range) {
      const uint64_t t = (static_cast<uint64_t>(0) - range) % range;
      while (l < t) {
        x = next_u64();
        m = mul64_128(x, range);
        l = m.lo;
      }
    }
    return static_cast<int64_t>(m.hi);
  }

 private:
  struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
  };

  static constexpr U128 add128(U128 a, U128 b) {
    const uint64_t lo = a.lo + b.lo;
    return {a.hi + b.hi + (lo < a.lo ? 1ULL : 0ULL), lo};
  }

  /* Portable 64x64->128 unsigned multiply (bit-identical across GCC, Clang, and MSVC). */
  static constexpr U128 mul64_128(uint64_t a, uint64_t b) {
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    const uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    const uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return {hi, lo};
  }

  static constexpr U128 mul128(U128 a, U128 b) {
    U128 res = mul64_128(a.lo, b.lo);
    res.hi += a.hi * b.lo + a.lo * b.hi;
    return res;
  }

  void step() {
    constexpr U128 kMult{2549297995355413924ULL, 4865540595714422341ULL};
    state_ = add128(mul128(state_, kMult), inc_);
  }

  U128 state_{};
  U128 inc_{};
};

struct EngramLayerHashConfig {
  uint32_t layer_id_1based = 0; /* e.g., 2, 12, 22, 32 */
  uint32_t layer_idx_0based = 0; /* e.g., 1, 11, 21, 31 */
  std::vector<int64_t> multipliers; /* [max_ngram_size] */
  std::vector<int64_t> primes;      /* [(max_ngram_size - 1) * n_heads] */
  std::vector<int64_t> offsets;     /* [(max_ngram_size - 1) * n_heads] */
};

/*
 * Pure C++20 Hy4-Flash Engram N-Gram Hasher + Zero-Copy mmap FP8 Row Gatherer.
 * Exact match to vllm/models/hy_v4_flash/common/engram.py + engram_ops.py.
 */
class EngramHasher {
 public:
  bool init(const int32_t* lookup_table,
            size_t lookup_len,
            int32_t vocab_size,
            int32_t pad_token_id,
            int32_t max_ngram_size,
            int32_t n_heads_per_ngram,
            uint64_t seed,
            const std::vector<uint32_t>& layer_ids_1based,
            const std::vector<std::vector<int64_t>>& flat_primes_per_layer) {
    if (!lookup_table || lookup_len == 0 || vocab_size <= 0 || pad_token_id < 0 ||
        pad_token_id >= vocab_size || max_ngram_size < 2 || n_heads_per_ngram < 1 ||
        layer_ids_1based.size() != flat_primes_per_layer.size()) {
      return false;
    }

    vocab_size_ = vocab_size;
    pad_token_id_ = pad_token_id;
    max_ngram_size_ = max_ngram_size;
    n_heads_ = n_heads_per_ngram;
    num_hash_cols_ = (max_ngram_size - 1) * n_heads_per_ngram;

    int32_t max_id = 0;
    for (size_t i = 0; i < lookup_len; ++i) {
      if (lookup_table[i] < 0) return false;
      if (lookup_table[i] > max_id) max_id = lookup_table[i];
    }
    compressed_vocab_size_ = static_cast<int64_t>(max_id) + 1;

    token_map_.assign(static_cast<size_t>(vocab_size), 0);
    const size_t copy_n = std::min<size_t>(lookup_len, static_cast<size_t>(vocab_size));
    std::memcpy(token_map_.data(), lookup_table, copy_n * sizeof(int32_t));
    pad_id_ = token_map_[static_cast<size_t>(pad_token_id)];
    for (size_t i = copy_n; i < static_cast<size_t>(vocab_size); ++i) {
      token_map_[i] = pad_id_;
    }

    const int64_t bound =
        std::max<int64_t>(1, (std::numeric_limits<int64_t>::max() / compressed_vocab_size_) / 2);

    layers_.clear();
    layers_.reserve(layer_ids_1based.size());
    for (size_t li = 0; li < layer_ids_1based.size(); ++li) {
      if (flat_primes_per_layer[li].size() != static_cast<size_t>(num_hash_cols_)) return false;
      EngramLayerHashConfig cfg{};
      cfg.layer_id_1based = layer_ids_1based[li];
      cfg.layer_idx_0based = layer_ids_1based[li] - 1;
      cfg.primes = flat_primes_per_layer[li];
      cfg.offsets.resize(static_cast<size_t>(num_hash_cols_), 0);
      int64_t acc = 0;
      for (int32_t c = 0; c < num_hash_cols_; ++c) {
        cfg.offsets[static_cast<size_t>(c)] = acc;
        acc += cfg.primes[static_cast<size_t>(c)];
      }
      NumpyPcg64 rng(seed + 10007ULL * static_cast<uint64_t>(cfg.layer_id_1based));
      cfg.multipliers.resize(static_cast<size_t>(max_ngram_size_));
      for (int32_t s = 0; s < max_ngram_size_; ++s) {
        cfg.multipliers[static_cast<size_t>(s)] = rng.integers_i64(bound) * 2 + 1;
      }
      layers_.push_back(std::move(cfg));
    }
    initialized_ = true;
    return true;
  }

  bool initialized() const { return initialized_; }
  int32_t num_hash_cols() const { return num_hash_cols_; }
  const std::vector<EngramLayerHashConfig>& layers() const { return layers_; }
  void set_visual_token_ids(int32_t image_token_id, int32_t video_token_id) {
    image_token_id_ = image_token_id;
    video_token_id_ = video_token_id;
  }

  const EngramLayerHashConfig* find_by_0based_layer(uint32_t layer_idx) const {
    for (const auto& l : layers_) {
      if (l.layer_idx_0based == layer_idx) return &l;
    }
    return nullptr;
  }

  /*
   * Compute global Engram buckets [num_tokens, num_hash_cols] for a contiguous chunk of one sequence
   * starting at logical position `chunk_start_pos`.
   * `lookback_nearest_first` holds up to `lookback_len` token IDs preceding `chunk_start_pos`
   * (index 0 = token at chunk_start_pos - 1, index 1 = chunk_start_pos - 2, ...).
   */
  void compute_hashes(const EngramLayerHashConfig& cfg,
                      const int32_t* token_ids,
                      int32_t num_tokens,
                      int64_t chunk_start_pos,
                      const int32_t* lookback_nearest_first,
                      int32_t lookback_len,
                      int32_t* out_buckets,
                      const int32_t* tree_parents = nullptr) const {
    for (int32_t t = 0; t < num_tokens; ++t) {
      int32_t* dst = out_buckets + static_cast<size_t>(t) * num_hash_cols_;
      const int32_t own = token_ids[t];
      if (own < 0 || own >= vocab_size_ || own == pad_token_id_ ||
          (image_token_id_ >= 0 && own == image_token_id_) ||
          (video_token_id_ >= 0 && own == video_token_id_)) {
        for (int32_t c = 0; c < num_hash_cols_; ++c) dst[c] = -1;
        continue;
      }

      int32_t depth_t = t;
      if (tree_parents) {
        depth_t = 0;
        int32_t c = tree_parents[t];
        while (c >= 0 && c < num_tokens && depth_t < num_tokens) {
          ++depth_t;
          c = tree_parents[c];
        }
      }
      const int64_t pos = chunk_start_pos + depth_t;
      bool blocked = false;
      int64_t rolling = 0;
      int32_t tree_cur = t;

      for (int32_t shift = 0; shift < max_ngram_size_; ++shift) {
        const int64_t history = pos - shift;
        bool in_batch = false;
        int32_t source_id = -1;
        bool known = false;
        if (tree_parents) {
          if (shift > 0 && tree_cur >= 0) {
            tree_cur = tree_parents[tree_cur];
          }
          if (tree_cur >= 0 && tree_cur < num_tokens) {
            in_batch = true;
            source_id = token_ids[tree_cur];
          } else {
            const int64_t col = chunk_start_pos - 1 - history;
            if (lookback_nearest_first && col >= 0 && col < lookback_len) {
              source_id = lookback_nearest_first[col];
              known = (source_id >= 0);
            }
          }
        } else {
          in_batch = (history >= chunk_start_pos);
          if (in_batch) {
            source_id = token_ids[t - shift];
          } else {
            const int64_t col = chunk_start_pos - 1 - history;
            if (lookback_nearest_first && col >= 0 && col < lookback_len) {
              source_id = lookback_nearest_first[col];
              known = (source_id >= 0);
            }
          }
        }
        const bool dead = in_batch ? (source_id < 0 || source_id >= vocab_size_)
                                   : (known && source_id >= vocab_size_);
        const int64_t mapped =
            ((in_batch || known) && !dead) ? static_cast<int64_t>(token_map_[static_cast<size_t>(source_id)])
                                           : static_cast<int64_t>(pad_id_);
        const int64_t source = (in_batch || known) ? mapped : static_cast<int64_t>(pad_id_);
        if (history < 0 || ((in_batch || known) && dead)) {
          blocked = true;
        }
        rolling ^= (blocked ? static_cast<int64_t>(pad_id_) : source) * cfg.multipliers[static_cast<size_t>(shift)];

        if (shift > 0) {
          const int32_t base_col = (shift - 1) * n_heads_;
          for (int32_t h = 0; h < n_heads_; ++h) {
            const int32_t col = base_col + h;
            const int64_t prime = cfg.primes[static_cast<size_t>(col)];
            int64_t b = rolling % prime;
            if (b < 0) b += prime;
            dst[col] = static_cast<int32_t>(b + cfg.offsets[static_cast<size_t>(col)]);
          }
        }
      }
    }
  }

  /*
   * Zero-copy mmap gather of FP8 E4M3 rows + BF16 scale_inv for [num_tokens, num_hash_cols] buckets.
   */
  static bool gather_fp8_rows(const EngramShardView& view,
                              const int32_t* buckets,
                              int32_t num_tokens,
                              int32_t num_hash_cols,
                              uint8_t* out_fp8,
                              uint16_t* out_scale_bf16,
                              uint8_t* out_live_head_mask,
                              uint8_t* out_token_live) {
    const auto* w_base = static_cast<const uint8_t*>(view.weight_ptr);
    const auto* s_base = static_cast<const uint16_t*>(view.scale_inv_ptr);
    const bool has_valid_mmap_scales =
        (view.scale_inv_bytes == 0) ||
        (s_base != nullptr && view.num_rows > 0 &&
         view.scale_inv_bytes >= static_cast<uint64_t>(view.num_rows) * sizeof(uint16_t));
    if (!w_base || !has_valid_mmap_scales) {
      return gather_fp8_rows_pread(view, buckets, num_tokens, num_hash_cols,
                                   out_fp8, out_scale_bf16, out_live_head_mask, out_token_live);
    }
    const size_t hd = static_cast<size_t>(view.embed_dim);
    const int64_t num_rows = view.num_rows;

    for (int32_t t = 0; t < num_tokens; ++t) {
      uint8_t any_live = 0;
      for (int32_t h = 0; h < num_hash_cols; ++h) {
        const size_t row_idx = static_cast<size_t>(t) * num_hash_cols + h;
        const int32_t b = buckets[row_idx];
        uint8_t* dst_w = out_fp8 + row_idx * hd;
        if (b >= 0 && static_cast<int64_t>(b) < num_rows) {
          std::memcpy(dst_w, w_base + static_cast<size_t>(b) * hd, hd);
          if (out_scale_bf16) {
            out_scale_bf16[row_idx] = s_base ? s_base[static_cast<size_t>(b)] : 0x3F80u; /* 1.0 BF16 */
          }
          out_live_head_mask[row_idx] = 1u;
          any_live = 1u;
        } else {
          std::memset(dst_w, 0, hd);
          if (out_scale_bf16) out_scale_bf16[row_idx] = 0u;
          out_live_head_mask[row_idx] = 0u;
        }
      }
      out_token_live[t] = any_live;
    }
    return true;
  }

  /*
   * Parallel-safe range gather of FP8 E4M3 rows + BF16 scale_inv for flat items [item_begin, item_end)
   * where item_idx = t * num_hash_cols + h.
   * Uses PAL pread when view.fd is valid for high-QD parallel NVMe I/O without mmap fault
   * serialization, and seamlessly falls back to mmap memcpy otherwise.
   * Returns false if any valid bucket fails to read weights or required scales (zeroing the row
   * and clearing its live mask bit). Caller must invoke finalize_token_live() after all item ranges
   * for the batch complete.
   */
  static bool gather_fp8_rows_range(const EngramShardView& view,
                                    const int32_t* buckets,
                                    size_t item_begin,
                                    size_t item_end,
                                    uint8_t* out_fp8,
                                    uint16_t* out_scale_bf16,
                                    uint8_t* out_live_head_mask,
                                    uint8_t* bounce_4k = nullptr,
                                    size_t bounce_cap = 0,
                                    EngramRowCache* row_cache = nullptr,
                                    uint32_t cache_slot_id = 0u) {
    const auto* w_base = static_cast<const uint8_t*>(view.weight_ptr);
    const auto* s_base = static_cast<const uint16_t*>(view.scale_inv_ptr);
    const size_t hd = static_cast<size_t>(view.embed_dim);
    const int64_t num_rows = view.num_rows;
    const pal::FileHandle w_fd = view.fd;
    const pal::FileHandle w_direct = view.direct_fd;
    const pal::FileHandle s_fd = pal::is_valid_file(view.scale_inv_fd)
                                     ? view.scale_inv_fd
                                     : ((view.shard_id == view.scale_inv_shard_id) ? view.fd : pal::kInvalidFileHandle);
    const pal::FileHandle s_direct = pal::is_valid_file(view.scale_inv_direct_fd)
                                         ? view.scale_inv_direct_fd
                                         : ((view.shard_id == view.scale_inv_shard_id) ? view.direct_fd
                                                                                       : pal::kInvalidFileHandle);
    const bool use_w_pread = pal::is_valid_file(w_direct) || pal::is_valid_file(w_fd);
    const bool expect_scales = (view.scale_inv_bytes > 0);
    const bool scale_table_valid =
        (num_rows > 0) && (view.scale_inv_bytes >= static_cast<uint64_t>(num_rows) * sizeof(uint16_t));
    const bool use_s_pread =
        expect_scales && scale_table_valid && (pal::is_valid_file(s_direct) || pal::is_valid_file(s_fd));
    const bool use_cache = (row_cache != nullptr && row_cache->active() &&
                            row_cache->value_bytes() == hd + sizeof(uint16_t));

    bool ok = true;
    for (size_t row_idx = item_begin; row_idx < item_end; ++row_idx) {
      const int32_t b = buckets[row_idx];
      uint8_t* dst_w = out_fp8 + row_idx * hd;
      if (b >= 0 && static_cast<int64_t>(b) < num_rows) {
        const uint64_t ub = static_cast<uint64_t>(b);
        const uint64_t ckey = use_cache ? EngramRowCache::make_key(cache_slot_id, ub) : EngramRowCache::kEmptyKey;
        uint16_t cached_sc = 0x3F80u;
        if (use_cache && row_cache->lookup_split(ckey, dst_w, hd, &cached_sc, sizeof(uint16_t))) {
          if (out_scale_bf16) out_scale_bf16[row_idx] = cached_sc;
          out_live_head_mask[row_idx] = 1u;
          continue;
        }

        bool valid_w = false;
        if (use_w_pread) {
          valid_w = pal::pread_direct_unaligned(w_direct, w_fd, dst_w, hd, view.emb_file_offset + ub * hd,
                                                bounce_4k, bounce_cap);
          if (!valid_w && w_base) {
            std::memcpy(dst_w, w_base + ub * hd, hd);
            valid_w = true;
          }
        } else if (w_base) {
          std::memcpy(dst_w, w_base + ub * hd, hd);
          valid_w = true;
        }

        uint16_t sc = 0x3F80u;
        bool valid_s = true;
        if (out_scale_bf16 || use_cache) {
          if (!expect_scales) {
            sc = 0x3F80u; /* 1.0 BF16 when table has no scale_inv (scale_inv_bytes == 0) */
          } else if (!scale_table_valid) {
            valid_s = false; /* Truncated scale_inv table: fail closed instead of OOB read or 1.0 fallback */
          } else if (use_s_pread) {
            valid_s = pal::pread_direct_unaligned(s_direct, s_fd, &sc, sizeof(uint16_t),
                                                  view.scale_file_offset + ub * sizeof(uint16_t),
                                                  bounce_4k, bounce_cap);
            if (!valid_s && s_base) {
              sc = s_base[ub];
              valid_s = true;
            }
          } else if (s_base) {
            sc = s_base[ub];
          } else {
            valid_s = false;
          }
        }

        if (valid_w && valid_s) {
          if (out_scale_bf16) out_scale_bf16[row_idx] = sc;
          if (use_cache) {
            row_cache->insert_split(ckey, dst_w, hd, &sc, sizeof(uint16_t));
          }
          out_live_head_mask[row_idx] = 1u;
        } else {
          std::memset(dst_w, 0, hd);
          if (out_scale_bf16) out_scale_bf16[row_idx] = 0u;
          out_live_head_mask[row_idx] = 0u;
          ok = false;
        }
      } else {
        std::memset(dst_w, 0, hd);
        if (out_scale_bf16) out_scale_bf16[row_idx] = 0u;
        out_live_head_mask[row_idx] = 0u;
      }
    }
    return ok;
  }

  /* Reduce per-head live mask [num_tokens, num_hash_cols] -> per-token live mask [num_tokens]. */
  static void finalize_token_live(const uint8_t* live_head_mask,
                                  int32_t num_tokens,
                                  int32_t num_hash_cols,
                                  uint8_t* out_token_live) {
    if (!out_token_live) return;
    for (int32_t t = 0; t < num_tokens; ++t) {
      uint8_t any_live = 0;
      const uint8_t* row = live_head_mask + static_cast<size_t>(t) * static_cast<size_t>(num_hash_cols);
      for (int32_t h = 0; h < num_hash_cols; ++h) {
        any_live |= row[h];
      }
      out_token_live[t] = any_live ? 1u : 0u;
    }
  }

  /* Full-batch pread() gather (bit-identical to gather_fp8_rows, uses O_DIRECT when direct_fd is valid). */
  static bool gather_fp8_rows_pread(const EngramShardView& view,
                                    const int32_t* buckets,
                                    int32_t num_tokens,
                                    int32_t num_hash_cols,
                                    uint8_t* out_fp8,
                                    uint16_t* out_scale_bf16,
                                    uint8_t* out_live_head_mask,
                                    uint8_t* out_token_live) {
    const size_t total_items =
        static_cast<size_t>(std::max<int32_t>(0, num_tokens)) *
        static_cast<size_t>(std::max<int32_t>(0, num_hash_cols));
    constexpr size_t kBounceBytes = 16384ULL;
    uint8_t* bounce = nullptr;
    if (pal::is_valid_file(view.direct_fd) || pal::is_valid_file(view.scale_inv_direct_fd)) {
      bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
    }
    struct BounceGuard {
      uint8_t* ptr;
      ~BounceGuard() { pal::free_aligned_4k(ptr); }
    } guard{bounce};
    const bool ok = gather_fp8_rows_range(view, buckets, 0, total_items, out_fp8, out_scale_bf16, out_live_head_mask,
                                          bounce, bounce ? kBounceBytes : 0ULL);
    finalize_token_live(out_live_head_mask, num_tokens, num_hash_cols, out_token_live);
    return ok;
  }

  /* Full-batch pread() gather for native BF16 Engram tables (Hy4.1-Flash, no scale_inv). */
  static bool gather_bf16_rows_pread(const EngramShardView& view,
                                     const int32_t* buckets,
                                     int32_t num_tokens,
                                     int32_t num_hash_cols,
                                     uint16_t* out_bf16,
                                     uint8_t* out_live_head_mask,
                                     uint8_t* out_token_live) {
    const size_t total_items =
        static_cast<size_t>(std::max<int32_t>(0, num_tokens)) *
        static_cast<size_t>(std::max<int32_t>(0, num_hash_cols));
    const size_t row_bytes = static_cast<size_t>(view.embed_dim) * sizeof(uint16_t);
    const int64_t num_rows = view.num_rows;
    const bool use_file = pal::is_valid_file(view.direct_fd) || pal::is_valid_file(view.fd);
    const auto* mapped = static_cast<const uint8_t*>(view.weight_ptr);
    constexpr size_t kBounceBytes = 16384ULL;
    uint8_t* bounce = nullptr;
    if (pal::is_valid_file(view.direct_fd)) {
      bounce = static_cast<uint8_t*>(pal::alloc_aligned_4k(kBounceBytes));
    }
    struct BounceGuard {
      uint8_t* ptr;
      ~BounceGuard() { pal::free_aligned_4k(ptr); }
    } guard{bounce};
    bool ok = true;
    for (size_t idx = 0; idx < total_items; ++idx) {
      const int32_t b = buckets[idx];
      auto* dst = reinterpret_cast<uint8_t*>(out_bf16) + idx * row_bytes;
      bool live = false;
      if (b >= 0 && static_cast<int64_t>(b) < num_rows) {
        const uint64_t off = static_cast<uint64_t>(b) * row_bytes;
        if (use_file) {
          live = pal::pread_direct_unaligned(view.direct_fd, view.fd, dst, row_bytes,
                                             view.emb_file_offset + off, bounce, bounce ? kBounceBytes : 0ULL);
        }
        if (!live && mapped) {
          std::memcpy(dst, mapped + off, row_bytes);
          live = true;
        }
        if (!live) {
          ok = false;
        }
      }
      if (!live) std::memset(dst, 0, row_bytes);
      out_live_head_mask[idx] = live ? 1u : 0u;
    }
    finalize_token_live(out_live_head_mask, num_tokens, num_hash_cols, out_token_live);
    return ok;
  }

 private:
  bool initialized_ = false;
  int32_t vocab_size_ = 0;
  int32_t pad_token_id_ = 0;
  int32_t image_token_id_ = -1;
  int32_t video_token_id_ = -1;
  int32_t pad_id_ = 0;
  int32_t max_ngram_size_ = 3;
  int32_t n_heads_ = 8;
  int32_t num_hash_cols_ = 16;
  int64_t compressed_vocab_size_ = 0;
  std::vector<int32_t> token_map_;
  std::vector<EngramLayerHashConfig> layers_;
};

}  // namespace loom::blocks

#endif /* LOOM_ENGRAM_HASH_HPP */
