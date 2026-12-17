#include "memory/shuttle/hotset_store.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "memory/pal.hpp"

namespace loom::memory {

namespace {

constexpr double kEmaAlpha = 0.999; /* Half-life ~693 committed decode tokens (cross-prompt Zipfian core) */
constexpr double kRenormThresh = 1e12;

uint32_t crc32_update_bytes(uint32_t crc, const uint8_t* p, size_t n) {
  uint32_t c = ~crc;
  for (size_t i = 0; i < n; ++i) {
    c ^= static_cast<uint32_t>(p[i]);
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(c & 1u));
      c = (c >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~c;
}

}  // namespace

constexpr char HotSetTracker::kMagic[8];

uint32_t HotSetTracker::compute_crc32(const void* data, size_t bytes, uint32_t seed) {
  if (!data || bytes == 0) return seed;
  return crc32_update_bytes(seed, static_cast<const uint8_t*>(data), bytes);
}

void HotSetTracker::init(uint32_t num_layers, uint32_t num_experts, std::string path, bool enabled) {
  enabled_ = enabled && (num_layers > 0) && (num_experts > 0);
  dirty_ = false;
  num_layers_ = num_layers;
  num_experts_ = num_experts;
  total_tokens_ = 0;
  tokens_since_save_ = 0;
  inv_scale_ = 1.0;
  path_ = std::move(path);
  heat_.assign(static_cast<size_t>(num_layers_) * static_cast<size_t>(num_experts_), 0.0f);
}

void HotSetTracker::reset() {
  enabled_ = false;
  dirty_ = false;
  num_layers_ = 0;
  num_experts_ = 0;
  total_tokens_ = 0;
  tokens_since_save_ = 0;
  inv_scale_ = 1.0;
  path_.clear();
  heat_.clear();
}

uint32_t HotSetTracker::active_experts() const {
  uint32_t cnt = 0;
  for (float v : heat_) {
    if (std::isfinite(v) && v > 0.0f) ++cnt;
  }
  return cnt;
}

void HotSetTracker::renormalize_locked() {
  if (inv_scale_ == 1.0) return;
  const double inv = 1.0 / inv_scale_;
  for (float& v : heat_) {
    const double nv = static_cast<double>(v) * inv;
    v = (std::isfinite(nv) && nv > 1e-30) ? static_cast<float>(nv) : 0.0f;
  }
  inv_scale_ = 1.0;
}

bool HotSetTracker::load() {
  if (!enabled() || path_.empty()) return false;
  return load_from(path_);
}

bool HotSetTracker::load_from(const std::string& path) {
  if (!enabled() || path.empty()) return false;
  pal::FileHandle fd = pal::open_readonly(path);
  if (!pal::is_valid_file(fd)) return false;

  const uint64_t n_elems_u64 = static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(num_experts_);
  if (n_elems_u64 == 0ULL || n_elems_u64 > (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - sizeof(Header)) / sizeof(float)) {
    pal::close_file(fd);
    return false;
  }
  const size_t n_elems = static_cast<size_t>(n_elems_u64);
  const size_t payload_bytes = n_elems * sizeof(float);
  const int64_t fsz = pal::file_size_bytes(fd);
  if (fsz < 0 || static_cast<uint64_t>(fsz) != sizeof(Header) + static_cast<uint64_t>(payload_bytes)) {
    pal::close_file(fd);
    return false;
  }

  Header hdr{};
  std::vector<float> tmp(n_elems, 0.0f);
  const bool ok = pal::pread_exact(fd, &hdr, sizeof(hdr), 0ULL) &&
                  pal::pread_exact(fd, tmp.data(), payload_bytes, sizeof(hdr));
  pal::close_file(fd);
  if (!ok) return false;

  if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0 ||
      hdr.version != kVersion ||
      hdr.header_bytes != sizeof(Header) ||
      hdr.num_layers != num_layers_ ||
      hdr.num_experts != num_experts_) {
    return false;
  }

  Header hdr_check = hdr;
  hdr_check.crc32 = 0u;
  uint32_t crc = compute_crc32(&hdr_check, sizeof(hdr_check), 0u);
  crc = compute_crc32(tmp.data(), payload_bytes, crc);
  if (crc != hdr.crc32) {
    return false;
  }

  for (float& v : tmp) {
    if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
  }
  heat_.swap(tmp);
  total_tokens_ = hdr.total_tokens;
  inv_scale_ = 1.0;
  dirty_ = false;
  tokens_since_save_ = 0;
  return true;
}

bool HotSetTracker::save() {
  if (!enabled() || path_.empty()) return false;
  return save_to(path_);
}

bool HotSetTracker::save_to(const std::string& path) {
  if (!enabled() || path.empty()) return false;
  renormalize_locked();

  const size_t n_elems = heat_.size();
  const size_t payload_bytes = n_elems * sizeof(float);
  Header hdr{};
  std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
  hdr.version = kVersion;
  hdr.num_layers = num_layers_;
  hdr.num_experts = num_experts_;
  hdr.header_bytes = static_cast<uint32_t>(sizeof(Header));
  hdr.total_tokens = total_tokens_;
  hdr.crc32 = 0u;
  hdr.reserved = 0u;

  uint32_t crc = compute_crc32(&hdr, sizeof(hdr), 0u);
  crc = compute_crc32(heat_.data(), payload_bytes, crc);
  hdr.crc32 = crc;

  static std::atomic<uint64_t> s_tmp_seq{0};
  const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
  const std::string tmp_path =
      path + ".tmp." + std::to_string(pal::current_pid()) + "." + std::to_string(seq);
  pal::FileHandle fd = pal::open_readwrite(tmp_path, /*truncate=*/true);
  if (!pal::is_valid_file(fd)) return false;

  const bool ok = pal::pwrite_exact(fd, &hdr, sizeof(hdr), 0ULL) &&
                  pal::pwrite_exact(fd, heat_.data(), payload_bytes, sizeof(hdr));
  if (ok) pal::sync_file(fd);
  pal::close_file(fd);
  if (!ok) {
    (void)std::remove(tmp_path.c_str());
    return false;
  }

  if (!pal::rename_replace(tmp_path, path)) {
    (void)std::remove(tmp_path.c_str());
    return false;
  }
  dirty_ = false;
  tokens_since_save_ = 0;
  return true;
}

void HotSetTracker::record_committed_step(uint32_t accepted_tokens,
                                          const std::vector<HotSetRouteRecord>& records,
                                          uint32_t periodic_save_interval) {
  if (!enabled() || accepted_tokens == 0u || records.empty()) return;

  /* Apply O(1) lazy exponential decay per committed token, and add per-token expert weights!
   * For multi-token speculative accept (accepted_tokens <= 8), advance inv_scale_ per accepted token index. */
  const uint32_t n_tok = std::min<uint32_t>(accepted_tokens, 64u);
  double tok_scales[64];
  for (uint32_t t = 0; t < n_tok; ++t) {
    inv_scale_ /= kEmaAlpha;
    tok_scales[t] = inv_scale_;
  }
  for (const auto& r : records) {
    if (r.tok_idx < 0 || static_cast<uint32_t>(r.tok_idx) >= n_tok) continue;
    if (r.layer_id >= num_layers_ || r.expert_id >= num_experts_) continue;
    const size_t gid = static_cast<size_t>(r.layer_id) * num_experts_ + r.expert_id;
    heat_[gid] = static_cast<float>(static_cast<double>(heat_[gid]) + tok_scales[static_cast<uint32_t>(r.tok_idx)]);
  }
  total_tokens_ += accepted_tokens;
  tokens_since_save_ += accepted_tokens;
  dirty_ = true;

  if (inv_scale_ >= kRenormThresh) {
    renormalize_locked();
  }
  if (periodic_save_interval > 0u && tokens_since_save_ >= periodic_save_interval && !path_.empty()) {
    try {
      (void)save();
    } catch (...) {
      /* Best-effort periodic telemetry persistence must never throw into a committed step. */
    }
  }
}

void HotSetTracker::record_warmup_batch(uint32_t num_tokens,
                                        const std::vector<HotSetRouteRecord>& records) {
  if (!enabled() || num_tokens == 0u || records.empty()) return;
  renormalize_locked();
  for (const auto& r : records) {
    if (r.layer_id >= num_layers_ || r.expert_id >= num_experts_) continue;
    const size_t gid = static_cast<size_t>(r.layer_id) * num_experts_ + r.expert_id;
    heat_[gid] += 1.0f;
  }
  total_tokens_ += num_tokens;
  tokens_since_save_ += num_tokens;
  dirty_ = true;
}

void HotSetTracker::export_ranked(std::vector<blocks::GpuExpertCache::HotnessEntry>& out_entries,
                                  uint32_t layer_begin,
                                  uint32_t layer_end) const {
  out_entries.clear();
  if (heat_.empty() || num_layers_ == 0 || num_experts_ == 0) return;
  const uint32_t l_end = std::min(layer_end, num_layers_);
  if (layer_begin >= l_end) return;

  const double inv = (inv_scale_ > 0.0) ? (1.0 / inv_scale_) : 1.0;
  out_entries.reserve(static_cast<size_t>(l_end - layer_begin) * num_experts_);
  for (uint32_t l = layer_begin; l < l_end; ++l) {
    const size_t base = static_cast<size_t>(l) * num_experts_;
    for (uint32_t e = 0; e < num_experts_; ++e) {
      const float sc = static_cast<float>(static_cast<double>(heat_[base + e]) * inv);
      if (std::isfinite(sc) && sc > 0.0f) {
        out_entries.push_back({l, e, sc});
      }
    }
  }
  std::sort(out_entries.begin(), out_entries.end(),
            [](const blocks::GpuExpertCache::HotnessEntry& a, const blocks::GpuExpertCache::HotnessEntry& b) {
              if (a.score != b.score) return a.score > b.score;
              if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
              return a.expert_id < b.expert_id;
            });
}

void HotSetTracker::export_skew_aware(std::vector<blocks::GpuExpertCache::HotnessEntry>& out_entries,
                                      uint32_t layer_begin,
                                      uint32_t layer_end,
                                      uint32_t l1_budget,
                                      uint32_t l2_budget,
                                      uint32_t min_l1_per_layer,
                                      uint32_t min_l2_per_layer) const {
  out_entries.clear();
  if (heat_.empty() || num_layers_ == 0 || num_experts_ == 0) return;
  const uint32_t l_end = std::min(layer_end, num_layers_);
  if (layer_begin >= l_end) return;
  const uint32_t n_layers = l_end - layer_begin;

  auto cmp_desc = [](const blocks::GpuExpertCache::HotnessEntry& a,
                     const blocks::GpuExpertCache::HotnessEntry& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
    return a.expert_id < b.expert_id;
  };

  std::vector<blocks::GpuExpertCache::HotnessEntry> all;
  export_ranked(all, layer_begin, l_end);
  if (all.empty()) return;

  if (l1_budget == 0u && l2_budget == 0u) {
    out_entries = std::move(all);
    return;
  }

  /* Group indices into `all` (already globally sorted descending!) per target layer. */
  std::vector<std::vector<size_t>> by_layer(n_layers);
  for (size_t i = 0; i < all.size(); ++i) {
    by_layer[all[i].layer_id - layer_begin].push_back(i);
  }
  std::vector<uint8_t> tier(all.size(), 0u); /* 0 = tail, 1 = L1, 2 = L2 */

  /* Phase 1: L1 VRAM allocation (per-layer minimum floor + global descending heat remainder). */
  std::vector<blocks::GpuExpertCache::HotnessEntry> l1_sel;
  l1_sel.reserve(std::min<size_t>(l1_budget, all.size()));
  if (l1_budget > 0u) {
    const uint32_t eff_min_l1 = std::min(min_l1_per_layer, l1_budget / n_layers);
    for (uint32_t li = 0; li < n_layers; ++li) {
      const auto& idxs = by_layer[li];
      const uint32_t take = std::min<uint32_t>(eff_min_l1, static_cast<uint32_t>(idxs.size()));
      for (uint32_t k = 0; k < take; ++k) {
        const size_t idx = idxs[k];
        tier[idx] = 1u;
        l1_sel.push_back(all[idx]);
      }
    }
    for (size_t i = 0; i < all.size() && l1_sel.size() < l1_budget; ++i) {
      if (tier[i] == 0u) {
        tier[i] = 1u;
        l1_sel.push_back(all[i]);
      }
    }
    std::sort(l1_sel.begin(), l1_sel.end(), cmp_desc);
  }

  /* Phase 2: L2 Pinned RAM allocation (per-layer minimum floor from non-L1 + global descending remainder). */
  std::vector<blocks::GpuExpertCache::HotnessEntry> l2_sel;
  l2_sel.reserve(std::min<size_t>(l2_budget, all.size()));
  if (l2_budget > 0u) {
    const uint32_t eff_min_l2 = std::min(min_l2_per_layer, l2_budget / n_layers);
    for (uint32_t li = 0; li < n_layers; ++li) {
      uint32_t taken = 0u;
      for (size_t idx : by_layer[li]) {
        if (taken >= eff_min_l2) break;
        if (tier[idx] == 0u) {
          tier[idx] = 2u;
          l2_sel.push_back(all[idx]);
          ++taken;
        }
      }
    }
    for (size_t i = 0; i < all.size() && l2_sel.size() < l2_budget; ++i) {
      if (tier[i] == 0u) {
        tier[i] = 2u;
        l2_sel.push_back(all[i]);
      }
    }
    std::sort(l2_sel.begin(), l2_sel.end(), cmp_desc);
  }

  /* Emit [L1_desc | L2_desc | tail_desc] so prewarm_3tier_from_entries fills exact skew-aware tiers
   * while still initializing base_heat priors for every observed expert! */
  out_entries.reserve(all.size());
  out_entries.insert(out_entries.end(), l1_sel.begin(), l1_sel.end());
  out_entries.insert(out_entries.end(), l2_sel.begin(), l2_sel.end());
  for (size_t i = 0; i < all.size(); ++i) {
    if (tier[i] == 0u) out_entries.push_back(all[i]);
  }
}

float HotSetTracker::expert_heat(uint32_t layer_id, uint32_t expert_id) const {
  if (layer_id >= num_layers_ || expert_id >= num_experts_) return 0.0f;
  const double inv = (inv_scale_ > 0.0) ? (1.0 / inv_scale_) : 1.0;
  return static_cast<float>(static_cast<double>(heat_[static_cast<size_t>(layer_id) * num_experts_ + expert_id]) * inv);
}

}  // namespace loom::memory
