#ifndef LOOM_MEMORY_EXPERT_PROMOTION_HPP
#define LOOM_MEMORY_EXPERT_PROMOTION_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace loom::memory {

/* Exception-safe L1 expert promotion planner: pre-allocates scratch buffers before
 * mutating any L1/L2 score or slot metadata so a host std::bad_alloc leaves state untouched. */
inline bool plan_l1_expert_promotions(size_t total_experts,
                                      size_t l1_used,
                                      size_t max_promotes,
                                      float decay,
                                      const uint32_t* hits_host,
                                      const int32_t* l1_key_to_slot,
                                      std::vector<float>& l1_all_scores,
                                      std::vector<float>& l1_slot_score,
                                      uint64_t& l1_hits,
                                      uint64_t& l1_misses,
                                      std::vector<int32_t>& out_hot_l2,
                                      std::vector<uint32_t>& out_victims,
                                      size_t& out_num_v) noexcept {
  out_num_v = 0u;
  try {
    out_hot_l2.clear();
    out_hot_l2.reserve(total_experts);
    out_victims.resize(l1_used);
  } catch (...) {
    out_hot_l2.clear();
    out_victims.clear();
    return false;
  }

  for (size_t g = 0u; g < total_experts; ++g) {
    l1_all_scores[g] *= decay;
    const uint32_t h = hits_host[g];
    const int32_t slot = l1_key_to_slot[g];
    if (h > 0u) {
      l1_all_scores[g] += static_cast<float>(h);
      if (slot >= 0) {
        l1_hits += h;
      } else {
        l1_misses += h;
        out_hot_l2.push_back(static_cast<int32_t>(g));
      }
    }
    if (slot >= 0) {
      l1_slot_score[static_cast<size_t>(slot)] = l1_all_scores[g];
    }
  }
  if (out_hot_l2.empty() || l1_used == 0u || max_promotes == 0u) return true;

  const size_t num_cands = std::min<size_t>(max_promotes, out_hot_l2.size());
  std::partial_sort(out_hot_l2.begin(), out_hot_l2.begin() + static_cast<std::ptrdiff_t>(num_cands),
                    out_hot_l2.end(),
                    [&](int32_t a, int32_t b) { return l1_all_scores[a] > l1_all_scores[b]; });

  std::iota(out_victims.begin(), out_victims.end(), 0u);
  out_num_v = std::min<size_t>(num_cands, out_victims.size());
  std::partial_sort(out_victims.begin(), out_victims.begin() + static_cast<std::ptrdiff_t>(out_num_v),
                    out_victims.end(),
                    [&](uint32_t a, uint32_t b) { return l1_slot_score[a] < l1_slot_score[b]; });
  return true;
}

}  // namespace loom::memory

#endif /* LOOM_MEMORY_EXPERT_PROMOTION_HPP */
