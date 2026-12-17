#include "sampling/sampler.hpp"

#include "memory/pal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace loom::sampling {

namespace {

inline bool val_id_better(float va, int32_t ia, float vb, int32_t ib) {
  const bool na = std::isnan(va);
  const bool nb = std::isnan(vb);
  if (na != nb) return !na;
  if (na && nb) return ia < ib;
  return (va > vb) || (va == vb && ia < ib);
}

inline bool pair_better(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
  return val_id_better(a.first, a.second, b.first, b.second);
}

/* Build normalized probabilities over descending logits vals[0..n), applying min_p then top_p.
 * Always keeps at least 1 token (cut >= 1). */
void build_filtered_probs(const float* vals,
                          int32_t n,
                          const LoomSamplingParams& sp,
                          double* out_probs,
                          int32_t* out_cut) {
  if (n <= 0) {
    *out_cut = 0;
    return;
  }
  const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
  float mx = -std::numeric_limits<float>::infinity();
  bool any_valid = false;
  for (int32_t i = 0; i < n; ++i) {
    if (!std::isnan(vals[i])) {
      const float s = vals[i] * inv_t;
      if (!any_valid || s > mx) {
        mx = s;
        any_valid = true;
      }
    }
  }
  if (!any_valid) {
    out_probs[0] = 1.0;
    *out_cut = 1;
    return;
  }
  double sum = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    double p = 0.0;
    if (!std::isnan(vals[i])) {
      const float s = vals[i] * inv_t;
      if (std::isinf(mx)) {
        p = (s == mx) ? 1.0 : 0.0;
      } else {
        p = std::exp(static_cast<double>(s - mx));
      }
    }
    out_probs[i] = p;
    sum += p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    out_probs[0] = 1.0;
    *out_cut = 1;
    return;
  }
  const double inv_sum = 1.0 / sum;
  for (int32_t i = 0; i < n; ++i) out_probs[i] *= inv_sum;

  int32_t cut = n;
  /* 1. min_p floor: keep tokens with p_i >= min_p * p_max (p_0 == p_max since descending). */
  if (has_min_p(sp)) {
    const double thresh = static_cast<double>(sp.min_p) * out_probs[0];
    int32_t mp_cut = 1;
    for (int32_t i = 1; i < cut; ++i) {
      if (out_probs[i] >= thresh) {
        mp_cut = i + 1;
      } else {
        break;
      }
    }
    if (mp_cut < cut) {
      cut = mp_cut;
      double ren = 0.0;
      for (int32_t i = 0; i < cut; ++i) ren += out_probs[i];
      if (ren > 0.0) {
        const double inv_r = 1.0 / ren;
        for (int32_t i = 0; i < cut; ++i) out_probs[i] *= inv_r;
      } else {
        out_probs[0] = 1.0;
        cut = 1;
      }
    }
  }

  /* 2. top_p nucleus truncation. */
  if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
    double cum = 0.0;
    int32_t tp_cut = cut;
    for (int32_t i = 0; i < cut; ++i) {
      cum += out_probs[i];
      if (cum >= static_cast<double>(sp.top_p)) {
        tp_cut = i + 1;
        break;
      }
    }
    cut = std::max<int32_t>(tp_cut, 1);
  }

  /* Final exact renormalization over [0..cut) and trim trailing zero-prob masked entries. */
  while (cut > 1 && !(out_probs[cut - 1] > 0.0)) {
    --cut;
  }
  double renorm = 0.0;
  for (int32_t i = 0; i < cut; ++i) renorm += out_probs[i];
  if (renorm > 0.0) {
    const double inv_c = 1.0 / renorm;
    for (int32_t i = 0; i < cut; ++i) out_probs[i] *= inv_c;
  } else {
    out_probs[0] = 1.0;
    cut = 1;
  }
  *out_cut = cut;
}

int32_t draw_from_probs(const int32_t* ids, const double* probs, int32_t cut, uint64_t rng_seed) {
  if (cut <= 0) return 0;
  if (cut == 1) return ids[0];
  std::mt19937_64 rng(rng_seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  double u = uni(rng);
  for (int32_t i = 0; i < cut; ++i) {
    u -= probs[i];
    if (u <= 0.0) return ids[i];
  }
  return ids[cut - 1];
}

int32_t argmax_row_exact(const float* row, int32_t V) {
  int32_t best_id = 0;
  float best_val = row[0];
  for (int32_t i = 1; i < V; ++i) {
    if (val_id_better(row[i], i, best_val, best_id)) {
      best_val = row[i];
      best_id = i;
    }
  }
  return best_id;
}

}  // namespace

bool has_logit_penalties(const LoomSamplingParams& sp) {
  const bool rep = std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f &&
                   sp.repetition_penalty != 1.0f;
  const bool freq = std::isfinite(sp.frequency_penalty) && sp.frequency_penalty != 0.0f;
  const bool pres = std::isfinite(sp.presence_penalty) && sp.presence_penalty != 0.0f;
  return rep || freq || pres;
}

bool has_min_p(const LoomSamplingParams& sp) {
  return std::isfinite(sp.min_p) && sp.min_p > 0.0f && sp.min_p <= 1.0f;
}

void compute_token_logprob(const float* eff_logits,
                           int32_t vocab_size,
                           int32_t chosen_tok,
                           uint32_t top_n,
                           LoomTokenLogprob* out_lp) {
  if (!out_lp) return;
  std::memset(out_lp, 0, sizeof(*out_lp));
  out_lp->token_id = chosen_tok;
  if (!eff_logits || vocab_size <= 0) return;

  const uint32_t want_n = std::min<uint32_t>(top_n, LOOM_MAX_TOP_LOGPROBS);
  float top_vals[LOOM_MAX_TOP_LOGPROBS];
  int32_t top_ids[LOOM_MAX_TOP_LOGPROBS];
  uint32_t n_top = 0u;

  float max_v = -std::numeric_limits<float>::infinity();
  bool any_finite = false;
  uint32_t pos_inf_cnt = 0u;

  for (int32_t i = 0; i < vocab_size; ++i) {
    const float v = eff_logits[i];
    if (std::isnan(v)) continue;
    if (v == std::numeric_limits<float>::infinity()) {
      ++pos_inf_cnt;
    } else if (v > -std::numeric_limits<float>::infinity()) {
      if (!any_finite || v > max_v) {
        max_v = v;
        any_finite = true;
      }
    } else {
      continue; /* -INFINITY (masked token): exclude from finite logprob candidates */
    }
    if (want_n > 0u) {
      if (n_top < want_n || val_id_better(v, i, top_vals[n_top - 1u], top_ids[n_top - 1u])) {
        uint32_t pos = (n_top < want_n) ? n_top++ : (want_n - 1u);
        while (pos > 0u && val_id_better(v, i, top_vals[pos - 1u], top_ids[pos - 1u])) {
          top_vals[pos] = top_vals[pos - 1u];
          top_ids[pos] = top_ids[pos - 1u];
          --pos;
        }
        top_vals[pos] = v;
        top_ids[pos] = i;
      }
    }
  }

  if (pos_inf_cnt > 0u) {
    const float inf_lp = static_cast<float>(-std::log(static_cast<double>(pos_inf_cnt)));
    const float fin_lp = -1e9f;
    const bool chosen_inf = (chosen_tok >= 0 && chosen_tok < vocab_size &&
                             eff_logits[chosen_tok] == std::numeric_limits<float>::infinity());
    out_lp->logprob = chosen_inf ? inf_lp : fin_lp;
    out_lp->num_top_logprobs = n_top;
    for (uint32_t k = 0u; k < n_top; ++k) {
      out_lp->top_logprobs[k].token_id = top_ids[k];
      out_lp->top_logprobs[k].logprob =
          (top_vals[k] == std::numeric_limits<float>::infinity()) ? inf_lp : fin_lp;
    }
    return;
  }

  if (!any_finite) {
    out_lp->logprob = 0.0f;
    out_lp->num_top_logprobs = 0u;
    return;
  }

  double sum_exp = 0.0;
  const double max_d = static_cast<double>(max_v);
  for (int32_t i = 0; i < vocab_size; ++i) {
    const float v = eff_logits[i];
    if (std::isfinite(v)) {
      sum_exp += std::exp(static_cast<double>(v) - max_d);
    }
  }
  const double log_denom = (sum_exp > 0.0 && std::isfinite(sum_exp)) ? (max_d + std::log(sum_exp)) : max_d;

  auto to_clamped_lp = [&](float v) -> float {
    if (!std::isfinite(v)) return -1e9f;
    double lp = static_cast<double>(v) - log_denom;
    if (!std::isfinite(lp)) return -1e9f;
    if (lp > 0.0) lp = 0.0;
    return static_cast<float>(lp);
  };

  if (chosen_tok >= 0 && chosen_tok < vocab_size) {
    out_lp->logprob = to_clamped_lp(eff_logits[chosen_tok]);
  } else {
    out_lp->logprob = -1e9f;
  }
  out_lp->num_top_logprobs = n_top;
  for (uint32_t k = 0u; k < n_top; ++k) {
    out_lp->top_logprobs[k].token_id = top_ids[k];
    out_lp->top_logprobs[k].logprob = to_clamped_lp(top_vals[k]);
  }
}

uint64_t make_seq_seed(uint64_t seq_id) {
  static std::atomic<uint64_t> g_seed_counter{1ULL};
  uint64_t x = g_seed_counter.fetch_add(1ULL, std::memory_order_relaxed) ^
               (seq_id * 0x9E3779B97F4A7C15ULL) ^ pal::monotonic_ns();
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return x ? x : 0x9E3779B97F4A7C15ULL;
}

uint64_t derive_step_seed(const LoomSamplingParams& sp, uint64_t seq_seed, uint64_t step_pos) {
  const uint64_t base_seed =
      (sp.seed != 0ULL) ? sp.seed : (seq_seed != 0ULL ? seq_seed : 0x9E3779B97F4A7C15ULL);
  return base_seed ^ (step_pos * 0xBF58476D1CE4E5B9ULL);
}

const float* apply_penalties_to_row(const float* raw_logits,
                                    int32_t vocab_size,
                                    const LoomSamplingParams& sp,
                                    const int32_t* history_tokens,
                                    size_t history_len,
                                    const int32_t* extra_tokens,
                                    size_t extra_len,
                                    SamplerWorkspace& ws) {
  if (!raw_logits || vocab_size <= 0) return raw_logits;
  if (!has_logit_penalties(sp) || (history_len == 0u && extra_len == 0u)) {
    return raw_logits;
  }

  ws.sorted_history.clear();
  ws.sorted_history.reserve(history_len + extra_len);
  if (history_tokens && history_len > 0u) {
    for (size_t i = 0; i < history_len; ++i) {
      const int32_t t = history_tokens[i];
      if (t >= 0 && t < vocab_size) ws.sorted_history.push_back(t);
    }
  }
  if (extra_tokens && extra_len > 0u) {
    for (size_t i = 0; i < extra_len; ++i) {
      const int32_t t = extra_tokens[i];
      if (t >= 0 && t < vocab_size) ws.sorted_history.push_back(t);
    }
  }
  if (ws.sorted_history.empty()) return raw_logits;

  std::sort(ws.sorted_history.begin(), ws.sorted_history.end());
  ws.history_counts.clear();
  int32_t cur_tok = ws.sorted_history[0];
  int32_t cur_cnt = 1;
  for (size_t i = 1; i < ws.sorted_history.size(); ++i) {
    if (ws.sorted_history[i] == cur_tok) {
      ++cur_cnt;
    } else {
      ws.history_counts.emplace_back(cur_tok, cur_cnt);
      cur_tok = ws.sorted_history[i];
      cur_cnt = 1;
    }
  }
  ws.history_counts.emplace_back(cur_tok, cur_cnt);

  ws.penalized_logits.resize(static_cast<size_t>(vocab_size));
  std::memcpy(ws.penalized_logits.data(), raw_logits, static_cast<size_t>(vocab_size) * sizeof(float));

  const bool use_rep = std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f &&
                       sp.repetition_penalty != 1.0f;
  const bool use_freq = std::isfinite(sp.frequency_penalty) && sp.frequency_penalty != 0.0f;
  const bool use_pres = std::isfinite(sp.presence_penalty) && sp.presence_penalty != 0.0f;

  float* dst = ws.penalized_logits.data();
  for (const auto& [tok, cnt] : ws.history_counts) {
    float v = dst[tok];
    if (!std::isfinite(v)) continue;
    if (use_rep) {
      v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
    }
    if (use_freq || use_pres) {
      v -= sp.frequency_penalty * static_cast<float>(cnt) + sp.presence_penalty;
    }
    dst[tok] = v;
  }
  return dst;
}

const float* apply_penalties_and_mask_to_row(const float* raw_logits,
                                             int32_t vocab_size,
                                             const LoomSamplingParams& sp,
                                             const int32_t* history_tokens,
                                             size_t history_len,
                                             const int32_t* extra_tokens,
                                             size_t extra_len,
                                             const uint64_t* allowed_bitset,
                                             size_t bitset_words,
                                             SamplerWorkspace& ws,
                                             bool* out_all_masked) {
  if (out_all_masked) *out_all_masked = false;
  const float* row = apply_penalties_to_row(
      raw_logits, vocab_size, sp, history_tokens, history_len, extra_tokens, extra_len, ws);
  if (!row || vocab_size <= 0 || !allowed_bitset || bitset_words == 0u) {
    return row;
  }

  auto is_allowed = [&](int32_t tok) -> bool {
    const size_t w = static_cast<size_t>(tok) >> 6;
    return (w < bitset_words) && (((allowed_bitset[w] >> (tok & 63)) & 1ULL) != 0ULL);
  };

  bool any_allowed_valid = false;
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (is_allowed(i) && !std::isnan(row[i]) && row[i] > -std::numeric_limits<float>::infinity()) {
      any_allowed_valid = true;
      break;
    }
  }
  if (!any_allowed_valid) {
    if (out_all_masked) *out_all_masked = true;
    return nullptr;
  }

  if (row != ws.penalized_logits.data()) {
    ws.penalized_logits.resize(static_cast<size_t>(vocab_size));
    std::memcpy(ws.penalized_logits.data(), row, static_cast<size_t>(vocab_size) * sizeof(float));
  }
  float* dst = ws.penalized_logits.data();
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int32_t i = 0; i < vocab_size; ++i) {
    if (!is_allowed(i)) {
      dst[i] = neg_inf;
    }
  }
  return dst;
}

int32_t sample_from_sorted_topk(const int32_t* topk_ids,
                                const float* topk_vals,
                                int32_t k,
                                const LoomSamplingParams& sp,
                                uint64_t rng_seed) {
  if (!topk_ids || !topk_vals || k <= 0) return 0;
  if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f || k == 1) return topk_ids[0];
  if (k <= 64) {
    double probs[64] = {};
    int32_t cut = k;
    build_filtered_probs(topk_vals, k, sp, probs, &cut);
    return draw_from_probs(topk_ids, probs, cut, rng_seed);
  }
  std::vector<double> probs(static_cast<size_t>(k), 0.0);
  int32_t cut = k;
  build_filtered_probs(topk_vals, k, sp, probs.data(), &cut);
  return draw_from_probs(topk_ids, probs.data(), cut, rng_seed);
}

int32_t sample_from_logits_row(const float* raw_logits,
                               int32_t vocab_size,
                               const LoomSamplingParams& sp,
                               uint64_t rng_seed,
                               const int32_t* history_tokens,
                               size_t history_len,
                               const int32_t* extra_tokens,
                               size_t extra_len,
                               SamplerWorkspace& ws,
                               const uint64_t* allowed_bitset,
                               size_t bitset_words,
                               LoomTokenLogprob* out_logprob,
                               bool* out_all_masked) {
  if (out_all_masked) *out_all_masked = false;
  if (!raw_logits || vocab_size <= 0) return -1;
  bool all_masked = false;
  const float* row = apply_penalties_and_mask_to_row(
      raw_logits, vocab_size, sp, history_tokens, history_len, extra_tokens, extra_len,
      allowed_bitset, bitset_words, ws, &all_masked);
  if (all_masked || !row) {
    if (out_all_masked) *out_all_masked = true;
    return -1;
  }

  auto finalize = [&](int32_t picked) -> int32_t {
    if (out_logprob && want_logprobs(sp)) {
      compute_token_logprob(row, vocab_size, picked, sp.top_logprobs, out_logprob);
    }
    return picked;
  };

  if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f) {
    return finalize(argmax_row_exact(row, vocab_size));
  }

  const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
  const int32_t tk = (sp.top_k > 0 && sp.top_k < vocab_size) ? sp.top_k : vocab_size;
  const bool use_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f);
  const bool use_min_p = has_min_p(sp);

  /* Fast O(V) zero-sort path for full-vocab temperature sampling (top_k == 0, no top_p/min_p). */
  if (tk == vocab_size && !use_top_p && !use_min_p) {
    float mx = -std::numeric_limits<float>::infinity();
    bool any_valid = false;
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (!std::isnan(row[i])) {
        const float s = row[i] * inv_t;
        if (!any_valid || s > mx) {
          mx = s;
          any_valid = true;
        }
      }
    }
    if (!any_valid) return finalize(0);
    ws.probs.resize(static_cast<size_t>(vocab_size));
    double sum = 0.0;
    int32_t last_pos_idx = 0;
    for (int32_t i = 0; i < vocab_size; ++i) {
      double p = 0.0;
      if (!std::isnan(row[i]) && row[i] > -std::numeric_limits<float>::infinity()) {
        const float s = row[i] * inv_t;
        p = std::isinf(mx) ? ((s == mx) ? 1.0 : 0.0) : std::exp(static_cast<double>(s - mx));
      }
      ws.probs[static_cast<size_t>(i)] = p;
      if (p > 0.0) last_pos_idx = i;
      sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) return finalize(argmax_row_exact(row, vocab_size));
    const double inv_sum = 1.0 / sum;
    std::mt19937_64 rng(rng_seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng);
    int32_t picked = last_pos_idx;
    for (int32_t i = 0; i < vocab_size; ++i) {
      const double pi = ws.probs[static_cast<size_t>(i)];
      if (pi <= 0.0) continue;
      u -= pi * inv_sum;
      if (u <= 0.0) {
        picked = i;
        break;
      }
    }
    return finalize(picked);
  }

  /* Fast O(V) zero-full-sort path for full-vocab min_p (with or without top_p):
   * any token passing p_i >= min_p * p_max MUST satisfy s_i - mx >= log(min_p). */
  if (tk == vocab_size && use_min_p) {
    float mx = -std::numeric_limits<float>::infinity();
    bool any_valid = false;
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (!std::isnan(row[i])) {
        const float s = row[i] * inv_t;
        if (!any_valid || s > mx) {
          mx = s;
          any_valid = true;
        }
      }
    }
    if (!any_valid) return finalize(0);
    if (std::isinf(mx)) {
      return finalize(argmax_row_exact(row, vocab_size));
    }
    const double log_min_p = std::log(static_cast<double>(sp.min_p));
    const double scaled_thresh = static_cast<double>(mx) + log_min_p - 1e-6;
    ws.pairs.clear();
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (!std::isnan(row[i]) && row[i] > -std::numeric_limits<float>::infinity() &&
          static_cast<double>(row[i] * inv_t) >= scaled_thresh) {
        ws.pairs.emplace_back(row[i], i);
      }
    }
    if (!ws.pairs.empty()) {
      std::sort(ws.pairs.begin(), ws.pairs.end(), pair_better);
      const int32_t nh = static_cast<int32_t>(ws.pairs.size());
      ws.tmp_vals.resize(static_cast<size_t>(nh));
      ws.tmp_ids.resize(static_cast<size_t>(nh));
      for (int32_t i = 0; i < nh; ++i) {
        ws.tmp_vals[static_cast<size_t>(i)] = ws.pairs[static_cast<size_t>(i)].first;
        ws.tmp_ids[static_cast<size_t>(i)] = ws.pairs[static_cast<size_t>(i)].second;
      }
      ws.probs.resize(static_cast<size_t>(nh));
      int32_t cut = nh;
      build_filtered_probs(ws.tmp_vals.data(), nh, sp, ws.probs.data(), &cut);
      return finalize(draw_from_probs(ws.tmp_ids.data(), ws.probs.data(), cut, rng_seed));
    }
  }

  /* Fast O(V) exact threshold-prefix path for full-vocab nucleus sampling (top_k == 0, 0 < top_p < 1):
   * every token with (row[i]*inv_t >= mx - 20.0f) strictly precedes every excluded token. */
  if (tk == vocab_size && use_top_p && !use_min_p) {
    float mx = -std::numeric_limits<float>::infinity();
    bool any_valid = false;
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (!std::isnan(row[i])) {
        const float s = row[i] * inv_t;
        if (!any_valid || s > mx) {
          mx = s;
          any_valid = true;
        }
      }
    }
    if (!any_valid) return finalize(0);
    if (std::isinf(mx)) {
      return finalize(argmax_row_exact(row, vocab_size));
    }
    const float hot_thresh = mx - 20.0f;
    double sum_all = 0.0;
    ws.pairs.clear();
    for (int32_t i = 0; i < vocab_size; ++i) {
      if (std::isnan(row[i]) || row[i] == -std::numeric_limits<float>::infinity()) continue;
      const float s = row[i] * inv_t;
      sum_all += std::exp(static_cast<double>(s - mx));
      if (s >= hot_thresh) {
        ws.pairs.emplace_back(row[i], i);
      }
    }
    const double inv_sum = (sum_all > 0.0 && std::isfinite(sum_all)) ? (1.0 / sum_all) : 0.0;
    if (!ws.pairs.empty() && inv_sum > 0.0) {
      std::sort(ws.pairs.begin(), ws.pairs.end(), pair_better);
      const size_t nh = ws.pairs.size();
      ws.probs.resize(nh);
      double cum = 0.0;
      size_t cut = 0;
      for (size_t i = 0; i < nh; ++i) {
        const double p = std::exp(static_cast<double>(ws.pairs[i].first * inv_t - mx)) * inv_sum;
        ws.probs[i] = p;
        cum += p;
        if (cum >= static_cast<double>(sp.top_p)) {
          cut = i + 1u;
          break;
        }
      }
      if (cut > 0u) {
        double renorm = 0.0;
        for (size_t i = 0; i < cut; ++i) renorm += ws.probs[i];
        const double inv_ren = (renorm > 0.0) ? (1.0 / renorm) : 0.0;
        std::mt19937_64 rng(rng_seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double u = uni(rng);
        int32_t picked = ws.pairs[cut - 1u].second;
        for (size_t i = 0; i < cut; ++i) {
          u -= ws.probs[i] * inv_ren;
          if (u <= 0.0) {
            picked = ws.pairs[i].second;
            break;
          }
        }
        return finalize(picked);
      }
    }
  }

  /* General exact flat-pair path (top_k > 0 or flat-distribution top_p fallback). */
  ws.pairs.resize(static_cast<size_t>(vocab_size));
  for (int32_t i = 0; i < vocab_size; ++i) {
    ws.pairs[static_cast<size_t>(i)] = {row[i], i};
  }
  if (tk < vocab_size) {
    std::nth_element(ws.pairs.begin(), ws.pairs.begin() + tk, ws.pairs.end(), pair_better);
  }
  std::sort(ws.pairs.begin(), ws.pairs.begin() + tk, pair_better);

  ws.tmp_vals.resize(static_cast<size_t>(tk));
  ws.tmp_ids.resize(static_cast<size_t>(tk));
  for (int32_t i = 0; i < tk; ++i) {
    ws.tmp_vals[static_cast<size_t>(i)] = ws.pairs[static_cast<size_t>(i)].first;
    ws.tmp_ids[static_cast<size_t>(i)] = ws.pairs[static_cast<size_t>(i)].second;
  }
  ws.probs.resize(static_cast<size_t>(tk));
  int32_t cut = tk;
  build_filtered_probs(ws.tmp_vals.data(), tk, sp, ws.probs.data(), &cut);
  return finalize(draw_from_probs(ws.tmp_ids.data(), ws.probs.data(), cut, rng_seed));
}

uint32_t verify_spec_rows(const float* logits_all,
                          const int32_t* topk_ids_all,
                          const float* topk_vals_all,
                          int32_t topk_stride,
                          int32_t vocab_size,
                          const LoomSamplingParams& sp,
                          uint64_t seq_seed,
                          int32_t start_pos,
                          int32_t actual_k,
                          const int32_t* verify_toks,
                          const int32_t* history_tokens,
                          size_t history_len,
                          int32_t* out_accepted_tokens,
                          SamplerWorkspace& ws,
                          LoomTokenLogprob* out_logprobs) {
  const bool need_lp = (out_logprobs != nullptr) && want_logprobs(sp);
  const bool use_topk = (!need_lp && topk_ids_all != nullptr && topk_vals_all != nullptr && topk_stride > 0 &&
                         std::isfinite(sp.temperature) && sp.temperature > 0.0f &&
                         !has_logit_penalties(sp));

  auto sample_row = [&](int32_t row_idx) -> int32_t {
    const uint64_t rng_seed = derive_step_seed(sp, seq_seed, static_cast<uint64_t>(start_pos + row_idx + 1));
    if (use_topk) {
      const int32_t* rids = topk_ids_all + static_cast<size_t>(row_idx) * static_cast<size_t>(topk_stride);
      const float* rvals = topk_vals_all + static_cast<size_t>(row_idx) * static_cast<size_t>(topk_stride);
      return sample_from_sorted_topk(rids, rvals, topk_stride, sp, rng_seed);
    }
    const float* row = logits_all + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab_size);
    return sample_from_logits_row(row, vocab_size, sp, rng_seed, history_tokens, history_len,
                                  verify_toks, static_cast<size_t>(row_idx + 1), ws,
                                  nullptr, 0u, need_lp ? &out_logprobs[row_idx] : nullptr);
  };

  uint32_t matched = 0u;
  for (int32_t j = 0; j < actual_k; ++j) {
    const int32_t picked = sample_row(j);
    out_accepted_tokens[j] = picked;
    if (picked == verify_toks[j + 1]) {
      ++matched;
    } else {
      break;
    }
  }
  if (static_cast<int32_t>(matched) == actual_k) {
    out_accepted_tokens[actual_k] = sample_row(actual_k);
  }
  return matched + 1u;
}

}  // namespace loom::sampling
