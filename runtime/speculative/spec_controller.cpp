#include "speculative/spec_controller.hpp"

#include <algorithm>
#include <cmath>

namespace loom::speculative {

namespace {

int32_t select_optimal_linear_k(int32_t k_draft,
                                double d_eff,
                                const OnlineVerifyCostModel& cost_model,
                                const auto& prob_at,
                                double& out_pred_matched,
                                bool confidence_head = false) {
  double best_rate = 1.0 / (d_eff + cost_model.predict_verify_ms(1));
  int32_t best_k = 0;
  double cum_p = 1.0;
  double exp_acc = 1.0;
  double best_pm = 0.0;
  for (int32_t k = 1; k <= k_draft; ++k) {
    const double raw_p = prob_at(k - 1);
    if (raw_p < 0.0) break;
    const double pk = confidence_head ? cost_model.confidence_head_probability(raw_p)
                                      : std::clamp(raw_p * cost_model.conf_cal(), 0.0, 1.0);
    cum_p *= pk;
    exp_acc += cum_p;
    const double rate = exp_acc / (d_eff + cost_model.predict_verify_ms(std::min<int32_t>(k + 1, 8)));
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
      best_pm = exp_acc - 1.0;
    }
  }
  out_pred_matched = best_pm;
  return best_k;
}

}  // namespace

// Calibrate sigmoid scores in log-odds space independently of DFly2's
// softmax multiplier. No change to the target logits or acceptance test.
double OnlineVerifyCostModel::confidence_head_probability(double p) const {
  if (!std::isfinite(p) || p <= 0.0) return 0.0;
  if (p >= 1.0) return 1.0;
  return p / (p + (1.0 - p) * std::exp(-head_logit_bias_));
}

void OnlineVerifyCostModel::observe_confidence_head(
    const float* probs, const int32_t* drafts, const int32_t* targets, int32_t count) {
  // Bernoulli log-likelihood gradient on the reachable prefix only.
  double gradient = 0.0;
  for (int32_t j = 0; j < count; ++j) {
    const bool matched = drafts[j] == targets[j];
    if (std::isfinite(probs[j])) {
      gradient += static_cast<double>(matched) - confidence_head_probability(probs[j]);
    }
    if (!matched) break;
  }
  head_logit_bias_ = std::clamp(head_logit_bias_ + 0.08 * gradient, -1.5, 1.5);
}

void OnlineVerifyCostModel::configure_priors(bool is_l3_tiered, uint32_t expert_cache_slots) {
  if (!is_l3_tiered && expert_cache_slots >= 4000u) {
    verify_base_ms_ = 16.0;
    verify_tok_ms_ = 4.5;
  } else if (!is_l3_tiered && expert_cache_slots >= 1200u) {
    verify_base_ms_ = 20.0;
    verify_tok_ms_ = 7.0;
  }
}

void OnlineVerifyCostModel::update(int32_t t_verify,
                                   double verify_ms,
                                   int32_t k_drafted,
                                   uint32_t accepted,
                                   double pred_matched) {
  if (t_verify >= 1 && t_verify <= 8 && verify_ms > 5.0 && verify_ms < 250.0) {
    const double t_f = static_cast<double>(t_verify);
    const double err = verify_ms - predict_verify_ms(t_verify);
    const double denom = 1.0 + t_f * t_f;
    const double lr = (std::fabs(err) > 8.0) ? 0.35 : 0.25;
    verify_base_ms_ = std::clamp(verify_base_ms_ + lr * err / denom, 8.0, 60.0);
    verify_tok_ms_ = std::clamp(verify_tok_ms_ + lr * err * t_f / denom, 0.5, 28.0);
  }
  if (k_drafted >= 1) {
    const double emp_matched = static_cast<double>(static_cast<int32_t>(accepted) - 1);
    if (emp_matched > pred_matched + 0.20) {
      conf_cal_ = std::min(1.15, conf_cal_ + 0.025);
    } else if (emp_matched < pred_matched - 0.20) {
      conf_cal_ = std::max(0.70, conf_cal_ - 0.025);
    }
  }
}

SpecVerifyPlan build_tree_verify_plan(int32_t last_tok,
                                      int32_t base_kv_len,
                                      int32_t k_draft,
                                      double draft_ms,
                                      bool any_dsa_sparse,
                                      const blocks::DFly2TreeCandidates& tree_cands,
                                      const OnlineVerifyCostModel& cost_model) {
  SpecVerifyPlan plan{};
  const double d_eff = std::min(draft_ms, 10.0);

  if (!any_dsa_sparse) {
    /* Greedy Best-First Probability-Optimal Subtree Pruning (T in [1..8], 0-ULP exact):
     * Computes exact cumulative acceptance probability P(u) for all candidate nodes and
     * grows the prefix-closed subtree maximizing E[accepted(T)] / (d_eff + C_verify(T)). */
    constexpr int32_t kMaxTreeT = 8;
    double cum_p[blocks::DFly2TreeCandidates::kMaxCands] = {};
    for (int32_t c = 0; c < tree_cands.num_cands; ++c) {
      const double pc = std::clamp(static_cast<double>(tree_cands.probs[c]) * cost_model.conf_cal(), 0.0, 1.0);
      const int32_t par = tree_cands.parent_idx[c];
      cum_p[c] = (par < 0) ? pc : (cum_p[par] * pc);
    }

    int32_t cand_to_node[blocks::DFly2TreeCandidates::kMaxCands];
    for (int32_t c = 0; c < blocks::DFly2TreeCandidates::kMaxCands; ++c) cand_to_node[c] = -1;

    std::vector<int32_t> sel_toks = {last_tok};
    std::vector<int32_t> sel_par = {-1};
    std::vector<int32_t> sel_dep = {0};
    double exp_acc[kMaxTreeT + 1] = {};
    exp_acc[1] = 1.0;

    int32_t max_built_t = 1;
    for (int32_t sz = 2; sz <= kMaxTreeT; ++sz) {
      int32_t best_c = -1;
      double best_p = 0.0;
      for (int32_t c = 0; c < tree_cands.num_cands; ++c) {
        if (cand_to_node[c] >= 0) continue;
        const int32_t par_c = tree_cands.parent_idx[c];
        const int32_t par_node = (par_c < 0) ? 0 : cand_to_node[par_c];
        if (par_node < 0) continue;
        bool dup = false;
        for (int32_t e = 1; e < static_cast<int32_t>(sel_toks.size()); ++e) {
          if (sel_par[static_cast<size_t>(e)] == par_node &&
              sel_toks[static_cast<size_t>(e)] == tree_cands.token_ids[c]) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        if (cum_p[c] > best_p) {
          best_p = cum_p[c];
          best_c = c;
        }
      }
      if (best_c < 0 || best_p < 0.03) break;
      const int32_t par_c = tree_cands.parent_idx[best_c];
      const int32_t par_node = (par_c < 0) ? 0 : cand_to_node[par_c];
      cand_to_node[best_c] = sz - 1;
      sel_toks.push_back(tree_cands.token_ids[best_c]);
      sel_par.push_back(par_node);
      sel_dep.push_back(tree_cands.depth[best_c]);
      exp_acc[sz] = exp_acc[sz - 1] + best_p;
      max_built_t = sz;
    }

    int32_t best_t = 1;
    double best_rate = 1.0 / (d_eff + cost_model.predict_verify_ms(1));
    for (int32_t t = 2; t <= max_built_t; ++t) {
      const double rate = exp_acc[t] / (d_eff + cost_model.predict_verify_ms(t));
      if (rate > best_rate) {
        best_rate = rate;
        best_t = t;
      }
    }

    plan.T_verify = best_t;
    plan.K = best_t - 1;
    plan.pred_matched = exp_acc[best_t] - 1.0;
    plan.verify_toks.assign(sel_toks.begin(), sel_toks.begin() + best_t);
    plan.verify_parents.assign(sel_par.begin(), sel_par.begin() + best_t);
    plan.verify_depths.assign(sel_dep.begin(), sel_dep.begin() + best_t);
    plan.verify_pos.resize(static_cast<size_t>(best_t));

    bool is_linear = true;
    for (int32_t i = 0; i < best_t; ++i) {
      plan.verify_pos[static_cast<size_t>(i)] = base_kv_len + plan.verify_depths[static_cast<size_t>(i)];
      if (i > 0 && plan.verify_parents[static_cast<size_t>(i)] != i - 1) is_linear = false;
    }
    if (!is_linear) {
      plan.tree_mask = 0ULL;
      for (int32_t q = 0; q < best_t; ++q) {
        int32_t a = q;
        while (a >= 0) {
          plan.tree_mask |= (1ULL << (q * 8 + a));
          a = plan.verify_parents[static_cast<size_t>(a)];
        }
      }
    } else {
      plan.linear_draft_toks.assign(plan.verify_toks.begin() + 1, plan.verify_toks.end());
    }
    return plan;
  }

  /* Sparse long-context (>2048): extract exact depth-5 linear spine from the same DFly2 tree. */
  static constexpr int32_t kSpineIdx[5] = {0, 3, 9, 15, 19};
  const int32_t best_k = select_optimal_linear_k(
      k_draft, d_eff, cost_model,
      [&](int32_t idx) -> double {
        if (idx >= 5) return -1.0;
        const int32_t ci = kSpineIdx[idx];
        return (ci < tree_cands.num_cands) ? static_cast<double>(tree_cands.probs[ci]) : -1.0;
      },
      plan.pred_matched);

  plan.K = best_k;
  plan.T_verify = best_k + 1;
  plan.verify_toks.resize(static_cast<size_t>(plan.T_verify));
  plan.linear_draft_toks.resize(static_cast<size_t>(best_k));
  plan.verify_toks[0] = last_tok;
  for (int32_t j = 0; j < best_k; ++j) {
    const int32_t tok = tree_cands.token_ids[kSpineIdx[j]];
    plan.verify_toks[static_cast<size_t>(j + 1)] = tok;
    plan.linear_draft_toks[static_cast<size_t>(j)] = tok;
  }
  return plan;
}

SpecVerifyPlan build_linear_verify_plan(int32_t last_tok,
                                        int32_t k_draft,
                                        double draft_ms,
                                        bool confidence_gated,
                                        const int32_t* draft_toks,
                                        const float* draft_probs,
                                        const OnlineVerifyCostModel& cost_model,
                                        bool confidence_head) {
  SpecVerifyPlan plan{};
  int32_t k = k_draft;
  if (confidence_gated && k_draft >= 1 && draft_probs) {
    const double d_eff = std::min(draft_ms, 10.0);
    k = select_optimal_linear_k(
        k_draft, d_eff, cost_model,
        [&](int32_t idx) -> double { return static_cast<double>(draft_probs[idx]); },
        plan.pred_matched, confidence_head);
  }
  plan.K = k;
  plan.T_verify = k + 1;
  plan.verify_toks.resize(static_cast<size_t>(plan.T_verify));
  plan.linear_draft_toks.assign(draft_toks, draft_toks + k);
  plan.verify_toks[0] = last_tok;
  for (int32_t j = 0; j < k; ++j) {
    plan.verify_toks[static_cast<size_t>(j + 1)] = draft_toks[j];
  }
  return plan;
}

SpecVerifyOutcome walk_verified_path(const SpecVerifyPlan& plan,
                                     const int32_t* target_preds,
                                     int32_t* out_accepted_tokens) {
  SpecVerifyOutcome out{};
  out.acc_path.reserve(static_cast<size_t>(plan.T_verify));

  if (plan.tree_mask != 0ULL) {
    int32_t cur = 0;
    out.acc_path.push_back(0);
    out_accepted_tokens[out.accepted++] = target_preds[0];
    while (true) {
      const int32_t want = target_preds[static_cast<size_t>(cur)];
      int32_t matched_child = -1;
      for (int32_t c = cur + 1; c < plan.T_verify; ++c) {
        if (plan.verify_parents[static_cast<size_t>(c)] == cur &&
            plan.verify_toks[static_cast<size_t>(c)] == want) {
          matched_child = c;
          break;
        }
      }
      if (matched_child < 0) break;
      if (matched_child != cur + 1) ++out.branch_hits;
      cur = matched_child;
      out.acc_path.push_back(cur);
      out_accepted_tokens[out.accepted++] = target_preds[static_cast<size_t>(cur)];
    }
    return out;
  }

  bool all_matched = true;
  for (int32_t j = 0; j < plan.K; ++j) {
    out.acc_path.push_back(j);
    out_accepted_tokens[out.accepted++] = target_preds[static_cast<size_t>(j)];
    if (target_preds[static_cast<size_t>(j)] != plan.linear_draft_toks[static_cast<size_t>(j)]) {
      all_matched = false;
      break;
    }
  }
  if (all_matched) {
    out.acc_path.push_back(plan.K);
    out_accepted_tokens[out.accepted++] = target_preds[static_cast<size_t>(plan.K)];
  }
  return out;
}

int32_t trim_batch_draft_k(const float* draft_probs,
                           int32_t k_draft,
                           double conf_cal,
                           double min_cum_prob) {
  int32_t keep_k = 0;
  double cum_p = 1.0;
  for (int32_t j = 0; j < k_draft; ++j) {
    cum_p *= std::clamp(static_cast<double>(draft_probs[j]) * conf_cal, 0.0, 1.0);
    if (cum_p >= min_cum_prob) {
      keep_k = j + 1;
    } else {
      break;
    }
  }
  return keep_k;
}

}  // namespace loom::speculative
