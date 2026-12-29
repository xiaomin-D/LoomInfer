#ifndef LOOM_SPECULATIVE_SPEC_CONTROLLER_HPP
#define LOOM_SPECULATIVE_SPEC_CONTROLLER_HPP

#include "speculative/dfly2_drafter.hpp"

#include <cstdint>
#include <vector>

namespace loom::speculative {

/* ============================================================================
 * Model-Agnostic Speculative Verification Cost Model & Tree/Linear Planner
 *
 * Implements:
 *   1. Online 2-parameter Normalized-LMS verification latency predictor:
 *        C_verify(T) = verify_base_ms + T * verify_tok_ms
 *      plus multiplicative confidence calibration `conf_cal`.
 *   2. Greedy best-first probability-optimal dynamic subtree pruning (T <= 8)
 *      maximizing E[accepted(T)] / (d_eff + C_verify(T)) for 0-ULP exact tree spec.
 *   3. Confidence-gated linear chain pruning (for sparse long-context or linear drafter).
 *   4. Exact greedy tree path walk and linear chain acceptance verification.
 * ============================================================================ */

class OnlineVerifyCostModel {
 public:
  void configure_priors(bool is_l3_tiered, uint32_t expert_cache_slots);

  double predict_verify_ms(int32_t t) const {
    return verify_base_ms_ + static_cast<double>(t) * verify_tok_ms_;
  }

  double conf_cal() const { return conf_cal_; }
  double verify_base_ms() const { return verify_base_ms_; }
  double verify_tok_ms() const { return verify_tok_ms_; }

  double confidence_head_probability(double p) const;
  void observe_confidence_head(const float* probs, const int32_t* drafts,
                               const int32_t* targets, int32_t count);

  void update(int32_t t_verify,
              double verify_ms,
              int32_t k_drafted,
              uint32_t accepted,
              double pred_matched);

 private:
  double head_logit_bias_ = 0.0;
  double conf_cal_ = 0.96;
  double verify_base_ms_ = 20.0;
  double verify_tok_ms_ = 12.0;
};

struct SpecVerifyPlan {
  int32_t T_verify = 1;
  int32_t K = 0;
  double pred_matched = 0.0;
  uint64_t tree_mask = 0ULL;
  std::vector<int32_t> verify_toks;
  std::vector<int32_t> verify_pos;
  std::vector<int32_t> verify_parents;
  std::vector<int32_t> verify_depths;
  std::vector<int32_t> linear_draft_toks;
};

struct SpecVerifyOutcome {
  uint32_t accepted = 0;
  std::vector<int32_t> acc_path;
  uint64_t branch_hits = 0;
};

SpecVerifyPlan build_tree_verify_plan(int32_t last_tok,
                                      int32_t base_kv_len,
                                      int32_t k_draft,
                                      double draft_ms,
                                      bool any_dsa_sparse,
                                      const blocks::DFly2TreeCandidates& tree_cands,
                                      const OnlineVerifyCostModel& cost_model);

SpecVerifyPlan build_linear_verify_plan(int32_t last_tok,
                                        int32_t k_draft,
                                        double draft_ms,
                                        bool confidence_gated,
                                        const int32_t* draft_toks,
                                        const float* draft_probs,
                                        const OnlineVerifyCostModel& cost_model,
                                        bool confidence_head = false);

SpecVerifyOutcome walk_verified_path(const SpecVerifyPlan& plan,
                                     const int32_t* target_preds,
                                     int32_t* out_accepted_tokens);

int32_t trim_batch_draft_k(const float* draft_probs,
                           int32_t k_draft,
                           double conf_cal,
                           double min_cum_prob = 0.45);

}  // namespace loom::speculative

#endif /* LOOM_SPECULATIVE_SPEC_CONTROLLER_HPP */
