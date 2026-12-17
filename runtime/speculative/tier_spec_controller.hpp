#ifndef LOOM_SPECULATIVE_TIER_SPEC_CONTROLLER_HPP
#define LOOM_SPECULATIVE_TIER_SPEC_CONTROLLER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace loom::speculative {

/* ============================================================================
 * Tier-Aware Renewal-Reward Speculative Controller (Loom Shuttle Pillar 2)
 *
 * Solves "Speculative I/O Amplification" in 3-tier heterogeneous MoE paging
 * (L1 VRAM <-> L2 Host RAM <-> L3 NVMe O_DIRECT) via a concave Poisson-Amdahl
 * NVMe concurrency cost model + Dinkelbach renewal-reward optimization:
 *
 *   Key physical duality of batched speculative verification (T = k + 1) on L3:
 *     1. Intra-Layer Queue-Depth Amortization (cold regime, U3_base >> 0):
 *        A layer already stalling on token-0 NVMe I/O piggybacks additional
 *        tokens onto parallel O_DIRECT workers at marginal cost c_L3_sat
 *        (~2.1 ms/expert vs ~5.0 ms/expert at QD=1).
 *     2. Zero-to-One Latency Cliff & Speculative I/O Amplification (warm regime):
 *        When L2 is warm (U3_base ~ 0), a rejected (off-manifold) draft token
 *        wakes idle layers into cold NVMe reads at full QD=1 cliff cost
 *        (c_L3_sat + t_L3_lat ~ 5.0 ms/expert) while contributing 0 reward.
 *
 *   Both regimes unify in ONE closed-form concave L3 latency model across L layers:
 *     C_L3(U_3) = U_3 * c_L3_sat + L * (1 - exp(-U_3 / L)) * t_L3_lat
 *   with exact per-token accepted/rejected miss decomposition:
 *     U_m(k) = mu_{m,base} + sum_{i=1..k} [ q_i * mu_{m,acc} + (1 - q_i) * mu_{m,rej} ]
 *   and Dinkelbach renewal-reward optimal prefix length:
 *     k*(q)  = argmax_{k in 0..K_max} [ G(k) - lambda * C_tier(k) ]
 *   where lambda = E[accepted] / E[step_ms] (ratio of expectations).
 * ============================================================================ */

struct TierSpecConfig {
  bool is_l3_tiered = false;
  uint32_t num_layers = 40;
  uint32_t top_k = 6;
  uint64_t expert_bytes = 18800640ULL; /* 17.93 MiB MXFP4 default */
  double bw_l1_gbps = 954.0;
  double bw_l2_gbps = 52.0;
  double bw_l3_gbps = 6.1;
  bool conf_is_marginal = true; /* true: DSparkConfidenceHead; false: conditional top-1 prob */
  double rej_floor = 2.0;       /* LOOM_TIER_SPEC_REJ_FLOOR: warm L3 tail risk floor */
};

struct TierSpecDecision {
  uint32_t k_opt = 0;
  double pred_raw_matched = 0.0; /* Uncalibrated sum of raw marginal probs over 0..k_opt-1 */
  double pred_cal_matched = 0.0; /* Calibrated sum of survival probs over 0..k_opt-1 */
  double pred_cost_ms = 0.0;
  double lambda_tok_per_ms = 0.0;
};

struct TierSpecObservation {
  uint32_t k_verified = 0;
  uint32_t accepted = 1; /* [1 .. k_verified + 1] */
  double pred_cal_matched = 0.0;
  double pred_cost_ms = 0.0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double l3_io_ms = 0.0; /* Exact wall-clock O_DIRECT L3 read time from ShuttlePager! */
  uint32_t u1_total = 0;
  uint32_t u2_base = 0;
  uint32_t u2_acc_sum = 0;
  uint32_t u2_rej_sum = 0;
  uint32_t u3_base = 0;
  uint32_t u3_acc_sum = 0;
  uint32_t u3_rej_sum = 0;
};

class TierAwareSpecController {
 public:
  void init(const TierSpecConfig& cfg) {
    cfg_ = cfg;
    const double exp_mb = static_cast<double>(cfg.expert_bytes) / 1e6;
    const double raw_l3_ms = cfg.is_l3_tiered ? (exp_mb / std::max(cfg.bw_l3_gbps, 0.5)) : 0.0;

    c_l1_prior_ms_ = exp_mb / std::max(cfg.bw_l1_gbps, 50.0);
    c_l2_prior_ms_ = exp_mb / std::max(cfg.bw_l2_gbps, 5.0);
    /* Split L3 NVMe cost into saturated parallel transfer (0.68x) + per-layer QD=1 latency cliff (0.95x). */
    c_l3_sat_prior_ms_ = 0.68 * raw_l3_ms;
    t_l3_lat_ratio_ = 1.40; /* t_l3_lat = 1.40 * c_l3_sat (~0.95 * raw_l3_ms) */

    c_l1_ms_ = c_l1_prior_ms_;
    c_l2_ms_ = c_l2_prior_ms_;
    c_l3_sat_ms_ = c_l3_sat_prior_ms_;

    const double acts_per_tok = static_cast<double>(cfg.num_layers) * static_cast<double>(cfg.top_k);
    t_draft_ms_ = 9.0;
    t_fixed_ms_ = std::max(4.0, static_cast<double>(cfg.num_layers) * 0.45);

    mu_l1_base_ = acts_per_tok * 0.60;
    mu_l1_step_ = acts_per_tok * 0.45;
    mu_l2_base_ = acts_per_tok * 0.22;
    mu_l2_acc_ = acts_per_tok * 0.18;
    mu_l2_rej_ = acts_per_tok * 0.24;

    if (cfg.is_l3_tiered) {
      mu_l3_base_ = acts_per_tok * 0.12;
      mu_l3_acc_ = acts_per_tok * 0.05;
      mu_l3_rej_ = acts_per_tok * 0.10;
    } else {
      mu_l3_base_ = 0.0;
      mu_l3_acc_ = 0.0;
      mu_l3_rej_ = 0.0;
    }

    conf_bias_ = 0.25; /* Online logistic shift delta in log-odds space (Platt calibration) */
    ema_acc_tokens_ = 0.0;
    ema_step_ms_ = 0.0;
    ema_pred_cost_ms_ = 0.0;
    lambda_tok_per_ms_ = 0.0;
    lambda_model_tok_per_ms_ = 0.0;
    steps_ = 0;
  }

  double predict_l3_ms(double u3) const {
    if (!cfg_.is_l3_tiered || u3 <= 1e-6 || c_l3_sat_ms_ <= 0.0) return 0.0;
    const double L = static_cast<double>(std::max<uint32_t>(cfg_.num_layers, 1u));
    const double active_layers = L * (1.0 - std::exp(-u3 / L));
    const double t_lat = t_l3_lat_ratio_ * c_l3_sat_ms_;
    return u3 * c_l3_sat_ms_ + active_layers * t_lat;
  }

  TierSpecDecision select_optimal_k(uint32_t k_max, const float* raw_conf, size_t n_conf) const {
    TierSpecDecision dec{};
    dec.lambda_tok_per_ms = lambda_tok_per_ms_;
    const uint32_t K = static_cast<uint32_t>(std::min<size_t>(k_max, n_conf));
    if (K == 0 || !raw_conf) {
      dec.k_opt = k_max;
      return dec;
    }

    auto calibrate_prob = [&](double raw_p) -> double {
      const double p = std::clamp(raw_p, 1e-4, 1.0 - 1e-4);
      const double logit = std::log(p / (1.0 - p)) + conf_bias_;
      return std::clamp(1.0 / (1.0 + std::exp(-logit)), 0.01, 0.99);
    };

    double q_raw[16];
    double q_cal[16];
    const uint32_t Kcap = std::min<uint32_t>(K, 16u);
    if (cfg_.conf_is_marginal) {
      double prev_r = 1.0;
      double prev_c = 1.0;
      for (uint32_t i = 0; i < Kcap; ++i) {
        const double r = std::clamp<double>(raw_conf[i], 0.01, 0.99);
        q_raw[i] = std::min(prev_r, r);
        prev_r = q_raw[i];
        const double c = calibrate_prob(r);
        q_cal[i] = std::min(prev_c, c);
        prev_c = q_cal[i];
      }
    } else {
      double prod_r = 1.0;
      double prod_c = 1.0;
      for (uint32_t i = 0; i < Kcap; ++i) {
        const double r = std::clamp<double>(raw_conf[i], 0.01, 0.99);
        prod_r *= r;
        q_raw[i] = prod_r;
        prod_c *= calibrate_prob(r);
        q_cal[i] = prod_c;
      }
    }

    auto predict_cost = [&](double u1, double u2, double u3) -> double {
      const double c12 = std::max(u1 * c_l1_ms_, u2 * c_l2_ms_);
      const double c3 = predict_l3_ms(u3);
      return std::max(1.0, t_draft_ms_ + t_fixed_ms_ + c12 + c3);
    };

    const bool use_dinkelbach = (steps_ >= 2 && lambda_model_tok_per_ms_ > 1e-6);

    double u1 = mu_l1_base_;
    double u2 = mu_l2_base_;
    double u3 = mu_l3_base_;
    double g_cal = 1.0;
    double sum_raw = 0.0;
    double sum_cal = 0.0;

    double best_obj = -1e30;
    uint32_t best_k = 0;
    double best_raw = 0.0;
    double best_cal = 0.0;
    double best_cost = predict_cost(u1, u2, u3);

    for (uint32_t k = 0; k <= Kcap; ++k) {
      const double cost = predict_cost(u1, u2, u3);
      /* Scale-consistent Dinkelbach: lambda_model = E[accepted] / E[C_pred] cancels model scale bias! */
      const double obj = use_dinkelbach ? (g_cal - lambda_model_tok_per_ms_ * cost) : (g_cal / cost);
      if (obj > best_obj) {
        best_obj = obj;
        best_k = k;
        best_raw = sum_raw;
        best_cal = sum_cal;
        best_cost = cost;
      }
      if (k < Kcap) {
        const double qi = q_cal[k];
        sum_raw += q_raw[k];
        sum_cal += qi;
        g_cal += qi;
        u1 += mu_l1_step_;
        u2 += qi * mu_l2_acc_ + (1.0 - qi) * mu_l2_rej_;
        if (cfg_.is_l3_tiered) {
          u3 += qi * mu_l3_acc_ + (1.0 - qi) * mu_l3_rej_;
        }
      }
    }

    dec.k_opt = best_k;
    dec.pred_raw_matched = best_raw;
    dec.pred_cal_matched = best_cal;
    dec.pred_cost_ms = best_cost;
    return dec;
  }

  /*
   * Tree-topology generalization for 2D speculative drafters (e.g., DFly2, DFlash2, Eagle-3):
   * Given M candidate tree nodes ordered by descending survival/acceptance probability
   * (excluding the guaranteed root token 0), selects the optimal node budget m* in [0..m_max]
   * maximizing the same Scale-Consistent Dinkelbach renewal-reward objective under L1/L2/L3 costs.
   */
  TierSpecDecision select_optimal_tree_budget(uint32_t m_max,
                                              const float* sorted_node_probs,
                                              size_t n_nodes) const {
    TierSpecDecision dec{};
    dec.lambda_tok_per_ms = lambda_tok_per_ms_;
    const uint32_t M = static_cast<uint32_t>(std::min<size_t>({m_max, n_nodes, 32u}));
    if (M == 0 || !sorted_node_probs) {
      dec.k_opt = m_max;
      return dec;
    }

    auto calibrate_prob = [&](double raw_p) -> double {
      const double p = std::clamp(raw_p, 1e-4, 1.0 - 1e-4);
      const double logit = std::log(p / (1.0 - p)) + conf_bias_;
      return std::clamp(1.0 / (1.0 + std::exp(-logit)), 0.01, 0.99);
    };
    auto predict_cost = [&](double u1, double u2, double u3) -> double {
      const double c12 = std::max(u1 * c_l1_ms_, u2 * c_l2_ms_);
      const double c3 = predict_l3_ms(u3);
      return std::max(1.0, t_draft_ms_ + t_fixed_ms_ + c12 + c3);
    };

    const bool use_dinkelbach = (steps_ >= 2 && lambda_model_tok_per_ms_ > 1e-6);
    double u1 = mu_l1_base_;
    double u2 = mu_l2_base_;
    double u3 = mu_l3_base_;
    double g_cal = 1.0;
    double sum_raw = 0.0;
    double sum_cal = 0.0;
    double best_obj = -1e30;
    uint32_t best_m = 0;
    double best_raw = 0.0;
    double best_cal = 0.0;
    double best_cost = predict_cost(u1, u2, u3);

    for (uint32_t m = 0; m <= M; ++m) {
      const double cost = predict_cost(u1, u2, u3);
      const double obj = use_dinkelbach ? (g_cal - lambda_model_tok_per_ms_ * cost) : (g_cal / cost);
      if (obj > best_obj) {
        best_obj = obj;
        best_m = m;
        best_raw = sum_raw;
        best_cal = sum_cal;
        best_cost = cost;
      }
      if (m < M) {
        const double r = std::clamp<double>(sorted_node_probs[m], 0.01, 0.99);
        const double qi = calibrate_prob(r);
        sum_raw += r;
        sum_cal += qi;
        g_cal += qi;
        u1 += mu_l1_step_;
        u2 += qi * mu_l2_acc_ + (1.0 - qi) * mu_l2_rej_;
        if (cfg_.is_l3_tiered) {
          u3 += qi * mu_l3_acc_ + (1.0 - qi) * mu_l3_rej_;
        }
      }
    }

    dec.k_opt = best_m;
    dec.pred_raw_matched = best_raw;
    dec.pred_cal_matched = best_cal;
    dec.pred_cost_ms = best_cost;
    return dec;
  }

  void update(const TierSpecObservation& obs) {
    constexpr double kAlpha = 0.22;
    constexpr double kSlowAlpha = 0.16;
    const double step_ms = std::max(1.0, obs.draft_ms + obs.verify_ms);
    const double pred_ms = (obs.pred_cost_ms > 1.0) ? obs.pred_cost_ms : step_ms;
    const uint32_t n_acc_draft = (obs.accepted > 1u) ? (obs.accepted - 1u) : 0u;
    const uint32_t n_rej_draft = (obs.k_verified + 1u > obs.accepted) ? (obs.k_verified + 1u - obs.accepted) : 0u;

    /* 1. Immediately calibrate Poisson-Amdahl L3 unit cost from exact ShuttlePager O_DIRECT wall-clock! */
    const double u2_tot = static_cast<double>(obs.u2_base + obs.u2_acc_sum + obs.u2_rej_sum);
    const double u3_tot = static_cast<double>(obs.u3_base + obs.u3_acc_sum + obs.u3_rej_sum);
    if (cfg_.is_l3_tiered && u3_tot >= 4.0) {
      const double L = static_cast<double>(std::max<uint32_t>(cfg_.num_layers, 1u));
      const double eff_units = u3_tot + t_l3_lat_ratio_ * L * (1.0 - std::exp(-u3_tot / L));
      double obs_l3 = obs.l3_io_ms;
      if (obs_l3 <= 0.5) {
        const double c12_est = std::max(static_cast<double>(obs.u1_total) * c_l1_ms_, u2_tot * c_l2_ms_);
        obs_l3 = std::max(0.0, obs.verify_ms - t_fixed_ms_ - c12_est);
      }
      if (obs_l3 > 1.0) {
        /* obs.l3_io_ms is the exact UNHIDDEN critical-path L3 wait + compute stall (0 overlap double-count!). */
        const double implied_sat = std::clamp(obs_l3 / std::max(eff_units, 1.0), 0.15, 15.0);
        if (steps_ == 0) {
          c_l3_sat_ms_ = implied_sat;
        } else {
          c_l3_sat_ms_ = (1.0 - kAlpha) * c_l3_sat_ms_ + kAlpha * implied_sat;
        }
      }
    }

    if (steps_ == 0) {
      t_draft_ms_ = std::max(0.5, obs.draft_ms);
      ema_acc_tokens_ = static_cast<double>(obs.accepted);
      ema_step_ms_ = step_ms;
      ema_pred_cost_ms_ = pred_ms;
      mu_l2_base_ = static_cast<double>(obs.u2_base);
      if (cfg_.is_l3_tiered) {
        mu_l3_base_ = static_cast<double>(obs.u3_base);
        if (n_acc_draft == 0u) mu_l3_acc_ = 0.70 * mu_l3_base_;
        if (n_rej_draft == 0u) mu_l3_rej_ = std::max(8.0, 1.45 * mu_l3_base_);
      }
    } else {
      const bool warm_shift = (cfg_.is_l3_tiered && u3_tot < 1.0 && step_ms < 0.55 * ema_step_ms_);
      const double a_step = warm_shift ? 0.45 : kSlowAlpha;
      const double a_l3_base = (cfg_.is_l3_tiered && u3_tot < 1.0) ? 0.40 : kAlpha;
      t_draft_ms_ = (1.0 - kAlpha) * t_draft_ms_ + kAlpha * std::max(0.5, obs.draft_ms);
      ema_acc_tokens_ = (1.0 - kSlowAlpha) * ema_acc_tokens_ + kSlowAlpha * static_cast<double>(obs.accepted);
      ema_step_ms_ = (1.0 - a_step) * ema_step_ms_ + a_step * step_ms;
      ema_pred_cost_ms_ = (1.0 - a_step) * ema_pred_cost_ms_ + a_step * pred_ms;
      mu_l2_base_ = (1.0 - kAlpha) * mu_l2_base_ + kAlpha * static_cast<double>(obs.u2_base);
      if (cfg_.is_l3_tiered) {
        mu_l3_base_ = (1.0 - a_l3_base) * mu_l3_base_ + a_l3_base * static_cast<double>(obs.u3_base);
      }
    }
    lambda_tok_per_ms_ = ema_acc_tokens_ / std::max(ema_step_ms_, 1.0);
    lambda_model_tok_per_ms_ = ema_acc_tokens_ / std::max(ema_pred_cost_ms_, 1.0);

    /* 2. Update exact accepted vs rejected per-token L2 & L3 expert counts! */
    const bool zero_l3_step = (cfg_.is_l3_tiered && u3_tot < 1.0);
    if (n_acc_draft > 0u) {
      const double u2a = static_cast<double>(obs.u2_acc_sum) / static_cast<double>(n_acc_draft);
      mu_l2_acc_ = (1.0 - kAlpha) * mu_l2_acc_ + kAlpha * u2a;
      if (cfg_.is_l3_tiered) {
        const double u3a = static_cast<double>(obs.u3_acc_sum) / static_cast<double>(n_acc_draft);
        const double a_l3 = zero_l3_step ? 0.50 : kAlpha;
        mu_l3_acc_ = (1.0 - a_l3) * mu_l3_acc_ + a_l3 * u3a;
      }
    } else if (cfg_.is_l3_tiered && steps_ > 0) {
      const double keep = zero_l3_step ? 0.50 : 0.88;
      mu_l3_acc_ = keep * mu_l3_acc_ + (1.0 - keep) * (0.70 * mu_l3_base_);
    }

    if (n_rej_draft > 0u) {
      const double u2r = static_cast<double>(obs.u2_rej_sum) / static_cast<double>(n_rej_draft);
      mu_l2_rej_ = (1.0 - kAlpha) * mu_l2_rej_ + kAlpha * u2r;
      if (cfg_.is_l3_tiered) {
        const double u3r = static_cast<double>(obs.u3_rej_sum) / static_cast<double>(n_rej_draft);
        const double a_l3r = zero_l3_step ? 0.45 : ((u3r > mu_l3_rej_) ? 0.40 : kAlpha);
        mu_l3_rej_ = (1.0 - a_l3r) * mu_l3_rej_ + a_l3r * u3r;
      }
    } else if (cfg_.is_l3_tiered && steps_ > 0) {
      /* Off-distribution rejected draft tokens carry a mild warm L3 tail risk even when accepted
       * tokens are 100% L1/L2 warm, and amplify L3 misses (> base/accepted rate) when L3 is cold.
       * Decay quickly out of cold-boot L3 spikes so warm G_Spec isn't choked, while lifting rapidly
       * when cold L3 miss pressure rises before the first rejection! */
      const double rej_floor = (std::isfinite(cfg_.rej_floor) && cfg_.rej_floor >= 0.0) ? cfg_.rej_floor : 2.0;
      const double warm_target = std::max({rej_floor, 1.35 * mu_l3_base_, 1.50 * mu_l3_acc_});
      if (mu_l3_base_ >= 4.0 && mu_l3_rej_ < warm_target) {
        mu_l3_rej_ = 0.50 * mu_l3_rej_ + 0.50 * warm_target;
      } else {
        const double keep = zero_l3_step ? 0.72 : 0.90;
        mu_l3_rej_ = keep * mu_l3_rej_ + (1.0 - keep) * warm_target;
      }
    }

    /* 3. Smooth damped online logistic SGD calibration in log-odds space (prevents single-step whiplash!). */
    if (obs.k_verified > 0u) {
      const double err = static_cast<double>(n_acc_draft) - obs.pred_cal_matched;
      const double step = std::clamp(0.18 * err, -0.35, 0.35);
      conf_bias_ = std::clamp(conf_bias_ + step, -0.60, 1.20);
    }

    /* 4. Refine t_fixed_ms and c_l2_ms when L3 is idle. */
    const double c12_est = std::max(static_cast<double>(obs.u1_total) * c_l1_ms_, u2_tot * c_l2_ms_);
    if (!cfg_.is_l3_tiered || u3_tot < 1.0) {
      const double implied_fixed = obs.verify_ms - c12_est;
      if (implied_fixed > 2.0 && implied_fixed < 150.0) {
        t_fixed_ms_ = (1.0 - kSlowAlpha) * t_fixed_ms_ + kSlowAlpha * implied_fixed;
      }
      if (u2_tot >= 80.0 && obs.verify_ms > t_fixed_ms_ + 5.0) {
        const double implied_c2 = (obs.verify_ms - t_fixed_ms_) / u2_tot;
        const double clamped_c2 = std::clamp(implied_c2, 0.50 * c_l2_prior_ms_, 2.2 * c_l2_prior_ms_);
        c_l2_ms_ = (1.0 - kSlowAlpha) * c_l2_ms_ + kSlowAlpha * clamped_c2;
      }
    }

    ++steps_;
  }

  double lambda_tps() const { return lambda_tok_per_ms_ * 1000.0; }
  double conf_cal() const { return conf_bias_; }
  double mu_l3_acc() const { return mu_l3_acc_; }
  double mu_l3_rej() const { return mu_l3_rej_; }
  double c_l2_ms() const { return c_l2_ms_; }
  double c_l3_ms() const { return c_l3_sat_ms_; }

 private:
  TierSpecConfig cfg_{};
  double c_l1_prior_ms_ = 0.02;
  double c_l2_prior_ms_ = 0.36;
  double c_l3_sat_prior_ms_ = 2.10;
  double t_l3_lat_ratio_ = 1.40;
  double c_l1_ms_ = 0.02;
  double c_l2_ms_ = 0.36;
  double c_l3_sat_ms_ = 2.10;

  double t_draft_ms_ = 14.0;
  double t_fixed_ms_ = 36.0;
  double mu_l1_base_ = 144.0;
  double mu_l1_step_ = 108.0;
  double mu_l2_base_ = 52.0;
  double mu_l2_acc_ = 44.0;
  double mu_l2_rej_ = 58.0;
  double mu_l3_base_ = 28.0;
  double mu_l3_acc_ = 12.0;
  double mu_l3_rej_ = 24.0;

  double conf_bias_ = 0.25;
  double ema_acc_tokens_ = 0.0;
  double ema_step_ms_ = 0.0;
  double ema_pred_cost_ms_ = 0.0;
  double lambda_tok_per_ms_ = 0.0;
  double lambda_model_tok_per_ms_ = 0.0;
  uint64_t steps_ = 0;
};

}  // namespace loom::speculative

#endif /* LOOM_SPECULATIVE_TIER_SPEC_CONTROLLER_HPP */
