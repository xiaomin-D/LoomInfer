#include "speculative/spec_controller.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                       \
      ++g_failures;                                                                                \
      return;                                                                                      \
    }                                                                                              \
  } while (0)

void test_sigmoid_planner() {
  using namespace loom::speculative;
  OnlineVerifyCostModel cm;
  cm.configure_priors(false, 5000u);
  const int32_t drafts[] = {1, 2, 3, 4, 5, 6, 7};
  const float p[] = {0.70f, 0.70f, 0.70f, 0.70f, 0.70f, 0.70f, 0.70f};
  auto plan = [&](bool head) {
    return build_linear_verify_plan(0, 7, 1.5, true, drafts, p, cm, head);
  };
  const int legacy = plan(false).K;
  const int initial = plan(true).K;
  CHECK(initial > 0 && initial < 7, "moderate head scores trim the initial draft");
  for (int i = 0; i < 24; ++i) {
    const auto chosen = plan(true);
    cm.observe_confidence_head(p, drafts, drafts, chosen.K < 7 ? chosen.K + 1 : 7);
  }
  CHECK(plan(true).K > initial, "observed bonus matches increase planned depth");
  CHECK(plan(false).K == legacy && cm.conf_cal() == 0.96, "softmax calibration is isolated");
  const int32_t mismatch[] = {0, 2, 3, 4, 5, 6, 7};
  for (int i = 0; i < 80; ++i) cm.observe_confidence_head(p, drafts, mismatch, 7);
  CHECK(plan(true).K < initial, "first rejection censors later predictions");
  CHECK(cm.confidence_head_probability(0.0) == 0.0 && cm.confidence_head_probability(1.0) == 1.0,
        "odds calibration preserves endpoints");
  CHECK(build_linear_verify_plan(0, 7, 1.5, false, drafts, p, cm, true).K == 7,
        "fixed depth bypasses calibration");
}

void test_online_verify_cost_model() {
  using namespace loom::speculative;

  OnlineVerifyCostModel cm;
  /* Default L3-tiered priors */
  CHECK(std::fabs(cm.verify_base_ms() - 20.0) < 1e-9, "default verify_base_ms");
  CHECK(std::fabs(cm.verify_tok_ms() - 12.0) < 1e-9, "default verify_tok_ms");
  CHECK(std::fabs(cm.predict_verify_ms(4) - (20.0 + 4.0 * 12.0)) < 1e-9, "affine verify prediction");

  /* Resident cache priors */
  OnlineVerifyCostModel mid_cm;
  mid_cm.configure_priors(/*is_l3_tiered=*/false, /*expert_cache_slots=*/2000u);
  CHECK(std::fabs(mid_cm.verify_base_ms() - 20.0) < 1e-9, "mid-cache base prior");
  CHECK(std::fabs(mid_cm.verify_tok_ms() - 7.0) < 1e-9, "mid-cache tok prior");

  OnlineVerifyCostModel hi_cm;
  hi_cm.configure_priors(/*is_l3_tiered=*/false, /*expert_cache_slots=*/4096u);
  CHECK(std::fabs(hi_cm.verify_base_ms() - 16.0) < 1e-9, "large-cache base prior");
  CHECK(std::fabs(hi_cm.verify_tok_ms() - 4.5) < 1e-9, "large-cache tok prior");

  /* LMS update adapts toward observed faster latency and adjusts conf_cal upward/downward within bounds. */
  const double before_pred = hi_cm.predict_verify_ms(5);
  const double before_cal = hi_cm.conf_cal();
  hi_cm.update(/*t_verify=*/5, /*verify_ms=*/22.0, /*k_drafted=*/4, /*accepted=*/5u, /*pred_matched=*/2.0);
  CHECK(hi_cm.predict_verify_ms(5) < before_pred, "LMS update lowers prediction when observed < predicted");
  CHECK(hi_cm.conf_cal() > before_cal, "under-predicted acceptance increases conf_cal");

  /* Clamping invariants across extreme repeated updates */
  for (int i = 0; i < 100; ++i) {
    hi_cm.update(8, 240.0, 5, 1u, 4.5);
  }
  CHECK(hi_cm.verify_base_ms() >= 8.0 && hi_cm.verify_base_ms() <= 60.0, "verify_base_ms clamped");
  CHECK(hi_cm.verify_tok_ms() >= 0.5 && hi_cm.verify_tok_ms() <= 28.0, "verify_tok_ms clamped");
  CHECK(std::fabs(hi_cm.conf_cal() - 0.70) < 1e-9, "conf_cal floor clamped at 0.70");

  for (int i = 0; i < 100; ++i) {
    hi_cm.update(1, 6.0, 5, 6u, 0.5);
  }
  CHECK(std::fabs(hi_cm.conf_cal() - 1.15) < 1e-9, "conf_cal ceiling clamped at 1.15");

  /* Outliers (verify_ms <= 5 or >= 250, t_verify == 0) must not perturb latency model. */
  const double base_snap = hi_cm.verify_base_ms();
  const double tok_snap = hi_cm.verify_tok_ms();
  hi_cm.update(0, 50.0, 0, 1u, 0.0);
  hi_cm.update(4, 2.0, 0, 1u, 0.0);
  hi_cm.update(4, 500.0, 0, 1u, 0.0);
  CHECK(hi_cm.verify_base_ms() == base_snap && hi_cm.verify_tok_ms() == tok_snap,
        "outlier latency observations must be ignored");

  std::printf("[PASS] test_online_verify_cost_model\n");
}

void test_tree_verify_plan_branching_dedup_and_pruning() {
  using namespace loom::speculative;
  using loom::blocks::DFly2TreeCandidates;

  OnlineVerifyCostModel fast_cm;
  fast_cm.configure_priors(/*is_l3_tiered=*/false, /*expert_cache_slots=*/5000u);

  /* 1. Multi-branch candidate tree (depth 1 has 2 strong branches + 1 duplicate sibling to test dedup):
   *    root (node 0, last_tok=100)
   *      ├── c0: tok=200 (p=0.70, depth=1, par=-1)
   *      │     ├── c2: tok=300 (p=0.80, depth=2, par=0) -> cum=0.56
   *      │     └── c3: tok=301 (p=0.50, depth=2, par=0) -> cum=0.35
   *      ├── c1: tok=201 (p=0.60, depth=1, par=-1)
   *      │     └── c4: tok=400 (p=0.85, depth=2, par=1) -> cum=0.51
   *      └── c5: tok=200 (p=0.99, depth=1, par=-1) -- DUPLICATE of c0 under same parent! Must be deduplicated!
   */
  DFly2TreeCandidates cands{};
  cands.num_cands = 6;
  const int32_t tids[6] = {200, 201, 300, 301, 400, 200};
  const float probs[6] = {0.70f, 0.60f, 0.80f, 0.50f, 0.85f, 0.99f};
  const int32_t pars[6] = {-1, -1, 0, 0, 1, -1};
  const int32_t deps[6] = {1, 1, 2, 2, 2, 1};
  for (int i = 0; i < 6; ++i) {
    cands.token_ids[i] = tids[i];
    cands.probs[i] = probs[i];
    cands.parent_idx[i] = pars[i];
    cands.depth[i] = deps[i];
  }

  const int32_t base_kv = 128;
  const SpecVerifyPlan plan = build_tree_verify_plan(
      /*last_tok=*/100, base_kv, /*k_draft=*/5, /*draft_ms=*/2.0,
      /*any_dsa_sparse=*/false, cands, fast_cm);

  CHECK(plan.T_verify >= 3 && plan.T_verify <= 8, "branching tree must select 3..8 nodes");
  CHECK(plan.K == plan.T_verify - 1, "K must equal T_verify - 1");
  CHECK(plan.tree_mask != 0ULL, "non-linear branching plan must set non-zero tree_mask");
  CHECK(plan.verify_toks[0] == 100 && plan.verify_parents[0] == -1 && plan.verify_depths[0] == 0,
        "root node must be anchor token at depth 0");

  /* Verify exact ancestor mask invariant and sibling isolation + deduplication! */
  for (int32_t q = 0; q < plan.T_verify; ++q) {
    CHECK(plan.verify_pos[static_cast<size_t>(q)] == base_kv + plan.verify_depths[static_cast<size_t>(q)],
          "verify_pos must equal base_kv + depth");
    /* Every node attends to itself and its ancestors ONLY. */
    uint64_t expected_row = 0ULL;
    int32_t a = q;
    while (a >= 0) {
      expected_row |= (1ULL << a);
      a = plan.verify_parents[static_cast<size_t>(a)];
    }
    const uint64_t actual_row = (plan.tree_mask >> (q * 8)) & 0xFFULL;
    CHECK(actual_row == expected_row, "tree_mask row must match exact ancestor chain");
    for (int32_t r = q + 1; r < plan.T_verify; ++r) {
      const bool same_parent = (plan.verify_parents[static_cast<size_t>(q)] == plan.verify_parents[static_cast<size_t>(r)]);
      const bool same_tok = (plan.verify_toks[static_cast<size_t>(q)] == plan.verify_toks[static_cast<size_t>(r)]);
      CHECK(!(same_parent && same_tok), "duplicate (parent, token_id) siblings must be deduplicated");
    }
  }

  /* 2. Pure linear high-confidence chain -> tree_mask == 0ULL and linear_draft_toks populated! */
  DFly2TreeCandidates lin_cands{};
  lin_cands.num_cands = 4;
  for (int i = 0; i < 4; ++i) {
    lin_cands.token_ids[i] = 500 + i;
    lin_cands.probs[i] = 0.95f;
    lin_cands.parent_idx[i] = i - 1;
    lin_cands.depth[i] = i + 1;
  }
  const SpecVerifyPlan lin_plan = build_tree_verify_plan(
      /*last_tok=*/499, base_kv, /*k_draft=*/4, /*draft_ms=*/2.0,
      /*any_dsa_sparse=*/false, lin_cands, fast_cm);
  CHECK(lin_plan.T_verify == 5 && lin_plan.K == 4, "high-confidence linear chain keeps all 4 draft tokens");
  CHECK(lin_plan.tree_mask == 0ULL, "linear chain must leave tree_mask == 0");
  CHECK(lin_plan.linear_draft_toks.size() == 4u && lin_plan.linear_draft_toks[0] == 500 &&
            lin_plan.linear_draft_toks[3] == 503,
        "linear_draft_toks must match chain tokens");

  /* 3. All near-zero probabilities must prune down to T_verify == 1, K == 0! */
  DFly2TreeCandidates junk_cands{};
  junk_cands.num_cands = 3;
  for (int i = 0; i < 3; ++i) {
    junk_cands.token_ids[i] = 700 + i;
    junk_cands.probs[i] = 0.01f;
    junk_cands.parent_idx[i] = -1;
    junk_cands.depth[i] = 1;
  }
  const SpecVerifyPlan pruned = build_tree_verify_plan(
      /*last_tok=*/10, base_kv, /*k_draft=*/3, /*draft_ms=*/2.0,
      /*any_dsa_sparse=*/false, junk_cands, fast_cm);
  CHECK(pruned.T_verify == 1 && pruned.K == 0 && pruned.tree_mask == 0ULL,
        "sub-threshold candidates must prune completely to K=0");

  /* 4. Sparse long-context mode (`any_dsa_sparse=true`): extracts exact depth-5 linear spine {0,3,9,15,19}! */
  DFly2TreeCandidates sparse_cands{};
  sparse_cands.num_cands = 20;
  for (int i = 0; i < 20; ++i) {
    sparse_cands.token_ids[i] = 1000 + i;
    sparse_cands.probs[i] = 0.10f;
    sparse_cands.parent_idx[i] = -1;
    sparse_cands.depth[i] = 1;
  }
  const int32_t spine[5] = {0, 3, 9, 15, 19};
  for (int s = 0; s < 5; ++s) {
    sparse_cands.token_ids[spine[s]] = 8000 + s;
    sparse_cands.probs[spine[s]] = 0.96f;
  }
  const SpecVerifyPlan sparse_plan = build_tree_verify_plan(
      /*last_tok=*/7999, 4096, /*k_draft=*/5, /*draft_ms=*/2.0,
      /*any_dsa_sparse=*/true, sparse_cands, fast_cm);
  CHECK(sparse_plan.tree_mask == 0ULL, "sparse mode must produce linear spine with tree_mask=0");
  CHECK(sparse_plan.K == 5 && sparse_plan.T_verify == 6, "high-confidence sparse spine keeps K=5");
  for (int s = 0; s < 5; ++s) {
    CHECK(sparse_plan.linear_draft_toks[static_cast<size_t>(s)] == 8000 + s,
          "sparse mode must extract exact spine indices {0,3,9,15,19}");
  }

  std::printf("[PASS] test_tree_verify_plan_branching_dedup_and_pruning\n");
}

void test_walk_verified_path_tree_branch_rescue_and_linear() {
  using namespace loom::speculative;

  /* Hand-crafted 6-node branching tree:
   *   0 (root, tok=10)
   *   ├── 1 (tok=20, par=0)
   *   │    └── 3 (tok=30, par=1)
   *   └── 2 (tok=21, par=0)     <-- alternate branch!
   *        ├── 4 (tok=40, par=2)
   *        └── 5 (tok=41, par=2) <-- nested branch!
   */
  SpecVerifyPlan tree{};
  tree.T_verify = 6;
  tree.K = 5;
  tree.tree_mask = 1ULL; /* non-zero => tree walk */
  tree.verify_toks = {10, 20, 21, 30, 40, 41};
  tree.verify_parents = {-1, 0, 0, 1, 2, 2};
  tree.verify_depths = {0, 1, 1, 2, 2, 2};

  /* Case A: Primary spine match: 0 -> 1 (tok=20) -> 3 (tok=30) -> emits bonus 99. */
  {
    const int32_t preds[6] = {20, 30, 40, 99, 0, 0};
    int32_t acc[6] = {};
    const SpecVerifyOutcome out = walk_verified_path(tree, preds, acc);
    CHECK(out.accepted == 3u, "primary spine accepts 3 tokens");
    CHECK(out.acc_path == std::vector<int32_t>({0, 1, 3}), "primary spine path is [0, 1, 3]");
    CHECK(acc[0] == 20 && acc[1] == 30 && acc[2] == 99, "primary spine tokens exact");
  }

  /* Case B: Secondary branch rescue! Root predicts 21 (node 2), node 2 predicts 41 (node 5), node 5 predicts 77! */
  {
    const int32_t preds[6] = {21, 999, 41, 999, 999, 77};
    int32_t acc[6] = {};
    const SpecVerifyOutcome out = walk_verified_path(tree, preds, acc);
    CHECK(out.accepted == 3u, "secondary branch rescue accepts 3 tokens");
    CHECK(out.branch_hits == 2u, "both 0->2 and 2->5 are non-primary branch rescues");
    CHECK(out.acc_path == std::vector<int32_t>({0, 2, 5}), "branch rescue path is [0, 2, 5]");
    CHECK(acc[0] == 21 && acc[1] == 41 && acc[2] == 77, "branch rescue tokens exact");
  }

  /* Case C: Immediate mismatch at root (root predicts 888, neither child matches). */
  {
    const int32_t preds[6] = {888, 30, 40, 99, 77, 66};
    int32_t acc[6] = {};
    const SpecVerifyOutcome out = walk_verified_path(tree, preds, acc);
    CHECK(out.accepted == 1u && out.branch_hits == 0u, "root mismatch accepts only 1 correction token");
    CHECK(out.acc_path == std::vector<int32_t>({0}), "root mismatch path is [0]");
    CHECK(acc[0] == 888, "root mismatch emits target correction token");
  }

  /* Case D: Mid-tree mismatch after taking branch 0 -> 2 (node 2 predicts 555, neither 40 nor 41). */
  {
    const int32_t preds[6] = {21, 30, 555, 99, 77, 66};
    int32_t acc[6] = {};
    const SpecVerifyOutcome out = walk_verified_path(tree, preds, acc);
    CHECK(out.accepted == 2u && out.branch_hits == 1u, "mid-tree mismatch accepts 2 tokens with 1 branch hit");
    CHECK(out.acc_path == std::vector<int32_t>({0, 2}), "mid-tree mismatch path is [0, 2]");
    CHECK(acc[0] == 21 && acc[1] == 555, "mid-tree mismatch emits matched branch token + correction");
  }

  /* Case E: Linear plan verification (full accept, early mismatch, and K=0). */
  OnlineVerifyCostModel cm;
  cm.configure_priors(false, 5000u);
  const int32_t drafts[4] = {101, 102, 103, 104};
  const float dprobs[4] = {0.95f, 0.95f, 0.95f, 0.95f};
  const SpecVerifyPlan lplan = build_linear_verify_plan(100, 4, 1.5, true, drafts, dprobs, cm);
  CHECK(lplan.K == 4 && lplan.T_verify == 5 && lplan.tree_mask == 0ULL, "linear plan keeps K=4");
  {
    const int32_t preds[5] = {101, 102, 103, 104, 105};
    int32_t acc[5] = {};
    const SpecVerifyOutcome out = walk_verified_path(lplan, preds, acc);
    CHECK(out.accepted == 5u && out.acc_path == std::vector<int32_t>({0, 1, 2, 3, 4}),
          "linear full match accepts K+1 tokens");
    CHECK(acc[0] == 101 && acc[4] == 105, "linear full match tokens exact");
  }
  {
    const int32_t preds[5] = {101, 102, 999, 104, 105};
    int32_t acc[5] = {};
    const SpecVerifyOutcome out = walk_verified_path(lplan, preds, acc);
    CHECK(out.accepted == 3u && out.acc_path == std::vector<int32_t>({0, 1, 2}),
          "linear mismatch at j=2 accepts 3 tokens");
    CHECK(acc[0] == 101 && acc[1] == 102 && acc[2] == 999, "linear mismatch correction exact");
  }
  {
    const SpecVerifyPlan k0 = build_linear_verify_plan(100, 0, 1.0, false, drafts, dprobs, cm);
    CHECK(k0.K == 0 && k0.T_verify == 1, "K=0 linear plan");
    const int32_t pred0[1] = {777};
    int32_t acc0[1] = {};
    const SpecVerifyOutcome out = walk_verified_path(k0, pred0, acc0);
    CHECK(out.accepted == 1u && out.acc_path == std::vector<int32_t>({0}) && acc0[0] == 777,
          "K=0 walk emits single target token");
  }

  /* Case F: trim_batch_draft_k cumulative probability cutoff & conf_cal scaling */
  {
    const float p[5] = {0.9f, 0.8f, 0.7f, 0.5f, 0.5f};
    /* cum: 0.9 -> 0.72 -> 0.504 -> 0.252 (< 0.45) => keep 3 */
    CHECK(trim_batch_draft_k(p, 5, 1.0, 0.45) == 3, "trim_batch_draft_k cuts at cumulative 0.45");
    CHECK(trim_batch_draft_k(p, 5, 0.4, 0.45) == 0, "low conf_cal trims to 0");
    CHECK(trim_batch_draft_k(p, 0, 1.0, 0.45) == 0, "k_draft=0 trims to 0");
  }

  std::printf("[PASS] test_walk_verified_path_tree_branch_rescue_and_linear\n");
}

}  // namespace

int main() {
  test_sigmoid_planner();
  test_online_verify_cost_model();
  test_tree_verify_plan_branching_dedup_and_pruning();
  test_walk_verified_path_tree_branch_rescue_and_linear();
  if (g_failures != 0) {
    std::fprintf(stderr, "[SUMMARY] test_spec_controller FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("[SUMMARY] ALL spec_controller tree/linear planner & walk tests PASSED!\n");
  return 0;
}
