#include "loom.h"
#include "memory/expert_promotion.hpp"
#include "memory/radix_cache.hpp"
#include "models/model.hpp"
#include "runtime/env_util.hpp"
#include "runtime/loom_config.hpp"
#include "runtime/tuning_config.hpp"
#include "sampling/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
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

LoomSamplingParams make_neutral_sp() {
  LoomSamplingParams sp{};
  sp.temperature = 0.0f;
  sp.top_p = 1.0f;
  sp.top_k = 0;
  sp.seed = 0ULL;
  sp.min_p = 0.0f;
  sp.repetition_penalty = 1.0f;
  sp.frequency_penalty = 0.0f;
  sp.presence_penalty = 0.0f;
  return sp;
}

void test_sampler_greedy_and_edge_cases() {
  using namespace loom::sampling;
  SamplerWorkspace ws;

  /* Zero-initialized struct must be completely neutral. */
  LoomSamplingParams zero_sp{};
  CHECK(!has_logit_penalties(zero_sp), "zero-init params must have no penalties");
  CHECK(!has_min_p(zero_sp), "zero-init params must have no min_p");

  /* Tie-breaking picks smallest token ID; NaN is ignored; +Inf beats finite. */
  {
    const float logits[] = {1.0f, 3.5f, 3.5f, std::numeric_limits<float>::quiet_NaN(), -2.0f};
    const int32_t tok = sample_from_logits_row(logits, 5, zero_sp, 123ULL, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 1, "greedy tie-break must pick lower token ID 1");
  }
  {
    const float logits[] = {
        std::numeric_limits<float>::quiet_NaN(),
        10.0f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
    };
    const int32_t tok = sample_from_logits_row(logits, 4, zero_sp, 123ULL, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 2, "greedy +Inf must beat finite and break tie to lower ID");
  }
  {
    const float logits[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    const int32_t tok = sample_from_logits_row(logits, 2, zero_sp, 123ULL, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 0, "all-NaN fallback must return token 0 safely");
  }

  /* NaN/Inf temperature must safely fall back to greedy instead of poisoning logits! */
  {
    const float logits[] = {1.0f, 5.0f, 2.0f};
    LoomSamplingParams nan_t = make_neutral_sp();
    nan_t.temperature = std::numeric_limits<float>::quiet_NaN();
    const int32_t tok = sample_from_logits_row(logits, 3, nan_t, 99ULL, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 1, "NaN temperature must fall back to deterministic greedy argmax");
  }

  /* Penalties on greedy: repetition_penalty divides positive and multiplies negative logits;
   * repetition_penalty < 1.0 encourages repetition; negative freq/pres boost seen tokens. */
  {
    const float logits[] = {4.0f, 3.5f, -2.0f, 3.0f};
    const int32_t history[] = {0, 0, 2};
    LoomSamplingParams sp = make_neutral_sp();
    sp.repetition_penalty = 2.0f; /* tok 0: 4.0/2 = 2.0; tok 2: -2.0*2 = -4.0 */
    CHECK(has_logit_penalties(sp), "repetition_penalty != 1 must be active");
    const int32_t tok = sample_from_logits_row(logits, 4, sp, 1ULL, history, 3, nullptr, 0, ws);
    CHECK(tok == 1, "repetition_penalty should suppress repeated tok 0 below tok 1");

    const float* pen = apply_penalties_to_row(logits, 4, sp, history, 3, nullptr, 0, ws);
    CHECK(std::fabs(pen[0] - 2.0f) < 1e-5f, "positive logit divided by rep_pen");
    CHECK(std::fabs(pen[2] - (-4.0f)) < 1e-5f, "negative logit multiplied by rep_pen");

    /* repetition_penalty < 1.0 boosts positive seen logits and reduces magnitude of negative seen logits. */
    sp.repetition_penalty = 0.5f;
    const float* pen_boost = apply_penalties_to_row(logits, 4, sp, history, 3, nullptr, 0, ws);
    CHECK(std::fabs(pen_boost[0] - 8.0f) < 1e-5f, "rep_pen<1 boosts positive logit");
    CHECK(std::fabs(pen_boost[2] - (-1.0f)) < 1e-5f, "rep_pen<1 moves negative logit toward 0");
  }
  {
    const float logits[] = {5.0f, 4.2f, 3.9f};
    const int32_t history[] = {0, 0, 0, 1};
    LoomSamplingParams sp = make_neutral_sp();
    sp.frequency_penalty = 0.5f;  /* tok 0: -1.5 -> 3.5; tok 1: -0.5 -> 3.7 */
    sp.presence_penalty = 0.4f;   /* tok 0: -0.4 -> 3.1; tok 1: -0.4 -> 3.3 */
    const int32_t tok = sample_from_logits_row(logits, 3, sp, 1ULL, history, 4, nullptr, 0, ws);
    CHECK(tok == 2, "frequency + presence penalties should elevate unseen tok 2");

    /* Negative frequency/presence penalties boost repeated token 1 over unseen token 2. */
    sp.frequency_penalty = -0.5f;
    sp.presence_penalty = -0.5f;
    const float logits2[] = {1.0f, 3.0f, 3.8f};
    const int32_t tok_neg = sample_from_logits_row(logits2, 3, sp, 1ULL, history, 4, nullptr, 0, ws);
    CHECK(tok_neg == 1, "negative frequency/presence penalties should boost repeated tok 1");
  }
  std::printf("[PASS] test_sampler_greedy_and_edge_cases\n");
}

void test_sampler_min_p_and_topk_parity() {
  using namespace loom::sampling;
  SamplerWorkspace ws;

  /* min_p = 0.25 with peaked logits: only tokens with exp(l - max) >= 0.25 can ever be sampled. */
  const int32_t V = 128;
  std::vector<float> logits(static_cast<size_t>(V), -10.0f);
  logits[7] = 10.0f;   /* p_ratio = 1.0 */
  logits[19] = 9.0f;   /* exp(-1) = 0.3679 >= 0.25 -> kept */
  logits[42] = 7.0f;   /* exp(-3) = 0.0498 < 0.25 -> filtered out */
  logits[99] = 8.0f;   /* exp(-2) = 0.1353 < 0.25 -> filtered out */

  LoomSamplingParams sp = make_neutral_sp();
  sp.temperature = 1.0f;
  sp.top_p = 1.0f;
  sp.top_k = 0;
  sp.min_p = 0.25f;
  for (uint64_t seed = 1; seed <= 200; ++seed) {
    const int32_t tok = sample_from_logits_row(logits.data(), V, sp, seed, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 7 || tok == 19, "min_p=0.25 must filter out tokens below 0.25 * p_max");
  }

  /* Extreme min_p = 1.0 must still keep the top token without crashing. */
  sp.min_p = 1.0f;
  for (uint64_t seed = 1; seed <= 20; ++seed) {
    const int32_t tok = sample_from_logits_row(logits.data(), V, sp, seed, nullptr, 0, nullptr, 0, ws);
    CHECK(tok == 7, "min_p=1.0 must deterministically keep top token 7");
  }

  /* Verify sample_from_sorted_topk matches sample_from_logits_row bit-for-bit across top_k in [1..64]. */
  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 2.5f);
  std::vector<float> rlogits(512);
  for (float& x : rlogits) x = norm(rng);

  const int32_t k = 32;
  std::vector<std::pair<float, int32_t>> pairs(512);
  for (int32_t i = 0; i < 512; ++i) pairs[static_cast<size_t>(i)] = {rlogits[static_cast<size_t>(i)], i};
  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
  });
  std::vector<int32_t> topk_ids(k);
  std::vector<float> topk_vals(k);
  for (int32_t i = 0; i < k; ++i) {
    topk_ids[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].second;
    topk_vals[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].first;
  }

  LoomSamplingParams spk = make_neutral_sp();
  spk.temperature = 0.75f;
  spk.top_k = k;
  spk.top_p = 0.9f;
  spk.min_p = 0.05f;
  for (uint64_t seed = 100; seed < 200; ++seed) {
    const int32_t a = sample_from_logits_row(rlogits.data(), 512, spk, seed, nullptr, 0, nullptr, 0, ws);
    const int32_t b = sample_from_sorted_topk(topk_ids.data(), topk_vals.data(), k, spk, seed);
    CHECK(a == b, "sample_from_sorted_topk must match sample_from_logits_row bit-identically");
  }
  std::printf("[PASS] test_sampler_min_p_and_topk_parity\n");
}

void test_sampler_spec_verify_exact_parity() {
  using namespace loom::sampling;
  SamplerWorkspace ws_ref, ws_spec;

  const int32_t V = 256;
  const int32_t K = 5;
  const int32_t start_pos = 12;
  const uint64_t seq_seed = make_seq_seed(99ULL);

  std::mt19937 rng(777);
  std::normal_distribution<float> norm(0.0f, 3.0f);
  std::vector<float> logits_all(static_cast<size_t>(K + 1) * static_cast<size_t>(V));
  for (float& x : logits_all) x = norm(rng);

  const std::vector<int32_t> base_history = {3, 14, 15, 92, 65, 3, 14, 3, 27, 81, 4, 19};

  /* Test 1: T > 0 + top_k = 0 + top_p = 0.92 + min_p = 0.05 + ALL 3 penalties! */
  LoomSamplingParams sp = make_neutral_sp();
  sp.temperature = 0.8f;
  sp.top_p = 0.92f;
  sp.top_k = 0;
  sp.min_p = 0.05f;
  sp.repetition_penalty = 1.18f;
  sp.frequency_penalty = 0.25f;
  sp.presence_penalty = 0.15f;
  sp.seed = 1337ULL;

  /* First simulate sequential k=0 decoding to obtain ground-truth tokens for each row. */
  std::vector<int32_t> seq_hist = base_history;
  std::vector<int32_t> verify_toks(static_cast<size_t>(K + 1));
  verify_toks[0] = 42; /* anchor token */
  std::vector<int32_t> expected(static_cast<size_t>(K + 1));
  for (int32_t j = 0; j <= K; ++j) {
    seq_hist.push_back(verify_toks[static_cast<size_t>(j)]);
    const uint64_t rseed = derive_step_seed(sp, seq_seed, static_cast<uint64_t>(start_pos + j + 1));
    const float* row = logits_all.data() + static_cast<size_t>(j) * static_cast<size_t>(V);
    expected[static_cast<size_t>(j)] =
        sample_from_logits_row(row, V, sp, rseed, seq_hist.data(), seq_hist.size(), nullptr, 0, ws_ref);
    if (j < K) {
      verify_toks[static_cast<size_t>(j + 1)] = expected[static_cast<size_t>(j)]; /* Perfect draft */
    }
  }

  /* Perfect-draft verify must accept all K+1 tokens and match 100% bit-for-bit! */
  std::vector<int32_t> out_acc(static_cast<size_t>(K + 1), -1);
  uint32_t n_acc = verify_spec_rows(logits_all.data(), nullptr, nullptr, 0, V, sp, seq_seed, start_pos, K,
                                    verify_toks.data(), base_history.data(), base_history.size(),
                                    out_acc.data(), ws_spec);
  CHECK(n_acc == static_cast<uint32_t>(K + 1), "perfect draft must accept all K+1 tokens");
  for (int32_t j = 0; j <= K; ++j) {
    CHECK(out_acc[static_cast<size_t>(j)] == expected[static_cast<size_t>(j)],
          "verify_spec_rows perfect-draft token must match k=0 bit-for-bit");
  }

  /* Early mismatch at draft index 2 must emit exact tokens [0, 1, 2] (correction at 2) and stop! */
  std::vector<int32_t> bad_verify = verify_toks;
  bad_verify[3] = (expected[2] + 1) % V; /* mismatch at j=2 (draft[2] == verify_toks[3]) */
  std::fill(out_acc.begin(), out_acc.end(), -1);
  n_acc = verify_spec_rows(logits_all.data(), nullptr, nullptr, 0, V, sp, seq_seed, start_pos, K,
                           bad_verify.data(), base_history.data(), base_history.size(),
                           out_acc.data(), ws_spec);
  CHECK(n_acc == 3u, "mismatch at draft index 2 must accept 3 tokens (2 matched + 1 correction)");
  for (uint32_t j = 0; j < 3u; ++j) {
    CHECK(out_acc[j] == expected[j], "verify_spec_rows mismatch-case must match k=0 bit-for-bit");
  }

  /* Test 2: Penalized greedy (T=0 + repetition_penalty=1.3) spec verify parity! */
  LoomSamplingParams sp_pg = make_neutral_sp();
  sp_pg.temperature = 0.0f;
  sp_pg.repetition_penalty = 1.3f;
  seq_hist = base_history;
  verify_toks[0] = 42;
  for (int32_t j = 0; j <= K; ++j) {
    seq_hist.push_back(verify_toks[static_cast<size_t>(j)]);
    const float* row = logits_all.data() + static_cast<size_t>(j) * static_cast<size_t>(V);
    expected[static_cast<size_t>(j)] =
        sample_from_logits_row(row, V, sp_pg, 0ULL, seq_hist.data(), seq_hist.size(), nullptr, 0, ws_ref);
    if (j < K) verify_toks[static_cast<size_t>(j + 1)] = expected[static_cast<size_t>(j)];
  }
  n_acc = verify_spec_rows(logits_all.data(), nullptr, nullptr, 0, V, sp_pg, seq_seed, start_pos, K,
                           verify_toks.data(), base_history.data(), base_history.size(),
                           out_acc.data(), ws_spec);
  CHECK(n_acc == static_cast<uint32_t>(K + 1), "penalized greedy verify must accept K+1");
  for (int32_t j = 0; j <= K; ++j) {
    CHECK(out_acc[static_cast<size_t>(j)] == expected[static_cast<size_t>(j)],
          "penalized greedy verify must match k=0 bit-for-bit");
  }
  std::printf("[PASS] test_sampler_spec_verify_exact_parity\n");
}

void test_sampler_logprobs_and_logit_mask() {
  static_assert(sizeof(LoomLogprobEntry) == 8, "LoomLogprobEntry ABI size mismatch");
  static_assert(sizeof(LoomTokenLogprob) == 176, "LoomTokenLogprob ABI size mismatch");
  static_assert(offsetof(LoomTokenLogprob, num_top_logprobs) == 8, "LoomTokenLogprob num_top_logprobs offset");
  static_assert(offsetof(LoomTokenLogprob, reserved_pad) == 12, "LoomTokenLogprob reserved_pad offset");
  static_assert(offsetof(LoomTokenLogprob, top_logprobs) == 16, "LoomTokenLogprob top_logprobs offset");
  static_assert(sizeof(LoomSamplingParams) == 48, "LoomSamplingParams ABI size mismatch");
  static_assert(sizeof(LoomStepOutput) == 32, "LoomStepOutput ABI size mismatch");
  static_assert(sizeof(LoomUnifiedSeqDesc) == 80, "LoomUnifiedSeqDesc ABI size mismatch");
  using namespace loom::sampling;
  SamplerWorkspace ws;

  /* 1. Exact FP64 log-softmax & descending top_logprobs (top_logprobs=5). */
  const int32_t V = 130; /* > 2 uint64_t bitset words to test multi-word bitset indexing */
  std::vector<float> logits(static_cast<size_t>(V), -5.0f);
  logits[10] = 3.0f;
  logits[70] = 4.0f; /* word 1, bit 6 */
  logits[129] = 2.0f; /* word 2, bit 1 */
  logits[3] = 1.0f;

  LoomSamplingParams sp = make_neutral_sp();
  sp.return_logprobs = 1u;
  sp.top_logprobs = 5u;
  CHECK(want_logprobs(sp), "want_logprobs must be true when return_logprobs=1");

  LoomTokenLogprob lp{};
  const int32_t tok = sample_from_logits_row(logits.data(), V, sp, 1ULL, nullptr, 0, nullptr, 0, ws,
                                             nullptr, 0, &lp);
  CHECK(tok == 70, "unmasked greedy must pick token 70");
  CHECK(lp.token_id == 70, "logprob.token_id must match chosen token");
  CHECK(lp.logprob <= 0.0f && std::isfinite(lp.logprob), "chosen logprob must be finite and <= 0");
  CHECK(lp.num_top_logprobs == 5u, "num_top_logprobs must match requested 5");
  CHECK(lp.top_logprobs[0].token_id == 70, "top_logprobs[0] must be highest logit token 70");
  CHECK(lp.top_logprobs[1].token_id == 10, "top_logprobs[1] must be 2nd highest token 10");
  CHECK(lp.top_logprobs[2].token_id == 129, "top_logprobs[2] must be 3rd highest token 129");
  CHECK(lp.top_logprobs[3].token_id == 3, "top_logprobs[3] must be 4th highest token 3");
  for (uint32_t i = 1; i < lp.num_top_logprobs; ++i) {
    CHECK(lp.top_logprobs[i].logprob <= lp.top_logprobs[i - 1].logprob + 1e-6f,
          "top_logprobs must be sorted descending");
  }
  /* Verify exact log-softmax against manual double sum-exp! */
  double lse = 0.0;
  for (float v : logits) lse += std::exp(static_cast<double>(v) - 4.0);
  const double expected_lp70 = 0.0 - std::log(lse);
  CHECK(std::fabs(static_cast<double>(lp.logprob) - expected_lp70) < 1e-5,
        "computed logprob must match exact FP64 log-softmax");

  /* 2. Multi-word allowed_bitset masking (only allow tokens 3 and 129 -> must pick 129!). */
  uint64_t mask[3] = {0ULL, 0ULL, 0ULL};
  mask[0] |= (1ULL << 3);
  mask[2] |= (1ULL << (129 - 128));
  LoomTokenLogprob lp_masked{};
  const int32_t mtok = sample_from_logits_row(logits.data(), V, sp, 1ULL, nullptr, 0, nullptr, 0, ws,
                                              mask, 3u, &lp_masked);
  CHECK(mtok == 129, "masked greedy must pick highest allowed token 129");
  CHECK(lp_masked.token_id == 129, "masked logprob token_id must match 129");
  CHECK(lp_masked.logprob <= 0.0f && std::isfinite(lp_masked.logprob), "masked logprob finite <= 0");
  /* With only tokens {129 (logit 2.0), 3 (logit 1.0)} allowed, logprob(129) = -log(1 + exp(-1))! */
  const double exp_m129 = -std::log(1.0 + std::exp(-1.0));
  CHECK(std::fabs(static_cast<double>(lp_masked.logprob) - exp_m129) < 1e-5,
        "masked logprob must be normalized over allowed distribution");
  CHECK(lp_masked.num_top_logprobs == 2u, "only 2 finite allowed tokens should appear in top_logprobs");
  CHECK(lp_masked.top_logprobs[0].token_id == 129 && lp_masked.top_logprobs[1].token_id == 3,
        "masked top_logprobs must contain only allowed tokens in descending order");

  /* 3. Sampled T > 0 with allowed_bitset: 100 trials must NEVER escape allowed set {3, 129}! */
  LoomSamplingParams sp_samp = sp;
  sp_samp.temperature = 1.2f;
  sp_samp.top_p = 0.95f;
  for (uint64_t seed = 1; seed <= 100; ++seed) {
    const int32_t st = sample_from_logits_row(logits.data(), V, sp_samp, seed, nullptr, 0, nullptr, 0, ws,
                                              mask, 3u, &lp_masked);
    CHECK(st == 3 || st == 129, "sampled masked token must never escape allowed bitset");
    CHECK(lp_masked.token_id == st && std::isfinite(lp_masked.logprob) && lp_masked.logprob <= 0.0f,
          "sampled masked logprob must match chosen token");
  }

  /* 4. All-zero bitset & all-neg-inf allowed logits MUST fail explicitly (NEVER silently drop the mask!). */
  const uint64_t empty_mask[3] = {0ULL, 0ULL, 0ULL};
  bool all_masked = false;
  const int32_t ftok = sample_from_logits_row(logits.data(), V, sp, 1ULL, nullptr, 0, nullptr, 0, ws,
                                              empty_mask, 3u, &lp_masked, &all_masked);
  CHECK(all_masked && ftok == -1, "all-zero bitset must return error (-1, all_masked=true), never drop mask");

  std::vector<float> neg_inf_logits(static_cast<size_t>(V), 1.0f);
  neg_inf_logits[3] = -std::numeric_limits<float>::infinity();
  neg_inf_logits[129] = std::numeric_limits<float>::quiet_NaN();
  all_masked = false;
  const int32_t ntok = sample_from_logits_row(neg_inf_logits.data(), V, sp, 1ULL, nullptr, 0, nullptr, 0, ws,
                                              mask, 3u, &lp_masked, &all_masked);
  CHECK(all_masked && ntok == -1,
        "mask whose allowed tokens are all -inf/NaN must fail explicitly, never silently fall back");

  /* 5. Speculative verify_spec_rows logprob parity vs sequential single-row sampling! */
  const int32_t K = 3;
  std::vector<float> rows(static_cast<size_t>(K + 1) * static_cast<size_t>(V));
  std::mt19937 rng(4242);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  for (float& x : rows) x = nd(rng);
  LoomSamplingParams sp_v = make_neutral_sp();
  sp_v.temperature = 0.7f;
  sp_v.top_k = 16;
  sp_v.top_p = 0.9f;
  sp_v.return_logprobs = 1u;
  sp_v.top_logprobs = 4u;
  sp_v.seed = 999ULL;

  std::vector<int32_t> verify_toks(static_cast<size_t>(K + 1), 0);
  verify_toks[0] = 5;
  std::vector<int32_t> ref_toks(static_cast<size_t>(K + 1), 0);
  std::vector<LoomTokenLogprob> ref_lps(static_cast<size_t>(K + 1));
  std::vector<int32_t> hist = {1, 2, 3};
  for (int32_t j = 0; j <= K; ++j) {
    hist.push_back(verify_toks[static_cast<size_t>(j)]);
    const uint64_t rseed = derive_step_seed(sp_v, 77ULL, static_cast<uint64_t>(10 + j + 1));
    ref_toks[static_cast<size_t>(j)] = sample_from_logits_row(
        rows.data() + static_cast<size_t>(j) * static_cast<size_t>(V), V, sp_v, rseed,
        hist.data(), hist.size(), nullptr, 0, ws, nullptr, 0, &ref_lps[static_cast<size_t>(j)]);
    if (j < K) verify_toks[static_cast<size_t>(j + 1)] = ref_toks[static_cast<size_t>(j)];
  }
  std::vector<int32_t> spec_toks(static_cast<size_t>(K + 1), -1);
  std::vector<LoomTokenLogprob> spec_lps(static_cast<size_t>(K + 1));
  const std::vector<int32_t> base_h = {1, 2, 3};
  const uint32_t acc = verify_spec_rows(rows.data(), nullptr, nullptr, 0, V, sp_v, 77ULL, 10, K,
                                        verify_toks.data(), base_h.data(), base_h.size(),
                                        spec_toks.data(), ws, spec_lps.data());
  CHECK(acc == static_cast<uint32_t>(K + 1), "spec logprob parity must accept all K+1 tokens");
  for (int32_t j = 0; j <= K; ++j) {
    CHECK(spec_toks[static_cast<size_t>(j)] == ref_toks[static_cast<size_t>(j)], "spec token match");
    CHECK(spec_lps[static_cast<size_t>(j)].token_id == ref_lps[static_cast<size_t>(j)].token_id,
          "spec logprob token_id match");
    CHECK(std::fabs(spec_lps[static_cast<size_t>(j)].logprob - ref_lps[static_cast<size_t>(j)].logprob) < 1e-6f,
          "spec logprob value exact match");
    CHECK(spec_lps[static_cast<size_t>(j)].num_top_logprobs == ref_lps[static_cast<size_t>(j)].num_top_logprobs,
          "spec top_logprobs count match");
  }
  std::printf("[PASS] test_sampler_logprobs_and_logit_mask\n");
}

void test_toml_config_and_precedence() {
  using namespace loom::runtime;

  const std::string valid_toml = R"(
# Loom test config
[engine]
device_id = 0
cpu_compute_cores = 6
pinned_budget_gib = 12.5
max_layers = 4
enable_trace = true
prefix_cache_gib = 1.5

[shuttle]
vram_budget_gib = 24.0
ram_budget_gib = 64.0
l3_cache_dir = "/tmp/loom_cache_test" # inline comment
profile_path = "/tmp/loom_hot.prof"
lazy_exclusive = false

[qwen4]
dense_quant = "fp8"
batch_min_b = 4
dflash2_max_ctx = 16_384
dflash2_min_prob = 0.05
kv_fp8 = true

[dsv41]
1la = 3
disable_dspark = false
tier_spec = true
l3_lookahead_k = 2
profile = false

[hy4]
disable_dfly2 = true
lowbit_kv = false
profile = true
)";

  LoomTomlConfig cfg{};
  std::string err;
  CHECK(LoomTomlConfig::parse_string(valid_toml, cfg, err), ("parse valid TOML failed: " + err).c_str());
  CHECK(cfg.device_id.has_value() && *cfg.device_id == 0, "engine.device_id parsed");
  CHECK(cfg.cpu_compute_cores.has_value() && *cfg.cpu_compute_cores == 6u, "engine.cpu_compute_cores parsed");
  CHECK(cfg.max_layers.has_value() && *cfg.max_layers == 4u, "engine.max_layers parsed");
  CHECK(cfg.enable_trace.has_value() && *cfg.enable_trace == true, "engine.enable_trace parsed");
  CHECK(cfg.pinned_budget_bytes.has_value() && *cfg.pinned_budget_bytes ==
            static_cast<uint64_t>(12.5 * 1024.0 * 1024.0 * 1024.0),
        "engine.pinned_budget_gib parsed");

  /* ScopedTomlConfig exposes TOML defaults to env_util, and cleans up on scope exit. */
  CHECK(!env_is_set("LOOM_QWEN4_DFLASH2_MAX_CTX"), "precondition: LOOM_QWEN4_DFLASH2_MAX_CTX unset");
  {
    ScopedTomlConfig guard(cfg);
    CHECK(env_string("LOOM_QWEN4_DENSE_QUANT") == "fp8", "TOML qwen4.dense_quant active");
    CHECK(env_string("LOOM_SHUTTLE_PROFILE") == "/tmp/loom_hot.prof", "TOML shuttle.profile_path active");
    CHECK(env_int("LOOM_QWEN4_DFLASH2_MAX_CTX", 0) == 16384, "TOML numeric underscore parsed");
    CHECK(env_bool("LOOM_SHUTTLE_LAZY_EXCLUSIVE", true) == false, "TOML bool false respected");
    CHECK(env_int("LOOM_DSV41_1LA", 0) == 3, "TOML dsv41.1la active");
    CHECK(env_bool("LOOM_HY4_DISABLE_DFLY2", false) == true, "TOML hy4.disable_dfly2 active");
    CHECK(env_bool("LOOM_HY4_LOWBIT_KV", true) == false, "TOML hy4.lowbit_kv active");

    /* OS env must override active TOML (Env > TOML). */
    ::setenv("LOOM_QWEN4_DENSE_QUANT", "bf16", 1);
    CHECK(env_string("LOOM_QWEN4_DENSE_QUANT") == "bf16", "OS env must override TOML");
    ::unsetenv("LOOM_QWEN4_DENSE_QUANT");
    CHECK(env_string("LOOM_QWEN4_DENSE_QUANT") == "fp8", "unset OS env restores TOML value");
  }
  CHECK(!env_is_set("LOOM_QWEN4_DFLASH2_MAX_CTX"), "ScopedTomlConfig exit must clear active TOML");

  /* Verify canonical positive & disambiguated TOML keys alongside legacy aliases. */
  {
    const std::string canonical_toml = R"(
[shuttle]
hotset_profile_path = "/tmp/loom_canonical.prof"
[qwen4]
dflash2 = false
mtp = false
enable_step_profiling = true
[dsv41]
l1_lookahead = 2
dspark = false
enable_step_profiling = true
[hy4]
dfly2 = false
enable_step_profiling = true
)";
    LoomTomlConfig c2{};
    CHECK(LoomTomlConfig::parse_string(canonical_toml, c2, err), ("parse canonical TOML failed: " + err).c_str());
    ScopedTomlConfig g2(c2);
    CHECK(env_string("LOOM_SHUTTLE_PROFILE") == "/tmp/loom_canonical.prof", "canonical hotset_profile_path active");
    CHECK(env_bool("LOOM_DISABLE_DFLASH2", false) == true, "canonical qwen4.dflash2=false sets disable=1");
    CHECK(env_bool("LOOM_QWEN4_DISABLE_MTP", false) == true, "canonical qwen4.mtp=false sets disable=1");
    CHECK(env_bool("LOOM_QWEN4_PROFILE", false) == true, "canonical qwen4.enable_step_profiling active");
    CHECK(env_int("LOOM_DSV41_1LA", 0) == 2, "canonical dsv41.l1_lookahead active");
    CHECK(env_bool("LOOM_DSV41_DISABLE_DSPARK", false) == true, "canonical dsv41.dspark=false sets disable=1");
    CHECK(env_bool("LOOM_DSV41_PROFILE", false) == true, "canonical dsv41.enable_step_profiling active");
    CHECK(env_bool("LOOM_HY4_DISABLE_DFLY2", false) == true, "canonical hy4.dfly2=false sets disable=1");
    CHECK(env_bool("LOOM_HY4_PROFILE", false) == true, "canonical hy4.enable_step_profiling active");
  }

  // Positive TOML keys must keep their displayed polarity when the runtime uses a disable flag.
  for (const bool enabled : {false, true}) {
    const std::string value = enabled ? "true" : "false";
    const std::string spec = "[qwen4]\ndflash2=" + value + "\nmtp=" + value +
                             "\n[dsv41]\ndspark=" + value + "\n[hy4]\ndfly2=" + value + "\n";
    LoomTomlConfig toggles;
    CHECK(LoomTomlConfig::parse_string(spec, toggles, err), "parse speculative toggles");
    CHECK(toggles.entries.size() == 4, "four speculative toggle summaries");
    for (const auto& entry : toggles.entries) {
      CHECK(entry.value == value, "startup summary must show the configured positive value");
      CHECK(toggles.env_defaults.at(entry.env_name) == (enabled ? "0" : "1"),
            "runtime disable flag must be inverted");
    }
  }

  /* Duplicate exact keys (TOML spec) and conflicting canonical/legacy aliases MUST be rejected! */
  LoomTomlConfig bad{};
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\nkv_fp8 = true\nkv_fp8 = false\n", bad, err),
        "duplicate exact key must fail");
  CHECK(err.find("duplicate key") != std::string::npos, "duplicate key error message clear");
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\ndflash2 = true\ndisable_dflash2 = true\n", bad, err),
        "conflicting dflash2/disable_dflash2 aliases must fail");
  CHECK(err.find("conflicting alias") != std::string::npos, "conflicting alias error message clear");
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\nmtp = true\ndisable_mtp = true\n", bad, err),
        "conflicting mtp/disable_mtp aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[dsv41]\ndspark = true\ndisable_dspark = true\n", bad, err),
        "conflicting dspark/disable_dspark aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[hy4]\ndfly2 = true\ndisable_dfly2 = true\n", bad, err),
        "conflicting dfly2/disable_dfly2 aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[shuttle]\nhotset_profile_path = \"/a\"\nprofile_path = \"/b\"\n", bad, err),
        "conflicting hotset_profile_path/profile_path aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[dsv41]\nl1_lookahead = 1\n1la = 2\n", bad, err),
        "conflicting l1_lookahead/1la aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[engine]\ncpu_compute_cores = 4\ncpu_cores = 2\n", bad, err),
        "conflicting cpu_compute_cores/cpu_cores aliases must fail");
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\nenable_step_profiling = true\nprofile = false\n", bad, err),
        "conflicting enable_step_profiling/profile aliases must fail");

  /* Canonical positive & disambiguated env var aliases + OS-env > TOML precedence in both directions. */
  {
    using loom::runtime::TuningConfig;
    LoomTomlConfig toml_off{};
    CHECK(LoomTomlConfig::parse_string(
              "[shuttle]\nhotset_profile_path = \"/toml/hot.prof\"\n"
              "[qwen4]\ndflash2 = false\nmtp = false\nenable_step_profiling = false\n"
              "[dsv41]\ndspark = false\nenable_step_profiling = false\n"
              "[hy4]\ndfly2 = false\nenable_step_profiling = false\n",
              toml_off, err),
          "parse canonical toml_off");
    const TuningConfig tc_toml = TuningConfig::from_overrides({}, &toml_off);
    CHECK(tc_toml.shuttle_profile == "/toml/hot.prof", "TOML hotset_profile_path applied");
    CHECK(tc_toml.disable_dflash2 == true, "TOML dflash2=false applied");
    CHECK(tc_toml.qwen4_disable_mtp == true && tc_toml.qwen4_mtp == false, "TOML mtp=false applied");
    CHECK(tc_toml.dsv41_disable_dspark == true, "TOML dspark=false applied");
    CHECK(tc_toml.hy4_disable_dfly2 == true, "TOML dfly2=false applied");

    /* Canonical OS env overrides TOML defaults cleanly. */
    const TuningConfig tc_pos_env = TuningConfig::from_overrides(
        {{"LOOM_SHUTTLE_HOTSET_PROFILE", "/env/hot.prof"},
         {"LOOM_QWEN4_DFLASH2", "1"},
         {"LOOM_QWEN4_MTP", "1"},
         {"LOOM_DSV41_DSPARK", "1"},
         {"LOOM_HY4_DFLY2", "1"},
         {"LOOM_QWEN4_STEP_PROFILING", "1"},
         {"LOOM_DSV41_STEP_PROFILING", "1"},
         {"LOOM_HY4_STEP_PROFILING", "1"}},
        &toml_off);
    CHECK(tc_pos_env.shuttle_profile == "/env/hot.prof", "LOOM_SHUTTLE_HOTSET_PROFILE overrides TOML");
    CHECK(tc_pos_env.disable_dflash2 == false, "LOOM_QWEN4_DFLASH2=1 overrides TOML dflash2=false");
    CHECK(tc_pos_env.qwen4_mtp == true && tc_pos_env.qwen4_disable_mtp == false,
          "LOOM_QWEN4_MTP=1 overrides TOML mtp=false");
    CHECK(tc_pos_env.dsv41_disable_dspark == false, "LOOM_DSV41_DSPARK=1 overrides TOML dspark=false");
    CHECK(tc_pos_env.hy4_disable_dfly2 == false, "LOOM_HY4_DFLY2=1 overrides TOML dfly2=false");
    CHECK(tc_pos_env.qwen4_profile && tc_pos_env.dsv41_profile && tc_pos_env.hy4_profile,
          "LOOM_*_STEP_PROFILING=1 overrides TOML");

    /* Legacy disable OS env still overrides canonical positive TOML (including secondary aliases). */
    LoomTomlConfig toml_on{};
    CHECK(LoomTomlConfig::parse_string(
              "[qwen4]\ndflash2 = true\nmtp = true\nenable_step_profiling = false\n"
              "[dsv41]\ndspark = true\nenable_step_profiling = false\n"
              "[hy4]\ndfly2 = true\nenable_step_profiling = false\n"
              "[shuttle]\nhotset_profile_path = \"from_file\"\n",
              toml_on, err),
          "parse canonical toml_on");
    const TuningConfig tc_legacy_env = TuningConfig::from_overrides(
        {{"LOOM_DISABLE_DFLASH2", "1"},
         {"LOOM_QWEN4_DISABLE_MTP", "1"},
         {"LOOM_DSV41_DISABLE_DSPARK", "1"},
         {"LOOM_HY4_DISABLE_DFLY2", "1"}},
        &toml_on);
    CHECK(tc_legacy_env.disable_dflash2 == true, "legacy LOOM_DISABLE_DFLASH2=1 overrides TOML");
    CHECK(tc_legacy_env.qwen4_disable_mtp == true && tc_legacy_env.qwen4_mtp == false,
          "legacy LOOM_QWEN4_DISABLE_MTP=1 overrides TOML");
    CHECK(tc_legacy_env.dsv41_disable_dspark == true && tc_legacy_env.dsv41_skip_mtp == false,
          "legacy LOOM_DSV41_DISABLE_DSPARK=1 overrides TOML");
    CHECK(tc_legacy_env.hy4_disable_dfly2 == true, "legacy LOOM_HY4_DISABLE_DFLY2=1 overrides TOML");

    /* Secondary legacy env aliases (LOOM_DSV41_SKIP_MTP, LOOM_QWEN4_DISABLE_DFLASH2) override TOML bidirectionally. */
    const TuningConfig tc_skip0 = TuningConfig::from_overrides(
        {{"LOOM_DSV41_SKIP_MTP", "0"}, {"LOOM_QWEN4_DISABLE_DFLASH2", "0"}}, &toml_off);
    CHECK(tc_skip0.dsv41_disable_dspark == false && tc_skip0.dsv41_skip_mtp == false,
          "LOOM_DSV41_SKIP_MTP=0 overrides TOML dspark=false");
    CHECK(tc_skip0.disable_dflash2 == false && tc_skip0.qwen4_disable_dflash2 == false,
          "LOOM_QWEN4_DISABLE_DFLASH2=0 overrides TOML dflash2=false");

    const TuningConfig tc_skip1 = TuningConfig::from_overrides(
        {{"LOOM_DSV41_SKIP_MTP", "1"}, {"LOOM_QWEN4_DISABLE_DFLASH2", "1"}}, &toml_on);
    CHECK(tc_skip1.dsv41_disable_dspark == true && tc_skip1.dsv41_skip_mtp == false,
          "LOOM_DSV41_SKIP_MTP=1 overrides TOML dspark=true");
    CHECK(tc_skip1.disable_dflash2 == true && tc_skip1.qwen4_disable_dflash2 == false,
          "LOOM_QWEN4_DISABLE_DFLASH2=1 overrides TOML dflash2=true");

    /* Same-layer OS env conflict policy: canonical positive > primary legacy > secondary legacy. */
    const TuningConfig tc_same_layer_canon = TuningConfig::from_overrides(
        {{"LOOM_QWEN4_DFLASH2", "1"},
         {"LOOM_DISABLE_DFLASH2", "1"},
         {"LOOM_QWEN4_DISABLE_DFLASH2", "1"},
         {"LOOM_QWEN4_MTP", "1"},
         {"LOOM_QWEN4_DISABLE_MTP", "1"},
         {"LOOM_DSV41_DSPARK", "1"},
         {"LOOM_DSV41_DISABLE_DSPARK", "1"},
         {"LOOM_DSV41_SKIP_MTP", "1"},
         {"LOOM_HY4_DFLY2", "1"},
         {"LOOM_HY4_DISABLE_DFLY2", "1"},
         {"LOOM_SHUTTLE_HOTSET_PROFILE", "/canonical/hot.prof"},
         {"LOOM_SHUTTLE_PROFILE", "/legacy/hot.prof"},
         {"LOOM_QWEN4_STEP_PROFILING", "1"},
         {"LOOM_QWEN4_PROFILE", "0"}},
        nullptr);
    CHECK(tc_same_layer_canon.disable_dflash2 == false && tc_same_layer_canon.qwen4_disable_dflash2 == false,
          "same-layer canonical LOOM_QWEN4_DFLASH2 beats legacy disables");
    CHECK(tc_same_layer_canon.qwen4_mtp == true && tc_same_layer_canon.qwen4_disable_mtp == false,
          "same-layer canonical LOOM_QWEN4_MTP beats legacy disable");
    CHECK(tc_same_layer_canon.dsv41_disable_dspark == false && tc_same_layer_canon.dsv41_skip_mtp == false,
          "same-layer canonical LOOM_DSV41_DSPARK beats LOOM_DSV41_DISABLE_DSPARK and LOOM_DSV41_SKIP_MTP");
    CHECK(tc_same_layer_canon.hy4_disable_dfly2 == false,
          "same-layer canonical LOOM_HY4_DFLY2 beats legacy disable");
    CHECK(tc_same_layer_canon.shuttle_profile == "/canonical/hot.prof",
          "same-layer canonical LOOM_SHUTTLE_HOTSET_PROFILE beats legacy LOOM_SHUTTLE_PROFILE");
    CHECK(tc_same_layer_canon.qwen4_profile == true,
          "same-layer canonical LOOM_QWEN4_STEP_PROFILING beats legacy LOOM_QWEN4_PROFILE");

    const TuningConfig tc_same_layer_legacy = TuningConfig::from_overrides(
        {{"LOOM_DISABLE_DFLASH2", "0"},
         {"LOOM_QWEN4_DISABLE_DFLASH2", "1"},
         {"LOOM_DSV41_DISABLE_DSPARK", "0"},
         {"LOOM_DSV41_SKIP_MTP", "1"}},
        nullptr);
    CHECK(tc_same_layer_legacy.disable_dflash2 == false,
          "same-layer primary legacy LOOM_DISABLE_DFLASH2 beats secondary LOOM_QWEN4_DISABLE_DFLASH2");
    CHECK(tc_same_layer_legacy.dsv41_disable_dspark == false && tc_same_layer_legacy.dsv41_skip_mtp == false,
          "same-layer primary legacy LOOM_DSV41_DISABLE_DSPARK beats secondary LOOM_DSV41_SKIP_MTP");

    /* log_summary / format_summary must reflect the exact winning canonical or legacy env override. */
    struct ScopedEnvVars {
      std::vector<std::pair<std::string, std::optional<std::string>>> saved;
      void set(const char* k, const char* v) {
        const char* prev = std::getenv(k);
        saved.push_back({k, prev ? std::optional<std::string>(prev) : std::nullopt});
        ::setenv(k, v, 1);
      }
      ~ScopedEnvVars() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
          if (it->second.has_value()) {
            ::setenv(it->first.c_str(), it->second->c_str(), 1);
          } else {
            ::unsetenv(it->first.c_str());
          }
        }
      }
    };
    {
      ScopedEnvVars env_guard;
      env_guard.set("LOOM_QWEN4_DFLASH2", "0");
      env_guard.set("LOOM_QWEN4_MTP", "0");
      env_guard.set("LOOM_QWEN4_STEP_PROFILING", "1");
      env_guard.set("LOOM_HY4_DFLY2", "0");
      env_guard.set("LOOM_DSV41_DSPARK", "0");
      env_guard.set("LOOM_SHUTTLE_HOTSET_PROFILE", "from_env");
      const std::string s = toml_on.format_summary();
      CHECK(s.find("qwen4.dflash2=true[overridden by LOOM_QWEN4_DFLASH2=0]") != std::string::npos,
            "summary shows LOOM_QWEN4_DFLASH2 override");
      CHECK(s.find("qwen4.mtp=true[overridden by LOOM_QWEN4_MTP=0]") != std::string::npos,
            "summary shows LOOM_QWEN4_MTP override");
      CHECK(s.find("qwen4.enable_step_profiling=false[overridden by LOOM_QWEN4_STEP_PROFILING=1]") != std::string::npos,
            "summary shows LOOM_QWEN4_STEP_PROFILING override");
      CHECK(s.find("hy4.dfly2=true[overridden by LOOM_HY4_DFLY2=0]") != std::string::npos,
            "summary shows LOOM_HY4_DFLY2 override");
      CHECK(s.find("dsv41.dspark=true[overridden by LOOM_DSV41_DSPARK=0]") != std::string::npos,
            "summary shows LOOM_DSV41_DSPARK override");
      CHECK(s.find("shuttle.hotset_profile_path=from_file[overridden by LOOM_SHUTTLE_HOTSET_PROFILE=from_env]") !=
                std::string::npos,
            "summary shows LOOM_SHUTTLE_HOTSET_PROFILE override");
      const TuningConfig tc_live = TuningConfig::from_env_and_toml(&toml_on);
      CHECK(tc_live.disable_dflash2 && tc_live.qwen4_disable_mtp && tc_live.qwen4_profile &&
                tc_live.hy4_disable_dfly2 && tc_live.dsv41_disable_dspark && tc_live.shuttle_profile == "from_env",
            "live TuningConfig matches format_summary canonical env overrides");
    }
    {
      ScopedEnvVars env_guard;
      env_guard.set("LOOM_QWEN4_DFLASH2", "1");
      env_guard.set("LOOM_DISABLE_DFLASH2", "1");
      env_guard.set("LOOM_HY4_DFLY2", "1");
      env_guard.set("LOOM_HY4_DISABLE_DFLY2", "1");
      env_guard.set("LOOM_DSV41_SKIP_MTP", "1");
      const std::string s = toml_on.format_summary();
      CHECK(s.find("qwen4.dflash2=true[overridden by LOOM_QWEN4_DFLASH2=1]") != std::string::npos,
            "summary reports winning canonical LOOM_QWEN4_DFLASH2 over legacy LOOM_DISABLE_DFLASH2");
      CHECK(s.find("hy4.dfly2=true[overridden by LOOM_HY4_DFLY2=1]") != std::string::npos,
            "summary reports winning canonical LOOM_HY4_DFLY2 over legacy LOOM_HY4_DISABLE_DFLY2");
      CHECK(s.find("dsv41.dspark=true[overridden by LOOM_DSV41_SKIP_MTP=1]") != std::string::npos,
            "summary reports secondary legacy LOOM_DSV41_SKIP_MTP override");
      const TuningConfig tc_live = TuningConfig::from_env_and_toml(&toml_on);
      CHECK(!tc_live.disable_dflash2 && !tc_live.hy4_disable_dfly2 && tc_live.dsv41_disable_dspark &&
                !tc_live.dsv41_skip_mtp,
            "live TuningConfig matches format_summary conflict resolution");
    }
  }

  /* Error handling: invalid dense_quant, bad syntax, out-of-range int, missing file. */
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\ndense_quant = \"int2\"\n", bad, err),
        "invalid dense_quant must fail");
  CHECK(!LoomTomlConfig::parse_string("[engine\ndevice_id = 0\n", bad, err),
        "malformed section header must fail");
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\nbatch_min_b = 1\n", bad, err),
        "out-of-range batch_min_b must fail");
  CHECK(!LoomTomlConfig::parse_string("[engine]\nenable_trace = 123\n", bad, err),
        "wrong type for bool must fail");
  CHECK(!LoomTomlConfig::parse_string("[engine]\ndevice_id = 999999999999999999999999999999\n", bad, err),
        "64-bit integer overflow must fail");
  /* Oversized GiB budgets must fail cleanly without float-to-uint64 UB (1 PiB cap = 1048576 GiB). */
  CHECK(!LoomTomlConfig::parse_string("[engine]\npinned_budget_gib = 17179869184.0\n", bad, err),
        "2^34 GiB pinned_budget_gib must be rejected cleanly without float-cast-overflow");
  CHECK(!LoomTomlConfig::parse_string("[engine]\npinned_budget_gib = 1e30\n", bad, err),
        "1e30 pinned_budget_gib must be rejected cleanly");
  CHECK(!LoomTomlConfig::parse_string("[engine]\npinned_budget_gib = 1048576.5\n", bad, err),
        "above-1PiB pinned_budget_gib must be rejected");
  CHECK(!LoomTomlConfig::parse_string("[engine]\nprefix_cache_gib = 2000000.0\n", bad, err),
        "above-1PiB prefix_cache_gib must be rejected");
  CHECK(!LoomTomlConfig::parse_string("[shuttle]\nvram_budget_gib = 17179869184.0\n", bad, err),
        "above-1PiB vram_budget_gib must be rejected");
  CHECK(!LoomTomlConfig::parse_string("[shuttle]\nram_budget_gib = 1e20\n", bad, err),
        "above-1PiB ram_budget_gib must be rejected");
  CHECK(!LoomTomlConfig::parse_string("[qwen4]\ndflash2_min_prob = 1.5\n", bad, err),
        "dflash2_min_prob > 1.0 must be rejected");
  {
    LoomTomlConfig boundary{};
    CHECK(LoomTomlConfig::parse_string("[engine]\npinned_budget_gib = 1048576.0\n", boundary, err),
          "exact 1 PiB boundary pinned_budget_gib must succeed");
    CHECK(boundary.pinned_budget_bytes.has_value() && *boundary.pinned_budget_bytes == (1ULL << 50),
          "1048576.0 GiB must equal 1ULL << 50 bytes");
  }
  CHECK(LoomTomlConfig::load_file("/nonexistent_loom_config_999999.toml", bad, err) == LOOM_ERR_IO,
        "missing TOML file must return LOOM_ERR_IO");

  std::printf("[PASS] test_toml_config_and_precedence\n");
}

void test_capi_validation_config_and_reload() {
  /* 1. NULL pointer & invalid config checks on loom_engine_init. */
  LoomEngineConfig cfg{};
  cfg.dummy_weights = true;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 2;
  LoomEngineHandle engine = nullptr;
  LoomModelCapabilities caps{};

  CHECK(loom_engine_init(nullptr, &engine, &caps) == LOOM_ERR_INVALID_ARG, "null cfg rejected");
  CHECK(loom_engine_init(&cfg, nullptr, &caps) == LOOM_ERR_INVALID_ARG, "null out_engine rejected");
  CHECK(loom_engine_init(&cfg, &engine, nullptr) == LOOM_ERR_INVALID_ARG, "null out_caps rejected");

  LoomEngineConfig neg_dev = cfg;
  neg_dev.device_id = -1;
  CHECK(loom_engine_init(&neg_dev, &engine, &caps) == LOOM_ERR_INVALID_ARG, "negative device_id rejected");

  LoomEngineConfig bad_pad = cfg;
  bad_pad.reserved_pad = 1;
  CHECK(loom_engine_init(&bad_pad, &engine, &caps) == LOOM_ERR_INVALID_ARG, "non-zero reserved_pad rejected");

  LoomEngineConfig missing_toml = cfg;
  missing_toml.config_toml_path = "/nonexistent_loom_capi_test_999999.toml";
  CHECK(loom_engine_init(&missing_toml, &engine, &caps) == LOOM_ERR_IO, "missing TOML path returns LOOM_ERR_IO");

  /* 1b. Non-existent model dir, missing config.json, malformed JSON, and unsupported arch checks. */
  {
    LoomEngineConfig bad_model{};
    bad_model.dummy_weights = false;
    bad_model.hf_model_dir = "/nonexistent_loom_model_dir_999999";
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_IO,
          "non-existent model dir must return LOOM_ERR_IO");

    const std::filesystem::path tmp_mdir =
        std::filesystem::temp_directory_path() / "loom_test_bad_model_dir";
    std::error_code mec;
    std::filesystem::remove_all(tmp_mdir, mec);
    std::filesystem::create_directories(tmp_mdir, mec);

    const std::string mdir_s = tmp_mdir.string();
    bad_model.hf_model_dir = mdir_s.c_str();
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_IO,
          "model dir missing config.json must return LOOM_ERR_IO");

    {
      std::ofstream ofs(tmp_mdir / "config.json", std::ios::binary | std::ios::trunc);
      ofs << "{not valid json";
    }
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_INVALID_ARG,
          "malformed config.json must return LOOM_ERR_INVALID_ARG");

    {
      std::ofstream ofs(tmp_mdir / "config.json", std::ios::binary | std::ios::trunc);
      ofs << R"({"architectures":["UnknownFutureArchForCausalLM"]})";
    }
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_UNSUPPORTED_MODEL,
          "unsupported architecture in config.json must return LOOM_ERR_UNSUPPORTED_MODEL");

    {
      std::ofstream ofs(tmp_mdir / "config.json", std::ios::binary | std::ios::trunc);
      ofs << R"({"hidden_size":2048})";
    }
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_UNSUPPORTED_MODEL,
          "config.json missing architectures and model_type must return LOOM_ERR_UNSUPPORTED_MODEL");

    const std::string cfg_file_s = (tmp_mdir / "config.json").string();
    bad_model.hf_model_dir = cfg_file_s.c_str();
    CHECK(loom_engine_init(&bad_model, &engine, &caps) == LOOM_ERR_IO,
          "regular file passed as model dir must return LOOM_ERR_IO");

    std::filesystem::remove_all(tmp_mdir, mec);
  }

  /* 2. Real TOML config file loaded by loom_engine_init + CLI precedence & effective config check! */
  const std::filesystem::path tmp_toml =
      std::filesystem::temp_directory_path() / "loom_test_capi_config.toml";
  {
    std::ofstream ofs(tmp_toml, std::ios::binary | std::ios::trunc);
    ofs << "[engine]\nmax_layers = 3\ncpu_compute_cores = 2\npinned_budget_gib = 24.5\n"
        << "[shuttle]\nvram_budget_gib = 12\nram_budget_gib = 20\n"
        << "[qwen4]\ndense_quant = \"bf16\"\n";
  }
  {
    LoomEngineConfig toml_cfg{};
    toml_cfg.dummy_weights = true;
    toml_cfg.max_layers_override = 0; /* 0 = let TOML fill in 3 */
    toml_cfg.cpu_compute_cores = 0;
    toml_cfg.config_toml_path = tmp_toml.c_str();
    LoomEngineHandle eng = nullptr;
    LoomModelCapabilities c{};
    CHECK(loom_engine_init(&toml_cfg, &eng, &c) == LOOM_OK, "init with valid TOML must succeed");
    CHECK(c.num_layers == 3u, "TOML [engine].max_layers=3 must take effect when CLI override is 0");

    /* Verify loom_engine_get_effective_config reports exact merged TOML config and validates ABI size. */
    LoomEffectiveConfig bad_eff{};
    bad_eff.struct_size = 8u;
    CHECK(loom_engine_get_effective_config(eng, &bad_eff) == LOOM_ERR_INVALID_ARG,
          "mismatched LoomEffectiveConfig.struct_size must be rejected");
    LoomEffectiveConfig bad_pad_eff{};
    bad_pad_eff.struct_size = static_cast<uint32_t>(sizeof(LoomEffectiveConfig));
    bad_pad_eff.reserved_pad = 1u;
    CHECK(loom_engine_get_effective_config(eng, &bad_pad_eff) == LOOM_ERR_INVALID_ARG,
          "non-zero LoomEffectiveConfig.reserved_pad must be rejected");
    CHECK(loom_engine_get_effective_config(nullptr, &bad_eff) == LOOM_ERR_INVALID_ARG,
          "NULL handle rejected by loom_engine_get_effective_config");
    CHECK(loom_engine_get_effective_config(eng, nullptr) == LOOM_ERR_INVALID_ARG,
          "NULL out_cfg rejected by loom_engine_get_effective_config");

    LoomEffectiveConfig eff{};
    eff.struct_size = static_cast<uint32_t>(sizeof(LoomEffectiveConfig));
    CHECK(loom_engine_get_effective_config(eng, &eff) == LOOM_OK,
          "loom_engine_get_effective_config must succeed");
    CHECK(eff.device_id == 0, "effective device_id must be 0");
    CHECK(eff.cpu_compute_cores == 2u, "effective cpu_compute_cores must reflect TOML 2");
    CHECK(eff.cpu_pool_threads == 2u, "effective cpu_pool_threads must reflect TOML 2");
    CHECK(eff.max_layers_override == 3u, "effective max_layers_override must reflect TOML 3");
    CHECK(eff.pinned_budget_bytes == static_cast<uint64_t>(24.5 * 1024.0 * 1024.0 * 1024.0),
          "effective pinned_budget_bytes must reflect TOML 24.5 GiB");
    CHECK(std::fabs(eff.vram_budget_gib - 12.0) < 1e-6,
          "effective vram_budget_gib must reflect TOML 12");
    CHECK(std::fabs(eff.ram_budget_gib - 20.0) < 1e-6,
          "effective ram_budget_gib must reflect TOML 20");
    CHECK(std::strcmp(eff.dense_quant, "bf16") == 0,
          "effective dense_quant must reflect TOML bf16");

    /* Forward-compatible prefix copy: a larger future caller struct_size copies v1 prefix only. */
    alignas(LoomEffectiveConfig) unsigned char future_buf[128];
    std::memset(future_buf, 0xA5, sizeof(future_buf));
    auto* future_eff = reinterpret_cast<LoomEffectiveConfig*>(future_buf);
    future_eff->struct_size = static_cast<uint32_t>(sizeof(future_buf));
    future_eff->reserved_pad = 0u;
    CHECK(loom_engine_get_effective_config(eng, future_eff) == LOOM_OK,
          "larger future LoomEffectiveConfig.struct_size must succeed via prefix copy");
    CHECK(future_eff->struct_size == sizeof(LoomEffectiveConfig),
          "out struct_size must report actual copied byte count");
    CHECK(future_eff->cpu_compute_cores == 2u && std::strcmp(future_eff->dense_quant, "bf16") == 0,
          "prefix fields must be populated for future caller");
    for (size_t b = sizeof(LoomEffectiveConfig); b < sizeof(future_buf); ++b) {
      CHECK(future_buf[b] == 0xA5, "prefix copy must never overwrite caller tail bytes");
    }
    loom_engine_shutdown(eng);

    /* Explicit CLI override (max_layers_override=5, cpu_compute_cores=4) must override TOML. */
    toml_cfg.max_layers_override = 5;
    toml_cfg.cpu_compute_cores = 4;
    CHECK(loom_engine_init(&toml_cfg, &eng, &c) == LOOM_OK, "init with CLI override over TOML must succeed");
    CHECK(c.num_layers == 5u, "CLI max_layers_override must override TOML");
    eff = LoomEffectiveConfig{};
    eff.struct_size = static_cast<uint32_t>(sizeof(LoomEffectiveConfig));
    CHECK(loom_engine_get_effective_config(eng, &eff) == LOOM_OK,
          "effective config after CLI override must succeed");
    CHECK(eff.max_layers_override == 5u && eff.cpu_compute_cores == 4u && eff.cpu_pool_threads == 4u,
          "effective config must reflect CLI overrides over TOML");
    loom_engine_shutdown(eng);
  }
  std::error_code ec;
  std::filesystem::remove(tmp_toml, ec);

  /* 3. Reload cycle (2x init -> step -> shutdown) + full C ABI NULL/bounds checks! */
  for (int cycle = 0; cycle < 2; ++cycle) {
    CHECK(loom_engine_init(&cfg, &engine, &caps) == LOOM_OK, "dummy engine init/reload must succeed");
    uint32_t matched = 0;
    CHECK(loom_seq_create(engine, 100ULL + static_cast<uint64_t>(cycle), nullptr, 0, &matched) == LOOM_OK,
          "loom_seq_create must succeed");

    /* Prefill NULL & bounds checks */
    LoomSamplingParams sp = make_neutral_sp();
    int32_t first_tok = -1;
    CHECK(loom_step_prefill(nullptr, nullptr, &sp, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill null engine");
    LoomPrefillBatchDesc pbad{};
    pbad.num_seqs = 1;
    pbad.total_tokens = 2;
    CHECK(loom_step_prefill(engine, &pbad, &sp, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill null arrays");

    uint64_t sid = 100ULL + static_cast<uint64_t>(cycle);
    uint32_t bad_cu[2] = {0u, 5u}; /* exceeds total_tokens=2 */
    uint32_t pos_off[1] = {0u};
    int32_t ptoks[2] = {10, 20};
    pbad.seq_ids = &sid;
    pbad.cu_seqlens = bad_cu;
    pbad.pos_offsets = pos_off;
    pbad.token_ids = ptoks;
    CHECK(loom_step_prefill(engine, &pbad, &sp, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill bad cu_seqlens");
    CHECK(loom_step_prefill(engine, &pbad, nullptr, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill null sampling");

    /* Invalid sampling params (NaN temperature / negative top_k / out-of-range min_p) rejected cleanly. */
    uint32_t good_cu[2] = {0u, 2u};
    pbad.cu_seqlens = good_cu;
    LoomSamplingParams bad_sp = sp;
    bad_sp.temperature = std::numeric_limits<float>::quiet_NaN();
    CHECK(loom_step_prefill(engine, &pbad, &bad_sp, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill NaN temp rejected");
    bad_sp = sp;
    bad_sp.min_p = 1.5f;
    CHECK(loom_step_prefill(engine, &pbad, &bad_sp, &first_tok) == LOOM_ERR_INVALID_ARG, "prefill bad min_p rejected");

    /* Valid prefill */
    CHECK(loom_step_prefill(engine, &pbad, &sp, &first_tok) == LOOM_OK, "valid prefill succeeds");

    /* Decode NULL checks */
    LoomDecodeBatchDesc dbad{};
    dbad.num_seqs = 1;
    LoomStepOutput dout{};
    CHECK(loom_step_decode_verify(engine, &dbad, &dout) == LOOM_ERR_INVALID_ARG, "decode null arrays");
    uint32_t acc_cnt = 0;
    std::vector<int32_t> acc_toks(caps.max_draft_k + 1u, 0);
    dout.num_seqs = 1;
    dout.accepted_counts = &acc_cnt;
    dout.accepted_tokens = acc_toks.data();
    int32_t last_tok = first_tok;
    uint32_t dk = 2u;
    dbad.seq_ids = &sid;
    dbad.last_token_ids = &last_tok;
    dbad.draft_k = &dk;
    dbad.sampling = &sp;
    CHECK(loom_step_decode_verify(engine, &dbad, &dout) == LOOM_OK, "valid decode succeeds");
    CHECK(acc_cnt >= 1u, "decode returned at least 1 token");

    /* Unified NULL, token_offset bounds, and strict pos_offset checks */
    LoomUnifiedBatchDesc ubad{};
    ubad.num_seqs = 1;
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_ERR_INVALID_ARG, "unified null seqs");
    uint32_t expected_pos = 2u + acc_cnt; /* 2 prefilled + acc_cnt decoded */
    LoomUnifiedSeqDesc usd{};
    usd.seq_id = sid;
    usd.token_offset = 1;
    usd.num_tokens = 2; /* 1 + 2 > total_input_tokens=2 */
    usd.pos_offset = expected_pos;
    usd.is_prefill_chunk = false;
    usd.emit_next_token = true;
    usd.sampling = sp;
    ubad.seqs = &usd;
    ubad.total_input_tokens = 2;
    ubad.token_ids = ptoks;
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_ERR_INVALID_ARG, "unified bounds overflow rejected");

    usd.token_offset = 0;
    usd.num_tokens = 1;
    usd.pos_offset = 0; /* wrong pos_offset must be rejected! */
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_ERR_INVALID_ARG, "unified wrong pos_offset rejected");
    usd.pos_offset = expected_pos;
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_OK, "valid unified step succeeds");
    expected_pos += acc_cnt;

    /* Logprobs validation + loom_seq_set_logit_mask C API tests on dummy engine! */
    LoomSamplingParams bad_lp = sp;
    bad_lp.top_logprobs = LOOM_MAX_TOP_LOGPROBS + 1u;
    CHECK(loom_step_prefill(engine, &pbad, &bad_lp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "top_logprobs > 20 must be rejected");
    bad_lp = sp;
    bad_lp.return_logprobs = 2u;
    CHECK(loom_step_prefill(engine, &pbad, &bad_lp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "return_logprobs > 1 must be rejected");

    CHECK(loom_seq_set_logit_mask(nullptr, sid, nullptr, 0) == LOOM_ERR_INVALID_ARG,
          "set_logit_mask null engine rejected");
    CHECK(loom_seq_set_logit_mask(engine, sid, nullptr, 1) == LOOM_ERR_INVALID_ARG,
          "set_logit_mask null ptr with num_words > 0 rejected");

    uint64_t allow_mask[2] = {0ULL, (1ULL << (77 - 64))}; /* Allow ONLY token 77 */
    CHECK(loom_seq_set_logit_mask(engine, sid, allow_mask, 2u) == LOOM_OK,
          "set_logit_mask valid bitset succeeds");
    std::vector<LoomTokenLogprob> out_lps(caps.max_draft_k + 1u);
    LoomSamplingParams lp_sp = sp;
    lp_sp.return_logprobs = 1u;
    lp_sp.top_logprobs = 5u;
    usd.sampling = lp_sp;
    usd.pos_offset = expected_pos;
    usd.draft_k = 3u; /* constrained sequence must force draft_k = 0 -> acc_cnt == 1 */
    dout.token_logprobs = out_lps.data();
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_OK, "masked unified step with logprobs succeeds");
    CHECK(acc_cnt == 1u, "constrained sequence must emit 1 token (draft_k=0)");
    CHECK(acc_toks[0] == 77, "dummy engine must honor logit mask and emit token 77");
    CHECK(out_lps[0].token_id == 77 && out_lps[0].logprob <= 0.0f && out_lps[0].num_top_logprobs == 5u,
          "dummy engine must populate valid token_logprobs");
    expected_pos += acc_cnt;

    /* Clearing mask restores normal speculative dummy output */
    CHECK(loom_seq_set_logit_mask(engine, sid, nullptr, 0u) == LOOM_OK, "clear logit mask succeeds");
    dout.token_logprobs = nullptr;
    usd.sampling = sp;
    usd.pos_offset = expected_pos;
    CHECK(loom_step_unified(engine, &ubad, &dout) == LOOM_OK, "unmasked unified step succeeds");
    CHECK(acc_cnt == 4u, "clearing mask must restore draft_k=3 -> 4 accepted tokens");

    loom_seq_release(engine, sid, false);
    loom_engine_shutdown(engine);
    engine = nullptr;
  }

  std::printf("[PASS] test_capi_validation_config_and_reload\n");
}

void test_r32_transactional_and_input_bounds() {
  struct EnvCleaner {
    ~EnvCleaner() { ::unsetenv("LOOM_TEST_FAULT_INJECT"); }
  } env_cleaner;
  ::unsetenv("LOOM_TEST_FAULT_INJECT");

  LoomEngineConfig cfg{};
  cfg.dummy_weights = true;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 2;
  LoomEngineHandle engine = nullptr;
  LoomModelCapabilities caps{};
  CHECK(loom_engine_init(&cfg, &engine, &caps) == LOOM_OK, "dummy init must succeed");
  const uint32_t stride = caps.max_draft_k + 1u;
  LoomSamplingParams sp = make_neutral_sp();

  /* 1. Unknown seq_id MUST return LOOM_ERR_NOT_FOUND (no implicit creation!). */
  {
    const uint64_t ghost = 999999ULL;
    const uint32_t cu[2] = {0u, 2u};
    const uint32_t po[1] = {0u};
    const int32_t toks[2] = {10, 20};
    int32_t first_tok = -1;
    LoomPrefillBatchDesc pb{};
    pb.num_seqs = 1;
    pb.seq_ids = &ghost;
    pb.cu_seqlens = cu;
    pb.pos_offsets = po;
    pb.total_tokens = 2;
    pb.token_ids = toks;
    CHECK(loom_step_prefill(engine, &pb, &sp, &first_tok) == LOOM_ERR_NOT_FOUND,
          "prefill unknown seq_id must return LOOM_ERR_NOT_FOUND");

    int32_t last_t = 10;
    uint32_t dk = 0;
    LoomDecodeBatchDesc db{};
    db.num_seqs = 1;
    db.seq_ids = &ghost;
    db.last_token_ids = &last_t;
    db.draft_k = &dk;
    db.sampling = &sp;
    uint32_t acc = UINT32_MAX;
    std::vector<int32_t> out_toks(stride, 0);
    LoomStepOutput so{1, &acc, out_toks.data(), nullptr};
    CHECK(loom_step_decode_verify(engine, &db, &so) == LOOM_ERR_NOT_FOUND,
          "decode unknown seq_id must return LOOM_ERR_NOT_FOUND");

    LoomUnifiedSeqDesc usd{};
    usd.seq_id = ghost;
    usd.token_offset = 0;
    usd.num_tokens = 2;
    usd.pos_offset = 0;
    usd.is_prefill_chunk = true;
    usd.emit_next_token = true;
    usd.sampling = sp;
    LoomUnifiedBatchDesc ub{1, &usd, 2, toks};
    CHECK(loom_step_unified(engine, &ub, &so) == LOOM_ERR_NOT_FOUND,
          "unified unknown seq_id must return LOOM_ERR_NOT_FOUND");
  }

  /* 2. Strict pos_offset == seq_len contract (no silent pos==0 reset!) + duplicate seq_id + OOB tokens. */
  {
    const uint64_t sid = 2001ULL;
    uint32_t matched = 0;
    CHECK(loom_seq_create(engine, sid, nullptr, 0, &matched) == LOOM_OK, "create seq 2001");
    const int32_t toks[4] = {10, 20, 30, 40};
    const uint32_t cu[2] = {0u, 4u};
    uint32_t po[1] = {1u};
    int32_t first_tok = -1;
    LoomPrefillBatchDesc pb{1, &sid, cu, po, 4, toks, nullptr};
    CHECK(loom_step_prefill(engine, &pb, &sp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "prefill pos_offset mismatch (1 != 0) rejected");

    po[0] = 0u;
    CHECK(loom_step_prefill(engine, &pb, &sp, &first_tok) == LOOM_OK, "prefill pos_offset=0 succeeds");
    CHECK(loom_step_prefill(engine, &pb, &sp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "re-prefill at pos_offset=0 must NOT silently reset (4 != 0)");

    /* OOB token IDs rejected across prefill / decode / unified! */
    const int32_t neg_tok[1] = {-1};
    const int32_t hi_tok[1] = {static_cast<int32_t>(caps.vocab_size)};
    const uint32_t cu1[2] = {0u, 1u};
    const uint32_t po4[1] = {4u};
    LoomPrefillBatchDesc pb_oob_lo{1, &sid, cu1, po4, 1, neg_tok, nullptr};
    LoomPrefillBatchDesc pb_oob_hi{1, &sid, cu1, po4, 1, hi_tok, nullptr};
    CHECK(loom_step_prefill(engine, &pb_oob_lo, &sp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "negative prompt token ID rejected");
    CHECK(loom_step_prefill(engine, &pb_oob_hi, &sp, &first_tok) == LOOM_ERR_INVALID_ARG,
          "prompt token ID >= vocab_size rejected");

    uint32_t acc = UINT32_MAX;
    std::vector<int32_t> out_toks(stride, 0);
    LoomStepOutput so{1, &acc, out_toks.data(), nullptr};
    uint32_t dk0 = 0;
    LoomDecodeBatchDesc db_oob{1, &sid, hi_tok, &dk0, nullptr, &sp};
    CHECK(loom_step_decode_verify(engine, &db_oob, &so) == LOOM_ERR_INVALID_ARG,
          "decode OOB last_token_id rejected");

    LoomUnifiedSeqDesc usd{};
    usd.seq_id = sid;
    usd.token_offset = 0;
    usd.num_tokens = 1;
    usd.pos_offset = 4;
    usd.is_prefill_chunk = false;
    usd.emit_next_token = true;
    usd.sampling = sp;
    LoomUnifiedBatchDesc ub_oob{1, &usd, 1, neg_tok};
    CHECK(loom_step_unified(engine, &ub_oob, &so) == LOOM_ERR_INVALID_ARG,
          "unified negative token ID rejected");

    /* Duplicate seq_id in same batch rejected! */
    LoomUnifiedSeqDesc dup_usd[2] = {usd, usd};
    const int32_t ok_tok[1] = {42};
    uint32_t acc2[2] = {UINT32_MAX, UINT32_MAX};
    std::vector<int32_t> out2(2u * stride, 0);
    LoomStepOutput so2{2, acc2, out2.data(), nullptr};
    LoomUnifiedBatchDesc ub_dup{2, dup_usd, 1, ok_tok};
    CHECK(loom_step_unified(engine, &ub_dup, &so2) == LOOM_ERR_INVALID_ARG,
          "duplicate seq_id in unified batch rejected");

    /* Logit mask bounds & non-empty validation! */
    const uint32_t max_words = (caps.vocab_size + 63u) / 64u;
    std::vector<uint64_t> one_word(1, 0ULL);
    CHECK(loom_seq_set_logit_mask(engine, sid, one_word.data(), 1u) == LOOM_ERR_INVALID_ARG,
          "all-zero logit mask rejected");
    CHECK(loom_seq_set_logit_mask(engine, sid, one_word.data(), max_words + 1u) == LOOM_ERR_INVALID_ARG,
          "oversized logit mask num_words > (vocab+63)/64 rejected");
    CHECK(loom_seq_set_logit_mask(engine, sid, one_word.data(), 0x10000000u) == LOOM_ERR_INVALID_ARG,
          "huge 32-GiB logit mask num_words rejected without allocating");
    std::vector<uint64_t> high_only(max_words, 0ULL);
    const uint32_t rem_bits = caps.vocab_size & 63u;
    if (rem_bits > 0u) {
      high_only[max_words - 1u] = 1ULL << rem_bits; /* strictly >= vocab_size! */
      CHECK(loom_seq_set_logit_mask(engine, sid, high_only.data(), max_words) == LOOM_ERR_INVALID_ARG,
            "logit mask with only >= vocab_size bits set rejected");
    }

    /* Duplicate loom_seq_create on an existing seq_id MUST NOT wipe its installed logit mask! */
    uint64_t valid_mask[2] = {0ULL, (1ULL << (77 - 64))};
    CHECK(loom_seq_set_logit_mask(engine, sid, valid_mask, 2u) == LOOM_OK, "install valid logit mask");
    uint32_t dup_matched = 999u;
    CHECK(loom_seq_create(engine, sid, nullptr, 0, &dup_matched) == LOOM_ERR_INVALID_ARG,
          "duplicate loom_seq_create must fail with LOOM_ERR_INVALID_ARG");
    usd.pos_offset = 4;
    usd.draft_k = 3u;
    LoomUnifiedBatchDesc ub_mask_check{1, &usd, 1, ok_tok};
    acc = UINT32_MAX;
    CHECK(loom_step_unified(engine, &ub_mask_check, &so) == LOOM_OK, "masked decode still succeeds");
    CHECK(acc == 1u && out_toks[0] == 77,
          "failed duplicate loom_seq_create must NOT wipe live sequence logit mask");
    CHECK(loom_seq_set_logit_mask(engine, sid, nullptr, 0u) == LOOM_OK, "clear mask");

    CHECK(loom_seq_release(engine, sid, false) == LOOM_OK, "release seq 2001");
  }

  /* 2b. Context boundary clamping: decode near max_context_len with draft_k > 0 clamps cleanly! */
  {
    const uint64_t sid_ctx = 2002ULL;
    uint32_t matched = 0;
    CHECK(loom_seq_create(engine, sid_ctx, nullptr, 0, &matched) == LOOM_OK, "create ctx boundary seq");
    const uint32_t max_ctx = caps.max_context_len;
    std::vector<int32_t> long_prompt(max_ctx - 2u, 15);
    std::vector<int32_t> out_toks(stride, 0);
    uint32_t acc = UINT32_MAX;
    LoomStepOutput so{1, &acc, out_toks.data(), nullptr};

    LoomUnifiedSeqDesc p_usd{};
    p_usd.seq_id = sid_ctx;
    p_usd.token_offset = 0;
    p_usd.num_tokens = max_ctx - 2u;
    p_usd.pos_offset = 0;
    p_usd.is_prefill_chunk = true;
    p_usd.emit_next_token = true;
    p_usd.sampling = sp;
    LoomUnifiedBatchDesc p_ub{1, &p_usd, max_ctx - 2u, long_prompt.data()};
    CHECK(loom_step_unified(engine, &p_ub, &so) == LOOM_OK, "prefill max_ctx-2 succeeds");

    /* Only 2 positions remain (max_ctx-2, max_ctx-1): requesting draft_k=5 MUST clamp k=1 -> acc==2! */
    const int32_t t0 = out_toks[0];
    LoomUnifiedSeqDesc d_usd{};
    d_usd.seq_id = sid_ctx;
    d_usd.token_offset = 0;
    d_usd.num_tokens = 1;
    d_usd.pos_offset = max_ctx - 2u;
    d_usd.draft_k = caps.max_draft_k;
    d_usd.is_prefill_chunk = false;
    d_usd.emit_next_token = true;
    d_usd.sampling = sp;
    LoomUnifiedBatchDesc d_ub{1, &d_usd, 1, &t0};
    acc = UINT32_MAX;
    CHECK(loom_step_unified(engine, &d_ub, &so) == LOOM_OK, "decode near max_context_len clamps draft_k cleanly");
    CHECK(acc == 2u, "decode at max_ctx-2 must accept exactly 2 tokens without overflowing max_context_len");

    /* Now at pos == max_ctx: further decode MUST return LOOM_ERR_INVALID_ARG! */
    d_usd.pos_offset = max_ctx;
    acc = UINT32_MAX;
    CHECK(loom_step_unified(engine, &d_ub, &so) == LOOM_ERR_INVALID_ARG,
          "decode at max_context_len must be rejected with LOOM_ERR_INVALID_ARG");
    CHECK(loom_seq_release(engine, sid_ctx, false) == LOOM_OK, "release ctx boundary seq");
  }

  /* 3. Pre-commit fault injection: retry yields 100% bit-exact identical tokens to fault-free run! */
  {
    auto run_seq = [&](uint64_t sid, bool inject_faults, std::vector<int32_t>& emitted) {
      emitted.clear();
      uint32_t matched = 0;
      CHECK(loom_seq_create(engine, sid, nullptr, 0, &matched) == LOOM_OK, "create retry seq");
      const int32_t prompt[4] = {11, 22, 33, 44};
      std::vector<int32_t> out_toks(stride, 0);
      uint32_t acc = UINT32_MAX;
      LoomStepOutput so{1, &acc, out_toks.data(), nullptr};

      LoomUnifiedSeqDesc p_usd{};
      p_usd.seq_id = sid;
      p_usd.token_offset = 0;
      p_usd.num_tokens = 4;
      p_usd.pos_offset = 0;
      p_usd.is_prefill_chunk = true;
      p_usd.emit_next_token = true;
      p_usd.sampling = sp;
      LoomUnifiedBatchDesc p_ub{1, &p_usd, 4, prompt};

      if (inject_faults) {
        ::setenv("LOOM_TEST_FAULT_INJECT", "pre_commit_oom", 1);
        acc = UINT32_MAX;
        CHECK(loom_step_unified(engine, &p_ub, &so) == LOOM_ERR_OOM_VRAM,
              "pre-commit OOM returns LOOM_ERR_OOM_VRAM");
        CHECK(acc == UINT32_MAX, "pre-commit OOM must not publish accepted_counts");
        ::unsetenv("LOOM_TEST_FAULT_INJECT");
      }
      acc = UINT32_MAX;
      CHECK(loom_step_unified(engine, &p_ub, &so) == LOOM_OK, "prefill succeeds after pre-commit retry");
      CHECK(acc == 1u, "prefill emitted 1 token");
      emitted.push_back(out_toks[0]);

      uint32_t cur_pos = 4u;
      int32_t cur_tok = out_toks[0];
      for (int step = 0; step < 3; ++step) {
        LoomUnifiedSeqDesc d_usd{};
        d_usd.seq_id = sid;
        d_usd.token_offset = 0;
        d_usd.num_tokens = 1;
        d_usd.pos_offset = cur_pos;
        d_usd.draft_k = 2u;
        d_usd.is_prefill_chunk = false;
        d_usd.emit_next_token = true;
        d_usd.sampling = sp;
        LoomUnifiedBatchDesc d_ub{1, &d_usd, 1, &cur_tok};
        if (inject_faults && step == 1) {
          ::setenv("LOOM_TEST_FAULT_INJECT", "pre_commit_capacity", 1);
          acc = UINT32_MAX;
          CHECK(loom_step_unified(engine, &d_ub, &so) == LOOM_ERR_CAPACITY,
                "pre-commit capacity returns LOOM_ERR_CAPACITY");
          CHECK(acc == UINT32_MAX, "pre-commit capacity must not publish accepted_counts");
          ::unsetenv("LOOM_TEST_FAULT_INJECT");
        }
        acc = UINT32_MAX;
        CHECK(loom_step_unified(engine, &d_ub, &so) == LOOM_OK, "decode step succeeds");
        for (uint32_t j = 0; j < acc; ++j) emitted.push_back(out_toks[j]);
        cur_pos += acc;
        cur_tok = out_toks[acc - 1u];
      }
      CHECK(loom_seq_release(engine, sid, false) == LOOM_OK, "release retry seq");
    };

    std::vector<int32_t> clean, retried;
    run_seq(3001ULL, false, clean);
    run_seq(3002ULL, true, retried);
    CHECK(clean == retried && clean.size() == 10u,
          "retried sequence after pre-commit OOM/CAPACITY must match fault-free run bit-identically");
  }

  /* 4. Post-mutation failure returns LOOM_ERR_SEQ_CORRUPT, poisons future steps, and blocks prefix cache! */
  {
    /* Compute chained block-16 hash matching KvPrefixCache::compute_block_hashes. */
    auto hash_blk16 = [](const int32_t* toks) -> uint64_t {
      uint64_t h = 0x9E3779B97F4A7C15ULL;
      for (int i = 0; i < 16; ++i) {
        uint64_t x = h ^ static_cast<uint64_t>(static_cast<int64_t>(toks[i]));
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h = x ^ (x >> 31);
      }
      return h;
    };

    std::vector<int32_t> unique_prompt(16);
    for (int i = 0; i < 16; ++i) unique_prompt[static_cast<size_t>(i)] = 7000 + i;
    const uint64_t blk_hash = hash_blk16(unique_prompt.data());

    const uint64_t sid_bad = 4001ULL;
    uint32_t matched = 0;
    CHECK(loom_seq_create(engine, sid_bad, &blk_hash, 1, &matched) == LOOM_OK, "create seq 4001");
    CHECK(matched == 0u, "fresh unique prompt starts cold");

    /* Prefill 16 tokens cleanly WITHOUT publishing prefix yet (emit_next_token=false). */
    std::vector<int32_t> out_toks(stride, 0);
    uint32_t acc = UINT32_MAX;
    LoomStepOutput so{1, &acc, out_toks.data(), nullptr};
    LoomUnifiedSeqDesc p_usd{};
    p_usd.seq_id = sid_bad;
    p_usd.token_offset = 0;
    p_usd.num_tokens = 16;
    p_usd.pos_offset = 0;
    p_usd.is_prefill_chunk = true;
    p_usd.emit_next_token = false;
    p_usd.sampling = sp;
    LoomUnifiedBatchDesc p_ub{1, &p_usd, 16, unique_prompt.data()};
    CHECK(loom_step_unified(engine, &p_ub, &so) == LOOM_OK, "intermediate prefill chunk succeeds");

    /* Inject post-mutation corruption on next chunk! */
    const int32_t tail_tok = 7099;
    LoomUnifiedSeqDesc t_usd{};
    t_usd.seq_id = sid_bad;
    t_usd.token_offset = 0;
    t_usd.num_tokens = 1;
    t_usd.pos_offset = 16;
    t_usd.is_prefill_chunk = true;
    t_usd.emit_next_token = true;
    t_usd.sampling = sp;
    LoomUnifiedBatchDesc t_ub{1, &t_usd, 1, &tail_tok};
    ::setenv("LOOM_TEST_FAULT_INJECT", "post_mutation_corrupt", 1);
    acc = UINT32_MAX;
    CHECK(loom_step_unified(engine, &t_ub, &so) == LOOM_ERR_SEQ_CORRUPT,
          "post-mutation error returns LOOM_ERR_SEQ_CORRUPT");
    CHECK(acc == UINT32_MAX, "corrupt step must NOT publish accepted_counts");
    ::unsetenv("LOOM_TEST_FAULT_INJECT");

    /* Subsequent step on poisoned sequence MUST immediately fail with LOOM_ERR_SEQ_CORRUPT! */
    CHECK(loom_step_unified(engine, &t_ub, &so) == LOOM_ERR_SEQ_CORRUPT,
          "subsequent step on poisoned sequence immediately rejected with LOOM_ERR_SEQ_CORRUPT");

    /* Release with keep_as_prefix=true MUST NOT publish poisoned sequence to prefix cache! */
    CHECK(loom_seq_release(engine, sid_bad, /*keep_as_prefix=*/true) == LOOM_OK, "release poisoned seq");

    const uint64_t sid_probe = 4002ULL;
    uint32_t probe_matched = 999u;
    CHECK(loom_seq_create(engine, sid_probe, &blk_hash, 1, &probe_matched) == LOOM_OK, "create probe seq");
    CHECK(probe_matched == 0u, "corrupt sequence must NEVER be snapshotted into prefix cache");
    CHECK(loom_seq_release(engine, sid_probe, false) == LOOM_OK, "release probe seq");
  }

  loom_engine_shutdown(engine);

  /* 5. DSV4.1 dspark_block_size bounds validation (0, 9, 32 rejected before any buffer OOB!). */
  {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "loom_test_r32_bad_dspark";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string dir_s = tmp_dir.string();
    for (const char* bad_bs_json : {"0", "9", "32", "-1", "5.5", "1e30", "\"32\""}) {
      {
        std::ofstream ofs(tmp_dir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << R"({"architectures":["DeepseekV41ForCausalLM"],"dspark_block_size":)" << bad_bs_json << "}";
      }
      LoomEngineConfig dcfg{};
      dcfg.hf_model_dir = dir_s.c_str();
      dcfg.dummy_weights = false;
      dcfg.cpu_compute_cores = 2;
      LoomEngineHandle deng = nullptr;
      LoomModelCapabilities dcaps{};
      CHECK(loom_engine_init(&dcfg, &deng, &dcaps) == LOOM_ERR_UNSUPPORTED_MODEL,
            "out-of-range dspark_block_size must be rejected with LOOM_ERR_UNSUPPORTED_MODEL");
      CHECK(deng == nullptr, "failed dspark_block_size init must not leak engine handle");
    }
    std::filesystem::remove_all(tmp_dir, ec);
  }

  std::printf("[PASS] test_r32_transactional_and_input_bounds\n");
}

void test_p1_abi_firewall_versioning_and_single_engine() {
  /* Complete C/C++ ABI layout static_asserts mirroring legacy v1 ABI offsets + v2 tail extension
   * and matching server/ffi/src/lib.rs 100%! */
  static_assert(sizeof(LoomEngineConfig) == 56 && alignof(LoomEngineConfig) == 8, "LoomEngineConfig size/align");
  static_assert(offsetof(LoomEngineConfig, hf_model_dir) == 0 &&
                    offsetof(LoomEngineConfig, config_toml_path) == 8 &&
                    offsetof(LoomEngineConfig, max_layers_override) == 16 &&
                    offsetof(LoomEngineConfig, dummy_weights) == 20 &&
                    offsetof(LoomEngineConfig, enable_trace) == 21 &&
                    offsetof(LoomEngineConfig, cpu_compute_cores) == 24 &&
                    offsetof(LoomEngineConfig, pinned_budget_bytes) == 32 &&
                    offsetof(LoomEngineConfig, device_id) == 40 &&
                    offsetof(LoomEngineConfig, reserved_pad) == 44 &&
                    offsetof(LoomEngineConfig, struct_size) == 48 &&
                    offsetof(LoomEngineConfig, reserved_abi_pad) == 52,
                "LoomEngineConfig offsets");
  static_assert(sizeof(LoomSamplingParams) == 48 && alignof(LoomSamplingParams) == 8, "LoomSamplingParams size/align");
  static_assert(offsetof(LoomSamplingParams, temperature) == 0 && offsetof(LoomSamplingParams, top_p) == 4 &&
                    offsetof(LoomSamplingParams, top_k) == 8 && offsetof(LoomSamplingParams, seed) == 16 &&
                    offsetof(LoomSamplingParams, min_p) == 24 && offsetof(LoomSamplingParams, return_logprobs) == 44,
                "LoomSamplingParams offsets");
  static_assert(sizeof(LoomModelCapabilities) == 48 && alignof(LoomModelCapabilities) == 4, "LoomModelCapabilities");
  static_assert(sizeof(LoomTelemetrySnapshot) == 168 && alignof(LoomTelemetrySnapshot) == 8, "LoomTelemetrySnapshot");
  static_assert(sizeof(LoomTokenLogprob) == 176 && alignof(LoomTokenLogprob) == 4, "LoomTokenLogprob");

  /* Real legacy-header binary compatibility test: exact legacy v1 ABI structs surrounded by 0xAA poison! */
  struct LegacyLoomEngineConfigV1 {
    const char* hf_model_dir;
    const char* config_toml_path;
    uint32_t max_layers_override;
    bool dummy_weights;
    bool enable_trace;
    uint32_t cpu_compute_cores;
    uint64_t pinned_budget_bytes;
    int32_t device_id;
    uint32_t reserved_pad;
  };
  static_assert(sizeof(LegacyLoomEngineConfigV1) == 48 && alignof(LegacyLoomEngineConfigV1) == 8, "V1 config size");
  static_assert(offsetof(LegacyLoomEngineConfigV1, hf_model_dir) == 0 &&
                    offsetof(LegacyLoomEngineConfigV1, config_toml_path) == 8 &&
                    offsetof(LegacyLoomEngineConfigV1, max_layers_override) == 16 &&
                    offsetof(LegacyLoomEngineConfigV1, dummy_weights) == 20 &&
                    offsetof(LegacyLoomEngineConfigV1, enable_trace) == 21 &&
                    offsetof(LegacyLoomEngineConfigV1, cpu_compute_cores) == 24 &&
                    offsetof(LegacyLoomEngineConfigV1, pinned_budget_bytes) == 32 &&
                    offsetof(LegacyLoomEngineConfigV1, device_id) == 40 &&
                    offsetof(LegacyLoomEngineConfigV1, reserved_pad) == 44,
                "V1 config offsets must match legacy v1 ABI layout verbatim");

  struct LegacyLoomSamplingParamsV1 {
    float temperature;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    float min_p;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    uint32_t top_logprobs;
    uint32_t return_logprobs;
  };
  static_assert(sizeof(LegacyLoomSamplingParamsV1) == 48 && alignof(LegacyLoomSamplingParamsV1) == 8, "V1 sp size");
  static_assert(offsetof(LegacyLoomSamplingParamsV1, temperature) == 0 &&
                    offsetof(LegacyLoomSamplingParamsV1, top_p) == 4 &&
                    offsetof(LegacyLoomSamplingParamsV1, top_k) == 8 &&
                    offsetof(LegacyLoomSamplingParamsV1, seed) == 16 &&
                    offsetof(LegacyLoomSamplingParamsV1, return_logprobs) == 44,
                "V1 sampling offsets must match legacy v1 ABI layout verbatim");

  struct EnvCleaner {
    ~EnvCleaner() { ::unsetenv("LOOM_TEST_FAULT_INJECT"); }
  } env_cleaner;
  ::unsetenv("LOOM_TEST_FAULT_INJECT");

  /* 0. Dynamic ABI version query + real legacy-v1 binary compatibility with 0xAA stack tail poison! */
  CHECK(loom_abi_version() == LOOM_ABI_VERSION && loom_abi_version() == 2u,
        "loom_abi_version() must return LOOM_ABI_VERSION (2)");
  CHECK(loom_last_error() != nullptr, "loom_last_error() must never return NULL");
  {
    struct PoisonedV1Config {
      LegacyLoomEngineConfigV1 v1;
      uint8_t tail_poison[16];
    } pcfg{};
    std::memset(pcfg.tail_poison, 0xAA, sizeof(pcfg.tail_poison));
    pcfg.v1.dummy_weights = true;
    pcfg.v1.max_layers_override = 3;
    pcfg.v1.cpu_compute_cores = 2;
    LoomEngineHandle v1_eng = nullptr;
    LoomModelCapabilities v1_caps{};
    /* Passing poisoned 48B v1 struct to v1 loom_engine_init() MUST succeed (never reads tail bytes 48..55)! */
    CHECK(loom_engine_init(reinterpret_cast<const LoomEngineConfig*>(&pcfg.v1), &v1_eng, &v1_caps) == LOOM_OK,
          "legacy v1 LoomEngineConfig with 0xAA tail poison must succeed via loom_engine_init()");
    CHECK(v1_eng != nullptr && v1_caps.num_layers == 3u,
          "legacy v1 loom_engine_init() must read exact v1 max_layers_override=3");

    /* Also exercise LegacyLoomSamplingParamsV1 with 0xAA tail poison via loom_step_prefill! */
    uint32_t matched = 0;
    CHECK(loom_seq_create(v1_eng, 8001ULL, nullptr, 0, &matched) == LOOM_OK, "v1 seq_create");
    struct PoisonedV1Sampling {
      LegacyLoomSamplingParamsV1 v1;
      uint8_t tail_poison[16];
    } psp{};
    std::memset(psp.tail_poison, 0xAA, sizeof(psp.tail_poison));
    psp.v1.temperature = 0.0f;
    psp.v1.top_p = 1.0f;
    psp.v1.top_k = 1;
    psp.v1.repetition_penalty = 1.0f;
    const uint64_t sid = 8001ULL;
    const int32_t ptoks[2] = {10, 20};
    const uint32_t cu[2] = {0u, 2u};
    const uint32_t po[1] = {0u};
    int32_t first_tok = -1;
    LoomPrefillBatchDesc pb{1, &sid, cu, po, 2, ptoks, nullptr};
    CHECK(loom_step_prefill(v1_eng, &pb, reinterpret_cast<const LoomSamplingParams*>(&psp.v1), &first_tok) == LOOM_OK,
          "legacy v1 LoomSamplingParams with 0xAA tail poison must succeed via loom_step_prefill()");
    CHECK(loom_seq_release(v1_eng, sid, false) == LOOM_OK, "v1 seq_release");
    loom_engine_shutdown(v1_eng);

    /* Passing that exact same poisoned 48B struct (0xAAAAAAAA at offset 48) to strict loom_engine_init_v2()
     * MUST fail cleanly with LOOM_ERR_INVALID_ARG + struct_size diagnostic! */
    v1_eng = nullptr;
    CHECK(loom_engine_init_v2(reinterpret_cast<const LoomEngineConfig*>(&pcfg.v1), &v1_eng, &v1_caps) ==
              LOOM_ERR_INVALID_ARG,
          "loom_engine_init_v2 must reject non-matching struct_size (0xAAAAAAAA)");
    CHECK(v1_eng == nullptr && std::strstr(loom_last_error(), "struct_size") != nullptr,
          "loom_engine_init_v2 rejection must report struct_size in loom_last_error()");
  }

  /* 1. Strict loom_engine_init_v2 struct_size & reserved_abi_pad validation + loom_last_error()! */
  LoomEngineHandle eng1 = nullptr;
  LoomModelCapabilities caps1{};
  {
    LoomEngineConfig bad_sz{};
    bad_sz.dummy_weights = true;
    bad_sz.max_layers_override = 2;
    bad_sz.cpu_compute_cores = 2;

    /* struct_size == 0 must be rejected by strict loom_engine_init_v2! */
    bad_sz.struct_size = 0u;
    CHECK(loom_engine_init_v2(&bad_sz, &eng1, &caps1) == LOOM_ERR_INVALID_ARG,
          "loom_engine_init_v2 must reject struct_size == 0");
    CHECK(eng1 == nullptr && std::strstr(loom_last_error(), "struct_size") != nullptr,
          "loom_last_error() must explain struct_size mismatch for 0");

    /* Truncated v1 size (48) must be rejected by loom_engine_init_v2! */
    bad_sz.struct_size = 48u;
    CHECK(loom_engine_init_v2(&bad_sz, &eng1, &caps1) == LOOM_ERR_INVALID_ARG,
          "loom_engine_init_v2 must reject truncated v1 struct_size == 48");

    /* Oversized unknown struct_size must be rejected by loom_engine_init_v2! */
    bad_sz.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig) + 16u);
    CHECK(loom_engine_init_v2(&bad_sz, &eng1, &caps1) == LOOM_ERR_INVALID_ARG,
          "oversized LoomEngineConfig.struct_size must return LOOM_ERR_INVALID_ARG");

    /* Non-zero reserved_abi_pad must be rejected by loom_engine_init_v2! */
    bad_sz.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
    bad_sz.reserved_abi_pad = 1u;
    CHECK(loom_engine_init_v2(&bad_sz, &eng1, &caps1) == LOOM_ERR_INVALID_ARG,
          "non-zero reserved_abi_pad must return LOOM_ERR_INVALID_ARG");
    CHECK(std::strstr(loom_last_error(), "reserved_abi_pad") != nullptr,
          "loom_last_error() must explain reserved_abi_pad violation");
  }

  /* 2. Real HF checkpoint path (dummy_weights=false) MUST reject synthetic aliases "mock" & "dummy"
   *    in BOTH model_type and architectures with LOOM_ERR_UNSUPPORTED_MODEL (-6) before pool init! */
  {
    const std::filesystem::path tmp_mdir =
        std::filesystem::temp_directory_path() / "loom_test_p1_synthetic_alias";
    std::error_code ec;
    std::filesystem::remove_all(tmp_mdir, ec);
    std::filesystem::create_directories(tmp_mdir, ec);
    const std::string dir_s = tmp_mdir.string();

    const char* bad_configs[] = {
        R"({"model_type":"mock"})",
        R"({"model_type":"dummy"})",
        R"({"architectures":["mock"]})",
        R"({"architectures":["dummy"]})",
    };
    for (const char* cfg_json : bad_configs) {
      {
        std::ofstream ofs(tmp_mdir / "config.json", std::ios::binary | std::ios::trunc);
        ofs << cfg_json;
      }
      LoomEngineConfig real_cfg{};
      real_cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
      real_cfg.dummy_weights = false;
      real_cfg.hf_model_dir = dir_s.c_str();
      real_cfg.cpu_compute_cores = 2;
      LoomEngineHandle real_eng = nullptr;
      LoomModelCapabilities real_caps{};
      CHECK(loom_engine_init_v2(&real_cfg, &real_eng, &real_caps) == LOOM_ERR_UNSUPPORTED_MODEL,
            "real HF path must reject synthetic mock/dummy aliases with LOOM_ERR_UNSUPPORTED_MODEL (-6)");
      CHECK(real_eng == nullptr, "rejected synthetic alias must not leak engine handle");
      CHECK(loom_last_error() != nullptr && loom_last_error()[0] != '\0',
            "rejected synthetic alias must populate loom_last_error()");
    }
    std::filesystem::remove_all(tmp_mdir, ec);
  }

  /* 3. Valid loom_engine_init_v2 succeeds and clears loom_last_error() to ""! */
  LoomEngineConfig cfg{};
  cfg.struct_size = static_cast<uint32_t>(sizeof(LoomEngineConfig));
  cfg.dummy_weights = true;
  cfg.max_layers_override = 2;
  cfg.cpu_compute_cores = 2;
  CHECK(loom_engine_init_v2(&cfg, &eng1, &caps1) == LOOM_OK, "valid loom_engine_init_v2 must succeed");
  CHECK(loom_last_error() != nullptr && loom_last_error()[0] == '\0',
        "LOOM_OK must clear loom_last_error() to empty string");

  /* 4. Single-engine-per-process guard: concurrent second init (v1 OR v2) MUST fail with LOOM_ERR_CAPACITY! */
  {
    LoomEngineHandle eng2 = nullptr;
    LoomModelCapabilities caps2{};
    CHECK(loom_engine_init_v2(&cfg, &eng2, &caps2) == LOOM_ERR_CAPACITY,
          "concurrent second loom_engine_init_v2 must be rejected with LOOM_ERR_CAPACITY");
    CHECK(eng2 == nullptr, "rejected second init must leave out_handle NULL");
    const char* err = loom_last_error();
    CHECK(err != nullptr && std::strstr(err, "single-engine") != nullptr,
          "loom_last_error() must explain single-engine-per-process contract");

    CHECK(loom_engine_init(&cfg, &eng2, &caps2) == LOOM_ERR_CAPACITY,
          "concurrent second v1 loom_engine_init must also be rejected with LOOM_ERR_CAPACITY");
  }

  /* 5. Real C++ exception firewall across extern "C" boundary (std::bad_alloc, std::exception, unknown)! */
  const uint64_t sid = 9001ULL;
  uint32_t matched = 0;
  CHECK(loom_seq_create(eng1, sid, nullptr, 0, &matched) == LOOM_OK, "create seq 9001 on live engine");
  CHECK(loom_last_error()[0] == '\0', "loom_seq_create LOOM_OK clears loom_last_error()");

  const uint32_t stride = caps1.max_draft_k + 1u;
  std::vector<int32_t> out_toks(stride, 0);
  uint32_t acc = UINT32_MAX;
  LoomStepOutput so{1, &acc, out_toks.data(), nullptr};
  const int32_t ptoks[2] = {10, 20};
  LoomUnifiedSeqDesc usd{};
  usd.seq_id = sid;
  usd.token_offset = 0;
  usd.num_tokens = 2;
  usd.pos_offset = 0;
  usd.is_prefill_chunk = true;
  usd.emit_next_token = true;
  usd.sampling = make_neutral_sp();
  LoomUnifiedBatchDesc ub{1, &usd, 2, ptoks};

  ::setenv("LOOM_TEST_FAULT_INJECT", "throw_bad_alloc", 1);
  acc = UINT32_MAX;
  CHECK(loom_step_unified(eng1, &ub, &so) == LOOM_ERR_OOM_HOST,
        "std::bad_alloc across extern C boundary must map to LOOM_ERR_OOM_HOST");
  CHECK(acc == UINT32_MAX, "caught bad_alloc must not publish accepted_counts");
  CHECK(loom_last_error()[0] != '\0', "caught bad_alloc must populate loom_last_error()");

  ::setenv("LOOM_TEST_FAULT_INJECT", "throw_runtime_error", 1);
  acc = UINT32_MAX;
  CHECK(loom_step_unified(eng1, &ub, &so) == LOOM_ERR_INTERNAL,
        "std::exception across extern C boundary must map to LOOM_ERR_INTERNAL");
  CHECK(std::strstr(loom_last_error(), "pre-mutation C++ exception") != nullptr,
        "caught std::exception must preserve e.what() in loom_last_error()");

  ::setenv("LOOM_TEST_FAULT_INJECT", "throw_unknown", 1);
  acc = UINT32_MAX;
  CHECK(loom_step_unified(eng1, &ub, &so) == LOOM_ERR_INTERNAL,
        "non-standard C++ exception across extern C boundary must map to LOOM_ERR_INTERNAL");
  CHECK(std::strstr(loom_last_error(), "unknown C++ exception") != nullptr,
        "caught unknown exception must populate descriptive loom_last_error()");

  ::unsetenv("LOOM_TEST_FAULT_INJECT");
  acc = UINT32_MAX;
  CHECK(loom_step_unified(eng1, &ub, &so) == LOOM_OK, "valid step succeeds cleanly after pre-mutation exceptions");
  CHECK(acc == 1u && loom_last_error()[0] == '\0', "LOOM_OK after exceptions clears loom_last_error()");

  /* 5b. Post-mutation exception poisoning (std::bad_alloc, std::runtime_error, unknown) +
   *     partial-batch poisoning + no-replay + no-prefix-cache-insertion +
   *     best-effort prefix-publish OOM resilience + multi-subchunk monotonic latch! */
  {
    /* Direct unit test of loom::run_post_mutation_guarded() covering pre- vs post-mutation. */
    bool poisoned = false;
    bool mutated = false;
    LoomStatus st_pre = loom::run_post_mutation_guarded(
        nullptr, mutated, [&]() noexcept { poisoned = true; },
        []() -> LoomStatus { throw std::bad_alloc(); });
    CHECK(st_pre == LOOM_ERR_OOM_HOST && !poisoned,
          "run_post_mutation_guarded before mutation must return LOOM_ERR_OOM_HOST without poisoning");

    mutated = true;
    LoomStatus st_post_oom = loom::run_post_mutation_guarded(
        nullptr, mutated, [&]() noexcept { poisoned = true; },
        []() -> LoomStatus { throw std::bad_alloc(); });
    CHECK(st_post_oom == LOOM_ERR_SEQ_CORRUPT && poisoned,
          "run_post_mutation_guarded after mutation bad_alloc must poison and return LOOM_ERR_SEQ_CORRUPT");

    poisoned = false;
    mutated = true;
    LoomStatus st_post_rt = loom::run_post_mutation_guarded(
        nullptr, mutated, [&]() noexcept { poisoned = true; },
        []() -> LoomStatus { throw std::runtime_error("boom"); });
    CHECK(st_post_rt == LOOM_ERR_SEQ_CORRUPT && poisoned,
          "run_post_mutation_guarded after mutation runtime_error must poison and return LOOM_ERR_SEQ_CORRUPT");

    poisoned = false;
    mutated = true;
    LoomStatus st_post_unk = loom::run_post_mutation_guarded(
        nullptr, mutated, [&]() noexcept { poisoned = true; },
        []() -> LoomStatus { throw 7; });
    CHECK(st_post_unk == LOOM_ERR_SEQ_CORRUPT && poisoned,
          "run_post_mutation_guarded after mutation unknown throw must poison and return LOOM_ERR_SEQ_CORRUPT");
  }

  /* Helper to build a unique 64-token (1 full Radix prefix block) prompt. */
  auto make_block_tokens = [](int32_t base) {
    std::vector<int32_t> toks(loom::blocks::KvPrefixCache::kBlockTokens);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = base + static_cast<int32_t>(i);
    return toks;
  };

  /* 5c. Post-mutation bad_alloc & runtime_error on unified step: MUST return LOOM_ERR_SEQ_CORRUPT,
   *     never replay on retry, and never insert poisoned sequence into prefix cache on release! */
  for (int mode = 0; mode < 2; ++mode) {
    const uint64_t psid = (mode == 0) ? 9101ULL : 9102ULL;
    const auto pblock = make_block_tokens((mode == 0) ? 1000 : 2000);
    const auto phashes = loom::blocks::KvPrefixCache::compute_block_hashes(pblock.data(), pblock.size());
    CHECK(phashes.size() == 1u, "64 tokens produce 1 prefix block hash");

    uint32_t m_init = 99;
    CHECK(loom_seq_create(eng1, psid, phashes.data(), 1u, &m_init) == LOOM_OK && m_init == 0u,
          "fresh sequence must start with 0 matched prefix tokens");

    LoomUnifiedSeqDesc psd{};
    psd.seq_id = psid;
    psd.token_offset = 0;
    psd.num_tokens = static_cast<uint32_t>(pblock.size());
    psd.pos_offset = 0;
    psd.is_prefill_chunk = true;
    psd.emit_next_token = true;
    psd.sampling = make_neutral_sp();
    LoomUnifiedBatchDesc pub{1, &psd, static_cast<uint32_t>(pblock.size()), pblock.data()};

    ::setenv("LOOM_TEST_FAULT_INJECT",
             (mode == 0) ? "post_mutation_throw_bad_alloc" : "post_mutation_throw_runtime_error", 1);
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &pub, &so) == LOOM_ERR_SEQ_CORRUPT,
          "post-mutation exception MUST poison sequence and return LOOM_ERR_SEQ_CORRUPT (not retryable OOM/INTERNAL)");
    CHECK(acc == UINT32_MAX, "post-mutation exception must preserve caller UINT32_MAX sentinel");
    CHECK(loom_last_error()[0] != '\0', "post-mutation exception must populate loom_last_error()");

    ::unsetenv("LOOM_TEST_FAULT_INJECT");
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &pub, &so) == LOOM_ERR_SEQ_CORRUPT,
          "retrying a post-mutation poisoned sequence MUST immediately fail with LOOM_ERR_SEQ_CORRUPT");
    CHECK(loom_seq_release(eng1, psid, true) == LOOM_OK, "release poisoned seq with keep_as_prefix=true");

    const uint64_t check_sid = psid + 50ULL;
    uint32_t m_after = 99;
    CHECK(loom_seq_create(eng1, check_sid, phashes.data(), 1u, &m_after) == LOOM_OK && m_after == 0u,
          "poisoned sequence released with keep_as_prefix=true MUST NOT be inserted into prefix cache");
    CHECK(loom_seq_release(eng1, check_sid, false) == LOOM_OK, "release check seq");
  }

  /* 5d. Partial multi-sequence batch (B=2): item 0 commits cleanly, item 1 throws post-mutation bad_alloc! */
  {
    const uint64_t s_ok = 9201ULL;
    const uint64_t s_fail = 9202ULL;
    uint32_t m0 = 0, m1 = 0;
    CHECK(loom_seq_create(eng1, s_ok, nullptr, 0, &m0) == LOOM_OK, "create s_ok");
    CHECK(loom_seq_create(eng1, s_fail, nullptr, 0, &m1) == LOOM_OK, "create s_fail");

    const int32_t btoks[4] = {11, 12, 21, 22};
    LoomUnifiedSeqDesc bsd[2]{};
    bsd[0].seq_id = s_ok;   bsd[0].token_offset = 0; bsd[0].num_tokens = 2; bsd[0].pos_offset = 0;
    bsd[0].is_prefill_chunk = true; bsd[0].emit_next_token = true; bsd[0].sampling = make_neutral_sp();
    bsd[1].seq_id = s_fail; bsd[1].token_offset = 2; bsd[1].num_tokens = 2; bsd[1].pos_offset = 0;
    bsd[1].is_prefill_chunk = true; bsd[1].emit_next_token = true; bsd[1].sampling = make_neutral_sp();
    LoomUnifiedBatchDesc bub{2, bsd, 4, btoks};
    uint32_t bacc[2] = {UINT32_MAX, UINT32_MAX};
    std::vector<int32_t> bout(2u * stride, 0);
    LoomStepOutput bso{2, bacc, bout.data(), nullptr};

    ::setenv("LOOM_TEST_FAULT_INJECT", "post_mutation_partial_throw_bad_alloc", 1);
    CHECK(loom_step_unified(eng1, &bub, &bso) == LOOM_ERR_SEQ_CORRUPT,
          "partial batch post-mutation bad_alloc on item 1 must return LOOM_ERR_SEQ_CORRUPT");
    CHECK(bacc[0] == 1u, "already-committed earlier item 0 must remain published");
    CHECK(bacc[1] == UINT32_MAX, "uncommitted poisoned item 1 must keep UINT32_MAX sentinel");

    ::unsetenv("LOOM_TEST_FAULT_INJECT");
    /* Item 1 must be poisoned, while item 0 continues decoding cleanly! */
    LoomUnifiedBatchDesc retry_fail{1, &bsd[1], 4, btoks};
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &retry_fail, &so) == LOOM_ERR_SEQ_CORRUPT,
          "poisoned item 1 in partial batch must reject retry with LOOM_ERR_SEQ_CORRUPT");
    const int32_t dec_tok = bout[0];
    LoomUnifiedSeqDesc dec_ok{};
    dec_ok.seq_id = s_ok; dec_ok.token_offset = 0; dec_ok.num_tokens = 1; dec_ok.pos_offset = 2;
    dec_ok.is_prefill_chunk = false; dec_ok.emit_next_token = true; dec_ok.sampling = make_neutral_sp();
    LoomUnifiedBatchDesc dec_ok_b{1, &dec_ok, 1, &dec_tok};
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &dec_ok_b, &so) == LOOM_OK && acc >= 1u,
          "already-committed item 0 must stay non-corrupt and continue decoding cleanly");
    CHECK(loom_seq_release(eng1, s_ok, false) == LOOM_OK, "release s_ok");
    CHECK(loom_seq_release(eng1, s_fail, false) == LOOM_OK, "release s_fail");
  }

  /* 5e. Best-effort prefix-cache publish OOM resilience: bad_alloc inside publish_seq_prefix_blocks
   *     MUST NOT abort or rewind an already-committed prefill (no replay, accepted_counts intact,
   *     and subsequent clean prefill still publishes prefix cache cleanly)! */
  {
    const uint64_t pub_sid = 9301ULL;
    const auto pblock = make_block_tokens(3000);
    const auto phashes = loom::blocks::KvPrefixCache::compute_block_hashes(pblock.data(), pblock.size());
    uint32_t m0 = 99;
    CHECK(loom_seq_create(eng1, pub_sid, phashes.data(), 1u, &m0) == LOOM_OK && m0 == 0u,
          "create pub_sid");

    LoomUnifiedSeqDesc psd{};
    psd.seq_id = pub_sid;
    psd.token_offset = 0;
    psd.num_tokens = static_cast<uint32_t>(pblock.size());
    psd.pos_offset = 0;
    psd.is_prefill_chunk = true;
    psd.emit_next_token = true;
    psd.sampling = make_neutral_sp();
    LoomUnifiedBatchDesc pub{1, &psd, static_cast<uint32_t>(pblock.size()), pblock.data()};

    ::setenv("LOOM_TEST_FAULT_INJECT", "prefix_publish_throw_bad_alloc", 1);
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &pub, &so) == LOOM_OK && acc == 1u,
          "bad_alloc during best-effort prefix publish must NOT fail an already-committed prefill");
    ::unsetenv("LOOM_TEST_FAULT_INJECT");

    /* Sequence must stay committed at pos=64 and decode cleanly! */
    const int32_t next_in = out_toks[0];
    LoomUnifiedSeqDesc dsd{};
    dsd.seq_id = pub_sid; dsd.token_offset = 0; dsd.num_tokens = 1;
    dsd.pos_offset = static_cast<uint32_t>(pblock.size());
    dsd.is_prefill_chunk = false; dsd.emit_next_token = true; dsd.sampling = make_neutral_sp();
    LoomUnifiedBatchDesc dub{1, &dsd, 1, &next_in};
    acc = UINT32_MAX;
    CHECK(loom_step_unified(eng1, &dub, &so) == LOOM_OK && acc >= 1u,
          "sequence after swallowed prefix-publish OOM must decode cleanly at committed pos_offset");
    /* Releasing with keep_as_prefix=true now succeeds and populates prefix cache (suppress flag clean)! */
    CHECK(loom_seq_release(eng1, pub_sid, true) == LOOM_OK, "release pub_sid with keep_as_prefix=true");
    uint32_t m_hit = 0;
    CHECK(loom_seq_create(eng1, 9302ULL, phashes.data(), 1u, &m_hit) == LOOM_OK &&
              m_hit == loom::blocks::KvPrefixCache::kBlockTokens,
          "clean prefix publish after OOM recovery must hit full 64-token prefix block");
    CHECK(loom_seq_release(eng1, 9302ULL, false) == LOOM_OK, "release 9302");
  }

  /* 5f. Multi-subchunk prefill monotonic latch: failure OR bad_alloc entering 2nd sub-chunk (off > 0)
   *     after 1st sub-chunk mutated MUST poison seq.corrupt (LOOM_ERR_SEQ_CORRUPT), reject retry,
   *     and refuse prefix-cache insertion on release! */
  for (int sub_mode = 0; sub_mode < 2; ++sub_mode) {
    const uint64_t sub_sid = (sub_mode == 0) ? 9401ULL : 9402ULL;
    const auto pblock = make_block_tokens((sub_mode == 0) ? 4000 : 5000);
    const auto phashes = loom::blocks::KvPrefixCache::compute_block_hashes(pblock.data(), pblock.size());
    uint32_t m0 = 99;
    CHECK(loom_seq_create(eng1, sub_sid, phashes.data(), 1u, &m0) == LOOM_OK && m0 == 0u,
          "create sub_sid");

    const uint32_t cu[2] = {0u, static_cast<uint32_t>(pblock.size())};
    const uint32_t po = 0u;
    LoomPrefillBatchDesc pdesc{1, &sub_sid, cu, &po, static_cast<uint32_t>(pblock.size()), pblock.data(), nullptr};
    LoomSamplingParams sp = make_neutral_sp();
    int32_t first_tok = -1;

    ::setenv("LOOM_TEST_FAULT_INJECT",
             (sub_mode == 0) ? "prefill_second_subchunk_fail" : "prefill_second_subchunk_throw_bad_alloc", 1);
    CHECK(loom_step_prefill(eng1, &pdesc, &sp, &first_tok) == LOOM_ERR_SEQ_CORRUPT,
          "failure entering 2nd prefill sub-chunk after 1st mutated MUST return LOOM_ERR_SEQ_CORRUPT");
    ::unsetenv("LOOM_TEST_FAULT_INJECT");

    CHECK(loom_step_prefill(eng1, &pdesc, &sp, &first_tok) == LOOM_ERR_SEQ_CORRUPT,
          "retrying sequence poisoned on 2nd prefill sub-chunk MUST immediately return LOOM_ERR_SEQ_CORRUPT");
    CHECK(loom_seq_release(eng1, sub_sid, true) == LOOM_OK, "release poisoned sub_sid");

    uint32_t m_after = 99;
    CHECK(loom_seq_create(eng1, sub_sid + 50ULL, phashes.data(), 1u, &m_after) == LOOM_OK && m_after == 0u,
          "sequence poisoned on 2nd prefill sub-chunk MUST NOT be inserted into prefix cache");
    CHECK(loom_seq_release(eng1, sub_sid + 50ULL, false) == LOOM_OK, "release check seq");
  }

  /* 5g. DSV4.1 multi-chunk sub-batch (`batch=9`, `kMaxSubBatch=8`) fault on sub-batch 2:
   *     first 8 committed counts MUST be published immediately (NOT hidden behind UINT32_MAX!)
   *     across BOTH `decode_verify` (identity slots) AND `step_unified` (ragged sparse decode_indices)! */
  {
    constexpr size_t kBatch = 9u;
    constexpr size_t kMaxSub = 8u;
    constexpr uint32_t kStride = 4u;

    /* Mode 0: decode_verify identity slots [0..8] + std::bad_alloc on sub-batch 2.
     * Mode 1: step_unified ragged sparse decode_indices (prefill at 0 & 5, decode at [1..4,6..10])
     *         + LOOM_ERR_SEQ_CORRUPT on sub-batch 2. */
    for (int mode = 0; mode < 2; ++mode) {
      const size_t total_slots = (mode == 0) ? kBatch : (kBatch + 2u);
      std::vector<uint32_t> acc_counts(total_slots, UINT32_MAX);
      std::vector<int32_t> acc_tokens(total_slots * kStride, -1);
      std::vector<uint32_t> decode_indices;
      if (mode == 1) {
        acc_counts[0] = 1u; /* prefill slot 0 already committed */
        acc_counts[5] = 0u; /* intermediate prefill slot 5 already committed */
        decode_indices = {1u, 2u, 3u, 4u, 6u, 7u, 8u, 9u, 10u};
      }
      std::vector<int32_t> next_toks(kBatch, -1);
      size_t completed_cnt = 0u;

      LoomStatus st = loom::run_chunked_subbatches(
          nullptr, kBatch, kMaxSub, &completed_cnt,
          [&](size_t off, size_t cnt) -> LoomStatus {
            if (off > 0u) {
              if (mode == 0) throw std::bad_alloc();
              return LOOM_ERR_SEQ_CORRUPT;
            }
            for (size_t j = 0; j < cnt; ++j) next_toks[off + j] = 700 + static_cast<int32_t>(off + j);
            return LOOM_OK;
          },
          [&](size_t off, size_t cnt) noexcept {
            for (size_t j = 0; j < cnt; ++j) {
              const size_t idx = off + j;
              const uint32_t slot = (mode == 0) ? static_cast<uint32_t>(idx) : decode_indices[idx];
              acc_tokens[static_cast<size_t>(slot) * kStride] = next_toks[idx];
              acc_counts[slot] = 1u;
            }
          });
      CHECK(st == ((mode == 0) ? LOOM_ERR_OOM_HOST : LOOM_ERR_SEQ_CORRUPT),
            "sub-batch 2 fault must surface expected error status");
      CHECK(completed_cnt == 8u, "first 8 committed items must be reported in completed_cnt");
      for (size_t i = 0; i < 8u; ++i) {
        const uint32_t slot = (mode == 0) ? static_cast<uint32_t>(i) : decode_indices[i];
        CHECK(acc_counts[slot] == 1u && acc_tokens[static_cast<size_t>(slot) * kStride] == 700 + static_cast<int32_t>(i),
              "first 8 committed sub-batch items MUST stay visible (not UINT32_MAX) after sub-batch 2 fault");
      }
      const uint32_t failed_slot = (mode == 0) ? 8u : decode_indices[8u];
      CHECK(acc_counts[failed_slot] == UINT32_MAX,
            "uncommitted sub-batch 2 item 8 must preserve UINT32_MAX sentinel");
    }
  }

  /* 5h. Qwen4 indirect L1 expert maintenance strong exception safety (prefix off & on):
   *     allocation failure during plan_l1_expert_promotions MUST leave L1/L2 scores & hit counters
   *     100% unchanged and return cleanly without failing an already-committed prefill! */
  {
    const std::vector<uint32_t> hits = {5u, 0u, 12u, 3u};
    const std::vector<int32_t> key_to_slot = {0, 1, -1, -1};
    std::vector<float> all_scores = {1.0f, 2.0f, 0.5f, 0.25f};
    std::vector<float> slot_score = {1.0f, 2.0f};
    uint64_t l1_hits = 10u, l1_misses = 20u;
    std::vector<int32_t> hot_l2;
    std::vector<uint32_t> victims;
    size_t num_v = 99u;

    /* Force std::bad_alloc via impossible reserve size (SIZE_MAX / 2) BEFORE any L1/L2 mutation! */
    const bool ok_oom = loom::memory::plan_l1_expert_promotions(
        std::numeric_limits<size_t>::max() / 2u, 2u, 2u, 0.96f,
        hits.data(), key_to_slot.data(), all_scores, slot_score,
        l1_hits, l1_misses, hot_l2, victims, num_v);
    CHECK(!ok_oom && num_v == 0u, "allocation failure in plan_l1_expert_promotions must return false cleanly");
    CHECK(all_scores[0] == 1.0f && all_scores[1] == 2.0f && all_scores[2] == 0.5f && all_scores[3] == 0.25f &&
              slot_score[0] == 1.0f && slot_score[1] == 2.0f && l1_hits == 10u && l1_misses == 20u,
          "L1/L2 score and counter tables must remain 100% untouched on allocation failure");

    /* Normal path still selects hottest L2 expert (key=2, score=12.48) and coldest L1 victim (slot=0). */
    const bool ok_norm = loom::memory::plan_l1_expert_promotions(
        4u, 2u, 2u, 0.96f, hits.data(), key_to_slot.data(), all_scores, slot_score,
        l1_hits, l1_misses, hot_l2, victims, num_v);
    CHECK(ok_norm && num_v == 2u && hot_l2[0] == 2 && victims[0] == 1u,
          "normal plan_l1_expert_promotions must pick hottest L2 candidate and coldest L1 victim accurately");
  }

  /* 6. Clean shutdown releases the process single-engine slot, enabling immediate re-init! */
  CHECK(loom_seq_release(eng1, sid, false) == LOOM_OK, "release seq 9001");
  loom_engine_shutdown(eng1);
  eng1 = nullptr;

  LoomEngineHandle eng_reinit = nullptr;
  LoomModelCapabilities caps_reinit{};
  CHECK(loom_engine_init_v2(&cfg, &eng_reinit, &caps_reinit) == LOOM_OK,
        "re-init via loom_engine_init_v2 after loom_engine_shutdown must succeed cleanly");
  CHECK(loom_last_error()[0] == '\0', "re-init LOOM_OK clears loom_last_error()");
  loom_engine_shutdown(eng_reinit);

  std::printf("[PASS] test_p1_abi_firewall_versioning_and_single_engine\n");
}

}  // namespace

int main() {
  test_sampler_greedy_and_edge_cases();
  test_sampler_min_p_and_topk_parity();
  test_sampler_spec_verify_exact_parity();
  test_sampler_logprobs_and_logit_mask();
  test_toml_config_and_precedence();
  test_capi_validation_config_and_reload();
  test_r32_transactional_and_input_bounds();
  test_p1_abi_firewall_versioning_and_single_engine();
  if (g_failures != 0) {
    std::fprintf(stderr, "[SUMMARY] FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("[SUMMARY] ALL sampler/config/capi tests PASSED!\n");
  return 0;
}
