// Speculative sampling (Leviathan et al. 2023; Chen et al. 2023): the output must have the target's distribution.
// Statistical tests use fixed seeds, so they are deterministic. The threshold is df + 6 sqrt(2 df) + 20, far in the
// tail of the chi-square distribution for every df used here (a false alarm with random seeds would be rarer than 1e-6).
// Two wrong rules are shown to fail the chi-square statistic on one example, so it can notice a wrong distribution.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <map>
#include <random>

#include "ember/generate.hpp"
#include "ember/speculative.hpp"
#include "random_model.hpp"

using ember::Model;
using Dist = std::vector<double>;

namespace {

// Pearson chi-square of observed counts against exact probabilities. Cells with expected count < 5 are pooled into
// one; a pool expecting less than 1 is not tested by the statistic. Cells with probability exactly 0 must have count 0
// (checked here, returning a huge value otherwise). Returns the statistic minus the threshold: <= 0 means "consistent".
double chi_excess(const std::vector<double>& counts, const Dist& probs) {
  double n = 0;
  for (double c : counts) n += c;
  double stat = 0, pool_obs = 0, pool_exp = 0;
  int cells = 0;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] == 0 && counts[i] > 0) return 1e9;
    const double e = probs[i] * n;
    if (e < 5) { pool_obs += counts[i]; pool_exp += e; continue; }
    stat += (counts[i] - e) * (counts[i] - e) / e;
    ++cells;
  }
  if (pool_exp >= 1) { stat += (pool_obs - pool_exp) * (pool_obs - pool_exp) / pool_exp; ++cells; }
  const double df = cells - 1;
  return stat - (df + 6 * std::sqrt(2 * df) + 20);
}

Dist normalize(Dist v) {
  double s = 0;
  for (double x : v) s += x;
  for (double& x : v) x /= s;
  return v;
}

// The first token the speculative rule emits for one position (k = 1).
std::int32_t first_emitted(const Dist& p, const Dist& q, ember::Sampler& rng) {
  const std::int32_t d = rng.draw(q);
  const std::vector<Dist> pp{p, p}, qq{q};
  const std::int32_t g[1] = {d};
  const auto r = ember::speculative_verify(pp, qq, g, rng);
  return r.accepted ? d : r.next;
}

}  // namespace

TEST_CASE("speculative_verify emits exactly the target distribution, whatever the draft distribution") {
  struct Case { const char* name; Dist p, q; };
  const std::vector<Case> cases{
      {"overlapping", normalize({5, 1, 3, 1, 0.5}), normalize({1, 4, 1, 1, 3})},
      {"draft equals target", normalize({1, 2, 3, 4}), normalize({1, 2, 3, 4})},
      {"disjoint supports", normalize({1, 1, 0, 0}), normalize({0, 0, 1, 3})},
      {"target has zeros (top-p nucleus)", normalize({6, 3, 0, 0, 0}), normalize({1, 1, 1, 1, 1})},
      {"draft has zeros", normalize({1, 1, 1, 1, 1}), normalize({0, 5, 0, 1, 0})},
      {"draft much sharper than target", normalize({1, 1, 1, 1}), normalize({100, 1, 1, 1})},
      {"target one-hot (greedy)", {0, 1, 0}, normalize({1, 1, 1})},
  };
  std::uint64_t seed = 1;
  for (const auto& c : cases) {
    INFO(c.name);
    ember::SamplerConfig cfg; cfg.seed = seed++;
    ember::Sampler rng(cfg);
    std::vector<double> counts(c.p.size(), 0);
    for (int i = 0; i < 200000; ++i) counts[static_cast<std::size_t>(first_emitted(c.p, c.q, rng))] += 1;
    CHECK(chi_excess(counts, c.p) <= 0);
    for (std::size_t x = 0; x < c.p.size(); ++x)
      if (c.p[x] == 0) CHECK(counts[x] == 0);  // never a token the target forbids
  }
}

TEST_CASE("the chi-square test has power: plausible wrong rules fail it") {
  const Dist p = normalize({5, 1, 3, 1, 0.5}), q = normalize({1, 4, 1, 1, 3});
  ember::Sampler rng({});
  std::vector<double> always(5, 0), bad_residual(5, 0);
  for (int i = 0; i < 200000; ++i) {
    const std::int32_t d = rng.draw(q);
    always[static_cast<std::size_t>(d)] += 1;  // keep every guess
    // keep with probability min(1, p/q) but redraw from p, not from the residual, on rejection
    const bool keep = rng.uniform() * q[static_cast<std::size_t>(d)] < p[static_cast<std::size_t>(d)];
    bad_residual[static_cast<std::size_t>(keep ? d : rng.draw(p))] += 1;
  }
  CHECK(chi_excess(always, p) > 0);
  CHECK(chi_excess(bad_residual, p) > 0);
}

TEST_CASE("speculative_verify: the second emitted token follows the target given the first") {
  // distributions depend on the guess before them, as with a real model
  const std::vector<Dist> p1{normalize({1, 5, 1, 1}), normalize({4, 1, 1, 1}), normalize({1, 1, 6, 1}), normalize({1, 1, 1, 1})};
  const std::vector<Dist> q1{normalize({1, 1, 1, 3}), normalize({1, 3, 1, 1}), normalize({2, 1, 1, 2}), normalize({1, 1, 1, 1})};
  const Dist p0 = normalize({3, 2, 1, 2}), q0 = normalize({1, 1, 4, 1}), any = normalize({1, 1, 1, 1});
  ember::SamplerConfig cfg; cfg.seed = 77;
  ember::Sampler rng(cfg);
  std::vector<double> first(4, 0);
  std::vector<std::vector<double>> second(4, std::vector<double>(4, 0));
  for (int i = 0; i < 400000; ++i) {
    const std::int32_t d0 = rng.draw(q0), d1 = rng.draw(q1[static_cast<std::size_t>(d0)]);
    const std::vector<Dist> p{p0, p1[static_cast<std::size_t>(d0)], any}, q{q0, q1[static_cast<std::size_t>(d0)]};
    const std::int32_t g[2] = {d0, d1};
    const auto r = ember::speculative_verify(p, q, g, rng);
    const std::int32_t a = r.accepted ? d0 : r.next;
    first[static_cast<std::size_t>(a)] += 1;
    if (r.accepted >= 1) second[static_cast<std::size_t>(a)][static_cast<std::size_t>(r.accepted >= 2 ? d1 : r.next)] += 1;
  }
  CHECK(chi_excess(first, p0) <= 0);
  for (std::size_t a = 0; a < 4; ++a) {
    INFO("first token " << a);
    CHECK(chi_excess(second[a], p1[a]) <= 0);
  }
}

TEST_CASE("speculative_verify edge cases") {
  ember::Sampler rng({});
  const Dist p{0.5, 0.5, 0}, q{0, 0.5, 0.5};
  SECTION("no guesses: a draw from the target row") {
    const std::vector<Dist> pp{p};
    for (int i = 0; i < 50; ++i) {
      const auto r = ember::speculative_verify(pp, {}, {}, rng);
      CHECK(r.accepted == 0);
      CHECK(r.next != 2);
    }
  }
  SECTION("a guess the target forbids is always rejected, and the replacement comes from the residual") {
    const std::vector<Dist> pp{p, p}, qq{q};
    const std::int32_t g[1] = {2};
    for (int i = 0; i < 200; ++i) {
      const auto r = ember::speculative_verify(pp, qq, g, rng);
      CHECK(r.accepted == 0);
      CHECK(r.next == 0);  // residual max(0, p - q) = {0.5, 0, 0}
    }
  }
  SECTION("identical distributions keep every guess") {
    const std::vector<Dist> pp{p, p, p}, qq{p, p};
    const std::int32_t g[2] = {0, 1};
    for (int i = 0; i < 200; ++i) CHECK(ember::speculative_verify(pp, qq, g, rng).accepted == 2);
  }
  SECTION("bad arguments") {
    const std::int32_t g[1] = {0}, out_of_range[1] = {3}, impossible[1] = {0};
    CHECK_THROWS_AS(ember::speculative_verify(std::vector<Dist>{p}, std::vector<Dist>{q}, g, rng), std::invalid_argument);  // p needs 2 rows
    CHECK_THROWS_AS(ember::speculative_verify(std::vector<Dist>{p, p}, std::vector<Dist>{Dist{0.5, 0.5}}, g, rng), std::invalid_argument);
    CHECK_THROWS_AS(ember::speculative_verify(std::vector<Dist>{p, p}, std::vector<Dist>{q}, out_of_range, rng), std::invalid_argument);
    CHECK_THROWS_AS(ember::speculative_verify(std::vector<Dist>{p, p}, std::vector<Dist>{q}, impossible, rng), std::invalid_argument);  // q[0] = 0
    CHECK_THROWS_AS(ember::speculative_verify(std::vector<Dist>{p, Dist{1, 0}}, std::vector<Dist>{p}, g, rng), std::invalid_argument);
  }
}

namespace {
Dims dims5(std::size_t max_seq = 24) {
  Dims d;
  d.max_seq = max_seq;
  d.vocab = 5;
  return d;
}
Model make(unsigned seed, Dims d, const std::string& tag) {
  return write_and_load(make_file(d, make_weights(d, seed)), "ss_" + tag + std::to_string(seed) + "_" + std::to_string(d.max_seq));
}
// The target's next-token distribution after `seq`, computed by a plain forward pass.
Dist next_dist(const Model& m, const std::vector<std::int32_t>& seq, const ember::SamplerConfig& cfg) {
  ember::KVCache c(m.config(), m.config().max_seq);
  auto t = m.forward(seq, c);
  return ember::Sampler::distribution({t.data() + (t.dim(0) - 1) * m.config().vocab, m.config().vocab}, cfg);
}
}  // namespace

TEST_CASE("generate_speculative_sampled has the target's distribution over the first three tokens") {
  const Model target = make(1, dims5(), "t"), draft = make(2, dims5(), "d");
  const std::vector<std::int32_t> prompt{1, 3, 0};
  // max_new = k + 2: after the first token (sampled from the target) the first round has kk = k guesses, so tokens 1 and 2
  // come from a round with k guesses; the joint of the first three tokens is compared with the exact one
  struct Setting { const char* name; float temperature, top_p; std::size_t k; };
  for (const Setting& s : {Setting{"T=1, k=3", 1.0f, 1.0f, 3}, Setting{"T=0.7, top-p 0.9, k=2", 0.7f, 0.9f, 2},
                           Setting{"T=1.5, k=1", 1.5f, 1.0f, 1}}) {
    INFO(s.name);
    ember::SamplerConfig cfg; cfg.temperature = s.temperature; cfg.top_p = s.top_p;
    // exact joint probability of every 3-token sequence
    Dist joint(125, 0.0);
    const Dist p0 = next_dist(target, prompt, cfg);
    for (std::int32_t a = 0; a < 5; ++a) {
      auto s1 = prompt; s1.push_back(a);
      const Dist p1 = next_dist(target, s1, cfg);
      for (std::int32_t b = 0; b < 5; ++b) {
        auto s2 = s1; s2.push_back(b);
        const Dist p2 = next_dist(target, s2, cfg);
        for (std::int32_t c = 0; c < 5; ++c) joint[std::size_t(a * 25 + b * 5 + c)] = p0[std::size_t(a)] * p1[std::size_t(b)] * p2[std::size_t(c)];
      }
    }
    std::vector<double> counts(125, 0);
    std::size_t accepted = 0, proposed = 0;
    for (unsigned trial = 0; trial < 30000; ++trial) {
      cfg.seed = 1000 + trial;
      ember::SpecStats st;
      const auto out = ember::generate_speculative_sampled(target, draft, prompt, s.k + 2, s.k, cfg, &st);
      REQUIRE(out.size() == s.k + 2);
      counts[std::size_t(out[0] * 25 + out[1] * 5 + out[2])] += 1;
      accepted += st.accepted; proposed += st.proposed;
    }
    CHECK(chi_excess(counts, joint) <= 0);
    CHECK(proposed > 0);
    CHECK(accepted > 0);           // the draft is sometimes right...
    CHECK(accepted < proposed);    // ...and sometimes wrong, so both branches ran
  }
}

TEST_CASE("generate_speculative_sampled: greedy config equals plain greedy, for any k") {
  const Model target = make(1, dims5(40), "g"), draft = make(2, dims5(40), "gd");
  for (std::size_t k : {0u, 1u, 3u, 8u}) {
    const std::vector<std::int32_t> prompt{2, 4};
    ember::Sampler greedy({});
    const auto want = ember::generate(target, prompt, 30, greedy);
    CHECK(ember::generate_speculative_sampled(target, draft, prompt, 30, k, {}) == want);
  }
}

TEST_CASE("generate_speculative_sampled: determinism, a perfect draft, stopping and errors") {
  const Model target = make(1, dims5(), "e"), same = make(1, dims5(), "es"), other = make(2, dims5(), "eo");
  const std::vector<std::int32_t> prompt{1, 2};
  ember::SamplerConfig cfg; cfg.temperature = 1.0f; cfg.seed = 5;
  SECTION("same seed, same tokens") {
    const auto a = ember::generate_speculative_sampled(target, other, prompt, 20, 3, cfg);
    CHECK(a == ember::generate_speculative_sampled(target, other, prompt, 20, 3, cfg));
  }
  SECTION("a draft identical to the target is always accepted") {
    ember::SpecStats st;
    const auto out = ember::generate_speculative_sampled(target, same, prompt, 20, 4, cfg, &st);
    CHECK(out.size() == 20);
    CHECK(st.accepted == st.proposed);
    CHECK(st.proposed > 0);
  }
  SECTION("stops at max_new, at the callback and at the context limit") {
    CHECK(ember::generate_speculative_sampled(target, other, prompt, 0, 3, cfg).empty());
    CHECK(ember::generate_speculative_sampled(target, other, prompt, 7, 3, cfg).size() == 7);
    std::size_t seen = 0;
    const auto out = ember::generate_speculative_sampled(target, other, prompt, 20, 3, cfg, nullptr, [&](std::int32_t) { return ++seen < 4; });
    CHECK(out.size() == 4);
    // 24 positions, prompt 2: the last sampled token is never fed back, so 23 new tokens fit
    CHECK(ember::generate_speculative_sampled(target, other, prompt, 100, 3, cfg).size() == 23);
  }
  SECTION("bad arguments") {
    CHECK_THROWS_AS(ember::generate_speculative_sampled(target, other, {}, 5, 2, cfg), std::invalid_argument);
    CHECK_THROWS_AS(ember::generate_speculative_sampled(target, other, std::vector<std::int32_t>{9}, 5, 2, cfg), std::invalid_argument);
    ember::SamplerConfig bad; bad.top_p = 0.0f;
    CHECK_THROWS_AS(ember::generate_speculative_sampled(target, other, prompt, 5, 2, bad), std::invalid_argument);
    Dims d = dims5(); d.vocab = 6;
    CHECK_THROWS_AS(ember::generate_speculative_sampled(target, make(3, d, "v"), prompt, 5, 2, cfg), std::invalid_argument);
  }
}
