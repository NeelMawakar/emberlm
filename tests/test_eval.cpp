#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>

#include "ember/eval.hpp"
#include "random_model.hpp"

TEST_CASE("perplexity matches a hand computation from the logits") {
  Dims d; d.max_seq = 8;
  const auto m = write_and_load(make_file(d, make_weights(d, 12)), "ppl1");
  const std::vector<std::int32_t> ids = {1, 4, 2, 9, 0, 3, 3};
  const auto logits = m.forward(ids);
  double nll = 0;
  for (std::size_t t = 0; t + 1 < ids.size(); ++t) {
    double z = 0;
    for (std::size_t i = 0; i < d.vocab; ++i) z += std::exp(double(logits.data()[t * d.vocab + i]));
    nll -= std::log(std::exp(double(logits.data()[t * d.vocab + std::size_t(ids[t + 1])])) / z);
  }
  const auto p = ember::perplexity(m, ids, 8);
  REQUIRE(p.tokens == 6);
  REQUIRE(std::fabs(p.mean_nll - nll / 6) < 1e-5);
  REQUIRE(std::fabs(p.perplexity - std::exp(nll / 6)) < 1e-4 * p.perplexity);
}

TEST_CASE("a model with all-zero weights is exactly as unsure as a uniform guess") {
  Dims d; d.max_seq = 8;
  auto w = make_weights(d, 1);
  for (auto& [name, v] : w.w)
    if (name == "tok_emb") std::fill(v.begin(), v.end(), 0.0f);  // every logit is 0
  const auto m = write_and_load(make_file(d, w), "ppl2");
  const auto p = ember::perplexity(m, std::vector<std::int32_t>{1, 2, 3, 4, 5}, 4);
  REQUIRE(std::fabs(p.perplexity - double(d.vocab)) < 1e-4);
  REQUIRE(p.tokens == 3);  // window [1 2 3 4] scores 3; the leftover [5] has nothing to predict
}

TEST_CASE("windows: a trailing partial window is scored, a single leftover token is not") {
  Dims d; d.max_seq = 8;
  const auto m = write_and_load(make_file(d, make_weights(d, 2)), "ppl3");
  std::vector<std::int32_t> ids(9);
  std::mt19937 g(3);
  for (auto& x : ids) x = std::int32_t(g() % d.vocab);
  REQUIRE(ember::perplexity(m, std::span<const std::int32_t>(ids).first(8), 4).tokens == 6);  // 2 windows x 3
  REQUIRE(ember::perplexity(m, std::span<const std::int32_t>(ids).first(9), 4).tokens == 6);  // leftover token skipped
  REQUIRE(ember::perplexity(m, std::span<const std::int32_t>(ids).first(7), 4).tokens == 5);  // 3 + partial window of 3 -> 2
}

TEST_CASE("perplexity rejects bad input") {
  Dims d; d.max_seq = 8;
  const auto m = write_and_load(make_file(d, make_weights(d, 2)), "ppl4");
  const std::vector<std::int32_t> ok = {1, 2, 3};
  REQUIRE_THROWS_AS(ember::perplexity(m, ok, 1), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::perplexity(m, ok, 9), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::perplexity(m, std::vector<std::int32_t>{1}, 4), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::perplexity(m, std::vector<std::int32_t>{1, 99}, 4), std::invalid_argument);
}
