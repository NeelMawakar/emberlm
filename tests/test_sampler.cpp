#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <numeric>

#include "ember/sampler.hpp"

using ember::Sampler;
using ember::SamplerConfig;
using Catch::Approx;

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
}

TEST_CASE("argmax picks the lowest index among ties and rejects bad rows") {
  const float a[] = {1, 5, 5, 2};
  CHECK(ember::argmax(a) == 1);
  const float one[] = {-3};
  CHECK(ember::argmax(one) == 0);
  const float neg[] = {-kInf, -2, -kInf};
  CHECK(ember::argmax(neg) == 1);
  const float nan[] = {1, std::nanf(""), 3};
  CHECK_THROWS_AS(ember::argmax(nan), std::invalid_argument);
  const float pinf[] = {1, kInf};
  CHECK_THROWS_AS(ember::argmax(pinf), std::invalid_argument);
  CHECK_THROWS_AS(ember::argmax(std::span<const float>{}), std::invalid_argument);
}

TEST_CASE("temperature 0 is greedy whatever the seed") {
  const float l[] = {0.1f, 2.0f, 1.9f};
  for (std::uint64_t seed = 0; seed < 5; ++seed) {
    Sampler s({0.0f, 0.5f, seed});
    for (int i = 0; i < 10; ++i) CHECK(s.sample(l) == 1);
  }
}

TEST_CASE("distribution is softmax(logits / T) with no top-p") {
  const float l[] = {1.0f, 2.0f, 3.0f, -kInf};
  for (float T : {0.5f, 1.0f, 2.0f}) {
    const auto p = Sampler::distribution(l, {T, 1.0f, 0});
    double z = 0;
    for (int i = 0; i < 3; ++i) z += std::exp(double(l[i]) / T);
    for (int i = 0; i < 3; ++i) CHECK(p[std::size_t(i)] == Approx(std::exp(double(l[i]) / T) / z).epsilon(1e-12));
    CHECK(p[3] == 0.0);
  }
  // large logits must not overflow
  const float big[] = {1000.0f, 1001.0f};
  const auto p = Sampler::distribution(big, {1.0f, 1.0f, 0});
  CHECK(p[0] + p[1] == Approx(1.0));
  CHECK(p[1] == Approx(1.0 / (1.0 + std::exp(-1.0))));
}

TEST_CASE("top-p keeps the smallest set of top tokens reaching p, renormalized") {
  // probabilities at T=1: 0.5, 0.3, 0.15, 0.05
  const float l[] = {float(std::log(0.15)), float(std::log(0.5)), float(std::log(0.05)), float(std::log(0.3))};
  auto kept = [&](float p) {
    const auto d = Sampler::distribution(l, {1.0f, p, 0});
    std::vector<int> k;
    for (std::size_t i = 0; i < d.size(); ++i) if (d[i] > 0) k.push_back(int(i));
    CHECK(std::accumulate(d.begin(), d.end(), 0.0) == Approx(1.0));
    return k;
  };
  CHECK(kept(0.4f) == std::vector<int>{1});         // 0.5 alone reaches 0.4
  CHECK(kept(0.5f) == std::vector<int>{1});         // exactly reaches p: stop there
  CHECK(kept(0.51f) == std::vector<int>{1, 3});     // needs 0.5 + 0.3
  CHECK(kept(0.9f) == std::vector<int>{0, 1, 3});   // 0.5 + 0.3 + 0.15 = 0.95
  CHECK(kept(1.0f) == std::vector<int>{0, 1, 2, 3});
  const auto d = Sampler::distribution(l, {1.0f, 0.51f, 0});
  CHECK(d[1] == Approx(0.5 / 0.8));
  CHECK(d[3] == Approx(0.3 / 0.8));
}

TEST_CASE("top-p with a tie keeps the lower index first") {
  const float l[] = {1.0f, 1.0f, 1.0f};  // 1/3 each
  const auto d = Sampler::distribution(l, {1.0f, 0.5f, 0});
  CHECK(d[0] > 0); CHECK(d[1] > 0); CHECK(d[2] == 0);  // needs two of three to reach 0.5
}

TEST_CASE("sampled frequencies match the distribution; same seed gives the same sequence") {
  const float l[] = {0.0f, 1.0f, 2.0f, -kInf, 0.5f};
  const SamplerConfig cfg{0.8f, 0.95f, 42};
  const auto p = Sampler::distribution(l, cfg);
  Sampler s(cfg), s2(cfg);
  std::vector<int> count(5, 0);
  const int N = 40000;
  for (int i = 0; i < N; ++i) {
    const auto a = s.sample(l);
    REQUIRE(a == s2.sample(l));
    ++count[std::size_t(a)];
  }
  for (std::size_t i = 0; i < 5; ++i) {
    if (p[i] == 0.0) { CHECK(count[i] == 0); continue; }
    const double f = double(count[i]) / N, sd = std::sqrt(p[i] * (1 - p[i]) / N);
    INFO("token " << i << " expected " << p[i] << " got " << f);
    CHECK(std::fabs(f - p[i]) < 5 * sd);  // 5 standard deviations; deterministic given the seed
  }
  Sampler other({0.8f, 0.95f, 43});
  bool differs = false;
  Sampler again(cfg);
  for (int i = 0; i < 50 && !differs; ++i) differs = other.sample(l) != again.sample(l);
  CHECK(differs);
}

TEST_CASE("all tokens forbidden falls back to the first and never crashes") {
  const float l[] = {-kInf, -kInf};
  Sampler s({1.0f, 0.5f, 1});
  CHECK(s.sample(l) == 0);
}

TEST_CASE("bad sampler settings are rejected") {
  CHECK_THROWS_AS(Sampler({-1.0f, 1.0f, 0}), std::invalid_argument);
  CHECK_THROWS_AS(Sampler({std::nanf(""), 1.0f, 0}), std::invalid_argument);
  CHECK_THROWS_AS(Sampler({1.0f, 0.0f, 0}), std::invalid_argument);
  CHECK_THROWS_AS(Sampler({1.0f, 1.5f, 0}), std::invalid_argument);
  Sampler s({1.0f, 1.0f, 0});
  const float nan[] = {1.0f, std::nanf("")};
  CHECK_THROWS_AS(s.sample(nan), std::invalid_argument);
}

TEST_CASE("very low temperature behaves like greedy") {
  const float l[] = {1.0f, 3.0f, 2.9f};
  Sampler s({0.01f, 1.0f, 9});
  for (int i = 0; i < 100; ++i) CHECK(s.sample(l) == 1);
}
