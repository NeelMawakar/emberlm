// LayerNorm and GELU (the two kernels GPT-2 adds), scalar and AVX2, against double-precision formulas.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <vector>

#include "ember/kernels.hpp"

namespace k = ember::kernels;

namespace {
std::vector<float> rv(std::size_t n, unsigned seed, float lo, float hi) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}
double gelu_ref(double x) { return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x))); }

using LnFn = void (*)(const float*, const float*, const float*, float*, std::size_t, std::size_t, float);
using GeluFn = void (*)(const float*, float*, std::size_t);
struct Impl { const char* name; bool ok; LnFn ln; GeluFn gelu; };
std::vector<Impl> impls() {
  return {{"scalar", true, k::scalar::layernorm_rows, k::scalar::gelu},
          {"avx2", k::avx2_supported(), k::avx2::layernorm_rows, k::avx2::gelu}};
}
}  // namespace

TEST_CASE("layernorm matches a hand-checked value") {
  for (auto& im : impls()) {
    if (!im.ok) continue;
    INFO(im.name);
    // x = [1, 3]: mean 2, variance 1 (biased), so normalized = [-1, 1]; then * [2, 3] + [10, 20]
    const float x[] = {1, 3}, w[] = {2, 3}, b[] = {10, 20};
    float o[2];
    im.ln(x, w, b, o, 1, 2, 0.0f);
    REQUIRE(std::fabs(o[0] - 8.0f) < 1e-6f);
    REQUIRE(std::fabs(o[1] - 23.0f) < 1e-6f);
  }
}

TEST_CASE("layernorm matches the double-precision formula, in place, with a large mean") {
  for (auto& im : impls()) {
    if (!im.ok) continue;
    for (std::size_t dim : {1u, 2u, 7u, 8u, 9u, 64u, 197u, 768u}) {
      for (float offset : {0.0f, 1000.0f}) {  // a big mean is where the one-pass variance formula breaks
        INFO(im.name << " dim=" << dim << " offset=" << offset);
        auto in = rv(3 * dim, 11, -3.0f, 3.0f);
        for (auto& v : in) v += offset;
        auto w = rv(dim, 12, 0.5f, 1.5f), b = rv(dim, 13, -1.0f, 1.0f);
        std::vector<float> o(3 * dim);
        im.ln(in.data(), w.data(), b.data(), o.data(), 3, dim, 1e-5f);
        for (std::size_t r = 0; r < 3; ++r) {
          double mean = 0, var = 0;
          for (std::size_t i = 0; i < dim; ++i) mean += in[r * dim + i];
          mean /= double(dim);
          for (std::size_t i = 0; i < dim; ++i) var += (in[r * dim + i] - mean) * (in[r * dim + i] - mean);
          var /= double(dim);
          for (std::size_t i = 0; i < dim; ++i) {
            const double want = (in[r * dim + i] - mean) / std::sqrt(var + 1e-5) * w[i] + b[i];
            // inputs near 1000 carry float rounding of about 6e-5, so the mean itself is only that exact
            REQUIRE(std::fabs(double(o[r * dim + i]) - want) <= 1e-4 * std::fabs(want) + (offset > 0 ? 1e-3 : 1e-4));
          }
        }
        auto inplace = in;
        im.ln(inplace.data(), w.data(), b.data(), inplace.data(), 3, dim, 1e-5f);
        REQUIRE(inplace == o);
      }
    }
  }
}

TEST_CASE("layernorm of a constant row is the bias, not NaN") {
  for (auto& im : impls()) {
    if (!im.ok) continue;
    std::vector<float> x(10, 7.0f), w(10, 2.0f), b(10, 0.5f), o(10);
    im.ln(x.data(), w.data(), b.data(), o.data(), 1, 10, 1e-5f);
    for (float v : o) REQUIRE(std::fabs(v - 0.5f) < 1e-6f);
  }
}

TEST_CASE("gelu matches the tanh formula over a wide range, including tails and extremes") {
  for (auto& im : impls()) {
    if (!im.ok) continue;
    for (std::size_t n : {1u, 5u, 8u, 13u, 64u, 101u}) {
      INFO(im.name << " n=" << n);
      auto x = rv(n, 14, -12.0f, 12.0f);
      std::vector<float> o(n);
      im.gelu(x.data(), o.data(), n);
      for (std::size_t i = 0; i < n; ++i) REQUIRE(std::fabs(double(o[i]) - gelu_ref(x[i])) <= 2e-6 * std::fabs(gelu_ref(x[i])) + 2e-6);
    }
    INFO(im.name);
    std::vector<float> x = {0.0f, 100.0f, -100.0f, 1000.0f, -1000.0f, 1.0f, -1.0f, 0.1f, -0.1f, 3.0f};
    std::vector<float> o(x.size());
    im.gelu(x.data(), o.data(), x.size());
    REQUIRE(o[0] == 0.0f);
    REQUIRE(std::fabs(o[1] - 100.0f) < 1e-4f);
    REQUIRE(std::fabs(o[2]) < 1e-30f);
    REQUIRE(std::fabs(o[3] - 1000.0f) < 1e-2f);
    REQUIRE(std::fabs(o[4]) < 1e-30f);
    for (std::size_t i = 5; i < x.size(); ++i) REQUIRE(std::fabs(double(o[i]) - gelu_ref(x[i])) <= 2e-6);
    auto ip = x;  // in place
    im.gelu(ip.data(), ip.data(), ip.size());
    REQUIRE(ip == o);
  }
}
