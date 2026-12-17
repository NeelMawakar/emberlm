#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "ember/kernels.hpp"

namespace k = ember::kernels;

namespace {

std::vector<float> random_vec(std::size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

// Each test runs once per implementation. The AVX2 run is skipped on CPUs without it.
struct Impl {
  const char* name;
  bool available;
  std::function<void(const float*, const float*, float*, std::size_t, std::size_t, std::size_t)> matmul;
  std::function<void(float*, std::size_t, std::size_t)> softmax;
  std::function<void(const float*, const float*, float*, std::size_t, std::size_t, float)> rmsnorm;
  std::function<void(const float*, float*, std::size_t)> silu;
  std::function<void(const float*, const float*, float*, std::size_t)> swiglu;
};

std::vector<Impl> impls() {
  return {
      {"scalar", true, k::scalar::matmul_nt, k::scalar::softmax_rows, k::scalar::rmsnorm_rows, k::scalar::silu,
       k::scalar::swiglu},
      {"avx2", k::avx2_supported(), k::avx2::matmul_nt, k::avx2::softmax_rows, k::avx2::rmsnorm_rows,
       k::avx2::silu, k::avx2::swiglu},
  };
}

double silu_ref(double x) { return x / (1.0 + std::exp(-x)); }

}  // namespace

TEST_CASE("matmul_nt computes a hand-checked product") {
  // a = [[1,2,3],[4,5,6]], b rows = [1,0,1], [0,1,0] -> c = [[4,2],[10,5]]
  const float a[] = {1, 2, 3, 4, 5, 6};
  const float b[] = {1, 0, 1, 0, 1, 0};
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    INFO(impl.name);
    float c[4] = {};
    impl.matmul(a, b, c, 2, 2, 3);
    REQUIRE(c[0] == 4.0f);
    REQUIRE(c[1] == 2.0f);
    REQUIRE(c[2] == 10.0f);
    REQUIRE(c[3] == 5.0f);
  }
}

TEST_CASE("matmul_nt matches a double precision reference for awkward sizes") {
  struct Shape { std::size_t m, n, k; };
  // sizes chosen to hit the 4-row block, its remainder, the 16/8-wide loops and their tails
  const Shape shapes[] = {{1, 1, 1}, {1, 5, 7},  {3, 4, 8},   {5, 9, 17},  {2, 13, 33},
                          {7, 64, 100}, {1, 3, 15}, {4, 8, 16}, {1, 512, 192}, {9, 31, 255}};
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    for (auto s : shapes) {
      INFO(impl.name << " m=" << s.m << " n=" << s.n << " k=" << s.k);
      auto a = random_vec(s.m * s.k, 1), b = random_vec(s.n * s.k, 2);
      std::vector<float> c(s.m * s.n, -1.0f);
      impl.matmul(a.data(), b.data(), c.data(), s.m, s.n, s.k);
      for (std::size_t i = 0; i < s.m; ++i)
        for (std::size_t j = 0; j < s.n; ++j) {
          double ref = 0, mag = 0;
          for (std::size_t p = 0; p < s.k; ++p) {
            ref += double(a[i * s.k + p]) * double(b[j * s.k + p]);
            mag += std::fabs(double(a[i * s.k + p]) * double(b[j * s.k + p]));
          }
          REQUIRE(std::fabs(double(c[i * s.n + j]) - ref) <= 1e-6 * mag + 1e-7);
        }
    }
  }
}

TEST_CASE("matmul_nt with zero-sized dimensions writes nothing and does not crash") {
  float a[1] = {1}, b[1] = {1};
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    float c[2] = {7, 7};
    impl.matmul(a, b, c, 0, 2, 1);  // no rows
    impl.matmul(a, b, c, 1, 0, 1);  // no columns
    REQUIRE(c[0] == 7.0f);
    impl.matmul(a, b, c, 1, 1, 0);  // empty inner dimension: result is 0
    REQUIRE(c[0] == 0.0f);
  }
}

TEST_CASE("softmax rows sum to one and match the reference") {
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    for (std::size_t cols : {1u, 2u, 7u, 8u, 9u, 16u, 100u, 513u}) {
      INFO(impl.name << " cols=" << cols);
      const std::size_t rows = 3;
      auto x = random_vec(rows * cols, 3, -10.0f, 10.0f);
      auto y = x;
      impl.softmax(y.data(), rows, cols);
      for (std::size_t r = 0; r < rows; ++r) {
        double mx = -1e30, denom = 0, total = 0;
        for (std::size_t i = 0; i < cols; ++i) mx = std::max(mx, double(x[r * cols + i]));
        for (std::size_t i = 0; i < cols; ++i) denom += std::exp(double(x[r * cols + i]) - mx);
        for (std::size_t i = 0; i < cols; ++i) {
          double want = std::exp(double(x[r * cols + i]) - mx) / denom;
          REQUIRE(std::fabs(double(y[r * cols + i]) - want) <= 2e-6 * want + 1e-9);
          total += y[r * cols + i];
        }
        REQUIRE(std::fabs(total - 1.0) < 1e-5);
      }
    }
  }
}

TEST_CASE("softmax is stable for huge inputs and handles -infinity") {
  const float inf = std::numeric_limits<float>::infinity();
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    INFO(impl.name);
    // a naive exp(1000) would overflow; subtracting the max keeps it finite
    std::vector<float> big = {1000.0f, 1000.0f, 999.0f, -1000.0f, 1000.0f, 0, 0, 0, 0, 0};
    impl.softmax(big.data(), 1, big.size());
    double sum = 0;
    for (float v : big) {
      REQUIRE(std::isfinite(v));
      sum += v;
    }
    REQUIRE(std::fabs(sum - 1.0) < 1e-5);
    REQUIRE(big[3] == 0.0f);
    REQUIRE(big[0] == big[1]);
    REQUIRE(big[2] < big[0]);

    // masked entries (as in causal attention) get exactly zero probability
    std::vector<float> masked = {0.5f, -inf, 1.5f, -inf, -inf, 0.0f, -inf, -inf, 2.0f, -inf, 1.0f};
    impl.softmax(masked.data(), 1, masked.size());
    sum = 0;
    for (std::size_t i : {1u, 3u, 4u, 6u, 7u, 9u}) REQUIRE(masked[i] == 0.0f);
    for (float v : masked) sum += v;
    REQUIRE(masked[2] > masked[0]);
    REQUIRE(std::fabs(sum - 1.0) < 1e-5);

    std::vector<float> all_masked(5, -inf);
    impl.softmax(all_masked.data(), 1, 5);
    REQUIRE(std::isnan(all_masked[0]));
  }
}

TEST_CASE("rmsnorm matches a hand-checked value and the reference") {
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    INFO(impl.name);
    // x = [3, 4]: mean square 12.5, so scale is 1/sqrt(12.5)
    const float x[] = {3, 4}, w[] = {1, 2};
    float out[2];
    impl.rmsnorm(x, w, out, 1, 2, 0.0f);
    REQUIRE_THAT(out[0], Catch::Matchers::WithinRel(3.0f / std::sqrt(12.5f), 1e-6f));
    REQUIRE_THAT(out[1], Catch::Matchers::WithinRel(2.0f * 4.0f / std::sqrt(12.5f), 1e-6f));

    for (std::size_t dim : {1u, 7u, 8u, 9u, 64u, 192u, 197u}) {
      auto in = random_vec(2 * dim, 4, -5.0f, 5.0f), wt = random_vec(dim, 5, 0.5f, 1.5f);
      std::vector<float> o(2 * dim);
      impl.rmsnorm(in.data(), wt.data(), o.data(), 2, dim, 1e-5f);
      for (std::size_t r = 0; r < 2; ++r) {
        double ss = 0;
        for (std::size_t i = 0; i < dim; ++i) ss += double(in[r * dim + i]) * in[r * dim + i];
        double scale = 1.0 / std::sqrt(ss / double(dim) + 1e-5);
        for (std::size_t i = 0; i < dim; ++i) {
          double want = in[r * dim + i] * scale * wt[i];
          REQUIRE(std::fabs(double(o[r * dim + i]) - want) <= 1e-5 * std::fabs(want) + 1e-6);
        }
      }
      // in place gives the same answer
      auto inplace = in;
      impl.rmsnorm(inplace.data(), wt.data(), inplace.data(), 2, dim, 1e-5f);
      REQUIRE(inplace == o);
    }
  }
}

TEST_CASE("rmsnorm of an all-zero row is zero, not NaN, because of eps") {
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    std::vector<float> x(10, 0.0f), w(10, 1.0f), o(10, 1.0f);
    impl.rmsnorm(x.data(), w.data(), o.data(), 1, 10, 1e-5f);
    for (float v : o) REQUIRE(v == 0.0f);
  }
}

TEST_CASE("silu and swiglu match the reference over a wide range, including tails") {
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    for (std::size_t n : {1u, 5u, 8u, 13u, 64u, 101u}) {
      INFO(impl.name << " n=" << n);
      auto g = random_vec(n, 6, -30.0f, 30.0f), u = random_vec(n, 7, -2.0f, 2.0f);
      std::vector<float> o(n), o2(n);
      impl.silu(g.data(), o.data(), n);
      impl.swiglu(g.data(), u.data(), o2.data(), n);
      for (std::size_t i = 0; i < n; ++i) {
        double want = silu_ref(g[i]);
        REQUIRE(std::fabs(double(o[i]) - want) <= 2e-6 * std::fabs(want) + 1e-7);
        REQUIRE(std::fabs(double(o2[i]) - want * u[i]) <= 2e-6 * std::fabs(want * u[i]) + 1e-7);
      }
      auto g2 = g;  // in place
      impl.swiglu(g2.data(), u.data(), g2.data(), n);
      REQUIRE(g2 == o2);
    }
  }
}

TEST_CASE("silu at extreme and special inputs") {
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    INFO(impl.name);
    std::vector<float> x = {0.0f, 100.0f, -100.0f, 1000.0f, -1000.0f, 1.0f, -1.0f, 88.0f};
    std::vector<float> o(x.size());
    impl.silu(x.data(), o.data(), x.size());
    REQUIRE(o[0] == 0.0f);
    REQUIRE_THAT(o[1], Catch::Matchers::WithinRel(100.0f, 1e-6f));
    REQUIRE(std::fabs(o[2]) < 1e-30f);
    REQUIRE_THAT(o[3], Catch::Matchers::WithinRel(1000.0f, 1e-6f));
    REQUIRE(std::fabs(o[4]) < 1e-30f);
    REQUIRE_THAT(o[5], Catch::Matchers::WithinRel(0.7310586f, 1e-6f));
    REQUIRE_THAT(o[6], Catch::Matchers::WithinRel(-0.2689414f, 1e-6f));
    for (float v : o) REQUIRE(std::isfinite(v));
  }
}

TEST_CASE("AVX2 and scalar kernels agree with each other") {
  if (!k::avx2_supported()) SKIP("CPU has no AVX2/FMA");
  auto a = random_vec(6 * 130, 8), b = random_vec(11 * 130, 9);
  std::vector<float> c1(66), c2(66);
  k::scalar::matmul_nt(a.data(), b.data(), c1.data(), 6, 11, 130);
  k::avx2::matmul_nt(a.data(), b.data(), c2.data(), 6, 11, 130);
  for (std::size_t i = 0; i < c1.size(); ++i) REQUIRE(std::fabs(c1[i] - c2[i]) < 1e-4f);
}

struct ScalarGuard {  // restores dispatch even if a REQUIRE throws
  ScalarGuard() { k::force_scalar(true); }
  ~ScalarGuard() { k::force_scalar(false); }
};

TEST_CASE("a NaN logit makes the whole softmax row NaN") {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    for (std::size_t cols : {3u, 8u, 11u}) {
      INFO(impl.name << " cols=" << cols);
      std::vector<float> x(cols, 1.0f);
      x[1] = nan;
      impl.softmax(x.data(), 1, cols);
      for (float v : x) REQUIRE(std::isnan(v));
    }
  }
}

TEST_CASE("silu is zero for very negative inputs and NaN for NaN") {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (auto& impl : impls()) {
    if (!impl.available) continue;
    INFO(impl.name);
    std::vector<float> x = {-89.0f, -1e30f, nan, -88.5f, 2.0f, -1e10f, 5.0f, -3.0f, nan};
    std::vector<float> o(x.size());
    impl.silu(x.data(), o.data(), x.size());
    for (std::size_t i : {0u, 1u, 3u, 5u}) REQUIRE(std::fabs(o[i]) < 1e-30f);
    REQUIRE(std::isnan(o[2]));
    REQUIRE(std::isnan(o[8]));
    REQUIRE_THAT(o[4], Catch::Matchers::WithinRel(1.7615942f, 1e-6f));
  }
}

TEST_CASE("AVX2 softmax, rmsnorm, silu and swiglu agree with the scalar versions") {
  if (!k::avx2_supported()) SKIP("CPU has no AVX2/FMA");
  for (std::size_t n : {1u, 9u, 64u, 197u}) {
    auto x = random_vec(2 * n, 10, -20.0f, 20.0f), w = random_vec(n, 11, 0.5f, 1.5f), u = random_vec(2 * n, 12);
    auto s1 = x, s2 = x;
    k::scalar::softmax_rows(s1.data(), 2, n);
    k::avx2::softmax_rows(s2.data(), 2, n);
    std::vector<float> r1(2 * n), r2(2 * n), a1(2 * n), a2(2 * n), g1(2 * n), g2(2 * n);
    k::scalar::rmsnorm_rows(x.data(), w.data(), r1.data(), 2, n, 1e-5f);
    k::avx2::rmsnorm_rows(x.data(), w.data(), r2.data(), 2, n, 1e-5f);
    k::scalar::silu(x.data(), a1.data(), 2 * n);
    k::avx2::silu(x.data(), a2.data(), 2 * n);
    k::scalar::swiglu(x.data(), u.data(), g1.data(), 2 * n);
    k::avx2::swiglu(x.data(), u.data(), g2.data(), 2 * n);
    for (std::size_t i = 0; i < 2 * n; ++i) {
      INFO("n=" << n << " i=" << i);
      REQUIRE(std::fabs(s1[i] - s2[i]) <= 1e-5f * s1[i] + 1e-9f);
      REQUIRE(std::fabs(r1[i] - r2[i]) <= 1e-5f * std::fabs(r1[i]) + 1e-6f);
      REQUIRE(std::fabs(a1[i] - a2[i]) <= 1e-5f * std::fabs(a1[i]) + 1e-6f);
      REQUIRE(std::fabs(g1[i] - g2[i]) <= 1e-5f * std::fabs(g1[i]) + 1e-6f);
    }
  }
}

TEST_CASE("the dispatcher honours force_scalar") {
  const bool before = k::using_avx2();
  ScalarGuard guard;
  REQUIRE_FALSE(k::using_avx2());
  float x[3] = {1, 2, 3};
  k::softmax_rows(x, 1, 3);
  REQUIRE_THAT(x[0] + x[1] + x[2], Catch::Matchers::WithinAbs(1.0, 1e-6));
  k::force_scalar(false);
  REQUIRE(k::using_avx2() == before);
  REQUIRE(k::using_avx2() == k::avx2_supported());
}
