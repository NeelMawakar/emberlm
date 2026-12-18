#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "ember/generate.hpp"
#include "ember/kernels.hpp"
#include "ember/quant.hpp"
#include "random_model.hpp"

using ember::Model;
using ember::QMatrix;
using ember::QuantOptions;

namespace {
std::vector<float> rv(std::size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 g(seed);
  return rnd(g, n, scale);
}
double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, double(std::fabs(a[i] - b[i])));
  return d;
}
}  // namespace

TEST_CASE("quantization error is at most half a step per group") {
  for (int bits : {8, 4}) {
    const std::size_t R = 5, C = 96, G = 32;
    const auto w = rv(R * C, 3 + unsigned(bits), 0.7f);
    const auto q = QMatrix::quantize(w.data(), R, C, bits, G);
    std::vector<float> back(R * C);
    q.dequantize(back.data());
    for (std::size_t r = 0; r < R; ++r)
      for (std::size_t c = 0; c < C; ++c) {
        const float scale = q.scales()[r * (C / G) + c / G];
        INFO("bits " << bits << " r " << r << " c " << c);
        REQUIRE(std::fabs(back[r * C + c] - w[r * C + c]) <= 0.5f * scale * 1.0001f);
      }
  }
}

TEST_CASE("the largest weight in a group is represented exactly and 8 bits beat 4") {
  const std::size_t C = 32;
  std::vector<float> w(C, 0.0f);
  w[5] = -3.0f; w[9] = 1.0f;
  for (int bits : {8, 4}) {
    const auto q = QMatrix::quantize(w.data(), 1, C, bits, C);
    std::vector<float> back(C);
    q.dequantize(back.data());
    REQUIRE(std::fabs(back[5] + 3.0f) < 1e-6f);
  }
  const auto w2 = rv(64 * 64, 9);
  std::vector<float> b8(64 * 64), b4(64 * 64);
  QMatrix::quantize(w2.data(), 64, 64, 8).dequantize(b8.data());
  QMatrix::quantize(w2.data(), 64, 64, 4).dequantize(b4.data());
  REQUIRE(max_abs_diff(w2, b8) < max_abs_diff(w2, b4) / 8);
}

TEST_CASE("all-zero groups, tiny and huge values do not produce NaN") {
  std::vector<float> w(64, 0.0f);
  for (std::size_t i = 32; i < 64; ++i) w[i] = (i % 2 ? 1e-30f : -3e38f);
  for (int bits : {8, 4}) {
    const auto q = QMatrix::quantize(w.data(), 2, 32, bits, 32);
    std::vector<float> back(64);
    q.dequantize(back.data());
    for (std::size_t i = 0; i < 32; ++i) REQUIRE(back[i] == 0.0f);
    for (float x : back) REQUIRE(std::isfinite(x));
    REQUIRE(back[32] == -3e38f);
  }
}

TEST_CASE("bad quantization arguments are rejected") {
  std::vector<float> w(64, 1.0f);
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 2, 32, 5), std::invalid_argument);
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 2, 32, 8, 12), std::invalid_argument);  // 32 % 12 != 0
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 2, 32, 4, 7), std::invalid_argument);   // odd group
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 0, 32, 8), std::invalid_argument);
  w[3] = std::numeric_limits<float>::quiet_NaN();
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 2, 32, 8), std::invalid_argument);
  w[3] = std::numeric_limits<float>::infinity();
  REQUIRE_THROWS_AS(QMatrix::quantize(w.data(), 2, 32, 4), std::invalid_argument);
  QMatrix empty;
  float a = 0, c = 0;
  REQUIRE_THROWS_AS(empty.matmul(&a, &c, 1), std::logic_error);
}

TEST_CASE("storage size: 8 bits is about a quarter of float32 and 4 bits about an eighth") {
  const auto w = rv(64 * 128, 1);
  const double f32 = 64.0 * 128.0 * 4.0;
  REQUIRE(QMatrix::quantize(w.data(), 64, 128, 8).bytes() == 64 * 128 + 64 * 4 * 4);
  REQUIRE(QMatrix::quantize(w.data(), 64, 128, 4).bytes() == 64 * 128 / 2 + 64 * 4 * 4);
  REQUIRE(double(QMatrix::quantize(w.data(), 64, 128, 8).bytes()) / f32 < 0.30);
  REQUIRE(double(QMatrix::quantize(w.data(), 64, 128, 4).bytes()) / f32 < 0.16);
}

TEST_CASE("quantized matmul equals a float matmul on the dequantized weights; scalar equals AVX2") {
  struct Shape { std::size_t m, n, k, g; };
  for (Shape s : {Shape{1, 1, 8, 8}, {1, 7, 32, 32}, {3, 5, 64, 32}, {2, 9, 48, 16}, {4, 3, 36, 6}, {1, 17, 160, 32}}) {
    const auto w = rv(s.n * s.k, unsigned(s.k + s.n), 0.5f);
    const auto a = rv(s.m * s.k, unsigned(s.m + 100));
    for (int bits : {8, 4}) {
      const auto q = QMatrix::quantize(w.data(), s.n, s.k, bits, s.g);
      std::vector<float> dq(s.n * s.k);
      q.dequantize(dq.data());
      std::vector<float> want(s.m * s.n), got(s.m * s.n);
      for (std::size_t i = 0; i < s.m; ++i)
        for (std::size_t j = 0; j < s.n; ++j) {
          double acc = 0;
          for (std::size_t p = 0; p < s.k; ++p) acc += double(a[i * s.k + p]) * double(dq[j * s.k + p]);
          want[i * s.n + j] = float(acc);
        }
      auto check = [&](const char* name) {
        INFO(name << " bits " << bits << " m " << s.m << " n " << s.n << " k " << s.k << " group " << s.g);
        REQUIRE(max_abs_diff(want, got) < 1e-4);
      };
      ember::kernels::force_scalar(true);
      q.matmul(a.data(), got.data(), s.m);
      ember::kernels::force_scalar(false);
      check("scalar");
      if (ember::kernels::avx2_supported()) {
        q.matmul(a.data(), got.data(), s.m);
        check("avx2");
      }
    }
  }
}

namespace {
Dims big() { Dims d; d.dim = 64; d.ffn = 96; d.heads = 2; d.vocab = 20; d.max_seq = 24; return d; }
Model load_with(unsigned seed, QuantOptions o, const char* tag) {
  const Dims d = big();
  auto w = make_weights(d, seed);
  // Random weights with std 0.4 amplify every perturbation layer after layer; shrink them to a gain near 1,
  // as in a trained model, so the test measures the quantization and not the chaos of a random network.
  for (auto& [name, v] : w.w)
    if (name.find("norm") == std::string::npos && name != "tok_emb") for (auto& x : v) x *= 0.125f;
  return write_and_load(make_file(d, w), std::string("q") + tag + std::to_string(seed), o);
}
}  // namespace

TEST_CASE("a quantized model stays close to the float one, 8 bits closer than 4") {
  std::vector<std::int32_t> ids(20);
  std::mt19937 g(4);
  for (auto& x : ids) x = std::int32_t(g() % 20);
  const auto ref = load_with(2, {}, "f").forward(ids);
  double err8 = 0, err4 = 0, mag = 0;
  const auto o8 = load_with(2, {8, 32}, "8").forward(ids);
  const auto o4 = load_with(2, {4, 32}, "4").forward(ids);
  for (std::size_t i = 0; i < ref.size(); ++i) {
    err8 = std::max(err8, double(std::fabs(o8.data()[i] - ref.data()[i])));
    err4 = std::max(err4, double(std::fabs(o4.data()[i] - ref.data()[i])));
    mag = std::max(mag, double(std::fabs(ref.data()[i])));
  }
  INFO("max logit " << mag << " err8 " << err8 << " err4 " << err4);
  REQUIRE(err8 < 0.02 * mag);
  REQUIRE(err8 < err4);
  REQUIRE(err4 < 0.5 * mag);
}

TEST_CASE("quantized models are smaller and cached decoding still matches uncached") {
  const auto f = load_with(3, {}, "f"), m8 = load_with(3, {8, 32}, "8"), m4 = load_with(3, {4, 32}, "4");
  REQUIRE(m8.weight_bytes() < f.weight_bytes());
  REQUIRE(m4.weight_bytes() < m8.weight_bytes());
  REQUIRE(m4.quant().bits == 4);
  for (const Model* m : {&m8, &m4}) {
    std::vector<std::int32_t> ids(12);
    std::mt19937 g(8);
    for (auto& x : ids) x = std::int32_t(g() % 20);
    const auto full = m->forward(ids);
    ember::KVCache cache(m->config());
    const std::size_t V = m->config().vocab;
    for (std::size_t t = 0; t < ids.size(); ++t) {
      const auto row = m->forward(std::span<const std::int32_t>(ids).subspan(t, 1), cache);
      for (std::size_t c = 0; c < V; ++c)
        REQUIRE(std::fabs(row.data()[c] - full.data()[t * V + c]) <= 1e-4 + 1e-4 * std::fabs(full.data()[t * V + c]));
    }
  }
}

TEST_CASE("quantization options that do not fit the model are rejected") {
  REQUIRE_THROWS_AS(load_with(1, {3, 32}, "bad"), std::invalid_argument);
  REQUIRE_THROWS_AS(load_with(1, {8, 40}, "bad"), std::invalid_argument);  // 64 % 40 != 0
}
