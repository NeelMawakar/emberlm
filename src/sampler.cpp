#include "ember/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ember {
namespace {

void check_logits(std::span<const float> l) {
  if (l.empty()) throw std::invalid_argument("no logits");
  for (float x : l)
    if (std::isnan(x) || x == std::numeric_limits<float>::infinity()) throw std::invalid_argument("logits contain NaN or +inf");
}

void check_config(const SamplerConfig& c) {
  if (!std::isfinite(c.temperature) || c.temperature < 0.0f) throw std::invalid_argument("temperature must be finite and >= 0");
  if (!(c.top_p > 0.0f && c.top_p <= 1.0f)) throw std::invalid_argument("top_p must be in (0, 1]");
}

}  // namespace

std::int32_t argmax(std::span<const float> l) {
  check_logits(l);
  std::size_t best = 0;
  for (std::size_t i = 1; i < l.size(); ++i)
    if (l[i] > l[best]) best = i;  // strict, so the lowest index wins a tie
  return static_cast<std::int32_t>(best);
}

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg), state_(cfg.seed) { check_config(cfg); }

double Sampler::uniform() {
  state_ += 0x9E3779B97F4A7C15ull;  // SplitMix64, Steele, Lea and Flood (2014)
  std::uint64_t z = state_;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return static_cast<double>(z >> 11) * 0x1.0p-53;
}

std::vector<double> Sampler::distribution(std::span<const float> logits, const SamplerConfig& cfg) {
  check_config(cfg);
  check_logits(logits);
  const std::size_t n = logits.size();
  std::vector<double> p(n, 0.0);
  const std::size_t top = static_cast<std::size_t>(argmax(logits));
  if (cfg.temperature == 0.0f || logits[top] == -std::numeric_limits<float>::infinity()) {
    p[top] = 1.0;  // greedy (also the fallback when every token is forbidden)
    return p;
  }
  // softmax(logits / T), shifted by the maximum so exp never overflows
  const double mx = static_cast<double>(logits[top]);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    p[i] = std::exp((static_cast<double>(logits[i]) - mx) / static_cast<double>(cfg.temperature));
    sum += p[i];
  }
  for (auto& x : p) x /= sum;
  if (cfg.top_p < 1.0f) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return p[a] > p[b]; });
    double cum = 0.0;
    std::size_t keep = n;
    for (std::size_t r = 0; r < n; ++r) {
      cum += p[order[r]];
      if (cum >= static_cast<double>(cfg.top_p)) { keep = r + 1; break; }
    }
    double kept = 0.0;
    for (std::size_t r = 0; r < keep; ++r) kept += p[order[r]];
    for (std::size_t r = keep; r < n; ++r) p[order[r]] = 0.0;
    for (std::size_t r = 0; r < keep; ++r) p[order[r]] /= kept;
  }
  return p;
}

std::int32_t Sampler::draw(std::span<const double> p) {
  double total = 0.0;
  for (double x : p) {
    if (!std::isfinite(x) || x < 0.0) throw std::invalid_argument("weights must be finite and >= 0");
    total += x;
  }
  if (!(total > 0.0)) throw std::invalid_argument("no positive weight to draw from");
  const double u = uniform() * total;
  double cum = 0.0;
  std::size_t last = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (p[i] <= 0.0) continue;
    last = i;
    cum += p[i];
    if (u < cum) return static_cast<std::int32_t>(i);
  }
  return static_cast<std::int32_t>(last);  // rounding left u just above the total
}

std::int32_t Sampler::sample(std::span<const float> logits) {
  if (cfg_.temperature == 0.0f) return argmax(logits);
  return draw(distribution(logits, cfg_));
}

}  // namespace ember
