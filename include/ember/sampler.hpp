#pragma once
// Choosing the next token from the logits: greedy, temperature, and top-p (nucleus) sampling.
//
// Top-p: Holtzman et al., "The Curious Case of Neural Text Degeneration" (2020): keep the smallest set
// of most probable tokens whose probability adds up to at least p, renormalize, and draw from it.
// The random numbers come from a small generator written here (SplitMix64), not from <random>,
// because the standard distributions give different results on different standard libraries and we
// want the same seed to give the same text everywhere.

#include <cstdint>
#include <span>
#include <vector>

namespace ember {

struct SamplerConfig {
  float temperature = 0.0f;  // 0 means greedy (always the most likely token, lowest id on ties)
  float top_p = 1.0f;        // in (0, 1]; 1 keeps every token
  std::uint64_t seed = 0;
};

class Sampler {
 public:
  // Throws std::invalid_argument for a negative or non-finite temperature, or top_p outside (0, 1].
  explicit Sampler(const SamplerConfig& cfg);

  // Picks a token id from one row of logits. Throws std::invalid_argument if the row is empty or
  // holds a NaN or +infinity. A logit of -infinity is a token that can never be chosen (unless all are).
  std::int32_t sample(std::span<const float> logits);

  // The distribution `sample` draws from after temperature and top-p (zero outside the nucleus).
  // For greedy it is one-hot. Exposed so tests can check it exactly.
  static std::vector<double> distribution(std::span<const float> logits, const SamplerConfig& cfg);

 // A draw from an explicit distribution (non-negative weights, not necessarily summing to exactly 1; the last
  // positive entry is returned if rounding leaves the draw above the total). Uses the same random stream as
  // `sample`. Throws std::invalid_argument if no weight is positive or any is negative or not finite.
  std::int32_t draw(std::span<const double> p);
  double uniform();  // [0, 1)

 private:
  SamplerConfig cfg_;
  std::uint64_t state_;
};

std::int32_t argmax(std::span<const float> logits);  // lowest index among ties

}  // namespace ember
