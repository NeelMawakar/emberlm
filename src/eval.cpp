#include "ember/eval.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ember {

Perplexity perplexity(const Model& model, std::span<const std::int32_t> tokens, std::size_t window) {
  const std::size_t V = model.config().vocab;
  if (window < 2 || window > model.config().max_seq) throw std::invalid_argument("window must be in 2..max_seq");
  if (tokens.size() < 2) throw std::invalid_argument("need at least 2 tokens");
  double total = 0;
  std::size_t count = 0;
  for (std::size_t start = 0; start + 2 <= tokens.size(); start += window) {
    const auto part = tokens.subspan(start, std::min(window, tokens.size() - start));
    const Tensor logits = model.forward(part);  // validates token ids
    for (std::size_t t = 0; t + 1 < part.size(); ++t) {
      const float* row = logits.data() + t * V;
      const double mx = *std::max_element(row, row + V);
      double sum = 0;
      for (std::size_t i = 0; i < V; ++i) sum += std::exp(double(row[i]) - mx);
      total += mx + std::log(sum) - double(row[static_cast<std::size_t>(part[t + 1])]);  // -log p(next)
      ++count;
    }
  }
  const double mean = total / double(count);
  return {mean, std::exp(mean), count};
}

}  // namespace ember
