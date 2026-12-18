#pragma once
// Perplexity of a model on a token sequence: exp of the mean negative log probability the model gives to each
// next token. The sequence is cut into non-overlapping windows of `window` tokens (at most max_seq); each is run
// from scratch, and every token but the first of a window is scored. Lower is better; a model that guesses
// uniformly over V tokens scores exactly V.
#include <cstdint>
#include <span>

#include "ember/model.hpp"

namespace ember {

struct Perplexity {
  double mean_nll = 0;     // nats per token
  double perplexity = 0;   // exp(mean_nll)
  std::size_t tokens = 0;  // how many predictions were scored
};

// Throws std::invalid_argument if window < 2, window > max_seq, a token is out of range, or fewer than
// 2 tokens are given. A final partial window of at least 2 tokens is scored too.
Perplexity perplexity(const Model& model, std::span<const std::int32_t> tokens, std::size_t window);

}  // namespace ember
