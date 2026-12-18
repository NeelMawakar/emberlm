#pragma once
// Greedy speculative decoding: a small "draft" model guesses a few tokens, the large "target" model
// checks all of them in one forward pass, and the longest correct prefix is kept.
//
// Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding" (2023), and
// Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023). Both papers
// handle sampling with a rejection step; this file implements only the greedy case, where the rule is
// simply "accept a guess if it is the token the target would have picked", and the output is the same
// token for token as plain greedy decoding with the target alone.

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "ember/model.hpp"

namespace ember {

struct SpecStats {
  std::size_t rounds = 0;           // draft-then-verify rounds
  std::size_t proposed = 0;         // tokens the draft guessed
  std::size_t accepted = 0;         // guesses the target agreed with
  std::size_t target_positions = 0; // positions the target model processed (prompt + verification)
  std::size_t draft_positions = 0;  // positions the draft model processed
  double acceptance_rate() const { return proposed ? double(accepted) / double(proposed) : 0.0; }
};

// Same contract as generate() with a greedy sampler: returns the new tokens, stops after `max_new`, when the
// context is full (min of both models' max_seq), or when `on_token` returns false. `k` is how many tokens the
// draft guesses per round (k = 0 degenerates to plain decoding). Both models must share one vocabulary.
// Throws std::invalid_argument for an empty or too long prompt, a bad token id or a vocabulary mismatch.
std::vector<std::int32_t> generate_speculative(const Model& target, const Model& draft, std::span<const std::int32_t> prompt,
                                               std::size_t max_new, std::size_t k, SpecStats* stats = nullptr,
                                               const std::function<bool(std::int32_t)>& on_token = nullptr);

}  // namespace ember
