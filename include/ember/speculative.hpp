#pragma once
// Greedy speculative decoding: a small "draft" model guesses a few tokens, the large "target" model
// checks all of them in one forward pass, and the longest correct prefix is kept.
//
// Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding" (2023), and
// Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023). Both papers
// handle sampling with a rejection step; this file implements only the greedy case, where the rule is
// simply "accept a guess if it is the token the target would have picked", and the output is the same
// token for token as plain greedy decoding with the target alone (as long as the draft's context is at
// least as long as the target's: the run ends when the shorter of the two contexts is full).

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "ember/model.hpp"
#include "ember/sampler.hpp"

namespace ember {

struct SpecStats {
  std::size_t rounds = 0;           // draft-then-verify rounds
  std::size_t proposed = 0;         // tokens the draft guessed
  std::size_t accepted = 0;         // guesses the target agreed with
  std::size_t target_positions = 0; // positions the target model processed (prompt + verification)
  std::size_t draft_positions = 0;  // positions the draft model processed
  // Counted per round when the target's verdict is known, even if on_token or max_new then cuts the round short.
  double acceptance_rate() const { return proposed ? double(accepted) / double(proposed) : 0.0; }
};

// Same contract as generate() with a greedy sampler: returns the new tokens, stops after `max_new`, when the
// context is full (min of both models' max_seq), or when `on_token` returns false. `k` is how many tokens the
// draft guesses per round (k = 0 gives plain decoding, with the draft model still run on every token, so it is slower). Both models must share one vocabulary.
// Throws std::invalid_argument for an empty or too long prompt, a bad token id or a vocabulary mismatch.
std::vector<std::int32_t> generate_speculative(const Model& target, const Model& draft, std::span<const std::int32_t> prompt,
                                               std::size_t max_new, std::size_t k, SpecStats* stats = nullptr,
                                               const std::function<bool(std::int32_t)>& on_token = nullptr);

// ---- Sampling (temperature and top-p) ----
//
// The rejection rule of both papers. The draft draws guess d_i from its own distribution q_i; the target's
// distribution at the same place is p_i. The guess is kept with probability min(1, p_i(d_i) / q_i(d_i)). On the first
// rejection the replacement token is drawn from the residual norm(max(0, p_i - q_i)) and the round ends; if every
// guess is kept, one more token is drawn from p_k. Then each emitted token has exactly the distribution p_i given the
// tokens before it, whatever q is: P(emit x) = q(x) min(1, p(x)/q(x)) + P(reject) * residual(x) = p(x).
// tests/test_speculative_sampling.cpp checks this by simulation. Both models go through Sampler::distribution with
// the same temperature and top-p, so a token outside the target's nucleus has p = 0 and is never emitted.

struct VerifyResult {
  std::size_t accepted = 0;  // guesses kept (a prefix of the guesses)
  std::int32_t next = 0;     // the token after them: a replacement from the residual, or a bonus drawn from p_k
};

// One round's decision. `p` has draft.size() + 1 rows (target distributions: row i for the place of guess i, the last
// row for the place after all guesses); `q` has draft.size() rows (the distributions the guesses were drawn from).
// Throws std::invalid_argument on a size mismatch, rows of different lengths, a guess outside the rows, or a guess
// with q_i(d_i) = 0 (it could not have been drawn).
VerifyResult speculative_verify(std::span<const std::vector<double>> p, std::span<const std::vector<double>> q,
                                std::span<const std::int32_t> draft, Sampler& rng);

// Like generate_speculative, but for sampling: the tokens are a sample from the target's distribution, as if
// generate() had been called with a Sampler of this config (not the same tokens for the same seed, but the same
// distribution). With temperature 0 the rule reduces to the greedy test and the output equals plain greedy
// decoding. One random stream, from cfg.seed. Same stopping rules, errors and statistics.
std::vector<std::int32_t> generate_speculative_sampled(const Model& target, const Model& draft, std::span<const std::int32_t> prompt,
                                                       std::size_t max_new, std::size_t k, const SamplerConfig& cfg,
                                                       SpecStats* stats = nullptr,
                                                       const std::function<bool(std::int32_t)>& on_token = nullptr);

}  // namespace ember
