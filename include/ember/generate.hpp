#pragma once
// Text generation: feed the prompt through the model once, then one token at a time, reusing the
// keys and values in a KVCache so each step costs one position instead of the whole sequence.

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "ember/model.hpp"
#include "ember/sampler.hpp"

namespace ember {

// Returns the newly generated tokens (not the prompt). Stops after `max_new` tokens, when the
// context is full (prompt + generated fills the cache: its capacity, max_seq by default), or when `on_token` returns false (it is
// called with each new token, which is included in the result). Throws std::invalid_argument for an
// empty prompt, a prompt longer than max_seq, or a bad token id.
// If `cache` is null a fresh one is used; otherwise it must be empty.
std::vector<std::int32_t> generate(const Model& model, std::span<const std::int32_t> prompt, std::size_t max_new,
                                   Sampler& sampler, const std::function<bool(std::int32_t)>& on_token = nullptr,
                                   KVCache* cache = nullptr);

}  // namespace ember
