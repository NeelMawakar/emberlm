#include "ember/generate.hpp"

#include <stdexcept>

namespace ember {

std::vector<std::int32_t> generate(const Model& model, std::span<const std::int32_t> prompt, std::size_t max_new,
                                   Sampler& sampler, const std::function<bool(std::int32_t)>& on_token, KVCache* cache) {
  const Config& cfg = model.config();
  if (prompt.empty() || prompt.size() > cfg.max_seq) throw std::invalid_argument("prompt length must be in 1..max_seq");
  KVCache local(cfg);
  KVCache& kv = cache ? *cache : local;
  if (kv.length() != 0) throw std::invalid_argument("generate needs an empty cache");
  for (auto id : prompt)
    if (id < 0 || static_cast<std::size_t>(id) >= cfg.vocab) throw std::invalid_argument("token id out of range");
  std::vector<std::int32_t> out;
  if (max_new == 0) return out;

  Tensor logits = model.forward(prompt, kv);  // prefill: the prompt in one pass
  while (true) {
    const std::size_t last = logits.dim(0) - 1;
    const std::int32_t tok = sampler.sample({logits.data() + last * cfg.vocab, cfg.vocab});
    out.push_back(tok);
    if ((on_token && !on_token(tok)) || out.size() >= max_new || kv.length() >= kv.capacity()) break;
    const std::int32_t one[1] = {tok};
    logits = model.forward(one, kv);  // decode: one position, attending to the cache
  }
  return out;
}

}  // namespace ember
