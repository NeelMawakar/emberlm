#pragma once
// A Llama-style decoder (RMSNorm, rotary embeddings, SwiGLU, no biases) whose weights are
// memory-mapped from a file written by reference/build.py. The model is specified in
// docs/FORMAT.md; `forward` recomputes everything for the whole sequence (the KV cache
// arrives with generation).

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ember/container.hpp"
#include "ember/tensor.hpp"

namespace ember {

struct Config {
  std::size_t vocab = 0, dim = 0, n_layers = 0, n_heads = 0, ffn = 0, max_seq = 0;
  float rope_theta = 10000.0f, norm_eps = 1e-5f;
  std::size_t head_dim() const { return dim / n_heads; }
};

// Called with the name used in the reference files without its "act." prefix
// ("embed", "layer3.attn_resid", "layer3.out", "final_norm", "logits") and a [seq, width] tensor.
using Trace = std::function<void(std::string_view name, const Tensor& value)>;

class Model {
 public:
  // Throws FormatError if the metadata is inconsistent or a weight is missing or has the wrong shape.
  static Model load(const std::string& path);
  static Model from_container(Container c);

  const Config& config() const { return cfg_; }

  // Logits for every position, [ids.size(), vocab]. Throws std::invalid_argument if the sequence is
  // empty or longer than max_seq, or a token id is outside the vocabulary.
  Tensor forward(std::span<const std::int32_t> ids, const Trace& trace = nullptr) const;

 private:
  struct Layer {
    Tensor attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down;
  };
  Container file_;  // owns the mapping every weight Tensor points into
  Config cfg_;
  Tensor tok_emb_, final_norm_;
  std::vector<Layer> layers_;
  std::vector<float> rope_cos_, rope_sin_;  // [max_seq, head_dim / 2]
};

}  // namespace ember
