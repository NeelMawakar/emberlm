#pragma once
// A small random model written to a file and loaded, for tests that need a model but not a trained one.
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "container_builder.hpp"
#include "ember/model.hpp"

struct Dims { std::size_t vocab = 11, dim = 8, layers = 2, heads = 2, ffn = 12, max_seq = 16; };

inline std::vector<float> rnd(std::mt19937& g, std::size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

struct Weights { std::map<std::string, std::vector<float>> w; };

inline Weights make_weights(const Dims& d, unsigned seed) {
  std::mt19937 g(seed);
  Weights r;
  r.w["tok_emb"] = rnd(g, d.vocab * d.dim, 0.5f);
  auto ones = [&](std::size_t n) { auto v = rnd(g, n, 0.1f); for (auto& x : v) x += 1.0f; return v; };
  r.w["final_norm"] = ones(d.dim);
  for (std::size_t i = 0; i < d.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    r.w[p + "attn_norm"] = ones(d.dim);
    r.w[p + "ffn_norm"] = ones(d.dim);
    for (auto n : {"wq", "wk", "wv", "wo"}) r.w[p + n] = rnd(g, d.dim * d.dim, 0.4f);
    r.w[p + "w_gate"] = rnd(g, d.ffn * d.dim, 0.4f);
    r.w[p + "w_up"] = rnd(g, d.ffn * d.dim, 0.4f);
    r.w[p + "w_down"] = rnd(g, d.dim * d.ffn, 0.4f);
  }
  return r;
}

inline std::vector<std::uint64_t> shape_of(const std::string& name, const Dims& d) {
  auto ends = [&](const char* s) { return name.size() >= std::string(s).size() && name.rfind(s) == name.size() - std::string(s).size(); };
  if (name == "tok_emb") return {d.vocab, d.dim};
  if (ends("norm")) return {d.dim};
  if (ends("w_gate") || ends("w_up")) return {d.ffn, d.dim};
  if (ends("w_down")) return {d.dim, d.ffn};
  return {d.dim, d.dim};
}

inline Builder make_file(const Dims& d, const Weights& w) {
  Builder b;
  b.meta = {{"vocab", std::int64_t(d.vocab)}, {"dim", std::int64_t(d.dim)}, {"n_layers", std::int64_t(d.layers)},
            {"n_heads", std::int64_t(d.heads)}, {"ffn", std::int64_t(d.ffn)}, {"max_seq", std::int64_t(d.max_seq)},
            {"rope_theta", 10000.0}, {"norm_eps", 1e-5}};
  for (auto& [name, v] : w.w) b.f32(name, shape_of(name, d), v);
  return b;
}

// Owns the bytes so the Container stays valid; Model::from_container takes a Container by value,
// so tests go through a file on disk, which is also what production does.
inline ember::Model write_and_load(const Builder& b, const std::string& tag, ember::QuantOptions quant = {}) {
  const auto path = (std::filesystem::temp_directory_path() / ("ember_test_model_" + tag + ".emb")).string();
  auto bytes = b.build();
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
  }
  struct Cleanup { std::string p; ~Cleanup() { std::filesystem::remove(p); } } cleanup{path};
  return ember::Model::load(path, quant);  // the mapping outlives the unlinked file
}

