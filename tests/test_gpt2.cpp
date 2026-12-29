// GPT-2 architecture: learned positions, LayerNorm, GELU and biases.
// 1. A random GPT-2 file checked layer by layer against a plain double-precision implementation written here from the formulas.
// 2. Cached, batched and quantized paths agree with the plain pass.
// 3. Malformed files are rejected.
// 4. When `python -m reference.gpt2_convert --random-test-model --out build/reference` has run, a Hugging Face GPT-2
//    with random weights is the oracle (CI sets EMBER_REQUIRE_REFERENCE=1 so a missing file fails).
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <random>

#include "container_builder.hpp"
#include "ember/generate.hpp"
#include "random_model.hpp"

using ember::FormatError;
using ember::KVCache;
using ember::Model;

namespace {

using Mat = std::vector<std::vector<double>>;

Dims gpt2_dims() { Dims d; d.vocab = 13; d.dim = 12; d.layers = 2; d.heads = 3; d.ffn = 20; d.max_seq = 16; return d; }

std::string tensor_name_shape(const std::string& n, const Dims& d, std::vector<std::uint64_t>& shape) {
  auto ends = [&](const char* s) { const std::string t(s); return n.size() >= t.size() && n.compare(n.size() - t.size(), t.size(), t) == 0; };
  if (n == "tok_emb") shape = {d.vocab, d.dim};
  else if (n == "pos_emb") shape = {d.max_seq, d.dim};
  else if (ends("w_up")) shape = {d.ffn, d.dim};
  else if (ends("w_down")) shape = {d.dim, d.ffn};
  else if (ends("b_up")) shape = {d.ffn};
  else if (ends("norm") || ends("norm_bias") || ends("bq") || ends("bk") || ends("bv") || ends("bo") || ends("b_down")) shape = {d.dim};
  else shape = {d.dim, d.dim};
  return n;
}

Weights make_gpt2_weights(const Dims& d, unsigned seed) {
  std::mt19937 g(seed);
  Weights r;
  auto around1 = [&](std::size_t n) { auto v = rnd(g, n, 0.2f); for (auto& x : v) x += 1.0f; return v; };
  r.w["tok_emb"] = rnd(g, d.vocab * d.dim, 0.6f);
  r.w["pos_emb"] = rnd(g, d.max_seq * d.dim, 0.6f);
  r.w["final_norm"] = around1(d.dim);
  r.w["final_norm_bias"] = rnd(g, d.dim, 0.3f);
  for (std::size_t i = 0; i < d.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    r.w[p + "attn_norm"] = around1(d.dim); r.w[p + "attn_norm_bias"] = rnd(g, d.dim, 0.3f);
    r.w[p + "ffn_norm"] = around1(d.dim); r.w[p + "ffn_norm_bias"] = rnd(g, d.dim, 0.3f);
    for (auto n : {"wq", "wk", "wv", "wo"}) r.w[p + n] = rnd(g, d.dim * d.dim, 0.4f);
    for (auto n : {"bq", "bk", "bv", "bo", "b_down"}) r.w[p + n] = rnd(g, d.dim, 0.3f);
    r.w[p + "w_up"] = rnd(g, d.ffn * d.dim, 0.4f);
    r.w[p + "b_up"] = rnd(g, d.ffn, 0.3f);
    r.w[p + "w_down"] = rnd(g, d.dim * d.ffn, 0.4f);
  }
  return r;
}

Builder gpt2_file(const Dims& d, const Weights& w) {
  Builder b;
  b.meta = {{"arch", std::int64_t(1)}, {"vocab", std::int64_t(d.vocab)}, {"dim", std::int64_t(d.dim)},
            {"n_layers", std::int64_t(d.layers)}, {"n_heads", std::int64_t(d.heads)}, {"ffn", std::int64_t(d.ffn)},
            {"max_seq", std::int64_t(d.max_seq)}, {"norm_eps", 1e-5}};
  for (auto& [name, v] : w.w) { std::vector<std::uint64_t> s; tensor_name_shape(name, d, s); b.f32(name, s, v); }
  return b;
}

// Straight from the GPT-2 definition, in double precision.
std::map<std::string, Mat> reference_forward(const Dims& d, const Weights& W, const std::vector<int>& ids) {
  const std::size_t T = ids.size(), D = d.dim, H = d.heads, hd = D / H;
  auto get = [&](const std::string& n) -> const std::vector<float>& { return W.w.at(n); };
  auto linear = [&](const Mat& x, const std::string& wn, const std::string& bn, std::size_t out, std::size_t in) {
    Mat y(x.size(), std::vector<double>(out));
    for (std::size_t t = 0; t < x.size(); ++t)
      for (std::size_t o = 0; o < out; ++o) {
        double s = get(bn)[o];
        for (std::size_t i = 0; i < in; ++i) s += x[t][i] * get(wn)[o * in + i];
        y[t][o] = s;
      }
    return y;
  };
  auto ln = [&](const Mat& x, const std::string& wn, const std::string& bn) {
    Mat y = x;
    for (auto& row : y) {
      double mean = 0, var = 0;
      for (double v : row) mean += v;
      mean /= double(D);
      for (double v : row) var += (v - mean) * (v - mean);
      var /= double(D);
      for (std::size_t i = 0; i < D; ++i) row[i] = (row[i] - mean) / std::sqrt(var + 1e-5) * get(wn)[i] + get(bn)[i];
    }
    return y;
  };
  std::map<std::string, Mat> acts;
  Mat x(T, std::vector<double>(D));
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t i = 0; i < D; ++i) x[t][i] = get("tok_emb")[std::size_t(ids[t]) * D + i] + get("pos_emb")[t * D + i];
  acts["embed"] = x;
  for (std::size_t l = 0; l < d.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Mat h = ln(x, p + "attn_norm", p + "attn_norm_bias");
    Mat q = linear(h, p + "wq", p + "bq", D, D), k = linear(h, p + "wk", p + "bk", D, D), v = linear(h, p + "wv", p + "bv", D, D);
    Mat att(T, std::vector<double>(D, 0.0));
    for (std::size_t hh = 0; hh < H; ++hh)
      for (std::size_t t = 0; t < T; ++t) {
        std::vector<double> sc(t + 1);
        double mx = -1e300, sum = 0;
        for (std::size_t j = 0; j <= t; ++j) {
          double s = 0;
          for (std::size_t i = 0; i < hd; ++i) s += q[t][hh * hd + i] * k[j][hh * hd + i];
          sc[j] = s / std::sqrt(double(hd));
          mx = std::max(mx, sc[j]);
        }
        for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
        for (std::size_t j = 0; j <= t; ++j)
          for (std::size_t i = 0; i < hd; ++i) att[t][hh * hd + i] += sc[j] / sum * v[j][hh * hd + i];
      }
    Mat o = linear(att, p + "wo", p + "bo", D, D);
    for (std::size_t t = 0; t < T; ++t) for (std::size_t i = 0; i < D; ++i) x[t][i] += o[t][i];
    acts["layer" + std::to_string(l) + ".attn_resid"] = x;
    Mat f = linear(ln(x, p + "ffn_norm", p + "ffn_norm_bias"), p + "w_up", p + "b_up", d.ffn, D);
    for (auto& row : f) for (double& u : row) u = 0.5 * u * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (u + 0.044715 * u * u * u)));
    Mat dn = linear(f, p + "w_down", p + "b_down", D, d.ffn);
    for (std::size_t t = 0; t < T; ++t) for (std::size_t i = 0; i < D; ++i) x[t][i] += dn[t][i];
    acts["layer" + std::to_string(l) + ".out"] = x;
  }
  x = ln(x, "final_norm", "final_norm_bias");
  acts["final_norm"] = x;
  Mat logits(T, std::vector<double>(d.vocab));
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t v = 0; v < d.vocab; ++v) {
      double s = 0;
      for (std::size_t i = 0; i < D; ++i) s += x[t][i] * get("tok_emb")[v * D + i];
      logits[t][v] = s;
    }
  acts["logits"] = logits;
  return acts;
}

std::vector<std::int32_t> random_ids(std::size_t n, std::size_t vocab, unsigned seed) {
  std::mt19937 g(seed);
  std::vector<std::int32_t> v(n);
  for (auto& i : v) i = std::int32_t(g() % vocab);
  return v;
}

}  // namespace

TEST_CASE("GPT-2 forward pass matches a double precision implementation, layer by layer") {
  const Dims d = gpt2_dims();
  const Weights w = make_gpt2_weights(d, 21);
  Model m = write_and_load(gpt2_file(d, w), "g1");
  REQUIRE(m.config().arch == ember::Arch::Gpt2);
  for (std::size_t T : {std::size_t(1), std::size_t(2), std::size_t(9), d.max_seq}) {
    INFO("sequence length " << T);
    const auto ids = random_ids(T, d.vocab, unsigned(T));
    auto want = reference_forward(d, w, std::vector<int>(ids.begin(), ids.end()));
    std::size_t seen = 0;
    m.forward(ids, [&](std::string_view name, const ember::Tensor& t) {
      ++seen;
      const Mat& ref = want.at(std::string(name));
      REQUIRE(t.dim(0) == T);
      for (std::size_t r = 0; r < T; ++r)
        for (std::size_t c = 0; c < t.dim(1); ++c) {
          INFO(name << " [" << r << "," << c << "]");
          REQUIRE(std::fabs(double(t.at({r, c})) - ref[r][c]) <= 3e-5 * std::fabs(ref[r][c]) + 3e-5);
        }
    });
    REQUIRE(seen == 2 + 2 * d.layers + 1);
  }
}

TEST_CASE("GPT-2 positions are learned and absolute: the same token at two positions differs") {
  const Dims d = gpt2_dims();
  Model m = write_and_load(gpt2_file(d, make_gpt2_weights(d, 22)), "g2");
  const std::vector<std::int32_t> ids = {5, 5, 5};
  ember::Tensor e;
  m.forward(ids, [&](std::string_view n, const ember::Tensor& t) { if (n == "embed") e = t; });
  double diff = 0;
  for (std::size_t i = 0; i < d.dim; ++i) diff += std::fabs(e.at({0, i}) - e.at({1, i}));
  REQUIRE(diff > 0.1);
}

TEST_CASE("GPT-2 cached decoding, chunked prefill and batching equal the plain pass") {
  const Dims d = gpt2_dims();
  Model m = write_and_load(gpt2_file(d, make_gpt2_weights(d, 23)), "g3");
  const auto ids = random_ids(12, d.vocab, 3);
  const ember::Tensor full = m.forward(ids);
  const auto close = [&](const float* a, const float* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) REQUIRE(std::fabs(a[i] - b[i]) <= 2e-5f * std::fabs(b[i]) + 2e-5f);
  };
  { // one token at a time: position t must use pos_emb[t], not pos_emb[0]
    KVCache c(m.config());
    for (std::size_t t = 0; t < ids.size(); ++t)
      close(m.forward(std::span(ids).subspan(t, 1), c).data(), full.data() + t * d.vocab, d.vocab);
  }
  { // prompt chunk then single tokens
    KVCache c(m.config());
    ember::Tensor a = m.forward(std::span(ids).first(7), c);
    close(a.data(), full.data(), 7 * d.vocab);
    for (std::size_t t = 7; t < ids.size(); ++t)
      close(m.forward(std::span(ids).subspan(t, 1), c).data(), full.data() + t * d.vocab, d.vocab);
  }
  { // two sequences of different length decoded in one batch
    KVCache c1(m.config()), c2(m.config());
    m.forward(std::span(ids).first(5), c1);
    m.forward(std::span(ids).first(9), c2);
    const Model::BatchItem items[] = {{&c1, ids[5]}, {&c2, ids[9]}};
    ember::Tensor b = m.forward_batch(items);
    close(b.data(), full.data() + 5 * d.vocab, d.vocab);
    close(b.data() + d.vocab, full.data() + 9 * d.vocab, d.vocab);
  }
}

TEST_CASE("GPT-2 refuses to go past its learned positions") {
  const Dims d = gpt2_dims();
  Model m = write_and_load(gpt2_file(d, make_gpt2_weights(d, 24)), "g4");
  REQUIRE_THROWS_AS(m.forward(random_ids(d.max_seq + 1, d.vocab, 1)), std::invalid_argument);
}

TEST_CASE("GPT-2 weights quantize to 8 bits with small error, and the byte count includes the biases") {
  const Dims d = gpt2_dims();
  const Weights w = make_gpt2_weights(d, 25);
  Model f = write_and_load(gpt2_file(d, w), "g5f");
  Model q = write_and_load(gpt2_file(d, w), "g5q", ember::QuantOptions{8, 4});
  const auto ids = random_ids(8, d.vocab, 4);
  ember::Tensor a = f.forward(ids), b = q.forward(ids);
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a.data()[i] - b.data()[i])));
  REQUIRE(worst < 0.1);
  std::size_t expect = (d.vocab * d.dim + d.max_seq * d.dim + 2 * d.dim) * 4;  // embeddings, positions, final LayerNorm
  expect += d.layers * (4 * d.dim + 5 * d.dim + d.ffn) * 4;                    // 2 norms (w, b), bq bk bv bo b_down, b_up
  expect += d.layers * (4 * d.dim * d.dim + 2 * d.dim * d.ffn) * 4;
  REQUIRE(f.weight_bytes() == expect);
  REQUIRE(q.weight_bytes() < f.weight_bytes());
}

TEST_CASE("GPT-2 files with a missing or misshapen tensor, or an unknown arch, are rejected") {
  const Dims d = gpt2_dims();
  const Weights w = make_gpt2_weights(d, 26);
  for (const char* gone : {"pos_emb", "final_norm_bias", "layers.1.bq", "layers.0.b_up", "layers.1.ffn_norm_bias", "layers.0.w_up"}) {
    INFO(gone);
    Weights x = w;
    x.w.erase(gone);
    REQUIRE_THROWS_AS(write_and_load(gpt2_file(d, x), "g6"), FormatError);
  }
  { Builder b = gpt2_file(d, w); b.meta[6].second = std::int64_t(8);  // pos_emb has 16 rows, not 8
    REQUIRE_THROWS_AS(write_and_load(b, "g7"), FormatError); }
  {  // wrong length
    Builder b = gpt2_file(d, w);
    for (auto& t : b.tensors) if (t.name == "layers.0.bq") { t.dims = {d.dim - 1}; t.bytes.resize((d.dim - 1) * 4); }
    REQUIRE_THROWS_AS(write_and_load(b, "g8"), FormatError); }
  { Builder b = gpt2_file(d, w); b.meta[0].second = std::int64_t(2);
    REQUIRE_THROWS_AS(write_and_load(b, "g9"), FormatError); }
  {  // dim not divisible by heads
    Builder b = gpt2_file(d, w); b.meta[2].second = std::int64_t(13);
    REQUIRE_THROWS_AS(write_and_load(b, "g10"), FormatError); }
}

TEST_CASE("a GPT-2 file needs no rope_theta, and an odd head size is allowed") {
  Dims d = gpt2_dims();
  d.dim = 9; d.heads = 3;  // head size 3: fine without rotary pairs
  Model m = write_and_load(gpt2_file(d, make_gpt2_weights(d, 27)), "g11");
  REQUIRE(m.forward(random_ids(4, d.vocab, 5)).dim(0) == 4);
}

// Hugging Face's GPT-2 as the oracle: `dir`/`name`.emb and `name`.ref.emb come from reference/gpt2_convert.py.
// Returns false if the files are not there.
static bool check_against_hf(const std::string& dir, const std::string& name) {
  const std::string wf = dir + "/" + name + ".emb", rf = dir + "/" + name + ".ref.emb";
  if (!std::filesystem::exists(wf) || !std::filesystem::exists(rf)) return false;
  Model m = Model::load(wf);
  REQUIRE(m.config().arch == ember::Arch::Gpt2);
  ember::Container ref = ember::Container::open(rf);
  const auto prompt = ref.i32("prompt_ids");
  std::size_t emitted = 0;
  double worst = 0;
  m.forward(prompt, [&](std::string_view act, const ember::Tensor& t) {
    ++emitted;
    ember::Tensor want = ref.f32("act." + std::string(act));
    REQUIRE(t.size() == want.size());
    for (std::size_t i = 0; i < t.size(); ++i) {
      const double err = std::fabs(double(t.data()[i]) - double(want.data()[i])), tol = 2e-4 * std::fabs(double(want.data()[i])) + 2e-5;
      INFO("activation " << act << " element " << i);
      REQUIRE(err <= tol);
      worst = std::max(worst, err / tol);
    }
  });
  std::size_t ref_acts = 0;
  for (auto& n : ref.tensor_names()) ref_acts += n.rfind("act.", 0) == 0;
  REQUIRE(emitted == ref_acts);
  INFO("worst error as a fraction of tolerance: " << worst);
  const auto greedy = ref.i32("greedy_ids");
  REQUIRE(greedy.size() > prompt.size());
  for (std::size_t n = prompt.size(); n < greedy.size(); ++n) {
    ember::Tensor l = m.forward(greedy.first(n));
    const float* last = l.data() + (n - 1) * m.config().vocab;
    REQUIRE(std::max_element(last, last + m.config().vocab) - last == greedy[n]);
  }
  return true;
}

TEST_CASE("GPT-2 with random weights matches Hugging Face activations and greedy continuation") {
  const char* dir = std::getenv("EMBER_REFERENCE_DIR");
  if (!check_against_hf(dir ? dir : "build/reference", "gpt2_tiny")) {
    if (std::getenv("EMBER_REQUIRE_REFERENCE")) FAIL("missing build/reference/gpt2_tiny.emb");
    WARN("skipping: run python -m reference.gpt2_convert --random-test-model --out build/reference");
  }
}

// The published 124M weights cannot be downloaded in the build environment, so this check is the owner's to run:
//   python -m reference.gpt2_convert --model gpt2 --out build/gpt2 && EMBER_GPT2_DIR=build/gpt2 ./build/ember_tests "*published*"
TEST_CASE("GPT-2 published weights match Hugging Face (only when EMBER_GPT2_DIR is set)") {
  const char* dir = std::getenv("EMBER_GPT2_DIR");
  if (!dir) { WARN("skipping: EMBER_GPT2_DIR is not set"); return; }
  REQUIRE(check_against_hf(dir, "gpt2"));
}
