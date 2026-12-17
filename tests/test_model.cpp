#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <random>
#include <string>

#include "container_builder.hpp"
#include "ember/kernels.hpp"
#include "ember/model.hpp"

using ember::Container;
using ember::FormatError;
using ember::Model;

namespace {

struct Dims { std::size_t vocab = 11, dim = 8, layers = 2, heads = 2, ffn = 12, max_seq = 16; };

std::vector<float> rnd(std::mt19937& g, std::size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

struct Weights { std::map<std::string, std::vector<float>> w; };

Weights make_weights(const Dims& d, unsigned seed) {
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

std::vector<std::uint64_t> shape_of(const std::string& name, const Dims& d) {
  auto ends = [&](const char* s) { return name.size() >= std::string(s).size() && name.rfind(s) == name.size() - std::string(s).size(); };
  if (name == "tok_emb") return {d.vocab, d.dim};
  if (ends("norm")) return {d.dim};
  if (ends("w_gate") || ends("w_up")) return {d.ffn, d.dim};
  if (ends("w_down")) return {d.dim, d.ffn};
  return {d.dim, d.dim};
}

Builder make_file(const Dims& d, const Weights& w) {
  Builder b;
  b.meta = {{"vocab", std::int64_t(d.vocab)}, {"dim", std::int64_t(d.dim)}, {"n_layers", std::int64_t(d.layers)},
            {"n_heads", std::int64_t(d.heads)}, {"ffn", std::int64_t(d.ffn)}, {"max_seq", std::int64_t(d.max_seq)},
            {"rope_theta", 10000.0}, {"norm_eps", 1e-5}};
  for (auto& [name, v] : w.w) b.f32(name, shape_of(name, d), v);
  return b;
}

using Mat = std::vector<std::vector<double>>;

// Straight-from-the-formulas forward pass in double precision: no kernels, no tricks.
std::map<std::string, Mat> reference_forward(const Dims& d, const Weights& W, const std::vector<int>& ids) {
  const std::size_t T = ids.size(), D = d.dim, hd = D / d.heads;
  auto get = [&](const std::string& n, std::size_t i) { return static_cast<double>(W.w.at(n)[i]); };
  auto linear = [&](const Mat& x, const std::string& n, std::size_t out, std::size_t in) {
    Mat y(x.size(), std::vector<double>(out));
    for (std::size_t t = 0; t < x.size(); ++t)
      for (std::size_t o = 0; o < out; ++o) {
        double s = 0;
        for (std::size_t i = 0; i < in; ++i) s += x[t][i] * get(n, o * in + i);
        y[t][o] = s;
      }
    return y;
  };
  auto rms = [&](const Mat& x, const std::string& n) {
    Mat y = x;
    for (auto& row : y) {
      double ss = 0;
      for (double v : row) ss += v * v;
      const double sc = 1.0 / std::sqrt(ss / double(D) + 1e-5);
      for (std::size_t i = 0; i < D; ++i) row[i] = row[i] * sc * get(n, i);
    }
    return y;
  };
  std::map<std::string, Mat> acts;
  Mat x(T, std::vector<double>(D));
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t i = 0; i < D; ++i) x[t][i] = get("tok_emb", std::size_t(ids[t]) * D + i);
  acts["embed"] = x;
  for (std::size_t l = 0; l < d.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Mat h = rms(x, p + "attn_norm");
    Mat q = linear(h, p + "wq", D, D), k = linear(h, p + "wk", D, D), v = linear(h, p + "wv", D, D);
    auto rope = [&](Mat& m) {
      for (std::size_t t = 0; t < T; ++t)
        for (std::size_t hh = 0; hh < d.heads; ++hh)
          for (std::size_t i = 0; i < hd / 2; ++i) {
            const double a = double(t) * std::pow(10000.0, -2.0 * double(i) / double(hd));
            double& x1 = m[t][hh * hd + 2 * i];
            double& x2 = m[t][hh * hd + 2 * i + 1];
            const double r1 = x1 * std::cos(a) - x2 * std::sin(a), r2 = x1 * std::sin(a) + x2 * std::cos(a);
            x1 = r1;
            x2 = r2;
          }
    };
    rope(q);
    rope(k);
    Mat att(T, std::vector<double>(D, 0.0));
    for (std::size_t hh = 0; hh < d.heads; ++hh)
      for (std::size_t t = 0; t < T; ++t) {
        std::vector<double> s(t + 1);
        double mx = -1e300;
        for (std::size_t j = 0; j <= t; ++j) {
          double dot = 0;
          for (std::size_t i = 0; i < hd; ++i) dot += q[t][hh * hd + i] * k[j][hh * hd + i];
          s[j] = dot / std::sqrt(double(hd));
          mx = std::max(mx, s[j]);
        }
        double z = 0;
        for (auto& e : s) { e = std::exp(e - mx); z += e; }
        for (std::size_t j = 0; j <= t; ++j)
          for (std::size_t i = 0; i < hd; ++i) att[t][hh * hd + i] += s[j] / z * v[j][hh * hd + i];
      }
    Mat o = linear(att, p + "wo", D, D);
    for (std::size_t t = 0; t < T; ++t) for (std::size_t i = 0; i < D; ++i) x[t][i] += o[t][i];
    acts["layer" + std::to_string(l) + ".attn_resid"] = x;
    h = rms(x, p + "ffn_norm");
    Mat g = linear(h, p + "w_gate", d.ffn, D), u = linear(h, p + "w_up", d.ffn, D);
    for (std::size_t t = 0; t < T; ++t) for (std::size_t i = 0; i < d.ffn; ++i) g[t][i] = g[t][i] / (1 + std::exp(-g[t][i])) * u[t][i];
    Mat dn = linear(g, p + "w_down", D, d.ffn);
    for (std::size_t t = 0; t < T; ++t) for (std::size_t i = 0; i < D; ++i) x[t][i] += dn[t][i];
    acts["layer" + std::to_string(l) + ".out"] = x;
  }
  x = rms(x, "final_norm");
  acts["final_norm"] = x;
  Mat logits(T, std::vector<double>(d.vocab));
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t vtok = 0; vtok < d.vocab; ++vtok) {
      double s = 0;
      for (std::size_t i = 0; i < D; ++i) s += x[t][i] * get("tok_emb", vtok * D + i);
      logits[t][vtok] = s;
    }
  acts["logits"] = logits;
  return acts;
}

// Owns the bytes so the Container stays valid; Model::from_container takes a Container by value,
// so tests go through a file on disk, which is also what production does.
Model write_and_load(const Builder& b, const std::string& tag) {
  const auto path = (std::filesystem::temp_directory_path() / ("ember_test_model_" + tag + ".emb")).string();
  auto bytes = b.build();
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
  }
  struct Cleanup { std::string p; ~Cleanup() { std::filesystem::remove(p); } } cleanup{path};
  return Model::load(path);  // the mapping outlives the unlinked file
}

}  // namespace

TEST_CASE("forward pass matches an independent double precision implementation, layer by layer") {
  Dims d;
  Weights w = make_weights(d, 5);
  Model m = write_and_load(make_file(d, w), "ref");
  for (std::size_t T : {std::size_t(1), std::size_t(2), std::size_t(7), d.max_seq}) {
    INFO("sequence length " << T);
    std::vector<int> ids(T);
    std::mt19937 g(static_cast<unsigned>(T));
    for (auto& i : ids) i = int(g() % d.vocab);
    auto want = reference_forward(d, w, ids);
    std::vector<std::int32_t> in(ids.begin(), ids.end());
    std::size_t seen = 0;
    ember::Tensor logits = m.forward(in, [&](std::string_view name, const ember::Tensor& t) {
      ++seen;
      const Mat& ref = want.at(std::string(name));
      REQUIRE(t.rank() == 2);
      REQUIRE(t.dim(0) == T);
      REQUIRE(t.dim(1) == ref[0].size());
      for (std::size_t r = 0; r < T; ++r)
        for (std::size_t c = 0; c < t.dim(1); ++c) {
          INFO(name << " [" << r << "," << c << "]");
          REQUIRE(std::fabs(double(t.at({r, c})) - ref[r][c]) <= 2e-5 * std::fabs(ref[r][c]) + 2e-5);
        }
    });
    REQUIRE(seen == 2 + 2 * d.layers + 1);
    REQUIRE(logits.dim(0) == T);
    REQUIRE(logits.dim(1) == d.vocab);
  }
}

TEST_CASE("scalar and AVX2 kernels give the same forward pass") {
  Dims d;
  Model m = write_and_load(make_file(d, make_weights(d, 6)), "iso");
  std::vector<std::int32_t> ids = {1, 5, 2, 9, 0, 3, 3, 10};
  ember::Tensor a = m.forward(ids);
  ember::kernels::force_scalar(true);
  ember::Tensor b = m.forward(ids);
  ember::kernels::force_scalar(false);
  for (std::size_t i = 0; i < a.size(); ++i) REQUIRE(std::fabs(a.data()[i] - b.data()[i]) < 1e-4f);
}

TEST_CASE("causality: changing a later token never changes earlier outputs") {
  Dims d;
  Model m = write_and_load(make_file(d, make_weights(d, 7)), "causal");
  std::vector<std::int32_t> a = {3, 1, 4, 1, 5, 9}, b = a;
  b[4] = 2;
  ember::Tensor la = m.forward(a), lb = m.forward(b);
  for (std::size_t t = 0; t < 4; ++t)
    for (std::size_t v = 0; v < d.vocab; ++v) REQUIRE(la.at({t, v}) == lb.at({t, v}));  // exactly equal
  bool differs = false;
  for (std::size_t v = 0; v < d.vocab; ++v) differs |= la.at({4, v}) != lb.at({4, v});
  REQUIRE(differs);
}

TEST_CASE("forward rejects bad input") {
  Dims d;
  Model m = write_and_load(make_file(d, make_weights(d, 8)), "bad");
  REQUIRE_THROWS_AS(m.forward({}), std::invalid_argument);
  std::vector<std::int32_t> too_long(d.max_seq + 1, 0), negative = {0, -1}, big = {int(d.vocab)};
  REQUIRE_THROWS_AS(m.forward(too_long), std::invalid_argument);
  REQUIRE_THROWS_AS(m.forward(negative), std::invalid_argument);
  REQUIRE_THROWS_AS(m.forward(big), std::invalid_argument);
}

TEST_CASE("loading rejects inconsistent or incomplete model files") {
  Dims d;
  Weights w = make_weights(d, 9);
  { auto b = make_file(d, w); b.tensors.erase(b.tensors.begin()); REQUIRE_THROWS_AS(write_and_load(b, "x1"), FormatError); }
  { auto w2 = w; w2.w["layers.1.wq"].resize(d.dim * d.dim - 1);
    auto b = make_file(d, w2);
    for (auto& t : b.tensors) if (t.name == "layers.1.wq") t.dims.assign(1, d.dim * d.dim - 1);  // a flat tensor of the wrong size
    REQUIRE_THROWS_AS(write_and_load(b, "x2"), FormatError); }
  { auto b = make_file(d, w); b.meta[1].second = std::int64_t(7); /* dim 7 not divisible by heads */
    REQUIRE_THROWS_AS(write_and_load(b, "x3"), FormatError); }
  { auto b = make_file(d, w); b.meta[3].second = std::int64_t(0); REQUIRE_THROWS_AS(write_and_load(b, "x4"), FormatError); }
  { auto b = make_file(d, w); b.meta[5].second = std::int64_t(1 << 24); REQUIRE_THROWS_AS(write_and_load(b, "x7"), FormatError); }  // huge max_seq
  { auto b = make_file(d, w); b.meta[6].second = 0.5; REQUIRE_THROWS_AS(write_and_load(b, "x8"), FormatError); }  // rope_theta
  { auto b = make_file(d, w); b.meta.pop_back(); REQUIRE_THROWS_AS(write_and_load(b, "x5"), FormatError); }
  { auto b = make_file(d, w); b.meta[1].second = std::int64_t(10); /* dim 10, heads 2 -> shapes disagree */
    REQUIRE_THROWS_AS(write_and_load(b, "x6"), FormatError); }
}

// The PyTorch reference: only when `python -m reference.build` has been run. CI sets
// EMBER_REQUIRE_REFERENCE=1 so a missing file fails instead of skipping.
TEST_CASE("forward pass matches the PyTorch activations and greedy continuation") {
  const char* dir = std::getenv("EMBER_REFERENCE_DIR");
  if (!dir) dir = "build/reference";
  for (const char* name : {"tiny", "small"}) {
    const std::string wf = std::string(dir) + "/" + name + ".emb", rf = std::string(dir) + "/" + name + ".ref.emb";
    if (!std::filesystem::exists(wf) || !std::filesystem::exists(rf)) {
      if (std::getenv("EMBER_REQUIRE_REFERENCE")) FAIL("missing reference file " << wf);
      WARN("skipping " << name << ": " << wf << " not found (run python -m reference.build)");
      continue;
    }
    INFO(name);
    Model m = Model::load(wf);
    Container ref = Container::open(rf);
    auto prompt = ref.i32("prompt_ids");
    double worst = 0;
    std::size_t emitted = 0;
    ember::Tensor logits = m.forward(prompt, [&](std::string_view act, const ember::Tensor& t) {
      ++emitted;
      ember::Tensor want = ref.f32("act." + std::string(act));
      REQUIRE(t.size() == want.size());
      for (std::size_t i = 0; i < t.size(); ++i) {
        const double err = std::fabs(double(t.data()[i]) - double(want.data()[i]));
        const double tol = 2e-4 * std::fabs(double(want.data()[i])) + 2e-5;
        INFO("activation " << act << " element " << i);
        REQUIRE(err <= tol);
        worst = std::max(worst, err / tol);
      }
    });
    std::size_t ref_acts = 0;
    for (auto& n : ref.tensor_names()) ref_acts += n.rfind("act.", 0) == 0;
    REQUIRE(emitted == ref_acts);  // every reference activation was compared
    INFO("worst error as a fraction of tolerance: " << worst);
    // greedy: every step of the reference continuation is the argmax of our logits
    auto greedy = ref.i32("greedy_ids");
    REQUIRE(greedy.size() > prompt.size());
    for (std::size_t n = prompt.size(); n < greedy.size(); ++n) {
      ember::Tensor l = m.forward(greedy.first(n));
      const float* last = l.data() + (n - 1) * m.config().vocab;
      REQUIRE(std::max_element(last, last + m.config().vocab) - last == greedy[n]);
    }
  }
}
