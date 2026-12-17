#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "ember/generate.hpp"
#include "ember/tokenizer.hpp"
#include "random_model.hpp"

using ember::KVCache;
using ember::Model;

namespace {
Model small_model(unsigned seed = 5) { return write_and_load(make_file(Dims{}, make_weights(Dims{}, seed)), "gen" + std::to_string(seed)); }

std::vector<std::int32_t> random_ids(std::size_t n, std::size_t vocab, unsigned seed) {
  std::mt19937 g(seed);
  std::vector<std::int32_t> v(n);
  for (auto& x : v) x = std::int32_t(g() % vocab);
  return v;
}
}  // namespace

TEST_CASE("cached logits equal uncached logits however the sequence is split") {
  const Model m = small_model();
  const auto ids = random_ids(16, m.config().vocab, 1);
  const auto full = m.forward(ids);
  const std::size_t V = m.config().vocab;
  for (std::vector<std::size_t> split : {std::vector<std::size_t>{16}, {1, 15}, {15, 1}, {5, 5, 6}, std::vector<std::size_t>(16, 1)}) {
    KVCache cache(m.config());
    std::size_t at = 0;
    for (auto n : split) {
      const auto part = m.forward(std::span<const std::int32_t>(ids).subspan(at, n), cache);
      REQUIRE(part.dim(0) == n);
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < V; ++c) {
          const double want = full.data()[(at + r) * V + c], got = part.data()[r * V + c];
          INFO("split starting at " << at << " row " << r << " col " << c);
          REQUIRE(std::fabs(got - want) <= 1e-5 + 1e-4 * std::fabs(want));
        }
      at += n;
      REQUIRE(cache.length() == at);
    }
  }
}

TEST_CASE("greedy generation with the cache equals recomputing the whole sequence each step") {
  for (unsigned seed : {5u, 6u, 7u}) {
    const Model m = small_model(seed);
    const auto prompt = random_ids(4, m.config().vocab, seed);
    ember::Sampler greedy({});
    const auto fast = ember::generate(m, prompt, 10, greedy);
    REQUIRE(fast.size() == 10);
    std::vector<std::int32_t> seq(prompt.begin(), prompt.end());
    for (std::size_t i = 0; i < 10; ++i) {
      const auto l = m.forward(seq);
      const float* last = l.data() + (seq.size() - 1) * m.config().vocab;
      seq.push_back(ember::argmax({last, m.config().vocab}));
    }
    REQUIRE(std::vector<std::int32_t>(seq.begin() + 4, seq.end()) == fast);
  }
}

TEST_CASE("sampled generation is the same with the cache as without, for the same seed") {
  const Model m = small_model();
  const auto prompt = random_ids(3, m.config().vocab, 2);
  const ember::SamplerConfig cfg{0.9f, 0.9f, 11};
  ember::Sampler s1(cfg), s2(cfg);
  const auto fast = ember::generate(m, prompt, 12, s1);
  std::vector<std::int32_t> seq(prompt.begin(), prompt.end());
  for (std::size_t i = 0; i < 12; ++i) {
    const auto l = m.forward(seq);
    seq.push_back(s2.sample({l.data() + (seq.size() - 1) * m.config().vocab, m.config().vocab}));
  }
  REQUIRE(std::vector<std::int32_t>(seq.begin() + 3, seq.end()) == fast);
}

TEST_CASE("generation stops at the context limit, on request, and at max_new") {
  const Model m = small_model();  // max_seq 16
  ember::Sampler greedy({});
  const auto prompt = random_ids(10, m.config().vocab, 3);
  CHECK(ember::generate(m, prompt, 100, greedy).size() == 7);  // the prompt gives 1 token, then positions 10..15 are fed and give 6 more
  CHECK(ember::generate(m, prompt, 0, greedy).empty());
  CHECK(ember::generate(m, prompt, 3, greedy).size() == 3);
  std::size_t calls = 0;
  const auto r = ember::generate(m, prompt, 5, greedy, [&](std::int32_t) { return ++calls < 2; });
  CHECK(r.size() == 2);
  const auto full = random_ids(16, m.config().vocab, 4);
  CHECK(ember::generate(m, full, 5, greedy).size() == 1);  // a full prompt still yields one token
}

TEST_CASE("generate and the cache reject bad input and leave the cache unchanged on failure") {
  const Model m = small_model();
  ember::Sampler greedy({});
  CHECK_THROWS_AS(ember::generate(m, {}, 3, greedy), std::invalid_argument);
  CHECK_THROWS_AS(ember::generate(m, random_ids(17, m.config().vocab, 1), 3, greedy), std::invalid_argument);
  const std::int32_t bad[] = {1, 99};
  CHECK_THROWS_AS(ember::generate(m, bad, 3, greedy), std::invalid_argument);
  CHECK_THROWS_AS(ember::generate(m, bad, 0, greedy), std::invalid_argument);

  KVCache cache(m.config(), 4);
  const std::int32_t a[] = {1, 2, 3};
  m.forward(a, cache);
  REQUIRE(cache.length() == 3);
  const std::int32_t two[] = {4, 5};
  CHECK_THROWS_AS(m.forward(two, cache), std::invalid_argument);  // 3 + 2 > capacity 4
  const std::int32_t badtok[] = {-1};
  CHECK_THROWS_AS(m.forward(badtok, cache), std::invalid_argument);
  CHECK_THROWS_AS(m.forward(std::span<const std::int32_t>{}, cache), std::invalid_argument);
  CHECK(cache.length() == 3);
  const std::int32_t one[] = {4};
  CHECK_NOTHROW(m.forward(one, cache));
  CHECK_THROWS_AS(ember::generate(m, a, 2, greedy, nullptr, &cache), std::invalid_argument);  // cache not empty
  CHECK_THROWS_AS(cache.truncate(5), std::invalid_argument);
  CHECK_THROWS_AS(KVCache(m.config(), 17), std::invalid_argument);

  Dims other; other.dim = 12; other.heads = 3; other.ffn = 8;
  const Model m2 = write_and_load(make_file(other, make_weights(other, 1)), "other");
  KVCache wrong(m2.config());
  CHECK_THROWS_AS(m.forward(a, wrong), std::invalid_argument);
}

TEST_CASE("truncating the cache rewinds to an earlier state exactly") {
  const Model m = small_model();
  const auto ids = random_ids(12, m.config().vocab, 8);
  KVCache cache(m.config());
  m.forward(std::span<const std::int32_t>(ids).first(8), cache);
  cache.truncate(5);  // forget positions 5..7
  const auto again = m.forward(std::span<const std::int32_t>(ids).subspan(5, 7), cache);
  const auto full = m.forward(ids);
  const std::size_t V = m.config().vocab;
  for (std::size_t r = 0; r < 7; ++r)
    for (std::size_t c = 0; c < V; ++c)
      REQUIRE(std::fabs(again.data()[r * V + c] - full.data()[(5 + r) * V + c]) <= 1e-5 + 1e-4 * std::fabs(full.data()[(5 + r) * V + c]));
  cache.clear();
  CHECK(cache.length() == 0);
}

TEST_CASE("cached greedy generation reproduces the PyTorch continuation, and the tokenizer reproduces its test vectors") {
  const char* dir = std::getenv("EMBER_REFERENCE_DIR");
  if (!dir) dir = "build/reference";
  const std::string d = dir;
  if (!std::filesystem::exists(d + "/tiny.emb") || !std::filesystem::exists(d + "/tokenizer.bin")) {
    if (std::getenv("EMBER_REQUIRE_REFERENCE")) FAIL("missing reference files in " << d);
    WARN("skipping: reference models not found in " << d << " (run python -m reference.build)");
    return;
  }
  const auto tok = ember::Tokenizer::load(d + "/tokenizer.bin");
  for (const char* name : {"tiny", "small"}) {
    INFO(name);
    const Model m = Model::load(d + "/" + name + ".emb");
    REQUIRE(tok.vocab_size() == m.config().vocab);
    const ember::Container ref = ember::Container::open(d + "/" + name + ".ref.emb");
    for (std::int64_t i = 0; i < ref.meta_int("n_tok_cases"); ++i) {
      const auto text = ref.u8("tok." + std::to_string(i) + ".text");
      const auto want = ref.i32("tok." + std::to_string(i) + ".ids");
      REQUIRE(tok.encode({reinterpret_cast<const char*>(text.data()), text.size()}) == std::vector<std::int32_t>(want.begin(), want.end()));
    }
    const auto prompt = ref.i32("prompt_ids");
    const auto greedy = ref.i32("greedy_ids");
    ember::Sampler s({});
    const auto got = ember::generate(m, prompt, greedy.size() - prompt.size(), s);
    REQUIRE(got == std::vector<std::int32_t>(greedy.begin() + std::ptrdiff_t(prompt.size()), greedy.end()));
  }
}

TEST_CASE("a cache smaller than max_seq gives the same logits and bounds generation") {
  const Model m = small_model();
  const auto ids = random_ids(7, m.config().vocab, 9);
  const auto full = m.forward(ids);
  KVCache cache(m.config(), 7);
  const std::size_t V = m.config().vocab;
  for (std::size_t i = 0; i < 7; ++i) {
    const auto l = m.forward(std::span<const std::int32_t>(ids).subspan(i, 1), cache);
    for (std::size_t c = 0; c < V; ++c) REQUIRE(std::fabs(l.data()[c] - full.data()[i * V + c]) <= 1e-5 + 1e-4 * std::fabs(full.data()[i * V + c]));
  }
  ember::Sampler greedy({});
  KVCache small(m.config(), 8);
  CHECK(ember::generate(m, std::span<const std::int32_t>(ids).first(5), 100, greedy, nullptr, &small).size() == 4);  // 1 + positions 5..7
}
