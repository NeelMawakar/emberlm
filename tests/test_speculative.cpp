#include <catch2/catch_test_macros.hpp>
#include <random>

#include "ember/generate.hpp"
#include "ember/speculative.hpp"
#include "random_model.hpp"

using ember::Model;

namespace {
Dims dims(std::size_t max_seq = 48) {
  Dims d;
  d.max_seq = max_seq;
  d.vocab = 13;
  return d;
}
Model make(unsigned seed, Dims d, ember::QuantOptions q = {}, const std::string& tag = "spec") {
  return write_and_load(make_file(d, make_weights(d, seed)), tag + std::to_string(seed) + "_" + std::to_string(q.bits) + "_" + std::to_string(d.max_seq), q);
}
std::vector<std::int32_t> ids(std::size_t n, std::size_t vocab, unsigned seed) {
  std::mt19937 g(seed);
  std::vector<std::int32_t> v(n);
  for (auto& x : v) x = std::int32_t(g() % vocab);
  return v;
}
std::vector<std::int32_t> plain(const Model& m, const std::vector<std::int32_t>& prompt, std::size_t n) {
  ember::Sampler greedy({});
  return ember::generate(m, prompt, n, greedy);
}
}  // namespace

TEST_CASE("speculative greedy output equals plain greedy output, for any draft and any k") {
  const Model target = make(1, dims());
  struct Draft { const char* name; Model m; };
  std::vector<Draft> drafts;
  drafts.push_back({"unrelated random model", make(2, dims())});
  drafts.push_back({"the target itself", make(1, dims(), {}, "same")});
  drafts.push_back({"4-bit copy of the target", make(1, dims(), {4, 4}, "q")});
  Dims small = dims();
  small.dim = 4; small.layers = 1; small.heads = 1; small.ffn = 6;
  drafts.push_back({"smaller model", make(3, small)});
  for (auto& d : drafts)
    for (unsigned p = 0; p < 4; ++p) {
      const auto prompt = ids(1 + p * 3, 13, 40 + p);
      const auto want = plain(target, prompt, 30);
      for (std::size_t k : {0u, 1u, 2u, 3u, 5u, 8u, 20u}) {
        INFO(d.name << ", prompt " << p << ", k " << k);
        ember::SpecStats st;
        const auto got = ember::generate_speculative(target, d.m, prompt, 30, k, &st);
        REQUIRE(got == want);
        REQUIRE(st.accepted <= st.proposed);
        REQUIRE(st.rounds >= 1);
      }
    }
}

TEST_CASE("a draft identical to the target is always accepted, and fewer target passes are needed") {
  const Model target = make(1, dims()), same = make(1, dims(), {}, "same");
  const auto prompt = ids(3, 13, 9);
  ember::SpecStats st;
  const auto got = ember::generate_speculative(target, same, prompt, 25, 4, &st);
  REQUIRE(got == plain(target, prompt, 25));
  REQUIRE(st.accepted == st.proposed);
  REQUIRE(st.acceptance_rate() == 1.0);
  // 1 token from the prompt pass, then up to 5 per round: 24 more tokens need 5 rounds
  REQUIRE(st.rounds == 5);
  // prompt (3) + four rounds of 1 + 4 positions + a last round that needs only 4 more tokens (3 guesses + 1)
  REQUIRE(st.target_positions == 3 + 4 * 5 + 4);
}

TEST_CASE("a draft that is always wrong still makes progress, one token per round") {
  // With k = 6 and a random unrelated draft over a 13-token vocabulary, rejections happen constantly;
  // statistics must stay consistent: tokens out = 1 + accepted + rounds (each round adds its guesses plus one).
  const Model target = make(1, dims()), draft = make(7, dims());
  const auto prompt = ids(2, 13, 3);
  ember::SpecStats st;
  const auto got = ember::generate_speculative(target, draft, prompt, 20, 6, &st);
  REQUIRE(got.size() == 20);
  REQUIRE(1 + st.accepted + st.rounds >= got.size());  // the last round may be cut off by max_new
  REQUIRE(st.accepted < st.proposed);
}

TEST_CASE("speculative decoding stops like generate: max_new, callback, and the context limit") {
  const Model target = make(1, dims(16)), draft = make(2, dims(16));
  const auto prompt = ids(4, 13, 5);
  for (std::size_t k : {0u, 1u, 3u, 7u}) {
    INFO("k " << k);
    // context limit: a 16-token context holds the prompt plus 12 tokens, plus the last one emitted unprocessed
    REQUIRE(ember::generate_speculative(target, draft, prompt, 100, k) == plain(target, prompt, 100));
    REQUIRE(ember::generate_speculative(target, draft, prompt, 1, k) == plain(target, prompt, 1));
    REQUIRE(ember::generate_speculative(target, draft, prompt, 0, k).empty());
    const auto want = plain(target, prompt, 7);
    REQUIRE(ember::generate_speculative(target, draft, prompt, 7, k) == want);
    std::size_t seen = 0;
    const auto cut = ember::generate_speculative(target, draft, prompt, 12, k, nullptr, [&](std::int32_t t) {
      REQUIRE(t == want[seen]);
      return ++seen < 5;
    });
    REQUIRE(cut.size() == 5);
    REQUIRE(std::vector<std::int32_t>(want.begin(), want.begin() + 5) == cut);
  }
  const std::vector<std::int32_t> full = ids(16, 13, 6);  // prompt that fills the whole context
  REQUIRE(ember::generate_speculative(target, draft, full, 5, 3) == plain(target, full, 5));
}

TEST_CASE("the shorter context of the two models limits the run") {
  const Model target = make(1, dims(32)), draft = make(2, dims(12));
  const auto prompt = ids(3, 13, 1);
  const auto got = ember::generate_speculative(target, draft, prompt, 100, 4);
  const Model short_target = make(1, dims(12), {}, "short");
  REQUIRE(got.size() == plain(short_target, prompt, 100).size());
  REQUIRE_THROWS_AS(ember::generate_speculative(target, draft, ids(13, 13, 1), 5, 2), std::invalid_argument);
}

TEST_CASE("speculative decoding rejects bad arguments") {
  const Model target = make(1, dims());
  Dims other = dims();
  other.vocab = 14;
  const Model odd = make(1, other);
  const Model draft = make(2, dims());
  REQUIRE_THROWS_AS(ember::generate_speculative(target, odd, ids(2, 13, 1), 5, 2), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::generate_speculative(target, draft, {}, 5, 2), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::generate_speculative(target, draft, std::vector<std::int32_t>{99}, 5, 2), std::invalid_argument);
  REQUIRE_THROWS_AS(ember::generate_speculative(target, draft, std::vector<std::int32_t>{-1}, 5, 2), std::invalid_argument);
}
