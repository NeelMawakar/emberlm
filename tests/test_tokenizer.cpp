#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <string>

#include "ember/container.hpp"
#include "ember/tokenizer.hpp"

using ember::Container;
using ember::FormatError;
using ember::Tokenizer;

namespace {

// The obvious O(n^2) encoder written from the description in docs/FORMAT.md: rescan the piece after
// every merge and apply the lowest-ranked pair, leftmost first. The real encoder must agree with it.
std::vector<std::int32_t> naive_encode_piece(const std::vector<Tokenizer::Merge>& merges, std::string_view piece) {
  std::map<Tokenizer::Merge, std::uint32_t> rank;
  for (std::size_t i = 0; i < merges.size(); ++i) rank[merges[i]] = static_cast<std::uint32_t>(i);
  std::vector<std::uint32_t> ids;
  for (unsigned char c : piece) ids.push_back(c);
  while (ids.size() > 1) {
    std::size_t best = ids.size();
    std::uint32_t best_rank = 0xFFFFFFFFu;
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
      auto it = rank.find({ids[i], ids[i + 1]});
      if (it != rank.end() && it->second < best_rank) { best_rank = it->second; best = i; }
    }
    if (best == ids.size()) break;
    ids[best] = 256 + best_rank;
    ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best) + 1);
  }
  return {ids.begin(), ids.end()};
}

std::vector<Tokenizer::Merge> random_merges(std::mt19937& g, std::size_t n, std::uint32_t alphabet) {
  std::vector<Tokenizer::Merge> m;
  std::set<Tokenizer::Merge> seen;
  while (m.size() < n) {
    const auto lim = static_cast<std::uint32_t>(256 + m.size());
    // favour small ids so merges actually fire on short alphabets
    const auto pick = [&] { return g() % 3 == 0 ? static_cast<std::uint32_t>(g() % lim) : static_cast<std::uint32_t>('a' + g() % alphabet); };
    const std::uint32_t a = pick(), b = pick();
    if (seen.insert({a, b}).second) m.push_back({a, b});
  }
  return m;
}

}  // namespace

TEST_CASE("tokenizer agrees with reference/bpe.py on the golden cases") {
  auto tok = Tokenizer::load("tests/data/tok_golden.bin");
  Container gold = Container::open("tests/data/tok_golden.emb");
  const auto n = static_cast<std::size_t>(gold.meta_int("n_cases"));
  REQUIRE(n >= 10);
  for (std::size_t i = 0; i < n; ++i) {
    const auto text = gold.u8("tok." + std::to_string(i) + ".text");
    const auto want = gold.i32("tok." + std::to_string(i) + ".ids");
    const std::string s(reinterpret_cast<const char*>(text.data()), text.size());
    INFO("case " << i);
    const auto got = tok.encode(s);
    REQUIRE(std::vector<std::int32_t>(want.begin(), want.end()) == got);
    REQUIRE(tok.decode(got) == s);
  }
}

TEST_CASE("heap encoder equals the naive rescan on random merge tables and random text") {
  std::mt19937 g(7);
  for (int round = 0; round < 30; ++round) {
    const auto merges = random_merges(g, 40 + g() % 200, 4);
    const auto tok = Tokenizer::from_merges(merges);
    for (int t = 0; t < 40; ++t) {
      std::string piece;  // a single piece: letters only
      for (std::size_t i = 0, len = 1 + g() % 60; i < len; ++i) piece += static_cast<char>('a' + g() % 4);
      REQUIRE(tok.encode(piece) == naive_encode_piece(merges, piece));
      REQUIRE(tok.decode(tok.encode(piece)) == piece);
    }
  }
}

TEST_CASE("round trip on arbitrary bytes, including invalid UTF-8") {
  auto tok = Tokenizer::load("tests/data/tok_golden.bin");
  std::mt19937 g(3);
  for (int t = 0; t < 200; ++t) {
    std::string s;
    for (std::size_t i = 0, len = g() % 80; i < len; ++i) s += static_cast<char>(g() % 256);
    REQUIRE(tok.decode(tok.encode(s)) == s);
  }
}

TEST_CASE("merges never cross a piece boundary") {
  // merge 0 = "a"+"b", merge 1 = "b"+" "? is not allowed to apply across the space piece boundary
  const auto tok = Tokenizer::from_merges({{'a', 'b'}, {'b', ' '}, {' ', 'a'}});
  CHECK(tok.encode("ab") == std::vector<std::int32_t>{256});
  // "b a": pieces "b", " a" -> " a" merges (rank 2) but "b"+" " must not
  CHECK(tok.encode("b a") == std::vector<std::int32_t>{'b', 258});
  // punctuation and letters are different classes, so "a." stays two tokens even with a merge for it
  CHECK(Tokenizer::from_merges({{'a', '.'}}).encode("a.") == std::vector<std::int32_t>{'a', '.'});
  // a lone whitespace byte is its own piece; a space before whitespace does not join it
  CHECK(Tokenizer::from_merges({{' ', '\n'}}).encode(" \n") == std::vector<std::int32_t>{' ', '\n'});
}

TEST_CASE("a very long piece is encoded in reasonable time") {
  const auto tok = Tokenizer::from_merges({{'a', 'a'}, {256, 256}});
  const std::string s(200000, 'a');
  const auto ids = tok.encode(s);
  REQUIRE(tok.decode(ids) == s);
  REQUIRE(ids.size() <= 50001);
}

TEST_CASE("decode and token_bytes reject ids outside the vocabulary") {
  const auto tok = Tokenizer::from_merges({{'a', 'b'}});
  CHECK(tok.vocab_size() == 257);
  CHECK(tok.token_bytes(256) == "ab");
  const std::int32_t bad1[] = {257}, bad2[] = {-1};
  CHECK_THROWS_AS(tok.decode(bad1), std::invalid_argument);
  CHECK_THROWS_AS(tok.decode(bad2), std::invalid_argument);
  CHECK(tok.encode("").empty());
}

TEST_CASE("tokenizer files are validated") {
  const auto good = [] {
    std::vector<std::uint8_t> b = {'E', 'M', 'B', 'T', 'O', 'K', '0', '1', 1, 0, 0, 0, 'a', 0, 0, 0, 'b', 0, 0, 0};
    return b;
  };
  CHECK(Tokenizer::from_bytes(good()).vocab_size() == 257);
  auto b = good(); b[0] = 'X';
  CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  b = good(); b.pop_back();
  CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  b = good(); b.push_back(0);
  CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  b = good(); b[8] = 0xFF; b[9] = 0xFF; b[10] = 0xFF; b[11] = 0xFF;  // absurd merge count
  CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  b = good(); b[12] = 0; b[13] = 1;  // left = 256, but token 256 does not exist yet
  CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  CHECK_THROWS_AS(Tokenizer::from_merges({{'a', 'b'}, {'a', 'b'}}), FormatError);
  CHECK_THROWS_AS(Tokenizer::from_merges({{257, 'a'}, {'a', 'b'}}), FormatError);
  CHECK_THROWS_AS(Tokenizer::from_bytes({}), FormatError);
  CHECK_THROWS_AS(Tokenizer::load("/nonexistent/tok.bin"), FormatError);
  // truncating a valid file anywhere never crashes
  const auto full = good();
  for (std::size_t n = 0; n < full.size(); ++n)
    CHECK_THROWS_AS(Tokenizer::from_bytes(std::span<const std::uint8_t>(full.data(), n)), FormatError);
}

TEST_CASE("a tokenizer file whose tokens double in length is rejected, not allocated") {
  std::vector<Tokenizer::Merge> m;
  m.push_back({'a', 'a'});
  for (std::uint32_t i = 1; i < 60; ++i) m.push_back({255 + i, 255 + i});  // token i is twice as long as token i-1
  CHECK_THROWS_AS(Tokenizer::from_merges(m), FormatError);
}
