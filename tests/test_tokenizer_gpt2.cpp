#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <random>
#include <string>

#include "ember/container.hpp"
#include "ember/tokenizer.hpp"

using ember::Container;
using ember::FormatError;
using ember::PreTokenizer;
using ember::Tokenizer;

namespace {

std::string str(std::span<const std::uint8_t> b) { return {reinterpret_cast<const char*>(b.data()), b.size()}; }

std::vector<std::uint8_t> golden_tokenizer_file(const Container& gold) {
  const auto t = gold.u8("tokenizer");
  return {t.begin(), t.end()};
}

void put32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

// A minimal valid EMBTOK02 file: ids 0-255 are the bytes, 256 = "ab", 257 = "<|endoftext|>", merge a+b -> 256.
std::vector<std::uint8_t> tiny_v2() {
  std::vector<std::uint8_t> b = {'E', 'M', 'B', 'T', 'O', 'K', '0', '2'};
  put32(b, 1);    // gpt2 pre-tokenizer
  put32(b, 257);  // special id
  put32(b, 258);
  for (int i = 0; i < 256; ++i) { put32(b, 1); b.push_back(static_cast<std::uint8_t>(i)); }
  put32(b, 2); b.push_back('a'); b.push_back('b');
  const std::string sp = "<|endoftext|>";
  put32(b, static_cast<std::uint32_t>(sp.size()));
  b.insert(b.end(), sp.begin(), sp.end());
  put32(b, 1); put32(b, 'a'); put32(b, 'b'); put32(b, 256);
  return b;
}

}  // namespace

TEST_CASE("gpt2 tokenizer ids equal Hugging Face's on the golden strings") {
  Container gold = Container::open("tests/data/gpt2_tok_golden.emb");
  const auto tok = Tokenizer::from_bytes(golden_tokenizer_file(gold));
  CHECK(tok.pre_tokenizer() == PreTokenizer::Gpt2);
  CHECK(tok.special_id() == static_cast<std::int32_t>(tok.vocab_size()) - 1);
  CHECK(tok.token_bytes(tok.special_id()) == "<|endoftext|>");
  const auto text = gold.u8("ids.text");
  const auto tl = gold.i32("ids.text_len");
  const auto ids = gold.i32("ids.ids");
  const auto il = gold.i32("ids.ids_len");
  REQUIRE(tl.size() == il.size());
  REQUIRE(tl.size() >= 400);
  std::size_t to = 0, io = 0;
  for (std::size_t i = 0; i < tl.size(); ++i) {
    const std::string s = str(text.subspan(to, static_cast<std::size_t>(tl[i])));
    const std::vector<std::int32_t> want(ids.begin() + static_cast<std::ptrdiff_t>(io), ids.begin() + static_cast<std::ptrdiff_t>(io) + il[i]);
    INFO("case " << i);
    const auto got = tok.encode(s);
    REQUIRE(got == want);
    REQUIRE(tok.decode(got) == s);
    to += static_cast<std::size_t>(tl[i]);
    io += static_cast<std::size_t>(il[i]);
  }
  CHECK(to == text.size());
  CHECK(io == ids.size());
}

TEST_CASE("gpt2 splitter equals the regex module's GPT-2 pattern on the golden strings") {
  Container gold = Container::open("tests/data/gpt2_tok_golden.emb");
  const auto text = gold.u8("split.text");
  const auto tl = gold.i32("split.text_len");
  const auto pieces = gold.u8("split.pieces");
  const auto pl = gold.i32("split.pieces_len");
  REQUIRE(tl.size() == pl.size());
  REQUIRE(tl.size() >= 1000);
  std::size_t to = 0, po = 0;
  for (std::size_t i = 0; i < tl.size(); ++i) {
    const std::string s = str(text.subspan(to, static_cast<std::size_t>(tl[i])));
    const auto got = ember::gpt2_split(s);
    REQUIRE(got.size() == static_cast<std::size_t>(pl[i]));
    for (std::size_t k = 0; k < got.size(); ++k) {
      INFO("case " << i << " piece " << k);
      REQUIRE(got[k] == pieces[po + k]);
    }
    to += static_cast<std::size_t>(tl[i]);
    po += static_cast<std::size_t>(pl[i]);
  }
}

TEST_CASE("unicode_class agrees with Python on range boundaries and sampled code points") {
  Container gold = Container::open("tests/data/gpt2_tok_golden.emb");
  const auto cp = gold.i32("cls.cp");
  const auto val = gold.u8("cls.val");
  REQUIRE(cp.size() == val.size());
  REQUIRE(cp.size() > 1000);
  for (std::size_t i = 0; i < cp.size(); ++i) {
    INFO("code point " << cp[i]);
    REQUIRE(ember::unicode_class(static_cast<std::uint32_t>(cp[i])) == val[i]);
  }
}

TEST_CASE("gpt2 splitter: hand-checked cases") {
  using V = std::vector<std::size_t>;
  CHECK(ember::gpt2_split("").empty());
  CHECK(ember::gpt2_split("don't") == V{3, 2});
  CHECK(ember::gpt2_split("DON'T") == V{3, 1, 1});        // contractions are case sensitive
  CHECK(ember::gpt2_split("'tis") == V{2, 2});
  CHECK(ember::gpt2_split("a  b") == V{1, 1, 2});         // the run "  " leaves its last space for " b"
  CHECK(ember::gpt2_split("a  ") == V{1, 2});              // a trailing run is taken whole
  CHECK(ember::gpt2_split("a \n") == V{1, 2});
  CHECK(ember::gpt2_split("a\n\nb") == V{1, 1, 1, 1});     // \s+(?!\S) takes the first "\n"; the last one is a piece of its own
  CHECK(ember::gpt2_split(" 12 ab") == V{3, 3});
  CHECK(ember::gpt2_split("x!?  y") == V{1, 2, 1, 2});
  CHECK(ember::gpt2_split("\xc2\xa0x") == V{2, 1});        // NBSP is whitespace
  CHECK(ember::gpt2_split("\xd9\xa1\xd9\xa2") == V{4});    // Arabic-Indic digits are \p{N}
}

TEST_CASE("gpt2 splitter: invalid UTF-8 is one byte of class 'other' per bad byte") {
  using V = std::vector<std::size_t>;
  CHECK(ember::gpt2_split("a\xff" "b") == V{1, 1, 1});
  CHECK(ember::gpt2_split("\xff\xfe") == V{2});            // two 'other' characters form one run
  CHECK(ember::gpt2_split("\xc0\x80") == V{2});            // overlong NUL: both bytes bad
  CHECK(ember::gpt2_split("\xed\xa0\x80") == V{3});        // surrogate U+D800
  CHECK(ember::gpt2_split("\xf4\x90\x80\x80") == V{4});    // above U+10FFFF
  CHECK(ember::gpt2_split("\xe4\xbd") == V{2});            // truncated sequence
  CHECK(ember::gpt2_split("\xe4\xbd" "a") == V{2, 1});
  CHECK(ember::gpt2_split("\xff x") == V{1, 2});           // a bad byte is not a space or a letter
  std::mt19937 g(5);
  for (int t = 0; t < 500; ++t) {
    std::string s;
    for (std::size_t i = 0, n = g() % 60; i < n; ++i) s += static_cast<char>(g() % 4 == 0 ? 0x80 + g() % 128 : g() % 128);
    std::size_t sum = 0;
    for (auto p : ember::gpt2_split(s)) { REQUIRE(p > 0); sum += p; }
    REQUIRE(sum == s.size());
  }
}

TEST_CASE("gpt2 tokenizer round trips arbitrary bytes and does not parse special tokens") {
  Container gold = Container::open("tests/data/gpt2_tok_golden.emb");
  const auto tok = Tokenizer::from_bytes(golden_tokenizer_file(gold));
  std::mt19937 g(11);
  for (int t = 0; t < 300; ++t) {
    std::string s;
    for (std::size_t i = 0, n = g() % 100; i < n; ++i) s += static_cast<char>(g() % 3 == 0 ? g() % 256 : 32 + g() % 95);
    REQUIRE(tok.decode(tok.encode(s)) == s);
  }
  const std::string lit = "a<|endoftext|>b";
  const auto ids = tok.encode(lit);
  for (auto id : ids) CHECK(id != tok.special_id());
  CHECK(tok.decode(ids) == lit);
  const std::int32_t eot[] = {tok.special_id()};
  CHECK(tok.decode(eot) == "<|endoftext|>");
}

TEST_CASE("EMBTOK02 files are validated") {
  const auto good = tiny_v2();
  const auto tok = Tokenizer::from_bytes(good);
  CHECK(tok.vocab_size() == 258);
  CHECK(tok.special_id() == 257);
  CHECK(tok.encode("ab") == std::vector<std::int32_t>{256});
  const auto bad = [&](const char* what, auto&& edit) {
    auto b = good;
    edit(b);
    INFO(what);
    CHECK_THROWS_AS(Tokenizer::from_bytes(b), FormatError);
  };
  const std::size_t tok256 = 8 + 12 + 256 * 5;  // start of token 256's length field
  const std::size_t merges_at = good.size() - 16;
  bad("wrong magic", [](auto& b) { b[7] = '3'; });
  bad("unknown pre-tokenizer", [](auto& b) { b[8] = 7; });
  bad("special id out of range", [](auto& b) { b[12] = 0xFF; b[13] = 1; });
  bad("vocab size below 256", [](auto& b) { b[16] = 255; b[17] = 0; });
  bad("absurd vocab size", [](auto& b) { b[16] = b[17] = b[18] = b[19] = 0xFF; });
  bad("truncated", [](auto& b) { b.pop_back(); });
  bad("trailing byte", [](auto& b) { b.push_back(0); });
  bad("header only", [](auto& b) { b.resize(14); });
  bad("huge token length", [&](auto& b) { b[tok256 + 3] = 0xFF; });
  bad("empty token", [&](auto& b) { b[tok256] = 0; b.erase(b.begin() + static_cast<std::ptrdiff_t>(tok256) + 4, b.begin() + static_cast<std::ptrdiff_t>(tok256) + 6); });
  bad("duplicate token", [&](auto& b) { b[tok256 + 4] = 'a'; b[tok256 + 5] = 0; b[tok256] = 1; b.erase(b.begin() + static_cast<std::ptrdiff_t>(tok256) + 5); });
  bad("missing byte token", [](auto& b) { b[8 + 12 + 5 * 65 + 4] = 0; });  // byte 'A' becomes byte 0: duplicate
  bad("absurd merge count", [&](auto& b) { b[merges_at] = b[merges_at + 1] = b[merges_at + 2] = b[merges_at + 3] = 0xFF; });
  bad("merge count too small", [&](auto& b) { b[merges_at] = 0; });
  bad("merge left out of range", [&](auto& b) { b[merges_at + 4] = 0xFF; b[merges_at + 5] = 0xFF; });
  bad("merge result out of range", [&](auto& b) { b[merges_at + 12] = 0xFF; b[merges_at + 13] = 0xFF; });
  bad("merge result is not left+right", [&](auto& b) { b[merges_at + 4] = 'b'; });
  bad("merge uses the special token", [&](auto& b) { b[merges_at + 12] = 1; b[merges_at + 13] = 1; });
  bad("duplicate merge", [&](auto& b) {
    b[merges_at] = 2;
    const std::vector<std::uint8_t> copy(b.end() - 12, b.end());
    b.insert(b.end(), copy.begin(), copy.end());
  });
  // No special token is allowed.
  auto b = good; b[12] = b[13] = b[14] = b[15] = 0xFF;
  CHECK(Tokenizer::from_bytes(b).special_id() == -1);
}

TEST_CASE("corrupted EMBTOK02 files never crash") {
  Container gold = Container::open("tests/data/gpt2_tok_golden.emb");
  const auto file = golden_tokenizer_file(gold);
  std::mt19937 g(99);
  int loaded = 0, rejected = 0;
  for (int t = 0; t < 600; ++t) {
    auto b = file;
    switch (t % 3) {
      case 0: b.resize(g() % b.size()); break;                                        // truncate
      case 1: for (int k = 0, n = 1 + static_cast<int>(g() % 4); k < n; ++k) b[g() % b.size()] ^= static_cast<std::uint8_t>(1u << (g() % 8)); break;  // bit flips
      default: for (int k = 0; k < 3; ++k) b[g() % 64] = static_cast<std::uint8_t>(g()); break;                // scribble on the header
    }
    try {
      const auto tok = Tokenizer::from_bytes(b);
      ++loaded;
      const std::string s = "Hello, it's 2024 \xff\xe4 \n\n  done.";
      CHECK(tok.decode(tok.encode(s)) == s);
    } catch (const FormatError&) {
      ++rejected;
    }
  }
  CHECK(rejected > 100);  // most corruptions are caught (a flip inside a merge operand or token byte may stay valid)
  CHECK(loaded + rejected == 600);
}
