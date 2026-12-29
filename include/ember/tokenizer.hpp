#pragma once
// Byte-pair encoding tokenizer reading a tokenizer.bin (formats in docs/FORMAT.md):
//  - EMBTOK01, written by reference/bpe.py: ids 0-255 are raw bytes, merge i makes id 256 + i, and text is
//    cut into pieces by a small ASCII rule ("simple" pre-tokenizer).
//  - EMBTOK02, written by reference/gpt2_tokenizer.py: GPT-2's byte-level BPE. Token ids are arbitrary
//    (taken from vocab.json), and text is cut into pieces by GPT-2's regex, implemented by hand over UTF-8.
//
// Algorithm: Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with Subword
// Units" (2016), applied to bytes as in GPT-2. Text is cut into pieces first and merges never cross
// a piece; inside a piece the merge with the lowest index is applied repeatedly, leftmost first.
// The output must equal reference/bpe.py's for every input; tests check this.

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ember/container.hpp"  // FormatError

namespace ember {

// Class of a Unicode code point for the GPT-2 splitter: 0 other, 1 letter (\p{L}), 2 number (\p{N}),
// 3 White_Space (\s). Code points assigned after the Unicode version in src/unicode_tables.inc are 0.
int unicode_class(std::uint32_t cp);

// GPT-2's pre-tokenizer, the regex
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// as a list of piece lengths in bytes (they sum to text.size()). Invalid UTF-8 (including overlong
// forms, surrogates and values above U+10FFFF): each offending byte is a one-byte code point of class 0.
std::vector<std::size_t> gpt2_split(std::string_view text);

enum class PreTokenizer : std::uint32_t { Simple = 0, Gpt2 = 1 };

class Tokenizer {
 public:
  using Merge = std::pair<std::uint32_t, std::uint32_t>;

  // Throws FormatError on a wrong magic, a wrong size, a merge that uses a token that does not exist
  // yet (or an id out of range), a duplicate merge, a merge whose result is not left + right, or missing
  // byte tokens. Accepts both formats.
  static Tokenizer load(const std::string& path);
  static Tokenizer from_bytes(std::span<const std::uint8_t> file);
  static Tokenizer from_merges(std::vector<Merge> merges);  // same validation

  std::size_t vocab_size() const { return vocab_.size(); }
  PreTokenizer pre_tokenizer() const { return pre_; }
  // Id of the special token (<|endoftext|> for GPT-2), or -1. encode() never produces it and never looks
  // for its text in the input; decode() prints its text like any other token.
  std::int32_t special_id() const { return special_; }

  // Any byte string can be encoded; decode(encode(s)) == s. O(n log n) in the length of a piece.
  std::vector<std::int32_t> encode(std::string_view text) const;
  // Throws std::invalid_argument for an id outside the vocabulary.
  std::string decode(std::span<const std::int32_t> ids) const;
  const std::string& token_bytes(std::int32_t id) const;  // throws std::invalid_argument

 private:
  static Tokenizer from_bytes_v1(std::span<const std::uint8_t> file);
  static Tokenizer from_bytes_v2(std::span<const std::uint8_t> file);
  PreTokenizer pre_ = PreTokenizer::Simple;
  std::int32_t special_ = -1;
  std::vector<Merge> merges_;
  std::vector<std::uint32_t> result_;  // result_[rank] = id of the token that merge makes
  std::uint32_t byte_id_[256] = {};    // id of the single-byte token for each byte
  std::vector<std::string> vocab_;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> rank_;  // sorted by packed pair
  std::uint32_t rank_of(std::uint32_t a, std::uint32_t b) const;  // kNoRank when no merge
  void encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const;
};

}  // namespace ember
