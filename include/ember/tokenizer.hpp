#pragma once
// Byte-pair encoding tokenizer reading the tokenizer.bin written by reference/bpe.py
// (format in docs/FORMAT.md). Ids 0-255 are raw bytes; merge i makes id 256 + i.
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

class Tokenizer {
 public:
  using Merge = std::pair<std::uint32_t, std::uint32_t>;

  // Throws FormatError on a wrong magic, a wrong size, a merge that uses a token that does not exist
  // yet, or a duplicate merge.
  static Tokenizer load(const std::string& path);
  static Tokenizer from_bytes(std::span<const std::uint8_t> file);
  static Tokenizer from_merges(std::vector<Merge> merges);  // same validation

  std::size_t vocab_size() const { return 256 + merges_.size(); }

  // Any byte string can be encoded; decode(encode(s)) == s. O(n log n) in the length of a piece.
  std::vector<std::int32_t> encode(std::string_view text) const;
  // Throws std::invalid_argument for an id outside the vocabulary.
  std::string decode(std::span<const std::int32_t> ids) const;
  const std::string& token_bytes(std::int32_t id) const;  // throws std::invalid_argument

 private:
  std::vector<Merge> merges_;
  std::vector<std::string> vocab_;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> rank_;  // sorted by packed pair
  std::uint32_t rank_of(std::uint32_t a, std::uint32_t b) const;  // kNoRank when no merge
  void encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const;
};

}  // namespace ember
