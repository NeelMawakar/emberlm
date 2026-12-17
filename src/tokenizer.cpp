#include "ember/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <queue>
#include <set>
#include <stdexcept>

namespace ember {
namespace {

constexpr std::uint32_t kNoRank = 0xFFFFFFFFu;
constexpr char kMagic[8] = {'E', 'M', 'B', 'T', 'O', 'K', '0', '1'};
constexpr std::size_t kMaxMerges = 1u << 20;
constexpr std::size_t kMaxVocabBytes = std::size_t{64} << 20;  // total bytes of all token strings

int char_class(unsigned char b) {
  if ((b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b >= 128) return 0;  // letter, or any non-ASCII byte
  if (b >= 48 && b <= 57) return 1;                                         // digit
  if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f') return 2;
  return 3;                                                                 // punctuation, symbols
}

std::uint64_t pack(std::uint32_t a, std::uint32_t b) { return (std::uint64_t{a} << 32) | b; }

}  // namespace

Tokenizer Tokenizer::from_merges(std::vector<Merge> merges) {
  if (merges.size() > kMaxMerges) throw FormatError("tokenizer has too many merges");
  std::set<Merge> seen;
  for (std::size_t i = 0; i < merges.size(); ++i) {
    if (merges[i].first >= 256 + i || merges[i].second >= 256 + i)
      throw FormatError("tokenizer merge " + std::to_string(i) + " uses a token that does not exist yet");
    if (!seen.insert(merges[i]).second) throw FormatError("tokenizer has a duplicate merge");
  }
  Tokenizer t;
  t.merges_ = std::move(merges);
  t.vocab_.reserve(t.vocab_size());
  for (int i = 0; i < 256; ++i) t.vocab_.emplace_back(1, static_cast<char>(i));
  std::size_t total = 256;
  for (const auto& [a, b] : t.merges_) {  // a merge can double a token's length, so bound the total before building it
    total += t.vocab_[a].size() + t.vocab_[b].size();
    if (total > kMaxVocabBytes) throw FormatError("tokenizer tokens are too long in total");
    t.vocab_.push_back(t.vocab_[a] + t.vocab_[b]);
  }
  for (std::size_t i = 0; i < t.merges_.size(); ++i)
    t.rank_.emplace_back(pack(t.merges_[i].first, t.merges_[i].second), static_cast<std::uint32_t>(i));
  std::sort(t.rank_.begin(), t.rank_.end());
  return t;
}

Tokenizer Tokenizer::from_bytes(std::span<const std::uint8_t> f) {
  if (f.size() < 12 || std::memcmp(f.data(), kMagic, 8) != 0) throw FormatError("bad tokenizer magic");
  std::uint32_t n;
  std::memcpy(&n, f.data() + 8, 4);  // little-endian host assumed, like the rest of the format
  if (n > kMaxMerges || f.size() != 12 + 8 * std::size_t{n}) throw FormatError("bad tokenizer size");
  std::vector<Merge> merges(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(&merges[i].first, f.data() + 12 + 8 * i, 4);
    std::memcpy(&merges[i].second, f.data() + 16 + 8 * i, 4);
  }
  return from_merges(std::move(merges));
}

Tokenizer Tokenizer::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw FormatError("cannot open " + path);
  std::vector<std::uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return from_bytes(buf);
}

std::uint32_t Tokenizer::rank_of(std::uint32_t a, std::uint32_t b) const {
  const std::uint64_t key = pack(a, b);
  auto it = std::lower_bound(rank_.begin(), rank_.end(), std::make_pair(key, std::uint32_t{0}));
  return (it != rank_.end() && it->first == key) ? it->second : kNoRank;
}

// Repeatedly merges the adjacent pair with the lowest rank (leftmost on ties). A min-heap of
// candidate pairs, with stale entries skipped when popped, makes this O(n log n) instead of
// rescanning the piece after every merge; the result is the same as the rescan.
void Tokenizer::encode_piece(std::string_view piece, std::vector<std::int32_t>& out) const {
  const std::size_t n = piece.size();
  std::vector<std::uint32_t> id(n);
  std::vector<std::size_t> next(n), prev(n);
  std::vector<bool> alive(n, true);
  for (std::size_t i = 0; i < n; ++i) {
    id[i] = static_cast<unsigned char>(piece[i]);
    next[i] = i + 1;  // n means "none"
    prev[i] = i - 1;  // wraps to SIZE_MAX for i == 0, meaning "none"
  }
  using Entry = std::pair<std::uint32_t, std::size_t>;  // (rank, left node)
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> heap;
  const auto push = [&](std::size_t i) {
    if (i < n && next[i] < n) {
      const auto r = rank_of(id[i], id[next[i]]);
      if (r != kNoRank) heap.emplace(r, i);
    }
  };
  for (std::size_t i = 0; i + 1 < n; ++i) push(i);
  while (!heap.empty()) {
    const auto [r, i] = heap.top();
    heap.pop();
    if (!alive[i] || next[i] >= n || rank_of(id[i], id[next[i]]) != r) continue;  // stale
    const std::size_t j = next[i];
    id[i] = 256 + r;
    alive[j] = false;
    next[i] = next[j];
    if (next[j] < n) prev[next[j]] = i;
    push(i);
    if (prev[i] < n) push(prev[i]);
  }
  for (std::size_t i = 0; i < n; i = next[i]) out.push_back(static_cast<std::int32_t>(id[i]));
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
  std::vector<std::int32_t> out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    std::size_t j = i;
    if (text[i] == ' ' && i + 1 < n && char_class(static_cast<unsigned char>(text[i + 1])) != 2) j = i + 1;
    const int c = char_class(static_cast<unsigned char>(text[j]));
    if (c == 2) {  // a whitespace byte is a piece of its own
      out.push_back(static_cast<unsigned char>(text[i]));
      ++i;
      continue;
    }
    std::size_t k = j + 1;
    while (k < n && char_class(static_cast<unsigned char>(text[k])) == c) ++k;
    encode_piece(text.substr(i, k - i), out);
    i = k;
  }
  return out;
}

const std::string& Tokenizer::token_bytes(std::int32_t id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= vocab_.size()) throw std::invalid_argument("token id out of range");
  return vocab_[static_cast<std::size_t>(id)];
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
  std::string s;
  for (auto id : ids) s += token_bytes(id);
  return s;
}

}  // namespace ember
