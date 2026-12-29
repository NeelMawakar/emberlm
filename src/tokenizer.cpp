#include "ember/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace ember {
namespace {

constexpr std::uint32_t kNoRank = 0xFFFFFFFFu;
constexpr char kMagic[8] = {'E', 'M', 'B', 'T', 'O', 'K', '0', '1'};
constexpr char kMagic2[8] = {'E', 'M', 'B', 'T', 'O', 'K', '0', '2'};
constexpr std::size_t kMaxMerges = 1u << 20;
constexpr std::size_t kMaxVocab = 1u << 22;
constexpr std::uint32_t kNoSpecial = 0xFFFFFFFFu;
constexpr std::size_t kMaxVocabBytes = std::size_t{64} << 20;  // total bytes of all token strings

#include "unicode_tables.inc"

bool in_ranges(const std::uint32_t (*r)[2], std::size_t n, std::uint32_t cp) {
  std::size_t lo = 0, hi = n;  // first range whose last >= cp
  while (lo < hi) {
    const std::size_t mid = (lo + hi) / 2;
    if (r[mid][1] < cp) lo = mid + 1; else hi = mid;
  }
  return lo < n && r[lo][0] <= cp;
}

int char_class(unsigned char b) {
  if ((b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b >= 128) return 0;  // letter, or any non-ASCII byte
  if (b >= 48 && b <= 57) return 1;                                         // digit
  if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f') return 2;
  return 3;                                                                 // punctuation, symbols
}

std::uint64_t pack(std::uint32_t a, std::uint32_t b) { return (std::uint64_t{a} << 32) | b; }

constexpr std::uint32_t kBadCp = 0xFFFFFFFFu;  // stands for an invalid byte

// Decodes one code point at s[i]; returns its length in bytes. Invalid, overlong, surrogate and too
// large encodings (and a truncated sequence) yield length 1 and kBadCp.
std::size_t decode_utf8(std::string_view s, std::size_t i, std::uint32_t& cp) {
  const auto b0 = static_cast<unsigned char>(s[i]);
  cp = kBadCp;
  if (b0 < 0x80) { cp = b0; return 1; }
  std::size_t len;
  unsigned char lo = 0x80, hi = 0xBF;  // allowed range of the second byte
  if (b0 >= 0xC2 && b0 <= 0xDF) len = 2;
  else if (b0 >= 0xE0 && b0 <= 0xEF) { len = 3; if (b0 == 0xE0) lo = 0xA0; if (b0 == 0xED) hi = 0x9F; }
  else if (b0 >= 0xF0 && b0 <= 0xF4) { len = 4; if (b0 == 0xF0) lo = 0x90; if (b0 == 0xF4) hi = 0x8F; }
  else return 1;
  if (i + len > s.size()) return 1;
  std::uint32_t v = b0 & (0xFFu >> (len + 1));
  for (std::size_t k = 1; k < len; ++k) {
    const auto b = static_cast<unsigned char>(s[i + k]);
    if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) return 1;
    v = (v << 6) | (b & 0x3Fu);
  }
  cp = v;
  return len;
}

}  // namespace

int unicode_class(std::uint32_t cp) {
  if (cp < 0x80) {  // fast path
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= '0' && cp <= '9') return 2;
    return (cp == ' ' || (cp >= 9 && cp <= 13)) ? 3 : 0;
  }
  if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
      cp == 0x202F || cp == 0x205F || cp == 0x3000)
    return 3;
  if (in_ranges(kLetterRanges, sizeof kLetterRanges / sizeof *kLetterRanges, cp)) return 1;
  if (in_ranges(kNumberRanges, sizeof kNumberRanges / sizeof *kNumberRanges, cp)) return 2;
  return 0;
}

std::vector<std::size_t> gpt2_split(std::string_view text) {
  // Decode once: byte offset, class and code point of every character.
  std::vector<std::size_t> off;
  std::vector<std::uint8_t> cls;
  std::vector<std::uint32_t> cps;
  for (std::size_t i = 0; i < text.size();) {
    std::uint32_t cp;
    off.push_back(i);
    i += decode_utf8(text, i, cp);
    cps.push_back(cp);
    cls.push_back(cp == kBadCp ? 0 : static_cast<std::uint8_t>(unicode_class(cp)));
  }
  const std::size_t m = cps.size();
  off.push_back(text.size());
  std::vector<std::size_t> pieces;
  const auto at = [&](std::size_t k, char c) { return k < m && cps[k] == static_cast<std::uint32_t>(c); };
  for (std::size_t i = 0; i < m;) {
    std::size_t e = i;  // end (exclusive) of the piece, in characters
    if (at(i, '\'')) {
      if (at(i + 1, 's') || at(i + 1, 't') || at(i + 1, 'm') || at(i + 1, 'd')) e = i + 2;
      else if ((at(i + 1, 'r') && at(i + 2, 'e')) || (at(i + 1, 'v') && at(i + 2, 'e')) || (at(i + 1, 'l') && at(i + 2, 'l'))) e = i + 3;
    }
    if (e == i) {
      // ` ?` then a run of one non-space class (letters, numbers, or everything else)
      const std::size_t j = (at(i, ' ') && i + 1 < m && cls[i + 1] != 3) ? i + 1 : i;
      if (cls[j] != 3) {
        const std::uint8_t c = cls[j];
        e = j + 1;
        while (e < m && cls[e] == c) ++e;
      }
    }
    if (e == i) {  // whitespace: \s+(?!\S) leaves the last character of the run if a non-space follows
      e = i;
      while (e < m && cls[e] == 3) ++e;
      if (e < m && e - i > 1) --e;
    }
    pieces.push_back(off[e] - off[i]);
    i = e;
  }
  return pieces;
}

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
  t.vocab_.reserve(256 + t.merges_.size());
  for (int i = 0; i < 256; ++i) {
    t.vocab_.emplace_back(1, static_cast<char>(i));
    t.byte_id_[i] = static_cast<std::uint32_t>(i);
  }
  std::size_t total = 256;
  for (const auto& [a, b] : t.merges_) {  // a merge can double a token's length, so bound the total before building it
    total += t.vocab_[a].size() + t.vocab_[b].size();
    if (total > kMaxVocabBytes) throw FormatError("tokenizer tokens are too long in total");
    t.result_.push_back(static_cast<std::uint32_t>(t.vocab_.size()));
    t.vocab_.push_back(t.vocab_[a] + t.vocab_[b]);
  }
  for (std::size_t i = 0; i < t.merges_.size(); ++i)
    t.rank_.emplace_back(pack(t.merges_[i].first, t.merges_[i].second), static_cast<std::uint32_t>(i));
  std::sort(t.rank_.begin(), t.rank_.end());
  return t;
}

Tokenizer Tokenizer::from_bytes_v1(std::span<const std::uint8_t> f) {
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

Tokenizer Tokenizer::from_bytes_v2(std::span<const std::uint8_t> f) {
  std::size_t pos = 8;
  const auto u32 = [&]() {
    if (f.size() - pos < 4) throw FormatError("tokenizer file is truncated");
    std::uint32_t v;
    std::memcpy(&v, f.data() + pos, 4);
    pos += 4;
    return v;
  };
  Tokenizer t;
  const std::uint32_t pre = u32();
  if (pre != 1) throw FormatError("unknown tokenizer pre-tokenizer kind");
  t.pre_ = PreTokenizer::Gpt2;
  const std::uint32_t special = u32();
  const std::uint32_t nv = u32();
  if (nv < 256 || nv > kMaxVocab) throw FormatError("bad tokenizer vocabulary size");
  if (special != kNoSpecial && special >= nv) throw FormatError("tokenizer special token id out of range");
  t.vocab_.reserve(nv);
  std::size_t total = 0;
  std::unordered_set<std::string_view> seen_tokens;  // views into vocab_, which never reallocates (reserved)
  seen_tokens.reserve(nv);
  std::vector<bool> have_byte(256, false);
  for (std::uint32_t id = 0; id < nv; ++id) {
    const std::uint32_t len = u32();
    if (len == 0) throw FormatError("tokenizer has an empty token");
    if (len > f.size() - pos) throw FormatError("tokenizer file is truncated");
    total += len;
    if (total > kMaxVocabBytes) throw FormatError("tokenizer tokens are too long in total");
    t.vocab_.emplace_back(reinterpret_cast<const char*>(f.data() + pos), len);
    pos += len;
    if (!seen_tokens.insert(t.vocab_.back()).second) throw FormatError("tokenizer has a duplicate token");
    if (len == 1) {
      const auto b = static_cast<unsigned char>(t.vocab_.back()[0]);
      t.byte_id_[b] = id;
      have_byte[b] = true;
    }
  }
  for (int b = 0; b < 256; ++b)
    if (!have_byte[b]) throw FormatError("tokenizer is missing the token for byte " + std::to_string(b));
  const std::uint32_t nm = u32();
  if (nm > kMaxMerges || f.size() - pos != 12 * std::size_t{nm}) throw FormatError("bad tokenizer size");
  std::set<Merge> seen;
  t.merges_.reserve(nm);
  for (std::uint32_t i = 0; i < nm; ++i) {
    const std::uint32_t a = u32(), b = u32(), r = u32();
    if (a >= nv || b >= nv || r >= nv) throw FormatError("tokenizer merge " + std::to_string(i) + " uses an id out of range");
    if (a == special || b == special || r == special) throw FormatError("tokenizer merge uses the special token");
    if (t.vocab_[r].size() != t.vocab_[a].size() + t.vocab_[b].size() ||
        t.vocab_[r].compare(0, t.vocab_[a].size(), t.vocab_[a]) != 0 ||
        t.vocab_[r].compare(t.vocab_[a].size(), std::string::npos, t.vocab_[b]) != 0)
      throw FormatError("tokenizer merge " + std::to_string(i) + " result is not left + right");
    if (!seen.insert({a, b}).second) throw FormatError("tokenizer has a duplicate merge");
    t.merges_.push_back({a, b});
    t.result_.push_back(r);
  }
  t.special_ = special == kNoSpecial ? -1 : static_cast<std::int32_t>(special);
  for (std::size_t i = 0; i < t.merges_.size(); ++i)
    t.rank_.emplace_back(pack(t.merges_[i].first, t.merges_[i].second), static_cast<std::uint32_t>(i));
  std::sort(t.rank_.begin(), t.rank_.end());
  return t;
}

Tokenizer Tokenizer::from_bytes(std::span<const std::uint8_t> f) {
  if (f.size() >= 12 && std::memcmp(f.data(), kMagic, 8) == 0) return from_bytes_v1(f);
  if (f.size() >= 12 && std::memcmp(f.data(), kMagic2, 8) == 0) return from_bytes_v2(f);
  throw FormatError("bad tokenizer magic");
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
    id[i] = byte_id_[static_cast<unsigned char>(piece[i])];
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
    id[i] = result_[r];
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
  if (pre_ == PreTokenizer::Gpt2) {
    std::size_t i = 0;
    for (const std::size_t len : gpt2_split(text)) {
      encode_piece(text.substr(i, len), out);
      i += len;
    }
    return out;
  }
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
