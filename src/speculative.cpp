#include "ember/speculative.hpp"

#include <algorithm>
#include <stdexcept>

#include "ember/sampler.hpp"

namespace ember {
namespace {
std::int32_t pick(const Tensor& logits, std::size_t row, std::size_t vocab) {
  return argmax({logits.data() + row * vocab, vocab});
}
}  // namespace

// Invariant between rounds: `seq` is the prompt plus everything emitted; both caches hold every token of
// `seq` except the last one (`last`), which is the next token to feed. Each round:
//   1. the draft feeds `last` and its own guesses, one at a time, producing guesses d1..dk (greedy);
//   2. the target feeds [last, d1..dk] in ONE pass; row i of its logits is its choice after seeing d1..di;
//   3. d_j is accepted while it equals the target's choice after d1..d(j-1); the first mismatch (or the row after
//      the last guess) gives one more token for free, the target's own choice. So every round emits at least one token;
//   4. both caches are cut back to hold exactly the accepted tokens.
std::vector<std::int32_t> generate_speculative(const Model& target, const Model& draft, std::span<const std::int32_t> prompt,
                                               std::size_t max_new, std::size_t k, SpecStats* stats,
                                               const std::function<bool(std::int32_t)>& on_token) {
  const Config& tc = target.config();
  const Config& dc = draft.config();
  if (tc.vocab != dc.vocab) throw std::invalid_argument("target and draft must share a vocabulary");
  const std::size_t V = tc.vocab, cap = std::min(tc.max_seq, dc.max_seq);
  if (prompt.empty() || prompt.size() > cap) throw std::invalid_argument("prompt length must be in 1..min(max_seq of both models)");
  for (auto id : prompt)
    if (id < 0 || static_cast<std::size_t>(id) >= V) throw std::invalid_argument("token id out of range");
  SpecStats local;
  SpecStats& st = stats ? *stats : local;
  st = SpecStats{};
  std::vector<std::int32_t> out;
  if (max_new == 0) return out;

  KVCache tcache(tc, cap), dcache(dc, cap);
  Tensor tl = target.forward(prompt, tcache);
  draft.forward(prompt, dcache);
  st.target_positions += prompt.size();
  st.draft_positions += prompt.size();
  std::int32_t last = pick(tl, tl.dim(0) - 1, V);
  out.push_back(last);
  if ((on_token && !on_token(last)) || out.size() >= max_new) return out;

  while (tcache.length() < cap) {
    const std::size_t base = tcache.length();  // equals dcache.length()
    // room for [last, d1..dk] in the cache, and a round emits up to k+1 tokens, so no more guesses than that is wanted
    const std::size_t kk = std::min({k, cap - base - 1, max_new - out.size() - 1});
    std::vector<std::int32_t> verify{last};
    std::int32_t cur = last;
    for (std::size_t j = 0; j < kk; ++j) {
      const std::int32_t one[1] = {cur};
      Tensor dl = draft.forward(one, dcache);
      ++st.draft_positions;
      cur = pick(dl, 0, V);
      verify.push_back(cur);
    }
    Tensor vl = target.forward(verify, tcache);
    st.target_positions += verify.size();
    ++st.rounds;
    st.proposed += kk;
    std::size_t m = 0;  // accepted guesses
    while (m < kk && verify[m + 1] == pick(vl, m, V)) ++m;
    st.accepted += m;
    // emit d1..dm then the target's own token after them
    bool stop = false;
    for (std::size_t j = 0; j <= m && !stop; ++j) {
      const std::int32_t t = j < m ? verify[j + 1] : pick(vl, m, V);
      out.push_back(t);
      last = t;
      if ((on_token && !on_token(t)) || out.size() >= max_new) stop = true;
    }
    if (stop) break;
    tcache.truncate(base + m + 1);
    if (m == kk) {
      // every guess was right: the draft has seen `last` and d1..d(k-1) but not d_k (or, for k = 0, not `last`)
      const std::int32_t one[1] = {verify[kk]};
      draft.forward(one, dcache);
      ++st.draft_positions;
    } else {
      dcache.truncate(base + m + 1);
    }
  }
  return out;
}

}  // namespace ember
