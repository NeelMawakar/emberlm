#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "ember/generate.hpp"
#include "ember/prefix.hpp"
#include "ember/scheduler.hpp"
#include "random_model.hpp"

using namespace ember;

namespace {
Model paged_model(unsigned seed = 21) { return write_and_load(make_file(Dims{}, make_weights(Dims{}, seed)), "paged" + std::to_string(seed)); }

std::vector<std::int32_t> toks(std::size_t n, unsigned seed, std::size_t vocab = 11) {
  std::mt19937 g(seed);
  std::vector<std::int32_t> v(n);
  for (auto& x : v) x = std::int32_t(g() % vocab);
  return v;
}

bool same_bits(const Tensor& a, const Tensor& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::shared_ptr<KVPool> pool_for(const Model& m, std::size_t page, std::size_t max_pages = 0) {
  const Config& c = m.config();
  return std::make_shared<KVPool>(c.n_layers, c.n_heads, c.head_dim(), page, max_pages);
}

struct Out {
  std::vector<std::int32_t> tokens;
  FinishReason reason = FinishReason::None;
};
std::map<RequestId, Out> drain(Scheduler& s) {
  std::map<RequestId, Out> r;
  std::vector<Event> ev;
  for (int i = 0; i < 5000 && !s.idle(); ++i) {
    ev.clear();
    s.step(ev);
    for (const Event& e : ev) {
      if (e.reason == FinishReason::None) r[e.id].tokens.push_back(e.token);
      else r[e.id].reason = e.reason;
    }
  }
  REQUIRE(s.idle());
  return r;
}
}  // namespace

TEST_CASE("KVPool counts references, recycles zeroed pages and enforces its limit") {
  KVPool p(1, 1, 2, 4, 2);
  CHECK(p.page_bytes() == 2 * 1 * 1 * 4 * 2 * sizeof(float));
  const int a = p.alloc();
  p.k(a, 0, 0)[3] = 7.0f;
  p.alloc();
  CHECK(p.pages_in_use() == 2);
  CHECK_THROWS_AS(p.alloc(), PoolExhausted);
  CHECK(p.free_pages() == 0);
  p.retain(a);
  CHECK(p.refs(a) == 2);
  p.release(a);
  CHECK(p.pages_in_use() == 2);  // still referenced once
  CHECK_THROWS_AS(p.copy(a), PoolExhausted);  // a full pool: copy fails and changes nothing
  CHECK(p.refs(a) == 1);
  CHECK(p.pages_in_use() == 2);
}

TEST_CASE("KVPool copy and reuse") {
  KVPool p(2, 2, 2, 3, 3);
  const int a = p.alloc();
  p.k(a, 1, 1)[5] = 4.0f;
  p.v(a, 0, 1)[1] = -2.0f;
  const int b = p.copy(a);
  CHECK(b != a);
  CHECK(p.refs(a) == 1);
  CHECK(p.k(b, 1, 1)[5] == 4.0f);
  CHECK(p.v(b, 0, 1)[1] == -2.0f);
  p.k(b, 1, 1)[5] = 9.0f;  // a copy is independent
  CHECK(p.k(a, 1, 1)[5] == 4.0f);
  p.release(a);
  CHECK(p.pages_in_use() == 1);
  CHECK_THROWS_AS(p.refs(a), std::logic_error);  // released pages cannot be used
  CHECK_THROWS_AS(p.retain(a), std::logic_error);
  const int c = p.alloc();  // recycles a's slot, which must be zero again
  CHECK(c == a);
  CHECK(p.k(c, 1, 1)[5] == 0.0f);
  CHECK(p.peak_pages() == 2);
  CHECK_THROWS_AS(KVPool(0, 1, 1, 1), std::invalid_argument);
  CHECK_THROWS_AS(KVPool(1, 1, 1, 0), std::invalid_argument);
}

TEST_CASE("page size never changes a result, bit for bit") {
  const Model m = paged_model();
  const auto prompt = toks(11, 1);
  const auto more = toks(5, 2);
  Tensor ref_prompt, ref_step;
  bool first = true;
  for (std::size_t page : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(7), std::size_t(16)}) {
    INFO("page size " << page);
    KVCache c(m.config(), 0, pool_for(m, page));
    Tensor lp = m.forward(prompt, c);
    Tensor ls;
    for (auto t : more) ls = m.forward(std::span<const std::int32_t>(&t, 1), c);  // one position at a time
    CHECK(c.length() == 16);
    CHECK(c.pages().size() == (16 + page - 1) / page);
    if (first) ref_prompt = lp, ref_step = ls, first = false;
    else { CHECK(same_bits(lp, ref_prompt)); CHECK(same_bits(ls, ref_step)); }
  }
  // and the paged result agrees with feeding everything in one call
  std::vector<std::int32_t> all(prompt);
  all.insert(all.end(), more.begin(), more.end());
  const Tensor whole = m.forward(all);
  for (std::size_t j = 0; j < whole.dim(1); ++j) CHECK(std::fabs(whole.at({15, j}) - ref_step.at({0, j})) < 1e-4f);
}

TEST_CASE("forward_batch over paged caches matches single steps") {
  const Model m = paged_model();
  const auto pool = pool_for(m, 3);
  KVCache a(m.config(), 0, pool), b(m.config(), 0, pool), a1(m.config()), b1(m.config());
  const auto pa = toks(7, 3), pb = toks(4, 4);
  m.forward(pa, a); m.forward(pa, a1);
  m.forward(pb, b); m.forward(pb, b1);
  for (int step = 0; step < 6; ++step) {
    const std::int32_t ta = std::int32_t(step % 11), tb = std::int32_t((step * 3 + 1) % 11);
    const Model::BatchItem items[] = {{&a, ta}, {&b, tb}};
    const Tensor got = m.forward_batch(items);
    const Tensor wa = m.forward(std::span<const std::int32_t>(&ta, 1), a1);
    const Tensor wb = m.forward(std::span<const std::int32_t>(&tb, 1), b1);
    for (std::size_t j = 0; j < got.dim(1); ++j) {
      CHECK(std::fabs(got.at({0, j}) - wa.at({0, j})) < 1e-4f);
      CHECK(std::fabs(got.at({1, j}) - wb.at({0, j})) < 1e-4f);
    }
  }
}

TEST_CASE("a forked cache shares pages and copy-on-write keeps both sides intact") {
  const Model m = paged_model();
  const auto pool = pool_for(m, 4);
  KVCache base(m.config(), 0, pool);
  const auto prompt = toks(10, 5);  // pages: 4 + 4 + 2 positions
  m.forward(prompt, base);
  const std::size_t pages_before = pool->pages_in_use();
  KVCache child = base.fork();
  CHECK(pool->pages_in_use() == pages_before);  // nothing copied yet
  for (int p : base.pages()) CHECK(pool->refs(p) == 2);

  // Reference results from caches that never share anything.
  KVCache solo_a(m.config()), solo_b(m.config());
  m.forward(prompt, solo_a);
  m.forward(prompt, solo_b);
  const std::int32_t ta = 3, tb = 8;
  const Tensor want_a = m.forward(std::span<const std::int32_t>(&ta, 1), solo_a);
  const Tensor want_b = m.forward(std::span<const std::int32_t>(&tb, 1), solo_b);

  const Tensor got_a = m.forward(std::span<const std::int32_t>(&ta, 1), base);   // writes position 10, in the shared last page
  const Tensor got_b = m.forward(std::span<const std::int32_t>(&tb, 1), child);  // same position, different token
  CHECK(same_bits(got_a, want_a));
  CHECK(same_bits(got_b, want_b));
  CHECK(base.pages()[0] == child.pages()[0]);  // untouched full pages are still shared
  CHECK(base.pages()[1] == child.pages()[1]);
  CHECK(base.pages()[2] != child.pages()[2]);  // the page both wrote was copied
  CHECK(pool->refs(base.pages()[0]) == 2);
  CHECK(pool->refs(base.pages()[2]) == 1);

  // the parent's earlier positions still produce what they did
  const std::int32_t next = 1;
  const Tensor again = m.forward(std::span<const std::int32_t>(&next, 1), base);
  const Tensor want_again = m.forward(std::span<const std::int32_t>(&next, 1), solo_a);
  CHECK(same_bits(again, want_again));

  child = KVCache(m.config(), 0, pool);  // dropping the child releases its references
  CHECK(pool->refs(base.pages()[0]) == 1);
}

TEST_CASE("truncating into a shared page then writing copies it") {
  const Model m = paged_model();
  const auto pool = pool_for(m, 4);
  KVCache a(m.config(), 0, pool);
  m.forward(toks(8, 6), a);
  KVCache b = a.fork();
  b.truncate(6);  // keeps both pages, the second only partly
  CHECK(b.pages().size() == 2);
  KVCache ref(m.config());
  m.forward(toks(6, 6), ref);
  const std::int32_t t = 5;
  const Tensor got = m.forward(std::span<const std::int32_t>(&t, 1), b);
  const Tensor want = m.forward(std::span<const std::int32_t>(&t, 1), ref);
  CHECK(same_bits(got, want));
  CHECK(a.pages()[1] != b.pages()[1]);
  b.truncate(3);  // drops the second page entirely
  CHECK(b.pages().size() == 1);
  CHECK(pool->refs(a.pages()[1]) == 1);
  a.clear();
  CHECK(a.pages().empty());
  CHECK(pool->pages_in_use() == 1);  // only b's first page remains, shared with nobody now
}

TEST_CASE("adopt_prefix and pool exhaustion leave caches consistent") {
  const Model m = paged_model();
  const auto pool = pool_for(m, 4, 3);
  KVCache a(m.config(), 0, pool);
  m.forward(toks(8, 7), a);  // two pages
  KVCache b(m.config(), 0, pool);
  b.adopt_prefix(a.pages());
  CHECK(b.length() == 8);
  CHECK(pool->refs(a.pages()[0]) == 2);
  CHECK_THROWS_AS(b.adopt_prefix(a.pages()), std::invalid_argument);  // not empty any more
  KVCache tiny(m.config(), 4, pool);
  CHECK_THROWS_AS(tiny.adopt_prefix(a.pages()), std::invalid_argument);  // longer than its capacity
  // a takes the third page; b then needs a page of its own for position 8 but the pool is full
  const std::int32_t t = 2;
  m.forward(std::span<const std::int32_t>(&t, 1), a);
  CHECK(pool->free_pages() == 0);
  CHECK_THROWS_AS(m.forward(std::span<const std::int32_t>(&t, 1), b), PoolExhausted);
  CHECK(b.length() == 8);        // unchanged
  CHECK(b.pages().size() == 2);
  a.clear();                     // frees one page that b does not share... and releases b's shared ones to one reference
  CHECK_NOTHROW(m.forward(std::span<const std::int32_t>(&t, 1), b));
  CHECK(b.length() == 9);
}

TEST_CASE("prefix index matches whole pages, keeps the longest path and evicts least recently used leaves") {
  const Model m = paged_model();
  const auto pool = pool_for(m, 2);
  PrefixIndex idx(*pool);
  const auto match = [&](std::vector<std::int32_t> t, std::size_t n) { return idx.match(t, n); };
  const auto make = [&](const std::vector<std::int32_t>& t) {
    KVCache c(m.config(), 0, pool);
    m.forward(t, c);
    idx.insert(t, c.pages());  // the cache dies, the index keeps the full pages
  };
  make({1, 2, 3, 4, 5});  // pages [1 2] [3 4]; the 5 is a partial page and is not indexed
  CHECK(idx.pages() == 2);
  CHECK(pool->pages_in_use() == 2);  // the partial page was released with the cache
  CHECK(match({1, 2, 3, 4, 9}, 10).size() == 2);
  CHECK(match({1, 2, 3, 4, 9}, 1).size() == 1);   // limit respected
  CHECK(match({1, 2, 3}, 10).size() == 1);        // [3] is not a full page
  CHECK(match({1, 2, 4, 3}, 10).size() == 1);     // order matters
  CHECK(match({2, 2, 3, 4}, 10).empty());
  CHECK(match({}, 10).empty());
  make({1, 2, 7, 8});  // branches after the first page
  CHECK(idx.pages() == 3);
  CHECK(match({1, 2, 7, 8}, 10).size() == 2);
  make({9, 9});
  CHECK(idx.pages() == 4);
  // Touch [1 2 7 8] and [9 9], leaving [1 2 3 4] least recently used.
  match({1, 2, 7, 8}, 10);
  match({9, 9}, 10);
  CHECK(idx.evictable_pages() == 4);
  CHECK(idx.evict_one());                          // evicts the leaf [3 4], not the inner node [1 2]
  CHECK(match({1, 2, 3, 4}, 10).size() == 1);
  CHECK(match({1, 2, 7, 8}, 10).size() == 2);
  // A page a cache is using is not evictable.
  KVCache holder(m.config(), 0, pool);
  holder.adopt_prefix(match({9, 9}, 10));
  CHECK(idx.evictable_pages() == 2);
  while (idx.evict_one()) {}
  CHECK(idx.pages() == 1);                         // only [9 9], held by `holder`
  CHECK(match({9, 9, 1}, 10).size() == 1);
  holder.clear();
  CHECK(idx.evict_one());
  CHECK(idx.pages() == 0);
  CHECK(pool->pages_in_use() == 0);
}

TEST_CASE("sharing prompt prefixes changes no output, only the work done") {
  const Model m = paged_model();
  struct Case { std::size_t page, batch; };
  for (Case c : {Case{2, 1}, Case{3, 3}, Case{4, 4}, Case{16, 2}}) {
    INFO("page " << c.page << " batch " << c.batch);
    std::mt19937 g(static_cast<unsigned>(c.page * 10 + c.batch));
    const auto stem = toks(9, 77);
    std::vector<Request> reqs;
    for (int i = 0; i < 8; ++i) {
      Request r;
      r.prompt = stem;
      r.prompt.resize(2 + g() % 8);  // stems of different lengths (2..9)
      for (std::size_t j = 0, n = g() % 5; j < n; ++j) r.prompt.push_back(std::int32_t(g() % 11));
      r.max_new = 1 + g() % 6;
      if (i % 2) r.sampling.temperature = 0.8f, r.sampling.seed = 100 + std::uint64_t(i);
      reqs.push_back(r);
    }
    std::vector<std::vector<std::int32_t>> want;
    for (const Request& r : reqs) {
      Sampler solo(r.sampling);
      want.push_back(generate(m, r.prompt, r.max_new, solo));
    }
    for (bool share : {false, true}) {
      Scheduler s(m, {c.batch, 8u << 20, 16, c.page, share});
      std::vector<RequestId> ids;
      for (const Request& r : reqs) ids.push_back(s.submit(r));
      const auto got = drain(s);
      for (std::size_t i = 0; i < reqs.size(); ++i) {
        INFO("request " << i << " share " << share);
        CHECK(got.at(ids[i]).tokens == want[i]);
      }
      CHECK(s.stats().kv_bytes_in_use == 0);
      if (share && c.batch == 1) CHECK(s.stats().prefix_hit_tokens > 0);  // one at a time: earlier prompts are indexed in time
      if (!share) { CHECK(s.stats().prefix_hit_tokens == 0); CHECK(s.stats().prefix_pages == 0); CHECK(s.stats().pool_pages_in_use == 0); }
      CHECK(s.stats().pool_pages_in_use == s.stats().prefix_pages);  // after draining, only the index holds pages
    }
  }
}

TEST_CASE("exact number of prompt positions reused") {
  const Model m = paged_model();
  Scheduler s(m, {2, 8u << 20, 16, 4, true});
  const auto a = toks(10, 31);
  s.submit({a, 2, {}});
  drain(s);
  CHECK(s.stats().prompt_tokens == 10);
  CHECK(s.stats().prefix_hit_tokens == 0);
  CHECK(s.stats().prefix_pages == 2);  // two full pages of 4; the last 2 positions are not a full page
  auto b = std::vector<std::int32_t>(a.begin(), a.begin() + 9);
  b.push_back((a[9] + 1) % 11);
  s.submit({b, 2, {}});
  drain(s);
  CHECK(s.stats().prefix_hit_tokens == 8);  // 9 shared tokens -> 2 whole pages
  // The same prompt again: never all of it, because the last prompt token must be computed to get logits.
  const auto c = toks(8, 32);
  s.submit({c, 2, {}});
  drain(s);
  const auto before = s.stats().prefix_hit_tokens;
  s.submit({c, 2, {}});
  drain(s);
  CHECK(s.stats().prefix_hit_tokens - before == 4);  // (8 - 1) / 4 = 1 page, not 2
}

TEST_CASE("a prefix computed once is not computed again: fewer rows go through the model") {
  const Model m = paged_model();
  const auto stem = toks(12, 41);
  auto run = [&](bool share) {
    Scheduler s(m, {1, 8u << 20, 16, 4, share});
    for (int i = 0; i < 4; ++i) {
      auto p = stem;
      p.push_back(std::int32_t(i));
      s.submit({p, 1, {}});
    }
    drain(s);
    return s.stats();
  };
  CHECK(run(false).prefix_hit_tokens == 0);
  CHECK(run(true).prefix_hit_tokens == 3 * 12);  // requests 2..4 reuse the three full pages of the stem
}

TEST_CASE("memory limits hold with sharing: eviction makes room, nothing runs out of pages") {
  const Model m = paged_model();
  const std::size_t page = 2;
  // 12 pages in total; a request of up to 16 positions needs up to 8 of them.
  const std::size_t bytes = 12 * 2 * 2 * 2 * page * 4 * sizeof(float);
  for (unsigned seed = 1; seed <= 6; ++seed) {
    std::mt19937 g(seed);
    Scheduler s(m, {3, bytes, 64, page, true});
    CHECK(s.kv_bytes_for(1, 1) == 2 * 2 * 2 * page * 4 * sizeof(float));
    std::vector<Request> reqs;
    std::map<RequestId, std::size_t> index;
    std::vector<std::vector<std::int32_t>> want;
    const auto stem = toks(16, 90 + seed);
    for (int i = 0; i < 25; ++i) {
      Request r;
      const std::size_t plen = 1 + g() % 12;
      r.prompt = (g() % 2) ? std::vector<std::int32_t>(stem.begin(), stem.begin() + std::ptrdiff_t(plen)) : toks(plen, 500 + unsigned(g() % 1000));
      r.max_new = 1 + g() % 4;
      Sampler solo(r.sampling);
      want.push_back(generate(m, r.prompt, r.max_new, solo));
      index[s.submit(r)] = want.size() - 1;
    }
    std::size_t peak_pages = 0;
    std::map<RequestId, Out> got;
    std::vector<Event> ev;
    for (int i = 0; i < 5000 && !s.idle(); ++i) {
      ev.clear();
      REQUIRE_NOTHROW(s.step(ev));  // PoolExhausted would surface here
      for (const Event& e : ev) {
        if (e.reason == FinishReason::None) got[e.id].tokens.push_back(e.token);
        else got[e.id].reason = e.reason;
      }
      peak_pages = std::max(peak_pages, s.stats().pool_pages_in_use);
    }
    REQUIRE(s.idle());
    CHECK(peak_pages <= 12);
    for (auto& [id, i] : index) CHECK(got.at(id).tokens == want[i]);
  }
}

TEST_CASE("cancelling a running request frees its pages but keeps the shared ones indexed") {
  const Model m = paged_model();
  Scheduler s(m, {2, 8u << 20, 16, 2, true});
  const RequestId a = s.submit({toks(7, 51), 8, {}});
  std::vector<Event> ev;
  s.step(ev);
  s.step(ev);
  CHECK(s.stats().running == 1);
  const std::size_t held = s.stats().pool_pages_in_use;
  CHECK(held >= 4);
  CHECK(s.cancel(a));
  s.step(ev);
  CHECK(s.stats().kv_bytes_in_use == 0);
  CHECK(s.stats().pool_pages_in_use == s.stats().prefix_pages);
  CHECK(s.stats().prefix_pages == 3);  // 7 prompt tokens, page 2: three full pages stay indexed
}

TEST_CASE("scheduler rejects a zero page size and a budget below one page") {
  const Model m = paged_model();
  CHECK_THROWS_AS(Scheduler(m, {1, 1u << 20, 4, 0, true}), std::invalid_argument);
  CHECK_THROWS_AS(Scheduler(m, {1, 100, 4, 4, true}), std::invalid_argument);
}

TEST_CASE("a cache refuses a pool of the wrong shape") {
  const Model m = paged_model();
  const Config& c = m.config();
  CHECK_THROWS_AS(KVCache(c, 0, std::make_shared<KVPool>(c.n_layers + 1, c.n_heads, c.head_dim(), 4)), std::invalid_argument);
  CHECK_THROWS_AS(KVCache(c, 0, std::make_shared<KVPool>(c.n_layers, c.n_heads, c.head_dim() + 1, 4)), std::invalid_argument);
}
