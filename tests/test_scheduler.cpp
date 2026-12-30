#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <map>

#include "ember/generate.hpp"
#include "ember/scheduler.hpp"
#include "random_model.hpp"

using namespace ember;

namespace {
Model small_model(unsigned seed = 9) { return write_and_load(make_file(Dims{}, make_weights(Dims{}, seed)), "sched" + std::to_string(seed)); }

std::vector<std::int32_t> ids(std::size_t n, unsigned seed, std::size_t vocab = 11) {
  std::mt19937 g(seed);
  std::vector<std::int32_t> v(n);
  for (auto& x : v) x = std::int32_t(g() % vocab);
  return v;
}

struct Result {
  std::vector<std::int32_t> tokens;
  FinishReason reason = FinishReason::None;
  int finish_events = 0;
};

// Runs the scheduler dry, collecting per-request output.
std::map<RequestId, Result> drain(Scheduler& s, std::size_t max_steps = 1000) {
  std::map<RequestId, Result> r;
  std::vector<Event> ev;
  for (std::size_t i = 0; i < max_steps && !s.idle(); ++i) {
    ev.clear();
    s.step(ev);
    for (const Event& e : ev) {
      if (e.reason == FinishReason::None) r[e.id].tokens.push_back(e.token);
      else { r[e.id].reason = e.reason; ++r[e.id].finish_events; }
    }
  }
  REQUIRE(s.idle());
  return r;
}
}  // namespace

TEST_CASE("forward_batch rows equal single-sequence forward") {
  const Model m = small_model();
  const std::size_t V = m.config().vocab;
  // three sequences with different lengths
  std::vector<KVCache> a, b;
  const std::size_t lens[3] = {1, 5, 9};
  for (int i = 0; i < 3; ++i) {
    a.emplace_back(m.config());
    b.emplace_back(m.config());
    const auto p = ids(lens[i], 20 + unsigned(i));
    m.forward(p, a.back());
    m.forward(p, b.back());
  }
  for (int step = 0; step < 4; ++step) {
    std::vector<Model::BatchItem> items;
    for (int i = 0; i < 3; ++i) items.push_back({&a[std::size_t(i)], std::int32_t((step * 3 + i) % int(V))});
    const Tensor got = m.forward_batch(items);
    for (int i = 0; i < 3; ++i) {
      const std::int32_t t[1] = {items[std::size_t(i)].token};
      const Tensor want = m.forward(t, b[std::size_t(i)]);
      REQUIRE(a[std::size_t(i)].length() == b[std::size_t(i)].length());
      for (std::size_t c = 0; c < V; ++c)
        REQUIRE(std::fabs(got.data()[std::size_t(i) * V + c] - want.data()[c]) <= 1e-6 + 1e-5 * std::fabs(want.data()[c]));
    }
  }
}

TEST_CASE("forward_batch rejects bad input and leaves caches untouched") {
  const Model m = small_model();
  KVCache c1(m.config()), c2(m.config(), 2);
  using BI = Model::BatchItem;
  CHECK_THROWS_AS(m.forward_batch({}), std::invalid_argument);
  const BI nul[] = {{nullptr, 1}};
  CHECK_THROWS_AS(m.forward_batch(nul), std::invalid_argument);
  const BI dup[] = {{&c1, 1}, {&c1, 2}};
  CHECK_THROWS_AS(m.forward_batch(dup), std::invalid_argument);
  const BI bad[] = {{&c1, 1}, {&c2, 99}};
  CHECK_THROWS_AS(m.forward_batch(bad), std::invalid_argument);
  const std::int32_t two[2] = {1, 2};
  m.forward(two, c2);  // c2 is now full
  const BI full[] = {{&c1, 1}, {&c2, 3}};
  CHECK_THROWS_AS(m.forward_batch(full), std::invalid_argument);
  CHECK(c1.length() == 0);
  CHECK(c2.length() == 2);
}

TEST_CASE("batched output is identical to running each request alone, whatever the arrival order") {
  const Model m = small_model();
  struct Spec { std::size_t plen, max_new; SamplerConfig sc; };
  const std::vector<Spec> specs = {{3, 6, {0.0f, 1.0f, 0}}, {7, 4, {0.9f, 0.9f, 5}}, {1, 8, {0.0f, 1.0f, 0}},
                                   {5, 1, {1.2f, 1.0f, 7}}, {2, 10, {0.7f, 0.5f, 11}}};
  for (std::size_t batch : {1u, 2u, 8u}) {
    Scheduler s(m, {batch, 8u << 20, 16});
    std::vector<RequestId> rid;
    std::vector<std::vector<std::int32_t>> want;
    for (std::size_t i = 0; i < specs.size(); ++i) {
      const auto p = ids(specs[i].plen, 100 + unsigned(i));
      Sampler solo(specs[i].sc);
      want.push_back(generate(m, p, specs[i].max_new, solo));
      rid.push_back(s.submit({p, specs[i].max_new, specs[i].sc}));
    }
    const auto got = drain(s);
    for (std::size_t i = 0; i < specs.size(); ++i) {
      INFO("batch " << batch << " request " << i);
      CHECK(got.at(rid[i]).tokens == want[i]);
      CHECK(got.at(rid[i]).reason == FinishReason::Length);
      CHECK(got.at(rid[i]).finish_events == 1);
    }
    CHECK(s.stats().kv_bytes_in_use == 0);
  }
}

TEST_CASE("a request joins a running batch and a short one leaves early") {
  const Model m = small_model();
  Scheduler s(m, {4, 8u << 20, 16});
  std::vector<Event> ev;
  const RequestId longer = s.submit({ids(2, 1), 12, {}});
  for (int i = 0; i < 3; ++i) s.step(ev);
  CHECK(s.stats().running == 1);
  const RequestId shorter = s.submit({ids(2, 2), 2, {}});
  ev.clear();
  s.step(ev);  // decodes `longer`, prefills `shorter`
  CHECK(s.stats().running == 2);
  bool finished_shorter = false;
  for (int i = 0; i < 3 && !finished_shorter; ++i) {
    ev.clear();
    s.step(ev);
    for (auto& e : ev) if (e.id == shorter && e.reason == FinishReason::Length) finished_shorter = true;
  }
  CHECK(finished_shorter);
  CHECK(s.stats().running == 1);  // the long one is still going
  const auto rest = drain(s);
  CHECK(rest.at(longer).reason == FinishReason::Length);
  // while both ran, a decode step carried two rows: rows > number of decode steps
  CHECK(s.stats().decode_rows > s.stats().steps - 2);
}

TEST_CASE("cancel frees memory at once and reports once") {
  const Model m = small_model();
  Scheduler s(m, {4, 8u << 20, 16});
  const RequestId a = s.submit({ids(3, 1), 10, {}}), b = s.submit({ids(3, 2), 10, {}});
  std::vector<Event> ev;
  for (int i = 0; i < 3; ++i) s.step(ev);
  REQUIRE(s.stats().running == 2);
  const std::size_t both = s.stats().kv_bytes_in_use;
  CHECK(s.cancel(a));
  CHECK(s.stats().kv_bytes_in_use == both / 2);
  CHECK_FALSE(s.cancel(a));
  CHECK_FALSE(s.cancel(9999));
  ev.clear();
  s.step(ev);
  int cancelled = 0;
  for (auto& e : ev) {
    if (e.id == a) { CHECK(e.reason == FinishReason::Cancelled); ++cancelled; }
  }
  CHECK(cancelled == 1);
  const auto r = drain(s);
  CHECK(r.at(b).tokens.size() + 4 >= 10);  // b was not disturbed (some tokens were delivered before drain)
  CHECK(r.count(a) == 0);
}

TEST_CASE("cancelling a waiting request never starts it") {
  const Model m = small_model();
  Scheduler s(m, {1, 8u << 20, 16});
  s.submit({ids(2, 1), 5, {}});
  const RequestId w = s.submit({ids(2, 2), 5, {}});
  std::vector<Event> ev;
  s.step(ev);
  CHECK(s.stats().waiting == 1);
  CHECK(s.cancel(w));
  CHECK(s.stats().waiting == 0);
  const auto r = drain(s);
  CHECK(r.at(w).tokens.empty());
  CHECK(r.at(w).reason == FinishReason::Cancelled);
}

TEST_CASE("the memory budget is never exceeded and requests wait their turn") {
  const Model m = small_model();
  Scheduler probe(m, {8, 8u << 20, 16});
  const std::size_t one = probe.kv_bytes_for(4, 6);
  Scheduler s(m, {8, one * 2 + one / 2, 16});  // room for two such requests, not three
  std::vector<RequestId> r;
  for (unsigned i = 0; i < 5; ++i) r.push_back(s.submit({ids(4, i), 6, {}}));
  std::vector<Event> ev;
  std::size_t peak_running = 0;
  while (!s.idle()) {
    ev.clear();
    s.step(ev);
    CHECK(s.stats().kv_bytes_in_use <= one * 2 + one / 2);
    peak_running = std::max(peak_running, s.stats().running);
  }
  CHECK(peak_running == 2);
  CHECK(s.stats().peak_kv_bytes == one * 2);
  CHECK(s.stats().tokens == 30);
}

TEST_CASE("submit validation") {
  const Model m = small_model();
  Scheduler s(m, {2, 1u << 20, 2});
  CHECK_THROWS_AS(s.submit({{}, 4, {}}), std::invalid_argument);
  CHECK_THROWS_AS(s.submit({ids(17, 1), 4, {}}), std::invalid_argument);  // max_seq is 16
  CHECK_THROWS_AS(s.submit({{99}, 4, {}}), std::invalid_argument);
  CHECK_THROWS_AS(s.submit({{1}, 0, {}}), std::invalid_argument);
  CHECK_THROWS_AS(s.submit({{1}, 4, {-1.0f, 1.0f, 0}}), std::invalid_argument);
  CHECK_NOTHROW(s.submit({{1}, 4, {}}));
}

TEST_CASE("queue limit and oversize requests") {
  const Model m = small_model();
  Scheduler s(m, {1, 1u << 20, 2});
  s.submit({{1}, 4, {}});
  s.submit({{1}, 4, {}});
  CHECK_THROWS_AS(s.submit({{1}, 4, {}}), QueueFull);
  std::vector<Event> ev;
  s.step(ev);  // one moves to running, one slot frees
  CHECK_NOTHROW(s.submit({{1}, 4, {}}));
  Scheduler tiny(m, {1, Scheduler(m, {1, 1u << 20, 1, 2}).kv_bytes_for(1, 1) * 3, 4, 2});  // three pages of two positions
  CHECK_THROWS_AS(tiny.submit({ids(10, 1), 5, {}}), TooLarge);
  CHECK_THROWS_AS(Scheduler(m, {0, 1u << 20, 1}), std::invalid_argument);
  CHECK_THROWS_AS(Scheduler(m, {1, 10, 1}), std::invalid_argument);
}

TEST_CASE("a request that hits max_seq ends with ContextFull") {
  const Model m = small_model();  // max_seq 16
  Scheduler s(m, {2, 8u << 20, 4});
  const RequestId a = s.submit({ids(12, 3), 20, {}});
  const RequestId b = s.submit({ids(16, 4), 5, {}});  // prompt fills the context: one token only
  const auto r = drain(s);
  CHECK(r.at(a).reason == FinishReason::ContextFull);
  CHECK(r.at(a).tokens.size() == 5);  // positions 12..16 -> 16 stored, the 5th token is never fed back
  CHECK(r.at(b).reason == FinishReason::ContextFull);
  CHECK(r.at(b).tokens.size() == 1);
  Sampler solo({});
  CHECK(r.at(a).tokens == generate(m, ids(12, 3), 20, solo));
}

TEST_CASE("chunked prefill gives the same tokens as one-shot prefill") {
  const Model m = small_model();
  struct Spec { std::size_t plen, max_new; SamplerConfig sc; };
  const std::vector<Spec> specs = {{12, 4, {0.0f, 1.0f, 0}}, {3, 6, {0.9f, 0.9f, 5}}, {9, 3, {0.0f, 1.0f, 0}},
                                   {15, 1, {1.2f, 1.0f, 7}}, {1, 8, {0.7f, 0.5f, 11}}, {12, 4, {0.0f, 1.0f, 0}}};
  for (bool sharing : {false, true})
    for (std::size_t chunk : {1u, 2u, 3u, 5u, 16u, 100u}) {
      SchedulerConfig cfg{4, 8u << 20, 16};
      cfg.page_size = 4;
      cfg.prefix_sharing = sharing;
      cfg.prefill_chunk = chunk;
      Scheduler s(m, cfg);
      std::vector<RequestId> rid;
      std::vector<std::vector<std::int32_t>> want;
      for (std::size_t i = 0; i < specs.size(); ++i) {
        // request 5 repeats request 0's prompt, so with sharing on it starts from shared pages
        const auto p = ids(specs[i].plen, 300 + unsigned(i == 5 ? 0 : i));
        Sampler solo(specs[i].sc);
        want.push_back(generate(m, p, specs[i].max_new, solo));
        rid.push_back(s.submit({p, specs[i].max_new, specs[i].sc}));
      }
      const auto got = drain(s);
      for (std::size_t i = 0; i < specs.size(); ++i) {
        INFO("sharing " << sharing << " chunk " << chunk << " request " << i);
        CHECK(got.at(rid[i]).tokens == want[i]);
        CHECK(got.at(rid[i]).finish_events == 1);
      }
      CHECK(s.stats().kv_bytes_in_use == 0);
      CHECK(s.stats().prefilling == 0);
      if (sharing) CHECK(s.stats().prefix_hit_tokens > 0);
    }
}

TEST_CASE("a long prompt is spread over steps while running requests keep decoding") {
  const Model m = small_model();
  SchedulerConfig cfg{4, 8u << 20, 16};
  cfg.prefill_chunk = 4;
  Scheduler s(m, cfg);
  std::vector<Event> ev;
  const RequestId runner = s.submit({ids(2, 1), 14, {}});
  s.step(ev);  // runner prefilled (one chunk) and has its first token
  const RequestId big = s.submit({ids(15, 2), 2, {}});
  std::size_t steps_to_first = 0;
  bool seen = false;
  while (!seen && steps_to_first < 20) {
    ev.clear();
    s.step(ev);
    ++steps_to_first;
    int runner_tokens = 0;
    for (const Event& e : ev) {
      if (e.id == runner && e.reason == FinishReason::None) ++runner_tokens;
      if (e.id == big && e.reason == FinishReason::None) seen = true;
    }
    if (!seen) CHECK(s.stats().prefilling == 1);
    CHECK(runner_tokens == 1);  // decoding is never skipped while the prompt is being computed
  }
  CHECK(steps_to_first == 4);  // ceil(15 / 4) chunks
  CHECK(s.stats().prefill_chunks == 1 + 4);
}

TEST_CASE("cancelling a request in the middle of its prefill frees its memory") {
  const Model m = small_model();
  SchedulerConfig cfg{4, 8u << 20, 16};
  cfg.prefill_chunk = 3;
  Scheduler s(m, cfg);
  std::vector<Event> ev;
  const RequestId id = s.submit({ids(14, 4), 2, {}});
  CHECK(s.step(ev));  // a non-final chunk is work even though it emits no event
  CHECK(ev.empty());
  REQUIRE(s.stats().prefilling == 1);
  CHECK(s.stats().kv_bytes_in_use > 0);
  CHECK(s.stats().prompt_tokens == 0);  // not counted until fully computed
  CHECK_FALSE(s.idle());
  CHECK(s.cancel(id));
  CHECK_FALSE(s.cancel(id));
  CHECK(s.stats().kv_bytes_in_use == 0);
  ev.clear();
  s.step(ev);
  REQUIRE(ev.size() == 1);
  CHECK(ev[0].id == id);
  CHECK(ev[0].reason == FinishReason::Cancelled);
  CHECK(s.idle());
  CHECK(s.stats().pool_pages_in_use == 0);
  // the scheduler still works afterwards
  const RequestId next = s.submit({ids(5, 5), 3, {}});
  CHECK(drain(s).at(next).tokens.size() == 3);
}

TEST_CASE("a prompt being prefilled counts toward the batch limit, and a tight budget is respected with chunking") {
  const Model m = small_model();
  SchedulerConfig cfg{1, 8u << 20, 16};
  cfg.prefill_chunk = 2;
  Scheduler s(m, cfg);
  const RequestId a = s.submit({ids(8, 6), 2, {}});
  const RequestId b = s.submit({ids(8, 7), 2, {}});
  std::vector<Event> ev;
  s.step(ev);
  CHECK(s.stats().prefilling == 1);
  CHECK(s.stats().waiting == 1);  // b cannot start: the one slot is taken
  const auto got = drain(s);
  CHECK(got.at(a).tokens.size() == 2);
  CHECK(got.at(b).tokens.size() == 2);

  // A budget of exactly one request's pages: the second waits for the first, with chunking on.
  SchedulerConfig tight{4, 0, 16};
  tight.page_size = 4;
  tight.prefill_chunk = 3;
  {
    Scheduler probe(m, SchedulerConfig{4, 8u << 20, 16, 4});
    tight.kv_budget_bytes = probe.kv_bytes_for(10, 3);
  }
  Scheduler t(m, tight);
  t.submit({ids(10, 8), 3, {}});
  t.submit({ids(10, 9), 3, {}});
  std::size_t guard = 0;
  while (!t.idle() && guard++ < 200) {
    ev.clear();
    t.step(ev);
    CHECK(t.stats().kv_bytes_in_use <= tight.kv_budget_bytes);
    CHECK(t.stats().running + t.stats().prefilling <= 1);
  }
  CHECK(t.idle());
  CHECK(t.stats().peak_kv_bytes <= tight.kv_budget_bytes);
}
