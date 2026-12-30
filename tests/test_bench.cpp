#include <catch2/catch_test_macros.hpp>
#include <stdexcept>

#include "ember/threads.hpp"

#include "../bench/bench.hpp"

TEST_CASE("summarize gives the median, min and max") {
  auto s = bench::summarize({5, 1, 3});
  REQUIRE(s.median == 3); REQUIRE(s.min == 1); REQUIRE(s.max == 5);
  s = bench::summarize({4, 1, 2, 10});  // even count: mean of the middle two
  REQUIRE(s.median == 3); REQUIRE(s.min == 1); REQUIRE(s.max == 10);
  s = bench::summarize({7});
  REQUIRE(s.median == 7); REQUIRE(s.min == 7); REQUIRE(s.max == 7);
  REQUIRE_THROWS_AS(bench::summarize({}), std::invalid_argument);
}

TEST_CASE("interleaved runs the functions in turn and summarises each separately") {
  std::string order;
  int a = 0, b = 100;
  const auto r = bench::interleaved({[&] { order += 'a'; return double(++a); }, [&] { order += 'b'; return double(--b); }}, 3);
  REQUIRE(order == "ababab");
  REQUIRE(r.size() == 2);
  REQUIRE(r[0].median == 2); REQUIRE(r[0].min == 1); REQUIRE(r[0].max == 3);
  REQUIRE(r[1].median == 98); REQUIRE(r[1].min == 97); REQUIRE(r[1].max == 99);
  REQUIRE_THROWS_AS(bench::interleaved({[] { return 0.0; }}, 0), std::invalid_argument);
}

TEST_CASE("every section runs on a tiny model and every correctness check passes") {
  bench::Config cfg;
  cfg.dims.vocab = 50; cfg.dims.dim = 32; cfg.dims.layers = 3; cfg.dims.heads = 2; cfg.dims.ffn = 64; cfg.dims.max_seq = 64;
  cfg.draft_layers = 1; cfg.prompt = 8; cfg.decode = 6; cfg.rounds = 1; cfg.threads = {1, 2, 3};
  cfg.spec_k = {1, 3}; cfg.requests = 5; cfg.request_prompt = 4; cfg.request_new = 6; cfg.batch_sizes = {1, 3};
  cfg.long_prompt = 30; cfg.runners = 2; cfg.runner_new = 10; cfg.chunk_sizes = {0, 4, 11};
  const auto rep = bench::run(cfg, bench::all_sections());
  for (const auto& f : rep.failed_checks) INFO(f);
  REQUIRE(rep.ok());
  for (const char* heading : {"## Kernels", "## KV cache", "## Quantization", "## Threads", "## Speculative decoding", "## Continuous batching", "## Chunked prompt processing"})
    REQUIRE(rep.markdown.find(heading) != std::string::npos);
  REQUIRE(rep.markdown.find("FAILED") == std::string::npos);
  // Each speculative row (3 drafts x 2 k values) and each batch size reports its own check.
  std::size_t checks = 0;
  for (auto p = rep.markdown.find("- passed:"); p != std::string::npos; p = rep.markdown.find("- passed:", p + 1)) ++checks;
  REQUIRE(checks >= 6 + 2 + 1 + 1 + 2 + 3);
}

TEST_CASE("run rejects an unknown section before doing any work, and oversized requests") {
  bench::Config cfg;
  cfg.dims.max_seq = 16; cfg.rounds = 1;
  REQUIRE_THROWS_AS(bench::run(cfg, {"kvcache", "nonsense"}), std::invalid_argument);
  cfg.request_prompt = 10; cfg.request_new = 10;
  REQUIRE_THROWS_AS(bench::run(cfg, {"batching"}), std::invalid_argument);
}

TEST_CASE("the thread table needs a one-thread baseline, and run restores the thread count") {
  bench::Config cfg;
  cfg.rounds = 1; cfg.threads = {2, 4};
  REQUIRE_THROWS_AS(bench::run(cfg, {"threads"}), std::invalid_argument);
  ember::set_num_threads(2);
  cfg.threads = {1, 2}; cfg.dims.max_seq = 32; cfg.prompt = 4; cfg.decode = 3;
  bench::run(cfg, {"threads"});
  REQUIRE(ember::num_threads() == 2);
  ember::set_num_threads(1);
}
