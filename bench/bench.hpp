#pragma once
// Benchmarks for every technique in the engine, on randomly initialised models (speed does not depend on weight values,
// but acceptance rates and perplexity do, so those are only reported where they are meaningful; see README).
// Each section also checks a correctness property (e.g. cached output == uncached output) and the run fails if one breaks.
#include <functional>
#include <string>
#include <vector>

#include "../tests/random_model.hpp"

namespace bench {

struct Config {
  Dims dims;                            // the target model
  std::size_t draft_layers = 2;         // layers kept by the "first layers of the target" draft model
  std::size_t prompt = 64, decode = 32;
  std::size_t rounds = 5;               // timing rounds; configurations are interleaved within each round
  std::vector<std::size_t> threads = {1, 2, 4};
  std::vector<std::size_t> spec_k = {1, 2, 4};
  std::size_t requests = 16, request_prompt = 16, request_new = 32;  // batching section
  std::vector<std::size_t> batch_sizes = {1, 4, 8};
  std::size_t long_prompt = 192, runners = 3, runner_new = 48;  // chunking section: a long prompt arrives while `runners` requests decode
  std::vector<std::size_t> chunk_sizes = {0, 16, 48, 96};          // prefill chunk sizes to compare (0 = whole prompt in one step)
};

// Median, min and max of repeated measurements.
struct Summary { double median = 0, min = 0, max = 0; };
Summary summarize(std::vector<double> samples);  // throws std::invalid_argument if empty

// Runs every function `rounds` times in turn (f0 f1 f2 f0 f1 f2 ...), so slow drift on a shared machine hits all of them
// alike. `warmup` extra rounds run first and are discarded (page faults, thread start-up). Each function returns one measurement (e.g. milliseconds per token).
std::vector<Summary> interleaved(const std::vector<std::function<double()>>& fns, std::size_t rounds, std::size_t warmup = 0);

struct Report {
  std::string markdown;
  std::vector<std::string> failed_checks;  // empty when every correctness check passed
  bool ok() const { return failed_checks.empty(); }
};

// Sections: "kernels", "kvcache", "quant", "threads", "speculative", "batching", "chunking".
std::vector<std::string> all_sections();
Report run(const Config& cfg, const std::vector<std::string>& sections);

}  // namespace bench
