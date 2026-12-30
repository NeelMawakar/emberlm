// Measures one model configuration: weight memory, perplexity on held-out text, and greedy decoding speed.
//   ember_eval MODEL.emb TOKENIZER.bin TEXT.txt [--quant 0|8|4] [--group 32] [--window 64] [--decode 96] [--runs 5]
// The held-out text is the last 5% of TEXT's tokens, the same split reference/build.py leaves out of training.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <cstring>

#include "ember/threads.hpp"
#include "ember/eval.hpp"
#include "ember/generate.hpp"
#include "ember/tokenizer.hpp"

// Resident set size in KiB from /proc (Linux), -1 if unavailable.
static long resident_kb() {
  std::ifstream f("/proc/self/status");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("VmRSS:", 0) == 0) return std::stol(line.substr(6));
  return -1;
}

int main(int argc, char** argv) {
  if (argc < 4 || (argc - 4) % 2 != 0) {
    std::cerr << "usage: ember_eval MODEL.emb TOKENIZER.bin TEXT [--quant 0|8|4] [--verify 0|1] [--int-act 0|1] [--group G] [--window W] [--decode N] [--runs R] [--threads N]\n";
    return 2;
  }
  try {
    ember::QuantOptions q;
    std::size_t window = 64, decode = 96, runs = 5;
    for (int i = 4; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--quant") q.bits = std::stoi(v);
      else if (f == "--group") q.group = std::stoul(v);
      else if (f == "--verify") q.verify = std::stoi(v) != 0;
      else if (f == "--int-act") q.int_activations = std::stoi(v) != 0;
      else if (f == "--window") window = std::stoul(v);
      else if (f == "--decode") decode = std::stoul(v);
      else if (f == "--runs") runs = std::stoul(v);
      else if (f == "--threads") ember::set_num_threads(std::stoul(v));
      else throw std::invalid_argument("unknown option " + f);
    }
    const auto model = ember::Model::load(argv[1], q);
    const long rss_after_load = resident_kb();
    const auto tok = ember::Tokenizer::load(argv[2]);
    std::ifstream in(argv[3], std::ios::binary);
    if (!in) throw std::runtime_error("cannot read text file");
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto ids = tok.encode(text);
    const std::size_t n_val = ids.size() / 20;
    const auto held_out = std::span<const std::int32_t>(ids).last(n_val);
    const auto p = ember::perplexity(model, held_out, window);

    // Decode speed: greedy, one token at a time through the KV cache, best of `runs`.
    const auto prompt = tok.encode("First Citizen:\n");
    double best = 1e30;
    for (std::size_t r = 0; r < runs; ++r) {
      ember::Sampler greedy(ember::SamplerConfig{});
      const auto t0 = std::chrono::steady_clock::now();
      const auto out = ember::generate(model, prompt, decode, greedy);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      best = std::min(best, s / double(out.size()));
    }
    std::printf("quant=%d group=%zu weight_bytes=%zu perplexity=%.3f nll=%.4f scored_tokens=%zu ms_per_token=%.3f tokens_per_s=%.1f rss_after_load_kb=%ld rss_end_kb=%ld\n",
                model.quant().bits, model.quant().group, model.weight_bytes(), p.perplexity, p.mean_nll, p.tokens, best * 1e3, 1.0 / best, rss_after_load, resident_kb());
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
