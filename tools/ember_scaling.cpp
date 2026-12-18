// Thread scaling of the forward pass on a randomly initialised model (speed does not depend on the weight values).
//   ember_scaling [--dim 512] [--layers 6] [--heads 8] [--ffn 1376] [--vocab 4096] [--prompt 128] [--decode 64] [--runs 5] [--threads 1,2,4]
// Prints one line per (quantization, thread count): decode ms per token and prefill ms, best of --runs.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../tests/random_model.hpp"
#include "ember/generate.hpp"
#include "ember/threads.hpp"

int main(int argc, char** argv) {
  try {
    Dims d;
    d.vocab = 4096; d.dim = 512; d.layers = 6; d.heads = 8; d.ffn = 1376; d.max_seq = 256;
    std::size_t prompt = 128, decode = 64, runs = 5;
    std::vector<std::size_t> threads = {1, 2, 4};
    if ((argc - 1) % 2 != 0) throw std::invalid_argument("every option needs a value");
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--dim") d.dim = std::stoul(v);
      else if (f == "--layers") d.layers = std::stoul(v);
      else if (f == "--heads") d.heads = std::stoul(v);
      else if (f == "--ffn") d.ffn = std::stoul(v);
      else if (f == "--vocab") d.vocab = std::stoul(v);
      else if (f == "--prompt") prompt = std::stoul(v);
      else if (f == "--decode") decode = std::stoul(v);
      else if (f == "--runs") runs = std::stoul(v);
      else if (f == "--threads") {
        threads.clear();
        std::stringstream ss(v);
        for (std::string t; std::getline(ss, t, ',');) threads.push_back(std::stoul(t));
      } else throw std::invalid_argument("unknown option " + f);
    }
    if (prompt + decode > d.max_seq) throw std::invalid_argument("prompt + decode must fit in 256 positions");
    const auto w = make_weights(d, 1);
    std::vector<std::int32_t> ids(prompt);
    for (std::size_t i = 0; i < prompt; ++i) ids[i] = static_cast<std::int32_t>((i * 7 + 3) % d.vocab);
    std::printf("hardware_threads=%zu dim=%zu layers=%zu heads=%zu ffn=%zu vocab=%zu prompt=%zu decode=%zu\n",
                ember::hardware_threads(), d.dim, d.layers, d.heads, d.ffn, d.vocab, prompt, decode);
    for (int bits : {0, 8, 4}) {
      const auto model = write_and_load(make_file(d, w), "scaling", ember::QuantOptions{bits, 32});
      double base_decode = 0, base_prefill = 0;
      for (std::size_t n : threads) {
        ember::set_num_threads(n);
        double best_prefill = 1e30, best_decode = 1e30;
        for (std::size_t r = 0; r < runs; ++r) {
          auto t0 = std::chrono::steady_clock::now();
          ember::KVCache cache(model.config(), prompt + decode);
          model.forward(ids, cache);
          auto t1 = std::chrono::steady_clock::now();
          for (std::size_t s = 0; s < decode; ++s) {
            const std::int32_t tok = static_cast<std::int32_t>((s * 13 + 5) % d.vocab);
            model.forward(std::span<const std::int32_t>(&tok, 1), cache);
          }
          auto t2 = std::chrono::steady_clock::now();
          best_prefill = std::min(best_prefill, std::chrono::duration<double>(t1 - t0).count() * 1e3);
          best_decode = std::min(best_decode, std::chrono::duration<double>(t2 - t1).count() * 1e3 / double(decode));
        }
        if (base_decode == 0) { base_decode = best_decode; base_prefill = best_prefill; }
        std::printf("quant=%d threads=%zu decode_ms_per_token=%.3f decode_speedup=%.2f prefill_ms=%.1f prefill_speedup=%.2f\n",
                    bits, n, best_decode, base_decode / best_decode, best_prefill, base_prefill / best_prefill);
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
