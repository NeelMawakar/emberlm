// Speculative decoding benchmark:
//   ember_spec TARGET.emb DRAFT.emb TOKENIZER.bin [--k 1,2,4,8] [--n 128] [--runs 7] [--draft-quant 0|8|4] [--threads N]
// For each prompt (four fixed Shakespeare prompts) it decodes greedily with the target alone and
// with the draft helping, checks that the tokens are identical, and prints acceptance rate and speed (best of --runs).
#include <algorithm>
#include <chrono>
#include <iostream>
#include <sstream>
#include <string>

#include "ember/generate.hpp"
#include "ember/speculative.hpp"
#include "ember/threads.hpp"
#include "ember/tokenizer.hpp"

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: ember_spec TARGET.emb DRAFT.emb TOKENIZER.bin [--k 1,2,4,8] [--n N] [--runs R] [--draft-quant B] [--threads N]\n";
    return 2;
  }
  try {
    std::vector<std::size_t> ks{1, 2, 3, 4, 6, 8};
    std::size_t n = 128, runs = 7;
    int dq = 0;
    if ((argc - 4) % 2 != 0) throw std::invalid_argument("every option needs a value");
    for (int i = 4; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--k") {
        ks.clear();
        std::stringstream ss(v);
        for (std::string t; std::getline(ss, t, ',');) ks.push_back(std::stoul(t));
      } else if (f == "--n") n = std::stoul(v);
      else if (f == "--runs") runs = std::stoul(v);
      else if (f == "--draft-quant") dq = std::stoi(v);
      else if (f == "--threads") ember::set_num_threads(std::stoul(v));
      else throw std::invalid_argument("unknown option " + f);
    }
    if (n < 2 || runs < 1) throw std::invalid_argument("--n must be at least 2 and --runs at least 1");
    const auto target = ember::Model::load(argv[1]);
    const auto draft = ember::Model::load(argv[2], {dq, 32});
    const auto tok = ember::Tokenizer::load(argv[3]);
    const char* prompts[] = {"ROMEO:\nWhat light through yonder", "First Citizen:\nBefore we proceed any further, hear me speak.",
                             "KING HENRY:\nOnce more unto the breach,", "To be, or not to be,"};
    std::cout << "k,prompt,plain_tok_s,spec_tok_s,speedup,acceptance,tokens_per_round,identical\n";
    for (std::size_t k : ks)
      for (std::size_t p = 0; p < 4; ++p) {
        const auto prompt = tok.encode(prompts[p]);
        if (prompt.size() + 1 >= std::min(target.config().max_seq, draft.config().max_seq)) throw std::invalid_argument("prompt does not fit the context");
        double best_plain = 1e30, best_spec = 1e30;
        std::vector<std::int32_t> a, b;
        ember::SpecStats st;
        for (std::size_t r = 0; r < runs; ++r) {  // interleaved so that machine noise hits both alike
          ember::Sampler greedy({});
          auto t0 = Clock::now();
          a = ember::generate(target, prompt, n, greedy);
          best_plain = std::min(best_plain, secs(t0));
          t0 = Clock::now();
          b = ember::generate_speculative(target, draft, prompt, n, k, &st);
          best_spec = std::min(best_spec, secs(t0));
        }
        std::cout << k << "," << p << "," << double(a.size()) / best_plain << "," << double(b.size()) / best_spec << "," << best_plain / best_spec << ","
                  << st.acceptance_rate() << "," << (st.rounds ? double(b.size() - 1) / double(st.rounds) : 0.0) << "," << (a == b ? "yes" : "NO") << "\n";
        if (a != b) return 1;
      }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
