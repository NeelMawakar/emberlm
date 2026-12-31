// Generates JSON that fits a schema and reports what the constraint costs per token.
//   ember_json TOKENIZER.bin SCHEMA.json [--model M.emb] [--prompt TEXT] [--n 200] [--temp 0.8] [--top-p 0.95] [--seed 1]
//              [--no-cache 1] [--runs 3] [--dim 512] [--layers 6] [--heads 8] [--ffn 1376] [--threads N]
// Without --model a randomly initialised model with the tokenizer's vocabulary is used: speed does not depend on the weight
// values, but the text it produces is only random valid JSON. Run 1 starts with an empty cache; later runs reuse it.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../tests/random_model.hpp"
#include "ember/structured.hpp"
#include "ember/threads.hpp"
#include "ember/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 3 || (argc - 3) % 2 != 0) {
    std::cerr << "usage: ember_json TOKENIZER.bin SCHEMA.json [--model M.emb] [--prompt T] [--n N] [--temp T] [--top-p P] [--seed S] [--no-cache 0|1] [--runs R]\n"
                 "                  [--dim D] [--layers L] [--heads H] [--ffn F] [--threads N]\n";
    return 2;
  }
  try {
    std::string model_path, prompt = "Reply:";
    std::size_t n = 200, runs = 3;
    bool cache = true;
    ember::SamplerConfig sc;
    sc.temperature = 0.8f;
    sc.top_p = 0.95f;
    Dims d;
    d.dim = 512; d.layers = 6; d.heads = 8; d.ffn = 1376; d.max_seq = 512;
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--model") model_path = v;
      else if (f == "--prompt") prompt = v;
      else if (f == "--n") n = std::stoul(v);
      else if (f == "--temp") sc.temperature = std::stof(v);
      else if (f == "--top-p") sc.top_p = std::stof(v);
      else if (f == "--seed") sc.seed = std::stoull(v);
      else if (f == "--no-cache") cache = std::stoi(v) == 0;
      else if (f == "--runs") runs = std::stoul(v);
      else if (f == "--dim") d.dim = std::stoul(v);
      else if (f == "--layers") d.layers = std::stoul(v);
      else if (f == "--heads") d.heads = std::stoul(v);
      else if (f == "--ffn") d.ffn = std::stoul(v);
      else if (f == "--threads") ember::set_num_threads(std::stoul(v));
      else throw std::invalid_argument("unknown option " + f);
    }
    const auto tok = ember::Tokenizer::load(argv[1]);
    std::ifstream sf(argv[2]);
    if (!sf) throw std::runtime_error(std::string("cannot read ") + argv[2]);
    std::stringstream ss;
    ss << sf.rdbuf();
    d.vocab = tok.vocab_size();
    const ember::Model model = model_path.empty() ? write_and_load(make_file(d, make_weights(d, 1)), "ember_json") : ember::Model::load(model_path);
    if (model.config().vocab != tok.vocab_size()) throw std::invalid_argument("tokenizer and model vocabulary sizes differ");

    ember::Grammar grammar = ember::Grammar::from_schema(ss.str());
    std::vector<std::string> vocab;
    for (std::size_t i = 0; i < tok.vocab_size(); ++i) vocab.push_back(tok.token_bytes(std::int32_t(i)));
    ember::TokenMasker masker(grammar, vocab, tok.special_id(), cache);
    std::printf("vocabulary %zu tokens, trie %zu nodes, grammar %zu NFA states, cache %s\n", masker.vocab_size(), masker.trie_nodes(),
                grammar.nfa_states(), cache ? "on" : "off");
    const auto ids = tok.encode(prompt);
    for (std::size_t r = 0; r < runs; ++r) {
      ember::Sampler sampler(sc);
      ember::StructuredStats st;
      const auto before = masker.stats();
      const auto res = ember::generate_structured(model, ids, n, sampler, masker, nullptr, &st);
      const auto& after = masker.stats();
      std::printf("run %zu: %zu tokens, %s, mask %.4f ms/token, model %.3f ms/token, trie nodes visited %zu, cache hits %zu misses %zu, DFA states %zu\n",
                  r + 1, res.tokens.size(), res.complete ? "complete" : "INCOMPLETE", 1e3 * st.mask_seconds / double(st.steps ? st.steps : 1),
                  1e3 * st.forward_seconds / double(st.steps ? st.steps : 1), after.nodes_visited - before.nodes_visited,
                  after.cache_hits - before.cache_hits, after.cache_misses - before.cache_misses, grammar.dfa_states());
      if (r == 0) std::printf("reply: %s\n", tok.decode(res.tokens).c_str());
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
