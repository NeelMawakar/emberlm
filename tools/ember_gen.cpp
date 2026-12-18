// Command line text generation: ember_gen MODEL.emb TOKENIZER.bin "prompt" [--n 100] [--temp 0.8] [--top-p 0.9] [--seed 1]
#include <cstdlib>
#include <iostream>
#include <string>

#include "ember/threads.hpp"
#include "ember/generate.hpp"
#include "ember/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: ember_gen MODEL.emb TOKENIZER.bin PROMPT [--n N] [--temp T] [--top-p P] [--seed S] [--threads N]\n";
    return 2;
  }
  try {
    std::size_t n = 100;
    ember::SamplerConfig sc;
    if ((argc - 4) % 2 != 0) throw std::invalid_argument("every option needs a value");
    for (int i = 4; i + 1 < argc; i += 2) {
      const std::string flag = argv[i], val = argv[i + 1];
      if (flag == "--n") n = std::stoul(val);
      else if (flag == "--temp") sc.temperature = std::stof(val);
      else if (flag == "--top-p") sc.top_p = std::stof(val);
      else if (flag == "--seed") sc.seed = std::stoull(val);
      else if (flag == "--threads") ember::set_num_threads(std::stoul(val));
      else throw std::invalid_argument("unknown option " + flag);
    }
    const auto model = ember::Model::load(argv[1]);
    const auto tok = ember::Tokenizer::load(argv[2]);
    if (tok.vocab_size() != model.config().vocab) throw std::invalid_argument("tokenizer and model vocabulary sizes differ");
    ember::Sampler sampler(sc);
    const auto prompt = tok.encode(argv[3]);
    std::cout << argv[3] << std::flush;
    ember::generate(model, prompt, n, sampler, [&](std::int32_t t) {
      std::cout << tok.token_bytes(t) << std::flush;
      return true;
    });
    std::cout << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
