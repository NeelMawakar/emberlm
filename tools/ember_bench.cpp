// One command that measures the effect of each technique in the engine and writes a Markdown report.
//   ember_bench [--sections kernels,intkernels,kvcache,quant,threads,speculative,batching,chunking] [--out FILE] [--rounds 5]
//               [--dim 512 --layers 6 --heads 8 --ffn 1376 --vocab 4096] [--prompt 64] [--decode 32] [--threads 1,2,4]
// The report records the command, date, CPU, compiler and build type. Exit status 1 if any correctness check fails.
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>

#include "../bench/bench.hpp"
#include "ember/kernels.hpp"
#include "ember/threads.hpp"

static std::vector<std::size_t> list(const std::string& v) {
  std::vector<std::size_t> out;
  std::stringstream ss(v);
  for (std::string t; std::getline(ss, t, ',');) out.push_back(std::stoul(t));
  if (out.empty()) throw std::invalid_argument("empty list");
  return out;
}

static std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("model name", 0) == 0 && line.find(':') != std::string::npos) return line.substr(line.find(':') + 2);
  return "unknown CPU";
}

int main(int argc, char** argv) {
  try {
    bench::Config cfg;
    cfg.dims.vocab = 4096; cfg.dims.dim = 512; cfg.dims.layers = 6; cfg.dims.heads = 8; cfg.dims.ffn = 1376; cfg.dims.max_seq = 256;
    auto sections = bench::all_sections();
    std::string out_path;
    if ((argc - 1) % 2 != 0) throw std::invalid_argument("every option needs a value");
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--dim") cfg.dims.dim = std::stoul(v);
      else if (f == "--layers") cfg.dims.layers = std::stoul(v);
      else if (f == "--heads") cfg.dims.heads = std::stoul(v);
      else if (f == "--ffn") cfg.dims.ffn = std::stoul(v);
      else if (f == "--vocab") cfg.dims.vocab = std::stoul(v);
      else if (f == "--prompt") cfg.prompt = std::stoul(v);
      else if (f == "--decode") cfg.decode = std::stoul(v);
      else if (f == "--rounds") cfg.rounds = std::stoul(v);
      else if (f == "--threads") cfg.threads = list(v);
      else if (f == "--out") out_path = v;
      else if (f == "--sections") {
        sections.clear();
        std::stringstream ss(v);
        for (std::string t; std::getline(ss, t, ',');) sections.push_back(t);
      } else throw std::invalid_argument("unknown option " + f);
    }
    if (cfg.prompt + cfg.decode > cfg.dims.max_seq) throw std::invalid_argument("prompt + decode must fit in 256 positions");
    cfg.draft_layers = std::max<std::size_t>(1, cfg.dims.layers / 3);
    const auto rep = bench::run(cfg, sections);
    std::time_t now = std::time(nullptr);
    char date[32];
    std::strftime(date, sizeof date, "%Y-%m-%d", std::gmtime(&now));
    std::ostringstream o;
    o << "# emberlm benchmark report\n\n";
    o << "- command: `ember_bench";
    for (int i = 1; i < argc; ++i) o << ' ' << argv[i];
    o << "`\n- date: " << date << " (UTC)\n- CPU: " << cpu_model() << ", " << ember::hardware_threads() << " hardware threads";
    o << (ember::kernels::avx2_supported() ? ", AVX2+FMA available" : ", no AVX2")
      << "\n- compiler version: " << __VERSION__ <<
#ifdef NDEBUG
      ", NDEBUG (optimised build)"
#else
      ", assertions on (not an optimised build; do not trust these numbers)"
#endif
      << "\n- model: random weights, dim " << cfg.dims.dim << ", " << cfg.dims.layers << " layers, " << cfg.dims.heads << " heads, ffn " << cfg.dims.ffn << ", vocab " << cfg.dims.vocab
      << " (speed does not depend on weight values)\n- timing: " << cfg.rounds << " interleaved rounds per configuration; figures are medians with min to max in brackets. "
         "On a shared VM, differences under about 20% are within noise. One unrecorded warm-up round runs first. "
         "\"ms per token\" in the KV cache, quantization, speculative and batching sections includes prompt processing; only the threads section times decoding alone.\n\n";
    o << rep.markdown;
    if (!rep.ok()) o << "**" << rep.failed_checks.size() << " correctness check(s) failed.**\n";
    std::cout << o.str();
    if (!out_path.empty()) std::ofstream(out_path) << o.str();
    return rep.ok() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
