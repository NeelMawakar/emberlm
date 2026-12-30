// ember_server MODEL.emb TOKENIZER.bin [--port 8080] [--host 127.0.0.1] [--batch 8] [--kv-mb 64] [--queue 64]
//              [--bits 0|8|4] [--threads N]
// Streams generated text over HTTP; see include/ember/server.hpp for the API. Stops on SIGINT or SIGTERM.
#include <csignal>
#include <iostream>
#include <string>
#include <thread>

#include "ember/server.hpp"
#include "ember/threads.hpp"

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || (argc - 3) % 2 != 0) {
    std::cerr << "usage: ember_server MODEL.emb TOKENIZER.bin [--port N] [--host IP] [--batch N] [--kv-mb N] [--queue N] [--bits 0|8|4] [--int-act 0|1] [--threads N]\n";
    return 2;
  }
  try {
    ember::ServerConfig cfg;
    ember::QuantOptions quant;
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string flag = argv[i], val = argv[i + 1];
      if (flag == "--port") cfg.port = static_cast<std::uint16_t>(std::stoul(val));
      else if (flag == "--host") cfg.host = val;
      else if (flag == "--batch") cfg.sched.max_batch = std::stoul(val);
      else if (flag == "--kv-mb") cfg.sched.kv_budget_bytes = std::stoul(val) << 20;
      else if (flag == "--prefill-chunk") cfg.sched.prefill_chunk = std::stoul(val);
      else if (flag == "--queue") cfg.sched.max_queue = std::stoul(val);
      else if (flag == "--bits") quant.bits = std::stoi(val);
      else if (flag == "--int-act") quant.int_activations = std::stoi(val) != 0;
      else if (flag == "--threads") ember::set_num_threads(std::stoul(val));
      else throw std::invalid_argument("unknown option " + flag);
    }
    const auto model = ember::Model::load(argv[1], quant);
    const auto tok = ember::Tokenizer::load(argv[2]);
    ember::Server server(model, tok, cfg);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    server.start();
    std::cout << "listening on " << cfg.host << ":" << server.port() << std::endl;
    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    server.stop();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
