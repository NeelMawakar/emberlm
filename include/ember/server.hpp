#pragma once
// A small HTTP/1.1 server that streams generated text. One engine thread owns the Scheduler and
// runs it whenever work exists; each connection gets a thread that submits its request, then
// forwards the engine's events to the socket as server-sent events. A client that disconnects
// (detected when a write fails) has its request cancelled and its KV memory freed.
//
//   POST /v1/generate   {"prompt": "...", "max_tokens": 32, "temperature": 0.8, "top_p": 0.9, "seed": 1}
//        -> 200 text/event-stream, chunked: one `data: {"token":N,"text":"..."}` per token, then
//           `data: {"done":true,"reason":"length"}`. Errors before streaming starts are JSON with
//           400 (bad request), 411 (no Content-Length), 413 (too large), 429 (queue full), 503 (too many connections).
//   GET  /health        -> {"ok":true}
//   GET  /stats         -> scheduler counters as JSON
//
// POSIX sockets, built and tested on Linux only (MSG_NOSIGNAL and shutdown() waking accept() are Linux behaviour). No TLS, no authentication: bind to localhost or put a proxy in front.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "ember/scheduler.hpp"
#include "ember/tokenizer.hpp"

namespace ember {

struct ServerConfig {
  std::string host = "127.0.0.1";
  std::uint16_t port = 8080;  // 0 picks a free port; read it back with Server::port()
  SchedulerConfig sched;
  std::size_t max_connections = 32;  // open connections, each with a thread; more get 503
  std::size_t max_body_bytes = 64 * 1024;
  std::size_t max_tokens_limit = 1024;  // upper bound on a request's max_tokens
  int step_delay_ms = 0;  // sleep after every engine step: slows generation down for tests and demos
  int read_timeout_ms = 5000;           // the whole request must arrive within this, or the client is dropped (408)
  int write_timeout_ms = 5000;          // a client that stops reading for this long is treated as gone
};

class Server {
 public:
  Server(const Model& model, const Tokenizer& tok, ServerConfig cfg);  // throws if tokenizer and model vocab differ
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  void start();  // binds, listens and starts threads; throws std::runtime_error if the port cannot be bound
  void stop();   // closes every connection, cancels their requests and joins all threads; idempotent
  std::uint16_t port() const { return port_; }
  SchedulerStats stats();

 private:
  struct Channel {  // events from the engine thread to one connection thread
    std::mutex m;
    std::condition_variable cv;
    std::deque<Event> q;
  };
  struct Conn {
    std::thread t;
    int fd = -1;
    std::atomic<bool> done{false};
  };
  const Model& model_;
  const Tokenizer& tok_;
  ServerConfig cfg_;
  Scheduler sched_;
  std::mutex mu_;  // guards sched_ and channels_
  std::condition_variable work_cv_;
  std::map<RequestId, std::shared_ptr<Channel>> channels_;
  std::atomic<bool> stopping_{false};
  int listen_fd_ = -1;
  std::uint16_t port_ = 0;
  std::thread accept_thread_, engine_thread_;
  std::mutex conns_mu_;
  std::list<std::unique_ptr<Conn>> conns_;

  void accept_loop();
  void engine_loop();
  void handle(Conn& c);
};

// Exposed for tests. Splits `bytes` into the longest prefix that does not end in the middle of a
// UTF-8 sequence, so streamed text never cuts a character in two.
std::size_t utf8_complete_prefix(const std::string& bytes);
// JSON string body (no quotes) for bytes: valid UTF-8 as is, quotes/controls escaped, invalid bytes as U+FFFD.
std::string json_escape_utf8(const std::string& bytes);

}  // namespace ember
