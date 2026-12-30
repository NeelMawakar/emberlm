#include <catch2/catch_test_macros.hpp>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <thread>

#include "ember/generate.hpp"
#include "ember/server.hpp"
#include "random_model.hpp"

using namespace ember;

namespace {
Dims byte_dims() { Dims d; d.vocab = 256; d.max_seq = 64; return d; }
Model byte_model() { return write_and_load(make_file(byte_dims(), make_weights(byte_dims(), 4)), "server"); }
const Tokenizer& byte_tok() { static const Tokenizer t = Tokenizer::from_merges({}); return t; }

int connect_to(std::uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  REQUIRE(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
  timeval tv{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  return fd;
}
void send_raw(int fd, const std::string& s) { REQUIRE(::send(fd, s.data(), s.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(s.size())); }
std::string read_all(int fd) {
  std::string out;
  char buf[4096];
  ssize_t n;
  while ((n = ::recv(fd, buf, sizeof buf, 0)) > 0) out.append(buf, static_cast<std::size_t>(n));
  return out;
}
std::string post(const std::string& body, const std::string& extra = "") {
  return "POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + extra + "\r\n" + body;
}
std::string request(std::uint16_t port, const std::string& raw) {
  const int fd = connect_to(port);
  send_raw(fd, raw);
  std::string r = read_all(fd);
  ::close(fd);
  return r;
}
int status_of(const std::string& resp) { return std::stoi(resp.substr(9, 3)); }
std::string body_of(const std::string& resp) { return resp.substr(resp.find("\r\n\r\n") + 4); }

// Joins the "text" of every data line of a chunked event stream and returns the finish reason.
struct Stream { std::vector<int> tokens; std::string text, reason; };
Stream parse_stream(const std::string& resp) {
  Stream s;
  const std::string b = body_of(resp);
  std::size_t pos = 0;
  while ((pos = b.find("data: {", pos)) != std::string::npos) {
    const std::size_t e = b.find("}\n\n", pos);
    const std::string line = b.substr(pos + 6, e - pos - 5);
    if (auto t = line.find("\"token\":"); t != std::string::npos) s.tokens.push_back(std::stoi(line.substr(t + 8)));
    if (auto t = line.find("\"text\":\""); t != std::string::npos) {
      std::size_t i = t + 8;
      while (line[i] != '"') {
        if (line[i] == '\\') { ++i; s.text += line[i] == 'n' ? '\n' : line[i]; } else s.text += line[i];
        ++i;
      }
    }
    if (auto t = line.find("\"reason\":\""); t != std::string::npos) s.reason = line.substr(t + 10, line.find('"', t + 10) - t - 10);
    pos = e;
  }
  return s;
}

struct Fixture {
  Model model = byte_model();
  std::unique_ptr<Server> server;
  explicit Fixture(ServerConfig cfg = {}) {
    cfg.port = 0;
    server = std::make_unique<Server>(model, byte_tok(), cfg);
    server->start();
  }
  std::uint16_t port() const { return server->port(); }
};

bool wait_until(const std::function<bool()>& f, int ms = 5000) {
  for (int i = 0; i < ms / 5; ++i) { if (f()) return true; std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
  return f();
}
}  // namespace

TEST_CASE("utf8 helpers") {
  CHECK(utf8_complete_prefix("abc") == 3);
  CHECK(utf8_complete_prefix("ab\xC3") == 2);                // half of a two-byte character
  CHECK(utf8_complete_prefix("ab\xE2\x82") == 2);            // two thirds of a euro sign
  CHECK(utf8_complete_prefix("\xE2\x82\xAC") == 3);
  CHECK(utf8_complete_prefix("\xFF") == 1);                  // invalid bytes are not held back
  CHECK(utf8_complete_prefix("") == 0);
  CHECK(json_escape_utf8("a\"b\\c\n\x01") == "a\\\"b\\\\c\\n\\u0001");
  CHECK(json_escape_utf8("\xE2\x82\xAC") == "\xE2\x82\xAC");
  CHECK(json_escape_utf8("\xFF") == "\xEF\xBF\xBD");
  CHECK(json_escape_utf8("\xC0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD");  // overlong forms are invalid
}

TEST_CASE("health, stats and error statuses") {
  Fixture f;
  CHECK(status_of(request(f.port(), "GET /health HTTP/1.1\r\n\r\n")) == 200);
  CHECK(body_of(request(f.port(), "GET /stats HTTP/1.1\r\n\r\n")).find("\"kv_bytes_in_use\":0") != std::string::npos);
  CHECK(body_of(request(f.port(), "GET /stats HTTP/1.1\r\n\r\n")).find("\"prefill_chunks\":0") != std::string::npos);
  CHECK(status_of(request(f.port(), "GET /nope HTTP/1.1\r\n\r\n")) == 404);
  CHECK(status_of(request(f.port(), "GET /v1/generate HTTP/1.1\r\n\r\n")) == 405);
  CHECK(status_of(request(f.port(), "POST /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n")) == 405);
  CHECK(status_of(request(f.port(), "POST /v1/generate HTTP/1.1\r\n\r\n{}")) == 411);
  CHECK(status_of(request(f.port(), "POST /v1/generate HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n")) == 400);
  CHECK(status_of(request(f.port(), "garbage\r\n\r\n")) == 400);
  CHECK(status_of(request(f.port(), "GET /health HTTP/2\r\n\r\n")) == 400);
  CHECK(status_of(request(f.port(), "POST /v1/generate HTTP/1.1\r\nContent-Length: 12x\r\n\r\n")) == 400);
  CHECK(status_of(request(f.port(), std::string("GET /") + std::string(9000, 'a') + " HTTP/1.1\r\n\r\n")) == 431);
  // bad bodies
  for (const char* body : {"", "[]", "{", "{\"prompt\": 5}", "{\"prompt\":\"hi\",\"max_tokens\":0}", "{\"prompt\":\"hi\",\"max_tokens\":\"3\"}",
                           "{\"prompt\":\"hi\",\"max_tokens\":100000}", "{\"prompt\":\"hi\",\"temperature\":-1}", "{\"prompt\":\"hi\",\"top_p\":0}",
                           "{\"prompt\":\"hi\",\"bogus\":1}", "{\"prompt\":\"hi\",\"prompt\":\"again\"}", "{\"prompt\":\"\"}",
                           "{\"prompt\":\"\\ud800\"}", "{\"prompt\":\"hi\"} x"}) {
    INFO(body);
    CHECK(status_of(request(f.port(), post(body))) == 400);
  }
  CHECK(f.server->stats().running == 0);
}

TEST_CASE("a client that trickles bytes is cut off by the overall deadline") {
  ServerConfig cfg;
  cfg.read_timeout_ms = 300;
  Fixture f(cfg);
  const int fd = connect_to(f.port());
  const std::string req = "GET /health HTTP/1.1\r\nX: y";
  const auto t0 = std::chrono::steady_clock::now();
  for (char ch : req) {  // one byte every 60 ms: each read is quick, the whole takes longer than 300 ms
    ::send(fd, &ch, 1, MSG_NOSIGNAL);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
  CHECK(status_of(read_all(fd)) == 408);
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
  ::close(fd);
}

TEST_CASE("oversize body is rejected and a stalled client times out") {
  ServerConfig cfg;
  cfg.max_body_bytes = 100;
  cfg.read_timeout_ms = 100;
  Fixture f(cfg);
  CHECK(status_of(request(f.port(), post(std::string(200, 'x')))) == 413);
  const int fd = connect_to(f.port());
  send_raw(fd, "POST /v1/generate HTTP/1.1\r\nContent-Length: 50\r\n\r\n{\"pro");  // never finishes
  CHECK(status_of(read_all(fd)) == 408);
  ::close(fd);
}

TEST_CASE("streamed tokens equal generate() and the stream is well formed") {
  Fixture f;
  const std::string prompt = "Hello, \xE2\x82\xAC!";
  const auto resp = request(f.port(), post("{\"prompt\":\"Hello, \\u20ac!\",\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.9,\"seed\":3}"));
  REQUIRE(status_of(resp) == 200);
  CHECK(resp.find("Transfer-Encoding: chunked") != std::string::npos);
  CHECK(resp.find("text/event-stream") != std::string::npos);
  CHECK(resp.size() >= 5);
  CHECK(resp.compare(resp.size() - 5, 5, "0\r\n\r\n") == 0);
  const Stream s = parse_stream(resp);
  Sampler solo({0.8f, 0.9f, 3});
  const auto want = generate(f.model, byte_tok().encode(prompt), 12, solo);
  std::vector<int> want_i(want.begin(), want.end());
  CHECK(s.tokens == want_i);
  CHECK(s.reason == "length");
  CHECK(s.tokens.size() == 12);
}

TEST_CASE("concurrent requests are batched and each matches its solo run") {
  ServerConfig cfg;
  cfg.sched.max_batch = 4;
  // Slow each step so the four requests overlap even when threads start late
  // (under AddressSanitizer on a busy runner they otherwise ran one after another).
  cfg.step_delay_ms = 10;
  Fixture f(cfg);
  constexpr int N = 4;
  std::vector<std::string> resp(N);
  std::vector<std::thread> ts;
  for (int i = 0; i < N; ++i)
    ts.emplace_back([&, i] {
      resp[std::size_t(i)] = request(f.port(), post("{\"prompt\":\"req " + std::to_string(i) + "\",\"max_tokens\":20,\"seed\":" + std::to_string(i) + ",\"temperature\":1}"));
    });
  for (auto& t : ts) t.join();
  for (int i = 0; i < N; ++i) {
    Sampler solo({1.0f, 1.0f, std::uint64_t(i)});
    const auto want = generate(f.model, byte_tok().encode("req " + std::to_string(i)), 20, solo);
    CHECK(parse_stream(resp[std::size_t(i)]).tokens == std::vector<int>(want.begin(), want.end()));
  }
  const auto st = f.server->stats();
  CHECK(st.tokens == 80);
  CHECK(st.kv_bytes_in_use == 0);
  CHECK(st.decode_rows > st.steps);  // some steps decoded several sequences at once (steps includes prefills)
}

TEST_CASE("a client that disconnects mid-stream is cancelled and its memory is freed") {
  ServerConfig cfg;
  cfg.step_delay_ms = 10;  // 60 tokens would take 0.6 s: the client leaves long before
  Fixture f(cfg);
  const int fd = connect_to(f.port());
  send_raw(fd, post("{\"prompt\":\"abc\",\"max_tokens\":1000}"));
  char buf[64];
  REQUIRE(::recv(fd, buf, sizeof buf, 0) > 0);  // streaming has started
  ::close(fd);
  CHECK(wait_until([&] { auto s = f.server->stats(); return s.running == 0 && s.kv_bytes_in_use == 0; }));
  CHECK(f.server->stats().tokens < 40);
  // the server still works afterwards
  CHECK(status_of(request(f.port(), post("{\"prompt\":\"hi\",\"max_tokens\":2}"))) == 200);
}

TEST_CASE("a full queue answers 429 and an oversize request 413") {
  ServerConfig cfg;
  cfg.sched.max_batch = 1;
  cfg.sched.max_queue = 1;
  cfg.step_delay_ms = 20;  // the first request outlives the others' arrival
  Fixture f(cfg);
  // The first request runs for a long time; the second waits in the queue; the third is turned away.
  const int a = connect_to(f.port());
  send_raw(a, post("{\"prompt\":\"a\",\"max_tokens\":60}"));
  char c;
  REQUIRE(::recv(a, &c, 1, 0) == 1);
  const int b = connect_to(f.port());
  send_raw(b, post("{\"prompt\":\"b\",\"max_tokens\":5}"));
  CHECK(wait_until([&] { return f.server->stats().waiting == 1; }));
  CHECK(status_of(request(f.port(), post("{\"prompt\":\"c\",\"max_tokens\":5}"))) == 429);
  ::close(a);
  ::close(b);
  CHECK(wait_until([&] { auto s = f.server->stats(); return s.running == 0 && s.waiting == 0; }));
}

TEST_CASE("a request larger than the memory budget gets 413") {
  const Model probe_model = byte_model();
  Scheduler probe(probe_model, {});
  ServerConfig cfg;
  cfg.sched.kv_budget_bytes = probe.kv_bytes_for(4, 4);
  Fixture f(cfg);
  CHECK(status_of(request(f.port(), post("{\"prompt\":\"abc\",\"max_tokens\":3}"))) == 200);
  CHECK(status_of(request(f.port(), post("{\"prompt\":\"abcdefgh\",\"max_tokens\":30}"))) == 413);
}

TEST_CASE("too many connections get 503 and stop() is clean with requests in flight") {
  ServerConfig cfg;
  cfg.max_connections = 2;
  Fixture f(cfg);
  const int a = connect_to(f.port()), b = connect_to(f.port());  // idle connections hold two threads
  CHECK(wait_until([&] { return status_of(request(f.port(), "GET /health HTTP/1.1\r\n\r\n")) == 503; }));
  f.server->stop();  // must return although a and b are open
  f.server->stop();  // idempotent
  ::close(a);
  ::close(b);
}

TEST_CASE("stop() cancels a running stream") {
  ServerConfig cfg;
  cfg.step_delay_ms = 20;
  Fixture f(cfg);
  const int fd = connect_to(f.port());
  send_raw(fd, post("{\"prompt\":\"abc\",\"max_tokens\":1000}"));
  char buf[64];
  REQUIRE(::recv(fd, buf, sizeof buf, 0) > 0);
  f.server->stop();
  ::close(fd);
  CHECK(f.server->stats().running == 0);
  CHECK(f.server->stats().kv_bytes_in_use == 0);
}

TEST_CASE("vocabulary mismatch is rejected and a port in use is reported") {
  const Model m = write_and_load(make_file(Dims{}, make_weights(Dims{}, 1)), "server_mismatch");  // vocab 11
  CHECK_THROWS_AS(Server(m, byte_tok(), {}), std::invalid_argument);
  Fixture f;
  ServerConfig cfg;
  cfg.port = f.port();
  Server second(f.model, byte_tok(), cfg);
  CHECK_THROWS_AS(second.start(), std::runtime_error);
}
