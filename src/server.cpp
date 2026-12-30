#include "ember/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <optional>
#include <system_error>
#include <variant>

namespace ember {

namespace {

// ---- UTF-8 and JSON helpers -------------------------------------------------------------------

// Length of the valid sequence starting at s[i], 0 if invalid, or -1 if it is cut off by the end.
int utf8_len_at(const std::string& s, std::size_t i) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  std::size_t need;
  if (c < 0x80) return 1;
  else if (c >= 0xC2 && c <= 0xDF) need = 2;
  else if (c >= 0xE0 && c <= 0xEF) need = 3;
  else if (c >= 0xF0 && c <= 0xF4) need = 4;
  else return 0;
  for (std::size_t k = 1; k < need; ++k) {
    if (i + k >= s.size()) return -1;
    const unsigned char d = static_cast<unsigned char>(s[i + k]);
    if ((d & 0xC0) != 0x80) return 0;
    if (k == 1) {  // second byte limits that rule out overlong forms, surrogates and values above U+10FFFF
      if ((c == 0xE0 && d < 0xA0) || (c == 0xED && d > 0x9F) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d > 0x8F)) return 0;
    }
  }
  return static_cast<int>(need);
}

// ---- A tiny JSON reader: one flat object whose values are strings, numbers, booleans or null --------

using JValue = std::variant<std::string, double, bool, std::nullptr_t>;
struct JsonError : std::runtime_error { using std::runtime_error::runtime_error; };

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}
  std::map<std::string, JValue> object() {
    std::map<std::string, JValue> out;
    ws();
    expect('{');
    ws();
    if (peek() == '}') { ++i_; end(); return out; }
    while (true) {
      ws();
      std::string key = str();
      ws();
      expect(':');
      ws();
      if (out.count(key)) throw JsonError("duplicate key " + key);
      out[key] = value();
      ws();
      if (peek() == ',') { ++i_; continue; }
      expect('}');
      break;
    }
    end();
    return out;
  }

 private:
  const std::string& s_;
  std::size_t i_ = 0;
  char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
  void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_; }
  void expect(char c) { if (peek() != c || i_ >= s_.size()) throw JsonError(std::string("expected '") + c + "'"); ++i_; }
  void end() { ws(); if (i_ != s_.size()) throw JsonError("trailing characters"); }
  bool lit(const char* w) {
    const std::size_t n = std::strlen(w);
    if (s_.compare(i_, n, w) == 0) { i_ += n; return true; }
    return false;
  }
  JValue value() {
    const char c = peek();
    if (c == '"') return str();
    if (lit("true")) return true;
    if (lit("false")) return false;
    if (lit("null")) return nullptr;
    if (c == '-' || (c >= '0' && c <= '9')) {
      const std::size_t start = i_;
      while (i_ < s_.size() && (std::strchr("+-.eE", s_[i_]) || (s_[i_] >= '0' && s_[i_] <= '9'))) ++i_;
      try {
        std::size_t used = 0;
        const double d = std::stod(s_.substr(start, i_ - start), &used);
        if (used != i_ - start || !std::isfinite(d)) throw JsonError("bad number");
        return d;
      } catch (const std::logic_error&) { throw JsonError("bad number"); }
    }
    throw JsonError("unsupported value (only strings, numbers, booleans and null)");
  }
  static void put_utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) o += char(cp);
    else if (cp < 0x800) { o += char(0xC0 | cp >> 6); o += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += char(0xE0 | cp >> 12); o += char(0x80 | (cp >> 6 & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
    else { o += char(0xF0 | cp >> 18); o += char(0x80 | (cp >> 12 & 0x3F)); o += char(0x80 | (cp >> 6 & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
  }
  unsigned hex4() {
    if (i_ + 4 > s_.size()) throw JsonError("bad \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = s_[i_++];
      v <<= 4;
      if (h >= '0' && h <= '9') v |= unsigned(h - '0');
      else if (h >= 'a' && h <= 'f') v |= unsigned(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') v |= unsigned(h - 'A' + 10);
      else throw JsonError("bad \\u escape");
    }
    return v;
  }
  std::string str() {
    expect('"');
    std::string o;
    while (true) {
      if (i_ >= s_.size()) throw JsonError("unterminated string");
      const char c = s_[i_++];
      if (c == '"') return o;
      if (static_cast<unsigned char>(c) < 0x20) throw JsonError("control character in string");
      if (c != '\\') { o += c; continue; }
      if (i_ >= s_.size()) throw JsonError("unterminated string");
      const char e = s_[i_++];
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00) {  // a high surrogate must be followed by a low one
            if (s_.compare(i_, 2, "\\u") != 0) throw JsonError("lone surrogate");
            i_ += 2;
            const unsigned lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) throw JsonError("lone surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) throw JsonError("lone surrogate");
          put_utf8(o, cp);
          break;
        }
        default: throw JsonError("bad escape");
      }
    }
  }
};

// ---- sockets -----------------------------------------------------------------------------------

bool send_all(int fd, const char* p, std::size_t n) {
  while (n > 0) {
    const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
    if (w < 0) { if (errno == EINTR) continue; return false; }
    p += w;
    n -= static_cast<std::size_t>(w);
  }
  return true;
}
bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

bool send_chunk(int fd, const std::string& payload) {
  char head[32];
  const int n = std::snprintf(head, sizeof head, "%zx\r\n", payload.size());
  return send_all(fd, head, static_cast<std::size_t>(n)) && send_all(fd, payload) && send_all(fd, "\r\n", 2);
}

const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    default: return "Service Unavailable";
  }
}

void reply_json(int fd, int code, const std::string& body) {
  std::string r = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) +
                  "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                  "\r\nConnection: close\r\n\r\n" + body;
  send_all(fd, r);
}
void reply_error(int fd, int code, const std::string& msg) {
  reply_json(fd, code, "{\"error\":\"" + json_escape_utf8(msg) + "\"}");
}

struct HttpRequest {
  std::string method, path, body;
};
struct HttpFail { int code; std::string msg; };

// Reads one request; all of it must arrive within cfg.read_timeout_ms.
HttpRequest read_request(int fd, const ServerConfig& cfg) {
  std::string buf;
  std::size_t head_end = std::string::npos;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg.read_timeout_ms);
  const auto wait = [&] {  // one deadline for the whole request, so trickling bytes cannot hold a connection
    pollfd p{fd, POLLIN, 0};
    int r;
    do {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
      r = ::poll(&p, 1, left < 0 ? 0 : static_cast<int>(left));
    } while (r < 0 && errno == EINTR);
    if (r == 0) throw HttpFail{408, "timed out waiting for the request"};
    if (r < 0) throw HttpFail{400, "socket error"};
  };
  const auto more = [&] {
    wait();
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n <= 0) throw HttpFail{400, "connection closed before the request was complete"};
    buf.append(tmp, static_cast<std::size_t>(n));
  };
  while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > 8192) throw HttpFail{431, "headers too large"};
    more();
  }
  if (head_end > 8192) throw HttpFail{431, "headers too large"};
  HttpRequest req;
  const std::string head = buf.substr(0, head_end);
  const std::size_t eol = head.find("\r\n");
  const std::string line = head.substr(0, eol);
  const std::size_t s1 = line.find(' '), s2 = line.find(' ', s1 == std::string::npos ? 0 : s1 + 1);
  if (s1 == std::string::npos || s2 == std::string::npos) throw HttpFail{400, "malformed request line"};
  req.method = line.substr(0, s1);
  req.path = line.substr(s1 + 1, s2 - s1 - 1);
  const std::string version = line.substr(s2 + 1);
  if (version != "HTTP/1.1" && version != "HTTP/1.0") throw HttpFail{400, "unsupported HTTP version"};

  std::optional<std::size_t> len;
  bool chunked = false;
  std::size_t pos = eol == std::string::npos ? head.size() : eol + 2;
  while (pos < head.size()) {
    std::size_t e = head.find("\r\n", pos);
    if (e == std::string::npos) e = head.size();
    const std::string h = head.substr(pos, e - pos);
    pos = e + 2;
    const std::size_t colon = h.find(':');
    if (colon == std::string::npos) throw HttpFail{400, "malformed header"};
    std::string name = h.substr(0, colon), val = h.substr(colon + 1);
    for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    while (!val.empty() && val.front() == ' ') val.erase(0, 1);
    if (name == "content-length") {
      if (val.empty() || val.size() > 12 || val.find_first_not_of("0123456789") != std::string::npos)
        throw HttpFail{400, "bad Content-Length"};
      if (len) throw HttpFail{400, "repeated Content-Length"};
      len = std::stoull(val);
    } else if (name == "transfer-encoding") chunked = true;
  }
  if (chunked) throw HttpFail{400, "chunked request bodies are not supported"};
  if (req.method == "POST" && !len) throw HttpFail{411, "Content-Length required"};
  if (len && *len > cfg.max_body_bytes) throw HttpFail{413, "request body too large"};
  const std::size_t want = len.value_or(0);
  req.body = buf.substr(head_end + 4);
  if (req.body.size() > want) req.body.resize(want);  // no pipelining: one request per connection
  while (req.body.size() < want) {
    wait();
    char tmp[4096];
    const ssize_t n = ::recv(fd, tmp, std::min(sizeof tmp, want - req.body.size()), 0);
    if (n <= 0) throw HttpFail{400, "connection closed before the body was complete"};
    req.body.append(tmp, static_cast<std::size_t>(n));
  }
  return req;
}

const char* reason_name(FinishReason r) {
  switch (r) {
    case FinishReason::Length: return "length";
    case FinishReason::ContextFull: return "context_full";
    case FinishReason::Cancelled: return "cancelled";
    default: return "none";
  }
}

}  // namespace

std::size_t utf8_complete_prefix(const std::string& s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const int n = utf8_len_at(s, i);
    if (n < 0) return i;  // cut off by the end: hold it back
    i += n == 0 ? 1 : static_cast<std::size_t>(n);
  }
  return s.size();
}

std::string json_escape_utf8(const std::string& s) {
  std::string o;
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') { o += "\\\""; ++i; }
    else if (c == '\\') { o += "\\\\"; ++i; }
    else if (c == '\n') { o += "\\n"; ++i; }
    else if (c == '\r') { o += "\\r"; ++i; }
    else if (c == '\t') { o += "\\t"; ++i; }
    else if (c < 0x20 || c == 0x7F) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; ++i; }
    else {
      const int n = utf8_len_at(s, i);
      if (n > 0) { o.append(s, i, static_cast<std::size_t>(n)); i += static_cast<std::size_t>(n); }
      else { o += "\xEF\xBF\xBD"; ++i; }  // U+FFFD for an invalid or truncated byte
    }
  }
  return o;
}

// ---- Server ------------------------------------------------------------------------------------

Server::Server(const Model& model, const Tokenizer& tok, ServerConfig cfg)
    : model_(model), tok_(tok), cfg_(std::move(cfg)), sched_(model, cfg_.sched) {
  if (tok.vocab_size() != model.config().vocab) throw std::invalid_argument("tokenizer and model vocabulary sizes differ");
}

Server::~Server() { stop(); }

void Server::start() {
  if (listen_fd_ >= 0) throw std::logic_error("server already started");
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("socket() failed");
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(cfg_.port);
  if (::inet_pton(AF_INET, cfg_.host.c_str(), &a.sin_addr) != 1) { ::close(fd); throw std::runtime_error("bad host address: " + cfg_.host); }
  if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(fd, 64) != 0) {
    const std::string why = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("cannot listen on " + cfg_.host + ":" + std::to_string(cfg_.port) + ": " + why);
  }
  socklen_t len = sizeof a;
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
  port_ = ntohs(a.sin_port);
  listen_fd_ = fd;
  stopping_ = false;
  engine_thread_ = std::thread([this] { engine_loop(); });
  accept_thread_ = std::thread([this] { accept_loop(); });
}

void Server::stop() {
  if (listen_fd_ < 0) return;
  stopping_ = true;
  ::shutdown(listen_fd_, SHUT_RDWR);  // wakes accept()
  if (accept_thread_.joinable()) accept_thread_.join();
  ::close(listen_fd_);
  listen_fd_ = -1;
  {
    std::lock_guard<std::mutex> g(conns_mu_);
    for (auto& c : conns_) if (c->fd >= 0) ::shutdown(c->fd, SHUT_RDWR);
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, ch] : channels_) { std::lock_guard<std::mutex> g2(ch->m); ch->cv.notify_all(); }
  }
  { std::lock_guard<std::mutex> g(mu_); }  // so the engine cannot miss the wake-up between its check and its wait
  work_cv_.notify_all();
  if (engine_thread_.joinable()) engine_thread_.join();
  std::list<std::unique_ptr<Conn>> conns;
  { std::lock_guard<std::mutex> g(conns_mu_); conns.swap(conns_); }
  for (auto& c : conns) if (c->t.joinable()) c->t.join();
}

SchedulerStats Server::stats() {
  std::lock_guard<std::mutex> g(mu_);
  return sched_.stats();
}

void Server::accept_loop() {
  while (!stopping_) {
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (stopping_) break;
      if (errno == EINTR || errno == ECONNABORTED) continue;
      if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {  // transient: back off and keep serving
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        continue;
      }
      break;
    }
    std::lock_guard<std::mutex> g(conns_mu_);
    for (auto it = conns_.begin(); it != conns_.end();)  // reap finished connections
      if ((*it)->done) { (*it)->t.join(); it = conns_.erase(it); } else ++it;
    if (conns_.size() >= cfg_.max_connections) {
      reply_error(fd, 503, "too many connections");
      ::close(fd);
      continue;
    }
    auto c = std::make_unique<Conn>();
    c->fd = fd;
    Conn* raw = c.get();
    conns_.push_back(std::move(c));
    try {
      raw->t = std::thread([this, raw] { handle(*raw); });
    } catch (const std::system_error&) {  // cannot start a thread: refuse this client, keep the server
      reply_error(fd, 503, "server cannot start another thread");
      ::close(fd);
      conns_.pop_back();
    }
  }
}

void Server::engine_loop() {
  std::vector<Event> ev;
  std::unique_lock<std::mutex> lk(mu_);
  while (!stopping_) {
    if (sched_.idle()) { work_cv_.wait(lk, [&] { return stopping_ || !sched_.idle(); }); continue; }
    ev.clear();
    try {
      sched_.step(ev);  // holds the lock: submit and cancel wait for at most one step
    } catch (const std::exception&) {
      // Something threw inside the model (for example out of memory). Fail every request cleanly
      // instead of terminating the process: free their memory and tell each connection it was cancelled.
      for (auto& [id, ch] : channels_) {
        sched_.cancel(id);
        { std::lock_guard<std::mutex> g(ch->m); ch->q.push_back({id, -1, FinishReason::Cancelled}); }
        ch->cv.notify_one();
      }
      channels_.clear();
      ev.clear();
      while (sched_.step(ev)) ev.clear();  // flush the cancellation events
      continue;
    }
    for (const Event& e : ev) {
      auto it = channels_.find(e.id);
      if (it == channels_.end()) continue;
      {
        std::lock_guard<std::mutex> g(it->second->m);
        it->second->q.push_back(e);
      }
      it->second->cv.notify_one();
      if (e.reason != FinishReason::None) channels_.erase(it);
    }
    if (cfg_.step_delay_ms > 0) {  // pause outside the lock so submit and cancel stay responsive
      lk.unlock();
      std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.step_delay_ms));
      lk.lock();
    }
  }
}

void Server::handle(Conn& c) {
  const int fd = c.fd;
  struct Finish {  // closes the socket and marks the thread reapable however handle() ends
    Conn& c;
    Server& s;
    ~Finish() {
      { std::lock_guard<std::mutex> g(s.conns_mu_); ::close(c.fd); c.fd = -1; }  // stop() reads fd under this lock
      c.done = true;
    }
  } finish{c, *this};
  try {
    timeval tv{cfg_.write_timeout_ms / 1000, (cfg_.write_timeout_ms % 1000) * 1000};  // a client that stops reading fails the write
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    const HttpRequest req = read_request(fd, cfg_);
    if (req.path == "/health") {
      if (req.method != "GET") return reply_error(fd, 405, "use GET");
      return reply_json(fd, 200, "{\"ok\":true}");
    }
    if (req.path == "/stats") {
      if (req.method != "GET") return reply_error(fd, 405, "use GET");
      const SchedulerStats s = stats();
      return reply_json(fd, 200, "{\"steps\":" + std::to_string(s.steps) + ",\"decode_rows\":" + std::to_string(s.decode_rows) +
                                     ",\"tokens\":" + std::to_string(s.tokens) + ",\"kv_bytes_in_use\":" + std::to_string(s.kv_bytes_in_use) +
                                     ",\"peak_kv_bytes\":" + std::to_string(s.peak_kv_bytes) + ",\"running\":" + std::to_string(s.running) +
                                     ",\"waiting\":" + std::to_string(s.waiting) +
                                     ",\"prompt_tokens\":" + std::to_string(s.prompt_tokens) +
                                     ",\"prefix_hit_tokens\":" + std::to_string(s.prefix_hit_tokens) +
                                     ",\"kv_pages_in_use\":" + std::to_string(s.pool_pages_in_use) +
                                     ",\"prefix_pages\":" + std::to_string(s.prefix_pages) +
                                     ",\"prefill_chunks\":" + std::to_string(s.prefill_chunks) + "}");
    }
    if (req.path != "/v1/generate") return reply_error(fd, 404, "unknown path");
    if (req.method != "POST") return reply_error(fd, 405, "use POST");

    Request r;
    try {
      auto obj = JsonParser(req.body).object();
      const auto num = [&](const char* key, double lo, double hi, double dflt) {
        auto it = obj.find(key);
        if (it == obj.end() || std::holds_alternative<std::nullptr_t>(it->second)) return dflt;
        const double* d = std::get_if<double>(&it->second);
        if (!d || *d < lo || *d > hi) throw HttpFail{400, std::string(key) + " must be a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]"};
        return *d;
      };
      for (auto& [k, v] : obj)
        if (k != "prompt" && k != "max_tokens" && k != "temperature" && k != "top_p" && k != "seed") throw HttpFail{400, "unknown field " + k};
      auto p = obj.find("prompt");
      if (p == obj.end() || !std::holds_alternative<std::string>(p->second)) throw HttpFail{400, "prompt must be a string"};
      r.prompt = tok_.encode(std::get<std::string>(p->second));
      r.max_new = static_cast<std::size_t>(num("max_tokens", 1, static_cast<double>(cfg_.max_tokens_limit), 16));
      r.sampling.temperature = static_cast<float>(num("temperature", 0, 100, 0));
      r.sampling.top_p = static_cast<float>(num("top_p", 1e-6, 1, 1));
      r.sampling.seed = static_cast<std::uint64_t>(num("seed", 0, 9007199254740992.0, 0));
    } catch (const JsonError& e) {
      return reply_error(fd, 400, std::string("invalid JSON: ") + e.what());
    }

    auto chan = std::make_shared<Channel>();
    RequestId id = 0;
    {
      std::lock_guard<std::mutex> g(mu_);
      try {
        id = sched_.submit(std::move(r));
      } catch (const QueueFull&) { return reply_error(fd, 429, "server is busy, retry later");
      } catch (const TooLarge&) { return reply_error(fd, 413, "request needs more memory than the server allows");
      } catch (const std::invalid_argument& e) { return reply_error(fd, 400, e.what()); }
      channels_[id] = chan;
    }
    work_cv_.notify_one();

    if (!send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                      "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")) {
      { std::lock_guard<std::mutex> g(mu_); sched_.cancel(id); }
      work_cv_.notify_one();
      return;
    }
    std::string held;  // bytes of an unfinished UTF-8 character
    while (true) {
      Event e;
      {
        std::unique_lock<std::mutex> lk(chan->m);
        chan->cv.wait(lk, [&] { return !chan->q.empty() || stopping_; });
        if (chan->q.empty()) {  // shutting down: free this request's memory
          lk.unlock();
          std::lock_guard<std::mutex> g(mu_);
          sched_.cancel(id);
          return;
        }
        e = chan->q.front();
        chan->q.pop_front();
      }
      std::string msg;
      if (e.reason == FinishReason::None) {
        held += tok_.token_bytes(e.token);
        const std::size_t n = utf8_complete_prefix(held);
        msg = "data: {\"token\":" + std::to_string(e.token) + ",\"text\":\"" + json_escape_utf8(held.substr(0, n)) + "\"}\n\n";
        held.erase(0, n);
      } else {
        if (!held.empty()) msg = "data: {\"text\":\"" + json_escape_utf8(held) + "\"}\n\n";
        msg += std::string("data: {\"done\":true,\"reason\":\"") + reason_name(e.reason) + "\"}\n\n";
      }
      if (!send_chunk(fd, msg)) {  // the client went away: stop generating for it
        { std::lock_guard<std::mutex> g(mu_); sched_.cancel(id); }  // false if it had just finished
        work_cv_.notify_one();  // the engine may be asleep; it must run to report the cancellation
        return;                 // the engine drops the channel when it delivers the final event
      }
      if (e.reason != FinishReason::None) {
        send_all(fd, "0\r\n\r\n", 5);
        return;
      }
    }
  } catch (const HttpFail& f) {
    reply_error(fd, f.code, f.msg);
  } catch (const std::exception&) {
    reply_error(fd, 500, "internal error");
  }
}

}  // namespace ember
