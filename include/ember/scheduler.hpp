#pragma once
// Continuous batching: many generation requests share one model. Instead of running a batch to the
// end before starting the next (static batching), the set of running sequences is revisited at every
// step: finished or cancelled requests leave at once and waiting ones join, so a short request never
// waits for a long one and the batch stays full.
//
// Idea: Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models"
// (OSDI 2022), iteration-level scheduling. Each step runs one decode position for every running
// sequence through Model::forward_batch, so the weights are read once per step for all of them.
//
// The scheduler does no I/O and starts no threads; the caller drives it with step(). It is not
// thread safe (the HTTP server puts one engine thread and a mutex around it).

#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ember/kvpool.hpp"
#include "ember/model.hpp"
#include "ember/prefix.hpp"
#include "ember/sampler.hpp"

namespace ember {

using RequestId = std::uint64_t;

struct SchedulerConfig {
  std::size_t max_batch = 8;             // sequences decoded together in one step
  std::size_t kv_budget_bytes = 64u << 20;  // total KV cache memory: pages of running sequences plus the prefix index
  std::size_t max_queue = 64;            // waiting requests; submit() throws QueueFull beyond this
  std::size_t page_size = 16;            // positions per KV page (see kvpool.hpp)
  bool prefix_sharing = true;            // reuse the KV pages of earlier prompts that start the same way
  std::size_t prefill_chunk = 0;         // prompt positions computed per step; 0 = the whole prompt in one step
};

struct Request {
  std::vector<std::int32_t> prompt;
  std::size_t max_new = 16;
  SamplerConfig sampling;
};

enum class FinishReason {
  None,         // not finished: this event carries a token
  Length,       // produced max_new tokens
  ContextFull,  // reached the model's max_seq before max_new
  Cancelled,
};

// One token for one request (reason None), or its end (reason != None, token -1).
struct Event {
  RequestId id = 0;
  std::int32_t token = -1;
  FinishReason reason = FinishReason::None;
};

struct QueueFull : std::runtime_error {
  QueueFull() : std::runtime_error("request queue is full") {}
};
struct TooLarge : std::invalid_argument {  // the request alone needs more KV memory than the whole budget
  TooLarge() : std::invalid_argument("request needs more KV cache memory than the configured budget") {}
};

struct SchedulerStats {
  std::uint64_t steps = 0;           // calls to step() that did work
  std::uint64_t decode_rows = 0;     // sum over steps of the decode batch size
  std::uint64_t tokens = 0;          // tokens produced
  std::size_t kv_bytes_in_use = 0;   // worst-case bytes reserved by running requests (their own pages, not shared ones)
  std::size_t peak_kv_bytes = 0;
  std::size_t running = 0, waiting = 0;
  std::uint64_t prompt_tokens = 0;      // prompt positions of admitted requests
  std::uint64_t prefix_hit_tokens = 0;  // of those, positions taken from shared pages instead of being computed
  std::size_t pool_pages_in_use = 0, prefix_pages = 0;  // pages allocated now; pages the prefix index keeps
  std::uint64_t prefill_chunks = 0;     // calls of the model to compute prompt positions
  std::size_t prefilling = 0;           // 1 while a prompt is partly computed
};

class Scheduler {
 public:
  // Throws std::invalid_argument if max_batch is 0 or the budget is too small for any request.
  Scheduler(const Model& model, SchedulerConfig cfg);

  // Throws std::invalid_argument for an empty prompt, a prompt longer than max_seq, a token out of
  // range, max_new == 0 or a bad sampler config; TooLarge; QueueFull.
  RequestId submit(Request r);

  // Frees the request's memory now and reports a Cancelled event from the next step().
  // Returns false if the id is unknown or already finished.
  bool cancel(RequestId id);

  // Runs one iteration: decodes one token for every running sequence, then admits a waiting request
  // or advances the one being prefilled by at most `prefill_chunk` prompt positions (the whole prompt
  // if that is 0), and appends the resulting events to `out`. With chunking, a long prompt costs the
  // running sequences one chunk of delay per step instead of the whole prompt at once; its own first
  // token appears after ceil((prompt - shared prefix) / chunk) steps once admitted. Returns false when there was nothing to do
  // (computing a chunk of a prompt counts as work).
  bool step(std::vector<Event>& out);

  bool idle() const { return running_.empty() && waiting_.empty() && pending_.empty() && !prefilling_; }
  SchedulerStats stats() const;

  // KV bytes a request with this prompt length and max_new reserves while it runs, in whole pages and not counting
  // pages it may share with an earlier prompt.
  std::size_t kv_bytes_for(std::size_t prompt_len, std::size_t max_new) const;

 private:
  struct Seq {
    RequestId id;
    Request req;
    std::unique_ptr<KVCache> cache;
    Sampler sampler;
    std::size_t produced = 0, reserved = 0;      // reserved: bytes of pages this request may still need to allocate
    std::size_t reserved_pages = 0, matched_pages = 0;
    std::int32_t last = -1;  // the token to feed next
    std::size_t done = 0;    // prompt positions already in the cache (shared or computed)
    Seq(RequestId i, Request r) : id(i), req(std::move(r)), sampler(req.sampling) {}
  };
  const Model& model_;
  SchedulerConfig cfg_;
  std::shared_ptr<KVPool> pool_;  // declared before the index and the sequences: they hold pages and must go first
  PrefixIndex index_;
  RequestId next_id_ = 1;
  std::deque<std::unique_ptr<Seq>> waiting_;
  std::vector<std::unique_ptr<Seq>> running_;
  std::unique_ptr<Seq> prefilling_;  // admitted, prompt partly computed; counts toward max_batch and holds its reservation
  std::vector<Event> pending_;  // cancellation events waiting for the next step
  std::uint64_t steps_ = 0, rows_ = 0, tokens_ = 0;
  std::size_t in_use_ = 0, peak_ = 0;
  std::uint64_t prompt_tokens_ = 0, hit_tokens_ = 0, chunks_ = 0;

  // Records the sampled token; returns true if the sequence is finished (reason set in `out`).
  std::size_t pages_for(std::size_t positions) const;
  std::size_t outstanding_pages() const;  // pages running requests may still allocate
  bool emit(Seq& s, std::int32_t tok, std::vector<Event>& out);
};

}  // namespace ember
