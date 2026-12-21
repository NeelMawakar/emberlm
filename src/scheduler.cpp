#include "ember/scheduler.hpp"

#include <algorithm>

namespace ember {

Scheduler::Scheduler(const Model& model, SchedulerConfig cfg) : model_(model), cfg_(cfg) {
  if (cfg_.max_batch == 0) throw std::invalid_argument("max_batch must be at least 1");
  if (cfg_.kv_budget_bytes < kv_bytes_for(1, 1)) throw std::invalid_argument("kv budget too small for any request");
}

std::size_t Scheduler::kv_bytes_for(std::size_t prompt_len, std::size_t max_new) const {
  const Config& c = model_.config();
  // The last generated token is never fed back, so prompt + max_new - 1 positions are stored.
  const std::size_t cap = std::min(c.max_seq, prompt_len + max_new - 1);
  return 2 * c.n_layers * c.n_heads * cap * c.head_dim() * sizeof(float);
}

RequestId Scheduler::submit(Request r) {
  const Config& c = model_.config();
  if (r.prompt.empty() || r.prompt.size() > c.max_seq) throw std::invalid_argument("prompt length must be in 1..max_seq");
  for (auto t : r.prompt)
    if (t < 0 || static_cast<std::size_t>(t) >= c.vocab) throw std::invalid_argument("token id out of range");
  if (r.max_new == 0) throw std::invalid_argument("max_new must be at least 1");
  Sampler probe(r.sampling);  // validates the sampler config
  (void)probe;
  if (kv_bytes_for(r.prompt.size(), r.max_new) > cfg_.kv_budget_bytes) throw TooLarge();
  if (waiting_.size() >= cfg_.max_queue) throw QueueFull();
  const RequestId id = next_id_++;
  waiting_.push_back(std::make_unique<Seq>(id, std::move(r)));
  return id;
}

bool Scheduler::cancel(RequestId id) {
  for (auto it = waiting_.begin(); it != waiting_.end(); ++it)
    if ((*it)->id == id) {
      waiting_.erase(it);
      pending_.push_back({id, -1, FinishReason::Cancelled});
      return true;
    }
  for (auto it = running_.begin(); it != running_.end(); ++it)
    if ((*it)->id == id) {
      in_use_ -= (*it)->reserved;
      running_.erase(it);
      pending_.push_back({id, -1, FinishReason::Cancelled});
      return true;
    }
  return false;
}

bool Scheduler::emit(Seq& s, std::int32_t tok, std::vector<Event>& out) {
  s.last = tok;
  ++s.produced;
  ++tokens_;
  out.push_back({s.id, tok, FinishReason::None});
  FinishReason why = FinishReason::None;
  if (s.produced >= s.req.max_new) why = FinishReason::Length;
  else if (s.cache->length() >= s.cache->capacity()) why = FinishReason::ContextFull;
  if (why == FinishReason::None) return false;
  out.push_back({s.id, -1, why});
  return true;
}

bool Scheduler::step(std::vector<Event>& out) {
  const std::size_t before = out.size();
  out.insert(out.end(), pending_.begin(), pending_.end());
  const bool had_pending = !pending_.empty();
  pending_.clear();

  // Decode first: every sequence already running advances one token. Doing it before admission means
  // the new request's prefill does not delay tokens that are already due this step.
  std::vector<std::unique_ptr<Seq>> still;
  if (!running_.empty()) {
    std::vector<Model::BatchItem> items;
    for (auto& s : running_) items.push_back({s->cache.get(), s->last});
    const Tensor logits = model_.forward_batch(items);
    const std::size_t V = model_.config().vocab;
    ++steps_;
    rows_ += running_.size();
    for (std::size_t i = 0; i < running_.size(); ++i) {
      Seq& s = *running_[i];
      const std::int32_t tok = s.sampler.sample({logits.data() + i * V, V});
      if (emit(s, tok, out)) in_use_ -= s.reserved;
      else still.push_back(std::move(running_[i]));
    }
    running_ = std::move(still);
  }

  // Admit the oldest waiting request if there is a batch slot and memory for it. Strictly first come
  // first served: if the head does not fit, nothing behind it jumps ahead (no starvation of big requests).
  if (!waiting_.empty() && running_.size() < cfg_.max_batch) {
    Seq& head = *waiting_.front();
    const std::size_t need = kv_bytes_for(head.req.prompt.size(), head.req.max_new);
    if (in_use_ + need <= cfg_.kv_budget_bytes) {
      std::unique_ptr<Seq> s = std::move(waiting_.front());
      waiting_.pop_front();
      s->reserved = need;
      in_use_ += need;
      peak_ = std::max(peak_, in_use_);
      const std::size_t cap = std::min(model_.config().max_seq, s->req.prompt.size() + s->req.max_new - 1);
      s->cache = std::make_unique<KVCache>(model_.config(), cap);
      Tensor logits;
      try {
        logits = model_.forward(s->req.prompt, *s->cache);  // prefill
      } catch (...) {
        in_use_ -= need;  // do not leak the reservation of a request that cannot start
        throw;
      }
      const std::size_t V = model_.config().vocab;
      const std::int32_t tok = s->sampler.sample({logits.data() + (logits.dim(0) - 1) * V, V});
      ++steps_;
      if (emit(*s, tok, out)) in_use_ -= s->reserved;
      else running_.push_back(std::move(s));
    }
  }
  return had_pending || out.size() != before;
}

SchedulerStats Scheduler::stats() const {
  return {steps_, rows_, tokens_, in_use_, peak_, running_.size(), waiting_.size()};
}

}  // namespace ember
