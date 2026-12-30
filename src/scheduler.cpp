#include "ember/scheduler.hpp"

#include <algorithm>

namespace ember {

Scheduler::Scheduler(const Model& model, SchedulerConfig cfg)
    : model_(model), cfg_(cfg),
      pool_(std::make_shared<KVPool>(model.config().n_layers, model.config().n_heads, model.config().head_dim(),
                                     cfg.page_size == 0 ? 1 : cfg.page_size,
                                     cfg.page_size == 0 ? 0 : cfg.kv_budget_bytes / (2 * model.config().n_layers * model.config().n_heads * cfg.page_size * model.config().head_dim() * sizeof(float)))),
      index_(*pool_) {
  if (cfg_.max_batch == 0) throw std::invalid_argument("max_batch must be at least 1");
  if (cfg_.page_size == 0) throw std::invalid_argument("page_size must be at least 1");
  if (pool_->max_pages() == 0) throw std::invalid_argument("kv budget too small for any request");
}

std::size_t Scheduler::pages_for(std::size_t positions) const {
  return (positions + cfg_.page_size - 1) / cfg_.page_size;
}

std::size_t Scheduler::kv_bytes_for(std::size_t prompt_len, std::size_t max_new) const {
  const Config& c = model_.config();
  // The last generated token is never fed back, so prompt + max_new - 1 positions are stored.
  return pages_for(std::min(c.max_seq, prompt_len + max_new - 1)) * pool_->page_bytes();
}

std::size_t Scheduler::outstanding_pages() const {
  std::size_t n = 0;
  for (const auto& s : running_) n += s->reserved_pages - (s->cache->pages().size() - s->matched_pages);
  return n;
}

RequestId Scheduler::submit(Request r) {
  const Config& c = model_.config();
  if (r.prompt.empty() || r.prompt.size() > c.max_seq) throw std::invalid_argument("prompt length must be in 1..max_seq");
  for (auto t : r.prompt)
    if (t < 0 || static_cast<std::size_t>(t) >= c.vocab) throw std::invalid_argument("token id out of range");
  if (r.max_new == 0) throw std::invalid_argument("max_new must be at least 1");
  Sampler probe(r.sampling);  // validates the sampler config
  (void)probe;
  if (pages_for(std::min(c.max_seq, r.prompt.size() + r.max_new - 1)) > pool_->max_pages()) throw TooLarge();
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
  if (prefilling_ && prefilling_->id == id) {
    in_use_ -= prefilling_->reserved;
    prefilling_.reset();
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
  //
  // Memory rule: every page a running request may still allocate (its worst case minus what it holds) is promised to it,
  // so decoding never runs out of pages. Pages that only the prefix index holds are not promised to anyone and are
  // dropped, oldest first, when a newcomer needs the room.
  if (!prefilling_ && !waiting_.empty() && running_.size() < cfg_.max_batch) {
    Seq& head = *waiting_.front();
    const std::size_t plen = head.req.prompt.size();
    const std::size_t cap = std::min(model_.config().max_seq, plen + head.req.max_new - 1);
    // At least the last prompt token is always computed (its logits start the reply), so share at most (plen-1)/page pages.
    const std::vector<int> shared = cfg_.prefix_sharing ? index_.match(head.req.prompt, (plen - 1) / cfg_.page_size) : std::vector<int>{};
    const std::size_t need = pages_for(cap) - shared.size();
    auto cache = std::make_unique<KVCache>(model_.config(), cap, pool_);
    cache->adopt_prefix(shared);  // retained now, so the pages we are about to use cannot be evicted below
    const std::size_t outstanding = outstanding_pages();
    const std::size_t pinned = pool_->pages_in_use() - index_.evictable_pages();
    if (pinned + outstanding + need <= pool_->max_pages()) {
      while (pool_->free_pages() < outstanding + need)
        if (!index_.evict_one()) throw std::logic_error("scheduler: page accounting is inconsistent");
      prefilling_ = std::move(waiting_.front());
      waiting_.pop_front();
      prefilling_->cache = std::move(cache);
      prefilling_->reserved_pages = need;
      prefilling_->matched_pages = shared.size();
      prefilling_->reserved = need * pool_->page_bytes();
      prefilling_->done = shared.size() * cfg_.page_size;  // positions already in the cache
      in_use_ += prefilling_->reserved;
      peak_ = std::max(peak_, in_use_);
    }
  }

  // Prefill: one chunk of the admitted prompt per step. Only the last chunk's logits are used.
  bool did_prefill = false;
  if (prefilling_) {
    Seq& s = *prefilling_;
    const std::size_t plen = s.req.prompt.size();
    const std::size_t n = cfg_.prefill_chunk == 0 ? plen - s.done : std::min(cfg_.prefill_chunk, plen - s.done);
    Tensor logits;
    try {
      logits = model_.forward(std::span<const std::int32_t>(s.req.prompt).subspan(s.done, n), *s.cache);
    } catch (...) {
      in_use_ -= s.reserved;  // do not leak the reservation of a request that cannot start
      prefilling_.reset();
      throw;
    }
    s.done += n;
    ++chunks_;
    ++steps_;
    did_prefill = true;
    if (s.done == plen) {
      prompt_tokens_ += plen;  // counted once the prompt is fully computed, so cancelled prefills do not inflate hit rates
      hit_tokens_ += s.matched_pages * cfg_.page_size;
      std::unique_ptr<Seq> seq = std::move(prefilling_);
      if (cfg_.prefix_sharing) index_.insert(seq->req.prompt, seq->cache->pages());
      const std::size_t V = model_.config().vocab;
      const std::int32_t tok = seq->sampler.sample({logits.data() + (logits.dim(0) - 1) * V, V});
      if (emit(*seq, tok, out)) in_use_ -= seq->reserved;
      else running_.push_back(std::move(seq));
    }
  }
  return had_pending || did_prefill || out.size() != before;
}

SchedulerStats Scheduler::stats() const {
  return {steps_, rows_, tokens_, in_use_, peak_, running_.size(), waiting_.size(), prompt_tokens_, hit_tokens_, pool_->pages_in_use(), index_.pages(), chunks_, prefilling_ ? std::size_t(1) : 0};
}

}  // namespace ember
