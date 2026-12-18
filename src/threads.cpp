#include "ember/threads.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ember {
namespace {

// Pause iterations before blocking. About 40 microseconds on the 2.3 GHz VM used for the measurements, and
// longer on CPUs with a slower `pause`. Without a `pause` instruction (not x86) spinning is off.
#if defined(__x86_64__)
constexpr int kSpin = 4000;
#else
constexpr int kSpin = 0;
#endif
inline void relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

thread_local bool t_in_worker = false;  // true while running a chunk, so nested calls run inline

class Pool {
 public:
  ~Pool() { stop(); }

  void resize(std::size_t n) {
    if (t_in_worker) throw std::logic_error("set_num_threads called from inside parallel_for");
    std::lock_guard<std::mutex> call(call_mu_);
    stop();
    n = std::clamp<std::size_t>(n, 1, 256);
    threads_ = 1;
    stopping_.store(false);
    // read here, not in the worker: a job posted before the new thread first runs must still be seen by it
    std::uint64_t gen;
    {
      std::lock_guard<std::mutex> lk(mu_);
      gen = generation_;
    }
    try {
      for (std::size_t i = 1; i < n; ++i) workers_.emplace_back([this, i, gen] { loop(i, gen); });
    } catch (...) {  // could not start them all: go back to one thread rather than wait for workers that do not exist
      stop();
      stopping_.store(false);
      throw;
    }
    threads_ = n;
  }

  std::size_t size() const { return threads_.load(); }

  void run(std::size_t n, std::size_t align, const std::function<void(std::size_t, std::size_t)>& fn) {
    if (n == 0) return;
    if (align == 0) align = 1;
    std::unique_lock<std::mutex> call(call_mu_, std::defer_lock);
    if (t_in_worker) {  // nested inside a chunk: run here
      fn(0, n);
      return;
    }
    call.lock();
    struct Flag {  // marks this thread as inside a chunk, so a nested call cannot deadlock on call_mu_
      Flag() { t_in_worker = true; }
      ~Flag() { t_in_worker = false; }
    };
    const std::size_t units = (n + align - 1) / align;
    const std::size_t chunks = std::min(threads_.load(), units);
    const std::size_t per = (units + chunks - 1) / chunks * align;  // elements per chunk
    if (chunks <= 1) {  // single threaded, or too little to split
      Flag flag;
      fn(0, n);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn_ = &fn;
      n_ = n;
      per_ = per;
      used_ = chunks;
      pending_.store(chunks - 1);
      error_ = nullptr;
      ++generation_;
    }
    cv_work_.notify_all();
    std::exception_ptr mine;
    {
      Flag flag;
      try {
        fn(0, std::min(per, n));
      } catch (...) {
        mine = std::current_exception();
      }
    }
    for (int i = 0; i < kSpin && pending_.load(std::memory_order_acquire) != 0; ++i) relax();
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return pending_.load() == 0; });
    fn_ = nullptr;
    std::exception_ptr err = mine ? mine : error_;
    lk.unlock();
    if (err) std::rethrow_exception(err);
  }

 private:
  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopping_.store(true);
    }
    cv_work_.notify_all();
    for (auto& w : workers_) w.join();
    workers_.clear();
  }

  void loop(std::size_t id, std::uint64_t start_gen) {  // worker `id` (1-based) takes chunk `id` of each job
    t_in_worker = true;
    std::uint64_t seen = start_gen;  // jobs from before this worker existed are not its business
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      // Spin briefly before sleeping: a decode step makes dozens of tiny parallel calls in a row, and
      // waking a sleeping thread through the kernel costs more than the work in each one.
      lk.unlock();
      for (int i = 0; i < kSpin && generation_.load(std::memory_order_acquire) == seen && !stopping_.load(); ++i) relax();
      lk.lock();
      cv_work_.wait(lk, [&] { return stopping_.load() || generation_.load() != seen; });
      if (stopping_.load()) return;
      seen = generation_;
      if (id >= used_) continue;  // this job has fewer chunks than workers
      const auto* fn = fn_;
      const std::size_t b = std::min(id * per_, n_), e = std::min((id + 1) * per_, n_);
      lk.unlock();
      std::exception_ptr err;
      try {
        if (b < e) (*fn)(b, e);
      } catch (...) {
        err = std::current_exception();
      }
      lk.lock();
      if (err && !error_) error_ = err;
      if (pending_.fetch_sub(1) == 1) cv_done_.notify_one();
    }
  }

  std::mutex call_mu_;  // one parallel_for at a time
  std::mutex mu_;       // guards everything below
  std::condition_variable cv_work_, cv_done_;
  std::vector<std::thread> workers_;
  std::atomic<std::size_t> threads_{1};
  std::atomic<bool> stopping_{false};
  std::atomic<std::uint64_t> generation_{0};
  const std::function<void(std::size_t, std::size_t)>* fn_ = nullptr;
  std::size_t n_ = 0, per_ = 0, used_ = 0;
  std::atomic<std::size_t> pending_{0};
  std::exception_ptr error_;
};

Pool& pool() {
  static Pool p;
  return p;
}

}  // namespace

void set_num_threads(std::size_t n) { pool().resize(n); }
std::size_t num_threads() { return pool().size(); }
std::size_t hardware_threads() { return std::max<std::size_t>(1, std::thread::hardware_concurrency()); }
void parallel_for(std::size_t n, std::size_t align, const std::function<void(std::size_t, std::size_t)>& fn) {
  pool().run(n, align, fn);
}

}  // namespace ember
