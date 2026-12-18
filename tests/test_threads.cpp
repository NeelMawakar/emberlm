#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ember/generate.hpp"
#include "ember/kernels.hpp"
#include "ember/quant.hpp"
#include "ember/threads.hpp"
#include "random_model.hpp"

namespace {
// Restores one thread when a test ends, however it ends, so other tests are unaffected.
struct ThreadsGuard {
  explicit ThreadsGuard(std::size_t n) { ember::set_num_threads(n); }
  ~ThreadsGuard() { ember::set_num_threads(1); }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
std::vector<float> rv(std::size_t n, unsigned seed) {
  std::mt19937 g(seed);
  return rnd(g, n, 1.0f);
}
}  // namespace

TEST_CASE("parallel_for covers every index exactly once, in aligned chunks") {
  for (std::size_t threads : {1, 2, 3, 8}) {
    ThreadsGuard guard(threads);
    REQUIRE(ember::num_threads() == threads);
    for (std::size_t n : {0, 1, 7, 8, 9, 100, 1001})
      for (std::size_t align : {1, 4, 8}) {
        std::vector<std::atomic<int>> hits(n);
        std::mutex mu;
        std::vector<std::pair<std::size_t, std::size_t>> chunks;
        ember::parallel_for(n, align, [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i) ++hits[i];
          std::lock_guard<std::mutex> lk(mu);
          chunks.emplace_back(b, e);
        });
        INFO("threads " << threads << " n " << n << " align " << align);
        for (auto& h : hits) REQUIRE(h.load() == 1);
        REQUIRE(chunks.size() <= threads);
        for (auto& [b, e] : chunks) {
          REQUIRE(b < e);
          REQUIRE(b % align == 0);
        }
      }
  }
}

TEST_CASE("parallel_for really uses several threads") {
  ThreadsGuard guard(4);
  std::mutex mu;
  std::vector<std::thread::id> ids;
  ember::parallel_for(4, 1, [&](std::size_t, std::size_t) {
    std::lock_guard<std::mutex> lk(mu);
    ids.push_back(std::this_thread::get_id());
  });
  std::sort(ids.begin(), ids.end());
  REQUIRE(std::unique(ids.begin(), ids.end()) - ids.begin() == 4);
}

TEST_CASE("parallel_for passes exceptions to the caller and stays usable") {
  ThreadsGuard guard(4);
  for (std::size_t bad : {0, 3}) {  // the chunk on the calling thread, and one on a worker
    std::atomic<int> finished{0};
    REQUIRE_THROWS_AS(ember::parallel_for(4, 1,
                                          [&](std::size_t b, std::size_t) {
                                            if (b == bad) throw std::runtime_error("boom");
                                            ++finished;
                                          }),
                      std::runtime_error);
    REQUIRE(finished.load() == 3);  // the other chunks were allowed to finish
  }
  std::atomic<int> sum{0};
  ember::parallel_for(100, 1, [&](std::size_t b, std::size_t e) { sum += static_cast<int>(e - b); });
  REQUIRE(sum.load() == 100);
}

TEST_CASE("nested parallel_for runs inline instead of deadlocking") {
  ThreadsGuard guard(4);
  std::atomic<int> total{0};
  ember::parallel_for(4, 1, [&](std::size_t, std::size_t) {
    ember::parallel_for(10, 1, [&](std::size_t b, std::size_t e) { total += static_cast<int>(e - b); });
  });
  REQUIRE(total.load() == 40);
}

TEST_CASE("callers on different threads take turns") {
  ThreadsGuard guard(3);
  std::atomic<long> total{0};
  std::vector<std::thread> callers;
  for (int c = 0; c < 4; ++c)
    callers.emplace_back([&] {
      for (int i = 0; i < 200; ++i)
        ember::parallel_for(50, 1, [&](std::size_t b, std::size_t e) { total += static_cast<long>(e - b); });
    });
  for (auto& t : callers) t.join();
  REQUIRE(total.load() == 4 * 200 * 50);
}

TEST_CASE("kernels give identical bits for any thread count") {
  namespace K = ember::kernels;
  struct Shape { std::size_t m, n, k; };
  // includes few rows and many (both split strategies), odd n (tail blocks), and k with a remainder
  const Shape shapes[] = {{1, 515, 160}, {1, 131, 544}, {2, 261, 288}, {3, 259, 256}, {9, 77, 384}, {16, 70, 480}, {5, 3, 32}, {1, 1031, 96}};
  for (bool scalar : {false, true}) {
    K::force_scalar(scalar);
    for (const Shape& s : shapes) {
      const auto a = rv(s.m * s.k, 1), b = rv(s.n * s.k, 2);
      const std::size_t G = 32;
      const std::size_t kq = (s.k / G) * G;  // quantized kernels need k % group == 0
      const auto aq = rv(s.m * kq, 3), wq = rv(s.n * kq, 4);
      for (int bits : {8, 4}) {
        INFO("scalar " << scalar << " shape " << s.m << "x" << s.n << "x" << s.k << " bits " << bits);
        const auto Q = ember::QMatrix::quantize(wq.data(), s.n, kq, bits, G);
        std::vector<float> ref(s.m * s.n), got(s.m * s.n), refq(s.m * s.n), gotq(s.m * s.n);
        ember::set_num_threads(1);
        K::matmul_nt(a.data(), b.data(), ref.data(), s.m, s.n, s.k);
        Q.matmul(aq.data(), refq.data(), s.m);
        for (std::size_t threads : {2, 3, 4, 7}) {
          ember::set_num_threads(threads);
          std::fill(got.begin(), got.end(), -1.0f);
          std::fill(gotq.begin(), gotq.end(), -1.0f);
          K::matmul_nt(a.data(), b.data(), got.data(), s.m, s.n, s.k);
          Q.matmul(aq.data(), gotq.data(), s.m);
          REQUIRE(same_bits(ref, got));
          REQUIRE(same_bits(refq, gotq));
        }
      }
    }
  }
  K::force_scalar(false);
  ember::set_num_threads(1);
}

TEST_CASE("model logits and generation do not depend on the thread count") {
  Dims d;
  d.vocab = 700; d.dim = 128; d.layers = 2; d.heads = 4; d.ffn = 384; d.max_seq = 48;
  const auto w = make_weights(d, 11);
  const std::vector<std::int32_t> ids = {1, 5, 9, 2, 33, 7, 63, 0, 12, 40, 41, 8, 3, 3, 19, 699};
  for (int bits : {0, 8, 4}) {
    INFO("quant bits " << bits);
    const auto model = write_and_load(make_file(d, w), "threads" + std::to_string(bits), ember::QuantOptions{bits, 32});
    ember::set_num_threads(1);
    const auto ref = model.forward(ids);
    ember::SamplerConfig greedy;
    ember::Sampler s1(greedy);
    const auto ref_text = ember::generate(model, std::span<const std::int32_t>(ids).first(4), 20, s1);
    for (std::size_t threads : {2, 4, 5}) {
      ThreadsGuard guard(threads);
      const auto out = model.forward(ids);
      REQUIRE(out.size() == ref.size());
      REQUIRE(std::memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0);
      ember::Sampler s2(greedy);
      REQUIRE(ember::generate(model, std::span<const std::int32_t>(ids).first(4), 20, s2) == ref_text);
    }
  }
}

TEST_CASE("set_num_threads from inside a chunk throws instead of deadlocking") {
  ThreadsGuard guard(3);
  REQUIRE_THROWS_AS(ember::parallel_for(3, 1, [](std::size_t, std::size_t) { ember::set_num_threads(2); }), std::logic_error);
  REQUIRE(ember::num_threads() == 3);
}
