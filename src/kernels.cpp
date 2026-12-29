#include <atomic>

#include "ember/kernels.hpp"

#include <cmath>

#include <vector>
#include "ember/threads.hpp"

namespace ember::kernels {
namespace {
std::atomic<bool> g_force_scalar{false};
}

bool avx2_supported() {
#if defined(__x86_64__)
  static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
#else
  return false;
#endif
}

void force_scalar(bool on) { g_force_scalar.store(on); }
bool using_avx2() { return avx2_supported() && !g_force_scalar.load(); }

namespace {
// Below this many multiply-adds a call is not worth waking other threads for.
constexpr std::size_t kMinParallelWork = std::size_t{1} << 16;

// Split c[m,n] = f(a, w) across threads without changing any output element's arithmetic.
// `run(i0, rows, j0, cols)` computes rows [i0, i0+rows) and columns [j0, j0+cols).
// Many rows: split rows. Few rows (decoding is m = 1): handle rows one at a time and split columns,
// in multiples of 8 so the kernels' 4-wide and 8-wide blocks fall where they would in one piece.
template <class Run>
void split_matmul(std::size_t m, std::size_t n, std::size_t k, Run run) {
  const std::size_t threads = num_threads();
  if (threads <= 1 || m * n * k < kMinParallelWork) return run(0, m, 0, n);
  if (m >= threads) {
    parallel_for(m, 1, [&](std::size_t b, std::size_t e) { run(b, e - b, 0, n); });
  } else {
    for (std::size_t i = 0; i < m; ++i)
      parallel_for(n, 8, [&](std::size_t b, std::size_t e) { run(i, 1, b, e - b); });
  }
}
}  // namespace

void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k) {
  const bool fast = using_avx2();
  split_matmul(m, n, k, [&](std::size_t i0, std::size_t rows, std::size_t j0, std::size_t cols) {
    const float* ap = a + i0 * k;
    const float* bp = b + j0 * k;
    float* cp = c + i0 * n + j0;
    // cols < n only when rows == 1, so c's row stride does not matter
    fast ? avx2::matmul_nt(ap, bp, cp, rows, cols, k) : scalar::matmul_nt(ap, bp, cp, rows, cols, k);
  });
}
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t g) {
  const bool fast = using_avx2();
  const std::size_t gpr = k / g;
  split_matmul(m, n, k, [&](std::size_t i0, std::size_t rows, std::size_t j0, std::size_t cols) {
    const float* ap = a + i0 * k;
    const std::int8_t* qp = q + j0 * k;
    const float* sp = s + j0 * gpr;
    float* cp = c + i0 * n + j0;
    fast ? avx2::matmul_nt_q8(ap, qp, sp, cp, rows, cols, k, g) : scalar::matmul_nt_q8(ap, qp, sp, cp, rows, cols, k, g);
  });
}
void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t g) {
  const bool fast = using_avx2();
  const std::size_t gpr = k / g;
  split_matmul(m, n, k, [&](std::size_t i0, std::size_t rows, std::size_t j0, std::size_t cols) {
    const float* ap = a + i0 * k;
    const std::uint8_t* qp = q + j0 * k / 2;  // k is a multiple of the (even) group, so j0 * k is even
    const float* sp = s + j0 * gpr;
    float* cp = c + i0 * n + j0;
    fast ? avx2::matmul_nt_q4(ap, qp, sp, cp, rows, cols, k, g) : scalar::matmul_nt_q4(ap, qp, sp, cp, rows, cols, k, g);
  });
}

void quantize_activations(const float* a, std::size_t m, std::size_t k, std::size_t group, std::int8_t* qa, float* as) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t g = 0; g < gpr; ++g) {
      const float* p = a + i * k + g * group;
      float amax = 0.0f;
      for (std::size_t t = 0; t < group; ++t) amax = std::fmax(amax, std::fabs(p[t]));
      const float scale = amax / 127.0f;
      as[i * gpr + g] = scale;
      for (std::size_t t = 0; t < group; ++t)
        qa[i * k + g * group + t] =
            scale == 0.0f ? 0 : static_cast<std::int8_t>(std::fmin(127.0f, std::fmax(-127.0f, std::nearbyint(p[t] / scale))));
    }
}

namespace {
template <class Q, class Scalar, class Fast>
void int_matmul(const float* a, const Q* q, std::size_t q_per_row_den, const float* s, float* c, std::size_t m, std::size_t n,
                std::size_t k, std::size_t g, Scalar scalar_fn, Fast fast_fn) {
  const std::size_t gpr = k / g;
  thread_local std::vector<std::int8_t> qa;  // per calling thread; the workers below only read it
  thread_local std::vector<float> as;
  qa.resize(m * k);
  as.resize(m * gpr);
  quantize_activations(a, m, k, g, qa.data(), as.data());
  const bool fast = using_avx2();
  const std::int8_t* qap = qa.data();
  const float* asp = as.data();
  split_matmul(m, n, k, [&](std::size_t i0, std::size_t rows, std::size_t j0, std::size_t cols) {
    const std::int8_t* ap = qap + i0 * k;
    const float* aS = asp + i0 * gpr;
    const Q* qp = q + j0 * k / q_per_row_den;
    const float* sp = s + j0 * gpr;
    float* cp = c + i0 * n + j0;
    fast ? fast_fn(ap, aS, qp, sp, cp, rows, cols, k, g) : scalar_fn(ap, aS, qp, sp, cp, rows, cols, k, g);
  });
}
}  // namespace

void matmul_nt_q8_int(const float* a, const std::int8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                      std::size_t k, std::size_t g) {
  int_matmul(a, q, 1, s, c, m, n, k, g, scalar::matmul_nt_q8_int_pre, avx2::matmul_nt_q8_int_pre);
}
void matmul_nt_q4_int(const float* a, const std::uint8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                      std::size_t k, std::size_t g) {
  int_matmul(a, q, 2, s, c, m, n, k, g, scalar::matmul_nt_q4_int_pre, avx2::matmul_nt_q4_int_pre);
}
void softmax_rows(float* x, std::size_t rows, std::size_t cols) {
  using_avx2() ? avx2::softmax_rows(x, rows, cols) : scalar::softmax_rows(x, rows, cols);
}
void rmsnorm_rows(const float* x, const float* w, float* out, std::size_t rows, std::size_t dim, float eps) {
  using_avx2() ? avx2::rmsnorm_rows(x, w, out, rows, dim, eps) : scalar::rmsnorm_rows(x, w, out, rows, dim, eps);
}
void silu(const float* x, float* out, std::size_t n) {
  using_avx2() ? avx2::silu(x, out, n) : scalar::silu(x, out, n);
}
void swiglu(const float* gate, const float* up, float* out, std::size_t n) {
  using_avx2() ? avx2::swiglu(gate, up, out, n) : scalar::swiglu(gate, up, out, n);
}
void layernorm_rows(const float* x, const float* w, const float* b, float* out, std::size_t rows, std::size_t dim, float eps) {
  using_avx2() ? avx2::layernorm_rows(x, w, b, out, rows, dim, eps) : scalar::layernorm_rows(x, w, b, out, rows, dim, eps);
}
void gelu(const float* x, float* out, std::size_t n) {
  using_avx2() ? avx2::gelu(x, out, n) : scalar::gelu(x, out, n);
}

}  // namespace ember::kernels
