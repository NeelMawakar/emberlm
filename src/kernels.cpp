#include <atomic>

#include "ember/kernels.hpp"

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

void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k) {
  using_avx2() ? avx2::matmul_nt(a, b, c, m, n, k) : scalar::matmul_nt(a, b, c, m, n, k);
}
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t g) {
  using_avx2() ? avx2::matmul_nt_q8(a, q, s, c, m, n, k, g) : scalar::matmul_nt_q8(a, q, s, c, m, n, k, g);
}
void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* s, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t g) {
  using_avx2() ? avx2::matmul_nt_q4(a, q, s, c, m, n, k, g) : scalar::matmul_nt_q4(a, q, s, c, m, n, k, g);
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

}  // namespace ember::kernels
