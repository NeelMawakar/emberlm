#pragma once
// Tensor kernels on raw float pointers, row-major. Each exists in a scalar version
// (the plain definition, using std::exp) and an AVX2+FMA version. The unprefixed
// functions pick AVX2 when the CPU has it (checked once at run time), so one binary
// runs everywhere. Tests compare the two versions with each other and with a
// double precision reference.
//
// Pointers must not overlap unless a function says it works in place. Alignment is
// not required (the AVX2 code uses unaligned loads, which cost nothing on aligned data).

#include <cstddef>

namespace ember::kernels {

bool avx2_supported();           // CPU has AVX2 and FMA, and this build targets x86-64
void force_scalar(bool on);      // make the dispatching functions use scalar code (benchmarks, tests)
bool using_avx2();               // what the dispatching functions will do now

// c[m,n] = a[m,k] * b[n,k]^T. Weights are stored [out, in], so this is x @ W^T.
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);

// Softmax over each of `rows` rows of length `cols`, in place. Entries equal to
// -infinity get probability 0; a row whose entries are all -infinity gives NaN.
void softmax_rows(float* x, std::size_t rows, std::size_t cols);

// out = x / sqrt(mean(x^2) + eps) * weight, per row of length `dim`. In place is allowed.
void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps);

// silu(x) = x * sigmoid(x), out may equal x.
void silu(const float* x, float* out, std::size_t n);

// SwiGLU: out = silu(gate) * up. out may equal gate or up.
void swiglu(const float* gate, const float* up, float* out, std::size_t n);

namespace scalar {
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);
void softmax_rows(float* x, std::size_t rows, std::size_t cols);
void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps);
void silu(const float* x, float* out, std::size_t n);
void swiglu(const float* gate, const float* up, float* out, std::size_t n);
}  // namespace scalar

// Only call these when avx2_supported() is true.
namespace avx2 {
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);
void softmax_rows(float* x, std::size_t rows, std::size_t cols);
void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps);
void silu(const float* x, float* out, std::size_t n);
void swiglu(const float* gate, const float* up, float* out, std::size_t n);
}  // namespace avx2

}  // namespace ember::kernels
