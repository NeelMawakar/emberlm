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
#include <cstdint>

namespace ember::kernels {

bool avx2_supported();           // CPU has AVX2 and FMA, and this build targets x86-64
void force_scalar(bool on);      // make the dispatching functions use scalar code (benchmarks, tests)
bool using_avx2();               // what the dispatching functions will do now

// c[m,n] = a[m,k] * b[n,k]^T. Weights are stored [out, in], so this is x @ W^T.
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);

// Quantized matmul: c[m,n] = a[m,k] * W^T where W[n,k] is stored as groups of `group` integers with one
// float scale each (see quant.hpp). q8: int8 values; q4: two 4-bit values per byte, offset by 8.
// k must be a multiple of group. Scalar and AVX2 sum in different orders, so they agree to float rounding.
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);
void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);

// Integer path (Version 2). Activations are quantized per group of `group` values, with the same absmax rule as
// the weights: a scale s = max|x| / 127 and integers round(x / s), so an all-zero group gives scale 0.
// qa is [m, k] int8 and as is [m, k / group] floats. quantize_activations has one implementation (it is not
// the hot loop), so every integer matmul sees the same bits.
void quantize_activations(const float* a, std::size_t m, std::size_t k, std::size_t group, std::int8_t* qa, float* as);
// c[m,n] = sum over groups of (int dot product of the group) * weight scale * activation scale. The integer
// dot products are exact, and scalar and AVX2 add the groups in the same order, so they agree bit for bit.
// Quantizes `a` itself, then runs the integer kernel (threaded like the float kernels).
void matmul_nt_q8_int(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                      std::size_t k, std::size_t group);
void matmul_nt_q4_int(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                      std::size_t k, std::size_t group);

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

// LayerNorm (Ba et al. 2016): (x - mean) / sqrt(var + eps) * weight + bias, per row, with the biased
// variance, as GPT-2 uses. `out` may equal `x`.
// GELU in the tanh form GPT-2 uses ("gelu_new"): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
void layernorm_rows(const float* x, const float* weight, const float* bias, float* out, std::size_t rows,
                    std::size_t dim, float eps);
void gelu(const float* x, float* out, std::size_t n);

namespace scalar {
// Integer kernels on activations already quantized by quantize_activations.
void matmul_nt_q8_int_pre(const std::int8_t* qa, const float* as, const std::int8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group);
void matmul_nt_q4_int_pre(const std::int8_t* qa, const float* as, const std::uint8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group);
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);
void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);
void softmax_rows(float* x, std::size_t rows, std::size_t cols);
void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps);
void silu(const float* x, float* out, std::size_t n);
void swiglu(const float* gate, const float* up, float* out, std::size_t n);
void layernorm_rows(const float* x, const float* weight, const float* bias, float* out, std::size_t rows,
                    std::size_t dim, float eps);
void gelu(const float* x, float* out, std::size_t n);
}  // namespace scalar

// Only call these when avx2_supported() is true.
namespace avx2 {
void matmul_nt_q8_int_pre(const std::int8_t* qa, const float* as, const std::int8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group);
void matmul_nt_q4_int_pre(const std::int8_t* qa, const float* as, const std::uint8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group);
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);
void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group);
void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k);
void softmax_rows(float* x, std::size_t rows, std::size_t cols);
void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps);
void silu(const float* x, float* out, std::size_t n);
void swiglu(const float* gate, const float* up, float* out, std::size_t n);
void layernorm_rows(const float* x, const float* weight, const float* bias, float* out, std::size_t rows,
                    std::size_t dim, float eps);
void gelu(const float* x, float* out, std::size_t n);
}  // namespace avx2

}  // namespace ember::kernels
