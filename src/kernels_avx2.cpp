// AVX2 + FMA kernels. Each function carries the target attribute, so the rest of the
// library is compiled for plain x86-64 and the dispatcher decides at run time.
//
// exp() is the single-precision polynomial from Cephes (S. Moshier, "expf"): write
// x = n ln2 + r with |r| <= ln2/2, approximate e^r by a degree-5 polynomial, and build
// 2^n by adding n to the exponent bits. Relative error is about 1e-7.

#include "ember/kernels.hpp"

#if defined(__x86_64__)
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#define EMBER_AVX2 __attribute__((target("avx2,fma")))

namespace ember::kernels::avx2 {
namespace {

EMBER_AVX2 inline float hsum(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

EMBER_AVX2 inline float hmax(__m256 v) {
  __m128 lo = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

EMBER_AVX2 inline __m256 exp8(__m256 x) {
  const __m256 underflow = _mm256_cmp_ps(x, _mm256_set1_ps(-87.3f), _CMP_LT_OQ);  // result 0 (also -inf)
  // min/max return their second operand when either is NaN, so x goes second: NaN passes through.
  x = _mm256_min_ps(_mm256_set1_ps(88.0f), x);
  x = _mm256_max_ps(_mm256_set1_ps(-87.3f), x);
  __m256 fn = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fn, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(fn, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  __m256 y = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fn), _mm256_set1_epi32(127)), 23);
  y = _mm256_mul_ps(y, _mm256_castsi256_ps(pow2));
  return _mm256_andnot_ps(underflow, y);
}

// 1 / (1 + e^-x); for large negative x, e^-x overflows to a huge number and the quotient is 0.
EMBER_AVX2 inline __m256 silu8(__m256 x) {
  __m256 e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
  // exp8 clamps its input at 88, so e is finite (about 1.6e38); 1 + e stays finite.
  __m256 y = _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
  // silu(x) is below 1e-37 in magnitude for x < -88; the clamp in exp8 would otherwise leave -6e-9 at -1e30.
  return _mm256_andnot_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-88.0f), _CMP_LT_OQ), y);
}

// gelu(x) = 0.5 x (1 + tanh(u)), u = sqrt(2/pi) (x + 0.044715 x^3), with tanh(u) = 1 - 2 / (e^(2u) + 1).
// exp8 clamps, so for large |u| this saturates cleanly to +-1 (e^(2u) finite, never inf / inf).
EMBER_AVX2 inline __m256 gelu8(__m256 x) {
  const __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
  const __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f), _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), x3, x));
  const __m256 e = exp8(_mm256_add_ps(u, u));
  const __m256 t = _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
  return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_add_ps(_mm256_set1_ps(1.0f), t));
}

EMBER_AVX2 inline float dot(const float* a, const float* b, std::size_t k) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  std::size_t p = 0;
  for (; p + 16 <= k; p += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p), _mm256_loadu_ps(b + p), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p + 8), _mm256_loadu_ps(b + p + 8), s1);
  }
  for (; p + 8 <= k; p += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p), _mm256_loadu_ps(b + p), s0);
  float sum = hsum(_mm256_add_ps(s0, s1));
  for (; p < k; ++p) sum += a[p] * b[p];
  return sum;
}

// The last n < 8 elements go through a zero padded buffer, so every element is computed
// by the same vector arithmetic as the full blocks.
EMBER_AVX2 inline void tail_exp_shifted(const float* in, float* out, std::size_t n, __m256 shift) {
  alignas(32) float buf[8] = {};
  for (std::size_t i = 0; i < n; ++i) buf[i] = in[i];
  _mm256_store_ps(buf, exp8(_mm256_sub_ps(_mm256_load_ps(buf), shift)));
  for (std::size_t i = 0; i < n; ++i) out[i] = buf[i];
}

EMBER_AVX2 inline void tail_silu(const float* in, float* out, std::size_t n) {
  alignas(32) float buf[8] = {};
  for (std::size_t i = 0; i < n; ++i) buf[i] = in[i];
  _mm256_store_ps(buf, silu8(_mm256_load_ps(buf)));
  for (std::size_t i = 0; i < n; ++i) out[i] = buf[i];
}

}  // namespace

// Four rows of b at a time share each load of a. Rows of a are the outer loop; for the
// one-token case (m = 1) that streams every weight row exactly once.
EMBER_AVX2 void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n,
                          std::size_t k) {
  for (std::size_t i = 0; i < m; ++i) {
    const float* ar = a + i * k;
    float* cr = c + i * n;
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
      const float* b0 = b + j * k;
      const float* b1 = b0 + k;
      const float* b2 = b1 + k;
      const float* b3 = b2 + k;
      __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
      std::size_t p = 0;
      for (; p + 8 <= k; p += 8) {
        __m256 av = _mm256_loadu_ps(ar + p);
        s0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + p), s0);
        s1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + p), s1);
        s2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + p), s2);
        s3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + p), s3);
      }
      float r0 = hsum(s0), r1 = hsum(s1), r2 = hsum(s2), r3 = hsum(s3);
      for (; p < k; ++p) {
        r0 += ar[p] * b0[p];
        r1 += ar[p] * b1[p];
        r2 += ar[p] * b2[p];
        r3 += ar[p] * b3[p];
      }
      cr[j] = r0;
      cr[j + 1] = r1;
      cr[j + 2] = r2;
      cr[j + 3] = r3;
    }
    for (; j < n; ++j) cr[j] = dot(ar, b + j * k, k);
  }
}

EMBER_AVX2 void softmax_rows(float* x, std::size_t rows, std::size_t cols) {
  for (std::size_t r = 0; r < rows; ++r) {
    float* row = x + r * cols;
    __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    std::size_t i = 0;
    for (; i + 8 <= cols; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + i));
    float mx = hmax(vmax);
    for (; i < cols; ++i) mx = std::max(mx, row[i]);
    if (mx == -std::numeric_limits<float>::infinity()) {  // nothing to normalise: match the scalar NaN
      std::fill(row, row + cols, std::numeric_limits<float>::quiet_NaN());
      continue;
    }
    const __m256 vm = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= cols; i += 8) {
      __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(row + i), vm));
      _mm256_storeu_ps(row + i, e);
      vsum = _mm256_add_ps(vsum, e);
    }
    float sum = hsum(vsum);
    if (i < cols) {
      float e_tail[8];
      tail_exp_shifted(row + i, e_tail, cols - i, vm);
      for (std::size_t t = 0; t < cols - i; ++t) {
        row[i + t] = e_tail[t];
        sum += e_tail[t];
      }
    }
    const float inv = 1.0f / sum;
    const __m256 vi = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= cols; i += 8) _mm256_storeu_ps(row + i, _mm256_mul_ps(_mm256_loadu_ps(row + i), vi));
    for (; i < cols; ++i) row[i] *= inv;
  }
}

EMBER_AVX2 void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows,
                             std::size_t dim, float eps) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * dim;
    float* o = out + r * dim;
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
      __m256 v = _mm256_loadu_ps(in + i);
      acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = hsum(acc);
    for (; i < dim; ++i) ss += in[i] * in[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    const __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= dim; i += 8) {
      __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(in + i), vs), _mm256_loadu_ps(weight + i));
      _mm256_storeu_ps(o + i, v);
    }
    for (; i < dim; ++i) o[i] = in[i] * scale * weight[i];
  }
}

EMBER_AVX2 void gelu(const float* x, float* out, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, gelu8(_mm256_loadu_ps(x + i)));
  if (i < n) {
    alignas(32) float buf[8] = {};
    for (std::size_t t = 0; t < n - i; ++t) buf[t] = x[i + t];
    _mm256_store_ps(buf, gelu8(_mm256_load_ps(buf)));
    for (std::size_t t = 0; t < n - i; ++t) out[i + t] = buf[t];
  }
}

EMBER_AVX2 void layernorm_rows(const float* x, const float* weight, const float* bias, float* out, std::size_t rows,
                               std::size_t dim, float eps) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * dim;
    float* o = out + r * dim;
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(in + i));
    float sum = hsum(acc);
    for (; i < dim; ++i) sum += in[i];
    const float mean = sum / static_cast<float>(dim);
    const __m256 vm = _mm256_set1_ps(mean);
    acc = _mm256_setzero_ps();
    for (i = 0; i + 8 <= dim; i += 8) {
      const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(in + i), vm);
      acc = _mm256_fmadd_ps(d, d, acc);
    }
    float var = hsum(acc);
    for (; i < dim; ++i) var += (in[i] - mean) * (in[i] - mean);
    const float scale = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
    const __m256 vs = _mm256_set1_ps(scale);
    for (i = 0; i + 8 <= dim; i += 8) {
      const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(in + i), vm), vs);
      _mm256_storeu_ps(o + i, _mm256_fmadd_ps(d, _mm256_loadu_ps(weight + i), _mm256_loadu_ps(bias + i)));
    }
    for (; i < dim; ++i) o[i] = (in[i] - mean) * scale * weight[i] + bias[i];
  }
}

EMBER_AVX2 void silu(const float* x, float* out, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, silu8(_mm256_loadu_ps(x + i)));
  if (i < n) tail_silu(x + i, out + i, n - i);
}

EMBER_AVX2 void swiglu(const float* gate, const float* up, float* out, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 g = silu8(_mm256_loadu_ps(gate + i));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(g, _mm256_loadu_ps(up + i)));
  }
  if (i < n) {
    alignas(32) float ub[8] = {};
    for (std::size_t t = 0; t < n - i; ++t) ub[t] = up[i + t];
    float gb[8];
    tail_silu(gate + i, gb, n - i);
    for (std::size_t t = 0; t < n - i; ++t) out[i + t] = gb[t] * ub[t];
  }
}

// 8 int8 values -> 8 floats.
EMBER_AVX2 inline __m256 load_q8(const std::int8_t* p) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}
// 4 bytes = 8 nibbles (even element in the low half) -> 8 floats, minus the offset 8.
EMBER_AVX2 inline __m256 load_q4(const std::uint8_t* p) {
  std::int32_t w;
  std::memcpy(&w, p, 4);
  const __m128i b = _mm_cvtsi32_si128(w);
  const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
  const __m128i inter = _mm_unpacklo_epi8(lo, hi);  // lo0 hi0 lo1 hi1 ...
  const __m256i v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), _mm256_set1_epi32(8));
  return _mm256_cvtepi32_ps(v);
}

EMBER_AVX2 void matmul_nt_q8(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m,
                             std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        const float* ap = a + i * k + g * group;
        const std::int8_t* qp = q + j * k + g * group;
        __m256 s = _mm256_setzero_ps();
        std::size_t t = 0;
        for (; t + 8 <= group; t += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(ap + t), load_q8(qp + t), s);
        float r = hsum(s);
        for (; t < group; ++t) r += ap[t] * static_cast<float>(qp[t]);
        acc += r * scales[j * gpr + g];
      }
      c[i * n + j] = acc;
    }
}

EMBER_AVX2 void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m,
                             std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        const float* ap = a + i * k + g * group;
        const std::size_t base = j * k + g * group;  // even, because group is even and k is a multiple of it
        __m256 s = _mm256_setzero_ps();
        std::size_t t = 0;
        for (; t + 8 <= group; t += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(ap + t), load_q4(q + (base + t) / 2), s);
        float r = hsum(s);
        for (; t < group; ++t) {
          const std::size_t idx = base + t;
          r += ap[t] * static_cast<float>(((q[idx / 2] >> (idx % 2 == 0 ? 0 : 4)) & 0xF) - 8);
        }
        acc += r * scales[j * gpr + g];
      }
      c[i * n + j] = acc;
    }
}


// Dot product of 32 int8 pairs as an exact int32 sum, as 8 partial sums. AVX2's multiply-add wants one unsigned
// operand, so use |w| and give a the sign of w (sign(a, w)): |w| * (a * sgn w) = w * a. Values are at most 127
// in size, so a pair sum is at most 2 * 127 * 127 = 32258 and never saturates the int16 lanes of maddubs.
EMBER_AVX2 inline __m256i dot32_i8(__m256i w, __m256i a) {
  const __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
  return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}
EMBER_AVX2 inline std::int32_t hsum_i32(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}
// 16 bytes = 32 nibbles (even element in the low half) -> 32 signed int8 in element order, minus the offset 8.
EMBER_AVX2 inline __m256i unpack_q4_32(const std::uint8_t* p) {
  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i lo = _mm_and_si128(b, mask);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
  const __m256i v = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
  return _mm256_sub_epi8(v, _mm256_set1_epi8(8));
}

EMBER_AVX2 void matmul_nt_q8_int_pre(const std::int8_t* qa, const float* as, const std::int8_t* q, const float* scales,
                                     float* c, std::size_t m, std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        const std::int8_t* ap = qa + i * k + g * group;
        const std::int8_t* qp = q + j * k + g * group;
        __m256i s = _mm256_setzero_si256();
        std::size_t t = 0;
        for (; t + 32 <= group; t += 32)
          s = _mm256_add_epi32(s, dot32_i8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + t)),
                                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + t))));
        std::int32_t r = hsum_i32(s);
        for (; t < group; ++t) r += std::int32_t(ap[t]) * std::int32_t(qp[t]);
        acc += static_cast<float>(r) * (scales[j * gpr + g] * as[i * gpr + g]);
      }
      c[i * n + j] = acc;
    }
}

EMBER_AVX2 void matmul_nt_q4_int_pre(const std::int8_t* qa, const float* as, const std::uint8_t* q, const float* scales,
                                     float* c, std::size_t m, std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        const std::int8_t* ap = qa + i * k + g * group;
        const std::size_t base = j * k + g * group;  // even
        __m256i s = _mm256_setzero_si256();
        std::size_t t = 0;
        for (; t + 32 <= group; t += 32)
          s = _mm256_add_epi32(s, dot32_i8(unpack_q4_32(q + (base + t) / 2),
                                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap + t))));
        std::int32_t r = hsum_i32(s);
        for (; t < group; ++t) {
          const std::size_t idx = base + t;
          r += std::int32_t(ap[t]) * (((q[idx / 2] >> (idx % 2 == 0 ? 0 : 4)) & 0xF) - 8);
        }
        acc += static_cast<float>(r) * (scales[j * gpr + g] * as[i * gpr + g]);
      }
      c[i * n + j] = acc;
    }
}

}  // namespace ember::kernels::avx2

#else  // not x86-64: the dispatcher never calls these

namespace ember::kernels::avx2 {
void matmul_nt_q8(const float*, const std::int8_t*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t) {}
void matmul_nt_q4(const float*, const std::uint8_t*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t) {}
void matmul_nt_q8_int_pre(const std::int8_t*, const float*, const std::int8_t*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t) {}
void matmul_nt_q4_int_pre(const std::int8_t*, const float*, const std::uint8_t*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t) {}
void matmul_nt(const float*, const float*, float*, std::size_t, std::size_t, std::size_t) {}
void softmax_rows(float*, std::size_t, std::size_t) {}
void rmsnorm_rows(const float*, const float*, float*, std::size_t, std::size_t, float) {}
void silu(const float*, float*, std::size_t) {}
void swiglu(const float*, const float*, float*, std::size_t) {}
void layernorm_rows(const float*, const float*, const float*, float*, std::size_t, std::size_t, float) {}
void gelu(const float*, float*, std::size_t) {}
}  // namespace ember::kernels::avx2

#endif
