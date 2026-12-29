#include <algorithm>
#include <cmath>
#include <limits>

#include "ember/kernels.hpp"

namespace ember::kernels::scalar {
// Integer dot product of one group; exact in int32 (at most 127 * 127 * group).
void matmul_nt_q8_int_pre(const std::int8_t* qa, const float* as, const std::int8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        std::int32_t s = 0;
        for (std::size_t t = 0; t < group; ++t) s += std::int32_t(qa[i * k + g * group + t]) * std::int32_t(q[j * k + g * group + t]);
        acc += static_cast<float>(s) * (scales[j * gpr + g] * as[i * gpr + g]);
      }
      c[i * n + j] = acc;
    }
}

void matmul_nt_q4_int_pre(const std::int8_t* qa, const float* as, const std::uint8_t* q, const float* scales, float* c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        std::int32_t s = 0;
        for (std::size_t t = 0; t < group; ++t) {
          const std::size_t idx = j * k + g * group + t;
          const int w = ((q[idx / 2] >> (idx % 2 == 0 ? 0 : 4)) & 0xF) - 8;
          s += std::int32_t(qa[i * k + g * group + t]) * w;
        }
        acc += static_cast<float>(s) * (scales[j * gpr + g] * as[i * gpr + g]);
      }
      c[i * n + j] = acc;
    }
}


void matmul_nt(const float* a, const float* b, float* c, std::size_t m, std::size_t n, std::size_t k) {
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (std::size_t p = 0; p < k; ++p) sum += a[i * k + p] * b[j * k + p];
      c[i * n + j] = sum;
    }
  }
}

// Each group's integer dot product is summed first and scaled once: sum_g scale_g * sum_i a_i q_i.
void matmul_nt_q8(const float* a, const std::int8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        float s = 0.0f;
        for (std::size_t t = 0; t < group; ++t) s += a[i * k + g * group + t] * static_cast<float>(q[j * k + g * group + t]);
        acc += s * scales[j * gpr + g];
      }
      c[i * n + j] = acc;
    }
}

void matmul_nt_q4(const float* a, const std::uint8_t* q, const float* scales, float* c, std::size_t m, std::size_t n,
                  std::size_t k, std::size_t group) {
  const std::size_t gpr = k / group;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::size_t g = 0; g < gpr; ++g) {
        float s = 0.0f;
        for (std::size_t t = 0; t < group; ++t) {
          const std::size_t idx = j * k + g * group + t;
          const int v = ((q[idx / 2] >> (idx % 2 == 0 ? 0 : 4)) & 0xF) - 8;
          s += a[i * k + g * group + t] * static_cast<float>(v);
        }
        acc += s * scales[j * gpr + g];
      }
      c[i * n + j] = acc;
    }
}

void softmax_rows(float* x, std::size_t rows, std::size_t cols) {
  for (std::size_t r = 0; r < rows; ++r) {
    float* row = x + r * cols;
    float mx = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < cols; ++i) mx = std::max(mx, row[i]);
    float sum = 0.0f;
    for (std::size_t i = 0; i < cols; ++i) {
      row[i] = std::exp(row[i] - mx);
      sum += row[i];
    }
    const float inv = 1.0f / sum;
    for (std::size_t i = 0; i < cols; ++i) row[i] *= inv;
  }
}

void rmsnorm_rows(const float* x, const float* weight, float* out, std::size_t rows, std::size_t dim,
                  float eps) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * dim;
    float* o = out + r * dim;
    float ss = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) ss += in[i] * in[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (std::size_t i = 0; i < dim; ++i) o[i] = in[i] * scale * weight[i];
  }
}

void silu(const float* x, float* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
}

void swiglu(const float* gate, const float* up, float* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

void layernorm_rows(const float* x, const float* weight, const float* bias, float* out, std::size_t rows,
                    std::size_t dim, float eps) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * dim;
    float* o = out + r * dim;
    float mean = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) mean += in[i];
    mean /= static_cast<float>(dim);
    float var = 0.0f;  // two passes: the one-pass sum(x^2) - mean^2 loses precision when the mean is large
    for (std::size_t i = 0; i < dim; ++i) var += (in[i] - mean) * (in[i] - mean);
    const float scale = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
    for (std::size_t i = 0; i < dim; ++i) o[i] = (in[i] - mean) * scale * weight[i] + bias[i];
  }
}

void gelu(const float* x, float* out, std::size_t n) {
  constexpr float k = 0.7978845608028654f;  // sqrt(2 / pi)
  for (std::size_t i = 0; i < n; ++i) out[i] = 0.5f * x[i] * (1.0f + std::tanh(k * (x[i] + 0.044715f * x[i] * x[i] * x[i])));
}

}  // namespace ember::kernels::scalar
