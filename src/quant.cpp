#include "ember/quant.hpp"

#include <cmath>
#include <stdexcept>

#include "ember/kernels.hpp"

namespace ember {

QMatrix QMatrix::quantize(const float* w, std::size_t rows, std::size_t cols, int bits, std::size_t group) {
  if (bits != 8 && bits != 4) throw std::invalid_argument("bits must be 8 or 4");
  if (rows == 0 || cols == 0 || group == 0 || group % 2 != 0 || cols % group != 0)
    throw std::invalid_argument("cols must be a positive multiple of an even group size");
  QMatrix m;
  m.rows_ = rows; m.cols_ = cols; m.group_ = group; m.bits_ = bits;
  const std::size_t gpr = cols / group;
  m.scales_.assign(rows * gpr, 0.0f);
  m.q_.assign(bits == 8 ? rows * cols : rows * cols / 2, 0);
  const float qmax = bits == 8 ? 127.0f : 7.0f;
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t g = 0; g < gpr; ++g) {
      const float* p = w + r * cols + g * group;
      float amax = 0.0f;
      for (std::size_t i = 0; i < group; ++i) {
        if (!std::isfinite(p[i])) throw std::invalid_argument("weights must be finite");
        amax = std::fmax(amax, std::fabs(p[i]));
      }
      const float scale = amax / qmax;  // 0 for an all-zero group, which then quantizes to all zeros
      m.scales_[r * gpr + g] = scale;
      for (std::size_t i = 0; i < group; ++i) {
        const float q = scale == 0.0f ? 0.0f : std::fmin(qmax, std::fmax(-qmax, std::nearbyint(p[i] / scale)));
        const std::size_t idx = r * cols + g * group + i;
        if (bits == 8) m.q_[idx] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        else {
          const auto nib = static_cast<std::uint8_t>(static_cast<int>(q) + 8);
          m.q_[idx / 2] = static_cast<std::uint8_t>(m.q_[idx / 2] | (idx % 2 == 0 ? nib : nib << 4));
        }
      }
    }
  return m;
}

QMatrix QMatrix::view(const std::uint8_t* q, const float* scales, std::size_t rows, std::size_t cols, int bits,
                      std::size_t group) {
  if (bits != 8 && bits != 4) throw std::invalid_argument("bits must be 8 or 4");
  if (rows == 0 || cols == 0 || group == 0 || group % 2 != 0 || cols % group != 0 || !q || !scales)
    throw std::invalid_argument("cols must be a positive multiple of an even group size");
  QMatrix m;
  m.rows_ = rows; m.cols_ = cols; m.group_ = group; m.bits_ = bits;
  m.qp_ = q;
  m.sp_ = scales;
  return m;
}

void QMatrix::dequantize(float* out) const {
  const std::size_t gpr = cols_ / group_;
  for (std::size_t r = 0; r < rows_; ++r)
    for (std::size_t c = 0; c < cols_; ++c) {
      const std::size_t idx = r * cols_ + c;
      int q;
      if (bits_ == 8) q = static_cast<std::int8_t>(q_data()[idx]);
      else q = static_cast<int>((q_data()[idx / 2] >> (idx % 2 == 0 ? 0 : 4)) & 0xF) - 8;
      out[idx] = static_cast<float>(q) * scales()[r * gpr + c / group_];
    }
}

void QMatrix::matmul(const float* a, float* c, std::size_t m) const {
  if (empty()) throw std::logic_error("empty QMatrix");
  if (int_act_) {
    if (bits_ == 8) kernels::matmul_nt_q8_int(a, reinterpret_cast<const std::int8_t*>(q_data()), scales(), c, m, rows_, cols_, group_);
    else kernels::matmul_nt_q4_int(a, q_data(), scales(), c, m, rows_, cols_, group_);
    return;
  }
  if (bits_ == 8) kernels::matmul_nt_q8(a, reinterpret_cast<const std::int8_t*>(q_data()), scales(), c, m, rows_, cols_, group_);
  else kernels::matmul_nt_q4(a, q_data(), scales(), c, m, rows_, cols_, group_);
}

}  // namespace ember
