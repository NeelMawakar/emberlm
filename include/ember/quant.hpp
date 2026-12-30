#pragma once
// Weight-only quantization of a [rows, cols] matrix (stored [out, in], like matmul_nt's b).
//
// Each row is cut into groups of `group` consecutive weights. A group stores one float scale
// s = max|w| / qmax and integers q = round(w / s), so w ~ q * s, with qmax = 127 (8-bit) or 7 (4-bit).
// That is symmetric "absmax" quantization with a small group, as in llama.cpp's Q8_0 and in the
// group-wise scheme of Dettmers & Zettlemoyer, "The case for 4-bit precision" (2022), but written
// here from that description. Activations stay float, so only the weight reads shrink.
//
// 4-bit values are stored offset by 8 (0..15) two per byte, the even element in the low nibble.
// The values -8 and 8 never occur: q is clamped to [-7, 7].

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ember {

class QMatrix {
 public:
  QMatrix() = default;
  // bits must be 8 or 4. cols must be a multiple of group, and group must be even.
  // Throws std::invalid_argument otherwise, or if any weight is NaN or infinite.
  static QMatrix quantize(const float* w, std::size_t rows, std::size_t cols, int bits, std::size_t group = 32);

  // A matrix whose codes and scales live in memory the caller keeps alive (a memory-mapped quantized file,
  // see qformat.hpp). Nothing is copied. Same layout and requirements as quantize(); throws
  // std::invalid_argument for a bad shape. The data is not inspected here.
  static QMatrix view(const std::uint8_t* q, const float* scales, std::size_t rows, std::size_t cols, int bits,
                      std::size_t group);

  bool empty() const { return rows_ == 0; }
  std::size_t rows() const { return rows_; }
  std::size_t cols() const { return cols_; }
  int bits() const { return bits_; }
  std::size_t group() const { return group_; }
  std::size_t bytes() const { return q_bytes() + rows_ * (cols_ / (group_ ? group_ : 1)) * sizeof(float); }

  // out[rows * cols] = the weights as the matmul sees them (q * scale).
  void dequantize(float* out) const;

  // c[m, rows] = a[m, cols] * W^T, using the AVX2 kernel when the CPU has it.
  void matmul(const float* a, float* c, std::size_t m) const;

  // When on, matmul() quantizes the activations to int8 per group and uses integer dot products (see kernels.hpp).
  // Faster on some CPUs, and less exact: activation rounding adds error to every product.
  void set_int_activations(bool on) { int_act_ = on; }
  bool int_activations() const { return int_act_; }

  const std::uint8_t* q_data() const { return q_.empty() ? qp_ : q_.data(); }
  const float* scales() const { return scales_.empty() ? sp_ : scales_.data(); }

 private:
  std::size_t rows_ = 0, cols_ = 0, group_ = 0;
  int bits_ = 0;
  bool int_act_ = false;
  std::size_t q_bytes() const { return bits_ == 8 ? rows_ * cols_ : rows_ * cols_ / 2; }
  const std::uint8_t* qp_ = nullptr;  // only for view(): the caller's memory (an owning matrix uses q_, so copies stay valid)
  const float* sp_ = nullptr;
  std::vector<std::uint8_t> q_;  // 8-bit: int8 two's complement; 4-bit: packed nibbles
  std::vector<float> scales_;    // [rows][cols / group]
};

}  // namespace ember
