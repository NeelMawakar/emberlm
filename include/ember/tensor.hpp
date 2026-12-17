#pragma once
// A dense, row-major float tensor with 64-byte aligned storage.
//
// Alignment matters because the AVX2 kernels added later load 32-byte vectors, and
// weights mapped from a file start on a 64-byte boundary too (one cache line).
// A Tensor either owns its memory or is a non-owning view of memory someone else
// holds (for example a memory-mapped weights file).

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

namespace ember {

constexpr std::size_t kAlignment = 64;
constexpr std::size_t kMaxDims = 4;

class Tensor {
 public:
  Tensor() = default;

  // Owning tensor of zeros. Throws std::invalid_argument for an empty or too long
  // shape or a zero-sized dimension, and std::length_error if the size overflows.
  explicit Tensor(std::initializer_list<std::size_t> shape);
  explicit Tensor(std::span<const std::size_t> shape);

  // Non-owning view. `data` must stay valid while the view is used. Throws
  // std::invalid_argument if `data` is null or not aligned to kAlignment bytes.
  static Tensor view(float* data, std::span<const std::size_t> shape);

  std::size_t rank() const { return rank_; }
  std::size_t dim(std::size_t i) const;  // throws std::out_of_range
  std::size_t size() const { return size_; }
  std::span<const std::size_t> shape() const { return {shape_.data(), rank_}; }

  float* data() { return data_; }
  const float* data() const { return data_; }
  std::span<float> span() { return {data_, size_}; }
  std::span<const float> span() const { return {data_, size_}; }

  // Element access by index, one index per dimension. Bounds-checked, throws
  // std::out_of_range. Kernels use data() directly; this is for tests and glue.
  float& at(std::initializer_list<std::size_t> index);
  const float& at(std::initializer_list<std::size_t> index) const;

  // Same memory, new shape with the same element count (a view when this is a view).
  Tensor reshaped(std::span<const std::size_t> new_shape) const;

  bool owns_memory() const { return storage_ != nullptr; }

 private:
  struct AlignedFree {
    void operator()(float* p) const;
  };
  std::size_t offset_of(std::initializer_list<std::size_t> index) const;
  void set_shape(std::span<const std::size_t> shape);

  std::shared_ptr<float> storage_;  // shared so that reshaped() tensors keep memory alive
  float* data_ = nullptr;
  std::array<std::size_t, kMaxDims> shape_{};
  std::size_t rank_ = 0;
  std::size_t size_ = 0;
};

}  // namespace ember
