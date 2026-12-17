#include "ember/tensor.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace ember {

void Tensor::AlignedFree::operator()(float* p) const { std::free(p); }

void Tensor::set_shape(std::span<const std::size_t> shape) {
  if (shape.empty() || shape.size() > kMaxDims)
    throw std::invalid_argument("tensor rank must be between 1 and 4");
  std::size_t n = 1;
  for (std::size_t d : shape) {
    if (d == 0) throw std::invalid_argument("tensor dimensions must be non-zero");
    if (n > std::numeric_limits<std::size_t>::max() / d / sizeof(float))
      throw std::length_error("tensor is too large");
    n *= d;
  }
  shape_ = {};
  for (std::size_t i = 0; i < shape.size(); ++i) shape_[i] = shape[i];
  rank_ = shape.size();
  size_ = n;
}

Tensor::Tensor(std::initializer_list<std::size_t> shape)
    : Tensor(std::span<const std::size_t>(shape.begin(), shape.size())) {}

Tensor::Tensor(std::span<const std::size_t> shape) {
  set_shape(shape);
  // aligned_alloc requires the size to be a multiple of the alignment.
  std::size_t bytes = (size_ * sizeof(float) + kAlignment - 1) / kAlignment * kAlignment;
  void* p = std::aligned_alloc(kAlignment, bytes);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  storage_.reset(static_cast<float*>(p), AlignedFree{});
  data_ = storage_.get();
}

Tensor Tensor::view(float* data, std::span<const std::size_t> shape) {
  if (!data) throw std::invalid_argument("view of null pointer");
  if (reinterpret_cast<std::uintptr_t>(data) % kAlignment != 0)
    throw std::invalid_argument("view data must be 64-byte aligned");
  Tensor t;
  t.set_shape(shape);
  t.data_ = data;
  return t;
}

std::size_t Tensor::dim(std::size_t i) const {
  if (i >= rank_) throw std::out_of_range("dimension index out of range");
  return shape_[i];
}

std::size_t Tensor::offset_of(std::initializer_list<std::size_t> index) const {
  if (index.size() != rank_) throw std::out_of_range("wrong number of indices");
  std::size_t off = 0, i = 0;
  for (std::size_t x : index) {
    if (x >= shape_[i]) throw std::out_of_range("index out of range");
    off = off * shape_[i] + x;
    ++i;
  }
  return off;
}

float& Tensor::at(std::initializer_list<std::size_t> index) { return data_[offset_of(index)]; }
const float& Tensor::at(std::initializer_list<std::size_t> index) const {
  return data_[offset_of(index)];
}

Tensor Tensor::reshaped(std::span<const std::size_t> new_shape) const {
  Tensor t = *this;
  t.set_shape(new_shape);
  if (t.size_ != size_) throw std::invalid_argument("reshape must keep the element count");
  return t;
}

}  // namespace ember
