#include "ember/kvpool.hpp"

#include <algorithm>
#include <cstring>

namespace ember {

KVPool::KVPool(std::size_t n_layers, std::size_t n_heads, std::size_t head_dim, std::size_t page_size, std::size_t max_pages)
    : layers_(n_layers), heads_(n_heads), hd_(head_dim), page_size_(page_size), max_pages_(max_pages),
      floats_per_half_(n_layers * n_heads * page_size * head_dim) {
  if (n_layers == 0 || n_heads == 0 || head_dim == 0 || page_size == 0) throw std::invalid_argument("KVPool dimensions must be positive");
}

float* KVPool::base(int page) const {
  if (page < 0 || static_cast<std::size_t>(page) >= data_.size() || refs_[static_cast<std::size_t>(page)] <= 0)
    throw std::logic_error("KVPool: page is not allocated");
  return data_[static_cast<std::size_t>(page)].get();
}

int KVPool::alloc() {
  if (max_pages_ != 0 && in_use_ >= max_pages_) throw PoolExhausted();
  int id;
  if (!free_.empty()) {
    id = free_.back();
    free_.pop_back();
    std::fill_n(data_[static_cast<std::size_t>(id)].get(), 2 * floats_per_half_, 0.0f);
  } else {
    id = static_cast<int>(data_.size());
    data_.emplace_back(new float[2 * floats_per_half_]());  // value-initialized: zeros
    refs_.push_back(0);
  }
  refs_[static_cast<std::size_t>(id)] = 1;
  peak_ = std::max(peak_, ++in_use_);
  return id;
}

void KVPool::retain(int page) {
  base(page);  // validates
  ++refs_[static_cast<std::size_t>(page)];
}

void KVPool::release(int page) {
  base(page);
  if (--refs_[static_cast<std::size_t>(page)] == 0) {
    free_.push_back(page);
    --in_use_;
  }
}

int KVPool::copy(int page) {
  const float* src = base(page);
  const int id = alloc();  // may grow data_, so take the source pointer again afterwards
  (void)src;
  std::memcpy(data_[static_cast<std::size_t>(id)].get(), data_[static_cast<std::size_t>(page)].get(), 2 * floats_per_half_ * sizeof(float));
  return id;
}

int KVPool::refs(int page) const {
  base(page);
  return refs_[static_cast<std::size_t>(page)];
}

}  // namespace ember
