#pragma once
// Fixed-size pages of key/value storage with reference counts, the memory behind KVCache and the prefix index.
//
// Idea: Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023):
// a sequence's keys and values live in equal pages found through a table, so memory is allocated as the sequence grows,
// is never fragmented, and a page can belong to several sequences at once (shared prompt prefixes).
//
// A page holds `page_size` consecutive positions for every layer and head: K and V, each [layer][head][position][head_dim].
// A page with more than one reference must not be written (copy it first: copy-on-write is the caller's job, see KVCache).
// Not thread safe; the scheduler's engine thread owns the pool. Pages never move, so pointers stay valid until release.

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ember {

struct PoolExhausted : std::runtime_error {
  PoolExhausted() : std::runtime_error("KV page pool is exhausted") {}
};

class KVPool {
 public:
  // max_pages 0 means unbounded. Throws std::invalid_argument for a zero dimension.
  KVPool(std::size_t n_layers, std::size_t n_heads, std::size_t head_dim, std::size_t page_size, std::size_t max_pages = 0);

  std::size_t page_size() const { return page_size_; }
  std::size_t layers() const { return layers_; }
  std::size_t heads() const { return heads_; }
  std::size_t head_dim() const { return hd_; }
  std::size_t page_bytes() const { return 2 * floats_per_half_ * sizeof(float); }
  std::size_t max_pages() const { return max_pages_; }
  std::size_t pages_in_use() const { return in_use_; }
  std::size_t peak_pages() const { return peak_; }
  // Pages that can still be allocated (SIZE_MAX-like large value when unbounded).
  std::size_t free_pages() const { return max_pages_ == 0 ? static_cast<std::size_t>(-1) : max_pages_ - in_use_; }

  int alloc();                // a zeroed page with one reference; throws PoolExhausted
  void retain(int page);      // one more reference
  void release(int page);     // one fewer; the page is recycled at zero
  int copy(int page);         // a new page with the same contents and one reference (does not touch `page`'s count)
  int refs(int page) const;

  float* k(int page, std::size_t layer, std::size_t head) { return base(page) + (layer * heads_ + head) * page_size_ * hd_; }
  float* v(int page, std::size_t layer, std::size_t head) {
    return base(page) + floats_per_half_ + (layer * heads_ + head) * page_size_ * hd_;
  }
  const float* k(int page, std::size_t layer, std::size_t head) const { return const_cast<KVPool*>(this)->k(page, layer, head); }
  const float* v(int page, std::size_t layer, std::size_t head) const { return const_cast<KVPool*>(this)->v(page, layer, head); }

 private:
  float* base(int page) const;
  std::size_t layers_, heads_, hd_, page_size_, max_pages_;
  std::size_t floats_per_half_;
  std::vector<std::unique_ptr<float[]>> data_;
  std::vector<int> refs_;
  std::vector<int> free_;
  std::size_t in_use_ = 0, peak_ = 0;
};

}  // namespace ember
