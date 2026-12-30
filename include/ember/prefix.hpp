#pragma once
// A trie of prompt prefixes whose keys and values are already computed and kept in KVPool pages, so a request that starts
// like an earlier one reuses that work instead of running those positions through the model again.
//
// One trie node is one full page of prompt tokens (page_size tokens); the path from the root spells the whole prefix, which
// matters because a position's keys and values depend on every token before it. A node's page is found by comparing the
// actual tokens (not a hash), so a collision cannot hand out the wrong page. The index owns one reference to each page it
// lists. Only pages made of prompt tokens are indexed; they are never written again, so sharing needs no copying in the
// scheduler (KVCache still copies on write if some caller truncates into a shared page).
//
// Eviction: pages only the index references are dropped, least recently used leaf first, when the scheduler needs room.
// The idea of sharing and of indexing by prefix follows vLLM's automatic prefix caching and SGLang's RadixAttention
// (Zheng et al., 2023); this is a small original version of it.

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "ember/kvpool.hpp"

namespace ember {

class PrefixIndex {
 public:
  explicit PrefixIndex(KVPool& pool) : pool_(pool) {}
  ~PrefixIndex() { clear(); }
  PrefixIndex(const PrefixIndex&) = delete;
  PrefixIndex& operator=(const PrefixIndex&) = delete;

  // The pages of the longest indexed prefix of `tokens`, at most `max_pages` of them. They are not retained: the caller
  // adopts them (KVCache::adopt_prefix) before anything can evict them. Marks the path as recently used.
  std::vector<int> match(std::span<const std::int32_t> tokens, std::size_t max_pages);

  // Index the full pages of `tokens` that `pages` (a cache's page table) holds: pages[i] holds tokens [i*P, (i+1)*P).
  // Existing nodes are kept (their page has the same contents); new ones retain the page. Partial last pages are ignored.
  void insert(std::span<const std::int32_t> tokens, const std::vector<int>& pages);

  // Free the least recently used leaf that only the index references. False if there is none.
  bool evict_one();
  // Pages that only the index references, i.e. what repeated evict_one() would free.
  std::size_t evictable_pages() const;
  std::size_t pages() const { return live_; }
  void clear();

 private:
  struct Node {
    int parent = -1, page = -1;
    std::vector<std::int32_t> tokens;
    std::map<std::vector<std::int32_t>, int> children;
    std::uint64_t used = 0;
    bool alive = false;
  };
  int child(int node, std::span<const std::int32_t> block) const;
  KVPool& pool_;
  std::vector<Node> nodes_ = std::vector<Node>(1);  // node 0 is the root and holds no page
  std::vector<int> free_nodes_;
  std::size_t live_ = 0;
  std::uint64_t clock_ = 0;
};

}  // namespace ember
