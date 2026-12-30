#include "ember/prefix.hpp"

namespace ember {

int PrefixIndex::child(int node, std::span<const std::int32_t> block) const {
  const auto it = nodes_[static_cast<std::size_t>(node)].children.find(std::vector<std::int32_t>(block.begin(), block.end()));
  return it == nodes_[static_cast<std::size_t>(node)].children.end() ? -1 : it->second;
}

std::vector<int> PrefixIndex::match(std::span<const std::int32_t> tokens, std::size_t max_pages) {
  const std::size_t P = pool_.page_size();
  std::vector<int> out;
  int at = 0;
  ++clock_;
  while (out.size() < max_pages && (out.size() + 1) * P <= tokens.size()) {
    const int c = child(at, tokens.subspan(out.size() * P, P));
    if (c < 0) break;
    nodes_[static_cast<std::size_t>(c)].used = clock_;
    out.push_back(nodes_[static_cast<std::size_t>(c)].page);
    at = c;
  }
  return out;
}

void PrefixIndex::insert(std::span<const std::int32_t> tokens, const std::vector<int>& pages) {
  const std::size_t P = pool_.page_size();
  int at = 0;
  ++clock_;
  for (std::size_t i = 0; (i + 1) * P <= tokens.size() && i < pages.size(); ++i) {
    const auto block = tokens.subspan(i * P, P);
    int c = child(at, block);
    if (c < 0) {
      if (free_nodes_.empty()) {
        c = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
      } else {
        c = free_nodes_.back();
        free_nodes_.pop_back();
      }
      Node& n = nodes_[static_cast<std::size_t>(c)];
      n.parent = at, n.page = pages[i], n.tokens.assign(block.begin(), block.end()), n.alive = true;
      pool_.retain(n.page);
      nodes_[static_cast<std::size_t>(at)].children.emplace(n.tokens, c);
      ++live_;
    }
    nodes_[static_cast<std::size_t>(c)].used = clock_;
    at = c;
  }
}

bool PrefixIndex::evict_one() {
  int best = -1;
  for (std::size_t i = 1; i < nodes_.size(); ++i) {
    const Node& n = nodes_[i];
    if (n.alive && n.children.empty() && pool_.refs(n.page) == 1 && (best < 0 || n.used < nodes_[static_cast<std::size_t>(best)].used))
      best = static_cast<int>(i);
  }
  if (best < 0) return false;
  Node& n = nodes_[static_cast<std::size_t>(best)];
  nodes_[static_cast<std::size_t>(n.parent)].children.erase(n.tokens);
  pool_.release(n.page);
  n = Node{};
  free_nodes_.push_back(best);
  --live_;
  return true;
}

std::size_t PrefixIndex::evictable_pages() const {
  std::size_t k = 0;
  for (std::size_t i = 1; i < nodes_.size(); ++i)
    if (nodes_[i].alive && pool_.refs(nodes_[i].page) == 1) ++k;
  return k;
}

void PrefixIndex::clear() {
  for (std::size_t i = 1; i < nodes_.size(); ++i)
    if (nodes_[i].alive) pool_.release(nodes_[i].page);
  nodes_.assign(1, Node{});
  free_nodes_.clear();
  live_ = 0;
}

}  // namespace ember
