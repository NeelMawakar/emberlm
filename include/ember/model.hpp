#pragma once
// A decoder-only transformer whose weights are memory-mapped from a file (docs/FORMAT.md). Two
// architectures share the code: Llama-style (RMSNorm, rotary embeddings, SwiGLU, no biases; written by
// reference/build.py) and GPT-2 (learned positions, LayerNorm, GELU, biases; written by
// reference/gpt2_convert.py), chosen by the file's `arch` metadata. `forward(ids)` runs a whole sequence from scratch; `forward(ids, cache)`
// continues a sequence whose keys and values are already in a KVCache.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ember/container.hpp"
#include "ember/kvpool.hpp"
#include "ember/qformat.hpp"
#include "ember/quant.hpp"
#include "ember/tensor.hpp"

namespace ember {

enum class Arch { Llama = 0, Gpt2 = 1 };

struct Config {
  Arch arch = Arch::Llama;
  std::size_t vocab = 0, dim = 0, n_layers = 0, n_heads = 0, ffn = 0, max_seq = 0;
  float rope_theta = 10000.0f, norm_eps = 1e-5f;
  std::size_t head_dim() const { return dim / n_heads; }
};

// Called with the name used in the reference files without its "act." prefix
// ("embed", "layer3.attn_resid", "layer3.out", "final_norm", "logits") and a [seq, width] tensor.
using Trace = std::function<void(std::string_view name, const Tensor& value)>;

// The keys and values of every layer for the positions processed so far, so a new token
// attends to earlier ones without recomputing them. They live in fixed-size pages of a KVPool (kvpool.hpp) found through
// a page table, so memory grows with the sequence and whole pages can be shared between caches (see fork() and
// adopt_prefix()). A page that more than one cache holds is copied before it is written (copy-on-write), so sharing never
// changes a result. Without a pool argument a cache owns a private one. A cache is tied to the config it was made for and is
// not thread safe; caches that share a pool must be used from one thread at a time.
class KVCache {
 public:
  static constexpr std::size_t kDefaultPageSize = 16;
  explicit KVCache(const Config& cfg, std::size_t capacity = 0, std::shared_ptr<KVPool> pool = nullptr);  // 0 means cfg.max_seq
  ~KVCache();
  KVCache(const KVCache&) = delete;
  KVCache& operator=(const KVCache&) = delete;
  KVCache(KVCache&&) noexcept = default;
  KVCache& operator=(KVCache&&) noexcept;
  std::size_t length() const { return len_; }
  std::size_t capacity() const { return cap_; }
  std::size_t page_size() const { return pool_->page_size(); }
  const std::vector<int>& pages() const { return table_; }
  // Forget everything; pages are returned to the pool.
  void clear() { truncate(0); }
  // Forget everything after the first n positions (n <= length()); used to undo rejected guesses.
  void truncate(std::size_t n);
  // A new cache with the same contents that shares every page with this one (no copying until either side writes).
  KVCache fork() const;
  // Only for an empty cache: take shared ownership of already computed full pages as the first positions
  // (length becomes pages.size() * page_size()). Throws std::invalid_argument if not empty or too long.
  void adopt_prefix(const std::vector<int>& pages);

 private:
  friend class Model;
  void prepare_write(std::size_t start, std::size_t count);  // allocate missing pages and un-share the ones to be written
  float* kslot(std::size_t layer, std::size_t head, std::size_t pos) const;
  float* vslot(std::size_t layer, std::size_t head, std::size_t pos) const;
  Config cfg_;
  std::size_t cap_ = 0, len_ = 0;
  std::shared_ptr<KVPool> pool_;
  std::vector<int> table_;  // page ids, position p is in table_[p / page_size]
  void drop_pages_from(std::size_t first);
};

// How the big per-layer weight matrices (wq wk wv wo w_gate w_up w_down) are held in memory.
// bits 0 keeps float32 straight from the memory map; 8 or 4 quantizes them at load time (see quant.hpp).
// The embedding table, which is also the output projection, and the norm weights stay float32.
struct QuantOptions {
  int bits = 0;
  std::size_t group = 32;
  bool int_activations = false;  // also quantize activations to int8 and use integer dot products (bits must be 8 or 4)
  // Only for files written by qformat::write_quantized, whose matrices are used in place: `bits` must then be 0 (take
  // the file's) or equal to the file's, and `group` is ignored. `verify` checks every checksum (reads the whole file once;
  // pages stay clean and can be dropped again). With it off, a damaged file is only caught by the structural checks.
  bool verify = true;
};

class Model {
 public:
  // Throws FormatError if the metadata is inconsistent or a weight is missing or has the wrong shape,
  // and std::invalid_argument if the quantization options do not fit the model's sizes.
  static Model load(const std::string& path, QuantOptions quant = {});
  static Model from_container(Container c, QuantOptions quant = {});

  // Bytes of weights this model reads per token (quantized matrices as stored, everything else float32).
  std::size_t weight_bytes() const;
  const QuantOptions& quant() const { return quant_; }

  const Config& config() const { return cfg_; }

  // Logits for every position, [ids.size(), vocab]. Throws std::invalid_argument if the sequence is
  // empty or longer than max_seq, or a token id is outside the vocabulary.
  Tensor forward(std::span<const std::int32_t> ids, const Trace& trace = nullptr) const;

  // Processes `ids` as the next positions after cache.length() tokens, appends their keys and
  // values to the cache and returns logits for just these positions, [ids.size(), vocab].
  // Throws std::invalid_argument for a bad token, an empty `ids`, a cache made for another model,
  // or length + ids.size() > cache.capacity(); in that case the cache is left unchanged.
  // The trace callback sees only the new rows.
  Tensor forward(std::span<const std::int32_t> ids, KVCache& cache, const Trace& trace = nullptr) const;

  // One decode step for several independent sequences at once: item i feeds `token` as the next
  // position of `*cache`. The projections and the output layer run as one matrix multiply over all
  // rows, so the weights are read once per step instead of once per sequence; attention stays per
  // sequence. Returns [items.size(), vocab], row i being what forward({token}, *cache) returns.
  // Throws std::invalid_argument for no items, a null or repeated cache, a full cache, a cache made
  // for another model or a bad token; nothing is changed in that case.
  struct BatchItem {
    KVCache* cache;
    std::int32_t token;
  };
  Tensor forward_batch(std::span<const BatchItem> items) const;

 private:
  struct Weight {  // a float32 view of the file, or its quantized copy
    Tensor f;
    QMatrix q;
    void apply(const float* a, float* c, std::size_t m, std::size_t n, std::size_t k) const;
    std::size_t bytes() const { return q.empty() ? f.size() * sizeof(float) : q.bytes(); }
  };
  struct Layer {
    Tensor attn_norm, ffn_norm;
    Weight wq, wk, wv, wo, w_gate, w_up, w_down;  // w_gate is unused (empty) for GPT-2
    // GPT-2 only (empty for Llama): LayerNorm shifts and the bias of every projection.
    Tensor attn_norm_b, ffn_norm_b, bq, bk, bv, bo, b_up, b_down;
  };
  // Helpers shared by the two forward paths. `rows` rows of width dim (or n for project).
  void norm(const float* x, const Tensor& w, const Tensor& b, float* out, std::size_t rows) const;
  static void project(const Weight& w, const Tensor& bias, const float* a, float* c, std::size_t m, std::size_t n,
                      std::size_t k);
  void feed_forward(const Layer& L, const float* h, float* out, std::size_t rows, Tensor& gate, Tensor& up) const;
  QuantOptions quant_;
  Container file_;  // owns the mapping every weight Tensor points into
  Config cfg_;
  Tensor tok_emb_, final_norm_, final_norm_b_, pos_emb_;  // the last two only for GPT-2
  std::vector<Layer> layers_;
  std::vector<float> rope_cos_, rope_sin_;  // [max_seq, head_dim / 2]
};

}  // namespace ember
