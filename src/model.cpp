#include "ember/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "ember/kernels.hpp"
#include "ember/threads.hpp"

namespace ember {
namespace {

std::size_t meta_size(const Container& c, const char* key) {
  const auto v = c.meta_int(key);
  if (v <= 0 || v > (1 << 24)) throw FormatError(std::string("metadata '") + key + "' out of range");
  return static_cast<std::size_t>(v);
}

Tensor weight(const Container& c, const std::string& name, std::initializer_list<std::size_t> shape) {
  Tensor t = c.f32(name);
  if (!std::equal(t.shape().begin(), t.shape().end(), shape.begin(), shape.end()))
    throw FormatError("tensor '" + name + "' has the wrong shape");
  return t;
}

}  // namespace

Model Model::load(const std::string& path, QuantOptions quant) { return from_container(Container::open(path), quant); }

void Model::Weight::apply(const float* a, float* c, std::size_t m, std::size_t n, std::size_t k) const {
  if (q.empty()) kernels::matmul_nt(a, f.data(), c, m, n, k);
  else q.matmul(a, c, m);
}

std::size_t Model::weight_bytes() const {
  std::size_t total = (tok_emb_.size() + final_norm_.size()) * sizeof(float);
  for (const Layer& L : layers_)
    total += (L.attn_norm.size() + L.ffn_norm.size()) * sizeof(float) + L.wq.bytes() + L.wk.bytes() + L.wv.bytes() +
             L.wo.bytes() + L.w_gate.bytes() + L.w_up.bytes() + L.w_down.bytes();
  return total;
}

Model Model::from_container(Container c, QuantOptions quant) {
  if (quant.bits != 0 && quant.bits != 4 && quant.bits != 8) throw std::invalid_argument("quantization bits must be 0, 4 or 8");
  Model m;
  m.quant_ = quant;
  m.file_ = std::move(c);
  const Container& f = m.file_;
  Config& g = m.cfg_;
  g.vocab = meta_size(f, "vocab");
  g.dim = meta_size(f, "dim");
  g.n_layers = meta_size(f, "n_layers");
  g.n_heads = meta_size(f, "n_heads");
  g.ffn = meta_size(f, "ffn");
  g.max_seq = meta_size(f, "max_seq");
  g.rope_theta = static_cast<float>(f.meta_f64("rope_theta"));
  g.norm_eps = static_cast<float>(f.meta_f64("norm_eps"));
  if (g.dim % g.n_heads != 0 || (g.dim / g.n_heads) % 2 != 0)
    throw FormatError("dim must divide into heads with an even head size");
  if (g.max_seq > (1u << 20) || g.max_seq * (g.dim / g.n_heads) > (std::size_t{1} << 26))
    throw FormatError("max_seq too large for the rotary tables");
  if (!(g.rope_theta > 1.0f) || !(g.norm_eps >= 0.0f)) throw FormatError("bad rope_theta or norm_eps");

  m.tok_emb_ = weight(f, "tok_emb", {g.vocab, g.dim});
  m.final_norm_ = weight(f, "final_norm", {g.dim});
  const auto mat = [&](const std::string& name, std::size_t rows, std::size_t cols) {
    Weight w{weight(f, name, {rows, cols}), {}};
    if (quant.bits != 0) {
      w.q = QMatrix::quantize(w.f.data(), rows, cols, quant.bits, quant.group);
      w.f = Tensor();  // the float copy is no longer used; its file pages can be dropped
    }
    return w;
  };
  for (std::size_t i = 0; i < g.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    m.layers_.push_back({weight(f, p + "attn_norm", {g.dim}), weight(f, p + "ffn_norm", {g.dim}),
                         mat(p + "wq", g.dim, g.dim), mat(p + "wk", g.dim, g.dim), mat(p + "wv", g.dim, g.dim),
                         mat(p + "wo", g.dim, g.dim), mat(p + "w_gate", g.ffn, g.dim), mat(p + "w_up", g.ffn, g.dim),
                         mat(p + "w_down", g.dim, g.ffn)});
  }

  // angle(pos, i) = pos * theta^(-2i / head_dim), computed in double and rounded once
  const std::size_t half = g.head_dim() / 2;
  m.rope_cos_.resize(g.max_seq * half);
  m.rope_sin_.resize(g.max_seq * half);
  for (std::size_t pos = 0; pos < g.max_seq; ++pos)
    for (std::size_t i = 0; i < half; ++i) {
      const double inv = std::pow(static_cast<double>(g.rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(g.head_dim()));
      const double a = static_cast<double>(pos) * inv;
      m.rope_cos_[pos * half + i] = static_cast<float>(std::cos(a));
      m.rope_sin_[pos * half + i] = static_cast<float>(std::sin(a));
    }
  return m;
}

KVCache::KVCache(const Config& cfg, std::size_t capacity) : cfg_(cfg), cap_(capacity == 0 ? cfg.max_seq : capacity) {
  if (cap_ > cfg.max_seq) throw std::invalid_argument("cache capacity exceeds max_seq");
  const std::size_t n = cfg.n_layers * cfg.n_heads * cap_ * cfg.head_dim();
  k_.assign(n, 0.0f);
  v_.assign(n, 0.0f);
}

void KVCache::truncate(std::size_t n) {
  if (n > len_) throw std::invalid_argument("cannot truncate a cache beyond its length");
  len_ = n;
}

Tensor Model::forward(std::span<const std::int32_t> ids, const Trace& trace) const {
  if (ids.empty() || ids.size() > cfg_.max_seq) throw std::invalid_argument("sequence length must be in 1..max_seq");
  KVCache cache(cfg_, ids.size());
  return forward(ids, cache, trace);
}

Tensor Model::forward(std::span<const std::int32_t> ids, KVCache& cache, const Trace& trace) const {
  const Config& g = cfg_;
  const std::size_t T = ids.size(), D = g.dim, H = g.n_heads, hd = g.head_dim(), half = hd / 2;
  const std::size_t start = cache.len_, cap = cache.cap_;
  if (cache.cfg_.dim != g.dim || cache.cfg_.n_layers != g.n_layers || cache.cfg_.n_heads != g.n_heads || cache.cfg_.max_seq != g.max_seq)
    throw std::invalid_argument("cache was made for a different model");
  if (T == 0 || T > cap - start) throw std::invalid_argument("sequence does not fit in the cache");
  for (auto id : ids)
    if (id < 0 || static_cast<std::size_t>(id) >= g.vocab) throw std::invalid_argument("token id out of range");

  Tensor x({T, D}), h({T, D}), q({T, D}), k({T, D}), v({T, D}), att({T, D}), proj({T, D});
  Tensor gate({T, g.ffn}), up({T, g.ffn}), down({T, D});
  const auto emit = [&](std::string_view name, const Tensor& t) { if (trace) trace(name, t); };

  for (std::size_t t = 0; t < T; ++t)
    std::memcpy(x.data() + t * D, tok_emb_.data() + static_cast<std::size_t>(ids[t]) * D, D * sizeof(float));
  emit("embed", x);

  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const auto rope = [&](float* a) {  // rotate interleaved pairs (a[2i], a[2i+1]) of every head, in place
    for (std::size_t t = 0; t < T; ++t)
      for (std::size_t hh = 0; hh < H; ++hh) {
        float* p = a + t * D + hh * hd;
        const std::size_t pos = start + t;
        for (std::size_t i = 0; i < half; ++i) {
          const float c = rope_cos_[pos * half + i], s = rope_sin_[pos * half + i];
          const float x1 = p[2 * i], x2 = p[2 * i + 1];
          p[2 * i] = x1 * c - x2 * s;
          p[2 * i + 1] = x1 * s + x2 * c;
        }
      }
  };

  for (std::size_t li = 0; li < layers_.size(); ++li) {
    const Layer& L = layers_[li];
    const std::string tag = "layer" + std::to_string(li);

    kernels::rmsnorm_rows(x.data(), L.attn_norm.data(), h.data(), T, D, g.norm_eps);
    L.wq.apply(h.data(), q.data(), T, D, D);
    L.wk.apply(h.data(), k.data(), T, D, D);
    L.wv.apply(h.data(), v.data(), T, D, D);
    rope(q.data());
    rope(k.data());
    // append this layer's new keys and values to the cache, head-major
    float* const kc = cache.k_.data() + li * H * cap * hd;
    float* const vc = cache.v_.data() + li * H * cap * hd;
    for (std::size_t hh = 0; hh < H; ++hh)
      for (std::size_t t = 0; t < T; ++t) {
        std::memcpy(&kc[(hh * cap + start + t) * hd], k.data() + t * D + hh * hd, hd * sizeof(float));
        std::memcpy(&vc[(hh * cap + start + t) * hd], v.data() + t * D + hh * hd, hd * sizeof(float));
      }

    // causal attention: the query at position start + t sees keys 0..start + t, so the softmax row has start + t + 1 entries
    // Every (head, position) pair is independent and writes its own slice of `att`, so they split across threads.
    parallel_for(H * T, 1, [&](std::size_t lo, std::size_t hi) {
      std::vector<float> scores(start + T);
      for (std::size_t idx = lo; idx < hi; ++idx) {
        const std::size_t hh = idx / T, t = idx % T;
        const std::size_t n = start + t + 1;
        kernels::matmul_nt(q.data() + t * D + hh * hd, &kc[hh * cap * hd], scores.data(), 1, n, hd);
        for (std::size_t j = 0; j < n; ++j) scores[j] *= scale;
        kernels::softmax_rows(scores.data(), 1, n);
        float* out = att.data() + t * D + hh * hd;
        std::fill(out, out + hd, 0.0f);
        for (std::size_t j = 0; j < n; ++j) {
          const float p = scores[j];
          const float* vr = &vc[(hh * cap + j) * hd];
          for (std::size_t d = 0; d < hd; ++d) out[d] += p * vr[d];
        }
      }
    });
    L.wo.apply(att.data(), proj.data(), T, D, D);
    for (std::size_t i = 0; i < T * D; ++i) x.data()[i] += proj.data()[i];
    emit(tag + ".attn_resid", x);

    kernels::rmsnorm_rows(x.data(), L.ffn_norm.data(), h.data(), T, D, g.norm_eps);
    L.w_gate.apply(h.data(), gate.data(), T, g.ffn, D);
    L.w_up.apply(h.data(), up.data(), T, g.ffn, D);
    kernels::swiglu(gate.data(), up.data(), gate.data(), T * g.ffn);
    L.w_down.apply(gate.data(), down.data(), T, D, g.ffn);
    for (std::size_t i = 0; i < T * D; ++i) x.data()[i] += down.data()[i];
    emit(tag + ".out", x);
  }

  kernels::rmsnorm_rows(x.data(), final_norm_.data(), h.data(), T, D, g.norm_eps);
  emit("final_norm", h);
  Tensor logits({T, g.vocab});
  kernels::matmul_nt(h.data(), tok_emb_.data(), logits.data(), T, g.vocab, D);
  emit("logits", logits);
  cache.len_ = start + T;  // commit only after everything succeeded
  return logits;
}

Tensor Model::forward_batch(std::span<const BatchItem> items) const {
  const Config& g = cfg_;
  const std::size_t B = items.size(), D = g.dim, H = g.n_heads, hd = g.head_dim(), half = hd / 2;
  if (B == 0) throw std::invalid_argument("forward_batch needs at least one item");
  for (std::size_t i = 0; i < B; ++i) {
    const BatchItem& it = items[i];
    if (!it.cache) throw std::invalid_argument("null cache");
    const Config& c = it.cache->cfg_;
    if (c.dim != g.dim || c.n_layers != g.n_layers || c.n_heads != g.n_heads || c.max_seq != g.max_seq)
      throw std::invalid_argument("cache was made for a different model");
    if (it.cache->len_ >= it.cache->cap_) throw std::invalid_argument("cache is full");
    if (it.token < 0 || static_cast<std::size_t>(it.token) >= g.vocab) throw std::invalid_argument("token id out of range");
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].cache == it.cache) throw std::invalid_argument("the same cache appears twice");
  }

  Tensor x({B, D}), h({B, D}), q({B, D}), k({B, D}), v({B, D}), att({B, D}), proj({B, D});
  Tensor gate({B, g.ffn}), up({B, g.ffn}), down({B, D});
  for (std::size_t b = 0; b < B; ++b)
    std::memcpy(x.data() + b * D, tok_emb_.data() + static_cast<std::size_t>(items[b].token) * D, D * sizeof(float));

  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  for (std::size_t li = 0; li < layers_.size(); ++li) {
    const Layer& L = layers_[li];
    kernels::rmsnorm_rows(x.data(), L.attn_norm.data(), h.data(), B, D, g.norm_eps);
    L.wq.apply(h.data(), q.data(), B, D, D);
    L.wk.apply(h.data(), k.data(), B, D, D);
    L.wv.apply(h.data(), v.data(), B, D, D);
    for (std::size_t b = 0; b < B; ++b) {  // rotary embedding at each sequence's own position
      const std::size_t pos = items[b].cache->len_;
      for (std::size_t hh = 0; hh < H; ++hh)
        for (float* a : {q.data(), k.data()}) {
          float* p = a + b * D + hh * hd;
          for (std::size_t i = 0; i < half; ++i) {
            const float c = rope_cos_[pos * half + i], s = rope_sin_[pos * half + i];
            const float x1 = p[2 * i], x2 = p[2 * i + 1];
            p[2 * i] = x1 * c - x2 * s;
            p[2 * i + 1] = x1 * s + x2 * c;
          }
        }
      KVCache& kv = *items[b].cache;
      const std::size_t cap = kv.cap_;
      for (std::size_t hh = 0; hh < H; ++hh) {
        std::memcpy(&kv.k_[((li * H + hh) * cap + pos) * hd], k.data() + b * D + hh * hd, hd * sizeof(float));
        std::memcpy(&kv.v_[((li * H + hh) * cap + pos) * hd], v.data() + b * D + hh * hd, hd * sizeof(float));
      }
    }
    parallel_for(H * B, 1, [&](std::size_t lo, std::size_t hi) {
      std::vector<float> scores;
      for (std::size_t idx = lo; idx < hi; ++idx) {
        const std::size_t hh = idx / B, b = idx % B;
        const KVCache& kv = *items[b].cache;
        const std::size_t cap = kv.cap_, n = kv.len_ + 1;
        const float* kc = &kv.k_[(li * H + hh) * cap * hd];
        const float* vc = &kv.v_[(li * H + hh) * cap * hd];
        scores.resize(n);
        kernels::matmul_nt(q.data() + b * D + hh * hd, kc, scores.data(), 1, n, hd);
        for (std::size_t j = 0; j < n; ++j) scores[j] *= scale;
        kernels::softmax_rows(scores.data(), 1, n);
        float* out = att.data() + b * D + hh * hd;
        std::fill(out, out + hd, 0.0f);
        for (std::size_t j = 0; j < n; ++j) {
          const float p = scores[j];
          const float* vr = vc + j * hd;
          for (std::size_t d = 0; d < hd; ++d) out[d] += p * vr[d];
        }
      }
    });
    L.wo.apply(att.data(), proj.data(), B, D, D);
    for (std::size_t i = 0; i < B * D; ++i) x.data()[i] += proj.data()[i];
    kernels::rmsnorm_rows(x.data(), L.ffn_norm.data(), h.data(), B, D, g.norm_eps);
    L.w_gate.apply(h.data(), gate.data(), B, g.ffn, D);
    L.w_up.apply(h.data(), up.data(), B, g.ffn, D);
    kernels::swiglu(gate.data(), up.data(), gate.data(), B * g.ffn);
    L.w_down.apply(gate.data(), down.data(), B, D, g.ffn);
    for (std::size_t i = 0; i < B * D; ++i) x.data()[i] += down.data()[i];
  }
  kernels::rmsnorm_rows(x.data(), final_norm_.data(), h.data(), B, D, g.norm_eps);
  Tensor logits({B, g.vocab});
  kernels::matmul_nt(h.data(), tok_emb_.data(), logits.data(), B, g.vocab, D);
  for (const BatchItem& it : items) ++it.cache->len_;  // commit only after everything succeeded
  return logits;
}

}  // namespace ember
