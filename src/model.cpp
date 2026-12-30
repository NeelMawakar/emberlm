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
  std::size_t total = (tok_emb_.size() + final_norm_.size() + final_norm_b_.size() + pos_emb_.size()) * sizeof(float);
  for (const Layer& L : layers_)
    total += (L.attn_norm.size() + L.ffn_norm.size() + L.attn_norm_b.size() + L.ffn_norm_b.size() + L.bq.size() +
              L.bk.size() + L.bv.size() + L.bo.size() + L.b_up.size() + L.b_down.size()) * sizeof(float) +
             L.wq.bytes() + L.wk.bytes() + L.wv.bytes() +
             L.wo.bytes() + L.w_gate.bytes() + L.w_up.bytes() + L.w_down.bytes();
  return total;
}

Model Model::from_container(Container c, QuantOptions quant) {
  if (quant.bits != 0 && quant.bits != 4 && quant.bits != 8) throw std::invalid_argument("quantization bits must be 0, 4 or 8");
  const bool prequantized = c.has_meta("qformat");
  if (prequantized) {
    if (c.meta_int("qformat") != qformat::kVersion) throw FormatError("unsupported quantized file version");
    const auto fb = c.meta_int("quant_bits"), fg = c.meta_int("quant_group");
    if (fb != 4 && fb != 8) throw FormatError("quant_bits must be 4 or 8");
    if (fg <= 0 || fg % 2 != 0 || fg > (1 << 20)) throw FormatError("bad quant_group");
    if (quant.bits != 0 && quant.bits != fb) throw std::invalid_argument("the file holds " + std::to_string(fb) + "-bit weights");
    if (quant.verify) qformat::verify(c);
    quant.bits = static_cast<int>(fb);
    quant.group = static_cast<std::size_t>(fg);
  }
  Model m;
  if (quant.int_activations && quant.bits == 0) throw std::invalid_argument("int_activations needs 8-bit or 4-bit weights");
  m.quant_ = quant;
  m.file_ = std::move(c);
  const Container& f = m.file_;
  Config& g = m.cfg_;
  if (f.has_meta("arch")) {
    const auto a = f.meta_int("arch");
    if (a != 0 && a != 1) throw FormatError("unknown architecture");
    g.arch = a == 1 ? Arch::Gpt2 : Arch::Llama;
  }
  const bool gpt2 = g.arch == Arch::Gpt2;
  g.vocab = meta_size(f, "vocab");
  g.dim = meta_size(f, "dim");
  g.n_layers = meta_size(f, "n_layers");
  g.n_heads = meta_size(f, "n_heads");
  g.ffn = meta_size(f, "ffn");
  g.max_seq = meta_size(f, "max_seq");
  if (!gpt2) g.rope_theta = static_cast<float>(f.meta_f64("rope_theta"));  // GPT-2 has no rotary embedding
  g.norm_eps = static_cast<float>(f.meta_f64("norm_eps"));
  if (g.dim % g.n_heads != 0 || (!gpt2 && (g.dim / g.n_heads) % 2 != 0))
    throw FormatError("dim must divide into heads with an even head size");
  if (g.max_seq > (1u << 20) || g.max_seq * (g.dim / g.n_heads) > (std::size_t{1} << 26))
    throw FormatError("max_seq too large for the position tables");
  if (!(g.rope_theta > 1.0f) || !(g.norm_eps >= 0.0f)) throw FormatError("bad rope_theta or norm_eps");

  m.tok_emb_ = weight(f, "tok_emb", {g.vocab, g.dim});
  m.final_norm_ = weight(f, "final_norm", {g.dim});
  if (gpt2) {
    m.final_norm_b_ = weight(f, "final_norm_bias", {g.dim});
    m.pos_emb_ = weight(f, "pos_emb", {g.max_seq, g.dim});
  }
  const auto mat = [&](const std::string& name, std::size_t rows, std::size_t cols) {
    if (prequantized) {
      const auto bits = quant.bits;
      const std::size_t gpr = cols / quant.group;
      if (cols % quant.group != 0) throw FormatError("columns of '" + name + "' do not divide into groups");
      const TensorInfo& qi = f.info(name + ".q");
      const TensorInfo& si = f.info(name + ".s");
      const std::size_t qcols = bits == 8 ? cols : cols / 2;
      if (qi.dtype != DType::U8 || qi.shape != std::vector<std::size_t>{rows, qcols} ||
          si.dtype != DType::F32 || si.shape != std::vector<std::size_t>{rows, gpr})
        throw FormatError("quantized tensors of '" + name + "' have the wrong type or shape");
      const float* sc = reinterpret_cast<const float*>(si.data);
      for (std::size_t i = 0; i < si.count; ++i)
        if (!(sc[i] >= 0.0f) || !std::isfinite(sc[i])) throw FormatError("bad scale in '" + name + "'");
      Weight w{Tensor(), QMatrix::view(reinterpret_cast<const std::uint8_t*>(qi.data), sc, rows, cols, bits, quant.group)};
      w.q.set_int_activations(quant.int_activations);
      return w;
    }
    Weight w{weight(f, name, {rows, cols}), {}};
    if (quant.bits != 0) {
      w.q = QMatrix::quantize(w.f.data(), rows, cols, quant.bits, quant.group);
      w.q.set_int_activations(quant.int_activations);
      w.f = Tensor();  // the float copy is no longer used; its file pages can be dropped
    }
    return w;
  };
  for (std::size_t i = 0; i < g.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer L{weight(f, p + "attn_norm", {g.dim}), weight(f, p + "ffn_norm", {g.dim}),
            mat(p + "wq", g.dim, g.dim), mat(p + "wk", g.dim, g.dim), mat(p + "wv", g.dim, g.dim),
            mat(p + "wo", g.dim, g.dim), {}, mat(p + "w_up", g.ffn, g.dim), mat(p + "w_down", g.dim, g.ffn), {}, {}, {}, {}, {}, {}, {}, {}};
    if (gpt2) {
      L.attn_norm_b = weight(f, p + "attn_norm_bias", {g.dim});
      L.ffn_norm_b = weight(f, p + "ffn_norm_bias", {g.dim});
      L.bq = weight(f, p + "bq", {g.dim});
      L.bk = weight(f, p + "bk", {g.dim});
      L.bv = weight(f, p + "bv", {g.dim});
      L.bo = weight(f, p + "bo", {g.dim});
      L.b_up = weight(f, p + "b_up", {g.ffn});
      L.b_down = weight(f, p + "b_down", {g.dim});
    } else {
      L.w_gate = mat(p + "w_gate", g.ffn, g.dim);
    }
    m.layers_.push_back(std::move(L));
  }

  // angle(pos, i) = pos * theta^(-2i / head_dim), computed in double and rounded once
  const std::size_t half = g.head_dim() / 2;
  if (gpt2) return m;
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

void Model::norm(const float* x, const Tensor& w, const Tensor& b, float* out, std::size_t rows) const {
  if (cfg_.arch == Arch::Gpt2) kernels::layernorm_rows(x, w.data(), b.data(), out, rows, cfg_.dim, cfg_.norm_eps);
  else kernels::rmsnorm_rows(x, w.data(), out, rows, cfg_.dim, cfg_.norm_eps);
}

void Model::project(const Weight& w, const Tensor& bias, const float* a, float* c, std::size_t m, std::size_t n,
                    std::size_t k) {
  w.apply(a, c, m, n, k);
  if (bias.size() != 0)
    for (std::size_t r = 0; r < m; ++r)
      for (std::size_t j = 0; j < n; ++j) c[r * n + j] += bias.data()[j];
}

// The feed-forward block on `rows` normalized rows h: Llama silu(h Wg^T) * (h Wu^T) Wd^T, GPT-2 gelu(h Wu^T + b) Wd^T + b.
// `gate` and `up` are scratch of at least [rows, ffn]; the result goes to `out`, [rows, dim].
void Model::feed_forward(const Layer& L, const float* h, float* out, std::size_t rows, Tensor& gate, Tensor& up) const {
  const std::size_t D = cfg_.dim, F = cfg_.ffn;
  if (cfg_.arch == Arch::Gpt2) {
    project(L.w_up, L.b_up, h, up.data(), rows, F, D);
    kernels::gelu(up.data(), up.data(), rows * F);
    project(L.w_down, L.b_down, up.data(), out, rows, D, F);
  } else {
    L.w_gate.apply(h, gate.data(), rows, F, D);
    L.w_up.apply(h, up.data(), rows, F, D);
    kernels::swiglu(gate.data(), up.data(), gate.data(), rows * F);
    L.w_down.apply(gate.data(), out, rows, D, F);
  }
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
  Tensor gate({g.arch == Arch::Gpt2 ? 1 : T, g.ffn}), up({T, g.ffn}), down({T, D});
  const auto emit = [&](std::string_view name, const Tensor& t) { if (trace) trace(name, t); };

  for (std::size_t t = 0; t < T; ++t)
    std::memcpy(x.data() + t * D, tok_emb_.data() + static_cast<std::size_t>(ids[t]) * D, D * sizeof(float));
  const bool gpt2 = g.arch == Arch::Gpt2;
  if (gpt2)  // learned absolute positions are added to the token embeddings
    for (std::size_t t = 0; t < T; ++t)
      for (std::size_t i = 0; i < D; ++i) x.data()[t * D + i] += pos_emb_.data()[(start + t) * D + i];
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

    norm(x.data(), L.attn_norm, L.attn_norm_b, h.data(), T);
    project(L.wq, L.bq, h.data(), q.data(), T, D, D);
    project(L.wk, L.bk, h.data(), k.data(), T, D, D);
    project(L.wv, L.bv, h.data(), v.data(), T, D, D);
    if (!gpt2) {
      rope(q.data());
      rope(k.data());
    }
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
    project(L.wo, L.bo, att.data(), proj.data(), T, D, D);
    for (std::size_t i = 0; i < T * D; ++i) x.data()[i] += proj.data()[i];
    emit(tag + ".attn_resid", x);

    norm(x.data(), L.ffn_norm, L.ffn_norm_b, h.data(), T);
    feed_forward(L, h.data(), down.data(), T, gate, up);
    for (std::size_t i = 0; i < T * D; ++i) x.data()[i] += down.data()[i];
    emit(tag + ".out", x);
  }

  norm(x.data(), final_norm_, final_norm_b_, h.data(), T);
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
  Tensor gate({g.arch == Arch::Gpt2 ? 1 : B, g.ffn}), up({B, g.ffn}), down({B, D});
  for (std::size_t b = 0; b < B; ++b)
    std::memcpy(x.data() + b * D, tok_emb_.data() + static_cast<std::size_t>(items[b].token) * D, D * sizeof(float));
  const bool gpt2 = g.arch == Arch::Gpt2;
  if (gpt2)
    for (std::size_t b = 0; b < B; ++b)
      for (std::size_t i = 0; i < D; ++i) x.data()[b * D + i] += pos_emb_.data()[items[b].cache->len_ * D + i];

  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  for (std::size_t li = 0; li < layers_.size(); ++li) {
    const Layer& L = layers_[li];
    norm(x.data(), L.attn_norm, L.attn_norm_b, h.data(), B);
    project(L.wq, L.bq, h.data(), q.data(), B, D, D);
    project(L.wk, L.bk, h.data(), k.data(), B, D, D);
    project(L.wv, L.bv, h.data(), v.data(), B, D, D);
    for (std::size_t b = 0; b < B; ++b) {  // rotary embedding (Llama) at each sequence's own position
      const std::size_t pos = items[b].cache->len_;
      for (std::size_t hh = 0; hh < H; ++hh)
        for (float* a : {q.data(), k.data()}) {
          if (gpt2) break;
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
    project(L.wo, L.bo, att.data(), proj.data(), B, D, D);
    for (std::size_t i = 0; i < B * D; ++i) x.data()[i] += proj.data()[i];
    norm(x.data(), L.ffn_norm, L.ffn_norm_b, h.data(), B);
    feed_forward(L, h.data(), down.data(), B, gate, up);
    for (std::size_t i = 0; i < B * D; ++i) x.data()[i] += down.data()[i];
  }
  norm(x.data(), final_norm_, final_norm_b_, h.data(), B);
  Tensor logits({B, g.vocab});
  kernels::matmul_nt(h.data(), tok_emb_.data(), logits.data(), B, g.vocab, D);
  for (const BatchItem& it : items) ++it.cache->len_;  // commit only after everything succeeded
  return logits;
}

}  // namespace ember
