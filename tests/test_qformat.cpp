#include <catch2/catch_test_macros.hpp>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "ember/generate.hpp"
#include "ember/qformat.hpp"
#include "random_model.hpp"

using namespace ember;

namespace {

namespace fs = std::filesystem;

std::string tmp_path(const std::string& tag) {
  return (fs::temp_directory_path() / ("ember_qf_" + std::to_string(::getpid()) + "_" + tag)).string();
}

std::vector<std::byte> read_file(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  std::vector<char> c((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<std::byte> b(c.size());
  std::transform(c.begin(), c.end(), b.begin(), [](char x) { return std::byte(x); });
  return b;
}

void write_file(const std::string& p, const std::vector<std::byte>& b) {
  std::FILE* f = std::fopen(p.c_str(), "wb");
  if (!b.empty()) std::fwrite(b.data(), 1, b.size(), f);
  std::fclose(f);
}

// An f32 model file's bytes, and the quantized file made from it.
struct Files {
  std::vector<std::byte> f32, quant;
};

Files make_files(const Dims& d, unsigned seed, int bits, std::size_t group = 32) {
  Files r;
  r.f32 = make_file(d, make_weights(d, seed)).build();
  const auto src = Container::parse(r.f32);
  const auto out = tmp_path("w_" + std::to_string(bits) + ".embq");
  qformat::write_quantized(src, out, bits, group);
  r.quant = read_file(out);
  fs::remove(out);
  return r;
}

Dims big_dims() { Dims d; d.vocab = 20; d.dim = 64; d.layers = 2; d.heads = 4; d.ffn = 128; d.max_seq = 16; return d; }
Dims tiny_dims() { Dims d; d.vocab = 5; d.dim = 8; d.layers = 1; d.heads = 2; d.ffn = 8; d.max_seq = 8; return d; }

// Loads `bytes` as a model (from a file, as production does) and runs a short forward pass.
Model load_bytes(const std::vector<std::byte>& bytes, QuantOptions q = {}) {
  const auto p = tmp_path("load.embq");
  write_file(p, bytes);
  struct Cleanup { std::string p; ~Cleanup() { fs::remove(p); } } cleanup{p};
  return Model::load(p, q);
}

// Re-emits a container through the test builder with `mutate` applied and every checksum recomputed, so the
// result is a *valid* file with a deliberately bad content, which the checksum cannot catch.
template <class F>
std::vector<std::byte> rebuilt(const std::vector<std::byte>& bytes, F mutate) {
  const auto c = Container::parse(bytes);
  Builder b;
  for (auto& [k, v] : c.metadata())
    if (k.rfind("crc32:", 0) != 0) b.meta.emplace_back(k, v);
  for (const auto& name : c.tensor_names()) {
    const auto& t = c.info(name);
    const std::size_t es = t.dtype == DType::U8 ? 1 : 4;
    BuilderTensor bt{name, std::uint32_t(t.dtype), {t.shape.begin(), t.shape.end()}, {t.data, t.data + t.count * es}};
    b.tensors.push_back(std::move(bt));
  }
  mutate(b);
  for (auto& t : b.tensors) b.meta.emplace_back("crc32:" + t.name, std::int64_t(qformat::crc32(t.bytes.data(), t.bytes.size())));
  return b.build();
}

BuilderTensor& tensor(Builder& b, const std::string& name) {
  for (auto& t : b.tensors) if (t.name == name) return t;
  FAIL("no tensor " << name);
  throw 0;
}

void set_meta(Builder& b, const std::string& key, std::int64_t v) {
  for (auto& [k, val] : b.meta) if (k == key) val = v;
}

std::vector<float> logits_of(const Model& m, std::vector<std::int32_t> ids) {
  const Tensor t = m.forward(ids);
  return {t.data(), t.data() + t.size()};
}

}  // namespace

TEST_CASE("crc32 matches the standard check value and chains") {
  const char* s = "123456789";
  REQUIRE(qformat::crc32(s, 9) == 0xCBF43926u);
  REQUIRE(qformat::crc32(s, 4) != qformat::crc32(s, 9));
  REQUIRE(qformat::crc32(s + 4, 5, qformat::crc32(s, 4)) == 0xCBF43926u);
  REQUIRE(qformat::crc32(s, 0) == 0u);
}

TEST_CASE("a quantized file gives the same logits as quantizing at load time") {
  const Dims d = big_dims();
  for (int bits : {8, 4})
    for (bool int_act : {false, true}) {
      INFO("bits " << bits << " int_act " << int_act);
      const auto f = make_files(d, 7, bits);
      QuantOptions at_load{bits, 32, int_act};
      const Model a = load_bytes(f.f32, at_load);
      QuantOptions from_file;
      from_file.int_activations = int_act;  // bits 0: take them from the file
      const Model b = load_bytes(f.quant, from_file);
      REQUIRE(b.quant().bits == bits);
      REQUIRE(b.quant().group == 32);
      REQUIRE(b.weight_bytes() == a.weight_bytes());
      const std::vector<std::int32_t> ids{1, 4, 2, 9, 3};
      REQUIRE(logits_of(a, ids) == logits_of(b, ids));  // identical bits, not just close
    }
}

TEST_CASE("the quantized file is smaller and the model counts the smaller size") {
  const Dims d = big_dims();
  const auto f8 = make_files(d, 3, 8), f4 = make_files(d, 3, 4);
  const Model full = load_bytes(f8.f32);
  const Model m8 = load_bytes(f8.quant), m4 = load_bytes(f4.quant);
  REQUIRE(m8.weight_bytes() < full.weight_bytes());
  REQUIRE(m4.weight_bytes() < m8.weight_bytes());
  // The embedding table and the norms stay float, so the file shrinks by less than the matrices do.
  REQUIRE(f8.quant.size() < f8.f32.size());
  REQUIRE(f4.quant.size() < f8.quant.size());
}

TEST_CASE("a quantized file works with the KV cache and with another group size") {
  const Dims d = big_dims();
  const auto f = make_files(d, 11, 4, 16);
  const Model viaload = load_bytes(make_files(d, 11, 4).f32, QuantOptions{4, 16});
  const Model m = load_bytes(f.quant);
  REQUIRE(m.quant().group == 16);
  const std::vector<std::int32_t> ids{2, 5, 7, 1};
  REQUIRE(logits_of(m, ids) == logits_of(viaload, ids));
  KVCache cache(m.config());
  const Tensor a = m.forward(std::span<const std::int32_t>(ids).first(2), cache);
  const Tensor b = m.forward(std::span<const std::int32_t>(ids).last(2), cache);
  const auto full = logits_of(m, ids);
  const std::size_t V = d.vocab;
  for (std::size_t i = 0; i < V; ++i) REQUIRE(std::fabs(b.data()[i] - full[2 * V + i]) < 1e-4f);
  (void)a;
}

TEST_CASE("asking for different bits than the file holds is refused") {
  const auto f = make_files(tiny_dims(), 1, 8, 8);
  QuantOptions q;
  q.bits = 4;
  REQUIRE_THROWS_AS(load_bytes(f.quant, q), std::invalid_argument);
  q.bits = 8;
  REQUIRE_NOTHROW(load_bytes(f.quant, q));
}

TEST_CASE("the writer refuses bad input and leaves nothing behind") {
  const Dims d = tiny_dims();
  const auto f = make_files(d, 2, 8, 8);
  const auto src = Container::parse(f.f32);
  const auto out = tmp_path("never.embq");
  REQUIRE_THROWS_AS(qformat::write_quantized(src, out, 3), std::invalid_argument);
  REQUIRE_THROWS_AS(qformat::write_quantized(src, out, 8, 32), std::invalid_argument);  // dim 8 is not a multiple of 32
  const auto q = Container::parse(f.quant);
  REQUIRE_THROWS_AS(qformat::write_quantized(q, out, 8, 8), std::invalid_argument);  // already quantized
  REQUIRE_FALSE(fs::exists(out));
  REQUIRE_FALSE(fs::exists(out + ".tmp"));
}

TEST_CASE("every tensor is checksummed and a changed byte in any tensor is rejected") {
  const Dims d = tiny_dims();
  for (int bits : {8, 4}) {
    const auto f = make_files(d, 5, bits, 8);
    const auto c = Container::parse(f.quant);
    REQUIRE_NOTHROW(load_bytes(f.quant));
    std::size_t flipped = 0;
    for (const auto& name : c.tensor_names()) {
      const auto& t = c.info(name);
      const std::size_t es = t.dtype == DType::U8 ? 1 : 4;
      for (std::size_t i = 0; i < t.count * es; ++i) {
        auto bad = f.quant;
        const std::size_t at = std::size_t(t.data - reinterpret_cast<const std::byte*>(f.quant.data())) + i;
        bad[at] ^= std::byte{0x10};
        INFO("bits " << bits << " tensor " << name << " byte " << i);
        REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
        ++flipped;
      }
    }
    REQUIRE(flipped > 500);
  }
}

TEST_CASE("a file without verification still loads, and verification can be switched off") {
  const auto f = make_files(tiny_dims(), 6, 8, 8);
  const auto c = Container::parse(f.quant);
  auto bad = f.quant;
  bad[std::size_t(c.info("layers.0.wq.q").data - f.quant.data())] ^= std::byte{0x01};
  QuantOptions off;
  off.verify = false;
  REQUIRE_NOTHROW(load_bytes(bad, off));
  REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
}

TEST_CASE("a missing, misnamed or surplus checksum entry is rejected") {
  const auto f = make_files(tiny_dims(), 8, 8, 8);
  const std::string key = "crc32:final_norm";
  auto it = std::search(f.quant.begin(), f.quant.end(), reinterpret_cast<const std::byte*>(key.data()),
                        reinterpret_cast<const std::byte*>(key.data()) + key.size());
  REQUIRE(it != f.quant.end());
  auto bad = f.quant;
  bad[std::size_t(it - f.quant.begin())] = std::byte{'x'};  // "xrc32:final_norm" is not a checksum any more
  REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
  // an entry for a tensor that is not there
  {
    const auto c = Container::parse(f.quant);
    Builder b;
    for (auto& [k, v] : c.metadata()) b.meta.emplace_back(k, v);
    b.meta.emplace_back("crc32:ghost", std::int64_t(0));
    for (const auto& name : c.tensor_names()) {
      const auto& t = c.info(name);
      const std::size_t es = t.dtype == DType::U8 ? 1 : 4;
      b.tensors.push_back({name, std::uint32_t(t.dtype), {t.shape.begin(), t.shape.end()}, {t.data, t.data + t.count * es}});
    }
    REQUIRE_THROWS_AS(load_bytes(b.build()), FormatError);
  }
}

TEST_CASE("a valid checksum does not excuse nonsense content") {
  const auto f = make_files(tiny_dims(), 9, 8, 8);
  REQUIRE_NOTHROW(load_bytes(rebuilt(f.quant, [](Builder&) {})));  // the helper itself is sound
  SECTION("8-bit code -128") {
    const auto bad = rebuilt(f.quant, [](Builder& b) { tensor(b, "layers.0.wo.q").bytes[3] = std::byte{0x80}; });
    REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
  }
  SECTION("-128 passes only when verification is off") {
    const auto bad = rebuilt(f.quant, [](Builder& b) { tensor(b, "layers.0.wo.q").bytes[3] = std::byte{0x80}; });
    QuantOptions off;
    off.verify = false;
    REQUIRE_NOTHROW(load_bytes(bad, off));
  }
  SECTION("a group above the cap") {
    const auto bad = rebuilt(f.quant, [](Builder& b) { set_meta(b, "quant_group", 131072); });
    REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
  }
  SECTION("NaN, infinite or negative scale") {
    for (float v : {std::nanf(""), INFINITY, -1.0f}) {
      const auto bad = rebuilt(f.quant, [&](Builder& b) { std::memcpy(tensor(b, "layers.0.w_up.s").bytes.data() + 4, &v, 4); });
      REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
    }
  }
  SECTION("unknown version, bits and group") {
    for (auto [key, val] : std::vector<std::pair<std::string, std::int64_t>>{
             {"qformat", 2}, {"qformat", 0}, {"quant_bits", 3}, {"quant_bits", 16}, {"quant_group", 0}, {"quant_group", 7}, {"quant_group", -8}}) {
      const auto bad = rebuilt(f.quant, [&](Builder& b) { set_meta(b, key, val); });
      INFO(key << " = " << val);
      REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
    }
  }
  SECTION("a group size that does not match the stored scales") {
    const auto bad = rebuilt(f.quant, [](Builder& b) { set_meta(b, "quant_group", 4); });
    REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
  }
  SECTION("wrong tensor type or shape") {
    const auto bad = rebuilt(f.quant, [](Builder& b) { tensor(b, "layers.0.wq.q").dims = {8, 4}; });
    REQUIRE_THROWS_AS(load_bytes(bad), FormatError);
    const auto bad2 = rebuilt(f.quant, [](Builder& b) { tensor(b, "layers.0.wq.s").dtype = 1; });
    REQUIRE_THROWS_AS(load_bytes(bad2), FormatError);
    const auto bad3 = rebuilt(f.quant, [](Builder& b) {
      auto& v = b.tensors;
      v.erase(std::remove_if(v.begin(), v.end(), [](auto& t) { return t.name == "layers.0.wk.s"; }), v.end());
    });
    REQUIRE_THROWS_AS(load_bytes(bad3), FormatError);
  }
}

TEST_CASE("fuzz: truncation at every length and random damage anywhere never crash") {
  const Dims d = tiny_dims();
  for (int bits : {8, 4}) {
    const auto f = make_files(d, 4, bits, 8);
    // Only the padding after the last tensor may be cut off without harm.
    const auto whole = Container::parse(f.quant);
    std::size_t data_end = 0;
    for (const auto& name : whole.tensor_names()) {
      const auto& t = whole.info(name);
      data_end = std::max(data_end, std::size_t(t.data - f.quant.data()) + t.count * (t.dtype == DType::U8 ? 1 : 4));
    }
    for (std::size_t n = 0; n < data_end; ++n) {
      const std::vector<std::byte> cut(f.quant.begin(), f.quant.begin() + std::ptrdiff_t(n));
      INFO("bits " << bits << " length " << n);
      REQUIRE_THROWS_AS(load_bytes(cut), FormatError);
    }
    // Damage in the header may leave a file that is still valid (a changed norm_eps, say) or may not; either way the
    // loader must throw one of its own errors or produce a model that runs. The sanitizer build catches the rest.
    std::mt19937 g(100 + unsigned(bits));
    std::size_t rejected = 0, accepted = 0;
    for (int it = 0; it < 4000; ++it) {
      auto bad = f.quant;
      const int hits = 1 + int(g() % 3);
      for (int h = 0; h < hits; ++h) bad[g() % bad.size()] = std::byte(g() & 0xFF);
      try {
        const Model m = load_bytes(bad);
        const auto lg = logits_of(m, {1, 2});
        REQUIRE(lg.size() == 2 * m.config().vocab);
        ++accepted;
      } catch (const FormatError&) {
        ++rejected;
      } catch (const std::invalid_argument&) {
        ++rejected;
      }
    }
    INFO("accepted " << accepted << " rejected " << rejected);
    REQUIRE(rejected > accepted);  // padding bytes are the only place damage goes unnoticed, and they are few
  }
}
