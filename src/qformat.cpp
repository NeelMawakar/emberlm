#include "ember/qformat.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <variant>
#include <vector>

#include "ember/quant.hpp"

namespace ember::qformat {
namespace {

const std::array<std::uint32_t, 256>& crc_table() {
  static const auto t = [] {
    std::array<std::uint32_t, 256> a{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      a[i] = c;
    }
    return a;
  }();
  return t;
}

std::size_t elem_size(DType t) { return t == DType::U8 ? 1 : 4; }

struct Out {
  std::string name;
  DType dtype;
  std::vector<std::size_t> dims;
  const void* data;
  std::size_t bytes;
};

}  // namespace

std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc) {
  const auto& t = crc_table();
  const auto* p = static_cast<const unsigned char*>(data);
  crc = ~crc;
  for (std::size_t i = 0; i < n; ++i) crc = t[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return ~crc;
}

bool is_matrix_name(const std::string& name) {
  const auto dot = name.rfind('.');
  if (name.rfind("layers.", 0) != 0 || dot == std::string::npos) return false;
  const std::string leaf = name.substr(dot + 1);
  return leaf == "wq" || leaf == "wk" || leaf == "wv" || leaf == "wo" || leaf == "w_gate" || leaf == "w_up" || leaf == "w_down";
}

void write_quantized(const Container& src, const std::string& path, int bits, std::size_t group) {
  if (bits != 8 && bits != 4) throw std::invalid_argument("bits must be 8 or 4");
  if (src.has_meta("qformat")) throw std::invalid_argument("the source is already quantized");
  std::vector<QMatrix> keep;  // owns the codes and scales until the file is written
  keep.reserve(src.tensor_names().size());
  std::vector<Out> out;
  for (const std::string& name : src.tensor_names()) {
    const TensorInfo& t = src.info(name);
    if (!is_matrix_name(name)) {
      out.push_back({name, t.dtype, t.shape, t.data, t.count * elem_size(t.dtype)});
      continue;
    }
    if (t.dtype != DType::F32 || t.shape.size() != 2) throw std::invalid_argument("matrix '" + name + "' must be a 2-D f32 tensor");
    const std::size_t rows = t.shape[0], cols = t.shape[1];
    keep.push_back(QMatrix::quantize(reinterpret_cast<const float*>(t.data), rows, cols, bits, group));
    const QMatrix& q = keep.back();
    out.push_back({name + ".q", DType::U8, {rows, bits == 8 ? cols : cols / 2}, q.q_data(), rows * (bits == 8 ? cols : cols / 2)});
    out.push_back({name + ".s", DType::F32, {rows, cols / group}, q.scales(), rows * (cols / group) * sizeof(float)});
  }

  std::vector<std::pair<std::string, std::variant<std::int64_t, double>>> meta(src.metadata().begin(), src.metadata().end());
  meta.emplace_back("qformat", kVersion);
  meta.emplace_back("quant_bits", std::int64_t(bits));
  meta.emplace_back("quant_group", std::int64_t(group));
  for (const Out& o : out) meta.emplace_back("crc32:" + o.name, std::int64_t(crc32(o.data, o.bytes)));

  std::vector<std::byte> buf;
  auto put = [&](const void* p, std::size_t n) { const auto* b = static_cast<const std::byte*>(p); buf.insert(buf.end(), b, b + n); };
  auto u32 = [&](std::uint32_t v) { put(&v, 4); };
  auto u64 = [&](std::uint64_t v) { put(&v, 8); };
  put("EMBTENS1", 8);
  u32(std::uint32_t(meta.size()));
  for (const auto& [k, v] : meta) {
    u32(std::uint32_t(k.size()));
    put(k.data(), k.size());
    if (std::holds_alternative<std::int64_t>(v)) { buf.push_back(std::byte{0}); const auto x = std::get<std::int64_t>(v); put(&x, 8); }
    else { buf.push_back(std::byte{1}); const auto x = std::get<double>(v); put(&x, 8); }
  }
  u32(std::uint32_t(out.size()));
  std::size_t header = buf.size();
  for (const Out& o : out) header += 4 + o.name.size() + 4 + 4 + 8 * o.dims.size() + 8;
  std::uint64_t cursor = (header + 63) / 64 * 64;
  std::vector<std::uint64_t> offsets;
  for (const Out& o : out) { offsets.push_back(cursor); cursor = (cursor + o.bytes + 63) / 64 * 64; }
  for (std::size_t i = 0; i < out.size(); ++i) {
    u32(std::uint32_t(out[i].name.size()));
    put(out[i].name.data(), out[i].name.size());
    u32(std::uint32_t(out[i].dtype));
    u32(std::uint32_t(out[i].dims.size()));
    for (auto d : out[i].dims) u64(d);
    u64(offsets[i]);
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    buf.resize(offsets[i]);
    put(out[i].data, out[i].bytes);
  }
  buf.resize((buf.size() + 63) / 64 * 64);

  const std::string tmp = path + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + tmp);
  const bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
  if (std::fclose(f) != 0 || !ok) { std::remove(tmp.c_str()); throw std::runtime_error("short write to " + tmp); }
  std::filesystem::rename(tmp, path);
}

void verify(const Container& c) {
  std::size_t seen = 0;
  for (const std::string& name : c.tensor_names()) {
    const TensorInfo& t = c.info(name);
    const auto it = c.metadata().find("crc32:" + name);
    if (it == c.metadata().end() || !std::holds_alternative<std::int64_t>(it->second))
      throw FormatError("no checksum for tensor '" + name + "'");
    ++seen;
    const std::int64_t want = std::get<std::int64_t>(it->second);
    const std::size_t bytes = t.count * elem_size(t.dtype);
    if (want < 0 || want > 0xFFFFFFFFll || crc32(t.data, bytes) != std::uint32_t(want))
      throw FormatError("checksum mismatch in tensor '" + name + "'");
  }
  std::size_t crc_keys = 0;
  for (const auto& kv : c.metadata()) if (kv.first.rfind("crc32:", 0) == 0) ++crc_keys;
  if (crc_keys != seen) throw FormatError("checksum entry for a tensor that does not exist");
  // A checksum only proves the bytes are the ones that were written. The writer never emits -128, so a file with one is not ours.
  if (c.meta_int("quant_bits") == 8)
    for (const std::string& name : c.tensor_names()) {
      if (name.size() < 2 || name.compare(name.size() - 2, 2, ".q") != 0) continue;
      const TensorInfo& t = c.info(name);
      for (std::size_t i = 0; i < t.count; ++i)
        if (static_cast<std::int8_t>(t.data[i]) == -128) throw FormatError("8-bit code -128 in '" + name + "'");
    }
}

}  // namespace ember::qformat
