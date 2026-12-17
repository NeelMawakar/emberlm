#pragma once
// Writes the tensor container of docs/FORMAT.md in memory, for tests. Independent of the
// reader in src/container.cpp on purpose.
#include <cstdint>
#include <cstring>
#include <string>
#include <variant>
#include <vector>

struct BuilderTensor {
  std::string name;
  std::uint32_t dtype;  // 0 f32, 1 i32, 2 u8
  std::vector<std::uint64_t> dims;
  std::vector<std::byte> bytes;
};

class Builder {
 public:
  std::vector<std::pair<std::string, std::variant<std::int64_t, double>>> meta;
  std::vector<BuilderTensor> tensors;

  void f32(const std::string& name, std::vector<std::uint64_t> dims, const std::vector<float>& v) {
    BuilderTensor t{name, 0, std::move(dims), std::vector<std::byte>(v.size() * 4)};
    if (!v.empty()) std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    tensors.push_back(std::move(t));
  }

  // Hooks to build deliberately broken files.
  std::int64_t offset_delta = 0;     // added to the first tensor's offset
  bool bad_magic = false;

  std::vector<std::byte> build() const {
    std::vector<std::byte> out;
    auto put = [&](const void* p, std::size_t n) {
      const auto* b = static_cast<const std::byte*>(p);
      out.insert(out.end(), b, b + n);
    };
    auto u32 = [&](std::uint32_t v) { put(&v, 4); };
    auto u64 = [&](std::uint64_t v) { put(&v, 8); };
    put(bad_magic ? "EMBTENX1" : "EMBTENS1", 8);
    u32(static_cast<std::uint32_t>(meta.size()));
    for (auto& [k, v] : meta) {
      u32(static_cast<std::uint32_t>(k.size()));
      put(k.data(), k.size());
      if (std::holds_alternative<std::int64_t>(v)) {
        out.push_back(std::byte{0});
        auto x = std::get<std::int64_t>(v);
        put(&x, 8);
      } else {
        out.push_back(std::byte{1});
        auto x = std::get<double>(v);
        put(&x, 8);
      }
    }
    u32(static_cast<std::uint32_t>(tensors.size()));
    // header size is known only after writing it, so compute entry sizes first
    std::size_t header = out.size();
    for (auto& t : tensors) header += 4 + t.name.size() + 4 + 4 + 8 * t.dims.size() + 8;
    std::uint64_t cursor = (header + 63) / 64 * 64;
    std::vector<std::uint64_t> offsets;
    for (auto& t : tensors) {
      offsets.push_back(cursor);
      cursor = (cursor + t.bytes.size() + 63) / 64 * 64;
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      auto& t = tensors[i];
      u32(static_cast<std::uint32_t>(t.name.size()));
      put(t.name.data(), t.name.size());
      u32(t.dtype);
      u32(static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims) u64(d);
      u64(static_cast<std::uint64_t>(static_cast<std::int64_t>(offsets[i]) + (i == 0 ? offset_delta : 0)));
    }
    out.resize((out.size() + 63) / 64 * 64);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      out.resize(offsets[i]);
      out.insert(out.end(), tensors[i].bytes.begin(), tensors[i].bytes.end());
    }
    out.resize((out.size() + 63) / 64 * 64);
    return out;
  }
};
