#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

#include "container_builder.hpp"
#include "ember/container.hpp"

using ember::Container;
using ember::FormatError;

namespace {

Builder sample() {
  Builder b;
  b.meta = {{"n", std::int64_t{-7}}, {"eps", 1.5e-5}};
  b.f32("w", {2, 3}, {1, 2, 3, 4, 5, 6});
  b.f32("v", {3}, {0.5f, -0.5f, 8});
  b.f32("empty", {0}, {});
  return b;
}

Container parse(const std::vector<std::byte>& v) { return Container::parse(v); }

}  // namespace

TEST_CASE("a valid container round-trips metadata and tensors") {
  const auto built = sample().build();
  // Tensor views need 64-byte aligned memory, which a std::vector does not promise; mmap does.
  std::vector<std::byte> storage(built.size() + 64);
  auto addr = reinterpret_cast<std::uintptr_t>(storage.data());
  std::byte* aligned = storage.data() + ((64 - addr % 64) % 64);
  std::copy(built.begin(), built.end(), aligned);
  Container c = Container::parse({aligned, built.size()});
  REQUIRE(c.meta_int("n") == -7);
  REQUIRE(c.meta_f64("eps") == 1.5e-5);
  REQUIRE(c.meta_f64("n") == -7.0);  // integers read as doubles
  REQUIRE_THROWS_AS(c.meta_int("eps"), FormatError);
  REQUIRE_THROWS_AS(c.meta_int("absent"), FormatError);
  REQUIRE(c.tensor_names().size() == 3);
  ember::Tensor w = c.f32("w");
  REQUIRE(w.rank() == 2);
  REQUIRE(w.at({1, 2}) == 6.0f);
  REQUIRE(c.info("empty").count == 0);
  REQUIRE_THROWS_AS(c.f32("empty"), FormatError);
  REQUIRE_THROWS_AS(c.f32("nope"), FormatError);
  // an unaligned buffer is refused when a Tensor view is requested, not silently misused
  std::vector<std::byte> odd(built.size() + 1);
  std::copy(built.begin(), built.end(), odd.begin() + 1);
  REQUIRE_THROWS_AS(Container::parse({odd.data() + 1, built.size()}).f32("w"), std::invalid_argument);
  REQUIRE_THROWS_AS(c.i32("w"), FormatError);
}

TEST_CASE("every strict prefix of a file is rejected cleanly") {
  auto bytes = sample().build();
  // data of the last non-empty tensor ends here; anything shorter must fail
  const std::size_t needed = bytes.size() - 64;  // 'empty' sits after 'v'; trailing padding is optional
  for (std::size_t n = 0; n < bytes.size(); ++n) {
    std::vector<std::byte> cut(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(n));
    INFO("prefix length " << n);
    if (n < needed) {
      REQUIRE_THROWS_AS(parse(cut), FormatError);
    } else {
      try { parse(cut); } catch (const FormatError&) {}  // either outcome is fine, but nothing else may happen
    }
  }
}

TEST_CASE("malformed headers are rejected with FormatError") {
  { Builder b = sample(); b.bad_magic = true; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }
  { Builder b = sample(); b.f32("w", {1}, {1}); REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // duplicate name
  { Builder b = sample(); b.offset_delta = 8; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }    // not a multiple of 64
  { Builder b = sample(); b.offset_delta = -64; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // inside the header
  { Builder b = sample(); b.offset_delta = 1 << 20; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // past the end
  { Builder b = sample(); b.tensors[0].dtype = 9; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }
  { Builder b = sample(); b.tensors[0].dims.clear(); REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // rank 0
  { Builder b = sample(); b.tensors[0].dims = {1ull << 62, 1ull << 62}; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }
  { Builder b = sample(); b.tensors[0].dims = {1ull << 61}; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // bytes overflow
  { Builder b = sample(); b.tensors[0].dims = {1000}; REQUIRE_THROWS_AS(parse(b.build()), FormatError); }  // data too short
}

TEST_CASE("an unknown metadata type is rejected") {
  auto bytes = sample().build();
  // first metadata entry: magic(8) count(4) keylen(4) "n"(1) then the type byte
  bytes[8 + 4 + 4 + 1] = std::byte{7};
  REQUIRE_THROWS_AS(parse(bytes), FormatError);
}

TEST_CASE("random single-byte corruption never crashes the parser") {
  const auto good = sample().build();
  std::mt19937 rng(1234);
  int rejected = 0;
  for (int i = 0; i < 4000; ++i) {
    auto bytes = good;
    for (int flips = 0; flips < 1 + i % 3; ++flips)
      bytes[rng() % bytes.size()] = static_cast<std::byte>(rng() & 0xff);
    try {
      Container c = parse(bytes);
      for (auto& n : c.tensor_names()) {  // whatever parsed must lie inside the buffer
        auto& t = c.info(n);
        REQUIRE(t.data >= bytes.data());
        REQUIRE(t.data + t.count * 4 <= bytes.data() + bytes.size());
      }
    } catch (const FormatError&) {
      ++rejected;
    }
  }
  REQUIRE(rejected > 100);  // the corruption is actually being noticed
}

TEST_CASE("open maps a file from disk, and rejects missing and empty files") {
  const auto dir = std::filesystem::temp_directory_path();
  const auto path = (dir / "ember_test_container.emb").string();
  const auto bytes = sample().build();
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  {
    Container c = Container::open(path);
    Container moved = std::move(c);  // the mapping travels with the object
    ember::Tensor w = moved.f32("w");
    REQUIRE(w.at({0, 1}) == 2.0f);  // views into the map stay valid; tensors are 64-byte aligned
  }
  { std::ofstream f(path, std::ios::binary | std::ios::trunc); }
  REQUIRE_THROWS_AS(Container::open(path), FormatError);
  std::filesystem::remove(path);
  REQUIRE_THROWS_AS(Container::open(path), std::runtime_error);
}
