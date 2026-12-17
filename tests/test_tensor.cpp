#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <vector>

#include "ember/tensor.hpp"

using ember::Tensor;

TEST_CASE("a new tensor is zeroed and 64-byte aligned") {
  Tensor t({3, 5});
  REQUIRE(t.rank() == 2);
  REQUIRE(t.size() == 15);
  REQUIRE(t.dim(0) == 3);
  REQUIRE(t.dim(1) == 5);
  REQUIRE(reinterpret_cast<std::uintptr_t>(t.data()) % ember::kAlignment == 0);
  for (float x : t.span()) REQUIRE(x == 0.0f);
  REQUIRE(t.owns_memory());
}

TEST_CASE("at() uses row-major order") {
  Tensor t({2, 3, 4});
  t.at({1, 2, 3}) = 7.0f;
  REQUIRE(t.data()[1 * 12 + 2 * 4 + 3] == 7.0f);
  t.at({0, 1, 0}) = 2.0f;
  REQUIRE(t.data()[4] == 2.0f);
}

TEST_CASE("at() rejects bad indices") {
  Tensor t({2, 3});
  REQUIRE_THROWS_AS(t.at({2, 0}), std::out_of_range);
  REQUIRE_THROWS_AS(t.at({0, 3}), std::out_of_range);
  REQUIRE_THROWS_AS(t.at({0}), std::out_of_range);
  REQUIRE_THROWS_AS(t.at({0, 0, 0}), std::out_of_range);
  REQUIRE_THROWS_AS(t.dim(2), std::out_of_range);
}

TEST_CASE("invalid shapes are rejected") {
  REQUIRE_THROWS_AS(Tensor(std::initializer_list<std::size_t>{}), std::invalid_argument);
  REQUIRE_THROWS_AS(Tensor({2, 0}), std::invalid_argument);
  REQUIRE_THROWS_AS(Tensor({1, 1, 1, 1, 1}), std::invalid_argument);
  std::size_t huge = std::size_t{1} << 62;
  REQUIRE_THROWS_AS(Tensor({huge, 4}), std::length_error);
}

TEST_CASE("a size that is not a multiple of the alignment still allocates") {
  Tensor t({1});
  t.at({0}) = 1.5f;
  REQUIRE(t.at({0}) == 1.5f);
}

TEST_CASE("reshape shares memory and checks the element count") {
  Tensor t({2, 6});
  t.at({1, 1}) = 4.0f;
  std::vector<std::size_t> s{3, 4};
  Tensor r = t.reshaped(s);
  REQUIRE(r.data() == t.data());
  REQUIRE(r.at({1, 3}) == 4.0f);  // flat index 7 in both
  std::vector<std::size_t> bad{5, 2};
  REQUIRE_THROWS_AS(t.reshaped(bad), std::invalid_argument);
}

TEST_CASE("a reshaped tensor keeps the memory alive after the original is gone") {
  Tensor r;
  {
    Tensor t({4});
    t.at({2}) = 9.0f;
    std::vector<std::size_t> s{2, 2};
    r = t.reshaped(s);
  }
  REQUIRE(r.at({1, 0}) == 9.0f);  // checked under AddressSanitizer in CI
}

TEST_CASE("views wrap external memory and validate alignment") {
  alignas(64) float buf[16] = {};
  std::vector<std::size_t> s{4, 4};
  Tensor v = Tensor::view(buf, s);
  REQUIRE_FALSE(v.owns_memory());
  v.at({1, 2}) = 3.0f;
  REQUIRE(buf[6] == 3.0f);
  REQUIRE_THROWS_AS(Tensor::view(buf + 1, s), std::invalid_argument);
  REQUIRE_THROWS_AS(Tensor::view(nullptr, s), std::invalid_argument);
}
