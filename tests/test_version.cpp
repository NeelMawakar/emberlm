#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <string>

#include "ember/version.hpp"

TEST_CASE("version is major.minor.patch") {
  std::string v = ember::version();
  REQUIRE(std::count(v.begin(), v.end(), '.') == 2);
  REQUIRE(v == "0.1.0");
}
