#pragma once
// Reader for the tensor container described in docs/FORMAT.md. The file is memory-mapped
// read-only; tensors are pointers into the mapping, so nothing is copied or parsed beyond
// the header. Every length and offset in the header is checked against the file size
// before it is used, and any violation throws ember::FormatError.

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "ember/tensor.hpp"

namespace ember {

struct FormatError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class DType : std::uint32_t { F32 = 0, I32 = 1, U8 = 2 };

struct TensorInfo {
  DType dtype{};
  std::vector<std::size_t> shape;
  std::size_t count = 0;          // number of elements
  const std::byte* data = nullptr;  // points into the file bytes
};

class Container {
 public:
  Container() = default;
  Container(Container&&) noexcept;
  Container& operator=(Container&&) noexcept;
  Container(const Container&) = delete;
  Container& operator=(const Container&) = delete;
  ~Container();

  // Maps the file. Throws FormatError for a malformed file, std::runtime_error if it cannot be opened.
  static Container open(const std::string& path);
  // Parses bytes the caller keeps alive for as long as the Container is used (tests, fuzzing).
  static Container parse(std::span<const std::byte> bytes);

  bool has_tensor(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;  // throws FormatError if missing
  // f32 tensor as a non-owning Tensor of rank <= 4. Throws FormatError for another dtype,
  // a higher rank, or an empty tensor.
  Tensor f32(const std::string& name) const;
  std::span<const std::int32_t> i32(const std::string& name) const;
  std::span<const std::uint8_t> u8(const std::string& name) const;

  bool has_meta(const std::string& key) const { return meta_.count(key) != 0; }
  std::int64_t meta_int(const std::string& key) const;   // throws FormatError if missing or not an integer
  double meta_f64(const std::string& key) const;         // an integer value is accepted too

  std::vector<std::string> tensor_names() const;
  const std::map<std::string, std::variant<std::int64_t, double>>& metadata() const { return meta_; }

 private:
  void parse_header(std::span<const std::byte> bytes);
  void unmap();

  std::map<std::string, TensorInfo> tensors_;
  std::map<std::string, std::variant<std::int64_t, double>> meta_;
  void* map_ = nullptr;
  std::size_t map_size_ = 0;
};

}  // namespace ember
