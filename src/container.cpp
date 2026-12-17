#include "ember/container.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

namespace ember {
namespace {

// Bounds-checked little-endian reader over the file bytes.
class Reader {
 public:
  explicit Reader(std::span<const std::byte> b) : b_(b) {}
  std::size_t pos() const { return pos_; }
  void need(std::size_t n) const {
    if (n > b_.size() - pos_) throw FormatError("header runs past the end of the file");
  }
  template <typename T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, b_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;  // the format is little-endian, as is every machine this engine targets
  }
  std::string str(std::size_t n) {
    need(n);
    std::string s(reinterpret_cast<const char*>(b_.data() + pos_), n);
    pos_ += n;
    return s;
  }

 private:
  std::span<const std::byte> b_;
  std::size_t pos_ = 0;
};

std::size_t elem_size(DType t) { return t == DType::U8 ? 1 : 4; }

}  // namespace

Container::Container(Container&& o) noexcept
    : tensors_(std::move(o.tensors_)), meta_(std::move(o.meta_)), map_(o.map_), map_size_(o.map_size_) {
  o.map_ = nullptr;
  o.map_size_ = 0;
}

Container& Container::operator=(Container&& o) noexcept {
  if (this != &o) {
    unmap();
    tensors_ = std::move(o.tensors_);
    meta_ = std::move(o.meta_);
    map_ = o.map_;
    map_size_ = o.map_size_;
    o.map_ = nullptr;
    o.map_size_ = 0;
  }
  return *this;
}

Container::~Container() { unmap(); }

void Container::unmap() {
  if (map_) munmap(map_, map_size_);
  map_ = nullptr;
  map_size_ = 0;
}

Container Container::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    throw FormatError(path + ": empty or unreadable file");
  }
  const auto size = static_cast<std::size_t>(st.st_size);
  void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping stays valid after the descriptor is closed
  if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  Container c;
  c.map_ = p;
  c.map_size_ = size;
  c.parse_header({static_cast<const std::byte*>(p), size});  // on a throw, ~Container unmaps
  return c;
}

Container Container::parse(std::span<const std::byte> bytes) {
  Container c;
  c.parse_header(bytes);
  return c;
}

void Container::parse_header(std::span<const std::byte> bytes) {
  Reader r(bytes);
  if (bytes.size() < 8 || std::memcmp(bytes.data(), "EMBTENS1", 8) != 0) throw FormatError("bad magic");
  r.str(8);

  const auto n_meta = r.get<std::uint32_t>();
  for (std::uint32_t i = 0; i < n_meta; ++i) {
    std::string key = r.str(r.get<std::uint32_t>());
    const auto type = r.get<std::uint8_t>();
    if (type == 0) {
      meta_[key] = r.get<std::int64_t>();
    } else if (type == 1) {
      meta_[key] = r.get<double>();
    } else {
      throw FormatError("unknown metadata type for '" + key + "'");
    }
  }

  struct Pending { std::string name; TensorInfo info; std::uint64_t offset; std::size_t bytes; };
  std::vector<Pending> pending;
  const auto n_tensors = r.get<std::uint32_t>();
  for (std::uint32_t i = 0; i < n_tensors; ++i) {
    Pending p;
    p.name = r.str(r.get<std::uint32_t>());
    const auto dt = r.get<std::uint32_t>();
    if (dt > 2) throw FormatError("unknown dtype for '" + p.name + "'");
    p.info.dtype = static_cast<DType>(dt);
    const auto rank = r.get<std::uint32_t>();
    if (rank == 0) throw FormatError("rank 0 tensor '" + p.name + "'");
    r.need(static_cast<std::size_t>(rank) * 8);  // reject absurd ranks before looping
    std::size_t count = 1;
    for (std::uint32_t d = 0; d < rank; ++d) {
      const auto dim = r.get<std::uint64_t>();
      if (dim > std::numeric_limits<std::size_t>::max()) throw FormatError("dimension too large");
      if (dim != 0 && count > std::numeric_limits<std::size_t>::max() / dim)
        throw FormatError("element count overflows for '" + p.name + "'");
      count *= static_cast<std::size_t>(dim);
      p.info.shape.push_back(static_cast<std::size_t>(dim));
    }
    p.info.count = count;
    if (count > std::numeric_limits<std::size_t>::max() / elem_size(p.info.dtype))
      throw FormatError("byte size overflows for '" + p.name + "'");
    p.bytes = count * elem_size(p.info.dtype);
    p.offset = r.get<std::uint64_t>();
    pending.push_back(std::move(p));
  }

  const std::uint64_t data_start = (r.pos() + 63) / 64 * 64;
  for (auto& p : pending) {
    if (p.offset % 64 != 0) throw FormatError("offset of '" + p.name + "' is not a multiple of 64");
    if (p.offset < data_start) throw FormatError("data of '" + p.name + "' lies inside the header");
    if (p.offset > bytes.size() || p.bytes > bytes.size() - p.offset)
      throw FormatError("data of '" + p.name + "' runs past the end of the file");
    p.info.data = bytes.data() + p.offset;
    if (!tensors_.emplace(p.name, std::move(p.info)).second) throw FormatError("duplicate tensor '" + p.name + "'");
  }
}

const TensorInfo& Container::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw FormatError("missing tensor '" + name + "'");
  return it->second;
}

Tensor Container::f32(const std::string& name) const {
  const TensorInfo& t = info(name);
  if (t.dtype != DType::F32) throw FormatError("tensor '" + name + "' is not f32");
  if (t.shape.size() > kMaxDims) throw FormatError("tensor '" + name + "' has rank above 4");
  if (t.count == 0) throw FormatError("tensor '" + name + "' is empty");
  // read-only mapping: the engine never writes through weight views
  return Tensor::view(const_cast<float*>(reinterpret_cast<const float*>(t.data)), t.shape);
}

std::span<const std::int32_t> Container::i32(const std::string& name) const {
  const TensorInfo& t = info(name);
  if (t.dtype != DType::I32) throw FormatError("tensor '" + name + "' is not i32");
  if (reinterpret_cast<std::uintptr_t>(t.data) % alignof(std::int32_t) != 0) throw FormatError("tensor '" + name + "' is misaligned");
  return {reinterpret_cast<const std::int32_t*>(t.data), t.count};
}

std::span<const std::uint8_t> Container::u8(const std::string& name) const {
  const TensorInfo& t = info(name);
  if (t.dtype != DType::U8) throw FormatError("tensor '" + name + "' is not u8");
  return {reinterpret_cast<const std::uint8_t*>(t.data), t.count};
}

std::int64_t Container::meta_int(const std::string& key) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || !std::holds_alternative<std::int64_t>(it->second))
    throw FormatError("missing integer metadata '" + key + "'");
  return std::get<std::int64_t>(it->second);
}

double Container::meta_f64(const std::string& key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) throw FormatError("missing metadata '" + key + "'");
  if (std::holds_alternative<double>(it->second)) return std::get<double>(it->second);
  return static_cast<double>(std::get<std::int64_t>(it->second));
}

std::vector<std::string> Container::tensor_names() const {
  std::vector<std::string> v;
  for (auto& kv : tensors_) v.push_back(kv.first);
  return v;
}

}  // namespace ember
