#pragma once
// Quantized model files (docs/FORMAT.md, "Quantized weights"). The file is an ordinary tensor container in which
// each big weight matrix NAME is replaced by two tensors: NAME.q (u8, the codes) and NAME.s (f32, one scale per group),
// plus metadata qformat (version), quant_bits, quant_group and, for every tensor, a CRC-32 of its bytes under the key
// "crc32:<tensor name>". The model maps the file and uses the codes in place, so 4-bit weights really take a quarter
// of the memory of float32 ones, and a file need not be quantized again at every start.
#include <cstddef>
#include <cstdint>
#include <string>

#include "ember/container.hpp"

namespace ember::qformat {

inline constexpr std::int64_t kVersion = 1;

// CRC-32 as in zlib/PNG (polynomial 0xEDB88320, reflected). crc32("123456789") == 0xCBF43926.
std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc = 0);

// True for the tensors that get quantized: layers.{i}.{wq,wk,wv,wo,w_gate,w_up,w_down}.
bool is_matrix_name(const std::string& name);

// Reads an f32 model container and writes the quantized file `path` (bits 8 or 4). Throws std::invalid_argument if the
// source is already quantized or a matrix does not fit the group size, std::runtime_error if the file cannot be written.
// The file is written under a temporary name and renamed, so a failed run never leaves a half-written model.
void write_quantized(const Container& src, const std::string& path, int bits, std::size_t group = 32);

// Throws FormatError unless every tensor has exactly one checksum entry that matches its bytes, no checksum entry is
// left over, and the codes are valid (an 8-bit code is never -128, which the integer kernels rely on).
// Reads every byte of the file once.
void verify(const Container& c);

}  // namespace ember::qformat
