// Writes a quantized copy of a model file, ready to be memory-mapped (docs/FORMAT.md, "Quantized weights").
//   ember_quantize MODEL.emb OUT.embq --bits 8|4 [--group 32]
#include <iostream>
#include <string>

#include "ember/qformat.hpp"

int main(int argc, char** argv) {
  if (argc < 5 || (argc - 3) % 2 != 0) {
    std::cerr << "usage: ember_quantize MODEL.emb OUT.embq --bits 8|4 [--group G]\n";
    return 2;
  }
  try {
    int bits = 0;
    std::size_t group = 32;
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string f = argv[i], v = argv[i + 1];
      if (f == "--bits") bits = std::stoi(v);
      else if (f == "--group") group = std::stoul(v);
      else throw std::invalid_argument("unknown option " + f);
    }
    const auto src = ember::Container::open(argv[1]);
    ember::qformat::write_quantized(src, argv[2], bits, group);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
