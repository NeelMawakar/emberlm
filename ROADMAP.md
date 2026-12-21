# Roadmap

Work goes in order. Each item ships with tests and documentation. The project is finished when everything under "Version 1" is checked.

## Version 1

- [x] **Foundation.** CMake project, Catch2, CI with address and undefined-behavior sanitizers.
- [x] **Reference models.** A script that trains a small and a tiny model on public domain text, and exports weights, tokenizer and per-layer reference outputs.
- [x] **Tensor kernels.** Matrix multiply, softmax, normalization and activation, in scalar and AVX2 versions tested against each other.
- [x] **Forward pass.** Memory-mapped weights and a full transformer that matches the PyTorch reference layer by layer.
- [x] **Generation.** Byte-pair tokenizer, KV cache, and greedy, temperature and top-p sampling. Cached and uncached results must match.
- [x] **Quantization.** 8-bit and 4-bit weights, with speed, memory and perplexity beside full precision.
- [x] **Threads.** Parallel kernels, clean under the thread sanitizer, with scaling measured.
- [x] **Speculative decoding.** Draft and verify, proven to leave greedy output unchanged, with acceptance rate and speedup reported.
- [x] **Server.** Streaming HTTP API with continuous batching, cancellation and memory limits.
- [x] **Benchmarks.** One command that reproduces the effect of each technique, with hardware and settings recorded.

## Later

- [ ] GPT-2 weights, checked against published outputs
- [ ] GPU backend
- [ ] Paged KV cache with shared prefixes
