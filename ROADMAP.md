# Roadmap

Work goes in order. Each item ships with tests and documentation. The project is finished when everything under "Version 1" is checked.

## Version 1

- [ ] **Foundation.** CMake project, Catch2, CI with address and undefined-behavior sanitizers.
- [ ] **Reference models.** A script that trains a small and a tiny model on public domain text, and exports weights, tokenizer and per-layer reference outputs.
- [ ] **Tensor kernels.** Matrix multiply, softmax, normalization and activation, in scalar and AVX2 versions tested against each other.
- [ ] **Forward pass.** Memory-mapped weights and a full transformer that matches the PyTorch reference layer by layer.
- [ ] **Generation.** Byte-pair tokenizer, KV cache, and greedy, temperature and top-p sampling. Cached and uncached results must match.
- [ ] **Quantization.** 8-bit and 4-bit weights, with speed, memory and perplexity beside full precision.
- [ ] **Threads.** Parallel kernels, clean under the thread sanitizer, with scaling measured.
- [ ] **Speculative decoding.** Draft and verify, proven to leave greedy output unchanged, with acceptance rate and speedup reported.
- [ ] **Server.** Streaming HTTP API with continuous batching, cancellation and memory limits.
- [ ] **Benchmarks.** One command that reproduces the effect of each technique, with hardware and settings recorded.

## Later

- [ ] GPT-2 weights, checked against published outputs
- [ ] GPU backend
- [ ] Paged KV cache with shared prefixes
