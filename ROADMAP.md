# Roadmap

Work goes in order. Each item ships with tests and documentation. Version 1 is complete; Version 2 is the current work.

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

## Version 2

Target: December 31. Version 1 measured several techniques that did not pay off. Version 2 runs a well-known model and goes after the causes.

- [x] **GPT-2.** Learned positions, LayerNorm, GELU and biases, GPT-2's exact text splitting, and a weight converter. Checked layer by layer against PyTorch with small random GPT-2 models in CI, and against the published weights where they can be downloaded. If they cannot be, say so and leave that check to the owner. (Done except that: huggingface.co is unreachable from the build environment, so the published-weights check is the owner's; commands are in the README.)
- [ ] **Integer kernels.** Quantized activations and integer dot products, with scalar and AVX2 versions tested against each other. In version 1, 4-bit weights ran at 0.73x the speed of full precision; profile first, then report the new figure either way.
- [ ] **Quantized file format.** Memory-mapped 8-bit and 4-bit weights, so memory use really falls. Versioned and checksummed; corrupt files are rejected, with fuzz tests.
- [ ] **Paged KV cache with shared prefixes.** Fixed-size pages, reference counts and copy-on-write, so requests with the same opening reuse work. Output must be identical with sharing on or off.
- [ ] **Chunked prompt processing.** Split long prompts across steps so that they do not stall other requests. Measure time to first token and the delay between tokens under mixed load.
- [ ] **Speculative sampling.** The rejection rule for temperature and top-p sampling, with statistical tests that the output distribution is unchanged.
- [ ] **Structured output.** Compile a subset of JSON Schema to an automaton and mask tokens so that every finished reply is valid. Measure the cost per token.

## Later

- [ ] GPU backend. It needs a GPU to test on, which the build environment does not have.
