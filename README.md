# emberlm

A language model inference engine written from scratch in C++20. It runs transformer models on an ordinary CPU, with no machine learning framework underneath.

**Status:** foundation done (build, tests, CI, tensor type); no model code yet. [ROADMAP.md](ROADMAP.md) tracks progress.

## The problem

Generating text one token at a time is mostly a fight with memory: weights have to be read for every token, and attention looks back at everything so far. emberlm implements the techniques real engines use to make that fast, and measures what each one gains and costs.

## Design

```
weights file -> memory map -> tensor kernels (scalar, AVX2) -> transformer -> KV cache -> sampler -> tokens
                                                                   ^
                                              scheduler batches many requests together
```

- **KV cache:** earlier attention results are kept, so each new token doesn't repeat them.
- **Quantization:** 8-bit and 4-bit weights, with the loss in quality measured, not assumed.
- **Speculative decoding:** a small model guesses several tokens and the large one checks them at once. Greedy output must be identical with it on or off.
- **Continuous batching:** requests join and leave the running batch at every step.
- **Verification:** each layer's output is compared with a PyTorch reference.

Small models trained by a script in this repository make every test and benchmark reproducible without a large download. Openly licensed GPT-2 weights are supported too.

Stack: C++20, CMake, Catch2, AVX2. Python and PyTorch are used only for training the test models and checking results.

## Build and test

Needs CMake 3.20+, a C++20 compiler, and network access the first time (CMake downloads Catch2).

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizer builds: add `-DEMBER_SANITIZE=address` (AddressSanitizer + UBSan) or `-DEMBER_SANITIZE=thread`.
CI runs all three. Design notes are in [docs/DECISIONS.md](docs/DECISIONS.md).
