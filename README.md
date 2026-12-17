# emberlm

A language model inference engine written from scratch in C++20. It runs transformer models on an ordinary CPU, with no machine learning framework underneath.

**Status:** foundation, reference models, tensor kernels, forward pass and text generation (tokenizer, KV cache, sampling) done; quantization is next. [ROADMAP.md](ROADMAP.md) tracks progress.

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

## Kernels

`include/ember/kernels.hpp` has the five operations a Llama-style model needs: `matmul_nt` (x times a weight
matrix stored `[out, in]`), `softmax_rows`, `rmsnorm_rows`, `silu` and `swiglu`. Each has a scalar version
(`ember::kernels::scalar`) and an AVX2+FMA version (`ember::kernels::avx2`); the plain names pick one at run
time with `__builtin_cpu_supports`, so one binary runs on any x86-64 and on other CPUs falls back to scalar.
`tests/test_kernels.cpp` checks both versions against a double-precision reference and against each other. AVX2 `exp` is
a Cephes-style polynomial, with relative error under about 2e-6 in the tests (see docs/DECISIONS.md).
No speed figures yet: the benchmark roadmap item will measure them.

## Forward pass

`ember::Model::load(path)` memory-maps a weights file (`include/ember/container.hpp` reads the format, checking every
length and offset against the file size) and `forward(ids)` returns the logits for every position. Passing a trace
callback receives each layer's output under the names used in the reference files. `forward(ids)` runs a whole sequence from scratch; `forward(ids, cache)` continues from a `KVCache` (below).

`tests/test_model.cpp` checks it two ways. Always: against a plain double-precision implementation written from the
formulas in the test itself, on a random model, layer by layer, plus causality and bad-input tests. When the reference
models exist (`python -m reference.build`, see below): against every PyTorch activation of the fixed prompt, with the same
tolerance as the NumPy check (rtol 2e-4, atol 2e-5), and each greedy token of the reference continuation must be the argmax
of our logits. Both reference models pass locally in release, AddressSanitizer and ThreadSanitizer builds; CI runs the reference match under AddressSanitizer. Run from the repository root:

```
cmake --build build && ./build/ember_tests          # reference tests are skipped with a warning if build/reference is missing
EMBER_REQUIRE_REFERENCE=1 ./build/ember_tests       # fail instead of skipping
```

CI builds barely-trained reference models (`--steps-scale 0.05`) and requires the match, since agreement does not
depend on model quality.

## Generation

- **Tokenizer** (`ember/tokenizer.hpp`): byte-pair encoding after Sennrich et al. (2016), reading the `tokenizer.bin` that
  `reference/bpe.py` writes. Encoding must give exactly the ids the Python code gives; tests compare against a small committed
  tokenizer with expected ids made by `python3 -m reference.make_tok_golden` (`tests/data/`), against a plain
  rescan-after-every-merge encoder on random merge tables, and, when the reference models exist, the PyTorch-side test vectors.
- **KV cache** (`KVCache`): keys and values of every layer are kept per position, so decoding a token costs one position
  instead of re-running the whole sequence. `forward(ids, cache)` can be called with any split of a sequence (all at once, one
  token at a time, chunks) and `cache.truncate(n)` rewinds; the tests check several splits (whole, 1+15, 15+1, 5+5+6, token by token) against the one-shot call.
- **Sampling** (`ember/sampler.hpp`): greedy (temperature 0), temperature, and top-p (Holtzman et al. 2020). The random
  generator is SplitMix64 written in the repository so a seed gives the same text on every platform.
- **`generate`** (`ember/generate.hpp`) and a command line tool:

```
cmake --build build --target ember_gen
./build/ember_gen build/reference/small.emb build/reference/tokenizer.bin "ROMEO:" --n 200 --temp 0.8 --top-p 0.9 --seed 1
```

Tests check that greedy generation with the cache equals recomputing the whole sequence at every step, that the same holds
for sampled generation with a fixed seed, and (reference models present) that greedy generation reproduces PyTorch's
continuation. No speed figures yet: the benchmark roadmap item will measure cached against uncached decoding.

## Reference models

`reference/` trains two small models in PyTorch and exports what the C++ engine is tested against:
weights, a byte-pair tokenizer, and the output of every layer for a fixed prompt. Formats are in
[docs/FORMAT.md](docs/FORMAT.md). The text is Tiny Shakespeare (1.1 MB, public domain Shakespeare),
downloaded by the script from the char-rnn repository (MIT) and checked against a pinned SHA-256.

```
python3 -m venv .venv
.venv/bin/pip install numpy pytest torch     # use --index-url https://download.pytorch.org/whl/cpu for a smaller install
.venv/bin/python -m pytest -q tests_py       # about 1 second, no training
.venv/bin/python -m reference.build --out build/reference
```

Output goes to `build/reference/` (git-ignored; weights are not committed).

| model | layers | dim | heads | ffn | parameters | file |
|---|---|---|---|---|---|---|
| small | 6 | 192 | 6 | 512 | 2.8 M | 11 MB |
| tiny | 2 | 64 | 2 | 192 | 0.14 M | 0.56 MB |

Both use a 512-token vocabulary (256 bytes plus 256 merges, 1.93 bytes per token on this text).

Measured by `python -m reference.build` on 2026-12-17, 4 vCPU Intel Xeon (cloud VM; `nproc` = 4), PyTorch 2.15 CPU threads = 4,
seed fixed; held-out is the last 5% of the text, batch of 64 windows of 128 tokens:

| model | training time | last-batch train loss | held-out loss | held-out perplexity (per token) |
|---|---|---|---|---|
| small (1500 steps) | 398 s | 1.93 | 3.04 | 20.9 |
| tiny (1200 steps) | 33 s | 2.62 | 3.11 | 22.4 |

These are not good language models. The small model overfits the 1 MB corpus (train 1.93 vs held-out 3.04), so it
is barely better than the tiny one on unseen text. That is acceptable here: the models exist to test an inference
engine, and both produce text-like output. Training is not bit-for-bit reproducible across machines.
