# emberlm

A language model inference engine written from scratch in C++20. It runs transformer models on an ordinary CPU, with no machine learning framework underneath.

**Status:** foundation, reference models, tensor kernels, forward pass and text generation (tokenizer, KV cache, sampling) done; quantization, threads and speculative decoding done; the server (continuous batching scheduler and HTTP streaming) and the benchmark command are done, so **Version 1 is complete**. **Version 2 is complete** except the check against GPT-2's published weights, which is the owner's (the download is blocked here); a fresh clone builds and passes all tests (2026-12-31). Version 2 adds: a paged KV cache with shared prompt prefixes, GPT-2 (model, converter, tokenizer; the published weights are unchecked, see below), integer kernels (int8 activations with integer dot products, `--int-act 1`) and a memory-mapped, checksummed quantized file format (`ember_quantize`), chunked prompt processing (`--prefill-chunk`) speculative sampling (`generate_speculative_sampled`) and structured output (`generate_structured`: replies that always fit a JSON Schema). [ROADMAP.md](ROADMAP.md) tracks progress.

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

Small models trained by a script in this repository make every test and benchmark reproducible without a large download. GPT-2 is supported (model, converter and tokenizer; the published weights have not been checked here); see [ROADMAP.md](ROADMAP.md).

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

## Quantized files

```
./build/ember_quantize model.emb model.embq --bits 4          # about a second for a 438 MB model
./build/ember_eval model.embq tokenizer.bin text.txt          # bits and group come from the file; --verify 0 skips the checksums
```

A `.embq` file holds the 8- or 4-bit codes and scales of every big matrix (layout in [docs/FORMAT.md](docs/FORMAT.md)) next to the
float embedding table and norms. The model uses the codes straight from the memory map, so nothing is quantized or copied at
start-up, and the logits are identical to quantizing at load time (a test compares them bit for bit, with and without integer activations).
Every tensor carries a CRC-32; a truncated or damaged file, a bad scale or an unknown version is rejected with a `FormatError`, and with verification on so is an 8-bit code of -128 (never written; the check is skipped by `--verify 0`). Tests cut a file at every length, flip every byte of every tensor, and apply 4000 random
damages per bit width (run under AddressSanitizer in CI). The CRC detects accidents, not tampering, and the header and padding are not covered (see FORMAT.md).

Measured memory, with a **randomly initialised** model (d=1024, 8 layers, 16 heads, ffn 2752, vocab 8192; 438 MB as float32; the speed and
memory of a model do not depend on its weights, quality is not measured here), `ember_eval ... --window 32 --decode 24 --runs 2` on
2026-12-30, 4 vCPU Intel Xeon @ 2.30 GHz cloud VM. RSS is `VmRSS` from `/proc` right after loading and at the end of the run:

| how the weights are loaded | file size | weight bytes | RSS after load | RSS at end |
|---|---|---|---|---|
| float32 file, no quantization | 438 MB | 438 MB | 4 MB (lazily mapped) | 432 MB |
| float32 file, `--quant 8` (quantize at load) | 438 MB | 147 MB | 511 MB | 544 MB |
| float32 file, `--quant 4` (quantize at load) | 438 MB | 97 MB | 462 MB | 495 MB |
| `.embq` 8-bit, checksums verified | 147 MB | 147 MB | 148 MB | 148 MB |
| `.embq` 8-bit, `--verify 0` | 147 MB | 147 MB | 100 MB | 148 MB |
| `.embq` 4-bit, checksums verified | 97 MB | 97 MB | 99 MB | 99 MB |
| `.embq` 4-bit, `--verify 0` | 97 MB | 97 MB | 67 MB | 99 MB |

So quantizing at load time used *more* memory than not quantizing at all (the float file is read through the mapping and the quantized copy
sits beside it), while the quantized file needs about a third (8-bit) or a quarter (4-bit) of the float32 footprint. Perplexity printed
by the runs agrees between quantize-at-load and file (25573.3 and 23256.1 for 8- and 4-bit; these are a random model's, and meaningless as quality).
I did not draw speed conclusions: decode speed in these runs varied from 10.7 to 24 tokens/s for identical code paths between
repeats, so timing on this shared VM is too noisy for two repeats. Raw output: [bench/results/2026-12-30-quantized-files.md](bench/results/2026-12-30-quantized-files.md).

## Integer kernels

By default quantized weights are converted to float inside the dot product and multiplied with float activations. With
`QuantOptions::int_activations` (`--int-act 1` on `ember_eval` and `ember_server`; needs `--quant 8|4`) the activations are
also quantized, per group of 32, to int8 with an absmax scale, and each group's dot product is an exact int32 sum:
`c = sum over groups of (int dot) * weight_scale * activation_scale`. The AVX2 kernel uses `maddubs`/`madd` on 32 values
at a time (see docs/DECISIONS.md for the sign trick and why it cannot overflow). Scalar and AVX2 add the groups in the same
order, so they agree **bit for bit**, and the tests compare both with an exact integer reference.

Cost: the activation rounding adds error on top of the weight error. In the tests a 256-wide row product differs from the
float-activation path by under 1% RMS and a small random model's logits by under 5% of the largest logit; I have **not** measured
perplexity on a trained model with it (PyTorch could not be installed here, so the trained reference models were not built).
Treat the quality cost as unmeasured beyond those tests.

Speed, from `./build/ember_bench --sections kernels,intkernels,quant --rounds 7` on 2026-12-29 (Intel Xeon @ 2.30 GHz cloud VM,
4 vCPUs, one thread, GCC 13.3, full output in [bench/results/2026-12-29-4vcpu-int-kernels.md](bench/results/2026-12-29-4vcpu-int-kernels.md)):

| kernel, cache-resident 1376x512 matrix | float act, AVX2 (GFLOP/s) | int act, AVX2 | ratio |
|---|---|---|---|
| 8-bit, 1 row | 20.24 (19.98 to 20.41) | 27.51 (27.29 to 27.75) | 1.36x |
| 8-bit, 64 rows | 19.89 (17.16 to 20.09) | 32.20 (31.27 to 32.70) | 1.62x |
| 4-bit, 1 row | 14.33 (13.41 to 14.57) | 22.04 (21.80 to 22.22) | 1.54x |
| 4-bit, 64 rows | 14.32 (14.17 to 14.38) | 22.32 (21.81 to 22.42) | 1.56x |

Ranges do not overlap. This also supports the version 1 hypothesis about slow 4-bit: even with the weights in cache, the old
4-bit kernel ran at 0.71x the 8-bit one (14.3 against 20.2 GFLOP/s), so unpacking and converting nibbles is the cost, not memory.
It was inferred from these kernel timings, not from a profiler.

End to end (same run, random model, one thread, ms per token with prompt included, median and range of 7 rounds):
float32 15.13 (14.49 to 16.27), 8-bit 16.42 (13.21 to 19.83), 4-bit 16.69 (12.98 to 21.75), 8-bit + int8 activations 10.32
(9.59 to 18.68), 4-bit + int8 activations 11.25 (8.16 to 16.92). The VM was noisy in this run (float32 took 15.1 ms here), so the ranges overlap and the end-to-end gain is not pinned down; the kernel table above is the firmer result. The version 1 table below is unchanged and still describes the 2026-12-21 run.

## Kernels

`include/ember/kernels.hpp` has the five operations a Llama-style model needs: `matmul_nt` (x times a weight
matrix stored `[out, in]`), `softmax_rows`, `rmsnorm_rows`, `silu` and `swiglu`. Each has a scalar version
(`ember::kernels::scalar`) and an AVX2+FMA version (`ember::kernels::avx2`); the plain names pick one at run
time with `__builtin_cpu_supports`, so one binary runs on any x86-64 and on other CPUs falls back to scalar.
`tests/test_kernels.cpp` checks both versions against a double-precision reference and against each other. AVX2 `exp` is
a Cephes-style polynomial, with relative error under about 2e-6 in the tests (see docs/DECISIONS.md).
No speed figures yet: the benchmark roadmap item will measure them.

## GPT-2

The same `Model` runs GPT-2 (learned positions, LayerNorm, tanh-GELU, biases) when the weight file says `arch` 1
([docs/FORMAT.md](docs/FORMAT.md)); the KV cache, batching, quantization and server work unchanged. `reference/gpt2_convert.py`
turns a Hugging Face `GPT2LMHeadModel` into that file. Two new kernels, `layernorm_rows` and `gelu`, have scalar and AVX2 versions.

Checked, in CI and here: against a double-precision implementation in the tests; and against Hugging Face with a small
**random** GPT-2 (every layer's output and a 12-token greedy continuation), made by

```
python -m reference.gpt2_convert --random-test-model --out build/reference
EMBER_REQUIRE_REFERENCE=1 ./build/ember_tests "*GPT-2*"
```

**Not checked here:** the published 124M weights, because the build environment cannot reach huggingface.co.
To check them yourself (needs `pip install torch transformers` and network access):

```
python -m reference.gpt2_convert --model gpt2 --out build/gpt2
EMBER_GPT2_DIR=build/gpt2 ./build/ember_tests "*published*"
```

The GPT-2 text splitting and vocabulary are described under Tokenizer below.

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

## Continuous batching

`Model::forward_batch` decodes one token for each of several sequences with one matrix multiply per weight, and
`ember::Scheduler` (`include/ember/scheduler.hpp`) uses it to serve many requests at once: every step it decodes all running
requests, lets finished or cancelled ones leave and admits waiting ones (one prefill, or one chunk of it, per step) while keeping total KV cache
memory under a configured budget. It does no I/O; the HTTP server on top of it is the next change. Tests check that batched
output equals running each request alone token for token (greedy and seeded sampling, any batch size), that cancelling frees memory
at once, and that the memory budget is never exceeded. Trade-offs are in docs/DECISIONS.md.

### Chunked prompt processing

With `SchedulerConfig::prefill_chunk = N` (`--prefill-chunk N` on `ember_server`; 0, the default, computes a whole prompt in one step) an
admitted prompt is fed to the model N positions per step, after that step's decode. Running requests are therefore delayed by one chunk per
step instead of by the whole prompt. The partly computed request already holds its reservation and its batch slot, it can be cancelled
at any point, and it enters the prefix index only once complete. Only one prompt is prefilled at a time. Tests check that tokens are identical
for chunk sizes 1, 2, 3, 5, 16 and 100 (prompts up to 15 tokens) with prefix sharing on and off, that running requests produce a token in every step during a chunked prefill, that a
long prompt needs exactly ceil(prompt / chunk) steps, and cancellation in the middle of a prefill, the batch limit, and a tight memory budget with chunking.

Measured (`ember_bench --sections chunking`, 4 vCPU shared VM, 2026-12-30, [bench/results/2026-12-30-chunked-prefill.md](bench/results/2026-12-30-chunked-prefill.md)):
three requests are decoding (the first has 4 tokens) when a 192-token prompt arrives (random 84 MB model, one thread, medians of 7 rounds).
The longest pause in the running requests' token stream falls from 466 ms (whole prompt) to 59 ms (chunk 16), 140 ms (chunk 48) and 267 ms (chunk 96);
the cost is the long prompt's time to first token, 466 ms to 645 ms (chunk 16), 523 ms and 511 ms. Total time for the run did not change measurably
(1104 to 1141 ms against 1120 ms; the ranges overlap). Chunk 16 and 48 also raise the 95th-percentile delay (58 and 128 ms against 14 ms),
because every step during the prefill is slower; chunking trades a rare long stall for many medium ones. Run-to-run spread on this VM was large
(maxima up to 2x the medians), so only the stall figures, which differ by 1.7x to 8x, are claimed. Not measured: other models, several threads, the HTTP path.

### Paged KV cache and shared prefixes

Keys and values live in fixed-size pages (`include/ember/kvpool.hpp`, default 16 positions) taken from a pool as a sequence grows,
instead of one block sized for the longest possible reply. Each `KVCache` is a page table; a page has a reference count.
`KVCache::fork()` shares every page with the original, and a page that more than one cache holds is copied before either
writes to it (copy-on-write). The scheduler keeps a trie of finished prompt prefixes (`include/ember/prefix.hpp`), one node per
full page of prompt tokens. A new request first looks up the longest indexed prefix, takes those pages by reference and
runs only the remaining prompt tokens through the model. At least the last prompt token is always computed, because its logits
start the reply. Pages only the trie holds are dropped, least recently used leaf first, when a newcomer needs room.
The same idea is used by vLLM (PagedAttention, Kwon et al., SOSP 2023) and SGLang (RadixAttention); this is an original small version.

What the tests establish (`tests/test_kvpool.cpp`):
- results are bit for bit the same for page sizes 1, 2, 3, 7 and 16, and the same as before paging within 1e-4 of a one-shot pass;
- a forked cache and its parent diverge correctly, and truncating into a shared page then writing copies it;
- with sharing on or off, greedy and sampled output of 8 random requests with overlapping prompts equals running each alone, for four page sizes and batch sizes;
- the number of reused positions is exact (for example 8 of 9 shared tokens with pages of 4; an identical 8-token prompt reuses only 4);
- a randomized stress run with a 12-page budget and 25 requests never exhausts the pool and never exceeds the budget.

Limits, stated plainly: only whole pages of the *prompt* are shared (generated tokens are not indexed); the prefix must match from
position 0, there is no sharing of a common middle; sharing is per model and per process, and the index is lost on restart. Admission
control promises each running request the pages it may still need, so a request can wait even when shared pages would make it
cheaper than its worst case. The speed benefit has **not been measured** here: the reference models need Python and PyTorch, which this
build environment did not have, so no timing is claimed; the tests count reused positions instead. `/stats` reports
`prompt_tokens`, `prefix_hit_tokens`, `kv_pages_in_use` and `prefix_pages`, and `prefill_chunks`. `SchedulerConfig::page_size` and `prefix_sharing` control it.

## Server

`ember_server MODEL.emb TOKENIZER.bin [--port 8080] [--batch 8] [--kv-mb 64] [--queue 64] [--prefill-chunk 0] [--bits 0|8|4] [--threads N]` serves the
scheduler over HTTP/1.1 (POSIX sockets, tested on Linux only, no dependencies, plain HTTP only: bind to localhost or put a proxy in front, there is no authentication).
One engine thread runs the scheduler; each connection has a thread that forwards its tokens as server-sent events.

```
curl -N -d '{"prompt": "ROMEO:", "max_tokens": 40, "temperature": 0.8, "top_p": 0.9, "seed": 1}' localhost:8080/v1/generate
# data: {"token":32,"text":" "}   ... one line per token ... then   data: {"done":true,"reason":"length"}
curl localhost:8080/stats        # steps, tokens, decode_rows (sum of batch sizes), kv_bytes_in_use, running, waiting, prefix_hit_tokens
curl localhost:8080/health
```

- **Streaming:** chunked `text/event-stream`. Text never splits a UTF-8 character: bytes of an unfinished character are held back until the next token.
- **Cancellation:** a client that disconnects has its request cancelled when the next write fails, and its KV memory is freed.
  A request still waiting in the queue is only noticed when it starts. Finish reasons: `length`, `context_full`, `cancelled`.
- **Limits:** `--kv-mb` bounds total KV cache memory (a request is admitted only if its worst case fits); `--queue` bounds waiting requests (429 beyond it);
  a request that could never fit gets 413; more than 32 open connections get 503; bodies over 64 KB get 413; a request that has not fully arrived within 5 s is dropped (408), and a client that stops reading for 5 s is treated as disconnected;
  `max_tokens` is capped at 1024. Only the fields `prompt`, `max_tokens`, `temperature`, `top_p`, `seed` are accepted; anything else is a 400.
- **Tested** (`tests/test_server.cpp`, real sockets on an ephemeral port): streamed tokens equal `generate()` for the same seed, four concurrent
  requests are batched and each still matches its solo run, disconnect frees memory, queue-full and over-budget statuses, malformed HTTP and JSON,
  slow clients, connection limit, shutdown with streams in flight. The suite passes in release, AddressSanitizer+UBSan and ThreadSanitizer builds.
  I have **not** run the server on the trained reference models (PyTorch could not be installed in this environment), so no end-to-end timing is given; benchmarks are a later roadmap item.

## Threads

`include/ember/threads.hpp` has a small thread pool and one primitive, `parallel_for(n, align, fn)`. The default is one
thread; `ember::set_num_threads(n)` (or `--threads N` on `ember_gen` and `ember_eval`) turns on more. Matrix multiplies
(float, 8-bit and 4-bit) split output rows when there are many, and output columns when there are few (decoding is one row);
attention splits over (head, position) pairs. Normalization, SwiGLU, RoPE and the residual adds stay serial, which limits the speedup.

**Results do not depend on the thread count.** Every output element is still computed by one thread with the same arithmetic
in the same order, and column splits fall on multiples of 8 so the AVX2 4-wide and 8-wide blocks sit where they would in
one piece. `tests/test_threads.cpp` checks the bits of every kernel (scalar and AVX2, float, q8, q4, odd shapes) and of the full model's
logits and greedy output for 2, 4 and 5 threads (kernels: 2, 3, 4, 7) against 1, and the thread-sanitizer CI job runs them.

Workers spin for about 40 microseconds (x86 only) before sleeping: a decode step makes dozens of tiny parallel calls, and in a first version
that slept between them decode got only 1.16 to 1.38 times faster on 2 to 4 threads (a single run: 3.48 ms per token on one thread, 2.99 on four, float weights).

Scaling, measured with `./build/ember_scaling --threads 1,2,3,4 --runs 15` on 2026-12-18 (4 vCPU Intel Xeon @ 2.30 GHz VM, shared
host, Release build, GCC). The model is randomly initialised (speed does not depend on the weight values): dim 512, 6 layers, 8 heads, ffn 1376,
vocab 4096, 128-token prompt then 64 decoded tokens; best of 15 runs. Timings on this shared VM moved by 10 to 20% between repeated runs.

| weights | threads | decode ms/token | decode speedup | prefill ms (128 tokens) | prefill speedup |
|---|---|---|---|---|---|
| float32 | 1 | 3.62 | 1.00 | 271 | 1.00 |
| float32 | 2 | 2.03 | 1.78 | 128 | 2.12 |
| float32 | 4 | 1.18 | 3.06 | 88 | 3.09 |
| 8-bit | 1 | 2.74 | 1.00 | 267 | 1.00 |
| 8-bit | 2 | 1.79 | 1.54 | 136 | 1.96 |
| 8-bit | 4 | 1.09 | 2.51 | 73 | 3.67 |
| 4-bit | 1 | 3.59 | 1.00 | 395 | 1.00 |
| 4-bit | 2 | 1.85 | 1.95 | 194 | 2.04 |
| 4-bit | 4 | 1.06 | 3.40 | 103 | 3.85 |

(3 threads are in the tool output too; they are left out here for space.) On a machine with fewer cores than threads, spinning wastes time; keep `--threads` at or below the core count.

## Generation

- **Tokenizer** (`ember/tokenizer.hpp`): byte-pair encoding after Sennrich et al. (2016), reading the `tokenizer.bin` that
  `reference/bpe.py` writes. Encoding must give exactly the ids the Python code gives; tests compare against a small committed
  tokenizer with expected ids made by `python3 -m reference.make_tok_golden` (`tests/data/`), against a plain
  rescan-after-every-merge encoder on random merge tables, and, when the reference models exist, the PyTorch-side test vectors.
  The same class also reads `EMBTOK02`, GPT-2's byte-level BPE (arbitrary token ids from `vocab.json`, GPT-2's pre-tokenizer regex
  written by hand over UTF-8 with generated Unicode letter/number tables; converter: `python -m reference.gpt2_tokenizer vocab.json merges.txt out.bin`).
  It is tested against Hugging Face's `GPT2Tokenizer` and the `regex` module on a small GPT-2-style tokenizer trained locally
  (`tests/data/gpt2_tok_golden.emb`); the published GPT-2 files could not be downloaded in the environment where this was written,
  so they have not been checked. See `docs/FORMAT.md` and `docs/DECISIONS.md` for the limits (Unicode 15.1 tables, special tokens, invalid UTF-8).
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

## Quantization

`Model::load(path, {bits, group})` can hold the seven big per-layer matrices (wq wk wv wo w_gate w_up w_down) in 8 or 4
bits. Each row is cut into groups of 32 weights; a group keeps one float scale `max|w| / qmax` and integers
`round(w / scale)` (qmax 127 or 7), written from the description of group-wise absmax quantization in Dettmers &
Zettlemoyer, "The case for 4-bit precision" (2022). Activations stay float (weight-only), so the matmul kernels
(`matmul_nt_q8`, `matmul_nt_q4`, scalar and AVX2) turn integers into floats in registers and scale once per group.
The embedding table (which is also the output projection) and the norm weights stay float32.
Quantizing can happen at load time from the float file (`--quant 8|4`), or once, into a quantized file that is memory-mapped and used in place (next section).

Tests (`tests/test_quant.cpp`): error per weight at most half a step, exact all-zero and extreme groups, bad arguments
rejected, the kernels equal a float matmul on the dequantized weights (scalar and AVX2, including group sizes that are not a multiple of 8), model logits
stay close to float32, and cached decoding still equals uncached decoding for quantized models.

`ember_eval` measures one setting: bytes of weights read per token, perplexity on the held-out last 5% of the training
text (windows of 64 tokens, 28 439 predictions), and greedy decoding speed (best of `--runs` runs, one thread).

```
cmake --build build --target ember_eval
for q in 0 8 4; do ./build/ember_eval build/reference/small.emb build/reference/tokenizer.bin build/data/input.txt --quant $q --runs 30 --decode 100; done
```

Measured 2026-12-18, 4 vCPU Intel Xeon @ 2.30 GHz cloud VM with AVX2, RelWithDebInfo build, models from `reference.build` run the same day.
Memory and perplexity are deterministic; decode speed is not (see below), so it is given as the range of three interleaved rounds, each the best of 30 runs of 100 tokens:

| model | weights | weight bytes | perplexity | decode speed, tokens/s (3 rounds) |
|---|---|---|---|---|
| small | float32 | 11.02 MB | 19.84 | 1593 to 2753 |
| small | 8-bit, group 32 | 3.39 MB (0.31x) | 19.84 | 1614 to 2635 |
| small | 4-bit, group 32 | 2.06 MB (0.19x) | 20.11 | 2014 to 2117 |
| tiny | float32 | 0.56 MB | 21.84 | one run: 69 063 |
| tiny | 8-bit, group 32 | 0.25 MB | 21.86 | one run: 29 275 |
| tiny | 4-bit, group 32 | 0.20 MB | 22.75 | one run: 37 584 |

Group size for small at 4 bits: 16 gives perplexity 19.99 (2.39 MB), 64 gives 20.30 (1.90 MB), 32 gives 20.11 (2.06 MB).

What to read from this: 8-bit costs nothing measurable in perplexity (19.838 against 19.839); 4-bit costs about 1.4% on the small model
and 4% on the tiny one; memory falls to 0.31x and 0.19x for the small model (less for tiny, whose embedding table stays float).
**Speed: no reliable difference was found.** On this shared VM the same configuration varies by more than 50% between
rounds, so these runs cannot tell the three apart for the small model. The single tiny-model runs favour float32 (about 2x),
which would fit quantized decoding spending extra instructions converting integers when the weights are already cache-resident,
but that is a hypothesis from one run each. A trustworthy speed comparison needs a quiet machine, pinned cores and a larger
model; the benchmark roadmap item will revisit it. "Weight bytes" counts what is read per token; the process also still maps the float file, whose pages are only touched while loading.

## Speculative decoding

`ember::generate_speculative(target, draft, prompt, max_new, k, &stats)` (`include/ember/speculative.hpp`): a small draft model
guesses `k` tokens one at a time, the target model processes `[last token, guesses...]` in one forward pass, and the longest prefix of
guesses that equals the target's own greedy choice is kept, plus one more token from the target (its correction, or a bonus if all guesses were right).
Every round therefore emits at least one token. Both KV caches are cut back to the accepted length after each round.
Sampling (temperature and top-p) is the next section.

**Greedy output is identical to plain decoding.** `tests/test_speculative.cpp` compares the tokens with `generate()` for four drafts (an unrelated random model,
the target itself, a 4-bit copy of the target, a smaller model), prompts of several lengths and k from 0 to 20, and checks the stopping rules (`max_new`, callback, full context,
a draft with a shorter context). The check is exact equality, which also depends on the kernels giving the same logits whether one position or
several are processed together; the tests show it holds here, but it is a property of this implementation's kernels, not of the algorithm.

Measured with `./build/ember_spec build/reference/small.emb build/reference/tiny.emb build/reference/tokenizer.bin --k 1,2,4,8 --n 128 --runs 7`
on 2026-12-18 (4 vCPU Intel Xeon @ 2.30 GHz shared cloud VM, RelWithDebInfo, one thread, small model as target, tiny model as draft, 4 short Shakespeare prompts,
128 new tokens, best of 7 interleaved runs; all outputs identical to plain decoding):

| k | acceptance | tokens per round | speedup (range over 4 prompts) |
|---|---|---|---|
| 1 | 0.55 | 1.55 | 0.99 to 1.01 |
| 2 | 0.47 | 1.93 | 0.87 to 0.99 |
| 4 | 0.31 | 2.22 | 0.68 to 0.80 |
| 8 | 0.18 | 2.42 | 0.44 to 0.58 |

**Result: no speedup; it is slower, and more so for larger k.** Acceptance is about 0.5 at k=1 and falls as k grows. The tiny draft was trained for 1200 steps on the same text but is a different
size of model, so it agrees with the small model only about half the time. And on this CPU, with one thread, decoding the small model is limited by arithmetic more than by memory reads: verifying
k+1 positions costs close to k+1 single steps, whereas speculative decoding pays off when a single step is dominated by reading weights, which verification then shares.
So the technique's premise (a pass over several positions costs little more than a pass over one) does not hold for this model on this machine. A larger target, a better-matched draft, or a memory-bound
setting could change that; none was measured. Timing on this VM varies by 10 to 20% between runs.

### Speculative sampling

`ember::generate_speculative_sampled(target, draft, prompt, max_new, k, cfg, &stats)` handles temperature and top-p with the rejection rule of
Leviathan et al. and Chen et al. The draft draws each guess `d` from its own distribution `q`; the target's distribution at that place is `p` (both
come from `Sampler::distribution` with the same config). The guess is kept with probability `min(1, p(d)/q(d))`; at the first rejection a replacement
is drawn from `max(0, p - q)` normalised and the round ends; if all guesses are kept, a bonus token is drawn from the target's last row. The rule itself
is `speculative_verify(p, q, guesses, rng)`, a function of plain probability vectors so it can be tested without a model. The result is a sample from
the target's distribution, not the same tokens that `generate()` gives for the same seed (the random numbers are consumed differently). With
temperature 0 the distributions are one-hot and the output equals greedy decoding (tested).

Tests (`tests/test_speculative_sampling.cpp`, fixed seeds, so they are deterministic):
- `speculative_verify` is run 200,000 times for seven (p, q) pairs (overlapping, equal, disjoint supports, zeros in p as a top-p nucleus gives, zeros in q, a much sharper draft, a one-hot target) and the emitted token is compared with `p` by a chi-square test (cells with expected count under 5 pooled, threshold df + 6 sqrt(2 df) + 20, i.e. a false alarm far below 1e-6 for random seeds; the seeds are fixed). Tokens with `p = 0` must never appear.
- Two plausible mistakes (keeping every guess; redrawing from `p` instead of the residual on rejection) fail the same chi-square statistic on one example, so the statistic can tell such errors apart. The other tests were not run against wrong rules.
- With distributions that depend on the previous guess, for rounds in which the first guess was kept, the second emitted token is compared with `p(. | first token)` for each first token (400,000 rounds); the token after a replacement is not covered by this test.
- With real (random-weight) models, the joint distribution of the first three tokens over 30,000 seeds is compared with the exact joint computed from plain forward passes, for T=1 with k=3, T=0.7 with top-p 0.9 with k=2, and T=1.5 with k=1 (each run asks for k+2 tokens, so the round has k guesses), with an unrelated draft; each run checks that guesses were both accepted and rejected.

These show the output distribution is unchanged to the statistical power of those sample sizes; they cannot prove exactness (a test cannot distinguish a probability off by less than about 1%). The identity behind them is `P(emit x) = q(x) min(1, p(x)/q(x)) + P(reject) * residual(x) = p(x)`.
No speed figure is given for sampling: the greedy measurement above already shows no speedup on this CPU, and the sampled rule only changes acceptance rates, which I have not measured on a trained model.

## Benchmarks

One command measures each technique and writes a Markdown report with the command, date, CPU, compiler and build type at the top:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/ember_bench --out bench/results/my-run.md          # about 5 minutes on 4 vCPUs; --sections kvcache,quant,... runs some; --rounds N sets repeats
```

Sections: scalar against AVX2 matmul (GFLOP/s), chunked prefill under mixed load (`chunking`, see above), cached against uncached decoding, 8-bit and 4-bit weights, thread scaling, speculative decoding
(three drafts, three values of k), and continuous batching against one request after another. Configurations are interleaved within each
round (A B C, A B C, ...) so that drift on a shared machine hits all of them, and every figure is the median of the rounds with the min to max range beside it.
**Every section also checks correctness and the command exits with status 1 if a check fails:** AVX2 and scalar results agree, cached and uncached tokens are identical,
tokens are identical for every thread count, speculative output equals plain greedy output, and the scheduler's output for each request equals running it alone.
`tests/test_bench.cpp` runs every section on a tiny model in the normal test suite.

The model is randomly initialised (speed does not depend on weight values), so the speed figures are valid, but **acceptance rates and quantization quality are not measured here**:
a random model has no structure for a draft to learn and its logits are near-ties. Those come from the trained reference models (`ember_spec`, `ember_eval`, sections above).
The full output of the run quoted below is committed as [bench/results/2026-12-21-4vcpu.md](bench/results/2026-12-21-4vcpu.md).

Run on 2026-12-21 with `./build/ember_bench --rounds 7` (one unrecorded warm-up round first; the first thread count must be 1) (Intel Xeon @ 2.10 GHz cloud VM, 4 vCPUs, shared host, GCC 13.3, Release build; model dim 512, 6 layers, 8 heads, ffn 1376, vocab 4096, 84 MB of float32 weights):

| technique | result | what to take from it |
|---|---|---|
| AVX2 kernels | matmul 5.3x (1 row) and 4.8x (64 rows) faster than scalar: 15.7 against 3.0 GFLOP/s | ranges do not overlap. One cache-resident matrix, so this is arithmetic throughput, not memory traffic |
| KV cache | 10.3x (16-token prompt) and 16.4x (64-token prompt) faster per generated token, prompt processing included in both | the gain grows with length, as expected: uncached cost grows with the whole sequence |
| 8-bit weights | 0.35x the bytes; time per token (prompt included) 1.16x faster, but the ranges overlap (8.0 to 9.9 against 8.7 to 11.7 ms) | memory win; **speed difference not distinguishable from noise** |
| 4-bit weights | 0.24x the bytes; time per token (prompt included) **0.73x**, i.e. slower, ranges do not overlap | a hypothesis, not measured: converting 4-bit integers costs more than the saved memory traffic on this CPU with a model this small |
| 4 threads | decode 3.58x, prefill 3.19x over one thread (2 threads: 2.47x and 2.08x) | decode alone, without the prompt. The single-thread decode range is wide (4.1 to 7.7 ms), and the 2-thread decode speedup above 2x is noise; the earlier scaling table in this README (a different workload, best of 15) measured 3.06x |
| speculative decoding | **slower in every configuration: 0.30x to 0.61x** | on random weights acceptance is 0 to 0.2, so the draft only adds cost; this section only shows the overhead. The trained-model result in the speculative section above is also a slowdown |
| continuous batching | 1.09x (max batch 4) and 1.14x (max batch 8) throughput over serving requests one after another, **ranges overlap** (sequential 152 to 196 tokens/s, batch 8 192 to 225) | a small gain at best here, not proven by this run; an earlier run of the same command (before a warm-up round was added) gave 1.28x and 1.40x. Batching should help more as weight reads dominate, which a 84 MB model on this CPU only partly does |

The quantization and speculative rows are unfavourable on this machine and are reported as measured. Timing on this VM moved by 10 to 20% between repeated runs earlier in the project, so treat differences under that as unproven.
Not measured: any larger model, memory-bound regimes, other CPUs, the HTTP server end to end.

## Structured output

`generate_structured` makes every finished reply valid JSON for a schema, by setting the logits of every token that would break the
schema to -infinity before the sampler runs. Nothing is retried or repaired afterwards.

```
./build/ember_json tokenizer.bin schema.json --model model.emb --prompt "Reply:" --n 200 --temp 0.8 --seed 1
```

How it works (code in `src/structured.cpp`, header `include/ember/structured.hpp`):

1. The schema is compiled to an NFA over **bytes** (Thompson construction), then to a DFA built lazily by the subset construction,
   so only states that the walk over the tokens reaches are built (more than the states of the sampled reply). Working on bytes means a token that ends in the middle of a
   UTF-8 character or an escape needs no special case.
2. A trie of every token's bytes is walked together with the DFA. A branch is dropped as soon as the DFA has no transition, so the
   cost follows the tokens that fit, not the vocabulary size. The list of allowed tokens for a DFA state is cached.
   The idea follows Willard and Louf, "Efficient Guided Generation for Large Language Models" (2023); the code is written here.
3. **A token budget that guarantees completion.** The NFA also gives, for each state, the fewest bytes still needed to finish
   (a 0-1 breadth-first search backwards from the accepting state). A token is allowed only if the reply can still be finished in the tokens
   that remain, assuming one byte per token, which is always possible when the vocabulary has all 256 single-byte tokens (the
   masker checks this; otherwise the guarantee is not claimed). So with `max_new` at least the shortest valid reply,
   every reply is complete, never cut off in the middle of a string. If even the shortest reply does not fit, the call throws.

Supported schema keywords: `type` (object, array, string, integer, number, boolean, null), `properties`, `required`,
`additionalProperties: false`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`, `anyOf`, and the notes
`title`, `description`, `$schema`. Everything else (`pattern`, `$ref`, `oneOf`, `minimum`, ...) is rejected with an error rather than ignored.
Limits to know about: replies are compact JSON (no spaces); properties come in the order the schema lists them and only those; integers and
numbers have no range or digit limit (a model can write 100 digits, as the example below shows); a grammar over 200000 NFA states is refused, which also happens to deeply nested objects with many properties (a property is compiled twice, once with and once without a leading comma); the cache of allowed tokens has no size limit, so a long bounded string (hundreds of characters) with a large vocabulary can use gigabytes; a token over 4096 bytes is refused.
Strings accept any valid UTF-8 and every escape, with surrogates only in valid pairs.

Tests (`tests/test_structured.cpp`): a strict JSON parser; hand-picked accept and reject cases per keyword; 15 schemas, each with 150
random valid values and 900 one-byte damages (deleted, inserted, replaced, truncated) judged by an independent checker written
without the grammar; the allowed-token list against a brute-force walk of every token; replies from random models at several
temperatures and budgets down to the exact shortest length, all required to be valid; greedy output equal to the best allowed token
recomputed without the cache. Breaking the budget rule or the surrogate rule makes tests fail (checked by hand).

Cost per token, measured with `ember_json tokenizer.bin schema.json --n 200 --runs 3 --seed 1` on 2026-12-31 (4 vCPU Intel Xeon @ 2.30 GHz
cloud VM, one thread). The model is **randomly initialised** (d=512, 6 layers, 8 heads, ffn 1376): speed does not depend on the weights, but the
text is only random valid JSON and says nothing about quality. The tokenizer has 4256 tokens (256 bytes + 4000 merges trained on this
repository's documents), the schema is an object with six properties (a nested object, an array, strings up to 30 characters). "mask" is the time
to build the allowed list and the masked logits, including building new DFA states; it excludes sampling and the model.

| | mask, ms per token | model, ms per token | trie nodes visited |
|---|---|---|---|
| cache on, run 1 (empty cache) | 0.038 | 4.14 | 83 013 (56 state lists built) |
| cache on, runs 2 and 3 | 0.003 | 4.04, 4.17 | 0 |
| cache off, runs 1 to 3 | 0.043, 0.030, 0.026 | 4.48, 4.10, 3.84 | 137 487 each |

So the constraint costs under 1% of a decode step here, even with no cache. This says nothing about a 50 000-token vocabulary, where the
walk visits more nodes (the cost grows with the number of tokens that fit, which is large inside a string), or about a real model, where
the model step is slower. The example reply contains integers of 100 digits because the random model has no preference and nothing in
the schema limits them: valid, as the schema says, not sensible.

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
