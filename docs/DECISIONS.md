# Decisions

Short notes on choices that were not obvious, with the trade-off.

## Tensor: float32 only, rank at most 4, row-major, 64-byte aligned
Transformer inference needs vectors, matrices and a batch dimension, so four dimensions are enough and
let the shape live in a fixed array with no allocation. Alignment to a cache line lets AVX2 kernels use
aligned loads and keeps rows from straddling lines. Quantized weights (8-bit, 4-bit) will get their own
types later instead of making Tensor generic; that keeps the hot float path simple.

## Owning and non-owning in one class
Weights will be memory-mapped, so a Tensor must be able to point at memory it does not own. Owning
tensors hold a `shared_ptr` so `reshaped()` copies stay valid after the original is gone. The cost is an
atomic reference count when a Tensor is copied; kernels take raw pointers, so it is off the hot path.

## Catch2 through CMake FetchContent
Tests download Catch2 v3.5.2 at configure time. This needs network access on the first build and keeps
the repository free of vendored third-party code.

## Sanitizers as a CMake option
`-DEMBER_SANITIZE=address` turns on AddressSanitizer plus UBSan (with `-fno-sanitize-recover`, so any
undefined behaviour fails the test); `thread` turns on ThreadSanitizer. CI runs release, address and thread.

## Reference models: Llama-style architecture, own container format
RMSNorm, rotary embeddings, SwiGLU and no biases are what most current open models use, and each maps to a
small kernel (the roadmap's matrix multiply, softmax, normalization and activation). GPT-2 (learned positions,
LayerNorm, GELU, biases) is a Later item and will need a few extra kernels.

The weights use a small custom container (docs/FORMAT.md) instead of safetensors or NumPy `.npz`: parsing
JSON or zip in C++ without libraries is more code than the whole container loader, and one format serves
weights, per-layer references and tokenizer test vectors. Cost: no existing tools open these files.

The tokenizer is trained from scratch (Sennrich et al. 2016 BPE on bytes). The piece-splitting rule is a
hand-written ASCII rule instead of GPT-2's regular expression, so the C++ version needs no regex library.
Training is slow in pure Python (a few seconds) but only runs once.

Correctness of the export is checked two ways: a NumPy forward pass written from the file alone must match the
PyTorch activations (tests_py), and later the C++ engine must match the same activations. If both agree, the
file format, not just the code, is right.

Weights are not committed (11 MB for small). C++ tests that need them will run after `reference.build`, or
use a tiny random model generated in the test itself.

## Greedy reference generation stays inside the context window
`greedy_ids` is prompt plus 48 tokens, well under max_seq 128, so the reference never slides its window; a
KV-cache implementation must match it exactly.

## Kernels: raw pointers, row-major `[out, in]` weights, two implementations behind a runtime switch
Kernels take `float*` and sizes rather than `Tensor`, so the hot loops have no shape checks or reference counts and
can be called on memory-mapped weights directly. `matmul_nt` computes `x @ W^T` because the weight file stores
`[out, in]`: each output is a dot product of two contiguous rows, which vectorizes without a transpose. The AVX2
version processes four weight rows per pass so each load of `x` is used four times.

AVX2 code lives in one file whose functions carry `__attribute__((target("avx2,fma")))` instead of compiling the file with
`-mavx2`. With the flag, the compiler may emit AVX2 instructions in shared inline functions (for example `std::max`) that the
linker could then pick for scalar callers, crashing on CPUs without AVX2. The attribute keeps AVX2 confined to the
functions that are only called after `__builtin_cpu_supports`.

`exp` for AVX2 is written by hand (Cephes `expf` polynomial; range reduce by ln 2, degree 5, scale by building 2^n in the
exponent bits) so softmax and SiLU stay vectorized without a math library. Trade-off: it is accurate to about 1e-7
relative error, not correctly rounded, and the scalar version uses `std::exp`, so the two agree to tolerance, not bit for
bit. Inputs below about -87 flush to 0 in the AVX2 `exp` (scalar returns denormals), and `silu` is exactly 0 below -88; `silu(-inf)` is
not supported (scalar gives NaN, AVX2 gives 0). A NaN input propagates to NaN in both. Later stages (speculative decoding, cached vs uncached) compare outputs from the *same* implementation, so this
difference never matters there.

Softmax semantics: `-infinity` entries get probability exactly 0 (causal masking relies on it); a row that is entirely
`-infinity` returns NaN in both versions so a masking bug is loud instead of silently uniform.

## Container reader: mmap, parse the header only, validate everything against the file size
`Container` maps the file read-only and keeps tensors as pointers into the mapping, so loading a model costs a header parse
and no copy. Every length, count and offset is checked before use and overflow is checked when multiplying dimensions, because
a weights file is untrusted input. Tests cut a valid file at every length and flip random bytes (the test is meant to run under
AddressSanitizer). `Tensor::view` needs a non-const pointer, so the reader `const_cast`s; the mapping is read-only, so a
stray write would fault instead of corrupting a file. Trade-off: no endianness handling (little-endian only) and the mapping is
`MAP_PRIVATE`, so truncating the file while it is mapped can still kill the process with SIGBUS.

## Forward pass: recompute everything, attention per query row
`forward` has no KV cache yet. Attention builds head-major copies of K and V, then for each (head, query) runs one
`matmul_nt` over the causal prefix and a softmax over exactly `t + 1` entries, so no mask value is ever needed.
That is slower than a batched, tiled attention and does redundant work for generation; it is the simplest thing that can
be checked against PyTorch, and the KV cache and benchmarks items replace the parts that matter. The model is tested
against its own independent double-precision implementation and the PyTorch reference, so a later optimization has
two oracles.

## Generation: one forward implementation, cache optional
`forward(ids)` is `forward(ids, fresh_cache)`: there is a single attention code path that reads keys and values from a
`KVCache`. The alternative (keeping the old uncached function as a second implementation to compare against) would have
tested two copies of the same idea against each other; instead the independent oracles are the double-precision
re-implementation in `tests/test_model.cpp` and the PyTorch activations, and the cache tests check that every way of splitting a
sequence agrees with the one-shot call. Trade-off: a single prefill allocates a cache the size of the sequence, and a cache
allocates `max_seq` positions for every layer up front (zeroed), which is simple and cannot fail mid-generation but wastes
memory for short generations. Paged caches are on the Later list. Float results differ from the one-shot call only by
accumulation order (tolerance 1e-4 relative in tests), so cached and uncached greedy output is compared exactly on token ids, not on logits bits.

## Generation: tokenizer encode with a heap
Applying "lowest rank pair, leftmost first" by rescanning the piece after each merge is quadratic in the piece length, and a
piece can be as long as the input (a megabyte of letters is one piece). The encoder keeps candidate pairs in a min-heap keyed by
(rank, position) in a linked list, and skips entries that no longer match when popped. It is checked against the plain rescan
on random merge tables. Merges never cross pieces, as in `reference/bpe.py`; this is a simplified GPT-2 style split, not
GPT-2's exact regex, so GPT-2 vocabularies need their own pre-tokenizer when they are added.

## Generation: own sampler randomness
`std::uniform_real_distribution` and friends are implementation-defined, so the same seed gives different text with libstdc++
and libc++. Sampling uses SplitMix64 and builds a double from 53 random bits. Top-p keeps the smallest prefix of tokens (sorted by
probability, lowest id first on ties) whose total reaches p, including the token that crosses it, then renormalizes.
Temperature 0 is greedy and ignores top-p and the seed.

## Quantization: weight-only, groups of 32, symmetric, done at load time
Decoding one token reads every weight once, so it is limited by memory bandwidth and shrinking the weights is where the
gain is. Activations stay float: quantizing them too needs an integer dot product with a second scale and gives a little
more speed, but costs accuracy and code, and the kernels stay easy to check against a float matmul on dequantized weights.
Symmetric absmax per group of 32 (no zero point) means one float per group and a simple kernel; asymmetric would only help groups whose weights are far from zero-centered; I did not measure whether
that matters here. Smaller groups are more accurate but store more scales: at 4 bits the README measures
perplexity 19.99, 20.11 and 20.30 for groups 16, 32 and 64, at 2.39, 2.06 and 1.90 MB. Four-bit values are clamped to [-7, 7], giving up one of 16 levels so zero and the
range are symmetric. The embedding/output matrix stays float32: it is a lookup on the way in and the last, most error-sensitive
matmul on the way out, and it is 0.39 MB of the small model's 2.06 MB at 4 bits. Quantizing at load time avoids a second file format and
lets one weights file serve all three modes, at the price of a slower load and no memory saving for the mapped file itself.
The AVX2 kernels share the scalar kernels' per-group structure but sum in a different order, so tests compare them with a tolerance, not exactly.

## Threads: a spinning pool that splits work without changing arithmetic
Parallelism is a fixed pool plus `parallel_for` over aligned contiguous chunks, not OpenMP or a task graph: the repository has no
dependency beyond the standard library, and the semantics are small enough to test completely (coverage, exceptions, nesting,
concurrent callers). The rule that matters is that a thread owns whole output elements. No reduction is ever split across threads, so
the floating-point sum order is the one the single-thread kernel uses and results are bit-identical for any thread count; the tests
assert equality of bits, not a tolerance, which also makes any later race show up as a plain test failure. The cost is that the
dimension split must be a multiple of the kernel's blocking (8 columns), and that small matrices (under 65536 multiply-adds) run inline.
Splitting the reduction dimension would parallelise small-`n` matmuls better but would make results depend on the thread count.
Workers spin about 4000 `pause` instructions before blocking. Measured on this 4 vCPU VM, sleeping on a condition variable between
the ~50 tiny calls of a decode step made 4 threads only 1.07 to 1.24 times faster for decode (single run); spinning brought that to 2.5 to 3.4 times (best of 15). The price is burned CPU while a
caller is busy elsewhere (about 40 microseconds per wake-up here; spinning is disabled off x86) and bad behaviour when threads outnumber cores. Nested
`parallel_for` calls and calls from several threads are safe: the first runs inline, the second takes turns, so a future server must give each
worker its own pool if it wants concurrent requests to run in parallel.

## Speculative decoding: greedy first, exact comparison

The greedy rule accepts a guess if it equals the target's argmax. Speculative sampling is described in the next section.
Equality with plain greedy is tested bit for bit rather than within a tolerance; a tolerance could hide the argmax flipping on near ties. The measured result on the small/tiny pair was a slowdown (see README), and that is reported rather than hidden. Caches hold every token except the last emitted one, so a round can always feed `[last, guesses]` to the target.

## Speculative sampling: one rule over probability vectors, tested by simulation

The accept/reject decision is `speculative_verify`, a pure function of the target rows `p`, the draft rows `q`, the guesses and a random stream, so the claim "the output distribution is unchanged" can be tested with synthetic distributions and hundreds of thousands of rounds, not only with the few models and prompts that fit in a test. A second test repeats it end to end on small models against the exact joint probability. Temperature and top-p are applied to both models by the same `Sampler::distribution`, so the rule works on the distributions actually sampled from; a token outside the target's nucleus has `p = 0` and is always rejected. Trade-offs: (1) with a sampler the output cannot equal `generate()` for the same seed, because draft guesses, acceptance draws and residual draws consume one stream in a different order; equality is only checked for temperature 0; (2) statistical tests cannot prove exactness, so the chi-square statistic is checked against two wrong rules (one example) and the algebraic identity is in the header; (3) distributions are materialised as `vector<double>` over the whole vocabulary per position, which costs O(vocab) per guess, fine for these vocabularies, and would be the first thing to optimise for a 50k vocabulary (sparse nucleus). `Sampler::draw` scales its uniform by the weight total, so a residual need not be normalised.

## Continuous batching: one batched decode step, strict first-come-first-served admission

`Model::forward_batch` takes one token from each of several independent sequences and runs the projections, feed-forward and output layer as one matrix multiply with one row per sequence, so each weight is read once per step instead of once per sequence. Decoding is memory-bound, so that is where batching pays. Attention stays per sequence (each has its own cache and length). It is a second function rather than a generalisation of `forward` so the layer-by-layer reference-checked path is untouched; the test `forward_batch rows equal single-sequence forward` ties the two together, and the scheduler test requires batched token streams to equal `generate()` token for token, including sampled ones (each request has its own seeded sampler).
The scheduler (`include/ember/scheduler.hpp`) has no threads and no I/O: `step()` decodes every running sequence, then admits at most one waiting request (prefill). Limiting prefill to one per step bounds how long a step can stall running decodes, at the cost of slower start for a burst of arrivals. Admission is strictly first come first served: if the oldest waiting request does not fit the KV memory budget, nothing behind it jumps ahead. That can leave memory idle while a big request waits, but a big request can never be starved by a stream of small ones. Memory is reserved up front for the request's full worst case (`prompt + max_new - 1` positions, capped at `max_seq`), so a running request can never run out of cache midway and the budget is a hard bound, not an estimate; the price is that requests which stop early reserved more than they used (a paged cache, listed under Later, removes that). A request larger than the whole budget is rejected at submit; a full queue rejects with `QueueFull` so a server can answer 429 instead of growing without limit.

## Server: a thread per connection, one engine thread, no HTTP library

The scheduler is single-threaded by design, so the server gives it exactly one owner (the engine thread, which holds a mutex while a step runs; `submit` and `cancel` wait for at most one step). Connection threads only parse, submit, then block on their own event queue, so a slow client can never slow the engine: the engine pushes into an in-memory queue and moves on. Threads per connection are bounded (`max_connections`), which is the simple honest limit for a CPU-bound engine whose useful concurrency is its batch size anyway; an event loop would only matter for thousands of idle connections. The HTTP/1.1 parser is deliberately minimal and strict (one request per connection, `Content-Length` bodies only, no pipelining, header and body size limits, per-read timeout) because every feature accepted is attack surface in a public repository; the JSON reader accepts one flat object and rejects unknown fields and duplicate keys rather than guessing. Disconnects are detected by failed writes (`MSG_NOSIGNAL`), so a client that goes silent while its request is still queued keeps its queue slot until it starts; polling the socket for hangups would fix that and is not done. Generation threads: the engine's thread pool (`--threads`) is used by one caller only, which respects the rule in the Threads note above.
`step_delay_ms` exists only so tests (and demos) can make generation slow enough to fill the queue deterministically.

## Benchmarks: interleaved rounds, medians with ranges, and correctness gates

`ember_bench` runs on random weights so it needs no download or training and can run anywhere, including in the unit tests (on a tiny model). The price is that it cannot say anything about acceptance rates or quality; the README says which numbers come from where.
Timing on a shared VM drifts, so configurations alternate within each round instead of running one after another, and results are medians with min to max, not the best run (earlier tools in this repository report best-of-N, which flatters; the new tool does not). Every section asserts the property that makes its technique legitimate (identical tokens, agreeing kernels), and a failure turns the exit status to 1, so a speed figure cannot be printed for a build whose outputs disagree in the cases checked (the quantization section only checks that bytes shrink: agreement with float32 is reported but not gated, since random models give near-ties). The speculative draft models are made from the same random weights (first layers of the target, a 4-bit copy, an unrelated model); none gives a useful acceptance rate, which is recorded rather than hidden.

## GPT-2 tokenizer: hand-written splitter, generated Unicode tables, no special-token parsing

GPT-2's pre-tokenizer is a regex with `\p{L}`, `\p{N}` and a lookahead. The repository has no regex or Unicode dependency, so the splitter is written by hand over decoded UTF-8 code points (`gpt2_split`); the one tricky alternative, `\s+(?!\S)`, is "take the whitespace run, minus its last character if anything non-space follows and the run is longer than one". It is checked against the `regex` module's pattern on about 1300 generated strings (contractions, whitespace runs, Arabic-Indic digits, CJK, combining marks, emoji, NBSP, U+3000, empty and trailing-whitespace cases), and against Hugging Face on a locally trained GPT-2-style tokenizer.
The letter and number classes are sorted range tables in `src/unicode_tables.inc`, generated from Python's `unicodedata` (Unicode 15.1) and looked up by binary search; whitespace is the fixed White_Space list. The pytest compares them with `regex`'s `\p{L}`, `\p{N}` and `\s` for all 1.1 million code points. They disagree only where the `regex` module (a newer Unicode version) classes code points as letters or numbers that `unicodedata` 15.1 leaves unassigned (21446 letters and 416 numbers in the environment used); all of those are "other" here. Text using characters added after Unicode 15.1 can therefore split differently from a newer tokenizer implementation. Regenerating the tables with a newer Python fixes this without code changes.
Invalid UTF-8 has no defined behaviour in the regex implementations (they work on valid strings), so each offending byte is a one-byte code point of class "other"; every input still encodes and decodes back to the same bytes, which is the property the tests require.
`<|endoftext|>` is not parsed out of the text: `encode()` is a pure function of bytes, so untrusted text can never inject a control token. A caller that wants the special id appends it itself (`special_id()`). Hugging Face's tokenizers parse it by default, so strings containing that literal differ by design; the golden strings avoid it.
The format stores each merge's result id explicitly and the loader checks that its bytes are left + right, because GPT-2's merges can create the same token two ways and the ids are not `256 + rank`. The published GPT-2 `vocab.json`/`merges.txt` could not be downloaded where this was written, so equality with them is argued from the tests on a small locally trained tokenizer, not measured.

## GPT-2: one forward pass, two architectures
GPT-2 differs from the Llama-style model in four places (learned positions instead of rotary, LayerNorm with a shift
instead of RMSNorm, GELU MLP instead of SwiGLU, biases). Instead of a second model class, `Model` reads an `arch`
metadata value and the shared code branches in three small helpers (`norm`, `project` = matmul plus optional bias,
`feed_forward`) and at the embedding and rotary steps. The KV cache, batching, quantization, speculative decoding
and server then work for GPT-2 with no change. Trade-off: a few `if (gpt2)` branches in the hot path instead of
duplicated 300-line functions; the branches are per layer, not per element, so their cost is negligible.
Biases are kept in float32 even when the weight matrices are quantized (they are tiny and added after the matmul).

The converter refuses configurations the engine does not implement (a different activation, per-layer attention
scaling, upcast attention) rather than loading them and silently computing something else.

GELU's tanh is written as `1 - 2 / (e^(2u) + 1)` in the AVX2 kernel so it reuses the vectorized `exp`; `exp` is
clamped, so large `|u|` saturates to exactly +-1 instead of producing inf/inf. LayerNorm computes the variance in two
passes (mean first): the one-pass `E[x^2] - mean^2` form loses digits when the mean is large relative to the spread.

How it is checked: (1) a double-precision implementation written in the test from the formulas, layer by layer;
(2) Hugging Face `GPT2LMHeadModel` with small random weights (biases and LayerNorm shifts randomized so none can be
ignored), every layer's activation and a greedy continuation, in CI; (3) a NumPy forward pass over the exported file
alone. The published 124M weights could not be downloaded from the build environment, so that check is left to the
owner (command in README); nothing here claims it was run.

## Integer kernels (activations quantized to int8)

Group size and scales: activations use the weights' group (32 by default) and absmax rule, scale = max|x|/127, so a single
outlier only costs resolution inside its own group. Values are clamped to [-127, 127] (never -128) so |x| fits in 7 bits.
This is the layout of llama.cpp's Q8_0 activations, written from that description.

AVX2 has no signed x signed byte multiply: `maddubs` takes one unsigned and one signed operand. The kernel uses |w| as the
unsigned operand and `sign(a, w)` as the signed one; |w| * (a * sgn w) = w * a (and a zero weight zeroes the product). `maddubs`
adds adjacent pairs into int16 with saturation, so correctness depends on the bound 2 * 127 * 127 = 32258 < 32767, which holds
only because -128 is never produced. A test uses +-127 everywhere to check there is no saturation. 4-bit weights are unpacked
to signed bytes (nibble - 8) and then take the same path, so the only 4-bit-specific code is the unpack.

Exactness: each group's int32 sum is exact (at most 127*127*group), and float arithmetic happens once per group, in the same
order in scalar and AVX2 code, so the two agree bit for bit. That is a stronger test than the float kernels allow. A scalar tail
handles groups that are not a multiple of 32 (the tests use 6, 16, 48).

Activation quantization is a single scalar function, not vectorized: it is O(m*k) against O(m*n*k) for the matmul. If a profile
of larger models shows it matters, vectorize it, but then scalar and AVX2 must be made to round identically (`nearbyint`).
Buffers are thread-local and reused, so a matmul does not allocate after the first call.

Trade-off: this adds rounding error to every product (kept optional, off by default) in exchange for 1.4x to 1.6x kernel
throughput here. Quality on trained models is not measured (see README).

## Quantized file format: reuse the container, checksum per tensor, map and use in place
A quantized model is the existing tensor container with `NAME.q` / `NAME.s` tensors and CRC-32 entries in the metadata, rather than a
second file format. Reasons: the reader, its bounds checks and its fuzz tests already exist; Python tools can read the file; the
codes sit on 64-byte boundaries, so the kernels read them straight from the mapping (`QMatrix::view`, no copy). Memory then really
falls: loading the same weights by quantizing at load time touches the whole f32 file and holds a quantized copy next to it.
Checksums are per tensor instead of one for the whole file so a message can name the damaged tensor, and so a future
partial loader could check only what it uses. CRC-32 detects accidental damage (truncated downloads, flipped bits), not tampering:
anyone who can edit the file can recompute it; a signature or a hash obtained separately would be needed for that, and is out of scope.
Verification reads the whole file, which is a real cost on a large model (`--verify 0` skips it and keeps loading lazy). Trade-offs: the header
is not covered by a checksum (a container header cannot hold its own CRC without a layout change, and a damaged header almost always
fails the structural checks); the group size is a property of the file, so `QuantOptions::group` is ignored for it; embeddings and
norms stay f32 (the embedding table is also the output layer, and quantizing it changes quality more than the matrices do).

## Paged KV cache: pages in a pool, prefix sharing by a trie of full pages, copy-on-write in the cache
A cache is a page table into a `KVPool` rather than a block of `capacity` positions. Pages hold K and V for all layers and heads of
`page_size` positions, so one page is one allocation and one reference count. Attention reads a page at a time (each page is
contiguous), so the per-position arithmetic is unchanged and results are bit-identical across page sizes; the cost is a table lookup
per page and slightly smaller dot-product batches (`matmul_nt` is called per page).

Sharing: the prefix index has one trie node per full page of prompt tokens, keyed by the tokens themselves (compared exactly, so there is
no hash collision to reason about). Only prompt pages are indexed and the scheduler never writes into a page after prefill, so it never needs
a copy. Copy-on-write is still in `KVCache::prepare_write` because `fork()` and `truncate()` are public and speculative decoding truncates;
without it, sharing would be a trap for the next caller.

Memory accounting: the old scheduler reserved each request's worst case in bytes. Now each running request is promised the pages it can
still allocate (worst case minus what it holds, minus shared pages). Admission requires `pinned + promised + need <= pool pages`, where
pinned means in use and not evictable by the index. Pages held only by the index are free for the taking: they are evicted, least recently
used leaf first, until the promise fits. This keeps the invariant that decoding can never fail to allocate. Trade-off: conservative, because
promises use the worst case, so shared pages do not let more requests start unless their own worst case also fits. `kv_bytes_in_use`
still means the sum of those promises. Eviction scans all trie nodes (O(nodes)); fine for thousands of pages, a heap would be needed beyond that.

At least the last prompt token is always recomputed: the model must produce its logits to sample the first reply token, and the cache
stores keys and values, not logits. A prefix hit therefore never covers a whole prompt that is an exact multiple of the page size.

## Chunked prefill: one prompt at a time, after the decode, reservation taken at admission
`prefill_chunk` positions of one prompt are computed per step, after the running sequences have decoded their token for that step
(decode first, as before, so no due token waits behind the chunk). Only one prompt is in flight: two would double the per-step delay and
a second admission adds nothing while the first is still occupying the step. The request takes its batch slot and its full page
reservation when admitted, not when its last chunk finishes, because it already holds pages, and delaying the reservation could let
decoding sequences consume pages the partly computed prompt still needs. The price is that a long prompt blocks later arrivals' admission for
its whole prefill (first come, first served is kept). The prompt enters the prefix index only when complete, so a half-computed prompt is
never shared. Chunking changes only how many positions go into each `forward` call; attention over the cache is position by position,
so tokens are identical (tested for chunk sizes 1, 2, 3, 5, 16 and 100 with prompts up to 15 tokens). Trade-off, measured: a chunk lowers the worst stall of running requests 1.7x to 8x
but raises the long prompt's own time to first token (+38% at chunk 16 clearly; +10% to +12% at chunks 48 and 96 is within noise) and the typical (95th percentile) step delay, since each step during
the prefill now does extra work. A small chunk is not free: the benchmark shows 58 ms (chunk 16) and 128 ms (chunk 48) p95 against 14 ms.

## Structured output: a byte automaton, masks per state, and a budget rule that makes completion a guarantee
The automaton works on bytes, not tokens or characters. A token is just a byte string, so tokens that split a UTF-8 character, an escape
or a number need no special handling, and the same code works for any tokenizer. Cost: the token lists must be computed by walking a trie
of all token bytes; this is cached per DFA state (the lists are the memory cost: up to vocabulary size entries for each state, large inside a string).
The DFA is built lazily because the full DFA of a schema with bounded strings and arrays is much bigger than what any one reply visits.

Completion: masking alone keeps a prefix valid but not finishable within `max_new`: the model could open a string at the last token. So a
token is allowed only if the shortest way to finish, in bytes, fits in the tokens left. That treats every token as one byte, which is
pessimistic (it rejects some tokens that would have fitted) but safe, and it is only claimed when all 256 single-byte tokens exist.
The shortest completion is computed on the NFA states, which is exact for the DFA state as a set. The effect on quality is that a tight
budget can force an abrupt short reply; with enough budget it never binds.

Supported subset: a deliberately small one, with unknown keywords rejected, because an ignored `pattern` or `minimum` would silently give replies
that look constrained and are not. Compact output with a fixed property order was chosen because allowing whitespace multiplies DFA states
and lets a model spend its budget on spaces; `additionalProperties` only as false for the same reason (an open object has no finite
shortest-completion story that is useful). Not done: numeric ranges, `pattern`, `$ref`, `oneOf`/`allOf`, free property order, and
integration with the scheduler and server (the constraint lives in `generate_structured`, which is single-request; batching requests with
different grammars would need a masker per request and a mask step inside the batch loop).
Random-model tests: the model weights do not matter for validity (the mask decides), so tests use small random models and check that
the constrained choice equals the model's best allowed token; quality of constrained text from a trained model is not measured here.
