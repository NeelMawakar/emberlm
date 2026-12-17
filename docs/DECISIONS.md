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
