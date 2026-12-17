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
