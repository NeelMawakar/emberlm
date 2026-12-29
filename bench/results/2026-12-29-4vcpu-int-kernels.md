# emberlm benchmark report

- command: `ember_bench --sections kernels,intkernels,quant --rounds 7 --out bench/results/2026-12-29-4vcpu-int-kernels.md`
- date: 2026-12-29 (UTC)
- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 hardware threads, AVX2+FMA available
- compiler version: 13.3.0, NDEBUG (optimised build)
- model: random weights, dim 512, 6 layers, 8 heads, ffn 1376, vocab 4096 (speed does not depend on weight values)
- timing: 7 interleaved rounds per configuration; figures are medians with min to max in brackets. On a shared VM, differences under about 20% are within noise. One unrecorded warm-up round runs first. "ms per token" in the KV cache, quantization, speculative and batching sections includes prompt processing; only the threads section times decoding alone.

## Kernels: scalar against AVX2

One weight matrix (about 2.8 MB) is reused many times, so it stays in cache: this measures arithmetic throughput, not the memory traffic of a real decode step.

| matrix multiply `[m x k] * [n x k]^T` | m, n, k | scalar GFLOP/s | AVX2 GFLOP/s | speedup |
|---|---|---|---|---|
| decode (1 row) | 1, 1376, 512 | 3.91 (3.89 to 3.95) | 18.15 (17.93 to 18.32) | 4.64x |
| prefill (64 rows) | 64, 1376, 512 | 3.80 (3.34 to 3.94) | 18.10 (11.04 to 18.36) | 4.77x |

Correctness checks run alongside:

- passed: AVX2 and scalar matmul agree for decode (1 row) (worst relative difference 3.6e-07)
- passed: AVX2 and scalar matmul agree for prefill (64 rows) (worst relative difference 7.2e-07)

## Quantized kernels: float activations against int8 activations

Same weight matrix as above, quantized, kept in cache. GFLOP/s counts 2*m*n*k for every column, so columns compare speed, not exactness. "float act" is the version 1 kernel (weights converted to float on the fly); "int act" quantizes the activations to int8 per group and uses integer dot products.

| weights | rows | float act, scalar | float act, AVX2 | int act, scalar | int act, AVX2 | int vs float act (AVX2) |
|---|---|---|---|---|---|---|
| 8-bit | 1 | 2.85 (2.83 to 2.90) | 20.24 (19.98 to 20.41) | 3.18 (3.11 to 3.22) | 27.51 (27.29 to 27.75) | 1.36x |
| 8-bit | 64 | 2.84 (2.77 to 2.88) | 19.89 (17.16 to 20.09) | 3.13 (3.04 to 3.20) | 32.20 (31.27 to 32.70) | 1.62x |
| 4-bit | 1 | 1.65 (1.63 to 1.68) | 14.33 (13.41 to 14.57) | 2.03 (2.02 to 2.05) | 22.04 (21.80 to 22.22) | 1.54x |
| 4-bit | 64 | 1.65 (1.64 to 1.70) | 14.32 (14.17 to 14.38) | 2.06 (2.02 to 2.08) | 22.32 (21.81 to 22.42) | 1.56x |

Correctness checks run alongside:

- passed: 8-bit integer kernels: scalar and AVX2 agree exactly (decode (1 row))
- passed: 8-bit integer kernels: scalar and AVX2 agree exactly (prefill (64 rows))
- passed: 4-bit integer kernels: scalar and AVX2 agree exactly (decode (1 row))
- passed: 4-bit integer kernels: scalar and AVX2 agree exactly (prefill (64 rows))

## Quantization: memory and decode speed

Weights read per token, and decode time per token including a 64-token prompt's prefill amortised over 32 tokens (so it overstates decode alone). One thread. "Agreement" is the share of greedy tokens equal to the float32 model's on a *random* model, whose logits are near-ties, so it says little about real quality: perplexity on trained models is measured by `ember_eval` (see Quantization in the README).

| weights | bytes | vs float32 | ms per token | speedup | agreement with float32 |
|---|---|---|---|---|---|
| float32 | 84305920 | 1.00x | 15.130 (14.486 to 16.267) | 1.00x | 100% |
| 8-bit, group 32 | 29759488 | 0.35x | 16.419 (13.214 to 19.834) | 0.92x | 25% |
| 4-bit, group 32 | 20273152 | 0.24x | 16.688 (12.979 to 21.745) | 0.91x | 0% |
| 8-bit + int8 activations | 29759488 | 0.35x | 10.320 (9.589 to 18.682) | 1.47x | 22% |
| 4-bit + int8 activations | 20273152 | 0.24x | 11.248 (8.164 to 16.920) | 1.35x | 0% |

Correctness checks run alongside:

- passed: weight bytes fall from float32 to 8-bit to 4-bit

