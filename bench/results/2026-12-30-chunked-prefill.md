# emberlm benchmark report

- command: `ember_bench --sections chunking --rounds 7 --out bench/results/2026-12-30-chunked-prefill.md`
- date: 2026-12-30 (UTC)
- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 4 hardware threads, AVX2+FMA available
- compiler version: 13.3.0, NDEBUG (optimised build)
- model: random weights, dim 512, 6 layers, 8 heads, ffn 1376, vocab 4096 (speed does not depend on weight values)
- timing: 7 interleaved rounds per configuration; figures are medians with min to max in brackets. On a shared VM, differences under about 20% are within noise. One unrecorded warm-up round runs first. "ms per token" in the KV cache, quantization, speculative and batching sections includes prompt processing; only the threads section times decoding alone.

## Chunked prompt processing: a long prompt arriving in the middle of decoding

3 requests (8-token prompts, 48 greedy tokens) are decoding; after the first has 4 tokens a 192-token prompt (2 new tokens) arrives, one thread. Delay between tokens is measured for the running requests from the moment the long prompt arrives; time to first token is the long request's (median, min to max over rounds, milliseconds).

| prefill chunk | worst delay between tokens | 95th percentile delay | time to first token (long prompt) | whole run |
|---|---|---|---|---|
| whole prompt | 465.9 (455.3 to 672.4) | 14.4 (11.3 to 29.1) | 465.9 (455.3 to 672.4) | 1120 (1000 to 1801) |
| 16 | 58.6 (56.5 to 130.6) | 57.8 (54.3 to 117.7) | 645.1 (629.0 to 1214.2) | 1104 (1058 to 2088) |
| 48 | 139.9 (133.1 to 267.2) | 127.9 (123.1 to 202.8) | 522.8 (502.1 to 878.2) | 1131 (1006 to 2079) |
| 96 | 267.3 (240.6 to 393.7) | 18.6 (14.2 to 39.5) | 510.6 (464.2 to 744.8) | 1141 (1020 to 1631) |

Correctness checks run alongside:

- passed: tokens of every request are identical with prefill chunk 0 (whole prompt) and with the whole prompt in one step
- passed: tokens of every request are identical with prefill chunk 16 and with the whole prompt in one step
- passed: tokens of every request are identical with prefill chunk 48 and with the whole prompt in one step
- passed: tokens of every request are identical with prefill chunk 96 and with the whole prompt in one step

