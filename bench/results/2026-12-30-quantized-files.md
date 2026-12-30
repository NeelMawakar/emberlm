# Quantized files: memory (2026-12-30)

Hardware: Intel Xeon Processor @ 2.30 GHz, 4 vCPUs, shared cloud VM. Build: RelWithDebInfo, GCC 13.3.
Model: randomly initialised (seed 1, N(0, .05) embeddings, N(0, .03) matrices), vocab 8192, dim 1024, 8 layers, 16 heads, ffn 2752, max_seq 256,
byte-level tokenizer with no merges, text = one sentence repeated. Perplexity is therefore meaningless; only sizes and memory are used.

Commands (`$M` = the float32 model, `T` = tokenizer, `X` = text):
```
ember_quantize $M big8.embq --bits 8 ; ember_quantize $M big4.embq --bits 4
ember_eval FILE T X --window 32 --decode 24 --runs 2 [--quant 8|4 | --verify 0]
```
Output (rss_* in KiB; speed columns omitted, timing was too noisy to use: 10.7 to 24 tokens/s for the same code):
```
big.emb  --quant 8     weight_bytes=147460096 perplexity=25573.339 rss_after_load_kb=510976 rss_end_kb=543992
big.emb  --quant 4     weight_bytes=96866304  perplexity=23256.096 rss_after_load_kb=461552 rss_end_kb=494572
big8.embq --verify 0   weight_bytes=147460096 perplexity=25573.339 rss_after_load_kb=100216 rss_end_kb=148280
big8.embq              weight_bytes=147460096 perplexity=25573.339 rss_after_load_kb=147960 rss_end_kb=148272
big4.embq --verify 0   weight_bytes=96866304  perplexity=23256.096 rss_after_load_kb=67444  rss_end_kb=98876
big4.embq              weight_bytes=96866304  perplexity=23256.096 rss_after_load_kb=98552  rss_end_kb=98864
big.emb  (float32)     weight_bytes=438374400 perplexity=25657.386 rss_after_load_kb=4028   rss_end_kb=432384
```
File sizes: 438378112 (float32), 147471232 (8-bit), 96877440 (4-bit) bytes. `ember_quantize` of the float file: 0.85 s wall.
