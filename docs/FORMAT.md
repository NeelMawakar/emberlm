# File formats

Everything is little-endian. The C++ engine reads these; `reference/` writes them.

## Tensor container (`*.emb`, `*.ref.emb`)

```
8 bytes   magic "EMBTENS1"
u32       number of metadata entries
  each:   u32 key length, key bytes, u8 type (0 = i64, 1 = f64), 8-byte value
u32       number of tensors
  each:   u32 name length, name bytes, u32 dtype (0 = f32, 1 = i32, 2 = u8),
          u32 rank, u64 dims[rank], u64 absolute byte offset of the data
padding   to a 64-byte boundary, then each tensor's data, each starting on a 64-byte boundary
```

A loader must reject: a wrong magic, a header that runs past the end of the file, an unknown dtype,
an offset that is not a multiple of 64 or whose data runs past the end of the file.

Weight files (`small.emb`, `tiny.emb`) have metadata `vocab dim n_layers n_heads ffn max_seq rope_theta
norm_eps` and these f32 tensors (shapes are `[out, in]`):

| name | shape |
|---|---|
| `tok_emb` (also the output head) | `[vocab, dim]` |
| `layers.{i}.attn_norm`, `layers.{i}.ffn_norm`, `final_norm` | `[dim]` |
| `layers.{i}.wq`, `wk`, `wv`, `wo` | `[dim, dim]` |
| `layers.{i}.w_gate`, `w_up` | `[ffn, dim]` |
| `layers.{i}.w_down` | `[dim, ffn]` |

Reference files (`*.ref.emb`) hold, for the fixed prompt in `reference/build.py`:
`prompt_ids` (i32), `greedy_ids` (i32, the prompt plus 48 greedily generated tokens),
`act.embed`, `act.layer{i}.attn_resid` (residual stream after attention), `act.layer{i}.out`
(after the feed-forward block), `act.final_norm`, `act.logits` (all f32, `[seq, dim]` or `[seq, vocab]`),
and tokenizer cases `tok.{n}.text` (u8) with `tok.{n}.ids` (i32), `n` below metadata `n_tok_cases`.

## Model

Decoder with RMSNorm (`x / sqrt(mean(x^2) + eps) * weight`), rotary embeddings on interleaved pairs
`(x[2i], x[2i+1])` with angle `pos * theta^(-2i/head_dim)`, causal attention scaled by `1/sqrt(head_dim)`,
SwiGLU (`silu(x Wg^T) * (x Wu^T)` then `Wd^T`), pre-norm residual blocks, and logits `final_norm(x) @ tok_emb^T`.
`tests_py/test_reference.py` contains an independent NumPy forward pass of exactly this.

## Tokenizer (`tokenizer.bin`)

```
8 bytes  magic "EMBTOK01"
u32      number of merges n
n x      u32 left, u32 right   (merge i makes token 256 + i from tokens left and right)
```

Tokens 0-255 are raw bytes. To encode: cut the text into pieces, then in each piece repeatedly merge the
adjacent pair with the lowest merge index until none applies. A piece is an optional single space followed
by a run of one class — letters (ASCII letters and every byte >= 128), digits, or other non-whitespace — or
else a single whitespace byte. Merges never cross pieces.
