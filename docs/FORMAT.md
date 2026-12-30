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

Strings are UTF-8 and names are unique. i64 is signed. Rank is at least 1; an empty tensor has dims `[0]`.
The file ends padded to a multiple of 64 bytes.

A loader must reject: a wrong magic, a header that runs past the end of the file, an unknown metadata type
or dtype, a duplicate tensor name, an offset that is not a multiple of 64, lies inside the header, or whose
data runs past the end of the file. Element counts and byte sizes must be computed with overflow checks.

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
`tests_py/test_reference.py` contains an independent NumPy forward pass of exactly this. The reference
activations are float32 PyTorch output; the NumPy pass in float64 agrees to rtol 2e-4, atol 2e-5, and the
C++ engine should be compared with a tolerance of that order.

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

## GPT-2 tokenizer (`tokenizer.bin`, magic `EMBTOK02`)

Byte-level BPE as in GPT-2. All integers are little-endian u32.

```
8 bytes  magic "EMBTOK02"
u32      pre-tokenizer kind: 1 = GPT-2 ("simple", used by EMBTOK01, has no code in this format)
u32      special token id (<|endoftext|>), or 0xFFFFFFFF for none
u32      vocabulary size V (256 <= V <= 4194304)
V x      u32 length (>= 1), then that many bytes: the bytes of token id 0, 1, ... V-1
u32      number of merges n (<= 1048576)
n x      u32 left id, u32 right id, u32 result id   (merge i has rank i; lower rank is applied first)
```

The file must end exactly after the last merge. The loader rejects a wrong magic or size, an unknown
pre-tokenizer, a length that runs past the end, empty or duplicate tokens, more than 64 MiB of token bytes,
a missing single-byte token (each of the 256 byte values needs one), a special id outside the vocabulary,
ids outside the vocabulary, a merge whose result bytes are not `bytes(left) + bytes(right)`, a duplicate
(left, right) pair, and a merge that uses the special token. Two different merges may make the same result
token (GPT-2 has such cases).

Unlike EMBTOK01, ids are arbitrary: the 256 single-byte tokens and the merged tokens have the ids `vocab.json`
gives them. Encoding: cut the text into pieces with GPT-2's pattern

```
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

(case-sensitive contractions, leftmost alternative wins; `\s+(?!\S)` takes a run of whitespace but leaves its
last character when a non-space follows, otherwise `\s+` takes the whole run), map each byte of a piece to its
single-byte token, and repeatedly merge the adjacent pair of lowest rank, leftmost first, replacing it by the
merge's result id. Merges never cross pieces. `\p{L}` is every general category starting with L, `\p{N}` every
one starting with N, `\s` the Unicode White_Space property (U+0009-000D, 0020, 0085, 00A0, 1680, 2000-200A,
2028, 2029, 202F, 205F, 3000). Letters and numbers come from `src/unicode_tables.inc`, generated by
`reference/gen_unicode.py` from Python's `unicodedata` (Unicode version in the file's first line); code points
assigned in a later Unicode version count as "other". Text is read as UTF-8; a byte that is not part of a
well-formed sequence (stray continuation byte, overlong form, surrogate, value above U+10FFFF, truncated
sequence) is a one-byte code point of class "other" (not letter, number or space).

`encode()` does not look for special tokens in the text: the text `<|endoftext|>` is encoded as ordinary
bytes, and the special id is never produced. `decode()` of the special id gives its text.

`reference/gpt2_tokenizer.py` converts `vocab.json` + `merges.txt` (undoing GPT-2's byte-to-unicode mapping)
into this format. The special token id is that of `<|endoftext|>` in `vocab.json`, if present.

## GPT-2 weights (`arch` = 1)

A weight file with metadata `arch` = 1 is a GPT-2 model (Radford et al. 2019); without `arch` (or `arch` = 0) it is the
Llama-style model above. GPT-2 files have metadata `arch vocab dim n_layers n_heads ffn max_seq norm_eps` (no
`rope_theta`; `dim` must divide by `n_heads` but the head size may be odd) and these f32 tensors, written by
`reference/gpt2_convert.py` from a Hugging Face `GPT2LMHeadModel` (shapes `[out, in]`):

| name | shape |
|---|---|
| `tok_emb` (also the output head) | `[vocab, dim]` |
| `pos_emb` (learned positions) | `[max_seq, dim]` |
| `final_norm`, `final_norm_bias` | `[dim]` |
| `layers.{i}.attn_norm`, `attn_norm_bias`, `ffn_norm`, `ffn_norm_bias` | `[dim]` |
| `layers.{i}.wq`, `wk`, `wv`, `wo` | `[dim, dim]` |
| `layers.{i}.bq`, `bk`, `bv`, `bo`, `b_down` | `[dim]` |
| `layers.{i}.w_up`, `layers.{i}.b_up` | `[ffn, dim]`, `[ffn]` |
| `layers.{i}.w_down` | `[dim, ffn]` |

Forward pass: `x = tok_emb[id] + pos_emb[position]`; per layer `x += Wo(attn(LN(x)))` then
`x += W_down(gelu(W_up LN(x) + b_up)) + b_down`; logits `LN_f(x) tok_emb^T`. LayerNorm is
`(x - mean) / sqrt(var + eps) * weight + bias` with the biased variance; GELU is the tanh form
`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` (Hugging Face `gelu_new`). Attention is causal with scale `1/sqrt(head_dim)`.
Hugging Face stores projections transposed (`Conv1D`, `[in, out]`) with q, k, v fused into `c_attn`;
the converter transposes and splits them. Reference files for GPT-2 use the same `act.*` names as above.

## Quantized weights (`*.embq`, `qformat` = 1)

Written by `ember_quantize MODEL.emb OUT.embq --bits 8|4 [--group 32]` (`qformat::write_quantized`) from any f32 model file.
It is the tensor container above, with the same tensors except that each of `layers.{i}.{wq,wk,wv,wo,w_gate,w_up,w_down}` (call
it NAME, shape `[rows, cols]`) is replaced by

| tensor | dtype | shape | content |
|---|---|---|---|
| `NAME.q` | u8 | `[rows, cols]` (8-bit) or `[rows, cols / 2]` (4-bit) | the codes, in the layout of `include/ember/quant.hpp` |
| `NAME.s` | f32 | `[rows, cols / group]` | one scale per group, finite and not negative |

and these metadata entries are added to the originals: `qformat` (i64, the version, 1), `quant_bits` (4 or 8), `quant_group`
(even, at most 65536, so a group's int32 dot product of int8 values cannot overflow), and for **every** tensor in the file, quantized or not, `crc32:<tensor name>` (i64, the CRC-32 of the tensor's
bytes, polynomial 0xEDB88320 as in zlib). Tensors are written in name order; `tok_emb`, the norms and biases stay f32.

A loader must reject, besides everything the container rejects: an unknown `qformat`, `quant_bits` other than 4 or 8, a bad group,
a tensor without a checksum entry, a checksum entry without a tensor, a checksum mismatch, a quantized tensor of the wrong type
or shape, a scale that is NaN, infinite or negative, and (8-bit) a code of -128, which the writer never produces (the integer kernels would in fact cope with it; the check keeps files to the writer's range).
The checksum check reads the whole file once and can be switched off (`QuantOptions::verify`, `--verify 0`); the structural
checks and the scale checks always run, the -128 scan runs only with verification on.

Not covered by any checksum: the header (metadata and tensor table) and the zero padding between tensors. A flipped bit in
the header is caught only if it makes the header inconsistent (wrong lengths, shapes, offsets or unknown values); a changed
`norm_eps`, say, would load. If that matters, compare the file with a hash taken elsewhere.
