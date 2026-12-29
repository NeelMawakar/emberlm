"""Converts GPT-2 style vocab.json + merges.txt into the EMBTOK02 tokenizer.bin (docs/FORMAT.md).

vocab.json maps a token written in GPT-2's bytes_to_unicode alphabet to its id; merges.txt lists
"left right" pairs, one per line, most frequent first, after an optional '#version' header line (parsed
as Hugging Face's GPT2Tokenizer does). The converter undoes the byte-to-unicode mapping, so tokens in
the output are raw bytes. Usage: python -m reference.gpt2_tokenizer vocab.json merges.txt out.bin
"""
import json
import struct
import sys

MAGIC = b"EMBTOK02"
SPECIAL = "<|endoftext|>"
PRE_GPT2 = 1
NO_SPECIAL = 0xFFFFFFFF


def bytes_to_unicode():
    """GPT-2's reversible byte -> printable character table (from OpenAI's encoder.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def _unmap():
    return {c: b for b, c in bytes_to_unicode().items()}


def _to_bytes(token, inv):
    try:
        return bytes(inv[c] for c in token)
    except KeyError as e:
        raise ValueError(f"token {token!r} has a character outside GPT-2's byte alphabet") from e


def read_merges(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    if lines and lines[0].startswith("#version"): lines = lines[1:]
    merges = []
    for ln in lines:
        if not ln.strip(): continue
        parts = ln.split(" ")
        if len(parts) != 2 or not all(parts): raise ValueError(f"bad merge line {ln!r}")
        merges.append((parts[0], parts[1]))
    return merges


def convert(vocab_json_path, merges_txt_path, out_path):
    vocab = json.load(open(vocab_json_path, encoding="utf-8"))
    inv = _unmap()
    n = len(vocab)
    if sorted(vocab.values()) != list(range(n)): raise ValueError("vocab.json ids are not 0..n-1")
    tokens = [None] * n
    for tok, i in vocab.items(): tokens[i] = _to_bytes(tok, inv)
    if len(set(tokens)) != n: raise ValueError("vocab.json has two tokens with the same bytes")
    id_of = {t: i for i, t in enumerate(tokens)}
    for b in range(256):
        if bytes([b]) not in id_of: raise ValueError(f"no token for byte {b}")
    special = vocab.get(SPECIAL, NO_SPECIAL)
    out = bytearray(MAGIC + struct.pack("<III", PRE_GPT2, special, n))
    for t in tokens: out += struct.pack("<I", len(t)) + t
    merges = read_merges(merges_txt_path)
    out += struct.pack("<I", len(merges))
    for l, r in merges:
        lb, rb = _to_bytes(l, inv), _to_bytes(r, inv)
        if lb not in id_of or rb not in id_of or lb + rb not in id_of:
            raise ValueError(f"merge {l!r} {r!r} refers to a token missing from vocab.json")
        out += struct.pack("<III", id_of[lb], id_of[rb], id_of[lb + rb])
    with open(out_path, "wb") as f: f.write(out)
    return len(tokens), len(merges)


if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    v, m = convert(*sys.argv[1:])
    print(f"wrote {v} tokens and {m} merges to {sys.argv[3]}")
