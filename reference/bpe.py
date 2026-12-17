"""Byte-pair encoding, trained and applied exactly as the C++ tokenizer will.

Algorithm: Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with
Subword Units" (2016), on bytes as in Radford et al., GPT-2 (2019). Token ids 0-255 are
raw bytes; merge i creates token 256+i. Text is first cut into pieces (pretokenize);
merges never cross a piece boundary. Encoding a piece applies the merge with the lowest
rank present, repeatedly, which is what training produced.
"""
import struct
from collections import Counter

MAGIC = b"EMBTOK01"


def char_class(b):
    if 65 <= b <= 90 or 97 <= b <= 122 or b >= 128: return 0  # letter (any non-ASCII byte too)
    if 48 <= b <= 57: return 1                                   # digit
    if b in b" \t\n\r\x0b\x0c": return 2                         # whitespace
    return 3                                                     # punctuation and symbols


def pretokenize(data: bytes):
    """A piece is an optional single space plus a run of one class (letters, digits or
    other), or else one whitespace byte on its own."""
    out, i, n = [], 0, len(data)
    while i < n:
        j = i
        if data[i] == 32 and i + 1 < n and char_class(data[i + 1]) != 2:
            j = i + 1
        c = char_class(data[j])
        if c == 2:
            out.append(data[i:i + 1]); i += 1; continue
        k = j + 1
        while k < n and char_class(data[k]) == c: k += 1
        out.append(data[i:k]); i = k
    return out


def train(text: bytes, n_merges: int):
    """Returns the merge list [(left, right), ...]. Ties are broken by the smaller pair,
    so training is deterministic."""
    words = Counter(pretokenize(text))
    seqs = {w: list(w) for w in words}
    merges = []
    for m in range(n_merges):
        pairs = Counter()
        for w, s in seqs.items():
            for a, b in zip(s, s[1:]): pairs[(a, b)] += words[w]
        if not pairs: break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        new = 256 + m
        for w, s in seqs.items():
            i, r = 0, []
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best: r.append(new); i += 2
                else: r.append(s[i]); i += 1
            seqs[w] = r
    return merges


class Tokenizer:
    def __init__(self, merges):
        self.merges = list(merges)
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges: self.vocab.append(self.vocab[a] + self.vocab[b])

    @property
    def vocab_size(self): return 256 + len(self.merges)

    def _encode_piece(self, piece):
        ids = list(piece)
        while len(ids) > 1:
            best = min(((self.rank.get(p, 1 << 30), i) for i, p in enumerate(zip(ids, ids[1:]))))
            if best[0] == 1 << 30: break
            i = best[1]
            ids[i:i + 2] = [256 + best[0]]
        return ids

    def encode(self, text: bytes):
        return [t for p in pretokenize(text) for t in self._encode_piece(p)]

    def decode(self, ids):
        if any(not 0 <= i < len(self.vocab) for i in ids): raise ValueError("token id out of range")
        return b"".join(self.vocab[i] for i in ids)

    def save(self, path):
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack("<I", len(self.merges)))
            for a, b in self.merges: f.write(struct.pack("<II", a, b))

    @staticmethod
    def load(path):
        buf = open(path, "rb").read()
        if len(buf) < 12 or buf[:8] != MAGIC: raise ValueError("bad tokenizer magic")
        n, = struct.unpack_from("<I", buf, 8)
        if len(buf) != 12 + 8 * n: raise ValueError("bad tokenizer size")
        merges = [struct.unpack_from("<II", buf, 12 + 8 * i) for i in range(n)]
        for i, (a, b) in enumerate(merges):
            if a >= 256 + i or b >= 256 + i: raise ValueError(f"merge {i} uses a token that does not exist yet")
        if len(set(merges)) != n: raise ValueError("duplicate merge")
        return Tokenizer(merges)
