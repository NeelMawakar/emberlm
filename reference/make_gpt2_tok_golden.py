"""Writes tests/data/gpt2_tok_golden.emb: a small GPT-2-style byte-level BPE tokenizer (EMBTOK02) together with
test inputs and the expected output of Hugging Face's GPT2TokenizerFast, the `regex` module's GPT-2
pre-tokenizer and the Unicode class of boundary code points. The published GPT-2 vocabulary cannot be
downloaded in the build environment, so the tokenizer is trained here on a short text and saved as
vocab.json / merges.txt, which transformers loads exactly as it loads GPT-2's files.
Run from the repository root: python -m reference.make_gpt2_tok_golden   (needs numpy, tokenizers, transformers, regex)"""
import json
import os
import random
import tempfile
import unicodedata

import numpy as np
import regex

from . import container, gpt2_tokenizer as g2

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Original text for training: ordinary English plus a little multilingual and numeric material.
TRAIN = ("""The quick brown fox jumps over the lazy dog. It's the end of the day, and we're done; they've gone home.
I'll say that she'd rather not, but he can't help it. DON'T SHOUT, said the man. 'Tis the season.
In 2024 there were 1,000 people at 5:30pm, and 3.14159 is not 22/7. The price was $4.99 (a bargain!).
def add(a, b):\\n    return a + b  # adds two numbers
Les élèves ont mangé des crêpes à Zürich. Привет, мир! 你好，世界。 日本語のテキスト。 مرحبا ١٢٣ بالعالم.
The cat sat on the mat. The dog sat on the log. The cat and the dog sat on the mat and the log.
""" * 6)

FRAGMENTS = ["the", " the", "The", " cat", "cats", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "DON'T", "'tis", "don't",
             " ", "  ", "   ", "\t", "\n", "\n\n", " \n", "\r\n", ".", ",", "!", "?!", "...", "--", "(", ")", "$", "@#",
             "0", "123", " 2024", "3.14", "١٢٣", "²", "½", "Ⅷ", "é", "ü", "Привет", " мир", "你好", "世界", "日本語", "한국어",
             "e\u0301", "\u0301", "\u200d", "😀", "👍🏽", "🇨🇦", "\u00a0", "\u3000", "\u2003", "\u2028", "\x0b", "\x0c", "\x1f", "\x1c",
             "x", "ab", "Hello", " world", "naïve", "ǅ", "ʰ", "ª", "_", "a_b", "<|endoftext", "|>"]


def make_tokenizer(workdir):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=599, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(TRAIN.split("\n"), tr)
    tok.model.save(workdir)  # vocab.json, merges.txt
    vp = os.path.join(workdir, "vocab.json")
    vocab = json.load(open(vp, encoding="utf-8"))
    assert len(vocab) >= 400 and sorted(vocab.values()) == list(range(len(vocab))), len(vocab)
    vocab[g2.SPECIAL] = len(vocab)  # last id, like GPT-2's 50256, and absent from merges
    json.dump(vocab, open(vp, "w", encoding="utf-8"), ensure_ascii=False)
    return vp, os.path.join(workdir, "merges.txt")


def gen_strings(rng, n, max_bytes):
    out = set()
    while len(out) < n:
        s = "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(0, 12)))
        if rng.random() < 0.2:  # sprinkle assigned code points from all planes
            for _ in range(rng.randint(1, 3)):
                while True:
                    cp = rng.choice([rng.randint(0x80, 0x7FF), rng.randint(0x800, 0xFFFF), rng.randint(0x10000, 0x2FFFF)])
                    if unicodedata.category(chr(cp)) not in ("Cn", "Cs"): break
                s = s[:rng.randint(0, len(s))] + chr(cp) + s[rng.randint(0, len(s)):]
        if len(s.encode()) <= max_bytes: out.add(s)
    return sorted(out)


def openai_encode(text, vocab, ranks):
    """OpenAI's encoder.py algorithm (regex pieces, byte->unicode, lowest-rank merge first), as an
    independent second oracle next to the Rust tokenizer."""
    b2u = g2.bytes_to_unicode()
    out = []
    for piece in regex.findall(PATTERN, text):
        word = [b2u[b] for b in piece.encode()]
        while len(word) > 1:
            best = min(zip(word, word[1:]), key=lambda p: ranks.get(p, 1 << 30))
            if best not in ranks: break
            i = 0; new = []
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best: new.append(word[i] + word[i + 1]); i += 2
                else: new.append(word[i]); i += 1
            word = new
        out += [vocab[w] for w in word]
    return out


def pack(items, dtype):
    """Concatenated payload and per-item lengths (as two arrays)."""
    lens = np.array([len(x) for x in items], np.int32)
    flat = np.concatenate([np.asarray(x, dtype) for x in items]) if len(items) else np.zeros(0, dtype)
    return flat, lens


def main():
    from transformers import GPT2Tokenizer
    rng = random.Random(20240229)
    with tempfile.TemporaryDirectory() as d:
        vp, mp = make_tokenizer(d)
        out = os.path.join(d, "t.bin")
        nv, nm = g2.convert(vp, mp, out)
        blob = open(out, "rb").read()
        fast = GPT2Tokenizer(vocab=vp, merges=mp)  # transformers 5: the fast (Rust) tokenizer
        vocab_json = json.load(open(vp, encoding="utf-8"))
        merge_rank = {m: i for i, m in enumerate(g2.read_merges(mp))}
    pat = regex.compile(PATTERN)

    texts = ["", " ", "x", "Hello world", "Hello, world! It's 2024.", "  leading and trailing  ", "tabs\t\tand\n\nnewlines\n",
             "a" * 200, "ab " * 60, "DON'T 'tis she'd", "\u00a0nbsp\u3000ideographic", "e\u0301 cafe\u0301", "😀👍🏽🇨🇦",
             "١٢٣ 456", "你好，世界", "ends with newline\n", "ends with spaces   "]
    texts += gen_strings(rng, 420, 150)
    ids, bad = [], 0
    for t in texts:
        a = fast(t, add_special_tokens=False)["input_ids"]
        b = openai_encode(t, vocab_json, merge_rank)
        assert a == b, (t, a, b)
        assert fast.decode(a, clean_up_tokenization_spaces=False) == t, t
        ids.append(a)
    splits_t = gen_strings(rng, 1300, 200) + ["", "'", "'s", " 's", "''s", "\n\n\n", "a  \n b", " \u3000x"]
    pieces = [[len(m.group().encode()) for m in pat.finditer(s)] for s in splits_t]
    for s, p in zip(splits_t, pieces): assert sum(p) == len(s.encode()) and max(p, default=0) < 256
    # Unicode class of every range boundary +-1 and a sample of other code points.
    cps = set()
    for pref in "LN":
        prev = None
        for cp in range(0x110000):
            if 0xD800 <= cp < 0xE000: continue
            hit = unicodedata.category(chr(cp)).startswith(pref)
            if hit != prev:
                cps.update(c for c in (cp - 1, cp, cp + 1) if 0 <= c < 0x110000 and not 0xD800 <= c < 0xE000)
                prev = hit
    cps.update(rng.randint(0, 0x10FFFF) for _ in range(500))
    cps = sorted(c for c in cps if not 0xD800 <= c < 0xE000)

    def cls(cp):
        c = chr(cp)
        if regex.match(r"\s", c): return 3
        cat = unicodedata.category(c)
        return 1 if cat[0] == "L" else 2 if cat[0] == "N" else 0
    ids_text, ids_text_len = pack([list(t.encode()) for t in texts], np.uint8)
    ids_flat, ids_len = pack(ids, np.int32)
    st, stl = pack([list(t.encode()) for t in splits_t], np.uint8)
    pf, pl = pack([np.array(p, np.uint8) for p in pieces], np.uint8)
    tensors = {"tokenizer": np.frombuffer(blob, np.uint8), "ids.text": ids_text, "ids.text_len": ids_text_len,
               "ids.ids": ids_flat, "ids.ids_len": ids_len, "split.text": st, "split.text_len": stl,
               "split.pieces": pf, "split.pieces_len": pl,
               "cls.cp": np.array(cps, np.int32), "cls.val": np.array([cls(c) for c in cps], np.uint8)}
    container.write("tests/data/gpt2_tok_golden.emb", tensors)
    print("tokenizer:", nv, "tokens", nm, "merges;", len(texts), "id cases;", len(splits_t), "split cases;", len(cps), "classes")


if __name__ == "__main__":
    main()
