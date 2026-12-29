"""GPT-2 tokenizer checks: the generated Unicode tables against the `regex` module, the converter, and the
committed golden file against Hugging Face. The C++ side is tested by tests/test_tokenizer_gpt2.cpp."""
import json
import os
import re
import struct
import tempfile
import unicodedata

import numpy as np
import pytest

from reference import container, gen_unicode, gpt2_tokenizer as g2

regex = pytest.importorskip("regex")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WHITE = {*range(9, 14), 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}


def _table(text, name):
    body = re.search(name + r"\[\]\[2\] = \{(.*?)\};", text, re.S).group(1)
    return [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", body)]


def _in(r, cp):
    return any(a <= cp <= b for a, b in r)


def test_committed_tables_are_what_the_generator_writes():
    import unicodedata
    if unicodedata.unidata_version != "15.1.0":  # the tables were generated with Unicode 15.1; other Pythons differ
        pytest.skip(f"this Python has Unicode {unicodedata.unidata_version}, the committed tables are 15.1.0")
    assert open(os.path.join(ROOT, "src/unicode_tables.inc")).read() == gen_unicode.render()


def test_tables_and_whitespace_equal_the_regex_module_for_every_code_point():
    text = open(os.path.join(ROOT, "src/unicode_tables.inc")).read()
    L, N = _table(text, "kLetterRanges"), _table(text, "kNumberRanges")
    for r in (L, N):
        assert all(a <= b for a, b in r) and all(r[i][1] < r[i + 1][0] - 1 for i in range(len(r) - 1))  # sorted, merged
    # Per-range membership by sweeping, not by calling _in 1.1 million times.
    inL, inN = bytearray(0x110000), bytearray(0x110000)
    for a, b in L: inL[a:b + 1] = b"\1" * (b - a + 1)
    for a, b in N: inN[a:b + 1] = b"\1" * (b - a + 1)
    pl, pn, ps = (regex.compile(p) for p in (r"\p{L}", r"\p{N}", r"\s"))
    extra_l = extra_n = 0
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000: continue  # not code points of valid UTF-8
        c = chr(cp)
        assert bool(ps.match(c)) == (cp in WHITE), hex(cp)
        for table, pat, name in ((inL, pl, "L"), (inN, pn, "N")):
            if bool(table[cp]) != bool(pat.match(c)):
                # The only allowed disagreement: the regex module knows a newer Unicode version in which
                # a code point unassigned in unicodedata's version is now a letter or number.
                assert unicodedata.category(c) == "Cn" and pat.match(c), (name, hex(cp))
                if name == "L": extra_l += 1
                else: extra_n += 1
    print(f"unicodedata {unicodedata.unidata_version}; regex {regex.__version__} classes {extra_l} more letters "
          f"and {extra_n} more numbers (all unassigned in unicodedata's version)")


def _v2_to_files(blob, d):
    """Parses EMBTOK02 back into vocab.json / merges.txt in GPT-2's alphabet (round trip of the converter)."""
    assert blob[:8] == g2.MAGIC
    pre, special, nv = struct.unpack_from("<III", blob, 8)
    pos, b2u, vocab, toks = 20, g2.bytes_to_unicode(), {}, []
    for i in range(nv):
        n, = struct.unpack_from("<I", blob, pos); pos += 4
        t = blob[pos:pos + n]; pos += n
        toks.append(t); vocab["".join(b2u[b] for b in t)] = i
    nm, = struct.unpack_from("<I", blob, pos); pos += 4
    merges = []
    for _ in range(nm):
        a, b, r = struct.unpack_from("<III", blob, pos); pos += 12
        assert toks[a] + toks[b] == toks[r]
        merges.append("".join(b2u[x] for x in toks[a]) + " " + "".join(b2u[x] for x in toks[b]))
    assert pos == len(blob) and special == nv - 1
    json.dump(vocab, open(os.path.join(d, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(d, "merges.txt"), "w", encoding="utf-8").write("#version: 0.2\n" + "\n".join(merges) + "\n")
    return os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt")


def test_bytes_to_unicode_is_a_bijection_onto_printable_characters():
    t = g2.bytes_to_unicode()
    assert len(t) == 256 and len(set(t.values())) == 256
    assert all(chr(c).isprintable() and not chr(c).isspace() for c in map(ord, t.values()))


def test_converter_round_trips_and_rejects_bad_input():
    pytest.importorskip("transformers")
    gold = container.read(os.path.join(ROOT, "tests/data/gpt2_tok_golden.emb"))[0]
    blob = bytes(gold["tokenizer"])
    with tempfile.TemporaryDirectory() as d:
        vp, mp = _v2_to_files(blob, d)
        out = os.path.join(d, "o.bin")
        g2.convert(vp, mp, out)
        assert open(out, "rb").read() == blob  # convert(parse(blob)) == blob
        bad = json.load(open(vp, encoding="utf-8")); bad["\u00e9\u00e9\u4f60"] = len(bad)
        json.dump(bad, open(os.path.join(d, "bad.json"), "w", encoding="utf-8"), ensure_ascii=False)
        with pytest.raises(ValueError): g2.convert(os.path.join(d, "bad.json"), mp, out)
        open(os.path.join(d, "m2.txt"), "w").write("#version: 0.2\nzz zz\n")
        with pytest.raises(ValueError): g2.convert(vp, os.path.join(d, "m2.txt"), out)


def test_golden_ids_equal_huggingface_on_the_embedded_tokenizer():
    transformers = pytest.importorskip("transformers")
    gold = container.read(os.path.join(ROOT, "tests/data/gpt2_tok_golden.emb"))[0]
    blob = bytes(gold["tokenizer"])
    text, tl = bytes(gold["ids.text"]), gold["ids.text_len"]
    ids, il = gold["ids.ids"], gold["ids.ids_len"]
    with tempfile.TemporaryDirectory() as d:
        vp, mp = _v2_to_files(blob, d)
        tok = transformers.GPT2Tokenizer(vocab=vp, merges=mp)
        to = io = 0
        for n, m in zip(tl, il):
            s = text[to:to + n].decode()
            assert tok(s, add_special_tokens=False)["input_ids"] == list(ids[io:io + m]), s
            to += n; io += m
        assert to == len(text) and io == len(ids)


def test_golden_splits_equal_the_regex_module():
    from reference.make_gpt2_tok_golden import PATTERN
    gold = container.read(os.path.join(ROOT, "tests/data/gpt2_tok_golden.emb"))[0]
    text, tl, pieces, pl = bytes(gold["split.text"]), gold["split.text_len"], gold["split.pieces"], gold["split.pieces_len"]
    pat = regex.compile(PATTERN)
    to = po = 0
    for n, m in zip(tl, pl):
        s = text[to:to + n].decode()
        assert [len(x.encode()) for x in pat.findall(s)] == list(pieces[po:po + m])
        to += n; po += m
