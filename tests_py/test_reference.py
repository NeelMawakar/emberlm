import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch
from reference import container, bpe
from reference.model import Config, Transformer
from reference.build import export_model, TOKENIZER_CASES


# ---- container ----
def test_container_roundtrip_and_alignment(tmp_path):
    t = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.array([1, -2], dtype=np.int32),
         "c": np.frombuffer(b"hi", dtype=np.uint8), "empty": np.zeros(0, np.float32)}
    p = tmp_path / "x.emb"
    container.write(p, t, {"n": 7, "eps": 1e-5})
    got, meta = container.read(p)
    assert meta == {"n": 7, "eps": 1e-5}
    for k in t:
        assert got[k].dtype == t[k].dtype and got[k].shape == t[k].shape and (got[k] == t[k]).all()
    assert os.path.getsize(p) % container.ALIGN == 0


def test_container_rejects_corrupt_files(tmp_path):
    p = tmp_path / "x.emb"
    container.write(p, {"a": np.ones(100, np.float32)})
    good = p.read_bytes()
    for bad in (b"XXXXXXXX" + good[8:], good[:20], good[:200], b""):
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            container.read(p)


# ---- tokenizer ----
def test_pretokenize_pieces_rejoin_to_the_input():
    for t in TOKENIZER_CASES + [b"  two  spaces\t\ttabs\n\n\nx", b" ", b"a  b", b"12ab 34 -- ?!"]:
        assert b"".join(bpe.pretokenize(t)) == t


def test_pretokenize_rules():
    assert bpe.pretokenize(b"Hello, world") == [b"Hello", b",", b" world"]
    assert bpe.pretokenize(b"a  b") == [b"a", b" ", b" b"]
    assert bpe.pretokenize(b"x\n\ny") == [b"x", b"\n", b"\n", b"y"]
    assert bpe.pretokenize(b"ab12") == [b"ab", b"12"]


def test_bpe_trains_most_frequent_pair_first_and_roundtrips():
    text = b"aaab aaab aaab ab"
    merges = bpe.train(text, 5)
    assert merges[0] == (ord("a"), ord("a"))  # "aa" occurs 6 times, "ab" 4
    tok = bpe.Tokenizer(merges)
    for t in (text, b"", b"zzz aab", bytes(range(256))):
        assert tok.decode(tok.encode(t)) == t


def test_bpe_is_deterministic_and_saves(tmp_path):
    text = b"the cat and the hat and the bat " * 20
    m1, m2 = bpe.train(text, 30), bpe.train(text, 30)
    assert m1 == m2
    tok = bpe.Tokenizer(m1); tok.save(tmp_path / "t.bin")
    assert bpe.Tokenizer.load(tmp_path / "t.bin").merges == m1
    (tmp_path / "bad.bin").write_bytes(b"EMBTOK01\x05\0\0\0")
    with pytest.raises(ValueError):
        bpe.Tokenizer.load(tmp_path / "bad.bin")


def test_merges_do_not_cross_pieces():
    tok = bpe.Tokenizer(bpe.train(b"a b a b a b a b", 10))
    assert all(len(tok.vocab[i]) <= 2 for i in tok.encode(b"a b a b"))  # " b" at most, never "a b"


# ---- model and exported references ----
def tiny(seed=0, vocab=260):
    torch.manual_seed(seed)
    return Transformer(Config(vocab=vocab, dim=32, n_layers=2, n_heads=2, ffn=64, max_seq=96)).eval()


def test_attention_is_causal():
    m = tiny(); a = torch.randint(0, 260, (1, 12)); b = a.clone(); b[0, 8:] = 5
    with torch.no_grad(): la, lb = m(a), m(b)
    assert torch.allclose(la[0, :8], lb[0, :8], atol=1e-6)
    assert not torch.allclose(la[0, 9:], lb[0, 9:])


def test_rope_preserves_norm_and_is_identity_at_position_zero():
    from reference.model import rope_tables, apply_rope
    cos, sin = rope_tables(16, 8, 10000.0)
    x = torch.randn(1, 2, 8, 16); y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.allclose(x[:, :, 0], y[:, :, 0])


def numpy_forward(w, meta, ids):
    """An independent forward pass from the exported file only, written in plain NumPy.
    It documents the model for the C++ implementation and checks the export end to end."""
    D, H, eps = meta["dim"], meta["n_heads"], meta["norm_eps"]; hd = D // H; T = len(ids)
    def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g
    inv = meta["rope_theta"] ** (-np.arange(0, hd, 2) / hd)
    ang = np.arange(T)[:, None] * inv[None, :]; c, s = np.cos(ang), np.sin(ang)
    def rope(x):  # [H, T, hd]
        r = np.empty_like(x); x1, x2 = x[..., 0::2], x[..., 1::2]
        r[..., 0::2] = x1 * c - x2 * s; r[..., 1::2] = x1 * s + x2 * c
        return r
    acts = {}
    x = w["tok_emb"][ids]; acts["embed"] = x
    for i in range(meta["n_layers"]):
        g = lambda n: w[f"layers.{i}.{n}"]
        h = rms(x, g("attn_norm"))
        q, k, v = (((h @ g(n).T).reshape(T, H, hd)).transpose(1, 0, 2) for n in ("wq", "wk", "wv"))
        sc = rope(q) @ rope(k).transpose(0, 2, 1) / np.sqrt(hd)
        sc = np.where(np.tril(np.ones((T, T), bool)), sc, -np.inf)
        p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        x = x + (p @ v).transpose(1, 0, 2).reshape(T, D) @ g("wo").T; acts[f"layer{i}.attn_resid"] = x
        h = rms(x, g("ffn_norm")); gate = h @ g("w_gate").T
        x = x + (gate / (1 + np.exp(-gate)) * (h @ g("w_up").T)) @ g("w_down").T; acts[f"layer{i}.out"] = x
    x = rms(x, w["final_norm"]); acts["final_norm"] = x; acts["logits"] = x @ w["tok_emb"].T
    return acts


def test_export_matches_independent_numpy_forward_and_greedy(tmp_path):
    tok = bpe.Tokenizer(bpe.train(b"First Citizen: speak, speak. " * 30, 20))
    m = tiny(3, tok.vocab_size)
    export_model(m, tok, str(tmp_path), "t", gen_tokens=8)
    w, meta = container.read(tmp_path / "t.emb")
    refs, rmeta = container.read(tmp_path / "t.ref.emb")
    ids = refs["prompt_ids"]
    acts = numpy_forward(w, meta, ids)
    keys = [k[4:] for k in refs if k.startswith("act.")]
    assert "logits" in keys and "layer1.out" in keys and len(keys) == 2 + 2 * 2 + 1
    for k in keys:
        np.testing.assert_allclose(acts[k], refs["act." + k], rtol=2e-4, atol=2e-5, err_msg=k)
    # greedy continuation really is argmax at each step
    g = refs["greedy_ids"]
    assert list(g[:len(ids)]) == list(ids) and len(g) == len(ids) + 8
    for n in range(len(ids), len(g)):
        assert int(numpy_forward(w, meta, g[:n])["logits"][-1].argmax()) == g[n]
    # tokenizer vectors
    for i in range(rmeta["n_tok_cases"]):
        assert list(refs[f"tok.{i}.ids"]) == tok.encode(refs[f"tok.{i}.text"].tobytes())


def test_weight_file_has_every_tensor_with_expected_shapes(tmp_path):
    m = tiny(); tok = bpe.Tokenizer([])
    export_model(m, tok, str(tmp_path), "t", gen_tokens=2)
    w, meta = container.read(tmp_path / "t.emb")
    assert w["tok_emb"].shape == (260, 32) and w["layers.1.w_down"].shape == (32, 64)
    assert w["layers.0.w_gate"].shape == (64, 32)
    assert len(w) == 2 + 9 * 2 and meta["n_layers"] == 2 and meta["rope_theta"] == 10000.0
