"""The GPT-2 converter: layout of the exported tensors, and a NumPy forward pass written from the exported file
alone must reproduce Hugging Face's logits (so the file, not only the C++ reader, is right)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from reference import container, gpt2_convert as gc


@pytest.fixture(scope="module")
def model():
    return gc.random_model(seed=3)


def test_layout_split_and_transpose(model, tmp_path):
    D = model.config.n_embd
    t, meta = gc.convert_state(model.config, model.state_dict())
    ca = model.transformer.h[1].attn.c_attn.weight.detach().numpy()  # [D, 3D], Conv1D: input rows
    assert np.array_equal(t["layers.1.wq"], ca[:, :D].T)
    assert np.array_equal(t["layers.1.wk"], ca[:, D:2 * D].T)
    assert np.array_equal(t["layers.1.wv"], ca[:, 2 * D:].T)
    cb = model.transformer.h[1].attn.c_attn.bias.detach().numpy()
    assert np.array_equal(t["layers.1.bk"], cb[D:2 * D])
    assert t["layers.0.w_up"].shape == (4 * D, D) and t["layers.0.w_down"].shape == (D, 4 * D)
    assert meta["arch"] == 1 and meta["max_seq"] == model.config.n_positions
    assert "w_gate" not in " ".join(t)
    assert len(t) == 4 + 16 * model.config.n_layer
    path = gc.export(model, str(tmp_path / "m.emb"))  # and it survives the container round trip
    back, bmeta = container.read(path)
    assert bmeta["arch"] == 1 and np.array_equal(back["tok_emb"], t["tok_emb"])


def numpy_forward(w, meta, ids):
    D, H, eps = meta["dim"], meta["n_heads"], meta["norm_eps"]
    hd = D // H
    ln = lambda x, g, b: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * g + b
    gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
    T = len(ids)
    x = w["tok_emb"][ids].astype(np.float64) + w["pos_emb"][:T]
    for i in range(meta["n_layers"]):
        g = lambda n: w[f"layers.{i}.{n}"].astype(np.float64)
        h = ln(x, g("attn_norm"), g("attn_norm_bias"))
        q, k, v = (h @ g(f"w{n}").T + g(f"b{n}") for n in "qkv")
        out = np.zeros_like(x)
        for hh in range(H):
            s = slice(hh * hd, (hh + 1) * hd)
            sc = q[:, s] @ k[:, s].T / np.sqrt(hd)
            sc = np.where(np.tril(np.ones((T, T), bool)), sc, -np.inf)
            p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            out[:, s] = p @ v[:, s]
        x = x + out @ g("wo").T + g("bo")
        h = ln(x, g("ffn_norm"), g("ffn_norm_bias"))
        x = x + gelu(h @ g("w_up").T + g("b_up")) @ g("w_down").T + g("b_down")
    x = ln(x, w["final_norm"].astype(np.float64), w["final_norm_bias"].astype(np.float64))
    return x @ w["tok_emb"].astype(np.float64).T


def test_exported_file_reproduces_hf_logits(model, tmp_path):
    path = gc.export(model, str(tmp_path / "m.emb"))
    w, meta = container.read(path)
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9]
    with torch.no_grad():
        want = model(torch.tensor([ids])).logits[0].numpy()
    got = numpy_forward(w, meta, ids)
    assert np.allclose(got, want, rtol=2e-4, atol=2e-4), np.abs(got - want).max()


def test_unsupported_variants_are_refused():
    from transformers import GPT2Config
    for kw in ({"activation_function": "relu"}, {"scale_attn_by_inverse_layer_idx": True},
               {"reorder_and_upcast_attn": True}):
        cfg = GPT2Config(vocab_size=10, n_embd=8, n_layer=1, n_head=2, n_positions=8, **kw)
        with pytest.raises(ValueError):
            gc.check_config(cfg)


def test_activations_cover_every_traced_name(model):
    ids = [1, 2, 3, 4]
    acts = gc.activations(model, ids)
    want = {"act.embed", "act.final_norm", "act.logits"} | {f"act.layer{k}.{n}" for k in range(3) for n in ("attn_resid", "out")}
    assert set(acts) == want
    assert not np.allclose(acts["act.layer2.out"], acts["act.final_norm"])  # last block output is before ln_f
