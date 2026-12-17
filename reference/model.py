"""The reference transformer in PyTorch. The C++ engine must match it layer by layer.

Llama-style decoder: RMSNorm (Zhang and Sennrich 2019), rotary position embeddings
(Su et al., RoFormer 2021) on interleaved pairs, causal multi-head attention, and a
SwiGLU feed-forward block (Shazeer 2020). No biases. The output head shares the
embedding matrix. Weights are stored [out_features, in_features].
"""
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    dim: int
    n_layers: int
    n_heads: int
    ffn: int
    max_seq: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def dict(self): return asdict(self)


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_tables(head_dim, max_seq, theta):
    inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.arange(max_seq, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()  # [max_seq, head_dim/2]


def apply_rope(x, cos, sin):
    """x: [batch, heads, seq, head_dim]; rotates pairs (x[2i], x[2i+1])."""
    seq = x.shape[2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:seq], sin[:seq]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm = nn.Parameter(torch.ones(c.dim)); self.ffn_norm = nn.Parameter(torch.ones(c.dim))
        lin = lambda o, i: nn.Parameter(torch.randn(o, i) * 0.02)
        self.wq, self.wk, self.wv, self.wo = (lin(c.dim, c.dim) for _ in range(4))
        self.w_gate, self.w_up, self.w_down = lin(c.ffn, c.dim), lin(c.ffn, c.dim), lin(c.dim, c.ffn)


class Transformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.dim % c.n_heads == 0 and (c.dim // c.n_heads) % 2 == 0
        self.c = c
        self.tok_emb = nn.Parameter(torch.randn(c.vocab, c.dim) * 0.02)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n_layers))
        self.final_norm = nn.Parameter(torch.ones(c.dim))
        cos, sin = rope_tables(c.dim // c.n_heads, c.max_seq, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def forward(self, ids, trace=None):
        """ids: [batch, seq]. If `trace` is a dict, intermediate activations are stored in it."""
        c = self.c
        B, T = ids.shape
        H, hd = c.n_heads, c.dim // c.n_heads
        rec = (lambda k, v: trace.__setitem__(k, v.detach().clone())) if trace is not None else (lambda k, v: None)
        x = self.tok_emb[ids]; rec("embed", x)
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        for i, L in enumerate(self.layers):
            h = rmsnorm(x, L.attn_norm, c.norm_eps)
            q, k, v = (F.linear(h, w).view(B, T, H, hd).transpose(1, 2) for w in (L.wq, L.wk, L.wv))
            q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
            att = (q @ k.transpose(-1, -2)) / hd ** 0.5
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            x = x + F.linear((att @ v).transpose(1, 2).reshape(B, T, c.dim), L.wo); rec(f"layer{i}.attn_resid", x)
            h = rmsnorm(x, L.ffn_norm, c.norm_eps)
            x = x + F.linear(F.silu(F.linear(h, L.w_gate)) * F.linear(h, L.w_up), L.w_down); rec(f"layer{i}.out", x)
        x = rmsnorm(x, self.final_norm, c.norm_eps); rec("final_norm", x)
        logits = x @ self.tok_emb.t(); rec("logits", logits)
        return logits

    @torch.no_grad()
    def greedy(self, ids, n):
        ids = list(ids)
        for _ in range(n):
            ctx = ids[-self.c.max_seq:]
            ids.append(int(self(torch.tensor([ctx]))[0, -1].argmax()))
        return ids

    def named_tensors(self):
        out = {"tok_emb": self.tok_emb, "final_norm": self.final_norm}
        for i, L in enumerate(self.layers):
            for n in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate", "w_up", "w_down"):
                out[f"layers.{i}.{n}"] = getattr(L, n)
        return {k: v.detach().float().numpy() for k, v in out.items()}
