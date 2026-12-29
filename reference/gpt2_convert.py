"""Convert a GPT-2 model (Hugging Face `GPT2LMHeadModel`) to the weight file the C++ engine reads.

    python -m reference.gpt2_convert --model /path/to/gpt2 --out gpt2.emb      # published weights, if you have them
    python -m reference.gpt2_convert --random-test-model --out build/reference # small random model + HF activations

GPT-2: Radford et al., "Language Models are Unsupervised Multitask Learners" (2019): learned absolute
positions, pre-norm LayerNorm blocks (Ba et al. 2016), tanh-GELU (Hendrycks and Gimpel 2016) and biases on every
linear layer; the output head is the transposed token embedding.

Hugging Face stores each projection as a `Conv1D`, i.e. a matrix [in, out], and fuses q, k, v into one
`c_attn` of shape [dim, 3 dim]. The engine wants [out, in] and separate q, k, v, so this transposes and splits.
Heads are contiguous column blocks of q, k and v in both layouts, so no further reordering is needed.
"""
import argparse, os
import numpy as np
import torch
from . import container

ARCH_GPT2 = 1


def check_config(cfg):
    """Refuse variants the C++ forward pass does not implement, instead of silently computing something else."""
    if cfg.activation_function != "gelu_new":
        raise ValueError(f"activation {cfg.activation_function!r} is not supported (only the tanh GELU, 'gelu_new')")
    for flag in ("scale_attn_by_inverse_layer_idx", "reorder_and_upcast_attn", "add_cross_attention"):
        if getattr(cfg, flag, False): raise ValueError(f"{flag} is not supported")
    if getattr(cfg, "scale_attn_weights", True) is not True: raise ValueError("scale_attn_weights=False is not supported")


def convert_state(cfg, sd):
    """Returns (tensors, meta) for container.write from a GPT-2 config and state dict (torch tensors)."""
    check_config(cfg)
    D = cfg.n_embd
    ffn = cfg.n_inner or 4 * D
    g = lambda k: sd[k].detach().float().numpy()
    pre = "transformer." if "transformer.wte.weight" in sd else ""
    t = {"tok_emb": g(pre + "wte.weight"), "pos_emb": g(pre + "wpe.weight"),
         "final_norm": g(pre + "ln_f.weight"), "final_norm_bias": g(pre + "ln_f.bias")}
    for i in range(cfg.n_layer):
        p = f"{pre}h.{i}."
        w, b = g(p + "attn.c_attn.weight"), g(p + "attn.c_attn.bias")  # [D, 3D], [3D]
        for j, n in enumerate("qkv"):
            t[f"layers.{i}.w{n}"] = w[:, j * D:(j + 1) * D].T
            t[f"layers.{i}.b{n}"] = b[j * D:(j + 1) * D]
        t[f"layers.{i}.wo"], t[f"layers.{i}.bo"] = g(p + "attn.c_proj.weight").T, g(p + "attn.c_proj.bias")
        t[f"layers.{i}.w_up"], t[f"layers.{i}.b_up"] = g(p + "mlp.c_fc.weight").T, g(p + "mlp.c_fc.bias")
        t[f"layers.{i}.w_down"], t[f"layers.{i}.b_down"] = g(p + "mlp.c_proj.weight").T, g(p + "mlp.c_proj.bias")
        t[f"layers.{i}.attn_norm"], t[f"layers.{i}.attn_norm_bias"] = g(p + "ln_1.weight"), g(p + "ln_1.bias")
        t[f"layers.{i}.ffn_norm"], t[f"layers.{i}.ffn_norm_bias"] = g(p + "ln_2.weight"), g(p + "ln_2.bias")
    meta = {"arch": ARCH_GPT2, "vocab": cfg.vocab_size, "dim": D, "n_layers": cfg.n_layer, "n_heads": cfg.n_head,
            "ffn": ffn, "max_seq": cfg.n_positions, "norm_eps": float(cfg.layer_norm_epsilon)}
    assert t["tok_emb"].shape == (cfg.vocab_size, D) and t["pos_emb"].shape == (cfg.n_positions, D)
    assert t[f"layers.0.w_up"].shape == (ffn, D)
    return t, meta


def export(model, out, name="gpt2"):
    t, meta = convert_state(model.config, model.state_dict())
    path = os.path.join(out, name + ".emb") if os.path.isdir(out) else out
    container.write(path, t, meta)
    return path


def activations(model, ids):
    """The per-layer outputs the C++ test compares with, named as in docs/FORMAT.md."""
    seen = {}
    hooks = [blk.ln_2.register_forward_hook(lambda m, i, o, k=k: seen.__setitem__(f"layer{k}.attn_resid", i[0][0].detach().clone()))
             for k, blk in enumerate(model.transformer.h)]
    # hidden_states[-1] is after ln_f, so the last block's output has to be caught with a hook
    hooks += [blk.register_forward_hook(lambda m, i, o, k=k: seen.__setitem__(
                  f"layer{k}.out", (o[0] if isinstance(o, tuple) else o)[0].detach().clone()))
              for k, blk in enumerate(model.transformer.h)]
    with torch.no_grad():
        o = model(torch.tensor([ids]), output_hidden_states=True)
    for h in hooks: h.remove()
    hs = o.hidden_states  # embeddings, after each block, and (last, replacing the last block's) after ln_f
    acts = {"embed": hs[0][0], "final_norm": hs[-1][0], "logits": o.logits[0]}
    acts.update(seen)
    return {f"act.{k}": v.numpy() for k, v in acts.items()}


def random_model(seed=0, vocab=97, dim=48, layers=3, heads=4, positions=40):
    """A small GPT-2 with random weights. Everything, biases and LayerNorm shifts included, is made
    non-trivial so that a missing bias or a swapped norm shows up in the comparison."""
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=vocab, n_embd=dim, n_layer=layers, n_head=heads, n_positions=positions, n_ctx=positions,
                     activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                     layer_norm_epsilon=1e-5, bos_token_id=0, eos_token_id=0)
    m = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias") or ".ln_" in n or "ln_f" in n:
                p.add_(torch.randn_like(p) * 0.2)
            else:
                p.mul_(3.0)  # the default 0.02 init makes every activation nearly zero
    return m


def export_with_reference(m, out, name, ids, gen_tokens):
    """Writes <name>.emb and <name>.ref.emb (activations of `ids` and a greedy continuation, from Hugging Face)."""
    os.makedirs(out, exist_ok=True)
    export(m, out, name)
    with torch.no_grad():
        full = m.generate(torch.tensor([ids]), max_new_tokens=gen_tokens, do_sample=False, pad_token_id=0)[0].tolist()
    refs = {"prompt_ids": np.array(ids, dtype=np.int32), "greedy_ids": np.array(full, dtype=np.int32)}
    refs.update(activations(m, ids))
    container.write(os.path.join(out, name + ".ref.emb"), refs, {})


def export_random_test_model(out, seed=0, gen_tokens=12):
    m = random_model(seed)
    g = torch.Generator().manual_seed(seed + 1)
    ids = torch.randint(0, m.config.vocab_size, (18,), generator=g).tolist()
    export_with_reference(m, out, "gpt2_tiny", ids, gen_tokens)
    return m


# Any ids below 50257 do: the check compares numbers, so the prompt need not be meaningful text (the
# tokenizer is a separate piece). These are just ten fixed ids.
PUBLISHED_PROMPT = [464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="directory or Hugging Face name of a GPT-2 model")
    ap.add_argument("--random-test-model", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.random_test_model:
        export_random_test_model(a.out)
        print("wrote", sorted(os.listdir(a.out)))
    elif a.model:
        from transformers import GPT2LMHeadModel
        m = GPT2LMHeadModel.from_pretrained(a.model).eval()
        if not os.path.isdir(a.out) and a.out.endswith(".emb"):
            print("wrote", export(m, a.out))
        else:  # a directory: weights plus the reference activations the C++ test compares with
            export_with_reference(m, a.out, "gpt2", PUBLISHED_PROMPT, 20)
            print("wrote", sorted(os.listdir(a.out)))
    else:
        ap.error("give --model or --random-test-model")


if __name__ == "__main__":
    main()
