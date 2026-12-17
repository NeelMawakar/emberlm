"""Train the two reference models and export everything the C++ engine is tested against.

    python -m reference.build --out build/reference

Writes to --out: tokenizer.bin, small.emb, tiny.emb (weights), small.ref.emb, tiny.ref.emb
(per-layer reference outputs, greedy continuation, tokenizer test vectors) and train_log.txt.
Training data: Tiny Shakespeare, public domain text (see README for the source).
"""
import argparse, hashlib, os, sys, time, urllib.request
import numpy as np
import torch
from . import container
from .bpe import Tokenizer, train as train_bpe
from .model import Config, Transformer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
N_MERGES = 256
PROMPT = b"First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n"
TOKENIZER_CASES = [b"", b"the", b" the quick brown fox", b"Hello, world!\n\nIt's 2027.", b"caf\xc3\xa9 \xe2\x80\x94 ok",
                   PROMPT]
MODELS = {  # name: (dim, layers, heads, ffn, steps)
    "small": (192, 6, 6, 512, 1500),
    "tiny": (64, 2, 2, 192, 1200),
}
SEQ = 128


def fetch(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return open(path, "rb").read()


def batches(ids, batch, seq, g):
    while True:
        starts = torch.randint(0, len(ids) - seq - 1, (batch,), generator=g)
        x = torch.stack([ids[s:s + seq] for s in starts]); y = torch.stack([ids[s + 1:s + seq + 1] for s in starts])
        yield x, y


def train_model(name, tok_ids, vocab, steps, log):
    dim, layers, heads, ffn, _ = MODELS[name]
    torch.manual_seed(1234 + dim)
    model = Transformer(Config(vocab, dim, layers, heads, ffn, SEQ))
    n_val = len(tok_ids) // 20
    train_ids, val_ids = tok_ids[:-n_val], tok_ids[-n_val:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(7)
    it = batches(train_ids, 32, SEQ, g)
    t0 = time.time()
    for step in range(steps):
        lr = 3e-3 * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for pg in opt.param_groups: pg["lr"] = lr
        x, y = next(it)
        loss = torch.nn.functional.cross_entropy(model(x).view(-1, vocab), y.view(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"{name} step {step} train_loss {loss.item():.3f} ({time.time() - t0:.0f}s)", file=log, flush=True)
    model.eval()
    vg = torch.Generator().manual_seed(99)
    with torch.no_grad():
        vx, vy = next(batches(val_ids, 64, SEQ, vg))
        vl = torch.nn.functional.cross_entropy(model(vx).view(-1, vocab), vy.view(-1)).item()
    print(f"{name} val_loss {vl:.3f} val_perplexity {np.exp(vl):.2f} seconds {time.time() - t0:.0f}", file=log, flush=True)
    return model


def export_model(model, tok, out, name, gen_tokens=48):
    c = model.c
    meta = {k: v for k, v in c.dict().items()}
    container.write(os.path.join(out, f"{name}.emb"), model.named_tensors(), meta)
    ids = tok.encode(PROMPT)
    assert len(ids) + gen_tokens <= c.max_seq
    trace = {}
    with torch.no_grad(): model(torch.tensor([ids]), trace)
    refs = {"prompt_ids": np.array(ids, dtype=np.int32),
            "greedy_ids": np.array(model.greedy(ids, gen_tokens), dtype=np.int32)}
    refs.update({f"act.{k}": v[0].numpy() for k, v in trace.items()})
    for i, t in enumerate(TOKENIZER_CASES):
        refs[f"tok.{i}.text"] = np.frombuffer(t, dtype=np.uint8) if t else np.zeros(0, np.uint8)
        refs[f"tok.{i}.ids"] = np.array(tok.encode(t), dtype=np.int32)
    container.write(os.path.join(out, f"{name}.ref.emb"), refs, {"n_tok_cases": len(TOKENIZER_CASES)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/reference")
    ap.add_argument("--data", default="build/data/input.txt")
    ap.add_argument("--steps-scale", type=float, default=1.0, help="scale training steps (use 0.02 for a smoke test)")
    a = ap.parse_args(argv)
    torch.set_num_threads(os.cpu_count() or 1)
    os.makedirs(a.out, exist_ok=True)
    text = fetch(a.data)
    digest = hashlib.sha256(text).hexdigest()
    if digest != DATA_SHA256: sys.exit(f"training text has sha256 {digest}, expected {DATA_SHA256}")
    print(f"data sha256 {digest} bytes {len(text)}")
    tok = Tokenizer(train_bpe(text, N_MERGES))
    tok.save(os.path.join(a.out, "tokenizer.bin"))
    ids = torch.tensor(tok.encode(text))
    assert tok.decode(ids.tolist()) == text
    print(f"tokenizer: {tok.vocab_size} tokens, {len(text) / len(ids):.2f} bytes per token")
    with open(os.path.join(a.out, "train_log.txt"), "w") as log:
        for name in MODELS:
            m = train_model(name, ids, tok.vocab_size, max(2, int(MODELS[name][4] * a.steps_scale)), log)
            export_model(m, tok, a.out, name)
    print(open(os.path.join(a.out, "train_log.txt")).read().strip().splitlines()[-1])
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
