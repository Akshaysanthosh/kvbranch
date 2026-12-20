"""Check kvbranch against plain mlx-lm on real weights: fork, uneven batch, rollback, save and load.

    python experiments/real_models.py models/Qwen3.5-4B-4bit [--ctx 3000] [--new 48]

Real checkpoints run in half precision, where feeding the same prompt in different chunk sizes already changes
the logits a little. So plain mlx-lm is run twice, with different chunk sizes, to measure that noise. Every token
kvbranch picks is then replayed through plain mlx-lm, and must be its top choice or tied with it within the noise.
"""
import argparse, copy, glob, os, tempfile, time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from kvbranch import Session

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--ctx", type=int, default=3000)
ap.add_argument("--new", type=int, default=48)
a = ap.parse_args()

t0 = time.time()
model, tok = load(a.model)
text = "".join(open(f).read() for f in sorted(glob.glob("kvbranch/*.py")))
ctx = tok.encode(text)[: a.ctx]
asks = ["\n\nSummary:", "\n\n# What does this file do? Explain it to a new contributor, step by step.\n", "\n\ndef main(",
        "\n\nThe three most likely bugs in the code above, with the function each one is in, are:\n1."]
asks = [tok.encode(q, add_special_tokens=False) for q in asks]


def plain(chunk):
    cache = make_prompt_cache(model)
    for i in range(0, len(ctx), chunk):
        logits = model(mx.array(ctx[i : i + chunk])[None], cache=cache)
        mx.eval(logits, [c.state for c in cache])
    return cache


base, other = plain(2048), plain(300)


def replay(cache, question, out):
    """Plain mlx-lm's logits before each token of `out`."""
    cache = copy.deepcopy(cache)
    rows = [model(mx.array(question)[None], cache=cache)[0, -1]]
    for t in out[:-1]:
        rows.append(model(mx.array([[t]]), cache=cache)[0, -1])
        mx.eval(rows[-1])
    return mx.stack(rows).astype(mx.float32)


worst = dict(noise=0.0, gap=0.0, top=0, n=0)


def check(name, question, out):
    x, y = replay(base, question, out), replay(other, question, out)
    noise = mx.abs(x - y).max().item()
    picked = mx.take_along_axis(x, mx.array(out)[:, None], axis=1)[:, 0]
    gaps = x.max(axis=1) - picked
    top = int((gaps == 0).sum().item())
    gap = gaps.max().item()
    ok = gap <= 2 * noise
    print(f"{'PASS' if ok else 'FAIL'}  {name:<22} top choice {top}/{len(out)}, worst gap {gap:.3f}, "
          f"mlx-lm's own noise {noise:.3f}", flush=True)
    print("      " + repr(tok.decode(out))[:110], flush=True)
    return ok


s = Session(model, tok)
root = s.new_branch()
root.feed(ctx)
snap = root.snapshot()
kids = root.fork(len(asks))
for k, q in zip(kids, asks):
    k.feed(q)
outs = s.generate(kids, a.new, stop_tokens={-1})
ok = [check(f"fork {i} (+{len(q)} tokens)", q, o) for i, (q, o) in enumerate(zip(asks, outs))]

kids[0].rollback(snap)
kids[0].feed(asks[3])
ok.append(check("rollback", asks[3], s.generate([kids[0]], a.new, stop_tokens={-1})[0]))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "snap.safetensors")
    s.save(snap, path)
    br = s.new_branch(s.load(path))
br.feed(asks[1])
ok.append(check("save and load", asks[1], s.generate([br], a.new, stop_tokens={-1})[0]))
print(f"{sum(ok)}/{len(ok)} passed, {len(ctx)} context tokens, windows {sorted(set(s.windows.values()))}, "
      f"recurrent layers {len(s.state_sizes)}, peak {mx.get_peak_memory() / 1e9:.1f} GB, {time.time() - t0:.0f} s")
raise SystemExit(not all(ok))
