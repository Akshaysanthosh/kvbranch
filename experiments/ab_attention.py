"""End-to-end A/B: v0.1 shared attention (one matmul pair) vs sliced+compiled, same process.

Prefill once, fork N branches, then alternate the two implementations (A B A B) from the same
snapshots, so thermal drift and cache state affect both equally.
    python experiments/ab_attention.py --model mlx-community/Qwen3-8B-4bit --ctx 32768 --branches 8
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, ".")
import mlx.core as mx
from mlx_lm import load
import kvbranch.core as core
from kvbranch import Session

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--branches", type=int, default=8)
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--out", default=None)
args = ap.parse_args()


def v01(q, k, v, scale, compiled=True):  # kvbranch 0.1: one (rows x T) @ (T x D) matmul pair
    o, lse = core._partial(core._fold(q, k.shape[1]), k, v, scale)
    return core._unfold(o, lse, q.shape, k.shape[1])


impls = {"v0.1 one matmul pair": v01, "sliced + compiled": core._shared_attention}

model, tok = load(args.model)
import mlx_lm
src = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(os.path.dirname(mlx_lm.__file__), "**/*.py"), recursive=True)))
ctx = tok.encode(src)[: args.ctx - 64]
qs = [tok.encode(f"\n\nQuestion {i}: summarise one function in this code.\nAnswer:", add_special_tokens=False) for i in range(args.branches)]
s = Session(model, tok)
root = s.new_branch()
root.feed(ctx)
kids = root.fork(args.branches)
for k, q in zip(kids, qs):
    k.feed(q)
snaps = [k.snapshot() for k in kids]

res = {name: [] for name in impls}
outs = {}
for rnd in range(2):
    for name, fn in impls.items():
        core._shared_attention = fn
        for k, sn in zip(kids, snaps):
            k.rollback(sn)
        t = time.perf_counter()
        o = s.generate(kids, args.gen, stop_tokens=set())
        res[name].append(args.gen * len(kids) / (time.perf_counter() - t))
        outs[name] = o
        print(f"round {rnd} {name:22s} {res[name][-1]:6.1f} tok/s total", flush=True)
a, b = outs.values()
agree = sum(x == y for p, r in zip(a, b) for x, y in zip(p, r)) / sum(map(len, a))
summary = {"model": args.model, "ctx": len(ctx), "branches": args.branches,
           **{name: round(max(v), 1) for name, v in res.items()}, "token_agreement": round(agree, 3)}
print(json.dumps(summary))
if args.out:
    json.dump(summary, open(args.out, "w"), indent=1)
