"""Quantized shared context vs float16: memory, decode speed and agreement on a real model.

    python experiments/bench_quant.py --model mlx-community/Qwen3-8B-4bit --ctx 32768 --branches 8
"""

import argparse, glob, json, os, time

import mlx.core as mx
from mlx_lm import load

from kvbranch import Session

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--branches", type=int, default=8)
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--out", default=None)
args = ap.parse_args()

model, tok = load(args.model)
import mlx_lm
src = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(os.path.dirname(mlx_lm.__file__), "**/*.py"), recursive=True)))
ctx = tok.encode(src)[: args.ctx - 64]
questions = ["What does the generate function return?", "How is the KV cache trimmed?", "Which models use RoPE scaling?",
             "How are tokenizers loaded?", "What does the server do with stop words?", "How is LoRA applied?",
             "What does convert do with quantization?", "How are prompts cached?"][: args.branches]
qs = [tok.encode(f"\n\nQuestion: {q}\nAnswer:", add_special_tokens=False) for q in questions]

s = Session(model, tok)
root = s.new_branch()
t = time.perf_counter(); root.feed(ctx); prefill = time.perf_counter() - t
import tempfile
tmp = os.path.join(tempfile.mkdtemp(), "ctx.safetensors")
s.save(root.snapshot(), tmp)  # so only one copy of the context is alive during each run
root.free(); del root

results = {"model": args.model, "ctx": len(ctx), "branches": args.branches, "prefill_s": round(prefill, 1), "runs": {}}
outs = {}
for name, bits in (("float16", None), ("8-bit", 8), ("4-bit", 4)):
    snap = s.load(tmp)
    if bits:
        snap = s.compact(snap, bits=bits)  # the float16 copy is dropped here
    mx.clear_cache(); mx.reset_peak_memory()
    kids = [s.new_branch(snap) for _ in qs]
    for k, q in zip(kids, qs):
        k.feed(q)
    t = time.perf_counter()
    o = s.generate(kids, args.gen, stop_tokens=set())
    dt = time.perf_counter() - t
    outs[name] = o
    agree = None if bits is None else sum(a == b for x, y in zip(o, outs["float16"]) for a, b in zip(x, y)) / sum(map(len, o))
    first_div = None if bits is None else [next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), len(x)) for x, y in zip(o, outs["float16"])]
    results["runs"][name] = {"context_gb": round(snap.path[0].nbytes / 1e9, 2), "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
                             "tok_s_total": round(args.gen * len(kids) / dt, 1), "token_agreement": agree, "tokens_until_first_difference": first_div}
    print(name, results["runs"][name], flush=True)
    for k in kids: k.free()
    del kids, snap
os.remove(tmp)
print(json.dumps(results, indent=1))
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
