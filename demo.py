"""Demo: load a repo into context once, fork 8 review branches, decode them together.

.venv/bin/python demo.py --model models/Qwen3-8B-4bit --ctx 32768
"""

import argparse
import json
import os
import time

import mlx.core as mx
from mlx_lm import load

from kvbranch import Session
from spike import build_prompt_tokens

GB = 1024**3
IDEAS = [
    "Find one bug in the KV cache code and explain it:",
    "Suggest a speedup for generation:",
    "What test is missing?",
    "Rewrite the sampler more simply. Plan:",
    "Name the riskiest function and why:",
    "Propose a better error message somewhere:",
    "Which module would you delete first, and why?",
    "Summarize the architecture in two sentences:",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-8B-4bit")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--gen", type=int, default=48)
    a = ap.parse_args()

    model, tok = load(a.model)
    mx.eval(model.parameters())
    weights = mx.get_active_memory() / GB
    s = Session(model, tok)
    R = {"model": a.model, "ctx": a.ctx, "branches": a.branches, "weights_gb": round(weights, 2)}

    root = s.new_branch()
    ctx = build_prompt_tokens(tok, a.ctx)
    t0 = time.perf_counter()
    root.feed(ctx)
    R["prefill_s"] = round(time.perf_counter() - t0, 1)
    print(f"context: {a.ctx} tokens prefilled in {R['prefill_s']} s")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    kids = root.fork(a.branches)
    R["fork_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    for k, idea in zip(kids, IDEAS):
        k.feed(tok.encode(f"\n\n# Reviewer note: {idea}", add_special_tokens=False))
    snaps = [k.snapshot() for k in kids]

    t0 = time.perf_counter()
    outs = s.generate(kids, a.gen)
    dt = time.perf_counter() - t0
    n = sum(len(o) for o in outs)
    R["decode_tok_s_total"] = round(n / dt, 1)
    R["peak_gb"] = round(mx.get_peak_memory() / GB, 2)
    m = s.memory(kids)
    R["kv_shared_gb"] = round(m["shared_bytes"] / GB, 2)
    R["kv_tails_gb"] = round(m["tail_bytes"] / GB, 3)
    R["kv_if_copied_gb"] = round(m["naive_copy_bytes"] / GB, 2)
    R["positions"] = [k.position for k in kids]

    # rollback branch 0 and regenerate: same tokens (greedy)
    kids[0].rollback(snaps[0])
    again = s.generate([kids[0]], a.gen)[0]
    R["rollback_reproduces"] = again == outs[0]

    R["outputs"] = {IDEAS[i]: tok.decode(o)[:200] for i, o in enumerate(outs)}
    print(json.dumps({k: v for k, v in R.items() if k != "outputs"}, indent=2))
    for idea, text in R["outputs"].items():
        print(f"\n[{idea}]\n  {text!r}")
    os.makedirs("results", exist_ok=True)
    with open(f"results/api_demo_ctx{a.ctx}_n{a.branches}.json", "w") as f:
        json.dump(R, f, indent=2)


if __name__ == "__main__":
    main()
