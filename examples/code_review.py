"""Load a codebase into context once, fork 8 reviewer branches, decode them together.

    python examples/code_review.py --model mlx-community/Qwen3-8B-4bit --ctx 32768
"""

import argparse
import glob
import json
import os
import time

import mlx.core as mx
from mlx_lm import load

from kvbranch import Session

GB = 1024**3
IDEAS = [
    "Find one likely bug in the KV cache code above and explain it in two sentences.",
    "Suggest one concrete speedup for token generation in this code.",
    "Name one important test this code is missing.",
    "How could the sampler code be made simpler? Give a short plan.",
    "Which function above is the riskiest to change, and why?",
    "Point to one error message above that could be clearer, and rewrite it.",
    "Which module would you delete or merge first, and why?",
    "Summarize the architecture of this code in two sentences.",
]
SLOT_CODE, SLOT_Q = "@@CODE@@", "@@QUESTION@@"


def build_prompt_tokens(tokenizer, n_tokens):
    """A long code context: the mlx_lm source tree, cut to exactly n_tokens."""
    import mlx_lm

    root = os.path.dirname(mlx_lm.__file__)
    parts = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        with open(path) as f:
            parts.append(f"# file: {os.path.relpath(path, root)}\n{f.read()}\n")
    toks = tokenizer.encode("".join(parts), add_special_tokens=False)
    while len(toks) < n_tokens:
        toks = toks + toks
    return toks[:n_tokens]


def chat_parts(tok, ctx_tokens):
    """Split one chat-templated user turn into a shared part (the code) and a per-branch part
    (the question plus the assistant header). Every branch then sees a complete, valid chat prompt."""
    tmpl = tok.apply_chat_template(
        [{"role": "user", "content": SLOT_CODE + SLOT_Q}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    head, rest = tmpl.split(SLOT_CODE)
    _, tail = rest.split(SLOT_Q)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    intro = enc(head + "Here is part of a Python repository.\n\n")
    shared = intro + build_prompt_tokens(tok, ctx_tokens - len(intro))
    branch = lambda q: enc(f"\n\n---\nQuestion: {q} Answer briefly." + tail)
    return shared, branch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit", help="HF repo id or local path")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--gen", type=int, default=96)
    a = ap.parse_args()

    model, tok = load(a.model)
    mx.eval(model.parameters())
    weights = mx.get_active_memory() / GB
    s = Session(model, tok)
    R = {"model": a.model, "ctx": a.ctx, "branches": a.branches, "weights_gb": round(weights, 2)}

    root = s.new_branch()
    ctx, branch_prompt = chat_parts(tok, a.ctx)
    t0 = time.perf_counter()
    root.feed(ctx)
    R["prefill_s"] = round(time.perf_counter() - t0, 1)
    print(f"context: {a.ctx} tokens prefilled in {R['prefill_s']} s")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    kids = root.fork(a.branches)
    R["fork_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    for k, idea in zip(kids, IDEAS):
        k.feed(branch_prompt(idea))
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

    # Roll every branch back and regenerate as the same batch: greedy output must repeat exactly.
    # (Regenerating one branch alone can differ in bf16, because batch size changes rounding.)
    for k, snap in zip(kids, snaps):
        k.rollback(snap)
    again = s.generate(kids, a.gen)
    R["rollback_reproduces"] = f"{sum(x == y for x, y in zip(again, outs))}/{len(outs)} branches identical"

    R["outputs"] = {IDEAS[i]: tok.decode(o, skip_special_tokens=True).strip() for i, o in enumerate(outs)}
    print(json.dumps({k: v for k, v in R.items() if k != "outputs"}, indent=2))
    for idea, text in R["outputs"].items():
        print(f"\n[{idea}]\n{text}")
    os.makedirs("results", exist_ok=True)
    with open(f"results/api_demo_ctx{a.ctx}_n{a.branches}.json", "w") as f:
        json.dump(R, f, indent=2)


if __name__ == "__main__":
    main()
