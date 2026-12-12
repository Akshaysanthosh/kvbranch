"""Where does a shared-prefix decode step go? Prefill once, then alternate attention modes.
mode 'none' skips the prefix attention (tail only) to show the non-attention floor."""
import argparse, time
import mlx.core as mx
from mlx_lm import load
import spike

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/Qwen3-8B-4bit")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--branches", type=int, default=8)
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--rounds", type=int, default=3)
a = ap.parse_args()

model, tok = load(a.model)
prompt = spike.build_prompt_tokens(tok, a.ctx)
base = spike.prefill(model, prompt)
prefix = [spike.SharedPrefix(c.keys[..., : c.offset, :], c.values[..., : c.offset, :]) for c in base]
del base
mx.eval([p.keys for p in prefix]); mx.clear_cache()
sfx = mx.array(spike.suffixes(tok, a.branches))

orig = spike.cascade_attention
def tail_only(queries, cache, scale):
    N, H, L, D = queries.shape
    return mx.zeros_like(queries)

def run(mode):
    spike.KERNEL = "v4" if mode == "v4" else "ops"
    spike.qwen3_mod.scaled_dot_product_attention = spike._patched_sdpa
    if mode == "none":
        spike.cascade_attention = tail_only
    else:
        spike.cascade_attention = orig
    bc = [spike.BranchCache(p, a.branches) for p in prefix]
    _, _, tps = spike.greedy(model, bc, sfx, a.steps)
    spike.cascade_attention = orig
    return 1000.0 / tps  # ms per decode step (all branches)

# single-branch stock reference for context
results = {m: [] for m in ("v4", "ops", "none")}
for r in range(a.rounds):
    for m in results:
        results[m].append(run(m))
    print("round", r, {m: round(v[-1], 1) for m, v in results.items()})
for m, v in results.items():
    v = sorted(v)
    print(f"{m:5s} median {v[len(v)//2]:.1f} ms/step  -> {a.branches*1000/v[len(v)//2]:.1f} tok/s total")
