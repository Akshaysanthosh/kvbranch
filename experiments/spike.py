"""Week-1 spike: fork one long context into N branches with a shared-prefix KV cache.

Compares three ways to continue N branches from the same long prefix:
  single  - one branch, standard mlx-lm KVCache (speed reference)
  naive   - N full copies of the prefix KV, batched decode (what you'd do today)
  shared  - prefix KV stored once, small private tail per branch, cascade attention

and checks that each shared-prefix branch produces the same greedy tokens as an
unforked continuation of that branch.

Usage: .venv/bin/python spike.py --ctx 8192 --branches 8 --gen 64
"""

import argparse
import copy
import glob
import json
import os
import time

import mlx.core as mx
import mlx_lm.models.qwen3 as qwen3_mod

from cascade_kernel import prefix_attention_v4
from mlx_lm import load
from mlx_lm.models.cache import KVCache

GB = 1024**3


# --------------------------------------------------------------------------------------
# Shared-prefix branch cache
# --------------------------------------------------------------------------------------
class SharedPrefix:
    """Immutable K/V for the shared prefix of one layer, batch 1."""

    def __init__(self, keys, values):
        self.keys, self.values = mx.contiguous(keys), mx.contiguous(values)  # (1, Hkv, P, D)
        self.length = keys.shape[2]


class BranchCache:
    """One layer's cache for a group of N branches that share a prefix.

    The prefix is referenced, never copied. Each branch appends to its own tail.
    All branches in the group must have equal tail lengths (one RoPE offset).
    """

    step = 256

    def __init__(self, prefix: SharedPrefix, n_branches: int):
        self.prefix = prefix
        self.n = n_branches
        self.tail_k = None
        self.tail_v = None
        self.tail_len = 0

    @property
    def offset(self):
        return self.prefix.length + self.tail_len

    def update_and_fetch(self, keys, values):
        B, Hkv, L, D = keys.shape
        assert B == self.n, f"expected batch {self.n}, got {B}"
        prev = self.tail_len
        if self.tail_k is None or prev + L > self.tail_k.shape[2]:
            cap = ((prev + L + self.step - 1) // self.step) * self.step
            nk = mx.zeros((B, Hkv, cap, D), keys.dtype)
            nv = mx.zeros((B, Hkv, cap, values.shape[3]), values.dtype)
            if prev:
                nk[..., :prev, :] = self.tail_k[..., :prev, :]
                nv[..., :prev, :] = self.tail_v[..., :prev, :]
            self.tail_k, self.tail_v = nk, nv
        self.tail_k[..., prev : prev + L, :] = keys
        self.tail_v[..., prev : prev + L, :] = values
        self.tail_len += L
        return self.tail_k[..., : self.tail_len, :], self.tail_v[..., : self.tail_len, :]

    def make_mask(self, N, **kwargs):
        return None  # masking is handled inside cascade attention

    @property
    def nbytes(self):
        return 0 if self.tail_k is None else self.tail_k.nbytes + self.tail_v.nbytes


PRECISE = False  # compute cascade attention in float32 (slower; used to separate bugs from rounding)
KERNEL = "v4"  # "v4": fused Metal kernel for the prefix during decode; "ops": plain MLX ops


def _partial_attention(q, k, v, scale, mask=None):
    """Attention that also returns log-sum-exp. q: (G, Hkv, M, D), k/v: (G, Hkv, T, D)."""
    if PRECISE:
        q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    s = (q @ k.transpose(0, 1, 3, 2)).astype(mx.float32) * scale
    if mask is not None:
        s = mx.where(mask, s, mx.array(-mx.inf, mx.float32))
    lse = mx.logsumexp(s, axis=-1, keepdims=True)
    p = mx.exp(s - lse).astype(v.dtype)
    return (p @ v).astype(mx.float32), lse


def cascade_attention(queries, cache: BranchCache, scale):
    """queries: (N, H, L, D). Prefix read once for all N branches, then merged with tails."""
    N, H, L, D = queries.shape
    pk, pv = cache.prefix.keys, cache.prefix.values
    Hkv = pk.shape[1]
    rep = H // Hkv

    # Prefix: fold branches and query positions into one batch of rows, batch 1.
    # (N, H, L, D) -> (1, Hkv, rep*N*L, D), grouping query heads by their KV head.
    qp = queries.reshape(N, Hkv, rep, L, D).transpose(1, 2, 0, 3, 4).reshape(1, Hkv, rep * N * L, D)
    if KERNEL == "v4" and not PRECISE and pk.dtype in (mx.bfloat16, mx.float16):
        o_p, lse_p = prefix_attention_v4((qp[0].astype(mx.float32) * scale), pk[0], pv[0])
    else:
        o_p, lse_p = _partial_attention(qp, pk, pv, scale)
    o_p = o_p.reshape(Hkv, rep, N, L, D).transpose(2, 0, 1, 3, 4).reshape(N, H, L, D)
    lse_p = lse_p.reshape(Hkv, rep, N, L, 1).transpose(2, 0, 1, 3, 4).reshape(N, H, L, 1)

    T = cache.tail_len
    tk = cache.tail_k[..., :T, :]
    tv = cache.tail_v[..., :T, :]
    qt = queries.reshape(N, Hkv, rep * L, D)
    # causal mask within the tail: query i (at tail pos T-L+i) sees tail positions <= T-L+i
    qpos = mx.arange(T - L, T)[:, None]
    kpos = mx.arange(T)[None]
    mask = (kpos <= qpos)  # (L, T)
    mask = mx.broadcast_to(mask[None, None, None], (1, 1, rep, L, T)).reshape(1, 1, rep * L, T)
    o_t, lse_t = _partial_attention(qt, tk, tv, scale, mask)
    o_t = o_t.reshape(N, H, L, D)
    lse_t = lse_t.reshape(N, H, L, 1)

    lse = mx.logaddexp(lse_p, lse_t)
    out = o_p * mx.exp(lse_p - lse) + o_t * mx.exp(lse_t - lse)
    return out.astype(queries.dtype)


_orig_sdpa = qwen3_mod.scaled_dot_product_attention


def _patched_sdpa(queries, keys, values, cache, scale, mask, **kw):
    if isinstance(cache, BranchCache):
        return cascade_attention(queries, cache, scale)
    return _orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, **kw)


qwen3_mod.scaled_dot_product_attention = _patched_sdpa


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def mem():
    return mx.get_active_memory() / GB


def build_prompt_tokens(tokenizer, n_tokens):
    """A long 'repo context': the mlx_lm source tree, truncated to exactly n_tokens."""
    import mlx_lm

    root = os.path.dirname(mlx_lm.__file__)
    parts = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        with open(path) as f:
            parts.append(f"# file: {os.path.relpath(path, root)}\n{f.read()}\n")
    toks = tokenizer.encode("You are reviewing this repository.\n\n" + "".join(parts))
    while len(toks) < n_tokens:
        toks = toks + toks
    return toks[:n_tokens]


def prefill(model, tokens, chunk=2048):
    cache = [KVCache() for _ in model.layers]
    x = mx.array(tokens)[None]
    for i in range(0, x.shape[1], chunk):
        model(x[:, i : i + chunk], cache=cache)
        mx.eval([c.keys for c in cache])
    return cache


def greedy(model, cache, first_inputs, n_tokens):
    """first_inputs: (B, L) tokens to feed. Returns (tokens (B, n), first logits, decode tok/s per row)."""
    logits = model(first_inputs, cache=cache)[:, -1, :]
    first_logits = logits.astype(mx.float32)
    nxt = mx.argmax(logits, axis=-1)
    mx.eval(nxt, first_logits)
    out = [nxt]
    t0 = time.perf_counter()
    for _ in range(n_tokens - 1):
        logits = model(nxt[:, None], cache=cache)[:, -1, :]
        nxt = mx.argmax(logits, axis=-1)
        mx.eval(nxt)
        out.append(nxt)
    dt = time.perf_counter() - t0
    toks = mx.stack(out, axis=1)
    return toks.tolist(), first_logits, (n_tokens - 1) / dt


def suffixes(tokenizer, n):
    s = [tokenizer.encode(f"\n\n# Review idea #{i + 1}:", add_special_tokens=False) for i in range(n)]
    assert len({len(x) for x in s}) == 1, "suffixes must tokenize to equal length"
    return s


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------
def main(model_and_tokenizer=None, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--check", type=int, default=3, help="branches to verify against unforked runs")
    ap.add_argument("--naive-limit-gb", type=float, default=12.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--precise", action="store_true", help="float32 cascade attention")
    ap.add_argument("--kernels", default="v4,ops", help="comma list of shared-path attention kernels to measure")
    args = ap.parse_args(argv)

    global PRECISE, KERNEL
    PRECISE = args.precise
    kernels = args.kernels.split(",")
    model, tok = model_and_tokenizer or load(args.model)
    mx.eval(model.parameters())
    weights_gb = mem()
    N = args.branches
    R = {"model": args.model, "ctx": args.ctx, "branches": N, "gen": args.gen,
         "weights_gb": round(weights_gb, 2)}
    print(f"weights loaded: {weights_gb:.2f} GB")

    prompt = build_prompt_tokens(tok, args.ctx)
    sfx = suffixes(tok, N)

    # ---- prefill the shared context once
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    base = prefill(model, prompt)
    R["prefill_s"] = round(time.perf_counter() - t0, 2)
    R["prefill_tok_s"] = round(args.ctx / R["prefill_s"], 1)
    kv_gb = sum(c.nbytes for c in base) / GB
    R["prefix_kv_gb"] = round(kv_gb, 3)
    R["kv_kib_per_token"] = round(kv_gb * GB / args.ctx / 1024, 1)
    print(f"prefill {args.ctx} tok in {R['prefill_s']} s ({R['prefill_tok_s']} tok/s); prefix KV {kv_gb:.2f} GB")

    prefix = [SharedPrefix(c.keys[..., : c.offset, :], c.values[..., : c.offset, :]) for c in base]
    mx.eval([p.keys for p in prefix])

    def fresh_copy():
        cs = []
        for p in prefix:
            c = KVCache()
            c.keys, c.values, c.offset = mx.array(p.keys), mx.array(p.values), p.length
            # force a real copy so this cache owns its memory
            c.keys = c.keys + 0
            c.values = c.values + 0
            cs.append(c)
        mx.eval([c.keys for c in cs])
        return cs

    # ---- reference: unforked continuation per branch (prefix copy + suffix, standard attention)
    refs = {}
    for i in range(min(args.check, N)):
        c = fresh_copy()
        toks, logits, _ = greedy(model, c, mx.array(sfx[i])[None], args.gen)
        refs[i] = (toks[0], logits[0])
        del c
        mx.clear_cache()

    # ---- single branch speed reference
    c = fresh_copy()
    mx.reset_peak_memory()
    _, _, tps = greedy(model, c, mx.array(sfx[0])[None], args.gen)
    R["single"] = {"decode_tok_s": round(tps, 1), "peak_gb": round(mx.get_peak_memory() / GB, 2)}
    del c
    mx.clear_cache()
    print("single:", R["single"])

    # ---- naive: N full copies, batched decode
    if kv_gb * (N + 1) <= args.naive_limit_gb:
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        cs = []
        for p in prefix:
            c = KVCache()
            c.keys = mx.repeat(p.keys, N, axis=0)
            c.values = mx.repeat(p.values, N, axis=0)
            c.offset = p.length
            cs.append(c)
        mx.eval([c.keys for c in cs])
        fork_ms = (time.perf_counter() - t0) * 1000
        active = mem()
        naive_toks, naive_logits, tps = greedy(model, cs, mx.array(sfx), args.gen)
        R["naive"] = {"fork_ms": round(fork_ms, 1), "active_gb_after_fork": round(active, 2),
                      "peak_gb": round(mx.get_peak_memory() / GB, 2),
                      "decode_tok_s_per_branch": round(tps, 1),
                      "decode_tok_s_total": round(tps * N, 1)}
        del cs
        mx.clear_cache()
    else:
        R["naive"] = {"skipped": True,
                      "estimated_kv_gb": round(kv_gb * N, 2),
                      "estimated_total_gb": round(weights_gb + kv_gb * N, 2)}
    print("naive:", R["naive"])

    for kname in kernels:
        KERNEL = kname
        # ---- shared prefix: fork is O(layers), tails are private
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        bc = [BranchCache(p, N) for p in prefix]
        fork_ms = (time.perf_counter() - t0) * 1000
        toks, logits, tps = greedy(model, bc, mx.array(sfx), args.gen)
        tail_gb = sum(c.nbytes for c in bc) / GB
        R[f"shared_{kname}"] = {"fork_ms": round(fork_ms, 3), "tail_gb": round(tail_gb, 3),
                       "active_gb_end": round(mem(), 2),
                       "peak_gb": round(mx.get_peak_memory() / GB, 2),
                       "decode_tok_s_per_branch": round(tps, 1),
                       "decode_tok_s_total": round(tps * N, 1)}
        print(f"shared[{kname}]:", R[f"shared_{kname}"])

        # ---- correctness vs unforked. The naive batched path uses the stock attention kernel,
        # so its agreement with the B=1 reference is the noise floor of ordinary batching.
        def agree(rt, st):
            return next((k for k, (a, b) in enumerate(zip(rt, st)) if a != b), len(rt))

        checks = []
        for i, (rt, rl) in refs.items():
            row = {"branch": i, "of": len(rt),
                   "shared_identical_tokens": agree(rt, toks[i]),
                   "shared_first_step_max_logit_diff": round(mx.max(mx.abs(rl - logits[i])).item(), 4)}
            if "skipped" not in R["naive"]:
                row["naive_identical_tokens"] = agree(rt, naive_toks[i])
                row["naive_first_step_max_logit_diff"] = round(mx.max(mx.abs(rl - naive_logits[i])).item(), 4)
            checks.append(row)
        R["precise_attention"] = PRECISE
        R[f"correctness_{kname}"] = checks
        print(f"correctness[{kname}]:", checks)
        R[f"sample_branch_outputs_{kname}"] = [tok.decode(t)[:160] for t in toks[:3]]

        del bc
        mx.clear_cache()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"ctx{args.ctx}_n{N}{'_precise' if PRECISE else ''}.json")
    with open(path, "w") as f:
        json.dump(R, f, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
