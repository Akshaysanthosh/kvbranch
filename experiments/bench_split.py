"""Shared-prefix decode attention at long context: v0.1 single matmul pair vs sliced variants.

One layer, Qwen3-8B shapes (8 KV heads x 4 query heads, D=128), 8 branches. Segments are views into
padded buffers, as Tail.freeze makes them, and 36 distinct ones are cycled so nothing stays warm
in the GPU cache. Prints ms per layer.
    python experiments/bench_split.py
"""
import sys, time; sys.path.insert(0, ".")
import mlx.core as mx
Hkv, rep, D, N, layers = 8, 4, 128, 8, 36
H = Hkv * rep
def mk(n):
    cap = ((n + 255) // 256) * 256
    out = []
    for _ in range(layers):
        kb = mx.random.normal((1, Hkv, cap, D)).astype(mx.bfloat16); vb = mx.random.normal((1, Hkv, cap, D)).astype(mx.bfloat16)
        out.append((kb[..., :n, :], vb[..., :n, :]))  # segment = view into the tail buffer, like Tail.freeze
    mx.eval(out); return out
q = (mx.random.normal((N, H, 1, D)) * D**-0.5).astype(mx.bfloat16)

def fold(q):
    B, H, L, D = q.shape
    return q.reshape(B, Hkv, rep, L, D).transpose(1, 2, 0, 3, 4).reshape(1, Hkv, rep * B * L, D)

def unfold(o, lse, B=N, L=1):
    o = o.reshape(Hkv, rep, B, L, D).transpose(2, 0, 1, 3, 4).reshape(B, H, L, D)
    return o, lse.reshape(Hkv, rep, B, L, 1).transpose(2, 0, 1, 3, 4).reshape(B, H, L, 1)

def current(q, k, v):
    qf = fold(q); s = (qf @ k.transpose(0, 1, 3, 2)).astype(mx.float32)
    lse = mx.logsumexp(s, axis=-1, keepdims=True); o = (mx.exp(s - lse).astype(v.dtype) @ v).astype(mx.float32)
    return unfold(o, lse)

def sliced(q, k, v, Tc=2048):
    qf = fold(q); T = k.shape[2]; os, ls = [], []
    for a in range(0, T, Tc):
        kc, vc = k[..., a:a + Tc, :], v[..., a:a + Tc, :]
        s = (qf @ kc.transpose(0, 1, 3, 2)).astype(mx.float32)
        l = mx.logsumexp(s, axis=-1, keepdims=True); os.append((mx.exp(s - l).astype(v.dtype) @ vc).astype(mx.float32)); ls.append(l)
    L = mx.stack(ls); tot = mx.logsumexp(L, axis=0)
    o = sum(oc * mx.exp(lc - tot) for oc, lc in zip(os, ls))
    return unfold(o, tot)

def reshaped(q, k, v, C):
    qf = fold(q).reshape(Hkv, 1, -1, D); T = k.shape[2]
    kc = k.reshape(Hkv, C, T // C, D); vc = v.reshape(Hkv, C, T // C, D)
    s = (qf @ kc.transpose(0, 1, 3, 2)).astype(mx.float32); l = mx.logsumexp(s, axis=-1, keepdims=True)
    o = (mx.exp(s - l).astype(v.dtype) @ vc).astype(mx.float32); tot = mx.logsumexp(l, axis=1, keepdims=True)
    return unfold((o * mx.exp(l - tot)).sum(axis=1), tot)

def run(fn, segs, it=3):
    for k, v in segs: mx.eval(fn(q, k, v))
    t0 = time.perf_counter()
    for _ in range(it):
        for k, v in segs: mx.eval(fn(q, k, v))
    return (time.perf_counter() - t0) / (it * len(segs)) * 1e3

for n in (32704, 32771, 8000):
    segs = mk(n); k0, v0 = segs[0]; ro, rl = current(q, k0, v0)
    cur = run(current, segs); ccur = run(mx.compile(current), segs)
    line = f"n={n}: current {cur:.2f} | compiled {ccur:.2f}"
    for Tc in (1024, 2048, 4096):
        f = mx.compile(lambda q, k, v, Tc=Tc: sliced(q, k, v, Tc))
        o, l = f(q, k0, v0); err = max(mx.abs(o - ro).max().item(), mx.abs(l - rl).max().item())
        line += f" | sliced {Tc} {run(f, segs):.2f} (err {err:.0e})"
    C = next((c for c in range(n // 2048, 1, -1) if n % c == 0 and n // c <= 4096), None)
    if C: line += f" | reshaped C={C} {run(mx.compile(lambda q, k, v: reshaped(q, k, v, C)), segs):.2f}"
    print(line, flush=True)
    del segs
