"""Check cascade attention (shared prefix + private tails) against plain attention over full copies."""

import mlx.core as mx

from spike import BranchCache, SharedPrefix, cascade_attention


def reference(q, k, v, scale, L):
    T = k.shape[2]
    qpos = mx.arange(T - L, T)[:, None]
    mask = mx.arange(T)[None] <= qpos
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def run(N=8, H=32, Hkv=8, D=128, P=3000, tails=(5, 1), dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    scale = D**-0.5
    pk = mx.random.normal((1, Hkv, P, D)).astype(dtype)
    pv = mx.random.normal((1, Hkv, P, D)).astype(dtype)
    cache = BranchCache(SharedPrefix(pk, pv), N)
    full_k = mx.repeat(pk, N, axis=0)
    full_v = mx.repeat(pv, N, axis=0)
    worst = 0.0
    for L in tails:  # first a multi-token suffix, then single-token decode steps
        q = mx.random.normal((N, H, L, D)).astype(dtype)
        k = mx.random.normal((N, Hkv, L, D)).astype(dtype)
        v = mx.random.normal((N, Hkv, L, D)).astype(dtype)
        cache.update_and_fetch(k, v)
        full_k = mx.concatenate([full_k, k], axis=2)
        full_v = mx.concatenate([full_v, v], axis=2)
        got = cascade_attention(q, cache, scale).astype(mx.float32)
        want = reference(q, full_k, full_v, scale, L).astype(mx.float32)
        err = mx.max(mx.abs(got - want)).item()
        worst = max(worst, err)
        print(f"L={L} tail={cache.tail_len} max abs err={err:.5f}")
    return worst


if __name__ == "__main__":
    w = run(dtype=mx.float32)
    assert w < 1e-4, w
    w = run(dtype=mx.bfloat16, tails=(7, 1, 1, 1))
    assert w < 3e-2, w
    print("ok")
