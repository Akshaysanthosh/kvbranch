"""One layer of decode attention for N branches over a shared P-token prefix (Qwen3-8B shapes)."""
import argparse, time
import mlx.core as mx
from cascade_kernel import prefix_attention, prefix_attention_v2, prefix_attention_v3
from spike import _partial_attention

ap = argparse.ArgumentParser()
ap.add_argument("--P", type=int, default=32768)
ap.add_argument("--N", type=int, default=8)
ap.add_argument("--chunk", type=int, default=1024)
a = ap.parse_args()
Hkv, rep, D, P, N = 8, 4, 128, a.P, a.N
H, M = Hkv * rep, rep * N
BW = 273e9
mx.random.seed(0)
k = mx.random.normal((Hkv, P, D)).astype(mx.bfloat16)
v = mx.random.normal((Hkv, P, D)).astype(mx.bfloat16)
q = mx.random.normal((Hkv, M, D)) * D**-0.5
mx.eval(k, v, q)
prefix_bytes = 2 * k.nbytes


def bench(name, fn, bytes_read, iters=50):
    for _ in range(5):
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    dt = (time.perf_counter() - t0) / iters
    print(f"{name:34s} {dt*1e3:7.3f} ms   {bytes_read/dt/1e9:6.1f} GB/s effective   floor {bytes_read/BW*1e3:.3f} ms")
    return dt


print(f"P={P} N={N} M={M}  prefix K+V per layer = {prefix_bytes/1e6:.1f} MB")
qb = q.astype(mx.bfloat16)
bench("MLX ops cascade (spike v0)", lambda: _partial_attention(qb[None], k[None], v[None], 1.0), prefix_bytes)
bench(f"fused v1 (chunk {a.chunk})", lambda: prefix_attention(q, k, v, a.chunk), prefix_bytes)
bench("fused v2 tg-staged MMA (chunk 1024)", lambda: prefix_attention_v2(q, k, v, 1024), prefix_bytes)
for c in (1024, 2048, 4096, 8192):
    for kss in (4, 8):
        bench(f"fused v3 direct MMA (chunk {c}, ks {kss})", lambda: prefix_attention_v3(q, k, v, c, kss), prefix_bytes)

# stock fast SDPA, one branch, and N full copies
q1 = mx.random.normal((1, H, 1, D)).astype(mx.bfloat16)
bench("stock SDPA, 1 branch", lambda: mx.fast.scaled_dot_product_attention(q1, k[None], v[None], scale=1.0), prefix_bytes)
kN = mx.repeat(k[None], N, axis=0) + 0
vN = mx.repeat(v[None], N, axis=0) + 0
qN = mx.random.normal((N, H, 1, D)).astype(mx.bfloat16)
mx.eval(kN, vN)
bench(f"stock SDPA, {N} full copies", lambda: mx.fast.scaled_dot_product_attention(qN, kN, vN, scale=1.0), prefix_bytes * N)
