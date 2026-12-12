"""Fused prefix kernel vs plain MLX attention (with log-sum-exp)."""
import mlx.core as mx
from cascade_kernel import prefix_attention, prefix_attention_v2, prefix_attention_v3


def ref(q, k, v):
    s = q @ k.astype(mx.float32).transpose(0, 2, 1)  # (Hkv, M, P)
    lse = mx.logsumexp(s, axis=-1, keepdims=True)
    return mx.exp(s - lse) @ v.astype(mx.float32), lse


for (Hkv, M, D, P, dt) in [(8, 32, 128, 3000, mx.float32), (8, 32, 128, 5000, mx.bfloat16),
                           (8, 64, 128, 2049, mx.bfloat16), (8, 4, 128, 777, mx.bfloat16)]:
    mx.random.seed(1)
    q = mx.random.normal((Hkv, M, D)) * D**-0.5
    k = mx.random.normal((Hkv, P, D)).astype(dt)
    v = mx.random.normal((Hkv, P, D)).astype(dt)
    o, lse = prefix_attention(q, k, v); o2, l2 = prefix_attention_v2(q, k, v); o3, l3 = prefix_attention_v3(q, k, v, chunk=1024); print("  v3 err", mx.max(mx.abs(o3 - ref(q,k,v)[0])).item(), mx.max(mx.abs(l3 - ref(q,k,v)[1])).item()); assert mx.max(mx.abs(o3 - ref(q,k,v)[0])).item() < 1e-3; print("  v2 err", mx.max(mx.abs(o2 - ref(q,k,v)[0])).item(), mx.max(mx.abs(l2 - ref(q,k,v)[1])).item())
    ro, rl = ref(q, k, v)
    eo = mx.max(mx.abs(o - ro)).item(); el = mx.max(mx.abs(lse - rl)).item()
    print(f"Hkv={Hkv} M={M} P={P} {dt}: max err out={eo:.2e} lse={el:.2e}")
    assert eo < 1e-3 and el < 1e-3
print("ok")
